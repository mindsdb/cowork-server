"""``PUT /api/v1/factory/sessions/{session_id}/picks`` through the real app:
a hosted Claude Code agent's composer saves its model and effort picks, and
the agent's next resume takes them as ``--model`` and ``--effort``.

Each agent comes from a real go and spawn, and its turns go through the real
hook adapter (``store_hook``), so the Stops and turns that the two guards read
are the ones Claude Code's hooks store. A Stop reports the level in force as
``effort: {"level": ...}``; the composer never changes the running process's
level or model, so that process's Stops report its own level until the user
types ``/effort`` in the terminal.

The composer sends its whole pick, so each write here names the effort the
composer shows, and a null effort is the user's Default effort.
"""

from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import uuid4

import httpx
import pytest

from cowork import app_secret
from cowork.api.v1.permissions import WindowProof
from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.factory import events as ev
from cowork.factory.contract import (
    FACTORY_COORDINATOR_PATH,
    FACTORY_SIGNED_IN_HEADER,
    SESSION_PICKS_EFFORT_REQUIRED,
    SESSION_PICKS_LOCKED,
    SESSION_PICKS_PATH,
    GoCheckRequest,
    HostedTabExit,
    RelaunchAnswer,
    RelaunchRequest,
)
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after, stream_position
from cowork.factory.go_records import GoPick
from cowork.factory.hosted_tabs import record_exit, record_spawned
from cowork.factory.launches import use_go
from cowork.factory.models import FactoryHostedTab
from cowork.factory.notifier import notifier_for
from cowork.factory.records import read_session_record
from cowork.factory.relaunch import _model_picked_since_turn, relaunch
from cowork.factory.session_end import end_session
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import read_transaction
from tests.factory.test_codex_tab import codex_launched
from tests.factory.test_coordinator import _start
from tests.factory.test_hosted_tab_relaunch import stop_now
from tests.factory.test_launch_go import (  # noqa: F401
    ASK, BEARER, OWNER, PICK, START_HEADERS, WINDOW, Store, _client, recorded_go, store,
)
from tests.factory.test_stop_effort import _capability, _spawned, send, turn

OPUS, SONNET, HAIKU = "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"
SIGNED_IN = {**WINDOW, FACTORY_SIGNED_IN_HEADER: "1"}
#: A go on Opus at high, with Ultracode off.
PLAIN = PICK.model_copy(update={"model": OPUS, "effort": "high", "ultracode": False})


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    """The window's account, which the route acts for."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)


@dataclass(frozen=True)
class Agent:
    capability: CapabilityRecord
    conversation: str

    @property
    def session_id(self) -> str:
        return self.capability.session_id


def launched(store: Store, *, pick: GoPick = PLAIN, resume_effort: str | None = "high", ask_id: str = ASK,
             reported_model: str | None = None) -> Agent:
    """A Start work agent from a real go, its process registered with the
    ``resume_effort`` desktop main passed it, and its conversation open."""
    recorded_go(store, pick=pick, ask_id=ask_id)
    session_id, conversation = str(uuid4()), str(uuid4())
    go = use_go(db_uri=store.db_uri, request=GoCheckRequest(
        session_id=session_id, ask_id=ask_id, telemetry="cowork", harness_version=None,
    ))
    record_spawned(db_uri=store.db_uri, session_id=session_id, expected_seq=go.launch_seq,
                   spawned=_spawned(conversation=conversation, resume_effort=resume_effort))
    capability = _capability(store=store, session_id=session_id, launch_seq=go.launch_seq)
    send(capability=capability, kind="SessionStart", conversation=conversation, source="startup", model=reported_model)
    return Agent(capability=capability, conversation=conversation)


def quit_and_relaunch(store: Store, agent: Agent) -> RelaunchAnswer:
    """Cowork quits, and its next start asks to restore the agent."""
    record_exit(db_uri=store.db_uri, session_id=agent.session_id, expected_seq=agent.capability.scope.launch_seq,
                exited=HostedTabExit(quitting=True, pid=42, exit_code=0))
    return relaunch(
        db_uri=store.db_uri, owner=OWNER, session_id=agent.session_id, expected_seq=agent.capability.scope.launch_seq,
        request=RelaunchRequest(intent="restore", harness_version=None, telemetry="cowork"),
    )


def respawned(store: Store, agent: Agent, answer: RelaunchAnswer, *, reported_model: str | None = None) -> Agent:
    """The relaunched process registers with the effort the answer passed, as desktop main's resume does, and opens
    the same conversation."""
    record_spawned(db_uri=store.db_uri, session_id=agent.session_id, expected_seq=answer.launch_seq,
                   spawned=_spawned(conversation=agent.conversation, resume_effort=answer.resume_effort))
    capability = _capability(store=store, session_id=agent.session_id, launch_seq=answer.launch_seq)
    send(capability=capability, kind="SessionStart", conversation=agent.conversation, source="resume", model=reported_model)
    return Agent(capability=capability, conversation=agent.conversation)


def restored(store: Store, agent: Agent) -> tuple[RelaunchAnswer, Agent]:
    answer = quit_and_relaunch(store, agent)
    return answer, respawned(store, agent, answer)


def stop(agent: Agent, level: str) -> None:
    """One turn of the agent's process, whose Stop reports ``level``."""
    turn(capability=agent.capability, conversation=agent.conversation, effort={"level": level})


async def coordinator(store: Store) -> Agent:
    """The project's coordinator from the panel's start card and its go, its
    process registered and its first turn ended at high."""
    async with _client() as client:
        opened = await client.post(FACTORY_COORDINATOR_PATH, headers=START_HEADERS, json=_start(store.project_id))
    assert opened.status_code == 201, opened.text
    session_id, conversation = str(uuid4()), str(uuid4())
    go = use_go(db_uri=store.db_uri, request=GoCheckRequest(
        session_id=session_id, ask_id=opened.json()["proposal_ask_id"], telemetry="cowork", harness_version=None,
    ))
    record_spawned(db_uri=store.db_uri, session_id=session_id, expected_seq=go.launch_seq,
                   spawned=_spawned(conversation=conversation, resume_effort="high"))
    capability = CapabilityRecord(purpose="hooks", session_id=session_id, scope=SessionScope(
        db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id, work_item_id=None,
        harness="claude_code", flow_agent="coordinator", launch_mode="own_login", launch_seq=go.launch_seq,
    ))
    send(capability=capability, kind="SessionStart", conversation=conversation, source="startup")
    agent = Agent(capability=capability, conversation=conversation)
    stop(agent, "high")
    return agent


async def put(client: httpx.AsyncClient, session_id: str, body: dict, headers: dict = SIGNED_IN) -> httpx.Response:
    return await client.put(SESSION_PICKS_PATH.format(session_id=session_id), headers=headers, json=body)


async def picked(*, store: Store, agent: Agent, model: str | None = None, effort: str | None,
                 ultracode: bool) -> dict:
    """The composer's whole pick, saved: a null model keeps the agent's, and a null effort is Default effort."""
    async with _client() as client:
        response = await put(client, agent.session_id, {"model": model, "effort": effort, "ultracode": ultracode})
    assert response.status_code == 200, response.text
    return response.json()


def tab_of(store: Store, agent: Agent) -> FactoryHostedTab:
    with read_transaction(db_uri=store.db_uri) as db:
        return db.get(FactoryHostedTab, agent.session_id)


def row_pick(store: Store, session_id: str) -> tuple[str | None, str | None, bool]:
    """The agent's pick on its Agents row, which the Inbox row carries."""
    (row,) = [row for row in read_factory_state(db_uri=store.db_uri).sessions if row.session_id == session_id]
    return row.pick.model, row.pick.effort, row.pick.ultracode


def window_events(store: Store, session_id: str) -> list[tuple[str, dict]]:
    return [(row.kind, row.data) for row in events_after(db_uri=store.db_uri, after=0)
            if row.session_id == session_id and row.source == "window"]


def sidecar_effort_changes(store: Store, session_id: str) -> list[dict]:
    return [row.data for row in events_after(db_uri=store.db_uri, after=0)
            if row.session_id == session_id and row.source == "sidecar" and row.kind == "effort.changed"]


def state_of(store: Store, session_id: str) -> str:
    (row,) = [row for row in read_factory_state(db_uri=store.db_uri).sessions if row.session_id == session_id]
    return row.state


def last_seq(store: Store) -> int:
    return stream_position(db_uri=store.db_uri).last_seq


# The route.


async def test_a_pick_moves_the_agents_row_and_the_tab_and_answers_the_saved_picks(store):
    agent = launched(store)
    stop(agent, "high")
    answer = await picked(store=store, agent=agent, model=SONNET, effort="max", ultracode=True)

    assert answer == {"model": SONNET, "effort": "max", "ultracode": True}
    assert row_pick(store, agent.session_id) == (SONNET, "max", True)
    tab = tab_of(store, agent)
    assert (tab.resume_effort, tab.ultracode) == ("max", True)
    assert window_events(store, agent.session_id) == [
        ("model.changed", {"from_model": OPUS, "to_model": SONNET, "by": "window"}),
        # The process still runs at high, which its Stops go on reporting.
        ("effort.changed", {"from_effort": "high", "to_effort": "max", "ultracode": True, "running_effort": "high"}),
    ]


@pytest.mark.parametrize("body", [
    {"model": OPUS, "effort": "high", "ultracode": False},
    {"model": None, "effort": "high", "ultracode": False},
], ids=["the-same-picks", "a-null-model-keeps-the-model"])
async def test_a_write_that_changes_nothing_stores_nothing(store, body):
    agent = launched(store)
    before = last_seq(store)
    async with _client() as client:
        response = await put(client, agent.session_id, body)
    assert (response.status_code, response.json()) == (200, {"model": OPUS, "effort": "high", "ultracode": False})
    assert last_seq(store) == before
    tab = tab_of(store, agent)
    assert (tab.resume_effort, tab.ultracode) == ("high", False)


async def test_default_effort_stays_default(store):
    """An agent launched on Default effort keeps it through a model pick, and its resume passes no ``--effort``."""
    agent = launched(store, pick=PLAIN.model_copy(update={"effort": None}), resume_effort=None)
    stop(agent, "medium")
    answer = await picked(store=store, agent=agent, model=SONNET, effort=None, ultracode=False)
    assert answer == {"model": SONNET, "effort": None, "ultracode": False}
    assert [kind for kind, _ in window_events(store, agent.session_id)] == ["model.changed"]
    assert tab_of(store, agent).resume_effort is None
    resumed, _ = restored(store, agent)
    assert (resumed.resume_model, resumed.resume_effort) == (SONNET, None)


async def test_a_model_pick_changes_only_the_model(store):
    agent = launched(store)
    answer = await picked(store=store, agent=agent, model=SONNET, effort="high", ultracode=False)
    assert answer == {"model": SONNET, "effort": "high", "ultracode": False}
    assert [kind for kind, _ in window_events(store, agent.session_id)] == ["model.changed"]
    assert (tab_of(store, agent).resume_effort, tab_of(store, agent).ultracode) == ("high", False)


async def test_an_effort_pick_changes_only_the_effort(store):
    agent = launched(store)
    answer = await picked(store=store, agent=agent, effort="low", ultracode=False)
    assert answer == {"model": OPUS, "effort": "low", "ultracode": False}
    assert window_events(store, agent.session_id) == [
        ("effort.changed", {"from_effort": "high", "to_effort": "low", "ultracode": False, "running_effort": "high"}),
    ]
    assert tab_of(store, agent).resume_effort == "low"


async def test_a_null_effort_is_default_effort_and_the_resume_passes_no_effort(store):
    """A switch to a model with no effort levels: the composer sends a null effort, which is Default effort, not
    the effort the agent had."""
    agent = launched(store, pick=PLAIN.model_copy(update={"effort": "max"}), resume_effort="max")
    stop(agent, "max")
    answer = await picked(store=store, agent=agent, model=HAIKU, effort=None, ultracode=False)

    assert answer == {"model": HAIKU, "effort": None, "ultracode": False}
    assert row_pick(store, agent.session_id) == (HAIKU, None, False)
    assert tab_of(store, agent).resume_effort is None
    assert window_events(store, agent.session_id)[-1] == (
        "effort.changed", {"from_effort": "max", "to_effort": None, "ultracode": False, "running_effort": "max"},
    )
    resumed, _ = restored(store, agent)
    # Desktop main passes ``--effort`` only for a resume effort, so the resume passes none.
    assert (resumed.resume_model, resumed.effort, resumed.resume_effort) == (HAIKU, None, None)
    assert resumed.ultracode is False
    relaunched = [row for row in events_after(db_uri=store.db_uri, after=0)
                  if row.kind == "session.launching" and row.session_id == agent.session_id][-1]
    assert (relaunched.data["model"], relaunched.data["effort"]) == (HAIKU, None)


async def test_only_the_signed_in_accounts_agent_takes_a_pick(store, monkeypatch):
    agent = launched(store)
    before = last_seq(store)
    body = {"model": SONNET, "effort": None, "ultracode": False}
    async with _client() as client:
        unknown = await put(client, str(uuid4()), body)
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "someone-else")
        others = await put(client, agent.session_id, body)
        malformed = await put(client, "not-a-session", body)
    assert (unknown.status_code, unknown.json()) == (404, {"detail": "session_not_found"})
    assert (others.status_code, others.json()) == (404, {"detail": "session_not_found"})
    assert malformed.status_code == 422
    assert last_seq(store) == before


async def test_a_signed_out_window_gets_401(store, monkeypatch):
    agent = launched(store)
    before = last_seq(store)
    body = {"model": SONNET, "effort": None, "ultracode": False}
    async with _client() as client:
        # The window sends the signed-in account's assertion only for a document of the running store.
        unasserted = await put(client, agent.session_id, body, headers=WINDOW)
        # The owner check runs before the body's validation, so a signed-out window never learns what it refuses.
        unasserted_bad_body = await put(client, agent.session_id, {"effort": "ultra"}, headers=WINDOW)
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "")
        signed_out = await put(client, agent.session_id, body)
    assert (unasserted.status_code, unasserted.json()) == (401, {"detail": "factory_assertion_required"})
    assert (unasserted_bad_body.status_code, unasserted_bad_body.json()) == (
        401, {"detail": "factory_assertion_required"},
    )
    assert (signed_out.status_code, signed_out.json()) == (401, {"detail": "signed_in_account_required"})
    assert last_seq(store) == before


async def test_only_the_window_saves_a_pick(store):
    """Agent code on the same machine holds the bearer token, never the window proof."""
    agent = launched(store)
    before = last_seq(store)
    body = {"model": SONNET, "effort": None, "ultracode": False}
    wrong = {**SIGNED_IN, app_secret.WINDOW_PROOF_HEADER: "d" * 64}
    async with _client() as client:
        for headers in ({**BEARER, FACTORY_SIGNED_IN_HEADER: "1"}, wrong):
            refused = await put(client, agent.session_id, body, headers=headers)
            assert (refused.status_code, refused.json()) == (403, {"detail": WindowProof.REFUSAL})
    assert last_seq(store) == before


@pytest.mark.parametrize("harness", ["codex_tab", "codex_engine", "anton"])
async def test_another_harnesses_agent_keeps_its_picks(store, harness):
    """A Codex tab's composer shows its picks locked, and the engine and Anton save theirs on their own paths."""
    session_id = str(uuid4())
    append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        user_id=OWNER, project_id=store.project_id, session_id=session_id, harness=harness, source="launcher",
        data=ev.SessionLaunchingData(name="build-1", flow_agent="build", mode="manual", model="gpt-5", effort="high"),
    ))
    before = last_seq(store)
    async with _client() as client:
        refused = await put(client, session_id, {"model": "gpt-6", "effort": "low", "ultracode": False})
    assert (refused.status_code, refused.json()) == (409, {"detail": SESSION_PICKS_LOCKED})
    assert last_seq(store) == before


async def test_a_registered_codex_tab_keeps_its_picks(store):
    """A Codex tab's process registers a hosted tab as a Claude Code agent's does, and still takes no pick here."""
    async with _client() as client:
        session_id, _ = await codex_launched(client, store)
        before = last_seq(store)
        refused = await put(client, session_id, {"model": "gpt-6", "effort": "low", "ultracode": False})
    assert (refused.status_code, refused.json()) == (409, {"detail": SESSION_PICKS_LOCKED})
    assert last_seq(store) == before


async def test_an_agent_whose_first_process_has_not_registered_keeps_its_picks(store):
    """The spawn sets the tab's resume effort from the launch, which would replace a pick saved before it."""
    recorded_go(store, pick=PLAIN)
    session_id = str(uuid4())
    use_go(db_uri=store.db_uri, request=GoCheckRequest(
        session_id=session_id, ask_id=ASK, telemetry="cowork", harness_version=None,
    ))
    before = last_seq(store)
    async with _client() as client:
        refused = await put(client, session_id, {"model": SONNET, "effort": "low", "ultracode": False})
    assert (refused.status_code, refused.json()) == (409, {"detail": SESSION_PICKS_LOCKED})
    assert last_seq(store) == before


async def test_an_agent_whose_relaunched_process_has_not_registered_keeps_its_picks_until_it_does(store):
    agent = launched(store)
    answer = quit_and_relaunch(store, agent)
    before = last_seq(store)
    async with _client() as client:
        refused = await put(client, agent.session_id, {"model": SONNET, "effort": "low", "ultracode": False})
    assert (refused.status_code, refused.json()) == (409, {"detail": SESSION_PICKS_LOCKED})
    assert last_seq(store) == before
    respawned(store, agent, answer)
    assert (await picked(store=store, agent=agent, effort="low", ultracode=False))["effort"] == "low"


async def test_a_pick_after_a_relaunch_that_never_started_is_taken_by_the_next_resume(store):
    """A relaunch whose process fails before it registers ends its launch, so no spawn follows to replace the pick,
    and the user can change the pick that the failed launch ran on before Resume."""
    agent = launched(store)
    answer = quit_and_relaunch(store, agent)
    record_exit(db_uri=store.db_uri, session_id=agent.session_id, expected_seq=answer.launch_seq,
                exited=HostedTabExit(quitting=False, pid=None, exit_code=None))
    await picked(store=store, agent=agent, model=SONNET, effort="low", ultracode=False)
    resumed = relaunch(
        db_uri=store.db_uri, owner=OWNER, session_id=agent.session_id, expected_seq=answer.launch_seq,
        request=RelaunchRequest(intent="resume", harness_version=None, telemetry="cowork"),
    )
    assert (resumed.resume_model, resumed.resume_effort) == (SONNET, "low")


async def test_a_done_agents_row_takes_no_pick(store):
    """After End agent, the row takes no event, so a pick could never show or reach a Reopen."""
    agent = launched(store)
    end_session(db_uri=store.db_uri, session_id=agent.session_id)
    before = last_seq(store)
    async with _client() as client:
        refused = await put(client, agent.session_id, {"model": SONNET, "effort": None, "ultracode": False})
    assert (refused.status_code, refused.json()) == (409, {"detail": SESSION_PICKS_LOCKED})
    assert last_seq(store) == before


async def test_a_running_coordinator_keeps_its_picks(store):
    """The coordinator's picks stay as they are while its newest launch is open: running, Stopped, whose process
    Stop keeps, and after a quit that leaves the launch for a restore."""
    agent = await coordinator(store)
    body = {"model": SONNET, "effort": "max", "ultracode": False}
    async with _client() as client:
        for step in ("running", "stopped", "quit"):
            if step == "stopped":
                await stop_now(client=client, agent=agent)
                assert state_of(store, agent.session_id) == "stopped"
            if step == "quit":
                record_exit(db_uri=store.db_uri, session_id=agent.session_id,
                            expected_seq=agent.capability.scope.launch_seq,
                            exited=HostedTabExit(quitting=True, pid=42, exit_code=0))
            before = last_seq(store)
            refused = await put(client, agent.session_id, body)
            assert (refused.status_code, refused.json()) == (409, {"detail": SESSION_PICKS_LOCKED}), step
            assert last_seq(store) == before
    assert row_pick(store, agent.session_id) == (OPUS, "high", False)
    assert tab_of(store, agent).resume_effort == "high"


async def test_a_coordinator_whose_launch_ended_takes_a_pick_for_its_resume(store):
    """A coordinator whose process exited on a failure has no open launch, so its pick waits for the user's Resume."""
    agent = await coordinator(store)
    record_exit(db_uri=store.db_uri, session_id=agent.session_id, expected_seq=agent.capability.scope.launch_seq,
                exited=HostedTabExit(quitting=False, pid=42, exit_code=1))
    assert state_of(store, agent.session_id) == "failed"
    answer = await picked(store=store, agent=agent, model=SONNET, effort="max", ultracode=False)
    assert answer == {"model": SONNET, "effort": "max", "ultracode": False}
    resumed = relaunch(
        db_uri=store.db_uri, owner=OWNER, session_id=agent.session_id, expected_seq=agent.capability.scope.launch_seq,
        request=RelaunchRequest(intent="resume", harness_version=None, telemetry="cowork"),
    )
    assert (resumed.flow_agent, resumed.resume_model, resumed.resume_effort) == ("coordinator", SONNET, "max")


@pytest.mark.parametrize("body", [
    {"model": None, "effort": "ultra", "ultracode": False},
    {"model": None, "effort": "none", "ultracode": False},
    {"model": "--x y", "effort": None, "ultracode": False},
    {"model": "opus; rm -rf ~", "effort": None, "ultracode": False},
    {"model": None, "effort": None, "ultracode": "yes"},
    {"model": None, "effort": None},
    {"model": None, "effort": None, "ultracode": False, "mode": "auto"},
], ids=["codex-effort", "engine-effort", "flag-model", "shell-model", "text-ultracode", "no-ultracode", "extra-field"])
async def test_a_pick_claude_code_does_not_take_is_refused(store, body):
    agent = launched(store)
    before = last_seq(store)
    async with _client() as client:
        refused = await put(client, agent.session_id, body)
    assert refused.status_code == 422, refused.text
    assert last_seq(store) == before


# The effort guard: a Stop at the level the process ran at keeps the pick.


async def test_a_stop_at_the_level_the_process_ran_at_keeps_the_pick_until_the_resume(store):
    agent = launched(store)
    stop(agent, "high")
    await picked(store=store, agent=agent, effort="max", ultracode=False)
    stop(agent, "high")
    stop(agent, "high")
    assert tab_of(store, agent).resume_effort == "max"

    answer, resumed = restored(store, agent)
    assert answer.resume_effort == "max"
    # The resumed process runs at the pick, and the user's /effort after it still clears it.
    stop(resumed, "max")
    assert tab_of(store, resumed).resume_effort == "max"
    stop(resumed, "low")
    assert tab_of(store, resumed).resume_effort is None


async def test_the_users_effort_after_the_pick_clears_it(store):
    """The user's own ``/effort`` in the terminal is the newer pick, so the conversation keeps its level."""
    agent = launched(store)
    await picked(store=store, agent=agent, effort="max", ultracode=False)
    stop(agent, "low")
    assert tab_of(store, agent).resume_effort is None
    answer, _ = restored(store, agent)
    assert answer.resume_effort is None


async def test_a_pick_after_the_users_effort_keeps_the_level_its_stop_reported(store):
    """The user's ``/effort low`` cleared the resume effort, and its Stop says the process runs at low."""
    agent = launched(store)
    stop(agent, "low")
    assert tab_of(store, agent).resume_effort is None
    await picked(store=store, agent=agent, effort="max", ultracode=False)
    assert window_events(store, agent.session_id)[-1][1]["running_effort"] == "low"
    stop(agent, "low")
    assert tab_of(store, agent).resume_effort == "max"
    # A level the process didn't run at when the pick was saved is the user's /effort since.
    stop(agent, "medium")
    assert tab_of(store, agent).resume_effort is None


async def test_a_users_effort_right_after_the_pick_clears_it_at_its_first_stop(store):
    agent = launched(store)
    stop(agent, "low")
    await picked(store=store, agent=agent, effort="max", ultracode=False)
    stop(agent, "medium")
    assert tab_of(store, agent).resume_effort is None


async def test_a_second_pick_keeps_the_level_the_process_launched_at(store):
    """No Stop came between the picks, so the process still runs at its launch's level, not at the first pick."""
    agent = launched(store)
    await picked(store=store, agent=agent, effort="max", ultracode=False)
    await picked(store=store, agent=agent, effort="xhigh", ultracode=False)
    assert [(data["from_effort"], data["running_effort"]) for _, data in window_events(store, agent.session_id)] == [
        ("high", "high"), ("max", "high"),
    ]
    stop(agent, "high")
    assert tab_of(store, agent).resume_effort == "xhigh"


async def test_a_pick_on_a_launch_of_no_known_level_takes_the_first_stops_level(store):
    """A launch with no ``--effort``, before any Stop: no record says the process's level, so the first Stop after
    the pick says it. A later Stop at another level is the user's ``/effort``."""
    agent = launched(store, pick=PLAIN.model_copy(update={"effort": None}), resume_effort=None)
    await picked(store=store, agent=agent, effort="max", ultracode=False)
    assert "running_effort" not in window_events(store, agent.session_id)[-1][1]
    stop(agent, "medium")
    stop(agent, "medium")
    assert tab_of(store, agent).resume_effort == "max"
    assert sidecar_effort_changes(store, agent.session_id) == []
    stop(agent, "low")
    assert tab_of(store, agent).resume_effort is None


async def test_a_users_effort_typed_before_a_pick_in_the_same_turn_moves_the_row_to_the_stops_level(store):
    """The user types ``/effort low`` and sends a prompt, then picks Max during that turn. The save records the last
    Stop's high as the level the process runs at, so the turn's Stop at low reads as a ``/effort`` since the pick and
    clears it. The sidecar then moves the row's pick to low with Ultracode off, which is what the resume passes."""
    agent = launched(store)
    stop(agent, "high")
    send(capability=agent.capability, kind="UserPromptSubmit", conversation=agent.conversation, prompt="go on")
    await picked(store=store, agent=agent, effort="max", ultracode=True)
    assert window_events(store, agent.session_id)[-1][1]["running_effort"] == "high"
    assert row_pick(store, agent.session_id) == (OPUS, "max", True)

    send(capability=agent.capability, kind="Stop", conversation=agent.conversation, effort={"level": "low"})
    tab = tab_of(store, agent)
    assert (tab.resume_effort, tab.ultracode) == (None, False)
    assert row_pick(store, agent.session_id) == (OPUS, "low", False)
    assert sidecar_effort_changes(store, agent.session_id) == [
        {"from_effort": "max", "to_effort": "low", "ultracode": False},
    ]
    answer, _ = restored(store, agent)
    assert (answer.effort, answer.resume_effort, answer.ultracode) == ("low", None, False)


async def test_a_pick_before_a_launchs_first_stop_survives_a_users_effort_typed_after_it(store):
    """A launch with no ``--effort`` and no Stop yet: no record says the level the process runs at, so the first
    Stop after the pick says it, a ``/effort low`` typed after the pick included. The pick stays, and the row keeps
    showing it."""
    agent = launched(store, pick=PLAIN.model_copy(update={"effort": None}), resume_effort=None)
    await picked(store=store, agent=agent, effort="max", ultracode=False)
    stop(agent, "low")
    assert tab_of(store, agent).resume_effort == "max"
    assert row_pick(store, agent.session_id) == (OPUS, "max", False)
    assert sidecar_effort_changes(store, agent.session_id) == []
    answer, _ = restored(store, agent)
    assert answer.resume_effort == "max"


async def test_a_users_effort_after_a_launch_pick_moves_the_row(store):
    """A ``/effort`` after the go's own pick clears the resume effort, and the row shows the level the agent runs at."""
    agent = launched(store)
    stop(agent, "low")
    assert tab_of(store, agent).resume_effort is None
    assert sidecar_effort_changes(store, agent.session_id) == [
        {"from_effort": "high", "to_effort": "low", "ultracode": False},
    ]
    assert row_pick(store, agent.session_id) == (OPUS, "low", False)


async def test_a_users_effort_on_a_default_effort_agent_moves_the_row(store):
    """The first Stop says the level Default effort runs at and moves nothing. A later Stop at another level is a
    ``/effort``, but one of a turn at a level of its own is not."""
    agent = launched(store, pick=PLAIN.model_copy(update={"effort": None}), resume_effort=None)
    stop(agent, "high")
    turn(capability=agent.capability, conversation=agent.conversation, effort={"level": "xhigh"},
         prompt="ultrathink: why does the retry loop stall?")
    assert row_pick(store, agent.session_id) == (OPUS, None, False)
    stop(agent, "medium")
    assert row_pick(store, agent.session_id) == (OPUS, "medium", False)
    assert tab_of(store, agent).resume_effort is None
    stop(agent, "medium")
    assert len(sidecar_effort_changes(store, agent.session_id)) == 1


async def test_a_turn_at_a_level_of_its_own_says_nothing_of_the_level_at_the_pick(store):
    """The newest Stop ran an ``ultrathink`` turn at xhigh, which the next turn drops, so the process runs at the
    medium of the Stop before it."""
    agent = launched(store, pick=PLAIN.model_copy(update={"effort": None}), resume_effort=None)
    stop(agent, "medium")
    turn(capability=agent.capability, conversation=agent.conversation, effort={"level": "xhigh"},
         prompt="ultrathink: why does the retry loop stall?")
    await picked(store=store, agent=agent, effort="max", ultracode=False)
    assert window_events(store, agent.session_id)[-1][1]["running_effort"] == "medium"
    stop(agent, "medium")
    assert tab_of(store, agent).resume_effort == "max"


# The model guard: a turn of the process that ran when the pick was saved replied on the older model.


async def test_a_turn_of_the_running_process_keeps_the_model_pick_until_a_resume_runs_on_it(store):
    agent = launched(store)
    await picked(store=store, agent=agent, model=SONNET, effort="high", ultracode=False)
    stop(agent, "high")
    stop(agent, "high")

    answer, resumed = restored(store, agent)
    assert (answer.model, answer.resume_model) == (SONNET, SONNET)
    # A restore that no turn followed passes the pick again.
    answer, resumed = restored(store, resumed)
    assert answer.resume_model == SONNET
    # A turn of a process that started with --model replies on the pick, which the conversation then carries.
    stop(resumed, "high")
    answer, _ = restored(store, resumed)
    assert (answer.model, answer.resume_model) == (SONNET, None)


async def test_a_model_pick_no_launch_took_yet_is_still_the_one_to_pass(store):
    """Before any launch followed the pick, only the running process's turns can have replied, and they ran
    on the older model."""
    agent = launched(store)
    await picked(store=store, agent=agent, model=SONNET, effort="high", ultracode=False)
    stop(agent, "high")
    with read_transaction(db_uri=store.db_uri) as db:
        conversation = db.get(FactoryHostedTab, agent.session_id).harness_session_id
        assert _model_picked_since_turn(
            session=db, session_id=agent.session_id, harness_session_id=conversation, model=SONNET,
        ) == SONNET


async def test_the_users_model_after_the_pick_is_the_one_the_resume_takes(store):
    agent = launched(store)
    await picked(store=store, agent=agent, model=SONNET, effort="high", ultracode=False)
    send(capability=agent.capability, kind="PostModelSwitch", conversation=agent.conversation,
         from_model=OPUS, to_model="claude-haiku-5-5", source="command")
    assert row_pick(store, agent.session_id)[0] == "claude-haiku-5-5"
    answer, _ = restored(store, agent)
    assert answer.resume_model == "claude-haiku-5-5"


# The resume after a pick.


async def test_the_resume_after_a_pick_passes_the_picked_model_effort_and_ultracode(store):
    agent = launched(store)
    stop(agent, "high")
    await picked(store=store, agent=agent, model=SONNET, effort="xhigh", ultracode=True)
    stop(agent, "high")

    answer, resumed = restored(store, agent)
    assert (answer.model, answer.resume_model) == (SONNET, SONNET)
    assert (answer.effort, answer.resume_effort, answer.ultracode) == ("xhigh", "xhigh", True)
    relaunched = [row for row in events_after(db_uri=store.db_uri, after=0)
                  if row.kind == "session.launching" and row.session_id == agent.session_id][-1]
    assert (relaunched.data["model"], relaunched.data["effort"], relaunched.data["ultracode"]) == (SONNET, "xhigh", True)
    tab = tab_of(store, resumed)
    assert (tab.resume_effort, tab.ultracode) == ("xhigh", True)
    assert row_pick(store, agent.session_id) == (SONNET, "xhigh", True)


# Ultracode rides on the effort: desktop main passes it only beside a resume effort.


async def test_ultracode_turned_on_after_the_users_effort_takes_the_effort_the_composer_sends(store):
    """The user's ``/effort low`` cleared the resume effort, and the composer sends the effort it shows."""
    agent = launched(store)
    stop(agent, "low")
    assert tab_of(store, agent).resume_effort is None
    answer = await picked(store=store, agent=agent, effort="high", ultracode=True)
    assert answer == {"model": OPUS, "effort": "high", "ultracode": True}
    assert (tab_of(store, agent).resume_effort, tab_of(store, agent).ultracode) == ("high", True)
    resumed, _ = restored(store, agent)
    assert (resumed.resume_effort, resumed.ultracode) == ("high", True)


async def test_ultracode_on_a_default_effort_takes_the_level_the_process_runs_at(store):
    """The level stays through a later pick on Default effort, until Ultracode goes off and Default effort passes
    no level at all."""
    agent = launched(store, pick=PLAIN.model_copy(update={"effort": None}), resume_effort=None)
    stop(agent, "medium")
    answer = await picked(store=store, agent=agent, effort=None, ultracode=True)
    assert answer == {"model": OPUS, "effort": None, "ultracode": True}
    assert tab_of(store, agent).resume_effort == "medium"
    resumed, agent = restored(store, agent)
    assert (resumed.resume_effort, resumed.ultracode) == ("medium", True)

    answer = await picked(store=store, agent=agent, model=SONNET, effort=None, ultracode=True)
    assert answer == {"model": SONNET, "effort": None, "ultracode": True}
    assert (tab_of(store, agent).resume_effort, tab_of(store, agent).ultracode) == ("medium", True)
    answer = await picked(store=store, agent=agent, model=SONNET, effort=None, ultracode=False)
    assert answer == {"model": SONNET, "effort": None, "ultracode": False}
    assert (tab_of(store, agent).resume_effort, tab_of(store, agent).ultracode) == (None, False)
    resumed, _ = restored(store, agent)
    assert (resumed.resume_effort, resumed.ultracode) == (None, False)


async def test_ultracode_with_no_level_to_ride_on_is_refused_until_the_write_names_an_effort(store):
    """A launch with no ``--effort`` and no Stop yet: no level is known for Ultracode to ride on, so the write gets
    422 and saves nothing, and the composer asks the user to pick an effort."""
    agent = launched(store, pick=PLAIN.model_copy(update={"effort": None}), resume_effort=None)
    before = last_seq(store)
    async with _client() as client:
        refused = await put(client, agent.session_id, {"model": SONNET, "effort": None, "ultracode": True})
    assert (refused.status_code, refused.json()) == (422, {"detail": SESSION_PICKS_EFFORT_REQUIRED})
    # The refusal saves nothing, the model pick in the same write included.
    assert last_seq(store) == before
    assert row_pick(store, agent.session_id) == (OPUS, None, False)
    assert (tab_of(store, agent).resume_effort, tab_of(store, agent).ultracode) == (None, False)

    answer = await picked(store=store, agent=agent, model=SONNET, effort="high", ultracode=True)
    assert answer == {"model": SONNET, "effort": "high", "ultracode": True}
    resumed, _ = restored(store, agent)
    assert (resumed.resume_model, resumed.resume_effort, resumed.ultracode) == (SONNET, "high", True)


async def test_a_move_to_default_effort_with_ultracode_on_is_refused(store):
    """Default effort passes no ``--effort``. The level the process runs at is the old pick's, not Default's, so
    Ultracode has no level to ride on."""
    agent = launched(store, pick=PLAIN.model_copy(update={"effort": "xhigh", "ultracode": True}), resume_effort="xhigh")
    stop(agent, "xhigh")
    before = last_seq(store)
    async with _client() as client:
        refused = await put(client, agent.session_id, {"model": OPUS, "effort": None, "ultracode": True})
    assert (refused.status_code, refused.json()) == (422, {"detail": SESSION_PICKS_EFFORT_REQUIRED})
    assert last_seq(store) == before
    assert row_pick(store, agent.session_id) == (OPUS, "xhigh", True)
    assert (tab_of(store, agent).resume_effort, tab_of(store, agent).ultracode) == ("xhigh", True)

    answer = await picked(store=store, agent=agent, effort=None, ultracode=False)
    assert answer == {"model": OPUS, "effort": None, "ultracode": False}
    assert tab_of(store, agent).resume_effort is None


async def test_ultracode_turned_off_leaves_the_resume_effort(store):
    agent = launched(store, pick=PLAIN.model_copy(update={"effort": "xhigh", "ultracode": True}), resume_effort="xhigh")
    stop(agent, "xhigh")
    answer = await picked(store=store, agent=agent, effort="xhigh", ultracode=False)
    assert answer == {"model": OPUS, "effort": "xhigh", "ultracode": False}
    assert (tab_of(store, agent).resume_effort, tab_of(store, agent).ultracode) == ("xhigh", False)
    resumed, _ = restored(store, agent)
    assert (resumed.resume_effort, resumed.ultracode) == ("xhigh", False)


# An agent's other states, other agents and the open streams.


async def test_a_pick_on_an_agent_stopped_with_stop_reaches_its_resume(store):
    """Stop keeps the process, so the launch stays open and the pick waits for the user's Resume after a quit."""
    agent = launched(store)
    stop(agent, "high")
    async with _client() as client:
        await stop_now(client=client, agent=agent)
    assert state_of(store, agent.session_id) == "stopped"
    answer = await picked(store=store, agent=agent, model=SONNET, effort="max", ultracode=False)
    assert answer == {"model": SONNET, "effort": "max", "ultracode": False}
    assert state_of(store, agent.session_id) == "stopped"

    record_exit(db_uri=store.db_uri, session_id=agent.session_id, expected_seq=agent.capability.scope.launch_seq,
                exited=HostedTabExit(quitting=True, pid=42, exit_code=0))
    resumed = relaunch(
        db_uri=store.db_uri, owner=OWNER, session_id=agent.session_id, expected_seq=agent.capability.scope.launch_seq,
        request=RelaunchRequest(intent="resume", harness_version=None, telemetry="cowork"),
    )
    assert (resumed.resume_model, resumed.resume_effort) == (SONNET, "max")
    respawned(store, agent, resumed)
    assert tab_of(store, agent).resume_effort == "max"
    assert row_pick(store, agent.session_id) == (SONNET, "max", False)


async def test_a_pick_on_an_agent_a_quit_interrupted_reaches_its_restore(store):
    """A quit in the middle of a turn interrupts the agent, and the next start restores it with the pick. The
    restored agent reads Idle, offering Continue until its next turn, and takes a pick for the resume after."""
    agent = launched(store)
    stop(agent, "high")
    send(capability=agent.capability, kind="UserPromptSubmit", conversation=agent.conversation, prompt="go on")
    record_exit(db_uri=store.db_uri, session_id=agent.session_id, expected_seq=agent.capability.scope.launch_seq,
                exited=HostedTabExit(quitting=True, pid=42, exit_code=0))
    assert state_of(store, agent.session_id) == "interrupted"
    answer = await picked(store=store, agent=agent, model=SONNET, effort="max", ultracode=False)
    assert answer == {"model": SONNET, "effort": "max", "ultracode": False}

    restore = relaunch(
        db_uri=store.db_uri, owner=OWNER, session_id=agent.session_id, expected_seq=agent.capability.scope.launch_seq,
        request=RelaunchRequest(intent="restore", harness_version=None, telemetry="cowork"),
    )
    assert (restore.resume_model, restore.resume_effort) == (SONNET, "max")
    resumed = respawned(store, agent, restore)
    assert state_of(store, agent.session_id) == "idle"
    await picked(store=store, agent=resumed, model=SONNET, effort="xhigh", ultracode=False)
    stop(resumed, "max")
    answer, _ = restored(store, resumed)
    assert (answer.resume_model, answer.resume_effort) == (None, "xhigh")


async def test_a_second_agents_effort_stays_put_while_the_first_ones_pick_changes(store):
    first = launched(store)
    second = launched(store, ask_id="next-build-2")
    stop(first, "high")
    stop(second, "high")
    await picked(store=store, agent=first, model=SONNET, effort="max", ultracode=True)
    stop(first, "high")
    stop(second, "high")

    assert row_pick(store, second.session_id) == (OPUS, "high", False)
    assert (tab_of(store, second).resume_effort, tab_of(store, second).ultracode) == ("high", False)
    assert window_events(store, second.session_id) == []
    second_answer, _ = restored(store, second)
    assert (second_answer.model, second_answer.resume_model) == (OPUS, None)
    assert (second_answer.effort, second_answer.resume_effort, second_answer.ultracode) == ("high", "high", False)
    first_answer, _ = restored(store, first)
    assert (first_answer.resume_model, first_answer.resume_effort, first_answer.ultracode) == (SONNET, "max", True)


async def test_a_save_wakes_the_open_streams_and_a_write_that_changes_nothing_does_not(store):
    agent = launched(store)
    async with notifier_for(db_uri=store.db_uri).subscribe() as stream:
        stream.clear()
        async with _client() as client:
            unchanged = await put(client, agent.session_id, {"model": OPUS, "effort": "high", "ultracode": False})
            assert unchanged.status_code == 200, unchanged.text
            assert not await stream.wait(timeout=0.2)
            saved = await put(client, agent.session_id, {"model": SONNET, "effort": "high", "ultracode": False})
            assert saved.status_code == 200, saved.text
            assert await stream.wait(timeout=2)


@pytest.mark.parametrize(("requested", "reported", "shown"), [
    ("sonnet", "claude-sonnet-5-6", "claude-sonnet-5-6"),
    ("haiku", HAIKU, HAIKU),
    ("opus", None, "opus"),
    ("sonnet", OPUS, "sonnet"),
    ("opus", "not-a-version", "opus"),
    (OPUS, "claude-opus-5-6", OPUS),
])
def test_personal_claude_shows_its_reported_release_and_records_what_started(store, requested, reported, shown):
    agent = launched(store, pick=PLAIN.model_copy(update={"model": requested}), reported_model=reported)
    assert row_pick(store, agent.session_id) == (shown, "high", False)
    record = read_session_record(db_uri=store.db_uri, session_id=agent.session_id)
    assert record.launch.launched.model == shown
    assert not window_events(store, agent.session_id)


def test_a_resume_at_the_same_time_cannot_fill_in_a_missing_first_report(store, monkeypatch):
    now = datetime.now(UTC)

    class FrozenClock:
        @staticmethod
        def now(tz):
            return now.astimezone(tz)

    monkeypatch.setattr("cowork.factory.event_stream.datetime", FrozenClock)
    agent = launched(store, pick=PLAIN.model_copy(update={"model": "opus"}))
    resumed = respawned(store, agent, quit_and_relaunch(store, agent), reported_model=OPUS)
    launches = [event for event in events_after(db_uri=store.db_uri, after=0) if event.kind == "session.launching"]
    assert [event.at for event in launches] == [now, now]
    assert row_pick(store, resumed.session_id) == (OPUS, "high", False)
    assert read_session_record(db_uri=store.db_uri, session_id=agent.session_id).launch.launched.model == "opus"


async def test_changing_family_passes_the_alias_on_resume_then_shows_the_release(store):
    agent = launched(store, pick=PLAIN.model_copy(update={"model": "opus"}), reported_model=OPUS)
    await picked(store=store, agent=agent, model="sonnet", effort="high", ultracode=False)
    answer = quit_and_relaunch(store, agent)
    assert answer.resume_model == "sonnet"
    resumed = respawned(store, agent, answer, reported_model="claude-sonnet-5-6")
    assert row_pick(store, agent.session_id) == ("claude-sonnet-5-6", "high", False)
    record = read_session_record(db_uri=store.db_uri, session_id=agent.session_id)
    assert record.launch.launched.model == OPUS

    # Quit again before a reply. The conversation still remembers Opus, so Claude must get the saved alias.
    second = quit_and_relaunch(store, resumed)
    assert (second.model, second.resume_model) == ("sonnet", "sonnet")
    resumed = respawned(store, resumed, second, reported_model="claude-sonnet-5-7")
    assert row_pick(store, agent.session_id) == ("claude-sonnet-5-7", "high", False)
    stop(resumed, "high")
    third = quit_and_relaunch(store, resumed)
    assert (third.model, third.resume_model) == ("claude-sonnet-5-7", None)
