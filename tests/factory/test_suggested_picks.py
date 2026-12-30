"""The picks an agent suggests for the next agent: the pick its ask opens on, what the ask stores, and what the
launch records."""

from typing import Any, NamedTuple
from uuid import uuid4

import pytest
from pydantic import ValidationError

from cowork.factory.ask_broker import settle_in_transaction
from cowork.factory.ask_records import SuggestedPicks
from cowork.db import session as db_session
from cowork.factory.contract import FACTORY_WORK_SETTINGS_PATH, LaunchMode
from cowork.factory.event_stream import events_after
from cowork.factory.events import HarnessPick
from cowork.factory.handoffs import HandoffError
from cowork.factory.kind_pick_contract import FACTORY_KIND_OF_WORK_PATH
from cowork.factory.models import AskRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.start_box import AgentProposal, propose_agent
from cowork.factory.suggested_picks import SuggestionRefused, runs_on_mindshub, suggested_pick
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, get_work_item
from cowork.factory.work_settings import SUGGEST_PICKS_SETTING
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.setting import Setting
from tests.factory import test_start_box
from tests.factory.test_auto_mode import (
    MINDSHUB, OWN_CODEX_ENGINE, OWN_MINDSHUB, _card, _opened_on, _own_picks, _repository, _sign_off_ask,
    anton_on_own_key,
)
from tests.factory.test_auto_mode import mindshub_signed_in  # noqa: F401 - the MindsHub sign-in fixture.
from tests.factory.test_factory_mcp import caller, library_call  # noqa: F401 - the agent's MCP fixture.
from tests.factory.test_handoff_answers import _answer, _branch_start, _next_gates, _start_item
from tests.factory.test_handoffs import asks, running
from tests.factory.test_launch_go import OWNER, check
from tests.factory.test_start_box import PICK, START

api = test_start_box.api
body = test_start_box.body

OPUS = "claude-opus-5-5"
SONNET = "claude-sonnet-5-5"


def _pick(harness: str = "claude_code", *, launch_mode: LaunchMode | None = "own_login", model: str | None = OPUS,
          effort: str | None = "high", ultracode: bool = False, mode: str = "manual") -> HarnessPick:
    return HarnessPick(harness=harness, launch_mode=launch_mode, model=model, effort=effort, ultracode=ultracode,
                       mode=mode)


#: A Claude Code prefill with every pick set, on the user's own sign-in.
CLAUDE_OWN = _pick(ultracode=True)
#: The same prefill on Claude · MindsHub, in Auto.
CLAUDE_MINDSHUB = _pick(launch_mode="mindshub", ultracode=True, mode="auto")
CODEX_TAB = _pick("codex_tab", launch_mode=None, model=None, effort="medium")
ANTON = _pick("anton", launch_mode=None, model=None, effort=None)


class PickCase(NamedTuple):
    case: str
    prefill: HarnessPick
    suggested: SuggestedPicks
    suggester_on_mindshub: bool
    opens_on: HarnessPick


PICK_CASES = [
    PickCase("an effort alone keeps the prefill's harness, model, Claude path and Ultracode",
             CLAUDE_OWN, SuggestedPicks(effort="max"), True, CLAUDE_OWN.model_copy(update={"effort": "max"})),
    PickCase("a model alone keeps the rest", CLAUDE_MINDSHUB, SuggestedPicks(model=SONNET), False,
             CLAUDE_MINDSHUB.model_copy(update={"model": SONNET})),
    PickCase("Ultracode off alone keeps the rest", CLAUDE_OWN, SuggestedPicks(ultracode=False), True,
             CLAUDE_OWN.model_copy(update={"ultracode": False})),
    PickCase("Ultracode on alone keeps the rest", _pick(), SuggestedPicks(ultracode=True), True,
             _pick(ultracode=True)),
    PickCase("another harness takes its own model and effort and drops Ultracode", CLAUDE_OWN,
             SuggestedPicks(harness="codex_tab"), False, _pick("codex_tab", launch_mode=None, model=None, effort=None)),
    PickCase("Anton takes the effort it names, from its model's levels", ANTON, SuggestedPicks(effort="ultra"), True,
             ANTON.model_copy(update={"effort": "ultra"})),
    PickCase("another harness keeps the effort it names", CLAUDE_MINDSHUB,
             SuggestedPicks(harness="codex_engine", effort="ultra"), True,
             _pick("codex_engine", launch_mode=None, model=None, effort="ultra", mode="auto")),
    PickCase("Claude Code from a suggester on MindsHub runs on Claude · MindsHub", CODEX_TAB,
             SuggestedPicks(harness="claude_code"), True, _pick(launch_mode="mindshub", model=None, effort=None)),
    PickCase("Claude Code from a suggester on the user's sign-in runs on the user's sign-in", CODEX_TAB,
             SuggestedPicks(harness="claude_code"), False, _pick(model=None, effort=None)),
    PickCase("a named Claude Code keeps the prefill's own sign-in after a suggester on MindsHub",
             CLAUDE_OWN, SuggestedPicks(harness="claude_code", effort="low"), True,
             CLAUDE_OWN.model_copy(update={"effort": "low"})),
    PickCase("a named Claude Code keeps the prefill's Claude · MindsHub after a suggester on the user's sign-in",
             CLAUDE_MINDSHUB, SuggestedPicks(harness="claude_code"), False, CLAUDE_MINDSHUB),
    PickCase("no harness keeps the prefill's Claude · MindsHub after a suggester on the user's sign-in",
             CLAUDE_MINDSHUB, SuggestedPicks(effort="low"), False,
             CLAUDE_MINDSHUB.model_copy(update={"effort": "low"})),
    PickCase("no harness keeps the prefill's own sign-in after a suggester on MindsHub",
             CLAUDE_OWN, SuggestedPicks(model=SONNET), True, CLAUDE_OWN.model_copy(update={"model": SONNET})),
]


@pytest.mark.parametrize("case", PICK_CASES, ids=[case.case for case in PICK_CASES])
def test_a_suggestion_lays_each_named_pick_over_the_prefill(case: PickCase):
    opened = suggested_pick(prefill=case.prefill, suggested=case.suggested,
                            suggester_on_mindshub=case.suggester_on_mindshub)
    assert opened == case.opens_on


REFUSED_CASES = [
    ("Claude Code offers no ultra effort", CLAUDE_OWN, SuggestedPicks(effort="ultra")),
    ("Anton takes no Ultracode", ANTON, SuggestedPicks(ultracode=True)),
    ("a Codex tab takes no Ultracode", CODEX_TAB, SuggestedPicks(ultracode=True)),
    ("Codex · MindsHub takes no Ultracode", _pick("codex_engine", launch_mode=None, model=None),
     SuggestedPicks(ultracode=True)),
]


@pytest.mark.parametrize(("case", "prefill", "suggested"), REFUSED_CASES, ids=[case for case, _, _ in REFUSED_CASES])
@pytest.mark.parametrize("suggester_on_mindshub", [True, False])
def test_picks_no_start_on_the_landing_harness_takes_are_refused(case, prefill, suggested, suggester_on_mindshub):
    with pytest.raises(SuggestionRefused):
        suggested_pick(prefill=prefill, suggested=suggested, suggester_on_mindshub=suggester_on_mindshub)


#: Each harness and Claude path, whether the person's own Anthropic key is in Settings, and whether an agent there
#: runs on MindsHub. Only Anton reads the person's providers: the key moves Anton's turns onto it, and no other path.
MINDSHUB_PATHS: list[tuple[str, LaunchMode | None, bool, bool]] = [
    ("claude_code", "mindshub", False, True), ("claude_code", "own_login", False, False),
    ("claude_code", None, False, False), ("codex_engine", None, False, True), ("codex_tab", None, False, False),
    ("anton", None, False, True), ("anton", None, True, False),
    ("claude_code", "mindshub", True, True), ("codex_engine", None, True, True),
]


@pytest.mark.parametrize(("harness", "launch_mode", "own_key", "on_mindshub"), MINDSHUB_PATHS)
def test_runs_on_mindshub_for_each_harness_and_claude_path(
    factory_home, factory_work_item_project, mindshub_signed_in, harness, launch_mode, own_key, on_mindshub,
):
    if own_key:
        anton_on_own_key(factory_home)
    with read_transaction(db_uri=factory_home.db_uri) as db:
        assert runs_on_mindshub(session=db, harness=harness, launch_mode=launch_mode) is on_mindshub


# Through step_done, on a General work item whose Start work signs off and the user signs it off.

#: The ``recommended_*`` fields and ``suggested_by`` of a proposal.
SUGGESTION_FIELDS = ("recommended_harness", "recommended_model", "recommended_effort", "recommended_ultracode",
                     "suggested_by")
#: Start work's suggestion for Answer: a model and an effort, on the harness the ask opens on.
SUGGESTION = {"recommended_model": SONNET, "recommended_effort": "max"}


@pytest.fixture
def work_settings_store(factory_home, monkeypatch):
    """Point the window's settings routes at the store the Factory reads, as one database is outside tests."""
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)


async def put_work_settings(client, **settings) -> None:
    """Set the person's two settings from the window, each left out at its default."""
    saved = await client.put(FACTORY_WORK_SETTINGS_PATH, headers=START,
                             json={"suggest_picks": True, "new_work_item_mode": "manual", **settings})
    assert saved.status_code == 200, saved.text


async def _general_on_claude_code(client) -> None:
    """Remove the General kind's row, which starts its agents on Anton, so Answer's ask opens on Claude Code's
    recommendation, as tests/factory/test_handoffs.py does."""
    removed = await client.delete(f"{FACTORY_KIND_OF_WORK_PATH}/general", headers=START)
    assert removed.status_code == 204, removed.text


async def _signed_off(client, home, body, *, pick=PICK, **suggestion):
    """A new General work item whose Start work, on ``pick``, signed off with ``suggestion`` and the user signed
    off: the sign-off's card and the next-agent ask for Answer that the user's Sign off opened."""
    item_id, first = await _start_item(client, {**body, "request_id": str(uuid4()), "pick": pick}, "general")
    sign_off = _sign_off_ask(home, item_id, first, **suggestion)
    signed = await _answer(client, sign_off, "sign_off")
    assert signed.status_code == 200, signed.text
    successor, = _next_gates(home.db_uri, item_id)
    return sign_off, successor


def _start_opening(home, ask_id: str) -> dict[str, Any]:
    with read_transaction(db_uri=home.db_uri) as db:
        return db.get(AskRow, ask_id).start_opening["prefill"]


def _suggestion_of(card) -> dict[str, Any]:
    return {name: getattr(card.proposal, name) for name in SUGGESTION_FIELDS}


async def test_a_sign_offs_suggestion_opens_the_next_agents_ask_and_the_setting_drops_it(
    api, body, factory_home, work_settings_store,
):
    async with api as client:
        await _general_on_claude_code(client)
        sign_off, kept = await _signed_off(client, factory_home, body, **SUGGESTION)
        await put_work_settings(client, suggest_picks=False)
        dropped_sign_off, dropped = await _signed_off(client, factory_home, body, **SUGGESTION)

    # With the setting off, the ask opens on the prefill and stores no suggestion.
    assert dropped_sign_off.handoff.suggested is None
    unsuggested = _opened_on(dropped)
    assert unsuggested == {"harness": "claude_code", "launch_mode": "own_login", "model": OPUS, "effort": "high",
                           "ultracode": False}
    assert {**unsuggested, "mode": "manual"} == _start_opening(factory_home, dropped.ask_id)
    assert _suggestion_of(dropped) == dict.fromkeys(SUGGESTION_FIELDS)

    # With it on, the sign-off keeps the suggestion and the ask its Sign off opened opens on it.
    assert sign_off.handoff.suggested == SuggestedPicks(model=SONNET, effort="max")
    opened = _opened_on(kept)
    assert opened == {**unsuggested, "model": SONNET, "effort": "max"}
    assert _suggestion_of(kept) == {
        "recommended_harness": "claude_code", "recommended_model": SONNET, "recommended_effort": "max",
        "recommended_ultracode": False, "suggested_by": "start_work",
    }
    # The ask's start_opening stays the picks it would open on without the suggestion.
    assert _start_opening(factory_home, kept.ask_id) == _start_opening(factory_home, dropped.ask_id)
    # Each sign-off named, for the window's picks pill, the pick its Sign off's ask then opened on.
    assert sign_off.handoff.then.next_pick.model_dump() == opened
    assert dropped_sign_off.handoff.then.next_pick.model_dump() == unsuggested


async def test_a_suggested_claude_code_keeps_the_claude_path_of_the_persons_own_picks(api, body, factory_home):
    """The agent that suggests runs on the other path each time, and the card opens on the person's own."""
    async with api as client:
        await _general_on_claude_code(client)
        mindshub_sign_off, after_mindshub = await _signed_off(client, factory_home, body, pick=MINDSHUB,
                                                              recommended_harness="claude_code")
        await _own_picks(client, OWN_MINDSHUB)
        sign_in_sign_off, after_sign_in = await _signed_off(client, factory_home, body, pick=PICK,
                                                            recommended_harness="claude_code")
    assert (_opened_on(after_mindshub)["launch_mode"], _opened_on(after_sign_in)["launch_mode"]) == ("own_login", "mindshub")
    # The window's picks pill opens on the same path.
    assert mindshub_sign_off.handoff.then.next_pick.model_dump() == _opened_on(after_mindshub)
    assert sign_in_sign_off.handoff.then.next_pick.model_dump() == _opened_on(after_sign_in)


@pytest.mark.parametrize("suggestion", [
    {"recommended_effort": "ultra"}, {"recommended_ultracode": True, "recommended_harness": "codex_tab"},
], ids=["an effort the prefill's harness lacks", "Ultracode on a Codex tab"])
async def test_a_sign_offs_suggestion_no_start_takes_is_refused_to_the_agent(api, body, factory_home, suggestion):
    """A sign-off's suggestion lands on the next agent's prefill only at the user's Sign off, so picks no start
    takes are refused to the agent that sends them, as a hand-off's are, and open no sign-off the user can't give."""
    async with api as client:
        await _general_on_claude_code(client)
        item_id, first = await _start_item(client, {**body, "pick": PICK}, "general")
        with pytest.raises((HandoffError, ValidationError)) as refused:
            _sign_off_ask(factory_home, item_id, first, **suggestion)
        assert refused.type is ValidationError or str(refused.value) == "invalid_argument"
        open_asks = read_factory_state(db_uri=factory_home.db_uri).open_asks
        assert [ask for ask in open_asks if ask.work_item_id == item_id] == []


# Through step_done's hand-off, the agent's MCP call: a Build agent on Codex · MindsHub, signed off, hands off to
# Review on a Docs work item, whose kind opens Review on Claude Code on the user's own sign-in.

async def _build_ready_to_hand_off(caller, project):
    item, scope, _, token, client = running(caller, project, role="build", kind="docs")
    receipt = await library_call(client, token, "step_done", agent_step="sign_off", summary="Checks pass")
    with write_transaction(db_uri=scope.db_uri) as db:
        settle_in_transaction(session=db, row=db.get(AskRow, receipt["gate_ask_id"]), decision="sign_off",
                              source="window", answered_in="inbox")
    return item, scope, token, client


async def test_a_hand_offs_suggestion_opens_its_ask(caller, factory_work_item_project):
    item, scope, token, client = await _build_ready_to_hand_off(caller, factory_work_item_project)
    receipt = await library_call(client, token, "step_done", summary="Ready", next="review",
                                 recommended_harness="claude_code", recommended_effort="max")
    row = asks(scope)[-1]
    assert row.ask_id == receipt["gate_ask_id"]
    proposal = row.proposal
    prefill = row.start_opening["prefill"]
    assert (prefill["harness"], prefill["launch_mode"], prefill["model"], prefill["effort"]) == (
        "claude_code", "own_login", OPUS, "high",
    )
    # Review's own picks run Claude Code on the user's sign-in. The suggestion keeps that path, though Build,
    # which suggests it, runs on Codex · MindsHub.
    opened = {**prefill, "effort": "max"}
    assert proposal["flow_agent"] == "review"
    assert {name: proposal[name] for name in ("harness", "launch_mode", "model", "effort", "ultracode")} == {
        name: opened[name] for name in ("harness", "launch_mode", "model", "effort", "ultracode")
    }
    assert {name: proposal.get(name) for name in SUGGESTION_FIELDS} == {
        "recommended_harness": "claude_code", "recommended_model": prefill["model"], "recommended_effort": "max",
        "recommended_ultracode": False, "suggested_by": "build",
    }


async def test_a_suggestion_on_a_progress_report_is_refused_and_opens_nothing(caller, factory_work_item_project):
    item, scope, _, token, client = running(caller, factory_work_item_project, role="build", kind="docs")
    refused = await library_call(client, token, "step_done", agent_step="code", recommended_effort="high")
    assert refused.startswith("invalid_argument: Send recommended_harness")
    assert asks(scope) == []
    assert get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id).agent_step is None


#: The refusal the agent reads for each suggestion no start takes, with the hint that says what to send instead,
#: whether or not the suggestion names its harness.
NO_ULTRA_EFFORT = (
    "invalid_argument: claude_code offers no ultra effort. Suggest one of its own efforts, or name the harness."
)
NO_ULTRACODE = (
    "invalid_argument: Only Claude Code takes Ultracode. Leave recommended_ultracode out, or suggest claude_code."
)


@pytest.mark.parametrize(("suggestion", "refusal"), [
    ({"recommended_effort": "ultra"}, NO_ULTRA_EFFORT),
    ({"recommended_harness": "claude_code", "recommended_effort": "ultra"}, NO_ULTRA_EFFORT),
    ({"recommended_ultracode": True, "recommended_harness": "codex_tab"}, NO_ULTRACODE),
    ({"recommended_ultracode": True, "recommended_harness": "codex_engine"}, NO_ULTRACODE),
], ids=["an effort the prefill's harness lacks", "an effort the named harness lacks", "Ultracode on a Codex tab",
        "Ultracode on Codex · MindsHub"])
async def test_a_hand_offs_suggestion_no_start_takes_is_refused_and_opens_nothing(
    caller, factory_work_item_project, suggestion, refusal,
):
    item, scope, token, client = await _build_ready_to_hand_off(caller, factory_work_item_project)
    before = [row.ask_id for row in asks(scope)]
    refused = await library_call(client, token, "step_done", summary="Ready", next="review", **suggestion)
    assert refused == refusal
    assert [row.ask_id for row in asks(scope)] == before


# What the launch records.

def _launch_pick(home, session_id: str) -> dict[str, Any]:
    launching, = [event for event in events_after(db_uri=home.db_uri, after=0)
                  if event.kind == "session.launching" and event.session_id == session_id]
    return launching.data["launch"]


async def test_a_sign_off_drops_the_suggestion_when_the_settings_refuse_a_value(
    api, body, factory_home, work_settings_store,
):
    async with api as client:
        await _general_on_claude_code(client)
        with write_transaction(db_uri=factory_home.db_uri) as db:
            db.add(Setting(key=SUGGEST_PICKS_SETTING, value="sometimes"))
        sign_off, card = await _signed_off(client, factory_home, body, **SUGGESTION)
    assert sign_off.handoff.suggested is None
    assert _suggestion_of(card) == dict.fromkeys(SUGGESTION_FIELDS)


@pytest.mark.parametrize(("suggest", "change", "took"), [
    (True, {}, "recommendation"),
    (True, {"effort": "low"}, "own_pick"),
    (True, {"model": OPUS}, "own_pick"),
    (True, {"launch_mode": "mindshub"}, "own_pick"),
    (False, {}, "prefill"),
], ids=["the suggestion unchanged", "another effort", "another model", "another Claude path", "the setting off"])
async def test_the_launch_records_the_recommendation_and_what_the_user_took(
    api, body, factory_home, work_settings_store, suggest, change, took,
):
    async with api as client:
        await _general_on_claude_code(client)
        if not suggest:
            await put_work_settings(client, suggest_picks=False)
        _, card = await _signed_off(client, factory_home, body, **SUGGESTION)
        pick = {**_opened_on(card), **change}
        started = await _answer(client, card, "start", pick=pick)
        assert started.status_code == 200, started.text
        session_id = str(uuid4())
        launched = await check(client, session_id=session_id, ask_id=card.ask_id, expected_opened_seq=card.opened_seq)
        assert launched.status_code == 200, launched.text
    recorded = _launch_pick(factory_home, session_id)
    assert recorded["took"] == took
    if suggest:
        assert (recorded["recommended"], recorded["recommended_ultracode"]) == (
            {"model": SONNET, "effort": "max"}, False,
        )
    else:
        assert (recorded.get("recommended"), recorded.get("recommended_ultracode")) == (None, None)
    assert {name: recorded["launched"][name] for name in pick} == pick


@pytest.mark.parametrize("suggest", [True, False], ids=["the setting on", "the setting off"])
async def test_a_coordinators_suggestion_is_never_the_launchs_recommendation(
    api, body, factory_home, work_settings_store, suggest,
):
    """A coordinator's ``session_propose`` stores its suggestion with the proposal, with no ``suggested_by``, and
    its card opens on Claude Code's defaults with no kind of work, here its recommendation, not on the suggestion.
    A Start on the very picks it suggested is the person's own pick, so the launch records no recommendation,
    whatever the setting says."""
    item = create_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=body["project_id"],
                            item=WorkItemCreate(title="Fix the login test", work_kind="tests"))
    ask_id = propose_agent(
        db_uri=factory_home.db_uri, owner=OWNER, project_id=body["project_id"], proposed_by_session_id="coord",
        proposed_by_name="coord-alpha", proposal=AgentProposal(
            flow_agent="start_work", work_item_id=item.id, start_line="Work on the login test.",
            recommended_model=SONNET, recommended_effort="low",
        ),
    ).ask_id
    suggested = {**PICK, "model": SONNET, "effort": "low"}
    async with api as client:
        if not suggest:
            await put_work_settings(client, suggest_picks=False)
        with read_transaction(db_uri=factory_home.db_uri) as db:
            stored = db.get(AskRow, ask_id).proposal
        assert (stored["recommended_model"], stored["recommended_effort"], stored.get("suggested_by")) == (
            SONNET, "low", None,
        )
        card = _card(factory_home, ask_id)
        assert (card.proposal.model, card.proposal.effort) == (OPUS, "high")
        started = await _answer(client, card, "start", pick=suggested, memory_level=None)
        assert started.status_code == 200, started.text
        session_id = str(uuid4())
        launched = await check(client, session_id=session_id, ask_id=ask_id, expected_opened_seq=card.opened_seq)
        assert launched.status_code == 200, launched.text
    recorded = _launch_pick(factory_home, session_id)
    assert (recorded.get("recommended"), recorded.get("recommended_ultracode"), recorded["took"]) == (
        None, None, "own_pick",
    )


#: The ticket's own case: Start work suggests Claude Code with Opus at high effort for Build.
TICKET_SUGGESTION = {"recommended_harness": "claude_code", "recommended_model": OPUS, "recommended_effort": "high"}


@pytest.mark.parametrize(("change", "took"), [({}, "recommendation"), ({"model": SONNET}, "own_pick")],
                         ids=["Start on the suggested picks", "Start with another model"])
async def test_start_works_suggestion_of_claude_code_opus_at_high_for_build(
    api, body, factory_home, tmp_path, add_work_item_project_resources, change, took,
):
    """The person's own picks start Build on Codex · MindsHub. Start work, on the person's own Claude sign-in,
    suggests Claude Code with claude-opus-5-5 at high effort, so Build's ask opens on those picks, on Claude · your
    sign-in, the path of the agent that suggests. Build's Start on them records the suggestion and ``took``
    ``recommendation``, and a Start with another model records ``own_pick``."""
    _repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        await _own_picks(client, OWN_CODEX_ENGINE, kind="feature")
        item_id, first = await _start_item(client, {**body, "pick": PICK}, "feature")
        sign_off = _sign_off_ask(factory_home, item_id, first, **TICKET_SUGGESTION)
        assert (await _answer(client, sign_off, "sign_off")).status_code == 200
        card, = _next_gates(factory_home.db_uri, item_id)
        assert card.proposal.flow_agent == "build"
        assert _opened_on(card) == {"harness": "claude_code", "launch_mode": "own_login", "model": OPUS,
                                    "effort": "high", "ultracode": False}
        assert card.proposal.suggested_by == "start_work"
        pick = {**_opened_on(card), **change}
        started = await _branch_start(client, card, pick=pick)
        assert started.status_code == 200, started.text
        session_id = str(uuid4())
        launched = await check(client, session_id=session_id, ask_id=card.ask_id, expected_opened_seq=card.opened_seq)
        assert launched.status_code == 200, launched.text
    recorded = _launch_pick(factory_home, session_id)
    assert (recorded["recommended"], recorded["took"]) == ({"model": OPUS, "effort": "high"}, took)
    assert {name: recorded["launched"][name] for name in pick} == pick
