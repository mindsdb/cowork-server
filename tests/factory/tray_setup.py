"""A Library page, its launched writer, and the window's and desktop main's tray calls, for the tray's tests."""

from datetime import UTC, datetime
from functools import cache
from time import perf_counter
from uuid import uuid4

from cowork import app_secret
from cowork.capability_tokens import CapabilityRecord
from cowork.factory import events, library
from cowork.factory.claude_hook_adapter import store_hook_with_permissions
from cowork.factory.claude_permission_asks import ClaudePermissions
from cowork.factory.contract import (
    FACTORY_SIGNED_IN_HEADER,
    HostedTabExit,
    FACTORY_TRAY_NOTES_PATH,
    FACTORY_TRAY_RELEASE_PATH,
    FACTORY_TRAY_SEND_PATH,
    FACTORY_TRAY_SENDS_PATH,
    HostedTabSpawned,
)
from cowork.factory.event_stream import append_event
from cowork.factory.hook_inputs import HOOK_INPUT
from cowork.factory.hooks import ReceivedHook
from cowork.factory.hosted_tabs import record_exit, record_spawned
from cowork.factory.models import FactoryEventRow, FactorySessionRow
from cowork.factory.records import launch_pick
from cowork.factory.session_state import BlockingAsk, LineArguments, SessionProjection
from cowork.factory.token_routes import _session_scope
from cowork.factory.write_path import read_transaction, write_transaction
from tests._launch_handoff import PROOF, SECRET

OWNER = "owner"
PROJECT = "alpha"
WRITER = "6f1c2d3e-4b5a-4c6d-8e7f-0a1b2c3d4e5f"
WRITER_NAME = "clock-writer"
#: The window's headers on a tray write: its proof and the signed-in assertion.
WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF, FACTORY_SIGNED_IN_HEADER: "1"}
#: Desktop main's headers: the window's proof and the launch's app secret.
MAIN = {**WINDOW, app_secret.HEADER: SECRET}
FIRST = "# Clock test\n\nThe clock drifts.\n\nThe cause is the NTP poll.\n"


def write(
    *, db_uri: str, markdown: str = FIRST, base_version: int | None = None, session_id: str = WRITER,
    owner: str = OWNER, project: str = PROJECT, title: str = "Clock test",
):
    return library.write_page(
        db_uri=db_uri, owner_user_id=owner, project_id=project, session_id=session_id, flow_agent="build",
        harness="claude_code", work_item_id="wi_12", kind="findings", title=title, markdown=markdown,
        base_version=base_version,
    )


def launch(
    *, db_uri: str, session_id: str = WRITER, harness: str = "claude_code", owner: str = OWNER,
    project: str = PROJECT, at: datetime | None = None, trust_step: bool = False, relaunch: str | None = None,
    prompt_follows: bool = False,
) -> int:
    """Launch the writer, at ``at`` or now, into Codex's trust step with ``trust_step``; the launch's seq."""
    return append_event(db_uri=db_uri, event=events.SessionLaunching(
        user_id=owner, project_id=project, work_item_id="wi_12", session_id=session_id, harness=harness,
        source="launcher", at=at, data=events.SessionLaunchingData(
            name=WRITER_NAME, mode="manual", flow_agent="build",
            launch_mode="own_login" if harness == "claude_code" else None, trust_step=trust_step, relaunch=relaunch,
            prompt_follows=prompt_follows,
        ),
    )).row.seq


def spawn(
    *, db_uri: str, session_id: str = WRITER, expected_seq: int | None = None, trust_step: bool = False,
) -> None:
    """The writer's tab spawned for its launch; a relaunch names its launch's seq, as desktop main does."""
    record_spawned(db_uri=db_uri, session_id=session_id, expected_seq=expected_seq, spawned=HostedTabSpawned(
        harness_session_id=str(uuid4()), pid=4242, cwd="/work", worktree=None, extra_dirs=[], resume_effort=None,
        permission_pick=None, cowork_tools="flags", trust_step=trust_step,
    ))


def set_state(
    *, db_uri: str, state: str, watch_level: str = "full", blocking: bool = False, session_id: str = WRITER,
    watch_cause: str | None = None, until: datetime | None = None,
) -> None:
    """Put the writer's Agents row in ``state``, as its events would. ``watch_cause`` says why its watch is below
    full, and the row keeps the cause it has without it. A restart comes after the tab's hooks reached the sidecar.
    ``until`` is a usage limit's reset time."""
    with write_transaction(db_uri=db_uri) as session:
        row = session.get(FactorySessionRow, session_id)
        projection = SessionProjection.model_validate(row.projection)
        asks = {1: BlockingAsk(ask_id="ask-1", from_agent_list=False)} if blocking else {}
        row.projection = projection.model_copy(
            update={"state": state, "watch_level": watch_level, "blocking_asks": asks,
                    "watch_cause": watch_cause or projection.watch_cause,
                    "hook_before_restart": watch_cause == "sidecar_restarted" or projection.hook_before_restart,
                    "line_args": LineArguments(until=until) if until is not None else projection.line_args},
        ).model_dump(mode="json")
        session.add(row)


def ready_writer(*, db_uri: str, state: str = "idle", harness: str = "claude_code") -> int:
    """Launch the writer with its tab and its Agents row in ``state``; the launch's seq."""
    seq = launch(db_uri=db_uri, harness=harness)
    spawn(db_uri=db_uri, expected_seq=seq)
    set_state(db_uri=db_uri, state=state)
    return seq


def recorded_writer(*, db_uri: str) -> int:
    """Launch the writer with its start's picks, so it has a session record, with its tab and an idle row;
    the launch's seq."""
    pick = events.HarnessPick(harness="claude_code", model="opus", mode="manual", launch_mode="own_login")
    seq = append_event(db_uri=db_uri, event=events.SessionLaunching(
        user_id=OWNER, project_id=PROJECT, work_item_id="wi_12", session_id=WRITER, harness="claude_code",
        source="launcher", data=events.SessionLaunchingData(
            name=WRITER_NAME, mode="manual", flow_agent="build", launch_mode="own_login",
            launch=launch_pick(launched=pick), started_by="user",
        ),
    )).row.seq
    spawn(db_uri=db_uri, expected_seq=seq)
    set_state(db_uri=db_uri, state="idle")
    return seq


def hook_capability(*, db_uri: str, seq: int, session_id: str = WRITER) -> CapabilityRecord:
    scope = _session_scope(db_uri=db_uri, session_id=session_id, expected_seq=seq)
    return CapabilityRecord(purpose="hooks", session_id=session_id, scope=scope)


@cache
def _permissions(*, db_uri: str) -> ClaudePermissions:
    """The store's one observer of Claude's permission dialogs, as the hook socket keeps one."""
    return ClaudePermissions(db_uri)


def hook(
    *, capability: CapabilityRecord, kind: str, received_at: datetime | None = None, answered_after: float | None = None,
    **fields,
) -> None:
    """Store a Claude hook as the hook socket does, its permission dialogs' asks included. With
    ``answered_after``, the sidecar answers the hook that many seconds after its receipt."""
    store_hook_with_permissions(ReceivedHook(
        capability=capability, received_at=received_at or datetime.now(UTC),
        payload=HOOK_INPUT.validate_python({"session_id": "conversation", "hook_event_name": kind, **fields}),
        received_clock=None if answered_after is None else perf_counter() - answered_after,
    ), permissions=_permissions(db_uri=capability.scope.db_uri))


#: Each way the hooks of a Claude Code tab don't reach the sidecar, on a row the agent list still tells of.
UNCONFIRMABLE_CAUSES = ("no_hooks", "trust_declined", "all_hooks_off")


def lose_hooks(*, db_uri: str, cause: str, state: str = "idle") -> None:
    """Put the writer in ``state`` on a row whose hooks can't confirm a prompt, for ``cause``."""
    set_state(db_uri=db_uri, state=state, watch_level="agent_list", watch_cause=cause)


def list_turn(*, db_uri: str, turn_index: int) -> None:
    """A turn the agent list alone reports, from its start to its end, as for a writer whose hooks don't reach the
    sidecar."""
    scope = {"user_id": OWNER, "project_id": PROJECT, "session_id": WRITER, "harness": "claude_code",
             "work_item_id": "wi_12", "source": "agent_view"}
    append_event(db_uri=db_uri, event=events.TurnStarted(
        **scope, data=events.TurnStartedData(turn_index=turn_index, opened_by="user"),
    ))
    append_event(db_uri=db_uri, event=events.TurnEnded(
        **scope, data=events.TurnEndedData(turn_index=turn_index, reason="unknown"),
    ))


def exit_writer(*, db_uri: str, seq: int, exit_code: int | None) -> None:
    """The writer's Claude Code process, whose start its hooks reported, ends
    on its own with ``exit_code``, Cowork still running: 0 is the agent's end,
    and any other code, or none, leaves it Failed with Resume offered."""
    hook(capability=hook_capability(db_uri=db_uri, seq=seq), kind="SessionStart", source="startup")
    record_exit(db_uri=db_uri, session_id=WRITER, exited=HostedTabExit(quitting=False, pid=4242, exit_code=exit_code))


def exit_before_any_hook(*, db_uri: str) -> None:
    """The writer's starting Claude Code process, as on its latest launch,
    exits 0 before any hook, as after a declined trust prompt: the writer is
    Failed and offers Open terminal, not Resume."""
    record_exit(db_uri=db_uri, session_id=WRITER, exited=HostedTabExit(quitting=False, pid=4242, exit_code=0))
    with read_transaction(db_uri=db_uri) as session:
        projection = SessionProjection.model_validate(session.get(FactorySessionRow, WRITER).projection)
    assert (projection.state, projection.action_code) == ("failed", "open_terminal")


def note_body(*, page_id: str, quote: str = "The clock drifts.", note: str | None = "Why only on Mondays?",
              request_id: str | None = None, version: int = 1, end_quote: str | None = None) -> dict:
    return {
        "page_id": page_id, "note": note, "request_id": request_id or str(uuid4()),
        "anchor": {
            "page_id": page_id, "version": version, "block_line": 3, "quote": quote, "end_quote": end_quote,
            "prefix": "", "suffix": "",
        },
    }


def add_note(*, client, page_id: str, **fields) -> dict:
    response = client.post(FACTORY_TRAY_NOTES_PATH, json=note_body(page_id=page_id, **fields), headers=WINDOW)
    assert response.status_code == 201, response.text
    return response.json()


def screen_read(*, session_id: str, turn: str | None, box: str | None) -> dict | None:
    """Desktop main's screen read of ``session_id``'s tab, or None when it read neither a turn nor a box."""
    if turn is None and box is None:
        return None
    return {"session_id": session_id, "turn": turn, "box": box}


def send(
    *, client, page_id: str, notes: list[dict], version: int = 1, line: int = 3, headers=MAIN,
    screen_turn: str | None = None, screen_box: str | None = None, screen_session: str = WRITER,
):
    """Desktop main's send, with its screen read of ``screen_session``'s tab when ``screen_turn`` or ``screen_box``
    is given."""
    body = {
        "page_id": page_id, "to": "writer",
        "notes": [
            {"note_id": note["note_id"], "resolved_version": version, "line": line, "number": number}
            for number, note in enumerate(notes, start=1)
        ],
    }
    screen = screen_read(session_id=screen_session, turn=screen_turn, box=screen_box)
    if screen is not None:
        body["screen"] = screen
    return client.post(FACTORY_TRAY_SEND_PATH, json=body, headers=headers)


def release(
    *, client, send_id: str, send_now: bool = False, screen_turn: str | None = None, screen_box: str | None = None,
    screen_session: str = WRITER, headers=MAIN,
):
    """Desktop main's check of a queued send just before it would type it."""
    body: dict = {"send_now": send_now}
    screen = screen_read(session_id=screen_session, turn=screen_turn, box=screen_box)
    if screen is not None:
        body["screen"] = screen
    return client.post(FACTORY_TRAY_RELEASE_PATH.replace("{send_id}", send_id), json=body, headers=headers)


def written(*, entered_at: datetime | None = None, **fields) -> dict:
    """Desktop main's ``written`` report, with Cowork's Enter at ``entered_at`` or now."""
    return {"result": "written", "entered_at": (entered_at or datetime.now(UTC)).isoformat(), **fields}


def tray_notes(*, client, page_id: str) -> list[str]:
    response = client.get(FACTORY_TRAY_NOTES_PATH, params={"page_id": page_id})
    assert response.status_code == 200, response.text
    return [note["note_id"] for note in response.json()["notes"]]


def sends(*, client, page_id: str, open: bool = True) -> list[dict]:
    response = client.get(FACTORY_TRAY_SENDS_PATH, params={"page_id": page_id, "open": open})
    assert response.status_code == 200, response.text
    return response.json()["sends"]


def tray_events(*, db_uri: str) -> list[tuple[str, str, str | None, str]]:
    """Each stored tray_send.changed event: its send, state, reason and source."""
    with read_transaction(db_uri=db_uri) as session:
        rows = session.exec(
            FactoryEventRow.__table__.select().where(FactoryEventRow.kind == "tray_send.changed")
            .order_by(FactoryEventRow.seq)
        ).all()
    return [(row.data["send_id"], row.data["state"], row.data.get("reason"), row.source) for row in rows]
