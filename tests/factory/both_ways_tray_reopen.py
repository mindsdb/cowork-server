"""The tray send's routing grid, run end to end through a store, for the both-ways check of a send to an ended writer.

Each cell is one recipient of a new tray send: a page's writer of each harness in each Agents state, and the
project's coordinator of each harness. ``routing_grid`` sends one note to it through the real routes and records
what the send answered and whether the note left the tray. ``test_tray_reopen_both_ways`` runs it at the head and
compares it with the base's run, stored in ``fixtures/``. This file runs alone at any commit whose tray routes take
a send, so the base's column comes from that commit's own code:

    TRAY_ROUTING_OUT=<file> python -m pytest tests/factory/both_ways_tray_reopen.py
"""

import json
import os
from datetime import UTC, datetime
from pathlib import Path

import pytest

from cowork.factory import engine_plan_go, engine_wrap_up, events
from cowork.factory.contract import FACTORY_TRAY_SEND_PATH
from cowork.factory.event_stream import append_event
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryHostedTab
from cowork.factory.write_path import write_transaction
from tests.factory.test_engine_wrap_up import CREDENTIALS, FakeCode
from tests.factory.tray_setup import MAIN, OWNER, PROJECT, add_note, launch, set_state, spawn, tray_notes, write

HARNESSES = ("claude_code", "codex_tab", "codex_engine", "anton")
HOSTED = ("claude_code", "codex_tab")
#: A page writer's Agents states. ``failed_no_resume`` is a Failed row whose terminal is gone and which offers no
#: Resume; ``ended`` is End agent's; ``ended_terminal_running`` is a row that reads Ended before its terminal's exit
#: reaches Cowork, which only a hosted tab has.
WRITER_STATES = ("idle", "working", "needs_you", "stopped", "failed_no_resume", "ended", "ended_terminal_running")


def cells() -> list[tuple[str, str, str]]:
    """Every cell: its id, the recipient (``writer`` or ``coordinator``), the harness and the writer's state."""
    grid = [(f"writer-{harness}-{state}", "writer", harness, state)
            for harness in HARNESSES for state in WRITER_STATES
            if state != "ended_terminal_running" or harness in HOSTED]
    grid += [(f"coordinator-{harness}-idle", "coordinator", harness, "idle") for harness in HARNESSES]
    return grid


def _close_tab(*, db_uri: str, session_id: str) -> None:
    with write_transaction(db_uri=db_uri) as db:
        tab = db.get(FactoryHostedTab, session_id)
        tab.pid, tab.closed_at = None, datetime.now(UTC)
        db.add(tab)


def _agent(*, db_uri: str, session_id: str, project: str, harness: str, state: str, flow_agent: str) -> None:
    """Launch ``session_id`` and put its Agents row in ``state`` as its events would."""
    seq = append_event(db_uri=db_uri, event=events.SessionLaunching(
        user_id=OWNER, project_id=project, session_id=session_id, harness=harness, source="launcher",
        work_item_id=None if flow_agent == "coordinator" else "wi_12",
        data=events.SessionLaunchingData(
            name=f"agent-{session_id[:8]}", mode="manual", flow_agent=flow_agent,
            launch_mode="own_login" if harness == "claude_code" else None,
        ),
    )).row.seq
    if harness in HOSTED:
        spawn(db_uri=db_uri, session_id=session_id, expected_seq=seq)
    if state in ("idle", "working", "stopped"):
        set_state(db_uri=db_uri, state=state, session_id=session_id)
    elif state == "needs_you":
        set_state(db_uri=db_uri, state="needs_you", blocking=True, session_id=session_id)
    elif state == "failed_no_resume":
        if harness in HOSTED:
            _close_tab(db_uri=db_uri, session_id=session_id)
        set_state(db_uri=db_uri, state="failed", session_id=session_id)
    elif state == "ended":
        if harness in HOSTED:
            _close_tab(db_uri=db_uri, session_id=session_id)
        append_event(db_uri=db_uri, event=events.SessionEnded(
            user_id=OWNER, project_id=project, session_id=session_id, harness=harness, source="launcher",
            work_item_id="wi_12", data=events.ReasonData(reason="end_agent"),
        ))
    elif state == "ended_terminal_running":
        set_state(db_uri=db_uri, state="done", session_id=session_id)


def routing_grid(*, db_uri: str, client, code: FakeCode) -> list[dict]:
    """Send one note to every cell's recipient, each on its own page, and record what the send answered."""
    run_factory_migrations(db_uri=db_uri)
    results = []
    for index, (cell_id, to, harness, state) in enumerate(cells()):
        session_id = f"{index:08x}-0000-4000-8000-000000000000"
        project = PROJECT if to == "writer" else f"coordinated-{harness}"
        _agent(db_uri=db_uri, session_id=session_id, project=project, harness=harness, state=state,
               flow_agent="build" if to == "writer" else "coordinator")
        # A coordinator's page is another agent's, in the coordinator's Project.
        writer = session_id if to == "writer" else f"{index:08x}-0000-4000-8000-0000000000ff"
        page = write(db_uri=db_uri, session_id=writer, project=project, title=cell_id).page_id
        note = add_note(client=client, page_id=page)
        code.turn_running = state == "working"
        response = client.post(FACTORY_TRAY_SEND_PATH, headers=MAIN, json={
            "page_id": page, "to": to,
            "notes": [{"note_id": note["note_id"], "resolved_version": 1, "line": 3, "number": 1}],
        })
        body = response.json()
        answered = response.status_code == 200
        results.append({
            "cell": cell_id, "status": response.status_code,
            "delivered": body["delivered"] if answered else None,
            "reason": body["reason"] if answered else None,
            "refusal": None if answered else response.headers.get("X-Cowork-Reason", body.get("detail")),
            "notes_left_tray": tray_notes(client=client, page_id=page) == [],
        })
    return results


@pytest.fixture
def code(monkeypatch) -> FakeCode:
    """Code's service for an engine writer, which takes a send as a queued instruction or a new turn."""
    fake = FakeCode()
    monkeypatch.setattr(engine_plan_go, "desktop_code_service", lambda **_: fake)
    monkeypatch.setattr(engine_wrap_up, "desktop_code_service", lambda **_: fake)
    monkeypatch.setattr(engine_wrap_up, "desktop_credentials", lambda: CREDENTIALS)
    return fake


@pytest.mark.skipif("TRAY_ROUTING_OUT" not in os.environ, reason="writes a commit's routing grid on request")
def test_write_the_routing_grid(factory_home, library_api, handoff_held, code):
    grid = routing_grid(db_uri=factory_home.db_uri, client=library_api, code=code)
    Path(os.environ["TRAY_ROUTING_OUT"]).write_text(json.dumps({"cells": grid}, indent=1) + "\n")
