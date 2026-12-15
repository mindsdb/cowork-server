"""A launched Claude Code agent whose hooks a test stores as the hook route does, and the reads of what its asks
stored.

``dialog_asks_grid.py`` runs this module at its base commit too, so it imports only what that commit already had.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING

from pydantic import JsonValue
from sqlmodel import col, select

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.factory import events
from cowork.factory.ask_records import Ask, ask_from_row
from cowork.factory.claude_hook_adapter import store_hook_with_permissions
from cowork.factory.claude_permission_asks import ClaudePermissions
from cowork.factory.event_stream import append_event
from cowork.factory.hook_inputs import HOOK_INPUT
from cowork.factory.hooks import ReceivedHook
from cowork.factory.models import AskRow, FactoryEventRow, FactoryHostedTab
from cowork.factory.records import launch_pick
from cowork.factory.work_item_contracts import FlowAgent
from cowork.factory.write_path import read_transaction, write_transaction

if TYPE_CHECKING:
    from cowork.factory.claude_permission_asks import HookWait


@dataclass(frozen=True)
class LaunchedAgent:
    """One Claude Code agent's launch in a test-owned store, and the capability its hooks carry."""

    db_uri: str
    session_id: str
    name: str
    flow_agent: FlowAgent
    work_item_id: str | None
    launched_at: datetime
    launch_seq: int
    capability: CapabilityRecord
    permissions: ClaudePermissions

    def send(self, *, received_at: datetime, fields: dict[str, JsonValue]) -> HookWait | None:
        """Store one hook input as the hook route does, and return the hold its PermissionRequest's ask opened."""
        _, wait = store_hook_with_permissions(ReceivedHook(
            capability=self.capability, received_at=received_at, payload=HOOK_INPUT.validate_python(fields),
        ), permissions=self.permissions)
        return wait

    def spawn(self, *, cwd: str, permission_pick: str | None = None) -> None:
        """Register the hosted tab that desktop main's spawn registers, with the permission flag the go passed."""
        with write_transaction(db_uri=self.db_uri) as session:
            session.add(FactoryHostedTab(
                tab_id=self.session_id, launch_seq=self.launch_seq, user_id="owner", project_id="project",
                harness="claude_code", name=self.name, flow_agent=self.flow_agent, work_item_id=self.work_item_id,
                cwd=cwd, extra_dirs=[], launch_mode="own_login", ultracode=False, permission_pick=permission_pick,
                state="running", opened_at=self.launched_at, tab_open=True,
            ))


def launch(*, db_uri: str, session_id: str, at: datetime, flow_agent: FlowAgent, work_item_id: str | None,
           harness_version: str | None, name: str) -> LaunchedAgent:
    """Record the agent's launch as the launcher does: by hand, on the user's own login."""
    pick = events.HarnessPick(harness="claude_code", mode="manual", launch_mode="own_login")
    seq = append_event(db_uri=db_uri, event=events.SessionLaunching(
        user_id="owner", project_id="project", session_id=session_id, work_item_id=work_item_id,
        harness="claude_code", source="launcher", at=at, data=events.SessionLaunchingData(
            name=name, mode="manual", flow_agent=flow_agent, launch_mode="own_login",
            harness_version=harness_version, launch=launch_pick(launched=pick), started_by="user",
        ),
    )).row.seq
    capability = CapabilityRecord(purpose="hooks", session_id=session_id, scope=SessionScope(
        db_uri=db_uri, user_id="owner", project_id="project", work_item_id=work_item_id, harness="claude_code",
        flow_agent=flow_agent, launch_mode="own_login", launch_seq=seq,
    ))
    return LaunchedAgent(db_uri=db_uri, session_id=session_id, name=name, flow_agent=flow_agent,
                         work_item_id=work_item_id, launched_at=at, launch_seq=seq, capability=capability,
                         permissions=ClaudePermissions(db_uri))


def hook_asks(*, db_uri: str, session_id: str | None = None) -> list[Ask]:
    """The asks Claude Code's hooks opened, in the order they opened, for one session or for every one."""
    query = select(AskRow).where(AskRow.source == "hook").order_by(AskRow.opened_seq)
    if session_id is not None:
        query = query.where(AskRow.session_id == session_id)
    with read_transaction(db_uri=db_uri) as session:
        return [ask_from_row(row=row) for row in session.exec(query).all()]


def stored_ask_text(*, db_uri: str, session_id: str | None = None) -> str:
    """Every column of the asks rows and the data of every ``ask.*`` event, for one session or for every one, as one
    JSON text a test searches for what must never be stored."""
    rows = select(AskRow)
    ask_events = select(FactoryEventRow.data).where(col(FactoryEventRow.kind).startswith("ask."))
    if session_id is not None:
        rows = rows.where(AskRow.session_id == session_id)
        ask_events = ask_events.where(FactoryEventRow.session_id == session_id)
    with read_transaction(db_uri=db_uri) as session:
        return json.dumps({
            "asks": [row.model_dump(mode="json") for row in session.exec(rows).all()],
            "events": list(session.exec(ask_events).all()),
        })
