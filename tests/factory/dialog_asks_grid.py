"""The grid of Claude Code dialogs that the dialog asks' both-ways test runs at the base and at the head.

Each cell drives one agent's hooks through ``store_hook_with_permissions`` against one store: its tool's
PermissionRequest, in the order the cell names, then the cell's ending, and records what the store and the hook
answered. It imports only what the base commit already had, so the same file runs there:

    UV_PROJECT_ENVIRONMENT=<env> uv run --locked --directory <base checkout> python <this file> <out.json>

A cell's transcript lines follow Claude Code 2.1.337's own shapes, as the recordings in
``fixtures/claude_2_1_337_*.jsonl`` hold them.
"""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from itertools import product
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

Tool = Literal["question_single", "question_multi", "question_typed", "plan", "bash"]
Role = Literal["build", "review", "start_work", "coordinator"]
Version = Literal["2.1.337", "2.1.336"]
Order = Literal["no_notice", "notice_after", "notice_first"]
Ending = Literal["inbox", "inbox_deny", "tab", "stop", "restart"]

TOOLS: tuple[Tool, ...] = ("question_single", "question_multi", "question_typed", "plan", "bash")
ROLES: tuple[Role, ...] = ("build", "review", "start_work", "coordinator")
VERSIONS: tuple[Version, ...] = ("2.1.337", "2.1.336")
#: Claude Code 2.1.337 sends no permission notification when the hook answers at once, and one about 6 seconds after
#: the PermissionRequest while the hook still waits. A relay that delivers late can put it first.
ORDERS: tuple[Order, ...] = ("no_notice", "notice_after", "notice_first")
ENDINGS: tuple[Ending, ...] = ("inbox", "inbox_deny", "tab", "stop", "restart")

#: The typed answer, which must reach the agent and never the store's events.
TYPED = "use the batch API behind a flag"
NOTE = "split the parser change out"
PARSER = {"question": "Which parser?", "header": "Parser", "multiSelect": False,
          "options": [{"label": "streaming", "description": "Reads as it goes"}, {"label": "batch", "description": "Reads all"}]}
PARTS = {"question": "Which parts?", "header": "Parts", "multiSelect": True,
         "options": [{"label": "parser"}, {"label": "cookie read"}, {"label": "fixture"}]}
INPUTS: dict[Tool, tuple[str, dict]] = {
    "question_single": ("AskUserQuestion", {"questions": [PARSER]}),
    "question_multi": ("AskUserQuestion", {"questions": [PARSER, PARTS]}),
    "question_typed": ("AskUserQuestion", {"questions": [PARSER]}),
    "plan": ("ExitPlanMode", {"plan": "# Plan\n\n1. Split the parser.", "planFilePath": "/plans/parser.md"}),
    "bash": ("Bash", {"command": "make test"}),
}
#: The Inbox answer each tool's cell sends, and the one a deny cell sends.
ANSWERS: dict[Tool, tuple[dict, dict]] = {
    "question_single": ({"answers": [{"index": 0, "values": ["streaming"]}]},) * 2,
    "question_multi": ({"answers": [{"index": 0, "values": ["batch"]}, {"index": 1, "values": ["parser", "fixture"]}]},) * 2,
    "question_typed": ({"answers": [{"index": 0, "text": TYPED}]},) * 2,
    "plan": ({"decision": "plan_accepted"}, {"decision": "send_back", "note": NOTE}),
    "bash": ({"decision": "allow_once"}, {"decision": "deny"}),
}


class Cell(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tool: Tool
    role: Role
    version: Version
    order: Order
    ending: Ending

    @property
    def id(self) -> str:
        return "-".join((self.tool, self.role, self.version, self.order, self.ending))


class Outcome(BaseModel):
    """What one cell did: the ask it opened, the Inbox answer's status, the hook's answer and how the ask closed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    opened: str | None
    answerable_in: list[str] | None
    #: The Inbox answer's HTTP status, or None for a cell that sends none.
    inbox_status: int | None
    #: What the PermissionRequest hook answered: ``{}`` at once, the held answer's JSON, or ``released``.
    hook: dict | Literal["released", "unheld"]
    after_restart: list[str] | None
    state: str | None
    answered_in: str | None
    decision: str | None
    answer_chars: int | None
    #: Whether any ``ask.*`` event of the cell holds the typed answer or the note.
    text_in_events: bool


def cells() -> list[Cell]:
    # A question has no deny: every answer to it is an allow.
    return [Cell(tool=tool, role=role, version=version, order=order, ending=ending)
            for tool, role, version, order, ending in product(TOOLS, ROLES, VERSIONS, ORDERS, ENDINGS)
            if not (ending == "inbox_deny" and tool.startswith("question"))]


def _transcript(*, path: Path, conversation: str, name: str, tool_input: dict, decision: Literal["allow", "deny"],
                source: str, called: datetime, settled: datetime) -> None:
    """The lines Claude Code writes for the dialog's call: the call, the hook's decision when the hook won, and
    the result with the decision's source."""
    use_id = "toolu_" + conversation[:8]
    stamp = lambda at: at.isoformat().replace("+00:00", "Z")  # noqa: E731
    # Claude Code writes the call with the input the hook got: for ExitPlanMode, the plan and its file's path.
    call_input = tool_input
    lines: list[dict] = [{
        "type": "assistant", "timestamp": stamp(called), "sessionId": conversation,
        "message": {"role": "assistant", "content": [{"type": "tool_use", "id": use_id, "name": name, "input": call_input}]},
    }]
    if source == "hook":
        lines.append({"type": "attachment", "timestamp": stamp(settled), "sessionId": conversation, "attachment": {
            "type": "hook_permission_decision", "decision": decision, "toolUseID": use_id, "hookEvent": "PermissionRequest",
        }})
    lines.append({
        "type": "user", "timestamp": stamp(settled), "sessionId": conversation, "promptId": "p1",
        "permissionDecision": {"decision": "accept" if decision == "allow" else "reject", "source": source},
        "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": use_id, "content": "done"}]},
    })
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")


def run(*, db_uri: str, folder: Path) -> dict[str, Outcome]:
    from sqlmodel import col, select

    from cowork.capability_tokens import CapabilityRecord, SessionScope
    from cowork.factory import events
    from cowork.factory.ask_answers import AskError
    from cowork.factory.ask_broker import get_ask_broker
    from cowork.factory.ask_records import ask_from_row
    from cowork.factory.claude_hook_adapter import store_hook_with_permissions
    from cowork.factory.claude_permission_asks import ClaudePermissions
    from cowork.factory.event_stream import append_event
    from cowork.factory.hook_inputs import HOOK_INPUT
    from cowork.factory.hooks import ReceivedHook
    from cowork.factory.models import AskRow, FactoryEventRow
    from cowork.factory.records import launch_pick
    from cowork.factory.write_path import read_transaction

    broker = get_ask_broker(db_uri=db_uri)
    outcomes: dict[str, Outcome] = {}
    for number, cell in enumerate(cells()):
        session_id = f"grid-{number}"
        conversation = f"{number:08d}-0000-4000-8000-000000000000"
        work_item = None if cell.role == "coordinator" else "item"
        transcript = folder / "projects" / "-work" / f"{conversation}.jsonl"
        transcript.parent.mkdir(parents=True, exist_ok=True)
        pick = events.HarnessPick(harness="claude_code", mode="manual", launch_mode="own_login")
        start = datetime.now(UTC) - timedelta(minutes=5)
        seq = append_event(db_uri=db_uri, event=events.SessionLaunching(
            user_id="owner", project_id="project", session_id=session_id, work_item_id=work_item,
            harness="claude_code", source="launcher", at=start, data=events.SessionLaunchingData(
                name=f"agent-{number}", mode="manual", flow_agent=cell.role, launch_mode="own_login",
                harness_version=cell.version, launch=launch_pick(launched=pick), started_by="user",
            ),
        )).row.seq
        permissions = ClaudePermissions(db_uri)
        capability = CapabilityRecord(purpose="hooks", session_id=session_id, scope=SessionScope(
            db_uri=db_uri, user_id="owner", project_id="project", work_item_id=work_item, harness="claude_code",
            flow_agent=cell.role, launch_mode="own_login", launch_seq=seq,
        ))

        def hook(seconds: float, kind: str, **fields):
            """A hook ``seconds`` after the launch, or that many after now once the cell's dialog has opened, so a
            hook after the window's answer comes after the answer's own time."""
            received = start + timedelta(seconds=seconds) if seconds < 10 else datetime.now(UTC) + timedelta(seconds=seconds)
            payload = HOOK_INPUT.validate_python({
                "session_id": conversation, "hook_event_name": kind, "cwd": "/work", "transcript_path": str(transcript),
                **fields,
            })
            return store_hook_with_permissions(ReceivedHook(
                capability=capability, received_at=received, payload=payload,
            ), permissions=permissions)[1]

        def open_ask():
            with read_transaction(db_uri=db_uri) as session:
                rows = session.exec(select(AskRow).where(AskRow.session_id == session_id)).all()
            return ask_from_row(row=rows[0]) if rows else None

        name, tool_input = INPUTS[cell.tool]
        hook(1, "SessionStart", source="startup", permission_mode="default")
        hook(2, "UserPromptSubmit", prompt="Plan the ticket", prompt_id="p1", permission_mode="plan")
        # The notification's own words, as Claude Code 2.1.337 writes them for each dialog.
        notice = "Claude Code needs your approval for the plan" if name == "ExitPlanMode" else "Claude needs your permission"
        if cell.order == "notice_first":
            hook(2.5, "Notification", notification_type="permission_prompt", message=notice, prompt_id="p1")
        wait = hook(3, "PermissionRequest", prompt_id="p1", tool_name=name, tool_input=tool_input, permission_mode="plan")
        if cell.order == "notice_after":
            hook(9, "Notification", notification_type="permission_prompt", message=notice, prompt_id="p1")
        opened = open_ask()
        inbox_status = None
        after_restart = None
        held: dict | Literal["released", "unheld"] = "unheld" if wait is None else "released"
        decision: Literal["allow", "deny"] = "deny" if cell.ending == "inbox_deny" else "allow"
        source = "user_temporary"
        if opened is not None and cell.ending in ("inbox", "inbox_deny"):
            body = ANSWERS[cell.tool][cell.ending == "inbox_deny"]
            try:
                broker.answer(ask_id=opened.ask_id, body=body)
                inbox_status = 200
                source = "hook"
                if wait is not None and wait.response.done():
                    held = wait.response.result()
            except AskError as error:
                inbox_status = error.status_code
        if opened is not None and cell.ending == "restart":
            broker.recover()
            after_restart = list(open_ask().answerable_in)
        if cell.ending == "stop":
            hook(70, "Stop", prompt_id="p1")
        else:
            _transcript(path=transcript, conversation=conversation, name=name, tool_input=tool_input,
                        decision=decision, source=source, called=start + timedelta(seconds=2.2),
                        settled=datetime.now(UTC) + timedelta(seconds=1))
            if decision == "allow":
                hook(70, "PostToolUse", prompt_id="p1", tool_name=name, tool_input=tool_input,
                     tool_use_id="toolu_" + conversation[:8], tool_response={"result": "done"})
            hook(80, "Stop", prompt_id="p1")
        closed = open_ask()
        with read_transaction(db_uri=db_uri) as session:
            data = session.exec(select(FactoryEventRow.data).where(
                FactoryEventRow.session_id == session_id, col(FactoryEventRow.kind).startswith("ask."),
            )).all()
        stored = json.dumps(data)
        outcomes[cell.id] = Outcome(
            opened=opened.kind if opened else None, answerable_in=list(opened.answerable_in) if opened else None,
            inbox_status=inbox_status, hook=held, after_restart=after_restart,
            state=closed.state if closed else None, answered_in=closed.answered_in if closed else None,
            decision=closed.decision if closed else None, answer_chars=closed.answer_chars if closed else None,
            text_in_events=TYPED in stored or NOTE in stored,
        )
        for ask_id in list(getattr(broker, "_holds", {})):
            broker.release(ask_id=ask_id)
    return outcomes


def main(out: str) -> None:
    import os
    import subprocess

    from cowork.common.settings.app_settings import get_app_settings
    from cowork.factory.lineage import run_factory_migrations

    with tempfile.TemporaryDirectory() as scratch:
        os.environ["COWORK_HOME"] = scratch
        db_uri = f"sqlite:///{scratch}/cowork.db"
        os.environ["DATABASE_URI"] = db_uri
        get_app_settings.cache_clear()
        run_factory_migrations(db_uri=db_uri)
        outcomes = run(db_uri=db_uri, folder=Path(scratch))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    Path(out).write_text(json.dumps({
        "commit": commit,
        "generated_by": "tests/factory/dialog_asks_grid.py run at this commit "
                        "(uv run --locked --directory <checkout> python <grid file> <out>).",
        "cells": {key: value.model_dump(mode="json") for key, value in outcomes.items()},
    }, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
