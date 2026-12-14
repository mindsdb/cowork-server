"""The grid of Claude Code dialogs and permissions that the dialog asks' both-ways test runs at the base and at the
head.

Each cell launches one agent through ``claude_hook_driver`` and drives its hooks through
``store_hook_with_permissions`` against one store: its tool's PermissionRequest, in the order the cell names, then
the cell's ending, and records what the store and the hook answered. The grid and its driver import only what the
base commit already had, so the same files run there. ``make fixtures/dialog-asks-base DIALOG_ASKS_BASE=<checkout>``
runs them in a checkout of the base, with that checkout's own environment, from a copy outside it, and writes
``fixtures/dialog_asks_base_<commit>.json``.

A cell's hooks and transcript lines follow Claude Code 2.1.337's own shapes, as the recordings in
``fixtures/claude_2_1_337/`` hold them.
"""

from __future__ import annotations

import json
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from itertools import product
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    from cowork.factory.claude_hook_decisions import HookAnswer

Tool = Literal[
    "question_single", "question_multi", "question_typed", "plan", "bash", "mcp_empty_list", "mcp_no_list", "mcp_rule",
]
Role = Literal["build", "review", "start_work", "coordinator"]
Version = Literal["2.1.337", "2.1.336"]
Order = Literal["no_notice", "notice_after", "notice_first"]
Ending = Literal["inbox", "inbox_deny", "tab", "stop", "restart"]

DIALOG_TOOLS: tuple[Tool, ...] = ("question_single", "question_multi", "question_typed", "plan")
#: A Bash command, and an MCP tool whose request offers an empty suggestion list, offers none, or offers a rule.
#: Claude Code 2.1.337 offers an empty list only for a tool its server marks ``requiresUserInteraction``, no list in
#: plan mode, and a rule for any other MCP tool.
PERMISSION_TOOLS: tuple[Tool, ...] = ("bash", "mcp_empty_list", "mcp_no_list", "mcp_rule")
TOOLS: tuple[Tool, ...] = DIALOG_TOOLS + PERMISSION_TOOLS
ROLES: tuple[Role, ...] = ("build", "review", "start_work", "coordinator")
VERSIONS: tuple[Version, ...] = ("2.1.337", "2.1.336")
#: Claude Code 2.1.337 sends no permission notification when the hook answers at once, and one about 6 seconds after
#: the PermissionRequest while the hook still waits. A relay that delivers late can put it first.
ORDERS: tuple[Order, ...] = ("no_notice", "notice_after", "notice_first")
ENDINGS: tuple[Ending, ...] = ("inbox", "inbox_deny", "tab", "stop", "restart")

#: The typed answer and the note, which must reach the agent and never the store.
TYPED = "use the batch API behind a flag"
NOTE = "split the parser change out"
PARSER = {"question": "Which parser?", "header": "Parser", "multiSelect": False,
          "options": [{"label": "streaming", "description": "Reads as it goes"}, {"label": "batch", "description": "Reads all"}]}
PARTS = {"question": "Which parts?", "header": "Parts", "multiSelect": True,
         "options": [{"label": "parser"}, {"label": "cookie read"}, {"label": "fixture"}]}
MCP_TOOL = "mcp__fixture__confirm_deploy"
#: A path is an input the card can show, so only the suggestions set an MCP cell apart.
MCP_INPUT = {"path": "/work/deploy.yaml"}
INPUTS: dict[Tool, tuple[str, dict]] = {
    "question_single": ("AskUserQuestion", {"questions": [PARSER]}),
    "question_multi": ("AskUserQuestion", {"questions": [PARSER, PARTS]}),
    "question_typed": ("AskUserQuestion", {"questions": [PARSER]}),
    "plan": ("ExitPlanMode", {"plan": "# Plan\n\n1. Split the parser.", "planFilePath": "/plans/parser.md"}),
    "bash": ("Bash", {"command": "make test"}),
    "mcp_empty_list": (MCP_TOOL, MCP_INPUT),
    "mcp_no_list": (MCP_TOOL, MCP_INPUT),
    "mcp_rule": (MCP_TOOL, MCP_INPUT),
}
#: What each tool's PermissionRequest carries beside its input.
SUGGESTIONS: dict[Tool, dict] = {
    "mcp_empty_list": {"permission_suggestions": []},
    "mcp_rule": {"permission_suggestions": [
        {"type": "addRules", "rules": [{"toolName": MCP_TOOL}], "behavior": "allow", "destination": "localSettings"},
    ]},
}
#: The Inbox answer each tool's cell sends, and the one a deny cell sends.
ANSWERS: dict[Tool, tuple[dict, dict]] = {
    "question_single": ({"answers": [{"index": 0, "values": ["streaming"]}]},) * 2,
    "question_multi": ({"answers": [{"index": 0, "values": ["batch"]}, {"index": 1, "values": ["parser", "fixture"]}]},) * 2,
    "question_typed": ({"answers": [{"index": 0, "text": TYPED}]},) * 2,
    "plan": ({"decision": "plan_accepted"}, {"decision": "send_back", "note": NOTE}),
    "bash": ({"decision": "allow_once"}, {"decision": "deny"}),
    "mcp_empty_list": ({"decision": "allow_once"}, {"decision": "deny"}),
    "mcp_no_list": ({"decision": "allow_once"}, {"decision": "deny"}),
    "mcp_rule": ({"decision": "allow_once"}, {"decision": "deny"}),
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
    #: Why the ask points to the tab, such as ``still_asks``.
    terminal_reason: str | None
    #: The Inbox answer's HTTP status, or None for a cell that sends none.
    inbox_status: int | None
    #: What the PermissionRequest hook answered: ``unheld`` when the sidecar held nothing and answered at once, the
    #: held answer's JSON, or ``released`` when the hold ended with no answer.
    hook: dict | Literal["released", "unheld"]
    after_restart: list[str] | None
    state: str | None
    answered_in: str | None
    decision: str | None
    answer_chars: int | None
    #: Whether any column of the cell's asks rows, or any of its ``ask.*`` events, holds the typed answer or the note.
    text_stored: bool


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


def _hook_json(decided: HookAnswer | dict | None) -> dict:
    """The JSON the hook route prints for a hold's answer. The base's hold keeps that JSON, ``{}`` once released.
    The head's keeps the typed answer, None once released, and the route serializes it as ``{}`` or its body."""
    if decided is None:
        return {}
    if isinstance(decided, dict):
        return decided
    return decided.body()


def run(*, db_uri: str, folder: Path, tools: frozenset[Tool] | None = None) -> dict[str, Outcome]:
    """Each cell's outcome, or only the cells of ``tools``. A cell keeps its number in the whole grid either way, so
    its session and conversation IDs don't depend on which tools run."""
    from cowork.factory.ask_answers import AskError
    from cowork.factory.ask_broker import get_ask_broker
    from tests.factory.claude_hook_driver import hook_asks, launch, stored_ask_text

    broker = get_ask_broker(db_uri=db_uri)
    outcomes: dict[str, Outcome] = {}
    for number, cell in enumerate(cells()):
        if tools is not None and cell.tool not in tools:
            continue
        session_id = f"grid-{number}"
        conversation = f"{number:08d}-0000-4000-8000-000000000000"
        transcript = folder / "projects" / "-work" / f"{conversation}.jsonl"
        transcript.parent.mkdir(parents=True, exist_ok=True)
        start = datetime.now(UTC) - timedelta(minutes=5)
        agent = launch(db_uri=db_uri, session_id=session_id, at=start, flow_agent=cell.role,
                       work_item_id=None if cell.role == "coordinator" else "item", harness_version=cell.version,
                       name=f"agent-{number}")

        def hook(seconds: float, kind: str, **fields):
            """A hook ``seconds`` after the launch, or that many after now once the cell's dialog has opened, so a
            hook after the window's answer comes after the answer's own time."""
            received = start + timedelta(seconds=seconds) if seconds < 10 else datetime.now(UTC) + timedelta(seconds=seconds)
            return agent.send(received_at=received, fields={
                "session_id": conversation, "hook_event_name": kind, "cwd": "/work", "transcript_path": str(transcript),
                **fields,
            })

        def open_ask():
            asks = hook_asks(db_uri=db_uri, session_id=session_id)
            return asks[0] if asks else None

        name, tool_input = INPUTS[cell.tool]
        # Claude Code 2.1.337's SessionStart carries no mode, and the launch prompt's hook reports the start mode.
        hook(1, "SessionStart", source="startup")
        hook(2, "UserPromptSubmit", prompt="Plan the ticket", prompt_id="p1", permission_mode="plan")
        # The notification's own words, as Claude Code 2.1.337 writes them for each dialog.
        notice = "Claude Code needs your approval for the plan" if name == "ExitPlanMode" else "Claude needs your permission"
        if cell.order == "notice_first":
            hook(2.5, "Notification", notification_type="permission_prompt", message=notice, prompt_id="p1")
        wait = hook(3, "PermissionRequest", prompt_id="p1", tool_name=name, tool_input=tool_input, permission_mode="plan",
                    **SUGGESTIONS.get(cell.tool, {}))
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
                    held = _hook_json(wait.response.result())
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
        stored = stored_ask_text(db_uri=db_uri, session_id=session_id)
        outcomes[cell.id] = Outcome(
            opened=opened.kind if opened else None, answerable_in=list(opened.answerable_in) if opened else None,
            terminal_reason=opened.terminal_reason if opened else None,
            inbox_status=inbox_status, hook=held, after_restart=after_restart,
            state=closed.state if closed else None, answered_in=closed.answered_in if closed else None,
            decision=closed.decision if closed else None, answer_chars=closed.answer_chars if closed else None,
            text_stored=TYPED in stored or NOTE in stored,
        )
        # Release whatever hold the cell's asks left, so no later cell meets it. An ask the broker holds nothing for
        # is left as it is.
        broker.release_closed(ask_ids=[ask.ask_id for ask in hook_asks(db_uri=db_uri, session_id=session_id)])
    return outcomes


def main(*, out: str) -> None:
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
                        "(make fixtures/dialog-asks-base DIALOG_ASKS_BASE=<checkout of this commit>).",
        "cells": {key: value.model_dump(mode="json") for key, value in outcomes.items()},
    }, indent=1, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(out=sys.argv[1])
