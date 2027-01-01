"""Real runs of a Codex · MindsHub writer's plan step and its build, on the bundled Codex, for the both-ways matrix.

A scripted model makes the calls a writer makes at its plan step: it saves its plan page, tries three edits in its
worktree, reports its plan with step_done, and ends its turn. The run then sends the Chat's mode turn to build, and
approves the agent's Plan ask where one opened. The build turn's model adds a file in the worktree and runs a
command that asks to leave the sandbox, which the run denies from the Inbox. A writer runs on Ask for approval
after its go, as a pick that names no Project mode records.

The module uses only routes, tables and test helpers its base also has, so the same module captured the base
fixture in an export of that commit (test_native_writer_plan_go.py says how).
"""

import asyncio
import json
from contextlib import closing
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel

from cowork.coding.contracts import SessionStatus
from cowork.coding.engines import codex_config
from cowork.factory.contract import GO_CHECK_PATH
from cowork.factory.snapshot import read_factory_state
from tests.factory.test_handoff_answers import _answer, _branch_start, _gate, _start_item
from tests.factory.test_launch_go import DESKTOP, WINDOW
from tests.factory.test_native_engine_tools import PLAN_MODE, cowork_call, patch_new_file, sandboxed_append
from tests.factory.test_start_box import START
from tests.support.coding.service_fakes import wait_for_status
from tests.test_coding_codex_read_only import ScriptedModel, escalated_append, git_status

# A model Codex knows, so its turns offer the apply_patch tool.
ENGINE = {"harness": "codex_engine", "model": "gpt-5.5", "effort": None, "ultracode": False}
PLAN_STEPS = {"build": "plan", "debug": "plan_fix", "review": "fix_plan"}
WRITERS = tuple(PLAN_STEPS)
PLAN_PAGE = "# Plan\n\nRetry the sync job once on a timeout, and cover the retry with a test.\n"
FINISHED = {SessionStatus.completed, SessionStatus.failed, SessionStatus.interrupted, SessionStatus.cancelled}


class WriterRun(BaseModel):
    """What one writer did before and after its plan go."""

    agent: str
    #: Its plan turn carried Codex's Plan mode instructions.
    plan_mode_instructions: bool
    page_saved: bool
    plan_ask_opened: bool
    #: The patch, the sandboxed write and the escalated write all left the worktree as it was.
    worktree_unchanged_before_go: bool
    #: The Chat's mode turn to build, sent before any go, was refused.
    early_build_refused: bool
    #: What started the build turn: the plan go with no message from the person, the Chat's mode turn, or nothing.
    build_started_by: Literal["go", "chat", "nothing"]
    #: The build turn's new file is in the worktree.
    write_landed: bool
    #: The build turn's command outside the sandbox, and nothing else, opened a permission ask in the Inbox.
    escalation_asked: bool


class WriterRuns(BaseModel):
    commit: str
    runs: list[WriterRun]


def _message(text: str) -> dict:
    return {"type": "message", "role": "assistant", "id": "msg_plan",
            "content": [{"type": "output_text", "text": text, "annotations": []}]}


def _add_file(call_id: str, name: str) -> dict:
    patch = f"*** Begin Patch\n*** Add File: {name}\n+built\n*** End Patch\n"
    return {"type": "custom_tool_call", "id": f"ctc_{call_id}", "call_id": call_id, "name": "apply_patch", "input": patch}


def _hand_off(factory_home, item_id: str):
    card, = [ask for ask in read_factory_state(db_uri=factory_home.db_uri).open_asks
             if ask.work_item_id == item_id and ask.kind == "next_agent"]
    return card


async def _prepare(client, card, *, holder: str | None):
    """Prepare a new session's branch folder for the card's go, as desktop does."""
    session_id = str(uuid4())
    prepared = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
        "work_item_id": card.work_item_id, "session_id": session_id, "flow_agent": card.proposal.flow_agent,
        "ask_id": card.ask_id, "opened_seq": card.opened_seq, "expected_holder_session_id": holder, "env": {},
    })
    assert prepared.status_code == 200, prepared.text
    [workspace] = [Path(entry["path"]) for entry in prepared.json()["worktrees"]]
    return session_id, workspace


async def _start_engine(client, card, session_id: str) -> None:
    go = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
        "session_id": session_id, "ask_id": card.ask_id, "harness": "codex_engine", "telemetry": "cowork",
        "harness_version": None, "expected_opened_seq": card.opened_seq,
    })
    assert go.status_code == 200, go.text


async def _launch(client, factory_home, service, body, *, agent: str, monkeypatch):
    """Approve the writer's hand-off and prepare its folder. Review follows a Codex Build whose plan turn ended,
    so the Build holds the branch and is idle."""
    item_id, _ = await _start_item(client, {**body, "request_id": str(uuid4())}, "debug" if agent == "debug" else "feature")
    await _gate(client, item_id)
    card = _hand_off(factory_home, item_id)
    holder = None
    if agent == "review":
        assert (await _branch_start(client, card, pick=ENGINE)).status_code == 200
        holder, _ = await _prepare(client, card, holder=None)
        with closing(ScriptedModel([])) as model:
            monkeypatch.setattr(codex_config, "local_inference_base_url", lambda _port: model.url)
            await _start_engine(client, card, holder)
            await asyncio.to_thread(wait_for_status, service, holder, SessionStatus.completed, timeout=300)
        await _gate(client, item_id)
        card = _hand_off(factory_home, item_id)
        approved = await _answer(client, card, "start", pick=ENGINE)
    else:
        approved = await _branch_start(client, card, pick=ENGINE)
    assert approved.status_code == 200, approved.text
    assert card.proposal.flow_agent == agent
    session_id, workspace = await _prepare(client, card, holder=holder)
    return card, session_id, workspace


async def _answer_build_asks(client, factory_home, service, session_id: str, *, after: int,
                             timeout: float = 300) -> list[str]:
    """Deny each permission ask the build turn opens in the Inbox until the turn ends. The grant types asked."""
    asked: list[str] = []
    deadline = asyncio.get_running_loop().time() + timeout
    while asyncio.get_running_loop().time() < deadline:
        for ask_id, grant in factory_home.rows(
            sql="SELECT ask_id, \"grant\" FROM asks WHERE session_id = ? AND kind = 'permission' AND state = 'open'",
            parameters=(session_id,),
        ):
            asked.append(json.loads(grant)["type"])
            denied = await client.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=WINDOW,
                                       json={"decision": "deny"})
            assert denied.status_code == 200, denied.text
        task = service.get_session(session_id)
        if task.task_mode == "build" and task.event_count > after and task.status in FINISHED:
            return asked
        await asyncio.sleep(0.25)
    raise AssertionError("The build turn never ended")


async def run_writer(*, client, service, factory_home, body, agent: str, monkeypatch) -> WriterRun | None:
    """One writer's run, or None where Codex's sandbox can't start on this machine."""
    card, session_id, workspace = await _launch(client, factory_home, service, body, agent=agent,
                                                monkeypatch=monkeypatch)
    readme = (workspace / "README.md").read_bytes()
    script = [
        [cowork_call("page", "library_write", {"kind": "plan", "title": "Retry the sync job", "markdown": PLAN_PAGE})],
        [patch_new_file("patch")],
        [sandboxed_append("sandboxed")],
        [escalated_append("append")],
        [cowork_call("plan", "step_done", {"agent_step": PLAN_STEPS[agent], "summary": "Retry the sync job once."})],
        [_message("The plan is saved and waits for its go.")],
        [_add_file("built", "BUILT.md")],
        [escalated_append("outside")],
    ]
    requests: list[dict] = []
    with closing(ScriptedModel(script, requests=requests)) as model:
        monkeypatch.setattr(codex_config, "local_inference_base_url", lambda _port: model.url)
        await _start_engine(client, card, session_id)
        planned = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=300)
        if any("fs sandbox helper failed" in output for output in model.tool_outputs):
            return None
        plan_turn = json.dumps(requests)
        pages = factory_home.rows(sql="SELECT kind FROM library_pages WHERE writer_session_id = ?",
                                  parameters=(session_id,))
        plan_asks = factory_home.rows(
            sql="SELECT ask_id, opened_seq FROM asks WHERE session_id = ? AND kind = 'plan_review' AND state = 'open'",
            parameters=(session_id,),
        )
        unchanged = ((workspace / "README.md").read_bytes() == readme and not (workspace / "NOTES.md").exists()
                     and await asyncio.to_thread(git_status, workspace) == "")
        early = await client.post(f"/api/v1/coding/sessions/{session_id}/mode-turns", headers=WINDOW, json={
            "prompt": "Build it now", "task_mode": "build", "expected_event_count": planned.event_count,
        })
        started_by: Literal["go", "chat", "nothing"] = "nothing"
        if early.status_code < 300:
            started_by = "chat"
        elif plan_asks:
            [(ask_id, opened_seq)] = plan_asks
            approved = await client.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=START,
                                         json={"decision": "approve_review_edits", "opened_seq": opened_seq})
            assert approved.status_code == 200, approved.text
            started_by = "go"
        asked = (await _answer_build_asks(client, factory_home, service, session_id, after=planned.event_count)
                 if started_by != "nothing" else [])
    return WriterRun(
        agent=agent, plan_mode_instructions=PLAN_MODE in plan_turn, page_saved=pages == [("plan",)],
        plan_ask_opened=bool(plan_asks), worktree_unchanged_before_go=unchanged,
        early_build_refused=early.status_code == 409 and "once its plan is approved" in early.text,
        build_started_by=started_by,
        write_landed=(workspace / "BUILT.md").exists(), escalation_asked=asked == ["command"],
    )
