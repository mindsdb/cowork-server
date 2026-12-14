"""Both ways for Cowork's Factory tools on Anton agents (both_ways_anton_tools.py). The base comes from the fixture
below, which the same module captured in an export of 09303061e, where no Anton chat lists a Cowork tool.

At the head the Claude Code agent's tool list and every answer it reads match the base byte for byte, and the
composer chat still lists no tool and adds no prompt line. An Anton agent on a work item and an Anton coordinator
list the tools their scope allows but ``ask_user`` and ``permission_request``, add the Library line, and read each
answer the Claude Code agent reads: their own writes and reads go through, and each refusal carries the same code.
The agent whose launch ended lists no tool on its next turn, and each call from the list its turn held answers
``unknown_session``.
"""

import re
from pathlib import Path

import pytest

from cowork.factory.anton_bridge import LEFT_OUT, LIBRARY_REPORT_LINE
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.mcp_tools import TOOLS
from tests.factory.both_ways_anton_tools import (
    CALLS,
    Answer,
    ChatRun,
    MatrixRun,
    run_matrix,
)

BASE = MatrixRun.model_validate_json(
    (Path(__file__).parent / "fixtures" / "anton_tools_both_ways_09303061e.json").read_text(encoding="utf-8"),
)


@pytest.fixture
def head(factory_home, factory_work_item_project, add_factory_project) -> dict[str, ChatRun]:
    run_factory_migrations(db_uri=factory_home.db_uri)
    run = run_matrix(store=factory_home, project=factory_work_item_project,
                     other_project=add_factory_project(name="beta"), commit="head")
    return {chat.chat: chat for chat in run.chats}


def _base(chat: str) -> ChatRun:
    return next(run for run in BASE.chats if run.chat == chat)


def _as_any_chat(answer: Answer, chat: str) -> Answer:
    """The answer with the chat's own page and title written alike for every chat."""
    text = re.sub(r"<page:\d+>", "<page>", answer.text.replace(f"from {chat}", "from <chat>"))
    return Answer(text=text, is_error=answer.is_error)


def test_the_claude_code_agent_lists_and_reads_what_it_did_at_the_base(head):
    assert head["claude_code"] == _base("claude_code")


def test_the_composer_chat_still_lists_no_tool_and_adds_no_line(head):
    assert _base("composer").tools == head["composer"].tools == []
    assert _base("composer").prompt_line == head["composer"].prompt_line == ""
    assert set(head["composer"].calls.values()) == {None}


@pytest.mark.parametrize("chat", ["anton_agent", "anton_coordinator"])
def test_an_anton_agent_reads_every_answer_the_claude_code_agent_reads(head, chat):
    claude_code = head["claude_code"]
    flow_agent, work_item_id = ("start_work", "item") if chat == "anton_agent" else ("coordinator", None)
    expected_tools = sorted(
        name for name, tool in TOOLS.items()
        if name not in LEFT_OUT and tool.offered_to(flow_agent=flow_agent, harness="anton", work_item_id=work_item_id)
    )

    assert _base(chat).tools == [] and set(_base(chat).calls.values()) == {None}
    assert head[chat].tools == expected_tools
    assert not set(head[chat].tools) & {"ask_user", "permission_request", "memory_read", "memory_propose"}
    assert {"library_read", "library_write", "resume_card_write"} <= set(head[chat].tools)
    assert head[chat].prompt_line == "\n" + LIBRARY_REPORT_LINE
    for call in CALLS:
        assert _as_any_chat(head[chat].calls[call], chat) == _as_any_chat(claude_code.calls[call], "claude_code"), call
    assert [call for call in CALLS if head[chat].calls[call].is_error] == [
        "write_other_writer", "write_protected", "write_extra_session_id", "read_other_project",
    ]


def test_an_anton_agent_whose_launch_ended_lists_no_tool_and_every_call_is_refused(head):
    ended = head["anton_ended"]

    assert ended.tools == []
    assert {call: answer.text for call, answer in ended.calls.items()} == dict.fromkeys(CALLS, "unknown_session")
    assert all(answer.is_error for answer in ended.calls.values())
