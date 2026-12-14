"""Both ways for Cowork's Factory tools on Anton agents (both_ways_anton_tools.py). The base comes from the fixture
below, which the same module captured in an export of 09303061e, where no Anton chat lists a Cowork tool.

At the head both Claude Code agents' tool lists and every answer they read match the base byte for byte, and the
composer chat still lists no tool and adds no prompt line. An Anton agent on a work item and an Anton coordinator
list the tools their scope allows but ``ask_user`` and ``permission_request``, add the Library line, write as their
own session, and read each answer their Claude Code twin reads: their own writes and reads go through, and each
refusal carries the same code. The Claude Code agent's page ends as it did at the base, so no Anton chat changed it.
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
    TWINS,
    Answer,
    ChatRun,
    MatrixRun,
    run_matrix,
)

BASE = MatrixRun.model_validate_json(
    (Path(__file__).parent / "fixtures" / "anton_tools_both_ways_09303061e.json").read_text(encoding="utf-8"),
)
#: The calls whose answer depends on which chat calls, which the twins can't share.
OWN_PAGE_CALLS = frozenset({"write_claude_code_page"})


@pytest.fixture
def run(factory_home, factory_work_item_project, add_factory_project) -> MatrixRun:
    run_factory_migrations(db_uri=factory_home.db_uri)
    return run_matrix(store=factory_home, project=factory_work_item_project,
                      other_project=add_factory_project(name="beta"), commit="head")


def _chat(run: MatrixRun, chat: str) -> ChatRun:
    return next(chat_run for chat_run in run.chats if chat_run.chat == chat)


def _as_any_chat(answer: Answer, chat: str) -> Answer:
    """The answer with the chat's own page and title written alike for every chat."""
    text = re.sub(r"<page:\d+>", "<page>", answer.text.replace(f"from {chat}", "from <chat>"))
    return Answer(text=text, is_error=answer.is_error)


@pytest.mark.parametrize("chat", ["claude_code", "claude_code_coordinator"])
def test_each_claude_code_agent_lists_and_reads_what_it_did_at_the_base(run, chat):
    assert _chat(run, chat) == _chat(BASE, chat)


def test_no_anton_chat_changes_the_claude_code_agents_page(run):
    assert run.claude_code_page_after == BASE.claude_code_page_after
    assert not run.claude_code_page_after.is_error


def test_the_composer_chat_still_lists_no_tool_and_adds_no_line(run):
    for matrix in (BASE, run):
        composer = _chat(matrix, "composer")
        assert (composer.tools, composer.prompt_line, composer.writer) == ([], "", None)
        assert set(composer.calls.values()) == {None}


@pytest.mark.parametrize(("chat", "twin"), TWINS.items())
def test_an_anton_agent_reads_every_answer_its_claude_code_twin_reads(run, chat, twin):
    anton, claude_code = _chat(run, chat), _chat(run, twin)
    flow_agent, work_item_id = ("start_work", "item") if chat == "anton_agent" else ("coordinator", None)
    expected_tools = sorted(
        name for name, tool in TOOLS.items()
        if name not in LEFT_OUT and tool.offered_to(flow_agent=flow_agent, harness="anton", work_item_id=work_item_id)
    )

    assert _chat(BASE, chat).tools == [] and set(_chat(BASE, chat).calls.values()) == {None}
    assert anton.tools == expected_tools
    assert not set(anton.tools) & {"ask_user", "permission_request", "memory_read", "memory_propose"}
    assert {"library_read", "library_write", "resume_card_write"} <= set(anton.tools)
    assert anton.prompt_line == "\n" + LIBRARY_REPORT_LINE
    assert anton.writer == f"<session:{chat}>"
    for call in CALLS:
        if call not in OWN_PAGE_CALLS:
            assert _as_any_chat(anton.calls[call], chat) == _as_any_chat(claude_code.calls[call], twin), call
    assert anton.calls["write_claude_code_page"] == Answer(text="not_your_page", is_error=True)
    refused = {call for call in CALLS if anton.calls[call].is_error}
    assert refused == {call for call in CALLS if claude_code.calls[call].is_error} | OWN_PAGE_CALLS
    assert {"write_other_writer", "write_protected", "write_extra_session_id", "read_other_project"} <= refused


def test_an_anton_agent_whose_launch_ended_lists_no_tool_and_every_call_is_refused(run):
    ended = _chat(run, "anton_ended")

    assert ended.tools == [] and ended.writer is None
    assert {call: answer.text for call, answer in ended.calls.items()} == dict.fromkeys(CALLS, "unknown_session")
    assert all(answer.is_error for answer in ended.calls.values())
