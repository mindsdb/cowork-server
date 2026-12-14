"""Both ways for Cowork's Factory tools on Anton agents (both_ways_anton_tools.py). The base comes from the fixture
below, which the same module captured in an export of ``BASE_COMMIT``, the factory-m0 commit this branch merged last,
where no Anton chat lists a Cowork tool.

At the head:
- Each Claude Code agent's tool list and every result its MCP connection gets match the base byte for byte.
- Every seeded page, every Claude Code agent's page and every Claude Code agent's ``security.denied`` event match the
  base, so no Anton chat changed what a Claude Code agent left.
- The composer chat lists no tool and adds no line, and a real composer turn builds the same tools and prompt as at
  the base.
- Each Anton chat lists its twin's tools but ``ask_user`` and ``memory_propose``, with the same description and input
  schema, and adds the Library line. It reads each answer its twin reads, leaves the pages and denials its twin
  leaves, and writes as its own session. A second Anton agent can't overwrite the first one's page.
- The ended Anton agent's next turn lists no tool and adds no line, and each call from the list its turn held answers
  as its twin's does.

To capture the base again, export the factory-m0 commit this branch merged last with `git archive` into an empty
folder, copy both_ways_anton_tools.py into its tests/factory, and run that file there as a test file with
ANTON_TOOLS_BOTH_WAYS_CAPTURE naming fixtures/anton_tools_both_ways_<the commit's first nine characters>.json in this
folder and ANTON_TOOLS_BOTH_WAYS_COMMIT the full commit. Then set ``BASE_COMMIT`` to that commit and delete the old
fixture.
"""

from pathlib import Path

import pytest

from cowork.factory.anton_bridge import LIBRARY_REPORT_LINE
from cowork.factory.mcp_tools import TOOLS
from tests.factory.both_ways_anton_tools import (
    CALLS,
    TWINS,
    Answer,
    ChatRun,
    MatrixRun,
    PageState,
    Turn,
    run_in_home,
)

#: The factory-m0 commit this branch merged last, where the fixture was captured.
BASE_COMMIT = "0294096e5da76633f5ecda97dd0a2dc552b98d9d"
BASE = MatrixRun.model_validate_json(
    (Path(__file__).parent / "fixtures" / f"anton_tools_both_ways_{BASE_COMMIT[:9]}.json").read_text(encoding="utf-8"),
)
CLAUDE_CODE_CHATS = ("claude_code", "claude_code_coordinator", "claude_code_updater", "claude_code_ended")
#: The Anton chats with a launch that stays open, each with its Claude Code twin.
LIVE_TWINS = {chat: twin for chat, twin in TWINS.items() if chat != "anton_ended"}
#: The registry tools an Anton chat doesn't get: it asks with Anton's own ``ask_user``, and ``memory_propose`` serves
#: only the harnesses that propose memory over MCP (``Tool.allowed_harnesses``), since Anton keeps its own memory.
OTHER_HARNESSES_ONLY = frozenset({"ask_user", "memory_propose"})
#: The refusals the ticket names, which every chat on a launch gets.
NAMED_REFUSALS = {
    "write_other_writer": "not_your_page", **{f"write_protected_{kind}": "not_your_page" for kind in (
        "readme", "context", "state", "log", "resume")},
    "write_over_resume_card": "not_your_page", "write_extra_session_id": "invalid_argument",
    "read_other_project": "not_found", "write_peer_page": "not_your_page",
}


#: The head's run. The first test that asks for it makes it, and every later test reads the same run, since no test
#: changes it.
_head_run: MatrixRun | None = None


@pytest.fixture
def run(factory_home, factory_work_item_project, add_factory_project, monkeypatch) -> MatrixRun:
    global _head_run
    if _head_run is None:
        _head_run = run_in_home(home=factory_home, project=factory_work_item_project, add_project=add_factory_project,
                                monkeypatch=monkeypatch, commit="head")
    return _head_run


def _chat(run: MatrixRun, chat: str) -> ChatRun:
    return next(chat_run for chat_run in run.chats if chat_run.chat == chat)


def _as_any_chat(text: str, chat: str) -> str:
    """The text with the chat's own pages and session written alike for every chat."""
    return text.replace(f":{chat}>", ":<chat>>")


def _answer(answer: Answer, chat: str) -> tuple[str, bool]:
    return _as_any_chat(answer.text, chat), answer.is_error


def _left_by(run: MatrixRun, chat: str) -> list[PageState]:
    """The pages the chat made or was started to update, with their writer, written alike for every chat."""
    return [PageState.model_validate_json(_as_any_chat(page.model_dump_json(), chat))
            for page in run.pages if page.page.endswith(f":{chat}>") and not page.page.startswith("<note:")]


def test_the_fixture_holds_a_run_at_the_base_commit():
    assert BASE.commit == BASE_COMMIT


@pytest.mark.parametrize("chat", CLAUDE_CODE_CHATS)
def test_each_claude_code_agent_lists_and_reads_what_it_did_at_the_base(run, chat):
    assert _chat(run, chat) == _chat(BASE, chat)


def test_no_anton_chat_changes_a_page_or_a_denial_a_claude_code_agent_left(run):
    def without_anton(matrix: MatrixRun) -> tuple[list[PageState], list]:
        return ([page for page in matrix.pages if ":anton" not in page.page],
                [denial for denial in matrix.denials if not (denial.session or "").startswith("<session:anton")])

    assert without_anton(run) == without_anton(BASE)
    assert run.claude_code_page_after == BASE.claude_code_page_after
    assert not run.claude_code_page_after.is_error


def test_no_refused_write_left_a_page(run):
    for matrix in (BASE, run):
        assert not {page.title for page in matrix.pages} & {"Notes", "Findings again"}


def test_the_composer_chat_keeps_its_tools_and_prompt(run):
    for matrix in (BASE, run):
        composer = _chat(matrix, "composer")
        assert (composer.tools, composer.prompt_line, composer.writer) == ([], "", None)
        assert set(composer.calls.values()) == {None}
    assert run.composer_turn == BASE.composer_turn
    assert not set(run.composer_turn.tools) & set(TOOLS)
    assert LIBRARY_REPORT_LINE not in run.composer_turn.suffix


@pytest.mark.parametrize(("chat", "twin"), LIVE_TWINS.items())
def test_an_anton_chat_lists_its_twins_tools_but_the_ones_other_harnesses_get(run, chat, twin):
    anton, base_twin = _chat(run, chat), _chat(BASE, twin)

    assert _chat(BASE, chat).tools == [] and set(_chat(BASE, chat).calls.values()) == {None}
    assert anton.tools == sorted(set(base_twin.tools) - OTHER_HARNESSES_ONLY)
    assert {"library_read", "library_write", "memory_read", "resume_card_write"} <= set(anton.tools)
    assert "permission_request" not in anton.tools
    mcp = {definition["name"]: definition for definition in base_twin.definitions}
    for definition in anton.definitions:
        assert definition == {key: mcp[definition["name"]][key] for key in ("name", "description", "inputSchema")}
    assert anton.prompt_line == "\n" + LIBRARY_REPORT_LINE + "\n"


@pytest.mark.parametrize(("chat", "twin"), LIVE_TWINS.items())
def test_an_anton_chat_reads_every_answer_its_twin_reads_and_leaves_what_it_leaves(run, chat, twin):
    anton, claude_code = _chat(run, chat), _chat(run, twin)

    assert anton.writer == f"<session:{chat}>"
    assert {call: _answer(anton.calls[call], chat) for call in CALLS} == {
        call: _answer(claude_code.calls[call], twin) for call in CALLS}
    assert {call: anton.calls[call].text for call in NAMED_REFUSALS} == NAMED_REFUSALS
    assert _left_by(run, chat) == _left_by(run, twin)
    denials = [denial for denial in run.denials if denial.session == f"<session:{chat}>"]
    assert [(denial.route, denial.reason) for denial in denials] == [
        (denial.route, denial.reason) for denial in run.denials if denial.session == f"<session:{twin}>"]


def test_a_second_anton_agent_cannot_overwrite_the_first_ones_page(run):
    first, = [page for page in run.pages if page.page == "<findings:anton_agent>"]

    assert _chat(run, "anton_second").calls["write_peer_page"] == Answer(text="not_your_page", is_error=True)
    assert (first.head_version, first.markdown, first.writer) == (2, "# Findings\n\nTwo.", "<session:anton_agent>")


def test_an_anton_agent_whose_launch_ended_answers_as_its_twin(run):
    ended, twin = _chat(run, "anton_ended"), _chat(run, "claude_code_ended")

    assert ended.turn_after_end == Turn(tools=[], prompt_line="")
    assert ended.writer is None
    assert {call: _answer(ended.calls[call], "anton_ended") for call in CALLS} == {
        call: _answer(twin.calls[call], "claude_code_ended") for call in CALLS}
    assert all(answer.is_error for answer in ended.calls.values())
