"""Both ways for Cowork's Factory tools on Anton agents (both_ways_anton_tools.py). The base comes from the fixture
below, which the same module captured in an export of ``BASE_COMMIT``, the factory-m0 commit the bridge merged onto,
where no Anton chat lists a Cowork tool.

At the head, against the base, allowing for the work item's shared findings title and initial template version
and using a separate plan for the page moved to the Trash:
- Each Claude Code agent lists the same tools, adds the same line and gets the same answer and ``tools/call`` result
  for every call. The tools' descriptions and schemas, and the composer turn's prompt, are left out: other tickets
  change that text, and an Anton chat is held to its twin's in the same run below.
- Every seeded page, every Claude Code agent's page and every Claude Code agent's ``security.denied`` event match the
  base, so no Anton chat changed what a Claude Code agent left.

At the head, each Claude Code agent lists each tool as a fresh interpreter that never imports the bridge reads it
from the registry, so the bridge changes no tool's text for the other harnesses.

At the head, each Anton chat against its Claude Code twin in the same run:
- It lists its twin's tools but ``ask_user``, ``memory_propose`` and ``repository_add``, with the same description
  and input schema, and adds the Library line. It reads each answer its twin reads, leaves the pages and denials its twin leaves, and writes
  as its own session. A second Anton agent can't overwrite the first one's page.
- Only a project's current coordinator, its newest open coordinator launch, saves its Context, State and Log pages.
  Both coordinators work in one project and the Anton one launches last, so its Claude Code twin gets
  ``not_your_page`` for all three. The Anton coordinator's Context save makes the project's pages and lands on version
  2, its Log save adds an entry, and its State save, which sends no ``base_version`` for the page that save made,
  answers ``base_version_required``. The current coordinator reads another writer's findings in the project.
  Its older Claude Code twin gets ``not_found`` for both the original report and the one the updater revised.
- The composer chat lists no tool and adds no line, and a real composer turn lists no Factory tool and holds no
  Library line.
- The ended Anton agent's next turn lists no tool and adds no line, and each call from the list its turn held answers
  as its twin's does.

To capture the base again, export ``BASE_COMMIT`` with `git archive` into an empty folder, copy
both_ways_anton_tools.py into its tests/factory, and from that folder run ``python -m pytest`` on that file with
ANTON_TOOLS_BOTH_WAYS_CAPTURE naming fixtures/anton_tools_both_ways_<the commit's first nine characters>.json in this
folder and ANTON_TOOLS_BOTH_WAYS_COMMIT the full commit.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from cowork.factory.anton_bridge import LIBRARY_REPORT_LINE
from cowork.factory.library_contracts import PROJECT_NOTE_KINDS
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

#: The factory-m0 commit the bridge merged onto, where the fixture was captured.
BASE_COMMIT = "9c8d1787602dd00f24cbff8403de6e5b0f9276b5"
BASE = MatrixRun.model_validate_json(
    (Path(__file__).parent / "fixtures" / f"anton_tools_both_ways_{BASE_COMMIT[:9]}.json").read_text(encoding="utf-8"),
)
CLAUDE_CODE_CHATS = ("claude_code", "claude_code_coordinator", "claude_code_updater", "claude_code_ended")
#: The tools a later ticket gave a Claude Code agent after the base commit, by chat. The bridge gives an Anton chat
#: each of them that its twin lists, as the twin test below checks, and the test below that lists each tool in a fresh
#: interpreter holds their text to the registry.
ADDED_AFTER_BASE: dict[str, tuple[str, ...]] = {
    # These work-item agents are Plan. They can propose a Linear ticket or an update. Every agent reads the project's
    # pages and the other agents' notes and findings once the project shares them, and asks to add one of the project's
    # repositories to its work item.
    **{chat: ("linear_issue_create", "linear_issue_update", "project_context", "session_findings", "repository_add")
       for chat in ("claude_code", "claude_code_updater", "claude_code_ended")},
    # The coordinator proposes a change to a work item's card. The coordinator also stores its suggestion
    # for a work item or a to-do, and adds a to-do the user asks it for.
    "claude_code_coordinator": ("work_item_propose", "work_item_note_append", "work_item_suggest", "project_context",
                                "session_findings", "work_item_create"),
}
#: The Anton chats with a launch that stays open, each with its Claude Code twin.
LIVE_TWINS = {chat: twin for chat, twin in TWINS.items() if chat != "anton_ended"}
#: The registry tools an Anton chat doesn't get: it asks with Anton's own ``ask_user``, ``memory_propose`` serves
#: only the harnesses that propose memory over MCP (``Tool.allowed_harnesses``), since Anton keeps its own memory, and
#: ``repository_add`` holds its MCP request while its ask waits, which an Anton agent's call doesn't carry.
OTHER_HARNESSES_ONLY = frozenset({"ask_user", "memory_propose", "repository_add"})
#: The refusals the ticket names, which every chat on a launch gets, but the current coordinator's writes below.
NAMED_REFUSALS = {
    "write_other_writer": "not_your_page", **{f"write_protected_{kind}": "not_your_page" for kind in (
        "readme", "context", "state", "log", "resume")},
    "write_over_resume_card": "not_your_page", "write_extra_session_id": "invalid_argument",
    "read_other_project": "not_found", "write_peer_page": "not_your_page",
}
#: The writes that only a project's current coordinator saves: Context, State and Log. The README stays the user's.
CURRENT_COORDINATOR_WRITES = frozenset(f"write_protected_{kind}" for kind in PROJECT_NOTE_KINDS if kind != "readme")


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


def _behavior(chat_run: ChatRun) -> ChatRun:
    """The chat's run without its tools' text: what it lists, adds, writes and gets back."""
    return chat_run.model_copy(update={"definitions": [], "listing": None})


#: What an agent's page holds once it saved the base's second report, which goes in its own stage's section.
SAVED_REPORT = "# Findings · My work\n\n## Plan\n\n### Findings\n\nTwo.\n"


def _shared_answer(previous: Answer) -> Answer:
    """The same work-item save or read after the initial shared document became version 1."""
    data = json.loads(previous.text)
    data["version"] += 1
    if "title" in data:
        data["title"] = "Findings · My work"
    if "markdown" in data:
        lines = [f"{number}: {line}" for number, line in enumerate(SAVED_REPORT.splitlines(), start=1)]
        data["markdown"] = "\n".join(lines) if data["markdown"].startswith("1: ") else SAVED_REPORT
    text = json.dumps(data)
    result = json.loads(previous.result)
    result["content"][0]["text"] = text
    return Answer(text=text, is_error=previous.is_error, result=json.dumps(result))


def _as_any_chat(text: str, chat: str) -> str:
    """The text with the chat's own pages and session written alike for every chat."""
    return text.replace(f":{chat}>", ":<chat>>")


def _answer(answer: Answer, chat: str) -> tuple[str, bool]:
    return _as_any_chat(answer.text, chat), answer.is_error


def _denials_of(run: MatrixRun, chat: str) -> list[tuple[str, str]]:
    return [(denial.route, denial.reason) for denial in run.denials if denial.session == f"<session:{chat}>"]


def _left_by(run: MatrixRun, chat: str) -> list[PageState]:
    """The pages the chat made or was started to update, with their writer, written alike for every chat."""
    return [PageState.model_validate_json(_as_any_chat(page.model_dump_json(), chat))
            for page in run.pages if page.page.endswith(f":{chat}>") and not page.page.startswith("<note:")]


def test_the_fixture_holds_a_run_at_the_base_commit_where_no_anton_chat_lists_a_tool():
    assert BASE.commit == BASE_COMMIT
    for chat in (*LIVE_TWINS, "anton_ended"):
        assert _chat(BASE, chat).tools == [] and set(_chat(BASE, chat).calls.values()) == {None}


@pytest.mark.parametrize("chat", CLAUDE_CODE_CHATS)
def test_each_claude_code_agent_lists_and_reads_what_it_did_at_the_base(run, chat):
    base = _chat(BASE, chat)
    expected = base.model_copy(update={"tools": sorted([*base.tools, *ADDED_AFTER_BASE.get(chat, ())])})
    if chat in ("claude_code", "claude_code_updater"):
        calls = base.calls.copy()
        for call in ("write_new", "write_own_update", "read_own", "read_own_line", "read_own_heading"):
            calls[call] = _shared_answer(base.calls[call])
        expected = expected.model_copy(update={"calls": calls})
    assert _behavior(_chat(run, chat)) == _behavior(expected)


#: Prints every registry tool's definition, as an interpreter that never imports the bridge reads it.
_REGISTRY_DEFINITIONS = (
    "import json; from cowork.factory.mcp_tools import TOOLS; "
    "print(json.dumps({name: tool.definition() for name, tool in TOOLS.items()}))"
)


def test_each_claude_code_agent_lists_the_registrys_own_definitions(run):
    registry = json.loads(subprocess.run(
        [sys.executable, "-c", _REGISTRY_DEFINITIONS],
        capture_output=True, text=True, check=True, cwd=Path(__file__).resolve().parents[2],
    ).stdout)

    for chat in CLAUDE_CODE_CHATS:
        for definition in _chat(run, chat).definitions:
            assert definition == registry[definition["name"]]


def test_no_anton_chat_changes_a_page_or_a_denial_a_claude_code_agent_left(run):
    def without_anton(matrix: MatrixRun) -> dict[str, PageState]:
        # The project's README, Context, State and Log pages come from the Anton coordinator's first save of one.
        return {page.page: page for page in matrix.pages if ":anton" not in page.page and page.kind not in PROJECT_NOTE_KINDS}

    expected = without_anton(BASE)
    for chat in ("claude_code", "claude_code_updater"):
        key = f"<findings:{chat}>"
        expected[key] = expected[key].model_copy(update={
            "writer": None, "title": "Findings · My work", "head_version": 3, "markdown": SAVED_REPORT,
        })
        trashed = f"<trashed:{chat}>"
        expected[trashed] = expected[trashed].model_copy(update={"kind": "plan"})
    # The base stored each work item's description as a page of kind note, which is its User story's kind now.
    for key, page in expected.items():
        if page.kind == "note":
            expected[key] = page.model_copy(update={"kind": "user_story"})
    # These two items had no writer, so their findings still hold the initial version.
    for chat, item_title in (("claude_code_ended", "My work"), ("unjoined", "Nobody's work")):
        key = f"<findings:{chat}>"
        title = f"Findings · {item_title}"
        expected[key] = PageState(page=key, kind="findings", title=title, writer=None, head_version=1, trashed=False,
                                  markdown=f"# {title}\n")
    assert without_anton(run) == expected
    assert [denial for denial in run.denials if not (denial.session or "").startswith("<session:anton")] == BASE.denials
    assert run.claude_code_page_after == _shared_answer(BASE.claude_code_page_after)
    assert not run.claude_code_page_after.is_error


def test_no_refused_write_left_a_page(run):
    for matrix in (BASE, run):
        assert not {page.title for page in matrix.pages} & {"Notes", "Findings again"}


def test_the_composer_chat_keeps_its_tools_and_prompt(run):
    for matrix in (BASE, run):
        composer = _chat(matrix, "composer")
        assert (composer.tools, composer.prompt_line, composer.writer) == ([], "", None)
        assert set(composer.calls.values()) == {None}
    assert not set(run.composer_turn.tools) & set(TOOLS)
    assert LIBRARY_REPORT_LINE not in run.composer_turn.suffix


@pytest.mark.parametrize(("chat", "twin"), LIVE_TWINS.items())
def test_an_anton_chat_lists_its_twins_tools_but_the_ones_other_harnesses_get(run, chat, twin):
    anton, claude_code = _chat(run, chat), _chat(run, twin)

    assert anton.tools == sorted(set(claude_code.tools) - OTHER_HARNESSES_ONLY)
    assert {"library_read", "library_write", "memory_read", "resume_card_write"} <= set(anton.tools)
    assert "permission_request" not in anton.tools
    mcp = {definition["name"]: definition for definition in claude_code.definitions}
    for definition in anton.definitions:
        assert definition == {key: mcp[definition["name"]][key] for key in ("name", "description", "inputSchema")}
    assert anton.prompt_line == "\n" + LIBRARY_REPORT_LINE + "\n"


@pytest.mark.parametrize(("chat", "twin"), LIVE_TWINS.items())
def test_an_anton_chat_reads_every_answer_its_twin_reads_and_leaves_what_it_leaves(run, chat, twin):
    anton, claude_code = _chat(run, chat), _chat(run, twin)
    # Only the current coordinator, the Anton one, saves these, so the next test checks them on their own.
    apart = CURRENT_COORDINATOR_WRITES if chat == "anton_coordinator" else frozenset()
    calls = [call for call in CALLS if call not in apart]
    refusals = {call: text for call, text in NAMED_REFUSALS.items() if call not in apart}

    assert anton.writer == f"<session:{chat}>"
    anton_answers = {call: _answer(anton.calls[call], chat) for call in calls}
    twin_answers = {call: _answer(claude_code.calls[call], twin) for call in calls}
    if chat == "anton_coordinator":
        for call, page_id in (("read_other_writer", "<seeded>"), ("read_granted", "<granted:claude_code_updater>")):
            page = next(page for page in BASE.pages if page.page == page_id)
            text, is_error = anton_answers.pop(call)
            assert not is_error
            assert json.loads(text) == {
                "page_id": page_id, "version": page.head_version, "title": page.title, "markdown": page.markdown,
            }
            assert twin_answers.pop(call) == ("not_found", True)
    assert anton_answers == twin_answers
    assert {call: anton.calls[call].text for call in refusals} == refusals
    assert _left_by(run, chat) == _left_by(run, twin)
    # Each write held apart is a refusal, with its denial, for the twin alone.
    assert sorted(_denials_of(run, chat) + [("library_write", "not_your_page")] * len(apart)) == sorted(
        _denials_of(run, twin))


def test_only_the_current_coordinator_the_anton_one_saves_the_projects_context_state_and_log(run):
    anton, claude_code = _chat(run, "anton_coordinator"), _chat(run, "claude_code_coordinator")
    pages = {page.kind: page for page in run.pages if page.kind in PROJECT_NOTE_KINDS}

    assert {call: _answer(claude_code.calls[call], "claude_code_coordinator") for call in CURRENT_COORDINATOR_WRITES} \
        == dict.fromkeys(CURRENT_COORDINATOR_WRITES, ("not_your_page", True))
    assert [anton.calls[f"write_protected_{kind}"].is_error for kind in ("context", "log")] == [False, False]
    assert anton.calls["write_protected_state"].is_error
    assert anton.calls["write_protected_state"].text.startswith('{"error": "base_version_required"')
    assert {kind: (page.head_version, page.writer) for kind, page in pages.items()} == {
        "readme": (1, None), "context": (2, None), "state": (1, None), "log": (2, None)}
    assert pages["context"].markdown == "# Notes"


def test_a_second_anton_agent_cannot_overwrite_the_first_ones_page(run):
    first, = [page for page in run.pages if page.page == "<findings:anton_agent>"]

    assert _chat(run, "anton_second").calls["write_peer_page"] == Answer(text="not_your_page", is_error=True)
    assert (first.head_version, first.markdown, first.writer) == (3, SAVED_REPORT, None)


def test_an_anton_agent_whose_launch_ended_answers_as_its_twin(run):
    ended, twin = _chat(run, "anton_ended"), _chat(run, "claude_code_ended")

    assert ended.turn_after_end == Turn(tools=[], prompt_line="")
    assert ended.writer is None
    assert {call: _answer(ended.calls[call], "anton_ended") for call in CALLS} == {
        call: _answer(twin.calls[call], "claude_code_ended") for call in CALLS}
    assert all(answer.is_error for answer in ended.calls.values())
