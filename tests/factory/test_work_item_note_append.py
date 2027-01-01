"""``work_item_note_append`` adds the coordinator's Markdown to a work item's User story as one version, above its State
section and else at its end."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier
from typing import get_args

import pytest
from pydantic import ValidationError

from cowork.factory import mcp_tools
from cowork.factory import work_item_lifecycle as lifecycle
from cowork.factory.contract import COWORK_WRITE_TOOLS, LIBRARY_MAX_BODY_BYTES, START_DRAFT_MAX_CHARS
from cowork.factory.library import LibraryError, change_user_story
from cowork.factory.lifecycle_contracts import Confirmation
from cowork.factory.schemas import FACTORY_API_MARKERS_DIR, factory_api_markers
from cowork.factory.todos import capture_todo, delete_todo
from cowork.factory.tray_message import tray_text
from cowork.factory.user_story import StoryUpdate
from cowork.factory.work_item_contracts import FlowAgent, TodoCapture, WorkItemCreate
from cowork.factory.work_items import (
    create_work_item, get_work_item, join_work_item, start_todo_in_transaction, start_work_item,
)
from cowork.factory.write_path import write_transaction
from tests.factory import test_factory_mcp as mcp

caller = mcp.caller

TOOL = "work_item_note_append"
#: What every other agent's call answers.
NOT_THE_COORDINATOR = (
    "wrong_agent: Only the coordinator adds text to a User story, when the user asks it to. For a line the user asked"
    " you for, tell them to type it on the page or to ask the coordinator. Build, Debug, Review and Answer update its"
    " State and its acceptance checkboxes with user_story_update. Record anything else in your section of the Findings"
    " with library_write."
)
ORIGINAL = "Original request"


def note_item(caller, project, *, text=ORIGINAL):
    """A work item in ``project`` whose note holds ``text``, with a scope on it."""
    scope, _, client = caller
    scope = replace(scope, project_id=project)
    item = create_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, project_id=scope.project_id,
                            item=WorkItemCreate(title="Fix the login test", text=text))
    return item, replace(scope, work_item_id=item.id), client


def member(scope, name, **fields):
    """The token of an agent that joined the scope's work item."""
    join_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=scope.work_item_id, session_id=name)
    return mcp.agent_token(scope, name, **fields)


def coordinator_of(scope, name="coord", **fields):
    """The token of the coordinator of the scope's project."""
    return mcp.agent_token(scope, name, flow_agent="coordinator", work_item_id=None, **fields)


def versions(factory_home, page_id):
    return factory_home.rows(sql="""
        SELECT version, base_version, json_extract(actor, '$.kind'), json_extract(actor, '$.id')
        FROM page_versions WHERE page_id = ? ORDER BY version
        """, parameters=(page_id,))


def note_reports(factory_home, page_id):
    """Each ``report.written`` on the page: its session, source, work item and data."""
    return [(session_id, source, work_item_id, json.loads(data)) for session_id, source, work_item_id, data in factory_home.rows(
        sql="""SELECT session_id, source, work_item_id, data FROM factory_events
               WHERE kind = 'report.written' AND json_extract(data, '$.page_id') = ? ORDER BY seq""",
        parameters=(page_id,),
    )]


def note_text(factory_home, page_id):
    return mcp._page_file(factory_home, page_id).read_bytes().decode("utf-8")


EVIDENCE = "## Evidence\n\nThe test fails on a cold cache."


@pytest.mark.parametrize(("head", "added", "expected"), [
    ("Original request", EVIDENCE, f"Original request\n\n{EVIDENCE}"),
    ("Original request\n", EVIDENCE, f"Original request\n\n{EVIDENCE}"),
    ("Original request\r\n", EVIDENCE, f"Original request\r\n\n{EVIDENCE}"),
    ("", EVIDENCE, EVIDENCE),
    # A head that already ends in a blank line takes no line end, so the head's own bytes stay as they are.
    ("Original request\n\n", EVIDENCE, f"Original request\n\n{EVIDENCE}"),
    ("Original request\n  \n", EVIDENCE, f"Original request\n  \n{EVIDENCE}"),
    ("Original request\r\n\r\n", EVIDENCE, f"Original request\r\n\r\n{EVIDENCE}"),
    ("Original request\n\n\n", EVIDENCE, f"Original request\n\n\n{EVIDENCE}"),
    ("Original request\r", EVIDENCE, f"Original request\r\r{EVIDENCE}"),
    ("Original request\r\r", EVIDENCE, f"Original request\r\r{EVIDENCE}"),
    ("Original request\r \r\n", EVIDENCE, f"Original request\r \r\n{EVIDENCE}"),
    # The blank lines the text starts with are dropped. The first line that holds text keeps its indent.
    ("Original request", f"\n\n{EVIDENCE}", f"Original request\n\n{EVIDENCE}"),
    ("Original request\n\n", f" \n\t\r\n{EVIDENCE}", f"Original request\n\n{EVIDENCE}"),
    ("Original request", "\n    indented code\n", "Original request\n\n    indented code\n"),
], ids=[
    "no line end", "a line end", "a CRLF line end", "an empty head", "a blank line", "a line of spaces",
    "a CRLF blank line", "two blank lines", "a lone CR", "a CR blank line", "a mixed blank line",
    "text that starts with blank lines",
    "blank lines on both sides", "an indented first line",
])
async def test_an_append_lands_after_the_head_as_the_calling_sessions_version(
    caller, factory_home, factory_work_item_project, head, added, expected,
):
    item, scope, client = note_item(caller, factory_work_item_project, text=head)
    writer = coordinator_of(scope, "writer")
    reader = member(scope, "reader", flow_agent="review")

    assert await mcp.library_call(client, writer, TOOL, work_item_id=item.id, markdown=added) == {"version": 2}

    # One blank line parts the head from the text, which carries no heading or name of Cowork's. The read passes
    # the text through tray_text, which reads a CR LF as a line end alone, while the file keeps the head's bytes.
    read = await mcp.library_call(client, reader, "work_item_get", work_item_id=item.id)
    assert read["user_story"] == {"version": 2, "markdown": tray_text(text=expected)}
    assert note_text(factory_home, item.notes_page_id) == expected
    assert versions(factory_home, item.notes_page_id) == [(1, None, "user", scope.user_id), (2, 1, "session", "writer")]


@pytest.mark.parametrize(("added", "stored"), [
    ("Log:\n\n```\nTraceback (most recent call last):", "Log:\n\n```\nTraceback (most recent call last):\n```"),
    ("Log:\n\n~~~ text\nline one\n", "Log:\n\n~~~ text\nline one\n~~~"),
    ("Log:\n\n````md\n```\nnested\n```\n", "Log:\n\n````md\n```\nnested\n```\n````"),
    ("Log:\n\n```\nclosed\n```", "Log:\n\n```\nclosed\n```"),
    ("Use ``` to open a fence.", "Use ``` to open a fence."),
], ids=["a backtick fence", "a tilde fence", "a longer fence", "a closed fence", "backticks inside a line"])
async def test_an_append_closes_a_fence_its_own_text_leaves_open(
    caller, factory_home, factory_work_item_project, added, stored,
):
    """A fence one append cut short would swallow every later append, the signed draft included, and no agent can
    remove it. The append closes it with its own marker, and the next append lands outside it."""
    item, scope, client = note_item(caller, factory_work_item_project)
    writer = coordinator_of(scope, "writer")
    assert await mcp.library_call(client, writer, TOOL, work_item_id=item.id, markdown=added) == {"version": 2}
    assert await mcp.library_call(client, writer, TOOL, work_item_id=item.id, markdown="After the log") == {"version": 3}
    assert note_text(factory_home, item.notes_page_id) == f"{ORIGINAL}\n\n{stored}\n\nAfter the log"


@pytest.mark.parametrize(("added", "stored"), [
    ("Note:\n\n<!-- left open by the agent", "Note:\n\n<!-- left open by the agent\n-->"),
    ("Note:\n\n<!--\n```\nlog\n", "Note:\n\n<!--\n```\nlog\n-->"),
    ("Note:\n\n<!-- closed -->\nText", "Note:\n\n<!-- closed -->\nText"),
    ("Note:\n\n<!--\nclosed later\n-->", "Note:\n\n<!--\nclosed later\n-->"),
    ("Use <!-- to open a comment.", "Use <!-- to open a comment."),
    ("Log:\n\n```\n<!--\n```", "Log:\n\n```\n<!--\n```"),
    ("Code:\n\n    <!-- indented", "Code:\n\n    <!-- indented"),
], ids=[
    "a comment left open", "a fence inside an open comment", "a comment closed on its line",
    "a comment closed below", "a comment mark inside a line", "a comment mark in a fence", "indented code",
])
async def test_an_append_closes_an_html_comment_its_own_text_leaves_open(
    caller, factory_home, factory_work_item_project, added, stored,
):
    """A comment opened at a line's start runs until a line holds its close, past blank lines, so one an append left
    open would hide every later append. The append closes it with a line of its own, and the next append shows."""
    item, scope, client = note_item(caller, factory_work_item_project)
    writer = coordinator_of(scope, "writer")
    assert await mcp.library_call(client, writer, TOOL, work_item_id=item.id, markdown=added) == {"version": 2}
    after = await mcp.library_call(client, writer, TOOL, work_item_id=item.id, markdown="After the note")
    assert after == {"version": 3}
    assert note_text(factory_home, item.notes_page_id) == f"{ORIGINAL}\n\n{stored}\n\nAfter the note"


async def test_a_fence_the_head_leaves_open_stays_as_the_person_wrote_it(
    caller, factory_home, factory_work_item_project,
):
    """Only the call's own text is closed: the head's bytes never change, even a fence the person left open."""
    head = "Original request\n\n```\nthe person's open fence\n"
    item, scope, client = note_item(caller, factory_work_item_project, text=head)
    writer = coordinator_of(scope, "writer")
    assert await mcp.library_call(client, writer, TOOL, work_item_id=item.id, markdown="The agent's line") == {"version": 2}
    assert note_text(factory_home, item.notes_page_id) == f"{head}\nThe agent's line"


async def test_each_append_records_one_report_written_and_marks_nothing_new(
    caller, factory_home, factory_work_item_project,
):
    item, scope, client = note_item(caller, factory_work_item_project)
    writer = coordinator_of(scope, "writer", harness="claude_code", launch_mode="own_login")
    for version, text in ((2, "First finding"), (3, "Second finding")):
        assert await mcp.library_call(client, writer, TOOL, work_item_id=item.id, markdown=text) == {"version": version}
    # Each report names the appending agent's launch, as a library_write save's report does.
    assert note_reports(factory_home, item.notes_page_id) == [
        ("writer", "mcp", item.id, {
            "page_id": item.notes_page_id, "report_kind": "user_story", "version": version, "concurrent_with": None,
            "concurrent_actor": None, "actor_name": "writer",
        }) for version in (2, 3)
    ]
    assert factory_home.rows(sql="SELECT harness FROM factory_events WHERE kind = 'report.written'") == [("claude_code",)] * 2
    assert factory_home.rows(sql="SELECT entry_key, unread_reason FROM factory_inbox_read_state") == []


async def test_the_projects_coordinator_appends_and_no_other_caller_does(
    caller, factory_home, factory_work_item_project,
):
    item, scope, client = note_item(caller, factory_work_item_project)
    other = create_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, project_id=scope.project_id,
                             item=WorkItemCreate(title="Check a second change", text="Another request"))
    coordinator = mcp.agent_token(scope, "coord", flow_agent="coordinator", work_item_id=None)

    answer = await mcp.library_call(client, coordinator, TOOL, work_item_id=item.id, markdown="From the coordinator")
    assert answer == {"version": 2}
    held = f"{ORIGINAL}\n\nFrom the coordinator"
    assert versions(factory_home, item.notes_page_id)[-1] == (2, 1, "session", "coord")
    assert [(session, source, work_item, data["actor_name"])
            for session, source, work_item, data in note_reports(factory_home, item.notes_page_id)] == [
        ("coord", "mcp", item.id, "coord"),
    ]

    refused = {
        "another project's coordinator": mcp.agent_token(
            scope, "outside", project_id="other-project", flow_agent="coordinator", work_item_id=None,
        ),
        "another owner's coordinator": mcp.agent_token(
            scope, "other-owner", user_id="another-user", flow_agent="coordinator", work_item_id=None,
        ),
    }
    for who, token in refused.items():
        assert await mcp.library_call(client, token, TOOL, work_item_id=item.id, markdown="Not mine") == "not_your_work_item", who
    assert await mcp.library_call(client, coordinator, TOOL, work_item_id="no-such-item", markdown="Text") == "not_your_work_item"
    assert note_text(factory_home, item.notes_page_id) == held
    assert len(versions(factory_home, item.notes_page_id)) == 2
    assert len(note_reports(factory_home, item.notes_page_id)) == 1
    assert versions(factory_home, other.notes_page_id) == [(1, None, "user", scope.user_id)]


async def test_a_coordinator_that_a_replacement_took_over_from_adds_nothing(
    caller, factory_home, factory_work_item_project,
):
    item, scope, client = note_item(caller, factory_work_item_project)
    replaced = coordinator_of(scope)
    assert await mcp.library_call(client, replaced, TOOL, work_item_id=item.id, markdown="From the first") == {"version": 2}
    current = coordinator_of(scope, "coord-2")

    assert await mcp.library_call(client, replaced, TOOL, work_item_id=item.id, markdown="Too late") == "wrong_agent"

    assert note_text(factory_home, item.notes_page_id) == f"{ORIGINAL}\n\nFrom the first"
    assert versions(factory_home, item.notes_page_id)[-1] == (2, 1, "session", "coord")
    assert len(note_reports(factory_home, item.notes_page_id)) == 1
    assert await mcp.library_call(client, current, TOOL, work_item_id=item.id, markdown="From the next") == {"version": 3}


@pytest.mark.parametrize("wrong", [
    "another work item's note", "the work item's findings page", "no page", "another owner", "another project",
    "another work item",
])
async def test_the_append_function_takes_only_the_work_items_own_note(
    caller, factory_home, factory_work_item_project, wrong,
):
    item, scope, client = note_item(caller, factory_work_item_project)
    other = create_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, project_id=scope.project_id,
                             item=WorkItemCreate(title="Check a second change", text="Another request"))
    writer = member(scope, "writer", flow_agent="build")
    findings = await mcp.library_call(client, writer, "library_write", kind="findings", title="Findings",
                                      markdown="What the agent found")
    named = {
        "owner_user_id": scope.user_id, "project_id": scope.project_id, "work_item_id": item.id,
        "page_id": item.notes_page_id,
    } | {
        "another work item's note": {"page_id": other.notes_page_id},
        "the work item's findings page": {"page_id": findings["page_id"]},
        "no page": {"page_id": None},
        "another owner": {"owner_user_id": "another-user"},
        "another project": {"project_id": "other-project"},
        "another work item": {"work_item_id": other.id},
    }[wrong]

    with pytest.raises(LibraryError) as refused, write_transaction(db_uri=scope.db_uri) as session:
        change_user_story(session=session, **named, change=lambda head: StoryUpdate(f"{head}Not this page's"),
                          session_id="writer", harness="claude_code")

    assert refused.value.code == "not_found"
    assert versions(factory_home, item.notes_page_id) == [(1, None, "user", scope.user_id)]
    assert versions(factory_home, other.notes_page_id) == [(1, None, "user", scope.user_id)]
    assert versions(factory_home, findings["page_id"]) == [
        (1, None, "user", scope.user_id), (2, 1, "session", "writer"),
    ]
    assert factory_home.rows(sql="SELECT count(*) FROM factory_events WHERE kind = 'report.written'") == [(1,)]


@pytest.mark.parametrize(("action", "state"), [("done", "done"), ("drop", "dropped")])
async def test_a_closed_work_items_note_still_takes_an_append(
    caller, factory_home, factory_work_item_project, action, state,
):
    item, scope, client = note_item(caller, factory_work_item_project)
    start_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id, session_id="starter",
                    flow_step="start_work", launch_id="starter", start_line="Read the work item")
    coordinator = mcp.agent_token(scope, "coord", flow_agent="coordinator", work_item_id=None)
    lifecycle.transition(db_uri=scope.db_uri, owner=scope.user_id, ids=[item.id], action=action, choice=Confirmation())
    assert get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id).state == state

    # What the user asks for after the close still reaches the User story.
    assert await mcp.library_call(client, coordinator, TOOL, work_item_id=item.id, markdown="Left open") == {"version": 2}
    assert note_text(factory_home, item.notes_page_id) == f"{ORIGINAL}\n\nLeft open"


def todo_item(scope, project):
    """A to-do in ``project``, as the window captures one, with the coordinator's scope on its project."""
    scope = replace(scope, project_id=project, work_item_id=None)
    todo = capture_todo(db_uri=scope.db_uri, owner=scope.user_id,
                        capture=TodoCapture(title="Call the vendor", project_id=project, note="Ask about the retry"))
    assert (todo.item_type, todo.state) == ("todo", "draft")
    return todo, scope


async def test_a_to_do_takes_no_append_until_its_start_makes_it_a_work_item(
    caller, factory_home, factory_work_item_project,
):
    scope, _, client = caller
    todo, scope = todo_item(scope, factory_work_item_project)
    draft = create_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, project_id=scope.project_id,
                             item=WorkItemCreate(title="Fix the login test", text=ORIGINAL))
    assert (draft.item_type, draft.state) == ("work_item", "draft")
    coordinator = mcp.agent_token(scope, "coord", flow_agent="coordinator")
    captured = note_text(factory_home, todo.notes_page_id)

    # The person alone keeps a to-do's note: the project's coordinator is refused.
    refused = await mcp.library_call(client, coordinator, TOOL, work_item_id=todo.id, markdown="A suggestion")
    assert refused == "not_your_work_item"
    assert note_text(factory_home, todo.notes_page_id) == captured
    assert versions(factory_home, todo.notes_page_id) == [(1, None, "user", scope.user_id)]
    assert note_reports(factory_home, todo.notes_page_id) == []
    # A draft work item of the same project takes the coordinator's append.
    assert await mcp.library_call(client, coordinator, TOOL, work_item_id=draft.id, markdown="For the draft") == {"version": 2}
    assert note_text(factory_home, draft.notes_page_id) == f"{ORIGINAL}\n\nFor the draft"

    # The person's Start makes the to-do a work item, which takes appends as any other does.
    with write_transaction(db_uri=scope.db_uri) as session:
        started = start_todo_in_transaction(
            session=session, owner_user_id=scope.user_id, work_item_id=todo.id, project_id=scope.project_id,
            item=WorkItemCreate(title=todo.title, work_kind="small_fix"),
        )
    assert (started.item_type, started.notes_page_id) == ("work_item", todo.notes_page_id)
    assert await mcp.library_call(client, coordinator, TOOL, work_item_id=todo.id, markdown="From the coordinator") == {"version": 2}
    assert note_text(factory_home, todo.notes_page_id) == (
        captured + ("" if captured.endswith("\n") else "\n") + "\nFrom the coordinator"
    )


async def test_the_append_reads_the_work_items_type_in_its_write(
    caller, factory_home, factory_work_item_project, monkeypatch,
):
    scope, _, client = caller
    todo, scope = todo_item(scope, factory_work_item_project)
    gone, _ = todo_item(scope, factory_work_item_project)
    coordinator = mcp.agent_token(scope, "coord", flow_agent="coordinator")
    delete_todo(db_uri=scope.db_uri, owner=scope.user_id, work_item_id=gone.id)
    # The check before the write answers what it read a moment ago: a to-do it read as a work item, and a to-do
    # the person has deleted since. The write's own read refuses both.
    stale = {todo.id: todo.model_copy(update={"item_type": "work_item"}), gone.id: gone}
    monkeypatch.setattr(mcp_tools, "_agent_work_item", lambda *, caller, work_item_id: stale[work_item_id])
    for item in (todo, gone):
        refused = await mcp.library_call(client, coordinator, TOOL, work_item_id=item.id, markdown="A suggestion")
        assert refused == "not_your_work_item"
    assert versions(factory_home, todo.notes_page_id) == [(1, None, "user", scope.user_id)]
    assert note_reports(factory_home, todo.notes_page_id) == []


# Blank text and a NUL answer with the check's own message, which test_note_append_tool_contract.py pins.
@pytest.mark.parametrize("arguments", [
    {"markdown": ""}, {"markdown": 7}, {},
    {"markdown": "Text", "base_version": 1}, {"markdown": "Text", "page_id": "pg_1"},
])
async def test_an_append_needs_readable_markdown_and_takes_no_other_field(
    caller, factory_home, factory_work_item_project, arguments,
):
    item, scope, client = note_item(caller, factory_work_item_project)
    writer = coordinator_of(scope, "writer")
    assert await mcp.library_call(client, writer, TOOL, work_item_id=item.id, **arguments) == "invalid_argument"
    assert versions(factory_home, item.notes_page_id) == [(1, None, "user", scope.user_id)]


def test_the_input_refuses_text_utf8_cannot_encode():
    # A JSON decoder can hand over a lone surrogate, which no page body stores. The model's string type refuses it.
    with pytest.raises(ValidationError):
        mcp_tools.TOOLS[TOOL].input_model(work_item_id="item", markdown="lone \ud83d surrogate")
    assert mcp_tools.TOOLS[TOOL].input_model(work_item_id="item", markdown="whole \U0001f600 pair").markdown


async def test_a_note_past_the_size_limit_is_refused_and_nothing_changes(
    caller, factory_home, factory_work_item_project,
):
    item, scope, client = note_item(caller, factory_work_item_project)
    writer = coordinator_of(scope, "writer")
    file = mcp._page_file(factory_home, item.notes_page_id)
    file.write_text("The person's own edit", encoding="utf-8")
    existing_blobs = factory_home.rows(sql="SELECT sha256 FROM page_blobs ORDER BY sha256")
    room = LIBRARY_MAX_BODY_BYTES - len("The person's own edit\n\n".encode())

    assert await mcp.library_call(client, writer, TOOL, work_item_id=item.id, markdown="x" * (room + 1)) == "invalid_argument"
    # The refusal fails the whole write, so the edit it read in the file is still only in the file.
    assert versions(factory_home, item.notes_page_id) == [(1, None, "user", scope.user_id)]
    assert file.read_text(encoding="utf-8") == "The person's own edit"
    assert note_reports(factory_home, item.notes_page_id) == []
    assert factory_home.rows(sql="SELECT sha256 FROM page_blobs ORDER BY sha256") == existing_blobs

    assert await mcp.library_call(client, writer, TOOL, work_item_id=item.id, markdown="x" * room) == {"version": 3}
    assert len(file.read_bytes()) == LIBRARY_MAX_BODY_BYTES


async def test_text_that_can_never_fit_is_refused_before_the_write_starts(
    caller, factory_home, factory_work_item_project, monkeypatch,
):
    """Each character takes at least one byte of UTF-8, so text of more characters than the page's byte bound can
    never fit. The input refuses it with no write lock taken. Text of exactly the bound reaches the write, and fits a
    note that holds nothing else."""
    item, scope, client = note_item(caller, factory_work_item_project, text="")
    writer = coordinator_of(scope, "writer")
    writes = []
    write_transaction = mcp_tools.write_transaction

    def spied(**arguments):
        writes.append(arguments)
        return write_transaction(**arguments)

    monkeypatch.setattr(mcp_tools, "write_transaction", spied)

    over = "x" * (LIBRARY_MAX_BODY_BYTES + 1)
    assert await mcp.library_call(client, writer, TOOL, work_item_id=item.id, markdown=over) == "invalid_argument"
    assert writes == []
    assert versions(factory_home, item.notes_page_id) == [(1, None, "user", scope.user_id)]
    # A character of two bytes counts once, as the input counts characters, so the bound holds for it too.
    with pytest.raises(ValidationError):
        mcp_tools.TOOLS[TOOL].input_model(work_item_id=item.id, markdown="é" * (LIBRARY_MAX_BODY_BYTES + 1))

    fits = "x" * LIBRARY_MAX_BODY_BYTES
    assert await mcp.library_call(client, writer, TOOL, work_item_id=item.id, markdown=fits) == {"version": 2}
    assert writes == [{"db_uri": scope.db_uri}]
    assert len(mcp._page_file(factory_home, item.notes_page_id).read_bytes()) == LIBRARY_MAX_BODY_BYTES


async def test_library_write_refuses_a_user_story_and_names_what_changes_one(caller, factory_home, factory_work_item_project):
    item, scope, client = note_item(caller, factory_work_item_project)
    writer = member(scope, "writer")
    coordinator = mcp.agent_token(scope, "coord", flow_agent="coordinator", work_item_id=None)
    for token, names in ((writer, ("user_story_update", "your section of the Findings")), (coordinator, (TOOL,))):
        over = await mcp.library_call(client, token, "library_write", kind="user_story", title=item.title, markdown="Replaced",
                                      page_id=item.notes_page_id, base_version=1)
        new = await mcp.library_call(client, token, "library_write", kind="user_story", title="A second note", markdown="New")
        assert over == new and over["error"] == "not_your_page"
        assert all(name in over["action"] for name in names)
    assert versions(factory_home, item.notes_page_id) == [(1, None, "user", scope.user_id)]
    assert note_text(factory_home, item.notes_page_id) == ORIGINAL
    assert factory_home.rows(sql="SELECT kind, count(*) FROM library_pages GROUP BY kind ORDER BY kind") == [
        ("findings", 1), ("user_story", 1),
    ]


def test_two_calls_appending_at_once_both_land_every_line(caller, factory_home, factory_work_item_project):
    item, scope, _ = note_item(caller, factory_work_item_project)
    tool = mcp_tools.TOOLS[TOOL]
    names = ("first", "second")
    scope = replace(scope, flow_agent="coordinator", work_item_id=None)
    scope = replace(scope, launch_seq=mcp.launch(scope, "coord", "coord").row.seq)
    barrier = Barrier(2)

    def five_lines(name):
        answers = []
        for number in range(5):
            # Both calls start each round together, so every round, not only the first, contests the write.
            barrier.wait(timeout=5)
            answers.append(tool.handler(
                mcp_tools.caller_for(session_id="coord", scope=scope),
                tool.input_model(work_item_id=item.id, markdown=f"{name} line {number}"),
            ).model_dump())
        return answers

    with ThreadPoolExecutor(max_workers=2) as executor:
        answers = [answer for answered in executor.map(five_lines, names) for answer in answered]

    # No append answers a raced head: each one read the head inside its own write.
    assert sorted(answer["version"] for answer in answers) == list(range(2, 12))
    assert all(set(answer) == {"version"} for answer in answers)
    lines = note_text(factory_home, item.notes_page_id).split("\n\n")
    assert lines[0] == ORIGINAL
    assert sorted(lines[1:]) == sorted(f"{name} line {number}" for name in names for number in range(5))
    saved = versions(factory_home, item.notes_page_id)
    assert [(version, base) for version, base, _, _ in saved] == [(1, None), *((n, n - 1) for n in range(2, 12))]
    assert {(kind, actor) for _, _, kind, actor in saved[1:]} == {("session", "coord")}
    reports = note_reports(factory_home, item.notes_page_id)
    assert [data["version"] for _, _, _, data in reports] == list(range(2, 12))
    assert {data["concurrent_with"] for _, _, _, data in reports} == {None}


async def test_an_outside_edit_to_the_notes_file_survives_the_next_append(
    caller, factory_home, factory_work_item_project,
):
    item, scope, client = note_item(caller, factory_work_item_project)
    writer = coordinator_of(scope, "writer")
    file = mcp._page_file(factory_home, item.notes_page_id)
    file.write_text("Original request, with the person's correction\n", encoding="utf-8")

    assert await mcp.library_call(client, writer, TOOL, work_item_id=item.id, markdown="The agent's finding") == {"version": 3}

    assert [(version, base, kind) for version, base, kind, _ in versions(factory_home, item.notes_page_id)] == [
        (1, None, "user"), (2, 1, "external"), (3, 2, "session"),
    ]
    expected = "Original request, with the person's correction\n\nThe agent's finding"
    assert file.read_text(encoding="utf-8") == expected
    read = await mcp.library_call(client, writer, "work_item_get", work_item_id=item.id)
    assert read["user_story"] == {"version": 3, "markdown": expected}


async def test_only_the_coordinator_lists_the_tool(caller, factory_work_item_project):
    item, scope, client = note_item(caller, factory_work_item_project)

    async def listed(token):
        return {tool["name"]: tool for tool in (await mcp.rpc(client, token, "tools/list"))["result"]["tools"]}

    for agent in get_args(FlowAgent):
        coordinator = agent == "coordinator"
        tools = await listed(mcp.agent_token(scope, f"{agent}-session", flow_agent=agent,
                                             work_item_id=None if coordinator else item.id))
        assert (TOOL in tools) == coordinator, agent
        if not coordinator:
            continue
        assert tools[TOOL]["annotations"] == {"destructiveHint": False, "openWorldHint": False}, agent
        assert set(tools[TOOL]["inputSchema"]["properties"]) == {"work_item_id", "markdown"}
        assert set(tools[TOOL]["inputSchema"]["required"]) == {"work_item_id", "markdown"}
    # The tool writes only Cowork's own page, so no go waits on it.
    assert TOOL not in COWORK_WRITE_TOOLS


def test_the_contract_marker_names_the_tool_and_the_drafts_bound():
    marker = "work-item-note-append"
    assert marker in factory_api_markers()
    assert (FACTORY_API_MARKERS_DIR / f"{marker}.md").read_text(encoding="utf-8") == (
        "The MCP server serves work_item_note_append to the project's coordinator, which adds Markdown the user asked for to "
        "a work item's User story, above its State section, at the end of that section when the Markdown starts with a "
        "State heading, or at the end of its Acceptance criteria when the Markdown is only checkbox items, as one version "
        "and answers its version. Each append emits report.written with report_kind user_story. Plan's sign-off takes a "
        f"draft of up to {START_DRAFT_MAX_CHARS:,} characters, which becomes the User story's next version when "
        "the user signs off.\n"
    )


@pytest.mark.parametrize("harness", ["claude_code", "codex_tab", "codex_engine", "anton"])
def test_the_tool_is_offered_on_every_harness(harness):
    tool = mcp_tools.TOOLS[TOOL]
    assert tool.offered_to(flow_agent="coordinator", harness=harness, work_item_id=None)
    assert not tool.offered_to(flow_agent="build", harness=harness, work_item_id="item")


@pytest.mark.parametrize("agent", [agent for agent in get_args(FlowAgent) if agent != "coordinator"])
async def test_any_other_agents_call_is_refused_with_what_to_use_instead(
    caller, factory_home, factory_work_item_project, agent,
):
    item, scope, client = note_item(caller, factory_work_item_project)
    token = member(scope, "writer", flow_agent=agent)
    refused = await mcp.library_call(client, token, TOOL, work_item_id=item.id, markdown="A finding")
    assert refused == NOT_THE_COORDINATOR
    assert versions(factory_home, item.notes_page_id) == [(1, None, "user", scope.user_id)]


async def test_an_append_goes_above_the_state_section(caller, factory_home, factory_work_item_project):
    story = "# Fix the login test\n\n## Acceptance criteria\n\n- [ ] It passes.\n\n## State\n\nWaiting.\n"
    item, scope, client = note_item(caller, factory_work_item_project, text=story)
    token = coordinator_of(scope)
    assert await mcp.library_call(client, token, TOOL, work_item_id=item.id, markdown="Run it on Linux too.") == {"version": 2}
    assert note_text(factory_home, item.notes_page_id) == story.replace("## State", "Run it on Linux too.\n\n## State")
