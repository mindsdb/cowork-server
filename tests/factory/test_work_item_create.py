"""The coordinator's ``work_item_create``: a work item added on the user's ask, marked as the coordinator's, with
Plan's card waiting for the user's Start, refused whole for any caller but the project's current coordinator and for a
bad argument, and never markable by the window."""

from dataclasses import replace

import pytest
from sqlmodel import func, select

from cowork.factory.coordinator import coordinator_start_line
from cowork.factory.event_stream import events_after
from cowork.factory.library import get_page
from cowork.factory.models import AskRow, FactoryWorkItemRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import TODO_TEXT_MAX_CHARS, TODO_TITLE_MAX_CHARS
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction
from tests.factory.test_factory_mcp import agent_token, call, caller, rpc  # noqa: F401 - caller is a fixture

COORDINATOR = "coord-alpha"
LINEAR = "https://linear.app/acme/issue/ENG-123/flaky-export-test"


@pytest.fixture
def coordinator(caller, factory_work_item_project):
    """The project's coordinator, its token and the MCP client."""
    scope, _, client = caller
    scope = replace(scope, project_id=factory_work_item_project, harness="claude_code", launch_mode="own_login")
    token = agent_token(scope, COORDINATOR, flow_agent="coordinator", work_item_id=None)
    return scope, token, client


def _items(scope) -> list[FactoryWorkItemRow]:
    with read_transaction(db_uri=scope.db_uri) as session:
        return list(session.exec(select(FactoryWorkItemRow)).all())


async def test_the_coordinator_adds_a_work_item_marked_as_its_own_with_its_description_and_ticket(coordinator):
    scope, token, client = coordinator
    answer = await call(client, token, "work_item_create", title="Fix the flaky\nexport test",
                        description="The user asked: look at the export test that fails on CI.", source_url=LINEAR)
    assert set(answer) == {"work_item_id", "short_id", "item_type"}
    assert (answer["short_id"], answer["item_type"]) == (answer["work_item_id"][:8], "work_item")
    item = get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=answer["work_item_id"])
    assert (item.item_type, item.state, item.flow_step, item.work_kind, item.session_ids, item.project_id) == (
        "work_item", "draft", "start_work", None, [], scope.project_id)
    # The title is one line, as a capture's is, and the link becomes the work item's one source.
    assert item.title == "Fix the flaky export test"
    assert [(source.provider, source.ref, source.url) for source in item.sources] == [("linear", "ENG-123", LINEAR)]
    assert item.origin is not None
    assert item.origin.model_dump(mode="json") == {
        "page_id": None, "session_id": COORDINATOR, "url": None, "line": None, "added_by": "coordinator",
    }
    note = get_page(db_uri=scope.db_uri, owner_user_id=scope.user_id, page_id=item.notes_page_id).body_markdown
    assert note == "The user asked: look at the export test that fails on CI."
    # The window reads the mark in its snapshot.
    snapshot = read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id)
    (entry,) = [row for row in snapshot.work_items if row.id == item.id]
    assert entry.origin is not None and entry.origin.added_by == "coordinator"


async def test_adding_a_work_item_opens_plans_card_with_no_go_and_starts_no_agent(coordinator):
    scope, token, client = coordinator
    answer = await call(client, token, "work_item_create", title="Rotate the deploy key", description="Asked today.")
    with read_transaction(db_uri=scope.db_uri) as session:
        (row,) = session.exec(select(AskRow)).all()
    # The card a Start the coordinator prepares opens: Plan's, proposed by no session, waiting in the Inbox.
    assert (row.kind, row.state, row.work_item_id, row.session_id) == (
        "next_agent", "open", answer["work_item_id"], None)
    assert row.proposal is not None
    assert (row.proposal["flow_agent"], row.proposal["proposed_by_session_id"]) == ("start_work", None)
    assert row.answered_at is None
    item = get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=answer["work_item_id"])
    assert item.session_ids == []
    kinds = [event.kind for event in events_after(db_uri=scope.db_uri, after=0)
             if event.work_item_id == answer["work_item_id"]]
    assert kinds[0] == "work_item.created"
    assert "ask.opened" in kinds and "ask.answered" not in kinds


async def test_a_github_issue_or_pr_link_is_the_source_and_no_link_leaves_none(coordinator):
    scope, token, client = coordinator
    pr = "https://github.com/acme/app/pull/812/files"
    issue = "https://github.com/acme/app/issues/40"
    for url, expected in ((pr, ("github", "acme/app#812", "pull_request")), (issue, ("github", "acme/app#40", "issue"))):
        answer = await call(client, token, "work_item_create", title="Follow up", description="d", source_url=url)
        (source,) = get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id,
                                  work_item_id=answer["work_item_id"]).sources
        assert (source.provider, source.ref, source.kind) == expected
    answer = await call(client, token, "work_item_create", title="No ticket", description="d")
    assert get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id,
                         work_item_id=answer["work_item_id"]).sources == []


@pytest.mark.parametrize(("case", "arguments"), [
    ("blank title", {"title": " \n\t "}),
    ("hidden characters only", {"title": "\u202e\u200f\U000e0041\x07"}),
    ("long title", {"title": "t" * (TODO_TITLE_MAX_CHARS + 1)}),
    ("blank description", {"description": " \n "}),
    ("NUL in description", {"description": "a\x00b"}),
    ("long description", {"description": "d" * (TODO_TEXT_MAX_CHARS + 1)}),
    ("plain web link", {"source_url": "https://example.test/page"}),
    ("http Linear link", {"source_url": "http://linear.app/acme/issue/ENG-1"}),
    ("link with a password", {"source_url": "https://u:p@github.com/acme/app/issues/1"}),
])
async def test_each_bad_argument_is_refused_and_adds_nothing(coordinator, case, arguments):
    scope, token, client = coordinator
    answer = await call(client, token, "work_item_create", **{"title": "Fix it", "description": "d", **arguments})
    assert isinstance(answer, str) and answer.startswith("invalid_argument"), case
    assert _items(scope) == []
    with read_transaction(db_uri=scope.db_uri) as session:
        assert session.exec(select(func.count()).select_from(AskRow)).one() == 0


async def test_only_the_projects_current_coordinator_adds_a_work_item(coordinator):
    scope, token, client = coordinator
    build = agent_token(scope, "build-session", flow_agent="build", work_item_id=None)
    tools = {tool["name"] for tool in (await rpc(client, build, "tools/list"))["result"]["tools"]}
    assert "work_item_create" not in tools
    assert await call(client, build, "work_item_create", title="Fix it", description="d") == "wrong_agent"
    # A replacement coordinator's newer launch takes over, and the one it replaces adds nothing.
    successor = agent_token(scope, "coord-alpha-2", flow_agent="coordinator", work_item_id=None)
    assert await call(client, token, "work_item_create", title="Fix it", description="d") == "wrong_agent"
    assert _items(scope) == []
    answer = await call(client, successor, "work_item_create", title="Fix it", description="d")
    item = get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=answer["work_item_id"])
    assert item.origin is not None and item.origin.session_id == "coord-alpha-2"


async def test_the_coordinators_tool_list_and_start_line_name_the_tool_and_when_to_use_it(coordinator):
    _, token, client = coordinator
    tools = {tool["name"]: tool for tool in (await rpc(client, token, "tools/list"))["result"]["tools"]}
    described = tools["work_item_create"]
    assert "the user says yes" in described["description"]
    assert described["annotations"]["destructiveHint"] is False
    assert described["annotations"]["openWorldHint"] is False
    line = coordinator_start_line(label="alpha")
    assert "add it as a work item with work_item_create" in line
    assert "add it only after the user says yes" in line
    # Work the coordinator finds itself waits on a yes to an ask_user, never on a question in chat text.
    assert "ask the user with ask_user whether to add the work item" in line
    assert "ask the user with ask_user whether to add it, never only in your reply" in described["description"]
    assert "ask the user with ask_user whether to add the work item, never only in your reply" in line
    # The user's word for the work doesn't change the tool: a to-do ask still adds a work item.
    assert "An ask for a to-do, a task or a follow-up is an ask for new work too" in described["description"]
    assert "also when the user calls it a to-do, a task or a follow-up" in line
