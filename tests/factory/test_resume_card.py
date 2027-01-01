"""resume_card_write saves the caller's own resume card, one Library page per session, a new version each call."""

from cowork.factory import library
from tests.factory import test_factory_mcp
from tests.factory.test_factory_mcp import _actors, _page_file, agent_token, denials, library_call

#: The MCP caller fixture, registered here under its own name.
mcp_caller = test_factory_mcp.caller

PAGE = "SELECT kind, title, writer_session_id, writer_flow_agent, work_item_id, head_version FROM library_pages WHERE page_id = ?"


def card_pages(factory_home):
    return factory_home.rows(sql="SELECT page_id, writer_session_id FROM library_pages WHERE kind = 'resume' ORDER BY created_at")


def versions(factory_home, page_id):
    return factory_home.rows(sql="SELECT version, sha256 FROM page_versions WHERE page_id = ? ORDER BY version", parameters=(page_id,))


async def test_the_first_call_stores_version_1_of_a_resume_page_the_caller_writes(mcp_caller, factory_home):
    scope, token, client = mcp_caller
    saved = await library_call(client, token, "resume_card_write", markdown="## Where I stand\n\nTests pass.\n")
    page_id = saved["page_id"]
    assert saved == {"page_id": page_id, "version": 1}
    assert factory_home.rows(sql=PAGE, parameters=(page_id,)) == [
        ("resume", library.RESUME_CARD_TITLE, "caller", scope.flow_agent, scope.work_item_id, 1),
    ]
    assert [(version, factory_home.stored_json(actor)) for version, actor in factory_home.rows(
        sql="SELECT version, actor FROM page_versions WHERE page_id = ?", parameters=(page_id,),
    )] == [(1, {"kind": "session", "id": "caller"})]
    assert _page_file(factory_home, page_id).read_bytes() == b"## Where I stand\n\nTests pass.\n"


async def test_a_second_call_saves_version_2_of_the_same_page(mcp_caller, factory_home):
    _, token, client = mcp_caller
    first = await library_call(client, token, "resume_card_write", markdown="v1\n")
    second = await library_call(client, token, "resume_card_write", markdown="v2\n")
    assert second == {"page_id": first["page_id"], "version": 2}
    assert card_pages(factory_home) == [(first["page_id"], "caller")]
    assert _actors(factory_home, first["page_id"]) == [(1, None, "session"), (2, 1, "session")]
    assert _page_file(factory_home, first["page_id"]).read_bytes() == b"v2\n"


async def test_another_session_gets_its_own_card_and_leaves_the_first_unchanged(mcp_caller, factory_home):
    scope, token, client = mcp_caller
    peer = agent_token(scope, "peer")
    mine = await library_call(client, token, "resume_card_write", markdown="mine\n")
    before = versions(factory_home, mine["page_id"])
    theirs = await library_call(client, peer, "resume_card_write", markdown="theirs\n")
    assert theirs["page_id"] != mine["page_id"]
    assert theirs["version"] == 1
    assert card_pages(factory_home) == [(mine["page_id"], "caller"), (theirs["page_id"], "peer")]
    assert versions(factory_home, mine["page_id"]) == before
    assert _page_file(factory_home, mine["page_id"]).read_bytes() == b"mine\n"


async def test_the_coordinator_writes_its_own_card_with_no_work_item(mcp_caller, factory_home):
    scope, _, client = mcp_caller
    coordinator = agent_token(scope, "coord", flow_agent="coordinator", work_item_id=None)
    saved = await library_call(client, coordinator, "resume_card_write", markdown="Open asks: none.\n")
    assert saved["version"] == 1
    assert factory_home.rows(sql=PAGE, parameters=(saved["page_id"],)) == [
        ("resume", library.RESUME_CARD_TITLE, "coord", "coordinator", None, 1),
    ]


async def test_a_call_naming_a_page_or_a_session_is_refused_and_changes_no_page(mcp_caller, factory_home):
    scope, token, client = mcp_caller
    peer = agent_token(scope, "peer")
    mine = await library_call(client, token, "resume_card_write", markdown="mine\n")
    theirs = await library_call(client, peer, "resume_card_write", markdown="theirs\n")
    pages = factory_home.rows(sql="SELECT page_id, head_version, updated_at FROM library_pages ORDER BY page_id")
    stored = {page_id: versions(factory_home, page_id) for page_id in (mine["page_id"], theirs["page_id"])}
    for extra in ({"page_id": theirs["page_id"]}, {"session_id": "peer"}, {"page_id": mine["page_id"]}):
        assert await library_call(client, token, "resume_card_write", markdown="planted\n", **extra) == "invalid_argument"
    assert factory_home.rows(sql="SELECT page_id, head_version, updated_at FROM library_pages ORDER BY page_id") == pages
    assert {page_id: versions(factory_home, page_id) for page_id in stored} == stored
    assert _page_file(factory_home, theirs["page_id"]).read_bytes() == b"theirs\n"


async def test_library_write_still_refuses_a_resume_page(mcp_caller, factory_home):
    _, token, client = mcp_caller
    card = await library_call(client, token, "resume_card_write", markdown="mine\n")
    assert await library_call(client, token, "library_write", kind="resume", title="Resume card", markdown="x") == "not_your_page"
    assert await library_call(
        client, token, "library_write", kind="resume", title="Resume card", markdown="x", page_id=card["page_id"],
        base_version=1,
    ) == "not_your_page"
    assert denials(factory_home, "caller") == [("library_write", "not_your_page")] * 2
    assert versions(factory_home, card["page_id"])[-1][0] == 1


async def test_each_call_appends_one_resume_card_event_and_no_report_event(mcp_caller, factory_home):
    scope, token, client = mcp_caller
    first = await library_call(client, token, "resume_card_write", markdown="v1\n")
    second = await library_call(client, token, "resume_card_write", markdown="v2\n")
    written = factory_home.rows(sql="""
        SELECT user_id, project_id, session_id, work_item_id, harness, source, data
        FROM factory_events WHERE kind = 'resume_card.written' ORDER BY seq
        """)
    envelope = (scope.user_id, scope.project_id, "caller", scope.work_item_id, scope.harness, "mcp")
    assert [(*row[:-1], factory_home.stored_json(row[-1])) for row in written] == [
        (*envelope, {"page_id": first["page_id"], "version": 1}),
        (*envelope, {"page_id": second["page_id"], "version": 2}),
    ]
    assert factory_home.rows(sql="SELECT count(*) FROM factory_events WHERE kind = 'report.written'") == [(0,)]


async def test_the_card_is_not_in_the_library_list(mcp_caller, factory_home):
    scope, token, client = mcp_caller
    card = await library_call(client, token, "resume_card_write", markdown="mine\n")
    report = await library_call(client, token, "library_write", kind="findings", title="Report", markdown="found it")
    listed = library.list_pages(db_uri=scope.db_uri, owner_user_id=scope.user_id, project_id=scope.project_id)
    assert [page.page_id for page in listed] == [report["page_id"]]
    assert card["page_id"] != report["page_id"]


async def test_a_call_after_an_outside_edit_keeps_the_edit_and_saves_on_its_head(mcp_caller, factory_home):
    _, token, client = mcp_caller
    card = await library_call(client, token, "resume_card_write", markdown="v1\n")
    _page_file(factory_home, card["page_id"]).write_bytes(b"edited in an editor\n")
    saved = await library_call(client, token, "resume_card_write", markdown="v3\n")
    assert saved == {"page_id": card["page_id"], "version": 3}
    assert _actors(factory_home, card["page_id"]) == [(1, None, "session"), (2, 1, "external"), (3, 2, "session")]
    assert _page_file(factory_home, card["page_id"]).read_bytes() == b"v3\n"
