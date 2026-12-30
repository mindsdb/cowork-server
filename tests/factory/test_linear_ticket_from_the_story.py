"""Create the ticket sends the User story's own text: the card takes the page's newest version, follows it while the
card is open, and saves the person's edit of it as their version, so the ticket and the page hold one text."""

import pytest

from cowork.factory import linear_writes
from cowork.factory.ask_answers import AskError
from cowork.factory.contract import LINEAR_CREATE_TOOL
from cowork.factory.linear_contracts import LinearCreateInput, LinearRefusal
from cowork.factory.models import AskRow, LinearWriteReceipt
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.test_handoffs import asks
from tests.factory.test_linear_writes import (  # noqa: F401 - provider is a fixture
    CREATE, ask_answer, call, link_nothing, provider, shown_card, signed, wait_for_ask, world,
)
from tests.factory.test_start_draft_sign_off import answer
from tests.factory.test_user_story_pages import window_save
from tests.factory.test_work_item_note_append import TOOL, coordinator_of, note_text, versions

caller = mcp.caller
api = start_box.api

PLAN = "# Retry the sync\n\nRetry three times, then show the error."
EDITED = f"{PLAN}\n\nLog each retry."
TITLE = LinearCreateInput(title="Retry the sync")


@pytest.fixture
def signed_plan(caller, api, factory_work_item_project, provider, monkeypatch):  # noqa: F811
    """A Plan whose sign-off saved ``PLAN`` as version 2 of the User story, with its ticket still to create."""
    link_nothing(monkeypatch)

    async def sign():
        item, scope, sid, token, client = world(caller, factory_work_item_project)
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=PLAN)
        gate, = asks(scope)
        async with api as web:
            assert (await answer(web, gate, "sign_off")).status_code == 200
        return item, scope, sid, token, client

    return sign


async def test_the_card_takes_the_head_and_follows_it_until_the_create(signed_plan, provider, factory_home):  # noqa: F811
    """The person edits the page before the card opens, and again while it is open. The card shows each, and the ticket
    is created from the newest, whatever description the agent sent."""
    item, scope, sid, _, _ = await signed_plan()
    window_save(scope, item, base=2, markdown=EDITED)
    task = call(scope, sid, LinearCreateInput(title=TITLE.title, description="The agent's own summary"))
    row = await wait_for_ask(scope, task)
    assert (row.linear_write["description"], row.linear_write["story_version"]) == (EDITED, 3)

    newest = f"{EDITED}\n\nStop at midnight."
    window_save(scope, item, base=3, markdown=newest)
    card = shown_card(scope, row.ask_id)
    assert (card["description"], card["story_version"]) == (newest, 4)
    ask_answer(scope, row.ask_id, decision="allow_once", title=TITLE.title, description=newest)
    assert (await task)["id"] == "ENG-1"
    assert [(made["title"], made["description"]) for made in provider.created] == [(TITLE.title, newest)]
    # The ticket was created as the page reads, so the click saved no version.
    assert len(versions(factory_home, item.notes_page_id)) == 4


async def test_a_click_on_a_text_the_card_moved_on_from_creates_nothing(signed_plan, provider, factory_home):  # noqa: F811
    """The window drew version 2. Its Create, sent as the page moves to version 3, holds the old text, which would
    otherwise read as the person's edit and undo version 3."""
    item, scope, sid, _, _ = await signed_plan()
    task = call(scope, sid, TITLE)
    row = await wait_for_ask(scope, task)
    window_save(scope, item, base=2, markdown=EDITED)
    for version in (2, None):
        with pytest.raises(AskError) as refused:
            ask_answer(scope, row.ask_id, decision="allow_once", title=TITLE.title, description=PLAN,
                       story_version=version)
        assert (refused.value.status_code, refused.value.body) == (409, {"reason": "linear_changed"})
    # An answer that names no version, as an older window sends it, is refused with the card's own text too.
    with pytest.raises(AskError) as refused:
        ask_answer(scope, row.ask_id, decision="allow_once", title=TITLE.title, description=EDITED, story_version=None)
    assert (refused.value.status_code, refused.value.body) == (409, {"reason": "linear_changed"})
    assert provider.created == [] and note_text(factory_home, item.notes_page_id) == EDITED
    ask_answer(scope, row.ask_id, decision="allow_once", title=TITLE.title, description=EDITED)
    await task
    assert provider.created[0]["description"] == EDITED


async def test_an_edit_of_the_file_that_no_read_kept_reaches_the_card_before_the_create(
    signed_plan, provider, factory_home,  # noqa: F811
):
    item, scope, sid, _, _ = await signed_plan()
    task = call(scope, sid, TITLE)
    row = await wait_for_ask(scope, task)
    mcp._page_file(factory_home, item.notes_page_id).write_text(EDITED, encoding="utf-8")
    with pytest.raises(AskError) as refused:
        ask_answer(scope, row.ask_id, decision="allow_once", title=TITLE.title, description=PLAN)
    assert (refused.value.status_code, refused.value.body) == (409, {"reason": "linear_changed"})
    card = shown_card(scope, row.ask_id)
    assert (card["description"], card["story_version"]) == (EDITED, 3)
    ask_answer(scope, row.ask_id, decision="allow_once", title=TITLE.title, description=EDITED)
    await task
    assert provider.created[0]["description"] == EDITED


async def test_an_edit_on_the_card_is_the_users_next_version_and_makes_one_issue(
    signed_plan, provider, factory_home,  # noqa: F811
):
    item, scope, sid, _, _ = await signed_plan()
    task = call(scope, sid, TITLE)
    row = await wait_for_ask(scope, task)
    ask_answer(scope, row.ask_id, decision="allow_once", title="Retry the nightly sync", description=EDITED)
    assert (await task)["id"] == "ENG-1"
    assert versions(factory_home, item.notes_page_id)[-1] == (3, 2, "user", scope.user_id)
    assert note_text(factory_home, item.notes_page_id) == EDITED
    assert [(made["title"], made["description"]) for made in provider.created] == [("Retry the nightly sync", EDITED)]
    # The same click again answers a closed ask, and the agent's next call finds the ticket made.
    with pytest.raises(AskError):
        ask_answer(scope, row.ask_id, decision="allow_once", title="Retry the nightly sync", description=EDITED)
    with pytest.raises(LinearRefusal, match="not_allowed"):
        await call(scope, sid, TITLE, 2)
    assert len(provider.created) == 1 and len(versions(factory_home, item.notes_page_id)) == 3


async def test_a_retry_after_a_lost_reply_keeps_the_edit_and_the_reserved_id(
    signed_plan, provider, factory_home, monkeypatch,  # noqa: F811
):
    """Linear took the first create and its reply was lost. The next card shows the person's edited text, and its
    create sends the same reserved id, so Linear answers the one issue instead of making a second."""
    item, scope, sid, _, _ = await signed_plan()
    tried, create = [], provider.create

    def lose_the_reply(**kwargs):
        tried.append(kwargs["id"])
        raise LinearRefusal("linear_failed: no reply")

    with monkeypatch.context() as broken:
        broken.setattr(provider, "create", lose_the_reply)
        task = call(scope, sid, TITLE)
        row = await wait_for_ask(scope, task)
        ask_answer(scope, row.ask_id, decision="allow_once", title=TITLE.title, description=EDITED)
        with pytest.raises(LinearRefusal, match="no reply"):
            await task
    provider.left[("ENG", tried[0])] = provider.issue("ENG-7")
    monkeypatch.setattr(provider, "create", create)
    task = call(scope, sid, TITLE, 2)
    row = await wait_for_ask(scope, task)
    assert (row.linear_write["description"], row.linear_write["story_version"]) == (EDITED, 3)
    ask_answer(scope, row.ask_id, decision="allow_once", title=TITLE.title, description=EDITED)
    await task
    assert [made["id"] for made in provider.created] == tried
    with read_transaction(db_uri=scope.db_uri) as db:
        assert db.get(LinearWriteReceipt, (scope.work_item_id, "ticket")).provider_id == tried[0]


async def test_a_plan_signed_before_it_was_a_version_makes_its_ticket_from_the_signed_draft(
    caller, factory_home, factory_work_item_project, provider, monkeypatch,  # noqa: F811
):
    """Its User story holds the request and the draft together, so the card shows the draft the person signed, until
    their edit on the card is the page's text and every later card reads the page."""
    item, scope, sid = await signed(caller, factory_work_item_project)
    link_nothing(monkeypatch)
    window_save(scope, item, base=1, markdown=f"The request.\n\n{CREATE.description}")
    task = call(scope, sid, CREATE)
    row = await wait_for_ask(scope, task)
    assert (row.linear_write["description"], row.linear_write["story_version"]) == (CREATE.description, 2)

    def fail(**_):
        raise LinearRefusal("linear_failed: no reply")

    with monkeypatch.context() as broken:
        broken.setattr(provider, "create", fail)
        ask_answer(scope, row.ask_id, decision="allow_once", title=CREATE.title, description=EDITED)
        with pytest.raises(LinearRefusal, match="no reply"):
            await task
    assert note_text(factory_home, item.notes_page_id) == EDITED
    task = call(scope, sid, CREATE, 2)
    row = await wait_for_ask(scope, task)
    assert (row.linear_write["description"], row.linear_write["story_version"]) == (EDITED, 3)
    ask_answer(scope, row.ask_id, decision="deny")
    with pytest.raises(LinearRefusal, match="ask_denied"):
        await task


@pytest.mark.parametrize(("text", "said"), [
    ("x" * 65_537, "the User story holds 65,537 characters"),
    ("The form\nPassword: at least 12 characters", "the User story, line 2 holds text that looks like a credential"),
], ids=["past Linear's limit", "credential-shaped"])
async def test_a_story_the_card_cannot_show_whole_opens_no_card_and_stops_an_open_one(
    signed_plan, provider, text, said,  # noqa: F811
):
    item, scope, sid, _, _ = await signed_plan()
    task = call(scope, sid, TITLE)
    row = await wait_for_ask(scope, task)
    window_save(scope, item, base=2, markdown=text)
    # The open card keeps the text it can show, and its Create is refused until the page can be shown again.
    assert (shown_card(scope, row.ask_id)["description"], shown_card(scope, row.ask_id)["story_version"]) == (PLAN, 2)
    with pytest.raises(AskError) as held:
        ask_answer(scope, row.ask_id, decision="allow_once", title=TITLE.title, description=PLAN)
    assert (held.value.status_code, held.value.body) == (409, {"reason": "linear_changed"})
    ask_answer(scope, row.ask_id, decision="deny")
    with pytest.raises(LinearRefusal, match="ask_denied"):
        await task
    with pytest.raises(LinearRefusal) as refused:
        await call(scope, sid, TITLE, 2)
    assert said in str(refused.value) and "12 characters" not in str(refused.value)
    assert provider.created == [] and [ask.state for ask in asks(scope) if ask.linear_write] == ["answered"]


async def test_a_page_that_cannot_take_the_cards_edit_keeps_the_card_open(
    signed_plan, provider, factory_home, monkeypatch,  # noqa: F811
):
    item, scope, sid, _, _ = await signed_plan()
    task = call(scope, sid, TITLE)
    row = await wait_for_ask(scope, task)
    file = mcp._page_file(factory_home, item.notes_page_id)
    held = file.read_bytes()
    file.write_bytes(b"caf\xe9 is not UTF-8\n")
    with pytest.raises(AskError) as refused:
        ask_answer(scope, row.ask_id, decision="allow_once", title=TITLE.title, description=EDITED)
    assert (refused.value.status_code, refused.value.body) == (409, {"reason": "page_file_not_text"})
    assert "published" not in shown_card(scope, row.ask_id) and len(versions(factory_home, item.notes_page_id)) == 2
    file.write_bytes(held)
    ask_answer(scope, row.ask_id, decision="allow_once", title=TITLE.title, description=EDITED)
    await task
    assert note_text(factory_home, item.notes_page_id) == EDITED


async def test_text_the_coordinator_adds_after_the_sign_off_is_in_the_ticket_the_person_reads(
    signed_plan, provider,  # noqa: F811
):
    item, scope, sid, token, client = await signed_plan()
    coordinator = coordinator_of(scope)
    assert await mcp.library_call(client, coordinator, TOOL, work_item_id=item.id, markdown="Asked in chat: log it.") == {
        "version": 3}
    task = call(scope, sid, TITLE)
    row = await wait_for_ask(scope, task)
    assert row.linear_write["description"] == f"{PLAN}\n\nAsked in chat: log it."
    with read_transaction(db_uri=scope.db_uri) as db:
        assert linear_writes._binding(db.get(AskRow, row.ask_id)).story_version == 3
    ask_answer(scope, row.ask_id, decision="deny")
    with pytest.raises(LinearRefusal, match="ask_denied"):
        await task


async def test_an_approval_in_the_tabs_hook_is_spent_by_its_call_though_the_page_moved_on(
    caller, api, provider, factory_work_item_project, monkeypatch,  # noqa: F811
):
    """The hook's card was approved, and a version was saved before the tool call arrived. The call takes that card
    over and creates the ticket from the text the person approved, with no second card."""
    link_nothing(monkeypatch)
    item, scope, sid, token, client = world(caller, factory_work_item_project, harness="claude_code")
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=PLAN)
    async with api as web:
        assert (await answer(web, asks(scope)[0], "sign_off")).status_code == 200
    with write_transaction(db_uri=scope.db_uri) as db:
        hook = linear_writes.prepare_hook(db=db, scope=scope, session_id=sid, tool_name=LINEAR_CREATE_TOOL,
                                          arguments=TITLE.model_dump(), ask_id="hook-ticket")
    ask_answer(scope, hook.ask_id, decision="allow_once", title=TITLE.title, description=PLAN)
    window_save(scope, item, base=2, markdown=EDITED)
    assert (await call(scope, sid, TITLE))["id"] == "ENG-1"
    assert [made["description"] for made in provider.created] == [PLAN]
    assert [row.ask_id for row in asks(scope) if row.linear_write] == [hook.ask_id]
