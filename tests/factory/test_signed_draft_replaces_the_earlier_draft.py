"""The description holds one ticket: a Plan draft the person signs off after an earlier one takes the earlier
draft's place, in one version that History can undo, while the description still holds that draft as Cowork added
it."""

import pytest

from cowork.factory.handoffs import SignedDraft, read_signed_draft
from cowork.factory.work_items import get_work_item
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.test_handoffs import asks, running
from tests.factory.test_start_draft_sign_off import answer, draft_of
from tests.factory.test_work_item_note_append import (
    TOOL,
    member,
    note_reports,
    note_text,
    versions,
)

caller = mcp.caller
api = start_box.api

FIRST = "Ticket, first draft."
REVISED = "Ticket, revised draft."


async def sign_off(web, scope, client, token, draft):
    """Plan sends ``draft`` for sign-off and the person signs it off."""
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=draft)
    gate = asks(scope)[-1]
    assert (gate.kind, gate.state, gate.summary) == ("sign_off", "open", draft)
    signed = await answer(web, gate, "sign_off")
    assert signed.status_code == 200, signed.text


@pytest.mark.parametrize(("first", "stored"), [
    (FIRST, FIRST),
    (draft_of(9_000), draft_of(9_000)),
    # The earlier draft is found as the append stored it: without its leading blank lines, and with its open fence
    # closed.
    ("\n\nTicket:\n\n```\nan open fence", "Ticket:\n\n```\nan open fence\n```"),
], ids=["a short draft", "a 9,000-character draft", "a draft the append changed"])
async def test_a_revised_draft_takes_the_signed_drafts_place(
    caller, api, factory_home, factory_work_item_project, first, stored,
):
    item, scope, sid, token, client = running(caller, factory_work_item_project)
    original = note_text(factory_home, item.notes_page_id)
    async with api as web:
        await sign_off(web, scope, client, token, first)
        assert note_text(factory_home, item.notes_page_id) == f"{original}\n\n{stored}"
        await sign_off(web, scope, client, token, REVISED)

    assert note_text(factory_home, item.notes_page_id) == f"{original}\n\n{REVISED}"
    # The replacement is one version of Plan's, so History still holds the first draft one step back.
    assert versions(factory_home, item.notes_page_id) == [
        (1, None, "user", scope.user_id), (2, 1, "session", sid), (3, 2, "session", sid),
    ]
    assert [data["version"] for _, _, _, data in note_reports(factory_home, item.notes_page_id)] == [2, 3]


async def test_the_description_holds_one_ticket_heading(caller, api, factory_home, factory_work_item_project):
    """Two signed tickets under the same heading leave that heading once, over the revised ticket."""
    item, scope, _, token, client = running(caller, factory_work_item_project)
    first, revised = "# Retry uploads\n\nRetry three times.", "# Retry uploads\n\nNever retry. Show the error."
    async with api as web:
        for draft in (first, revised):
            await sign_off(web, scope, client, token, draft)
    held = note_text(factory_home, item.notes_page_id)
    assert held.count("# Retry uploads") == 1 and held.endswith(f"\n\n{revised}")


@pytest.mark.parametrize("ending", ["", "\n", "\n\n", "\r\n", "\r\n\r\n"])
async def test_an_append_after_the_signed_draft_stays_where_it_is(
    caller, api, factory_home, factory_work_item_project, ending,
):
    item, scope, _, token, client = running(caller, factory_work_item_project)
    original = note_text(factory_home, item.notes_page_id)
    builder = member(scope, "builder", flow_agent="build")
    async with api as web:
        await sign_off(web, scope, client, token, FIRST + ending)
        assert await mcp.library_call(client, builder, TOOL, work_item_id=item.id, markdown="Built it.") == {"version": 3}
        await sign_off(web, scope, client, token, REVISED)

    assert note_text(factory_home, item.notes_page_id) == f"{original}\n\n{REVISED}\n\nBuilt it."


@pytest.mark.parametrize("edit", ["reworded", "repeated", "prefix", "suffix"])
async def test_a_signed_draft_the_person_reworded_or_repeated_keeps_their_text_and_takes_the_revision_after_it(
    caller, api, factory_home, factory_work_item_project, edit,
):
    """Cowork replaces only its own text, as it added it, in the one place it stands. Anything else is the
    person's, so the revised draft lands after it."""
    item, scope, _, token, client = running(caller, factory_work_item_project)
    original = note_text(factory_home, item.notes_page_id)
    file = mcp._page_file(factory_home, item.notes_page_id)
    async with api as web:
        await sign_off(web, scope, client, token, FIRST)
        edited = {
            "prefix": f"{original}\n\nPlease keep {FIRST}",
            "suffix": f"{original}\n\n{FIRST} Leave the queue alone.",
            "reworded": f"{original}\n\nTicket, first draft, as the person reworded it.",
            "repeated": f"{original}\n\n{FIRST}\n\n{FIRST}",
        }[edit]
        file.write_text(edited, encoding="utf-8")
        await sign_off(web, scope, client, token, REVISED)

    assert note_text(factory_home, item.notes_page_id) == f"{edited}\n\n{REVISED}"
    assert [kind for _, _, kind, _ in versions(factory_home, item.notes_page_id)] == [
        "user", "session", "external", "session",
    ]


async def test_read_signed_draft_answers_the_newest_draft_the_person_signed_off(
    caller, api, factory_home, factory_work_item_project,
):
    def signed(scope):
        return read_signed_draft(db_uri=scope.db_uri, item=get_work_item(
            db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=scope.work_item_id,
        ))

    _, sent_back, _, token, client = running(caller, factory_work_item_project)
    assert signed(sent_back) is None
    # The app's client opens once per test, so one block holds both work items' answers.
    async with api as web:
        # A draft the person sent back is no signed draft.
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Sent back")
        gate, = asks(sent_back)
        assert (await answer(web, gate, "send_back", note="Name the audience.")).status_code == 200
        assert signed(sent_back) is None

        _, scope, _, token, client = running(caller, factory_work_item_project)
        await sign_off(web, scope, client, token, FIRST)
        assert signed(scope) == SignedDraft(draft=FIRST)
        await sign_off(web, scope, client, token, REVISED)
    assert signed(scope) == SignedDraft(draft=REVISED)
    # Another work item's signed draft is not this one's.
    assert signed(sent_back) is None
