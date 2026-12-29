"""The User story holds one plan: a Plan draft the person signs off after an earlier one is the page's next version, and
the earlier plan, the request and every edit stay in the page's versions."""

import pytest

from cowork.factory.handoffs import SignedDraft, read_signed_draft
from cowork.factory.library import _draft_span
from cowork.factory.work_items import get_work_item
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.test_handoffs import asks, running
from tests.factory.test_start_draft_sign_off import answer, version_text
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


async def test_a_revised_plan_is_the_next_version_and_the_earlier_text_stays_in_history(
    caller, api, factory_home, factory_work_item_project,
):
    item, scope, sid, token, client = running(caller, factory_work_item_project)
    request = note_text(factory_home, item.notes_page_id)
    builder = member(scope, "builder", flow_agent="build")
    async with api as web:
        await sign_off(web, scope, client, token, FIRST)
        assert note_text(factory_home, item.notes_page_id) == FIRST
        assert await mcp.library_call(client, builder, TOOL, work_item_id=item.id, markdown="Built it.") == {"version": 3}
        await sign_off(web, scope, client, token, REVISED)

    assert note_text(factory_home, item.notes_page_id) == REVISED
    assert versions(factory_home, item.notes_page_id) == [
        (1, None, "user", scope.user_id), (2, 1, "session", sid), (3, 2, "session", "builder"), (4, 3, "session", sid),
    ]
    assert [version_text(scope, item, version) for version in (1, 2, 3)] == [request, FIRST, f"{FIRST}\n\nBuilt it."]
    assert [data["version"] for _, _, _, data in note_reports(factory_home, item.notes_page_id)] == [2, 3, 4]


async def test_the_change_log_has_one_line_for_each_sign_off_and_holds_no_plan(
    caller, api, factory_home, factory_work_item_project,
):
    item, scope, _, token, client = running(caller, factory_work_item_project)
    async with api as web:
        for draft in (FIRST, REVISED):
            await sign_off(web, scope, client, token, draft)
    findings = note_text(factory_home, item.findings_page_id)
    assert [findings.count(f"Plan: Signed off as version {version} of the User story.") for version in (2, 3)] == [1, 1]
    assert findings.count("· Plan:") == 2
    assert FIRST not in findings and REVISED not in findings


@pytest.mark.parametrize(("page", "held"), [
    (f"The request.\n\n{FIRST}\n\nBuilt it.", True),
    (FIRST, True),
    (f"The request.\r\n\r\n{FIRST}\r\n\r\nBuilt it.", True),
    (f"The request.\n\nPlease keep {FIRST}", False),
    (f"The request.\n\n{FIRST} Leave the queue alone.", False),
    ("The request.\n\nTicket, first draft, as the person reworded it.", False),
    (f"The request.\n\n{FIRST}\n\n{FIRST}", False),
], ids=["between others", "alone", "CRLF", "prefix", "suffix", "reworded", "repeated"])
def test_an_appended_draft_is_found_only_as_cowork_added_it(page, held):
    span = _draft_span(head=page, draft=FIRST)
    assert (span is not None) is held
    if span is not None:
        assert page[slice(*span)] == FIRST


async def test_read_signed_draft_answers_the_newest_draft_the_person_signed_off(
    caller, api, factory_home, factory_work_item_project,
):
    def signed(scope):
        return read_signed_draft(db_uri=scope.db_uri, item=get_work_item(
            db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=scope.work_item_id,
        ), with_later_edits=False)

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
