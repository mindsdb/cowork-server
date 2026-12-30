"""What Plan and Build are told about their Linear writes matches what the sidecar does.

A Plan that runs again after the person signed its draft creates the ticket from the words they signed. Cowork takes
the ticket's description from the User story, and ``work_item_get`` hands the Plan the signed draft while its ticket
waits, so the Plan titles the ticket from it. The skill, the launch frame and the tool's description all say so. A ``go_changed`` that names an issue an earlier approval created in another team
refuses every new call until the person acts, so the skill and the create tool both have the agent report it and
wait. Not now on Build's sub-issues leaves no ticket due, so the create tool scopes that wait to Plan.
"""

from cowork.factory.contract import SESSION_END_PATH
from cowork.factory.launch_frame import agent_frame
from cowork.factory.mcp_tools import TOOLS
from cowork.factory.work_items import get_work_item
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.draft_pr_world import BRIDGE
from tests.factory.test_handoff_answers import _only_card, _start_item, _submit_draft
from tests.factory.test_launch_frame import HARNESSES, stop_line, work_item
from tests.factory.test_launch_go import DESKTOP, OWNER
from tests.factory.test_linear_handoff import DRAFT, agent, create_ticket, linear_project  # noqa: F401
from tests.factory.test_start_draft_sign_off import answer, start_from
from tests.factory.test_starter_skills import prose

caller = mcp.caller
api = start_box.api
body = start_box.body

CREATE = TOOLS["linear_issue_create"].description


async def read(client, token, item_id):
    return await mcp.library_call(client, token, "work_item_get", work_item_id=item_id)


async def test_a_plan_reads_the_draft_the_person_signed_while_its_ticket_waits(
    caller, api, body, factory_home, linear_project,
):
    """The Plan that signed and the Plan that runs again both read the signed draft whole from ``work_item_get``,
    though the User story is Cowork's own page, and neither reads it once the ticket exists."""
    uri, client = factory_home.db_uri, caller[2]
    client.headers["X-Cowork-MCP-Client"] = BRIDGE
    async with api as web:
        item_id, first = await _start_item(web, body, "feature")
        item = get_work_item(db_uri=uri, owner_user_id=OWNER, work_item_id=item_id)
        draft = _submit_draft(db_uri=uri, item=item, sid=first, draft=DRAFT)
        _, first_token = agent(db_uri=uri, session_id=first)
        assert "signed_draft" not in await read(client, first_token, item_id)
        assert (await answer(web, draft, "sign_off")).status_code == 200
        signed = await read(client, first_token, item_id)
        assert "trust" not in signed["user_story"]
        assert signed["signed_draft"] == {"draft": DRAFT}

        ended = await web.post(SESSION_END_PATH.format(session_id=first), headers=DESKTOP)
        assert ended.status_code == 204, ended.text
        assert (await answer(web, _only_card(factory_home), "rerun")).status_code == 200
        second = await start_from(web, _only_card(factory_home))
        scope, token = agent(db_uri=uri, session_id=second)
        again = await read(client, token, item_id)
        assert again["sign_off"]["decision"] == "sign_off"
        assert again["signed_draft"] == {"draft": DRAFT}

        await mcp.library_call(client, token, "step_done", agent_step="create_ticket")
        assert (await create_ticket(web, client, scope=scope, token=token))["id"] == "ENG-1"
        assert "signed_draft" not in await read(client, token, item_id)


async def test_a_plan_that_runs_again_after_a_send_back_reads_no_signed_draft(
    caller, api, body, factory_home, linear_project,
):
    """A draft the person sent back after their Sign off is their newer word, so the next Plan revises it and reads
    no earlier signed draft to create a ticket from."""
    uri, client = factory_home.db_uri, caller[2]
    client.headers["X-Cowork-MCP-Client"] = BRIDGE
    async with api as web:
        item_id, first = await _start_item(web, body, "feature")
        item = get_work_item(db_uri=uri, owner_user_id=OWNER, work_item_id=item_id)
        assert (await answer(web, _submit_draft(db_uri=uri, item=item, sid=first, draft=DRAFT), "sign_off")
                ).status_code == 200
        item = get_work_item(db_uri=uri, owner_user_id=OWNER, work_item_id=item_id)
        revised = _submit_draft(db_uri=uri, item=item, sid=first, draft=f"{DRAFT} Log each retry.")
        assert (await answer(web, revised, "send_back", note="Leave the log out.")).status_code == 200
        second = await start_from(web, _only_card(factory_home))
        _, token = agent(db_uri=uri, session_id=second)
        again = await read(client, token, item_id)
    assert again["sent_back_draft"] == {"draft": f"{DRAFT} Log each retry.", "note": "Leave the log out."}
    assert "signed_draft" not in again


def test_the_skill_the_frame_and_the_tool_send_a_plan_to_signed_draft():
    """Each text that tells Plan where the signed draft is names the field ``work_item_get`` answers it in, and none
    has Plan send that draft as the ticket's description, which Cowork takes from the User story."""
    step = prose("start-work")[prose("start-work").index("4. create the ticket."):]
    assert "a short title you write for its signed_draft" in step
    assert "cowork takes the description from the user story" in step
    assert "full signed draft" not in step

    for harness in HARNESSES:
        stop = stop_line(agent_frame(item=work_item(kind="feature"), flow_agent="start_work", harness=harness),
                         "create_ticket")
        assert "Read the signed draft in signed_draft from `work_item_get`" in stop, harness
        assert "Cowork takes the ticket's description from the User story." in stop, harness
        assert "the full draft as description" not in stop, harness

    assert ("While the ticket the person signed off waits to be created, the Plan agent also gets signed_draft, the draft"
            " they signed off.") in TOOLS["work_item_get"].description
    assert ("Cowork fills in the ticket's description from the User story, which holds the plan the person signed off,"
            " and ignores a description you send.") in CREATE


def test_a_go_changed_that_names_an_earlier_issue_is_reported_not_retried():
    """An issue an earlier approval created in another team refuses every new create with go_changed and a message,
    until the person archives it or selects that team again. The skill and the tool give the same next step."""
    step = prose("start-work")[prose("start-work").index("4. create the ticket."):]
    reported = ("when a message follows the code, a new call meets the same refusal until the person acts: tell them "
                "what it says, end your turn, and call again when they ask. otherwise read the work item again, then "
                "call again.")
    assert f"on go_changed, nothing was written either. {reported}" in step
    assert reported in " ".join(CREATE.lower().split())


def test_only_plans_ticket_holds_the_work_item_back():
    """Not now or no answer on Build's sub-issues leaves the work item's ticket in place and the next agent free."""
    assert "The work item then waits for its ticket" not in CREATE
    assert ("Returns ask_denied when the person chooses Not now: don't ask again unless they ask for it. As Plan, the"
            " work item then waits for its ticket, and the next agent can't start without it.") in CREATE
    assert "say in the chat that the ticket, or as Build the sub-issue, still waits" in CREATE
