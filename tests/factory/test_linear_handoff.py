"""Walk a signed Plan draft through the window decision, Linear HTTP, and the next-agent offer."""

import asyncio
from uuid import UUID

import httpx
import pytest

from cowork import capability_tokens
from cowork.coding.integrations import DeveloperIntegrationService
from cowork.factory import handoff_answers, handoffs, linear_provider
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH, SESSION_END_PATH
from cowork.factory.models import AskRow, FactoryProjectLinearTeam
from cowork.factory.notifier import notifier_for
from cowork.factory.project_connections import ProjectConnectionsPatch, update_connections
from cowork.factory.schemas import StartSignOff
from cowork.factory.session_launches import active_launch_in_transaction, launch_scope
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.project import Project
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.draft_pr_world import BRIDGE
from tests.factory.test_handoff_answers import _only_card, _start_item, _submit_draft
from tests.factory.test_handoffs import asks, end_event, running
from tests.factory.test_launch_go import DESKTOP, OWNER
from tests.factory.test_linear_provider import LinearService
from tests.factory.test_start_draft_sign_off import answer, start_from, user_story
from tests.factory.test_work_item_note_append import versions

caller = mcp.caller
api = start_box.api
body = start_box.body

DRAFT = "Repair the sync worker. Preserve the cursor across retry."
TICKET = {"parent": None, "part_label": None, "title": "Repair the worker"}
#: What the ask of the agent after Plan says, once one plan was signed off over the request.
SIGNED_PLAN = "The signed plan is version 2 of the User story."


@pytest.fixture
def linear_project(factory_home, factory_work_item_project, monkeypatch):
    project_id = UUID(factory_work_item_project)
    with write_transaction(db_uri=factory_home.db_uri) as session:
        project = session.get(Project, project_id)
        project.code_connections = [{"provider": "linear", "name": "tracker"}]
        session.add(FactoryProjectLinearTeam(project_id=project_id, connection_name="tracker", team_key="ENG"))
    service = LinearService("Bearer local-test")

    def adapter(scope):
        integration = DeveloperIntegrationService(scope, transport=httpx.MockTransport(service.respond))
        monkeypatch.setattr(integration.connections, "runtime_fields", lambda engine, name: {"access_token": "local-test"})
        return integration

    monkeypatch.setattr(linear_provider, "DeveloperIntegrationService", adapter)
    return service


async def external_card(scope, call):
    async with asyncio.timeout(10):
        while not call.done():
            matches = [row for row in asks(scope) if row.kind == "reaches_people" and row.state == "open"]
            if matches:
                assert len(matches) == 1
                return matches[0]
            await asyncio.sleep(0.01)
    pytest.fail(f"tool returned before the approval opened: {await call}")


@pytest.mark.parametrize(("decision", "edit"), [("allow_once", False), ("allow_once", True), ("deny", False)])
async def test_create_follows_local_signoff_and_precedes_build(
    caller, api, factory_home, factory_work_item_project, linear_project, decision, edit,
):
    item, scope, sid, token, client = running(caller, factory_work_item_project, harness="claude_code")
    client.headers["X-Cowork-MCP-Client"] = BRIDGE
    draft = ('Request: "Add search to `notes.py`." Open `src/notes.py` and run `python3 notes.py search room`.\n\n'
             '[Source](https://example.org/repository)')
    # The ticket takes the User story's text, whatever description the agent sends.
    call = {"parent": None, "part_label": None, "title": "Add search", "description": "The agent's own summary."}
    async with api as web:
        assert await mcp.library_call(client, token, "linear_issue_create", **call) == "not_allowed"
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=draft)
        signoff, = asks(scope)
        receipt = await answer(web, signoff, "sign_off")
        assert receipt.status_code == 200 and receipt.json()["continue_line"]
        assert await user_story(client, token, item) == {"version": 2, "markdown": draft}
        signed, = asks(scope)
        assert signed.handoff["linear_ticket_due"] and signed.decision == "sign_off"
        assert linear_project.posts == []
        pending = await web.post(f"/api/v1/factory/work-items/{item.id}/next-agent", headers=start_box.START,
                                 json={"flow_agent": "build"})
        assert pending.status_code == 409 and pending.json()["error"] == "linear_ticket_due"
        assert "linear_ticket_due" in await mcp.library_call(client, token, "step_done", next="build", summary=draft)
        tool = asyncio.create_task(mcp.library_call(client, token, "linear_issue_create", **call))
        external = await external_card(scope, tool)
        assert external.linear_write["description"] == draft and linear_project.posts == []
        body = {"decision": decision}
        if decision == "allow_once":
            title = "Search by word" if edit else external.linear_write["title"]
            description = external.linear_write["description"]
            if edit:
                description += "\n\nAlso cover `test_notes.py`."
            body.update(title=title, description=description, story_version=external.linear_write["story_version"])
        posted = await web.post(f"/api/v1/factory/asks/{external.ask_id}/answer", headers=start_box.START, json=body)
        assert posted.status_code == 200, posted.text
        result = await asyncio.wait_for(tool, timeout=10)
    record = await mcp.library_call(client, token, "work_item_get", work_item_id=item.id)
    kept = [(1, None, "user", scope.user_id), (2, 1, "session", sid)]
    if edit:
        # The person's edit of the card is their own next version of the User story, so the two hold one text.
        kept.append((3, 2, "user", scope.user_id))
    assert versions(factory_home, item.notes_page_id) == kept
    assert record["user_story"] == {"version": len(kept), "markdown": body.get("description", draft)}
    if decision == "deny":
        assert result == "ask_denied" and linear_project.posts == []
        assert record["sources"] == [] and [row.kind for row in asks(scope)] == ["sign_off", "reaches_people"]
    else:
        write, = linear_project.posts
        assert write[1]["input"]["title"] == body["title"]
        assert write[1]["input"]["description"] == body["description"]
        assert record["sources"] == [{"provider": "linear", "ref": result["id"], "url": result["url"]}]
        _, _, successor = asks(scope)
        assert successor.proposal["flow_agent"] == "build" and successor.summary == SIGNED_PLAN


async def test_general_with_a_team_keeps_its_local_handoff(caller, api, factory_work_item_project, linear_project):
    item, scope, _, token, client = running(caller, factory_work_item_project, kind="general")
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Check the worker.")
    signoff, = asks(scope)
    async with api as web:
        assert (await answer(web, signoff, "sign_off")).status_code == 200
    signed, successor = asks(scope)
    assert "linear_ticket_due" not in signed.handoff and successor.proposal["flow_agent"] == "answer"
    assert linear_project.posts == []


def offered(scope):
    """The agents that the work item's open next-agent asks offer."""
    return [row.proposal["flow_agent"] for row in asks(scope)
            if row.state == "open" and row.kind == "next_agent" and row.proposal is not None]


def clear_the_team(*, db_uri, project_id):
    update_connections(db_uri=db_uri, project_id=UUID(project_id), patch=ProjectConnectionsPatch(
        expected_linear_connection="tracker", linear_team=None,
    ))


def agent(*, db_uri, session_id):
    """The scope of an agent the app started, and its MCP token."""
    with read_transaction(db_uri=db_uri) as db:
        scope = launch_scope(db_uri=db_uri, launch=active_launch_in_transaction(session=db, session_id=session_id))
    return scope, capability_tokens.mint(purpose="mcp", session_id=session_id, scope=scope)


async def create_ticket(web, client, *, scope, token):
    """The agent's create call, approved as its card shows it."""
    tool = asyncio.create_task(mcp.library_call(client, token, "linear_issue_create", **TICKET))
    card = await external_card(scope, tool)
    posted = await web.post(f"/api/v1/factory/asks/{card.ask_id}/answer", headers=start_box.START, json={
        "decision": "allow_once", "title": TICKET["title"], "description": DRAFT,
        "story_version": card.linear_write["story_version"],
    })
    assert posted.status_code == 200, posted.text
    return await asyncio.wait_for(tool, timeout=10)


@pytest.mark.parametrize(("change", "following"), [
    ("team_cleared", "build"), ("connection_removed", "build"), ("general", "answer"),
])
async def test_the_next_agent_starts_once_the_signed_ticket_can_no_longer_be_created(
    caller, api, factory_work_item_project, linear_project, change, following,
):
    """The person can change the kind Plan picked, and the Project's Linear connection or team, after their Sign off
    left the ticket due. Nothing can create that ticket then, so neither it nor the Sign off's own follow-up holds the
    next agent back."""
    item, scope, _, token, client = running(caller, factory_work_item_project, kind=None, harness="claude_code")
    client.headers["X-Cowork-MCP-Client"] = BRIDGE
    path = f"{FACTORY_WORK_ITEMS_PATH}/{item.id}"
    async with api as web:
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=DRAFT, work_kind="feature")
        draft, = asks(scope)
        assert (await answer(web, draft, "sign_off")).status_code == 200
        signed, = asks(scope)
        assert signed.handoff["linear_ticket_due"] and signed.handoff["continue_line"]
        waiting = await web.post(f"{path}/next-agent", headers=start_box.START, json={"flow_agent": "build"})
        assert (waiting.status_code, waiting.json()) == (409, {"error": "linear_ticket_due"})

        if change == "general":
            changed = await web.patch(path, headers=start_box.START, json={"work_kind": "general"})
            assert changed.status_code == 200, changed.text
        elif change == "team_cleared":
            clear_the_team(db_uri=scope.db_uri, project_id=factory_work_item_project)
        else:
            with write_transaction(db_uri=scope.db_uri) as db:
                db.get(Project, UUID(factory_work_item_project)).code_connections = []
        refused = await mcp.library_call(client, token, "linear_issue_create", **TICKET)
        assert isinstance(refused, str) and linear_project.posts == []
        started = await web.post(f"{path}/next-agent", headers=start_box.START, json={"flow_agent": following})
        assert started.status_code == 201, started.text
    assert offered(scope) == [following]


async def test_a_plan_hands_off_itself_once_its_ticket_can_no_longer_be_created(
    caller, api, factory_work_item_project, linear_project,
):
    _, scope, _, token, client = running(caller, factory_work_item_project, harness="claude_code")
    async with api as web:
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=DRAFT)
        draft, = asks(scope)
        assert (await answer(web, draft, "sign_off")).status_code == 200
    clear_the_team(db_uri=scope.db_uri, project_id=factory_work_item_project)
    handed = await mcp.library_call(client, token, "step_done", next="build", summary=DRAFT)
    assert "gate_ask_id" in handed, handed
    assert offered(scope) == ["build"]


async def test_a_sign_off_with_unreadable_project_connections_offers_build_and_owes_no_ticket(
    caller, api, factory_work_item_project, linear_project, monkeypatch,
):
    def unreadable(**_):
        raise ValueError("The Project's connections can't be read")

    _, scope, _, token, client = running(caller, factory_work_item_project)
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=DRAFT)
    draft, = asks(scope)
    assert draft.handoff["then"]["goes_on"] == "linear_ticket"
    monkeypatch.setattr(handoffs, "connector_read_scope_in_session", unreadable)
    async with api as web:
        # The sign-off named the ticket, which the work item can't take now, so the click opens it again on Build.
        refused = await answer(web, draft, "sign_off")
        assert (refused.status_code, refused.json()) == (409, {"reason": "ask_reopened"})
        reopened, = asks(scope)
        assert reopened.handoff["then"]["next_agent"] == "build" and offered(scope) == []
        signed = await answer(web, reopened, "sign_off")
        assert signed.status_code == 200, signed.text
    assert "linear_ticket_due" not in asks(scope)[0].handoff
    assert offered(scope) == ["build"]


@pytest.mark.parametrize("starts_again", [False, True])
async def test_signing_the_draft_of_an_ended_plan_opens_the_card_that_runs_it_again(
    caller, api, factory_work_item_project, linear_project, monkeypatch, starts_again,
):
    """An end the person didn't choose keeps the draft waiting and opens no ended card beside it. Their Sign off then
    leaves a ticket due with no agent to create it, so the same write opens that card. A launch that no agent ran in
    opens none, since the tab's Start again starts the Plan."""
    monkeypatch.setattr(handoff_answers, "started_no_agent", lambda **_: starts_again)
    _, scope, session_id, token, client = running(caller, factory_work_item_project, harness="claude_code")
    async with api as web:
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=DRAFT)
        end_event(scope, session_id, "process_exit")
        draft, = asks(scope)
        assert (draft.kind, draft.state) == ("sign_off", "open")
        receipt = await answer(web, draft, "sign_off")
        assert receipt.status_code == 200, receipt.text
    signed, *cards = asks(scope)
    assert signed.handoff["linear_ticket_due"]
    if starts_again:
        assert cards == []
        return
    ended, = cards
    assert (ended.state, ended.session_id, ended.handoff["kind"], ended.handoff["report_written"]) == (
        "open", session_id, "ended", True,
    )
    # Build still waits for the ticket, so the card offers only the Plan's run again.
    assert ended.proposal is None and offered(scope) == []


async def test_a_ticket_created_as_its_plan_ends_offers_build_in_place_of_the_ended_card(
    caller, api, factory_work_item_project, linear_project,
):
    """The Plan's end opens its ended card while Linear creates the ticket. The write that saves the ticket withdraws
    that card and opens Build's ask."""
    _, scope, session_id, token, client = running(caller, factory_work_item_project, harness="claude_code")
    client.headers["X-Cowork-MCP-Client"] = BRIDGE
    respond = linear_project.respond

    def end_the_plan_during_the_create(request):
        if b"FactoryLinearCreate" in request.content:
            end_event(scope, session_id, "process_exit")
        return respond(request)

    linear_project.respond = end_the_plan_during_the_create
    async with api as web:
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=DRAFT)
        draft, = asks(scope)
        assert (await answer(web, draft, "sign_off")).status_code == 200
        created = await create_ticket(web, client, scope=scope, token=token)
    assert created["id"] == "ENG-1" and len(linear_project.posts) == 1
    ended, successor = (row for row in asks(scope) if row.kind == "next_agent")
    assert (ended.handoff["kind"], ended.state) == ("ended", "withdrawn")
    assert (successor.handoff["kind"], successor.state, successor.summary) == ("next", "open", SIGNED_PLAN)
    assert offered(scope) == ["build"]


async def test_a_plan_that_runs_again_creates_the_ticket_from_the_draft_signed_before_it(
    caller, api, body, factory_home, linear_project,
):
    """The person signed the draft, so the Plan's run again creates the ticket from it with no second Sign off, and
    Build's ask opens on the new Plan's session."""
    uri, client = factory_home.db_uri, caller[2]
    client.headers["X-Cowork-MCP-Client"] = BRIDGE
    async with api as web:
        item_id, first = await _start_item(web, body, "feature")
        item = get_work_item(db_uri=uri, owner_user_id=OWNER, work_item_id=item_id)
        draft = _submit_draft(db_uri=uri, item=item, sid=first, draft=DRAFT)
        assert (await answer(web, draft, "sign_off")).status_code == 200
        ended = await web.post(SESSION_END_PATH.format(session_id=first), headers=DESKTOP)
        assert ended.status_code == 204, ended.text
        assert (await answer(web, _only_card(factory_home), "rerun")).status_code == 200
        second = await start_from(web, _only_card(factory_home))
        scope, token = agent(db_uri=uri, session_id=second)

        read = await mcp.library_call(client, token, "work_item_get", work_item_id=item_id)
        assert (read["sign_off"]["gate_ask_id"], read["sign_off"]["decision"]) == (draft.ask_id, "sign_off")
        assert read["agent_step"] is None
        early = await mcp.library_call(client, token, "step_done", next="build", summary=DRAFT)
        assert "linear_ticket_due" in early
        step = await mcp.library_call(client, token, "step_done", agent_step="create_ticket")
        assert step == {"agent_step": "create_ticket"}
        created = await create_ticket(web, client, scope=scope, token=token)
        assert created["id"] == "ENG-1" and len(linear_project.posts) == 1

        build = _only_card(factory_home)
        assert (build.session_id, build.proposal.flow_agent, build.summary) == (second, "build", SIGNED_PLAN)
        # The draft counts as approved for Build's Start too, which then asks only for Build's branch.
        started = await answer(web, build, "start", pick=start_box.PICK)
        assert (started.status_code, started.json()) == (409, {"reason": "branch_required"})
        # A late report of the same hand-off names the ask the ticket opened.
        late = await mcp.library_call(client, token, "step_done", next="build", summary=DRAFT)
        assert late == {"gate_ask_id": build.ask_id}
    assert [row.kind for row in asks(scope)].count("sign_off") == 1


@pytest.mark.parametrize("earlier", ["sent_back", "handed_off"])
async def test_a_plan_that_runs_again_needs_a_sign_off_when_no_signed_draft_is_left_to_go_on_with(
    caller, api, body, factory_home, factory_work_item_project, linear_project, earlier,
):
    """A draft the person sent back after their Sign off is the newer word, and a signed draft that already offered
    Build has done its part. Neither lets the next Plan create a ticket, or hand off, without a Sign off."""
    uri, client = factory_home.db_uri, caller[2]
    client.headers["X-Cowork-MCP-Client"] = BRIDGE
    async with api as web:
        item_id, first = await _start_item(web, body, "feature")
        path = f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/next-agent"
        item = get_work_item(db_uri=uri, owner_user_id=OWNER, work_item_id=item_id)
        draft = _submit_draft(db_uri=uri, item=item, sid=first, draft=DRAFT)
        assert (await answer(web, draft, "sign_off")).status_code == 200
        if earlier == "sent_back":
            item = get_work_item(db_uri=uri, owner_user_id=OWNER, work_item_id=item_id)
            revised = _submit_draft(db_uri=uri, item=item, sid=first, draft=f"{DRAFT} Log each retry.")
            assert (await answer(web, revised, "send_back", note="Leave the log out.")).status_code == 200
        else:
            clear_the_team(db_uri=uri, project_id=factory_work_item_project)
            opened = await web.post(path, headers=start_box.START, json={"flow_agent": "build"})
            assert opened.status_code == 201, opened.text
            assert (await answer(web, _only_card(factory_home), "not_now")).status_code == 200
            ended = await web.post(SESSION_END_PATH.format(session_id=first), headers=DESKTOP)
            assert ended.status_code == 204, ended.text
            again = await web.post(path, headers=start_box.START, json={"flow_agent": "start_work"})
            assert again.status_code == 201, again.text
            # The Project takes tickets again by the time the next Plan runs.
            update_connections(db_uri=uri, project_id=UUID(factory_work_item_project), patch=ProjectConnectionsPatch(
                expected_linear_connection="tracker", linear_team="ENG",
            ))
        second = await start_from(web, _only_card(factory_home))
        scope, token = agent(db_uri=uri, session_id=second)
        assert "sign_off" not in await mcp.library_call(client, token, "work_item_get", work_item_id=item_id)
        await mcp.library_call(client, token, "step_done", agent_step="create_ticket")
        refused = await mcp.library_call(client, token, "linear_issue_create", **TICKET)
        assert isinstance(refused, str) and refused.startswith("not_allowed")
        early = await mcp.library_call(client, token, "step_done", next="build", summary=DRAFT)
        assert "sign_off_required" in early
    assert linear_project.posts == [] and offered(scope) == []


async def test_a_change_of_the_projects_linear_team_has_the_open_windows_read_the_state_again(
    caller, factory_home, factory_work_item_project, linear_project,
):
    """The state says whether a work item can still take a Linear ticket, and no event carries a team's change."""
    async with notifier_for(db_uri=factory_home.db_uri).subscribe() as wake:
        # A new stream reads the state once on its own.
        assert wake.take_state_change()
        await asyncio.to_thread(clear_the_team, db_uri=factory_home.db_uri, project_id=factory_work_item_project)
        assert await wake.wait(timeout=5)
        assert wake.take_state_change()


def start_sign_off(*, db_uri, item_id):
    """The snapshot's sign-off of the work item's current Plan (``SnapshotWorkItem.start_sign_off``)."""
    item, = (row for row in read_factory_state(db_uri=db_uri, owner_user_id=OWNER).work_items if row.id == item_id)
    return item.start_sign_off


async def test_the_snapshot_counts_the_signed_draft_that_a_plan_running_again_goes_on_with(
    api, body, factory_home, factory_work_item_project, linear_project,
):
    """A Plan that runs again goes on with the draft the person signed before it and opens no sign-off of its own, so
    the window reads from the snapshot, not from that Plan's own asks, that it is signed off and that Build waits for
    the ticket."""
    uri = factory_home.db_uri
    async with api as web:
        item_id, first = await _start_item(web, body, "feature")
        assert start_sign_off(db_uri=uri, item_id=item_id) is None
        item = get_work_item(db_uri=uri, owner_user_id=OWNER, work_item_id=item_id)
        draft = _submit_draft(db_uri=uri, item=item, sid=first, draft=DRAFT)
        assert start_sign_off(db_uri=uri, item_id=item_id) is None
        assert (await answer(web, draft, "sign_off")).status_code == 200
        assert start_sign_off(db_uri=uri, item_id=item_id) == StartSignOff(session_id=first, linear_ticket_due=True)
        ended = await web.post(SESSION_END_PATH.format(session_id=first), headers=DESKTOP)
        assert ended.status_code == 204, ended.text
        assert (await answer(web, _only_card(factory_home), "rerun")).status_code == 200
        second = await start_from(web, _only_card(factory_home))
        assert start_sign_off(db_uri=uri, item_id=item_id) == StartSignOff(session_id=second, linear_ticket_due=True)
    clear_the_team(db_uri=uri, project_id=factory_work_item_project)
    assert start_sign_off(db_uri=uri, item_id=item_id) == StartSignOff(session_id=second, linear_ticket_due=False)


async def test_the_pages_start_settles_an_ended_plans_card_once_its_ticket_can_no_longer_be_created(
    api, body, factory_home, factory_work_item_project, linear_project,
):
    """Plan ended while its signed ticket was due, so its ended card offers Run again alone. Once the Project's team is
    removed, the page's Start Build settles that card through its own Start and opens Build's ask on the signed draft,
    with no second Sign off."""
    uri = factory_home.db_uri
    async with api as web:
        item_id, first = await _start_item(web, body, "feature")
        path = f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/next-agent"
        item = get_work_item(db_uri=uri, owner_user_id=OWNER, work_item_id=item_id)
        draft = _submit_draft(db_uri=uri, item=item, sid=first, draft=DRAFT)
        assert (await answer(web, draft, "sign_off")).status_code == 200
        ended = await web.post(SESSION_END_PATH.format(session_id=first), headers=DESKTOP)
        assert ended.status_code == 204, ended.text
        card = _only_card(factory_home)
        assert (card.handoff.kind, card.proposal) == ("ended", None)
        waiting = await web.post(path, headers=start_box.START, json={"flow_agent": "build"})
        assert (waiting.status_code, waiting.json()) == (409, {"error": "linear_ticket_due"})

        clear_the_team(db_uri=uri, project_id=factory_work_item_project)
        assert start_sign_off(db_uri=uri, item_id=item_id) == StartSignOff(session_id=first, linear_ticket_due=False)
        started = await web.post(path, headers=start_box.START, json={"flow_agent": "build"})
        assert started.status_code == 201, started.text
    build = _only_card(factory_home)
    assert (build.ask_id, build.session_id, build.handoff.kind, build.proposal.flow_agent, build.summary) == (
        started.json()["ask_id"], first, "next", "build", SIGNED_PLAN,
    )
    with read_transaction(db_uri=uri) as db:
        settled = db.get(AskRow, card.ask_id)
        assert (settled.state, settled.decision) == ("answered", "start")
    assert linear_project.posts == []
