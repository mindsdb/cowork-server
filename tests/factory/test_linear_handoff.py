"""Walk a signed Plan draft through the window decision, Linear HTTP, and the next-agent offer."""

import asyncio
from uuid import UUID

import httpx
import pytest

from cowork.coding.integrations import DeveloperIntegrationService
from cowork.factory import linear_provider
from cowork.factory.models import FactoryProjectLinearTeam
from cowork.factory.write_path import write_transaction
from cowork.models.project import Project
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.draft_pr_world import BRIDGE
from tests.factory.test_handoffs import asks, running
from tests.factory.test_linear_provider import LinearService
from tests.factory.test_start_draft_sign_off import answer, note

caller = mcp.caller
api = start_box.api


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


@pytest.mark.parametrize("decision", ["allow_once", "deny"])
async def test_create_follows_local_signoff_and_precedes_build(caller, api, factory_work_item_project, linear_project, decision):
    item, scope, _, token, client = running(caller, factory_work_item_project, harness="claude_code")
    client.headers["X-Cowork-MCP-Client"] = BRIDGE
    draft = "Repair the sync worker. Preserve the cursor across retry."
    call = {"parent": None, "part_label": None, "title": "Repair the worker", "description": draft}
    async with api as web:
        assert await mcp.library_call(client, token, "linear_issue_create", **call) == "not_allowed"
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=draft)
        signoff, = asks(scope)
        receipt = await answer(web, signoff, "sign_off")
        assert receipt.status_code == 200 and receipt.json()["continue_line"]
        assert (await note(client, token, item))["markdown"].count(draft) == 1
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
            body.update(title="Retry the sync worker", description="The edited outgoing issue.")
        posted = await web.post(f"/api/v1/factory/asks/{external.ask_id}/answer", headers=start_box.START, json=body)
        assert posted.status_code == 200, posted.text
        result = await asyncio.wait_for(tool, timeout=10)
    record = await mcp.library_call(client, token, "work_item_get", work_item_id=item.id)
    assert record["note"]["markdown"].count(draft) == 1
    if decision == "deny":
        assert result == "ask_denied" and linear_project.posts == []
        assert record["sources"] == [] and [row.kind for row in asks(scope)] == ["sign_off", "reaches_people"]
    else:
        write, = linear_project.posts
        assert write[1]["input"]["title"] == "Retry the sync worker"
        assert write[1]["input"]["description"] == "The edited outgoing issue."
        assert record["sources"] == [{"provider": "linear", "ref": result["id"], "url": result["url"]}]
        _, _, successor = asks(scope)
        assert successor.proposal["flow_agent"] == "build" and successor.summary == draft


async def test_general_with_a_team_keeps_its_local_handoff(caller, api, factory_work_item_project, linear_project):
    item, scope, _, token, client = running(caller, factory_work_item_project, kind="general")
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Check the worker.")
    signoff, = asks(scope)
    async with api as web:
        assert (await answer(web, signoff, "sign_off")).status_code == 200
    signed, successor = asks(scope)
    assert "linear_ticket_due" not in signed.handoff and successor.proposal["flow_agent"] == "answer"
    assert linear_project.posts == []
