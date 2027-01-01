"""Run Plan, Build and Review on one findings page through MCP and the window."""

import json
from uuid import UUID

import httpx
import pytest

from cowork.coding.project_models import RepositoryResource
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_handoff_answers as handoffs
from tests.factory import test_linear_handoff as linear
from tests.factory import test_start_box as start
from tests.factory.draft_pr_world import BRIDGE
from tests.factory.test_worktrees import make_repository

api = start.api
body = start.body
caller = mcp.caller
linear_project = linear.linear_project


@pytest.fixture
def linear_documents(linear_project, monkeypatch):
    """Extend the issue fixture's HTTP transport with the issue's document."""
    issue_request = linear_project.respond
    documents = {}

    def respond(request):
        query = json.loads(request.content)
        op = query["query"].split()[1].split("(")[0]
        args = query["variables"]
        if op == "FactoryDocumentViewer":
            data = {"viewer": {"id": "member", "organization": {"id": "workspace"}}}
        elif op == "FactoryFindingsDocument":
            doc = documents.get(args["filter"]["id"]["eq"])
            data = {"documents": {"nodes": [doc] if doc is not None else []}}
        elif op == "FactoryFindingsCreate":
            fields = args["input"]
            doc_id = fields["id"]
            assert UUID(doc_id).version == 4, "Linear documentCreate requires a UUIDv4"
            assert fields["issueId"] in linear_project.issues
            assert doc_id not in documents
            documents[doc_id] = {
                "id": doc_id, "content": fields["content"], "issue": {"id": fields["issueId"]},
                "url": f"https://linear.app/example/document/{doc_id}", "archivedAt": None, "trashed": False,
            }
            data = {"documentCreate": {"success": True, "document": documents[doc_id]}}
        elif op == "FactoryFindingsUpdate":
            documents[args["id"]]["content"] = args["input"]["content"]
            data = {"documentUpdate": {"success": True, "document": documents[args["id"]]}}
        else:
            return issue_request(request)
        assert request.url == "https://api.linear.app/graphql"
        assert request.headers["Authorization"] == linear_project.auth
        return httpx.Response(200, json={"data": data})

    monkeypatch.setattr(linear_project, "respond", respond)
    return documents


async def sign_off(web, client, token, home, summary):
    receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=summary)
    card = handoffs._only_card(home)
    assert receipt["gate_ask_id"] == card.ask_id
    signed = await handoffs._answer(web, card, "sign_off")
    assert signed.status_code == 200, signed.text


async def save_stage(client, token, item_id, page_id, stage, finding, decision, *, question=None):
    record = await mcp.library_call(client, token, "work_item_get", work_item_id=item_id)
    assert record["findings_page_id"] == page_id
    current = await mcp.library_call(client, token, "library_read", address=page_id)
    markdown = f"{current['markdown']}\n## {stage}\n\n{finding}\n\n### Decisions\n\n- {decision}\n"
    if question:
        markdown += f"\n## Needs your word\n\n- [q1] {question}\n"
    saved = await mcp.library_call(client, token, "library_write", page_id=page_id, kind="findings",
                                   base_version=current["version"], title=current["title"], markdown=markdown,
                                   summary=f"{stage} findings")
    assert saved["page_id"] == page_id and saved["version"] > current["version"]


@pytest.mark.parametrize("linked", [False, True], ids=["local", "ticket-created-after-sign-off"])
async def test_one_record_survives_three_stages_and_retried_handoffs(
    api, body, caller, factory_home, tmp_path, add_work_item_project_resources, request, linked,
):
    documents = request.getfixturevalue("linear_documents") if linked else None
    checkout = make_repository(tmp_path, "worker")
    add_work_item_project_resources(RepositoryResource(
        id="worker", name="worker", source_url="https://github.com/example/worker",
        local_path=str(checkout), default_branch="staging",
    ))
    client = caller[2]
    client.headers["X-Cowork-MCP-Client"] = BRIDGE
    uri = factory_home.db_uri
    async with api as web:
        item_id, plan = await handoffs._start_item(web, body, "small_fix")
        scope, plan_token = linear.agent(db_uri=uri, session_id=plan)
        item = await mcp.library_call(client, plan_token, "work_item_get", work_item_id=item_id)
        page_id = item["findings_page_id"]
        route = f"/api/v1/factory/work-items/{item_id}/findings-sync"
        state = await web.get(route, headers=start.START)
        assert state.status_code == 200 and state.json()["state"] == "local"
        await save_stage(client, plan_token, item_id, page_id, "Plan", "The retry loses the cursor.",
                         "Preserve the cursor because the initial attempt advanced it.")
        await sign_off(web, client, plan_token, factory_home, linear.DRAFT)
        signed = await mcp.library_call(client, plan_token, "library_read", address=page_id)
        assert linear.DRAFT not in signed["markdown"] and "## Signed plan" not in signed["markdown"]
        story = await mcp.library_call(client, plan_token, "work_item_get", work_item_id=item_id)
        assert story["user_story"] == {"version": 2, "markdown": linear.DRAFT}

        if linked:
            ticket = await linear.create_ticket(web, client, scope=scope, token=plan_token)
            assert ticket["id"] == "ENG-1"
            state = await web.get(route, headers=start.START)
            assert state.json()["state"] == "needs_consent" and not documents
            target = state.json()["destination"]
            assert target["ticket"] == ticket["id"] and target["page_id"] == page_id
            allowed = await web.put(route, headers=start.START, json={"enabled": True, "destination": target})
            assert allowed.status_code == 200 and allowed.json()["state"] == "synced", allowed.text

        build_card = handoffs._only_card(factory_home)
        assert build_card.proposal.flow_agent == "build"
        approved = await handoffs._branch_start(web, build_card, pick=start.PICK)
        assert approved.status_code == 200, approved.text
        build = await handoffs._launch_writer(web, build_card)
        _, build_token = linear.agent(db_uri=uri, session_id=build)
        await save_stage(client, build_token, item_id, page_id, "Build", "The failing check now passes.",
                         "Keep the old cursor until the replacement is acknowledged.",
                         question="How long should we keep the retry trace?")
        question = handoffs._only_card(factory_home)
        assert (question.page_id, question.item_key, question.session_id) == (page_id, "q1", build)
        answered = await web.post(f"/api/v1/factory/asks/{question.ask_id}/answer", headers=start.START,
                                  json={"answers": [{"index": 0, "values": [], "text": "Keep seven days."}]})
        assert answered.status_code == 200, answered.text
        assert (build,) in factory_home.rows(sql="SELECT to_session FROM factory_mail WHERE kind = 'notice'")
        await sign_off(web, client, build_token, factory_home, "Cursor retry checks passed.")
        handover = {"summary": "Cursor retry checks passed.", "next": "review"}
        receipt = await mcp.library_call(client, build_token, "step_done", **handover)
        assert receipt == await mcp.library_call(client, build_token, "step_done", **handover)
        review_card = handoffs._only_card(factory_home)
        assert review_card.ask_id == receipt["gate_ask_id"] and review_card.proposal.flow_agent == "review"
        assert (await handoffs._answer(web, review_card, "start", pick=start.PICK)).status_code == 200
        await handoffs._release(web, build)
        review = await handoffs._launch_writer(web, review_card)
        _, review_token = linear.agent(db_uri=uri, session_id=review)
        await save_stage(client, review_token, item_id, page_id, "Review", "The replay recovered every row.",
                         "Retain the replay check because it covers the missing rows.")
        await sign_off(web, client, review_token, factory_home, "Ready to merge.")
        final = {"summary": "Review verified the replay.", "next": None,
                 "findings": {"raised": 1, "confirmed": 1, "refuted": 0}}
        receipt = await mcp.library_call(client, review_token, "step_done", **final)
        assert receipt["gate_ask_id"]
        assert receipt == await mcp.library_call(client, review_token, "step_done", **final)
        listed = await web.get("/api/v1/factory/library/pages", headers=start.START,
                               params={"work_item_id": item_id, "kind": "findings"})
        assert listed.status_code == 200 and [p["page_id"] for p in listed.json()["pages"]] == [page_id], listed.text
        local = await mcp.library_call(client, review_token, "library_read", address=page_id)
        markdown = local["markdown"]
        for expected in ("The retry loses the cursor.", "The failing check now passes.",
                         "The replay recovered every row.", "  **Answer (user):** Keep seven days."):
            assert expected in markdown
        assert [line for line in markdown.splitlines() if line.startswith("## ")] == [
            "## Plan", "## Build", "## Review", "## Needs your word", "## Change log",
        ]
        for stage, decision in (("Plan", "because the initial attempt advanced it."),
                                ("Build", "until the replacement is acknowledged."),
                                ("Review", "because it covers the missing rows.")):
            own = markdown.split(f"\n## {stage}\n", 1)[1].split("\n## ", 1)[0]
            assert decision in own.split("\n### Decisions\n", 1)[1]
        log = markdown.split("## Change log\n", 1)[1].split("\n## ", 1)[0]
        entries = [line for line in log.splitlines() if line.strip()]
        assert len(entries) == 3
        for label in ("Plan", "Build", "Review"):
            assert sum(f"· {label}:" in line for line in entries) == 1
        assert sum("Plan: Signed off as version 2 of the User story." in line for line in entries) == 1
        assert linear.DRAFT not in markdown

        if linked:
            synced = await web.post(route + "/retry", headers=start.START)
            assert synced.status_code == 200 and synced.json()["state"] == "synced", synced.text
            remote, = documents.values()
            assert remote["content"] == markdown
            remote["content"] += "\nA teammate confirmed the replay in Linear.\n"
            synced = await web.post(route + "/retry", headers=start.START)
            assert synced.json()["state"] == "synced", synced.text
            pulled = await mcp.library_call(client, review_token, "library_read", address=page_id)
            assert pulled["markdown"] == remote["content"]
        else:
            state = await web.get(route, headers=start.START)
            assert state.json()["state"] == "local" and state.json()["destination"] is None
