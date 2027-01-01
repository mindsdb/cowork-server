"""Desktop HTTP outcomes using a test-owned store, window, and adapter."""

import asyncio
import base64

import httpx
import pytest
from pydantic import TypeAdapter
from sqlalchemy.exc import OperationalError

from cowork import app_secret, capability_tokens
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.ask_answers import LinearTicketAnswer, PlanAnswer
from cowork.factory.ask_broker import AskHold, get_ask_broker
from cowork.factory.ask_records import Ask, AskQuestion, DraftPr, Grant
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER, PLAN_NOTE_MAX_CHARS
from cowork.factory.draft_prs import DRAFT_PR_HOOK_TOOL, ask_summary
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import events_after
from cowork.factory.handoff_answers import HANDOFF_DECISIONS
from cowork.factory.lineage import run_factory_migrations
from cowork.server import create_app
from tests.factory._findings_pages import store_findings_page

HANDOFF = app_secret.LaunchHandoff(app_secret="a" * 64, auth_token="b" * 64, window_proof="c" * 64)
BEARER = {"Authorization": "Bearer " + HANDOFF.auth_token}
WINDOW = {**BEARER, app_secret.WINDOW_PROOF_HEADER: HANDOFF.window_proof}
PATH = "/api/v1/factory/asks/permission/answer"
ALLOW = {"decision": "allow_once"}


class CountingHold(AskHold):
    def __init__(self):
        self.answers = []

    def deliver(self, *, answer):
        self.answers.append(answer)

    def release(self):
        pass


@pytest.fixture
def sidecar(factory_home, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setattr(app_secret, "_handoff", HANDOFF)
    monkeypatch.setattr(capability_tokens, "_records", {})
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    return create_app()


def open_permission(*, db_uri):
    hold = CountingHold()
    broker = get_ask_broker(db_uri=db_uri)
    broker.open(ask=Ask(ask_id="permission", summary="Run the tests?", kind="permission",
                        grant=Grant(type="command", command="make test"),
                        session_id="agent", harness="claude_code", answerable_in=["inbox", "tab"]),
                hold=hold, user_id="owner", project_id="project", source="hook", tool_name="Bash")
    return hold


@pytest.mark.parametrize("purpose", ["hooks", "mcp"])
async def test_refusal_keeps_target_open_and_attributes_only_authenticated_caller(sidecar, factory_home, purpose):
    uri = factory_home.db_uri
    hold = open_permission(db_uri=uri)
    scope = capability_tokens.SessionScope(db_uri=uri, user_id="owner", project_id="other-project",
                                          work_item_id="other-work", harness="claude_code",
                                          flow_agent="review", launch_mode="own_login")
    token = capability_tokens.mint(purpose=purpose, session_id="other-agent", scope=scope)
    agent = {"Authorization": "Bearer " + token}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=sidecar), base_url="http://127.0.0.1:8769") as client:
        assert (await client.post(PATH, json=ALLOW)).status_code == 401
        for path in (PATH.replace("permission", "unknown"), PATH):
            for headers in (agent, BEARER):
                response = await client.post(path, headers=headers, content=b"bad json")
                assert response.status_code == 403
                assert response.headers["X-Cowork-Reason"] == "window_proof_required"
        state = await client.get("/api/v1/factory/state", headers=BEARER)
        ask, = state.json()["open_asks"]
        assert ask["ask_id"] == "permission" and ask["refused_at"]
        assert ask["sent_at"] is None and hold.answers == []
        denied = [r for r in events_after(db_uri=uri, after=0) if r.kind == "security.denied"]
        assert [(r.session_id, r.project_id) for r in denied] == [
            ("other-agent", "other-project"), ("other-agent", "other-project"), (None, "project"),
        ]
        responses = await asyncio.gather(*(client.post(PATH, headers=WINDOW, json=ALLOW) for _ in range(2)))
        assert sorted(r.status_code for r in responses) == [200, 409]
        assert all(r.json()["sent_at"] for r in responses)
        assert len(hold.answers) == 1
        get_ask_broker(db_uri=uri).confirm(ask_id="permission")
        late = await client.post(PATH, json=ALLOW, headers=WINDOW)
        assert late.status_code == 409 and late.json() == {"state": "answered"}
        assert len(hold.answers) == 1


async def test_wrong_kind_lost_hold_and_unheld_question(sidecar, factory_home):
    broker = get_ask_broker(db_uri=factory_home.db_uri)
    open_permission(db_uri=factory_home.db_uri)
    store_findings_page(db_uri=factory_home.db_uri, page_id="report", owner="owner", project="project",
                        question="Which suite?")
    broker.open(ask=Ask(ask_id="page", summary="Choose a suite", kind="question",
                        questions=[AskQuestion(text="Which suite?")], answerable_in=["inbox"],
                        page_id="report", item_key="q1", line=3),
                user_id="owner", project_id="project", source="sidecar")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=sidecar), base_url="http://127.0.0.1:8769") as client:
        page = PATH.replace("permission", "page")
        assert (await client.post(page, headers=WINDOW, json=ALLOW)).status_code == 422
        assert (await client.post(page, headers=WINDOW, content=b"bad json")).status_code == 422
        response = await client.post(page, headers=WINDOW, json={"answers": [{"index": 0, "text": "unit"}]})
        assert response.status_code == 200 and response.json() == {"ask_id": "page", "state": "answered"}
        broker.release(ask_id="permission")
        lost = await client.post(PATH, headers=WINDOW, json=ALLOW)
        assert lost.status_code == 409 and lost.json() == {"reason": "hold_lost"}


def open_plan(*, db_uri: str, ask_id: str, answerable_in: list[str]) -> CountingHold:
    """A Claude Code agent's own plan, its ExitPlanMode, as the agent's hook opens it."""
    hold = CountingHold()
    get_ask_broker(db_uri=db_uri).open(
        ask=Ask(ask_id=ask_id, kind="plan_review", summary="ExitPlanMode", plan="# Plan\n\n1. Split the parser.",
                session_id=f"agent-{ask_id}", harness="claude_code", answerable_in=answerable_in),
        hold=hold, user_id="owner", project_id="project", source="hook", tool_name="ExitPlanMode",
    )
    return hold


async def test_only_keep_planning_on_a_claude_code_plan_goes_to_the_broker(sidecar, factory_home, monkeypatch):
    """``send_back`` names both a Claude Code agent's Keep planning and a hand-off's answer. The route sends a hook
    plan's ``send_back`` to the broker, which hands it to the held hook, or refuses a tab-only plan with 409. Every
    other hand-off decision reaches the hand-off gate, which refuses a hook plan with 422. So does ``send_back`` on
    a hook's permission or question, which has no Keep planning, even when only its tab answers it."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    signed_in = {**WINDOW, FACTORY_SIGNED_IN_HEADER: "1"}
    held = open_plan(db_uri=factory_home.db_uri, ask_id="plan", answerable_in=["inbox", "tab"])
    open_plan(db_uri=factory_home.db_uri, ask_id="tab-plan", answerable_in=["tab"])
    broker = get_ask_broker(db_uri=factory_home.db_uri)
    dialog_holds = [CountingHold(), CountingHold()]
    broker.open(ask=Ask(ask_id="tab-permission", summary="Run the tests?", kind="permission",
                        grant=Grant(type="command", command="make test"), session_id="agent-permission",
                        harness="claude_code", answerable_in=["tab"]),
                hold=dialog_holds[0], user_id="owner", project_id="project", source="hook", tool_name="Bash")
    broker.open(ask=Ask(ask_id="tab-question", summary="Which parser?", kind="question",
                        questions=[AskQuestion(text="Which parser?")], session_id="agent-question",
                        harness="claude_code", answerable_in=["tab"]),
                hold=dialog_holds[1], user_id="owner", project_id="project", source="hook",
                tool_name="AskUserQuestion")
    keep_planning = {"decision": "send_back", "note": "Split the parser change out."}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=sidecar), base_url="http://127.0.0.1:8769") as client:
        for ask_id in ("plan", "tab-plan"):
            for decision in HANDOFF_DECISIONS:
                if decision != "send_back":
                    refused = await client.post(PATH.replace("permission", ask_id), headers=signed_in,
                                                json={"decision": decision, "opened_seq": 1})
                    assert refused.status_code == 422, (ask_id, decision)
        for ask_id in ("tab-permission", "tab-question"):
            refused = await client.post(PATH.replace("permission", ask_id), headers=signed_in,
                                        json={**keep_planning, "opened_seq": 1})
            assert refused.status_code == 422 and refused.json() == {"detail": "Invalid answer for this ask"}, ask_id
        assert [hold.answers for hold in dialog_holds] == [[], []]
        tab_only = await client.post(PATH.replace("permission", "tab-plan"), headers=signed_in, json=keep_planning)
        assert tab_only.status_code == 409 and tab_only.json() == {"reason": "hold_lost"}
        assert held.answers == []
        sent = await client.post(PATH.replace("permission", "plan"), headers=signed_in, json=keep_planning)
        assert sent.status_code == 200 and sent.json()["sent_at"]
    assert held.answers == [PlanAnswer.model_validate(keep_planning)]


async def test_storage_failure_preserves_the_window_refusal(sidecar, factory_home, monkeypatch, caplog):
    from cowork.factory import credentials

    hold = open_permission(db_uri=factory_home.db_uri)

    def unavailable(**kwargs):
        raise OperationalError(None, None, RuntimeError("unavailable"))

    monkeypatch.setattr(credentials, "record_window_refusal", unavailable)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=sidecar), base_url="http://127.0.0.1:8769") as client:
        response = await client.post(PATH, headers=BEARER, json=ALLOW)
        assert response.status_code == 403 and response.headers["X-Cowork-Reason"] == "window_proof_required"
        assert hold.answers == []
        assert any(getattr(record, "operation", None) == "record_window_refusal" for record in caplog.records)


async def test_encoded_ids_share_the_window_route_and_audit_the_correct_ask(sidecar, factory_home):
    broker = get_ask_broker(db_uri=factory_home.db_uri)
    target = "report/✓?section#2"
    segment = "~" + base64.urlsafe_b64encode(target.encode()).decode().rstrip("=")
    store_findings_page(db_uri=factory_home.db_uri, page_id="page", owner="owner", project="project", keys=("q1", "q2"),
                        question="Which suite?")
    for ask_id, key in ((target, "q1"), (segment, "q2")):
        broker.open(ask=Ask(ask_id=ask_id, kind="question", summary="Which suite?", answerable_in=["inbox"],
                            questions=[AskQuestion(text="Which suite?")], page_id="page", item_key=key),
                    user_id="owner", project_id="project", source="sidecar")
    path = PATH.replace("permission", segment)
    encoded = path + "?id_encoding=base64url"
    answer = {"answers": [{"index": 0, "text": "unit"}]}
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=sidecar), base_url="http://127.0.0.1:8769") as client:
        assert (await client.post(encoded, headers=BEARER, json=answer)).status_code == 403
        state = (await client.get("/api/v1/factory/state", headers=BEARER)).json()
        rows = {row["ask_id"]: row for row in state["open_asks"]}
        assert rows[target]["refused_at"] and rows[segment]["refused_at"] is None
        assert (await client.post(encoded, headers=WINDOW, json=answer)).json()["ask_id"] == target
        assert (await client.post(path, headers=WINDOW, json=answer)).json()["ask_id"] == segment
        invalid = PATH.replace("permission", "~a") + "?id_encoding=base64url"
        assert (await client.post(invalid, headers=BEARER, content=b"invalid")).status_code == 403
        assert (await client.post(invalid, headers=WINDOW, json=answer)).status_code == 422
    denied, = [e for e in events_after(db_uri=factory_home.db_uri, after=0) if e.kind == "security.denied"]
    assert denied.data["route"] == "/api/v1/factory/asks/{ask_id}/answer"
    closed = [e for e in events_after(db_uri=factory_home.db_uri, after=0) if e.kind == "ask.answered"]
    assert [e.data["opened_seq"] for e in closed] == [rows[target]["opened_seq"], rows[segment]["opened_seq"]]


def test_openapi_publishes_the_answer_shapes(sidecar):
    route = sidecar.openapi()["paths"]["/api/v1/factory/asks/{ask_id}/answer"]["post"]
    body = route["requestBody"]
    content = body["content"]["application/json"]
    (permission, question, draft_pr, linear_ticket, claude_plan, handoff, plan, skill_stop, first, not_now, proposal,
     rules, retry, memory, changes, kept, kept_again, kept_answer, no_ticket) = content["schema"]["anyOf"]
    # A kept card takes Dismiss here, and a Codex engine agent's also takes Ask again and Answer. A hosted tab's go
    # through a send record.
    assert kept["required"] == ["decision"] and kept["properties"]["decision"]["const"] == "dismiss"
    assert kept_again["properties"]["decision"]["const"] == "ask_again"
    assert kept_answer["properties"]["decision"]["const"] == "answer" and "answers" in kept_answer["required"]
    # A draft PR ask takes Allow once or Deny, with no note, though the body names the other decision its kind has.
    assert draft_pr["required"] == ["decision"] and set(draft_pr["properties"]) == {"decision", "note"}
    assert draft_pr["properties"]["decision"]["enum"] == ["allow_once", "deny", "send_back"]
    assert content["examples"]["draft_pr"]["value"] == {"decision": "allow_once"}
    # A Linear ticket's go carries the text the person approved, edits included.
    assert linear_ticket["required"] == ["decision", "title", "description"]
    assert no_ticket["properties"]["decision"]["const"] == "no_ticket"
    assert no_ticket["required"] == ["decision"] and no_ticket["additionalProperties"] is False
    assert content["examples"]["no_ticket"]["value"] == {"decision": "no_ticket"}
    ticket = content["examples"]["linear_ticket"]["value"]
    assert LinearTicketAnswer.model_validate(ticket).model_dump(exclude_unset=True) == ticket
    assert claude_plan["required"] == ["decision"]
    assert claude_plan["properties"]["decision"]["enum"] == ["plan_accepted", "send_back"]
    assert claude_plan["properties"]["note"]["anyOf"][0]["maxLength"] == 4_000
    assert memory["required"] == ["decision", "external_version_id"]
    assert memory["properties"]["decision"]["enum"] == ["keep", "revert"]
    assert first["required"] == ["decision", "opened_seq", "pick", "memory_level"]
    assert "start_line" not in first["properties"] and "start_line" in proposal["properties"]
    # A Factory plan takes its approval, or, on a Codex tab writer's plan, Keep planning with the person's note.
    assert plan["properties"]["decision"]["enum"] == ["approve_review_edits", "send_back"] and "note" in plan["properties"]
    assert skill_stop["required"] == ["decision", "opened_seq"]
    assert set(skill_stop["properties"]) == {"decision", "opened_seq"}
    assert skill_stop["properties"]["decision"]["const"] == "continue_step"
    assert skill_stop["properties"]["opened_seq"]["type"] == "integer"
    assert skill_stop["properties"]["opened_seq"]["exclusiveMinimum"] == 0
    assert skill_stop["additionalProperties"] is False
    from cowork.factory.start_box import FactoryProposalAnswer
    first_start = TypeAdapter(FactoryProposalAnswer).validate_python(content["examples"]["first_start"]["value"])
    assert first_start.memory_level == "normal"
    assert body["required"] and permission["required"] == ["decision"]
    assert permission["properties"]["decision"]["enum"] == [
        "allow_once", "deny", "allow_rule", "allow_session", "allow_reads", "allow_folder", "allow_edits",
        "allow_edits_folder", "allow_auto",
    ]
    assert permission["properties"]["note"]["anyOf"][0]["maxLength"] == PLAN_NOTE_MAX_CHARS
    assert proposal["required"] == ["decision", "opened_seq", "pick"]
    assert handoff["required"] == ["decision", "opened_seq"]
    assert handoff["properties"]["decision"]["enum"] == [
        "start", "not_now", "sign_off", "send_back", "rerun", "stop_here",
    ]
    for start in (first, proposal):
        assert start["properties"]["pick"]["required"] == ["model", "effort", "ultracode"]
    assert not_now["required"] == ["decision", "opened_seq"]
    assert not_now["properties"]["decision"]["const"] == "not_now"
    assert rules["properties"]["items"]["items"]["required"] == ["index", "decision"]
    assert changes["required"] == ["items"] and changes["additionalProperties"] is False
    assert changes["properties"]["items"]["items"]["required"] == ["index", "apply"]
    assert retry["required"] == ["retry"] and retry["properties"]["retry"]["const"] is True
    assert question["required"] == ["answers"]
    item = question["properties"]["answers"]["items"]
    assert item["required"] == ["index"] and set(item["properties"]) == {"index", "values", "text"}


async def test_a_draft_pr_ask_refuses_send_back_and_a_note_at_the_route_and_stays_open(sidecar, factory_home, monkeypatch):
    # The answer body names every decision its kind has, and the route refuses the ones a draft PR ask can't take.
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    hold = CountingHold()
    draft = DraftPr(repo="acme/alpha", head="build/retry-sync", base="main", title="Retry the sync job",
                    body="Retries the sync job.", agent="build")
    get_ask_broker(db_uri=factory_home.db_uri).open(
        ask=Ask(ask_id="draft-pr", kind="reaches_people", summary=ask_summary(draft=draft), session_id="agent",
                harness="claude_code", grant=Grant(type="mcp_tool", tool_name=DRAFT_PR_HOOK_TOOL), draft_pr=draft,
                answerable_in=["inbox", "tab"]),
        hold=hold, user_id="owner", project_id="project", source="mcp", tool_name=DRAFT_PR_HOOK_TOOL,
    )
    signed_in = {**WINDOW, FACTORY_SIGNED_IN_HEADER: "1"}
    path = PATH.replace("permission", "draft-pr")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=sidecar), base_url="http://127.0.0.1:8769") as client:
        # Send back goes to the gate's path, and a note to the broker's; both answer 422.
        for body in ({"decision": "send_back", "note": None}, {"decision": "deny", "note": "Not yet"}):
            response = await client.post(path, headers=signed_in, json=body)
            assert response.status_code == 422
            ask, = (await client.get("/api/v1/factory/state", headers=BEARER)).json()["open_asks"]
            assert (ask["ask_id"], ask["state"], ask["sent_at"], ask["decision"]) == ("draft-pr", "open", None, None)
        assert hold.answers == []
        allowed = await client.post(path, headers=signed_in, json={"decision": "allow_once"})
        assert allowed.status_code == 200 and allowed.json()["sent_at"]
    assert [answer.decision for answer in hold.answers] == ["allow_once"]
