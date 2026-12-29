"""The user's click creates one item, starts one grant and records exactly what ran."""

import asyncio
import base64
import hashlib
import json
from datetime import datetime
from uuid import uuid4

import httpx
import pytest
from sqlmodel import select

from cowork import app_secret
from cowork.coding.project_models import RepositoryResource
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import first_start, library, start_box, start_routes
from cowork.factory.ask_broker import get_ask_broker, reopen_launch_ask
from cowork.factory.ask_records import Ask, Proposal
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER, FACTORY_WORK_ITEMS_PATH, LAUNCH_FAILED_PATH
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import events_after
from cowork.factory.kind_of_work import seed_kind_of_work
from cowork.factory.kind_pick_contract import FACTORY_DEFAULT_PICKS_PATH, FACTORY_START_PREFILL_PATH
from cowork.factory.library import get_page
from cowork.factory.library_contracts import ANALYSIS_KINDS, PAGE_KINDS
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import AskRow, FactoryEventRow, FactoryWorkItemRow
from cowork.factory.records import LibraryUpdateSessionRecord, StartBoxSessionRecord, read_session_record
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import canonical_work_item_id, short_work_item_id
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.server import create_app
from tests.factory.test_launch_go import BEARER, DESKTOP, HANDOFF, OWNER, WINDOW, check


START = {**WINDOW, FACTORY_SIGNED_IN_HEADER: "1"}
PICK = {"model": "claude-opus-5-5", "effort": "high", "ultracode": False}


def receipt_of(answer: dict) -> dict:
    """A Start answer without its started rows, which a replay reads again (``FactoryStartAnswer``)."""
    return {key: value for key, value in answer.items() if key != "started"}


@pytest.fixture
def api(factory_home, factory_work_item_project, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    monkeypatch.setattr(app_secret, "_handoff", HANDOFF)
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    seed_kind_of_work(db_uri=factory_home.db_uri, owner=OWNER)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769")


@pytest.fixture
def body(factory_work_item_project):
    return {
        "request_id": str(uuid4()), "project_id": factory_work_item_project, "work_kind": "small_fix",
        "text": "the login test fails one run in ten $(id) \"quoted\" 'single'", "pick": PICK, "memory_level": "warning",
    }


def _events(*, home):
    return events_after(db_uri=home.db_uri, after=0)


# The words each first agent's start line uses to name its skills, under both harnesses' names.
SKILLS_LINE = {
    "small_fix": ("load your Factory skills small-fix and start-work (in Claude Code, cowork-factory:small-fix and "
                  "cowork-factory:start-work) and follow them"),
    "pr_review": "load your Factory skills pr-review (in Claude Code, cowork-factory:pr-review) and follow them",
}
# Start work's line ends with its approval and its hand-off, after what it saves; PR review's has none.
APPROVAL_LINE = {
    "small_fix": (" Open the draft's sign-off with step_done(agent_step=\"sign_off\", summary=<draft>), as start-work says. "
                  "Omit next and end your turn. Cowork adds the draft to the work item's description and opens the "
                  "next prompt when the person signs off."),
    "pr_review": "",
}


@pytest.mark.parametrize(("kind", "agent", "label", "skills"), [
    ("small_fix", "start_work", "Scope", ["small-fix", "start-work", "findings-format"]),
    ("pr_review", "pr_review", "PR review", ["pr-review", "findings-format"]),
])
async def test_one_click_records_the_source_and_launches_once(api, body, factory_home, kind, agent, label, skills):
    body["work_kind"] = kind
    session_id = str(uuid4())
    async with api as client:
        posted, replay = await asyncio.gather(*[
            client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body) for _ in range(2)
        ])
        assert posted.status_code == replay.status_code == 201, posted.text
        receipt = posted.json()
        assert receipt_of(replay.json()) == receipt_of(receipt)
        assert set(receipt) == {"id", "proposal_ask_id", "last_seq", "started"}
        assert receipt["last_seq"] == _events(home=factory_home)[-1].seq
        assert canonical_work_item_id(work_item_id=receipt["id"]) == receipt["id"]
        assert [event.kind for event in _events(home=factory_home)] == ["work_item.created", "ask.opened", "ask.answered"]
        answered = _events(home=factory_home)[-1].data
        assert answered["memory_level"] == "warning"
        assert answered["pick"] == {**PICK, "harness": "claude_code", "launch_mode": "own_login", "mode": "manual"}
        different = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "text": "different click"})
        assert (different.status_code, different.json()["reason"]) == (409, "start_request_conflict")
        launch = await check(client, session_id=session_id, ask_id=receipt["proposal_ask_id"])
        assert launch.status_code == 200, launch.text
        task = "prepare the ticket draft." if agent == "start_work" else "save your findings with library_write."
        line = (f"{label} on work item {short_work_item_id(receipt['id'])} ({kind.replace('_', ' ')}). "
                f"Read it with work_item_get for {receipt['id']}, "
                f"{SKILLS_LINE[kind]}. Then {task}{APPROVAL_LINE[kind]}")
        assert [skill["name"] for skill in launch.json()["plugin_skills"]] == skills
        assert launch.json()["start_line"] == line
        # A work item in Manual starts its Claude Code agent in Claude Code's default permission mode.
        assert launch.json()["permission_mode"] == "default"
        repeated = await check(client, session_id=str(uuid4()), ask_id=receipt["proposal_ask_id"])
        assert (repeated.status_code, repeated.json()["detail"]) == (409, "go_used")
    item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=receipt["id"])
    assert (item.state, item.title, item.flow_step, item.session_ids) == ("in_progress", body["text"], agent, [session_id])
    assert [(prompt.text, prompt.session_id) for prompt in item.prompts] == [(line, session_id)]
    note = get_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=item.notes_page_id)
    assert note.body_markdown == body["text"]
    record = read_session_record(db_uri=factory_home.db_uri, session_id=session_id)
    assert (record.started_by, record.flow_agent, record.launch.took) == ("user", agent, "own_pick")
    assert record.launch.prefill.model is None and record.launch.launched.model == PICK["model"]


@pytest.mark.parametrize(("mode", "sent_ask_first", "ask_first", "permission_mode"), [
    # The kind's own mode, Manual for a small fix, with the window's Ask in the Inbox off.
    (None, False, True, "default"),
    ("manual", False, True, "default"),
    # Auto with the window's Ask in the Inbox on.
    ("auto", True, False, "auto"),
])
async def test_the_work_items_mode_sets_claude_codes_permission_mode(
    api, body, factory_home, mode, sent_ask_first, ask_first, permission_mode,
):
    """A Claude Code agent of a work item starts in the permission mode the work item's mode sets, whatever the
    window sent as Ask in the Inbox: Manual records Ask in the Inbox and Claude Code's ``default`` mode, and Auto
    records ``auto``, so the launch passes it as the flag. A retried click replays."""
    pick = {**PICK, "ask_first": True} if sent_ask_first else PICK
    request = {**body, "pick": pick, **({"mode": mode} if mode else {})}
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
        assert posted.status_code == 201, posted.text
        replay = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
        assert receipt_of(replay.json()) == receipt_of(posted.json())
        receipt = posted.json()
        stage = (await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}/first-start", headers=START)).json()
        assert (stage["state"], stage["pick"]) == (
            "approved", {**PICK, "harness": "claude_code", **({"ask_first": True} if ask_first else {})},
        )
        launch = await check(client, session_id=str(uuid4()), ask_id=receipt["proposal_ask_id"])
        assert launch.status_code == 200, launch.text
        assert (launch.json()["permission_mode"], launch.json()["ask_first"]) == (permission_mode, ask_first)


@pytest.mark.parametrize("payer", ["mindshub", "own_login"])
async def test_retry_after_an_older_sidecars_metering_hold_reuses_the_original_work_item(api, body, factory_home, payer):
    async with api as client:
        request = {**body, "pick": {**PICK, "launch_mode": "mindshub"}}
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
        assert posted.status_code == 201, posted.text
        replay = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
        assert (replay.status_code, replay.json()) == (201, posted.json())
        personal = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)
        assert (personal.status_code, personal.json()["reason"]) == (409, "start_request_conflict")
        ask = posted.json()["proposal_ask_id"]
        # A sidecar upgraded while this ask was open keeps the original proposal and opening.
        with write_transaction(db_uri=factory_home.db_uri) as db:
            reopen_launch_ask(session=db, row=db.get(AskRow, ask), reason="mindshub_cost_records_pending")
        (card,) = read_factory_state(db_uri=factory_home.db_uri).open_asks
        assert (card.ask_id, card.proposal.launch_mode, card.proposal.model) == (ask, "mindshub", PICK["model"])
        assert card.launch_failure_reason == "mindshub_cost_records_pending"
        opening = await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{posted.json()['id']}/first-start", headers=START)
        assert opening.status_code == 200
        assert (opening.json()["launch_failure_reason"], opening.json()["pick"]["launch_mode"]) == (
            "mindshub_cost_records_pending", "mindshub",
        )
        assert not any(event.kind == "session.launching" for event in _events(home=factory_home))
        answer = {"decision": "start", "pick": {**PICK, "launch_mode": payer},
                  "opened_seq": card.opened_seq, "memory_level": "warning"}
        result = await client.post(f"/api/v1/factory/asks/{ask}/answer", headers=START, json=answer)
        assert result.status_code == 200, result.text
        launch = await check(client, session_id=str(uuid4()), ask_id=ask, expected_opened_seq=card.opened_seq)
        assert launch.status_code == 200, launch.text
        assert (launch.json()["work_item_id"], launch.json()["launch_mode"]) == (posted.json()["id"], payer)


async def test_failed_launch_retains_picks_and_needs_a_new_click_on_its_opening(api, body, factory_home, monkeypatch):
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)
        ask = posted.json()["proposal_ask_id"]
        session_id = str(uuid4())
        first_go = await check(client, session_id=session_id, ask_id=ask)
        assert first_go.status_code == 200, first_go.text
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=session_id), headers=DESKTOP,
                                   json={"reason": "spawn_failed"})
        assert failed.status_code == 204, failed.text
        (card,) = read_factory_state(db_uri=factory_home.db_uri).open_asks
        assert (card.ask_id, card.proposal.model, card.launch_failure_reason) == (ask, PICK["model"], "spawn_failed")
        repeated = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)
        assert receipt_of(repeated.json()) == receipt_of(posted.json())
        assert (await check(client, session_id=str(uuid4()), ask_id=ask)).status_code == 404
        encoded = "~" + base64.urlsafe_b64encode(ask.encode()).decode().rstrip("=")
        path = f"/api/v1/factory/asks/{encoded}/answer?id_encoding=base64url"
        spec = (await client.get("/openapi.json", headers=START)).json()
        media = spec["paths"]["/api/v1/factory/asks/{ask_id}/answer"]["post"]["requestBody"]["content"]["application/json"]
        answer = {**media["examples"]["first_start"]["value"], "pick": {**PICK, "model": "sonnet"},
                  "opened_seq": card.opened_seq}
        assert (await client.post(path, headers=START, json={k: v for k, v in answer.items() if k != "memory_level"})).status_code == 422
        assert (await client.post(path, headers=BEARER, json=answer)).status_code == 403
        assert (await client.post(path, headers=WINDOW, json=answer)).status_code == 401
        with monkeypatch.context() as account:
            account.setenv(FACTORY_OWNER_USER_ID_VAR, "other-owner")
            assert (await client.post(path, headers=START, json=answer)).status_code == 404
        assert (await client.post(path, headers=START, json={**answer, "start_line": "replacement"})).status_code == 422
        assert (await client.post(path, headers=START, json={**answer, "opened_seq": card.opened_seq - 1})).status_code == 409
        assert (await client.post(path, headers=START, json=answer)).status_code == 200
        assert (await client.post(path, headers=START, json=answer)).status_code == 409
        retried = await check(client, session_id=str(uuid4()), ask_id=ask)
        assert (retried.status_code, retried.json()["model"]) == (200, "sonnet")


@pytest.mark.parametrize(("kind", "source", "model", "effort", "starts_in"), [
    # The Docs row ships in Auto and General's in Manual.
    ("docs", "kind_of_work_table", "claude-sonnet-5-5", "low", "auto"),
    ("general", "recommended", "claude-opus-5-5", "high", "manual"),
    # A saved default line with nothing picked keeps Claude Code's own model and effort.
    ("general", "harness_default", None, None, "manual"),
    ("general", "user_default", "claude-sonnet-5-5", "high", "manual"),
])
async def test_go_and_launch_keep_the_displayed_opening_separate_from_the_final_pick(
    api, body, factory_home, kind, source, model, effort, starts_in,
):
    """The opening shows the picks a Start may change, and the mode the work item starts in: its kind's row's
    mode, which no Start picks, whatever source the picks come from. The Start takes that opening, and the go and
    the launch carry the same mode beside the final pick."""
    async with api as client:
        if source in ("harness_default", "user_default"):
            saved = await client.put(FACTORY_DEFAULT_PICKS_PATH + "/claude_code", headers=START,
                                     json={"model": model, "effort": effort})
            assert saved.status_code == 200, saved.text
        result = await client.get(FACTORY_START_PREFILL_PATH, headers=START,
                                  params={"work_kind": kind, "project_id": body["project_id"], "harness": "claude_code"})
        assert result.status_code == 200, result.text
        opening = result.json()
        assert opening == {"prefill_source": source, "prefill": {
            "harness": "claude_code", "launch_mode": "own_login", "model": model, "effort": effort,
            "ultracode": False, "mode": starts_in,
        }}
        final = PICK if kind == "docs" else {"model": model, "effort": effort, "ultracode": False}
        request = {**body, "work_kind": kind, "opening": opening, "pick": final}
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
        assert posted.status_code == 201, posted.text
        receipt = posted.json()
        stage = await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}/first-start", headers=START)
        # Manual records Ask in the Inbox for a Claude Code agent, and Auto doesn't.
        asked = {"ask_first": True} if starts_in == "manual" else {}
        assert (stage.json()["opening"], stage.json()["pick"]) == (opening, {**final, "harness": "claude_code", **asked})
        answered = next(event.data for event in _events(home=factory_home) if event.kind == "ask.answered")
        assert {key: answered[key] for key in opening} == opening
        assert get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=receipt["id"]).mode == starts_in
        assert (answered["work_kind"], answered["pick"]) == (kind, {**opening["prefill"], **final, "mode": starts_in})
        session_id = str(uuid4())
        launch = await check(client, session_id=session_id, ask_id=receipt["proposal_ask_id"])
        assert launch.status_code == 200, launch.text
        assert (launch.json()["model"], launch.json()["effort"], launch.json()["mode"]) == (
            final["model"], final["effort"], starts_in,
        )
        # The launch leaves the work item in the mode it started in.
        assert get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=receipt["id"]).mode == starts_in
    record = read_session_record(db_uri=factory_home.db_uri, session_id=session_id)
    assert (record.launch.prefill.model_dump(), record.launch.prefill_source) == (opening["prefill"], source)
    assert record.launch.launched.model_dump() == answered["pick"]
    assert record.launch.took == ("own_pick" if kind == "docs" else "prefill")


async def test_a_pending_legacy_click_replays_across_the_opening_upgrade(api, body, factory_home):
    # The stored digest was written by a release whose request did not have an opening field.
    original_payload = {key: body[key] for key in ("request_id", "project_id", "text", "work_kind", "pick", "memory_level")}
    old_digest = hashlib.sha256(json.dumps(original_payload, separators=(",", ":")).encode()).hexdigest()
    async with api as client:
        created = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)).json()
        with write_transaction(db_uri=factory_home.db_uri) as session:
            row = session.get(AskRow, created["proposal_ask_id"])
            assert row.start_request_digest == old_digest
        replay = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "opening": None})
        assert replay.status_code == 201 and receipt_of(replay.json()) == receipt_of(created)
    assert sum(event.kind == "ask.answered" for event in _events(home=factory_home)) == 1


@pytest.mark.parametrize("legacy_request", [False, True])
async def test_changing_kind_resolves_a_new_opening_and_a_failed_launch_preserves_its_source(
    api, body, factory_home, legacy_request,
):
    async with api as client:
        request = dict(body)
        if not legacy_request:
            result = await client.get(FACTORY_START_PREFILL_PATH, headers=START,
                                      params={"work_kind": body["work_kind"], "project_id": body["project_id"]})
            request["opening"] = result.json()
        created = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
        assert created.status_code == 201, created.text
        receipt = created.json()
        item_path = f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}"
        status_path = item_path + "/first-start"
        ask = receipt["proposal_ask_id"]
        answer_path = f"/api/v1/factory/asks/{ask}/answer"
        assert (await client.patch(item_path, headers=START, json={"work_kind": "docs"})).status_code == 200
        changed = (await client.get(status_path, headers=START)).json()
        docs = changed["opening"]
        assert (docs["prefill_source"], docs["prefill"]["model"], docs["prefill"]["effort"]) == (
            "kind_of_work_table", "claude-sonnet-5-5", "low",
        )
        assert changed["pick"] == {"harness": "claude_code", "model": "claude-sonnet-5-5", "effort": "low", "ultracode": False}
        answer = {"decision": "start", "opened_seq": changed["opened_seq"], "pick": PICK, "memory_level": None}
        assert (await client.post(answer_path, headers=START, json=answer)).status_code == 200
        first = str(uuid4())
        assert (await check(client, session_id=first, ask_id=ask)).status_code == 200
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=first), headers=DESKTOP, json={"reason": "spawn_failed"})
        assert failed.status_code == 204
        recovered = (await client.get(status_path, headers=START)).json()
        assert (recovered["state"], recovered["opening"], recovered["pick"]) == ("open", docs, {**PICK, "harness": "claude_code"})
        assert receipt_of((await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)).json()) == receipt_of(receipt)
        retry = {**answer, "opened_seq": recovered["opened_seq"]}
        assert (await client.post(answer_path, headers=START, json=retry)).status_code == 200
        second = str(uuid4())
        assert (await check(client, session_id=second, ask_id=ask)).status_code == 200
    for session_id in (first, second):
        launch = read_session_record(db_uri=factory_home.db_uri, session_id=session_id).launch
        assert (launch.prefill.model_dump(), launch.prefill_source, launch.took) == (
            docs["prefill"], "kind_of_work_table", "own_pick",
        )
    latest = [event.data for event in _events(home=factory_home) if event.kind == "ask.answered"][-1]
    assert (latest["work_kind"], latest["prefill"], latest["pick"]["model"]) == ("docs", docs["prefill"], PICK["model"])


@pytest.mark.parametrize(("made_as", "changed_to", "mode"), [("docs", "small_fix", "auto"), ("small_fix", "docs", "manual")],
                         ids=["a Docs Draft, made in Auto", "a Small fix Draft, made in Manual"])
async def test_a_drafts_new_opening_after_a_kind_change_reports_the_drafts_own_mode(
    api, body, factory_home, made_as, changed_to, mode,
):
    """A Draft keeps the mode it was made in when its kind changes, and its first start runs in that mode. So the
    opening its first start gets for the new kind reports that mode, not the one a new work item of that kind
    would start in."""
    async with api as client:
        created = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "work_kind": made_as})
        assert created.status_code == 201, created.text
        item_path = f"{FACTORY_WORK_ITEMS_PATH}/{created.json()['id']}"
        assert (await client.patch(item_path, headers=START, json={"work_kind": changed_to})).status_code == 200
        changed = (await client.get(item_path + "/first-start", headers=START)).json()
        assert (changed["work_kind"], changed["opening"]["prefill_source"], changed["opening"]["prefill"]["mode"]) == (
            changed_to, "kind_of_work_table", mode,
        )
    assert get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=created.json()["id"]).mode == mode


async def test_first_agent_answer_cannot_authorize_a_later_flow_step(api, body, factory_home):
    async with api as client:
        receipt = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)).json()
        later = "later-build"
        get_ask_broker(db_uri=factory_home.db_uri).open(
            ask=Ask(
                ask_id=later, kind="next_agent", summary="Build", answerable_in=["inbox"], work_item_id=receipt["id"],
                proposal=Proposal(flow_agent="build", work_item_id=receipt["id"], start_line="Build the feature.",
                                  harness="claude_code", launch_mode="own_login", working_folder=""),
            ),
            user_id=OWNER, project_id=body["project_id"], source="sidecar",
        )
        (card,) = read_factory_state(db_uri=factory_home.db_uri).open_asks
        answer = {"decision": "start", "opened_seq": card.opened_seq, "pick": PICK, "memory_level": None}
        response = await client.post(f"/api/v1/factory/asks/{later}/answer", headers=START, json=answer)
        assert (response.status_code, response.json()["detail"]) == (422, "unsupported_start_proposal")
        assert (await check(client, session_id=str(uuid4()), ask_id=later)).status_code == 404


async def test_failed_later_spawn_preserves_previous_agent_and_reopens_exact_approval(api, body, factory_home):
    first, failed, retried = (str(uuid4()) for _ in range(3))
    async with api as client:
        created = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "work_kind": "general"})
        assert created.status_code == 201, created.text
        receipt = created.json()
        assert (await check(client, session_id=first, ask_id=receipt["proposal_ask_id"])).status_code == 200
        from tests.factory.test_handoff_answers import _gate

        ask = await _gate(client, receipt["id"])
        (card,) = read_factory_state(db_uri=factory_home.db_uri).open_asks
        answer = {"decision": "start", "opened_seq": card.opened_seq, "pick": PICK, "start_line": "Answer the question."}
        path = f"/api/v1/factory/asks/{ask}/answer"
        assert (await client.post(path, headers=START, json=answer)).status_code == 200
        assert (await check(client, session_id=failed, ask_id=ask, expected_opened_seq=card.opened_seq)).status_code == 200
        item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=receipt["id"])
        assert (item.flow_step, item.agent_step, item.session_ids) == ("start_work", "sign_off", [first])
        failure = await client.post(LAUNCH_FAILED_PATH.format(session_id=failed), headers=DESKTOP, json={"reason": "spawn_failed"})
        assert failure.status_code == 204, failure.text
        item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=receipt["id"])
        assert (item.flow_step, item.agent_step) == ("start_work", "sign_off")
        (reopened,) = read_factory_state(db_uri=factory_home.db_uri).open_asks
        assert reopened.ask_id == ask and reopened.opened_seq > card.opened_seq
        assert reopened.proposal.start_line == answer["start_line"]
        assert (await client.post(path, headers=START, json=answer)).status_code == 409
        assert (await client.post(path, headers=START, json={**answer, "opened_seq": reopened.opened_seq})).status_code == 200
        started = await check(client, session_id=retried, ask_id=ask, expected_opened_seq=reopened.opened_seq)
        assert started.status_code == 200, started.text
        assert started.json()["start_line"] == answer["start_line"]


@pytest.mark.parametrize(("text", "ref", "title"), [
    ("https://linear.app/acme/issue/ENG-123/short-title", "ENG-123", "ENG-123"),
    ("https://github.com/acme/widgets/issues/45", "acme/widgets#45", "acme/widgets#45"),
    ("<https://github.com/acme/widgets/issues/45>", "acme/widgets#45", "acme/widgets#45"),
    ("https://github.com:443/acme/widgets/issues/45", "acme/widgets#45", "acme/widgets#45"),
    ("https://linear.app:443/acme/issue/ENG-45", "ENG-45", "ENG-45"),
    ("Repair the timer.\nhttps://github.com/acme/widgets/issues/45", "acme/widgets#45", "Repair the timer."),
    ("<https://linear.app/acme/issue/ENG-45>\r\nRepair the timer.", "ENG-45", "Repair the timer."),
    ("https://github.com:444/acme/widgets/issues/45", None, None),
    ("https://github.com:port/acme/widgets/issues/45", None, None),
    ("Please fix https://github.com/acme/widgets/issues/45.", "acme/widgets#45", None),
    ("https://linear.app.example.com/issue/ENG-1", None, None),
    ("https://github.com/acme/widgets/pull/45", "acme/widgets#45", "acme/widgets#45"),
    ("https://github.com/acme/widgets/pull/45/files", "acme/widgets#45", "acme/widgets#45"),
    ("https://github.com/acme/widgets/pull/45/commits/", "acme/widgets#45", "acme/widgets#45"),
    ("https://github.com/acme/widgets/pull/45/merge", None, None),
    ("https://github.com/acme/widgets/issues/45/files", None, None),
    ("https://github.com@elsewhere.invalid/acme/widgets/issues/45", None, None),
    ("https://outsider.test/path?url=https://github.com/acme/widgets/issues/45", None, None),
])
def test_recognizes_pasted_sources_without_a_connector(text, ref, title):
    draft = start_box._draft(text=text, kind="feature")
    assert (draft.text, draft.title) == (text, title or text)
    assert [link.ref for link in draft.sources] == ([ref] if ref else [])
    assert all(link.url in text for link in draft.sources)


#: A pasted image's link from the work item's note, as the window inserts it.
CHART = "![Login chart](../images/0123456789abcdef0123456789abcdef.png)"
LOGS = "![](../images/fedcba9876543210fedcba9876543210.jpg)"


@pytest.mark.parametrize(("text", "title", "refs"), [
    # A line of image links leaves the title; the text around it stays.
    (f"Fix the login test.\n{CHART}\n", "Fix the login test.", []),
    (f"{CHART} {LOGS}\r\nFix the login test.", "Fix the login test.", []),
    (f"Fix the login test.\n  {CHART}  \nIt fails one run in ten.", "Fix the login test.", []),
    # Text only: the first image's alt text, else "Image".
    (f"{CHART}\n{LOGS}", "Login chart", []),
    (f"{LOGS}\n{CHART}", "Image", []),
    # An image link inside a sentence stays in the title.
    (f"See {CHART} first.", f"See {CHART} first.", []),
    # A lone provider link still leaves the title, and wins over an image's alt text when nothing else is left.
    (f"https://github.com/acme/widgets/issues/45\n{CHART}", "acme/widgets#45", ["acme/widgets#45"]),
    (f"Fix the login test.\nhttps://linear.app/acme/issue/ENG-45\n{CHART}", "Fix the login test.", ["ENG-45"]),
])
def test_a_line_of_image_links_leaves_the_title_and_stays_in_the_description(text, title, refs):
    draft = start_box._draft(text=text, kind="feature")
    assert (draft.text, draft.title) == (text, title)
    assert [link.ref for link in draft.sources] == refs


#: A four-sentence prompt, as a person types it in the New work item box.
LONG_PROMPT = (
    "Verify two independent behaviors of the disposable factory-sample: creating a note and listing notes. "
    "Plan two separate local test groups, one for each behavior. Run each group on its own. "
    "Report what passed and what failed."
)


@pytest.mark.parametrize(("text", "title"), [
    (LONG_PROMPT, "Verify two independent behaviors of the disposable factory-sample"),
    ("Why does the login test fail one run in ten? It started last week.",
     "Why does the login test fail one run in ten?"),
    ("Fix the flaky login test", "Fix the flaky login test"),
    # A short sentence keeps its first line only.
    ("Fix the flaky login test\nIt fails one run in ten.", "Fix the flaky login test"),
    # A link line leaves first, then the rest is shortened.
    (f"https://linear.app/acme/issue/ENG-45\n{LONG_PROMPT}",
     "Verify two independent behaviors of the disposable factory-sample"),
])
def test_a_start_box_work_item_takes_a_short_title_and_keeps_the_whole_text(text, title):
    draft = start_box._draft(text=text, kind="feature")
    assert (draft.title, draft.text) == (title, text)


async def test_the_first_start_line_names_each_image_the_description_links_on_every_harness(api, body, factory_home):
    """A pasted image the description links, which the project's Library holds, reaches every first agent by its
    absolute path, whichever harness the card picks. A link to an image the Library doesn't hold names nothing."""
    images = library.store_library_folder(db_uri=factory_home.db_uri) / body["project_id"] / "images"
    images.mkdir(parents=True)
    chart = images / "0123456789abcdef0123456789abcdef.png"
    chart.write_bytes(b"\x89PNG")
    request = {**body, "text": f"Fix the login test.\n{CHART}\n{LOGS}\n"}
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
        assert posted.status_code == 201, posted.text
        receipt = posted.json()
        launch = await check(client, session_id=str(uuid4()), ask_id=receipt["proposal_ask_id"])
        assert launch.status_code == 200, launch.text
    sentence = f" Its description links an image: '{chart}'. Open it with your file tools."
    assert launch.json()["start_line"] == (
        f"Scope on work item {short_work_item_id(receipt['id'])} (small fix). "
        f"Read it with work_item_get for {receipt['id']}, {SKILLS_LINE['small_fix']}.{sentence} "
        f"Then prepare the ticket draft.{APPROVAL_LINE['small_fix']}"
    )
    with read_transaction(db_uri=factory_home.db_uri) as db:
        proposal = Proposal.model_validate(db.get(AskRow, receipt["proposal_ask_id"]).proposal)
    assert set(proposal.start_line_heads) == {"claude_code", "codex_engine", "codex_tab", "anton"}
    for harness, line in proposal.start_line_heads.items():
        assert line.count(sentence) == 1, harness
    item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=receipt["id"])
    assert item.title == "Fix the login test."


async def test_the_cards_start_names_an_image_added_after_the_create(api, body, factory_home):
    """The go's line is the work item's as it is at the user's Start, on the harness the card already showed."""
    images = library.store_library_folder(db_uri=factory_home.db_uri) / body["project_id"] / "images"
    images.mkdir(parents=True)
    chart = images / "0123456789abcdef0123456789abcdef.png"
    chart.write_bytes(b"\x89PNG")
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "coordinator_prepares": True})
        assert posted.status_code == 201, posted.text
        receipt = posted.json()
        card = (await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}/first-start", headers=START)).json()
        item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=receipt["id"])
        library.save_page_version(
            db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=item.notes_page_id, base_version=1,
            markdown=f"Fix the login test.\n{CHART}\n", summary=None, save_id=str(uuid4()),
        )
        answered = await client.post(f"/api/v1/factory/asks/{card['ask_id']}/answer", headers=START, json={
            "decision": "start", "opened_seq": card["opened_seq"], "pick": card["pick"], "memory_level": None,
        })
        assert answered.status_code == 200, answered.text
        launch = await check(client, session_id=str(uuid4()), ask_id=receipt["proposal_ask_id"])
        assert launch.status_code == 200, launch.text
    assert launch.json()["start_line"].count(
        f" Its description links an image: '{chart}'. Open it with your file tools.") == 1


def test_the_start_line_quotes_each_image_path_as_a_shell_reads_it(tmp_path):
    first, second = tmp_path / "Team's Library" / "images" / "a.png", tmp_path / "b.png"
    assert first_start.images_instruction([]) == ""
    assert first_start.images_instruction([first, second]) == (
        f" Its description links 2 images: '{tmp_path}/Team'\\''s Library/images/a.png', '{second}'."
        " Open each with your file tools."
    )


async def test_invalid_or_unproven_starts_make_nothing(api, body, factory_home, add_work_item_project_resources, monkeypatch):
    async with api as client:
        for changes in ({"work_kind": ""}, {"work_kind": "other"}, {"text": " \n "},
                        {"pick": {**PICK, "permission_mode": "auto"}}, {"pick": {**PICK, "effort": "unsupported"}},
                        {"pick": {**PICK, "engine_permission_mode": "supervised"}}, {"pick": {**PICK, "ask_first": 1}},
                        {"opening": {"prefill_source": "kind_of_work_table", "prefill": {
                            "harness": "anton", "launch_mode": "own_login", "mode": "manual", **PICK,
                        }}},
                        {"memory_level": "unknown"}):
            response = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, **changes})
            assert response.status_code == 422, response.text
        malformed = json.dumps({**body, "text": chr(0xd800)}).encode("ascii")
        refused = await client.post(FACTORY_WORK_ITEMS_PATH, headers={**START, "Content-Type": "application/json"},
                                    content=malformed)
        assert refused.status_code == 422
        refused = await client.post(FACTORY_WORK_ITEMS_PATH, headers=BEARER, json=body)
        assert (refused.status_code, refused.json()["detail"]) == (403, "window_proof_required")
        assert (await client.post(FACTORY_WORK_ITEMS_PATH, headers=WINDOW, json=body)).status_code == 401
        add_work_item_project_resources(RepositoryResource(
            id="remote", name="Remote only", source_url="https://github.com/acme/widgets", default_branch="main",
        ))
        blocked = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)
        assert (blocked.status_code, blocked.json()["detail"]) == (422, "Clone this repository to start an agent on it.")
        monkeypatch.setattr(app_secret, "_handoff", None)
        refused = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)
        assert (refused.status_code, refused.json()["detail"]) == (403, "window_proof_required")
    assert _events(home=factory_home) == []


async def test_failed_go_rolls_back_draft_ask_and_note(api, body, factory_home, monkeypatch):
    def fail(**kwargs):
        raise RuntimeError("interrupted before the go")
    async with api as client:
        with monkeypatch.context() as changes:
            changes.setattr(start_box, "record_go_in_transaction", fail)
            with pytest.raises(RuntimeError, match="interrupted before the go"):
                await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)
        assert _events(home=factory_home) == []
        assert factory_home.rows(sql="SELECT count(*) FROM library_pages") == [(0,)]
        assert factory_home.rows(sql="SELECT count(*) FROM asks") == [(0,)]
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)
        assert posted.status_code == 201
        assert factory_home.rows(sql="SELECT id FROM factory_work_items") == [(posted.json()["id"],)]


async def test_clearing_a_draft_kind_reopens_its_first_start_on_start_work(api, body):
    async with api as client:
        created = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "work_kind": "pr_review"})).json()
        item_path = f"{FACTORY_WORK_ITEMS_PATH}/{created['id']}"
        status_path = item_path + "/first-start"
        assert (await client.get(status_path, headers=START)).json()["flow_agent"] == "pr_review"
        cleared = await client.patch(item_path, headers=START, json={"work_kind": None})
        assert (cleared.status_code, cleared.json()["work_kind"]) == (200, None)
        opening = (await client.get(status_path, headers=START)).json()
    assert (opening["ask_id"], opening["state"], opening["flow_agent"], opening["work_kind"]) == (
        created["proposal_ask_id"], "open", "start_work", None,
    )
    assert opening["launch_failure_reason"] == "work_kind_changed"


async def test_editing_a_draft_kind_requires_a_new_click_and_dispatches_its_agent(api, body, factory_home, monkeypatch):
    async with api as client:
        created = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)).json()
        ask = created["proposal_ask_id"]
        item_path = f"{FACTORY_WORK_ITEMS_PATH}/{created['id']}"
        status_path = item_path + "/first-start"
        initial = (await client.get(status_path, headers=START)).json()
        assert initial == {
            "work_item_id": created["id"], "ask_id": ask, "work_kind": "small_fix", "flow_agent": "start_work",
            "opened_seq": 2, "original_opening": True, "state": "approved", "pick": {**PICK, "harness": "claude_code", "ask_first": True}, "session_id": None,
        }
        assert (await client.get(status_path, headers=BEARER)).status_code == 403
        with monkeypatch.context() as account:
            account.setenv(FACTORY_OWNER_USER_ID_VAR, "other-owner")
            assert (await client.get(status_path, headers=START)).status_code == 404
        assert (await client.patch(item_path, headers=START, json={"work_kind": "docs"})).status_code == 200
        intermediate = (await client.get(status_path, headers=START)).json()
        assert (await client.patch(item_path, headers=START, json={"work_kind": "pr_review"})).status_code == 200
        withdrawn = [event for event in _events(home=factory_home) if event.kind == "ask.withdrawn"]
        assert [event.data["opened_seq"] for event in withdrawn] == [intermediate["opened_seq"]]
        opening = (await client.get(status_path, headers=START)).json()
        assert (opening["ask_id"], opening["state"], opening["flow_agent"], opening["work_kind"]) == (
            ask, "open", "pr_review", "pr_review",
        )
        assert opening["opened_seq"] > initial["opened_seq"]
        assert opening["original_opening"] is False
        assert (await check(client, session_id=str(uuid4()), ask_id=ask)).status_code == 404
        new_pick = {**PICK, "model": "sonnet"}
        decision = {"decision": "start", "pick": new_pick, "memory_level": None, "opened_seq": opening["opened_seq"]}
        await client.post(f"/api/v1/factory/asks/{ask}/answer", headers=START, json=decision)
        # The accepting response can go missing. The receipt still identifies the actual click.
        approved = (await client.get(status_path, headers=START)).json()
        assert opening.pop("launch_failure_reason") == "work_kind_changed"
        # The PR review row's Manual records Ask in the Inbox for its Claude Code agent.
        assert approved == {**opening, "state": "approved", "pick": {**new_pick, "harness": "claude_code", "ask_first": True}}
        stale = await check(client, session_id=str(uuid4()), ask_id=ask, expected_opened_seq=initial["opened_seq"])
        assert (stale.status_code, stale.json()["detail"]) == (409, "go_changed")
        late = await client.post(LAUNCH_FAILED_PATH.format(session_id=str(uuid4())), headers=DESKTOP, json={
            "reason": "go_check_unanswered", "ask_id": ask, "expected_opened_seq": initial["opened_seq"],
        })
        assert late.status_code == 204
        assert (await client.get(status_path, headers=START)).json() == approved
        session_id = str(uuid4())
        launch = await check(client, session_id=session_id, ask_id=ask, expected_opened_seq=opening["opened_seq"])
        assert launch.status_code == 200
        assert (launch.json()["flow_agent"], launch.json()["model"]) == ("pr_review", "sonnet")
        assert launch.json()["start_line"].startswith(f"PR review on work item {short_work_item_id(created['id'])} (pr review).")
        assert (await client.get(status_path, headers=START)).json() == {**approved, "state": "used", "session_id": session_id}
        assert (await check(client, session_id=str(uuid4()), ask_id=ask)).json()["detail"] == "go_used"
    item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=created["id"])
    assert (item.work_kind, item.flow_step, item.session_ids) == ("pr_review", "pr_review", [session_id])


@pytest.mark.parametrize("older_preview", [False, True])
async def test_unchanged_reopened_pick_is_recorded_as_the_displayed_prefill(api, body, factory_home, older_preview):
    def omit_reason(seq):
        with write_transaction(db_uri=factory_home.db_uri) as db:
            event = db.get(FactoryEventRow, seq)
            event.data = {key: value for key, value in event.data.items() if key != "launch_failure_reason"}

    async with api as client:
        receipt = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)).json()
        ask = receipt["proposal_ask_id"]
        first = str(uuid4())
        assert (await check(client, session_id=first, ask_id=ask)).status_code == 200
        status_path = f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}/first-start"
        initial = (await client.get(status_path, headers=START)).json()
        if older_preview:
            omit_reason(initial["opened_seq"])
            assert (await client.get(status_path, headers=START)).json() == initial
        assert initial["state"] == "used" and initial["original_opening"] is True
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=first), headers=DESKTOP, json={"reason": "spawn_failed"})
        assert failed.status_code == 204
        opening = (await client.get(status_path, headers=START)).json()
        if older_preview:
            omit_reason(opening["opened_seq"])
        assert (opening["state"], opening["pick"], opening["session_id"]) == ("open", {**PICK, "harness": "claude_code"}, None)
        answer = {"decision": "start", "opened_seq": opening["opened_seq"], "pick": PICK, "memory_level": None}
        assert (await client.post(f"/api/v1/factory/asks/{ask}/answer", headers=START, json=answer)).status_code == 200
        approved = (await client.get(status_path, headers=START)).json()
        assert opening.pop("launch_failure_reason") == "spawn_failed"
        # The go records Ask in the Inbox, which the work item's Manual sets.
        assert approved == {
            **opening, "state": "approved", "original_opening": False, "pick": {**opening["pick"], "ask_first": True},
        }
        assert (approved["work_kind"], approved["pick"]) == (initial["work_kind"], initial["pick"])
        second = str(uuid4())
        assert (await check(client, session_id=second, ask_id=ask, expected_opened_seq=opening["opened_seq"])).status_code == 200
    record = read_session_record(db_uri=factory_home.db_uri, session_id=second)
    assert record.launch.prefill == record.launch.launched
    assert record.launch.took == "prefill"


async def test_dispatch_repairs_a_draft_edited_before_openings_tracked_kind_changes(api, body, factory_home):
    async with api as client:
        receipt = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)).json()
        ask = receipt["proposal_ask_id"]
        # An older sidecar allowed this edit without updating the already approved proposal.
        with write_transaction(db_uri=factory_home.db_uri) as session:
            row = session.get(FactoryWorkItemRow, receipt["id"])
            row.work_kind = "pr_review"
        refusal = await check(client, session_id=str(uuid4()), ask_id=ask)
        assert (refusal.status_code, refusal.json()["detail"]) == (409, "go_changed")
        status = (await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}/first-start", headers=START)).json()
        assert (status["ask_id"], status["state"], status["flow_agent"], status["work_kind"]) == (
            ask, "open", "pr_review", "pr_review",
        )
        assert (await check(client, session_id=str(uuid4()), ask_id=ask)).status_code == 404


def _page(*, home, project_id: str, owner: str = OWNER) -> str:
    """A page another agent wrote."""
    return library.write_page(
        db_uri=home.db_uri, owner_user_id=owner, project_id=project_id, session_id="writer", flow_agent="start_work",
        harness="claude_code", work_item_id=None, kind="findings", title="Clock test", markdown="The clock drifts.\n",
    ).page_id


def _naming(body: dict, page_id: str) -> dict:
    return {**body, "text": f"Bring library:{page_id}#doc-clock-test up to date", "update_page_id": page_id}


def _made_nothing(home) -> bool:
    counts = home.rows(sql="SELECT (SELECT count(*) FROM asks), (SELECT count(*) FROM factory_work_items)")
    return counts == [(0, 0)]


@pytest.mark.parametrize(("kind", "agent"), [("small_fix", "start_work"), ("pr_review", "pr_review")])
async def test_a_start_that_names_a_page_lets_its_first_agent_update_that_page(api, body, factory_home, kind, agent):
    page_id = _page(home=factory_home, project_id=body["project_id"])
    request = {**_naming(body, page_id), "work_kind": kind}
    session_id = str(uuid4())
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
        assert posted.status_code == 201, posted.text
        receipt = posted.json()
        assert receipt_of((await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)).json()) == receipt_of(receipt)
        launch = await check(client, session_id=session_id, ask_id=receipt["proposal_ask_id"])
        assert launch.status_code == 200, launch.text
    # The start line sends the agent to the page, so it saves a version there rather than a new page.
    label = "PR review" if kind == "pr_review" else "Scope"
    assert launch.json()["start_line"] == (
        f"{label} on work item {short_work_item_id(receipt['id'])} ({kind.replace('_', ' ')}). "
        f"Read it with work_item_get for {receipt['id']}, {SKILLS_LINE[kind]}. "
        f"Then update Library page {page_id}: read it with library_read, and save a new "
        "version with library_write, its page_id and the "
        f"base_version you read.{APPROVAL_LINE[kind]}"
    )
    (launching,) = [event for event in _events(home=factory_home) if event.kind == "session.launching"]
    assert (launching.data["started_by"], launching.data["update_page_id"]) == ("library_update", page_id)
    record = read_session_record(db_uri=factory_home.db_uri, session_id=session_id)
    assert isinstance(record, LibraryUpdateSessionRecord)
    assert (record.update_page_id, record.flow_agent, record.work_item_id) == (page_id, agent, receipt["id"])
    item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=receipt["id"])
    assert item.session_ids == [session_id]
    note = get_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=item.notes_page_id)
    assert note.body_markdown == request["text"]
    page = get_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page_id)
    assert (page.writer_session_id, page.work_item_id, page.version) == ("writer", None, 1)


async def test_one_request_id_with_and_without_a_page_is_a_conflict(api, body, factory_home):
    page_id = _page(home=factory_home, project_id=body["project_id"])
    with_page = _naming(body, page_id)
    without_page = {key: value for key, value in with_page.items() if key != "update_page_id"}
    retried = str(uuid4())
    created = []
    async with api as client:
        for first, second in ((with_page, without_page), ({**without_page, "request_id": retried},
                                                          {**with_page, "request_id": retried})):
            posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=first)
            assert posted.status_code == 201
            created.append(posted.json()["id"])
            conflict = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=second)
            assert (conflict.status_code, conflict.json()["reason"]) == (409, "start_request_conflict")
    stored = factory_home.rows(sql="SELECT work_item_id, update_page_id FROM asks ORDER BY opened_seq")
    assert stored == [(created[0], page_id), (created[1], None)]


@pytest.mark.parametrize("target", [
    "missing", "other_project", "other_owner", "trashed", *sorted(set(PAGE_KINDS) - ANALYSIS_KINDS),
])
async def test_a_start_naming_a_page_its_agent_cannot_update_makes_nothing(api, body, factory_home, page_of_kind, target):
    if target == "missing":
        page_id = "pg_" + "0" * 32
    elif target == "other_project":
        page_id = _page(home=factory_home, project_id=str(uuid4()))
    elif target == "other_owner":
        page_id = _page(home=factory_home, project_id=body["project_id"], owner="someone-else")
    elif target == "trashed":
        page_id = _page(home=factory_home, project_id=body["project_id"])
        library.trash_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page_id)
    else:
        page_id = page_of_kind(kind=target, owner=OWNER, project_id=body["project_id"], work_item_id=None)
    events_before = [event.seq for event in _events(home=factory_home)]
    async with api as client:
        refused = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=_naming(body, page_id))
    assert (refused.status_code, refused.json()) == (422, {"detail": "update_page_not_found"})
    assert [event.seq for event in _events(home=factory_home)] == events_before
    assert _made_nothing(factory_home)


async def test_a_start_whose_text_lost_the_pages_address_makes_nothing(api, body, factory_home):
    page_id = _page(home=factory_home, project_id=body["project_id"])
    async with api as client:
        refused = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "update_page_id": page_id})
        assert (refused.status_code, refused.json()) == (422, {"detail": "update_page_not_in_text"})
        for malformed in ("pg_" + "A" * 32, "pg_301", f"library:{page_id}", page_id + "0", 7):
            invalid = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
                **_naming(body, page_id), "update_page_id": malformed,
            })
            assert (invalid.status_code, invalid.json()) == (422, {"detail": "invalid launch request"})
    assert _made_nothing(factory_home)


@pytest.mark.parametrize(("text", "kept"), [
    ("Bring {page_id} up to date", False),
    ("Read https://example.com/notes/{page_id} first", False),
    ("Bring library:{page_id}0 up to date", False),
    ("Bring [Clock test](library:{page_id}) up to date", True),
    ("Fix library:{page_id}#doc-cause", True),
    ("library:{page_id}", True),
])
async def test_only_the_pages_library_address_keeps_it_in_a_start(api, body, factory_home, text, kept):
    """The text keeps the page only while it holds the page's library: address,
    not the bare id, an id inside another URL, or an address that runs on into
    another hex digit."""
    page_id = _page(home=factory_home, project_id=body["project_id"])
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
            **body, "text": text.format(page_id=page_id), "update_page_id": page_id,
        })
    if kept:
        assert posted.status_code == 201, posted.text
        assert factory_home.rows(sql="SELECT update_page_id FROM asks") == [(page_id,)]
    else:
        assert (posted.status_code, posted.json()) == (422, {"detail": "update_page_not_in_text"})
        assert _made_nothing(factory_home)


async def test_a_failed_launch_keeps_the_page_for_the_next_go_of_its_start(api, body, factory_home):
    page_id = _page(home=factory_home, project_id=body["project_id"])
    first, second = str(uuid4()), str(uuid4())
    async with api as client:
        receipt = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=_naming(body, page_id))).json()
        ask = receipt["proposal_ask_id"]
        assert (await check(client, session_id=first, ask_id=ask)).status_code == 200
        # The tab never spawned, so desktop main reports the failure and the proposal opens again.
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=first), headers=DESKTOP, json={"reason": "spawn_failed"})
        assert failed.status_code == 204, failed.text
        (card,) = read_factory_state(db_uri=factory_home.db_uri).open_asks
        answer = {"decision": "start", "opened_seq": card.opened_seq, "pick": PICK, "memory_level": None}
        assert (await client.post(f"/api/v1/factory/asks/{ask}/answer", headers=START, json=answer)).status_code == 200
        launch = await check(client, session_id=second, ask_id=ask)
        assert launch.status_code == 200, launch.text
    assert f". Then update Library page {page_id}:" in launch.json()["start_line"]
    record = read_session_record(db_uri=factory_home.db_uri, session_id=second)
    assert isinstance(record, LibraryUpdateSessionRecord)
    assert (record.update_page_id, record.work_item_id) == (page_id, receipt["id"])


async def test_a_page_address_typed_into_the_text_starts_an_agent_that_updates_nothing(api, body, factory_home):
    page_id = _page(home=factory_home, project_id=body["project_id"])
    request = {key: value for key, value in _naming(body, page_id).items() if key != "update_page_id"}
    session_id = str(uuid4())
    async with api as client:
        receipt = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)).json()
        assert (await check(client, session_id=session_id, ask_id=receipt["proposal_ask_id"])).status_code == 200
    record = read_session_record(db_uri=factory_home.db_uri, session_id=session_id)
    assert isinstance(record, StartBoxSessionRecord) and record.started_by == "user"
    assert factory_home.rows(sql="SELECT update_page_id FROM factory_session_records") == [(None,)]
    assert factory_home.rows(sql="SELECT update_page_id FROM asks") == [(None,)]
    (launching,) = [event for event in _events(home=factory_home) if event.kind == "session.launching"]
    assert launching.data["started_by"] == "user" and "update_page_id" not in launching.data


async def test_a_new_kind_keeps_the_page_for_its_new_first_agent(api, body, factory_home):
    page_id = _page(home=factory_home, project_id=body["project_id"])
    session_id = str(uuid4())
    async with api as client:
        receipt = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=_naming(body, page_id))).json()
        ask = receipt["proposal_ask_id"]
        item_path = f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}"
        assert (await client.patch(item_path, headers=START, json={"work_kind": "pr_review"})).status_code == 200
        opening = (await client.get(item_path + "/first-start", headers=START)).json()
        assert (opening["ask_id"], opening["state"], opening["flow_agent"]) == (ask, "open", "pr_review")
        assert factory_home.rows(sql="SELECT update_page_id FROM asks") == [(page_id,)]
        answer = {"decision": "start", "opened_seq": opening["opened_seq"], "pick": PICK, "memory_level": None}
        assert (await client.post(f"/api/v1/factory/asks/{ask}/answer", headers=START, json=answer)).status_code == 200
        launch = await check(client, session_id=session_id, ask_id=ask)
        assert launch.status_code == 200
    assert f". Then update Library page {page_id}:" in launch.json()["start_line"]
    record = read_session_record(db_uri=factory_home.db_uri, session_id=session_id)
    assert isinstance(record, LibraryUpdateSessionRecord)
    assert (record.flow_agent, record.update_page_id) == ("pr_review", page_id)


async def test_drop_undo_restores_the_retryable_draft_start_with_a_fresh_opening(api, body):
    async with api as client:
        created = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)).json()
        root = f"{FACTORY_WORK_ITEMS_PATH}/{created['id']}"
        original = (await client.get(root + "/first-start", headers=START)).json()
        # The launcher reports a lost check before go is consumed. The draft now has a retryable opening.
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=str(uuid4())), headers=DESKTOP, json={
            "reason": "go_check_unanswered", "ask_id": original["ask_id"], "expected_opened_seq": original["opened_seq"],
        })
        assert failed.status_code == 204
        retry = (await client.get(root + "/first-start", headers=START)).json()
        assert retry["state"] == "open"
        drop = (await client.post(root + "/drop", headers=START)).json()
        assert drop["dropped"]
        restored = await client.post(FACTORY_WORK_ITEMS_PATH + "/bulk/undo", headers=START, json={"undo_token": drop["undo_token"]})
        assert restored.json()["results"][0]["state"] == "draft"
        next_start = (await client.get(root + "/first-start", headers=START)).json()
        assert (next_start["ask_id"], next_start["state"], next_start["pick"]) == (retry["ask_id"], "open", retry["pick"])
        assert next_start["opened_seq"] > retry["opened_seq"]


async def _drop_and_undo(client, item_id: str, *, between=None) -> str:
    """Drop the work item, run ``between``, undo the drop, and answer the state the work item comes back in."""
    dropped = (await client.post(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/drop", headers=START)).json()
    assert dropped["dropped"], dropped
    if between is not None:
        await between()
    restored = await client.post(FACTORY_WORK_ITEMS_PATH + "/bulk/undo", headers=START,
                                 json={"undo_token": dropped["undo_token"]})
    return restored.json()["results"][0]["state"]


@pytest.mark.parametrize("checked_while_dropped", [True, False])
async def test_a_drop_between_the_go_and_the_launch_keeps_a_start_once_undone(
    api, body, factory_home, checked_while_dropped,
):
    async with api as client:
        created = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)).json()
        root = f"{FACTORY_WORK_ITEMS_PATH}/{created['id']}"

        async def go_check():
            refused = await check(client, session_id=str(uuid4()), ask_id=created["proposal_ask_id"])
            assert (refused.status_code, refused.json()["detail"]) == (409, "go_work_item_closed")

        assert await _drop_and_undo(client, created["id"], between=go_check if checked_while_dropped else None) == "draft"
        card = (await client.get(root + "/first-start", headers=START)).json()
        if checked_while_dropped:
            # The go check withdrew the go, so the card opens again and waits for another click.
            assert (card["state"], card["pick"]["model"]) == ("open", PICK["model"])
            assert (await check(client, session_id=str(uuid4()), ask_id=card["ask_id"])).status_code == 404
            started = await client.post(f"/api/v1/factory/asks/{card['ask_id']}/answer", headers=START, json={
                "decision": "start", "opened_seq": card["opened_seq"], "pick": card["pick"], "memory_level": None,
            })
            assert started.status_code == 200, started.text
        else:
            # No go check ran while it was dropped, so the click still stands.
            assert card["state"] == "approved"
        launch = await check(client, session_id=str(uuid4()), ask_id=card["ask_id"])
        assert launch.status_code == 200, launch.text


async def test_a_drop_and_undo_of_started_work_opens_no_first_start(api, body, factory_home):
    async with api as client:
        created = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)).json()
        with write_transaction(db_uri=factory_home.db_uri) as session:
            session.get(FactoryWorkItemRow, created["id"]).state = "in_progress"
            session.get(AskRow, created["proposal_ask_id"]).state = "withdrawn"
        assert await _drop_and_undo(client, created["id"]) == "in_progress"
        with read_transaction(db_uri=factory_home.db_uri) as session:
            assert session.get(AskRow, created["proposal_ask_id"]).state == "withdrawn"


# Start on a to-do


async def _todo(client, project_id: str, **fields) -> dict:
    response = await client.post(f"{FACTORY_WORK_ITEMS_PATH}/todos", headers=START,
                                 json={"title": "Fix the login test", "project_id": project_id, **fields})
    assert response.status_code == 201, response.text
    return response.json()


def _work_item_rows(home) -> list[str]:
    with write_transaction(db_uri=home.db_uri) as session:
        return list(session.exec(select(FactoryWorkItemRow.id)).all())


async def test_start_on_a_todo_makes_it_the_work_item_in_place(api, body, factory_home):
    session_id = str(uuid4())
    async with api as client:
        todo = await _todo(client, body["project_id"], note="Look at the retry.")
        comment = await client.post(f"{FACTORY_WORK_ITEMS_PATH}/{todo['id']}/comments", headers=START,
                                    json={"body": "Seen twice this week"})
        assert comment.status_code == 201
        request = {**body, "work_item_id": todo["id"]}
        posted, replay = await asyncio.gather(*[
            client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request) for _ in range(2)
        ])
        assert posted.status_code == replay.status_code == 201, posted.text
        receipt = posted.json()
        assert replay.json() == receipt and receipt["id"] == todo["id"]
        assert _work_item_rows(factory_home) == [todo["id"]]
        stage = (await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{todo['id']}/first-start", headers=START)).json()
        assert (stage["state"], stage["flow_agent"], stage["work_kind"]) == ("approved", "start_work", "small_fix")
        launch = await check(client, session_id=session_id, ask_id=receipt["proposal_ask_id"])
        assert launch.status_code == 200, launch.text
        assert launch.json()["start_line"].startswith(f"Scope on work item {short_work_item_id(todo['id'])}")
        again = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**request, "request_id": str(uuid4())})
        assert (again.status_code, again.json()) == (409, {"reason": "not_a_draft_todo"})
        comments = await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{todo['id']}/comments", headers=START)
        assert [c["body"] for c in comments.json()["comments"]] == ["Seen twice this week"]
        refused = await client.post(f"{FACTORY_WORK_ITEMS_PATH}/{todo['id']}/comments", headers=START,
                                    json={"body": "late"})
        assert (refused.status_code, refused.json()) == (409, {"error": "not_a_todo"})
    item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=todo["id"])
    # The to-do keeps its own title; the Start text is its note, not its name.
    assert (item.item_type, item.state, item.flow_step, item.work_kind, item.title, item.session_ids) == (
        "work_item", "in_progress", "start_work", "small_fix", todo["title"], [session_id])
    assert (item.notes_page_id, item.created_at) == (todo["notes_page_id"], datetime.fromisoformat(todo["created_at"]))
    changed = [row for row in _events(home=factory_home) if row.work_item_id == todo["id"] and row.kind == "work_item.changed"]
    assert changed[0].data["item_type"] == {"old": "todo", "new": "work_item"}
    assert changed[0].data["flow_step"] == {"old": None, "new": "start_work"}


async def test_start_on_a_todo_saves_changed_text_as_a_new_note_version_by_the_user(api, body, factory_home):
    from cowork.factory.library import list_page_versions

    async with api as client:
        changed = await _todo(client, body["project_id"], note="Look at the retry.")
        same = await _todo(client, body["project_id"], note=body["text"])
        for todo in (changed, same):
            posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                       json={**body, "request_id": str(uuid4()), "work_item_id": todo["id"]})
            assert posted.status_code == 201, posted.text
    versions = list_page_versions(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=changed["notes_page_id"]).versions
    assert [(v.version, v.actor.kind, v.base_version) for v in versions] == [(2, "user", 1), (1, "user", None)]
    note = get_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=changed["notes_page_id"])
    assert note.body_markdown == body["text"]
    kept = list_page_versions(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=same["notes_page_id"]).versions
    assert [v.version for v in kept] == [1]


@pytest.mark.parametrize("flow_agent", ["start_work", "debug", "review"])
def test_only_a_proposal_of_build_names_a_part(factory_home, factory_work_item_project, flow_agent):
    """Only a Build is split. A label on another agent would read as a part, which has none of its stage's stops."""
    from cowork.factory.work_item_contracts import WorkItemCreate
    from cowork.factory.work_items import create_work_item

    run_factory_migrations(db_uri=factory_home.db_uri)
    item = create_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=factory_work_item_project,
                            item=WorkItemCreate(title="Retry the sync job"))
    with pytest.raises(start_box.ProposalRefused, match="only Build runs in parts"):
        start_box.propose_agent(
            db_uri=factory_home.db_uri, owner=OWNER, project_id=factory_work_item_project,
            proposed_by_session_id="coord", proposed_by_name="coord-alpha",
            proposal=start_box.AgentProposal(flow_agent=flow_agent, work_item_id=item.id, start_line="Go on.",
                                             part_label="api"),
        )
    assert factory_home.rows(sql="SELECT count(*) FROM asks") == [(0,)]


async def test_start_refuses_a_work_item_a_closed_todo_and_another_owners_or_projects_todo(api, body, factory_home, monkeypatch):
    from cowork.factory.work_item_contracts import WorkItemCreate
    from cowork.factory.work_items import create_work_item

    async with api as client:
        work_item = create_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=body["project_id"],
                                     item=WorkItemCreate(title="Already work"))
        closed = await _todo(client, body["project_id"])
        assert (await client.post(f"{FACTORY_WORK_ITEMS_PATH}/{closed['id']}/done", headers=START)).status_code == 200
        foreign = await _todo(client, body["project_id"])
        moved = await _todo(client, body["project_id"])
        with write_transaction(db_uri=factory_home.db_uri) as session:
            session.get(FactoryWorkItemRow, foreign["id"]).owner_user_id = "other-owner"
            session.get(FactoryWorkItemRow, moved["id"]).project_id = str(uuid4())
        rows = sorted(_work_item_rows(factory_home))
        before = len(_events(home=factory_home))
        for target, expected in (
            (work_item.id, (409, {"reason": "not_a_draft_todo"})),
            (closed["id"], (409, {"reason": "not_a_draft_todo"})),
            (foreign["id"], (404, {"detail": "work_item_not_found"})),
            (moved["id"], (404, {"detail": "work_item_not_found"})),
            (str(uuid4()), (404, {"detail": "work_item_not_found"})),
        ):
            response = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                         json={**body, "request_id": str(uuid4()), "work_item_id": target})
            assert (response.status_code, response.json()) == expected, target
        assert sorted(_work_item_rows(factory_home)) == rows
        assert len(_events(home=factory_home)) == before
    with write_transaction(db_uri=factory_home.db_uri) as session:
        assert session.exec(select(AskRow)).all() == []


def _note_versions(home, page_id: str) -> list[tuple[int, str, int | None]]:
    from cowork.factory.library import list_page_versions

    return [(v.version, v.actor.kind, v.base_version)
            for v in list_page_versions(db_uri=home.db_uri, owner_user_id=OWNER, page_id=page_id).versions]


async def test_start_with_a_todos_own_note_keeps_its_title_and_writes_no_version(api, body, factory_home):
    """The Start box fills in the to-do's note alone, so an unchanged Start sends the note as the capture wrote it:
    the title alone for a plain capture, or the source-text label, the quote and the line link for a selection."""
    from cowork.factory.source_text import SOURCE_TEXT_LABEL

    async with api as client:
        plain = await _todo(client, body["project_id"])
        quoted = await _todo(client, body["project_id"], title="Look at the cookie parser",
                             quote="the cookie parser throws\non a second line",
                             origin={"page_id": plain["notes_page_id"], "line": 42})
        notes = {todo["id"]: get_page(db_uri=factory_home.db_uri, owner_user_id=OWNER,
                                      page_id=todo["notes_page_id"]).body_markdown for todo in (plain, quoted)}
        assert notes[plain["id"]] == "Fix the login test"
        assert notes[quoted["id"]] == (
            f"{SOURCE_TEXT_LABEL}\n\n> the cookie parser throws  \n> on a second line\n\n"
            f"[Fix the login test, line 42](library:{plain['notes_page_id']}#L42)")
        for todo in (plain, quoted):
            posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
                **body, "request_id": str(uuid4()), "work_item_id": todo["id"], "text": notes[todo["id"]],
                "note_base_version": 1,
            })
            assert posted.status_code == 201, posted.text
    for todo in (plain, quoted):
        item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=todo["id"])
        assert (item.item_type, item.title, item.sources) == ("work_item", todo["title"], [])
        assert _note_versions(factory_home, todo["notes_page_id"]) == [(1, "user", None)]
        changed = [row for row in _events(home=factory_home)
                   if row.work_item_id == todo["id"] and row.kind == "work_item.changed"]
        assert all("title" not in row.data for row in changed)


async def test_start_on_a_todo_saves_its_text_on_the_note_version_the_box_read(api, body, factory_home):
    """The person edits the note to version 2 after the Start box read version 1. A changed Start text lands on top
    with base 1, so version 2 stays among the note's versions; an unchanged one writes nothing over version 2."""
    async with api as client:
        changed = await _todo(client, body["project_id"], note="Version one")
        unchanged = await _todo(client, body["project_id"], note="Version one")
        for todo in (changed, unchanged):
            library.save_page_version(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=todo["notes_page_id"],
                                      base_version=1, markdown="Version two", summary=None, save_id=str(uuid4()))
        for todo, text in ((changed, "Version one, with more words"), (unchanged, "Version one")):
            posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
                **body, "request_id": str(uuid4()), "work_item_id": todo["id"], "text": text, "note_base_version": 1,
            })
            assert posted.status_code == 201, posted.text
    assert _note_versions(factory_home, changed["notes_page_id"]) == [(3, "user", 1), (2, "user", 1), (1, "user", None)]
    assert get_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=changed["notes_page_id"]).body_markdown == (
        "Version one, with more words")
    assert _note_versions(factory_home, unchanged["notes_page_id"]) == [(2, "user", 1), (1, "user", None)]
    assert get_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=unchanged["notes_page_id"]).body_markdown == (
        "Version two")


@pytest.mark.parametrize("change", [
    {"note_base_version": 1},
    {"note_base_version": 0, "work_item_id": "TODO"},
    {"note_base_version": "1", "work_item_id": "TODO"},
    {"note_base_version": 1.0, "work_item_id": "TODO"},
    {"note_base_version": True, "work_item_id": "TODO"},
])
async def test_a_note_base_version_needs_its_todo_and_a_version_number(api, body, factory_home, change):
    async with api as client:
        todo = await _todo(client, body["project_id"])
        if change.get("work_item_id") == "TODO":
            change = {**change, "work_item_id": todo["id"]}
        response = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, **change})
        assert response.status_code == 422, response.text
    assert get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=todo["id"]).item_type == "todo"
    with write_transaction(db_uri=factory_home.db_uri) as session:
        assert session.exec(select(AskRow)).all() == []


def _make_link(path) -> None:
    target = path.with_name("elsewhere.md")
    target.write_text("Somewhere else", encoding="utf-8")
    path.unlink()
    path.symlink_to(target)


def _unreadable(patch) -> None:
    def refuse(**_):
        raise OSError("the disk failed")

    patch.setattr(library, "_page_snapshot", refuse)


async def test_start_refuses_a_note_it_cannot_save_with_its_code_and_writes_nothing(api, body, factory_home, monkeypatch):
    """Each note refusal answers 409 with its code from ``TODO_NOTE_REFUSALS`` instead of a 500, and the whole Start
    rolls back: the to-do stays a Draft to-do with its one note version."""
    from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES
    from cowork.factory.library import page_file_path
    from cowork.factory.work_item_contracts import TODO_NOTE_REFUSALS

    cases = {
        "page_file_link": lambda path, patch: _make_link(path),
        "page_file_not_text": lambda path, patch: path.write_bytes(b"\xff\xfe not text"),
        "page_file_too_large": lambda path, patch: path.write_bytes(b"x" * (LIBRARY_MAX_BODY_BYTES + 1)),
        "page_file_unreadable": lambda path, patch: _unreadable(patch),
        "invalid_argument": None,
    }
    answered = []
    async with api as client:
        for code, spoil in cases.items():
            todo = await _todo(client, body["project_id"], note="Look at the retry.")
            with write_transaction(db_uri=factory_home.db_uri) as session:
                path = page_file_path(session=session, page=session.get(library.LibraryPageRow, todo["notes_page_id"]))
            before = len(_events(home=factory_home))
            # A base the note doesn't have refuses as invalid_argument; the other cases send the note's real base.
            base = 5 if code == "invalid_argument" else 1
            with monkeypatch.context() as patch:
                if spoil is not None:
                    spoil(path, patch)
                response = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
                    **body, "request_id": str(uuid4()), "work_item_id": todo["id"], "text": "Changed words",
                    "note_base_version": base,
                })
            assert (response.status_code, response.json()) == (409, {"reason": code}), code
            answered.append(response.json()["reason"])
            item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=todo["id"])
            assert (item.item_type, item.state, item.title) == ("todo", "draft", "Fix the login test"), code
            assert len(_events(home=factory_home)) == before, code
            with write_transaction(db_uri=factory_home.db_uri) as session:
                assert session.exec(select(AskRow)).all() == [], code
                assert session.get(library.LibraryPageRow, todo["notes_page_id"]).head_version == 1, code
    assert sorted(answered) == sorted(TODO_NOTE_REFUSALS)


async def test_each_todo_refusal_the_routes_answer_is_one_of_the_todo_refusals(api, body, factory_home):
    """``TODO_REFUSALS`` holds exactly the codes the to-do routes and a to-do's Start answer, which cowork mirrors."""
    from cowork.factory.todo_routes import TODO_CAPTURE_PATH, TODO_COMMENTS_PATH
    from cowork.factory.work_item_contracts import TODO_REFUSALS, WorkItemCreate
    from cowork.factory.work_items import create_work_item

    root = FACTORY_WORK_ITEMS_PATH.removesuffix("/work-items")
    async with api as client:
        work_item = create_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=body["project_id"],
                                     item=WorkItemCreate(title="Already work"))
        refusals = [
            await client.delete(f"{FACTORY_WORK_ITEMS_PATH}/{work_item.id}", headers=START),
            await client.post(root + TODO_COMMENTS_PATH.format(work_item_id=work_item.id), headers=START,
                              json={"body": "Hello"}),
            await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                              json={**body, "work_item_id": work_item.id}),
            await client.post(root + TODO_CAPTURE_PATH, headers=START, json={
                "title": "t", "project_id": body["project_id"], "origin": {"page_id": "pg_" + "0" * 32}}),
        ]
    codes = []
    for response in refusals:
        payload = response.json()
        codes.append(payload.get("error") or payload.get("reason") or payload.get("detail"))
    assert [response.status_code for response in refusals] == [409, 409, 409, 422]
    assert sorted(codes) == sorted(TODO_REFUSALS)


@pytest.mark.parametrize("prepares", [False, True])
async def test_the_answer_carries_the_new_work_items_row_as_the_lean_state_does(api, body, factory_home, prepares):
    """The window draws a Start's new row from the answer, before its next read of the state: the answer's started
    rows hold the work item and its open asks as the lean state then carries them, at a position the state reaches.
    The box's own Start answers its first agent's card in the same write, so only a Create
    leaves that card open in the answer."""
    request = body
    if prepares:
        # Imported here, since that module imports this one as it loads.
        from tests.factory.test_coordinator_prepares import _launch_coordinator

        _launch_coordinator(factory_home.db_uri, body["project_id"])
        request = {**body, "coordinator_prepares": True}
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
        assert posted.status_code == 201, posted.text
        state = await client.get("/api/v1/factory/state", headers=START)
        assert state.status_code == 200, state.text
    receipt, lean = posted.json(), state.json()
    started = receipt["started"]
    assert started["work_items"] == [row for row in lean["work_items"] if row["id"] == receipt["id"]]
    assert started["work_items"][0]["repositories"] is None
    assert started["open_asks"] == [ask for ask in lean["open_asks"] if ask["work_item_id"] == receipt["id"]]
    assert [ask["ask_id"] for ask in started["open_asks"]] == ([receipt["proposal_ask_id"]] if prepares else [])
    assert started["epoch"] == lean["epoch"]
    assert receipt["last_seq"] <= started["as_of_seq"] <= lean["as_of_seq"]


async def test_a_start_whose_rows_cannot_be_read_answers_its_receipt_with_no_started_rows(
    api, body, factory_home, monkeypatch, caplog,
):
    """The rows are read after the Start commits, so a read that fails logs a warning that names the work item and
    answers ``started`` as None, rather than failing a Start that stands."""
    def unreadable(**_):
        raise RuntimeError("the read failed")

    monkeypatch.setattr(start_routes, "read_started_rows", unreadable)
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)
    assert posted.status_code == 201, posted.text
    answer = posted.json()
    assert set(answer) == {"id", "proposal_ask_id", "last_seq", "started"} and answer["started"] is None
    assert get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=answer["id"]).id == answer["id"]
    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert session.get(AskRow, answer["proposal_ask_id"]) is not None
    (warning,) = [record for record in caplog.records if record.name == start_routes.logger.name]
    assert (warning.levelname, warning.work_item_id) == ("WARNING", answer["id"])
