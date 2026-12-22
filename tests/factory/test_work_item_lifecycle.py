"""The window's single and grouped transitions, with real asks, agent rows and PR observations."""

from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from cowork import app_secret
from cowork.factory import work_item_lifecycle as lifecycle
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Handoff
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import events_after
from cowork.factory.launches import hosted_skill_runtime
from cowork.factory.lifecycle_contracts import Confirmation
from cowork.factory.lifecycle_receipt import LifecycleReceipt, read_receipt, stored_receipt
from cowork.factory.lifecycle_wake import cleanup_wake
from cowork.factory.linear_contracts import LinearTicketCard
from cowork.factory.models import FactoryBranchWorktree, FactoryWorkItemRow
from cowork.factory.pr_records import apply_pr_observations
from cowork.factory.records import read_session_record
from cowork.factory.work_item_cleanup import CleanupInventory, CleanupResult, CleanupTarget
from cowork.factory.work_item_close_ends import CLOSE_UNDO_GRACE
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, get_work_item, join_work_item
from cowork.factory.write_path import dispose_engines, read_transaction, write_transaction
from tests._launch_handoff import PROOF
from tests.factory import test_tray_reopen as tray
from tests.factory.test_ask_broker import Hold
from tests.factory.test_pr_records import REPO, START, _confirm, _launch, _pr, scope
from tests.factory.test_session_end import (
    DRAFT_PR, Store, ask_row, claude_code_asks, codex_tab_question, launch, open_ask,
)
from tests.factory.test_stop_commands import HEADERS as PROCESS_HEADERS, agent, desktop
from tests.factory.test_work_item_branch import git
from tests.factory.test_work_item_cleanup import close as close_with_checks, make_folder, make_item  # noqa: F401
from tests.factory.test_work_item_patch import work_item_api


pytestmark = pytest.mark.usefixtures("handoff_held")
tray_store = tray.store
ROOT = "/api/v1/factory/work-items"
PROVED = {app_secret.WINDOW_PROOF_HEADER: PROOF}


def running(db_uri, item_id):
    with write_transaction(db_uri=db_uri) as db:
        db.get(FactoryWorkItemRow, item_id).state = "in_progress"


def sweep_after_the_toast(db_uri, *, owner="owner"):
    """The background removal's pass (``follow_pending_cleanup``) once every close's Undo toast is over, run for the
    store's signed-in ``owner`` as the worker runs. It answers as ``_pending`` does: when the next toast ends, or
    None."""
    with pytest.MonkeyPatch.context() as signed_in:
        signed_in.setenv(FACTORY_OWNER_USER_ID_VAR, owner)
        return lifecycle._pending(db_uri, at=datetime.now(UTC) + CLOSE_UNDO_GRACE)


def inspect_each(patch, inspect):
    """Stand ``inspect`` in for the check of one work item's checkouts, called for each item that the close's one check
    of every selected item (``inspect_items``) reads."""
    patch.setattr(lifecycle, "inspect_items", lambda *, work_item_ids, **kw: {
        key: inspect(work_item_id=key, **kw) for key in sorted(set(work_item_ids))})


def _row(db_uri, item_id):
    with read_transaction(db_uri=db_uri) as db:
        return db.get(FactoryWorkItemRow, item_id)


def consent(db_uri, item_id):
    with read_transaction(db_uri=db_uri) as db:
        return db.get(FactoryWorkItemRow, item_id).cleanup_consent


def toast_ends(db_uri, item_id):
    """When the Undo toast of the item's latest close ends: its receipt's ``closed_at`` plus the grace."""
    with read_transaction(db_uri=db_uri) as db:
        closed_at = read_receipt(stored=db.get(FactoryWorkItemRow, item_id).lifecycle_receipt).closed_at
    return closed_at + CLOSE_UNDO_GRACE


def test_clean_close_and_group_undo(work_item_api, factory_home):
    client, draft = work_item_api
    other = create_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", project_id=draft.project_id,
                             item=WorkItemCreate(title="Draft a plan"))
    running(factory_home.db_uri, other.id)
    done = client.post(f"{ROOT}/{other.id}/done", headers=PROVED).json()
    item = done["results"][0]
    assert (done["closed"], done["needs_confirm"], item["state"], item["closed_reason"], item["outcome"]) == (
        True, False, "done", "done", "accepted")
    assert item["finished_at"]
    refused = client.post(f"{ROOT}/{other.id}/drop", headers=PROVED)
    assert (refused.status_code, refused.json()["error"]) == (409, "invalid_transition")
    reopened = client.post(f"{ROOT}/{other.id}/reopen", headers=PROVED).json()["results"][0]
    assert (reopened["state"], reopened["closed_reason"], reopened["outcome"], reopened["finished_at"]) == (
        "in_progress", None, "open", None)
    response = client.post(f"{ROOT}/bulk", headers=PROVED, json={"ids": [draft.id, other.id], "action": "drop"})
    assert response.status_code == 200
    result = response.json()
    assert result["dropped"] and [i["outcome"] for i in result["results"]] == ["abandoned", "abandoned"]
    dispose_engines()
    undo = client.post(f"{ROOT}/bulk/undo", headers=PROVED, json={"undo_token": result["undo_token"]})
    assert {i["id"]: (i["state"], i["outcome"]) for i in undo.json()["results"]} == {
        draft.id: ("draft", "open"), other.id: ("in_progress", "open")}


@pytest.mark.parametrize("action", ["done", "drop"])
async def test_done_preserves_the_writers_go_and_drop_disables_it_until_undo(tray_store, monkeypatch, action):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, tray.OWNER)
    async with tray._client() as client:
        agent, page_id, send = await tray.proposed_send(client=client, store=tray_store)
        reopen = send["reopen"]
        assert (reopen["go"], reopen["off"]) == ("open", None)

        closed = await client.post(f"{ROOT}/{tray_store.work_item_id}/{action}", headers=tray.START_HEADERS)
        assert closed.status_code == 200, closed.text
        result = closed.json()
        assert not result["needs_confirm"] and result["open_asks"] == []
        assert result["closed" if action == "done" else "dropped"]
        assert ask_row(tray_store, reopen["ask_id"]).state == "open"
        (row,) = await tray.listed_sends(client=client, page_id=page_id)
        assert row["reopen"] == {**reopen, "off": "work_item_closed" if action == "drop" else None}

        undo = await client.post(f"{ROOT}/bulk/undo", headers=tray.START_HEADERS,
                                 json={"undo_token": result["undo_token"]})
        assert undo.status_code == 200, undo.text
        assert ask_row(tray_store, reopen["ask_id"]).state == "open"
        (row,) = await tray.listed_sends(client=client, page_id=page_id)
        assert row["reopen"] == reopen
        recorded = await tray.give_go(client=client, store=tray_store, ask_id=reopen["ask_id"])
        assert recorded.status_code == 200, recorded.text
        launched = await tray.reopen_writer(client=client, session_id=agent.session_id, seq=agent.launch_seq,
                                            send_id=send["send_id"])
        assert launched.status_code == 200, launched.text
        assert ask_row(tray_store, reopen["ask_id"]).go_used_at is not None


def test_unproved_moves_and_other_owner_change_nothing(work_item_api, factory_home):
    client, item = work_item_api
    running(factory_home.db_uri, item.id)
    for suffix, body in [(f"{item.id}/done", {}), (f"{item.id}/drop", {}), (f"{item.id}/reopen", {}),
                         ("bulk", {"ids": [item.id], "action": "done", "confirm": True}),
                         ("bulk/undo", {"undo_token": "unseen"})]:
        assert client.post(f"{ROOT}/{suffix}", json=body).status_code == 403
    foreign = create_work_item(db_uri=factory_home.db_uri, owner_user_id="another", project_id=item.project_id,
                               item=WorkItemCreate(title="Other owner"))
    result = client.post(f"{ROOT}/bulk", headers=PROVED, json={"action": "drop", "ids": [item.id, foreign.id]})
    assert result.status_code == 404
    assert get_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=item.id).state == "in_progress"


def test_group_confirmation_withdraws_held_asks_and_keeps_rules(work_item_api, factory_home):
    client, item = work_item_api
    db_uri = factory_home.db_uri
    running(db_uri, item.id)
    store = Store(db_uri, item.project_id, item.id)
    agent_id, _ = launch(store)
    join_work_item(db_uri=db_uri, owner_user_id="owner", work_item_id=item.id, session_id=agent_id)
    snapshots = hosted_skill_runtime().snapshots
    member_pin, unrelated_pin = snapshots / agent_id, snapshots / str(uuid4())
    member_pin.mkdir()
    unrelated_pin.mkdir()
    permission = open_ask(store, agent_id, "permission")
    hold = Hold()
    get_ask_broker(db_uri=db_uri).attach_hold(permission, hold)
    rule = open_ask(store, agent_id, "rule_proposal")
    next_agent = open_ask(store, agent_id, "next_agent", handoff=Handoff(kind="next", flow_agent="build", report_written=True))
    rerun = open_ask(store, agent_id, "next_agent",
                     handoff=Handoff(kind="next", flow_agent="build", report_written=True, redo_of=agent_id))
    other = create_work_item(db_uri=db_uri, owner_user_id="owner", project_id=item.project_id,
                             item=WorkItemCreate(title="Clean item in the selection"))
    running(db_uri, other.id)
    body = {"action": "done", "ids": [other.id, item.id]}
    before = client.post(f"{ROOT}/bulk", headers=PROVED, json=body).json()
    assert before["needs_confirm"] and {a["ask_id"] for a in before["open_asks"]} == {permission, rerun}
    assert [a["session_id"] for a in before["running_agents"]] == [agent_id]
    assert get_work_item(db_uri=db_uri, owner_user_id="owner", work_item_id=other.id).state == "in_progress"
    later = open_ask(store, agent_id, "permission")
    confirm = {**body, "confirm": True, "confirmation_token": before["confirmation_token"]}
    again = client.post(f"{ROOT}/bulk", headers=PROVED, json=confirm).json()
    assert again["needs_confirm"] and again["confirmation_token"] != before["confirmation_token"]
    assert member_pin.is_dir()
    confirm["confirmation_token"] = again["confirmation_token"]
    assert client.post(f"{ROOT}/bulk", headers=PROVED, json=confirm).json()["closed"]
    assert member_pin.is_dir()
    sweep_after_the_toast(db_uri)
    assert not member_pin.exists() and unrelated_pin.is_dir()
    assert ask_row(store, rule).state == "open"
    for key in (permission, rerun, next_agent, later):
        assert ask_row(store, key).state == "withdrawn"
    reasons = {event.data["ask_id"]: event.data["reason"] for event in events_after(db_uri=db_uri, after=0)
               if event.kind == "ask.withdrawn"}
    assert all(reasons[key] == "withdrawn at close" for key in (permission, rerun, next_agent, later))
    assert hold.releases == 1 and not hold.deliveries
    # The response may have been lost. Replaying the same confirmed bulk action returns the receipt.
    duplicate = client.post(f"{ROOT}/bulk", headers=PROVED, json=confirm)
    assert duplicate.status_code == 200 and duplicate.json()["closed"]
    assert hold.releases == 1 and not hold.deliveries
    record = read_session_record(db_uri=db_uri, session_id=agent_id)
    assert (record.outcome, record.outcome_source) == ("accepted", "work_item")
    assert record.finished_at


def test_the_close_check_names_a_draft_pr_asks_push_and_pr_for_the_window_to_word(work_item_api, factory_home):
    client, item = work_item_api
    running(factory_home.db_uri, item.id)
    store = Store(factory_home.db_uri, item.project_id, item.id)
    agent_id, _ = launch(store)
    join_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=item.id, session_id=agent_id)
    draft_pr = open_ask(store, agent_id, "reaches_people", draft_pr=DRAFT_PR)
    permission = open_ask(store, agent_id, "permission")
    check = client.post(f"{ROOT}/{item.id}/done", headers=PROVED).json()
    assert check["needs_confirm"]
    named = {ask["ask_id"]: ask for ask in check["open_asks"]}
    assert named[draft_pr] == {"work_item_id": item.id, "ask_id": draft_pr, "session_id": agent_id,
                               "summary": "The reaches_people ask",
                               "draft_pr": DRAFT_PR.model_dump(mode="json")}
    # Every other ask leaves the field off.
    assert named[permission] == {"work_item_id": item.id, "ask_id": permission, "session_id": agent_id,
                                 "summary": "The permission ask"}


def test_the_close_check_names_what_a_linear_ask_writes_for_the_window_to_word(work_item_api, factory_home):
    client, item = work_item_api
    running(factory_home.db_uri, item.id)
    store = Store(factory_home.db_uri, item.project_id, item.id)
    agent_id, _ = launch(store)
    join_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=item.id, session_id=agent_id)
    ticket = open_ask(store, agent_id, "reaches_people", linear_write=LinearTicketCard(
        team="ENG", priority=2, title="Retry the sync job", description="Retries it."))
    check = client.post(f"{ROOT}/{item.id}/done", headers=PROVED).json()
    assert check["needs_confirm"]
    assert check["open_asks"] == [{"work_item_id": item.id, "ask_id": ticket, "session_id": agent_id,
                                   "summary": "The reaches_people ask",
                                   "linear_kind": "ticket"}]


def test_the_close_check_names_a_claude_code_question_by_its_texts_as_its_card_does(work_item_api, factory_home):
    client, item = work_item_api
    running(factory_home.db_uri, item.id)
    store = Store(factory_home.db_uri, item.project_id, item.id)
    agent_id, launch_seq = launch(store)
    join_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=item.id, session_id=agent_id)
    opened = claude_code_asks(store, agent_id, launch_seq)
    codex_tab, _ = launch(store, harness="codex_tab", name="build-3f9a1c2e-b")
    join_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=item.id, session_id=codex_tab)
    codex_question = codex_tab_question(store, codex_tab)
    check = client.post(f"{ROOT}/{item.id}/done", headers=PROVED).json()
    assert check["needs_confirm"]
    named = {ask["ask_id"]: ask for ask in check["open_asks"]}
    assert named == {
        opened["draft_pr"]: {"work_item_id": item.id, "ask_id": opened["draft_pr"], "session_id": agent_id,
                             "summary": "The reaches_people ask",
                             "draft_pr": DRAFT_PR.model_dump(mode="json")},
        opened["checks"]: {"work_item_id": item.id, "ask_id": opened["checks"], "session_id": agent_id,
                           "summary": "AskUserQuestion", "question_texts": ["Which checks run?"]},
        opened["two"]: {"work_item_id": item.id, "ask_id": opened["two"], "session_id": agent_id, "summary": "AskUserQuestion",
                        "question_texts": ["Which parser?", "Which checks run first?"]},
        # Every other question leaves the field off and keeps its summary.
        opened["form"]: {"work_item_id": item.id, "ask_id": opened["form"], "session_id": agent_id, "summary": "calendar"},
        opened["ask_user"]: {"work_item_id": item.id, "ask_id": opened["ask_user"], "session_id": agent_id,
                             "summary": "The question ask"},
        codex_question: {"work_item_id": item.id, "ask_id": codex_question, "session_id": codex_tab,
                         "summary": "request_user_input"},
    }


def test_rule_and_ordinary_handoff_close_silently(work_item_api, factory_home):
    client, item = work_item_api
    running(factory_home.db_uri, item.id)
    store = Store(factory_home.db_uri, item.project_id, item.id)
    gate = open_ask(store, None, "next_agent", handoff=Handoff(kind="next", flow_agent="build", report_written=True))
    rule = open_ask(store, None, "rule_proposal")
    result = client.post(f"{ROOT}/{item.id}/done", headers=PROVED).json()
    assert result["closed"] and not result["needs_confirm"]
    assert ask_row(store, gate).state == "withdrawn" and ask_row(store, rule).state == "open"


def test_dirty_fingerprint_and_deferred_cleanup_require_fresh_consent(work_item_api, factory_home, monkeypatch):
    client, item = work_item_api
    running(factory_home.db_uri, item.id)
    agent_id, _ = launch(Store(factory_home.db_uri, item.project_id, item.id))
    join_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=item.id, session_id=agent_id)
    snapshot = hosted_skill_runtime().snapshots / agent_id
    snapshot.mkdir()
    target = CleanupTarget(resource_id="repo", repo="org/code", branch="fix", paths=["scratch.txt"],
                           unpushed=True, tip="head", fingerprint="first")
    current = CleanupInventory(targets=[target])
    inspect_each(monkeypatch, lambda **_: current)
    seen = []
    def apply(*, confirmed, **_):
        seen.append(confirmed.targets[0].fingerprint)
        return CleanupResult(status="changed", remaining=confirmed)
    monkeypatch.setattr(lifecycle, "apply_item", apply)
    url = f"{ROOT}/{item.id}/done"
    check = client.post(url, headers=PROVED).json()
    assert check["uncommitted_files"] == [{"work_item_id": item.id, "repo": "org/code", "branch": "fix", "path": "scratch.txt"}]
    assert check["unpushed_branches"] == [
        {"work_item_id": item.id, "repo": "org/code", "branch": "fix", "commits": 0, "compare_error": None},
    ]
    target.fingerprint = "new contents at same path"
    again = client.post(url, headers=PROVED, json={"confirm": True, "confirmation_token": check["confirmation_token"]}).json()
    assert again["needs_confirm"] and not seen
    committed = client.post(url, headers=PROVED, json={"confirm": True, "confirmation_token": again["confirmation_token"]}).json()
    assert committed["closed"] and committed["results"][0]["pending_close"] is None and not seen
    sweep_after_the_toast(factory_home.db_uri)
    assert get_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=item.id).pending_close == "cleanup"
    assert snapshot.is_dir()
    assert seen == [target.fingerprint]
    changed = client.post(url, headers=PROVED).json()
    assert changed["needs_confirm"] and changed["confirmation_token"] != again["confirmation_token"]
    monkeypatch.setattr(lifecycle, "apply_item", lambda **_: CleanupResult(status="complete", remaining=CleanupInventory()))
    final = client.post(url, headers=PROVED, json={"confirm": True, "confirmation_token": changed["confirmation_token"]})
    assert final.json()["results"][0]["pending_close"] is None
    sweep_after_the_toast(factory_home.db_uri)
    assert not snapshot.exists()


@pytest.mark.parametrize("has_ask", [False, True])
def test_merged_outcome_check_and_reopen_survive_repoll(scope, has_ask):
    db_uri, item_id = scope["db_uri"], scope["work_item_id"]
    _launch(scope=scope)
    _confirm(scope=scope, repos=(REPO,))
    running(db_uri, item_id)
    # A live launch holds its prompt. The other case has no findings at the merge.
    from cowork.factory.session_end import end_session
    store = Store(db_uri, scope["project_id"], item_id)
    if has_ask:
        open_ask(store, "build", "permission")
    else:
        end_session(db_uri=db_uri, session_id="build")
    merged = _pr(state="merged", minute=4)
    apply_pr_observations(**scope, observations=[merged])
    item = get_work_item(db_uri=db_uri, owner_user_id="owner", work_item_id=item_id)
    assert (item.outcome, item.finished_at) == ("merged", START + timedelta(minutes=4))
    args = dict(db_uri=db_uri, owner="owner", ids=[item_id])
    if has_ask:
        assert (item.state, item.pending_close) == ("in_progress", "merge")
        # Once the user has a merge confirmation, even an End that clears the findings cannot close for them.
        end_session(db_uri=db_uri, session_id="build")
        check = lifecycle.transition(**args, action="done", choice=Confirmation())
        assert check.needs_confirm and not check.running_agents and not check.open_asks
        lifecycle.transition(**args, action="done", choice=Confirmation(confirm=True, confirmation_token=check.confirmation_token))
    else:
        assert item.state == "done"
    lifecycle.transition(**args, action="reopen", choice=Confirmation())
    dispose_engines()
    apply_pr_observations(**scope, observations=[merged])
    reopened = get_work_item(db_uri=db_uri, owner_user_id="owner", work_item_id=item_id)
    assert (reopened.state, reopened.pending_close, reopened.outcome) == ("in_progress", None, "merged")


def test_bulk_cleanup_retry_skips_settled_siblings_and_keeps_grouped_undo(work_item_api, factory_home, monkeypatch):
    client, draft = work_item_api
    db_uri = factory_home.db_uri
    other = create_work_item(db_uri=db_uri, owner_user_id="owner", project_id=draft.project_id,
                             item=WorkItemCreate(title="Second item"))
    running(db_uri, other.id)
    who, _ = launch(Store(db_uri, other.project_id, other.id))
    join_work_item(db_uri=db_uri, owner_user_id="owner", work_item_id=other.id, session_id=who)
    target = CleanupTarget(resource_id="repo", repo="org/code", branch="fix", paths=["dirty"], fingerprint="A")
    inventory = CleanupInventory(targets=[target])
    inspected = []
    def inspect(*, work_item_id, **_):
        inspected.append(work_item_id)
        return inventory if work_item_id == other.id else CleanupInventory()
    inspect_each(monkeypatch, inspect)
    monkeypatch.setattr(lifecycle, "apply_item", lambda *, confirmed, **_: CleanupResult(status="changed", remaining=confirmed))
    selected = {"ids": [draft.id, other.id], "action": "drop"}
    check = client.post(f"{ROOT}/bulk", headers=PROVED, json=selected).json()
    committed = client.post(f"{ROOT}/bulk", headers=PROVED,
                            json={**selected, "confirm": True, "confirmation_token": check["confirmation_token"]}).json()
    assert committed["dropped"] and committed["results"][1]["pending_close"] is None
    assert [agent["session_id"] for agent in committed["running_agents"]] == [who]
    sweep_after_the_toast(db_uri)
    assert get_work_item(db_uri=db_uri, owner_user_id="owner", work_item_id=other.id).pending_close == "cleanup"
    inspected.clear()
    target.fingerprint = "B"
    recheck = client.post(f"{ROOT}/bulk", headers=PROVED, json=selected).json()
    assert recheck["needs_confirm"] and inspected == [other.id]
    monkeypatch.setattr(lifecycle, "apply_item", lambda **_: CleanupResult(status="complete", remaining=CleanupInventory()))
    settled = client.post(f"{ROOT}/bulk", headers=PROVED,
                          json={**selected, "confirm": True, "confirmation_token": recheck["confirmation_token"]}).json()
    assert settled["kind"] == "cleanup" and settled["undo_token"] is None
    inspected.clear()
    latest = events_after(db_uri=db_uri, after=0)[-1].seq
    replay = client.post(f"{ROOT}/bulk", headers=PROVED,
                         json={**selected, "confirm": True, "confirmation_token": recheck["confirmation_token"]})
    assert replay.status_code == 200
    response = replay.json()
    assert response["results"] == settled["results"] and response["undo_token"] == settled["undo_token"]
    assert response["dropped"] and not response["running_agents"] and not inspected
    assert events_after(db_uri=db_uri, after=latest) == []
    sweep_after_the_toast(db_uri)
    assert consent(db_uri, other.id) is None
    undo = client.post(f"{ROOT}/bulk/undo", headers=PROVED, json={"undo_token": committed["undo_token"]}).json()
    assert {i["id"]: i["state"] for i in undo["results"]} == {draft.id: "draft", other.id: "in_progress"}


@pytest.mark.parametrize("pr_state", [None, "draft", "open", "closed"])
def test_manual_outcomes_reach_both_members(scope, pr_state):
    from cowork.factory.session_end import end_session

    uri, item_id = scope["db_uri"], scope["work_item_id"]
    members = ("build", "review")
    for member in members:
        _launch(scope=scope, who=member)
        end_session(db_uri=uri, session_id=member)
    if pr_state:
        _confirm(scope=scope, repos=(REPO,))
        apply_pr_observations(**scope, observations=[_pr(state=pr_state)])
    running(uri, item_id)
    args = dict(db_uri=uri, owner="owner", ids=[item_id], choice=Confirmation())

    def check(item, outcome, *, finished=False):
        assert item.outcome == outcome
        assert (item.finished_at is not None) == finished
        for key in members:
            record = read_session_record(db_uri=uri, session_id=key)
            assert (record.outcome, record.finished_at, record.outcome_source) == (
                outcome, item.finished_at, "pr" if pr_state else "work_item")

    by_pr = "abandoned" if pr_state == "closed" else "open"
    closed = lifecycle.transition(**args, action="done")
    assert closed.closed
    check(closed.results[0], by_pr if pr_state else "accepted", finished=pr_state is None)
    check(lifecycle.transition(**args, action="reopen").results[0], by_pr)
    dropped = lifecycle.transition(**args, action="drop")
    check(dropped.results[0], by_pr if pr_state else "abandoned")
    restored = lifecycle.undo_group(db_uri=uri, owner="owner", undo_token=dropped.undo_token)
    check(restored.results[0], by_pr)


def test_dropping_keeps_permission_answerable_during_graceful_stop(work_item_api, factory_home):
    from cowork.factory import events
    from cowork.factory.event_stream import append_event
    from cowork.factory.session_launches import LaunchSequenceError
    from cowork.factory.stop_commands import StopRequest, request_stops

    client, item = work_item_api
    uri = factory_home.db_uri
    running(uri, item.id)
    store = Store(uri, item.project_id, item.id)
    who, generation = launch(store)
    join_work_item(db_uri=uri, owner_user_id="owner", work_item_id=item.id, session_id=who)
    permission = open_ask(store, who, "permission")
    broker, hold = get_ask_broker(db_uri=uri), Hold()
    broker.attach_hold(permission, hold)
    url = f"{ROOT}/{item.id}/drop"
    preview = client.post(url, headers=PROVED).json()
    assert [agent["session_id"] for agent in preview["running_agents"]] == [who]
    assert preview["running_agents"][0]["launch_seq"] == generation
    assert preview["needs_confirm"] and not preview["open_asks"]
    drop = client.post(url, headers=PROVED, json={"confirm": True, "confirmation_token": preview["confirmation_token"]})
    assert drop.json()["dropped"]
    assert ask_row(store, permission).state == "open" and not hold.releases and not hold.deliveries
    request = dict(db_uri=uri, owner="owner")
    selected = StopRequest(session_id=who, how="wrap_up")
    with pytest.raises(LaunchSequenceError) as stale:
        request_stops(**request, request=selected, expected_seq=generation + 1)
    assert stale.value.status_code == 412
    stop = request_stops(**request, request=selected, expected_seq=generation)
    assert stop.pending and not stop.commands
    assert not request_stops(**request, ready_only=True).commands
    broker.answer(ask_id=permission, body={"decision": "deny"})
    assert len(hold.deliveries) == 1
    broker.confirm(ask_id=permission)  # The harness acknowledges the delivered decision.
    append_event(db_uri=uri, event=events.TurnEnded(
        user_id="owner", project_id=item.project_id, work_item_id=item.id, session_id=who, harness="claude_code",
        source="hook", data=events.TurnEndedData(turn_index=0, reason="stop"),
    ))
    batch = request_stops(**request, ready_only=True)
    assert [(c.session_id, c.how) for c in batch.commands] == [(who, "wrap_up")]


def test_recovery_only_opens_the_signed_in_owners_current_local_store(work_item_api, factory_home, monkeypatch):
    from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR

    _, item = work_item_api
    ready = []
    monkeypatch.setattr(lifecycle, "check_merged_item", lambda **kwargs: ready.append(kwargs["work_item_id"]))
    uri = factory_home.db_uri
    with write_transaction(db_uri=uri) as db:
        db.get(FactoryWorkItemRow, item.id).merge_check_due = True
    now = datetime.now(UTC)
    lifecycle._pending(uri, at=now)
    assert ready == [item.id]
    ready.clear()
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "other-account")
    lifecycle._pending(uri, at=now)
    assert not ready
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    # A stale store URI must be refused before a read could create or open its database.
    monkeypatch.setattr(lifecycle, "read_transaction", lambda **_: pytest.fail("opened an inactive store"))
    lifecycle._pending("sqlite:///:memory:", at=now)
    monkeypatch.setattr(lifecycle, "tenant_scope_required", lambda: True)
    lifecycle._pending(uri, at=now)


def test_stop_header_cannot_reserve_an_interrupt_for_a_replacement_launch(desktop, factory_home):
    from cowork.factory.contract import LAUNCH_SEQ_HEADER, STOP_NOW_PATH

    uri = factory_home.db_uri
    agent(uri, "replacement")
    agent(uri, "replacement")
    before = events_after(db_uri=uri, after=0)
    first, latest = [event.seq for event in before if event.kind == "session.launching"]
    url, request = STOP_NOW_PATH, {"session_id": "replacement"}
    denied = desktop.post(url, headers={**PROCESS_HEADERS, LAUNCH_SEQ_HEADER: str(first)}, json=request)
    assert denied.status_code == 412
    assert events_after(db_uri=uri, after=before[-1].seq) == []
    accepted = desktop.post(url, headers={**PROCESS_HEADERS, LAUNCH_SEQ_HEADER: str(latest)}, json=request)
    assert accepted.status_code == 200 and accepted.json()["commands"][0]["session_id"] == "replacement"


def test_reopen_and_group_undo_preserve_the_grant_on_a_restore_collision(work_item_api, factory_home, monkeypatch):
    from cowork.factory.work_item_cleanup import RestoreRefused

    client, item = work_item_api
    uri = factory_home.db_uri
    other = create_work_item(db_uri=uri, owner_user_id="owner", project_id=item.project_id,
                             item=WorkItemCreate(title="Draft with a restored folder"))
    ids = [item.id, other.id]
    group = client.post(f"{ROOT}/bulk", headers=PROVED, json={"action": "drop", "ids": ids}).json()["undo_token"]
    receipt = CleanupInventory(targets=[CleanupTarget(
        resource_id="repo", repo="org/code", branch="work", fingerprint="previously approved",
    )])
    with write_transaction(db_uri=uri) as db:
        db.get(FactoryWorkItemRow, other.id).cleanup_consent = receipt.model_dump(mode="json")
    def collide(*, work_item_id, confirmed, **_):
        assert work_item_id == other.id and confirmed == receipt
        raise RestoreRefused("Restore the original org/code folder to continue.")
    monkeypatch.setattr(lifecycle, "restore_item", collide)
    for url, body in ((f"{ROOT}/{other.id}/reopen", {}), (f"{ROOT}/bulk/undo", {"undo_token": group})):
        refused = client.post(url, headers=PROVED, json=body)
        assert refused.status_code == 409 and "org/code" in refused.json()["detail"]
        for id_ in ids:
            assert get_work_item(db_uri=uri, owner_user_id="owner", work_item_id=id_).state == "dropped"
    def recovered(*, work_item_id, confirmed, **_):
        assert work_item_id == other.id and confirmed == receipt
    monkeypatch.setattr(lifecycle, "restore_item", recovered)
    restored = client.post(f"{ROOT}/bulk/undo", headers=PROVED, json={"undo_token": group})
    assert [row["state"] for row in restored.json()["results"]] == ["draft", "draft"]


def test_new_bulk_cannot_consume_an_unrelated_pending_cleanup_or_undo_group(work_item_api, factory_home, monkeypatch):
    client, first = work_item_api
    uri = factory_home.db_uri
    second = create_work_item(db_uri=uri, owner_user_id="owner", project_id=first.project_id,
                              item=WorkItemCreate(title="A new draft"))
    dropped = client.post(f"{ROOT}/{first.id}/drop", headers=PROVED).json()
    original_undo = dropped["undo_token"]
    with write_transaction(db_uri=uri) as db:
        db.get(FactoryWorkItemRow, first.id).pending_close = "cleanup"
    before = events_after(db_uri=uri, after=0)[-1].seq
    with monkeypatch.context() as check:
        inspect_each(check, lambda **_: pytest.fail("inspected an unrelated cleanup group"))
        response = client.post(f"{ROOT}/bulk", headers=PROVED, json={"action": "drop", "ids": [first.id, second.id]})
    assert response.status_code == 409 and response.json() == {"error": "invalid_transition", "state": "dropped"}
    assert events_after(db_uri=uri, after=before) == []
    item = get_work_item(db_uri=uri, owner_user_id="owner", work_item_id=first.id)
    assert (item.state, item.pending_close) == ("dropped", "cleanup")
    assert get_work_item(db_uri=uri, owner_user_id="owner", work_item_id=second.id).state == "draft"

    independent = client.post(f"{ROOT}/{second.id}/drop", headers=PROVED).json()
    assert independent["undo_token"] != original_undo
    for undo, key in [(independent["undo_token"], second.id), (original_undo, first.id)]:
        result = client.post(f"{ROOT}/bulk/undo", headers=PROVED, json={"undo_token": undo}).json()
        assert [(row["id"], row["state"]) for row in result["results"]] == [(key, "draft")]


@pytest.mark.parametrize("action", ["drop", "done"])
@pytest.mark.parametrize("group", [True, False])
def test_clean_operation_recovery_restores_its_original_selection_once(work_item_api, factory_home, action, group):
    client, item = work_item_api
    ids = [item.id]
    if group:
        ids.append(create_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", project_id=item.project_id,
                                    item=WorkItemCreate(title="Second selection")).id)
    for key in ids:
        running(factory_home.db_uri, key)
    body = {"ids": ids, "action": action, "operation_id": "first-window"}
    committed = client.post(f"{ROOT}/bulk", headers=PROVED, json=body).json()
    assert committed["undo_token"] and committed["kind"] == "transition"
    dispose_engines()
    replay = client.post(f"{ROOT}/bulk", headers=PROVED, json={**body, "replay_only": True}).json()
    assert replay["undo_token"] == committed["undo_token"] and [item["id"] for item in replay["results"]] == ids
    undo = client.post(f"{ROOT}/bulk/undo", headers=PROVED, json={"undo_token": replay["undo_token"]}).json()
    assert all(row["state"] == "in_progress" for row in undo["results"])
    assert client.post(f"{ROOT}/bulk", headers=PROVED, json=body).json()["kind"] == "stale"
    never_sent = {**body, "operation_id": "never-sent"}
    assert client.post(f"{ROOT}/bulk", headers=PROVED, json={**never_sent, "replay_only": True}).json()["kind"] == "stale"
    assert client.post(f"{ROOT}/bulk", headers=PROVED, json=never_sent).json()["kind"] == "stale"


@pytest.mark.parametrize(("reason", "action"), [("merge", "done"), ("cleanup", "drop")])
def test_pending_notification_cannot_reapply_an_old_transition(work_item_api, factory_home, reason, action):
    from cowork.factory.snapshot import read_factory_state

    client, item = work_item_api
    uri = factory_home.db_uri
    running(uri, item.id)
    if reason == "cleanup":
        assert client.post(f"{ROOT}/{item.id}/drop", headers=PROVED).json()["dropped"]
    with write_transaction(db_uri=uri) as db:
        lifecycle._change_in_transaction(session=db, owner_user_id="owner", work_item_id=item.id,
                                         apply=lambda session, row: setattr(row, "pending_close", reason))
    changed = read_factory_state(db_uri=uri, owner_user_id="owner").work_items[0].changed_seq
    url = f"{ROOT}/{item.id}/{action}"
    def inspect(seq):
        return client.post(url, headers=PROVED, json={"pending": {"reason": reason, "changed_seq": seq}}).json()
    assert inspect(changed - 1)["kind"] == "stale"
    assert inspect(changed)["needs_confirm"]
    if reason == "merge":
        assert client.post(f"{ROOT}/{item.id}/drop", headers=PROVED).json()["dropped"]
    assert client.post(f"{ROOT}/{item.id}/reopen", headers=PROVED).status_code == 200
    assert inspect(changed)["kind"] == "stale"
    assert get_work_item(db_uri=uri, owner_user_id="owner", work_item_id=item.id).state == "in_progress"


def test_new_terminal_pr_checks_a_reopened_item_even_with_an_equal_merge_time(scope):
    from cowork.factory.session_end import end_session

    uri, item_id = scope["db_uri"], scope["work_item_id"]
    _launch(scope=scope)
    _confirm(scope=scope, repos=(REPO,))
    end_session(db_uri=uri, session_id="build")
    running(uri, item_id)
    apply_pr_observations(**scope, observations=[_pr(state="merged", minute=4)])
    lifecycle.transition(db_uri=uri, owner="owner", ids=[item_id], action="reopen", choice=Confirmation())
    apply_pr_observations(**scope, observations=[_pr(number=2, state="merged", minute=4, opened=3)])
    assert get_work_item(db_uri=uri, owner_user_id="owner", work_item_id=item_id).state == "done"


@pytest.mark.parametrize("state", ["starting", "waiting_on_trust", "waiting_on_setup", "waiting_on_approval"])
def test_unavailable_stop_is_visible_and_rejected_if_requested(work_item_api, factory_home, state):
    from cowork.factory.models import FactorySessionRow
    from cowork.factory.session_launches import LaunchSequenceError
    from cowork.factory.stop_commands import StopRequest, request_stops

    client, item = work_item_api
    uri = factory_home.db_uri
    running(uri, item.id)
    who, seq = launch(Store(uri, item.project_id, item.id))
    join_work_item(db_uri=uri, owner_user_id="owner", work_item_id=item.id, session_id=who)
    url = f"{ROOT}/{item.id}/done"
    body = {"operation_id": "window-close"}
    before = client.post(url, headers=PROVED, json=body).json()
    assert before["running_agents"][0]["stop_capability"] == "graceful"
    with write_transaction(db_uri=uri) as db:
        row = db.get(FactorySessionRow, who)
        row.projection = {**row.projection, "state": state}
    rechecked = client.post(url, headers=PROVED, json={**body, "confirm": True,
                                                     "confirmation_token": before["confirmation_token"]}).json()
    assert rechecked["needs_confirm"] and rechecked["running_agents"][0]["stop_capability"] is None
    assert client.post(url, headers=PROVED, json={**body, "confirm": True,
                                                "confirmation_token": rechecked["confirmation_token"]}).json()["closed"]
    for operation in ("window-close", "wrong-window"):
        with pytest.raises(LaunchSequenceError) as rejected:
            request_stops(db_uri=uri, owner="owner", request=StopRequest(
                session_id=who, close_work_item_id=item.id, close_operation_id=operation), expected_seq=seq)
        assert rejected.value.status_code == 409


def test_recovering_a_confirmed_stop_preserves_its_capability_without_claiming_twice(work_item_api, factory_home):
    from cowork.factory.session_launches import LaunchSequenceError
    from cowork.factory.stop_commands import StopRequest, request_stops

    client, item = work_item_api
    uri = factory_home.db_uri
    running(uri, item.id)
    who, seq = launch(Store(uri, item.project_id, item.id))
    join_work_item(db_uri=uri, owner_user_id="owner", work_item_id=item.id, session_id=who)
    url = f"{ROOT}/{item.id}/drop"
    op = {"operation_id": "selected-stop"}
    preview = client.post(url, headers=PROVED, json=op).json()
    confirm = {**op, "confirm": True, "confirmation_token": preview["confirmation_token"]}
    assert client.post(url, headers=PROVED, json=confirm).json()["dropped"]
    selected = StopRequest(session_id=who, how="wrap_up", close_work_item_id=item.id, close_operation_id=op["operation_id"])
    def stop():
        return request_stops(db_uri=uri, owner="owner", request=selected, expected_seq=seq)
    stop()
    after = events_after(db_uri=uri, after=0)[-1].seq
    replay = client.post(url, headers=PROVED, json={**confirm, "replay_only": True}).json()
    assert replay["running_agents"][0]["stop_capability"] == "graceful"
    stop()
    assert not events_after(db_uri=uri, after=after)
    assert client.post(f"{ROOT}/{item.id}/reopen", headers=PROVED).status_code == 200
    with pytest.raises(LaunchSequenceError):
        stop()


def test_two_disjoint_selections_cannot_share_an_operation_during_inspection(work_item_api, factory_home, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    _, first = work_item_api
    uri = factory_home.db_uri
    second = create_work_item(db_uri=uri, owner_user_id="owner", project_id=first.project_id,
                              item=WorkItemCreate(title="Another window"))
    examining, proceed = Event(), Event()
    def inspect(*, work_item_id, **_):
        assert work_item_id == first.id
        examining.set()
        assert proceed.wait(10)
        return CleanupInventory()
    inspect_each(monkeypatch, inspect)
    def drop(key):
        return lifecycle.transition(db_uri=uri, owner="owner", ids=[key], action="drop",
                                    choice=Confirmation(operation_id="same-request"))
    with ThreadPoolExecutor(max_workers=1) as pool:
        original = pool.submit(drop, first.id)
        try:
            assert examining.wait(10)
            assert drop(second.id).kind == "stale"
        finally:
            proceed.set()
        assert original.result().dropped
    assert get_work_item(db_uri=uri, owner_user_id="owner", work_item_id=second.id).state == "draft"


# The background removal


FOLDER = CleanupTarget(resource_id="repo", repo="org/code", branch="fix", worktree_id="wt_1", fingerprint="A")


def _removals(monkeypatch):
    """Inspect one clean folder at each close, and record each item whose folders the removal takes."""
    inspect_each(monkeypatch, lambda **_: CleanupInventory(targets=[FOLDER]))
    removed = []

    def apply(*, work_item_id, **_):
        removed.append(work_item_id)
        return CleanupResult(status="complete", remaining=CleanupInventory())
    monkeypatch.setattr(lifecycle, "apply_item", apply)
    return removed


def test_a_close_answers_once_its_state_is_saved_and_leaves_its_folders(work_item_api, factory_home, monkeypatch):
    client, item = work_item_api
    uri = factory_home.db_uri
    running(uri, item.id)
    inspect_each(monkeypatch, lambda **_: CleanupInventory(targets=[FOLDER]))
    monkeypatch.setattr(lifecycle, "apply_item", lambda **_: pytest.fail("the close removed a folder before it answered"))
    woken = []

    def wake():
        woken.append((get_work_item(db_uri=uri, owner_user_id="owner", work_item_id=item.id).state, consent(uri, item.id)))
    monkeypatch.setattr(cleanup_wake(uri), "publish", wake)
    closed = client.post(f"{ROOT}/{item.id}/done", headers=PROVED).json()
    assert closed["closed"] and closed["undo_token"] and not closed["needs_confirm"]
    assert [(row["state"], row["pending_close"]) for row in closed["results"]] == [("done", None)]
    granted = CleanupInventory(targets=[FOLDER]).model_dump(mode="json")
    assert consent(uri, item.id) == granted
    # The close wakes the background removal once, after its commit.
    assert woken == [("done", granted)]


def test_the_background_pass_takes_each_closes_folders_once_its_undo_toast_is_over(
    work_item_api, factory_home, monkeypatch,
):
    client, first = work_item_api
    uri = factory_home.db_uri
    second = create_work_item(db_uri=uri, owner_user_id="owner", project_id=first.project_id,
                              item=WorkItemCreate(title="Dropped a moment later"))
    for key in (first.id, second.id):
        running(uri, key)
    removed = _removals(monkeypatch)
    assert client.post(f"{ROOT}/{first.id}/done", headers=PROVED).json()["closed"]
    assert client.post(f"{ROOT}/{second.id}/drop", headers=PROVED).json()["dropped"]
    ends = {key: toast_ends(uri, key) for key in (first.id, second.id)}
    assert ends[first.id] < ends[second.id]
    # Inside both toasts nothing goes, and the pass answers when the first toast ends.
    assert lifecycle._pending(uri, at=ends[first.id] - timedelta(seconds=1)) == ends[first.id]
    assert removed == [] and consent(uri, first.id) and consent(uri, second.id)
    # Once the first toast ends, only its item's folders go, and the pass answers when the second toast ends.
    assert lifecycle._pending(uri, at=ends[first.id]) == ends[second.id]
    assert removed == [first.id] and consent(uri, first.id) is None and consent(uri, second.id)
    assert lifecycle._pending(uri, at=ends[second.id]) is None
    assert removed == [first.id, second.id] and consent(uri, second.id) is None


@pytest.mark.parametrize("undo", [True, False])
def test_an_undo_inside_the_toast_finds_every_folder_on_disk(make_item, monkeypatch, undo):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    args, repos = make_item("api", "web")
    uri, item_id = args["db_uri"], args["work_item_id"]
    folders = [make_folder(args, repo)[1] for repo in repos.values()]
    review, confirmed = close_with_checks(args)
    closed = confirmed or review
    assert closed.closed and closed.undo_token
    # A pass inside the toast, such as the one the close wakes, leaves every folder.
    ends = toast_ends(uri, item_id)
    assert lifecycle._pending(uri, at=ends - timedelta(seconds=1)) == ends
    assert all(folder.is_dir() for folder in folders)
    if undo:
        undone = lifecycle.undo_group(db_uri=uri, owner="owner", undo_token=closed.undo_token)
        assert [row.state for row in undone.results] == ["in_progress"] and consent(uri, item_id) is None
    assert sweep_after_the_toast(uri) is None
    branches = [git(repo.checkout, "branch", "--list", "factory-test") for repo in repos.values()]
    if undo:
        assert all(folder.is_dir() for folder in folders) and all(branches)
    else:
        assert not any(folder.exists() for folder in folders) and not any(branches)
        assert consent(uri, item_id) is None


def test_a_held_folder_waits_for_its_holders_release_after_the_toast(make_item, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    args, repos = make_item("api")
    uri, item_id = args["db_uri"], args["work_item_id"]
    row_id, folder = make_folder(args, repos["api"], holder="build")
    review, confirmed = close_with_checks(args)
    assert (confirmed or review).closed
    sweep_after_the_toast(uri)
    assert folder.is_dir() and consent(uri, item_id) is not None
    with write_transaction(db_uri=uri) as db:
        db.get(FactoryBranchWorktree, row_id).holder_session_id = None
    sweep_after_the_toast(uri)
    assert not folder.exists() and consent(uri, item_id) is None


@pytest.mark.parametrize("case", ["merge_check", "answered", "cleanup_retry", "no_closed_at"])
def test_a_cleanup_that_gave_no_undo_is_due_at_once(work_item_api, factory_home, monkeypatch, case):
    client, item = work_item_api
    uri = factory_home.db_uri
    url = f"{ROOT}/{item.id}/done"
    running(uri, item.id)
    removed = _removals(monkeypatch)
    transition = lifecycle.transition
    answers = []
    monkeypatch.setattr(lifecycle, "transition", lambda **kw: answers.append(transition(**kw)) or answers[-1])
    if case in ("merge_check", "answered"):
        if case == "merge_check":
            with write_transaction(db_uri=uri) as db:
                db.get(FactoryWorkItemRow, item.id).merge_check_due = True
            lifecycle.check_merged_item(db_uri=uri, owner="owner", work_item_id=item.id)
        else:
            # Answer wrote its answer as its closing note, and the person ended it.
            with write_transaction(db_uri=uri) as db:
                db.get(FactoryWorkItemRow, item.id).flow_step = "answer"
            monkeypatch.setattr(lifecycle, "wrote_closing_note", lambda **_: True)
            lifecycle.close_answered(db_uri=uri, owner="owner", work_item_id=item.id, session_id="answer")
        assert get_work_item(db_uri=uri, owner_user_id="owner", work_item_id=item.id).state == "done"
        assert [(answer.closed, answer.undo_token, answer.undo_until) for answer in answers] == [(True, None, None)]
        # The moment of the close, when a toast would show.
        at = toast_ends(uri, item.id) - CLOSE_UNDO_GRACE
    elif case == "cleanup_retry":
        assert client.post(url, headers=PROVED).json()["closed"]
        with monkeypatch.context() as changed:
            changed.setattr(lifecycle, "apply_item",
                            lambda *, confirmed, **_: CleanupResult(status="changed", remaining=confirmed))
            sweep_after_the_toast(uri)
        assert get_work_item(db_uri=uri, owner_user_id="owner", work_item_id=item.id).pending_close == "cleanup"
        check = client.post(url, headers=PROVED).json()
        assert check["needs_confirm"]
        confirmed = {"confirm": True, "confirmation_token": check["confirmation_token"]}
        retried = client.post(url, headers=PROVED, json=confirmed).json()
        assert (retried["kind"], retried["undo_until"]) == ("cleanup", None)
        # Still inside the original close's toast.
        at = toast_ends(uri, item.id) - timedelta(seconds=1)
    else:
        # A consent stored before closes recorded when they closed.
        with write_transaction(db_uri=uri) as db:
            row = db.get(FactoryWorkItemRow, item.id)
            row.state, row.undo_token = "done", "older-group"
            row.lifecycle_receipt = stored_receipt(receipt=LifecycleReceipt(selection="older"))
            row.cleanup_consent = CleanupInventory(targets=[FOLDER]).model_dump(mode="json")
        at = datetime.now(UTC)
    assert removed == []
    assert lifecycle._pending(uri, at=at) is None
    assert removed == [item.id] and consent(uri, item.id) is None


@pytest.mark.parametrize("action", ["done", "drop"])
def test_a_close_answers_when_its_undo_stops_keeping_the_folders(work_item_api, factory_home, monkeypatch, action):
    client, item = work_item_api
    uri = factory_home.db_uri
    running(uri, item.id)
    removed = _removals(monkeypatch)
    url = f"{ROOT}/{item.id}/{action}"
    closed = client.post(url, headers=PROVED, json={"operation_id": "the-close"}).json()
    undo_until = datetime.fromisoformat(closed["undo_until"])
    assert closed["undo_token"] and undo_until.utcoffset() == timedelta(0)
    assert undo_until == read_receipt(stored=_row(uri, item.id).lifecycle_receipt).closed_at + timedelta(seconds=15)
    # A retry of the same close, whose answer the window lost, answers the same time.
    replayed = client.post(url, headers=PROVED, json={"operation_id": "the-close"}).json()
    assert (replayed["undo_token"], replayed["undo_until"]) == (closed["undo_token"], closed["undo_until"])
    # Nothing goes before ``undo_until``, and the pass answers that time; the folders go once it comes.
    assert lifecycle._pending(uri, at=undo_until - timedelta(microseconds=1)) == undo_until
    assert removed == [] and consent(uri, item.id)
    assert lifecycle._pending(uri, at=undo_until) is None
    assert removed == [item.id] and consent(uri, item.id) is None


def test_a_bulk_close_answers_one_undo_until_for_every_item(work_item_api, factory_home, monkeypatch):
    client, first = work_item_api
    uri = factory_home.db_uri
    second = create_work_item(db_uri=uri, owner_user_id="owner", project_id=first.project_id,
                              item=WorkItemCreate(title="Closed beside it"))
    for key in (first.id, second.id):
        running(uri, key)
    _removals(monkeypatch)
    closed = client.post(f"{ROOT}/bulk", headers=PROVED, json={"ids": [first.id, second.id], "action": "done"}).json()
    assert closed["closed"] and closed["undo_token"]
    assert datetime.fromisoformat(closed["undo_until"]) == toast_ends(uri, first.id) == toast_ends(uri, second.id)


def test_an_unreadable_receipt_leaves_the_other_items_cleanup_to_the_pass(work_item_api, factory_home, monkeypatch):
    client, first = work_item_api
    uri = factory_home.db_uri
    second = create_work_item(db_uri=uri, owner_user_id="owner", project_id=first.project_id,
                              item=WorkItemCreate(title="Closed beside a broken receipt"))
    for key in (first.id, second.id):
        running(uri, key)
    removed = _removals(monkeypatch)
    for key in (first.id, second.id):
        assert client.post(f"{ROOT}/{key}/done", headers=PROVED).json()["closed"]
    with write_transaction(db_uri=uri) as db:
        db.get(FactoryWorkItemRow, first.id).lifecycle_receipt = {"closed_at": "not a time"}
    assert sweep_after_the_toast(uri) is None
    assert removed == [second.id] and consent(uri, second.id) is None
    # The broken item keeps its consent for a later pass.
    assert consent(uri, first.id)


def test_a_close_that_lands_while_the_pass_waits_for_the_lock_keeps_its_folders_through_its_own_toast(
    work_item_api, factory_home, monkeypatch,
):
    client, item = work_item_api
    uri = factory_home.db_uri
    running(uri, item.id)
    removed = _removals(monkeypatch)
    first = client.post(f"{ROOT}/{item.id}/done", headers=PROVED).json()
    first_ends = toast_ends(uri, item.id)
    lock = lifecycle.work_item_lock
    raced = []

    @contextmanager
    def undo_and_close_again_first(key):
        if not raced:
            raced.append(key)
            lifecycle.undo_group(db_uri=uri, owner="owner", undo_token=first["undo_token"])
            assert lifecycle.transition(db_uri=uri, owner="owner", ids=[key], action="done", choice=Confirmation()).closed
        with lock(key):
            yield

    monkeypatch.setattr(lifecycle, "work_item_lock", undo_and_close_again_first)
    # The pass read the first close's grant as due. Under the lock it finds the new close's toast still showing.
    lifecycle._pending(uri, at=first_ends)
    assert raced == [item.id] and removed == [] and consent(uri, item.id)
    assert toast_ends(uri, item.id) > first_ends
    sweep_after_the_toast(uri)
    assert removed == [item.id]


async def test_the_worker_waits_only_until_the_next_undo_toast_ends(monkeypatch):
    now = datetime.now(UTC)
    answers = [now + timedelta(seconds=5), now - timedelta(seconds=1), now + timedelta(hours=1), None]
    sweeps, timeouts = [], []

    class Finished(Exception):
        pass

    class Wake:
        def clear(self):
            pass

        async def wait(self, *, timeout):
            timeouts.append(timeout)
            if len(timeouts) == len(answers):
                raise Finished
            return False

    class Notifier:
        @asynccontextmanager
        async def subscribe(self):
            yield Wake()

    def sweep(db_uri, *, at):
        sweeps.append(at)
        return answers[len(sweeps) - 1]

    monkeypatch.setattr(lifecycle, "_pending", sweep)
    monkeypatch.setattr(lifecycle, "cleanup_wake", lambda db_uri: Notifier())
    with pytest.raises(Finished):
        await lifecycle.follow_pending_cleanup(db_uri="sqlite:///unused.db")
    assert len(sweeps) == len(answers)
    # A toast that ends later, one that ended during the sweep, one past the long timeout, and none.
    assert 4 < timeouts[0] <= 5
    assert timeouts[1:] == [0.0, 600.0, 600.0]


# To-dos


def _todo(client, project_id):
    response = client.post(f"{ROOT}/todos", headers=PROVED, json={"title": "Call the plumber", "project_id": project_id})
    assert response.status_code == 201, response.text
    return response.json()


def _rollup_rows(db_uri, item_id):
    from cowork.factory import measurement_rollup_tables as totals

    with write_transaction(db_uri=db_uri) as db:
        return db.execute(totals.items.select().where(totals.items.c.work_item_id == item_id)).all()


def _close_check(result, *, item_id, state, dropped=False):
    """The shape the desktop parses a Done or Drop as: one transition with no findings."""
    (item,) = result["results"]
    assert (result["kind"], result["closed"], result["dropped"], result["needs_confirm"]) == (
        "transition", not dropped, dropped, False)
    assert all(result[findings] == [] for findings in (
        "open_asks", "running_agents", "uncommitted_files", "unpushed_branches", "unavailable"))
    assert (item["id"], item["title"], item["state"]) == (item_id, "Call the plumber", state)
    assert item["updated_at"]


def test_a_todo_is_done_reopened_dropped_and_undone_with_no_checks(work_item_api, factory_home, monkeypatch):
    client, item = work_item_api
    todo = _todo(client, item.project_id)
    inspected = []
    inspect_each(monkeypatch, lambda **kw: inspected.append(kw["work_item_id"]) or CleanupInventory())

    def closed_at():
        return read_receipt(stored=_row(factory_home.db_uri, todo["id"]).lifecycle_receipt).closed_at

    done = client.post(f"{ROOT}/{todo['id']}/done", headers=PROVED).json()
    _close_check(done, item_id=todo["id"], state="done")
    assert done["undo_token"] and done["results"][0]["closed_reason"] == "done"
    # Mark done offers Undo, so its answer says when the Undo toast ends.
    assert datetime.fromisoformat(done["undo_until"]) == closed_at() + timedelta(seconds=15)
    for action in ("done", "drop"):
        again = client.post(f"{ROOT}/{todo['id']}/{action}", headers=PROVED)
        assert (again.status_code, again.json()) == (409, {"error": "invalid_transition", "state": "done"})
    reopened = client.post(f"{ROOT}/{todo['id']}/reopen", headers=PROVED).json()["results"][0]
    assert (reopened["state"], reopened["closed_reason"], reopened["flow_step"]) == ("draft", None, None)
    refused = client.post(f"{ROOT}/{todo['id']}/reopen", headers=PROVED)
    assert (refused.status_code, refused.json()) == (409, {"error": "invalid_transition", "state": "draft"})
    dropped = client.post(f"{ROOT}/{todo['id']}/drop", headers=PROVED).json()
    _close_check(dropped, item_id=todo["id"], state="dropped", dropped=True)
    assert dropped["undo_token"]
    assert datetime.fromisoformat(dropped["undo_until"]) == closed_at() + timedelta(seconds=15)
    undone = client.post(f"{ROOT}/bulk/undo", headers=PROVED, json={"undo_token": dropped["undo_token"]}).json()
    assert [(i["id"], i["state"], i["closed_reason"]) for i in undone["results"]] == [(todo["id"], "draft", None)]
    # The Undo offers no Undo of its own.
    assert undone["undo_until"] is None
    client.post(f"{ROOT}/{todo['id']}/drop", headers=PROVED)
    assert client.post(f"{ROOT}/{todo['id']}/reopen", headers=PROVED).json()["results"][0]["state"] == "draft"
    # A to-do has no checkout to inspect and no agent whose outcome counts.
    assert inspected == []
    assert _rollup_rows(factory_home.db_uri, todo["id"]) == []


def test_a_dropped_work_item_names_the_open_state_its_reopen_gives_back(work_item_api, factory_home, monkeypatch):
    """The window moves a dropped work item on the click of Reopen, so the work item names the state it left."""
    client, item = work_item_api
    db_uri = factory_home.db_uri
    inspect_each(monkeypatch, lambda **kw: CleanupInventory())
    assert get_work_item(db_uri=db_uri, owner_user_id="owner", work_item_id=item.id).dropped_from is None
    dropped = client.post(f"{ROOT}/{item.id}/drop", headers=PROVED).json()["results"][0]
    assert (dropped["state"], dropped["dropped_from"]) == ("dropped", "draft")
    reopened = client.post(f"{ROOT}/{item.id}/reopen", headers=PROVED).json()["results"][0]
    assert (reopened["state"], reopened["dropped_from"]) == ("draft", None)

    running(db_uri, item.id)
    dropped = client.post(f"{ROOT}/{item.id}/drop", headers=PROVED).json()["results"][0]
    assert (dropped["state"], dropped["dropped_from"]) == ("dropped", "in_progress")
    # A row dropped before it kept the state it left reads In progress once it started, as its Reopen gives.
    with write_transaction(db_uri=db_uri) as session:
        row = session.get(FactoryWorkItemRow, item.id)
        row.dropped_from, row.first_launch_id = None, "launch-1"
    assert get_work_item(db_uri=db_uri, owner_user_id="owner", work_item_id=item.id).dropped_from == "in_progress"
    reopened = client.post(f"{ROOT}/{item.id}/reopen", headers=PROVED).json()["results"][0]
    assert (reopened["state"], reopened["dropped_from"]) == ("in_progress", None)
    done = client.post(f"{ROOT}/{item.id}/done", headers=PROVED).json()["results"][0]
    assert (done["state"], done["dropped_from"]) == ("done", None)


def test_a_work_item_keeps_its_checks_beside_a_todo(work_item_api, factory_home, monkeypatch):
    client, item = work_item_api
    db_uri = factory_home.db_uri
    done = client.post(f"{ROOT}/{item.id}/done", headers=PROVED)
    assert (done.status_code, done.json()) == (409, {"error": "invalid_transition", "state": "draft"})
    todo = _todo(client, item.project_id)
    running(db_uri, item.id)
    store = Store(db_uri, item.project_id, item.id)
    agent_id, _ = launch(store)
    join_work_item(db_uri=db_uri, owner_user_id="owner", work_item_id=item.id, session_id=agent_id)
    permission = open_ask(store, agent_id, "permission")
    inspected = []
    inspect_each(monkeypatch, lambda **kw: inspected.append(kw["work_item_id"]) or CleanupInventory())
    body = {"action": "done", "ids": [todo["id"], item.id]}
    first = client.post(f"{ROOT}/bulk", headers=PROVED, json=body).json()
    assert first["needs_confirm"] and [a["ask_id"] for a in first["open_asks"]] == [permission]
    assert [a["session_id"] for a in first["running_agents"]] == [agent_id]
    assert get_work_item(db_uri=db_uri, owner_user_id="owner", work_item_id=todo["id"]).state == "draft"
    confirmed = client.post(f"{ROOT}/bulk", headers=PROVED, json={
        **body, "confirm": True, "confirmation_token": first["confirmation_token"]}).json()
    assert confirmed["closed"]
    assert {i["id"]: (i["state"], i["outcome"]) for i in confirmed["results"]} == {
        todo["id"]: ("done", "open"), item.id: ("done", "accepted")}
    assert inspected == [item.id, item.id]
    assert ask_row(store, permission).state == "withdrawn"
    assert _rollup_rows(db_uri, todo["id"]) == [] and _rollup_rows(db_uri, item.id)


@pytest.mark.parametrize("action", ["drop", "done"])
def test_a_todo_that_start_converts_between_the_checks_answers_stale(work_item_api, factory_home, monkeypatch, action):
    """The first read skips a to-do's checkouts. Start makes the to-do a work item before the second read, which
    would then check a work item with no inventory, so the move answers stale and changes nothing."""
    client, item = work_item_api
    db_uri = factory_home.db_uri
    todo = _todo(client, item.project_id)
    if action == "done":
        running(db_uri, item.id)

    def start_the_todo_then_inspect(**kw):
        with write_transaction(db_uri=db_uri) as db:
            row = db.get(FactoryWorkItemRow, todo["id"])
            row.item_type, row.flow_step = "work_item", "start_work"
        return CleanupInventory()

    inspect_each(monkeypatch, start_the_todo_then_inspect)
    position = events_after(db_uri=db_uri, after=0)[-1].seq
    result = client.post(f"{ROOT}/bulk", headers=PROVED, json={"action": action, "ids": [item.id, todo["id"]]}).json()
    assert result["kind"] == "stale"
    states = {i: get_work_item(db_uri=db_uri, owner_user_id="owner", work_item_id=i).state for i in (item.id, todo["id"])}
    assert states == {item.id: "in_progress" if action == "done" else "draft", todo["id"]: "draft"}
    assert [row.kind for row in events_after(db_uri=db_uri, after=position)] == []
