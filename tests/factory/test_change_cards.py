"""A coordinator's work item changes wait on one card, and the user's answer applies only the rows it ticks."""

from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import pytest
from sqlmodel import select

from cowork.capability_tokens import SessionScope
from cowork.factory import change_proposals
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER, FACTORY_WORK_ITEMS_PATH
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import events_after
from cowork.factory.models import AskRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, get_work_item, set_agent_kind_pick, start_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.server import create_app
from tests._launch_handoff import PROOF, TOKEN
from tests.factory import test_factory_mcp as mcp
from tests.factory.test_rule_cards import boundary

caller = mcp.caller
COORDINATOR = "coordinator-alpha"
BEARER = {"Authorization": "Bearer " + TOKEN}
WINDOW = {**BEARER, "X-Cowork-Window-Proof": PROOF, FACTORY_SIGNED_IN_HEADER: "1"}


@dataclass
class Coordinator:
    scope: SessionScope
    token: str
    client: httpx.AsyncClient

    async def propose(self, **arguments):
        return await mcp.call(self.client, self.token, "work_item_propose", **arguments)

    def item(self, title, *, kind=None, priority=0):
        return create_work_item(db_uri=self.scope.db_uri, owner_user_id=self.scope.user_id,
                                project_id=self.scope.project_id,
                                item=WorkItemCreate(title=title, work_kind=kind, priority=priority))

    def started(self, title, *, kind):
        item = self.item(title, kind=kind)
        return start_work_item(db_uri=self.scope.db_uri, owner_user_id=self.scope.user_id, work_item_id=item.id,
                               session_id=f"start-{item.id}", flow_step="start_work", launch_id=f"start-{item.id}",
                               start_line="Read the work item")

    def read(self, item):
        return get_work_item(db_uri=self.scope.db_uri, owner_user_id=self.scope.user_id, work_item_id=item.id)

    def turn(self, *, start, index=1, opener="user"):
        return boundary(self.scope, start=start, index=index, session_id=COORDINATOR, text="Plan the week", opener=opener)

    def state(self, owner=None):
        return read_factory_state(db_uri=self.scope.db_uri, owner_user_id=owner or self.scope.user_id)

    def cards(self):
        return [ask for ask in self.state().open_asks if ask.kind == "work_item_change"]


@pytest.fixture
def coordinator(caller, factory_work_item_project, handoff_held, monkeypatch):
    original, _, client = caller
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, original.user_id)
    scope = replace(original, project_id=factory_work_item_project, work_item_id=None, flow_agent="coordinator",
                    harness="claude_code", launch_mode="own_login")
    return Coordinator(scope=scope, token=mcp.agent_token(scope, COORDINATOR), client=client)


@pytest.fixture
async def window():
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769") as web:
        yield web


async def answer(web, ask_id, *choices, headers=WINDOW):
    return await web.post(f"/api/v1/factory/asks/{ask_id}/answer", headers=headers,
                          json={"items": [{"index": index, "apply": apply} for index, apply in enumerate(choices)]})


def changes(scope, ask_id):
    with read_transaction(db_uri=scope.db_uri) as db:
        return db.get(AskRow, ask_id).changes


def opened(scope):
    return [row for row in events_after(db_uri=scope.db_uri, after=0)
            if row.kind == "ask.opened" and row.data.get("kind") == "work_item_change"]


async def test_one_turn_opens_one_card_at_its_end(coordinator):
    first, second = coordinator.item("Fix the login test"), coordinator.item("Write the guide", kind="docs")
    coordinator.turn(start=True)
    calls = [
        {"action": "set_priority", "work_item_id": first.id, "value": 1, "reason": "It blocks the release."},
        {"action": "set_kind", "work_item_id": second.id, "value": "feature", "reason": "It adds a page."},
        {"action": "combine", "work_item_id": first.id, "target_id": second.id, "reason": "Same fix."},
        {"action": "split", "work_item_id": second.id, "value": 3, "reason": "Three pages."},
    ]
    answers = [await coordinator.propose(**arguments) for arguments in calls]
    ask_id = answers[0]["change_ask_id"]
    assert answers == [{"change_ask_id": ask_id, "state": "pending"}] * 4
    # The same change again joins the card without a second row.
    assert await coordinator.propose(**calls[0]) == answers[0]
    assert coordinator.cards() == [] and opened(coordinator.scope) == []
    coordinator.turn(start=False)
    card, = coordinator.cards()
    assert (card.ask_id, card.session_id, card.work_item_id, card.answerable_in) == (ask_id, COORDINATOR, None, ["inbox"])
    assert card.summary == f"{COORDINATOR} proposes 4 changes to your work items"
    # Kind and priority rows start ticked; combine and split have no route to apply them yet.
    assert [(row.action, row.selected, row.title, row.target_title) for row in card.changes] == [
        ("set_priority", True, "Fix the login test", None), ("set_kind", True, "Write the guide", None),
        ("combine", False, "Fix the login test", "Write the guide"), ("split", False, "Write the guide", None),
    ]
    assert all(row.outcome is None and row.before is None and not row.undo for row in card.changes)
    assert len(opened(coordinator.scope)) == 1
    # A change card blocks nothing, so the coordinator keeps taking prompts, and only its owner sees the card.
    row, = [row for row in coordinator.state().sessions if row.session_id == COORDINATOR]
    assert row.state != "needs_you"
    assert [ask.ask_id for ask in coordinator.state(owner="another-owner").open_asks] == []
    # The next turn's calls make the next turn's card.
    coordinator.turn(start=True, index=2)
    later = await coordinator.propose(**calls[0])
    assert later["change_ask_id"] != ask_id
    coordinator.turn(start=False, index=2)
    assert [card.ask_id for card in coordinator.cards()] == [ask_id, later["change_ask_id"]]


async def test_only_the_turn_end_that_opens_a_card_says_it_opened_one(coordinator, monkeypatch):
    """The end that opens the card answers the coordinator-panel sends it settles (send_records)."""
    seen = []
    original = change_proposals.open_completed_change_cards
    monkeypatch.setattr(change_proposals, "open_completed_change_cards",
                        lambda **arguments: seen.append(original(**arguments)) or seen[-1])
    item = coordinator.item("Fix the login test")
    coordinator.turn(start=True)
    coordinator.turn(start=False)
    coordinator.turn(start=True, index=2)
    await coordinator.propose(action="set_priority", work_item_id=item.id, value=1, reason="Soon.")
    coordinator.turn(start=False, index=2)
    assert seen == [False, True] and len(coordinator.cards()) == 1


@pytest.mark.parametrize("watched", [False, True])
async def test_a_coordinator_whose_turns_cowork_cannot_see_opens_its_card_at_the_first_call(coordinator, watched, monkeypatch):
    item = coordinator.item("Fix the login test")
    if watched:
        # Watched in full, but between turns: no turn end would come for this call.
        coordinator.turn(start=True)
        coordinator.turn(start=False)
    published = []
    notifier = type("Notifier", (), {"publish": lambda self: published.append("publish"),
                                     "publish_state_change": lambda self: published.append("state_change")})()
    monkeypatch.setattr(change_proposals, "notifier_for", lambda db_uri: notifier)
    first = await coordinator.propose(action="set_priority", work_item_id=item.id, value=4, reason="Urgent.")
    card, = coordinator.cards()
    assert card.ask_id == first["change_ask_id"] and [row.selected for row in card.changes] == [False]
    second = await coordinator.propose(action="set_kind", work_item_id=item.id, value="debug", reason="It's a bug.")
    assert await coordinator.propose(action="set_kind", work_item_id=item.id, value="debug", reason="Again.") == second
    assert second == first
    card, = coordinator.cards()
    assert [(row.action, row.selected) for row in card.changes] == [("set_priority", False), ("set_kind", False)]
    assert card.summary == f"{COORDINATOR} proposes 2 changes to your work items"
    assert published == ["publish", "state_change"]
    assert len(opened(coordinator.scope)) == 1


async def test_a_card_opened_at_the_coordinators_end_outlives_it(coordinator):
    item = coordinator.item("Fix the login test")
    coordinator.turn(start=True)
    proposed = await coordinator.propose(action="set_priority", work_item_id=item.id, value=2, reason="Soon.")
    assert coordinator.cards() == []
    mcp.end(coordinator.scope, COORDINATOR)
    card, = coordinator.cards()
    assert card.ask_id == proposed["change_ask_id"] and card.state == "open"
    assert [row.selected for row in card.changes] == [True]
    # The turn's late end opens nothing more.
    coordinator.turn(start=False)
    assert len(opened(coordinator.scope)) == 1 and len(coordinator.cards()) == 1


async def test_only_the_coordinator_proposes_and_only_on_its_projects_work_items(coordinator, add_factory_project):
    item = coordinator.item("Fix the login test")
    build = mcp.agent_token(replace(coordinator.scope, flow_agent="build", work_item_id=item.id, harness="codex_engine",
                                    launch_mode=None), "build-1")
    refused = await mcp.call(coordinator.client, build, "work_item_propose", action="set_priority",
                             work_item_id=item.id, value=1, reason="Mine.")
    assert refused == "wrong_agent"
    elsewhere = create_work_item(db_uri=coordinator.scope.db_uri, owner_user_id=coordinator.scope.user_id,
                                 project_id=add_factory_project(name="beta"), item=WorkItemCreate(title="Other"))
    for other in (elsewhere.id, str(uuid4()), "not-an-id"):
        assert await coordinator.propose(action="set_priority", work_item_id=other, value=1, reason="Why.") == (
            "not_your_work_item")
        assert await coordinator.propose(action="combine", work_item_id=item.id, target_id=other, reason="Why.") == (
            "not_your_work_item")
    invalid = [
        {"action": "set_priority", "value": 5}, {"action": "set_priority", "value": "1"},
        {"action": "set_priority", "value": True}, {"action": "set_kind", "value": "bug"},
        {"action": "set_kind", "value": 1}, {"action": "split", "value": 1}, {"action": "split", "value": 11},
        {"action": "combine"}, {"action": "combine", "target_id": item.id}, {"action": "combine", "value": 2},
        {"action": "set_priority", "value": 1, "target_id": str(uuid4())}, {"action": "set_priority", "value": 1, "reason": ""},
        {"action": "set_priority", "value": 1, "reason": "   "}, {"action": "set_priority", "value": 1, "reason": "x" * 501},
        {"action": "merge"}, {"action": "set_priority", "value": 1, "extra": True},
    ]
    for arguments in invalid:
        answered = await coordinator.propose(**({"work_item_id": item.id, "reason": "Why."} | arguments))
        assert isinstance(answered, str) and answered.startswith("invalid_argument"), (arguments, answered)
    with read_transaction(db_uri=coordinator.scope.db_uri) as db:
        assert db.exec(select(AskRow).where(AskRow.kind == "work_item_change")).all() == []


async def test_a_card_holds_twenty_changes(coordinator):
    items = [coordinator.item(f"Item {number}") for number in range(21)]
    coordinator.turn(start=True)
    for item in items[:20]:
        assert isinstance(await coordinator.propose(action="set_priority", work_item_id=item.id, value=1, reason="Why."), dict)
    assert await coordinator.propose(action="set_priority", work_item_id=items[20].id, value=1, reason="Why.") == (
        "too_many_changes")
    # A change already on the full card still answers its id.
    assert isinstance(await coordinator.propose(action="set_priority", work_item_id=items[0].id, value=1, reason="Why."), dict)
    coordinator.turn(start=False)
    card, = coordinator.cards()
    assert len(card.changes) == 20


async def test_an_answer_needs_the_windows_proof_and_its_owner(coordinator, window, monkeypatch):
    item = coordinator.item("Fix the login test")
    ask_id = (await coordinator.propose(action="set_priority", work_item_id=item.id, value=3, reason="Soon."))["change_ask_id"]
    for headers in (BEARER, {"Authorization": "Bearer " + coordinator.token}):
        denied = await answer(window, ask_id, True, headers=headers)
        assert denied.status_code == 403 and denied.headers["X-Cowork-Reason"] == "window_proof_required"
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "another-owner")
    assert (await answer(window, ask_id, True)).status_code == 404
    assert (await window.get("/api/v1/factory/state", headers=WINDOW)).json()["open_asks"] == []
    monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR)
    assert (await answer(window, ask_id, True, headers={**WINDOW, FACTORY_SIGNED_IN_HEADER: "0"})).status_code == 401
    assert coordinator.read(item).priority == 0
    card, = coordinator.cards()
    assert card.state == "open" and card.changes[0].outcome is None


async def test_apply_runs_only_the_ticked_rows_once(coordinator, window):
    item = coordinator.item("Fix the login test", kind="small_fix", priority=0)
    coordinator.turn(start=True)
    ask_id = (await coordinator.propose(action="set_priority", work_item_id=item.id, value=3, reason="Soon."))["change_ask_id"]
    await coordinator.propose(action="set_kind", work_item_id=item.id, value="debug", reason="It's a bug.")
    coordinator.turn(start=False)
    applied = await answer(window, ask_id, True, False)
    assert applied.status_code == 200, applied.text
    assert (applied.json()["ask_id"], applied.json()["state"]) == (ask_id, "answered")
    assert (coordinator.read(item).priority, coordinator.read(item).work_kind) == (3, "small_fix")
    rows = changes(coordinator.scope, ask_id)
    assert [(row["outcome"], row["refusal"], row["before"], row["undo"]) for row in rows] == [
        ("applied", None, 0, True), ("skipped", None, None, False),
    ]
    # A retried click finds the card answered and applies nothing twice.
    assert (await answer(window, ask_id, True, False)).status_code == 409
    journal = events_after(db_uri=coordinator.scope.db_uri, after=0)
    assert len([row for row in journal if row.kind == "work_item.changed" and row.work_item_id == item.id]) == 1
    closed, = [row for row in journal if row.kind == "ask.answered" and row.data["ask_id"] == ask_id]
    assert (closed.data["decision"], closed.data["answered_in"]) == ("apply", "inbox")
    assert coordinator.cards() == []


async def test_a_refused_row_never_stops_the_others(coordinator, window):
    fixed = coordinator.started("Ship the page", kind="feature")
    assert fixed.work_kind_fixed
    other = coordinator.item("Fix the login test")
    coordinator.turn(start=True)
    ask_id = (await coordinator.propose(action="set_kind", work_item_id=fixed.id, value="docs", reason="Docs."))["change_ask_id"]
    await coordinator.propose(action="set_priority", work_item_id=other.id, value=2, reason="Soon.")
    await coordinator.propose(action="combine", work_item_id=other.id, target_id=fixed.id, reason="Same fix.")
    await coordinator.propose(action="split", work_item_id=other.id, value=2, reason="Two parts.")
    await coordinator.propose(action="set_kind", work_item_id=other.id, value="pr_fix", reason="A PR fix.")
    coordinator.turn(start=False)
    assert (await answer(window, ask_id, True, True, True, True, True)).status_code == 200
    assert [(row["outcome"], row["refusal"]) for row in changes(coordinator.scope, ask_id)] == [
        ("refused", "work_kind_fixed"), ("applied", None), ("refused", "combine_unavailable"),
        ("refused", "split_unavailable"), ("refused", "work_kind_fixed"),
    ]
    assert (coordinator.read(fixed).work_kind, coordinator.read(other).priority) == ("feature", 2)
    assert coordinator.read(other).work_kind is None


async def test_a_start_work_pick_takes_the_change_and_is_fixed_at_once(coordinator, window):
    item = coordinator.started("Fix the login test", kind=None)
    with write_transaction(db_uri=coordinator.scope.db_uri) as db:
        set_agent_kind_pick(session=db, item=item, work_kind="small_fix")
    assert coordinator.read(item).work_kind_fixed is False
    ask_id = (await coordinator.propose(action="set_kind", work_item_id=item.id, value="debug", reason="A bug."))["change_ask_id"]
    assert (await answer(window, ask_id, True)).status_code == 200
    row, = changes(coordinator.scope, ask_id)
    assert (row["outcome"], row["before"], row["undo"]) == ("applied", "small_fix", False)
    assert (coordinator.read(item).work_kind, coordinator.read(item).work_kind_fixed) == ("debug", True)
    card, = coordinator.state().recent_change_cards
    assert card.undo_available == []


async def test_an_answer_to_the_card_before_it_gained_a_row_is_refused(coordinator, window):
    item = coordinator.item("Fix the login test")
    ask_id = (await coordinator.propose(action="set_priority", work_item_id=item.id, value=1, reason="Soon."))["change_ask_id"]
    await coordinator.propose(action="set_kind", work_item_id=item.id, value="debug", reason="A bug.")
    stale = await answer(window, ask_id, True)
    assert (stale.status_code, stale.json()) == (409, {"reason": "card_changed"})
    path = f"/api/v1/factory/asks/{ask_id}/answer"
    for bad in (
        {"items": []}, {"items": [{"index": 0, "apply": True}] * 2},
        {"items": [{"index": 0, "apply": True}, {"index": 2, "apply": True}]},
        {"items": [{"index": index, "apply": True} for index in range(3)]},
        {"items": [{"index": 0, "apply": "yes"}, {"index": 1, "apply": True}]},
        {"items": [{"index": 0, "apply": True, "decision": "save"}, {"index": 1, "apply": True}]},
        {"items": [{"index": 0, "apply": True}, {"index": 1, "apply": True}], "decision": "apply"},
        {"answers": []},
    ):
        assert (await window.post(path, headers=WINDOW, json=bad)).status_code == 422, bad
    assert coordinator.read(item).priority == 0
    assert (await answer(window, ask_id, True, True)).status_code == 200
    assert (coordinator.read(item).priority, coordinator.read(item).work_kind) == (1, "debug")


async def test_dismiss_applies_nothing(coordinator, window):
    item = coordinator.item("Fix the login test")
    coordinator.turn(start=True)
    ask_id = (await coordinator.propose(action="set_priority", work_item_id=item.id, value=1, reason="Soon."))["change_ask_id"]
    await coordinator.propose(action="combine", work_item_id=item.id, target_id=coordinator.item("Other").id, reason="Same.")
    coordinator.turn(start=False)
    assert (await answer(window, ask_id, False, False)).status_code == 200
    assert [row["outcome"] for row in changes(coordinator.scope, ask_id)] == ["skipped", "skipped"]
    assert coordinator.read(item).priority == 0
    closed, = [row for row in events_after(db_uri=coordinator.scope.db_uri, after=0) if row.kind == "ask.answered"]
    assert closed.data["decision"] == "dismiss"
    # A card that changed nothing leaves no row to undo, so the recent cards skip it.
    assert coordinator.state().recent_change_cards == []


async def test_undo_sends_the_earlier_value_through_the_patch(coordinator, window):
    draft = coordinator.item("Write the guide", kind="docs", priority=1)
    no_kind = coordinator.item("Look into it")
    coordinator.turn(start=True)
    ask_id = (await coordinator.propose(action="set_priority", work_item_id=draft.id, value=4, reason="Now."))["change_ask_id"]
    await coordinator.propose(action="set_kind", work_item_id=draft.id, value="feature", reason="It adds a page.")
    await coordinator.propose(action="set_kind", work_item_id=no_kind.id, value="debug", reason="A bug.")
    coordinator.turn(start=False)
    assert (await answer(window, ask_id, True, True, True)).status_code == 200
    rows = changes(coordinator.scope, ask_id)
    assert [(row["before"], row["undo"]) for row in rows] == [(1, True), ("docs", True), (None, True)]
    card, = coordinator.state().recent_change_cards
    assert card.ask_id == ask_id and card.undo_available == [0, 1, 2]
    assert [row.outcome for row in card.changes] == ["applied"] * 3
    item_path = f"{FACTORY_WORK_ITEMS_PATH}/{draft.id}"
    undone = await window.patch(item_path, headers=WINDOW, json={"priority": rows[0]["before"]})
    assert undone.status_code == 200 and undone.json()["priority"] == 1
    cleared = await window.patch(f"{FACTORY_WORK_ITEMS_PATH}/{no_kind.id}", headers=WINDOW, json={"work_kind": None})
    assert cleared.status_code == 200 and cleared.json()["work_kind"] is None
    card, = coordinator.state().recent_change_cards
    assert card.undo_available == [1]
    # The first start fixes the kind, so the Undo still offered now gets the PATCH's 409.
    start_work_item(db_uri=coordinator.scope.db_uri, owner_user_id=coordinator.scope.user_id, work_item_id=draft.id,
                    session_id="start-1", flow_step="start_work", launch_id="start-1", start_line="Read it")
    assert coordinator.read(draft).work_kind_fixed
    refused = await window.patch(item_path, headers=WINDOW, json={"work_kind": rows[1]["before"]})
    assert (refused.status_code, refused.json()) == (409, {"error": "work_kind_fixed"})
    assert coordinator.read(draft).work_kind == "feature"


async def test_recent_change_cards_keep_a_day_and_every_undo_still_open(coordinator, window):
    broker = get_ask_broker(db_uri=coordinator.scope.db_uri)
    items = [coordinator.item(f"Item {number}") for number in range(22)]
    asked = []
    for number, item in enumerate(items):
        ask_id = (await coordinator.propose(action="set_priority", work_item_id=item.id, value=2, reason="Why."))["change_ask_id"]
        broker.answer(ask_id=ask_id, body={"items": [{"index": 0, "apply": number != 0}]},
                      owner_for_mcp=lambda: coordinator.scope.user_id)
        asked.append(ask_id)
    cards = coordinator.state().recent_change_cards
    # The dismissed first card has no row to show; the rest list newest first, at most 20.
    assert [card.ask_id for card in cards] == asked[:1:-1]
    assert all(card.undo_available == [0] for card in cards)
    old = datetime.now(UTC) - timedelta(days=2)
    with write_transaction(db_uri=coordinator.scope.db_uri) as db:
        for ask_id in asked[1:]:
            row = db.get(AskRow, ask_id)
            row.answered_at = old
            db.add(row)
    # An older card stays while its Undo is open, and goes once the field moves on.
    for item in items[1:21]:
        assert (await window.patch(f"{FACTORY_WORK_ITEMS_PATH}/{item.id}", headers=WINDOW, json={"priority": 3})).status_code == 200
    assert [card.ask_id for card in coordinator.state().recent_change_cards] == [asked[21]]
    assert coordinator.state(owner="another-owner").recent_change_cards == []


async def test_a_message_that_joins_the_turn_keeps_its_one_card(coordinator):
    item = coordinator.item("Fix the login test")
    coordinator.turn(start=True)
    first = await coordinator.propose(action="set_priority", work_item_id=item.id, value=1, reason="It blocks the release.")
    coordinator.turn(start=True, opener="peer_message")
    second = await coordinator.propose(action="set_kind", work_item_id=item.id, value="docs", reason="It is a guide.")
    assert second["change_ask_id"] == first["change_ask_id"]
    coordinator.turn(start=False)
    card, = coordinator.cards()
    assert (card.ask_id, len(card.changes)) == (first["change_ask_id"], 2)
