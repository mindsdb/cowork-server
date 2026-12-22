"""The go check of a go whose work item's Mode changed since the click: its card opens again, so the next click binds
what the Mode gives now. A Codex go starts alike in both Modes, and its card opens again all the same."""

from uuid import uuid4

import pytest

from cowork.factory import engine_launch
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH, GO_CHECK_PATH
from cowork.factory.go_records import GoPick
from cowork.factory.models import AskRow, FactoryWorkItemRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_item_contracts import WorkItemMode, WorkItemPatch
from cowork.factory.work_items import patch_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_engine_launch
from tests.factory.test_codex_tab_handoffs import api, body, parser_checkout  # noqa: F401
from tests.factory.test_handoff_answers import _branch_start, _gate, _only_card, _start_item
from tests.factory.test_handoff_engine_roles import ENGINE, prepare, start_engine
from tests.factory.test_launch_go import DESKTOP, OWNER
from tests.factory.test_start_box import PICK, START, check

local_engine = test_engine_launch.local_engine
CLAUDE = {**PICK, "harness": "claude_code", "launch_mode": "own_login"}
CODEX = {"harness": "codex_tab", "model": "gpt-5.5", "effort": "high", "ultracode": False}
#: The permission mode and Ask in the Inbox each Mode records for a Claude Code go on ``PICK``'s model.
PERMISSION = {"manual": ("default", True), "auto": ("auto", False)}


def switch(home, item_id: str, mode: WorkItemMode) -> None:
    patch_work_item(db_uri=home.db_uri, owner_user_id=OWNER, work_item_id=item_id, patch=WorkItemPatch(mode=mode))


async def go(client, ask_id: str):
    return await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
        "ask_id": ask_id, "session_id": str(uuid4()), "telemetry": "cowork", "harness_version": "2.1.351",
    })


async def codex_go(client, ask_id: str):
    return await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
        "ask_id": ask_id, "session_id": str(uuid4()), "telemetry": "cowork", "harness_version": "0.173.0",
        "harness": "codex_tab",
    })


def stored_pick(home, ask_id: str) -> GoPick:
    with read_transaction(db_uri=home.db_uri) as db:
        return GoPick.model_validate(db.get(AskRow, ask_id).go_pick)


async def clicked_build(client, body, home, *, mode: WorkItemMode, pick: dict = CLAUDE):  # noqa: F811
    """Build's hand-off card, clicked with ``pick`` while the work item held ``mode``."""
    item_id, _ = await _start_item(client, body, "feature")
    await _gate(client, item_id)
    card = _only_card(home)
    switch(home, item_id, mode)
    started = await _branch_start(client, card, pick=pick)
    assert started.status_code == 200, started.text
    return item_id, card


@pytest.mark.parametrize(("clicked_in", "now"), [("auto", "manual"), ("manual", "auto")])
async def test_a_switch_of_the_mode_after_the_click_reopens_the_card_for_a_click_in_the_new_mode(
    api, body, factory_home, parser_checkout, clicked_in, now,  # noqa: F811
):
    """The go recorded the permission mode its work item's Mode gave at the click. After a switch, the go check
    launches nothing and opens the card again, and the next click launches in the permission mode the new Mode
    gives."""
    async with api as client:
        item_id, card = await clicked_build(client, body, factory_home, mode=clicked_in)
        switch(factory_home, item_id, now)
        refused = await go(client, card.ask_id)
        assert (refused.status_code, refused.json()) == (409, {"detail": "go_changed"})
        reopened = _only_card(factory_home)
        assert (reopened.ask_id, reopened.state, reopened.launch_failure_reason) == (
            card.ask_id, "open", "work_item_mode_changed",
        )
        assert reopened.opened_seq > card.opened_seq
        again = await _branch_start(client, reopened, pick=CLAUDE)
        assert again.status_code == 200, again.text
        launched = await go(client, card.ask_id)
        assert launched.status_code == 200, launched.text
        assert (launched.json()["permission_mode"], launched.json()["ask_first"]) == PERMISSION[now]


@pytest.mark.parametrize("mode", ["auto", "manual"])
async def test_a_go_whose_mode_holds_launches_on_a_retry(api, body, factory_home, parser_checkout, mode):  # noqa: F811
    """A retried go check of a go whose work item still holds the Mode of its click launches in that Mode's
    permission mode, and a switch away and back before the check changes nothing."""
    async with api as client:
        item_id, card = await clicked_build(client, body, factory_home, mode=mode)
        other = "manual" if mode == "auto" else "auto"
        switch(factory_home, item_id, other)
        switch(factory_home, item_id, mode)
        launched = await go(client, card.ask_id)
        assert launched.status_code == 200, launched.text
        assert (launched.json()["permission_mode"], launched.json()["ask_first"]) == PERMISSION[mode]


async def test_the_start_boxs_go_reopens_after_a_switch_to_manual(api, body, factory_home):  # noqa: F811
    """The Start box's first Start in Auto recorded ``auto``. The person switched the work item to Manual on its page
    before the agent launched, so its card opens again."""
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "mode": "auto"})
        assert posted.status_code == 201, posted.text
        receipt = posted.json()
        switch(factory_home, receipt["id"], "manual")
        refused = await check(client, session_id=str(uuid4()), ask_id=receipt["proposal_ask_id"])
        assert (refused.status_code, refused.json()) == (409, {"detail": "go_changed"})
        reopened, = [card for card in read_factory_state(db_uri=factory_home.db_uri).open_asks
                     if card.ask_id == receipt["proposal_ask_id"]]
        assert (reopened.state, reopened.launch_failure_reason) == ("open", "work_item_mode_changed")


@pytest.mark.parametrize(("clicked_in", "now"), [("auto", "manual"), ("manual", "auto")])
async def test_a_codex_tabs_go_reopens_after_a_switch_though_both_modes_start_it_alike(
    api, body, factory_home, parser_checkout, clicked_in, now,  # noqa: F811
):
    """The person clicked under one Mode, so the switch asks them again, and the next click launches."""
    async with api as client:
        item_id, card = await clicked_build(client, body, factory_home, mode=clicked_in, pick=CODEX)
        switch(factory_home, item_id, now)
        refused = await codex_go(client, card.ask_id)
        assert (refused.status_code, refused.json()) == (409, {"detail": "go_changed"})
        reopened = _only_card(factory_home)
        assert (reopened.ask_id, reopened.state, reopened.launch_failure_reason) == (
            card.ask_id, "open", "work_item_mode_changed",
        )
        again = await _branch_start(client, reopened, pick=CODEX)
        assert again.status_code == 200, again.text
        launched = await codex_go(client, card.ask_id)
        assert launched.status_code == 200, launched.text
        assert (launched.json()["permission_mode"], launched.json()["ask_first"]) == (None, True)
    assert stored_pick(factory_home, card.ask_id).mode == now


@pytest.mark.parametrize("mode", ["auto", "manual"])
async def test_an_older_unused_codex_go_launches_with_ask_in_the_inbox_and_keeps_it(
    api, body, factory_home, parser_checkout, mode,  # noqa: F811
):
    """An older build recorded the go with Ask in the Inbox off. Its launch asks first, and the go stores that, which
    the tab's relaunch reads. The Mode went away and back before the check, which changes nothing."""
    async with api as client:
        item_id, card = await clicked_build(client, body, factory_home, mode=mode, pick=CODEX)
        older = stored_pick(factory_home, card.ask_id).model_copy(update={"ask_first": False})
        with write_transaction(db_uri=factory_home.db_uri) as db:
            db.get(AskRow, card.ask_id).go_pick = older.model_dump(mode="json")
        switch(factory_home, item_id, "manual" if mode == "auto" else "auto")
        switch(factory_home, item_id, mode)
        launched = await codex_go(client, card.ask_id)
        assert launched.status_code == 200, launched.text
        assert launched.json()["ask_first"] is True
    assert stored_pick(factory_home, card.ask_id) == older.model_copy(update={"ask_first": True})


@pytest.mark.parametrize(("clicked_in", "now"), [("auto", "manual"), ("manual", "auto")])
async def test_an_engine_go_reopens_after_a_switch_before_its_folders_and_task_are_prepared(
    api, body, factory_home, local_engine, parser_checkout, monkeypatch, clicked_in, now,  # noqa: F811
):
    """The engine's launch reads the Mode before it prepares anything, so a switched work item's go builds no task."""
    _, engine = local_engine
    prepared = []
    workspaces = engine_launch.engine_workspaces

    def counted(**fields):
        prepared.append(fields["session_id"])
        return workspaces(**fields)

    monkeypatch.setattr(engine_launch, "engine_workspaces", counted)
    async with api as client:
        item_id, card = await clicked_build(client, body, factory_home, mode=clicked_in, pick=ENGINE)
        session_id = str(uuid4())
        assert (await prepare(client, card, session_id)).status_code == 200
        switch(factory_home, item_id, now)
        refused = await start_engine(client, card, session_id)
        assert (refused.status_code, refused.json()) == (409, {"detail": "go_changed"})
        reopened = _only_card(factory_home)
        assert (reopened.ask_id, reopened.state, reopened.launch_failure_reason) == (
            card.ask_id, "open", "work_item_mode_changed",
        )
        assert prepared == [] and engine.configs == []


@pytest.mark.parametrize(("state", "refusal"), [
    ("dropped", "go_work_item_closed"),
    # Another first agent started the item, so this go never can.
    ("in_progress", "go_changed"),
])
async def test_an_engine_go_that_can_never_start_closes_its_ask_after_a_switch(
    api, body, factory_home, local_engine, state, refusal,  # noqa: F811
):
    """The person switched the Mode, and the work item closed or started without this go. A card opened again would
    offer an agent that can't start, so the go's ask closes with the refusal's own reason."""
    _, engine = local_engine
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "mode": "auto", "pick": ENGINE})
        assert posted.status_code == 201, posted.text
        receipt = posted.json()
        session_id = str(uuid4())
        await test_engine_launch._prepare(client=client, receipt=receipt, session_id=session_id)
        switch(factory_home, receipt["id"], "manual")
        with write_transaction(db_uri=factory_home.db_uri) as db:
            db.get(FactoryWorkItemRow, receipt["id"]).state = state
        refused = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
            "ask_id": receipt["proposal_ask_id"], "session_id": session_id, "telemetry": "cowork",
            "harness_version": None, "harness": "codex_engine",
        })
        assert (refused.status_code, refused.json()) == (409, {"detail": refusal})
    assert engine.configs == []
    with read_transaction(db_uri=factory_home.db_uri) as db:
        assert db.get(AskRow, receipt["proposal_ask_id"]).state == "withdrawn"
