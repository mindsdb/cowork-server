"""A work item's mode: the mode a new one starts in, the switch on its page, and a start that leaves it alone."""

from uuid import uuid4

import pytest
from sqlmodel import delete

from cowork.factory.auto_mode import _mode_set_at
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH
from cowork.factory.event_stream import events_after
from cowork.factory.models import KindOfWorkRow
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_start_box
from tests.factory.test_auto_mode import _opened_on, _set_mode, _sign_off_ask
from tests.factory.test_handoff_answers import _answer, _next_gates
from tests.factory.test_launch_go import BEARER, OWNER, check
from tests.factory.test_start_box import START
from tests.factory.test_suggested_picks import put_work_settings, work_settings_store  # noqa: F401 - the fixture.

api = test_start_box.api
body = test_start_box.body


async def _post_start(client, body, work_kind: str | None) -> dict:
    """The Start box's click for a new work item of ``work_kind``, its first agent not launched yet."""
    posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                               json={**body, "request_id": str(uuid4()), "work_kind": work_kind})
    assert posted.status_code == 201, posted.text
    return posted.json()


def _mode(home, item_id: str) -> str:
    return get_work_item(db_uri=home.db_uri, owner_user_id=OWNER, work_item_id=item_id).mode


def _mode_changes(home, item_id: str) -> list[tuple[int, dict]]:
    return [(event.seq, event.data["mode"]) for event in events_after(db_uri=home.db_uri, after=0)
            if event.kind == "work_item.changed" and event.work_item_id == item_id and "mode" in event.data]


def _set_at(home, item_id: str) -> int:
    item = get_work_item(db_uri=home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
    with read_transaction(db_uri=home.db_uri) as db:
        return _mode_set_at(session=db, item=item)


def _remove_kind_row(home, work_kind: str) -> None:
    with write_transaction(db_uri=home.db_uri) as db:
        db.exec(delete(KindOfWorkRow).where(KindOfWorkRow.owner_user_id == OWNER, KindOfWorkRow.work_kind == work_kind))


#: Each row: the kind of the new work item, "Mode for new work items" (None for nothing stored), whether the
#: user removed the kind's row first, and the mode the work item starts in. The shipped Docs row starts in Auto
#: and Small fix's in Manual; a work item with no kind, or whose kind has no row, starts in the setting.
NEW_ITEM_CASES = [
    ("no kind, nothing stored", None, None, False, "manual"),
    ("no kind, the setting Manual", None, "manual", False, "manual"),
    ("no kind, the setting Auto", None, "auto", False, "auto"),
    ("a kind whose row says Auto over the setting Manual", "docs", "manual", False, "auto"),
    ("a kind whose row says Manual over the setting Auto", "small_fix", "auto", False, "manual"),
    ("a kind whose row the user removed takes the setting Auto", "small_fix", "auto", True, "auto"),
    ("a kind whose row the user removed takes the setting Manual", "docs", "manual", True, "manual"),
]


@pytest.mark.parametrize(("case", "work_kind", "setting", "removed", "starts_in"), NEW_ITEM_CASES,
                         ids=[case[0] for case in NEW_ITEM_CASES])
async def test_a_new_work_item_starts_in_its_kinds_mode_or_the_setting(
    api, body, factory_home, work_settings_store, case, work_kind, setting, removed, starts_in,
):
    async with api as client:
        if setting is not None:
            await put_work_settings(client, new_work_item_mode=setting)
        if removed:
            _remove_kind_row(factory_home, work_kind)
        receipt = await _post_start(client, body, work_kind)
    assert _mode(factory_home, receipt["id"]) == starts_in
    # A work item's first mode is no change of mode.
    assert _mode_changes(factory_home, receipt["id"]) == []
    assert _set_at(factory_home, receipt["id"]) == 0


async def test_the_switch_needs_the_window_takes_only_a_mode_and_records_each_change(api, body, factory_home):
    async with api as client:
        item_id = (await _post_start(client, body, "general"))["id"]
        path = f"{FACTORY_WORK_ITEMS_PATH}/{item_id}"
        unproved = await client.patch(path, headers=BEARER, json={"mode": "auto"})
        assert unproved.status_code == 403
        for bad in ("on", "Auto", None, True):
            assert (await client.patch(path, headers=START, json={"mode": bad})).status_code == 422, bad
        assert (_mode(factory_home, item_id), _mode_changes(factory_home, item_id)) == ("manual", [])

        # A change of anything else is no change of mode.
        retitled = await client.patch(path, headers=START, json={"title": "Another title"})
        assert retitled.status_code == 200, retitled.text
        assert _set_at(factory_home, item_id) == 0

        await _set_mode(client, item_id, "auto")
        assert _mode(factory_home, item_id) == "auto"
        to_auto, = _mode_changes(factory_home, item_id)
        assert to_auto[1] == {"old": "manual", "new": "auto"}
        assert _set_at(factory_home, item_id) == to_auto[0]

        # The same mode again writes no event.
        last = events_after(db_uri=factory_home.db_uri, after=0)[-1].seq
        await _set_mode(client, item_id, "auto")
        assert [event.seq for event in events_after(db_uri=factory_home.db_uri, after=last)] == []

        await _set_mode(client, item_id, "manual")
        _, to_manual = _mode_changes(factory_home, item_id)
        assert to_manual[1] == {"old": "auto", "new": "manual"}
        assert _set_at(factory_home, item_id) == to_manual[0] > to_auto[0]


def _launched_mode(home, session_id: str) -> str:
    launching, = [event for event in events_after(db_uri=home.db_uri, after=0)
                  if event.kind == "session.launching" and event.session_id == session_id]
    return launching.data["mode"]


@pytest.mark.parametrize("mode", ["manual", "auto"])
async def test_a_start_never_changes_the_work_items_mode(api, body, factory_home, mode):
    # The General row starts its agents on Anton. Without it, Answer's ask opens on Claude Code, whose two paths
    # the pick below switches between.
    _remove_kind_row(factory_home, "general")
    async with api as client:
        receipt = await _post_start(client, body, "general")
        item_id = receipt["id"]
        if mode == "auto":
            await _set_mode(client, item_id, "auto")
        before = _mode_changes(factory_home, item_id)
        first = str(uuid4())
        assert (await check(client, session_id=first, ask_id=receipt["proposal_ask_id"])).status_code == 200
        assert _mode(factory_home, item_id) == mode

        sign_off = _sign_off_ask(factory_home, item_id, first)
        assert (await _answer(client, sign_off, "sign_off")).status_code == 200
        card, = _next_gates(factory_home.db_uri, item_id)
        # Any pick: another effort and the other Claude path than the ask opened on.
        opened = _opened_on(card)
        other_path = "mindshub" if opened["launch_mode"] != "mindshub" else "own_login"
        pick = {**opened, "effort": "low", "launch_mode": other_path}
        started = await _answer(client, card, "start", pick=pick)
        assert started.status_code == 200, started.text
        second = str(uuid4())
        launched = await check(client, session_id=second, ask_id=card.ask_id, expected_opened_seq=card.opened_seq)
        assert launched.status_code == 200, launched.text
    assert (_mode(factory_home, item_id), _launched_mode(factory_home, second)) == (mode, mode)
    assert _mode_changes(factory_home, item_id) == before
