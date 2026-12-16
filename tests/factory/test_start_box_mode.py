"""The Start box's Mode pill: the first Start sets the work item's mode before its go, and only the window sets it."""

from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER, FACTORY_WORK_ITEMS_PATH
from cowork.factory.models import AskRow
from cowork.factory.write_path import read_transaction
from tests.factory import test_start_box
from tests.factory.test_launch_go import BEARER
from tests.factory.test_start_box import START, _todo, _work_item_rows
from tests.factory.test_work_item_mode import _mode, _mode_changes, _set_at

api = test_start_box.api
body = test_start_box.body


async def _start(client, body, *, work_kind: str, mode: str | None, **fields) -> dict:
    """The Start box's click for a new work item of ``work_kind`` with the Mode pill on ``mode``, or with no mode
    where ``mode`` is None."""
    request = {**body, "request_id": str(uuid4()), "work_kind": work_kind, **fields}
    if mode is not None:
        request["mode"] = mode
    posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
    assert posted.status_code == 201, posted.text
    return posted.json()


def _asks(home) -> list[str]:
    with read_transaction(db_uri=home.db_uri) as db:
        return list(db.exec(select(AskRow.ask_id)).all())


def _proposal(home, ask_id: str) -> AskRow:
    with read_transaction(db_uri=home.db_uri) as db:
        row = db.get(AskRow, ask_id)
        assert row is not None
        db.expunge(row)
        return row


#: Each row: the kind, whose shipped row starts Small fix in Manual and Docs in Auto, the mode the pill
#: shows at the click, and the mode change the click records before its go, or None where the pill shows the
#: kind's own mode.
PICKED_MODES = [
    ("Auto on a Manual kind", "small_fix", "auto", {"old": "manual", "new": "auto"}),
    ("Manual on an Auto kind", "docs", "manual", {"old": "auto", "new": "manual"}),
    ("the kind's own Auto", "docs", "auto", None),
    ("the kind's own Manual", "small_fix", "manual", None),
]


@pytest.mark.parametrize(("case", "work_kind", "mode", "change"), PICKED_MODES, ids=[row[0] for row in PICKED_MODES])
async def test_the_first_start_sets_the_picked_mode_before_its_go(api, body, factory_home, case, work_kind, mode, change):
    async with api as client:
        receipt = await _start(client, body, work_kind=work_kind, mode=mode)
    item_id = receipt["id"]
    proposal = _proposal(factory_home, receipt["proposal_ask_id"])
    assert _mode(factory_home, item_id) == mode
    # The go runs in the picked mode, which the work item held before the click recorded it.
    assert proposal.go_pick is not None and proposal.go_pick["mode"] == mode
    changes = _mode_changes(factory_home, item_id)
    if change is None:
        # The kind's own mode is the work item's first mode, which is no change of mode.
        assert (changes, _set_at(factory_home, item_id)) == ([], 0)
        return
    (seq, recorded), = changes
    assert recorded == change
    # The change comes before the first agent's proposal opens and before the click's go answers it, so Auto
    # reads the work item's mode as set from that change on (auto_mode._mode_set_at).
    assert seq < proposal.opened_seq < receipt["last_seq"]
    assert _set_at(factory_home, item_id) == seq


async def test_a_start_with_no_mode_keeps_the_kinds_mode(api, body, factory_home):
    async with api as client:
        manual = await _start(client, body, work_kind="small_fix", mode=None)
        auto = await _start(client, body, work_kind="docs", mode=None)
    assert (_mode(factory_home, manual["id"]), _mode(factory_home, auto["id"])) == ("manual", "auto")
    assert _mode_changes(factory_home, manual["id"]) == _mode_changes(factory_home, auto["id"]) == []


async def test_a_todos_start_sets_the_picked_mode_before_its_go(api, body, factory_home):
    async with api as client:
        todo = await _todo(client, body["project_id"], note="Look at the retry.")
        receipt = await _start(client, body, work_kind="small_fix", mode="auto", work_item_id=todo["id"])
    assert receipt["id"] == todo["id"]
    proposal = _proposal(factory_home, receipt["proposal_ask_id"])
    assert (_mode(factory_home, todo["id"]), proposal.go_pick["mode"]) == ("auto", "auto")
    (seq, recorded), = _mode_changes(factory_home, todo["id"])
    assert recorded == {"old": "manual", "new": "auto"}
    assert seq < proposal.opened_seq < receipt["last_seq"]


async def test_auto_needs_the_window_proof_and_creates_nothing_without_it(api, body, factory_home):
    """An agent holds the bearer token and nothing else, so it can't start a work item in Auto, or in any mode."""
    request = {**body, "work_kind": "small_fix", "mode": "auto"}
    async with api as client:
        refused = await client.post(FACTORY_WORK_ITEMS_PATH, headers={**BEARER, FACTORY_SIGNED_IN_HEADER: "1"}, json=request)
    assert (refused.status_code, refused.headers["X-Cowork-Reason"]) == (403, "window_proof_required")
    assert (_work_item_rows(factory_home), _asks(factory_home)) == ([], [])


@pytest.mark.parametrize("bad", ["on", "Auto", True, 1])
async def test_the_mode_takes_only_manual_or_auto(api, body, factory_home, bad):
    async with api as client:
        refused = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "mode": bad})
    assert refused.status_code == 422, refused.text
    assert _work_item_rows(factory_home) == []


async def test_a_replay_keeps_its_mode_and_another_mode_is_a_conflict(api, body, factory_home):
    request = {**body, "work_kind": "small_fix", "mode": "auto"}
    async with api as client:
        first = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
        replay = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
        changed = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**request, "mode": "manual"})
        dropped = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, "work_kind": "small_fix"})
    assert (first.status_code, replay.status_code, replay.json()) == (201, 201, first.json())
    assert (changed.status_code, changed.json()) == (409, {"reason": "start_request_conflict"})
    assert (dropped.status_code, dropped.json()) == (409, {"reason": "start_request_conflict"})
    item_id = first.json()["id"]
    assert _mode(factory_home, item_id) == "auto"
    assert [recorded for _, recorded in _mode_changes(factory_home, item_id)] == [{"old": "manual", "new": "auto"}]
