"""The Start box's Mode pill: the first Start sets the work item's mode before its go, only the window sets it, the
pick stays for the project's next work item, and a Start with no pick refuses when the mode its pill showed isn't
the one its work item would start in."""

import logging
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import select

from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER, FACTORY_WORK_ITEMS_PATH, START_MODE_CHANGED
from cowork.factory.kind_of_work import starting_mode
from cowork.factory.kind_pick_contract import FACTORY_START_PREFILL_PATH
from cowork.factory.models import AskRow
from cowork.factory.project_modes import remembered_mode
from cowork.factory.work_settings import NEW_WORK_ITEM_MODE_SETTING
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.setting import Setting
from tests.factory import test_start_box
from tests.factory.test_launch_go import BEARER, OWNER
from tests.factory.test_start_box import START, _todo, _work_item_rows
from tests.factory.test_suggested_picks import put_work_settings, work_settings_store  # noqa: F401 - the fixture.
from tests.factory.test_work_item_mode import _mode, _mode_changes, _set_at

api = test_start_box.api
body = test_start_box.body


def _request(body, *, work_kind: str | None, mode: str | None, **fields) -> dict:
    """The Start box's body for a new work item of ``work_kind``, or with no kind where it is None, with the Mode
    pill on ``mode``, or with no mode where ``mode`` is None."""
    request = {**body, "request_id": str(uuid4()), "work_kind": work_kind, **fields}
    if mode is not None:
        request["mode"] = mode
    return request


async def _start(client, body, *, work_kind: str | None, mode: str | None, **fields) -> dict:
    """The Start box's click, with the body ``_request`` builds."""
    posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                               json=_request(body, work_kind=work_kind, mode=mode, **fields))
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


async def _starts_in(client, body, *, project_id: str, work_kind: str | None) -> str:
    """The mode the Start box shows for a new work item of ``work_kind`` in the project, or with no kind where it is
    None."""
    params = {"project_id": project_id, "harness": "claude_code"}
    if work_kind is not None:
        params["work_kind"] = work_kind
    opened = await client.get(FACTORY_START_PREFILL_PATH, headers=START, params=params)
    assert opened.status_code == 200, opened.text
    return opened.json()["prefill"]["mode"]


async def test_the_projects_next_work_item_starts_in_its_last_picked_mode(api, body, factory_home, add_factory_project):
    """The Mode pill's pick stays for the project: its next work item starts in it, whatever its kind's row holds,
    and a start with no pick keeps it. Another project's work items still start in their kind's mode."""
    other = add_factory_project(name="beta")
    async with api as client:
        await _start(client, body, work_kind="small_fix", mode="auto")
        assert [await _starts_in(client, body, project_id=body["project_id"], work_kind=kind)
                for kind in ("small_fix", "general", "docs")] == ["auto", "auto", "auto"]
        assert await _starts_in(client, body, project_id=other, work_kind="small_fix") == "manual"
        unpicked = await _start(client, body, work_kind="general", mode=None)
        assert _mode(factory_home, unpicked["id"]) == "auto"
        assert _proposal(factory_home, unpicked["proposal_ask_id"]).go_pick["permission_mode"] == "auto"
        await _start(client, body, work_kind="docs", mode="manual")
        assert await _starts_in(client, body, project_id=body["project_id"], work_kind="docs") == "manual"
    assert _remembered(factory_home, body["project_id"]) == "manual"
    assert _remembered(factory_home, other) is None


async def test_a_start_with_no_pick_keeps_nothing_for_the_project(api, body, factory_home):
    async with api as client:
        await _start(client, body, work_kind="docs", mode=None)
        assert await _starts_in(client, body, project_id=body["project_id"], work_kind="small_fix") == "manual"
    assert _remembered(factory_home, body["project_id"]) is None


#: The ``--permission-mode`` each mode's go starts a Claude Code agent on ``PICK``'s model in.
PERMISSION_MODES = {"manual": "default", "auto": "auto"}


@pytest.mark.parametrize("work_kind", [None, "small_fix"])
@pytest.mark.parametrize(("setting", "pick"), [("auto", "manual"), ("manual", "auto")])
async def test_auto_for_new_work_items_wins_over_the_projects_last_pick_and_manual_leaves_it_to_the_pick(
    api, body, factory_home, add_factory_project, work_settings_store, setting, pick, work_kind,
):
    """With the person's mode for new work items on Auto, a pick of Manual counts for its own work item, and the
    project's next one starts in Auto again, whatever its kind's row holds. With it on Manual, the project's next
    work items start in its last pick. Another project with no pick starts in the setting."""
    other = add_factory_project(name="beta")
    async with api as client:
        await put_work_settings(client, new_work_item_mode=setting)
        before = await _start(client, body, work_kind=work_kind, mode=None)
        picked = await _start(client, body, work_kind=work_kind, mode=pick)
        after = await _start(client, body, work_kind=work_kind, mode=None)
        shown = [await _starts_in(client, body, project_id=project, work_kind=work_kind)
                 for project in (body["project_id"], other)]
    # Each case holds one Auto, in the setting or in the pick, and it decides the project's next work item.
    modes = [setting, pick, "auto"]
    items = (before, picked, after)
    assert [_mode(factory_home, item["id"]) for item in items] == modes
    assert [_proposal(factory_home, item["proposal_ask_id"]).go_pick["permission_mode"] for item in items] \
        == [PERMISSION_MODES[mode] for mode in modes]
    assert shown == ["auto", setting]
    # A pick made while the setting is Auto is for its own work item, so it can't come back once the setting is Manual.
    assert _remembered(factory_home, body["project_id"]) == (None if setting == "auto" else pick)


async def test_a_pick_under_auto_leaves_the_projects_earlier_pick_in_place(
    api, body, factory_home, work_settings_store,
):
    async with api as client:
        await _start(client, body, work_kind="docs", mode="auto")
        await put_work_settings(client, new_work_item_mode="auto")
        await _start(client, body, work_kind="docs", mode="manual")
        await put_work_settings(client, new_work_item_mode="manual")
        assert await _starts_in(client, body, project_id=body["project_id"], work_kind="small_fix") == "auto"
    assert _remembered(factory_home, body["project_id"]) == "auto"


async def test_a_start_goes_on_as_with_manual_when_the_settings_refuse_the_persons_mode(
    api, body, factory_home, caplog,
):
    """The value reads as Auto to a person, and the settings take only ``auto``, so it doesn't turn Auto on: a work
    item starts in its kind's mode, a pick still counts, and the project keeps that pick for its next one. The log
    names the error's type and not the value."""
    async with api as client:
        with write_transaction(db_uri=factory_home.db_uri) as db:
            db.add(Setting(key=NEW_WORK_ITEM_MODE_SETTING, value="Auto"))
        with caplog.at_level(logging.WARNING, logger="cowork.factory.work_settings"):
            docs = await _start(client, body, work_kind="docs", mode=None)
            small_fix = await _start(client, body, work_kind="small_fix", mode=None)
            picked = await _start(client, body, work_kind="small_fix", mode="auto")
            after = await _start(client, body, work_kind="small_fix", mode=None)
    assert [_mode(factory_home, item["id"]) for item in (docs, small_fix, picked, after)] == [
        "auto", "manual", "auto", "auto",
    ]
    assert _remembered(factory_home, body["project_id"]) == "auto"
    warned = [record for record in caplog.records if record.name == "cowork.factory.work_settings"]
    assert {(record.levelno, record.error_type) for record in warned} == {(logging.WARNING, "ValidationError")}
    assert not any("Auto" in record.getMessage() for record in warned)


def test_a_starting_mode_raises_when_the_database_cant_be_read(body, factory_home):
    """Only a value the settings refuse counts as Manual. A read the database fails still stops the start."""
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.exec(text("ALTER TABLE settings RENAME TO settings_moved"))
    with read_transaction(db_uri=factory_home.db_uri) as db, pytest.raises(SQLAlchemyError):
        starting_mode(session=db, owner=OWNER, project_id=body["project_id"], work_kind="small_fix")


async def test_a_start_whose_shown_mode_is_not_the_projects_mode_refuses_and_creates_nothing(api, body, factory_home):
    """A Start box that read the project's mode before another box's pick landed shows a mode its work item would
    not start in. Its Start with no pick refuses with the mode the work item would start in and writes nothing, so
    the box shows that mode before the person starts."""
    async with api as client:
        await _start(client, body, work_kind="small_fix", mode="auto")
        before = (_work_item_rows(factory_home), _asks(factory_home), _remembered(factory_home, body["project_id"]))
        refused = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                    json=_request(body, work_kind="small_fix", mode=None, shown_mode="manual"))
    assert (refused.status_code, refused.json()) == (409, {"reason": START_MODE_CHANGED, "mode": "auto"})
    assert (_work_item_rows(factory_home), _asks(factory_home), _remembered(factory_home, body["project_id"])) == before


#: Each row: the kind, whose shipped row starts Small fix in Manual and Docs in Auto, the Mode pill's pick or None,
#: the mode the pill showed or None, and the mode the work item starts in.
SHOWN_MODE_STARTS = [
    ("the shown mode is the kind's own Manual", "small_fix", None, "manual", "manual"),
    ("the shown mode is the kind's own Auto", "docs", None, "auto", "auto"),
    ("no shown mode starts in the kind's mode", "docs", None, None, "auto"),
    ("a pick starts in the pick, whatever mode it names as shown", "small_fix", "auto", "manual", "auto"),
]


@pytest.mark.parametrize(("case", "work_kind", "mode", "shown_mode", "starts_in"), SHOWN_MODE_STARTS,
                         ids=[row[0] for row in SHOWN_MODE_STARTS])
async def test_a_start_whose_shown_mode_matches_or_that_sends_a_pick_starts(
    api, body, factory_home, case, work_kind, mode, shown_mode, starts_in,
):
    shown = {} if shown_mode is None else {"shown_mode": shown_mode}
    async with api as client:
        receipt = await _start(client, body, work_kind=work_kind, mode=mode, **shown)
    assert _mode(factory_home, receipt["id"]) == starts_in
    assert _proposal(factory_home, receipt["proposal_ask_id"]).go_pick["permission_mode"] == PERMISSION_MODES[starts_in]
    # The project keeps only a pick, never the mode the pill showed.
    assert _remembered(factory_home, body["project_id"]) == mode


def _remembered(home, project_id: str) -> str | None:
    with read_transaction(db_uri=home.db_uri) as db:
        return remembered_mode(session=db, project_id=UUID(project_id))
