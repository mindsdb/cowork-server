"""``GET /api/v1/factory/work-items/{work_item_id}/events``: a work item's
history, read from its stored events through the real app with the bearer
token on."""

import json
from datetime import UTC, datetime
from typing import get_args
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlmodel import col, select

from cowork.factory import event_stream, events as ev, work_item_events, write_path
from cowork.factory.contract import SESSION_EVENT_KINDS, WORK_ITEM_EVENTS_DEFAULT_LIMIT, WORK_ITEM_EVENTS_PATH
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, sse_frame, stream_position
from cowork.factory.models import STREAM_ROW_ID, FactoryEventRow, FactoryStreamState
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_item_events import WORK_ITEM_EVENTS_LEFT_OUT
from cowork.factory.work_items import create_work_item, join_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests._launch_handoff import TOKEN

OWNER = "owner"
OTHER_OWNER = "owner-2"
MEMBER = "s-member"


def _path(work_item_id: str) -> str:
    return WORK_ITEM_EVENTS_PATH.replace("{work_item_id}", work_item_id)


def _failed(*, db_uri: str, session_id: str, work_item_id: str | None = None, user_id: str = OWNER) -> int:
    """An agent's failure, stored as its hook stores one; its seq."""
    return append_event(db_uri=db_uri, event=ev.Failed(
        user_id=user_id, project_id="proj-1", session_id=session_id, work_item_id=work_item_id,
        harness="claude_code", source="hook", data=ev.FailedData(reason="crashed"),
    )).row.seq


def _stored(*, db_uri: str, kind: str, session_id: str | None, work_item_id: str | None, count: int = 1) -> int:
    """``count`` event rows of ``kind`` stored in one transaction as the
    writer stores one, but with no record writes, for the kinds whose
    producers need a whole agent; the last one's seq."""
    with write_transaction(db_uri=db_uri) as session:
        stream = session.get(FactoryStreamState, STREAM_ROW_ID)
        now = datetime.now(UTC)
        for _ in range(count):
            stream.last_seq += 1
            session.add(FactoryEventRow(
                seq=stream.last_seq, event_id=str(uuid4()), schema_version=1, kind=kind, at=now, received_at=now,
                user_id=OWNER, project_id="proj-1", session_id=session_id, work_item_id=work_item_id,
                harness="claude_code", source="hook", data={},
            ))
        session.add(stream)
        return stream.last_seq


def _frame_data(*, db_uri: str, seqs: list[int]) -> list[dict]:
    """The data of each event's frame on the stream, as the owner's window gets it."""
    epoch = stream_position(db_uri=db_uri).epoch
    with read_transaction(db_uri=db_uri) as session:
        rows = session.exec(
            select(FactoryEventRow).where(col(FactoryEventRow.seq).in_(seqs)).order_by(col(FactoryEventRow.seq))
        ).all()
        frames = [sse_frame(row=row, epoch=epoch, desktop_owner=OWNER) for row in rows]
    return [json.loads(frame.split("\ndata: ", 1)[1]) for frame in frames]


@pytest.fixture
def items(factory_home, factory_work_item_project, library_api) -> dict[str, str]:
    """The owner's work item with one member agent, the owner's other work
    item with its own member, and another account's work item."""
    def create(*, owner: str, title: str) -> str:
        return create_work_item(
            db_uri=factory_home.db_uri, owner_user_id=owner, project_id=factory_work_item_project,
            item=WorkItemCreate(title=title),
        ).id

    mine = create(owner=OWNER, title="Fix the login test")
    other = create(owner=OWNER, title="Another item")
    foreign = create(owner=OTHER_OWNER, title="Someone else's")
    join_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=mine, session_id=MEMBER)
    join_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=other, session_id="s-other")
    return {"mine": mine, "other": other, "foreign": foreign}


def _item_seqs(*, db_uri: str, work_item_id: str) -> list[int]:
    """The seqs of the store's events that name ``work_item_id``."""
    with read_transaction(db_uri=db_uri) as session:
        return list(session.exec(select(FactoryEventRow.seq).where(
            FactoryEventRow.work_item_id == work_item_id,
        ).order_by(col(FactoryEventRow.seq))).all())


def test_the_page_holds_the_items_events_and_its_member_agents_unnamed_ones_as_the_stream_frames_them(
    factory_home, library_api, items,
):
    db_uri = factory_home.db_uri
    created_and_joined = _item_seqs(db_uri=db_uri, work_item_id=items["mine"])
    member_failure = _failed(db_uri=db_uri, session_id=MEMBER)
    named_failure = _failed(db_uri=db_uri, session_id="s-elsewhere", work_item_id=items["mine"])
    # A member agent's event that names another work item is that item's.
    _failed(db_uri=db_uri, session_id=MEMBER, work_item_id=items["other"])
    _failed(db_uri=db_uri, session_id="s-other")
    _failed(db_uri=db_uri, session_id="s-loose")
    # Another account's event never shows, even when it names the work item.
    _failed(db_uri=db_uri, session_id=MEMBER, work_item_id=items["mine"], user_id=OTHER_OWNER)
    for kind in WORK_ITEM_EVENTS_LEFT_OUT:
        _stored(db_uri=db_uri, kind=kind, session_id=MEMBER, work_item_id=None)
        _stored(db_uri=db_uri, kind=kind, session_id=MEMBER, work_item_id=items["mine"])
    report = _stored(db_uri=db_uri, kind="report.written", session_id=MEMBER, work_item_id=None)
    # A move of a text send's record to a member agent counts, since an agent's Chat read never serves it.
    record_moved = _stored(db_uri=db_uri, kind="send_record.changed", session_id=MEMBER, work_item_id=None)

    response = library_api.get(_path(items["mine"]))

    assert response.status_code == 200, response.text
    body = response.json()
    expected = [*created_and_joined, member_failure, named_failure, report, record_moved]
    assert [item["seq"] for item in body["items"]] == expected
    assert [item["kind"] for item in body["items"]] == [
        "work_item.created", "work_item.changed", "failed", "failed", "report.written", "send_record.changed",
    ]
    assert body["items"] == _frame_data(db_uri=db_uri, seqs=expected)
    position = stream_position(db_uri=db_uri)
    assert (body["as_of_seq"], body["epoch"], body["more"]) == (position.last_seq, position.epoch, False)


def test_the_left_out_kinds_are_the_usage_and_chat_kinds_of_the_event_union():
    kinds = {get_args(model.model_fields["kind"].annotation)[0] for model in get_args(get_args(ev.FactoryEvent)[0])}
    assert set(WORK_ITEM_EVENTS_LEFT_OUT) <= kinds
    # The chat kinds left out are exactly the ones an agent's Chat reads by its session.
    assert WORK_ITEM_EVENTS_LEFT_OUT == ("usage.request", *SESSION_EVENT_KINDS)
    assert set(WORK_ITEM_EVENTS_LEFT_OUT) == {
        "usage.request", "turn.started", "turn.ended", "tool.used", "compacted", "conversation.started",
    }


def test_pages_follow_after_and_limit_and_say_when_more_follow(factory_home, library_api, items):
    db_uri = factory_home.db_uri
    seqs = _item_seqs(db_uri=db_uri, work_item_id=items["mine"])
    seqs += [_failed(db_uri=db_uri, session_id=MEMBER) for _ in range(3)]
    # Events of other items between and after the page's events take no room on a page.
    _failed(db_uri=db_uri, session_id="s-other")
    assert len(seqs) == 5

    pages = []
    after = 0
    while True:
        response = library_api.get(_path(items["mine"]), params={"after": after, "limit": 2})
        assert response.status_code == 200, response.text
        pages.append(response.json())
        if not pages[-1]["more"]:
            break
        after = pages[-1]["items"][-1]["seq"]

    assert [[item["seq"] for item in page["items"]] for page in pages] == [seqs[0:2], seqs[2:4], seqs[4:]]
    assert [page["more"] for page in pages] == [True, True, False]
    position = stream_position(db_uri=db_uri)
    assert {(page["as_of_seq"], page["epoch"]) for page in pages} == {(position.last_seq, position.epoch)}
    # A page that ends exactly on the item's last event says no more follow.
    exact = library_api.get(_path(items["mine"]), params={"after": seqs[2], "limit": 2}).json()
    assert ([item["seq"] for item in exact["items"]], exact["more"]) == (seqs[3:], False)
    # From the newest event, the page is empty and still names the stream's position.
    newest = library_api.get(_path(items["mine"]), params={"after": position.last_seq}).json()
    assert newest == {"items": [], "as_of_seq": position.last_seq, "epoch": position.epoch, "more": False}


def test_a_page_stops_before_the_item_that_would_pass_its_byte_cap(factory_home, library_api, items, monkeypatch):
    """The page caps its JSON as an agent's page does (``event_stream.page_frames``), and the route builds that
    JSON on a worker thread and answers it as it is."""
    db_uri = factory_home.db_uri
    seqs = _item_seqs(db_uri=db_uri, work_item_id=items["mine"])
    seqs += [_failed(db_uri=db_uri, session_id=MEMBER) for _ in range(2)]
    whole = work_item_events.read_work_item_events(
        db_uri=db_uri, owner_user_id=OWNER, work_item_id=items["mine"], after=0, limit=10, epoch=None,
    )
    assert [item.seq for item in whole.items] == seqs
    first, second = (len(item.model_dump_json().encode()) for item in whole.items[:2])

    monkeypatch.setattr(event_stream, "SESSION_EVENTS_PAGE_BYTES", first + second)
    response = library_api.get(_path(items["mine"]))
    assert response.headers["content-type"] == "application/json"
    assert ([item["seq"] for item in response.json()["items"]], response.json()["more"]) == (seqs[:2], True)

    monkeypatch.setattr(event_stream, "SESSION_EVENTS_PAGE_BYTES", first + second - 1)
    page = library_api.get(_path(items["mine"])).json()
    assert ([item["seq"] for item in page["items"]], page["more"]) == (seqs[:1], True)

    # A cap below one item still serves one item a page, so the reader moves on.
    monkeypatch.setattr(event_stream, "SESSION_EVENTS_PAGE_BYTES", 1)
    pages, after = [], 0
    while not pages or pages[-1]["more"]:
        pages.append(library_api.get(_path(items["mine"]), params={"after": after}).json())
        after = pages[-1]["items"][-1]["seq"]
    assert [[item["seq"] for item in page["items"]] for page in pages] == [[seq] for seq in seqs]


def test_the_routes_answer_keeps_the_page_model_in_its_openapi_shape(library_api):
    responses = library_api.get("/openapi.json").json()["paths"][WORK_ITEM_EVENTS_PATH]["get"]["responses"]

    assert responses["200"]["content"]["application/json"]["schema"] == {
        "$ref": "#/components/schemas/WorkItemEventsPage",
    }


def test_a_page_read_with_no_limit_holds_the_default_limit_of_events(factory_home, library_api, items):
    db_uri = factory_home.db_uri
    seqs = _item_seqs(db_uri=db_uri, work_item_id=items["mine"])
    last = _stored(db_uri=db_uri, kind="failed", session_id=MEMBER, work_item_id=None,
                   count=WORK_ITEM_EVENTS_DEFAULT_LIMIT + 1 - len(seqs))

    first = library_api.get(_path(items["mine"])).json()
    rest = library_api.get(_path(items["mine"]), params={"after": first["items"][-1]["seq"]}).json()

    assert WORK_ITEM_EVENTS_DEFAULT_LIMIT == 200
    assert (len(first["items"]), first["more"]) == (200, True)
    assert ([item["seq"] for item in rest["items"]], rest["more"]) == ([last], False)


def test_the_page_and_its_position_come_from_one_snapshot_while_a_write_commits(
    factory_home, library_api, items, monkeypatch,
):
    """An event of the item that commits after the read took the stream's
    position stays out of the page, so the stream from ``as_of_seq`` serves
    it once. A page read in a second transaction would hold it twice."""
    db_uri = factory_home.db_uri
    late: list[int] = []
    read_position = work_item_events.read_stream_position

    def position_then_a_write(*, session):
        position = read_position(session=session)
        late.append(_failed(db_uri=db_uri, session_id=MEMBER))
        return position

    monkeypatch.setattr(work_item_events, "read_stream_position", position_then_a_write)
    before = stream_position(db_uri=db_uri)

    body = library_api.get(_path(items["mine"])).json()

    assert body["as_of_seq"] == before.last_seq
    assert late[0] > body["as_of_seq"]
    assert [item["seq"] for item in body["items"]] == _item_seqs(db_uri=db_uri, work_item_id=items["mine"])
    assert late[0] not in [item["seq"] for item in body["items"]]
    assert stream_position(db_uri=db_uri).last_seq == late[0]


def test_the_page_answers_from_its_epoch_and_refuses_another_epoch_or_a_cursor_past_the_newest_event(
    factory_home, library_api, items,
):
    position = stream_position(db_uri=factory_home.db_uri)

    same = library_api.get(_path(items["mine"]), params={"epoch": position.epoch})
    foreign_epoch = library_api.get(_path(items["mine"]), params={"epoch": position.epoch + 1})
    past = library_api.get(_path(items["mine"]), params={"after": position.last_seq + 1})

    assert same.status_code == 200 and same.json()["epoch"] == position.epoch
    assert (foreign_epoch.status_code, foreign_epoch.json()) == (409, {"detail": "cursor_stale"})
    assert (past.status_code, past.json()) == (409, {"detail": "cursor_stale"})


@pytest.mark.parametrize("which", ["unknown", "not-a-uuid", "foreign"])
def test_an_unknown_or_another_accounts_work_item_is_not_found(library_api, items, which):
    work_item_id = {"unknown": str(uuid4()), "not-a-uuid": "wi_12", "foreign": items["foreign"]}[which]

    response = library_api.get(_path(work_item_id))

    assert (response.status_code, response.json()) == (404, {"detail": "work_item_not_found"})


def test_a_foreign_work_item_is_not_found_before_its_cursor_is_judged(factory_home, library_api, items):
    position = stream_position(db_uri=factory_home.db_uri)

    response = library_api.get(_path(items["foreign"]), params={"epoch": position.epoch + 1})

    assert (response.status_code, response.json()) == (404, {"detail": "work_item_not_found"})


@pytest.mark.parametrize("owner", [None, ""], ids=["outside-the-desktop", "signed-out"])
def test_no_signed_in_owner_gets_401(library_api, items, monkeypatch, owner):
    if owner is None:
        monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR)
    else:
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, owner)

    response = library_api.get(_path(items["mine"]))

    assert (response.status_code, response.json()) == (401, {"detail": "signed_in_account_required"})


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": 501}, {"after": -1}, {"epoch": "later"}])
def test_a_query_outside_its_bounds_is_refused(library_api, items, params):
    assert library_api.get(_path(items["mine"]), params=params).status_code == 422


def test_a_sidecar_started_again_on_the_same_store_serves_the_same_history(factory_home, library_api, items):
    from cowork.server import create_app

    db_uri = factory_home.db_uri
    _failed(db_uri=db_uri, session_id=MEMBER)
    _failed(db_uri=db_uri, session_id="s-elsewhere", work_item_id=items["mine"])
    before = library_api.get(_path(items["mine"]))
    assert before.status_code == 200 and len(before.json()["items"]) == 4
    library_api.close()
    write_path.dispose_engines()

    restarted = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    restarted.headers["Authorization"] = f"Bearer {TOKEN}"
    try:
        after = restarted.get(_path(items["mine"]))
    finally:
        restarted.close()

    assert (after.status_code, after.json()) == (200, before.json())
