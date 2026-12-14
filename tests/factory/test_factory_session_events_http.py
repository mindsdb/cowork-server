"""``GET /api/v1/factory/sessions/{session_id}/events`` on a real uvicorn
server with the bearer token on, as ``test_factory_event_stream_http.py``
runs the stream it pages ahead of.

Each agent comes from a launcher ``session.launching``, which makes the
Agents row the route checks the signed-in owner against. The bearer token's
own 401s are in ``test_factory_event_stream_http.py``, beside the other read
routes'.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import AsyncIterator, Callable
from contextlib import closing
from dataclasses import dataclass
from uuid import uuid4

import httpx
import pytest
import sqlalchemy as sa
from pydantic import TypeAdapter

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import event_stream
from cowork.factory import events as ev
from cowork.factory.contract import (
    SESSION_EVENT_KINDS,
    SESSION_EVENTS_DEFAULT_LIMIT,
    SESSION_EVENTS_MAX_LIMIT,
    SESSION_EVENTS_PATH,
)
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import (
    TOOL_OUTPUT_BYTES,
    StreamPosition,
    append_event,
    append_in_transaction,
    read_session_events,
    stream_position,
)
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.notifier import notifier_for
from cowork.factory.records import launch_pick
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.server import create_app
from tests.factory.test_factory_event_stream_http import _frames, _seqs, _take

TOKEN = "factory-session-events-test-token"
OWNER = "owner-1"
OTHER = "owner-2"


@dataclass(frozen=True)
class EventsServer:
    url: str
    db_uri: str
    project_id: str

    def client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self.url, headers={"Authorization": f"Bearer {TOKEN}"}, timeout=10, trust_env=False,
        )

    async def get(self, *, session_id: str, **params: int) -> httpx.Response:
        async with self.client() as client:
            return await client.get(SESSION_EVENTS_PATH.format(session_id=session_id), params=params)

    async def page(self, *, session_id: str, **params: int) -> dict:
        response = await self.get(session_id=session_id, **params)
        assert response.status_code == 200, response.text
        return response.json()

    async def seed[T](self, produce: Callable[[], T]) -> T:
        """Run ``produce`` on a worker thread, as a producer appends."""
        return await asyncio.to_thread(produce)

    def agent(self, *, user_id: str = OWNER) -> str:
        """A launched Claude Code agent of ``user_id``'s, with its Agents row."""
        session_id = str(uuid4())
        pick = ev.HarnessPick(harness="claude_code", model="opus", mode="manual", launch_mode="own_login")
        append_event(db_uri=self.db_uri, event=ev.SessionLaunching(
            user_id=user_id, project_id=self.project_id, session_id=session_id, harness="claude_code",
            source="launcher", data=ev.SessionLaunchingData(
                name="build-12", flow_agent="build", mode="manual", model="opus", launch_mode="own_login",
                launch=launch_pick(launched=pick), started_by="user",
            ),
        ))
        return session_id

    def append(self, *events: ev.FactoryEvent) -> list[int]:
        """Store ``events`` in one transaction, wake open streams, and answer their seqs."""
        with write_transaction(db_uri=self.db_uri) as session:
            seqs = [append_in_transaction(session=session, event=event).row.seq for event in events]
        notifier_for(db_uri=self.db_uri).publish()
        return seqs

    def envelope(self, *, session_id: str, user_id: str = OWNER) -> dict[str, str]:
        return {"user_id": user_id, "project_id": self.project_id, "session_id": session_id,
                "harness": "claude_code", "source": "hook"}

    def turn(self, *, session_id: str, prompt: str, user_id: str = OWNER) -> ev.TurnStarted:
        return ev.TurnStarted(**self.envelope(session_id=session_id, user_id=user_id),
                              data=ev.TurnStartedData(turn_index=1, opened_by="user", prompt=prompt))

    def chat(self, *, session_id: str, prompt: str = "Fix the login test", user_id: str = OWNER) -> list[ev.FactoryEvent]:
        """One turn's events: each kind the route serves, and a ``waiting.user`` it doesn't."""
        envelope = self.envelope(session_id=session_id, user_id=user_id)
        return [
            ev.ConversationStarted(**envelope, data=ev.ConversationStartedData(opened_by="startup")),
            self.turn(session_id=session_id, prompt=prompt, user_id=user_id),
            ev.ToolUsed(**envelope, data=ev.ToolUsedData(
                tool_name="Read", tool_use_id="read-1", success=True, input={"path": "login.py"}, output="ok",
            )),
            ev.WaitingUser(**envelope),
            ev.Compacted(**envelope, data=ev.CompactedData(trigger="auto")),
            ev.TurnEnded(**envelope, data=ev.TurnEndedData(turn_index=1, reason="stop", reply="Fixed.")),
        ]


@pytest.fixture
async def events_server(factory_home, factory_work_item_project, monkeypatch, loopback_server) -> AsyncIterator[EventsServer]:
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    async with loopback_server(create_app()) as url:
        yield EventsServer(url=url, db_uri=factory_home.db_uri, project_id=factory_work_item_project)


def _seqs_of(page: dict) -> list[int]:
    return [item["seq"] for item in page["items"]]


def test_the_session_event_kinds_are_kinds_the_stream_stores():
    kinds = set(TypeAdapter(ev.FactoryEvent).json_schema()["discriminator"]["mapping"])

    assert len(set(SESSION_EVENT_KINDS)) == len(SESSION_EVENT_KINDS)
    assert set(SESSION_EVENT_KINDS) <= kinds


async def test_a_page_holds_only_the_sessions_chat_events_in_seq_order(events_server):
    def seed() -> tuple[str, list[int]]:
        mine, other = events_server.agent(), events_server.agent()
        kept = []
        # The two agents' turns interleave, one event each in turn.
        for own, theirs in zip(events_server.chat(session_id=mine),
                               events_server.chat(session_id=other, prompt="Someone else's turn"), strict=True):
            (seq,) = events_server.append(own)
            events_server.append(theirs)
            if own.kind in SESSION_EVENT_KINDS:
                kept.append(seq)
        return mine, kept

    mine, kept = await events_server.seed(seed)
    page = await events_server.page(session_id=mine)

    assert _seqs_of(page) == kept == sorted(kept)
    assert [item["kind"] for item in page["items"]] == [
        "conversation.started", "turn.started", "tool.used", "compacted", "turn.ended",
    ]
    assert {item["session_id"] for item in page["items"]} == {mine}
    assert page["more"] is False


@pytest.mark.parametrize(("count", "sizes", "more"), [
    (7, [2, 2, 2, 1], [True, True, True, False]),
    # A last page that fills its limit still says no more follow, since the read takes one row past it.
    (6, [2, 2, 2], [True, True, False]),
], ids=["short-last-page", "full-last-page"])
async def test_pages_follow_after_until_more_is_false_and_then_the_stream_follows(events_server, count, sizes, more):
    def seed() -> tuple[str, list[int]]:
        session_id = events_server.agent()
        return session_id, events_server.append(*(
            events_server.turn(session_id=session_id, prompt=f"prompt {index}") for index in range(count)
        ))

    session_id, seqs = await events_server.seed(seed)
    pages, after = [], 0
    while not pages or pages[-1]["more"]:
        pages.append(await events_server.page(session_id=session_id, after=after, limit=2))
        after = pages[-1]["items"][-1]["seq"]

    assert [len(page["items"]) for page in pages] == sizes
    assert [page["more"] for page in pages] == more
    assert [seq for page in pages for seq in _seqs_of(page)] == seqs
    assert {(page["epoch"], page["as_of_seq"]) for page in pages} == {(pages[-1]["epoch"], seqs[-1])}

    async with events_server.client() as client:
        cursor = f"{pages[-1]['epoch']}:{pages[-1]['as_of_seq']}"
        async with client.stream("GET", f"/api/v1/factory/stream?after={cursor}") as response:
            (later,) = await events_server.seed(lambda: events_server.append(
                events_server.turn(session_id=session_id, prompt="after the pages"),
            ))
            (frame,) = await _take(_frames(response), count=1)
    assert _seqs([frame]) == [later]


async def test_as_of_seq_is_the_stores_last_seq_even_when_another_sessions_event_holds_it(events_server):
    def seed() -> tuple[str, int]:
        mine, other = events_server.agent(), events_server.agent()
        events_server.append(*events_server.chat(session_id=mine))
        (last,) = events_server.append(events_server.turn(session_id=other, prompt="newest"))
        return mine, last

    mine, last = await events_server.seed(seed)
    page = await events_server.page(session_id=mine)

    position = stream_position(db_uri=events_server.db_uri)
    assert page["as_of_seq"] == position.last_seq == last
    assert page["items"][-1]["seq"] < last
    assert page["epoch"] == position.epoch


async def test_an_after_at_or_past_the_end_answers_an_empty_last_page(events_server):
    def seed() -> tuple[str, int]:
        session_id = events_server.agent()
        return session_id, events_server.append(*events_server.chat(session_id=session_id))[-1]

    session_id, last = await events_server.seed(seed)
    for after in (last, last + 1, last + 1_000):
        page = await events_server.page(session_id=session_id, after=after)

        assert (page["items"], page["more"], page["as_of_seq"]) == ([], False, last)


@pytest.mark.parametrize("whose", ["another-owner", "no-agent"])
async def test_a_session_that_isnt_one_of_the_owners_agents_answers_404_with_no_events(events_server, whose):
    def seed() -> str:
        session_id = events_server.agent(user_id=OTHER) if whose == "another-owner" else str(uuid4())
        # The owner's own events on a session with no Agents row still serve nothing.
        user_id = OTHER if whose == "another-owner" else OWNER
        events_server.append(*events_server.chat(session_id=session_id, prompt="the private plan", user_id=user_id))
        return session_id

    session_id = await events_server.seed(seed)
    response = await events_server.get(session_id=session_id)

    assert response.status_code == 404
    assert response.json() == {"detail": "session_not_found"}
    assert "the private plan" not in response.text


async def test_a_signed_out_window_answers_401(events_server, monkeypatch):
    session_id = await events_server.seed(events_server.agent)
    await events_server.seed(lambda: events_server.append(*events_server.chat(session_id=session_id)))
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "")

    response = await events_server.get(session_id=session_id)

    assert response.status_code == 401
    assert response.json() == {"detail": "signed_in_account_required"}


async def test_a_stray_event_of_another_account_on_the_owners_session_never_shows(events_server):
    def seed() -> tuple[str, list[int]]:
        session_id = events_server.agent()
        first = events_server.append(events_server.turn(session_id=session_id, prompt="mine"))
        events_server.append(events_server.turn(session_id=session_id, prompt="a stray turn", user_id=OTHER))
        return session_id, first + events_server.append(events_server.turn(session_id=session_id, prompt="mine again"))

    session_id, mine = await events_server.seed(seed)
    response = await events_server.get(session_id=session_id)

    assert _seqs_of(response.json()) == mine
    assert "a stray turn" not in response.text


async def test_outside_the_desktop_every_event_of_the_session_serves(events_server, monkeypatch):
    """With no owner in the launch environment, the stream sends every event
    in full, and so does the route, for any session id."""
    monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR)
    session_id = str(uuid4())

    seqs = await events_server.seed(lambda: events_server.append(
        events_server.turn(session_id=session_id, prompt="mine"),
        events_server.turn(session_id=session_id, prompt="theirs", user_id=OTHER),
    ))
    page = await events_server.page(session_id=session_id)

    assert _seqs_of(page) == seqs


@pytest.mark.parametrize("owner", [OWNER, None], ids=["owner", "service"])
async def test_the_read_seeks_the_session_seq_index_in_seq_order(events_server, factory_home, owner):
    session_id = await events_server.seed(events_server.agent)
    with read_transaction(db_uri=events_server.db_uri) as session:
        engine = session.get_bind()
    statements = []

    def trace(_connection, _cursor, sql, parameters, _context, _many) -> None:
        if "FROM factory_events" in sql:
            statements.append((sql, parameters))

    sa.event.listen(engine, "before_cursor_execute", trace)
    try:
        read_session_events(db_uri=events_server.db_uri, session_id=session_id, owner=owner, after=0, limit=10)
    finally:
        sa.event.remove(engine, "before_cursor_execute", trace)

    ((sql, parameters),) = statements
    with closing(sqlite3.connect(factory_home.database)) as db:
        plan = [row[-1] for row in db.execute("EXPLAIN QUERY PLAN " + sql, parameters)]
    # No other index and no sort: the read walks the session's rows in seq order and stops one past the page.
    assert plan == ["SEARCH factory_events USING INDEX ix_factory_events_session_seq (session_id=? AND seq>? AND seq<?)"]


async def test_a_page_never_holds_an_event_past_the_as_of_seq_it_answers(events_server, monkeypatch):
    def seed() -> tuple[str, list[int]]:
        session_id = events_server.agent()
        return session_id, events_server.append(*(
            events_server.turn(session_id=session_id, prompt=f"prompt {index}") for index in range(3)
        ))

    session_id, seqs = await events_server.seed(seed)
    # A position read that trails the events read, as a read outside one snapshot would.
    trailing = StreamPosition(epoch=stream_position(db_uri=events_server.db_uri).epoch, last_seq=seqs[1])
    monkeypatch.setattr(event_stream, "read_stream_position", lambda *, session: trailing)

    page = await events_server.page(session_id=session_id)

    assert (_seqs_of(page), page["as_of_seq"], page["more"]) == (seqs[:2], seqs[1], False)


async def test_each_item_is_the_body_the_streams_frame_carries_for_the_event(events_server, factory_home):
    def seed() -> tuple[str, list[int]]:
        session_id = events_server.agent()
        envelope = events_server.envelope(session_id=session_id)
        seqs = events_server.append(
            events_server.turn(session_id=session_id, prompt="p" * 9_000),
            ev.ToolUsed(**envelope, data=ev.ToolUsedData(tool_name="Bash", success=True, input={}, output="界" * 3_500)),
            ev.TurnEnded(**envelope, data=ev.TurnEndedData(turn_index=1, reason="stop", reply="Done.")),
            events_server.turn(session_id=session_id, prompt="stored before the cut marks"),
        )
        # A row the append stored before it kept cut marks holds NULL.
        with closing(factory_home.connect()) as db:
            db.execute("UPDATE factory_events SET partial_fields = NULL WHERE seq = ?", (seqs[-1],))
            db.commit()
        return session_id, seqs

    session_id, seqs = await events_server.seed(seed)
    page = await events_server.page(session_id=session_id)
    async with events_server.client() as client:
        async with client.stream("GET", "/api/v1/factory/stream?after=0") as response:
            frames = await _take(_frames(response), count=stream_position(db_uri=events_server.db_uri).last_seq)

    bodies = {seq: json.loads(frame.data) for seq, frame in zip(_seqs(frames), frames, strict=True)}
    assert _seqs_of(page) == seqs
    assert page["items"] == [bodies[seq] for seq in seqs]
    assert [item.get("partial_fields", "no key") for item in page["items"]] == [
        ["prompt"], ["output"], [], "no key",
    ]


async def test_a_tool_output_is_marked_cut_only_past_its_byte_bound(events_server):
    def seed() -> tuple[str, list[int]]:
        session_id = events_server.agent()
        envelope = events_server.envelope(session_id=session_id)
        return session_id, events_server.append(*(
            ev.ToolUsed(**envelope, data=ev.ToolUsedData(
                tool_name="Bash", tool_use_id=f"bash-{size}", success=True, input={}, output="a" * size,
            ))
            for size in (TOOL_OUTPUT_BYTES, TOOL_OUTPUT_BYTES + 1)
        ))

    session_id, seqs = await events_server.seed(seed)
    page = await events_server.page(session_id=session_id)

    assert _seqs_of(page) == seqs
    assert [item["partial_fields"] for item in page["items"]] == [[], ["output"]]
    assert [len(item["data"]["output"]) for item in page["items"]] == [TOOL_OUTPUT_BYTES, TOOL_OUTPUT_BYTES]


async def test_a_page_stops_before_the_item_that_would_pass_its_byte_cap(events_server, monkeypatch):
    def seed() -> tuple[str, list[int]]:
        session_id = events_server.agent()
        return session_id, events_server.append(*(
            events_server.turn(session_id=session_id, prompt=f"prompt {index}") for index in range(4)
        ))

    session_id, seqs = await events_server.seed(seed)
    whole = read_session_events(db_uri=events_server.db_uri, session_id=session_id, owner=OWNER, after=0, limit=10)
    first, second = (len(item.model_dump_json().encode()) for item in whole.items[:2])

    monkeypatch.setattr(event_stream, "SESSION_EVENTS_PAGE_BYTES", first + second)
    response = await events_server.get(session_id=session_id)
    assert response.headers["content-type"] == "application/json"
    assert (_seqs_of(response.json()), response.json()["more"]) == (seqs[:2], True)

    monkeypatch.setattr(event_stream, "SESSION_EVENTS_PAGE_BYTES", first + second - 1)
    page = await events_server.page(session_id=session_id)
    assert (_seqs_of(page), page["more"]) == (seqs[:1], True)

    # A cap below one item still serves one item a page, so the reader moves on.
    monkeypatch.setattr(event_stream, "SESSION_EVENTS_PAGE_BYTES", 1)
    pages, after = [], 0
    while not pages or pages[-1]["more"]:
        pages.append(await events_server.page(session_id=session_id, after=after))
        after = pages[-1]["items"][-1]["seq"]
    assert [_seqs_of(page) for page in pages] == [[seq] for seq in seqs]


async def test_a_shared_deployment_answers_403_with_no_events(events_server, monkeypatch):
    session_id = await events_server.seed(events_server.agent)
    await events_server.seed(lambda: events_server.append(
        events_server.turn(session_id=session_id, prompt="the private plan"),
    ))
    monkeypatch.setattr("cowork.db.scoped.tenant_scope_required", lambda: True)

    response = await events_server.get(session_id=session_id)

    assert response.status_code == 403
    assert response.json() == {"detail": "not available on shared deployments yet"}
    assert "the private plan" not in response.text


@pytest.mark.parametrize("params", [
    {"limit": 0}, {"limit": SESSION_EVENTS_MAX_LIMIT + 1}, {"after": -1}, {"after": 2**63},
], ids=["limit-zero", "limit-over-the-most", "after-negative", "after-past-sqlite"])
async def test_a_bound_out_of_range_answers_422(events_server, params):
    session_id = await events_server.seed(events_server.agent)

    response = await events_server.get(session_id=session_id, **params)

    assert response.status_code == 422


async def test_a_session_id_of_another_shape_answers_422(events_server):
    response = await events_server.get(session_id="s-1")

    assert response.status_code == 422


async def test_a_page_holds_the_default_limit_and_the_largest_limit_serves_more(events_server):
    def seed() -> tuple[str, list[int]]:
        session_id = events_server.agent()
        return session_id, events_server.append(*(
            events_server.turn(session_id=session_id, prompt=str(index))
            for index in range(SESSION_EVENTS_DEFAULT_LIMIT + 1)
        ))

    session_id, seqs = await events_server.seed(seed)
    default = await events_server.page(session_id=session_id)
    largest = await events_server.page(session_id=session_id, limit=SESSION_EVENTS_MAX_LIMIT)

    assert (_seqs_of(default), default["more"]) == (seqs[:SESSION_EVENTS_DEFAULT_LIMIT], True)
    assert (_seqs_of(largest), largest["more"]) == (seqs, False)
