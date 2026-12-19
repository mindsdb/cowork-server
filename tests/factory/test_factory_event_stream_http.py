"""``GET /api/v1/factory/state`` and ``GET /api/v1/factory/stream`` on a real
uvicorn server with the bearer token on. The bearer token's 401 covers
``GET /api/v1/factory/sessions/{session_id}/events`` too, whose own tests are
in ``test_factory_session_events_http.py``.

ASGITransport never delivers a client's disconnect and buffers a streamed
body, so these tests run the app on a socket, as
``tests/test_disconnect_transport.py`` does.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import shutil
import sqlite3
import time
from collections.abc import AsyncIterator, Callable
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

import httpx
import pytest

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import event_stream, events as ev, write_path
from cowork.factory.agent_costs import local_midnight
from cowork.factory.contract import RESTORE_MARKER_SUFFIX, SESSION_EVENTS_PATH
from cowork.factory.event_stream import append_event, stream_position
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryProjectLinearTeam, FactoryWorkItemRow
from cowork.factory.work_item_contracts import WorkItemCreate, WorkItemPatch
from cowork.factory.work_items import create_work_item, join_work_item, patch_work_item
from cowork.factory.notifier import notifier_for
from cowork.factory.start import after_public_migrations
from cowork.models.project import Project
from cowork.server import create_app

TOKEN = "factory-stream-test-token"


@dataclass(frozen=True)
class Frame:
    id: str | None
    event: str
    data: str
    arrived: float


@dataclass(frozen=True)
class StreamServer:
    url: str
    db_uri: str

    def client(self, *, token: str | None = TOKEN) -> httpx.AsyncClient:
        headers = {"Authorization": f"Bearer {token}"} if token is not None else {}
        return httpx.AsyncClient(base_url=self.url, headers=headers, timeout=10, trust_env=False)

    async def append(self, *, count: int, prompt: str = "p") -> list[int]:
        """Append ``count`` events on a worker thread, as a producer does."""

        def produce() -> list[int]:
            return [append_event(db_uri=self.db_uri, event=_turn(prompt=f"{prompt}{index}")).row.seq for index in range(count)]

        return await asyncio.to_thread(produce)

    def subscribers(self) -> int:
        return notifier_for(db_uri=self.db_uri).subscriber_count()


def _turn(*, prompt: str) -> ev.TurnStarted:
    return ev.TurnStarted(
        user_id="user-1",
        project_id="proj-1",
        session_id="s-1",
        harness="claude_code",
        source="hook",
        data=ev.TurnStartedData(turn_index=0, opened_by="user", prompt=prompt),
    )


async def _eventually(predicate: Callable[[], bool], *, timeout: float = 5) -> None:
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.005)


async def _frames(response: httpx.Response, *, include_state_changes: bool = False) -> AsyncIterator[Frame]:
    """Each ``factory-event`` frame of a streamed response, with the time it
    arrived. Comments and the ``retry`` block carry no data and are skipped."""
    fields: dict[str, str] = {}
    async for line in response.aiter_lines():
        if line:
            if not line.startswith(":"):
                name, _, value = line.partition(": ")
                fields[name] = value
            continue
        if "data" in fields and (include_state_changes or fields["event"] != "factory-state-changed"):
            yield Frame(id=fields.get("id"), event=fields["event"], data=fields["data"], arrived=time.monotonic())
        fields = {}


async def _take(frames: AsyncIterator[Frame], *, count: int, timeout: float = 15) -> list[Frame]:
    taken: list[Frame] = []
    async with asyncio.timeout(timeout):
        while len(taken) < count:
            taken.append(await frames.__anext__())
    return taken


def _seqs(frames: list[Frame]) -> list[int]:
    return [int(frame.id.split(":")[1]) for frame in frames]


@pytest.fixture
async def stream_server(factory_home, monkeypatch, loopback_server) -> AsyncIterator[StreamServer]:
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    async with loopback_server(create_app()) as url:
        yield StreamServer(url=url, db_uri=factory_home.db_uri)


@pytest.mark.parametrize("token", [None, "not-the-token"], ids=["no-token", "wrong-token"])
@pytest.mark.parametrize("path", [
    "/api/v1/factory/state", "/api/v1/factory/stream?after=0",
    SESSION_EVENTS_PATH.format(session_id="2f1c3a8e-4b6d-4c1e-9a7f-0d5e6b8c9a10"),
], ids=["state", "stream", "session-events"])
async def test_the_bearer_middleware_answers_401_before_routing_a_read(stream_server, path, token):
    """The bearer middleware answers before routing: the session events path
    names no agent, yet it gets 401, never the route's own 404."""
    async with stream_server.client(token=token) as client:
        response = await client.get(path)

    assert response.status_code == 401


async def test_the_snapshot_answers_the_newest_seq_and_the_epoch(stream_server):
    seqs = await stream_server.append(count=3)

    first_midnight = local_midnight(now=datetime.now(UTC))
    async with stream_server.client() as client:
        response = await client.get("/api/v1/factory/state")
    last_midnight = local_midnight(now=datetime.now(UTC))

    assert response.status_code == 200
    body = response.json()
    today = body.pop("today")
    assert body == {
        "as_of_seq": seqs[-1], "epoch": stream_position(db_uri=stream_server.db_uri).epoch, "included": [],
        "open_asks": [], "recent_expired_asks": [], "recent_restarted_asks": [], "recent_rule_saves": [], "recent_change_cards": [],
        "sessions": [], "work_items": [], "unread": [], "session_costs": [],
    }
    assert datetime.fromisoformat(today.pop("since")) in {first_midnight, last_midnight}
    assert today == {"usd_priced": 0, "unpriced_requests": 0, "working_seconds": 0, "agents_without_cost": 0}


@pytest.mark.usefixtures("work_item_ids_against_creation_order")
async def test_the_snapshot_answers_the_owners_work_items_at_its_seq(stream_server, factory_work_item_project, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner-1")
    db_uri = stream_server.db_uri

    def setup() -> dict[str, int | str]:
        mine = create_work_item(db_uri=db_uri, owner_user_id="owner-1", project_id=factory_work_item_project,
                                item=WorkItemCreate(title="Fix the login test"))
        other = create_work_item(db_uri=db_uri, owner_user_id="owner-2", project_id=factory_work_item_project,
                                 item=WorkItemCreate(title="Someone else's"))
        quiet = create_work_item(db_uri=db_uri, owner_user_id="owner-1", project_id=factory_work_item_project,
                                 item=WorkItemCreate(title="Untouched"))
        quiet_created = stream_position(db_uri=db_uri).last_seq
        # The snapshot lists the owner's work items oldest first, which a coarse clock could tie.
        with write_path.write_transaction(db_uri=db_uri) as session:
            for minute, item in enumerate((mine, quiet)):
                session.get(FactoryWorkItemRow, item.id).created_at = datetime(2026, 12, 1, 0, minute, tzinfo=UTC)
        patch_work_item(db_uri=db_uri, owner_user_id="owner-1", work_item_id=mine.id, patch=WorkItemPatch(priority=1))
        user_change = stream_position(db_uri=db_uri).last_seq
        # A join, a turn and the other owner's change aren't the user's action
        # on this entry, so none of them moves its changed seq.
        join_work_item(db_uri=db_uri, owner_user_id="owner-1", work_item_id=mine.id, session_id="s-1")
        append_event(db_uri=db_uri, event=_turn(prompt="working"))
        patch_work_item(db_uri=db_uri, owner_user_id="owner-2", work_item_id=other.id, patch=WorkItemPatch(priority=2))
        assert stream_position(db_uri=db_uri).last_seq > user_change
        return {"mine": mine.id, "quiet": quiet.id, "quiet_created": quiet_created, "user_change": user_change}

    seen = await asyncio.to_thread(setup)
    async with stream_server.client() as client:
        before = (await client.get("/api/v1/factory/state")).json()
    failed = (await asyncio.to_thread(append_event, db_uri=db_uri, event=ev.Failed(
        user_id="owner-1", project_id="proj-1", session_id="s-1", harness="claude_code", source="hook",
        data=ev.FailedData(reason="crashed"),
    ))).row.seq
    async with stream_server.client() as client:
        after = (await client.get("/api/v1/factory/state")).json()

    assert before["as_of_seq"] == stream_position(db_uri=db_uri).last_seq - 1
    assert [(item["id"], item["title"], item["priority"], item["changed_seq"]) for item in before["work_items"]] == [
        (seen["mine"], "Fix the login test", 1, seen["user_change"]),
        (seen["quiet"], "Untouched", 0, seen["quiet_created"]),
    ]
    assert before["work_items"][0]["session_ids"] == ["s-1"]
    # An agent's failure is a New kind, so it moves its work item's entry.
    assert after["work_items"][0]["changed_seq"] == failed == after["as_of_seq"]

    answered = (await asyncio.to_thread(append_event, db_uri=db_uri, event=ev.AskAnswered(
        user_id="owner-1", project_id="proj-1", session_id="s-1", harness="claude_code", source="window",
        data=ev.AskAnsweredData(ask_id="ask-1", decision="allow_once", answered_in="inbox"),
    ))).row.seq
    async with stream_server.client() as client:
        answer = (await client.get("/api/v1/factory/state")).json()

    # The user's answer to an ask is the user's last action on the item.
    assert answer["work_items"][0]["changed_seq"] == answered == answer["as_of_seq"]


async def test_the_snapshot_says_which_plan_can_still_create_its_linear_ticket(
    stream_server, factory_work_item_project, monkeypatch,
):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner-1")
    db_uri, project_id = stream_server.db_uri, UUID(factory_work_item_project)

    def create(title: str, state: str, flow_step: str) -> str:
        item = create_work_item(db_uri=db_uri, owner_user_id="owner-1", project_id=factory_work_item_project,
                                item=WorkItemCreate(title=title, work_kind="feature"))
        with write_path.write_transaction(db_uri=db_uri) as session:
            row = session.get(FactoryWorkItemRow, item.id)
            row.state, row.flow_step = state, flow_step
        return item.id

    def select_team() -> None:
        with write_path.write_transaction(db_uri=db_uri) as session:
            session.get(Project, project_id).code_connections = [{"provider": "linear", "name": "tracker"}]
            session.add(FactoryProjectLinearTeam(project_id=project_id, connection_name="tracker", team_key="ENG"))

    def remove_team() -> None:
        with write_path.write_transaction(db_uri=db_uri) as session:
            session.delete(session.get(FactoryProjectLinearTeam, project_id))

    async def served() -> dict[str, bool]:
        async with stream_server.client() as client:
            state = (await client.get("/api/v1/factory/state")).json()
        return {item["id"]: item["takes_linear_ticket"] for item in state["work_items"]}

    at_plan = await asyncio.to_thread(create, "At Plan", "in_progress", "start_work")
    # Only an item in progress at Plan waits for its ticket.
    others = [await asyncio.to_thread(create, "Not started", "draft", "start_work"),
              await asyncio.to_thread(create, "At Build", "in_progress", "build")]
    assert await served() == dict.fromkeys([at_plan, *others], False)
    await asyncio.to_thread(select_team)
    assert await served() == {at_plan: True, **dict.fromkeys(others, False)}
    await asyncio.to_thread(remove_team)
    assert await served() == dict.fromkeys([at_plan, *others], False)


async def test_the_snapshot_holds_no_work_items_without_a_signed_in_owner(stream_server, factory_work_item_project, monkeypatch):
    monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR, raising=False)
    await asyncio.to_thread(create_work_item, db_uri=stream_server.db_uri, owner_user_id="owner-1",
                            project_id=factory_work_item_project, item=WorkItemCreate(title="Fix the login test"))
    async with stream_server.client() as client:
        response = await client.get("/api/v1/factory/state")

    assert response.status_code == 200
    assert response.json()["work_items"] == []


async def test_a_snapshot_then_a_cursor_gets_every_later_event_once_in_order(stream_server):
    await stream_server.append(count=5, prompt="before")
    async with stream_server.client() as client:
        snapshot = (await client.get("/api/v1/factory/state")).json()
        producer = asyncio.create_task(stream_server.append(count=1_000, prompt="between"))
        # Some of the 1,000 commit between the two calls, the rest after the
        # stream subscribed.
        await _eventually(lambda: stream_position(db_uri=stream_server.db_uri).last_seq > snapshot["as_of_seq"] + 100)
        async with client.stream("GET", f"/api/v1/factory/stream?after={snapshot['as_of_seq']}") as response:
            assert response.status_code == 200
            stream = _frames(response)
            frames = await _take(stream, count=1_000)
            await producer
            # Nothing comes twice: no frame follows the thousandth.
            with pytest.raises(TimeoutError):
                await _take(stream, count=1, timeout=0.5)

    expected = list(range(snapshot["as_of_seq"] + 1, snapshot["as_of_seq"] + 1_001))
    assert _seqs(frames) == expected
    assert {frame.event for frame in frames} == {"factory-event"}
    assert {frame.id.split(":")[0] for frame in frames} == {str(snapshot["epoch"])}
    first = httpx.Response(200, content=frames[0].data).json()
    assert first["seq"] == expected[0]
    assert first["kind"] == "turn.started"
    assert first["received_at"].endswith("Z")


@pytest.mark.parametrize("owner", [None, "", "user-2", "user-1"], ids=["service", "signed-out", "other-owner", "owner"])
async def test_stream_preserves_owner_visibility_and_resume_position(stream_server, monkeypatch, owner):
    if owner is None:
        monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR, raising=False)
    else:
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, owner)
    await stream_server.append(count=1, prompt="First note")
    card = ev.AskOpened(
        user_id="user-1", project_id="proj-1", session_id="s-1", harness="claude_code", source="mcp",
        data=ev.AskOpenedData(ask_id="rule", kind="rule_proposal", summary="Save this rule?", answerable_in=["inbox"],
                              rules=[{"slot": "rules", "scope": "global", "text": "Prefer notes.", "quote": "First note"}]),
    )
    async with stream_server.client() as client:
        async with client.stream("GET", "/api/v1/factory/stream?after=0") as response:
            frames = _frames(response)
            first, = await _take(frames, count=1)
            await asyncio.to_thread(append_event, db_uri=stream_server.db_uri, event=card)
            second, = await _take(frames, count=1)
        async with client.stream("GET", "/api/v1/factory/stream", headers={"Last-Event-ID": first.id}) as resumed:
            replay, = await _take(_frames(resumed), count=1)
    assert replay.id == second.id and replay.data == second.data
    assert _seqs([first, second]) == [1, 2]
    assert first.event == second.event == "factory-event"
    turn, opened = json.loads(first.data), json.loads(second.data)
    if owner in {None, "user-1"}:
        assert turn["kind"] == "turn.started" and turn["data"]["prompt"] == "First note0"
        assert opened["kind"] == "ask.opened" and opened["data"]["rules"][0]["quote"] == "First note"
    else:
        assert [turn, opened] == [{"seq": seq, "kind": "stream.cursor", "project_id": "", "data": {}} for seq in (1, 2)]


async def test_frames_carry_a_chat_kinds_cut_marks_and_none_from_a_row_stored_before_them(
    stream_server, factory_home, factory_work_item_project, monkeypatch,
):
    """A work item row stored before its marks still lists every field; a
    chat kind's row stored before its marks has no ``partial_fields`` key."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "user-1")

    def seed() -> list[int]:
        seqs = [append_event(db_uri=stream_server.db_uri, event=_turn(prompt=prompt)).row.seq
                for prompt in ("short", "p" * 8_193, "stored before the marks")]
        create_work_item(db_uri=stream_server.db_uri, owner_user_id="user-1", project_id=factory_work_item_project,
                         item=WorkItemCreate(title="Stored before the marks"))
        seqs.append(stream_position(db_uri=stream_server.db_uri).last_seq)
        with closing(factory_home.connect()) as db:
            db.execute("UPDATE factory_events SET partial_fields = NULL WHERE seq IN (?, ?)", (seqs[2], seqs[3]))
            db.commit()
        return seqs

    seqs = await asyncio.to_thread(seed)
    async with stream_server.client() as client:
        async with client.stream("GET", "/api/v1/factory/stream?after=0") as response:
            frames = await _take(_frames(response), count=4)

    assert _seqs(frames) == seqs
    short, cut, old_turn, old_item = (json.loads(frame.data) for frame in frames)
    assert (short["partial_fields"], cut["partial_fields"]) == ([], ["prompt"])
    assert "partial_fields" not in old_turn
    assert old_item["kind"] == "work_item.created"
    assert old_item["partial_fields"] == list(old_item["data"])


async def test_last_event_id_wins_over_after(stream_server):
    await stream_server.append(count=6)
    epoch = stream_position(db_uri=stream_server.db_uri).epoch

    async with stream_server.client() as client:
        async with client.stream(
            "GET", "/api/v1/factory/stream?after=0", headers={"Last-Event-ID": f"{epoch}:4"}
        ) as response:
            frames = await _take(_frames(response), count=2)

    assert _seqs(frames) == [5, 6]


@pytest.mark.parametrize("cursor", ["header", "after"])
async def test_a_cursor_above_the_newest_seq_gets_409_cursor_stale(stream_server, cursor):
    newest = (await stream_server.append(count=3))[-1]
    epoch = stream_position(db_uri=stream_server.db_uri).epoch
    request = (
        {"url": "/api/v1/factory/stream", "headers": {"Last-Event-ID": f"{epoch}:{newest + 1_000}"}}
        if cursor == "header"
        else {"url": f"/api/v1/factory/stream?after={newest + 1}"}
    )

    async with stream_server.client() as client:
        response = await client.get(**request)

    assert response.status_code == 409
    assert response.json() == {"error": "cursor_stale"}


@pytest.mark.parametrize("cursor", ["header", "after"])
async def test_a_cursor_from_another_epoch_gets_409_cursor_stale(stream_server, cursor):
    await stream_server.append(count=3)
    old = f"{stream_position(db_uri=stream_server.db_uri).epoch - 1}:1"
    request = (
        {"url": "/api/v1/factory/stream", "headers": {"Last-Event-ID": old}}
        if cursor == "header"
        else {"url": f"/api/v1/factory/stream?after={old}"}
    )

    async with stream_server.client() as client:
        response = await client.get(**request)

    assert response.status_code == 409
    assert response.json() == {"error": "cursor_stale"}


@pytest.mark.parametrize(
    "request_args",
    [
        {"url": "/api/v1/factory/stream", "headers": {"Last-Event-ID": "48210"}},
        {"url": "/api/v1/factory/stream?after=abc"},
        {"url": "/api/v1/factory/stream?after=-1"},
        {"url": "/api/v1/factory/stream?after=7:1:2"},
    ],
    ids=["last-event-id-without-epoch", "after-word", "after-negative", "after-three-parts"],
)
async def test_a_cursor_of_another_shape_gets_400(stream_server, request_args):
    async with stream_server.client() as client:
        response = await client.get(**request_args)

    assert response.status_code == 400
    assert response.json() == {"error": "cursor_invalid"}


async def test_after_a_restore_an_old_cursor_gets_409_even_once_new_events_pass_it(stream_server, factory_home):
    """A fix that checks only for a ``seq`` above the newest serves this
    cursor once new events pass it, and silently skips every new event at or
    below it."""
    await stream_server.append(count=3, prompt="kept")
    older = factory_home.home / "older.db"
    source, copy = sqlite3.connect(factory_home.database), sqlite3.connect(older)
    source.backup(copy)
    source.close()
    copy.close()
    old_cursor = f"{stream_position(db_uri=stream_server.db_uri).epoch}:{(await stream_server.append(count=3, prompt='lost'))[-1]}"

    # Desktop main's restore: the backup over cowork.db, its companions
    # deleted, and the marker left for the next start.
    write_path.dispose_engines()
    shutil.copyfile(older, factory_home.database)
    for suffix in ("-wal", "-shm"):
        (factory_home.home / f"cowork.db{suffix}").unlink(missing_ok=True)
    (factory_home.home / f"cowork.db{RESTORE_MARKER_SUFFIX}").write_text('{"restored_at": "2026-12-01T00:00:00Z"}')
    after_public_migrations(db_uri=stream_server.db_uri)
    await stream_server.append(count=5, prompt="new")
    position = stream_position(db_uri=stream_server.db_uri)
    assert position.last_seq == 8

    async with stream_server.client() as client:
        stale = await client.get("/api/v1/factory/stream", headers={"Last-Event-ID": old_cursor})
        # The form an EventSource sends on its first request carries the epoch too.
        stale_after = await client.get(f"/api/v1/factory/stream?after={old_cursor}")
        async with client.stream(
            "GET", "/api/v1/factory/stream", headers={"Last-Event-ID": f"{position.epoch}:3"}
        ) as response:
            current = await _take(_frames(response), count=5)
        async with client.stream("GET", f"/api/v1/factory/stream?after={position.epoch}:3") as response:
            current_after = await _take(_frames(response), count=5)

    assert stale.status_code == stale_after.status_code == 409
    assert stale.json() == stale_after.json() == {"error": "cursor_stale"}
    assert _seqs(current) == _seqs(current_after) == [4, 5, 6, 7, 8]


async def _p95_delivery(stream_server: StreamServer) -> float:
    """One run of 30 commits beside ten open streams: the seconds a commit took to reach a stream, at the 95th
    percentile. An event missing from a stream fails the test outright."""
    await _eventually(lambda: stream_server.subscribers() == 0)
    position = stream_position(db_uri=stream_server.db_uri)
    commits: dict[int, float] = {}
    async with stream_server.client() as client, contextlib.AsyncExitStack() as stack:
        responses = [
            await stack.enter_async_context(client.stream(
                "GET", f"/api/v1/factory/stream?after={position.epoch}:{position.last_seq}",
            )) for _ in range(10)
        ]
        await _eventually(lambda: stream_server.subscribers() == 10)
        readers = [asyncio.create_task(_take(_frames(response), count=30)) for response in responses]
        for index in range(30):
            committed = time.monotonic()
            (seq,) = await stream_server.append(count=1, prompt=str(index))
            commits[seq] = committed
            await asyncio.sleep(0.01)
        received = await asyncio.gather(*readers)

    latencies = sorted(
        frame.arrived - commits[seq] for frames in received for seq, frame in zip(_seqs(frames), frames, strict=True)
    )
    assert len(latencies) == 300
    return latencies[int(len(latencies) * 0.95) - 1]


async def test_ten_streams_get_each_commit_within_250_ms_at_the_95th_percentile(stream_server):
    """A busy CI shard can stall every stream at once, so a run that misses the bound gets one more. A regression
    that misses on every run still fails."""
    runs: list[str] = []
    for _ in range(2):
        p95 = await _p95_delivery(stream_server)
        if p95 <= 0.25:
            return
        runs.append(f"p95 {p95 * 1000:.0f} ms")
    pytest.fail("commits reached the streams late in both runs: " + "; ".join(runs))


async def test_a_stream_whose_client_leaves_frees_its_resources_within_one_second(stream_server):
    async with stream_server.client() as client:
        async with client.stream("GET", "/api/v1/factory/stream?after=0") as response:
            assert response.status_code == 200
            await _eventually(lambda: stream_server.subscribers() == 1)
            left = time.monotonic()

    await _eventually(lambda: stream_server.subscribers() == 0, timeout=1)
    assert time.monotonic() - left <= 1


async def test_an_idle_stream_sends_a_keep_alive_comment(stream_server, monkeypatch):
    monkeypatch.setattr(event_stream, "KEEPALIVE_SECONDS", 0.05)

    async with stream_server.client() as client:
        async with client.stream("GET", "/api/v1/factory/stream?after=0") as response:
            async with asyncio.timeout(2):
                async for line in response.aiter_lines():
                    if line == ": keep-alive":
                        break


async def test_state_only_changes_refresh_all_open_streams_without_changing_their_replay_cursor(stream_server):
    from cowork.factory.ask_broker import AskHold, get_ask_broker
    from cowork.factory.ask_records import Ask, Grant

    class Hold(AskHold):
        def deliver(self, *, answer):
            pass

        def release(self):
            pass

    broker = get_ask_broker(db_uri=stream_server.db_uri)
    await asyncio.to_thread(
        broker.open,
        ask=Ask(ask_id="ask", session_id="start", harness="claude_code", kind="permission",
                summary="Run tests?", grant=Grant(type="command", command="make test"), answerable_in=["inbox", "tab"]),
        user_id="user", project_id="project", source="hook", tool_name="Bash", hold=Hold(),
    )
    async with stream_server.client() as client, contextlib.AsyncExitStack() as stack:
        before = (await client.get("/api/v1/factory/state")).json()
        cursor = f"{before['epoch']}:{before['as_of_seq']}"
        # No subscriber exists yet. The next subscription must still learn that the
        # sent reservation committed without an event above its snapshot cursor.
        await asyncio.to_thread(broker.answer, ask_id="ask", body={"decision": "allow_once"})
        readers = []
        for _ in range(2):
            response = await stack.enter_async_context(client.stream(
                "GET", "/api/v1/factory/stream", headers={"Last-Event-ID": cursor},
            ))
            frames = _frames(response, include_state_changes=True)
            initial, = await _take(frames, count=1)
            assert (initial.id, initial.event, initial.data) == (None, "factory-state-changed", "{}")
            readers.append(frames)
        current = (await client.get("/api/v1/factory/state")).json()
        assert current["as_of_seq"] == before["as_of_seq"] and current["open_asks"][0]["sent_at"]

        await asyncio.to_thread(broker.release, ask_id="ask")
        for reader in readers:
            change, = await _take(reader, count=1)
            assert (change.id, change.event, change.data) == (None, "factory-state-changed", "{}")
        tab = (await client.get("/api/v1/factory/state")).json()
        assert tab["as_of_seq"] == before["as_of_seq"] and tab["open_asks"][0]["answerable_in"] == ["tab"]

        await asyncio.to_thread(broker.answered_in_tab, ask_id="ask")
        for reader in readers:
            closed, = await _take(reader, count=1)
            assert closed.event == "factory-event" and closed.id == f"{before['epoch']}:{before['as_of_seq'] + 1}"
            assert httpx.Response(200, content=closed.data).json()["kind"] == "ask.answered"
