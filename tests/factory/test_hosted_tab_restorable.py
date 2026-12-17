"""The restorable list through the real app: the signed-in account's hosted
Claude Code agents whose newest launch is still open, which desktop main's
start relaunches."""

from uuid import uuid4

import httpx
from sqlalchemy import event
from sqlalchemy.engine import Engine

from cowork.factory import events as ev
from cowork.factory.contract import FACTORY_COORDINATOR_PATH, HOSTED_TAB_VISIBILITY_PATH, SESSION_END_PATH
from cowork.factory.event_stream import append_event
from cowork.factory.go_records import record_go
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, AskQuestion
from cowork.factory.models import FactoryEventRow, FactorySessionRow
from cowork.factory.relaunch import restorable_tabs
from cowork.factory.session_resume import preview_resume
from cowork.factory.session_state import SessionProjection
from cowork.factory.tray import launch_writer_answer, queue_outcome
from cowork.factory.write_path import read_transaction
from sqlmodel import select
from cowork.factory.work_item_contracts import WorkItemCreate, short_work_item_id
from cowork.factory.work_items import create_work_item
from tests.factory.test_hosted_tab_relaunch import (  # noqa: F401
    PID, Agent, exited, hosted_tab, launched, relaunch, restorable, seq_headers, signed_in, spawned, started, worked,
)
from tests.factory.test_launch_go import (  # noqa: F401
    DESKTOP, OWNER, PICK, START_LINE, Store, _client, check, open_next_agent, recorded_go, store,
)
from tests.factory.test_start_box import PICK as START_PICK
from tests.factory.test_start_box import START


async def test_the_list_names_each_agent_as_its_row_shows_it(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        assert await restorable(client=client) == [{
            "session_id": agent.session_id, "launch_seq": agent.launch_seq,
            "name": f"start-work-{short_work_item_id(store.work_item_id)}",
            "flow_agent": "start_work", "work_item_id": store.work_item_id,
            "work_item_title": "Add retry to the sync job", "project_label": None, "state": "idle",
            "tab_open": True, "pid": PID, "harness_session_id": agent.conversation, "harness": "claude_code",
            "cwd": "/work/wt", "worktree": "wt-1",
            "project_id": store.project_id, "launch_mode": "own_login", "conversation_empty": False,
            "interrupted_step": False, "inspect_only": False, "claude_config_dir": None,
            "kept_on_quit": {"plans": 0, "questions": 0, "requests": 0},
        }]


async def test_a_quit_keeps_the_agent_listed_with_its_state_and_hidden_tab(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        append_event(db_uri=store.db_uri, event=ev.TurnStarted(
            user_id=OWNER, project_id=store.project_id, session_id=agent.session_id, work_item_id=store.work_item_id,
            harness="claude_code", source="hook", harness_session_id=agent.conversation,
            data=ev.TurnStartedData(turn_index=2, opened_by="user"),
        ))
        hidden = await client.put(HOSTED_TAB_VISIBILITY_PATH.format(session_id=agent.session_id),
                                  headers=seq_headers(seq=agent.launch_seq), json={"tab_open": False})
        assert hidden.status_code == 204
        await exited(client=client, agent=agent, quitting=True)
        (listed,) = await restorable(client=client)
    # Cowork quit mid-turn, so the agent reads Interrupted, and its closed tab stays closed.
    assert (listed["state"], listed["tab_open"], listed["pid"]) == ("interrupted", False, None)


async def test_an_ended_or_exited_agent_is_not_listed(store):
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=False)
        assert await restorable(client=client) == []


async def test_a_relaunch_whose_spawn_never_registered_is_listed_on_its_new_launch(store):
    """Cowork closes again before the relaunched process registers: the next
    start retries the relaunch on the newest launch, from the row the earlier
    process left."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=True)
        restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        seq = restored.json()["launch_seq"]
        (listed,) = await restorable(client=client)
        assert (listed["launch_seq"], listed["harness_session_id"], listed["pid"]) == (seq, agent.conversation, None)
        again = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=seq)
        assert again.status_code == 200, again.text


async def test_a_resume_after_an_exit_alone_is_listed_while_the_row_keeps_the_exits_close(store):
    """Cowork closes before the resumed process registers. The row keeps the
    ``closed_at`` the exit set on the earlier launch, and the next start still
    restores the resumed launch."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=False)
        resumed = await relaunch(client=client, session_id=agent.session_id, intent="resume", seq=agent.launch_seq)
        assert resumed.status_code == 200, resumed.text
        tab = hosted_tab(store=store, session_id=agent.session_id)
        assert (tab.launch_seq, tab.closed_at is not None) == (agent.launch_seq, True)
        (listed,) = await restorable(client=client)
    assert (listed["session_id"], listed["launch_seq"]) == (agent.session_id, resumed.json()["launch_seq"])


async def gone(*, client: httpx.AsyncClient, store: Store, ended: bool) -> None:
    """A hosted Claude Code agent whose process exited alone, or that End agent ended."""
    session_id = str(uuid4())
    seq = append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        user_id=OWNER, project_id=store.project_id, session_id=session_id, harness="claude_code",
        source="launcher", data=ev.SessionLaunchingData(
            name=f"build-{session_id[:8]}", flow_agent="build", mode="manual", launch_mode="own_login",
        ),
    )).row.seq
    agent = Agent(session_id=session_id, launch_seq=seq, conversation=str(uuid4()))
    await spawned(client=client, agent=agent)
    if ended:
        end = await client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP)
        assert end.status_code == 204, end.text
    await exited(client=client, agent=agent, quitting=False, exit_code=None if ended else 0)


def counted_list(*, store: Store) -> tuple[list[str], int]:
    """The restorable list's sessions, and the SQL statements it ran."""
    statements: list[str] = []

    def record(_conn, _cursor, statement, _parameters, _context, _executemany) -> None:
        statements.append(statement)

    event.listen(Engine, "before_cursor_execute", record)
    try:
        listed = restorable_tabs(db_uri=store.db_uri, owner=OWNER)
    finally:
        event.remove(Engine, "before_cursor_execute", record)
    return [tab.session_id for tab in listed.tabs], len(statements)


async def test_the_list_reads_no_more_for_each_agent_that_exited_or_ended(store):
    """Nothing deletes a row once its agent ends, and the list runs at every
    start and every quit, so it reads only the agents still open: its
    statements stay the same however many others exited or ended before."""
    async with _client() as client:
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=True)
        await gone(client=client, store=store, ended=True)
        few = counted_list(store=store)
        for index in range(29):
            await gone(client=client, store=store, ended=index % 2 == 0)
        many = counted_list(store=store)
    assert few[0] == many[0] == [agent.session_id]
    assert many[1] == few[1]


async def test_an_agent_whose_process_never_registered_is_not_listed(store):
    """With no row, the agent has no recorded conversation to resume."""
    recorded_go(store)
    async with _client() as client:
        assert (await check(client, session_id=str(uuid4()))).status_code == 200
        assert await restorable(client=client) == []


async def test_the_list_holds_only_the_signed_in_accounts_agents_oldest_first(store):
    others = Agent(session_id=str(uuid4()), launch_seq=0, conversation=str(uuid4()))
    async with _client() as client:
        first = await launched(client=client, store=store)
        later_item = create_work_item(
            db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id,
            item=WorkItemCreate(title="Fix the flaky upload"),
        )
        seq = append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
            user_id="someone-else", project_id=store.project_id, session_id=others.session_id, harness="claude_code",
            source="launcher", data=ev.SessionLaunchingData(
                name="build-1", flow_agent="build", mode="manual", launch_mode="own_login",
            ),
        )).row.seq
        await spawned(client=client, agent=others, seq=seq)
        open_next_agent(store, ask_id="second", work_item_id=later_item.id)
        record_go(db_uri=store.db_uri, ask_id="second", pick=PICK, start_line=START_LINE, go_by="click")
        second = await check(client, session_id=str(uuid4()), ask_id="second")
        assert second.status_code == 200, second.text
        second_agent = Agent(session_id=second.json()["session_id"], launch_seq=second.json()["launch_seq"],
                             conversation=str(uuid4()))
        await spawned(client=client, agent=second_agent)
        listed = await restorable(client=client)
    assert [(tab["session_id"], tab["work_item_title"]) for tab in listed] == [
        (first.session_id, "Add retry to the sync job"), (second_agent.session_id, "Fix the flaky upload"),
    ]


async def test_the_coordinator_is_listed_with_its_project_label_and_relaunched_on_no_work_item(store):
    session_id = str(uuid4())
    async with _client() as client:
        posted = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json={
            "request_id": str(uuid4()), "project_id": store.project_id, "pick": START_PICK, "memory_level": None,
        })
        assert posted.status_code == 201, posted.text
        go = await check(client, session_id=session_id, ask_id=posted.json()["proposal_ask_id"])
        assert go.status_code == 200, go.text
        agent = Agent(session_id=session_id, launch_seq=go.json()["launch_seq"], conversation=str(uuid4()))
        await spawned(client=client, agent=agent)
        started(store=store, agent=agent)
        worked(store=store, agent=agent, turns=1)
        await exited(client=client, agent=agent, quitting=True)
        (listed,) = await restorable(client=client)
        assert (listed["flow_agent"], listed["name"], listed["work_item_id"], listed["work_item_title"],
                listed["project_label"]) == ("coordinator", "coord-alpha", None, None, "alpha")

        response = await relaunch(client=client, session_id=session_id, intent="restore", seq=agent.launch_seq)
        assert response.status_code == 200, response.text
    answer = response.json()
    assert (answer["flow_agent"], answer["name"], answer["work_item_id"]) == ("coordinator", "coord-alpha", None)
    assert [skill["name"] for skill in answer["plugin_skills"]] == ["coordinator"]


async def test_a_coordinator_quit_on_an_open_question_comes_back_idle_and_its_held_send_types(store):
    """The coordinator was asking the user a question when Cowork quit. Its restore runs at its prompt, so after the
    relaunch's first SessionStart it reads Idle and offers Continue, a held send types into it, and Resume types into
    the running process instead of relaunching it. A second quit and restore bring it back the same way."""
    session_id = str(uuid4())
    async with _client() as client:
        posted = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json={
            "request_id": str(uuid4()), "project_id": store.project_id, "pick": START_PICK, "memory_level": None,
        })
        assert posted.status_code == 201, posted.text
        go = await check(client, session_id=session_id, ask_id=posted.json()["proposal_ask_id"])
        assert go.status_code == 200, go.text
        agent = Agent(session_id=session_id, launch_seq=go.json()["launch_seq"], conversation=str(uuid4()))
        await spawned(client=client, agent=agent)
        started(store=store, agent=agent)
        worked(store=store, agent=agent, turns=1)
        append_event(db_uri=store.db_uri, event=ev.TurnStarted(
            user_id=OWNER, project_id=store.project_id, session_id=session_id, harness="claude_code", source="hook",
            harness_session_id=agent.conversation, data=ev.TurnStartedData(turn_index=2, opened_by="user"),
        ))
        opened = get_ask_broker(db_uri=store.db_uri).open(
            ask=Ask(ask_id="question-1", kind="question", summary="Which project?", harness="claude_code",
                    session_id=session_id, questions=[AskQuestion(text="Which project?")], answerable_in=["inbox", "tab"]),
            user_id=OWNER, project_id=store.project_id, source="hook",
        )
        assert opened is not None
        assert _row(store=store, session_id=session_id).state == "needs_you"
        seq = agent.launch_seq
        for restore in range(2):
            await exited(client=client, agent=agent, seq=seq, quitting=True, pid=PID + restore)
            (listed,) = await restorable(client=client)
            # The first quit cut the question's turn. At the second, the agent sat Idle offering Continue, which the
            # quit keeps, and the list still names the cut step.
            assert (listed["state"], listed["interrupted_step"]) == (("interrupted", "idle")[restore], True)
            response = await relaunch(client=client, session_id=session_id, intent="restore", seq=seq)
            assert response.status_code == 200, response.text
            seq = response.json()["launch_seq"]
            await spawned(client=client, agent=agent, seq=seq, pid=PID + restore + 1)
            assert _writer(store=store, seq=seq) == "no_input_state", restore
            started(store=store, agent=agent)
            row = _row(store=store, session_id=session_id)
            assert (row.state, row.line_code, row.action_code, row.blocking_asks) == (
                "idle", "interrupted_step", "resume", {}), restore
            assert _writer(store=store, seq=seq) == "idle", restore
            assert queue_outcome(answer="idle", send_now=False).delivered == "to_type"
        preview = preview_resume(db_uri=store.db_uri, owner=OWNER, session_id=session_id)
    assert (preview.agent.state, preview.agent.pid, preview.agent.input) == ("interrupted", PID + 2, "continue")
    with read_transaction(db_uri=store.db_uri) as db:
        turns = db.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "turn.started",
        )).all()
    # Nothing started a turn on its own after either restore.
    assert [turn.data["turn_index"] for turn in turns] == [1, 2]


def _row(*, store: Store, session_id: str) -> SessionProjection:
    with read_transaction(db_uri=store.db_uri) as db:
        return SessionProjection.model_validate(db.get(FactorySessionRow, session_id).projection)


def _writer(*, store: Store, seq: int) -> str:
    with read_transaction(db_uri=store.db_uri) as db:
        return launch_writer_answer(session=db, launch=db.get(FactoryEventRow, seq), active=True, screen=None)
