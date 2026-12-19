"""Native tray delivery uses the accepted input and only the recipient turn that consumes it."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.coding.contracts import EventType
from cowork.coding.control_errors import InstructionQueueFull
from cowork.coding.store import CodingStore
from cowork.factory import engine_plan_go, engine_wrap_up
from cowork.factory.engine_events import EngineEventAdapter
from cowork.factory.input_contracts import EngineSubmission, TrayInput
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryEventRow, LibraryTraySendRow
from cowork.factory.tray import TrayError, resolve_send
from cowork.factory.tray_checks import settle_due_sends
from cowork.factory.tray_native import current_instruction, deliver_engine_send
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_anton_events import AntonTurnDriver, adapter, launch_anton, store  # noqa: F401 - shared fixtures
from tests.factory.test_engine_events import launch as launch_engine, source, task
from tests.factory.test_engine_wrap_up import CREDENTIALS, FakeCode, _agent_started
from tests.factory.tray_setup import WRITER, add_note, launch, send, tray_notes, write


def _row(uri, send_id):
    with read_transaction(db_uri=uri) as db:
        return db.get(LibraryTraySendRow, send_id)


def _queued(*, uri, project, user, session_id, harness):
    send_id = "snd_" + uuid4().hex
    page = write(db_uri=uri, session_id=session_id, owner=user, project=project, title=send_id)
    prompt = f"{send_id}: notes from the Library tray"
    now = datetime.now(UTC)
    instruction_id = str(uuid4()) if harness == "codex_engine" else None
    with write_transaction(db_uri=uri) as db:
        db.add(LibraryTraySendRow(
            send_id=send_id, owner_user_id=user, project_id=project, page_id=page.page_id, session_id=session_id,
            agent_name="writer", harness=harness, state="next_step", inline=True, note_count=1,
            parts=[{"offset": 0, "kind": "typed", "text": prompt}], spans=[], entered_at=now,
            engine_instruction_id=instruction_id, created_at=now, updated_at=now,
        ))
    return send_id, prompt, instruction_id


@pytest.mark.parametrize("mode", ["working", "idle", "full"])
def test_engine_route_uses_the_native_queue_or_new_turn_and_restores_notes_on_full(
    factory_home, library_api, handoff_held, monkeypatch, mode,
):
    uri = factory_home.db_uri
    run_factory_migrations(db_uri=uri)
    page_id = write(db_uri=uri).page_id
    launch(db_uri=uri, harness="codex_engine")
    code = FakeCode()
    code.turn_running = mode != "idle"
    if mode == "full":
        def full(*args, **kwargs):
            raise InstructionQueueFull("full")
        monkeypatch.setattr(code, "queue_turn", full)
    monkeypatch.setattr(engine_plan_go, "desktop_code_service", lambda **_: code)
    monkeypatch.setattr(engine_wrap_up, "desktop_code_service", lambda **_: code)
    monkeypatch.setattr(engine_wrap_up, "desktop_credentials", lambda: CREDENTIALS)
    note = add_note(client=library_api, page_id=page_id)
    response = send(client=library_api, page_id=page_id, notes=[note])
    if mode == "full":
        assert response.status_code == 422 and response.json()["detail"] == "queue_full"
        assert tray_notes(client=library_api, page_id=page_id) == [note["note_id"]]
        return
    assert response.status_code == 200, response.text
    result = response.json()
    expected = "queued" if mode == "working" else "started"
    assert result["delivered"] == expected
    assert deliver_engine_send(db_uri=uri, send_id=result["send_id"]) == expected
    calls = code.queued if mode == "working" else code.turns
    call, = calls
    recipient, prompt, *_, submission = call
    row = _row(uri, result["send_id"])
    assert (recipient, submission.tray_send_id, submission.tray_instruction_id) == (WRITER, row.send_id, row.engine_instruction_id)
    assert prompt == "".join(part["text"] for part in row.parts)
    assert row.state == ("next_step" if mode == "working" else "read")
    assert current_instruction(db_uri=uri, session_id=WRITER, submission=submission)
    with write_transaction(db_uri=uri) as db:
        db.get(LibraryTraySendRow, row.send_id).state = "returned"
    assert not current_instruction(db_uri=uri, session_id=WRITER, submission=submission)


@pytest.mark.parametrize("steered", [False, True], ids=["drain", "late-steer"])
def test_replay_reads_only_the_engine_send_confirmed_in_that_turn(factory_home, factory_work_item_project, steered):
    uri, project = factory_home.db_uri, factory_work_item_project
    run_factory_migrations(db_uri=uri)
    code = CodingStore(factory_home.home / "coding")
    agent = task(code=code, project=project)
    launch_engine(db=factory_home, task=agent, coordinator=True)
    send_id, _, instruction_id = _queued(uri=uri, project=project, user="user", session_id=agent.id, harness="codex_engine")
    other, _, _ = _queued(uri=uri, project=project, user="user", session_id=agent.id, harness="codex_engine")
    with read_transaction(db_uri=uri) as db:
        launch_seq = db.exec(select(FactoryEventRow.seq).where(FactoryEventRow.kind == "session.launching",
                                                               FactoryEventRow.session_id == agent.id)).one()
    queued = EngineSubmission(launch_seq=launch_seq, spans=[], tray_send_id=send_id, tray_instruction_id=instruction_id)
    code.append_event(agent.id, _agent_started(agent, "consumer", None if steered else queued))
    reply = {"factory_tray_reply": "Reply from the consuming turn."}
    source(code=code, session=agent, title="Turn finished", turn_id="consumer", phase="completed",
           data={"factory_terminal_status": "completed", **({} if steered else reply)})
    if steered:
        source(code=code, session=agent, type=EventType.command_result, title="Follow-up delivered", phase="completed",
               data={**queued.tray_receipt(), **reply, "factory_steer_turn_id": "consumer",
                     "factory_steer_sent_at": datetime.now(UTC).isoformat()})
    # Replay after a restart. The queued text's "You" row may already have been trimmed.
    replay = EngineEventAdapter(db_uri=uri, store=code)
    replay.drain(session_id=agent.id)
    replay.drain(session_id=agent.id)
    read = _row(uri, send_id)
    assert (read.state, read.reading_prompt_id, read.reply) == ("answered", "consumer", "Reply from the consuming turn.")
    waiting = _row(uri, other)
    assert (waiting.state, waiting.reply) == ("next_step", None)
    with read_transaction(db_uri=uri) as db:
        ended_at = db.exec(select(FactoryEventRow.at).where(FactoryEventRow.kind == "turn.ended")).one()
    assert waiting.check_due_at == ended_at + timedelta(minutes=10)
    assert settle_due_sends(db_uri=uri, now=ended_at + timedelta(seconds=599)) == 0
    assert settle_due_sends(db_uri=uri, now=ended_at + timedelta(seconds=600)) == 1
    assert _row(uri, other).reason == "queued_too_long"
    with pytest.raises(TrayError, match="send_queued"):
        resolve_send(db_uri=uri, owner_user_id="user", send_id=other)


@pytest.mark.parametrize("answer", ["The clock was corrected.", ""])
async def test_anton_matches_the_complete_input_in_its_own_chat_and_settles_its_reply(
    store, adapter, factory_work_item_project, answer,
):
    from anton.core.llm.provider import StreamTextDelta

    project = factory_work_item_project
    agent = launch_anton(store=store, project=project, coordinator=True)
    other = launch_anton(store=store, project=project)
    send_id, prompt, _ = _queued(uri=store.db_uri, project=project, user="user", session_id=agent, harness="anton")

    for conversation, text in ((other, prompt), (agent, prompt + " unrelated")):
        wrong = AntonTurnDriver(adapter=adapter, conversation_id=conversation, tray_input=TrayInput.from_text(text=text))
        wrong.feed(frames=await wrong.frames(StreamTextDelta(text="Another turn's answer.")))
        wrong.end()
        assert _row(store.db_uri, send_id).state == "next_step"

    deadline = _row(store.db_uri, send_id).check_due_at
    assert deadline is not None
    assert settle_due_sends(db_uri=store.db_uri, now=deadline - timedelta(seconds=1)) == 0
    assert settle_due_sends(db_uri=store.db_uri, now=deadline) == 1
    assert _row(store.db_uri, send_id).reason == "queued_too_long"
    with pytest.raises(TrayError, match="send_queued"):
        resolve_send(db_uri=store.db_uri, owner_user_id="user", send_id=send_id)

    turn = AntonTurnDriver(adapter=adapter, conversation_id=agent, tray_input=TrayInput.from_text(text=prompt))
    frames = await turn.frames(*([StreamTextDelta(text=answer)] if answer else []))
    turn.feed(frames=frames)
    read = _row(store.db_uri, send_id)
    assert (read.state, read.reading_prompt_id, read.check_due_at) == ("read", turn.context.run_id, None)
    turn.end()
    completed = _row(store.db_uri, send_id)
    assert (completed.state, completed.reply) == (("answered", answer) if answer else ("finished_unanswered", None))


@pytest.mark.parametrize(("ahead", "action"), [
    (20, "full"), (19, "steer"), (19, "remove"), (19, "reject"),
    (19, "refuse_before_end"), (19, "refuse_after_end"), (19, "accept_after_end"),
])
def test_real_code_queue_enforces_the_twentieth_slot_and_can_steer_its_tray_instruction(
    factory_home, library_api, handoff_held, monkeypatch, ahead, action,
):
    import threading
    from types import SimpleNamespace

    from cowork.coding.contracts import QueuedInstruction
    from cowork.coding.engines.base import SteerOutcome
    from cowork.coding.questions import AgentQuestion, PendingQuestion
    from cowork.coding.turns import RunningTurn
    from cowork.factory import events
    from cowork.factory.event_stream import append_event
    from cowork.factory.records import launch_pick
    from tests.factory.tray_setup import OWNER, set_state
    from tests.support.coding.service_fakes import FakeEngine, service_with

    uri = factory_home.db_uri
    run_factory_migrations(db_uri=uri)
    page = write(db_uri=uri).page_id
    append_event(db_uri=uri, event=events.SessionLaunching(
        user_id=OWNER, project_id="alpha", session_id=WRITER, harness="codex_engine", source="launcher",
        data=events.SessionLaunchingData(name="Engine", flow_agent="coordinator", mode="manual", started_by="user",
                                         launch=launch_pick(launched=events.HarnessPick(harness="codex_engine", mode="manual"))),
    ))
    set_state(db_uri=uri, state="working", blocking=True)
    service = service_with(factory_home.home, FakeEngine(), factory_db_uri=uri)
    session = task(code=service.store, project="alpha", name=WRITER)
    question = PendingQuestion(questions=[AgentQuestion(id="branch", question="Which branch?")])
    session.pending_question = question
    session.queued_instructions = [QueuedInstruction(id=str(i), prompt=f"Other input {i}") for i in range(ahead)]
    service.store.save_session(session)
    native_inputs = []
    delayed = SteerOutcome()

    def steer(turn, prompt, attachments):
        native_inputs.append((turn, prompt))
        if action == "reject":
            raise RuntimeError("Codex rejected the steer.")
        return delayed if action in {"refuse_before_end", "refuse_after_end", "accept_after_end"} else None

    engine = SimpleNamespace(steer=steer)
    running = RunningTurn(engine=engine, turn_id="active-turn", thread=threading.current_thread())
    monkeypatch.setattr(engine_plan_go, "desktop_code_service", lambda **_: service)
    service._running[WRITER] = running
    try:
        note = add_note(client=library_api, page_id=page)
        response = send(client=library_api, page_id=page, notes=[note])
        persisted = service.get_session(WRITER)
        assert persisted.pending_question == question
        queue = persisted.queued_instructions
        assert len(queue) == 20
        if ahead == 20:
            assert response.status_code == 422 and response.json()["detail"] == "queue_full"
            assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]
            return
        assert response.status_code == 200, response.text
        assert response.json()["delivered"] == "queued"
        added = queue[-1]
        row = _row(uri, response.json()["send_id"])
        assert (added.id, added.factory_input.tray_send_id) == (row.engine_instruction_id, row.send_id)
        if action == "remove":
            service.remove_queued_turn(WRITER, added.id)
            service.engine_events.drain(session_id=WRITER)
            returned = _row(uri, row.send_id)
            assert (returned.state, returned.reason) == ("returned", "removed_by_user")
            assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]
            return
        set_state(db_uri=uri, state="working")
        service.store.update_session(WRITER, lambda current: setattr(current, "pending_question", None))
        if action == "reject":
            with pytest.raises(RuntimeError, match="Codex rejected"):
                service.steer_queued_turn(WRITER, added.id)
            assert not running.tray_input and not running.pending_tray_steers
            assert service.get_session(WRITER).queued_instructions[-1].id == added.id
            return
        if action.endswith("_after_end"):
            service.store.append_event(WRITER, _agent_started(session, "active-turn", None))
        service.steer_queued_turn(WRITER, added.id)
        assert native_inputs == [("active-turn", added.prompt)]
        if action in {"refuse_before_end", "refuse_after_end", "accept_after_end"}:
            assert not running.tray_input
            if action.endswith("_after_end"):
                service._running.pop(WRITER)
                running.final_tray_reply = "The turn's final answer."
                source(code=service.store, session=session, title="Turn finished", turn_id="active-turn",
                       phase="completed", data={"factory_terminal_status": "completed"})
            accepted = action == "accept_after_end"
            delayed.settle(accepted)
            receipt = service.events(WRITER).items[-1]
            service.engine_events.drain(session_id=WRITER)
            settled = _row(uri, row.send_id)
            if accepted:
                assert (receipt.title, settled.state, settled.reply) == ("Follow-up delivered", "answered", "The turn's final answer.")
                assert running.tray_input
            else:
                assert receipt.title == "Follow-up not delivered" and "factory_tray_reply" not in receipt.data
                assert not running.tray_input and running.final_tray_reply is None
                assert (settled.state, settled.reason, settled.reply) == ("returned", "not_delivered", None)
                assert tray_notes(client=library_api, page_id=page) == [note["note_id"]]
            assert not running.pending_tray_steers
            return
        assert running.tray_input
        receipt = service.events(WRITER).items[-1]
        assert (receipt.title, receipt.data["factory_steer_turn_id"]) == ("Follow-up", "active-turn")
        assert (receipt.data["factory_tray_instruction"], receipt.data["factory_tray_send"]) == (added.id, row.send_id)
    finally:
        service._running.pop(WRITER, None)
        service.close_all()


def test_engine_start_failure_applies_only_to_the_claimed_send(factory_home, factory_work_item_project):
    uri, project = factory_home.db_uri, factory_work_item_project
    run_factory_migrations(db_uri=uri)
    code = CodingStore(factory_home.home / "coding")
    agent = task(code=code, project=project)
    launch_engine(db=factory_home, task=agent, coordinator=True)
    send_id, _, instruction = _queued(uri=uri, project=project, user="user", session_id=agent.id, harness="codex_engine")
    other, _, _ = _queued(uri=uri, project=project, user="user", session_id=agent.id, harness="codex_engine")
    source(code=code, session=agent, type=EventType.error, title="Coding agent failed", phase="failed",
           data={"factory_tray_send": send_id, "factory_tray_instruction": instruction})
    EngineEventAdapter(db_uri=uri, store=code).drain(session_id=agent.id)
    failed = _row(uri, send_id)
    assert (failed.state, failed.reason, failed.reading_turn_index) == ("needs_attention", "turn_error", None)
    assert _row(uri, other).state == "next_step"


@pytest.mark.parametrize(("tray_input", "final", "expected"), [
    (False, "Private answer to an ordinary turn.", None),
    (True, None, None),
    (True, "The answer from this turn.", "The answer from this turn."),
])
def test_engine_keeps_only_the_final_assistant_reply_of_the_tray_turn(tray_input, final, expected):
    import threading
    from types import SimpleNamespace

    from cowork.coding.engines.codex_events import map_codex_notification
    from cowork.coding.turns import RunningTurn, TurnExecutor

    def message(turn_id, phase, text):
        return map_codex_notification("item/completed", {
            "turnId": turn_id, "item": {"id": str(uuid4()), "type": "agentMessage", "phase": phase, "text": text},
        })

    events = [message("turn", "commentary", "I'll read the page.")]
    if final is not None:
        events.append(message("turn", "final_answer", final))
    events += [message("another", "final_answer", "Another turn's answer."),
               map_codex_notification("turn/completed", {"turn": {"id": "turn", "status": "completed"}})]
    engine = SimpleNamespace(events=lambda turn: iter(events))
    running = RunningTurn(engine=engine, turn_id="turn", thread=threading.current_thread(), tray_input=tray_input)
    executor = TurnExecutor(runtimes=None, store=None, running={"session": running}, state_lock=threading.Lock(),
                            get_session=lambda _: None, emit=lambda *_: None, run_next_queued=lambda *_: None,
                            deliver_pending_steer=lambda *_: None)
    _, end, _ = executor._collect_events("session", engine, "turn", start_recorded=True)
    assert "factory_tray_reply" not in end.data
    assert running.final_tray_reply == expected


def test_preceding_engine_turn_can_end_while_the_queue_acceptance_is_being_committed(
    factory_home, library_api, handoff_held, monkeypatch,
):
    from cowork.factory import events
    from cowork.factory.event_stream import append_event

    uri = factory_home.db_uri
    run_factory_migrations(db_uri=uri)
    page = write(db_uri=uri).page_id
    launch(db_uri=uri, harness="codex_engine")
    code = FakeCode()
    ended_at = []

    def queue_while_ending(session_id, prompt, *, factory_input):
        assert _row(uri, factory_input.tray_send_id).state == "sending"
        end = append_event(db_uri=uri, event=events.TurnEnded(
            user_id="owner", project_id="alpha", session_id=session_id, work_item_id="wi_12",
            harness="codex_engine", source="engine", data=events.TurnEndedData(turn_index=1, reason="stop"),
        ))
        ended_at.append(end.row.at)

    monkeypatch.setattr(code, "queue_turn", queue_while_ending)
    monkeypatch.setattr(engine_plan_go, "desktop_code_service", lambda **_: code)
    response = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)])
    assert response.status_code == 200, response.text
    waiting = _row(uri, response.json()["send_id"])
    assert (waiting.state, waiting.check_due_at) == ("next_step", ended_at[0] + timedelta(minutes=10))


@pytest.mark.parametrize("blocked_by", ["factory", "question", "approval", "back_to_tray"])
def test_idle_engine_waits_for_the_human_and_releases_the_original_send_once(
    factory_home, library_api, handoff_held, monkeypatch, blocked_by,
):
    from types import SimpleNamespace

    from cowork.factory.tray_native import wake_engine_sends
    from tests.factory.tray_setup import set_state

    uri = factory_home.db_uri
    run_factory_migrations(db_uri=uri)
    page = write(db_uri=uri).page_id
    launch(db_uri=uri, harness="codex_engine")
    set_state(db_uri=uri, state="idle", blocking=blocked_by == "factory")
    code = FakeCode()
    code.turn_running = False
    runtime = SimpleNamespace(pending_question=object() if blocked_by in {"question", "back_to_tray"} else None,
                              pending_approval=object() if blocked_by == "approval" else None)
    monkeypatch.setattr(code, "get_session", lambda _: runtime)
    monkeypatch.setattr(engine_plan_go, "desktop_code_service", lambda **_: code)
    monkeypatch.setattr(engine_wrap_up, "desktop_code_service", lambda **_: code)
    monkeypatch.setattr(engine_wrap_up, "desktop_credentials", lambda: CREDENTIALS)
    response = send(client=library_api, page_id=page, notes=[add_note(client=library_api, page_id=page)])
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer["delivered"] == "queued"
    held = _row(uri, answer["send_id"])
    assert (held.state, held.reason, held.check_due_at, held.engine_instruction_id) == ("next_step", "needs_you", None, None)
    wake_engine_sends(db_uri=uri)
    assert code.turns == code.queue == []
    if blocked_by == "back_to_tray":
        with write_transaction(db_uri=uri) as db:
            db.get(LibraryTraySendRow, held.send_id).state = "returned"
    runtime.pending_question = runtime.pending_approval = None
    set_state(db_uri=uri, state="idle")
    wake_engine_sends(db_uri=uri)
    wake_engine_sends(db_uri=uri)
    if blocked_by == "back_to_tray":
        assert code.turns == []
        return
    turn, = code.turns
    assert (turn[0], turn[-1].tray_send_id) == (WRITER, held.send_id)
    assert _row(uri, held.send_id).state == "read"
