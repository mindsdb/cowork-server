import hashlib
from concurrent.futures import ThreadPoolExecutor

import pytest

from tests.support.coding.service_fakes import CREDS, FakeEngine, repository, service_with, wait_for_run_to_follow, wait_for_status
from cowork.api.v1.endpoints import coding
from cowork.coding.contracts import ApprovalDecision, EventType, InputReference, ModeTurnRequest, PermissionMode, SessionCreateRequest, SessionStatus
from cowork.coding.control_errors import StateConflict
from cowork.coding.control_models import RunStatus
from cowork.coding.engines.base import EngineSessionConfig
from cowork.coding.engines.codex_config import prepare_launch
from cowork.coding.questions import QuestionResponse
from cowork.coding.store import CodingStore
from test_coding_command_approvals import METHOD, request
from test_coding_questions import PARAMS


class QuestionEngine(FakeEngine):
    def __init__(self):
        super().__init__()
        self.next_question = False
        self.answers = []
        self.configs = []

    def open_session(self, **kwargs):
        runtime = super().open_session(**kwargs)
        self.configs.append(kwargs['config'])
        original = runtime.events
        def events(turn_id):
            if self.next_question:
                self.next_question = False
                self.answers.append(kwargs['approval_handler']('item/tool/requestUserInput', PARAMS))
            yield from original(turn_id)
        runtime.events = events
        return runtime


def task(tmp_path):
    engine = QuestionEngine()
    service = service_with(tmp_path, engine)
    created = service.create_session(SessionCreateRequest(path=str(repository(tmp_path)), prompt='Plan a timer', task_mode='plan', permission_mode='full_access'), CREDS, 'fake', 'fake-model')
    wait_for_status(service, created.id, SessionStatus.completed)
    return service, engine, wait_for_run_to_follow(service, created.id)


def test_question_persists_until_answer_then_continues_without_permission_grant(tmp_path):
    service, engine, created = task(tmp_path)
    engine.next_question = True
    service.submit_turn(created.id, 'Ask about layout', CREDS)
    wait_for_status(service, created.id, SessionStatus.awaiting_approval)
    pending = service.get_session(created.id).pending_question
    assert pending
    with pytest.raises(StateConflict, match='question'):
        service.steer(created.id, 'Do something else')
    service.answer_question(created.id, pending.id, QuestionResponse(answers={'layout': ['Compact']}))
    wait_for_status(service, created.id, SessionStatus.completed)
    current = service.get_session(created.id)
    assert current.pending_question is None
    assert current.command_approval_grants == []
    assert current.task_mode == 'plan'
    assert engine.answers == [{'answers': {'layout': {'answers': ['Compact']}}}]
    assert any('Layout: Compact' in event.text for event in service.events(created.id).items)


def test_stop_while_question_pending_and_stale_answer(tmp_path):
    service, engine, created = task(tmp_path)
    engine.next_question = True
    service.submit_turn(created.id, 'Ask', CREDS)
    wait_for_status(service, created.id, SessionStatus.awaiting_approval)
    pending = service.get_session(created.id).pending_question
    service.cancel(created.id)
    wait_for_status(service, created.id, SessionStatus.cancelled)
    assert service.get_session(created.id).pending_question is None
    with pytest.raises(KeyError):
        service.answer_question(created.id, pending.id, QuestionResponse(answers={'layout': ['Compact']}))
    assert engine.answers == [{'answers': {}}]


def test_restart_clears_questions_that_no_longer_have_a_live_reader(tmp_path):
    service, engine, created = task(tmp_path)
    engine.next_question = True
    service.submit_turn(created.id, 'Ask', CREDS)
    wait_for_status(service, created.id, SessionStatus.awaiting_approval)
    service.prepare_shutdown()
    reloaded = CodingStore(service.root).load_session(created.id)
    assert reloaded.pending_question is None
    assert reloaded.status == SessionStatus.interrupted


def test_approve_plan_is_fenced_and_keeps_execution_permissions(tmp_path):
    service, engine, created = task(tmp_path)
    assert engine.configs[0].task_mode == 'plan'
    with pytest.raises(StateConflict, match='changed'):
        service.submit_mode_turn(created.id, ModeTurnRequest(prompt='Build', task_mode='build', expected_event_count=0), CREDS)
    assert service.get_session(created.id).task_mode == 'plan'
    service.submit_mode_turn(created.id, ModeTurnRequest(prompt='Build the plan', task_mode='build', expected_event_count=created.event_count), CREDS)
    wait_for_status(service, created.id, SessionStatus.completed)
    assert service.get_session(created.id).task_mode == 'build'
    assert engine.configs[-1].permission_mode == PermissionMode.full_access
    assert engine.configs[-1].task_mode == 'build'


def test_a_windows_mode_turn_leaves_the_tasks_permission_alone(tmp_path, monkeypatch):
    """Only a Factory plan's go passes ``submit_mode_turn`` a permission, so one in a window's request does nothing."""
    service, engine, created = task(tmp_path)
    held = {'permission_mode': PermissionMode.full_access, 'network_access': True, 'command_approval_grants': ['npm test']}
    service.store.update_session(created.id, lambda current: [setattr(current, *item) for item in held.items()])
    monkeypatch.setattr(coding, '_service', lambda: service)
    monkeypatch.setattr(coding, '_settings', lambda session, scope: None)
    monkeypatch.setattr(coding, '_credentials', lambda settings, scope: CREDS)
    body = ModeTurnRequest.model_validate({
        'prompt': 'Build the plan', 'task_mode': 'build', 'expected_event_count': service.get_session(created.id).event_count,
        'permission_mode': 'supervised', 'network_access': False, 'command_approval_grants': [],
    })
    coding.submit_mode_turn(created.id, body, session=None, scope=None)
    wait_for_status(service, created.id, SessionStatus.completed)
    current = service.get_session(created.id)
    assert current.task_mode == 'build'
    assert {name: getattr(current, name) for name in held} == held
    assert engine.configs[-1].permission_mode == PermissionMode.full_access


def test_failed_start_restores_plan_mode(tmp_path, monkeypatch):
    service, _, created = task(tmp_path)
    submit = service._submit_turn
    def fail(*_, **__): raise RuntimeError('cannot start')
    monkeypatch.setattr(service, '_submit_turn', fail)
    with pytest.raises(RuntimeError, match='cannot start'):
        service.submit_mode_turn(created.id, ModeTurnRequest(prompt='Build', task_mode='build', expected_event_count=created.event_count), CREDS)
    restored = service.get_session(created.id)
    assert restored.task_mode == 'plan'
    assert restored.status == SessionStatus.completed
    assert restored.run_status == 'completed'
    monkeypatch.setattr(service, '_submit_turn', submit)
    service.submit_mode_turn(created.id, ModeTurnRequest(prompt='Build', task_mode='build', expected_event_count=restored.event_count), CREDS)
    wait_for_status(service, created.id, SessionStatus.completed)
    assert service.get_session(created.id).task_mode == 'build'


@pytest.mark.parametrize('failure', ['missing', 'changed'])
def test_rejected_mode_attachment_does_not_allocate_a_run_and_can_retry(tmp_path, failure):
    service, engine, created = task(tmp_path)
    attachment = tmp_path / 'requirements.txt'
    attachment.write_text('original requirements', encoding='utf-8')
    reference = InputReference(
        name=attachment.name, path=str(attachment),
        content_hash=hashlib.sha256(attachment.read_bytes()).hexdigest(),
    )
    if failure == 'missing':
        attachment.unlink()
    else:
        attachment.write_text('changed requirements', encoding='utf-8')
    original_runs = {run.id for run in service.control.store.list_runs()}
    original_workspaces = service.control.store.list_workspaces(created.run_id)
    original_prompts = list(engine.prompts)

    for _ in range(2):
        current = service.get_session(created.id)
        with pytest.raises(ValueError, match='unavailable|changed'):
            service.submit_mode_turn(created.id, ModeTurnRequest(
                prompt='Build the plan', task_mode='build',
                expected_event_count=current.event_count, attachments=[reference],
            ), CREDS)
        restored = service.get_session(created.id)
        assert restored.task_mode == 'plan'
        assert restored.status == created.status
        assert restored.run_id == created.run_id
        assert restored.runtime_epoch == created.runtime_epoch
        assert restored.last_error == created.last_error
        assert {run.id for run in service.control.store.list_runs()} == original_runs
        assert service.control.store.list_workspaces(created.run_id) == original_workspaces
        assert engine.prompts == original_prompts

    attachment.write_text('original requirements', encoding='utf-8')
    service.submit_mode_turn(created.id, ModeTurnRequest(
        prompt='Build the plan', task_mode='build',
        expected_event_count=restored.event_count, attachments=[reference],
    ), CREDS)
    wait_for_status(service, created.id, SessionStatus.completed)
    built = wait_for_run_to_follow(service, created.id)
    assert built.task_mode == 'build'
    assert built.run_id != created.run_id
    assert built.runtime_epoch == created.runtime_epoch + 1
    assert len(service.control.store.list_runs()) == len(original_runs) + 1
    assert engine.attachments[-1][0].path == str(attachment)


def test_worker_start_failure_keeps_the_new_run_failed_and_restores_mode(tmp_path, monkeypatch):
    service, _, created = task(tmp_path)
    original_runs = {run.id for run in service.control.store.list_runs()}

    def fail_start(_thread):
        raise RuntimeError('worker could not start')

    monkeypatch.setattr('cowork.coding.service_turns.threading.Thread.start', fail_start)
    with pytest.raises(RuntimeError, match='worker could not start'):
        service.submit_mode_turn(created.id, ModeTurnRequest(
            prompt='Build the plan', task_mode='build', expected_event_count=created.event_count,
        ), CREDS)
    failed = service.get_session(created.id)
    assert failed.task_mode == 'plan'
    assert failed.status == SessionStatus.failed
    assert failed.run_id != created.run_id
    assert service.control.store.get_run(failed.run_id).status == 'failed'
    assert len(service.control.store.list_runs()) == len(original_runs) + 1


def test_plan_launch_cannot_write_or_escalate_even_with_full_access_default(tmp_path):
    launch = prepare_launch(EngineSessionConfig(model='gpt', permission_mode=PermissionMode.full_access, task_mode='plan', network_access=True), tmp_path, 'http://127.0.0.1:1234', platform='linux')
    assert launch.approval_policy == 'never'
    assert launch.sandbox_policy['type'] == 'readOnly'
    assert launch.thread_params['sandbox'] == 'read-only'


def test_immediate_command_cannot_change_mode_or_reserve_a_run(tmp_path):
    service, _, created = task(tmp_path)
    with pytest.raises(ValueError, match='run this command without changing mode'):
        service.submit_mode_turn(created.id, ModeTurnRequest(
            prompt='/status', task_mode='build', expected_event_count=created.event_count,
        ), CREDS)
    assert service.get_session(created.id) == created


def test_mode_turn_validates_the_target_mode_before_changing_state(tmp_path):
    service, _, created = task(tmp_path)
    service.submit_mode_turn(created.id, ModeTurnRequest(
        prompt='Build', task_mode='build', expected_event_count=created.event_count,
    ), CREDS)
    wait_for_status(service, created.id, SessionStatus.completed)
    built = wait_for_run_to_follow(service, created.id)
    with pytest.raises(ValueError, match='Finish planning'):
        service.submit_mode_turn(created.id, ModeTurnRequest(
            prompt='/review', task_mode='plan', expected_event_count=built.event_count,
        ), CREDS)
    assert service.get_session(created.id) == built


def test_question_after_turn_ends_does_not_strand_a_reader(tmp_path):
    service, _, created = task(tmp_path)
    # A raise here would end the engine client's only reader, so the
    # question goes unanswered instead.
    assert service._requests_for_session(created.id)('item/tool/requestUserInput', PARAMS) == {'answers': {}}
    assert service.get_session(created.id).pending_question is None


def test_an_approval_that_cannot_be_shown_is_declined_not_raised(tmp_path, monkeypatch):
    service, _, created = task(tmp_path)

    def broken(*_args, **_kwargs):
        raise RuntimeError('store unavailable')

    monkeypatch.setattr(service.approvals, 'begin_request', broken)

    handler = service._requests_for_session(created.id)
    assert handler('item/commandExecution/requestApproval', {'command': 'pwd'}) == {'decision': 'decline'}


@pytest.mark.parametrize("kind", ["approval", "question"])
@pytest.mark.parametrize("failure_stage", ["open", "answer"])
def test_saved_input_survives_task_run_write_failure(tmp_path, monkeypatch, kind, failure_stage):
    service, engine, created = task(tmp_path)
    engine.block_until_release = True
    engine.release_timeout = 30
    service.submit_turn(created.id, "Continue the task", CREDS)
    failure_status = RunStatus.awaiting_approval if failure_stage == "open" else RunStatus.running
    failures = []
    save_run = service.control.store.save_run

    def fail_projection(run):
        if run.status == failure_status:
            failures.append(run.status)
            raise OSError("Task Run write failed")
        return save_run(run)

    monkeypatch.setattr(service.control.store, "save_run", fail_projection)
    try:
        if kind == "approval":
            handle = service.approvals.begin_request(created.id, METHOD, request())
            pending = service.get_session(created.id).pending_approval
            assert pending and pending.allow_session
            current = service.resolve_approval(created.id, pending.id, ApprovalDecision.approve_session)
            assert current.pending_approval is None and len(current.command_approval_grants) == 1
            assert handle.future.result(timeout=1) == {"decision": "accept"}
        else:
            handle = service.questions.begin_request(created.id, PARAMS)
            pending = service.get_session(created.id).pending_question
            assert pending
            response = QuestionResponse(answers={"layout": ["Compact"]})
            current = service.answer_question(created.id, pending.id, response)
            assert current.pending_question is None
            assert handle.future.result(timeout=1) == response.engine_payload()
        assert failures == [failure_status]
    finally:
        engine.release_events.set()
    wait_for_status(service, created.id, SessionStatus.completed)
    assert wait_for_run_to_follow(service, created.id).run_status == RunStatus.completed


def test_finished_turn_refuses_answer_to_withdrawn_question(tmp_path):
    service, engine, created = task(tmp_path)
    engine.block_until_release = True
    engine.release_timeout = 30
    service.submit_turn(created.id, "Continue", CREDS)
    try:
        handle = service.questions.begin_request(created.id, PARAMS)
        pending = service.get_session(created.id).pending_question
        assert pending
    finally:
        engine.release_events.set()
    wait_for_status(service, created.id, SessionStatus.completed)
    with pytest.raises(KeyError, match="no longer waiting"):
        service.answer_question(created.id, pending.id, QuestionResponse(answers={"layout": ["Compact"]}))
    assert handle.future.result(timeout=1) == {"answers": {}}
    handle.withdraw()
    handle.withdraw()
    assert all(event.title != "Your answers" for event in service.events(created.id).items)


@pytest.mark.parametrize("shutdown", [False, True], ids=["stop", "shutdown"])
def test_pending_approval_records_who_closed_the_task(tmp_path, shutdown):
    service, engine, created = task(tmp_path)
    engine.block_until_release = True
    engine.release_timeout = 30
    service.submit_turn(created.id, "Continue", CREDS)
    try:
        handle = service.approvals.begin_request(created.id, METHOD, request())
        pending = service.get_session(created.id).pending_approval
        assert pending
        if shutdown:
            service.prepare_shutdown()
        else:
            service.cancel(created.id)
        assert handle.future.result(timeout=1) == {"decision": "decline"}
        _, closed = [event for event in service.events(created.id).items if event.data.get("approvalId") == pending.id]
        if shutdown:
            assert closed.type == EventType.command_result
            assert closed.data == {"approvalId": pending.id, "status": "withdrawn"}
        else:
            assert closed.type == EventType.approval
            # Stop's own deny is tagged, so no reader takes it for the person's.
            assert closed.data == {"approvalId": pending.id, "decision": "deny", "status": "cancelled"}
    finally:
        engine.release_events.set()
    wait_for_status(service, created.id, SessionStatus.interrupted if shutdown else SessionStatus.cancelled)


def test_failed_deadline_start_records_system_failure(tmp_path, monkeypatch):
    service, engine, created = task(tmp_path)
    engine.block_until_release = True
    engine.release_timeout = 30
    service.submit_turn(created.id, "Continue", CREDS)

    def fail_start(_timer):
        raise RuntimeError("could not start timer")

    monkeypatch.setattr("cowork.coding.approvals.threading.Timer.start", fail_start)
    try:
        with pytest.raises(RuntimeError, match="could not start timer"):
            service.approvals.begin_request(created.id, METHOD, request())
        assert service.get_session(created.id).pending_approval is None
        opened, failed = [event for event in service.events(created.id).items if "approvalId" in event.data]
        assert failed.data == {"approvalId": opened.data["approvalId"], "status": "failed"}
        assert failed.title == "Approval failed"
        with pytest.raises(KeyError):
            service.resolve_approval(created.id, opened.data["approvalId"], ApprovalDecision.approve_once)
    finally:
        engine.release_events.set()
    wait_for_status(service, created.id, SessionStatus.completed)


def test_turn_cannot_finish_between_validating_and_saving_approval(tmp_path, monkeypatch):
    service, engine, created = task(tmp_path)
    engine.block_until_release = True
    engine.release_timeout = 30
    service.submit_turn(created.id, "Continue", CREDS)
    append = service.store.append_event

    def can_finish_turn():
        # TurnExecutor holds this lock while saving completion and releasing the turn.
        if not service._lock.acquire(blocking=False):
            return False
        service._lock.release()
        return True

    def append_with_competing_finish(session_id, event, update=None):
        if event.type == EventType.approval and event.phase == "pending":
            with ThreadPoolExecutor(max_workers=1) as pool:
                assert not pool.submit(can_finish_turn).result(timeout=2)
        return append(session_id, event, update)

    monkeypatch.setattr(service.store, "append_event", append_with_competing_finish)
    try:
        handle = service.approvals.begin_request(created.id, METHOD, request())
        assert service.get_session(created.id).status == SessionStatus.awaiting_approval
        handle.withdraw()
    finally:
        engine.release_events.set()
    completed = wait_for_status(service, created.id, SessionStatus.completed)
    assert completed.pending_approval is None


def test_private_answers_never_enter_history(tmp_path):
    service, engine, created = task(tmp_path)
    private = {**PARAMS, 'questions': [{**PARAMS['questions'][0], 'isSecret': True}]}
    import threading
    engine.block_until_release = True
    service.submit_turn(created.id, 'Ask privately', CREDS)
    result = []
    handler = service._requests_for_session(created.id)
    reader = threading.Thread(target=lambda: result.append(handler('item/tool/requestUserInput', private)))
    reader.start()
    wait_for_status(service, created.id, SessionStatus.awaiting_approval)
    pending = service.get_session(created.id).pending_question
    service.answer_question(created.id, pending.id, QuestionResponse(answers={'layout': ['private-value-123']}))
    reader.join(timeout=1)
    engine.release_events.set()
    wait_for_status(service, created.id, SessionStatus.completed)
    assert result == [{'answers': {'layout': {'answers': ['private-value-123']}}}]
    assert 'private-value-123' not in service.events(created.id).model_dump_json()
    assert '[private answer]' in service.events(created.id).model_dump_json()


@pytest.mark.parametrize("field", ["long_labels", "duplicate_labels", "padded_label", "invalid_id"])
def test_unrepresentable_question_is_declined_without_logging_input_or_ending_turn(tmp_path, monkeypatch, caplog, field):
    marker = "private-marker"
    question = {"id": "layout", "question": "Choose a layout"}
    if field == "invalid_id":
        question["id"] = marker + "x" * 129
    else:
        prefix = marker + "x" * 512
        labels = {
            "long_labels": [prefix + "A", prefix + "B"],
            "duplicate_labels": [marker, marker],
            "padded_label": [marker + " ", "Other"],
        }
        question["options"] = [{"label": label} for label in labels[field]]
    monkeypatch.setitem(PARAMS, "questions", [question])
    service, engine, created = task(tmp_path)
    engine.next_question = True
    service.submit_turn(created.id, "Ask", CREDS)

    wait_for_status(service, created.id, SessionStatus.completed)
    assert engine.answers == [{"answers": {}}]
    assert service.get_session(created.id).pending_question is None
    assert marker not in caplog.text
