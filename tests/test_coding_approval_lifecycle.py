from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import pytest

from cowork import capability_tokens
from tests.support.coding.service_fakes import CREDS, FakeEngine, repository, service_with, wait_for_status, wait_for_turn_thread
from cowork.coding.approvals import MCP_ELICITATION_METHOD, PERMISSIONS_METHOD, SITE_METHOD, ApprovalBroker, engine_reply
from cowork.coding.control_errors import StateConflict
from cowork.coding.contracts import (
    ApprovalDecision, CodingEvent, CodingSession, EventType, PermissionMode, SessionCreateRequest, SessionStatus,
    SessionUpdateRequest,
)
from cowork.coding.project_models import ProjectCreateRequest, ProjectFolder
from cowork.coding.store import CodingStore
from test_coding_command_approvals import METHOD, request
from test_coding_questions import PARAMS


class ApprovalEngine(FakeEngine):
    """Exercise the real turn -> approval -> store -> resume lifecycle."""

    next_request: dict | None = None
    next_method: str = METHOD
    # Runs on the turn thread just before the engine asks for approval.
    before_request = None

    def __init__(self):
        super().__init__()
        self.decisions: list[dict[str, str]] = []
        self.closed_fork_connections: list[str] = []
        self.discarded_forks: list[str] = []

    def open_session(self, **kwargs):
        runtime = super().open_session(**kwargs)
        if kwargs["config"].fork_from_thread_id:
            runtime._session_id = "forked-" + kwargs["config"].fork_from_thread_id
            runtime.close = lambda: self.closed_fork_connections.append(runtime.session_id)
        runtime.discard_unpublished_fork = self.discarded_forks.append
        original = runtime.events

        def events(turn_id):
            params, self.next_request = self.next_request, None
            if params:
                if self.before_request:
                    self.before_request()
                self.decisions.append(kwargs["approval_handler"](self.next_method, params))
            yield from original(turn_id)

        runtime.events = events
        return runtime


def make_task(
    tmp_path: Path, permission_mode: PermissionMode = PermissionMode.supervised, *,
    engine_id: str = "fake", folder: Path | None = None, in_project: bool = False, additional_dirs: tuple[Path, ...] = (),
):
    repo = folder or repository(tmp_path)
    engine = ApprovalEngine()
    engine.id = engine_id
    service = service_with(tmp_path, engine)
    location = {"path": str(repo)}
    if in_project:
        project = service.projects.create(ProjectCreateRequest(
            name="Fork with connections", folders=[ProjectFolder(id="repo", name="Repo", path=str(repo))],
            default_engine_id=engine.id, default_model="fake-model",
        ))
        location = {"project_id": project.id}
    task = service.create_session(
        SessionCreateRequest(
            **location, prompt="Approval test", permission_mode=permission_mode,
            additional_dirs=[str(path) for path in additional_dirs],
        ),
        CREDS, engine.id, "fake-model",
    )
    task = wait_for_status(service, task.id, SessionStatus.completed)
    # The turn reads completed before its thread lets go of the task in
    # ``service._running``. A test that patches ``_running`` could otherwise
    # save the finishing turn and put it back, leaving the task busy for good.
    wait_for_turn_thread(task.id)
    assert task.id not in service._running
    return service, engine, task


def approve(service, engine, task_id, decision=ApprovalDecision.approve_session):
    engine.next_request = request()
    service.submit_turn(task_id, "Run the command", CREDS)
    wait_for_status(service, task_id, SessionStatus.awaiting_approval)
    pending = service.get_session(task_id).pending_approval
    assert pending and pending.allow_session
    service.resolve_approval(task_id, pending.id, decision)
    wait_for_status(service, task_id, SessionStatus.completed)
    assert service.get_session(task_id).pending_approval is None
    return engine.decisions[-1]


def test_similar_command_completes_without_another_approval_and_survives_reload(tmp_path):
    service, engine, task = make_task(tmp_path)
    assert approve(service, engine, task.id) == {"decision": "accept"}
    assert len(service.get_session(task.id).command_approval_grants) == 1
    engine.next_request = request("npm test -- --reporter=verbose")
    service.submit_turn(task.id, "Run the similar command", CREDS)
    wait_for_status(service, task.id, SessionStatus.completed)
    assert engine.decisions == [{"decision": "accept"}, {"decision": "accept"}]

    reloaded = CodingStore(service.root)
    broker = ApprovalBroker(
        lambda *_: pytest.fail("matching command should not prompt again"), lambda *_: None,
        lambda task_id: reloaded.load_session(task_id).command_approval_grants,
    )
    assert broker.request(task.id, METHOD, request("npm test -- --reporter=verbose")) == {"decision": "accept"}
    assert not (service.root / "codex-home" / "rules").exists()


@pytest.mark.parametrize("decision", [ApprovalDecision.approve_once, ApprovalDecision.deny])
def test_once_and_deny_never_persist_a_rule(tmp_path, decision):
    service, engine, task = make_task(tmp_path)
    assert approve(service, engine, task.id, decision) == {"decision": "accept" if decision == ApprovalDecision.approve_once else "decline"}
    assert service.get_session(task.id).command_approval_grants == []
    approve(service, engine, task.id, ApprovalDecision.deny)


def test_forks_do_not_inherit_grants_even_if_the_command_is_identical(tmp_path):
    service, engine, task = make_task(tmp_path)
    approve(service, engine, task.id)
    child = service.fork_session(task.id, CREDS)
    assert child.command_approval_grants == []
    assert service.get_session(task.id).command_approval_grants
    assert approve(service, engine, child.id) == {"decision": "accept"}


@pytest.mark.parametrize("fail_first_save", [False, True])
def test_expired_approval_survives_reopening_without_granting_the_action(tmp_path, monkeypatch, fail_first_save):
    service, engine, task = make_task(tmp_path)
    monkeypatch.setattr(service.approvals, "_timeout", 0)
    save = service.store.save_session
    pending_id = None
    failed = False

    def save_session(session, **kwargs):
        nonlocal pending_id, failed
        if session.pending_approval is not None:
            pending_id = session.pending_approval.id
        elif fail_first_save and pending_id and not failed:
            failed = True
            raise OSError("interrupted while saving the cleared approval")
        save(session, **kwargs)

    monkeypatch.setattr(service.store, "save_session", save_session)
    engine.next_request = request()
    service.submit_turn(task.id, "Run the command", CREDS)
    wait_for_status(service, task.id, SessionStatus.completed)

    reloaded = CodingStore(service.root)
    session = reloaded.load_session(task.id)
    entries = [event for event in reloaded.events_after(task.id) if "approvalId" in event.data]
    opened, expired = entries
    assert failed == fail_first_save
    assert expired.title == "Approval expired"
    assert expired.type == EventType.command_result and expired.phase == "failed"
    assert expired.data == {"approvalId": opened.data["approvalId"], "status": "expired"}
    assert session.pending_approval is None and session.command_approval_grants == []
    assert engine.decisions == [{"decision": "decline"}]
    with pytest.raises(KeyError, match="no longer pending"):
        service.resolve_approval(task.id, opened.data["approvalId"], ApprovalDecision.approve_session)


@pytest.mark.parametrize("question_closes_first", [False, True])
def test_task_waits_until_both_pending_inputs_close(tmp_path, question_closes_first):
    service, engine, task = make_task(tmp_path)
    engine.block_until_release = True
    engine.release_timeout = 30
    service.submit_turn(task.id, "Continue", CREDS)
    try:
        approval = service.approvals.begin_request(task.id, METHOD, request())
        question = service.questions.begin_request(task.id, PARAMS)
        first, last = (question, approval) if question_closes_first else (approval, question)
        first.abandon()
        waiting = service.get_session(task.id)
        assert waiting.status == SessionStatus.awaiting_approval
        assert (waiting.pending_approval is not None) == question_closes_first
        assert (waiting.pending_question is None) == question_closes_first
        last.abandon()
        assert service.get_session(task.id).status == SessionStatus.running
    finally:
        engine.release_events.set()
    wait_for_status(service, task.id, SessionStatus.completed)


def test_a_turn_that_ends_withdraws_the_site_card_it_left_and_the_line_behind_it(tmp_path):
    service, engine, task = make_task(tmp_path)
    engine.block_until_release = True
    engine.release_timeout = 30
    service.submit_turn(task.id, "Continue", CREDS)
    try:
        site = service.approvals.begin_request(task.id, SITE_METHOD, {"site": "example.net"})
        behind = service.approvals.begin_request(task.id, METHOD, request())
        card = service.get_session(task.id).pending_approval
        assert card.kind == "site" and card.session_rule == "example.net"
    finally:
        engine.release_events.set()
    assert site.future.result(timeout=10) == behind.future.result(timeout=10) == {"decision": "decline"}
    wait_for_turn_thread(task.id)
    current = service.get_session(task.id)
    assert current.status == SessionStatus.completed and current.pending_approval is None
    records = [event for event in service.store.events_after(task.id) if event.data.get("approvalId")]
    # No one answered the card, so its record says withdrawn, and the command behind it was never on show.
    assert [(event.data["approvalId"], event.data.get("status")) for event in records] == [
        (card.id, None), (card.id, "withdrawn"),
    ]
    # A command that outlives the turn gets no card.
    with pytest.raises(RuntimeError, match="no longer accepting approvals"):
        service._requests_for_session(task.id).ask(SITE_METHOD, {"site": "example.net"})
    assert service.get_session(task.id).pending_approval is None


def test_a_close_that_fails_at_the_turns_end_still_lets_the_queue_move_on(tmp_path, monkeypatch, caplog):
    service, engine, task = make_task(tmp_path)
    engine.block_until_release = True
    engine.release_timeout = 30

    def fail(_task):
        raise OSError("disk unavailable")

    monkeypatch.setattr(service.turns, "_close_approvals", fail)
    turns = len(engine.prompts)
    service.submit_turn(task.id, "Continue", CREDS)
    service.queue_turn(task.id, "Then this")
    engine.release_events.set()
    deadline = time.monotonic() + 10
    while len(engine.prompts) < turns + 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    assert engine.prompts[turns:] == ["Continue", "Then this"]
    wait_for_status(service, task.id, SessionStatus.completed)
    wait_for_turn_thread(task.id)
    assert "Could not close the approvals" in caplog.text


def test_always_allow_on_a_site_covers_that_site_until_the_permissions_change(tmp_path):
    service, engine, task = make_task(tmp_path)
    engine.block_until_release = True
    engine.release_timeout = 30
    service.submit_turn(task.id, "Continue", CREDS)
    try:
        site = service.approvals.begin_request(task.id, SITE_METHOD, {"site": "example.net"})
        service.resolve_approval(task.id, service.get_session(task.id).pending_approval.id, ApprovalDecision.approve_session)
        assert site.future.result(timeout=5) == {"decision": "accept"}
        again = service.approvals.begin_request(task.id, SITE_METHOD, {"site": "example.net"})
        assert again.future.result(timeout=5) == {"decision": "accept"}
        other = service.approvals.begin_request(task.id, SITE_METHOD, {"site": "example.org"})
        assert not other.future.done()
        other.abandon()
    finally:
        engine.release_events.set()
    wait_for_status(service, task.id, SessionStatus.completed)
    wait_for_turn_thread(task.id)
    service.update_session_config(task.id, SessionUpdateRequest(permission_mode=PermissionMode.workspace))
    assert service.get_session(task.id).command_approval_grants == []


@pytest.mark.parametrize("turn_already_finished", [False, True])
def test_engine_withdrawal_prevents_a_late_grant_and_survives_reload(tmp_path, turn_already_finished):
    service, engine, task = make_task(tmp_path)
    engine.block_until_release = True
    engine.release_timeout = 30
    service.submit_turn(task.id, "Continue", CREDS)
    try:
        approval = service.approvals.begin_request(task.id, METHOD, request())
        pending = service.get_session(task.id).pending_approval
        if turn_already_finished:
            engine.release_events.set()
            wait_for_status(service, task.id, SessionStatus.completed)
        approval.withdraw()
        approval.withdraw()
        assert approval.future.result(timeout=1) == {"decision": "decline"}
        with pytest.raises(KeyError, match="no longer pending"):
            service.resolve_approval(task.id, pending.id, ApprovalDecision.approve_session)
        reopened = CodingStore(service.root)
        current = reopened.load_session(task.id)
        assert current.pending_approval is None and not current.command_approval_grants
        assert current.status == (SessionStatus.completed if turn_already_finished else SessionStatus.running)
        opened, closed = [event for event in reopened.events_after(task.id) if event.data.get("approvalId") == pending.id]
        assert opened.phase == "pending"
        assert closed.title == "Approval withdrawn" and closed.data["status"] == "withdrawn"
        assert closed.type == EventType.command_result and closed.phase == "failed"
    finally:
        engine.release_events.set()


@pytest.mark.parametrize("remembered", [False, True])
def test_late_approval_after_stop_cannot_reopen_a_card_or_use_a_grant(tmp_path, remembered):
    service, engine, task = make_task(tmp_path)
    if remembered:
        assert approve(service, engine, task.id) == {"decision": "accept"}
        assert service.get_session(task.id).command_approval_grants
    engine.block_until_release = True
    engine.release_timeout = 30
    service.submit_turn(task.id, "Continue", CREDS)
    try:
        service.cancel(task.id)
        # Stop's mark declines the request before a card opens or a remembered grant is read.
        late = service._requests_for_session(task.id).begin(METHOD, request())
        assert late.future.result(timeout=5) == {"decision": "decline"}
        assert service.get_session(task.id).pending_approval is None
    finally:
        engine.release_events.set()


@pytest.mark.parametrize("in_project", [False, True], ids=["folder", "project"])
def test_fork_while_codex_approval_waits_keeps_parent_and_child_independent(tmp_path, in_project, monkeypatch):
    repo = repository(tmp_path)
    docs = repo / "docs"
    docs.mkdir()
    (docs / "draft.txt").write_text("working draft", encoding="utf-8")
    reference = tmp_path / "reference"
    reference.mkdir()
    service, engine, parent = make_task(
        tmp_path, engine_id="codex", in_project=in_project, folder=repo, additional_dirs=(docs, reference),
    )
    approve(service, engine, parent.id)
    engine.next_request = request("git status")
    service.submit_turn(parent.id, "Inspect the checkout", CREDS)
    pending = wait_for_status(service, parent.id, SessionStatus.awaiting_approval).pending_approval
    assert pending
    open_runtime = engine.open_session

    def report_usage_during_fork(**kwargs):
        if kwargs["config"].fork_from_thread_id:
            service.store.append_event(parent.id, CodingEvent(type=EventType.usage, data={"totalTokens": 15}))
        return open_runtime(**kwargs)

    monkeypatch.setattr(engine, "open_session", report_usage_during_fork)
    try:
        child = service.fork_session(parent.id, CREDS)
        assert child.engine_session_id == "forked-" + parent.engine_session_id
        child_config = engine.configs[-1]
        assert child_config.session_id == child.id
        assert child_config.inference_api_key != engine.configs[0].inference_api_key
        assert child_config.project_linked is False
        assert child.pending_approval is None
        assert child.command_approval_grants == []
        assert child.workspace_path != parent.workspace_path
        assert (Path(child.workspace_path) / "docs" / "draft.txt").read_text(encoding="utf-8") == "working draft"
        assert child.additional_dirs == [str(reference)]
        assert child_config.additional_dirs == (str(reference),)
        assert engine.closed == 0
        assert engine.closed_fork_connections == [child.engine_session_id]
        assert engine.discarded_forks == []
        assert service.get_session(parent.id).pending_approval == pending
        # An identical request from the child has its own card and decision.
        engine.next_request = request("git status")
        service.submit_turn(child.id, "Inspect the copied checkout", CREDS)
        child_approval = wait_for_status(service, child.id, SessionStatus.awaiting_approval).pending_approval
        assert child_approval and child_approval.id != pending.id
        assert engine.existing_ids[-1] == child.engine_session_id
        assert engine.configs[-1].project_linked is in_project
        service.resolve_approval(child.id, child_approval.id, ApprovalDecision.deny)
        wait_for_status(service, child.id, SessionStatus.completed)
        assert service.get_session(parent.id).pending_approval == pending
    finally:
        service.resolve_approval(parent.id, pending.id, ApprovalDecision.approve_once)
        wait_for_status(service, parent.id, SessionStatus.completed)
    assert engine.decisions == [{"decision": "accept"}, {"decision": "decline"}, {"decision": "accept"}]


@pytest.mark.parametrize("change", ["answer", "new_event", "discard_failure"])
def test_changed_approval_or_history_during_fork_discards_the_partial_child(tmp_path, monkeypatch, caplog, change):
    service, engine, parent = make_task(tmp_path, engine_id="codex")
    (Path(parent.workspace_path) / "README.md").write_text("uncommitted parent changes", encoding="utf-8")
    engine.next_request = request()
    service.submit_turn(parent.id, "Run the command", CREDS)
    pending = wait_for_status(service, parent.id, SessionStatus.awaiting_approval).pending_approval
    assert pending
    open_runtime = engine.open_session

    def answer_during_fork(**kwargs):
        opened = open_runtime(**kwargs)
        if kwargs["config"].fork_from_thread_id:
            if change == "discard_failure":
                def fail_discard(thread_id):
                    engine.discarded_forks.append(thread_id)
                    raise OSError("Codex disconnected during discard")

                opened.discard_unpublished_fork = fail_discard
            if change != "new_event":
                service.resolve_approval(parent.id, pending.id, ApprovalDecision.approve_once)
            else:
                service.store.append_event(parent.id, CodingEvent(type=EventType.agent_message, text="New output"))
        return opened

    monkeypatch.setattr(engine, "open_session", answer_during_fork)
    with pytest.raises(StateConflict, match="approval or task history changed"):
        service.fork_session(parent.id, CREDS)

    child_config = engine.configs[-1]
    assert child_config.session_id != parent.id
    assert not (service.workspaces.snapshots_root / child_config.session_id).exists()
    assert child_config.session_id not in service.store._states
    assert not Path(engine.opened_workspaces[-1]).exists()
    assert child_config.session_id not in service.runtimes._runtimes
    assert engine.discarded_forks == engine.closed_fork_connections == ["forked-" + parent.engine_session_id]
    if change == "discard_failure":
        assert any(
            getattr(record, "event", None) == "coding_fork_discard_failed"
            and record.thread_id == engine.discarded_forks[0] and record.task_id == child_config.session_id
            for record in caplog.records
        )
    assert {session.id for session in service.store.list_sessions()} == {parent.id}
    assert {task.id for task in service.control.store.list_tasks()} == {parent.task_id}
    if change == "new_event":
        assert service.get_session(parent.id).pending_approval == pending
        service.resolve_approval(parent.id, pending.id, ApprovalDecision.approve_once)
    wait_for_status(service, parent.id, SessionStatus.completed)
    assert engine.decisions == [{"decision": "accept"}]


def test_live_fork_refuses_an_additional_directory_that_contains_the_parent_workspace(tmp_path):
    projects = tmp_path / "projects"
    projects.mkdir()
    repo = repository(projects)
    service, engine, parent = make_task(tmp_path, engine_id="codex", folder=repo, additional_dirs=(projects,))
    engine.next_request = request()
    service.submit_turn(parent.id, "Inspect the checkout", CREDS)
    pending = wait_for_status(service, parent.id, SessionStatus.awaiting_approval).pending_approval
    try:
        with pytest.raises(StateConflict, match="additional directory that overlaps its workspace"):
            service.fork_session(parent.id, CREDS)
        assert {task.id for task in service.control.store.list_tasks()} == {parent.task_id}
    finally:
        service.resolve_approval(parent.id, pending.id, ApprovalDecision.deny)
    wait_for_status(service, parent.id, SessionStatus.completed)


def test_pending_approval_cannot_fork_into_the_same_unversioned_folder(tmp_path):
    folder = tmp_path / "plain-folder"
    folder.mkdir()
    service, engine, parent = make_task(tmp_path, engine_id="codex", folder=folder)
    engine.next_request = request()
    service.submit_turn(parent.id, "Inspect the plain folder", CREDS)
    pending = wait_for_status(service, parent.id, SessionStatus.awaiting_approval).pending_approval
    assert pending
    try:
        with pytest.raises(StateConflict, match="Finish the active turn.*no starting commit"):
            service.fork_session(parent.id, CREDS)
        assert len(service.control.store.list_tasks()) == 1
    finally:
        service.resolve_approval(parent.id, pending.id, ApprovalDecision.deny)
        wait_for_status(service, parent.id, SessionStatus.completed)


def test_idle_fork_discards_only_the_child_when_its_history_cannot_be_saved(tmp_path, monkeypatch):
    service, engine, parent = make_task(tmp_path)
    child_threads = []

    def fail_history_copy(source_id, child, **_kwargs):
        assert source_id == parent.id
        child_threads.append(child.engine_session_id)
        raise OSError("history unavailable")

    monkeypatch.setattr(service.store, "copy_event_history", fail_history_copy)
    with pytest.raises(OSError, match="history unavailable"):
        service.fork_session(parent.id, CREDS)
    assert len(child_threads) == 1 and child_threads[0] != parent.engine_session_id
    assert engine.discarded_forks == child_threads
    assert {item.id for item in service.store.list_sessions()} == {parent.id}


def test_published_fork_survives_writer_close_error(tmp_path, monkeypatch, caplog):
    service, engine, parent = make_task(tmp_path, engine_id="codex")
    engine.next_request = request()
    service.submit_turn(parent.id, "Run the command", CREDS)
    pending = wait_for_status(service, parent.id, SessionStatus.awaiting_approval).pending_approval
    original_open = engine.open_session

    def open_with_close_error(**kwargs):
        opened = original_open(**kwargs)
        if kwargs["config"].fork_from_thread_id:
            def close():
                engine.closed_fork_connections.append(opened.session_id)
                raise OSError("pipe already closed")

            opened.close = close
        return opened

    monkeypatch.setattr(engine, "open_session", open_with_close_error)
    try:
        child = service.fork_session(parent.id, CREDS)
        fork_config = engine.configs[-1]
        assert engine.closed_fork_connections == [child.engine_session_id]
        assert engine.discarded_forks == []
        assert child.id not in service.runtimes._runtimes
        assert capability_tokens.verify(token=fork_config.inference_api_key, purpose="inference") is None
        assert service.get_session(child.id).engine_session_id == child.engine_session_id
        assert Path(child.workspace_path).is_dir()
        assert service.control.store.get_task(child.task_id).id == child.task_id
        assert any(getattr(record, "event", None) == "coding_fork_writer_close_failed" for record in caplog.records)
        service.submit_turn(child.id, "Continue the fork", CREDS)
        wait_for_status(service, child.id, SessionStatus.completed)
        assert engine.existing_ids[-1] == child.engine_session_id
        assert service.get_session(parent.id).pending_approval == pending
    finally:
        service.resolve_approval(parent.id, pending.id, ApprovalDecision.deny)
        wait_for_status(service, parent.id, SessionStatus.completed)


def test_parent_runs_queued_instruction_when_approval_is_answered_during_fork(tmp_path, monkeypatch):
    service, engine, parent = make_task(tmp_path, engine_id="codex")
    wait_for_turn_thread(parent.id)
    engine.next_request = request()
    service.submit_turn(parent.id, "Run the command", CREDS)
    pending = wait_for_status(service, parent.id, SessionStatus.awaiting_approval).pending_approval
    assert pending
    service.queue_turn(parent.id, "Report the result")
    turn_thread = service._running[parent.id].thread
    engine.started.clear()
    open_runtime = engine.open_session

    def finish_parent_during_fork(**kwargs):
        child_runtime = open_runtime(**kwargs)
        if kwargs["config"].fork_from_thread_id:
            service.resolve_approval(parent.id, pending.id, ApprovalDecision.approve_once)
            wait_for_status(service, parent.id, SessionStatus.completed)
            # Give the finishing worker the chance to drain its queue while
            # the fork still owns the parent's maintenance reservation.
            turn_thread.join(timeout=0.25)
        return child_runtime

    monkeypatch.setattr(engine, "open_session", finish_parent_during_fork)
    with pytest.raises(StateConflict, match="approval or task history changed"):
        service.fork_session(parent.id, CREDS)

    assert engine.started.wait(timeout=3), "The parent never started its queued instruction"
    completed = wait_for_status(service, parent.id, SessionStatus.completed)
    assert engine.prompts.count("Report the result") == 1
    assert completed.queued_instructions == []
    assert all(event.title != "Queued instruction could not start" for event in service.events(parent.id).items)


@pytest.mark.parametrize("change", [
    {"permission_mode": PermissionMode.workspace}, {"network_access": True}, {"additional_dirs": []},
])
def test_permission_changes_revoke_grants_but_model_changes_do_not(tmp_path, change):
    service, engine, task = make_task(tmp_path)
    if "additional_dirs" in change:
        folder = tmp_path / "extra"
        folder.mkdir()
        change = {"additional_dirs": [str(folder)]}
    approve(service, engine, task.id)
    updated = service.update_session_config(task.id, SessionUpdateRequest(model="another-model"))
    assert updated.command_approval_grants
    updated = service.update_session_config(task.id, SessionUpdateRequest(**change))
    assert updated.command_approval_grants == []
    assert approve(service, engine, task.id) == {"decision": "accept"}


def test_failed_grant_save_does_not_authorize_or_remember_command(tmp_path, monkeypatch):
    service, engine, task = make_task(tmp_path)
    engine.next_request = request()
    service.submit_turn(task.id, "Run the command", CREDS)
    wait_for_status(service, task.id, SessionStatus.awaiting_approval)
    pending = service.get_session(task.id).pending_approval
    original = service.store.save_session

    def fail_grant_save(session, **kwargs):
        if session.command_approval_grants:
            raise OSError("disk full")
        return original(session, **kwargs)

    monkeypatch.setattr(service.store, "save_session", fail_grant_save)
    with pytest.raises(OSError, match="disk full"):
        service.resolve_approval(task.id, pending.id, ApprovalDecision.approve_session)
    wait_for_status(service, task.id, SessionStatus.completed)
    assert engine.decisions == [{"decision": "decline"}]
    assert service.get_session(task.id).command_approval_grants == []


@pytest.mark.parametrize("method, params", [
    (METHOD, request()),
    ("item/fileChange/requestApproval", {"reason": "Append hello to README.md"}),
])
def test_read_only_task_declines_every_request_without_a_card(tmp_path, method, params):
    service, engine, task = make_task(tmp_path, PermissionMode.read_only)
    engine.next_method, engine.next_request = method, params
    service.submit_turn(task.id, "Add the line hello to the end of README.md", CREDS)
    wait_for_status(service, task.id, SessionStatus.completed)

    assert engine.decisions == [{"decision": "decline"}]
    events = service.events(task.id).items
    assert not [event for event in events if event.type == EventType.approval]
    refusal = next(event for event in events if event.type == EventType.command_result)
    assert refusal.phase == "failed"
    assert refusal.title == "Declined: this task is Read only"
    assert "Switch the task to Ask for approval" in refusal.text
    assert service.get_session(task.id).command_approval_grants == []


def test_an_approval_that_arrives_after_stop_is_declined_without_a_card(tmp_path):
    service, engine, task = make_task(tmp_path)
    # Stop lands after its clearing pass and before Codex sees the interrupt.
    engine.before_request = lambda: setattr(service._running[task.id], "cancel_requested", True)
    engine.next_request = request()
    service.submit_turn(task.id, "Run the command", CREDS)
    wait_for_status(service, task.id, SessionStatus.cancelled)

    assert engine.decisions == [{"decision": "decline"}]
    assert not [event for event in service.events(task.id).items if event.type == EventType.approval]
    assert service.get_session(task.id).pending_approval is None


def test_read_only_task_ignores_a_remembered_always_allow(tmp_path):
    service, engine, task = make_task(tmp_path)
    approve(service, engine, task.id, ApprovalDecision.approve_session)
    grants = service.get_session(task.id).command_approval_grants
    assert grants
    # Reach Read only with the grant still stored, as no supported path can,
    # so the refusal does not depend on a mode change clearing it first.
    service.store.update_session(task.id, lambda current: setattr(current, "permission_mode", PermissionMode.read_only))
    assert service.get_session(task.id).command_approval_grants == grants

    for script in ("npm test", "npm test -- --reporter=verbose"):
        engine.next_request = request(script)
        service.submit_turn(task.id, "Run the command again", CREDS)
        wait_for_status(service, task.id, SessionStatus.completed)
    assert engine.decisions[1:] == [{"decision": "decline"}, {"decision": "decline"}]


#: Codex asking before an MCP tool call (openai-codex 0.147.0 sends this shape).
TOOL_CALL = {
    "serverName": "linear", "threadId": "thread", "mode": "form", "requestedSchema": {"type": "object", "properties": {}},
    "message": 'Allow the linear MCP server to run tool "issue_create"?',
    "_meta": {
        "codex_approval_kind": "mcp_tool_call", "tool_title": "Create issue",
        "tool_params": {"title": "Fix login", "team": "ENG", "note": "Authorization: Bearer secret-token"},
    },
}


#: Codex asking to widen its sandbox (openai-codex 0.147.0 sends this shape).
NETWORK_ASK = {
    "cwd": "/work", "itemId": "item", "threadId": "thread", "turnId": "turn", "startedAtMs": 1,
    "reason": "Fetch the package index", "permissions": {"network": {"enabled": True}},
}


def run_turn(service, engine, task_id, method, params):
    engine.next_method, engine.next_request = method, params
    service.submit_turn(task_id, "Go ahead", CREDS)


def test_an_mcp_tool_approval_names_the_tool_and_answers_codex_with_an_action(tmp_path):
    service, engine, task = make_task(tmp_path)
    run_turn(service, engine, task.id, MCP_ELICITATION_METHOD, TOOL_CALL)
    wait_for_status(service, task.id, SessionStatus.awaiting_approval)
    pending = service.get_session(task.id).pending_approval
    assert (pending.title, pending.allow_session) == ("Run the Create issue tool", False)
    # The card shows the call's arguments, with secrets redacted.
    assert pending.detail.startswith('Allow the linear MCP server to run tool "issue_create"?\n\nArguments: {"note": ')
    assert pending.detail.endswith('"team": "ENG", "title": "Fix login"}')
    assert "Bearer [redacted]" in pending.detail and "secret-token" not in pending.detail
    service.resolve_approval(task.id, pending.id, ApprovalDecision.approve_once)
    wait_for_status(service, task.id, SessionStatus.completed)
    assert engine.decisions == [{"action": "accept"}]


@pytest.mark.parametrize(("permission_mode", "params"), [
    (PermissionMode.read_only, TOOL_CALL),
    # Cowork shows no form for an MCP server's own question, in any mode.
    (PermissionMode.supervised, {**TOOL_CALL, "_meta": None}),
])
def test_a_declined_mcp_elicitation_answers_codex_with_an_action_and_no_card(tmp_path, permission_mode, params):
    service, engine, task = make_task(tmp_path, permission_mode)
    run_turn(service, engine, task.id, MCP_ELICITATION_METHOD, params)
    wait_for_status(service, task.id, SessionStatus.completed)
    assert engine.decisions == [{"action": "decline"}]
    assert not [event for event in service.events(task.id).items if event.type == EventType.approval]


def test_approval_replies_match_the_bundled_codex_schema(tmp_path):
    jsonschema = pytest.importorskip("jsonschema")
    codex_cli_bin = pytest.importorskip("codex_cli_bin")
    binary = next(iter(sorted((Path(codex_cli_bin.__file__).parent / "bin").glob("codex*"))), None)
    if binary is None:
        pytest.skip("no bundled Codex binary")
    (tmp_path / "home").mkdir()
    subprocess.run(
        [str(binary), "app-server", "generate-json-schema", "--out", str(tmp_path / "schema")],
        check=True, capture_output=True, timeout=120, env={**os.environ, "CODEX_HOME": str(tmp_path / "home")},
    )
    tool_reply = json.loads((tmp_path / "schema" / "McpServerElicitationRequestResponse.json").read_text())
    for decision in ("accept", "decline"):
        jsonschema.validate(engine_reply(MCP_ELICITATION_METHOD, decision), tool_reply)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"decision": "accept"}, tool_reply)
    grant = json.loads((tmp_path / "schema" / "PermissionsRequestApprovalResponse.json").read_text())
    for decision in ("accept", "decline"):
        jsonschema.validate(engine_reply(PERMISSIONS_METHOD, decision, NETWORK_ASK), grant)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"decision": "accept"}, grant)


@pytest.mark.parametrize(("decision", "reply"), [
    (ApprovalDecision.approve_once, {"permissions": {"network": {"enabled": True}}}),
    (ApprovalDecision.deny, {"permissions": {}}),
])
def test_a_sandbox_permission_ask_answers_codex_with_a_grant(tmp_path, decision, reply):
    service, engine, task = make_task(tmp_path)
    run_turn(service, engine, task.id, PERMISSIONS_METHOD, NETWORK_ASK)
    wait_for_status(service, task.id, SessionStatus.awaiting_approval)
    pending = service.get_session(task.id).pending_approval
    assert (pending.title, pending.detail) == ("Grant additional access", "Fetch the package index")
    service.resolve_approval(task.id, pending.id, decision)
    wait_for_status(service, task.id, SessionStatus.completed)
    assert engine.decisions == [reply]


def test_a_read_only_task_grants_no_sandbox_permission(tmp_path):
    service, engine, task = make_task(tmp_path, PermissionMode.read_only)
    run_turn(service, engine, task.id, PERMISSIONS_METHOD, NETWORK_ASK)
    wait_for_status(service, task.id, SessionStatus.completed)
    assert engine.decisions == [{"permissions": {}}]
    assert [event.title for event in service.events(task.id).items if event.type == EventType.command_result] == [
        "Declined: this task is Read only",
    ]


def factory_task(tmp_path, *, reads_only: bool):
    service, engine, task = make_task(tmp_path, PermissionMode.read_only)

    def own(current):
        current.factory_owned, current.factory_reads_only = True, reads_only

    service.store.update_session(task.id, own)
    return service, engine, task


def test_a_factory_agent_that_writes_no_code_stays_read_only(tmp_path, monkeypatch):
    service, _engine, task = factory_task(tmp_path, reads_only=True)
    for mode in (PermissionMode.supervised, PermissionMode.workspace, PermissionMode.full_access):
        with pytest.raises(ValueError, match="stays Read only"):
            service.update_session_config(task.id, SessionUpdateRequest(permission_mode=mode))
        # A pick made while a turn runs waits for the next turn, so it is refused as well.
        with monkeypatch.context() as running:
            running.setitem(service._running, task.id, object())
            with pytest.raises(ValueError, match="stays Read only"):
                service.update_session_config(task.id, SessionUpdateRequest(permission_mode=mode))
    unchanged = service.get_session(task.id)
    assert (unchanged.permission_mode, unchanged.next_permission_mode) == (PermissionMode.read_only, None)
    assert service.update_session_config(task.id, SessionUpdateRequest(model="another-model")).model == "another-model"


@pytest.mark.parametrize(("factory_owned", "task_mode", "permission_mode", "stored", "reaches"), [
    (True, "plan", PermissionMode.full_access, True, False), (True, "build", PermissionMode.full_access, False, True),
    (True, "build", PermissionMode.supervised, True, False), (False, "plan", PermissionMode.full_access, True, True),
    (False, "build", PermissionMode.supervised, True, True), (False, "build", PermissionMode.supervised, False, False),
])
def test_a_factory_agents_sandbox_reaches_the_network_only_in_a_full_access_build(
    factory_owned, task_mode, permission_mode, stored, reaches,
):
    """An ordinary task follows its network setting. A Factory agent's setting counts for nothing."""
    task = CodingSession(
        id="build", title="Build", engine_id="codex", engine_adapter_version="1", model="gpt", source_path="/parser",
        workspace_path="/parser", workspace_kind="direct_folder", factory_owned=factory_owned, task_mode=task_mode,
        permission_mode=permission_mode, network_access=stored,
    )
    assert task.effective_network_access is reaches


def test_a_factory_writer_switched_to_read_only_can_switch_back(tmp_path):
    # A Build, Debug or Review agent's Read only is the person's own pause.
    service, _engine, task = factory_task(tmp_path, reads_only=False)
    for mode in (PermissionMode.supervised, PermissionMode.read_only, PermissionMode.supervised):
        assert service.update_session_config(task.id, SessionUpdateRequest(permission_mode=mode)).permission_mode == mode


def test_a_factory_agents_read_only_refusal_offers_no_switch(tmp_path):
    service, engine, task = factory_task(tmp_path, reads_only=True)
    run_turn(service, engine, task.id, METHOD, request())
    wait_for_status(service, task.id, SessionStatus.completed)
    refusal = next(event for event in service.events(task.id).items if event.type == EventType.command_result)
    assert refusal.text == "Cowork declined the agent's request (Run command). This Factory agent reads only."
