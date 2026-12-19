"""Capability tokens (cowork.capability_tokens) and the per-session
``inference`` token each Code mode engine session gets from RuntimeManager."""
from __future__ import annotations

import threading

import pytest

from cowork import capability_tokens
from cowork.coding.approvals import ApprovalBroker
from cowork.coding.contracts import CodingSession, SessionCreateRequest, SessionStatus, WorkspaceKind
from cowork.coding.engines.registry import CodingEngineRegistry
from cowork.coding.runtime import RuntimeManager
from tests.support.coding.service_fakes import CREDS, FakeEngine, repository, service_with, wait_for_status


@pytest.fixture(autouse=True)
def empty_store(monkeypatch):
    monkeypatch.setattr(capability_tokens, "_records", {})


class TestStore:
    def test_a_minted_token_verifies_for_its_purpose_and_owner(self):
        token = capability_tokens.mint(purpose="inference", session_id="session-1")
        record = capability_tokens.verify(token=token, purpose="inference")
        assert record == capability_tokens.CapabilityRecord(purpose="inference", session_id="session-1")

    def test_each_mint_is_a_new_token(self):
        first = capability_tokens.mint(purpose="inference", session_id="session-1")
        second = capability_tokens.mint(purpose="inference", session_id="session-1")
        assert first != second
        assert len(first) >= 32

    @pytest.mark.parametrize("token", [None, "", "not-a-token"])
    def test_an_unknown_token_verifies_as_nothing(self, token):
        capability_tokens.mint(purpose="inference", session_id="session-1")
        assert capability_tokens.verify(token=token, purpose="inference") is None

    def test_a_token_of_another_purpose_is_refused(self):
        token = capability_tokens.mint(purpose="hooks", session_id="session-1")
        assert capability_tokens.verify(token=token, purpose="inference") is None

    def test_a_revoked_token_is_refused(self):
        token = capability_tokens.mint(purpose="inference", session_id="session-1")
        assert capability_tokens.revoke(token=token) is True
        assert capability_tokens.verify(token=token, purpose="inference") is None
        assert capability_tokens.revoke(token=token) is False

    def test_revoking_a_session_revokes_only_its_tokens(self):
        first = capability_tokens.mint(purpose="inference", session_id="session-1")
        second = capability_tokens.mint(purpose="inference", session_id="session-1")
        other = capability_tokens.mint(purpose="inference", session_id="session-2")

        assert capability_tokens.revoke_session(session_id="session-1") == 2
        assert capability_tokens.verify(token=first, purpose="inference") is None
        assert capability_tokens.verify(token=second, purpose="inference") is None
        assert capability_tokens.verify(token=other, purpose="inference") is not None
        assert capability_tokens.revoke_session(session_id="session-1") == 0

    def test_a_factory_record_is_never_a_claude_tab(self):
        scope = capability_tokens.SessionScope(
            db_uri="sqlite:///unused.db", user_id="user", project_id="project", work_item_id=None,
            harness="codex_engine", flow_agent="build", launch_mode=None,
        )
        token = capability_tokens.mint(purpose="hooks", session_id="session-1", scope=scope)

        assert capability_tokens.lookup(token=token, db_uri=scope.db_uri).anthropic_tab is None
        assert capability_tokens.anthropic_status(session_id="session-1", db_uri=scope.db_uri, generation=1) == (True, True)
        assert capability_tokens.revoke_session(session_id="session-1", db_uri=scope.db_uri) == 1
        assert capability_tokens.lookup(token=token, db_uri=scope.db_uri) is None

    def test_the_store_holds_no_raw_token(self):
        token = capability_tokens.mint(purpose="inference", session_id="session-1")
        stored = repr(capability_tokens._records)
        assert token not in stored
        assert token.encode() not in capability_tokens._records
        assert all(len(digest) == 32 for digest in capability_tokens._records)

    def test_hosted_inference_retry_preserves_a_bound_grant_and_its_close_deadline(self):
        session_id = "hosted-registration-retry"
        tab = capability_tokens.AnthropicTab(task_id=session_id, generation=1)
        scope = capability_tokens.SessionScope(
            db_uri="sqlite:///unused.db", user_id="user", project_id="project", work_item_id=None,
            harness="claude_code", flow_agent="build", launch_mode="mindshub", launch_seq=1,
        )
        token = capability_tokens.mint(purpose="inference", session_id=session_id, anthropic_tab=tab)
        minted = capability_tokens.anthropic_registration(token=token, db_uri=scope.db_uri)
        hashes = {"inference": capability_tokens.token_digest(token=token)}

        def register():
            capability_tokens.register_hashes(session_id=session_id, scope=scope, hashes=hashes, anthropic_tab=tab)
            return capability_tokens.anthropic_registration(token=token, db_uri=scope.db_uri)

        bound = register()
        assert bound.registration_id != minted.registration_id
        assert register().registration_id == bound.registration_id
        capability_tokens.revoke_session(session_id=session_id, db_uri=scope.db_uri, launch_seq=1)
        closing = capability_tokens.anthropic_registration(token=token, db_uri=scope.db_uri)
        assert closing.expires_at is not None
        assert register() is closing
        assert capability_tokens.revoke(token=token)
        with pytest.raises(PermissionError):
            register()


class _FailingEngine(FakeEngine):
    def __init__(self) -> None:
        super().__init__()
        self.fail_open = False

    def open_session(self, **kwargs):
        runtime = super().open_session(**kwargs)
        if self.fail_open:
            raise RuntimeError("app-server failed to start")
        return runtime


def _completed_task(tmp_path, engine):
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repository(tmp_path)), prompt="Fix the timer"),
        CREDS, "fake", "fake-model",
    )
    wait_for_status(service, created.id, SessionStatus.completed)
    return service, created


def _live(token: str) -> capability_tokens.CapabilityRecord | None:
    return capability_tokens.verify(token=token, purpose="inference")


class TestEngineSessions:
    def test_each_engine_session_gets_its_own_inference_token(self, tmp_path):
        engine = FakeEngine()
        service, created = _completed_task(tmp_path, engine)

        token = engine.configs[-1].inference_api_key
        assert _live(token) == capability_tokens.CapabilityRecord(purpose="inference", session_id=created.id)
        # The user's MindsHub key never stands in for it.
        assert token != CREDS.minds_api_key

    def test_closing_the_session_revokes_its_token(self, tmp_path):
        engine = FakeEngine()
        service, created = _completed_task(tmp_path, engine)
        token = engine.configs[-1].inference_api_key

        service.runtimes.close_session(created.id)

        assert _live(token) is None

    def test_a_reopened_session_gets_a_new_token_and_the_old_one_dies(self, tmp_path):
        engine = FakeEngine()
        service, created = _completed_task(tmp_path, engine)
        first = engine.configs[-1].inference_api_key

        service.runtimes.close_session(created.id)
        service.runtimes.open(service.get_session(created.id), CREDS)
        second = engine.configs[-1].inference_api_key

        assert second != first
        assert _live(first) is None
        assert _live(second) is not None

    def test_a_runtime_that_closed_itself_loses_its_token_when_discarded(self, tmp_path):
        engine = FakeEngine()
        service, created = _completed_task(tmp_path, engine)
        token = engine.configs[-1].inference_api_key
        runtime = service.runtimes.open(service.get_session(created.id), CREDS)

        runtime.close()
        service.runtimes.discard_if_closed(created.id, runtime)

        assert _live(token) is None

    def test_a_failed_open_revokes_the_token_it_minted(self, tmp_path):
        engine = _FailingEngine()
        service, created = _completed_task(tmp_path, engine)
        service.runtimes.close_session(created.id)
        engine.fail_open = True

        with pytest.raises(RuntimeError, match="app-server failed to start"):
            service.runtimes.open(service.get_session(created.id), CREDS)

        assert _live(engine.configs[-1].inference_api_key) is None
        assert capability_tokens._records == {}

    def test_shutting_down_revokes_every_token(self, tmp_path):
        engine = FakeEngine()
        service, created = _completed_task(tmp_path, engine)
        token = engine.configs[-1].inference_api_key

        service.runtimes.close_all()

        assert _live(token) is None


def _manager(*, tmp_path, engine: FakeEngine) -> RuntimeManager:
    """A runtime manager of its own, so no task's turn thread touches the
    runtimes these tests open and close."""
    registry = CodingEngineRegistry()
    registry.register(engine)
    return RuntimeManager(tmp_path / "coding", registry, lambda _session_id: lambda *_args: {})


def _session(*, tmp_path) -> CodingSession:
    return CodingSession(
        id="session-1",
        title="Task",
        engine_id=FakeEngine.id,
        engine_adapter_version="1",
        model="fake-model",
        source_path=str(tmp_path / "source"),
        workspace_path=str(tmp_path / "workspace"),
        workspace_kind=WorkspaceKind.git_worktree,
        skill_roots=[],
    )


class TestRuntimeManagerRevokes:
    @pytest.mark.parametrize("waiting", [False, True], ids=["idle-parent", "waiting-parent"])
    def test_fork_writer_survives_shutdown_until_rollback(self, tmp_path, monkeypatch, waiting):
        engine = FakeEngine()
        manager = _manager(tmp_path=tmp_path, engine=engine)
        parent = _session(tmp_path=tmp_path)
        parent.engine_session_id = "parent-thread"
        child = parent.model_copy(update={"id": "child", "engine_session_id": None})
        if waiting:
            parent.pending_approval = ApprovalBroker.describe("item/commandExecution/requestApproval", {})

        # A different runtime closing confirms shutdown reached the live writers.
        other = manager.open(parent.model_copy(update={"id": "other"}), CREDS)
        other_closed = threading.Event()
        monkeypatch.setattr(other, "close", other_closed.set)
        open_session = engine.open_session
        disposals = []

        def record_writer(**kwargs):
            opened = open_session(**kwargs)
            config = kwargs["config"]
            if config.fork_from_thread_id:
                opened._session_id = "new-child"

            def discard(thread_id):
                disposals.append((thread_id, opened.is_closed, _live(config.inference_api_key) is not None))

            opened.discard_unpublished_fork = discard
            return opened

        monkeypatch.setattr(engine, "open_session", record_writer)
        shutdown = threading.Thread(target=manager.close_all)
        with manager.session_lock(parent.id), pytest.raises(ValueError, match="parent changed"):
            with manager.fork_thread(parent=parent, child=child, credentials=CREDS) as fork_id:
                shutdown.start()
                assert other_closed.wait(timeout=3)
                assert shutdown.is_alive()
                raise ValueError("parent changed")
        shutdown.join(timeout=3)
        assert not shutdown.is_alive()
        assert fork_id != parent.engine_session_id
        assert disposals == [(fork_id, False, True)]
        assert engine.closed == 1
        assert not capability_tokens._records

    @pytest.mark.parametrize("returned_id,discard_fails", [("new-child", False), ("new-child", True), ("parent", False)])
    def test_shutdown_discards_only_the_unpublished_fork(self, tmp_path, monkeypatch, returned_id, discard_fails):
        engine = FakeEngine()
        manager = _manager(tmp_path=tmp_path, engine=engine)
        original_open = engine.open_session
        discarded = []

        def open_while_shutting_down(**kwargs):
            opened = original_open(**kwargs)
            opened._session_id = returned_id

            def discard(thread_id):
                assert not opened.is_closed
                assert _live(engine.configs[-1].inference_api_key) is not None
                discarded.append(thread_id)
                if discard_fails:
                    raise OSError("discard interrupted")

            opened.discard_unpublished_fork = discard
            manager.close_all()
            return opened

        monkeypatch.setattr(engine, "open_session", open_while_shutting_down)
        child = _session(tmp_path=tmp_path)
        with manager.session_lock(child.id), pytest.raises(RuntimeError, match="shutting down"):
            manager.open_locked(child, CREDS, fork_from_thread_id="parent")

        assert discarded == (["new-child"] if returned_id == "new-child" else [])
        assert engine.closed == 1
        assert _live(engine.configs[-1].inference_api_key) is None
        assert child.id not in manager._runtimes

    @pytest.mark.parametrize("stalled_rpc", ["fork", "delete"])
    def test_shutdown_closes_stalled_fork_writer_once(self, tmp_path, monkeypatch, stalled_rpc):
        monkeypatch.setattr("cowork.coding.runtime._FORK_SHUTDOWN_GRACE_SECONDS", 0)
        engine = FakeEngine()
        manager = _manager(tmp_path=tmp_path, engine=engine)
        parent = _session(tmp_path=tmp_path)
        parent.engine_session_id = "parent-thread"
        child = parent.model_copy(update={"id": "child", "engine_session_id": None})
        if stalled_rpc == "delete":
            parent.pending_approval = ApprovalBroker.describe("item/commandExecution/requestApproval", {})

        entered_rpc = threading.Event()
        peer_closed = threading.Event()
        closing_threads = []
        errors = []
        open_session = engine.open_session

        def stalled(*_args):
            entered_rpc.set()
            assert peer_closed.wait(timeout=5), "shutdown never closed the blocked peer"
            raise OSError("peer closed")

        def close():
            closing_threads.append(threading.current_thread())
            peer_closed.set()

        def open_writer(**kwargs):
            opened = open_session(**kwargs)
            if stalled_rpc == "fork":
                opened.fork = stalled
            else:
                opened._session_id = "child-thread"
                opened.discard_unpublished_fork = stalled
            opened.close = close
            return opened

        def fork():
            try:
                with manager.session_lock(parent.id), manager.fork_thread(parent=parent, child=child, credentials=CREDS):
                    raise ValueError("parent changed")
            except (OSError, ValueError) as exc:
                errors.append(str(exc))

        monkeypatch.setattr(engine, "open_session", open_writer)
        worker = threading.Thread(target=fork)
        worker.start()
        try:
            assert entered_rpc.wait(timeout=3)
            manager.close_all()
        finally:
            peer_closed.set()
            worker.join(timeout=3)
        assert not worker.is_alive()
        assert errors == ["peer closed" if stalled_rpc == "fork" else "parent changed"]
        assert closing_threads == [threading.current_thread()]
        assert not manager._runtimes and not capability_tokens._records

    def test_reopening_a_runtime_that_closed_itself_revokes_its_token(self, tmp_path):
        """A runtime whose app-server exited stays in the manager until the
        next open replaces it. That open revokes the old runtime's token."""
        engine = FakeEngine()
        manager = _manager(tmp_path=tmp_path, engine=engine)
        runtime = manager.open(_session(tmp_path=tmp_path), CREDS)
        first = engine.configs[-1].inference_api_key

        runtime.close()
        manager.open(_session(tmp_path=tmp_path), CREDS)
        second = engine.configs[-1].inference_api_key

        assert second != first
        assert _live(first) is None
        assert _live(second) is not None

    def test_an_open_that_shutdown_overtakes_revokes_its_token(self, tmp_path):
        """close_all runs while an open waits on the app-server: the open
        closes the runtime it got, revokes its token and refuses."""
        engine = FakeEngine(block_open=True)
        manager = _manager(tmp_path=tmp_path, engine=engine)
        refusals: list[str] = []

        def open_runtime() -> None:
            try:
                manager.open(_session(tmp_path=tmp_path), CREDS)
            except RuntimeError as error:
                refusals.append(str(error))

        opener = threading.Thread(target=open_runtime)
        opener.start()
        assert engine.opened.wait(timeout=5)
        token = engine.configs[-1].inference_api_key
        assert _live(token) is not None

        manager.close_all()
        engine.release_open.set()
        opener.join(timeout=5)

        assert not opener.is_alive()
        assert refusals == ["The coding runtime manager is shutting down"]
        assert engine.closed == 1
        assert _live(token) is None
