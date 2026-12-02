"""Verify Code mode capacity and persisted recovery through its desktop HTTP API."""
from __future__ import annotations

from contextlib import contextmanager
import multiprocessing
from pathlib import Path
import socket
import time

import httpx
import pytest

from cowork.coding.contracts import CodingSession
from cowork.coding.engines.registry import CodingEngineRegistry
from cowork.coding.runtime_client import RemoteRuntimeClient
from tests.support.coding.restart_server import serve
from tests.support.coding.service_fakes import FakeEngine, repository


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_CODING_DIR", str(tmp_path / "coding"))
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("DATABASE_URI", "sqlite://")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]

        @contextmanager
        def start():
            # Keep the port reserved across restarts so the same remote client
            # can prove that its original lease and pending approval survive.
            process = multiprocessing.get_context("spawn").Process(target=serve, args=(listener,))
            process.start()
            try:
                with httpx.Client(base_url=f"http://127.0.0.1:{port}/api/v1/coding/", trust_env=False) as api:
                    deadline = time.monotonic() + 45
                    while time.monotonic() < deadline and process.is_alive():
                        try:
                            api.get("computers", timeout=0.5).raise_for_status()
                            break
                        except httpx.TransportError:
                            time.sleep(0.05)
                    else:
                        pytest.fail(f"Code mode server did not start (exit {process.exitcode})")
                    yield api
            finally:
                if process.is_alive():
                    process.kill()  # Skip graceful shutdown as a force-quit would.
                process.join(timeout=10)
                assert process.exitcode is not None
                process.close()

        yield start


def post(api, endpoint, **body):
    response = api.post(endpoint, json=body)
    assert response.is_success, (response.status_code, response.text)
    return response.json()


def wait_for_task(api, session_id, state):
    deadline = time.monotonic() + 15
    while True:
        response = api.get(f"sessions/{session_id}")
        response.raise_for_status()
        task = CodingSession.model_validate(response.json())
        if task.status.value == task.run_status == state and (state != "running" or task.active_turn_id):
            return task
        assert time.monotonic() < deadline, (session_id, task.status, task.run_status, task.last_error)
        time.sleep(0.03)


def local_task(api, repo: Path, *, hold=True):
    prompt = "Hold this turn open" if hold else "Finish this turn"
    created = post(api, "sessions", path=str(repo), prompt=prompt, workspace_mode="worktree")
    return wait_for_task(api, created["id"], "running" if hold else "completed")


def test_seventh_local_task_can_start_or_fork(tmp_path, server):
    repo = repository(tmp_path)
    with server() as api:
        parent = local_task(api, repo, hold=False)
        active = [local_task(api, repo) for _ in range(6)]
        fork = post(api, f"sessions/{parent.id}/fork")
        assert fork["id"] != parent.id
        seventh = local_task(api, repo)
        tasks = api.get("sessions").raise_for_status().json()["items"]
        assert {task["id"] for task in tasks if task["run_status"] == "running"} == {
            task.id for task in [*active, seventh]
        }


def test_hard_restart_interrupts_local_runs_and_preserves_remote_approval(tmp_path, server, request):
    repo = repository(tmp_path)
    with server() as api:
        local = [local_task(api, repo) for _ in range(4)]
        token = post(api, "runtime/registration-token")["registration_token"]
        registry = CodingEngineRegistry()
        registry.register(FakeEngine())
        remote = RemoteRuntimeClient.register(str(api.base_url.copy_with(path="/")), token, "Worker", registry)
        request.addfinalizer(remote.close)
        project = post(api, "projects", name="Portable project", resources=[{
            "kind": "repository", "id": "repo", "name": "Repo",
            "local_path": str(repo), "source_url": "https://example.test/repo.git",
        }])
        remote_request = {
            "project_id": project["id"],
            "computer_id": remote.identity.computer_id,
            "engine_id": "fake",
            "prompt": "Work remotely",
            "workspace_mode": "worktree",
        }
        remote_task = post(api, "sessions", **remote_request)
        lease = remote.lease()
        assert lease and lease.run.id == remote_task["run_id"]
        for status in ("ready", "running", "awaiting_approval"):
            remote.event(lease, "status", {"status": status})
        remote.event(lease, "approval", {"approvalId": "pending", "method": "command"})

    with server() as api:
        waiting = CodingSession.model_validate(api.get(f"sessions/{remote_task['id']}").raise_for_status().json())
        assert waiting.status.value == waiting.run_status == "awaiting_approval"
        assert waiting.pending_approval and waiting.pending_approval.id == "pending"
        assert api.post("sessions", json=remote_request).status_code == 409
        post(api, f"sessions/{waiting.id}/approvals/pending", decision="approve_once")
        approval, = [command for command in remote.commands(lease) if command.kind == "approve"]
        remote.acknowledge(lease, approval)
        remote.event(lease, "status", {"status": "running"})
        remote.event(lease, "turn_completed", {"status": "completed"})
        assert post(api, "sessions", **remote_request)["run_status"] == "queued"

        for previous in local:
            interrupted = wait_for_task(api, previous.id, "interrupted")
            assert interrupted.run_id == previous.run_id
            assert interrupted.workspace_path == previous.workspace_path
        computers = api.get("computers").raise_for_status().json()["items"]
        assert next(computer["active_run_count"] for computer in computers if computer["is_local"]) == 0
        local_task(api, repo)
        for previous in local:
            post(api, f"sessions/{previous.id}/turns", prompt="Continue this work")
            finished = wait_for_task(api, previous.id, "completed")
            assert finished.run_id != previous.run_id
            assert finished.runtime_epoch == previous.runtime_epoch + 1
