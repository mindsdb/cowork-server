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
from tests.support.coding.restart_server import run_worker, serve
from tests.support.coding.service_fakes import FakeEngine, repository


@pytest.fixture
def server(tmp_path, monkeypatch, desktop_project_catalogue):
    # Code Projects live in the desktop database. The server process inherits
    # the catalogue's DATABASE_URI, so every restart opens the same projects.
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_CODING_DIR", str(tmp_path / "coding"))
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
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


def wait_for_task(api, session_id, state, *, run_state=None):
    deadline = time.monotonic() + 15
    while True:
        response = api.get(f"sessions/{session_id}")
        response.raise_for_status()
        task = CodingSession.model_validate(response.json())
        if (
            task.status.value == state
            and task.run_status == (run_state or state)
            and (state != "running" or task.active_turn_id)
            and (state != "awaiting_approval" or task.pending_approval)
        ):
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
        url = str(api.base_url.copy_with(path="/"))
        registered = RemoteRuntimeClient.register(url, token, "Worker", registry)
        identity = registered.identity
        registered.close()
        project = post(api, "projects", name="Portable project", resources=[{
            "kind": "repository", "id": "repo", "name": "Repo",
            "local_path": str(repo), "source_url": str(repo),
        }])
        remote_request = {
            "project_id": project["id"],
            "computer_id": identity.computer_id,
            "engine_id": "fake",
            "prompt": "Ask for approval",
            "workspace_mode": "worktree",
        }
        remote_task = post(api, "sessions", **remote_request)
        ctx = multiprocessing.get_context("spawn")
        poll_failed = ctx.Event()
        worker = ctx.Process(target=run_worker, args=(tmp_path / "worker", url, identity, poll_failed))
        worker.start()

        def stop_worker():
            if worker.is_alive():
                worker.kill()
            worker.join(timeout=10)
            worker.close()

        request.addfinalizer(stop_worker)
        before = wait_for_task(api, remote_task["id"], "awaiting_approval")

    assert poll_failed.wait(timeout=10), "worker did not poll the unavailable server"
    with server() as api:
        waiting = wait_for_task(api, remote_task["id"], "awaiting_approval")
        assert (waiting.run_id, waiting.runtime_epoch) == (before.run_id, before.runtime_epoch)
        assert waiting.pending_approval.id == before.pending_approval.id
        assert api.post("sessions", json=remote_request).status_code == 409
        post(api, f"sessions/{waiting.id}/approvals/{waiting.pending_approval.id}", decision="approve_once")
        completed = wait_for_task(api, waiting.id, "completed", run_state="ready")
        assert completed.run_id == before.run_id and completed.runtime_epoch == before.runtime_epoch
        post(api, f"sessions/{waiting.id}/archive")
        deadline = time.monotonic() + 10
        while True:
            computers = api.get("computers").raise_for_status().json()["items"]
            worker_computer = next(item for item in computers if item["id"] == identity.computer_id)
            if worker_computer["active_run_count"] == 0:
                break
            assert time.monotonic() < deadline, "worker did not advertise the released slot"
            time.sleep(0.05)
        next_task = post(api, "sessions", **(remote_request | {"prompt": "Finish this turn"}))
        wait_for_task(api, next_task["id"], "completed", run_state="ready")
        post(api, f"sessions/{next_task['id']}/archive")
        worker.join(timeout=10)
        assert worker.exitcode == 0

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
