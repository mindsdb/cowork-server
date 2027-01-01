from __future__ import annotations

import asyncio
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.coding.service_fakes import FakeEngine, service_with

from cowork.api.v1.endpoints import coding_runtime, health
from cowork.coding.control_models import ComputerCapabilities


def test_lease_long_poll_does_not_block_other_requests(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    service = service_with(tmp_path, FakeEngine())
    computer, runtime_token = service.control.register_runtime(
        service.control.issue_registration_token(),
        "Build computer",
        ComputerCapabilities(platform="linux", architecture="test", runtime_version="test-runtime"),
    )
    polling = threading.Event()
    release = threading.Event()

    def blocked_acquire_lease(_computer_id: str) -> None:
        polling.set()
        release.wait(timeout=2)
        return None

    monkeypatch.setattr(service.remote, "acquire_lease", blocked_acquire_lease)
    monkeypatch.setattr(coding_runtime, "get_coding_service", lambda: service)
    app = FastAPI()
    app.include_router(coding_runtime.router, prefix="/api/v1/coding/runtime")
    app.include_router(health.router, prefix="/api/v1/health")
    lease_statuses: list[int] = []

    with TestClient(app) as client:
        def poll_lease() -> None:
            response = client.post(
                f"/api/v1/coding/runtime/computers/{computer.id}/lease",
                headers={"Authorization": f"Bearer {runtime_token}"},
                json={"protocol_version": "1.0", "wait_seconds": 1},
            )
            lease_statuses.append(response.status_code)

        poller = threading.Thread(target=poll_lease, name="lease-long-poll")
        poller.start()
        assert polling.wait(timeout=5)
        started = time.monotonic()
        health_response = client.get("/api/v1/health/")
        health_elapsed = time.monotonic() - started
        release.set()
        poller.join(timeout=5)

    assert health_response.status_code == 200
    # A health check stuck behind the lease would wait out release's 2 s
    # timeout, since release is only set after health returns. 1 s still
    # catches that and leaves a loaded runner room.
    assert health_elapsed < 1.0
    assert lease_statuses == [200]


def test_lease_long_polls_do_not_hold_threadpool_tokens_while_waiting(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    service = service_with(tmp_path, FakeEngine())
    computer, runtime_token = service.control.register_runtime(
        service.control.issue_registration_token(),
        "Build computer",
        ComputerCapabilities(platform="linux", architecture="test", runtime_version="test-runtime"),
    )
    polls = threading.Semaphore(0)
    monkeypatch.setattr(service.remote, "acquire_lease", lambda _computer_id: polls.release())
    monkeypatch.setattr(coding_runtime, "get_coding_service", lambda: service)

    @asynccontextmanager
    async def two_threadpool_tokens(_app: FastAPI):
        anyio.to_thread.current_default_thread_limiter().total_tokens = 2
        yield

    app = FastAPI(lifespan=two_threadpool_tokens)
    app.include_router(coding_runtime.router, prefix="/api/v1/coding/runtime")
    app.include_router(health.router, prefix="/api/v1/health")
    lease_statuses: list[int] = []

    with TestClient(app) as client:
        def poll_lease() -> None:
            response = client.post(
                f"/api/v1/coding/runtime/computers/{computer.id}/lease",
                headers={"Authorization": f"Bearer {runtime_token}"},
                json={"protocol_version": "1.0", "wait_seconds": 2},
            )
            lease_statuses.append(response.status_code)

        pollers = [threading.Thread(target=poll_lease, name=f"lease-long-poll-{index}") for index in range(4)]
        for poller in pollers:
            poller.start()
        for _ in range(2):
            assert polls.acquire(timeout=5)
        started = time.monotonic()
        health_response = client.get("/api/v1/health/")
        health_elapsed = time.monotonic() - started
        for poller in pollers:
            poller.join(timeout=5)

    assert health_response.status_code == 200
    assert health_elapsed < 0.5
    assert lease_statuses == [200, 200, 200, 200]


def test_lease_authentication_runs_off_the_event_loop(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    service = service_with(tmp_path, FakeEngine())
    computer, runtime_token = service.control.register_runtime(
        service.control.issue_registration_token(),
        "Build computer",
        ComputerCapabilities(platform="linux", architecture="test", runtime_version="test-runtime"),
    )
    authenticate = service.control.authenticate_runtime
    on_event_loop: list[bool] = []

    def recording_authenticate(computer_id: str, token: str):
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            on_event_loop.append(False)
        else:
            on_event_loop.append(True)
        return authenticate(computer_id, token)

    monkeypatch.setattr(service.control, "authenticate_runtime", recording_authenticate)
    monkeypatch.setattr(coding_runtime, "get_coding_service", lambda: service)
    app = FastAPI()
    app.include_router(coding_runtime.router, prefix="/api/v1/coding/runtime")

    with TestClient(app) as client:
        response = client.post(
            f"/api/v1/coding/runtime/computers/{computer.id}/lease",
            headers={"Authorization": f"Bearer {runtime_token}"},
            json={"protocol_version": "1.0", "wait_seconds": 0},
        )

    assert response.status_code == 200
    assert on_event_loop == [False]


def test_legacy_computer_id_in_registration_body_never_touches_an_existing_computer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    service = service_with(tmp_path, FakeEngine())
    control = service.control
    capabilities = ComputerCapabilities(
        platform="linux",
        architecture="test",
        runtime_version="test-runtime",
        protocol_versions=["1.0"],
    )
    existing, existing_token = control.register_runtime(control.issue_registration_token(), "Existing", capabilities)
    monkeypatch.setattr(coding_runtime, "get_coding_service", lambda: service)
    app = FastAPI()
    app.include_router(coding_runtime.router, prefix="/api/v1/coding/runtime")

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/coding/runtime/register",
            json={
                "protocol_version": "1.0",
                "registration_token": control.issue_registration_token(),
                "computer_id": existing.id,
                "name": "Imposter",
                "capabilities": capabilities.model_dump(mode="json"),
            },
        )

    assert response.status_code == 200
    registered = response.json()["computer"]
    assert registered["id"] != existing.id
    assert registered["name"] == "Imposter"
    current = control.authenticate_runtime(existing.id, existing_token)
    assert current.name == existing.name
    assert current.registration_epoch == existing.registration_epoch
    assert {existing.id, registered["id"]} <= {item.id for item in control.list_computers().items}


@pytest.mark.parametrize(("state", "web_search"), [("on", False), ("off", True), ("unknown", True)])
async def test_a_remote_run_loses_codex_web_search_only_when_zdr_is_known_on(
    monkeypatch: pytest.MonkeyPatch, state: str, web_search: bool,
) -> None:
    from types import SimpleNamespace

    from cowork.common.settings import user_settings
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.services import mindshub_zdr
    from cowork.services.mindshub_teams import ZdrState
    from tests.test_coding_runtime_caches import lease

    async def zdr_state_for(**_kwargs):
        return ZdrState(state)

    monkeypatch.setattr(mindshub_zdr, "zdr_state_for", zdr_state_for)
    monkeypatch.setattr(user_settings, "get_user_settings", lambda *_args, **_kwargs: SimpleNamespace())
    leased = lease()
    leased.execution.web_search = True

    out = await coding_runtime._without_zdr_web_search(leased, LOCAL_SCOPE)

    assert out.execution.web_search is web_search
    assert leased.execution.web_search is True


async def test_a_remote_runs_zdr_read_names_the_desktops_organization(monkeypatch: pytest.MonkeyPatch) -> None:
    # The worker's request carries no org, so the read uses the desktop's mounted one.
    from types import SimpleNamespace

    from cowork.common.settings import runtime_credential, user_settings
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.services import mindshub_zdr
    from cowork.services.mindshub_teams import ZdrState
    from tests.test_coding_runtime_caches import lease

    asked = []

    async def zdr_state_for(*, scope, **_kwargs):
        asked.append(scope.org_id)
        return ZdrState.ON

    monkeypatch.setattr(mindshub_zdr, "zdr_state_for", zdr_state_for)
    monkeypatch.setattr(user_settings, "get_user_settings", lambda *_args, **_kwargs: SimpleNamespace())
    monkeypatch.setattr(runtime_credential, "_organization_id", "org-a")
    leased = lease()
    leased.execution.web_search = True

    out = await coding_runtime._without_zdr_web_search(leased, LOCAL_SCOPE)

    assert asked == ["org-a"]
    assert out.execution.web_search is False


async def test_a_remote_runs_zdr_read_keeps_an_org_scopes_own_organization(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from cowork.common.settings import runtime_credential, user_settings
    from cowork.db.scoped import TenantScope
    from cowork.services import mindshub_zdr
    from cowork.services.mindshub_teams import ZdrState
    from tests.test_coding_runtime_caches import lease

    asked = []

    async def zdr_state_for(*, scope, **_kwargs):
        asked.append(scope.org_id)
        return ZdrState.OFF

    monkeypatch.setattr(mindshub_zdr, "zdr_state_for", zdr_state_for)
    monkeypatch.setattr(user_settings, "get_user_settings", lambda *_args, **_kwargs: SimpleNamespace())
    monkeypatch.setattr(runtime_credential, "_organization_id", "org-a")
    leased = lease()
    leased.execution.web_search = True

    await coding_runtime._without_zdr_web_search(leased, TenantScope(org_mode=True, org_id="org-b", user_id="u"))

    assert asked == ["org-b"]


def _start_and_operation(run_id: str = "run-zdr"):
    from cowork.coding.control_models import RuntimeCommand

    return [
        RuntimeCommand(id="start", run_id=run_id, epoch=1, kind="start", payload={"prompt": "Next"}),
        RuntimeCommand(id="operation", run_id=run_id, epoch=1, kind="operation", payload={"operation": "git_state"}),
    ]


@pytest.mark.parametrize(("state", "dropped"), [("on", True), ("off", False), ("unknown", False)])
async def test_a_remote_runs_next_turn_drops_web_search_only_when_zdr_is_known_on(
    monkeypatch: pytest.MonkeyPatch, state: str, dropped: bool,
) -> None:
    from types import SimpleNamespace

    from cowork.common.settings import user_settings
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.services import mindshub_zdr
    from cowork.services.mindshub_teams import ZdrState

    async def zdr_state_for(**_kwargs):
        return ZdrState(state)

    monkeypatch.setattr(mindshub_zdr, "zdr_state_for", zdr_state_for)
    monkeypatch.setattr(user_settings, "get_user_settings", lambda *_args, **_kwargs: SimpleNamespace())
    monkeypatch.setattr(coding_runtime, "_run_wants_web_search", lambda _run_id: True)

    out = await coding_runtime._starts_without_zdr_web_search("run-zdr", _start_and_operation(), LOCAL_SCOPE)

    assert [command.drop_web_search for command in out] == [dropped, False]


async def test_a_remote_turn_reads_zdr_only_for_a_start_of_a_run_with_web_search(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cowork.db.scoped import LOCAL_SCOPE

    reads = []

    async def zdr_known_on(_scope):
        reads.append(True)
        return True

    monkeypatch.setattr(coding_runtime, "_zdr_known_on", zdr_known_on)
    monkeypatch.setattr(coding_runtime, "_run_wants_web_search", lambda _run_id: False)
    start, operation = _start_and_operation()

    assert await coding_runtime._starts_without_zdr_web_search("run-zdr", [start, operation], LOCAL_SCOPE) == [
        start, operation,
    ]
    monkeypatch.setattr(coding_runtime, "_run_wants_web_search", lambda _run_id: True)
    assert await coding_runtime._starts_without_zdr_web_search("run-zdr", [operation], LOCAL_SCOPE) == [operation]
    assert reads == []


def test_a_claimed_turn_of_a_remote_run_with_web_search_drops_it_once_zdr_is_on(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    from types import SimpleNamespace

    from cowork.common.settings import user_settings
    from cowork.services import mindshub_zdr
    from cowork.services.mindshub_teams import ZdrState
    from tests.test_coding_remote_lifecycle import connected_task

    async def zdr_state_for(**_kwargs):
        return ZdrState.ON

    monkeypatch.setattr(mindshub_zdr, "zdr_state_for", zdr_state_for)
    monkeypatch.setattr(user_settings, "get_user_settings", lambda *_args, **_kwargs: SimpleNamespace())
    service, computer, task = connected_task(tmp_path, FakeEngine())
    service.store.update_session(task.id, lambda current: setattr(current, "web_search", True))
    lease = service.remote.acquire_lease(computer.id)
    monkeypatch.setattr(coding_runtime, "get_coding_service", lambda: service)
    monkeypatch.setattr(coding_runtime, "_authenticate", lambda *_args: None)
    app = FastAPI()
    app.include_router(coding_runtime.router, prefix="/api/v1/coding/runtime")

    with TestClient(app) as client:
        response = client.post(
            f"/api/v1/coding/runtime/runs/{lease.run.id}/commands/claim",
            params={"computer_id": computer.id},
            json={"protocol_version": "1.0", "lease_id": lease.lease_id, "epoch": lease.run.epoch},
        )

    assert response.status_code == 200
    [start] = response.json()["items"]
    assert (start["kind"], start["drop_web_search"]) == ("start", True)
    # The flag rides on the reply only; the stored command stays as queued.
    assert service.control.store.get_command(start["id"]).drop_web_search is False


async def test_a_remote_turn_keeps_web_search_when_its_setting_cannot_be_read(monkeypatch: pytest.MonkeyPatch) -> None:
    from cowork.db.scoped import LOCAL_SCOPE

    def unreadable(_run_id):
        raise KeyError("run-zdr")

    monkeypatch.setattr(coding_runtime, "_run_wants_web_search", unreadable)
    commands = _start_and_operation()

    assert await coding_runtime._starts_without_zdr_web_search("run-zdr", commands, LOCAL_SCOPE) == commands
