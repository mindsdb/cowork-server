"""Exercise the same-uid check and socket publication with the operating system."""

import asyncio
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI

from cowork.factory import hook_listener

pytestmark = pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="Unix desktop socket")


@pytest.fixture
def app():
    application = FastAPI()

    @application.get("/ready")
    async def ready():
        return {"ready": True}

    return application


async def get_ready(path: Path):
    transport = httpx.AsyncHTTPTransport(uds=str(path))
    async with httpx.AsyncClient(transport=transport, base_url="http://localhost") as client:
        return await client.get("/ready")


async def test_owner_connects_and_concurrent_start_preserves_the_listener(app, tmp_path):
    listener = await hook_listener.serve_hook_app(app, home=tmp_path)
    try:
        assert stat.S_IMODE(listener.path.stat().st_mode) == 0o600
        assert stat.S_IMODE(listener.path.parent.stat().st_mode) == 0o700
        assert (await get_ready(listener.path)).json() == {"ready": True}
        with pytest.raises(BlockingIOError):
            await hook_listener.serve_hook_app(app, home=tmp_path)
        assert (await get_ready(listener.path)).status_code == 200
    finally:
        await listener.stop()
    assert not listener.path.exists()


async def test_rejected_sidecar_preserves_the_running_checkouts_shim(app, tmp_path, monkeypatch):
    monkeypatch.setattr(hook_listener, "cowork_home", lambda: tmp_path)
    listener = await hook_listener.start_hook_listener(app)
    assert listener is not None
    try:
        shim = tmp_path / "bin" / "cowork-mcp"
        original = shim.read_bytes()
        monkeypatch.setattr(hook_listener.mcp_bridge, "__file__", str(tmp_path / "another-checkout.py"))
        with pytest.raises(BlockingIOError):
            await hook_listener.start_hook_listener(app)
        assert shim.read_bytes() == original
    finally:
        await listener.stop()


async def test_kernel_uid_mismatch_rejected_before_http(app, tmp_path, monkeypatch):
    listener = await hook_listener.serve_hook_app(app, home=tmp_path)
    try:
        monkeypatch.setattr(hook_listener, "_peer_uid", lambda peer: os.geteuid() + 1)
        with pytest.raises(httpx.TransportError):
            await get_ready(listener.path)
    finally:
        await listener.stop()


@pytest.mark.skipif(
    sys.platform != "darwin" or os.environ.get("COWORK_TEST_OTHER_MACOS_USER") != "1",
    reason="requires an operator with a cached sudo authorization on macOS",
)
async def test_another_macos_account_cannot_connect(app):
    # The other account can traverse our fixture home. The private socket
    # directory itself must deny access, including to an otherwise valid path.
    with tempfile.TemporaryDirectory(dir="/tmp") as folder:
        home = Path(folder)
        home.chmod(0o711)
        listener = await hook_listener.serve_hook_app(app, home=home)
        try:
            assert (await get_ready(listener.path)).status_code == 200
            probe = (
                "import errno, socket, sys\n"
                "with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:\n"
                "    sys.exit(0 if sock.connect_ex(sys.argv[1]) == errno.EACCES else 1)\n"
            )
            await asyncio.to_thread(
                subprocess.run,
                ["/usr/bin/sudo", "-n", "-u", "nobody", "/usr/bin/python3", "-I", "-c", probe, str(listener.path)],
                check=True, timeout=5,
            )
        finally:
            await listener.stop()


async def test_long_multibyte_home_publishes_the_actual_private_path(app, tmp_path):
    home = tmp_path / ("é" * 60)
    home.mkdir()
    assert len(os.fsencode(home / "factory/cowork.sock")) >= 104
    pointer = home / "factory/cowork.sock.path"
    listener = await hook_listener.serve_hook_app(app, home=home)
    try:
        assert len(os.fsencode(listener.path)) < 104
        assert pointer.read_text() == f"{listener.path}\n"
        assert stat.S_IMODE(pointer.stat().st_mode) == 0o600
        assert (await get_ready(listener.path)).status_code == 200
    finally:
        await listener.stop()
    assert not pointer.exists()


@pytest.mark.parametrize("size", [103, 104])
async def test_utf8_socket_path_byte_boundary(app, size):
    # Use a short parent even when macOS puts pytest's home far below /var.
    with tempfile.TemporaryDirectory(dir="/tmp") as parent:
        component_bytes = size - len(os.fsencode(Path(parent) / "factory/cowork.sock")) - 1
        home = Path(parent) / ("é" * (component_bytes // 2) + "x" * (component_bytes % 2))
        home.mkdir()
        normal = home / "factory/cowork.sock"
        assert len(os.fsencode(normal)) == size
        pointer = normal.with_suffix(".sock.path")
        listener = await hook_listener.serve_hook_app(app, home=home)
        try:
            if size == 103:
                assert listener.path == normal
                assert not pointer.exists()
            else:
                assert len(os.fsencode(listener.path)) < size
                assert pointer.read_text() == f"{listener.path}\n"
            assert (await get_ready(listener.path)).status_code == 200
        finally:
            await listener.stop()


async def test_cancel_during_bind_waits_for_the_worker_then_releases_the_socket(app, tmp_path, monkeypatch):
    entered = asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    original_bind = hook_listener._bind

    def delayed_bind(home, resources):
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(timeout=5):
            raise AssertionError("test did not release the bind worker")
        return original_bind(home, resources)

    monkeypatch.setattr(hook_listener, "_bind", delayed_bind)
    start = asyncio.create_task(hook_listener.serve_hook_app(app, home=tmp_path))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        start.cancel()
        done, _ = await asyncio.wait({start}, timeout=0.02)
        assert not done
    finally:
        release.set()
    with pytest.raises(asyncio.CancelledError):
        await start

    restarted = await hook_listener.serve_hook_app(app, home=tmp_path)
    try:
        assert (await get_ready(restarted.path)).status_code == 200
    finally:
        await restarted.stop()


async def test_shutdown_preserves_a_replacement_socket_name_and_pointer(app, tmp_path):
    home = tmp_path / ("é" * 60)
    home.mkdir()
    listener = await hook_listener.serve_hook_app(app, home=home)
    pointer = home / "factory/cowork.sock.path"
    try:
        listener.path.unlink()
        listener.path.write_text("replacement")
        replacement = pointer.with_suffix(".new")
        replacement.write_text("replacement pointer")
        replacement.replace(pointer)
        await listener.stop()
        assert listener.path.read_text() == "replacement"
        assert pointer.read_text() == "replacement pointer"
    finally:
        await listener.stop()
        listener.path.unlink(missing_ok=True)
        if listener.path.parent.exists():
            listener.path.parent.rmdir()


async def test_shutdown_preserves_a_replacement_empty_short_directory(app, tmp_path):
    home = tmp_path / ("é" * 60)
    home.mkdir()
    listener = await hook_listener.serve_hook_app(app, home=home)
    original = listener.path.parent
    moved = original.with_name(original.name + ".moved")
    original.rename(moved)
    try:
        original.mkdir(mode=0o700)
        await listener.stop()
        assert original.is_dir()
    finally:
        await listener.stop()
        if original.exists():
            original.rmdir()
        (moved / listener.path.name).unlink(missing_ok=True)
        moved.rmdir()


async def test_stop_error_is_logged_without_aborting_the_api_shutdown(caplog):
    listener = AsyncMock(spec=hook_listener.HookListener)
    listener.stop.side_effect = OSError("failed to clean up the socket")
    await hook_listener.stop_hook_listener(listener)
    assert any(getattr(record, "event", None) == "factory_hook_stop_failed" for record in caplog.records)

    listener.stop.side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        await hook_listener.stop_hook_listener(listener)


def test_stale_socket_only(tmp_path):
    # macOS gives pytest long temp paths; bind from the socket's parent.
    if len(os.fsencode(tmp_path / "cowork.sock")) >= 104:
        with tempfile.TemporaryDirectory(dir="/tmp") as short:
            _stale_and_regular(Path(short))
    else:
        _stale_and_regular(tmp_path)


def _stale_and_regular(folder: Path):
    path = folder / "cowork.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as stale:
        stale.bind(str(path))
    hook_listener._remove_stale_socket(path)
    assert not path.exists()
    path.write_text("existing data")
    with pytest.raises(FileExistsError):
        hook_listener._remove_stale_socket(path)
    assert path.read_text() == "existing data"


@pytest.mark.parametrize("mode, trust", [("org", "false"), ("local", "true")])
async def test_shared_deployments_never_start_a_hook_listener(app, monkeypatch, mode, trust):
    from cowork.common.settings.app_settings import get_app_settings
    monkeypatch.setenv("COWORK_TENANCY_MODE", mode)
    monkeypatch.setenv("COWORK_TRUST_IDENTITY_HEADERS", trust)
    get_app_settings.cache_clear()
    try:
        assert await hook_listener.start_hook_listener(app) is None
    finally:
        get_app_settings.cache_clear()
