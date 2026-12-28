import asyncio
import errno
import socket

import httpx
import pytest

from cowork.preview_host import listener as L

DRAFT = {"proj": "local", "art": "a" * 32}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _ipv6_loopback_available() -> bool:
    try:
        with socket.socket(socket.AF_INET6) as s:
            s.bind(("::1", 0))
    except OSError:
        return False
    return True


def _close(socks):
    for s in socks:
        s.close()


def test_binds_both_loopbacks_on_the_preferred_port():
    port = _free_port()
    socks = L.bind_preview_sockets(port)
    try:
        assert socks[0].getsockname()[:2] == ("127.0.0.1", port)
        if _ipv6_loopback_available():
            assert len(socks) == 2
            assert socks[1].getsockname()[:2] == ("::1", port)
    finally:
        _close(socks)


def test_moves_to_another_port_when_ipv6_loopback_is_taken():
    taken = socket.socket(socket.AF_INET6)
    try:
        taken.bind(("::1", 0))
    except OSError:
        taken.close()
        pytest.skip("::1 unavailable")
    taken.listen()
    port = taken.getsockname()[1]
    try:
        socks = L.bind_preview_sockets(port)
        try:
            assert socks[0].getsockname()[1] != port
        finally:
            _close(socks)
    finally:
        taken.close()


@pytest.mark.parametrize("code", [errno.EACCES, errno.EADDRINUSE, 10013])
def test_any_other_ipv6_error_counts_as_taken(monkeypatch, code):
    calls = []
    real_bind = L._bind_one

    def fake_bind(family, host, port):
        calls.append(family)
        if family == socket.AF_INET6 and calls.count(socket.AF_INET6) == 1:
            raise OSError(code, "taken")
        return real_bind(family, host, port)

    monkeypatch.setattr(L, "_bind_one", fake_bind)
    _close(L.bind_preview_sockets(_free_port()))
    assert calls.count(socket.AF_INET) == 2


@pytest.mark.parametrize("code", sorted(L.NO_IPV6_ERRNOS))
def test_no_ipv6_keeps_ipv4_only(monkeypatch, code):
    real_bind = L._bind_one

    def fake_bind(family, host, port):
        if family == socket.AF_INET6:
            raise OSError(code, "no ipv6")
        return real_bind(family, host, port)

    monkeypatch.setattr(L, "_bind_one", fake_bind)
    socks = L.bind_preview_sockets(0)
    try:
        assert len(socks) == 1
    finally:
        _close(socks)


def test_gives_up_after_the_attempts(monkeypatch):
    def always_taken(family, host, port):
        raise OSError(errno.EADDRINUSE, "taken")

    monkeypatch.setattr(L, "_bind_one", always_taken)
    with pytest.raises(OSError):
        L.bind_preview_sockets(0, attempts=3)


def test_wanted_only_on_a_desktop_launch(monkeypatch):
    monkeypatch.setattr(L.app_secret, "held_handoff", lambda: object())
    monkeypatch.setattr(L, "tenant_scope_required", lambda: False)
    assert L.preview_listener_wanted()
    monkeypatch.setattr(L, "tenant_scope_required", lambda: True)
    assert not L.preview_listener_wanted()
    monkeypatch.setattr(L.app_secret, "held_handoff", lambda: None)
    monkeypatch.setattr(L, "tenant_scope_required", lambda: False)
    assert not L.preview_listener_wanted()


async def test_start_serves_and_stop_closes(monkeypatch):
    monkeypatch.setattr(L, "preview_listener_wanted", lambda: True)
    listener = await L.start_preview_listener()
    assert listener is not None
    try:
        assert L.current_preview_listener() is listener
        async with httpx.AsyncClient(trust_env=False) as c:
            r = await c.get(f"http://127.0.0.1:{listener.port}/nothing", headers={"Sec-Fetch-Site": "none"})
        assert r.status_code == 404
        url = L.preview_url("draft", DRAFT, ("index.html",))
        assert url.startswith("http://") and f".localhost:{listener.port}/_t/" in url and url.endswith("/index.html")
    finally:
        await L.stop_preview_listener(listener)
    assert L.current_preview_listener() is None
    assert L.preview_url("draft", DRAFT, ("index.html",)) is None


async def test_only_the_preview_route_is_served(monkeypatch):
    monkeypatch.setattr(L, "preview_listener_wanted", lambda: True)
    listener = await L.start_preview_listener()
    try:
        base = f"http://127.0.0.1:{listener.port}"
        async with httpx.AsyncClient(trust_env=False) as c:
            for path in ("/api/v1/health", "/api/v1/artifacts/", "/_t/", "/"):
                assert (await c.get(base + path, headers={"Sec-Fetch-Site": "none"})).status_code == 404, path
            # Any method reaches the route, for the fullstack apps; nothing passes without a capability.
            assert (await c.post(base + "/_t/x/y", headers={"Sec-Fetch-Site": "none"})).status_code == 401
            assert (await c.request("TRACE", base + "/_t/x/y", headers={"Sec-Fetch-Site": "none"})).status_code == 405
    finally:
        await L.stop_preview_listener(listener)


async def test_a_listener_that_stopped_by_itself_is_gone(monkeypatch):
    monkeypatch.setattr(L, "preview_listener_wanted", lambda: True)
    listener = await L.start_preview_listener()
    try:
        listener.server.should_exit = True
        await listener.task
        assert L.current_preview_listener() is None
    finally:
        await L.stop_preview_listener(listener)


async def test_a_bind_failure_does_not_stop_the_server(monkeypatch, caplog):
    monkeypatch.setattr(L, "preview_listener_wanted", lambda: True)

    def busy(preferred):
        raise OSError("busy")

    monkeypatch.setattr(L, "bind_preview_sockets", busy)
    assert await L.start_preview_listener() is None
    assert any(
        r.levelname == "WARNING" and getattr(r, "event", None) == "preview_host_no_start" for r in caplog.records
    )


async def test_any_start_error_closes_the_sockets(monkeypatch):
    import cowork.preview_host.app as app_module

    made = []
    real = L.bind_preview_sockets

    def recording(preferred):
        socks = real(preferred)
        made.extend(socks)
        return socks

    def boom(*_args):
        raise ValueError("boom")

    monkeypatch.setattr(L, "preview_listener_wanted", lambda: True)
    monkeypatch.setattr(L, "bind_preview_sockets", recording)
    monkeypatch.setattr(app_module, "create_preview_app", boom)
    assert await L.start_preview_listener() is None
    assert made and all(s.fileno() == -1 for s in made)


def test_an_unreadable_preferred_port_means_any(monkeypatch):
    from cowork.common.settings.app_settings import get_app_settings

    monkeypatch.setenv("COWORK_PREVIEW_PORT", "abc")
    get_app_settings.cache_clear()
    try:
        assert get_app_settings().preview_port == 0
    finally:
        get_app_settings.cache_clear()


async def test_waits_for_a_preferred_port_that_frees_up():
    holder = socket.socket()
    holder.bind(("127.0.0.1", 0))
    holder.listen()
    port = holder.getsockname()[1]
    asyncio.get_running_loop().call_later(0.2, holder.close)
    socks = await L._bind_waiting_for(port)
    try:
        assert socks[0].getsockname()[1] == port
    finally:
        _close(socks)


async def test_takes_another_port_when_the_preferred_one_stays_taken(monkeypatch):
    monkeypatch.setattr(L, "_PREFERRED_PORT_SECONDS", 0.2)
    with socket.socket() as holder:
        holder.bind(("127.0.0.1", 0))
        holder.listen()
        port = holder.getsockname()[1]
        socks = await L._bind_waiting_for(port)
        try:
            assert socks[0].getsockname()[1] != port
        finally:
            _close(socks)
