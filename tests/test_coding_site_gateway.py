"""A Code Mode task's commands reach listed sites, ask about any other, and never reach a private network."""

from __future__ import annotations

import http.client
import socket
import threading
import time
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import MagicMock

import pytest

from cowork.coding import site_gateway
from cowork.coding.approvals import SITE_METHOD, ApprovalBroker
from cowork.coding.contracts import ApprovalDecision, PermissionMode
from cowork.coding.engines import codex_config
from cowork.coding.engines.base import EngineSessionConfig
from cowork.coding.engines.codex import CodexEngineSession


class _Site(BaseHTTPRequestHandler):
    def log_message(self, *_args) -> None:
        pass

    def do_GET(self) -> None:
        self.send_response(200)
        self.end_headers()
        self.wfile.write(f"reached {self.path}".encode())

    def do_POST(self) -> None:
        self.send_response(200)
        self.end_headers()
        self.wfile.write(self.rfile.read(int(self.headers["content-length"])))


@pytest.fixture
def site(monkeypatch):
    """Every public name leads to one local server."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    looked_up = []

    def addresses(host, _port):
        looked_up.append(host)
        return [(socket.AF_INET, server.server_address)]

    monkeypatch.setattr(site_gateway, "_public_addresses", addresses)
    yield looked_up
    server.shutdown()
    server.server_close()


@pytest.fixture
def gateway():
    asked: list[str] = []
    answers: dict[str, str] = {}

    def ask(method, params):
        assert method == SITE_METHOD
        asked.append(params["site"])
        return {"decision": answers.get(params["site"], "decline")}

    running = site_gateway.SiteGateway(ask)
    running.asked, running.answers = asked, answers
    running.start_turn()
    yield running
    running.close()


def _get(gateway, host: str, port: int = 443, *, tunnel: bool = True) -> tuple[int, bytes]:
    proxy = http.client.HTTPConnection(*gateway._server.server_address, timeout=10)
    try:
        if tunnel:
            proxy.set_tunnel(host, port)
            proxy.request("GET", "/page")
        else:
            proxy.request("GET", f"http://{host}:{port}/page?q=1")
        response = proxy.getresponse()
        return response.status, response.read()
    except OSError as exc:
        return int(str(exc).split("Tunnel connection failed: ")[1].split()[0]), b""
    finally:
        proxy.close()


def test_a_listed_site_opens_without_asking(gateway, site) -> None:
    assert _get(gateway, "registry.npmjs.org") == (200, b"reached /page")
    assert _get(gateway, "github.com", 80, tunnel=False) == (200, b"reached /page?q=1")
    assert gateway.asked == []


@pytest.mark.parametrize("host", ["notgithub.com", "github.com.example.net", "github.com-example.net"])
def test_a_name_that_only_looks_listed_is_asked_about(gateway, site, host) -> None:
    assert _get(gateway, host)[0] == 403
    assert gateway.asked == [host]


def test_a_listed_site_on_another_port_is_asked_about(gateway, site) -> None:
    assert _get(gateway, "github.com", 9000)[0] == 403
    assert gateway.asked == ["github.com:9000"]


def test_a_refused_site_is_never_looked_up(gateway, site) -> None:
    assert _get(gateway, "data.example.net")[0] == 403
    assert site == []


def test_an_answer_lasts_for_the_turn(gateway, site) -> None:
    gateway.answers["example.net"] = "accept"
    assert _get(gateway, "example.net")[0] == _get(gateway, "EXAMPLE.net.")[0] == 200
    assert _get(gateway, "other.net")[0] == _get(gateway, "other.net")[0] == 403
    assert gateway.asked == ["example.net", "other.net"]
    gateway.start_turn()
    _get(gateway, "example.net")
    assert gateway.asked[2:] == ["example.net"]


def test_connections_opened_together_share_one_question(gateway, site) -> None:
    gateway.answers["example.net"] = "accept"
    results = []
    threads = [threading.Thread(target=lambda: results.append(_get(gateway, "example.net")[0])) for _ in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert results == [200] * 6 and gateway.asked == ["example.net"]


def test_an_answer_given_after_the_turn_ended_opens_nothing(site) -> None:
    opened, release = threading.Event(), threading.Event()

    def ask(_method, _params):
        opened.set()
        release.wait(5)
        return {"decision": "accept"}

    gateway = site_gateway.SiteGateway(ask)
    try:
        result = []
        thread = threading.Thread(target=lambda: result.append(gateway.allows("example.net", 443)))
        thread.start()
        assert opened.wait(5)
        gateway.start_turn()
        release.set()
        thread.join(5)
        assert result == [False]
    finally:
        gateway.close()


def test_a_question_that_fails_refuses_the_site() -> None:
    def ask(_method, _params):
        raise RuntimeError("no turn")

    gateway = site_gateway.SiteGateway(ask)
    try:
        assert gateway.allows("example.net", 443) is False
    finally:
        gateway.close()


@pytest.mark.parametrize("host", ["10.0.0.1", "169.254.169.254", "127.0.0.1", "[::1]"])
def test_a_private_address_is_refused_without_asking(gateway, host) -> None:
    gateway.answers[host] = "accept"
    assert _get(gateway, host)[0] in {400, 403}
    assert gateway.asked == []


@pytest.mark.parametrize("found", [["127.0.0.1"], ["10.1.2.3"], ["93.184.216.34", "192.168.0.1"]])
def test_a_public_name_that_leads_to_a_private_address_is_refused(gateway, monkeypatch, found) -> None:
    monkeypatch.setattr(site_gateway.socket, "getaddrinfo", lambda host, port, **_kw: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port)) for address in found
    ])
    assert site_gateway._public_addresses("github.com", 443) == []


def test_codex_own_startup_calls_are_refused_without_asking(gateway) -> None:
    assert gateway.allows("chatgpt.com", 443) is False
    assert gateway.asked == []


def test_a_stopped_gateway_lets_nothing_through(gateway, site) -> None:
    gateway.close()
    with pytest.raises(OSError):
        socket.create_connection(gateway._server.server_address, timeout=2)


def _broker(grants: list[str], opened: list, answer: ApprovalDecision | None = None):
    def open_card(session, pending):
        opened.append(pending)
        if answer is not None:
            broker.resolve(session, pending.id, answer)

    def close(_session, _pending, _decision, grant=None):
        if grant:
            grants.append(grant)

    broker = ApprovalBroker(open_card, close, lambda _session: grants)
    return broker


def _until(ready) -> None:
    deadline = time.monotonic() + 5
    while not ready() and time.monotonic() < deadline:
        time.sleep(0.005)
    assert ready()


def _request(broker, method, params):
    result: list = []
    thread = threading.Thread(target=lambda: result.append(broker.request("s", method, params)))
    thread.start()
    return thread, result


def test_allowing_a_site_for_the_task_covers_that_site_only() -> None:
    grants, opened = [], []
    broker = _broker(grants, opened)
    thread, result = _request(broker, SITE_METHOD, {"site": "example.net"})
    _until(lambda: opened)
    assert opened[0].kind == "site" and opened[0].allow_session and opened[0].session_rule == "example.net"
    broker.resolve("s", opened[0].id, ApprovalDecision.approve_session)
    thread.join(5)
    assert result == [{"decision": "accept"}]

    assert broker.request("s", SITE_METHOD, {"site": "example.net"}) == {"decision": "accept"}
    assert len(opened) == 1
    thread, result = _request(broker, SITE_METHOD, {"site": "sub.example.net"})
    _until(lambda: len(opened) == 2)
    broker.resolve("s", opened[1].id, ApprovalDecision.deny)
    thread.join(5)
    assert result == [{"decision": "decline"}]


def _task_with(gateway, goal_status: str = "paused"):
    """A Codex task where only the gateway is real, so its turns start at once."""
    task = MagicMock(
        spec=CodexEngineSession, _client=MagicMock(), _goal_states={}, _gateway=gateway, _session_id="s",
        _skill_policy=MagicMock(),  # Only factory-m0's engine reads it.
    )
    task._start_gateway_turn = partial(CodexEngineSession._start_gateway_turn, task)
    task.goal_status.return_value = {"status": goal_status}
    return task


_STARTS = [CodexEngineSession.start_review, CodexEngineSession.resume_goal]
if hasattr(CodexEngineSession, "compact"):  # factory-m0 runs a compaction as a turn: test_coding_codex_adapter.py.
    _STARTS.append(CodexEngineSession.compact)


@pytest.mark.parametrize("start", _STARTS)
@pytest.mark.parametrize(("answer", "allowed", "cards"), [
    (ApprovalDecision.approve_once, True, 2),
    (ApprovalDecision.deny, False, 2),
    (ApprovalDecision.approve_session, True, 1),
])
def test_what_starts_after_a_turn_asks_again_unless_the_site_is_allowed_for_the_task(
    start, answer, allowed, cards,
) -> None:
    opened: list = []
    gateway = site_gateway.SiteGateway(partial(_broker([], opened, answer).request, "s"))
    try:
        gateway.start_turn()
        assert [gateway.allows("example.net", 443) for _ in range(2)] == [allowed] * 2
        assert len(opened) == 1
        start(_task_with(gateway))
        assert [gateway.allows("example.net", 443) for _ in range(2)] == [allowed] * 2
        assert len(opened) == cards
    finally:
        gateway.close()


def test_a_refused_resume_keeps_the_running_goals_answers(gateway) -> None:
    gateway.answers["example.net"] = "accept"
    assert gateway.allows("example.net", 443)
    with pytest.raises(RuntimeError, match="already active"):
        CodexEngineSession.resume_goal(_task_with(gateway, goal_status="active"))
    assert gateway.allows("example.net", 443)
    assert gateway.asked == ["example.net"]


@pytest.mark.parametrize("second", [SITE_METHOD, "item/commandExecution/requestApproval"])
def test_a_request_waits_its_turn_behind_a_site_card(second) -> None:
    opened: list = []
    broker = _broker([], opened)
    first_thread, first = _request(broker, SITE_METHOD, {"site": "one.net"})
    _until(lambda: opened)
    second_thread, later = _request(broker, second, {"site": "two.net", "command": "ls"})
    time.sleep(0.2)
    assert len(opened) == 1 and not later
    broker.resolve("s", opened[0].id, ApprovalDecision.deny)
    _until(lambda: len(opened) == 2)
    broker.resolve("s", opened[1].id, ApprovalDecision.approve_once)
    first_thread.join(5)
    second_thread.join(5)
    assert (first, later) == ([{"decision": "decline"}], [{"decision": "accept"}])


@pytest.mark.parametrize(("changes", "expected"), [
    ({}, True),
    ({"permission_mode": PermissionMode.workspace}, True),
    ({"permission_mode": PermissionMode.read_only}, False),
    ({"permission_mode": PermissionMode.full_access}, False),
    ({"task_mode": "plan"}, False),
    ({"network_access": True}, False),
    ({"worker_storage_root": "/worker"}, False),
    ({"inference_base_url": "https://models.example"}, False),
    ({"environment": (("HTTPS_PROXY", "http://proxy:1"),)}, False),
])
def test_which_tasks_use_the_gateway(monkeypatch, changes, expected) -> None:
    for name in site_gateway._PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    config = EngineSessionConfig(**{"model": "fable", "permission_mode": PermissionMode.supervised, **changes})
    assert codex_config.uses_site_gateway(config, "darwin") is expected
    assert codex_config.uses_site_gateway(config, "linux") is False


def test_a_terminal_leaves_the_gateway(monkeypatch) -> None:
    for name in site_gateway._PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "intranet")
    environment = site_gateway.terminal_environment()
    assert environment["HTTPS_PROXY"] is None and environment["NO_PROXY"] == "intranet"
