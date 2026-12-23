"""Decide which sites a Code Mode task's commands may reach.

Codex's sandbox lets commands connect only to Codex's own local proxy, and that
proxy forwards every outside connection here. A listed developer site passes. Any
other site asks the person, once per turn, or once per task if they choose that.
Connections to localhost stay inside Codex's proxy and never arrive here.

Codex can hold a site list itself, but approving a command doesn't get past it, and
its own per-site question needs an admin file that applies to the whole computer.

The gateway fails closed: when it stops, commands have no way out.
"""
from __future__ import annotations

import ipaddress
import logging
import os
import re
import socket
import socketserver
import threading
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

from cowork.coding.approvals import SITE_METHOD

logger = logging.getLogger(__name__)

#: Sites everyday development needs, with their subdomains. A command can also send data to them, so this holds
#: source hosts, package registries and their documentation, and leaves out general cloud storage.
DEVELOPER_SITES = frozenset({
    # Source hosts
    "github.com", "githubusercontent.com", "gitlab.com", "bitbucket.org",
    # JavaScript
    "npmjs.org", "npmjs.com", "yarnpkg.com", "nodejs.org", "jsr.io", "deno.land", "bun.sh",
    # Python
    "pypi.org", "pythonhosted.org", "pypa.io", "python.org", "astral.sh", "anaconda.org", "conda.io",
    # Other languages
    "crates.io", "rust-lang.org", "rustup.rs", "golang.org", "go.dev", "rubygems.org", "ruby-lang.org",
    "packagist.org", "getcomposer.org", "maven.org", "maven.apache.org", "gradle.org", "nuget.org", "hex.pm",
    "pub.dev", "cocoapods.org", "swift.org",
    # Systems and containers
    "brew.sh", "debian.org", "ubuntu.com", "alpinelinux.org", "docker.io", "docker.com", "ghcr.io", "quay.io",
})
#: Codex itself calls these when it starts, for features Cowork doesn't use. Refused without asking, because the
#: person would see a question about a site no command named.
_CODEX_SITES = frozenset({"chatgpt.com", "openai.com"})
_WEB_PORTS = frozenset({80, 443})
_HOST = re.compile(r"(?=.{1,253}\Z)[a-z0-9_](?:[a-z0-9_-]*[a-z0-9])?(?:\.[a-z0-9_](?:[a-z0-9_-]*[a-z0-9])?)*")
_PROXY_VARIABLES = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")
_BYPASS_VARIABLES = ("NO_PROXY", "no_proxy")
_CONNECT_SECONDS = 15
_MAX_HEAD_BYTES = 64 * 1024
_CHUNK = 64 * 1024

Ask = Callable[[str, dict[str, Any]], Mapping[str, Any]]


def is_listed(host: str, sites: frozenset[str] = DEVELOPER_SITES) -> bool:
    """Whether ``host`` is one of ``sites`` or under one."""
    labels = host.split(".")
    return any(".".join(labels[index:]) in sites for index in range(len(labels)))


def behind_proxy(environment: Mapping[str, str]) -> bool:
    """Whether this computer, or the project's ``environment``, reaches the web through a proxy. The gateway connects
    directly, so it can't be used then."""
    return any(environment.get(name) or os.environ.get(name) for name in _PROXY_VARIABLES)


def terminal_environment() -> dict[str, str | None]:
    """Take the gateway out of a terminal, which is the person's own shell. ``None`` unsets a variable."""
    return {name: os.environ.get(name) for name in (*_PROXY_VARIABLES, *_BYPASS_VARIABLES)}


class SiteGateway:
    """A local proxy for one task. ``ask`` opens an approval card and blocks until it is answered."""

    def __init__(self, ask: Ask) -> None:
        self._ask = ask
        self._lock = threading.Lock()
        self._turn = 0
        self._answers: dict[str, bool] = {}
        self._asking: dict[str, threading.Lock] = {}
        self._server = _Server(("127.0.0.1", 0), _Connection)
        self._server.gateway = self
        threading.Thread(target=self._server.serve_forever, name="code-site-gateway", daemon=True).start()

    @property
    def environment(self) -> dict[str, str]:
        """The variables that send Codex's proxy here. The bypass list is ours too: a site on the person's own list
        would otherwise go out directly."""
        url = f"http://127.0.0.1:{self._server.server_address[1]}"
        return {**dict.fromkeys(_PROXY_VARIABLES, url), **dict.fromkeys(_BYPASS_VARIABLES, "127.0.0.1,localhost,::1")}

    def start_turn(self) -> None:
        """Forget the last turn's answers. A site allowed for the task is remembered with its other approvals."""
        with self._lock:
            self._turn += 1
            self._answers.clear()
            self._asking.clear()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()

    def allows(self, host: str, port: int) -> bool:
        if port in _WEB_PORTS and is_listed(host):
            return True
        if is_listed(host, _CODEX_SITES):
            return False
        site = host if port in _WEB_PORTS else f"{host}:{port}"
        with self._lock:
            turn, asking = self._turn, self._asking.setdefault(site, threading.Lock())
        # A command often opens many connections to one site. They share one question.
        with asking:
            with self._lock:
                if turn != self._turn:
                    return False
                if site in self._answers:
                    return self._answers[site]
            try:
                allowed = self._ask(SITE_METHOD, {"site": site}).get("decision") == "accept"
            except Exception as exc:  # noqa: BLE001 - a question that can't be asked is a refusal.
                logger.warning("Could not ask about a site a command wants to reach (%s)", type(exc).__name__)
                return False
            with self._lock:
                if turn != self._turn:
                    return False
                self._answers[site] = allowed
            return allowed


class _Server(socketserver.ThreadingTCPServer):
    daemon_threads = True
    block_on_close = False
    gateway: SiteGateway

    def handle_error(self, request, client_address) -> None:
        logger.debug("A command's connection ended early", exc_info=True)


class _Connection(socketserver.StreamRequestHandler):
    server: _Server

    def handle(self) -> None:
        head = self._read_head()
        if head is None:
            return self._refuse(400, "Bad request")
        method, target, headers = head
        try:
            url = urlsplit(f"//{target}" if method == "CONNECT" else target)
            host, port = (url.hostname or "").rstrip(".").lower(), url.port or 80
        except ValueError:
            return self._refuse(400, "Bad request")
        if (method != "CONNECT" and url.scheme != "http") or not _HOST.fullmatch(host):
            return self._refuse(400, "Bad request")
        # Ask before looking the name up: a lookup alone can carry data to whoever runs the site's DNS.
        if _is_private(host) or not self.server.gateway.allows(host, port):
            return self._refuse(403, f"Cowork blocked the connection to {host}")
        addresses = _public_addresses(host, port)
        if not addresses:
            return self._refuse(502, f"{host} has no public address")
        remote = _connect(addresses)
        if remote is None:
            return self._refuse(502, f"Could not connect to {host}")
        with remote:
            if method == "CONNECT":
                self.wfile.write(b"HTTP/1.1 200 Connection established\r\n\r\n")
            else:
                path = (url.path or "/") + (f"?{url.query}" if url.query else "")
                remote.sendall("\r\n".join([f"{method} {path} HTTP/1.1", *headers, "Connection: close", "", ""]).encode("latin-1"))
            self._relay(remote)

    def _read_head(self) -> tuple[str, str, list[str]] | None:
        lines: list[str] = []
        size = 0
        while True:
            line = self.rfile.readline(_MAX_HEAD_BYTES)
            size += len(line)
            if not line.endswith(b"\n") or size > _MAX_HEAD_BYTES:
                return None
            text = line.decode("latin-1").rstrip("\r\n")
            if not text:
                break
            lines.append(text)
        parts = lines[0].split(" ") if lines else []
        if len(parts) != 3:
            return None
        dropped = ("proxy-", "connection:", "keep-alive:")
        return parts[0].upper(), parts[1], [line for line in lines[1:] if not line.lower().startswith(dropped)]

    def _refuse(self, status: int, reason: str) -> None:
        body = f"{reason}\n".encode()
        self.wfile.write(
            f"HTTP/1.1 {status} Refused\r\nContent-Type: text/plain\r\nContent-Length: {len(body)}\r\n"
            "Connection: close\r\n\r\n".encode() + body
        )

    def _relay(self, remote: socket.socket) -> None:
        def upload() -> None:
            _copy(lambda: self.rfile.read1(_CHUNK), remote)

        sender = threading.Thread(target=upload, name="code-site-upload", daemon=True)
        sender.start()
        _copy(lambda: remote.recv(_CHUNK), self.connection)
        # The site has finished. End the upload too, or a client that never closes would hold its thread.
        for end in (self.connection, remote):
            try:
                end.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        sender.join(timeout=5)


def _copy(read: Callable[[], bytes], target: socket.socket) -> None:
    try:
        while chunk := read():
            target.sendall(chunk)
        target.shutdown(socket.SHUT_WR)
    except (OSError, ValueError):
        pass


def _is_private(host: str) -> bool:
    """Whether ``host`` is a literal address outside the public internet."""
    try:
        return not ipaddress.ip_address(host).is_global
    except ValueError:
        return False


def _public_addresses(host: str, port: int) -> list[tuple[int, tuple]]:
    """Where to connect, or nothing when any address is private: a public name must not lead into this network."""
    try:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        return []
    if any(not ipaddress.ip_address(address[0].split("%")[0]).is_global for *_rest, address in found):
        return []
    return [(family, address) for family, _type, _proto, _name, address in found]


def _connect(addresses: list[tuple[int, tuple]]) -> socket.socket | None:
    # Connect to the addresses already checked. Looking the name up again could give a private one.
    for family, address in addresses:
        remote = socket.socket(family, socket.SOCK_STREAM)
        try:
            remote.settimeout(_CONNECT_SECONDS)
            remote.connect(address)
            remote.settimeout(None)
            return remote
        except OSError:
            remote.close()
    return None
