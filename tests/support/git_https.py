"""A Git remote over HTTPS on 127.0.0.1 that by default refuses every request, with a 401 unless a test gives another refusal,
or redirects it, and records the path of each request that reached it.

Its certificate is self-signed, so Git reaches it only with ``GIT_SSL_NO_VERIFY`` set. Every TLS library Git uses
honors that, while Git for Windows' Secure Channel ignores a certificate file. ``plant_credential_helper`` writes a
user Git config whose credential helper records each time Git asks it.
"""

from __future__ import annotations

import datetime
import ipaddress
import ssl
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
from typing import Literal

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

from cowork.coding.workspace import GitRunner


@dataclass(frozen=True)
class GitHttpsRemote:
    #: ``https://127.0.0.1:<port>``, where every repository path answers the same way.
    origin: str
    #: The path and query of every request so far, oldest first.
    seen: list[str]


@dataclass(frozen=True)
class Refusal:
    """A refusal's status, and the plain text that Git prints after ``remote:``."""

    status: int
    text: str = ""


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, *, seen: list[str], redirect: bool, refusal: Refusal, allow_discovery: bool) -> None:
        self.seen = seen
        self.refusal = refusal
        self.redirect = redirect
        self.allow_discovery = allow_discovery
        super().__init__(("127.0.0.1", 0), _Handler)

    def server_bind(self) -> None:
        # HTTPServer.server_bind looks up the host's name; skip that lookup.
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def _answer(self) -> None:
        self.server.seen.append(self.path)
        body = b""
        if self.server.redirect and not self.path.startswith("/moved/"):
            self.send_response(302)
            self.send_header("Location", f"/moved{self.path}")
        elif self.server.allow_discovery and self.path.endswith("/info/refs?service=git-upload-pack"):
            # Advertise an empty repository over smart HTTP. Only receive-pack should fail in push refusal tests.
            self.send_response(200)
            self.send_header("Content-Type", "application/x-git-upload-pack-advertisement")
            body = b"001e# service=git-upload-pack\n00000000"
        else:
            self.send_response(self.server.refusal.status)
            if self.server.refusal.status == 401:
                self.send_header("WWW-Authenticate", 'Basic realm="GitHub"')
            body = self.server.refusal.text.encode()
            if body:
                self.send_header("Content-Type", "text/plain; charset=UTF-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = _answer

    def log_message(self, format: str, *args: object) -> None:
        pass


def _certificate(folder: Path) -> ssl.SSLContext:
    """A self-signed certificate for 127.0.0.1, written to ``folder``, in a server context."""
    now = datetime.datetime.now(datetime.UTC)
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    certificate = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=1))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), critical=False)
        .sign(key, hashes.SHA256())
    )
    folder.mkdir(parents=True, exist_ok=True)
    certificate_file, key_file = folder / "remote.crt", folder / "remote.key"
    certificate_file.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption(),
    ))
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certificate_file, key_file)
    return context


@contextmanager
def git_https_remote(
    *, folder: Path, redirect: bool = False, refusal: Refusal = Refusal(status=401), allow_discovery: bool = False,
) -> Iterator[GitHttpsRemote]:
    """Serve the remote until the block ends. With ``redirect``, each request outside ``/moved/`` gets a 302 to the
    same path under ``/moved/``. With ``allow_discovery``, Git may list heads before the refused push."""
    seen: list[str] = []
    server = _Server(seen=seen, redirect=redirect, refusal=refusal, allow_discovery=allow_discovery)
    server.socket = _certificate(folder).wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield GitHttpsRemote(origin=f"https://127.0.0.1:{server.server_port}", seen=seen)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@dataclass(frozen=True)
class PlantedHelper:
    #: The user Git config that names the helper, where a test may add more settings.
    config: Path
    #: The file the helper appends each action Git asks it for to; it exists only once Git asked.
    asked: Path


def plant_credential_helper(
    *, folder: Path, monkeypatch: pytest.MonkeyPatch, variable: Literal["GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM"],
) -> PlantedHelper:
    """Write a Git config in ``folder`` whose credential helper records each action Git asks it for, and make
    ``variable`` name it, as the user's global or system config. Git then reaches ``git_https_remote``'s self-signed
    remote, and no askpass program answers in the helper's place."""
    planted = PlantedHelper(config=folder / "user.gitconfig", asked=folder / "asked.log")
    GitRunner().run(folder, "config", "--file", str(planted.config), "credential.helper",
                    f"!f() {{ echo \"$1\" >> '{planted.asked.as_posix()}'; }}; f")
    monkeypatch.delenv("GIT_CONFIG_NOSYSTEM", raising=False)
    monkeypatch.setenv(variable, str(planted.config))
    monkeypatch.setenv("GIT_SSL_NO_VERIFY", "1")
    for askpass in ("GIT_ASKPASS", "SSH_ASKPASS"):
        monkeypatch.delenv(askpass, raising=False)
    return planted
