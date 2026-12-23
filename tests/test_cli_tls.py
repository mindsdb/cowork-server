"""Check TLS in a fresh cowork-server process against a throwaway HTTPS origin."""

from __future__ import annotations

import os
import ssl
import subprocess
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID


# Observe the first actual settings read and the contexts returned by ssl
# starting *before* the CLI imports its dependencies. Replace only the serving
# loop, so the HTTP client runs with the settings and trust of a normal start.
_CLI = """
import asyncio
import ssl
import sys

settings = []
contexts = []
def observe(frame, event, result):
    if event == "call" and frame.f_code.co_name == "get_app_settings":
        if frame.f_globals["__name__"] == "cowork.common.settings.app_settings":
            settings.append(ssl.SSLContext)
    if event == "return" and frame.f_code is ssl.create_default_context.__code__ and result is not None:
        contexts.append(type(result))

sys.setprofile(observe)
from cowork import cli
import truststore

async def probe():
    import httpx
    async with httpx.AsyncClient(timeout=5) as client:
        for host, trusted in [("localhost", sys.argv[2] == "trusted"), ("127.0.0.1", False)]:
            try:
                response = await client.get(f"https://{host}:{sys.argv[1]}/")
            except httpx.ConnectError as error:
                cause = error
                while cause and not isinstance(cause, ssl.SSLCertVerificationError):
                    cause = cause.__cause__ or cause.__context__
                assert cause and not trusted, error
            else:
                assert trusted and response.status_code == 204, host

def run(server):
    asyncio.run(probe())
    server.started = True

cli.uvicorn.Server.run = run
cli.main([])
sys.setprofile(None)
assert settings and settings[0] is truststore.SSLContext, settings
assert contexts and set(contexts) == {truststore.SSLContext}, contexts
"""


def _probe(folder: Path, port: int, *, trusted: bool, bundle: Path | None = None) -> None:
    env = {
        name: value for name, value in os.environ.items()
        if name.upper() in {"PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "LANG"}
    }
    env.update(
        HOME=str(folder), USERPROFILE=str(folder), COWORK_HOME=str(folder / "home"),
        PYTHONPATH=str(Path(__file__).resolve().parents[1]), DATABASE_URI="sqlite://",
        PYTHON_DOTENV_DISABLED="1", NO_PROXY="*",
    )
    if bundle is not None:
        env["SSL_CERT_FILE"] = str(bundle)
    result = subprocess.run(
        [sys.executable, "-c", _CLI, str(port), "trusted" if trusted else "untrusted"],
        env=env, cwd=folder, capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr


def _new_ca() -> tuple[x509.Certificate, ec.EllipticCurvePrivateKey]:
    now = datetime.now(UTC)
    ca_key = ec.generate_private_key(ec.SECP256R1())
    issuer = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, f"CLI test {x509.random_serial_number():x}")])
    root = (
        x509.CertificateBuilder()
        .issuer_name(issuer)
        .subject_name(issuer)
        .serial_number(x509.random_serial_number())
        .public_key(ca_key.public_key())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(hours=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
        .add_extension(x509.KeyUsage(False, False, False, False, False, True, True, False, False), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    return root, ca_key


def _certificates(folder: Path) -> tuple[x509.Certificate, ssl.SSLContext]:
    root, ca_key = _new_ca()
    now = datetime.now(UTC)
    key = ec.generate_private_key(ec.SECP256R1())
    leaf = (
        x509.CertificateBuilder()
        .issuer_name(root.subject)
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")]))
        .serial_number(x509.random_serial_number())
        .public_key(key.public_key())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(minutes=30))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), critical=False)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    chain = folder / "localhost.crt"
    try:
        chain.write_bytes(
            key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
            + leaf.public_bytes(serialization.Encoding.PEM)
        )
        server.load_cert_chain(chain)
    finally:
        chain.unlink(missing_ok=True)
    return root, server


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(204)
        self.end_headers()


@contextmanager
def _hosted_machine_root(folder: Path, root: x509.Certificate) -> Iterator[None]:
    """Trust only this test's new root in the disposable GitHub-hosted runner's machine store.

    The user's own trust settings can't be written headless: ``security add-trusted-cert``
    without ``-d`` asks for authorization, and ``certutil -user -addstore Root`` asks the user
    to confirm, so either waits out its timeout. The runner's admin account writes the
    machine stores (macOS admin trust settings and System keychain, the Windows LocalMachine
    Root store) without a prompt, and native verification reads them too."""
    if os.environ.get("COWORK_TEST_NATIVE_TRUST") != "github-hosted" or os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("The native trust fixture requires a GitHub-hosted job")

    def run(*args: str | Path) -> None:
        subprocess.run(args, check=True, timeout=60, stdin=subprocess.DEVNULL)

    cert = folder / "root.cer"
    cert.write_bytes(root.public_bytes(serialization.Encoding.DER))
    # Address just the generated certificate by its SHA-1 thumbprint when removing it.
    thumbprint = root.fingerprint(hashes.SHA1()).hex()
    if sys.platform == "darwin":
        security = "/usr/bin/security"
        keychain = "/Library/Keychains/System.keychain"
        run("sudo", "-n", security, "add-trusted-cert", "-d", "-r", "trustRoot", "-p", "ssl", "-k", keychain, cert)
        try:
            yield
        finally:
            # remove-trusted-cert asks for authorization even as root, so it would wait out its timeout.
            # With the certificate gone from the keychain, its admin trust setting matches nothing.
            run("sudo", "-n", security, "delete-certificate", "-Z", thumbprint.upper(), keychain)
    elif sys.platform == "win32":
        run("certutil.exe", "-f", "-addstore", "Root", cert)
        try:
            yield
        finally:
            run("certutil.exe", "-delstore", "Root", thumbprint)
    else:
        raise RuntimeError("The native trust fixture needs a desktop runner")


def test_cli_verifies_https_with_the_launch_roots(tmp_path: Path) -> None:
    root, context = _certificates(tmp_path)
    bundle = tmp_path / "terminal.crt"
    bundle.write_bytes(root.public_bytes(serialization.Encoding.PEM))
    unrelated = tmp_path / "unrelated.crt"
    unrelated.write_bytes(_new_ca()[0].public_bytes(serialization.Encoding.PEM))
    with HTTPServer(("127.0.0.1", 0), _Handler) as origin:
        origin.socket = context.wrap_socket(origin.socket, server_side=True)
        thread = threading.Thread(target=origin.serve_forever, daemon=True)
        thread.start()
        try:
            _probe(tmp_path, origin.server_port, trusted=False)
            _probe(tmp_path, origin.server_port, trusted=False, bundle=unrelated)
            _probe(tmp_path, origin.server_port, trusted=True, bundle=bundle)
            if "COWORK_TEST_NATIVE_TRUST" in os.environ:
                with _hosted_machine_root(tmp_path, root):
                    _probe(tmp_path, origin.server_port, trusted=True)
        finally:
            origin.shutdown()
            thread.join(timeout=5)
