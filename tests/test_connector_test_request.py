"""The server runs a custom connector's test request and judges the answer.

Every host is judged before the first request, every request dials only the
addresses that were judged, and the answer must look like data before the
member is shown a masked preview. These run the real runner against an
``httpx.MockTransport`` and a stub resolver.
"""
from __future__ import annotations

import asyncio
import base64
import copy
import ipaddress
import json
import logging
import random
import re
import ssl
from urllib.parse import quote, quote_plus

import httpx
import pytest

from anton.core.utils.write_check import http_write_rule_matches, parse_http_write_rules

from cowork.services.connectors import connector_test_run
from cowork.services.connectors.connector_test_run import ConnectorTestError, run_test_request
from tests._logging_assertions import assert_log_fields
from tests._tls_origin import certificates

SECRET = "s3cr3t-Value/with+chars@x"
CLIENT_ID = "planner-client"
ISSUED = "tok_issued_0123456789abcdef"
#: A credential the data step issues, which the test has not seen before.
FRESH = "fresh_issued_9876543210fedcba"
BASE64 = "dGhpcyBpcyBhIHRva2VuIHZhbA=="
ROWS = [{"sku": "A-1", "qty": 4, "price": 12.5}, {"sku": "B-2", "qty": 1, "price": 3.0}]

CLIENT_REQUEST = {
    "token": {
        "method": "POST", "url": "https://auth.example.com/oauth2/token",
        "form": {"grant_type": "client_credentials"},
        "basic_auth": ["{{client_id}}", "{{client_secret}}"],
        "token_field": "access_token",
    },
    "data": {
        "method": "POST", "url": "https://api.example.com/integration/V1/query",
        "headers": {"Authorization": "Bearer {{token}}"},
        "json_body": {"query": "select * limit 5"},
    },
}
VALUES = {"client_id": CLIENT_ID, "client_secret": SECRET}
SECRETS = ["client_secret"]
PUBLIC = {"auth.example.com": "93.184.216.10", "api.example.com": "93.184.216.20"}


class Api:
    """A mock API: answers by path and records every request it got."""

    def __init__(self, data: object = None, *, data_status: int = 200, raw: bytes | None = None) -> None:
        self.requests: list[httpx.Request] = []
        self.data = {"rows": ROWS} if data is None else data
        self.data_status = data_status
        self.raw = raw

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path.endswith("/token"):
            return httpx.Response(200, json={"access_token": ISSUED, "token_type": "bearer", "expires_in": 3600})
        if self.raw is not None:
            return httpx.Response(self.data_status, content=self.raw)
        return httpx.Response(self.data_status, json=self.data)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)


def resolver(table: dict[str, str | list[str]]):
    """A getaddrinfo stub answering from ``table``; an unknown name fails."""
    asked: list[str] = []

    def resolve(host, _port, type=None):
        asked.append(host)
        if host not in table:
            raise OSError("unknown host")
        answers = table[host] if isinstance(table[host], list) else [table[host]]
        return [(None, None, None, "", (a, 443)) for a in answers]

    resolve.asked = asked
    return resolve


@pytest.fixture(autouse=True)
def no_allowlist(monkeypatch):
    monkeypatch.delenv("ANTON_WRITE_APPROVAL", raising=False)
    monkeypatch.delenv("ANTON_WRITE_APPROVAL_HTTP", raising=False)
    monkeypatch.delenv(connector_test_run.ALLOWLIST_ENV, raising=False)
    connector_test_run.private_allowlist.cache_clear()
    yield
    connector_test_run.private_allowlist.cache_clear()


def hold(monkeypatch, rules: str, *, approval: str = "true") -> None:
    """Set the write-approval rules in the process environment, as anton reads them."""
    monkeypatch.setenv("ANTON_WRITE_APPROVAL", approval)
    monkeypatch.setenv("ANTON_WRITE_APPROVAL_HTTP", rules)


def allow(monkeypatch, value: str) -> None:
    monkeypatch.setenv(connector_test_run.ALLOWLIST_ENV, value)
    connector_test_run.private_allowlist.cache_clear()


async def run(request=CLIENT_REQUEST, values=VALUES, *, api=None, table=PUBLIC, **kwargs):
    api = api or Api()
    outcome = await run_test_request(
        request, values, secret_names=SECRETS, resolver=resolver(table), transport=api.transport, **kwargs,
    )
    return outcome, api


def with_url(url: str, request=CLIENT_REQUEST) -> dict:
    out = copy.deepcopy(request)
    out["data"]["url"] = url
    return out


async def refused(words: str, *args, **kwargs) -> Api:
    api = kwargs.pop("api", None) or Api()
    with pytest.raises(ConnectorTestError) as exc:
        await run(*args, api=api, **kwargs)
    assert words in str(exc.value)
    for value in (SECRET, ISSUED, CLIENT_ID):
        assert value not in str(exc.value)
    return api


class TestAClientCredentialsApiQueriedByPost:
    @pytest.mark.asyncio
    async def test_it_fetches_a_token_then_rows_and_previews_them(self):
        outcome, api = await run()

        token_call, data_call = api.requests
        assert token_call.headers["authorization"] == "Basic " + base64.b64encode(f"{CLIENT_ID}:{SECRET}".encode()).decode()
        assert data_call.headers["authorization"] == f"Bearer {ISSUED}"
        assert json.loads(data_call.content) == {"query": "select * limit 5"}
        preview = outcome.preview
        assert (preview.status, preview.item_count, preview.keys) == (200, 2, ["rows"])
        assert (preview.token_host, preview.data_host) == ("auth.example.com", "api.example.com")
        assert json.loads(preview.first_item) == ROWS[0]

    @pytest.mark.asyncio
    async def test_each_request_dials_the_vetted_address_under_its_own_name(self):
        _, api = await run()

        assert [r.url.host for r in api.requests] == ["93.184.216.10", "93.184.216.20"]
        assert [r.headers["host"] for r in api.requests] == ["auth.example.com", "api.example.com"]
        assert [r.extensions["sni_hostname"] for r in api.requests] == ["auth.example.com", "api.example.com"]

    @pytest.mark.asyncio
    async def test_the_client_ignores_environment_proxies_and_redirects(self, monkeypatch):
        """httpx skips environment proxies whenever a transport is injected, so
        a request cannot show this; the client's own settings are the check."""
        built = []
        real = connector_test_run.httpx.AsyncClient

        def client(**kwargs):
            built.append(kwargs)
            return real(**kwargs)

        monkeypatch.setattr(connector_test_run.httpx, "AsyncClient", client)
        await run()
        assert [(k["trust_env"], k["follow_redirects"]) for k in built] == [(False, False), (False, False)]

    @pytest.mark.asyncio
    async def test_a_redirect_is_not_followed(self):
        class Redirect(Api):
            def __call__(self, request):
                self.requests.append(request)
                if request.url.path.endswith("/token"):
                    return httpx.Response(200, json={"access_token": ISSUED})
                return httpx.Response(302, headers={"location": "http://169.254.169.254/latest"})

        api = await refused("HTTP 302", api=Redirect())
        assert len(api.requests) == 2


class TestEveryHostIsJudgedBeforeAnyRequest:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("address", [
        "169.254.169.254", "fe80::1", "fd00:ec2::254", "100.100.100.200", "192.0.0.192", "0.0.0.0", "::",
        "198.18.0.1", "240.0.0.1", "255.255.255.255", "224.0.0.251", "fec0::1", "64:ff9b::a9fe:a9fe",
    ])
    async def test_an_address_no_test_may_reach_is_refused_even_when_allowlisted(self, monkeypatch, address):
        allow(monkeypatch, f"api.example.com,{address}/128" if ":" in address else f"api.example.com,{address}/32")
        api = await refused("no test may reach", table={**PUBLIC, "api.example.com": address})
        assert api.requests == []

    @pytest.mark.asyncio
    async def test_one_refused_answer_refuses_the_whole_host(self):
        api = await refused("no test may reach", table={**PUBLIC, "api.example.com": ["93.184.216.20", "169.254.169.254"]})
        assert api.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("address", ["127.0.0.1", "0.0.0.0", "::ffff:127.0.0.1", "::1"])
    async def test_this_server_is_never_reached(self, monkeypatch, address):
        allow(monkeypatch, "cowork.local")
        port = connector_test_run.get_app_settings().port
        url = f"https://cowork.local:{port}/api/v1/health"
        api = await refused("Cowork itself", with_url(url), table={**PUBLIC, "cowork.local": address})
        assert api.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("address", [
        "172.30.9.20", "::ffff:172.30.9.20", "64:ff9b::ac1e:914", "fd30::20", "127.0.0.1", "127.8.8.8", "::1", "0.0.0.0",
    ])
    @pytest.mark.parametrize("port", [8443, None])
    @pytest.mark.parametrize("listed", ["cowork.internal", "172.30.0.0/16,fd30::/16,127.0.0.0/8,::1/128,64:ff9b::/96"])
    async def test_a_shared_deployment_never_tests_its_own_machine(
        self, monkeypatch, personal_deployment, address, port, listed,
    ):
        """At any port, by address or by a hostname the operator listed: the
        server's interfaces and loopback are nobody's own to test there."""
        monkeypatch.setattr(connector_test_run, "_own_addresses", lambda: frozenset({
            ipaddress.ip_address("172.30.9.20"), ipaddress.ip_address("fd30::20"),
        }))
        allow(monkeypatch, listed)
        url = f"https://cowork.internal{f':{port}' if port else ''}/v1/data"
        api = await refused("Cowork itself", with_url(url), table={**PUBLIC, "cowork.internal": address})
        assert api.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("address", ["10.0.0.5", "192.168.1.10", "100.64.0.1", "fd12::5", "64:ff9b::a00:5"])
    async def test_a_shared_deployment_refuses_a_private_host_the_operator_did_not_list(
        self, monkeypatch, personal_deployment, address,
    ):
        """Nobody is asked there: the request leaves from the operator's network."""
        monkeypatch.setattr(connector_test_run, "_own_addresses", lambda: frozenset())
        api = await refused("operator has not allowed", table={**PUBLIC, "api.example.com": address})
        assert api.requests == []

    @pytest.mark.asyncio
    async def test_a_shared_deployment_ignores_a_persons_approval(self, monkeypatch, personal_deployment):
        monkeypatch.setattr(connector_test_run, "_own_addresses", lambda: frozenset())
        key = connector_test_run.approval_key("data", "POST", "https", "api.example.com", 443)
        api = await refused(
            "operator has not allowed", table={**PUBLIC, "api.example.com": "10.0.0.5"}, approved={key: ("10.0.0.5",)},
        )
        assert api.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("listed", [
        "172.30.9.10", "172.30.9.10/32", "172.30.9.10,auth.example.com,api.example.com",
    ])
    async def test_a_shared_deployment_reaches_a_private_address_the_operator_listed(
        self, monkeypatch, personal_deployment, listed,
    ):
        monkeypatch.setattr(connector_test_run, "_own_addresses", lambda: frozenset())
        allow(monkeypatch, listed)
        outcome, api = await run(table={"auth.example.com": "172.30.9.10", "api.example.com": "172.30.9.10"})
        assert outcome.private_host is None and outcome.preview is not None
        assert [r.headers["host"] for r in api.requests] == ["auth.example.com", "api.example.com"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("listed", "url"), [
        ("auth.example.com,api.example.com", "https://api.example.com/v1/data"),
        ("172.30.9.10,auth.example.com", "https://api.example.com/v1/data"),
        ("172.30.9.10,auth.example.com,api.example.com", "https://172.30.9.10/v1/data"),
        ("172.30.9.10,auth.example.com,api.example.com", "https://other.example.com:5432/v1/data"),
        ("172.30.9.0/24,auth.example.com,api.example.com", "https://api.example.com/v1/data"),
    ], ids=["names only", "host not named", "address literal", "another host and port", "resolves outside the range"])
    async def test_a_shared_deployment_needs_the_name_and_the_address_listed(
        self, monkeypatch, personal_deployment, listed, url,
    ):
        """A listed name alone would be dialled wherever its DNS points, and a
        listed address alone would open every host and port behind it."""
        monkeypatch.setattr(connector_test_run, "_own_addresses", lambda: frozenset())
        allow(monkeypatch, listed)
        table = {
            "auth.example.com": "172.30.9.10", "other.example.com": "172.30.9.10",
            "api.example.com": "172.30.11.10" if "/24" in listed else "172.30.9.10",
        }
        api = await refused("operator has not allowed", with_url(url), table=table)
        assert [r.headers["host"] for r in api.requests] in ([], ["auth.example.com"])

    @pytest.mark.asyncio
    async def test_a_single_user_install_takes_a_listed_name_or_a_listed_address(self, monkeypatch):
        allow(monkeypatch, "auth.example.com,api.example.com")
        outcome, _api = await run(table={"auth.example.com": "10.0.0.5", "api.example.com": "10.0.0.6"})
        assert outcome.private_host is None and outcome.preview is not None

    @pytest.mark.asyncio
    async def test_a_single_user_install_still_offers_this_computer_on_another_port(self, monkeypatch):
        monkeypatch.setattr(connector_test_run, "_own_addresses", lambda: frozenset({ipaddress.ip_address("10.0.0.5")}))
        outcome, api = await run(with_url("http://localhost:9999/v1/data"), table={**PUBLIC, "localhost": "127.0.0.1"})
        assert outcome.private_host is not None and api.requests == []

    def test_the_interfaces_are_read_for_each_test_and_hold_this_machines_loopback(self):
        assert ipaddress.ip_address("127.0.0.1") in connector_test_run._own_addresses()
        assert not hasattr(connector_test_run._own_addresses, "cache_clear")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("address", ["10.0.0.5", "192.168.1.10", "172.16.0.9", "100.64.0.1", "fd12::5", "64:ff9b::a00:5"])
    async def test_a_private_host_asks_before_anything_is_sent(self, address):
        outcome, api = await run(table={**PUBLIC, "api.example.com": address})

        assert api.requests == []
        assert outcome.preview is None
        host = outcome.private_host
        assert (host.step, host.host, host.method, host.path, host.addresses) == (
            "data", "api.example.com", "POST", "/integration/V1/query", (address,),
        )

    @pytest.mark.asyncio
    async def test_the_question_names_every_address_and_whether_it_is_this_computer(self):
        outcome, _ = await run(table={**PUBLIC, "api.example.com": ["127.0.0.1", "::1"]})
        shown = outcome.private_host.to_dict()
        assert shown["addresses"] == ["127.0.0.1", "::1"] and shown["this_computer"] is True

    @pytest.mark.asyncio
    async def test_an_allowed_host_is_dialled_only_at_its_approved_addresses(self):
        table = {**PUBLIC, "api.example.com": "10.0.0.5"}
        first, _ = await run(table=table)
        approved = {first.private_host.key: first.private_host.addresses}

        # The name now answers with another address; the approved one is dialled.
        outcome, api = await run(table={**PUBLIC, "api.example.com": "10.9.9.9"}, approved=approved)
        assert outcome.preview is not None
        assert api.requests[-1].url.host == "10.0.0.5"

    @pytest.mark.asyncio
    async def test_an_operator_listed_host_or_range_needs_no_question(self, monkeypatch):
        for entry in ("api.example.com", "10.0.0.0/8", "API.Example.com."):
            allow(monkeypatch, entry)
            outcome, api = await run(table={**PUBLIC, "api.example.com": "10.0.0.5"})
            assert outcome.preview is not None and api.requests[-1].url.host == "10.0.0.5"

    @pytest.mark.asyncio
    async def test_the_allowlist_comes_only_from_the_process_environment(self, monkeypatch, tmp_path):
        monkeypatch.setenv("COWORK_HOME", str(tmp_path))
        (tmp_path / ".env").write_text(f"{connector_test_run.ALLOWLIST_ENV}=10.0.0.0/8\n")
        connector_test_run.private_allowlist.cache_clear()
        outcome, _ = await run(table={**PUBLIC, "api.example.com": "10.0.0.5"})
        assert outcome.private_host is not None

    @pytest.mark.asyncio
    async def test_the_host_vetted_is_the_one_dialled_and_shown(self):
        table = resolver({**PUBLIC, "api.example.com": "93.184.216.20"})
        api = Api()
        outcome = await run_test_request(
            with_url("https://api.example。com/integration/V1/query"), VALUES,
            secret_names=SECRETS, resolver=table, transport=api.transport,
        )
        assert table.asked[-1] == outcome.preview.data_host == api.requests[-1].headers["host"] == "api.example.com"

    @pytest.mark.asyncio
    async def test_http_goes_only_to_this_computer_once_it_is_allowed(self, monkeypatch):
        await refused("use https", with_url("http://api.example.com/q"))
        outcome, _ = await run(with_url("http://api.example.com/q"), table={**PUBLIC, "api.example.com": "127.0.0.1"})
        assert outcome.private_host is not None
        allow(monkeypatch, "127.0.0.1/32")
        outcome, api = await run(with_url("http://api.example.com/q"), table={**PUBLIC, "api.example.com": "127.0.0.1"})
        assert outcome.preview is not None and api.requests[-1].url.scheme == "http"
        allow(monkeypatch, "10.0.0.0/8")
        await refused("use https", with_url("http://api.example.com/q"), table={**PUBLIC, "api.example.com": "10.0.0.5"})


    @pytest.mark.asyncio
    async def test_an_approval_covers_only_its_own_step_method_scheme_and_port(self):
        table = {**PUBLIC, "api.example.com": "10.0.0.5"}
        first, _ = await run(table=table)
        approved = {first.private_host.key: first.private_host.addresses}

        for url in ("https://api.example.com:8443/integration/V1/query", "http://api.example.com/integration/V1/query"):
            outcome, api = await run(with_url(url), table=table, approved=approved)
            assert outcome.private_host is not None and api.requests == []
        request = copy.deepcopy(CLIENT_REQUEST)
        request["data"]["method"] = "GET"
        outcome, _ = await run(request, table=table, approved=approved)
        assert outcome.private_host is not None


async def _answer_rows(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Answer any request with one JSON row."""
    await reader.readuntil(b"\r\n\r\n")
    body = b'{"rows": [{"id": 1}]}'
    writer.write(
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
        + str(len(body)).encode() + b"\r\nConnection: close\r\n\r\n" + body
    )
    await writer.drain()
    writer.close()


class TestAnApiBehindTheOperatorsOwnCertificateAuthority:
    """The real client and a real TLS handshake, at the step that sends: the
    judging above it refuses loopback on a shared deployment."""

    HOST = "erp.example.test"

    @pytest.fixture(autouse=True)
    def no_started_certificates(self, monkeypatch):
        monkeypatch.delenv(connector_test_run.CA_FILE_ENV, raising=False)
        self._forget_the_start()
        yield
        self._forget_the_start()

    @staticmethod
    def _forget_the_start():
        connector_test_run.started_certificates.cache_clear()
        connector_test_run._shared_tls_context.cache_clear()

    def _start_with(self, monkeypatch, path):
        monkeypatch.setenv(connector_test_run.CA_FILE_ENV, str(path))
        connector_test_run.started_certificates()

    @pytest.fixture
    async def origin(self, tmp_path):
        server_context, _client, ca_file = certificates(tmp_path, self.HOST)
        server = await asyncio.start_server(_answer_rows, "127.0.0.1", 0, ssl=server_context)
        yield server.sockets[0].getsockname()[1], ca_file
        server.close()
        await server.wait_closed()

    async def _send(self, port: int):
        step = connector_test_run._build_step("data", {"method": "GET", "url": f"https://{self.HOST}:{port}/rows"}, {})
        return await connector_test_run._send_once(step, (ipaddress.ip_address("127.0.0.1"),), None)

    @pytest.mark.asyncio
    async def test_a_shared_deployment_trusts_the_file_the_server_started_with(self, monkeypatch, personal_deployment, origin):
        port, ca_file = origin
        self._start_with(monkeypatch, ca_file)

        status, body, _over_cap, _content_type = await self._send(port)

        assert (status, json.loads(body)) == (200, {"rows": [{"id": 1}]})
        # The built-in authorities stay trusted beside the operator's one.
        assert connector_test_run._tls_verify().cert_store_stats()["x509_ca"] > 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("prefix", [
        "# CA de l'équipe, Zürich — 2026\n".encode(), b"\xef\xbb\xbf", b"# caf\xe9\n", b"",
    ], ids=["utf-8 comment", "byte-order mark", "latin-1 comment", "plain"])
    async def test_a_bundle_with_a_comment_or_byte_order_mark_is_trusted(
        self, monkeypatch, tmp_path, personal_deployment, origin, prefix,
    ):
        port, origin_ca = origin
        bundle = tmp_path / "bundle.pem"
        bundle.write_bytes(prefix + origin_ca.read_bytes())
        self._start_with(monkeypatch, bundle)

        connector_test_run.check_started_certificates()
        status, _body, _over_cap, _content_type = await self._send(port)

        assert status == 200

    def test_a_shared_deployment_does_not_start_with_a_file_it_cannot_read(
        self, monkeypatch, tmp_path, personal_deployment,
    ):
        self._start_with(monkeypatch, tmp_path / "missing.pem")
        with pytest.raises(ValueError, match="SSL_CERT_FILE names a file that cannot be read"):
            connector_test_run.check_started_certificates()

    @pytest.mark.parametrize("content", [
        b"not a certificate\n",
        b"-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n",
    ], ids=["no block", "damaged block"])
    def test_a_shared_deployment_does_not_start_with_a_file_holding_no_usable_certificate(
        self, monkeypatch, tmp_path, personal_deployment, content,
    ):
        bundle = tmp_path / "bundle.pem"
        bundle.write_bytes(content)
        self._start_with(monkeypatch, bundle)
        with pytest.raises(ValueError, match="SSL_CERT_FILE names a file with no usable certificate in it"):
            connector_test_run.check_started_certificates()

    @pytest.mark.parametrize("damage", [
        lambda pem: pem[:60] + b"\xe9" + pem[60:],
        lambda pem: pem + b"-----BEGIN CERTIFICATE-----\nAAAA\n",
    ], ids=["a stray byte inside", "a second block with no end"])
    def test_a_good_certificate_damaged_as_openssl_refuses_does_not_start(
        self, monkeypatch, tmp_path, personal_deployment, damage,
    ):
        """The same file starts undamaged, and OpenSSL itself refuses it damaged."""
        _server, _client, ca = certificates(tmp_path, self.HOST)
        bundle = tmp_path / "bundle.pem"
        bundle.write_bytes(ca.read_bytes())
        self._start_with(monkeypatch, bundle)
        connector_test_run.check_started_certificates()

        bundle.write_bytes(damage(ca.read_bytes()))
        with pytest.raises(ssl.SSLError):
            ssl.create_default_context().load_verify_locations(cafile=str(bundle))
        connector_test_run.started_certificates.cache_clear()
        self._start_with(monkeypatch, bundle)
        with pytest.raises(ValueError, match="SSL_CERT_FILE names a file with no usable certificate in it"):
            connector_test_run.check_started_certificates()

    @pytest.mark.parametrize("bad", ["missing", "empty"])
    def test_an_org_deployment_starts_with_a_file_it_never_uses(
        self, monkeypatch, tmp_path, org_deployment, bad,
    ):
        monkeypatch.setenv("COWORK_TRUST_IDENTITY_HEADERS", "true")
        connector_test_run.get_app_settings.cache_clear()
        path = tmp_path / "bad.pem"
        if bad == "empty":
            path.write_text("not a certificate\n", encoding="ascii")
        self._start_with(monkeypatch, path)
        connector_test_run.check_started_certificates()

    def test_a_single_user_install_starts_with_a_file_it_cannot_read(self, monkeypatch, tmp_path):
        self._start_with(monkeypatch, tmp_path / "missing.pem")
        connector_test_run.check_started_certificates()

    @pytest.mark.asyncio
    async def test_a_shared_deployment_without_the_file_does_not_trust_it(self, personal_deployment, origin):
        port, _ca_file = origin
        with pytest.raises(ConnectorTestError, match="could not connect"):
            await self._send(port)

    @pytest.mark.asyncio
    async def test_a_single_user_install_keeps_the_built_in_authorities_alone(self, monkeypatch, origin):
        port, ca_file = origin
        self._start_with(monkeypatch, ca_file)

        assert connector_test_run._tls_verify() is True
        with pytest.raises(ConnectorTestError, match="could not connect"):
            await self._send(port)

    def test_the_file_is_the_one_the_server_started_with(self, monkeypatch, tmp_path, personal_deployment):
        block = "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----"
        started = tmp_path / "started.pem"
        started.write_text(f"# the operator's own\n{block}\n", encoding="ascii")
        self._start_with(monkeypatch, started)
        monkeypatch.setenv(connector_test_run.CA_FILE_ENV, str(tmp_path / "written-later.pem"))

        assert connector_test_run.started_certificates() == connector_test_run.StartedCertificates(str(started), block)

    @pytest.mark.asyncio
    async def test_a_file_overwritten_after_the_start_is_not_trusted(
        self, monkeypatch, tmp_path, personal_deployment, origin
    ):
        port, origin_ca = origin
        bundle = tmp_path / "bundle.pem"
        (tmp_path / "other").mkdir()
        _server, _client, other_ca = certificates(tmp_path / "other", self.HOST)
        bundle.write_bytes(other_ca.read_bytes())
        self._start_with(monkeypatch, bundle)

        bundle.write_bytes(origin_ca.read_bytes())

        with pytest.raises(ConnectorTestError, match="could not connect"):
            await self._send(port)

    @pytest.mark.asyncio
    async def test_a_file_removed_after_the_start_is_still_trusted(
        self, monkeypatch, tmp_path, personal_deployment, origin
    ):
        port, origin_ca = origin
        bundle = tmp_path / "bundle.pem"
        bundle.write_bytes(origin_ca.read_bytes())
        self._start_with(monkeypatch, bundle)

        bundle.unlink()

        status, _body, _over_cap, _content_type = await self._send(port)
        assert status == 200


class TestAWriteApprovalRuleHoldsATestStep:
    """A test shows no approval card, so on a shared deployment it never sends
    a request anton's own matcher would hold."""

    DATA_URL = "https://api.example.com/integration/V1/query"
    TOKEN_URL = "https://auth.example.com/oauth2/token"

    @staticmethod
    def _held(rule: str, method: str, url: str) -> bool:
        [parsed] = parse_http_write_rules(rule)
        return http_write_rule_matches(parsed, method=method, url=url)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rule", [
        f"POST {DATA_URL}",
        "POST https://api.example.com/integration/*/query",
        "POST https://api.example.com/**",
        "POST https://api.example.com:443/integration/V1/query",
        "* https://api.example.com/**",
        "POST HTTPS://API.EXAMPLE.COM/INTEGRATION/**",
    ], ids=["exact", "star", "double star", "explicit port", "any method", "other case"])
    async def test_a_held_data_step_is_refused_before_anything_is_sent(
        self, monkeypatch, personal_deployment, rule,
    ):
        """Each rule is one anton's own matcher holds for some spelling of this URL."""
        spellings = [self.DATA_URL, self.DATA_URL.replace(".com/", ".com:443/")]
        assert any(self._held(rule, "POST", spelling) for spelling in spellings)
        hold(monkeypatch, rule)
        api = await refused("data step sends a request that needs an approval", api=Api())
        assert api.requests == []

    @pytest.mark.asyncio
    async def test_a_rule_with_no_path_holds_a_data_step_with_no_path(self, monkeypatch, personal_deployment):
        rule = "POST https://api.example.com"
        assert self._held(rule, "POST", "https://api.example.com") is True
        assert self._held(rule, "POST", self.DATA_URL) is False
        hold(monkeypatch, rule)
        api = await refused("data step sends a request that needs an approval", with_url("https://api.example.com"))
        assert api.requests == []
        outcome, _api = await run()
        assert outcome.preview is not None

    @pytest.mark.asyncio
    async def test_the_trailing_dot_and_spelling_anton_does_not_match_are_still_held(
        self, monkeypatch, personal_deployment,
    ):
        rule = f"POST {self.DATA_URL}"
        spelled = "https://API.example.com./integration/V1/query"
        assert self._held(rule, "POST", spelled) is False
        hold(monkeypatch, rule)
        api = await refused("data step sends a request that needs an approval", with_url(spelled))
        assert api.requests == []

    @pytest.mark.asyncio
    async def test_a_rule_naming_the_other_port_holds_nothing_on_this_one(self, monkeypatch, personal_deployment):
        rule = "POST https://api.example.com:8443/**"
        assert self._held(rule, "POST", self.DATA_URL) is False
        hold(monkeypatch, rule)
        outcome, api = await run()
        assert outcome.preview is not None and len(api.requests) == 2

    @pytest.mark.asyncio
    async def test_a_held_token_step_refuses_with_no_request_sent(self, monkeypatch, personal_deployment):
        hold(monkeypatch, f"POST {self.TOKEN_URL}")
        api = await refused("token step sends a request that needs an approval")
        assert api.requests == []

    @pytest.mark.asyncio
    async def test_a_held_data_step_refuses_before_the_token_request_is_sent(self, monkeypatch, personal_deployment):
        hold(monkeypatch, f"POST {self.DATA_URL}")
        api = await refused("data step sends a request that needs an approval")
        assert api.requests == []

    @pytest.mark.asyncio
    async def test_the_refusal_says_it_cannot_be_connected_here_and_shows_no_url(self, monkeypatch, personal_deployment):
        hold(monkeypatch, f"POST {self.DATA_URL}")
        with pytest.raises(ConnectorTestError) as exc:
            await run()
        assert "cannot ask for one" in exc.value.reason and "cannot be connected here" in exc.value.reason
        assert "example.com" not in exc.value.reason

    @pytest.mark.asyncio
    async def test_a_data_url_made_held_by_the_issued_token_is_refused_before_its_request(
        self, monkeypatch, personal_deployment,
    ):
        hold(monkeypatch, f"POST {self.DATA_URL}/{ISSUED}")
        api = await refused(
            "data step sends a request that needs an approval",
            with_url(f"{self.DATA_URL}/{{{{token}}}}"),
        )
        assert [r.url.path for r in api.requests] == ["/oauth2/token"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rule", [
        "POST https://api.example.com/v1/orders/**", "POST https://api.example.com/v1/orders",
    ], ids=["glob", "exact path"])
    @pytest.mark.parametrize("path", [
        "/v1/orders", "/v1/orders/", "/v1/or%64ers", "/v1/or%64ers/", "/v1/%6Frders", "/v1/or%64ers%2f",
        "/v1/x/%2e%2e/orders", "/v1/%2Forders", "/v1//orders", "//v1/orders", "/v1/./orders", "/v1/a/../orders",
        "/v1/orders//", "/v1\\orders", "/v1/orders%2F",
    ])
    async def test_a_held_path_is_refused_however_it_is_spelled(self, monkeypatch, personal_deployment, rule, path):
        hold(monkeypatch, rule)
        api = await refused("data step", with_url(f"https://api.example.com{path}"))
        assert api.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rule", [
        "POST https://xn--bcher-kva.example/**", "POST https://xn--bcher-kva.example/v1/orders",
        "POST https://b\u00fccher.example/**",
    ], ids=["ascii glob", "ascii exact", "unicode glob"])
    @pytest.mark.parametrize("host", ["xn--bcher-kva.example", "b\u00fccher.example"], ids=["ascii url", "unicode url"])
    async def test_a_held_host_with_a_non_ascii_name_is_refused_in_either_spelling(
        self, monkeypatch, personal_deployment, rule, host,
    ):
        """A rule names the host in ASCII or in Unicode, and so may the form."""
        hold(monkeypatch, rule)
        table = {**PUBLIC, "xn--bcher-kva.example": "93.184.216.21"}
        api = await refused("needs an approval", with_url(f"https://{host}/v1/orders"), table=table)
        assert api.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rule_host", [
        "api.b\u00fccher.example", "api.xn--bcher-kva.example", "API.B\u00dcCHER.example.", "*.b\u00fccher.example",
        "*.xn--bcher-kva.example", "api.b*cher.example", "api.b\u00fc*.example", "api.xn--b*.example",
        "**.b\u00fccher.example", "api.bu\u0308cher.example", "api\u3002b\u00fccher.example", "u:p@api.b\u00fccher.example",
        "api.b\u00fccher.example:443",
    ])
    @pytest.mark.parametrize("host", ["api.b\u00fccher.example", "api.xn--bcher-kva.example", "API.B\u00dcCHER.EXAMPLE."])
    async def test_a_held_host_is_refused_whichever_label_is_not_ascii(
        self, monkeypatch, personal_deployment, rule_host, host,
    ):
        """Its path too: an odd spelling on such a host is refused, not passed."""
        hold(monkeypatch, f"POST https://{rule_host}/v1/orders")
        table = {**PUBLIC, "api.xn--bcher-kva.example": "93.184.216.21"}
        api = await refused("needs an approval", with_url(f"https://{host}/v1/orders"), table=table)
        assert api.requests == []
        api = await refused("written in a way", with_url(f"https://{host}/v1/or%64ers"), table=table)
        assert api.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rule_host", ["api.b\u00fccher.example", "api.xn--bcher-kva.example", "*.b\u00fccher.example"])
    async def test_a_rule_on_another_non_ascii_host_holds_nothing_here(self, monkeypatch, personal_deployment, rule_host):
        hold(monkeypatch, f"POST https://{rule_host}/**")
        table = {**PUBLIC, "api.xn--bcher-1ua.example": "93.184.216.21"}
        outcome, _api = await run(with_url("https://api.b\u00f9cher.example/v1/group%2Fproject"), table=table)
        assert outcome.preview is not None

    @pytest.mark.asyncio
    async def test_a_rule_host_that_cannot_be_converted_holds_every_host_in_its_place(self, monkeypatch, personal_deployment):
        hold(monkeypatch, "POST https://api.b\u00fc\u2665%.com/integration/**")
        api = await refused("needs an approval")
        assert api.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rule_host", ["2606:4700::1111", "2606:4700:0:0:0:0:0:1111", "2606:4700::*"])
    @pytest.mark.parametrize("host", ["2606:4700::1111", "2606:4700:0:0:0:0:0:1111", "2606:4700::0:1111"])
    async def test_a_rule_on_an_ipv6_host_holds_every_spelling_of_it(
        self, monkeypatch, personal_deployment, rule_host, host,
    ):
        hold(monkeypatch, f"POST https://[{rule_host}]/v1/orders")
        api = await refused("needs an approval", with_url(f"https://[{host}]/v1/orders"))
        assert api.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("rule", "url"), [
        ("https://api.example.com**@me/orders", "https://api.example.com/users/@me/orders"),
        ("https://api.example.com**@me", "https://api.example.com/users/@me"),
        ("https://**@me/orders", "https://api.example.com/users/@me/orders"),
        ("https://api.example.com**v1.", "https://api.example.com/x/v1."),
        ("https://api.example.com/my%20caf\u00e9/orders", "https://api.example.com/my%20caf\u00e9/orders"),
        ("https://api.example.com/v1/caf%C3%A9/na\u00efve", "https://api.example.com/v1/caf%C3%A9/na\u00efve"),
        ("https://api.example.com:0443/**", "https://api.example.com:0443/v1/orders"),
        ("https://api.example.com:/**", "https://api.example.com:/v1/orders"),
        ("https://api.example.com/cafe\u0301", "https://api.example.com/cafe\u0301"),
        ("https://api.example.com/e\u0301?", "https://api.example.com/e\u0301\u0323"),
        ("https://[2606:4700:0:0:0:0:0:*]/**", "https://[2606:4700:0:0:0:0:0:1111]/v1/orders"),
    ])
    async def test_what_anton_holds_as_written_is_refused(self, monkeypatch, personal_deployment, rule, url):
        assert self._held(f"POST {rule}", "POST", url) is True
        hold(monkeypatch, f"POST {rule}")
        api = await refused("needs an approval", with_url(url))
        assert api.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("rule", "url"), [
        ("https://api.example.com/v1/%40me", "https://api.example.com/v1/@me"),
        ("https://api.example.com/v1/x%3Aappend", "https://api.example.com/v1/x:append"),
        ("https://api.example.com/my%20caf\u00e9", "https://api.example.com/my%20caf%C3%A9"),
        ("https://api.example.com:0443/v1/orders", "https://api.example.com/v1/orders"),
        ("https://api.example.com/v1/orders", "https://api.example.com:0443/v1/orders"),
        ("https://\uff41\uff50\uff49.example.com/**", "https://api.example.com/v1/orders"),
        ("**example.com./v1/orders", "https://api.example.com/v1/orders"),
        ("https://api.example.com/cafe\u0301", "https://api.example.com/caf\u00e9"),
        ("https://api.example.com/caf\u00e9", "https://api.example.com/cafe\u0301"),
        ("https://api.example.com/caf\u00e9", "https://api.example.com/cafe%CC%81"),
        ("https://api.example.com/v1/values/*:append", "https://api.example.com/v1/values/Sheet1%23x%3Aappend"),
        ("https://api.example.com/v1/@me/*/send", "https://api.example.com/v1/%40me/a%3Fb/send"),
        ("https://api.example.com/v1/cafe?", "https://api.example.com/v1/cafe%CC%81"),
        ("https://api.example.com/v1/orders", "https://api.example.com/v1/orders%3Fx"),
        ("https://api.example.com/v1/orders", "https://api.example.com/v1/orders%23"),
        ("https://xn--b*.m?nchen.example/v1/orders", "https://b\u00fccher.m\u00fcnchen.example/v1/orders"),
        ("https://api.example.com/v1/%40me/a%3fb", "https://api.example.com/v1/@me/a%3Fb"),
        ("https://api.example.com/files/%2A", "https://api.example.com./files/*"),
        ("https://\uff41\uff50\uff49.example.com**orders", "https://api.example.com/v1/orders"),
        ("https://b\u00fccher.xn--mnchen-3ya.example**orders", "https://b\u00fccher.m\u00fcnchen.example/v1/orders"),
        ("https://api.BU\u0308cher.example**orders", "https://api.b\u00fccher.example/v1/orders"),
        ("https://api.example.com:0443**orders", "https://api.example.com/v1/orders"),
        ("https://[2606:4700:0:0:0:0:0:1111]**orders", "https://[2606:4700::1111]/v1/orders"),
        ("https://api.example.com/my???orders", "https://api.example.com./my%20orders"),
    ])
    async def test_a_held_url_written_another_way_is_refused(self, monkeypatch, personal_deployment, rule, url):
        assert self._held(f"POST {rule}", "POST", url) is False
        hold(monkeypatch, f"POST {rule}")
        api = await refused("needs an approval", with_url(url))
        assert api.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rule", ["https://api.example.com**v1/orders", "https*api.example.com/v1/orders"])
    async def test_a_rule_with_no_readable_host_makes_the_spelling_matter(self, monkeypatch, personal_deployment, rule):
        hold(monkeypatch, f"POST {rule}")
        api = await refused("written in a way", with_url("https://api.example.com/v1/x/%2e%2e/orders"))
        assert api.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rule", [
        "https://other.example.com**@api.example.com/v1/orders", "https://api.exam.**/v1/orders",
        "https://api.example.com/v1/%2A", "https://api.example.com/v1/%2a", "https://xn--ab-1ca.example/**",
        "https://api.example.co:**", "https://b\u00fc*/orders", "https://api.exa\u0308mple.com/v1/orders",
    ], ids=[
        "at sign after a double star", "dot before a double star", "escaped star", "lower-case escaped star",
        "label with a space", "colon before a double star", "one label with a star", "decomposed host",
    ])
    async def test_a_rule_for_another_address_holds_nothing_here(self, monkeypatch, personal_deployment, rule):
        """Another spelling of a rule must not reach what its writer never named."""
        hold(monkeypatch, f"POST {rule}")
        outcome, _api = await run(with_url("https://api.example.com/v1/orders"))
        assert outcome.preview is not None

    @staticmethod
    def _refused(rule: str, path: str) -> bool:
        """Whether ``rule``'s path refuses a POST to ``path`` on the same host."""
        [parsed] = parse_http_write_rules(f"POST https://api.example.com{rule}")
        step = connector_test_run._build_step("data", {"method": "POST", "url": f"https://api.example.com{path}"}, {})
        try:
            connector_test_run.refuse_held_step(step, (parsed,))
        except ConnectorTestError:
            return True
        return False

    @pytest.mark.parametrize("escaped", ["%2A", "%2a", "%3F", "%23", "%20", "%09", "%0A", "%C2%A0", "%E3%80%80"])
    def test_an_escaped_character_in_a_rule_holds_only_itself(self, escaped):
        """An escaped wildcard or space is one exact character, so the address one character away stays free."""
        assert self._refused(f"/v1/{escaped}", f"/v1/{escaped}")
        assert self._refused(f"/v1/a{escaped}b", f"/v1/a{escaped}b")
        for other in ("x", "-", "%40", "%21"):
            assert not self._refused(f"/v1/{escaped}", f"/v1/{other}"), other
            assert not self._refused(f"/v1/a{escaped}b", f"/v1/a{other}b"), other

    def test_an_escaped_star_holds_a_star_written_either_way(self):
        assert self._refused("/v1/%2A", "/v1/*") and self._refused("/v1/a%2Ab", "/v1/a*b")

    @pytest.mark.parametrize("escaped", ["%2A", "%3F", "%23", "%20", "%C2%A0"])
    @pytest.mark.parametrize("rule", ["/v1/a?b", "/v1/a*b", "/v1/**", "/%76%31/a?b"])
    def test_a_rules_own_wildcard_holds_an_escaped_character(self, rule, escaped):
        assert self._refused(rule, f"/v1/a{escaped}b")

    def test_a_plain_address_is_refused_only_when_anton_holds_it(self):
        """Rules and addresses in plain characters have one spelling, so beyond
        a trailing slash nothing but anton's own answer may refuse one."""
        pick = random.Random(4545).choice
        parts, globs = ["v1", "v2", "orders", "order", "7", "my-list", "a~b"], ["*", "**", "?rders", "v?", "order*", "*s"]
        seen = {True: 0, False: 0}
        for _ in range(3000):
            path = [pick(parts) for _ in range(pick([1, 2, 3]))]
            rule = "/" + "/".join(pick([part, part, pick(parts), pick(globs)]) for part in path)
            url = "https://api.example.com/" + "/".join(path)
            [parsed] = parse_http_write_rules(f"POST https://api.example.com{rule}")
            held = any(http_write_rule_matches(parsed, method="POST", url=u) for u in (url, url + "/"))
            assert self._refused(rule, url.removeprefix("https://api.example.com")) is held, (rule, url)
            seen[held] += 1
        assert min(seen.values()) > 500

    def test_no_combination_anton_holds_is_ever_let_through(self):
        """Rules and URLs are put together from the same pieces, so many match.
        anton's own matcher says which, on the text as written."""
        pick = random.Random(4545).choice
        hosts = ["api.example.com", "API.example.com.", "api.b\u00fccher.example", "api.xn--bcher-kva.example",
                 "u:p@api.example.com", "[2606:4700::1111]", "[2606:4700:0:0:0:0:0:1111]"]
        ports = ["", "", ":443", ":0443", ":", ":8443"]
        parts = ["v1", "orders", "@me", "v1.", "caf\u00e9", "caf%C3%A9", "my%20caf\u00e9", "x:append", "%40me", "or%64ers", "a;b", ""]
        globs = ["*", "**", "?rders", "**me", "v*", "*.example.com", "api.**", "**.example"]
        held = 0
        for _ in range(6000):
            host, port, path = pick(hosts), pick(ports), [pick(parts) for _ in range(pick([0, 1, 2, 3]))]
            url = "https://" + "/".join([host + port, *path])
            rule_host = pick([host, host, host, pick(globs)])
            rule_path = [pick([part, part, pick(globs)]) for part in path]
            joined = pick(["/", "/", "/", "**"]).join([rule_host + pick([port, port, pick(ports)]), "/".join(rule_path)])
            [rule] = parse_http_write_rules(f"POST https://{joined if path else rule_host + port}")
            if not http_write_rule_matches(rule, method="POST", url=url):
                continue
            held += 1
            step = connector_test_run._build_step("data", {"method": "POST", "url": url}, {})
            with pytest.raises(ConnectorTestError):
                connector_test_run.refuse_held_step(step, (rule,))
                pytest.fail(f"let through: {rule.url_glob} {url}")
        assert held > 1000

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rule", [
        "POST https://other.example.com/**", "GET https://api.example.com/**", "POST http://api.example.com/**",
        "POST https://api.example.com:8443/**",
    ], ids=["another host", "another method", "another scheme", "another port"])
    async def test_a_rule_that_cannot_hold_this_step_does_not_judge_how_its_path_is_written(
        self, monkeypatch, personal_deployment, rule,
    ):
        """An API may want an escaped slash in its path; only a rule that could
        hold a request to this host makes the spelling matter."""
        hold(monkeypatch, rule)
        outcome, api = await run(with_url("https://api.example.com/v1/projects/group%2Fproject/items"))
        assert outcome.preview is not None and api.requests[-1].url.raw_path.endswith(b"group%2Fproject/items")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rule", ["POST https://api.example.com/v2/**", "POST https://*.example.com/v2/**", "POST **orders**"])
    async def test_a_rule_that_could_hold_this_host_makes_the_spelling_matter(self, monkeypatch, personal_deployment, rule):
        hold(monkeypatch, rule)
        api = await refused(
            "written in a way a connection test does not accept",
            with_url("https://api.example.com/v1/projects/group%2Fproject/items"),
        )
        assert api.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("rule", "url"), [
        ("POST https://api.example.com", "https://api.example.com/"),
        ("POST https://api.example.com/", "https://api.example.com"),
    ])
    async def test_a_rule_on_the_root_holds_it_with_and_without_its_slash(self, monkeypatch, personal_deployment, rule, url):
        hold(monkeypatch, rule)
        api = await refused("needs an approval", with_url(url))
        assert api.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("path", [
        "/v1/or%64ers", "/v1/%2Forders", "/v1//orders", "/v1/orders//", "/v1/x/%2e%2e/orders", "/v1/or%zzders",
        "/v1/orders;x=1/7", "/v1/orders%3Bx/7", "/v1/or%2564ers", "/v1/orders%00/7", "/v1/orders%0a/7",
        "/v1/orders%7f/7", "/v1/orders%ff/7", "/v1/orders%c3/7",
    ])
    async def test_a_path_not_written_plainly_is_refused_as_such_when_a_rule_exists(
        self, monkeypatch, personal_deployment, path,
    ):
        hold(monkeypatch, "POST https://api.example.com/v1/orders/**")
        api = await refused("written in a way a connection test does not accept", with_url(f"https://api.example.com{path}"))
        assert api.requests == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("url", [
        "https://user:pw@api.example.com/v1/orders/7", "https://api.example.com:443/v1/orders/7",
        "https://API.EXAMPLE.COM./V1/ORDERS/7?x=1#f", "https://api.example.com/v1/orders/",
    ])
    async def test_a_plain_held_url_is_refused_as_held(self, monkeypatch, personal_deployment, url):
        hold(monkeypatch, "POST https://api.example.com/v1/orders/**\nPOST https://api.example.com/v1/orders")
        api = await refused("needs an approval", with_url(url))
        assert api.requests == []

    @pytest.mark.asyncio
    async def test_an_unheld_plain_url_on_the_same_host_runs(self, monkeypatch, personal_deployment):
        hold(monkeypatch, "POST https://api.example.com/v1/orders/**")
        outcome, api = await run(request=with_url("https://api.example.com/v1/query"))
        assert outcome.preview is not None and len(api.requests) == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("value", "glob"), [("a b", "a?b"), ("caf\u00e9", "caf?")], ids=["space", "non-ascii"])
    async def test_an_encoded_value_in_the_path_is_accepted_and_judged_decoded(
        self, monkeypatch, personal_deployment, value, glob,
    ):
        request = with_url("https://api.example.com/v1/{{client_id}}/query")
        values = {**VALUES, "client_id": value}
        hold(monkeypatch, "POST https://api.example.com/v1/orders/**")
        outcome, _api = await run(request, values)
        assert outcome.preview is not None

        hold(monkeypatch, f"POST https://api.example.com/v1/{glob}/query")
        api = await refused("needs an approval", request, values)
        assert api.requests == []

    @pytest.mark.asyncio
    async def test_a_single_user_install_does_not_judge_the_spelling(self, monkeypatch):
        hold(monkeypatch, "POST https://api.example.com/v1/orders/**")
        outcome, _api = await run(request=with_url("https://api.example.com/v1/or%64ers"))
        assert outcome.preview is not None

    @pytest.mark.asyncio
    async def test_an_unheld_post_query_on_the_same_host_still_runs(self, monkeypatch, personal_deployment):
        hold(monkeypatch, "POST https://api.example.com/integration/V1/orders/*\nPUT https://api.example.com/**")
        outcome, api = await run()
        assert outcome.preview is not None and outcome.preview.item_count == 2
        assert len(api.requests) == 2

    @pytest.mark.asyncio
    async def test_a_rule_set_after_the_app_started_applies_at_the_next_test(self, monkeypatch, personal_deployment):
        outcome, _api = await run()
        assert outcome.preview is not None
        hold(monkeypatch, f"POST {self.DATA_URL}")
        api = await refused("data step sends a request that needs an approval")
        assert api.requests == []

    @pytest.mark.asyncio
    async def test_rules_do_nothing_while_write_approval_is_off(self, monkeypatch, personal_deployment):
        hold(monkeypatch, f"POST {self.DATA_URL}", approval="false")
        outcome, _api = await run()
        assert outcome.preview is not None

    @pytest.mark.asyncio
    async def test_a_single_user_install_with_the_same_rule_still_runs_the_test(self, monkeypatch):
        hold(monkeypatch, f"POST {self.DATA_URL}")
        outcome, api = await run()
        assert outcome.preview is not None and len(api.requests) == 2


class TestFillingIn:
    @pytest.mark.asyncio
    async def test_an_empty_field_stops_the_test_before_any_request(self):
        api = await refused("needs client_secret", values={"client_id": CLIENT_ID, "client_secret": ""})
        assert api.requests == []

    @pytest.mark.asyncio
    async def test_a_value_cannot_add_a_header_line(self):
        request = copy.deepcopy(CLIENT_REQUEST)
        request["data"]["headers"]["X-Account"] = "{{client_id}}"
        api = await refused("line break", request, values={**VALUES, "client_id": "a\r\nHost: evil"})
        assert api.requests == []

    @pytest.mark.asyncio
    async def test_a_value_is_percent_encoded_in_the_path(self):
        request = with_url("https://api.example.com/v1/{{client_id}}?c={{client_id}}")
        _, api = await run(request, values={**VALUES, "client_id": "../a b/?#"})
        assert api.requests[-1].url.raw_path == b"/v1/..%2Fa%20b%2F%3F%23?c=..%2Fa%20b%2F%3F%23"

    @pytest.mark.asyncio
    async def test_a_token_answer_without_the_named_field_fails(self):
        request = copy.deepcopy(CLIENT_REQUEST)
        request["token"]["token_field"] = "id"
        await refused("has no id", request)


class TestTheAnswerMustLookLikeData:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("body", [
        None, "", [], {}, [{}],
        {"error": "invalid_grant"},
        {"data": None, "errors": [{"message": "unauthorized"}]},
    ], ids=["null", "empty string", "empty list", "empty object", "list of empty", "error", "graphql errors"])
    async def test_an_answer_with_no_data_is_refused(self, body):
        words = "is an error" if isinstance(body, dict) and ("error" in body or "errors" in body) else "holds no data"
        await refused(words, api=Api(raw=json.dumps(body).encode()))

    @pytest.mark.asyncio
    async def test_whitespace_is_refused(self):
        await refused("empty answer", api=Api(raw=b"  \n"))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("body", [
        {"access_token": "x", "expires_in": 300, "refresh_expires_in": 1800, "not-before-policy": 0},
        {"token_type": "Bearer", "expires_in": 3599, "ext_expires_in": 3599, "expires_on": "1", "resource": "r"},
        {"access_token": "x", "instance_url": "https://acme.my.salesforce.com", "signature": "s"},
        {"data": {"access_token": "x", "token_type": "bearer"}},
    ], ids=["keycloak", "azure v1", "salesforce", "nested"])
    async def test_a_token_is_not_data(self, body):
        await refused("a token, not data", api=Api(data=body))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("body", [
        {"refresh_token": FRESH}, {"refreshToken": FRESH, "expires_in": 3600}, {"rows": ROWS, "refresh-token": FRESH},
        {"rows": ROWS, "token": {"refresh_token": FRESH}},
    ], ids=["alone", "camel case with its expiry", "beside rows", "inside a token beside rows"])
    async def test_a_fresh_refresh_token_is_not_data(self, body):
        await refused("a token, not data", api=Api(data=body))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("body", [
        {"token": FRESH, "expires_in": 3600, "scope": "read"}, {"status": "ok", "token": FRESH},
        {"success": True, "data": {"token": FRESH}}, {"apiKey": FRESH}, [{"jwt": FRESH}],
        {"token": {"value": FRESH, "id": 7}}, {"session_token": FRESH, "message": "signed in"},
        {"token": FRESH, "scopes": ["read", "write"]}, {"token": FRESH, "created_at": "2027-01-01T00:00:00Z"},
        {"type": "bearer", "token": FRESH}, {"privateKey": FRESH}, FRESH, BASE64,
    ], ids=["token with its details", "beside a status", "nested", "api key", "in a list", "parts of a token",
            "beside a message", "beside a list of scopes", "beside its date", "beside its type", "camel case",
            "bare json string", "bare base64"])
    async def test_an_answer_of_credentials_alone_is_not_data(self, body):
        await refused("no data besides credentials", api=Api(raw=json.dumps(body).encode()))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("name", [
        "token", "api_key", "api_token", "auth_token", "session_token", "bearer_token", "jwt", "client_secret", "secret",
        "password", "secret_key", "private_key", "access_key",
    ])
    async def test_each_credential_name_alone_is_not_data(self, name):
        await refused("no data besides credentials", api=Api(data={name: FRESH}))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("name", [
        "expires_in", "expires_at", "expires", "issued_at", "created_at", "updated_at", "scope", "scopes",
        "type", "status", "success", "ok", "message", "code",
    ])
    async def test_each_detail_beside_a_credential_is_not_data(self, name):
        await refused("no data besides credentials", api=Api(data={"token": FRESH, name: "x"}))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("body", [
        {"access_token": None}, {"success": False, "access_token": None, "message": "invalid credentials"},
        {"refresh_token": "", "expires_in": 0}, {"data": [{"token": None, "status": "denied"}]}, {"id_token": {}, "code": 7},
    ], ids=["alone", "failed sign-in", "empty string", "nested", "empty object"])
    async def test_an_empty_credential_without_data_is_refused(self, body):
        with pytest.raises(ConnectorTestError, match="holds no data"):
            await run(api=Api(data=body))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("raw", ["access_token=&status=failed", "token=&message=denied", "access_token=&token_type="])
    async def test_an_empty_credential_in_form_fields_is_refused(self, raw):
        await refused("no data besides credentials", api=Api(raw=raw.encode()))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("body", [
        FRESH, BASE64, BASE64.replace("A==", "Hh="), f"Bearer {FRESH}", f"1|{FRESH}", f"sk:{FRESH}",
        f"bearer {FRESH}", "a" * 20, f"token={FRESH}", f"token={FRESH}&expires_in=3600\n",
    ], ids=["bare token", "base64 with two signs", "base64 with one sign", "bearer token", "numbered token",
            "prefixed token", "lower case bearer", "shortest token", "form-encoded token", "form-encoded token with its expiry"])
    async def test_credentials_in_plain_text_are_not_data(self, body):
        await refused("no data besides credentials", api=Api(raw=body.encode()))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("body", [
        {"items": ROWS, "next_page_token": FRESH}, {"rows": ROWS, "nextToken": FRESH}, {"rows": ROWS, "token": FRESH},
        [{"key": "PROJ-1"}], {"status": "ok"}, {"scope": "read", "expires_in": 3600}, {"status": {"id": 7}, "token": FRESH},
        "3 orders waiting to be shipped",
        [{"session_id": "s-1", "message": "Where is my order?", "created_at": "2027-01-01"}],
        [{"type": "order", "status": "open"}],
    ], ids=["page token", "camel page token", "token beside rows", "issue key", "status alone", "details without a token",
            "record named status", "sentence", "chat rows", "rows of details"])
    async def test_data_beside_a_token_still_passes(self, body):
        outcome, _ = await run(api=Api(raw=json.dumps(body).encode()))
        assert outcome.preview is not None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("raw", [
        "\ufeff" + json.dumps({"access_token": FRESH}), f"access_token={FRESH}&token_type=bearer",
        json.dumps({"access_token": FRESH}) + "\n" + json.dumps({"expires_in": 3600}) + "\n",
        json.dumps([{"access_token": FRESH}]) + "\n" + json.dumps([{"access_token": FRESH}]),
        json.dumps({"access_token": FRESH, "note": "a\u2028b"}, ensure_ascii=False) + "\n" + json.dumps({"expires_in": 3600}),
    ], ids=["after a byte-order mark", "form-encoded", "one object per line", "one list per line", "a line separator inside a value"])
    async def test_a_token_is_found_however_the_answer_is_written(self, raw):
        await refused("a token, not data", api=Api(raw=raw.encode()))

    @pytest.mark.asyncio
    async def test_an_empty_answer_after_a_byte_order_mark_is_refused(self):
        await refused("empty answer", api=Api(raw="\ufeff \n".encode()))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", [None, "", False, {}, []])
    async def test_rows_with_an_empty_token_column_still_pass(self, value):
        outcome, _ = await run(api=Api(data=[{"user": "ada", "refresh_token": value}]))
        assert outcome.preview is not None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("raw", [
        "sku,qty\nA-1,2\nA-2,5\n", "id,name,created_at_timestamp", "https://example.com/files/report-2027-01.csv",
        "status=ok&count=12&region=eu-west", "report=orders-of-january", "access_token=&count=3", "abcdefghi:" + "a" * 20, "a" * 19, "2027-01-01T00:00:00.000+00:00",
        "someone.with.a.long.name@example.com", "sku|qty|price|colour|stock", "arn:aws:s3:::example-bucket/reports/january",
        "\u672c\u65e5\u306e\u6ce8\u6587\u306f\u4e09\u4ef6\u3042\u308a\u307e\u3059" * 2, '{"a": 1}\n{"a":' + "[" * 200_000,
    ], ids=["csv", "csv header", "web address", "form fields", "one form field", "empty token beside a field", "long prefix", "short word", "time", "e-mail address",
            "piped names", "resource name", "japanese", "line nested too deep"])
    async def test_data_in_plain_text_still_passes(self, raw):
        outcome, _ = await run(api=Api(raw=raw.encode()))
        assert outcome.preview is not None

    @pytest.mark.asyncio
    async def test_one_object_per_line_is_previewed_as_rows(self):
        outcome, _ = await run(api=Api(raw="\n".join(json.dumps(row) for row in ROWS).encode()))
        assert outcome.preview.item_count == 2 and json.loads(outcome.preview.first_item) == ROWS[0]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("raw", [
        json.dumps({"result": FRESH}), json.dumps([FRESH]), f"<t><access_token>{FRESH}</access_token></t>",
        json.dumps({"token": FRESH, "token_id": 7}), f"name,token\nada,{FRESH}",
    ], ids=["unknown name", "list of strings", "xml", "beside another field", "csv"])
    async def test_a_credential_that_looks_like_data_is_left_to_the_person(self, raw):
        """Known limits: an id or a name can look the same, so the preview shows it."""
        outcome, _ = await run(api=Api(raw=raw.encode()))
        assert outcome.preview is not None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("status", [401, 403, 404, 500])
    async def test_a_failing_status_is_refused(self, status):
        await refused(f"HTTP {status}", api=Api(data_status=status))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("error", [None, False, "", 0])
    async def test_a_falsy_error_beside_data_passes(self, error):
        outcome, _ = await run(api=Api(data={"error": error, "rows": ROWS}))
        assert outcome.preview.item_count == 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize("url", [
        "https://auth.example.com/oauth2/token",
        "https://auth.example.com/oauth2/token/",
        "https://auth.example.com//oauth2/token",
        "https://auth.example.com/oauth2/./token",
        "https://auth.example.com/x/../oauth2/token",
        "https://auth.example.com:443/oauth2/token",
        "https://AUTH.example.com./OAUTH2/TOKEN",
        "https://auth.example.com/oauth2/%74oken",
    ])
    async def test_asking_the_token_url_again_is_not_data(self, url):
        await refused("token URL again", with_url(url))


class TestCredentialsNeverComeBack:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("echo", [
        SECRET,
        json.dumps(SECRET)[1:-1],
        SECRET.replace("/", "\\/").replace("@", "\\u0040"),
        quote(SECRET), quote(SECRET, safe=""), quote_plus(SECRET), re.sub(r"%[0-9A-F]{2}", lambda m: m.group().lower(), quote(SECRET, safe="")),
        SECRET.encode().hex(),
        base64.b64encode(SECRET.encode()).decode(),
        base64.b64encode(b"x" + SECRET.encode()).decode(),
        base64.b64encode(b"xy" + SECRET.encode()).decode(),
        base64.b64encode(f"{CLIENT_ID}:{SECRET}".encode()).decode(),
        ISSUED,
    ], ids=["raw", "json", "escaped", "quote", "quote all", "quote plus", "lower hex", "hex", "b64", "b64+1", "b64+2",
            "basic", "issued token"])
    async def test_an_echoed_secret_refuses_the_answer(self, echo):
        raw = ('{"rows": [{"sku": "A-1", "note": "' + echo + '"}]}').encode()
        await refused("repeats a credential", api=Api(raw=raw))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("raw", ["123456.50\n7", '{"balance": 123456.50}'], ids=["one value per line", "one object"])
    async def test_a_secret_written_as_a_number_refuses_the_answer(self, raw):
        with pytest.raises(ConnectorTestError, match="repeats a credential"):
            await run(values={**VALUES, "client_secret": "123456.50"}, api=Api(raw=raw.encode()))

    @pytest.mark.asyncio
    async def test_a_secret_used_as_a_key_refuses_the_answer(self):
        await refused("repeats a credential", api=Api(data={"rows": [{SECRET: 1}]}))

    @pytest.mark.asyncio
    async def test_a_secret_field_is_guarded_whatever_the_form_calls_it(self):
        request = copy.deepcopy(CLIENT_REQUEST)
        request["data"]["headers"] = {"Authorization": "Bearer {{api_key}}"}
        del request["token"]
        api = Api(data={"rows": [{"api_key": "sk_live_0123456789abcdef", "account": "acme"}]})
        with pytest.raises(ConnectorTestError, match="repeats a credential"):
            await run_test_request(
                request, {"api_key": "sk_live_0123456789abcdef"}, secret_names=[],
                resolver=resolver(PUBLIC), transport=api.transport,
            )

    @pytest.mark.asyncio
    async def test_a_non_secret_value_echoed_in_real_data_is_masked_not_refused(self):
        request = copy.deepcopy(CLIENT_REQUEST)
        request["data"]["headers"]["X-Tenant"] = "{{client_id}}"
        outcome, _ = await run(request, api=Api(data={"rows": [{"tenant": CLIENT_ID, "sku": "A-1"}]}))
        assert json.loads(outcome.preview.first_item) == {"tenant": "***", "sku": "A-1"}
        assert outcome.preview.masked_count == 1

    @pytest.mark.asyncio
    async def test_a_short_value_masks_nothing(self):
        outcome, _ = await run(values={**VALUES, "client_id": "us"}, api=Api(data={"rows": [{"status": "paid", "cur": "usd"}]}))
        assert json.loads(outcome.preview.first_item) == {"status": "paid", "cur": "usd"}

    @pytest.mark.asyncio
    async def test_masking_runs_before_the_cut_and_keeps_keys_distinct(self):
        row = {"pad": "x" * 600, "who": f"by {CLIENT_ID}", f"{CLIENT_ID}-a": 1, f"{CLIENT_ID}-b": 2}
        outcome, _ = await run(api=Api(data=[row]))
        shown = outcome.preview.first_item
        assert CLIENT_ID not in shown and len(shown) == 500
        assert outcome.preview.masked_count == 3

    @pytest.mark.asyncio
    async def test_masked_top_level_keys_stay_distinct(self):
        outcome, _ = await run(api=Api(data={f"{CLIENT_ID}-a": [1], f"{CLIENT_ID}-b": [2], "rows": ROWS}))
        assert outcome.preview.keys == ["***1", "***2", "rows"]


class TestLargeAnswers:
    @pytest.mark.asyncio
    async def test_a_compressed_answer_is_refused_unread(self):
        class Gzip(Api):
            def __call__(self, request):
                self.requests.append(request)
                if request.url.path.endswith("/token"):
                    return super().__call__(request)
                async def body():
                    yield b"\x1f\x8b..."

                return httpx.Response(200, content=body(), headers={"content-encoding": "gzip"})

        api = await refused("came back compressed", api=Gzip())
        assert all(r.headers["accept-encoding"] == "identity" for r in api.requests)

    @pytest.mark.asyncio
    async def test_reading_stops_at_the_cap(self):
        read = []

        async def chunks():
            for _ in range(2000):
                read.append(1)
                yield b"x" * 1024

        class Streaming(Api):
            def __call__(self, request):
                self.requests.append(request)
                if request.url.path.endswith("/token"):
                    return super().__call__(request)
                return httpx.Response(200, content=chunks())

        await refused("too large to check", api=Streaming())
        assert len(read) <= 257

    @pytest.mark.asyncio
    async def test_an_answer_over_the_cap_is_refused_since_it_cannot_be_checked(self):
        await refused("Ask for fewer rows", api=Api(raw=b"[" + b'{"a": 1},' * 40000 + b'{"a": 1}]'))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("answer", [
        b'{"error":"invalid credentials"}',
        b'{"access_token":"' + ISSUED.encode() + b'","token_type":"bearer"}',
        b"[" + (b'{"note": "' + SECRET.encode() + b'"},') * 20000 + b"{}]",
    ], ids=["error", "token", "echo"])
    async def test_padding_an_answer_past_the_cap_does_not_skip_the_checks(self, answer):
        await refused("too large to check", api=Api(raw=answer + b" " * (256 * 1024)))

    @pytest.mark.asyncio
    async def test_rows_after_padding_past_the_cap_are_too_large_not_empty(self):
        await refused("too large to check", api=Api(raw=b" " * (256 * 1024) + b'[{"a": 1}]'))

    @pytest.mark.asyncio
    async def test_a_token_answer_over_the_cap_is_too_large_to_check(self):
        class PaddedToken(Api):
            def __call__(self, request):
                if request.url.path.endswith("/token"):
                    self.requests.append(request)
                    token = json.dumps({"access_token": ISSUED, "token_type": "bearer"}).encode()
                    return httpx.Response(200, content=token + b" " * (256 * 1024))
                return super().__call__(request)

        api = await refused("token step's answer was too large to check", api=PaddedToken())
        assert [r.url.path for r in api.requests] == ["/oauth2/token"]


class TestReviewFindings:
    @pytest.mark.asyncio
    async def test_the_private_host_question_shows_the_path_as_written_not_filled(self):
        request = with_url("https://api.example.com/bot{{client_secret}}/getMe")
        outcome, _ = await run(request, table={**PUBLIC, "api.example.com": "10.0.0.5"})
        shown = json.dumps(outcome.private_host.to_dict())
        assert SECRET not in shown and quote(SECRET, safe="") not in shown
        assert outcome.private_host.path == "/bot{{client_secret}}/getMe"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", ["Zürich", "Kraków", "key-\U0001f511"])
    async def test_a_value_headers_cannot_carry_fails_the_test_cleanly(self, value):
        request = copy.deepcopy(CLIENT_REQUEST)
        request["data"]["headers"]["X-Tenant"] = "{{tenant}}"
        api = await refused("character headers cannot carry", request, values={**VALUES, "tenant": value})
        assert len(api.requests) <= 1

    @pytest.mark.asyncio
    async def test_a_url_httpx_will_not_parse_fails_the_test_cleanly(self):
        await refused("not a valid URL", with_url("https://api.example.com:443:80/d"))

    @pytest.mark.asyncio
    async def test_the_host_is_resolved_dialled_and_shown_as_its_wire_form(self):
        table = resolver({**PUBLIC, "xn--fa-hia.de": "93.184.216.30"})
        api = Api()
        outcome = await run_test_request(
            with_url("https://xn--fa-hia.de/x"), VALUES, secret_names=SECRETS, resolver=table, transport=api.transport,
        )
        assert table.asked[-1] == outcome.preview.data_host == "xn--fa-hia.de"
        assert api.requests[-1].extensions["sni_hostname"] == "xn--fa-hia.de"

    @pytest.mark.asyncio
    async def test_a_step_that_never_finishes_fails_within_its_deadline(self, monkeypatch):
        monkeypatch.setattr(connector_test_run, "_STEP_SECONDS", 0.2)

        class Slow(Api):
            def __call__(self, request):
                self.requests.append(request)
                if request.url.path.endswith("/token"):
                    return super().__call__(request)

                async def drip():
                    while True:
                        await asyncio.sleep(0.05)
                        yield b" "

                return httpx.Response(200, content=drip())

        # Bounded here too, so a runner without its deadline fails rather than hangs.
        await asyncio.wait_for(refused("took longer than", api=Slow()), timeout=5)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("body", "words"), [
        ({"data": []}, "holds no data"), ({"data": [], "total": 0}, "holds no data"),
        ([{}, {}], "holds no data"), ([None], "holds no data"), (["", None], "holds no data"),
        ({"data": [None]}, "holds no data"), ({"data": [{}]}, "holds no data"),
        ({"accessToken": "x", "expiresIn": 3600}, "a token, not data"), ({"result": {"idToken": "x"}}, "a token, not data"),
    ], ids=["empty data", "empty data with total", "empty objects", "null item", "blank items", "data of null",
            "data of empty", "camel token", "nested camel"])
    async def test_more_answers_with_no_data_are_refused(self, body, words):
        await refused(words, api=Api(data=body))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("body", [
        {"id": 7, "name": "Acme Ltd", "roles": []},
        {"user": {"id": 7, "email": "a@b.c"}, "teams": [], "scopes": []},
    ], ids=["record with an empty list", "nested record with empty lists"])
    async def test_a_single_record_beside_empty_lists_is_data(self, body):
        outcome, _ = await run(api=Api(data=body))
        assert outcome.preview is not None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("url", ["https://api.example.com:99999/rows", "https://api.example.com:0/rows"])
    async def test_a_port_outside_the_range_fails_cleanly(self, url):
        await refused("port outside 1 to 65535", with_url(url))

    @pytest.mark.asyncio
    async def test_any_library_failure_ends_with_a_reason(self):
        class Broken(Api):
            def __call__(self, request):
                raise ExceptionGroup("unhandled errors in a TaskGroup", [OverflowError("port must be 0-65535")])

        with pytest.raises(ConnectorTestError) as exc:
            await run(api=Broken())
        assert str(exc.value) == "The connection test failed. Try again, or check the test request."
        assert isinstance(exc.value.__cause__, ExceptionGroup)

    @pytest.mark.asyncio
    async def test_the_boundary_logs_the_error_type_and_never_its_message(self, owned_logger):
        logged = owned_logger(connector_test_run.logger.name, level=logging.ERROR)

        class Broken(Api):
            def __call__(self, request):
                raise RuntimeError(f"connect to {SECRET} failed")

        with pytest.raises(ConnectorTestError):
            await run(api=Broken())

        output = logged.output()
        assert_log_fields(output, error_type="RuntimeError")
        assert SECRET not in output

    @pytest.mark.asyncio
    async def test_a_single_record_beside_empty_lists_has_no_item_count_and_previews_the_record(self):
        outcome, _ = await run(api=Api(data={"id": 7, "name": "Acme Ltd", "roles": []}))
        assert outcome.preview.item_count is None
        assert json.loads(outcome.preview.first_item)["name"] == "Acme Ltd"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("flag", "refused_as_empty"), [(True, False), (False, True)])
    async def test_a_boolean_beside_empty_lists_is_blank_only_when_false(self, flag, refused_as_empty):
        api = Api(data={"has_more": flag, "data": []})
        if refused_as_empty:
            await refused("holds no data", api=api)
        else:
            outcome, _ = await run(api=api)
            assert outcome.preview is not None

    @pytest.mark.asyncio
    async def test_a_numeric_secret_echo_is_refused_and_a_numeric_value_masked(self):
        await refused("repeats a credential", values={**VALUES, "client_secret": "987654321"},
                      api=Api(data={"rows": [{"pin": 987654321}]}))
        outcome, _ = await run(values={**VALUES, "client_id": "4242"}, api=Api(data={"rows": [{"account": 4242, "qty": 1}]}))
        assert json.loads(outcome.preview.first_item) == {"account": "***", "qty": 1}

    @pytest.mark.asyncio
    async def test_a_secret_echoed_as_html_numeric_entities_is_refused(self):
        echo = "".join(f"&#{ord(c)};" if not c.isalnum() else c for c in SECRET)
        await refused("repeats a credential", api=Api(data={"rows": [{"note": echo}]}))
