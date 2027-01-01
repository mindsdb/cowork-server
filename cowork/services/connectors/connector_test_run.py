"""Run a custom connector's test request and judge what came back.

The request is data the connector carries (``ConnectorTestRequest``); the
member's values are filled in here and never reach a prompt, a log or an
error. Every host is resolved and judged before the first request is sent, and
each request dials only the addresses that were judged, so a name cannot pass
the check and then rebind. A private address goes out only when the operator
listed it or the member allowed it for this test.

What comes back is judged by floor checks that refuse what is plainly not data
(an error, a token, an echo of a secret). What passes them is not saved: the
caller shows the member a masked preview and saves only on their confirmation.
"""
from __future__ import annotations

import asyncio
import base64
import functools
import html
import ipaddress
import json
import logging
import posixpath
import re
import socket
import ssl
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, quote, quote_plus, unquote, urlsplit

import httpx
import psutil
from anton.config.settings import AntonSettings
from anton.core.utils.write_check import HttpWriteRule, http_write_rule_matches, parse_http_write_rules

from cowork.common.launch_environment import launch_value
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import tenant_scope_required
from cowork.services.connectors.custom_connectors import PLACEHOLDER
from cowork.services.connectors.egress import (
    connection_attempts,
    embedded_ipv4,
    is_public_address,
)

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address

logger = logging.getLogger(__name__)

ALLOWLIST_ENV = "COWORK_CONNECTOR_TEST_PRIVATE_ALLOWLIST"
_REQUEST_SECONDS = 10.0
#: A whole step, connect to last byte.
_STEP_SECONDS = 20.0
_RESOLVE_SECONDS = 5.0
_BODY_CAP = 256 * 1024
_PREVIEW_ITEM_CHARS = 500
#: Values shorter than this are not masked: "us" or "1" would blank real data.
_MASK_MIN = 4
#: Secrets shorter than this are not searched for: they match too much data.
_ECHO_MIN = 6
#: Names no answer may hold a value under. These three sets are in ``_plain_name`` form.
_TOKEN_KEYS = frozenset({"accesstoken", "idtoken", "refreshtoken", "tokentype"})
#: Names whose value is a credential; ``key`` and ``id`` are left out, since rows use them.
_CREDENTIAL_NAMES = frozenset({
    "token", "apikey", "apitoken", "authtoken", "sessiontoken", "bearertoken", "jwt", "clientsecret", "secret", "password",
    "secretkey", "privatekey", "accesskey", "sessionid",
})
#: Names that describe a credential or an answer, so a value under one is not data on its own.
_DETAIL_NAMES = frozenset({
    "expiresin", "expiresat", "expires", "issuedat", "createdat", "updatedat", "scope", "scopes",
    "status", "success", "ok", "message", "code",
})
#: Text that is one unbroken credential, as base64 or with a prefix, and never a web address.
_BARE_CREDENTIAL = re.compile(r"(?:bearer\s+)?(?![a-z][a-z0-9+.-]*://)[^\s,;<>{}\[\]\"'\\]{20,}", re.IGNORECASE)
#: Text written as form fields. A lone name whose value is only ``=`` is a base64 credential's padding.
_FORM_FIELDS = re.compile(r"[\w.%~+-]+=[^&\s=][^&\s]*|[\w.%~+-]+=[^&\s]*(?:&[\w.%~+-]+=[^&\s]*)+")
_ONLY_CREDENTIALS = "The data step's answer holds only credentials, not data."
_RESOLVER: Callable[..., list[tuple]] = socket.getaddrinfo

#: Ranges a member may allow for one test. Everything else that is not public
#: is refused outright and never offered.
_OFFERABLE = tuple(ipaddress.ip_network(n) for n in (
    "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16", "100.64.0.0/10", "127.0.0.0/8", "::1/128", "fc00::/7",
))
#: Cloud metadata addresses inside otherwise offerable ranges.
_METADATA = frozenset(ipaddress.ip_address(a) for a in ("fd00:ec2::254", "100.100.100.200"))


class ConnectorTestError(Exception):
    """A test that cannot be judged as passing. ``reason`` is safe to show:
    it names a step, a status code or a field, never a value or a URL."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class PrivateHost:
    """A host the member must allow before the test may connect to it."""

    step: str
    method: str
    scheme: str
    host: str
    port: int
    path: str
    addresses: tuple[str, ...]

    @property
    def key(self) -> str:
        """What one approval covers: this step, its method, scheme, host and port."""
        return approval_key(self.step, self.method, self.scheme, self.host, self.port)

    def to_dict(self) -> dict[str, Any]:
        """The question as the form shows it: no filled-in value, every address."""
        return {
            "step": self.step, "method": self.method, "scheme": self.scheme, "host": self.host,
            "host_ascii": _ascii_host(self.host), "port": self.port, "path": self.path,
            "addresses": list(self.addresses), "this_computer": all(_is_loopback(a) for a in self.addresses),
        }


@dataclass(frozen=True)
class ConnectorTestPreview:
    """What the member sees before confirming, with every value masked."""

    status: int
    token_host: str | None
    data_host: str
    content_type: str
    size: int
    over_cap: bool
    item_count: int | None
    keys: list[str]
    first_item: str | None
    masked_count: int

    def to_dict(self) -> dict[str, Any]:
        """The preview as JSON-ready data."""
        return {k: getattr(self, k) for k in self.__dataclass_fields__}


@dataclass
class ConnectorTestOutcome:
    """The runner's answer: a preview to confirm, or a host to allow first."""

    preview: ConnectorTestPreview | None = None
    private_host: PrivateHost | None = None


@functools.cache
def private_allowlist() -> tuple[frozenset[str], tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]]:
    """The operator's private hosts and ranges, from the process environment.

    Read once and only from the process environment the server started with
    (``launch_value``, which also holds what a local launch moved out of
    ``os.environ``): never from ``<COWORK_HOME>/.env`` or settings, which code
    the agent runs can write. The server reads it as it starts
    (``create_app``), so nothing written to the environment later changes it.
    """
    hosts: set[str] = set()
    networks = []
    for entry in (launch_value(ALLOWLIST_ENV) or "").split(","):
        entry = entry.strip()
        if not entry:
            continue
        try:
            networks.append(ipaddress.ip_network(entry, strict=False))
        except ValueError:
            hosts.add(_normal_host(entry))
    return frozenset(hosts), tuple(networks)


CA_FILE_ENV = "SSL_CERT_FILE"
_CERTIFICATE_BEGIN = b"-----BEGIN CERTIFICATE-----"
_CERTIFICATE_END = b"-----END CERTIFICATE-----"


@dataclass(frozen=True)
class StartedCertificates:
    """The certificate file named when the server started: its path and its
    PEM text, or None for the text when it could not be read."""

    path: str
    pem: str | None


@functools.cache
def started_certificates() -> StartedCertificates | None:
    """The operator's certificate file as it was when the server started, or
    None when no file is named.

    Read once, with its text (``create_app``), like ``private_allowlist``: the
    start drops a name ``<COWORK_HOME>/.env`` added. An unreadable file
    is kept as a path with no text, so a single-user install, which never
    uses the file, still starts.

    The file is read as bytes and only its certificate blocks are kept, since
    OpenSSL skips a comment line or a byte-order mark around them that
    ``cadata`` as text would refuse. A block that is not ASCII is kept as it
    is, so a damaged certificate fails to load here as it does in OpenSSL. A
    block that never ends makes the whole file unusable, as it does there.
    """
    path = launch_value(CA_FILE_ENV)
    if not path:
        return None
    try:
        data = Path(path).read_bytes()
    except OSError:
        return StartedCertificates(path, None)
    blocks = []
    for part in data.split(_CERTIFICATE_BEGIN)[1:]:
        body, end, _after = part.partition(_CERTIFICATE_END)
        if not end:
            return StartedCertificates(path, "")
        blocks.append((_CERTIFICATE_BEGIN + body + end).decode("latin-1"))
    return StartedCertificates(path, "\n".join(blocks))


def _trust_context(certificates: StartedCertificates) -> ssl.SSLContext:
    """The built-in authorities plus the started file's certificates.

    Raises ValueError when the file could not be read or holds no certificate.
    """
    if certificates.pem is None:
        raise ValueError(f"{CA_FILE_ENV} names a file that cannot be read: {certificates.path}")
    context = httpx.create_ssl_context(trust_env=False)
    try:
        context.load_verify_locations(cadata=certificates.pem)
    except (ssl.SSLError, TypeError, ValueError) as error:
        # No block at all, a damaged one, or bytes inside one that are not PEM.
        raise ValueError(f"{CA_FILE_ENV} names a file with no usable certificate in it: {certificates.path}") from error
    return context


def check_started_certificates() -> None:
    """Stop the start of a deployment that trusts identity headers when its
    ``SSL_CERT_FILE`` cannot be used, rather than fail later inside a test.
    A single-user install and org mode never use the file and are not checked.

    Raises:
        ValueError: naming ``SSL_CERT_FILE``, saying whether the file cannot
            be read or holds no certificate.
    """
    settings = get_app_settings()
    certificates = started_certificates()
    if certificates is not None and settings.tenancy_mode != "org" and settings.trust_identity_headers:
        _trust_context(certificates)


@functools.cache
def _shared_tls_context() -> ssl.SSLContext | None:
    """The shared deployment's context, built once from the started text."""
    certificates = started_certificates()
    return None if certificates is None else _trust_context(certificates)


def _tls_verify() -> ssl.SSLContext | bool:
    """How a test verifies an API's certificate.

    On a shared deployment the operator's own certificate file, as it was at
    the start, is trusted beside the built-in authorities, since its APIs may
    sit behind a private one. A single-user install keeps the built-in
    authorities alone.
    """
    if not tenant_scope_required():
        return True
    return _shared_tls_context() or True


def approval_key(step: str, method: str, scheme: str, host: str, port: int) -> str:
    """The key an approval is stored under; a different step, method, scheme,
    host or port is a different question."""
    return f"{step} {method} {scheme}://{_normal_host(host)}:{port}"


def _normal_host(host: str) -> str:
    """``host`` lower-cased, without a trailing dot."""
    return host.strip().rstrip(".").lower()


def url_host(url: httpx.URL) -> str:
    """The one host a step is resolved, dialled, verified and shown as: the
    ASCII form httpx puts on the wire, not its decoded Unicode, which Python's
    older IDNA codec would encode to a different name."""
    return _normal_host(url.raw_host.decode("ascii"))


def _ascii_host(host: str) -> str:
    """``host`` in its ASCII (punycode) form, or as given when it has none."""
    try:
        return host.encode("idna").decode("ascii")
    except UnicodeError:
        return host


def _judged(address: IPAddress) -> IPAddress:
    """The address a connection really reaches: the IPv4 one a translator dials."""
    return embedded_ipv4(address) or address


def _is_loopback(address: str) -> bool:
    return _judged(ipaddress.ip_address(address)).is_loopback


def _offerable(address: IPAddress) -> bool:
    judged = _judged(address)
    return judged not in _METADATA and address not in _METADATA and any(judged in net for net in _OFFERABLE)


def _reaches_this_server(address: IPAddress, port: int) -> bool:
    """Whether a connection to ``address:port`` lands on this server's listener.

    The unspecified address reaches a listener bound to loopback, so it counts.
    """
    judged = _judged(address)
    return port == get_app_settings().port and (judged.is_loopback or judged.is_unspecified)


async def _resolve(host: str, resolver: Callable[..., list[tuple]]) -> tuple[IPAddress, ...]:
    try:
        return (ipaddress.ip_address(host),)
    except ValueError:
        pass
    try:
        records = await asyncio.wait_for(
            asyncio.to_thread(resolver, host, 443, type=socket.SOCK_STREAM), timeout=_RESOLVE_SECONDS,
        )
    except (OSError, asyncio.TimeoutError) as exc:
        raise ConnectorTestError(f"Cowork could not resolve {host}.") from exc
    addresses = []
    for record in records:
        try:
            addresses.append(ipaddress.ip_address(record[4][0]))
        except (IndexError, ValueError):
            continue
    if not addresses:
        raise ConnectorTestError(f"Cowork could not resolve {host}.")
    return tuple(dict.fromkeys(addresses))


def _fill(text: str, values: Mapping[str, str], *, encode: Callable[[str], str] | None = None) -> str:
    """``text`` with each placeholder replaced by its value, passed through ``encode`` when given."""
    def sub(match: re.Match) -> str:
        value = values[match.group(1)]
        return encode(value) if encode else value
    return PLACEHOLDER.sub(sub, text)


def _fill_json(value: Any, values: Mapping[str, str]) -> Any:
    """Fill placeholders in a parsed JSON body's leaf strings, never in its text."""
    if isinstance(value, str):
        return _fill(value, values)
    if isinstance(value, dict):
        return {k: _fill_json(v, values) for k, v in value.items()}
    if isinstance(value, list):
        return [_fill_json(v, values) for v in value]
    return value


def _fill_url(url: str, values: Mapping[str, str]) -> str:
    """The text of the step's URL with path and query values percent-encoded."""
    return _fill(url, values, encode=lambda v: quote(v, safe=""))


def placeholder_names(step: Mapping[str, Any]) -> set[str]:
    """The ``{{name}}`` placeholders one test step uses."""
    texts = [step.get("url") or "", *(step.get("headers") or {}).values(), *(step.get("basic_auth") or [])]
    texts += list((step.get("form") or {}).values())
    texts += _json_leaves(step.get("json_body"))
    return {name for text in texts for name in PLACEHOLDER.findall(str(text))}


def request_endpoints(test_request: Mapping[str, Any]) -> set[tuple[str, str, int]]:
    """Where a test request's steps go, as (scheme, wire host, port), read with
    the parser the runner dials with."""
    endpoints = set()
    for name in ("token", "data"):
        step = test_request.get(name)
        if step:
            url = httpx.URL(PLACEHOLDER.sub("x", str(step.get("url") or "")))
            endpoints.add((url.scheme, url_host(url), url.port or (443 if url.scheme == "https" else 80)))
    return endpoints


def _json_leaves(value: Any) -> list[str]:
    """Every leaf string of a JSON value, keys left out."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _json_leaves(v)]
    if isinstance(value, list):
        return [s for v in value for s in _json_leaves(v)]
    return []


def _endpoint(url: httpx.URL) -> tuple[str, str, int, str]:
    """A URL reduced to what decides where it lands, for comparing two steps."""
    path = re.sub(r"/+", "/", "/" + unquote(url.path or "/"))
    path = posixpath.normpath(path).rstrip("/").lower() or "/"
    port = url.port or (443 if url.scheme == "https" else 80)
    return url.scheme, url_host(url), port, path


@dataclass
class _Step:
    """One test step with the member's values filled in."""

    name: str
    method: str
    url: httpx.URL
    #: The URL's text before httpx rewrites it, which a write rule is matched against.
    url_text: str
    #: The path as the form wrote it, placeholders kept: what the member is shown.
    shown_path: str
    headers: dict[str, str]
    auth: tuple[str, str] | None
    form: dict[str, str] | None
    json_body: Any


def _build_step(name: str, step: Mapping[str, Any], values: Mapping[str, str]) -> _Step:
    """Fill ``values`` into one step.

    Raises:
        ConnectorTestError: when a filled header holds a line break or a
            character HTTP headers cannot carry, or the URL does not parse.
    """
    headers = {k: _fill(v, values) for k, v in (step.get("headers") or {}).items()}
    for key, value in headers.items():
        if "\r" in value or "\n" in value:
            raise ConnectorTestError(f"The {name} step's {key} header holds a line break once filled in.")
        if not value.isascii():
            raise ConnectorTestError(f"The {name} step's {key} header holds a character headers cannot carry.")
    auth = None
    if step.get("basic_auth"):
        user, password = (_fill(item, values) for item in step["basic_auth"])
        auth = (user, password)
    form = {k: _fill(v, values) for k, v in step["form"].items()} if step.get("form") is not None else None
    body = _fill_json(step.get("json_body"), values) if step.get("json_body") is not None else None
    try:
        url_text = _fill_url(step["url"], values)
        url = httpx.URL(url_text)
        url_host(url)
    except (httpx.InvalidURL, UnicodeError) as exc:
        raise ConnectorTestError(f"The {name} step's url is not a valid URL.") from exc
    if url.port is not None and not 1 <= url.port <= 65535:
        raise ConnectorTestError(f"The {name} step's url has a port outside 1 to 65535.")
    shown_path = urlsplit(PLACEHOLDER.sub(lambda m: f"{{{{{m.group(1)}}}}}", str(step["url"]))).path or "/"
    return _Step(name, step["method"], url, url_text, shown_path, headers, auth, form, body)


def _encodings(value: str) -> set[str]:
    """``value`` as it may appear echoed in a response body."""
    out = {value, quote(value), quote(value, safe=""), quote_plus(value), html.escape(value), html.escape(value, quote=False)}
    out |= {quote(quote(value, safe=""), safe="")}
    out |= {re.sub(r"%[0-9A-F]{2}", lambda m: m.group().lower(), v) for v in list(out)}
    raw = value.encode()
    out |= {raw.hex(), raw.hex().upper()}
    for k in range(3):
        encoded = base64.b64encode(b"\0" * k + raw).decode()
        bits = 8 * len(raw)
        first = next(i for i in range(len(encoded)) if 6 * i >= 8 * k)
        last = max((i for i in range(len(encoded)) if 6 * i + 6 <= 8 * k + bits), default=first - 1) + 1
        stable = encoded[first:last]
        if len(stable) >= _ECHO_MIN:
            out |= {stable, stable.replace("+", "-").replace("/", "_")}
    return {v for v in out if v}


class _Guard:
    """The values a response may not echo, and the wider set the preview masks."""

    def __init__(self, refused: Iterable[str], masked: Iterable[str]) -> None:
        self.refused = [e for v in refused if len(v) >= _ECHO_MIN for e in _encodings(v)]
        self.masked = sorted(
            {e for v in [*masked, *refused] if len(v) >= _MASK_MIN for e in _encodings(v)}, key=len, reverse=True,
        )

    def echoes(self, text: str) -> bool:
        return any(e in text for e in self.refused)

    def hides(self, text: str) -> bool:
        return any(e in text for e in self.masked)


def _walk(value: Any) -> Iterable[str]:
    """Every key and leaf of a parsed JSON value, numbers as text, and each
    string again with HTML entities decoded."""
    if isinstance(value, str):
        yield value
        if "&" in value:
            yield html.unescape(value)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield str(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            yield str(k)
            yield from _walk(v)
    elif isinstance(value, list):
        for v in value:
            yield from _walk(v)


def _plain_name(key: Any) -> str:
    """A field's name in lower case without ``_`` or ``-``, so snake, kebab and camel case compare equal."""
    return re.sub("[_-]", "", str(key)).lower()


def _has_token_object(value: Any) -> bool:
    """Whether any object in ``value`` holds a value under a token key, in any case style."""
    if isinstance(value, dict):
        return any(
            _plain_name(key) in _TOKEN_KEYS and not (_is_blank(item) or _is_empty(item)) or _has_token_object(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_has_token_object(v) for v in value)
    return False


def _is_empty(value: Any) -> bool:
    """Whether ``value`` holds no data: nothing, or only empty items."""
    if value in (None, "", [], {}):
        return True
    if isinstance(value, list):
        return all(item in (None, "", [], {}) for item in value)
    return False


def _is_blank(value: Any) -> bool:
    """Whether a scalar or object beside an answer's lists holds no value."""
    if isinstance(value, bool):
        return value is False
    if isinstance(value, (int, float)):
        return value == 0
    return value in (None, "", {})


def _holds_no_data(value: Any) -> bool:
    """Whether an answer carries nothing: empty, a list of empty items, or an
    object whose lists are all empty and whose other values are all blank.
    A single record with an empty list beside its fields is data."""
    if _is_empty(value):
        return True
    if not isinstance(value, dict):
        return False
    lists = [v for v in value.values() if isinstance(v, list)]
    others = [v for v in value.values() if not isinstance(v, list)]
    return bool(lists) and all(_is_empty(v) for v in lists) and all(_is_blank(v) for v in others)


def _leaf_kinds(value: Any, kind: str = "data") -> Iterable[str]:
    """What each filled value is: ``credential`` under a credential name,
    however deep, ``detail`` under a detail name, alone or in a list, else ``data``."""
    if isinstance(value, dict):
        for key, item in value.items():
            name = _plain_name(key)
            if kind == "credential" or name in _CREDENTIAL_NAMES:
                yield from _leaf_kinds(item, "credential")
            else:
                yield from _leaf_kinds(item, "detail" if name in _DETAIL_NAMES else "data")
    elif isinstance(value, list):
        for item in value:
            yield from _leaf_kinds(item, kind)
    elif not _is_blank(value):
        yield kind


def _read_answer(text: str) -> Any:
    """An answer's value: its JSON, a list when it is one JSON object per line, else the text itself."""
    try:
        return json.loads(text)
    except ValueError:
        lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) > 1 and all(line.lstrip().startswith("{") for line in lines):
        try:
            return [json.loads(line) for line in lines]
        except ValueError:
            return text
    return text


def _credential_refusal(answer: Any) -> str | None:
    """Why ``answer`` is a credential and not data, or None when it may be data.

    Text is judged as its form fields when it is written as such, else as one
    value; an object or a list by the names its filled values are under.
    """
    if isinstance(answer, str):
        text = answer.strip()
        if not _FORM_FIELDS.fullmatch(text):
            return _ONLY_CREDENTIALS if _BARE_CREDENTIAL.fullmatch(text) else None
        answer = dict(parse_qsl(text))
    if _has_token_object(answer):
        return "The data step's answer is a token, not data."
    kinds = set(_leaf_kinds(answer))
    return _ONLY_CREDENTIALS if "credential" in kinds and "data" not in kinds else None


def _mask(value: Any, guard: _Guard, counter: list[int]) -> Any:
    """``value`` with every key or leaf holding a masked value replaced by ``***``;
    ``counter[0]`` counts the replacements."""
    if isinstance(value, (int, float)) and not isinstance(value, bool) and guard.hides(str(value)):
        counter[0] += 1
        return "***"
    if isinstance(value, str):
        if guard.hides(value):
            counter[0] += 1
            return "***"
        return value
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            name = str(key)
            if guard.hides(name):
                counter[0] += 1
                name = f"***{counter[0]}"
            out[name] = _mask(item, guard, counter)
        return out
    if isinstance(value, list):
        return [_mask(v, guard, counter) for v in value]
    return value


def _item_count(value: Any) -> int | None:
    """How many items an answer holds: its own length when it is a list, else
    its longest top-level list's; None when it has no list with items."""
    if isinstance(value, list):
        return len(value)
    if isinstance(value, dict):
        lists = [len(v) for v in value.values() if isinstance(v, list)]
        return max(lists) if lists and max(lists) else None
    return None


def _first_item(value: Any) -> Any:
    """The item the preview shows: the first of the list ``_item_count`` counted."""
    if isinstance(value, list):
        return value[0] if value else None
    if isinstance(value, dict):
        lists = [v for v in value.values() if isinstance(v, list) and v]
        return max(lists, key=len)[0] if lists else value
    return value


def judge(
    *, status: int, body: bytes, over_cap: bool, content_type: str, guard: _Guard,
    token_host: str | None, data_host: str,
) -> ConnectorTestPreview:
    """Apply the floor checks to the data step's answer and build its preview.

    Raises:
        ConnectorTestError: when the answer is plainly not data, or too large to check.
    """
    if not 200 <= status < 300:
        raise ConnectorTestError(f"The data step got HTTP {status}.")
    # A cut-off answer cannot be parsed, so none of the data checks below could run on it.
    if over_cap:
        raise ConnectorTestError(
            "The data step's answer was too large to check. Ask for fewer rows, for example with a page size or limit."
        )
    text = body.decode("utf-8", errors="replace").removeprefix("\ufeff")
    if not text.strip():
        raise ConnectorTestError("The data step got an empty answer.")
    parsed = _read_answer(text)
    if _holds_no_data(parsed):
        raise ConnectorTestError("The data step's answer holds no data.")
    if isinstance(parsed, dict) and (parsed.get("error") or parsed.get("errors")):
        raise ConnectorTestError("The data step's answer is an error.")
    refusal = _credential_refusal(parsed)
    if refusal is not None:
        raise ConnectorTestError(refusal)
    if any(guard.echoes(s) for s in _walk(parsed)):
        raise ConnectorTestError("The data step's answer repeats a credential, so it was not shown.")
    counter = [0]
    masked = _mask(parsed, guard, counter)
    keys = list(masked) if isinstance(masked, dict) else []
    item = _first_item(masked)
    shown = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False, default=str)
    return ConnectorTestPreview(
        status, token_host, data_host, content_type, len(body), False, _item_count(masked), keys,
        None if item is None else shown[:_PREVIEW_ITEM_CHARS], counter[0],
    )


def _own_addresses() -> frozenset[IPAddress]:
    """The addresses of this server's network interfaces, read at each call."""
    own: set[IPAddress] = set()
    for addresses in psutil.net_if_addrs().values():
        for entry in addresses:
            if entry.family not in (socket.AF_INET, socket.AF_INET6):
                continue
            # An IPv6 link-local address carries its interface as a "%" suffix.
            own.add(ipaddress.ip_address(entry.address.split("%", 1)[0]))
    return frozenset(own)


def _is_this_server(address: IPAddress, own: frozenset[IPAddress]) -> bool:
    """Whether ``address`` is the machine a shared deployment runs on, at any
    port: loopback, the unspecified address, or one of its interfaces'."""
    # An IPv4-mapped address is dialled as the IPv4 one, like a translated one.
    judged = getattr(address, "ipv4_mapped", None) or _judged(address)
    return judged.is_loopback or judged.is_unspecified or judged in own or address in own


def held_write_rules() -> tuple[HttpWriteRule, ...]:
    """The write-approval rules a cell's check would apply on this deployment.

    Read through anton's own settings at each call, as a turn builds them, so a
    rule the server runs with applies at the next test. None while
    ``ANTON_WRITE_APPROVAL`` is off, since nothing is held then. Only a shared
    deployment reads them: a single-user install lets the person confirm.
    """
    if not tenant_scope_required():
        return ()
    settings = AntonSettings()
    if settings.write_approval is not True:
        return ()
    return parse_http_write_rules(settings.write_approval_http)


_UNRESERVED = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")
_ESCAPE = re.compile(r"%(.{0,2})")


def _written_path(url: httpx.URL) -> str:
    """The path as the URL's text spells it: empty when it has none, with no query or fragment."""
    text = str(url)
    start = len(f"{url.scheme}://")
    end = next((i for i in range(start, len(text)) if text[i] in "/?#"), len(text))
    return re.split(r"[?#]", text[end:], maxsplit=1)[0]


def _is_plain_path(path: str) -> bool:
    """Whether ``path`` is written in one way only: no escape that decodes to
    an unreserved character, ``/``, ``;``, ``%``, a backslash or a control
    character, no escapes that are not UTF-8 text, no ``;`` path parameter,
    and no empty or dot segment.

    A server may read those spellings as the same resource as the plain one,
    while anton matches the text it is given.
    """
    for escape in _ESCAPE.findall(path):
        if len(escape) < 2 or not all(c in "0123456789abcdefABCDEF" for c in escape):
            return False
        decoded = chr(int(escape, 16))
        if decoded in _UNRESERVED | {"/", "\\", ";", "%"} or decoded < " " or decoded == "\x7f":
            return False
    if "\\" in path or ";" in path:
        return False
    try:
        unquote(path, errors="strict")
    except UnicodeDecodeError:
        return False
    segments = path.split("/")[1:]
    return all(segments[:-1]) and all(unquote(part) not in (".", "..") for part in segments)


#: Characters that end a host's text or make a label a glob: a non-ASCII label
#: holding one has no single wire spelling.
_NOT_IN_A_LABEL = frozenset("*?#%@:[]\\ ")
#: The dots IDNA splits a host at.
_LABEL_DOT = re.compile("[.\u3002\uff0e\uff61]")
_LABEL_MAX = 63


#: The glob for a label that cannot be converted: the rule holds more hosts, never fewer.
_ANY_LABEL = "*"


def _ascii_label(label: str) -> str:
    """One host label as httpx puts it on the wire."""
    if label.isascii():
        return label
    if _NOT_IN_A_LABEL & set(label):
        return _ANY_LABEL
    try:
        return httpx.URL(f"https://{label}").raw_host.decode("ascii")
    except (httpx.InvalidURL, UnicodeError):
        return _ANY_LABEL


def _unicode_label(label: str) -> str:
    """One host label with its ``xn--`` form decoded."""
    if not label.startswith("xn--"):
        return label
    if _NOT_IN_A_LABEL & set(label):
        return _ANY_LABEL
    if len(label) > _LABEL_MAX:
        return label
    try:
        return label.removeprefix("xn--").encode("ascii").decode("punycode")
    except UnicodeError:
        return label


#: The two forms a rule and a step's host are compared in. Each converts every
#: label, so a rule and an address never differ only in how a name is spelled.
_HOST_FORMS: tuple[Callable[[str], str], ...] = (_ascii_label, _unicode_label)


def _host_in_form(host: str, form: Callable[[str], str]) -> str:
    """``host``, or a rule's host glob, with every label in ``form``, lower-cased
    and without a trailing dot."""
    labels = _LABEL_DOT.split(unicodedata.normalize("NFC", host.lower()))
    return ".".join(form(label) for label in labels).rstrip(".")


def _authority_in_form(authority: str, form: Callable[[str], str]) -> str:
    """A rule's host and port with the host in ``form``, an IPv6 host in its
    short form, a port without leading zeros, and no userinfo."""
    authority = authority.rpartition("@")[2]
    if authority.startswith("["):
        host, bracket, port = authority.partition("]")
        host = f"[{_short_ip(host.removeprefix('['))}{bracket}"
    else:
        host, _colon, port = authority.partition(":")
        host = _host_in_form(host, form)
    port = port.removeprefix(":")
    if port.isdecimal():
        port = str(int(port))
    return f"{host}:{port}" if port else host


def _short_ip(host: str) -> str:
    """An IPv6 address in its short form; any other text as it is."""
    try:
        return ipaddress.IPv6Address(host).compressed
    except ValueError:
        return host


def _decoded(text: str) -> list[str]:
    """``text`` unescaped, in full and with ``%3F`` and ``%23`` left escaped,
    since anton cuts a URL at a ``?`` or ``#``; each as decoded and composed."""
    plain = [unquote(text), unquote(re.sub("%(?=3[Ff]|23)", "%25", text))]
    return plain + [unicodedata.normalize("NFC", each) for each in plain]


#: Runs of escapes, unescaped together so a character of several bytes stays whole.
_ESCAPES = re.compile(r"(?:%[0-9A-Fa-f]{2})+")
#: Where the private-use characters that stand for a special character begin.
_STAND_INS = 0xF0000


def _stand_in(text: str) -> str:
    """``text`` with each character a glob or a URL reads specially (``*``,
    ``?``, ``#`` and whitespace) as its own private-use character, which
    anton's matcher compares like any letter."""
    return "".join(chr(_STAND_INS + ord(c)) if c in "*?#" or c.isspace() else c for c in text)


def _decoded_literally(text: str) -> list[str]:
    """``text`` unescaped, with a special character that came out of an escape
    standing for itself; as decoded and composed."""
    plain = _ESCAPES.sub(lambda run: _stand_in(unquote(run.group())), text)
    return [plain, unicodedata.normalize("NFC", plain)]


def _rule_spellings(rule: HttpWriteRule) -> list[HttpWriteRule]:
    """``rule`` as the operator wrote it, then its other spellings: the
    host in each form, and each of those decoded and in composed Unicode. Only
    a ``*`` or ``?`` the operator wrote unescaped is a wildcard.

    A spelling may only add what is held. ``**`` in the host part can reach
    into the path, so there only the text before it is rewritten.
    """
    globs = [rule.url_glob]
    scheme, separator, rest = rule.url_glob.partition("://")
    if separator:
        authority = re.split(r"/|\*\*", rest, maxsplit=1)[0]
        after = rest[len(authority):]
        # What the host ends with before ``**`` is not a trailing dot or an empty port.
        end = authority[-1:] if after.startswith("**") and authority.endswith((".", ":")) else ""
        globs += [scheme + separator + _authority_in_form(authority, form) + end + after for form in _HOST_FORMS]
    globs += [decoded for glob in globs for decoded in _decoded_literally(glob)]
    # A rule cannot hold a space, which a host's Unicode form can bring too.
    globs = [re.sub(r"\s", lambda space: _stand_in(space.group()), glob) for glob in globs]
    return [HttpWriteRule(method=rule.method, url_glob=glob) for glob in dict.fromkeys(globs)]


def _authorities(url: httpx.URL) -> list[str]:
    """``url``'s scheme, host and port as a rule may name them: the host in
    each form with and without a trailing dot, no userinfo, and with and
    without the default port."""
    ports = [url.port] if url.port is not None else [None, {"https": 443, "http": 80}.get(url.scheme)]
    wire = url_host(url)
    if ":" in wire:
        hosts = [f"[{_short_ip(wire)}]"]
    else:
        hosts = [_host_in_form(wire, form) + dot for form in _HOST_FORMS for dot in ("", ".")]
    return [f"{url.scheme}://{host}{f':{port}' if port else ''}" for host in hosts for port in ports]


def _url_spellings(step: _Step) -> list[str]:
    """The step's URL as written, then its other spellings: the path decoded
    and as written, with and without a trailing slash, under every spelling of
    the authority. anton matches the text it is given. A ``*`` in an address
    is never a wildcard, so it stands for itself however it is written."""
    written = _written_path(step.url)
    paths = {written, *_decoded(written), *(_stand_in(path) for path in _decoded_literally(written))}
    paths |= {path.rstrip("/") if path.endswith("/") else path + "/" for path in paths}
    return [step.url_text, *(authority + path for authority in _authorities(step.url) for path in paths)]


def _concerns(rule: HttpWriteRule, step: _Step) -> bool:
    """Whether ``rule`` could hold some request of ``step``'s method to its
    scheme, host and port, whatever the path. A rule whose authority cannot
    be read apart from its path counts as concerning every step."""
    if rule.method not in ("*", step.method.upper()):
        return False
    scheme, separator, rest = rule.url_glob.partition("://")
    authority_glob = scheme + separator + rest.split("/", 1)[0]
    if not separator or "**" in authority_glob:
        return True
    host_rule = HttpWriteRule(method="*", url_glob=authority_glob)
    return any(http_write_rule_matches(host_rule, method=step.method, url=a) for a in _authorities(step.url))


def refuse_held_step(step: _Step, rules: tuple[HttpWriteRule, ...]) -> None:
    """Refuse a step a write-approval rule would hold: a connection test shows
    no approval card, so it cannot send what needs one.

    Whatever anton holds for the rule and the URL as written is refused; the
    other spellings of both only add to that. An address must be written
    plainly only where a rule could hold a request of this method to this
    host: elsewhere there is nothing to slip past, and an API may want an
    escaped ``/`` in its path.

    Raises:
        ConnectorTestError: naming the step, never the URL.
    """
    spelled = [spelling for rule in rules for spelling in _rule_spellings(rule)]
    held = any(
        http_write_rule_matches(rule, method=step.method, url=url) for url in _url_spellings(step) for rule in spelled
    )
    if not held and not any(_concerns(rule, step) for rule in spelled):
        return
    if not _is_plain_path(_written_path(step.url)):
        raise ConnectorTestError(
            f"The {step.name} step's address is written in a way a connection test does not accept."
        )
    if held:
        raise ConnectorTestError(
            f"The {step.name} step sends a request that needs an approval, and a connection test "
            "cannot ask for one, so this connector cannot be connected here."
        )


async def _judge_host(
    step: _Step, approved: Mapping[str, tuple[str, ...]], resolver: Callable[..., list[tuple]],
) -> tuple[tuple[IPAddress, ...], PrivateHost | None]:
    """The addresses to dial for ``step``, or the host the member must allow.

    Raises:
        ConnectorTestError: when any address is one no test may reach.
    """
    host = url_host(step.url)
    port = step.url.port or (443 if step.url.scheme == "https" else 80)
    key = approval_key(step.name, step.method, step.url.scheme, host, port)
    shared = tenant_scope_required()
    # A person's approval counts only on their own install.
    if key in approved and not shared:
        addresses = tuple(ipaddress.ip_address(a) for a in approved[key])
        allowed = True
    else:
        addresses = await _resolve(host, resolver)
        hosts, networks = private_allowlist()
        in_ranges = all(any(_judged(a) in n or a in n for n in networks) for a in addresses)
        # On a shared deployment a name alone would trust its DNS answer, so every
        # address must be listed too; listed names then narrow which hosts may use them.
        allowed = in_ranges and (not hosts or host in hosts) if shared else host in hosts or in_ranges
    # On a shared deployment "this computer" is the server, so nothing on it is
    # a person's own to test, on any port, listed by the operator or not.
    own = _own_addresses() if shared else None
    for address in addresses:
        if _reaches_this_server(address, port) or (own is not None and _is_this_server(address, own)):
            raise ConnectorTestError(f"The {step.name} step points at Cowork itself.")
        if not is_public_address(address) and not _offerable(address):
            raise ConnectorTestError(f"The {step.name} step points at an address no test may reach ({address}).")
    private = [a for a in addresses if not is_public_address(a)]
    if private and not allowed and shared:
        # The request leaves from inside the operator's network, so only the
        # operator's list opens a private address; nobody is asked.
        raise ConnectorTestError(
            f"The {step.name} step points at a private address ({host}) that the operator "
            "has not allowed for connection tests."
        )
    if private and not allowed:
        return addresses, PrivateHost(
            step.name, step.method, step.url.scheme, host, port, step.shown_path,
            tuple(str(a) for a in addresses),
        )
    # http only to this computer, once it is allowed; anywhere else it would
    # carry the member's credential in the clear.
    if step.url.scheme == "http" and not (private and all(_judged(a).is_loopback for a in addresses)):
        raise ConnectorTestError(f"The {step.name} step uses http; use https.")
    return addresses, None


async def _send(
    step: _Step, addresses: tuple[IPAddress, ...], transport: httpx.AsyncBaseTransport | None,
) -> tuple[int, bytes, bool, str]:
    """Send ``step`` within one overall deadline, so an answer dripped a byte at
    a time cannot hold the test open. Returns what ``_send_once`` does."""
    try:
        return await asyncio.wait_for(_send_once(step, addresses, transport), timeout=_STEP_SECONDS)
    except asyncio.TimeoutError as exc:
        raise ConnectorTestError(f"The {step.name} step took longer than {int(_STEP_SECONDS)} seconds.") from exc


async def _send_once(
    step: _Step, addresses: tuple[IPAddress, ...], transport: httpx.AsyncBaseTransport | None,
) -> tuple[int, bytes, bool, str]:
    """Send ``step`` to its vetted addresses: status, body (capped), over-cap, content type."""
    host = url_host(step.url)
    # Identity only: the cap counts what is read, and a compressed answer
    # could expand far past it in one decoded chunk.
    headers = {**step.headers, "Host": step.url.netloc.decode("ascii"), "Accept-Encoding": "identity"}
    kwargs: dict[str, Any] = {"headers": headers}
    if step.form is not None:
        kwargs["data"] = step.form
    elif step.json_body is not None:
        kwargs["json"] = step.json_body
    # trust_env stays off: an environment proxy would carry the request to a
    # host nobody vetted. No redirects, for the same reason.
    async with httpx.AsyncClient(
        follow_redirects=False, trust_env=False, transport=transport, verify=_tls_verify(),
    ) as client:
        attempts = connection_attempts(list(addresses), total_seconds=_REQUEST_SECONDS)
        for index, (address, connect_seconds) in enumerate(attempts):
            request = client.build_request(
                step.method, step.url.copy_with(host=str(address)),
                extensions={"sni_hostname": host},
                timeout=httpx.Timeout(_REQUEST_SECONDS, connect=connect_seconds),
                **kwargs,
            )
            try:
                response = await client.send(request, stream=True, auth=step.auth or httpx.USE_CLIENT_DEFAULT)
            except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                if index < len(attempts) - 1:
                    continue
                raise ConnectorTestError(f"The {step.name} step could not connect.") from exc
            except httpx.HTTPError as exc:
                raise ConnectorTestError(f"The {step.name} step failed before an answer came back.") from exc
            if response.headers.get("content-encoding", "identity").strip().lower() != "identity":
                await response.aclose()
                raise ConnectorTestError(f"The {step.name} step's answer came back compressed; Cowork reads plain answers only.")
            try:
                chunks, size = [], 0
                # Identity was checked above, so these bytes are the bytes read.
                async for chunk in response.aiter_bytes():
                    chunks.append(chunk)
                    size += len(chunk)
                    if size > _BODY_CAP:
                        break
            except httpx.HTTPError as exc:
                raise ConnectorTestError(f"The {step.name} step's answer was cut off.") from exc
            finally:
                await response.aclose()
            body = b"".join(chunks)
            return response.status_code, body[:_BODY_CAP], size > _BODY_CAP, response.headers.get("content-type", "")
    raise ConnectorTestError(f"The {step.name} step could not connect.")


def _token_from(status: int, body: bytes, over_cap: bool, token_field: str) -> str:
    """The issued token from the token step's answer.

    Raises:
        ConnectorTestError: when the step failed, its answer was cut off at the cap, or it has no token.
    """
    if not 200 <= status < 300:
        raise ConnectorTestError(f"The token step got HTTP {status}.")
    if over_cap:
        raise ConnectorTestError("The token step's answer was too large to check.")
    try:
        token = json.loads(body).get(token_field)
    except (ValueError, AttributeError) as exc:
        raise ConnectorTestError("The token step's answer is not a JSON object.") from exc
    if not isinstance(token, str) or not token:
        raise ConnectorTestError(f"The token step's answer has no {token_field}.")
    return token


async def run_test_request(
    test_request: Mapping[str, Any],
    values: Mapping[str, Any],
    *,
    secret_names: Iterable[str],
    approved: Mapping[str, tuple[str, ...]] | None = None,
    resolver: Callable[..., list[tuple]] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ConnectorTestOutcome:
    """Run a connector's test request with the member's ``values``.

    Args:
        test_request: The ``ConnectorTestRequest`` as a dict.
        values: The member's submitted values by field name.
        secret_names: Fields whose values a response may never echo: the
            form's secret fields and, on a follow-up step, every saved field.
        approved: The member's approvals (``PrivateHost.key``), each with the
            exact addresses to dial.
        resolver, transport: Seams for tests.

    Returns:
        A preview to confirm, or the first private host to allow.

    Raises:
        ConnectorTestError: when the test fails or its answer is not data.
    """
    try:
        return await _run_test_request(
            test_request, values, secret_names=secret_names, approved=approved, resolver=resolver, transport=transport,
        )
    except ConnectorTestError:
        raise
    except Exception as exc:
        # Whatever a library raises, the test ends with a reason; the structured
        # log keeps type and frames, never the message (it can hold the values).
        logger.exception("A connector test failed")
        raise ConnectorTestError("The connection test failed. Try again, or check the test request.") from exc


async def _run_test_request(
    test_request: Mapping[str, Any],
    values: Mapping[str, Any],
    *,
    secret_names: Iterable[str],
    approved: Mapping[str, tuple[str, ...]] | None = None,
    resolver: Callable[..., list[tuple]] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ConnectorTestOutcome:
    """``run_test_request`` without its boundary."""
    resolver = resolver or _RESOLVER
    approved = dict(approved or {})
    filled = {k: str(v) for k, v in values.items() if v is not None and str(v) != ""}
    token_spec = test_request.get("token")
    data_spec = test_request["data"]
    for name, spec in (("token", token_spec), ("data", data_spec)):
        if not spec:
            continue
        for placeholder in placeholder_names(spec) - ({"token"} if name == "data" and token_spec else set()):
            if placeholder not in filled:
                raise ConnectorTestError(f"The {name} step needs {placeholder}, which was left empty.")

    pending = dict(filled)
    if token_spec:
        pending["token"] = "{{token}}"
    steps = [_build_step("token", token_spec, filled)] if token_spec else []
    data_probe = _build_step("data", data_spec, pending)
    outcome = ConnectorTestOutcome()
    dial: dict[str, tuple[IPAddress, ...]] = {}
    rules = held_write_rules()
    for step in [*steps, data_probe]:
        refuse_held_step(step, rules)
    for step in [*steps, data_probe]:
        addresses, private = await _judge_host(step, approved, resolver)
        if private is not None:
            outcome.private_host = private
            return outcome
        dial[step.name] = addresses

    refused = {filled[n] for n in secret_names if n in filled}
    # The password half of basic_auth only: the user is often an account name that data repeats.
    for spec in (token_spec or {}, data_spec):
        for item in (spec.get("basic_auth") or [])[1:]:
            refused |= {filled[n] for n in PLACEHOLDER.findall(item) if n in filled}
    for key, value in (data_spec.get("headers") or {}).items():
        if key.lower() == "authorization":
            refused |= {filled[n] for n in PLACEHOLDER.findall(value) if n in filled}
    for value in ((token_spec or {}).get("form") or {}).values():
        refused |= {filled[n] for n in PLACEHOLDER.findall(value) if n in filled}
    for value in _json_leaves((token_spec or {}).get("json_body")):
        refused |= {filled[n] for n in PLACEHOLDER.findall(value) if n in filled}

    token_host = None
    if token_spec:
        token_step = steps[0]
        status, body, over_cap, _ = await _send(token_step, dial["token"], transport)
        token = _token_from(status, body, over_cap, token_spec["token_field"])
        refused.add(token)
        filled["token"] = token
        token_host = url_host(token_step.url)
    data_step = _build_step("data", data_spec, filled)
    refuse_held_step(data_step, rules)
    if token_spec and _endpoint(data_step.url) == _endpoint(steps[0].url):
        raise ConnectorTestError("The data step asks the token URL again; it must fetch data.")
    status, body, over_cap, content_type = await _send(data_step, dial["data"], transport)
    guard = _Guard(refused, filled.values())
    outcome.preview = judge(
        status=status, body=body, over_cap=over_cap, content_type=content_type, guard=guard,
        token_host=token_host, data_host=url_host(data_step.url),
    )
    return outcome
