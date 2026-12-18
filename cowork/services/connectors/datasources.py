"""Datasource connection input, parsed and checked before the relay to auth.

These rules are a subset of auth's canonicalize, not a second copy of it:
enough to refuse a bad connection before a password crosses a service
boundary. Auth re-parses everything and owns the storage contract, so where
this is looser (it checks PEM framing but does not parse X.509, for example)
the result is a rejection one hop later, never an accepted bad connection.

Every rejection message is a fixed string. The DSN, the password and the CA
are never interpolated into an error, a log or a response.
"""

from __future__ import annotations

import ipaddress
import re
import socket
import string
from typing import Any
from urllib.parse import parse_qsl, unquote, urlsplit

from fastapi import HTTPException, status

from cowork.schemas.connectors import DatasourceCreateRequest, DatasourceTls
from cowork.services.connectors.datasource_capabilities import load_datasource_capabilities

#: Connector to its single supported cloud method, mirroring auth.
SUPPORTED_METHODS = {"postgres": "host-port", "mysql": "host-password"}
DEFAULT_PORTS = {"postgres": 5432, "mysql": 3306}
MAX_CA_PEM_BYTES = 64 * 1024

#: The modes that carry no trust material of their own.
_TLS_MODES_WITHOUT_A_BUNDLE = frozenset({"system", "encrypted", "disabled", "prefer"})

#: What a connection gets when no block is sent, matching auth's own default.
_DEFAULT_TLS_MODE = "prefer"

#: PostgreSQL's own bound on an identifier, and the connectors that have a
#: schema separate from their database. MySQL's database is its schema.
_MAX_SCHEMA_LENGTH = 63
_SCHEMA_CONNECTORS = frozenset({"postgres"})

_HOST_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9.-]{0,252}[A-Za-z0-9]$")
_STRUCTURED_FIELDS = ("host", "port", "database", "username", "password", "tls")
#: What a DSN replaces. The schema is spelled `schema` on the wire and carries
#: its model attribute's name here.
_STRUCTURED_ATTRIBUTES = (*_STRUCTURED_FIELDS, "db_schema")
_PEM_BEGIN = "-----BEGIN CERTIFICATE-----"
_PEM_END = "-----END CERTIFICATE-----"
_BASE64_CHARACTERS = frozenset(string.ascii_letters + string.digits + "+/=")


def _is_certificate_bundle(text: str) -> bool:
    """True when text is one or more PEM certificate blocks and nothing else.

    Each block's body holds only base64 and whitespace, and only whitespace
    sits between blocks. A forward scan reads each character a bounded number
    of times, so a hostile bundle up to MAX_CA_PEM_BYTES costs linear time;
    a regex for the same shape is one CodeQL's polynomial-ReDoS check flags.
    """
    position = 0
    while position < len(text):
        if not text.startswith(_PEM_BEGIN, position):
            return False
        body_start = position + len(_PEM_BEGIN)
        body_end = text.find(_PEM_END, body_start)
        # -1 is a BEGIN with no END; body_start itself is an empty body.
        if body_end <= body_start:
            return False
        if not all(c in _BASE64_CHARACTERS or c.isspace() for c in text[body_start:body_end]):
            return False
        position = body_end + len(_PEM_END)
        while position < len(text) and text[position].isspace():
            position += 1
    return position > 0


class InvalidDatasourceInput(HTTPException):
    """400 whose message is fixed text, never the value that was rejected."""

    def __init__(self, message: str) -> None:
        super().__init__(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "invalid_connection", "message": message},
        )


class UnsupportedDatasourceCapability(HTTPException):
    """409 for a method this deployment does not run as a cloud datasource.

    Raised by both capture paths, the management routes and the submission
    relay, so a client branching on `code` sees one answer whichever door it
    knocked on.
    """

    def __init__(self) -> None:
        super().__init__(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "unsupported_capability",
                "message": "This connector method is not available in cloud.",
            },
        )


def require_cloud_method_enabled(connector_id: str | None, method: str | None) -> None:
    """Refuse a method the capability policy has not enabled.

    Runs before the body is parsed, so a disabled method answers the same way
    whether or not the connection itself is well formed. Reads and deletes do
    not call this: a connection captured while a method was enabled must stay
    visible and removable after it is switched off.
    """
    capabilities = load_datasource_capabilities()
    if not capabilities.is_available((connector_id or "").strip().lower(), (method or "").strip()):
        raise UnsupportedDatasourceCapability()


def _canonical_host(value: Any) -> str:
    """Normalize a hostname, rejecting multi-host lists, sockets and IPv6 literals.

    An address literal is refused unless it is public, by the same rule the
    datasource gateway dials by: global, and not private, loopback,
    link-local, multicast, reserved or unspecified. The gateway refuses every
    other address and no setting widens it, so a private host saved here
    could never validate; 169.254.169.254 is also the metadata service.

    Parsing goes through inet_aton, which is what the resolver itself accepts,
    so the numeric spellings that reach the same address (2852039166 and
    0xa9fea9fe are both 169.254.169.254) are caught rather than mistaken for
    DNS names, and the literal is stored in its canonical form.

    This is an early filter, not the wall. A DNS name that resolves to a
    private or link-local address passes here, and no literal check can
    catch that or DNS rebinding; only resolving at connect time can, and
    that code lives with whatever dials the connection.
    """
    host = str(value or "").strip().rstrip(".").lower()
    if not host or len(host) > 253 or not _HOST_RE.fullmatch(host) or "/" in host or ":" in host:
        raise InvalidDatasourceInput("host must be a single hostname or IP address")
    if host == "localhost" or host.endswith(".localhost"):
        raise InvalidDatasourceInput("host must be a public database server, not a private or local address")
    try:
        packed = socket.inet_aton(host)
    except OSError:
        return host
    address = ipaddress.ip_address(packed)
    if not address.is_global or (
        address.is_private
        or address.is_loopback
        or address.is_link_local
        or address.is_unspecified
        or address.is_reserved
        or address.is_multicast
    ):
        raise InvalidDatasourceInput("host must be a public database server, not a private or local address")
    return str(address)


def _canonical_port(value: Any, connector_id: str) -> int:
    """Resolve the port, defaulting to the connector's standard one.

    The bound is auth's storage contract, 1..65535. Whether a release supports
    only the default port belongs to the capability policy and the adapter, not
    to this normalizer: refusing it here would reject the managed poolers that
    auth accepts and store.
    """
    if value in (None, ""):
        return DEFAULT_PORTS[connector_id]
    try:
        port = int(value)
    except (TypeError, ValueError) as exc:
        raise InvalidDatasourceInput("port must be an integer") from exc
    if not 1 <= port <= 65535:
        raise InvalidDatasourceInput("port must be between 1 and 65535")
    return port


def _canonical_schema(value: Any, connector_id: str) -> str | None:
    """The one schema a connection reads, where the engine has such a thing.

    Stored as the customer typed it: the gateway quotes it as an identifier
    when it points a session at it, so nothing here interprets the name.
    """
    schema = "" if value is None else str(value).strip()
    if not schema:
        return None
    if connector_id not in _SCHEMA_CONNECTORS:
        raise InvalidDatasourceInput("this connector has no schema separate from its database")
    if len(schema) > _MAX_SCHEMA_LENGTH:
        raise InvalidDatasourceInput("schema must be a name of 63 characters or fewer")
    return schema


def _canonical_tls(tls: Any) -> dict[str, Any]:
    """Check the TLS block's framing and bound; auth re-parses the certificates.

    A mode that does not read a bundle must not carry one: the row would then
    disagree with itself about what it trusts.
    """
    if tls is None:
        return {"mode": _DEFAULT_TLS_MODE, "ca_pem": None}
    mode = tls.mode
    ca_pem = tls.ca_pem
    if mode in _TLS_MODES_WITHOUT_A_BUNDLE:
        if ca_pem not in (None, ""):
            raise InvalidDatasourceInput(f"{mode} TLS cannot include a CA certificate")
        return {"mode": mode, "ca_pem": None}
    if not isinstance(ca_pem, str) or not ca_pem.strip():
        raise InvalidDatasourceInput("custom_ca TLS requires a CA certificate")
    ca_pem = ca_pem.strip()
    if len(ca_pem.encode()) > MAX_CA_PEM_BYTES:
        raise InvalidDatasourceInput("the CA certificate exceeds the 64 KiB limit")
    if not _is_certificate_bundle(ca_pem):
        raise InvalidDatasourceInput("the CA certificate must contain only X.509 certificate blocks")
    return {"mode": "custom_ca", "ca_pem": ca_pem}


def parse_datasource_dsn(dsn: str, connector_id: str) -> dict[str, Any]:
    """Split a DSN into the approved connection fields.

    Driver options are refused rather than forwarded: anything beyond
    PostgreSQL's sslmode=verify-full can change how the client connects. That
    one is answered in the returned `tls`, because the caller asked for
    verification and the default verifies nothing.
    """
    if not isinstance(dsn, str) or not dsn.strip():
        raise InvalidDatasourceInput("a connection string is required")
    try:
        parsed = urlsplit(dsn.strip())
    except ValueError as exc:
        raise InvalidDatasourceInput("the connection string is malformed") from exc

    allowed_schemes = {"postgres", "postgresql"} if connector_id == "postgres" else {"mysql"}
    try:
        hostname = parsed.hostname
    except ValueError as exc:
        raise InvalidDatasourceInput("the connection string host is invalid") from exc
    if parsed.scheme.lower() not in allowed_schemes or not hostname:
        raise InvalidDatasourceInput("the connection string scheme or host is unsupported")
    if hostname.count("@") or parsed.netloc.count("@") != 1:
        raise InvalidDatasourceInput("the connection string user information is ambiguous")
    if parsed.username is None or parsed.password is None:
        raise InvalidDatasourceInput("the connection string must include a username and password")
    if parsed.path.count("/") > 1 or not parsed.path.strip("/"):
        raise InvalidDatasourceInput("the connection string must name exactly one database")

    query = parse_qsl(parsed.query, keep_blank_values=True)
    if len({key for key, _ in query}) != len(query):
        raise InvalidDatasourceInput("the connection string repeats a query option")
    tls: DatasourceTls | None = None
    if connector_id == "postgres":
        if any(key != "sslmode" or value != "verify-full" for key, value in query):
            raise InvalidDatasourceInput("only sslmode=verify-full is accepted in a PostgreSQL connection string")
        if query:
            tls = DatasourceTls(mode="system")
    elif query:
        raise InvalidDatasourceInput("a MySQL connection string cannot carry query options")

    try:
        port = parsed.port
    except ValueError as exc:
        raise InvalidDatasourceInput("the connection string port is invalid") from exc

    return {
        "host": hostname,
        "port": port,
        "database": unquote(parsed.path.lstrip("/")),
        "username": unquote(parsed.username),
        "password": unquote(parsed.password),
        "tls": tls,
    }


def normalize_datasource_input(model: DatasourceCreateRequest) -> dict[str, Any]:
    """Turn a create or edit body into the payload auth accepts.

    Returns only the canonical fields: never `dsn`, never `input_mode`, and
    never `expected_revision`, which travels as its own relay argument. A
    managed service's pair becomes its engine's, which is what auth stores.
    """
    connector_id, method = load_datasource_capabilities().cloud_target(
        (model.connector_id or "").strip().lower(), (model.method or "").strip()
    )
    if connector_id not in SUPPORTED_METHODS or method != SUPPORTED_METHODS[connector_id]:
        raise InvalidDatasourceInput("this connector method is not supported for cloud connections")

    if model.input_mode == "dsn":
        supplied = [name for name in _STRUCTURED_ATTRIBUTES if getattr(model, name) is not None]
        if supplied:
            raise InvalidDatasourceInput("a connection string cannot be combined with individual fields")
        fields = parse_datasource_dsn(model.dsn or "", connector_id)
        tls = fields.get("tls")
    else:
        if model.dsn is not None:
            raise InvalidDatasourceInput("a connection string requires input_mode=dsn")
        fields = {name: getattr(model, name) for name in _STRUCTURED_FIELDS}
        tls = model.tls

    database = str(fields.get("database") or "").strip()
    username = str(fields.get("username") or "").strip()
    password = fields.get("password") or ""
    if not database or not username or not password:
        raise InvalidDatasourceInput("database, username and password are required")

    name = model.name.strip()
    if not name:
        raise InvalidDatasourceInput("name is required")

    payload = {
        "connector_id": connector_id,
        "method": method,
        "name": name,
        "host": _canonical_host(fields.get("host")),
        "port": _canonical_port(fields.get("port"), connector_id),
        "database": database,
        "schema": _canonical_schema(model.db_schema, connector_id),
        "username": username,
        "password": password,
        "tls": _canonical_tls(tls),
    }
    # Sent only when given: auth refuses the budget while datasource sharing is off.
    for budget in ("max_concurrent", "max_per_minute"):
        if getattr(model, budget) is not None:
            payload[budget] = getattr(model, budget)
    return payload
