"""Signed capabilities for the desktop preview listener.

Same wire format as the draft host's tokens (``v1.<payload>.<sig>``, HMAC-SHA256
over ``v1.<payload>``), with a purpose of its own so neither kind is accepted
by the other's checker. The key lives only in this process: a capability works
until the server restarts, and carries no expiry because a srcdoc preview has
no way to renew the ``<base>`` it was built with.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import re
import secrets
from dataclasses import dataclass

PURPOSE = "desktop-preview"
REF_FIELDS: dict[str, tuple[str, ...]] = {
    "draft": ("proj", "art"),
    "revision": ("proj", "art", "rev"),
    "asset": ("token", "file", "page"),
    "project_asset": ("token", "file", "page"),
    "app": ("token", "label"),
}

_VERSION = "v1"
_MAX_TOKEN_LENGTH = 4096
_LABEL_LENGTH = 26
_LABEL = re.compile(r"[a-z2-7]{26}")


class CapabilityError(ValueError):
    """A capability that must be treated as absent. ``reason`` is safe to log."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Capability:
    label: str
    source: str
    ref: dict[str, str]


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _canonical(value: dict) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode("utf-8")


def _as_label(digest: bytes) -> str:
    return base64.b32encode(digest).decode("ascii").lower()[:_LABEL_LENGTH]


def app_label(folder: str) -> str:
    """The host label of the fullstack app in ``folder``. It outlives the
    process key, because the app's own browser storage belongs to its host. It
    is no secret and grants nothing: the capability does."""
    return _as_label(hashlib.sha256(b"preview-app\0" + folder.encode("utf-8", "surrogatepass")).digest())


def _checked_ref(source: object, ref: object) -> dict[str, str]:
    fields = REF_FIELDS.get(source) if isinstance(source, str) else None
    if fields is None or not isinstance(ref, dict) or set(ref) != set(fields):
        raise CapabilityError("malformed")
    if not all(isinstance(ref[name], str) for name in fields):
        raise CapabilityError("malformed")
    if not all(ref[name] for name in fields if name != "file"):
        raise CapabilityError("malformed")
    if source == "app" and _LABEL.fullmatch(ref["label"]) is None:
        raise CapabilityError("malformed")
    return {name: ref[name] for name in fields}


class CapabilityKeys:
    def __init__(self, secret: bytes | None = None) -> None:
        self._secret = secret if secret is not None else secrets.token_bytes(32)

    def _mac(self, message: bytes) -> bytes:
        return hmac.new(self._secret, message, hashlib.sha256).digest()

    def label_for(self, source: str, ref: dict[str, str]) -> str:
        """One DNS label per source: frames of one source share a host, and so
        a renderer process, while two sources never do. An app names its own
        (``app_label``)."""
        checked = _checked_ref(source, ref)
        if source == "app":
            return checked["label"]
        return _as_label(self._mac(b"label\0" + _canonical({"src": source, **checked})))

    def issue(self, source: str, ref: dict[str, str]) -> tuple[str, str]:
        checked = _checked_ref(source, ref)
        label = self.label_for(source, checked)
        claims = {"p": PURPOSE, "lbl": label, "src": source, "ref": checked}
        signing_input = f"{_VERSION}.{_b64encode(_canonical(claims))}"
        return label, f"{signing_input}.{_b64encode(self._mac(signing_input.encode('ascii')))}"

    def verify(self, token: str) -> Capability:
        if not isinstance(token, str) or not token or len(token) > _MAX_TOKEN_LENGTH or not token.isascii():
            raise CapabilityError("malformed")
        parts = token.split(".")
        if len(parts) != 3 or parts[0] != _VERSION or not parts[1] or not parts[2]:
            raise CapabilityError("malformed")
        expected = _b64encode(self._mac(f"{parts[0]}.{parts[1]}".encode("ascii")))
        if not hmac.compare_digest(expected.encode("ascii"), parts[2].encode("ascii")):
            raise CapabilityError("signature")
        try:
            claims = json.loads(_b64decode(parts[1]))
        except (binascii.Error, UnicodeDecodeError, ValueError, RecursionError) as exc:
            raise CapabilityError("malformed") from exc
        if not isinstance(claims, dict) or claims.get("p") != PURPOSE:
            raise CapabilityError("purpose")
        source = claims.get("src")
        ref = _checked_ref(source, claims.get("ref"))
        label = claims.get("lbl")
        if not isinstance(label, str) or label != self.label_for(source, ref):
            raise CapabilityError("malformed")
        return Capability(label=label, source=source, ref=ref)
