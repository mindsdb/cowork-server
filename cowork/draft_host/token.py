"""Signed draft-preview tokens.

One wire format for draft and published-artifact tokens (the published one
lives in mindshub_services ``content_token.py``)::

    v1.<payload>.<sig>

``payload`` is base64url without padding of the claims as
``json.dumps(claims, separators=(",", ":"), sort_keys=True)``; ``sig`` is
base64url without padding of HMAC-SHA256(secret, the ASCII string
``v1.<payload>``). Keys are a ``{kid: secret}`` map: the active kid signs, and
verification picks the key named by the token's own ``kid`` claim, so two keys
can be live during a rotation.

Only cowork-server issues and checks these. The Cloudflare worker in front of
the draft host never holds the key.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import time

DRAFT_PURPOSE = "draft"
DRAFT_TTL_SECONDS = 1800
#: A generated video clip's content (ENG-6075): one user's one inference job,
#: streamed by the draft host for a ``<video>`` that can't send a bearer.
#: Shorter than a draft's: the player asks for a new link when it lapses.
CLIP_PURPOSE = "video-clip"
CLIP_TTL_SECONDS = 600

_VERSION = "v1"
_MAX_TOKEN_LENGTH = 4096
_IDENTITY_CLAIMS = ("sub", "org", "proj", "art")
_CLIP_IDENTITY_CLAIMS = ("sub", "org", "vid")


class DraftTokenError(ValueError):
    """A token that must be treated as absent. ``reason`` is safe to log."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64decode(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _signature(secret: str, signing_input: str) -> str:
    digest = hmac.new(secret.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256)
    return _b64encode(digest.digest())


def issue_draft_token(
    *,
    env: str,
    sub: str,
    org: str,
    proj: str,
    art: str,
    keys: dict[str, str],
    kid: str,
    now: int | None = None,
) -> str:
    """Sign a token for one user's view of one draft, valid for 30 minutes."""
    return _issue(
        {"p": DRAFT_PURPOSE, "env": env, "sub": sub, "org": org, "proj": proj, "art": art},
        ttl=DRAFT_TTL_SECONDS, keys=keys, kid=kid, now=now,
    )


def issue_clip_token(
    *, env: str, sub: str, org: str, vid: str, keys: dict[str, str], kid: str, now: int | None = None,
) -> str:
    """Sign a token for one user's view of one generated clip, valid for 10 minutes.
    Same keys and wire format as a draft token; its own purpose, so neither is
    accepted for the other."""
    return _issue(
        {"p": CLIP_PURPOSE, "env": env, "sub": sub, "org": org, "vid": vid},
        ttl=CLIP_TTL_SECONDS, keys=keys, kid=kid, now=now,
    )


def _issue(claims: dict, *, ttl: int, keys: dict[str, str], kid: str, now: int | None) -> str:
    secret = keys.get(kid)
    if not secret:
        raise DraftTokenError("kid")
    issued_at = int(time.time()) if now is None else int(now)
    claims = {**claims, "exp": issued_at + ttl, "kid": kid}
    payload = _b64encode(json.dumps(claims, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    signing_input = f"{_VERSION}.{payload}"
    return f"{signing_input}.{_signature(secret, signing_input)}"


def verify_draft_token(
    token: str, *, env: str, keys: dict[str, str], now: int | None = None
) -> dict:
    """Return the claims of a valid draft token for ``env``, else raise.

    Checks, in order: shape, the key named by ``kid``, the signature, the
    purpose, the environment, the expiry and the identity claims.
    """
    return _verify(token, env=env, keys=keys, now=now, purpose=DRAFT_PURPOSE, identity=_IDENTITY_CLAIMS)


def verify_clip_token(token: str, *, env: str, keys: dict[str, str], now: int | None = None) -> dict:
    """``verify_draft_token`` for a clip token (``issue_clip_token``)."""
    return _verify(token, env=env, keys=keys, now=now, purpose=CLIP_PURPOSE, identity=_CLIP_IDENTITY_CLAIMS)


def _verify(
    token: str, *, env: str, keys: dict[str, str], now: int | None, purpose: str, identity: tuple[str, ...],
) -> dict:
    if not isinstance(token, str) or not token or len(token) > _MAX_TOKEN_LENGTH:
        raise DraftTokenError("malformed")
    parts = token.split(".")
    if len(parts) != 3 or parts[0] != _VERSION or not parts[1] or not parts[2]:
        raise DraftTokenError("malformed")
    try:
        claims = json.loads(_b64decode(parts[1]))
    except (binascii.Error, UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise DraftTokenError("malformed") from exc
    if not isinstance(claims, dict):
        raise DraftTokenError("malformed")
    kid = claims.get("kid")
    secret = keys.get(kid) if isinstance(kid, str) else None
    if not secret:
        raise DraftTokenError("kid")
    expected = _signature(secret, f"{parts[0]}.{parts[1]}")
    if not hmac.compare_digest(expected.encode("ascii"), parts[2].encode("utf-8")):
        raise DraftTokenError("signature")
    if claims.get("p") != purpose:
        raise DraftTokenError("purpose")
    if claims.get("env") != env:
        raise DraftTokenError("env")
    exp = claims.get("exp")
    current = int(time.time()) if now is None else int(now)
    if isinstance(exp, bool) or not isinstance(exp, int) or exp <= current:
        raise DraftTokenError("expired")
    for name in identity:
        value = claims.get(name)
        if not isinstance(value, str) or not value:
            raise DraftTokenError("malformed")
    return claims
