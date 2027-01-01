"""Decode an ask ID transported as one URL path segment."""

import base64
import binascii
import re


def decode_ask_id(segment: str, encoding: str | None) -> str | None:
    if encoding is None:
        return segment
    if encoding != "base64url" or not re.fullmatch(r"~[A-Za-z0-9_-]+", segment):
        return None
    payload = segment[1:]
    try:
        raw = base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
        if base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=") != payload:
            return None
        return raw.decode("utf-8")
    except (binascii.Error, UnicodeDecodeError):
        return None
