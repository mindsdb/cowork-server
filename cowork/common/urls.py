"""The origin of a URL, for checks and logs that name the party a request goes to."""
from __future__ import annotations

from urllib.parse import urlsplit


def url_origin(url: object) -> str:
    """``scheme://host[:port]`` for ``url``, or ``""`` when it names no host.

    Parsing defeats a userinfo prefix, where ``https://api.mindshub.ai@evil.test``
    reads as host ``evil.test``, and the origin leaves out the userinfo, path,
    query and fragment, where a URL carries a password or a token. An IPv6
    host keeps its brackets, so ``[2001:db8::1]:8080`` and
    ``[2001:db8::1:8080]`` don't read as one origin.

    Answers ``""`` for anything it cannot parse, because callers hand it
    untrusted text and can't absorb an exception. Four shapes reach here that
    ``urlsplit`` will not take: a non-string, an unbalanced ``[``, a port that
    is not an integer in range, and a netloc that NFKC-normalizes into a
    delimiter. ``is_minds_host`` (cowork/services/providers.py) guards the
    same call for the same reason.
    """
    if not isinstance(url, str):
        return ""
    try:
        parts = urlsplit(url.strip())
        hostname = parts.hostname
        port = parts.port
    except ValueError:
        return ""
    if not hostname:
        return ""
    # `is not None`, not truthiness: port 0 names a different listener from a
    # URL that carries no port at all.
    suffix = f":{port}" if port is not None else ""
    # urlsplit drops an IPv6 literal's brackets.
    host = f"[{hostname}]" if ":" in hostname else hostname
    return f"{parts.scheme.lower()}://{host}{suffix}"
