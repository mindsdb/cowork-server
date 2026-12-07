"""Transport requirements for requests to the MindsHub publisher."""
from __future__ import annotations

import os

_OFF_VALUES = frozenset({"false", "0", "no", "off"})


class PublisherUnavailable(RuntimeError):
    """The publisher cannot run locally or the deployment lacks a publishing route."""


def minds_ssl_verify() -> bool:
    """Whether to verify TLS certificates, from `ANTON_MINDS_SSL_VERIFY`.

    Only an explicit off value disables verification: an empty or unknown
    value must not drop TLS checks on a request that carries a credential.
    """
    return os.environ.get("ANTON_MINDS_SSL_VERIFY", "").strip().lower() not in _OFF_VALUES


def publisher_request_ssl_verify() -> bool:
    """Check the installed desktop publisher's transport and return its TLS setting."""
    from cowork.app_secret import held_handoff

    if held_handoff() is not None:
        from anton import minds_client

        # This opener keeps authenticated requests on their origin. Older Anton
        # releases accept the same publisher API but use the default redirect handler.
        if not callable(getattr(minds_client, "open_same_origin_request", None)):
            raise PublisherUnavailable("Desktop publishing requires an updated Anton publisher.")
    return minds_ssl_verify()
