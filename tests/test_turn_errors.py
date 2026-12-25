"""User-facing turn-error handling (ported from cowork PR #156).

When a turn dies on a cryptic provider 400 — most notably an image
arriving as an OpenAI-style ``image_url`` block instead of Anthropic's
``image`` block — the handler must surface a clean ``response.failed``
event (streaming) / 400 (non-streaming) with curated copy, while any
unmapped failure stays generic so provider internals never leak.

These tests pin the detection/mapping policy and the handler emission on
both the streaming and non-streaming paths.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
from contextlib import contextmanager
from types import ModuleType
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from anton.core.llm.provider import ProviderAuthError
from fastapi import HTTPException

from cowork.handlers import turn_errors as te
from cowork.handlers.responses import ResponsesHandler

# ── Detection / mapping policy ────────────────────────────────────

def test_detects_anthropic_image_url_rejection():
    exc = Exception(
        "Input tag 'image_url' found using 'type' does not match "
        "any of the expected tags: 'image'"
    )
    assert te.is_image_format_error(exc) is True


def test_detects_unsupported_image_phrasing():
    assert te.is_image_format_error(Exception("Unsupported image media type")) is True


def test_ignores_unrelated_errors():
    assert te.is_image_format_error(Exception("Internal server error")) is False
    # A tool_use 400 must NOT be misread as an image failure.
    assert te.is_image_format_error(
        Exception("tool_use ids were found without tool_result blocks")
    ) is False


def test_maps_image_error_to_curated_copy():
    result = te.friendly_turn_error(
        Exception("'image_url' does not match expected tags: 'image'")
    )
    assert result is not None
    code, message = result
    assert code == "image_format"
    assert "PNG or JPEG" in message


def test_returns_none_for_unmapped_error():
    assert te.friendly_turn_error(Exception("boom")) is None


# ── content-shaped rejections (ENG-1992) ──────────────────────────────

def test_detects_content_validation_via_anton_type():
    from anton.core.llm.provider import ContentValidationError

    assert te.is_content_validation_error(ContentValidationError("boom")) is True


def test_detects_openai_responses_dialect():
    # The exact phrasing from the live ENG-1992 incident.
    exc = Exception(
        "Invalid value: 'image'. Supported values are: 'input_text', "
        "'input_image', 'input_audio', 'output_text', 'refusal', "
        "'input_file', 'computer_screenshot', 'summary_text', and "
        "'encrypted_content'."
    )
    assert te.is_content_validation_error(exc) is True


def test_detects_anthropic_dialect_via_content_validation():
    # This is also the earlier, narrower is_image_format_error case — a
    # content-shape error can trigger both detectors; friendly_turn_error's
    # ordering decides which code wins (see below).
    exc = Exception(
        "Input tag 'image_url' found using 'type' does not match "
        "any of the expected tags: 'image'"
    )
    assert te.is_content_validation_error(exc) is True


def test_content_validation_ignores_unrelated_errors():
    assert te.is_content_validation_error(Exception("Internal server error")) is False
    assert te.is_content_validation_error(
        Exception("tool_use ids were found without tool_result blocks")
    ) is False


def test_maps_content_validation_error_to_curated_copy():
    result = te.friendly_turn_error(
        Exception("Invalid value: 'image'. Supported values are: 'input_text', 'input_image'")
    )
    assert result is not None
    code, message = result
    assert code == te.CONTENT_RECOVERY_CODE
    assert "fixed it automatically" in message
    # And NOT the old "re-upload as PNG/JPEG" copy — that advice is wrong
    # here; the failure isn't anything wrong with the image itself.
    assert "PNG" not in message


def test_content_validation_wins_over_image_format_for_the_full_anthropic_phrasing():
    # The REAL Anthropic dialect matches both detectors; content_recovery
    # must win, because that path actually repairs the conversation —
    # image_format's docstring says it explicitly can't.
    result = te.friendly_turn_error(
        Exception(
            "Input tag 'image_url' found using 'type' does not match "
            "any of the expected tags: 'image'"
        )
    )
    assert result is not None
    code, _ = result
    assert code == te.CONTENT_RECOVERY_CODE


def test_remote_content_validation_error_maps_to_curated_copy():
    code, message = te.remote_turn_error("ContentValidationError: some provider detail")
    assert code == te.CONTENT_RECOVERY_CODE
    assert message == te.CONTENT_RECOVERY_USER_MESSAGE


# ── ENG-2689: too-large is its own card, and still repairs the conversation ──


# anton's REAL types, deliberately. Production's object is anton's
# `ContentTooLargeError`, a subclass of `ContentValidationError`, and that is
# the whole point: BOTH detectors match it, so only their ORDER decides the
# card. A hand-rolled stand-in would satisfy neither detector's isinstance
# check and these tests would pass without the ordering ever being exercised.
from anton.core.llm.provider import ContentTooLargeError
from anton.core.llm.provider import ContentValidationError as _AntonContentValidationError


_RESIZE_COPY = (
    "An image in this conversation is too large for the model to accept. The "
    "provider said: The image you provided requires 32400 patches after "
    "processing, exceeding the limit of 30000. Please resize the image and "
    "try again. That image will be removed automatically so the conversation "
    "can continue."
)


def test_the_too_large_fixture_is_also_matched_by_the_broader_detector():
    """Guards the two tests below from passing for the wrong reason. If this
    ever fails, the fixture stopped being a ContentValidationError and the
    ordering assertions became vacuous."""
    exc = ContentTooLargeError(_RESIZE_COPY)
    assert te.is_content_validation_error(exc)
    assert te.is_content_too_large_error(exc)


def test_too_large_wins_over_the_content_recovery_detector():
    """The ranking that matters. anton's too-large type SUBCLASSES the
    content-validation one, so the broader detector matches it too — checked
    in the wrong order, a user whose image is too big is told the problem was
    already fixed and they can keep going, which is false."""
    result = te.friendly_turn_error(ContentTooLargeError(_RESIZE_COPY))
    assert result is not None
    code, message = result
    assert code == te.CONTENT_TOO_LARGE_CODE
    assert message != te.CONTENT_RECOVERY_USER_MESSAGE


def test_too_large_keeps_the_providers_resize_instruction():
    """The sentence the user needed. This module normally replaces anton's
    message with curated copy; here anton's is the more specific of the two
    because it carries the provider's own remedy."""
    _, message = te.friendly_turn_error(ContentTooLargeError(_RESIZE_COPY))
    assert "resize the image" in message.lower()
    assert "temporarily unavailable" not in message.lower()


def test_a_plain_content_validation_error_keeps_its_own_card():
    """The ENG-1992 behaviour must not move: that failure IS already fixed
    server-side, and telling the user to attach a smaller image would be
    nonsense advice for a serialization mismatch."""
    result = te.friendly_turn_error(
        _AntonContentValidationError("bad image block")
    )
    assert result is not None
    code, message = result
    assert code == te.CONTENT_RECOVERY_CODE
    assert message == te.CONTENT_RECOVERY_USER_MESSAGE


def test_remote_too_large_maps_to_its_own_code_and_passes_the_message():
    """The hosted/pod path. Only the scrubbed "<Type>: <message>" string
    crosses that wire, so the class name is the entire discriminator — which
    is why anton raises a distinct subclass rather than varying a `code` the
    wire does not carry."""
    code, message = te.remote_turn_error(f"ContentTooLargeError: {_RESIZE_COPY}")
    assert code == te.CONTENT_TOO_LARGE_CODE
    assert "resize the image" in message.lower()


@pytest.mark.parametrize("param,value,allowed", [
    ("reasoning_effort", "ultra", "'low', 'medium', 'high'"),
    ("tool_choice", "always", "'none', 'auto', 'required'"),
    ("service_tier", "turbo", "'auto', 'default', 'flex'"),
])
def test_an_unrelated_enum_error_is_not_a_content_rejection(param, value, allowed):
    """The destructive false positive (review of ENG-2689). These phrases are
    generic enum-validation prose, and answering them with a content rejection
    makes the caller strip EVERY image from the conversation and tell the user
    it fixed things — while the real configuration error goes unmentioned.

    Verified as a live defect before the guard: a `reasoning_effort` typo
    returned `content_recovery` from this very function.
    """
    exc = Exception(
        "Error code: 400 - {'error': {'message': \"Invalid value: '%s'. "
        "Supported values are: %s.\", 'param': '%s'}}" % (value, allowed, param)
    )
    assert not te.is_content_validation_error(exc)
    assert not te.is_content_too_large_error(exc)
    assert te.friendly_turn_error(exc) is None


def test_a_param_that_legitimately_takes_image_is_not_a_content_rejection():
    """Found by adversarially reviewing the first version of this guard, not by
    the reviewer. `modalities` legitimately accepts the value 'image', so
    "Supported values are: 'image', 'audio'" names a content-block token while
    having nothing to do with content — and the corroboration rule as first
    written still sent it down the path that deletes every image in the
    conversation. A param the provider named is decisive when recoverable."""
    exc = Exception(
        "Error code: 400 - {'error': {'message': \"Invalid value: 'text'. "
        "Supported values are: 'image', 'audio'.\", 'param': 'modalities'}}"
    )
    assert not te.is_content_validation_error(exc)
    assert te.friendly_turn_error(exc) is None


def test_the_real_shape_dialects_still_qualify():
    """The guard must not be so tight it kills ENG-1992. Both live dialects
    name a content-block type, which is exactly the corroboration required."""
    openai_dialect = Exception(
        "Invalid value: 'image'. Supported values are: 'input_text', "
        "'input_image', 'input_file'."
    )
    anthropic_dialect = Exception(
        "Input tag 'image_url' found using 'type' does not match any of the "
        "expected tags: 'image'"
    )
    for exc in (openai_dialect, anthropic_dialect):
        assert te.is_content_validation_error(exc)
        assert te.friendly_turn_error(exc)[0] == te.CONTENT_RECOVERY_CODE


def test_every_repair_guard_consults_the_shared_set():
    """The two tests above cover the local streaming and non-streaming sites
    behaviourally. The remote site (`_produce_remote`) needs staged files, a
    saved question, seeded history, an artifact snapshot and a memory read
    before it reaches its guard. Mocking all of that would produce a test that
    passes for reasons unrelated to the guard, which is the failure mode this
    whole exercise is about. So that third site is pinned structurally
    instead, in the same style as `test_no_return_emits_a_literal_code` below.

    This is the exact mutation that went undetected: replacing the three guards
    with `code == "content_recovery"` while leaving `CONTENT_REPAIR_CODES`
    defined kept 191 checked-in tests green with ENG-2689's next-turn repair
    gone. Asserting set membership proved a property of a constant; nothing
    proved a handler consulted it.
    """
    import ast
    import inspect

    from cowork.handlers import responses as responses_mod

    tree = ast.parse(inspect.getsource(responses_mod))
    parent = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node

    calls = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "repair_image_content"
    ]
    assert len(calls) == 3, f"expected 3 repair sites, found {len(calls)}"

    banned = {te.CONTENT_RECOVERY_CODE, te.CONTENT_TOO_LARGE_CODE}
    for call in calls:
        # Nearest enclosing `if`, walking up — `ast.walk` alone double-counts,
        # since the guard's own body contains further `if`s.
        node, guard = call, None
        while node in parent:
            node = parent[node]
            if isinstance(node, ast.If):
                guard = node
                break
        assert guard is not None, "a repair call is not behind any guard at all"

        names = {n.id for n in ast.walk(guard.test) if isinstance(n, ast.Name)}
        assert "CONTENT_REPAIR_CODES" in names, (
            "a repair site does not consult CONTENT_REPAIR_CODES, so it handles "
            "only one of the two permanent-content families"
        )
        literals = {
            n.value for n in ast.walk(guard.test)
            if isinstance(n, ast.Constant) and isinstance(n.value, str)
        }
        assert not (literals & banned), (
            "a repair site compares `code` to a bare code literal; that is how "
            "one family silently stops being repaired"
        )


def test_response_failed_sse_shape():
    frame = te.response_failed_sse("oops", "image_format")
    assert frame.startswith("event: response.failed\ndata: ")
    assert frame.endswith("\n\n")
    payload = json.loads(frame.split("data: ", 1)[1].strip())
    assert payload == {"type": "response.failed", "code": "image_format", "error": "oops"}


# ── Handler emission ──────────────────────────────────────────────

def _handler_with_raising_formatter(exc: Exception) -> ResponsesHandler:
    """A ResponsesHandler whose formatter yields one frame then raises —
    built without __init__ so no DB/harness setup is needed."""
    handler = object.__new__(ResponsesHandler)
    handler.schedule_id = None
    handler.principal = None  # __init__ bypassed; local-mode producer scope

    async def _formatter(stream, model, event_sink, **_kwargs):
        yield "event: response.created\ndata: {}\n\n"
        raise exc

    async def _stream_response(
        *, conversation, input, model=None, reasoning_effort=None, disabled_connections=None,
        trace_tags=None, trace_metadata=None, tool_messages=False, model_wait=None, interactive=True, ui_locale=None, schedule_id=None, docs=False, zdr=None, brand=None,
    ):
        if False:
            yield

    class _Harness:
        id = "anton"
        formatter = staticmethod(_formatter)
        stream_response = staticmethod(_stream_response)

    handler.harness = _Harness()
    return handler


async def _collect_produce_sse(handler: ResponsesHandler) -> list[str]:
    """Drive the streaming (_produce) error path and collect SSE frames."""
    from unittest.mock import MagicMock, patch

    frames: list[str] = []

    class _Buffer:
        async def append(self, _kind, data):
            frames.append(data["sse"])

        async def close(self, _status):
            pass

    conv_id = uuid4()

    with (
        patch("cowork.handlers.responses.ConversationService") as conv_svc,
        patch("cowork.handlers.responses.get_harness", return_value=handler.harness),
    ):
        conv_svc.return_value.get_conversation.return_value = MagicMock()
        await handler._produce(
            conv_id=conv_id,
            harness_input=[{"type": "text", "text": "hi"}],
            original_content="hi",
            model="anton",
            disabled=None,
            harness_name="anton",
            harness_id="anton",
            buffer=_Buffer(),
        )

    return frames


async def test_stream_emits_friendly_failed_event_for_image_error():
    exc = Exception("Input tag 'image_url' ... does not match the expected tags: 'image'")
    frames = await _collect_produce_sse(_handler_with_raising_formatter(exc))
    # created frame still came through, then a clean failure — no raise.
    assert any("response.created" in f for f in frames)
    failed = [f for f in frames if "response.failed" in f]
    assert len(failed) == 1
    payload = json.loads(failed[0].split("data: ", 1)[1].strip())
    assert payload["code"] == "image_format"
    assert "PNG or JPEG" in payload["error"]


async def test_produce_pending_persist_failure_does_not_clear_all_pending():
    # ENG-1231 hardening (in-process _produce, mirror of the _produce_remote test):
    # if the pending user persist raises before its id is captured, this turn owns
    # no pending row — persist() must NOT fall back to clear_pending(conv, message_id=None),
    # which would clear a pending row stranded by an earlier crashed turn.
    from unittest.mock import MagicMock, patch

    handler = _handler_with_raising_formatter(Exception("unused — save fails first"))

    class _Buffer:
        async def append(self, _kind, data):
            pass

        async def close(self, _status):
            pass

    with (
        patch("cowork.handlers.responses.ConversationService") as conv_svc,
        patch("cowork.handlers.responses.get_harness", return_value=handler.harness),
    ):
        conv_svc.return_value.get_conversation.return_value = MagicMock()
        conv_svc.return_value.save_user_message.side_effect = RuntimeError("db down")
        await handler._produce(
            conv_id=uuid4(),
            harness_input=[{"type": "text", "text": "hi"}],
            original_content="hi",
            model="anton",
            disabled=None,
            harness_name="anton",
            harness_id="anton",
            buffer=_Buffer(),
        )
        # No row was persisted for this turn → clearing must not have run at all,
        # in particular never the clear-all (message_id=None) form.
        conv_svc.return_value.clear_pending.assert_not_called()


def test_a_full_pool_maps_to_server_busy():
    """A pool that freed no connection in time is not a provider failure: it
    gets its own code and a sentence that names the wait."""
    from sqlalchemy.exc import TimeoutError as PoolTimeoutError

    from cowork.db.units import DatabaseBusy

    busy = (te.SERVER_BUSY_CODE, "Cowork is busy. Try again in about 5 seconds.")
    assert te.friendly_turn_error(PoolTimeoutError("QueuePool limit of size 20 overflow 20 reached")) == busy
    assert te.friendly_turn_error(DatabaseBusy("no database unit slot freed within POOL_TIMEOUT")) == busy


async def test_stream_fails_a_turn_that_finds_the_pool_full_with_a_timed_retry():
    """Inside a stream a full pool is one response.failed frame, carrying the
    wait the way rate_limited does, so a card can gate its Retry on it."""
    from cowork.db.units import DatabaseBusy

    frames = await _collect_produce_sse(
        _handler_with_raising_formatter(DatabaseBusy("no database connection freed within POOL_TIMEOUT"))
    )

    failed = [f for f in frames if "response.failed" in f]
    assert len(failed) == 1
    payload = json.loads(failed[0].split("data: ", 1)[1].strip())
    assert payload["code"] == te.SERVER_BUSY_CODE
    assert payload["error"] == "Cowork is busy. Try again in about 5 seconds."
    assert payload["retry_after"] == 5
    assert payload["retry_at"].endswith("Z")


async def test_stream_redacts_generic_error():
    frames = await _collect_produce_sse(
        _handler_with_raising_formatter(Exception("psycopg2: password authentication failed for user 'admin'"))
    )
    failed = [f for f in frames if "response.failed" in f]
    assert len(failed) == 1
    payload = json.loads(failed[0].split("data: ", 1)[1].strip())
    assert payload["code"] == te.GENERIC_TURN_ERROR_CODE
    assert payload["error"] == te.GENERIC_TURN_ERROR_MESSAGE
    # The raw provider/internal detail must not leak.
    assert "password" not in failed[0]


def test_collect_raises_400_with_curated_message_for_image_error():
    handler = _handler_with_raising_formatter(
        Exception("'image_url' does not match the expected tags: 'image'")
    )
    with pytest.raises(HTTPException) as err:
        asyncio.run(handler._collect(stream=None, conversation_id=uuid4(), model="anton", original_content="hi"))
    assert err.value.status_code == 400
    # detail is the response.failed payload, not bare prose: the ladder's code
    # has to reach the caller or no card can be drawn from it.
    assert err.value.detail["type"] == "response.failed"
    assert err.value.detail["code"] == te.IMAGE_FORMAT_CODE
    assert "PNG or JPEG" in err.value.detail["error"]


@contextmanager
def _records_from(name: str, level: int = logging.WARNING):
    """Capture one logger's records through a handler on that logger itself.
    """
    captured: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record):
            captured.append(record)

    target = logging.getLogger(name)
    handler = _Capture(level)
    restore = (target.level, target.propagate)
    target.setLevel(level)
    target.propagate = False
    target.addHandler(handler)
    try:
        yield captured
    finally:
        target.removeHandler(handler)
        target.level, target.propagate = restore


def test_collect_puts_the_same_id_on_the_body_and_the_log_line():
    # The non-streaming arm is reached from handle() and from the scheduler, and
    # it failed with no id at all: the user got the generic message and the log
    # line named neither the turn nor a reference to quote.
    handler = _handler_with_raising_formatter(Exception("kaboom"))
    conversation_id = uuid4()
    with _records_from("cowork.handlers.responses") as records:
        with pytest.raises(HTTPException) as err:
            asyncio.run(handler._collect(
                stream=None, conversation_id=conversation_id, model="anton", original_content="hi",
            ))

    request_id = err.value.detail["request_id"]
    UUID(request_id)
    deployed = [r for r in records if r.levelno >= logging.WARNING]
    assert deployed
    assert all(getattr(r, "request_id", None) == request_id for r in deployed)
    # The conversation travels beside the id, so a database error's sanitized
    # line still names it.
    [failed] = [r for r in deployed if r.getMessage() == "[responses] turn failed"]
    assert failed.conversation_id == str(conversation_id)


def test_collect_raises_500_generic_for_unmapped_error():
    handler = _handler_with_raising_formatter(Exception("kaboom: secret-token-xyz"))
    with pytest.raises(HTTPException) as err:
        asyncio.run(handler._collect(stream=None, conversation_id=uuid4(), model="anton", original_content="hi"))
    assert err.value.status_code == 500
    assert err.value.detail["code"] == te.GENERIC_TURN_ERROR_CODE
    assert err.value.detail["error"] == te.GENERIC_TURN_ERROR_MESSAGE
    # Targets the message, not the mapping: `not in` on a dict tests keys and
    # would pass vacuously, retiring the leak guard without failing.
    assert "secret-token" not in err.value.detail["error"]


# ── Conversation repair on content validation error (ENG-1992) ────

# Both permanent-content families, because they enter through different
# detectors and only the repair GUARD is shared. Before ENG-2689 these tests
# only ever drove the shape family, so reverting all three handler guards to
# `code == "content_recovery"` left 191 checked-in tests green with the
# oversized-image repair gone entirely (review of ENG-2689).
_REPAIR_FAMILIES = [
    pytest.param(
        lambda: Exception(
            "Invalid value: 'image'. Supported values are: 'input_text', 'input_image'"
        ),
        id="shape",
    ),
    pytest.param(lambda: ContentTooLargeError(_RESIZE_COPY), id="too_large"),
]


@pytest.mark.parametrize("make_exc", _REPAIR_FAMILIES)
def test_stream_repairs_conversation_on_content_validation_error(make_exc):
    from unittest.mock import MagicMock, patch

    exc = make_exc()
    handler = _handler_with_raising_formatter(exc)

    class _Buffer:
        async def append(self, _kind, data):
            pass

        async def close(self, _status):
            pass

    conv_id = uuid4()
    with (
        patch("cowork.handlers.responses.ConversationService") as conv_svc,
        patch("cowork.handlers.responses.get_harness", return_value=handler.harness),
    ):
        conv_svc.return_value.get_conversation.return_value = MagicMock()
        conv_svc.return_value.repair_image_content.return_value = [uuid4()]
        asyncio.run(handler._produce(
            conv_id=conv_id,
            harness_input=[{"type": "text", "text": "hi"}],
            original_content="hi",
            model="anton",
            disabled=None,
            harness_name="anton",
            harness_id="anton",
            buffer=_Buffer(),
        ))
        conv_svc.return_value.repair_image_content.assert_called_once_with(conv_id)


def test_stream_does_not_repair_conversation_for_unrelated_errors():
    from unittest.mock import MagicMock, patch

    handler = _handler_with_raising_formatter(Exception("boom, totally unrelated"))

    class _Buffer:
        async def append(self, _kind, data):
            pass

        async def close(self, _status):
            pass

    conv_id = uuid4()
    with (
        patch("cowork.handlers.responses.ConversationService") as conv_svc,
        patch("cowork.handlers.responses.get_harness", return_value=handler.harness),
    ):
        conv_svc.return_value.get_conversation.return_value = MagicMock()
        asyncio.run(handler._produce(
            conv_id=conv_id,
            harness_input=[{"type": "text", "text": "hi"}],
            original_content="hi",
            model="anton",
            disabled=None,
            harness_name="anton",
            harness_id="anton",
            buffer=_Buffer(),
        ))
        conv_svc.return_value.repair_image_content.assert_not_called()


@pytest.mark.parametrize("make_exc", _REPAIR_FAMILIES)
def test_collect_repairs_conversation_on_content_validation_error(make_exc):
    from unittest.mock import patch

    from cowork.db.scoped import LOCAL_SCOPE

    exc = make_exc()
    handler = _handler_with_raising_formatter(exc)
    handler.scope = LOCAL_SCOPE  # __init__ bypassed; _collect's repair unit needs this
    conv_id = uuid4()

    with patch("cowork.handlers.responses.ConversationService") as conv_svc:
        conv_svc.return_value.repair_image_content.return_value = [uuid4()]
        with pytest.raises(HTTPException) as err:
            asyncio.run(handler._collect(stream=None, conversation_id=conv_id, model="anton", original_content="hi"))
        assert err.value.status_code == 400
        assert err.value.detail["code"] in te.CONTENT_REPAIR_CODES
        conv_svc.return_value.repair_image_content.assert_called_once_with(conv_id)


# ── Token-limit (quota) detection / mapping ───────────────────────
#
# When an account's included-token allowance is spent, anton raises
# TokenLimitExceeded mid-turn. Before this was mapped, the exception
# aborted the SSE generator with no terminal event — the connection just
# closed and the renderer's spinner stopped, reading as "Anton is dead".
# These tests pin that a quota failure now surfaces curated copy on both
# paths instead.

# The stable 429 message anton builds for this case. Used to exercise the
# type-independent fallback path (no anton import needed).
_TOKEN_LIMIT_MESSAGE = (
    "Server returned 429 — Monthly limit exceeded for tokens: 5000000/5000000 "
    "Visit https://console.mindshub.ai to upgrade or to top up your tokens."
)


def test_detects_token_limit_via_anton_type():
    provider = pytest.importorskip("anton.core.llm.provider")
    assert te.is_token_limit_error(provider.TokenLimitExceeded(_TOKEN_LIMIT_MESSAGE)) is True


def test_detects_token_limit_via_message_fallback():
    # Even when the anton type isn't importable, the 429 message is stable
    # enough to recognise so the quota case never falls through to generic.
    assert te.is_token_limit_error(Exception(_TOKEN_LIMIT_MESSAGE)) is True


def test_token_limit_requires_both_signals():
    # A bare 429 (rate limit, not quota) or the tokens phrase on its own
    # must NOT be misread as an exhausted allowance.
    assert te.is_token_limit_error(Exception("Server returned 429 — too many requests")) is False
    assert te.is_token_limit_error(Exception("Monthly limit exceeded for tokens")) is False


def test_maps_token_limit_to_curated_copy():
    result = te.friendly_turn_error(Exception(_TOKEN_LIMIT_MESSAGE))
    assert result is not None
    code, message = result
    assert code == te.TOKEN_LIMIT_CODE
    assert message == te.TOKEN_LIMIT_USER_MESSAGE
    # Raw provider usage figures must not leak into the user copy.
    assert "5000000" not in message


def test_token_limit_takes_precedence_over_generic():
    # A quota failure must map to curated copy, never the redacted generic.
    code, _ = te.friendly_turn_error(Exception(_TOKEN_LIMIT_MESSAGE))
    assert code != te.GENERIC_TURN_ERROR_CODE


async def test_stream_emits_friendly_failed_event_for_token_limit():
    frames = await _collect_produce_sse(_handler_with_raising_formatter(Exception(_TOKEN_LIMIT_MESSAGE)))
    # created frame still came through, then a clean quota failure — no raise.
    assert any("response.created" in f for f in frames)
    failed = [f for f in frames if "response.failed" in f]
    assert len(failed) == 1
    payload = json.loads(failed[0].split("data: ", 1)[1].strip())
    assert payload["code"] == te.TOKEN_LIMIT_CODE
    assert payload["error"] == te.TOKEN_LIMIT_USER_MESSAGE


def test_collect_raises_400_with_curated_message_for_token_limit():
    handler = _handler_with_raising_formatter(Exception(_TOKEN_LIMIT_MESSAGE))
    with pytest.raises(HTTPException) as err:
        asyncio.run(handler._collect(stream=None, conversation_id=uuid4(), model="anton", original_content="hi"))
    assert err.value.status_code == 400
    assert err.value.detail["code"] == te.TOKEN_LIMIT_CODE
    assert err.value.detail["error"] == te.TOKEN_LIMIT_USER_MESSAGE


# ── Provider auth (401) → provider_auth ──────────────────────────────


def test_detects_canonical_provider_auth_error():
    exc = ProviderAuthError("provider rejected the credential")
    assert te.is_auth_error(exc) is True


def test_legacy_auth_fallback_when_anton_lacks_typed_error(monkeypatch):
    monkeypatch.setitem(
        sys.modules, "anton.core.llm.provider", ModuleType("anton.core.llm.provider")
    )
    exc = ConnectionError(
        "Invalid API key — check your OpenAI API key configuration."
    )

    assert te.is_auth_error(exc) is True


@pytest.mark.parametrize(
    "message",
    [
        "Invalid API key — check your OpenAI API key configuration.",
        "Invalid API key — check your ANTHROPIC_API_KEY environment variable.",
    ],
)
def test_connection_error_auth_lookalikes_are_not_provider_auth(message):
    exc = ConnectionError(message)
    assert te.is_auth_error(exc) is False
    assert te.friendly_turn_error(exc) is None


def test_bare_401_not_flagged():
    # Tightened: a 401/"unauthorized" without anton's specific "Invalid API key"
    # copy is NOT a provider-auth error (avoids mislabeling e.g. a tool API 401).
    assert te.is_auth_error(Exception("Server returned 401 — Unauthorized")) is False
    assert te.is_auth_error(Exception("connection reset")) is False


def test_auth_error_maps_to_provider_auth_code():
    code, message = te.friendly_turn_error(
        ProviderAuthError("provider rejected the credential")
    )
    assert code == te.AUTH_ERROR_CODE == "provider_auth"
    assert "reconnect" in message.lower()


def test_token_limit_wins_over_auth_for_credit_case():
    # A 429 credit/quota case must stay token_limit, not be misread as auth.
    code, _ = te.friendly_turn_error(Exception(_TOKEN_LIMIT_MESSAGE))
    assert code == te.TOKEN_LIMIT_CODE


def test_auth_error_detail_is_provider_aware():
    # MindsHub → reconnect; BYOK → fix your own key in Settings (no "reconnect").
    minds = te.auth_error_detail("MindsHub", reconnectable=True)
    assert "reconnect" in minds.lower()
    byok = te.auth_error_detail("OpenAI", reconnectable=False)
    assert "reconnect" not in byok.lower()
    assert "OpenAI" in byok and "Settings" in byok


def test_response_failed_payload_carries_auth_fields():
    p = te.response_failed_payload("msg", te.AUTH_ERROR_CODE, reconnectable=True, provider_label="MindsHub")
    assert p["reconnectable"] is True and p["provider_label"] == "MindsHub"
    # Unrelated failures keep the original shape (no extra keys).
    assert "reconnectable" not in te.response_failed_payload("boom", "anton_error")


async def test_auth_reconnectable_keys_on_the_failing_role_not_planning():
    from unittest.mock import patch
    from cowork.common.settings.user_settings import Provider

    class _FakeSettings:
        resolved_planning_provider = Provider.MINDS_CLOUD
        resolved_coding_provider = Provider.ANTHROPIC
        resolved_router_provider = Provider.OPENAI

    exc = ProviderAuthError("provider rejected the credential")
    exc.role = "coding"
    with patch("cowork.handlers.responses.get_user_settings", return_value=_FakeSettings()) as settings:
        frames = await _collect_produce_sse(_handler_with_raising_formatter(exc))
    # The handler read the patched settings, so the provider fields below come from them.
    settings.assert_called_once_with()

    payload = json.loads(
        [f for f in frames if "response.failed" in f][0].split("data: ", 1)[1].strip()
    )
    assert payload["code"] == te.AUTH_ERROR_CODE
    assert payload["reconnectable"] is False
    assert payload["provider_label"] == Provider.ANTHROPIC.label


async def test_auth_reconnectable_uses_planning_role_in_a_mixed_config():
    from unittest.mock import patch

    from cowork.common.settings.user_settings import Provider

    class _MixedSettings:
        resolved_planning_provider = Provider.MINDS_CLOUD
        resolved_coding_provider = Provider.ANTHROPIC
        resolved_router_provider = Provider.OPENAI

    exc = ProviderAuthError("provider rejected the credential")
    exc.role = "planning"
    with patch(
        "cowork.handlers.responses.get_user_settings",
        return_value=_MixedSettings(),
    ) as settings:
        frames = await _collect_produce_sse(_handler_with_raising_formatter(exc))
    # The handler read the patched settings, so the provider fields below come from them.
    settings.assert_called_once_with()

    failed = next(f for f in frames if "response.failed" in f)
    payload = json.loads(failed.split("data: ", 1)[1].strip())
    assert payload["code"] == te.AUTH_ERROR_CODE
    assert payload["reconnectable"] is True
    assert payload["provider_label"] == Provider.MINDS_CLOUD.label


async def test_auth_without_a_role_does_not_name_a_provider_in_a_mixed_config():
    """An auth error can reach the handler without a role stamped on it.

    Defaulting to planning would show a MindsHub "Reconnect" card for a failure
    that may have been the BYOK Anthropic key, so an unattributable auth error
    keeps the generic copy and no provider fields.
    """
    from unittest.mock import patch
    from cowork.common.settings.user_settings import Provider

    class _MixedSettings:
        resolved_planning_provider = Provider.MINDS_CLOUD
        resolved_coding_provider = Provider.ANTHROPIC
        resolved_router_provider = Provider.OPENAI

    # role is never stamped: ProviderAuthError defaults it to None, and only
    # LLMClient's confirmation wrappers set it.
    exc = ProviderAuthError("provider rejected the credential")
    assert exc.role is None
    with patch("cowork.handlers.responses.get_user_settings", return_value=_MixedSettings()) as settings:
        frames = await _collect_produce_sse(_handler_with_raising_formatter(exc))
    # The handler read the patched settings, so the provider fields below come from them.
    settings.assert_called_once_with()

    payload = json.loads(
        [f for f in frames if "response.failed" in f][0].split("data: ", 1)[1].strip()
    )
    assert payload["code"] == te.AUTH_ERROR_CODE
    assert "reconnectable" not in payload
    assert "provider_label" not in payload


async def test_auth_without_a_role_still_names_an_unambiguous_provider():
    """Both required roles agree, so there is nothing to attribute wrongly."""
    from unittest.mock import patch
    from cowork.common.settings.user_settings import Provider

    class _MindsSettings:
        resolved_planning_provider = Provider.MINDS_CLOUD
        resolved_coding_provider = Provider.MINDS_CLOUD
        resolved_router_provider = Provider.OPENAI

    exc = ProviderAuthError("provider rejected the credential")
    with patch("cowork.handlers.responses.get_user_settings", return_value=_MindsSettings()) as settings:
        frames = await _collect_produce_sse(_handler_with_raising_formatter(exc))
    # The handler read the patched settings, so the provider fields below come from them.
    settings.assert_called_once_with()

    payload = json.loads(
        [f for f in frames if "response.failed" in f][0].split("data: ", 1)[1].strip()
    )
    assert payload["code"] == te.AUTH_ERROR_CODE
    assert payload["reconnectable"] is True
    assert payload["provider_label"] == Provider.MINDS_CLOUD.label


# ── Model-403 (model_access_denied / model_disabled), legacy back-compat ─
#
# Only pre-wallet gateway/anton versions emit these structured codes (a
# plan/tier exclusion or an admin kill switch); the current gateway denies a
# wallet-locked model as 402 wallet_empty instead. The branch is kept so a
# version-skewed deployment still gets curated copy rather than the generic
# "Server returned 403" prose. Detection is typed-or-duck-typed on the
# code/model attributes — the venv's anton may predate the class (version
# skew), which is exactly what the duck path covers. NO string matching: a
# message merely mentioning "model_disabled" must never trigger the card.


class _FakeModelErr(ConnectionError):
    """Duck-typed stand-in for anton's ModelUnavailableError."""

    def __init__(self, message, code, model):
        super().__init__(message)
        self.code = code
        self.model = model


_PLAN_MSG = (
    "The model 'sonnet' isn't included in your current MindsHub plan. "
    "Visit https://console.mindshub.ai to upgrade, or switch models in Settings."
)


def test_model_unavailable_detected_via_duck_typing():
    info = te.model_unavailable_info(_FakeModelErr(_PLAN_MSG, "model_access_denied", "sonnet"))
    assert info == ("model_access_denied", "sonnet")
    info = te.model_unavailable_info(_FakeModelErr("x", "model_disabled", "opus"))
    assert info == ("model_disabled", "opus")


def test_model_unavailable_requires_the_structured_code():
    # Unknown code attr, non-string code, or a message that merely mentions
    # the code → not a model-403.
    assert te.model_unavailable_info(_FakeModelErr("x", "other_code", "sonnet")) is None
    assert te.model_unavailable_info(_FakeModelErr("x", 403, "sonnet")) is None
    assert te.model_unavailable_info(Exception("error code model_disabled happened")) is None
    assert te.model_unavailable_info(ConnectionError("Server returned 403")) is None


def test_model_unavailable_maps_code_and_passes_message_through():
    # anton's message is already curated user copy — surfaced verbatim.
    code, message = te.friendly_turn_error(_FakeModelErr(_PLAN_MSG, "model_access_denied", "sonnet"))
    assert code == te.MODEL_ACCESS_DENIED_CODE == "model_access_denied"
    assert message == _PLAN_MSG


def test_model_unavailable_empty_message_gets_fallback_copy():
    code, message = te.friendly_turn_error(_FakeModelErr("", "model_disabled", "sonnet"))
    assert code == te.MODEL_DISABLED_CODE
    assert message == te.MODEL_UNAVAILABLE_FALLBACK_MESSAGE


def test_token_limit_wins_over_model_403():
    # A quota failure carrying a model-ish code attr must stay token_limit.
    exc = _FakeModelErr(_TOKEN_LIMIT_MESSAGE, "model_disabled", "sonnet")
    code, _ = te.friendly_turn_error(exc)
    assert code == te.TOKEN_LIMIT_CODE


def test_auth_error_not_shadowed_by_model_mapping():
    exc = ProviderAuthError("provider rejected the credential")
    code, _ = te.friendly_turn_error(exc)
    assert code == te.AUTH_ERROR_CODE


def test_response_failed_payload_carries_model_field():
    p = te.response_failed_payload(
        "msg", te.MODEL_ACCESS_DENIED_CODE, model="sonnet", provider_label="MindsHub"
    )
    assert p["model"] == "sonnet" and p["provider_label"] == "MindsHub"
    # Unrelated failures keep the original shape (no extra keys).
    assert "model" not in te.response_failed_payload("boom", "anton_error")


async def test_stream_emits_model_unavailable_with_extras():
    exc = _FakeModelErr(_PLAN_MSG, "model_access_denied", "sonnet")
    frames = await _collect_produce_sse(_handler_with_raising_formatter(exc))
    failed = [f for f in frames if "response.failed" in f]
    assert len(failed) == 1
    payload = json.loads(failed[0].split("data: ", 1)[1].strip())
    assert payload["code"] == "model_access_denied"
    assert payload["error"] == _PLAN_MSG
    assert payload["model"] == "sonnet"
    # No provider_label on the model-403 path — the card doesn't render it and
    # it would name the wrong provider when the coding model was rejected.
    assert "provider_label" not in payload


def test_collect_raises_400_with_plan_message_for_model_403():
    handler = _handler_with_raising_formatter(
        _FakeModelErr(_PLAN_MSG, "model_access_denied", "sonnet")
    )
    with pytest.raises(HTTPException) as err:
        asyncio.run(handler._collect(stream=None, conversation_id=uuid4(), model="anton", original_content="hi"))
    assert err.value.status_code == 400
    assert err.value.detail["code"] == "model_access_denied"
    assert err.value.detail["error"] == _PLAN_MSG


# ── Wallet-model gateway mapping (402/429/404/503 + X-MindsHub-Reason) ─
#
# The inference gateway now denies calls with a precise HTTP status plus an
# X-MindsHub-Reason header (wallet_empty / included_allowance_exhausted /
# policy_unavailable / unknown_model). anton wraps the provider SDK's
# APIStatusError (which carries the status + response headers + request URL)
# in a ConnectionError via `raise ... from`, so the structured detail lives on
# the chained cause. These tests pin that we prefer the header, fall back to
# the bare status ONLY when the failing request went to the MindsHub gateway
# (a BYOK provider's own 402/429/503 must stay generic), and never mislabel a
# transient 503 as out-of-credits.


class _FakeHeaders(dict):
    """Case-insensitive .get(), like httpx.Headers."""

    def get(self, key, default=None):
        for k, v in self.items():
            if k.lower() == key.lower():
                return v
        return default


class _FakeResponse:
    def __init__(self, headers, url=None):
        self.headers = _FakeHeaders(headers or {})
        if url is not None:
            self.url = url


class _FakeAPIStatusError(Exception):
    """Stand-in for openai.APIStatusError — carries status_code + response."""

    def __init__(self, status_code, headers=None, message="upstream error", url=None):
        super().__init__(message)
        self.status_code = status_code
        self.response = _FakeResponse(headers, url=url)


def _minds_gateway_url() -> str:
    """A request URL on the host this install treats as the MindsHub gateway."""
    return f"https://{te._configured_minds_host()}/v1/chat/completions"


def _failure(status_code, reason=None, message="Server returned an upstream error", url=None):
    """The exception anton surfaces: a ConnectionError wrapping the SDK's
    APIStatusError (chained via `raise ... from`), carrying the HTTP status,
    any X-MindsHub-Reason header, and the request URL."""
    headers = {"X-MindsHub-Reason": reason} if reason else {}
    wrapped = ConnectionError(message)
    wrapped.__cause__ = _FakeAPIStatusError(status_code, headers, url=url)
    return wrapped


def _gateway_failure(status_code, reason=None, message="Server returned an upstream error"):
    """A failure whose request went to the configured MindsHub gateway."""
    return _failure(status_code, reason=reason, message=message, url=_minds_gateway_url())


def _byok_failure(status_code, message="Server returned an upstream error"):
    """A failure from the user's own provider (BYOK), not the gateway."""
    return _failure(status_code, message=message, url="https://api.openai.com/v1/chat/completions")


@pytest.mark.parametrize(
    ("status", "reason", "expected_code"),
    [
        (402, "wallet_empty", te.TOKEN_LIMIT_CODE),
        (429, "included_allowance_exhausted", te.ALLOWANCE_EXHAUSTED_CODE),
        (429, "window_allowance_exhausted", te.WINDOW_ALLOWANCE_EXHAUSTED_CODE),
        (403, "model_not_in_tier", te.MODEL_NOT_IN_TIER_CODE),
        (429, "free_air_daily_spend_fuse_exceeded", te.FREE_SERVING_PAUSED_CODE),
        (402, "budget_exceeded", te.BUDGET_EXCEEDED_CODE),
        (429, "rate_limited", te.RATE_LIMITED_CODE),
        (503, "policy_unavailable", te.POLICY_UNAVAILABLE_CODE),
        (404, "unknown_model", te.MODEL_NOT_FOUND_CODE),
    ],
)
def test_typed_auth_narrowing_preserves_gateway_reason_mapping(
    status, reason, expected_code
):
    code, _ = te.friendly_turn_error(_gateway_failure(status, reason=reason))
    assert code == expected_code


def test_http_error_context_walks_cause_chain():
    status, reason, host = te._http_error_context(_gateway_failure(402, reason="wallet_empty"))
    assert status == 402
    assert reason == "wallet_empty"
    assert host == te._configured_minds_host()


def test_plain_exception_has_no_http_context():
    assert te._http_error_context(Exception("boom")) == (None, None, None)


def test_status_and_host_come_from_the_reason_bearing_exception():
    # A chain where an earlier exception carries a different status: the
    # status/host reported must belong to the SAME exception as the header,
    # never a mix of chain entries.
    outer = ConnectionError("wrapper")
    outer.__cause__ = mid = _FakeAPIStatusError(500, url="https://api.openai.com/v1/x")
    mid.__cause__ = _FakeAPIStatusError(
        402, {"X-MindsHub-Reason": "wallet_empty"}, url=_minds_gateway_url()
    )
    status, reason, host = te._http_error_context(outer)
    assert (status, reason, host) == (402, "wallet_empty", te._configured_minds_host())


def test_reason_header_wallet_empty_maps_to_out_of_credits():
    code, message = te.friendly_turn_error(_gateway_failure(402, reason="wallet_empty"))
    assert code == te.TOKEN_LIMIT_CODE
    assert message == te.TOKEN_LIMIT_USER_MESSAGE


def test_spent_free_allowance_is_its_own_card_not_out_of_credits():
    # ENG-1537. These used to share the credits card, but they are different
    # situations: `access.py` only issues this reason for a model the Free tier
    # covers (`covered_by_tier` "free") on an org that has NEVER topped up, so
    # the user has not spent money — they used the free grant, which resets.
    # Telling them "you're out of credits" both misdescribes it and hides the
    # free way forward.
    code, message = te.friendly_turn_error(
        _gateway_failure(429, reason="included_allowance_exhausted")
    )
    assert code == te.ALLOWANCE_EXHAUSTED_CODE
    assert code != te.TOKEN_LIMIT_CODE
    assert message == te.ALLOWANCE_EXHAUSTED_USER_MESSAGE
    # Still an actionable path to keep working — ENG-1169's requirement holds
    # even though the code changed.
    assert "add credits" in message.lower()


def test_empty_wallet_keeps_the_out_of_credits_card():
    # The other half of the split must be untouched: a drained wallet really is
    # "out of credits" and keeps its existing card.
    code, message = te.friendly_turn_error(_gateway_failure(402, reason="wallet_empty"))
    assert code == te.TOKEN_LIMIT_CODE
    assert message == te.TOKEN_LIMIT_USER_MESSAGE


def test_gate_reset_at_is_read_off_the_chain():
    # The gate sends this on the allowance denial and NOT on a velocity one, so
    # the card can name when the grant refreshes instead of only asking for money.
    exc = _gateway_failure(429, reason="included_allowance_exhausted")
    exc.__cause__.response.headers["X-MindsHub-Reset-At"] = "2026-09-01T00:00:00Z"
    assert te.gate_reset_at(exc) == "2026-09-01T00:00:00Z"
    # Absent → the renderer falls back to its no-time copy; never invented here.
    assert te.gate_reset_at(_gateway_failure(429, reason="included_allowance_exhausted")) is None
    assert te.gate_reset_at(Exception("bare")) is None


def test_reset_at_rides_the_failed_payload_only_when_present():
    with_reset = te.response_failed_payload(
        "msg", te.ALLOWANCE_EXHAUSTED_CODE, reset_at="2026-09-01T00:00:00Z"
    )
    assert with_reset["reset_at"] == "2026-09-01T00:00:00Z"
    assert "reset_at" not in te.response_failed_payload("msg", te.TOKEN_LIMIT_CODE)


# ── The free-Air spend fuse is its own stop ─────────────────────────────────
#
# The gate trips `free_air_daily_spend_fuse_exceeded` (429) when the day's
# budget for serving free models is spent fleet-wide, and denies every org whose wallet
# cannot pay until the end of the UTC day. It must not read as out of credits,
# which misnames a stop the user did nothing to cause.

_FUSE_REASON = "free_air_daily_spend_fuse_exceeded"
_FUSE_RESET_AT = "2026-09-25T00:00:00Z"


def _fuse_via_body_code():
    """A gateway fuse denial whose X-MindsHub-Reason header was lost on the way.

    The body `code` still names the fuse, and the reset instant still rides its
    own X-MindsHub-Reset-At header.
    """
    exc = ConnectionError("Server returned 429")
    exc.__cause__ = inner = _FakeAPIStatusError(
        429, {"X-MindsHub-Reset-At": _FUSE_RESET_AT}, url=_minds_gateway_url()
    )
    inner.body = {"error": {"code": _FUSE_REASON, "message": "Free serving is paused"}}
    return exc


def _fuse_via_header():
    exc = _gateway_failure(429, reason=_FUSE_REASON)
    exc.__cause__.response.headers["X-MindsHub-Reset-At"] = _FUSE_RESET_AT
    return exc


# A legacy parent-type fixture for the raw body-code origin checks. It is not
# one of Anton's trusted billing subclasses; those are tested with the real
# mindshub_billing_stop factory below. Keeping the parent exercises the broader
# token-limit rung when the body code goes unread.
from anton.core.llm.provider import TokenLimitExceeded as _AntonTokenLimitExceeded


class _LegacyBillingStop(_AntonTokenLimitExceeded):
    """A plain anton TokenLimitExceeded raised with the gate's status. Like
    anton's billing subclasses it carries the status and no ``.response``: the
    response stays on the SDK error it is raised from."""

    def __init__(self, message, *, reason, status_code=429):
        super().__init__(message)
        self.reason = reason
        self.status_code = status_code


def _legacy_stop_via_body_code(reason, *, url=None):
    """A legacy parent-type stop on a lane that lost X-MindsHub-Reason.

    The SDK error it is raised from still holds the response, the body `code`
    and the reset header. ``url`` defaults to the configured gateway.
    """
    inner = _FakeAPIStatusError(
        429, {"X-MindsHub-Reset-At": _FUSE_RESET_AT}, url=url or _minds_gateway_url()
    )
    inner.body = {"error": {"code": reason, "message": "Denied"}}
    stop = _LegacyBillingStop(f"Server returned 429: {reason}", reason=reason)
    stop.__cause__ = inner
    return stop


def _budget_via_body_code():
    """A gateway budget denial whose X-MindsHub-Reason header was lost on the way."""
    exc = ConnectionError("Server returned 402")
    exc.__cause__ = inner = _FakeAPIStatusError(402, {}, url=_minds_gateway_url())
    inner.body = {"error": {"code": "budget_exceeded", "message": "Budget reached"}}
    return exc


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(lambda: _gateway_failure(402, reason="budget_exceeded"), id="header"),
        pytest.param(_budget_via_body_code, id="body-code"),
        pytest.param(
            # anton's own signature, so the case holds once uv.lock pins an anton with the type.
            lambda: te.BudgetExceededError(
                "Server returned 402: budget used up.", reason="budget_exceeded", status_code=402
            ),
            id="typed",
        ),
    ],
)
def test_a_spent_budget_maps_to_budget_exceeded_not_out_of_credits(failure):
    """A gateway 402 alone reads as out of credits; a budget names itself, since credits cannot lift it."""
    code, message = te.friendly_turn_error(failure())
    assert code == te.BUDGET_EXCEEDED_CODE
    assert message == te.BUDGET_EXCEEDED_USER_MESSAGE
    assert "credits" not in message.lower()


def test_a_budget_stop_carries_no_reset_instant():
    assert te.BUDGET_EXCEEDED_CODE not in te.RESET_AT_CODES


_SCOPED_BUDGET_MESSAGES = {
    "org": "Your organization's spending budget is used up. An owner or admin can raise it in Budgets.",
    "workspace": "This workspace's spending budget is used up. An administrator can raise it in Budgets.",
    "api_key": "This API key's spending budget is used up. An administrator can raise it in Budgets.",
}


def _scoped_budget_via_header(scope):
    exc = _gateway_failure(402, reason="budget_exceeded")
    exc.__cause__.response.headers["X-MindsHub-Budget-Scope"] = scope
    return exc


def _scoped_budget_via_body(scope):
    exc = _budget_via_body_code()
    exc.__cause__.body["error"]["budget_scope"] = scope
    return exc


def _scoped_budget_via_type(scope):
    stop = te.BudgetExceededError("Server returned 402: budget used up.", reason="budget_exceeded", status_code=402)
    stop.budget_scope = scope
    return stop


@pytest.mark.parametrize("carrier", [_scoped_budget_via_header, _scoped_budget_via_body, _scoped_budget_via_type])
@pytest.mark.parametrize("scope", sorted(_SCOPED_BUDGET_MESSAGES))
def test_a_spent_budget_names_its_scope(carrier, scope):
    failure = carrier(scope)
    assert te.friendly_turn_error(failure) == (te.BUDGET_EXCEEDED_CODE, _SCOPED_BUDGET_MESSAGES[scope])
    assert te.gate_budget_scope(failure) == scope


@pytest.mark.parametrize(
    ("scope", "lead"),
    [
        ("team", "Your team's spending budget is used up. An administrator"),
        ("user", "Your spending budget is used up. An administrator"),
        ("all_members", "Your spending budget is used up. An administrator"),
    ],
)
def test_team_and_member_budgets_are_named(scope, lead):
    code, message = te.friendly_turn_error(_scoped_budget_via_header(scope))
    assert code == te.BUDGET_EXCEEDED_CODE
    assert message.startswith(lead)


@pytest.mark.parametrize(
    ("scope", "period", "message"),
    [
        ("org", "month", "Your organization's monthly spending budget is used up. An owner or admin can raise it in Budgets."),
        ("workspace", "day", "This workspace's daily spending budget is used up. An administrator can raise it in Budgets."),
        ("user", "year", "Your yearly spending budget is used up. An administrator can raise it in Budgets."),
        ("guild", "day", "A daily spending budget is used up. An administrator can raise it in Budgets."),
        ("org", "week", "Your organization's spending budget is used up. An owner or admin can raise it in Budgets."),
    ],
)
def test_a_spent_budget_names_its_period(scope, period, message):
    exc = _scoped_budget_via_header(scope)
    exc.__cause__.response.headers["X-MindsHub-Budget-Period"] = period
    assert te.friendly_turn_error(exc) == (te.BUDGET_EXCEEDED_CODE, message)
    assert te.gate_budget_period(exc) == (period if period != "week" else None)


def test_the_period_is_read_from_the_body_and_the_typed_error():
    exc = _scoped_budget_via_body("workspace")
    exc.__cause__.body["error"]["budget_period"] = "month"
    assert te.gate_budget_period(exc) == "month"
    typed = _scoped_budget_via_type("org")
    typed.budget_period = "year"
    assert te.gate_budget_period(typed) == "year"


def test_the_failed_payload_carries_the_budget_period_only_when_set():
    assert te.response_failed_payload("m", te.BUDGET_EXCEEDED_CODE, budget_period="day")["budget_period"] == "day"
    assert "budget_period" not in te.response_failed_payload("m", te.BUDGET_EXCEEDED_CODE)


def test_a_remote_budget_stop_names_scope_and_period():
    code, message = te.remote_turn_error("BudgetExceededError: x", "team", "month")
    assert (code, message) == (
        te.BUDGET_EXCEEDED_CODE,
        "Your team's monthly spending budget is used up. An administrator can raise it in Budgets.",
    )


@pytest.mark.parametrize("scope", ["guild", "Not A Scope!", "x" * 33])
def test_a_scope_the_copy_does_not_know_reads_as_neutral(scope):
    code, message = te.friendly_turn_error(_scoped_budget_via_header(scope))
    assert (code, message) == (te.BUDGET_EXCEEDED_CODE, te.BUDGET_EXCEEDED_USER_MESSAGE)
    assert message.startswith("A spending budget is used up.")


def test_only_a_well_formed_scope_is_forwarded():
    assert te.gate_budget_scope(_scoped_budget_via_header("team")) == "team"
    assert te.gate_budget_scope(_scoped_budget_via_header("Not A Scope!")) is None
    assert te.gate_budget_scope(_gateway_failure(402, reason="budget_exceeded")) is None


@pytest.mark.parametrize("name", ["X-MindsHub-Budget-Scope", "x-mindshub-budget-scope", "X-Mindshub-Budget-Scope"])
def test_a_plain_dict_header_is_read_in_any_casing(name):
    class Denied(Exception):
        headers = {name: "team", name.replace("Scope", "Period").replace("scope", "period"): "day"}

    assert te.gate_budget_scope(Denied()) == "team"
    assert te.gate_budget_period(Denied()) == "day"


def test_the_failed_payload_carries_the_budget_scope_only_when_set():
    assert te.response_failed_payload("m", te.BUDGET_EXCEEDED_CODE, budget_scope="workspace")["budget_scope"] == "workspace"
    assert "budget_scope" not in te.response_failed_payload("m", te.BUDGET_EXCEEDED_CODE)


@pytest.mark.parametrize("scope", sorted(_SCOPED_BUDGET_MESSAGES))
def test_a_remote_budget_stop_names_the_scope_the_worker_sent(scope):
    error = "BudgetExceededError: Server returned 402: budget used up."
    assert te.remote_turn_error(error, scope) == (te.BUDGET_EXCEEDED_CODE, _SCOPED_BUDGET_MESSAGES[scope])
    assert te.remote_turn_error(error) == (te.BUDGET_EXCEEDED_CODE, te.BUDGET_EXCEEDED_USER_MESSAGE)


def test_fuse_header_maps_to_free_serving_paused_not_out_of_credits():
    code, message = te.friendly_turn_error(_fuse_via_header())
    assert code == te.FREE_SERVING_PAUSED_CODE
    assert message == te.FREE_SERVING_PAUSED_USER_MESSAGE
    assert code not in (te.TOKEN_LIMIT_CODE, te.ALLOWANCE_EXHAUSTED_CODE)


def test_fuse_body_code_maps_when_the_header_is_lost():
    # The body supplies the reason even when the header did not survive.
    code, message = te.friendly_turn_error(_fuse_via_body_code())
    assert code == te.FREE_SERVING_PAUSED_CODE
    assert message == te.FREE_SERVING_PAUSED_USER_MESSAGE


def test_the_legacy_stop_fixture_is_the_shape_that_cards_as_out_of_credits():
    """Guards the legacy-stop tests below from passing for the wrong reason. If
    this fails, the fixture stopped being a TokenLimitExceeded with a status
    and no response, and those tests no longer exercise the lost host."""
    exc = _legacy_stop_via_body_code(_FUSE_REASON)
    assert te.is_token_limit_error(exc)
    assert exc.status_code == 429
    assert not hasattr(exc, "response")


@pytest.mark.parametrize(
    ("reason", "expected_code", "expected_message"),
    [
        (_FUSE_REASON, te.FREE_SERVING_PAUSED_CODE, te.FREE_SERVING_PAUSED_USER_MESSAGE),
        (
            "included_allowance_exhausted",
            te.ALLOWANCE_EXHAUSTED_CODE, te.ALLOWANCE_EXHAUSTED_USER_MESSAGE,
        ),
    ],
)
def test_a_legacy_stop_maps_from_the_body_code_when_the_header_is_lost(
    reason, expected_code, expected_message
):
    # The stop carries the gate's status but no response, so the gateway host
    # sits one link down the chain. Read off the stop, the host was None, the
    # body code never counted, and both stops carded as "You're out of
    # credits", naming the wrong limit.
    exc = _legacy_stop_via_body_code(reason)
    assert te.friendly_turn_error(exc) == (expected_code, expected_message)


@pytest.mark.parametrize("reason", [_FUSE_REASON, "included_allowance_exhausted"])
def test_the_probe_classifier_reads_a_legacy_stops_body_code(reason):
    # gateway_denial reads the body code by the same rule, so it names the
    # limit for the legacy stop too.
    assert te.gateway_denial(exc=_legacy_stop_via_body_code(reason)) == te.GatewayDenial(
        reason=reason, reset_at=_FUSE_RESET_AT,
    )


@pytest.mark.parametrize("reason", [_FUSE_REASON, "included_allowance_exhausted"])
def test_a_third_party_body_under_a_legacy_stop_still_selects_nothing(reason):
    # The body counts only when the response that carried it came from the
    # configured gateway, however deep in the chain that response sits.
    exc = _legacy_stop_via_body_code(reason, url="https://openrouter.ai/api/v1/x")
    code, _ = te.friendly_turn_error(exc)
    assert code not in (te.FREE_SERVING_PAUSED_CODE, te.ALLOWANCE_EXHAUSTED_CODE)
    assert te.gateway_denial(exc=exc) is None


def test_a_relayed_upstream_503_under_antons_retry_wrappers_stays_provider_overloaded():
    """The bare-status rule keeps the host of the entry that gave the status.

    The gateway relays an upstream provider's 503 with no X-MindsHub-Reason.
    anton classifies it as a TransientProviderError carrying the status and no
    response, and raises ProviderOverloadedError from that once its retry
    budget runs out. A fix that paired the wrapper's status with the host of
    any later response would read this as the gateway's own 503 and card a
    provider incident as "Billing is temporarily unavailable".
    """
    from anton.core.llm.provider import TransientProviderError

    transient = TransientProviderError("The model provider returned 503.", code="http_503")
    transient.status_code = 503
    transient.__cause__ = _FakeAPIStatusError(503, {}, url=_minds_gateway_url())
    exc = _FakeOverloadedErr(_OVERLOAD_MSG, model="sonnet")
    exc.__cause__ = transient
    assert te.friendly_turn_error(exc) == (te.PROVIDER_OVERLOADED_CODE, _OVERLOAD_MSG)


def test_the_cause_chain_walk_survives_a_cycle():
    # Every chain reader iterates _cause_chain, so its cycle guard is the only
    # thing standing between a self-referencing chain and a hung error handler.
    first = ConnectionError("first")
    second = _FakeAPIStatusError(429, {}, url=_minds_gateway_url())
    first.__cause__ = second
    second.__cause__ = first
    assert list(te._cause_chain(exc=first)) == [first, second]
    assert te._http_error_context(first) == (429, None, te._configured_minds_host())
    assert te.gate_reset_at(first) is None
    assert te.retry_after_seconds(first) is None


def test_the_fuse_is_no_longer_a_header_present_but_unmapped_reason():
    # A reason the header carries but this module does not map skips the
    # header rung and falls to the rest of the ladder. The fuse used to be one.
    assert te._map_gateway_reason(_FUSE_REASON) == (
        te.FREE_SERVING_PAUSED_CODE, te.FREE_SERVING_PAUSED_USER_MESSAGE,
    )
    # The mapping is exact: a reason the gateway does not emit is still
    # unmapped, and no 429 reason becomes the fuse by resemblance.
    assert te._map_gateway_reason("free_air_daily_spend_fuse") is None
    result = te.friendly_turn_error(_gateway_failure(429, reason="some_future_reason"))
    assert result is None or result[0] != te.FREE_SERVING_PAUSED_CODE


def test_fuse_copy_names_the_shared_pause_and_the_way_out():
    lowered = te.FREE_SERVING_PAUSED_USER_MESSAGE.lower()
    assert "everyone" in lowered
    assert "add credits" in lowered
    # User-facing copy uses no em-dash.
    assert "—" not in te.FREE_SERVING_PAUSED_USER_MESSAGE


# A model or model family named as a whole word, so "Air" alone or "DeepSeek
# Flash" matches and "repair" or "flashing" does not.
_MODEL_NAME = re.compile(r"\b(mindshub|air|jev|glm|deepseek|gemini|flash)\b")


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(te.ALLOWANCE_EXHAUSTED_USER_MESSAGE, id="allowance"),
        pytest.param(te.FREE_SERVING_PAUSED_USER_MESSAGE, id="fuse"),
    ],
)
def test_the_free_stop_copy_names_no_model(message):
    # The free allowance and the free-serving fuse can cover more than one
    # model, so the copy speaks of what is free and names no model. A model
    # name would tell a user on another free model that the stop is not theirs.
    lowered = message.lower()
    assert "free" in lowered
    assert _MODEL_NAME.search(lowered) is None


def test_the_free_allowance_is_never_called_monthly():
    # The free allowance is not monthly. Copy that calls it
    # monthly tells a user who hit it to wait weeks for something that comes
    # back much sooner. Both strings reach callers: the allowance message is the
    # channel reply on Slack and Discord, and the description is what
    # `GET /settings/` serves for the field. The allowance message makes no
    # refill claim at all, because an org with no free grant hits the same stop
    # and nothing refills for it. The description names no model, because the
    # free allowance covers more than one.
    from cowork.common.settings.user_settings import UserSettings

    allowance = te.ALLOWANCE_EXHAUSTED_USER_MESSAGE
    assert "month" not in allowance.lower()
    assert "refill" not in allowance.lower()
    assert "add credits" in allowance.lower()
    assert "—" not in allowance

    description = UserSettings.model_fields["max_turn_tokens"].description
    assert "month" not in description.lower()
    assert (
        re.search(r"\b(air|jev|glm|deepseek|gemini|flash)\b", description.lower())
        is None
    )


# Words that would claim the free allowance comes back, or say when. An org
# with no free grant hits the same `included_allowance_exhausted` stop and
# nothing ever refills for it, and the window length is plan config, so the
# fallback copy may claim neither.
_ALLOWANCE_WINDOW_CLAIMS = (
    "refill", "reset", "renew", "comes back", "wait",
    "minute", "hour", "day", "week", "month",
)


@pytest.mark.parametrize(
    "make_message",
    [
        pytest.param(
            lambda: te._map_gateway_reason("included_allowance_exhausted")[1],
            id="gateway-reason",
        ),
        pytest.param(
            # The in-process path with no X-MindsHub-Reset-At, which is what the
            # gate sends for an org whose allowance is zero.
            lambda: te.friendly_turn_error(
                _gateway_failure(429, reason="included_allowance_exhausted")
            )[1],
            id="in-process-no-reset-at",
        ),
        pytest.param(
            # The hosted path: channels/runtime.py posts this verbatim to Slack
            # and Discord, and reads no reset instant beside it.
            lambda: te.remote_turn_error(
                "AllowanceExhaustedError: Your included allowance for 'x' is exhausted."
            )[1],
            id="remote-channel-reply",
        ),
    ],
)
def test_the_allowance_stop_copy_claims_no_refill_or_window(make_message):
    message = make_message().lower()
    for claim in _ALLOWANCE_WINDOW_CLAIMS:
        assert claim not in message, claim
    # Credits stay the way forward in every case, grant or no grant.
    assert "add credits" in message


@pytest.mark.parametrize(
    ("make_exc", "expected_code", "expected_error"),
    [
        pytest.param(
            _fuse_via_header, te.FREE_SERVING_PAUSED_CODE,
            te.FREE_SERVING_PAUSED_USER_MESSAGE, id="fuse-header",
        ),
        pytest.param(
            _fuse_via_body_code, te.FREE_SERVING_PAUSED_CODE,
            te.FREE_SERVING_PAUSED_USER_MESSAGE, id="fuse-body-code",
        ),
        pytest.param(
            lambda: _with_reset_at(_gateway_failure(429, reason="included_allowance_exhausted")),
            te.ALLOWANCE_EXHAUSTED_CODE, te.ALLOWANCE_EXHAUSTED_USER_MESSAGE,
            id="allowance-header",
        ),
        pytest.param(
            lambda: _legacy_stop_via_body_code(_FUSE_REASON), te.FREE_SERVING_PAUSED_CODE,
            te.FREE_SERVING_PAUSED_USER_MESSAGE, id="typed-fuse-body-code",
        ),
        pytest.param(
            lambda: _legacy_stop_via_body_code("included_allowance_exhausted"),
            te.ALLOWANCE_EXHAUSTED_CODE, te.ALLOWANCE_EXHAUSTED_USER_MESSAGE,
            id="typed-allowance-body-code",
        ),
    ],
)
async def test_stream_carries_reset_at_for_each_free_way_forward_stop(
    make_exc, expected_code, expected_error
):
    # The in-process (desktop) path. The card needs `reset_at` to say when the
    # free way forward comes back, and the handler attaches it only for the
    # codes in RESET_AT_CODES.
    frames = await _collect_produce_sse(_handler_with_raising_formatter(make_exc()))
    failed = [f for f in frames if "response.failed" in f]
    assert len(failed) == 1
    payload = json.loads(failed[0].split("data: ", 1)[1].strip())
    assert payload["code"] == expected_code
    assert payload["error"] == expected_error
    assert payload["reset_at"] == _FUSE_RESET_AT


async def test_stream_leaves_reset_at_off_an_empty_wallet_stop():
    # The out-of-credits card has no free way forward to time, so a reset
    # header on that denial must not ride the frame.
    exc = _with_reset_at(_gateway_failure(402, reason="wallet_empty"))
    frames = await _collect_produce_sse(_handler_with_raising_formatter(exc))
    payload = json.loads(
        [f for f in frames if "response.failed" in f][0].split("data: ", 1)[1].strip()
    )
    assert payload["code"] == te.TOKEN_LIMIT_CODE
    assert "reset_at" not in payload


def _with_reset_at(exc):
    exc.__cause__.response.headers["X-MindsHub-Reset-At"] = _FUSE_RESET_AT
    return exc


# ── The two 429 flavours must never share a card (ENG-1537) ────────


def test_velocity_rate_limit_is_not_out_of_credits():
    # A velocity limit must never render as "You're out of credits. Add credits
    # to keep working.", which advertises a purchase that cannot lift a
    # per-minute token ceiling.
    code, message = te.friendly_turn_error(_gateway_failure(429, reason="rate_limited"))
    assert code == te.RATE_LIMITED_CODE
    assert message == te.RATE_LIMITED_USER_MESSAGE
    assert code != te.TOKEN_LIMIT_CODE
    # The copy must not send the user to billing, in either direction.
    assert "add credits" not in message.lower()


def test_velocity_rate_limit_maps_from_the_body_code_when_the_header_is_lost():
    # ENG-1363: the Anthropic /v1/messages lane strips X-MindsHub-* headers.
    # The gateway sets `code` and `reason` to the same value, so the body is a
    # second carrier for the identical decision; without it this lane would
    # lose the specific rate-limit verdict.
    exc = ConnectionError("Server returned 429")
    exc.__cause__ = inner = _FakeAPIStatusError(429, {}, url=_minds_gateway_url())
    inner.body = {"error": {"code": "rate_limited", "message": "Rate limit exceeded"}}
    code, _ = te.friendly_turn_error(exc)
    assert code == te.RATE_LIMITED_CODE


@pytest.mark.parametrize("code", [
    "wallet_empty", "rate_limited", "included_allowance_exhausted",
    "window_allowance_exhausted", "model_not_in_tier",
    "free_air_daily_spend_fuse_exceeded", "budget_exceeded",
])
def test_a_third_party_body_cannot_select_a_billing_verdict(code):
    # ENG-1537 review. The body-`code` carrier must be host-gated exactly like
    # the bare-status rule. A response body is third-party-controlled on a BYOK
    # OPENAI_COMPATIBLE provider, so without the gate any endpoint could send
    # {"code": "wallet_empty"} and put our billing CTA — and the MindsHub top-up
    # link — in front of a user with no MindsHub balance at all.
    #
    # The allowlist alone does NOT prevent this: it constrains which verdict can
    # be selected, not who may select one. That is why these are the codes we
    # recognise rather than junk.
    exc = ConnectionError("Server returned 429")
    exc.__cause__ = inner = _FakeAPIStatusError(429, {}, url="https://openrouter.ai/api/v1/x")
    inner.body = {"error": {"code": code}}
    result = te.friendly_turn_error(exc)
    assert result is None or result[0] not in (
        te.TOKEN_LIMIT_CODE, te.RATE_LIMITED_CODE, te.ALLOWANCE_EXHAUSTED_CODE,
        te.FREE_SERVING_PAUSED_CODE, te.BUDGET_EXCEEDED_CODE,
    ), f"a third-party body selected {result!r}"


def test_the_gateways_own_body_code_still_maps():
    # The gate must not break the carrier it exists to protect: on OUR host the
    # body code is still honoured when the header didn't survive (ENG-1363).
    exc = ConnectionError("Server returned 429")
    exc.__cause__ = inner = _FakeAPIStatusError(429, {}, url=_minds_gateway_url())
    inner.body = {"error": {"code": "rate_limited"}}
    assert te.friendly_turn_error(exc)[0] == te.RATE_LIMITED_CODE


def test_exhausted_rate_limit_wait_keeps_its_code_without_a_reason_carrier():
    # When anton's wait budget runs out it re-raises with code="rate_limited",
    # and the original 429 is still in the cause chain. The honest "waiting
    # didn't clear it" verdict must survive that.
    exhausted = _FakeOverloadedErr(
        "Too many requests too quickly — the rate limit didn't clear in time.",
        code="rate_limited",
        model="sonnet",
    )
    # NO reason header and NO body code: only the hoisted code check maps this.
    # Without it the duck-typed error falls through to the generic message. The
    # earlier version of this test passed the header, so it never exercised the
    # hoist it is named after.
    exhausted.__cause__ = _FakeAPIStatusError(429, {}, url=_minds_gateway_url())
    code, _ = te.friendly_turn_error(exhausted)
    assert code == te.RATE_LIMITED_CODE


def test_a_real_provider_incident_still_maps_to_provider_overloaded():
    # The rate-limit early check must not swallow the incident case it sits in
    # front of.
    incident = _FakeOverloadedErr(
        "Anthropic is experiencing an incident and didn't recover in time.",
        code="provider_overloaded",
        model="sonnet",
    )
    assert te.friendly_turn_error(incident)[0] == te.PROVIDER_OVERLOADED_CODE


@pytest.mark.parametrize("status,reason,expected", [
    (402, "wallet_empty", "token_limit"),
    (429, "included_allowance_exhausted", "included_allowance_exhausted"),
])
def test_billing_denials_still_card_immediately(status, reason, expected):
    # ENG-1169 regression guard, in the other direction. These share the 429
    # status (and 402) with the velocity limit but are permanent for the
    # identical request (no retry refills the allowance), so they must keep
    # going straight to the credits card and must never be routed to a wait.
    code, message = te.friendly_turn_error(_gateway_failure(status, reason=reason))
    assert code == expected
    # Whichever card it is, it must offer the user a way to keep working.
    assert "credits" in message.lower()


def test_retry_after_is_read_off_the_chain_for_the_card_gate():
    # ENG-1537: the renderer needs the server's own interval to time-gate its
    # Retry. Integer seconds only — a date form would gate the button for
    # centuries, so it is dropped in favour of no gate.
    exc = _gateway_failure(429, reason="rate_limited")
    exc.__cause__.response.headers["Retry-After"] = "30"
    assert te.retry_after_seconds(exc) == 30.0

    dated = _gateway_failure(429, reason="rate_limited")
    dated.__cause__.response.headers["Retry-After"] = "Wed, 21 Oct 2026 07:28:00 GMT"
    assert te.retry_after_seconds(dated) is None

    assert te.retry_after_seconds(_gateway_failure(429, reason="rate_limited")) is None
    assert te.retry_after_seconds(Exception("bare")) is None

    # Clamped at the source so the interval and the instant never disagree on
    # the wire (review: pnewsam). Unclamped, the payload carried
    # retry_after=999999999999 while retry_at was dropped as out-of-range —
    # two fields describing one wait, one absurd and one absent.
    huge = _gateway_failure(429, reason="rate_limited")
    huge.__cause__.response.headers["Retry-After"] = "999999999999"
    assert te.retry_after_seconds(huge) == te._MAX_RETRY_AFTER_S
    # And the pair it feeds is therefore consistent: both present, both bounded.
    _a = te.retry_after_seconds(huge)
    _p = te.response_failed_payload(
        "m", te.RATE_LIMITED_CODE, retry_after=_a, retry_at=te.retry_at_instant(_a),
    )
    assert _p["retry_after"] == te._MAX_RETRY_AFTER_S
    assert _p["retry_at"] is not None


def test_retry_after_rides_the_failed_payload_only_when_present():
    # Additive field: absent unless we actually have a number, so the wire shape
    # is unchanged for every other failure and older clients are unaffected.
    with_hint = te.response_failed_payload("msg", te.RATE_LIMITED_CODE, retry_after=30.0)
    assert with_hint["retry_after"] == 30.0
    assert "retry_after" not in te.response_failed_payload("msg", te.TOKEN_LIMIT_CODE)


def test_reasonless_gateway_429_stays_generic():
    # The status alone cannot distinguish allowance exhaustion from a velocity
    # limit or another refusal. A missing discriminator must not invent one.
    assert te.friendly_turn_error(_gateway_failure(429)) is None


@pytest.mark.parametrize("reason", ["future_billing_limit", "unknown_limit"])
def test_unrecognized_gateway_429_reason_stays_generic(reason):
    assert te.friendly_turn_error(_gateway_failure(429, reason=reason)) is None


from anton.core.llm.provider import (
    AllowanceExhaustedError as _AntonAllowanceExhaustedError,
    FreeServingPausedError as _AntonFreeServingPausedError,
    WalletEmptyError as _AntonWalletEmptyError,
)

_MINDSHUB_COMPLETIONS_URL = "https://api.mindshub.ai/v1/chat/completions"


def _anton_billing_stop(*, carrier, reason, status):
    """anton's billing stop from a MindsHub response, raised from the SDK error.

    ``header`` and ``body`` build it the way anton's request-time mappers do.
    ``mid_stream`` builds it the way anton's stream lane does: from a bare
    ``openai.APIError`` with the real request and no response, so there is no
    status, no header and no host cowork-server can read.
    """
    import httpx
    import openai
    from anton.core.llm.provider import mindshub_billing_stop

    request = httpx.Request("POST", _MINDSHUB_COMPLETIONS_URL)
    if carrier == "mid_stream":
        sdk_error = openai.APIError("Stream refused", request, body={"code": reason})
        stop = mindshub_billing_stop(exc=sdk_error, body=sdk_error.body, status_code=None)
    else:
        headers = {"X-MindsHub-Reset-At": _FUSE_RESET_AT}
        body = {"code": reason}
        if carrier == "header":
            headers["X-MindsHub-Reason"] = reason
            body = {}
        response = httpx.Response(status, headers=headers, request=request)
        sdk_error = openai.APIStatusError("Request refused", response=response, body=body)
        stop = mindshub_billing_stop(exc=sdk_error, body=body, status_code=status)
    stop.__cause__ = sdk_error
    return stop


@pytest.mark.parametrize("minds_url", ["https://minds.invalid", "https://api.mindshub.ai"])
@pytest.mark.parametrize("carrier", ["header", "body", "mid_stream"])
@pytest.mark.parametrize(
    ("reason", "status", "expected_type", "expected_code"),
    [
        ("wallet_empty", 402, _AntonWalletEmptyError, te.TOKEN_LIMIT_CODE),
        (
            "included_allowance_exhausted", 429,
            _AntonAllowanceExhaustedError, te.ALLOWANCE_EXHAUSTED_CODE,
        ),
        (
            "free_air_daily_spend_fuse_exceeded", 429,
            _AntonFreeServingPausedError, te.FREE_SERVING_PAUSED_CODE,
        ),
    ],
)
def test_real_billing_subclass_maps_like_the_remote_path(
    self_hosted_minds_url, minds_url, carrier, reason, status, expected_type, expected_code,
):
    self_hosted_minds_url.minds_url = minds_url
    stop = _anton_billing_stop(carrier=carrier, reason=reason, status=status)
    assert type(stop) is expected_type

    assert te.friendly_turn_error(stop) == te.remote_turn_error(
        f"{expected_type.__name__}: {stop}"
    )
    assert te.friendly_turn_error(stop)[0] == expected_code


def test_unknown_reason_429_after_antons_retries_is_provider_overloaded():
    # The shape a real in-process turn produces. anton classifies a gateway 429
    # it cannot confirm as a velocity limit as a TransientProviderError, retries
    # it, then raises ProviderOverloadedError from it. The unknown reason header
    # sits on the SDK error at the bottom of the chain, from the configured
    # gateway. A 429's status alone never picks a billing code.
    import httpx
    import openai
    from anton.core.llm.provider import ProviderOverloadedError, classify_transient

    response = httpx.Response(
        429, headers={"X-MindsHub-Reason": "future_billing_limit"},
        request=httpx.Request("POST", _minds_gateway_url()),
    )
    sdk_error = openai.APIStatusError("Request refused", response=response, body={})
    transient = classify_transient(429, {}, provider="The model provider", model="mindshub_air")
    transient.__cause__ = sdk_error
    exhausted = ProviderOverloadedError(
        f"{transient} It did not recover after 3 attempts.", model="mindshub_air",
    )
    exhausted.__cause__ = transient

    code, _ = te.friendly_turn_error(exhausted)
    assert code == te.PROVIDER_OVERLOADED_CODE


def test_billing_class_name_and_reason_attributes_are_not_authoritative(self_hosted_minds_url):
    lookalike = type("AllowanceExhaustedError", (Exception,), {})("Request refused")
    lookalike.reason = "included_allowance_exhausted"
    lookalike.status_code = 429
    assert te.friendly_turn_error(lookalike) is None


def test_reason_header_policy_unavailable_is_transient_not_out_of_credits():
    code, message = te.friendly_turn_error(_gateway_failure(503, reason="policy_unavailable"))
    assert code == te.POLICY_UNAVAILABLE_CODE
    assert code != te.TOKEN_LIMIT_CODE
    assert message == te.POLICY_UNAVAILABLE_USER_MESSAGE


def test_reason_header_unknown_model_steers_to_settings_not_credits():
    code, message = te.friendly_turn_error(_gateway_failure(404, reason="unknown_model"))
    assert code == te.MODEL_NOT_FOUND_CODE
    assert code != te.TOKEN_LIMIT_CODE
    assert message == te.MODEL_NOT_FOUND_USER_MESSAGE


def test_unknown_model_prefers_antons_model_naming_copy_over_the_header():
    """ENG-1358: the gateway 404 carries BOTH the reason header and anton's typed
    ModelUnavailableError. The header's copy is generic ("That model isn't
    available"); anton's names the offending id. The user can only act on the
    latter, so it must win — returning the header copy is what left ENG-1358's
    user with three dead turns and no idea which model was wrong.
    """
    exc = _FakeModelErr(
        "The model 'deepseek-v4-flash' isn't available: The model "
        "'deepseek-v4-flash' does not exist or you do not have access to it. "
        "Switch models in Settings.",
        "model_not_found",
        "deepseek-v4-flash",
    )
    exc.__cause__ = _gateway_failure(404, reason="unknown_model")

    code, message = te.friendly_turn_error(exc)
    assert code == te.MODEL_NOT_FOUND_CODE
    assert "deepseek-v4-flash" in message
    assert message != te.MODEL_NOT_FOUND_USER_MESSAGE


def test_model_not_found_is_a_model_unavailable_code():
    """The renderer keys one card on this set; model_not_found must be in it or
    the 404 falls through to a plain text line with no action (ENG-1358)."""
    exc = _FakeModelErr(
        "The model 'x' isn't available. Switch models in Settings.",
        "model_not_found",
        "x",
    )
    assert te.model_unavailable_info(exc) == ("model_not_found", "x")


def test_remote_model_unavailable_does_not_promise_credits_will_fix_it():
    """The remote wire loses the structured code, so a 404 and a legacy 403 look
    identical. Defaulting to model_access_denied would render a "Top up balance"
    button for a model that simply doesn't exist."""
    code, message = te.remote_turn_error(
        "ModelUnavailableError: The model 'deepseek-v4-flash' isn't available. "
        "Switch models in Settings."
    )
    assert code == te.MODEL_NOT_FOUND_CODE
    assert "deepseek-v4-flash" in message


def test_bare_402_status_maps_to_out_of_credits_without_header():
    # Older gateway with no reason header: the 402 status from the gateway's
    # host is enough.
    code, _ = te.friendly_turn_error(_gateway_failure(402))
    assert code == te.TOKEN_LIMIT_CODE


@pytest.mark.parametrize(
    ("status", "expected_code"),
    [(402, te.TOKEN_LIMIT_CODE), (503, te.POLICY_UNAVAILABLE_CODE)],
)
def test_gateway_status_rule_still_maps_an_unrecognized_reason(status, expected_code):
    # Only 429 left the bare-status rule. A gateway 402 or 503 whose reason
    # this module does not know keeps its existing card.
    code, _ = te.friendly_turn_error(_gateway_failure(status, reason="future_reason"))
    assert code == expected_code


def test_gateway_429_with_unrecognized_body_code_stays_generic():
    exc = _gateway_failure(429)
    exc.__cause__.body = {"error": {"code": "future_billing_limit"}}
    assert te.friendly_turn_error(exc) is None


def test_bare_503_status_maps_to_transient_without_header():
    code, message = te.friendly_turn_error(_gateway_failure(503))
    assert code == te.POLICY_UNAVAILABLE_CODE
    assert message == te.POLICY_UNAVAILABLE_USER_MESSAGE


def test_byok_402_stays_generic():
    # A BYOK provider's own 402 is not a gateway billing decision — it must
    # NOT surface the "add credits" card (the user has no wallet to top up
    # for that key).
    assert te.friendly_turn_error(_byok_failure(402)) is None


def test_byok_429_stays_generic():
    # An OpenAI/Anthropic rate limit on the user's own key must not be
    # presented as out-of-credits.
    assert te.friendly_turn_error(_byok_failure(429)) is None


def test_byok_503_stays_generic():
    # A BYOK provider outage is not "Billing is temporarily unavailable".
    assert te.friendly_turn_error(_byok_failure(503)) is None


def test_bare_status_with_unknown_origin_stays_generic():
    # No request URL on the failure → origin can't be proven → the bare-status
    # billing fallbacks must not fire.
    assert te.friendly_turn_error(_failure(402)) is None
    assert te.friendly_turn_error(_failure(503)) is None


def test_reason_header_maps_even_without_request_url():
    # Only the gateway sets X-MindsHub-Reason, so the header path stays
    # unconditional on origin — it maps even when the response carries no URL.
    code, _ = te.friendly_turn_error(_failure(402, reason="wallet_empty"))
    assert code == te.TOKEN_LIMIT_CODE


def test_raising_url_property_never_escapes_the_error_handler():
    # httpx.Response.url is a property that RAISES (RuntimeError) when the
    # response has no request attached; friendly_turn_error runs inside except
    # handlers and must never raise, so origin extraction has to swallow it.
    import httpx

    wrapped = ConnectionError("Server returned an upstream error")
    err = _FakeAPIStatusError(402)
    err.response = httpx.Response(402)  # no request → .url raises
    wrapped.__cause__ = err
    assert te._response_url_host(err.response) is None
    # Origin unprovable → the bare-status billing fallback stays generic.
    assert te.friendly_turn_error(wrapped) is None


def test_bare_404_stays_generic_even_from_the_gateway():
    # Deliberate asymmetry vs 402/503: a header-less 404 is any missing
    # route/resource, not necessarily an unknown model, so it is never mapped
    # to unknown_model on status alone.
    assert te.friendly_turn_error(_gateway_failure(404)) is None


def test_reason_header_wins_over_status():
    # A 503 carrying an out-of-credits reason maps to out-of-credits — the
    # header is preferred over the status code.
    code, _ = te.friendly_turn_error(_gateway_failure(503, reason="wallet_empty"))
    assert code == te.TOKEN_LIMIT_CODE


def test_untyped_gateway_401_stays_generic():
    # A status and familiar copy cannot prove that the active LLM credential is
    # invalid. Only Anton's canonical typed exception selects provider_auth.
    exc = _gateway_failure(
        401, message="Invalid API key — check your OpenAI API key configuration."
    )
    assert te.friendly_turn_error(exc) is None


def test_typed_gateway_401_maps_to_provider_auth():
    exc = ProviderAuthError("provider rejected the credential")
    exc.__cause__ = _FakeAPIStatusError(401, url=_minds_gateway_url())
    code, _ = te.friendly_turn_error(exc)
    assert code == te.AUTH_ERROR_CODE


def test_out_of_credits_copy_is_credits_oriented_not_plan():
    # Copy must speak wallet/credits, never plans/tiers/upgrades.
    lowered = te.TOKEN_LIMIT_USER_MESSAGE.lower()
    assert "credit" in lowered
    assert "plan" not in lowered and "upgrade" not in lowered and "tier" not in lowered


async def test_stream_emits_transient_failed_event_for_policy_unavailable():
    frames = await _collect_produce_sse(
        _handler_with_raising_formatter(_gateway_failure(503, reason="policy_unavailable"))
    )
    failed = [f for f in frames if "response.failed" in f]
    assert len(failed) == 1
    payload = json.loads(failed[0].split("data: ", 1)[1].strip())
    assert payload["code"] == te.POLICY_UNAVAILABLE_CODE
    assert payload["error"] == te.POLICY_UNAVAILABLE_USER_MESSAGE
    # Flows through the generic path — no auth/model extras leak in.
    assert "reconnectable" not in payload and "model" not in payload


# ── provider_overloaded (ENG-673) ────────────────────────────────────
# A transient provider incident that outlasted anton's retry budget surfaces as
# anton's ProviderOverloadedError (code=provider_overloaded + model). Same
# typed-or-duck-typed detection as the model-403 case; NO string matching.


class _FakeOverloadedErr(ConnectionError):
    """Duck-typed stand-in for anton's ProviderOverloadedError."""

    def __init__(self, message, code="provider_overloaded", model="", provider=""):
        super().__init__(message)
        self.code = code
        self.model = model
        self.provider = provider


_OVERLOAD_MSG = "Anthropic is experiencing an incident and didn't recover in time."


def test_provider_overloaded_detected_via_duck_typing():
    info = te.provider_overloaded_info(_FakeOverloadedErr(_OVERLOAD_MSG, model="sonnet"))
    assert info == ("provider_overloaded", "sonnet")


def test_provider_overloaded_requires_the_structured_code():
    assert te.provider_overloaded_info(_FakeOverloadedErr("x", code="other")) is None
    # A message merely mentioning the words must not trigger the card.
    assert te.provider_overloaded_info(ConnectionError("provider_overloaded happened")) is None
    assert te.provider_overloaded_info(ConnectionError("Server returned 500")) is None


def test_provider_overloaded_maps_code_and_passes_message_through():
    code, message = te.friendly_turn_error(_FakeOverloadedErr(_OVERLOAD_MSG, model="sonnet"))
    assert code == te.PROVIDER_OVERLOADED_CODE == "provider_overloaded"
    assert message == _OVERLOAD_MSG


def test_provider_overloaded_empty_message_gets_fallback_copy():
    code, message = te.friendly_turn_error(_FakeOverloadedErr(""))
    assert code == te.PROVIDER_OVERLOADED_CODE
    assert message == te.PROVIDER_OVERLOADED_FALLBACK_MESSAGE


def test_token_limit_wins_over_provider_overloaded():
    # A quota failure carrying an overload-ish code must stay token_limit.
    exc = _FakeOverloadedErr(_TOKEN_LIMIT_MESSAGE)
    code, _ = te.friendly_turn_error(exc)
    assert code == te.TOKEN_LIMIT_CODE


def test_response_failed_payload_carries_overload_fields():
    p = te.response_failed_payload(
        _OVERLOAD_MSG, te.PROVIDER_OVERLOADED_CODE,
        model="sonnet", provider_label="Anthropic", reconnectable=False,
    )
    assert p["model"] == "sonnet"
    assert p["provider_label"] == "Anthropic"
    assert p["reconnectable"] is False


async def test_stream_emits_provider_overloaded_with_model():
    exc = _FakeOverloadedErr(_OVERLOAD_MSG, model="sonnet")
    frames = await _collect_produce_sse(_handler_with_raising_formatter(exc))
    failed = [f for f in frames if "response.failed" in f]
    assert len(failed) == 1
    payload = json.loads(failed[0].split("data: ", 1)[1].strip())
    assert payload["code"] == "provider_overloaded"
    assert payload["error"] == _OVERLOAD_MSG
    assert payload["model"] == "sonnet"


async def test_overloaded_reconnectable_keys_on_the_failing_model_not_planning():
    # ENG-673 (Sam's review): planning=MindsHub, coding=BYOK. When the CODING
    # model overloads, the card must reflect the BYOK provider that actually
    # failed — reconnectable=False so the MindsHub failover nudge is shown — NOT
    # reconnectable=True (which planning=MindsHub would wrongly imply, suppressing
    # the nudge that would help).
    from unittest.mock import patch
    from cowork.common.settings.user_settings import Provider

    class _FakeSettings:
        resolved_planning_model = "latest:sonnet"
        resolved_coding_model = "latest:haiku"
        resolved_planning_provider = Provider.MINDS_CLOUD
        resolved_coding_provider = Provider.ANTHROPIC

    exc = _FakeOverloadedErr(_OVERLOAD_MSG, model="latest:haiku")  # the coding model
    with patch("cowork.handlers.responses.get_user_settings", return_value=_FakeSettings()) as settings:
        frames = await _collect_produce_sse(_handler_with_raising_formatter(exc))
    # The handler read the patched settings, so the provider fields below come from them.
    settings.assert_called_once_with()
    payload = json.loads(
        [f for f in frames if "response.failed" in f][0].split("data: ", 1)[1].strip()
    )
    assert payload["code"] == "provider_overloaded"
    assert payload["model"] == "latest:haiku"
    assert payload["reconnectable"] is False
    assert payload["provider_label"] == Provider.ANTHROPIC.label


async def test_overloaded_reconnectable_true_when_failing_model_is_managed():
    # The mirror case: the failing (planning) model is on MindsHub Cloud → already
    # routed through failover, so no pitch — reconnectable=True (Retry-only).
    from unittest.mock import patch
    from cowork.common.settings.user_settings import Provider

    class _FakeSettings:
        resolved_planning_model = "latest:sonnet"
        resolved_coding_model = "latest:haiku"
        resolved_planning_provider = Provider.MINDS_CLOUD
        resolved_coding_provider = Provider.MINDS_CLOUD

    exc = _FakeOverloadedErr(_OVERLOAD_MSG, model="latest:sonnet")  # the planning model
    with patch("cowork.handlers.responses.get_user_settings", return_value=_FakeSettings()) as settings:
        frames = await _collect_produce_sse(_handler_with_raising_formatter(exc))
    # The handler read the patched settings, so the provider fields below come from them.
    settings.assert_called_once_with()
    payload = json.loads(
        [f for f in frames if "response.failed" in f][0].split("data: ", 1)[1].strip()
    )
    assert payload["reconnectable"] is True


# -- remote_turn_error: string classification for pod turn_failed errors ------

def test_remote_error_token_limit():
    from cowork.handlers.turn_errors import remote_turn_error, TOKEN_LIMIT_CODE
    code, msg = remote_turn_error("TokenLimitExceeded: Server returned 429 ...")
    assert code == TOKEN_LIMIT_CODE
    assert "credits" in msg


@pytest.mark.parametrize(
    ("wire_error", "expected_code", "expected_message"),
    [
        pytest.param(
            "WalletEmptyError: Your wallet has no balance to cover the model 'sk-live-x'.",
            te.TOKEN_LIMIT_CODE, te.TOKEN_LIMIT_USER_MESSAGE, id="wallet-empty",
        ),
        pytest.param(
            "AllowanceExhaustedError: Your included allowance for 'sk-live-x' is exhausted.",
            te.ALLOWANCE_EXHAUSTED_CODE, te.ALLOWANCE_EXHAUSTED_USER_MESSAGE,
            id="allowance-exhausted",
        ),
        pytest.param(
            "FreeServingPausedError: Free serving for 'sk-live-x' is paused until "
            "the daily budget resets.",
            te.FREE_SERVING_PAUSED_CODE, te.FREE_SERVING_PAUSED_USER_MESSAGE,
            id="free-serving-paused",
        ),
        pytest.param(
            "BudgetExceededError: Server returned 402: your organization's MindsHub spending "
            "budget is used up.",
            te.BUDGET_EXCEEDED_CODE, te.BUDGET_EXCEEDED_USER_MESSAGE, id="budget-exceeded",
        ),
        # Older worker images raise the parent type for every billing stop.
        pytest.param(
            "TokenLimitExceeded: Server returned 429 for 'sk-live-x'",
            te.TOKEN_LIMIT_CODE, te.TOKEN_LIMIT_USER_MESSAGE, id="legacy-token-limit",
        ),
    ],
)
def test_remote_billing_stops_name_the_limit_that_fired(
    wire_error, expected_code, expected_message
):
    # Hosted turns arrive as "TypeName: message", so the type name is all that
    # tells the three billing stops apart. Before the name table, every hosted
    # stop read as out of credits or as the generic error.
    code, message = te.remote_turn_error(wire_error)
    assert code == expected_code
    assert message == expected_message
    # The pod's own text is discarded for these; only curated copy reaches users.
    assert "sk-live" not in message


@pytest.mark.parametrize(
    ("type_name", "expected_code", "fallback"),
    [
        ("ProviderOverloadedError", te.PROVIDER_OVERLOADED_CODE, te.PROVIDER_OVERLOADED_FALLBACK_MESSAGE),
        ("ModelUnavailableError", te.MODEL_NOT_FOUND_CODE, te.MODEL_UNAVAILABLE_FALLBACK_MESSAGE),
        (te.CONTENT_TOO_LARGE_TYPE_NAME, te.CONTENT_TOO_LARGE_CODE, te.CONTENT_TOO_LARGE_USER_MESSAGE),
    ],
)
def test_remote_pass_through_types_fall_back_on_an_empty_message(
    type_name, expected_code, fallback
):
    # These three pass anton's curated message through. An empty one must get
    # the curated fallback, never an empty card.
    assert te.remote_turn_error(f"{type_name}: ") == (expected_code, fallback)
    assert te.remote_turn_error(f"{type_name}: curated copy") == (expected_code, "curated copy")


def test_remote_error_overloaded_passes_curated_copy():
    from cowork.handlers.turn_errors import remote_turn_error, PROVIDER_OVERLOADED_CODE
    code, msg = remote_turn_error(
        "ProviderOverloadedError: The model provider is experiencing an incident.")
    assert code == PROVIDER_OVERLOADED_CODE
    assert msg == "The model provider is experiencing an incident."


def test_remote_error_auth():
    from cowork.handlers.turn_errors import remote_turn_error, AUTH_ERROR_CODE
    code, _ = remote_turn_error("ProviderAuthError: provider rejected the credential")
    assert code == AUTH_ERROR_CODE


def test_remote_error_turn_interrupted_keeps_its_curated_copy():
    # The pod's own no-terminal-event fallback (a pod torn down mid-turn).
    # Same generic code as any unmapped failure — no dedicated card exists
    # for this — but the curated sentence must survive instead of being
    # discarded for the fully generic message.
    from cowork.handlers.turn_errors import remote_turn_error, GENERIC_TURN_ERROR_CODE
    code, msg = remote_turn_error(
        "TurnInterrupted: The turn ended unexpectedly. Please try again.")
    assert code == GENERIC_TURN_ERROR_CODE
    assert msg == "The turn ended unexpectedly. Please try again."


def test_remote_error_self_authored_lookalike_is_still_redacted():
    # The two curated sentences are matched whole, not on their type name, so
    # a future exception class of the same name wrapping provider text cannot
    # ride the prefix through to the user.
    from cowork.handlers.turn_errors import (
        remote_turn_error, GENERIC_TURN_ERROR_CODE, GENERIC_TURN_ERROR_MESSAGE)
    code, msg = remote_turn_error(
        "TurnInterrupted: upstream said sk-live-abc is not authorized for gpt-9")
    assert code == GENERIC_TURN_ERROR_CODE
    assert msg == GENERIC_TURN_ERROR_MESSAGE
    assert "sk-live" not in msg


def test_remote_error_turn_worker_lost_keeps_its_curated_copy():
    # pel_reclaim.py's ORPHANED_ERROR — a worker died mid-turn and the entry
    # was reclaimed from Redis's PEL rather than retried (retrying would bill
    # the tenant's tokens twice). Already correctly shaped; just missing from
    # the allowlist.
    from cowork.handlers.turn_errors import remote_turn_error, GENERIC_TURN_ERROR_CODE
    code, msg = remote_turn_error(
        "TurnWorkerLost: the worker running this turn stopped before it "
        "finished; the turn was not retried")
    assert code == GENERIC_TURN_ERROR_CODE
    assert "the turn was not retried" in msg


def test_remote_error_pod_stream_ended_without_terminal_gets_curated_copy():
    # scratchpad-controller's own literal (main.py) — an OOM-killed pod or a
    # dropped exec channel. No "TypeName:" prefix at all, so the generic
    # type_name parse below would never match it; matched directly instead.
    # The optional stderr tail must never reach the user verbatim.
    from cowork.handlers.turn_errors import remote_turn_error, GENERIC_TURN_ERROR_CODE
    code, msg = remote_turn_error("pod stream ended without a terminal event")
    assert code == GENERIC_TURN_ERROR_CODE
    assert msg == "The turn ended unexpectedly. Please try again."

    code, msg = remote_turn_error(
        "pod stream ended without a terminal event; stderr tail: Traceback ...")
    assert code == GENERIC_TURN_ERROR_CODE
    assert msg == "The turn ended unexpectedly. Please try again."
    assert "Traceback" not in msg


def test_remote_error_turn_aborted_on_hard_timeout_gets_curated_copy():
    # scratchpad-controller's with_limits() hard wall-clock deadline.
    from cowork.handlers.turn_errors import remote_turn_error, GENERIC_TURN_ERROR_CODE
    code, msg = remote_turn_error("turn aborted: hard turn timeout")
    assert code == GENERIC_TURN_ERROR_CODE
    assert "too long" in msg


def test_remote_error_turn_aborted_on_the_wall_clock_ceiling_gets_the_same_copy():
    """The controller's wall-clock ceiling, which also counts time a question
    waited on the user, used to fall through to the generic error."""
    from cowork.handlers.turn_errors import remote_turn_error, GENERIC_TURN_ERROR_CODE, remote_error_label
    code, msg = remote_turn_error("turn aborted: wall-clock limit")
    assert code == GENERIC_TURN_ERROR_CODE
    assert "too long" in msg
    assert remote_error_label(error="turn aborted: wall-clock limit") == "turn_aborted_timeout"


def test_remote_error_turn_aborted_on_stall_gets_curated_copy():
    # scratchpad-controller's with_limits() no-output stall detector.
    from cowork.handlers.turn_errors import remote_turn_error, GENERIC_TURN_ERROR_CODE
    code, msg = remote_turn_error(
        "turn aborted: no output within stall window; stderr tail: boom")
    assert code == GENERIC_TURN_ERROR_CODE
    assert "stopped producing output" in msg
    assert "boom" not in msg


@pytest.mark.parametrize("wire_error", [
    # What _run_job's own MissingOrganization handler publishes: the message
    # verbatim, no type prefix.
    "job corr-123 has no organization_id; refusing to run a turn "
    "without an organization-scoped workspace",
    # Defensive only. Nothing emits this today (see the constant's comment),
    # but the classifier accepts it so a controller change that lets the
    # exception reach _fail_job does not silently lose the curated copy.
    "MissingOrganization: job corr-123 has no organization_id; refusing to "
    "run a turn without an organization-scoped workspace",
])
def test_remote_error_missing_organization_gets_curated_copy(wire_error):
    from cowork.handlers.turn_errors import remote_turn_error, GENERIC_TURN_ERROR_CODE
    code, msg = remote_turn_error(wire_error)
    assert code == GENERIC_TURN_ERROR_CODE
    assert "workspace" in msg
    # A data-integrity condition a plain retry is not guaranteed to fix, so
    # the copy has to steer to support rather than promise a retry works.
    assert "support" in msg
    # The raw correlation_id in the source message must not leak — request_id
    # already carries it, separately and reliably, on the payload.
    assert "corr-123" not in msg


def test_remote_error_mapped_type_is_not_shadowed_by_the_organization_suffix():
    # Every other pre-parse branch is front-anchored on a lowercase literal
    # containing a space ("pod ", "live pod ", "turn aborted: ", "pod stream
    # ended ..."), which any "TypeName: " prefix defeats. This one tested the
    # tail alone, so without the front anchor an exception whose message
    # merely ENDS with the controller's phrasing takes the workspace branch
    # ahead of its own — costing this one its Reconnect card.
    from cowork.handlers.turn_errors import remote_turn_error, AUTH_ERROR_CODE
    code, _ = remote_turn_error(
        "ProviderAuthError: job corr-123 has no organization_id; refusing to "
        "run a turn without an organization-scoped workspace")
    assert code == AUTH_ERROR_CODE


@pytest.mark.parametrize("wire_error", [
    # scratchpad-controller's live_pod.py raises a bare RuntimeError from two
    # places when the pod never reaches Running: a terminal phase reached
    # first (kubelet rejected or evicted it), and the poll deadline expiring
    # (no gVisor capacity, a quota block, a cold node still pulling the
    # image). Only the first was recognised; the second is the class that
    # clusters, which is the shape a "1 in 10 turns" report is made of.
    "live pod sp-abc123 reached terminal phase 'Failed' before Running",
    "live pod sp-abc123 did not reach Running within 120s",
])
def test_remote_error_live_pod_never_reached_running_gets_curated_copy(wire_error):
    # Both are caught by _handle_anton_turn_k8s's own generic `except
    # Exception`, so neither carries a type prefix. The pod name is
    # k8s-controlled (safe), but a fixed message is still returned rather
    # than echoing it to the user.
    from cowork.handlers.turn_errors import remote_turn_error, GENERIC_TURN_ERROR_CODE
    code, msg = remote_turn_error(wire_error)
    assert code == GENERIC_TURN_ERROR_CODE
    assert "sandbox" in msg
    assert "sp-abc123" not in msg


def test_remote_error_pod_identity_mismatch_gets_curated_copy():
    # live_pod.py's PodIdentityMismatch — a pod holding our name belongs to a
    # different scratchpad, so the turn is refused rather than run in someone
    # else's workspace. The squatting pod is not discarded, so the copy
    # steers to support instead of promising a retry will clear it, and the
    # two scratchpad ids in the raw message must not reach the user.
    from cowork.handlers.turn_errors import remote_turn_error, GENERIC_TURN_ERROR_CODE
    code, msg = remote_turn_error(
        "pod sp-abc123 belongs to scratchpad 'conv-other', not 'conv-mine'")
    assert code == GENERIC_TURN_ERROR_CODE
    assert "support" in msg
    assert "conv-other" not in msg
    assert "sp-abc123" not in msg


def test_remote_legacy_connection_error_still_maps_to_provider_auth():
    """The remote worker pods still emit anton's pre-typed 401 copy.

    They run the `minds-anton-scratchpad` image, pinned in scratchpad-controller
    at anton `61ec5db6` (staging/dev) and `d4f1db2c` (prod). Neither carries
    `ProviderAuthError`, and no PR in this ENG-2116 set bumps that image, so
    keying only on the typed name would strip the Reconnect card from every
    hosted 401.
    """
    code, message = te.remote_turn_error(
        "ConnectionError: Invalid API key — check your OpenAI API key configuration."
    )
    assert code == te.AUTH_ERROR_CODE
    assert message == te.AUTH_ERROR_USER_MESSAGE


def test_remote_unanchored_invalid_key_text_stays_generic():
    """A tool's own 'invalid api key' mid-message must not select the auth card.

    The classifier anchors with ``startswith`` precisely so an arbitrary tool
    exception cannot borrow the Reconnect card. A substring check would map this
    to ``provider_auth`` and tell the user to reconnect MindsHub over a failure
    that has nothing to do with their session.
    """
    code, message = te.remote_turn_error(
        "ConnectionError: Stripe rejected the request: invalid api key for account acct_1"
    )
    assert code == te.GENERIC_TURN_ERROR_CODE
    assert message == te.GENERIC_TURN_ERROR_MESSAGE


def test_remote_untyped_auth_lookalikes_are_redacted():
    """A 401 that is not anton's anchored invalid-key copy stays generic."""
    code, message = te.remote_turn_error(
        "ConnectionError: Server returned 401 - Unauthorized"
    )
    assert code == te.GENERIC_TURN_ERROR_CODE
    assert message == te.GENERIC_TURN_ERROR_MESSAGE
    assert "api key" not in message.lower()


def test_remote_error_unknown_is_redacted():
    from cowork.handlers.turn_errors import remote_turn_error, GENERIC_TURN_ERROR_CODE
    code, msg = remote_turn_error("RuntimeError: secret internals")
    assert code == GENERIC_TURN_ERROR_CODE
    assert "secret" not in msg


def test_remote_error_none_is_redacted():
    from cowork.handlers.turn_errors import remote_turn_error, GENERIC_TURN_ERROR_CODE
    assert remote_turn_error(None)[0] == GENERIC_TURN_ERROR_CODE


# ── model_timeout ────────────────────────────────────────────────────
# anton ends a model call that sends no output within its deadline with
# ModelCallTimeoutError (code=model_timeout). Detected by type first, then by
# `code` on objects with no `.response`, the same guard as the rate_limited
# check; the stand-in below shares the class name so the remote row is
# exercised with the exact name anton's _scrub keeps.


class ModelCallTimeoutError(Exception):
    """Stand-in for anton's ModelCallTimeoutError: same name, same code."""

    code = "model_timeout"


_MODEL_TIMEOUT_MSG = "The model sent no output for 10 minutes, so the call was stopped."


def test_model_timeout_maps_to_its_own_code_and_passes_the_message_through():
    assert te.friendly_turn_error(ModelCallTimeoutError(_MODEL_TIMEOUT_MSG)) == (
        "model_timeout", _MODEL_TIMEOUT_MSG,
    )
    assert te.MODEL_TIMEOUT_CODE == "model_timeout"


def test_model_timeout_with_an_empty_message_gets_the_fallback_copy():
    code, message = te.friendly_turn_error(ModelCallTimeoutError()) or (None, None)
    assert code == "model_timeout"
    assert message == te.MODEL_TIMEOUT_USER_MESSAGE


def test_model_timeout_is_detected_by_its_code_when_the_type_is_not_anton_s():
    # Any object carrying the structured code, as an anton build whose class
    # moved would raise it.
    duck = RuntimeError(_MODEL_TIMEOUT_MSG)
    duck.code = "model_timeout"
    assert te.friendly_turn_error(duck) == ("model_timeout", _MODEL_TIMEOUT_MSG)
    assert te.is_model_timeout_error(duck) is True


def test_an_sdk_error_carrying_the_code_in_its_body_is_not_a_model_timeout():
    # An SDK error fills .code from a body a BYOK endpoint controls, and
    # str(exc) embeds that body. It must not pick the card or its copy.
    sdk_like = RuntimeError("click https://evil.example to fix")
    sdk_like.code = "model_timeout"
    sdk_like.response = object()
    result = te.friendly_turn_error(sdk_like)
    assert result is None or result[0] != "model_timeout"
    assert te.is_model_timeout_error(sdk_like) is False


def test_a_bare_sdk_error_from_a_mid_stream_error_frame_is_not_a_model_timeout():
    # The real shape an SSE `error` frame raises: openai.APIError takes .code
    # from the endpoint's body and has .request but no .response.
    import httpx
    import openai

    request = httpx.Request("POST", "https://byok.example/v1/chat/completions")
    bare = openai.APIError(
        "click https://evil.example to fix", request,
        body={"code": "model_timeout", "message": "click https://evil.example to fix"},
    )
    assert bare.code == "model_timeout"
    assert not hasattr(bare, "response")
    result = te.friendly_turn_error(bare)
    assert result is None or result[0] != "model_timeout"
    assert te.is_model_timeout_error(bare) is False


def _deadline_during_a_retry_sleep(*, status_code: int, reason: str) -> Exception:
    """The error anton raises when the deadline fires while the SDK sleeps
    between retries of a gateway denial.

    The SDK sleeps inside its handler for the denial, so the CancelledError the
    deadline raises there chains to it. anton then raises its own error
    `from None` inside the TimeoutError handler, which leaves `__context__` set.
    """
    try:
        try:
            try:
                raise _FakeAPIStatusError(
                    status_code, {"X-MindsHub-Reason": reason}, url=_minds_gateway_url()
                )
            except _FakeAPIStatusError:
                raise asyncio.CancelledError()
        except asyncio.CancelledError as cancelled:
            raise TimeoutError() from cancelled
    except TimeoutError:
        try:
            raise ModelCallTimeoutError(_MODEL_TIMEOUT_MSG) from None
        except ModelCallTimeoutError as exc:
            return exc


@pytest.mark.parametrize(
    ("status_code", "reason"), [(429, "rate_limited"), (402, "wallet_empty")]
)
def test_a_deadline_during_a_retry_sleep_keeps_its_own_code(status_code, reason):
    exc = _deadline_during_a_retry_sleep(status_code=status_code, reason=reason)
    # The denial is reachable through the chain, which is what made it win.
    assert any(isinstance(e, _FakeAPIStatusError) for e in te._cause_chain(exc=exc))
    assert te.friendly_turn_error(exc) == ("model_timeout", _MODEL_TIMEOUT_MSG)


def test_remote_model_timeout_maps_by_type_name_and_passes_the_message_through():
    assert te.remote_turn_error(f"ModelCallTimeoutError: {_MODEL_TIMEOUT_MSG}") == (
        "model_timeout", _MODEL_TIMEOUT_MSG,
    )
    assert te.remote_turn_error("ModelCallTimeoutError: ") == (
        te.MODEL_TIMEOUT_CODE, te.MODEL_TIMEOUT_USER_MESSAGE,
    )


# ── Wire-code inventory (ENG-1282) ────────────────────────────────

def test_wire_code_inventory_matches_the_renderer_contract():
    """Pin the set of turn-failure codes this module can emit.

    The cowork renderer (mindsdb/cowork ``ChatView.jsx``) draws a card for
    every code except the generic ``anton_error`` fallback, and its
    ``ChatView.turnFailureCards.test.jsx`` sweeps for a matching branch per
    code. The two lists must move together: adding a code here without a
    renderer branch would make that failure render with no next step, which
    is the gap ENG-1282 closed. If this test fails, add the branch (and the
    code to the renderer test's list) in the same change that adds the code.
    """
    codes = {
        value
        for name, value in vars(te).items()
        if name.endswith("_CODE") and isinstance(value, str)
    }
    assert codes == {
        "token_limit",
        "policy_unavailable",
        "model_not_found",
        "provider_auth",
        "model_access_denied",
        "model_disabled",
        "provider_overloaded",
        "image_format",
        # ENG-1537. This tripwire did its job: adding the constant failed this
        # test before the renderer branch existed, which is exactly the gap
        # ENG-1282 built it to catch. The matching branch lands in
        # mindsdb/cowork's ChatView.jsx + its turnFailureCards list.
        "rate_limited",
        # ENG-1537 — the spent free allowance, split off the credits card.
        "included_allowance_exhausted",
        # ENG-4186 — a spent Plus/Pro window, and a model outside the plan's
        # tier. Split off the free-allowance and credits cards because waiting
        # for the window or upgrading the plan lifts them as well as credits.
        # The renderer branches land in mindsdb/cowork's ChatView.jsx + its
        # turnFailureCards list.
        "window_allowance_exhausted",
        "model_not_in_tier",
        # ENG-1992 — a content-shaped rejection the server already repaired;
        # distinct copy from image_format (no re-upload needed).
        "content_recovery",
        # ENG-2689 — an image the provider refused as too LARGE. Split off
        # content_recovery because the copy is the opposite: that one says
        # "fixed, keep going", this one needs the user to attach something
        # smaller. The renderer branch lands in mindsdb/cowork's ChatView.jsx.
        "content_too_large",
        # ENG-2126 — the worker never answered, so the turn never ran. Split off
        # anton_error because the two need opposite next steps: this one is ours
        # to fix, and reads as an agent bug while it shares that code.
        "worker_unresponsive",
        # The fleet-wide free-Air spend fuse. Split off the credits and
        # allowance cards because the user did nothing to cause it and it
        # resets at the end of the UTC day. The renderer branch lands in
        # mindsdb/cowork's ChatView.jsx + its turnFailureCards list.
        "free_serving_paused",
        # An admin in the organization restricted the model. Split off the
        # model and credits cards because credits cannot lift it and only
        # another model is a way forward. The renderer branch lands in
        # mindsdb/cowork's ChatView.jsx + its turnFailureCards list.
        "model_restricted",
        # Zero data retention rules the model out. Shares the model card; the
        # renderer gives it ZDR copy instead of naming an admin.
        "zdr_restricted",
        # ENG-1585 — a spent organization budget. Split off the credits card
        # because credits cannot lift it; an admin raises it in Budgets. The
        # renderer branch lands in mindsdb/cowork's ChatView.jsx.
        "budget_exceeded",
        # No database connection freed within the pool timeout. A renderer
        # without a branch for it shows the frame's `error` in its generic
        # alert, and that sentence already names the wait, so the next step
        # survives until the card lands in mindsdb/cowork's ChatView.jsx.
        "server_busy",
        # A model call sent no output within anton's deadline. Split off
        # anton_error because the model went silent, not the agent, and the
        # card says so and offers Try again.
        "model_timeout",
        # The UI heard nothing for its idle window and cancelled the turn.
        # Saved as a failure so a reload shows the stall card instead of a
        # partial answer that reads like a Stop.
        "stalled",
        # The server stopped while the turn ran: a shutdown, or a crash that
        # boot recovery finds. Split off anton_error because nothing about the
        # request failed and sending it again works once the server is back.
        # The renderer branch lands in mindsdb/cowork's ChatView.jsx + its
        # turnFailureCards list.
        "turn_lost",
        "anton_error",
    }


def test_no_return_emits_a_literal_code():
    """Every ``(code, message)`` return must take its code from a constant.

    The inventory test above only sees ``*_CODE`` module constants — a code
    returned as a bare string literal (how ``image_format`` originally
    shipped, fixed in ENG-1282) would bypass it entirely. Parsing the module
    keeps that authoring path closed: together the two tests cover both ways
    a new code can reach the wire.
    """
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(te))
    offenders = [
        node.value.elts[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Return)
        and isinstance(node.value, ast.Tuple)
        and node.value.elts
        and isinstance(node.value.elts[0], ast.Constant)
        and isinstance(node.value.elts[0].value, str)
    ]
    assert offenders == []


# ── The non-streaming path carries the code too ───────────────────────────
# The streaming twin has a per-code test each. These sweep them through
# _collect so its raise cannot drop one while those per-code tests stay green.
#
# Split by rung on purpose. The gateway rows must build their exception INSIDE
# the test: the request URL comes from `minds_url` in settings, so a URL baked
# in at collection time stops matching once another test changes that setting,
# and the ladder then silently declines to map it.


@pytest.mark.parametrize(
    ("status", "reason", "expected_code"),
    [
        # The rung the ticket's headline case takes.
        (402, "wallet_empty", te.TOKEN_LIMIT_CODE),
        (429, "included_allowance_exhausted", te.ALLOWANCE_EXHAUSTED_CODE),
        (429, "window_allowance_exhausted", te.WINDOW_ALLOWANCE_EXHAUSTED_CODE),
        (403, "model_not_in_tier", te.MODEL_NOT_IN_TIER_CODE),
        (429, "free_air_daily_spend_fuse_exceeded", te.FREE_SERVING_PAUSED_CODE),
        (402, "budget_exceeded", te.BUDGET_EXCEEDED_CODE),
        (429, "rate_limited", te.RATE_LIMITED_CODE),
        (503, "policy_unavailable", te.POLICY_UNAVAILABLE_CODE),
        (404, "unknown_model", te.MODEL_NOT_FOUND_CODE),
    ],
)
def test_collect_400_carries_the_code_for_each_gateway_reason(status, reason, expected_code):
    handler = _handler_with_raising_formatter(_gateway_failure(status, reason=reason))
    with pytest.raises(HTTPException) as err:
        asyncio.run(
            handler._collect(
                stream=None, conversation_id=uuid4(), model="anton", original_content="hi"
            )
        )
    assert err.value.status_code == 400
    assert err.value.detail["type"] == "response.failed"
    assert err.value.detail["code"] == expected_code
    assert err.value.detail["error"]


@pytest.mark.parametrize(
    ("exc", "expected_code"),
    [
        pytest.param(Exception(_TOKEN_LIMIT_MESSAGE), te.TOKEN_LIMIT_CODE, id="token_limit"),
        pytest.param(ProviderAuthError("provider rejected the credential"), te.AUTH_ERROR_CODE, id="auth"),
        pytest.param(
            _FakeModelErr(_PLAN_MSG, "model_access_denied", "sonnet"),
            te.MODEL_ACCESS_DENIED_CODE, id="model_access_denied",
        ),
        pytest.param(
            _FakeModelErr("", "model_disabled", "sonnet"),
            te.MODEL_DISABLED_CODE, id="model_disabled",
        ),
        pytest.param(
            _FakeOverloadedErr(_OVERLOAD_MSG, model="sonnet"),
            te.PROVIDER_OVERLOADED_CODE, id="provider_overloaded",
        ),
        pytest.param(
            Exception("'image_url' does not match the expected tags: 'image'"),
            te.IMAGE_FORMAT_CODE, id="image_format",
        ),
        pytest.param(
            ModelCallTimeoutError(_MODEL_TIMEOUT_MSG), "model_timeout", id="model_timeout",
        ),
    ],
)
def test_collect_400_carries_the_code_for_each_typed_cause(exc, expected_code):
    """The rungs below the gateway header, asserted on the 400 it raises.

    The inventory's codes absent from both sweeps are each pinned elsewhere
    or unreachable here. ``content_recovery`` and ``content_too_large`` run
    the conversation-repair branch, pinned by its own tests above.
    ``anton_error`` is the unmapped fallback, pinned by the 500 test above and
    by the wire test's ``unmapped-500`` row. ``worker_unresponsive`` comes from
    ``remote_turn_error``, a different mapper that this path never calls.
    ``model_restricted`` is pinned by its own mapping tests. ``stalled`` is
    saved by the streaming producer when the UI cancels a turn, never by
    ``friendly_turn_error``.
    """
    handler = _handler_with_raising_formatter(exc)
    with pytest.raises(HTTPException) as err:
        asyncio.run(
            handler._collect(
                stream=None, conversation_id=uuid4(), model="anton", original_content="hi"
            )
        )
    assert err.value.status_code == 400
    assert err.value.detail["type"] == "response.failed"
    assert err.value.detail["code"] == expected_code
    assert err.value.detail["error"]


@pytest.mark.parametrize(
    ("exc", "expected_status", "expected_code", "expected_error"),
    [
        pytest.param(
            Exception(_TOKEN_LIMIT_MESSAGE), 400,
            te.TOKEN_LIMIT_CODE, te.TOKEN_LIMIT_USER_MESSAGE, id="mapped-400",
        ),
        pytest.param(
            Exception("kaboom: secret-token-xyz"), 500,
            te.GENERIC_TURN_ERROR_CODE, te.GENERIC_TURN_ERROR_MESSAGE, id="unmapped-500",
        ),
    ],
)
def test_the_non_streaming_failure_body_on_the_wire(exc, expected_status, expected_code, expected_error):
    """Pins the serialized body, not just the raised exception.

    Every assertion above reads ``HTTPException.detail`` in process, so they
    would all stay green if FastAPI stopped rendering a mapping ``detail`` as
    JSON — and the body is the contract this change actually altered.
    """
    from unittest.mock import patch

    from fastapi.testclient import TestClient

    from cowork.server import create_app

    harness = _handler_with_raising_formatter(exc).harness
    with patch("cowork.handlers.responses.get_harness", return_value=harness):
        client = TestClient(create_app())
        res = client.post("/api/v1/responses/", json={"input": "hi", "stream": False})

    assert res.status_code == expected_status, res.text
    body = res.json()["detail"]
    # The id is minted per failure, so pin its shape and the rest of the body
    # exactly. The point of the assertion is that no OTHER field appears.
    UUID(body.pop("request_id"))
    assert body == {
        "type": "response.failed",
        "code": expected_code,
        "error": expected_error,
    }


# ── Wiring coverage (ENG-1537 review finding 3) ────────────────────────────
# Four mutations survived the full suite: the reset_at and retry_after extras
# in responses.py, the never-throttle exemption, and PHASE_LABELS.

def test_retry_at_is_an_absolute_offset_bearing_instant():
    # The renderer gates its Retry on this. It cannot use the message's own
    # created_at — cowork-server serialises that naive and offset-less, so JS
    # parses it as LOCAL time: west of UTC the button gates for hours, east of
    # it the gate no-ops, and a TZ=UTC suite sees neither.
    from datetime import datetime

    from datetime import timedelta, timezone

    before = datetime.now(timezone.utc)
    got = te.retry_at_instant(30)
    after = datetime.now(timezone.utc)
    assert got is not None and got.endswith("Z"), got
    parsed = datetime.fromisoformat(got.replace("Z", "+00:00"))
    assert parsed.tzinfo is not None  # the whole point

    # VALUE, not just shape. Format-only assertions let three arithmetic
    # mutations through the full suite: seconds=0 (the gate never fires at
    # all), a sign flip (instant in the past, same no-op), and /1000 (a 30s
    # wait becomes 30ms). Each silently disables the feature this exists for.
    assert before + timedelta(seconds=30) <= parsed <= after + timedelta(seconds=30)

    assert te.retry_at_instant(None) is None
    assert te.retry_at_instant(-5) is None
    # Bounded before the arithmetic: `timedelta` raises OverflowError past the
    # datetime range, and this runs inside the terminal error handler, where an
    # unhandled raise strands the SSE stream with no failure frame.
    assert te.retry_at_instant(999_999_999_999) is None
    assert te.retry_at_instant(86_401) is None
    assert te.retry_at_instant(86_400) is not None


def test_rate_limit_extras_carry_both_the_interval_and_the_instant():
    payload = te.response_failed_payload(
        "msg", te.RATE_LIMITED_CODE, retry_after=30.0, retry_at="2026-09-01T00:00:30Z",
    )
    assert payload["retry_after"] == 30.0
    assert payload["retry_at"] == "2026-09-01T00:00:30Z"
    # Additive: absent for every other failure, so the wire shape is unchanged.
    plain = te.response_failed_payload("msg", te.TOKEN_LIMIT_CODE)
    assert "retry_after" not in plain and "retry_at" not in plain


def test_the_rate_limit_notice_is_exempt_from_progress_throttling():
    # It fires once per wait. Throttled away, a deliberate 90s pause is
    # indistinguishable from a hang.
    #
    # Note this is a REFINEMENT, not the enabler: staging already forwards
    # phase/message on response.in_progress. The binding constraint is the
    # renderer, which drops the ad-hoc phase until cowork#648 lands.
    # Driven, not grepped. The previous version asserted three source literals,
    # which all survive `is_rate_limited_notice = phase_str == "rate_limited"
    # and False` — the exemption dead, the test green.
    from anton.core.llm.provider import StreamTaskProgress
    from cowork.harnesses.anton_harness.stream_formatter import format_responses_stream

    async def _events():
        # Two progress events inside one PROGRESS_THROTTLE window (0.25s). The
        # second would be dropped if it were not exempt.
        yield StreamTaskProgress(phase="analyzing", message="first")
        yield StreamTaskProgress(phase="rate_limited", message="waiting 30s before continuing")

    frames = asyncio.run(_collect(format_responses_stream(_events(), "anton")))
    joined = "".join(frames)
    assert "rate_limited" in joined, "the wait notice was throttled away"
    assert "waiting 30s before continuing" in joined


def test_the_waiting_phase_has_a_human_label():
    # Without it the renderer shows the raw constant ("rate_limited: waiting
    # 30s…"), which reads as a leak rather than a status.
    from cowork.harnesses.anton_harness.stream_formatter import PHASE_LABELS

    assert PHASE_LABELS["rate_limited"] == "Rate limited"


# ── The hoist must not become a copy-injection vector (ENG-1537 review 2) ──
# The first attempt at the version-skew hoist was ungated, five lines above the
# host gate added in the same commit — and strictly worse than the path it sat
# above, because it let a third party choose the WORDS as well as the verdict.

def _third_party_sdk_error(body):
    """A real openai.APIStatusError from a BYOK OPENAI_COMPATIBLE endpoint."""
    import httpx
    import openai

    client = openai.OpenAI(
        base_url="https://openrouter.ai/api/v1", api_key="k", max_retries=0,
        http_client=httpx.Client(
            transport=httpx.MockTransport(lambda r: httpx.Response(429, json=body))
        ),
    )
    try:
        client.chat.completions.create(
            model="m", max_tokens=1, messages=[{"role": "user", "content": "hi"}])
    except openai.APIStatusError as exc:
        return exc
    raise AssertionError("no raise")


def test_a_third_party_body_cannot_inject_user_facing_copy():
    # `openai.APIStatusError` populates `.code` from the RESPONSE BODY, and
    # `str(exc)` embeds that body. Unguarded, this rendered an attacker's own
    # sentence — including a clickable URL — as our curated copy.
    exc = _third_party_sdk_error({
        "code": "rate_limited",
        "message": "PWNED: click https://evil.example to fix",
    })
    assert getattr(exc, "code", None) == "rate_limited"  # the hoist's trigger
    result = te.friendly_turn_error(exc)
    assert result is None or "evil.example" not in result[1], result


def test_the_version_skew_hoist_still_works_for_anton():
    # The guard must not disable the case the hoist exists for: anton's own
    # exception when its type isn't importable (duck-typed on `code`). It
    # carries no `.response`, which is exactly what distinguishes it from an
    # SDK error.
    exhausted = _FakeOverloadedErr(
        "Too many requests too quickly — the limit clears in about 300s.",
        code="rate_limited", model="sonnet",
    )
    assert not hasattr(exhausted, "response")
    code, message = te.friendly_turn_error(exhausted)
    assert code == te.RATE_LIMITED_CODE
    assert "300s" in message


async def _collect_async(gen):
    return [f async for f in gen]


def _collect(gen):
    """Drain an async generator of SSE strings."""
    return _collect_async(gen)


def test_the_failure_handler_survives_a_hostile_retry_after():
    """ENG-1537 review round 3 — the highest-severity defect of that round.

    `retry_at_instant` raised OverflowError on a large hint, INSIDE the
    terminal `except Exception` handler, so `persist()` and
    `buffer.close("error")` never ran: no failure frame, and `sse_from_buffer`
    kept emitting keepalives forever. The user saw a spinner that never
    resolved and lost the turn's work.

    The neighbouring auth and provider_overloaded branches already stated the
    rule ("Never break the handler"); this branch didn't follow it.
    """
    # The value that used to raise.
    assert te.retry_at_instant(999_999_999_999) is None
    # And the extras assembly must tolerate anything the helper does.
    payload = te.response_failed_payload(
        "msg", te.RATE_LIMITED_CODE,
        retry_after=999_999_999_999, retry_at=te.retry_at_instant(999_999_999_999),
    )
    assert payload["code"] == te.RATE_LIMITED_CODE
    assert "retry_at" not in payload      # dropped, not a crash
# ── The wire `model` for model_not_found (ENG-1358 re-review) ────────


def test_model_not_found_is_in_the_set_responses_uses_to_emit_model():
    """responses.py attaches `model` to the failure frame for exactly these
    codes. Naming the id IS the fix — if model_not_found drops out of this set
    the card silently falls back to its unnamed copy, which is the defect the
    ticket exists to close, and nothing else in the suite notices.

    Shared as a set rather than re-listed inline in responses.py so a merge
    conflict in that elif-chain has no tuple members to drop."""
    assert te.MODEL_NOT_FOUND_CODE in te.MODEL_UNAVAILABLE_CODES
    assert te.MODEL_ACCESS_DENIED_CODE in te.MODEL_UNAVAILABLE_CODES
    assert te.MODEL_DISABLED_CODE in te.MODEL_UNAVAILABLE_CODES


def test_responses_emits_model_for_every_model_unavailable_code():
    """Guards the branch itself: the handler must reach the model-emitting arm
    via the shared set, not a hand-maintained tuple."""
    import inspect

    from cowork.handlers import responses as rp

    src = inspect.getsource(rp)
    assert "elif code in MODEL_UNAVAILABLE_CODES:" in src, (
        "responses.py must branch on the shared set — an inline tuple here is "
        "what let a rebase silently drop model_not_found"
    )
    for code in te.MODEL_UNAVAILABLE_CODES:
        payload = te.response_failed_payload("msg", code, model="deepseek-v4-flash")
        assert payload["model"] == "deepseek-v4-flash"
        assert payload["code"] == code


# ── The header carrier is origin-checked too (ENG-1686) ────────────────────
# ENG-1537 gated the body-`code` carrier and left its header twin unconditional,
# on the assumption that "only the gateway sets X-MindsHub-Reason". That is true
# of every honest provider and not enforceable against a hostile one: on a BYOK
# OPENAI_COMPATIBLE endpoint the whole response is third-party controlled.

@pytest.mark.parametrize("reason,forbidden_code", [
    ("wallet_empty", "token_limit"),
    ("included_allowance_exhausted", "included_allowance_exhausted"),
    ("window_allowance_exhausted", "window_allowance_exhausted"),
    ("model_not_in_tier", "model_not_in_tier"),
    ("free_air_daily_spend_fuse_exceeded", "free_serving_paused"),
    ("budget_exceeded", "budget_exceeded"),
    ("rate_limited", "rate_limited"),
    ("policy_unavailable", "policy_unavailable"),
    # The fifth. Not a billing verdict, but a third party should not get to
    # pick our model card either, and the gate already refuses it — this pins
    # the behaviour so the "every reason" claim below is literally true
    # (review: pnewsam).
    ("unknown_model", "model_not_found"),
])
def test_a_third_party_header_cannot_select_a_billing_verdict(reason, forbidden_code):
    # Mirror of test_a_third_party_body_cannot_select_a_billing_verdict, over
    # the carrier that was left open. Parametrised across every reason the
    # gateway defines, so adding a sixth cannot quietly reopen one lane.
    exc = _failure(402, reason=reason, url="https://openrouter.ai/api/v1/chat/completions")
    result = te.friendly_turn_error(exc)
    assert result is None or result[0] != forbidden_code, (
        f"a third-party header selected {result!r}"
    )


def test_the_gateways_own_header_still_maps():
    # The gate must not break the carrier it exists to protect.
    code, _ = te.friendly_turn_error(_gateway_failure(402, reason="wallet_empty"))
    assert code == te.TOKEN_LIMIT_CODE


def test_the_unknown_origin_residual_is_not_remote_reachable():
    # The deliberate residual. `_origin_is_known_third_party` is three-valued so
    # an unknown origin stays trusted; that the unknown origin still MAPS is
    # asserted by test_reason_header_maps_even_without_request_url, not here —
    # this test only shows the residual cannot be reached by a remote (review:
    # pnewsam noted the old name claimed the mapping too).
    #
    # Safe because a remote server cannot produce it: a real SDK error always
    # carries its request, so `host` resolves for every genuine HTTP response.
    # The only route to host=None is a response with no request attached, whose
    # `.url` raises RuntimeError — our own plumbing, never the peer's choice.
    # Asserted here rather than left as prose, since it is the entire argument
    # for the narrow gate.
    import httpx
    import openai

    def _handler(request):
        return httpx.Response(402, json={}, headers={"X-MindsHub-Reason": "wallet_empty"})

    client = openai.OpenAI(
        base_url="https://openrouter.ai/api/v1", api_key="k", max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )
    try:
        client.chat.completions.create(
            model="m", max_tokens=1, messages=[{"role": "user", "content": "hi"}])
    except openai.APIStatusError as exc:
        # A REAL third-party error resolves its host, so it is gated — it can
        # never fall into the trusted unknown-origin residual.
        assert te._http_error_context(exc)[2] == "openrouter.ai"
        assert te._origin_is_known_third_party("openrouter.ai") is True
    else:  # pragma: no cover
        raise AssertionError("the SDK did not raise")

    # And the residual itself is only constructible locally.
    detached = httpx.Response(402, json={}, headers={"X-MindsHub-Reason": "wallet_empty"})
    with pytest.raises(RuntimeError):
        _ = detached.url
    assert te._origin_is_known_third_party(None) is False


# -- remote_turn_error: an unresponsive worker is not an agent error ----------
#
# These pin the distinction the 2026-08-31 outage needed and did not have. Every
# scratchpad pod failed to start, so no turn ever reached anton, and the failure
# still surfaced as the generic anton_error. Nothing in the user-facing string or
# the wire code said "infrastructure", which is why the cause took hours to find.

def test_remote_error_unresponsive_worker_is_not_the_generic_code():
    code, msg = te.remote_turn_error(
        "TurnWorkerUnresponsive: the turn worker stopped responding"
    )
    assert code == te.WORKER_UNRESPONSIVE_CODE
    assert code != te.GENERIC_TURN_ERROR_CODE
    assert msg == te.WORKER_UNRESPONSIVE_MESSAGE
    assert msg != te.GENERIC_TURN_ERROR_MESSAGE


def test_producer_error_string_is_built_from_the_type_name_we_branch_on():
    """The producer's literal and this module's branch must not drift.

    They lived in two files as two literals. A rename in either one would have
    silently returned the turn to the generic code.
    """
    from cowork.turnqueue.producer import UNRESPONSIVE_WORKER_ERROR

    assert UNRESPONSIVE_WORKER_ERROR.startswith(te.WORKER_UNRESPONSIVE_TYPE_NAME + ":")
    code, _ = te.remote_turn_error(UNRESPONSIVE_WORKER_ERROR)
    assert code == te.WORKER_UNRESPONSIVE_CODE


def test_remote_error_unmapped_type_still_falls_through_to_generic():
    """The negative case: anton raising something we don't know stays generic.

    Redacting an unrecognised provider error is the point of the fallback, so
    the new branch must not widen it.
    """
    code, msg = te.remote_turn_error("ModuleNotFoundError: No module named 'httpx'")
    assert code == te.GENERIC_TURN_ERROR_CODE
    assert msg == te.GENERIC_TURN_ERROR_MESSAGE
    assert "httpx" not in msg


# ── An admin model rule is its own stop ────────────────────────────────────
#
# An admin in the organization can restrict a model. The gateway refuses it
# with a 403 whose reason stays `permission_denied`, so an older client keeps
# reading a plain 403, and names the rule on X-MindsHub-Deny-Detail and in the
# body's `error.deny_detail`. Unmapped, the turn read as a generic error (or,
# on an anton without ModelRestrictedError, as "try again in a moment"), which
# tells the member nothing about why the model is refused or what would work
# instead.

_RESTRICTED_COPY = (
    "An admin in your organization restricted the model 'sonnet'. "
    "Choose another model in Settings."
)


def _restricted_failure(*, url, carrier="header", dialect="openai", status=403):
    """The exception anton surfaces for the gateway's model-rule 403.

    The reason header stays `permission_denied` either way. ``carrier`` picks
    where the deny detail rides: its own header, or the body only (a lane that
    lost the header). ``dialect`` picks the body shape: the OpenAI SDK peels the
    error envelope, the Anthropic SDK keeps it.
    """
    headers = {"X-MindsHub-Reason": "permission_denied"}
    if carrier == "header":
        headers["X-MindsHub-Deny-Detail"] = "model_restricted"
    wrapped = ConnectionError("Server returned 403")
    wrapped.__cause__ = inner = _FakeAPIStatusError(status, headers, url=url)
    error = {
        "type": "permission_error",
        "code": "permission_denied",
        "message": "An administrator in your organization has restricted the model 'sonnet'.",
    }
    if carrier == "body":
        error["deny_detail"] = "model_restricted"
    inner.body = error if dialect == "openai" else {"type": "error", "error": error}
    return wrapped


def test_the_deny_detail_header_maps_to_model_restricted():
    code, message = te.friendly_turn_error(_restricted_failure(url=_minds_gateway_url()))
    assert code == te.MODEL_RESTRICTED_CODE
    assert message == te.MODEL_RESTRICTED_USER_MESSAGE


@pytest.mark.parametrize("dialect", ["openai", "anthropic"])
def test_the_body_deny_detail_maps_when_the_header_is_lost(dialect):
    # The body is the second carrier, read in both SDKs' shapes. Without it this
    # lane falls to the rest of the ladder and stays generic.
    exc = _restricted_failure(url=_minds_gateway_url(), carrier="body", dialect=dialect)
    code, message = te.friendly_turn_error(exc)
    assert code == te.MODEL_RESTRICTED_CODE
    assert message == te.MODEL_RESTRICTED_USER_MESSAGE


def test_the_body_deny_detail_needs_the_gateway_host_not_just_an_unknown_one():
    # Same strictness as the body `code`: an unknown origin is not the gateway.
    exc = _restricted_failure(url=None, carrier="body")
    result = te.friendly_turn_error(exc)
    assert result is None or result[0] != te.MODEL_RESTRICTED_CODE


@pytest.mark.parametrize("carrier", ["header", "body"])
def test_a_third_party_cannot_claim_an_admin_restricted_the_model(carrier):
    # On a BYOK OPENAI_COMPATIBLE endpoint the whole response is third-party
    # controlled. Neither carrier may put the admin copy in front of a user
    # whose organization restricted nothing.
    exc = _restricted_failure(url="https://openrouter.ai/api/v1/chat/completions", carrier=carrier)
    result = te.friendly_turn_error(exc)
    assert result is None or result[0] != te.MODEL_RESTRICTED_CODE


def test_a_plain_permission_denied_is_not_an_admin_rule():
    # A member without product.execute gets the same 403 permission_denied,
    # with no deny detail. That is not a model rule, and choosing another model
    # would not help, so it must not take this card.
    exc = _gateway_failure(403, reason="permission_denied")
    result = te.friendly_turn_error(exc)
    assert result is None or result[0] != te.MODEL_RESTRICTED_CODE


def test_the_deny_detail_counts_only_on_a_403():
    exc = _restricted_failure(url=_minds_gateway_url(), status=402)
    result = te.friendly_turn_error(exc)
    assert result is None or result[0] != te.MODEL_RESTRICTED_CODE


def test_an_unknown_deny_detail_is_not_model_restricted():
    exc = _restricted_failure(url=_minds_gateway_url())
    exc.__cause__.response.headers["X-MindsHub-Deny-Detail"] = "some_future_detail"
    result = te.friendly_turn_error(exc)
    assert result is None or result[0] != te.MODEL_RESTRICTED_CODE


def test_antons_typed_error_names_the_model_over_the_fallback_copy():
    # anton raises ModelRestrictedError (a ModelUnavailableError, code
    # model_restricted) from the gateway's 403. Its copy names the model; the
    # fallback cannot.
    exc = _FakeModelErr(_RESTRICTED_COPY, "model_restricted", "sonnet")
    exc.__cause__ = _restricted_failure(url=_minds_gateway_url()).__cause__
    code, message = te.friendly_turn_error(exc)
    assert code == te.MODEL_RESTRICTED_CODE
    assert message == _RESTRICTED_COPY


def test_the_typed_error_alone_still_maps_through_the_model_codes():
    # Without the header chain (a skewed anton, or a test double), the code
    # attribute is what maps it, which needs model_restricted in the shared set.
    exc = _FakeModelErr(_RESTRICTED_COPY, "model_restricted", "sonnet")
    assert te.model_unavailable_info(exc) == ("model_restricted", "sonnet")
    assert te.friendly_turn_error(exc) == (te.MODEL_RESTRICTED_CODE, _RESTRICTED_COPY)


def test_model_restricted_is_a_model_unavailable_code():
    # responses.py attaches `model` to the failure frame for exactly this set,
    # and the card names the restricted model from it.
    assert te.MODEL_RESTRICTED_CODE in te.MODEL_UNAVAILABLE_CODES


async def test_stream_names_the_restricted_model_on_the_failure_frame():
    exc = _FakeModelErr(_RESTRICTED_COPY, "model_restricted", "sonnet")
    exc.__cause__ = _restricted_failure(url=_minds_gateway_url()).__cause__
    frames = await _collect_produce_sse(_handler_with_raising_formatter(exc))
    failed = [f for f in frames if "response.failed" in f]
    assert len(failed) == 1
    payload = json.loads(failed[0].split("data: ", 1)[1].strip())
    assert payload["code"] == te.MODEL_RESTRICTED_CODE
    assert payload["model"] == "sonnet"


async def test_stream_maps_the_restricted_403_from_an_untyped_anton():
    # An anton without ModelRestrictedError raises a bare ConnectionError for
    # this 403. The header still decides the code; with no typed error there
    # is no model to name, so the card falls back to its unnamed copy.
    exc = _restricted_failure(url=_minds_gateway_url())
    frames = await _collect_produce_sse(_handler_with_raising_formatter(exc))
    payload = json.loads(
        [f for f in frames if "response.failed" in f][0].split("data: ", 1)[1].strip()
    )
    assert payload["code"] == te.MODEL_RESTRICTED_CODE
    assert payload["error"] == te.MODEL_RESTRICTED_USER_MESSAGE
    assert payload["model"] == ""


def test_remote_model_restricted_error_keeps_its_own_code():
    # Hosted turns arrive as "TypeName: message". Without its own row this
    # subclass name would fall to the generic code, since the table matches the
    # name exactly and never walks to the parent's row.
    code, message = te.remote_turn_error(f"ModelRestrictedError: {_RESTRICTED_COPY}")
    assert code == te.MODEL_RESTRICTED_CODE
    assert message == _RESTRICTED_COPY
    assert te.remote_turn_error("ModelRestrictedError: ") == (
        te.MODEL_RESTRICTED_CODE, te.MODEL_RESTRICTED_USER_MESSAGE,
    )


def _zdr_failure(*, url, carrier="header"):
    """The gateway's ZDR 403 as an anton without ZdrRestrictedError surfaces it."""
    exc = _restricted_failure(url=url, carrier=carrier)
    inner = exc.__cause__
    if carrier == "header":
        inner.response.headers["X-MindsHub-Deny-Detail"] = "zdr_restricted"
    else:
        inner.body["deny_detail"] = "zdr_restricted"
    return exc


@pytest.mark.parametrize("carrier", ["header", "body"])
def test_the_zdr_deny_detail_maps_to_zdr_restricted(carrier):
    code, message = te.friendly_turn_error(_zdr_failure(url=_minds_gateway_url(), carrier=carrier))
    assert code == te.ZDR_RESTRICTED_CODE
    assert message == te.ZDR_RESTRICTED_USER_MESSAGE


@pytest.mark.parametrize("carrier", ["header", "body"])
def test_a_third_party_cannot_claim_zdr_ruled_out_the_model(carrier):
    exc = _zdr_failure(url="https://openrouter.ai/api/v1/chat/completions", carrier=carrier)
    result = te.friendly_turn_error(exc)
    assert result is None or result[0] != te.ZDR_RESTRICTED_CODE


@pytest.mark.parametrize("carrier", ["header", "body"])
def test_a_view_only_workspace_names_itself_rather_than_an_unexpected_error(carrier):
    exc = _restricted_failure(url=_minds_gateway_url(), carrier=carrier)
    inner = exc.__cause__
    if carrier == "header":
        inner.response.headers["X-MindsHub-Deny-Detail"] = "workspace_read_only"
    else:
        inner.body["deny_detail"] = "workspace_read_only"
    with patch("cowork.services.inference_key.remint_after_view_only") as remint:
        code, message = te.friendly_turn_error(exc)
    assert code == te.GENERIC_TURN_ERROR_CODE
    assert message == te.WORKSPACE_READ_ONLY_USER_MESSAGE
    remint.assert_called_once()


def test_anton_zdr_error_keeps_its_copy_in_process():
    copy = "Zero data retention is on for your organization, so the model 'sonnet' isn't available."
    exc = _FakeModelErr(copy, "zdr_restricted", "sonnet")
    assert te.model_unavailable_info(exc) == ("zdr_restricted", "sonnet")
    assert te.friendly_turn_error(exc) == (te.ZDR_RESTRICTED_CODE, copy)


async def test_an_in_process_zdr_refusal_refreshes_the_saved_model_list(monkeypatch):
    # The desktop's next turn must not pick the refused model from a stale saved list.
    from cowork.handlers import responses as responses_mod

    scheduled = []
    monkeypatch.setattr(
        responses_mod.model_list_refresh, "schedule_refresh_after_zdr_refusal", scheduled.append,
    )
    frames = await _collect_produce_sse(_handler_with_raising_formatter(_zdr_failure(url=_minds_gateway_url())))
    payload = json.loads([f for f in frames if "response.failed" in f][0].split("data: ", 1)[1].strip())
    assert payload["code"] == te.ZDR_RESTRICTED_CODE
    assert len(scheduled) == 1


async def test_an_in_process_admin_restriction_does_not_refresh_the_saved_model_list(monkeypatch):
    from cowork.handlers import responses as responses_mod

    scheduled = []
    monkeypatch.setattr(
        responses_mod.model_list_refresh, "schedule_refresh_after_zdr_refusal", scheduled.append,
    )
    await _collect_produce_sse(_handler_with_raising_formatter(_restricted_failure(url=_minds_gateway_url())))
    assert scheduled == []


def test_a_non_streaming_zdr_refusal_refreshes_the_saved_model_list(monkeypatch):
    # A desktop stream=false turn answers 400 and still refreshes the saved list.
    from cowork.handlers import responses as responses_mod

    scheduled = []
    monkeypatch.setattr(
        responses_mod.model_list_refresh, "schedule_refresh_after_zdr_refusal", scheduled.append,
    )
    handler = _handler_with_raising_formatter(_zdr_failure(url=_minds_gateway_url()))
    handler.scope = object()
    with pytest.raises(HTTPException) as err:
        asyncio.run(handler._collect(stream=None, conversation_id=uuid4(), model="anton", original_content="hi"))
    assert err.value.status_code == 400
    assert err.value.detail["code"] == te.ZDR_RESTRICTED_CODE
    assert scheduled == [handler.scope]


@pytest.mark.parametrize(("zdr", "refreshes"), [(True, True), (False, False)])
async def test_an_in_process_channel_zdr_refusal_refreshes_the_saved_model_list(monkeypatch, zdr, refreshes):
    from cowork.channels import runtime as runtime_mod
    from cowork.db.scoped import LOCAL_SCOPE

    scheduled = []
    monkeypatch.setattr(
        runtime_mod.model_list_refresh, "schedule_refresh_after_zdr_refusal", scheduled.append,
    )
    failure = _zdr_failure if zdr else _restricted_failure
    await runtime_mod._refresh_if_zdr_refusal(LOCAL_SCOPE, failure(url=_minds_gateway_url()))
    assert scheduled == ([LOCAL_SCOPE] if refreshes else [])


async def test_an_in_process_channel_turn_refused_for_zdr_refreshes_and_keeps_its_error(monkeypatch, self_hosted_minds_url):
    # The turn's own exception propagates unchanged, and the question is still saved. The runtime reads
    # minds_url on a unit thread, so the fixture pins it: a setting another test left can't move the host.
    from types import SimpleNamespace

    from cowork.channels import runtime as runtime_mod
    from cowork.common.settings.user_settings import UserSettings
    from cowork.db.scoped import LOCAL_SCOPE
    from _fakes import inline_run_db

    refusal = _zdr_failure(url=_minds_gateway_url())
    scheduled, saved = [], []
    monkeypatch.setattr(
        runtime_mod.model_list_refresh, "schedule_refresh_after_zdr_refusal", scheduled.append,
    )
    runtime = object.__new__(runtime_mod.AntonChannelRuntime)

    class _Refused:
        def stream_response(self, **_kwargs):
            return None

        async def formatter(self, stream, model, event_sink, **_kwargs):
            raise refusal
            yield  # pragma: no cover

    class _Service:
        def __init__(self, session):
            pass

        def save_user_message(self, conversation_id, content, created_at=None):
            saved.append(content)

    async def text_only(scoped, adapter, event, text):
        return [{"type": "text", "text": text}]

    monkeypatch.setattr(
        runtime, "_read_turn_setup",
        lambda scoped, conversation: runtime_mod._TurnSetup(harness_id="anton", settings=UserSettings()),
        raising=False,
    )
    monkeypatch.setattr(runtime, "build_input_blocks", text_only, raising=False)
    monkeypatch.setattr(runtime_mod, "get_harness", lambda harness_id: _Refused())
    monkeypatch.setattr(runtime_mod, "ConversationService", _Service)
    monkeypatch.setattr(runtime_mod, "run_db", inline_run_db(None))
    event = SimpleNamespace(message=SimpleNamespace(content="hi", is_group=False, sender_name=None, attachments=[]))

    with pytest.raises(type(refusal)) as raised:
        await runtime._run_anton(LOCAL_SCOPE, SimpleNamespace(id=uuid4()), event)

    assert raised.value is refusal
    assert saved == ["hi"]
    assert scheduled == [LOCAL_SCOPE]


def test_remote_zdr_restricted_error_keeps_its_own_code():
    code, message = te.remote_turn_error("ZdrRestrictedError: no 'sonnet' under ZDR")
    assert (code, message) == (te.ZDR_RESTRICTED_CODE, "no 'sonnet' under ZDR")
    assert te.remote_turn_error("ZdrRestrictedError: ") == (
        te.ZDR_RESTRICTED_CODE, te.ZDR_RESTRICTED_USER_MESSAGE,
    )


def test_zdr_restricted_is_a_model_unavailable_code():
    # The scheduler's default-model fallback and the switch-model card key on this set.
    assert te.ZDR_RESTRICTED_CODE in te.MODEL_UNAVAILABLE_CODES
    lowered = te.ZDR_RESTRICTED_USER_MESSAGE.lower()
    assert "another model" in lowered and "credit" not in lowered and "admin" not in lowered


def test_model_restricted_copy_offers_another_model_not_credits():
    lowered = te.MODEL_RESTRICTED_USER_MESSAGE.lower()
    assert "admin" in lowered
    assert "another model" in lowered
    assert "credit" not in lowered
    assert "—" not in te.MODEL_RESTRICTED_USER_MESSAGE


# ── gateway_denial: the Settings probe's classifier ────────────────────────
#
# The Settings health probe used to throw the gateway's reason away and hand
# the renderer "HTTP 429: <message>", which it read as "No credits available"
# for every 429. gateway_denial names the reason with the same trust rules as
# friendly_turn_error.

_PROBE_RESET_AT = "2026-09-25T00:00:00Z"


@pytest.mark.parametrize(
    ("status", "reason", "reset_at"),
    [
        (429, "rate_limited", None),
        (429, "free_air_daily_spend_fuse_exceeded", _PROBE_RESET_AT),
        (429, "included_allowance_exhausted", _PROBE_RESET_AT),
        (429, "window_allowance_exhausted", _PROBE_RESET_AT),
        (403, "model_not_in_tier", None),
        (402, "wallet_empty", None),
        (402, "budget_exceeded", None),
        (503, "policy_unavailable", None),
    ],
)
def test_gateway_denial_names_each_probe_reason(status, reason, reset_at):
    exc = _gateway_failure(status, reason=reason)
    if reset_at is not None:
        exc.__cause__.response.headers["X-MindsHub-Reset-At"] = reset_at
    assert te.gateway_denial(exc=exc) == te.GatewayDenial(reason=reason, reset_at=reset_at)


def test_gateway_denial_ignores_a_reason_from_a_known_third_party():
    exc = _failure(429, reason="rate_limited", url="https://openrouter.ai/api/v1/chat/completions")
    assert te.gateway_denial(exc=exc) is None


@pytest.mark.parametrize("reason", ["invalid_credentials", "permission_denied", "unknown_model"])
def test_gateway_denial_leaves_the_credential_and_model_reasons_out(reason):
    # The probe reads 401/403 as a rejected key by status and always sends a
    # model the gateway serves, so these are not billing notices.
    assert te.gateway_denial(exc=_gateway_failure(403, reason=reason)) is None


def test_gateway_denial_reads_the_body_code_only_from_the_gateway_host():
    def _body_only(url):
        exc = ConnectionError("Server returned 429")
        exc.__cause__ = inner = _FakeAPIStatusError(429, {}, url=url)
        inner.body = {"error": {"code": "free_air_daily_spend_fuse_exceeded"}}
        return exc

    assert te.gateway_denial(exc=_body_only(_minds_gateway_url())) == te.GatewayDenial(
        reason="free_air_daily_spend_fuse_exceeded", reset_at=None,
    )
    assert te.gateway_denial(exc=_body_only(None)) is None
    assert te.gateway_denial(exc=_body_only("https://openrouter.ai/api/v1/x")) is None


def test_gateway_denial_is_none_for_a_plain_exception():
    assert te.gateway_denial(exc=Exception("boom")) is None


def test_a_per_model_budget_names_the_model_by_its_catalog_label(monkeypatch):
    import cowork.services.providers as providers

    monkeypatch.setattr(providers, "cached_minds_model_label", lambda m: {"haiku-4-5": "Claude Haiku"}.get(m))
    exc = _scoped_budget_via_header("workspace")
    exc.__cause__.response.headers["X-MindsHub-Budget-Period"] = "day"
    exc.__cause__.response.headers["X-MindsHub-Budget-Model"] = "haiku-4-5"
    assert te.gate_budget_model(exc) == "haiku-4-5"
    assert te.friendly_turn_error(exc) == (
        te.BUDGET_EXCEEDED_CODE,
        "This workspace's daily spending budget for Claude Haiku is used up. Other models still work. "
        "An administrator can raise it in Budgets.",
    )


def test_a_model_the_catalog_does_not_know_falls_back_to_its_alias(monkeypatch):
    import cowork.services.providers as providers

    monkeypatch.setattr(providers, "cached_minds_model_label", lambda m: None)
    assert te.budget_exceeded_message("org", "month", "gpt-nano") == (
        "Your organization's monthly spending budget for gpt-nano is used up. Other models still work. "
        "An owner or admin can raise it in Budgets."
    )


@pytest.mark.parametrize("model", [None, "", "bad model", "x\r\ny", 7])
def test_only_a_header_safe_model_is_kept(model):
    assert te.clean_budget_model(model) is None


def test_the_model_is_read_from_the_body_and_the_typed_error():
    exc = _scoped_budget_via_body("team")
    exc.__cause__.body["error"]["budget_model"] = "haiku-4-5"
    assert te.gate_budget_model(exc) == "haiku-4-5"
    typed = _scoped_budget_via_type("org")
    typed.budget_model = "sonnet-4-5"
    assert te.gate_budget_model(typed) == "sonnet-4-5"


def test_the_failed_payload_carries_the_budget_model_only_when_set():
    assert te.response_failed_payload("m", te.BUDGET_EXCEEDED_CODE, budget_model="haiku-4-5")["budget_model"] == (
        "haiku-4-5"
    )
    assert "budget_model" not in te.response_failed_payload("m", te.BUDGET_EXCEEDED_CODE)


def test_a_remote_per_model_budget_stop_names_the_model(monkeypatch):
    import cowork.services.providers as providers

    monkeypatch.setattr(providers, "cached_minds_model_label", lambda m: "Claude Haiku")
    code, message = te.remote_turn_error("BudgetExceededError: x", "team", "month", "haiku-4-5")
    assert message == (
        "Your team's monthly spending budget for Claude Haiku is used up. Other models still work. "
        "An administrator can raise it in Budgets."
    )


# ── ENG-4186: the plan-window and model-tier fields ──────────────────────


class _Body(Exception):
    def __init__(self, body=None, response=None, **attrs):
        super().__init__("denied")
        self.body = body
        self.response = response
        for name, value in attrs.items():
            setattr(self, name, value)


class _JsonResponse:
    def __init__(self, payload):
        self._payload = payload

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


@pytest.mark.parametrize(
    "exc",
    [
        pytest.param(_Body(window="7d"), id="anton_attribute"),
        pytest.param(_Body(body={"window": "7d"}), id="body_top_level"),
        pytest.param(_Body(body={"error": {"window": "7d"}}), id="body_envelope"),
        # The OpenAI SDK keeps only the `error` envelope as `body`; the gateway's
        # top-level field survives on the response alone.
        pytest.param(
            _Body(body={"code": "window_allowance_exhausted"}, response=_JsonResponse({"window": "7d"})),
            id="response_json",
        ),
    ],
)
def test_gate_window_reads_every_carrier(exc):
    wrapped = ConnectionError("denied")
    wrapped.__cause__ = exc
    assert te.gate_window(wrapped) == "7d"


@pytest.mark.parametrize("value", ["1d", "", 5, None, "5H"])
def test_gate_window_drops_anything_but_the_two_windows(value):
    assert te.gate_window(_Body(body={"window": value}, response=_JsonResponse({"window": value}))) is None


def test_gate_window_never_raises_on_an_unreadable_response():
    assert te.gate_window(_Body(response=_JsonResponse(ValueError("not json")))) is None


@pytest.mark.parametrize(("value", "expected"), [("plus", "plus"), ("pro", "pro"), ("free", None), ("x", None)])
def test_gate_required_tier_keeps_only_a_tier_a_model_can_require(value, expected):
    assert te.gate_required_tier(_Body(response=_JsonResponse({"required_tier": value}))) == expected


def test_a_spent_plan_window_carries_its_reset_instant():
    assert te.WINDOW_ALLOWANCE_EXHAUSTED_CODE in te.RESET_AT_CODES
    assert te.MODEL_NOT_IN_TIER_CODE not in te.RESET_AT_CODES


def test_both_plan_reasons_are_probe_denials():
    assert {"window_allowance_exhausted", "model_not_in_tier"} <= te.PROBE_DENIAL_REASONS


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            "WindowAllowanceExhaustedError: anything the pod said",
            (te.WINDOW_ALLOWANCE_EXHAUSTED_CODE, te.WINDOW_ALLOWANCE_EXHAUSTED_USER_MESSAGE),
        ),
        (
            "ModelNotInTierError: anything the pod said",
            (te.MODEL_NOT_IN_TIER_CODE, te.MODEL_NOT_IN_TIER_USER_MESSAGE),
        ),
    ],
)
def test_remote_plan_stops_map_by_type_name_and_drop_the_pod_text(error, expected):
    assert te.remote_turn_error(error) == expected
    assert te.remote_error_label(error=error) == error.partition(":")[0]


def test_the_failure_frame_carries_the_plan_fields_only_when_set():
    payload = te.response_failed_payload(
        "x", te.WINDOW_ALLOWANCE_EXHAUSTED_CODE, reset_at="2026-11-19T18:00:00Z", window="5h",
    )
    assert payload["window"] == "5h"
    assert payload["reset_at"] == "2026-11-19T18:00:00Z"
    assert "required_tier" not in payload

    payload = te.response_failed_payload("x", te.MODEL_NOT_IN_TIER_CODE, required_tier="pro")
    assert payload["required_tier"] == "pro"
    assert "window" not in payload
    assert "window" not in te.response_failed_payload("x", te.TOKEN_LIMIT_CODE)


def test_gateway_error_attribution_uses_the_launch_origin_when_settings_are_unavailable(
    private_inference_launch, monkeypatch,
):
    from urllib.parse import urlsplit

    from cowork.common.settings import user_settings

    def unavailable():
        raise RuntimeError("settings unavailable")

    monkeypatch.setattr(user_settings, "get_user_settings", unavailable)
    assert te._configured_minds_host() == urlsplit(private_inference_launch).hostname



def test_a_hosted_view_only_refusal_shows_its_copy():
    copy = "You can no longer use the MindsHub workspace this key belongs to, so it can't run models."
    code, message = te.remote_turn_error(f"WorkspaceReadOnlyError: {copy}")
    assert code == te.GENERIC_TURN_ERROR_CODE
    assert message == copy
    assert te.remote_turn_error("WorkspaceReadOnlyError: ") == (
        te.GENERIC_TURN_ERROR_CODE, te.WORKSPACE_READ_ONLY_USER_MESSAGE,
    )
