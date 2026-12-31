"""The realtime ticket never reaches a log line through Uvicorn's own records."""
from __future__ import annotations

import io
import logging

from cowork.common.logger import WebSocketQueryFilter, _add_privacy_filters
from cowork.common.structured_logging import console_handler


def _emit(handler: logging.Handler, stream: io.StringIO) -> str:
    logger = logging.getLogger("uvicorn.error.redaction_test")
    logger.propagate = False
    logger.setLevel(logging.INFO)
    logger.handlers = [handler]
    logger.info('%s - "WebSocket %s" [accepted]', "1.2.3.4:5", "/api/v1/ws?ticket=SECRET")
    logger.info('%s - "WebSocket %s" 403', "1.2.3.4:5", "/api/v1/ws?ticket=SECRET")
    logger.info('%s - "WebSocket %s" %d', "1.2.3.4:5", "/api/v1/ws?ticket=SECRET", 400)
    return stream.getvalue()


def test_ticket_is_redacted_on_the_logger_filter_path():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger = logging.getLogger("uvicorn.error.redaction_test")
    _add_privacy_filters(target=logger)
    output = _emit(handler, stream)
    assert "SECRET" not in output
    assert "/api/v1/ws?[redacted]" in output
    logger.filters.clear()


def test_ticket_is_redacted_on_the_configured_console_handler(monkeypatch):
    monkeypatch.setenv("LOG_LEVEL", "INFO")
    stream = io.StringIO()
    handler = console_handler()
    handler.setStream(stream)
    output = _emit(handler, stream)
    assert "SECRET" not in output
    assert any(isinstance(f, WebSocketQueryFilter) for f in handler.filters)


def test_the_voice_relay_ticket_is_redacted_too():
    """ENG-6109: the speech relay's ticket travels in its handshake's query string as well."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger = logging.getLogger("uvicorn.error.relay_redaction_test")
    logger.propagate = False
    logger.setLevel(logging.INFO)
    logger.handlers = [handler]
    _add_privacy_filters(target=logger)
    logger.info('%s - "WebSocket %s" [accepted]', "1.2.3.4:5", "/api/v1/voice/relay?ticket=RELAYSECRET.KEY")
    logger.info('%s - "WebSocket %s" %d', "1.2.3.4:5", "/api/v1/voice/relay?ticket=RELAYSECRET.KEY", 403)
    output = stream.getvalue()
    assert "RELAYSECRET" not in output and "KEY" not in output
    assert "/api/v1/voice/relay?[redacted]" in output
    logger.filters.clear()
