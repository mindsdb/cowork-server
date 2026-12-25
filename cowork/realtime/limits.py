"""WebSocket limits shared by every way this server starts: cowork/cli.py and the
Dockerfile's CMD (tests/test_realtime_limits.py keeps the two equal)."""
from __future__ import annotations

# uvicorn's sans-I/O implementation (its "websockets" one is built on websockets.legacy),
# waiting for slow readers.
WS_IMPLEMENTATION = "cowork.realtime.protocol:RealtimeProtocol"
# Well under the shortest idle limit on the cloud path (Cloudflare, about 100 s).
WS_PING_INTERVAL_S = 20.0
WS_PING_TIMEOUT_S = 20.0
# uvicorn's default is 16 MiB.
WS_MAX_MESSAGE_BYTES = 1024 * 1024
# A browser cannot see protocol pings, so the client pings after this much silence.
CLIENT_HEARTBEAT_S = 25


def uvicorn_ws_options() -> dict[str, object]:
    return {
        "ws": WS_IMPLEMENTATION,
        "ws_ping_interval": WS_PING_INTERVAL_S,
        "ws_ping_timeout": WS_PING_TIMEOUT_S,
        "ws_max_size": WS_MAX_MESSAGE_BYTES,
    }
