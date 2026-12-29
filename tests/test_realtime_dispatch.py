"""Which feature takes a frame of the realtime connection."""
from __future__ import annotations

import json

import pytest

from cowork.realtime import dispatch
from cowork.realtime.connection import Connection


@pytest.fixture
def heard(monkeypatch):
    monkeypatch.setattr(dispatch, "_handlers", {})
    heard: list = []
    dispatch.register("a.", lambda _c, m: heard.append(("a", m["type"])), lambda _c: heard.append(("a", "closed")))
    dispatch.register("b.", lambda _c, m: heard.append(("b", m["type"])), lambda _c: heard.append(("b", "closed")))
    return heard


@pytest.fixture
def connection():
    return Connection(websocket=None, principal=None, origin="", opened_at=0.0, lease_expires_at=0.0)


async def test_a_message_goes_to_the_feature_its_type_names(heard, connection):
    await dispatch.dispatch(connection, '{"type": "b.open"}')
    await dispatch.dispatch(connection, '{"type": "a.open"}')
    assert heard == [("b", "b.open"), ("a", "a.open")]


@pytest.mark.parametrize("frame", ["{", "[]", "1", "{}", '{"type": 1}', '{"type": "c.open"}', b"\x01", "[" * 100_000])
async def test_a_frame_nobody_knows_is_dropped(heard, connection, frame):
    await dispatch.dispatch(connection, frame)
    assert heard == []


async def test_one_features_bug_leaves_the_connection_and_the_others_alone(heard, connection, caplog):
    def broken(*_args):
        raise RuntimeError("no")

    dispatch._handlers.clear()
    dispatch.register("x.", broken, broken)
    dispatch.register("a.", lambda _c, m: heard.append(m["type"]), lambda _c: heard.append("closed"))
    await dispatch.dispatch(connection, json.dumps({"type": "x.y"}))
    await dispatch.dispatch(connection, json.dumps({"type": "a.y"}))
    dispatch.closed(connection)
    assert heard == ["a.y", "closed"]
    assert [r.event for r in caplog.records if r.levelname == "ERROR"] == ["ws_message_failed"] * 2
