"""A tool step a hook reports late, through the append path that projects the Agents row and the measurement clock.

Both readers ask ``events.ran_late``, as a fact's cited run does, so a late flag added there reaches all of them.
"""

import pytest

from cowork.factory import measurement_timing, session_state
from cowork.factory.event_stream import append_event
from tests.factory.test_measurement_timing import EVENT, when


@pytest.fixture
def emit(measurement_store, factory_work_item_project):
    """Append a hook event of the launched Claude Code tab, ``seconds`` after its launch."""
    def append(kind: str, seconds: float, **data) -> None:
        append_event(db_uri=measurement_store.db_uri, event=EVENT.validate_python({
            "user_id": "owner", "project_id": factory_work_item_project, "session_id": "tab",
            "harness": "claude_code", "source": "hook", "kind": kind, "at": when(seconds), "data": data,
        }))

    return append


@pytest.fixture
def store(measurement_store, emit):
    """The tab after its first turn ended, so its Agents row is Idle and no clock runs."""
    emit("turn.started", 0, turn_index=0, opened_by="user")
    emit("turn.ended", 10, turn_index=0, reason="stop")
    assert _state(measurement_store) == "idle"
    return measurement_store


def _state(store) -> str:
    (state,), = store.rows(sql="SELECT projection ->> 'state' FROM factory_session_rows")
    return state


def _turn_tools(store) -> list[tuple]:
    """Each turn's tool counts, read as Python on either database (``stored_json``)."""
    rows = store.rows(sql="SELECT turn_index, tool_calls FROM factory_turn_rollups ORDER BY turn_index")
    return [(turn_index, store.stored_json(tool_calls)) for turn_index, tool_calls in rows]


@pytest.mark.parametrize("flag", ["after_process_exit", "after_conversation_end", "after_turn_end"])
def test_a_late_step_leaves_the_row_idle_and_counts_in_the_turn_it_ran_in(store, emit, flag):
    emit("tool.used", 15, tool_name="Read", success=True, **{flag: True})
    assert _state(store) == "idle"
    assert _turn_tools(store) == [(0, {"Read": 1})]


def test_a_step_in_time_after_the_turn_opens_work_and_counts_in_no_ended_turn(store, emit):
    emit("tool.used", 15, tool_name="Read", success=True)
    assert _state(store) == "working"
    assert _turn_tools(store) == [(0, {})]


def test_every_reader_asks_ran_late(store, emit, monkeypatch):
    """A late flag added to ``ran_late`` reaches the Agents row and the measurement clock with no change of
    their own. Here ``ran_late`` reads every step as late, so a step that carries no flag reads as late too."""
    for module in (session_state, measurement_timing):
        monkeypatch.setattr(module, "ran_late", lambda data: True, raising=False)
    emit("tool.used", 15, tool_name="Read", success=True)
    assert _state(store) == "idle"
    assert _turn_tools(store) == [(0, {"Read": 1})]
