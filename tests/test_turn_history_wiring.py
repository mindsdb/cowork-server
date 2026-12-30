"""Every path that collects tool rows must also hand them to the DB.

Four independent paths reach save_assistant_turn with a turn's tool rows, and
ENG-1808 happened precisely because one of them was added later and forgotten:
the in-process paths carried rows from ENG-742 onward while _produce_remote —
the only path a SaaS deployment ever uses — silently did not.

These properties have no observable form in a unit test (they are about which
call site exists, not about behaviour), which is why this file inspects source,
mirroring tests/test_harness_autopublish_wiring.py. Assertions are normalized
(comments stripped, whitespace collapsed) and check the smallest distinctive
fragment, so a differently-formatted implementation stays green.
"""
from __future__ import annotations

import inspect
import io
import re
import textwrap
import tokenize

import pytest

from cowork.channels import runtime as rt
from cowork.handlers import _turn_history
from cowork.handlers import responses as r
from cowork.turnqueue import remote_turn


def _norm(obj) -> str:
    """Source with comments removed and whitespace collapsed.

    Comments are stripped through the tokenizer rather than a regex because the
    code here is heavily commented and prose mentioning `tool_rows=` would
    otherwise read as a real call-site argument.
    """
    src = textwrap.dedent(inspect.getsource(obj))
    lines = src.splitlines()
    for token in tokenize.generate_tokens(io.StringIO(src).readline):
        if token.type == tokenize.COMMENT:
            row, col = token.start
            lines[row - 1] = lines[row - 1][:col]
    return re.sub(r"\s+", " ", "\n".join(lines))


# `_run_remote_turn`'s source includes its nested `replies_as_stream_events`
# and `persist`, which is where the remote turn's history flow lives.
PERSISTERS = [
    pytest.param(r.ResponsesHandler._run_turn, id="in-process-streaming"),
    pytest.param(r.ResponsesHandler._collect, id="in-process-non-streaming"),
    pytest.param(r.ResponsesHandler._run_remote_turn, id="remote"),
    pytest.param(rt.AntonChannelRuntime._run_anton, id="channels"),
]


@pytest.mark.parametrize("persister", PERSISTERS)
def test_collected_rows_are_passed_on(persister):
    """Collecting rows and never handing them over is exactly the ENG-1808 bug.

    Counted rather than matched on `tool_rows=`: `_collect` passes them
    positionally through `_save_assistant_turn`, so a keyword-argument check
    would fail on a path that is in fact correct. Two occurrences means the
    accumulator is both filled and forwarded.
    """
    src = _norm(persister)
    assert "turn_rows" in src, "this path does not collect tool rows at all"
    assert src.count("turn_rows") >= 2, "collected tool rows are never passed on"


@pytest.mark.parametrize("persister", PERSISTERS)
def test_rows_are_kept_out_of_the_replayable_event_log(persister):
    """The client rebuilds its UI from the events log, and tool rows are hidden
    from the UI — so the history payload must never be appended to it.

    Every collector slice-assigns into `turn_rows` and returns/breaks before the
    generic event-append, which is what this fragment pins.
    """
    assert "turn_rows[:]" in _norm(persister)


def test_remote_path_gates_rows_on_a_clean_finish():
    """Rows arrive before the terminal event and persist() also runs on failure
    and cancellation, so the gate is what keeps a torn turn text-only.

    One `persist(clean=True)` call site, in finish(), on the clean-finish
    path. Failure, user Stop, shutdown and watchdog interruption all end
    through end_turn's `persist(clean=False)`: none may retain a torn set of
    tool rows as a clean finish.
    """
    src = _norm(r.ResponsesHandler._run_remote_turn)
    assert "async def persist(*, clean: bool)" in src
    # The turn's own rows only on a clean finish; the server's saved web
    # search (whole pairs, fast_search.tool_rows) ahead of them on any ending.
    assert "*(tuple(turn_rows) if clean else ())" in src
    assert src.count("persist(clean=True)") == 1
    assert src.count("persist(clean=False)") == 1
    assert src.count("persist(") == 3  # the definition and the two calls


IN_PROCESS_PERSISTERS = [
    pytest.param(r.ResponsesHandler._run_turn, id="in-process-streaming"),
    pytest.param(r.ResponsesHandler._collect, id="in-process-non-streaming"),
    pytest.param(rt.AntonChannelRuntime._run_anton, id="channels"),
]


@pytest.mark.parametrize("persister", IN_PROCESS_PERSISTERS)
def test_in_process_paths_id_check_before_persisting(persister):
    """ENG-2420: an empty tool-call id persisted here poisons the conversation
    permanently — every later turn replays it and the provider rejects the
    whole request.

    Pinned for the same reason this file exists at all: reverting all three of
    these call sites to `data.get("rows") or []` left the entire unit suite
    green, because the behavioural tests that exercise these rows end to end
    only ever use well-formed ids (review: pnewsam on #520).

    Deliberately NOT `sanitize_turn_history_rows` — that one also enforces the
    pod's 16 KiB / 256 KiB budgets, which this path has never been subject to.
    """
    assert "reject_unreplayable_tool_rows(" in _norm(persister)


def test_the_in_process_guard_is_not_the_pod_sanitizer():
    """The two must not be collapsed into one.

    Asserted over the three IN-PROCESS persisters — the ones that must NOT
    reach the pod sanitizer — so a well-meaning simplification that routes
    everything through a single function fails here rather than silently
    truncating desktop tool output against the pod's size budgets."""
    for p in (r.ResponsesHandler._run_turn, r.ResponsesHandler._collect,
              rt.AntonChannelRuntime._run_anton):
        assert "sanitize_turn_history_rows(" not in _norm(p)


def test_remote_path_sanitizes_before_persisting():
    """The pod is semi-trusted; unvalidated rows must not reach the DB. Both
    remote reply loops take the pod's frame through remote_turn_history,
    which sanitizes the rows a turn stores."""
    assert "remote_turn_history(" in _norm(r.ResponsesHandler._run_remote_turn)
    assert "remote_turn_history(" in _norm(remote_turn.remote_turn_events)
    assert "sanitize_turn_history_rows(" in _norm(_turn_history.remote_turn_history)
