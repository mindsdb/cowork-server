"""Claude Code 2.1.337's and 2.1.349's own recordings of a held plan approval, replayed through the sidecar.

``fixtures/claude_<version>/R.jsonl`` and ``R_transcript.jsonl`` each hold one interactive session, in the format
``test_claude_2_1_337_recordings`` reads. The probe's PermissionRequest hook allowed the writer's plan as the
window's approval does, and its PostToolUse hook answered the plan's call with the stop that names the restart.
Claude Code showed "PostToolUse:ExitPlanMode hook stopped Claude" with the reason under it, ended the turn with no
Stop hook, and did no work until the probe ended the process, which sent SessionEnd. The probe's hook logged the
PermissionRequest and SessionEnd inputs whole but only the time and mode of the PostToolUse, so that line's body
is rebuilt (``RecordedHook.rebuilt_from``). The transcripts keep the plan's call, its hook decision, its result,
the stop's attachment and the turn's end. The run's folder, home and scratch folder are scrubbed to ``/probe/...``,
and each line drops its per-request and per-session ids.

The replay launches a Build writer that runs at another effort than the recording's stop names. It sends the
recorded hooks with the transcript as Claude Code had written it at each, and answers the plan from the Inbox with
the rows the stop names. A person answers a moment after the dialog opens, so every hook and transcript line after
the answer moves later by the time the answer took.
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from pydantic import JsonValue

from cowork.factory.ask_records import PlanRestart
from cowork.factory.claude_permission_asks import HookReply
from tests.factory.claude_hook_driver import stored_ask_text
from tests.factory.test_claude_2_1_337_recordings import RecordedHook, _parse, _stamp
from tests.factory.test_claude_agent_view import at
from tests.factory.test_claude_dialog_asks import hook_answer
from tests.factory.test_hosted_tab_relaunch import signed_in  # noqa: F401
from tests.factory.test_launch_go import _client, store  # noqa: F401
from tests.factory.test_plan_picks import (
    RUNNING_EFFORT, Writer, answer, launched_writer, newest_ask, picks, row_restart, stop_of, window_picks,
)

FIXTURES = Path(__file__).parent / "fixtures"
VERSIONS = ["2.1.337", "2.1.349"]
#: When each recording's SessionStart hook ran, on its transcript's clock: the probe's hook log, in UTC.
STARTED = {"2.1.337": "2026-12-16T19:31:19.242Z", "2.1.349": "2026-12-16T19:34:24.209Z"}
#: The rows the recordings' stop names, which differ from what the writer runs at.
RESTART = PlanRestart(effort="high", ultracode=False)
#: What the recordings' stop printed, and what the sidecar prints for ``RESTART`` on Build.
STOP = {"continue": False, "stopReason": "Restarting Build on effort high with Ultracode off."}


def recording(version: str) -> tuple[list[RecordedHook], list[dict[str, JsonValue]]]:
    folder = FIXTURES / f"claude_{version.replace('.', '_')}"
    hooks = [RecordedHook.model_validate_json(line) for line in (folder / "R.jsonl").read_text().splitlines()]
    lines = [json.loads(line) for line in (folder / "R_transcript.jsonl").read_text().splitlines()]
    return hooks, lines


class Replay:
    """One recording sent through ``writer``'s hooks, with its transcript written as Claude Code wrote it."""

    def __init__(self, writer: Writer, version: str) -> None:
        self.writer = writer
        self.hooks, self.lines = recording(version)
        self.zero = _parse(STARTED[version])
        # The recorded session starts where the writer's own SessionStart did.
        self.start = at(1)
        self.answered: float | None = None
        self.delay = timedelta()

    def at(self, seconds: float) -> datetime:
        later = self.answered is not None and seconds > self.answered
        return self.start + timedelta(seconds=seconds) + (self.delay if later else timedelta())

    def write_transcript(self, until: float) -> str:
        written = []
        seconds = 0.0
        for line in self.lines:
            # A metadata line such as ``permission-mode`` has no time, and Claude Code writes it in its place.
            if "timestamp" in line:
                seconds = (_parse(line["timestamp"]) - self.zero).total_seconds()
            if seconds > until:
                break
            written.append({**line, "timestamp": _stamp(self.at(seconds))} if "timestamp" in line else line)
        text = "".join(json.dumps(line) + "\n" for line in written)
        self.writer.transcript.write_text(text, encoding="utf-8")
        return text

    def send(self, hook: RecordedHook) -> HookReply | None:
        self.write_transcript(hook.t)
        return self.writer.hooks.send(received_at=self.at(hook.t),
                                      fields={**hook.body, "transcript_path": str(self.writer.transcript)})

    def answered_at(self, hook: RecordedHook, sent_at: datetime) -> None:
        """The person answered ``hook`` at ``sent_at``, so what Claude Code did next comes after it."""
        self.delay = sent_at - (self.start + timedelta(seconds=hook.t)) + timedelta(milliseconds=5)
        self.answered = hook.t


@pytest.mark.parametrize("version", VERSIONS)
async def test_a_recorded_held_approval_gets_the_allow_then_the_stop_and_saves_the_picks(store, tmp_path, version):
    hooks, lines = recording(version)
    request, report, ended = hooks
    # Claude Code sent no Stop after the stop: the turn ended with the plan's call.
    assert [hook.event for hook in hooks] == ["PermissionRequest", "PostToolUse", "SessionEnd"]
    assert (report.stop, report.rebuilt_from is not None) == (STOP, True)
    async with _client() as client:
        writer = await launched_writer(
            client, store, tmp_path, conversation=request.body["session_id"], prompt_id=request.body["prompt_id"],
            harness_version=version,
        )
        replay = Replay(writer, version)
        wait = replay.send(request)
        assert wait is not None
        running = picks(writer)
        assert running[:2] == (RUNNING_EFFORT, False)
        held = await answer(client, newest_ask(writer).ask_id, {
            "decision": "plan_accepted", "restart": RESTART.model_dump(mode="json"),
        })
        assert held.status_code == 200, held.text
        assert held.json()["restart"] is True
        sent_at = newest_ask(writer).sent_at
        replay.answered_at(request, sent_at)
        allowed = hook_answer(wait)
        # The sidecar's allow is the one the recording's hook printed and Claude Code took.
        assert allowed == request.decision
        # The agent has no approval yet, so its picks are the ones its process runs at.
        assert (picks(writer), window_picks(writer), row_restart(writer)) == (running, [], None)

        stopped = stop_of(replay.send(report))
        assert stopped == report.stop
        closed = newest_ask(writer)
        assert (closed.state, closed.answered_in, closed.decision, closed.answered_at) == (
            "answered", "inbox", "plan_accepted", sent_at,
        )
        assert picks(writer) == ("high", False, "high", False)
        assert [(data["to_effort"], data["ultracode"]) for data in window_picks(writer)] == [("high", False)]
        assert row_restart(writer) == RESTART

        assert stop_of(replay.send(ended)) is None
        transcript = replay.write_transcript(float("inf"))

    tool_use_id = report.body["tool_use_id"]
    result, = [line for line in lines if line["type"] == "user"]
    part, = [part for part in result["message"]["content"] if part.get("tool_use_id") == tool_use_id]
    assert (part["type"], part.get("is_error", False)) == ("tool_result", False)
    assert result["permissionDecision"]["decision"] == "accept"
    continuation, = [line["attachment"] for line in lines
                     if line["type"] == "attachment" and line["attachment"]["type"] == "hook_stopped_continuation"]
    assert (continuation["message"], continuation["toolUseID"]) == (STOP["stopReason"], tool_use_id)
    everything = "\n".join([
        json.dumps([allowed, stopped]), transcript,
        stored_ask_text(db_uri=store.db_uri, session_id=writer.agent.session_id),
    ])
    assert "Error" not in everything
    assert "Denied" not in everything
