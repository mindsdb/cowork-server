"""Claude Code 2.1.351's own recorded hooks and transcripts of two parallel calls that each ask for permission,
replayed through the hook adapter and the ask broker as ``test_claude_2_1_337_recordings`` replays 2.1.337's.

Each fixture in ``fixtures/claude_2_1_351`` is one session whose PermissionRequest hook held each request until the
probe wrote its answer, at the time the line's ``t_decided`` records. Claude Code fired both requests before either
answer and applied each answer to its own call at once, while the older call's dialog stayed on screen. The replay
sends each answer from the Inbox at its recorded time, in the order the probe answered.
"""

from datetime import timedelta
from pathlib import Path

from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.snapshot import read_factory_state
from tests.factory.test_claude_2_1_337_recordings import Replay, _body, asks, home  # noqa: F401

FIXTURES = Path(__file__).parent / "fixtures" / "claude_2_1_351"


class AnsweredLate(Replay):
    """The replay with each held request answered at its recorded ``t_decided``, not as it opens."""

    def __init__(self, home, tmp_path, run: str) -> None:
        super().__init__(home, tmp_path, run, folder=FIXTURES, version="2.1.351")
        self.waits: dict[float, object] = {}
        # Each hook at its time, and each held request's answer at the time the probe wrote it.
        self.steps = sorted([(hook.t, 0, hook) for hook in self.hooks if hook.event != "PreToolUse"]
                            + [(hook.t_decided, 1, hook) for hook in self.hooks
                               if hook.event == "PermissionRequest" and hook.t_decided is not None],
                            key=lambda step: step[:2])

    def run_until(self, until: float | None = None) -> list[tuple[str, str, dict, int]]:
        """Each answer's file, its ask and the decision Claude Code took, or the Inbox's refusal, with its status.
        Goes on from the last step taken, and stops after the first answer the Inbox refuses, or at ``until``."""
        broker = get_ask_broker(db_uri=self.home.db_uri)
        answers = []
        while self.steps:
            seconds, answering, hook = self.steps[0]
            if until is not None and seconds > until:
                break
            self.steps.pop(0)
            if not answering:
                self._write_transcript(seconds)
                wait = self.agent.send(received_at=self._at(seconds),
                                       fields={**hook.body, "transcript_path": str(self.transcript)})
                if hook.event == "PermissionRequest":
                    self.waits[hook.t] = wait
                continue
            wait = self.waits[hook.t]
            path = hook.body["tool_input"]["file_path"]
            try:
                sent = broker.answer(ask_id=wait.ask_id, body=_body(hook.body["tool_name"], hook.decision,
                                                                     hook.body["tool_input"]))
            except AskError as refused:
                answers.append((path, wait.ask_id, refused.body, refused.status_code))
                break
            self.delays.append((seconds, sent.sent_at - (self.start + timedelta(seconds=seconds))
                                + timedelta(milliseconds=5)))
            decided = wait.response.result(timeout=1)
            assert decided is not None
            answers.append((path, wait.ask_id, decided.body()["hookSpecificOutput"]["decision"], 200))
        return answers


def _queue(home) -> list[tuple[str, bool, str | None]]:
    return [(ask.ask_id, ask.queue_blocked, ask.queue_blocked_by) for ask in read_factory_state(db_uri=home.db_uri).open_asks]


def test_the_inbox_answers_the_newer_of_two_parallel_reads_first_and_both_settle_as_its_answers(home, tmp_path):
    replay = AnsweredLate(home, tmp_path, "two_reads_newer_first")
    # Both requests are open before either answer, and neither holds the other.
    replay.run_until(20)
    older, newer = (wait.ask_id for wait in replay.waits.values())
    assert _queue(home) == [(older, False, None), (newer, False, None)]
    answers = replay.run_until()
    assert [(path.rsplit("/", 2)[-2], status) for path, _, _, status in answers] == [("beta", 200), ("alpha", 200)]
    assert all(decision == {"behavior": "allow"} for *_, decision, _ in answers)
    settled = asks(home)
    assert [(ask.ask_id, ask.state, ask.answered_in, ask.decision) for ask in settled] == [
        (older, "answered", "inbox", "allow_once"), (newer, "answered", "inbox", "allow_once"),
    ]


def test_the_older_read_answered_first_settles_both_as_the_inboxs_answers(home, tmp_path):
    answers = AnsweredLate(home, tmp_path, "two_reads_older_first").run_until()
    assert [(path.rsplit("/", 2)[-2], status) for path, _, _, status in answers] == [("alpha", 200), ("beta", 200)]
    assert [(ask.state, ask.answered_in, ask.decision) for ask in asks(home)] == [("answered", "inbox", "allow_once")] * 2


def test_twin_reads_answer_in_the_order_they_opened(home, tmp_path):
    """The probe answered the newer twin first, and Claude Code ran the newer call. Nothing in a request ties it to its
    call but arrival order, and the first report of the file would settle the older ask, so the Inbox refuses the
    newer twin's answer until the older one's is sent."""
    replay = AnsweredLate(home, tmp_path, "twin_reads_newer_first")
    answers = replay.run_until()
    older, newer = (wait.ask_id for wait in replay.waits.values())
    assert answers == [("/probe/outside/alpha/SKILL.md", newer, {"reason": "older_ask_open"}, 409)]
    assert _queue(home) == [(older, False, None), (newer, True, older)]
    broker = get_ask_broker(db_uri=home.db_uri)
    broker.answer(ask_id=older, body={"decision": "allow_once"})
    assert _queue(home) == [(older, False, None), (newer, False, None)]
    assert broker.answer(ask_id=newer, body={"decision": "allow_once"}).sent_at is not None
