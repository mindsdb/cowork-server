"""Claude Code 2.1.351's own recorded hooks and transcripts of two parallel calls that each ask for permission,
replayed through the hook adapter and the ask broker as ``test_claude_2_1_337_recordings`` replays 2.1.337's.

Each fixture in ``fixtures/claude_2_1_351`` is one session whose PermissionRequest hook held each request until the
probe wrote its answer, at the time the line's ``t_decided`` records. Claude Code fired both requests before either
answer and applied each answer to its own call at once, while the older call's dialog stayed on screen. The replay
sends each answer from the Inbox at its recorded time, in the order the probe answered.
"""

from pathlib import Path

from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.event_stream import events_after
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
            # A Read names its file, and any other call its tool.
            path = hook.body["tool_input"].get("file_path", hook.body["tool_name"])
            try:
                sent = broker.answer(ask_id=wait.ask_id, body=_body(hook.body["tool_name"], hook.decision,
                                                                     hook.body["tool_input"]))
            except AskError as refused:
                answers.append((path, wait.ask_id, refused.body, refused.status_code))
                break
            self.answered(at=seconds, sent_at=sent.sent_at)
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


def test_a_deny_with_a_note_of_the_newer_read_rejects_only_its_call(home, tmp_path):
    """The probe denied the newer Read with a note while the older Read's dialog showed. Claude Code rejected only the
    newer call and went on, the older dialog stayed, and the older call ran on its own allow."""
    replay = AnsweredLate(home, tmp_path, "two_reads_deny_note_newer_first")
    answers = replay.run_until()
    older, newer = (wait.ask_id for wait in replay.waits.values())
    assert [(path.rsplit("/", 2)[-2], ask_id, status) for path, ask_id, _, status in answers] == [
        ("beta", newer, 200), ("alpha", older, 200),
    ]
    assert [(ask.ask_id, ask.state, ask.answered_in, ask.decision) for ask in asks(home)] == [
        (older, "answered", "inbox", "allow_once"), (newer, "answered", "inbox", "deny"),
    ]


def test_a_plain_deny_of_the_newer_read_stops_the_turn_and_closes_the_older_dialog(home, tmp_path):
    """The probe denied the newer Read with Cowork's plain Deny while the older Read's dialog showed. The deny's
    interrupt stopped the turn as Esc does: Claude Code rejected both calls, ended the older call's hook unanswered,
    and fired its Interrupt hook. No one answered the older dialog, so its ask ends withdrawn, not answered in the
    Terminal."""
    replay = AnsweredLate(home, tmp_path, "two_reads_deny_newer_first")
    answers = replay.run_until()
    older, newer = (wait.ask_id for wait in replay.waits.values())
    assert [(path.rsplit("/", 2)[-2], ask_id, status) for path, ask_id, _, status in answers] == [("beta", newer, 200)]
    assert [(ask.ask_id, ask.state, ask.answered_in, ask.decision) for ask in asks(home)] == [
        (older, "withdrawn", None, None), (newer, "answered", "inbox", "deny"),
    ]
    assert [(event.data["ask_id"], event.data["reason"]) for event in events_after(db_uri=home.db_uri, after=0)
            if event.kind == "ask.withdrawn"] == [(older, "Agent interrupted")]


def test_a_question_answered_while_an_older_read_shows_takes_its_own_answer(home, tmp_path):
    """The probe answered the agent's question while the older Read's dialog showed, then allowed the Read. Claude Code
    took the question's answer at once and ran the Read on its own allow."""
    replay = AnsweredLate(home, tmp_path, "read_and_question_question_first")
    replay.run_until(20)
    read, question = (wait.ask_id for wait in replay.waits.values())
    assert _queue(home) == [(read, False, None), (question, False, None)]
    answers = replay.run_until()
    assert [(call, ask_id, status) for call, ask_id, _, status in answers] == [
        ("AskUserQuestion", question, 200), ("/probe/outside/alpha/SKILL.md", read, 200),
    ]
    assert [(ask.ask_id, ask.kind, ask.state, ask.answered_in, ask.decision) for ask in asks(home)] == [
        (read, "permission", "answered", "inbox", "allow_once"), (question, "question", "answered", "inbox", "Red"),
    ]


def test_an_older_read_that_another_hook_denied_closes_before_anyone_answers_it(home, tmp_path):
    """Another PermissionRequest hook of the user's, as a plugin adds, denied the older Read 1.5 s after it asked,
    while Cowork's hook still held it, and Claude Code applied that deny at once. No hook reports the denial, so the
    next hook of the agent, the reminder of the newer Read's dialog, closes the older ask from the transcript before
    anyone answered it, and its held hook gets no answer. The newer Read runs on its own allow."""
    replay = AnsweredLate(home, tmp_path, "two_reads_other_hook_denies_older")
    # Before the reminder, Cowork has had no hook since the deny, and both asks are open.
    replay.run_until(17)
    older_wait, newer_wait = replay.waits.values()
    older, newer = older_wait.ask_id, newer_wait.ask_id
    assert _queue(home) == [(older, False, None), (newer, False, None)]
    replay.run_until(18)
    assert _queue(home) == [(newer, False, None)]
    assert older_wait.released.is_set()
    answers = replay.run_until()
    assert [(path.rsplit("/", 2)[-2], ask_id, status) for path, ask_id, _, status in answers] == [("beta", newer, 200)]
    assert [(ask.ask_id, ask.state, ask.answered_in, ask.decision) for ask in asks(home)] == [
        (older, "withdrawn", None, None), (newer, "answered", "inbox", "allow_once"),
    ]
    assert [(event.data["ask_id"], event.data["reason"]) for event in events_after(db_uri=home.db_uri, after=0)
            if event.kind == "ask.withdrawn"] == [(older, "Denied by another hook")]
