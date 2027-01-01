"""Which answer Claude Code applied to a sent Inbox answer, as _verdict reads its transcript."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from cowork.factory.ask_records import HookMatch
from cowork.factory.claude_permission_asks import _Transcript, _verdict, id_digest
from cowork.factory.hook_inputs import tool_key

SENT = datetime(2026, 12, 8, 10, 0, 0, 123456, tzinfo=UTC)
# Claude Code writes the model's call, then its dialog opens the ask, then the window answers.
OPENED = SENT - timedelta(seconds=2)
OPENED_MS = OPENED.replace(microsecond=OPENED.microsecond // 1000 * 1000)
USED = OPENED - timedelta(milliseconds=300)
COMMAND = {"command": "make test"}


def _stamp(at):
    return at.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _use(tool_id="tool-a", command=COMMAND, sidechain=False, at=USED):
    return {"type": "assistant", "isSidechain": sidechain, "timestamp": _stamp(at),
            "message": {"content": [{"type": "tool_use", "id": tool_id, "name": "Bash", "input": command}]}}


def _hook(decision="allow", tool_id="tool-a", at=SENT + timedelta(milliseconds=30)):
    return {"type": "attachment", "isSidechain": False, "timestamp": _stamp(at), "attachment": {
        "type": "hook_permission_decision", "decision": decision, "toolUseID": tool_id, "hookEvent": "PermissionRequest"}}


def _result(source="hook", decision="accept", tool_id="tool-a", prompt="prompt", denial=None, at=SENT):
    line = {"type": "user", "isSidechain": False, "timestamp": _stamp(at), "promptId": prompt,
            "message": {"content": [{"type": "tool_result", "tool_use_id": tool_id, "content": "done"}]}}
    if source is not None:
        line["permissionDecision"] = {"decision": decision, "source": source}
    if denial is not None:
        line["toolDenialKind"] = denial
    return line


@pytest.fixture
def transcript(tmp_path):
    path = tmp_path / "config" / "projects" / "-work" / "conversation.jsonl"
    path.parent.mkdir(parents=True)

    def write(*lines, name="conversation.jsonl"):
        target = path.with_name(name)
        target.write_text("".join(json.dumps(line) + "\n" for line in lines))
        return _Transcript(str(target))

    return write


def _row(decision="allow_once", *, reported="tool-a", agent=False, sent=SENT):
    mark = HookMatch(launch=1, conversation=id_digest("conversation"), prompt=id_digest("prompt"),
                     input=tool_key("Bash", COMMAND), origin="PermissionRequest", tool="Bash",
                     reported_tool_id=id_digest(reported) if reported else None, agent=agent)
    return SimpleNamespace(hook_match=mark.model_dump(mode="json"), kind="permission", decision=decision, sent_at=sent,
                           opened_at=OPENED), mark


ALLOWED = (_use(), _hook(), _result())
DENIED = (_use(), _hook("deny"), _result(decision="reject"))
# The same command earlier in the prompt, settled before this ask's dialog opened.
EARLIER = OPENED - timedelta(seconds=5)
EARLIER_YES = (_use("tool-0", at=EARLIER), _result(source="user_temporary", tool_id="tool-0", at=EARLIER + timedelta(seconds=1)))
EARLIER_NO = (_use("tool-0", at=EARLIER),
              _result(source=None, denial="user-rejected", tool_id="tool-0", at=EARLIER + timedelta(seconds=1)))
EARLIER_INBOX = (_use("tool-0", at=EARLIER), _hook("deny", "tool-0", at=EARLIER + timedelta(seconds=1)),
                 _result(decision="reject", tool_id="tool-0", at=EARLIER + timedelta(seconds=1)))
# The same command again after the denial, run with no dialog because a rule or the mode now allows it.
LATER_RUN = (_use("tool-9", at=SENT + timedelta(seconds=2)),
             _result(source="config", tool_id="tool-9", at=SENT + timedelta(seconds=3)))


@pytest.mark.parametrize(("decision", "lines", "reported", "verdict"), [
    ("allow_once", ALLOWED, "tool-a", "applied"),
    ("allow_rule", ALLOWED, "tool-a", "applied"),
    ("deny", DENIED, None, "applied"),
    # The hook's decision is stamped in milliseconds; the window's in microseconds.
    ("allow_once", (_use(), _hook(at=SENT.replace(microsecond=123000)), _result()), "tool-a", "applied"),
    ("allow_once", (_use(), _result(source="user_temporary")), "tool-a", "terminal"),
    ("allow_once", (_use(), _result(source="user_permanent")), "tool-a", "terminal"),
    ("deny", (_use(), _result(source=None, denial="user-rejected")), None, "terminal"),
    # Not written yet: a later hook reads again.
    ("allow_once", (_use(), _hook()), "tool-a", "pending"),
    ("deny", (_use(),), None, "pending"),
    ("allow_once", ALLOWED, "tool-other", "pending"),
    ("deny", (_use(), _hook("deny"), _result(decision="reject", prompt="later")), None, "pending"),
    ("deny", (_use(command={"command": "make lint"}), _hook("deny"), _result(decision="reject")), None, "pending"),
    # Nothing in the transcript credits the window's answer.
    ("allow_once", (_use(), _result()), "tool-a", "unknown"),
    ("allow_once", (_use(), _hook(at=SENT - timedelta(milliseconds=1)), _result()), "tool-a", "unknown"),
    ("allow_once", (_use(), _hook(at=SENT.replace(microsecond=122000)), _result()), "tool-a", "unknown"),
    ("allow_once", (_use(), _hook("deny"), _result()), "tool-a", "unknown"),
    ("allow_once", (_use(), _hook(), _result(decision="reject")), "tool-a", "unknown"),
    ("allow_once", (_use(), _hook(), _result(source="config")), "tool-a", "unknown"),
    ("deny", (_use(), _hook(), _result(decision="accept")), None, "unknown"),
    ("deny", (_use(), _hook("deny"), _result(source=None, decision="reject")), None, "unknown"),
    # Two calls with the same input in one prompt: the denial can't be bound to one of them.
    ("deny", (_use(), _use("tool-b"), _hook("deny"), _result(decision="reject"), _hook("deny", "tool-b"),
              _result(decision="reject", tool_id="tool-b")), None, "unknown"),
    # The same command earlier in the prompt settled before the dialog opened, so it isn't this ask's call.
    ("deny", (*EARLIER_YES, _use()), None, "pending"),
    ("deny", (*EARLIER_NO, _use()), None, "pending"),
    ("deny", (*EARLIER_INBOX, _use()), None, "pending"),
    ("deny", (*EARLIER_YES, *DENIED), None, "applied"),
    ("deny", (*EARLIER_NO, *DENIED), None, "applied"),
    ("deny", (*EARLIER_INBOX, *DENIED), None, "applied"),
    ("deny", (*EARLIER_YES, _use(), _result(source="user_temporary")), None, "terminal"),
    # A later run of the same command was made after the dialog opened.
    ("deny", (_use(), *LATER_RUN), None, "pending"),
    ("deny", (*DENIED, *LATER_RUN), None, "applied"),
    # The bounds, in Claude Code's millisecond stamps: a call made or settled in the dialog's own millisecond counts.
    ("deny", (_use(), _hook("deny"), _result(decision="reject", at=OPENED_MS - timedelta(milliseconds=1))), None, "pending"),
    ("deny", (_use(at=OPENED_MS + timedelta(milliseconds=1)), _hook("deny"), _result(decision="reject")), None, "pending"),
    ("deny", (_use(at=OPENED), _hook("deny"), _result(decision="reject", at=OPENED_MS)), None, "applied"),
])
def test_verdict(transcript, decision, lines, reported, verdict):
    assert _verdict(*_row(decision, reported=reported), transcript(*lines), twins=False) == verdict


def test_a_lone_surrogate_in_a_line_still_counts(transcript):
    # Node writes a string cut inside an emoji as a lone escape, anywhere in a line.
    lines = [json.dumps(line).replace('"done"', '"cut \\ud83d"').replace('"make test"}', '"make test", "note": "\\ud83d"}')
             for line in ALLOWED]
    found = transcript()
    with open(found.path, "w") as file:
        file.write("".join(line + "\n" for line in lines))
    assert "\\ud83d" in open(found.path).read()
    assert _verdict(*_row(), found, twins=False) == "applied"


# Two open asks with the same input in one prompt. A report can name the other ask's call, so each ask's call is
# found by its window: Claude Code asks about the second call only after the first one settled.
TWIN_CALLS = (_use("tool-b"), _hook(tool_id="tool-b"), _result(tool_id="tool-b"))


@pytest.mark.parametrize(("decision", "lines", "reported", "verdict"), [
    ("allow_once", (*EARLIER_YES, *ALLOWED), "tool-0", "applied"),
    ("allow_once", (*EARLIER_INBOX, _use(), _result(source="user_temporary")), "tool-a", "terminal"),
    ("deny", (*EARLIER_YES, *DENIED), None, "applied"),
    ("deny", (*EARLIER_YES, _use(), _result(source=None, denial="user-rejected")), None, "terminal"),
    ("allow_once", (*EARLIER_YES, _use()), "tool-0", "pending"),
    # Two calls made before the dialog opened and settled after it: the dialog could be either one's.
    ("allow_once", (*ALLOWED, *TWIN_CALLS), "tool-a", "unknown"),
    ("deny", (*DENIED, _use("tool-b"), _hook("deny", "tool-b"), _result(decision="reject", tool_id="tool-b")), None, "unknown"),
])
def test_twin_asks_find_their_own_call_by_its_window(transcript, decision, lines, reported, verdict):
    assert _verdict(*_row(decision, reported=reported), transcript(*lines), twins=True) == verdict


def test_agents_and_unsent_rows_are_unknown(transcript):
    found = transcript(*ALLOWED)
    # A subagent's call is in its own file, which only its hook names (test_a_subagents_ask_is_read_from_its_own_file).
    assert _verdict(*_row(agent=True), found, twins=False) == "unknown"
    assert _verdict(*_row(sent=None), found, twins=False) == "unknown"
    assert _verdict(*_row(decision=None), found, twins=False) == "unknown"


def test_only_the_asks_own_conversation_transcript_counts(transcript):
    assert _verdict(*_row(), transcript(*ALLOWED, name="another.jsonl"), twins=False) == "unknown"
    assert _verdict(*_row(), _Transcript(None), twins=False) == "unknown"
    assert _verdict(*_row(), _Transcript("/etc/conversation.jsonl"), twins=False) == "unknown"


def test_a_missing_transcript_is_unknown_and_an_unreadable_one_waits(transcript, monkeypatch):
    from cowork.factory import claude_transcript

    found = transcript(*ALLOWED)
    found.path = found.path.replace("-work", "-missing")
    assert _verdict(*_row(), found, twins=False) == "unknown"

    def failing(*args):
        raise OSError(5, "I/O error")

    monkeypatch.setattr(claude_transcript.os, "read", failing)
    assert _verdict(*_row(), transcript(*ALLOWED), twins=False) == "pending"


def _subagent_row(decision="allow_once", *, agent_id="a1", sent=SENT):
    row, mark = _row(decision, reported=None, agent=True, sent=sent)
    mark = mark.model_copy(update={"agent_id": id_digest(agent_id)})
    row.hook_match = mark.model_dump(mode="json")
    return row, mark


def _subagent_file(transcript, *lines, agent_id="a1"):
    """The conversation's transcript, and beside it the subagent's own file, whose lines are all side chains."""
    found = transcript()
    folder = Path(found.path).with_suffix("") / "subagents"
    folder.mkdir(parents=True)
    side = [{**line, "isSidechain": True} for line in lines]
    (folder / f"agent-{agent_id}.jsonl").write_text("".join(json.dumps(line) + "\n" for line in side))
    return found.path


@pytest.mark.parametrize(("decision", "lines", "verdict"), [
    ("allow_once", ALLOWED, "applied"),
    ("deny", DENIED, "applied"),
    ("allow_once", (_use(), _result(source="user_temporary")), "terminal"),
    ("allow_once", (_use(), _hook()), "pending"),
    ("allow_once", (_use(), _result()), "unknown"),
])
def test_a_subagents_ask_is_read_from_its_own_file(transcript, decision, lines, verdict):
    path = _subagent_file(transcript, *lines)
    assert _verdict(*_subagent_row(decision), _Transcript(path, agent="a1"), twins=False) == verdict


def test_a_subagents_ask_reads_no_other_agents_file_and_no_main_thread(transcript):
    path = _subagent_file(transcript, *ALLOWED)
    # Another subagent's own file, which allowed the same command, isn't this agent's.
    other = Path(path).with_suffix("") / "subagents" / "agent-a2.jsonl"
    other.write_text("".join(json.dumps({**line, "isSidechain": True}) + "\n" for line in ALLOWED))
    assert _verdict(*_subagent_row(agent_id="a2"), _Transcript(path, agent="a2"), twins=False) == "applied"
    # Only the hook of the agent that asked names its file.
    assert _verdict(*_subagent_row(), _Transcript(path), twins=False) == "unknown"
    assert _verdict(*_subagent_row(), _Transcript(path, agent="a2"), twins=False) == "unknown"
    # A main-thread line in the subagent's file isn't its call, and a mark with no agent's digest reads nothing.
    main_thread = Path(path).with_suffix("") / "subagents" / "agent-a3.jsonl"
    main_thread.write_text("".join(json.dumps(line) + "\n" for line in ALLOWED))
    assert _verdict(*_subagent_row(agent_id="a3"), _Transcript(path, agent="a3"), twins=False) == "pending"
    row, mark = _row(reported=None, agent=True)
    assert _verdict(row, mark, _Transcript(path, agent="a1"), twins=False) == "unknown"
    # An id that isn't a plain name names no file.
    assert _verdict(*_subagent_row(agent_id="../x"), _Transcript(path, agent="../x"), twins=False) == "unknown"


#: Claude Code 2.1.348's own file for a subagent whose web fetch a PermissionRequest hook allowed, trimmed to the
#: fetch's three lines.
RECORDED_SUBAGENT = Path(__file__).with_name("fixtures") / "claude_2_1_348_subagent_web_fetch" / "projects" / "-work"


def test_a_recorded_subagents_hook_allow_is_applied():
    conversation, agent = "ff714759-137d-4ca5-84f3-c0f66ad4312c", "ac8aa21a5a7d68c95"
    fetch = {"url": "https://example.com/",
             "prompt": "What is the exact text of the page's <title> element (the HTML title)? Reply with only the title text."}
    mark = HookMatch(launch=1, conversation=id_digest(conversation), prompt=id_digest("3b360a7c-dcce-4250-8aee-c3e16622a865"),
                     input=tool_key("WebFetch", fetch), origin="PermissionRequest", tool="WebFetch", agent=True,
                     agent_id=id_digest(agent))
    sent = datetime(2026, 12, 16, 15, 9, 37, 700000, tzinfo=UTC)
    row = SimpleNamespace(hook_match=mark.model_dump(mode="json"), kind="permission", decision="allow_once", sent_at=sent,
                          opened_at=datetime(2026, 12, 16, 15, 9, 37, 690000, tzinfo=UTC))
    path = str(RECORDED_SUBAGENT / f"{conversation}.jsonl")
    assert _verdict(row, mark, _Transcript(path, agent=agent), twins=False) == "applied"
