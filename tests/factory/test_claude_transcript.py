"""Claude Code's session transcript, as cowork.factory.claude_transcript reads it."""

import errno
import json
import os
import sys

import pytest

from cowork.factory import claude_transcript
from cowork.factory.claude_transcript import TranscriptUnreadable, read_transcript_calls, transcript_conversation

# Lines copied from a Claude Code 2.1.337 transcript, trimmed to the fields that matter.
ATTACHMENT = {"parentUuid": "p", "isSidechain": False, "type": "attachment", "timestamp": "2026-12-08T10:27:56.155Z",
              "attachment": {"type": "hook_permission_decision", "decision": "deny", "toolUseID": "toolu_D",
                             "hookEvent": "PermissionRequest"}}
DENIED = {"isSidechain": False, "promptId": "prompt-d", "type": "user", "timestamp": "2026-12-08T10:27:56.155Z",
          "toolDenialKind": "permission-rule",
          "permissionDecision": {"decision": "reject", "source": "hook", "reasonType": "hook", "reasonCode": "hook:PermissionRequest"},
          "message": {"role": "user", "content": [
              {"type": "tool_result", "content": "Denied in the Inbox", "is_error": True, "tool_use_id": "toolu_D"}]}}
TERMINAL_YES = {"isSidechain": False, "promptId": "prompt-b", "type": "user", "timestamp": "2026-12-08T10:24:17.754Z",
                "permissionDecision": {"decision": "accept", "source": "user_temporary", "grantScope": "once"},
                "message": {"role": "user", "content": [
                    {"tool_use_id": "toolu_B", "type": "tool_result", "content": "(Bash completed with no output)"}]}}
TERMINAL_NO = {"isSidechain": False, "promptId": "prompt-f", "type": "user", "timestamp": "2026-12-08T10:26:50.883Z",
               "toolDenialKind": "user-rejected", "toolDenialBeforeRun": True,
               "message": {"role": "user", "content": [
                   {"type": "tool_result", "content": "The user doesn't want to proceed", "is_error": True, "tool_use_id": "toolu_F"}]}}
USE = {"isSidechain": False, "type": "assistant", "timestamp": "2026-12-08T10:27:53.946Z", "message": {"content": [
    {"type": "text", "text": "Running it"},
    {"type": "tool_use", "id": "toolu_D", "name": "Bash", "input": {"command": "make test", "description": "Run tests"}}]}}
TEXT = {"isSidechain": False, "type": "user", "timestamp": "2026-12-08T10:27:50.000Z",
        "message": {"role": "user", "content": "please mention \"tool_result\" and \"hook_permission_decision\""}}


def _write(path, *lines, tail=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines) + tail)
    return str(path)


@pytest.fixture
def transcript(tmp_path):
    return tmp_path / ".claude" / "projects" / "-Users-me-work" / "conversation.jsonl"


def test_reads_hook_decisions_results_and_uses(transcript):
    calls = read_transcript_calls(_write(transcript, TEXT, USE, ATTACHMENT, DENIED, TERMINAL_YES, TERMINAL_NO))
    assert calls is not None
    assert (calls.hook_decisions["toolu_D"].decision, calls.hook_decisions["toolu_D"].at.isoformat()) == (
        "deny", "2026-12-08T10:27:56.155000+00:00")
    denied = calls.results["toolu_D"]
    assert (denied.prompt_id, denied.permission.source, denied.permission.decision, denied.denial_kind) == (
        "prompt-d", "hook", "reject", "permission-rule")
    assert calls.results["toolu_B"].permission.source == "user_temporary"
    assert (calls.results["toolu_F"].permission, calls.results["toolu_F"].denial_kind) == (None, "user-rejected")
    assert (calls.uses["toolu_D"].name, calls.uses["toolu_D"].input["command"]) == ("Bash", "make test")
    assert set(calls.hook_decisions) == {"toolu_D"}
    # The call was written before its dialog opened, and its result after the dialog was answered.
    assert (calls.uses["toolu_D"].at.isoformat(), denied.at.isoformat()) == (
        "2026-12-08T10:27:53.946000+00:00", "2026-12-08T10:27:56.155000+00:00")


def test_sidechain_lines_and_unknown_shapes_are_no_evidence(transcript):
    sidechain = [{**line, "isSidechain": True} for line in (USE, ATTACHMENT, DENIED)]
    renamed = {**ATTACHMENT, "attachment": {**ATTACHMENT["attachment"], "type": "hook_permission_verdict"}}
    calls = read_transcript_calls(_write(transcript, *sidechain, renamed, {**DENIED, "timestamp": "not a time"}))
    assert (calls.uses, calls.results, calls.hook_decisions) == ({}, {}, {})


def test_a_line_still_being_written_is_skipped(transcript):
    partial = json.dumps(DENIED)[:-20]
    calls = read_transcript_calls(_write(transcript, ATTACHMENT, tail=partial))
    assert set(calls.hook_decisions) == {"toolu_D"} and calls.results == {}


def test_reads_only_the_tail_and_drops_the_line_it_cut(transcript, monkeypatch):
    old = {**DENIED, "promptId": "old", "message": {"role": "user", "content": [
        {"type": "tool_result", "content": "x" * 400, "tool_use_id": "toolu_OLD"}]}}
    path = _write(transcript, old, DENIED)
    monkeypatch.setattr(claude_transcript, "TAIL_BYTES", len(json.dumps(DENIED)) + 200)
    calls = read_transcript_calls(path)
    assert set(calls.results) == {"toolu_D"}


def test_absent_transcripts_read_as_none(transcript, tmp_path):
    assert read_transcript_calls(str(transcript)) is None
    folder = transcript.parent / "folder.jsonl"
    folder.mkdir(parents=True)
    if sys.platform == "win32":
        # Windows refuses to open a folder for reading at all.
        with pytest.raises(TranscriptUnreadable):
            read_transcript_calls(str(folder))
    else:
        assert read_transcript_calls(str(folder)) is None
        target = _write(tmp_path / "elsewhere.jsonl", ATTACHMENT)
        os.symlink(target, transcript)
        assert read_transcript_calls(str(transcript)) is None


def test_a_failed_read_is_not_an_empty_transcript(transcript, monkeypatch):
    """A read that fails is retried at the next hook. Its reason leaves out the path."""
    path = _write(transcript, ATTACHMENT)

    def failing(*args):
        raise OSError(errno.EIO, "I/O error")

    monkeypatch.setattr(claude_transcript.os, "read", failing)
    with pytest.raises(TranscriptUnreadable) as failed:
        read_transcript_calls(path)
    assert failed.value.reason == os.strerror(errno.EIO)

    def busy(*args, **kwargs):
        raise OSError(errno.EMFILE, "Too many open files")

    monkeypatch.setattr(claude_transcript.os, "open", busy)
    with pytest.raises(TranscriptUnreadable):
        read_transcript_calls(path)


# The running system's root: "/" on macOS and Linux, a drive such as "C:\\" on Windows, where a path without one isn't absolute.
ROOT = os.path.abspath(os.sep)


@pytest.mark.parametrize(("path", "conversation"), [
    (f"{ROOT}Users/me/.claude/projects/-Users-me-work/abc-123.jsonl", "abc-123"),
    (f"{ROOT}custom/config/projects/folder/abc.jsonl", "abc"),
    (None, None),
    ("", None),
    ("relative/projects/folder/abc.jsonl", None),
    (f"{ROOT}Users/me/.claude/projects/abc.jsonl", None),
    (f"{ROOT}Users/me/.claude/sessions/folder/abc.jsonl", None),
    (f"{ROOT}Users/me/.claude/projects/folder/abc.json", None),
    (f"{ROOT}etc/passwd", None),
    (f"{ROOT}Users/me/.claude/projects/folder/abc\x00.jsonl", None),
])
def test_only_claude_codes_transcript_paths_name_a_conversation(path, conversation):
    assert transcript_conversation(path) == conversation


def test_a_windows_transcript_path_names_its_conversation_only_on_windows():
    """Claude Code on Windows writes backslashed paths under a drive; elsewhere they aren't absolute."""
    path = "C:\\Users\\me\\.claude\\projects\\C--Users-me-work\\abc-123.jsonl"
    assert transcript_conversation(path) == ("abc-123" if sys.platform == "win32" else None)

# A Claude Code 2.1.337 main-thread task. A person can paste the entire prompt, including the wrapper.
MAIL_PROMPT = ('<task-notification>\n<summary>Stop hook feedback</summary>\n</task-notification>\n'
               '<system-reminder>\nStop hook blocking error from command "Stop": 1 new message. Call mail_read.\n'
               '</system-reminder>')
NATIVE_NOTIFICATION = {
    "sessionId": "conversation", "promptId": "native-prompt", "type": "user", "isSidechain": False,
    "promptSource": "system", "turnOrigin": "task_notification",
    "origin": {"kind": "task-notification", "producer": "session-task"}, "message": {"role": "user", "content": MAIL_PROMPT},
}


def _origin(path, *, conversation="conversation", prompt_id="native-prompt", prompt=MAIL_PROMPT):
    return claude_transcript.mail_prompt_origin(path=str(path) if path else None, conversation=conversation,
                                              prompt_id=prompt_id, prompt=prompt)


def _is_native(path, *, conversation="conversation", prompt_id="native-prompt", prompt=MAIL_PROMPT):
    return claude_transcript.is_mail_task_notification(
        path=str(path) if path else None, conversation=conversation, prompt_id=prompt_id, prompt=prompt,
    )


@pytest.fixture
def mail_transcript(transcript, monkeypatch):
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(transcript.parents[2]))
    return transcript


@pytest.mark.skipif(not claude_transcript.O_NOFOLLOW, reason="native transcript evidence requires no-follow file reads")
def test_native_mail_prompt_with_the_same_text_pasted_later(mail_transcript):
    typed = {**NATIVE_NOTIFICATION, "promptId": "typed-prompt", "promptSource": "typed", "turnOrigin": "human",
             "origin": {"kind": "human"}}
    _write(mail_transcript, NATIVE_NOTIFICATION, typed)
    assert _is_native(mail_transcript)
    assert not _is_native(mail_transcript, prompt_id="typed-prompt")
    assert _origin(mail_transcript) == "native"
    assert _origin(mail_transcript, prompt_id="typed-prompt") == "human"
    assert _origin(mail_transcript, prompt_id="other") == "unknown"
    assert _origin(mail_transcript, conversation="other") == "unknown"
    assert _origin(mail_transcript, prompt_id="typed-prompt", prompt=MAIL_PROMPT + " ") == "unknown"
    assert not _is_native(mail_transcript, prompt_id=None)
    assert not _is_native(mail_transcript, prompt=MAIL_PROMPT + " ")
    assert not _is_native(mail_transcript, conversation="other")


@pytest.mark.parametrize("wrong", [
    {"type": "assistant"}, {"isSidechain": True}, {"isSidechain": "false"},
    {"sessionId": "other"}, {"promptId": "other"}, {"promptSource": "typed"}, {"turnOrigin": "human"},
    {"origin": {"kind": "human", "producer": "session-task"}},
    {"origin": {"kind": "task-notification", "producer": "other"}}, {"message": {"role": "assistant", "content": MAIL_PROMPT}},
])
def test_only_the_exact_native_mail_envelope_counts(mail_transcript, wrong):
    _write(mail_transcript, {**NATIVE_NOTIFICATION, **wrong})
    assert not _is_native(mail_transcript)


def test_a_regular_prompt_never_checks_the_filesystem(mail_transcript, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("ordinary prompt caused a filesystem lookup")

    monkeypatch.setattr(claude_transcript.Path, "resolve", unexpected)
    monkeypatch.setattr(claude_transcript, "opened_subdir_nofollow", unexpected)
    assert not _is_native(mail_transcript, prompt="Please open my messages.")


def test_missing_transcript_and_an_untrusted_config_folder_are_no_evidence(mail_transcript, tmp_path):
    assert not _is_native(None)
    assert not _is_native(mail_transcript)
    outside = tmp_path / "another-config" / "projects" / "-Users-me-work" / mail_transcript.name
    _write(outside, NATIVE_NOTIFICATION)
    assert not _is_native(outside)
    assert not _is_native("relative/projects/folder/conversation.jsonl")
    _write(mail_transcript.with_name("other.jsonl"), NATIVE_NOTIFICATION)
    assert not _is_native(mail_transcript.with_name("other.jsonl"))


@pytest.mark.skipif(not claude_transcript.O_NOFOLLOW, reason="no POSIX links")
@pytest.mark.parametrize("level", ["projects", "project", "file", "hardlink"])
def test_a_link_under_the_config_folder_cannot_supply_native_evidence(mail_transcript, tmp_path, level):
    outside = tmp_path / "outside" / "projects" / mail_transcript.parent.name / mail_transcript.name
    _write(outside, NATIVE_NOTIFICATION)
    if level == "hardlink":
        mail_transcript.parent.mkdir(parents=True)
        os.link(outside, mail_transcript)
    else:
        depth = {"projects": 2, "project": 1, "file": 0}[level]
        link = (mail_transcript, *mail_transcript.parents)[depth]
        target = (outside, *outside.parents)[depth]
        link.parent.mkdir(parents=True)
        link.symlink_to(target, target_is_directory=depth > 0)
    assert not _is_native(mail_transcript)
    assert _origin(mail_transcript) == "unknown"


@pytest.mark.skipif(not claude_transcript.O_NOFOLLOW, reason="native transcript evidence requires no-follow file reads")
def test_mail_evidence_reads_only_complete_records_in_the_bounded_tail(mail_transcript, monkeypatch):
    monkeypatch.setattr(claude_transcript, "_MAIL_TAIL_BYTES", 1024)
    padding = {"message": "x" * 2048}
    _write(mail_transcript, NATIVE_NOTIFICATION, padding)
    assert not _is_native(mail_transcript)
    _write(mail_transcript, padding, NATIVE_NOTIFICATION, tail='{"turnOrigin":"task_notification",')
    assert _is_native(mail_transcript)

    # A record exactly the size of the window has its newline just before the read.
    _write(mail_transcript, padding, NATIVE_NOTIFICATION)
    monkeypatch.setattr(claude_transcript, "_MAIL_TAIL_BYTES", len(json.dumps(NATIVE_NOTIFICATION).encode()) + 1)
    assert _is_native(mail_transcript)


@pytest.mark.skipif(not claude_transcript.O_NOFOLLOW, reason="native transcript evidence requires no-follow file reads")
def test_launch_config_pins_the_profile_even_when_the_sidecar_uses_another(mail_transcript, tmp_path):
    launch_config = tmp_path / "launch-profile"
    launched = launch_config / "projects" / mail_transcript.parent.name / mail_transcript.name
    _write(launched, NATIVE_NOTIFICATION)
    _write(mail_transcript, NATIVE_NOTIFICATION)
    args = {"conversation": "conversation", "prompt_id": "native-prompt", "prompt": MAIL_PROMPT}
    assert claude_transcript.is_mail_task_notification(path=str(launched), config_dir=str(launch_config), **args)
    assert not claude_transcript.is_mail_task_notification(path=str(mail_transcript), config_dir=str(launch_config), **args)
    assert not claude_transcript.is_mail_task_notification(path=str(launched), **args)
    assert not claude_transcript.is_mail_task_notification(path=str(mail_transcript), config_dir="relative", **args)


@pytest.mark.parametrize("change", [
    {"isSidechain": True}, {"isSidechain": "false"}, {"origin": {"kind": "human", "producer": "session-task"}},
    {"origin": None}, {"promptSource": "system"}, {"turnOrigin": "task_notification"},
    {"message": {"role": "assistant", "content": MAIL_PROMPT}}, {"sessionId": "another"}, {"promptId": "mismatch"},
])
def test_unrecognized_or_other_thread_entries_do_not_prove_human_input(mail_transcript, change):
    typed = {**NATIVE_NOTIFICATION, "promptId": "typed-prompt", "promptSource": "typed",
             "turnOrigin": "human", "origin": {"kind": "human"}}
    _write(mail_transcript, {**typed, **change})
    assert _origin(mail_transcript, prompt_id="typed-prompt") == "unknown"
