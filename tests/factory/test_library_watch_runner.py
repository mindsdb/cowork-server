"""Run the Library watcher's native watch in a helper process."""

import os
import subprocess
import sys
import threading
import time

import pytest
from watchfiles import Change, watch

from cowork.factory import library_watch_runner
from cowork.factory.library_watch_child import WATCH_LINE, WatchBatch, WatchRequest, _well_formed
from cowork.factory.library_watch_runner import ChildCommand, child_command, watch_in_child
from cowork.schemas.export_child import ChildLimits
from cowork.services import export_runner

#: The poll watcher reports a change whatever the system's event service does,
#: so these tests of the helper's lines and exits never wait on it.
OPTIONS = dict(
    watch_filter=None, force_polling=True, debounce=180, step=40, rust_timeout=200, yield_on_timeout=True,
    raise_interrupt=False, ignore_permission_denied=True,
)


def _first_changes(*, subscription, seconds=20):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        changes = next(subscription)
        if changes:
            return changes
    raise AssertionError("no change arrived")


def _stand_in(*, monkeypatch, code):
    """Start ``python -c code`` in the helper's place."""
    command = ChildCommand(argv=[sys.executable, "-I", "-c", code], environment={})
    monkeypatch.setattr(library_watch_runner, "child_command", lambda: command)


def test_the_helper_reports_an_edit_as_a_watch_in_this_process_does(tmp_path):
    page = tmp_path / "notes" / "page.md"
    page.parent.mkdir()
    page.write_text("original")
    here = watch(page.parent, recursive=False, **OPTIONS)
    helper = watch_in_child(page.parent, recursive=False, **OPTIONS)
    try:
        assert next(here) == next(helper) == set()
        page.write_text("edited outside, and longer")
        # The poll watcher compares a file's time in whole seconds.
        later = page.stat().st_mtime + 5
        os.utime(page, (later, later))
        expected = {(Change.modified, str(page))}
        assert _first_changes(subscription=here) == _first_changes(subscription=helper) == expected
    finally:
        here.close()
        helper.close()
    assert helper.ended


def test_a_watch_that_cannot_open_raises_what_a_watch_in_this_process_raises(tmp_path):
    missing = tmp_path / "gone"
    with pytest.raises(FileNotFoundError):
        next(watch(missing, recursive=False, **OPTIONS))
    helper = watch_in_child(missing, recursive=False, **OPTIONS)
    try:
        with pytest.raises(FileNotFoundError):
            next(helper)
    finally:
        helper.close()


def test_close_from_another_thread_ends_a_next_that_waits(monkeypatch, tmp_path):
    """A helper can take long to open its watch. The run's stop closes it
    from the event loop's thread, and the worker that waits for its first
    line returns at once."""
    _stand_in(monkeypatch=monkeypatch, code="import time; time.sleep(120)")
    helper = watch_in_child(tmp_path, recursive=False, **OPTIONS)
    raised = []

    def wait_for_a_line():
        try:
            next(helper)
        except RuntimeError as error:
            raised.append(error)

    worker = threading.Thread(target=wait_for_a_line)
    worker.start()
    time.sleep(0.3)
    assert worker.is_alive() and not helper.ended
    helper.close()
    worker.join(timeout=10)

    assert not worker.is_alive() and len(raised) == 1 and helper.ended
    with pytest.raises(RuntimeError):
        next(helper)
    helper.close()


@pytest.mark.parametrize(("code", "message"), [
    ("pass", "ended"),
    ("import sys; sys.stdout.write('{\"kind\": \"batch\", \"changes\": []}'); sys.stdout.flush()", "ended"),
    ("print('not a line of the helper')", "can't read"),
    ("print('{\"kind\": \"batch\", \"changes\": [[9, \"/a\"]]}')", "can't read"),
], ids=["no line", "a line with no end", "not JSON", "an unknown change"])
def test_a_helper_that_ends_early_or_writes_what_this_side_cannot_read_raises(monkeypatch, tmp_path, code, message):
    """Each reads as a failed watch, never as a batch with no changes, so
    the watcher's run loop opens the watch again. A line the helper died
    before ending is no batch either, whatever it holds."""
    _stand_in(monkeypatch=monkeypatch, code=code)
    helper = watch_in_child(tmp_path, recursive=False, **OPTIONS)
    try:
        with pytest.raises(RuntimeError, match=message):
            next(helper)
    finally:
        helper.close()


def test_the_helper_exits_once_nothing_reads_its_output(tmp_path):
    """A sidecar that dies closes no helper. The helper writes a line at
    every timeout, finds the pipe gone, and exits without a word."""
    command = child_command()
    request = WatchRequest(paths=[str(tmp_path)], recursive=False, **{
        name: value for name, value in OPTIONS.items() if name not in ("watch_filter", "raise_interrupt")
    })
    process = subprocess.Popen(
        command.argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=command.environment,
    )
    try:
        process.stdin.write(request.model_dump_json().encode() + b"\n")
        process.stdin.close()
        assert WATCH_LINE.validate_json(process.stdout.readline()) == WatchBatch(changes=[])
        process.stdout.close()
        assert process.wait(timeout=20) == 0
        assert process.stderr.read() == b""
    finally:
        process.kill()
        process.wait()
        process.stderr.close()


def test_the_helper_starts_as_the_export_process_does():
    """The same interpreter, isolation and environment, which
    ``export_runner.child_command`` explains, and this package's own module."""
    export = export_runner.child_command(limits=ChildLimits(memory_bytes=1, wall_seconds=1.0))
    command = child_command()
    module = export.argv.index("-m")
    assert command.argv == [*export.argv[:module], "-m", "cowork.factory.library_watch_child"]
    assert command.environment == export.environment


@pytest.mark.parametrize("unsupported", [{"watch_filter": lambda change, path: True}, {"raise_interrupt": True}])
def test_the_helper_takes_no_filter_and_raises_no_interrupt(monkeypatch, tmp_path, unsupported):
    monkeypatch.setattr(subprocess, "Popen", lambda *_, **__: pytest.fail("started a process"))
    with pytest.raises(ValueError):
        watch_in_child(tmp_path, recursive=False, **{**OPTIONS, **unsupported})


def test_close_kills_a_helper_that_ignores_the_request_to_end(monkeypatch, tmp_path):
    monkeypatch.setattr(library_watch_runner, "_EXIT_GRACE_SECONDS", 0.3)
    _stand_in(monkeypatch=monkeypatch, code=(
        "import signal, sys, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "print('{\"kind\": \"batch\", \"changes\": []}', flush=True); time.sleep(120)"
    ))
    helper = watch_in_child(tmp_path, recursive=False, **OPTIONS)
    assert next(helper) == set()

    started = time.monotonic()
    helper.close()

    assert helper.ended and time.monotonic() - started < 10


def test_a_name_that_is_not_unicode_still_makes_a_line():
    """Python reads such a name with a lone surrogate, which no JSON line
    carries. Its replacement is one, and names no page."""
    path = "/notes/caf\udce9.md"
    line = WatchBatch(changes=[(2, _well_formed(path=path))]).model_dump_json()
    assert WATCH_LINE.validate_json(line) == WatchBatch(changes=[(2, "/notes/caf\ufffd.md")])
    assert _well_formed(path="/notes/café.md") == "/notes/café.md"
