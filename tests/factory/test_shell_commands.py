"""A Codex command compares and shows as the agent wrote it, without the login-shell wrapper Codex adds."""

import pytest

from cowork.coding.redaction import REDACTED
from cowork.factory.shell_commands import shown_command, unwrapped_command


@pytest.mark.parametrize(("command", "expected"), [
    ("/bin/zsh -lc 'make test'", "make test"),
    ("bash -lc \"uv run pytest -q tests/a.py\"", "uv run pytest -q tests/a.py"),
    ("/usr/bin/bash -c 'cd app && npm test'", "cd app && npm test"),
    ("sh -c ls", "ls"),
    ("  make test  ", "make test"),
    ("make test", "make test"),
    # Not the wrapper: an unknown shell, an option without c, extra arguments, or text shlex can't split.
    ("python -c 'print(1)'", "python -c 'print(1)'"),
    ("bash -l 'make test'", "bash -l 'make test'"),
    ("bash -lc 'make test' extra", "bash -lc 'make test' extra"),
    ("bash -lc 'unterminated", "bash -lc 'unterminated"),
])
def test_unwrapped_command(command, expected):
    assert unwrapped_command(command) == expected


def test_a_command_with_a_credential_shows_as_redacted():
    assert shown_command("/bin/zsh -lc 'make test'") == "make test"
    assert shown_command("/bin/zsh -lc 'curl -u admin:hunter2 https://example.test'") == REDACTED
    assert shown_command(f"/bin/zsh -lc 'deploy --token {REDACTED}'") == REDACTED
