"""A Codex command compares and shows as the agent wrote it, without the login-shell wrapper Codex adds."""

import pytest

from cowork.coding.redaction import REDACTED
from cowork.factory.shell_commands import can_hide_a_failure, shown_command, unwrapped_command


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


def test_text_shlex_cant_split_shows_unless_it_carries_a_credential():
    heredoc = "uv run python - <<'EOF'\n# Check the parser's output\nimport app\nEOF"
    assert shown_command(heredoc) == heredoc
    assert shown_command("echo it's done") == "echo it's done"
    # The redactor, or a credential option, URL user or password client in the whole text, still hides it.
    assert shown_command("API_TOKEN=abc123 echo it's done") == REDACTED
    assert shown_command("deploy --token abc123 'unterminated") == REDACTED
    assert shown_command("git clone https://user:pw@example.test/repo.git 'unterminated") == REDACTED
    assert shown_command("mysql -p hunter2 'unterminated") == REDACTED


@pytest.mark.parametrize(("command", "hides"), [
    ("make test", False),
    ("  make test\n", False),
    ("cd web && npm test", False),
    ("make test 2>&1", False),
    ("make test &>/dev/null > out.txt", False),
    ("(cd web && npm test)", False),
    # Operators inside a quoted word don't count.
    ("echo 'a || b; c & d' && make test", False),
    ("cut -d'|' -f1 data.csv", False),
    ("echo \"one\ntwo\"", False),
    ("make test || true", True),
    ("make test||true", True),
    ("make test; true", True),
    ("make test | tee out.txt", True),
    ("make test |& tee out.txt", True),
    ("make test &", True),
    ("make test\ntrue", True),
    ("make test # comment\ntrue", True),
    ("echo it's done", True),
])
def test_can_hide_a_failure(command, hides):
    assert can_hide_a_failure(command) is hides
