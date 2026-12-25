from __future__ import annotations

import pytest

from cowork.coding.git_transport import GitCommandLine, split_git_command


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        (["status", "--porcelain"], GitCommandLine((), ("status", "--porcelain"))),
        (
            ["--no-replace-objects", "-c", "core.fsmonitor=false", "status"],
            GitCommandLine(("--no-replace-objects", "-c", "core.fsmonitor=false"), ("status",)),
        ),
        (["-C", "web", "--git-dir=.git", "log"], GitCommandLine(("-C", "web", "--git-dir=.git"), ("log",))),
        (["--attr-source", "HEAD", "status"], GitCommandLine(("--attr-source", "HEAD"), ("status",))),
        (["--shallow-file", ".git/shallow", "log"], GitCommandLine(("--shallow-file", ".git/shallow"), ("log",))),
        (["--config-env", "core.x=HOME", "diff"], GitCommandLine(("--config-env", "core.x=HOME"), ("diff",))),
        (["--version"], GitCommandLine(("--version",), ())),
        (["-c"], GitCommandLine(("-c",), ())),
        ([], GitCommandLine((), ())),
    ],
)
def test_split_git_command_finds_the_command_after_gits_own_options(arguments, expected):
    assert split_git_command(arguments) == expected
