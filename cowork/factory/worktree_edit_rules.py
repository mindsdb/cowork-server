"""The Edit rules a writer gets for its own worktrees once the user approves its plan under Ask in the Inbox.

An Ask in the Inbox writer runs in Claude Code's ``default`` mode, where every edit asks. The user's own approval
of the writer's plan allows edits inside each of its worktrees, and keeps four paths there asking, since each one
runs code later: a ``.git`` pointer file can name a Git folder whose ``core.fsmonitor`` runs on the next
``git status``, ``.codex/`` and ``.agents/`` change what a Codex agent in the same worktree runs, and ``.mcp.json``
starts MCP servers. Claude Code applies an ask rule before an allow rule. On 2.1.351 it already protects the
``.git`` file and ``.mcp.json``, but not ``.codex/`` or ``.agents/``.

Claude Code gets the rules two ways. The approval's PermissionRequest answer adds them to the running process
(``claude_hook_decisions.plan_decision``). Desktop main writes the same rules into the settings of a process it
starts again after the approval, or of a Build part the approved split plan started (cowork's
src/main/factory/session-settings.ts, ``worktreeEditRules``). That file mirrors ``RULE_PATH_SPECIALS``,
``CARVE_OUTS`` and the rule text, and its test pins the same vectors as this module's test.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import NamedTuple

from cowork.factory.models import FactoryHostedTab

#: Characters that make a folder's path mean more than the folder in a Claude Code path rule, which follows the
#: gitignore pattern syntax, plus the parentheses that close the rule. A folder whose real path holds one gets no
#: rule, so its edits keep asking. Mirrored in cowork's src/main/factory/session-settings.ts.
RULE_PATH_SPECIALS = "*?[]\\!#()"

#: The paths inside a worktree whose edits keep asking after the approval. Mirrored in cowork's
#: src/main/factory/session-settings.ts.
CARVE_OUTS = (".git", ".codex/**", ".agents/**", ".mcp.json")

#: The tool every rule names. Claude Code applies an ``Edit`` rule to every tool that edits files, Write included.
RULE_TOOL = "Edit"


class WorktreeEditRules(NamedTuple):
    """The rule contents, without the ``Edit(...)`` around them, as an ``addRules`` update carries them."""

    allow: tuple[str, ...]
    ask: tuple[str, ...]


#: An agent whose approval grants no edits.
NO_EDIT_RULES = WorktreeEditRules(allow=(), ask=())


def rule_folder(*, path: str) -> str | None:
    """``path``'s real path, or None when no rule can name it: a path that isn't absolute on POSIX, holds a rule
    special character or a control character, or has a name that ends in a space, which gitignore drops."""
    if not path.startswith("/"):
        return None
    real = os.path.realpath(path)
    if real == "/":
        return None
    if any(char in RULE_PATH_SPECIALS or ord(char) < 0x20 or ord(char) == 0x7F for char in real):
        return None
    if any(name.endswith(" ") for name in real.split("/")):
        return None
    return real


def worktree_edit_rules(*, folders: Sequence[str]) -> WorktreeEditRules:
    """The allow and ask rules for ``folders``. A leading ``//`` makes a rule's path absolute, so each rule is
    ``/`` followed by the folder's real path. A folder that ``rule_folder`` refuses, or that repeats one, gets
    none."""
    allow: list[str] = []
    ask: list[str] = []
    for path in folders:
        real = rule_folder(path=path)
        if real is None or f"/{real}/**" in allow:
            continue
        allow.append(f"/{real}/**")
        ask += [f"/{real}/{carve_out}" for carve_out in CARVE_OUTS]
    return WorktreeEditRules(allow=tuple(allow), ask=tuple(ask))


def writer_worktrees(*, tab: FactoryHostedTab) -> list[str]:
    """The worktrees an agent's tab edits in: its working folder when a worktree route made it, and the other
    repositories' worktrees it reaches with ``--add-dir``. A Project's own folder is the user's checkout, so it
    gets no rule."""
    return ([tab.cwd] if tab.worktree is not None else []) + list(tab.extra_dirs)
