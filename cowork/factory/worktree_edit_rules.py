"""The Edit rules Cowork gives an agent for its own folders: a writer's worktree rules once the user approves its plan
under Ask in the Inbox, and the asks that stay in auto mode.

An Ask in the Inbox writer runs in Claude Code's ``default`` mode, where every edit asks. The user's own approval
of the writer's plan allows edits inside each of its worktrees, and keeps four paths there asking, since each one
runs code later: a ``.git`` pointer file can name a Git folder whose ``core.fsmonitor`` runs on the next
``git status``, ``.codex/`` and ``.agents/`` change what a Codex agent in the same worktree runs, and ``.mcp.json``
starts MCP servers. Claude Code applies an ask rule before an allow rule. On 2.1.351 it already protects the
``.git`` file and ``.mcp.json``, but not ``.codex/`` or ``.agents/``.

Claude Code gets the rules two ways. The approval's PermissionRequest answer adds them to the running process
(``claude_hook_decisions.plan_decision``). Desktop main writes the same rules into the settings of a process it
starts again after the approval, or of a Build part the approved split plan started (cowork's
src/main/factory/session-settings.ts, ``worktreeEditRules``).

Auto mode approves an edit inside an agent's folders with no ask, and an ask rule still asks there. So auto mode itself
adds ask rules alone: the same four paths inside each folder Cowork made for the agent, and every edit inside each
folder it works in in place, which is the person's own (``auto_mode_edit_asks``). Desktop main writes them into the
settings of an agent that starts in auto mode, or whose go picked it (``launchEditRules`` in the same file). The
Inbox's switch to auto mode adds them to a running agent (``claude_permission_choices``). A Build part of an approved
split plan gets its worktree rules above in auto mode too, since a settings file that turns auto mode off starts it in
``default`` (``launches.part_takes_worktree_rules``).

cowork's session-settings.ts mirrors ``RULE_PATH_SPECIALS``, ``CARVE_OUTS``, the rule text, and the wider path an ask
rule takes for a folder no rule can name (``askPattern``, here ``_ask_pattern``). Its test pins the same vectors as
this module's test.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import PurePosixPath
from typing import NamedTuple

from cowork.factory.models import FactoryHostedTab

#: Characters that make a folder's path mean more than the folder in a Claude Code path rule, which follows the
#: gitignore pattern syntax, plus the parentheses that close the rule. A folder whose real path holds one gets no
#: allow rule, so its edits keep asking, and an ask rule names a folder above it. Mirrored in cowork's
#: src/main/factory/session-settings.ts.
RULE_PATH_SPECIALS = "*?[]\\!#()"

#: The paths inside a worktree whose edits keep asking after the approval, and in auto mode. Mirrored in cowork's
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


def _rule_can_name(*, real: str) -> bool:
    """Whether a rule can name the real path ``real``: it isn't the root, holds no rule special character or control
    character, and has no name that ends in a space, which gitignore drops."""
    if real == "/" or any(char in RULE_PATH_SPECIALS or ord(char) < 0x20 or ord(char) == 0x7F for char in real):
        return False
    return not any(name.endswith(" ") for name in real.split("/"))


def rule_folder(*, path: str) -> str | None:
    """``path``'s real path, or None for a path that isn't absolute on POSIX or that no rule can name
    (``_rule_can_name``)."""
    if not path.startswith("/"):
        return None
    real = os.path.realpath(path)
    return real if _rule_can_name(real=real) else None


def _ask_pattern(*, path: str) -> str:
    """The path an ask rule names the folder ``path`` by: its real path when a rule can name it, else the nearest
    folder above it that a rule can name followed by ``/**``, which stands for the names below that folder. A path
    that isn't absolute on POSIX, or with no such folder above it, takes ``/**``, which covers every folder. So an ask
    covers its folder and may cover more, never less. An allow rule can leave out a folder no rule can name, since its
    edits then keep asking, but an ask rule that left one out would ask for nothing there."""
    real = os.path.realpath(path) if path.startswith("/") else path
    if not real.startswith("/"):
        return "/**"
    if _rule_can_name(real=real):
        return real
    above = next((str(folder) for folder in PurePosixPath(real).parents if _rule_can_name(real=str(folder))), "")
    return f"{above}/**"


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


def auto_mode_edit_asks(*, folders: Sequence[str], in_place: bool) -> tuple[str, ...]:
    """The ask rules an agent gets in auto mode on ``folders``, its working folder and every other folder it has, each
    named by ``_ask_pattern``. An agent ``in_place`` works in the person's own folders, so every edit inside each one
    asks, since it may hold work that no Git history keeps. Cowork made every folder of any other agent, and only
    ``CARVE_OUTS`` ask there. No rule repeats."""
    patterns = [_ask_pattern(path=path) for path in folders]
    inside = ("**",) if in_place else CARVE_OUTS
    return tuple(dict.fromkeys(f"/{pattern}/{edits}" for pattern in patterns for edits in inside))


def writer_worktrees(*, tab: FactoryHostedTab) -> list[str]:
    """The worktrees an agent's tab edits in: its working folder when a worktree route made it, and the other
    repositories' worktrees it reaches with ``--add-dir``. A Project's own folder is the user's checkout, so it
    gets no rule."""
    return ([tab.cwd] if tab.worktree is not None else []) + list(tab.extra_dirs)
