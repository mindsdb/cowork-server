"""The lasting choices Claude Code's own prompt offers for one permission request, and the hook answer each sends.

Claude Code 2.1.348 hands a PermissionRequest hook ``permission_suggestions``, the changes its prompt would make
beside Yes. The card offers the same choices, less one that would change nothing, each for the agent's session
only: Claude Code writes every other destination to a settings file, which a card never does. The payload doesn't
cover every row of the prompt:

- Each Bash prompt that no ask rule forced also offers auto mode, in the manual and accept edits modes, when the
  agent's model runs auto mode. No suggestion names it.
- In plan mode, a Write, an Edit or an MCP tool comes with no suggestions, and its prompt still offers accept edits
  or "don't ask again" for the tool.
- When an ask rule or a PreToolUse hook's ask forces the prompt, the payload carries no suggestions. Bash then
  offers only Yes and No. An MCP tool still offers "don't ask again", whose rule Claude Code ignores, because the ask
  wins over an allow rule, so the card leaves it out. That covers each Linear and GitHub write, which desktop main's
  ask rules and read gate force (cowork's ``src/main/factory/ask-rules.ts``).
- For ``touch`` and other file commands, the suggestions also turn on accept edits, and the prompt offers only the
  folder.
- A Bash prompt keeps its own rule, which the payload doesn't carry (``claude_bash_rules``). It offers a folder and
  the payload's rules as one row, and a command with a line over 4096 characters offers no lasting choice at all.

The auto mode choice changes more than the prompt's row does. Auto mode approves an edit inside the agent's folders with
no ask, so desktop main gives an agent that starts in auto mode ask rules for its folders at launch, and an agent that
starts in another mode may lack them. The choice adds the same rules before it sets the mode
(``worktree_edit_rules.auto_mode_edit_asks``). A switch to auto mode in the Terminal adds none: Shift+Tab fires no hook,
and the auto mode choice of the agent's own prompt there doesn't use Cowork's answer.

A suggestion of another shape is left out, so the card offers what it can name, and Allow once and Deny stay.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from cowork.coding.command_approvals import command_warning
from cowork.factory.ask_answers import PermissionAnswer
from cowork.factory.claude_bash_rules import command_parts, offers_choices, prompt_rules
from cowork.factory.claude_hook_decisions import (
    AddDirectories, AddRules, AllowedRule, HookAnswer, PermissionDecision, PermissionUpdate, SetMode,
)
from cowork.factory.contract import ASKED_COMMANDS, runs_auto_mode
from cowork.factory.hook_inputs import PermissionRequest
from cowork.factory.permission_choices import ChoiceWarning, LastingAllow, PermissionChoice
from cowork.factory.worktree_edit_rules import RULE_TOOL

#: What Claude Code tells the agent when the person answers No with a note in its own prompt, before the note.
DENY_NOTE = (
    "The user doesn't want to proceed with this tool use. The tool use was rejected (eg. if it was a file edit, "
    "the new_string was NOT written to the file). To tell you how to proceed, the user said:\n"
)

_FILE_TOOLS = {"Write": "file_path", "Edit": "file_path", "MultiEdit": "file_path", "NotebookEdit": "notebook_path"}
#: The modes whose Bash prompt offers auto mode.
_AUTO_MODE_MODES = {"default", "acceptEdits"}

@dataclass(frozen=True)
class OfferedChoice:
    """A choice as the card shows it, and the changes its allow makes in the agent."""

    choice: PermissionChoice
    updates: tuple[PermissionUpdate, ...]


class _Suggested(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class _SuggestedRule(_Suggested):
    tool_name: str = Field(alias="toolName", min_length=1)
    rule_content: str | None = Field(default=None, alias="ruleContent", min_length=1)


class _SuggestedRules(_Suggested):
    type: Literal["addRules"]
    behavior: Literal["allow"]
    rules: list[_SuggestedRule] = Field(min_length=1)


class _SuggestedDirectories(_Suggested):
    type: Literal["addDirectories"]
    directories: list[str] = Field(min_length=1)


class _SuggestedMode(_Suggested):
    type: Literal["setMode"]
    mode: Literal["acceptEdits"]


def _suggestions(payload: PermissionRequest) -> list[_SuggestedRules | _SuggestedDirectories | _SuggestedMode]:
    parsed: list[_SuggestedRules | _SuggestedDirectories | _SuggestedMode] = []
    for item in payload.permission_suggestions or []:
        for shape in (_SuggestedRules, _SuggestedDirectories, _SuggestedMode):
            try:
                parsed.append(shape.model_validate(item))
                break
            except ValidationError:
                continue
    return parsed


def _rule_warning(rule: AllowedRule) -> ChoiceWarning | None:
    content = rule.rule_content or ""
    if rule.tool_name != "Bash" or not content.endswith("*"):
        return None
    return command_warning(content.removesuffix(":*").removesuffix("*").strip())


def _folder_warning(folder: str, *, home: str) -> ChoiceWarning | None:
    normalized = posixpath.normpath(folder)
    if normalized in {"/", "//"}:
        return "whole_disk"
    return "home_folder" if normalized == posixpath.normpath(home) else None


def _rule_text(rule: AllowedRule) -> str:
    """A rule as the card shows it: a Bash rule's command pattern, a site, a tool's name, or ``Tool(pattern)``."""
    if rule.rule_content is None:
        return rule.tool_name
    if rule.tool_name == "Bash":
        return rule.rule_content
    if rule.tool_name == "WebFetch" and rule.rule_content.startswith("domain:"):
        return rule.rule_content.removeprefix("domain:")
    return f"{rule.tool_name}({rule.rule_content})"


def _read_folder(rule: AllowedRule) -> str | None:
    """The absolute folder of a Read rule such as ``//private/tmp/x/**``, or None for any other Read rule."""
    content = rule.rule_content or ""
    if rule.tool_name != "Read" or not content.startswith("//") or not content.endswith("/**"):
        return None
    return content[1:-3] or "/"


def _choice(decision: LastingAllow, keeps: list[str], updates: list[PermissionUpdate],
            warnings: list[ChoiceWarning | None]) -> OfferedChoice:
    # any_code outranks the others: it says what the wider warnings say, and more.
    order: list[ChoiceWarning] = ["any_code", "whole_disk", "home_folder", "editable_scripts"]
    warning = next((name for name in order if name in warnings), None)
    return OfferedChoice(choice=PermissionChoice(decision=decision, keeps=keeps, warning=warning),
                         updates=tuple(updates))


def _rules_choices(rules: list[AllowedRule], *, home: str) -> list[OfferedChoice]:
    reads = [rule for rule in rules if _read_folder(rule) is not None]
    others = [rule for rule in rules if _read_folder(rule) is None]
    offered = []
    if others:
        offered.append(_choice("allow_rule", [_rule_text(rule) for rule in others], [AddRules(rules=others)],
                               [_rule_warning(rule) for rule in others]))
    if reads:
        folders = [_read_folder(rule) or "/" for rule in reads]
        offered.append(_choice("allow_reads", folders, [AddRules(rules=reads)],
                               [_folder_warning(folder, home=home) for folder in folders]))
    return offered


def _file_path(payload: PermissionRequest) -> str | None:
    field = _FILE_TOOLS.get(payload.tool_name)
    value = payload.tool_input.get(field) if field else None
    if not isinstance(value, str) or not value.strip():
        return None
    return posixpath.normpath(posixpath.join(payload.cwd or "", value))


def _inside(path: str, folder: str | None) -> bool:
    return folder is not None and posixpath.isabs(folder) and (
        path == posixpath.normpath(folder) or path.startswith(posixpath.normpath(folder).rstrip("/") + "/"))


def _without_suggestions(payload: PermissionRequest, *, home: str) -> list[OfferedChoice]:
    """The rows that change something when the payload carries no suggestions, all plan mode's. In any other mode an
    ask rule or a hook forced the prompt. Plan mode asks before each MCP tool its server doesn't mark read-only, and
    a saved allow doesn't lift that while the agent plans, so an MCP tool offers none there either. The rule would work
    after the plan, and the choice comes back at the tool's first ask after it."""
    path = _file_path(payload)
    if payload.permission_mode != "plan" or path is None:
        return []
    if _inside(path, payload.cwd):
        return [_choice("allow_edits", [], [SetMode(mode="acceptEdits")], [])]
    folder = posixpath.dirname(path)
    return [_choice("allow_edits_folder", [folder], [SetMode(mode="acceptEdits"), AddDirectories(directories=[folder])],
                    [_folder_warning(folder, home=home)])]


def _suggested_rules(suggested: list[_SuggestedRules | _SuggestedDirectories | _SuggestedMode]) -> list[AllowedRule]:
    return [AllowedRule(tool_name=one.tool_name, rule_content=one.rule_content)
            for item in suggested if isinstance(item, _SuggestedRules) for one in item.rules]


def _asked(command: str, *, words: tuple[str, ...]) -> bool:
    """Whether the launch's ask rules for ``words`` match ``command``, in the forms cowork's
    src/main/factory/ask-rules.ts writes them: the words in order, any of them after a global option, which starts
    with ``-`` and may run on to the next word, and then anything."""
    gaps = "".join(rf"(?: -.*)? {re.escape(word)}" for word in words[1:])
    return re.fullmatch(rf"{re.escape(words[0])}{gaps}(?: .*)?", command) is not None


def _asks_first(command: str) -> bool:
    """Whether a part of ``command``, after its assignments, is one that each Factory launch asks before."""
    return any(_asked(re.sub(r"^(?:\w+=\S*\s+)+", "", part), words=words)
               for part in command_parts(command) for words in ASKED_COMMANDS)


def _auto_mode_choice(asks: Sequence[str]) -> OfferedChoice:
    """Auto mode, with ``asks`` first, so the asks are in place before the mode turns on."""
    rules = [AllowedRule(tool_name=RULE_TOOL, rule_content=ask) for ask in asks]
    updates: list[PermissionUpdate] = [AddRules(behavior="ask", rules=rules)] if rules else []
    return _choice("allow_auto", [], [*updates, SetMode(mode="auto")], [])


def _bash_choices(
    payload: PermissionRequest, *, auto_mode_asks: Sequence[str] | None, home: str,
) -> list[OfferedChoice]:
    """A Bash prompt's one lasting row, then auto mode. The row allows a folder, reads from a folder, or the rule
    the prompt keeps, and a folder beside the payload's rules allows both. A file command's suggestions also turn
    on accept edits, and its prompt offers only the folder. An ask rule's prompt, whose payload has no suggestions,
    offers neither row.

    Each Factory launch asks before ``git push`` and gh's writes, and an ask rule wins over an allow rule, so a
    lasting row for one would never take effect. Claude Code sends no suggestions for one, and the card offers
    neither row even when a payload carries them."""
    command = payload.tool_input.get("command")
    if (not isinstance(command, str) or not offers_choices(command) or payload.permission_suggestions is None
            or _asks_first(command)):
        return []
    suggested = _suggestions(payload)
    rules = _suggested_rules(suggested)
    reads = [rule for rule in rules if _read_folder(rule) is not None]
    bash = [rule.rule_content for rule in rules if rule.tool_name == "Bash" and rule.rule_content]
    folders = [folder for item in suggested if isinstance(item, _SuggestedDirectories) for folder in item.directories]
    places = [*folders, *(_read_folder(rule) or "/" for rule in reads)]
    place_warnings = [_folder_warning(place, home=home) for place in places]
    offered = []
    if places and bash:
        kept = [AllowedRule(tool_name="Bash", rule_content=rule) for rule in bash]
        updates: list[PermissionUpdate] = [AddDirectories(directories=folders)] if folders else []
        offered.append(_choice("allow_folder", [*places, *bash], [*updates, AddRules(rules=[*reads, *kept])],
                               [*place_warnings, *(_rule_warning(rule) for rule in kept)]))
    elif folders:
        offered.append(_choice("allow_folder", folders, [AddDirectories(directories=folders)], place_warnings))
    elif reads:
        offered.append(_choice("allow_reads", places, [AddRules(rules=reads)], place_warnings))
    elif kept_rules := [AllowedRule(tool_name="Bash", rule_content=rule) for rule in prompt_rules(command, bash)]:
        offered.append(_choice("allow_rule", [_rule_text(rule) for rule in kept_rules], [AddRules(rules=kept_rules)],
                               [_rule_warning(rule) for rule in kept_rules]))
    if (auto_mode_asks is not None and payload.permission_mode in _AUTO_MODE_MODES
            and runs_auto_mode(model=payload.model)):
        offered.append(_auto_mode_choice(auto_mode_asks))
    return offered


def offered_choices(
    payload: PermissionRequest, *, auto_mode_asks: Sequence[str] | None, home: str | None = None,
) -> list[OfferedChoice]:
    """Every lasting choice the agent's own prompt offers for ``payload``, in its order, each for the session only.
    ``auto_mode_asks`` are the ask rules the auto mode choice adds (``worktree_edit_rules.auto_mode_edit_asks``), or
    None when the agent's folders aren't known, which leaves that choice out."""
    home = home if home is not None else str(Path.home())
    if payload.tool_name == "Bash":
        return _bash_choices(payload, auto_mode_asks=auto_mode_asks, home=home)
    if payload.permission_suggestions is None:
        return _without_suggestions(payload, home=home)
    suggested = _suggestions(payload)
    folders = [folder for item in suggested if isinstance(item, _SuggestedDirectories) for folder in item.directories]
    edits = any(isinstance(item, _SuggestedMode) for item in suggested)
    offered = _rules_choices(_suggested_rules(suggested), home=home)
    warnings = [_folder_warning(folder, home=home) for folder in folders]
    if folders and not edits:
        offered.append(_choice("allow_folder", folders, [AddDirectories(directories=folders)], warnings))
    elif folders:
        offered.append(_choice("allow_edits_folder", folders,
                               [SetMode(mode="acceptEdits"), AddDirectories(directories=folders)], warnings))
    elif edits:
        offered.append(_choice("allow_edits", [], [SetMode(mode="acceptEdits")], []))
    return offered


def hook_decision(*, answer: PermissionAnswer, offered: list[OfferedChoice], from_subagent: bool) -> HookAnswer | None:
    """The hook's answer: Allow once, a choice the card offered with its changes, or a deny.

    A plain deny stops the agent, as No in Claude Code's own prompt does, and a subagent's deny leaves its lead
    running. A deny with a note tells the agent the note, in Claude Code's own words, and lets it go on. None for a
    choice this hold didn't offer, which leaves the dialog to the terminal."""
    if answer.decision == "deny":
        if answer.note is not None:
            return HookAnswer.of(PermissionDecision(behavior="deny", message=DENY_NOTE + answer.note))
        return HookAnswer.of(PermissionDecision(behavior="deny", interrupt=None if from_subagent else True))
    if answer.decision == "allow_once":
        return HookAnswer.of(PermissionDecision(behavior="allow"))
    for item in offered:
        if item.choice.decision == answer.decision:
            return HookAnswer.of(PermissionDecision(behavior="allow", updated_permissions=list(item.updates)))
    return None
