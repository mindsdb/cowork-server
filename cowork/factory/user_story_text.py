"""What agents change in a work item's User story, as text alone: the body of ``## State``, each checkbox under
``## Acceptance criteria``, and the text the coordinator adds before ``## State``.

Each function takes the page's Markdown and returns it with only that part changed, byte for byte. Who may call, the
page and its versions belong to ``mcp_tools`` and ``library``."""

import re
from collections.abc import Iterator, Sequence
from typing import NamedTuple

from markdown_it import MarkdownIt
from pydantic import BaseModel, ConfigDict, Field

from cowork.factory.findings_section import (
    _LEADING_BLANK_LINES, _LINE_BREAK, _appended_text, _label, _line_ends_before_an_append, _visible_lines,
    unclosed_block_end,
)
from cowork.factory.library_folder import front_matter_end
from cowork.factory.source_text import strip_hidden_characters
from cowork.factory.tray_message import tray_text

STATE_HEADING = "## State"
_STATE = "state"
_CRITERIA = "acceptance criteria"

#: A line that opens or closes a collapsible section, as Linear and HTML write it.
_FOLD = re.compile(r" {0,3}(?:>>>|\+\+\+|<details\b)", re.IGNORECASE)
_ANY_HEADING = re.compile(r" {0,3}#{1,6}(?:[ \t]|$)")
_LIST_ITEM = re.compile(r"[ \t]*(?:[-*+]|\d{1,9}[.)])(?:[ \t]|$)")
_CHECKBOX = re.compile(r"[ \t]*(?:[-*+]|\d{1,9}[.)])[ \t]+\[([ xX])\](?:[ \t]+(.*))?")

#: Reads the page's blocks alone, so each heading's words stay as written.
_BLOCKS = MarkdownIt("commonmark").disable("inline")

#: How many criteria a refusal lists, and how much of each. The start of a long one still names its checkbox.
_CHOICES_MAX = 40
_CHOICE_MAX_CHARS = 200


class AcceptanceCheck(BaseModel):
    """Whether one acceptance criterion is met."""

    model_config = ConfigDict(extra="forbid", strict=True)

    criterion: str = Field(min_length=1, description=(
        "The criterion's text as the User story has it, or its start when no other criterion starts that way."
    ))
    met: bool = Field(description="true ticks the criterion's checkbox, and false clears it.")


class StoryUpdateRefused(ValueError):
    """An update that changes nothing: ``str()`` is its code, and ``hint`` says what the agent does instead."""

    def __init__(self, code: str, *, hint: str) -> None:
        super().__init__(code)
        self.hint = hint

    def agent_text(self) -> str:
        return f"{self}: {self.hint}"


class _Heading(NamedTuple):
    line: int
    #: The line after the heading, and after its underline when it has one.
    after: int
    level: int
    label: str


class _Criterion(NamedTuple):
    line: int
    #: Where the character between the checkbox's brackets stands on its line.
    column: int
    text: str


def _headings(*, lines: list[str], nested: bool = False) -> Iterator[_Heading]:
    """Each level 1 and 2 heading as Markdown reads it, marked with ``#`` or with an underline. One inside a list or a
    quote starts no section, so only ``nested`` includes it."""
    tokens = _BLOCKS.parse("\n".join(lines))
    for token, inline in zip(tokens, tokens[1:]):
        if token.type == "heading_open" and token.tag in ("h1", "h2") and (nested or token.level == 0):
            assert token.map is not None
            yield _Heading(line=token.map[0], after=token.map[1], level=int(token.tag[1]),
                           label=" ".join(_label(inline.content).split()).casefold())


def _section(*, lines: list[str], label: str, ends_at_fold: bool = False) -> tuple[_Heading, int] | None:
    """The first level 2 heading ``label`` and the line its section ends before: the next level 1 or 2 heading, with
    ``ends_at_fold`` also the next fold, or the page's end. None when the page has no such heading."""
    start = front_matter_end(lines=lines)
    # Blank lines stand in for the front matter, so each heading keeps its line on the page.
    headings = list(_headings(lines=[""] * start + lines[start:]))
    for number, heading in enumerate(headings, start=1):
        if (heading.level, heading.label) != (2, label):
            continue
        end = headings[number].line if number < len(headings) else len(lines)
        if ends_at_fold:
            end = next((index for index, line in _visible_lines(lines=lines, start=heading.after)
                        if index < end and _FOLD.match(line)), end)
        return heading, end
    return None


def _newline(markdown: str) -> str:
    return "\r\n" if "\r\n" in markdown else "\n"


def _state_text(*, state: str) -> str:
    """``state`` as the section holds it: no hidden characters, no blank lines around it, and a code fence or a
    comment it leaves open closed. A heading or a fold in it would end the section, so it is refused."""
    text = _appended_text(markdown=strip_hidden_characters(text=state).rstrip())
    if not text:
        raise StoryUpdateRefused("invalid_argument", hint=(
            "State holds no text. Leave it out to keep the section as it is."
        ))
    lines = text.split("\n")
    if next(_headings(lines=lines, nested=True), None) is not None:
        raise StoryUpdateRefused("invalid_argument", hint=(
            "State holds a level 1 or 2 heading. Send the section's text without one."
        ))
    if any(_FOLD.match(line) for _, line in _visible_lines(lines=lines)):
        raise StoryUpdateRefused("invalid_argument", hint=(
            "State holds a collapsible section. Send short text, and put the details in your section of the Findings."
        ))
    return text


def _with_state(*, markdown: str, state: str) -> str:
    newline = _newline(markdown)
    text = _state_text(state=state).replace("\n", newline)
    parts = _LINE_BREAK.split(markdown)
    lines = parts[::2]
    found = _section(lines=lines, label=_STATE, ends_at_fold=True)
    if found is None:
        unclosed = unclosed_block_end(markdown)
        body = markdown
        if unclosed is not None:
            body += ("" if markdown.endswith(("\r", "\n")) else newline) + unclosed
        gap = _line_ends_before_an_append(head=body).replace("\n", newline) if body else ""
        return f"{body}{gap}{STATE_HEADING}{newline * 2}{text}{newline}"
    heading, end = found
    # The captured line breaks occupy the odd indexes, so a line starts at twice its index.
    before, after = "".join(parts[:2 * heading.after]), "".join(parts[2 * end:])
    section = "".join(parts[2 * heading.after:2 * end])
    if section.strip():
        blanks = _LEADING_BLANK_LINES.match(section)
        above, below = blanks.group() if blanks else "", section[len(section.rstrip()):]
    else:
        above = newline if before.endswith(("\r", "\n")) else newline * 2
        below = newline * 2 if after else newline
    return before + above + text + below + after


def _plain(text: str) -> str:
    """``text`` as ``work_item_get`` hands it to an agent, on one line with each run of whitespace as one space."""
    return " ".join(tray_text(text=text).split())


def _criteria(*, lines: list[str]) -> list[_Criterion]:
    """Each checkbox of the ``## Acceptance criteria`` section, with its text over all its lines."""
    found = _section(lines=lines, label=_CRITERIA)
    if found is None:
        return []
    heading, end = found
    criteria: list[_Criterion] = []
    previous = -2
    open_item = False
    for index, line in _visible_lines(lines=lines, start=heading.after):
        if index >= end:
            break
        checkbox = _CHECKBOX.fullmatch(line)
        if checkbox is not None:
            criteria.append(_Criterion(line=index, column=checkbox.start(1), text=_plain(checkbox.group(2) or "")))
            open_item = True
        elif (open_item and index == previous + 1 and line.strip() and not _LIST_ITEM.match(line)
                and not _ANY_HEADING.match(line) and not _FOLD.match(line)):
            criteria[-1] = criteria[-1]._replace(text=_plain(f"{criteria[-1].text} {line}"))
        else:
            open_item = False
        previous = index
    return criteria


def _listed(criteria: Sequence[_Criterion]) -> str:
    shown = "; ".join(f'"{criterion.text[:_CHOICE_MAX_CHARS]}"' for criterion in criteria[:_CHOICES_MAX])
    more = len(criteria) - _CHOICES_MAX
    return f"{shown}; and {more} more" if more > 0 else shown


def _named(*, criteria: Sequence[_Criterion], check: AcceptanceCheck) -> _Criterion:
    """The one criterion ``check`` names: by its whole text, or else by a beginning no other criterion has."""
    text = _plain(check.criterion)
    matches = [criterion for criterion in criteria if criterion.text == text] or [
        criterion for criterion in criteria if text and criterion.text.startswith(text)
    ]
    if not matches:
        raise StoryUpdateRefused("criterion_not_found", hint=(
            f'No acceptance checkbox reads "{text[:_CHOICE_MAX_CHARS]}". The User story has: {_listed(criteria)}.'
            " Nothing changed."
        ))
    if len(matches) > 1:
        raise StoryUpdateRefused("criterion_ambiguous", hint=(
            f'{len(matches)} acceptance checkboxes match "{text[:_CHOICE_MAX_CHARS]}": {_listed(matches)}. Send more of'
            " the text. When two read the same, leave them out and tell the user. Nothing changed."
        ))
    return matches[0]


def _with_checks(*, markdown: str, checks: Sequence[AcceptanceCheck]) -> str:
    parts = _LINE_BREAK.split(markdown)
    lines = parts[::2]
    criteria = _criteria(lines=lines)
    if not criteria:
        raise StoryUpdateRefused("no_acceptance_checkboxes", hint=(
            "The User story has no checkbox under Acceptance criteria. Send state alone, and record what you checked in"
            " your section of the Findings. Nothing changed."
        ))
    met: dict[_Criterion, bool] = {}
    for check in checks:
        criterion = _named(criteria=criteria, check=check)
        if met.setdefault(criterion, check.met) != check.met:
            raise StoryUpdateRefused("invalid_argument", hint=(
                f'Two checks disagree on "{criterion.text[:_CHOICE_MAX_CHARS]}". Send it once. Nothing changed.'
            ))
    for criterion, is_met in met.items():
        line = lines[criterion.line]
        if (line[criterion.column] != " ") != is_met:
            parts[2 * criterion.line] = line[:criterion.column] + ("x" if is_met else " ") + line[criterion.column + 1:]
    return "".join(parts)


def with_update(*, markdown: str, state: str | None, checks: Sequence[AcceptanceCheck]) -> str:
    """``markdown`` with ``state`` as the body of ``## State`` and each of ``checks`` set, or ``StoryUpdateRefused``
    with nothing changed. A page with no State section gets one at its end."""
    if checks:
        markdown = _with_checks(markdown=markdown, checks=checks)
    return markdown if state is None else _with_state(markdown=markdown, state=state)


def with_text_before_state(*, markdown: str, text: str) -> str:
    """``markdown`` with ``text`` added before ``## State``, or at its end when it has no such section, one blank line
    from the text around it. ``text`` goes in as ``_appended_text`` stores it."""
    added = _appended_text(markdown=text)
    parts = _LINE_BREAK.split(markdown)
    found = _section(lines=parts[::2], label=_STATE)
    start = len(parts) if found is None else 2 * found[0].line
    before, after = "".join(parts[:start]), "".join(parts[start:])
    if before:
        added = before + _line_ends_before_an_append(head=before) + added
    return added + _line_ends_before_an_append(head=added) + after if after else added
