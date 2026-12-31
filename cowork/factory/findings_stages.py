"""Place each stage's section on a work item's Findings, and read and change what is under it.

The page holds one ``## <Stage>`` section for each stage that wrote one, in flow order. Everything here is a pure
function over the page's text. Its stage names come from ``cowork.factory.handoffs.stage_names``.
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import NamedTuple

from cowork.factory.findings_section import (
    _INLINE, _appended_text, _line_ends_before_an_append, _visible_lines, page_lines, section_body, section_headings,
    sections, unclosed_block_end,
)

EARLIER_DESCRIPTION = "Earlier description"
#: The section of one numbered session of a stage. It belongs to the session that writes it.
SESSION_HEADING = re.compile(r"## Session [1-9][0-9]*")
#: The sections that stay below the stages, in their order.
_BELOW_THE_STAGES = ("## Earlier findings", f"## {EARLIER_DESCRIPTION}", "## Change log")
_DECISIONS = "### Decisions"
#: A decision Cowork recorded, as ``cowork.factory.library.append_auto_decision`` dates it.
_DATED_DECISION = re.compile(r"\*\*\d{4}-\d\d-\d\d \d\d:\d\d\*\* · .+")
_ATX_HEADING = re.compile(r" {0,3}(#{1,6})(?=[ \t]|$)")


def section_text(markdown: str, *, title: str) -> str:
    """What the page holds under ``## <title>``, without the heading, or an empty text when it has no such section."""
    return next((section_body(text) for name, text in sections(markdown=markdown) if name == f"## {title}"), "")


def _place(names: list[str], *, title: str, stages: Sequence[str], sessions: Mapping[str, Sequence[str]]) -> int:
    """Which of the page's sections, by index in ``names``, a new ``## <title>`` section goes above."""
    titles = [name.removeprefix("## ") for name in names]
    own = next((index for index, name in enumerate(titles) if title in sessions.get(name, ())), None)
    if own is not None:
        return own
    # What each section belongs with: a session with its stage, or with the section above it when ``sessions`` lacks it.
    groups: list[str] = []
    for index, name in enumerate(titles):
        if name in sessions:
            groups.append(sessions[name][0])
        else:
            groups.append(groups[-1] if SESSION_HEADING.fullmatch(names[index]) else name)

    def below(group: str) -> int:
        index = (titles if group in titles else groups).index(group) + 1
        while index < len(groups) and groups[index] == group:
            index += 1
        return index

    stage = sessions.get(title, (title,))[0]
    if stage in groups:
        return below(stage)
    if stage in stages:
        place = stages.index(stage)
        earlier = [name for name in stages[:place] if name in groups]
        if earlier:
            return below(earlier[-1])
        later = [groups.index(name) for name in stages[place + 1:] if name in groups]
        if later:
            return min(later)
    heading = f"## {title}"
    below_it = _BELOW_THE_STAGES[_BELOW_THE_STAGES.index(heading) + 1:] if heading in _BELOW_THE_STAGES else _BELOW_THE_STAGES
    return next((index for index, name in enumerate(names) if name in below_it), len(names))


def _written(*, heading: str, text: str, newline: str, last: bool) -> str:
    """A section as Cowork writes it, ``last`` on its page or above another. A code fence or a comment ``text`` leaves
    open is closed."""
    block = newline.join(page_lines(_appended_text(markdown=text).rstrip()))
    return heading + newline * 2 + block + newline * (1 if last else 2)


def with_section(
    markdown: str, *, title: str, text: str, stages: Sequence[str],
    sessions: Mapping[str, Sequence[str]] = MappingProxyType({}),
) -> str:
    """The page with ``text`` as everything under ``## <title>``, and every other section as it was.

    A section the page has is replaced where it stands. ``sessions`` names the agents above each session, its stage
    first, and a new section goes above the first session on the page that started under its agent. When the page has
    none, a stage goes in its place in ``stages``, the stages in flow order. A session goes below its stage and the
    sessions that already follow that one, or in its stage's place while the page lacks the stage. Any other section
    goes below the stages, above the links to earlier findings, the earlier description and the change log. Blank text
    changes nothing, so the page never holds an empty heading."""
    if not text.strip():
        return markdown
    newline = "\r\n" if "\r\n" in markdown else "\n"
    heading = f"## {title}"
    page = list(sections(markdown=markdown))
    names = [name for name, _ in page]
    replaced = heading in names
    index = names.index(heading) if replaced else _place(names, title=title, stages=stages, sessions=sessions)
    above = "".join(text for _, text in page[:index])
    below = "".join(text for _, text in page[index + replaced:])
    if above and not replaced:
        end = unclosed_block_end(above)
        if end is not None:
            above += newline + end
        above += _line_ends_before_an_append(head=above).replace("\n", newline)
    return above + _written(heading=heading, text=text, newline=newline, last=not below) + below


def with_sections_added_since(
    markdown: str, *, base: str, other: str, stages: Sequence[str], sessions: Mapping[str, Sequence[str]],
) -> str:
    """The page with each section that ``other`` added to their common ``base`` and ``markdown`` doesn't have. A
    session's section goes where ``sessions`` says. One that ``sessions`` lacks belongs with the nearest section above
    it in ``other`` that isn't a session's."""
    held = {name for text in (base, markdown) for name, _ in sections(markdown=text)}
    added = list(sections(markdown=other))
    above = ""
    places: dict[str, Sequence[str]] = {}
    for name, _ in added:
        if SESSION_HEADING.fullmatch(name):
            places[name.removeprefix("## ")] = (above,)
        else:
            above = name.removeprefix("## ")
    places.update(sessions)
    for name, text in added:
        if name.startswith("## ") and name not in held:
            markdown = with_section(
                markdown, title=name.removeprefix("## "), text=section_body(text), stages=stages, sessions=places,
            )
    return markdown


def _old_report(parts: Sequence[tuple[str, str]], *, stage: str) -> int | None:
    """Which of a page's ``parts`` is the one ``### <stage>`` of its ``## Findings``, where a page in the old layout
    holds a stage's report. None when the page has no such heading there, or more than one."""
    section = ""
    found: list[int] = []
    for index, (name, _) in enumerate(parts):
        if not name.startswith("### "):
            section = name
        elif section == "## Findings" and name == f"### {stage}":
            found.append(index)
    return found[0] if len(found) == 1 else None


class PageLines(NamedTuple):
    """A page's lines of text, those of one stage's report and the others."""

    report: frozenset[str]
    rest: frozenset[str]


def _text_lines(text: str) -> frozenset[str]:
    return frozenset(line.strip() for line in page_lines(text)) - {""}


def lines_around_report(markdown: str, *, stage: str, old_layout: bool) -> PageLines:
    """The lines of the report under the page's ``## <stage>``, or in the ``old_layout`` under the ``### <stage>`` of
    its ``## Findings`` (``_old_report``), without the decisions Cowork recorded there, and the page's other lines."""
    parts = list(sections(markdown=markdown, stages=old_layout))
    if old_layout:
        index = _old_report(parts, stage=stage)
    else:
        index = next((index for index, (name, _) in enumerate(parts) if name == f"## {stage}"), None)
    if index is None:
        return PageLines(report=frozenset(), rest=_text_lines(markdown))
    report = section_body(parts[index][1])
    return PageLines(
        report=_text_lines(report) - {_DECISIONS, *dated_decisions(report)},
        rest=_text_lines("\n".join(text for place, (_, text) in enumerate(parts) if place != index)),
    )


def with_report_in_the_old_layout(markdown: str, *, stage: str, report: str) -> str | None:
    """The page with ``report`` in the place of the stage's report in the old layout. None when the page has none there
    (``_old_report``), and when that report leaves a block open, since its part then holds the sections below it too."""
    parts = list(sections(markdown=markdown, stages=True))
    index = _old_report(parts, stage=stage)
    if index is None or unclosed_block_end(parts[index][1]) is not None:
        return None
    parts[index] = (f"### {stage}", _written(
        heading=page_lines(parts[index][1])[0], text=report, newline="\r\n" if "\r\n" in markdown else "\n",
        last=index == len(parts) - 1,
    ))
    return "".join(text for _, text in parts)


def demoted(markdown: str, *, highest: int = 3) -> str:
    """``markdown`` with its headings moved down together until its highest is level ``highest``, so it fits under a
    section's heading and none of its own starts a section of the page."""
    lines = page_lines(markdown)
    # Each heading's first line, with the line after it and its level.
    headings = {
        index: (index + 1, len(match.group(1)))
        for index, line in _visible_lines(lines=lines) if (match := _ATX_HEADING.match(line)) is not None
    }
    for token in _INLINE.parse("\n".join(lines)):
        if token.type == "heading_open" and token.level == 0 and token.markup in ("=", "-") and token.map is not None:
            headings[token.map[0]] = (token.map[1], int(token.tag[1:]))
    shift = highest - min((level for _, level in headings.values()), default=highest)
    if shift <= 0:
        return markdown
    for start, (end, level) in headings.items():
        marks = "#" * min(level + shift, 6)
        if end == start + 1:
            lines[start] = _ATX_HEADING.sub(marks, lines[start], count=1)
        else:
            lines[start:end] = [f"{marks} {' '.join(line.strip() for line in lines[start:end - 1])}", *[""] * (end - start - 1)]
    return "\n".join(lines)


def dated_decisions(text: str) -> list[str]:
    """The decisions Cowork recorded under a section's ``### Decisions``, newest first."""
    return [
        line for name, part in sections(markdown=text, stages=True) if name == _DECISIONS
        for _, line in _visible_lines(lines=page_lines(part)) if _DATED_DECISION.fullmatch(line)
    ]


def holds_only_dated_decisions(text: str) -> bool:
    """Whether a section holds no words but the decisions Cowork recorded."""
    recorded = {"", _DECISIONS, *dated_decisions(text)}
    return all(line.strip() in recorded for line in page_lines(text))


def with_decisions(text: str, *, entries: Iterable[str]) -> str:
    """A section's text with ``entries`` right under its ``### Decisions`` heading, which goes at the text's end when
    it has none."""
    block = "\n\n".join(entries)
    if not block:
        return text
    lines = page_lines(text)
    heading = next((index for index, name in section_headings(lines=lines, stages=True) if name == _DECISIONS), None)
    if heading is None:
        above = _appended_text(markdown=text).rstrip()
        return "\n\n".join(part for part in (above, _DECISIONS, block) if part)
    below = "\n".join(lines[heading + 1:]).lstrip("\n")
    return "\n\n".join(part for part in ("\n".join(lines[:heading + 1]), block, below) if part)
