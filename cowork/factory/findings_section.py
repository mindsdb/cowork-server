"""Read the sections of a findings page.

The "Needs your word" parser follows the rule the built-in
findings skill states (``cowork/skills_builtin/findings-format/SKILL.md``,
"Cowork reads the section by this rule"), and its tests run over the skill's
sample pages in ``tests/factory/fixtures/findings_pages``.

The read is one pass over the page's lines, so a 2 MB page with thousands of
unclosed fences or comments reads in linear time.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from markdown_it import MarkdownIt

from cowork.factory.work_item_contracts import FLOW_AGENT_LABELS

SECTION_HEADING = "## Needs your word"
#: The line Cowork writes under an item when the user answers it in the Inbox.
ANSWER_PREFIX = "  **Answer (user):**"

_ITEM = re.compile(r"- \[(q[1-9][0-9]*)\] (.*)")
# Linear can reserialize Markdown lists when it saves the shared document.
_SHARED_ITEM = re.compile(r"[-*+] \[(q[1-9][0-9]*)\] (.*)")
_LIST_ENTRY = re.compile(r"[-*+][ \t]")
#: A backtick fence's opening line holds no other backtick, as CommonMark has it, so ```code``` is inline code.
_FENCE_OPEN = re.compile(r" {0,3}(?:(`{3,})[^`]*|(~{3,}).*)")
#: A list mark, with the spaces between it and its item's text.
_LIST_MARK = re.compile(r" {0,3}(?:[-*+]|[0-9]{1,9}[.)])(?: {1,4}(?=[^ ])| (?= )| ?$)")
_LEVEL_1_OR_2_HEADING = re.compile(r" {0,3}#{1,2}(?:[ \t]|$)")
_COMMENT_OPEN = re.compile(r" {0,3}<!--")
_COMMENT_CLOSE = "-->"
#: A line ends at CRLF, a lone CR or LF, as the reader and the editor count lines.
_LINE_BREAK = re.compile(r"(\r\n|\r|\n)")


@dataclass(frozen=True)
class NeedsYourWordItem:
    key: str
    #: The item's line on the page, counted from 1.
    line: int
    text: str
    answered: bool


def page_lines(markdown: str) -> list[str]:
    """The page's lines as the window numbers them: split at each CRLF, lone CR or LF, without the break."""
    return _LINE_BREAK.split(markdown)[0::2]


def _has_text(line: str) -> bool:
    """Whether a line holds anything but spaces and tabs. A line that doesn't is blank in Markdown, and any other
    whitespace is text."""
    return bool(line.strip(" \t"))


def _fence_marker(line: str) -> str | None:
    match = _FENCE_OPEN.fullmatch(line)
    return (match.group(1) or match.group(2)) if match else None


def _closes(line: str, marker: str) -> bool:
    """A fence closes only at a line of the same character, at least as long, indented at most three spaces."""
    stripped = line.rstrip(" \t")
    body = stripped.lstrip(" ")
    if len(stripped) - len(body) > 3 or len(body) < len(marker):
        return False
    return body == marker[0] * len(body)


class _Place(NamedTuple):
    """What is open where a read of the page has come to, line by line."""

    #: The column where the text of each open list item starts, the outermost item first.
    items: tuple[int, ...] = ()
    #: What closes the open code fence or HTML comment, the fence's marker or ``-->``, or an empty text when none is.
    marker: str = ""
    #: The line that closes that block at the text's end, indented as the block's first line is, or None for a fence
    #: right after a list mark, which ends with its item.
    end: str | None = None


def _read_line(line: str, *, place: _Place, in_items: bool = True) -> tuple[_Place, bool]:
    """The place below ``line``, which stands at ``place``, and whether a code fence or a comment holds the line. As in
    Markdown, a fence that opens in a list item ends with the item. Without ``in_items``, the read knows no list
    items."""
    if place.marker == _COMMENT_CLOSE:
        return _Place(items=place.items) if _COMMENT_CLOSE in line else place, True
    if not _has_text(line):
        return place, bool(place.marker)
    text = line.expandtabs(4)
    indent = len(text) - len(text.lstrip(" "))
    if place.items and place.items[-1] > indent:
        place = _Place(items=tuple(column for column in place.items if column <= indent))
    column = place.items[-1] if place.items else 0
    if place.marker:
        return _Place(items=place.items) if _closes(text[column:], place.marker) else place, True
    marks: list[int] = []
    while in_items and (mark := _LIST_MARK.match(text, column)) is not None:
        column = mark.end()
        marks.append(column)
    items = (*place.items, *marks) if marks else place.items
    if (marker := _fence_marker(text[column:])) is not None:
        return _Place(items=items, marker=marker, end=None if marks else " " * indent + marker), True
    if (comment := _COMMENT_OPEN.match(line)) is None:
        return _Place(items=items) if marks else place, False
    # A comment that closes on its own line hides only that line.
    if _COMMENT_CLOSE in line[comment.end():]:
        return _Place(items=items), True
    return _Place(items=items, marker=_COMMENT_CLOSE, end=" " * indent + _COMMENT_CLOSE), True


def unclosed_block_end(markdown: str, *, in_items: bool = True) -> str | None:
    """The line to add below ``markdown`` to close the code fence or HTML comment it leaves open at its end, read line
    by line as ``read_needs_your_word`` reads them. None when no block is open, and when the open one ends with its list
    item anyway. Without ``in_items``, the read knows no list items."""
    place = _Place()
    for line in page_lines(markdown):
        place, _ = _read_line(line, place=place, in_items=in_items)
    return place.end


#: The blank lines a text starts with, each with its line end. The first line that holds text keeps its indent.
_LEADING_BLANK_LINES = re.compile(r"\A(?:[ \t]*(?:\r\n|\r|\n))+")


def _appended_text(*, markdown: str) -> str:
    """``markdown`` as a section of the page holds it: without the blank lines it starts with, and with a code fence or
    an HTML comment it leaves open closed at its end (``unclosed_block_end``). So a fence or a comment that one text cut
    short never takes in the text below it, and the text itself stays as sent."""
    text = _LEADING_BLANK_LINES.sub("", markdown)
    end = unclosed_block_end(text)
    if end is None:
        return text
    return text + ("" if text.endswith(("\n", "\r")) else "\n") + end


def _line_ends_before_an_append(*, head: str) -> str:
    """The line ends that leave one blank line between ``head`` and an appended text: none after a head that ends
    in a blank line, one after a head that ends in a line end, and two after any other head."""
    if not head.endswith(("\r", "\n")):
        return "\n\n"
    before = head[:-2] if head.endswith("\r\n") else head[:-1]
    last_line = before[max(before.rfind("\n"), before.rfind("\r")) + 1:]
    if not _has_text(last_line):
        return ""
    # A line feed after a lone carriage return would join it as a single CRLF.
    return "\r" if head.endswith("\r") else "\n"


def _visible_lines(*, lines: list[str], start: int = 0) -> Iterator[tuple[int, str]]:
    """Yield line indexes and text outside fenced examples and HTML comments."""
    place = _Place()
    for index in range(start, len(lines)):
        place, hidden = _read_line(lines[index], place=place)
        if not hidden:
            yield index, lines[index]


_SETEXT = re.compile(r" {0,3}-+[ \t]*")
_STAGE = re.compile(r" {0,3}###(?:[ \t]|$)")
#: The sections of a findings page, whose headings count also when they are underlined.
_SETEXT_SECTIONS = frozenset({
    "Signed plan", "Change log", "Findings", "Decisions", "Earlier findings", "Earlier description", "Needs your word",
    *FLOW_AGENT_LABELS.values(),
})
_INLINE = MarkdownIt("commonmark").enable("strikethrough")


def _label(text: str) -> str:
    """Match displayed section names even when the writer styled the words in Linear."""
    if any(char in text for char in "*_~[<&\\`"):
        inline, = _INLINE.parseInline(text)
        return "".join(t.content for t in inline.children or () if t.type in ("text", "code_inline"))
    return text


def section_headings(*, lines: list[str], stages: bool = False) -> Iterator[tuple[int, str]]:
    """Yield the final line of a heading, where an insertion will go, and its displayed label."""
    from cowork.factory.library_folder import front_matter_end

    previous = -2
    for index, line in _visible_lines(lines=lines, start=front_matter_end(lines=lines)):
        if _LEVEL_1_OR_2_HEADING.match(line) or stages and _STAGE.match(line):
            # A closing run of hashes separated by whitespace is optional in an ATX heading.
            heading = line.strip()
            without_hashes = heading.rstrip("#")
            if without_hashes.endswith((" ", "\t")):
                heading = without_hashes.rstrip()
            level, *label = heading.split(maxsplit=1)
            yield index, f"{level} {_label(label[0])}" if label else level
            previous = -2
        elif index == previous + 1 and _SETEXT.fullmatch(line) and not lines[previous].startswith(("    ", "\t")):
            label = _label(lines[previous].strip())
            if label in _SETEXT_SECTIONS or label.startswith("Session "):
                yield index, f"## {label}"
            previous = -2
        else:
            previous = index


def sections(*, markdown: str, stages: bool = False) -> Iterator[tuple[str, str]]:
    """Yield the preamble and each section, optionally including level-three stages, with original line endings."""
    # The captured line breaks occupy the odd indexes, so a line starts at twice its index.
    parts = _LINE_BREAK.split(markdown)
    lines = parts[::2]
    heading = ""
    start = 0
    for index, name in section_headings(lines=lines, stages=stages):
        if _SETEXT.fullmatch(lines[index]):
            index -= 1
        yield heading, "".join(parts[start:2 * index])
        start = 2 * index
        heading = name
    yield heading, "".join(parts[start:])


def section_body(text: str) -> str:
    """The contents of a section without its ATX heading or two-line Setext heading."""
    lines = page_lines(text)
    start = 2 if len(lines) > 1 and not lines[0].lstrip().startswith("#") and _SETEXT.fullmatch(lines[1]) else 1
    return _LEADING_BLANK_LINES.sub("", "\n".join(lines[start:])).rstrip()


def read_needs_your_word(markdown: str, *, shared: bool = False) -> list[NeedsYourWordItem]:
    """The section's items in page order, each open or answered.

    A key the page repeats counts once, at its first item.
    """
    pattern = _SHARED_ITEM if shared else _ITEM
    items: list[NeedsYourWordItem] = []
    keys: set[str] = set()
    in_section = False
    seen_section = False
    # The item an answer line below it would close, until the next item or the section's end.
    current: int | None = None
    for index, line in _visible_lines(lines=page_lines(markdown)):
        number = index + 1
        if in_section:
            if _LEVEL_1_OR_2_HEADING.match(line):
                # Only the first section counts, so the read ends here.
                break
            item = pattern.fullmatch(line)
            if item is not None:
                current = None
                key, text = item.group(1), item.group(2).strip(" \t")
                if text and key not in keys:
                    keys.add(key)
                    items.append(NeedsYourWordItem(key=key, line=number, text=text, answered=False))
                    current = len(items) - 1
            elif current is not None and line.startswith(ANSWER_PREFIX):
                answered = items[current]
                items[current] = NeedsYourWordItem(key=answered.key, line=answered.line, text=answered.text, answered=True)
                current = None
        elif not seen_section and line == SECTION_HEADING:
            in_section = seen_section = True
    return items


def question_keys(markdown: str) -> list[tuple[str, str]]:
    """The key and the text of every question in the page's ``## Needs your word`` sections, in page order. One whose
    key an earlier one has, which ``read_needs_your_word`` leaves out, is among them."""
    items = (_SHARED_ITEM.fullmatch(line) for name, text in sections(markdown=markdown) if name == SECTION_HEADING
             for _, line in _visible_lines(lines=page_lines(text)))
    return [(item[1], item[2].strip(" \t")) for item in items if item is not None and item[2].strip(" \t")]


def _holds(text: str, part: str) -> bool:
    """Whether the lines of ``part``, less the blank ones it starts with, stand in ``text`` one after another."""
    block = _LEADING_BLANK_LINES.sub("", part)
    return not block or f"\n{block}\n" in f"\n{text}\n"


def merged_questions(texts: Sequence[str]) -> str:
    """What several ``## Needs your word`` sections hold, as one section's text, with their entries in order. An entry
    an earlier section has stays once. The lines a later copy has under it, such as its answer or a code block, go below
    the earlier copy's as one block, unless one copy's lines hold the other's whole."""
    if len(texts) == 1:
        return texts[0]
    # Each entry's text by its first line.
    entries: dict[str, str] = {}
    for text in texts:
        lines = page_lines(_appended_text(markdown=text).rstrip())
        starts = [index for index, line in _visible_lines(lines=lines) if _LIST_ENTRY.match(line)]
        for start, end in zip([0, *starts], [*starts, len(lines)]):
            entry = "\n".join(lines[start:end]).rstrip()
            first, _, below = entry.partition("\n")
            earlier = entries.get(first.strip())
            if earlier is None or _holds(below, earlier.partition("\n")[2]):
                entries[first.strip()] = entry
            elif not _holds(earlier, below):
                entries[first.strip()] = f"{earlier}\n\n{_LEADING_BLANK_LINES.sub('', below)}"
    return "\n\n".join(entry for entry in entries.values() if entry)


def answer_line(text: str) -> str:
    """The answer as one line under its item. A line break in the answer becomes a space, so no line of the
    answer can open a fence or start an item below it."""
    return f"{ANSWER_PREFIX} {' '.join(text.split())}"


def with_answer(markdown: str, *, item_line: int, text: str) -> str:
    """The page with the answer line inserted right under the item on ``item_line``, ended as the item's line is."""
    parts = _LINE_BREAK.split(markdown)
    lines, breaks = parts[0::2], parts[1::2]
    index = item_line - 1
    breaks.insert(index, breaks[index] if index < len(breaks) else "\n")
    lines.insert(item_line, answer_line(text))
    return "".join(line + brk for line, brk in zip(lines, [*breaks, ""], strict=True))
