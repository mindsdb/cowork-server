"""What agents change in a work item's User story, as text alone: the body of ``## State``, each checkbox under
``## Acceptance criteria``, and the text the coordinator adds: checkboxes at the end of ``## Acceptance criteria``, text
that opens with a State heading at the end of ``## State``, and any other text before ``## State``. The text the user
typed under ``## State`` stays there. A heading of level 1 to 3 starts either section.

Each function takes the page's Markdown and returns it with only that part changed, byte for byte. Who may call, the
page and its versions belong to ``mcp_tools`` and ``library``."""

import re
import unicodedata
from collections.abc import Collection, Iterator, Sequence
from difflib import SequenceMatcher
from typing import NamedTuple

from markdown_it import MarkdownIt
from markdown_it.token import Token
from pydantic import BaseModel, ConfigDict, Field

from cowork.factory.findings_section import (
    _COMMENT_CLOSE, _LEADING_BLANK_LINES, _LINE_BREAK, _label, _line_ends_before_an_append, page_lines,
)
from cowork.factory.library_folder import front_matter_end
from cowork.factory.source_text import strip_hidden_characters
from cowork.factory.tray_message import fence_for, tray_text
from cowork.factory.user_story import StoryUpdate

STATE_HEADING = "## State"
_STATE = "state"
_CRITERIA = "acceptance criteria"

#: A line that opens or closes a collapsible section, as Linear and HTML write it.
_FOLD = re.compile(r" {0,3}(?:>>>|\+\+\+|<details\b)", re.IGNORECASE)
#: The lines without text that a text starts with.
_BLANK_START = re.compile(r"\A\s*\n")
_ANY_HEADING = re.compile(r" {0,3}#{1,6}(?:[ \t]|$)")
_LIST_ITEM = re.compile(r"[ \t]*(?:[-*+]|\d{1,9}[.)])(?:[ \t]|$)")
_CHECKBOX = re.compile(r"[ \t]*(?:[-*+]|\d{1,9}[.)])[ \t]+\[([ xX])\](?:[ \t]+(.*))?")

#: What an agent may write otherwise than the page does when it names a criterion (``_loose``): the bullet and the
#: checkbox it copies, the shape of its quotes and dashes, and the marks around a word.
_COPIED_CHECKBOX = re.compile(r"(?:(?:[-*+]|\d{1,9}[.)])\s+)?(\[[ xX]\](?:\s+|$))?")
_STRAIGHT = str.maketrans(dict.fromkeys("‘’‚‛′", "'") | dict.fromkeys("“”„‟″", '"') | dict.fromkeys("‐‑‒–—―−", "-"))
_STYLE_MARKS = re.compile(r"[*_~`]")
_DASHES = re.compile(r"-+")
#: Three dots or more, or an ellipsis, at the end of a criterion that an agent cut short.
_CUT_SHORT = re.compile(r"\s*(?:\.{3,}|…)+$")

#: An HTML block that runs past blank lines, by how it starts, with the text that ends it.
_HTML_ENDS = ((re.compile(r"<(pre|script|style|textarea)\b", re.IGNORECASE), r"</\1>"), (re.compile(r"<!--"), _COMMENT_CLOSE),
              (re.compile(r"<\?"), "?>"), (re.compile(r"<!\[CDATA\["), "]]>"), (re.compile(r"<!"), ">"))
_LISTS = ("bullet_list_open", "ordered_list_open")
#: The blocks that a line of text belongs to as a whole, each by its token's type and level.
_WHOLE_BLOCKS = {("fence", 0), ("code_block", 0), ("html_block", 0), ("blockquote_open", 0), ("list_item_open", 1)}

#: Reads the page's blocks alone, so each heading's words stay as written.
_BLOCKS = MarkdownIt("commonmark").disable("inline")

#: How many criteria a refusal lists, and how much of each. The start of a long one still names its checkbox.
_CHOICES_MAX = 40
_CHOICE_MAX_CHARS = 200


class AcceptanceCheck(BaseModel):
    """Whether one acceptance criterion is met."""

    model_config = ConfigDict(extra="forbid", strict=True)

    criterion: str = Field(min_length=1, description=(
        "The criterion's text as the User story has it, or its start, with no full stop at its end, when no other"
        " criterion starts that way. Cowork drops a bullet or a checkbox you copy with it."
    ))
    met: bool = Field(description="true ticks the criterion's checkbox, and false clears it.")


class StoryUpdateRefused(ValueError):
    """An update that changes nothing: ``str()`` is its code, and ``hint`` says what the agent does instead.
    ``quotes_page`` says that ``hint`` repeats text of the page."""

    def __init__(self, code: str, *, hint: str, quotes_page: bool = False) -> None:
        super().__init__(code)
        self.hint = hint
        self.quotes_page = quotes_page

    def agent_text(self) -> str:
        return f"{self}: {self.hint}"


class _Heading(NamedTuple):
    line: int
    #: The line after the heading, and after its underline when it has one.
    after: int
    level: int
    #: Its words as the page shows them, in lower case and without the colon some writers end a heading with.
    label: str


class _Criterion(NamedTuple):
    line: int
    #: Where the character between the checkbox's brackets stands on its line.
    column: int
    text: str


def _page_blocks(lines: list[str]) -> list[Token]:
    """The blocks of a page as Markdown reads them. Blank lines stand in for its front matter, so each block keeps its
    lines."""
    start = front_matter_end(lines=lines)
    return _BLOCKS.parse("\n".join([""] * start + lines[start:]))


def _heading_label(inline: Token) -> str:
    # An agent reads the page without its hidden characters, so they part no heading from another.
    return " ".join(_label(tray_text(text=inline.content)).split()).casefold().removesuffix(":").rstrip()


def _headings(*, tokens: list[Token], nested: bool = False) -> Iterator[_Heading]:
    """Each level 1 to 3 heading, marked with ``#`` or with an underline. One inside a list or a quote starts no
    section, so only ``nested`` includes it."""
    for token, inline in zip(tokens, tokens[1:]):
        if token.type == "heading_open" and token.tag in ("h1", "h2", "h3") and (nested or token.level == 0):
            assert token.map is not None
            yield _Heading(line=token.map[0], after=token.map[1], level=int(token.tag[1]), label=_heading_label(inline))


def _after_own_heading(tokens: list[Token], *, label: str) -> int | None:
    """The line below the heading that a text opens with, when that one reads ``label`` at any level, or None."""
    if not tokens or tokens[0].type != "heading_open" or _heading_label(tokens[1]) != label:
        return None
    assert tokens[0].map is not None
    return tokens[0].map[1]


def _without_heading(text: str, *, label: str) -> str:
    """``text`` without its first line when that is a heading of any level that reads ``label``, and without the blank
    lines around the rest."""
    after = _after_own_heading(_BLOCKS.parse(text), label=label)
    rest = text if after is None else "".join(_LINE_BREAK.split(text)[2 * after:])
    return _LEADING_BLANK_LINES.sub("", rest).rstrip()


def _is_comment(token: Token) -> bool:
    return token.type == "html_block" and token.content.lstrip().startswith("<!--")


def _shown_lines(*, lines: list[str], tokens: list[Token], start: int = 0) -> Iterator[tuple[int, str]]:
    """Each line from ``start`` on, with its index, outside the code fences and the comments."""
    hidden: set[int] = set()
    for token in tokens:
        if token.type == "fence" or _is_comment(token):
            assert token.map is not None
            hidden.update(range(*token.map))
    for index in range(start, len(lines)):
        if index not in hidden:
            yield index, lines[index]


def _named_headings(*, tokens: list[Token], label: str) -> list[_Heading]:
    """Each heading that reads ``label``, a level 2 one first, since the plan writes its sections at that level."""
    return sorted((heading for heading in _headings(tokens=tokens) if heading.label == label),
                  key=lambda heading: heading.level != 2)


def _state_headings(tokens: list[Token]) -> list[_Heading]:
    """Each heading that can start a State section, a level 2 one first. A level 3 one below a level 2 heading can't: it
    is a part of that heading's section, such as a design's."""
    parts = next((heading.line for heading in _headings(tokens=tokens) if heading.level == 2), None)
    return [heading for heading in _named_headings(tokens=tokens, label=_STATE)
            if heading.level < 3 or parts is None or heading.line < parts]


def _state_heading(tokens: list[Token]) -> _Heading | None:
    """The heading of the page's State section, or None when it has none."""
    return next(iter(_state_headings(tokens)), None)


def _end(
    *, lines: list[str], tokens: list[Token], start: int, level: int, at_fold: bool = False,
) -> int:
    """The line that the text from ``start`` on ends before: the next heading of ``level`` or a higher one, with
    ``at_fold`` also the next fold, or the page's end."""
    end = next((heading.line for heading in _headings(tokens=tokens) if heading.line >= start and heading.level <= level),
               len(lines))
    if at_fold:
        end = next((index for index, line in _shown_lines(lines=lines, tokens=tokens, start=start)
                    if index < end and _FOLD.match(line)), end)
    return end


def _ends_state(heading: _Heading) -> int:
    """The smallest heading that ends the State section of ``heading``: one of its own level, or a level 2 one, so the
    page's other sections stay out of a State section with a level 1 heading."""
    return max(heading.level, 2)


def _newline(markdown: str) -> str:
    return "\r\n" if "\r\n" in markdown else "\n"


def _hides_what_follows() -> StoryUpdateRefused:
    return StoryUpdateRefused("invalid_argument", hint=(
        "A code block or an HTML block is left open and would hide what follows it on the page, so close it or put the"
        " text in the Findings."
    ))


def _open_block(text: str) -> Token | None:
    """The block that would take in a heading below ``text``, or None when the heading would show: a code fence, an
    HTML block, or a list nested deeper than the parser reads. A block inside a list item or a quote ends with it, so
    it is never one."""
    lines = [*page_lines(text), "", "# Below"]
    last = [token for token in _BLOCKS.parse("\n".join(lines)) if token.level == 0 and token.map is not None][-1]
    return None if last.type == "heading_open" else last


def _with_blocks_closed(text: str, *, newline: str = "\n", every: bool = False) -> str:
    """``text`` with the code fence or the comment it leaves open closed by a line of its own: the fence's marker or
    ``-->``. Text that leaves any other block open, such as ``<pre>``, is refused. With ``every``, each HTML block is
    closed, and nothing is refused."""
    block = _open_block(text)
    if block is None:
        return text
    if block.type == "fence":
        end = block.markup
    elif block.type == "html_block" and (every or _is_comment(block)):
        end = next(opened.expand(end) for opens, end in _HTML_ENDS if (opened := opens.match(block.content.lstrip())))
    elif every:
        return text
    else:
        raise _hides_what_follows()
    return text + ("" if text.endswith(("\n", "\r")) else newline) + end


def _require_sections_kept(*, lines: list[str], changed: str, start: int, end: int) -> None:
    """Refuse ``changed``, a page of ``lines`` with other text in place of those from ``start`` up to ``end``, unless
    each heading outside them reads as it does with no text there. The text around them is the page's own, so each
    heading then has the same text under it too."""
    after = page_lines(changed)
    moved = len(after) - len(lines)
    around = _headings(tokens=_page_blocks([*lines[:start], *[""] * (end - start), *lines[end:]]))
    kept = {heading if heading.line < start else heading._replace(line=heading.line + moved, after=heading.after + moved)
            for heading in around}
    found = {heading for heading in _headings(tokens=_page_blocks(after)) if not start <= heading.line < end + moved}
    if kept != found:
        raise StoryUpdateRefused("invalid_argument", hint=(
            f'The text would change the heading "{_plain(after[min(kept ^ found).line])}", which stands outside it on'
            " the page. Start and end the text with a line of plain text, or put it in the Findings."
        ), quotes_page=True)


def _state_text(*, state: str, level: int = 2) -> str:
    """``state`` as the section holds it: no State heading of its own, no hidden characters, no blank lines around it,
    and a code fence or a comment it leaves open closed (``_with_blocks_closed``). A heading of ``level`` or a higher
    one, or a fold, would end the section, so it is refused. So is an Acceptance criteria heading of any level, since the
    checkboxes below it would read as criteria beside the page's own."""
    text = _with_blocks_closed(_BLANK_START.sub("", _without_heading(strip_hidden_characters(text=state), label=_STATE)))
    if not text:
        raise StoryUpdateRefused("invalid_argument", hint=(
            "State holds no text. Leave it out to keep the section as it is."
        ))
    lines = text.split("\n")
    tokens = _BLOCKS.parse(text)
    if any(token.type == "heading_open" and _heading_label(inline) == _CRITERIA for token, inline in zip(tokens, tokens[1:])):
        raise StoryUpdateRefused("invalid_argument", hint=(
            "State holds an Acceptance criteria heading. The criteria have a section of their own, and the checks of"
            " user_story_update tick and clear them, so leave them out of State."
        ))
    heading = next((heading for heading in _headings(tokens=tokens, nested=True) if heading.level <= level), None)
    if heading is not None and heading.after - heading.line > 1:
        raise StoryUpdateRefused("invalid_argument", hint=(
            f'State holds a line of text right above "{lines[heading.after - 1].strip()}", which Markdown reads as a'
            f" level {heading.level} heading. Leave a blank line between them."
        ))
    if heading is not None:
        raise StoryUpdateRefused("invalid_argument", hint=(
            f"State holds a level 1 {'or' if level == 2 else 'to'} {level} heading. Send the section's text without one."
        ))
    if any(_FOLD.match(line) for _, line in _shown_lines(lines=lines, tokens=tokens)):
        raise StoryUpdateRefused("invalid_argument", hint=(
            "State holds a collapsible section. Send short text, and put the details in your section of the Findings."
        ))
    return text


def _state_section(*, lines: list[str], tokens: list[Token]) -> tuple[_Heading, int] | None:
    """The page's State heading and the line its section ends before, or None when the page has none. A code block or
    an HTML block that the section leaves open reaches past the sections below it, so inside one the section ends at the
    first line that would read as a heading or a fold with no block open."""
    heading = _state_heading(tokens)
    if heading is None:
        return None
    end = _end(lines=lines, tokens=tokens, start=heading.after, level=_ends_state(heading), at_fold=True)
    block = _open_block("\n".join(lines[heading.after:end]))
    if block is not None:
        assert block.map is not None
        inside = heading.after + block.map[0] + 1
        below = lines[inside:end]
        end = inside + _end(lines=below, tokens=_BLOCKS.parse("\n".join(below)), start=0, level=3, at_fold=True)
    return heading, end


def _text_rows(*, lines: list[str], start: int, end: int) -> list[int]:
    """The index of each line from ``start`` up to ``end`` that holds text."""
    return [index for index in range(start, end) if lines[index].strip()]


def state_lines(markdown: str) -> list[str]:
    """The lines of the page's State section, from its first line of text to its last. None when it holds no text."""
    lines = page_lines(markdown)
    found = _state_section(lines=lines, tokens=_page_blocks(lines))
    rows = _text_rows(lines=lines, start=found[0].after, end=found[1]) if found is not None else []
    return lines[rows[0]:rows[-1] + 1] if rows else []


def _word_lines(texts: Sequence[str]) -> list[int]:
    """The index of each of ``texts`` that holds a letter or a digit, and not marks alone."""
    return [at for at, text in enumerate(texts) if any(map(str.isalnum, text))]


def _agents_rows(*, lines: list[str], rows: Sequence[int], agent: Sequence[str]) -> set[int]:
    """Those of ``rows`` that hold the lines an agent wrote, ``agent``, in the order it wrote them. The lines of words
    are matched first. Marks alone, such as a code fence or a table's line of dashes, are the agent's only beside a line
    of its words, or when they are all it wrote."""
    wrote = [line.strip() for line in agent if line.strip()]
    texts = [lines[row].strip() for row in rows]
    words, shown = _word_lines(wrote), _word_lines(texts)
    if not words:
        start = next((at for at in range(len(texts)) if texts[at:at + len(wrote)] == wrote), None)
        return set() if start is None else set(rows[start:start + len(wrote)])
    blocks = SequenceMatcher(
        None, [wrote[at] for at in words], [texts[at] for at in shown], autojunk=False,
    ).get_matching_blocks()
    same = {words[ours + step]: shown[theirs + step] for ours, theirs, size in blocks for step in range(size)}
    for step in (1, -1):
        for ours, theirs in list(same.items()):
            while (0 <= (ours := ours + step) < len(wrote) and 0 <= (theirs := theirs + step) < len(texts)
                   and wrote[ours] == texts[theirs] and ours not in same and theirs not in shown):
                same[ours] = theirs
    return {rows[at] for at in same.values()}


def _parts(*, tokens: list[Token], start: int, end: int) -> Iterator[slice]:
    """The lines from ``start`` up to ``end`` in the parts that stay whole: each code block, HTML block, list item and
    quote, and else each line."""
    ends = {token.map[0]: token.map[1] for token in tokens
            if token.map is not None and (token.type, token.level) in _WHOLE_BLOCKS}
    while start < end:
        after = min(max(ends.get(start, 0), start + 1), end)
        yield slice(start, after)
        start = after


def _at_the_margin(block: list[str]) -> list[str]:
    """``block`` without the up to three spaces before its first line, which Markdown ignores and which would put it
    inside a list item above it."""
    indent = len(block[0]) - len(block[0].lstrip(" "))
    return block if indent > 3 else [re.sub(rf"^ {{0,{indent}}}", "", line) for line in block]


def _fenced(block: list[str]) -> list[str]:
    """``block``, or the fenced form of an indented code block, which a list above it would take in."""
    first = next(iter(_BLOCKS.parse("\n".join(block))), None)
    if first is None or first.type != "code_block":
        return block
    fence = fence_for(passage=first.content)
    return [fence, *first.content.removesuffix("\n").split("\n"), fence]


def _users_text(*, lines: list[str], tokens: list[Token], start: int, end: int, agents: Collection[int]) -> str | None:
    """The text from ``start`` up to ``end`` without the lines at ``agents``, or None when they are all it holds. A
    line in a code block, an HTML block, a list item or a quote brings that whole block. Lines that stood together stay
    so, and one blank line stands where an agent's went."""
    kept: list[str] = []
    last: int | None = None
    for part in _parts(tokens=tokens, start=start, end=end):
        rows = _text_rows(lines=lines, start=part.start, end=part.stop)
        if not rows:
            continue
        if all(row in agents for row in rows):
            last = None
            continue
        block = lines[part.start:rows[-1] + 1]
        if last is not None:
            kept += lines[last:part.start]
        else:
            kept += [""] if kept else []
            block = _fenced(block)
        kept += _at_the_margin(block)
        last = rows[-1] + 1
    return _with_blocks_closed("\n".join(kept), every=True) if kept else None


def _with_state(*, markdown: str, state: str | None, agent: Sequence[str]) -> StoryUpdate:
    newline = _newline(markdown)
    parts = _LINE_BREAK.split(markdown)
    lines = parts[::2]
    tokens = _page_blocks(lines)
    found = _state_section(lines=lines, tokens=tokens)
    if found is None:
        if state is None:
            return StoryUpdate(markdown)
        text = _state_text(state=state)
        start = 2 * front_matter_end(lines=lines)
        shown = _with_blocks_closed("".join(parts[start:]), newline=newline, every=True)
        if _open_block(shown) is not None:
            raise _hides_what_follows()
        body = "".join(parts[:start]) + shown
        gap = _line_ends_before_an_append(head=body).replace("\n", newline) if body else ""
        return StoryUpdate(f"{body}{gap}{STATE_HEADING}{newline * 2}{text.replace('\n', newline)}{newline}",
                           agent_state_lines=len(text.split("\n")))
    heading, end = found
    rows = _text_rows(lines=lines, start=heading.after, end=end)
    agents = _agents_rows(lines=lines, rows=rows, agent=agent)
    kept = _users_text(lines=lines, tokens=tokens, start=heading.after, end=end, agents=agents)
    if state is None:
        return StoryUpdate(markdown, kept_user_text=kept)
    text = _state_text(state=state, level=_ends_state(heading))
    wrote = text.split("\n")
    # The captured line breaks occupy the odd indexes, so a line starts at twice its index.
    before, after = "".join(parts[:2 * heading.after]), "".join(parts[2 * end:])
    held = [line.rstrip() for line in lines[rows[0]:end]] if rows else []
    same = [line.rstrip() for line in wrote]
    if held[:len(same)] == same == [line.rstrip() for line in agent] and not any(held[len(same):len(same) + 1]):
        # The page holds the text already, with the user's below it.
        return StoryUpdate(markdown, agent_state_lines=len(wrote), kept_user_text=kept)
    if rows:
        above, below = "".join(parts[2 * heading.after:2 * rows[0]]), "".join(parts[2 * rows[-1] + 1:2 * end])
    else:
        above = newline if before.endswith(("\r", "\n")) else newline * 2
        below = "" if after else newline
    if after and len(_LINE_BREAK.findall(below)) < 2:
        below = newline * 2
    whole = f"{text}\n\n{kept}" if kept else text
    updated = before + above + whole.replace("\n", newline) + below + after
    _require_sections_kept(lines=lines, changed=updated, start=heading.after, end=end)
    # With the user's open code block closed, a State heading typed in it is the page's own, with their text below it.
    counted = len(wrote) if state_lines(updated)[:len(wrote)] == wrote else None
    return StoryUpdate(updated, agent_state_lines=counted, kept_user_text=kept)


def _plain(text: str) -> str:
    """``text`` as ``work_item_get`` hands it to an agent, on one line with each run of whitespace as one space. An
    accent has its one composed form (NFC), so text that reads the same compares equal."""
    return " ".join(unicodedata.normalize("NFC", tray_text(text=text)).split())


def _criteria(*, lines: list[str]) -> list[_Criterion]:
    """Each checkbox of every ``## Acceptance criteria`` section, with its text over all its lines."""
    tokens = _page_blocks(lines)
    inside: set[int] = set()
    for heading in _named_headings(tokens=tokens, label=_CRITERIA):
        inside.update(range(heading.after, _end(lines=lines, tokens=tokens, start=heading.after, level=heading.level)))
    criteria: list[_Criterion] = []
    previous = -2
    open_item = False
    for index, line in _shown_lines(lines=lines, tokens=tokens):
        if index not in inside:
            continue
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


def _cut(text: str) -> str:
    """``text`` as a refusal lists it, with dots where it is cut, so that an agent can send it back as a beginning."""
    return text if len(text) <= _CHOICE_MAX_CHARS else f"{text[:_CHOICE_MAX_CHARS]}..."


def _listed(criteria: Sequence[_Criterion]) -> str:
    shown = "; ".join(f'"{_cut(criterion.text)}"' for criterion in criteria[:_CHOICES_MAX])
    more = len(criteria) - _CHOICES_MAX
    return f"{shown}; and {more} more" if more > 0 else shown


def _loose(text: str) -> str:
    """``text`` without the differences that make it no other criterion: a copied bullet and checkbox, the shape of its
    quotes and dashes, emphasis and code marks, letter case and a full stop at its end."""
    text = _STYLE_MARKS.sub("", _COPIED_CHECKBOX.sub("", text, count=1).translate(_STRAIGHT))
    return " ".join(_DASHES.sub("-", text).split()).casefold().removesuffix(".").rstrip()


def _matching(*, criteria: Sequence[_Criterion], text: str) -> list[_Criterion]:
    """The criteria ``text`` may name: by its whole text, or by a beginning no other criterion has, as the page writes
    them, and else the same way without the differences ``_loose`` drops. There, text that ends in dots is a beginning.
    Any other text that ends in a full stop or starts with a copied checkbox is a whole text, so a criterion that the
    user made longer since is no match."""
    same = [criterion for criterion in criteria if criterion.text == text]
    start = _CUT_SHORT.sub("", text)
    loose = _loose(start)
    if same or not loose:
        return same
    copied = _COPIED_CHECKBOX.match(text)
    whole = start == text and bool(copied and copied[1] or _STYLE_MARKS.sub("", text).endswith("."))
    begins = [criterion for criterion in criteria if criterion.text.startswith(text)]
    if len(begins) == 1 and not whole:
        return begins
    if start == text:
        same = [criterion for criterion in criteria if _loose(criterion.text) == loose]
        if same or whole:
            return same
    return [criterion for criterion in criteria if _loose(criterion.text).startswith(loose)]


def _named(*, criteria: Sequence[_Criterion], check: AcceptanceCheck) -> _Criterion:
    """The one criterion ``check`` names (``_matching``)."""
    text = _plain(check.criterion)
    matches = _matching(criteria=criteria, text=text)
    if not matches:
        raise StoryUpdateRefused("criterion_not_found", hint=(
            f'No acceptance checkbox reads "{text[:_CHOICE_MAX_CHARS]}". The User story has: {_listed(criteria)}.'
            " Nothing changed."
        ), quotes_page=True)
    if len(matches) > 1:
        raise StoryUpdateRefused("criterion_ambiguous", hint=(
            f'{len(matches)} acceptance checkboxes match "{text[:_CHOICE_MAX_CHARS]}": {_listed(matches)}. Send more of'
            " the text. When two read the same, leave them out and tell the user. Nothing changed."
        ), quotes_page=True)
    return matches[0]


def _with_checks(*, markdown: str, checks: Sequence[AcceptanceCheck]) -> tuple[str, tuple[str, ...]]:
    """``markdown`` with each of ``checks`` set, and the whole text of each criterion it ticks by a beginning alone,
    since the user may have made that criterion longer after the agent read it."""
    parts = _LINE_BREAK.split(markdown)
    lines = parts[::2]
    criteria = _criteria(lines=lines)
    if not criteria:
        raise StoryUpdateRefused("no_acceptance_checkboxes", hint=(
            "The User story has no checkbox under Acceptance criteria. Send state alone, and record what you checked in"
            " your section of the Findings. Nothing changed."
        ))
    met: dict[_Criterion, bool] = {}
    in_full: dict[str, None] = {}
    for check in checks:
        criterion = _named(criteria=criteria, check=check)
        if met.setdefault(criterion, check.met) != check.met:
            raise StoryUpdateRefused("invalid_argument", hint=(
                f'Two checks disagree on "{criterion.text[:_CHOICE_MAX_CHARS]}". Send it once. Nothing changed.'
            ), quotes_page=True)
        if check.met and _loose(_plain(check.criterion)) != _loose(criterion.text):
            in_full[criterion.text] = None
    for criterion, is_met in met.items():
        line = lines[criterion.line]
        if (line[criterion.column] != " ") != is_met:
            parts[2 * criterion.line] = line[:criterion.column] + ("x" if is_met else " ") + line[criterion.column + 1:]
    return "".join(parts), tuple(in_full)


def with_update(
    *, markdown: str, state: str | None, checks: Sequence[AcceptanceCheck], agent: Sequence[str],
) -> StoryUpdate:
    """``markdown`` with each of ``checks`` set and ``state`` in place of the text that agents wrote under ``## State``,
    or ``StoryUpdateRefused`` with nothing changed. A page with no State section gets one at its end.

    ``agent`` holds the lines of the agent's own text in the version that has it (``agent_state_version``). Those that
    still stand in the section, in that order, go, and every other line there is the user's. It stays one blank line
    below ``state``, also when ``state`` holds the same line."""
    in_full: tuple[str, ...] = ()
    if checks:
        try:
            markdown, in_full = _with_checks(markdown=markdown, checks=checks)
        except StoryUpdateRefused as refused:
            if state is None:
                raise
            raise StoryUpdateRefused(
                str(refused), hint=f"{refused.hint} State wasn't saved either.", quotes_page=refused.quotes_page,
            ) from None
    return _with_state(markdown=markdown, state=state, agent=agent)._replace(ticked_in_full=in_full)


def _checkbox_items(text: str) -> list[str] | None:
    """The lines of ``text`` without an Acceptance criteria heading of its own, when checkbox items are all it holds,
    or None."""
    text = _without_heading(text, label=_CRITERIA)
    lines = page_lines(text)
    blocks = [token for token in _BLOCKS.parse(text) if token.map is not None]
    items = [lines[token.map[0]] for token in blocks if (token.type, token.level) == ("list_item_open", 1)]
    if not items or not all(_CHECKBOX.fullmatch(item) for item in items):
        return None
    return _at_the_margin(lines) if all(token.type in _LISTS for token in blocks if token.level == 0) else None


def _end_of_text(*, lines: list[str], start: int, end: int) -> int:
    """The line below the last line of text from ``start`` up to ``end``, or ``start`` when none holds text."""
    rows = _text_rows(lines=lines, start=start, end=end)
    return rows[-1] + 1 if rows else start


def _with_lines_at(
    *, markdown: str, at: int, added: Sequence[str], goes_on: bool = False, changes: tuple[int, int] | None = None,
) -> str:
    """``markdown`` with the lines ``added`` above its line ``at``, one blank line from the text around them. With
    ``goes_on``, they go on with the list or the block right above them. ``changes`` names the lines of the section
    they belong to, when closing a block that it leaves open may change how its own lines read."""
    newline = _newline(markdown)
    parts = _LINE_BREAK.split(markdown)
    lines = parts[::2]
    before, after = "".join(parts[:2 * at]), "".join(parts[2 * at:])
    gap = _line_ends_before_an_append(head=before)
    if goes_on:
        gap = "" if before.endswith(("\r", "\n")) else "\n"
    below = newline * 2 if after and lines[at].strip() else newline
    changed = before + gap.replace("\n", newline) + newline.join(added) + below + after
    start, end = changes or (at, at)
    _require_sections_kept(lines=lines, changed=changed, start=start, end=end)
    return changed


def _with_criteria(*, markdown: str, items: list[str]) -> str | None:
    """``markdown`` with ``items`` at the end of ``## Acceptance criteria``, in the list that ends the section or in one
    of their own, or None when the page has no such section."""
    lines = page_lines(markdown)
    tokens = _page_blocks(lines)
    heading = next(iter(_named_headings(tokens=tokens, label=_CRITERIA)), None)
    if heading is None:
        return None
    end = _end_of_text(lines=lines, start=heading.after, end=_end(
        lines=lines, tokens=tokens, start=heading.after, level=heading.level, at_fold=True))
    in_list = any(token.type in _LISTS and token.level == 0 and heading.after <= token.map[0] < end <= token.map[1]
                  for token in tokens if token.map is not None)
    return _with_lines_at(markdown=markdown, at=end, added=items, goes_on=in_list)


def _with_state_text(*, markdown: str, text: str) -> str:
    """``markdown`` with ``text`` at the end of its State section, as the user's text there (``_users_text``), or in a
    State section at the page's end when it has none. ``text`` holds what an agent's State may (``_state_text``). A code
    block or an HTML block that the section leaves open is closed above it."""
    lines = page_lines(markdown)
    found = _state_section(lines=lines, tokens=_page_blocks(lines))
    if found is None:
        return _with_state(markdown=markdown, state=text, agent=()).markdown
    heading, end = found
    added = _state_text(state=text, level=_ends_state(heading))
    rows = added.split("\n")
    # The form that each update keeps, so a list that ends the agent's text above takes none of it in.
    kept = _users_text(lines=rows, tokens=_BLOCKS.parse(added), start=0, end=len(rows), agents=())
    assert kept is not None
    at = _end_of_text(lines=lines, start=heading.after, end=end)
    held = "\n".join(lines[heading.after:at])
    closing = _with_blocks_closed(held, every=True)[len(held):].lstrip("\n")
    return _with_lines_at(markdown=markdown, at=at, added=[*([closing, ""] if closing else []), *kept.split("\n")],
                          goes_on=bool(closing), changes=(heading.after, end))


def _state_among_other_text(why: str) -> StoryUpdateRefused:
    return StoryUpdateRefused("invalid_argument", hint=(
        f"{why} Send the text for State in a call of its own that starts with the State heading, and the rest in"
        " another call."
    ))


def with_added_text(*, markdown: str, text: str) -> str:
    """``markdown`` with ``text`` added before ``## State``, or at its end when it has no such section, one blank line
    from the text around it. Two texts go elsewhere:

    - Checkbox items alone go at the end of ``## Acceptance criteria``, when the page has that section
      (``_with_criteria``).
    - Text that opens with a State heading goes at the end of ``## State`` without that heading, or in a State section
      at the page's end when it has none (``_with_state_text``), so the page keeps one State section.

    ``text`` goes in without the blank lines it starts with, and with its open code fence or comment closed
    (``_with_blocks_closed``). ``StoryUpdateRefused`` when it would change a section of the page, when it holds State
    and another section, and when it would give the page a second State section."""
    items = _checkbox_items(text)
    if items is not None and (added := _with_criteria(markdown=markdown, items=items)) is not None:
        return added
    tokens = _BLOCKS.parse(text)
    below = _after_own_heading(tokens, label=_STATE)
    if below is not None:
        if any(heading.level <= 2 and heading.line >= below for heading in _headings(tokens=tokens)):
            raise _state_among_other_text("The text starts with a State heading and then holds another section.")
        return _with_state_text(markdown=markdown, text=text)
    added = _with_blocks_closed(_LEADING_BLANK_LINES.sub("", text))
    parts = _LINE_BREAK.split(markdown)
    lines = parts[::2]
    state = _state_heading(_page_blocks(lines))
    brought = len(_state_headings(tokens))
    if state is not None and brought:
        raise _state_among_other_text(
            "The text holds a State heading below its first line, and the User story has a State section.")
    if brought > 1:
        raise _state_among_other_text("The text holds more than one State heading.")
    end = len(lines) if state is None else state.line
    before, after = "".join(parts[:2 * end]), "".join(parts[2 * end:])
    if before:
        added = before + _line_ends_before_an_append(head=before) + added
    if after:
        added += _line_ends_before_an_append(head=added) + after
    # Text added below a line end starts on the page's last line, which is empty.
    start = end - 1 if state is None and not lines[-1] else end
    _require_sections_kept(lines=lines, changed=added, start=start, end=end)
    if state is not None and _state_heading(_page_blocks(page_lines(added))) is None:
        # A level 3 State below a new level 1 or 2 heading reads as a part of that section.
        raise StoryUpdateRefused("invalid_argument", hint=(
            "The page's State section would become a part of the text's own section. Send the text without a level 1 or"
            " 2 heading."
        ))
    return added
