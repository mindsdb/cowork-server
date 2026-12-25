"""The bare Linear ticket ids in a Start box's text, such as ``ENG-1234``.

An id's shape alone can't tell a ticket from a word such as UTF-8, so the reader needs the project's team key and, for
an id with another key, Linear's word on whether that key names a team (``cowork.factory.source_titles``). This module
only reads text and calls nothing.
"""

import re
from collections.abc import Iterator

from pydantic import BaseModel, ConfigDict

from cowork.factory.connector_reads import linear_issue_team

#: The most ids of each group, the project's own team and other keys, that one text names.
TICKET_IDS_MAX = 3

#: An http or https address as the Start box's text holds one. ``start_box._draft`` reads the source links with it.
WEB_ADDRESS = re.compile(r"""(?<![\w/:])https?://[^\s<>"']+""", re.IGNORECASE)
_LIBRARY_ADDRESS = re.compile(r"library:\S+")
#: A code block's first line, also as a list item. A backtick later on the line makes it an inline code span.
_FENCE_OPENS = re.compile(r" {0,3}(?:(?:[-*+]|[0-9]{1,9}[.)])\s+)?(`{3,}(?!.*`)|~{3,})")
# Matched against a stripped line: a pattern with `\s*` on both sides backtracks on a long run of spaces.
_FENCE_CLOSES = re.compile(r"`{3,}|~{3,}")
_CODE_SPAN = re.compile(r"`[^`\n]*`")
#: A Markdown link or image with its label. It starts at no escaped bracket and never backs up inside the label, so a
#: line full of brackets stays linear.
_MARKDOWN_LINK = re.compile(r"(?<!\\)!?\[(?:\\.|[^\[\]\\\n]){0,1024}+\]\([^()\n]{0,2048}\)")
_ID = r"[A-Za-z][A-Za-z0-9]{0,9}-[1-9][0-9]{0,8}"
#: An id that no path, address, branch, file name, version or longer word holds. ASCII only, so an id beside Chinese
#: text counts.
_WRITTEN_ID = re.compile(rf"(?<![A-Za-z0-9_/\\@=.#%+~-])({_ID})(?![A-Za-z0-9_/\\@=]|[-.+][A-Za-z0-9])")
#: A line that holds one id and nothing but a list mark, emphasis, brackets or closing punctuation around it.
_ID_LINE = re.compile(rf"\s*(?:(?:[-*+]|[0-9]{{1,3}}[.)]|#{{1,6}}|>)\s+)?[*_(]{{0,4}}({_ID})[*_).,;:!?]{{0,5}}\s*")


class TicketIds(BaseModel):
    """The ids one text holds, each in upper case, once, in text order."""

    model_config = ConfigDict(frozen=True)

    #: The project's team's ids that link when Linear has them.
    own: tuple[str, ...] = ()
    #: Ids with another key, each alone on its line.
    others_alone: tuple[str, ...] = ()
    #: Ids with another key inside a sentence, where most are words such as UTF-8.
    others_in_sentences: tuple[str, ...] = ()
    #: Whether one id is the whole text, so it can only be meant as a ticket.
    is_whole_text: bool = False

    @property
    def holds_ids(self) -> bool:
        return bool(self.own or self.others_alone or self.others_in_sentences)


def _readable_lines(text: str) -> Iterator[str]:
    """The text's lines outside fenced code, without code spans, Markdown links and addresses."""
    fence: str | None = None
    for line in text.splitlines():
        if fence is not None:
            if (mark := _FENCE_CLOSES.fullmatch(line.strip())) is not None and mark[0].startswith(fence):
                fence = None
            continue
        if (mark := _FENCE_OPENS.match(line)) is not None:
            fence = mark[1]
            continue
        # The mark that takes a removed part's place keeps the words around it apart, and a line that held a link
        # beside an id from reading as that id alone.
        for pattern in (_CODE_SPAN, _MARKDOWN_LINK, WEB_ADDRESS, _LIBRARY_ADDRESS):
            line = pattern.sub(" \N{BULLET} ", line)
        yield line


def may_hold_ids(text: str) -> bool:
    """Whether ``text`` holds an id's shape anywhere, in any case. The caller asks before it knows the team."""
    return re.search(_ID, text) is not None


def ticket_ids(*, text: str, team: str | None, linked: list[str]) -> TicketIds:
    """The bare ids in ``text`` that the Start box acts on. ``team`` is the project's Linear team key, and ``linked``
    holds the ticket references the text's pasted links already name, which no bare id repeats.

    An id of the project's team counts when it stands alone on its line, in any case. Inside a sentence it counts in
    upper case, when it is the only ticket of that team the text's sentences name, so a pasted log links nothing. Beside
    ids alone on their lines, it counts only above them, as in "Fix ENG-1234." over a list of related tickets, and it
    comes first, so the work item takes its title."""
    alone: dict[str, None] = {}
    in_sentences: dict[str, None] = {}
    first_seen: dict[str, None] = {}
    for line in _readable_lines(text):
        if (only := _ID_LINE.fullmatch(line)) is not None:
            ref = only[1].upper() if team_of(only[1].upper()) == team else only[1]
            alone.setdefault(ref)
            first_seen.setdefault(ref)
            continue
        for match in _WRITTEN_ID.finditer(line):
            in_sentences.setdefault(match[1])
            first_seen.setdefault(match[1])
    written = list(first_seen)
    named = {ref.upper() for ref in linked}
    own_alone = [ref for ref in alone if team is not None and team_of(ref) == team and ref not in named]
    own_in_sentences = [
        ref for ref in in_sentences
        if team is not None and team_of(ref) == team and ref not in named and ref not in alone
    ]
    links_the_team = any(team_of(ref) == team for ref in named)
    own = own_alone
    if len(own_in_sentences) == 1 and not links_the_team:
        (mentioned,) = own_in_sentences
        if not own_alone or written.index(mentioned) < written.index(own_alone[0]):
            own = [mentioned, *own_alone]
    others = [ref for ref in alone if team_of(ref) not in (None, team) and ref not in named]
    return TicketIds(
        own=tuple(own[:TICKET_IDS_MAX]),
        others_alone=tuple(others[:TICKET_IDS_MAX]),
        others_in_sentences=tuple(
            ref for ref in in_sentences if team_of(ref) not in (None, team) and ref not in named and ref not in alone
        ),
        is_whole_text=_ID_LINE.fullmatch(text.strip()) is not None,
    )


def team_of(ref: str) -> str | None:
    """The team key of an upper-case ticket reference, or None for a word that names no ticket."""
    return linear_issue_team(identifier=ref)
