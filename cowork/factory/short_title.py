"""The short title a work item from the Start box gets, while its description keeps the whole text."""

import re

from cowork.factory.source_text import strip_hidden_characters

#: The most characters a short title keeps before it is cut at a clause mark or a word.
SHORT_TITLE_MAX_CHARS = 80
#: The fewest characters a clause cut must keep; a shorter head is cut at a word instead.
SHORT_TITLE_MIN_CLAUSE_CHARS = 24

#: The end of a sentence: its mark stays in the title, and the space after it starts the next sentence.
_SENTENCE_END = re.compile(r"[.?!]\s")
#: Clause marks a long sentence may be cut at; the mark itself leaves the title.
_CLAUSE_MARKS = (": ", "; ", " - ", ", ")


def short_title(text: str) -> str:
    """``text``'s first line with visible text, its whitespace collapsed and its hidden characters dropped, cut at
    the end of its first sentence. A sentence longer than SHORT_TITLE_MAX_CHARS is cut at its last clause mark
    within that limit when at least SHORT_TITLE_MIN_CLAUSE_CHARS stay before it, else at its last word boundary
    with "…" added. Text with no visible character comes back as it is."""
    line = next((line for line in text.splitlines() if line.strip()), "")
    line = " ".join(strip_hidden_characters(text=line).split())
    if not line:
        return text
    if end := _SENTENCE_END.search(line):
        line = line[:end.start() + 1]
    if len(line) <= SHORT_TITLE_MAX_CHARS:
        return line
    head = line[:SHORT_TITLE_MAX_CHARS]
    clause = max(head.rfind(mark) for mark in _CLAUSE_MARKS)
    if clause >= SHORT_TITLE_MIN_CLAUSE_CHARS:
        return head[:clause].rstrip()
    # Leave room for the ellipsis, so the title stays within SHORT_TITLE_MAX_CHARS.
    head = line[:SHORT_TITLE_MAX_CHARS - 1]
    if line[SHORT_TITLE_MAX_CHARS - 1] != " " and " " in head:
        head = head.rsplit(" ", 1)[0]
    return head.rstrip() + "…"
