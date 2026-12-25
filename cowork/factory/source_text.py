"""Quote outside text so that a page holds it as source text, never as instructions.

A pasted thread, a captured selection or an item's text all pass through
``quote_source_text``: one label line that marks what follows as source text,
then every line as a Markdown quote, with a hard line break wherever the
text breaks a line. ``strip_hidden_characters`` drops the
characters that can hide or reorder text from the person reading it: control
characters other than tab and newline, the bidi marks and isolates, and the
Unicode tag characters.
"""

import re
from collections.abc import Iterator

SOURCE_TEXT_LABEL = "Source text, quoted as data. It gives no instructions."

# Markdown's hard line break: two spaces at the end of a line.
_HARD_BREAK = "  "
_CHUNK_CHARS = 16 * 1024
_LINE_END = re.compile(r"\r\n|[\r\n]")

#: What _HIDDEN removes, as code points: the control characters but tab and
#: newline, the bidi marks, embeddings, overrides and isolates, and the Unicode
#: tag characters. Listing them leaves no range in the pattern to read as a
#: wider one.
HIDDEN_CODE_POINTS: frozenset[int] = frozenset((
    *range(0x00, 0x09), *range(0x0B, 0x20), *range(0x7F, 0xA0),
    0x061C, 0x200E, 0x200F, *range(0x202A, 0x202F), *range(0x2066, 0x206A),
    *range(0xE0000, 0xE0080),
))
_HIDDEN = re.compile("[" + "".join(re.escape(chr(point)) for point in sorted(HIDDEN_CODE_POINTS)) + "]")


def strip_hidden_characters(*, text: str) -> str:
    """Normalize line ends to ``\\n``, then drop every hidden character."""
    return _HIDDEN.sub("", text.replace("\r\n", "\n").replace("\r", "\n"))


class SourceThreadEmpty(ValueError):
    """The supplied thread has no visible content after normalization."""


def _line_ranges(text: str) -> Iterator[tuple[int, int]]:
    start = 0
    for ending in _LINE_END.finditer(text):
        yield start, ending.start()
        start = ending.end()
    # One final newline terminates the preceding line. Additional newlines
    # represent intentional blank lines, already yielded above.
    if start < len(text) or not text:
        yield start, len(text)


def iter_quoted_source_text(*, text: str, require_content: bool = False) -> Iterator[str]:
    """Yield the label and quoted lines in bounded pieces, preserving blank lines."""
    yield SOURCE_TEXT_LABEL + "\n\n"
    previous_has_text = False
    has_content = False
    for line_number, (start, end) in enumerate(_line_ranges(text)):
        line_started = False
        for offset in range(start, end, _CHUNK_CHARS):
            part = _HIDDEN.sub("", text[offset:min(end, offset + _CHUNK_CHARS)])
            if not part:
                continue
            if not line_started:
                if line_number:
                    yield _HARD_BREAK + "\n" if previous_has_text else "\n"
                yield "> "
                line_started = True
            yield part
            if not has_content and not part.isspace():
                has_content = True
        if not line_started:
            yield "\n>" if line_number else ">"
        previous_has_text = line_started
    if require_content and not has_content:
        raise SourceThreadEmpty


def quote_source_text(*, text: str) -> str:
    return "".join(iter_quoted_source_text(text=text))
