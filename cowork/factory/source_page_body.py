"""Prepare the user's Library source page within the stored version's UTF-8 limit."""

import re
from io import StringIO
from itertools import chain
from urllib.parse import quote

from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES, LIBRARY_MAX_TITLE_CHARS
from cowork.factory.library_contracts import SourceProjectFile, SourceText, SourceThread
from cowork.factory.source_text import iter_quoted_source_text, strip_hidden_characters


class SourceTitleInvalid(ValueError):
    """Empty after normalization or longer than the title limit."""


class SourceBodyTooLarge(ValueError):
    def __init__(self, size: int) -> None:
        self.size = size
        self.limit = LIBRARY_MAX_BODY_BYTES
        super().__init__(size, self.limit)


def normalize_source_title(*, title: str) -> str:
    if len(title) > LIBRARY_MAX_TITLE_CHARS:
        raise SourceTitleInvalid
    normalized = " ".join(strip_hidden_characters(text=title).split())
    if not normalized:
        raise SourceTitleInvalid
    normalized.encode("utf-8")
    return normalized


def inline_text(value: str) -> str:
    """Keep punctuation literal in generated Markdown headings, link labels and log lines."""
    return re.sub(r"([\\`*_\[\]<>~|&$#!])", r"\\\1", value)


def build_source_markdown(*, title: str, source: SourceText | SourceThread | SourceProjectFile) -> str:
    if isinstance(source, SourceText):
        # The file's original text (including BOM and CRLF) is the page.
        text = source.markdown
        size = sum(len(text[i:i + 16384].encode("utf-8")) for i in range(0, len(text), 16384))
        if size > LIBRARY_MAX_BODY_BYTES:
            raise SourceBodyTooLarge(size)
        return text

    heading = f"# {inline_text(title)}\n\n"
    if isinstance(source, SourceProjectFile):
        label = inline_text(source.name)
        parts = (heading, f"[{label}](project-file:{quote(source.name, safe='')})\n")
    else:
        parts = chain((heading,), iter_quoted_source_text(text=source.text, require_content=True), ("\n",))

    # After the limit, keep counting for the refusal without accumulating the
    # formatted paste or an encoded copy. Each quoted text piece is bounded.
    size = 0
    with StringIO() as body:
        for part in parts:
            size += len(part.encode("utf-8"))
            if size <= LIBRARY_MAX_BODY_BYTES:
                body.write(part)
        if size > LIBRARY_MAX_BODY_BYTES:
            raise SourceBodyTooLarge(size)
        return body.getvalue()
