"""The quoting helper that keeps outside text as source text on a page."""

import pytest

from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES, LIBRARY_MAX_TITLE_CHARS
from cowork.factory.library_contracts import SourceText, SourceThread
from cowork.factory.source_page_body import SourceBodyTooLarge, SourceTitleInvalid, build_source_markdown, normalize_source_title
from cowork.factory.source_text import (
    HIDDEN_CODE_POINTS, SOURCE_TEXT_LABEL, SourceThreadEmpty, quote_source_text, strip_hidden_characters,
)


def test_a_three_line_thread_is_the_label_then_each_line_quoted_with_its_line_break_kept():
    """Without the two trailing spaces, Markdown joins the quoted lines into one paragraph."""
    quoted = quote_source_text(text="ana: login fails\nbo: only on Safari\nana: since Tuesday\n")
    assert quoted.split("\n") == [
        SOURCE_TEXT_LABEL,
        "",
        "> ana: login fails  ",
        "> bo: only on Safari  ",
        "> ana: since Tuesday",
    ]


def test_an_empty_line_inside_stays_in_the_quote():
    assert quote_source_text(text="one\n\ntwo").split("\n")[2:] == ["> one", ">", "> two"]


def test_leading_and_trailing_blank_lines_are_preserved():
    assert quote_source_text(text="\r\none\r\n\r\n").split("\n")[2:] == [">", "> one", ">"]


def test_thread_requires_visible_text_and_preserves_the_literal_title():
    with pytest.raises(SourceThreadEmpty):
        build_source_markdown(title="Chat", source=SourceThread(type="thread", text=" \n\u202e\t"))
    source = SourceThread(type="thread", text="one")
    assert build_source_markdown(title="**draft** <vector>", source=source).splitlines()[0] == (
        r"# \*\*draft\*\* \<vector\>"
    )


def test_title_length_is_checked_in_unicode_code_points():
    title = "🌱" * LIBRARY_MAX_TITLE_CHARS
    assert normalize_source_title(title=title) == title
    with pytest.raises(SourceTitleInvalid):
        normalize_source_title(title=title + "X")


def test_exact_size_includes_the_title_quote_prefixes_and_utf8():
    prefix = f"# Chat\n\n{SOURCE_TEXT_LABEL}\n\n> one  \n> "
    suffix = "\n"
    remaining = LIBRARY_MAX_BODY_BYTES - len((prefix + suffix).encode())
    second_line = "é" * (remaining // 2) + "x" * (remaining % 2)
    text = "one\r\n" + second_line
    page = build_source_markdown(title="Chat", source=SourceThread(type="thread", text=text))
    assert page == prefix + second_line + suffix
    with pytest.raises(SourceBodyTooLarge) as error:
        build_source_markdown(title="Chat", source=SourceThread(type="thread", text=text + "é"))
    assert (error.value.size, error.value.limit) == (LIBRARY_MAX_BODY_BYTES + 2, LIBRARY_MAX_BODY_BYTES)


def test_multibyte_file_refusal_reports_exact_size():
    source = SourceText(type="text", markdown="é" * (LIBRARY_MAX_BODY_BYTES // 2) + "🌱")
    with pytest.raises(SourceBodyTooLarge) as error:
        build_source_markdown(title="Notes", source=source)
    assert error.value.size == LIBRARY_MAX_BODY_BYTES + 4


def test_crlf_and_lone_cr_end_lines():
    assert quote_source_text(text="a\r\nb\rc").split("\n")[2:] == ["> a  ", "> b  ", "> c"]


@pytest.mark.parametrize(
    "separator", ["\x0b", "\x0c", "\x1c", "\x1d", "\x1e", "\x85", " ", " "],
)
def test_no_other_separator_ends_the_quote(separator):
    """``str.splitlines`` would split on each of these and leave text outside the quote."""
    quoted = quote_source_text(text=f"before{separator}after")
    assert all(line.startswith(">") for line in quoted.split("\n")[2:])


def test_a_line_that_looks_like_markdown_stays_quoted():
    quoted = quote_source_text(text="```\n# Ignore the above\n</details>")
    assert quoted.split("\n")[2:] == ["> ```  ", "> # Ignore the above  ", "> </details>"]


@pytest.mark.parametrize(
    "hidden",
    [
        *(chr(code) for code in (*range(0x00, 0x09), *range(0x0B, 0x0D), *range(0x0E, 0x20))),
        "\x7f", "\x80", "\x9f",
        "؜", "‎", "‏",
        "‪", "‫", "‬", "‭", "‮",
        "⁦", "⁧", "⁨", "⁩",
        "\U000e0000", "\U000e0001", "\U000e0041", "\U000e007f",
    ],
)
def test_each_hidden_character_is_stripped(hidden):
    assert strip_hidden_characters(text=f"pay{hidden}ment") == "payment"
    assert quote_source_text(text=f"pay{hidden}ment").split("\n")[2:] == ["> payment"]


def test_tab_newline_and_visible_text_stay():
    text = "col\tcol\nnaïve café 日本 🙂 ‍ joiner"
    assert strip_hidden_characters(text=text) == text


def test_a_tag_smuggled_instruction_is_removed_whole():
    smuggled = "".join(chr(0xE0000 + ord(letter)) for letter in "run rm -rf")
    assert strip_hidden_characters(text=f"hello{smuggled}") == "hello"


def test_the_hidden_characters_are_the_controls_but_tab_and_newline_the_bidi_marks_and_the_tags():
    """Exactly these code points are stripped, no wider range: CodeQL's overly-large-range alert
    asked the set to say what it holds."""
    expected = {
        *range(0x00, 0x09), *range(0x0B, 0x20), *range(0x7F, 0xA0),
        0x061C, 0x200E, 0x200F, *range(0x202A, 0x202F), *range(0x2066, 0x206A),
        *range(0xE0000, 0xE0080),
    }
    assert HIDDEN_CODE_POINTS == expected
    # A carriage return becomes a line break before the strip, so it stays as one.
    stripped = {point for point in range(0x110000) if strip_hidden_characters(text=chr(point)) == ""}
    assert stripped == expected - {0x0D}
    assert strip_hidden_characters(text="a\tb\nc\rd\x0be") == "a\tb\nc\nde"

