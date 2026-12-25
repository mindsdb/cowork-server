"""Which bare ticket ids of a Start text count."""

import time

import pytest

from cowork.factory.ticket_ids import ticket_ids


def read(text: str, *, team: str | None = "ENG", linked: tuple[str, ...] = ()):
    return ticket_ids(text=text, team=team, linked=list(linked))


@pytest.mark.parametrize(("text", "own"), [
    ("ENG-1234", ("ENG-1234",)),
    ("eng-1234", ("ENG-1234",)),
    ("Fix ENG-1234.", ("ENG-1234",)),
    ("**ENG-1234**: the export fails", ("ENG-1234",)),
    ("(ENG-1234) retry the job", ("ENG-1234",)),
    ("ENG-1234's export drops the last row", ("ENG-1234",)),
    ("修复ENG-1234的问题", ("ENG-1234",)),
    ("The export fails.\n\nENG-1234", ("ENG-1234",)),
    ("- ENG-1\n- ENG-2\n- ENG-3\n- ENG-4", ("ENG-1", "ENG-2", "ENG-3")),
    ("ENG-2\nIt is like ENG-9", ("ENG-2",)),
    # The ticket a sentence names above a list of others is the one the text is about.
    ("Fix ENG-1234.\n\nRelated:\n- ENG-9", ("ENG-1234", "ENG-9")),
    ("Fix ENG-1234 and ENG-1235.\n\nENG-9", ("ENG-9",)),
    ("Fix ENG-1234, then check ENG-1234 again", ("ENG-1234",)),
    # Several in sentences read as a pasted log.
    ("Fix ENG-1234 and ENG-1235", ()),
    ("a1b2 fix (ENG-1)\nc3d4 feat (ENG-2)", ()),
    # A sentence's lower-case word is no ticket.
    ("retry eng-5 times", ()),
])
def test_the_projects_own_ids(text, own):
    assert read(text).own == own


@pytest.mark.parametrize("text", [
    "Rebase feat/ENG-1234-login on staging", "Update docs/ENG-1234.md", "Open ENG-1234.md",
    "Rename the `ENG-1234` fixture", "```\nENG-1234\n```\nFind why this fails", "~~~~\n```\nENG-1234\n~~~~",
    "![ENG-1234 screenshot](../images/a.png)", "See https://github.com/acme/w/tree/ENG-1234",
    "Bring [Findings · ENG-1234 \\[draft\\]](library:pg_1#a) up to date", "library:pg_1#ENG-1234",
    "Patch CVE-2026-1234", "Move to GPT-5.6", "build-12 stopped after step-3", "ENG-0 and ENG-012", "xENG-12", "ENG-12x",
])
def test_words_that_name_no_ticket(text):
    assert not read(text).holds_ids


def test_an_id_with_another_key_keeps_its_place():
    assert read("OPS-77\nDecode UTF-8 for ENG-1234").others_alone == ("OPS-77",)
    assert read("OPS-77\nDecode UTF-8 for ENG-1234").others_in_sentences == ("UTF-8",)


@pytest.mark.parametrize("text", [
    "```npm test``` fails since Monday\nENG-1234", "- ```\n  npm test\n  ```\nENG-1234",
    "1. ```sh\n    npm test\n    ```\nENG-1234", "~~~ `x`\nENG-1\n~~~\nENG-1234",
])
def test_a_closed_code_block_hides_no_id_after_it(text):
    assert read(text).own == ("ENG-1234",)


def test_a_line_full_of_escaped_brackets_stays_fast():
    started = time.monotonic()
    assert not read("\\[" * 200_000).holds_ids
    assert time.monotonic() - started < 1


def test_a_pasted_link_already_names_its_id():
    text = "OPS-77 Fix the export https://linear.app/acme/issue/OPS-77/x"
    assert not read(text, linked=("OPS-77",)).holds_ids
    # Beside a pasted ticket of the team, an id in a sentence is a mention.
    assert read("Fix this, like ENG-9 did", linked=("ENG-1234",)).own == ()
    assert read("Fix this, like ENG-9 did\nENG-7", linked=("ENG-1234",)).own == ("ENG-7",)
    assert read("ENG-9", linked=("ENG-1234",)).own == ("ENG-9",)


def test_without_a_team_only_an_id_alone_on_its_line_counts():
    assert read("ENG-1234", team=None).others_alone == ("ENG-1234",)
    assert read("ENG-1234", team=None).own == ()
