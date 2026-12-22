import pytest

from cowork.factory.short_title import SHORT_TITLE_MAX_CHARS, SHORT_TITLE_MIN_CLAUSE_CHARS, short_title

#: A sentence of 95 characters with no clause mark.
NO_CLAUSE = "Make the scheduler retry every failed delivery with exponential backoff and jitter on each node"


@pytest.mark.parametrize(("text", "title"), [
    # The first sentence, with its mark.
    ("Fix the login test. It fails one run in ten.", "Fix the login test."),
    ("Is the cache stale? Check it.", "Is the cache stale?"),
    ("Ship it! Then tell the team.", "Ship it!"),
    # A dot inside a word is no sentence end.
    ("Bump node to 22.4 in the CI image", "Bump node to 22.4 in the CI image"),
    # The first line with visible text, its whitespace collapsed and its hidden characters dropped.
    ("\n  \n  Fix   the\tlogin test  \nIt fails.", "Fix the login test"),
    ("Fix the\u2066 login\u202e test\x07", "Fix the login test"),
    # A line of exactly the limit stays whole.
    ("a" * SHORT_TITLE_MAX_CHARS, "a" * SHORT_TITLE_MAX_CHARS),
    # A long sentence is cut at its last clause mark within the limit.
    ("Verify two independent behaviors of the disposable factory-sample: creating a note and listing notes.",
     "Verify two independent behaviors of the disposable factory-sample"),
    ("Clean up the release notes for the desktop app; move the old entries into the archive page today",
     "Clean up the release notes for the desktop app"),
    ("Rework the onboarding checklist for new teams - drop the stale steps and add the missing ones now",
     "Rework the onboarding checklist for new teams"),
    # The last of several marks within the limit wins.
    ("Look at the logs, the traces, and the metrics from the failed nightly run before you change anything",
     "Look at the logs, the traces"),
    # A clause mark too near the start gives way to a word cut.
    ("Fix it: " + NO_CLAUSE, "Fix it: Make the scheduler retry every failed delivery with exponential backoff…"),
    (NO_CLAUSE, "Make the scheduler retry every failed delivery with exponential backoff and…"),
    # One word longer than the limit is cut inside the word.
    ("x" * 100, "x" * (SHORT_TITLE_MAX_CHARS - 1) + "…"),
    # Nothing visible: the text as it came.
    (" \n ", " \n "),
])
def test_short_title(text, title):
    assert short_title(text) == title
    assert len(title) <= SHORT_TITLE_MAX_CHARS


def test_a_clause_cut_keeps_at_least_the_minimum():
    head = "a" * (SHORT_TITLE_MIN_CLAUSE_CHARS - 1)
    assert short_title(f"{head}, {NO_CLAUSE}").endswith("…")
    head = "a" * SHORT_TITLE_MIN_CLAUSE_CHARS
    assert short_title(f"{head}, {NO_CLAUSE}") == head
