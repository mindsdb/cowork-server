"""The work item's branch name: the prefix, the ticket id or the work item's short ID, and the title's slug."""

import re
import subprocess
import time
from datetime import UTC, datetime

import pytest

from cowork.factory.branch_names import SLUG_MAX_CHARS, is_valid_prefix, normalize_prefix, proposed_name, title_slug
from cowork.factory.work_item_contracts import SourceLink, WorkItem

NOW = datetime(2026, 12, 5, tzinfo=UTC)
LINEAR = SourceLink(provider="linear", ref="ENG-123", url="https://linear.app/acme/issue/ENG-123")
GITHUB = SourceLink(provider="github", ref="owner/repo#45", url="https://github.com/owner/repo/issues/45")
ITEM_ID = "3f9a1c2e-7b4d-4c1a-9e2f-5a6b7c8d9e0f"
OTHER_ID = "0be4d771-25c3-4f0e-8a6d-1c2b3a4f5e6d"


def item(*, work_item_id: str = ITEM_ID, title: str = "Fix the flaky login test", sources: list[SourceLink] | None = None) -> WorkItem:
    return WorkItem(
        id=work_item_id, title=title, project_id="p", owner_user_id="owner",
        sources=sources or [], created_at=NOW, updated_at=NOW,
    )


def git_accepts(name: str) -> bool:
    result = subprocess.run(["git", "check-ref-format", "--branch", name], capture_output=True, text=True)
    return result.returncode == 0 and result.stdout.strip() == name


@pytest.mark.parametrize(("work_item", "prefix", "expected"), [
    (item(), "jdoe", "jdoe/wi-3f9a1c2e-fix-the-flaky-login-test"),
    (item(title="Fix: the  flaky (login) test!!"), "jdoe", "jdoe/wi-3f9a1c2e-fix-the-flaky-login-test"),
    (item(title="Café crème brûlée\nsecond line is ignored"), "jdoe", "jdoe/wi-3f9a1c2e-cafe-creme-brulee"),
    (item(title="修复登录测试"), "jdoe", "jdoe/wi-3f9a1c2e"),
    (item(sources=[GITHUB, LINEAR]), "jdoe", "jdoe/ENG-123-fix-the-flaky-login-test"),
    (item(work_item_id=OTHER_ID, sources=[GITHUB]), "jdoe", "jdoe/wi-0be4d771-fix-the-flaky-login-test"),
    (item(), None, "wi-3f9a1c2e-fix-the-flaky-login-test"),
    (item(), "", "wi-3f9a1c2e-fix-the-flaky-login-test"),
    (item(title="ENG-123", sources=[LINEAR]), "jdoe", "jdoe/ENG-123"),
    (item(title="eng-123: Fix the login", sources=[LINEAR]), "jdoe", "jdoe/ENG-123-fix-the-login"),
    (item(), " /alex/ ", "alex/wi-3f9a1c2e-fix-the-flaky-login-test"),
    (item(), "bad..prefix", "wi-3f9a1c2e-fix-the-flaky-login-test"),
    (item(title="Straße, Æsir, Øre, Łódź"), "jdoe", "jdoe/wi-3f9a1c2e-strasse-aesir-ore-lodz"),
    (item(sources=[LINEAR, SourceLink(provider="linear", ref="ENG-9", url="https://linear.app/acme/issue/ENG-9")]),
     "jdoe", "jdoe/ENG-123-fix-the-flaky-login-test"),
    (item(), "a" * 251, "wi-3f9a1c2e-fix-the-flaky-login-test"),
])
def test_the_proposed_name_follows_the_rule_and_passes_git(work_item, prefix, expected):
    name = proposed_name(item=work_item, prefix=prefix)
    assert name == expected
    assert git_accepts(name)


def test_a_linear_ref_that_is_no_ticket_id_falls_back_to_the_short_id():
    odd = SourceLink(provider="linear", ref="not a ticket", url="https://linear.app/acme/view/x")
    assert proposed_name(item=item(sources=[odd]), prefix="jdoe") == "jdoe/wi-3f9a1c2e-fix-the-flaky-login-test"


def test_the_slug_stops_at_32_characters_on_a_word_boundary():
    assert SLUG_MAX_CHARS == 32
    title = "Make the scheduler retry every failed delivery with exponential backoff and jitter"
    slug = title_slug(title, ticket=None)
    assert slug == "make-the-scheduler-retry-every"
    assert len(slug) <= SLUG_MAX_CHARS
    assert title_slug("Verify two independent behaviors of the disposable factory-sample", ticket=None) == (
        "verify-two-independent-behaviors")
    assert title_slug("a" * 70, ticket=None) == "a" * SLUG_MAX_CHARS
    # A cut that lands on a hyphen keeps the whole last word.
    exact = "abc-" * 8 + "tail"
    assert title_slug(exact, ticket=None) == ("abc-" * 8).rstrip("-")
    assert git_accepts(proposed_name(item=item(title=title), prefix="jdoe"))


@pytest.mark.parametrize(("typed", "normalized", "valid"), [
    ("jdoe", "jdoe", True),
    ("  jdoe/ ", "jdoe", True),
    ("/team/jdoe/", "team/jdoe", True),
    ("", "", True),
    (" / ", "", True),
    ("bad..prefix", "bad..prefix", False),
    ("has space", "has space", False),
    ("ends.lock", "ends.lock", False),
])
def test_a_typed_prefix_is_trimmed_and_checked_as_git_would(typed, normalized, valid):
    assert normalize_prefix(typed) == normalized
    assert is_valid_prefix(normalized) is valid
    if normalized:
        assert git_accepts(f"{normalized}/x") is valid


def test_a_long_run_inside_a_prefix_trims_in_linear_time():
    """A run of spaces or ``/`` that doesn't reach the end costs one pass, not one per character."""
    run = "\t" * 20_000
    started = time.monotonic()
    assert normalize_prefix(f"a{run}b") == f"a{run}b"
    # The old pattern took about ten seconds here, and the scan takes milliseconds.
    assert time.monotonic() - started < 1


@pytest.mark.parametrize("typed", ["a", " a ", "/a/", "a / b", "\ta\t/\n", " / ", "", "a\u3000/\u00a0", "/ /a/ /b/ /"])
def test_the_trim_keeps_what_the_two_sided_pattern_kept(typed):
    assert normalize_prefix(typed) == re.sub(r"^[\s/]+|[\s/]+$", "", typed)
