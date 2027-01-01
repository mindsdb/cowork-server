"""The version list gives each run of the user's saves as one entry's worth of
numbers, and keeps every version of the page beside it."""

import uuid
from datetime import UTC, datetime, timedelta

import pytest

from cowork import app_secret
from cowork.factory import library
from cowork.factory.models import PageVersionRow
from tests._launch_handoff import PROOF

PAGES = "/api/v1/factory/library/pages"
WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF}

pytestmark = pytest.mark.usefixtures("handoff_held")


class Clock:
    """The time each version is saved at, which the test moves."""

    def __init__(self) -> None:
        self.now = datetime(2026, 12, 14, 15, 0, 0, tzinfo=UTC)

    def forward(self, **wait: float) -> None:
        self.now += timedelta(**wait)


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()

    class MovedByTheTest(datetime):
        @classmethod
        def now(cls, tz=None):
            return clock.now

    monkeypatch.setattr(library, "datetime", MovedByTheTest)
    return clock


class Page:
    """A page the agent wrote, and the user's saves of it from the window."""

    def __init__(self, *, api, page_id: str) -> None:
        self.api = api
        self.page_id = page_id

    def save(self, *, base: int, body: str | None = None, summary: str | None = None, save_id: str | None = None) -> dict:
        """One save on version ``base``, with text of its own unless ``body`` gives it."""
        save = {
            "base_version": base, "body_markdown": body or f"Typed {uuid.uuid4()}\n", "summary": summary,
            "save_id": save_id or str(uuid.uuid4()),
        }
        saved = self.api.post(f"{PAGES}/{self.page_id}/versions", json=save, headers=WINDOW)
        assert saved.status_code == 201, saved.text
        return saved.json()

    def restore(self, *, version: int, base: int) -> None:
        restore = {"base_version": base, "restore_id": str(uuid.uuid4())}
        restored = self.api.post(f"{PAGES}/{self.page_id}/versions/{version}/restore", json=restore, headers=WINDOW)
        assert restored.status_code == 201, restored.text

    def listed(self) -> dict:
        listed = self.api.get(f"{PAGES}/{self.page_id}/versions")
        assert listed.status_code == 200
        return listed.json()

    def numbers(self) -> list[int]:
        return [version["version"] for version in self.listed()["versions"]]

    def runs(self) -> list[tuple[int, int, int]]:
        """Each run's first version, last version and base, newest first."""
        return [(run["first_version"], run["last_version"], run["base_version"]) for run in self.listed()["runs"]]


@pytest.fixture
def page(clock, write_report, library_api) -> Page:
    """A page at the agent's version 1."""
    return Page(api=library_api, page_id=write_report().page_id)


def test_ten_saves_within_ten_minutes_are_one_run_and_every_version_stays_listed_and_readable(page, clock):
    for base in range(1, 11):
        clock.forward(minutes=1)
        page.save(base=base, body=f"Typed {base}\n")
    assert page.listed()["runs"] == [{"first_version": 2, "last_version": 11, "base_version": 1}]
    assert page.numbers() == list(range(11, 0, -1))
    for base in range(1, 11):
        version = page.api.get(f"{PAGES}/{page.page_id}/versions/{base + 1}")
        assert (version.status_code, version.json()["body_markdown"]) == (200, f"Typed {base}\n")


def test_a_page_nobody_typed_in_has_no_runs(page):
    assert (page.numbers(), page.runs()) == ([1], [])


def test_a_single_save_is_a_run_of_one(page):
    page.save(base=1)
    assert page.runs() == [(2, 2, 1)]


def test_a_wait_of_exactly_ten_minutes_joins_and_a_longer_one_starts_a_run(page, clock):
    page.save(base=1)
    clock.forward(minutes=10)
    page.save(base=2)
    clock.forward(minutes=10, microseconds=1)
    page.save(base=3)
    assert page.runs() == [(4, 4, 3), (2, 3, 1)]


def test_the_ten_minutes_bound_the_wait_between_saves_and_not_the_run(page, clock):
    for base in range(1, 8):
        clock.forward(minutes=9)
        page.save(base=base)
    assert page.runs() == [(2, 8, 1)]


def test_a_clock_that_steps_back_keeps_the_run(page, clock):
    page.save(base=1)
    clock.forward(hours=-1)
    page.save(base=2)
    assert page.runs() == [(2, 3, 1)]


def test_an_agents_save_splits_the_run(page, write_report):
    page.save(base=1)
    page.save(base=2)
    write_report(markdown="The agent's text", base_version=3)
    page.save(base=4)
    assert page.runs() == [(5, 5, 4), (2, 3, 1)]
    assert page.numbers() == [5, 4, 3, 2, 1]


def test_an_edit_outside_cowork_splits_the_run(page, factory_home):
    page.save(base=1)
    detail = page.api.get(f"{PAGES}/{page.page_id}").json()
    (factory_home.home / "library" / detail["project_id"] / detail["path"]).write_text("Edited outside\n")
    page.save(base=2)
    assert [version["actor"]["kind"] for version in page.listed()["versions"]] == ["user", "external", "user", "session"]
    assert page.runs() == [(4, 4, 2), (2, 2, 1)]


def test_a_restore_splits_the_run_and_stays_out_of_both(page):
    page.save(base=1)
    page.restore(version=1, base=2)
    page.save(base=3)
    assert page.runs() == [(4, 4, 3), (2, 2, 1)]


def test_a_version_whose_summary_says_what_it_did_splits_the_run_and_stays_out_of_both(page):
    page.save(base=1)
    page.save(base=2, summary="Started from this text")
    page.save(base=3)
    assert page.runs() == [(4, 4, 3), (2, 2, 1)]


def test_a_run_keeps_the_base_its_first_save_started_from(page, write_report):
    # The user typed on version 1 while the agent saved version 2, so a diff
    # from version 2 would show the agent's lines as ones the user removed.
    write_report(markdown="The agent's text", base_version=1)
    assert page.save(base=1)["concurrent_with"] == 2
    page.save(base=3)
    assert page.runs() == [(3, 4, 1)]


def test_a_save_sent_again_answers_its_version_and_leaves_the_run_as_it_was(page):
    sent = {"base": 1, "body": "Typed\n", "save_id": str(uuid.uuid4())}
    first = page.save(**sent)
    page.save(base=2)
    assert page.save(**sent) == first == {"page_id": page.page_id, "version": 2, "concurrent_with": None}
    assert page.runs() == [(2, 3, 1)]


def test_an_agent_that_saves_on_a_version_the_run_has_passed_learns_what_it_raced(page, write_report):
    for base in (1, 2, 3):
        page.save(base=base)
    # The agent read version 3, in the middle of the run.
    saved = write_report(markdown="The agent's text", base_version=3)
    assert (saved.version, saved.concurrent_with) == (5, 4)
    assert page.runs() == [(2, 4, 1)]


def _typed(*, version: int, **changed) -> PageVersionRow:
    """The row of a save the user typed, with the fields in ``changed`` set otherwise."""
    return PageVersionRow(**{
        "page_id": "pg_1", "version": version, "sha256": "0" * 64, "base_version": version - 1,
        "actor": {"kind": "user", "id": "owner"}, "created_at": datetime(2026, 12, 14, 15, tzinfo=UTC),
        "save_id": f"save-{version}", **changed,
    })


@pytest.mark.parametrize("changed", [
    {"actor": {"kind": "session", "id": "start-12"}},
    {"save_id": None},
    {"base_version": None},
    {"restored_from": 1},
    {"summary": "Started from this text"},
], ids=lambda changed: next(iter(changed)))
def test_a_version_that_breaks_one_rule_of_a_run_joins_none_and_splits_the_run(changed):
    rows = [_typed(version=4), _typed(version=3, **changed), _typed(version=2)]
    assert [(run.first_version, run.last_version) for run in library._version_runs(rows=rows)] == [(4, 4), (2, 2)]
