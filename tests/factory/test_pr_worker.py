"""Poll a migrated desktop store and follow the work item's PRs over time."""

import asyncio
import threading
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from sqlmodel import select

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import pr_worker
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import events_after
from cowork.factory.models import FactoryPullRequestRow
from cowork.factory.pr_worker import poll_prs_once
from cowork.factory.work_item_contracts import RepositorySelection, WorkItemCreate, new_work_item_id
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import read_transaction
from tests.factory.recorded_pr_work import RecordedWork, minute


def test_unavailable_repository_preserves_its_open_pr_and_recovers_next_poll(pr_work):
    w = pr_work
    w.pull(repo="alpha", number=2, opened=3)
    w.pull(repo="beta", number=4, opened=4, state="open")
    w.poll()
    w.unavailable.add("beta")
    w.pull(repo="alpha", number=2, opened=3, state="merged", changed=7)
    w.pull(repo="beta", number=4, opened=4, state="merged", changed=8)
    w.poll()
    assert w.links()["acme/beta", 4] == ("build", "open", "branch")
    assert w.outcome() == ("open", None)
    w.unavailable.clear()
    w.poll()
    assert w.outcome() == ("merged", minute(8))


def test_partial_first_scan_defers_terminal_outcome_until_the_other_repo_is_read(pr_work):
    w = pr_work
    initial = w.outcome()
    w.pull(repo="alpha", number=2, opened=3, state="merged", changed=4)
    w.unavailable.add("beta")
    w.poll()
    assert w.links() == {("acme/alpha", 2): ("build", "merged", "branch")}
    assert w.outcome() == initial
    w.unavailable.clear()
    w.poll()
    assert w.outcome() == ("merged", minute(4))
    assert len(w.events("pr.state")) == 1


def test_new_head_without_checks_clears_a_failure_after_the_readers_cursor(pr_work):
    pr_work.pull(repo="alpha", number=7, opened=3, changed=4, ci="failing")
    pr_work.poll()
    failure, = pr_work.events("ci.state")
    assert failure.data["state"] == "failing"

    pr_work.pull(repo="alpha", number=7, opened=3, changed=8, head="b" * 40, ci="none")
    pr_work.poll()
    pr_work.poll()
    cleared, = events_after(db_uri=pr_work.db_uri, after=failure.seq)
    assert (cleared.kind, cleared.data["repo"], cleared.data["number"], cleared.data["ci"]) == (
        "pr.state", "acme/alpha", 7, "none",
    )


def test_repository_added_during_a_scan_defers_the_terminal_outcome(pr_work, monkeypatch):
    pr_work.select_repositories("alpha")
    pr_work.pull(repo="alpha", number=7, opened=3, state="merged", changed=5)
    pr_work.pull(repo="beta", number=9, opened=3, state="open")
    respond = pr_work.respond

    def add_second_repository(request):
        if request.url.path == "/repos/acme/alpha/pulls":
            pr_work.select_repositories("alpha", "beta")
        return respond(request)

    with monkeypatch.context() as patch:
        patch.setattr(pr_work, "respond", add_second_repository)
        pr_work.poll()
    outcome, finished = pr_work.outcome()
    assert outcome in {None, "open"} and finished is None
    pr_work.poll()
    assert pr_work.links()["acme/beta", 9] == ("build", "open", "branch")
    assert pr_work.outcome() == ("open", None)


def test_old_branch_generation_skips_detail_reads_for_another_items_merge(pr_work):
    second = create_work_item(
        db_uri=pr_work.db_uri, owner_user_id="owner", project_id=pr_work.project,
        item=WorkItemCreate(title="Reuse the branch", repositories=[
            RepositorySelection(resource_id=name) for name in ("alpha", "beta")
        ]),
    )
    newer = RecordedWork(db_uri=pr_work.db_uri, project=pr_work.project, item_id=second.id)
    newer.start_build(name="new-build", created=9)
    pr_work.pull(repo="alpha", number=9, opened=12, state="merged", changed=15)
    pr_work.poll()
    assert newer.links() == {("acme/alpha", 9): ("new-build", "merged", "branch")}
    assert pr_work.links() == {}

    pr_work.calls.clear()
    pr_work.poll()
    alpha_reads = [path for repo, path, _ in pr_work.calls if repo == "alpha"]
    assert alpha_reads and all(path == ("pulls",) for path in alpha_reads)


def test_a_polled_pull_request_is_recorded_under_the_work_items_id(pr_work):
    pr_work.pull(repo="alpha", number=2, opened=3)
    pr_work.poll()
    with read_transaction(db_uri=pr_work.db_uri) as session:
        rows = session.exec(select(FactoryPullRequestRow)).all()
    assert [(row.repo, row.number, row.work_item_id, row.session_id) for row in rows] == [
        ("acme/alpha", 2, pr_work.item_id, "build"),
    ]
    assert pr_work.links() == {("acme/alpha", 2): ("build", "draft", "branch")}


@pytest.mark.parametrize("owner", ["owner", "other-owner"])
def test_polling_an_id_the_owner_holds_no_item_under_contacts_no_provider(pr_work, owner):
    pr_work.pull(repo="alpha", number=2, opened=3)
    work_item_id = new_work_item_id() if owner == "owner" else pr_work.item_id
    pr_worker._poll_item(db_uri=pr_work.db_uri, owner=owner, work_item_id=work_item_id, stop=threading.Event())
    assert not pr_work.calls
    assert pr_work.links() == {}


@pytest.mark.parametrize("context", ["wrong-owner", "signed-out", "other-store", "organization"])
def test_poll_contacts_no_provider_for_another_owner_or_store(pr_work, monkeypatch, tmp_path, context):
    w = pr_work
    w.pull(repo="alpha", number=1, opened=3)
    db_uri = w.db_uri
    if context == "wrong-owner":
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "other-owner")
    elif context == "signed-out":
        monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR)
    elif context == "other-store":
        db_uri = f"sqlite:///{tmp_path / 'another.db'}"
    else:
        monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
        get_app_settings.cache_clear()
    poll_prs_once(db_uri=db_uri)
    assert not w.calls
    # The check reads the item as the desktop does; org mode refuses a read with no caller.
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    assert w.links() == {}
    assert not (tmp_path / "another.db").exists()


@pytest.mark.parametrize("polled", [True, False])
def test_a_pass_fills_in_source_titles_after_the_prs_even_when_the_prs_fail(pr_work, monkeypatch, polled):
    ran = []

    def poll(*, db_uri, stop):
        ran.append("prs")
        if not polled:
            raise OSError("no store")

    monkeypatch.setattr(pr_worker, "poll_prs_once", poll)
    monkeypatch.setattr(pr_worker, "fill_source_titles_once", lambda *, db_uri, owner, stop: ran.append(owner))
    with nullcontext() if polled else pytest.raises(OSError):
        pr_worker._follow_once(db_uri=pr_work.db_uri, stop=threading.Event())
    assert ran == ["prs", "owner"]


async def test_worker_polls_at_startup_and_retries_on_the_ten_minute_schedule(monkeypatch):
    polls, waits = [], []
    times = iter([0, 17, 600, 612])
    clock = SimpleNamespace(time=lambda: next(times))

    def poll(*, db_uri, stop):
        assert not stop.is_set()
        polls.append(db_uri)
        if len(polls) == 1:
            raise OSError("store temporarily unavailable")

    async def wait(seconds):
        waits.append(seconds)
        if len(waits) == 2:
            raise asyncio.CancelledError

    monkeypatch.setattr(pr_worker, "poll_prs_once", poll)
    monkeypatch.setattr(pr_worker, "asyncio", SimpleNamespace(
        get_running_loop=lambda: clock, create_task=asyncio.create_task, to_thread=asyncio.to_thread,
        shield=asyncio.shield, CancelledError=asyncio.CancelledError, sleep=wait,
    ))
    with pytest.raises(asyncio.CancelledError):
        await pr_worker.follow_work_item_prs(db_uri="fixture")
    assert polls == ["fixture", "fixture"]
    assert waits == [583, 588]
