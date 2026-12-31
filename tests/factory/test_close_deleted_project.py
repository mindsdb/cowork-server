"""Close and Drop clear a work item whose project was deleted, against real clones and worktrees."""

from __future__ import annotations

import os
import shutil
from uuid import UUID

import pytest
from sqlmodel import Session, delete

from cowork.db import session as db_session
from cowork.factory import work_item_cleanup as cleanup
from cowork.factory.lifecycle_contracts import Confirmation, LifecycleResult, LocalBranch, LocalFile, MissingCheckout
from cowork.factory.models import FactoryBranchWorktree, FactoryWorkItemRepositoryRow, FactoryWorkItemRow, FactoryWorktree
from cowork.factory.work_item_lifecycle import transition, undo_group
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.project import Project
from cowork.models.project_repository import ProjectRepository
from tests.factory.test_work_item_branch import git, local_branches, snapshot
from tests.factory.test_work_item_cleanup import (  # noqa: F401 (shared fixtures)
    commit_locally, make_folder, make_item, no_ls_remote_retry_pause, ownership,
)
from tests.factory.test_work_item_lifecycle import running, sweep_after_the_toast


@pytest.fixture
def delete_project(factory_home, factory_work_item_project):
    def run() -> None:
        with Session(db_session.get_engine(factory_home.db_uri)) as session:
            session.exec(delete(ProjectRepository))
            session.exec(delete(Project).where(Project.id == UUID(factory_work_item_project)))
            session.commit()

    return run


def ask(args, action: str = "drop", **choice) -> LifecycleResult:
    return transition(db_uri=args["db_uri"], owner="owner", ids=[args["work_item_id"]], action=action,
                      choice=Confirmation(**choice))


def confirm(args, review: LifecycleResult, action: str = "drop", **choice) -> LifecycleResult:
    assert review.needs_confirm and review.confirmation_token
    return ask(args, action, confirm=True, confirmation_token=review.confirmation_token, **choice)


def settled(args):
    """The work item once the background removal ran, after the close's Undo toast."""
    sweep_after_the_toast(args["db_uri"])
    return get_work_item(db_uri=args["db_uri"], owner_user_id="owner", work_item_id=args["work_item_id"])


def missing(args, name: str, path, folder) -> MissingCheckout:
    return MissingCheckout(work_item_id=args["work_item_id"], repo=f"example/{name}", branch="factory-test",
                           path=path and str(path), folder=folder and str(folder))


def retry_only(review: LifecycleResult) -> str:
    """The one problem of a check the user can only retry."""
    assert review.needs_confirm and review.confirmation_token is None
    (problem,) = review.unavailable
    return problem.reason


@pytest.mark.parametrize(("action", "state"), [("drop", "dropped"), ("done", "done")])
def test_a_deleted_projects_work_item_clears_with_its_clone_on_disk(make_item, delete_project, action, state):  # noqa: F811
    args, repos = make_item("api")
    repo = repos["api"]
    row_id, folder = make_folder(args, repo)
    commit_locally(repo.checkout)
    git(folder, "reset", "-q", "--hard")
    (folder / "draft.txt").write_text("an uncommitted file\n")
    running(args["db_uri"], args["work_item_id"])
    users_own, branches = snapshot(repo.checkout), local_branches(repo.checkout)
    delete_project()

    review = ask(args, action)
    assert review.unavailable == [] and review.missing_checkouts == []
    assert review.uncommitted_files == [LocalFile(work_item_id=args["work_item_id"], repo="example/api",
                                                  branch="factory-test", path="draft.txt")]
    assert review.unpushed_branches == [LocalBranch(work_item_id=args["work_item_id"], repo="example/api",
                                                    branch="factory-test", commits=1)]
    # Nothing goes until the user confirms.
    assert settled(args).state == "in_progress"
    assert (folder / "draft.txt").is_file()

    confirm(args, review, action, keep_branches=False)
    item = settled(args)
    assert (item.state, item.pending_close) == (state, None)
    assert not folder.exists()
    with read_transaction(db_uri=args["db_uri"]) as db:
        assert db.get(FactoryWorktree, row_id).removed_at is not None
    # The clone keeps its own edit, its HEAD and every branch but the one Factory made.
    assert snapshot(repo.checkout) == users_own
    assert local_branches(repo.checkout) == [name for name in branches if name != "factory-test"]


@pytest.mark.parametrize(("action", "state"), [("drop", "dropped"), ("done", "done")])
def test_a_deleted_projects_work_item_clears_after_one_confirmation_with_its_clone_gone(
    make_item, delete_project, action, state,  # noqa: F811
):
    args, repos = make_item("api")
    repo = repos["api"]
    row_id, folder = make_folder(args, repo)
    (folder / "draft.txt").write_text("an uncommitted file\n")
    running(args["db_uri"], args["work_item_id"])
    delete_project()
    shutil.rmtree(repo.checkout)

    review = ask(args, action)
    assert review.missing_checkouts == [missing(args, "api", repo.checkout, folder)]
    assert review.unavailable == [] and not review.closed and not review.dropped
    assert get_work_item(db_uri=args["db_uri"], owner_user_id="owner",
                         work_item_id=args["work_item_id"]).state == "in_progress"

    confirm(args, review, action)
    item = settled(args)
    assert (item.state, item.pending_close) == (state, None)
    assert (folder / "draft.txt").read_text() == "an uncommitted file\n"
    retired_at, retired_tip, intervals = ownership(args)
    assert retired_at is not None and retired_tip is None and intervals["factory-test"][-1][1] is not None
    with read_transaction(db_uri=args["db_uri"]) as db:
        assert db.get(FactoryBranchWorktree, row_id).branch_retired_at is not None
    assert cleanup.inspect_item(**args).targets == []


def test_one_clone_is_checked_and_cleaned_while_the_missing_one_is_named(make_item, delete_project, tmp_path):  # noqa: F811
    args, repos = make_item("api", "web")
    _, api_folder = make_folder(args, repos["api"])
    _, web_folder = make_folder(args, repos["web"])
    (api_folder / "draft.txt").write_text("an uncommitted file\n")
    running(args["db_uri"], args["work_item_id"])
    delete_project()
    moved = tmp_path / "moved-web"
    repos["web"].checkout.rename(moved)

    review = ask(args)
    assert [(file.repo, file.path) for file in review.uncommitted_files] == [("example/api", "draft.txt")]
    assert review.missing_checkouts == [missing(args, "web", repos["web"].checkout, web_folder)]
    confirm(args, review)
    assert settled(args).pending_close is None
    assert not api_folder.exists() and web_folder.is_dir()
    assert "factory-test" not in local_branches(repos["api"].checkout)
    assert "factory-test" in local_branches(moved)


def test_a_clone_replaced_at_the_same_path_is_left_alone_and_only_retries(make_item, delete_project, tmp_path):  # noqa: F811
    args, repos = make_item("api")
    repo = repos["api"]
    _, folder = make_folder(args, repo)
    running(args["db_uri"], args["work_item_id"])
    delete_project()
    # The old clone stays beside the new one, so the new store can't take over its inode.
    repo.checkout.rename(tmp_path / "old-api")
    git(tmp_path, "clone", "-q", str(repo.remote), str(repo.checkout))
    git(repo.checkout, "branch", "factory-test", "origin/staging")

    review = ask(args)
    assert retry_only(review) == (f"example/api (factory-test): A different Git checkout is now at {repo.checkout}. "
                                  "Restore the original checkout and retry.")
    assert review.missing_checkouts == []
    assert retry_only(ask(args, confirm=True, confirmation_token="guessed"))
    assert settled(args).state == "in_progress"
    assert folder.is_dir() and "factory-test" in local_branches(repo.checkout)


@pytest.mark.parametrize("gone", [True, False], ids=["checkout-gone", "checkout-there"])
def test_a_project_that_still_exists_answers_a_missing_checkout_with_retry_only(make_item, gone):  # noqa: F811
    args, repos = make_item("api")
    repo = repos["api"]
    _, folder = make_folder(args, repo)
    (folder / "draft.txt").write_text("an uncommitted file\n")
    running(args["db_uri"], args["work_item_id"])
    if gone:
        shutil.rmtree(repo.checkout)
    review = ask(args)
    assert review.missing_checkouts == []
    if gone:
        assert retry_only(review)
    else:
        assert review.unavailable == [] and review.confirmation_token
    assert folder.is_dir()


def test_a_missing_checkout_beside_another_problem_only_retries(make_item, delete_project, tmp_path):  # noqa: F811
    args, repos = make_item("api", "web")
    for repo in repos.values():
        make_folder(args, repo)
    running(args["db_uri"], args["work_item_id"])
    delete_project()
    shutil.rmtree(repos["web"].checkout)
    repos["api"].checkout.rename(tmp_path / "old-api")
    git(tmp_path, "clone", "-q", str(repos["api"].remote), str(repos["api"].checkout))
    review = ask(args)
    assert "example/api" in retry_only(review)
    assert [each.repo for each in review.missing_checkouts] == ["example/web"]


def test_a_clone_with_no_recorded_identity_is_named_and_left_alone(make_item, delete_project):  # noqa: F811
    args, repos = make_item("api")
    repo = repos["api"]
    _, folder = make_folder(args, repo)
    running(args["db_uri"], args["work_item_id"])
    with write_transaction(db_uri=args["db_uri"]) as db:
        db.get(FactoryWorkItemRepositoryRow, (args["work_item_id"], 0)).branch_checkout = None
    delete_project()
    review = ask(args)
    assert review.missing_checkouts == [missing(args, "api", repo.checkout, folder)]
    confirm(args, review)
    assert settled(args).pending_close is None
    assert folder.is_dir() and "factory-test" in local_branches(repo.checkout)


def test_a_branch_no_worktree_record_names_is_missing_with_no_path(make_item, delete_project):  # noqa: F811
    args, repos = make_item("api")
    running(args["db_uri"], args["work_item_id"])
    delete_project()
    review = ask(args)
    assert review.missing_checkouts == [missing(args, "api", None, None)]
    confirm(args, review)
    assert settled(args).pending_close is None
    assert "factory-test" in local_branches(repos["api"].checkout)


def test_a_branch_with_no_folder_finds_its_clone_through_a_readers_worktree(make_item, delete_project):  # noqa: F811
    args, repos = make_item("api")
    repo = repos["api"]
    row_id, folder = make_folder(args, repo)
    with write_transaction(db_uri=args["db_uri"]) as db:
        # A reader's worktree has a row of its own and holds no branch.
        db.delete(db.get(FactoryBranchWorktree, row_id))
    git(repo.checkout, "worktree", "remove", "--force", str(folder))
    running(args["db_uri"], args["work_item_id"])
    delete_project()
    dropped = ask(args)
    assert dropped.dropped and dropped.missing_checkouts == []
    assert settled(args).pending_close is None
    assert "factory-test" not in local_branches(repo.checkout)


def test_a_branchs_own_worktree_record_names_its_clone_before_a_newer_readers(make_item, delete_project, tmp_path):  # noqa: F811
    args, repos = make_item("api")
    row_id, folder = make_folder(args, repos["api"])
    with write_transaction(db_uri=args["db_uri"]) as db:
        own = db.get(FactoryWorktree, row_id)
        db.add(FactoryWorktree(
            public_id="wt_" + "0" * 32, owner_user_id="owner", session_id="review", work_item_id=args["work_item_id"], position=0,
            kind="worktree", resource_id="api", source_path=str(tmp_path / "elsewhere"), path=str(tmp_path / "reader"),
            commit=own.commit, created_at=own.created_at,
        ))
    running(args["db_uri"], args["work_item_id"])
    delete_project()
    assert ask(args).dropped
    assert settled(args).pending_close is None and not folder.exists()


def test_a_path_left_with_no_repository_reads_as_a_missing_checkout(make_item, delete_project):  # noqa: F811
    args, repos = make_item("api")
    repo = repos["api"]
    _, folder = make_folder(args, repo)
    running(args["db_uri"], args["work_item_id"])
    delete_project()
    shutil.rmtree(repo.checkout / ".git")
    review = ask(args)
    assert review.missing_checkouts == [missing(args, "api", repo.checkout, folder)]
    confirm(args, review)
    assert settled(args).pending_close is None
    assert (repo.checkout / "notes.txt").is_file()


def test_a_project_the_store_cannot_call_deleted_only_retries(make_item):  # noqa: F811
    args, repos = make_item("api")
    make_folder(args, repos["api"])
    running(args["db_uri"], args["work_item_id"])
    with write_transaction(db_uri=args["db_uri"]) as db:
        db.get(FactoryWorkItemRow, args["work_item_id"]).project_id = "not-a-project-id"
    review = ask(args)
    assert retry_only(review) and review.missing_checkouts == []


def test_another_owners_worktree_record_never_names_the_clone(make_item, delete_project):  # noqa: F811
    args, repos = make_item("api")
    row_id, _ = make_folder(args, repos["api"])
    with write_transaction(db_uri=args["db_uri"]) as db:
        db.delete(db.get(FactoryBranchWorktree, row_id))
        db.get(FactoryWorktree, row_id).owner_user_id = "another"
    running(args["db_uri"], args["work_item_id"])
    delete_project()
    assert ask(args).missing_checkouts == [missing(args, "api", None, None)]


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs a folder its owner can't read")
def test_a_path_that_cannot_be_read_is_a_problem_to_retry_never_a_missing_checkout(make_item, delete_project):  # noqa: F811
    args, repos = make_item("api")
    repo = repos["api"]
    make_folder(args, repo)
    running(args["db_uri"], args["work_item_id"])
    delete_project()
    repo.checkout.chmod(0)
    try:
        review = ask(args)
    finally:
        repo.checkout.chmod(0o755)
    assert retry_only(review)
    assert review.missing_checkouts == []


def test_a_clone_that_returns_before_the_cleanup_asks_again(make_item, delete_project, tmp_path):  # noqa: F811
    args, repos = make_item("api")
    repo = repos["api"]
    _, folder = make_folder(args, repo)
    (folder / "draft.txt").write_text("an uncommitted file\n")
    running(args["db_uri"], args["work_item_id"])
    delete_project()
    away = tmp_path / "unplugged"
    repo.checkout.rename(away)
    confirm(args, ask(args))
    away.rename(repo.checkout)

    item = settled(args)
    assert (item.state, item.pending_close) == ("dropped", "cleanup")
    assert (folder / "draft.txt").is_file() and "factory-test" in local_branches(repo.checkout)
    review = ask(args)
    assert [file.path for file in review.uncommitted_files] == ["draft.txt"] and review.missing_checkouts == []


def test_undo_brings_back_a_work_item_dropped_with_its_clone_gone(make_item, delete_project):  # noqa: F811
    args, repos = make_item("api")
    _, folder = make_folder(args, repos["api"])
    running(args["db_uri"], args["work_item_id"])
    delete_project()
    shutil.rmtree(repos["api"].checkout)
    dropped = confirm(args, ask(args))
    undo_group(db_uri=args["db_uri"], owner="owner", undo_token=dropped.undo_token)
    item = settled(args)
    assert (item.state, item.pending_close) == ("in_progress", None)
    assert ownership(args)[0] is None and folder.is_dir()


def test_a_folder_the_user_removes_after_confirming_needs_no_second_confirmation(make_item, delete_project):  # noqa: F811
    args, repos = make_item("api")
    _, folder = make_folder(args, repos["api"])
    running(args["db_uri"], args["work_item_id"])
    delete_project()
    shutil.rmtree(repos["api"].checkout)
    confirm(args, ask(args))
    shutil.rmtree(folder)
    assert settled(args).pending_close is None


def test_a_confirmation_covers_only_the_missing_path_it_named(make_item, delete_project, tmp_path):  # noqa: F811
    args, repos = make_item("api")
    row_id, _ = make_folder(args, repos["api"])
    delete_project()
    shutil.rmtree(repos["api"].checkout)
    granted = cleanup.inspect_item(**args)
    with write_transaction(db_uri=args["db_uri"]) as db:
        db.get(FactoryWorktree, row_id).source_path = str(tmp_path / "elsewhere")
    assert cleanup.apply_item(**args, confirmed=granted).status == "changed"
    assert ownership(args)[0] is None


def test_a_missing_checkouts_records_stay_until_its_agent_lets_go(make_item, delete_project):  # noqa: F811
    args, repos = make_item("api")
    row_id, _ = make_folder(args, repos["api"], holder="build")
    running(args["db_uri"], args["work_item_id"])
    delete_project()
    shutil.rmtree(repos["api"].checkout)
    granted = cleanup.inspect_item(**args)
    assert cleanup.apply_item(**args, confirmed=granted).status == "held"
    assert ownership(args)[0] is None
    with write_transaction(db_uri=args["db_uri"]) as db:
        db.get(FactoryBranchWorktree, row_id).holder_session_id = None
    assert cleanup.apply_item(**args, confirmed=granted).status == "complete"
    assert ownership(args)[0] is not None


def test_the_box_names_a_folder_that_a_stopped_cleanup_put_aside(make_item, delete_project):  # noqa: F811
    args, repos = make_item("api")
    row_id, folder = make_folder(args, repos["api"])
    with read_transaction(db_uri=args["db_uri"]) as db:
        staged = cleanup._review_path(db.get(FactoryWorktree, row_id)) / "checkout"
    staged.parent.mkdir(parents=True)
    folder.rename(staged)
    running(args["db_uri"], args["work_item_id"])
    delete_project()
    shutil.rmtree(repos["api"].checkout)
    assert ask(args).missing_checkouts == [missing(args, "api", repos["api"].checkout, staged)]
