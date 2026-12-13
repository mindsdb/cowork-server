"""Close inspects and removes only this work item's real local Git branches and folders."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.coding.project_models import RepositoryResource
from cowork.coding.workspace import WorkspaceError
from cowork.factory import work_item_cleanup as cleanup, worktrees
from cowork.factory.models import FactoryBranchWorktree, FactoryWorkItemRepositoryRow, FactoryWorktree
from cowork.factory.work_item_branch import checkout_identity
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, record_branch
from cowork.factory.worktree_roots import legacy_root, prepare_managed_root
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_work_item_branch import Repository, api, git  # noqa: F401 (shared endpoint fixture)


@pytest.fixture
def make_item(tmp_path, factory_home, factory_work_item_project, add_work_item_project_resources, monkeypatch):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")

    def make(*names):
        repos = {name: Repository(tmp_path, name) for name in names}
        for name, repo in repos.items():
            add_work_item_project_resources(RepositoryResource(
                id=name, name=name, source_url=f"https://github.com/example/{name}", local_path=str(repo.checkout),
                default_branch="staging",
            ))
        item = create_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project,
                                item=WorkItemCreate(title="Close with checks"))
        for repo in repos.values():
            git(repo.checkout, "branch", "--no-track", "factory-test", "staging")
        record_branch(db_uri=factory_home.db_uri, owner_user_id="owner", work_item_id=item.id, branch="factory-test",
                      created={name: datetime.now(UTC) for name in repos},
                      checkout_receipts={name: checkout_identity(repo.checkout / ".git") for name, repo in repos.items()})
        args = {"db_uri": factory_home.db_uri, "owner": "owner", "work_item_id": item.id}
        return args, repos

    return make


def make_folder(args, repo, *, branch="factory-test", holder=None):
    root = legacy_root()
    prepare_managed_root(root)
    key = "bw_" + uuid4().hex + uuid4().hex
    folder = root / "workspaces" / key / repo.name
    worktrees._private_folders(root, "workspaces", key)
    git(repo.checkout, "worktree", "add", "--", str(folder), branch)
    worktrees._private_folders(root, "workspaces", key, repo.name)
    with write_transaction(db_uri=args["db_uri"]) as db:
        row = FactoryWorktree(
            public_id="wt_" + uuid4().hex, owner_user_id=args["owner"], session_id=key,
            work_item_id=args["work_item_id"], position=0, kind="worktree", resource_id=repo.name,
            source_path=str(repo.checkout), path=str(folder), root_path=str(root),
            commit=git(folder, "rev-parse", "HEAD"), base_branch="staging", created_at=datetime.now(UTC),
        )
        db.add(row)
        db.flush()
        db.add(FactoryBranchWorktree(worktree_id=row.id, resource_id=repo.name, branch=branch,
                                     work_item_id=args["work_item_id"], holder_session_id=holder))
        return row.id, folder


def test_same_path_and_staged_bytes_and_moves_require_fresh_consent(make_item):
    args, repos = make_item("api")
    repo = repos["api"]
    _, folder = make_folder(args, repo)
    scratch = folder / "scratch file"
    scratch.write_bytes(b"one")
    first = cleanup.inspect_item(**args)
    assert first.files == [{"repo": "example/api", "branch": "factory-test", "path": scratch.name}]
    scratch.write_bytes(b"two")
    assert cleanup.apply_item(**args, confirmed=first).status == "changed"
    assert scratch.read_bytes() == b"two"

    git(folder, "add", "--", scratch.name)
    scratch.write_bytes(b"three")
    staged = cleanup.inspect_item(**args)
    scratch.write_bytes(b"different staged bytes")
    git(folder, "add", "--", scratch.name)
    scratch.write_bytes(b"three")
    assert cleanup.apply_item(**args, confirmed=staged).status == "changed"
    assert folder.exists()
    fresh = cleanup.inspect_item(**args)
    assert cleanup.apply_item(**args, confirmed=fresh).status == "complete"
    assert not folder.exists()
    assert (repo.checkout / "notes.txt").read_text() == "the user's own edit\n"


def test_new_unpushed_tip_after_holder_release_needs_consent_and_remote_survives(make_item):
    args, repos = make_item("api")
    repo = repos["api"]
    row_id, folder = make_folder(args, repo, holder="build")
    before = cleanup.inspect_item(**args)
    assert before.unavailable == [] and before.branches == []
    assert cleanup.apply_item(**args, confirmed=before).status == "held"
    git(folder, "commit", "--allow-empty", "-m", "local only")
    assert not git(folder, "for-each-ref", "--format=%(upstream)", "refs/heads/factory-test")
    with write_transaction(db_uri=args["db_uri"]) as db:
        db.get(FactoryBranchWorktree, row_id).holder_session_id = None
    changed = cleanup.apply_item(**args, confirmed=before)
    assert changed.status == "changed" and changed.remaining == before
    assert cleanup.inspect_item(**args).branches == [{"repo": "example/api", "branch": "factory-test"}]

    git(folder, "push", "-q", "origin", "HEAD:refs/heads/factory-test")
    published = git(repo.remote, "rev-parse", "refs/heads/factory-test")
    saved = cleanup.inspect_item(**args)
    assert saved.branches == []
    assert cleanup.apply_item(**args, confirmed=saved).status == "complete"
    assert git(repo.remote, "rev-parse", "refs/heads/factory-test") == published
    assert not git(repo.checkout, "branch", "--list", "factory-test")
    # A later close and a redelivered cleanup must both leave the user's reuse of this name alone.
    git(repo.checkout, "branch", "factory-test", "main")
    assert cleanup.inspect_item(**args).targets == []
    assert cleanup.apply_item(**args, confirmed=saved).status == "complete"
    assert git(repo.checkout, "rev-parse", "factory-test") == git(repo.checkout, "rev-parse", "main")


def test_partial_multi_repo_cleanup_rechecks_tip_after_interrupt(make_item, monkeypatch):
    args, repos = make_item("api", "web")
    for repo in repos.values():
        make_folder(args, repo)
    confirmed = cleanup.inspect_item(**args)
    remove = cleanup._retire_folder
    calls = []
    def interrupt(**kwargs):
        calls.append(kwargs["location"].key)
        if len(calls) == 2:
            raise WorkspaceError("Simulated unavailable volume")
        return remove(**kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(cleanup, "_retire_folder", interrupt)
        partial = cleanup.apply_item(**args, confirmed=confirmed)
    assert partial.status == "unavailable"
    assert [t.resource_id for t in partial.remaining.targets] == ["web"]
    assert not git(repos["api"].checkout, "branch", "--list", "factory-test")
    assert git(repos["web"].checkout, "branch", "--list", "factory-test")

    # Simulate sidecar restart from the saved grant. A new edit in the second folder is not covered.
    resumed = cleanup.CleanupInventory.model_validate_json(partial.remaining.model_dump_json())
    remaining = resumed.targets[0]
    with read_transaction(db_uri=args["db_uri"]) as db:
        row = db.exec(select(FactoryWorktree).where(FactoryWorktree.public_id == remaining.worktree_id)).one()
        folder = Path(row.path)
    (folder / "after restart").write_text("keep me")
    assert cleanup.apply_item(**args, confirmed=resumed).status == "changed"
    assert (folder / "after restart").read_text() == "keep me"
    assert cleanup.apply_item(**args, confirmed=cleanup.inspect_item(**args)).status == "complete"


def test_foreign_checkout_and_unavailable_remote_do_not_qualify_as_clean(make_item, tmp_path):
    args, repos = make_item("api")
    repo = repos["api"]
    saved = cleanup.inspect_item(**args)
    foreign = tmp_path / "my working folder"
    git(repo.checkout, "worktree", "add", "--", str(foreign), "factory-test")
    assert cleanup.inspect_item(**args).unavailable
    assert cleanup.apply_item(**args, confirmed=saved).status == "unavailable"
    assert git(foreign, "branch", "--show-current") == "factory-test"
    git(foreign, "switch", "--detach")
    git(repo.checkout, "remote", "set-url", "origin", str(tmp_path / "absent"))
    assert cleanup.inspect_item(**args).unavailable
    assert cleanup.apply_item(**args, confirmed=saved).status == "unavailable"
    assert git(repo.checkout, "branch", "--list", "factory-test")


def test_cleanup_includes_only_proven_part_branches(make_item):
    args, repos = make_item("api")
    repo = repos["api"]
    git(repo.checkout, "branch", "factory-test-a", "factory-test")
    make_folder(args, repo, branch="factory-test-a")
    git(repo.checkout, "branch", "factory-test-b", "factory-test")
    inventory = cleanup.inspect_item(**args)
    assert {target.branch for target in inventory.targets} == {"factory-test", "factory-test-a"}
    assert cleanup.apply_item(**args, confirmed=inventory).status == "complete"
    assert not git(repo.checkout, "branch", "--list", "factory-test-a")
    assert git(repo.checkout, "branch", "--list", "factory-test-b")


def test_edit_at_actual_move_boundary_is_restored_for_fresh_consent(make_item, monkeypatch):
    args, repos = make_item("api")
    _, folder = make_folder(args, repos["api"])
    scratch = folder / "scratch"
    scratch.write_bytes(b"confirmed")
    consent = cleanup.inspect_item(**args)
    move = cleanup.dir_rename_exclusively

    def edit_before_move(source, name, dest, new_name):
        if source.path / name == folder:
            scratch.write_bytes(b"written during removal")
        return move(source, name, dest, new_name)

    with monkeypatch.context() as patch:
        patch.setattr(cleanup, "dir_rename_exclusively", edit_before_move)
        assert cleanup.apply_item(**args, confirmed=consent).status == "changed"
    assert scratch.read_bytes() == b"written during removal"
    assert git(folder, "branch", "--show-current") == "factory-test"
    assert cleanup.apply_item(**args, confirmed=cleanup.inspect_item(**args)).status == "complete"


def test_replacement_at_move_boundary_is_preserved(make_item, monkeypatch):
    args, repos = make_item("api")
    _, folder = make_folder(args, repos["api"])
    saved = cleanup.inspect_item(**args)
    moved = folder.with_name("old-folder")
    rename = cleanup.dir_rename_exclusively

    def replace_before_move(source, name, dest, new_name):
        if source.path / name == folder:
            folder.rename(moved)
            folder.mkdir(mode=0o700)
            (folder / "personal").write_text("leave this alone")
        return rename(source, name, dest, new_name)

    monkeypatch.setattr(cleanup, "dir_rename_exclusively", replace_before_move)
    assert cleanup.apply_item(**args, confirmed=saved).status == "unavailable"
    assert (folder / "personal").read_text() == "leave this alone"
    assert (moved / ".git").is_file()


def test_git_ignored_contents_survive_a_clean_close_and_folder_record_crash(make_item, monkeypatch):
    args, repos = make_item("api")
    expected_id, folder = make_folder(args, repos["api"])
    git(folder, "config", "core.excludesFile", str(folder.parent / "ignore"))
    (folder.parent / "ignore").write_text("cache/\n*.secret\n")
    cached = folder / "cache" / "nested"
    cached.mkdir(parents=True)
    (cached / "payload").write_bytes(b"keep cache")
    tracked_parent = folder / "deep"
    tracked_parent.mkdir()
    (tracked_parent / "local.secret").write_text("private setting")
    (tracked_parent / "tracked").touch()
    git(folder, "add", "deep/tracked")
    git(folder, "commit", "-m", "tracked neighbor")
    git(folder, "push", "origin", "HEAD:factory-test")
    authorized = cleanup.inspect_item(**args)
    assert authorized.files == [] and authorized.branches == [] and not authorized.unavailable

    def crash(*, db_uri, row_id, owner_user_id, work_item_id):
        assert (db_uri, row_id, owner_user_id, work_item_id) == (args["db_uri"], expected_id, args["owner"], args["work_item_id"])
        raise WorkspaceError("interrupted before SQLite recorded folder removal")
    with monkeypatch.context() as patch:
        patch.setattr(worktrees, "_mark_removed", crash)
        first = cleanup.apply_item(**args, confirmed=authorized)
    assert first.status == "unavailable" and not folder.exists()
    retained = legacy_root() / "retained-ignored"
    assert next(retained.glob("*/*/cache/nested/payload")).read_bytes() == b"keep cache"
    assert next(retained.glob("*/*/deep/local.secret")).read_text() == "private setting"
    fresh = cleanup.inspect_item(**args)
    assert not fresh.unavailable and fresh.files == []
    assert cleanup.apply_item(**args, confirmed=fresh).status == "complete"
    assert not git(repos["api"].checkout, "branch", "--list", "factory-test")


def test_reopened_start_rechecks_freed_name_and_keeps_user_replacement(api):
    repo = api.repository("api")
    item_id = api.work_item()
    started = api.create(item_id)
    assert started.status_code == 200, started.text
    name = started.json()["branch"]
    args = {"db_uri": api.db_uri, "owner": "owner", "work_item_id": item_id}
    assert cleanup.apply_item(**args, confirmed=cleanup.inspect_item(**args)).status == "complete"
    assert api.check(item_id).json()["repositories"][0]["state"] == "free"
    git(repo.checkout, "branch", "--no-track", name, "staging")
    assert api.check(item_id).json()["repositories"][0]["state"] == "taken"
    assert api.create(item_id).status_code == 409
    git(repo.checkout, "branch", "-d", name)
    old = api.item(item_id).repositories[0].branch_created_at
    restarted = api.create(item_id)
    assert restarted.status_code == 200, restarted.text
    assert api.item(item_id).repositories[0].branch_created_at == old
    assert cleanup.inspect_item(**args).targets[0].branch == name

def test_branch_only_receipt_refuses_another_clone_even_at_the_same_path(make_item):
    args, repos = make_item("api")
    repo = repos["api"]
    authorized = cleanup.inspect_item(**args)
    saved = repo.checkout.with_name("original")
    repo.checkout.rename(saved)
    git(saved.parent, "clone", "-q", str(repo.remote), str(repo.checkout))
    git(repo.checkout, "branch", "--no-track", "factory-test", "origin/staging")
    assert cleanup.inspect_item(**args).unavailable
    assert cleanup.apply_item(**args, confirmed=authorized).status == "unavailable"
    assert git(repo.checkout, "branch", "--list", "factory-test")
    assert git(saved, "branch", "--list", "factory-test")


def test_upgrade_branch_only_without_saved_checkout_keeps_ambiguous_local_ref(make_item):
    args, repos = make_item("api")
    repo = repos["api"]
    with write_transaction(db_uri=args["db_uri"]) as db:
        db.exec(select(FactoryWorkItemRepositoryRow).where(
            FactoryWorkItemRepositoryRow.work_item_id == args["work_item_id"],
        )).one().branch_checkout = None
    inventory = cleanup.inspect_item(**args)
    assert "Rename the local branch" in inventory.unavailable[0]
    assert cleanup.apply_item(**args, confirmed=inventory).status == "unavailable"
    git(repo.checkout, "branch", "-m", "factory-test", "keep-this-branch")
    assert cleanup.inspect_item(**args).targets == []
    assert cleanup.apply_item(**args, confirmed=cleanup.CleanupInventory()).status == "complete"
    assert git(repo.checkout, "branch", "--list", "keep-this-branch")


def test_remote_rewind_requires_consent_even_if_branch_and_first_warning_look_identical(make_item):
    args, repos = make_item("api")
    repo = repos["api"]
    base = git(repo.checkout, "rev-parse", "factory-test")
    tree = git(repo.checkout, "rev-parse", "factory-test^{tree}")
    middle = git(repo.checkout, "commit-tree", tree, "-p", base, "-m", "first")
    tip = git(repo.checkout, "commit-tree", tree, "-p", middle, "-m", "second")
    git(repo.checkout, "update-ref", "refs/heads/factory-test", tip, base)
    git(repo.checkout, "push", "origin", middle + ":refs/heads/factory-test")
    authorized = cleanup.inspect_item(**args)
    git(repo.checkout, "push", "--force", "origin", base + ":refs/heads/factory-test")
    current = cleanup.inspect_item(**args)
    assert current.branches == authorized.branches != []
    assert current.targets[0].tip == authorized.targets[0].tip
    assert cleanup.apply_item(**args, confirmed=authorized).status == "changed"
    assert git(repo.checkout, "rev-parse", "factory-test") == tip

def test_dirty_paths_in_main_and_part_are_distinguished(make_item):
    args, repos = make_item("api")
    repo = repos["api"]
    git(repo.checkout, "branch", "factory-test-a", "factory-test")
    for branch in ("factory-test", "factory-test-a"):
        _, folder = make_folder(args, repo, branch=branch)
        (folder / "README.md").write_text(branch)
    assert cleanup.inspect_item(**args).files == [
        {"repo": "example/api", "branch": branch, "path": "README.md"} for branch in ("factory-test", "factory-test-a")
    ]


@pytest.mark.parametrize("recreated", [True, False])
def test_reopen_recovers_staging_after_process_exit_and_never_overwrites_a_new_folder(make_item, monkeypatch, recreated):
    args, repos = make_item("api")
    repo = repos["api"]
    _, folder = make_folder(args, repo)
    (folder / "unfinished").write_text("original")
    consent = cleanup.inspect_item(**args)

    def killed(**kwargs):
        raise SystemExit("interrupted after Git registration moved")
    with monkeypatch.context() as patch:
        patch.setattr(cleanup, "_keep_ignored", killed)
        with pytest.raises(SystemExit):
            cleanup.apply_item(**args, confirmed=consent)
    assert not folder.exists()
    if recreated:
        folder.mkdir(mode=0o700)
        (folder / "replacement").write_text("keep this too")
        with pytest.raises(cleanup.RestoreRefused, match="both folders were kept"):
            cleanup.restore_item(**args, confirmed=consent)
        assert (folder / "replacement").read_text() == "keep this too"
        folder.rename(folder.with_name("recreated"))
    cleanup.restore_item(**args, confirmed=consent)
    assert (folder / "unfinished").read_text() == "original"
    assert git(folder, "branch", "--show-current") == "factory-test"
    assert cleanup.inspect_item(**args) == consent

def test_an_untracked_nested_repository_with_its_own_history_is_left_in_place(make_item):
    args, repos = make_item("api")
    _, folder = make_folder(args, repos["api"])
    nested = folder / "local-lib"
    git(folder, "init", "-q", "-b", "main", str(nested))
    git(nested, "commit", "--allow-empty", "-m", "only copy")
    tip = git(nested, "rev-parse", "HEAD")
    inventory = cleanup.inspect_item(**args)
    assert inventory.unavailable and "nested repository" in inventory.unavailable[0]
    assert cleanup.apply_item(**args, confirmed=inventory).status == "unavailable"
    assert git(nested, "rev-parse", "HEAD") == tip

def test_open_file_changed_during_ignored_relocation_is_kept_for_fresh_consent(make_item, monkeypatch):
    args, repos = make_item("api")
    _, folder = make_folder(args, repos["api"])
    git(folder, "config", "core.excludesFile", str(folder.parent / "ignore"))
    (folder.parent / "ignore").write_text("cache/\n")
    cache = folder / "cache"
    cache.mkdir()
    (cache / "saved").write_text("preserve")
    edited = folder / "unfinished"
    edited.write_text("confirmed")
    consent = cleanup.inspect_item(**args)
    move_ignored = cleanup._keep_ignored
    with edited.open("r+b", buffering=0) as writer:
        def change_while_staged(**kwargs):
            move_ignored(**kwargs)
            writer.write(b"written through the existing handle")
        with monkeypatch.context() as patch:
            patch.setattr(cleanup, "_keep_ignored", change_while_staged)
            assert cleanup.apply_item(**args, confirmed=consent).status == "changed"
    assert edited.read_text() == "written through the existing handle"
    assert next((legacy_root() / "retained-ignored").glob("*/*/cache/saved")).read_text() == "preserve"
    assert git(folder, "branch", "--show-current") == "factory-test"
    assert cleanup.apply_item(**args, confirmed=cleanup.inspect_item(**args)).status == "complete"


def test_removal_timestamp_is_scoped_to_the_owner_and_item(make_item):
    args, repos = make_item("api")
    row_id, _ = make_folder(args, repos["api"])
    scope = dict(db_uri=args["db_uri"], row_id=row_id, owner_user_id=args["owner"], work_item_id=args["work_item_id"])
    for different in ({"owner_user_id": "someone else"}, {"work_item_id": None}, {"work_item_id": str(uuid4())}):
        worktrees._mark_removed(**(scope | different))
    with read_transaction(db_uri=args["db_uri"]) as db:
        assert db.get(FactoryWorktree, row_id).removed_at is None
    worktrees._mark_removed(**scope)
    with read_transaction(db_uri=args["db_uri"]) as db:
        first = db.get(FactoryWorktree, row_id).removed_at
    worktrees._mark_removed(**scope)
    with read_transaction(db_uri=args["db_uri"]) as db:
        assert first is not None and db.get(FactoryWorktree, row_id).removed_at == first
