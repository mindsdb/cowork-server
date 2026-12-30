"""Close inspects and removes only this work item's real local Git branches and folders."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.coding.git_transport import split_git_command
from cowork.coding.project_models import RepositoryResource
from cowork.coding.workspace import GitRunner, WorkspaceError
from cowork.factory import checkout_threads, work_item_cleanup as cleanup, worktrees
from cowork.factory.branch_ownership import branch_generation
from cowork.factory.models import FactoryBranchWorktree, FactoryWorkItemRepositoryRow, FactoryWorktree
from cowork.factory.work_item_branch import checkout_identity
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, record_branch
from cowork.factory.worktree_roots import legacy_root, prepare_managed_root
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_work_item_branch import Repository, api, git  # noqa: F401 (shared endpoint fixture)
from tests.test_coding_check_sandbox import pretend_windows


@pytest.fixture(autouse=True)
def no_ls_remote_retry_pause(monkeypatch):
    """A remote that refuses to list its branches is asked again at once, so the tests of an unreachable remote don't
    wait out the pause. The tests of the second ask set the pause back."""
    monkeypatch.setattr(checkout_threads, "REMOTE_RETRY_PAUSE", 0)


@pytest.fixture
def make_item(tmp_path, factory_home, factory_work_item_project, add_work_item_project_resources, monkeypatch):
    # A worktree folder sits about 200 characters deep under pytest's temporary folder, and a Codex copy of a skill
    # inside it passes Windows' 260-character limit. The app's own Git runs opt into long paths there; this config
    # gives the tests' own Git runs the same, since the system config, which may set it, stays out.
    config = tmp_path / "gitconfig"
    config.write_text("[core]\n\tlongpaths = true\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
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
                      generations={name: branch_generation(repo.checkout / ".git", "factory-test") for name, repo in repos.items()},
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
                                     work_item_id=args["work_item_id"], holder_session_id=holder,
                                     branch_generation=branch_generation(repo.checkout / ".git", branch)))
        return row.id, folder


def test_confirmed_close_removes_only_its_released_codex_copies_from_the_retained_folder(
    make_item, factory_work_item_project, tmp_path, monkeypatch,
):
    from cowork.factory.lifecycle_contracts import Confirmation
    from cowork.factory.work_item_lifecycle import transition
    from cowork.factory.work_items import join_work_item
    from tests.factory.test_session_end import Store, launch
    from tests.factory.test_work_item_lifecycle import running, sweep_after_the_toast

    args, repos = make_item("api")
    db_uri, item_id = args["db_uri"], args["work_item_id"]
    running(db_uri, item_id)
    member, _ = launch(Store(db_uri, factory_work_item_project, item_id), harness="codex_tab")
    join_work_item(db_uri=db_uri, owner_user_id=args["owner"], work_item_id=item_id, session_id=member)
    # A records delete keeps the work-item membership while its record of the harness goes.
    former = str(uuid4())
    join_work_item(db_uri=db_uri, owner_user_id=args["owner"], work_item_id=item_id, session_id=former)
    from cowork.factory import work_item_lifecycle
    monkeypatch.setattr(work_item_lifecycle, "desktop_coding_root", lambda: tmp_path / "coding")
    snapshots = tmp_path / "coding" / "skill-library" / "snapshots"
    unrelated = str(uuid4())
    join_work_item(db_uri=db_uri, owner_user_id=args["owner"], work_item_id=item_id, session_id=unrelated)
    for sid, file in ((member, "bundle.json"), (former, "bundle.json"), (unrelated, "ordinary.txt")):
        (snapshots / sid).mkdir(parents=True)
        (snapshots / sid / file).write_text("private instructions")
    row_id, folder = make_folder(args, repos["api"], holder=member)
    skills = folder / ".agents" / "skills"
    owned = f"cowork-{member}-build-2"
    former_copy = f"cowork-{former}-review"
    tracked = f"cowork-{member}-build"
    unmarked = f"cowork-{member}-notes"
    remaining = {tracked, unmarked, f"cowork-{uuid4()}-build", "my-own-skill"}
    for name in {owned, former_copy, *remaining}:
        target = skills / name
        target.mkdir(parents=True)
        (target / ".gitignore").write_bytes(b"*.tmp\n" if name == unmarked else b"*\n")
        (target / "SKILL.md").write_text(name)
    references = skills / owned / "references"
    references.mkdir()
    (references / "details.md").write_text("Pinned helper reference")
    git(folder, "add", "-f", f".agents/skills/{tracked}/SKILL.md")

    request = dict(db_uri=db_uri, owner=args["owner"], ids=[item_id], action="done")
    review = transition(**request, choice=Confirmation())
    assert review.needs_confirm
    closed = transition(**request, choice=Confirmation(confirm=True, confirmation_token=review.confirmation_token))
    assert closed.closed and all((skills / name / "SKILL.md").is_file() for name in (owned, former_copy))
    with write_transaction(db_uri=db_uri) as db:
        db.get(FactoryBranchWorktree, row_id).holder_session_id = None
    sweep_after_the_toast(db_uri)

    assert not (snapshots / member).exists() and not (snapshots / former).exists()
    assert (snapshots / unrelated / "ordinary.txt").read_text() == "private instructions"
    retained = legacy_root() / "retained-worktrees" / item_id
    saved, = retained.glob("*/*/files/.agents/skills")
    assert {path.name for path in saved.iterdir()} == remaining
    assert all((saved / name / "SKILL.md").read_text() == name for name in remaining)


@pytest.mark.parametrize("operation", ["end", "release", "exit", "spawn_after_exit"])
def test_cold_codex_cleanup_removes_only_the_former_holders_copies(make_item, api, operation, monkeypatch):
    from cowork import app_secret
    from cowork.factory.contract import HOSTED_TAB_EXIT_PATH, HOSTED_TAB_PATH, LAUNCH_SEQ_HEADER, SESSION_END_PATH
    from cowork.factory.models import FactoryBranchLease
    from tests._launch_handoff import SECRET
    from tests.factory.test_session_end import Store, launch

    args, repos = make_item("api")
    store = Store(args["db_uri"], api.project_id, args["work_item_id"])
    former, seq = launch(store, harness="codex_tab")
    holder = str(uuid4())
    row_id, folder = make_folder(args, repos["api"], holder=holder)
    with write_transaction(db_uri=store.db_uri) as db:
        db.add(FactoryBranchLease(session_id=former, worktree_id=row_id, ask_id="approved", opened_seq=seq,
                                  position=0, acquired_at=datetime.now(UTC), confirmed=True))
        worktree = db.get(FactoryWorktree, row_id).public_id
    headers = {app_secret.HEADER: SECRET, LAUNCH_SEQ_HEADER: str(seq)}
    tab_path = HOSTED_TAB_PATH.format(session_id=former)
    exit_path = HOSTED_TAB_EXIT_PATH.format(session_id=former)
    spawn = dict(harness_session_id=former, pid=42, cwd=str(folder), worktree=worktree, extra_dirs=[],
                 resume_effort=None, permission_pick=None, cowork_tools="flags")
    exited = dict(quitting=False, exit_code=0, pid=42)
    skills = folder / ".agents" / "skills"
    owned, tracked, unmarked, other = (f"cowork-{sid}-{slug}" for sid, slug in (
        (former, "build"), (former, "tracked"), (former, "notes"), (holder, "build"),
    ))
    for name in (owned, tracked, unmarked, other):
        skill = skills / name
        skill.mkdir(parents=True)
        (skill / "SKILL.md").write_text(name)
        (skill / ".gitignore").write_bytes(b"logs" if name == unmarked else b"*\n")
    git(folder, "add", "-f", f".agents/skills/{tracked}/SKILL.md")
    monkeypatch.setenv("GIT_LITERAL_PATHSPECS", "1")
    if operation == "spawn_after_exit":
        # A queued exit has no registered checkout until the delayed spawn supplies it.
        assert api.http.post(exit_path, headers=headers, json=exited).status_code == 204
        assert (skills / owned / "SKILL.md").is_file()
    else:
        assert api.http.put(tab_path, headers=headers, json=spawn).status_code == 204
    for _ in range(2):
        if operation == "end":
            assert api.http.post(SESSION_END_PATH.format(session_id=former), headers=headers).status_code == 204
        elif operation == "exit":
            assert api.http.post(exit_path, headers=headers, json=exited).status_code == 204
        elif operation == "spawn_after_exit":
            assert api.http.put(tab_path, headers=headers, json=spawn).status_code == 204
        else:
            worktrees.release_worktrees(db_uri=store.db_uri, owner_user_id=args["owner"], session_id=former,
                                        expected_seq=seq)
        assert {path.name for path in skills.iterdir()} == {tracked, unmarked, other}
        with read_transaction(db_uri=store.db_uri) as db:
            assert db.get(FactoryBranchWorktree, row_id).holder_session_id == holder


@pytest.mark.parametrize("registration", ["absolute", "relative", "sibling"])
def test_cold_codex_cleanup_uses_only_the_index_registered_to_its_checkout(make_item, registration, monkeypatch):
    args, repos = make_item("api")
    source = repos["api"].checkout
    _, folder = make_folder(args, repos["api"])
    session_id = str(uuid4())
    skill = folder / ".agents" / "skills" / f"cowork-{session_id}-build"
    skill.mkdir(parents=True)
    (skill / ".gitignore").write_bytes(b"*\n")
    (skill / "SKILL.md").write_text("Keep staged instructions")
    git(folder, "add", "-f", "--", str(skill / "SKILL.md"))
    admin = Path(git(folder, "rev-parse", "--absolute-git-dir"))
    if registration == "relative":
        (admin / "gitdir").write_text(os.path.relpath(folder / ".git", admin) + "\n")
    elif registration == "sibling":
        sibling = folder.parent / "former-checkout"
        sibling.mkdir()
        (admin / "gitdir").write_text(str(sibling / ".git") + "\n")

    queries = []
    run_git = cleanup._git

    def record_query(cwd, *argv):
        if "ls-files" in argv:
            queries.append(argv)
        return run_git(cwd, *argv)

    monkeypatch.setattr(cleanup, "_git", record_query)
    with cleanup.pinned_dir(folder, nofollow_base=True) as checkout:
        if registration == "sibling":
            with pytest.raises(WorkspaceError, match="registration belongs to another checkout"):
                cleanup._remove_codex_skills(checkout, frozenset({session_id}), source=source)
            assert queries == []
        else:
            cleanup._remove_codex_skills(checkout, frozenset({session_id}), source=source)
            assert queries == [(f"--git-dir={admin}", f"--work-tree={folder}", "ls-files", "-z", "--", ":(icase).agents/skills")]
    assert (skill / "SKILL.md").read_text() == "Keep staged instructions"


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
    assert cleanup.inspect_item(**args).branches == [
        {"repo": "example/api", "branch": "factory-test", "commits": 1, "compare_error": None},
    ]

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
    api_retired = threading.Event()

    def interrupt(**kwargs):
        if kwargs["location"].key == ("web", "factory-test"):
            # The web folder fails once the api folder is gone, whichever repository's thread runs first.
            assert api_retired.wait(timeout=10)
            raise WorkspaceError("Simulated unavailable volume")
        try:
            return remove(**kwargs)
        finally:
            api_retired.set()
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
    # An unreachable remote can't prove the branch published, so it counts as unpushed and needs fresh consent.
    offline = cleanup.inspect_item(**args)
    assert not offline.unavailable and offline.branches == [
        {"repo": "example/api", "branch": "factory-test", "commits": 0, "compare_error": "remote_unreachable"},
    ]
    assert cleanup.apply_item(**args, confirmed=saved).status == "changed"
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
    retained = legacy_root() / "retained-worktrees" / args["work_item_id"]
    assert next(retained.glob("*/*/files/cache/nested/payload")).read_bytes() == b"keep cache"
    assert next(retained.glob("*/*/files/deep/local.secret")).read_text() == "private setting"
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
    assert inventory.targets[0].preserve_ref and not inventory.unavailable
    assert cleanup.apply_item(**args, confirmed=inventory).status == "complete"
    assert git(repo.checkout, "branch", "--list", "factory-test")
    assert cleanup.inspect_item(**args).targets == []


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
    assert [(b["repo"], b["branch"]) for b in current.branches] == [(b["repo"], b["branch"]) for b in authorized.branches] != []
    assert [b["commits"] for b in (*authorized.branches, *current.branches)] == [1, 2]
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

    write = cleanup.dir_atomic_write
    def killed(parent, name, **kwargs):
        if name != "retired":
            return write(parent, name, **kwargs)
        raise SystemExit("interrupted after Git registration moved")
    with monkeypatch.context() as patch:
        patch.setattr(cleanup, "dir_atomic_write", killed)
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

@pytest.mark.skipif(os.name == "nt", reason="Windows refuses to move a folder while a file in it is open, so no write follows the move")
def test_failed_final_check_restores_ignored_files_with_their_checkout(make_item, monkeypatch):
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
    write = cleanup.dir_atomic_write
    with edited.open("r+b", buffering=0) as writer:
        def change_while_staged(parent, name, **kwargs):
            write(parent, name, **kwargs)
            if name == "retired":
                writer.write(b"written through the existing handle")
        with monkeypatch.context() as patch:
            patch.setattr(cleanup, "dir_atomic_write", change_while_staged)
            assert cleanup.apply_item(**args, confirmed=consent).status == "changed"
    assert edited.read_text() == "written through the existing handle"
    assert (cache / "saved").read_text() == "preserve"
    assert git(folder, "branch", "--show-current") == "factory-test"
    assert cleanup.apply_item(**args, confirmed=cleanup.inspect_item(**args)).status == "complete"


@pytest.mark.skipif(os.name != "nt", reason="Only Windows refuses to move a folder while a file in it is open")
def test_an_open_file_keeps_its_folder_until_it_closes(make_item):
    args, repos = make_item("api")
    _, folder = make_folder(args, repos["api"])
    edited = folder / "unfinished"
    edited.write_text("confirmed")
    consent = cleanup.inspect_item(**args)
    with edited.open("r+b", buffering=0):
        assert cleanup.apply_item(**args, confirmed=consent).status == "unavailable"
    assert edited.read_text() == "confirmed" and git(folder, "branch", "--show-current") == "factory-test"
    assert cleanup.apply_item(**args, confirmed=cleanup.inspect_item(**args)).status == "complete"
    assert not folder.exists()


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


def test_nonempty_uninitialized_submodule_is_protected(make_item):
    args, repos = make_item("api")
    _, folder = make_folder(args, repos["api"])
    git(folder, "update-index", "--add", "--cacheinfo", f"160000,{git(folder, 'rev-parse', 'HEAD')},vendor/dep")
    git(folder, "commit", "-m", "record submodule")
    git(folder, "push", "origin", "HEAD:factory-test")
    module = folder / "vendor" / "dep"
    module.mkdir(parents=True)
    empty = cleanup.inspect_item(**args)
    assert not empty.unavailable and not empty.files
    local = module / "notes"
    local.write_text("only copy")
    assert git(folder, "status", "--porcelain=v2", "--untracked-files=all") == ""
    assert cleanup.inspect_item(**args).unavailable
    assert cleanup.apply_item(**args, confirmed=empty).status == "unavailable"
    assert local.read_text() == "only copy"


@pytest.mark.skipif(os.name == "nt", reason="Windows refuses to move a folder while a file in it is open, so no write follows the move")
def test_recovery_preserves_mixed_ignored_files_and_writes_after_final_check(make_item, monkeypatch):
    args, repos = make_item("api")
    _, folder = make_folder(args, repos["api"])
    git(folder, "config", "core.excludesFile", str(folder.parent / "ignore"))
    (folder.parent / "ignore").write_text("*.secret\n")
    mixed = folder / "local"
    mixed.mkdir()
    (mixed / "config.secret").write_text("credentials")
    scratch = mixed / "review.txt"
    scratch.write_text("approved")
    grant = cleanup.inspect_item(**args)
    assert [f["path"] for f in grant.files] == ["local/review.txt"]
    move = cleanup.dir_rename_exclusively
    with scratch.open("r+b", buffering=0) as writer:
        def write_after_scan(parent, name, dest, new_name):
            if name == "checkout" and "retained-worktrees" in dest.path.parts:
                writer.write(b"after final scan")
                (parent.path / name / "local" / "late.secret").write_text("late")
            move(parent, name, dest, new_name)
        monkeypatch.setattr(cleanup, "dir_rename_exclusively", write_after_scan)
        assert cleanup.apply_item(**args, confirmed=grant).status == "complete"
    recovery, = (legacy_root() / "retained-worktrees" / args["work_item_id"]).glob("*/*/files/local")
    assert (recovery / "config.secret").read_text() == "credentials"
    assert (recovery / "late.secret").read_text() == "late"
    assert (recovery / "review.txt").read_text() == "after final scan"
    assert not folder.exists()


def test_incomplete_git_status_preserves_original_checkout(make_item):
    args, repos = make_item("api")
    _, folder = make_folder(args, repos["api"])
    grant = cleanup.inspect_item(**args)
    unreadable = folder / "locked"
    unreadable.mkdir()
    note = unreadable / "notes"
    note.write_text("local saved work")
    unreadable.chmod(0)
    try:
        if os.access(unreadable, os.R_OK):
            pytest.skip("the test account can read mode-000 directories")
        assert cleanup.inspect_item(**args).unavailable
        assert cleanup.apply_item(**args, confirmed=grant).status == "unavailable"
        assert folder.exists()
    finally:
        unreadable.chmod(0o700)
    assert note.read_text() == "local saved work"


def test_replacement_before_first_close_never_inherits_branch_ownership(make_item):
    args, repos = make_item("api")
    source = repos["api"].checkout
    git(source, "branch", "-m", "factory-test", "kept-original")
    git(source, "branch", "factory-test", "staging")
    grant = cleanup.inspect_item(**args)
    assert grant.targets[0].preserve_ref and not grant.unavailable
    assert cleanup.apply_item(**args, confirmed=grant).status == "complete"
    assert git(source, "rev-parse", "refs/heads/factory-test") == git(source, "rev-parse", "kept-original")


def test_untracked_remote_branch_name_counts_as_published(make_item):
    args, repos = make_item("api")
    source = repos["api"].checkout
    base = git(source, "rev-parse", "factory-test")
    tip = git(source, "commit-tree", "factory-test^{tree}", "-p", base, "-m", "published elsewhere")
    git(source, "update-ref", "refs/heads/factory-test", tip, base)
    assert cleanup.inspect_item(**args).branches
    git(source, "push", "origin", "factory-test:reviews/feature")
    grant = cleanup.inspect_item(**args)
    assert not grant.branches and not grant.unavailable
    assert cleanup.apply_item(**args, confirmed=grant).status == "complete"
    assert git(repos["api"].remote, "rev-parse", "refs/heads/reviews/feature") == tip


def test_rebase_in_users_checkout_keeps_its_branch(make_item):
    import subprocess

    args, repos = make_item("api")
    source = repos["api"].checkout
    git(source, "switch", "factory-test")
    (source / "README.md").write_text("work item\n")
    git(source, "commit", "-am", "work item")
    git(source, "push", "origin", "factory-test")
    git(source, "switch", "main")
    (source / "README.md").write_text("new main\n")
    git(source, "commit", "-am", "new main")
    grant = cleanup.inspect_item(**args)
    assert not grant.branches and not grant.unavailable
    git(source, "switch", "factory-test")
    with pytest.raises(subprocess.CalledProcessError):
        git(source, "rebase", "main")
    assert not git(source, "branch", "--show-current")
    assert cleanup.apply_item(**args, confirmed=grant).status == "unavailable"
    assert git(source, "rev-parse", "factory-test") == git(source, "rev-parse", "origin/factory-test")


@pytest.mark.parametrize("existing_branch", ["published", "missing"])
def test_drop_reopen_and_restart_factory_branch(api, existing_branch):
    from tests.factory.test_work_item_lifecycle import sweep_after_the_toast

    repo = api.repository("api")
    item_id = api.work_item()
    response = api.create(item_id)
    assert response.status_code == 200, response.text
    branch = response.json()["branch"]
    tip = git(repo.checkout, "rev-parse", branch)
    if existing_branch == "published":
        git(repo.checkout, "push", "origin", branch)
    else:
        git(repo.checkout, "branch", "-m", branch, "saved-by-user")
    path = f"/api/v1/factory/work-items/{item_id}"
    from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER

    signed_in = {FACTORY_SIGNED_IN_HEADER: "1"}
    dropped = api.http.post(path + "/drop", headers=signed_in, json={})
    assert dropped.status_code == 200 and dropped.json()["dropped"], dropped.text
    sweep_after_the_toast(api.db_uri)
    assert not git(repo.checkout, "branch", "--list", branch)
    reopened = api.http.post(path + "/reopen", headers=signed_in, json={})
    assert reopened.status_code == 200, reopened.text
    started = api.create(item_id)
    assert started.status_code == 200, started.text
    assert git(repo.checkout, "rev-parse", branch) == tip
    if existing_branch == "published":
        assert git(repo.remote, "rev-parse", branch) == tip
    else:
        assert git(repo.checkout, "rev-parse", "saved-by-user") == tip


def test_reftable_can_finish_by_relinquishing_the_unverified_ref(make_item):
    import subprocess

    args, repos = make_item("api")
    source = repos["api"].checkout
    tip = git(source, "rev-parse", "factory-test")
    try:
        git(source, "refs", "migrate", "--ref-format=reftable")
    except subprocess.CalledProcessError as exc:
        pytest.skip(f"installed Git does not support reftable migration: {exc.stderr.strip()}")
    grant = cleanup.inspect_item(**args)
    assert not grant.unavailable and grant.targets[0].preserve_ref
    assert cleanup.apply_item(**args, confirmed=grant).status == "complete"
    assert git(source, "rev-parse", "factory-test") == tip


def test_another_checkout_cannot_claim_the_ref_during_retirement(make_item, tmp_path, monkeypatch):
    import subprocess
    from contextlib import contextmanager

    args, repos = make_item("api")
    source = repos["api"].checkout
    user_tree = tmp_path / "user-checkout"
    git(source, "worktree", "add", "--detach", str(user_tree), "main")
    grant = cleanup.inspect_item(**args)
    checked = []
    hold = cleanup._hold_head

    @contextmanager
    def competing_checkout(*call, **kwargs):
        if not checked:
            with pytest.raises(subprocess.CalledProcessError):
                git(user_tree, "switch", "factory-test")
            checked.append(True)
        with hold(*call, **kwargs):
            yield

    monkeypatch.setattr(cleanup, "_hold_head", competing_checkout)
    assert cleanup.apply_item(**args, confirmed=grant).status == "complete"
    assert checked and git(user_tree, "rev-parse", "HEAD") == git(source, "rev-parse", "main")


def commit_locally(source: Path, branch: str = "factory-test") -> str:
    """A commit on ``branch`` in the user's clone alone, with the same files, so no worktree shows a change."""
    base = git(source, "rev-parse", branch)
    tip = git(source, "commit-tree", f"{branch}^{{tree}}", "-p", base, "-m", f"local only on {branch}")
    git(source, "update-ref", f"refs/heads/{branch}", tip, base)
    return tip


def push_from_another_clone(repo, branch: str = "elsewhere") -> str:
    """A new remote branch whose commit the user's clone has never fetched."""
    git(repo.seed, "switch", "-q", "-c", branch, "staging")
    git(repo.seed, "commit", "-q", "--allow-empty", "-m", "pushed from another clone")
    git(repo.seed, "push", "-q", "origin", branch)
    return git(repo.seed, "rev-parse", "HEAD")


def ref_state(source: Path) -> tuple[str, str, bytes | None, bytes | None]:
    """Every ref with its target, HEAD, FETCH_HEAD and the packed-refs file of the user's clone."""
    admin = source / ".git"
    def read(name: str) -> bytes | None:
        return (admin / name).read_bytes() if (admin / name).exists() else None
    refs = git(source, "for-each-ref", "--format=%(refname) %(objectname) %(symref)")
    return refs, (admin / "HEAD").read_text(), read("FETCH_HEAD"), read("packed-refs")


def has_object(source: Path, oid: str) -> bool:
    import subprocess

    found = subprocess.run(["git", "cat-file", "-e", f"{oid}^{{commit}}"], cwd=source, capture_output=True, check=False)
    return found.returncode == 0


def ownership(args, resource_id: str = "api"):
    with read_transaction(db_uri=args["db_uri"]) as db:
        row = db.exec(select(FactoryWorkItemRepositoryRow).where(
            FactoryWorkItemRepositoryRow.work_item_id == args["work_item_id"],
            FactoryWorkItemRepositoryRow.resource_id == resource_id,
        )).one()
        return row.branch_retired_at, row.retired_tip, row.branch_ownership_intervals


def close(args, **choice):
    """The window's Close: the check, then its confirmation with ``choice``."""
    from cowork.factory.lifecycle_contracts import Confirmation
    from cowork.factory.work_item_lifecycle import transition
    from tests.factory.test_work_item_lifecycle import running

    running(args["db_uri"], args["work_item_id"])
    request = {"db_uri": args["db_uri"], "owner": args["owner"], "ids": [args["work_item_id"]], "action": "done"}
    review = transition(**request, choice=Confirmation())
    if review.confirmation_token is None:
        return review, None
    return review, transition(**request, choice=Confirmation(
        confirm=True, confirmation_token=review.confirmation_token, **choice))


def test_close_fetches_a_commit_another_clone_pushed_and_offers_the_unpushed_branch(make_item):
    from cowork.factory.lifecycle_contracts import LocalBranch

    args, repos = make_item("api")
    repo = repos["api"]
    tip = commit_locally(repo.checkout)
    unseen = push_from_another_clone(repo)
    assert not has_object(repo.checkout, unseen)
    review, closed = close(args)
    assert review.needs_confirm and review.confirmation_token and review.unavailable == []
    assert review.unpushed_branches == [LocalBranch(work_item_id=args["work_item_id"], repo="example/api",
                                                    branch="factory-test", commits=1, compare_error=None)]
    assert closed is not None and closed.closed
    assert git(repo.checkout, "rev-parse", "refs/heads/factory-test") == tip


def test_a_branch_another_clone_built_on_counts_as_published_after_the_fetch(make_item):
    args, repos = make_item("api")
    repo = repos["api"]
    tip = commit_locally(repo.checkout)
    git(repo.checkout, "push", "-q", "origin", f"{tip}:refs/heads/shared")
    git(repo.seed, "fetch", "-q", "origin", "shared")
    git(repo.seed, "switch", "-q", "-c", "shared", "FETCH_HEAD")
    git(repo.seed, "commit", "-q", "--allow-empty", "-m", "built on the user's commit")
    git(repo.seed, "push", "-q", "origin", "shared")
    grant = cleanup.inspect_item(**args)
    assert grant.branches == [] and grant.unavailable == []
    assert [(t.unpushed, t.commits, t.compare_error) for t in grant.targets] == [(False, 0, None)]


def test_the_compare_fetches_objects_alone_and_moves_no_ref(make_item):
    args, repos = make_item("api")
    repo = repos["api"]
    commit_locally(repo.checkout)
    # A packed ref and a FETCH_HEAD from the user's own fetch must stay as they are.
    git(repo.checkout, "fetch", "-q", "origin")
    git(repo.checkout, "pack-refs", "--all")
    unseen = push_from_another_clone(repo)
    before = ref_state(repo.checkout)
    assert before[2] is not None and before[3] is not None
    inventory = cleanup.inspect_item(**args)
    assert [(t.commits, t.compare_error, t.problem) for t in inventory.targets] == [(1, None, None)]
    assert ref_state(repo.checkout) == before
    assert has_object(repo.checkout, unseen)
    assert "elsewhere" not in git(repo.checkout, "for-each-ref", "--format=%(refname)")


def test_the_compare_fetches_only_when_a_local_commit_meets_an_unknown_tip(make_item, monkeypatch):
    args, repos = make_item("api")
    repo = repos["api"]
    fetched = []
    fetch = cleanup._fetch_objects
    monkeypatch.setattr(cleanup, "_fetch_objects", lambda **kw: fetched.append(kw["oids"]) or fetch(**kw))
    # The branch has no commit beyond what the clone knows the remote holds, so the unknown tip can't matter.
    middle = repo.advance_remote_staging()
    git(repo.seed, "commit", "-q", "--allow-empty", "-m", "three")
    git(repo.seed, "push", "-q", "origin", "staging")
    git(repo.checkout, "fetch", "-q", "origin")
    git(repo.checkout, "update-ref", "refs/heads/factory-test", middle)
    unseen = push_from_another_clone(repo)
    assert not cleanup.inspect_item(**args).branches and fetched == []
    # Nothing the remote lists is unknown, so the local commit is unpushed without a fetch.
    git(repo.checkout, "fetch", "-q", "origin")
    commit_locally(repo.checkout)
    assert [b["commits"] for b in cleanup.inspect_item(**args).branches] == [1] and fetched == []
    git(repo.seed, "commit", "-q", "--allow-empty", "-m", "another")
    git(repo.seed, "push", "-q", "origin", "elsewhere")
    assert [b["commits"] for b in cleanup.inspect_item(**args).branches] == [1]
    assert fetched == [[git(repo.seed, "rev-parse", "HEAD")]] and unseen != fetched[0][0]


def test_an_unreachable_remote_offers_the_branch_counted_against_its_tracking_refs(make_item, tmp_path):
    args, repos = make_item("api")
    repo = repos["api"]
    commit_locally(repo.checkout)
    commit_locally(repo.checkout)
    # A tracking ref of another remote whose name starts the same doesn't count.
    git(repo.checkout, "update-ref", "refs/remotes/origin-mirror/factory-test", "factory-test")
    git(repo.checkout, "remote", "set-url", "origin", str(tmp_path / "absent"))
    review, closed = close(args)
    assert review.confirmation_token and review.unavailable == []
    assert [(b.commits, b.compare_error) for b in review.unpushed_branches] == [(2, "remote_unreachable")]
    assert closed is not None and closed.closed


@pytest.mark.skipif(os.name == "nt", reason="Windows reads a file whose POSIX mode is 000")
def test_a_failed_fetch_offers_the_branch_with_its_reason(make_item):
    if os.geteuid() == 0:
        pytest.skip("root reads a mode-000 directory")
    args, repos = make_item("api")
    repo = repos["api"]
    commit_locally(repo.checkout)
    unseen = push_from_another_clone(repo)
    # The remote still lists its branches, but can't read the new branch's commit to send it.
    loose = repo.remote / "objects" / unseen[:2] / unseen[2:]
    loose.chmod(0)
    try:
        inventory = cleanup.inspect_item(**args)
    finally:
        loose.chmod(0o444)
    assert inventory.unavailable == []
    assert inventory.branches == [{"repo": "example/api", "branch": "factory-test", "commits": 1, "compare_error": "fetch_failed"}]


def test_a_fetch_that_leaves_a_tip_unknown_offers_the_branch_as_failed(make_item, monkeypatch):
    args, repos = make_item("api")
    commit_locally(repos["api"].checkout)
    push_from_another_clone(repos["api"])
    monkeypatch.setattr(cleanup, "_fetch_objects", lambda **_: None)
    assert [(b["commits"], b["compare_error"]) for b in cleanup.inspect_item(**args).branches] == [(1, "fetch_failed")]


@pytest.mark.parametrize("first", ["offline", "online"])
def test_a_compare_that_failed_on_one_side_of_the_consent_reads_as_changed(make_item, tmp_path, first):
    args, repos = make_item("api")
    repo = repos["api"]
    tip = commit_locally(repo.checkout)
    # The remote's URL stays the same, so only the compare's outcome differs between the two reads.
    away = tmp_path / "remote moved away"
    def switch() -> None:
        if repo.remote.exists():
            repo.remote.rename(away)
        else:
            away.rename(repo.remote)
    if first == "offline":
        switch()
    grant = cleanup.inspect_item(**args)
    switch()
    assert [(b["commits"], b["compare_error"] is None) for b in grant.branches] == [(1, first == "online")]
    assert cleanup.apply_item(**args, confirmed=grant).status == "changed"
    assert git(repo.checkout, "rev-parse", "factory-test") == tip


def test_close_that_keeps_the_branch_retires_only_its_folder(make_item):
    from cowork.factory.work_items import get_work_item
    from tests.factory.test_work_item_lifecycle import sweep_after_the_toast

    args, repos = make_item("api")
    repo = repos["api"]
    row_id, folder = make_folder(args, repo)
    tip = commit_locally(repo.checkout)
    review, closed = close(args)
    assert [b.commits for b in review.unpushed_branches] == [1]
    assert closed is not None and closed.closed and closed.results[0].pending_close is None
    sweep_after_the_toast(args["db_uri"])
    assert get_work_item(db_uri=args["db_uri"], owner_user_id="owner", work_item_id=args["work_item_id"]).pending_close is None
    assert not folder.exists()
    assert next((legacy_root() / "retained-worktrees" / args["work_item_id"]).glob("*/*/files/README.md")).is_file()
    assert git(repo.checkout, "rev-parse", "refs/heads/factory-test") == tip
    retired_at, retired_tip, intervals = ownership(args)
    assert retired_at is None and retired_tip is None and intervals["factory-test"][-1][1] is None
    with read_transaction(db_uri=args["db_uri"]) as db:
        assert db.get(FactoryWorktree, row_id).removed_at is not None
        assert db.get(FactoryBranchWorktree, row_id).branch_retired_at is None


def test_close_that_discards_the_branch_deletes_and_retires_it(make_item):
    from tests.factory.test_work_item_lifecycle import sweep_after_the_toast

    args, repos = make_item("api")
    repo = repos["api"]
    _, folder = make_folder(args, repo)
    tip = commit_locally(repo.checkout)
    _, closed = close(args, keep_branches=False)
    assert closed is not None and closed.closed
    sweep_after_the_toast(args["db_uri"])
    assert not folder.exists()
    assert not git(repo.checkout, "branch", "--list", "factory-test")
    retired_at, retired_tip, intervals = ownership(args)
    assert retired_at is not None and retired_tip == tip and intervals["factory-test"][-1][1] is not None


def test_keep_deletes_a_pushed_branch_and_keeps_an_unpushed_one_in_the_same_close(make_item):
    from tests.factory.test_work_item_lifecycle import sweep_after_the_toast

    args, repos = make_item("api")
    repo = repos["api"]
    git(repo.checkout, "branch", "factory-test-a", "factory-test")
    _, main_folder = make_folder(args, repo)
    part_id, part_folder = make_folder(args, repo, branch="factory-test-a")
    git(repo.checkout, "push", "-q", "origin", f"{commit_locally(repo.checkout)}:refs/heads/factory-test")
    part_tip = commit_locally(repo.checkout, "factory-test-a")
    review, closed = close(args)
    assert [b.branch for b in review.unpushed_branches] == ["factory-test-a"]
    assert closed is not None and closed.closed
    sweep_after_the_toast(args["db_uri"])
    assert not main_folder.exists() and not part_folder.exists()
    assert not git(repo.checkout, "branch", "--list", "factory-test")
    assert git(repo.checkout, "rev-parse", "refs/heads/factory-test-a") == part_tip
    assert ownership(args)[0] is not None
    with read_transaction(db_uri=args["db_uri"]) as db:
        assert db.get(FactoryBranchWorktree, part_id).branch_retired_at is None


def test_a_deferred_cleanup_keeps_the_choice_made_at_close(make_item):
    from cowork.factory.models import FactoryWorkItemRow
    from tests.factory.test_work_item_lifecycle import sweep_after_the_toast

    args, repos = make_item("api")
    repo = repos["api"]
    row_id, folder = make_folder(args, repo, holder="build")
    tip = commit_locally(repo.checkout)
    _, closed = close(args)
    assert closed is not None and closed.closed and folder.exists()
    with read_transaction(db_uri=args["db_uri"]) as db:
        consent = db.get(FactoryWorkItemRow, args["work_item_id"]).cleanup_consent
    assert [t["keep_ref"] for t in consent["targets"]] == [True]
    with write_transaction(db_uri=args["db_uri"]) as db:
        db.get(FactoryBranchWorktree, row_id).holder_session_id = None
    sweep_after_the_toast(args["db_uri"])
    with read_transaction(db_uri=args["db_uri"]) as db:
        assert db.get(FactoryWorkItemRow, args["work_item_id"]).cleanup_consent is None
    assert not folder.exists() and git(repo.checkout, "rev-parse", "refs/heads/factory-test") == tip
    assert ownership(args)[0] is None


class Overlap:
    """Wraps ``_snapshot`` with a short wait, and records which locations' checks ran at the same time."""

    def __init__(self, monkeypatch, wait: float = 0.3) -> None:
        self.lock = threading.Lock()
        self.running: set[tuple[str, str]] = set()
        self.together: list[set[tuple[str, str]]] = []
        original = cleanup._snapshot

        def snapshot(location):
            with self.lock:
                self.running.add(location.key)
                self.together.append(set(self.running))
            time.sleep(wait)
            try:
                return original(location)
            finally:
                with self.lock:
                    self.running.discard(location.key)

        monkeypatch.setattr(cleanup, "_snapshot", snapshot)

    def peak(self) -> int:
        return max(len(group) for group in self.together)


def test_the_close_checks_each_repository_at_once_and_answers_what_a_serial_check_answers(make_item, monkeypatch):
    args, repos = make_item("api", "web", "docs")
    for name, repo in repos.items():
        _, folder = make_folder(args, repo)
        (folder / f"{name}.txt").write_text("an uncommitted file\n")
    with monkeypatch.context() as one_at_a_time:
        one_at_a_time.setattr(checkout_threads, "MAX_PROJECT_RESOURCES", 1)
        serial = cleanup.inspect_item(**args)
    overlap = Overlap(monkeypatch)
    parallel = cleanup.inspect_item(**args)
    assert overlap.peak() == 3
    assert parallel == serial
    assert [f["path"] for f in parallel.files] == ["api.txt", "docs.txt", "web.txt"]


def test_one_repositorys_folders_take_turns(make_item, monkeypatch):
    args, repos = make_item("api", "web")
    for repo in repos.values():
        git(repo.checkout, "branch", "factory-test-a", "factory-test")
        for branch in ("factory-test", "factory-test-a"):
            make_folder(args, repo, branch=branch)
    overlap = Overlap(monkeypatch)
    inventory = cleanup.inspect_item(**args)
    assert len(inventory.targets) == 4
    assert overlap.peak() == 2
    assert all(len({resource for resource, _ in group}) == len(group) for group in overlap.together)
    assert cleanup.apply_item(**args, confirmed=inventory).status == "complete"
    assert all(len({resource for resource, _ in group}) == len(group) for group in overlap.together)


def test_a_change_in_one_repository_stops_the_removal_in_every_repository(make_item):
    args, repos = make_item("api", "web", "docs")
    folders = [make_folder(args, repo)[1] for repo in repos.values()]
    granted = cleanup.inspect_item(**args)
    (folders[1] / "late.txt").write_text("written after the check\n")
    assert cleanup.apply_item(**args, confirmed=granted).status == "changed"
    assert all(folder.exists() for folder in folders)
    for repo in repos.values():
        assert git(repo.checkout, "branch", "--list", "factory-test")


def _location(resource_id: str, source: Path, branch: str = "factory-test") -> cleanup._Location:
    from cowork.factory.work_item_contracts import WorkItemRepository

    return cleanup._Location(WorkItemRepository(resource_id=resource_id, repo=f"example/{resource_id}", base_branch="staging"),
                             branch, source, None, None, True, True, False, None, None)


def test_a_stop_in_one_repository_starts_no_further_location_anywhere(tmp_path):
    first, second, third = (_location("api", tmp_path / "api"), _location("web", tmp_path / "web"),
                            _location("web", tmp_path / "web", "factory-test-a"))
    started, stopped = threading.Event(), threading.Event()
    ran = []

    def work(location):
        ran.append(location.key)
        if location is second:
            # The web repository's first location still runs to its end once the api repository stops.
            started.set()
            stopped.wait(timeout=5)
            time.sleep(0.1)
            return "retired"
        started.wait(timeout=5)
        return "changed"

    def stop(step):
        if step == "changed":
            stopped.set()
            return True
        return False

    answers = checkout_threads.by_checkout([first, second, third], work, stop=stop)
    assert answers == ["changed", "retired", None]
    assert third.key not in ran


def test_a_failure_in_one_repository_starts_no_further_location_and_raises(tmp_path):
    first, second, third = (_location("api", tmp_path / "api"), _location("web", tmp_path / "web"),
                            _location("web", tmp_path / "web", "factory-test-a"))
    started, failed = threading.Event(), threading.Event()
    ran = []

    def work(location):
        ran.append(location.key)
        if location is first:
            started.wait(timeout=5)
            failed.set()
            raise OSError("the disk went away")
        started.set()
        failed.wait(timeout=5)
        time.sleep(0.1)
        return "retired"

    with pytest.raises(OSError, match="the disk went away"):
        checkout_threads.by_checkout([first, second, third], work)
    assert third.key not in ran


def _api_with_two_branches_and_web_with_one(make_item):
    """An item whose api repository holds two folders, ``factory-test`` and ``factory-test-a``, and whose web
    repository holds one, with the grant that a close stored for all three."""
    args, repos = make_item("api", "web")
    git(repos["api"].checkout, "branch", "factory-test-a", "factory-test")
    folders = {
        ("api", "factory-test"): make_folder(args, repos["api"])[1],
        ("api", "factory-test-a"): make_folder(args, repos["api"], branch="factory-test-a")[1],
        ("web", "factory-test"): make_folder(args, repos["web"])[1],
    }
    return args, folders, cleanup.inspect_item(**args)


def test_a_folder_that_fails_in_one_repository_stops_the_next_folder_in_another(make_item, monkeypatch, caplog):
    args, folders, granted = _api_with_two_branches_and_web_with_one(make_item)
    remove = cleanup._retire_folder
    web_failed = threading.Event()
    waited = []

    def retire(**kwargs):
        key = kwargs["location"].key
        if key == ("web", "factory-test"):
            web_failed.set()
            raise WorkspaceError("Simulated unavailable volume")
        if key == ("api", "factory-test"):
            # The api repository's first folder is still on its way out when the web folder fails beside it.
            waited.append(web_failed.wait(timeout=10))
        return remove(**kwargs)

    monkeypatch.setattr(cleanup, "_retire_folder", retire)
    with caplog.at_level(logging.WARNING, logger=cleanup.__name__):
        result = cleanup.apply_item(**args, confirmed=granted)
    assert waited == [True]
    assert result.status == "unavailable"
    # The answer names no cause, so the log does, with the folder's repository.
    [logged] = [record for record in caplog.records if record.getMessage() == "A work item's folder could not be cleaned up"]
    assert logged.exc_info[1].args == ("Simulated unavailable volume",) and logged.reason == "WorkspaceError"
    assert {target.key for target in result.remaining.targets} == {("api", "factory-test-a"), ("web", "factory-test")}
    assert not folders[("api", "factory-test")].exists()
    # The api repository's second folder never started once the web folder failed.
    assert folders[("api", "factory-test-a")].is_dir() and folders[("web", "factory-test")].is_dir()


def test_two_repositories_retire_their_folders_at_once_and_a_change_in_one_stops_the_other(make_item, monkeypatch):
    args, folders, granted = _api_with_two_branches_and_web_with_one(make_item)
    remove = cleanup._retire_folder
    together = threading.Barrier(2, timeout=10)
    web_changed = threading.Event()

    def retire(**kwargs):
        key = kwargs["location"].key
        if key in {("api", "factory-test"), ("web", "factory-test")}:
            # Each repository's first folder waits for the other's, so the two pass only when they run at once.
            together.wait()
        if key == ("web", "factory-test"):
            web_changed.set()
            raise cleanup._InventoryChanged
        if key == ("api", "factory-test"):
            assert web_changed.wait(timeout=10)
        return remove(**kwargs)

    monkeypatch.setattr(cleanup, "_retire_folder", retire)
    result = cleanup.apply_item(**args, confirmed=granted)
    assert result.status == "changed"
    assert {target.key for target in result.remaining.targets} == {("api", "factory-test-a"), ("web", "factory-test")}
    assert not folders[("api", "factory-test")].exists()
    assert folders[("api", "factory-test-a")].is_dir() and folders[("web", "factory-test")].is_dir()


@pytest.mark.skipif(os.name == "nt", reason="Creating a symlink takes a privilege that Windows accounts may lack")
def test_a_checkout_whose_path_loops_reads_as_a_problem_of_its_repository(make_item):
    args, repos = make_item("api", "web")
    checkout = repos["api"].checkout
    checkout.rename(checkout.with_name("api-moved"))
    checkout.symlink_to(checkout)
    inventory = cleanup.inspect_item(**args)
    problems = {target.resource_id: target.problem for target in inventory.targets}
    assert problems["api"] and problems["web"] is None


@pytest.mark.parametrize("failure", ["once", "twice", "timeout"])
def test_a_remote_that_refuses_its_branches_once_is_asked_again(make_item, monkeypatch, failure):
    args, _ = make_item("api")
    run_git = cleanup._git
    asked = []

    def flaky(cwd, *argv, **kwargs):
        if "ls-remote" in argv:
            # Windows' monotonic clock ticks every 15.6 ms, which could read the pause as shorter than it was.
            asked.append(time.perf_counter())
            if failure == "timeout":
                raise WorkspaceError("Git could not run") from subprocess.TimeoutExpired(argv, 20)
            if failure == "twice" or len(asked) == 1:
                raise WorkspaceError("Git could not verify the work item's local checkout or remote.")
        return run_git(cwd, *argv, **kwargs)

    monkeypatch.setattr(cleanup, "_git", flaky)
    monkeypatch.setattr(checkout_threads, "REMOTE_RETRY_PAUSE", 0.5)
    inventory = cleanup.inspect_item(**args)
    assert not inventory.unavailable
    if failure == "once":
        # The second ask finds the branch published.
        assert len(asked) == 2 and asked[1] - asked[0] >= 0.5
        assert inventory.branches == [] and inventory.targets[0].compare_error is None
    else:
        # An ask that ran out of time isn't asked again, since a second one would double the close's wait.
        assert len(asked) == (2 if failure == "twice" else 1)
        assert inventory.branches == [
            {"repo": "example/api", "branch": "factory-test", "commits": 0, "compare_error": "remote_unreachable"},
        ]


def test_the_pool_runs_every_checkout_at_once_up_to_the_most_repositories_a_project_holds(tmp_path, monkeypatch):
    sizes = []
    pool = checkout_threads.ThreadPoolExecutor

    class Sized(pool):
        def __init__(self, max_workers=None, *args, **kwargs):
            sizes.append(max_workers)
            super().__init__(max_workers, *args, **kwargs)

    monkeypatch.setattr(checkout_threads, "ThreadPoolExecutor", Sized)
    many = [_location(f"repo-{n}", tmp_path / f"repo-{n}") for n in range(20)]
    assert checkout_threads.by_checkout(many, lambda location: location.key) == [location.key for location in many]
    # Two branches of one checkout share its thread.
    shared = [*many[:3], _location("repo-0", tmp_path / "repo-0", "factory-test-a")]
    assert checkout_threads.by_checkout(shared, lambda location: location.key) == [location.key for location in shared]
    checkout_threads.by_checkout(many, lambda location: location.key, at_once=8)
    monkeypatch.setattr(checkout_threads, "MAX_PROJECT_RESOURCES", 4)
    checkout_threads.by_checkout(many, lambda location: location.key)
    assert sizes == [20, 3, 8, 4]


def test_two_repositories_at_one_checkout_path_share_its_thread(tmp_path, monkeypatch):
    sizes = []
    pool = checkout_threads.ThreadPoolExecutor

    class Sized(pool):
        def __init__(self, max_workers=None, *args, **kwargs):
            sizes.append(max_workers)
            super().__init__(max_workers, *args, **kwargs)

    monkeypatch.setattr(checkout_threads, "ThreadPoolExecutor", Sized)
    checkout = tmp_path / "api"
    checkout.mkdir()
    first, mirror = _location("api", checkout), _location("api-mirror", checkout)
    first_returned = threading.Event()
    seen = []

    def work(location):
        if location is first:
            first_returned.set()
        else:
            seen.append(first_returned.is_set())
        return location.key

    assert checkout_threads.by_checkout([first, mirror], work) == [first.key, mirror.key]
    # Both repositories run Git on the one checkout, so the mirror's turn starts only once the first one's returned.
    assert sizes == [1] and seen == [True]


@pytest.mark.parametrize("error", [OSError, RuntimeError, ValueError])
def test_a_location_whose_checkout_path_does_not_resolve_takes_its_repositorys_thread(tmp_path, error):
    class Unresolvable(type(tmp_path)):
        def resolve(self, strict=False):
            # A symlink loop raises RuntimeError here.
            raise error("The checkout path does not resolve")

    checkout = tmp_path / "api"
    checkout.mkdir()
    assert checkout_threads.checkout_key(location=_location("api", Unresolvable(checkout))) == "api"
    assert checkout_threads.checkout_key(location=_location("api", None)) == "api"
    assert checkout_threads.checkout_key(location=_location("api", checkout)) == str(checkout.resolve())


def test_every_failed_checkout_is_logged_and_the_first_one_raises(tmp_path, caplog):
    locations = [_location("api", tmp_path / "api"), _location("web", tmp_path / "web")]
    both = threading.Barrier(2, timeout=10)

    def work(location):
        # Both checkouts start before either fails, so neither failure keeps the other from running.
        both.wait()
        raise OSError(f"{location.repository.resource_id} went away")

    with caplog.at_level(logging.ERROR, logger=checkout_threads.__name__), pytest.raises(OSError, match="api went away"):
        checkout_threads.by_checkout(locations, work)
    logged = [record for record in caplog.records if record.name == checkout_threads.__name__]
    assert sorted(str(record.exc_info[1]) for record in logged) == ["api went away", "web went away"]


def test_a_bulk_close_checks_every_items_checkouts_in_one_pool(make_item, monkeypatch):
    from cowork.factory.lifecycle_contracts import Confirmation
    from cowork.factory.work_item_lifecycle import transition
    from tests.factory.test_work_item_lifecycle import running

    first, _ = make_item("api")
    second, _ = make_item("web")
    for args in (first, second):
        running(args["db_uri"], args["work_item_id"])
    pools = []
    pool = checkout_threads.ThreadPoolExecutor

    class Counted(pool):
        def __init__(self, *args, **kwargs):
            pools.append(self)
            super().__init__(*args, **kwargs)

    snapshot = cleanup._snapshot
    together = threading.Barrier(2, timeout=10)

    def at_once(location):
        # Each item's check waits for the other's, so the two pass only when they run at once.
        together.wait()
        return snapshot(location)

    monkeypatch.setattr(checkout_threads, "ThreadPoolExecutor", Counted)
    monkeypatch.setattr(cleanup, "_snapshot", at_once)
    closed = transition(db_uri=first["db_uri"], owner="owner", ids=[first["work_item_id"], second["work_item_id"]],
                        action="done", choice=Confirmation())
    assert closed.closed and closed.undo_token and len(pools) == 1


def test_two_items_on_one_checkout_each_keep_their_own_findings(make_item, factory_work_item_project):
    from cowork.factory.lifecycle_contracts import Confirmation, LocalBranch, LocalFile
    from cowork.factory.work_item_lifecycle import transition
    from tests.factory.test_work_item_lifecycle import running

    first, repos = make_item("api")
    repo = repos["api"]
    item = create_work_item(db_uri=first["db_uri"], owner_user_id="owner", project_id=factory_work_item_project,
                            item=WorkItemCreate(title="Another close on the same checkout"))
    git(repo.checkout, "branch", "--no-track", "factory-other", "staging")
    record_branch(db_uri=first["db_uri"], owner_user_id="owner", work_item_id=item.id, branch="factory-other",
                  created={"api": datetime.now(UTC)},
                  generations={"api": branch_generation(repo.checkout / ".git", "factory-other")},
                  checkout_receipts={"api": checkout_identity(repo.checkout / ".git")})
    second = {**first, "work_item_id": item.id}
    _, folder = make_folder(first, repo)
    (folder / "draft.txt").write_text("an uncommitted file\n")
    make_folder(second, repo, branch="factory-other")
    commit_locally(repo.checkout, "factory-other")

    both = cleanup.inspect_items(db_uri=first["db_uri"], owner="owner",
                                 work_item_ids=[second["work_item_id"], first["work_item_id"]])
    assert both == {key: cleanup.inspect_item(**args) for key, args in ((first["work_item_id"], first),
                                                                         (second["work_item_id"], second))}
    assert [(t.branch, t.paths, t.unpushed) for t in both[first["work_item_id"]].targets] == [
        ("factory-test", ["draft.txt"], False)]
    assert [(t.branch, t.paths, t.commits) for t in both[second["work_item_id"]].targets] == [("factory-other", [], 1)]

    # A bulk close of the two asks about each finding under the work item that holds it.
    for args in (first, second):
        running(args["db_uri"], args["work_item_id"])
    review = transition(db_uri=first["db_uri"], owner="owner", ids=[first["work_item_id"], second["work_item_id"]],
                        action="done", choice=Confirmation())
    assert review.needs_confirm and not review.closed
    assert review.uncommitted_files == [LocalFile(work_item_id=first["work_item_id"], repo="example/api",
                                                  branch="factory-test", path="draft.txt")]
    assert review.unpushed_branches == [LocalBranch(work_item_id=second["work_item_id"], repo="example/api",
                                                    branch="factory-other", commits=1)]


def _record_git(monkeypatch) -> list[list[str]]:
    """The command line of each process the close starts."""
    real_run = subprocess.run
    calls: list[list[str]] = []

    def record(argv, **kwargs):
        calls.append(list(argv))
        return real_run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", record)
    return calls


def _filter_through(repo, program: str) -> None:
    """Send the checkout's Markdown files through a clean filter, as a repository's own Git config and attributes
    can, without a file in the worktree."""
    git(repo.checkout, "config", "filter.task.clean", program)
    info = repo.checkout / ".git" / "info"
    info.mkdir(exist_ok=True)
    (info / "attributes").write_text("*.md filter=task\n")


@pytest.mark.skipif(os.name == "nt", reason="the Windows sandbox needs its own run; CI's Windows runner can't start it")
@pytest.mark.parametrize("setup", ["filtered-change", "filtered-clean", "gitmodules"])
def test_a_closes_status_runs_in_the_sandbox_where_a_filter_or_submodule_could_run(make_item, monkeypatch, setup):
    """Every repository on a computer with Git LFS has an active filter. The close's status there, and beside a
    ``.gitmodules``, runs in the read-only sandbox, still names an uncommitted file and finds a clean folder clean."""
    args, repos = make_item("api")
    repo = repos["api"]
    if setup != "gitmodules":
        _filter_through(repo, "cat")
    _, folder = make_folder(args, repo)
    changed = {"filtered-change": "README.md", "gitmodules": ".gitmodules"}.get(setup)
    if setup == "filtered-change":
        (folder / "README.md").write_text("two\n")
    elif setup == "gitmodules":
        (folder / ".gitmodules").write_text("")
    calls = _record_git(monkeypatch)

    inventory = cleanup.inspect_item(**args)

    statuses = [argv for argv in calls if "status" in argv]
    assert statuses and all(argv[1] == "sandbox" for argv in statuses)
    assert not inventory.unavailable
    assert inventory.files == ([{"repo": "example/api", "branch": "factory-test", "path": changed}] if changed else [])


@pytest.mark.skipif(sys.platform != "darwin", reason="the Codex sandbox profile is verified on macOS")
def test_a_closes_status_keeps_a_filter_from_writing_outside_the_checkout(make_item, tmp_path):
    """A filter whose program writes outside the checkout fails in the sandbox and prints why, so the close names
    the folder and asks first. Before the fix, the program ran outside the sandbox and wrote its marker."""
    args, repos = make_item("api")
    repo = repos["api"]
    marker = tmp_path / "filter-ran"
    _filter_through(repo, f"sh -c 'touch {marker}; cat'")
    _, folder = make_folder(args, repo)
    (folder / "README.md").write_text("two\n")

    inventory = cleanup.inspect_item(**args)

    assert not marker.exists()
    assert inventory.unavailable == [
        "example/api (factory-test): Git could not inspect every entry in this worktree. Check the directory permissions."
    ]


def _filter_reads_by_command(monkeypatch) -> list[tuple[str, ...]]:
    """The first two words of the command of each Git run that read the filter settings."""
    run, settings = GitRunner.run, GitRunner._filter_settings
    running = threading.local()
    reads: list[tuple[str, ...]] = []

    def tracked_run(self, cwd, *args, **kwargs):
        outer = getattr(running, "command", None)
        running.command = split_git_command(args).command[:2]
        try:
            return run(self, cwd, *args, **kwargs)
        finally:
            running.command = outer

    def tracked_settings(self, *args, **kwargs):
        reads.append(running.command)
        return settings(self, *args, **kwargs)

    monkeypatch.setattr(GitRunner, "run", tracked_run)
    monkeypatch.setattr(GitRunner, "_filter_settings", tracked_settings)
    return reads


def test_a_close_reads_filter_settings_only_for_commands_that_can_run_a_filter(make_item, monkeypatch):
    """The close's reads of refs, remotes and worktrees run no filter, so they skip the filter settings. Its
    ``status`` and ``ls-files`` still read them."""
    args, repos = make_item("api", "web")
    folders = [make_folder(args, repo)[1] for repo in repos.values()]
    reads = _filter_reads_by_command(monkeypatch)

    grant = cleanup.inspect_item(**args)
    assert cleanup.apply_item(**args, confirmed=grant).status == "complete"

    assert not any(folder.exists() for folder in folders)
    commands = {command[0] for command in reads}
    assert not commands & {"rev-parse", "ls-remote", "symbolic-ref", "for-each-ref", "remote", "config"}
    assert ("worktree", "list") not in reads
    assert {"status", "ls-files"} <= commands


def test_the_closes_sandboxed_status_reuses_factorys_sandbox_home_on_windows(make_item, monkeypatch):
    """On Windows the sandbox keeps Codex's account setup in its home, so each of the close's reads reuses the home
    Factory's own workspace manager gives this root, not a fresh folder that sets the sandbox up again."""
    from cowork.coding import check_sandbox

    args, repos = make_item("api")
    repo = repos["api"]
    _filter_through(repo, "cat")
    pretend_windows(monkeypatch)
    # Windows shutil.which needs _winapi, which this host lacks.
    monkeypatch.setattr(shutil, "which", lambda _name: "git")
    monkeypatch.setattr(check_sandbox, "sandbox_codex", lambda: Path("codex"))
    # The sandbox is set up, so its commands show no administrator prompt.
    monkeypatch.setattr(check_sandbox.windows_setup, "required", lambda _home: False)
    real_run = subprocess.run
    homes: list[Path] = []

    def record(argv, **kwargs):
        if argv[:2] == ["codex", "sandbox"]:
            homes.append(Path(kwargs["env"]["CODEX_HOME"]))
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        return real_run(argv, **kwargs)

    monkeypatch.setattr(subprocess, "run", record)
    for _ in range(2):
        cleanup._git(repo.checkout, "status", "--porcelain")

    # On Windows that is the agent's own Codex home (workspace._sandbox_home).
    from cowork.coding.engines.codex_config import persistent_home

    assert homes == [persistent_home(legacy_root())] * 2
