from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from cowork.factory import repository_import_discovery as discovery
from cowork.factory.project_extra_folders import ExtraFolderRefused
from tests.support.coding.service_fakes import git, repository


def scan(parent: Path, *worktree_roots: Path):
    return {
        row.name: row for row in discovery.discover_repositories(
            folder=str(parent), computer_id="desktop", worktree_roots=worktree_roots,
        )
    }


@pytest.fixture
def seed(tmp_path):
    source = repository(tmp_path)
    git(source, "branch", "-M", "release/stable")
    return source


def clone(parent, name, seed, remote="origin"):
    checkout = parent / name
    git(parent, "clone", "--origin", remote, str(seed), name)
    git(checkout, "remote", "set-url", remote, f"https://example.org/org/{name}.git")
    return checkout


def test_scan_finds_immediate_checkouts_and_only_uses_remote_head(tmp_path, seed):
    parent = tmp_path / "checkouts"
    parent.mkdir()
    app = clone(parent, "app", seed)
    git(app, "switch", "-c", "my-work")
    clone(parent, "core", seed, remote="upstream")
    no_head = clone(parent, "old", seed)
    git(no_head, "remote", "set-head", "origin", "--delete")
    (parent / "plain").mkdir()
    clone(parent / "plain", "nested", seed)
    git(parent, "init", "unpublished")
    (parent / "README.md").touch()
    rows = scan(parent)
    assert {name: row.status for name, row in rows.items()} == {
        "app": "available", "core": "available", "old": "no_default_branch", "plain": "not_checkout",
        "unpublished": "no_remote",
    }
    assert rows["old"].remote == "https://example.org/org/old.git"
    for name in ("app", "core"):
        row = rows[name]
        assert row.default_branch == "release/stable"
        assert row.resource.local_path == str((parent / name).resolve())
        assert row.resource.source_url == row.remote == f"https://example.org/org/{name}.git"
        assert row.resource.computer_id == "desktop"
        assert row.resource.commands == []
        assert row.resource.checkout_strategy == "worktree"
        assert row.identity is not None


def test_linked_worktree_uses_reciprocal_git_metadata_outside_parent(tmp_path, seed):
    main = clone(tmp_path, "main", seed)
    parent = tmp_path / "elsewhere"
    parent.mkdir()
    linked = parent / "linked"
    git(main, "worktree", "add", "--detach", str(linked))
    row = scan(parent)["linked"]
    assert row.status == "available"
    assert row.resource.local_path == str(linked.resolve())
    assert row.remote == "https://example.org/org/main.git"
    assert row.default_branch == "release/stable"
    assert scan(parent, main)["linked"].status == "unavailable"
    impostor = parent / "impostor"
    impostor.mkdir()
    (impostor / ".git").write_bytes((linked / ".git").read_bytes())
    assert scan(parent)["impostor"].status == "unavailable"


def test_submodule_is_excluded_even_when_it_stores_its_own_git_directory(tmp_path, seed):
    parent = clone(tmp_path, "super", seed)
    clone(parent, "sub", seed)
    git(parent, "config", "--file", ".gitmodules", "submodule.sub.path", "sub")
    (parent / "ordinary").mkdir()
    rows = scan(parent)
    assert "sub" not in rows
    assert rows["ordinary"].status == "not_checkout"


@pytest.mark.parametrize("config", [
    '[include]\n path = outside\n',
    '[remote "origin"]\n url = https://user:private@example.org/org/repo.git\n',
    '[remote "origin"]\n url = ssh://user:private@example.org/org/repo.git\n',
    '[remote "origin"]\n url = https://example.org/org/repo.git?token=private\n',
])
def test_scan_neither_follows_includes_nor_returns_credentials(tmp_path, seed, config):
    parent = tmp_path / "checkouts"
    parent.mkdir()
    checkout = clone(parent, "app", seed)
    (checkout / ".git" / "config").write_text(config)
    (checkout / ".git" / "outside").write_text('[remote "origin"]\n url = https://example.org/org/private\n')
    row = scan(parent)["app"]
    assert row.status == ("uninspected_config" if config.startswith("[include]") else "unavailable")
    assert row.resource is None and row.remote is None


def test_child_symlinks_and_linked_metadata_never_become_checkouts(tmp_path, seed):
    parent = tmp_path / "checkouts"
    parent.mkdir()
    outside = clone(tmp_path, "outside", seed)
    checkout = clone(parent, "app", seed)
    (parent / "redirect").symlink_to(outside, target_is_directory=True)
    config = checkout / ".git" / "config"
    saved = tmp_path / "saved-config"
    config.rename(saved)
    config.symlink_to(saved)
    rows = scan(parent)
    assert "redirect" not in rows
    assert rows["app"].status == "unavailable"
    assert rows["app"].remote is None


def test_selection_opens_only_folders_the_parent_lists(tmp_path, seed):
    parent = tmp_path / "checkouts"
    parent.mkdir()
    outside = clone(tmp_path, "outside", seed)
    clone(parent, "app", seed)
    clone(parent, "other", seed)
    (parent / "redirect").symlink_to(outside, target_is_directory=True)
    rows = discovery.discover_repositories(
        folder=str(parent), computer_id="desktop", worktree_roots=[],
        selected={"app", "gone", "redirect", "../outside", str(outside)},
    )
    assert [(row.name, row.status) for row in rows] == [("app", "available")]


def test_a_folder_the_picker_never_answers_is_refused(tmp_path):
    (tmp_path / "checkouts").mkdir()
    for folder in ("checkouts", f"{tmp_path}/checkouts/../checkouts", f"{tmp_path}/check\0outs"):
        with pytest.raises(ExtraFolderRefused) as refused:
            discovery.discover_repositories(folder=folder, computer_id="desktop", worktree_roots=[])
        assert refused.value.detail.code == "folder_not_absolute"


def test_protected_roots_are_refused_before_enumeration(tmp_path, monkeypatch):
    home = tmp_path / "data" / "cowork"
    home.mkdir(parents=True)
    worktrees = tmp_path / "old-worktrees" / "_cowork-factory"
    worktrees.mkdir(parents=True)
    alias = tmp_path / "alias"
    alias.symlink_to(worktrees, target_is_directory=True)
    monkeypatch.setattr(discovery, "inside_private_storage", lambda *, path: path.is_relative_to(home.resolve()))
    monkeypatch.setattr(discovery, "contains_private_storage", lambda *, path: home.resolve().is_relative_to(path))
    monkeypatch.setattr(discovery, "dir_scandir", lambda *args: pytest.fail("listed a protected folder"))
    for path, code in [
        (home, "inside_private_storage"), (home.parent, "contains_private_storage"),
        (worktrees, "overlaps_project_folder"), (worktrees.parent, "overlaps_project_folder"),
        (alias, "overlaps_project_folder"),
    ]:
        with pytest.raises(ExtraFolderRefused) as refusal:
            scan(path, worktrees)
        assert refusal.value.detail.code == code


def test_packed_and_reftable_remote_head_use_remote_default(tmp_path, seed):
    parent = tmp_path / "checkouts"
    parent.mkdir()
    checkout = clone(parent, "app", seed)
    git(checkout, "switch", "-c", "different")
    git(checkout, "pack-refs", "--all", "--prune")
    assert scan(parent)["app"].default_branch == "release/stable"
    from tests.factory.test_team_skill_layer import _git_version
    if _git_version() < (2, 46):
        pytest.skip("Git cannot migrate a checkout to reftable")
    git(checkout, "refs", "migrate", "--ref-format=reftable")
    row = scan(parent)["app"]
    assert row.default_branch == "release/stable"
    assert row.checkout_path == str(checkout.resolve())


def test_user_config_is_refused_while_repository_local_config_does_not_block_its_parent(tmp_path, monkeypatch, seed):
    private = tmp_path / "private"
    private.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(private))
    parent = tmp_path / "checkouts"
    parent.mkdir()
    checkout = clone(parent, "app", seed)
    (checkout / ".claude").mkdir()
    assert scan(parent)["app"].status == "available"
    with pytest.raises(ExtraFolderRefused) as refusal:
        scan(private)
    assert refusal.value.detail.code == "user_config_folder"


def test_unencodable_child_does_not_hide_its_neighbors(tmp_path, seed, monkeypatch):
    parent = tmp_path / "checkouts"
    parent.mkdir()
    clone(parent, "ordinary", seed)
    # APFS refuses these names; Linux returns a directory entry with a surrogate-escaped name.
    scandir = discovery.dir_scandir

    @contextmanager
    def with_undecodable_name(folder):
        with scandir(folder) as entries:
            yield [*entries, SimpleNamespace(name="invalid-\udcff", is_dir=lambda **kwargs: True)]

    monkeypatch.setattr(discovery, "dir_scandir", with_undecodable_name)
    assert list(scan(parent)) == ["ordinary"]


def test_display_label_and_derived_remote_identity_limits_are_checked_before_add(tmp_path, seed):
    parent = tmp_path / "checkouts"
    parent.mkdir()
    long_name = "a" * 121
    clone(parent, long_name, seed)
    long_identity = clone(parent, "nested", seed)
    git(long_identity, "remote", "set-url", "origin", "https://example.org/" + "group/" * 85 + "repo.git")
    rows = scan(parent)
    assert rows[long_name].status == "available"
    assert rows[long_name].resource.name == long_name[:120]
    assert rows[long_name].resource.local_path == str((parent / long_name).resolve())
    assert rows["nested"].status == "invalid_identity"
    assert rows["nested"].resource is None


def test_separate_git_dir_needs_a_reciprocal_worktree(tmp_path, seed):
    parent = tmp_path / "checkouts"
    parent.mkdir()
    checkout = parent / "app"
    separate = tmp_path / "modules" / "team" / "metadata"
    separate.parent.mkdir(parents=True)
    git(parent, "clone", "--separate-git-dir", str(separate), str(seed), "app")
    git(checkout, "remote", "set-url", "origin", "https://example.org/org/app.git")
    assert scan(parent)["app"].status == "unsupported_layout"
    git(checkout, "config", "core.worktree", str(checkout.resolve()))
    assert scan(parent)["app"].status == "available"
    assert scan(parent, separate)["app"].status == "unavailable"


def test_checkout_with_worktree_config_is_not_reported_as_having_no_remote(tmp_path, seed):
    parent = tmp_path / "checkouts"
    parent.mkdir()
    checkout = clone(parent, "app", seed)
    git(checkout, "remote", "remove", "origin")
    git(checkout, "config", "extensions.worktreeConfig", "true")
    git(checkout, "config", "--worktree", "remote.origin.url", "https://example.org/org/private")
    row = scan(parent)["app"]
    assert row.status == "uninspected_config"
    assert row.remote is None


def test_submodule_git_directory_is_refused_when_its_parent_is_not_the_superproject_root(tmp_path, seed):
    parent = clone(tmp_path, "superproject", seed)
    git(parent, "-c", "protocol.file.allow=always", "submodule", "add", str(seed), "vendor/sub")
    git(parent / "vendor" / "sub", "remote", "set-url", "origin", "https://example.org/team/sub.git")
    assert scan(parent / "vendor")["sub"].status == "unsupported_layout"
