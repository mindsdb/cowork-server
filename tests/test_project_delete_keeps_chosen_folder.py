"""Deleting a project must not delete a folder the user chose.

This is the property the whole feature rests on: the row is Cowork's, the
folder is the user's. It already held, but only as a side effect of the stored
path differing from the one re-derived from the project's name, so it is
pinned here rather than left to be re-derived by the next reader.

`delete_project` keeps returning a bool. Three call sites test it for
truthiness (`endpoints/projects.py` at the create rollback, the 404 branch,
and the org path), so a richer return would silently kill the 404.
"""
from __future__ import annotations

import logging
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.models.project import Project
from cowork.services.projects import (
    GENERAL_PROJECT,
    GENERAL_PROJECT_ID,
    ProjectService,
)


@pytest.fixture()
def projects_root(tmp_path, monkeypatch):
    root = tmp_path / "projects"
    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "cowork-home"))
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(root))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path / "cowork-home"))
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    from cowork.common.settings.app_settings import get_app_settings

    get_app_settings.cache_clear()
    yield root
    get_app_settings.cache_clear()


@pytest.fixture()
def engine(projects_root):
    eng = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    SQLModel.metadata.create_all(eng)
    with Session(eng) as seed:
        seed.add(
            Project(
                id=GENERAL_PROJECT_ID,
                name=GENERAL_PROJECT,
                path=str(projects_root / "general"),
                is_active=True,
            )
        )
        seed.commit()
    return eng


def _svc(engine) -> ProjectService:
    return ProjectService(ScopedSession(Session(engine), LOCAL_SCOPE))


def test_the_chosen_folder_and_its_contents_survive(engine, tmp_path):
    folder = tmp_path / "Documents" / "notes"
    folder.mkdir(parents=True)
    (folder / "draft.md").write_text("keep me")
    (folder / "sub").mkdir()
    (folder / "sub" / "deep.txt").write_text("me too")

    created = _svc(engine)
    project = created.create_project("notes", path=folder)

    deleting = _svc(engine)
    assert deleting.delete_project(project.id) is True

    assert folder.is_dir()
    assert (folder / "draft.md").read_text() == "keep me"
    assert (folder / "sub" / "deep.txt").read_text() == "me too"


def test_the_row_is_gone_even_though_the_folder_stays(engine, tmp_path):
    folder = tmp_path / "notes"
    folder.mkdir()
    created = _svc(engine)
    project = created.create_project("notes", path=folder)

    deleting = _svc(engine)
    deleting.delete_project(project.id)

    assert _svc(engine).get_project_by_name_or_none("notes") is None


def test_an_allocated_directory_is_still_removed(engine):
    """The other half of the contract: a directory Cowork made is Cowork's."""
    created = _svc(engine)
    project = created.create_project("notes")
    allocated = Path(project.path)
    assert allocated.is_dir()

    deleting = _svc(engine)
    deleting.delete_project(project.id)

    assert not allocated.exists()


def test_keeping_the_folder_is_not_logged_as_a_warning(engine, tmp_path, caplog):
    """It is the expected outcome now, and a warning on every delete of an
    adopted folder trains operators to ignore the one that means something."""
    folder = tmp_path / "notes"
    folder.mkdir()
    created = _svc(engine)
    project = created.create_project("notes", path=folder)

    deleting = _svc(engine)
    with caplog.at_level(logging.INFO, logger="cowork.services.projects"):
        deleting.delete_project(project.id)

    records = [r for r in caplog.records if "leaving it in place" in r.message]
    assert [r.levelno for r in records] == [logging.INFO]
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_a_missing_project_still_returns_falsy(engine):
    """The 404 branch and the create rollback both test this for truthiness."""
    assert _svc(engine).delete_project(uuid4()) is False


def _store_with_skill(tmp_path, monkeypatch) -> Path:
    import cowork.services.skill_links as skill_links

    store = tmp_path / "skill-store"
    (store / "safe-skill").mkdir(parents=True)
    (store / "safe-skill" / "SKILL.md").write_text("live store copy")
    monkeypatch.setattr(skill_links, "_canon_root", lambda: store)
    return store


def _link_like_create(folder: Path, name: str, monkeypatch) -> None:
    """The links create makes in a chosen folder, by create's own call.

    Discovery reads the rows through its own session, so it is pointed at
    this folder only while the links are made."""
    from types import SimpleNamespace

    import cowork.services.skill_links as skill_links

    skill = SimpleNamespace(name="safe-skill", enabled=True, projects=[], metadata={})
    with monkeypatch.context() as patch:
        patch.setattr(skill_links, "_project_dirs", lambda: [])
        patch.setattr(skill_links, "_external_project_dirs", lambda: {name: folder})
        skill_links.reconcile_project(folder, [skill], project_name=name)


def test_the_store_links_cowork_made_go_with_the_project(engine, tmp_path, monkeypatch):
    """Left behind, a link lets an agent that later works in the folder (as a
    Library folder or an extra folder) write into the live skill store."""
    store = _store_with_skill(tmp_path, monkeypatch)
    folder = tmp_path / "notes"
    folder.mkdir()
    creating = _svc(engine)
    project = creating.create_project("notes", path=folder)
    _link_like_create(folder, "notes", monkeypatch)
    link = folder / "skills" / "safe-skill"
    assert link.is_symlink() and link.resolve() == (store / "safe-skill").resolve()

    assert _svc(engine).delete_project(project.id) is True

    assert not link.is_symlink() and not link.exists()
    assert (store / "safe-skill" / "SKILL.md").read_text() == "live store copy"


def test_the_users_own_skills_stay(engine, tmp_path, monkeypatch):
    """A real folder under skills/ and a link the user pointed outside the
    store are the user's, as is every other file."""
    store = _store_with_skill(tmp_path, monkeypatch)
    folder = tmp_path / "notes"
    (folder / "skills" / "my-skill").mkdir(parents=True)
    (folder / "skills" / "my-skill" / "SKILL.md").write_text("mine")
    elsewhere = tmp_path / "prompts" / "shared-skill"
    elsewhere.mkdir(parents=True)
    (folder / "skills" / "shared-skill").symlink_to(elsewhere, target_is_directory=True)
    (folder / "draft.md").write_text("keep me")
    creating = _svc(engine)
    project = creating.create_project("notes", path=folder)
    _link_like_create(folder, "notes", monkeypatch)

    _svc(engine).delete_project(project.id)

    assert sorted(p.name for p in (folder / "skills").iterdir()) == ["my-skill", "shared-skill"]
    assert (folder / "skills" / "my-skill" / "SKILL.md").read_text() == "mine"
    assert (folder / "skills" / "shared-skill").resolve() == elsewhere.resolve()
    assert (folder / "draft.md").read_text() == "keep me"
    assert (store / "safe-skill").is_dir()


def test_a_dangling_store_link_goes_too(engine, tmp_path, monkeypatch):
    """A skill deleted from the store after the link was made."""
    import shutil

    store = _store_with_skill(tmp_path, monkeypatch)
    folder = tmp_path / "notes"
    folder.mkdir()
    creating = _svc(engine)
    project = creating.create_project("notes", path=folder)
    _link_like_create(folder, "notes", monkeypatch)
    shutil.rmtree(store / "safe-skill")

    _svc(engine).delete_project(project.id)

    assert not (folder / "skills" / "safe-skill").is_symlink()


def test_a_skills_folder_that_is_a_link_is_not_followed(engine, tmp_path, monkeypatch):
    """`skills` itself linked into the store: nothing under it is unlinked.

    On POSIX the pinned parent would refuse the unlink anyway, but on Windows
    `dir_rmdir` would go through a junctioned `skills` into the store, so the
    test pins that the cleanup never reaches an unlink."""
    import cowork.services.skill_links as skill_links

    store = _store_with_skill(tmp_path, monkeypatch)
    (store / "store-link").symlink_to(store / "safe-skill", target_is_directory=True)
    folder = tmp_path / "notes"
    folder.mkdir()
    (folder / "skills").symlink_to(store, target_is_directory=True)
    creating = _svc(engine)
    project = creating.create_project("notes", path=folder)
    unlinked: list[Path] = []
    monkeypatch.setattr(skill_links, "_unlink_dir_link", unlinked.append)

    _svc(engine).delete_project(project.id)

    assert unlinked == []
    assert (store / "store-link").is_symlink()
    assert (folder / "skills").is_symlink()


def test_a_store_skill_that_is_itself_a_link_loses_its_project_link(engine, tmp_path, monkeypatch):
    """A store skill linked to the user's own folder fans out too, and the
    project's link to it resolves outside the store."""
    store = _store_with_skill(tmp_path, monkeypatch)
    dotfiles = tmp_path / "dotfiles" / "foo"
    dotfiles.mkdir(parents=True)
    (dotfiles / "SKILL.md").write_text("user's own skill")
    (store / "foo").symlink_to(dotfiles, target_is_directory=True)
    folder = tmp_path / "notes"
    folder.mkdir()
    creating = _svc(engine)
    project = creating.create_project("notes", path=folder)
    from types import SimpleNamespace

    import cowork.services.skill_links as skill_links

    with monkeypatch.context() as patch:
        patch.setattr(skill_links, "_project_dirs", lambda: [])
        patch.setattr(skill_links, "_external_project_dirs", lambda: {"notes": folder})
        skill_links.reconcile_project(
            folder,
            [SimpleNamespace(name="foo", enabled=True, projects=[], metadata={})],
            project_name="notes",
        )
    assert (folder / "skills" / "foo").is_symlink()

    _svc(engine).delete_project(project.id)

    assert not (folder / "skills" / "foo").is_symlink()
    assert (dotfiles / "SKILL.md").read_text() == "user's own skill"
    assert (store / "foo").is_symlink()


def test_an_allocated_project_delete_never_reaches_the_link_cleanup(engine, monkeypatch):
    """Cowork's own folder goes whole; the cleanup is only for a kept folder."""
    import cowork.services.skill_links as skill_links

    calls: list[Path] = []
    monkeypatch.setattr(skill_links, "remove_store_links", lambda *, project_dir: calls.append(project_dir))
    creating = _svc(engine)
    project = creating.create_project("notes")

    _svc(engine).delete_project(project.id)

    assert calls == []


def test_a_failed_cleanup_still_deletes_the_project(engine, tmp_path, monkeypatch, caplog):
    """The row is committed before the cleanup, so a failure is logged, not raised."""
    import cowork.services.skill_links as skill_links

    def broken(*, project_dir):
        raise OSError("read-only volume")

    monkeypatch.setattr(skill_links, "remove_store_links", broken)
    folder = tmp_path / "notes"
    folder.mkdir()
    creating = _svc(engine)
    project = creating.create_project("notes", path=folder)

    with caplog.at_level(logging.ERROR, logger="cowork.services.projects"):
        assert _svc(engine).delete_project(project.id) is True

    assert _svc(engine).get_project_by_name_or_none("notes") is None
    assert [r.getMessage() for r in caplog.records if r.name == "cowork.services.projects"] == [
        "Could not remove skill links from the deleted project's folder"
    ]
