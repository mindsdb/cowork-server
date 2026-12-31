"""Check edits against the canonical global and project memory slot histories."""

import errno
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import UUID

import pytest
from sqlalchemy import update
from sqlmodel import SQLModel, Session, select

from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as app_db
from cowork.factory import repository_memory
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.memory_watch import (
    capture_outside_slots, check_memory_slot, memory_tier_exists, memory_watch_targets, track_memory_projects,
)
from cowork.factory.models import FactorySessionRow, MemorySlotVersion, PageBlobRow
from cowork.factory.repository_memory import repository_tier_keys
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.harnesses.memory.layout import MemoryLayout
from cowork.models.project import Project


@pytest.fixture
def slots(factory_home, factory_work_item_project, monkeypatch):
    run_factory_migrations(db_uri=factory_home.db_uri)
    monkeypatch.setenv("COWORK_MEMORY_DIR", str(factory_home.home / "global-memory"))
    get_app_settings.cache_clear()
    with read_transaction(db_uri=factory_home.db_uri) as db:
        project = db.get_one(Project, UUID(factory_work_item_project))
        project_tier = Path(project.path) / ".anton" / "memory"
    global_tier = factory_home.home / "global-memory"
    return factory_home.db_uri, factory_work_item_project, project_tier, global_tier


def _history(*, uri: str) -> list:
    with read_transaction(db_uri=uri) as db:
        versions = db.exec(select(MemorySlotVersion).order_by(
            MemorySlotVersion.project_key, MemorySlotVersion.slot, MemorySlotVersion.version,
        )).all()
        return [(v.project_key, v.slot, v.version, db.get_one(PageBlobRow, v.sha256).body, v.actor) for v in versions]


def test_registered_slots_cover_new_files_and_keep_exact_bytes_once(slots):
    uri, project, tier, global_tier = slots
    standards = Path(os.environ["COWORK_HOME"]) / "standards"
    assert memory_watch_targets(db_uri=uri) == {
        global_tier / "profile.md": ("", "profile"), global_tier / "lessons.md": ("", "lessons"),
        global_tier / "rules.md": ("", "rules"), tier / "lessons.md": (project, "lessons"),
        tier / "rules.md": (project, "rules"), standards / "coding.md": ("standards", "coding"),
        standards / "writing.md": ("standards", "writing"), standards / "review.md": ("standards", "review"),
    }
    assert not memory_tier_exists(directory=tier, project_key=project)
    capture_outside_slots(db_uri=uri)
    assert _history(uri=uri) == []
    tier.mkdir(parents=True)
    assert memory_tier_exists(directory=tier, project_key=project)
    (tier / "rules.md").write_bytes(b"First\r\n")
    (tier / "profile.md").write_text("Not a project slot")
    (tier / "other.md").write_text("Not a slot")
    with ThreadPoolExecutor(max_workers=2) as pool:
        checks = [pool.submit(check_memory_slot, db_uri=uri, project_key=project, slot="rules") for _ in range(2)]
        for check in checks:
            check.result()
    (tier / "rules.md").write_bytes(b"Edit while quit\r\n")
    MemoryLayout(memory_root=global_tier).ensure_layout([])
    capture_outside_slots(db_uri=uri)
    assert [(v[1], v[3]) for v in _history(uri=uri) if v[0] == ""] == [
        ("lessons", b""), ("profile", b""), ("rules", b""),
    ]
    (global_tier / "profile.md").write_bytes(b"Profile")
    for _ in range(2):
        capture_outside_slots(db_uri=uri)
    external = {"kind": "external"}
    assert _history(uri=uri) == [
        ("", "lessons", 1, b"", external),
        ("", "profile", 1, b"", external),
        ("", "profile", 2, b"Profile", external),
        ("", "rules", 1, b"", external),
        (project, "rules", 1, b"First\r\n", external),
        (project, "rules", 2, b"Edit while quit\r\n", external),
    ]
    (global_tier / "profile.md").write_bytes(b"")
    check_memory_slot(db_uri=uri, project_key="", slot="profile")
    assert _history(uri=uri)[3] == ("", "profile", 3, b"", external)


@pytest.mark.parametrize("link", ["global-tier", "project-ancestor", "slot"])
def test_unreadable_link_keeps_previous_slot_version(slots, tmp_path, link):
    uri, project, tier, global_tier = slots
    key, directory = ("", global_tier) if link == "global-tier" else (project, tier)
    directory.mkdir(parents=True)
    path = directory / "rules.md"
    path.write_text("Original")
    capture_outside_slots(db_uri=uri)
    saved = _history(uri=uri)
    assert len(saved) == 1
    target = tmp_path / "unrelated"
    target.mkdir()
    if link == "slot":
        path.rename(directory / "original")
        (target / "other.md").write_text("Other")
        path.symlink_to(target / "other.md")
    elif link == "project-ancestor":
        directory.parent.rename(directory.parent.with_name("old"))
        (target / "memory").mkdir()
        (target / "memory/rules.md").write_text("Other")
        directory.parent.symlink_to(target, target_is_directory=True)
    else:
        directory.rename(directory.with_name("old"))
        (target / "rules.md").write_text("Other")
        directory.symlink_to(target, target_is_directory=True)
    assert memory_tier_exists(directory=directory, project_key=key) == (link == "slot")
    check_memory_slot(db_uri=uri, project_key=key, slot="rules")
    capture_outside_slots(db_uri=uri)
    assert _history(uri=uri) == saved


@pytest.mark.skipif(os.geteuid() == 0, reason="root lists a folder whatever its mode")
def test_an_unreadable_repository_folder_hides_only_itself(slots, caplog):
    uri, project, tier, global_tier = slots
    facts = global_tier / "repositories" / "github.com" / "mindsdb" / "cowork-server" / "lessons.md"
    facts.parent.mkdir(parents=True)
    facts.write_text("- Run uv sync --locked before pytest.\n")
    # A folder another account made, such as one a sudo command left, which this account can't list.
    locked = global_tier / "repositories" / "gitlab.com"
    locked.mkdir()
    locked.chmod(0)
    try:
        with caplog.at_level(logging.WARNING):
            assert repository_tier_keys() == ["repo:github.com/mindsdb/cowork-server"]
            assert memory_watch_targets(db_uri=uri)[facts] == ("repo:github.com/mindsdb/cowork-server", "lessons")
            # The sidecar's start still recovers the readable tier's outside edit.
            capture_outside_slots(db_uri=uri)
    finally:
        locked.chmod(0o700)
    assert [v[:3] for v in _history(uri=uri) if v[0].startswith("repo:")] == [
        ("repo:github.com/mindsdb/cowork-server", "lessons", 1)]
    warned = [record for record in caplog.records
              if record.name == "cowork.factory.repository_memory" and record.levelno == logging.WARNING]
    assert warned and {(record.getMessage(), record.folder) for record in warned} == {
        ("Skipping an unreadable repository memory folder", "gitlab.com")}


def test_a_repository_folder_that_fails_to_open_for_another_reason_still_raises(slots, monkeypatch):
    uri, project, tier, global_tier = slots
    (global_tier / "repositories" / "github.com").mkdir(parents=True)

    def failing(*args, **kwargs):
        raise OSError(errno.EIO, "Input/output error")

    # Only a folder that isn't there or can't be read holds no tier; a failed read is never an empty one.
    monkeypatch.setattr(repository_memory, "opened_subdir_nofollow", failing)
    with pytest.raises(OSError) as raised:
        repository_tier_keys()
    assert raised.value.errno == errno.EIO


def test_project_only_names_the_single_working_agent_of_the_current_owner(slots, monkeypatch):
    uri, project, tier, global_tier = slots
    monkeypatch.setenv("COWORK_FACTORY_OWNER_USER_ID", "owner")
    tier.mkdir(parents=True)
    global_tier.mkdir()
    with write_transaction(db_uri=uri) as db:
        for name, owner, key, state in (
            ("build", "owner", project, "working"), ("starting", "owner", project, "starting"),
            ("elsewhere", "owner", "another", "working"), ("someone", "another", project, "working"),
        ):
            db.add(FactorySessionRow(session_id=name, user_id=owner, project_id=key,
                                     projection={"name": name, "state": state}))
    (tier / "rules.md").write_text("Project")
    (global_tier / "rules.md").write_text("Global")
    capture_outside_slots(db_uri=uri)
    assert [v[-1] for v in _history(uri=uri)] == [{"kind": "external"}, {"kind": "external", "id": "build"}]
    with write_transaction(db_uri=uri) as db:
        db.add(FactorySessionRow(session_id="review", user_id="owner", project_id=project,
                                 projection={"name": "Review", "state": "working"}))
    (tier / "rules.md").write_text("Updated")
    check_memory_slot(db_uri=uri, project_key=project, slot="rules")
    assert _history(uri=uri)[-1][-1] == {"kind": "external"}


def test_project_changes_refresh_registration_after_commit(slots, tmp_path):
    uri, project, tier, _ = slots
    calls = []
    engine = app_db.get_engine(uri)
    # A real project delete cascades to the app's project children.
    SQLModel.metadata.create_all(engine)
    with track_memory_projects(db_uri=uri, refresh=lambda: calls.append("refresh")):
        # Request units bind the Session to a Connection from the app's pool.
        with engine.connect() as conn, Session(bind=conn) as db:
            row = db.get_one(Project, UUID(project))
            row.path = str(tmp_path / "ignored")
            db.flush()
            db.rollback()
            db.commit()
            assert calls == []
            savepoint = db.begin_nested()
            row.path = str(tmp_path / "rolled-back")
            db.flush()
            savepoint.rollback()
            db.commit()
            assert calls == []
            with db.begin_nested():
                row.path = str(tmp_path / "relocated")
            assert calls == []
            db.commit()
            assert calls == ["refresh"]
            row.display_name = "Same folder"
            db.commit()
            assert calls == ["refresh"]
            new = Project(name="new", path=str(tmp_path / "new"))
            db.add(new)
            db.commit()
            db.delete(new)
            db.commit()
            assert calls == ["refresh"] * 3
            # The app's default-project path repair also uses a direct UPDATE.
            db.execute(update(Project).where(Project.id == UUID(project)).values(path=str(tmp_path / "repaired")))
            db.commit()
            assert calls == ["refresh"] * 4
    assert tier / "rules.md" not in memory_watch_targets(db_uri=uri)


def test_transient_slot_reads_reach_the_watchers_retry_path(slots, monkeypatch):
    import errno
    from cowork.harnesses.memory.store import MemoryStore

    uri, project, tier, _ = slots
    tier.mkdir(parents=True)
    (tier / "rules.md").write_text("retry this edit")

    def busy(**_):
        raise OSError(errno.EMFILE, "temporarily out of handles")

    with monkeypatch.context() as patch:
        patch.setattr(MemoryStore, "read_version_bytes", lambda self, **kwargs: busy(**kwargs))
        with pytest.raises(OSError) as caught:
            check_memory_slot(db_uri=uri, project_key=project, slot="rules")
        assert caught.value.errno == errno.EMFILE
    check_memory_slot(db_uri=uri, project_key=project, slot="rules")
    assert [row[3] for row in _history(uri=uri)] == [b"retry this edit"]
