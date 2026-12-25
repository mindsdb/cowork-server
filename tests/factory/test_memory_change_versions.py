import os
import stat
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from uuid import UUID

import pytest
from sqlmodel import select

from cowork.common.settings import get_app_settings
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_records import Ask, RuleItem, ask_from_row, ask_row
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES
from cowork.factory.memory_change_asks import REMOVED_KEPT, REMOVED_SLOT, read_diff
from cowork.factory.memory_change_versions import memory_change_base, publish_memory_revert, stage_memory_change
from cowork.factory.memory_versions import _version, publish_rule_slots, recover_pending_rule_slots, save_rule_items
from cowork.factory.memory_watch import capture_outside_slots, check_memory_slot, memory_watch_targets
from cowork.factory.models import AskRow, MemorySlotVersion, PageBlobRow
from cowork.factory.watched_files import MANAGED_PROJECT_KEY
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.project import Project


@pytest.fixture
def project_slot(factory_home, factory_work_item_project, monkeypatch):
    monkeypatch.setenv("COWORK_FACTORY_OWNER_USER_ID", "owner")
    run_factory_migrations(db_uri=factory_home.db_uri)
    with read_transaction(db_uri=factory_home.db_uri) as db:
        project = db.get_one(Project, UUID(factory_work_item_project))
    path = Path(project.path) / ".anton" / "memory" / "rules.md"
    path.parent.mkdir(parents=True)
    return factory_home.db_uri, factory_work_item_project, path


def _cards(uri):
    with read_transaction(db_uri=uri) as db:
        return db.exec(select(AskRow).where(AskRow.kind == "memory_change").order_by(AskRow.opened_seq)).all()


def _history(uri, key):
    with read_transaction(db_uri=uri) as db:
        history = db.exec(select(MemorySlotVersion).where(
            MemorySlotVersion.project_key == key, MemorySlotVersion.slot == "rules",
        ).order_by(MemorySlotVersion.version)).all()
        return [(v, db.get_one(PageBlobRow, v.sha256).body) for v in history]


def _stage(uri, ask_id, revision, decision):
    with write_transaction(db_uri=uri) as db:
        row = db.get_one(AskRow, ask_id)
        return stage_memory_change(session=db, row=row, decision=decision, external_version_id=str(revision),
                                   at=datetime.now(UTC))


def _outside(uri, key, path, first, second):
    path.write_bytes(first)
    capture_outside_slots(db_uri=uri)
    assert not _cards(uri)
    path.write_bytes(second)
    check_memory_slot(db_uri=uri, project_key=key, slot="rules")
    (card,) = _cards(uri)
    assert card.state == "open"
    return card.ask_id


def _rule(key, ask_id):
    return ask_row(ask=Ask(ask_id=ask_id, kind="rule_proposal", summary="Rules", answerable_in=["inbox"]),
                   source="sidecar", user_id="owner", project_id=key)


def test_reviewed_bytes_required_then_keep_and_revert_use_exact_versions(project_slot):
    uri, key, slot = project_slot
    first, second, third = b"initial\r\n", b"second  \r\n", b"third\t \r\n"
    ask_id = _outside(uri, key, slot, first, second)
    # The second edit reaches the file before its watcher notification.
    slot.write_bytes(third)
    assert _stage(uri, ask_id, 2, "keep") == "stale"
    (card,) = _cards(uri)
    assert card.ask_id == ask_id and card.memory_change["external_version_id"] == "3"
    assert _stage(uri, ask_id, 3, "keep") == "kept"
    assert slot.read_bytes() == third
    version, body = _history(uri, key)[-1]
    assert (version.actor, version.restored_from, version.summary, body) == (
        {"kind": "user", "id": "owner"}, 3, "Outside edit, kept by you", third,
    )
    slot.write_bytes(b"changed while quit\n")
    capture_outside_slots(db_uri=uri)
    _, next_card = _cards(uri)
    assert next_card.ask_id != ask_id
    assert _stage(uri, next_card.ask_id, 5, "revert") == "pending"
    recover_pending_rule_slots(db_uri=uri)
    recover_pending_rule_slots(db_uri=uri)
    capture_outside_slots(db_uri=uri)
    history = _history(uri, key)
    assert slot.read_bytes() == third and len(history) == 6
    assert history[-1][0].restored_from == 4 and history[-1][1] == third
    assert [c.state for c in _cards(uri)] == ["answered", "answered"]


@pytest.mark.parametrize("crash_after_file", [False, True])
def test_pending_revert_recovers_to_adopted_snapshot_only_once(project_slot, crash_after_file):
    uri, key, slot = project_slot
    original = b"initial snapshot \r\n"
    ask_id = _outside(uri, key, slot, original, b"outside")
    assert _stage(uri, ask_id, 2, "revert") == "pending"
    (pending,) = _cards(uri)
    assert ask_from_row(row=pending).memory_change.revert_pending
    if crash_after_file:
        # The file was replaced, but the sidecar exited before its SQLite transaction committed.
        slot.write_bytes(original)
        check_memory_slot(db_uri=uri, project_key=key, slot="rules")
        assert _cards(uri)[0].state == "answered"
    recover_pending_rule_slots(db_uri=uri)
    publish_memory_revert(db_uri=uri, ask_id=ask_id)
    versions = _history(uri, key)
    assert len(versions) == 3 and slot.read_bytes() == original
    assert versions[0][0].actor["kind"] == "external"
    assert versions[-1][0].restored_from == 1


@pytest.mark.parametrize("crash_after_file", [False, True])
def test_rule_save_waits_for_a_pending_revert_then_appends_to_the_restored_bytes(project_slot, crash_after_file):
    uri, key, slot = project_slot
    original = b"initial\n"
    ask_id = _outside(uri, key, slot, original, b"outside\n")
    assert _stage(uri, ask_id, 2, "revert") == "pending"
    if crash_after_file:
        # The restore reached the file, but its SQLite transaction did not commit.
        slot.write_bytes(original)
    item = RuleItem(slot="rules", scope="project", rule_kind="always", text="Review changes.", decision="save")
    with pytest.raises(AskError, match="memory_publication_pending"):
        with write_transaction(db_uri=uri) as db:
            save_rule_items(session=db, db_uri=uri, ask=_rule(key, "rule"), items=[item], at=datetime.now(UTC))
    (card,) = _cards(uri)
    assert card.state == "open" and card.memory_change["pending_revert_at"]
    assert [v.actor["kind"] for v, _ in _history(uri, key)] == ["external", "external"]
    publish_memory_revert(db_uri=uri, ask_id=ask_id)
    (card,) = _cards(uri)
    assert (card.state, card.decision) == ("answered", "revert") and slot.read_bytes() == original
    with write_transaction(db_uri=uri) as db:
        save_rule_items(session=db, db_uri=uri, ask=_rule(key, "rule"), items=[item], at=datetime.now(UTC))
    publish_rule_slots(db_uri=uri, ask_id="rule")
    assert slot.read_bytes().startswith(original) and b"Review changes." in slot.read_bytes()
    assert b"outside" not in slot.read_bytes() and len(_cards(uri)) == 1


def test_later_edit_prevents_publication_and_refreshes_same_card(project_slot):
    uri, key, slot = project_slot
    ask_id = _outside(uri, key, slot, b"initial", b"outside")
    assert _stage(uri, ask_id, 2, "revert") == "pending"
    slot.write_bytes(b"unreviewed")
    with pytest.raises(AskError, match="memory_change_updated"):
        publish_memory_revert(db_uri=uri, ask_id=ask_id)
    recover_pending_rule_slots(db_uri=uri)
    (card,) = _cards(uri)
    assert card.ask_id == ask_id and card.state == "open" and card.memory_change["external_version_id"] == "3"
    assert slot.read_bytes() == b"unreviewed"
    assert [v.actor["kind"] for v, _ in _history(uri, key)] == ["external"] * 3
    assert _stage(uri, ask_id, 3, "keep") == "kept"


def test_pre_save_capture_opens_card_then_successful_rule_publication_supersedes_it(project_slot):
    uri, key, slot = project_slot
    slot.write_bytes(b"initial\n")
    capture_outside_slots(db_uri=uri)
    slot.write_bytes(b"outside\n")
    rule = ask_row(ask=Ask(ask_id="rule", kind="rule_proposal", summary="Rules", answerable_in=["inbox"]),
                   source="sidecar", user_id="owner", project_id=key)
    item = RuleItem(slot="rules", scope="project", rule_kind="always", text="Review changes.", decision="save")
    with write_transaction(db_uri=uri) as db:
        save_rule_items(session=db, db_uri=uri, ask=rule, items=[item], at=datetime.now(UTC))
    (card,) = _cards(uri)
    assert card.state == "open" and slot.read_bytes() == b"outside\n"
    publish_rule_slots(db_uri=uri, ask_id="rule")
    assert _cards(uri)[0].state == "withdrawn" and b"Review changes." in slot.read_bytes()
    slot.write_bytes(b"another outside edit")
    check_memory_slot(db_uri=uri, project_key=key, slot="rules")
    first, second = _cards(uri)
    assert first.state == "withdrawn" and second.ask_id != first.ask_id and second.state == "open"
    with read_transaction(db_uri=uri) as db:
        version = db.get_one(MemorySlotVersion, (key, "rules", 4))
        assert memory_change_base(session=db, external=version).version == 3


def test_managed_watch_start_and_keep_create_no_directory_entries(project_slot, monkeypatch, tmp_path, request):
    uri, _, _ = project_slot
    managed = tmp_path / "operator"
    tier = managed / "memory"
    tier.mkdir(parents=True)
    monkeypatch.setenv("COWORK_MANAGED_DIR", str(managed))
    get_app_settings.cache_clear()
    slot = tier / "rules.md"
    slot.write_bytes(b"initial managed\r\n")
    assert memory_watch_targets(db_uri=uri)[slot] == (MANAGED_PROJECT_KEY, "rules")
    capture_outside_slots(db_uri=uri)
    assert not _cards(uri)
    slot.write_bytes(b"operator changed this \r\n")
    parent_entries = set(managed.iterdir())
    tier_entries = set(tier.iterdir())
    if os.name == "posix":
        for entry, mode in ((managed, 0o555), (tier, 0o555), (slot, 0o444)):
            request.addfinalizer(partial(entry.chmod, stat.S_IMODE(entry.stat().st_mode)))
            entry.chmod(mode)
    # Both startup and a subsequent watcher event read the operator's write-protected tier.
    capture_outside_slots(db_uri=uri)
    check_memory_slot(db_uri=uri, project_key=MANAGED_PROJECT_KEY, slot="rules")
    (card,) = _cards(uri)
    assert card.memory_change["scope"] == "managed"
    with pytest.raises(AskError, match="read_only_scope"):
        _stage(uri, card.ask_id, 2, "revert")
    before = slot.stat()
    assert _stage(uri, card.ask_id, 2, "keep") == "kept"
    after = slot.stat()
    assert (after.st_ino, after.st_mtime_ns, after.st_size) == (before.st_ino, before.st_mtime_ns, before.st_size)
    assert set(managed.iterdir()) == parent_entries == {tier}
    assert set(tier.iterdir()) == tier_entries == {slot}
    version, body = _history(uri, MANAGED_PROJECT_KEY)[-1]
    assert (version.actor["kind"], version.restored_from, body) == ("user", 2, slot.read_bytes())


def test_unchanged_start_binds_an_edit_captured_before_sign_in(project_slot, monkeypatch):
    uri, key, slot = project_slot
    monkeypatch.setenv("COWORK_FACTORY_OWNER_USER_ID", "")
    slot.write_bytes(b"adopted")
    capture_outside_slots(db_uri=uri)
    slot.write_bytes(b"outside before sign-in")
    capture_outside_slots(db_uri=uri)
    assert not _cards(uri)
    monkeypatch.setenv("COWORK_FACTORY_OWNER_USER_ID", "owner")
    capture_outside_slots(db_uri=uri)
    capture_outside_slots(db_uri=uri)
    (card,) = _cards(uri)
    assert card.user_id == "owner" and card.memory_change["external_version_id"] == "2"
    assert len(_history(uri, key)) == 2

@pytest.mark.parametrize("managed", [False, True])
def test_absence_moves_the_open_card_to_the_removal_and_a_recreated_file_is_reviewed(
    project_slot, monkeypatch, tmp_path, managed,
):
    uri, key, slot = project_slot
    if managed:
        root = tmp_path / "managed"
        monkeypatch.setenv("COWORK_MANAGED_DIR", str(root))
        get_app_settings.cache_clear()
        key, slot = MANAGED_PROJECT_KEY, root / "memory" / "rules.md"
        slot.parent.mkdir(parents=True)
    ask_id = _outside(uri, key, slot, b"original", b"outside")
    slot.write_bytes(bytes([255]))
    check_memory_slot(db_uri=uri, project_key=key, slot="rules")
    assert _cards(uri)[0].state == "open"
    slot.unlink()
    capture_outside_slots(db_uri=uri)
    (card,) = _cards(uri)
    assert (card.ask_id, card.state, card.memory_change["external_version_id"]) == (ask_id, "open", "3")
    assert card.memory_change["removed"] and not slot.exists()
    slot.write_bytes(b"outside")
    check_memory_slot(db_uri=uri, project_key=key, slot="rules")
    (card,) = _cards(uri)
    assert (card.ask_id, card.state, card.memory_change["external_version_id"]) == (ask_id, "open", "4")
    assert "removed" not in card.memory_change


def test_pre_save_refuses_invalid_utf8_without_creating_a_version(project_slot):
    uri, key, slot = project_slot
    slot.write_bytes(b"valid")
    capture_outside_slots(db_uri=uri)
    slot.write_bytes(bytes([255]))
    rule = ask_row(ask=Ask(ask_id="rule", kind="rule_proposal", summary="Rules", answerable_in=["inbox"]),
                   source="sidecar", user_id="owner", project_id=key)
    item = RuleItem(slot="rules", scope="project", rule_kind="always", text="Review changes.", decision="save")
    with pytest.raises(AskError, match="memory_slot_unreadable"):
        with write_transaction(db_uri=uri) as db:
            save_rule_items(session=db, db_uri=uri, ask=rule, items=[item], at=datetime.now(UTC))
    assert slot.read_bytes() == bytes([255]) and len(_history(uri, key)) == 1 and not _cards(uri)


def test_busy_startup_leaves_legacy_capture_for_watcher(project_slot, monkeypatch):
    import sqlite3
    from sqlalchemy.exc import OperationalError
    from cowork.factory import memory_change_versions
    from cowork.factory.library_watcher import LibraryWatcher

    uri, key, slot = project_slot
    monkeypatch.setenv("COWORK_FACTORY_OWNER_USER_ID", "")
    slot.write_text("before")
    capture_outside_slots(db_uri=uri)
    slot.write_text("after")
    capture_outside_slots(db_uri=uri)
    with write_transaction(db_uri=uri) as db:
        db.get_one(MemorySlotVersion, (key, "rules", 2)).summary = None
    monkeypatch.setenv("COWORK_FACTORY_OWNER_USER_ID", "owner")

    def busy(**kwargs):
        cause = sqlite3.OperationalError("database is locked")
        cause.sqlite_errorcode = sqlite3.SQLITE_BUSY
        raise OperationalError("BEGIN IMMEDIATE", (), cause)

    with monkeypatch.context() as patch:
        patch.setattr(memory_change_versions, "_head", busy)
        capture_outside_slots(db_uri=uri)
        assert not _cards(uri)
    LibraryWatcher(db_uri=uri)._discover()
    assert [row.memory_change["external_version_id"] for row in _cards(uri)] == ["2"]


def test_first_edit_after_observing_empty_global_slot_opens_card(project_slot, factory_home, monkeypatch):
    uri, _, _ = project_slot
    folder = factory_home.home / "empty-global"
    folder.mkdir()
    monkeypatch.setenv("COWORK_MEMORY_DIR", str(folder))
    get_app_settings.cache_clear()
    path = folder / "rules.md"
    path.write_bytes(b"")
    capture_outside_slots(db_uri=uri)
    assert not _cards(uri)
    path.write_bytes(b"first outside rule")
    check_memory_slot(db_uri=uri, project_key="", slot="rules")
    card, = _cards(uri)
    assert card.memory_change["initial_snapshot"] and card.memory_change["external_version_id"] == "2"
    assert _stage(uri, card.ask_id, 2, "revert") == "pending"
    publish_memory_revert(db_uri=uri, ask_id=card.ask_id)
    assert path.read_bytes() == b""


def test_upgrade_rebinds_preexisting_card_to_its_compensated_bytes(project_slot):
    uri, key, slot = project_slot
    ask_id = _outside(uri, key, slot, b"original", b"reviewed edit")
    at = datetime.now(UTC)
    with write_transaction(db_uri=uri) as db:
        card = db.get_one(AskRow, ask_id)
        card.memory_change = {k: v for k, v in card.memory_change.items() if k != "comparison_version"}
        reviewed = db.get_one(MemorySlotVersion, (key, "rules", 2))
        reviewed.actor = {"kind": "external", "id": "original-writer"}
        abandoned = _version(session=db, key=key, slot="rules", prior=reviewed, body=b"partial save", at=at,
                             ask=_rule(key, "rule"))
        abandoned.summary, abandoned.ask_id = "Superseded decision for rule", None
        _version(session=db, key=key, slot="rules", prior=abandoned, body=slot.read_bytes(), at=at)
    capture_outside_slots(db_uri=uri)
    capture_outside_slots(db_uri=uri)
    (card,) = _cards(uri)
    assert card.ask_id == ask_id and card.memory_change["external_version_id"] == "4"
    assert _history(uri, key)[-1][0].actor == {"kind": "external", "id": "original-writer"}
    assert _stage(uri, ask_id, 4, "revert") == "pending"
    publish_memory_revert(db_uri=uri, ask_id=ask_id)
    assert slot.read_bytes() == b"original"


def test_upgrade_uses_last_published_save_for_unpinned_noninitial_card(project_slot):
    uri, key, slot = project_slot
    slot.write_bytes(b"initial\n")
    capture_outside_slots(db_uri=uri)
    at = datetime.now(UTC)
    rule = _rule(key, "interrupted")
    with write_transaction(db_uri=uri) as db:
        baseline = db.get_one(MemorySlotVersion, (key, "rules", 1))
        saved = _version(session=db, key=key, slot="rules", prior=baseline, body=b"last saved rule\n", at=at,
                         ask=_rule(key, "completed"))
        stage = _version(session=db, key=key, slot="rules", prior=saved, body=b"unpublished rule\n", at=at,
                         ask=rule, publish_from=saved.sha256)
        slot.write_bytes(b"outside change\n")
        outside = _version(session=db, key=key, slot="rules", prior=stage, body=slot.read_bytes(), at=at,
                           outside_edit=True)
        # Older journals clear publish_from before staging a replacement for the same rule decision.
        stage.publish_from = None
        _version(session=db, key=key, slot="rules", prior=outside, body=b"restaged rule\n", at=at,
                 ask=rule, publish_from=outside.sha256)
        card = db.exec(select(AskRow).where(AskRow.kind == "memory_change")).one()
        card.memory_change = {k: v for k, v in card.memory_change.items() if k != "comparison_version"}
    assert not card.memory_change["initial_snapshot"]
    full = read_diff(db_uri=uri, owner="owner", ask_id=card.ask_id, external_version_id="4")
    assert full.diff == card.memory_change["diff"] and "-last saved rule\n" in full.diff


def test_pre_save_captures_byte_identical_recreation_before_watcher(project_slot):
    uri, key, slot = project_slot
    ask_id = _outside(uri, key, slot, b"original", b"reviewed bytes\n")
    slot.unlink()
    check_memory_slot(db_uri=uri, project_key=key, slot="rules")
    slot.write_bytes(b"reviewed bytes\n")
    item = RuleItem(slot="rules", scope="project", rule_kind="always", text="Review changes.", decision="save")
    with write_transaction(db_uri=uri) as db:
        save_rule_items(session=db, db_uri=uri, ask=_rule(key, "rule"), items=[item], at=datetime.now(UTC))
    (card,) = _cards(uri)
    assert (card.ask_id, card.state, card.memory_change["external_version_id"]) == (ask_id, "open", "4")
    assert _history(uri, key)[3][1] == slot.read_bytes()
    publish_rule_slots(db_uri=uri, ask_id="rule")
    assert _cards(uri)[-1].state == "withdrawn" and b"Review changes." in slot.read_bytes()


@pytest.mark.parametrize("reviewed", [None, b"", b"reviewed bytes\n"], ids=["no-card", "empty-file", "nonempty-file"])
def test_pre_save_observes_missing_slot_before_watcher(project_slot, reviewed):
    uri, key, slot = project_slot
    if reviewed is None:
        slot.write_bytes(b"original")
        capture_outside_slots(db_uri=uri)
        ask_id = None
    else:
        ask_id = _outside(uri, key, slot, b"original", reviewed)
    slot.unlink()
    item = RuleItem(slot="rules", scope="project", rule_kind="always", text="Review changes.", decision="save")
    with write_transaction(db_uri=uri) as db:
        save_rule_items(session=db, db_uri=uri, ask=_rule(key, "rule"), items=[item], at=datetime.now(UTC))
    # A restart after staging can leave the publication pending. The card already reviews the removal.
    capture_outside_slots(db_uri=uri)
    (card,) = _cards(uri)
    assert card.state == "open" and card.memory_change["removed"]
    assert card.memory_change["external_version_id"] == ("3" if ask_id else "2") and ask_id in (None, card.ask_id)
    assert not slot.exists()
    versions = _history(uri, key)
    assert versions[-2][1] == b"" and versions[-1][0].publish_from == ""
    publish_rule_slots(db_uri=uri, ask_id="rule")
    assert b"Review changes." in slot.read_bytes()
    assert [card.state for card in _cards(uri)] == ["withdrawn"]


@pytest.mark.parametrize("decision", ["keep", "revert"])
def test_outside_removal_opens_a_card_whose_revert_restores_the_comparison(project_slot, decision):
    uri, key, slot = project_slot
    slot.write_bytes(b"original\n")
    capture_outside_slots(db_uri=uri)
    slot.unlink()
    check_memory_slot(db_uri=uri, project_key=key, slot="rules")
    check_memory_slot(db_uri=uri, project_key=key, slot="rules")
    (card,) = _cards(uri)
    assert card.state == "open" and card.memory_change["external_version_id"] == "2"
    assert ask_from_row(row=card).memory_change.removed and len(_history(uri, key)) == 2
    assert "-original\n" in read_diff(db_uri=uri, owner="owner", ask_id=card.ask_id, external_version_id="2").diff
    assert _stage(uri, card.ask_id, 2, decision) == ("kept" if decision == "keep" else "pending")
    if decision == "revert":
        publish_memory_revert(db_uri=uri, ask_id=card.ask_id)
    capture_outside_slots(db_uri=uri)
    history = _history(uri, key)
    assert len(history) == 3 and [c.state for c in _cards(uri)] == ["answered"]
    if decision == "keep":
        assert not slot.exists() and history[-1][0].summary == REMOVED_KEPT
    else:
        assert slot.read_bytes() == b"original\n" and history[-1][0].restored_from == 1


def test_removing_a_file_cowork_recorded_as_empty_opens_no_card(project_slot):
    uri, key, slot = project_slot
    slot.write_bytes(b"")
    capture_outside_slots(db_uri=uri)
    slot.unlink()
    check_memory_slot(db_uri=uri, project_key=key, slot="rules")
    assert not _cards(uri) and _history(uri, key)[-1][0].summary == REMOVED_SLOT


@pytest.mark.parametrize("reached_file", [False, True])
def test_keep_replaces_a_pending_revert_only_when_the_restore_never_reached_the_file(
    project_slot, monkeypatch, reached_file,
):
    from cowork.harnesses.memory.store import MemoryStore

    uri, key, slot = project_slot
    ask_id = _outside(uri, key, slot, b"original", b"outside")
    assert _stage(uri, ask_id, 2, "revert") == "pending"
    def immutable(self, **kwargs):
        # As with `chflags uchg`: the file can't be replaced.
        raise PermissionError("Operation not permitted")

    with monkeypatch.context() as patch:
        patch.setattr(MemoryStore, "publish_version_bytes", immutable)
        with pytest.raises(AskError, match="memory_publication_failed"):
            publish_memory_revert(db_uri=uri, ask_id=ask_id)
    if reached_file:
        # The restore was written, but the sidecar exited before its SQLite transaction committed.
        slot.write_bytes(b"original")
        with pytest.raises(AskError, match="memory_publication_pending"):
            _stage(uri, ask_id, 2, "keep")
        publish_memory_revert(db_uri=uri, ask_id=ask_id)
        assert slot.read_bytes() == b"original" and _cards(uri)[0].decision == "revert"
        return
    assert _stage(uri, ask_id, 2, "keep") == "kept"
    (card,) = _cards(uri)
    assert (card.state, card.decision, slot.read_bytes()) == ("answered", "keep", b"outside")
    assert "pending_revert_at" not in card.memory_change


@pytest.mark.parametrize("unreadable", [bytes([255]), b"x" * (LIBRARY_MAX_BODY_BYTES + 1)], ids=["not-utf8", "too-large"])
def test_revert_replaces_bytes_cowork_cannot_record(project_slot, unreadable):
    uri, key, slot = project_slot
    ask_id = _outside(uri, key, slot, b"original", b"outside")
    slot.write_bytes(unreadable)
    check_memory_slot(db_uri=uri, project_key=key, slot="rules")
    with pytest.raises(AskError, match="memory_slot_unreadable"):
        _stage(uri, ask_id, 2, "keep")
    assert _stage(uri, ask_id, 2, "revert") == "pending"
    publish_memory_revert(db_uri=uri, ask_id=ask_id)
    history = _history(uri, key)
    assert slot.read_bytes() == b"original" and len(history) == 3 and history[-1][0].restored_from == 1
    assert _cards(uri)[0].decision == "revert"


def test_deleting_a_project_withdraws_its_open_card(project_slot):
    from sqlmodel import Session, SQLModel

    from cowork.db import session as public_db
    from cowork.factory.library_watcher import LibraryWatcher

    uri, key, slot = project_slot
    ask_id = _outside(uri, key, slot, b"original", b"outside")
    engine = public_db.get_engine(uri)
    SQLModel.metadata.create_all(engine)
    with engine.connect() as conn, Session(bind=conn) as db:
        db.delete(db.get_one(Project, UUID(key)))
        db.commit()
    # Neither answer can reach a deleted project's file.
    with pytest.raises(AskError, match="memory_project_unavailable"):
        _stage(uri, ask_id, 2, "keep")
    LibraryWatcher(db_uri=uri)._discover()
    (card,) = _cards(uri)
    assert card.state == "withdrawn"
