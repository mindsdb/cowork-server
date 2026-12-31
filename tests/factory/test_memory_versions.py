from datetime import UTC, datetime, timedelta

import pytest
from sqlmodel import select

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_records import Ask, RuleItem, ask_row
from cowork.factory.launch_memory import memory_project_path
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.memory_versions import publish_rule_slots, recover_pending_rule_slots, save_rule_items, saved_rule_exists, undo_rule_items
from cowork.factory.models import MemoryRuleQuote, MemorySlotVersion, PageBlobRow
from cowork.factory.write_path import read_transaction, write_transaction

NOW = datetime(2026, 12, 6, 10, tzinfo=UTC)


def _ask(*, project: str, ask_id: str):
    return ask_row(ask=Ask(ask_id=ask_id, kind="rule_proposal", session_id="build", summary="Rules",
                           answerable_in=["inbox"]), source="sidecar", user_id="owner", project_id=project)


def _item(*, text="Use draft PRs.", quote="please open drafts", scope="project", decision="edit"):
    return RuleItem(slot="rules", scope=scope, rule_kind="always", text=text, quote=quote,
                    quote_turn_id="turn-1", decision=decision)


@pytest.fixture
def versions(factory_home, factory_work_item_project):
    run_factory_migrations(db_uri=factory_home.db_uri)
    with read_transaction(db_uri=factory_home.db_uri) as db:
        project_path = memory_project_path(session=db, project_id=factory_work_item_project)
    slot = project_path / ".anton" / "memory" / "rules.md"
    slot.parent.mkdir(parents=True)
    return factory_home.db_uri, _ask(project=factory_work_item_project, ask_id="rules-1"), slot


def _save(uri, ask, items):
    with write_transaction(db_uri=uri) as db:
        save_rule_items(session=db, db_uri=uri, ask=ask, items=items, at=NOW)


def test_save_retains_exact_external_bytes_and_quote_and_undo_appends_a_version(versions):
    uri, ask, slot = versions
    original = b"## Always\r\n- Old rule.\r\n"
    slot.write_bytes(original)
    _save(uri, ask, [_item(), _item(text="No change", decision="drop")])
    assert slot.read_bytes() == original
    recover_pending_rule_slots(db_uri=uri)
    assert slot.read_bytes() == b"## Always\r\n- Use draft PRs.\r\n- Old rule.\r\n"
    with write_transaction(db_uri=uri) as db:
        assert saved_rule_exists(session=db, db_uri=uri, project_id=ask.project_id, scope="project",
                                 slot="rules", text="Use draft PRs.", at=NOW + timedelta(seconds=1))
        undo_rule_items(session=db, db_uri=uri, ask=ask, at=NOW)
    recover_pending_rule_slots(db_uri=uri)
    recover_pending_rule_slots(db_uri=uri)
    assert slot.read_bytes() == original
    with read_transaction(db_uri=uri) as db:
        version_rows = db.exec(select(MemorySlotVersion).order_by(MemorySlotVersion.version)).all()
        assert [(v.version, v.restored_from, v.actor["kind"]) for v in version_rows] == [
            (1, None, "external"), (2, None, "user"), (3, 1, "user"),
        ]
        quote = db.exec(select(MemoryRuleQuote)).one()
        assert (quote.version, quote.quote, quote.turn_id, quote.updated_at) == (
            2, "please open drafts", "turn-1", NOW + timedelta(seconds=1),
        )
        assert len(db.exec(select(PageBlobRow)).all()) == 2


def test_outside_edit_after_commit_survives_recovery_and_next_save(versions):
    from cowork.factory.memory_watch import capture_outside_slots, check_memory_slot

    uri, ask, slot = versions
    _save(uri, ask, [_item()])
    slot.write_bytes(b"outside edit")
    check_memory_slot(db_uri=uri, project_key=ask.project_id, slot="rules")
    capture_outside_slots(db_uri=uri)
    with read_transaction(db_uri=uri) as db:
        staged = db.exec(select(MemorySlotVersion).where(MemorySlotVersion.ask_id == ask.ask_id)).one()
        assert staged.publish_from == ""
        assert len(db.exec(select(MemorySlotVersion)).all()) == 2
    recover_pending_rule_slots(db_uri=uri)
    assert slot.read_bytes() == b"outside edit"
    _save(uri, _ask(project=ask.project_id, ask_id="next"), [_item(text="Report test results.")])
    recover_pending_rule_slots(db_uri=uri)
    assert slot.read_text() == "outside edit\n## Always\n- Report test results.\n"
    with read_transaction(db_uri=uri) as db:
        assert [v.actor["kind"] for v in db.exec(select(MemorySlotVersion).order_by(MemorySlotVersion.version))] == [
            "external", "user", "external", "user",
        ]


def test_newer_card_and_outside_edit_are_preserved(versions):
    uri, first, slot = versions
    _save(uri, first, [_item()])
    recover_pending_rule_slots(db_uri=uri)
    slot.write_text("external edit")
    second = _ask(project=first.project_id, ask_id="rules-2")
    _save(uri, second, [_item(text="Keep the existing review.")])
    recover_pending_rule_slots(db_uri=uri)
    with pytest.raises(AskError, match="memory_slot_changed"), write_transaction(db_uri=uri) as db:
        undo_rule_items(session=db, db_uri=uri, ask=first, at=NOW)
    with write_transaction(db_uri=uri) as db:
        undo_rule_items(session=db, db_uri=uri, ask=second, at=NOW)
    recover_pending_rule_slots(db_uri=uri)
    assert slot.read_text() == "external edit"


def test_global_rule_has_one_head_across_projects_and_drop_alone_never_versions(versions):
    uri, first, slot = versions
    _save(uri, first, [_item(decision="drop")])
    assert not slot.exists()
    _save(uri, first, [_item(scope="global")])
    recover_pending_rule_slots(db_uri=uri)
    other = _ask(project="another-project", ask_id="rules-2")
    _save(uri, other, [_item(scope="global", text="Add unit tests.")])
    recover_pending_rule_slots(db_uri=uri)
    with read_transaction(db_uri=uri) as db:
        assert [(v.project_key, v.version) for v in db.exec(select(MemorySlotVersion).order_by(
            MemorySlotVersion.version))] == [("", 1), ("", 2), ("", 3)]


def test_unreadable_slot_fails_without_publishing_other_slots(versions):
    from cowork.factory.memory_watch import capture_outside_slots, check_memory_slot

    uri, ask, slot = versions
    slot.write_bytes(b"\xff")
    capture_outside_slots(db_uri=uri)
    check_memory_slot(db_uri=uri, project_key=ask.project_id, slot="rules")
    with pytest.raises(AskError, match="memory_slot_unreadable"):
        _save(uri, ask, [_item(scope="global"), _item()])
    recover_pending_rule_slots(db_uri=uri)
    with read_transaction(db_uri=uri) as db:
        assert not db.exec(select(MemorySlotVersion)).all()
    assert slot.read_bytes() == b"\xff"


def test_startup_recovers_other_slots_while_a_project_is_unavailable(versions, monkeypatch):
    from cowork.factory import memory_versions

    uri, ask, slot = versions
    _save(uri, ask, [_item()])
    global_ask = _ask(project=ask.project_id, ask_id="global-card")
    _save(uri, global_ask, [_item(scope="global")])
    with monkeypatch.context() as unavailable:
        unavailable.setattr(memory_versions, "memory_project_path", lambda **_: None)
        publish_rule_slots(db_uri=uri, ask_id=global_ask.ask_id)
        with pytest.raises(AskError, match="memory_project_unavailable"):
            publish_rule_slots(db_uri=uri, ask_id=ask.ask_id)
        recover_pending_rule_slots(db_uri=uri)
        assert not slot.exists()
    recover_pending_rule_slots(db_uri=uri)
    assert "Use draft PRs." in slot.read_text()


def test_replace_recognizes_existing_anton_metadata_and_rechecks_on_save(versions):
    uri, ask, slot = versions
    previous = b"## Never\n- Push directly. <!-- confidence:high source:user -->\n"
    slot.write_bytes(previous)
    replacement = _item().model_copy(update={"replaces": "Push directly."})
    _save(uri, ask, [replacement])
    recover_pending_rule_slots(db_uri=uri)
    assert "Push directly." not in slot.read_text()
    assert "Use draft PRs." in slot.read_text()
    with pytest.raises(AskError, match="replaced_rule_changed"):
        _save(uri, _ask(project=ask.project_id, ask_id="other"), [replacement])


@pytest.mark.parametrize("first_kind, second_kind", [("always", "never"), ("never", "always")])
def test_opposite_proposals_on_two_open_cards_cannot_overwrite_an_approved_heading(versions, first_kind, second_kind):
    uri, first, slot = versions
    _save(uri, first, [_item().model_copy(update={"rule_kind": first_kind})])
    publish_rule_slots(db_uri=uri, ask_id=first.ask_id)
    second = _ask(project=first.project_id, ask_id="second")
    with pytest.raises(AskError, match="replaced_rule_changed"):
        _save(uri, second, [_item().model_copy(update={"rule_kind": second_kind})])
    assert slot.read_text() == f"## {first_kind.title()}\n- Use draft PRs.\n"


def test_profile_recognizes_existing_plain_and_bulleted_facts(versions, factory_home, monkeypatch):
    uri, ask, _ = versions
    directory = factory_home.home / "profile-memory"
    monkeypatch.setenv("COWORK_MEMORY_DIR", str(directory))
    get_app_settings.cache_clear()
    directory.mkdir()
    (directory / "profile.md").write_text("# Profile\nLikes purple.\n- Uses draft PRs.\n")
    with write_transaction(db_uri=uri) as db:
        for fact in ("Likes purple.", "Uses draft PRs."):
            assert saved_rule_exists(session=db, db_uri=uri, project_id=ask.project_id,
                                     scope="global", slot="profile", text=fact, at=NOW) == NOW


def test_publication_waits_for_the_canonical_posix_slot_writer(versions):
    fcntl = pytest.importorskip("fcntl")
    from anton.core.memory.hippocampus import writer_lock_name

    uri, ask, slot = versions
    _save(uri, ask, [_item()])
    with slot.with_name(writer_lock_name(slot.name)).open("a") as editor:
        fcntl.flock(editor.fileno(), fcntl.LOCK_EX)
        with pytest.raises(AskError, match="memory_publication_failed") as unavailable:
            publish_rule_slots(db_uri=uri, ask_id=ask.ask_id)
        assert unavailable.value.status_code == 503 and not slot.exists()
    publish_rule_slots(db_uri=uri, ask_id=ask.ask_id)
    assert slot.read_text() == "## Always\n- Use draft PRs.\n"


@pytest.mark.parametrize("first_kind, second_kind", [("never", "when"), ("when", "never")])
def test_saved_kind_change_invalidates_an_open_replacement_of_the_previous_heading(versions, first_kind, second_kind):
    uri, first, slot = versions
    slot.write_text("## Always\n- Use draft PRs.\n")
    item = _item().model_copy(update={"replaces": "Use draft PRs.", "replaces_kind": "always"})
    _save(uri, first, [item.model_copy(update={"rule_kind": first_kind})])
    publish_rule_slots(db_uri=uri, ask_id=first.ask_id)
    second = _ask(project=first.project_id, ask_id="second")
    with pytest.raises(AskError, match="replaced_rule_changed"):
        _save(uri, second, [item.model_copy(update={"rule_kind": second_kind})])
    assert slot.read_text() == f"## Always\n## {first_kind.title()}\n- Use draft PRs.\n"


@pytest.mark.parametrize("existed", [False, True], ids=["absent", "empty-file"])
def test_pending_versions_distinguish_missing_and_empty_slots_on_replay(versions, monkeypatch, existed):
    from hashlib import sha256

    from cowork.common import paths

    uri, ask, slot = versions
    if existed:
        slot.write_bytes(b"")
    _save(uri, ask, [_item()])
    with read_transaction(db_uri=uri) as db:
        staged = db.exec(select(MemorySlotVersion).where(MemorySlotVersion.ask_id == ask.ask_id)).one()
        assert staged.publish_from == (sha256(b"").hexdigest() if existed else "")
    desired = b"## Always\n- Use draft PRs.\n"
    publishes = []
    exclusive = paths.dir_publish_exclusively

    def simultaneous_identical_create(*, root, stage, name):
        publishes.append(name)
        with slot.open("xb") as editor:
            editor.write(desired)
        exclusive(root=root, stage=stage, name=name)

    monkeypatch.setattr(paths, "dir_publish_exclusively", simultaneous_identical_create)
    recover_pending_rule_slots(db_uri=uri)
    recover_pending_rule_slots(db_uri=uri)
    assert publishes == ([] if existed else ["rules.md"])
    assert slot.read_bytes() == desired
    with read_transaction(db_uri=uri) as db:
        staged = db.exec(select(MemorySlotVersion).where(MemorySlotVersion.ask_id == ask.ask_id)).one()
        assert staged.publish_from is None
