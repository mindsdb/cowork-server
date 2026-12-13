"""A standard's file and versions: a file that appears before the first save, a link or another file in the
standards folder, a Revert's source, the save's answer, and the keys that name the standards."""

import errno
import os
import sys
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.factory import standards
from cowork.factory.library_watcher import LibraryWatcher
from cowork.factory.memory_change_asks import read_diff
from cowork.factory.memory_change_versions import publish_memory_revert, stage_memory_change
from cowork.factory.memory_versions import save_standard
from cowork.factory.memory_watch import capture_outside_slots, check_memory_slot
from cowork.factory.models import AskRow
from cowork.factory.standards import launch_standards, list_standards
from cowork.factory.standards_contract import FACTORY_STANDARD_PATH, FACTORY_STANDARDS_PATH, Standard
from cowork.factory.watched_files import MANAGED_PROJECT_KEY, STANDARDS_KEY, is_project_key, memory_tier_folder
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.harnesses.memory.registry import StandardSlot
from tests.factory.test_launch_go import OWNER
from tests.factory.test_standards import (  # noqa: F401
    BEARER,
    WINDOW,
    _standard_file,
    _versions,
    settings_client,
    standards_home,
)

needs_links = pytest.mark.skipif(sys.platform == "win32", reason="links and FIFOs need a POSIX disk")


def _cards(db_uri: str) -> list[AskRow]:
    with read_transaction(db_uri=db_uri) as db:
        return list(db.exec(select(AskRow).where(AskRow.kind == "memory_change").order_by(AskRow.opened_seq)).all())


def _row(db_uri: str, kind: StandardSlot) -> Standard:
    with read_transaction(db_uri=db_uri) as db:
        return {row.kind: row for row in list_standards(session=db)}[kind]


def _revert(db_uri: str, card: AskRow) -> None:
    with write_transaction(db_uri=db_uri) as db:
        row = db.get_one(AskRow, card.ask_id)
        assert stage_memory_change(session=db, row=row, decision="revert",
                                   external_version_id=card.memory_change["external_version_id"],
                                   at=datetime.now(UTC)) == "pending"
    publish_memory_revert(db_uri=db_uri, ask_id=card.ask_id)


def _plant(kind: StandardSlot, body: bytes) -> None:
    path = _standard_file(kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)


# A standard written before the first save.


@pytest.mark.parametrize("capture", ["at_start", "watcher"])
def test_a_standard_written_before_the_first_save_opens_a_card(standards_home, capture):
    """Before its first version a standard is empty, so a file that appears is an outside edit of it: the missing
    file is version 1, the bytes version 2, and the Keep or Revert card opens. Agents load the bytes meanwhile."""
    _plant(StandardSlot.WRITING, b"Planted register.\n")
    if capture == "at_start":
        capture_outside_slots(db_uri=standards_home)
    else:
        check_memory_slot(db_uri=standards_home, project_key=STANDARDS_KEY, slot="writing")
    assert _versions(standards_home, StandardSlot.WRITING) == [
        (1, {"kind": "external"}, None, b""),
        (2, {"kind": "external"}, None, b"Planted register.\n"),
    ]
    (card,) = _cards(standards_home)
    change = card.memory_change
    assert (card.state, change["scope"], change["slot"], change["external_version_id"]) == (
        "open", "standards", "writing", "2",
    )
    assert card.summary == "Your writing register changed outside Cowork"
    assert "+Planted register." in change["diff"]
    row = _row(standards_home, StandardSlot.WRITING)
    assert (row.text, row.source, row.source_name, row.version) == ("Planted register.\n", "outside", None, 2)


def test_revert_of_a_standard_written_before_the_first_save_empties_it(standards_home):
    _plant(StandardSlot.CODING, b"Planted coding standard.\n")
    capture_outside_slots(db_uri=standards_home)
    (card,) = _cards(standards_home)
    _revert(standards_home, card)
    assert _standard_file(StandardSlot.CODING).read_bytes() == b""
    with read_transaction(db_uri=standards_home) as db:
        assert launch_standards(session=db) == {}
    assert _cards(standards_home)[0].decision == "revert"


def test_an_empty_standard_file_before_the_first_save_opens_no_card(standards_home):
    """An empty file holds nothing an agent loads, so Cowork records it as found, with no card."""
    _plant(StandardSlot.REVIEW, b"")
    capture_outside_slots(db_uri=standards_home)
    assert _versions(standards_home, StandardSlot.REVIEW) == [(1, {"kind": "external"}, None, b"")]
    assert _cards(standards_home) == []


# A Revert's source.


def test_a_revert_keeps_the_source_of_text_typed_in_cowork(standards_home):
    save_standard(db_uri=standards_home, owner=OWNER, kind=StandardSlot.REVIEW, text="Typed in Cowork.",
                  source_name=None)
    _standard_file(StandardSlot.REVIEW).write_bytes(b"Edited elsewhere.")
    check_memory_slot(db_uri=standards_home, project_key=STANDARDS_KEY, slot="review")
    assert _row(standards_home, StandardSlot.REVIEW).source == "outside"
    (card,) = _cards(standards_home)
    _revert(standards_home, card)
    row = _row(standards_home, StandardSlot.REVIEW)
    assert (row.text, row.source, row.source_name, row.version) == ("Typed in Cowork.", "edited", None, 4)


# A link or another file in the standards folder.


@needs_links
@pytest.mark.parametrize("planted", ["link", "fifo"])
def test_a_save_replaces_a_link_or_a_fifo_at_a_standards_file_and_never_writes_through_it(
    standards_home, tmp_path, planted,
):
    notes = tmp_path / "notes" / "coding.md"
    notes.parent.mkdir()
    notes.write_bytes(b"My own notes.\n")
    path = _standard_file(StandardSlot.CODING)
    path.parent.mkdir(parents=True)
    if planted == "link":
        path.symlink_to(notes)
    else:
        os.mkfifo(path)
    listed = _row(standards_home, StandardSlot.CODING)
    assert (listed.unreadable_on_disk, listed.over_cap_on_disk, listed.version) == (True, False, None)

    saved = save_standard(db_uri=standards_home, owner=OWNER, kind=StandardSlot.CODING, text="Saved in Cowork.",
                          source_name=None)
    assert (saved.text, saved.source, saved.version, saved.unreadable_on_disk) == (
        "Saved in Cowork.", "edited", 1, False,
    )
    assert not path.is_symlink() and path.is_file() and path.read_bytes() == b"Saved in Cowork."
    assert notes.read_bytes() == b"My own notes.\n"
    assert _row(standards_home, StandardSlot.CODING) == saved


@needs_links
@pytest.mark.parametrize("folder", ["link", "file"])
def test_a_standards_folder_that_is_a_link_or_a_file_refuses_every_save(
    settings_client, standards_home, tmp_path, folder,
):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    standards_folder = _standard_file(StandardSlot.CODING).parent
    if folder == "link":
        standards_folder.symlink_to(elsewhere, target_is_directory=True)
    else:
        standards_folder.write_bytes(b"not a folder")
    path = FACTORY_STANDARD_PATH.format(kind="coding")
    for refused in (settings_client.put(path, headers=WINDOW, json={"text": "x"}),
                    settings_client.delete(path, headers=WINDOW)):
        assert (refused.status_code, refused.json()) == (409, {"detail": "standards_folder_unusable"})
    assert list(elsewhere.iterdir()) == []
    assert _versions(standards_home, StandardSlot.CODING) == []
    # The row offers no "Saving replaces it": a save refuses this folder.
    listed = settings_client.get(FACTORY_STANDARDS_PATH, headers=BEARER).json()
    assert [row["unreadable_on_disk"] for row in listed] == [False, False, False]


# The save's answer.


def test_a_save_builds_its_answer_from_what_it_wrote(standards_home, monkeypatch):
    """A read of the file for the answer could fail with the file already written, and the save would answer an
    error."""
    def read_again(**_):
        raise AssertionError("the save read the file again for its answer")

    with monkeypatch.context() as patch:
        patch.setattr(standards, "_on_disk", read_again)
        saved = save_standard(db_uri=standards_home, owner=OWNER, kind=StandardSlot.CODING, text="Typed.\n",
                              source_name="coding.md")
    assert (saved.text, saved.source, saved.source_name, saved.version) == ("Typed.\n", "imported", "coding.md", 2)
    assert _row(standards_home, StandardSlot.CODING) == saved


def test_a_save_of_ill_formed_text_is_refused_and_writes_nothing(settings_client, standards_home):
    """A JSON body can carry a lone surrogate, which no UTF-8 file can hold."""
    refused = settings_client.put(FACTORY_STANDARD_PATH.format(kind="coding"),
                                  headers={**WINDOW, "Content-Type": "application/json"},
                                  content=b'{"text": "\\ud800"}')
    assert (refused.status_code, refused.json()) == (422, {"detail": "invalid_argument"})
    assert _versions(standards_home, StandardSlot.CODING) == []
    assert not _standard_file(StandardSlot.CODING).exists()


# A standards card's diff.


def test_the_full_diff_of_a_standards_card_reads_its_versions(standards_home):
    save_standard(db_uri=standards_home, owner=OWNER, kind=StandardSlot.CODING, text="One.\n", source_name=None)
    _standard_file(StandardSlot.CODING).write_bytes(b"Two.\n")
    check_memory_slot(db_uri=standards_home, project_key=STANDARDS_KEY, slot="coding")
    (card,) = _cards(standards_home)
    answer = read_diff(db_uri=standards_home, owner=OWNER, ask_id=card.ask_id,
                       external_version_id=card.memory_change["external_version_id"])
    assert "-One.\n" in answer.diff and "+Two.\n" in answer.diff


# The keys.


def test_only_a_uuid_names_a_project_key():
    assert is_project_key(key=str(uuid4()))
    for key in ("", MANAGED_PROJECT_KEY, STANDARDS_KEY, "repo:github.com/example/app", "alpha"):
        assert not is_project_key(key=key), key


@needs_links
def test_a_project_tier_opens_from_its_project_folder_and_the_standards_tier_from_its_own(tmp_path):
    """A project's tier sits in a folder an agent can write, so no link from the project folder down is followed.
    The standards sit in Cowork's home, which is trusted, so a linked home still opens them."""
    real_home = tmp_path / "real-home"
    (real_home / "standards").mkdir(parents=True)
    home = tmp_path / "home"
    home.symlink_to(real_home, target_is_directory=True)
    with memory_tier_folder(directory=home / "standards", project_key=STANDARDS_KEY):
        pass

    project = tmp_path / "project"
    project.mkdir()
    (tmp_path / "elsewhere" / "memory").mkdir(parents=True)
    (project / ".anton").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    with pytest.raises(OSError) as refused:
        with memory_tier_folder(directory=project / ".anton" / "memory", project_key=str(uuid4())):
            pass
    assert refused.value.errno == errno.ELOOP


def test_the_library_watcher_gives_an_owner_only_to_project_keys(standards_home, factory_work_item_project):
    """The standards' and the global tier's keys name no project, so the watcher looks for no Library pages under
    them."""
    save_standard(db_uri=standards_home, owner=OWNER, kind=StandardSlot.CODING, text="Typed.", source_name=None)
    watcher = LibraryWatcher(db_uri=standards_home)
    watcher._discover()
    assert STANDARDS_KEY in {key for key, _ in watcher.slots.values()}
    assert watcher.owners == {factory_work_item_project: OWNER}
