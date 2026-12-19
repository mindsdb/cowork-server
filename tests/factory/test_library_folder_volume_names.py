"""A project's own Library folder on a volume that tells names apart.

A Save asks the folder's volume how it compares names, and the listing keys
each page's path by that rule (``NameFolding``), so two names the volume
opens as two files are two pages, and two spellings that differ only in an
ASCII or Latin-1 letter's case or in a name's normalization, in any script,
are one page where the volume opens them as one file, as on APFS by default.

The rows that ask each case-folding volume which spellings it opens as one
file run on the test's own volume, and on each folder that
``FOLDING_VOLUMES_VAR`` names, such as mounted APFS, HFS+, exFAT and FAT32
disk images on a Mac.

The case rows need a volume that tells case apart, as every Linux runner's
ext4 does and as a case-sensitive APFS disk image gives a Mac
(``CASE_SENSITIVE_VOLUME_VAR``); elsewhere they skip. No volume a Mac mounts
keeps a name in NFC apart from the same name in NFD, as ext4 does: APFS in
both variants, HFS+, exFAT and FAT32 all open the two as one file. So the
normalization rows run on such a volume where the tests find one, and on a
stand-in for it elsewhere (``_NormalizationKeepingVolume``).
"""

import errno
import os
import shutil
import unicodedata
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from sqlmodel import Session

from cowork.coding.project_models import LocalFolderResource
from cowork.common import paths
from cowork.common.paths import rejoined_path
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory import library, library_contracts, library_folder, worktree_folder_settings
from cowork.factory.contract import FACTORY_LIBRARY_PAGES_PATH
from cowork.factory.library_contracts import path_key
from cowork.factory.library_folder import (
    RealFolder,
    list_library_folder,
    overlaps_a_folder,
    real_folder,
    real_folders_overlap,
    same_folder,
)
from cowork.factory.models import FactoryProjectLibraryFolder
from cowork.factory.worktree_roots import WorktreeFolderError
from cowork.factory.write_path import read_transaction
from cowork.services.project_repositories import ProjectResourceConflictError
from cowork.services.projects import ProjectService
from tests.factory.test_library_folder import (  # noqa: F401  (folder_api is a fixture)
    PERMISSION_BITS,
    POSIX_ONLY,
    _add_project,
    _list_in,
    _pages,
    _path,
    _save,
    _set_folder,
    folder_api,
)
from tests.factory.test_library_own_folder_files import FOLDING_VOLUMES_VAR
from tests.factory.test_library_project_folder import OWNER

#: A writable folder on a volume that tells case apart, such as a mounted
#: case-sensitive APFS disk image, for the case rows on a Mac.
CASE_SENSITIVE_VOLUME_VAR = "COWORK_TEST_CASE_SENSITIVE_VOLUME"
NFC = unicodedata.normalize("NFC", "Résumé.md")
NFD = unicodedata.normalize("NFD", "Résumé.md")


def _write(file: Path, body: bytes) -> None:
    """Write a file through ``os``, as the person's editor would, so the
    stand-in volume sees the name too."""
    os.makedirs(file.parent, exist_ok=True)
    fd = os.open(file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
    try:
        os.write(fd, body)
    finally:
        os.close(fd)


def _read(file: Path) -> bytes:
    fd = os.open(file, os.O_RDONLY)
    try:
        return os.read(fd, 1 << 20)
    finally:
        os.close(fd)


def _tells_case_apart(folder: Path) -> bool:
    probe = folder / f"Case-{uuid4().hex}"
    _write(probe, b"")
    try:
        return not os.path.lexists(folder / probe.name.lower())
    finally:
        os.unlink(probe)


def _tells_normalization_apart(folder: Path) -> bool:
    probe = folder / unicodedata.normalize("NFC", f"é-{uuid4().hex}")
    _write(probe, b"")
    try:
        return not os.path.lexists(folder / unicodedata.normalize("NFD", probe.name))
    finally:
        os.unlink(probe)


def _notes_in(place: Path, request: pytest.FixtureRequest) -> Path:
    """A new folder of notes in ``place``, removed after the test unless it
    sits in the test's own ``tmp_path``."""
    folder = place / f"notes-{uuid4().hex[:8]}"
    folder.mkdir()
    if not folder.is_relative_to(request.getfixturevalue("tmp_path")):
        def remove() -> None:
            for entry in sorted(folder.rglob("*"), key=lambda path: len(path.parts), reverse=True):
                entry.rmdir() if entry.is_dir() and not entry.is_symlink() else entry.unlink()
            folder.rmdir()
        request.addfinalizer(remove)
    return folder


def _case_sensitive_place(tmp_path: Path) -> Path | None:
    """A place on a volume that tells case apart: the folder
    ``CASE_SENSITIVE_VOLUME_VAR`` names, else ``tmp_path`` where its own
    volume does, else None."""
    named = os.environ.get(CASE_SENSITIVE_VOLUME_VAR)
    if named:
        place = rejoined_path(os.path.realpath(named))
        assert _tells_case_apart(place), f"{CASE_SENSITIVE_VOLUME_VAR} names a folder on a case-folding volume"
        return place
    return tmp_path if _tells_case_apart(tmp_path) else None


@pytest.fixture
def case_sensitive(tmp_path, request) -> Path:
    """A folder of notes on a volume that tells case apart."""
    place = _case_sensitive_place(tmp_path)
    if place is None:
        pytest.skip(f"needs a volume that tells case apart; name a folder on one in {CASE_SENSITIVE_VOLUME_VAR}")
    return _notes_in(place, request)


class _ShownEntry:
    """A scan's entry under the name the stand-in shows for it."""

    def __init__(self, entry: os.DirEntry, *, scanned: object) -> None:
        self._entry = entry
        self.name = _NormalizationKeepingVolume.shown(entry.name)
        self.path = self.name if isinstance(scanned, int) else os.path.join(os.fspath(scanned), self.name)

    def __getattr__(self, name: str):
        return getattr(self._entry, name)


class _ShownScan:
    def __init__(self, scan, *, scanned: object) -> None:
        self._scan = scan
        self._scanned = scanned

    def __enter__(self) -> "_ShownScan":
        return self

    def __exit__(self, *_exc) -> None:
        self._scan.close()

    def __iter__(self) -> Iterator[_ShownEntry]:
        return (_ShownEntry(entry, scanned=self._scanned) for entry in self._scan)

    def close(self) -> None:
        self._scan.close()


class _NormalizationKeepingVolume:
    """A stand-in for a volume that keeps a name in NFC apart from the same
    name in NFD, as ext4 does, on a volume that opens the two as one file,
    as APFS does.

    The real volume holds each name that isn't in NFC under ``MARK`` and its
    NFC spelling, and every call through ``os`` that names a file, a folder
    or a link (open, stat, lstat, unlink, rename, replace, link, mkdir,
    rmdir, listdir and scandir, which the server's pinned folder helpers and
    the tests' own writes use, ``dir_fd`` included) takes and shows that
    name in its own spelling, and so does each rename with a flag that goes
    to the C library past ``os``, the swap and the exclusive rename
    (``paths._rename_with_flag``). So the server's code runs unchanged over
    two files the real volume would fold into one, and the volume's case rule
    stays the real one: ext4's on a volume that tells case apart, NTFS's on
    APFS by default. ``open()`` and ``pathlib``'s reads and writes go past
    it, so the tests write and read through ``os`` (``_write``, ``_read``).
    """

    MARK = "nfd~"
    _ONE_NAME = ("open", "stat", "lstat", "unlink", "mkdir", "rmdir", "listdir")
    _TWO_NAMES = ("rename", "replace", "link")

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        for name in self._ONE_NAME:
            monkeypatch.setattr(os, name, self._one(name, getattr(os, name)))
        for name in self._TWO_NAMES:
            monkeypatch.setattr(os, name, self._two(getattr(os, name)))
        real_scandir = os.scandir
        monkeypatch.setattr(os, "scandir", lambda path=".": _ShownScan(real_scandir(self.disk(path)), scanned=path))
        real_rename_with_flag = paths._rename_with_flag

        def rename_with_flag(source, name, dest, new_name, *, flag):
            real_rename_with_flag(source, self._on_disk(name), dest, self._on_disk(new_name), flag=flag)

        monkeypatch.setattr(paths, "_rename_with_flag", rename_with_flag)

    @classmethod
    def _on_disk(cls, part: str) -> str:
        if unicodedata.is_normalized("NFC", part):
            return part
        return cls.MARK + unicodedata.normalize("NFC", part)

    @classmethod
    def shown(cls, name: str) -> str:
        if name.startswith(cls.MARK):
            return unicodedata.normalize("NFD", name[len(cls.MARK):])
        return name

    @classmethod
    def disk(cls, path: object) -> object:
        """The spelling the real volume holds ``path`` under: a descriptor
        or bytes as they are, and each part of a path that isn't in NFC
        under ``MARK``."""
        if isinstance(path, (int, bytes)):
            return path
        spelled = os.sep.join(cls._on_disk(part) for part in os.fspath(path).split(os.sep))
        return Path(spelled) if isinstance(path, Path) else spelled

    def _one(self, name: str, real):
        def call(path, *args, **kwargs):
            answer = real(self.disk(path), *args, **kwargs)
            return [self.shown(entry) for entry in answer] if name == "listdir" else answer
        return call

    def _two(self, real):
        def call(source, destination, *args, **kwargs):
            return real(self.disk(source), self.disk(destination), *args, **kwargs)
        return call


@pytest.fixture
def normalization_keeping(tmp_path, monkeypatch, request) -> Path:
    """A folder of notes on a volume that keeps a name in NFC apart from the
    same name in NFD: ``tmp_path``'s where its volume does, as ext4 does,
    else the stand-in (``_NormalizationKeepingVolume``) over a volume that
    tells case apart where the tests have one, which then compares names as
    ext4 does, else over ``tmp_path``'s."""
    if _tells_normalization_apart(tmp_path):
        return _notes_in(tmp_path, request)
    place = _case_sensitive_place(tmp_path) or tmp_path
    folder = _notes_in(place, request)
    _NormalizationKeepingVolume(monkeypatch)
    # The stand-in holds both spellings as two files, each with its own bytes.
    _write(folder / NFC, b"nfc")
    _write(folder / NFD, b"nfd")
    assert (_read(folder / NFC), _read(folder / NFD)) == (b"nfc", b"nfd")
    assert sorted(os.listdir(folder)) == sorted([NFC, NFD])
    assert not os.path.samestat(os.lstat(folder / NFC), os.lstat(folder / NFD))
    for name in (NFC, NFD):
        os.unlink(folder / name)
    assert os.listdir(folder) == []
    return folder


def _rule(*, db_uri: str, project_id: str) -> tuple[bool, bool]:
    """How the project's folder's Save found its volume to compare names:
    whether it folds case, and whether it folds Unicode normalization."""
    with read_transaction(db_uri=db_uri) as session:
        row = session.get(FactoryProjectLibraryFolder, UUID(project_id))
        return row.folds_case, row.folds_normalization


def _bodies(*, db_uri: str, project_id: str) -> dict[str, tuple[str, str]]:
    """Each page's path, with the body it reads and its file's state."""
    bodies = {}
    for path, page in _pages(db_uri=db_uri, project_id=project_id).items():
        detail = library.get_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page.page_id)
        bodies[path] = (detail.body_markdown, detail.file_state)
    return bodies


def _look(*, db_uri: str, project_id: str) -> int:
    return list_library_folder(db_uri=db_uri, project_id=UUID(project_id), owner_user_id=OWNER).listed


def _window_save(client, *, page_id: str, base_version: int, markdown: str):
    return client.post(f"{FACTORY_LIBRARY_PAGES_PATH}/{page_id}/versions", json={
        "base_version": base_version, "body_markdown": markdown, "save_id": str(uuid4()),
    })


def _delete_after_the_archive(*, db_uri: str, page_id: str) -> None:
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    library.delete_archived(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, keep_file=True)


# --- The rule ------------------------------------------------------------------


def test_each_rule_keys_a_path_as_its_volume_opens_names():
    rule = library_contracts.NameFolding
    upper, lower = "Notes/Both.md", "notes/both.md"
    nfc, nfd = f"notes/{NFC}", f"notes/{NFD}"
    folded = unicodedata.normalize("NFC", "notes/résumé.md")
    # APFS by default, HFS+ and macOS's exFAT open both spellings as one file, as path_key has always keyed.
    apfs = rule()
    assert apfs.key(path=upper) == apfs.key(path=lower) == path_key(path=upper) == lower
    assert apfs.key(path=nfd) == apfs.key(path=nfc) == path_key(path=nfd) == folded
    # Case-sensitive APFS opens a name in each case as its own file, and a name in NFC and in NFD as one.
    case_sensitive = rule(case=False)
    assert (case_sensitive.key(path=upper), case_sensitive.key(path=lower)) == (upper, lower)
    assert case_sensitive.key(path=nfd) == case_sensitive.key(path=nfc) == nfc
    # ext4 opens only the exact name.
    ext4 = rule(case=False, normalization=False)
    assert (ext4.key(path=upper), ext4.key(path=nfd), ext4.key(path=nfc)) == (upper, nfd, nfc)
    # NTFS opens a name in any case as one file, and a name in NFC and in NFD as two.
    ntfs = rule(normalization=False)
    assert ntfs.key(path=upper) == ntfs.key(path=lower) == lower
    assert ntfs.key(path=nfc) == ntfs.key(path=unicodedata.normalize("NFC", "NOTES/RÉSUMÉ.md")) == folded
    assert ntfs.key(path=nfd) == unicodedata.normalize("NFD", folded) != folded
    # A path Cowork names is lowercase ASCII, which every rule keys as itself.
    created = f"findings/2026-12-11-login-flake-pg_{'a' * 32}.md"
    assert {each.key(path=created) for each in (apfs, case_sensitive, ext4, ntfs)} == {created}
    # A name in NFC and in NFD is one key in any script wherever the volume folds normalization, and that key is
    # the name in NFC, as for a Latin name.
    for name in _ANY_SCRIPT:
        composed, decomposed = unicodedata.normalize("NFC", name), unicodedata.normalize("NFD", name)
        assert decomposed != composed
        assert case_sensitive.key(path=decomposed) == case_sensitive.key(path=composed) == composed
        assert apfs.key(path=decomposed) == apfs.key(path=composed)
        assert ext4.key(path=decomposed) != ext4.key(path=composed)
    # Only what every case-folding volume folds: some volume keeps each of these pairs as two files, though
    # path_key and APFS fold them all.
    for one, other in _APART_SOMEWHERE:
        assert path_key(path=one) == path_key(path=other)
        assert apfs.key(path=one) != apfs.key(path=other) and ntfs.key(path=one) != ntfs.key(path=other)


#: Names in other scripts than Latin, alone and beside Latin, that change
#: between NFC and NFD.
_ANY_SCRIPT = ("한글메모.md", "データ.md", "Новый план.md", "café 日本.md", "σημείωση ά.md", "Việt.md")


#: Two spellings that APFS opens as one file by default, and that every
#: volume that folds at all opens as one file too.
_EVERYDAY = (
    ("Both.md", "both.md"), (NFC, NFD), (NFC, unicodedata.normalize("NFD", "RÉSUMÉ.md")),
    ("Åsa Øre.md", "åsa øre.md"),
    *((unicodedata.normalize("NFC", name), unicodedata.normalize("NFD", name)) for name in _ANY_SCRIPT),
)
#: Two spellings that APFS opens as one file by default, and that some
#: other volume that folds case keeps as two. HFS+, exFAT and FAT32 keep
#: Straße and Strasse, ﬁ and fi, µ and μ, and the Ångström sign and Å
#: apart. HFS+ and FAT32 keep ß and ẞ, ς and σ, and the Kelvin sign and K
#: apart. FAT32 keeps Č and č, ÿ and Ÿ, U+0340 and U+0300, and Ā and ā
#: with a combining grave apart. exFAT and FAT32 keep the spellings with
#: several marks apart: Việt in NFC and with ê and a combining dot below,
#: Ǭ and O with a combining macron and ogonek, a with a combining grave and
#: dot below in either order, and İ and i with a combining dot above, each
#: with a combining dot below.
_APART_SOMEWHERE = (
    ("Straße.md", "Strasse.md"), ("\ufb01le.md", "file.md"), ("µ.md", "\u03bc.md"), ("\u212bngstrom.md", "Ångstrom.md"),
    ("ß.md", "\u1e9e.md"), ("\u03c2.md", "\u03c3.md"), ("\u212aelvin.md", "Kelvin.md"),
    ("Čas.md", "čas.md"), ("ÿ.md", "Ÿ.md"), ("\u0340.md", "\u0300.md"), ("\u0100\u0300.md", "\u0101\u0300.md"),
    ("Vi\u1ec7t.md", "Vi\u00ea\u0323t.md"), ("\u01ec.md", "O\u0304\u0328.md"), ("a\u0300\u0323.md", "a\u0323\u0300.md"),
    ("\u0130\u0323.md", "i\u0307\u0323.md"),
)


def _folding_places() -> list[str]:
    return [place for place in os.environ.get(FOLDING_VOLUMES_VAR, "").split(os.pathsep) if place]


def _notes_on(place: str, *, tmp_path: Path, request: pytest.FixtureRequest) -> Path:
    """A new folder of notes in ``tmp_path``, or on the volume ``place``
    names, removed after the test as far as that volume lets it be: macOS's
    exFAT and FAT32 list a file's metadata as ``._`` names that can't be
    removed on their own, and list a name in NFD that only its NFC spelling
    removes."""
    if place == "tmp_path":
        return _notes_in(tmp_path, request)
    folder = Path(place) / f"notes-{uuid4().hex[:8]}"
    folder.mkdir()
    request.addfinalizer(lambda: shutil.rmtree(folder, ignore_errors=True))
    return folder


def _opens_as_one(folder: Path, one: str, other: str) -> bool | None:
    """Whether the volume opens ``other`` as the file ``one``, asked in a new
    folder that is removed again; None for a name the volume can't hold."""
    pair = folder / f"pair-{uuid4().hex[:8]}"
    pair.mkdir()
    try:
        try:
            _write(pair / one, b"")
        except OSError:
            return None
        found = os.path.lexists(pair / other)
        os.unlink(pair / one)
        return found
    finally:
        pair.rmdir()


@pytest.mark.parametrize("place", ["tmp_path", *_folding_places()])
def test_two_names_the_volume_opens_as_two_files_are_two_keys(tmp_path, request, place):
    """The rule a Save learns from a volume keys two names apart wherever that volume keeps them as two files, and
    keys the everyday spellings it opens as one file alike."""
    folder = _notes_on(place, tmp_path=tmp_path, request=request)
    rule = library_folder._write_check(folder=folder)
    for one, other in (*_EVERYDAY, *_APART_SOMEWHERE):
        one_file = _opens_as_one(folder, one, other)
        if one_file is False:
            assert rule.key(path=one) != rule.key(path=other), (one, other)
        if one_file and (one, other) in _EVERYDAY:
            assert rule.key(path=one) == rule.key(path=other), (one, other)


@pytest.mark.parametrize("place", ["tmp_path", *_folding_places()])
def test_two_names_a_case_folding_volume_keeps_as_two_files_list_as_two_pages(
    folder_api, factory_home, factory_work_item_project, tmp_path, request, place,
):
    """On HFS+, exFAT and FAT32, ``Straße.md`` and ``Strasse.md``, and a name with the Kelvin sign and the same name
    with K, are two files. Each lists as its own page, so none hides behind the other's key."""
    project = factory_work_item_project
    notes = _notes_on(place, tmp_path=tmp_path, request=request)
    written = []
    for one, other in (("Straße.md", "Strasse.md"), ("\u212aelvin.md", "Kelvin.md"), ("Čas.md", "čas.md")):
        for name in (one, other):
            if not os.path.lexists(notes / name):
                _write(notes / name, f"# {name}\n".encode())
                written.append(name)
    answer = _save(folder_api, project_id=project, folder=notes)
    assert answer.status_code == 200, answer.text
    assert answer.json()["listed"] == len(written)
    # HFS+, exFAT and FAT32 on macOS list a name in NFD, whichever spelling made it.
    listed = _pages(db_uri=factory_home.db_uri, project_id=project)
    assert sorted(unicodedata.normalize("NFC", path) for path in listed) == sorted(
        unicodedata.normalize("NFC", name) for name in written
    )


@pytest.mark.parametrize("title", ["한글메모", "データ", "Новый план", "café 日本"])
@pytest.mark.parametrize("place", ["tmp_path", *_folding_places()])
def test_a_name_rewritten_from_nfd_to_nfc_stays_one_page_where_the_volume_opens_both_as_one_file(
    folder_api, factory_home, factory_work_item_project, tmp_path, request, place, title,
):
    """Finder names a file in NFD, and ``git pull`` writes it back in NFC (``core.precomposeunicode``), in any
    script. The volume opens both spellings as one file, so the file stays one page, which reads the pull's line,
    and after a delete the file stays unlisted under either spelling."""
    db, project = factory_home.db_uri, factory_work_item_project
    notes = _notes_on(place, tmp_path=tmp_path, request=request)
    if _tells_normalization_apart(notes):
        pytest.skip("the volume keeps a name in NFC apart from the same name in NFD")
    decomposed, composed = (unicodedata.normalize(form, f"{title}.md") for form in ("NFD", "NFC"))
    _write(notes / decomposed, b"# plan\n")
    assert _save(folder_api, project_id=project, folder=notes).json()["listed"] == 1
    [page] = _pages(db_uri=db, project_id=project).values()
    os.unlink(notes / decomposed)
    pulled = b"# plan\n\nA line from the pull.\n"
    _write(notes / composed, pulled)

    assert _look(db_uri=db, project_id=project) == 0
    assert list(_bodies(db_uri=db, project_id=project).values()) == [(pulled.decode(), "ok")]
    _delete_after_the_archive(db_uri=db, page_id=page.page_id)
    assert _look(db_uri=db, project_id=project) == 0
    assert _pages(db_uri=db, project_id=project) == {}


@pytest.mark.parametrize(("name", "renamed"), [
    pytest.param("Заметки.md", "заметки.md", id="cyrillic"),
    pytest.param("Čas.md", "čas.md", id="latin-extended"),
    pytest.param("Łódź.md", "łódź.md", id="polish"),
])
def test_a_case_only_rename_outside_latin_1_stays_one_page_where_the_volume_opens_both_as_one_file(
    folder_api, factory_home, factory_work_item_project, tmp_path, name, renamed,
):
    """The folder's rule folds only ASCII and Latin-1 case (``NameFolding.key``), but APFS by default opens
    ``Заметки.md`` as ``заметки.md``. After another program renames a listed file in case only, the listing finds
    the new spelling under a key no page holds, asks the volume whether the page's own spelling opens the same
    file, and lists no second page for it. The page reads the file. On a volume that tells case apart, a second
    name linked to the file stands in for that."""
    db, project = factory_home.db_uri, factory_work_item_project
    notes = tmp_path / "notes"
    _write(notes / name, b"# notes\n")
    assert _save(folder_api, project_id=project, folder=notes).json()["listed"] == 1
    os.rename(notes / name, notes / renamed)
    if not os.path.lexists(notes / name):
        os.link(notes / renamed, notes / name)
    edited = b"# notes\n\nAn edit after the rename.\n"
    _write(notes / renamed, edited)

    assert _look(db_uri=db, project_id=project) == 0
    assert _bodies(db_uri=db, project_id=project) == {name: (edited.decode(), "ok")}


def test_a_name_in_another_case_outside_latin_1_lists_as_its_own_page_where_the_volume_tells_case_apart(
    folder_api, factory_home, factory_work_item_project, case_sensitive,
):
    """``Заметки.md`` and ``заметки.md`` are two files on ext4, each with its own inode, so the second lists as a
    page of its own."""
    db, project = factory_home.db_uri, factory_work_item_project
    _write(case_sensitive / "Заметки.md", b"# Upper\n")
    assert _save(folder_api, project_id=project, folder=case_sensitive).json()["listed"] == 1
    _write(case_sensitive / "заметки.md", b"# Lower\n")

    assert _look(db_uri=db, project_id=project) == 1
    assert _bodies(db_uri=db, project_id=project) == {
        "Заметки.md": ("# Upper\n", "ok"), "заметки.md": ("# Lower\n", "ok"),
    }


@PERMISSION_BITS
def test_a_pages_spelling_in_a_folder_the_sidecar_may_not_open_matches_no_new_file_and_the_look_lists_it(
    folder_api, factory_home, factory_work_item_project, case_sensitive,
):
    """On ext4, a page at ``Archive/plan.md`` and a new ``archive/plan.md`` share a ``path_key``, so the listing asks
    the volume whether the two names open one file. When the sidecar may not open ``Archive/``, that lookup has no
    answer, so the new file lists as any new file does, and the Look still answers."""
    project = factory_work_item_project
    _write(case_sensitive / "Archive" / "plan.md", b"# Old plan\n")
    assert _save(folder_api, project_id=project, folder=case_sensitive).json()["listed"] == 1
    _write(case_sensitive / "archive" / "plan.md", b"# New plan\n")
    (case_sensitive / "Archive").chmod(0)
    try:
        look = folder_api.post(_path(project_id=project, listing=True))
    finally:
        (case_sensitive / "Archive").chmod(0o755)

    assert look.status_code == 200, look.text
    assert (look.json()["listed"], look.json()["unread_folders"]) == (1, 1)
    assert sorted(_pages(db_uri=factory_home.db_uri, project_id=project)) == ["Archive/plan.md", "archive/plan.md"]


@pytest.mark.parametrize("place", ["tmp_path", *_folding_places()])
def test_two_spellings_with_several_marks_list_as_one_page_per_file_the_volume_holds(
    folder_api, factory_home, factory_work_item_project, tmp_path, request, place,
):
    """``Việt.md`` typed on a Mac is in NFC, and the same name as Windows code page 1258 spells it holds ê and a
    combining dot below. APFS and HFS+ open the two as one file, and exFAT and FAT32 on macOS keep them as two. Each
    file the volume holds lists as its own page and reads its own bytes, so none hides behind the other's key."""
    db, project = factory_home.db_uri, factory_work_item_project
    notes = _notes_on(place, tmp_path=tmp_path, request=request)
    for name, body in (("Vi\u1ec7t.md", b"# typed on a Mac\n"), ("Vi\u00ea\u0323t.md", b"# code page 1258\n")):
        if not os.path.lexists(notes / name):
            _write(notes / name, body)
    files = sorted(name for name in os.listdir(notes) if not name.startswith("."))

    answer = _save(folder_api, project_id=project, folder=notes)

    assert answer.status_code == 200, answer.text
    assert answer.json()["listed"] == len(files)
    bodies = _bodies(db_uri=db, project_id=project)
    assert sorted(bodies) == files
    assert {path: (_read(notes / path).decode(), "ok") for path in files} == bodies


def test_a_volume_that_folds_only_asciis_case_keys_case_as_told_apart(
    folder_api, factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """Linux's vfat with ``utf8`` opens ``NOTES.md`` as ``notes.md`` but keeps ``é.md`` and ``É.md`` as two files. The
    key folds the case of Latin-1's accented letters, so such a volume's rule keeps case."""
    project = factory_work_item_project
    notes = tmp_path / "notes"
    notes.mkdir()
    opens = library_folder._opens

    def ascii_case_only(*, pinned, name):
        return "\u00c9" not in name and opens(pinned=pinned, name=name)

    monkeypatch.setattr(library_folder, "_opens", ascii_case_only)
    assert _save(folder_api, project_id=project, folder=notes).status_code == 200
    assert os.listdir(notes) == []
    assert _rule(db_uri=factory_home.db_uri, project_id=project) == (False, not _tells_normalization_apart(notes))


def test_a_save_asks_the_folders_volume_how_it_compares_names_and_leaves_nothing_there(
    folder_api, factory_home, factory_work_item_project, tmp_path,
):
    project = factory_work_item_project
    notes = tmp_path / "notes"
    notes.mkdir()
    assert _save(folder_api, project_id=project, folder=notes).status_code == 200
    assert os.listdir(notes) == []
    assert _rule(db_uri=factory_home.db_uri, project_id=project) == (
        not _tells_case_apart(notes), not _tells_normalization_apart(notes),
    )


@pytest.mark.parametrize("refusal", [errno.EILSEQ, errno.EINVAL])
def test_a_volume_that_refuses_a_name_with_an_accent_keeps_its_rule_folding_normalization(
    folder_api, factory_home, factory_work_item_project, tmp_path, monkeypatch, refusal,
):
    """Such a volume holds no name in NFD either, so no two names it holds differ only in normalization. A volume
    refuses a byte sequence it can't hold with EILSEQ, and Linux's vfat refuses a character its character set
    lacks with EINVAL."""
    project = factory_work_item_project
    notes = tmp_path / "notes"
    notes.mkdir()
    real = library_folder.dir_open

    def refusing(pinned, name, *args, **kwargs):
        if not name.isascii():
            raise OSError(refusal, os.strerror(refusal))
        return real(pinned, name, *args, **kwargs)

    monkeypatch.setattr(library_folder, "dir_open", refusing)
    assert _save(folder_api, project_id=project, folder=notes).status_code == 200
    assert os.listdir(notes) == []
    assert _rule(db_uri=factory_home.db_uri, project_id=project) == (not _tells_case_apart(notes), True)


@pytest.mark.parametrize("failure", [errno.ENOSPC, errno.EDQUOT, errno.EIO])
def test_a_save_whose_accented_check_file_fails_for_another_reason_saves_no_rule(
    folder_api, factory_home, factory_work_item_project, tmp_path, monkeypatch, failure,
):
    """A full volume or a quota makes the folder unwritable. An unrelated I/O error still surfaces.
    Neither failure tells how the volume compares names. Save leaves no rule or check file."""
    project = factory_work_item_project
    notes = tmp_path / "notes"
    notes.mkdir()
    real = library_folder.dir_open

    def failing(pinned, name, *args, **kwargs):
        if not name.isascii():
            raise OSError(failure, os.strerror(failure))
        return real(pinned, name, *args, **kwargs)

    monkeypatch.setattr(library_folder, "dir_open", failing)
    if failure == errno.EIO:
        with pytest.raises(OSError) as raised:
            _save(folder_api, project_id=project, folder=notes)
        assert raised.value.errno == failure
    else:
        response = _save(folder_api, project_id=project, folder=notes)
        assert (response.status_code, response.json()) == (409, {"detail": {"error": "library_folder_unwritable"}})
    assert os.listdir(notes) == []
    assert folder_api.get(_path(project_id=project)).json()["folder"] is None


# --- A volume that tells case apart --------------------------------------------


def test_two_names_in_another_case_list_as_two_pages_where_the_volume_tells_case_apart(
    folder_api, factory_home, factory_work_item_project, case_sensitive,
):
    db, project = factory_home.db_uri, factory_work_item_project
    _write(case_sensitive / "Both.md", b"# Upper\n")
    _write(case_sensitive / "both.md", b"# Lower\n")
    answer = _save(folder_api, project_id=project, folder=case_sensitive)
    assert answer.status_code == 200, answer.text

    assert answer.json()["listed"] == 2
    assert _bodies(db_uri=db, project_id=project) == {"Both.md": ("# Upper\n", "ok"), "both.md": ("# Lower\n", "ok")}
    assert _look(db_uri=db, project_id=project) == 0
    assert _rule(db_uri=db, project_id=project)[0] is False


def test_a_case_only_rename_of_a_listed_files_folder_lists_its_new_spelling_as_any_rename_does(
    folder_api, factory_home, factory_work_item_project, case_sensitive,
):
    """The volume opens ``reports/q4.md`` as another file than ``Reports/q4.md`` once the person renames the
    folder, as it would ``archive/q4.md``, so "Look for new files" lists it with the person's new line, and the
    page of the old spelling finds no file there. A save of that page from the window writes its own path, as
    after any rename, and leaves the person's file as they left it."""
    db, project = factory_home.db_uri, factory_work_item_project
    _write(case_sensitive / "Reports" / "q4.md", b"# Q4\n")
    assert _save(folder_api, project_id=project, folder=case_sensitive).status_code == 200
    old = _pages(db_uri=db, project_id=project)["Reports/q4.md"]
    # The person opens the page once, so it keeps the file as version 1: an unread page has no text to fall back on.
    assert library.get_page(db_uri=db, owner_user_id=OWNER, page_id=old.page_id).version == 1
    os.rename(case_sensitive / "Reports", case_sensitive / "reports")
    theirs = b"# Q4\n\nThe person's new line.\n"
    _write(case_sensitive / "reports" / "q4.md", theirs)

    assert _look(db_uri=db, project_id=project) == 1
    assert _bodies(db_uri=db, project_id=project) == {
        "Reports/q4.md": ("# Q4\n", "missing"), "reports/q4.md": (theirs.decode(), "ok"),
    }
    saved = _window_save(folder_api, page_id=old.page_id, base_version=1, markdown="# Q4\n\nFrom the window.\n")
    assert saved.status_code == 201, saved.text
    assert _read(case_sensitive / "Reports" / "q4.md") == b"# Q4\n\nFrom the window.\n"
    assert _read(case_sensitive / "reports" / "q4.md") == theirs
    assert _look(db_uri=db, project_id=project) == 0


def test_an_unread_page_whose_folder_was_renamed_by_case_alone_refuses_its_first_read_and_the_new_spelling_lists(
    folder_api, factory_home, factory_work_item_project, case_sensitive,
):
    """A page nobody has opened has no version to fall back on, so once a case-only rename takes its file away its
    first read refuses with ``page_file_missing``, and "Look for new files" lists the file under its new spelling."""
    db, project = factory_home.db_uri, factory_work_item_project
    _write(case_sensitive / "Reports" / "q4.md", b"# Q4\n")
    assert _save(folder_api, project_id=project, folder=case_sensitive).status_code == 200
    old = _pages(db_uri=db, project_id=project)["Reports/q4.md"]
    os.rename(case_sensitive / "Reports", case_sensitive / "reports")

    with pytest.raises(library.LibraryError, match="page_file_missing"):
        library.get_page(db_uri=db, owner_user_id=OWNER, page_id=old.page_id)
    assert _look(db_uri=db, project_id=project) == 1
    new = _pages(db_uri=db, project_id=project)["reports/q4.md"]
    assert library.get_page(db_uri=db, owner_user_id=OWNER, page_id=new.page_id).body_markdown == "# Q4\n"


def test_a_deleted_listed_page_leaves_only_its_own_spelling_unlisted_where_the_volume_tells_case_apart(
    folder_api, factory_home, factory_work_item_project, case_sensitive,
):
    """A delete records the listed page's path so no listing lists the file again, and that record holds the
    page's own file only: after a case-only rename of its folder, the file under the new spelling lists."""
    db, project = factory_home.db_uri, factory_work_item_project
    _write(case_sensitive / "Reports" / "q4.md", b"# Q4\n")
    assert _save(folder_api, project_id=project, folder=case_sensitive).status_code == 200
    page = _pages(db_uri=db, project_id=project)["Reports/q4.md"]
    os.rename(case_sensitive / "Reports", case_sensitive / "reports")

    _delete_after_the_archive(db_uri=db, page_id=page.page_id)

    assert factory_home.rows(sql="SELECT path_key, path FROM library_unlisted_files") == [
        ("Reports/q4.md", "Reports/q4.md"),
    ]
    assert _look(db_uri=db, project_id=project) == 1
    assert _bodies(db_uri=db, project_id=project) == {"reports/q4.md": ("# Q4\n", "ok")}


def test_a_save_of_another_folder_named_in_another_case_is_refused_where_the_volume_tells_case_apart(
    folder_api, factory_home, factory_work_item_project, case_sensitive,
):
    """``Notes`` and ``notes`` are two folders here, so the project that has ``notes`` refuses ``Notes`` as it
    refuses any other folder, rather than answering its setting as for a Save of ``notes`` again."""
    project = factory_work_item_project
    lower, upper = case_sensitive / "notes", case_sensitive / "Notes"
    lower.mkdir()
    upper.mkdir()
    assert _save(folder_api, project_id=project, folder=lower).status_code == 200

    refused = _save(folder_api, project_id=project, folder=upper)
    assert (refused.status_code, refused.json()) == (409, {"detail": {"error": "library_folder_already_set"}})
    again = _save(folder_api, project_id=project, folder=lower)
    assert (again.status_code, again.json()["listed"]) == (200, 0)
    assert again.json()["folder"] == str(Path(os.path.realpath(case_sensitive)) / "notes")


def _desk(place: Path, db_uri: str) -> SimpleNamespace:
    """Another project ``work`` made from ``desk/work``, and the project
    ``team`` whose Library folder is ``shelf/team``, beside a folder of the
    same name in other case on a volume that tells case apart."""
    shelf, desk = place / "shelf", place / "desk"
    for folder in (shelf / "team" / "sub", shelf / "Team" / "sub", place / "SHELF", desk / "work" / "docs"):
        folder.mkdir(parents=True)
    (desk / "Work").mkdir()
    _add_project(db_uri=db_uri, name="work", path=desk / "work")
    team = _add_project(db_uri=db_uri, name="team", path=place / "team project")
    _set_folder(db_uri=db_uri, project_id=team, folder=shelf / "team")
    return SimpleNamespace(place=place, shelf=shelf, desk=desk)


#: The refusal of a pick over another project's Library folder ``team``, or its folder ``work``: the error, the
#: project, the clashing folder under the test's folder, and that folder's kind.
IN_USE = ("library_folder_in_use", "team", "shelf/team", "library")
PROJECT_FOLDER = ("library_folder_project_folder", "work", "desk/work", "location")


def _clash(place: Path, refusal: tuple[str, str, str, str]) -> dict:
    """The 409 detail for ``refusal``, which names the clashing folder as the volume opens it."""
    code, project_name, folder, kind = refusal
    return {
        "error": code, "project_name": project_name, "folder": os.path.realpath(place / folder),
        "folder_kind": kind, "this_project": False,
    }


@pytest.mark.parametrize(("picked", "detail"), [
    pytest.param("shelf/Team", None, id="the-library-folders-name-in-another-case"),
    pytest.param("shelf/Team/sub", None, id="inside-the-library-folders-name-in-another-case"),
    pytest.param("SHELF", None, id="its-parents-name-in-another-case"),
    pytest.param("desk/Work", None, id="the-project-folders-name-in-another-case"),
    pytest.param("shelf/team", IN_USE, id="the-library-folder"),
    pytest.param("shelf/team/sub", IN_USE, id="inside-it"),
    pytest.param("shelf", IN_USE, id="holding-it"),
    pytest.param("desk/work/docs", PROJECT_FOLDER, id="inside-the-project-folder"),
])
def test_a_save_refuses_only_a_folder_that_is_holds_or_sits_inside_another_where_the_volume_tells_case_apart(
    folder_api, factory_home, factory_work_item_project, case_sensitive, picked, detail,
):
    """``Team`` and ``team`` are two folders here, so another project's Library folder ``team`` refuses only itself,
    its folders and the folders that hold it, and a project's folder ``work`` only itself, its folders and theirs."""
    desk = _desk(case_sensitive, factory_home.db_uri)

    response = _save(folder_api, project_id=factory_work_item_project, folder=desk.place / picked)

    if detail is None:
        assert response.status_code == 200, response.text
        assert response.json()["folder"] == str(Path(os.path.realpath(desk.place)) / picked)
    else:
        assert (response.status_code, response.json()) == (409, {"detail": _clash(desk.place, detail)})


@pytest.mark.parametrize(("picked", "refused"), [
    pytest.param("shelf/Team", False, id="the-library-folders-name-in-another-case"),
    pytest.param("SHELF", False, id="its-parents-name-in-another-case"),
    pytest.param("shelf/team/sub", True, id="inside-the-library-folder"),
    pytest.param("shelf", True, id="holding-it"),
])
def test_a_project_refuses_only_a_folder_over_a_library_folder_where_the_volume_tells_case_apart(
    factory_home, factory_work_item_project, case_sensitive, picked, refused,
):
    """A project made from a folder, a folder a project lists, and a worktrees folder each compare their folder with
    each project's Library folder as the volume opens them (``LibraryFolderOwners`` and
    ``overlaps_a_folder``)."""
    desk = _desk(case_sensitive, factory_home.db_uri)
    folder = desk.place / picked
    overlap = f"'{folder}' is the Library folder of the project 'team', sits inside it, or holds it."
    overlap += " Choose another folder."

    with Session(db_session.get_engine(factory_home.db_uri)) as session:
        service = ProjectService(ScopedSession(session, LOCAL_SCOPE))
        if refused:
            with pytest.raises(ValueError) as refusal:
                service.create_project("adopted", path=folder)
            assert str(refusal.value) == overlap.replace(str(folder), str(folder.resolve()))
        else:
            assert Path(service.create_project("adopted", path=folder).path) == folder.resolve()

    listed = LocalFolderResource(id="listed", name="listed", path=str(folder), computer_id="this-mac")
    if refused:
        with pytest.raises(ProjectResourceConflictError) as refusal:
            _list_in(db_uri=factory_home.db_uri, project_id=factory_work_item_project, resources=[listed])
        assert str(refusal.value) == overlap
    else:
        _list_in(db_uri=factory_home.db_uri, project_id=factory_work_item_project, resources=[listed])

    # A worktrees folder's own folder overlaps the Library folder only where the pick is that folder or sits in it.
    worktrees = desk.shelf / ("team" if refused else "Team")
    if refused:
        with pytest.raises(WorktreeFolderError) as refusal:
            worktree_folder_settings.save_setting(
                db_uri=factory_home.db_uri, owner=OWNER, project=None, folder=str(worktrees),
            )
        assert refusal.value.code == "worktrees_folder_library"
    else:
        setting = worktree_folder_settings.save_setting(
            db_uri=factory_home.db_uri, owner=OWNER, project=None, folder=str(worktrees),
        )
        assert setting.default_folder == str(worktrees.resolve())


def test_folders_compare_as_the_volume_opens_them_where_it_tells_case_apart(case_sensitive):
    """Two folders whose names differ only in case are two folders here. A folder that doesn't open, such as a
    project's Library folder on a volume that isn't mounted, compares by its key, as APFS opens names by default."""
    for folder in ("Notes/x", "notes"):
        (case_sensitive / folder).mkdir(parents=True)
    notes, upper = real_folder(folder=case_sensitive / "notes"), real_folder(folder=case_sensitive / "Notes")
    assert notes.key == upper.key
    assert not same_folder(left=notes, right=upper)
    assert not real_folders_overlap(left=notes, right=real_folder(folder=case_sensitive / "Notes" / "x"))
    assert real_folders_overlap(left=notes, right=real_folder(folder=case_sensitive / "notes" / "y"))
    gone = real_folder(folder=case_sensitive / "gone")
    assert real_folders_overlap(left=gone, right=real_folder(folder=case_sensitive / "GONE" / "x"))
    assert not overlaps_a_folder(folder=case_sensitive / "Notes", folders=[case_sensitive / "notes"])


def test_another_spelling_of_a_folder_is_that_folder_where_the_volume_folds_case(
    folder_api, factory_home, factory_work_item_project, tmp_path,
):
    """APFS by default opens ``shelf/TEAM`` as ``shelf/team``, so the Save refuses it, and the folders inside it and
    the folders that hold it in any case, as another project's Library folder. The test asks the volume it builds
    its folders on, so a ``--basetemp`` on a volume that tells case apart skips it."""
    if _tells_case_apart(tmp_path):
        pytest.skip("needs a volume that folds case")
    shelf = tmp_path / "shelf"
    (shelf / "team" / "sub").mkdir(parents=True)
    team = _add_project(db_uri=factory_home.db_uri, name="team", path=tmp_path / "team project")
    _set_folder(db_uri=factory_home.db_uri, project_id=team, folder=shelf / "team")

    for picked in (shelf / "TEAM", shelf / "Team" / "SUB", tmp_path / "SHELF"):
        response = _save(folder_api, project_id=factory_work_item_project, folder=picked)
        assert (response.status_code, response.json()) == (
            409, {"detail": _clash(tmp_path, IN_USE)},
        ), picked
    assert real_folders_overlap(left=real_folder(folder=shelf / "TEAM"), right=real_folder(folder=shelf / "team" / "sub"))


# --- Another path to one folder ------------------------------------------------

#: macOS's Data volume, which also opens each folder in the home folder and under ``/private`` by a path of its own
#: (a firmlink), a path that resolving links leaves as it is.
DATA_VOLUME = Path("/System/Volumes/Data")


def data_volume_path(folder: Path) -> Path:
    """``folder`` by the Data volume's own path. Skips where no volume opens that path as ``folder``."""
    real = Path(os.path.realpath(folder))
    alias = DATA_VOLUME / real.relative_to(real.anchor)
    if not (alias.is_dir() and os.path.samefile(alias, real)):
        pytest.skip("needs macOS's Data volume, which opens a folder by a path of its own")
    assert os.path.realpath(alias) == str(alias)
    return alias


def _unresolved(path: Path) -> RealFolder:
    """``path`` as ``real_folder`` answers another path to a folder that resolving links leaves as it is, as for the
    Data volume's path or a bind mount: here a link, handed over unresolved."""
    return RealFolder(path=path, key=tuple(path_key(path=part) for part in path.parts))


@POSIX_ONLY
def test_another_path_to_a_folder_is_that_folder_and_holds_what_it_holds_whatever_its_length(tmp_path):
    """A path's length tells nothing of its depth on disk when it is another path to a folder, so a comparison asks
    both ways, and the volume answers which folder each path opens."""
    notes = tmp_path / "a" / "b" / "c" / "notes"
    (notes / "inside").mkdir(parents=True)
    (tmp_path / "beside").mkdir()
    short, long = tmp_path / "n", tmp_path / "x" / "y" / "z" / "w" / "v" / "a"
    short.symlink_to(notes, target_is_directory=True)
    long.parent.mkdir(parents=True)
    long.symlink_to(tmp_path / "a", target_is_directory=True)
    beside = real_folder(folder=tmp_path / "beside")

    assert same_folder(left=_unresolved(short), right=real_folder(folder=notes))
    assert same_folder(left=real_folder(folder=notes), right=_unresolved(short))
    for left, right in [
        (real_folder(folder=notes / "inside"), _unresolved(short)),
        (real_folder(folder=notes), _unresolved(long)),
        (real_folder(folder=notes / "inside"), _unresolved(long)),
    ]:
        assert real_folders_overlap(left=left, right=right), (left.path, right.path)
        assert real_folders_overlap(left=right, right=left), (right.path, left.path)
    for other in (_unresolved(short), _unresolved(long)):
        assert not same_folder(left=other, right=beside)
        assert not real_folders_overlap(left=other, right=beside)
        assert not real_folders_overlap(left=beside, right=other)


@pytest.mark.parametrize(("picked", "detail"), [
    pytest.param("shelf/team", IN_USE, id="the-library-folder"),
    pytest.param("shelf/team/sub", IN_USE, id="inside-it"),
    pytest.param("shelf", IN_USE, id="holding-it"),
    pytest.param("desk/work/docs", PROJECT_FOLDER, id="inside-the-project-folder"),
    pytest.param("desk", PROJECT_FOLDER, id="holding-the-project-folder"),
])
def test_a_save_refuses_the_data_volumes_path_to_a_folder_as_that_folder(
    folder_api, factory_home, factory_work_item_project, tmp_path, picked, detail,
):
    """macOS opens ``~/notes`` by ``/System/Volumes/Data/Users/<me>/notes`` too, so another project's Library folder
    and a folder a project's agents work in refuse that path as they refuse their own."""
    db = factory_home.db_uri
    shelf, desk = tmp_path / "shelf", tmp_path / "desk"
    (shelf / "team" / "sub").mkdir(parents=True)
    (desk / "work" / "docs").mkdir(parents=True)
    _add_project(db_uri=db, name="work", path=desk / "work")
    _set_folder(db_uri=db, project_id=_add_project(db_uri=db, name="team", path=tmp_path / "team project"),
                folder=shelf / "team")
    alias = data_volume_path(tmp_path)

    response = _save(folder_api, project_id=factory_work_item_project, folder=alias / picked)

    assert (response.status_code, response.json()) == (409, {"detail": _clash(tmp_path, detail)})
    assert overlaps_a_folder(folder=alias / picked, folders=[shelf / "team", desk / "work"])


def test_a_save_of_the_data_volumes_path_to_the_projects_own_folder_answers_its_setting(
    folder_api, factory_home, factory_work_item_project, tmp_path,
):
    notes = tmp_path / "notes"
    _write(notes / "plan.md", b"# Plan\n")
    saved = _save(folder_api, project_id=factory_work_item_project, folder=notes)
    assert (saved.status_code, saved.json()["listed"]) == (200, 1)

    again = _save(folder_api, project_id=factory_work_item_project, folder=data_volume_path(notes))

    assert (again.status_code, again.json()["listed"], again.json()["folder"]) == (200, 0, saved.json()["folder"])


# --- A volume that keeps a name in NFC apart from the same name in NFD ---------


def test_a_name_in_nfc_and_in_nfd_list_as_two_pages_where_the_volume_keeps_them_apart(
    folder_api, factory_home, factory_work_item_project, normalization_keeping,
):
    db, project = factory_home.db_uri, factory_work_item_project
    notes = normalization_keeping
    _write(notes / NFC, b"# Composed\n")
    _write(notes / NFD, b"# Decomposed\n")
    answer = _save(folder_api, project_id=project, folder=notes)
    assert answer.status_code == 200, answer.text

    assert answer.json()["listed"] == 2
    assert _bodies(db_uri=db, project_id=project) == {NFC: ("# Composed\n", "ok"), NFD: ("# Decomposed\n", "ok")}
    assert _look(db_uri=db, project_id=project) == 0
    decomposed = _pages(db_uri=db, project_id=project)[NFD]
    saved = _window_save(folder_api, page_id=decomposed.page_id, base_version=1, markdown="# Decomposed\n\nSaved.\n")
    assert saved.status_code == 201, saved.text
    assert (_read(notes / NFC), _read(notes / NFD)) == (b"# Composed\n", b"# Decomposed\n\nSaved.\n")
    assert _rule(db_uri=db, project_id=project)[1] is False


def test_a_deleted_page_named_in_nfd_leaves_the_same_name_in_nfc_listable_where_the_volume_keeps_them_apart(
    folder_api, factory_home, factory_work_item_project, normalization_keeping,
):
    db, project = factory_home.db_uri, factory_work_item_project
    notes = normalization_keeping
    _write(notes / "people" / NFD, b"# Sam\n")
    assert _save(folder_api, project_id=project, folder=notes).status_code == 200
    page = _pages(db_uri=db, project_id=project)[f"people/{NFD}"]

    _delete_after_the_archive(db_uri=db, page_id=page.page_id)
    _write(notes / "people" / NFC, b"# Sam, by the other machine\n")

    assert _look(db_uri=db, project_id=project) == 1
    assert _bodies(db_uri=db, project_id=project) == {f"people/{NFC}": ("# Sam, by the other machine\n", "ok")}
    case, normalization = _rule(db_uri=db, project_id=project)
    rule = library_contracts.NameFolding(case=case, normalization=normalization)
    assert factory_home.rows(sql="SELECT path_key, path FROM library_unlisted_files") == [
        (rule.key(path=f"people/{NFD}"), f"people/{NFD}"),
    ]
    assert rule.key(path=f"people/{NFD}") != rule.key(path=f"people/{NFC}")
