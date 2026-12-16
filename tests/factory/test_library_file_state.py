"""A page names what its file holds, Restore file puts the head back on the user's word, and only text Cowork can keep becomes a version."""

import errno
import logging
import os
import shutil
import uuid
from dataclasses import dataclass
from pathlib import Path

import pytest

from cowork import app_secret
from cowork.factory import library
from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES
from cowork.factory.library_contracts import PageFileState
from tests._launch_handoff import PROOF

PAGES = "/api/v1/factory/library/pages"
WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF}
HEAD = "# Clock test\n\nThe clock runs.\n"

pytestmark = pytest.mark.usefixtures("handoff_held")


@dataclass(frozen=True)
class FileCase:
    """One state a page's file can be in, and what a read of the page makes of it."""

    name: str
    body: bytes | None
    file_state: PageFileState
    link: bool = False
    unreadable: bool = False

    @property
    def is_text(self) -> bool:
        return self.file_state == "ok"


CORPUS = [
    FileCase(name="ascii", body=b"plain words\n", file_state="ok"),
    FileCase(name="multibyte", body="café ✓ 日本\n".encode(), file_state="ok"),
    FileCase(name="utf8_bom", body=b"\xef\xbb\xbfwith a byte order mark\n", file_state="ok"),
    FileCase(name="crlf", body=b"line one\r\nline two\r\n", file_state="ok"),
    FileCase(name="empty", body=b"", file_state="ok"),
    FileCase(name="nul_byte", body=b"before\x00after\n", file_state="ok"),
    FileCase(name="latin1", body=b"caf\xe9\n", file_state="not_text"),
    FileCase(name="cut_multibyte", body="日本".encode()[:-1], file_state="not_text"),
    FileCase(name="utf16_bom", body="words\n".encode("utf-16"), file_state="not_text"),
    FileCase(name="missing", body=None, file_state="missing"),
    FileCase(name="link", body=None, file_state="link", link=True),
    FileCase(name="too_large", body=b"a" * (LIBRARY_MAX_BODY_BYTES + 1), file_state="too_large"),
    FileCase(name="unreadable", body=b"locked\n", file_state="unreadable", unreadable=True),
]


@pytest.fixture
def page(write_report):
    return write_report(markdown=HEAD).page_id


def _detail(*, library_api, page_id):
    response = library_api.get(f"{PAGES}/{page_id}")
    assert response.status_code == 200
    return response.json()


def _file(*, factory_home, library_api, page_id) -> Path:
    detail = _detail(library_api=library_api, page_id=page_id)
    return factory_home.home / "library" / detail["project_id"] / detail["path"]


def _version_count(*, factory_home, page_id):
    (count,), = factory_home.rows(sql="SELECT count(*) FROM page_versions WHERE page_id = ?", parameters=(page_id,))
    return count


def _listed(*, library_api, page_id):
    pages = library_api.get(PAGES, params={"project_id": "alpha"}).json()["pages"]
    return next(listed for listed in pages if listed["page_id"] == page_id)


def _restore_file(*, library_api, page_id, body=None):
    return library_api.post(f"{PAGES}/{page_id}/file", headers=WINDOW, json=body)


def _pending_version(*, factory_home, page_id):
    (pending,), = factory_home.rows(sql="SELECT pending_version FROM library_pages WHERE page_id = ?", parameters=(page_id,))
    return pending


def _identity(path: Path) -> tuple[int, int, int]:
    info = path.lstat()
    return info.st_ino, info.st_size, info.st_mtime_ns


def _unwritable(**_):
    raise PermissionError("the folder is read-only")


def _put(*, case: FileCase, path: Path) -> Path | None:
    """Leave the page's file in the case's state, and return a link's target."""
    path.unlink()
    if case.link:
        target = path.with_name("elsewhere.md")
        target.write_bytes(b"the link's target\n")
        path.symlink_to(target)
        return target
    if case.body is not None:
        path.write_bytes(case.body)
    if case.unreadable:
        path.chmod(0)
    return None


def _skip_when_root(case: FileCase):
    if case.unreadable and (os.name == "nt" or os.geteuid() == 0):
        pytest.skip("requires POSIX read permissions as a regular user")


@pytest.mark.parametrize("case", CORPUS, ids=lambda case: case.name)
def test_a_read_names_the_file_state_and_only_text_becomes_a_version(factory_home, page, library_api, case):
    _skip_when_root(case)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page)
    target = _put(case=case, path=path)
    listed = _listed(library_api=library_api, page_id=page)
    assert listed["file_missing"] is (case.file_state == "missing")
    assert listed["file_link"] is case.link
    detail = _detail(library_api=library_api, page_id=page)
    assert detail["file_state"] == case.file_state
    assert detail["file_missing"] is (case.file_state == "missing")
    assert detail["file_link"] is case.link
    if case.is_text:
        assert (detail["version"], detail["body_markdown"]) == (2, case.body.decode())
    else:
        assert (detail["version"], detail["body_markdown"]) == (1, HEAD)
    assert _version_count(factory_home=factory_home, page_id=page) == (2 if case.is_text else 1)
    # A read never changes the file.
    if case.unreadable:
        path.chmod(0o600)
    if case.link:
        assert path.is_symlink() and target.read_bytes() == b"the link's target\n"
    elif case.body is None:
        assert not path.exists()
    else:
        assert path.read_bytes() == case.body


@pytest.mark.parametrize("case", CORPUS, ids=lambda case: case.name)
def test_restore_file_writes_a_missing_file_replaces_one_cowork_cannot_keep_when_confirmed_and_refuses_over_text(
    factory_home, page, library_api, case,
):
    _skip_when_root(case)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page)
    target = _put(case=case, path=path)
    before = _identity(path) if case.body is not None or case.link else None
    response = _restore_file(library_api=library_api, page_id=page)
    if case.is_text:
        assert response.status_code == 409
        assert response.json()["detail"] == {"error": "file_changed"}
        assert path.read_bytes() == case.body
        assert _version_count(factory_home=factory_home, page_id=page) == 2
        return
    if case.file_state != "missing":
        # Without the user's confirm, a file Cowork can't keep stays as it is.
        assert response.status_code == 409
        assert response.json()["detail"] == {"error": "file_state_changed"}
        assert _identity(path) == before
        if case.link:
            assert path.is_symlink()
        elif not case.unreadable:
            assert path.read_bytes() == case.body
        response = _restore_file(library_api=library_api, page_id=page, body={"confirmed": True})
    assert response.status_code == 204
    assert not path.is_symlink()
    assert path.read_bytes() == HEAD.encode()
    if target is not None:
        assert target.read_bytes() == b"the link's target\n"
    assert _version_count(factory_home=factory_home, page_id=page) == 1
    detail = _detail(library_api=library_api, page_id=page)
    assert (detail["file_state"], detail["version"]) == ("ok", 1)
    assert _listed(library_api=library_api, page_id=page)["file_missing"] is False


def test_restore_file_over_an_unchanged_file_changes_nothing(factory_home, page, library_api):
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page)
    before = path.stat()
    assert _restore_file(library_api=library_api, page_id=page).status_code == 204
    after = path.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert _version_count(factory_home=factory_home, page_id=page) == 1


def test_a_linked_kind_folder_stays_read_only_through_pending_recovery(factory_home, page, write_report, library_api, monkeypatch):
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page)
    with monkeypatch.context() as patch:
        patch.setattr(library, "_publish_file", _unwritable)
        write_report(markdown="Saved head", page_id=page, base_version=1)
    original = path.parent.with_name("moved-folder")
    path.parent.rename(original)
    path.parent.symlink_to(original, target_is_directory=True)

    library.recover_pending_pages(db_uri=factory_home.db_uri)
    library.capture_outside_edits(db_uri=factory_home.db_uri)
    listed = _listed(library_api=library_api, page_id=page)
    assert listed["file_link"] and not listed["file_missing"]
    detail = _detail(library_api=library_api, page_id=page)
    assert (detail["file_state"], detail["body_markdown"], detail["version"]) == ("link", "Saved head", 2)
    assert _pending_version(factory_home=factory_home, page_id=page) == 2
    restore = _restore_file(library_api=library_api, page_id=page, body={"confirmed": True})
    assert restore.status_code == 409
    assert restore.json()["detail"] == {"error": "page_file_unwritable"}
    assert (original / path.name).read_text() == HEAD


def test_watcher_registration_uses_only_listed_page_records(factory_home, page, write_report, library_api, monkeypatch):
    first = _file(factory_home=factory_home, library_api=library_api, page_id=page)
    second = write_report(title="Another finding").page_id
    other = _file(factory_home=factory_home, library_api=library_api, page_id=second)
    first.with_name("unregistered.md").write_text("A scratch file")
    library.trash_page(db_uri=factory_home.db_uri, owner_user_id="owner", page_id=second)

    def no_content(**_):
        pytest.fail("The watcher index read a file")

    monkeypatch.setattr(library, "_read_page_file", no_content)
    def registered() -> dict:
        targets = library.page_watch_targets(db_uri=factory_home.db_uri).pages
        return {path: (target.page_id, target.project_id) for path, target in targets.items()}

    assert registered() == {first: (page, "alpha")}
    library.restore_trashed_page(db_uri=factory_home.db_uri, owner_user_id="owner", page_id=second)
    assert registered() == {first: (page, "alpha"), other: (second, "alpha")}


def test_restore_file_that_cannot_write_refuses_and_leaves_the_file_missing(factory_home, page, library_api, monkeypatch):
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page)
    path.unlink()

    def refused(**_):
        raise PermissionError("the folder is read-only")

    monkeypatch.setattr(library, "_publish_file", refused)
    response = _restore_file(library_api=library_api, page_id=page)
    assert response.status_code == 409
    assert response.json()["detail"] == {"error": "page_file_unwritable"}
    assert not path.exists()
    assert _detail(library_api=library_api, page_id=page)["file_state"] == "missing"


def test_restore_file_tells_an_open_library(factory_home, page, library_api, monkeypatch):
    from cowork.factory.notifier import notifier_for

    _file(factory_home=factory_home, library_api=library_api, page_id=page).unlink()
    calls = []
    monkeypatch.setattr(notifier_for(db_uri=factory_home.db_uri), "publish_state_change", lambda: calls.append("state"))
    assert _restore_file(library_api=library_api, page_id=page).status_code == 204
    assert calls == ["state"]


def test_restore_file_is_404_for_an_unknown_page_and_another_owners_page(write_report, library_api):
    others = write_report(owner="someone-else", title="Not yours")
    for page_id in ("pg_missing", others.page_id):
        assert _restore_file(library_api=library_api, page_id=page_id).status_code == 404


def test_restore_file_asks_again_for_bytes_put_back_after_the_list_said_missing(factory_home, page, library_api):
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page)
    path.unlink()
    assert _listed(library_api=library_api, page_id=page)["file_missing"] is True
    # The window still shows the missing line when an editor writes Latin-1 back.
    path.write_bytes(b"caf\xe9\n")
    for body in (None, {}, {"confirmed": False}):
        refused = _restore_file(library_api=library_api, page_id=page, body=body)
        assert refused.status_code == 409, body
        assert refused.json()["detail"] == {"error": "file_state_changed"}
        assert path.read_bytes() == b"caf\xe9\n"
    assert _restore_file(library_api=library_api, page_id=page, body={"confirmed": "yes"}).status_code == 422
    assert path.read_bytes() == b"caf\xe9\n"
    assert _restore_file(library_api=library_api, page_id=page, body={"confirmed": True}).status_code == 204
    assert path.read_bytes() == HEAD.encode()
    assert _version_count(factory_home=factory_home, page_id=page) == 1


def test_a_confirmed_restore_file_keeps_text_saved_after_the_ask(factory_home, page, library_api):
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page)
    path.write_bytes(b"caf\xe9\n")
    assert _detail(library_api=library_api, page_id=page)["file_state"] == "not_text"
    # The user saves the file as UTF-8 while the window's ask is open, then confirms.
    saved = "café\n".encode()
    path.write_bytes(saved)
    refused = _restore_file(library_api=library_api, page_id=page, body={"confirmed": True})
    assert refused.status_code == 409
    assert refused.json()["detail"] == {"error": "file_changed"}
    assert path.read_bytes() == saved
    assert _version_count(factory_home=factory_home, page_id=page) == 2
    detail = _detail(library_api=library_api, page_id=page)
    assert (detail["file_state"], detail["version"], detail["body_markdown"]) == ("ok", 2, "café\n")


def test_restore_file_needs_the_confirm_to_replace_a_file_it_cannot_read(factory_home, page, library_api, monkeypatch):
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page)

    def failed(**_):
        raise OSError(errno.EIO, "the disk failed")

    monkeypatch.setattr(library, "_read_page_file", failed)
    path.write_bytes(b"the user's words\n")
    refused = _restore_file(library_api=library_api, page_id=page)
    assert refused.status_code == 409
    assert refused.json()["detail"] == {"error": "file_state_changed"}
    assert path.read_bytes() == b"the user's words\n"
    assert _restore_file(library_api=library_api, page_id=page, body={"confirmed": True}).status_code == 204
    assert path.read_bytes() == HEAD.encode()


@pytest.mark.parametrize(("body", "file_state"), [
    (b"caf\xe9\n", "not_text"), (b"a" * (LIBRARY_MAX_BODY_BYTES + 1), "too_large"),
], ids=["not_text", "too_large"])
def test_a_pending_write_held_by_a_file_cowork_cannot_keep_names_that_file(
    factory_home, page, write_report, library_api, monkeypatch, body, file_state,
):
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page)
    with monkeypatch.context() as patch:
        patch.setattr(library, "_publish_file", _unwritable)
        write_report(markdown="# Clock test\n\nThe clock stops.\n", page_id=page, base_version=1)
    path.write_bytes(body)
    detail = _detail(library_api=library_api, page_id=page)
    assert (detail["file_state"], detail["version"]) == (file_state, 2)
    assert _pending_version(factory_home=factory_home, page_id=page) == 2
    assert path.read_bytes() == body
    assert _version_count(factory_home=factory_home, page_id=page) == 2
    assert _restore_file(library_api=library_api, page_id=page).json()["detail"] == {"error": "file_state_changed"}
    assert _restore_file(library_api=library_api, page_id=page, body={"confirmed": True}).status_code == 204
    assert path.read_bytes() == b"# Clock test\n\nThe clock stops.\n"
    assert _pending_version(factory_home=factory_home, page_id=page) is None


def test_a_version_restore_refuses_a_file_that_is_not_utf8_and_leaves_it(factory_home, page, write_report, library_api):
    write_report(markdown="# Clock test\n\nThe clock stops.\n", page_id=page, base_version=1)
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page)
    path.write_bytes(b"caf\xe9\n")
    refused = library_api.post(
        f"{PAGES}/{page}/versions/1/restore", json={"base_version": 2, "restore_id": str(uuid.uuid4())}, headers=WINDOW
    )
    assert refused.status_code == 409
    assert refused.json()["detail"] == {"error": "page_file_not_text"}
    assert path.read_bytes() == b"caf\xe9\n"
    assert _version_count(factory_home=factory_home, page_id=page) == 2


@pytest.fixture
def two_folders(factory_home, page, write_report, library_api):
    """Four findings pages in one kind folder and a plan in another, with
    each page's file path."""
    findings = [page, *(write_report(title=f"Finding {n}", markdown=f"# {n}\n").page_id for n in range(3))]
    plan = write_report(title="Rollout", kind="plan", markdown="# Rollout\n").page_id
    return {
        page_id: _file(factory_home=factory_home, library_api=library_api, page_id=page_id)
        for page_id in (*findings, plan)
    }


def _file_missing(*, library_api) -> dict[str, bool]:
    pages = library_api.get(PAGES, params={"project_id": "alpha"}).json()["pages"]
    return {listed["page_id"]: listed["file_missing"] for listed in pages}


def _list_stat_warnings(*, caplog) -> list[logging.LogRecord]:
    return [
        record for record in caplog.records
        if record.name == library.__name__ and record.levelno == logging.WARNING
        and getattr(record, "event", None) == "factory_library_list_stat"
    ]


def test_a_list_opens_each_kind_folder_once_and_checks_each_name_in_it(two_folders, library_api, monkeypatch, caplog):
    findings = [page_id for page_id, path in two_folders.items() if path.parent.name == "findings"]
    plan, = (page_id for page_id, path in two_folders.items() if path.parent.name == "plan")
    unlinked, linked = findings[1], findings[2]
    two_folders[unlinked].unlink()
    two_folders[linked].unlink()
    two_folders[linked].symlink_to(two_folders[findings[0]])
    shutil.rmtree(two_folders[plan].parent)
    folders, names = [], []
    page_folder, lstat = library._page_folder, library.dir_lstat

    def counted_folder(*, folder, create):
        folders.append(folder.names[-1])
        return page_folder(folder=folder, create=create)

    def counted_lstat(folder, name):
        names.append(name)
        return lstat(folder, name)

    monkeypatch.setattr(library, "_page_folder", counted_folder)
    monkeypatch.setattr(library, "dir_lstat", counted_lstat)
    with caplog.at_level(logging.WARNING, logger=library.__name__):
        missing = _file_missing(library_api=library_api)
    assert sorted(folders) == ["findings", "plan"]
    assert sorted(names) == sorted(two_folders[page_id].name for page_id in findings)
    assert missing == {page_id: page_id in (unlinked, plan) for page_id in two_folders}
    assert _list_stat_warnings(caplog=caplog) == []


def test_a_list_leaves_the_pages_it_cannot_check_unchecked_with_one_warning(two_folders, library_api, monkeypatch, caplog):
    findings = [page_id for page_id, path in two_folders.items() if path.parent.name == "findings"]
    plan, = (page_id for page_id, path in two_folders.items() if path.parent.name == "plan")
    page_folder, lstat = library._page_folder, library.dir_lstat
    refused_name = two_folders[plan].name

    def unreachable_findings(*, folder, create):
        if folder.names[-1] == "findings":
            raise PermissionError(errno.EACCES, "the folder is locked")
        return page_folder(folder=folder, create=create)

    def refused_lstat(folder, name):
        if name == refused_name:
            raise PermissionError(errno.EACCES, "the name is locked")
        return lstat(folder, name)

    monkeypatch.setattr(library, "_page_folder", unreachable_findings)
    monkeypatch.setattr(library, "dir_lstat", refused_lstat)
    with caplog.at_level(logging.WARNING, logger=library.__name__):
        missing = _file_missing(library_api=library_api)
    assert missing == dict.fromkeys(two_folders, False)
    warning, = _list_stat_warnings(caplog=caplog)
    assert (warning.unchecked_pages, warning.error_class) == (len(findings) + 1, "PermissionError")


def test_directory_at_registered_name_is_missing_in_both_list_and_reader(factory_home, page, library_api):
    path = _file(factory_home=factory_home, library_api=library_api, page_id=page)
    path.unlink()
    path.mkdir()
    assert _listed(library_api=library_api, page_id=page)["file_missing"] is True
    detail = _detail(library_api=library_api, page_id=page)
    assert detail["file_state"] == "missing"
    assert detail["body_markdown"] == HEAD


@pytest.mark.skipif(os.name != "nt", reason="Windows file sharing")
def test_windows_editor_can_replace_a_registered_file_while_the_old_file_is_open(tmp_path):
    from cowork.factory.watched_files import open_named_file

    page = tmp_path / "page.md"
    replacement = tmp_path / "pending.md"
    page.write_bytes(b"first")
    replacement.write_bytes(b"second")
    with open_named_file(base=tmp_path, parts=(page.name,)) as fd:
        replacement.replace(page)
        assert os.read(fd, 5) == b"first"
    assert page.read_bytes() == b"second"
