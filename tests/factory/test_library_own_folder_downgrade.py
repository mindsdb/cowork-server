"""Return files and pasted images to the preceding build during a Library folder downgrade."""

import logging
import os
import shlex
import shutil
import signal
import stat
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from cowork.common.paths import rejoined_path
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import library, library_files, write_path
from cowork.factory.library_folder import save_library_folder
from tests.factory.conftest import _set_folder
from tests.factory.library_own_folder_deletes import (
    _archived_page_in_own_folder,
    _crash_after_the_move,
    _left_in,
    _mark_with_nothing_aside,
    _marker,
    _marker_of,
    _warned_about,
)
from tests.factory.test_factory_lineage import (
    LIBRARY_FOLDER_ROLLBACK,
    LIBRARY_FOLDER_ROLLBACK_HEADS,
    _factory_heads,
    _stored_factory_heads,
)
from tests.factory.test_library_own_folder_files import (
    POSIX_ONLY,
    _edit,
    _factory_alembic,
    _listed,
    _own_folder,
    _save,
)
from tests.factory.test_library_project_folder import (
    OWNER,
    PNG,
    _delete_archived,
    _delete_project,
    _put,
    _row,
    _store_page,
)

#: The root of a mounted volume no other test writes to, such as an APFS
#: disk image on a Mac, where a project's Library folder sits beside the
#: ``.Trashes`` folder Finder keeps at a volume's root.
VOLUME_ROOT_VAR = "COWORK_TEST_VOLUME_ROOT"


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes a read-only folder")
@pytest.mark.parametrize("why", ["folder-away", "read-only-kind-folder"])
def test_the_downgrade_refuses_while_it_cant_give_a_file_back_and_names_the_file(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, why,
):
    """A crash after the delete moved the person's edit aside, then the person runs the documented downgrade while
    the project's own Library folder is away, or while the kind folder is read-only. The downgrade can't give the
    file back, so it refuses before it changes anything: the alembic command line fails with a message that names
    the hidden file's path and the name it should take, the reason and what to do for that reason, says to run the
    downgrade again, and gives the whole command that runs it with the override, on the same database and to the
    same revision. The schema and the marker stay. Once the folder is back, the same command gives the edit back at
    the page's name and reaches the preceding build's head."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    away = own.with_name("Team notes (drive away)")
    if why == "folder-away":
        own.rename(away)
    else:
        file.parent.chmod(0o555)
    try:
        refused = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
    finally:
        if why == "folder-away":
            away.rename(own)
        else:
            file.parent.chmod(0o755)

    hint = {
        "folder-away": "ENOENT: its Library folder isn't there: bring it back where it was",
        "read-only-kind-folder": (
            "EACCES: a folder on its path is there but can't be read or written: make it readable and writable"
        ),
    }[why]
    command = (
        f"DATABASE_URI={shlex.quote(db_uri)} uv run alembic -c cowork/factory/alembic.ini -x set_aside=leave "
        f"downgrade {LIBRARY_FOLDER_ROLLBACK}"
    )
    assert refused.returncode != 0
    assert (
        f"  {file.parent / aside}\n    should be {file} (page {page_id}, {hint})\n"
        "Do what each file's line says, and run the downgrade again. To downgrade now and leave each of these files "
        f"under its hidden name, run it with -x set_aside=leave before downgrade:\n  {command}\n"
    ) in refused.stderr
    assert _stored_factory_heads(store=factory_home) == _factory_heads()
    assert _marker(db_uri=db_uri, page_id=page_id) == _marker_of(own=own, aside=aside)
    assert _left_in(file.parent) == {aside: words}

    again = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)

    assert again.returncode == 0, again.stdout + again.stderr
    assert _stored_factory_heads(store=factory_home) == LIBRARY_FOLDER_ROLLBACK_HEADS
    assert _left_in(file.parent) == {file.name: words}


def test_the_downgrade_with_the_override_prints_each_file_it_leaves_and_goes_on(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """With ``-x set_aside=leave``, a downgrade that can't give a file back goes on: it prints to stderr each file's
    hidden path and the name it should take, so the person sees every path under the command line, and it reaches
    the preceding build's head with no marker columns. The file stays under its hidden name."""
    db_uri = factory_home.db_uri
    own = tmp_path / "Team notes"
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=factory_work_item_project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    away = own.with_name("Team notes (drive away)")
    own.rename(away)

    left = _factory_alembic("-x", "set_aside=leave", "downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)

    assert left.returncode == 0, left.stdout + left.stderr
    assert str(file.parent / aside) in left.stderr and str(file) in left.stderr
    assert _stored_factory_heads(store=factory_home) == LIBRARY_FOLDER_ROLLBACK_HEADS
    columns = [row[1] for row in factory_home.rows(sql="PRAGMA table_info(library_pages)")]
    assert not {"set_aside_root", "set_aside_path"} & set(columns)
    assert _left_in(away / file.parent.name) == {aside: words}


@pytest.mark.parametrize("library", ["beside-the-database", "COWORK_LIBRARY_DIR"])
def test_the_downgrade_copies_each_pasted_image_back_where_the_preceding_build_reads_it(
    factory_home, factory_work_item_project, tmp_path, monkeypatch, library,
):
    """A pasted image lands in a project's own Library folder, and the preceding build, which places every page of
    the project in the store's Library folder once the folder row is gone, reads a page's images in ``images/``
    there: ``library`` beside the database, or the folder ``COWORK_LIBRARY_DIR`` names when the sidecar and the
    downgrade run with it. So the documented downgrade copies each pasted image from the folder's ``images/`` to the
    store's, private as that build's paste makes one, and the image stays in the person's folder too. A file the
    person keeps in ``images/`` is not copied, and an image the store already has under that name, as a paste before
    the Save stored it with the same bytes, counts as copied. An image whose name the store gives another file, such
    as a copy the person changed in their folder since, leaves the store's file as it is, and the downgrade prints
    the image and where it goes."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    store_library = factory_home.home / "library"
    if library == "COWORK_LIBRARY_DIR":
        store_library = tmp_path / "Pages kept elsewhere"
        monkeypatch.setenv("COWORK_LIBRARY_DIR", str(store_library))
        get_app_settings.cache_clear()
    own = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="plan")
    pasted = library_files.store_pasted_image(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, data=PNG)
    store_images = store_library / project / "images"
    earlier, changed = f"{uuid4().hex}.png", f"{uuid4().hex}.png"
    _put(folder=store_images, path=earlier, body=b"A paste before the Save, which the Save copied.")
    _put(folder=own, path=f"images/{earlier}", body=b"A paste before the Save, which the Save copied.")
    _put(folder=store_images, path=changed, body=b"The store's copy, from a paste before the Save.")
    _put(folder=own, path=f"images/{changed}", body=b"The folder's copy, which the person changed since.")
    _put(folder=own, path="images/mine.png", body=b"The person's own image.")
    in_the_folder = _left_in(own / "images")

    rolled_back = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)

    assert rolled_back.returncode == 0, rolled_back.stdout + rolled_back.stderr
    assert _stored_factory_heads(store=factory_home) == LIBRARY_FOLDER_ROLLBACK_HEADS
    image = store_images / Path(pasted.path).name
    assert _left_in(store_images) == {
        image.name: PNG, earlier: b"A paste before the Save, which the Save copied.",
        changed: b"The store's copy, from a paste before the Save.",
    }
    assert sorted(entry.name for entry in store_images.iterdir()) == sorted([image.name, earlier, changed])
    if sys.platform != "win32":
        assert stat.S_IMODE(image.stat().st_mode) == 0o600
    assert _left_in(own / "images") == in_the_folder
    assert "could not copy" not in rolled_back.stderr
    assert f"  {own / 'images' / changed}\n    goes to {store_images / changed}\n" in rolled_back.stderr + "\n"
    assert earlier not in rolled_back.stderr


#: A pasted screenshot of about 256 KiB, a PNG by its first bytes, whose copy a test cuts short.
LARGE_SHOT = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 1024

#: The documented downgrade, killed (SIGKILL, as a crash or a closed terminal ends it) once it has written half of a
#: pasted image it copies back: the sync of a file of the image's size cuts the file to half its bytes, syncs that,
#: and kills the process.
DOWNGRADE_KILLED_MID_IMAGE_COPY = """
import os, signal, stat, sys

size, real_fsync = int(sys.argv[1]), os.fsync


def cut_then_killed(fd):
    info = os.fstat(fd)
    if stat.S_ISREG(info.st_mode) and info.st_size == size:
        os.ftruncate(fd, size // 2)
        real_fsync(fd)
        os.kill(os.getpid(), signal.SIGKILL)
    real_fsync(fd)


os.fsync = cut_then_killed
from alembic.config import main

main(argv=["-c", "cowork/factory/alembic.ini", *sys.argv[2:]], prog="alembic")
"""


@pytest.mark.skipif(os.name != "posix", reason="SIGKILL is a POSIX process exit")
def test_a_downgrade_killed_while_it_copies_an_image_back_leaves_no_part_of_it_and_the_next_one_copies_it_whole(
    factory_home, factory_work_item_project, tmp_path,
):
    """The documented downgrade, killed while it writes a pasted image's copy in the store's Library folder, leaves no
    part of the image under the image's name there, since the copy takes the name only once it is whole. The same
    downgrade run again copies the whole image, so its page shows it in the preceding build."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="plan")
    pasted = library_files.store_pasted_image(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, data=LARGE_SHOT)
    store_image = factory_home.home / "library" / project / pasted.path
    write_path.dispose_engines()

    killed = subprocess.run(
        [sys.executable, "-c", DOWNGRADE_KILLED_MID_IMAGE_COPY, str(len(LARGE_SHOT)), "downgrade",
         LIBRARY_FOLDER_ROLLBACK],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=120, check=False,
        env={**os.environ, "DATABASE_URI": db_uri},
    )

    assert killed.returncode == -signal.SIGKILL, killed.stdout + killed.stderr
    assert not store_image.exists()
    rolled_back = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
    assert rolled_back.returncode == 0, rolled_back.stdout + rolled_back.stderr
    assert _stored_factory_heads(store=factory_home) == LIBRARY_FOLDER_ROLLBACK_HEADS
    assert _left_in(store_image.parent) == {store_image.name: LARGE_SHOT}
    assert sorted(entry.name for entry in store_image.parent.iterdir()) == [store_image.name]


#: The documented downgrade, killed (SIGKILL) right after it gave a pasted image's copy back its name by a hard link
#: to the staged copy, before it unlinked the staged name: the image then has two names in the store's ``images/``.
DOWNGRADE_KILLED_BETWEEN_AN_IMAGES_LINK_AND_ITS_UNLINK = """
import os, signal, sys

real_unlink = os.unlink


def killed_before_the_staged_name_goes(path, *args, **kwargs):
    name = os.path.basename(os.fspath(path))
    if name.endswith(".copy-back") and os.path.lexists(os.path.join(os.path.dirname(path), name[1:-10])):
        os.kill(os.getpid(), signal.SIGKILL)
    real_unlink(path, *args, **kwargs)


os.unlink = killed_before_the_staged_name_goes
from alembic.config import main

main(argv=["-c", "cowork/factory/alembic.ini", *sys.argv[1:]], prog="alembic")
"""


@pytest.mark.skipif(os.name != "posix", reason="SIGKILL and hard links on a POSIX volume")
def test_a_downgrade_killed_between_an_images_link_and_the_unlink_of_its_staged_name_leaves_the_next_one_name(
    factory_home, factory_work_item_project, tmp_path,
):
    """The documented downgrade, killed right after it gave a pasted image's copy its name in the store's Library
    folder by a hard link, and before it unlinked the staged name, leaves the image with a second, hidden name, which
    the preceding build's image route refuses as a hard link. The same downgrade run again unlinks that staged name, so
    the image has one name there, and its page shows it in the preceding build."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="plan")
    pasted = library_files.store_pasted_image(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, data=LARGE_SHOT)
    store_image = factory_home.home / "library" / project / pasted.path
    write_path.dispose_engines()

    killed = subprocess.run(
        [sys.executable, "-c", DOWNGRADE_KILLED_BETWEEN_AN_IMAGES_LINK_AND_ITS_UNLINK, "downgrade",
         LIBRARY_FOLDER_ROLLBACK],
        cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, timeout=120, check=False,
        env={**os.environ, "DATABASE_URI": db_uri},
    )

    assert killed.returncode == -signal.SIGKILL, killed.stdout + killed.stderr
    assert (store_image.read_bytes(), store_image.stat().st_nlink) == (LARGE_SHOT, 2)
    rolled_back = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)
    assert rolled_back.returncode == 0, rolled_back.stdout + rolled_back.stderr
    assert _stored_factory_heads(store=factory_home) == LIBRARY_FOLDER_ROLLBACK_HEADS
    assert sorted(entry.name for entry in store_image.parent.iterdir()) == [store_image.name]
    assert (store_image.read_bytes(), store_image.stat().st_nlink) == (LARGE_SHOT, 1)


def test_the_downgrade_names_each_pasted_image_it_cant_copy_back_and_goes_on(
    factory_home, factory_work_item_project, tmp_path,
):
    """While the project's own Library folder is away, the downgrade can't read its pasted images, so it prints the
    folder's ``images/`` and where its pasted images go, and goes on to the preceding build's head. The images stay
    in the person's folder."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    own = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="plan")
    pasted = library_files.store_pasted_image(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, data=PNG)
    away = own.with_name("Team notes (drive away)")
    own.rename(away)

    rolled_back = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)

    assert rolled_back.returncode == 0, rolled_back.stdout + rolled_back.stderr
    assert _stored_factory_heads(store=factory_home) == LIBRARY_FOLDER_ROLLBACK_HEADS
    store_images = factory_home.home / "library" / project / "images"
    assert f"  {own / 'images'}/<each pasted image>\n    goes to {store_images} (ENOENT)" in rolled_back.stderr
    assert not store_images.exists()
    assert _left_in(away / "images") == {Path(pasted.path).name: PNG}


def test_the_rollback_puts_a_kept_pages_pasted_images_where_its_links_read_them_from_its_new_path(
    factory_home, factory_work_item_project, tmp_path,
):
    """Three files in the project's own Library folder, at the top, one folder deep and two folders deep, each get a
    pasted screenshot from the window, whose save links it relative to the file's own folder, and then an edit in
    the person's editor, so the rollback keeps each page as a page of the store's Library folder at
    ``<kind>/<name>``, one folder deep. There the top-level page's ``images/<name>`` reads ``<kind>/images/<name>``,
    so the rollback copies the screenshot there too, private as a paste in the preceding build makes one. The page
    one folder deep reads the project's ``images/``, where the copy-back put its screenshot. The page two folders
    deep links above the project's folder from its new path, which no copy can reach, so the rollback names it and
    the link to change, and goes on."""
    import posixpath

    db_uri, project = factory_home.db_uri, factory_work_item_project
    own = _own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    pages = {}
    for path in ("plan.md", "reports/flake.md", "notes/2026/plan.md"):
        page_id, file = _listed(db_uri=db_uri, project_id=project, folder=own, path=path, body=b"# Plan\n")
        pasted = library_files.store_pasted_image(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id, data=PNG)
        _save(db_uri=db_uri, page_id=page_id, base_version=1, markdown=f"# Plan\n\n![Pasted]({pasted.link})\n")
        _edit(file=file, body=file.read_bytes() + b"\nA line from the person's own editor.\n")
        library.check_page_file(db_uri=db_uri, page_id=page_id)
        pages[path] = (page_id, pasted)

    rolled_back = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)

    assert rolled_back.returncode == 0, rolled_back.stdout + rolled_back.stderr
    store_project = factory_home.home / "library" / project
    read_at = {}
    for path, (page_id, pasted) in pages.items():
        [(kept_path,)] = factory_home.rows(sql="SELECT path FROM library_pages WHERE page_id = ?", parameters=(page_id,))
        assert kept_path.startswith("source/") and kept_path.count("/") == 1
        read_at[path] = (kept_path, posixpath.normpath(posixpath.join(posixpath.dirname(kept_path), pasted.link)))
    top = store_project / read_at["plan.md"][1]
    assert read_at["plan.md"][1] == f"source/{pages['plan.md'][1].path}"
    assert top.read_bytes() == PNG
    if sys.platform != "win32":
        assert stat.S_IMODE(top.stat().st_mode) == 0o600
    assert read_at["reports/flake.md"][1] == pages["reports/flake.md"][1].path
    assert (store_project / read_at["reports/flake.md"][1]).read_bytes() == PNG
    assert read_at["notes/2026/plan.md"][1].startswith("../")
    deep_link = pages["notes/2026/plan.md"][1].link
    assert f"  {store_project / read_at['notes/2026/plan.md'][0]}\n    was notes/2026/plan.md, and links {deep_link}" in (
        rolled_back.stderr
    )
    assert "could not copy these images a page it kept links" not in rolled_back.stderr
    assert sorted(entry.name for entry in (store_project / "source" / "images").iterdir()) == [
        Path(pages["plan.md"][1].path).name,
    ]


@pytest.fixture
def volume_root(tmp_path, record_property) -> Iterator[Path]:
    """A volume's root to pick as a project's Library folder, beside ``.Trashes`` with the mode Finder gives it at a
    volume's root (01333), which lets no one list it: the root ``VOLUME_ROOT_VAR`` names, held under a lock while
    the test runs, else a folder in ``tmp_path``. The test's ``volume_root`` property says which. Everything the
    test makes there goes afterwards."""
    import fcntl  # POSIX only, as the tests that use the root are

    named = os.environ.get(VOLUME_ROOT_VAR)
    root = rejoined_path(os.path.realpath(named)) if named else tmp_path / "Volume"
    if named:
        assert os.path.ismount(root), f"{VOLUME_ROOT_VAR} names a folder that is no volume's root"
    else:
        root.mkdir()
    record_property("volume_root", str(root) if named else "a folder in tmp_path")
    with open(root / ".cowork-test-lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        before = set(os.listdir(root))
        assert all(name.startswith(".") for name in before), f"{root} holds entries no test made"
        trashes = root / ".Trashes"
        made = not trashes.exists()
        if made:
            trashes.mkdir()
        mode = stat.S_IMODE(trashes.stat().st_mode)
        trashes.chmod(0o1333)
        try:
            yield root
        finally:
            trashes.chmod(0o755 if made else mode)
            for name in set(os.listdir(root)) - before:
                entry = root / name
                shutil.rmtree(entry) if entry.is_dir() and not entry.is_symlink() else entry.unlink()


@POSIX_ONLY
@pytest.mark.parametrize("next_run", ["start-then-delete", "downgrade"])
def test_a_marker_in_a_library_folder_at_a_volumes_root_settles_past_its_trashes_folder(
    factory_home, factory_work_item_project, volume_root, monkeypatch, caplog, next_run,
):
    """A project's own Library folder is a volume's root, beside Finder's ``.Trashes``, and the Save accepts it,
    since the Library's own walk leaves dot folders out. A delete's write fails after its mark and before its move,
    as when another process holds the store's writer, so the page's marker names a hidden file no delete made. The
    walk for that name leaves ``.Trashes`` out as well, so the next start clears the marker and the delete after it
    removes the page's file, Cowork's own bytes; or the documented downgrade finds nothing to give back and reaches
    the preceding build's head."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    save_library_folder(db_uri=db_uri, owner_user_id=OWNER, project_id=UUID(project), picked=str(volume_root))
    page_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
    file = volume_root / _row(db_uri=db_uri, page_id=page_id).path
    library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
    _mark_with_nothing_aside(home=factory_home, page_id=page_id, monkeypatch=monkeypatch, trigger="busy-writer")
    caplog.clear()

    if next_run == "downgrade":
        down = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)

        assert down.returncode == 0, down.stdout + down.stderr
        assert _stored_factory_heads(store=factory_home) == LIBRARY_FOLDER_ROLLBACK_HEADS
        assert _left_in(file.parent) == {file.name: b"# source\n"}
        return
    with caplog.at_level(logging.WARNING):
        library.recover_pending_pages(db_uri=db_uri)
        deleted = _delete_archived(db_uri=db_uri)

    assert deleted == 1
    assert _warned_about(caplog=caplog, page_id=page_id) == []
    assert _row(db_uri=db_uri, page_id=page_id) is None
    assert not file.exists()


@POSIX_ONLY
@pytest.mark.parametrize("then", ["downgrade-again", "start"])
def test_a_refused_downgrade_run_again_or_a_start_settles_the_marker_of_a_file_it_gave_back_at_a_volumes_root(
    factory_home, factory_work_item_project, add_factory_project, volume_root, tmp_path, monkeypatch, caplog, then,
):
    """Two projects each have a page whose file a crashed delete left aside: alpha's Library folder is a volume's
    root, beside Finder's ``.Trashes``, and beta's is away. The downgrade gives alpha's edit back at its page's name
    and refuses for beta's file, before it changes the schema, so both markers stay. For beta's file, its message
    gives the reason, what to do, and the whole command that runs the downgrade again with the override. Once
    beta's folder is back, the same downgrade, or the sidecar's next start, finds alpha's hidden name nowhere, since
    each walk leaves ``.Trashes`` out, so neither refuses for alpha's file nor keeps its marker, and beta's edit
    comes back at its page's name."""
    db_uri = factory_home.db_uri
    alpha, beta = factory_work_item_project, add_factory_project(name="beta")
    save_library_folder(db_uri=db_uri, owner_user_id=OWNER, project_id=UUID(alpha), picked=str(volume_root))
    beta_notes = tmp_path / "Beta notes"
    beta_notes.mkdir()
    _set_folder(db_uri=db_uri, project_id=beta, folder=beta_notes)
    pages = {}
    for project, root in ((alpha, volume_root), (beta, beta_notes)):
        page_id = _store_page(db_uri=db_uri, project_id=project, kind="source")
        file = root / _row(db_uri=db_uri, page_id=page_id).path
        library.trash_page(db_uri=db_uri, owner_user_id=OWNER, page_id=page_id)
        words = f"# source\n\n{project}'s own notes, in no version.\n".encode()
        _edit(file=file, body=words)
        aside = _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
        pages[project] = (page_id, file, words, aside)
    (alpha_id, alpha_file, alpha_words, _), (beta_id, beta_file, beta_words, beta_aside) = pages[alpha], pages[beta]
    away = beta_notes.with_name("Beta notes (drive away)")
    beta_notes.rename(away)

    refused = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)

    command = (
        f"DATABASE_URI={shlex.quote(db_uri)} uv run alembic -c cowork/factory/alembic.ini -x set_aside=leave "
        f"downgrade {LIBRARY_FOLDER_ROLLBACK}"
    )
    assert refused.returncode != 0
    assert (
        f":\n  {beta_file.parent / beta_aside}\n    should be {beta_file} "
        f"(page {beta_id}, ENOENT: its Library folder isn't there: bring it back where it was)\n"
        "Do what each file's line says, and run the downgrade again. To downgrade now and leave each of these files "
        f"under its hidden name, run it with -x set_aside=leave before downgrade:\n  {command}\n"
    ) in refused.stderr
    assert str(alpha_file) not in refused.stderr
    assert _stored_factory_heads(store=factory_home) == _factory_heads()
    assert None not in (_marker(db_uri=db_uri, page_id=alpha_id), _marker(db_uri=db_uri, page_id=beta_id))
    assert _left_in(alpha_file.parent) == {alpha_file.name: alpha_words}
    away.rename(beta_notes)

    if then == "downgrade-again":
        again = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)

        assert again.returncode == 0, again.stdout + again.stderr
        assert _stored_factory_heads(store=factory_home) == LIBRARY_FOLDER_ROLLBACK_HEADS
    else:
        with caplog.at_level(logging.WARNING):
            library.recover_pending_pages(db_uri=db_uri)

        assert _warned_about(caplog=caplog, page_id=alpha_id) == _warned_about(caplog=caplog, page_id=beta_id) == []
        assert _marker(db_uri=db_uri, page_id=alpha_id) is _marker(db_uri=db_uri, page_id=beta_id) is None
    assert _left_in(alpha_file.parent) == {alpha_file.name: alpha_words}
    assert _left_in(beta_file.parent) == {beta_file.name: beta_words}


def test_the_downgrade_gives_back_the_file_of_a_page_whose_project_was_deleted(
    factory_home, factory_work_item_project, tmp_path, monkeypatch,
):
    """A crash after the delete moved the person's edit aside, then the person deletes the project, whose cascade
    takes its Library folder's row, and runs the documented downgrade before any start of this build. The marker
    records the former Library folder, so the downgrade finds the file there with no folder row and gives the edit
    back at the page's name."""
    db_uri, project = factory_home.db_uri, factory_work_item_project
    page_id, file = _archived_page_in_own_folder(db_uri=db_uri, project_id=project, tmp_path=tmp_path)
    words = b"# source\n\nThe person's own notes, in no version.\n"
    _edit(file=file, body=words)
    _crash_after_the_move(home=factory_home, page_id=page_id, file=file, monkeypatch=monkeypatch)
    _delete_project(db_uri=db_uri, project_id=project)

    down = _factory_alembic("downgrade", LIBRARY_FOLDER_ROLLBACK, db_uri=db_uri)

    assert down.returncode == 0, down.stdout + down.stderr
    assert _stored_factory_heads(store=factory_home) == LIBRARY_FOLDER_ROLLBACK_HEADS
    assert _left_in(file.parent) == {file.name: words}
