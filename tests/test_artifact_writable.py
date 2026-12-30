"""Which existing artifacts a cloud turn's pod may write."""
from __future__ import annotations

import errno
import os
from pathlib import Path
from uuid import uuid4

import pytest

from cowork.db.scoped import LOCAL_SCOPE, TenantScope
from cowork.services import artifact_ownership as ownership
from cowork.services.artifact_writable import (
    artifact_folder_times,
    read_writable_artifacts,
    writable_artifacts_for_turn,
)
from tests._staging import shared_artifact, shared_root
from tests.test_artifact_ownership import make_project, project_root, scoped

pytestmark = pytest.mark.usefixtures("cleanup_tmp_projects")


@pytest.fixture
def org_id() -> str:
    return str(uuid4())


@pytest.fixture
def users() -> tuple[str, str]:
    return str(uuid4()), str(uuid4())


def _aged(folder: Path, age_s: int) -> None:
    stamp = 1_700_000_000 - age_s
    os.utime(folder, (stamp, stamp), follow_symlinks=False)


def _project(tmp_path, org_id, mine, theirs):
    """Two artifacts of `mine`, one of `theirs`, one without an owner, and a
    link and a file whose names `mine` owns."""
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    _aged(shared_artifact(path, "old-mine", {"index.html": b"1"}), 300)
    _aged(shared_artifact(path, "new-mine", {"index.html": b"1"}), 100)
    _aged(shared_artifact(path, "theirs", {"index.html": b"1"}), 50)
    _aged(shared_artifact(path, "nobody", {"index.html": b"1"}), 40)
    (shared_root(path) / "link-mine").symlink_to("theirs")
    (shared_root(path) / "file-mine").write_text("not a folder")
    with scoped(org_id) as session:
        for slug, owner in (
            ("old-mine", mine), ("new-mine", mine), ("theirs", theirs), ("link-mine", mine), ("file-mine", mine),
        ):
            ownership.record_artifact_owner(session, project.id, slug, owner, action="create")
        session.commit()
    return project


async def _for_turn(project, scope):
    return await writable_artifacts_for_turn(
        scope=scope, project_path=Path(project.path), project_id=str(project.id),
        artifacts_base=project_root(project).base,
    )


def test_the_listing_takes_real_folders_only_newest_first(tmp_path, org_id, users):
    project = _project(tmp_path, org_id, *users)
    (shared_root(Path(project.path)) / ".commit-new-x").mkdir()

    folders = artifact_folder_times(Path(project.path))

    assert [slug for slug, _ in folders] == ["nobody", "theirs", "new-mine", "old-mine"]


def test_a_project_without_an_artifacts_root_lists_nothing(tmp_path):
    assert artifact_folder_times(tmp_path) == []


def test_a_link_in_place_of_the_artifacts_root_is_refused(tmp_path):
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / ".anton").mkdir()
    (tmp_path / ".anton" / "artifacts").symlink_to(tmp_path / "elsewhere")

    with pytest.raises(OSError):
        artifact_folder_times(tmp_path)


async def test_a_folder_name_that_is_not_utf8_is_left_out_and_the_rest_stays_writable(tmp_path, org_id, users):
    mine, theirs = users
    project = _project(tmp_path, org_id, mine, theirs)
    try:
        os.mkdir(os.fsencode(shared_root(Path(project.path))) + b"/bad\xff")
    except OSError as exc:
        if exc.errno != errno.EILSEQ:
            raise
        pytest.skip("this file system refuses file names that are not UTF-8")

    assert "bad\udcff" not in [slug for slug, _ in artifact_folder_times(Path(project.path))]
    assert await _for_turn(project, TenantScope(org_mode=True, org_id=org_id, user_id=mine)) == ["new-mine", "old-mine"]


def test_only_the_users_own_artifacts_are_writable_in_the_order_given(tmp_path, org_id, users):
    mine, theirs = users
    project = _project(tmp_path, org_id, mine, theirs)

    with scoped(org_id, mine) as session:
        writable = read_writable_artifacts(
            session, project_id=project.id, artifacts_base=project_root(project).base,
            slugs=["nobody", "theirs", "new-mine", "old-mine"], user_id=mine,
        )

    assert writable == ["new-mine", "old-mine"]


async def test_another_members_artifact_one_without_owner_and_a_link_are_never_writable(tmp_path, org_id, users):
    """kubelet follows a link in a subPath: listing `link-mine`, which `mine`
    owns, would mount `theirs` writable for `mine`."""
    mine, theirs = users
    project = _project(tmp_path, org_id, mine, theirs)

    writable = await _for_turn(project, TenantScope(org_mode=True, org_id=org_id, user_id=mine))

    assert writable == ["new-mine", "old-mine"]


async def test_each_member_gets_their_own(tmp_path, org_id, users):
    mine, theirs = users
    project = _project(tmp_path, org_id, mine, theirs)

    assert await _for_turn(project, TenantScope(org_mode=True, org_id=org_id, user_id=theirs)) == ["theirs"]


async def test_outside_org_mode_or_without_a_user_nothing_is_writable(tmp_path, org_id, users):
    mine, theirs = users
    project = _project(tmp_path, org_id, mine, theirs)

    assert await _for_turn(project, LOCAL_SCOPE) == []
    assert await _for_turn(project, TenantScope(org_mode=True, org_id=org_id, user_id=None)) == []
    with scoped(None) as session:
        assert read_writable_artifacts(
            session, project_id=project.id, artifacts_base=project_root(project).base,
            slugs=["new-mine"], user_id=mine,
        ) == []
