"""The artifact commit service: who may change an artifact, and commit_staged end to end."""
from __future__ import annotations

import errno
import json
import shutil
from pathlib import Path
from uuid import uuid4

import pytest
from anton.core.artifacts import staging_contract as sc

from cowork.db.scoped import TenantScope
from cowork.services import artifact_commit
from cowork.services.artifact_commit import (
    SlugCommit,
    SourceAccess,
    StagingTurn,
    commit_staged,
    effective_source_access,
)
from cowork.services.artifact_commit_locks import held_slug
from cowork.services.artifact_ownership import record_artifact_owner, resolve_artifact_owner
from cowork.services.artifact_staging_apply import PathLists
from tests._staging import checkout, metadata, shared_artifact, shared_root, stage, staging_root
from tests.test_artifact_ownership import make_project, project_root, scoped

pytestmark = pytest.mark.usefixtures("cleanup_tmp_projects")


@pytest.fixture
def org_id() -> str:
    return str(uuid4())


@pytest.fixture
def users() -> tuple[str, str]:
    return str(uuid4()), str(uuid4())


def test_the_recorded_owner_owns_and_everyone_else_views(tmp_path, org_id, users):
    project = make_project(tmp_path, org_id)
    root = project_root(project)
    with scoped(org_id) as session:
        record_artifact_owner(session, project.id, "mine", users[0], action="create")
        record_artifact_owner(session, project.id, "theirs", users[1], action="create")

    with scoped(org_id, users[0]) as session:
        access = effective_source_access(
            session, project_id=str(project.id), artifacts_base=root.base,
            slugs=["mine", "theirs", "nobody"], user_id=users[0],
        )

    assert access == {
        "mine": SourceAccess("owner", users[0], True),
        "theirs": SourceAccess("view", users[1], True),
        "nobody": SourceAccess("view", None, False),
    }


def test_a_turn_without_a_user_owns_nothing(tmp_path, org_id, users):
    project = make_project(tmp_path, org_id)
    root = project_root(project)
    with scoped(org_id) as session:
        record_artifact_owner(session, project.id, "mine", users[0], action="create")

    with scoped(org_id) as session:
        access = effective_source_access(
            session, project_id=str(project.id), artifacts_base=root.base, slugs=["mine"], user_id=None,
        )

    assert access["mine"].level == "view"


def test_the_wire_form_names_the_owner_only_for_not_owner():
    refused = SlugCommit("report", "refused", reason="not_owner", owner_id="u2", name="Report")
    saved = SlugCommit("chart", "saved", skipped=("latest.csv",))

    assert refused.wire("Ann") == {
        "slug": "report", "status": "refused", "reason": "not_owner", "owner": "Ann", "detail": None, "skipped": [],
    }
    assert saved.wire(None) == {
        "slug": "chart", "status": "saved", "reason": None, "owner": None, "detail": None,
        "skipped": ["latest.csv"],
    }


def test_a_silent_result_goes_on_the_wire_as_unchanged():
    assert SlugCommit("draft", "unchanged", silent=True).wire(None)["status"] == "unchanged"


def _turn(project, org_id, user, conversation) -> StagingTurn:
    return StagingTurn(
        scope=TenantScope(org_mode=True, org_id=org_id, user_id=user), conversation_id=conversation,
        project_id=str(project.id), project_path=Path(project.path), artifacts_base=shared_root(Path(project.path)),
        user_id=user,
    )


def _own(project, org_id, slug, user):
    with scoped(org_id) as session:
        record_artifact_owner(session, project.id, slug, user, action="create")
        session.commit()


async def test_the_owner_saves_an_existing_artifact(tmp_path, org_id, users):
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    shared = shared_artifact(path, "report", {"index.html": b"v1"})
    _own(project, org_id, "report", users[0])
    conversation = uuid4()
    (checkout(path, conversation, "report") / "index.html").write_bytes(b"v2")

    [result] = await commit_staged(_turn(project, org_id, users[0], conversation), lock_wait_s=0)

    assert (result.slug, result.status, result.name) == ("report", "saved", "Report")
    assert (shared / "index.html").read_bytes() == b"v2"


async def test_another_members_artifact_is_refused_and_untouched(tmp_path, org_id, users):
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    shared = shared_artifact(path, "report", {"index.html": b"v1"})
    _own(project, org_id, "report", users[1])
    conversation = uuid4()
    (checkout(path, conversation, "report") / "index.html").write_bytes(b"v2")

    [result] = await commit_staged(_turn(project, org_id, users[0], conversation), lock_wait_s=0)

    assert (result.status, result.reason, result.owner_id) == ("refused", "not_owner", users[1])
    assert (shared / "index.html").read_bytes() == b"v1"


async def test_an_artifact_without_an_owner_is_refused(tmp_path, org_id, users):
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    shared_artifact(path, "report", {"index.html": b"v1"})
    conversation = uuid4()
    checkout(path, conversation, "report")

    [result] = await commit_staged(_turn(project, org_id, users[0], conversation), lock_wait_s=0)

    assert (result.status, result.reason) == ("refused", "no_owner")


async def test_a_new_artifact_is_owned_before_its_folder_exists(tmp_path, org_id, users, monkeypatch):
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    conversation = uuid4()
    stage(path, conversation, "fresh-1a2b3c4d", {"index.html": b"new"}, kind=sc.BASE_KIND_CREATE,
          meta=metadata("fresh-1a2b3c4d", name="Fresh"))
    seen = []
    apply = artifact_commit.apply_staged

    def spy(**kwargs):
        with scoped(org_id) as session:
            seen.append(resolve_artifact_owner(session, project_root(project), kwargs["slug"]).owner_user_id)
        seen.append((shared_root(path) / kwargs["slug"]).exists())
        return apply(**kwargs)

    monkeypatch.setattr(artifact_commit, "apply_staged", spy)
    [result] = await commit_staged(_turn(project, org_id, users[0], conversation), lock_wait_s=0)

    assert result.status == "saved"
    assert seen == [users[0], False]
    assert (shared_root(path) / "fresh-1a2b3c4d" / "index.html").read_bytes() == b"new"


async def test_a_new_artifact_with_another_artifacts_id_is_refused(tmp_path, org_id, users):
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    conversation = uuid4()
    shared_artifact(path, "report-1a2b3c4d", {"index.html": b"theirs"})
    stage(path, conversation, "copy-1a2b3c4d", {"index.html": b"copy"}, kind=sc.BASE_KIND_CREATE)

    [result] = await commit_staged(_turn(project, org_id, users[0], conversation), lock_wait_s=0)

    assert (result.status, result.reason, result.detail) == (
        "refused", "invalid_staging", "another artifact already has this id",
    )
    assert not (shared_root(path) / "copy-1a2b3c4d").exists()
    assert (shared_root(path) / "report-1a2b3c4d" / "index.html").read_bytes() == b"theirs"


@pytest.mark.parametrize("kind,marker", [(sc.BASE_KIND_CHECKOUT, ""), (sc.BASE_KIND_CREATE, sc.MARKER_SAVED)])
async def test_an_artifact_deleted_during_the_turn_is_not_made_again(tmp_path, org_id, users, kind, marker):
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    conversation = uuid4()
    stage(path, conversation, "report", {"index.html": b"x"}, kind=kind, marker=marker)

    [result] = await commit_staged(_turn(project, org_id, users[0], conversation), lock_wait_s=0)

    assert (result.status, result.reason) == ("refused", "deleted")
    assert not (shared_root(path) / "report").exists()


async def test_a_create_the_pod_undid_is_skipped_silently(tmp_path, org_id, users):
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    conversation = uuid4()
    shutil.rmtree(stage(path, conversation, "fresh", {}, kind=sc.BASE_KIND_CREATE))

    [result] = await commit_staged(_turn(project, org_id, users[0], conversation), lock_wait_s=0)

    assert (result.status, result.silent) == ("unchanged", True)


async def test_a_link_in_place_of_a_new_artifacts_staged_folder_is_refused(tmp_path, org_id, users):
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    conversation = uuid4()
    staged = stage(path, conversation, "fresh", {"index.html": b"x"}, kind=sc.BASE_KIND_CREATE)
    shutil.rmtree(staged)
    staged.symlink_to(tmp_path)

    [result] = await commit_staged(_turn(project, org_id, users[0], conversation), lock_wait_s=0)

    assert (result.status, result.reason, result.silent) == ("refused", "invalid_staging", False)


async def test_a_database_that_does_not_answer_makes_the_commit_unavailable(tmp_path, org_id, users, monkeypatch):
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    conversation = uuid4()
    stage(path, conversation, "fresh", {"index.html": b"x"}, kind=sc.BASE_KIND_CREATE)

    def busy(session, **kwargs):
        raise artifact_commit.DatabaseBusy("no connection")

    monkeypatch.setattr(artifact_commit, "decide", busy)
    with pytest.raises(artifact_commit.CommitUnavailable):
        await commit_staged(_turn(project, org_id, users[0], conversation), lock_wait_s=0)


async def test_a_link_in_place_of_the_manifest_commits_nothing(tmp_path, org_id, users):
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    conversation = uuid4()
    stage(path, conversation, "fresh", {"index.html": b"x"}, kind=sc.BASE_KIND_CREATE)
    manifest = staging_root(path, conversation) / sc.MANIFEST_DIRNAME
    shutil.rmtree(manifest)
    manifest.symlink_to(tmp_path)

    assert await commit_staged(_turn(project, org_id, users[0], conversation), lock_wait_s=0) == []
    assert not (shared_root(path) / "fresh").exists()


async def test_a_link_in_place_of_the_commit_state_falls_back_to_the_base(tmp_path, org_id, users):
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    shared = shared_artifact(path, "report", {"index.html": b"v1"})
    _own(project, org_id, "report", users[0])
    conversation = uuid4()
    (checkout(path, conversation, "report") / "index.html").write_bytes(b"v2")
    (staging_root(path, conversation) / sc.COMMITTED_DIRNAME).symlink_to(tmp_path)

    [result] = await commit_staged(_turn(project, org_id, users[0], conversation), lock_wait_s=0)

    assert result.status == "saved"
    assert (shared / "index.html").read_bytes() == b"v2"
    assert list(tmp_path.glob("report.json")) == []


async def test_a_marker_without_its_staged_folder_deletes_nothing(tmp_path, org_id, users):
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    shared = shared_artifact(path, "report", {"index.html": b"v1"})
    _own(project, org_id, "report", users[0])
    conversation = uuid4()
    shutil.rmtree(checkout(path, conversation, "report"))

    [result] = await commit_staged(_turn(project, org_id, users[0], conversation), lock_wait_s=0)

    assert (result.status, result.reason) == ("refused", "invalid_staging")
    assert (shared / "index.html").read_bytes() == b"v1"


async def test_a_forged_id_does_not_change_the_decision(tmp_path, org_id, users):
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    shared_artifact(path, "theirs", {"index.html": b"v1"})
    _own(project, org_id, "theirs", users[1])
    conversation = uuid4()
    staged = checkout(path, conversation, "theirs")
    meta = json.loads((staged / "metadata.json").read_text())
    meta["id"] = "id-of-an-artifact-the-user-owns"
    (staged / "metadata.json").write_text(json.dumps(meta))

    [result] = await commit_staged(_turn(project, org_id, users[0], conversation), lock_wait_s=0)

    assert result.reason == "not_owner"


async def test_a_mid_turn_commit_does_not_wait_for_a_running_one(tmp_path, org_id, users):
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    shared_artifact(path, "report", {"index.html": b"v1"})
    _own(project, org_id, "report", users[0])
    conversation = uuid4()
    checkout(path, conversation, "report")

    with held_slug(conversation, "report", wait_s=0):
        [result] = await commit_staged(
            _turn(project, org_id, users[0], conversation),
            requests={"report": PathLists(changed=("index.html",), deleted=())}, lock_wait_s=0,
        )

    assert result.status == "failed"


async def test_a_slug_outside_the_manifest_is_ignored(tmp_path, org_id, users):
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    conversation = uuid4()
    stage(path, conversation, "fresh", {"index.html": b"new"}, kind=sc.BASE_KIND_CREATE)

    results = await commit_staged(
        _turn(project, org_id, users[0], conversation), requests={"elsewhere": None}, lock_wait_s=0,
    )

    assert results == []


def _two_owned_edits(tmp_path, org_id, user):
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    conversation = uuid4()
    shared = {}
    for slug in ("chart", "report"):
        shared[slug] = shared_artifact(path, slug, {"index.html": b"v1"})
        _own(project, org_id, slug, user)
        (checkout(path, conversation, slug) / "index.html").write_bytes(b"v2")
    return project, conversation, shared


async def test_an_io_error_while_surveying_fails_its_slug_only(tmp_path, org_id, users, monkeypatch):
    project, conversation, shared = _two_owned_edits(tmp_path, org_id, users[0])
    read_base = artifact_commit.read_base

    def broken(staging, slug):
        if slug == "chart":
            raise OSError(errno.EIO, "Input/output error")
        return read_base(staging, slug)

    monkeypatch.setattr(artifact_commit, "read_base", broken)
    results = await commit_staged(_turn(project, org_id, users[0], conversation), lock_wait_s=0)

    by_slug = {result.slug: result for result in results}
    assert (by_slug["chart"].status, by_slug["chart"].reason) == ("failed", None)
    assert by_slug["report"].status == "saved"
    assert (shared["chart"] / "index.html").read_bytes() == b"v1"
    assert (shared["report"] / "index.html").read_bytes() == b"v2"


async def test_an_unexpected_error_fails_its_slug_only(tmp_path, org_id, users, monkeypatch, caplog):
    project, conversation, shared = _two_owned_edits(tmp_path, org_id, users[0])
    apply = artifact_commit.apply_staged

    def broken(**kwargs):
        if kwargs["slug"] == "chart":
            raise RuntimeError("boom")
        return apply(**kwargs)

    monkeypatch.setattr(artifact_commit, "apply_staged", broken)
    with caplog.at_level("WARNING", logger="cowork.services.artifact_commit"):
        results = await commit_staged(_turn(project, org_id, users[0], conversation), lock_wait_s=0)

    by_slug = {result.slug: result.status for result in results}
    assert by_slug == {"chart": "failed", "report": "saved"}
    assert (shared["report"] / "index.html").read_bytes() == b"v2"
    assert any(r.exc_info for r in caplog.records)
    assert any(
        getattr(r, "event", None) == "artifact_commit_failed" and getattr(r, "artifact_slug", None) == "chart"
        for r in caplog.records
    )


async def test_a_link_error_while_surveying_refuses_its_slug(tmp_path, org_id, users, monkeypatch):
    project, conversation, shared = _two_owned_edits(tmp_path, org_id, users[0])
    read_base = artifact_commit.read_base

    def looped(staging, slug):
        if slug == "chart":
            raise OSError(errno.ELOOP, "Too many levels of symbolic links")
        return read_base(staging, slug)

    monkeypatch.setattr(artifact_commit, "read_base", looped)
    results = await commit_staged(_turn(project, org_id, users[0], conversation), lock_wait_s=0)

    by_slug = {result.slug: result for result in results}
    assert (by_slug["chart"].status, by_slug["chart"].reason) == ("refused", "invalid_staging")


async def test_an_unreadable_marker_fails_its_slug(tmp_path, org_id, users):
    project, conversation, shared = _two_owned_edits(tmp_path, org_id, users[0])
    marker = staging_root(Path(project.path), conversation) / sc.MANIFEST_DIRNAME / "chart"
    marker.chmod(0)
    try:
        results = await commit_staged(_turn(project, org_id, users[0], conversation), lock_wait_s=0)
    finally:
        marker.chmod(0o644)

    by_slug = {result.slug: result.status for result in results}
    assert by_slug == {"chart": "failed", "report": "saved"}
    assert (shared["chart"] / "index.html").read_bytes() == b"v1"


async def test_an_unreadable_staged_file_is_reported_and_the_rest_saved(tmp_path, org_id, users):
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    shared = shared_artifact(path, "report", {"index.html": b"v1"})
    _own(project, org_id, "report", users[0])
    conversation = uuid4()
    staged = checkout(path, conversation, "report")
    (staged / "index.html").write_bytes(b"v2")
    (staged / "secret.csv").write_bytes(b"1,2")
    (staged / "secret.csv").chmod(0)
    try:
        [result] = await commit_staged(_turn(project, org_id, users[0], conversation), lock_wait_s=0)
    finally:
        (staged / "secret.csv").chmod(0o644)

    assert (result.status, result.skipped) == ("saved", ("secret.csv",))
    assert (shared / "index.html").read_bytes() == b"v2"
