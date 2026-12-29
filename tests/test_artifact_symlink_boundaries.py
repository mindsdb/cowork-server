"""Artifact discovery and identity never cross writable directory links."""
from __future__ import annotations

import errno
import json
import os
import stat
import uuid
from pathlib import Path

import pytest

from cowork import code_sandbox
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.services import artifact_identity, artifact_roots, artifacts
from cowork.services.artifact_identity import ensure_full_id, resolve_artifact_folder
from cowork.services.artifact_metadata import ArtifactMetadata
from cowork.services.artifacts import ProjectArtifacts, list_artifacts


FULL_ID = "11111111111141118111111111111111"


def _write_metadata(folder: Path, artifact_id: str = FULL_ID) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "metadata.json").write_text(
        json.dumps({"id": artifact_id, "createdAt": "2026-08-28"}),
        encoding="utf-8",
    )


def _source(project: Path) -> ProjectArtifacts:
    return ProjectArtifacts(
        base=project / ".anton" / "artifacts",
        project_id="project-1",
        project_name=project.name,
        trusted_anchor=project,
        root_parts=(".anton", "artifacts"),
    )


@pytest.mark.skipif(os.name == "nt", reason="directory-link threat is POSIX org storage")
def test_desktop_scan_drops_a_symlinked_artifacts_root(tmp_path, monkeypatch):
    project = tmp_path / "project"
    (project / ".anton").mkdir(parents=True)
    outside = tmp_path / "outside-artifacts"
    outside.mkdir()
    linked = project / ".anton" / "artifacts"
    linked.symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(artifact_roots, "_scan_artifact_dirs", lambda *, scope: [linked])

    assert artifact_roots.artifacts_sources_for_scan(scope=LOCAL_SCOPE) == []


@pytest.mark.skipif(os.name == "nt", reason="directory-link threat is POSIX org storage")
def test_org_discovery_drops_a_symlinked_conversation_root(tmp_path, monkeypatch):
    project = tmp_path / "project"
    conversation = project / "conversations" / "22222222-2222-4222-8222-222222222222"
    (conversation / ".anton").mkdir(parents=True)
    outside = tmp_path / "outside-artifacts"
    outside.mkdir()
    (conversation / ".anton" / "artifacts").symlink_to(
        outside, target_is_directory=True
    )
    monkeypatch.setattr(artifact_roots, "_org_mode", lambda: True)

    # ENG-2056: the project-level base is always a candidate root regardless of
    # any conversation's safety — only the symlinked conversation entry itself
    # is dropped.
    row = artifact_roots.ProjectRow(
        id=uuid.UUID("11111111-1111-4111-8111-111111111111"),
        name="project",
        path=str(project),
        external=False,
    )
    found = artifact_roots.discover_roots(artifact_roots.RootsPlan(projects=(row,)))
    assert [source.base for source in found.unfiltered()] == [
        artifact_roots._artifacts_base(str(project))
    ]


@pytest.mark.skipif(os.name == "nt", reason="directory-link threat is POSIX org storage")
def test_identity_resolution_refuses_an_anchored_root_symlink(tmp_path):
    project = tmp_path / "project"
    (project / ".anton").mkdir(parents=True)
    outside = tmp_path / "outside-artifacts"
    _write_metadata(outside / "private")
    (project / ".anton" / "artifacts").symlink_to(
        outside, target_is_directory=True
    )
    artifact_identity._clear_identity_indexes()

    assert list_artifacts([_source(project)]) == []
    with pytest.raises(FileNotFoundError, match="Artifact not found"):
        resolve_artifact_folder([_source(project)], FULL_ID)


@pytest.mark.skipif(os.name == "nt", reason="directory-link threat is POSIX org storage")
def test_symlinked_artifact_folder_is_neither_resolved_nor_migrated(tmp_path):
    project = tmp_path / "project"
    base = project / ".anton" / "artifacts"
    base.mkdir(parents=True)
    outside = tmp_path / "outside-folder"
    legacy = {"id": "a1b2c3d4", "createdAt": "2026-08-28"}
    _write_metadata(outside, legacy["id"])
    before = (outside / "metadata.json").read_bytes()
    linked = base / "planted"
    linked.symlink_to(outside, target_is_directory=True)
    wanted = artifact_identity.resolve_artifact_id(
        legacy["id"], "", legacy["createdAt"]
    )
    artifact_identity._clear_identity_indexes()

    assert list_artifacts([_source(project)]) == []
    with pytest.raises(FileNotFoundError, match="Artifact not found"):
        resolve_artifact_folder([_source(project)], wanted)
    with pytest.raises(OSError):
        ensure_full_id(linked, ArtifactMetadata.model_validate(legacy))

    assert (outside / "metadata.json").read_bytes() == before


@pytest.mark.skipif(os.name == "nt", reason="directory-link threat is POSIX org storage")
def test_symlinked_trusted_project_anchor_is_refused(tmp_path):
    real_project = tmp_path / "real-project"
    folder = real_project / ".anton" / "artifacts" / "draft"
    _write_metadata(folder)
    (folder / "index.html").write_text("<html></html>", encoding="utf-8")
    assert list_artifacts([_source(real_project)])[0].to_json()["slug"] == "draft"

    planted_anchor = tmp_path / "planted-project"
    planted_anchor.symlink_to(real_project, target_is_directory=True)
    planted = ProjectArtifacts(
        base=planted_anchor / ".anton" / "artifacts",
        project_id=None,
        project_name="planted-project",
        trusted_anchor=planted_anchor,
        root_parts=(".anton", "artifacts"),
    )

    assert list_artifacts([planted]) == []


@pytest.mark.skipif(os.name == "nt", reason="file-link threat is POSIX org storage")
def test_listing_does_not_read_a_symlinked_publish_record(tmp_path):
    project = tmp_path / "project"
    folder = project / ".anton" / "artifacts" / "draft"
    _write_metadata(folder)
    (folder / "index.html").write_text("<html></html>", encoding="utf-8")
    outside = tmp_path / "outside-published.json"
    outside.write_text(
        json.dumps(
            {
                "index.html": {
                    "published": True,
                    "url": "https://outside.example/private",
                    "mode": "password",
                    "access_password": "secret",
                }
            }
        ),
        encoding="utf-8",
    )
    (folder / ".published.json").symlink_to(outside)

    card = list_artifacts([_source(project)])[0].to_json()

    assert card["publishedUrl"] == ""
    assert card["accessMode"] == "public"
    assert "outside.example" in outside.read_text(encoding="utf-8")


@pytest.mark.skipif(os.name == "nt", reason="directory-link threat is POSIX org storage")
def test_folder_swapped_after_index_build_is_refused(tmp_path, monkeypatch):
    project = tmp_path / "project"
    folder = project / ".anton" / "artifacts" / "draft"
    _write_metadata(folder)
    outside = tmp_path / "outside-folder"
    _write_metadata(outside)
    parked = tmp_path / "parked-folder"
    original = artifact_identity._identity_index
    swapped = False

    def swap_after_build(*args, **kwargs):
        nonlocal swapped
        result = original(*args, **kwargs)
        if not swapped:
            folder.rename(parked)
            folder.symlink_to(outside, target_is_directory=True)
            swapped = True
        return result

    artifact_identity._clear_identity_indexes()
    monkeypatch.setattr(artifact_identity, "_identity_index", swap_after_build)

    with pytest.raises(FileNotFoundError, match="Artifact not found"):
        resolve_artifact_folder([_source(project)], FULL_ID)


@pytest.mark.skipif(os.name == "nt", reason="directory-link threat is POSIX org storage")
def test_root_swapped_after_index_build_is_refused(tmp_path, monkeypatch):
    project = tmp_path / "project"
    root = project / ".anton" / "artifacts"
    _write_metadata(root / "draft")
    outside = tmp_path / "outside-artifacts"
    _write_metadata(outside / "private")
    parked = tmp_path / "parked-artifacts"
    original = artifact_identity._identity_index
    swapped = False

    def swap_after_build(*args, **kwargs):
        nonlocal swapped
        result = original(*args, **kwargs)
        if not swapped:
            root.rename(parked)
            root.symlink_to(outside, target_is_directory=True)
            swapped = True
        return result

    artifact_identity._clear_identity_indexes()
    monkeypatch.setattr(artifact_identity, "_identity_index", swap_after_build)

    with pytest.raises(FileNotFoundError, match="Artifact not found"):
        resolve_artifact_folder([_source(project)], FULL_ID)


@pytest.mark.skipif(os.name == "nt", reason="directory-link threat is POSIX org storage")
async def test_delete_refuses_a_folder_swap_before_removal(tmp_path, monkeypatch):
    project = tmp_path / "project"
    folder = project / ".anton" / "artifacts" / "draft"
    _write_metadata(folder)
    outside = tmp_path / "outside-folder"
    _write_metadata(outside)
    (outside / "keep.txt").write_text("private", encoding="utf-8")
    parked = tmp_path / "parked-draft"

    def swap_during_unpublish(*_args, **_kwargs):
        folder.rename(parked)
        folder.symlink_to(outside, target_is_directory=True)

    monkeypatch.setattr(artifacts, "_take_down_pages", swap_during_unpublish)

    with pytest.raises(FileNotFoundError, match="changed before deletion"):
        await artifacts.delete_artifact_from_source(
            source=_source(project),
            folder_name="draft",
            expected_artifact_id=FULL_ID,
            api_key="key",
            publish_url="https://publish.example",
            scope=LOCAL_SCOPE,
        )

    assert (outside / "keep.txt").read_text(encoding="utf-8") == "private"
    assert parked.is_dir()


@pytest.mark.skipif(os.name == "nt", reason="file-link threat is POSIX org storage")
async def test_delete_does_not_read_or_write_a_symlinked_publish_record(tmp_path):
    project = tmp_path / "project"
    folder = project / ".anton" / "artifacts" / "draft"
    _write_metadata(folder)
    (folder / "index.html").write_text("<html></html>", encoding="utf-8")
    outside = tmp_path / "outside-published.json"
    outside_payload = json.dumps(
        {"index.html": {"report_id": "outside-id", "published": True}}
    )
    outside.write_text(outside_payload, encoding="utf-8")
    (folder / ".published.json").symlink_to(outside)

    await artifacts.delete_artifact_from_source(
        source=_source(project),
        folder_name="draft",
        expected_artifact_id=FULL_ID,
        api_key="key",
        publish_url="https://publish.example",
        scope=LOCAL_SCOPE,
    )

    assert not folder.exists()
    assert outside.read_text(encoding="utf-8") == outside_payload


async def test_pinned_delete_unpublishes_before_removing_the_folder(tmp_path, monkeypatch):
    project = tmp_path / "project"
    folder = project / ".anton" / "artifacts" / "draft"
    _write_metadata(folder)
    (folder / "index.html").write_text("<html></html>", encoding="utf-8")
    (folder / ".published.json").write_text(
        json.dumps(
            {
                "index.html": {
                    "report_id": "remote-id",
                    "published": True,
                    "url": "https://example.test/remote-id",
                }
            }
        ),
        encoding="utf-8",
    )
    revoked = []
    monkeypatch.setattr(
        artifacts,
        "_unpublish_identifier",
        lambda identifier, _entry, **_kwargs: revoked.append(identifier),
    )

    await artifacts.delete_artifact_from_source(
        source=_source(project),
        folder_name="draft",
        expected_artifact_id=FULL_ID,
        api_key="key",
        publish_url="https://publish.example",
        scope=LOCAL_SCOPE,
    )

    assert revoked == ["remote-id"]
    assert not folder.exists()


async def test_pinned_delete_finishes_when_a_file_appears_in_the_folder_meanwhile(tmp_path, monkeypatch):
    """A doc's page is rendered on its own schedule, a delete under way or not."""
    project = tmp_path / "project"
    folder = project / ".anton" / "artifacts" / "draft"
    _write_metadata(folder)
    real, runs = artifacts.dir_rmtree, []

    def raced(root, name):
        runs.append(name)
        if len(runs) == 1:
            (folder / "metadata.json").unlink()
            (folder / "doc.html").write_text("late", encoding="utf-8")
            raise OSError(errno.ENOTEMPTY, "Directory not empty")
        real(root, name)

    monkeypatch.setattr(artifacts, "dir_rmtree", raced)
    await artifacts.delete_artifact_from_source(
        source=_source(project), folder_name="draft", expected_artifact_id=FULL_ID,
        api_key="key", publish_url="https://publish.example", scope=LOCAL_SCOPE,
    )
    assert runs == ["draft", "draft"] and not folder.exists()


async def test_pinned_delete_keeps_the_folder_when_unpublish_fails(tmp_path, monkeypatch):
    project = tmp_path / "project"
    folder = project / ".anton" / "artifacts" / "draft"
    _write_metadata(folder)
    (folder / "index.html").write_text("<html></html>", encoding="utf-8")
    (folder / ".published.json").write_text(
        json.dumps(
            {"index.html": {"report_id": "remote-id", "published": True}}
        ),
        encoding="utf-8",
    )

    def fail(*_args, **_kwargs):
        raise RuntimeError("remote unavailable")

    monkeypatch.setattr(artifacts, "_unpublish_identifier", fail)

    with pytest.raises(RuntimeError, match="remote unavailable"):
        await artifacts.delete_artifact_from_source(
            source=_source(project),
            folder_name="draft",
            expected_artifact_id=FULL_ID,
            api_key="key",
            publish_url="https://publish.example",
            scope=LOCAL_SCOPE,
        )

    assert folder.is_dir()


ORG = "33333333-3333-4333-8333-333333333333"
CONVERSATION = "22222222-2222-4222-8222-222222222222"
LEGACY_ID = "44444444444444448444444444444444"


@pytest.mark.skipif(os.name == "nt", reason="directory-link threat is POSIX org storage")
def test_org_storage_opens_every_folder_below_the_shared_root(tmp_path, monkeypatch, org_deployment):
    """Hosted keeps each org's projects in the shared root, so an artifacts
    folder there opens from that root with no folder below it followed: the
    project's base and a legacy conversation root list for their owner, and a
    link at the conversation or at the org folder reaches nothing."""
    import shutil

    home = tmp_path / "home"
    monkeypatch.setenv("COWORK_HOME", str(home))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(home))
    get_app_settings.cache_clear()
    project = home / ORG / "projects" / "forecast"
    conversation = project / "conversations" / CONVERSATION
    _write_metadata(project / ".anton" / "artifacts" / "shared-report")
    _write_metadata(conversation / ".anton" / "artifacts" / "legacy-report", LEGACY_ID)
    legacy = ProjectArtifacts(
        base=conversation / ".anton" / "artifacts",
        project_id="project-1",
        project_name=project.name,
        trusted_anchor=project,
        root_parts=("conversations", CONVERSATION, ".anton", "artifacts"),
    )
    sources = [_source(project), legacy]
    artifact_identity._clear_identity_indexes()

    assert code_sandbox.anchored_below_a_trusted_root(project).names == (ORG, "projects", "forecast")
    cards = [card.to_json() for card in list_artifacts(sources)]
    assert sorted(card["slug"] for card in cards) == ["legacy-report", "shared-report"]
    assert resolve_artifact_folder(sources, LEGACY_ID)[1].name == "legacy-report"

    elsewhere = tmp_path / "elsewhere"
    shutil.move(conversation, elsewhere)
    conversation.symlink_to(elsewhere, target_is_directory=True)
    artifact_identity._clear_identity_indexes()
    cards = [card.to_json() for card in list_artifacts(sources)]
    assert [card["slug"] for card in cards] == ["shared-report"]
    with pytest.raises(FileNotFoundError, match="Artifact not found"):
        resolve_artifact_folder(sources, LEGACY_ID)

    another_org = tmp_path / "another-org"
    shutil.move(home / ORG, another_org)
    (home / ORG).symlink_to(another_org, target_is_directory=True)
    artifact_identity._clear_identity_indexes()
    assert list_artifacts(sources) == []
    with pytest.raises(FileNotFoundError, match="Artifact not found"):
        resolve_artifact_folder(sources, FULL_ID)


@pytest.mark.parametrize("o_path", [True, False], ids=["o_path", "no-o_path"])
def test_the_lists_sort_read_never_follows_a_link_in_place_of_a_folder(tmp_path, monkeypatch, o_path):
    """The list reads each folder's metadata.json time through one open of
    the folder that refuses a link: with O_PATH on Linux, and by opening the
    folder no-follow elsewhere."""
    from cowork.common import paths

    if o_path and not getattr(os, "O_PATH", 0):
        pytest.skip("O_PATH is Linux only")
    if not o_path:
        monkeypatch.setattr(paths, "O_PATH", 0)
    real = tmp_path / "real"
    real.mkdir()
    (real / "metadata.json").write_text("{}")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "metadata.json").write_text("{}")
    (tmp_path / "link").symlink_to(outside)
    (tmp_path / "empty").mkdir()

    with paths.pinned_dir(tmp_path) as root:
        assert paths.dir_child_stat(root, "real", "metadata.json").st_ino == (real / "metadata.json").stat().st_ino
        with pytest.raises(OSError):
            paths.dir_child_stat(root, "link", "metadata.json")
        with pytest.raises(FileNotFoundError):
            paths.dir_child_stat(root, "empty", "metadata.json")
        # A link in place of the child is followed by default, and stat'ed
        # as the link itself without following.
        (real / "metadata.json").unlink()
        (real / "metadata.json").symlink_to(outside / "metadata.json")
        assert stat.S_ISREG(paths.dir_child_stat(root, "real", "metadata.json").st_mode)
        assert stat.S_ISLNK(paths.dir_child_stat(root, "real", "metadata.json", follow_symlinks=False).st_mode)


def _record(folder: Path, report_id: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "index.html").write_text("<html></html>", encoding="utf-8")
    record = folder / ".published.json"
    record.write_text(json.dumps({"index.html": {"report_id": report_id, "published": True}}), encoding="utf-8")
    return record


def _is_live(record: Path) -> bool:
    return json.loads(record.read_text(encoding="utf-8"))["index.html"]["published"]


def _pinned_call(call, project: Path, **kwargs):
    return call(
        source=_source(project), folder_name="draft",
        api_key="key", publish_url="https://publish.example", scope=LOCAL_SCOPE, **kwargs,
    )


async def test_pinned_delete_takes_down_the_pages_in_subfolders(tmp_path, monkeypatch):
    project = tmp_path / "project"
    folder = project / ".anton" / "artifacts" / "draft"
    _write_metadata(folder)
    _record(folder, "root-id")
    _record(folder / "dist", "dist-id")
    _record(folder / "old" / "site", "old-id")
    _record(folder / "zz-copy-of-dist", "dist-id")
    revoked = []
    monkeypatch.setattr(artifacts, "_unpublish_identifier", lambda identifier, _entry, **_kw: revoked.append(identifier))

    await _pinned_call(artifacts.delete_artifact_from_source, project, expected_artifact_id=FULL_ID)

    assert sorted(revoked) == ["dist-id", "old-id", "root-id"]
    assert not folder.exists()


async def test_take_down_records_each_page_beside_it(tmp_path, monkeypatch):
    project = tmp_path / "project"
    folder = project / ".anton" / "artifacts" / "draft"
    _write_metadata(folder)
    first, second = _record(folder / "a", "a-id"), _record(folder / "b", "b-id")

    def unpublish(identifier, _entry, **_kwargs):
        if identifier == "b-id":
            raise RuntimeError("remote unavailable")

    monkeypatch.setattr(artifacts, "_unpublish_identifier", unpublish)
    with pytest.raises(RuntimeError, match="remote unavailable"):
        await _pinned_call(artifacts.take_down_artifact_pages, project)

    assert not _is_live(first)
    assert _is_live(second)
    assert artifacts.has_live_pages(folder)

    monkeypatch.setattr(artifacts, "_unpublish_identifier", lambda *_args, **_kwargs: None)
    await _pinned_call(artifacts.take_down_artifact_pages, project)

    assert not artifacts.has_live_pages(folder)
    assert folder.is_dir()


@pytest.mark.skipif(os.name == "nt", reason="directory-link threat is POSIX org storage")
async def test_delete_does_not_follow_a_linked_subfolder_to_a_record(tmp_path, monkeypatch):
    project = tmp_path / "project"
    folder = project / ".anton" / "artifacts" / "draft"
    _write_metadata(folder)
    outside = _record(tmp_path / "outside", "outside-id")
    (folder / "dist").symlink_to(outside.parent, target_is_directory=True)
    revoked = []
    monkeypatch.setattr(artifacts, "_unpublish_identifier", lambda identifier, _entry, **_kw: revoked.append(identifier))

    assert not artifacts.has_live_pages(folder)
    await _pinned_call(artifacts.delete_artifact_from_source, project, expected_artifact_id=FULL_ID)

    assert revoked == []
    assert _is_live(outside)


@pytest.mark.skipif(os.name == "nt", reason="directory-link threat is POSIX org storage")
async def test_a_subfolder_swapped_for_a_link_is_not_written_through(tmp_path, monkeypatch):
    """The page came down; recording it must not reach the link's target."""
    project = tmp_path / "project"
    folder = project / ".anton" / "artifacts" / "draft"
    _write_metadata(folder)
    _record(folder / "dist", "dist-id")
    outside = _record(tmp_path / "outside", "outside-id")

    def swap(*_args, **_kwargs):
        (folder / "dist").rename(tmp_path / "parked")
        (folder / "dist").symlink_to(outside.parent, target_is_directory=True)

    monkeypatch.setattr(artifacts, "_unpublish_identifier", swap)
    await _pinned_call(artifacts.take_down_artifact_pages, project)

    assert _is_live(outside)


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs a FIFO")
def test_a_fifo_in_place_of_a_record_does_not_hang_the_read(tmp_path):
    (tmp_path / "dist").mkdir()
    os.mkfifo(tmp_path / "dist" / ".published.json")
    assert not artifacts.has_live_pages(tmp_path)


def test_an_unreadable_listing_is_not_read_as_no_live_page(tmp_path, monkeypatch):
    """Read as "nothing published", it would let the delete leave a page up."""
    _record(tmp_path / "dist", "dist-id")

    def failing_walk(*_args, onerror=None, **_kwargs):
        onerror(OSError(errno.EIO, "I/O error"))
        return iter(())

    monkeypatch.setattr(os, "walk", failing_walk)
    monkeypatch.setattr(os, "fwalk", failing_walk, raising=False)
    with pytest.raises(OSError, match="I/O error"):
        artifacts.has_live_pages(tmp_path)


async def test_nested_pages_come_down_without_directory_descriptors(tmp_path, monkeypatch):
    """Windows has no descriptor-relative opens: the walk goes by path there."""
    from cowork.common import paths

    monkeypatch.setattr(paths, "_IS_WINDOWS", True)
    project = tmp_path / "project"
    folder = project / ".anton" / "artifacts" / "draft"
    _write_metadata(folder)
    record = _record(folder / "old" / "site", "old-id")
    revoked = []
    monkeypatch.setattr(artifacts, "_unpublish_identifier", lambda identifier, _entry, **_kw: revoked.append(identifier))

    assert artifacts.has_live_pages(folder)
    await _pinned_call(artifacts.take_down_artifact_pages, project)

    assert revoked == ["old-id"]
    assert not _is_live(record)
