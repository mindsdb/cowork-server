"""Adopting a conversation's staged new artifacts: checks, owner row, files,
limits and the lines the turn's answer carries."""
from __future__ import annotations

import errno
import json
import logging
import os
from pathlib import Path
from uuid import uuid4

import fakeredis.aioredis
import pytest
from anton.core.artifacts import staging_contract as sc

from cowork.db.scoped import LOCAL_SCOPE, TenantScope
from cowork.services import artifact_adopt
from cowork.services import artifact_adopt_files as files
from cowork.services import artifact_ownership as ownership
from cowork.services.artifact_adopt import AdoptOutcome, AdoptResult, adopt_before_turn, adopt_staged_artifacts
from tests._staging import kept_root, metadata, shared_artifact, shared_root, stage, staging_root
from tests.test_artifact_ownership import make_project, scoped

pytestmark = pytest.mark.usefixtures("cleanup_tmp_projects")

SLUG = "fresh-1a2b3c4d"
KEPT = ". It is kept in not-saved-artifacts/" + SLUG + " in this conversation's files."


@pytest.fixture
def org_id() -> str:
    return str(uuid4())


@pytest.fixture
def creator() -> str:
    return str(uuid4())


@pytest.fixture
def other() -> str:
    return str(uuid4())


def _setup(tmp_path, org_id):
    project = make_project(tmp_path, org_id)
    return project, Path(project.path), uuid4()


async def _adopt(project, org_id, creator, conversation, *, user=None, scope=None):
    return await adopt_staged_artifacts(
        scope=scope or TenantScope(org_mode=True, org_id=org_id, user_id=user or creator),
        project_path=Path(project.path), project_id=str(project.id),
        conversation_id=conversation, creator=creator,
    )


def _owner(project, org_id, slug):
    with scoped(org_id) as session:
        return ownership.resolve_artifact_owners(session, ownership.project_root_source(project), [slug])[slug]


def _record(project, org_id, slug, owner):
    with scoped(org_id) as session:
        ownership.record_artifact_owner(session, project.id, slug, owner, action="create")
        session.commit()


def _events(caplog, event):
    return [getattr(r, "artifact_slug", None) for r in caplog.records if getattr(r, "event", None) == event]


async def test_a_new_artifact_is_adopted_with_the_creator_as_owner(tmp_path, org_id, creator, other):
    project, path, conversation = _setup(tmp_path, org_id)
    protected = {name: b"x" for name in sc.COMMIT_PROTECTED_NAMES}
    stage(path, conversation, SLUG, {"index.html": b"new", **protected},
          meta=metadata(SLUG, title="forged", stableId="someone-elses"))

    # A member's turn in the creator's conversation: the creator still owns it.
    outcome = await _adopt(project, org_id, creator, conversation, user=other)

    assert outcome.results == (AdoptResult(SLUG, "adopted", "Report"),)
    assert outcome.adopted == {SLUG} and outcome.lines() == []
    assert _owner(project, org_id, SLUG) == ownership.OwnerResolution(creator, "recorded")
    folder = shared_root(path) / SLUG
    assert sorted(p.name for p in folder.iterdir()) == ["index.html", "metadata.json"]
    written = json.loads((folder / "metadata.json").read_text())
    assert "title" not in written and "stableId" not in written
    assert not (staging_root(path, conversation) / SLUG).exists()
    assert not (staging_root(path, conversation) / sc.ADOPT_LOCK_NAME).exists()


async def test_the_owner_row_is_written_before_any_file_moves(tmp_path, org_id, creator, monkeypatch):
    project, path, conversation = _setup(tmp_path, org_id)
    stage(path, conversation, SLUG, {"index.html": b"new"})
    move = files.move_staged
    seen = []

    def watch(project_path, conversation_id, slug, **kwargs):
        seen.append((_owner(project, org_id, slug), (shared_root(path) / slug).exists()))
        return move(project_path, conversation_id, slug, **kwargs)

    monkeypatch.setattr(files, "move_staged", watch)

    await _adopt(project, org_id, creator, conversation)

    assert seen == [(ownership.OwnerResolution(creator, "recorded"), False)]


@pytest.mark.parametrize("with_metadata", [True, False])
async def test_a_slug_an_artifact_holds_drops_the_staged_copy_and_says_so(
    tmp_path, org_id, creator, caplog, with_metadata,
):
    """A cell wrote to the staging path of an artifact already adopted, or
    after a Stop: the files are dropped, and the answer says so."""
    project, path, conversation = _setup(tmp_path, org_id)
    shared_artifact(path, SLUG, {"index.html": b"theirs"})
    staged = stage(path, conversation, SLUG, {"index.html": b"late"})
    if not with_metadata:
        (staged / "metadata.json").unlink()
    name = "Report" if with_metadata else SLUG

    with caplog.at_level(logging.WARNING):
        outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.results == (AdoptResult(SLUG, "exists", name, dropped_writes=True),)
    assert outcome.lines() == [f"Not saved: {name} — an artifact with this name already exists"]
    assert (shared_root(path) / SLUG / "index.html").read_bytes() == b"theirs"
    assert not staged.exists()
    assert _events(caplog, "artifact_adopt_exists") == [SLUG]


async def test_an_empty_staged_folder_at_a_taken_slug_is_dropped_silently(tmp_path, org_id, creator, caplog):
    project, path, conversation = _setup(tmp_path, org_id)
    shared_artifact(path, SLUG, {"index.html": b"theirs"})
    staged = staging_root(path, conversation) / SLUG
    staged.mkdir(parents=True)

    with caplog.at_level(logging.WARNING):
        outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.results == (AdoptResult(SLUG, "exists", SLUG),)
    assert outcome.lines() == []
    assert not staged.exists()
    assert _events(caplog, "artifact_adopt_exists") == [SLUG]


def _taken_at_the_move(monkeypatch, path):
    """An artifact with no owner row (the UI or the files API) takes the slug
    after the owner row is written and before the rename."""
    move = files.move_staged

    def taken(project_path, conversation_id, slug, **kwargs):
        shared_artifact(path, slug, {"index.html": b"theirs"})
        return move(project_path, conversation_id, slug, **kwargs)

    monkeypatch.setattr(files, "move_staged", taken)


async def test_a_slug_taken_at_the_move_drops_the_owner_row_this_pass_wrote(tmp_path, org_id, creator, monkeypatch):
    project, path, conversation = _setup(tmp_path, org_id)
    stage(path, conversation, SLUG, {"index.html": b"new"})
    _taken_at_the_move(monkeypatch, path)

    outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.results == (AdoptResult(SLUG, "exists", "Report", dropped_writes=True),)
    assert _owner(project, org_id, SLUG).state == "unknown"
    assert (shared_root(path) / SLUG / "index.html").read_bytes() == b"theirs"
    assert not (staging_root(path, conversation) / SLUG).exists()


async def test_a_slug_taken_at_the_move_keeps_an_owner_row_this_pass_did_not_write(
    tmp_path, org_id, creator, monkeypatch,
):
    project, path, conversation = _setup(tmp_path, org_id)
    _record(project, org_id, SLUG, creator)
    stage(path, conversation, SLUG, {"index.html": b"new"})
    _taken_at_the_move(monkeypatch, path)

    outcome = await _adopt(project, org_id, creator, conversation)

    assert [r.status for r in outcome.results] == ["exists"]
    assert _owner(project, org_id, SLUG) == ownership.OwnerResolution(creator, "recorded")


async def test_an_empty_folder_at_the_slug_is_replaced(tmp_path, org_id, creator):
    project, path, conversation = _setup(tmp_path, org_id)
    (shared_root(path) / SLUG).mkdir()
    stage(path, conversation, SLUG, {"index.html": b"new"})

    outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.adopted == {SLUG}
    assert (shared_root(path) / SLUG / "index.html").read_bytes() == b"new"


async def test_a_slug_another_member_owns_is_refused_and_kept_in_the_conversations_files(
    tmp_path, org_id, creator, other, caplog,
):
    project, path, conversation = _setup(tmp_path, org_id)
    _record(project, org_id, SLUG, other)
    stage(path, conversation, SLUG, {"index.html": b"new"})

    with caplog.at_level(logging.WARNING):
        outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.results == (AdoptResult(SLUG, "refused", "Report", reason="owner_conflict", kept_as=SLUG),)
    assert outcome.lines() == [
        "Not saved: Report — another member owns an artifact with this name" + KEPT,
    ]
    assert _owner(project, org_id, SLUG) == ownership.OwnerResolution(other, "recorded")
    assert not (staging_root(path, conversation) / SLUG).exists()
    assert (kept_root(path, conversation) / SLUG / "index.html").read_bytes() == b"new"
    assert not (shared_root(path) / SLUG).exists()
    assert _events(caplog, "artifact_adopt_refused") == [SLUG]


async def test_a_refused_folder_gets_a_numbered_name_when_its_slug_is_taken_in_the_kept_folder(
    tmp_path, org_id, creator, other,
):
    project, path, conversation = _setup(tmp_path, org_id)
    _record(project, org_id, SLUG, other)
    (kept_root(path, conversation) / SLUG).mkdir(parents=True)
    (kept_root(path, conversation) / SLUG / "old.txt").write_bytes(b"old")
    (kept_root(path, conversation) / f"{SLUG}-1").mkdir()
    stage(path, conversation, SLUG, {"index.html": b"new"})

    outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.results[0].kept_as == f"{SLUG}-2"
    assert outcome.lines() == [
        "Not saved: Report — another member owns an artifact with this name. It is kept in "
        f"not-saved-artifacts/{SLUG}-2 in this conversation's files.",
    ]
    assert (kept_root(path, conversation) / f"{SLUG}-2" / "index.html").read_bytes() == b"new"
    assert (kept_root(path, conversation) / SLUG / "old.txt").read_bytes() == b"old"


async def test_a_refused_folder_that_cant_be_moved_stays_staged(tmp_path, org_id, creator, other, caplog):
    """The pod writes the conversation's files: a link in place of the kept
    folder is never followed, and the staged folder is never removed."""
    project, path, conversation = _setup(tmp_path, org_id)
    _record(project, org_id, SLUG, other)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    staged = stage(path, conversation, SLUG, {"index.html": b"new"})
    kept_root(path, conversation).symlink_to(elsewhere)

    with caplog.at_level(logging.WARNING):
        outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.results == (AdoptResult(SLUG, "refused", "Report", reason="owner_conflict"),)
    assert outcome.lines() == ["Not saved: Report — another member owns an artifact with this name"]
    assert (staged / "index.html").read_bytes() == b"new"
    assert list(elsewhere.iterdir()) == []
    assert _events(caplog, "artifact_adopt_failed") == [SLUG]


async def test_an_interrupted_adoption_continues_with_its_owner_row(tmp_path, org_id, creator, other):
    """The row is the creator's and the folder is missing: an earlier pass
    wrote the row and then failed. Another member's turn finishes it."""
    project, path, conversation = _setup(tmp_path, org_id)
    _record(project, org_id, SLUG, creator)
    stage(path, conversation, SLUG, {"index.html": b"new"})

    outcome = await _adopt(project, org_id, creator, conversation, user=other)

    assert outcome.adopted == {SLUG}
    assert _owner(project, org_id, SLUG) == ownership.OwnerResolution(creator, "recorded")


async def test_an_invalid_id_is_refused_before_any_owner_row(tmp_path, org_id, creator):
    project, path, conversation = _setup(tmp_path, org_id)
    meta = metadata(SLUG)
    meta["id"] = "deadbeef" + "0" * 24
    stage(path, conversation, SLUG, {"index.html": b"new"}, meta=meta)

    outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.results == (AdoptResult(SLUG, "refused", "Report", reason="invalid_id", kept_as=SLUG),)
    assert outcome.lines() == ["Not saved: Report — the artifact id is not valid" + KEPT]
    assert _owner(project, org_id, SLUG).state == "unknown"
    assert not (staging_root(path, conversation) / SLUG).exists()


def _locate(project, org_id, artifact_id, slug):
    from uuid import UUID

    from cowork.services.artifact_locations import Location, record_checked_folders

    with scoped(org_id) as session:
        record_checked_folders(session, artifact_id=artifact_id, folders=[Location(UUID(str(project.id)), None, slug)])


async def test_an_id_whose_location_row_names_another_folder_is_refused(tmp_path, org_id, creator):
    """The shared-root check reads only folders named for the id's prefix:
    an older folder under another name holding the id is found by its row."""
    project, path, conversation = _setup(tmp_path, org_id)
    meta = metadata(SLUG)
    shared_artifact(path, "sales-report", {"index.html": b"old"}, meta={**meta, "slug": "sales-report"})
    _locate(project, org_id, meta["id"], "sales-report")
    stage(path, conversation, SLUG, {"index.html": b"new"}, meta=meta)

    outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.results == (AdoptResult(SLUG, "refused", "Report", reason="invalid_id", kept_as=SLUG),)
    assert _owner(project, org_id, SLUG).state == "unknown"
    assert not (shared_root(path) / SLUG).exists()


async def test_an_id_whose_location_row_names_its_own_slug_is_adopted(tmp_path, org_id, creator):
    project, path, conversation = _setup(tmp_path, org_id)
    _locate(project, org_id, metadata(SLUG)["id"], SLUG)
    stage(path, conversation, SLUG, {"index.html": b"new"})

    outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.adopted == {SLUG}


async def test_an_unreadable_location_row_leaves_the_slug_staged(tmp_path, org_id, creator, monkeypatch):
    project, path, conversation = _setup(tmp_path, org_id)
    staged = stage(path, conversation, SLUG, {"index.html": b"new"})

    def fail(session, artifact_id):
        raise RuntimeError("database down")

    monkeypatch.setattr(artifact_adopt, "find_location", fail)

    outcome = await _adopt(project, org_id, creator, conversation)

    assert [(r.slug, r.status) for r in outcome.results] == [(SLUG, "failed")]
    assert staged.exists() and _owner(project, org_id, SLUG).state == "unknown"


async def test_a_staged_folder_past_the_limits_is_refused_before_any_owner_row(tmp_path, org_id, creator, monkeypatch):
    monkeypatch.setattr(sc, "COMMIT_MAX_FILES", 1)
    project, path, conversation = _setup(tmp_path, org_id)
    stage(path, conversation, SLUG, {"a.txt": b"1", "b.txt": b"2"})

    outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.results == (AdoptResult(SLUG, "refused", "Report", reason="too_large", kept_as=SLUG),)
    assert outcome.lines() == ["Not saved: Report — the artifact is too large" + KEPT]
    assert _owner(project, org_id, SLUG).state == "unknown"
    assert sorted(p.name for p in (kept_root(path, conversation) / SLUG).iterdir()) == [
        "a.txt", "b.txt", "metadata.json",
    ]


async def test_a_refusal_after_the_owner_row_removes_the_row(tmp_path, org_id, creator, monkeypatch):
    project, path, conversation = _setup(tmp_path, org_id)
    stage(path, conversation, SLUG, {"index.html": b"new"})
    taken = files._id_taken
    asked = []

    def taken_at_the_move(root, slug, artifact_id):
        asked.append(slug)
        return len(asked) > 1 or taken(root, slug, artifact_id)

    monkeypatch.setattr(files, "_id_taken", taken_at_the_move)

    outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.results == (AdoptResult(SLUG, "refused", "Report", reason="invalid_id", kept_as=SLUG),)
    assert _owner(project, org_id, SLUG).state == "unknown"
    assert not (shared_root(path) / SLUG).exists()
    assert not (staging_root(path, conversation) / SLUG).exists()
    assert (kept_root(path, conversation) / SLUG / "index.html").read_bytes() == b"new"


async def test_a_refusal_after_the_owner_row_keeps_an_owner_row_this_pass_did_not_write(
    tmp_path, org_id, creator, monkeypatch,
):
    project, path, conversation = _setup(tmp_path, org_id)
    _record(project, org_id, SLUG, creator)
    stage(path, conversation, SLUG, {"index.html": b"new"})
    taken = files._id_taken
    asked = []

    def taken_at_the_move(root, slug, artifact_id):
        asked.append(slug)
        return len(asked) > 1 or taken(root, slug, artifact_id)

    monkeypatch.setattr(files, "_id_taken", taken_at_the_move)

    outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.results == (AdoptResult(SLUG, "refused", "Report", reason="invalid_id", kept_as=SLUG),)
    assert _owner(project, org_id, SLUG) == ownership.OwnerResolution(creator, "recorded")


async def test_links_and_special_files_are_named_in_the_answer(tmp_path, org_id, creator):
    project, path, conversation = _setup(tmp_path, org_id)
    folder = stage(path, conversation, SLUG, {"index.html": b"new", "data/x.csv": b"1"})
    (folder / "latest.csv").symlink_to(folder / "data" / "x.csv")
    os.mkfifo(folder / "pipe")

    outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.results == (AdoptResult(SLUG, "adopted", "Report", skipped=("latest.csv", "pipe")),)
    assert outcome.lines() == ["Not saved in Report: latest.csv, pipe — links and special files are not saved"]


async def test_an_id_swapped_after_the_location_check_fails_and_stays_staged(tmp_path, org_id, creator, monkeypatch):
    project, path, conversation = _setup(tmp_path, org_id)
    staged = stage(path, conversation, SLUG, {"index.html": b"new"})
    checked = artifact_adopt._id_located_elsewhere

    def swap(session, **kwargs):
        located = checked(session, **kwargs)
        swapped = {**metadata(SLUG), "id": kwargs["artifact_id"][:8] + "f" * 24}
        (staged / "metadata.json").write_text(json.dumps(swapped))
        return located

    monkeypatch.setattr(artifact_adopt, "_id_located_elsewhere", swap)

    outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.results == (AdoptResult(SLUG, "failed", "Report"),)
    assert staged.exists() and not (shared_root(path) / SLUG).exists()
    assert _owner(project, org_id, SLUG).state == "unknown"


async def test_a_file_changed_during_the_copy_fails_and_stays_staged(tmp_path, org_id, creator, monkeypatch, caplog):
    project, path, conversation = _setup(tmp_path, org_id)
    staged = stage(path, conversation, SLUG, {"index.html": b"half"})
    copy_in = files._copy_in

    def grow(source, parts, target, name, listed):
        result = copy_in(source, parts, target, name, listed)
        with open(staged / "index.html", "ab") as handle:
            handle.write(b" and the rest")
        return result

    monkeypatch.setattr(files, "_copy_in", grow)

    with caplog.at_level(logging.WARNING):
        outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.results == (AdoptResult(SLUG, "failed", "Report"),)
    assert outcome.lines() == [
        "Report is not saved to the project yet."
        " It is saved when this conversation gets its next message in this project.",
    ]
    assert staged.exists() and not (shared_root(path) / SLUG).exists()
    # The row this pass wrote goes with the failure; the next pass writes it again.
    assert _owner(project, org_id, SLUG).state == "unknown"
    assert _events(caplog, "artifact_adopt_failed") == [SLUG]


@pytest.mark.parametrize("added", ["late.json", "late-dir"])
async def test_a_path_added_during_the_copy_fails_and_stays_staged(tmp_path, org_id, creator, monkeypatch, added):
    """A background process of the new artifact writes into its staged folder
    after the walk: the move must not remove that path with the folder."""
    project, path, conversation = _setup(tmp_path, org_id)
    staged = stage(path, conversation, SLUG, {"index.html": b"new"})
    before = sorted(p.name for p in shared_root(path).iterdir())
    copy_in = files._copy_in

    def add(source, parts, target, name, listed):
        result = copy_in(source, parts, target, name, listed)
        if added.endswith(".json"):
            (staged / added).write_text("{}")
        else:
            (staged / added).mkdir()
        return result

    monkeypatch.setattr(files, "_copy_in", add)

    outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.results == (AdoptResult(SLUG, "failed", "Report"),)
    assert (staged / added).exists() and (staged / "index.html").exists()
    assert sorted(p.name for p in shared_root(path).iterdir()) == before

    monkeypatch.setattr(files, "_copy_in", copy_in)
    retried = await _adopt(project, org_id, creator, conversation)

    assert retried.adopted == {SLUG}


async def test_a_failed_move_keeps_an_owner_row_this_pass_did_not_write(tmp_path, org_id, creator, monkeypatch):
    project, path, conversation = _setup(tmp_path, org_id)
    _record(project, org_id, SLUG, creator)
    staged = stage(path, conversation, SLUG, {"index.html": b"new"})

    def fail(*args, **kwargs):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(files, "_copy_in", fail)

    outcome = await _adopt(project, org_id, creator, conversation)

    assert [r.status for r in outcome.results] == ["failed"]
    assert staged.exists()
    assert _owner(project, org_id, SLUG) == ownership.OwnerResolution(creator, "recorded")


@pytest.mark.parametrize("step", ["inspect_staged", "move_staged"])
async def test_an_unexpected_error_fails_its_slug_and_keeps_the_slugs_moved_before(
    tmp_path, org_id, creator, monkeypatch, caplog, step,
):
    project, path, conversation = _setup(tmp_path, org_id)
    stage(path, conversation, "alpha-1a2b3c4d", {"index.html": b"a"}, meta=metadata("alpha-1a2b3c4d", name="Alpha"))
    beta = stage(path, conversation, "beta-2b3c4d5e", {"index.html": b"b"}, meta=metadata("beta-2b3c4d5e", name="Beta"))
    real = getattr(files, step)

    def surprise(project_path, conversation_id, slug, **kwargs):
        if slug == "beta-2b3c4d5e":
            raise RuntimeError("unexpected")
        return real(project_path, conversation_id, slug, **kwargs)

    monkeypatch.setattr(files, step, surprise)

    with caplog.at_level(logging.WARNING):
        outcome = await _adopt(project, org_id, creator, conversation)

    assert [(r.slug, r.status) for r in outcome.results] == [("alpha-1a2b3c4d", "adopted"), ("beta-2b3c4d5e", "failed")]
    assert outcome.adopted == {"alpha-1a2b3c4d"}
    assert beta.exists() and not (shared_root(path) / "beta-2b3c4d5e").exists()
    assert _owner(project, org_id, "beta-2b3c4d5e").state == "unknown"
    assert _events(caplog, "artifact_adopt_failed") == ["beta-2b3c4d5e"]


async def test_undecodable_names_reach_the_answer_escaped(tmp_path, org_id, creator):
    project, path, conversation = _setup(tmp_path, org_id)
    folder = stage(path, conversation, "alpha-1a2b3c4d", {"index.html": b"a"},
                   meta=metadata("alpha-1a2b3c4d", name="Alpha"))
    try:
        with open(os.fsencode(folder) + b"/bad\xff.txt", "wb") as handle:
            handle.write(b"x")
    except OSError as exc:
        if exc.errno != errno.EILSEQ:
            raise
        pytest.skip("this file system refuses file names that are not UTF-8")
    stage(path, conversation, "beta-2b3c4d5e", {"index.html": b"b"},
          meta=metadata("beta-2b3c4d5e", name="Beta\udc80"))

    outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.lines() == [
        "Not saved in Alpha: bad\\udcff.txt — links and special files are not saved",
        "Not saved: Beta\\udc80 — the artifact id is not valid. It is kept in "
        "not-saved-artifacts/beta-2b3c4d5e in this conversation's files.",
    ]
    assert "\n".join(outcome.lines()).encode("utf-8")


async def test_a_file_store_error_leaves_the_staged_folder(tmp_path, org_id, creator, monkeypatch):
    project, path, conversation = _setup(tmp_path, org_id)
    staged = stage(path, conversation, SLUG, {"index.html": b"new"})

    def fail(*args, **kwargs):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(files, "_copy_in", fail)

    outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.results == (AdoptResult(SLUG, "failed", "Report"),)
    assert staged.exists() and not (shared_root(path) / SLUG).exists()


async def test_a_pass_moves_at_most_its_slug_limit_and_defers_the_rest(tmp_path, org_id, creator, monkeypatch):
    monkeypatch.setattr(sc, "ADOPT_MAX_SLUGS", 1)
    project, path, conversation = _setup(tmp_path, org_id)
    stage(path, conversation, "alpha-1a2b3c4d", {"index.html": b"a"}, meta=metadata("alpha-1a2b3c4d", name="Alpha"))
    stage(path, conversation, "beta-2b3c4d5e", {"index.html": b"b"}, meta=metadata("beta-2b3c4d5e", name="Beta"))

    outcome = await _adopt(project, org_id, creator, conversation)

    assert [(r.slug, r.status) for r in outcome.results] == [("alpha-1a2b3c4d", "adopted"), ("beta-2b3c4d5e", "deferred")]
    assert outcome.lines() == [
        "Beta is not saved to the project yet."
        " It is saved when this conversation gets its next message in this project.",
    ]
    assert (staging_root(path, conversation) / "beta-2b3c4d5e").exists()
    assert _owner(project, org_id, "beta-2b3c4d5e").state == "unknown"


async def test_a_pass_moves_at_most_its_byte_limit(tmp_path, org_id, creator, monkeypatch):
    project, path, conversation = _setup(tmp_path, org_id)
    alpha = stage(path, conversation, "alpha-1a2b3c4d", {"index.html": b"a" * 100})
    stage(path, conversation, "beta-2b3c4d5e", {"index.html": b"b" * 100})
    size = sum(p.stat().st_size for p in alpha.rglob("*") if p.is_file())
    monkeypatch.setattr(sc, "ADOPT_MAX_BYTES", size + 50)

    outcome = await _adopt(project, org_id, creator, conversation)

    assert [(r.slug, r.status) for r in outcome.results] == [("alpha-1a2b3c4d", "adopted"), ("beta-2b3c4d5e", "deferred")]


@pytest.mark.parametrize("linked", [".anton", "artifact-staging"])
async def test_a_link_on_the_way_to_staging_adopts_and_deletes_nothing(tmp_path, org_id, creator, caplog, linked):
    project, path, conversation = _setup(tmp_path, org_id)
    victim = shared_artifact(path, "victim-1a2b3c4d", {"index.html": b"v1"})
    workspace = path / "conversations" / str(conversation)
    workspace.mkdir(parents=True)
    if linked == ".anton":
        (path / ".anton" / "artifact-staging").symlink_to(shared_root(path))
        (workspace / ".anton").symlink_to(path / ".anton")
    else:
        (workspace / ".anton").mkdir()
        (workspace / ".anton" / "artifact-staging").symlink_to(shared_root(path))

    with caplog.at_level(logging.WARNING):
        outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome == AdoptOutcome()
    assert (victim / "index.html").read_bytes() == b"v1"
    assert sorted(p.name for p in shared_root(path).iterdir()) == ["victim-1a2b3c4d"]
    assert _events(caplog, "artifact_adopt_failed") == [None]


async def test_a_held_lock_skips_the_pass(tmp_path, org_id, creator, caplog):
    project, path, conversation = _setup(tmp_path, org_id)
    staged = stage(path, conversation, SLUG, {"index.html": b"new"})
    (staging_root(path, conversation) / sc.ADOPT_LOCK_NAME).write_text("another replica")

    with caplog.at_level(logging.WARNING):
        outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome == AdoptOutcome()
    assert staged.exists() and not (shared_root(path) / SLUG).exists()
    assert _events(caplog, "artifact_adopt_skipped_locked") == [None]


async def test_outside_org_mode_nothing_moves(tmp_path, org_id, creator):
    project, path, conversation = _setup(tmp_path, org_id)
    staged = stage(path, conversation, SLUG, {"index.html": b"new"})

    outcome = await _adopt(project, org_id, creator, conversation, scope=LOCAL_SCOPE)

    assert outcome == AdoptOutcome()
    assert staged.exists()


@pytest.fixture
def controller_redis(monkeypatch):
    fake = fakeredis.aioredis.FakeRedis()
    monkeypatch.setattr(artifact_adopt, "get_redis", lambda: fake)
    return fake


async def _before_turn(project, org_id, creator, conversation):
    return await adopt_before_turn(
        scope=TenantScope(org_mode=True, org_id=org_id, user_id=creator),
        project_path=Path(project.path), project_id=str(project.id),
        conversation_id=conversation, creator=creator,
    )


async def test_the_retry_before_a_turn_adopts_what_an_earlier_turn_left(tmp_path, org_id, creator, controller_redis):
    project, path, conversation = _setup(tmp_path, org_id)
    stage(path, conversation, SLUG, {"index.html": b"new"})

    outcome = await _before_turn(project, org_id, creator, conversation)

    assert outcome.adopted == {SLUG}
    assert (shared_root(path) / SLUG / "index.html").read_bytes() == b"new"


async def test_the_retry_waits_while_the_controller_runs_a_job_of_the_conversation(
    tmp_path, org_id, creator, controller_redis, caplog,
):
    project, path, conversation = _setup(tmp_path, org_id)
    staged = stage(path, conversation, SLUG, {"index.html": b"new"})
    await controller_redis.set(f"sp:busy:{conversation}", "worker-1")

    with caplog.at_level(logging.WARNING):
        outcome = await _before_turn(project, org_id, creator, conversation)

    assert outcome == AdoptOutcome()
    assert staged.exists() and not (shared_root(path) / SLUG).exists()
    assert _events(caplog, "artifact_adopt_skipped_active_turn") == [None]


async def test_a_redis_that_does_not_answer_counts_as_a_running_job(tmp_path, org_id, creator, monkeypatch):
    class Down:
        async def exists(self, key):
            raise ConnectionError("redis is down")

    monkeypatch.setattr(artifact_adopt, "get_redis", lambda: Down())
    project, path, conversation = _setup(tmp_path, org_id)
    staged = stage(path, conversation, SLUG, {"index.html": b"new"})

    assert await _before_turn(project, org_id, creator, conversation) == AdoptOutcome()
    assert staged.exists()


async def test_without_staged_artifacts_the_retry_asks_the_controller_nothing(tmp_path, org_id, creator, monkeypatch):
    class Unasked:
        async def exists(self, key):
            raise AssertionError("the controller was asked")

    monkeypatch.setattr(artifact_adopt, "get_redis", lambda: Unasked())
    project, path, conversation = _setup(tmp_path, org_id)

    assert await _before_turn(project, org_id, creator, conversation) == AdoptOutcome()


async def test_a_pass_clears_stale_hidden_folders_once_and_refreshes_its_lock_only_when_due(
    tmp_path, org_id, creator, monkeypatch,
):
    project, path, conversation = _setup(tmp_path, org_id)
    stage(path, conversation, "alpha-1a2b3c4d", {"index.html": b"a"}, meta=metadata("alpha-1a2b3c4d", name="Alpha"))
    stage(path, conversation, "beta-2b3c4d5e", {"index.html": b"b"}, meta=metadata("beta-2b3c4d5e", name="Beta"))
    move = files.move_staged
    drops: list[bool] = []
    refreshes: list[object] = []

    def watch(project_path, conversation_id, slug, *, drop_stale, **kwargs):
        drops.append(drop_stale)
        return move(project_path, conversation_id, slug, drop_stale=drop_stale, **kwargs)

    monkeypatch.setattr(files, "move_staged", watch)
    monkeypatch.setattr(files, "refresh_adopt_lock", lambda *args: refreshes.append(args))

    outcome = await _adopt(project, org_id, creator, conversation)

    assert outcome.adopted == {"alpha-1a2b3c4d", "beta-2b3c4d5e"}
    assert drops == [True, False]
    assert refreshes == []
