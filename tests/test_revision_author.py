"""A revision names the member whose turn made it; a staging turn's edits are judged by content."""
from __future__ import annotations

import json
import os
from uuid import uuid4

from cowork.services.artifact_identity import ensure_full_id
from cowork.services.artifact_revisions import capture_agent_revision, current_source
from cowork.services.task_objects import snapshot_artifact_state, turn_artifact_changes


def _folder(parent, slug="report"):
    folder = parent / slug
    folder.mkdir()
    (folder / "metadata.json").write_text(json.dumps({
        "id": "a1b2c3d4", "slug": slug, "createdAt": "2026-08-25T12:00:00+00:00",
        "name": "Report", "type": "document", "primary": "brief.md",
    }))
    (folder / "brief.md").write_text("# One\n")
    return folder


def test_an_agent_revision_names_its_author_and_turn(tmp_path):
    entry = capture_agent_revision(_folder(tmp_path), conversation_id="c1", author_id="user-1", turn_index=3)

    assert (entry["authorId"], entry["turnIndex"], entry["conversationId"]) == ("user-1", 3, "c1")


def test_without_an_author_the_revision_keeps_its_shape(tmp_path):
    entry = capture_agent_revision(_folder(tmp_path), conversation_id="c1")

    assert "authorId" not in entry and "turnIndex" not in entry


def test_a_draft_the_preview_captured_gets_the_author_too(tmp_path):
    folder = _folder(tmp_path)
    capture_agent_revision(folder, conversation_id="c0")
    (folder / "brief.md").write_text("# Two\n")
    artifact_id, metadata = ensure_full_id(folder)
    current_source(folder, metadata, artifact_id)

    entry = capture_agent_revision(
        folder, conversation_id="c1", summary="Agent: edited", author_id="user-1", turn_index=2,
    )

    assert (entry["summary"], entry["authorId"], entry["turnIndex"]) == ("Agent: edited", "user-1", 2)


def _diff(base, before, mtimes, **kwargs):
    return turn_artifact_changes(
        conversation_id=str(uuid4()), artifacts_base=base, before=before, before_mtimes=mtimes,
        tracked_new=set(), tracked_edits={"report"}, **kwargs,
    )


def test_a_staged_slug_whose_content_came_back_gets_no_card(tmp_path):
    base = tmp_path / "artifacts"
    base.mkdir()
    folder = _folder(base)
    before, mtimes = snapshot_artifact_state(base)
    (folder / "brief.md").write_text("# One\n")
    os.utime(folder / "brief.md", (2_000_000_000, 2_000_000_000))

    assert _diff(base, before, mtimes).touched == {"report"}
    assert _diff(base, before, mtimes, content_edits={"report": False}).touched == set()


def test_a_staged_edit_whose_old_time_was_restored_gets_a_card_and_a_revision(tmp_path):
    base = tmp_path / "artifacts"
    base.mkdir()
    folder = _folder(base)
    before, mtimes = snapshot_artifact_state(base)
    old = (folder / "brief.md").stat()
    (folder / "brief.md").write_text("# Two\n")
    os.utime(folder / "brief.md", ns=(old.st_atime_ns, old.st_mtime_ns))

    assert _diff(base, before, mtimes).touched == set()
    changes = _diff(base, before, mtimes, content_edits={"report": True}, author_id="user-1")

    assert changes.touched == {"report"}
    assert "report" in changes.revisions
