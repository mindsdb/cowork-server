"""Regression: the agent must be told where conversation-attached files live.

Uploads land under `.cowork/files/<uuid>/<name>` — OUTSIDE the project dir.
The harness injects their absolute paths into the agent's context so it can
read them on any turn instead of scanning only the project root and wrongly
reporting "no files uploaded" (the Cyberdeck bug). The listing reads in a
database unit of its own, under the turn's scope.
"""
from __future__ import annotations

from pathlib import Path

from sqlmodel import Session

from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.db.session import get_engine
from cowork.harnesses.anton_harness.harness import _conversation_attachment_context
from cowork.models.conversation import Conversation
from cowork.models.file import File
from cowork.models.project import Project
from cowork.services.files import attachment_purpose


def _session() -> Session:
    return Session(get_engine(get_app_settings().database.uri))


def _make_conversation(session: Session, project_name: str) -> Conversation:
    project = Project(name=project_name, path=f"/tmp/{project_name}")
    session.add(project)
    session.commit()
    session.refresh(project)
    conv = Conversation(topic="t", project_id=project.id)
    session.add(conv)
    session.commit()
    session.refresh(conv)
    return conv


async def test_context_lists_attached_file_paths(tmp_path):
    with _session() as session:
        conv = _make_conversation(session, "Cyberdeck-ctx-1")
        purpose = attachment_purpose(str(conv.id))
        # Real files on disk — the helper only lists paths that exist.
        files = {}
        for name in ("README.md", "Kyle_Logo.png"):
            p = tmp_path / name
            p.write_text("x")
            files[name] = str(p)
            session.add(File(filename=name, content_type="text/plain", size=1, purpose=purpose, path=str(p)))
        session.commit()
        session.refresh(conv)

        ctx = await _conversation_attachment_context(conv, scope=LOCAL_SCOPE)

        # Every attached file's absolute path AND name must be surfaced.
        for name, path in files.items():
            assert path in ctx
            assert name in ctx
        # And it must tell the agent how to put one into an artifact (ENG-5493).
        assert "generate_artifact's `attachments`" in ctx


async def test_context_skips_files_missing_from_disk(tmp_path):
    with _session() as session:
        conv = _make_conversation(session, "ctx-miss")
        purpose = attachment_purpose(str(conv.id))
        present = tmp_path / "here.md"
        present.write_text("x")
        session.add(File(filename="here.md", content_type="text/plain", size=1, purpose=purpose, path=str(present)))
        # Row whose file was deleted from disk — must not be listed.
        session.add(File(filename="gone.md", content_type="text/plain", size=1, purpose=purpose, path=str(tmp_path / "gone.md")))
        session.commit()
        session.refresh(conv)

        ctx = await _conversation_attachment_context(conv, scope=LOCAL_SCOPE)
        assert "here.md" in ctx
        assert "gone.md" not in ctx


async def test_context_states_the_attachment_route_when_nothing_is_attached():
    # ENG-1357: with no attachments this used to return "", so the agent was
    # told what it may NOT read and never told how the user grants access.
    # Asked to work on an unattached file it had no legitimate move left —
    # picker can't render, asking for a path is forbidden, guessing is
    # forbidden — and one real session resolved that by inventing the user's
    # data. The empty case must name attachment as the remedy.
    with _session() as session:
        conv = _make_conversation(session, "Cyberdeck-ctx-2")
        ctx = await _conversation_attachment_context(conv, scope=LOCAL_SCOPE)

    assert ctx != ""
    assert "No files are currently attached" in ctx
    assert "ask them to attach" in ctx
    # And it must not push the agent toward the route the file-access policy
    # forbids anyway.
    assert "Do not ask them to type or paste a filesystem path" in ctx


async def test_context_lists_the_files_of_a_detached_conversation(tmp_path):
    # A turn hands the harness its conversation detached: the unit that read
    # it has closed its session, so no connection is held while the model
    # answers. The listing reads in a unit of its own, so it still finds the
    # files. Treating detachment as a failure to look would hide them.
    with _session() as session:
        conv = _make_conversation(session, "Cyberdeck-ctx-3")
        attached = tmp_path / "brief.md"
        attached.write_text("x")
        session.add(File(
            filename="brief.md", content_type="text/plain", size=1,
            purpose=attachment_purpose(str(conv.id)), path=str(attached),
        ))
        session.commit()
        session.refresh(conv)
    session.close()  # detaches conv from its session

    ctx = await _conversation_attachment_context(conv, scope=LOCAL_SCOPE)

    assert str(attached) in ctx
    assert "No files are currently attached" not in ctx


async def test_context_logs_and_keeps_the_affordance_on_error(monkeypatch):
    # An unexpected failure (e.g. the DB query blows up) must NOT crash the
    # turn — but it must also not fail silently, because a swallowed error
    # looks identical to "no attachments" and reintroduces the Cyberdeck bug.
    # It must log a warning, still tell the agent how attachment works, and
    # NOT assert that nothing is attached (see the test above).
    from unittest.mock import MagicMock

    import cowork.harnesses.anton_harness.harness as harness_mod
    from cowork.services import files as files_module

    def _boom(self, *args, **kwargs):
        raise RuntimeError("simulated DB failure")

    monkeypatch.setattr(files_module.FileService, "list_file_rows", _boom)
    spy_logger = MagicMock()
    monkeypatch.setattr(harness_mod, "logger", spy_logger)

    with _session() as session:
        conv = _make_conversation(session, "Cyberdeck-ctx-err")
        ctx = await _conversation_attachment_context(conv, scope=LOCAL_SCOPE)

    assert "ask them to attach" in ctx  # degrades to guidance, not silence
    assert "No files are currently attached" not in ctx
    assert spy_logger.warning.called, "a failure must be logged, not swallowed silently"


async def test_context_omits_the_emptiness_claim_when_files_are_listed(monkeypatch, tmp_path):
    # The positive case must not carry the negative sentence. Guards against a
    # refactor that appends the empty-case text unconditionally.
    with _session() as session:
        conv = _make_conversation(session, "ctx-both")
        purpose = attachment_purpose(str(conv.id))
        p = tmp_path / "real.csv"
        p.write_text("a,b\n1,2\n")
        session.add(File(filename="real.csv", content_type="text/csv", size=8, purpose=purpose, path=str(p)))
        session.commit()
        session.refresh(conv)

        ctx = await _conversation_attachment_context(conv, scope=LOCAL_SCOPE)

    assert "real.csv" in ctx
    assert "No files are currently attached" not in ctx


async def test_context_skips_one_corrupt_row_keeps_others(tmp_path, monkeypatch):
    # A single unresolvable row (here, a path the OS rejects on stat) must not
    # abort the whole list — every other attachment must still be surfaced.
    import cowork.harnesses.anton_harness.harness as harness_mod

    good = tmp_path / "good.md"
    good.write_text("x")
    bad_path = str(tmp_path / "bad.md")

    real_exists = harness_mod.Path.exists

    def flaky_exists(self):
        if str(self) == bad_path:
            raise OSError("simulated unreadable path")
        return real_exists(self)

    monkeypatch.setattr(harness_mod.Path, "exists", flaky_exists)

    with _session() as session:
        conv = _make_conversation(session, "ctx-corrupt")
        purpose = attachment_purpose(str(conv.id))
        session.add(File(filename="good.md", content_type="text/plain", size=1, purpose=purpose, path=str(good)))
        session.add(File(filename="bad.md", content_type="text/plain", size=1, purpose=purpose, path=bad_path))
        session.commit()
        session.refresh(conv)

        ctx = await _conversation_attachment_context(conv, scope=LOCAL_SCOPE)

    assert "good.md" in ctx   # surviving file still listed
    assert "bad.md" not in ctx  # corrupt row skipped, not fatal


# ENG-5493: an uploaded screenshot must reach generate_artifact. The stored
# upload sits in the files store, outside the project; where the store is
# partitioned (`<root>/<partition>/files/<uuid>/<name>`) anton refuses that
# path as outside the workspace, so every attempt came back "attachments:
# skipped". The turn now copies each upload into the project and hands the
# agent the copy, which anton takes.
async def test_a_turn_copies_uploads_into_its_project_and_lists_the_copy(tmp_path):
    from uuid import uuid4

    from anton.core.tools.generate_artifact.attachments import resolve_attachments

    from cowork.harnesses.anton_harness.harness import _read_attachments
    from cowork.services.files import _files_root, staged_attachment_path

    project_dir = tmp_path / "project"
    project_dir.mkdir()
    stored_dir = _files_root(LOCAL_SCOPE) / str(uuid4())
    stored_dir.mkdir(parents=True)
    stored = stored_dir / "screenshot.png"
    stored.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64)
    with _session() as session:
        conv = _make_conversation(session, "eng-5493-copy")
        row = File(
            filename="screenshot.png", content_type="image/png", size=stored.stat().st_size,
            purpose=attachment_purpose(str(conv.id)), path=str(stored),
        )
        session.add(row)
        session.commit()
        session.refresh(row)

        rows = await _read_attachments(conv, scope=LOCAL_SCOPE, project_path=str(project_dir))

    assert rows is not None and len(rows) == 1
    copy = staged_attachment_path(project_dir, conv.id, row.id, "screenshot.png")
    assert copy is not None and copy.is_file()
    assert rows[0].staged == str(copy)
    assert rows[0].usable_path == str(copy)
    # The copy is what anton's page builder takes, with no sandbox policy.
    kept, dropped = resolve_attachments([rows[0].usable_path], workspace=project_dir)
    assert [a.name for a in kept] == ["screenshot.png"] and dropped == []


def test_anton_refuses_a_partitioned_upload_path_which_is_why_the_copy_is_used(tmp_path):
    from anton.core.tools.generate_artifact.attachments import resolve_attachments

    project_dir = tmp_path / "project"
    project_dir.mkdir()
    upload = tmp_path / ".cowork" / "org-1" / "files" / "abc" / "screenshot.png"
    upload.parent.mkdir(parents=True)
    upload.write_bytes(b"\x89PNG\r\n\x1a\n")
    kept, dropped = resolve_attachments([str(upload)], workspace=project_dir)
    assert kept == [] and "outside the workspace" in dropped[0]


# ENG-5493: pasted screenshots all arrive as `image.png`, and anton's page
# builder copies each next to the page by name and embeds it under a size
# budget a retina screenshot can pass alone ("NOT available"). Each image gets
# a uniquely named, web-sized copy, and that is the path the agent is given.
async def test_images_get_unique_web_sized_copies(tmp_path):
    import io
    from types import SimpleNamespace
    from uuid import uuid4

    from PIL import Image

    from anton.core.tools.generate_artifact.attachments import resolve_attachments

    from cowork.harnesses.anton_harness.harness import _read_attachments
    from cowork.services.files import WEB_IMAGE_MAX_SIDE, _files_root

    def png(width, height, color):
        buf = io.BytesIO()
        Image.new("RGB", (width, height), color).save(buf, format="PNG")
        return buf.getvalue()

    project_dir = tmp_path / "project"
    project_dir.mkdir()
    big = png(3000, 2000, (10, 120, 200))
    small = png(400, 300, (200, 10, 10))
    with _session() as session:
        conv = _make_conversation(session, "eng-5493-web")
        for data in (big, small):
            stored = _files_root(LOCAL_SCOPE) / str(uuid4()) / "image.png"
            stored.parent.mkdir(parents=True)
            stored.write_bytes(data)
            session.add(File(
                filename="image.png", content_type="image/png", size=len(data),
                purpose=attachment_purpose(str(conv.id)), path=str(stored),
            ))
        session.commit()
        conv_ref = SimpleNamespace(id=conv.id, org_id=conv.org_id)
    rows = await _read_attachments(conv_ref, scope=LOCAL_SCOPE, project_path=str(project_dir))

    assert rows is not None and len(rows) == 2
    paths = [Path(r.usable_path) for r in rows]
    assert all("attachments-web" in p.parts for p in paths)
    assert len({p.name for p in paths}) == 2, "two image.png uploads must not share a name"
    by_kind = {p.suffix: p for p in paths}
    with Image.open(by_kind[".webp"]) as im:
        assert max(im.size) == WEB_IMAGE_MAX_SIDE
    assert by_kind[".png"].read_bytes() == small
    kept, dropped = resolve_attachments([str(p) for p in paths], workspace=project_dir)
    assert len(kept) == 2 and dropped == []
    # A second turn reuses the copies.
    again = await _read_attachments(conv_ref, scope=LOCAL_SCOPE, project_path=str(project_dir))
    assert [r.usable_path for r in again] == [r.usable_path for r in rows]
