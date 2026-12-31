"""Cross-tenant behaviour of the swept FileService + the harness listing's scope.

Files are a root table (own org_id): direct org filtering on every query,
stamping on writes. The harness attachment listing reads under the turn's
bound scope (never one derived from the conversation row).
"""
from __future__ import annotations

import io
import os
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import pytest
from _project_sharing import projects_shared_with_the_org, share_with_people  # noqa: F401
from fastapi import UploadFile
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

from _fakes import stored_file, units_on_engine
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession, TenantScope
from cowork.harnesses.anton_harness.harness import _conversation_attachment_context
from cowork.models.conversation import Conversation
from cowork.models.file import File
from cowork.models.project import Project
from cowork.principal import Principal
from cowork.services.files import FileService, attachment_purpose, save_upload

ORG_A = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
ORG_B = "0f7f0b6a-3f0f-4c58-9e0c-6dbb3ac0f0a1"


def _scope(org: str, user: str = "user-1") -> TenantScope:
    return TenantScope(org_mode=True, org_id=org, user_id=user)


@pytest.fixture()
def engine(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_FILES_DIR", str(tmp_path / "files"))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path))
    get_app_settings.cache_clear()
    import cowork.models.message, cowork.models.message_event  # noqa: F401  mappers
    eng = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    SQLModel.metadata.create_all(eng)
    yield eng
    get_app_settings.cache_clear()


def _svc(engine, scope: TenantScope) -> FileService:
    return FileService(ScopedSession(Session(engine), scope))


def _mkfile(svc: FileService, purpose: str = "assistants") -> File:
    return stored_file(scoped=svc.session,
        filename="report.csv", content_type="text/csv", data=b"a,b\n1,2\n", purpose=purpose
    )


def test_upload_stamps_org_and_creator(engine):
    row = _mkfile(_svc(engine, _scope(ORG_A, "alice")))
    assert row.org_id == ORG_A
    assert row.created_by == "alice"


def test_other_org_cannot_list_get_or_delete(engine):
    a = _svc(engine, _scope(ORG_A))
    b = _svc(engine, _scope(ORG_B))
    row = _mkfile(a)

    assert b.list_files() == []
    with pytest.raises(ValueError, match="not found"):
        b.get_file(row.id)
    with pytest.raises(ValueError, match="not found"):
        b.get_file_content(row.id)
    assert b.delete_file(row.id) is False  # same answer as nonexistent


def test_cross_org_delete_touches_no_bytes(engine):
    a = _svc(engine, _scope(ORG_A))
    b = _svc(engine, _scope(ORG_B))
    row = _mkfile(a)
    path = Path(row.path)
    assert path.exists()

    assert b.delete_file(row.id) is False
    assert path.exists(), "cross-org delete must not touch the filesystem"


def test_purpose_operations_stay_in_org(engine):
    # Same purpose string in two orgs — relink/delete must not cross over.
    a = _svc(engine, _scope(ORG_A))
    b = _svc(engine, _scope(ORG_B))
    shared_purpose = attachment_purpose(str(uuid4()))
    _mkfile(a, purpose=shared_purpose)
    _mkfile(b, purpose=shared_purpose)

    assert a.relink_purpose(shared_purpose, "moved") == 1  # only A's row
    assert len(b.list_file_rows(shared_purpose)) == 1      # B's untouched

    dirs = b.delete_by_purpose(shared_purpose)
    assert len(dirs) == 1  # only B's row staged


def test_local_scope_sees_everything(engine):
    _mkfile(_svc(engine, _scope(ORG_A)))
    local = _svc(engine, LOCAL_SCOPE)
    assert len(local.list_files()) == 1


def test_upload_fail_closed_writes_no_bytes(engine, tmp_path):
    from cowork.db.scoped import MissingTenantScopeError
    # Watch the whole isolated tree — a leak could land in either layout.
    before = set(tmp_path.rglob("*"))
    # org mode without an org in scope (audit gap) must fail BEFORE disk I/O
    svc = _svc(engine, TenantScope(org_mode=True, org_id=None))
    with pytest.raises(MissingTenantScopeError):
        _mkfile(svc)
    assert set(tmp_path.rglob("*")) == before, "no orphaned bytes on scope failure"


def test_compat_upload_scope_failure_is_401_not_500(monkeypatch):
    # Org mode, audit, no identity: the upload's scope failure must surface
    # as the app-level 401, not be swallowed into the handler's generic 500.
    from fastapi.testclient import TestClient

    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    monkeypatch.setenv("COWORK_IDENTITY_ENFORCE", "audit")
    get_app_settings.cache_clear()
    try:
        from cowork.server import create_app
        client = TestClient(create_app())
        res = client.post(
            "/api/v1/attachments/general/some-session/upload",
            files={"files": ("a.txt", b"hi", "text/plain")},
        )
        assert res.status_code == 401
        assert res.json() == {"detail": "Unauthorized"}
    finally:
        get_app_settings.cache_clear()


def test_index_artifact_rejects_foreign_roots(engine):
    from cowork.services.task_objects import TaskObjectService
    from cowork.models.task_object import TaskObject
    # org B's roots...
    raw_b = Session(engine)
    b = ScopedSession(raw_b, _scope(ORG_B))
    project_b = Project(name=f"pb-{uuid4().hex[:6]}", path="/tmp/pb")
    b.add(project_b)
    b.commit()
    conv_b = Conversation(topic="b", project_id=project_b.id)
    b.add(conv_b)
    b.commit()
    b.refresh(conv_b)
    # ...indexed under org A's scope: anchoring must refuse, no row created
    a = ScopedSession(Session(engine), _scope(ORG_A))
    with pytest.raises(ValueError, match="not found"):
        TaskObjectService(a).index_artifact(conv_b.id, project_b.id, "stolen-slug")
    raw = Session(engine)
    assert raw.exec(select(TaskObject).where(TaskObject.ref == "stolen-slug")).first() is None


def test_index_artifact_works_for_own_roots(engine):
    from cowork.services.task_objects import TaskObjectService
    from cowork.models.task_object import TaskObject
    raw = Session(engine)
    a = ScopedSession(raw, _scope(ORG_A))
    project = Project(name=f"pa-{uuid4().hex[:6]}", path="/tmp/pa")
    a.add(project)
    a.commit()
    conv = Conversation(topic="a", project_id=project.id)
    a.add(conv)
    a.commit()
    a.refresh(conv)
    TaskObjectService(a).index_artifact(conv.id, project.id, "own-slug")
    assert raw.exec(select(TaskObject).where(TaskObject.ref == "own-slug")).first() is not None


# ── harness attachment listing: the turn's scope, never derivation ─────────

@pytest.fixture()
def units_read_engine(engine, monkeypatch):
    """Database units (cowork.db.units) open the app's engine. Point them at
    this test's in-memory one, where the conversations below live."""
    import cowork.db.session as db_session

    monkeypatch.setitem(db_session._engines, db_session.settings.database.uri, engine)
    yield engine
    db_session._session_factories.pop(id(engine), None)


def _conversation_with_file(engine, scope: TenantScope):
    """A conversation + attached file created under `scope`."""
    raw = Session(engine)
    scoped = ScopedSession(raw, scope)
    project = Project(name=f"p-{uuid4().hex[:6]}", path="/tmp/x")
    scoped.add(project)
    scoped.commit()
    conv = Conversation(topic="t", project_id=project.id)
    scoped.add(conv)
    scoped.commit()
    scoped.refresh(conv)
    stored_file(scoped=scoped,
        filename="doc.txt", content_type="text/plain", data=b"hi",
        purpose=attachment_purpose(str(conv.id)),
    )
    return raw, conv


def _logged(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records]


async def test_harness_lists_attachments_with_the_turns_scope(units_read_engine, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    _raw, conv = _conversation_with_file(units_read_engine, _scope(ORG_A))
    ctx = await _conversation_attachment_context(conv, scope=_scope(ORG_A))
    assert "doc.txt" in ctx


async def test_harness_fails_closed_on_scope_mismatch(units_read_engine, monkeypatch, caplog):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    # a conversation genuinely owned by org B...
    _rawb, conv_b = _conversation_with_file(units_read_engine, _scope(ORG_B))
    # ...reached by a turn whose bound scope is org A (wrong routing)
    with caplog.at_level("WARNING"):
        ctx = await _conversation_attachment_context(conv_b, scope=_scope(ORG_A))
    # Fail closed means: leak NOTHING about the other org's files. Assert that
    # property directly rather than `ctx == ""` — since ENG-1357 the helper
    # always returns the generic attachment affordance (org-agnostic constant
    # text, no filenames or paths), so an empty-string assertion would fail
    # for a reason that has nothing to do with tenancy.
    assert "doc.txt" not in ctx
    assert str(ORG_B) not in ctx
    # Nor may it claim nothing is attached — a file IS attached, we just
    # refused to look. See test_agent_attachment_context.py.
    assert "No files are currently attached" not in ctx
    assert any("does not match scope org" in message for message in _logged(caplog))


async def test_harness_fails_closed_without_scope_in_org_mode(units_read_engine, monkeypatch, caplog):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    _raw, conv = _conversation_with_file(units_read_engine, _scope(ORG_A))
    # A turn with no bound scope: nothing to read under.
    with caplog.at_level("WARNING"):
        ctx = await _conversation_attachment_context(conv, scope=None)
    # Same as above: the guarantee is "no attachment listing", not "empty
    # string". Nothing was looked up, so it must not assert emptiness either.
    assert "doc.txt" not in ctx
    assert "No files are currently attached" not in ctx
    assert any("no tenant scope" in message for message in _logged(caplog))


async def test_harness_works_in_local_mode(units_read_engine, monkeypatch):
    monkeypatch.delenv("COWORK_TENANCY_MODE", raising=False)
    get_app_settings.cache_clear()
    _raw, conv = _conversation_with_file(units_read_engine, LOCAL_SCOPE)
    assert "doc.txt" in await _conversation_attachment_context(conv, scope=LOCAL_SCOPE)


PARTITION_A = "44e92829-e701-599b-88f9-69f5bf1165eb"
PARTITION_B = "55e92829-e701-599b-88f9-69f5bf1165eb"


def _person(*, partition: str, user: str, resources) -> TenantScope:
    return TenantScope(personal=True, org_id=partition, user_id=user, personal_resources=resources)


async def test_harness_refuses_another_persons_conversation(units_read_engine, personal_deployment, caplog):
    from cowork.db.personal_resources import ALL_PERSONAL_RESOURCES

    alice = _person(partition=PARTITION_A, user="alice", resources=ALL_PERSONAL_RESOURCES)
    bob = _person(partition=PARTITION_B, user="bob", resources=ALL_PERSONAL_RESOURCES)
    _raw, conv = _conversation_with_file(units_read_engine, alice)

    assert "doc.txt" in await _conversation_attachment_context(conv, scope=alice)
    with caplog.at_level("WARNING"):
        ctx = await _conversation_attachment_context(conv, scope=bob)
    assert "doc.txt" not in ctx
    assert "No files are currently attached" not in ctx
    assert any("does not match scope org" in message for message in _logged(caplog))


async def test_harness_lists_own_attachments_on_a_shared_conversation(units_read_engine, personal_deployment):
    """Files per person, conversations shared: the conversation row carries no
    org, so the guard must key on conversations, not files. Each person's
    listing still holds only their own uploads."""
    from cowork.db.personal_resources import PersonalResource

    files_only = frozenset({PersonalResource.FILES})
    alice = _person(partition=PARTITION_A, user="alice", resources=files_only)
    bob = _person(partition=PARTITION_B, user="bob", resources=files_only)
    _raw, conv = _conversation_with_file(units_read_engine, alice)
    assert conv.org_id is None

    assert "doc.txt" in await _conversation_attachment_context(conv, scope=alice)
    bob_ctx = await _conversation_attachment_context(conv, scope=bob)
    assert "doc.txt" not in bob_ctx
    assert "No files are currently attached" in bob_ctx


async def test_harness_with_every_resource_shared_keeps_todays_listing(units_read_engine, personal_deployment):
    alice = _person(partition=PARTITION_A, user="alice", resources=frozenset())
    bob = _person(partition=PARTITION_B, user="bob", resources=frozenset())
    _raw, conv = _conversation_with_file(units_read_engine, alice)
    assert "doc.txt" in await _conversation_attachment_context(conv, scope=bob)


# ── upload safety: untrusted filename + size cap (not tenancy, but this is the
# FileService test home and reuses `engine`/`_svc`) ──────────────────────────

def _upload(name: str, data: bytes = b"x") -> UploadFile:
    return UploadFile(file=io.BytesIO(data), filename=name)


@pytest.mark.parametrize("busy", ["file_store", "database"])
async def test_compat_upload_leaves_a_busy_store_to_the_503_handlers(units_read_engine, monkeypatch, busy):
    # A busy file store or database must reach the app-level handlers, which
    # answer 503 with Retry-After, not the upload's generic 500.
    import cowork.db.session as db_session
    from cowork.api.v1.endpoints.compat import stubs
    from cowork.db import units
    from cowork.db.units import DatabaseBusy, FilesystemBusy
    from test_run_efs import holding

    monkeypatch.setattr(db_session.settings.database, "pool_timeout", 1)

    def upload():
        return stubs.upload_attachment("general", str(uuid4()), scope=_scope(ORG_A), files=[_upload("notes.txt")])

    if busy == "file_store":
        async with holding(db_session.settings.storage.efs_slots, LOCAL_SCOPE):
            with pytest.raises(FilesystemBusy):
                await upload()
    else:
        # The bytes are written, then the row's unit waits for SQLite's one slot.
        async with units._slots(units_read_engine):
            with pytest.raises(DatabaseBusy):
                await upload()


async def test_a_refused_upload_row_answers_at_once_and_its_folder_goes_once_a_slot_frees(
    units_read_engine, monkeypatch,
):
    """The row's unit is refused while every file store slot is held. The
    refusal reaches the caller at once, rather than wait for a slot to clean
    up and then answer FilesystemBusy in its place, and the folder the bytes
    went to is removed once a slot frees: no row names it."""
    import asyncio
    import threading

    import cowork.db.session as db_session
    from cowork.db.units import DatabaseBusy
    from cowork.services import files
    from test_run_efs import holding

    monkeypatch.setattr(db_session.settings.database, "pool_timeout", 1)
    written: list[Path] = []
    row_asked = threading.Event()
    slots_held = threading.Event()

    def refused_row(_session, *, file):
        written.append(Path(file.path))
        row_asked.set()
        slots_held.wait(timeout=5)
        raise DatabaseBusy("no database connection freed within POOL_TIMEOUT")

    monkeypatch.setattr(files, "_insert_file", refused_row)
    upload = asyncio.create_task(save_upload(_upload("notes.txt"), purpose="assistants", scope=_scope(ORG_A)))
    assert await asyncio.to_thread(row_asked.wait, 5)
    [path] = written
    loop = asyncio.get_running_loop()
    async with holding(db_session.settings.storage.efs_slots, LOCAL_SCOPE):
        slots_held.set()
        refused_at = loop.time()
        with pytest.raises(DatabaseBusy):
            await upload
        assert loop.time() - refused_at < 0.5
        assert path.is_file()
    await asyncio.wait_for(asyncio.gather(*files._upload_removals), timeout=5)

    assert not path.parent.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["../../../../etc/pwned", "/etc/cron.d/pwned", ".."])
async def test_upload_filename_cannot_escape_root(units_read_engine, tmp_path, name):
    # The upload's row is written in a database unit, on the app's engine.
    svc = _svc(units_read_engine, _scope(ORG_A))
    res = await save_upload(_upload(name), purpose="assistants", scope=_scope(ORG_A))
    stored = Path(svc._get_file_model(res.id).path).resolve()
    # org-first layout: bytes contained under <shared>/<org>/files
    assert (tmp_path / ORG_A / "files").resolve() in stored.parents
    assert stored.name in ("pwned", "upload")                # basename or fallback
    assert not (tmp_path / "etc").exists()


@pytest.mark.parametrize(
    ("name", "basename"),
    [
        (None, None), ("", None), (".", None), ("..", None), (" .. ", None), ("a/..", None),
        ("../../etc/pwned", "pwned"), ("/etc/cron.d/pwned", "pwned"), (" report.csv ", "report.csv"),
    ],
)
def test_an_untrusted_name_keeps_its_last_component_or_nothing(name, basename):
    from cowork.services.files import upload_basename

    assert upload_basename(name=name) == basename


async def test_a_cancel_while_the_uploads_row_commits_keeps_its_bytes(units_read_engine, monkeypatch):
    """A cancel lands while the row's unit runs, as at process exit for a
    channel turn's attachment. run_db lets the unit commit before the cancel
    propagates, so the bytes the row names must stay on disk."""
    import asyncio
    import threading
    import time

    from cowork.services import files as files_mod

    inside = threading.Event()
    real_insert = files_mod._insert_file

    def slow_insert(session, *, file):
        inside.set()
        time.sleep(0.3)
        return real_insert(session, file=file)

    monkeypatch.setattr(files_mod, "_insert_file", slow_insert)
    upload = asyncio.ensure_future(files_mod.store_file(
        scope=_scope(ORG_A), filename="a.txt", content_type="text/plain", source=io.BytesIO(b"hi"),
        purpose="assistants",
    ))
    deadline = time.monotonic() + 5
    while not inside.is_set():
        assert time.monotonic() < deadline, "the row's unit never ran"
        await asyncio.sleep(0.01)
    upload.cancel()
    with pytest.raises(asyncio.CancelledError):
        await upload

    with Session(units_read_engine) as session:
        (row,) = session.exec(select(File)).all()
    assert Path(row.path).read_bytes() == b"hi"


def test_delete_never_rmtrees_an_escaped_legacy_path(engine, tmp_path):
    # A legacy row whose stored path escaped the root must not let delete rmtree it.
    svc = _svc(engine, _scope(ORG_A))
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep.txt").write_text("x")
    f = File(filename="x", content_type="text/plain", size=1,
             purpose="assistants", path=str(victim / "x"))
    svc.session.add(f)
    svc.session.commit()
    svc.session.refresh(f)
    assert svc.delete_file(f.id) is True
    assert (victim / "keep.txt").exists()  # untouched


def test_delete_by_purpose_never_rmtrees_an_escaped_legacy_path(engine, tmp_path):
    # Same escape as delete_file, via the conversation/project cleanup path.
    from cowork.services.files import unlink_file_dirs
    svc = _svc(engine, _scope(ORG_A))
    victim = tmp_path / "victim2"
    victim.mkdir()
    (victim / "keep.txt").write_text("x")
    f = File(filename="x", content_type="text/plain", size=1,
             purpose="attachment:legacy", path=str(victim / "x"))
    svc.session.add(f)
    svc.session.commit()

    dirs = svc.delete_by_purpose("attachment:legacy")
    svc.session.commit()
    unlink_file_dirs(dirs)  # the caller unlinks after committing
    assert (victim / "keep.txt").exists()  # untouched


# ── org-first files layout ───────────────────────────────────────────────────

def test_files_land_in_separate_org_subtrees(engine, tmp_path):
    # Disk-level separation, not just row filtering.
    row_a = _mkfile(_svc(engine, _scope(ORG_A)))
    row_b = _mkfile(_svc(engine, _scope(ORG_B)))
    assert Path(row_a.path) == tmp_path / ORG_A / "files" / str(row_a.id) / "report.csv"
    assert Path(row_b.path) == tmp_path / ORG_B / "files" / str(row_b.id) / "report.csv"


def test_same_org_delete_removes_bytes(engine):
    # Write and delete must resolve the same root, or bytes silently orphan.
    svc = _svc(engine, _scope(ORG_A))
    row = _mkfile(svc)
    path = Path(row.path)
    assert path.exists()
    assert svc.delete_file(row.id) is True
    assert not path.parent.exists()


def test_local_mode_delete_removes_bytes(engine, tmp_path):
    svc = _svc(engine, LOCAL_SCOPE)
    row = _mkfile(svc)
    path = Path(row.path)
    assert (tmp_path / "files").resolve() in path.resolve().parents  # unkeyed base
    assert svc.delete_file(row.id) is True
    assert not path.parent.exists()


def test_delete_by_purpose_removes_bytes_under_current_root(engine):
    # Staged dirs must be the real on-disk dirs.
    from cowork.services.files import unlink_file_dirs
    svc = _svc(engine, _scope(ORG_A))
    purpose = attachment_purpose(str(uuid4()))
    rows = [_mkfile(svc, purpose=purpose) for _ in range(2)]
    paths = [Path(r.path) for r in rows]
    assert all(p.exists() for p in paths)

    dirs = svc.delete_by_purpose(purpose)
    svc.session.commit()
    unlink_file_dirs(dirs)
    assert all(not p.parent.exists() for p in paths)


def test_delete_unlinks_stored_dir_after_root_move(engine, tmp_path, monkeypatch):
    # If the root moves between write and delete, the stored dir must still go.
    svc = _svc(engine, _scope(ORG_A))
    row = _mkfile(svc)
    old_path = Path(row.path)
    assert old_path.exists()

    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path / "moved-root"))
    get_app_settings.cache_clear()
    try:
        assert svc.delete_file(row.id) is True
        assert not old_path.parent.exists(), "bytes at the old root must not orphan"
    finally:
        get_app_settings.cache_clear()


def test_delete_after_root_move_still_ignores_escaped_paths(engine, tmp_path, monkeypatch):
    # Stored dir only counts when its resolved parent is named <file.id>.
    svc = _svc(engine, _scope(ORG_A))
    victim = tmp_path / "victim-moved"
    victim.mkdir()
    (victim / "keep.txt").write_text("x")
    f = File(filename="x", content_type="text/plain", size=1,
             purpose="assistants", path=str(victim / "x"))
    svc.session.add(f)
    svc.session.commit()
    svc.session.refresh(f)

    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path / "moved-root2"))
    get_app_settings.cache_clear()
    try:
        assert svc.delete_file(f.id) is True
        assert (victim / "keep.txt").exists()  # untouched
    finally:
        get_app_settings.cache_clear()


# ── cloud attachment staging into the pod workspace ──────────────────────────

def test_stage_conversation_attachments_copies_into_workspace(engine, tmp_path):
    svc = _svc(engine, _scope(ORG_A))
    conv = str(uuid4())
    a = stored_file(scoped=svc.session, filename="shot.png", content_type="image/png",
                                   data=b"img", purpose=attachment_purpose(conv))
    b = stored_file(scoped=svc.session, filename="notes.txt", content_type="text/plain",
                                   data=b"hi", purpose=attachment_purpose(conv))
    proj = tmp_path / "proj"
    assert svc.stage_conversation_attachments(conv, proj) == 2
    base = proj / "conversations" / conv / "attachments"
    assert (base / str(a.id) / "shot.png").read_bytes() == b"img"
    assert (base / str(b.id) / "notes.txt").read_bytes() == b"hi"


def test_stage_is_idempotent_and_conversation_scoped(engine, tmp_path):
    svc = _svc(engine, _scope(ORG_A))
    conv, other = str(uuid4()), str(uuid4())
    stored_file(scoped=svc.session, filename="a.txt", content_type="text/plain",
                               data=b"x", purpose=attachment_purpose(conv))
    stored_file(scoped=svc.session, filename="b.txt", content_type="text/plain",
                               data=b"y", purpose=attachment_purpose(other))
    proj = tmp_path / "proj"
    assert svc.stage_conversation_attachments(conv, proj) == 1      # only this conv's
    assert svc.stage_conversation_attachments(conv, proj) == 1      # idempotent
    assert not (proj / "conversations" / other).exists()           # other conv untouched


def test_stage_project_instructions_copies_anton_md_into_workspace(tmp_path):
    from cowork.services.files import stage_project_instructions
    conv = str(uuid4())
    proj = tmp_path / "proj"
    (proj / ".anton").mkdir(parents=True)
    (proj / ".anton" / "anton.md").write_text("# Project rules\nBe concise.")

    assert stage_project_instructions(proj, conv) is True
    dest = proj / "conversations" / conv / ".anton" / "anton.md"
    assert dest.read_text() == "# Project rules\nBe concise."
    # idempotent: no error, still in place
    assert stage_project_instructions(proj, conv) is True
    assert dest.is_file()


def test_stage_project_instructions_noop_without_anton_md(tmp_path):
    from cowork.services.files import stage_project_instructions
    proj = tmp_path / "proj"
    proj.mkdir()
    assert stage_project_instructions(proj, str(uuid4())) is False


def test_clearing_staged_instructions_works_without_os_o_nofollow(tmp_path, monkeypatch):
    """Windows has no ``os.O_NOFOLLOW``; clearing a stale staged copy must not
    raise AttributeError there (ENG-2950)."""
    from cowork.services.files import stage_project_instructions
    conv = str(uuid4())
    proj = tmp_path / "proj"
    staged = proj / "conversations" / conv / ".anton" / "anton.md"
    staged.parent.mkdir(parents=True)
    staged.write_text("stale rules")
    monkeypatch.delattr("os.O_NOFOLLOW")

    assert stage_project_instructions(proj, conv) is False
    assert staged.read_bytes() == b""


def test_stage_prunes_a_deleted_attachment(engine, tmp_path):
    svc = _svc(engine, _scope(ORG_A))
    conv = str(uuid4())
    a = stored_file(scoped=svc.session, filename="keep.txt", content_type="text/plain",
                                   data=b"k", purpose=attachment_purpose(conv))
    b = stored_file(scoped=svc.session, filename="gone.txt", content_type="text/plain",
                                   data=b"g", purpose=attachment_purpose(conv))
    proj = tmp_path / "proj"
    assert svc.stage_conversation_attachments(conv, proj) == 2
    base = proj / "conversations" / conv / "attachments"
    assert (base / str(b.id)).is_dir()

    svc.delete_file(b.id)                       # user removes one attachment
    assert svc.stage_conversation_attachments(conv, proj) == 1
    assert (base / str(a.id)).is_dir()          # kept one remains
    assert not (base / str(b.id)).exists()      # deleted one pruned → agent stops seeing it


def test_stage_refuses_symlinked_attachments_dir(engine, tmp_path):
    # A prompt-injected pod mounts its conversation dir read-write, so it can
    # replace `attachments` with a symlink into another org's subtree. cowork-server
    # sees every org; a staging pass that followed the link would iterdir+rmtree
    # the victim's data. The staging path must never follow it.
    svc = _svc(engine, _scope(ORG_A))
    conv = str(uuid4())
    a = stored_file(scoped=svc.session, filename="keep.txt", content_type="text/plain",
                                   data=b"k", purpose=attachment_purpose(conv))

    # Stand-in for another org's tree, and the pod-planted symlink over `attachments`.
    victim = tmp_path / "other-org"
    (victim / "sub").mkdir(parents=True)
    (victim / "secret.txt").write_text("do not delete")
    (victim / "sub" / "data.txt").write_text("keep me")

    proj = tmp_path / "proj"
    conv_dir = proj / "conversations" / conv
    conv_dir.mkdir(parents=True)
    (conv_dir / "attachments").symlink_to(victim, target_is_directory=True)

    svc.stage_conversation_attachments(conv, proj)

    # The victim tree is untouched: nothing followed the link, nothing deleted.
    assert (victim / "secret.txt").read_text() == "do not delete"
    assert (victim / "sub" / "data.txt").read_text() == "keep me"
    assert {p.name for p in victim.iterdir()} == {"secret.txt", "sub"}
    # The planted link was replaced by a real dir the attachment staged into.
    attachments = conv_dir / "attachments"
    assert not attachments.is_symlink()
    assert (attachments / str(a.id) / "keep.txt").read_bytes() == b"k"


def test_stage_rejects_non_uuid_conversation_segment(engine, tmp_path):
    from cowork.services.files import stage_project_instructions
    svc = _svc(engine, _scope(ORG_A))
    assert svc.stage_conversation_attachments("../evil", tmp_path / "proj") == 0
    assert stage_project_instructions(tmp_path / "proj", "../evil") is False


def test_remove_conversation_workspace_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")   # cloud-only cleanup
    get_app_settings.cache_clear()
    from cowork.services.files import remove_conversation_workspace_dir
    conv = str(uuid4())
    proj = tmp_path / "proj"
    ws = proj / "conversations" / conv
    (ws / "attachments" / "x").mkdir(parents=True)
    (ws / ".anton").mkdir(parents=True)
    remove_conversation_workspace_dir(proj, conv)
    assert not ws.exists()
    remove_conversation_workspace_dir(proj, conv)   # idempotent, no error
    remove_conversation_workspace_dir(None, conv)   # no project → no-op


def test_remove_conversation_workspace_dir_is_noop_on_desktop(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    from cowork.services.files import remove_conversation_workspace_dir
    conv = str(uuid4())
    proj = tmp_path / "proj"
    ws = proj / "conversations" / conv
    (ws / "notes").mkdir(parents=True)               # a user's own dir, coincidental name
    remove_conversation_workspace_dir(proj, conv)
    assert ws.exists(), "desktop conversation delete must not rmtree a project subdir"


def test_remove_conversation_workspace_dir_refuses_a_symlinked_parent(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    from cowork.services.files import remove_conversation_workspace_dir

    conv = str(uuid4())
    proj = tmp_path / "proj"
    outside = tmp_path / "outside"
    victim = outside / conv
    proj.mkdir()
    victim.mkdir(parents=True)
    (victim / "keep.txt").write_text("keep", encoding="utf-8")
    (proj / "conversations").symlink_to(outside, target_is_directory=True)

    remove_conversation_workspace_dir(proj, conv)

    assert (victim / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_remove_conversation_workspace_dir_refuses_a_symlinked_project(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    from cowork.services.files import remove_conversation_workspace_dir

    conv = str(uuid4())
    real_project = tmp_path / "real-project"
    victim = real_project / "conversations" / conv
    victim.mkdir(parents=True)
    (victim / "keep.txt").write_text("keep", encoding="utf-8")
    project_link = tmp_path / "project-link"
    project_link.symlink_to(real_project, target_is_directory=True)

    remove_conversation_workspace_dir(project_link, conv)

    assert (victim / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_stage_instructions_restages_a_same_length_same_mtime_edit(tmp_path):
    """A typo-fix edit (same length, same mtime second) must still re-stage —
    the old size+mtime skip could serve stale instructions."""
    import os
    from cowork.services.files import stage_project_instructions
    conv = str(uuid4())
    proj = tmp_path / "proj"
    (proj / ".anton").mkdir(parents=True)
    src = proj / ".anton" / "anton.md"
    src.write_text("be terse")
    assert stage_project_instructions(proj, conv) is True
    dest = proj / "conversations" / conv / ".anton" / "anton.md"
    assert dest.read_text() == "be terse"

    # same-length edit, pinned to the same mtime as the staged copy
    fixed_mtime = dest.stat().st_mtime
    src.write_text("be funny")                       # same length (8), different content
    os.utime(src, (fixed_mtime, fixed_mtime))
    assert stage_project_instructions(proj, conv) is True
    assert dest.read_text() == "be funny"            # re-staged despite the tie


def test_stage_instructions_clears_removed_instructions_in_place(tmp_path):
    """Instructions removed at the project → the staged copy is emptied, but
    NEVER unlinked: the sandbox pod caches NFS handles for this file (gVisor
    gofer), and deleting the inode leaves the pod failing every stat with
    ESTALE until the pod is recycled (ENG-1817). Same inode before and after
    is the contract this test pins."""
    from cowork.services.files import stage_project_instructions
    conv = str(uuid4())
    proj = tmp_path / "proj"
    (proj / ".anton").mkdir(parents=True)
    src = proj / ".anton" / "anton.md"
    src.write_text("be terse")
    assert stage_project_instructions(proj, conv) is True
    dest = proj / "conversations" / conv / ".anton" / "anton.md"
    inode = dest.stat().st_ino

    src.unlink()  # user removes the project instructions
    assert stage_project_instructions(proj, conv) is False
    assert dest.is_file()                # still exists…
    assert dest.read_text() == ""        # …but the agent stops seeing them
    assert dest.stat().st_ino == inode   # same inode: cached pod handles stay valid


@pytest.mark.skipif(os.name == "nt", reason="cloud staging uses descriptor-relative opens")
def test_stage_instructions_clear_does_not_follow_a_symlink_planted_after_the_check(
    tmp_path, monkeypatch
):
    """Swap the file after the directory has been pinned, just before the clear."""
    import cowork.services.files as files_mod

    conv = str(uuid4())
    proj = tmp_path / "proj"
    victim = tmp_path / "victim.md"
    victim.write_text("another tenant's data")
    link = proj / "conversations" / conv / ".anton" / "anton.md"
    link.parent.mkdir(parents=True)
    link.write_text("old instructions")
    real_open = files_mod.dir_open

    def swap(parent, name, flags, mode=0o777):
        if parent.path == link.parent and name == link.name:
            link.unlink()
            link.symlink_to(victim)
        return real_open(parent, name, flags, mode)

    monkeypatch.setattr(files_mod, "dir_open", swap)
    assert files_mod.stage_project_instructions(proj, conv) is False
    assert link.is_symlink()
    assert victim.read_text() == "another tenant's data"


@pytest.mark.skipif(os.name == "nt", reason="mode recovery is for POSIX cloud workers")
@pytest.mark.parametrize("clear", [False, True])
def test_strict_instruction_staging_restores_access_before_refresh_or_clear(tmp_path, clear):
    from cowork.services.files import stage_project_instructions

    conv = str(uuid4())
    project = tmp_path / "project"
    source = project / ".anton" / "anton.md"
    source.parent.mkdir(parents=True)
    source.write_text("arranca means OLD COMMAND")
    assert stage_project_instructions(project, conv, strict=True)
    workspace = project / "conversations" / conv
    staged = workspace / ".anton" / "anton.md"
    inode = staged.stat().st_ino
    if clear:
        source.unlink()
    else:
        source.write_text("arranca means CAMPAIGN STARTED")
    staged.parent.chmod(0)
    workspace.chmod(0)
    try:
        assert stage_project_instructions(project, conv, strict=True) is (not clear)
        assert staged.read_bytes() == (b"" if clear else b"arranca means CAMPAIGN STARTED")
        assert staged.stat().st_ino == inode
        for folder in (workspace, staged.parent):
            assert folder.stat().st_mode & 0o700 == 0o700
    finally:
        workspace.chmod(0o700)
        staged.parent.chmod(0o700)


@pytest.mark.parametrize("clear", [False, True])
def test_failed_instruction_refresh_or_clear_raises_for_strict_callers(tmp_path, monkeypatch, clear):
    from cowork.services import files

    project, conv = tmp_path / "project", uuid4()
    source = project / ".anton" / "anton.md"
    source.parent.mkdir(parents=True)
    source.write_text("old command")
    assert files.stage_project_instructions(project, conv)
    staged = project / "conversations" / str(conv) / ".anton" / "anton.md"
    if clear:
        source.unlink()
    else:
        source.write_text("new command")

    def denied(fd, size):
        raise PermissionError("cannot clear stale content")

    monkeypatch.setattr(files.os, "ftruncate", denied)
    with pytest.raises(PermissionError, match="cannot clear stale content"):
        files.stage_project_instructions(project, conv, strict=True)
    assert files.stage_project_instructions(project, conv) is False
    assert staged.read_text() == "old command"


@pytest.mark.skipif(os.name == "nt", reason="cloud staging uses descriptor-relative opens")
@pytest.mark.parametrize("part", ["conversations", "workspace", ".anton", "anton.md", "hardlink"])
def test_strict_instruction_staging_refuses_redirected_destinations(tmp_path, part):
    from cowork.services.files import stage_project_instructions

    project, conv = tmp_path / "project", str(uuid4())
    source = project / ".anton" / "anton.md"
    source.parent.mkdir(parents=True)
    source.write_text("new instructions")
    segments = ("conversations", conv, ".anton", "anton.md")
    index = {"conversations": 0, "workspace": 1, ".anton": 2, "anton.md": 3, "hardlink": 3}[part]
    planted = project.joinpath(*segments[:index + 1])
    planted.parent.mkdir(parents=True, exist_ok=True)
    target = tmp_path / "unrelated"
    victim = target.joinpath(*segments[index + 1:])
    victim.parent.mkdir(parents=True, exist_ok=True)
    victim.write_bytes(b"private")
    if part == "hardlink":
        os.link(victim, planted)
    else:
        planted.symlink_to(target, target_is_directory=index < 3)
    with pytest.raises(OSError):
        stage_project_instructions(project, conv, strict=True)
    assert victim.read_bytes() == b"private"


def test_strict_instruction_staging_detects_incomplete_writes(tmp_path, monkeypatch):
    from cowork.services import files

    project, conv = tmp_path / "project", uuid4()
    source = project / ".anton" / "anton.md"
    source.parent.mkdir(parents=True)
    source.write_text("use the current command")
    real_write = files.write_all
    monkeypatch.setattr(files, "write_all", lambda fd, data: real_write(fd, b"x" * len(data)))
    with pytest.raises(OSError, match="instructions changed"):
        files.stage_project_instructions(project, conv, strict=True)


@pytest.mark.skipif(os.name == "nt", reason="cloud staging uses descriptor-relative opens")
def test_strict_instructions_refuse_a_replaced_workspace_folder(tmp_path, monkeypatch):
    from cowork.services import files

    project, conv = tmp_path / "project", uuid4()
    source = project / ".anton" / "anton.md"
    source.parent.mkdir(parents=True)
    source.write_text("new command")
    staged = project / "conversations" / str(conv) / ".anton"
    real_write = files.write_all

    def swap(fd, data):
        real_write(fd, data)
        staged.rename(staged.with_name("previous"))
        staged.mkdir()
        (staged / "anton.md").write_text("stale command")

    monkeypatch.setattr(files, "write_all", swap)
    with pytest.raises(OSError, match="staged instructions changed"):
        files.stage_project_instructions(project, conv, strict=True)


def test_stage_instructions_removal_does_not_rewrite_an_empty_copy(tmp_path):
    """The clear runs before every turn — an already-empty copy must be left
    untouched, not truncated again (mtime churn on every turn)."""
    from cowork.services.files import stage_project_instructions
    conv = str(uuid4())
    proj = tmp_path / "proj"
    dest = proj / "conversations" / conv / ".anton" / "anton.md"
    dest.parent.mkdir(parents=True)
    dest.write_text("")
    before = dest.stat().st_mtime_ns
    assert stage_project_instructions(proj, conv) is False
    assert dest.stat().st_mtime_ns == before


def test_same_org_users_cannot_see_each_others_files(engine):
    """Staging audit P0: files are personal (created_by) but list/get/delete
    filtered by org only, so coworkers saw/read/deleted each other's files."""
    alice = _svc(engine, _scope(ORG_A, "alice"))
    bob = _svc(engine, _scope(ORG_A, "bob"))
    a_file = _mkfile(alice)

    assert a_file.id not in {f.id for f in bob.list_files()}
    import pytest
    with pytest.raises(ValueError):
        bob.get_file(a_file.id)
    assert bob.delete_file(a_file.id) is False
    assert alice.get_file(a_file.id).id == str(a_file.id)  # still Alice's


# ── project-memory faults must not lie about the project ─────────────────────

ORG_MEMBER = "11111111-1111-4111-8111-111111111111"
ORG_PEER = "22222222-2222-4222-8222-222222222222"


@pytest.fixture()
def org_engine(tmp_path, monkeypatch):
    """Org mode against an isolated database and projects root."""
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    # Org mode roots every store at cowork_home(), so pin that too or these
    # tests write into the developer's real ~/.cowork.
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("COWORK_MEMORY_DIR", str(tmp_path / "memory"))
    get_app_settings.cache_clear()
    import cowork.models.message  # noqa: F401  mappers
    import cowork.models.message_event  # noqa: F401  mappers
    eng = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    SQLModel.metadata.create_all(eng)
    yield eng
    get_app_settings.cache_clear()


def _org_scoped(engine, user_id: str) -> ScopedSession:
    return ScopedSession(Session(engine), _scope(ORG_A, user_id))


def _org_principal(user_id: str) -> Principal:
    return Principal(user_id=user_id, org_id=ORG_A, email="member@example.com")


def _project_with_unreadable_rules(
    engine,
    make_unreadable: Callable[[Path], None],
) -> tuple[ScopedSession, Project]:
    """A project whose `rules.md` slot exists but cannot be read back."""
    from cowork.services.projects import ProjectService

    scoped = _org_scoped(engine, ORG_MEMBER)
    project = ProjectService(scoped).create_project("unreadable-memory")
    memory_dir = Path(project.path) / ".anton" / "memory"
    memory_dir.mkdir(parents=True)
    make_unreadable(memory_dir)
    return scoped, project


def test_undecodable_memory_slot_does_not_404_a_project_delete(org_engine):
    """The agent may leave non-UTF-8 bytes in a slot the delete inventory reads.

    That raised UnicodeDecodeError, which the endpoint's blanket ValueError
    handler answered as 404 "not found" for a project that plainly exists, and
    because the inventory runs on every attempt the project could never be
    deleted at all.
    """
    from cowork.api.v1.endpoints import projects as projects_endpoint
    from cowork.services.projects import ProjectService

    scoped, project = _project_with_unreadable_rules(
        org_engine,
        lambda memory: (memory / "rules.md").write_bytes(b"\xff\xfe not utf-8"),
    )
    project_id = project.id

    projects_endpoint._delete_project(
        scoped,
        project_id=project_id,
        principal=_org_principal(ORG_MEMBER),
    )

    with pytest.raises(ValueError, match="not found"):
        ProjectService(scoped).get_project(project_id)


def test_symlinked_memory_dir_does_not_500_a_project_delete(org_engine):
    """A link planted over `.anton/memory` makes the slot read raise OSError.

    That escaped both handlers as a 500 and left the project undeletable.
    """
    from cowork.api.v1.endpoints import projects as projects_endpoint
    from cowork.services.projects import ProjectService

    def plant_link(memory: Path) -> None:
        elsewhere = memory.parent / "elsewhere"
        elsewhere.mkdir()
        (elsewhere / "rules.md").write_text("someone else's rules")
        memory.rmdir()
        memory.symlink_to(elsewhere, target_is_directory=True)

    scoped, project = _project_with_unreadable_rules(org_engine, plant_link)
    project_id = project.id

    projects_endpoint._delete_project(
        scoped,
        project_id=project_id,
        principal=_org_principal(ORG_MEMBER),
    )

    with pytest.raises(ValueError, match="not found"):
        ProjectService(scoped).get_project(project_id)


# ── the instructions gate on the ordinary project-file routes ────────────────

def _instructions_project(engine) -> tuple[ScopedSession, Project]:
    """A project whose `.anton/anton.md` belongs to ORG_MEMBER."""
    from cowork.api.v1.endpoints import project_files
    from cowork.services.projects import ProjectService

    scoped = _org_scoped(engine, ORG_MEMBER)
    project = ProjectService(scoped).create_project("gated-instructions")
    project_files._write_project_file(
        scoped,
        project_name=project.name,
        path=project_files._validated_project_path(".anton/anton.md"),
        req=project_files._FileWriteRequest(content="the creator's rules"),
        principal=_org_principal(ORG_MEMBER),
    )
    return scoped, project


@pytest.mark.usefixtures("projects_shared_with_the_org")
@pytest.mark.parametrize("alias", [".anton/anton.md", ".anton\\anton.md", "link/anton.md"])
def test_peer_member_cannot_write_instructions_through_the_file_route(org_engine, alias):
    """Ordinary project files are member-wide; `.anton/anton.md` is not.

    Every spelling that RESOLVES to the instructions file has to reach the
    creator/admin gate, including a separator alias and a symlinked directory
    component, or the generic write route becomes a way around it.
    """
    from cowork.api.v1.endpoints import project_files
    from fastapi import HTTPException

    creator, project = _instructions_project(org_engine)
    # The peer views the project: an editor may change its instructions (ENG-5283).
    share_with_people(creator, project, {ORG_PEER: "viewer"})
    (Path(project.path) / "link").symlink_to(
        Path(project.path) / ".anton", target_is_directory=True
    )
    peer = _org_scoped(org_engine, ORG_PEER)
    path = project_files._validated_project_path(alias)

    with pytest.raises(HTTPException) as denied:
        project_files._write_project_file(
            peer,
            project_name=project.name,
            path=path,
            req=project_files._FileWriteRequest(content="peer takeover"),
            principal=_org_principal(ORG_PEER),
        )
    assert denied.value.status_code == 403

    with pytest.raises(HTTPException) as delete_denied:
        project_files._delete_project_file(
            peer,
            project_name=project.name,
            path=path,
            principal=_org_principal(ORG_PEER),
        )
    assert delete_denied.value.status_code == 403

    anton_md = Path(project.path) / ".anton" / "anton.md"
    assert anton_md.read_text() == "the creator's rules"


@pytest.mark.usefixtures("projects_shared_with_the_org")
@pytest.mark.asyncio
async def test_upload_route_cannot_reach_the_instructions_file(org_engine, monkeypatch):
    """The upload route writes project-root children only.

    A separator in the filename is stripped rather than honoured, so an upload
    named `.anton/anton.md` lands beside the instructions file, never on it.
    """
    from cowork.api.v1.endpoints import project_files

    _creator, project = _instructions_project(org_engine)
    peer = _org_scoped(org_engine, ORG_PEER)
    units_on_engine(monkeypatch, org_engine)

    result = await project_files.upload_project_files(
        project.name,
        peer.scope,
        files=[_upload(".anton/anton.md", b"peer takeover")],
    )

    # As the route sends it: a field left unset is left out.
    assert result.model_dump(exclude_unset=True)["results"] == [{"name": "anton.md", "ok": True, "size": 13}]
    anton_md = Path(project.path) / ".anton" / "anton.md"
    assert anton_md.read_text() == "the creator's rules"
    assert (Path(project.path) / "anton.md").read_bytes() == b"peer takeover"
