"""The end of a staging turn: commit everything, clean up what is done, keep what failed."""
from __future__ import annotations

import asyncio
import errno
import os
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import fakeredis.aioredis
import pytest
from anton.core.artifacts import staging_contract as sc

from cowork.db.scoped import TenantScope
from cowork.services import artifact_staging_turn_end as turn_end
from cowork.services.artifact_commit import SlugCommit, StagingTurn
from cowork.services.artifact_ownership import record_artifact_owner
from cowork.services.artifact_staging_pending import claim_pending, record_pending
from cowork.services.artifact_staging_turn_end import commit_turn_staging, controller_stopped
from cowork.turnqueue.redis_client import cancel_flag_key
from tests._staging import checkout, shared_artifact, shared_root, staging_root
from tests.test_artifact_ownership import make_project, scoped

pytestmark = pytest.mark.usefixtures("cleanup_tmp_projects")


@pytest.fixture
def org_id() -> str:
    return str(uuid4())


@pytest.fixture
def user() -> str:
    return str(uuid4())


def _staged_turn(tmp_path, org_id, user, *, owner=None, edit=b"v2"):
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    shared = shared_artifact(path, "report", {"index.html": b"v1"})
    with scoped(org_id) as session:
        record_artifact_owner(session, project.id, "report", owner or user, action="create")
        session.commit()
    conversation = uuid4()
    staged = checkout(path, conversation, "report")
    if edit is not None:
        (staged / "index.html").write_bytes(edit)
    with scoped(org_id, user) as session:
        record_pending(session, conversation_id=conversation, project_id=project.id, user_id=user)
        session.commit()
    turn = StagingTurn(
        scope=TenantScope(org_mode=True, org_id=org_id, user_id=user), conversation_id=conversation,
        project_id=str(project.id), project_path=path, artifacts_base=shared_root(path), user_id=user,
    )
    return turn, shared


def _row_left(org_id, conversation) -> bool:
    with scoped(org_id) as session:
        return claim_pending(session, conversation_id=conversation, now=datetime.now(timezone.utc)) is not None


async def test_a_saved_turn_leaves_no_staging_and_no_row(tmp_path, org_id, user):
    turn, shared = _staged_turn(tmp_path, org_id, user)

    outcome = await commit_turn_staging(turn)

    assert outcome.kept == {"report"} and outcome.reported == () and outcome.emptied
    assert outcome.content_edits == {"report": True}
    assert (shared / "index.html").read_bytes() == b"v2"
    assert not staging_root(turn.project_path, turn.conversation_id).exists()
    assert _row_left(org_id, turn.conversation_id) is False


async def test_a_checkout_without_an_edit_is_no_content_change(tmp_path, org_id, user):
    turn, shared = _staged_turn(tmp_path, org_id, user, edit=None)

    outcome = await commit_turn_staging(turn)

    assert outcome.content_edits == {"report": False}


async def test_an_edit_with_its_old_time_restored_is_a_content_change(tmp_path, org_id, user):
    turn, shared = _staged_turn(tmp_path, org_id, user, edit=None)
    page = staging_root(turn.project_path, turn.conversation_id) / "report" / "index.html"
    old = page.stat()
    page.write_bytes(b"v9")
    os.utime(page, ns=(old.st_atime_ns, old.st_mtime_ns))

    outcome = await commit_turn_staging(turn)

    assert outcome.content_edits == {"report": True}
    assert (shared / "index.html").read_bytes() == b"v9"


async def test_a_refused_slug_is_cleaned_up_and_reported(tmp_path, org_id, user):
    turn, shared = _staged_turn(tmp_path, org_id, user, owner=str(uuid4()))

    outcome = await commit_turn_staging(turn)

    assert [r.reason for r in outcome.reported] == ["not_owner"]
    assert (shared / "index.html").read_bytes() == b"v1"
    assert not staging_root(turn.project_path, turn.conversation_id).exists()


async def test_a_link_in_place_of_the_base_folder_is_removed_not_followed(tmp_path, org_id, user):
    turn, shared = _staged_turn(tmp_path, org_id, user)
    root = staging_root(turn.project_path, turn.conversation_id)
    elsewhere = tmp_path / "elsewhere"
    os.rename(root / sc.BASE_DIRNAME, elsewhere)
    (root / sc.BASE_DIRNAME).symlink_to(elsewhere)

    outcome = await commit_turn_staging(turn)

    assert [r.reason for r in outcome.reported] == ["invalid_staging"]
    assert (elsewhere / "report.json").exists()
    assert not root.exists()


async def test_a_failed_slug_is_tried_twice_then_kept_with_its_row(tmp_path, org_id, user, monkeypatch):
    turn, shared = _staged_turn(tmp_path, org_id, user)
    calls = []

    async def failing(turn, **kwargs):
        calls.append(kwargs.get("requests"))
        return [SlugCommit("report", "failed", name="Report")]

    monkeypatch.setattr(turn_end, "commit_staged", failing)
    outcome = await commit_turn_staging(turn)

    assert calls == [None, {"report": None}]
    assert [r.slug for r in outcome.failed] == ["report"] and not outcome.emptied
    assert (staging_root(turn.project_path, turn.conversation_id) / "report").is_dir()
    assert _row_left(org_id, turn.conversation_id) is True


async def test_an_unreadable_second_try_keeps_the_first_results(tmp_path, org_id, user, monkeypatch):
    turn, shared = _staged_turn(tmp_path, org_id, user)
    calls = []

    async def first_then_unavailable(turn, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise turn_end.CommitUnavailable("FilesystemBusy")
        return [SlugCommit("report", "failed", name="Report"), SlugCommit("other", "refused", reason="deleted")]

    monkeypatch.setattr(turn_end, "commit_staged", first_then_unavailable)
    outcome = await commit_turn_staging(turn)

    assert [(r.slug, r.status) for r in outcome.results] == [("report", "failed"), ("other", "refused")]


async def test_an_unreadable_staging_keeps_everything(tmp_path, org_id, user, monkeypatch):
    turn, shared = _staged_turn(tmp_path, org_id, user)

    async def unavailable(turn, **kwargs):
        raise turn_end.CommitUnavailable("FilesystemBusy")

    monkeypatch.setattr(turn_end, "commit_staged", unavailable)
    outcome = await commit_turn_staging(turn)

    assert outcome.unavailable is True
    assert (staging_root(turn.project_path, turn.conversation_id) / "report").is_dir()


@pytest.fixture
def redis(monkeypatch):
    fake = fakeredis.aioredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(turn_end, "get_redis", lambda: fake)
    requested = []

    async def fake_stop(correlation_id, **kwargs):
        requested.append(correlation_id)
        await fake.set(cancel_flag_key(correlation_id), "1")

    monkeypatch.setattr(turn_end, "stop_controller_turn", fake_stop)
    fake.requested = requested
    return fake


async def _clear_soon(redis, correlation_id, delay=0.1):
    await asyncio.sleep(delay)
    await redis.delete(cancel_flag_key(correlation_id))


async def test_a_turn_that_never_saw_a_cancel_request_confirms_nothing(redis):
    assert await controller_stopped("c1", flag_seen=False, request=False, wait_s=0.2, poll_s=0.05) is False


async def test_a_flag_that_stays_is_no_confirmation(redis):
    await redis.set(cancel_flag_key("c2"), "1")

    assert await controller_stopped("c2", flag_seen=True, request=False, wait_s=0.2, poll_s=0.05) is False


async def test_the_controller_confirms_a_seen_stop_by_clearing_the_flag(redis):
    await redis.set(cancel_flag_key("c3"), "1")
    clearing = asyncio.create_task(_clear_soon(redis, "c3"))

    assert await controller_stopped("c3", flag_seen=False, request=False, wait_s=2, poll_s=0.05) is True
    await clearing


async def test_a_flag_the_controller_cleared_while_the_turn_end_waited_is_a_confirmation(redis):
    # The turn saw the flag at its Stop; the controller deleted the pod and
    # cleared the flag while the turn end waited for its host tool calls.
    assert await controller_stopped("c6", flag_seen=True, request=True, wait_s=0.2, poll_s=0.05) is True
    assert redis.requested == []


async def test_a_turn_ended_without_a_stop_asks_for_one_and_waits(redis):
    assert await controller_stopped("c4", flag_seen=False, request=True, wait_s=0.2, poll_s=0.05) is False
    assert redis.requested == ["c4"]

    clearing = asyncio.create_task(_clear_soon(redis, "c5", delay=0.15))
    assert await controller_stopped("c5", flag_seen=False, request=True, wait_s=2, poll_s=0.05) is True
    await clearing


async def test_an_unexpected_error_leaves_the_staging_for_a_retry(tmp_path, org_id, user, monkeypatch):
    turn, shared = _staged_turn(tmp_path, org_id, user)

    async def broken(turn, **kwargs):
        raise ValueError("a staging folder nobody expected")

    monkeypatch.setattr(turn_end, "commit_staged", broken)
    outcome = await commit_turn_staging(turn)

    assert outcome.unavailable is True
    assert (staging_root(turn.project_path, turn.conversation_id) / "report").is_dir()


async def test_the_turn_end_waits_for_a_mid_turn_commit_still_running(tmp_path, org_id, user):
    import threading

    from cowork.services.artifact_commit_locks import held_slug

    turn, shared = _staged_turn(tmp_path, org_id, user)
    released = threading.Event()

    def mid_turn_commit():
        with held_slug(turn.conversation_id, "report", wait_s=0):
            released.wait(5)

    running = threading.Thread(target=mid_turn_commit)
    running.start()
    loop = asyncio.get_running_loop()
    loop.call_later(0.3, released.set)

    outcome = await commit_turn_staging(turn)
    running.join(5)

    assert outcome.kept == {"report"}
    assert (shared / "index.html").read_bytes() == b"v2"


async def test_a_transient_survey_error_keeps_the_staged_copy_for_the_second_try(tmp_path, org_id, user, monkeypatch):
    from cowork.services import artifact_commit

    turn, shared = _staged_turn(tmp_path, org_id, user)
    read_base = artifact_commit.read_base
    calls = []

    def flaky(staging, slug):
        calls.append(slug)
        if len(calls) == 1:
            raise OSError(errno.EIO, "Input/output error")
        return read_base(staging, slug)

    monkeypatch.setattr(artifact_commit, "read_base", flaky)
    outcome = await commit_turn_staging(turn)

    assert outcome.kept == {"report"}
    assert (shared / "index.html").read_bytes() == b"v2"


async def test_an_unreadable_marker_keeps_the_staging_folder(tmp_path, org_id, user):
    turn, shared = _staged_turn(tmp_path, org_id, user)
    root = staging_root(turn.project_path, turn.conversation_id)
    marker = root / sc.MANIFEST_DIRNAME / "report"
    marker.chmod(0)
    try:
        outcome = await commit_turn_staging(turn)
    finally:
        marker.chmod(0o644)

    assert [r.status for r in outcome.results] == ["failed"] and not outcome.emptied
    assert (root / "report" / "index.html").read_bytes() == b"v2"
    assert (shared / "index.html").read_bytes() == b"v1"
