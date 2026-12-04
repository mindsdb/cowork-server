"""A conversation's next turn first commits what its staging folder still holds."""
from __future__ import annotations

import asyncio
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from anton.core.artifacts import staging_contract as sc

from cowork.db.scoped import TenantScope
from cowork.services import artifact_staging_retry as retry
from cowork.services import product_permissions, task_objects
from cowork.services.artifact_commit import StagingTurn, commit_staged
from cowork.services.artifact_ownership import record_artifact_owner
from cowork.services.artifact_staging_apply import PathLists
from cowork.services.artifact_staging_pending import claim_pending, record_pending, release_claim
from cowork.services.artifact_staging_retry import (
    StagingRemainderBusy,
    retry_staging_before_turn,
    staging_has_remainder,
)
from tests._staging import checkout, metadata, shared_artifact, shared_root, stage, staging_root
from tests.test_artifact_ownership import make_project, scoped

pytestmark = pytest.mark.usefixtures("cleanup_tmp_projects")


@pytest.fixture
def org_id() -> str:
    return str(uuid4())


@pytest.fixture
def user() -> str:
    return str(uuid4())


@pytest.fixture(autouse=True)
def controller_done(monkeypatch):
    """No turn of these conversations is running at the controller."""
    monkeypatch.setattr(retry, "controller_running", AsyncMock(return_value=False))


@pytest.fixture
def allowed(monkeypatch):
    check = AsyncMock(return_value=True)
    monkeypatch.setattr(product_permissions, "has_product_permission", check)
    return check


def _remainder(tmp_path, org_id, user):
    """A turn that failed to commit its edit of the user's artifact."""
    project = make_project(tmp_path, org_id)
    path = Path(project.path)
    shared = shared_artifact(path, "report", {"index.html": b"v1"})
    with scoped(org_id) as session:
        record_artifact_owner(session, project.id, "report", user, action="create")
        session.commit()
    conversation = uuid4()
    (checkout(path, conversation, "report") / "index.html").write_bytes(b"v2")
    with scoped(org_id, user) as session:
        record_pending(session, conversation_id=conversation, project_id=project.id, user_id=user)
        session.commit()
    turn = StagingTurn(
        scope=TenantScope(org_mode=True, org_id=org_id, user_id=user), conversation_id=conversation,
        project_id=str(project.id), project_path=path, artifacts_base=shared_root(path), user_id=user,
    )
    return turn, shared


def _claim(org_id, conversation) -> str | None:
    with scoped(org_id) as session:
        token = claim_pending(session, conversation_id=conversation, now=datetime.now(timezone.utc))
        session.commit()
    return token


async def test_the_remainder_is_saved_with_a_revision_and_staging_is_emptied(tmp_path, org_id, user, allowed, monkeypatch):
    async def no_cards(*args, **kwargs):
        raise AssertionError("a retry makes no cards")

    monkeypatch.setattr(task_objects, "publish_and_card_turn_artifacts", no_cards)
    turn, shared = _remainder(tmp_path, org_id, user)
    assert staging_has_remainder(turn.project_path, turn.conversation_id) is True

    await retry_staging_before_turn(turn)

    assert (shared / "index.html").read_bytes() == b"v2"
    manifest = json.loads((shared / ".revisions" / "manifest.json").read_text())
    assert manifest["revisions"][-1]["authorId"] == user
    assert "turnIndex" not in manifest["revisions"][-1]
    assert staging_has_remainder(turn.project_path, turn.conversation_id) is False
    assert _claim(org_id, turn.conversation_id) is None


async def test_a_new_artifact_saved_mid_turn_is_indexed_by_the_retry(tmp_path, org_id, user, allowed, monkeypatch):
    recorded = []
    monkeypatch.setattr(task_objects, "record_new_artifacts", lambda session, **kwargs: recorded.append(kwargs["slugs"]))
    turn, shared = _remainder(tmp_path, org_id, user)
    slug = "fresh-1a2b3c4d"
    stage(turn.project_path, turn.conversation_id, slug, {"index.html": b"new"},
          kind=sc.BASE_KIND_CREATE, meta=metadata(slug, conversation=str(turn.conversation_id)))
    # The failed turn already saved it mid-turn, then the server stopped.
    await commit_staged(turn, requests={slug: PathLists(changed=("index.html", "metadata.json"), deleted=())},
                        lock_wait_s=0)
    assert (shared_root(turn.project_path) / slug / "index.html").exists()

    await retry_staging_before_turn(turn)

    assert [slug] in recorded


async def test_a_user_who_lost_artifact_manage_has_the_remainder_dropped(tmp_path, org_id, user, monkeypatch, caplog):
    monkeypatch.setattr(product_permissions, "has_product_permission", AsyncMock(return_value=False))
    turn, shared = _remainder(tmp_path, org_id, user)

    with caplog.at_level(logging.WARNING):
        await retry_staging_before_turn(turn)

    assert (shared / "index.html").read_bytes() == b"v1"
    assert not staging_root(turn.project_path, turn.conversation_id).exists()
    assert [r.artifact_slugs for r in caplog.records if getattr(r, "event", None) == "artifact_staging_dropped"] == [
        ["report"]
    ]


async def test_a_remainder_another_replica_holds_refuses_the_turn_and_stays(tmp_path, org_id, user, allowed, monkeypatch):
    monkeypatch.setattr(retry, "CLAIM_WAIT_S", 0.2)
    monkeypatch.setattr(retry, "CLAIM_POLL_S", 0.05)
    turn, shared = _remainder(tmp_path, org_id, user)
    assert _claim(org_id, turn.conversation_id) is not None

    with pytest.raises(StagingRemainderBusy):
        await retry_staging_before_turn(turn)

    assert (staging_root(turn.project_path, turn.conversation_id) / "report").is_dir()
    assert (shared / "index.html").read_bytes() == b"v1"


async def test_a_remainder_whose_turn_the_controller_still_runs_waits(tmp_path, org_id, user, allowed, monkeypatch):
    monkeypatch.setattr(retry, "CLAIM_WAIT_S", 0.2)
    monkeypatch.setattr(retry, "CLAIM_POLL_S", 0.05)
    turn, shared = _remainder(tmp_path, org_id, user)
    with scoped(org_id, user) as session:
        record_pending(session, conversation_id=turn.conversation_id, project_id=turn.project_id, user_id=user,
                       correlation_id="corr-live")
        session.commit()
    asked = []

    async def running(correlation_id):
        asked.append(correlation_id)
        return True

    monkeypatch.setattr(retry, "controller_running", running)

    with pytest.raises(StagingRemainderBusy):
        await retry_staging_before_turn(turn)

    assert set(asked) == {"corr-live"}
    assert (shared / "index.html").read_bytes() == b"v1"
    assert _claim(org_id, turn.conversation_id) is not None


async def test_the_next_turn_waits_for_another_replicas_retry(tmp_path, org_id, user, allowed, monkeypatch):
    monkeypatch.setattr(retry, "CLAIM_POLL_S", 0.05)
    turn, shared = _remainder(tmp_path, org_id, user)
    token = _claim(org_id, turn.conversation_id)

    async def release_soon():
        await asyncio.sleep(0.2)
        with scoped(org_id) as session:
            release_claim(session, conversation_id=turn.conversation_id, token=token)
            session.commit()

    releasing = asyncio.create_task(release_soon())
    await retry_staging_before_turn(turn)
    await releasing

    assert (shared / "index.html").read_bytes() == b"v2"


async def test_a_retry_that_loses_its_claim_records_what_it_saved_but_removes_nothing(
    tmp_path, org_id, user, allowed, monkeypatch,
):
    turn, shared = _remainder(tmp_path, org_id, user)
    commit = retry.commit_turn_staging
    written, removed, dropped = [], [], []

    async def commit_then_lose(turn, **kwargs):
        outcome = await commit(turn, **kwargs)
        claim.lost = True
        return outcome

    async def fake_write(**kwargs):
        written.append(kwargs)

    monkeypatch.setattr(retry, "commit_turn_staging", commit_then_lose)
    monkeypatch.setattr(retry, "_write_turn_end", fake_write)
    monkeypatch.setattr(retry, "remove_staging", lambda *args: removed.append(args))
    monkeypatch.setattr(retry, "delete_pending", lambda session, **kwargs: dropped.append(kwargs))

    async with retry.claimed_remainder(turn, wait_s=0) as claim:
        with pytest.raises(StagingRemainderBusy):
            await retry.retry_staging(turn, claim=claim, delete_on_failure=True)

    assert len(written) == 1
    assert (shared / "index.html").read_bytes() == b"v2"
    # The commit itself dropped the slugs it saved; the retry removed nothing else.
    assert removed == [] and dropped == []


async def test_a_retry_whose_commit_emptied_staging_removes_nothing_after_it(
    tmp_path, org_id, user, allowed, monkeypatch,
):
    turn, shared = _remainder(tmp_path, org_id, user)
    removed = []

    async def no_write(**kwargs):
        pass

    monkeypatch.setattr(retry, "_write_turn_end", no_write)
    monkeypatch.setattr(retry, "remove_staging", lambda *args: removed.append(args))

    async with retry.claimed_remainder(turn, wait_s=0) as claim:
        result = await retry.retry_staging(turn, claim=claim, delete_on_failure=False)

    assert result.succeeded
    assert not staging_root(turn.project_path, turn.conversation_id).exists()
    assert removed == []


async def test_a_stop_during_the_retry_still_records_it_and_frees_the_row(tmp_path, org_id, user, allowed, monkeypatch):
    turn, shared = _remainder(tmp_path, org_id, user)
    written = []
    writing = asyncio.Event()

    async def slow_write(**kwargs):
        writing.set()
        await asyncio.sleep(0.1)
        written.append(kwargs)

    monkeypatch.setattr(retry, "_write_turn_end", slow_write)
    running = asyncio.ensure_future(retry_staging_before_turn(turn))
    await writing.wait()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    assert len(written) == 1
    # The retry finished: the row is gone, so there is nothing left to claim.
    assert _claim(org_id, turn.conversation_id) is None


async def test_a_stop_while_asking_the_controller_frees_the_row(tmp_path, org_id, user, monkeypatch):
    turn, shared = _remainder(tmp_path, org_id, user)
    asking = asyncio.Event()

    async def slow_running(correlation_id):
        asking.set()
        await asyncio.sleep(10)
        return False

    monkeypatch.setattr(retry, "controller_running", slow_running)

    async def hold():
        async with retry.claimed_remainder(turn, wait_s=0):
            pytest.fail("the claim must not be taken")

    holding = asyncio.ensure_future(hold())
    await asyncio.wait_for(asking.wait(), 5)
    holding.cancel()
    with pytest.raises(asyncio.CancelledError):
        await holding

    assert _claim(org_id, turn.conversation_id) is not None


async def test_an_error_inside_the_retry_frees_the_row(tmp_path, org_id, user, monkeypatch):
    monkeypatch.setattr(product_permissions, "has_product_permission",
                        AsyncMock(side_effect=product_permissions.ProductPermissionUnavailable()))
    turn, shared = _remainder(tmp_path, org_id, user)

    with pytest.raises(product_permissions.ProductPermissionUnavailable):
        await retry_staging_before_turn(turn)

    assert _claim(org_id, turn.conversation_id) is not None


async def test_a_slug_that_fails_again_is_dropped_and_logged(tmp_path, org_id, user, allowed, monkeypatch, caplog):
    from cowork.services.artifact_commit import SlugCommit
    from cowork.services.artifact_staging_turn_end import StagingOutcome

    async def failing(turn, **kwargs):
        return StagingOutcome(results=(SlugCommit("report", "failed"),))

    monkeypatch.setattr(retry, "commit_turn_staging", failing)
    turn, shared = _remainder(tmp_path, org_id, user)

    with caplog.at_level(logging.ERROR):
        await retry_staging_before_turn(turn)

    assert not staging_root(turn.project_path, turn.conversation_id).exists()
    assert [r.artifact_slugs for r in caplog.records if getattr(r, "event", None) == "artifact_commit_lost"] == [
        ["report"]
    ]


async def test_an_unavailable_commit_before_a_turn_drops_the_remainder_and_names_its_slugs(
    tmp_path, org_id, user, allowed, monkeypatch, caplog,
):
    from cowork.services.artifact_staging_turn_end import StagingOutcome

    async def unavailable(turn, **kwargs):
        return StagingOutcome(results=(), unavailable=True)

    monkeypatch.setattr(retry, "commit_turn_staging", unavailable)
    turn, shared = _remainder(tmp_path, org_id, user)

    with caplog.at_level(logging.ERROR):
        await retry_staging_before_turn(turn)

    assert (shared / "index.html").read_bytes() == b"v1"
    assert not staging_root(turn.project_path, turn.conversation_id).exists()
    assert _claim(org_id, turn.conversation_id) is None
    assert [r.artifact_slugs for r in caplog.records if getattr(r, "event", None) == "artifact_commit_lost"] == [
        ["report"]
    ]
