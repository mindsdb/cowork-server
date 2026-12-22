"""A writer's live permission and Git checkout survive until the window confirms their current state."""

import asyncio
import threading
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.coding.contracts import SessionStatus
from cowork.coding.project_models import RepositoryResource
from cowork.factory import branch_worktrees, engine_branch_use, token_routes, work_item_cleanup_stops, work_item_lifecycle
from cowork.factory.engine_branch_use import engine_workspace_use
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.lifecycle_wake import cleanup_wake
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.contract import LAUNCH_SEQ_HEADER, STOP_NOW_PATH, STOP_OBSERVATION_PATH, STOP_READY_PATH, WRAP_UP_TEXT
from cowork.factory.models import FactoryBranchWorktree, FactorySessionRow, FactoryWorkItemRow
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.factory.work_item_close_ends import CLOSE_UNDO_GRACE
from cowork.factory.work_item_lifecycle import _pending
from cowork.factory.work_items import get_work_item
from tests.factory import test_engine_launch, test_start_box
from tests.factory.test_ask_broker import Hold
from tests.factory.test_handoff_answers import (
    _branch_start, _gate, _launch_writer, _only_card, _release, _set_state, _start_item,
)
from tests.factory.test_handoff_engine_roles import ENGINE, _go
from tests.factory.test_launch_go import DESKTOP, OWNER
from tests.factory.test_start_box import START
from tests.factory.test_worktrees import worktree_list
from tests.factory.test_session_end import Store, ask_row, open_ask
from tests.factory.test_work_item_branch import Repository, git
from tests.factory.test_wrap_up import _card, _end, _turn
from tests.support.coding.service_fakes import wait_for_status


api = test_start_box.api
body = test_start_box.body
local_engine = test_engine_launch.local_engine


async def test_confirm_then_release_rechecks_the_writers_last_edit(
    api, body, factory_home, factory_work_item_project, tmp_path, add_work_item_project_resources,
):
    repo = Repository(tmp_path, "sync")
    add_work_item_project_resources(RepositoryResource(
        id="sync", name="sync", source_url="https://github.com/example/sync",
        local_path=str(repo.checkout), default_branch="staging",
    ))
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        branch = "factory-retry"
        started = await _branch_start(client, card, pick=test_start_box.PICK, name=branch)
        assert started.status_code == 200, started.text
        session_id = await _launch_writer(client, card)
        checkout, = (Path(entry["worktree"]) for entry in worktree_list(repo.checkout)
                     if entry.get("branch") == "refs/heads/" + branch)
        scratch = checkout / "scratch.txt"
        scratch.write_text("first edit")
        store = Store(factory_home.db_uri, factory_work_item_project, item_id)
        permission = open_ask(store, session_id, "permission")
        hold = Hold()
        get_ask_broker(db_uri=store.db_uri).attach_hold(permission, hold)

        url = f"/api/v1/factory/work-items/{item_id}/done"
        preview = await client.post(url, headers=START, json={})
        assert preview.status_code == 200, preview.text
        check = preview.json()
        assert permission in {ask["ask_id"] for ask in check["open_asks"]}
        assert [entry["path"] for entry in check["uncommitted_files"]] == [scratch.name]
        assert check["needs_confirm"] and check["confirmation_token"]
        assert hold.releases == 0 and ask_row(store, permission).state == "open"
        assert scratch.read_text() == "first edit"
        scope = {"db_uri": store.db_uri, "owner_user_id": OWNER, "work_item_id": item_id}
        assert get_work_item(**scope).state == "in_progress"

        confirm = {"confirm": True, "confirmation_token": check["confirmation_token"]}
        committed = await client.post(url, headers=START, json=confirm)
        assert committed.json()["closed"] and get_work_item(**scope).state == "done"
        assert hold.releases == 1 and hold.deliveries == []
        assert ask_row(store, permission).state == "withdrawn"
        assert scratch.read_text() == "first edit"

        scratch.write_text("last edit before release")
        await _release(client, session_id)
        _pending(store.db_uri, at=datetime.now(UTC) + CLOSE_UNDO_GRACE)
        assert get_work_item(**scope).pending_close == "cleanup"
        assert scratch.read_text() == "last edit before release"

        retry = await client.post(url, headers=START, json={})
        fresh = retry.json()
        assert fresh["needs_confirm"] and fresh["confirmation_token"] != check["confirmation_token"]
        assert fresh["open_asks"] == [] and fresh["running_agents"] == []
        assert [entry["path"] for entry in fresh["uncommitted_files"]] == [scratch.name]
        settled = await client.post(url, headers=START, json={
            "confirm": True, "confirmation_token": fresh["confirmation_token"],
        })
        assert settled.json()["closed"] and get_work_item(**scope).pending_close is None
        # A confirm of the changed folder shows no Undo toast, so the folder is due at the next pass.
        _pending(store.db_uri, at=datetime.now(UTC))
        assert not checkout.exists() and not git(repo.checkout, "branch", "--list", branch)
        assert (repo.checkout / "notes.txt").read_text() == "the user's own edit\n"


async def test_conditional_release_refuses_stale_or_tenant_scoped_registration_before_store_access(
    api, factory_home, tmp_path, monkeypatch,
):
    foreign_db = tmp_path / "stale-store.sqlite"
    body = {"session_id": "writer", "closed_work_item_id": str(uuid4()), "stopped_since": datetime.now(UTC).isoformat()}
    def unexpected(*args, **kwargs):
        pytest.fail("an inactive store opened a database or shared lock")

    monkeypatch.setattr(work_item_cleanup_stops, "read_transaction", unexpected)
    monkeypatch.setattr(work_item_cleanup_stops, "write_transaction", unexpected)
    monkeypatch.setattr(work_item_cleanup_stops, "work_item_lock", unexpected)
    monkeypatch.setattr(branch_worktrees, "branch_operation_lock", unexpected)
    async with api as client:
        overrides = client._transport.app.dependency_overrides
        monkeypatch.setitem(overrides, token_routes._registration_store, lambda: f"sqlite:///{foreign_db}")
        path = "/api/v1/factory/worktrees/release"
        headers = {**START, LAUNCH_SEQ_HEADER: "1"}
        assert (await client.post(path, headers=headers, json=body)).status_code == 409
        assert not foreign_db.exists()

        monkeypatch.setitem(overrides, token_routes._registration_store, lambda: factory_home.db_uri)
        monkeypatch.setattr(work_item_cleanup_stops, "tenant_scope_required", lambda: True)
        assert (await client.post(path, headers=headers, json=body)).status_code == 409


@asynccontextmanager
async def cleanup_worker(uri, monkeypatch):
    """Wait for the real cleanup worker to finish its startup scan and then for a release to wake it. Its clock runs
    one Undo toast ahead, so a close's folders are due at its first pass after the close."""
    loop = asyncio.get_running_loop()
    swept = asyncio.Event()
    def observe(db_uri, *, at):
        due = _pending(db_uri, at=at + CLOSE_UNDO_GRACE)
        loop.call_soon_threadsafe(swept.set)
        return due
    with monkeypatch.context() as patch:
        patch.setattr(work_item_lifecycle, "_pending", observe)
        worker = asyncio.create_task(work_item_lifecycle.follow_pending_cleanup(db_uri=uri))
        try:
            await asyncio.wait_for(swept.wait(), timeout=15)
            swept.clear()
            yield swept
        finally:
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)


async def reopen_while_release_waits(client, root, url, headers, body, monkeypatch):
    """Race the two actual HTTP routes after release authorized the stopped writer and before it locks."""
    waiting = threading.Event()
    proceed = threading.Event()
    lock = work_item_cleanup_stops.work_item_lock

    @contextmanager
    def wait_for_reopen(key):
        assert key == body["closed_work_item_id"]
        waiting.set()
        assert proceed.wait(15)
        with lock(key):
            yield

    with monkeypatch.context() as patch:
        patch.setattr(work_item_cleanup_stops, "work_item_lock", wait_for_reopen)
        release = asyncio.create_task(client.post(url, headers=headers, json=body))
        try:
            assert await asyncio.to_thread(waiting.wait, 15)
            assert (await client.post(root + "/reopen", headers=START, json={})).status_code == 200
        finally:
            proceed.set()
        return await release


@pytest.mark.parametrize("finish", ["unchanged", "edited", "keep", "reopened", "resumed", "switched", "reconfirm_before_stop"])
async def test_closed_writer_stays_held_until_its_acknowledged_stop(
    api, body, factory_home, factory_work_item_project, tmp_path, add_work_item_project_resources, monkeypatch, finish,
):
    repo = Repository(tmp_path, "writer")
    branch = "factory-writer"
    add_work_item_project_resources(RepositoryResource(
        id="writer", name="writer", source_url="https://github.com/example/writer",
        local_path=str(repo.checkout), default_branch="staging",
    ))
    uri = factory_home.db_uri
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        started = await _branch_start(client, card, pick=test_start_box.PICK, name=branch)
        assert started.status_code == 200, started.text
        sid = await _launch_writer(client, card)
        checkout, = (Path(entry["worktree"]) for entry in worktree_list(repo.checkout)
                     if entry.get("branch") == "refs/heads/" + branch)
        scratch = checkout / "scratch.txt"
        scratch.write_text("confirmed")
        scope = dict(user_id=OWNER, project_id=factory_work_item_project, work_item_id=item_id,
                     session_id=sid, harness="claude_code")
        _turn(uri, scope, 1)
        root = f"/api/v1/factory/work-items/{item_id}"
        check = (await client.post(root + "/done", headers=START, json={})).json()
        launch = next(a["launch_seq"] for a in check["running_agents"] if a["session_id"] == sid)
        saved = await client.post(root + "/done", headers=START, json={
            "confirm": True, "confirmation_token": check["confirmation_token"],
        })
        assert saved.json()["closed"]
        if finish == "reconfirm_before_stop":
            # Another folder's post-commit inventory requires a fresh grant before this held one may release.
            with write_transaction(db_uri=uri) as db:
                db.get(FactoryWorkItemRow, item_id).pending_close = "cleanup"
        stop = {"session_id": sid, "how": "wrap_up"}
        desktop = {**DESKTOP, LAUNCH_SEQ_HEADER: str(launch)}
        window = {**START, LAUNCH_SEQ_HEADER: str(launch)}
        if finish != "keep":
            stop["close_work_item_id"] = item_id
            assert (await client.post(STOP_NOW_PATH, headers=DESKTOP, json=stop)).status_code == 428
            assert (await client.post(STOP_NOW_PATH, headers=desktop, json={**stop, "close_work_item_id": str(uuid4())})).status_code == 409
        reply = await client.post(STOP_NOW_PATH, headers=desktop, json=stop)
        assert reply.status_code == 200, reply.text
        assert reply.json()["pending"] and "cleanup_holders" not in reply.json()
        _end(uri, scope, 1)
        ready = (await client.post(STOP_READY_PATH, headers=DESKTOP)).json()
        command, = ready["commands"]
        for outcome in ("authorized", "dispatched"):
            observed = await client.post(STOP_OBSERVATION_PATH, headers=DESKTOP, json={
                "session_id": sid, "attempt_id": command["attempt_id"], "outcome": outcome, "at": datetime.now(UTC).isoformat(),
            })
            assert observed.status_code == 204, observed.text
        _turn(uri, scope, 2, opened_by="wrap_up", prompt=WRAP_UP_TEXT)
        writing = (await client.post(STOP_READY_PATH, headers=DESKTOP)).json()
        if finish != "keep":
            assert writing["pending"] and "cleanup_holders" not in writing
        _card(uri, scope)
        _end(uri, scope, 2)
        stopped = (await client.post(STOP_READY_PATH, headers=DESKTOP)).json()
        assert scratch.read_text() == "confirmed"
        with read_transaction(db_uri=uri) as db:
            record = db.get(FactorySessionRow, sid)
            assert record.projection["line_code"] == "stopped_wrote_note"
            since = record.projection["state_since"]
        release = {"session_id": sid, "closed_work_item_id": item_id, "stopped_since": since}
        release_url = "/api/v1/factory/worktrees/release"
        if finish == "keep":
            assert "cleanup_holders" not in stopped
            assert (await client.post(release_url, headers=window, json=release)).status_code == 409
            assert scratch.exists()
            return
        if finish == "reconfirm_before_stop":
            assert "cleanup_holders" not in stopped and stopped["pending"]
            warning = (await client.post(root + "/done", headers=START)).json()
            accepted = await client.post(root + "/done", headers=START, json={
                "confirm": True, "confirmation_token": warning["confirmation_token"],
            })
            assert accepted.json()["kind"] == "cleanup"
            stopped = (await client.post(STOP_READY_PATH, headers=DESKTOP)).json()
        holder, = stopped["cleanup_holders"]
        assert holder == {"work_item_id": item_id, "session_id": sid, "launch_seq": launch,
                          "harness": "claude_code", "stopped_since": since}
        # The poll goes on for the end the close owes the writer (work_item_close_ends).
        assert stopped["pending"]
        if finish == "unchanged":
            # Equal URIs can come from different sources. Only the configured store may enter
            # the shared branch registry, even when registration names exactly that same store.
            registered = uri.encode().decode()
            seen_stores = []
            branch_lock = branch_worktrees.branch_operation_lock
            def check_registry_input(*, db_uri, work_item_id):
                assert db_uri == uri and db_uri is not registered
                seen_stores.append(db_uri)
                return branch_lock(db_uri=db_uri, work_item_id=work_item_id)
            monkeypatch.setitem(client._transport.app.dependency_overrides, token_routes._registration_store, lambda: registered)
            monkeypatch.setattr(branch_worktrees, "branch_operation_lock", check_registry_input)
            for invalid in ({"stopped_since": None}, {"closed_work_item_id": None},
                            {"closed_work_item_id": None, "stopped_since": None}, {"closed_work_item_id": item_id}):
                assert (await client.post(release_url, headers=window, json={"session_id": sid, **invalid})).status_code == 422
            assert scratch.exists()
        with monkeypatch.context() as unauthorized:
            def unexpected(*args, **kwargs):
                pytest.fail("an unverified release entered a shared item lock")
            unauthorized.setattr(work_item_cleanup_stops, "work_item_lock", unexpected)
            unauthorized.setattr(branch_worktrees, "branch_operation_lock", unexpected)
            assert (await client.post(release_url, headers=START, json=release)).status_code == 428
            assert (await client.post(release_url, headers={**window, LAUNCH_SEQ_HEADER: str(launch + 1)}, json=release)).status_code == 412
            assert (await client.post(release_url, headers=window, json={**release, "stopped_since": datetime.now(UTC).isoformat()})).status_code == 409
            if finish == "unchanged":
                for missing in ("unknown", str(uuid4())):
                    assert (await client.post(release_url, headers=window, json={**release, "closed_work_item_id": missing})).status_code == 409
                unauthorized.setenv(FACTORY_OWNER_USER_ID_VAR, "another-owner")
                assert (await client.post(release_url, headers=window, json=release)).status_code == 409
        if finish == "edited":
            scratch.write_text("new work")
        if finish in {"reopened", "resumed", "switched"}:
            if finish == "reopened":
                response = await reopen_while_release_waits(client, root, release_url, window, release, monkeypatch)
            elif finish == "switched":
                # Signing out while waiting on the item lock invalidates the request before it enters
                # the shared branch registry or parks the writer.
                item_lock = work_item_cleanup_stops.work_item_lock
                with monkeypatch.context() as changed:
                    @contextmanager
                    def switch_while_waiting(key):
                        with item_lock(key):
                            changed.setenv(FACTORY_OWNER_USER_ID_VAR, "new-account")
                            yield
                    changed.setattr(work_item_cleanup_stops, "work_item_lock", switch_while_waiting)
                    changed.setattr(branch_worktrees, "branch_operation_lock",
                                    lambda **_: pytest.fail("entered the branch registry after a switch"))
                    response = await client.post(release_url, headers=window, json=release)
            else:
                # A new hook can enter even after the lease mutex is held. The write transaction
                # must check the stop again after admission, before giving up the lease.
                transfer = engine_branch_use.engine_transfer
                @contextmanager
                def new_turn(**kwargs):
                    with transfer(**kwargs):
                        _turn(uri, scope, 3)
                        yield
                with monkeypatch.context() as activity:
                    activity.setattr(engine_branch_use, "engine_transfer", new_turn)
                    response = await client.post(release_url, headers=window, json=release)
            assert response.status_code == 409, response.text
            assert scratch.read_text() == "confirmed"
            with read_transaction(db_uri=uri) as db:
                assert db.exec(select(FactoryBranchWorktree.holder_session_id).where(
                    FactoryBranchWorktree.work_item_id == item_id,
                )).one() == sid
        else:
            async with cleanup_worker(uri, monkeypatch) as swept:
                with monkeypatch.context() as switch:
                    if finish == "unchanged":
                        # The physical checkout still belongs to the previous signed-in store when a
                        # switch happens between its SQLite commit and the post-commit cleanup wake.
                        wake = cleanup_wake(uri)
                        publish = wake.publish
                        def switch_owner():
                            switch.setenv(FACTORY_OWNER_USER_ID_VAR, "other-owner")
                            publish()
                        switch.setattr(wake, "publish", switch_owner)
                    response = await client.post(release_url, headers=window, json=release)
                    assert response.status_code == 200 and response.json() == {"removed": []}, response.text
                    await asyncio.wait_for(swept.wait(), timeout=15)
                    if finish == "unchanged":
                        assert scratch.read_text() == "confirmed" and seen_stores
            assert (await client.post(release_url, headers=window, json=release)).status_code == 409
            if finish == "edited":
                assert scratch.read_text() == "new work"
                assert get_work_item(db_uri=uri, owner_user_id=OWNER, work_item_id=item_id).pending_close == "cleanup"
            else:
                # Reopening this store runs the same worker's startup pass with the original grant.
                async with cleanup_worker(uri, monkeypatch):
                    assert not checkout.exists() and not git(repo.checkout, "branch", "--list", branch)
        ready = (await client.post(STOP_READY_PATH, headers=DESKTOP)).json()
        if finish == "switched":
            assert ready["cleanup_holders"] == [holder]  # The original account can still settle its grant.
        else:
            assert "cleanup_holders" not in ready


async def test_closed_engine_writer_uses_its_runtime_admission_guard(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    repo = Repository(tmp_path, "engine")
    branch = "engine-writer"
    add_work_item_project_resources(RepositoryResource(
        id="engine", name="engine", source_url="https://github.com/example/engine",
        local_path=str(repo.checkout), default_branch="staging",
    ))
    service, _ = local_engine
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=ENGINE, name=branch)).status_code == 200
        sid, folders, started = await _go(client, card)
        assert started.status_code == 200, started.text
        task = await asyncio.to_thread(wait_for_status, service, sid, SessionStatus.completed, timeout=10)
        await asyncio.to_thread(service.engine_events.drain, session_id=sid)
        folder = Path(folders["worktrees"][0]["path"])
        url = f"/api/v1/factory/work-items/{item_id}/done"
        # A task it left running keeps the Idle writer listed, so the close can ask it to stop.
        _set_state(factory_home, sid, "idle", background_tasks=1)
        preview = (await client.post(url, headers=START, json={})).json()
        seq = next(a["launch_seq"] for a in preview["running_agents"] if a["session_id"] == sid)
        assert (await client.post(url, headers=START, json={
            "confirm": True, "confirmation_token": preview["confirmation_token"],
        })).json()["closed"]
        stop = await client.post(STOP_NOW_PATH, headers={**DESKTOP, LAUNCH_SEQ_HEADER: str(seq)}, json={
            "session_id": sid, "close_work_item_id": item_id, "how": "now",
        })
        assert stop.status_code == 200, stop.text
        holder, = stop.json()["cleanup_holders"]
        assert holder["session_id"] == sid and holder["harness"] == "codex_engine" and not stop.json()["commands"]
        release = {"session_id": sid, "closed_work_item_id": item_id, "stopped_since": holder["stopped_since"]}
        route = "/api/v1/factory/worktrees/release"
        headers = {**START, LAUNCH_SEQ_HEADER: str(seq)}
        with engine_workspace_use(db_uri=factory_home.db_uri, task=task):
            refused = await client.post(route, headers=headers, json=release)
            assert refused.status_code == 503 and folder.exists()
            ready = await client.post(STOP_READY_PATH, headers=DESKTOP)
            assert ready.json()["cleanup_holders"] == [holder]
        async with cleanup_worker(factory_home.db_uri, monkeypatch) as swept:
            assert (await client.post(route, headers=headers, json=release)).status_code == 200
            await asyncio.wait_for(swept.wait(), timeout=15)
        assert not folder.exists() and not git(repo.checkout, "branch", "--list", branch)


async def test_reopen_after_a_close_that_keeps_the_branch_starts_on_its_kept_tip(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    from cowork.factory.snapshot import read_factory_state
    from tests.factory.test_handoff_answers import _answer, _next_gates
    from tests.factory.test_work_item_lifecycle import sweep_after_the_toast

    repo = Repository(tmp_path, "kept")
    add_work_item_project_resources(RepositoryResource(
        id="kept", name="kept", source_url="https://github.com/example/kept",
        local_path=str(repo.checkout), default_branch="staging",
    ))
    branch = "factory-kept"

    def folder_of_branch() -> Path | None:
        return next((Path(entry["worktree"]) for entry in worktree_list(repo.checkout)
                     if entry.get("branch") == "refs/heads/" + branch), None)

    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        started = await _branch_start(client, card, pick=test_start_box.PICK, name=branch)
        assert started.status_code == 200, started.text
        session_id = await _launch_writer(client, card)
        checkout = folder_of_branch()
        assert checkout is not None
        (checkout / "work.txt").write_text("the agent's work\n")
        git(checkout, "add", "work.txt")
        git(checkout, "commit", "-q", "-m", "the agent's work")
        tip = git(checkout, "rev-parse", "HEAD")
        await _release(client, session_id)

        root = f"/api/v1/factory/work-items/{item_id}"
        check = (await client.post(root + "/done", headers=START, json={})).json()
        assert check["unpushed_branches"] == [
            {"work_item_id": item_id, "repo": "example/kept", "branch": branch, "commits": 1, "compare_error": None},
        ]
        closed = await client.post(root + "/done", headers=START, json={
            "confirm": True, "confirmation_token": check["confirmation_token"], "keep_branches": True,
        })
        assert closed.status_code == 200 and closed.json()["closed"], closed.text
        assert get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id).pending_close is None
        sweep_after_the_toast(factory_home.db_uri, owner=OWNER)
        assert not checkout.exists() and folder_of_branch() is None
        assert git(repo.checkout, "rev-parse", "refs/heads/" + branch) == tip

        reopened = await client.post(root + "/reopen", headers=START, json={})
        assert reopened.status_code == 200, reopened.text
        # A send-back proposes Build again, whose Start runs the branch step and then prepares its folder.
        await _gate(client, item_id, "sign_off")
        sign_off, = [ask for ask in read_factory_state(db_uri=factory_home.db_uri).open_asks if ask.work_item_id == item_id]
        assert (await _answer(client, sign_off, "send_back", note="Finish the work")).status_code == 200
        again, = _next_gates(factory_home.db_uri, item_id)
        assert again.proposal.flow_agent == "build"
        assert (await client.post(root + "/branch-check", headers=START, json={
            "flow_agent": "build", "name": branch, "environment": {},
        })).json()["repositories"][0]["state"] == "own"
        restarted = await _branch_start(client, again, pick=test_start_box.PICK, name=branch)
        assert restarted.status_code == 200, restarted.text
        assert restarted.json()["repositories"][0]["state"] == "own"
        await _launch_writer(client, again)
        folder = folder_of_branch()
        assert folder is not None and folder == checkout
        assert git(folder, "rev-parse", "HEAD") == tip == git(repo.checkout, "rev-parse", "refs/heads/" + branch)
        assert (folder / "work.txt").read_text() == "the agent's work\n"
