"""Prepare the work item's actual branches through the desktop worktree routes."""

import asyncio
import hashlib
import threading
from pathlib import Path
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.coding import skill_runtime
from cowork.coding.project_models import RepositoryResource
from cowork.factory.models import AskRow, FactoryWorkItemRow, FactoryWorktree
from cowork.factory.records import read_session_record
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_engine_launch, test_start_box
from tests.factory.test_handoff_answers import _branch_start, _gate, _next_gates, _only_card, _start_item
from tests.factory.test_launch_go import OWNER, WINDOW
from tests.factory.test_start_box import PICK
from tests.factory.test_worktrees import git, make_repository, worktree_list

local_engine = test_engine_launch.local_engine
api = test_start_box.api
body = test_start_box.body
ROUTE = "/api/v1/factory/worktrees"


@pytest.mark.parametrize("failure", ["thread_start", "missing_starter", "unavailable_skill"])
async def test_engine_start_failure_keeps_no_confirmed_branch_assignment(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch, failure,
):
    from cowork.coding.contracts import SessionStatus
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.factory.branch_worktrees import release_in_transaction
    from cowork.factory.starter_skills import AGENT_SKILLS
    from cowork.factory.worktree_ports import session_ports
    from cowork.services.skills import SkillService
    from tests.factory.test_handoff_engine_roles import PICK as engine_pick, prepare, start_engine
    from tests.support.coding.service_fakes import wait_for_status

    service, engine = local_engine
    source = make_repository(tmp_path, "source")
    add_work_item_project_resources(RepositoryResource(
        id="source", name="source", source_url="https://github.com/example/source", local_path=str(source),
        default_branch="staging",
    ))
    session_id = str(uuid4())
    started = threading.Thread.start
    def fail_start(thread):
        if thread.name == f"coding-prepare-{session_id[:8]}":
            raise RuntimeError("could not start preparation")
        return started(thread)

    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=engine_pick)).status_code == 200
        prepared = await prepare(client, card, session_id)
        assert prepared.status_code == 200 and prepared.json()["ports"]
        with monkeypatch.context() as patch:
            if failure == "thread_start":
                patch.setattr(threading.Thread, "start", fail_start)
            elif failure == "missing_starter":
                patch.setattr(skill_runtime, "BUILTIN_SKILLS_DIR", tmp_path / "missing-starters")
                other = await start_engine(client, card, str(uuid4()))
                assert other.status_code == 409
                with write_transaction(db_uri=factory_home.db_uri) as db:
                    for owner, opening in [(OWNER, (card.ask_id, card.opened_seq + 1)),
                                           (OWNER, ("other", card.opened_seq)), ("other", (card.ask_id, card.opened_seq))]:
                        assert not release_in_transaction(session=db, session_id=session_id, owner=owner,
                                                          unconfirmed_opening=opening)
                    assert session_ports(session=db, session_id=session_id) == prepared.json()["ports"]
                assert (await client.get(f"{ROUTE}/authority/{session_id}", headers=WINDOW)).json()["authorized"]
            else:
                role = AGENT_SKILLS[card.proposal.flow_agent]
                folder = SkillService(LOCAL_SCOPE).root / role
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "SKILL.md").write_text(
                    f"---\nname: {role}\ndescription: Writer\nmetadata:\n  cowork.builtin: {role}\n---\nUse this skill.\n"
                )
                attachment = folder / "reference"
                with attachment.open("wb") as stream:
                    stream.truncate(8 * 1024 * 1024 + 1)
            go = await start_engine(client, card, session_id)
        assert go.status_code == 409, go.text
        record = read_session_record(db_uri=factory_home.db_uri, session_id=session_id)
        assert not (await client.get(f"{ROUTE}/authority/{session_id}", headers=WINDOW)).json()["authorized"]
        assert engine.configs == []
        if failure != "thread_start":
            assert go.json()["detail"] == ("skill_missing" if failure == "missing_starter" else "skill_unavailable")
            assert record is None and not service.list_sessions().items
            with read_transaction(db_uri=factory_home.db_uri) as db:
                ask = db.get_one(AskRow, card.ask_id)
                assert ask.go_used_at is None and ask.launch_session_id is None
                assert not session_ports(session=db, session_id=session_id)
            if failure == "unavailable_skill":
                attachment.unlink()
            assert (await prepare(client, card, session_id)).status_code == 200
            retried = await start_engine(client, card, session_id)
            assert retried.status_code == 200, retried.text
            await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=20)
            assert engine.configs
        else:
            assert go.json()["detail"] == "engine_start_failed"
            assert record and record.ended_at and record.confirmed_worktrees == []


async def test_engine_checks_the_branch_opening_before_reading_its_folders(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    from cowork.factory import branch_worktrees
    from cowork.factory.models import FactoryBranchLease
    from tests.factory.test_handoff_engine_roles import PICK as engine_pick, prepare, start_engine

    source = make_repository(tmp_path, "source")
    add_work_item_project_resources(RepositoryResource(
        id="source", name="source", source_url="https://github.com/example/source", local_path=str(source),
        default_branch="staging",
    ))
    session_id = str(uuid4())
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=engine_pick)).status_code == 200
        assert (await prepare(client, card, session_id)).status_code == 200
        monkeypatch.setattr(branch_worktrees, "verify_folder", lambda **_: pytest.fail("Read a different opening's folder"))
        for ask_id, sequence in [(card.ask_id, card.opened_seq - 1), ("another-opening", card.opened_seq)]:
            with write_transaction(db_uri=factory_home.db_uri) as session:
                lease = session.exec(select(FactoryBranchLease).where(FactoryBranchLease.session_id == session_id)).one()
                lease.ask_id, lease.opened_seq = ask_id, sequence
            refusal = await start_engine(client, card, session_id)
            assert (refusal.status_code, refusal.json()["detail"]) == (409, "engine_worktree_not_ready")
            assert (await client.get(f"{ROUTE}/authority/{session_id}", headers=WINDOW)).json()["authorized"]
    assert read_session_record(db_uri=factory_home.db_uri, session_id=session_id) is None


async def test_old_writer_input_cannot_start_during_end_cleanup(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    from cowork.coding.contracts import SessionStatus
    from cowork.factory import session_end
    from cowork.factory.contract import SESSION_END_PATH
    from tests.factory.test_handoff_engine_roles import PICK as engine_pick, prepare, start_engine
    from tests.factory.test_launch_go import DESKTOP
    from tests.support.coding.service_fakes import wait_for_status

    service, _engine = local_engine
    source = make_repository(tmp_path, "source")
    add_work_item_project_resources(RepositoryResource(
        id="source", name="source", source_url="https://github.com/example/source", local_path=str(source),
        default_branch="staging",
    ))
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=engine_pick)).status_code == 200
        session_id = str(uuid4())
        assert (await prepare(client, card, session_id)).status_code == 200
        assert (await start_engine(client, card, session_id)).status_code == 200
        await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=20)
        await asyncio.to_thread(service.engine_events.drain, session_id=session_id)
        stopping, finish = threading.Event(), threading.Event()
        stop = session_end._stop_engine_session
        def slow_cleanup(**kwargs):
            stopping.set()
            assert finish.wait(20)
            stop(**kwargs)
        monkeypatch.setattr(session_end, "_stop_engine_session", slow_cleanup)
        end = asyncio.create_task(client.post(SESSION_END_PATH.format(session_id=session_id), headers=DESKTOP))
        try:
            assert await asyncio.to_thread(stopping.wait, 20)
            denied = await client.post(f"/api/v1/coding/sessions/{session_id}/turns", headers=WINDOW,
                                       json={"prompt": "Write after End"})
            assert denied.status_code == 409, denied.text
        finally:
            finish.set()
            assert (await end).status_code == 204


async def test_second_repository_part_collision_rolls_back_only_this_preparation(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    repositories = {}
    for name in ("api", "web"):
        checkout = make_repository(tmp_path, name)
        repositories[name] = checkout
        add_work_item_project_resources(RepositoryResource(
            id=name, name=name, source_url=f"https://github.com/example/{name}", local_path=str(checkout),
            default_branch="staging",
        ))
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        ask_id = await _gate(client, item_id)
        with write_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(FactoryWorkItemRow, item_id)
            row.parts = [{"label": "a", "behavior": "Edit both", "repository_ids": ["api", "web"], "low_hours": 1,
                          "high_hours": 2, "state": "running"}]
            ask = db.get(AskRow, ask_id)
            ask.proposal = {**ask.proposal, "part_label": "a"}
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=PICK, name="shared")).status_code == 200
        opening = {"work_item_id": item_id, "flow_agent": "build", "ask_id": ask_id,
                   "opened_seq": card.opened_seq, "part_label": "a"}
        preview = await client.post(f"{ROUTE}/preview", headers=WINDOW, json=opening)
        assert preview.status_code == 200 and preview.json()["ports"]
        # The second repository has an unrelated local branch of that name.
        git(repositories["web"], "branch", "shared-a", "main")
        original = git(repositories["web"], "rev-parse", "shared-a")
        before = {name: worktree_list(repo) for name, repo in repositories.items()}
        denied = await client.post(ROUTE, headers=WINDOW, json={
            **opening, "session_id": "part-a", "env": {}, "expected_holder_session_id": None,
        })
        assert (denied.status_code, denied.json()["error"]) == (422, "branch_taken")
        assert {name: worktree_list(repo) for name, repo in repositories.items()} == before
        assert git(repositories["api"], "branch", "--list", "shared-a") == ""
        assert git(repositories["web"], "rev-parse", "shared-a") == original
        for table in ("factory_branch_worktrees", "factory_branch_leases"):
            assert factory_home.rows(sql=f"SELECT COUNT(*) FROM {table}") == [(0,)]
        # The opening keeps the ports the user saw, unclaimed, for Retry.
        assert factory_home.rows(sql="SELECT session_id FROM factory_worktree_ports") == [(None,)]
        retried = await client.post(f"{ROUTE}/preview", headers=WINDOW, json=opening)
        assert retried.json()["ports"] == preview.json()["ports"]
        assert read_session_record(db_uri=factory_home.db_uri, session_id="part-a") is None


@pytest.mark.parametrize("part_label", [None, "a"])
async def test_branch_or_selected_part_is_prepared_once_and_persists_after_release(
    api, body, factory_home, tmp_path, add_work_item_project_resources, part_label,
):
    checkouts = {}
    for name in ("api", "web"):
        checkout = make_repository(tmp_path, name)
        checkouts[name] = checkout
        add_work_item_project_resources(RepositoryResource(
            id=name, name=name, source_url=f"https://github.com/example/{name}", local_path=str(checkout), default_branch="staging",
        ))
    async with api as client:
        item_id, _first = await _start_item(client, body, "feature")
        ask_id = await _gate(client, item_id)
        if part_label:
            # Split planning supplies the persisted selection; this route runs only the selected part.
            with write_transaction(db_uri=factory_home.db_uri) as db:
                row = db.get(FactoryWorkItemRow, item_id)
                row.parts = [{"label": "a", "behavior": "Edit the web", "repository_ids": ["web"], "low_hours": 1,
                              "high_hours": 2, "state": "running"}]
                ask = db.get(AskRow, ask_id)
                ask.proposal = {**ask.proposal, "part_label": part_label}
        card = _only_card(factory_home)
        opening = {"ask_id": ask_id, "opened_seq": card.opened_seq, "work_item_id": item_id, "flow_agent": "build", "part_label": part_label}
        preview = await client.post(f"{ROUTE}/preview", headers=WINDOW, json=opening)
        assert preview.status_code == 200, preview.text
        assert preview.json()["holder_busy"] is False
        assert (await _branch_start(client, card, pick=PICK, name="factory-test")).status_code == 200
        request = {**opening, "session_id": "build-agent", "part_label": part_label, "env": {},
                   "expected_holder_session_id": None}
        answer = await client.post(ROUTE, headers=WINDOW, json=request)
        assert answer.status_code == 200, answer.text
        prepared = answer.json()
        assert prepared["ports"] == preview.json()["ports"]
        expected = "factory-test-a" if part_label else "factory-test"
        assert {entry["resource_id"] for entry in prepared["worktrees"]} == ({"web"} if part_label else set(checkouts))
        before = {}
        for entry in prepared["worktrees"]:
            path = Path(entry["path"])
            assert git(path, "branch", "--show-current") == expected
            assert git(path, "rev-parse", "HEAD") == git(checkouts[entry["resource_id"]], "rev-parse", "staging")
            assert entry["reused"] is False
            (path / "unstaged file").write_text("the next agent inherits this\n")
            before[entry["resource_id"]] = path
        retry = await client.post(ROUTE, headers=WINDOW, json=request)
        assert retry.status_code == 200, retry.text
        assert all(entry["reused"] and entry["uncommitted"] == ["unstaged file"] for entry in retry.json()["worktrees"])
        assert retry.json()["ports"] == prepared["ports"]
        entry = prepared["worktrees"][0]
        remove = f"{ROUTE}/{entry['worktree_id']}"
        assert (await client.delete(remove, headers=WINDOW)).status_code == 409
        assert (await client.post(f"{ROUTE}/release", headers=WINDOW, json={"session_id": "build-agent"})).json() == {"removed": []}
        for name, path in before.items():
            assert any(entry.get("branch") == f"refs/heads/{expected}" for entry in worktree_list(checkouts[name]))
            assert (path / "unstaged file").read_text() == "the next agent inherits this\n"
        assert all(git(repo, "branch", "--show-current") == "main" for repo in checkouts.values())
        if part_label:
            assert git(checkouts["api"], "branch", "--list", expected) == ""
            with read_transaction(db_uri=factory_home.db_uri) as db:
                assert db.get(FactoryWorkItemRow, item_id).parts[0]["branch"] == expected
        reader = await client.post(ROUTE, headers=WINDOW, json={
            "work_item_id": item_id, "session_id": "reader", "flow_agent": "answer", "env": {},
        })
        assert reader.status_code == 200, reader.text
        for entry in reader.json()["worktrees"]:
            path = Path(entry["path"])
            assert git(path, "branch", "--show-current") == ""
            assert git(path, "rev-parse", "HEAD") == git(checkouts[entry["resource_id"]], "rev-parse", "factory-test")
        assert (await client.delete(remove, headers=WINDOW)).status_code == 200
        assert not next(iter(before.values())).exists()
        recreated = await client.post(ROUTE, headers=WINDOW, json=request)
        assert recreated.status_code == 200, recreated.text
        assert [folder["worktree_id"] for folder in recreated.json()["worktrees"]] == [
            folder["worktree_id"] for folder in prepared["worktrees"]
        ]


@pytest.mark.parametrize("recorded", ["hashed_from_another_id", "malformed_key", "off_root", "moved_source"])
async def test_a_removed_branch_folder_comes_back_only_where_its_row_recorded_it(
    api, body, factory_home, tmp_path, add_work_item_project_resources, recorded,
):
    """A folder made before its work item's ID changed holds a key hashed from the old ID. Prepare brings it
    back under that recorded key and path, and refuses a row whose key, path or checkout it couldn't have
    written."""
    checkout = make_repository(tmp_path, "api")
    add_work_item_project_resources(RepositoryResource(
        id="api", name="api", source_url="https://github.com/example/api", local_path=str(checkout), default_branch="staging",
    ))
    async with api as client:
        item_id, _first = await _start_item(client, body, "feature")
        ask_id = await _gate(client, item_id)
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=PICK, name="factory-test")).status_code == 200
        request = {"ask_id": ask_id, "opened_seq": card.opened_seq, "work_item_id": item_id, "flow_agent": "build",
                   "session_id": "build-agent", "env": {}, "expected_holder_session_id": None}
        prepared = await client.post(ROUTE, headers=WINDOW, json=request)
        assert prepared.status_code == 200, prepared.text
        (entry,) = prepared.json()["worktrees"]
        assert (await client.post(f"{ROUTE}/release", headers=WINDOW, json={"session_id": "build-agent"})).status_code == 200
        assert (await client.delete(f"{ROUTE}/{entry['worktree_id']}", headers=WINDOW)).status_code == 200
        with write_transaction(db_uri=factory_home.db_uri) as db:
            row = db.exec(select(FactoryWorktree).where(FactoryWorktree.public_id == entry["worktree_id"])).one()
            hashed = Path(row.path)
            root = hashed.parent.parent
            old_key = "bw_" + hashlib.sha256("\0".join(
                (factory_home.db_uri, OWNER, "wi_7", "api", "factory-test"),
            ).encode()).hexdigest()
            changes = {
                "hashed_from_another_id": {"session_id": old_key, "path": str(root / old_key / "api")},
                "malformed_key": {"session_id": "wi_7", "path": str(root / "wi_7" / "api")},
                "off_root": {"session_id": old_key, "path": str(tmp_path / "elsewhere" / old_key / "api")},
                "moved_source": {"source_path": str(tmp_path / "moved")},
            }[recorded]
            for field, value in changes.items():
                setattr(row, field, value)
        again = await client.post(ROUTE, headers=WINDOW, json=request)
    if recorded != "hashed_from_another_id":
        assert (again.status_code, again.json()) == (
            422, {"error": "checkout_failed", "git": "The branch's recorded checkout has moved"},
        )
        assert not hashed.exists()
        return
    assert again.status_code == 200, again.text
    (restored,) = again.json()["worktrees"]
    path = root / old_key / "api"
    assert (restored["worktree_id"], restored["path"]) == (entry["worktree_id"], str(path))
    assert git(path, "branch", "--show-current") == "factory-test"
    assert not hashed.exists()
    assert factory_home.rows(sql="SELECT session_id, path, removed_at FROM factory_worktrees WHERE public_id = ?",
                             parameters=(entry["worktree_id"],)) == [(old_key, str(path), None)]


async def test_a_branch_name_another_work_item_held_gets_a_folder_of_its_own(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    """Two work items can hold one branch name over time: once the first item's folder is removed and the user
    deletes the branch, the second item makes the branch again. Its folder is its own, never the first item's
    removed folder brought back under the first item's key and row."""
    checkout = make_repository(tmp_path, "api")
    add_work_item_project_resources(RepositoryResource(
        id="api", name="api", source_url="https://github.com/example/api", local_path=str(checkout), default_branch="staging",
    ))
    folders = {}
    async with api as client:
        for session_id in ("first-build", "second-build"):
            item_id, _ = await _start_item(client, {**body, "request_id": str(uuid4())}, "feature")
            await _gate(client, item_id)
            (card,) = _next_gates(factory_home.db_uri, item_id)
            assert (await _branch_start(client, card, pick=PICK, name="factory-test")).status_code == 200
            prepared = await client.post(ROUTE, headers=WINDOW, json={
                "ask_id": card.ask_id, "opened_seq": card.opened_seq, "work_item_id": item_id, "flow_agent": "build",
                "session_id": session_id, "env": {}, "expected_holder_session_id": None,
            })
            assert prepared.status_code == 200, prepared.text
            (folders[item_id],) = prepared.json()["worktrees"]
            assert git(Path(folders[item_id]["path"]), "branch", "--show-current") == "factory-test"
            assert (await client.post(f"{ROUTE}/release", headers=WINDOW, json={"session_id": session_id})).status_code == 200
            assert (await client.delete(f"{ROUTE}/{folders[item_id]['worktree_id']}", headers=WINDOW)).status_code == 200
            # The repository has no remote, so once the branch is gone the next item's branch step finds the name free.
            git(checkout, "branch", "-D", "factory-test")
    first, second = folders.values()
    assert second["worktree_id"] != first["worktree_id"]
    assert Path(second["path"]).parent != Path(first["path"]).parent
    rows = factory_home.rows(sql="SELECT public_id, work_item_id FROM factory_worktrees")
    assert sorted(rows) == sorted((folder["worktree_id"], item_id) for item_id, folder in folders.items())


async def test_parent_and_two_build_parts_keep_independent_holds_on_one_repository(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    repo = make_repository(tmp_path, "parser")
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser", local_path=str(repo), default_branch="staging",
    ))
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        parent = _only_card(factory_home)
        assert (await _branch_start(client, parent, pick=PICK, name="work-parts")).status_code == 200
        request = {"ask_id": parent.ask_id, "opened_seq": parent.opened_seq, "work_item_id": item_id, "flow_agent": "build",
                   "session_id": "parent-build", "env": {}, "expected_holder_session_id": None}
        main = await client.post(ROUTE, headers=WINDOW, json=request)
        assert main.status_code == 200, main.text

        # Split planning owns opening the independent part proposals. Seed both
        # approved rows while the parent still holds its worktree.
        requests = []
        with write_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(FactoryWorkItemRow, item_id)
            row.parts = [{"label": label, "behavior": "Edit parser", "repository_ids": ["parser"],
                          "low_hours": 1, "high_hours": 2, "state": "running"} for label in ("a", "b")]
            template = db.get(AskRow, parent.ask_id).model_dump()
            for offset, label in enumerate(("a", "b"), start=1):
                ask_id, seq = f"part-{label}", parent.opened_seq + 100 + offset
                db.add(AskRow.model_validate({**template, "ask_id": ask_id, "opened_seq": seq,
                                              "proposal": {**template["proposal"], "part_label": label}}))
                requests.append({**request, "ask_id": ask_id, "opened_seq": seq, "part_label": label,
                                 "session_id": f"build-{label}"})
        parts = await asyncio.gather(*(client.post(ROUTE, headers=WINDOW, json=part) for part in requests))
        assert all(part.status_code == 200 for part in parts), [part.text for part in parts]
        prepared = [response.json() for response in (main, *parts)]
        paths = [Path(result["worktrees"][0]["path"]) for result in prepared]
        assert len(set(paths)) == 3
        assert [git(path, "branch", "--show-current") for path in paths] == ["work-parts", "work-parts-a", "work-parts-b"]
        assert all(git(path, "rev-parse", "HEAD") == git(repo, "rev-parse", "work-parts") for path in paths)
        assignments = [port for result in prepared for port in result["ports"].values()]
        assert assignments and len(set(assignments)) == len(assignments)
        checked_out = [entry["branch"] for entry in worktree_list(repo)]
        assert sorted(checked_out) == sorted(f"refs/heads/{branch}" for branch in ("main", "work-parts", "work-parts-a", "work-parts-b"))


async def test_reopen_allows_a_detached_reader_then_review_on_the_published_branch(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    from tests.factory.test_handoff_answers import _answer, _launch_writer, _release
    from tests.factory.test_start_box import START
    from tests.factory.test_work_item_branch import Repository
    from tests.factory.test_work_item_lifecycle import sweep_after_the_toast

    repo = Repository(tmp_path, "parser")
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(repo.checkout), default_branch="staging",
    ))
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        branch = "feature-restart"
        assert (await _branch_start(client, card, pick=PICK, name=branch)).status_code == 200
        build = await _launch_writer(client, card)
        folder, = (Path(r["worktree"]) for r in worktree_list(repo.checkout)
                   if r.get("branch") == f"refs/heads/{branch}")
        git(folder, "commit", "--allow-empty", "-m", "published result")
        tip = git(folder, "rev-parse", "HEAD")
        git(folder, "push", "origin", f"HEAD:{branch}")
        await _release(client, build)
        url = f"/api/v1/factory/work-items/{item_id}"
        preview = await client.post(url + "/done", headers=START, json={})
        assert preview.status_code == 200 and preview.json()["needs_confirm"], preview.text
        done = await client.post(url + "/done", headers=START, json={
            "confirm": True, "confirmation_token": preview.json()["confirmation_token"],
        })
        assert done.status_code == 200 and done.json()["closed"], done.text
        sweep_after_the_toast(factory_home.db_uri, owner=OWNER)
        assert not git(repo.checkout, "branch", "--list", branch)
        assert (await client.post(url + "/reopen", headers=START, json={})).status_code == 200

        reader = await client.post(ROUTE, headers=WINDOW, json={
            "session_id": "reopened-reader", "work_item_id": item_id, "flow_agent": "answer", "env": {},
        })
        assert reader.status_code == 200, reader.text
        assert reader.json()["worktrees"][0]["commit"] == tip
        await _gate(client, item_id, "sign_off")
        assert (await _answer(client, _only_card(factory_home), "sign_off")).status_code == 200
        await _gate(client, item_id)
        review = _only_card(factory_home)
        assert review.proposal.flow_agent == "review"
        approved = await _answer(client, review, "start", pick=PICK)
        assert approved.status_code == 200, approved.text
        await _launch_writer(client, review)
        assert git(repo.checkout, "rev-parse", branch) == tip
        assert git(repo.remote, "rev-parse", branch) == tip
