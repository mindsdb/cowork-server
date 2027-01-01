"""A sub-session on the Codex engine writes in its own folder exactly when its link says that it may."""

import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from cowork.coding.contracts import SessionStatus
from cowork.coding.engines.codex_config import prepare_launch, task_private_rules
from cowork.factory.contract import FACTORY_SUB_SESSIONS_PATH
from cowork.factory.worktrees import engine_writes_own_folders
from tests.factory import test_handoff_engine_roles as roles
from tests.factory.engine_plan_steps import approve_plan, open_plan, wait_for_build
from tests.factory.test_handoff_answers import _branch_start, _gate, _only_card, _start_item
from tests.factory.test_start_box import START
from tests.factory.test_sub_sessions import _opening, _request
from tests.support.coding.service_fakes import wait_for_status

api, body, local_engine = roles.api, roles.body, roles.local_engine
PORT = "http://127.0.0.1:9"


async def _sub_session(client, service, engine, parent: str):
    """Start a sub-session of ``parent`` as the window and desktop main do. Answers its id, its opening, its task's
    settings and its folder."""
    opening = (await _opening(SimpleNamespace(client=client), parent)).json()
    started = await client.post(FACTORY_SUB_SESSIONS_PATH, headers=START, json=_request(opening, parent))
    assert started.status_code == 201, started.text
    receipt = started.json()
    card = SimpleNamespace(ask_id=receipt["proposal_ask_id"], opened_seq=receipt["opened_seq"],
                           work_item_id=receipt["work_item_id"], proposal=SimpleNamespace(flow_agent="sub_session"))
    session_id, prepared, go = await roles._go(client, card)
    assert go.status_code == 200, go.text
    task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed)
    folder = Path(task.workspace_path)
    assert [Path(entry["path"]) for entry in prepared["worktrees"]] == [folder]
    return session_id, opening, engine.configs[-1], folder


async def test_one_that_may_write_starts_on_macos_and_one_that_reads_gets_no_write(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources,
):
    service, engine = local_engine
    roles._parser_repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        await _gate(client, item_id)
        card = _only_card(factory_home)
        assert (await _branch_start(client, card, pick=roles.ENGINE, name=roles.BRANCH)).status_code == 200
        build, _, go = await roles._go(client, card)
        assert go.status_code == 200, go.text
        await asyncio.to_thread(wait_for_status, service, build, SessionStatus.completed)

        reader, opening, reads, reader_folder = await _sub_session(client, service, engine, build)
        assert opening["may_write"] is False
        assert not engine_writes_own_folders(db_uri=factory_home.db_uri, session_id=reader)
        _, writable = task_private_rules(reads, reader_folder, platform="darwin")
        assert reader_folder not in map(Path, writable)

        plan = await asyncio.to_thread(open_plan, db_uri=factory_home.db_uri, service=service, session_id=build,
                                       flow_agent="build")
        assert (await approve_plan(client, plan)).status_code == 200
        await asyncio.to_thread(wait_for_build, service, engine, build, "build")
        writer, opening, writes, folder = await _sub_session(client, service, engine, build)
        assert opening["may_write"] is True
        assert engine_writes_own_folders(db_uri=factory_home.db_uri, session_id=writer)
        assert not engine_writes_own_folders(db_uri=factory_home.db_uri, session_id=build)
        launch = prepare_launch(writes, folder, PORT, platform="darwin")
        assert launch is not None
        _, writable = task_private_rules(writes, folder, platform="darwin")
        assert folder in map(Path, writable)
        # The grant is the link's alone: without it the folder is one more private folder.
        with pytest.raises(ValueError, match="private storage"):
            prepare_launch(replace(writes, factory_writes_own_folders=False), folder, PORT, platform="darwin")
