"""A reviewed Build continuation can take its predecessor's actual checkout, including uncommitted work."""

from pathlib import Path
from uuid import uuid4

import pytest

from cowork.coding.project_models import RepositoryResource
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH
from cowork.factory.event_stream import events_after
from cowork.factory.library import write_resume_card
from cowork.factory.models import AskRow, FactoryHostedTab, FactoryWorkItemRow
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_branch_worktrees import ROUTE, api, body  # noqa: F401
from tests.factory.test_handoff_answers import _branch_start, _gate, _only_card, _spawn, _start_item
from tests.factory.test_hosted_tab_relaunch import Agent, exited, started, stop_now, worked
from tests.factory.test_launch_go import OWNER, WINDOW, Store, check
from tests.factory.test_note_continuation import open_note
from tests.factory.test_session_resume import confirm, preview
from tests.factory.test_start_box import PICK, START
from tests.factory.test_worktrees import make_repository


@pytest.mark.parametrize("part", [None, "a"])
async def test_a_confirmed_build_continues_in_the_same_parent_or_part_checkout(
    api, body, factory_home, tmp_path, add_work_item_project_resources, part,
):
    source = make_repository(tmp_path, "parser")
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser", local_path=str(source), default_branch="staging",
    ))
    async with api as client:
        item_id, _ = await _start_item(client, body, "feature")
        ask_id = await _gate(client, item_id)
        if part:
            with write_transaction(db_uri=factory_home.db_uri) as db:
                db.get(FactoryWorkItemRow, item_id).parts = [{
                    "label": part, "behavior": "Update parser", "repository_ids": ["parser"],
                    "low_hours": 1, "high_hours": 2, "state": "running",
                }]
                ask = db.get(AskRow, ask_id)
                ask.proposal = {**ask.proposal, "part_label": part}
        gate = _only_card(factory_home)
        approved = await _branch_start(client, gate, pick=PICK)
        assert approved.status_code == 200, approved.text
        build = str(uuid4())
        original = {"ask_id": ask_id, "opened_seq": gate.opened_seq, "work_item_id": item_id,
                    "flow_agent": "build", "part_label": part, "env": {}}
        launch = await check(client, session_id=build, ask_id=ask_id)
        assert launch.status_code == 200, launch.text
        files = await client.post(ROUTE, headers=WINDOW, json={**original, "session_id": build, "expected_holder_session_id": None})
        assert files.status_code == 200, files.text
        folders = files.json()["worktrees"]
        await _spawn(client, build, folders=folders)
        draft = Path(folders[0]["path"]) / "uncommitted.txt"
        draft.write_text("Keep the writer's work.")
        with read_transaction(db_uri=factory_home.db_uri) as db:
            hosted = db.get(FactoryHostedTab, build)
            agent = Agent(session_id=build, launch_seq=hosted.launch_seq, conversation=hosted.harness_session_id)
            pid = hosted.pid
        store = Store(db_uri=factory_home.db_uri, project_id=body["project_id"], work_item_id=item_id, home=tmp_path)
        started(store=store, agent=agent, work_item_id=item_id)
        worked(store=store, agent=agent, turns=1, work_item_id=item_id)
        write_resume_card(db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id, work_item_id=item_id,
                          flow_agent="build", harness="claude_code", session_id=build, markdown="Finish the parser")
        await stop_now(client=client, agent=agent)
        await exited(client=client, agent=agent, quitting=True, pid=pid)

        shown = await preview(client=client, session_id=build)
        assert shown.status_code == 200, shown.text
        ready = await confirm(client=client, session_id=build, revision=shown.json()["revision"])
        assert ready.status_code == 200, ready.text
        opening = await open_note(client, build, build, ready.json()["revision"], missing=True)
        assert opening.status_code == 200, opening.text
        note = opening.json()
        assert (note["expected_holder"], note["part_label"], note["work_item_id"]) == (build, part, item_id)

        branch = await client.post(f"{FACTORY_WORK_ITEMS_PATH}/{item_id}/branch", headers=START, json={
            "ask_id": note["ask_id"], "resume_opened_seq": note["opened_seq"], "flow_agent": "build",
            "name": approved.json()["branch"], "environment": {},
        })
        assert branch.status_code == 200, branch.text
        assert branch.json()["branch"] == approved.json()["branch"]
        fresh = str(uuid4())
        request = {**original, "ask_id": note["ask_id"], "opened_seq": note["opened_seq"], "session_id": fresh}
        keys = ("ask_id", "opened_seq", "work_item_id", "flow_agent", "part_label")
        selection = {k: request[k] for k in keys}
        preflight = await client.post(f"{ROUTE}/preview", headers=WINDOW, json=selection)
        assert preflight.status_code == 200, preflight.text
        assert (preflight.json()["holder_session_id"], preflight.json()["holder_busy"]) == (build, False)
        new_go = await check(client, session_id=fresh, ask_id=note["ask_id"], expected_opened_seq=note["opened_seq"])
        assert new_go.status_code == 200, new_go.text
        after_go = await client.post(f"{ROUTE}/preview", headers=WINDOW, json=selection)
        assert after_go.status_code == 200, after_go.text
        assert (after_go.json()["holder_session_id"], after_go.json()["holder_busy"]) == (build, False)

        # The original ordinary opening has no right to take a Done writer's folder.
        ordinary = await client.post(f"{ROUTE}/preview", headers=WINDOW, json={k: original[k] for k in keys})
        assert ordinary.status_code == 200, ordinary.text
        assert (ordinary.json()["holder_session_id"], ordinary.json()["holder_busy"]) == (build, True)
        # Even on the exact continuation ask, only the session that consumed its go can take the checkout.
        rival = await client.post(ROUTE, headers=WINDOW, json={
            **request, "session_id": str(uuid4()), "expected_holder_session_id": build,
        })
        assert rival.status_code == 409
        stale = await client.post(ROUTE, headers=WINDOW, json={**request, "expected_holder_session_id": None})
        assert stale.status_code == 409 and stale.json()["holder_session_id"] == build
        assert (await client.get(f"{ROUTE}/authority/{build}", headers=WINDOW)).json()["authorized"]
        taken = await client.post(ROUTE, headers=WINDOW, json={**request, "expected_holder_session_id": note["expected_holder"]})
        assert taken.status_code == 200, taken.text
        assert taken.json()["worktrees"][0]["path"] == str(draft.parent) and draft.read_text() == "Keep the writer's work."

        await _spawn(client, fresh, folders=taken.json()["worktrees"])
        assert (await client.get(f"{ROUTE}/authority/{fresh}", headers=WINDOW)).json()["authorized"]
        old = (await client.get(f"{ROUTE}/authority/{build}", headers=WINDOW)).json()
        assert (old["authorized"], old["holder_session_id"]) == (False, fresh)
        launches = [e for e in events_after(db_uri=store.db_uri, after=0)
                    if e.kind == "session.launching" and e.data.get("continues") == build]
        assert [(e.session_id, e.work_item_id, e.data["flow_agent"]) for e in launches] == [(fresh, item_id, "build")]
