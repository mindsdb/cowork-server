"""A writer's live permission and Git checkout survive until the window confirms their current state."""

from pathlib import Path

from cowork.coding.project_models import RepositoryResource
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.work_item_lifecycle import _pending
from cowork.factory.work_items import get_work_item
from tests.factory import test_start_box
from tests.factory.test_ask_broker import Hold
from tests.factory.test_handoff_answers import _branch_start, _gate, _launch_writer, _only_card, _release, _start_item
from tests.factory.test_launch_go import OWNER
from tests.factory.test_start_box import START
from tests.factory.test_worktrees import worktree_list
from tests.factory.test_session_end import Store, ask_row, open_ask
from tests.factory.test_work_item_branch import Repository, git


api = test_start_box.api
body = test_start_box.body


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
        _pending(store.db_uri)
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
        assert not checkout.exists() and not git(repo.checkout, "branch", "--list", branch)
        assert (repo.checkout / "notes.txt").read_text() == "the user's own edit\n"
