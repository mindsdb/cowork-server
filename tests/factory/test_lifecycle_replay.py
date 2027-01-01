"""Replay the same Inbox scenarios through the base and candidate HTTP routes."""

import json
from pathlib import Path
from uuid import uuid4

from cowork.factory.ask_records import Handoff
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, get_work_item, start_work_item
from tests.factory.test_session_end import Store, ask_row, launch, open_ask
from tests.factory.test_start_box import OWNER, START, api


CORPUS = Path(__file__).with_name("fixtures") / "lifecycle_close_14f0783b8.json"


async def test_close_checks_in_both_directions(factory_home, factory_work_item_project, api):
    db_uri, project_id = factory_home.db_uri, factory_work_item_project
    scope = {"db_uri": db_uri, "owner_user_id": OWNER}
    scenarios = json.loads(CORPUS.read_text())["cases"]
    results = []

    async with api as client:
        for scenario in scenarios:
            name, kind, action = scenario["name"], scenario["ask"], scenario["action"]
            item = create_work_item(**scope, project_id=project_id, item=WorkItemCreate(title=name))
            store = Store(db_uri, project_id, item.id)
            session_id = launch(store)[0] if scenario["running"] else str(uuid4())
            start_work_item(
                **scope, work_item_id=item.id, session_id=session_id, flow_step="build",
                start_line="Build", launch_id=session_id,
            )
            ask_id = None
            if kind:
                fields = {}
                if kind in {"next_agent", "rerun"}:
                    fields["handoff"] = Handoff(
                        kind="next", flow_agent="build", report_written=True,
                        redo_of=session_id if kind == "rerun" else None,
                    )
                ask_id = open_ask(store, session_id, "next_agent" if kind == "rerun" else kind, **fields)

            response = await client.post(f"/api/v1/factory/work-items/{item.id}/{action}", headers=START, json={})
            body = response.json()
            results.append({
                "case": name,
                "http": response.status_code,
                "confirmation": body.get("needs_confirm"),
                "state": get_work_item(**scope, work_item_id=item.id).state,
                "asks": [row["ask_id"] == ask_id for row in body.get("open_asks", [])],
                "agents": [row["session_id"] == session_id for row in body.get("running_agents", [])],
                "ask_state": ask_row(store, ask_id).state if ask_id else None,
            })

    print("LIFECYCLE_REPLAY " + json.dumps(results, separators=(",", ":")))
    for scenario, row in zip(scenarios, results, strict=True):
        assert row["http"] == 200, row
        assert row["confirmation"] is scenario["should_confirm"], row
        expected_state = "done" if scenario["action"] == "done" else "dropped"
        assert row["state"] == ("in_progress" if scenario["should_confirm"] else expected_state), row
        assert row["asks"] == ([True] if scenario["names_ask"] else []), row
        assert row["agents"] == ([True] if scenario["running"] else []), row
        assert row["ask_state"] == scenario["ask_state"], row
