"""A coordinator's replacement starts as Manual starts an agent, whatever the go it replaces holds."""

from uuid import uuid4

from sqlmodel import select

from cowork.factory.contract import FACTORY_COORDINATOR_PATH
from cowork.factory.go_records import GoPick
from cowork.factory.models import AskRow
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_codex_tab import codex_check
from tests.factory.test_coordinator import _start
from tests.factory.test_coordinator_replacement import post_review, reviewed_replacement, window  # noqa: F401
from tests.factory.test_launch_go import START_HEADERS, check, store  # noqa: F401


def launch_go_of(db_uri: str, session_id: str) -> AskRow:
    with read_transaction(db_uri=db_uri) as db:
        return db.exec(select(AskRow).where(AskRow.launch_session_id == session_id)).one()


async def test_a_coordinators_replacement_takes_manuals_permission_whatever_the_previous_go_held(window, store):  # noqa: F811
    """The replaced coordinator's go holds Ask in the Inbox off and no permission mode, as a go an older build
    recorded holds them. The replacement's go copies that pick, and the go check still launches the replacement in
    ``default`` with Ask in the Inbox and keeps that pick on its go, which its relaunches and the next replacement
    read."""
    body = await reviewed_replacement(window, store)
    previous = launch_go_of(store.db_uri, body["target_session_id"])
    held = GoPick.model_validate({**previous.go_pick, "permission_mode": None, "ask_first": False})
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(AskRow, previous.ask_id).go_pick = held.model_dump(mode="json")
    opened = await post_review(window, body)
    assert opened.status_code == 200, opened.text
    with read_transaction(db_uri=store.db_uri) as db:
        copied = GoPick.model_validate(db.get(AskRow, opened.json()["ask_id"]).go_pick)
    assert (copied.permission_mode, copied.ask_first) == (None, False)
    new_id = str(uuid4())
    checked = await check(window, session_id=new_id, ask_id=opened.json()["ask_id"])
    assert checked.status_code == 200, checked.text
    assert (checked.json()["flow_agent"], checked.json()["permission_mode"], checked.json()["ask_first"]) == (
        "coordinator", "default", True,
    )
    kept = GoPick.model_validate(launch_go_of(store.db_uri, new_id).go_pick)
    assert (kept.permission_mode, kept.ask_first) == ("default", True)


async def test_a_codex_coordinators_replacement_starts_with_ask_in_the_inbox(window, store):  # noqa: F811
    """The replaced coordinator's go holds Ask in the Inbox off, as a go an older build recorded can. The replacement's
    go sets it when it copies that pick."""
    body = await reviewed_replacement(window, store, codex=True)
    previous = launch_go_of(store.db_uri, body["target_session_id"])
    held = GoPick.model_validate({**previous.go_pick, "ask_first": False})
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(AskRow, previous.ask_id).go_pick = held.model_dump(mode="json")
    opened = await post_review(window, body)
    assert opened.status_code == 200, opened.text
    with read_transaction(db_uri=store.db_uri) as db:
        copied = GoPick.model_validate(db.get(AskRow, opened.json()["ask_id"]).go_pick)
    assert copied == held.model_copy(update={"ask_first": True})
    checked = await codex_check(window, session_id=str(uuid4()), ask_id=opened.json()["ask_id"])
    assert checked.status_code == 200, checked.text
    assert (checked.json()["flow_agent"], checked.json()["permission_mode"], checked.json()["ask_first"]) == (
        "coordinator", None, True,
    )


async def test_an_older_codex_coordinators_go_launches_with_ask_in_the_inbox_and_keeps_it(window, store):  # noqa: F811
    """An older build recorded the coordinator's go with Ask in the Inbox off, and no process used it yet."""
    opened = await window.post(FACTORY_COORDINATOR_PATH, headers=START_HEADERS, json=_start(
        store.project_id, pick={"harness": "codex_tab", "model": "gpt-5.5", "effort": "high", "ultracode": False},
    ))
    assert opened.status_code == 201, opened.text
    ask_id, session_id = opened.json()["proposal_ask_id"], str(uuid4())
    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(AskRow, ask_id)
        older = GoPick.model_validate({**row.go_pick, "ask_first": False})
        row.go_pick = older.model_dump(mode="json")
    checked = await codex_check(window, session_id=session_id, ask_id=ask_id)
    assert checked.status_code == 200, checked.text
    assert (checked.json()["flow_agent"], checked.json()["ask_first"]) == ("coordinator", True)
    kept = GoPick.model_validate(launch_go_of(store.db_uri, session_id).go_pick)
    assert kept == older.model_copy(update={"ask_first": True})
