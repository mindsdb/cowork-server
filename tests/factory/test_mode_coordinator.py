"""A coordinator, a replacement included, starts in the Mode its project's next work item with no kind would,
whatever the go it replaces holds."""

from uuid import UUID, uuid4

import pytest
from sqlmodel import select

from cowork.factory.contract import FACTORY_COORDINATOR_PATH
from cowork.factory.go_records import GoPick
from cowork.factory.models import AskRow
from cowork.factory.project_modes import remember_mode
from cowork.factory.work_item_contracts import WorkItemMode
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_codex_tab import codex_check
from tests.factory.test_coordinator import _start
from tests.factory.test_coordinator_replacement import post_review, reviewed_replacement, window  # noqa: F401
from tests.factory.test_launch_go import START_HEADERS, check, store  # noqa: F401
from tests.factory.test_suggested_picks import put_work_settings, work_settings_store  # noqa: F401 - the fixture.

CLAUDE_PICK = {"harness": "claude_code", "model": "claude-opus-5-5", "effort": "high", "ultracode": False}
NO_AUTO_PICK = {**CLAUDE_PICK, "model": "claude-haiku-4-5", "effort": None}


def launch_go_of(db_uri: str, session_id: str) -> AskRow:
    with read_transaction(db_uri=db_uri) as db:
        return db.exec(select(AskRow).where(AskRow.launch_session_id == session_id)).one()


async def project_mode(window, store, *, setting: WorkItemMode | None, picked: WorkItemMode | None) -> None:  # noqa: F811
    """Set the person's mode for new work items and the project's last pick, each left as it is when None."""
    if setting is not None:
        await put_work_settings(window, new_work_item_mode=setting)
    if picked is not None:
        with write_transaction(db_uri=store.db_uri) as db:
            remember_mode(session=db, project_id=UUID(str(store.project_id)), mode=picked)


#: The person's mode for new work items, the project's last pick, the coordinator's pick, and the Mode, permission
#: mode and Ask in the Inbox its launch takes.
COORDINATOR_STARTS = [
    ("nothing set", None, None, CLAUDE_PICK, ("manual", "default", True)),
    ("the setting Auto", "auto", None, CLAUDE_PICK, ("auto", "auto", False)),
    ("the project's pick Auto", "manual", "auto", CLAUDE_PICK, ("auto", "auto", False)),
    ("the project's pick Manual", "manual", "manual", CLAUDE_PICK, ("manual", "default", True)),
    ("the setting Auto over the project's pick Manual", "auto", "manual", CLAUDE_PICK, ("auto", "auto", False)),
    ("Auto on a model with no auto mode", "auto", None, NO_AUTO_PICK, ("auto", "default", True)),
]


@pytest.mark.parametrize(("case", "setting", "picked", "pick", "starts"), COORDINATOR_STARTS,
                         ids=[row[0] for row in COORDINATOR_STARTS])
async def test_a_coordinator_starts_in_its_projects_mode_at_the_launch(
    window, store, work_settings_store, case, setting, picked, pick, starts,  # noqa: F811
):
    """The Mode is read at the launch, so one set after the go still counts."""
    opened = await window.post(FACTORY_COORDINATOR_PATH, headers=START_HEADERS, json=_start(store.project_id, pick=pick))
    assert opened.status_code == 201, opened.text
    await project_mode(window, store, setting=setting, picked=picked)
    session_id = str(uuid4())
    checked = await check(window, session_id=session_id, ask_id=opened.json()["proposal_ask_id"])
    assert checked.status_code == 200, checked.text
    mode, permission_mode, ask_first = starts
    assert (checked.json()["mode"], checked.json()["permission_mode"], checked.json()["ask_first"]) == starts
    kept = GoPick.model_validate(launch_go_of(store.db_uri, session_id).go_pick)
    assert (kept.mode, kept.permission_mode, kept.ask_first) == (mode, permission_mode, ask_first)


@pytest.mark.parametrize("mode", ["manual", "auto"])
async def test_a_coordinators_replacement_takes_the_projects_mode_whatever_the_previous_go_held(
    window, store, work_settings_store, mode,  # noqa: F811
):
    """The replaced coordinator's go holds Ask in the Inbox off and no permission mode, as a go an older build
    recorded holds them. The replacement's go copies that pick, and the go check still launches the replacement in
    the project's Mode and keeps that pick on its go, which its relaunches and the next replacement read."""
    await project_mode(window, store, setting=mode, picked=None)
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
    permission = ("auto", False) if mode == "auto" else ("default", True)
    assert (checked.json()["flow_agent"], checked.json()["permission_mode"], checked.json()["ask_first"]) == (
        "coordinator", *permission,
    )
    kept = GoPick.model_validate(launch_go_of(store.db_uri, new_id).go_pick)
    assert (kept.mode, kept.permission_mode, kept.ask_first) == (mode, *permission)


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
