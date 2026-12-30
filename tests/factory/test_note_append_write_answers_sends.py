"""An agent's append to a work item's User story is its save of that page, so it answers a tray send on the page as a
``library_write`` save answers one on its page. A Sign off saves the User story too, but it is the person's click and
answers nothing."""

import pytest

from cowork.factory import events
from cowork.factory.contract import FACTORY_TRAY_SEND_PATH
from cowork.factory.event_stream import append_event
from cowork.factory.library import change_user_story, save_signed_user_story
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.user_story import StoryUpdate
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import write_transaction
from tests.factory.test_tray_joins import _delivery, _prompt, _send
from tests.factory.tray_setup import (
    FIRST,
    MAIN,
    OWNER,
    WRITER,
    add_note,
    hook,
    hook_capability,
    set_state,
    spawn,
    written,
)


@pytest.mark.parametrize("signed_off", [False, True], ids=["an append", "a Sign off"])
def test_an_append_in_the_reading_turn_answers_the_send_on_the_user_story_and_a_sign_off_answers_none(
    *, factory_home, library_api, handoff_held, factory_work_item_project, signed_off,
):
    run_factory_migrations(db_uri=factory_home.db_uri)
    item = create_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=factory_work_item_project,
                            item=WorkItemCreate(title="Fix the clock test", text=FIRST))
    # The project's coordinator, the one recipient a description's tray offers, since no agent wrote the page.
    seq = append_event(db_uri=factory_home.db_uri, event=events.SessionLaunching(
        user_id=OWNER, project_id=factory_work_item_project, work_item_id=None, session_id=WRITER,
        harness="claude_code", source="launcher", data=events.SessionLaunchingData(
            name="Coordinator", mode="manual", flow_agent="coordinator", launch_mode="own_login",
        ),
    )).row.seq
    spawn(db_uri=factory_home.db_uri, expected_seq=seq)
    set_state(db_uri=factory_home.db_uri, state="idle")

    added = add_note(client=library_api, page_id=item.notes_page_id)
    sent = library_api.post(FACTORY_TRAY_SEND_PATH, headers=MAIN, json={
        "page_id": item.notes_page_id, "to": "coordinator",
        "notes": [{"note_id": added["note_id"], "resolved_version": 1, "line": 3, "number": 1}],
    })
    assert sent.status_code == 200, sent.text
    answer = sent.json()
    assert (answer["delivered"], answer["session_id"]) == ("to_type", WRITER)
    assert library_api.post(_delivery(send_id=answer["send_id"]), json=written(), headers=MAIN).json()["state"] == "typed"
    capability = hook_capability(db_uri=factory_home.db_uri, seq=seq)
    hook(capability=capability, kind="SessionStart", source="startup")
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"

    with write_transaction(db_uri=factory_home.db_uri) as session:
        if signed_off:
            saved = save_signed_user_story(
                session=session, item=item, draft="The clock drifts on Mondays.", ask_id="sign-off", session_id=WRITER,
                harness="claude_code",
            )
        else:
            saved = change_user_story(
                session=session, owner_user_id=OWNER, project_id=factory_work_item_project, work_item_id=item.id,
                page_id=item.notes_page_id, change=lambda head: StoryUpdate(f"{head}\n\nThe clock drifts on Mondays."),
                session_id=WRITER, harness="claude_code",
            )
    assert saved.version == 2

    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == (
        ("read", None) if signed_off else ("answered", saved.version)
    )
