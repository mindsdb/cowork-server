"""Plan's sign-off names the newest version of the User story made while Plan worked, which its plan replaces: the
person's edit or the coordinator's, whatever starts Plan again between the edit and the click (a restore after a quit, a
Send back, a run again or a continue from a resume card), and whatever agent records the person deletes."""

from datetime import timedelta
from uuid import uuid4

import pytest

from cowork.factory import events as ev
from cowork.factory import library
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.handoffs import sign_off_then
from cowork.factory.models import FactoryWorkItemRow, PageVersionRow
from cowork.factory.records_delete import delete_all_records
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.test_handoff_answers import _answer, _launch, _only_card, _submit_draft
from tests.factory.test_handoffs import asks, running
from tests.factory.test_hosted_tab_relaunch import exited, launched, relaunch
from tests.factory.test_launch_go import OWNER, _client, store  # noqa: F401 - store is a fixture
from tests.factory.test_send_back_starts import ATTEMPT
from tests.factory.test_start_draft_sign_off import answer
from tests.factory.test_user_story_pages import PLAN, sign_off, window_save
from tests.factory.test_work_item_note_append import coordinator_of

caller = mcp.caller
api = start_box.api
body = start_box.body

EDIT = "Only the nightly sync."


class Story:
    """The User story of one work item of the test's account."""

    def __init__(self, *, db_uri: str, work_item_id: str) -> None:
        self.db_uri = db_uri
        self.work_item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=work_item_id)
        self.page_id = self.work_item.notes_page_id

    def edit(self) -> int:
        """The version that holds the person's edit in the window."""
        own = {"db_uri": self.db_uri, "owner_user_id": OWNER, "page_id": self.page_id}
        return library.save_page_version(
            **own, base_version=library.get_page(**own).version, markdown=EDIT, summary=None, save_id=str(uuid4()),
        ).version

    def text(self) -> str:
        return library.get_page(db_uri=self.db_uri, owner_user_id=OWNER, page_id=self.page_id).body_markdown


@pytest.mark.parametrize("shown", [False, True], ids=["edited after the card opened", "the card names the edit"])
async def test_a_restore_never_hides_an_edit_from_plans_sign_off(store, monkeypatch, shown):  # noqa: F811
    """Cowork quits between the edit and the Sign off, and its restore writes the agent a new launch while the
    sign-off stays open."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactoryWorkItemRow, store.work_item_id).work_kind = "feature"
    story = Story(db_uri=store.db_uri, work_item_id=store.work_item_id)
    async with _client() as client:
        agent = await launched(client=client, store=store)
        if shown:
            version = story.edit()
        card = _submit_draft(db_uri=store.db_uri, item=get_work_item(
            db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id,
        ), sid=agent.session_id, draft=PLAN)
        if not shown:
            version = story.edit()
        assert card.handoff.then.replaces_edit == (version if shown else None)
        await exited(client=client, agent=agent, quitting=True)
        restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert restored.status_code == 200, restored.text

        if not shown:
            refused = await _answer(client, card, "sign_off")
            assert (refused.status_code, refused.json()) == (409, {"reason": "ask_reopened"})
            assert story.text() == EDIT
            card = _only_card(store)
        assert (card.state, card.handoff.then.replaces_edit) == ("open", version)
        # The card names the edit, so this click replaces it.
        signed = await _answer(client, card, "sign_off")
        assert signed.status_code == 200, signed.text
    assert story.text() == PLAN


async def test_an_edit_made_before_a_send_back_still_counts_on_the_next_draft(api, body, factory_home):  # noqa: F811
    """The new attempt is another session, whose first launch comes after the edit."""
    async with api as client:
        started = await client.post(FACTORY_WORK_ITEMS_PATH, headers=start_box.START,
                                    json={**body, "work_kind": "feature", "pick": ATTEMPT})
        assert started.status_code == 201, started.text
        plan = await _launch(client, started.json()["proposal_ask_id"])
        story = Story(db_uri=factory_home.db_uri, work_item_id=started.json()["id"])
        draft = _submit_draft(db_uri=factory_home.db_uri, item=story.work_item, sid=plan, draft="Write the guide")
        version = story.edit()
        assert (await _answer(client, draft, "send_back", note="Name the audience.")).status_code == 200
        redo = _only_card(factory_home)
        assert (await _answer(client, redo, "start", pick=ATTEMPT, by_send_back=True)).status_code == 200
        again = await _launch(client, redo.ask_id)
        second = _submit_draft(db_uri=factory_home.db_uri, item=story.work_item, sid=again, draft=PLAN)
    assert again != plan
    assert second.handoff.then.replaces_edit == version


@pytest.mark.parametrize("link", ["redo_of", "continues"])
def test_an_edit_made_in_an_earlier_session_of_the_plan_counts(caller, factory_work_item_project, link):  # noqa: F811
    item, scope, sid, _, _ = running(caller, factory_work_item_project)
    version = window_save(scope, item, base=1, markdown=EDIT).version
    append_event(db_uri=scope.db_uri, event=ev.SessionLaunching(
        user_id=scope.user_id, project_id=scope.project_id, session_id="later", work_item_id=item.id,
        harness=scope.harness, source="launcher",
        data=ev.SessionLaunchingData(name="later", mode="manual", flow_agent="start_work", **{link: sid}),
    ))
    with read_transaction(db_uri=scope.db_uri) as db:
        launch, _ = last_launch_state_in_transaction(session=db, session_id="later")
        then = sign_off_then(session=db, item=item, flow_agent="start_work", launch=launch, suggested=None)
    assert then.replaces_edit == version


async def test_an_edit_older_than_the_signed_plan_does_not_count_when_the_same_session_plans_again(
    caller, api, factory_work_item_project,  # noqa: F811
):
    item, scope, _, token, client = running(caller, factory_work_item_project)
    window_save(scope, item, base=1, markdown=EDIT)
    async with api as web:
        await sign_off(web, client, token, scope, draft=PLAN)
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=f"{PLAN}\n\nThen tell the user.")
        gate = asks(scope)[-1]
        assert (gate.kind, gate.state) == ("sign_off", "open")
        assert "replaces_edit" not in gate.handoff["then"]
        # An edit of the signed plan itself does.
        window_save(scope, item, base=3, markdown=f"{PLAN}\n\nLog each retry.")
        assert (await answer(web, gate, "sign_off")).json() == {"reason": "ask_reopened"}
    assert asks(scope)[-1].handoff["then"]["replaces_edit"] == 4


@pytest.mark.parametrize("while_the_draft_waits", [False, True])
async def test_the_line_the_coordinator_adds_while_plan_works_counts(
    caller, api, factory_work_item_project, while_the_draft_waits,  # noqa: F811
):
    """The person asked the coordinator for that line, and the signed plan takes it off the page too."""
    item, scope, _, token, client = running(caller, factory_work_item_project)

    async def add_a_line():
        assert await mcp.library_call(client, coordinator_of(scope), "work_item_note_append", work_item_id=item.id,
                                      markdown=EDIT) == {"version": 2}

    if not while_the_draft_waits:
        await add_a_line()
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=PLAN)
    gate = asks(scope)[-1]
    async with api as web:
        if while_the_draft_waits:
            assert "replaces_edit" not in gate.handoff["then"]
            await add_a_line()
            assert (await answer(web, gate, "sign_off")).json() == {"reason": "ask_reopened"}
            gate = asks(scope)[-1]
        assert gate.handoff["then"]["replaces_edit"] == 2
        assert (await answer(web, gate, "sign_off")).status_code == 200


@pytest.mark.parametrize("later", ["the person's", "the coordinator's"])
async def test_only_news_opens_a_card_that_names_a_replaced_version_again(
    caller, api, factory_work_item_project, later,  # noqa: F811
):
    """The person who reads the line and edits on reads nothing new in it, so their next click signs off, and their
    last edit stays in Versions. A line the coordinator added since is news."""
    item, scope, _, token, client = running(caller, factory_work_item_project)
    window_save(scope, item, base=1, markdown=EDIT)
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=PLAN)
    gate = asks(scope)[-1]
    assert gate.handoff["then"]["replaces_edit"] == 2
    window_save(scope, item, base=2, markdown=f"{EDIT} Log each retry.")
    if later == "the coordinator's":
        assert await mcp.library_call(client, coordinator_of(scope), "work_item_note_append", work_item_id=item.id,
                                      markdown="Tell the user.") == {"version": 4}
    async with api as web:
        answered = await answer(web, gate, "sign_off")
        if later == "the coordinator's":
            assert (answered.status_code, answered.json()) == (409, {"reason": "ask_reopened"})
            gate = asks(scope)[-1]
            assert (gate.state, gate.handoff["then"]["replaces_edit"]) == ("open", 4)
            answered = await answer(web, gate, "sign_off")
        assert answered.status_code == 200, answered.text
    story = {"db_uri": scope.db_uri, "owner_user_id": scope.user_id, "page_id": item.notes_page_id}
    assert library.get_page(**story).body_markdown == PLAN
    assert library.get_page_version(**story, version=3).body_markdown == f"{EDIT} Log each retry."


def test_a_version_from_before_plan_started_does_not_count(
    caller, factory_work_item_project,  # noqa: F811
):
    item, scope, sid, _, _ = running(caller, factory_work_item_project)
    window_save(scope, item, base=1, markdown=EDIT)
    with write_transaction(db_uri=scope.db_uri) as db:
        db.get(PageVersionRow, (item.notes_page_id, 2)).created_at -= timedelta(days=1)
    with read_transaction(db_uri=scope.db_uri) as db:
        launch, _ = last_launch_state_in_transaction(session=db, session_id=sid)
        then = sign_off_then(session=db, item=item, flow_agent="start_work", launch=launch, suggested=None)
    assert then.replaces_edit is None


async def test_an_edit_counts_after_the_person_deletes_every_agents_records(store, monkeypatch):  # noqa: F811
    """The delete keeps the newest launch of an agent that runs alone, so a restored Plan's start is gone."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactoryWorkItemRow, store.work_item_id).work_kind = "feature"
    story = Story(db_uri=store.db_uri, work_item_id=store.work_item_id)
    async with _client() as client:
        agent = await launched(client=client, store=store)
        version = story.edit()
        await exited(client=client, agent=agent, quitting=True)
        restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert restored.status_code == 200, restored.text
        delete_all_records(db_uri=store.db_uri, user_id=OWNER)
        card = _submit_draft(db_uri=store.db_uri, item=story.work_item, sid=agent.session_id, draft=PLAN)
    assert card.handoff.then.replaces_edit == version


@pytest.mark.parametrize("link", ["redo_of", "continues"])
async def test_with_plans_first_launch_gone_an_edit_counts_from_the_signed_version_or_the_first(
    caller, api, factory_work_item_project, link,  # noqa: F811
):
    item, scope, _, token, client = running(caller, factory_work_item_project)
    append_event(db_uri=scope.db_uri, event=ev.SessionLaunching(
        user_id=scope.user_id, project_id=scope.project_id, session_id="later", work_item_id=item.id,
        harness=scope.harness, source="launcher",
        data=ev.SessionLaunchingData(name="later", mode="manual", flow_agent="start_work", **{link: "deleted"}),
    ))

    def replaced() -> int | None:
        with read_transaction(db_uri=scope.db_uri) as db:
            launch, _ = last_launch_state_in_transaction(session=db, session_id="later")
            return sign_off_then(
                session=db, item=item, flow_agent="start_work", launch=launch, suggested=None).replaces_edit

    # The text the work item was made with is what Plan started from.
    assert replaced() is None
    window_save(scope, item, base=1, markdown=EDIT)
    with write_transaction(db_uri=scope.db_uri) as db:
        db.get(PageVersionRow, (item.notes_page_id, 2)).created_at -= timedelta(days=1)
    assert replaced() == 2
    async with api as web:
        await sign_off(web, client, token, scope, draft=PLAN)
    assert replaced() is None
    window_save(scope, item, base=3, markdown=f"{PLAN}\n\nLog each retry.")
    assert replaced() == 4
