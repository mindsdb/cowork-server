"""A sign-off whose Sign off opens a next agent previews that agent's start: the start line on each harness
(``SignOffThen.next_start_line_heads``) and its worktree's ports (``branch_worktrees._opening``), so the window's picks
menu shows them before the click. A Send back's new attempt carries the time of the Send back (``Handoff.sent_back_at``),
which a reopen of its ask keeps."""

from datetime import UTC, datetime
from uuid import UUID

from cowork.coding.project_models import RepositoryResource
from cowork.factory.ask_broker import reopen_launch_ask
from cowork.factory.ask_records import Handoff
from cowork.factory.handoffs import sign_off_buttons
from cowork.factory.models import AskRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.project import Project
from tests.factory import test_start_box
from tests.factory.test_handoff_answers import _answer, _next_gates, _start_item, _submit_draft
from tests.factory.test_launch_go import OWNER, WINDOW
from tests.factory.test_worktrees import make_repository

api = test_start_box.api
body = test_start_box.body

ROUTE = "/api/v1/factory/worktrees/preview"
NOTE = "Keep the session store as it is. Fix only the cookie parser, and add the regression test."


def _plan_sign_off(db_uri: str, item_id: str, plan_session: str):
    item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
    return _submit_draft(db_uri=db_uri, item=item, sid=plan_session, draft="Repair the cookie parser.")


def _row(db_uri: str, ask_id: str) -> AskRow:
    with read_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
    assert row is not None
    return row


async def test_a_sign_offs_start_line_is_the_one_the_ask_its_sign_off_opens_proposes(api, body, factory_home):
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, plan = await _start_item(client, body, "feature")
        sign_off = _plan_sign_off(db_uri, item_id, plan)
        then = sign_off.handoff.then
        assert then.next_agent == "build" and then.next_pick is not None
        heads = then.next_start_line_heads
        assert heads is not None and set(heads) >= {"claude_code", "codex_tab"}
        # The heads name no button: a start line that moves after the sign-off opened changes no click.
        assert sign_off_buttons(then).next_start_line_heads is None
        signed = await _answer(client, sign_off, "sign_off")
        assert signed.status_code == 200, signed.text
    build, = _next_gates(db_uri, item_id)
    assert build.proposal.start_line == heads[build.proposal.harness]
    assert build.proposal.start_line_heads == heads


async def test_a_plan_sign_off_previews_builds_ports_and_builds_ask_takes_the_same_numbers(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    db_uri = factory_home.db_uri
    repo = make_repository(tmp_path, "app")
    add_work_item_project_resources(RepositoryResource(
        id="app", name="app", local_path=str(repo), source_url="https://github.com/example/app", default_branch="staging",
    ))
    with write_transaction(db_uri=db_uri) as db:
        db.get(Project, UUID(body["project_id"])).code_environment = {"port_names": ["PORT", "API_PORT"]}
    async with api as client:
        item_id, plan = await _start_item(client, body, "feature")
        sign_off = _plan_sign_off(db_uri, item_id, plan)
        opening = {"work_item_id": item_id, "flow_agent": "build", "ask_id": sign_off.ask_id,
                   "opened_seq": sign_off.opened_seq}
        shown = await client.post(ROUTE, headers=WINDOW, json=opening)
        assert shown.status_code == 200, shown.text
        ports = shown.json()["ports"]
        assert set(ports) == {"PORT", "API_PORT"}
        # Only the agent the Sign off opens, with no part, and never a prepare: a sign-off has no go.
        for wrong in ({"flow_agent": "review"}, {"part_label": "api"}):
            refused = await client.post(ROUTE, headers=WINDOW, json={**opening, **wrong})
            assert (refused.status_code, refused.json()["error"]) == (409, "opening_changed"), refused.text
        prepared = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
            **opening, "session_id": "8b0d2a52-6f27-4c55-9d4b-3b8f1f3e9a11", "expected_holder_session_id": None,
            "env": {},
        })
        assert (prepared.status_code, prepared.json()["error"]) == (409, "opening_changed"), prepared.text
        signed = await _answer(client, sign_off, "sign_off")
        assert signed.status_code == 200, signed.text
        gone = await client.post(ROUTE, headers=WINDOW, json=opening)
        assert (gone.status_code, gone.json()["error"]) == (409, "opening_changed"), gone.text
        build, = _next_gates(db_uri, item_id)
        taken = await client.post(ROUTE, headers=WINDOW, json={
            "work_item_id": item_id, "flow_agent": "build", "ask_id": build.ask_id, "opened_seq": build.opened_seq,
        })
    assert taken.status_code == 200, taken.text
    assert taken.json()["ports"] == ports


async def test_an_open_sign_off_carries_the_setting_and_folder_of_the_agent_it_opens_and_an_answered_one_none(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    """The picks menu reads the next agent's Claude settings in the folder that agent starts in, as the ask the
    Sign off opens reads them."""
    db_uri = factory_home.db_uri
    repo = make_repository(tmp_path, "app")
    add_work_item_project_resources(RepositoryResource(
        id="app", name="app", local_path=str(repo), source_url="https://github.com/example/app", default_branch="staging",
    ))
    async with api as client:
        item_id, plan = await _start_item(client, body, "feature")
        sign_off = _plan_sign_off(db_uri, item_id, plan)
        shown, = [ask for ask in read_factory_state(db_uri=db_uri).open_asks if ask.ask_id == sign_off.ask_id]
        assert shown.agent_folder is not None and shown.permission is not None
        signed = await _answer(client, sign_off, "sign_off")
        assert signed.status_code == 200, signed.text
    build, = _next_gates(db_uri, item_id)
    cards = {ask.ask_id: ask for ask in read_factory_state(db_uri=db_uri).open_asks}
    assert sign_off.ask_id not in cards
    assert (cards[build.ask_id].agent_folder, cards[build.ask_id].permission) == (shown.agent_folder, shown.permission)


async def test_a_sign_off_that_opens_no_next_agent_carries_no_setting_or_folder(api, body, factory_home):
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, plan = await _start_item(client, body, "feature")
        sign_off = _plan_sign_off(db_uri, item_id, plan)
    with write_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, sign_off.ask_id)
        handoff = Handoff.model_validate(row.handoff)
        row.handoff = handoff.model_copy(update={"then": handoff.then.model_copy(update={
            "next_agent": None, "next_pick": None, "next_start_line_heads": None, "goes_on": "draft_pr",
        })}).model_dump(mode="json")
    shown, = [ask for ask in read_factory_state(db_uri=db_uri).open_asks if ask.ask_id == sign_off.ask_id]
    assert (shown.agent_folder, shown.permission) == (None, None)


async def test_a_send_backs_new_attempt_keeps_the_time_of_the_send_back_through_a_reopen(api, body, factory_home):
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, plan = await _start_item(client, body, "feature")
        sign_off = _plan_sign_off(db_uri, item_id, plan)
        before = datetime.now(UTC)
        sent = await _answer(client, sign_off, "send_back", note=NOTE)
        after = datetime.now(UTC)
        assert sent.status_code == 200, sent.text
    redo, = _next_gates(db_uri, item_id)
    handoff = redo.handoff
    assert handoff.sent_back is not None and handoff.redo_of == plan
    assert before <= handoff.sent_back_at <= after
    # The note follows the opening words for the ask's harness on its own line.
    head = redo.proposal.start_line_heads[redo.proposal.harness]
    assert redo.proposal.start_line == f"{head}\n{NOTE}"
    folder = "/Users/someone/work/fixtures"
    with write_transaction(db_uri=db_uri) as db:
        reopen_launch_ask(session=db, row=db.get(AskRow, redo.ask_id), reason="extra_folder_unavailable", folder=folder)
    row = _row(db_uri, redo.ask_id)
    assert row.opened_at.replace(tzinfo=UTC) > handoff.sent_back_at
    assert Handoff.model_validate(row.handoff).sent_back_at == handoff.sent_back_at
    shown, = [ask for ask in read_factory_state(db_uri=db_uri).open_asks if ask.ask_id == redo.ask_id]
    assert (shown.launch_failure_reason, shown.launch_failure_folder) == ("extra_folder_unavailable", folder)
    assert shown.handoff.sent_back_at == handoff.sent_back_at


async def test_only_a_send_back_marks_its_ask_with_a_time(api, body, factory_home):
    db_uri = factory_home.db_uri
    async with api as client:
        item_id, plan = await _start_item(client, body, "feature")
        signed = await _answer(client, _plan_sign_off(db_uri, item_id, plan), "sign_off")
        assert signed.status_code == 200, signed.text
    build, = _next_gates(db_uri, item_id)
    assert (build.handoff.sent_back, build.handoff.sent_back_at) == (None, None)
