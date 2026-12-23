"""A Send back is the person's go for the agent's new attempt: its next-agent ask opens on the sent-back attempt's own
picks, marked ``sent_back`` ``starts``, and the window's Start marked ``by_send_back`` starts it with no click on the
card. The mark holds for that opening only, on that pick and line, and nowhere else."""

from uuid import UUID, uuid4

import pytest

from cowork.coding.project_models import RepositoryResource
from cowork.factory.ask_broker import reopen_launch_ask
from cowork.factory.ask_records import Handoff
from cowork.factory.contract import ExtraFoldersWrite
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.start_box import AgentProposal, propose_agent
from cowork.factory.models import AskRow, FactorySessionRecordRow
from cowork.factory.project_extra_folders import save_extra_folders
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_handoff_answers import (
    _answer, _branch_start, _gate, _launch_writer, _only_card, _release, _start_item, _submit_draft,
)
from tests.factory.test_launch_go import OWNER, check
from tests.factory.test_worktrees import git
from tests.factory.test_start_box import PICK, api, body  # noqa: F401 - api and body are fixtures
from tests.factory.test_worktrees import make_repository

NOTE = "Name the audience."
#: The picks the sent-back Plan launched on, which no kind or default of the test's user holds.
ATTEMPT = {**PICK, "model": "claude-sonnet-5-5", "effort": "low"}


def _row(home, ask_id: str) -> AskRow:
    with read_transaction(db_uri=home.db_uri) as db:
        row = db.get(AskRow, ask_id)
        db.expunge(row)
        return row


async def _sent_back_plan(client, body, home, *, pick=ATTEMPT):  # noqa: F811 - body is the fixture's value
    """A feature work item whose Plan, launched on ``pick``, had its draft sent back: the redo's card, open."""
    item_id, plan = await _start_item(client, {**body, "pick": pick}, "feature")
    item = get_work_item(db_uri=home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
    draft = _submit_draft(db_uri=home.db_uri, item=item, sid=plan, draft="Write the guide")
    sent = await _answer(client, draft, "send_back", note=NOTE)
    assert sent.status_code == 200, sent.text
    return plan, _only_card(home)


async def test_a_plans_send_back_opens_its_redo_on_the_attempts_own_picks_marked_to_start(api, body, factory_home):
    async with api as client:
        plan, redo = await _sent_back_plan(client, body, factory_home)
    assert (redo.kind, redo.handoff.kind, redo.handoff.redo_of, redo.handoff.sent_back) == ("next_agent", "next", plan, "starts")
    assert (redo.proposal.flow_agent, redo.proposal.model, redo.proposal.effort) == ("start_work", "claude-sonnet-5-5", "low")
    assert redo.proposal.start_line.endswith("\n" + NOTE)
    row = _row(factory_home, redo.ask_id)
    # The person's own call opened it, so its go records the user's start (launches._started_by).
    assert row.source == "window"
    assert row.start_opening["prefill_source"] == "sent_back_attempt"
    assert row.start_opening["prefill"]["model"] == "claude-sonnet-5-5"


async def test_a_codex_tab_plans_send_back_opens_its_redo_on_the_codex_tab(api, body, factory_home):
    # The kind's and the user's picks name Claude Code, so a redo on the kind's picks would leave the Codex tab.
    codex = {"harness": "codex_tab", "launch_mode": None, "model": "gpt-5", "effort": "high", "ultracode": False}
    async with api as client:
        item_id, plan = await _start_item(client, {**body, "pick": ATTEMPT}, "feature")
        with write_transaction(db_uri=factory_home.db_uri) as db:
            # The launch record a Codex tab's Plan leaves.
            row = db.get(FactorySessionRecordRow, plan)
            row.launch = {**row.launch, "launched": {**row.launch["launched"], **codex}}
        item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
        draft = _submit_draft(db_uri=factory_home.db_uri, item=item, sid=plan, draft="Write the guide")
        assert (await _answer(client, draft, "send_back", note=NOTE)).status_code == 200
    redo = _only_card(factory_home)
    assert redo.handoff.sent_back == "starts"
    assert (redo.proposal.harness, redo.proposal.model, redo.proposal.effort) == ("codex_tab", "gpt-5", "high")
    assert _row(factory_home, redo.ask_id).start_opening["prefill"]["harness"] == "codex_tab"


async def test_the_send_backs_start_records_the_persons_go_on_the_opened_pick(api, body, factory_home):
    async with api as client:
        _, redo = await _sent_back_plan(client, body, factory_home)
        started = await _answer(client, redo, "start", pick=ATTEMPT, by_send_back=True)
        assert started.status_code == 200, started.text
        # A second window's start of the same opening finds it answered.
        again = await _answer(client, redo, "start", pick=ATTEMPT, by_send_back=True)
        assert (again.status_code, again.json()["reason"]) == (409, "ask_closed")
    row = _row(factory_home, redo.ask_id)
    assert (row.decision, row.go_by, row.answered_in, row.go_pick["effort"]) == ("start", "click", "inbox", "low")


@pytest.mark.parametrize("change", ["pick", "start_line", "both_marks"])
async def test_a_send_back_start_off_the_opening_is_refused(api, body, factory_home, change):
    async with api as client:
        _, redo = await _sent_back_plan(client, body, factory_home)
        fields = {"pick": ATTEMPT, "by_send_back": True}
        if change == "pick":
            fields["pick"] = {**ATTEMPT, "effort": "high"}
        elif change == "start_line":
            fields["start_line"] = "Skip the note."
        else:
            fields["by_auto"] = True
        refused = await _answer(client, redo, "start", **fields)
    if change == "both_marks":
        assert refused.status_code == 422, refused.text
    else:
        assert (refused.status_code, refused.json()["reason"]) == (409, "go_changed")
    assert _row(factory_home, redo.ask_id).state == "open"


async def test_a_reopened_redo_waits_on_the_persons_start(api, body, factory_home):
    async with api as client:
        _, redo = await _sent_back_plan(client, body, factory_home)
        with write_transaction(db_uri=factory_home.db_uri) as db:
            reopen_launch_ask(session=db, row=db.get(AskRow, redo.ask_id), reason="spawn_failed")
        reopened = _only_card(factory_home)
        assert (reopened.handoff.sent_back, reopened.handoff.redo_of) == ("waits", redo.handoff.redo_of)
        refused = await _answer(client, reopened, "start", pick=ATTEMPT, by_send_back=True)
        assert (refused.status_code, refused.json()["reason"]) == (409, "go_changed")
        # The person's own Start still starts it.
        assert (await _answer(client, reopened, "start", pick=ATTEMPT)).status_code == 200


async def test_a_forged_send_back_start_on_a_sign_offs_next_agent_is_refused(api, body, factory_home):
    async with api as client:
        item_id, _ = await _start_item(client, body, "general")
        await _gate(client, item_id)
        answer = _only_card(factory_home)
        assert answer.handoff.sent_back is None and answer.proposal.flow_agent == "answer"
        refused = await _answer(client, answer, "start", pick=PICK, by_send_back=True)
        assert (refused.status_code, refused.json()["reason"]) == (409, "go_changed")
        assert (await _answer(client, answer, "start", pick=PICK)).status_code == 200


async def test_a_coordinator_proposals_card_cant_carry_the_send_backs_go(api, body, factory_home):
    """Even a proposal of the redo's agent with the redo's own line: only the redo's card holds the go."""
    async with api as client:
        _, redo = await _sent_back_plan(client, body, factory_home)
        proposal_id = propose_agent(
            db_uri=factory_home.db_uri, owner=OWNER, project_id=body["project_id"], proposed_by_session_id="coord",
            proposed_by_name="coord-name", proposal=AgentProposal(
                flow_agent="start_work", work_item_id=redo.work_item_id, start_line=redo.proposal.start_line,
            ),
        ).ask_id
        proposal = _row(factory_home, proposal_id)
        link = {"ask_id": proposal_id, "opened_seq": proposal.opened_seq}
        refused = await _answer(client, redo, "start", pick=ATTEMPT, by_send_back=True,
                                start_line=redo.proposal.start_line, coordinator_proposal=link)
        assert (refused.status_code, refused.json()["reason"]) == (409, "go_changed")
        assert _row(factory_home, redo.ask_id).state == "open"


@pytest.mark.parametrize("record", ["missing", "unstartable"])
async def test_a_redo_whose_attempt_cant_start_again_opens_on_the_kinds_picks_and_waits(api, body, factory_home, record):
    async with api as client:
        item_id, plan = await _start_item(client, {**body, "pick": ATTEMPT}, "feature")
        with write_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(FactorySessionRecordRow, plan)
            if record == "missing":
                db.delete(row)
            else:
                # A model id no Start takes, as a retired alias stored before the pattern.
                row.launch = {**row.launch, "launched": {**row.launch["launched"], "model": "not a model"}}
        item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item_id)
        draft = _submit_draft(db_uri=factory_home.db_uri, item=item, sid=plan, draft="Write the guide")
        assert (await _answer(client, draft, "send_back", note=NOTE)).status_code == 200
        redo = _only_card(factory_home)
        assert redo.handoff.sent_back == "waits"
        assert _row(factory_home, redo.ask_id).start_opening["prefill_source"] != "sent_back_attempt"
        refused = await _answer(client, redo, "start", pick=ATTEMPT, by_send_back=True)
        assert (refused.status_code, refused.json()["reason"]) == (409, "go_changed")


async def test_a_forged_send_back_start_on_the_first_build_makes_no_branch(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    checkout = make_repository(tmp_path, "parser")
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(checkout), default_branch="staging",
    ))
    async with api as client:
        item_id, _ = await _start_item(client, body, "small_fix")
        await _gate(client, item_id)
        build_gate = _only_card(factory_home)
        refused = await _branch_start(client, build_gate, pick=PICK, by_send_back=True)
        assert (refused.status_code, refused.json()) == (409, {"error": "ask_changed"})
        assert git(checkout, "branch", "--list", "work-item-fixture") == ""
        assert (await _branch_start(client, build_gate, pick=PICK)).status_code == 200


async def test_a_reviews_send_back_starts_build_again_on_builds_own_picks_through_the_branch_route(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(make_repository(tmp_path, "parser")), default_branch="staging",
    ))
    build_pick = {**PICK, "model": "claude-sonnet-5-5", "effort": "medium"}
    async with api as client:
        item_id, _ = await _start_item(client, body, "small_fix")
        await _gate(client, item_id)
        build_gate = _only_card(factory_home)
        assert (await _branch_start(client, build_gate, pick=build_pick)).status_code == 200
        build = await _launch_writer(client, build_gate)
        await _gate(client, item_id, "sign_off")
        assert (await _answer(client, _only_card(factory_home), "sign_off")).status_code == 200
        await _gate(client, item_id)
        review_gate = _only_card(factory_home)
        assert (await _answer(client, review_gate, "start", pick=PICK)).status_code == 200
        await _release(client, build)
        await _launch_writer(client, review_gate)
        await _gate(client, item_id, "sign_off")
        assert (await _answer(client, _only_card(factory_home), "send_back", note="Retry three times.")).status_code == 200
        redo = _only_card(factory_home)
        assert (redo.proposal.flow_agent, redo.handoff.redo_of, redo.handoff.sent_back) == ("build", build, "starts")
        assert (redo.proposal.model, redo.proposal.effort) == ("claude-sonnet-5-5", "medium")
        # An edited line is no Send back's start.
        refused = await _branch_start(client, redo, pick=build_pick, by_send_back=True, start_line="Skip it.")
        assert (refused.status_code, refused.json()) == (409, {"error": "ask_changed"})
        assert _row(factory_home, redo.ask_id).go_recorded_at is None
        started = await _branch_start(client, redo, pick=build_pick, by_send_back=True)
        assert started.status_code == 200, started.text
    row = _row(factory_home, redo.ask_id)
    assert (row.decision, row.go_by, Handoff.model_validate(row.handoff).sent_back) == ("start", "click", "starts")


async def test_a_send_backs_start_an_extra_folder_stops_reopens_its_card_with_the_note_and_the_folder(
    api, body, factory_home, tmp_path, monkeypatch,
):
    """The Send back's go met a missing extra folder at the go check: the redo's card opens again, waiting on the
    person's Start, with the note on its line and the folder it names. Its next Start the folder still stops is
    refused with no write."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    async with api as client:
        _, redo = await _sent_back_plan(client, body, factory_home)
        fixtures = tmp_path / "fixtures"
        fixtures.mkdir()
        save_extra_folders(db_uri=factory_home.db_uri, project_id=UUID(redo.project_id),
                           write=ExtraFoldersWrite(folders=[str(fixtures)]))
        fixtures.rmdir()
        started = await _answer(client, redo, "start", pick=ATTEMPT, by_send_back=True)
        assert started.status_code == 200, started.text
        refused = await check(client, session_id=str(uuid4()), ask_id=redo.ask_id)
        assert (refused.status_code, refused.json()["detail"]) == (409, "extra_folder_unavailable")
        card = _only_card(factory_home)
        assert (card.ask_id, card.state, card.handoff.sent_back) == (redo.ask_id, "open", "waits")
        assert (card.launch_failure_reason, card.launch_failure_folder) == ("extra_folder_unavailable", str(fixtures))
        assert card.handoff.sent_back_at == redo.handoff.sent_back_at
        assert card.proposal.start_line.endswith("\n" + NOTE)
        again = await _answer(client, card, "start", pick=ATTEMPT)
        assert again.status_code == 200, again.text
        still = await check(client, session_id=str(uuid4()), ask_id=redo.ask_id)
        assert (still.status_code, still.json()["detail"]) == (409, "extra_folder_unavailable")
    row = _row(factory_home, redo.ask_id)
    assert (row.state, row.go_used_at, row.launch_session_id) == ("answered", None, None)
    assert row.go_recorded_at is not None

