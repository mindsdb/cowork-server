"""``user_story_update``: the agent that runs a work item's current stage keeps the User story's State section and its
acceptance checkboxes, and nothing else on the page."""

import json
from datetime import UTC, datetime
from typing import get_args

import pytest
from sqlmodel import select

from cowork.factory import mcp_tools
from cowork.factory.anton_bridge import agent_scope, agent_tools
from cowork.factory.ask_answers import LinearTicketAnswer
from cowork.factory.ask_broker import settle_in_transaction
from cowork.factory.ask_records import Harness
from cowork.factory.go_records import GoPick
from cowork.factory.models import AskRow, FactoryWorkItemRow
from cowork.factory.schemas import FACTORY_API_MARKERS_DIR, SnapshotWorkItem, factory_api_markers
from cowork.factory.work_item_contracts import FlowAgent
from cowork.factory.work_items import join_work_item
from cowork.factory.write_path import write_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.test_handoffs import running
from tests.factory.test_session_end import Store, open_ask
from tests.factory.test_user_story_pages import sign_off, window_save
from tests.factory.test_work_item_note_append import coordinator_of, note_reports, note_text, versions

caller = mcp.caller
api = start_box.api

TOOL = "user_story_update"
UPDATERS: tuple[FlowAgent, ...] = ("build", "debug", "review", "answer")
PLAN = """# Retry the sync

The sync stops at the first error.

## Acceptance criteria

- [ ] It retries three times.
- [ ] It shows the error.

## State

Nothing started.
"""
NOT_THE_STAGES_AGENT = (
    "wrong_agent: Only the agent that runs the work item's current stage updates its User story, and no agent of one"
    " part does. Record your work in your section of the Findings with library_write."
)


def started(scope, name, *, flow_agent="build", part_label=None, harness=None):
    """The token of an agent that a click's go started, with the work item on that agent's stage, as the go leaves
    both once the agent launched."""
    harness = harness or scope.harness
    ask_id = open_ask(Store(db_uri=scope.db_uri, project_id=scope.project_id, work_item_id=scope.work_item_id),
                      None, "next_agent")
    now = datetime.now(UTC)
    with write_transaction(db_uri=scope.db_uri) as db:
        ask = db.get(AskRow, ask_id)
        ask.user_id, ask.state, ask.decision, ask.go_by = scope.user_id, "answered", "start", "click"
        ask.proposal = {**ask.proposal, "flow_agent": flow_agent, **({"part_label": part_label} if part_label else {})}
        ask.go_pick = GoPick(flow_agent=flow_agent, harness=harness, mode="manual").model_dump(mode="json")
        ask.go_recorded_at, ask.go_used_at, ask.launch_session_id = now, now, name
        item = db.get(FactoryWorkItemRow, scope.work_item_id)
        item.flow_step, item.state = flow_agent, "in_progress"
        db.add(ask)
        db.add(item)
    join_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=scope.work_item_id, session_id=name)
    return mcp.agent_token(scope, name, flow_agent=flow_agent, harness=harness, with_record=True)


@pytest.fixture
def signed_story(caller, api, factory_work_item_project):  # noqa: F811
    """A work item whose signed User story is version 2, as (item, scope, the Plan agent's token, the MCP client)."""
    async def make(draft=PLAN):
        item, scope, _, plan, client = running(caller, factory_work_item_project)
        async with api as web:
            await sign_off(web, client, plan, scope, draft=draft)
        return item, scope, plan, client

    return make


@pytest.mark.parametrize("flow_agent", UPDATERS)
async def test_each_stages_current_agent_keeps_state_and_the_checkboxes(signed_story, factory_home, flow_agent):
    item, scope, _, client = await signed_story()
    agent = started(scope, "current", flow_agent=flow_agent)
    saved = await mcp.library_call(client, agent, TOOL, state="The retry is written.", checks=[
        {"criterion": "It retries three times.", "met": True},
    ])
    assert saved == {"version": 3}
    expected = PLAN.replace("Nothing started.", "The retry is written.").replace("[ ] It retries", "[x] It retries")
    assert note_text(factory_home, item.notes_page_id) == expected
    assert versions(factory_home, item.notes_page_id)[2:] == [(3, 2, "session", "current")]
    session, source, work_item_id, data = note_reports(factory_home, item.notes_page_id)[-1]
    assert (session, source, work_item_id, data["report_kind"], data["version"]) == ("current", "mcp", item.id, "user_story", 3)

    # A checkbox that already says so and a State that reads the same make no version.
    again = await mcp.library_call(client, agent, TOOL, state="The retry is written.", checks=[
        {"criterion": "It retries", "met": True},
    ])
    assert again == {"version": 3}
    assert len(versions(factory_home, item.notes_page_id)) == 3


async def test_only_the_stages_newest_agent_updates_the_story(signed_story, factory_home):
    item, scope, _, client = await signed_story()
    first = started(scope, "first")
    second = started(scope, "second")
    assert await mcp.library_call(client, first, TOOL, state="From the first attempt.") == NOT_THE_STAGES_AGENT
    assert await mcp.library_call(client, second, TOOL, state="From the second.") == {"version": 3}
    # Once Review starts, Build's agent can't write over what Review says.
    reviewer = started(scope, "reviewer", flow_agent="review")
    assert await mcp.library_call(client, second, TOOL, state="Late from Build.") == NOT_THE_STAGES_AGENT
    assert await mcp.library_call(client, reviewer, TOOL, state="In review.") == {"version": 4}
    # An agent that joined the work item with no go of its own isn't the stage's agent.
    join_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id, session_id="joined")
    joined = mcp.agent_token(scope, "joined", flow_agent="review")
    assert await mcp.library_call(client, joined, TOOL, state="From beside.") == NOT_THE_STAGES_AGENT
    assert note_text(factory_home, item.notes_page_id) == PLAN.replace("Nothing started.", "In review.")


async def split_plan(scope, client, token, *, labels):
    """The Build of ``token`` proposes parts named ``labels``, and the person approves the split."""
    parts = [{"label": label, "behavior": f"Part {label}", "repository_ids": [], "low_hours": 1, "high_hours": 2}
             for label in labels]
    await mcp.library_call(client, token, "step_done", agent_step="plan", summary="Split this fix", parts=parts)
    with write_transaction(db_uri=scope.db_uri) as db:
        plan = db.exec(select(AskRow).where(AskRow.work_item_id == scope.work_item_id, AskRow.kind == "plan_review")).one()
        settle_in_transaction(session=db, row=plan, decision="approve_review_edits", source="window", answered_in="inbox")


async def test_a_builds_part_is_refused_and_the_build_that_owns_the_split_is_not(signed_story, factory_home):
    item, scope, _, client = await signed_story()
    owner = started(scope, "owner")
    await split_plan(scope, client, owner, labels=["a"])
    part = started(scope, "part-a", part_label="a")
    assert await mcp.library_call(client, part, TOOL, state="Part a is done.") == NOT_THE_STAGES_AGENT
    assert await mcp.library_call(client, owner, TOOL, state="Two parts are in progress.") == {"version": 3}
    # A part that the work item's own list names is a part too.
    with write_transaction(db_uri=scope.db_uri) as db:
        row = db.get(FactoryWorkItemRow, item.id)
        row.parts = [{"label": "b", "behavior": "Show the error", "repository_ids": [], "low_hours": 1, "high_hours": 2,
                      "state": "running", "session_id": "owner"}]
        db.add(row)
    assert await mcp.library_call(client, owner, TOOL, state="Part b is done.") == NOT_THE_STAGES_AGENT
    assert note_text(factory_home, item.notes_page_id) == PLAN.replace("Nothing started.", "Two parts are in progress.")


async def test_a_build_whose_label_no_approved_split_names_owns_its_stage(signed_story, factory_home):
    """The coordinator can propose a Build with any label. With no split that names it, the Build runs the whole stage,
    and its frame tells it to update the story."""
    item, scope, _, client = await signed_story()
    builder = started(scope, "builder", part_label="API")
    assert await mcp.library_call(client, builder, TOOL, state="Built.") == {"version": 3}
    assert note_text(factory_home, item.notes_page_id) == PLAN.replace("Nothing started.", "Built.")


async def test_plan_and_the_coordinator_are_refused(signed_story, factory_home):
    item, scope, plan, client = await signed_story()
    refused = (
        "wrong_agent: Build, Debug, Review and Answer update the User story's State and acceptance checkboxes. Plan"
        " writes them in its draft."
    )
    for token in (plan, coordinator_of(scope)):
        assert await mcp.library_call(client, token, TOOL, state="Started.") == refused
    assert note_text(factory_home, item.notes_page_id) == PLAN


async def test_a_page_with_no_signed_plan_is_refused_with_the_findings_named(caller, factory_home, factory_work_item_project):
    item, scope, _, _, client = running(caller, factory_work_item_project)
    before = note_text(factory_home, item.notes_page_id)
    builder = started(scope, "builder")
    assert await mcp.library_call(client, builder, TOOL, state="Started.") == (
        "plan_not_signed: The User story holds the user's request, and no plan with a State section or acceptance"
        " criteria. Record your work in your section of the Findings with library_write."
    )
    assert note_text(factory_home, item.notes_page_id) == before


async def test_one_criterion_that_names_no_checkbox_refuses_the_whole_call(signed_story, factory_home):
    item, scope, _, client = await signed_story()
    builder = started(scope, "builder")
    refused = await mcp.library_call(client, builder, TOOL, state="Done.", checks=[
        {"criterion": "It retries three times.", "met": True}, {"criterion": "It logs the error.", "met": True},
    ])
    assert refused.startswith("criterion_not_found: ")
    assert "It retries three times." in refused and "It shows the error." in refused
    assert (await mcp.library_call(client, builder, TOOL, checks=[{"criterion": "It", "met": True}])).startswith(
        "criterion_ambiguous: ")
    assert versions(factory_home, item.notes_page_id)[-1][0] == 2
    assert note_text(factory_home, item.notes_page_id) == PLAN


@pytest.mark.parametrize(("arguments", "said"), [
    ({}, "Send state, checks or both"),
    ({"state": "x" * (mcp_tools.STATE_MAX_CHARS + 1)}, "State holds 2,001 characters. Keep it within 2,000"),
    ({"state": "The run used\nAPI_KEY=sample-value"}, "State, line 2: credential-shaped text"),
    ({"state": "# Retry the sync\n\nDone."}, "invalid_argument: "),
    ({"state": "Done.\n\n## Acceptance criteria\n\n- [x] It retries three times."}, "invalid_argument: "),
    ({"checks": [{"criterion": "It retries three times.", "met": "yes"}]}, "invalid_argument"),
    ({"state": "Done.", "work_item_id": "wi_other"}, "invalid_argument"),
], ids=["nothing sent", "too long", "a credential", "an h1", "an h2", "no boolean", "a work item named"])
async def test_arguments_that_would_change_more_are_refused(signed_story, factory_home, arguments, said):
    item, scope, _, client = await signed_story()
    builder = started(scope, "builder")
    refused = await mcp.library_call(client, builder, TOOL, **arguments)
    assert isinstance(refused, str) and refused.startswith("invalid_argument") and said in refused
    # The refusal never repeats the value it withheld.
    assert "sample-value" not in refused
    assert note_text(factory_home, item.notes_page_id) == PLAN


async def test_a_code_block_in_a_list_never_costs_the_sections_below_state(signed_story, factory_home):
    """Both writers of the page send a fence that opens on a list item's own line, and State is then updated again."""
    below = "\n## Links\n\n- https://example.com/design\n\n## My own notes\n\nKeep this.\n"
    item, scope, _, client = await signed_story(draft=PLAN + below)
    builder, coordinator = started(scope, "builder"), coordinator_of(scope)
    assert await mcp.library_call(client, builder, TOOL, state="The run:\n\n- ```sh\n  pytest -q\n  ```") == {"version": 3}
    added = "The user adds:\n\n1. ```sh\n   npm test\n   ```"
    assert await mcp.library_call(client, coordinator, "work_item_note_append", work_item_id=item.id,
                                  markdown=added) == {"version": 4}
    assert await mcp.library_call(client, builder, TOOL, state="Built.") == {"version": 5}
    assert note_text(factory_home, item.notes_page_id) == (
        PLAN.replace("## State", f"{added}\n\n## State").replace("Nothing started.", "Built.") + below)

    refused = "invalid_argument: A code block or an HTML block is left open"
    assert (await mcp.library_call(client, builder, TOOL, state="<pre>\npytest")).startswith(refused)
    assert (await mcp.library_call(client, coordinator, "work_item_note_append", work_item_id=item.id,
                                   markdown="<pre>\nnpm test")).startswith(refused)
    assert versions(factory_home, item.notes_page_id)[-1][0] == 5


async def test_the_users_own_edits_stay_in_the_window_and_in_the_file(signed_story, factory_home):
    item, scope, _, client = await signed_story()
    builder = started(scope, "builder")
    edited = PLAN.replace("The sync stops at the first error.", "The nightly sync stops at the first error.").replace(
        "- [ ] It shows the error.", "- [x] It shows the error.\n- [ ] It works offline.")
    window_save(scope, item, base=2, markdown=edited)
    assert await mcp.library_call(client, builder, TOOL, state="Done.", checks=[
        {"criterion": "It works offline.", "met": True},
    ]) == {"version": 4}
    expected = edited.replace("Nothing started.", "Done.").replace("[ ] It works offline", "[x] It works offline")
    assert note_text(factory_home, item.notes_page_id) == expected

    # An edit to the page's file outside Cowork is kept as its own version first.
    file = mcp._page_file(factory_home, item.notes_page_id)
    outside = expected.replace("It works offline.", "It works with no network.")
    file.write_text(outside, encoding="utf-8")
    assert await mcp.library_call(client, builder, TOOL, state="Shipped.") == {"version": 6}
    assert note_text(factory_home, item.notes_page_id) == outside.replace("Done.", "Shipped.")


async def test_a_signed_plan_with_no_state_section_gets_one_at_its_end(signed_story, factory_home):
    item, scope, _, client = await signed_story(draft="# Retry the sync\n\nRetry three times.")
    builder = started(scope, "builder")
    assert await mcp.library_call(client, builder, TOOL, state="Started.") == {"version": 3}
    assert note_text(factory_home, item.notes_page_id) == "# Retry the sync\n\nRetry three times.\n\n## State\n\nStarted.\n"
    assert (await mcp.library_call(client, builder, TOOL, checks=[{"criterion": "It retries", "met": True}])).startswith(
        "no_acceptance_checkboxes: ")


@pytest.mark.parametrize("harness", get_args(Harness))
def test_the_tool_is_listed_for_its_four_agents_on_every_harness(harness):
    tool = mcp_tools.TOOLS[TOOL]
    listed = [agent for agent in get_args(FlowAgent) if tool.offered_to(
        flow_agent=agent, harness=harness, work_item_id=None if agent == "coordinator" else "wi_1")]
    assert sorted(listed) == sorted(UPDATERS)
    assert not tool.offered_to(flow_agent="build", harness=harness, work_item_id=None)


async def test_an_anton_agent_updates_the_story_through_the_bridge(signed_story, factory_home):
    """Anton has no MCP client: its chat reaches the same tool, with its input model, handler and refusals."""
    item, scope, _, _ = await signed_story()
    started(scope, "anton-build", harness="anton")
    bridged = agent_scope(db_uri=scope.db_uri, session_id="anton-build")
    update, = [tool for tool in agent_tools(scope=bridged, session_id="anton-build") if tool.name == TOOL]
    outcome = await update.handler(None, {"state": "From Anton."})
    assert (outcome.ok, outcome.content) == (True, json.dumps({"version": 3}))
    refused = await update.handler(None, {"state": "## Goal"})
    assert not refused.ok and refused.content.startswith("invalid_argument: ")
    assert note_text(factory_home, item.notes_page_id) == PLAN.replace("Nothing started.", "From Anton.")
    assert factory_home.rows(
        sql="SELECT harness FROM factory_events WHERE kind = 'report.written' ORDER BY seq DESC LIMIT 1",
    ) == [("anton",)]


def test_the_contract_marker_names_what_the_change_adds():
    assert TOOL.replace("_", "-") in factory_api_markers()
    text = (FACTORY_API_MARKERS_DIR / "user-story-update.md").read_text(encoding="utf-8")
    assert TOOL in text and "409 user_story_signed with signed_version" in text
    assert "signed_story_version" in text and "signed_story_version" in SnapshotWorkItem.model_fields
    assert "coordinator_notes" in text and "coordinator_notes" in SnapshotWorkItem.model_fields
    assert "needs story_version" in text and "story_version" in LinearTicketAnswer.model_fields
