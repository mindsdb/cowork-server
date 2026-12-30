"""A launch keeps the steps its agent's skill declares wherever the agent owns its stage, and an approved plan never
sends a writer past a stop that no person has answered."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from cowork.factory import launches
from cowork.factory.ask_broker import record_opening_in_transaction, settle_in_transaction
from cowork.factory.ask_records import Ask, Handoff, ProposedPart
from cowork.factory.engine_plan_go import build_line
from cowork.factory.handoffs import StepDoneInput, step_done
from cowork.factory.models import AskRow, FactorySessionRow
from cowork.factory.otlp_store import LaunchSwitches
from cowork.factory.session_launches import active_launch_in_transaction, launch_scope
from cowork.factory.stage_steps import StageStep, resolve_steps
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_claude_agent_view import at
from tests.factory.test_engine_plan_go import your_build
from tests.factory.test_hosted_tab_relaunch import exited, launched, relaunch, signed_in, stop_now  # noqa: F401
from tests.factory.test_launch_go import (  # noqa: F401
    ASK, OWNER, Store, _client, _your_start_work, check, launches_of, recorded_go, store,
)
from tests.factory.test_note_continuation import open_note
from tests.factory.test_plan_picks import (
    AUTO_APPROVE, AUTO_AS_SHOWN, HELD, _auto_writer, answer, card, launched_writer, newest_ask,
)
from tests.factory.test_session_resume import confirm, preview, write_note
from tests.factory.test_snapshot_part_label import _launch_build, feature  # noqa: F401

DESIGN = '  cowork.steps: "design: Design (stop)"\n'
#: Start work's steps on a work item with no kind, with the stop ``DESIGN`` declares.
DESIGN_STEPS = ["draft", "ticket_draft", "design", "sign_off", "create_ticket"]


def recorded_steps(store: Store, session_id: str) -> list[str] | None:
    """The ids of the steps the session's launch recorded, or None when its skill declares none."""
    (launch,) = [row for row in launches_of(store) if row.session_id == session_id]
    steps = launch.data.get("stage_steps")
    return None if steps is None else [step["id"] for step in steps]


def declare(store: Store, *, session_id: str, steps: str, edits: bool = False) -> None:
    """Record ``steps`` on the agent's launch and its row, as a go does for a skill that declares them, or with
    ``edits`` for a kind's key over the person's own text."""
    with write_transaction(db_uri=store.db_uri) as db:
        launch = active_launch_in_transaction(session=db, session_id=session_id)
        resolved, _ = resolve_steps(declaration=steps, flow_agent=launch.data["flow_agent"], work_kind="feature",
                                    edits=edits)
        stored = [step.model_dump() for step in resolved]
        launch.data = {**launch.data, "stage_steps": stored}
        row = db.get(FactorySessionRow, session_id)
        row.projection = {**row.projection, "stage_steps": stored}
        db.add(launch)
        db.add(row)


def split_plan(store: Store, *, session_id: str, label: str, approved: bool) -> None:
    """Build's split plan with one part, which the person approved or which still waits for them."""
    ask_id = str(uuid4())
    with write_transaction(db_uri=store.db_uri) as db:
        record_opening_in_transaction(
            db=db, user_id=OWNER, project_id=store.project_id, source="sidecar",
            ask=Ask(ask_id=ask_id, kind="plan_review", work_item_id=store.work_item_id, session_id=session_id,
                    harness="claude_code", summary="Split it", plan="Split it", answerable_in=["inbox"],
                    parts=[ProposedPart(label=label, behavior="Retry the sync", low_hours=1, high_hours=2,
                                        repository_ids=[])],
                    handoff=Handoff(kind="plan", flow_agent="build", report_written=False)),
        )
        if approved:
            settle_in_transaction(session=db, row=db.get(AskRow, ask_id), decision="approve_review_edits",
                                  source="window", answered_in="inbox")


async def test_a_part_label_on_another_agents_proposal_drops_none_of_its_stops(store):
    """A proposal stored before such a label was refused can still start its agent, which owns the stage."""
    _your_start_work(metadata=DESIGN)
    recorded_go(store)
    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(AskRow, ASK)
        row.proposal = {**row.proposal, "part_label": "api"}
        db.add(row)
    session_id = str(uuid4())
    async with _client() as client:
        go = await check(client, session_id=session_id)
    assert go.status_code == 200, go.text
    assert recorded_steps(store, session_id) == DESIGN_STEPS
    assert "- Skill stops: design. " in go.json()["memory_md"]


async def test_only_a_part_of_an_approved_split_drops_the_steps_its_skill_declares(feature):
    """A label alone is the proposer's word. The Build it names owns the stage until the person approves a split
    plan with that part, and Build's own session keeps the steps throughout."""
    your_build(steps="design: Design (stop), code")
    steps = ["plan", "design", "code", "sign_off"]
    own = await _launch_build(feature, ask_id="build-own", part_label=None)
    assert recorded_steps(feature, own) == steps
    unsplit = await _launch_build(feature, ask_id="build-unsplit", part_label="api")
    assert recorded_steps(feature, unsplit) == steps
    split_plan(feature, session_id=own, label="api", approved=False)
    waiting = await _launch_build(feature, ask_id="build-waiting", part_label="api")
    assert recorded_steps(feature, waiting) == steps
    split_plan(feature, session_id=own, label="api", approved=True)
    part = await _launch_build(feature, ask_id="build-part", part_label="api")
    assert recorded_steps(feature, part) is None
    unnamed = await _launch_build(feature, ask_id="build-unnamed", part_label="docs")
    assert recorded_steps(feature, unnamed) == steps


async def test_claude_code_with_factorys_plugin_off_keeps_the_steps_its_skill_declares(store, monkeypatch):
    """The agent can't load the skill, and its stops still hold the stage, so its memory names them."""
    monkeypatch.setattr(launches, "skill_switches", lambda **_: LaunchSwitches(
        sideload_locked=False, factory_plugin_enabled=False, hooks_locked=False,
    ))
    _your_start_work(metadata=DESIGN)
    recorded_go(store)
    session_id = str(uuid4())
    async with _client() as client:
        go = await check(client, session_id=session_id)
    assert go.status_code == 200, go.text
    assert recorded_steps(store, session_id) == DESIGN_STEPS
    memory = go.json()["memory_md"]
    assert "- Skill stops: design. " in memory and 'design ("Design", skill stop)' in memory


async def test_a_continued_agent_with_the_plugin_off_keeps_the_steps_its_stage_started_with(store, monkeypatch):
    monkeypatch.setattr(launches, "skill_switches", lambda **_: LaunchSwitches(
        sideload_locked=False, factory_plugin_enabled=False, hooks_locked=False,
    ))
    path = _your_start_work(metadata=DESIGN) / "SKILL.md"
    async with _client() as client:
        old = await launched(client=client, store=store)
        path.write_text(path.read_text().replace("design: Design (stop)", "risks: Risks"))
        write_note(store=store, agent=old, text="First version")
        await stop_now(client=client, agent=old)
        await exited(client=client, agent=old, quitting=True)
        shown = (await preview(client=client, session_id=old.session_id)).json()
        saved = await confirm(client=client, session_id=old.session_id, revision=shown["revision"],
                              edits=[{"session_id": old.session_id, "markdown": "Reviewed start line"}])
        assert saved.status_code == 200, saved.text
        opened = await open_note(client, old.session_id, old.session_id, saved.json()["revision"], True)
        assert opened.status_code == 200, opened.text
        session_id = str(uuid4())
        go = await check(client, session_id=session_id, ask_id=opened.json()["ask_id"],
                         expected_opened_seq=opened.json()["opened_seq"])
    assert go.status_code == 200, go.text
    assert recorded_steps(store, old.session_id) == recorded_steps(store, session_id) == DESIGN_STEPS
    assert 'design ("Design", skill stop)' in go.json()["memory_md"]


@pytest.mark.parametrize(("steps", "expected"), [
    ("risks: Risks (stop), push_fixes",
     build_line("review", owed=StageStep(id="risks", label="Risks", kind="stop"))),
    ("risks: Risks (stop), push_fixes: Ship the fixes", 'Your plan is approved. Before "Ship the fixes", report risks with '
     "step_done and a summary, end your turn and wait for the person's answer. Change no file until then."),
    ("push_fixes: Ship the fixes", 'Your plan is approved. Go on to "Ship the fixes".'),
])
async def test_a_held_plan_go_names_the_build_step_and_the_stop_that_comes_before_it(store, tmp_path, steps, expected):
    async with _client() as client:
        writer = await launched_writer(client, store, tmp_path, flow_agent="review")
        declare(store, session_id=writer.agent.session_id, steps=steps, edits=True)
        writer.plan(at(3))
        held = await answer(client, newest_ask(writer).ask_id, HELD)
        assert held.status_code == 200, held.text
        writer.reported(sent=newest_ask(writer).sent_at)
        await exited(client=client, agent=writer.agent, quitting=True)
        again = await relaunch(client=client, session_id=writer.agent.session_id, intent="restore",
                               seq=writer.agent.launch_seq)
    assert again.status_code == 200, again.text
    assert again.json()["held_plan_go"]["line"] == expected


def test_the_build_line_names_the_step_as_the_session_does():
    assert build_line("review", owed=StageStep(id="risks", label="Risks", kind="stop")).startswith(
        "Your plan is approved. Before Push fixes, report risks with step_done")
    for steps, name in (([], "Code"), ([StageStep(id="code", kind="work")], "Code"),
                        ([StageStep(id="code", label="Implement", kind="work")], '"Implement"')):
        assert build_line("build", steps=steps) == f"Your plan is approved. Go on to {name}."


@pytest.mark.parametrize(("steps", "answered", "approves"), [
    ("scope: Scope (stop), verify", False, False),
    ("scope: Scope (stop), verify", True, True),
    ("risks: Risks (stop), push_fixes", False, True),
], ids=["owed", "answered", "after_the_plan"])
async def test_auto_leaves_a_plan_to_the_person_while_a_stop_before_it_is_owed(
    store, tmp_path, steps, answered, approves,
):
    """Claude Code shows its plan through ExitPlanMode, so nothing refuses a plan that skips the stop. Auto approves a
    plan once the person answered the stop, and a stop that comes after the plan never holds it."""
    async with _client() as client:
        writer = await _auto_writer(client, store, tmp_path, flow_agent="review")
        session_id = writer.agent.session_id
        declare(store, session_id=session_id, steps=steps)
        if answered:
            with read_transaction(db_uri=store.db_uri) as db:
                scope = launch_scope(db_uri=store.db_uri,
                                     launch=active_launch_in_transaction(session=db, session_id=session_id))
            step_done(session_id=session_id, scope=scope,
                      args=StepDoneInput(agent_step="scope", summary="Read the scope."))
            stop = newest_ask(writer)
            # The stop is the person's to answer, in Auto too.
            assert (stop.kind, card(writer, stop.ask_id).auto) == ("skill_stop", None)
            went_on = await answer(client, stop.ask_id, {"decision": "continue_step", "opened_seq": stop.opened_seq})
            assert went_on.status_code == 200, went_on.text
        writer.plan(datetime.now(UTC))
        plan = newest_ask(writer).ask_id
        assert card(writer, plan).auto == (AUTO_AS_SHOWN if approves else None)
        if not approves:
            declined = await answer(client, plan, AUTO_APPROVE)
            assert (declined.status_code, declined.json()) == (409, {"reason": "auto_declined"})
            assert newest_ask(writer).state == "open"
