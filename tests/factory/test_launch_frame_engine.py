"""The Codex engine's developer instructions open with the agent's frame, with Memory on and off."""

from uuid import uuid4

import pytest

from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, Proposal
from cowork.factory.event_stream import append_event
from cowork.factory.events import SessionLaunching, SessionLaunchingData
from cowork.factory.launch_frame import FACTORY_SAFETY_RULES, factory_frame, launch_part_label
from cowork.factory.launch_memory import engine_memory_instructions
from cowork.factory.memory_instructions import MEMORY_PROPOSAL_INSTRUCTION
from cowork.factory.models import AskRow
from cowork.factory.stage_steps import StageStep, resolve_steps
from cowork.factory.work_item_contracts import WorkItemPatch
from cowork.factory.work_items import get_work_item, patch_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_launch_go import OWNER, Store, plant_memory, store  # noqa: F401


def launched_build(store: Store, *, stage_steps: list[StageStep] | None = None) -> str:
    # Build runs only once a work item has its kind, and the kind's flow names Review after it.
    patch_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id,
                    patch=WorkItemPatch(work_kind="feature"))
    session_id = str(uuid4())
    append_event(db_uri=store.db_uri, event=SessionLaunching(
        user_id=OWNER, project_id=store.project_id, session_id=session_id, work_item_id=store.work_item_id,
        harness="codex_engine", source="launcher",
        data=SessionLaunchingData(name="build-1", flow_agent="build", launch_mode="mindshub", mode="manual",
                                   stage_steps=stage_steps),
    ))
    return session_id


def build_frame(store: Store, *, part_label: str | None = None) -> str:
    item = get_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id)
    return factory_frame(item=item, flow_agent="build", harness="codex_engine", part_label=part_label)


def go_launched(store: Store, *, session_id: str, part_label: str | None, ask_id: str = "ask-build-go") -> None:
    """A Build go whose proposal names ``part_label``, used by the launch ``session_id``."""
    get_ask_broker(db_uri=store.db_uri).open(
        ask=Ask(
            ask_id=ask_id, kind="next_agent", summary="Build", answerable_in=["inbox"], work_item_id=store.work_item_id,
            proposal=Proposal(
                flow_agent="build", work_item_id=store.work_item_id, start_line="Build it", harness="codex_engine",
                working_folder="/tmp/work", part_label=part_label,
            ),
        ),
        user_id=OWNER, project_id=store.project_id, source="sidecar",
    )
    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(AskRow, ask_id)
        row.launch_session_id = session_id
        db.add(row)


@pytest.mark.parametrize("memory", ["on", "off"])
def test_a_codex_builds_instructions_open_with_its_frame(store, stored_memory_enabled, shared_context_off, memory):
    plant_memory(store)
    stored_memory_enabled("true" if memory == "on" else "false")
    instructions = engine_memory_instructions(
        db_uri=store.db_uri, session_id=launched_build(store), project_id=store.project_id,
        instructions="Use the project engineering standard.",
    )
    frame = build_frame(store)
    assert "Your job skill is kickoff-ticket." in frame
    assert "call `pr_create_draft` once per changed repository" in frame and 'next set to "review"' in frame
    assert instructions.startswith(frame + "\n\nUse the project engineering standard.\n\n")
    assert instructions.endswith(MEMORY_PROPOSAL_INSTRUCTION)
    assert ("Never touch the vendored folder." in instructions) == (memory == "on")


def test_a_session_with_no_launch_gets_no_frame(store):
    instructions = engine_memory_instructions(
        db_uri=store.db_uri, session_id=str(uuid4()), project_id=store.project_id, instructions="Own words.",
    )
    assert instructions.startswith("Own words.")
    assert FACTORY_SAFETY_RULES not in instructions


def test_a_codex_build_part_opens_with_its_child_frame(store, shared_context_off):
    session_id = launched_build(store)
    go_launched(store, session_id=session_id, part_label="api")
    instructions = engine_memory_instructions(
        db_uri=store.db_uri, session_id=session_id, project_id=store.project_id, instructions="Own words.",
    )
    frame = build_frame(store, part_label="api")
    assert frame.startswith("You are part \"api\" of Build on work item ")
    assert instructions.startswith(frame + "\n\nOwn words.")
    assert "These are your stops" not in instructions and "next set to" not in instructions


def test_the_part_label_comes_from_the_go_that_launched_the_session(store):
    part_session, whole_session = str(uuid4()), str(uuid4())
    go_launched(store, session_id=part_session, part_label="api", ask_id="ask-part")
    go_launched(store, session_id=whole_session, part_label=None, ask_id="ask-whole")
    with read_transaction(db_uri=store.db_uri) as db:
        assert launch_part_label(session=db, session_id=part_session) == "api"
        assert launch_part_label(session=db, session_id=whole_session) is None
        assert launch_part_label(session=db, session_id=str(uuid4())) is None


@pytest.mark.parametrize("part_label", [None, "api"])
def test_a_codex_builds_frame_lists_the_stops_its_launch_pinned(store, shared_context_off, part_label):
    """A Build that keeps its declared steps owns the stage, so a label no split names doesn't make it a part."""
    steps, _ = resolve_steps(declaration="design: Design (stop), code", flow_agent="build", work_kind="feature",
                             edits=False)
    session_id = launched_build(store, stage_steps=steps)
    if part_label:
        go_launched(store, session_id=session_id, part_label=part_label)
    instructions = engine_memory_instructions(
        db_uri=store.db_uri, session_id=session_id, project_id=store.project_id, instructions="Own words.",
    )
    assert "- Skill stops: design. " in instructions
    assert "You have no stops" not in instructions and 'next set to "review"' in instructions
