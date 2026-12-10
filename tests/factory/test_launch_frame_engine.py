"""The Codex engine's developer instructions open with the agent's frame, with Memory on and off."""

from uuid import uuid4

import pytest

from cowork.factory.event_stream import append_event
from cowork.factory.events import SessionLaunching, SessionLaunchingData
from cowork.factory.launch_frame import agent_frame
from cowork.factory.launch_memory import engine_memory_instructions
from cowork.factory.memory_instructions import MEMORY_PROPOSAL_INSTRUCTION
from cowork.factory.work_items import get_work_item
from tests.factory.test_launch_go import OWNER, Store, plant_memory, store  # noqa: F401


def launched_build(store: Store) -> str:
    session_id = str(uuid4())
    append_event(db_uri=store.db_uri, event=SessionLaunching(
        user_id=OWNER, project_id=store.project_id, session_id=session_id, work_item_id=store.work_item_id,
        harness="codex_engine", source="launcher",
        data=SessionLaunchingData(name="build-1", flow_agent="build", launch_mode="mindshub", mode="manual"),
    ))
    return session_id


def build_frame(store: Store) -> str:
    item = get_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id)
    return agent_frame(item=item, flow_agent="build", harness="codex_engine")


@pytest.mark.parametrize("memory", ["on", "off"])
def test_a_codex_builds_instructions_open_with_its_frame(store, stored_memory_enabled, memory):
    plant_memory(store)
    stored_memory_enabled("true" if memory == "on" else "false")
    instructions = engine_memory_instructions(
        db_uri=store.db_uri, session_id=launched_build(store), project_id=store.project_id,
        instructions="Use the project engineering standard.",
    )
    frame = build_frame(store)
    assert "Your job skill is kickoff-ticket." in frame and "next set to \"review\"" in frame
    assert instructions.startswith(frame + "\n\nUse the project engineering standard.\n\n")
    assert instructions.endswith(MEMORY_PROPOSAL_INSTRUCTION)
    assert ("Never touch the vendored folder." in instructions) == (memory == "on")


def test_a_session_with_no_launch_gets_no_frame(store):
    instructions = engine_memory_instructions(
        db_uri=store.db_uri, session_id=str(uuid4()), project_id=store.project_id, instructions="Own words.",
    )
    assert instructions.startswith("Own words.")
