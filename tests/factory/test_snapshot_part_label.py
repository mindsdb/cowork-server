"""The Factory state read names the part each agent builds, from the go that launched it, and keeps a failed part's
reason on its work item."""

from uuid import uuid4

import pytest
from sqlalchemy import event
from sqlalchemy.engine import Engine

from cowork.factory import events as ev
from cowork.factory.ask_broker import Ask, get_ask_broker
from cowork.factory.ask_records import Proposal
from cowork.factory.event_stream import append_event
from cowork.factory.go_records import GoPick, record_go
from cowork.factory.launch_frame import launch_part_label, launch_part_labels
from cowork.factory.models import FactoryWorkItemRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_launch_go import OWNER, _client, check, store  # noqa: F401

BUILD = GoPick(flow_agent="build", harness="claude_code", launch_mode="own_login", mode="manual")


async def _launch_build(store, *, ask_id: str, part_label: str | None) -> str:  # noqa: F811
    """A Build go on the store's work item, for one part or for Build's own session, launched through the go check."""
    get_ask_broker(db_uri=store.db_uri).open(
        ask=Ask(
            ask_id=ask_id, kind="next_agent", summary="Build", answerable_in=["inbox"], work_item_id=store.work_item_id,
            proposal=Proposal(
                flow_agent="build", work_item_id=store.work_item_id, start_line=f"Build {part_label or 'it'}",
                harness="claude_code", launch_mode="own_login", working_folder="/tmp/work", part_label=part_label,
            ),
        ),
        user_id=OWNER, project_id=store.project_id, source="sidecar",
    )
    record_go(db_uri=store.db_uri, ask_id=ask_id, pick=BUILD, start_line=f"Build {part_label or 'it'}", go_by="click")
    session_id = str(uuid4())
    async with _client() as client:
        answer = await check(client, session_id=session_id, ask_id=ask_id)
    assert answer.status_code == 200, answer.text
    return session_id


def _agent_with_no_go(store) -> str:  # noqa: F811
    """A Start work agent whose launch no go recorded, as a restore's."""
    session_id = str(uuid4())
    append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        user_id=OWNER, project_id=store.project_id, session_id=session_id, work_item_id=store.work_item_id,
        harness="claude_code", source="launcher", data=ev.SessionLaunchingData(
            name=f"start-work-{session_id[:8]}", flow_agent="start_work", mode="manual", launch_mode="own_login",
        ),
    ))
    return session_id


@pytest.fixture
def feature(store):  # noqa: F811
    # A work item with no kind runs Start work alone, so Build's go needs a kind whose flow holds Build.
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactoryWorkItemRow, store.work_item_id).work_kind = "feature"
    return store


async def test_each_agent_row_names_the_part_its_go_launched_it_for(feature):
    build = await _launch_build(feature, ask_id="build-own", part_label=None)
    part_a = await _launch_build(feature, ask_id="build-a", part_label="a")
    part_b = await _launch_build(feature, ask_id="build-b", part_label="b")
    restored = _agent_with_no_go(feature)

    state = read_factory_state(db_uri=feature.db_uri, owner_user_id=OWNER)

    labels = {row.session_id: row.part_label for row in state.sessions}
    assert labels == {build: None, part_a: "a", part_b: "b", restored: None}
    # The batch read answers as the go itself reads its part, session by session.
    with read_transaction(db_uri=feature.db_uri) as db:
        assert {session_id: launch_part_label(session=db, session_id=session_id) for session_id in labels} == labels
        assert launch_part_labels(session=db, session_ids=[]) == {}


async def test_the_part_labels_read_sends_no_more_statements_for_more_agents(feature):
    sessions = [await _launch_build(feature, ask_id=f"build-{label}", part_label=label) for label in "abc"]

    def statements(session_ids: list[str]) -> tuple[int, dict[str, str]]:
        sent: list[str] = []

        def count(_connection, _cursor, statement, _parameters, _context, _executemany) -> None:
            sent.append(statement)

        with read_transaction(db_uri=feature.db_uri) as db:
            event.listen(Engine, "before_cursor_execute", count)
            try:
                labels = launch_part_labels(session=db, session_ids=session_ids)
            finally:
                event.remove(Engine, "before_cursor_execute", count)
        return len(sent), labels

    one, labels = statements(sessions[:1])
    assert labels == {sessions[0]: "a"}
    assert statements(sessions) == (one, dict(zip(sessions, "abc")))


def test_a_failed_parts_reason_reaches_the_state_read(store):  # noqa: F811
    parts = [
        {"label": "a", "behavior": "Retry the sync", "repository_ids": [], "low_hours": 1, "high_hours": 2,
         "state": "done"},
        {"label": "b", "behavior": "Show the retry", "repository_ids": [], "low_hours": 1, "high_hours": 2,
         "state": "failed", "failure": "2 tests fail on a 503"},
    ]
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactoryWorkItemRow, store.work_item_id).parts = parts

    state = read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER)

    (item,) = [item for item in state.work_items if item.id == store.work_item_id]
    assert [(part.label, part.state, part.failure) for part in item.parts] == [
        ("a", "done", None), ("b", "failed", "2 tests fail on a 503"),
    ]
    assert ev.PartStateData(label="b", state="failed", failure="2 tests fail on a 503").failure == "2 tests fail on a 503"
    assert ev.PartStateData(label="a", state="done").failure is None
