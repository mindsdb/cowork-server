"""The Factory state read decides which agents owe their go's start line with no read for an agent that can't."""

from uuid import uuid4

from sqlalchemy import event
from sqlalchemy.engine import Engine

from cowork.factory import events as ev
from cowork.factory.event_stream import append_event
from cowork.factory.snapshot import read_factory_state
from tests.factory.test_launch_go import OWNER, store  # noqa: F401


def _done_agent(store) -> None:  # noqa: F811
    """A Claude Code agent that reached Claude Code and ended, so its row reads Done."""
    session_id = str(uuid4())
    scope = dict(user_id=OWNER, project_id=store.project_id, session_id=session_id, work_item_id=None,
                 harness="claude_code")
    append_event(db_uri=store.db_uri, event=ev.SessionLaunching(
        **scope, source="launcher", data=ev.SessionLaunchingData(
            name=f"start-work-{session_id[:8]}", flow_agent="start_work", mode="manual", launch_mode="own_login",
        ),
    ))
    append_event(db_uri=store.db_uri, event=ev.SessionStarted(
        **scope, source="hook", harness_session_id=str(uuid4()), data=ev.SessionStartedData(cwd="/work/app"),
    ))
    append_event(db_uri=store.db_uri, event=ev.SessionEnded(**scope, source="hook", data=ev.ReasonData(reason="other")))


def _statements(store) -> int:  # noqa: F811
    """How many statements one Factory state read sends."""
    sent: list[str] = []

    def count(_connection, _cursor, statement, _parameters, _context, _executemany) -> None:
        sent.append(statement)

    event.listen(Engine, "before_cursor_execute", count)
    try:
        state = read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER)
    finally:
        event.remove(Engine, "before_cursor_execute", count)
    assert {row.state for row in state.sessions} == {"done"}
    assert not any(row.owes_start_line for row in state.sessions)
    return len(sent)


def test_the_state_read_sends_no_more_statements_for_more_done_claude_code_agents(store):  # noqa: F811
    _done_agent(store)
    one = _statements(store)
    for _ in range(19):
        _done_agent(store)
    assert _statements(store) == one
