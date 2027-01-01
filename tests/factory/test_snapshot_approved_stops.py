"""The Factory state read lists the stops a person approved in each agent's attempt, those given to an agent that it
continues included."""

from sqlalchemy import event
from sqlalchemy.engine import Engine

from cowork.factory.session_rows import read_session_rows
from cowork.factory.snapshot import _approved_stops, read_factory_state
from cowork.factory.write_path import read_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.test_handoff_answers import _answer
from tests.factory.test_handoffs import asks, running
from tests.factory.test_skill_stops import continue_in_a_new_session, install_steps, report

caller = mcp.caller
api = start_box.api

DECLARED = "design: Design (stop), risks: Risks, due: Due diligence (stop), cost: Cost (stop)"


async def _answered_review(caller, project, web):
    """A Review whose skill declares three stops, with the first two approved and the third open: its scope and
    session."""
    _, scope, session_id, token, client = running(caller, project, role="review", harness="claude_code")
    install_steps(scope, session_id, DECLARED)
    for step in ("design", "due", "cost"):
        await report(client, token, agent_step=step, summary=f"Read the {step}.")
        if step != "cost":
            assert (await _answer(web, asks(scope)[-1], "continue_step")).status_code == 200
    return scope, session_id


def _approved(scope):
    """The statements ``_approved_stops`` sends for the store's agents, and its answer."""
    sent: list[str] = []

    def count(_connection, _cursor, statement, _parameters, _context, _executemany) -> None:
        sent.append(statement)

    with read_transaction(db_uri=scope.db_uri) as db:
        rows = read_session_rows(session=db)
        event.listen(Engine, "before_cursor_execute", count)
        try:
            approved = _approved_stops(session=db, rows=rows)
        finally:
            event.remove(Engine, "before_cursor_execute", count)
    return len(sent), approved


async def test_an_agent_that_continues_another_lists_the_stops_approved_in_its_attempt(
    caller, factory_work_item_project, api,
):
    async with api as web:
        scope, first = await _answered_review(caller, factory_work_item_project, web)
    second, _ = continue_in_a_new_session(scope, first)
    install_steps(scope, second, DECLARED)

    state = read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id)

    rows = {row.session_id: row for row in state.sessions}
    # The stop still open at the end of the first agent isn't approved.
    assert rows[second].approved_stops == ["design", "due"]
    # An agent keeps its own approvals once it ended, so the lists don't name an approved stop as its step.
    assert (rows[first].state, rows[first].approved_stops) == ("done", ["design", "due"])


async def test_an_ordinary_agent_adds_no_read_and_a_declared_stop_adds_two(caller, factory_work_item_project, api):
    _, scope, session_id, _, _ = running(caller, factory_work_item_project, role="review", harness="claude_code")
    assert _approved(scope) == (0, {})
    # A step the skill declares with no stop holds nothing to approve.
    install_steps(scope, session_id, "risks: Risks")
    assert _approved(scope) == (0, {})
    row = next(row for row in read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id).sessions
               if row.session_id == session_id)
    assert "approved_stops" not in row.model_dump(mode="json")
    async with api as web:
        scope, answered = await _answered_review(caller, factory_work_item_project, web)
        # One read finds every agent's own approvals, and one finds the agents that continue another.
        assert _approved(scope) == (2, {answered: ["design", "due"]})
