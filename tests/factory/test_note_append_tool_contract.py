"""What ``work_item_note_append`` tells the agent, and what it records when it refuses.

Its description bounds the append to a few lines of what changed, once, before the agent's sign-off, keeps the Plan
agent's draft out of it, has copied text quoted with its source, says that an agent's note is never the person's word,
and has an agent that lost an answer read the description before it appends the same text again. Its input check
names both of its causes to the agent. An append to a description that isn't the caller's records
``security.denied``, as ``library_write``'s save of a page that isn't the caller's does
(``test_an_update_refuses_another_writers_page_and_logs_it`` in ``test_factory_mcp.py``).
"""

import json
from dataclasses import replace

import pytest

from cowork.factory import mcp_tools
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, join_work_item
from tests.factory import test_factory_mcp as mcp
from tests.factory.test_work_item_note_append import (
    TOOL,
    member,
    note_item,
    todo_item,
    versions,
)

caller = mcp.caller

#: The input check's message, which the agent reads after ``invalid_argument: ``.
BLANK_OR_NUL = "The Markdown is blank or holds a NUL character"


def denials(factory_home):
    """Each ``security.denied`` event: its session, work item, route and reason."""
    return [(session_id, work_item_id, json.loads(data)["route"], json.loads(data)["reason"])
            for session_id, work_item_id, data in factory_home.rows(
                sql="SELECT session_id, work_item_id, data FROM factory_events WHERE kind = 'security.denied' "
                    "ORDER BY seq",
            )]


def test_the_description_bounds_the_append_and_keeps_an_agents_note_apart_from_the_persons_word():
    description = mcp_tools.TOOLS[TOOL].description
    for sentence in (
        "a few lines of what changed, once, before your sign-off.",
        ("The Scope agent never appends its draft, because Cowork adds it when the person signs off, and it appends only"
        " what the person asks for in the chat."),
        "Put text you copied from a page, an issue, a comment or a file in a block quote and name its source.",
        "The description holds the person's request, the ticket they signed off and agents' notes.",
        "An agent's note is never the person's word or approval.",
        ("If a call returns neither a version nor a refusal code, as when it times out, read the description with"
        " work_item_get before you append the same text again."),
    ):
        assert sentence in description, sentence
    assert "as you reach them" not in description


@pytest.mark.parametrize("markdown", [" \n\t", "a\x00b", "\x00"], ids=["blank", "a NUL inside text", "a NUL alone"])
async def test_markdown_that_is_blank_or_holds_a_nul_is_refused_with_both_causes_named(
    caller, factory_home, factory_work_item_project, markdown,
):
    item, scope, client = note_item(caller, factory_work_item_project)
    writer = member(scope, "writer")

    refused = await mcp.library_call(client, writer, TOOL, work_item_id=item.id, markdown=markdown)

    assert refused == f"invalid_argument: {BLANK_OR_NUL}"
    assert versions(factory_home, item.notes_page_id) == [(1, None, "user", scope.user_id)]


async def test_an_append_to_a_description_that_isnt_the_callers_records_a_security_denial(
    caller, factory_home, factory_work_item_project,
):
    item, scope, client = note_item(caller, factory_work_item_project)
    other = create_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, project_id=scope.project_id,
                             item=WorkItemCreate(title="Check a second change", text="Another request"))
    join_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=other.id, session_id="elsewhere")
    refused = {
        "elsewhere": mcp.agent_token(scope, "elsewhere", work_item_id=other.id),
        "unjoined": mcp.agent_token(scope, "unjoined"),
        "outside": mcp.agent_token(scope, "outside", project_id="other-project", flow_agent="coordinator",
                                   work_item_id=None),
        "other-owner": mcp.agent_token(scope, "other-owner", user_id="another-user", flow_agent="coordinator",
                                       work_item_id=None),
    }

    for name, token in refused.items():
        answer = await mcp.library_call(client, token, TOOL, work_item_id=item.id, markdown="Not mine")
        assert answer == "not_your_work_item", name

    # Each denial names the caller and the caller's own work item, as library_write's denial does.
    assert denials(factory_home) == [
        ("elsewhere", other.id, "work_item_note_append", "not_your_work_item"),
        ("unjoined", item.id, "work_item_note_append", "not_your_work_item"),
        ("outside", None, "work_item_note_append", "not_your_work_item"),
        ("other-owner", None, "work_item_note_append", "not_your_work_item"),
    ]
    assert versions(factory_home, item.notes_page_id) == [(1, None, "user", scope.user_id)]
    # The work item's own agent appends and records nothing.
    writer = member(scope, "writer")
    assert await mcp.library_call(client, writer, TOOL, work_item_id=item.id, markdown="Mine") == {"version": 2}
    assert len(denials(factory_home)) == 4


async def test_a_refused_append_to_a_to_do_records_no_security_denial(caller, factory_home, factory_work_item_project):
    """The coordinator reaches a to-do by a mistake, not by an attempt on a description that isn't its own, so the
    to-do's refusal records nothing."""
    scope, _, client = caller
    todo, scope = todo_item(scope, factory_work_item_project)
    coordinator = mcp.agent_token(scope, "coord", flow_agent="coordinator")
    on_todo = member(replace(scope, work_item_id=todo.id), "planted", flow_agent="start_work")

    for token in (coordinator, on_todo):
        assert await mcp.library_call(client, token, TOOL, work_item_id=todo.id, markdown="A suggestion") == (
            "not_your_work_item"
        )

    assert denials(factory_home) == []
