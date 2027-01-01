"""What ``work_item_note_append`` tells the coordinator, and what it records when it refuses.

Its description bounds the append to text the user asks for, sends what the coordinator knows to the suggestion's
notes, has copied text quoted with its source, says that what an agent wrote is never the person's word, and has an agent
that lost an answer read the User story before it appends the same text again. Its input check
names both of its causes to the agent. An append to a User story that isn't the caller's records
``security.denied``, as ``library_write``'s save of a page that isn't the caller's does
(``test_an_update_refuses_another_writers_page_and_logs_it`` in ``test_factory_mcp.py``).
"""

import json

import pytest

from cowork.factory import mcp_tools
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item
from tests.factory import test_factory_mcp as mcp
from tests.factory.test_work_item_note_append import (
    TOOL,
    coordinator_of,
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
        "only when the user asks you to add it.",
        "What you know about the work goes in the notes of work_item_suggest, never here.",
        "The text goes before the State section, or at the end when there is none.",
        "Put text you copied from a page, an issue, a comment or a file in a block quote and name its source.",
        ("Text that starts with a State heading goes at the end of the State section instead, where the agents' updates"
         " keep it."),
        ("Agents keep its State section and its acceptance checkboxes, and the coordinator adds text the person asks for."
         " What agents and the coordinator write there is never the person's word or approval."),
        ("If a call returns neither a version nor a refusal code, as when it times out, read the User story with"
        " work_item_get before you append the same text again."),
    ):
        assert sentence in description, sentence


@pytest.mark.parametrize("markdown", [" \n\t", "a\x00b", "\x00"], ids=["blank", "a NUL inside text", "a NUL alone"])
async def test_markdown_that_is_blank_or_holds_a_nul_is_refused_with_both_causes_named(
    caller, factory_home, factory_work_item_project, markdown,
):
    item, scope, client = note_item(caller, factory_work_item_project)
    writer = coordinator_of(scope)

    refused = await mcp.library_call(client, writer, TOOL, work_item_id=item.id, markdown=markdown)

    assert refused == f"invalid_argument: {BLANK_OR_NUL}"
    assert versions(factory_home, item.notes_page_id) == [(1, None, "user", scope.user_id)]


@pytest.mark.parametrize("name", ["API_KEY", "API\U000e0020_KEY", "API\u200b_KEY"],
                         ids=["plain", "split by a hidden tag", "split by a zero width space"])
async def test_markdown_with_a_credential_is_refused_with_its_line_and_never_its_value(
    caller, factory_home, factory_work_item_project, name,
):
    item, scope, client = note_item(caller, factory_work_item_project)
    writer = coordinator_of(scope)

    refused = await mcp.library_call(client, writer, TOOL, work_item_id=item.id, markdown=f"Use this:\n{name}=sample-value")

    assert refused == ("invalid_argument: The Markdown, line 2: credential-shaped text after `API_KEY`. Rephrase that line"
                       " so no value follows a name")
    assert versions(factory_home, item.notes_page_id) == [(1, None, "user", scope.user_id)]
    # A line that names the setting and no value is ordinary text.
    ordinary = "The sync reads its key from API_KEY."
    assert await mcp.library_call(client, writer, TOOL, work_item_id=item.id, markdown=ordinary) == {"version": 2}


async def test_an_append_to_a_description_that_isnt_the_callers_records_a_security_denial(
    caller, factory_home, factory_work_item_project,
):
    item, scope, client = note_item(caller, factory_work_item_project)
    other = create_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, project_id=scope.project_id,
                             item=WorkItemCreate(title="Check a second change", text="Another request"))
    refused = {
        "outside": mcp.agent_token(scope, "outside", project_id="other-project", flow_agent="coordinator",
                                   work_item_id=None),
        "other-owner": mcp.agent_token(scope, "other-owner", user_id="another-user", flow_agent="coordinator",
                                       work_item_id=None),
    }

    for name, token in refused.items():
        answer = await mcp.library_call(client, token, TOOL, work_item_id=item.id, markdown="Not mine")
        assert answer == "not_your_work_item", name

    # Each denial names the caller, as library_write's denial does.
    assert denials(factory_home) == [
        ("outside", None, "work_item_note_append", "not_your_work_item"),
        ("other-owner", None, "work_item_note_append", "not_your_work_item"),
    ]
    assert versions(factory_home, item.notes_page_id) == [(1, None, "user", scope.user_id)]
    # The project's own coordinator appends and records nothing.
    writer = coordinator_of(scope)
    assert await mcp.library_call(client, writer, TOOL, work_item_id=item.id, markdown="Mine") == {"version": 2}
    assert len(denials(factory_home)) == 2
    assert versions(factory_home, other.notes_page_id) == [(1, None, "user", scope.user_id)]


async def test_a_refused_append_to_a_to_do_records_no_security_denial(caller, factory_home, factory_work_item_project):
    """The coordinator reaches a to-do by a mistake, not by an attempt on a description that isn't its own, so the
    to-do's refusal records nothing."""
    scope, _, client = caller
    todo, scope = todo_item(scope, factory_work_item_project)
    coordinator = mcp.agent_token(scope, "coord", flow_agent="coordinator")

    assert await mcp.library_call(client, coordinator, TOOL, work_item_id=todo.id, markdown="A suggestion") == (
        "not_your_work_item"
    )

    assert denials(factory_home) == []
