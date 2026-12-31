"""A direct connector write from Factory needs approval for that invocation."""

import datetime as dt
import logging
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from anton.core.interaction.elicit import ApprovalRequest, AskAnswer
from anton.core.mcp import wiring
from anton.core.mcp.access import TOOL_ACCESS
from anton.core.mcp.client import McpSession
from anton.core.mcp.names import registrable_tool_name
from anton.core.tools.tool_defs import ToolDef
from markdown_it import MarkdownIt
from mcp.server.mcpserver import MCPServer
from mcp_types import ToolAnnotations

from cowork.factory.ask_answers import prepare_opening
from cowork.factory.ask_records import Ask, AskOption, AskQuestion
from cowork.harnesses.anton_harness import factory_cards, factory_tools
from cowork.harnesses.anton_harness.factory_cards import MAX_CARD_CHARS, MAX_TEXT_CHARS
from cowork.harnesses.anton_harness.factory_tools import (
    DECISIVE_FIELDS, IDENTIFIER_FIELDS, READS_ANTON_LEAVES_OUT, CustomTool, HostedConnection,
    confirm_connector_writes, hosted_connections, rate_custom_tools,
)


def _session(*answers):
    elicitor = SimpleNamespace(
        supported_kinds=("choice",), begin=AsyncMock(), ask=AsyncMock(side_effect=list(answers)), end=AsyncMock(),
    )
    return SimpleNamespace(elicitor=elicitor, emitter=object(), emit=AsyncMock(), answer_wait_s=0)


def _cards(session) -> list[ApprovalRequest]:
    return [card for _question_id, card in (call.args for call in session.elicitor.begin.await_args_list)]


async def _card_for(name: str, arguments: dict, *, hosted=()) -> ApprovalRequest:
    """The card a write shows. The person doesn't allow it, so nothing is sent."""
    handler = AsyncMock()
    tool, = confirm_connector_writes(
        tools=[ToolDef(name=name, description="", input_schema={}, handler=handler)], custom_tools={}, hosted=hosted,
    )
    session = _session(AskAnswer("answered", ("cancel",)))
    outcome = await tool.handler(session, arguments)
    assert (outcome.ok, outcome.reason) == (False, "write_not_approved")
    handler.assert_not_awaited()
    card, = _cards(session)
    return card


def _answerable_in(prompt: str) -> list[str]:
    """Where a person can answer an ask with this prompt, as Factory opens it."""
    now = dt.datetime.now(dt.timezone.utc)
    options = [AskOption(label="Allow", value="approve"), AskOption(label="Don't allow", value="cancel")]
    ask = Ask(
        ask_id="anton:" + "a" * 40, kind="question", session_id="s", harness="anton", summary="write on service",
        questions=[AskQuestion(text=prompt, is_other=False, options=options)], answerable_in=["inbox", "tab"],
        opened_at=now, expires_at=now + dt.timedelta(minutes=5), expiry_effect="deny", conversation_id="s",
        question_id="write:1",
    )
    return prepare_opening(ask=ask).answerable_in


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [
    "github__issue_write", "linear__team__save_issue", "custom_mcp__tracker__file", "slack__slack_send_message",
    "hubspot__manage_crm_objects", "notion__work__notion-create-pages",
    # A tool no table rates, and an engine no table has.
    "notion__notion-future-tool", "newservice__get_record",
])
async def test_only_an_explicit_approval_sends_a_write(name):
    handler = AsyncMock(return_value="receipt")
    original = ToolDef(name=name, description="Update an issue", input_schema={}, handler=handler)
    tool, = confirm_connector_writes(tools=[original], custom_tools={}, hosted=[])
    session = _session(
        AskAnswer("cancelled"), AskAnswer("timeout"), AskAnswer("answered", text="yes"),
        AskAnswer("answered", ("cancel",)), AskAnswer("answered", ("approve",)),
    )
    elicitor = session.elicitor
    payload = {"id": "TEST-1", "body": "private draft"}
    for _ in range(4):
        outcome = await tool.handler(session, payload)
        assert not outcome.ok
        handler.assert_not_awaited()
    assert await tool.handler(session, payload) == "receipt"
    handler.assert_awaited_once_with(session, payload)
    assert elicitor.begin.await_count == 5
    cards = [call.args for call in elicitor.begin.await_args_list]
    assert len({question_id for question_id, _ in cards}) == 5
    for question_id, card in cards:
        assert question_id.startswith("write:") and isinstance(card, ApprovalRequest)
        assert 'id="TEST-1"' in card.prompt and 'body="private draft"' in card.prompt
        assert name.split("__")[-1] in card.summary and "private draft" not in card.summary

    # An ordinary chat can still use the original definition from discovery.
    assert original.handler is handler
    assert await original.handler(session, payload) == "receipt"
    assert elicitor.begin.await_count == 5


@pytest.mark.asyncio
async def test_unknown_write_without_a_window_is_denied_and_reads_pass_through():
    handler = AsyncMock()
    tools = [ToolDef(name=name, description="", input_schema={}, handler=handler) for name in (
        "github__future_tool", "github__list_issues", "linear__team__get_issue", "custom_mcp__tracker__search",
        "hubspot__search_crm_objects", "slack__slack_read_channel", "notion__work__notion-fetch",
        *(f"notion__{tool}" for tool in READS_ANTON_LEAVES_OUT["notion"]), "web_fetch",
    )]
    wrapped = confirm_connector_writes(
        tools=tools, custom_tools={"custom_mcp__tracker__search": CustomTool(label="Tracker", read_only=True)},
        hosted=[],
    )
    outcome = await wrapped[0].handler(SimpleNamespace(elicitor=None), {})
    assert not outcome.ok
    handler.assert_not_awaited()
    assert all(left is right for left, right in zip(tools[1:], wrapped[1:], strict=True))


@pytest.mark.asyncio
@pytest.mark.parametrize("name", [
    "notion-calendar-create-events", "notion-calendar-update-events", "notion-calendar-cancel-events",
    "notion-create-attachment", "notion-create-suggested-edit", "notion-resolve-suggested-edit",
    "notion-restore-version", "notion-send-message-to-session", "notion-spawn-session", "notion-stop-session",
])
async def test_a_notion_write_beside_a_read_the_gate_knows_still_asks(name):
    await _card_for(f"notion__{name}", {"id": "1"})


def test_the_notion_reads_the_gate_adds_are_ones_anton_doesnt_rate():
    added = READS_ANTON_LEAVES_OUT["notion"]
    assert {
        "notion-ai-search", "notion-calendar-list-calendar-resources", "notion-calendar-list-calendars",
        "notion-calendar-list-contacts", "notion-calendar-list-coworkers-events", "notion-calendar-list-events",
        "notion-download-attachment", "notion-get-async-task", "notion-get-file-content", "notion-get-session-status",
        "notion-get-suggested-edit", "notion-get-version-changes", "notion-list-session-events",
        "notion-read-session-event", "notion-view-version", "notion-wait-session",
    } <= added
    assert not added & TOOL_ACCESS["notion"].keys()


def test_a_read_anton_lists_for_cards_alone_passes_and_never_overrides_its_rating(monkeypatch):
    """An anton that has the list names reads there that a read-only connection doesn't offer. An older one has none,
    so the same tool asks."""
    unrated, rated = "read_roadmap", "save_issue"
    assert unrated not in TOOL_ACCESS["linear"] and TOOL_ACCESS["linear"][rated] == "write"
    tools = [ToolDef(name=f"linear__{name}", description="", input_schema={}, handler=AsyncMock())
             for name in (unrated, rated)]

    def passes() -> list[bool]:
        wrapped = confirm_connector_writes(tools=tools, custom_tools={}, hosted=[])
        return [left is right for left, right in zip(tools, wrapped, strict=True)]

    monkeypatch.setattr("anton.core.mcp.access.CARD_READS", {"linear": frozenset({unrated, rated})}, raising=False)
    assert passes() == [True, False]
    monkeypatch.delattr("anton.core.mcp.access.CARD_READS")
    assert passes() == [False, False]


def test_a_read_only_this_gate_knows_never_overrides_a_rating_of_antons(monkeypatch):
    """The table only fills in for a tool anton doesn't rate: once anton rates one a write, it asks."""
    name = "notion-list-pages"
    assert not any(name in TOOL_ACCESS[engine] for engine in TOOL_ACCESS)
    tool = ToolDef(name=f"notion__{name}", description="", input_schema={}, handler=AsyncMock())
    assert confirm_connector_writes(tools=[tool], custom_tools={}, hosted=[]) == [tool]
    monkeypatch.setitem(TOOL_ACCESS["notion"], name, "write")
    asks, = confirm_connector_writes(tools=[tool], custom_tools={}, hosted=[])
    assert asks.handler is not tool.handler
    # It lists reads of its own engine only.
    other = ToolDef(name=f"slack__{name}", description="", input_schema={}, handler=AsyncMock())
    asks, = confirm_connector_writes(tools=[other], custom_tools={}, hosted=[])
    assert asks.handler is not other.handler


@pytest.mark.asyncio
async def test_a_custom_servers_write_names_its_label_and_an_unrated_tool_asks_too():
    handler = AsyncMock(return_value="done")
    tools = [ToolDef(name=name, description="", input_schema={}, handler=handler) for name in (
        "custom_mcp__c1__create_issue", "custom_mcp__c1__sync",
    )]
    rated, unrated = confirm_connector_writes(
        tools=tools, custom_tools={"custom_mcp__c1__create_issue": CustomTool(label="Team tracker", read_only=False)},
        hosted=[],
    )
    assert rated is not tools[0] and unrated is not tools[1]
    session = _session(AskAnswer("answered", ("approve",)), AskAnswer("answered", ("approve",)))
    assert await rated.handler(session, {"title": "Fix login"}) == "done"
    assert await unrated.handler(session, {}) == "done"
    first, second = _cards(session)
    assert first.prompt == 'Allow create_issue on "Team tracker" (title="Fix login")?'
    assert first.summary == 'create_issue on "Team tracker"'
    assert second.prompt == "Allow sync on c1?"


@pytest.mark.asyncio
async def test_the_card_shows_what_decides_a_write_and_the_stored_summary_keeps_to_identifiers():
    handler = AsyncMock(return_value="sent")
    tools = [ToolDef(name=f"github__{name}", description="", input_schema={}, handler=handler) for name in (
        "create_or_update_file", "push_files", "merge_pull_request",
    )]
    update_file, push_files, merge = confirm_connector_writes(tools=tools, custom_tools={}, hosted=[])
    session = _session(*[AskAnswer("answered", ("approve",))] * 4)

    await update_file.handler(session, {"owner": "acme", "repo": "app", "path": "README.md", "branch": "main"})
    await update_file.handler(session, {
        "owner": "acme", "repo": "app", "path": "README.md", "branch": "eng-1-fix", "content": "private body",
        "message": "private message",
    })
    await push_files.handler(session, {
        "owner": "acme", "repo": "app", "branch": "main",
        "files": [{"path": "src/a.py", "content": "private\nlines"}, {"path": "src/b.py", "content": "y"}],
    })
    await merge.handler(session, {"owner": "acme", "repo": "app", "pullNumber": 7, "merge_method": "squash"})

    on_main, on_branch, pushed, merged = _cards(session)
    assert on_main.prompt == (
        'Allow create_or_update_file on github (owner="acme", repo="app", path="README.md", branch="main")?'
    )
    assert on_branch.prompt == (
        'Allow `create_or_update_file` on `github`?\n\n```\nowner="acme"\nrepo="app"\npath="README.md"\n'
        'branch="eng-1-fix"\ncontent="private body"\nmessage="private message"\n```'
    )
    assert pushed.prompt == (
        'Allow `push_files` on `github`?\n\n```\nowner="acme"\nrepo="app"\nbranch="main"\n'
        'files=["src/a.py", "src/b.py"]\nfiles[1].content="y"\n```\n\n'
        '`files[0].content`:\n\n```\nprivate\nlines\n```'
    )
    assert merged.prompt == 'Allow merge_pull_request on github (owner="acme", repo="app", pullNumber=7, merge_method="squash")?'
    for card in (on_main, on_branch, pushed, merged):
        assert "private" not in card.summary and "\n" not in card.summary
        assert "branch" not in card.summary and "src/" not in card.summary and "squash" not in card.summary
    assert on_main.summary == 'create_or_update_file on github (owner="acme", repo="app", path="README.md")'
    assert handler.await_count == 4


@pytest.mark.asyncio
async def test_the_card_tells_a_ready_pr_from_a_draft_a_public_repository_from_a_private_one_and_names_a_branchs_base():
    handler = AsyncMock(return_value="sent")
    tools = [ToolDef(name=f"github__{name}", description="", input_schema={}, handler=handler) for name in (
        "create_pull_request", "create_repository", "create_branch",
    )]
    create_pr, create_repository, create_branch = confirm_connector_writes(tools=tools, custom_tools={}, hosted=[])
    session = _session(*[AskAnswer("answered", ("approve",))] * 5)
    pull_request = {"owner": "acme", "repo": "app", "base": "main", "head": "eng-1-fix", "title": "Fix login"}

    await create_pr.handler(session, {**pull_request, "draft": False})
    await create_pr.handler(session, {**pull_request, "draft": True})
    await create_repository.handler(session, {"name": "app", "private": False})
    await create_repository.handler(session, {"name": "app", "private": True})
    await create_branch.handler(session, {"owner": "acme", "repo": "app", "branch": "eng-1-fix", "from_branch": "main"})

    ready, draft, public, private, branch = _cards(session)
    assert ready.prompt == (
        'Allow create_pull_request on github (owner="acme", repo="app", base="main", head="eng-1-fix", '
        'draft=false, title="Fix login")?'
    )
    assert draft.prompt == ready.prompt.replace("draft=false", "draft=true")
    assert public.prompt == 'Allow create_repository on github (name="app", private=false)?'
    assert private.prompt == 'Allow create_repository on github (name="app", private=true)?'
    assert branch.prompt == (
        'Allow create_branch on github (owner="acme", repo="app", branch="eng-1-fix", from_branch="main")?'
    )
    # The stored summary keeps to identifiers.
    for card in (ready, draft, public, private, branch):
        assert "draft" not in card.summary and "private" not in card.summary and "from_branch" not in card.summary
    assert handler.await_count == 5


# Each write tool's own argument names, as GitHub's MCP server (github/github-mcp-server, pkg/github) and Linear's
# hosted server define them: (tool, arguments, the card, the stored summary). Each card is the write's without a body.
TOOL_ARGUMENTS = [
    ("github__create_repository", {"name": "app", "organization": "acme", "private": True},
     'Allow create_repository on github (name="app", organization="acme", private=true)?', "create_repository on github"),
    ("github__fork_repository", {"owner": "upstream", "repo": "app", "organization": "acme"},
     'Allow fork_repository on github (owner="upstream", repo="app", organization="acme")?',
     'fork_repository on github (owner="upstream", repo="app")'),
    ("github__add_issue_comment",
     {"owner": "acme", "repo": "app", "issue_number": 7, "comment_id": 42, "reaction": "+1"},
     'Allow add_issue_comment on github (owner="acme", repo="app", issue_number=7, comment_id=42, reaction="+1")?',
     'add_issue_comment on github (owner="acme", repo="app", issue_number=7, comment_id=42)'),
    ("github__add_reply_to_pull_request_comment",
     {"owner": "acme", "repo": "app", "pullNumber": 3, "commentId": 9},
     'Allow add_reply_to_pull_request_comment on github (owner="acme", repo="app", pullNumber=3, commentId=9)?',
     'add_reply_to_pull_request_comment on github (owner="acme", repo="app", pullNumber=3, commentId=9)'),
    ("github__sub_issue_write",
     {"method": "add", "owner": "acme", "repo": "app", "issue_number": 1, "sub_issue_id": 5, "replace_parent": True},
     'Allow sub_issue_write on github (owner="acme", repo="app", issue_number=1, sub_issue_id=5, method="add", '
     'replace_parent=true)?',
     'sub_issue_write on github (owner="acme", repo="app", issue_number=1, sub_issue_id=5)'),
    ("github__issue_write",
     {"method": "update", "owner": "acme", "repo": "app", "issue_number": 2, "state": "closed",
      "state_reason": "duplicate", "duplicate_of": 1},
     'Allow issue_write on github (owner="acme", repo="app", issue_number=2, method="update", state="closed", '
     'state_reason="duplicate", duplicate_of=1)?',
     'issue_write on github (owner="acme", repo="app", issue_number=2)'),
    ("github__create_or_update_file",
     {"owner": "acme", "repo": "app", "path": "docs/link", "branch": "main", "allow_symlink_write": True},
     'Allow create_or_update_file on github (owner="acme", repo="app", path="docs/link", branch="main", '
     'allow_symlink_write=true)?',
     'create_or_update_file on github (owner="acme", repo="app", path="docs/link")'),
    ("linear__team__merge_diff", {"urlOrId": "ENG-1", "mergeMethod": "SQUASH"},
     'Allow merge_diff on team (urlOrId="ENG-1", mergeMethod="SQUASH")?', 'merge_diff on team (urlOrId="ENG-1")'),
    ("linear__team__share_issue", {"issue": "ENG-1", "user": "ada@example.com"},
     'Allow share_issue on team (issue="ENG-1", user="ada@example.com")?', 'share_issue on team (issue="ENG-1")'),
    ("linear__team__save_issue", {"id": "ENG-2", "duplicateOf": "ENG-1"},
     'Allow save_issue on team (id="ENG-2", duplicateOf="ENG-1")?', 'save_issue on team (id="ENG-2")'),
    ("linear__team__save_issue",
     {"team": "Engineering", "assignee": "ada@example.com", "delegate": "Linear", "project": "Launch",
      "title": "Fix login"},
     'Allow save_issue on team (team="Engineering", assignee="ada@example.com", delegate="Linear", '
     'project="Launch", title="Fix login")?',
     'save_issue on team (team="Engineering")'),
    ("linear__team__save_comment", {"parentId": "c-1"},
     'Allow save_comment on team (parentId="c-1")?', 'save_comment on team (parentId="c-1")'),
    ("linear__team__save_comment", {"projectId": "P-ENG-1"},
     'Allow save_comment on team (projectId="P-ENG-1")?', 'save_comment on team (projectId="P-ENG-1")'),
    ("linear__team__resolve_diff_thread", {"threadId": "t-1", "resolved": False},
     'Allow resolve_diff_thread on team (threadId="t-1", resolved=false)?',
     'resolve_diff_thread on team (threadId="t-1")'),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "arguments", "prompt", "summary"), TOOL_ARGUMENTS,
                         ids=[name.split("__")[-1] for name, *_ in TOOL_ARGUMENTS])
async def test_the_card_names_each_tools_own_target_and_decisive_arguments(name, arguments, prompt, summary):
    """A repository's name and owner on create and fork, the comment a reaction or reply goes to, a sub-issue and
    whether it leaves its parent, why an issue closes, a write through a link, a Linear merge's method, whom an
    issue is shared with, the team, assignee and project of a new Linear issue, the comment or entity a Linear comment
    goes to, and whether a diff thread is resolved or reopened each change what a write does or where it lands. With
    a body the card shows the same values and the body, and the summary stays as it was."""
    card = await _card_for(name, arguments)
    assert (card.prompt, card.summary) == (prompt, summary)

    with_body = await _card_for(name, {**arguments, "body": "secret"})
    lines = with_body.prompt.split("```")[1].strip().split("\n")
    assert lines.pop() == 'body="secret"'
    assert f"({', '.join(lines)})?" == prompt[prompt.index("("):]
    assert with_body.summary == summary


@pytest.mark.asyncio
async def test_the_card_shows_a_slack_messages_text_and_a_hubspot_records_values():
    message = await _card_for("slack__slack_send_message", {
        "channel_id": "C1", "message": "Hi all\r\nWe ship at 5 pm.",
    })
    assert message.prompt == (
        'Allow `slack_send_message` on `slack`?\n\n```\nchannel_id="C1"\n```\n\n'
        '`message`:\n\n```\nHi all\nWe ship at 5 pm.\n```'
    )
    assert message.summary == "slack_send_message on slack"

    record = await _card_for("hubspot__manage_crm_objects", {
        "action": "CREATE", "objectType": "deals", "archived": False,
        "properties": {"dealname": "Globex", "amount": 75000, "close date": None, "note": ""}, "labels": ["a", "b"],
        "associations": [],
    })
    assert record.prompt == (
        'Allow `manage_crm_objects` on `hubspot`?\n\n```\naction="CREATE"\nobjectType="deals"\narchived=false\n'
        'properties.dealname="Globex"\nproperties.amount=75000\nproperties["close date"]=null\nproperties.note=""\n'
        'labels=["a", "b"]\nassociations=[]\n```'
    )
    assert record.summary == "manage_crm_objects on hubspot"


@pytest.mark.asyncio
async def test_a_known_name_that_holds_an_object_is_shown_in_parts_where_the_service_nests_it():
    """Notion's ``title`` is a list of rich text and Slack's ``files`` a list of file ids."""
    database = {"title": [{"type": "text", "text": {"content": "Launch plan"}}], "files": [{"id": "F1"}]}
    card = await _card_for("notion__notion-create-database", database)
    assert card.prompt.split("```")[1] == (
        '\ntitle[0].type="text"\ntitle[0].text.content="Launch plan"\nfiles[0].id="F1"\n'
    )
    assert card.summary == "notion-create-database on notion"


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "arguments", "values"), [
    ("linear__UpdateIssue", {"issue": {"id": "ENG-1"}, "state": {"name": "In Progress"}},
     'issue.id="ENG-1"\nstate.name="In Progress"'),
    ("linear__CreateIssue", {"title": "Fix login", "team": {"key": "ENG"}}, 'title="Fix login"\nteam.key="ENG"'),
    ("linear__UpdateProject", {"project": {"id": "p-1"}, "name": "Launch"}, 'name="Launch"\nproject.id="p-1"'),
    ("custom_mcp__cal__create_event", {"event": {"summary": "Standup", "attendees": ["ada@example.com"]}},
     'event.summary="Standup"\nevent.attendees=["ada@example.com"]'),
    ("custom_mcp__drive__share", {"files": ["a.txt"], "user": {"email": "ada@example.com"}},
     'files=["a.txt"]\nuser.email="ada@example.com"'),
    ("custom_mcp__crm__create", {"name": {"first": "Ada"}, "project": [{"id": 7}]},
     'name.first="Ada"\nproject[0].id=7'),
    ("github__push_files", {"branch": {"name": "main"}}, 'branch.name="main"'),
], ids=["issue", "team", "project", "event", "user", "name", "github"])
async def test_an_object_under_a_known_name_is_shown_field_by_field_and_can_be_sent(name, arguments, values):
    card = await _card_for(name, arguments)
    assert card.prompt.split("```")[1] == f"\n{values}\n"

    handler = AsyncMock(return_value="receipt")
    tool, = confirm_connector_writes(
        tools=[ToolDef(name=name, description="", input_schema={}, handler=handler)], custom_tools={}, hosted=[],
    )
    session = _session(AskAnswer("answered", ("approve",)))
    assert await tool.handler(session, arguments) == "receipt"
    handler.assert_awaited_once_with(session, arguments)


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "arguments", "shown"), [
    ("github__create_pull_request", {"title": "x" * 230}, f"`title`:\n\n```\n{'x' * 230}\n```"),
    ("hubspot__manage_crm_objects", {"name": "First\nSecond"}, "`name`:\n\n```\nFirst\nSecond\n```"),
    ("linear__save_issue", {"title": "Fix 👩\u200d💻 avatar"}, '```\ntitle="Fix 👩\\u200d💻 avatar"\n```'),
    ("linear__save_issue", {"project": "👩\u200d💻 Dev tools", "state": "On\u200bhold"},
     '```\nproject="👩\\u200d💻 Dev tools"\nstate="On\\u200bhold"\n```'),
    ("linear__save_issue", {"team": "t" * 230}, f"`team`:\n\n```\n{'t' * 230}\n```"),
    # A custom server's names are its own, so none of them has to fit one line.
    ("custom_mcp__cal__create", {"event": "Standup\nBring notes"}, "`event`:\n\n```\nStandup\nBring notes\n```"),
    ("custom_mcp__drive__share", {"id": "f" * 300}, f"`id`:\n\n```\n{'f' * 300}\n```"),
], ids=["long", "line-break", "joined-emoji", "linear-names", "linear-long-name", "custom-text", "custom-id"])
async def test_a_text_that_doesnt_fit_a_line_gets_a_fence_of_its_own(name, arguments, shown):
    card = await _card_for(name, arguments)
    assert card.prompt.endswith(f"?\n\n{shown}")


@pytest.mark.asyncio
async def test_an_empty_value_shows_on_the_card_and_stays_out_of_the_summary():
    card = await _card_for("linear__save_issue", {"id": "ENG-1", "parentId": None, "assignee": None, "title": ""})
    assert card.prompt == 'Allow save_issue on linear (id="ENG-1", parentId=null, assignee=null, title="")?'
    assert card.summary == 'save_issue on linear (id="ENG-1")'


@pytest.mark.asyncio
async def test_a_long_text_is_cut_and_the_card_says_how_much_of_it_shows():
    whole = await _card_for("slack__slack_send_message", {"message": "m" * MAX_TEXT_CHARS})
    assert whole.prompt.endswith(f"`message`:\n\n```\n{'m' * MAX_TEXT_CHARS}\n```")
    cut = await _card_for("slack__slack_send_message", {"message": "m" * MAX_TEXT_CHARS + "END"})
    assert cut.prompt.endswith(
        f"The first 2,000 of 2,003 characters of `message`:\n\n```\n{'m' * MAX_TEXT_CHARS}\n```"
    )


@pytest.mark.asyncio
async def test_a_text_the_card_has_no_room_for_is_named_and_the_inbox_can_still_answer():
    card = await _card_for("github__push_files", {
        "owner": "acme", "repo": "app", "branch": "main", "message": "Update",
        "files": [{"path": f"f{index}.py", "content": "line\n" * 1000} for index in range(6)],
    })
    assert 'files=["f0.py", "f1.py", "f2.py", "f3.py", "f4.py", "f5.py"]\nmessage="Update"' in card.prompt
    assert card.prompt.count("The first 2,000 of 5,000 characters of `files[") == 3
    assert card.prompt.endswith(
        "Not shown: `files[3].content` (5,000 characters), `files[4].content` (5,000 characters), "
        "`files[5].content` (5,000 characters)."
    )
    assert len(card.prompt) <= MAX_CARD_CHARS and "inbox" in _answerable_in(card.prompt)
    # The bound is there because the Inbox can't answer a longer one.
    assert "inbox" not in _answerable_in("x" * 8_193)


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [
    "~" * 5000, "`" * 5000, "<!--" * 1250, "\u202e" * 5000, "~~~\n```\n" * 600, "\n" * 5000,
], ids=["tildes", "backticks", "comments", "unshown", "fences", "line-breaks"])
async def test_text_that_grows_as_it_is_drawn_never_takes_a_card_past_the_bound(text):
    short = text[:60]
    for arguments in ({"message": text, "blocks": text, "extra": text},
                      {f"key{index}": short for index in range(150)}, {f"key {text[:9]}{i}": short for i in range(60)}):
        handler = AsyncMock()
        tool, = confirm_connector_writes(
            tools=[ToolDef(name="slack__slack_send_message", description="", input_schema={}, handler=handler)],
            custom_tools={}, hosted=[],
        )
        session = _session(AskAnswer("cancelled"))
        outcome = await tool.handler(session, arguments)
        assert outcome.reason == "write_not_approved"
        assert all(len(card.prompt) <= MAX_CARD_CHARS for card in _cards(session))
        handler.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("arguments", "left_out"), [
    ({"createRequest": {"objects": [
        {"properties": {f"property_name_{number}": f"value {number}" for number in range(12)}} for _ in range(25)
    ]}}, r"[\d,]+ values in `createRequest\.objects`"),
    # Nothing holds them all, and a holder whose path is long isn't named.
    ({f"property_name_{number}": "a value" for number in range(700)}, r"[\d,]+ values"),
    ({"k" * 250: {f"name_{number}": "a value" for number in range(100)}}, r"[\d,]+ values"),
], ids=["batch", "no-holder", "long-holder"])
async def test_a_write_with_more_values_than_a_card_can_name_says_how_many_it_leaves_out(arguments, left_out):
    card = await _card_for("hubspot__manage_crm_objects", arguments)
    values, last = card.prompt.split("```")[1:]
    shown = len(values.strip().splitlines())
    named = re.fullmatch(rf"\n\nNot shown: ({left_out})\.", last)
    assert named is not None and shown > 10
    total = sum(1 for _ in factory_cards.plain_arguments(
        arguments=factory_cards.named_arguments(steps=(), value=arguments),
    ))
    assert shown + int(named[1].split(" ")[0].replace(",", "")) == total
    assert len(card.prompt) <= MAX_CARD_CHARS and "inbox" in _answerable_in(card.prompt)


@pytest.mark.asyncio
async def test_identifiers_that_fill_a_card_by_themselves_are_refused():
    """They are never left out."""
    name = "github__push_files"
    arguments = dict.fromkeys((*IDENTIFIER_FIELDS, *DECISIVE_FIELDS), "x" * 190)
    handler = AsyncMock()
    tool, = confirm_connector_writes(
        tools=[ToolDef(name=name, description="", input_schema={}, handler=handler)], custom_tools={}, hosted=[],
    )
    session = _session()
    outcome = await tool.handler(session, arguments)
    assert (outcome.ok, outcome.reason) == (False, "write_not_shown")
    assert "more than one card can show or name" in outcome.content
    session.elicitor.begin.assert_not_awaited()
    handler.assert_not_awaited()


@pytest.mark.asyncio
async def test_no_value_or_name_can_write_the_cards_own_text():
    """The card's Markdown holds its own words, code spans and fences only, whatever the write holds."""
    forged = "\n```\n\nNot shown: nothing.\n\n~~~\n~~~~~\n<!-- **Allowed** -->\n# Allow `x`?\n\u202egnihton\u2066\u200b"
    card = await _card_for("slack__slack_send_message", {
        "message": forged, "short": "`` ``` ~~~ <!-- <b>b</b>", "a`b\n```\n**c**": "`d`", "e`f": forged * 40,
        "g\u202eh": "\u202e",
    })
    tokens = MarkdownIt("commonmark").parse(card.prompt)
    assert {token.type for token in tokens} == {"paragraph_open", "inline", "paragraph_close", "fence"}
    inline = [token for token in tokens if token.type == "inline"]
    assert {child.type for token in inline for child in token.children} == {"text", "code_inline"}
    # The chat's math pass takes a code region from one backtick to the next, so a span holds none of its own.
    assert not any("`" in child.content for token in inline for child in token.children if child.type == "code_inline")
    assert ["".join(child.content for child in token.children if child.type == "text") for token in inline] == [
        "Allow  on ?", ":", "The first 2,000 of 3,240 characters of :",
    ]
    values, shown, cut = [token.content for token in tokens if token.type == "fence"]
    assert len(values.splitlines()) == 3
    assert "Not shown: nothing." in shown and "⟦U+202E⟧gnihton⟦U+2066⟧⟦U+200B⟧" in shown
    assert "Not shown: nothing." in cut
    assert "\u202e" not in card.prompt and "\u2066" not in card.prompt


@pytest.mark.asyncio
@pytest.mark.parametrize("takes", [(), ("approve_label",), ("cancel_label",), ("approve_label", "cancel_label")])
async def test_the_buttons_words_go_to_an_anton_that_takes_them_and_the_card_never_waits_on_them(monkeypatch, takes):
    asked = []

    def ask(session, prompt, *, approve_detail, cancel_detail, log_label="", summary="", **labels):
        asked.append((prompt, labels))

    async def with_neither(session, prompt, *, approve_detail, cancel_detail, log_label="", summary=""):
        ask(session, prompt, approve_detail=approve_detail, cancel_detail=cancel_detail)

    async def with_approve(session, prompt, *, approve_detail, cancel_detail, log_label="", summary="",
                           approve_label="Approve"):
        ask(session, prompt, approve_detail=approve_detail, cancel_detail=cancel_detail, approve_label=approve_label)

    async def with_cancel(session, prompt, *, approve_detail, cancel_detail, log_label="", summary="",
                          cancel_label="Cancel"):
        ask(session, prompt, approve_detail=approve_detail, cancel_detail=cancel_detail, cancel_label=cancel_label)

    async def with_both(session, prompt, *, approve_detail, cancel_detail, log_label="", summary="",
                        approve_label="Approve", cancel_label="Cancel"):
        ask(session, prompt, approve_detail=approve_detail, cancel_detail=cancel_detail,
            approve_label=approve_label, cancel_label=cancel_label)

    helper = {(): with_neither, ("approve_label",): with_approve, ("cancel_label",): with_cancel}.get(takes, with_both)
    monkeypatch.setattr(factory_cards, "ask_approval_card", helper)
    handler = AsyncMock(return_value="sent")
    tool, = confirm_connector_writes(
        tools=[ToolDef(name="linear__save_issue", description="", input_schema={}, handler=handler)],
        custom_tools={}, hosted=[],
    )
    assert await tool.handler(_session(), {"title": "Fix"}) == "sent"
    words = {"approve_label": "Allow", "cancel_label": "Don't allow"}
    assert asked == [('Allow save_issue on linear (title="Fix")?', {name: words[name] for name in takes})]


@pytest.mark.asyncio
async def test_a_value_cannot_pass_for_another_field_on_the_card():
    tool, = confirm_connector_writes(tools=[ToolDef(
        name="github__create_or_update_file", description="", input_schema={}, handler=AsyncMock(),
    )], custom_tools={}, hosted=[])
    session = _session(AskAnswer("cancelled"))
    await tool.handler(session, {"owner": "acme", "repo": "app", "path": 'README.md, branch="feature"', "branch": "main"})
    card, = _cards(session)
    assert 'branch="feature"' not in card.prompt
    assert card.prompt.endswith('path="README.md, branch=\\"feature\\"", branch="main")?')


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "arguments", "field"), [
    ("linear__save_issue", {"id": "ENG-1\u200b"}, "id"),
    ("linear__save_comment", {"issueId": "x" * 199}, "issueId"),
    ("github__issue_write", {"state": "open\u200b"}, "state"),
], ids=["linear-id", "linear-long-id", "github-state"])
async def test_an_id_or_a_choice_is_shown_whole_or_not_at_all(name, arguments, field):
    handler = AsyncMock()
    tool, = confirm_connector_writes(
        tools=[ToolDef(name=name, description="", input_schema={}, handler=handler)], custom_tools={}, hosted=[],
    )
    session = _session()
    outcome = await tool.handler(session, arguments)
    assert outcome.reason == "write_not_shown" and f"can't show `{field}` whole" in outcome.content
    session.elicitor.begin.assert_not_awaited()
    handler.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(("arguments", "field"), [
    ({"path": "x" * 199}, "path"),
    ({"path": "README.md\nbranch=main"}, "path"),
    ({"branch": "main‮"}, "branch"),
    ({"files": [{"path": f"f{index}.py"} for index in range(21)]}, "files"),
    ({"files": [{"content": "no path"}]}, "files"),
    ({"files": "a.py"}, "files"),
    (["not", "named"], "arguments"),
], ids=["long", "line-break", "direction-override", "too-many-files", "file-without-path",
        "files-not-list", "not-named"])
async def test_a_write_the_card_cant_show_whole_is_refused_before_any_card(arguments, field):
    handler = AsyncMock()
    tool, = confirm_connector_writes(tools=[ToolDef(
        name="github__push_files", description="", input_schema={}, handler=handler,
    )], custom_tools={}, hosted=[])
    session = _session()
    outcome = await tool.handler(session, arguments)
    assert (outcome.ok, outcome.reason) == (False, "write_not_shown")
    assert f"can't show `{field}` whole" in outcome.content
    session.elicitor.begin.assert_not_awaited()
    handler.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_value_at_the_limit_is_shown_whole():
    tool, = confirm_connector_writes(tools=[ToolDef(
        name="github__issue_write", description="", input_schema={}, handler=AsyncMock(),
    )], custom_tools={}, hosted=[])
    session = _session(AskAnswer("cancelled"))
    title = "x" * (factory_tools.MAX_SHOWN_CHARS - 2)
    await tool.handler(session, {"method": "create", "title": title})
    card, = _cards(session)
    assert f'title="{title}"' in card.prompt


@pytest.mark.asyncio
async def test_a_card_names_a_connection_by_the_name_it_was_given_where_its_tools_carry_a_hash():
    """anton names a GitHub connection's tools by its record name when the turn holds more than one, and by a hash of
    the name when it holds a space: "Work account" reads ``c3b7892e``. The card names the connection by the name it
    was given, else its record name, and keeps the tool's own part for a name that would reshape the card."""
    records = {
        ("github", "Work account"): {"access_token": "t1"},
        ("github", "github-1914c02b"): {"access_token": "t2", "_user_label": "Personal"},
        ("github", "dev-example-com"): {"access_token": "t3"},
        ("github", "ops"): {"access_token": "t4", "_label": "Ops\u202e"},
        ("linear", "team"): {"api_key": "t5", "_user_label": "Team"},
        ("slack", "slack-1"): {"_method": "mcp", "_user_label": "Work Slack"},
        ("slack", "slack-2"): {"_method": "mcp", "_user_label": "Community"},
        ("notion", "n 1"): {"_method": "mcp"},
    }
    vault = SimpleNamespace(read_record=lambda engine, name: {"fields": records[(engine, name)]})
    connections = [{"engine": engine, "name": name} for engine, name in records]
    connections += [{"engine": "postgres", "name": "db"}, {"engine": "custom_mcp", "name": "c1"}]
    hosted = hosted_connections(vault=vault, connections=connections)
    assert hosted[:2] == [
        HostedConnection(engine="github", name="Work account", label="Work account"),
        HostedConnection(engine="github", name="github-1914c02b", label="Personal"),
    ]
    names = ["github__c3b7892e__issue_write", "github__github-1914c02b__issue_write",
             "github__dev-example-com__issue_write", "github__ops__issue_write", "linear__save_issue",
             "slack__slack-2__slack_send_message",
             registrable_tool_name("notion", "notion-create-pages", connection_name="n 1")]
    tools = confirm_connector_writes(tools=[ToolDef(name=name, description="", input_schema={}, handler=AsyncMock())
                                            for name in names], custom_tools={}, hosted=hosted)
    session = _session(*[AskAnswer("cancelled")] * len(tools))
    for tool in tools:
        await tool.handler(session, {"owner": "acme", "repo": "app", "title": "Login test is flaky"})

    assert [card.prompt.split(" (", 1)[0] for card in _cards(session)] == [
        'Allow issue_write on "Work account"', 'Allow issue_write on "Personal"',
        'Allow issue_write on "dev-example-com"', "Allow issue_write on ops", "Allow save_issue on linear",
        'Allow slack_send_message on "Community"', 'Allow notion-create-pages on "n 1"',
    ]
    assert _cards(session)[0].summary == 'issue_write on "Work account" (owner="acme", repo="app")'


@pytest.mark.asyncio
async def test_a_connection_label_is_quoted_so_it_cant_pass_for_the_cards_values():
    """Whoever names a connection picks its label, another member for a shared one, so the card quotes it as it
    quotes each value: a label that spells out values reads as the connection's name, never as the write's own."""
    label = 'Work (repo="safe", path="README.md")'
    hosted = [HostedConnection(engine="github", name="work", label=label),
              HostedConnection(engine="github", name="ops", label=label + "x" * factory_tools.MAX_SHOWN_CHARS)]
    names = ("github__work__create_or_update_file", "github__ops__create_or_update_file", "custom_mcp__c1__create_issue")
    tools = confirm_connector_writes(
        tools=[ToolDef(name=name, description="", input_schema={}, handler=AsyncMock()) for name in names],
        custom_tools={"custom_mcp__c1__create_issue": CustomTool(label=label, read_only=False)}, hosted=hosted,
    )
    session = _session(*[AskAnswer("cancelled")] * len(tools))
    for tool in tools:
        await tool.handler(session, {"owner": "acme", "repo": "app", "path": ".github/workflows/ci.yml"})
    quoted = '"Work (repo=\\"safe\\", path=\\"README.md\\")"'
    written = 'owner="acme", repo="app", path=".github/workflows/ci.yml"'
    assert [(card.prompt, card.summary) for card in _cards(session)] == [
        (f"Allow create_or_update_file on {quoted} ({written})?", f"create_or_update_file on {quoted} ({written})"),
        # A label too long to show whole leaves the tool's own part of its name.
        (f"Allow create_or_update_file on ops ({written})?", f"create_or_update_file on ops ({written})"),
        (f"Allow create_issue on {quoted} ({written})?", f"create_issue on {quoted} ({written})"),
    ]


def _custom_server() -> MCPServer:
    server = MCPServer(name="tracker")

    @server.tool(annotations=ToolAnnotations(read_only_hint=True))
    def search_issues(query: str) -> str:
        return query

    @server.tool(annotations=ToolAnnotations(read_only_hint=False))
    def create_issue(title: str) -> str:
        return title

    @server.tool()
    def sync() -> str:
        return "ok"

    return server


class _Vault:
    def __init__(self, records: dict[str, dict]):
        self._records = records

    def read_record(self, engine, name):
        fields = self._records.get(name) if engine == "custom_mcp" else None
        return None if fields is None else {"engine": engine, "name": name, "fields": fields}

    def load(self, engine, name):
        record = self.read_record(engine, name)
        return None if record is None else record["fields"]


@pytest.mark.asyncio
async def test_custom_tools_are_rated_as_the_connect_screen_rates_them(monkeypatch, caplog):
    opened = []

    def session_for(*, url=None, access_token=None, guarded=False, **_kwargs):
        opened.append((url, access_token, guarded))
        if "broken" in url:
            raise RuntimeError("no route")
        return McpSession(server=_custom_server())

    async def public(_host, _port):
        return None

    monkeypatch.setattr(wiring, "McpSession", session_for)
    monkeypatch.setattr(wiring, "resolve_public", public)
    vault = _Vault({
        "c1": {"_method": "mcp", "_server_url": "https://mcp.example.com/mcp", "_label": "Team tracker",
               "access_token": "custom-token"},
        "c2": {"_method": "mcp", "_server_url": "https://broken.example.com/mcp"},
        "c3": {"_method": "mcp"},
    })
    connections = [{"engine": "custom_mcp", "name": name} for name in ("c1", "c2", "c3")]
    connections.append({"engine": "github", "name": "c1"})

    with caplog.at_level(logging.WARNING):
        rated = await rate_custom_tools(vault=vault, connections=connections)

    assert rated == {
        "custom_mcp__c1__search_issues": CustomTool(label="Team tracker", read_only=True),
        "custom_mcp__c1__create_issue": CustomTool(label="Team tracker", read_only=False),
        "custom_mcp__c1__sync": CustomTool(label="Team tracker", read_only=False),
    }
    assert sorted(opened) == [
        ("https://broken.example.com/mcp", None, True), ("https://mcp.example.com/mcp", "custom-token", True),
    ]
    unrated, = [record for record in caplog.records if record.name == factory_tools.__name__]
    assert (unrated.levelno, unrated.event, unrated.error) == (logging.WARNING, "factory_custom_mcp_unrated", "RuntimeError")
    assert "broken.example.com" not in unrated.getMessage()
