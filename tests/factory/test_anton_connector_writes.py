"""A direct connector write from Factory needs approval for that invocation."""

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from anton.core.interaction.elicit import ApprovalRequest, AskAnswer
from anton.core.mcp import wiring
from anton.core.mcp.client import McpSession
from anton.core.tools.tool_defs import ToolDef
from mcp.server.mcpserver import MCPServer
from mcp_types import ToolAnnotations

from cowork.harnesses.anton_harness import factory_tools
from cowork.harnesses.anton_harness.factory_tools import (
    CustomTool, HostedConnection, confirm_connector_writes, hosted_connections, rate_custom_tools,
)


def _session(*answers):
    elicitor = SimpleNamespace(
        supported_kinds=("choice",), begin=AsyncMock(), ask=AsyncMock(side_effect=list(answers)), end=AsyncMock(),
    )
    return SimpleNamespace(elicitor=elicitor, emitter=object(), emit=AsyncMock(), answer_wait_s=0)


def _cards(session) -> list[ApprovalRequest]:
    return [card for _question_id, card in (call.args for call in session.elicitor.begin.await_args_list)]


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["github__issue_write", "linear__team__save_issue", "custom_mcp__tracker__file"])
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
        assert "TEST-1" in card.prompt and "private draft" not in card.prompt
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
        "hubspot__manage_crm_objects", "web_fetch",
    )]
    wrapped = confirm_connector_writes(
        tools=tools, custom_tools={"custom_mcp__tracker__search": CustomTool(label="Tracker", read_only=True)},
        hosted=[],
    )
    outcome = await wrapped[0].handler(SimpleNamespace(elicitor=None), {})
    assert not outcome.ok
    handler.assert_not_awaited()
    assert all(left is right for left, right in zip(tools[1:], wrapped[1:]))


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

    await update_file.handler(session, {
        "owner": "acme", "repo": "app", "path": "README.md", "branch": "main", "content": "private body",
        "message": "private message",
    })
    await update_file.handler(session, {
        "owner": "acme", "repo": "app", "path": "README.md", "branch": "eng-1-fix", "content": "private body",
    })
    await push_files.handler(session, {
        "owner": "acme", "repo": "app", "branch": "main",
        "files": [{"path": "src/a.py", "content": "x"}, {"path": "src/b.py", "content": "y"}],
    })
    await merge.handler(session, {"owner": "acme", "repo": "app", "pullNumber": 7, "merge_method": "squash"})

    on_main, on_branch, pushed, merged = _cards(session)
    assert on_main.prompt == (
        'Allow create_or_update_file on github (owner="acme", repo="app", path="README.md", branch="main")?'
    )
    assert on_branch.prompt != on_main.prompt and 'branch="eng-1-fix"' in on_branch.prompt
    assert pushed.prompt == (
        'Allow push_files on github (owner="acme", repo="app", branch="main", files=["src/a.py", "src/b.py"])?'
    )
    assert merged.prompt == 'Allow merge_pull_request on github (owner="acme", repo="app", pullNumber=7, merge_method="squash")?'
    for card in (on_main, on_branch, pushed, merged):
        assert "private" not in card.prompt and "private" not in card.summary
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
# hosted server define them: (tool, arguments, the card, the stored summary).
TOOL_ARGUMENTS = [
    ("github__create_repository", {"name": "app", "organization": "acme", "private": True, "description": "secret"},
     'Allow create_repository on github (name="app", organization="acme", private=true)?', "create_repository on github"),
    ("github__fork_repository", {"owner": "upstream", "repo": "app", "organization": "acme"},
     'Allow fork_repository on github (owner="upstream", repo="app", organization="acme")?',
     'fork_repository on github (owner="upstream", repo="app")'),
    ("github__add_issue_comment",
     {"owner": "acme", "repo": "app", "issue_number": 7, "comment_id": 42, "reaction": "+1", "body": "secret"},
     'Allow add_issue_comment on github (owner="acme", repo="app", issue_number=7, comment_id=42, reaction="+1")?',
     'add_issue_comment on github (owner="acme", repo="app", issue_number=7, comment_id=42)'),
    ("github__add_reply_to_pull_request_comment",
     {"owner": "acme", "repo": "app", "pullNumber": 3, "commentId": 9, "body": "secret"},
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
     {"owner": "acme", "repo": "app", "path": "docs/link", "branch": "main", "allow_symlink_write": True,
      "content": "secret"},
     'Allow create_or_update_file on github (owner="acme", repo="app", path="docs/link", branch="main", '
     'allow_symlink_write=true)?',
     'create_or_update_file on github (owner="acme", repo="app", path="docs/link")'),
    ("linear__team__merge_diff", {"urlOrId": "ENG-1", "mergeMethod": "SQUASH"},
     'Allow merge_diff on team (urlOrId="ENG-1", mergeMethod="SQUASH")?', 'merge_diff on team (urlOrId="ENG-1")'),
    ("linear__team__share_issue", {"issue": "ENG-1", "user": "ada@example.com"},
     'Allow share_issue on team (issue="ENG-1", user="ada@example.com")?', 'share_issue on team (issue="ENG-1")'),
    ("linear__team__save_issue", {"id": "ENG-2", "duplicateOf": "ENG-1", "description": "secret"},
     'Allow save_issue on team (id="ENG-2", duplicateOf="ENG-1")?', 'save_issue on team (id="ENG-2")'),
    ("linear__team__save_issue",
     {"team": "Engineering", "assignee": "ada@example.com", "delegate": "Linear", "project": "Launch",
      "title": "Fix login", "description": "secret"},
     'Allow save_issue on team (team="Engineering", assignee="ada@example.com", delegate="Linear", '
     'project="Launch", title="Fix login")?',
     'save_issue on team (team="Engineering")'),
    ("linear__team__save_comment", {"parentId": "c-1", "body": "secret"},
     'Allow save_comment on team (parentId="c-1")?', 'save_comment on team (parentId="c-1")'),
    ("linear__team__save_comment", {"projectId": "P-ENG-1", "body": "secret"},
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
    goes to, and whether a diff thread is resolved or reopened each change what a write does or where it lands."""
    tool, = confirm_connector_writes(tools=[ToolDef(name=name, description="", input_schema={}, handler=AsyncMock())],
                                     custom_tools={}, hosted=[])
    session = _session(AskAnswer("cancelled"))
    await tool.handler(session, arguments)
    card, = _cards(session)
    assert (card.prompt, card.summary) == (prompt, summary)
    assert "secret" not in card.prompt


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
@pytest.mark.parametrize(("arguments", "field"), [
    ({"title": "x" * 199}, "title"),
    ({"path": "README.md\nbranch=main"}, "path"),
    ({"branch": "main‮"}, "branch"),
    ({"branch": {"name": "main"}}, "branch"),
    ({"files": [{"path": f"f{index}.py"} for index in range(21)]}, "files"),
    ({"files": [{"content": "no path"}]}, "files"),
    ({"files": "a.py"}, "files"),
    (["not", "named"], "arguments"),
], ids=["long", "line-break", "direction-override", "not-scalar", "too-many-files", "file-without-path",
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
    }
    vault = SimpleNamespace(read_record=lambda engine, name: {"fields": records[(engine, name)]})
    connections = [{"engine": engine, "name": name} for engine, name in records]
    connections.append({"engine": "postgres", "name": "db"})
    hosted = hosted_connections(vault=vault, connections=connections)
    assert hosted[:2] == [
        HostedConnection(engine="github", name="Work account", label="Work account"),
        HostedConnection(engine="github", name="github-1914c02b", label="Personal"),
    ]
    names = ["github__c3b7892e__issue_write", "github__github-1914c02b__issue_write",
             "github__dev-example-com__issue_write", "github__ops__issue_write", "linear__save_issue"]
    tools = confirm_connector_writes(tools=[ToolDef(name=name, description="", input_schema={}, handler=AsyncMock())
                                            for name in names], custom_tools={}, hosted=hosted)
    session = _session(*[AskAnswer("cancelled")] * len(tools))
    for tool in tools:
        await tool.handler(session, {"owner": "acme", "repo": "app", "title": "Login test is flaky"})

    assert [card.prompt.split(" (", 1)[0] for card in _cards(session)] == [
        'Allow issue_write on "Work account"', 'Allow issue_write on "Personal"',
        'Allow issue_write on "dev-example-com"', "Allow issue_write on ops", "Allow save_issue on linear",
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
