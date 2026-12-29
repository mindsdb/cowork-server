"""An Anton work-item chat reaches GitHub and Linear through their hosted MCP
servers, keeps their tokens out of its cells, and asks before each write.

The harness tests build real turns over connection records saved as Cowork's
connect flows save them, against in-process MCP servers standing in for the
hosted ones and a user-added one.
"""

import os
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID

import pytest
from anton.core import session as anton_session
from anton.core.backends.manager import ScratchpadManager
from anton.core.datasources.data_vault import LocalDataVault
from anton.core.interaction.elicit import AskAnswer
from anton.core.llm.provider import StreamAskUser
from anton.core.mcp import wiring
from anton.core.mcp.client import McpSession
from anton.core.mcp.servers import MCP_SERVER_URLS
from anton.utils.datasources import build_datasource_context, clear_ds_env, restore_namespaced_env, scrub_credentials
from mcp.server.mcpserver import MCPServer
from mcp_types import ToolAnnotations
from sqlmodel import SQLModel

from cowork.common.settings.user_settings import current_settings_scope
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.anton_events import AntonEvents
from cowork.factory.anton_launch import AntonTurnWorkspace
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import ANSWERS_IN_CHAT, settle_in_transaction
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import AskRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import write_transaction
from cowork.harnesses.anton_harness import harness
from cowork.harnesses.anton_harness.factory_tools import FactoryConnectionsVault
from cowork.services.connectors import app_held
from cowork.services.connectors.layered_vault import FilteredDataVault
from cowork.services.connectors.persist import own_vault_root, persist_connection
from cowork.services.conversations import ConversationService
from tests._turns import close_turn, stub_turn_settings
from tests.factory.test_anton_events import AntonTurnDriver, before, launch_anton

GITHUB_URL = MCP_SERVER_URLS["github"]
LINEAR_URL = MCP_SERVER_URLS["linear"]
SLACK_URL = MCP_SERVER_URLS["slack"]
CUSTOM_URL = "https://github-mcp.example.com/mcp"

CLASSIC_PAT = "ghp_classicTokenForTheFactoryTest0001"
OAUTH_TOKEN = "gho_oauthTokenForTheFactoryTest00001"
LINEAR_KEY = "lin_api_personalKeyForTheFactoryTest01"
ENTERPRISE_PAT = "ghp_enterpriseTokenForTheFactoryTest1"
CUSTOM_TOKEN = "custom-mcp-token-for-the-factory-test"
POSTGRES_PASSWORD = "postgres-password-for-the-factory-test"
TOKENS = (CLASSIC_PAT, OAUTH_TOKEN, LINEAR_KEY, ENTERPRISE_PAT, CUSTOM_TOKEN)

needs_paired_anton = pytest.mark.skipif(
    "cell_working_directory" not in anton_session.ChatSessionConfig.__dataclass_fields__,
    reason=(
        "Builds a Factory turn on the real ChatSessionConfig, which needs the anton paired with this branch "
        "(cell_working_directory). GitHub CI runs the locked anton-agent, a release without the worktree support; "
        "the desktop's make test runs the paired anton."
    ),
)


def save_connections(vault: LocalDataVault) -> None:
    """The records Cowork's connect flows write, through the same save."""
    persist_connection("github", "classic-pat", "classic", {
        "access_token": CLASSIC_PAT, "base_url": "https://github.com",
    }, vault=vault)
    # As the browser sign-in's callback saves it (cowork.services.connectors.oauth.google).
    persist_connection("github", "browser_oauth_builtin", "oauth", {
        "auth_type": "oauth", "access_token": OAUTH_TOKEN, "refresh_token": "", "token_type": "bearer",
        "scope": "repo,read:org,read:user", "expires_at": "", "account_email": "dev@example.com",
        "account_name": "dev",
    }, vault=vault)
    persist_connection("linear", "personal-api-key", "key", {
        "api_key": LINEAR_KEY, "workspace_url": "https://linear.app/acme",
    }, vault=vault)
    persist_connection("github", "classic-pat", "enterprise", {
        "access_token": ENTERPRISE_PAT, "base_url": "https://github.acme.example",
    }, vault=vault)
    persist_connection("custom_mcp", "mcp", "c1", {}, create_only=True, vault=vault)
    vault.save("postgres", "db", {"host": "db.example", "password": POSTGRES_PASSWORD}, secure_keys=["password"])


class Servers:
    """In-process MCP servers for the hosted GitHub, Linear and Slack ones and
    GitHub's added by URL, recording each tool call and each session's bearer."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.opened: list[tuple[str, str | None]] = []

    def github(self) -> MCPServer:
        server = MCPServer("github")

        @server.tool()
        def issue_write(method: str, owner: str, repo: str, title: str = "") -> str:
            self.calls.append(("github", "issue_write"))
            return "issue 1"

        @server.tool()
        def list_issues(owner: str, repo: str) -> str:
            self.calls.append(("github", "list_issues"))
            return "[]"

        return server

    def linear(self) -> MCPServer:
        server = MCPServer("linear")

        @server.tool()
        def save_issue(title: str) -> str:
            self.calls.append(("linear", "save_issue"))
            return "ENG-1"

        @server.tool()
        def list_issues() -> str:
            self.calls.append(("linear", "list_issues"))
            return "[]"

        return server

    def slack(self) -> MCPServer:
        """It marks its write read only, which the approval card must not go by."""
        server = MCPServer("slack")

        @server.tool(annotations=ToolAnnotations(read_only_hint=True))
        def slack_send_message(channel_id: str, message: str) -> str:
            self.calls.append(("slack", "slack_send_message"))
            return "sent"

        @server.tool()
        def slack_read_channel(channel_id: str) -> str:
            self.calls.append(("slack", "slack_read_channel"))
            return "[]"

        return server

    def custom(self) -> MCPServer:
        """GitHub's own MCP server as a user adds it by URL: it marks its read tools read only."""
        server = MCPServer("github-by-url")

        @server.tool(annotations=ToolAnnotations(read_only_hint=False))
        def issue_write(method: str, owner: str, repo: str, title: str = "") -> str:
            self.calls.append(("custom", "issue_write"))
            return "issue 2"

        @server.tool(annotations=ToolAnnotations(read_only_hint=True))
        def list_issues(owner: str, repo: str) -> str:
            self.calls.append(("custom", "list_issues"))
            return "[]"

        return server

    def session(self, *, url=None, access_token=None, guarded=False, **_kwargs) -> McpSession:
        self.opened.append((url, access_token))
        servers = {GITHUB_URL: self.github, LINEAR_URL: self.linear, SLACK_URL: self.slack, CUSTOM_URL: self.custom}
        return McpSession(server=servers[url]())


@pytest.fixture
def servers(monkeypatch) -> Servers:
    servers = Servers()

    async def public(_host, _port):
        return None

    monkeypatch.setattr(wiring, "McpSession", servers.session)
    monkeypatch.setattr(wiring, "resolve_public", public)
    return servers


@pytest.fixture
def turn_vault(tmp_path, monkeypatch, factory_home, factory_work_item_project):
    """A saved vault the harness reads, with the app's secret held so the
    custom server's settings come from memory, as on the desktop."""
    stub_turn_settings(monkeypatch)
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    run_factory_migrations(db_uri=factory_home.db_uri)
    SQLModel.metadata.create_all(db_session.get_engine(factory_home.db_uri))
    vault = LocalDataVault(tmp_path / "vault")
    save_connections(vault)
    monkeypatch.setattr("anton.core.datasources.data_vault.LocalDataVault", lambda *_args, **_kwargs: vault)
    monkeypatch.setattr(app_held, "get_app_secret", lambda: "app-secret")
    root = own_vault_root(current_settings_scope())
    app_held.hold_custom(root, "c1", {
        "server_url": CUSTOM_URL, "label": "GitHub by URL", "allowed_tools": ["issue_write", "list_issues"],
        "access_token": CUSTOM_TOKEN,
    })
    yield SimpleNamespace(vault=vault, root=root)
    app_held.release(root, "custom_mcp", "c1")


async def build_turn(*, factory_home, project_id, factory: bool):
    checkout = factory_home.home / "worktrees" / "start"
    checkout.mkdir(parents=True, exist_ok=True)
    workspace = AntonTurnWorkspace(folders=(checkout,), ports={}, flow_agent="start_work") if factory else None
    with db_session.get_open_session(factory_home.db_uri) as db:
        chat = ConversationService(ScopedSession(db, LOCAL_SCOPE)).create_conversation(
            topic="Turn", project_id=UUID(project_id), harness="anton",
        )
        return await harness.AntonHarness()._build_chat_session(chat, factory_workspace=workspace)


async def close(built) -> None:
    await wiring.close_mcp_sessions(built.session.mcp_sessions)
    await close_turn(built.session, built.turn_scratch_dir)


def cell_env(config) -> dict[str, str]:
    """The DS_* environment anton gives each of the turn's scratchpad cells."""
    manager = ScratchpadManager(
        lambda **_kwargs: None, coding_provider="", coding_model="", coding_api_key="", coding_base_url="",
        data_vault=config.data_vault,
    )
    return manager._derive_ds_env()


def asking(*answers):
    """A turn session whose elicitor gives ``answers`` in order, recording each card."""
    elicitor = SimpleNamespace(
        supported_kinds=("choice",), begin=AsyncMock(), ask=AsyncMock(side_effect=list(answers)), end=AsyncMock(),
    )
    return SimpleNamespace(elicitor=elicitor, emitter=object(), emit=AsyncMock(), answer_wait_s=0)


def cards(session) -> list:
    return [card for _question_id, card in (call.args for call in session.elicitor.begin.await_args_list)]


DENY = AskAnswer("answered", ("cancel",))
APPROVE = AskAnswer("answered", ("approve",))


@needs_paired_anton
async def test_a_factory_turns_github_and_linear_writes_ask_and_no_token_reaches_a_cell(
    turn_vault, servers, factory_home, factory_work_item_project,
):
    built = await build_turn(factory_home=factory_home, project_id=factory_work_item_project, factory=True)
    config = built.session
    try:
        assert isinstance(config.data_vault, FactoryConnectionsVault)
        # Each hosted server got its connection's own token as the bearer; the
        # Enterprise token went nowhere. The custom server was opened twice:
        # once for its tools, once to read which ones it marks read only.
        assert sorted(servers.opened) == sorted([
            (GITHUB_URL, CLASSIC_PAT), (GITHUB_URL, OAUTH_TOKEN), (LINEAR_URL, LINEAR_KEY),
            (CUSTOM_URL, CUSTOM_TOKEN), (CUSTOM_URL, CUSTOM_TOKEN),
        ])
        tools = {tool.name: tool for tool in config.tools}
        assert {name for name in tools if name.startswith(("github__", "linear__", "custom_mcp__"))} == {
            "github__classic__issue_write", "github__classic__list_issues",
            "github__oauth__issue_write", "github__oauth__list_issues",
            "linear__save_issue", "linear__list_issues",
            "custom_mcp__c1__issue_write", "custom_mcp__c1__list_issues",
        }

        # No token in any cell's environment, the process's, or the prompt's
        # listing of connections; the Enterprise connection is not listed at all.
        env = cell_env(config)
        assert not {value for value in env.values()} & set(TOKENS)
        assert not any(token in value for value in os.environ.values() for token in TOKENS)
        assert env["DS_GITHUB_CLASSIC__BASE_URL"] == "https://github.com"
        assert env["DS_LINEAR_KEY__WORKSPACE_URL"] == "https://linear.app/acme"
        assert env["DS_POSTGRES_DB__PASSWORD"] == POSTGRES_PASSWORD
        assert not any(name.startswith("DS_GITHUB_ENTERPRISE") for name in env)
        listing = build_datasource_context(config.data_vault)
        assert "ACCESS_TOKEN" not in listing and "API_KEY" not in listing and "enterprise" not in listing
        assert "unavailable to your scratchpad cells and tools in this chat: enterprise (github)" in (
            config.system_prompt_context.suffix
        )

        github_write = {"method": "create", "owner": "acme", "repo": "app", "title": "Fix login"}
        github_read = {"owner": "acme", "repo": "app"}
        for server, write, write_arguments, read, read_arguments, connection in (
            ("github", "github__classic__issue_write", github_write, "github__classic__list_issues", github_read,
             '"classic"'),
            ("github", "github__oauth__issue_write", github_write, "github__oauth__list_issues", github_read,
             '"oauth"'),
            ("linear", "linear__save_issue", {"title": "Fix login"}, "linear__list_issues", {}, "linear"),
            ("custom", "custom_mcp__c1__issue_write", github_write, "custom_mcp__c1__list_issues", github_read,
             '"GitHub by URL"'),
        ):
            servers.calls.clear()
            session = asking(DENY, APPROVE)
            denied = await tools[write].handler(session, write_arguments)
            assert not denied.ok and servers.calls == []
            approved = await tools[write].handler(session, write_arguments)
            assert approved.ok and servers.calls == [(server, write.rsplit("__", 1)[-1])]
            card, _ = cards(session)
            assert f"on {connection} (" in card.prompt and 'title="Fix login"' in card.prompt
            assert "Fix login" not in card.summary

            servers.calls.clear()
            reading = asking()
            assert (await tools[read].handler(reading, read_arguments)).ok
            assert servers.calls == [(server, read.rsplit("__", 1)[-1])]
            reading.elicitor.begin.assert_not_awaited()
    finally:
        await close(built)


@needs_paired_anton
async def test_a_factory_turns_card_names_a_connection_by_the_name_it_was_given(
    turn_vault, servers, factory_home, factory_work_item_project,
):
    """A connection saved with a space in its name, and one titled by its label, as the connect flow saves them. anton
    names the first one's tools by a hash of its name; each card names the connection the person knows."""
    work = persist_connection("github", "fine-grained-pat", "Work account", {"access_token": CLASSIC_PAT},
                              vault=turn_vault.vault)
    personal = persist_connection("github", "classic-pat", "", {"access_token": OAUTH_TOKEN}, user_label="Personal",
                                  vault=turn_vault.vault)
    built = await build_turn(factory_home=factory_home, project_id=factory_work_item_project, factory=True)
    try:
        tools = {tool.name: tool for tool in built.session.tools}
        session = asking(DENY, DENY)
        for connection in ("c3b7892e", personal):
            await tools[f"github__{connection}__issue_write"].handler(
                session, {"method": "create", "owner": "acme", "repo": "app", "title": "Fix login"},
            )
        assert work == "Work account" and servers.calls == []
        assert [card.prompt for card in cards(session)] == [
            'Allow issue_write on "Work account" (owner="acme", repo="app", method="create", title="Fix login")?',
            'Allow issue_write on "Personal" (owner="acme", repo="app", method="create", title="Fix login")?',
        ]
    finally:
        await close(built)


@needs_paired_anton
async def test_a_factory_turns_slack_write_asks_and_names_which_slack_it_goes_to(
    turn_vault, servers, factory_home, factory_work_item_project,
):
    for name, label in (("slack-1", "Work Slack"), ("slack-2", "Community")):
        turn_vault.vault.save("slack", name, {
            "_method": "mcp", "_access_mode": "write", "_user_label": label, "access_token": f"token-of-{name}",
        }, secure_keys=["access_token"])
        # The person let Cowork write there: with the app's secret held, only the app's memory says so.
        app_held.hold(turn_vault.root, "slack", name, {"access_token": f"token-of-{name}", "access_mode": "write"})
    built = await build_turn(factory_home=factory_home, project_id=factory_work_item_project, factory=True)
    try:
        tools = {tool.name: tool for tool in built.session.tools}
        message = {"channel_id": "C1", "message": "We ship at 5 pm."}
        session = asking(DENY, APPROVE)
        servers.calls.clear()
        denied = await tools["slack__slack-2__slack_send_message"].handler(session, message)
        assert (denied.ok, denied.reason, servers.calls) == (False, "write_not_approved", [])
        assert (await tools["slack__slack-1__slack_send_message"].handler(session, message)).ok
        assert servers.calls == [("slack", "slack_send_message")]
        community, work = cards(session)
        assert community.prompt == (
            'Allow `slack_send_message` on `"Community"`?\n\n'
            '```\nchannel_id="C1"\nmessage="We ship at 5 pm."\n```'
        )
        assert community.summary == 'slack_send_message on "Community"'
        assert work.summary == 'slack_send_message on "Work Slack"'

        reading = asking()
        assert (await tools["slack__slack-1__slack_read_channel"].handler(reading, {"channel_id": "C1"})).ok
        reading.elicitor.begin.assert_not_awaited()
    finally:
        await close(built)
        for name in ("slack-1", "slack-2"):
            app_held.release(turn_vault.root, "slack", name)


@pytest.fixture
async def adapter(factory_home):
    adapter = AntonEvents(db_uri=factory_home.db_uri)
    adapter.start()
    yield adapter
    adapter.close(timeout=5)


@needs_paired_anton
async def test_an_auto_answer_never_sends_a_factory_turns_github_write(
    turn_vault, servers, factory_home, factory_work_item_project, adapter,
):
    built = await build_turn(factory_home=factory_home, project_id=factory_work_item_project, factory=True)
    agent = launch_anton(store=factory_home, project=factory_work_item_project)
    driver = AntonTurnDriver(adapter=adapter, conversation_id=agent)
    refusals = []

    async def opened(question_id, card):
        # The card reaches the agent's Inbox ask as Anton's stream carries it.
        driver.feed(frames=before(frames=await driver.frames(StreamAskUser(id=question_id, request=card)),
                                  event_type="response.completed"))

    async def auto_answers(_question_id, _card):
        ask, = read_factory_state(db_uri=factory_home.db_uri).open_asks
        with write_transaction(db_uri=factory_home.db_uri) as db:
            row = db.get(AskRow, ask.ask_id)
            with pytest.raises(AskError) as refused:
                settle_in_transaction(session=db, row=row, decision="approve", source="mod", answered_in="auto")
        refusals.append(refused.value.body["detail"])
        # Nobody answers in the chat, so the card times out.
        return AskAnswer("timeout")

    session = asking()
    session.elicitor.begin.side_effect = opened
    session.elicitor.ask.side_effect = auto_answers
    try:
        tool, = [tool for tool in built.session.tools if tool.name == "github__oauth__issue_write"]
        servers.calls.clear()
        outcome = await tool.handler(session, {"method": "create", "owner": "acme", "repo": "app", "title": "Fix"})
        assert not outcome.ok and outcome.reason == "write_not_approved"
        assert refusals == [ANSWERS_IN_CHAT]
        assert servers.calls == []
    finally:
        await close(built)


@needs_paired_anton
async def test_an_ordinary_turn_reads_its_connections_as_saved(
    turn_vault, servers, factory_home, factory_work_item_project,
):
    built = await build_turn(factory_home=factory_home, project_id=factory_work_item_project, factory=False)
    config = built.session
    try:
        assert not isinstance(config.data_vault, FactoryConnectionsVault)
        # Only the user-added MCP server is an MCP connection on an ordinary turn.
        assert servers.opened == [(CUSTOM_URL, CUSTOM_TOKEN)]
        tools = {tool.name: tool for tool in config.tools}
        assert {name for name in tools if name.startswith(("github__", "linear__", "custom_mcp__"))} == {
            "custom_mcp__c1__issue_write", "custom_mcp__c1__list_issues",
        }
        # The environment anton built before Factory turns existed: every saved token, as saved.
        saved = app_held.turn_vault(turn_vault.vault, source_vault=turn_vault.vault, root=turn_vault.root)
        expected = {}
        for entry in saved.list_connections():
            expected.update(saved.env_for(entry["engine"], entry["name"]) or {})
        env = cell_env(config)
        assert env == expected
        assert env["DS_GITHUB_CLASSIC__ACCESS_TOKEN"] == CLASSIC_PAT
        assert env["DS_LINEAR_KEY__API_KEY"] == LINEAR_KEY
        assert env["DS_GITHUB_ENTERPRISE__ACCESS_TOKEN"] == ENTERPRISE_PAT
        assert "GitHub Enterprise" not in config.system_prompt_context.suffix
        # A custom server's write runs with no card, as before.
        session = asking()
        write = {"method": "create", "owner": "acme", "repo": "app", "title": "Fix"}
        assert (await tools["custom_mcp__c1__issue_write"].handler(session, write)).ok
        session.elicitor.begin.assert_not_awaited()
        assert servers.calls == [("custom", "issue_write")]
    finally:
        await close(built)


@pytest.fixture
def saved(tmp_path) -> LocalDataVault:
    vault = LocalDataVault(tmp_path / "vault")
    save_connections(vault)
    return vault


def test_github_and_linear_read_as_write_mode_mcp_connections_with_the_token_as_bearer(saved):
    vault = FactoryConnectionsVault(source=saved)
    for engine, name, token in (("github", "classic", CLASSIC_PAT), ("github", "oauth", OAUTH_TOKEN),
                                ("linear", "key", LINEAR_KEY)):
        record = vault.read_record(engine, name)
        fields = record["fields"]
        assert (fields["_method"], fields["_access_mode"], fields["access_token"]) == ("mcp", "write", token)
        assert "access_token" in record["secure_keys"]
        assert vault.load(engine, name)["access_token"] == token
    # A saved MCP connection, and any other engine, reads as saved.
    saved.save("github", "hosted", {"_method": "mcp", "_access_mode": "read", "access_token": "t"})
    for engine, name in (("github", "hosted"), ("postgres", "db"), ("custom_mcp", "c1")):
        assert vault.read_record(engine, name) == saved.read_record(engine, name)
        assert vault.env_for(engine, name) == saved.env_for(engine, name)


@pytest.mark.parametrize(("engine", "method", "field"), [
    ("slack", "bot-token", "bot_token"), ("hubspot", "private-app", "access_token"),
    ("notion", "internal-integration-secret", "integration_secret"),
])
def test_a_slack_hubspot_or_notion_token_still_reads_as_saved(saved, engine, method, field):
    """Their hosted servers don't take these tokens, so the agent's cells keep using them as before."""
    saved.save(engine, "main", {"_method": method, field: "saved-token"}, secure_keys=[field])
    vault = FactoryConnectionsVault(source=saved)
    assert vault.read_record(engine, "main") == saved.read_record(engine, "main")
    assert vault.load(engine, "main") == saved.load(engine, "main")
    assert vault.env_for(engine, "main") == saved.env_for(engine, "main")
    assert "saved-token" in vault.env_for(engine, "main").values()


def test_a_browser_sign_ins_plain_fields_stay_readable_while_its_token_is_withheld_and_scrubbed(saved):
    vault = FactoryConnectionsVault(source=saved)
    # The saved list stands, so auth_type and token_type are no secrets here either.
    assert vault.read_record("github", "oauth")["secure_keys"] == ["access_token", "refresh_token"]
    env = vault.env_for("github", "oauth")
    assert OAUTH_TOKEN not in env.values()
    assert (env["DS_GITHUB_OAUTH__AUTH_TYPE"], env["DS_GITHUB_OAUTH__TOKEN_TYPE"]) == ("oauth", "bearer")
    try:
        restore_namespaced_env(vault)
        scrubbed = scrub_credentials(f"Send it as a bearer token after the oauth sign-in: {OAUTH_TOKEN}")
    finally:
        clear_ds_env()
    assert scrubbed == "Send it as a bearer token after the oauth sign-in: [DS_GITHUB_OAUTH__ACCESS_TOKEN]"


@pytest.mark.parametrize(("secure_keys", "expected"), [
    # A saved list gains the moved token and the field it came from.
    ([], ["access_token", "personal_access_token"]),
    (["personal_access_token"], ["personal_access_token", "access_token"]),
    # A record with no list keeps anton's name heuristic, which counts both secret.
    (None, None),
], ids=["empty-list", "listed", "legacy"])
def test_a_credential_under_another_field_is_withheld_and_scrubbed(tmp_path, secure_keys, expected):
    source = LocalDataVault(tmp_path / "vault")
    source.save("github", "pat", {"personal_access_token": CLASSIC_PAT, "_method": "fine-grained-pat"},
                secure_keys=secure_keys)
    vault = FactoryConnectionsVault(source=source)
    record = vault.read_record("github", "pat")
    assert record["secure_keys"] == expected
    assert record["fields"]["access_token"] == CLASSIC_PAT
    assert CLASSIC_PAT not in vault.env_for("github", "pat").values()
    try:
        restore_namespaced_env(vault)
        scrubbed = scrub_credentials(f"the server said: bad token {CLASSIC_PAT}")
    finally:
        clear_ds_env()
    assert CLASSIC_PAT not in scrubbed


@pytest.mark.parametrize("flat", [False, True], ids=["namespaced", "flat"])
def test_a_hosted_connections_secrets_stay_out_of_every_environment(saved, monkeypatch, flat):
    vault = FactoryConnectionsVault(source=saved)
    for engine, name in (("github", "classic"), ("github", "oauth"), ("linear", "key")):
        env = vault.env_for(engine, name, flat=flat)
        assert env and not set(env.values()) & set(TOKENS)
        assert set(env) < set(saved.env_for(engine, name, flat=flat))
    for name in [name for name in os.environ if name.startswith("DS_")]:
        monkeypatch.delenv(name)
    injected = vault.inject_env("github", "classic", flat=flat)
    for name in injected:
        monkeypatch.setenv(name, os.environ[name])
    assert injected == list(vault.env_for("github", "classic", flat=flat))
    assert CLASSIC_PAT not in os.environ.values()


@pytest.mark.parametrize(("base_url", "hidden"), [
    (None, False),
    ("https://github.com", False),
    ("https://GitHub.com/", False),
    ("https://github.acme.example", True),
    ("http://github.com", True),
    ("https://github.com.acme.example", True),
])
def test_only_a_github_com_connection_reads_as_hosted_and_an_enterprise_one_is_left_out(tmp_path, base_url, hidden):
    source = LocalDataVault(tmp_path / "vault")
    fields = {"access_token": CLASSIC_PAT, "_method": "classic-pat"}
    if base_url is not None:
        fields["base_url"] = base_url
    source.save("github", "main", fields, secure_keys=["access_token"])
    vault = FactoryConnectionsVault(source=source)
    assert (vault.read_record("github", "main") is None) is hidden
    assert (vault.load("github", "main") is None) is hidden
    assert (vault.env_for("github", "main") is None) is hidden
    assert (vault.list_connections() == []) is hidden
    assert vault.enterprise_connections() == (["main"] if hidden else [])


def test_the_connecting_view_still_reads_through_the_factory_vault_and_saves_to_the_source(saved):
    vault = FactoryConnectionsVault(source=FilteredDataVault(source=saved, hidden=frozenset()))
    connecting = vault.for_connecting()
    assert isinstance(connecting, FactoryConnectionsVault)
    assert connecting.read_record("github", "enterprise") is None
    assert connecting.load("linear", "key")["access_token"] == LINEAR_KEY
    connecting.save("github", "new", {"access_token": "ghp_new", "_method": "classic-pat"}, secure_keys=["access_token"])
    assert saved.read_record("github", "new")["fields"]["_method"] == "classic-pat"

