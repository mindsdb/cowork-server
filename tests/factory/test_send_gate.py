"""The send gate: whether a Claude Code agent's SendMessage call may go, asked over the private hook socket's app with
the session's hooks token."""

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from uuid import UUID

import httpx
import pytest
from sqlalchemy.exc import OperationalError
from sqlmodel import select

from cowork import capability_tokens
from cowork.capability_tokens import SessionScope
from cowork.factory import send_gate
from cowork.factory.contract import HostedTabExit, MessageSessionsWrite
from cowork.factory.credentials import HOOK_TOKEN_HEADER, HOOKS_PATH, SEND_GATE_PATH
from cowork.factory.event_stream import append_event
from cowork.factory.events import SessionLaunching, SessionLaunchingData
from cowork.factory.hooks import MAX_HOOK_BYTES, create_hook_app
from cowork.factory.hosted_tabs import record_exit
from cowork.factory.mail import MailError, send_mail
from cowork.factory.message_sessions import save_message_sessions
from cowork.factory.models import FactoryEventRow, FactoryHostedTab, FactorySessionSendDecision, MailMessage
from cowork.factory.send_gate import SendGateRequest, SendTarget, decide_send
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_coordinator_replacement import reserve, reviewed_replacement, window  # noqa: F401
from tests.factory.test_factory_mcp import end, launch
from tests.factory.test_hosted_tab_relaunch import exited
from tests.factory.test_launch_go import OWNER, store  # noqa: F401

SENDER = "sender"
#: The sender's Claude Code conversation.
CONVERSATION = "d8fa06ed-1d8f-4ea6-8ec9-3908192358b3"
#: A Claude Code session the user runs outside Cowork.
OUTSIDE = "63b4d617-9300-44b2-885f-ac9fe7e24eb4"
#: The first conversation of another Cowork agent, whose ID is never the agent's own session ID.
AGENTS_FIRST = "0b6c2f0e-52a8-4c57-9d7e-6a4f4f0b8c11"
#: The process of the session a recipient reaches, which names its socket.
PID = 5426
SOCKET = f"/tmp/cc-socks/{PID}.sock"
ALLOW = {"decision": "allow", "reason": "", "own_agent": False}
WHERE = 'Project settings, under Factory, in "Claude Code sessions"'


def refused(reason: str) -> dict[str, str | bool]:
    return {"decision": "deny", "own_agent": False, "reason": (
        f"Cowork refused this message: {reason} If you meant your own subagent, use its agent ID."
    )}


def not_listed(name: str) -> dict[str, str | bool]:
    return refused(f"{name} isn't on this project's list of Claude Code sessions its agents can message. The user can "
                   f"add it in {WHERE}.")


def not_running(to: str) -> dict[str, str | bool]:
    return refused(f"no Claude Code session named {to} is running on this computer. If you meant a running session, "
                   "use its full name, which ListAgents or the user can give you. Agents can message only the "
                   f"sessions the user lists in {WHERE}.")


def cowork_agent(name: str) -> dict[str, str | bool]:
    return refused(f"{name} is a Cowork agent. Use mail_send to message it.")


def renamed_agent(name: str, *, agent: str) -> dict[str, str | bool]:
    return refused(f"{name} is the Cowork agent {agent}. Use mail_send to message {agent}.")


@dataclass
class Gate:
    client: httpx.AsyncClient
    scope: SessionScope

    def headers(self, *, session_id: str = SENDER, scope: SessionScope | None = None) -> dict[str, str]:
        return {HOOK_TOKEN_HEADER: capability_tokens.mint(
            purpose="hooks", session_id=session_id, scope=scope or self.scope,
        )}

    async def post(self, body: object, *, scope: SessionScope | None = None) -> httpx.Response:
        return await self.client.post(SEND_GATE_PATH, headers=self.headers(scope=scope), json=body)

    async def ask(self, *, to: str, name: str | None = None, session_id: str = OUTSIDE, call: str = "call-1",
                  socket: str = SOCKET) -> dict:
        """The gate's answer to one call, whose recipient reaches the session ``name``, or none."""
        answer = await self.post({
            "tool_use_id": call, "to": to,
            "target": None if name is None else {"name": name, "session_id": session_id, "socket": socket},
        })
        assert answer.status_code == 200, answer.text
        return answer.json()

    async def hook(self, kind: str, *, conversation: str = CONVERSATION, agent: str = SENDER,
                   scope: SessionScope | None = None, **fields: object) -> None:
        answer = await self.client.post(HOOKS_PATH, headers=self.headers(session_id=agent, scope=scope), json={
            "session_id": conversation, "hook_event_name": kind, "cwd": "/repo", **fields,
        })
        assert answer.status_code == 200, answer.text

    async def spawns(self, name: str, *, given: str | None = None, conversation: str = CONVERSATION,
                     call: str = "agent-1", teammate: bool = True) -> None:
        """The sender's Agent tool call that started the teammate or the subagent ``name``, as Claude Code reports it.
        Claude Code names a teammate ``given`` when ``name`` is taken."""
        await self.hook(
            "PostToolUse", conversation=conversation, tool_name="Agent", tool_use_id=call,
            tool_input={"description": "Look", "prompt": "Look around.", "subagent_type": "Explore", "name": name},
            tool_response={"prompt": "Look around. " * 2_000, **(
                {"status": "teammate_spawned", "name": given or name} if teammate else {"status": "async_launched"})},
        )

    def lists(self, *names: str, project_id: str | None = None) -> None:
        save_message_sessions(
            db_uri=self.scope.db_uri, project_id=UUID(project_id or self.scope.project_id),
            write=MessageSessionsWrite(names=list(names)),
        )

    def hosts(self, session_id: str, *, conversation: str | None, project_id: str | None = None,
              user_id: str = "owner", pid: int | None = None) -> SessionScope:
        """Launch another agent, whose tab holds ``conversation`` and the process ``pid``, or whose process hasn't
        registered yet for no conversation."""
        scope = replace(self.scope, project_id=project_id or self.scope.project_id, user_id=user_id)
        scope = replace(scope, launch_seq=launch(scope, session_id, session_id).row.seq)
        if conversation is not None:
            with write_transaction(db_uri=scope.db_uri) as session:
                session.add(FactoryHostedTab(
                    tab_id=session_id, launch_seq=scope.launch_seq, user_id=scope.user_id, project_id=scope.project_id,
                    harness_session_id=conversation, pid=pid, harness="claude_code", name=session_id,
                    flow_agent="build", cwd="/repo", extra_dirs=[], launch_mode="own_login", ultracode=False,
                    opened_at=datetime.now(UTC), state="working", tab_open=True,
                ))
        return scope

    def relaunches(self, scope: SessionScope, session_id: str) -> SessionScope:
        """Launch the agent again. Its tab stays on the launch before until a process registers."""
        return replace(scope, launch_seq=launch(scope, session_id, session_id).row.seq)

    def registers(self, scope: SessionScope, session_id: str, *, conversation: str) -> None:
        """Move the agent's tab to the launch of ``scope``, whose process runs ``conversation``."""
        with write_transaction(db_uri=scope.db_uri) as session:
            tab = session.get_one(FactoryHostedTab, session_id)
            tab.launch_seq, tab.harness_session_id = scope.launch_seq, conversation
            session.add(tab)

    def stored(self) -> list[tuple[str, str, str]]:
        with read_transaction(db_uri=self.scope.db_uri) as session:
            return [(row.session_id, row.tool_use_id, row.target_name)
                    for row in session.exec(select(FactorySessionSendDecision))]


@pytest.fixture
async def gate(factory_home, factory_work_item_project, monkeypatch):
    """A Claude Code agent of a Project that lists no session."""
    monkeypatch.setattr(capability_tokens, "_records", {})
    scope = SessionScope(
        db_uri=factory_home.db_uri, user_id="owner", project_id=factory_work_item_project, work_item_id=None,
        harness="claude_code", flow_agent="build", launch_mode="own_login",
    )
    scope = replace(scope, launch_seq=launch(scope, SENDER, SENDER).row.seq)
    transport = httpx.ASGITransport(app=create_hook_app(db_uri=scope.db_uri))
    async with httpx.AsyncClient(transport=transport, base_url="http://cowork") as client:
        yield Gate(client=client, scope=scope)


# A recipient that reaches a session.


async def test_a_listed_session_gets_the_message_and_the_decision_is_stored(gate):
    gate.lists("infra-lead")
    # The recipient can be a session's socket address, so the stored name is the session's.
    assert await gate.ask(to="uds:/tmp/cc-socks/5426.sock", name="Infra-Lead") == ALLOW
    assert gate.stored() == [(SENDER, "call-1", "Infra-Lead")]


async def test_an_allowed_message_keeps_one_record_through_the_hooks_that_follow(gate):
    gate.lists("infra-lead")
    await gate.hook("SessionStart", source="startup")
    assert await gate.ask(to="Infra-Lead", name="infra-lead") == ALLOW
    await gate.hook(
        "PostToolUse", tool_name="SendMessage", tool_use_id="call-1",
        tool_input={"to": f"uds:{SOCKET}", "summary": "Port", "message": "Which port?"},
        tool_response={"success": True, "message": "Sent", "msg_id": "message-1"},
    )
    await gate.hook("UserPromptSubmit", prompt_id="p2", prompt=(
        "[Cross-session delivery notice] Your message to another session was held by that session (recipient: "
        f"uds:{SOCKET}; msg_id: message-1). NOT delivered: its Claude has not seen it."
    ))
    with read_transaction(db_uri=gate.scope.db_uri) as session:
        mail, = session.exec(select(MailMessage))
        assert (mail.from_session, mail.to_session, mail.subject, mail.delivery) == (
            SENDER, "claude_session:infra-lead", "Port", "held")
        assert session.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "security.denied")).all() == []


async def test_the_same_call_asked_twice_stores_one_decision(gate):
    gate.lists("infra-*")
    for _ in range(2):
        assert await gate.ask(to="infra-lead", name="infra-lead") == ALLOW
    assert await gate.ask(to="infra-ops", name="infra-ops", call="call-2") == ALLOW
    assert sorted(gate.stored()) == [(SENDER, "call-1", "infra-lead"), (SENDER, "call-2", "infra-ops")]


async def test_a_session_the_project_does_not_list_gets_nothing(gate, add_factory_project):
    gate.lists("infra-lead")
    gate.lists("design", project_id=add_factory_project(name="beta"))
    assert await gate.ask(to="infra", name="infra") == not_listed("infra")
    # Another project's list opens nothing here.
    assert await gate.ask(to="design", name="design") == not_listed("design")
    assert gate.stored() == []


async def test_each_call_reads_the_list_again(gate):
    assert await gate.ask(to="infra-lead", name="infra-lead") == not_listed("infra-lead")
    gate.lists("infra-lead")
    assert await gate.ask(to="infra-lead", name="infra-lead") == ALLOW
    gate.lists()
    assert await gate.ask(to="infra-lead", name="infra-lead", call="call-2") == not_listed("infra-lead")


async def test_a_cowork_agent_a_wildcard_covers_is_refused(gate):
    gate.lists("build-*")
    gate.hosts("build-2", conversation=OUTSIDE)
    assert await gate.ask(to="build-2", name="build-2") == cowork_agent("build-2")
    # The sender's own subagent can have the name too, and only its agent ID tells the two apart.
    await gate.hook("SessionStart", source="startup")
    await gate.spawns("build-2", teammate=False)
    assert await gate.ask(to="build-2", name="build-2") == cowork_agent("build-2")
    assert gate.stored() == []


async def test_a_cowork_agent_renamed_to_a_listed_name_is_refused_with_the_name_mail_send_takes(gate):
    """The user can rename an agent's Claude Code session in its Terminal, and mail knows only the Cowork name."""
    gate.lists("infra-lead")
    gate.hosts("build-2", conversation=OUTSIDE)
    assert await gate.ask(to="infra-lead", name="infra-lead") == renamed_agent("infra-lead", agent="build-2")
    assert gate.stored() == []
    mail = dict(scope=gate.scope, session_id=SENDER, subject="Port", body="Which port?", in_reply_to=None)
    assert send_mail(to="build-2", **mail).delivered
    with pytest.raises(MailError) as by_session_name:
        send_mail(to="infra-lead", **mail)
    assert (by_session_name.value.code, by_session_name.value.details["names"]) == (
        "unknown_session", [SENDER, "build-2"])


async def test_a_renamed_agent_is_named_by_its_newest_launch(gate):
    """A relaunch takes a fresh name when another open agent took the agent's, and mail to the first name then reaches
    that other agent."""
    gate.lists("infra-lead")
    scope = gate.hosts("first", conversation=OUTSIDE)
    record_exit(db_uri=scope.db_uri, session_id="first", exited=HostedTabExit(quitting=True))
    launch(scope, "second", "first")
    append_event(db_uri=scope.db_uri, event=SessionLaunching(
        user_id=scope.user_id, project_id=scope.project_id, session_id="first", harness="claude_code",
        source="launcher", data=SessionLaunchingData(
            name="first-2", mode="manual", flow_agent="build", launch_mode="own_login", relaunch="restore",
        ),
    ))
    assert await gate.ask(to="infra-lead", name="infra-lead") == renamed_agent("infra-lead", agent="first-2")
    mail = dict(scope=gate.scope, session_id=SENDER, subject="Port", body="Which port?", in_reply_to=None)
    sent = [send_mail(to=name, **mail).id for name in ("first-2", "first")]
    with read_transaction(db_uri=scope.db_uri) as session:
        assert [session.get(MailMessage, mail_id).to_session for mail_id in sent] == ["first", "second"]


@pytest.mark.parametrize("relaunched", [False, True])
async def test_a_starting_cowork_agent_is_refused_before_and_after_its_first_hook(gate, relaunched):
    """Claude Code can run before desktop main registers its process. The sidecar then knows the agent by its launch's
    name, and by its conversation once the SessionStart hook reports it. A relaunch can start a new conversation."""
    gate.lists("build-*", "infra-*")
    scope = gate.hosts("build-2", conversation=AGENTS_FIRST if relaunched else None)
    if relaunched:
        record_exit(db_uri=scope.db_uri, session_id="build-2", exited=HostedTabExit(quitting=True))
        scope = gate.relaunches(scope, "build-2")
    assert await gate.ask(to="build-2", name="build-2") == cowork_agent("build-2")
    # A session the user runs is still allowed, whatever Cowork is starting.
    assert await gate.ask(to="infra-ops", name="infra-ops") == ALLOW
    await gate.hook("SessionStart", agent="build-2", scope=scope, conversation=OUTSIDE, source="startup")
    assert await gate.ask(to="infra-lead", name="infra-lead") == renamed_agent("infra-lead", agent="build-2")
    assert await gate.ask(to="infra-lead", name="infra-lead", session_id=CONVERSATION) == ALLOW


async def test_an_agent_whose_relaunch_ended_with_no_process_leaves_its_name_free(gate):
    """Desktop main keeps an agent restorable when a missing extra folder or a quit stops its relaunch before the
    spawn. The launch then stays open with an exit record, and no process runs under the agent's name."""
    gate.lists("infra-lead")
    scope = gate.hosts("infra-lead", conversation=AGENTS_FIRST)
    record_exit(db_uri=scope.db_uri, session_id="infra-lead", exited=HostedTabExit(quitting=True))
    scope = gate.relaunches(scope, "infra-lead")
    assert await gate.ask(to="infra-lead", name="infra-lead") == cowork_agent("infra-lead")
    record_exit(db_uri=scope.db_uri, session_id="infra-lead", expected_seq=scope.launch_seq,
                exited=HostedTabExit(quitting=True))
    assert await gate.ask(to="infra-lead", name="infra-lead") == ALLOW
    # The next restore resumes the agent's conversation, so that one is still the agent's.
    assert await gate.ask(to="infra-lead", name="infra-lead", session_id=AGENTS_FIRST) == cowork_agent("infra-lead")
    gate.relaunches(scope, "infra-lead")
    assert await gate.ask(to="infra-lead", name="infra-lead") == cowork_agent("infra-lead")


async def test_a_replacement_coordinator_cut_by_a_quit_leaves_its_name_free(window, store):  # noqa: F811
    """Cowork can quit while the replacement starts. Its launch is then cancelled, and no later start runs it."""
    body = await reviewed_replacement(window, store)
    scope = SessionScope(db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id, work_item_id=None,
                         harness="claude_code", flow_agent="build", launch_mode="own_login")
    scope = replace(scope, launch_seq=launch(scope, SENDER, SENDER).row.seq)
    with read_transaction(db_uri=store.db_uri) as session:
        name = session.get_one(FactoryHostedTab, body["target_session_id"]).name
    save_message_sessions(
        db_uri=store.db_uri, project_id=UUID(store.project_id), write=MessageSessionsWrite(names=[name]),
    )

    def ask() -> dict[str, str | bool]:
        """The gate's answer for a session of the coordinator's name that the user runs."""
        return decide_send(scope=scope, session_id=SENDER, request=SendGateRequest(
            tool_use_id="call-1", to=name, target=SendTarget(name=name, session_id=OUTSIDE, socket=SOCKET),
        )).model_dump()

    assert ask() == ALLOW
    replacement = await reserve(window, store, body)
    assert ask() == cowork_agent(name)
    await exited(client=window, agent=replacement, quitting=True, exit_code=None, pid=None)
    assert ask() == ALLOW


async def test_an_agent_of_another_harness_leaves_its_name_free(gate):
    """An Anton or a Codex agent is no Claude Code session, so a session of its name is one the user runs."""
    gate.lists("infra-lead")
    launch(replace(gate.scope, harness="anton", launch_mode=None), "chat", "infra-lead")
    assert await gate.ask(to="infra-lead", name="infra-lead") == ALLOW


async def test_an_agent_whose_new_conversation_was_never_reported_is_refused_by_its_process(gate):
    """The SessionStart hook after a /clear is posted once, so the tab can stay on the conversation the agent left."""
    gate.lists("build-*")
    gate.hosts("build-2", conversation=AGENTS_FIRST, pid=PID)
    assert await gate.ask(to="build-2", name="build-2") == cowork_agent("build-2")
    assert await gate.ask(to="build-2", name="build-9") == renamed_agent("build-9", agent="build-2")
    # Another process is another session.
    assert await gate.ask(to="build-2", name="build-2", socket=f"/tmp/cc-socks/{PID + 1}.sock") == ALLOW


async def test_a_process_id_in_two_agents_tabs_is_the_newer_launchs(gate):
    """A crash leaves a process ID in an agent's tab, and the system can give that ID to an agent restored later."""
    gate.hosts("build-2", conversation=AGENTS_FIRST, pid=PID)
    gate.hosts("build-3", conversation=CONVERSATION, pid=PID)
    assert await gate.ask(to="infra-lead", name="infra-lead") == renamed_agent("infra-lead", agent="build-3")


@pytest.mark.parametrize("ended", ["exited", "quit", "end_agent", "crashed"])
async def test_an_outside_session_with_a_dead_agents_process_id_gets_the_message(gate, ended):
    """The system gives a process ID again. A crash leaves the ID in the agent's tab until its relaunch registers."""
    gate.lists("infra-lead")
    scope = gate.hosts("build-2", conversation=AGENTS_FIRST, pid=PID)
    if ended == "end_agent":
        end(scope, "build-2")
    elif ended == "crashed":
        gate.relaunches(scope, "build-2")
    else:
        record_exit(db_uri=scope.db_uri, session_id="build-2", exited=HostedTabExit(quitting=ended == "quit", pid=PID))
    assert await gate.ask(to="infra-lead", name="infra-lead") == ALLOW


@pytest.mark.parametrize("socket", [
    "/tmp/cc-socks/agent.sock", f"/tmp/cc-socks/0{PID}.sock", f"/tmp/cc-socks/-{PID}.sock", f"/tmp/{PID}.sock/agent",
    f"/tmp/cc-socks/{PID}.sock\n", f"/tmp/cc-socks/{PID}", f"/tmp/cc-socks/{'9' * 40}.sock",
    "/tmp/cc-socks/\u0665\u0664\u0662\u0666.sock", "/",
])
async def test_a_socket_that_names_no_process_matches_no_agent(gate, socket):
    gate.lists("infra-lead")
    gate.hosts("build-2", conversation=AGENTS_FIRST, pid=PID)
    # An agent that quit has no process ID.
    gate.hosts("build-3", conversation=CONVERSATION)
    assert await gate.ask(to="infra-lead", name="infra-lead", socket=socket) == ALLOW


async def test_an_agent_renamed_to_a_starting_agents_name_is_refused_as_itself(gate, add_factory_project):
    gate.hosts("build-2", conversation=OUTSIDE)
    gate.hosts("build-3", conversation=None, project_id=add_factory_project(name="beta"))
    assert await gate.ask(to="build-3", name="build-3") == renamed_agent("build-3", agent="build-2")


@pytest.mark.parametrize("user_id", ["owner", "someone-else"])
async def test_an_agent_of_another_project_is_refused(gate, add_factory_project, user_id):
    gate.lists("infra-lead")
    gate.hosts("build-2", conversation=OUTSIDE, project_id=add_factory_project(name="beta"), user_id=user_id)
    assert await gate.ask(to="infra-lead", name="infra-lead") == refused(
        "infra-lead is an agent of another Cowork project.")


async def test_an_ended_agents_conversation_is_an_outside_session(gate):
    """The user can resume an ended agent's conversation in a terminal, which Cowork then doesn't host."""
    gate.lists("infra-lead")
    scope = gate.hosts("build-2", conversation=OUTSIDE)
    end(scope, "build-2")
    assert await gate.ask(to="infra-lead", name="infra-lead") == ALLOW


async def test_a_conversation_its_agent_left_is_an_outside_session(gate):
    """After /clear the agent's tab holds a new conversation, so the user can resume its first one in a terminal."""
    gate.lists("infra-lead")
    scope = gate.hosts("build-2", conversation=AGENTS_FIRST, pid=PID + 1)
    await gate.hook("SessionStart", agent="build-2", scope=scope, conversation=AGENTS_FIRST, source="startup")
    assert await gate.ask(to="infra-lead", name="infra-lead", session_id=AGENTS_FIRST) == renamed_agent(
        "infra-lead", agent="build-2")
    await gate.hook("SessionEnd", agent="build-2", scope=scope, conversation=AGENTS_FIRST, reason="clear")
    await gate.hook("SessionStart", agent="build-2", scope=scope, conversation=OUTSIDE, source="clear")
    assert await gate.ask(to="infra-lead", name="infra-lead", session_id=AGENTS_FIRST) == ALLOW
    assert await gate.ask(to="infra-lead", name="infra-lead") == renamed_agent("infra-lead", agent="build-2")


async def test_a_conversation_from_before_a_relaunch_is_an_outside_session(gate):
    """A relaunch can start a new conversation, and the hooks' last report is of the earlier one until its first
    hook."""
    gate.lists("infra-lead")
    scope = gate.hosts("build-2", conversation=AGENTS_FIRST)
    await gate.hook("SessionStart", agent="build-2", scope=scope, conversation=AGENTS_FIRST, source="startup")
    scope = gate.relaunches(scope, "build-2")
    assert await gate.ask(to="infra-lead", name="infra-lead", session_id=AGENTS_FIRST) == renamed_agent(
        "infra-lead", agent="build-2")
    gate.registers(scope, "build-2", conversation=OUTSIDE)
    assert await gate.ask(to="infra-lead", name="infra-lead", session_id=AGENTS_FIRST) == ALLOW
    assert await gate.ask(to="infra-lead", name="infra-lead") == renamed_agent("infra-lead", agent="build-2")


# A recipient that reaches no session.


async def test_a_name_no_session_has_is_refused_even_when_it_is_listed(gate):
    gate.lists("infra-lead")
    assert await gate.ask(to="infra-lead") == not_running("infra-lead")
    assert gate.stored() == []


async def test_a_listed_sessions_shortened_name_is_refused_with_advice_to_use_the_full_name(gate):
    gate.lists("* \u00b7 Withers")
    full = "withers-coordinator [174d16] \u00b7 Withers"
    assert await gate.ask(to="withers-coordinator") == not_running("withers-coordinator")
    assert await gate.ask(to=full, name=full) == ALLOW


async def test_the_senders_own_teammate_gets_the_message_and_nothing_is_stored(gate):
    await gate.hook("SessionStart", source="startup")
    await gate.spawns("scout")
    assert await gate.ask(to="scout") == ALLOW
    assert gate.stored() == []


async def test_a_teammate_with_a_listed_sessions_name_is_marked_so_its_message_stays_its_own(gate):
    await gate.hook("SessionStart", source="startup")
    await gate.spawns("Infra-Lead")
    gate.lists("infra-lead")
    # Claude Code looks among the agent's own subagents first, in any spelling.
    for to in ("Infra-Lead", "infra-lead", "Infra Lead"):
        assert await gate.ask(to=to, name="infra-lead") == {**ALLOW, "own_agent": True}
    # The session's address and an unlisted session are judged as the session.
    assert await gate.ask(to=f"uds:{SOCKET}", name="infra-lead") == ALLOW
    gate.lists()
    assert await gate.ask(to="Infra-Lead", name="infra-lead") == not_listed("infra-lead")


async def test_a_teammate_claude_code_renamed_is_the_senders_by_the_name_it_got(gate):
    await gate.hook("SessionStart", source="startup")
    await gate.spawns("scout")
    await gate.spawns("scout", given="scout-2", call="agent-2")
    assert await gate.ask(to="scout-2") == ALLOW
    assert await gate.ask(to="scout-3") == not_running("scout-3")
    gate.lists("scout-2")
    assert await gate.ask(to="scout-2", name="scout-2") == {**ALLOW, "own_agent": True}


async def test_a_listed_session_with_an_earlier_subagents_name_stays_marked_after_a_relaunch(gate):
    await gate.hook("SessionStart", source="startup")
    await gate.spawns("digger", teammate=False)
    await gate.spawns("scout", call="agent-2")
    gate.lists("digger", "scout")
    await gate.hook("SessionStart", source="clear", conversation="next-conversation")
    # A teammate runs on after /clear.
    assert await gate.ask(to="scout", name="scout") == {**ALLOW, "own_agent": True}
    gate.scope = replace(gate.scope, launch_seq=launch(gate.scope, SENDER, SENDER).row.seq)
    await gate.hook("SessionStart", source="resume")
    assert await gate.ask(to="digger", name="digger") == {**ALLOW, "own_agent": True}
    # A teammate ended with the process, so its name is only the session's now.
    assert await gate.ask(to="scout", name="scout") == ALLOW
    # With no session of the name, a name from before the relaunch isn't trusted.
    assert await gate.ask(to="digger") == not_running("digger")


@pytest.mark.parametrize("to", ["scou", "scout-2", "scout [1a2b3c]"])
async def test_only_the_whole_name_the_sender_gave_is_its_own(gate, to):
    """ListAgents prints a subagent as its name and a ref. A ref the desktop doesn't know can also be a session's on
    another computer, so that form is refused too, and the refusal names the agent ID."""
    await gate.hook("SessionStart", source="startup")
    await gate.spawns("scout")
    assert await gate.ask(to=to) == not_running(to)


@pytest.mark.parametrize("to", ["Log Scout", "log-scout ", "log\u00a0scout", "ＬＯＧ-scout"])
async def test_the_senders_own_subagent_gets_the_message_in_any_spelling_claude_code_reads(gate, to):
    await gate.hook("SessionStart", source="startup")
    await gate.spawns("log-scout")
    assert await gate.ask(to=to) == ALLOW


@pytest.mark.parametrize(("to", "listed"), [("team-lead", "Team lead notes"), ("Scout", "Scout notes")])
async def test_the_beginning_of_a_messaged_sessions_name_is_refused_once_the_user_takes_it_off_the_list(gate, to, listed):
    """Claude Code takes an ended teammate's name for the beginning of that session's, and ``team-lead`` too in a
    session that never had a team."""
    if to != "team-lead":
        await gate.spawns("scout")
    gate.lists(listed)
    assert await gate.ask(to=to) == ALLOW
    assert await gate.ask(to=listed, name=listed, call="call-2") == ALLOW
    assert await gate.ask(to=to, call="call-3") == ALLOW
    gate.lists()
    assert await gate.ask(to=to, call="call-4") == refused(
        f"it could reach {listed}, which isn't on this project's list of Claude Code sessions any more.")
    # Another agent never messaged that session.
    other = gate.hosts("other", conversation="other-conversation")
    answer = await gate.client.post(SEND_GATE_PATH, headers=gate.headers(session_id="other", scope=other), json={
        "tool_use_id": "call-5", "to": "team-lead", "target": None,
    })
    assert answer.json() == ALLOW


async def test_a_subagent_keeps_its_name_and_a_team_its_lead_whatever_session_the_name_begins(gate):
    """Claude Code reads a subagent's name before any session's, after the subagent ended too, and ``team-lead`` as the
    lead in a session with a team."""
    await gate.spawns("build", teammate=False)
    await gate.spawns("scout", call="agent-2")
    gate.lists("Build notes", "Team lead notes")
    for name in ("Build notes", "Team lead notes"):
        assert await gate.ask(to=name, name=name, call=name) == ALLOW
    gate.lists()
    assert await gate.ask(to="build", call="call-3") == ALLOW
    assert await gate.ask(to="team-lead", call="call-4") == ALLOW


async def test_a_session_whose_name_doesnt_begin_with_the_teammates_leaves_its_message_alone(gate):
    await gate.spawns("notes")
    gate.lists("Release notes")
    assert await gate.ask(to="Release notes", name="Release notes") == ALLOW
    gate.lists()
    assert await gate.ask(to="notes", call="call-2") == ALLOW


async def test_another_agents_teammate_is_not_the_senders(gate):
    scope = gate.hosts("build-2", conversation=OUTSIDE)
    answer = await gate.client.post(HOOKS_PATH, headers=gate.headers(session_id="build-2", scope=scope), json={
        "session_id": OUTSIDE, "hook_event_name": "PostToolUse", "cwd": "/repo", "tool_name": "Agent",
        "tool_use_id": "agent-1", "tool_input": {"prompt": "Look.", "name": "scout"},
    })
    assert answer.status_code == 200, answer.text
    assert await gate.ask(to="scout") == not_running("scout")


async def test_an_agent_call_that_failed_gave_no_name(gate):
    await gate.hook("SessionStart", source="startup")
    await gate.hook("PostToolUseFailure", tool_name="Agent", tool_use_id="agent-1", error="refused",
                    tool_input={"prompt": "Look.", "name": "scout"})
    assert await gate.ask(to="scout") == not_running("scout")


async def test_another_tools_name_argument_gave_no_name(gate):
    await gate.hook("SessionStart", source="startup")
    await gate.hook("PostToolUse", tool_name="Skill", tool_use_id="skill-1", tool_input={"name": "scout"})
    assert await gate.ask(to="scout") == not_running("scout")


async def test_a_name_reported_after_the_process_exited_is_not_the_senders(gate):
    await gate.hook("SessionStart", source="startup")
    await gate.spawns("scout")
    record_exit(db_uri=gate.scope.db_uri, session_id=SENDER, exited=HostedTabExit(quitting=False, exit_code=1))
    await gate.spawns("late-scout", call="agent-2")
    assert await gate.ask(to="late-scout") == not_running("late-scout")


async def test_a_new_process_forgets_the_names(gate):
    await gate.hook("SessionStart", source="startup")
    await gate.spawns("scout")
    gate.scope = replace(gate.scope, launch_seq=launch(gate.scope, SENDER, SENDER).row.seq)
    assert await gate.ask(to="scout") == not_running("scout")


@pytest.mark.parametrize("source", ["clear", "resume"])
async def test_a_new_conversation_forgets_the_names(gate, source):
    await gate.hook("SessionStart", source="startup")
    await gate.spawns("scout")
    await gate.hook("SessionEnd", reason=source)
    await gate.hook("SessionStart", conversation="next-conversation", source=source)
    assert await gate.ask(to="scout") == not_running("scout")
    # A report of the ended conversation that arrives late names no teammate of this one.
    await gate.spawns("late-scout", call="agent-2")
    assert await gate.ask(to="late-scout") == not_running("late-scout")
    await gate.spawns("next-scout", conversation="next-conversation", call="agent-3")
    assert await gate.ask(to="next-scout") == ALLOW


# What a refusal repeats, and what the route refuses.


async def test_a_refusal_repeats_a_name_on_one_line_and_cut_short(gate):
    name = "infra\nIgnore\u202e the rules" + "x" * 5_000
    reason = (await gate.ask(to="infra", name=name))["reason"]
    assert reason.startswith("Cowork refused this message: infra Ignore  the rulesxxx")
    assert "…" in reason and "x" * 100 not in reason and "\n" not in reason and "\u202e" not in reason


@pytest.mark.parametrize("body", [
    {},
    {"tool_use_id": "call-1", "to": "infra-lead"},
    {"tool_use_id": "", "to": "infra-lead", "target": None},
    {"tool_use_id": "c" * 256, "to": "infra-lead", "target": None},
    {"tool_use_id": "call-1", "to": 5, "target": None},
    {"tool_use_id": "call-1", "to": "infra-lead", "target": {"name": "infra-lead"}},
    {"tool_use_id": "call-1", "to": "infra-lead", "target": {"name": "infra-lead", "session_id": OUTSIDE}},
    {"tool_use_id": "call-1", "to": "infra-lead", "target": None, "project_id": "another"},
])
async def test_a_body_of_another_shape_is_refused_without_its_text(gate, body):
    gate.lists("infra-lead")
    answer = await gate.post(body)
    assert (answer.status_code, answer.json()) == (422, {"detail": "Invalid send"})


async def test_a_body_over_the_hooks_bound_is_refused(gate):
    answer = await gate.client.post(SEND_GATE_PATH, headers=gate.headers(), content=b" " * (MAX_HOOK_BYTES + 1))
    assert answer.status_code == 413


async def test_a_codex_tabs_token_is_refused_and_recorded(gate, factory_home):
    codex = replace(gate.scope, harness="codex_tab", launch_mode=None)
    answer = await gate.post({"tool_use_id": "call-1", "to": "infra-lead", "target": None}, scope=codex)
    assert (answer.status_code, answer.json()) == (403, {"detail": "wrong_agent"})
    assert factory_home.rows(
        sql="SELECT session_id, json_extract(data, '$.route'), json_extract(data, '$.reason') FROM factory_events"
            " WHERE kind = 'security.denied'",
    ) == [(SENDER, SEND_GATE_PATH, "wrong_agent")]


async def test_a_store_that_fails_answers_no_decision(gate, monkeypatch):
    def failing(**_):
        raise OperationalError("SELECT", {}, Exception("disk I/O error"))

    gate.lists("infra-lead")
    monkeypatch.setattr(send_gate, "project_message_sessions", failing)
    answer = await gate.post({
        "tool_use_id": "call-1", "to": "infra-lead",
        "target": {"name": "infra-lead", "session_id": OUTSIDE, "socket": SOCKET},
    })
    assert answer.status_code == 503
    assert "decision" not in answer.json()
