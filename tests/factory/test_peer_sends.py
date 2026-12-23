"""An agent's messages to Claude Code sessions Cowork doesn't host, and those sessions' messages to the agent: what the
hooks store of each, by Claude Code 2.1.355's own recordings (``fixtures/claude_2_1_355``) and by hand."""

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import JsonValue
from sqlmodel import col, select

from cowork import capability_tokens
from cowork.common.structured_logging import make_formatter
from cowork.factory import prompt_origins
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.events import TurnEnded, TurnEndedData, TurnStarted, TurnStartedData
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.mail import MAIL_BODY_MAX_CHARS, MAIL_SUBJECT_MAX_CHARS
from cowork.factory.models import (
    FactoryEventRow, FactoryPromptSubmission, FactorySessionRow, FactorySessionSendDecision, FactoryTurnRecordRow,
    MailMessage,
)
from cowork.factory.peer_sends import SEND_NOT_CHECKED, _noticed_delivery, reads_as_peer_prompt
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.claude_hook_driver import hook_asks, launch
from tests.factory.test_claude_2_1_337_recordings import recorded

FIXTURES = Path(__file__).parent / "fixtures" / "claude_2_1_355"
SESSION = "sending-agent"
CONVERSATION = "5b0c1f1e-0a43-4f53-9a9d-5d1c4e0f2a77"
START = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=2)
SOCKET = "/tmp/cc-socks/5424.sock"
MSG_ID = "3abf7490-3072-45a5-bedd-058bd1e7843c"
PEER = '<cross-session-message from="uds:/tmp/cc-socks/5426.sock" from-name="probe-sd" from-mode="prompting">\nhi\n</cross-session-message>'
#: A message with no address to answer, in the attributes Claude Code 2.1.355's own parser allows without ``from``: one
#: a Claude Code Remote server relays, and one from the user's session on another computer.
RELAYED = '<cross-session-message from-session="session_01">\nhi\n</cross-session-message>'
ONE_WAY = '<cross-session-message from-name="laptop">\nhi\n</cross-session-message>'
HELD = (f"[Cross-session delivery notice] Your message to another session was held by that session (recipient: "
        f"uds:/tmp/cc-socks/5424.sock; msg_id: {MSG_ID}). NOT delivered: its Claude has not seen it. Another notice "
        "follows on release, denial or expiry.")


class Agent:
    """One launched Claude Code agent whose hooks the test stores."""

    def __init__(self, home):
        self.db_uri = home.db_uri
        self.launched = launch(db_uri=home.db_uri, session_id=SESSION, at=START, flow_agent="build", work_item_id="item",
                               harness_version="2.1.355", name="build-12")
        self.launched.spawn(cwd="/probe/work")

    def at(self, seconds: float) -> datetime:
        return START + timedelta(seconds=seconds)

    def hook(self, seconds: float, kind: str, **fields: JsonValue):
        return self.launched.send(received_at=self.at(seconds), fields={
            "session_id": CONVERSATION, "hook_event_name": kind, "cwd": "/probe/work", **fields,
        })

    def prompt(self, seconds: float, text: str, prompt_id: str):
        return self.hook(seconds, "UserPromptSubmit", prompt=text, prompt_id=prompt_id)

    def sends(self, seconds: float, *, call: str = "call-1", prompt_id: str = "p1", response: JsonValue = None,
              **fields: JsonValue):
        return self.hook(seconds, "PostToolUse", prompt_id=prompt_id, tool_use_id=call, **{
            "tool_name": "SendMessage", "tool_input": {"to": "probe-rx", "summary": "Ask for the port", "message": "Which port do you use?"},
            "tool_response": response or {"success": True, "message": "Sent", "msg_id": MSG_ID}, **fields,
        })

    def allows(self, *, call: str = "call-1", name: str = "probe-rx", socket: str = SOCKET) -> None:
        """What the send gate stores as it allows the call."""
        with write_transaction(db_uri=self.db_uri) as db:
            db.merge(FactorySessionSendDecision(session_id=SESSION, tool_use_id=call, target_name=name, target_socket=socket))

    def replays(self, run: str, *, allowed: str | None = None, retried: bool = False) -> None:
        """Send the recorded run's hooks, with every SendMessage call allowed to reach ``allowed``."""
        for number, hook in enumerate(recorded(run, FIXTURES)):
            if hook.event == "PreToolUse":
                # Cowork's launch registers no PreToolUse hook that the hook route stores.
                if allowed is not None and hook.body["tool_name"] == "SendMessage":
                    self.allows(call=hook.body["tool_use_id"], name=allowed)
                continue
            for _ in range(2 if retried and hook.event == "PostToolUse" else 1):
                self.launched.send(received_at=self.at(hook.t + number / 1000), fields=hook.body)

    def mail(self) -> list[MailMessage]:
        with read_transaction(db_uri=self.db_uri) as db:
            return list(db.exec(select(MailMessage).order_by(col(MailMessage.created_at))))

    def deliveries(self) -> list[str | None]:
        return [mail.delivery for mail in self.mail()]

    def events(self, *kinds: str) -> list[FactoryEventRow]:
        return [event for event in events_after(db_uri=self.db_uri, after=0) if event.kind in kinds]

    def turns(self) -> list[tuple[str, int, str | None]]:
        """Each turn start with its opener, each tool step and each end, with its turn's index."""
        return [(event.kind, event.data["turn_index"], event.data.get("opened_by"))
                for event in self.events("turn.started", "turn.ended")]

    def row(self) -> FactorySessionRow:
        with read_transaction(db_uri=self.db_uri) as db:
            return db.get(FactorySessionRow, SESSION)

    def state(self) -> str:
        return self.row().projection["state"]


@pytest.fixture
def home(factory_home, monkeypatch):
    monkeypatch.setattr(capability_tokens, "_records", {})
    run_factory_migrations(db_uri=factory_home.db_uri)
    return factory_home


@pytest.fixture
def agent(home):
    agent = Agent(home)
    agent.hook(1, "SessionStart", source="startup")
    agent.prompt(2, "Ask the other session for its port", "p1")
    return agent


# What the agent sent.


def test_the_recorded_sends_leave_one_message_and_none_for_a_failed_send_or_a_subscription(home):
    agent = Agent(home)
    agent.replays("sends", allowed="probe-rx", retried=True)
    mail, = agent.mail()
    assert (mail.kind, mail.from_session, mail.to_session, mail.subject, mail.body) == (
        "peer_message", SESSION, "claude_session:probe-rx", "Send probe message: idle hello", "idle hello")
    assert (mail.user_id, mail.project_id, mail.chain_id, mail.read_at, mail.announced_at, mail.delivery) == (
        "owner", "project", None, None, None, "sent")
    assert mail.id.startswith("mail_") and mail.peer_msg_id
    assert agent.events("security.denied") == []
    assert [event.data["tool_name"] for event in agent.events("tool.used")] == ["SendMessage"] * 3


def test_a_teammates_message_is_no_message_to_another_session(home):
    agent = Agent(home)
    agent.replays("teammate")
    assert agent.mail() == [] and agent.events("security.denied") == []


def test_a_recipient_a_hook_rewrote_keeps_the_name_the_gate_allowed(home):
    agent = Agent(home)
    agent.replays("rewritten", allowed="probe-rx")
    mail, = agent.mail()
    assert (mail.to_session, mail.body) == ("claude_session:probe-rx", "rewritten name to uds")


def test_a_delivered_send_the_gate_never_allowed_is_audited_and_names_no_session(home):
    agent = Agent(home)
    agent.replays("rewritten", retried=True)
    assert agent.mail() == []
    denied, = agent.events("security.denied")
    assert denied.data == {"route": "/api/v1/factory/hooks/send-gate", "reason": SEND_NOT_CHECKED}
    assert (denied.session_id, denied.source, denied.harness) == (SESSION, "sidecar", "claude_code")


@pytest.mark.parametrize(("to", "recorded_name"), [
    ("probe-rx", "claude_session:probe-rx"), (f"uds:{SOCKET}", "claude_session:probe-rx"),
    # The gate matches a name in any case, and leaves the agent's spelling when a subagent of its own has it too.
    ("Probe-RX", "claude_session:probe-rx"),
    ("private-session", None), ("probe-r", None), ("probe-rx-2", None), ("uds:/tmp/cc-socks/9.sock", None),
    (f"UDS:{SOCKET}", None), (f"uds:{SOCKET.upper()}", None), ("uds:", None), ("", None),
])
def test_a_message_keeps_the_allowed_name_only_when_it_went_to_that_session(agent, to, recorded_name):
    """Another hook can change the recipient after the gate allowed the call."""
    agent.allows()
    agent.sends(3, tool_input={"to": to, "message": "Which port do you use?"})
    assert [mail.to_session for mail in agent.mail()] == ([recorded_name] if recorded_name else [])
    assert [event.data["reason"] for event in agent.events("security.denied")] == ([] if recorded_name else [SEND_NOT_CHECKED])


@pytest.mark.parametrize(("name", "to"), [
    ("Café", "CAFE\u0301"), ("Release notes", "release-notes"), ("release-notes", " Release\u00a0 Notes"),
])
def test_the_recipient_is_compared_as_claude_code_compares_names(agent, name, to):
    agent.allows(name=name)
    agent.sends(3, tool_input={"to": to, "message": "Which port do you use?"})
    assert [mail.to_session for mail in agent.mail()] == [f"claude_session:{name}"]
    assert agent.events("security.denied") == []


def test_an_allow_of_another_call_or_another_agent_records_nothing(agent):
    agent.allows(call="another-call")
    with write_transaction(db_uri=agent.db_uri) as db:
        db.add(FactorySessionSendDecision(session_id="another-agent", tool_use_id="call-1", target_name="probe-rx",
                                          target_socket=SOCKET))
    agent.sends(3)
    assert agent.mail() == [] and len(agent.events("security.denied")) == 1


@pytest.mark.parametrize("response", [
    {"success": False, "message": "No agent named 'probe-rx' is reachable.", "msg_id": MSG_ID},
    {"success": True, "message": "Subscribed"},
    {"success": True, "message": "Sent", "msg_id": MSG_ID, "routing": {"sender": "team-lead", "target": "@probe-rx"}},
    {"success": True, "message": "Sent", "msg_id": MSG_ID, "routing": None},
    {"success": "maybe", "msg_id": MSG_ID},
    "Sent",
])
def test_a_response_that_shows_no_message_to_another_session_records_nothing(agent, response):
    agent.allows()
    agent.sends(3, response=response)
    assert agent.mail() == [] and agent.events("security.denied") == []
    assert len(agent.events("tool.used")) == 1


def test_only_the_send_tool_records_a_message(agent):
    agent.allows()
    agent.sends(3, tool_name="SomethingElse")
    assert agent.mail() == []


def test_a_subagents_message_counts_as_the_agents(agent):
    agent.allows()
    agent.sends(3, agent_id="a1", agent_type="Explore")
    assert [mail.from_session for mail in agent.mail()] == [SESSION]


def test_a_message_whose_hook_comes_after_the_process_ended_is_still_recorded(agent):
    agent.allows()
    agent.hook(3, "Stop", prompt_id="p1")
    agent.sends(4)
    assert agent.deliveries() == ["sent"]


@pytest.mark.parametrize(("tool_input", "subject", "body"), [
    ({"message": "\n  First line  \nSecond"}, "First line", "\n  First line  \nSecond"),
    ({"summary": "  ", "message": "Only this"}, "Only this", "Only this"),
    ({"summary": "s" * 300, "message": "m" * MAIL_BODY_MAX_CHARS}, "s" * MAIL_SUBJECT_MAX_CHARS, "m" * MAIL_BODY_MAX_CHARS),
    ({"message": {"type": "plan", "text": "é"}}, '{"type": "plan", "text": "é"}', '{"type": "plan", "text": "é"}'),
], ids=["first-line", "blank-summary", "at-the-bounds", "not-text"])
def test_the_subject_falls_back_to_the_first_line_and_both_fit_mails_bounds(agent, tool_input, subject, body):
    agent.allows(name="n" * 255)
    agent.sends(3, tool_input={"to": f"uds:{SOCKET}", **tool_input})
    mail, = agent.mail()
    assert (mail.subject, mail.body, len(mail.to_session)) == (subject, body, 255)


def test_a_message_longer_than_mail_holds_ends_with_a_mark_that_it_was_cut(agent):
    """Claude Code delivers it whole, and mail_send refuses one that long, so only these records are ever cut."""
    assert MAIL_BODY_MAX_CHARS == 32_768
    agent.allows()
    agent.sends(3, tool_input={"to": "probe-rx", "message": "m" * 40_007})
    mail, = agent.mail()
    text, _, mark = mail.body.partition("…")
    assert mark == " (cut: the message had 40,007 characters)"
    assert (len(mail.body), set(text)) == (MAIL_BODY_MAX_CHARS, {"m"})


def test_two_calls_leave_two_messages(agent):
    for call in ("call-1", "call-2"):
        agent.allows(call=call)
        agent.sends(3, call=call)
    assert len({mail.id for mail in agent.mail()}) == 2


# What became of it.


def test_the_recorded_notices_move_the_message_from_sent_to_held_to_not_delivered(home):
    agent = Agent(home)
    seen = []
    for number, hook in enumerate(recorded("held_then_denied", FIXTURES)):
        if hook.event == "PreToolUse":
            agent.allows(call=hook.body["tool_use_id"])
            continue
        agent.launched.send(received_at=agent.at(hook.t + number / 1000), fields=hook.body)
        if hook.event == "UserPromptSubmit" or hook.body.get("tool_name") == "SendMessage":
            seen.append(agent.deliveries())
    assert seen == [[], ["sent"], ["held"], ["not_delivered"]]
    assert [opener for kind, _, opener in agent.turns() if kind == "turn.started"] == ["user", "peer_message", "peer_message"]


NOTICE = "[Cross-session delivery notice] "
NAMED = f"(recipient: uds:/tmp/cc-socks/5424.sock; msg_id: {MSG_ID})"


@pytest.mark.parametrize(("text", "delivery"), [
    (f"Your message to another session was held by that session {NAMED}. NOT delivered: its Claude has not seen it. "
     "Another notice follows on release, denial or expiry.", "held"),
    (f"Your message to another session was denied by the recipient user {NAMED}. Not delivered to that session's Claude.",
     "not_delivered"),
    (f"Your message to another session was refused {NAMED}: that session is not accepting cross-session messages (the "
     "feature is off there, or a setting or policy there refuses them).", "not_delivered"),
    (f"Your message to another session was not approved before expiry {NAMED}. Not delivered to that session's Claude.",
     "not_delivered"),
    (f"Your message to another session was dropped at the recipient session's inbox {NAMED}.", "not_delivered"),
    # The next notice is put together from the parts in Claude Code 2.1.355, since no recording holds one.
    (f"2 of your messages to another session were held by the receiving session and NOT delivered (msg_ids: {MSG_ID}, "
     "other). Treat them as unsent.", "not_delivered"),
    (f"Your message to another session was held by that session {NAMED}; its Claude has now been given it.", "sent"),
    (f"Your message to another session was delivered after all {NAMED}.", "sent"),
    (f"Your message to another session was released {NAMED}.", "sent"),
    (f"Your message to another session is no longer waiting there, and it is not known whether that session's Claude was "
     f"given it {NAMED}. Do not report it as delivered or as lost.", None),
    # A notice that groups a dropped message with one of unknown fate settles neither.
    (f"Your messages to another session: one was dropped; of another it is not known whether that session's Claude was "
     f"given it {NAMED}.", None),
    (f"Something new happened {NAMED}.", None),
    # Only the words before the recipient say that the message is held.
    (f"Your message to another session was refused {NAMED}: messages there are held by a policy.", "not_delivered"),
])
def test_each_notice_says_what_became_of_the_message(text, delivery):
    assert _noticed_delivery(NOTICE + text) == delivery


@pytest.fixture
def sent(agent):
    agent.allows()
    agent.sends(3)
    agent.hook(4, "Stop", prompt_id="p1")
    return agent


def test_a_notice_changes_only_the_message_it_names(sent):
    sent.allows(call="call-2")
    sent.sends(3.5, call="call-2", response={"success": True, "msg_id": "another"})
    with write_transaction(db_uri=sent.db_uri) as db:
        # Another agent's message with the same id, and a message a session sent this agent.
        for mail_id, sender, recipient in (("other", "another-agent", "claude_session:x"), ("held-in", None, SESSION)):
            db.add(MailMessage(id=mail_id, user_id="owner", project_id="project", from_session=sender, to_session=recipient,
                               kind="peer_message", subject="", body="", created_at=START, peer_msg_id=MSG_ID))
    sent.prompt(5, HELD, "p2")
    assert {mail.id: mail.delivery for mail in sent.mail() if mail.id in ("other", "held-in")} == {"other": None, "held-in": None}
    assert {mail.peer_msg_id: mail.delivery for mail in sent.mail() if mail.from_session == SESSION} == {
        MSG_ID: "held", "another": "sent"}


@pytest.mark.parametrize("text", [
    HELD.replace(MSG_ID, "unknown"), f"{HELD.partition(' Your')[0]} Something new happened (msg_id: {MSG_ID}).", PEER.replace("hi", HELD),
])
def test_a_notice_of_no_known_message_or_outcome_and_a_message_that_quotes_one_change_nothing(sent, text):
    sent.prompt(5, text, "p2")
    assert sent.deliveries() == ["sent"]


@pytest.mark.parametrize(("notice", "deliveries", "warned"), [
    # A notice that names all it covers leaves no trace, whether or not it says how many.
    (HELD, ["held", "sent"], []),
    (f"{NOTICE}2 of your messages to another session were held by that session (recipient: uds:{SOCKET}; msg_id: "
     f"{MSG_ID}, second).", ["held", "held"], []),
    # Claude Code names at most five messages, and an ellipsis stands for the rest.
    (f"{NOTICE}7 of your messages to another session were held by that session (recipient: uds:{SOCKET}; msg_id: "
     f"{MSG_ID}, …).", ["held", "sent"], [("covers more messages than it names", 6)]),
    (f"{NOTICE}Your messages to another session were held by that session (recipient: uds:{SOCKET}; msg_id: "
     f"{MSG_ID}, …).", ["held", "sent"], [("covers more messages than it names", None)]),
    (f"{NOTICE}2 of your messages to another session were held by that session (recipient: uds:{SOCKET}; msg_id: "
     f"{MSG_ID}).", ["held", "sent"], [("covers more messages than it names", 1)]),
    (f"{NOTICE}Your message to another session was held by that session (recipient: uds:{SOCKET}).", ["sent", "sent"],
     [("covers more messages than it names", None)]),
    # The hook after the call never reached the sidecar, so the message the notice names has no record.
    (HELD.replace(MSG_ID, "lost"), ["sent", "sent"], [("names messages with no record", 1)]),
    (f"{NOTICE}2 of your messages to another session were held by that session (recipient: uds:{SOCKET}; msg_id: "
     f"{MSG_ID}, lost).", ["held", "sent"], [("names messages with no record", 1)]),
], ids=["one", "all-named", "ellipsis", "ellipsis-no-count", "count", "no-id", "no-record", "one-without-record"])
def test_a_notice_that_leaves_a_message_without_its_outcome_is_logged(sent, caplog, notice, deliveries, warned):
    sent.allows(call="call-2")
    sent.sends(3.5, call="call-2", response={"success": True, "msg_id": "second"})
    sent.prompt(5, notice, "p2")
    assert sent.deliveries() == deliveries
    # The JSON log line keeps only the fields ``EVENT_FIELDS`` names, so each value must be one of them.
    lines = [json.loads(make_formatter().format(record)) for record in caplog.records
             if record.name == "cowork.factory.peer_sends"]
    assert [(line["message"], line["session_id"], line["outcome"], line.get("count")) for line in lines] == [
        (f"A cross-session delivery notice {text}", SESSION, "held", count) for text, count in warned]


# What another session sends the agent.


@pytest.mark.parametrize(("prompt", "peer"), [
    (PEER, True), (RELAYED, True), (ONE_WAY, True), (HELD, True), ('[Cross-session idle notice] "x" is idle now', True),
    ("\n " + PEER, True), ("\n " + RELAYED, True), ("<cross-session-message>hi", True),
    ('<cross-session-message\tfrom-name="laptop">', True), ('<cross-session-message\nfrom-name="laptop">', True),
    # What the user can type stays the user's.
    ("Look at <cross-session-message from=", False), (f"Why did I get this?\n{RELAYED}", False),
    ("<cross-session-message", False), ("<cross-session-messages> is the tag I mean", False),
    ("<cross-session-message-list>", False), ("</cross-session-message>", False), ("cross-session-message from=", False),
    ("[Cross-session] delivery notice", False), ("[Cross-session delivery notices] are noisy", False),
    ("<task-notification>", False), ("", False),
])
def test_a_peer_prompt_reads_by_its_start(prompt, peer):
    assert reads_as_peer_prompt(prompt) is peer


def test_a_message_at_an_idle_agent_opens_a_turn_of_its_own(home):
    agent = Agent(home)
    agent.replays("idle")
    assert agent.turns() == [("turn.started", 1, "user"), ("turn.ended", 1, None),
                             ("turn.started", 2, "peer_message"), ("turn.ended", 2, None)]
    assert "idle hello" in agent.events("turn.started")[1].data["prompt"]
    assert agent.state() == "idle"


def test_a_message_that_comes_while_a_turn_runs_joins_it(home):
    agent = Agent(home)
    agent.replays("midturn")
    assert agent.turns() == [("turn.started", 1, "user"), ("turn.started", 1, "peer_message"), ("turn.ended", 1, None)]
    assert "midturn hello" in agent.events("turn.started")[1].data["prompt"]
    assert not any(event.data.get("after_turn_end") for event in agent.events("tool.used"))
    assert agent.state() == "idle"
    with read_transaction(db_uri=agent.db_uri) as db:
        assert [(turn.turn_index, turn.complete) for turn in db.exec(select(FactoryTurnRecordRow))] == [(1, True)]
    assert home.rows(sql="SELECT turn_index, json_extract(tool_calls, '$.Bash') FROM factory_turn_rollups") == [(1, 2)]
    # The next prompt takes the next index.
    agent.launched.send(received_at=agent.at(900), fields={
        **recorded("midturn", FIXTURES)[1].body, "prompt": "Go on", "prompt_id": "next"})
    assert agent.turns()[-1] == ("turn.started", 2, "user")


def test_a_message_sent_while_a_dialog_shows_comes_after_the_answer_and_joins_the_turn(home):
    agent = Agent(home)
    agent.replays("dialog")
    assert agent.turns() == [("turn.started", 1, "user"), ("turn.started", 1, "peer_message"), ("turn.ended", 1, None)]
    assert [ask.state for ask in hook_asks(db_uri=agent.db_uri)] == ["answered_in_tab"]


def test_the_idle_notice_opens_a_peer_turn(home):
    agent = Agent(home)
    agent.replays("sends", allowed="probe-rx")
    assert [opener for kind, _, opener in agent.turns() if kind == "turn.started"] == ["user"] * 3 + ["peer_message"]


def test_a_message_joins_the_drained_turn_that_runs(home, agent):
    """A drained turn's prompt ID is one no prompt carried, so the message finds it by the queue it drained."""
    agent.prompt(3, "And its host", "p1")
    agent.hook(4, "Stop", prompt_id="p1")
    agent.prompt(5, PEER, "drained")
    assert agent.turns()[-1] == ("turn.started", 2, "peer_message")
    # The joined message counts as no turn of its own.
    assert home.rows(sql="SELECT turns FROM factory_conversation_records") == [(2,)]
    agent.hook(6, "Stop", prompt_id="drained")
    assert agent.turns()[-1] == ("turn.ended", 2, None)
    assert agent.state() == "idle"


#: What an event of the agent's row names beside its own data.
SCOPE = dict(user_id="owner", project_id="project", session_id=SESSION, work_item_id="item", harness="claude_code",
             harness_session_id=CONVERSATION)


def mail_opens(agent: Agent, seconds: float, *, turn: int) -> None:
    """Mail wakes the agent. The opener has no prompt ID, and the hook that would tell it can go unmatched."""
    append_event(db_uri=agent.db_uri, event=TurnStarted(
        **SCOPE, source="sidecar", at=agent.at(seconds), data=TurnStartedData(turn_index=turn, opened_by="mail"),
    ))


def runs_the_message(agent: Agent, seconds: float, *, prompt_id: str, turn: int) -> None:
    """The message comes under ``prompt_id``, and ``turn`` runs it to its end."""
    agent.prompt(seconds, PEER, prompt_id)
    assert agent.turns()[-1] == ("turn.started", turn, "peer_message")
    assert agent.state() == "working"
    agent.hook(seconds + 1, "PostToolUse", prompt_id=prompt_id, tool_name="Bash", tool_use_id="b1",
               tool_input={"command": "ls"}, tool_response={})
    assert agent.state() == "working"
    agent.hook(seconds + 2, "Stop", prompt_id=prompt_id)
    assert agent.turns()[-1] == ("turn.ended", turn, None)
    assert agent.state() == "idle"


FAILED = {"prompt_id": "w1", "error": "server_error"}
LIMITED = {"prompt_id": "w1", "error": "rate_limit"}
RESUMED = {"notification_type": "quota_auto_resume_fired", "message": "Resumed"}


@pytest.mark.parametrize(("hooks", "runs"), [
    ([], True),
    # A StopFailure of the turn before the mail's can come late, and leaves the mail's turn running.
    ([("StopFailure", FAILED | {"prompt_id": "p1"})], True),
    ([("Stop", {"prompt_id": "w1"})], False),
    ([("StopFailure", FAILED)], False),
    ([("StopFailure", LIMITED)], False),
    # Claude Code goes on after a usage limit in a turn of its own.
    ([("StopFailure", LIMITED), ("Notification", RESUMED)], False),
], ids=["nothing", "earlier turn's failure", "stop", "failure", "limit", "limit that passed"])
def test_a_message_joins_the_turn_that_mail_opened_only_while_it_runs(agent, hooks, runs):
    agent.hook(3, "Stop", prompt_id="p1")
    mail_opens(agent, 4, turn=2)
    for number, (kind, fields) in enumerate(hooks):
        agent.hook(5 + number / 10, kind, **fields)
    runs_the_message(agent, 6, prompt_id="w1" if runs else "w2", turn=2 if runs else 3)


def test_a_message_after_the_agent_list_saw_the_mails_turn_end_opens_its_own(agent):
    agent.hook(3, "Stop", prompt_id="p1")
    mail_opens(agent, 4, turn=2)
    append_event(db_uri=agent.db_uri, event=TurnEnded(
        **SCOPE, source="agent_view", at=agent.at(5), data=TurnEndedData(turn_index=2, reason="unknown"),
    ))
    runs_the_message(agent, 6, prompt_id="w2", turn=3)


@pytest.mark.parametrize("error", ["server_error", "rate_limit"])
def test_a_message_joins_the_turn_that_mail_opened_after_an_earlier_turn_failed(agent, error):
    agent.hook(3, "StopFailure", prompt_id="p1", error=error)
    agent.prompt(4, "Go on", "p2")
    agent.hook(5, "Stop", prompt_id="p2")
    mail_opens(agent, 6, turn=3)
    runs_the_message(agent, 7, prompt_id="w1", turn=3)


def test_a_message_after_a_usage_limit_puts_the_agent_to_work_until_the_limit_shows_again(agent):
    agent.hook(3, "StopFailure", prompt_id="p1", error="rate_limit")
    assert agent.state() == "limit_reached"
    agent.prompt(4, PEER, "p2")
    assert (agent.turns()[-1], agent.state()) == (("turn.started", 2, "peer_message"), "working")
    agent.hook(5, "StopFailure", prompt_id="p2", error="rate_limit")
    assert agent.state() == "limit_reached"
    agent.prompt(6, PEER, "p3")
    agent.hook(7, "Stop", prompt_id="p3")
    assert (agent.turns()[-1], agent.state()) == (("turn.ended", 3, None), "idle")


def test_the_first_prompt_of_a_launch_can_be_another_sessions(home):
    agent = Agent(home)
    agent.hook(1, "SessionStart", source="startup")
    agent.prompt(2, PEER, "p1")
    assert agent.turns() == [("turn.started", 1, "peer_message")]
    assert agent.state() == "working"


def attest(agent: Agent, *, text: str, seconds: float, after_turn: int) -> None:
    """The window's receipt of the user's Enter on ``text``, as ``terminal_submission`` stores it."""
    with write_transaction(db_uri=agent.db_uri) as db:
        db.merge(FactoryPromptSubmission(
            launch_seq=agent.launched.launch_seq, id="next", kind="terminal", native_turn=f"{CONVERSATION}:{after_turn + 1}",
            at=agent.at(seconds), prompt=prompt_origins._digest(sha256=hashlib.sha256(text.encode()).hexdigest()),
            spans=[{"start": 0, "end": len(text), "origin": "pasted"}],
        ))


def receipt(agent: Agent) -> FactoryPromptSubmission | None:
    with read_transaction(db_uri=agent.db_uri) as db:
        return db.get(FactoryPromptSubmission, (agent.launched.launch_seq, "next"))


@pytest.mark.parametrize("prompt_id", ["p1", "p2"])
@pytest.mark.parametrize("text", [PEER, HELD])
def test_the_same_text_the_user_submitted_in_the_window_opens_the_users_turn(sent, text, prompt_id):
    attest(sent, text=text, seconds=4.9, after_turn=1)
    sent.prompt(5, text, prompt_id)
    started = sent.events("turn.started")[-1]
    assert (started.data["turn_index"], started.data["opened_by"]) == (2, "user")
    assert [span["origin"] for span in started.data["spans"]] == ["pasted"]
    # The user's paste of a notice is no word of Claude Code's.
    assert sent.deliveries() == ["sent"]


def test_another_sessions_message_leaves_the_receipt_of_what_the_user_types_next(agent):
    attest(agent, text="Use tabs", seconds=3, after_turn=1)
    agent.prompt(3.5, PEER, "p1")
    assert receipt(agent) is not None
    agent.prompt(4, "Use tabs", "p1")
    started = agent.events("turn.started")[-1]
    assert (started.data["turn_index"], started.data["opened_by"]) == (2, "user")
    assert [span["origin"] for span in started.data["spans"]] == ["pasted"]
    assert receipt(agent) is None


def test_a_receipt_follows_its_prompt_past_the_turns_other_sessions_messages_open_first(agent):
    agent.hook(3, "Stop", prompt_id="p1")
    attest(agent, text="Use tabs", seconds=3.5, after_turn=1)
    agent.prompt(4, PEER, "p2")
    agent.hook(5, "Stop", prompt_id="p2")
    agent.prompt(6, PEER, "p3")
    assert receipt(agent).native_turn == f"{CONVERSATION}:4"
    agent.prompt(7, "Use tabs", "p3")
    started = agent.events("turn.started")[-1]
    assert (started.data["turn_index"], started.data["opened_by"]) == (4, "user")
    assert [span["origin"] for span in started.data["spans"]] == ["pasted"]
    assert receipt(agent) is None


def test_a_message_leaves_a_receipt_that_is_bound_to_another_turn(agent):
    attest(agent, text="Use tabs", seconds=3.5, after_turn=4)
    agent.prompt(4, PEER, "p2")
    assert agent.turns()[-1] == ("turn.started", 2, "peer_message")
    assert receipt(agent).native_turn == f"{CONVERSATION}:5"


def test_a_receipt_that_followed_a_message_still_proves_only_its_own_text(agent):
    agent.hook(3, "Stop", prompt_id="p1")
    attest(agent, text="Use tabs", seconds=3.5, after_turn=1)
    agent.prompt(4, PEER, "p2")
    agent.prompt(5, "Use spaces", "p2")
    started = agent.events("turn.started")[-1]
    assert (started.data["turn_index"], started.data["opened_by"], started.data["spans"]) == (3, "user", [])


@pytest.mark.parametrize(("prompt", "prompt_id", "stays"), [
    ("Never mind", "p2", False), (PEER, "p2", True), (HELD, "p2", True), (PEER, "p1", True),
    (RELAYED, "p2", True), (ONE_WAY, "p2", True), ("<cross-session-messages> is the tag I mean", "p2", False),
    ('[Cross-session idle notice] "x" is idle now', "p2", True),
])
@pytest.mark.parametrize("request_fields", [
    {"kind": "PermissionRequest", "tool_name": "Bash", "tool_input": {"command": "make deploy"}},
    {"kind": "Elicitation", "mcp_server_name": "tracker", "message": "Which team?", "mode": "form"},
])
def test_another_sessions_prompt_closes_no_ask(agent, request_fields, prompt, prompt_id, stays):
    agent.hook(3, prompt_id="p1", **request_fields)
    opened, = hook_asks(db_uri=agent.db_uri)
    agent.prompt(60, prompt, prompt_id)
    ask, = hook_asks(db_uri=agent.db_uri)
    assert (ask.state == "open") is stays
    assert opened.state == "open"
    if stays:
        assert agent.state() == "needs_you"
