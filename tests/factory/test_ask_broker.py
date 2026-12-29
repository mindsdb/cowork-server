"""Exercise one store's Ask records, live holds, and ordered lifecycle events together."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from threading import Barrier

import pytest
from sqlmodel import select

from cowork.factory import ask_broker as broker_module, linear_writes
from cowork.factory.ask_answers import GRANT_MAX_CHARS, claude_dialog, hook_question_texts
from cowork.factory.ask_broker import (
    AnswerDropped, AskError, AskHold, HoldLost, get_ask_broker, settle_in_transaction,
)
from cowork.factory.ask_records import Ask, AskOption, AskQuestion, Grant, GrantArgument, Handoff, HookMatch
from cowork.factory.claude_permission_asks import id_digest
from cowork.factory.permission_choices import PermissionChoice
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.events import (
    END_AGENT_REASON, Failed, FailedData, Interrupted, InterruptedData, ReasonData, SessionEnded, SessionLaunching,
    SessionLaunchingData, SessionStarted, SessionStartedData,
    TurnEnded, TurnEndedData, TurnStarted, TurnStartedData,
)
from cowork.factory.hook_inputs import tool_key
from cowork.factory.kept_asks import kept_ask_id
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.linear_contracts import (
    LinearBinding, LinearCard, LinearCreateInput, LinearPart, LinearPartsCard, LinearTextChange, LinearUpdateCard,
)
from cowork.factory.models import AskRow, FactoryWorkItemRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory._findings_pages import store_findings_page
from tests.factory.test_handoffs import asks
from tests.factory.test_linear_writes import PARTS, ask_answer, call, caller, provider, world  # noqa: F401

SCOPE = {"user_id": "user", "project_id": "project"}
START = datetime.now(UTC) - timedelta(minutes=2)


class Hold(AskHold):
    def __init__(self):
        self.deliveries = []
        self.releases = 0

    def deliver(self, *, answer):
        self.deliveries.append(answer)

    def release(self):
        self.releases += 1


@pytest.fixture
def broker(factory_home):
    run_factory_migrations(db_uri=factory_home.db_uri)
    return get_ask_broker(db_uri=factory_home.db_uri)


def _ask(*, ask_id="ask", **changes):
    fields = dict(ask_id=ask_id, kind="permission", harness="claude_code", session_id="start",
                  work_item_id="item", summary="Run the test?", answerable_in=["inbox", "tab"], opened_at=START)
    fields.update(changes)
    if fields["kind"] == "permission":
        fields.setdefault("grant", Grant(type="command", command="make test"))
    return Ask(**fields)


def _open(*, broker, ask=None, hold=None, source="hook", **options):
    ask = ask or _ask()
    return broker.open(ask=ask, hold=hold, source=source, tool_name="Bash" if ask.kind == "permission" else None,
                       **SCOPE, **options)


def _events(*, broker):
    return events_after(db_uri=broker.db_uri, after=0)


def _stored(*, broker, ask_id="ask"):
    with read_transaction(db_uri=broker.db_uri) as db:
        return broker_module.ask_from_row(row=db.get(AskRow, ask_id))


def test_replayed_openings_and_simultaneous_answers_settle_once(broker):
    hold = Hold()
    _open(broker=broker, hold=hold, source_event_id="opening")
    _open(broker=broker, hold=Hold(), source_event_id="opening")
    replay = _open(broker=broker, ask=_ask(ask_id="other"), source_event_id="opening")
    assert replay.ask_id == "ask"
    barrier = Barrier(2)

    def answer(decision):
        barrier.wait(timeout=5)
        try:
            return broker.answer(ask_id="ask", body={"decision": decision}).state
        except AskError as exc:
            assert exc.status_code == 409
            assert exc.body["sent_at"]
            return "duplicate"

    with ThreadPoolExecutor(max_workers=2) as pool:
        assert sorted(pool.map(answer, ["allow_once", "deny"])) == ["duplicate", "open"]
    assert len(hold.deliveries) == 1
    for _ in range(2):
        final = broker.confirm(ask_id="ask")
        assert final.state == "answered" and final.answered_in == "inbox"
        assert final.decision == hold.deliveries[0].decision
    assert hold.releases == 1
    with pytest.raises(AskError) as duplicate:
        broker.answer(ask_id="ask", body={"decision": "allow_once"})
    assert (duplicate.value.status_code, duplicate.value.body) == (409, {"state": "answered"})
    opened, answered = _events(broker=broker)
    assert (opened.kind, answered.kind) == ("ask.opened", "ask.answered")
    assert opened.data["tool_name"] == "Bash"
    assert answered.data["waited_seconds"] >= 0 and answered.data["answered_in"] == "inbox"


def _dialog(*, prompt: str | None = "p1", command: str | None = "make test", agent_id: str | None = None) -> dict:
    """The hook mark of a Claude Code permission dialog for ``command`` in ``prompt``, as
    ``claude_permission_asks`` stores it: digests of the prompt, of the tool and its input, and of a subagent's id.
    With no command, the mark has no input, as a permission notification's placeholder card has none."""
    return HookMatch(
        launch=1, conversation=id_digest("conversation"), prompt=id_digest(prompt),
        input=tool_key("Bash", {"command": command}) if command is not None else None, origin="PermissionRequest",
        tool="Bash", agent=agent_id is not None, agent_id=id_digest(agent_id),
    ).model_dump(mode="json")


def _queue(*, broker, session_id: str | None = None) -> list[tuple[str, bool, str | None]]:
    """Each open ask's id, ``queue_blocked`` and ``queue_blocked_by`` in the snapshot, of one agent or of all."""
    return [(ask.ask_id, ask.queue_blocked, ask.queue_blocked_by)
            for ask in read_factory_state(db_uri=broker.db_uri).open_asks
            if session_id is None or ask.session_id == session_id]


def _hook_question(*, ask_id: str, **changes) -> Ask:
    """A Claude Code tab's AskUserQuestion dialog, which its hook opened."""
    return _ask(ask_id=ask_id, kind="question", questions=[
        AskQuestion(text="Which parser?", options=[AskOption(label="fast"), AskOption(label="strict")]),
    ], **changes)


PICK_FAST = {"answers": [{"index": 0, "values": ["fast"]}]}


def test_oldest_open_ask_controls_delivery_and_repeated_confirms_are_noops(broker):
    first, second = Hold(), Hold()
    # Equal producer timestamps; the older ask's ID sorts last. Twins, two dialogs for one command in one prompt,
    # answer in the order they opened.
    _open(broker=broker, ask=_ask(ask_id="z"), hold=first, hook_match=_dialog())
    _open(broker=broker, ask=_ask(ask_id="b"), hold=second, hook_match=_dialog())
    with pytest.raises(AskError) as blocked:
        broker.answer(ask_id="b", body={"decision": "allow_once"})
    assert (blocked.value.status_code, blocked.value.body) == (409, {"reason": "older_ask_open"})
    assert not second.deliveries
    broker.answer(ask_id="z", body={"decision": "deny"})
    # The tab's own affirmative answer can beat a sent denial.
    assert broker.answered_in_tab(ask_id="z").decision is None
    assert broker.confirm(ask_id="z").answered_in == "tab"
    assert broker.answer(ask_id="b", body={"decision": "allow_once"}).sent_at is not None
    assert len(second.deliveries) == 1
    # A hook's dialog records each sent answer, since it stays open until Claude Code's record settles it.
    assert [event.kind for event in _events(broker=broker)] == [
        "ask.opened", "ask.opened", "ask.sent", "ask.answered", "ask.sent",
    ]


def test_the_inbox_answers_two_claude_code_permission_dialogs_in_any_order(broker):
    """Each PermissionRequest hook holds its own tool call, so the Inbox answers the newer dialog while the older one
    shows in the Terminal, and neither card shows held."""
    older, newer = Hold(), Hold()
    _open(broker=broker, ask=_ask(ask_id="older"), hold=older, hook_match=_dialog(command="cat alpha/SKILL.md"))
    _open(broker=broker, ask=_ask(ask_id="newer", opened_at=START + timedelta(seconds=2)), hold=newer,
          hook_match=_dialog(command="cat beta/SKILL.md"))
    assert _queue(broker=broker) == [("older", False, None), ("newer", False, None)]
    assert broker.answer(ask_id="newer", body={"decision": "allow_once"}).sent_at is not None
    assert ([answer.decision for answer in newer.deliveries], older.deliveries) == (["allow_once"], [])
    assert _stored(broker=broker, ask_id="older").sent_at is None
    assert _queue(broker=broker) == [("older", False, None), ("newer", False, None)]
    assert broker.answer(ask_id="older", body={"decision": "deny"}).sent_at is not None
    assert [answer.decision for answer in older.deliveries] == ["deny"]
    sent = [event for event in _events(broker=broker) if event.kind == "ask.sent"]
    assert [(event.data["ask_id"], event.data["decision"]) for event in sent] == [("newer", "allow_once"), ("older", "deny")]


@pytest.mark.parametrize(("older", "newer", "held"), [
    (_dialog(), _dialog(), True),
    # A subagent's report matches its own dialogs by its agent, whatever the lead's prompt.
    (_dialog(prompt="p1", agent_id="explore-1"), _dialog(prompt="p2", agent_id="explore-1"), True),
    (_dialog(prompt="p1", agent_id="explore-1"), _dialog(prompt="p1", agent_id="explore-2"), True),
    (_dialog(prompt="p1"), _dialog(prompt="p2"), False),
    (_dialog(command="make test"), _dialog(command="make lint"), False),
    # A writer's report never settles a subagent's dialog, nor a subagent's report a writer's.
    (_dialog(), _dialog(agent_id="explore-1"), False),
    (_dialog(agent_id="explore-1"), _dialog(), False),
    (_dialog(prompt="p1", agent_id="explore-1"), _dialog(prompt="p2", agent_id="explore-2"), False),
    (_dialog(prompt=None), _dialog(prompt=None), False),
    # A permission notification's placeholder has no input, so no tool report settles it.
    (_dialog(command=None), _dialog(command=None), False),
], ids=["same-prompt-and-input", "subagents-own-later-prompt", "two-subagents-one-prompt", "later-prompt",
        "other-command", "writer-then-subagent", "subagent-then-writer", "two-subagents-two-prompts", "no-prompt-id",
        "no-input"])
def test_a_claude_code_permission_dialog_waits_only_behind_its_unsent_twin(broker, older, newer, held):
    """A PermissionRequest carries no tool_use_id, so the tool's report settles the oldest open dialog it matches
    (``claude_permission_asks._settle``). A newer dialog whose report could settle the older one waits until the
    older one's answer is sent; every other pair answers in any order."""
    first, second = Hold(), Hold()
    _open(broker=broker, ask=_ask(ask_id="older"), hold=first, hook_match=older)
    _open(broker=broker, ask=_ask(ask_id="newer", opened_at=START + timedelta(seconds=2)), hold=second,
          hook_match=newer)
    assert _queue(broker=broker) == [("older", False, None), ("newer", held, "older" if held else None)]
    if not held:
        assert broker.answer(ask_id="newer", body={"decision": "allow_once"}).sent_at is not None
        assert len(second.deliveries) == 1 and not first.deliveries
        return
    with pytest.raises(AskError) as blocked:
        broker.answer(ask_id="newer", body={"decision": "allow_once"})
    assert (blocked.value.status_code, blocked.value.body) == (409, {"reason": "older_ask_open"})
    assert not second.deliveries and _stored(broker=broker, ask_id="newer").sent_at is None
    # Once the older twin's answer is sent, the report that comes first settles it, and the newer one answers.
    assert broker.answer(ask_id="older", body={"decision": "allow_once"}).sent_at is not None
    assert _queue(broker=broker) == [("older", False, None), ("newer", False, None)]
    assert broker.answer(ask_id="newer", body={"decision": "deny"}).sent_at is not None
    assert ([answer.decision for answer in first.deliveries], [answer.decision for answer in second.deliveries]) == (
        ["allow_once"], ["deny"],
    )


def test_a_codex_tabs_hook_permissions_for_one_command_answer_in_any_order(broker):
    """A Codex tab's subagent marks its calls with its agent too, yet each held call is its own MCP call, so two
    calls for one command are no twins."""
    first, second = Hold(), Hold()
    mark = _dialog(agent_id="explore-1")
    _open(broker=broker, ask=_ask(ask_id="older", harness="codex_tab"), hold=first, hook_match=mark)
    _open(broker=broker, ask=_ask(ask_id="newer", harness="codex_tab", opened_at=START + timedelta(seconds=1)),
          hold=second, hook_match=mark)
    assert _queue(broker=broker) == [("older", False, None), ("newer", False, None)]
    assert broker.answer(ask_id="newer", body={"decision": "allow_once"}).sent_at is not None
    assert (len(second.deliveries), first.deliveries) == (1, [])


def test_a_claude_code_permission_the_agent_list_opened_keeps_its_place_behind_the_agents_question(broker):
    """Only a dialog the agent's hooks opened answers in any order. One the agent list opened, which only the
    Terminal answers, shows its place in the agent's queue as before."""
    _open(broker=broker, ask=_hook_question(ask_id="question"), hold=Hold())
    _open(broker=broker, ask=_ask(ask_id="listed", answerable_in=["tab"], opened_at=START + timedelta(seconds=1)),
          source="agent_view")
    assert _queue(broker=broker) == [("question", False, None), ("listed", True, "question")]


def test_a_library_page_question_and_a_sessionless_ask_wait_behind_nothing(broker):
    """A question on the agent's Library page waits on the user, never on the agent, and an ask of no session has
    no agent whose queue it could join."""
    _open(broker=broker, ask=_hook_question(ask_id="question"), hold=Hold())
    page = _ask(ask_id="page", kind="question", page_id="findings", item_key="q1", line=3,
                opened_at=START + timedelta(seconds=1),
                questions=[AskQuestion(text="Who reviews?", options=[], multi_select=False)])
    _open(broker=broker, ask=page, source="sidecar")
    # The sidecar settles an ask of no session, so it has no harness hold.
    _open(broker=broker, ask=_hook_question(ask_id="no-session", session_id=None, harness=None), source="sidecar")
    _open(broker=broker, ask=_hook_question(ask_id="no-session-later", session_id=None, harness=None,
                                            opened_at=START + timedelta(seconds=1)), source="sidecar")
    assert {ask_id: blocked_by for ask_id, _, blocked_by in _queue(broker=broker)} == {
        "question": None, "page": None, "no-session": None, "no-session-later": None,
    }


def test_three_twins_answer_in_the_order_they_opened(broker):
    holds = {ask_id: Hold() for ask_id in ("one", "two", "three")}
    for seconds, (ask_id, hold) in enumerate(holds.items()):
        _open(broker=broker, ask=_ask(ask_id=ask_id, opened_at=START + timedelta(seconds=seconds)), hold=hold,
              hook_match=_dialog())
    assert _queue(broker=broker) == [("one", False, None), ("two", True, "one"), ("three", True, "one")]
    for ask_id in ("two", "three"):
        with pytest.raises(AskError) as blocked:
            broker.answer(ask_id=ask_id, body={"decision": "allow_once"})
        assert blocked.value.body == {"reason": "older_ask_open"}
    broker.answer(ask_id="one", body={"decision": "allow_once"})
    assert _queue(broker=broker) == [("one", False, None), ("two", False, None), ("three", True, "two")]
    # A twin the Terminal answered closes, and holds nothing.
    broker.answered_in_tab(ask_id="two")
    assert _queue(broker=broker) == [("one", False, None), ("three", False, None)]
    assert broker.answer(ask_id="three", body={"decision": "allow_once"}).sent_at is not None
    assert [len(hold.deliveries) for hold in holds.values()] == [1, 0, 1]


def test_a_claude_code_question_still_holds_the_agents_later_plan_and_question_but_no_permission(broker):
    """Only a Claude Code permission dialog leaves the queue. A question the Inbox can answer still holds the agent's
    later plan and question, a permission opened after it is free, and that permission holds no later question."""
    holds = {ask_id: Hold() for ask_id in ("question", "permission", "plan", "later")}
    _open(broker=broker, ask=_hook_question(ask_id="question"), hold=holds["question"])
    _open(broker=broker, ask=_ask(ask_id="permission", opened_at=START + timedelta(seconds=1)),
          hold=holds["permission"], hook_match=_dialog())
    _open(broker=broker, ask=_ask(ask_id="plan", kind="plan_review", plan="Retry the sync once.",
                                  opened_at=START + timedelta(seconds=2)), hold=holds["plan"])
    _open(broker=broker, ask=_hook_question(ask_id="later", opened_at=START + timedelta(seconds=3)),
          hold=holds["later"])
    assert _queue(broker=broker) == [
        ("question", False, None), ("permission", False, None), ("plan", True, "question"), ("later", True, "question"),
    ]
    for ask_id, body in (("plan", {"decision": "plan_accepted"}), ("later", PICK_FAST)):
        with pytest.raises(AskError) as blocked:
            broker.answer(ask_id=ask_id, body=body)
        assert (blocked.value.status_code, blocked.value.body) == (409, {"reason": "older_ask_open"})
        assert not holds[ask_id].deliveries
    assert broker.answer(ask_id="permission", body={"decision": "allow_once"}).sent_at is not None
    # The sent permission frees nothing it never held: the question still holds the plan and the later question.
    assert _queue(broker=broker)[2:] == [("plan", True, "question"), ("later", True, "question")]
    broker.answer(ask_id="question", body=PICK_FAST)
    assert _queue(broker=broker) == [
        ("question", False, None), ("permission", False, None), ("plan", False, None), ("later", True, "plan"),
    ]
    assert broker.answer(ask_id="plan", body={"decision": "plan_accepted"}).sent_at is not None


def test_a_codex_engine_permission_behind_the_engines_question_still_waits(broker):
    """Only Claude Code's permission dialogs leave the queue: a Codex engine approval behind the engine's own
    question still waits for it."""
    question, approval = Hold(), Hold()
    _open(broker=broker, ask=_agent_question(ask_id="question"), hold=question, source="engine")
    _open(broker=broker, ask=_ask(ask_id="approval", session_id="engine", harness="codex_engine", expiry_effect="deny",
                                  opened_at=START + timedelta(seconds=1)), hold=approval, source="engine")
    assert _queue(broker=broker) == [("question", False, None), ("approval", True, "question")]
    with pytest.raises(AskError) as blocked:
        broker.answer(ask_id="approval", body={"decision": "allow_once"})
    assert (blocked.value.status_code, blocked.value.body) == (409, {"reason": "older_ask_open"})
    assert not approval.deliveries


class _StoppedHold(Hold):
    """An engine's hold whose engine no longer waits, though its record has yet to close the ask."""

    def waiting(self):
        return False


def test_the_snapshot_names_the_holder_the_answer_route_refuses_by(broker, monkeypatch):
    """Over two agents' open asks of mixed kinds and states, each ask the answer route checks is held by exactly the
    ask the snapshot names in ``queue_blocked_by``, and the route refuses an answer to it while it is held."""
    def at(seconds):
        return START + timedelta(seconds=seconds)

    # A Claude Code agent: a question, dialogs for two commands with a twin each, a plan and a question only its
    # tab answers. The second command's first dialog was answered, so its twin waits on nothing.
    _open(broker=broker, ask=_hook_question(ask_id="question"), hold=Hold())
    _open(broker=broker, ask=_ask(ask_id="test", opened_at=at(1)), hold=Hold(), hook_match=_dialog())
    _open(broker=broker, ask=_ask(ask_id="test-twin", opened_at=at(2)), hold=Hold(), hook_match=_dialog())
    _open(broker=broker, ask=_ask(ask_id="lint", opened_at=at(3)), hold=Hold(), hook_match=_dialog(command="make lint"))
    broker.answer(ask_id="lint", body={"decision": "allow_once"})
    _open(broker=broker, ask=_ask(ask_id="lint-twin", opened_at=at(4)), hold=Hold(),
          hook_match=_dialog(command="make lint"))
    _open(broker=broker, ask=_ask(ask_id="plan", kind="plan_review", plan="Retry once.", opened_at=at(5)), hold=Hold())
    _open(broker=broker, ask=_hook_question(ask_id="tab-only", opened_at=at(6), answerable_in=["tab"]), hold=Hold())
    # A Codex engine agent: a question its engine stopped waiting on, one sent and waiting for the engine's record,
    # then a question and an approval.
    _open(broker=broker, ask=_agent_question(ask_id="stopped"), hold=_StoppedHold(), source="engine")
    sent = _agent_question(ask_id="sent")
    _open(broker=broker, ask=sent.model_copy(update={"opened_at": at(1)}), hold=Hold(), source="engine")
    broker.answer(ask_id="sent", body={"answers": [{"index": 0, "values": ["yes"]}]})
    later = _agent_question(ask_id="engine-question")
    _open(broker=broker, ask=later.model_copy(update={"opened_at": at(2)}), hold=Hold(), source="engine")
    _open(broker=broker, ask=_ask(ask_id="approval", session_id="engine", harness="codex_engine", expiry_effect="deny",
                                  opened_at=at(3)), hold=Hold(), source="engine")
    # An Anton agent: its sign-off, then a write's approval, which waits behind nothing and holds nothing, and a
    # question of its own.
    for number, (ask_id, kind, effect) in enumerate([
            ("anton-sign-off", "sign_off", None), ("anton-approval", "question", "deny"),
            ("anton-question", "question", "model_told")]):
        _open(broker=broker, ask=_agent_question(ask_id=ask_id).model_copy(update={
            "kind": kind, "session_id": "anton", "harness": "anton", "expiry_effect": effect,
            "opened_at": at(number)}), hold=Hold(), source="sidecar" if kind == "sign_off" else "anton_stream")
    shown = {ask_id: blocked_by for ask_id, _, blocked_by in _queue(broker=broker)}
    assert shown == {
        "question": None, "test": None, "test-twin": "test", "lint": None, "lint-twin": None, "plan": "question",
        # A tab-only ask shows its place in the queue, and its tab answers it.
        "tab-only": "question",
        "stopped": None, "sent": None, "engine-question": None, "approval": "engine-question",
        "anton-sign-off": None, "anton-approval": None, "anton-question": "anton-sign-off",
    }
    named: list[dict[str, str]] = []
    holders = broker_module.ask_holders

    def spied(**arguments):
        named.append(holders(**arguments))
        return named[-1]

    monkeypatch.setattr(broker_module, "ask_holders", spied)
    checked = set()
    for ask_id, holder in shown.items():
        named.clear()
        with read_transaction(db_uri=broker.db_uri) as db:
            row = db.get(AskRow, ask_id)
            try:
                broker.require_oldest(session=db, row=row)
            except AskError as refused:
                assert (refused.status_code, refused.body) == (409, {"reason": "older_ask_open"})
                assert holder is not None, ask_id
            else:
                assert holder is None or not named, ask_id
        if named:
            checked.add(ask_id)
            assert named[-1].get(ask_id) == holder, ask_id
    # The route checks every ask but the one its tab alone answers, the engine question whose answer went out and
    # Anton's approval, which it takes in any order.
    assert checked == set(shown) - {"tab-only", "sent", "anton-approval"}


@pytest.mark.parametrize("closed", ["sent", "answered", "withdrawn"])
def test_a_free_permission_dialog_still_takes_one_answer(broker, closed):
    """Answering in any order never lets the Inbox answer a dialog twice: a sent, answered or withdrawn one refuses
    as before."""
    _open(broker=broker, ask=_ask(ask_id="older"), hold=Hold(), hook_match=_dialog(command="make test"))
    hold = Hold()
    _open(broker=broker, ask=_ask(ask_id="newer", opened_at=START + timedelta(seconds=1)), hold=hold,
          hook_match=_dialog(command="make lint"))
    if closed == "withdrawn":
        broker.withdraw(ask_id="newer", reason="Agent ended")
    else:
        sent_at = broker.answer(ask_id="newer", body={"decision": "allow_once"}).sent_at
        if closed == "answered":
            broker.confirm(ask_id="newer")
    with pytest.raises(AskError) as refused:
        broker.answer(ask_id="newer", body={"decision": "deny"})
    expected = {"state": "open", "sent_at": sent_at.isoformat()} if closed == "sent" else {"state": closed}
    assert (refused.value.status_code, refused.value.body) == (409, expected)
    assert [answer.decision for answer in hold.deliveries] == ([] if closed == "withdrawn" else ["allow_once"])


def test_a_claude_code_dialog_is_a_permission_question_or_plan_its_hook_raised():
    """The answer route, the answer's validation and the restart read one rule (``claude_dialog``)."""
    def row(**fields) -> AskRow:
        return AskRow(**{"ask_id": "ask", "kind": "plan_review", "harness": "claude_code", "source": "hook",
                         "handoff": None, **fields})

    assert all(claude_dialog(row=row(kind=kind)) for kind in ("permission", "question", "plan_review"))
    assert not any(claude_dialog(row=row(**fields)) for fields in (
        {"kind": "next_agent"}, {"kind": "session_close"}, {"harness": "codex_engine"}, {"harness": "codex_tab"},
        {"source": "window"}, {"source": "agent_view"}, {"source": "mcp"},
        {"handoff": Handoff(kind="plan", flow_agent="build", report_written=False).model_dump(mode="json")},
    ))


def test_a_claude_code_question_names_its_texts_and_every_other_ask_none():
    """End agent's close check and the work item's Done check name a Claude Code agent's own question by its texts
    (``hook_question_texts``)."""
    questions = [{"text": "Which parser?", "options": []}, {"text": "Which checks run?", "options": []}]

    def row(**fields) -> AskRow:
        return AskRow(**{"ask_id": "ask", "kind": "question", "harness": "claude_code", "source": "hook",
                         "handoff": None, "questions": questions, **fields})

    assert hook_question_texts(row=row()) == ["Which parser?", "Which checks run?"]
    assert all(hook_question_texts(row=row(**fields)) is None for fields in (
        # An MCP server's form, which holds no questions.
        {"questions": []},
        # Another Claude Code dialog, and a question no Claude Code hook raised.
        {"kind": "plan_review"}, {"kind": "permission"}, {"source": "mcp"}, {"source": "agent_view"},
        {"harness": "codex_tab"}, {"harness": "codex_engine"},
    ))


def test_restart_settles_only_hosted_hook_and_engine_holds(broker):
    held, unsent = Hold(), Hold()
    _open(broker=broker, hold=held)
    _open(broker=broker, ask=_ask(ask_id="unsent", session_id="other"), hold=unsent)
    _open(broker=broker, ask=_ask(ask_id="engine", session_id="engine", harness="codex_engine"), source="engine")
    ask = _ask(ask_id="page", kind="question", page_id="page", item_key="q1", line=3, session_id="engine", harness="codex_engine",
               questions=[AskQuestion(text="Who reviews?", options=[], multi_select=False)])
    _open(broker=broker, ask=ask, source="sidecar")
    broker.answer(ask_id="ask", body={"decision": "allow_once"})
    broker.recover()
    broker.recover()
    # Claude Code may have applied the sent answer, so the ask keeps it until its transcript says which answer won.
    sent = _stored(broker=broker)
    assert (sent.state, sent.decision, sent.answerable_in) == ("open", "allow_once", ["inbox", "tab"]) and sent.sent_at
    restarted = _stored(broker=broker, ask_id="unsent")
    assert restarted.state == "open" and restarted.sent_at is None and restarted.answerable_in == ["tab"]
    assert (held.releases, unsent.releases) == (1, 1)
    assert _stored(broker=broker, ask_id="engine").state == "withdrawn"
    assert _stored(broker=broker, ask_id="page").state == "open"
    assert [event.data["reason"] for event in _events(broker=broker) if event.kind == "ask.withdrawn"] == ["Cowork restarted"]
    with pytest.raises(AskError) as resent:
        broker.answer(ask_id="ask", body={"decision": "deny"})
    assert resent.value.status_code == 409 and resent.value.body["sent_at"]
    with pytest.raises(AskError) as no_hold:
        broker.answer(ask_id="unsent", body={"decision": "allow_once"})
    assert (no_hold.value.status_code, no_hold.value.body) == (409, {"reason": "hold_lost"})
    assert broker.answered_in_tab(ask_id="unsent").state == "answered_in_tab"


def test_restart_turns_a_codex_tabs_hook_asks_tab_only_sent_ones_included(broker):
    """The held ``permission_request`` call ended with the previous process, so Codex shows its own prompt, and a
    sent answer may never have reached Codex."""
    sent, held = Hold(), Hold()
    _open(broker=broker, ask=_ask(ask_id="sent", harness="codex_tab", answerable_in=["inbox"]), hold=sent)
    _open(broker=broker, ask=_ask(ask_id="held", harness="codex_tab", session_id="other", answerable_in=["inbox"]),
          hold=held)
    question = _ask(ask_id="question", kind="question", harness="codex_tab", session_id="third",
                    questions=[AskQuestion(text="Which branch?", options=[], multi_select=False)])
    _open(broker=broker, ask=question)
    _open(broker=broker, ask=_ask(ask_id="tab", harness="codex_tab", session_id="fourth", answerable_in=["tab"]))
    # A request_user_input card opens for the tab alone, and its PostToolUse or turn end closes it.
    _open(broker=broker, ask=question.model_copy(update={"ask_id": "tab question", "session_id": "fifth",
                                                          "answerable_in": ["tab"]}))
    broker.answer(ask_id="sent", body={"decision": "allow_once"})
    assert _stored(broker=broker, ask_id="sent").sent_at is not None
    broker.recover()
    broker.recover()
    for ask_id in ("sent", "held", "question", "tab", "tab question"):
        stored = _stored(broker=broker, ask_id=ask_id)
        assert (stored.state, stored.answerable_in, stored.sent_at, stored.decision) == ("open", ["tab"], None, None)
    # Only the sent answer ended the agent's wait, so only its return puts the wait back.
    returned = [(event.data["ask_id"], event.source) for event in _events(broker=broker) if event.kind == "ask.returned"]
    assert returned == [("sent", "sidecar")]
    assert (sent.releases, held.releases) == (1, 1)
    assert not [event for event in _events(broker=broker) if event.kind == "ask.withdrawn"]
    with pytest.raises(AskError) as tab_only:
        broker.answer(ask_id="sent", body={"decision": "deny"})
    assert tab_only.value.status_code == 409


def test_the_inbox_answers_a_codex_tabs_hook_asks_in_any_order(broker):
    """Each held ``permission_request`` call is its own MCP call, so neither card waits behind the other."""
    first, second = Hold(), Hold()
    _open(broker=broker, ask=_ask(ask_id="z", harness="codex_tab", answerable_in=["inbox"]), hold=first)
    _open(broker=broker, ask=_ask(ask_id="b", harness="codex_tab", answerable_in=["inbox"]), hold=second)
    snapshot = read_factory_state(db_uri=broker.db_uri)
    assert [(ask.ask_id, ask.queue_blocked) for ask in snapshot.open_asks] == [("z", False), ("b", False)]
    assert broker.answer(ask_id="b", body={"decision": "allow_once"}).sent_at is not None
    assert (len(first.deliveries), len(second.deliveries)) == (0, 1)
    assert broker.answer(ask_id="z", body={"decision": "deny"}).sent_at is not None
    assert [answer.decision for answer in first.deliveries] == ["deny"]


def test_end_withdraws_held_ask_and_survives_replayed_late_open_but_page_question_has_own_lifetime(broker):
    hold = Hold()
    _open(broker=broker, hold=hold)
    store_findings_page(db_uri=broker.db_uri, page_id="page", owner=SCOPE["user_id"], project=SCOPE["project_id"],
                        question="Who reviews?")
    question = _ask(ask_id="page", kind="question", page_id="page", item_key="q1", line=3, questions=[
        AskQuestion(text="Who reviews?", options=[], multi_select=False),
    ])
    _open(broker=broker, ask=question, source="sidecar")
    append_event(db_uri=broker.db_uri, event=SessionEnded(
        **SCOPE, session_id="start", harness="claude_code", source="hook", data=ReasonData(reason="exit"),
    ))
    assert _open(broker=broker, ask=_ask(ask_id="late")) is None
    assert hold.releases == 1 and _stored(broker=broker).state == "withdrawn"
    assert [e.kind for e in _events(broker=broker)] == ["ask.opened", "ask.opened", "session.ended", "ask.withdrawn"]
    answer = broker.answer(ask_id="page", body={"answers": [{"index": 0, "values": [], "text": "A teammate"}]})
    assert (answer.state, answer.answer_text, answer.answer_chars) == ("answered", "A teammate", 10)
    assert "A teammate" not in repr(_events(broker=broker)[-1].data)


def test_question_shape_and_private_text_settle_with_confirmation(broker):
    hold = Hold()
    _open(broker=broker, hold=hold, ask=_ask(kind="question", questions=[
        AskQuestion(text="Which suites?", options=[AskOption(label="unit"), AskOption(label="api")], multi_select=True),
        AskQuestion(text="Details?", options=[], multi_select=False),
    ]))
    for body in [
        {"decision": "deny"}, {"answers": [{"index": 0, "values": ["missing"]}]},
        {"answers": [{"index": 0, "values": ["unit"]}, {"index": 0, "text": "detail"}]},
        {"answers": [{"index": 0, "values": ["unit"]}, {"index": 1, "text": "\ud800"}]},
    ]:
        with pytest.raises(AskError) as invalid:
            broker.answer(ask_id="ask", body=body)
        assert invalid.value.status_code == 422
    assert _stored(broker=broker).sent_at is None and not hold.deliveries
    broker.answer(ask_id="ask", body={"answers": [
        {"index": 1, "text": "private note"}, {"index": 0, "values": ["unit", "api"]},
    ]})
    record = broker.confirm(ask_id="ask")
    assert record.answer_text is None and record.answer_chars == len("private note")
    assert "private note" not in str(record.model_dump()) and "private note" not in repr(_events(broker=broker)[-1].data)
    assert "private note" in hold.deliveries[0].model_dump_json()


def test_lost_hold_falls_back_to_terminal_without_an_answer(broker):
    class Lost(Hold):
        def deliver(self, *, answer):
            raise HoldLost

    lost = Lost()
    _open(broker=broker, hold=lost)
    with pytest.raises(AskError) as refused:
        broker.answer(ask_id="ask", body={"decision": "allow_once"})
    assert refused.value.body == {"reason": "hold_lost"}
    record = _stored(broker=broker)
    assert (record.state, record.sent_at, record.decision, record.answerable_in) == ("open", None, None, ["tab"])
    assert lost.releases == 1 and not lost.deliveries


def test_an_answer_the_harness_dropped_withdraws_the_ask_once(broker):
    class Dropped(Hold):
        def deliver(self, *, answer):
            self.deliveries.append(answer)
            raise AnswerDropped

    dropped = Dropped()
    _open(broker=broker, ask=_ask(harness="codex_engine"), hold=dropped, source="engine")
    with pytest.raises(AskError) as refused:
        broker.answer(ask_id="ask", body={"decision": "allow_once"})
    assert (refused.value.status_code, refused.value.body) == (409, {"reason": "hold_lost"})
    record = _stored(broker=broker)
    assert (record.state, record.decision, record.answered_in) == ("withdrawn", None, None)
    assert dropped.releases == 1 and len(dropped.deliveries) == 1
    assert [(event.kind, event.data.get("reason")) for event in _events(broker=broker)] == [
        ("ask.opened", None), ("ask.withdrawn", "Hold lost"),
    ]
    # Nothing is left for a retry to send.
    with pytest.raises(AskError) as closed:
        broker.answer(ask_id="ask", body={"decision": "allow_once"})
    assert (closed.value.status_code, closed.value.body) == (409, {"state": "withdrawn"})
    assert len(dropped.deliveries) == 1


def test_failed_event_rolls_back_the_close_and_keeps_the_hold(broker, monkeypatch):
    hold = Hold()
    _open(broker=broker, hold=hold)
    broker.answer(ask_id="ask", body={"decision": "deny"})

    def fail(**kwargs):
        raise RuntimeError("failed event")

    monkeypatch.setattr(broker_module, "append_in_transaction", fail)
    with pytest.raises(RuntimeError, match="failed event"):
        broker.confirm(ask_id="ask")
    assert _stored(broker=broker).state == "open" and hold.releases == 0
    assert [e.kind for e in _events(broker=broker)] == ["ask.opened"]


def test_expiry_and_tool_cancellation_close_once_and_release_unchosen_waiters(broker):
    mcp, canceled, engine, anton = Hold(), Hold(), Hold(), Hold()
    _open(broker=broker, ask=_ask(ask_id="mcp", session_id="mcp", kind="question", expiry_effect="no_answer"),
          hold=mcp, source="mcp")
    _open(broker=broker, ask=_ask(ask_id="canceled"), hold=canceled)
    _open(broker=broker, ask=_ask(ask_id="engine", session_id="engine", harness="codex_engine"), hold=engine, source="engine")
    _open(broker=broker, ask=_ask(ask_id="anton", session_id="anton", harness="anton", kind="question",
                                  expiry_effect="model_told"), hold=anton, source="anton_stream")
    assert broker.expire(ask_id="mcp").state == "expired"
    assert broker.expire(ask_id="mcp").state == "expired"
    assert broker.withdraw(ask_id="canceled", reason="Tool canceled").state == "withdrawn"
    # A Codex engine's own record expires its ask, and Anton's stream expires
    # its question, never the Factory's clock.
    for owned in ("engine", "anton"):
        with pytest.raises(AskError) as refused:
            broker.expire(ask_id=owned)
        assert refused.value.status_code == 409 and _stored(broker=broker, ask_id=owned).state == "open"
    assert mcp.releases == canceled.releases == 1 and engine.releases == anton.releases == 0
    assert not mcp.deliveries and not canceled.deliveries
    assert [e.kind for e in _events(broker=broker)] == ["ask.opened"] * 4 + ["ask.expired", "ask.withdrawn"]


def test_only_a_matching_page_version_change_withdraws_the_page_question(broker):
    own = _ask(ask_id="question", kind="question", page_id="findings", item_key="q1", line=3)
    _open(broker=broker, ask=own, source="sidecar")
    for change in (
        lambda: broker.withdraw(ask_id="question", reason="Tool canceled"),
        lambda: broker.answered_in_tab(ask_id="question"),
        lambda: broker.supersede_page_question(ask_id="question", page_id="other"),
    ):
        with pytest.raises(AskError) as refused:
            change()
        assert refused.value.status_code == 409
    assert broker.supersede_page_question(ask_id="question", page_id="findings").state == "withdrawn"
    assert [e.kind for e in _events(broker=broker)] == ["ask.opened", "ask.withdrawn"]


def test_without_a_live_hook_hold_the_window_cannot_settle_an_agent_question(broker):
    _open(broker=broker, ask=_ask(kind="question", questions=[AskQuestion(text="Where?", options=[], multi_select=False)]))
    with pytest.raises(AskError) as missing:
        broker.answer(ask_id="ask", body={"answers": [{"index": 0, "text": "here"}]})
    assert missing.value.body == {"reason": "hold_lost"}
    updated = _stored(broker=broker)
    assert (updated.state, updated.sent_at, updated.answerable_in) == ("open", None, ["tab"])


def test_uncertain_delivery_never_replays_on_retry(broker):
    class Interrupted(Hold):
        def deliver(self, *, answer):
            self.deliveries.append(answer)
            raise RuntimeError("adapter disconnected after receipt")

    hold = Interrupted()
    _open(broker=broker, hold=hold)
    with pytest.raises(RuntimeError, match="disconnected after receipt"):
        broker.answer(ask_id="ask", body={"decision": "allow_once"})
    with pytest.raises(AskError) as duplicate:
        broker.answer(ask_id="ask", body={"decision": "allow_once"})
    assert duplicate.value.status_code == 409 and duplicate.value.body["sent_at"]
    assert len(hold.deliveries) == 1
    assert broker.confirm(ask_id="ask").state == "answered"


NPM_RULE = PermissionChoice(decision="allow_rule", keeps=["npm run *"], warning="editable_scripts")


@pytest.mark.parametrize("body", [
    {"decision": "allow_auto"}, {"decision": "allow_folder"}, {"decision": "allow_rule", "rule": "npm run *"},
    {"decision": "allow_once", "note": "Run the unit tests only."}, {"decision": "remember"},
])
def test_only_allow_once_deny_or_a_choice_the_card_offers_is_accepted(broker, body):
    hold = Hold()
    grant = Grant(type="command", command="npm run build", choices=[NPM_RULE])
    _open(broker=broker, ask=_ask(grant=grant), hold=hold)
    assert _stored(broker=broker).grant.choices == [NPM_RULE]
    with pytest.raises(AskError) as invalid:
        broker.answer(ask_id="ask", body=body)
    assert invalid.value.status_code == 422 and not hold.deliveries and _stored(broker=broker).sent_at is None
    broker.answer(ask_id="ask", body={"decision": "allow_rule"})
    assert [answer.decision for answer in hold.deliveries] == ["allow_rule"]


def test_a_denys_note_reaches_the_hold_and_the_ask_keeps_only_its_length(broker):
    hold = Hold()
    note = "Run the unit tests only."
    _open(broker=broker, hold=hold)
    broker.answer(ask_id="ask", body={"decision": "deny", "note": note})
    assert [(answer.decision, answer.note) for answer in hold.deliveries] == [("deny", note)]
    stored = broker.confirm(ask_id="ask")
    assert (stored.state, stored.decision) == ("answered", "deny")
    assert note not in _stored(broker=broker).model_dump_json()
    assert note not in json.dumps([event.data for event in _events(broker=broker)], default=str)


def test_replayed_and_late_adapter_holds_are_released_without_a_decision(broker):
    original, duplicate, late = Hold(), Hold(), Hold()
    _open(broker=broker, hold=original)
    _open(broker=broker, hold=duplicate)
    assert duplicate.releases == 1 and not duplicate.deliveries and original.releases == 0
    append_event(db_uri=broker.db_uri, event=SessionEnded(
        **SCOPE, session_id="start", harness="claude_code", source="hook", data=ReasonData(reason="end"),
    ))
    assert _open(broker=broker, ask=_ask(ask_id="late"), hold=late) is None
    assert late.releases == original.releases == 1 and not late.deliveries


def test_session_boundary_and_all_its_withdrawals_roll_back_together(broker, monkeypatch):
    first, second = Hold(), Hold()
    _open(broker=broker, ask=_ask(ask_id="first"), hold=first)
    _open(broker=broker, ask=_ask(ask_id="second"), hold=second)
    append_in_transaction = broker_module.append_in_transaction

    def fail_second(**kwargs):
        if kwargs["event"].data.ask_id == "second":
            raise RuntimeError("second ask failed")
        return append_in_transaction(**kwargs)

    monkeypatch.setattr(broker_module, "append_in_transaction", fail_second)
    with pytest.raises(RuntimeError, match="second ask failed"):
        append_event(db_uri=broker.db_uri, event=SessionEnded(
            **SCOPE, session_id="start", harness="claude_code", source="hook", data=ReasonData(reason="exit"),
        ))
    assert _stored(broker=broker, ask_id="first").state == _stored(broker=broker, ask_id="second").state == "open"
    assert [event.kind for event in _events(broker=broker)] == ["ask.opened", "ask.opened"]
    assert first.releases == second.releases == 0


def test_secret_question_can_only_be_answered_in_its_tab(broker):
    hold = Hold()
    opened = _open(broker=broker, source="engine", hold=hold, ask=_ask(
        kind="question", harness="codex_engine", secret=True, questions=[AskQuestion(text="Private answer?")],
    ))
    assert opened.answerable_in == ["tab"] and _stored(broker=broker).answerable_in == ["tab"]
    with pytest.raises(AskError) as refused:
        broker.answer(ask_id="ask", body={"answers": [{"index": 0, "text": "private test value"}]})
    assert refused.value.status_code == 409
    assert hold.deliveries == [] and _stored(broker=broker).answer_text is None
    assert "private test value" not in repr([event.data for event in _events(broker=broker)])


def test_deadline_is_checked_before_delivering_an_answer(broker):
    hold = Hold()
    _open(broker=broker, ask=_ask(harness="codex_tab", expiry_effect="tab_dialog", expires_at=START + timedelta(seconds=1)),
          hold=hold, source="hook")
    for _ in range(2):
        with pytest.raises(AskError) as late:
            broker.answer(ask_id="ask", body={"decision": "allow_once"})
        assert (late.value.status_code, late.value.body) == (409, {"reason": "hold_lost"})
    record = _stored(broker=broker)
    assert record.state == "open" and record.sent_at is None
    assert hold.releases == 1 and not hold.deliveries
    assert [event.kind for event in _events(broker=broker)] == ["ask.opened"] and record.answerable_in == ["tab"]


def test_the_factory_answer_refuses_an_anton_question_before_its_deadline_or_hold(broker):
    # Only Anton's chat answers its question, so even a question past its
    # deadline stays open, keeps its hold, and gets no event.
    hold = Hold()
    _open(broker=broker, ask=_ask(harness="anton", kind="question", expiry_effect="model_told",
                                  expires_at=START + timedelta(seconds=1)), hold=hold, source="anton_stream")
    for _ in range(2):
        with pytest.raises(AskError) as refused:
            broker.answer(ask_id="ask", body={"answers": [{"index": 0, "text": "Ship it"}]})
        assert (refused.value.status_code, refused.value.body) == (
            422, {"detail": "anton_answers_in_chat", "reason": "anton_answers_in_chat"},
        )
    record = _stored(broker=broker)
    assert record.state == "open" and record.sent_at is None and record.answerable_in == ["inbox", "tab"]
    assert hold.releases == 0 and not hold.deliveries
    assert [event.kind for event in _events(broker=broker)] == ["ask.opened"]


def test_an_engine_ask_past_its_deadline_still_reaches_the_engine(broker):
    hold = Hold()
    _open(broker=broker, ask=_ask(harness="codex_engine", expiry_effect="deny", expires_at=START + timedelta(seconds=1)),
          hold=hold, source="engine")
    assert [ask.ask_id for ask in read_factory_state(db_uri=broker.db_uri).open_asks] == ["ask"]
    assert broker.answer(ask_id="ask", body={"decision": "allow_once"}).sent_at is not None
    assert [answer.decision for answer in hold.deliveries] == ["allow_once"] and hold.releases == 0
    assert [event.kind for event in _events(broker=broker)] == ["ask.opened"]


def _agent_question(*, ask_id, session_id="engine"):
    """An agent's own ask_user question, as the MCP endpoint opens it."""
    return _ask(ask_id=ask_id, session_id=session_id, harness="codex_engine", kind="question", expiry_effect="no_answer",
                expires_at=datetime.now(UTC) + timedelta(minutes=10),
                questions=[AskQuestion(text="Ship it now?", options=[AskOption(label="yes"), AskOption(label="no")])])


@pytest.mark.parametrize(("grant", "queued"), [
    (Grant(type="file_write"), False),
    (Grant(type="command", command="make deploy"), True),
], ids=["tab-only-card", "inbox-card"])
def test_only_an_engine_card_the_inbox_can_answer_queues_the_agents_later_question(broker, grant, queued):
    engine, mcp = Hold(), Hold()
    card = _open(broker=broker, ask=_ask(ask_id="engine", session_id="engine", harness="codex_engine",
                                         expiry_effect="deny", grant=grant), hold=engine, source="engine")
    assert card.answerable_in == (["inbox", "tab"] if queued else ["tab"])
    _open(broker=broker, ask=_agent_question(ask_id="mcp"), hold=mcp, source="mcp")
    snapshot = read_factory_state(db_uri=broker.db_uri)
    assert [(ask.ask_id, ask.queue_blocked) for ask in snapshot.open_asks] == [("engine", False), ("mcp", queued)]
    body = {"answers": [{"index": 0, "values": ["yes"]}]}
    if not queued:
        assert broker.answer(ask_id="mcp", body=body, owner_for_mcp=lambda: "user").sent_at is not None
        assert [answer.answers[0].values for answer in mcp.deliveries] == [["yes"]]
        return
    with pytest.raises(AskError) as blocked:
        broker.answer(ask_id="mcp", body=body, owner_for_mcp=lambda: "user")
    assert (blocked.value.status_code, blocked.value.body) == (409, {"reason": "older_ask_open"})
    assert not mcp.deliveries and _stored(broker=broker, ask_id="mcp").sent_at is None


@pytest.mark.parametrize(("kind", "handoff", "queued"), [
    ("next_agent", Handoff(kind="next", flow_agent="build", report_written=True), False),
    ("sign_off", Handoff(kind="sign_off", flow_agent="build", report_written=True), True),
], ids=["next-agent-card", "sign-off-card"])
def test_only_a_hand_off_that_holds_its_agent_queues_the_agents_later_engine_approval(broker, kind, handoff, queued):
    """A next-agent card leaves its agent working, so the agent's later approval answers in the Inbox at once."""
    _open(broker=broker, ask=_ask(ask_id="gate", kind=kind, session_id="engine", harness="codex_engine",
                                  answerable_in=["inbox"], handoff=handoff), source="sidecar")
    engine = Hold()
    _open(broker=broker, ask=_ask(ask_id="engine", session_id="engine", harness="codex_engine", expiry_effect="deny",
                                  opened_at=START + timedelta(seconds=1), grant=Grant(type="command", command="make deploy")),
          hold=engine, source="engine")
    snapshot = read_factory_state(db_uri=broker.db_uri)
    assert [(ask.ask_id, ask.queue_blocked) for ask in snapshot.open_asks] == [("gate", False), ("engine", queued)]
    if queued:
        with pytest.raises(AskError) as blocked:
            broker.answer(ask_id="engine", body={"decision": "allow_once"})
        assert (blocked.value.status_code, blocked.value.body) == (409, {"reason": "older_ask_open"})
        assert not engine.deliveries
        return
    assert broker.answer(ask_id="engine", body={"decision": "allow_once"}).sent_at is not None
    assert [answer.decision for answer in engine.deliveries] == ["allow_once"]


def test_an_engine_card_the_inbox_answered_frees_the_agents_later_question_before_the_engines_record(broker):
    engine, mcp = Hold(), Hold()
    _open(broker=broker, ask=_ask(ask_id="engine", session_id="engine", harness="codex_engine", expiry_effect="deny",
                                  grant=Grant(type="command", command="make lint")), hold=engine, source="engine")
    _open(broker=broker, ask=_agent_question(ask_id="mcp"), hold=mcp, source="mcp")
    # The engine's broker took the answer. Only the engine's own record, which
    # no drain has read yet, is left to close the card.
    assert broker.answer(ask_id="engine", body={"decision": "allow_once"}).sent_at is not None
    snapshot = read_factory_state(db_uri=broker.db_uri)
    assert [(ask.ask_id, ask.state, ask.queue_blocked) for ask in snapshot.open_asks] == [
        ("engine", "open", False), ("mcp", "open", False),
    ]
    body = {"answers": [{"index": 0, "values": ["yes"]}]}
    assert broker.answer(ask_id="mcp", body=body, owner_for_mcp=lambda: "user").sent_at is not None
    assert [answer.answers[0].values for answer in mcp.deliveries] == [["yes"]]


def test_engine_openings_never_fold_the_agents_question_but_eleven_agent_questions_do(broker):
    # Twenty file writes the person answers in the agent's Chat, inside one minute.
    for number in range(20):
        ask = _ask(ask_id=f"write-{number}", session_id="engine", harness="codex_engine", expiry_effect="deny",
                   grant=Grant(type="file_write"))
        _open(broker=broker, ask=ask, source="engine")
        broker.answered_in_tab(ask_id=ask.ask_id, source="engine")
    _open(broker=broker, ask=_agent_question(ask_id="engine-agent"), hold=Hold(), source="mcp")
    for number in range(11):
        _open(broker=broker, ask=_agent_question(ask_id=f"asking-{number:02}", session_id="asking"), hold=Hold(), source="mcp")
    folded = {ask.ask_id: ask.repeatedly_asking for ask in read_factory_state(db_uri=broker.db_uri).open_asks}
    assert folded == {"engine-agent": False, **{f"asking-{number:02}": True for number in range(11)}}


def test_the_factory_clock_expires_an_mcp_question_but_never_an_engine_question(broker):
    engine, mcp = Hold(), Hold()
    question = dict(kind="question", harness="codex_engine", expiry_effect="no_answer", expires_at=START + timedelta(seconds=1),
                    questions=[AskQuestion(text="Which parser?", options=[AskOption(label="fast"), AskOption(label="strict")])])
    _open(broker=broker, ask=_ask(ask_id="engine", session_id="engine", **question), hold=engine, source="engine")
    _open(broker=broker, ask=_ask(ask_id="mcp", session_id="mcp", **question), hold=mcp, source="mcp")
    assert [ask.ask_id for ask in read_factory_state(db_uri=broker.db_uri).open_asks] == ["engine"]
    assert _stored(broker=broker, ask_id="mcp").state == "expired" and mcp.releases == 1
    # The engine's own "Question cancelled" record expires its question.
    with pytest.raises(AskError) as engine_owned:
        broker.expire(ask_id="engine")
    assert engine_owned.value.status_code == 409 and _stored(broker=broker, ask_id="engine").state == "open"
    assert broker.answer(ask_id="engine", body={"answers": [{"index": 0, "values": ["fast"]}]}).sent_at is not None
    assert [answer.answers[0].values for answer in engine.deliveries] == [["fast"]] and engine.releases == 0
    assert [(event.kind, event.data["ask_id"]) for event in _events(broker=broker)] == [
        ("ask.opened", "engine"), ("ask.opened", "mcp"), ("ask.expired", "mcp"), ("ask.opened", kept_ask_id("mcp")),
    ]


@pytest.mark.parametrize("is_other", [False, True])
def test_typed_text_reaches_a_question_with_options_only_when_it_takes_other_answers(broker, is_other):
    # This hold accepts every answer, so only the ask's own validation can refuse one.
    hold = Hold()
    _open(broker=broker, hold=hold, ask=_ask(kind="question", questions=[
        AskQuestion(text="Which parser?", options=[AskOption(label="fast"), AskOption(label="strict")], is_other=is_other),
    ]))
    body = {"answers": [{"index": 0, "text": "my own parser"}]}
    if is_other:
        assert broker.answer(ask_id="ask", body=body).sent_at is not None
        assert [answer.answers[0].text for answer in hold.deliveries] == ["my own parser"]
        return
    with pytest.raises(AskError) as refused:
        broker.answer(ask_id="ask", body=body)
    assert refused.value.status_code == 422
    assert _stored(broker=broker).sent_at is None and not hold.deliveries


def test_snapshot_settles_deadlines_and_unblocks_the_next_ask_once(broker, monkeypatch):
    holds = [Hold() for _ in range(3)]
    for hold, ask_id, harness, source, kind, effect in zip(
        holds, ("codex_engine", "mcp", "codex_tab"), ("codex_engine", "claude_code", "codex_tab"),
        ("engine", "mcp", "hook"), ("permission", "question", "permission"), ("deny", "no_answer", "tab_dialog"),
        strict=True,
    ):
        _open(broker=broker, ask=_ask(ask_id=ask_id, session_id=ask_id, harness=harness, kind=kind,
              expires_at=START + timedelta(seconds=1), expiry_effect=effect), hold=hold, source=source)
    next_hold = Hold()
    _open(broker=broker, ask=_ask(ask_id="next", session_id="mcp"), hold=next_hold, source="hook")

    snapshot = read_factory_state(db_uri=broker.db_uri)
    # The engine's ask waits for the engine's own expiry record.
    assert [(ask.ask_id, ask.source, ask.queue_blocked) for ask in snapshot.open_asks] == [
        ("codex_engine", "engine", False), ("codex_tab", "hook", False), ("next", "hook", False),
    ]
    assert [ask.answerable_in for ask in snapshot.open_asks[:2]] == [["inbox", "tab"], ["tab"]]
    # The deadline kept the expired question as a card, which the snapshot lists to its owner only.
    assert snapshot.as_of_seq == 6
    assert [hold.releases for hold in holds] == [0, 1, 1]
    assert [event.data["ask_id"] for event in _events(broker=broker) if event.kind == "ask.expired"] == ["mcp"]
    with monkeypatch.context() as patch:
        def unexpected_write(**kwargs):
            pytest.fail("ordinary snapshots should take only a read transaction")
        patch.setattr(broker_module, "write_transaction", unexpected_write)
        assert read_factory_state(db_uri=broker.db_uri) == snapshot
    broker.answer(ask_id="next", body={"decision": "deny"})
    assert [answer.decision for answer in next_hold.deliveries] == ["deny"]


def test_snapshot_deadline_rechecks_a_consumed_hold(broker):
    deadline = datetime.now(UTC) + timedelta(minutes=1)
    hold = Hold()
    _open(broker=broker, ask=_ask(kind="question", expires_at=deadline, expiry_effect="no_answer"),
          hold=hold, source="mcp")
    broker.answer(ask_id="ask", body={"answers": [{"index": 0, "text": "fast"}]}, owner_for_mcp=lambda: SCOPE["user_id"])
    # The snapshot saw an unsent ask before the writer committed delivery.
    broker.settle_deadlines(ask_ids=["ask"], now=deadline)
    assert _stored(broker=broker).sent_at is not None and hold.releases == 0
    assert broker.confirm(ask_id="ask").state == "answered"
    broker.settle_deadlines(ask_ids=["ask"], now=deadline)
    assert hold.releases == 1 and [event.kind for event in _events(broker=broker)] == ["ask.opened", "ask.answered"]


@pytest.mark.parametrize("grant", [
    None, Grant(type="file_write", paths=[]), Grant(type="network", hosts=[" "]),
    Grant(type="command", command="  "), Grant(type="mcp_tool"), Grant(type="other"),
])
def test_incomplete_permission_uses_native_prompt(broker, grant):
    hold = Hold()
    ask = _open(broker=broker, ask=_ask(grant=grant), hold=hold)
    assert ask.answerable_in == ["tab"]
    assert hold.releases == 1
    with pytest.raises(AskError) as lost:
        broker.answer(ask_id=ask.ask_id, body={"decision": "allow_once"})
    assert lost.value.body == {"reason": "hold_lost"} and not hold.deliveries


def test_permission_redacts_original_storage_and_releases_without_a_decision(broker):
    hold = Hold()
    raw = "token=illustrative-value"
    ask = _ask(summary=f"Run a task with {raw}?", grant=Grant(type="command", command=f"make test {raw}",
                                                              choices=[PermissionChoice(decision="allow_auto")]))
    _open(broker=broker, ask=ask, hold=hold)
    for stored in (_stored(broker=broker), read_factory_state(db_uri=broker.db_uri).open_asks[0]):
        assert stored.answerable_in == ["tab"]
        assert stored.grant == Grant(type="command", withheld="credential", program="make")
        assert "[redacted]" in stored.summary
        assert "illustrative-value" not in stored.model_dump_json()
    assert "illustrative-value" not in repr(_events(broker=broker)[0].data)
    with pytest.raises(AskError, match="hold_lost"):
        broker.answer(ask_id="ask", body={"decision": "allow_once"})
    assert hold.releases == 1 and hold.deliveries == []


GET_ISSUE = PermissionChoice(decision="allow_rule", keeps=["mcp__linear__get_issue"])


@pytest.mark.parametrize(("grant", "shown"), [
    # A name like ``api_key`` makes its value a credential, whatever the value reads like.
    (Grant(type="mcp_tool", tool_name="mcp__linear__get_issue", arguments=[GrantArgument(name="api_key", value="EX-1")],
           choices=[GET_ISSUE]),
     Grant(type="mcp_tool", tool_name="mcp__linear__get_issue", withheld="credential")),
    (Grant(type="command", command="echo " + "a" * GRANT_MAX_CHARS, choices=[PermissionChoice(decision="allow_auto")]),
     Grant(type="command", withheld="too_long", program="echo")),
    # A tool call that names none of its arguments isn't shown whole, so the card offers no lasting choice for it.
    (Grant(type="mcp_tool", tool_name="mcp__linear__get_issue", choices=[GET_ISSUE]),
     Grant(type="mcp_tool", tool_name="mcp__linear__get_issue")),
])
def test_a_request_the_card_cant_show_whole_offers_no_lasting_choice_and_only_its_tab_answers(broker, grant, shown):
    opened = broker.open(ask=_ask(grant=grant), hold=Hold(), source="hook", tool_name=grant.tool_name or "Bash", **SCOPE)
    assert (opened.grant, opened.answerable_in) == (shown, ["tab"])


def test_a_choice_whose_words_may_hold_a_credential_is_dropped_but_allow_once_reaches_waiter(broker):
    hold = Hold()
    opened = _open(broker=broker, ask=_ask(grant=Grant(type="command", command="make test", choices=[
        PermissionChoice(decision="allow_rule", keeps=["make test token=illustrative-value"]),
        PermissionChoice(decision="allow_auto"),
    ])), hold=hold)
    assert opened.grant.choices == [PermissionChoice(decision="allow_auto")] and "inbox" in opened.answerable_in
    with pytest.raises(AskError) as invalid:
        broker.answer(ask_id="ask", body={"decision": "allow_rule"})
    assert invalid.value.status_code == 422
    broker.answer(ask_id="ask", body={"decision": "allow_once"})
    assert [answer.decision for answer in hold.deliveries] == ["allow_once"]


def test_writer_owned_library_question_opens_and_settles_without_a_harness(broker):
    store_findings_page(db_uri=broker.db_uri, page_id="findings", owner=SCOPE["user_id"], project=SCOPE["project_id"],
                        writer="writer", question="Who reviews?")
    opened = _open(broker=broker, ask=_ask(kind="question", session_id="writer", harness=None,
        page_id="findings", item_key="q1", line=3, summary="Who reviews?"), source="sidecar")
    assert opened.questions == [AskQuestion(text="Who reviews?")] and opened.session_id == "writer"
    result = broker.answer(ask_id=opened.ask_id, body={"answers": [{"index": 0, "text": "Jo"}]})
    assert result.answer_text == "Jo" and result.session_id == "writer"
    opening, closing = _events(broker=broker)
    assert opening.data["session_id"] == "writer"
    assert [event.kind for event in (opening, closing)] == ["ask.opened", "ask.answered"]
    assert all(event.session_id is None and event.harness is None for event in (opening, closing))


#: The sub-issues' card, which Cowork opens at the split's approval, and the card of an update the agent called for.
SUB_ISSUES = LinearPartsCard(team="ENG", priority=2, parent="ENG-12",
                             parts=[LinearPart(label="a", title="Retry the sync job", description="Part a of ENG-12.")])
UPDATE = LinearUpdateCard(team="ENG", issue="ENG-12",
                          changes=[LinearTextChange(label="status", before="Todo", after="Done")])


def _open_linear(*, broker, card: LinearCard, source, harness="claude_code", opened_at=START):
    """Open a Linear ask as ``linear_writes`` does: its card, then the private record its answer needs."""
    _open(broker=broker, source=source, ask=_ask(
        ask_id="linear", kind="reaches_people", harness=harness, opened_at=opened_at, summary="Write to Linear",
        grant=Grant(type="mcp_tool", tool_name="mcp__cowork__linear_issue_create"), linear_write=card,
    ))
    with write_transaction(db_uri=broker.db_uri) as db:
        db.get(AskRow, "linear").linear_binding = LinearBinding(
            fingerprint="request", connection="tracker", team="ENG", launch=1, hook=False, priority=2,
        ).model_dump(mode="json")


@pytest.mark.parametrize(("card", "source", "queued"), [(SUB_ISSUES, "sidecar", False), (UPDATE, "mcp", True)],
                         ids=["sub-issues-card", "tool-call-card"])
def test_only_a_linear_card_that_holds_its_agent_queues_the_agents_later_question(broker, card, source, queued):
    """Build works on beside the sub-issues' card, so the Inbox answers a question it asks meanwhile at once. A
    Claude Code permission dialog waits behind neither card."""
    _open_linear(broker=broker, card=card, source=source)
    hold, permission = Hold(), Hold()
    _open(broker=broker, ask=_hook_question(ask_id="later", opened_at=START + timedelta(seconds=1)), hold=hold)
    _open(broker=broker, ask=_ask(ask_id="permission", opened_at=START + timedelta(seconds=2)), hold=permission,
          hook_match=_dialog())
    assert _queue(broker=broker) == [
        ("linear", False, None), ("later", queued, "linear" if queued else None), ("permission", False, None),
    ]
    assert broker.answer(ask_id="permission", body={"decision": "allow_once"}).sent_at is not None
    assert [answer.decision for answer in permission.deliveries] == ["allow_once"]
    if queued:
        with pytest.raises(AskError) as blocked:
            broker.answer(ask_id="later", body=PICK_FAST)
        assert (blocked.value.status_code, blocked.value.body) == (409, {"reason": "older_ask_open"})
        assert not hold.deliveries
        return
    assert broker.answer(ask_id="later", body=PICK_FAST).sent_at is not None
    assert len(hold.deliveries) == 1


@pytest.mark.parametrize(("card", "source", "queued"), [(SUB_ISSUES, "sidecar", False), (UPDATE, "mcp", True)],
                         ids=["sub-issues-card", "tool-call-card"])
def test_a_linear_card_a_tool_call_holds_waits_behind_the_agents_older_ask(broker, card, source, queued):
    _open(broker=broker, ask=_hook_question(ask_id="ask"), hold=Hold())
    _open_linear(broker=broker, card=card, source=source, opened_at=START + timedelta(seconds=1))
    assert _queue(broker=broker) == [("ask", False, None), ("linear", queued, "ask" if queued else None)]
    if queued:
        for decision in ("allow_once", "deny"):
            with pytest.raises(AskError) as blocked:
                broker.answer(ask_id="linear", body={"decision": decision}, owner_for_mcp=lambda: "user")
            assert (blocked.value.status_code, blocked.value.body) == (409, {"reason": "older_ask_open"})
        assert _stored(broker=broker, ask_id="linear").state == "open"
        broker.answer(ask_id="ask", body=PICK_FAST)
    answered = broker.answer(ask_id="linear", body={"decision": "deny"}, owner_for_mcp=lambda: "user")
    assert (answered.state, answered.decision) == ("answered", "not_now")


@pytest.mark.parametrize("harness", ["claude_code", "codex_engine"])
@pytest.mark.parametrize("stop", ["relaunch", "interruption", "restart"])
def test_the_sub_issues_card_outlives_the_turn_and_the_process_it_opened_beside(broker, harness, stop):
    """Only the split's approval opens the card, and the agent's next turn or process asks for the same parts."""
    scope = dict(**SCOPE, session_id="start", harness=harness, work_item_id="item")
    source = "engine" if harness == "codex_engine" else "hook"

    def launch():
        append_event(db_uri=broker.db_uri, event=SessionLaunching(
            **scope, source="launcher", at=START,
            data=SessionLaunchingData(name="Build", flow_agent="build", mode="manual"),
        ))

    launch()
    append_event(db_uri=broker.db_uri, event=SessionStarted(
        **scope, source=source, harness_session_id="build", at=START, data=SessionStartedData(cwd="/repo")))
    append_event(db_uri=broker.db_uri, event=TurnStarted(
        **scope, source=source, harness_session_id="build", at=START,
        data=TurnStartedData(turn_index=0, opened_by="user")))
    _open_linear(broker=broker, card=SUB_ISSUES, source="sidecar", harness=harness)
    assert _open(broker=broker, source=source, hold=Hold(), ask=_ask(
        ask_id="held", harness=harness, opened_at=START + timedelta(seconds=1)))
    if stop == "relaunch":
        launch()
    elif stop == "interruption":
        append_event(db_uri=broker.db_uri, event=Interrupted(
            **scope, source="engine" if harness == "codex_engine" else "launcher", harness_session_id="build",
            data=InterruptedData()))
    else:
        broker.recover()
    held = _stored(broker=broker, ask_id="held")
    if stop == "restart" and harness == "claude_code":
        assert (held.state, held.answerable_in) == ("open", ["tab"])
    else:
        assert held.state == "withdrawn"
    card = _stored(broker=broker, ask_id="linear")
    assert (card.state, card.answerable_in) == ("open", ["inbox", "tab"])


@pytest.mark.parametrize(("source", "reason"), [
    ("launcher", END_AGENT_REASON), ("launcher", "process_exit"), ("hook", "prompt_input_exit"),
])
def test_an_agents_end_withdraws_its_sub_issues_card(broker, source, reason):
    _open_linear(broker=broker, card=SUB_ISSUES, source="sidecar")
    append_event(db_uri=broker.db_uri, event=SessionEnded(
        **SCOPE, session_id="start", harness="claude_code", source=source, data=ReasonData(reason=reason)))
    assert _stored(broker=broker, ask_id="linear").state == "withdrawn"


def test_a_process_that_ran_no_agent_leaves_the_sub_issues_card_until_the_user_ends_the_agent(broker):
    _open_linear(broker=broker, card=SUB_ISSUES, source="sidecar", harness="codex_tab")

    def withdrawn_by(reason):
        with write_transaction(db_uri=broker.db_uri) as db:
            return broker_module.withdraw_for_session_event(session=db, keeps_sign_off=True, event=SessionEnded(
                **SCOPE, session_id="start", harness="codex_tab", source="launcher", data=ReasonData(reason=reason)))

    assert withdrawn_by("process_exit") == []
    assert _stored(broker=broker, ask_id="linear").state == "open"
    assert withdrawn_by(END_AGENT_REASON) == ["linear"]


async def test_a_relaunched_build_creates_its_sub_issues_from_the_card_it_left_open(
    caller, factory_work_item_project, provider,  # noqa: F811
):
    item, scope, session_id, token, client = world(caller, factory_work_item_project, agent="build")
    await mcp.library_call(client, token, "step_done", agent_step="plan", summary="Build both", parts=PARTS)
    with write_transaction(db_uri=scope.db_uri) as db:
        plan = db.exec(select(AskRow).where(AskRow.session_id == session_id, AskRow.kind == "plan_review")).one()
        settle_in_transaction(session=db, row=plan, decision="approve_review_edits", source="window",
                              answered_in="inbox")
        row = db.get(FactoryWorkItemRow, item.id)
        row.sources = [provider.issue("ENG-12").model_dump()]
        row.parts = [{**part, "state": "proposed"} for part in PARTS]
        linear_writes.open_linear_parts(db=db, scope=scope, session_id=session_id)

    # The launcher records the same session's next launch, as a restore after Cowork quits does.
    scope = replace(scope, launch_seq=mcp.launch(scope, session_id, session_id).row.seq)
    card, = (row for row in asks(scope) if row.linear_write and row.state == "open")
    ask_answer(scope, card.ask_id, decision="allow_once")
    part = LinearCreateInput(parent="ENG-12", part_label="a", title="Agent text", description="Ignored")
    assert (await call(scope, session_id, part))["id"]
    assert [created["title"] for created in provider.created] == ["Build a"]


def test_ended_session_keeps_its_sidecar_handoff(broker):
    append_event(db_uri=broker.db_uri, event=SessionEnded(
        **SCOPE, session_id="start", harness="claude_code", source="hook", data=ReasonData(reason="exit"),
    ))
    assert _open(broker=broker, ask=_ask(ask_id="late")) is None
    handoff = _open(broker=broker, ask=_ask(ask_id="next", kind="next_agent"), source="sidecar")
    assert handoff and handoff.state == "open" and handoff.session_id == "start"


def test_only_the_matching_generation_can_open_after_relaunch(broker):
    def launch():
        return append_event(db_uri=broker.db_uri, event=SessionLaunching(
            **SCOPE, session_id="start", harness="claude_code", source="launcher",
            data=SessionLaunchingData(name="Build", flow_agent="build", mode="manual"),
        )).row.seq

    first, latest = launch(), launch()
    assert _open(broker=broker, launch_seq=first) is None
    assert _open(broker=broker) is None
    assert _open(broker=broker, launch_seq=latest).ask_id == "ask"


@pytest.mark.parametrize("reason", ["interrupt", "interrupted", "failed", None], ids=["cancel", "shutdown", "failure", "interrupted-event"])
def test_interrupted_engine_releases_the_turn_and_admits_its_followup(broker, reason):
    scope = dict(**SCOPE, session_id="engine", harness="codex_engine", source="engine")

    def event(value):
        return append_event(db_uri=broker.db_uri, event=value).row

    def engine_ask(ask_id, when, hold=None, **options):
        return _open(broker=broker, source="engine", hold=hold, ask=_ask(
            ask_id=ask_id, session_id="engine", harness="codex_engine", opened_at=when,
        ), **options)

    old_start = event(TurnStarted(**scope, at=START, data=TurnStartedData(turn_index=0, opened_by="user")))
    hold = Hold()
    assert engine_ask("old", START, hold)
    end = TurnEnded(**scope, data=TurnEndedData(turn_index=0, reason=reason or "interrupt"))
    event(end if reason else Interrupted(**scope, data=InterruptedData()))
    assert _stored(broker=broker, ask_id="old").state == "withdrawn" and hold.releases == 1
    withdrawn, = (e.data["reason"] for e in _events(broker=broker) if e.kind == "ask.withdrawn")
    assert withdrawn == ("Agent failed" if reason == "failed" else "Agent interrupted")
    assert engine_ask("late", START) is None
    new_start = event(TurnStarted(**scope, data=TurnStartedData(turn_index=1, opened_by="user")))
    assert engine_ask("late", START, turn_seq=old_start.seq) is None
    assert engine_ask("late", START) is None
    fresh = engine_ask("new", new_start.at, turn_seq=new_start.seq)
    assert fresh and fresh.state == "open"
    event(end)  # A delayed end for the first turn must not withdraw the new ask.
    assert _stored(broker=broker, ask_id="new").state == "open"


@pytest.mark.parametrize("terminal", ["interrupt", "interrupted", "failed", "failed_event", "interrupted_event"])
def test_only_the_current_engine_turn_can_release_or_refuse_a_permission(broker, terminal):
    scope = dict(**SCOPE, session_id="engine", harness="codex_engine", work_item_id="item")
    launch_data = SessionLaunchingData(name="Build", flow_agent="build", mode="manual")

    def append(value):
        return append_event(db_uri=broker.db_uri, event=value).row

    def launch(harness_id, when):
        generation = append(SessionLaunching(**scope, source="launcher", at=when, data=launch_data))
        append(SessionStarted(**scope, source="engine", harness_session_id=harness_id, at=when,
                              data=SessionStartedData(cwd="/repo")))
        turn = append(TurnStarted(**scope, source="engine", harness_session_id=harness_id, at=when,
                                  data=TurnStartedData(turn_index=0, opened_by="user")))
        return generation.seq, turn.seq

    def end(key, harness_id, when, *, turn_index=0, **overrides):
        fields = {**scope, "source": "engine", "harness_session_id": harness_id, "at": when,
                  "source_event_id": key, **overrides}
        if terminal == "failed_event":
            return Failed(**fields, data=FailedData(reason="engine_error"))
        if terminal == "interrupted_event":
            return Interrupted(**fields, data=InterruptedData())
        return TurnEnded(**fields, data=TurnEndedData(turn_index=turn_index, reason=terminal))

    def ask(ask_id, turn, hold=None):
        return _open(broker=broker, source="engine", hold=hold, launch_seq=current_launch, turn_seq=turn,
                     ask=_ask(ask_id=ask_id, session_id="engine", harness="codex_engine", opened_at=now))

    launch("old", START)
    now = START + timedelta(seconds=10)
    current_launch, current_turn = launch("current", now)
    hold = Hold()
    assert ask("live", current_turn, hold)
    for stale in (
        end("wrong-conversation", "old", now),
        end("previous-generation", None, START),
        end("wrong-source", "current", now, source="otel"),
        end("wrong-item", "current", now, work_item_id="elsewhere"),
    ):
        append(stale)
    if terminal in {"interrupt", "interrupted", "failed"}:
        append(end("different-turn", "current", now, turn_index=9))
    snapshot = read_factory_state(db_uri=broker.db_uri)
    assert (snapshot.sessions[0].state, [entry.ask_id for entry in snapshot.open_asks]) == ("needs_you", ["live"])
    assert hold.releases == 0
    assert ask("second", current_turn)

    current_end = end("current-end", "current", now)
    append(current_end)
    before_retry = read_factory_state(db_uri=broker.db_uri)
    assert before_retry.open_asks == []
    assert before_retry.sessions[0].state == {
        "interrupt": "stopped", "failed": "failed", "failed_event": "failed",
        "interrupted": "interrupted", "interrupted_event": "interrupted",
    }[terminal]
    append(current_end)
    assert read_factory_state(db_uri=broker.db_uri) == before_retry
    assert _stored(broker=broker, ask_id="live").state == "withdrawn"
    assert hold.releases == 1 and hold.deliveries == []
    delayed_hold = Hold()
    assert ask("delayed", current_turn, delayed_hold) is None
    assert delayed_hold.releases == 1

    followup = append(TurnStarted(**scope, source="engine", at=now + timedelta(seconds=2),
                                  harness_session_id="current", data=TurnStartedData(turn_index=1, opened_by="user")))
    assert ask("fresh", followup.seq)
    assert read_factory_state(db_uri=broker.db_uri).sessions[0].state == "needs_you"


def test_waiter_cleanup_continues_if_the_first_adapter_disconnected(broker, caplog):
    class Gone(Hold):
        def release(self):
            raise RuntimeError("waiter disconnected")
    second = Hold()
    _open(broker=broker, ask=_ask(ask_id="one"), hold=Gone())
    _open(broker=broker, ask=_ask(ask_id="two"), hold=second)
    append_event(db_uri=broker.db_uri, event=SessionEnded(
        **SCOPE, session_id="start", harness="claude_code", source="hook", data=ReasonData(reason="exit"),
    ))
    assert second.releases == 1
    assert [event.kind for event in _events(broker=broker)][-2:] == ["ask.withdrawn", "ask.withdrawn"]
    assert any(getattr(record, "operation", None) == "release_ask_hold" for record in caplog.records)


def test_replay_uses_recorded_opening_sequence_when_the_event_id_was_truncated(broker):
    original_id = "a" * 9000
    _open(broker=broker, ask=_ask(ask_id=original_id), source_event_id="source")
    assert _events(broker=broker)[0].data["ask_id"] != original_id
    assert _open(broker=broker, ask=_ask(ask_id="retry"), source_event_id="source").ask_id == original_id


def test_confirmed_wait_ends_at_the_window_decision(broker):
    _open(broker=broker, hold=Hold())
    sent = broker.answer(ask_id="ask", body={"decision": "allow_once"})
    settled = broker.confirm(ask_id="ask")
    assert settled.answered_at > sent.sent_at
    assert settled.waited_seconds == (sent.sent_at - sent.opened_at).total_seconds()
    assert _events(broker=broker)[-1].data["waited_seconds"] == settled.waited_seconds


def test_open_session_asks_reads_one_agents_open_asks_oldest_first(broker):
    """The one query an agent's end and End agent's close check share."""
    _open(broker=broker, ask=_ask(ask_id="later", opened_at=START + timedelta(seconds=2)))
    _open(broker=broker, ask=_ask(ask_id="first"))
    _open(broker=broker, ask=_ask(ask_id="closed", opened_at=START + timedelta(seconds=1)))
    broker.withdraw(ask_id="closed", reason="Answered in the terminal")
    _open(broker=broker, ask=_ask(ask_id="other-agent", session_id="other"))
    _open(broker=broker, ask=_ask(ask_id="other-harness", harness="codex_engine"), source="engine")
    with read_transaction(db_uri=broker.db_uri) as db:
        asks = broker_module.open_session_asks(session=db, **SCOPE, session_id="start", harness="claude_code")
    assert [ask.ask_id for ask in asks] == ["first", "later"]
