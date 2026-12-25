"""Desktop main's screen reads and the sidecar's answer times: a writer's idle screen after a sidecar
restart takes a send, a take-back with the screen's evidence returns its send and ends a turn the key
put back, a prompt whose hook started before a take-back key never reads the send that key returned,
and a prompt's relay and a turn end's drain fall when the sidecar answers the hook."""

import json
from datetime import UTC, datetime, timedelta

import pytest
from sqlmodel import col, select

from cowork.factory import claude_agent_view, hooks
from cowork.factory.claude_agent_view import record_sidecar_restart
from cowork.factory.claude_hook_adapter import store_hook_with_permissions
from cowork.factory.event_stream import append_event
from cowork.factory.events import AdapterDegraded, AdapterDegradedData
from cowork.factory.hook_inputs import HOOK_INPUT
from cowork.factory.models import FactoryEventRow, FactorySessionRow
from cowork.factory.session_state import SessionProjection
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_tray_joins import (
    IDLE,
    MARGIN,
    OTHER,
    _delivery,
    _projection,
    _prompt,
    _queues,
    _ran,
    _read_at_a_fresh_prompt,
    _send,
    _stored_at,
    _typed_send,
    _working_send,
    writer,  # noqa: F401
)
from tests.factory.tray_setup import MAIN, OWNER, PROJECT, WRITER, add_note, hook, send, set_state, written


def _restarted(*, factory_home, monkeypatch) -> None:
    """The sidecar restarts while the writer's tab runs: the writer's row
    reads its state from the agent list until its next hook."""
    monkeypatch.setattr(claude_agent_view, "_trackers", {})
    record_sidecar_restart(db_uri=factory_home.db_uri, now=datetime.now(UTC))
    shown = _projection(factory_home=factory_home)
    assert (shown.watch_level, shown.watch_cause) == ("agent_list", "sidecar_restarted")


def _send_with(*, library_api, page_id: str, screen: tuple[str, str] | None) -> dict:
    """A send with desktop main's read of a tab: the turn it read and the tab's session."""
    turn, session_id = screen if screen is not None else (None, WRITER)
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)],
                  screen_turn=turn, screen_session=session_id)
    assert answer.status_code == 200, answer.text
    return answer.json()


@pytest.mark.parametrize("state", ["idle", "working"])
def test_after_a_restart_the_writers_idle_screen_takes_the_send(
    *, factory_home, library_api, writer, monkeypatch, state,
):
    page_id, _ = writer
    _restarted(factory_home=factory_home, monkeypatch=monkeypatch)
    set_state(db_uri=factory_home.db_uri, state=state, watch_level="agent_list")
    answer = _send_with(library_api=library_api, page_id=page_id, screen=("idle", WRITER))
    assert (answer["delivered"], answer["writer_state"]) == ("to_type", "idle")


@pytest.mark.parametrize("screen", [None, ("working", WRITER), ("idle", OTHER)])
def test_after_a_restart_a_send_without_the_writers_idle_screen_holds(
    *, factory_home, library_api, writer, monkeypatch, screen,
):
    page_id, _ = writer
    _restarted(factory_home=factory_home, monkeypatch=monkeypatch)
    answer = _send_with(library_api=library_api, page_id=page_id, screen=screen)
    assert (answer["delivered"], answer["reason"]) == ("queued", "no_input_state")


def _watch_cause(*, factory_home, cause: str) -> None:
    with write_transaction(db_uri=factory_home.db_uri) as session:
        row = session.get(FactorySessionRow, WRITER)
        projection = SessionProjection.model_validate(row.projection)
        row.projection = projection.model_copy(update={"watch_cause": cause}).model_dump(mode="json")
        session.add(row)


@pytest.mark.parametrize("case", ["blocking_ask", "needs_you", "no_hooks"])
def test_an_idle_screen_lifts_no_other_unknown_of_the_writers_state(
    *, factory_home, library_api, writer, monkeypatch, case,
):
    """An open ask, a dialog the agent list shows, or hooks that never reach
    the sidecar leave more unknown than the restart, so the send holds."""
    page_id, _ = writer
    _restarted(factory_home=factory_home, monkeypatch=monkeypatch)
    if case == "blocking_ask":
        set_state(db_uri=factory_home.db_uri, state="working", watch_level="agent_list", blocking=True)
    elif case == "needs_you":
        set_state(db_uri=factory_home.db_uri, state="needs_you", watch_level="agent_list")
    else:
        _watch_cause(factory_home=factory_home, cause="no_hooks")
    answer = _send_with(library_api=library_api, page_id=page_id, screen=("idle", WRITER))
    assert answer["delivered"] == "queued"


def _take_back(*, library_api, send_id: str, at: datetime, evidence: str | None):
    body = {"result": "taken_back", "at": at.isoformat()}
    if evidence is not None:
        body["evidence"] = evidence
    return library_api.post(_delivery(send_id=send_id), json=body, headers=MAIN)


def _drained_read(*, factory_home, library_api, page_id: str, capability, start: datetime) -> tuple[dict, datetime]:
    """A send queued under the writer's turn ``p-1`` and read at the Stop that drained it; the drain's time."""
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    drained = start + timedelta(seconds=20)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=drained)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    return answer, drained


@pytest.mark.parametrize(("evidence", "state"), [(None, "read"), ("queued", "returned")])
def test_the_screens_queued_evidence_returns_a_send_the_drain_read(
    *, factory_home, library_api, writer, evidence, state,
):
    """The key came after the drain and its margin by the sidecar's times,
    but the screen still showed the message queued at the key."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer, drained = _drained_read(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                    capability=capability, start=start)
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=drained + MARGIN + timedelta(seconds=1),
                       evidence=evidence)
    assert (taken.status_code, taken.json()["state"]) == (200, state)


@pytest.mark.parametrize(("evidence", "state"), [(None, "typed"), ("queued", "returned")])
def test_the_screens_evidence_returns_a_typed_send_no_prompt_holds_at_an_idle_writer(
    *, factory_home, library_api, writer, evidence, state,
):
    page_id, _ = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=datetime.now(UTC), evidence=evidence)
    assert (taken.status_code, taken.json()["state"]) == (200, state)


def test_the_screens_evidence_leaves_an_answered_send_as_it_stands(*, factory_home, library_api, writer):
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _read_at_a_fresh_prompt(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                     capability=capability, at=start)
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run late.", prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=start + timedelta(seconds=6),
                       evidence="fresh")
    assert (taken.status_code, taken.json()["state"]) == (200, "answered")


@pytest.mark.parametrize("result", ["written", "queued", "tab_gone"])
def test_evidence_comes_only_with_a_take_back(*, factory_home, library_api, writer, result):
    page_id, _ = writer
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    fields = {"written": {"entered_at": datetime.now(UTC).isoformat()}, "queued": {"reason": "input_not_clear"}}
    body = {"result": result, "evidence": "queued", **fields.get(result, {})}
    refused = library_api.post(_delivery(send_id=answer["send_id"]), json=body, headers=MAIN)
    assert (refused.status_code, refused.json()["detail"]) == (422, "invalid_argument")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "sending"


def _sidecar_ends(*, factory_home) -> list[dict]:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        rows = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "turn.ended", FactoryEventRow.source == "sidecar",
        ).order_by(col(FactoryEventRow.seq))).all()
    keys = ("turn_index", "reason", "phantom", "restored")
    return [{key: row.data[key] for key in keys if key in row.data} for row in rows]


def test_fresh_evidence_ends_the_turn_whose_prompt_the_key_put_back(*, factory_home, library_api, writer):
    """The user's Esc came while the prompt's hooks still ran, so Claude Code
    fired no Interrupt and runs nothing. The screen showed nothing of the
    turn at the key, so the turn ends and the writer's next prompt runs at
    once."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _read_at_a_fresh_prompt(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                     capability=capability, at=start)
    key = start + timedelta(seconds=3)
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=key, evidence="fresh")
    assert (taken.status_code, taken.json()["state"], taken.json()["reason"]) == (200, "returned", "taken_back")
    assert _sidecar_ends(factory_home=factory_home) == [{"turn_index": 2, "reason": "unknown", "restored": True}]
    assert _stored_at(factory_home=factory_home, kind="turn.ended") == key
    assert _projection(factory_home=factory_home).state == "idle"
    hook(capability=capability, kind="UserPromptSubmit", prompt="Next step.", prompt_id="p-2",
         received_at=start + timedelta(seconds=10))
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)["Next step."] == IDLE


@pytest.mark.parametrize("case", ["tool_step", "queued", "ended"])
def test_fresh_evidence_returns_the_send_but_ends_no_turn_that_showed_work_or_holds_a_queue(
    *, factory_home, library_api, writer, case,
):
    """A tool step shows the turn ran, a prompt queued under it runs after
    it, and an Interrupt already ended it."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _read_at_a_fresh_prompt(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                     capability=capability, at=start)
    if case == "tool_step":
        _ran(capability=capability, prompt_id="p-1", call="test", received_at=start + timedelta(seconds=2))
    elif case == "queued":
        hook(capability=capability, kind="UserPromptSubmit", prompt="Then the lint.", prompt_id="p-1",
             received_at=start + timedelta(seconds=2))
    else:
        hook(capability=capability, kind="Interrupt", reason="stop", source="user", via="terminal", prompt_id="p-1",
             received_at=start + timedelta(seconds=2))
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=start + timedelta(seconds=3),
                       evidence="fresh")
    assert (taken.status_code, taken.json()["state"]) == (200, "returned")
    assert _sidecar_ends(factory_home=factory_home) == []


def test_a_key_while_the_sidecar_answers_the_prompts_hook_returns_the_send(*, factory_home, library_api, writer):
    """Claude Code waits for the relay's answer before it runs the prompt,
    so a key that lands while the sidecar still handles the hook puts the
    prompt back in the input, though it came after the hook's receipt."""
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    received = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=received, answered_after=1.5)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert stored.state == "read"
    assert received + timedelta(seconds=1.5) <= stored.relayed_at < received + timedelta(seconds=3)
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=received + timedelta(seconds=0.5),
                       evidence=None)
    assert (taken.status_code, taken.json()["state"]) == (200, "returned")


def test_a_queue_drains_when_the_sidecar_answers_the_stop(*, factory_home, library_api, writer):
    """Claude Code drains its queue only once the Stop's hooks return, so a
    key after the Stop's receipt and its margin but before its answer and
    the margin still takes the queued message back."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    received = start + timedelta(seconds=20)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=received, answered_after=3)
    ended = _stored_at(factory_home=factory_home, kind="turn.ended")
    assert received + timedelta(seconds=3) <= ended < received + timedelta(seconds=4)
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)[_prompt(answer=answer)] == (
        True, ended,
    )
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).read_at == ended
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=received + MARGIN + timedelta(seconds=2),
                       evidence=None)
    assert (taken.status_code, taken.json()["state"]) == (200, "returned")


def _no_hooks(*, factory_home) -> None:
    """The agent list found the writer's hooks never reach the sidecar."""
    append_event(db_uri=factory_home.db_uri, event=AdapterDegraded(
        user_id=OWNER, project_id=PROJECT, work_item_id="wi_12", session_id=WRITER, harness="claude_code",
        source="agent_view", at=datetime.now(UTC),
        data=AdapterDegradedData(reason="no_hooks", watch_level="agent_list"),
    ))
    shown = _projection(factory_home=factory_home)
    assert (shown.watch_level, shown.watch_cause) == ("agent_list", "no_hooks")


def test_a_restart_keeps_an_earlier_cause_so_an_idle_screen_still_holds(
    *, factory_home, library_api, writer, monkeypatch,
):
    """The writer's hooks never reach the sidecar, so a restart's idle screen
    can't say the hooks' state is the only unknown."""
    page_id, _ = writer
    _no_hooks(factory_home=factory_home)
    monkeypatch.setattr(claude_agent_view, "_trackers", {})
    record_sidecar_restart(db_uri=factory_home.db_uri, now=datetime.now(UTC))
    shown = _projection(factory_home=factory_home)
    assert (shown.watch_level, shown.watch_cause) == ("agent_list", "no_hooks")
    answer = _send_with(library_api=library_api, page_id=page_id, screen=("idle", WRITER))
    assert (answer["delivered"], answer["reason"]) == ("queued", "no_input_state")


def _sent_and_entered(*, factory_home, library_api, page_id: str, entered: datetime) -> dict:
    """A send desktop main typed for the idle writer and pressed Enter on at ``entered``."""
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert answer["delivered"] == "to_type", answer
    report = library_api.post(_delivery(send_id=answer["send_id"]), json=written(entered_at=entered), headers=MAIN)
    assert report.json()["state"] == "typed"
    return answer


def _turn_index(*, factory_home, prompt_id: str) -> int:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        return session.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "turn.started", FactoryEventRow.prompt_id == prompt_id,
        )).one().data["turn_index"]


@pytest.mark.parametrize(("evidence", "ends"), [("fresh", True), ("restored", True), ("queued", False)])
def test_a_prompt_whose_hook_started_before_the_key_never_reads_the_send_the_key_returned(
    *, factory_home, library_api, writer, evidence, ends,
):
    """Live on Claude Code 2.1.337: the user's Esc came 50 ms after Cowork's
    Enter, while the prompt's hooks still ran, and the relay's post reached
    the sidecar after desktop main's report of the key. Claude Code put the
    message back in the input and runs nothing. The prompt's hook started
    before the key, so it reads nothing; with the screen's word that the key
    put it back, its turn ends as it lands, and the writer's next prompt runs
    at once."""
    page_id, capability = writer
    entered = datetime.now(UTC)
    answer = _sent_and_entered(factory_home=factory_home, library_api=library_api, page_id=page_id, entered=entered)
    key = entered + timedelta(milliseconds=50)
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=key, evidence=evidence)
    assert (taken.status_code, taken.json()["state"], taken.json()["reason"]) == (200, "returned", "taken_back")
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=key + timedelta(milliseconds=80), started_at=entered + timedelta(milliseconds=20))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reason, stored.reading_turn_index) == ("returned", "taken_back", None)
    turn = _turn_index(factory_home=factory_home, prompt_id="p-1")
    assert _sidecar_ends(factory_home=factory_home) == (
        [{"turn_index": turn, "reason": "unknown", "restored": True}] if ends else []
    )
    if ends:
        assert _projection(factory_home=factory_home).state == "idle"
        hook(capability=capability, kind="UserPromptSubmit", prompt="Next step.", prompt_id="p-2",
             received_at=key + timedelta(seconds=5))
        assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)["Next step."] == IDLE


@pytest.mark.parametrize("evidence", ["fresh", "restored"])
def test_a_prompt_whose_hook_started_after_the_key_reads_the_send_again(
    *, factory_home, library_api, writer, evidence,
):
    """The user submitted the message the key put back: that prompt's hook
    started after the key, so it reads the send and runs."""
    page_id, capability = writer
    entered = datetime.now(UTC)
    answer = _sent_and_entered(factory_home=factory_home, library_api=library_api, page_id=page_id, entered=entered)
    key = entered + timedelta(milliseconds=50)
    _take_back(library_api=library_api, send_id=answer["send_id"], at=key, evidence=evidence)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=key + timedelta(seconds=3), started_at=key + timedelta(seconds=2.9))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    assert _sidecar_ends(factory_home=factory_home) == []
    assert _projection(factory_home=factory_home).state == "working"


def test_the_prompt_keeps_its_hooks_start_and_never_one_after_its_receipt(*, factory_home, library_api, writer):
    page_id, capability = writer
    received = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Check the clocks.", prompt_id="p-1",
         received_at=received, started_at=received - timedelta(milliseconds=30))
    hook(capability=capability, kind="Stop", last_assistant_message="Checked.", prompt_id="p-1",
         received_at=received + timedelta(seconds=1))
    hook(capability=capability, kind="UserPromptSubmit", prompt="Check them again.", prompt_id="p-2",
         received_at=received + timedelta(seconds=2), started_at=received + timedelta(seconds=9))
    with read_transaction(db_uri=factory_home.db_uri) as session:
        started = {row.prompt_id: row.data.get("hook_started_at") for row in session.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "turn.started", FactoryEventRow.source == "hook",
        ).order_by(col(FactoryEventRow.seq))).all()}
    assert datetime.fromisoformat(started["p-1"]) == received - timedelta(milliseconds=30)
    # The relay can't start after the sidecar received its post; one that
    # says so counts from the receipt, and a prompt with no start keeps none.
    assert datetime.fromisoformat(started["p-2"]) == received + timedelta(seconds=2)
    assert started["p-0"] is None


@pytest.mark.parametrize("value", ["2026-12-07T09:00:00", "yesterday", 1796654450789, None])
def test_a_relay_start_that_doesnt_read_as_an_aware_time_costs_the_hook_nothing(value):
    body = {"session_id": "conversation", "hook_event_name": "UserPromptSubmit", "prompt": "Hi.", "started_at": value}
    parsed = HOOK_INPUT.validate_json(json.dumps(body))
    assert (parsed.prompt, parsed.started_at) == ("Hi.", None)
    good = HOOK_INPUT.validate_json(json.dumps({**body, "started_at": "2026-12-07T09:00:00.125Z"}))
    assert good.started_at == datetime(2026, 12, 7, 9, 0, 0, 125000, tzinfo=UTC)


@pytest.mark.parametrize("evidence", ["fresh", "restored", "queued"])
def test_a_retried_report_of_a_key_before_the_resubmitted_prompts_hook_changes_nothing(
    *, factory_home, library_api, writer, evidence,
):
    """Desktop main retries a report that got no answer. When the retry lands
    after the user submitted the message again, the key it reports came
    before that prompt's hook started, so it took back an earlier prompt:
    the send stays read and the running turn runs on."""
    page_id, capability = writer
    entered = datetime.now(UTC)
    answer = _sent_and_entered(factory_home=factory_home, library_api=library_api, page_id=page_id, entered=entered)
    key = entered + timedelta(milliseconds=50)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=key + timedelta(seconds=4), started_at=key + timedelta(seconds=3.9))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    retried = _take_back(library_api=library_api, send_id=answer["send_id"], at=key, evidence=evidence)
    assert (retried.status_code, retried.json()["state"]) == (200, "read")
    assert _sidecar_ends(factory_home=factory_home) == []
    assert _projection(factory_home=factory_home).state == "working"
    # The key after that prompt's hook started still takes it back.
    later = _take_back(library_api=library_api, send_id=answer["send_id"], at=key + timedelta(seconds=4.1),
                       evidence=evidence)
    assert (later.status_code, later.json()["state"]) == (200, "returned")


def test_the_screens_restored_evidence_returns_an_answered_send(*, factory_home, library_api, writer):
    """Only the input box holding Cowork's message returns a send already
    answered: the reply came, yet the message is back in the input."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _read_at_a_fresh_prompt(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                     capability=capability, at=start)
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run late.", prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=start + timedelta(seconds=6),
                       evidence="restored")
    assert (taken.status_code, taken.json()["state"], taken.json()["reason"]) == (200, "returned", "taken_back")
    assert _sidecar_ends(factory_home=factory_home) == []


@pytest.mark.parametrize(("evidence", "ends"), [("restored", True), ("fresh", False)])
def test_restored_evidence_ends_a_reading_turn_that_doesnt_run_alone(
    *, factory_home, library_api, writer, evidence, ends,
):
    """The input box holds Cowork's message, so its turn runs nothing though
    the user queued a prompt under it. Fresh evidence saw only an empty
    turn, which a queued prompt may yet fill."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _read_at_a_fresh_prompt(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                     capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Then the lint.", prompt_id="p-1",
         received_at=start + timedelta(seconds=2))
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=start + timedelta(seconds=3),
                       evidence=evidence)
    assert (taken.status_code, taken.json()["state"]) == (200, "returned")
    assert _sidecar_ends(factory_home=factory_home) == (
        [{"turn_index": 2, "reason": "unknown", "restored": True}] if ends else []
    )


def test_restored_evidence_ends_a_drained_turn_the_queue_never_ran(*, factory_home, library_api, writer):
    """Live on Claude Code 2.1.337: the user's slow Stop hook still ran when
    the Up took Cowork's queued message back, after the sidecar had already
    read the send at the Stop's answer. The box held the message, so the
    drained turn never ran."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer, drained = _drained_read(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                    capability=capability, start=start)
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=drained + MARGIN + timedelta(seconds=1),
                       evidence="restored")
    assert (taken.status_code, taken.json()["state"]) == (200, "returned")
    assert _sidecar_ends(factory_home=factory_home) == [{"turn_index": 3, "reason": "unknown", "restored": True}]
    assert _projection(factory_home=factory_home).state == "idle"


def test_the_relay_ends_when_the_sidecar_answers_after_the_hooks_own_work(
    *, factory_home, library_api, writer, monkeypatch,
):
    """The answer time is taken again at the tray's join, after the hook's
    other work, so a key in that work still came before the relay ended."""
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    clock = iter(float(second) for second in range(1, 100))
    monkeypatch.setattr(hooks, "perf_counter", lambda: next(clock))
    received = datetime.now(UTC)
    store_hook_with_permissions(hooks.ReceivedHook(
        capability=capability, received_at=received, received_clock=0.0,
        payload=HOOK_INPUT.validate_python({
            "session_id": "conversation", "hook_event_name": "UserPromptSubmit", "prompt": _prompt(answer=answer),
            "prompt_id": "p-1",
        }),
    ))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert stored.state == "read"
    # The adapter's first stamp read the clock at 1 s; the join's, after it, at 2 s or later.
    assert stored.relayed_at >= received + timedelta(seconds=2)
