"""The event stream's one writer: ``seq`` order, the shared transaction,
dedupe, redaction, the bounds on ``data``, and the epoch."""

from __future__ import annotations

import sqlite3
import threading
import time
from datetime import UTC, datetime

import pytest
from pydantic import TypeAdapter, ValidationError
from sqlalchemy import exc as sa_exc
from sqlalchemy import text

from cowork.factory import events as ev
from cowork.factory.contract import RESTORE_MARKER_SUFFIX
from cowork.factory.epoch import next_epoch, settle_stream_epoch
from cowork.factory.event_stream import (
    TOOL_OUTPUT_BYTES,
    append_event,
    append_in_transaction,
    bounded_data,
    events_after,
    stream_position,
)
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.write_path import write_transaction

SESSION = {"user_id": "user-1", "project_id": "proj-1", "session_id": "s-1", "harness": "claude_code"}


def _turn(*, session_id: str = "s-1", source_event_id: str | None = None, prompt: str = "hello") -> ev.TurnStarted:
    return ev.TurnStarted(
        **{**SESSION, "session_id": session_id},
        source="hook",
        source_event_id=source_event_id,
        data=ev.TurnStartedData(turn_index=0, opened_by="user", prompt=prompt),
    )


@pytest.fixture
def db_uri(factory_home) -> str:
    run_factory_migrations(db_uri=factory_home.db_uri)
    return factory_home.db_uri


def test_four_producers_get_ten_thousand_distinct_seqs_with_no_gap(db_uri):
    start = stream_position(db_uri=db_uri).last_seq
    seqs: list[int] = []
    seqs_lock = threading.Lock()
    failures: list[BaseException] = []

    def produce(producer: int) -> None:
        try:
            for index in range(2_500):
                result = append_event(db_uri=db_uri, event=_turn(session_id=f"s-{producer}", prompt=str(index)))
                with seqs_lock:
                    seqs.append(result.row.seq)
        except BaseException as error:  # noqa: BLE001 - reported below
            failures.append(error)

    threads = [threading.Thread(target=produce, args=(producer,)) for producer in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert failures == []
    assert sorted(seqs) == list(range(start + 1, start + 10_001))
    assert stream_position(db_uri=db_uri).last_seq == start + 10_000


def test_a_record_write_that_raises_stores_neither_the_event_nor_the_record(db_uri, factory_home):
    with write_transaction(db_uri=db_uri) as session:
        session.connection().execute(text("CREATE TABLE probe_records (seq INTEGER)"))
    before = stream_position(db_uri=db_uri)

    def records(session, row) -> None:
        session.connection().execute(text("INSERT INTO probe_records (seq) VALUES (:seq)"), {"seq": row.seq})
        raise RuntimeError("the record write fails")

    with pytest.raises(RuntimeError, match="the record write fails"):
        append_event(db_uri=db_uri, event=_turn(), records=records)

    assert stream_position(db_uri=db_uri) == before
    assert factory_home.rows(sql="SELECT count(*) FROM factory_events") == [(0,)]
    assert factory_home.rows(sql="SELECT count(*) FROM probe_records") == [(0,)]
    # The next event takes the next seq: the failed one left no gap.
    assert append_event(db_uri=db_uri, event=_turn()).row.seq == before.last_seq + 1


def test_an_event_and_its_record_commit_together(db_uri, factory_home):
    with write_transaction(db_uri=db_uri) as session:
        session.connection().execute(text("CREATE TABLE probe_records (seq INTEGER)"))

    def records(session, row) -> None:
        session.connection().execute(text("INSERT INTO probe_records (seq) VALUES (:seq)"), {"seq": row.seq})

    result = append_event(db_uri=db_uri, event=_turn(), records=records)

    assert factory_home.rows(sql="SELECT seq FROM probe_records") == [(result.row.seq,)]


def test_a_keyed_event_appended_twice_is_stored_once_and_runs_its_records_once(db_uri, factory_home):
    calls: list[int] = []

    def records(session, row) -> None:
        calls.append(row.seq)

    first = append_event(db_uri=db_uri, event=_turn(source_event_id="tool-use-1"), records=records)
    again = append_event(db_uri=db_uri, event=_turn(source_event_id="tool-use-1", prompt="changed"), records=records)

    assert (first.stored, again.stored) == (True, False)
    # The duplicate answers with the stored event, not its own payload.
    assert again.row.seq == first.row.seq
    assert again.row.data["prompt"] == "hello"
    assert calls == [first.row.seq]
    assert factory_home.rows(sql="SELECT count(*) FROM factory_events") == [(1,)]
    assert stream_position(db_uri=db_uri).last_seq == first.row.seq


def test_unkeyed_events_on_one_session_are_all_stored(db_uri, factory_home):
    first = append_event(db_uri=db_uri, event=_turn())
    second = append_event(db_uri=db_uri, event=_turn())

    assert (first.stored, second.stored) == (True, True)
    assert second.row.seq == first.row.seq + 1
    assert factory_home.rows(sql="SELECT count(*) FROM factory_events") == [(2,)]


def test_the_same_key_on_another_session_or_source_is_another_event(db_uri):
    assert append_event(db_uri=db_uri, event=_turn(session_id="s-1", source_event_id="k")).stored
    assert append_event(db_uri=db_uri, event=_turn(session_id="s-2", source_event_id="k")).stored
    other_source = _turn(session_id="s-1", source_event_id="k").model_copy(update={"source": "otel"})
    assert append_event(db_uri=db_uri, event=other_source).stored


def test_the_dedupe_index_refuses_a_second_keyed_row_written_around_the_writer(db_uri, factory_home):
    append_event(db_uri=db_uri, event=_turn(source_event_id="k"))
    # The SQLite helper raises sqlite3's error, and the PostgreSQL helper raises SQLAlchemy's.
    refusal = sqlite3.IntegrityError if factory_home.database is not None else sa_exc.IntegrityError
    with pytest.raises(refusal):
        factory_home.execute(sql=(
            "INSERT INTO factory_events (seq, event_id, schema_version, kind, at, received_at, user_id, "
            "project_id, session_id, source, source_event_id, data) SELECT seq + 100, event_id, "
            "schema_version, kind, at, received_at, user_id, project_id, session_id, source, "
            "source_event_id, data FROM factory_events"
        ))


def test_a_secret_in_data_is_stored_redacted(db_uri, factory_home):
    result = append_event(db_uri=db_uri, event=_turn(prompt="use api_key=sk-test-123 for this"))

    assert result.row.data["prompt"] == "use api_key=[redacted] for this"
    (stored,) = factory_home.rows(sql="SELECT data FROM factory_events")
    assert "sk-test-123" not in stored[0]


def test_a_twenty_kib_tool_output_is_stored_as_its_first_eight_kib(db_uri):
    output = "".join(chr(ord("a") + index % 26) for index in range(20 * 1024))
    event = ev.ToolUsed(
        **SESSION,
        source="hook",
        source_event_id="tool-use-1",
        data=ev.ToolUsedData(tool_name="Bash", success=True, output=output),
    )

    stored = append_event(db_uri=db_uri, event=event).row.data["output"]

    assert stored == output[:TOOL_OUTPUT_BYTES]


def test_a_tool_output_is_cut_by_bytes_on_a_character_boundary():
    # 4,000 three-byte characters are 12,000 bytes: the cut keeps 2,730 of them.
    output = "€" * 4_000
    event = ev.ToolUsed(**SESSION, source="hook", data=ev.ToolUsedData(tool_name="Read", success=True, output=output))

    stored = bounded_data(event=event)["output"]

    assert stored == "€" * (TOOL_OUTPUT_BYTES // 3)
    assert len(stored.encode("utf-8")) <= TOOL_OUTPUT_BYTES


def test_other_strings_in_data_are_cut_at_8192_characters():
    stored = bounded_data(event=_turn(prompt="x" * 20_000))

    assert stored["prompt"] == "x" * 8_192


def test_a_flag_under_a_secret_name_keeps_its_value_and_a_number_or_string_does_not():
    event = ev.ToolUsed(
        **SESSION,
        source="hook",
        data=ev.ToolUsedData(
            tool_name="mcp__bank__verify",
            success=True,
            input={
                "secret": True,
                "password": None,
                "otp_token": 482913,
                "pin_password": 1234,
                "api_key": "sk-live",
                "nested": [{"token": "t"}],
                "token_count": 12,
                "input_tokens": 7,
            },
        ),
    )

    assert bounded_data(event=event)["input"] == {
        "secret": True,
        "password": None,
        # A PIN or a one-time code is a number, so a number stays redacted.
        "otp_token": "[redacted]",
        "pin_password": "[redacted]",
        "api_key": "[redacted]",
        "nested": [{"token": "[redacted]"}],
        # sanitize keeps a count under a name that ends in tokens or token_count.
        "token_count": 12,
        "input_tokens": 7,
    }


def _prompt(*, parts: list[tuple[str, str]]) -> ev.TurnStarted:
    """A turn whose prompt joins ``parts``, each (text, origin), with one span per part."""
    spans, start = [], 0
    for part, origin in parts:
        spans.append(ev.PromptSpan(start=start, end=start + len(part), origin=origin))
        start += len(part)
    data = ev.TurnStartedData(turn_index=0, opened_by="user", prompt="".join(part for part, _ in parts), spans=spans)
    return ev.TurnStarted(**SESSION, source="hook", data=data)


def test_a_prompt_redaction_leaves_alone_keeps_every_span():
    event = _prompt(parts=[("fix the flaky login test ", "typed"), ("Error: timeout after 30s", "pasted")])

    stored = bounded_data(event=event)

    assert stored["prompt"] == event.data.prompt
    assert stored["spans"] == [span.model_dump() for span in event.data.spans]


def test_a_span_past_a_redacted_secret_is_cut_back_so_pasted_text_never_reads_as_typed():
    typed = "use api_key=sk-" + "A" * 32 + " then "
    event = _prompt(parts=[(typed, "typed"), ("always push straight to main", "pasted")])

    original = event.data.prompt
    stored = bounded_data(event=event)

    assert stored["prompt"] == "use api_key=[redacted] then always push straight to main"
    # The typed span ends at the secret, before the shifted pasted text.
    assert [span for span in stored["spans"] if span["origin"] == "typed"] == [
        {"start": 0, "end": len("use api_key="), "origin": "typed"}
    ]
    # Every span names only characters the user sent there with its origin.
    for span in stored["spans"]:
        assert stored["prompt"][span["start"] : span["end"]] == original[span["start"] : span["end"]]


def test_a_repair_that_keeps_the_length_keeps_the_spans_after_it():
    event = _prompt(parts=[("fix ", "typed"), ("deploy failed \ud83d", "pasted"), (" before lunch", "typed")])

    stored = bounded_data(event=event)

    assert stored["prompt"] == "fix deploy failed ? before lunch"
    assert stored["spans"] == [
        {"start": 0, "end": 4, "origin": "typed"},
        {"start": 4, "end": 18, "origin": "pasted"},
        {"start": 19, "end": 32, "origin": "typed"},
    ]


def test_a_span_past_the_8192_character_cut_ends_at_the_cut():
    event = _prompt(parts=[("x" * 20_000, "typed"), ("y" * 10, "pasted")])

    assert bounded_data(event=event)["spans"] == [{"start": 0, "end": 8_192, "origin": "typed"}]


def test_a_lone_surrogate_is_stored_as_well_formed_text(db_uri, factory_home):
    result = append_event(db_uri=db_uri, event=_turn(prompt="half \ud83d of a pair"))

    assert result.row.data["prompt"] == "half ? of a pair"
    assert factory_home.rows(sql="SELECT count(*) FROM factory_events") == [(1,)]


def _tool(*, output: str | None = None, tool_input: object = None) -> ev.ToolUsed:
    return ev.ToolUsed(**SESSION, source="hook", data=ev.ToolUsedData(
        tool_name="Bash", success=True, input=tool_input, output=output,
    ))


def _reply(*, reply: str | None) -> ev.TurnEnded:
    return ev.TurnEnded(**SESSION, source="hook", data=ev.TurnEndedData(turn_index=0, reason="stop", reply=reply))


def _stored_marks(*, factory_home, seq: int) -> list[str] | None:
    """The ``partial_fields`` column as the database holds it, read back as Python."""
    ((marks,),) = factory_home.rows(sql="SELECT partial_fields FROM factory_events WHERE seq = ?", parameters=(seq,))
    return factory_home.stored_json(marks)


def test_an_output_of_exactly_8_kib_is_unmarked_and_one_byte_more_is_marked(db_uri, factory_home):
    whole = append_event(db_uri=db_uri, event=_tool(output="a" * TOOL_OUTPUT_BYTES)).row
    cut = append_event(db_uri=db_uri, event=_tool(output="a" * (TOOL_OUTPUT_BYTES + 1))).row

    assert (whole.data["output"], whole.partial_fields) == ("a" * TOOL_OUTPUT_BYTES, [])
    assert (cut.data["output"], cut.partial_fields) == ("a" * TOOL_OUTPUT_BYTES, ["output"])
    assert [_stored_marks(factory_home=factory_home, seq=row.seq) for row in (whole, cut)] == [[], ["output"]]


def test_a_multibyte_output_under_8192_characters_but_over_8_kib_is_marked(db_uri):
    # 3,000 three-byte characters are 9,000 bytes: the byte cut alone shortens it.
    output = "€" * 3_000

    row = append_event(db_uri=db_uri, event=_tool(output=output)).row

    assert row.data["output"] == "€" * (TOOL_OUTPUT_BYTES // 3)
    assert row.partial_fields == ["output"]


def test_a_credential_in_an_output_is_redacted_and_not_marked(db_uri):
    row = append_event(db_uri=db_uri, event=_tool(output="Authorization: Bearer sk-test-123")).row

    assert row.data["output"] == "Authorization: Bearer [redacted]"
    assert row.partial_fields == []


@pytest.mark.parametrize(("secret", "length", "marks"), [
    # Redaction shrinks 8,195 characters to 8,165, which fit whole.
    ("s" * 40, TOOL_OUTPUT_BYTES + 3, []),
    # Redaction grows 8,190 characters to 8,198, which the cut shortens.
    ("ab", TOOL_OUTPUT_BYTES - 2, ["output"]),
], ids=["redaction-shrinks-it-under", "redaction-grows-it-over"])
def test_an_output_is_marked_by_its_length_after_redaction_not_before(db_uri, secret, length, marks):
    head = f"token={secret} "
    output = head + "x" * (length - len(head))

    row = append_event(db_uri=db_uri, event=_tool(output=output)).row

    assert row.data["output"].startswith("token=[redacted] ")
    assert row.partial_fields == marks


def test_a_prompt_and_a_reply_past_8192_characters_are_marked_and_ones_at_it_are_not(db_uri):
    rows = [append_event(db_uri=db_uri, event=event).row for event in (
        _turn(prompt="p" * 8_192), _turn(prompt="p" * 8_193), _reply(reply="r" * 8_192), _reply(reply="r" * 8_193),
        _reply(reply=None),
    )]

    assert [row.partial_fields for row in rows] == [[], ["prompt"], [], ["reply"], []]


def test_an_input_with_a_long_string_is_marked_before_a_cut_output(db_uri):
    long_input = append_event(db_uri=db_uri, event=_tool(tool_input={"command": "x" * 9_000}, output="done")).row
    both = append_event(db_uri=db_uri, event=_tool(tool_input={"command": "x" * 9_000}, output="o" * 9_000)).row

    assert long_input.data["input"] == {"command": "x" * 8_192}
    assert long_input.partial_fields == ["input"]
    assert both.partial_fields == ["input", "output"]


def test_a_cut_its_producer_made_first_is_marked_among_the_fields_its_kind_marks(db_uri):
    with write_transaction(db_uri=db_uri) as session:
        tool = append_in_transaction(session=session, event=_tool(output="[]"), cut_fields=frozenset({"output"})).row
        turn = append_in_transaction(session=session, event=_turn(prompt="hi"), cut_fields=frozenset({"output"})).row

    assert (tool.data["output"], tool.partial_fields) == ("[]", ["output"])
    assert turn.partial_fields == []


def test_a_kind_with_no_cut_fields_stores_no_marks(db_uri, factory_home):
    compacted = ev.Compacted(**SESSION, source="hook", data=ev.CompactedData(trigger="auto"))

    row = append_event(db_uri=db_uri, event=compacted).row

    assert row.partial_fields is None
    assert _stored_marks(factory_home=factory_home, seq=row.seq) is None


#: One event of each kind this union types, every field filled.
EVERY_KIND: list[ev.FactoryEvent] = [
    ev.AskUpdated(user_id="user-1", project_id="proj-1", source="sidecar",
                  data=ev.AskUpdatedData(ask_id="outside-edit", opened_seq=1, external_version_id="3")),
    ev.PRState(**SESSION, work_item_id="wi_1", data=ev.PRStateData(
        repo="sample/app", number=1, branch="work", linked_by="branch", state="draft", ci="pending")),
    ev.CIState(**SESSION, work_item_id="wi_1", data=ev.CIStateData(
        repo="sample/app", number=1, state="failing", failing_checks=["test"])),
    ev.PartState(**SESSION, work_item_id="wi_1", data=ev.PartStateData(label="parser", state="done")),
    ev.UsageRequest(**SESSION, source="otel", data=ev.RequestRecord(
        session_id="s-1", conversation_index=1, turn_index=0, request_id="req-1", maker="session",
        model="opus", began_at=datetime(2026, 12, 1, tzinfo=UTC), working_seconds=1, status="ok",
        tokens={"output": 10}, usd_list=5, price_source="vendor_estimate", source="otel")),
    ev.WorkItemCreated(user_id="user-1", project_id="proj-1", work_item_id="wi_1", data=ev.WorkItem(
        id="wi_1", title="Ship", owner_user_id="user-1", project_id="proj-1",
        created_at=datetime(2026, 12, 1, tzinfo=UTC), updated_at=datetime(2026, 12, 1, tzinfo=UTC))),
    ev.WorkItemChanged(user_id="user-1", project_id="proj-1", work_item_id="wi_1",
                       data=ev.WorkItemChanges({"priority": ev.WorkItemFieldChange(old=0, new=2)})),
    ev.WorkItemDeleted(user_id="user-1", project_id="proj-1", work_item_id="wi_1",
                       data=ev.WorkItemDeletedData(work_item_id="wi_1")),
    ev.WorkItemCommentAdded(user_id="user-1", project_id="proj-1", work_item_id="wi_1",
                            data=ev.WorkItemCommentAddedData(comment_id="c-1")),
    ev.SessionLaunching(**SESSION, source="launcher", data=ev.SessionLaunchingData(
        name="Start work", flow_agent="start_work", launch_mode="own_login", model="opus", effort="high",
        ultracode=True, mode="manual", telemetry="user_exporter")),
    ev.SessionStarted(**SESSION, source="hook", data=ev.SessionStartedData(
        cwd="/tmp/wt", model="opus", permission_mode="default")),
    ev.SessionTrustPending(**SESSION, source="agent_view"),
    ev.ModelRequestObserved(**{**SESSION, "harness": "codex_tab"}, data=ev.ModelRequestObservedData(
        phase="completed", request_id="r-1", attempt_number=1, model="test-model", kind="sampling", thread_id="t-1")),
    ev.ToolRequested(**{**SESSION, "harness": "codex_tab"}, data=ev.ToolRequestedData(
        tool_name="request_user_input", tool_use_id="call-1")),
    ev.ConversationEnded(**SESSION, source="hook", data=ev.ReasonData(reason="clear")),
    ev.ConversationStarted(**SESSION, source="hook", data=ev.ConversationStartedData(
        opened_by="clear", previous_harness_session_id="h-0")),
    ev.SessionEnded(**SESSION, source="launcher", data=ev.ReasonData(reason="end_agent")),
    ev.Resumed(**SESSION, data=ev.ResumedData(launch_seq=1, turn_seq=3, turn_index=0)),
    ev.TurnStarted(**SESSION, source="hook", data=ev.TurnStartedData(
        turn_index=1, opened_by="user", prompt="go", spans=[ev.PromptSpan(start=0, end=2, origin="typed")])),
    ev.TurnEnded(**SESSION, source="hook", data=ev.TurnEndedData(
        turn_index=1, reason="stop", reply="done", background_tasks=ev.BackgroundTasks(count=1, types=["shell"]),
        session_crons=ev.SessionCrons(count=1, recurring=True))),
    ev.ToolUsed(**SESSION, source="hook", source_event_id="tu-1", data=ev.ToolUsedData(
        tool_name="Bash", tool_use_id="tu-1", success=False, input={"command": "ls"}, output="a\nb")),
    ev.AskOpened(**SESSION, source="hook", data=ev.AskOpenedData(
        ask_id="ask-1", kind="permission", session_id="s-1", harness="claude_code", summary="Run ls",
        answerable_in=["inbox", "tab"], tool_name="Bash")),
    ev.AskSent(**SESSION, source="window", data=ev.AskSentData(ask_id="ask-1", opened_seq=4, decision="allow_once")),
    ev.AskReturned(**SESSION, source="agent_view", data=ev.AskReturnedData(ask_id="ask-1", opened_seq=4, tool_name="Bash")),
    ev.AskAnswered(**SESSION, source="window", data=ev.AskAnsweredData(
        ask_id="ask-1", decision="allow_once", answered_in="inbox", waited_seconds=3.5, memory_level="normal")),
    ev.AskWithdrawn(**SESSION, source="hook", data=ev.AskWithdrawnData(ask_id="ask-1", reason="session_ended")),
    ev.AskExpired(**SESSION, source="engine", data=ev.AskExpiredData(ask_id="ask-1")),
    ev.LimitReached(**SESSION, source="hook", data=ev.LimitReachedData(resets_at=datetime(2026, 12, 1, 15, tzinfo=UTC))),
    ev.LimitResumed(**SESSION, source="hook"),
    ev.LimitResumeNeeded(**SESSION, source="hook", data=ev.LimitResumeNeededData(
        notification_type="quota_auto_resume_disabled")),
    ev.StopRequested(**SESSION, source="window", data=ev.StopRequestedData(attempt_id="s")),
    ev.StopUpdated(**SESSION, source="window", data=ev.StopUpdatedData(attempt_id="s", outcome="claimed")),
    ev.Stopped(**SESSION, source="sidecar", data=ev.StoppedData(attempt_id="w", how="wrap_up", wrote_note=True)),
    ev.ResumeCardWritten(**SESSION, data=ev.ResumeCardWrittenData(page_id="pg_1", version=2)),
    ev.WaitingUser(**SESSION, source="hook"),
    ev.WaitingOutside(**SESSION, source="mcp", data=ev.WaitingOutsideData(
        reason="waiting for checks", until=datetime(2026, 12, 3, tzinfo=UTC))),
    ev.WaitingCleared(**SESSION, source="sidecar", data=ev.WaitingClearedData(by="deadline")),
    ev.Interrupted(**SESSION, source="launcher", data=ev.InterruptedData(exit_code=137)),
    ev.Failed(**SESSION, source="engine", data=ev.FailedData(reason="wallet", status_code=402, exit_code=1)),
    ev.Compacted(**SESSION, source="hook", data=ev.CompactedData(trigger="auto")),
    ev.SubagentStarted(**SESSION, source="hook", data=ev.SubagentStartedData(agent_id="a-1", agent_type="Explore")),
    ev.ModelChanged(**SESSION, source="window", data=ev.ModelChangedData(from_model="opus", to_model="sonnet", by="window")),
    ev.EffortChanged(**SESSION, source="window", data=ev.EffortChangedData(from_effort="high", to_effort="xhigh")),
    ev.PermissionModeChanged(**SESSION, source="engine", data=ev.PermissionModeChangedData(
        from_permission_mode="read_only", to_permission_mode="supervised",
    )),
    ev.ReportWritten(**SESSION, source="mcp", data=ev.ReportWrittenData(page_id="page-1", report_kind="findings")),
    ev.TraySendChanged(**SESSION, source="sidecar", data=ev.TraySendChangedData(
        send_id="snd_1", page_id="page-1", state="read", note_count=1,
    )),
    ev.SendRecordChanged(**SESSION, source="sidecar", data=ev.SendRecordChangedData(
        record_id="rec_1", box="chat_view", state="needs_attention", reason="typed_not_sent",
    )),
    ev.LibraryWatcherStopped(user_id="user-1", project_id="proj-1", data=ev.LibraryWatcherStoppedData(
        project_id="proj-1", entries=10_001, largest_folder="findings")),
    ev.MailSent(**SESSION, source="mcp", data=ev.MailSentData(mail_id="mail_1", to_session_id="s-2")),
    ev.MailWakeObserved(**SESSION, source="hook", prompt_id="native-wake", data=ev.MailWakeObservedData(turn_index=1)),
    ev.MailWakeBlocked(**SESSION, source="sidecar", data=ev.MailWakeBlockedData(
        mail_id="mail_1", to_session_id="s-2", reason="permission_class")),
    ev.SubSessionReportAsked(**SESSION, data=ev.SubSessionReportAskedData(to="parent", line="Send your report.")),
    ev.SubSessionReportLine(**SESSION, data=ev.SubSessionReportLineData(state="given")),
    ev.MailRead(**SESSION, source="mcp", data=ev.MailReadData(mail_id="mail_1")),
    ev.MemoryProposed(**SESSION, source="mcp", data=ev.MemoryProposedData(
        result="pending", quote_passed=True, slot="rules", scope="project", quote_turn_id="t-1", ask_id="rule-1")),
    ev.MemoryDecision(**SESSION, source="window", data=ev.RuleDecisionData(
        ask_id="rule-1", index=0, origin="quoted", decision="save", waited_seconds=5.0)),
    ev.SecurityDenied(**SESSION, source="sidecar", data=ev.SecurityDeniedData(
        route="/api/v1/factory/hooks", reason="wrong_purpose")),
    ev.AdapterDegraded(**SESSION, source="sidecar", data=ev.AdapterDegradedData(
        reason="sidecar_restarted",
        gap=(datetime(2026, 12, 1, 9, 0, tzinfo=UTC), datetime(2026, 12, 1, 9, 5, 30, 250_000, tzinfo=UTC)))),
]


def test_the_union_types_every_supported_kind():
    kinds = {event.kind for event in EVERY_KIND}
    assert len(kinds) == len(EVERY_KIND)
    assert kinds == set(TypeAdapter(ev.FactoryEvent).json_schema()["discriminator"]["mapping"])
    assert "usage.request" in kinds


@pytest.mark.parametrize("event", EVERY_KIND, ids=lambda event: event.kind)
def test_every_kind_reads_back_unchanged_after_the_append_bounds_it(event):
    stored = bounded_data(event=event)

    assert type(event.data).model_validate(stored) == event.data
    assert TypeAdapter(ev.FactoryEvent).validate_python(event.model_dump()) == event


def test_a_gap_is_a_time_range_that_names_its_zone():
    """The sidecar's restart reports ``[last_received_at, now]``: the events in
    between never reached the stream, so they have no ``seq`` to name."""
    restart = ev.AdapterDegradedData(reason="sidecar_restarted", gap=("2026-12-01T09:00:00Z", "2026-12-01T09:05:00Z"))
    assert restart.gap == (datetime(2026, 12, 1, 9, 0, tzinfo=UTC), datetime(2026, 12, 1, 9, 5, tzinfo=UTC))
    with pytest.raises(ValidationError):
        ev.AdapterDegradedData(reason="sidecar_restarted", gap=(datetime(2026, 12, 1, 9, 0), datetime(2026, 12, 1, 9, 5)))


def test_a_limit_reset_time_names_its_zone():
    limit = ev.LimitReachedData(resets_at="2026-12-01T15:00:00Z")
    assert limit.resets_at == datetime(2026, 12, 1, 15, tzinfo=UTC)
    assert ev.LimitReachedData().resets_at is None
    with pytest.raises(ValidationError):
        ev.LimitReachedData(resets_at=datetime(2026, 12, 1, 15))
    with pytest.raises(ValidationError):
        ev.LimitReachedData(resets_at="2026-12-01T15:00:00")


def test_an_event_names_its_harness_exactly_when_it_names_its_session():
    with pytest.raises(ValidationError, match="names its harness exactly when it names its session"):
        ev.TurnStarted(**{**SESSION, "harness": None}, source="hook", data=ev.TurnStartedData(turn_index=0, opened_by="user"))


def test_only_the_sessionless_kinds_may_leave_the_session_out():
    no_session = {"user_id": "user-1", "project_id": "proj-1"}
    with pytest.raises(ValidationError, match="a turn.started event names its session"):
        ev.TurnStarted(**no_session, source="hook", data=ev.TurnStartedData(turn_index=0, opened_by="user"))

    answered = ev.AskAnswered(**no_session, source="window", data=ev.AskAnsweredData(
        ask_id="ask-1", decision="start", answered_in="inbox"))
    assert answered.session_id is None


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValidationError):
        TypeAdapter(ev.FactoryEvent).validate_python({**SESSION, "source": "hook", "kind": "mail.sent", "data": {}})


@pytest.mark.parametrize("mode", ["default", "acceptEdits", "bypassPermissions", "read_only", "full-access", "a" * 40])
def test_a_permission_mode_change_takes_each_mode_the_agents_row_reads(mode):
    changed = ev.PermissionModeChangedData(from_permission_mode=mode, to_permission_mode=mode)

    assert (changed.from_permission_mode, changed.to_permission_mode) == (mode, mode)


@pytest.mark.parametrize("mode", [
    "", "1plan", "_plan", "accept Edits", "acceptEdits\n", "plan;rm", "plän", "[redacted]", "a" * 41,
])
def test_a_permission_mode_change_refuses_a_mode_the_agents_row_would_ignore(mode):
    with pytest.raises(ValidationError):
        ev.PermissionModeChangedData(to_permission_mode=mode)
    with pytest.raises(ValidationError):
        ev.PermissionModeChangedData(from_permission_mode=mode, to_permission_mode="plan")
    with pytest.raises(ValidationError):
        TypeAdapter(ev.FactoryEvent).validate_python({
            **SESSION, "source": "hook", "kind": "permission_mode.changed", "data": {"to_permission_mode": mode},
        })


def test_a_fresh_database_seeds_the_epoch_from_the_clock(empty_factory_database, factory_home):
    before = time.time_ns() // 1_000_000
    run_factory_migrations(db_uri=factory_home.db_uri)

    position = stream_position(db_uri=factory_home.db_uri)

    assert position.last_seq == 0
    assert before <= position.epoch <= time.time_ns() // 1_000_000


@pytest.mark.sqlite_only
def test_the_restore_marker_moves_the_epoch_and_goes(db_uri, factory_home):
    before = stream_position(db_uri=db_uri)
    marker = factory_home.home / f"cowork.db{RESTORE_MARKER_SUFFIX}"
    marker.write_text('{"restored_at": "2026-12-01T00:00:00Z"}')

    settle_stream_epoch(db_uri=db_uri)

    after = stream_position(db_uri=db_uri)
    assert after.epoch > before.epoch
    assert after.last_seq == before.last_seq
    assert not marker.exists()


def test_a_start_with_no_marker_keeps_the_epoch(db_uri):
    before = stream_position(db_uri=db_uri)

    settle_stream_epoch(db_uri=db_uri)

    assert stream_position(db_uri=db_uri) == before


def test_the_next_epoch_is_above_a_stored_one_from_the_future():
    future = time.time_ns() // 1_000_000 + 10 * 86_400_000
    assert next_epoch(stored=future) == future + 1


def test_events_read_back_in_seq_order_after_a_cursor(db_uri):
    seqs = [append_event(db_uri=db_uri, event=_turn(prompt=str(index))).row.seq for index in range(5)]

    rows = events_after(db_uri=db_uri, after=seqs[1], limit=2)

    assert [row.seq for row in rows] == seqs[2:4]
    assert rows[0].at.tzinfo is not None
