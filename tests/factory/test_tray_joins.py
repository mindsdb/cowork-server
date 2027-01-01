"""A send is read on its recipient's prompt, answered by the reading turn's reply or a save in it, and
labeled on the prompt. Only the recipient counts, a failed join changes nothing, and a page's
deletion takes its tray with it."""

import hashlib
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal

import pytest
from sqlalchemy import event as sqlalchemy_event
from sqlalchemy import text
from sqlmodel import col, select

from cowork.factory import events, library, tray_joins, tray_turns
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask
from cowork.factory.contract import (
    DIALOG_PROMPT_GRACE_SECONDS,
    FACTORY_TRAY_DELIVERY_PATH,
    FACTORY_TRAY_RESOLVE_PATH,
    STOP_NOW_PATH,
    STOP_OBSERVATION_PATH,
    TRAY_DRAIN_MARGIN_SECONDS,
    TRAY_RECENT_PROMPTS,
    HostedTabExit,
)
from cowork.factory.event_stream import append_event, append_in_transaction
from cowork.factory.hosted_tabs import record_exit
from cowork.factory.events import (
    Failed,
    FailedData,
    TraySendChanged,
    TraySendChangedData,
    TurnEnded,
    TurnEndedData,
    TurnStarted,
    TurnStartedData,
)
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import (
    AskRow,
    FactoryEventRow,
    FactoryPromptSubmission,
    FactorySessionRow,
    LibraryPageRow,
    LibraryTrayNoteRow,
    LibraryTraySendNoteRow,
    LibraryTraySendRow,
    MeasurementClock,
)
from cowork.factory.session_end import end_session
from cowork.factory.prompt_origins import _digest
from cowork.factory.session_state import SessionProjection
from cowork.factory.tray_checks import settle_due_sends
from cowork.factory.tray_message import prompt_digest
from cowork.factory.write_path import organization_of, read_transaction, write_transaction
from tests.factory.tray_setup import (
    FIRST,
    MAIN,
    OWNER,
    PROJECT,
    WINDOW,
    WRITER,
    add_note,
    hook,
    hook_capability,
    launch,
    ready_writer,
    release,
    send,
    sends,
    set_state,
    spawn,
    tray_events,
    tray_notes,
    write,
    written,
)

OTHER = "0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d"


@pytest.fixture
def writer(*, factory_home, library_api, handoff_held):
    """The writer's page and its open first turn's end: the writer is idle, its hooks reach the sidecar."""
    run_factory_migrations(db_uri=factory_home.db_uri)
    page_id = write(db_uri=factory_home.db_uri).page_id
    seq = ready_writer(db_uri=factory_home.db_uri)
    capability = hook_capability(db_uri=factory_home.db_uri, seq=seq)
    hook(capability=capability, kind="SessionStart", source="startup")
    hook(capability=capability, kind="UserPromptSubmit", prompt="Write the clock report.", prompt_id="p-0")
    hook(capability=capability, kind="Stop", last_assistant_message="Saved it.")
    set_state(db_uri=factory_home.db_uri, state="idle")
    return page_id, capability


def _typed_send(*, factory_home, library_api, page_id: str, note: str | None = "Why only on Mondays?") -> dict:
    added = add_note(client=library_api, page_id=page_id, note=note)
    answer = send(client=library_api, page_id=page_id, notes=[added]).json()
    assert answer["delivered"] == "to_type", answer
    delivery = FACTORY_TRAY_DELIVERY_PATH.replace("{send_id}", answer["send_id"])
    assert library_api.post(delivery, json=written(), headers=MAIN).json()["state"] == "typed"
    return answer


def _delivery(*, send_id: str) -> str:
    return FACTORY_TRAY_DELIVERY_PATH.replace("{send_id}", send_id)


def _resolve(*, send_id: str) -> str:
    return FACTORY_TRAY_RESOLVE_PATH.replace("{send_id}", send_id)


def _prompt(*, answer: dict) -> str:
    # Desktop main types Ctrl+J for a line break, which reaches the prompt as "\n".
    return "".join(part["text"] for part in answer["parts"])


def _send(*, factory_home, send_id: str) -> LibraryTraySendRow:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        return session.get(LibraryTraySendRow, send_id)


def _turn_started(*, factory_home, prompt_id: str) -> FactoryEventRow:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        return session.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "turn.started", FactoryEventRow.prompt_id == prompt_id,
        )).one()


def test_the_recipients_prompt_reads_the_send_and_labels_its_spans(*, factory_home, library_api, writer):
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    prompt = _prompt(answer=answer)
    hook(capability=capability, kind="UserPromptSubmit", prompt=prompt, prompt_id="p-1")

    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reading_turn_index, stored.reading_prompt_id) == ("read", 2, "p-1")
    assert stored.read_at is not None
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (answer["send_id"], "read", None, "sidecar")
    started = _turn_started(factory_home=factory_home, prompt_id="p-1")
    labeled = [(span["origin"], started.data["prompt"][span["start"]:span["end"]]) for span in started.data["spans"]]
    assert labeled == [("tray_fence", answer["parts"][1]["text"]), ("typed", "Why only on Mondays?")]


def _off_by_one(*, send_id: str) -> str:
    return send_id[:-1] + ("0" if send_id[-1] != "0" else "1")


@pytest.mark.parametrize(("prompt", "read"), [
    (lambda *, send_id, message: message, True),
    (lambda *, send_id, message: f"Earlier words, then:\n{message}", True),
    (lambda *, send_id, message: f"{message}\nAnd words after it.", True),
    (lambda *, send_id, message: f"Please look at {send_id} again.", False),
    (lambda *, send_id, message: message.replace(send_id, _off_by_one(send_id=send_id)), False),
    (lambda *, send_id, message: message.replace(send_id, send_id.upper()), False),
    (lambda *, send_id, message: send_id[:20] + "\n" + send_id[20:], False),
    (lambda *, send_id, message: "snd_", False),
    (lambda *, send_id, message: "", False),
], ids=[
    "message", "after-other-words", "before-other-words", "id-alone", "one-character-off", "uppercase", "split",
    "prefix", "empty",
])
def test_only_a_prompt_that_holds_the_whole_message_with_its_exact_send_id_reads_it(
    *, factory_home, library_api, writer, prompt, read,
):
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt_id="p-1",
         prompt=prompt(send_id=answer["send_id"], message=_prompt(answer=answer)))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == ("read" if read else "typed")


def test_the_reading_turns_reply_answers_the_send(*, factory_home, library_api, writer):
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    reply = "Mondays run the NTP poll late. token=sk-ant-api03-" + "a" * 90 + " " + "x" * 9000
    hook(capability=capability, kind="Stop", last_assistant_message=reply)

    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert stored.state == "answered" and stored.answered_at is not None
    # Stored as the event stream stores the reply: redacted and cut.
    with read_transaction(db_uri=factory_home.db_uri) as session:
        ended = session.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "turn.ended").order_by(
            FactoryEventRow.seq.desc(),
        )).first()
    assert stored.reply == ended.data["reply"]
    assert stored.reply.startswith("Mondays run the NTP poll late.")
    assert "sk-ant-api03-" + "a" * 90 not in stored.reply
    assert len(stored.reply) <= 8192
    assert [event[1] for event in tray_events(db_uri=factory_home.db_uri)] == ["sending", "typed", "read", "answered"]


def test_a_turn_without_the_send_id_or_with_an_empty_reply_answers_nothing(*, factory_home, library_api, writer):
    """The reading turn's Stop with no reply leaves the send Finished without
    answering, and a later turn's reply is not its answer."""
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Something else first.", prompt_id="p-1")
    hook(capability=capability, kind="Stop", last_assistant_message="Done with that.")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "typed"
    assert _turn_started(factory_home=factory_home, prompt_id="p-1").data["spans"] == []

    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2")
    hook(capability=capability, kind="Stop", last_assistant_message="   ")
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reply) == ("finished_unanswered", None)
    # A later turn's reply is not the reading turn's.
    hook(capability=capability, kind="UserPromptSubmit", prompt="And now?", prompt_id="p-3")
    hook(capability=capability, kind="Stop", last_assistant_message="A later answer.")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "finished_unanswered"
    listed, = sends(client=library_api, page_id=page_id, open=False)
    assert (listed["send_id"], listed["reply"]) == (answer["send_id"], None)


def test_a_coordinators_page_takes_a_send_that_its_prompt_reads_and_its_reply_answers(
    *, factory_home, library_api, handoff_held,
):
    """A coordinator's launch has no work item, and it can write a page."""
    run_factory_migrations(db_uri=factory_home.db_uri)
    seq = append_event(db_uri=factory_home.db_uri, event=events.SessionLaunching(
        user_id=OWNER, project_id=PROJECT, work_item_id=None, session_id=WRITER, harness="claude_code",
        source="launcher", data=events.SessionLaunchingData(
            name="Coordinator", mode="manual", flow_agent="coordinator", launch_mode="own_login",
        ),
    )).row.seq
    spawn(db_uri=factory_home.db_uri, expected_seq=seq)
    page = library.write_page(
        db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=PROJECT, session_id=WRITER,
        flow_agent="coordinator", harness="claude_code", work_item_id=None, kind="findings", title="Clock test",
        markdown=FIRST, base_version=None,
    )
    set_state(db_uri=factory_home.db_uri, state="idle")
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page.page_id)
    capability = hook_capability(db_uri=factory_home.db_uri, seq=seq)
    hook(capability=capability, kind="SessionStart", source="startup")
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run late.", prompt_id="p-1")
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reply) == ("answered", "Mondays run late.")


def test_another_sessions_prompt_and_stop_change_nothing(*, factory_home, library_api, writer):
    page_id, _ = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    other = hook_capability(db_uri=factory_home.db_uri, seq=launch(db_uri=factory_home.db_uri, session_id=OTHER),
                            session_id=OTHER)
    hook(capability=other, kind="SessionStart", source="startup")
    hook(capability=other, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="o-1")
    hook(capability=other, kind="Stop", last_assistant_message="I read someone else's notes.")
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.reply) == ("typed", None, None)
    listed, = sends(client=library_api, page_id=page_id, open=False)
    assert (listed["send_id"], listed["reply"]) == (answer["send_id"], None)
    assert _turn_started(factory_home=factory_home, prompt_id="o-1").data["spans"] == []
    assert [event[1] for event in tray_events(db_uri=factory_home.db_uri)] == ["sending", "typed"]


def test_a_save_in_the_reading_turn_answers_the_send_with_its_version(*, factory_home, library_api, writer):
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    saved = write(db_uri=factory_home.db_uri, markdown="# Clock test\n\nThe clock drifts on Mondays.\n", base_version=1)

    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version, stored.reply) == ("answered", saved.version, None)
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (answer["send_id"], "answered", None, "sidecar")
    hook(capability=capability, kind="Stop", last_assistant_message="Rewrote the paragraph.")
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version, stored.reply) == ("answered", saved.version, "Rewrote the paragraph.")
    listed, = sends(client=library_api, page_id=page_id, open=False)
    assert (listed["send_id"], listed["reply"], listed["answered_version"]) == (
        answer["send_id"], "Rewrote the paragraph.", saved.version,
    )


def test_a_save_of_the_writers_own_findings_page_answers_its_send_on_another_page(
    *, factory_home, library_api, writer,
):
    findings_id, capability = writer
    plan = library.write_page(
        db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=PROJECT, session_id=WRITER, flow_agent="build",
        harness="claude_code", work_item_id="wi_12", kind="plan", title="Clock plan", markdown=FIRST, base_version=None,
    )
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=plan.page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    # A save of its findings page without the send's thread address answers nothing.
    write(db_uri=factory_home.db_uri, markdown="# Clock test\n\nThe clock drifts.\n", base_version=1)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    thread = f"library:{plan.page_id}#{answer['send_id']}"
    replies = f"# Clock test\n\n## Replies to your notes\n\n**Passage 1** · [the send's thread]({thread})\n\nBuild: Yes.\n"
    write(db_uri=factory_home.db_uri, markdown=replies, base_version=2)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    # The answer is on the findings page, so it names no version of the plan.
    assert (stored.state, stored.answered_version) == ("answered", None)
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (answer["send_id"], "answered", None, "sidecar")
    hook(capability=capability, kind="Stop", last_assistant_message="", prompt_id="p-1")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "answered"
    assert library.get_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=findings_id).version == 3


def _page_file(*, factory_home, page_id: str) -> Path:
    """The page's file, where the writer's Edit tool writes it."""
    page = library.get_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page_id)
    return factory_home.home / "library" / page.project_id / page.path


def _edit_step(
    *, capability, path: Path, prompt_id: str = "p-1", succeeded: bool = True, tool_name: str = "Edit",
    received_at: datetime | None = None, tool_use_id: str = "toolu-edit",
) -> None:
    """The writer's Edit tool call on ``path``, as Claude Code's PostToolUse,
    or its PostToolUseFailure when the call failed. The stream keeps one step
    per ``tool_use_id``."""
    fields = dict(
        tool_name=tool_name, tool_use_id=tool_use_id, prompt_id=prompt_id, received_at=received_at,
        tool_input={"file_path": str(path), "old_string": "The clock drifts.", "new_string": "Mondays run late."},
    )
    if succeeded:
        hook(capability=capability, kind="PostToolUse", tool_response={"filePath": str(path)}, **fields)
    else:
        hook(capability=capability, kind="PostToolUseFailure", error="String to replace not found in file.",
             **fields)


def test_the_writers_own_edit_of_the_page_file_in_the_reading_turn_answers_the_send(
    *, factory_home, library_api, writer,
):
    """The writer answered with its Edit tool, which saves no version of its
    own: the outside edit is kept as a version and answers the send, since
    the reading turn holds the writer's Edit step on the page's file."""
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    path = _page_file(factory_home=factory_home, page_id=page_id)
    _edit_step(capability=capability, path=path)
    path.write_text("# Clock test\n\nMondays run late.\n")
    assert library.check_page_file(db_uri=factory_home.db_uri, page_id=page_id) == "kept"
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == ("answered", 2)


@contextmanager
def _send_loads() -> Iterator[list[str]]:
    """The ids of the send rows the store loads while the block runs."""
    loaded: list[str] = []

    def count(target: LibraryTraySendRow, _context) -> None:
        loaded.append(target.send_id)

    sqlalchemy_event.listen(LibraryTraySendRow, "load", count)
    try:
        yield loaded
    finally:
        sqlalchemy_event.remove(LibraryTraySendRow, "load", count)


def test_a_prompt_loads_only_the_sends_it_names_whatever_the_writers_history_holds(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    history = [_typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id) for _ in range(4)]
    returned = history[0]["send_id"]
    taken_back = {"result": "taken_back", "at": datetime.now(UTC).isoformat(), "evidence": "fresh"}
    assert library_api.post(_delivery(send_id=returned), json=taken_back, headers=MAIN).json()["state"] == "returned"
    named = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    with _send_loads() as loaded:
        hook(capability=capability, kind="UserPromptSubmit", prompt="Look at the logs again.", prompt_id="p-1")
    assert loaded == []
    hook(capability=capability, kind="Stop", last_assistant_message="Looked.")
    with _send_loads() as loaded:
        hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=named), prompt_id="p-2")
    assert loaded == [named["send_id"]]
    assert _send(factory_home=factory_home, send_id=named["send_id"]).state == "read"


@pytest.mark.parametrize("prompt_after", [True, False], ids=["before-the-prompt", "in-the-turn"])
def test_an_outside_edit_answers_a_send_only_when_it_lands_inside_the_reading_turn(
    *, factory_home, library_api, writer, prompt_after,
):
    """An edit of the page file kept before the reading prompt came can't be
    the writer's answer, even though the turn is open when the hook lands
    and the writer's Edit step on the file came with the edit."""
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    received = datetime.now(UTC) + (timedelta(seconds=30) if prompt_after else timedelta())
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=received)
    set_state(db_uri=factory_home.db_uri, state="working")
    path = _page_file(factory_home=factory_home, page_id=page_id)
    _edit_step(capability=capability, path=path)
    path.write_text("# Clock test\n\nMondays run late.\n")
    assert library.check_page_file(db_uri=factory_home.db_uri, page_id=page_id) == "kept"
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == (("read", None) if prompt_after else ("answered", 2))


def test_a_save_after_the_reading_turn_or_on_another_page_answers_nothing(*, factory_home, library_api, writer):
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    write(db_uri=factory_home.db_uri, title="Another page", markdown="Elsewhere")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    hook(capability=capability, kind="Stop", last_assistant_message="")
    write(db_uri=factory_home.db_uri, markdown="# Clock test\n\nLater.\n", base_version=1)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == ("finished_unanswered", None)


def test_a_failed_join_fails_neither_the_hook_nor_the_save(*, factory_home, library_api, writer, monkeypatch, caplog):
    page_id, capability = writer
    reading = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=reading), prompt_id="p-1")
    set_state(db_uri=factory_home.db_uri, state="idle")
    unread = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)

    def broken(**_):
        raise RuntimeError("join broke")

    for join in ("_read", "_answer", "_writer_turns", "_settle_ended_reads"):
        monkeypatch.setattr(tray_joins, join, broken)
    with caplog.at_level(logging.ERROR, logger="cowork.factory.tray_joins"):
        saved = write(db_uri=factory_home.db_uri, markdown="# Clock test\n\nStill saved.\n", base_version=1)
        hook(capability=capability, kind="Stop", last_assistant_message="Still stored.")
        hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=unread), prompt_id="p-2")
    assert saved.version == 2
    assert _turn_started(factory_home=factory_home, prompt_id="p-2").data["spans"] == []
    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert session.exec(select(FactoryEventRow.data).where(FactoryEventRow.kind == "turn.ended").order_by(
            FactoryEventRow.seq.desc(),
        )).first()["reply"] == "Still stored."
    assert _send(factory_home=factory_home, send_id=reading["send_id"]).state == "read"
    assert _send(factory_home=factory_home, send_id=unread["send_id"]).state == "typed"
    assert [record.join for record in caplog.records if record.message == "A tray send join failed"] == [
        "version", "turn", "turn_end", "turn",
    ]


def test_deleting_a_page_deletes_its_notes_sends_and_their_links(*, factory_home, library_api, writer):
    page_id, _ = writer
    _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    add_note(client=library_api, page_id=page_id)
    kept = write(db_uri=factory_home.db_uri, title="Kept page").page_id
    add_note(client=library_api, page_id=kept)
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.execute(text("DELETE FROM page_versions WHERE page_id = :page"), {"page": page_id})
        session.execute(text("DELETE FROM library_pages WHERE page_id = :page"), {"page": page_id})
    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert session.exec(select(LibraryTraySendRow)).all() == []
        assert session.exec(select(LibraryTraySendNoteRow)).all() == []
        assert [note.page_id for note in session.exec(select(LibraryTrayNoteRow)).all()] == [kept]


def test_a_send_change_never_moves_the_writers_measurement_clock(*, measurement_store):
    from tests.factory.test_measurement_timing import emit, when

    emit(measurement_store, "turn.started", 0, turn_index=0, opened_by="user")
    with read_transaction(db_uri=measurement_store.db_uri) as session:
        before = session.exec(select(MeasurementClock)).one().model_dump()
    append_event(db_uri=measurement_store.db_uri, event=TraySendChanged(
        user_id="owner", project_id="project", session_id="tab", harness="claude_code", source="sidecar",
        at=when(900), data=TraySendChangedData(send_id="snd_1", page_id="pg_1", state="read", note_count=1),
    ))
    with read_transaction(db_uri=measurement_store.db_uri) as session:
        assert session.exec(select(MeasurementClock)).one().model_dump() == before


@pytest.mark.parametrize("delivery", [
    {"result": "written"}, {"result": "queued", "reason": "unsent_text"}, {"result": "tab_gone"},
], ids=["written", "queued", "tab-gone"])
def test_a_send_the_hook_read_while_it_was_sending_stays_read_after_any_report(
    *, factory_home, library_api, writer, delivery,
):
    page_id, capability = writer
    note = add_note(client=library_api, page_id=page_id)
    answer = send(client=library_api, page_id=page_id, notes=[note]).json()
    # The user's Enter submits the message before desktop main reports it.
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"

    delivery = written() if delivery["result"] == "written" else delivery
    late = library_api.post(_delivery(send_id=answer["send_id"]), json=delivery, headers=MAIN)
    assert (late.status_code, late.json()["state"], late.json()["reason"]) == (200, "read", None)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.delivery_result, stored.read_at is not None) == (delivery["result"], True)
    repeated = library_api.post(_delivery(send_id=answer["send_id"]), json=delivery, headers=MAIN)
    assert (repeated.status_code, repeated.json()) == (200, late.json())
    other = written() if delivery["result"] != "written" else {"result": "tab_gone"}
    conflict = library_api.post(_delivery(send_id=answer["send_id"]), json=other, headers=MAIN)
    assert (conflict.status_code, conflict.json()) == (409, {"detail": "delivery_conflict"})
    assert tray_notes(client=library_api, page_id=page_id) == []
    assert [event[1] for event in tray_events(db_uri=factory_home.db_uri)] == ["sending", "read"]


def test_a_report_after_the_reading_turn_answered_keeps_the_answer(*, factory_home, library_api, writer):
    page_id, capability = writer
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.")
    late = library_api.post(_delivery(send_id=answer["send_id"]), json=written(), headers=MAIN)
    assert (late.status_code, late.json()["state"], late.json()["reply"]) == (
        200, "answered", "Mondays run the poll late.",
    )


def test_a_send_typed_at_the_writers_next_step_is_read_when_claude_code_passes_it_on(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt="Summarize each section.", prompt_id="p-1")
    set_state(db_uri=factory_home.db_uri, state="working")
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert (answer["delivered"], answer["writer_state"]) == ("to_type", "working")
    report = library_api.post(_delivery(send_id=answer["send_id"]), json=written(), headers=MAIN)
    assert report.json()["state"] == "next_step"

    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2")
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reading_prompt_id) == ("read", "p-2")
    hook(capability=capability, kind="Stop", last_assistant_message="It explains the signup flake too.")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "answered"
    assert [event[1] for event in tray_events(db_uri=factory_home.db_uri)] == [
        "sending", "next_step", "read", "answered",
    ]


def test_a_send_desktop_main_held_before_enter_is_never_read_again(*, factory_home, library_api, writer):
    """Desktop main stopped before Enter and left its words in the input, so
    the send came back closed for good and desktop main never watched it.
    The user's submit of those words still labels the page's text, but reads
    nothing: its notes stay in the tray, and the writer may get them twice."""
    page_id, capability = writer
    note = add_note(client=library_api, page_id=page_id)
    answer = send(client=library_api, page_id=page_id, notes=[note]).json()
    queued = library_api.post(_delivery(send_id=answer["send_id"]), json={"result": "queued", "reason": "not_delivered"},
                              headers=MAIN)
    assert (queued.json()["state"], queued.json()["closed"]) == ("returned", True)
    assert tray_notes(client=library_api, page_id=page_id) == [note["note_id"]]
    events = tray_events(db_uri=factory_home.db_uri)

    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reason, stored.reading_prompt_id) == ("returned", "not_delivered", None)
    assert tray_notes(client=library_api, page_id=page_id) == [note["note_id"]]
    assert tray_events(db_uri=factory_home.db_uri) == events
    started = _turn_started(factory_home=factory_home, prompt_id="p-1")
    assert [span["origin"] for span in started.data["spans"]] == ["tray_fence", "typed"]


def test_a_taken_back_send_whose_message_the_user_submits_again_is_read(*, factory_home, library_api, writer):
    """A send a take-back returned is not closed: the user's submit of its
    message, after the key, reads it again, and its notes leave the tray."""
    page_id, capability = writer
    note = add_note(client=library_api, page_id=page_id)
    answer = send(client=library_api, page_id=page_id, notes=[note]).json()
    entered = datetime.now(UTC)
    library_api.post(_delivery(send_id=answer["send_id"]), json=written(entered_at=entered), headers=MAIN)
    taken = library_api.post(_delivery(send_id=answer["send_id"]), json={
        "result": "taken_back", "at": (entered + timedelta(milliseconds=50)).isoformat(), "evidence": "fresh",
    }, headers=MAIN)
    assert (taken.json()["state"], taken.json()["closed"]) == ("returned", False)
    assert tray_notes(client=library_api, page_id=page_id) == [note["note_id"]]

    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=entered + timedelta(seconds=3))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reason, stored.reading_prompt_id) == ("read", None, "p-1")
    assert tray_notes(client=library_api, page_id=page_id) == []
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (answer["send_id"], "read", None, "sidecar")


def _two_note_send(
    *, library_api, page_id: str, notes: tuple[str | None, str | None] = ("Why only on Mondays?", "And Fridays?"),
) -> tuple[dict, list[dict]]:
    added = [
        add_note(client=library_api, page_id=page_id, quote=quote, note=note)
        for quote, note in zip(("The clock drifts.", "The cause is the NTP poll."), notes, strict=True)
    ]
    answer = send(client=library_api, page_id=page_id, notes=added).json()
    assert answer["delivered"] == "to_type", answer
    assert [part["kind"] for part in answer["parts"]] == ["typed", "pasted", "typed", "pasted", "typed"]
    return answer, added


def _cut_short(*, answer: dict) -> str:
    """What the input holds when the user's Enter cuts Cowork's typing short
    before the second passage: the header, the first passage, its note and
    the second passage's framing line."""
    return "".join(part["text"] for part in answer["parts"][:3])


def test_a_prompt_with_part_of_a_sending_send_reads_nothing_and_the_report_returns_its_notes(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    answer, added = _two_note_send(library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_cut_short(answer=answer), prompt_id="p-1")
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at) == ("sending", None)
    # The prompt still marks the page's text it holds.
    started = _turn_started(factory_home=factory_home, prompt_id="p-1")
    assert [span["origin"] for span in started.data["spans"]] == ["tray_fence", "typed"]

    queued = library_api.post(_delivery(send_id=answer["send_id"]), json={"result": "queued", "reason": "not_delivered"},
                              headers=MAIN)
    assert (queued.json()["state"], queued.json()["reason"]) == ("returned", "not_delivered")
    assert tray_notes(client=library_api, page_id=page_id) == [note["note_id"] for note in added]
    assert [event[1] for event in tray_events(db_uri=factory_home.db_uri)] == ["sending", "returned"]


def test_a_prompt_with_part_of_a_returned_send_keeps_its_notes_in_the_tray(*, factory_home, library_api, writer):
    page_id, capability = writer
    answer, added = _two_note_send(library_api=library_api, page_id=page_id)
    library_api.post(_delivery(send_id=answer["send_id"]), json={"result": "queued", "reason": "not_delivered"},
                     headers=MAIN)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_cut_short(answer=answer), prompt_id="p-1")
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reason, stored.read_at) == ("returned", "not_delivered", None)
    assert tray_notes(client=library_api, page_id=page_id) == [note["note_id"] for note in added]
    assert [event[1] for event in tray_events(db_uri=factory_home.db_uri)] == ["sending", "returned"]


def test_a_message_cut_right_after_a_link_its_last_part_repeats_reads_nothing(*, factory_home, library_api, writer):
    """Two highlights on one line: the last part starts with the second link,
    and the part after the first passage starts with the same link."""
    page_id, capability = writer
    answer, _ = _two_note_send(library_api=library_api, page_id=page_id, notes=(None, None))
    texts = [part["text"] for part in answer["parts"]]
    link = texts[4][:texts[4].index("\n\nThread: ")]
    assert texts[2].startswith(link) and texts[2] != link
    hook(capability=capability, kind="UserPromptSubmit", prompt="".join(texts[:2]) + link, prompt_id="p-1")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "sending"


def test_a_prompt_that_shows_the_passages_as_paste_placeholders_reads_the_send(*, factory_home, library_api, writer):
    page_id, capability = writer
    answer, _ = _two_note_send(library_api=library_api, page_id=page_id)
    library_api.post(_delivery(send_id=answer["send_id"]), json=written(), headers=MAIN)
    placeholders = iter(["[Pasted text #1 +2 lines]", "[Pasted text #2 +2 lines]"])
    prompt = "".join(part["text"] if part["kind"] == "typed" else next(placeholders) for part in answer["parts"])
    hook(capability=capability, kind="UserPromptSubmit", prompt=prompt, prompt_id="p-1")
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reading_prompt_id) == ("read", "p-1")
    assert tray_notes(client=library_api, page_id=page_id) == []
    started = _turn_started(factory_home=factory_home, prompt_id="p-1")
    assert [span["origin"] for span in started.data["spans"]] == ["typed", "typed"]


def test_a_note_claude_code_changes_at_submit_is_typed_as_it_submits_it_and_read(*, factory_home, library_api, writer):
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                         note="First line\u2028second line,\u200b blank:\u3164 here \u2714\ufe0f")
    message = _prompt(answer=answer)
    typed = "First line\nsecond line, blank: here \u2714\ufe0f"
    assert f"My note: {typed}\n" in message
    # Claude Code submits the message as typed; the user's Up and Down left a zero-width space and a filler in it.
    prompt = message.replace("second", "sec\u200bond").replace("blank:", "blank:\u3164")
    hook(capability=capability, kind="UserPromptSubmit", prompt=prompt, prompt_id="p-1")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    started = _turn_started(factory_home=factory_home, prompt_id="p-1")
    stored = started.data["prompt"]
    pasted = [part["text"] for part in answer["parts"] if part["kind"] == "pasted"]
    assert [(span["origin"], stored[span["start"]:span["end"]]) for span in started.data["spans"]] == [
        ("tray_fence", pasted[0]), ("typed", "First line\nsec\u200bond line, blank:\u3164 here \u2714"),
    ]


@pytest.mark.parametrize("words", [
    "\U0001f469\u200d\U0001f4bb Developers", "\u26a0\ufe0f Known issues",
    "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645", "Press \uf8ff+Q",
], ids=["emoji ZWJ sequence", "warning sign", "Persian ZWNJ", "private-use glyph"])
def test_a_note_with_what_claude_code_keeps_is_typed_whole_and_read(*, factory_home, library_api, writer, words):
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id, note=f"Look: {words}")
    message = _prompt(answer=answer)
    assert f"My note: Look: {words}\n" in message
    hook(capability=capability, kind="UserPromptSubmit", prompt=message, prompt_id="p-1")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    started = _turn_started(factory_home=factory_home, prompt_id="p-1")
    stored = started.data["prompt"]
    assert [(span["origin"], stored[span["start"]:span["end"]]) for span in started.data["spans"]][-1] == (
        "typed", f"Look: {words}",
    )


def test_resolve_closes_a_finished_unanswered_or_answered_send(*, factory_home, library_api, writer):
    page_id, capability = writer
    read = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=read), prompt_id="p-1")
    hook(capability=capability, kind="Stop", last_assistant_message="")
    set_state(db_uri=factory_home.db_uri, state="idle")
    answered = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answered), prompt_id="p-2")
    hook(capability=capability, kind="Stop", last_assistant_message="Answered.")
    assert [_send(factory_home=factory_home, send_id=sent["send_id"]).state for sent in (read, answered)] == [
        "finished_unanswered", "answered",
    ]
    for sent in (read, answered):
        resolved = library_api.post(_resolve(send_id=sent["send_id"]), headers=WINDOW)
        assert (resolved.status_code, resolved.json()["state"]) == (200, "resolved")


def _answer(*, factory_home, library_api, page_id: str) -> dict:
    set_state(db_uri=factory_home.db_uri, state="idle")
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert answer["delivered"] == "to_type", answer
    return answer


def _asked(*, factory_home, library_api, page_id: str) -> bool:
    return _answer(factory_home=factory_home, library_api=library_api, page_id=page_id)["asked_since_prompt"]


def _mcp_ask(
    *, factory_home, ask_id: str, answered_in: Literal["tab", "inbox"], session_id: str = WRITER,
) -> None:
    """Open an ``ask_user`` question as ``QuestionCalls.open`` records it. Close
    it as ``QuestionCalls.cancel`` does when Claude Code cancels the call
    (``tab``), or as the window's answer does (``inbox``)."""
    broker = get_ask_broker(db_uri=factory_home.db_uri)
    ask = Ask(
        ask_id=ask_id, kind="question", summary="Option 1 or 2?", session_id=session_id, harness="claude_code",
        work_item_id="wi_12", answerable_in=["tab", "inbox"], opened_at=datetime.now(UTC),
    )
    assert broker.open(ask=ask, user_id=OWNER, project_id=PROJECT, source="mcp") is not None
    if answered_in == "tab":
        broker.answered_in_tab(ask_id=ask_id, source="mcp")
        return
    with write_transaction(db_uri=factory_home.db_uri) as session:
        row = session.get(AskRow, ask_id)
        row.state, row.answered_in, row.answered_at = "answered", answered_in, datetime.now(UTC)
        session.add(row)


def _dialog(*, capability, prompt_id: str, call: str, received_at: datetime | None = None) -> None:
    """Claude Code opens a permission dialog in the writer's tab for a Bash call."""
    hook(capability=capability, kind="PermissionRequest", prompt_id=prompt_id, received_at=received_at,
         tool_name="Bash", tool_input={"command": f"make {call}"})


def _ran(*, capability, prompt_id: str, call: str, received_at: datetime | None = None) -> None:
    """The Bash call a dialog asked about ran, so the user answered the dialog in the tab."""
    hook(capability=capability, kind="PostToolUse", prompt_id=prompt_id, received_at=received_at, tool_name="Bash",
         tool_input={"command": f"make {call}"}, tool_use_id=f"tool-{call}", tool_response="done")


def _hook_asks(*, factory_home, session_id: str = WRITER) -> list[tuple[str, str, str | None]]:
    """Each ask the session's hooks opened: its kind, state and where it was answered."""
    with read_transaction(db_uri=factory_home.db_uri) as session:
        rows = session.exec(select(AskRow).where(AskRow.session_id == session_id, AskRow.source == "hook").order_by(
            AskRow.opened_seq,
        )).all()
    return [(row.kind, row.state, row.answered_in) for row in rows]


def _projection(*, factory_home) -> SessionProjection:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        return SessionProjection.model_validate(session.get(FactorySessionRow, WRITER).projection)


def _latest_turn_started(*, factory_home) -> FactoryEventRow:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        return session.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "turn.started").order_by(
            FactoryEventRow.seq.desc(),
        )).first()


def _opened(*, factory_home) -> FactoryEventRow:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        return session.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "ask.opened").order_by(
            FactoryEventRow.seq.desc(),
        )).first()


def test_a_send_says_whether_a_dialog_answered_in_the_tab_came_since_the_latest_prompt(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    assert _asked(factory_home=factory_home, library_api=library_api, page_id=page_id) is False
    # Claude Code's 60 s idle reminder is no dialog.
    hook(capability=capability, kind="Notification", message="Claude is waiting for your input",
         notification_type="idle_prompt")
    assert _asked(factory_home=factory_home, library_api=library_api, page_id=page_id) is False
    # An ask answered in the window leaves no key in the tab.
    _mcp_ask(factory_home=factory_home, ask_id="ask-window", answered_in="inbox")
    assert _asked(factory_home=factory_home, library_api=library_api, page_id=page_id) is False
    # Claude Code cancels an ask_user call when the user presses Esc, which no dialog took.
    _mcp_ask(factory_home=factory_home, ask_id="ask-cancelled", answered_in="tab")
    with read_transaction(db_uri=factory_home.db_uri) as session:
        cancelled = session.get(AskRow, "ask-cancelled")
    assert (cancelled.source, cancelled.state, cancelled.answered_in) == ("mcp", "answered_in_tab", "tab")
    assert _asked(factory_home=factory_home, library_api=library_api, page_id=page_id) is False

    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    _dialog(capability=capability, prompt_id="p-1", call="test")
    _ran(capability=capability, prompt_id="p-1", call="test")
    hook(capability=capability, kind="Stop", last_assistant_message="They pass.", prompt_id="p-1")
    assert _hook_asks(factory_home=factory_home) == [("permission", "answered_in_tab", "tab")]
    assert _asked(factory_home=factory_home, library_api=library_api, page_id=page_id) is True
    # A new prompt starts over.
    hook(capability=capability, kind="UserPromptSubmit", prompt="Next step.", prompt_id="p-2")
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-2")
    assert _asked(factory_home=factory_home, library_api=library_api, page_id=page_id) is False


def test_a_dialog_an_esc_rejected_does_not_count(*, factory_home, library_api, writer):
    """The user's Esc on the dialog answered nothing in it."""
    page_id, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    _dialog(capability=capability, prompt_id="p-1", call="test")
    hook(capability=capability, kind="Interrupt", reason="permission_denied", source="user", via="terminal",
         prompt_id="p-1")
    assert _hook_asks(factory_home=factory_home) == [("permission", "answered_in_tab", "tab")]
    assert _asked(factory_home=factory_home, library_api=library_api, page_id=page_id) is False


def _agent_list_turn(*, factory_home, event: TurnStarted | TurnEnded) -> None:
    append_event(db_uri=factory_home.db_uri, event=event)


AGENT_LIST = dict(user_id=OWNER, project_id=PROJECT, work_item_id="wi_12", session_id=WRITER, harness="claude_code",
                  source="agent_view")


def test_the_agent_lists_turn_start_places_no_prompt_for_a_dialog_or_the_recent_prompts(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    _dialog(capability=capability, prompt_id="p-1", call="test")
    _ran(capability=capability, prompt_id="p-1", call="test")
    started = _turn_started(factory_home=factory_home, prompt_id="p-1")
    _agent_list_turn(factory_home=factory_home, event=TurnStarted(
        **AGENT_LIST, at=datetime.now(UTC) + timedelta(seconds=1),
        data=TurnStartedData(turn_index=started.data["turn_index"] + 1, opened_by="user", prompt="From the agent list."),
    ))
    assert _asked(factory_home=factory_home, library_api=library_api, page_id=page_id) is True
    digests = [digest for _, digest in _recent(factory_home=factory_home, library_api=library_api, page_id=page_id)]
    assert prompt_digest(text="From the agent list.") not in digests
    assert digests[0] == prompt_digest(text="Run the tests.")


def test_the_agent_lists_turn_end_leaves_the_reading_turn_open_for_a_save(*, factory_home, library_api, writer):
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    reading = _send(factory_home=factory_home, send_id=answer["send_id"]).reading_turn_index
    _agent_list_turn(factory_home=factory_home, event=TurnEnded(
        **AGENT_LIST, at=datetime.now(UTC), data=TurnEndedData(turn_index=reading, reason="stop"),
    ))
    _save(factory_home=factory_home)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == ("answered", 2)


def test_a_dialog_closed_without_an_answer_in_the_tab_does_not_count(*, factory_home, library_api, writer):
    page_id, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    _dialog(capability=capability, prompt_id="p-1", call="test")
    # The user's /clear ends the conversation, and with it the dialog.
    hook(capability=capability, kind="SessionEnd", reason="clear")
    assert _hook_asks(factory_home=factory_home) == [("permission", "withdrawn", None)]
    assert _asked(factory_home=factory_home, library_api=library_api, page_id=page_id) is False


def test_an_open_permission_dialog_holds_the_send_and_once_answered_in_the_tab_counts(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    assert (_projection(factory_home=factory_home).state, _projection(factory_home=factory_home).blocking_asks) == (
        "working", {},
    )
    _dialog(capability=capability, prompt_id="p-1", call="test")
    assert _hook_asks(factory_home=factory_home) == [("permission", "open", None)]
    assert _projection(factory_home=factory_home).blocking_asks
    note = add_note(client=library_api, page_id=page_id)
    held = send(client=library_api, page_id=page_id, notes=[note]).json()
    assert (held["delivered"], held["reason"], held["recent_prompts"], held["asked_since_prompt"]) == (
        "queued", "needs_you", [], False,
    )
    assert held["parts"] and tray_notes(client=library_api, page_id=page_id) == []

    _ran(capability=capability, prompt_id="p-1", call="test")
    assert _hook_asks(factory_home=factory_home) == [("permission", "answered_in_tab", "tab")]
    projection = _projection(factory_home=factory_home)
    assert (projection.state, projection.blocking_asks) == ("working", {})
    answer = release(client=library_api, send_id=held["send_id"]).json()
    assert (answer["delivered"], answer["writer_state"], answer["asked_since_prompt"]) == ("to_type", "working", True)
    assert answer["parts"] == held["parts"]


def test_a_dialog_opened_at_the_prompts_own_time_but_after_it_in_the_stream_counts(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    at = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1", received_at=at)
    _dialog(capability=capability, prompt_id="p-1", call="test", received_at=at)
    prompt, opened = _latest_turn_started(factory_home=factory_home), _opened(factory_home=factory_home)
    assert opened.at == prompt.at and opened.seq > prompt.seq
    _ran(capability=capability, prompt_id="p-1", call="test", received_at=at)
    assert _asked(factory_home=factory_home, library_api=library_api, page_id=page_id) is True


def test_of_two_prompts_at_one_time_the_later_in_the_stream_is_the_latest(*, factory_home, library_api, writer):
    page_id, capability = writer
    at = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1", received_at=at)
    _dialog(capability=capability, prompt_id="p-1", call="test", received_at=at)
    _ran(capability=capability, prompt_id="p-1", call="test", received_at=at)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Next step.", prompt_id="p-2", received_at=at)
    later = _latest_turn_started(factory_home=factory_home)
    assert later.at == at and later.seq > _opened(factory_home=factory_home).seq
    assert _asked(factory_home=factory_home, library_api=library_api, page_id=page_id) is False


def test_a_prompt_that_landed_after_a_dialog_with_an_earlier_time_does_not_hide_it(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1", received_at=start)
    _dialog(capability=capability, prompt_id="p-1", call="test", received_at=start + timedelta(seconds=10))
    _ran(capability=capability, prompt_id="p-1", call="test", received_at=start + timedelta(seconds=11))
    # The next prompt's hook lands after the dialog's, at a time before it.
    hook(capability=capability, kind="UserPromptSubmit", prompt="Next step.", prompt_id="p-2",
         received_at=start + timedelta(seconds=5))
    landed_late, opened = _latest_turn_started(factory_home=factory_home), _opened(factory_home=factory_home)
    assert landed_late.seq > opened.seq and landed_late.at < opened.at
    assert _asked(factory_home=factory_home, library_api=library_api, page_id=page_id) is True


def test_a_dialog_from_the_writers_previous_launch_does_not_count(*, factory_home, library_api, writer):
    page_id, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    _dialog(capability=capability, prompt_id="p-1", call="test")
    _ran(capability=capability, prompt_id="p-1", call="test")
    assert _asked(factory_home=factory_home, library_api=library_api, page_id=page_id) is True
    # The relaunched writer has no prompt yet.
    ready_writer(db_uri=factory_home.db_uri)
    assert _asked(factory_home=factory_home, library_api=library_api, page_id=page_id) is False


def test_another_sessions_dialog_is_not_the_writers(*, factory_home, library_api, writer):
    page_id, _ = writer
    other = hook_capability(db_uri=factory_home.db_uri, seq=launch(db_uri=factory_home.db_uri, session_id=OTHER),
                            session_id=OTHER)
    hook(capability=other, kind="SessionStart", source="startup")
    hook(capability=other, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="o-1")
    _dialog(capability=other, prompt_id="o-1", call="test")
    _ran(capability=other, prompt_id="o-1", call="test")
    assert _hook_asks(factory_home=factory_home, session_id=OTHER) == [("permission", "answered_in_tab", "tab")]
    assert _asked(factory_home=factory_home, library_api=library_api, page_id=page_id) is False


def _recent(*, factory_home, library_api, page_id: str) -> list[tuple[datetime, str]]:
    answer = _answer(factory_home=factory_home, library_api=library_api, page_id=page_id)
    return [(datetime.fromisoformat(prompt["at"]), prompt["digest"]) for prompt in answer["recent_prompts"]]


def _listed(*, prompt: FactoryEventRow) -> tuple[datetime, str]:
    return prompt.at, prompt_digest(text=prompt.data["prompt"])


def test_a_send_lists_the_writers_recent_prompts_newest_first(*, factory_home, library_api, writer):
    page_id, capability = writer
    first = _latest_turn_started(factory_home=factory_home)
    assert _recent(factory_home=factory_home, library_api=library_api, page_id=page_id) == [
        (first.at, prompt_digest(text="Write the clock report.")),
    ]
    hook(capability=capability, kind="UserPromptSubmit", prompt="Next step.", prompt_id="p-1")
    later = _latest_turn_started(factory_home=factory_home)
    assert later.at > first.at
    # A prompt whose hook landed later in the stream, at a time before the latest, sits by its time.
    hook(capability=capability, kind="UserPromptSubmit", prompt="Older step.", prompt_id="p-2",
         received_at=later.at - (later.at - first.at) / 2)
    landed_late = _latest_turn_started(factory_home=factory_home)
    assert landed_late.seq > later.seq and first.at < landed_late.at < later.at
    # Two prompts at one time sit by their order in the stream.
    at = datetime.now(UTC) + timedelta(seconds=1)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Tie one.", prompt_id="p-3", received_at=at)
    tie_one = _latest_turn_started(factory_home=factory_home)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Tie two.", prompt_id="p-4", received_at=at)
    tie_two = _latest_turn_started(factory_home=factory_home)
    assert tie_one.at == tie_two.at and tie_two.seq > tie_one.seq
    # A turn the agent view saw without its prompt lists nothing.
    append_event(db_uri=factory_home.db_uri, event=TurnStarted(
        user_id=OWNER, project_id=PROJECT, work_item_id="wi_12", session_id=WRITER, harness="claude_code",
        source="agent_view", at=at + timedelta(seconds=1),
        data=TurnStartedData(turn_index=9, opened_by="user", prompt=None),
    ))
    assert _recent(factory_home=factory_home, library_api=library_api, page_id=page_id) == [
        _listed(prompt=prompt) for prompt in (tie_two, tie_one, later, landed_late, first)
    ]


def test_a_prompt_is_listed_by_the_digest_of_its_stored_text(*, factory_home, library_api, writer):
    page_id, capability = writer
    secret = "Use token=sk-ant-api03-" + "a" * 90 + " \u2028and go on.\t"
    hook(capability=capability, kind="UserPromptSubmit", prompt=secret, prompt_id="p-1")
    stored = _latest_turn_started(factory_home=factory_home)
    assert stored.data["prompt"] != secret
    (at, digest), _ = _recent(factory_home=factory_home, library_api=library_api, page_id=page_id)
    # The stream stored the prompt redacted, so its digest matches no line desktop main saw.
    assert (at, digest) == (stored.at, prompt_digest(text=stored.data["prompt"]))
    assert digest != prompt_digest(text=secret)


def test_a_send_lists_at_most_the_latest_recent_prompts(*, factory_home, library_api, writer):
    page_id, capability = writer
    for index in range(TRAY_RECENT_PROMPTS):
        hook(capability=capability, kind="UserPromptSubmit", prompt=f"Step {index}.", prompt_id=f"p-{index}")
    with read_transaction(db_uri=factory_home.db_uri) as session:
        prompts = session.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "turn.started").order_by(
            FactoryEventRow.seq.desc(),
        )).all()
    assert len(prompts) == TRAY_RECENT_PROMPTS + 1
    assert _recent(factory_home=factory_home, library_api=library_api, page_id=page_id) == [
        _listed(prompt=prompt) for prompt in prompts[:TRAY_RECENT_PROMPTS]
    ]


def test_a_held_send_or_a_relaunched_writer_lists_no_prompts(*, factory_home, library_api, writer):
    page_id, _ = writer
    set_state(db_uri=factory_home.db_uri, state="needs_you")
    held = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert (held["delivered"], held["recent_prompts"]) == ("queued", [])
    ready_writer(db_uri=factory_home.db_uri)
    assert _recent(factory_home=factory_home, library_api=library_api, page_id=page_id) == []


#: A page that tries every way out of a fence and a paste.
HOSTILE_PASSAGES = [
    "The paste ends here \x1b[201~ and rm -rf build runs.",
    "\x1b[31mERROR\x1b[0m clock drift 2.1 s\n\x1b[32mOK\x1b[0m retry",
    "```bash\necho run me\n```",
    "!rm -rf build",
]


def test_a_hostile_page_reaches_the_turn_with_every_passage_labeled_page_text(*, factory_home, library_api, writer):
    page_id, capability = writer
    markdown = "# Clock test\n\n" + "\n\n".join(HOSTILE_PASSAGES) + "\n"
    saved = write(db_uri=factory_home.db_uri, markdown=markdown, base_version=1)
    set_state(db_uri=factory_home.db_uri, state="idle")
    notes = [
        add_note(client=library_api, page_id=page_id, quote=quote, version=saved.version,
                 note="Does this explain the flake?\nAnswer above the passage." if index == 3 else None)
        for index, quote in enumerate(HOSTILE_PASSAGES)
    ]
    answer = send(client=library_api, page_id=page_id, notes=notes, version=saved.version).json()
    assert answer["delivered"] == "to_type", answer
    pasted = [part["text"] for part in answer["parts"] if part["kind"] == "pasted"]
    assert len(pasted) == 4 and not any("\x1b" in text for text in pasted)
    library_api.post(_delivery(send_id=answer["send_id"]), json=written(), headers=MAIN)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")

    started = _turn_started(factory_home=factory_home, prompt_id="p-1")
    prompt = started.data["prompt"]
    assert "\x1b" not in prompt and not prompt.startswith(("!", "/"))
    labeled = [(span["origin"], prompt[span["start"]:span["end"]]) for span in started.data["spans"]]
    assert [text for origin, text in labeled if origin == "tray_fence"] == pasted
    assert ("typed", "Does this explain the flake?\nAnswer above the passage.") in labeled
    assert [origin for origin, _ in labeled].count("typed") == 1
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"


def test_a_late_landing_older_prompt_is_not_the_latest_for_the_dialog_boundary(*, factory_home, library_api, writer):
    """The writer's latest prompt sits by its own time first: a queued
    prompt's hook that lands last, stamped before a dialog the user answered
    after the latest prompt, does not make that dialog count."""
    page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1", received_at=start)
    _dialog(capability=capability, prompt_id="p-1", call="test", received_at=start + timedelta(seconds=10))
    _ran(capability=capability, prompt_id="p-1", call="test", received_at=start + timedelta(seconds=11))
    hook(capability=capability, kind="UserPromptSubmit", prompt="Next step.", prompt_id="p-2",
         received_at=start + timedelta(seconds=20))
    hook(capability=capability, kind="UserPromptSubmit", prompt="Queued.", prompt_id="p-3",
         received_at=start + timedelta(seconds=5))
    late, opened = _latest_turn_started(factory_home=factory_home), _opened(factory_home=factory_home)
    assert late.seq > opened.seq and late.at < opened.at
    assert _asked(factory_home=factory_home, library_api=library_api, page_id=page_id) is False


def test_esc_on_a_permission_dialog_holds_sends_only_until_the_users_next_prompt(*, factory_home, library_api, writer):
    """Esc on a permission dialog fires no hook, so its ask stays open and the
    writer needs the user. The user's next prompt shows the dialog closed:
    no prompt can be submitted while a dialog has focus."""
    page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Delete the temp dir.", prompt_id="p-1",
         received_at=start)
    _dialog(capability=capability, prompt_id="p-1", call="clean", received_at=start + timedelta(seconds=1))
    note = add_note(client=library_api, page_id=page_id)
    held = send(client=library_api, page_id=page_id, notes=[note]).json()
    assert (held["delivered"], held["reason"]) == ("queued", "needs_you")
    assert _projection(factory_home=factory_home).state == "needs_you"

    # The user presses Esc on the dialog, which no hook reports, then submits another prompt.
    hook(capability=capability, kind="UserPromptSubmit", prompt="Never mind, summarize the page.", prompt_id="p-2",
         received_at=start + timedelta(seconds=4))
    assert _hook_asks(factory_home=factory_home) == [("permission", "answered_in_tab", "tab")]
    projection = _projection(factory_home=factory_home)
    assert (projection.state, projection.blocking_asks) == ("working", {})
    answer = release(client=library_api, send_id=held["send_id"]).json()
    assert (answer["delivered"], answer["writer_state"]) == ("to_type", "working")
    # The dialog opened before the latest prompt, so a digit typed now answers none.
    assert answer["asked_since_prompt"] is False


def test_a_prompt_stamped_before_a_dialog_opened_leaves_the_dialog_open(*, factory_home, library_api, writer):
    """A prompt's hook that lands after a dialog's, stamped before the dialog
    opened, says nothing about that dialog, which may still have focus."""
    page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1", received_at=start)
    _dialog(capability=capability, prompt_id="p-1", call="test", received_at=start + timedelta(seconds=10))
    hook(capability=capability, kind="UserPromptSubmit", prompt="Queued.", prompt_id="p-2",
         received_at=start + timedelta(seconds=5))
    assert _hook_asks(factory_home=factory_home) == [("permission", "open", None)]
    assert _projection(factory_home=factory_home).state == "needs_you"
    held = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert (held["delivered"], held["reason"]) == ("queued", "needs_you")


def _worker_dialog(*, capability, prompt_id: str, received_at: datetime | None = None) -> None:
    """A teammate's permission request opens its dialog in the writer's tab."""
    hook(capability=capability, kind="Notification", prompt_id=prompt_id, received_at=received_at,
         message="tester needs permission for Bash", notification_type="worker_permission_prompt")


@pytest.mark.parametrize("worker_first", [True, False], ids=["worker-first", "own-first"])
def test_a_teammates_permission_dialog_holds_sends_apart_from_the_writers_own(
    *, factory_home, library_api, writer, worker_first,
):
    page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the team.", prompt_id="p-1", received_at=start)
    opened = start + timedelta(seconds=1)
    if worker_first:
        _worker_dialog(capability=capability, prompt_id="p-1", received_at=opened)
        _dialog(capability=capability, prompt_id="p-1", call="test", received_at=opened)
    else:
        _dialog(capability=capability, prompt_id="p-1", call="test", received_at=opened)
        _worker_dialog(capability=capability, prompt_id="p-1", received_at=opened)
    assert sorted(_hook_asks(factory_home=factory_home)) == [("permission", "open", None)] * 2
    # The writer's own dialog closes when its call runs; the teammate's dialog still has focus.
    _ran(capability=capability, prompt_id="p-1", call="test", received_at=start + timedelta(seconds=2))
    assert sorted(_hook_asks(factory_home=factory_home)) == [
        ("permission", "answered_in_tab", "tab"), ("permission", "open", None),
    ]
    note = add_note(client=library_api, page_id=page_id)
    held = send(client=library_api, page_id=page_id, notes=[note]).json()
    assert (held["delivered"], held["reason"]) == ("queued", "needs_you")
    # A prompt can be a task notification's, which starts the writer's turn
    # while the teammate's dialog has focus, so the teammate's dialog stays.
    hook(capability=capability, kind="UserPromptSubmit", prompt="Next step.", prompt_id="p-2",
         received_at=start + timedelta(seconds=4))
    assert sorted(_hook_asks(factory_home=factory_home)) == [
        ("permission", "answered_in_tab", "tab"), ("permission", "open", None),
    ]
    hook(capability=capability, kind="Stop", last_assistant_message="Noted.", prompt_id="p-2",
         received_at=start + timedelta(seconds=5))
    _idle_notice(capability=capability, received_at=start + timedelta(seconds=6))
    assert _hook_asks(factory_home=factory_home) == [("permission", "answered_in_tab", "tab")] * 2
    assert release(client=library_api, send_id=held["send_id"]).json()["delivered"] == "to_type"


def _queues(*, factory_home, library_api, page_id: str) -> dict[str, tuple[bool, datetime | None]]:
    """Each listed prompt's ``queued`` and ``drained_at``, by the prompt's text."""
    answer = _answer(factory_home=factory_home, library_api=library_api, page_id=page_id)
    with read_transaction(db_uri=factory_home.db_uri) as session:
        texts = session.exec(select(FactoryEventRow.data).where(FactoryEventRow.kind == "turn.started")).all()
    by_digest = {prompt_digest(text=data["prompt"]): data["prompt"] for data in texts if data.get("prompt")}
    return {
        by_digest[prompt["digest"]]: (
            prompt["queued"], None if prompt["drained_at"] is None else datetime.fromisoformat(prompt["drained_at"]),
        )
        for prompt in answer["recent_prompts"]
    }


def _stored_at(*, factory_home, kind: str) -> datetime:
    """The own time of the newest event of ``kind``."""
    with read_transaction(db_uri=factory_home.db_uri) as session:
        return session.exec(select(FactoryEventRow.at).where(FactoryEventRow.kind == kind).order_by(
            col(FactoryEventRow.seq).desc(),
        )).first()


IDLE = (False, None)


def test_a_prompt_submitted_while_a_turn_runs_is_queued_and_drains_at_the_next_turn_end(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1", received_at=start)
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id) == {
        "Write the clock report.": IDLE, "Run the tests.": IDLE,
    }
    # Claude Code runs UserPromptSubmit at Enter for a prompt it queues under the running turn.
    hook(capability=capability, kind="UserPromptSubmit", prompt="Then the lint.", prompt_id="p-2",
         received_at=start + timedelta(seconds=5))
    hook(capability=capability, kind="UserPromptSubmit", prompt="And the docs.", prompt_id="p-3",
         received_at=start + timedelta(seconds=6))
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id) == {
        "Write the clock report.": IDLE, "Run the tests.": IDLE, "Then the lint.": (True, None),
        "And the docs.": (True, None),
    }
    # The running turn ends, and the queue drains.
    drained = start + timedelta(seconds=20)
    hook(capability=capability, kind="Stop", last_assistant_message="They pass.", prompt_id="p-1", received_at=drained)
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id) == {
        "Write the clock report.": IDLE, "Run the tests.": IDLE, "Then the lint.": (True, drained),
        "And the docs.": (True, drained),
    }
    # A later turn end leaves the time the queue drained.
    hook(capability=capability, kind="Stop", last_assistant_message="Linted.", prompt_id="p-2",
         received_at=start + timedelta(seconds=30))
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)["Then the lint."] == (
        True, drained,
    )


def _stop_now(*, library_api, at: datetime | None = None) -> None:
    """Cowork's Stop interrupts the writer's turn: Claude Code fires no Stop
    hook, and desktop main reports the turn stopped."""
    asked = library_api.post(STOP_NOW_PATH, json={"session_id": WRITER}, headers=MAIN)
    assert asked.status_code == 200, asked.text
    command, = asked.json()["commands"]
    for outcome in ("authorized", "dispatched", "stopped"):
        observed = library_api.post(STOP_OBSERVATION_PATH, headers=MAIN, json={
            "session_id": WRITER, "attempt_id": command["attempt_id"], "outcome": outcome,
            "at": (at or datetime.now(UTC)).isoformat(),
        })
        assert observed.status_code == 204, observed.text


def test_a_prompt_queued_under_a_turn_cowork_stops_drains_at_the_stop(*, factory_home, library_api, writer):
    page_id, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    hook(capability=capability, kind="UserPromptSubmit", prompt="Then the lint.", prompt_id="p-2")
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)["Then the lint."] == (
        True, None,
    )
    set_state(db_uri=factory_home.db_uri, state="working")
    _stop_now(library_api=library_api)
    stopped = _stored_at(factory_home=factory_home, kind="stopped")
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id) == {
        "Write the clock report.": IDLE, "Run the tests.": IDLE, "Then the lint.": (True, stopped),
    }


def test_a_stop_that_names_no_turn_drains_no_queue(*, factory_home, library_api, writer):
    """A stop that found no turn running ends none."""
    page_id, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    hook(capability=capability, kind="UserPromptSubmit", prompt="Then the lint.", prompt_id="p-2")
    set_state(db_uri=factory_home.db_uri, state="idle")
    asked = library_api.post(STOP_NOW_PATH, json={"session_id": WRITER}, headers=MAIN)
    assert (asked.status_code, asked.json()["commands"]) == (200, [])
    with read_transaction(db_uri=factory_home.db_uri) as session:
        stopped = session.exec(select(FactoryEventRow.data).where(FactoryEventRow.kind == "stopped")).one()
    assert stopped.get("turn_index") is None
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)["Then the lint."] == (
        True, None,
    )


def test_a_turn_end_sits_by_its_own_time_against_the_prompts_after_it(*, factory_home, library_api, writer):
    """A Stop whose hook lands after a later prompt's, stamped before it,
    ended its turn before that prompt came. The prompt came while the queued
    turn after the ended one ran, so it is queued."""
    page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1", received_at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Then the lint.", prompt_id="p-2",
         received_at=start + timedelta(seconds=10))
    hook(capability=capability, kind="UserPromptSubmit", prompt="And the docs.", prompt_id="p-3",
         received_at=start + timedelta(seconds=30))
    # p-1's turn ended between p-2 and p-3, so p-2 started running; its Stop landed last.
    hook(capability=capability, kind="Stop", last_assistant_message="They pass.", prompt_id="p-1",
         received_at=start + timedelta(seconds=20))
    queues = _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)
    assert (queues["Run the tests."], queues["Then the lint."], queues["And the docs."]) == (
        IDLE, (True, start + timedelta(seconds=20)), (True, None),
    )


def test_a_queue_drains_at_the_first_turn_end_after_it_by_its_own_time(*, factory_home, library_api, writer):
    """Two Stops land in the other order from their own times. Each queued
    prompt drains at the first turn end after it by those times, though the
    Stop that landed last came first."""
    page_id, capability = writer
    start = datetime.now(UTC)
    prompts = (("Run the tests.", "p-1", 0), ("Then the lint.", "p-2", 10), ("And the docs.", "p-3", 15),
               ("Then the changelog.", "p-4", 30))
    for prompt, prompt_id, seconds in prompts:
        hook(capability=capability, kind="UserPromptSubmit", prompt=prompt, prompt_id=prompt_id,
             received_at=start + timedelta(seconds=seconds))
    # p-1's turn ended at 20 seconds and p-2's at 40, after p-4 came, so p-3 runs. p-1's Stop landed last.
    hook(capability=capability, kind="Stop", last_assistant_message="Linted.", prompt_id="p-2",
         received_at=start + timedelta(seconds=40))
    hook(capability=capability, kind="Stop", last_assistant_message="They pass.", prompt_id="p-1",
         received_at=start + timedelta(seconds=20))
    hook(capability=capability, kind="UserPromptSubmit", prompt="And the release notes.", prompt_id="p-5",
         received_at=start + timedelta(seconds=50))
    queues = _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)
    texts = [prompt for prompt, _, _ in prompts] + ["And the release notes."]
    first, second = start + timedelta(seconds=20), start + timedelta(seconds=40)
    assert [queues[text] for text in texts] == [IDLE, (True, first), (True, first), (True, second), (True, None)]


def test_a_running_turn_sits_by_its_own_time_when_its_prompt_lands_late(*, factory_home, library_api, writer):
    """The running turn's prompt hook lands after the prompt the user queued
    under it. The queued prompt still came while that turn ran."""
    page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Then the lint.", prompt_id="p-2",
         received_at=start + timedelta(seconds=10))
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1", received_at=start)
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id) == {
        "Write the clock report.": IDLE, "Run the tests.": IDLE, "Then the lint.": (True, None),
    }


def test_a_turn_that_ended_with_no_stop_stops_counting_once_a_later_turn_ends(*, factory_home, library_api, writer):
    """No hook reported the end of a turn. The next prompt may sit under it,
    but once a turn that started later ends, Claude Code ran every earlier
    one, so the prompt after that came from idle."""
    page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1", received_at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Then the lint.", prompt_id="p-2",
         received_at=start + timedelta(seconds=5))
    hook(capability=capability, kind="Stop", last_assistant_message="Linted.", prompt_id="p-2",
         received_at=start + timedelta(seconds=10))
    hook(capability=capability, kind="UserPromptSubmit", prompt="And the docs.", prompt_id="p-3",
         received_at=start + timedelta(seconds=15))
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id) == {
        "Write the clock report.": IDLE, "Run the tests.": IDLE,
        "Then the lint.": (True, start + timedelta(seconds=10)), "And the docs.": IDLE,
    }


def test_a_turn_open_in_the_writers_previous_launch_queues_no_prompt(*, factory_home, library_api, writer):
    page_id, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    # The writer's terminal ends mid-turn, and the user relaunches it.
    relaunched = hook_capability(db_uri=factory_home.db_uri, seq=ready_writer(db_uri=factory_home.db_uri))
    hook(capability=relaunched, kind="SessionStart", source="resume")
    hook(capability=relaunched, kind="UserPromptSubmit", prompt="Pick up where you left off.", prompt_id="p-2")
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id) == {
        "Pick up where you left off.": IDLE,
    }


def _working_send(*, factory_home, library_api, page_id: str, capability, at: datetime) -> dict:
    """A send typed at the next step of the writer's running turn ``p-1``, which started at ``at``."""
    hook(capability=capability, kind="UserPromptSubmit", prompt="Summarize each section.", prompt_id="p-1",
         received_at=at)
    set_state(db_uri=factory_home.db_uri, state="working")
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert (answer["delivered"], answer["writer_state"]) == ("to_type", "working")
    report = library_api.post(_delivery(send_id=answer["send_id"]), json=written(), headers=MAIN)
    assert report.json()["state"] == "next_step"
    return answer


def test_a_send_in_a_queued_prompt_stays_at_the_next_step_until_its_queue_drains(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    # The user presses Enter on the typed message while p-1 runs, and Claude Code queues it.
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2",
         received_at=start + timedelta(seconds=5))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reading_turn_index, stored.reading_prompt_id, stored.read_at) == (
        "next_step", 3, "p-2", None,
    )
    assert tray_notes(client=library_api, page_id=page_id) == []
    started = _turn_started(factory_home=factory_home, prompt_id="p-2")
    assert [span["origin"] for span in started.data["spans"]] == ["tray_fence", "typed"]

    drained = start + timedelta(seconds=20)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=drained)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.updated_at) == ("read", drained, drained)
    hook(capability=capability, kind="Stop", last_assistant_message="It explains the signup flake too.",
         prompt_id="p-2", received_at=start + timedelta(seconds=40))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "answered"
    assert [event[1:] for event in tray_events(db_uri=factory_home.db_uri)] == [
        ("sending", None, "window"), ("next_step", None, "window"), ("read", None, "sidecar"),
        ("answered", None, "sidecar"),
    ]


def test_a_queued_prompt_whose_hook_lands_after_the_turn_end_that_drained_it_reads_the_send_at_that_end(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    drained = start + timedelta(seconds=20)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=drained)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2",
         received_at=start + timedelta(seconds=5))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.reading_prompt_id) == ("read", drained, "p-2")
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)[_prompt(answer=answer)] == (
        True, drained,
    )


def test_a_send_in_a_prompt_from_idle_is_read_at_the_prompt(*, factory_home, library_api, writer):
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    at = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=at)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.reading_prompt_id) == ("read", at, "p-1")


def test_a_send_queued_under_a_turn_cowork_stops_is_read_at_the_stop(*, factory_home, library_api, writer):
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    set_state(db_uri=factory_home.db_uri, state="working")
    _stop_now(library_api=library_api)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at) == ("read", _stored_at(factory_home=factory_home, kind="stopped"))
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (answer["send_id"], "read", None, "sidecar")


def test_a_queued_send_whose_own_turn_end_drains_it_is_read_and_answered(*, factory_home, library_api, writer):
    """No hook reported the running turn's end. The queued prompt's own turn
    end is the first after it: it reads the send, and its reply answers it."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2",
         received_at=start + timedelta(seconds=5))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    ended = start + timedelta(seconds=30)
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.", prompt_id="p-2",
         received_at=ended)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.reply) == ("answered", ended, "Mondays run the poll late.")
    assert [event[1] for event in tray_events(db_uri=factory_home.db_uri)] == [
        "sending", "next_step", "read", "answered",
    ]


def test_a_report_on_a_send_a_queued_prompt_holds_keeps_it_at_the_next_step(*, factory_home, library_api, writer):
    """The user's Enter queues the message before desktop main reports its typing."""
    page_id, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt="Summarize each section.", prompt_id="p-1")
    set_state(db_uri=factory_home.db_uri, state="working")
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    late = library_api.post(_delivery(send_id=answer["send_id"]), json={"result": "queued", "reason": "unsent_text"},
                            headers=MAIN)
    assert (late.status_code, late.json()["state"], late.json()["reason"]) == (200, "next_step", None)
    assert tray_notes(client=library_api, page_id=page_id) == []
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"


def _returned_undelivered(*, factory_home, library_api, page_id: str, send_id: str) -> None:
    """The send is back in the tray, returned because no prompt can read it."""
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reason, stored.reading_turn_index, stored.reading_prompt_id, stored.read_at) == (
        "returned", "not_delivered", None, None, None,
    )
    # Its delivery and the hooks row desktop main reported after Cowork's Enter go too.
    assert (stored.entered_at, stored.hooks_running_at, stored.hooks_done_at) == (None, None, None)
    assert len(tray_notes(client=library_api, page_id=page_id)) == 1
    assert tray_events(db_uri=factory_home.db_uri)[-1] == (send_id, "returned", "not_delivered", "sidecar")


def test_a_relaunch_returns_a_send_whose_queued_prompt_never_drained(*, factory_home, library_api, writer):
    """The queue went with the process: the relaunch returns the send, and
    the relaunched writer's turn ends read nothing of the launch before it."""
    page_id, capability = writer
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=datetime.now(UTC))
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    relaunched = hook_capability(db_uri=factory_home.db_uri, seq=ready_writer(db_uri=factory_home.db_uri))
    _returned_undelivered(factory_home=factory_home, library_api=library_api, page_id=page_id,
                          send_id=answer["send_id"])
    hook(capability=relaunched, kind="SessionStart", source="resume")
    hook(capability=relaunched, kind="UserPromptSubmit", prompt="Pick up where you left off.", prompt_id="p-3")
    hook(capability=relaunched, kind="Stop", last_assistant_message="Picked up.", prompt_id="p-3")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "returned"


def _end_launch(*, factory_home, how: str) -> str:
    """End the writer's launch as ``how`` says; the kind of the end it stores.
    A process that exits with an error makes the launcher store ``failed``
    before the end."""
    if how == "end_agent":
        end_session(db_uri=factory_home.db_uri, session_id=WRITER)
        return "session.ended"
    record_exit(db_uri=factory_home.db_uri, session_id=WRITER, exited=HostedTabExit(
        quitting=how == "app_quit", pid=4242, exit_code=1 if how == "process_crash" else 0,
    ))
    return "interrupted" if how == "app_quit" else "session.ended"


@pytest.mark.parametrize("how", ["process_exit", "process_crash", "end_agent", "app_quit"])
def test_the_launchs_end_returns_a_send_whose_queued_prompt_never_drained(
    *, factory_home, library_api, writer, how,
):
    """Only a StopFailure's ``failed`` from the writer's own hooks ends a
    turn and drains its queue. The launcher's ``failed`` at a crash ends
    the process, and the queue goes with it."""
    page_id, capability = writer
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=datetime.now(UTC))
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    for result in ("hooks_running", "hooks_done"):
        reported = library_api.post(_delivery(send_id=answer["send_id"]), headers=MAIN, json={
            "result": result, "at": datetime.now(UTC).isoformat(),
        })
        assert reported.status_code == 200, reported.text
    kind = _end_launch(factory_home=factory_home, how=how)
    assert _stored_at(factory_home=factory_home, kind=kind) is not None
    if how == "process_crash":
        assert _stored_at(factory_home=factory_home, kind="failed") is not None
    _returned_undelivered(factory_home=factory_home, library_api=library_api, page_id=page_id,
                          send_id=answer["send_id"])


@pytest.mark.parametrize("how", ["process_exit", "end_agent"])
def test_the_launchs_end_returns_a_typed_send_no_prompt_holds(*, factory_home, library_api, writer, how):
    """The message sat in the tab's input, which went with the process."""
    page_id, _ = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    _end_launch(factory_home=factory_home, how=how)
    _returned_undelivered(factory_home=factory_home, library_api=library_api, page_id=page_id,
                          send_id=answer["send_id"])


def test_a_quit_at_an_idle_writer_returns_a_typed_send_no_prompt_holds(*, factory_home, library_api, writer):
    """The quit interrupts no turn of the idle writer, and the message in
    the tab's input goes with the process."""
    page_id, _ = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    _end_launch(factory_home=factory_home, how="app_quit")
    assert _stored_at(factory_home=factory_home, kind="interrupted") is None
    _returned_undelivered(factory_home=factory_home, library_api=library_api, page_id=page_id,
                          send_id=answer["send_id"])


def test_the_launchs_end_reads_a_send_whose_drain_join_failed_at_its_drain(
    *, factory_home, library_api, writer, monkeypatch,
):
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    drained = start + timedelta(seconds=20)
    with monkeypatch.context() as patched:
        patched.setattr(tray_joins, "read_drained_sends", lambda **_: None)
        hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
             received_at=drained)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    _end_launch(factory_home=factory_home, how="process_exit")
    # The queue's drain read the send, and the launch's end cut its reading turn.
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reason, stored.read_at) == ("needs_attention", "writer_ended", drained)
    assert tray_notes(client=library_api, page_id=page_id) == []


def test_the_end_of_another_writers_launch_returns_no_send(*, factory_home, library_api, writer):
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    launch(db_uri=factory_home.db_uri, session_id=OTHER)
    end_session(db_uri=factory_home.db_uri, session_id=OTHER)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "typed"


def _take_back(*, library_api, send_id: str, at: datetime):
    """Desktop main's report that the user's Up or Ctrl+P took the queued message back at ``at``."""
    return library_api.post(_delivery(send_id=send_id), json={"result": "taken_back", "at": at.isoformat()},
                            headers=MAIN)


def test_a_take_back_before_the_queue_drains_returns_the_send_and_a_later_prompt_reads_it(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2",
         received_at=start + timedelta(seconds=5))
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=start + timedelta(seconds=8))
    assert (taken.status_code, taken.json()["state"], taken.json()["reason"]) == (200, "returned", "taken_back")
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.reading_turn_index, stored.reading_prompt_id, stored.read_at) == (None, None, None)
    assert len(tray_notes(client=library_api, page_id=page_id)) == 1

    # The running turn ends; the queue it would have drained is back in the
    # input, so the taken-back prompt's turn ends with it and the writer is idle.
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=start + timedelta(seconds=20))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "returned"
    assert _projection(factory_home=factory_home).state == "idle"
    # The user submits the words the take-back left in the input, and the idle writer reads them at once.
    resubmitted = start + timedelta(seconds=30)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-3",
         received_at=resubmitted)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reason, stored.read_at, stored.reading_prompt_id) == (
        "read", None, resubmitted, "p-3",
    )
    assert tray_notes(client=library_api, page_id=page_id) == []
    ended = start + timedelta(seconds=40)
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.", prompt_id="p-3",
         received_at=ended)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.reply) == ("answered", resubmitted, "Mondays run the poll late.")
    assert [event[1:3] for event in tray_events(db_uri=factory_home.db_uri)] == [
        ("sending", None), ("next_step", None), ("returned", "taken_back"), ("read", None), ("answered", None),
    ]


def test_a_take_back_of_a_prompt_queued_under_the_running_turns_id_leaves_nothing_to_drain(
    *, factory_home, library_api, writer,
):
    """Up takes the queued prompt back and fires no hook, so the running
    turn's Stop drains nothing and the writer goes idle."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=start + timedelta(seconds=8))
    assert (taken.status_code, taken.json()["state"], taken.json()["reason"]) == (200, "returned", "taken_back")
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=start + timedelta(seconds=20))
    assert _projection(factory_home=factory_home).state == "idle"
    hook(capability=capability, kind="UserPromptSubmit", prompt="Next step.", prompt_id="p-3",
         received_at=start + timedelta(seconds=30))
    queues = _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)
    assert queues["Next step."] == IDLE
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-3",
         received_at=start + timedelta(seconds=40))
    assert _projection(factory_home=factory_home).state == "idle"


MARGIN = timedelta(seconds=TRAY_DRAIN_MARGIN_SECONDS)


def test_a_take_back_within_the_drain_margin_returns_the_send_and_leaves_the_drained_turn_running(
    *, factory_home, library_api, writer,
):
    """Claude Code drains its queue about 25 ms after its Stop hooks return,
    so a key within the margin mostly comes while the drained turn runs. The
    tray returns the send, which errs toward sending its notes twice, and the
    drained turn runs on until its own Stop."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    drained = start + timedelta(seconds=20)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=drained)
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=drained + timedelta(seconds=1))
    assert (taken.status_code, taken.json()["state"], taken.json()["reason"]) == (200, "returned", "taken_back")
    assert _projection(factory_home=factory_home).state == "working"
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.",
         prompt_id="p-drained", received_at=start + timedelta(seconds=25))
    assert _projection(factory_home=factory_home).state == "idle"
    hook(capability=capability, kind="UserPromptSubmit", prompt="Next step.", prompt_id="p-3",
         received_at=start + timedelta(seconds=30))
    queues = _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)
    assert queues["Next step."] == IDLE


def _read_at_a_fresh_prompt(*, factory_home, library_api, page_id: str, capability, at: datetime) -> dict:
    """A send typed for the idle writer and read by its prompt at ``at``, which starts the writer's turn ``p-1``."""
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=at)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    return answer


#: Which reaches the sidecar first after the user's Esc: desktop main's report
#: of the key, which it posts at once, or Claude Code's Interrupt hook, which
#: fires about 100 ms after the key.
ESC_ORDERS = ["report_first", "hook_first"]


def _esc(
    *, capability, library_api, send_id: str, key: datetime, order: str, prompt_id: str = "p-1",
    reason: str = "stop", via: str = "terminal",
):
    """The user's Esc at ``key``, reported by desktop main and by Claude Code's Interrupt hook in ``order``."""
    def interrupt() -> None:
        hook(capability=capability, kind="Interrupt", reason=reason, source="user", via=via, prompt_id=prompt_id,
             received_at=key + timedelta(milliseconds=100))

    if order == "hook_first":
        interrupt()
    taken = _take_back(library_api=library_api, send_id=send_id, at=key)
    if order == "report_first":
        interrupt()
    return taken


def _taken_back(*, factory_home, library_api, page_id: str, send_id: str, key: datetime) -> None:
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reason, stored.taken_back_at, stored.reading_turn_index) == (
        "returned", "taken_back", key, None,
    )
    assert len(tray_notes(client=library_api, page_id=page_id)) == 1


@pytest.mark.parametrize("order", ESC_ORDERS)
def test_the_users_stop_before_a_tool_step_returns_a_send_read_at_its_prompt(
    *, factory_home, library_api, writer, order,
):
    """A lone Esc or Ctrl+C before the turn shows anything puts the prompt
    back in Claude Code's input, whichever report of it lands first."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _read_at_a_fresh_prompt(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                     capability=capability, at=start)
    key = start + timedelta(seconds=3)
    taken = _esc(capability=capability, library_api=library_api, send_id=answer["send_id"], key=key, order=order)
    assert (taken.status_code, taken.json()["state"]) == (200, "read" if order == "report_first" else "returned")
    _taken_back(factory_home=factory_home, library_api=library_api, page_id=page_id, send_id=answer["send_id"], key=key)
    assert _projection(factory_home=factory_home).state == "idle"
    if order == "report_first":
        assert [event[1:3] for event in tray_events(db_uri=factory_home.db_uri)][-1] == ("returned", "taken_back")


@pytest.mark.parametrize("order", ESC_ORDERS)
@pytest.mark.parametrize("case", ["tool_step", "dialog_rejected", "key_before_prompt", "queued", "client"])
def test_a_take_back_returns_no_send_read_at_its_prompt_unless_the_users_stop_came_before_a_tool_step(
    *, factory_home, library_api, writer, case, order,
):
    """A tool step shows the writer ran the prompt, an Esc on a dialog came
    after one, a key before the prompt took back an earlier one, an Esc with
    a prompt queued submits that prompt, and a client's interrupt is no key
    in the tab. An Interrupt after the prompt ended the reading turn, so the
    send needs attention, its notes still out of the tray."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _read_at_a_fresh_prompt(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                     capability=capability, at=start)
    if case == "tool_step":
        _ran(capability=capability, prompt_id="p-1", call="test", received_at=start + timedelta(seconds=2))
    if case == "queued":
        hook(capability=capability, kind="UserPromptSubmit", prompt="Then the lint.", prompt_id="p-1",
             received_at=start + timedelta(seconds=2))
    key = start - timedelta(seconds=1) if case == "key_before_prompt" else start + timedelta(seconds=3)
    taken = _esc(
        capability=capability, library_api=library_api, send_id=answer["send_id"], key=key, order=order,
        reason="permission_denied" if case == "dialog_rejected" else "stop",
        via="client" if case == "client" else "terminal",
    )
    if case == "key_before_prompt":
        # That key's Interrupt ended a turn before the reading one.
        answered, stored_as = "read", ("read", None)
    else:
        answered = "read" if order == "report_first" else "needs_attention"
        stored_as = ("needs_attention", "writer_interrupted")
    assert (taken.status_code, taken.json()["state"]) == (200, answered)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reason) == stored_as
    assert tray_notes(client=library_api, page_id=page_id) == []


@pytest.mark.parametrize("order", ESC_ORDERS)
def test_the_users_stop_of_a_drained_turn_before_a_tool_step_returns_its_send(
    *, factory_home, library_api, writer, order,
):
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    drained = start + timedelta(seconds=20)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=drained)
    key = drained + MARGIN + timedelta(seconds=3)
    _esc(capability=capability, library_api=library_api, send_id=answer["send_id"], key=key, order=order,
         prompt_id="p-drained")
    _taken_back(factory_home=factory_home, library_api=library_api, page_id=page_id, send_id=answer["send_id"], key=key)
    assert _projection(factory_home=factory_home).state == "idle"


def test_a_typed_send_no_prompt_holds_needs_attention_at_its_submit_check_however_old(
    *, factory_home, library_api, writer,
):
    """Claude Code runs UserPromptSubmit at the Enter of a prompt typed into
    an idle writer, so a typed send no prompt held by then never reached
    one. The sends list moves it nowhere: its submit check, 30 s after
    Cowork's Enter, moves it to Needs attention, and its notes stay out of
    the tray for the user's Retry."""
    page_id, _ = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    old = datetime.now(UTC) - timedelta(seconds=600)
    with write_transaction(db_uri=factory_home.db_uri) as session:
        row = session.get(LibraryTraySendRow, answer["send_id"])
        row.updated_at = old
        # Desktop main saw the hooks row draw after Cowork's Enter.
        row.hooks_running_at = old
        session.add(row)
        due = row.check_due_at
    sends(client=library_api, page_id=page_id)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "typed"
    assert settle_due_sends(db_uri=factory_home.db_uri, now=due) == 1
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reason, stored.check_due_at) == ("needs_attention", "typed_not_sent", None)
    assert tray_notes(client=library_api, page_id=page_id) == []


@pytest.mark.parametrize("works", [True, False], ids=["working", "idle"])
def test_a_take_back_returns_a_typed_send_no_prompt_holds_only_while_the_writer_works(
    *, factory_home, library_api, writer, works,
):
    """Claude Code gives a message queued while the running turn's own
    UserPromptSubmit hook ran no hook until its queue drains, and that hook
    landed after desktop main typed the message for an idle writer."""
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    if works:
        hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=datetime.now(UTC))
    if works:
        assert (taken.status_code, taken.json()["state"], taken.json()["reason"]) == (200, "returned", "taken_back")
        assert len(tray_notes(client=library_api, page_id=page_id)) == 1
    else:
        assert (taken.status_code, taken.json()["state"]) == (200, "typed")


def test_a_relaunch_reads_a_send_whose_drain_join_failed_at_its_drain(
    *, factory_home, library_api, writer, monkeypatch,
):
    """The relaunch reads the send against the launch it replaced, whose queue drained."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    drained = start + timedelta(seconds=20)
    with monkeypatch.context() as patched:
        patched.setattr(tray_joins, "read_drained_sends", lambda **_: None)
        hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
             received_at=drained)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    ready_writer(db_uri=factory_home.db_uri)
    # The relaunch cut the reading turn of the send the replaced launch's drain read.
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reason, stored.read_at) == ("needs_attention", "writer_ended", drained)


def test_a_take_back_from_the_drain_margin_on_leaves_the_send_read_or_answered(*, factory_home, library_api, writer):
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2",
         received_at=start + timedelta(seconds=5))
    drained = start + timedelta(seconds=20)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=drained)
    for state, reply in (("read", None), ("answered", "Mondays run the poll late.")):
        if reply is not None:
            hook(capability=capability, kind="Stop", last_assistant_message=reply, prompt_id="p-2",
                 received_at=start + timedelta(seconds=40))
        events = tray_events(db_uri=factory_home.db_uri)
        for at in (drained + MARGIN, drained + timedelta(seconds=5)):
            taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=at)
            assert (taken.status_code, taken.json()["state"], taken.json()["reason"]) == (200, state, None)
        assert tray_events(db_uri=factory_home.db_uri) == events
        assert tray_notes(client=library_api, page_id=page_id) == []
    # The writer's reply shows it ran the prompt, so a key before the drain changes nothing either.
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=start + timedelta(seconds=10))
    assert taken.json()["state"] == "answered"


@pytest.mark.parametrize("seconds", [10, 20 + TRAY_DRAIN_MARGIN_SECONDS - 0.001], ids=["before", "within-margin"])
def test_a_take_back_before_the_drain_margin_returns_a_send_the_drain_read(
    *, factory_home, library_api, writer, seconds,
):
    """Claude Code drains its queue only after its Stop hooks return, so a
    key less than the margin after the Stop reached the sidecar can still
    take the queued prompt back."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2",
         received_at=start + timedelta(seconds=5))
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=start + timedelta(seconds=20))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    at = start + timedelta(seconds=seconds)
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=at)
    assert (taken.status_code, taken.json()["state"], taken.json()["reason"], taken.json()["read_at"]) == (
        200, "returned", "taken_back", None,
    )
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.taken_back_at, stored.reading_turn_index, stored.reading_prompt_id) == (at, None, None)
    assert len(tray_notes(client=library_api, page_id=page_id)) == 1
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.", prompt_id="p-2",
         received_at=start + timedelta(seconds=40))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "returned"


def test_a_take_back_from_the_drain_margin_on_leaves_a_send_whose_drain_join_failed_for_the_writer(
    *, factory_home, library_api, writer, monkeypatch,
):
    """The prompt's queue drained, though the failed join left the send at
    the next step: a key from the margin after the drain on took nothing
    back, and one before it did."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2",
         received_at=start + timedelta(seconds=5))
    drained = start + timedelta(seconds=20)
    with monkeypatch.context() as patched:
        patched.setattr(tray_joins, "read_drained_sends", lambda **_: None)
        hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
             received_at=drained)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    after = _take_back(library_api=library_api, send_id=answer["send_id"], at=drained + MARGIN)
    assert (after.status_code, after.json()["state"]) == (200, "next_step")
    before = _take_back(library_api=library_api, send_id=answer["send_id"],
                        at=drained + MARGIN - timedelta(microseconds=1))
    assert (before.status_code, before.json()["state"], before.json()["reason"]) == (200, "returned", "taken_back")


def test_a_prompt_hook_that_lands_after_the_take_back_never_reads_the_send(*, factory_home, library_api, writer):
    """The prompt's hook stalled past its deadline, Claude Code queued the
    prompt anyway, and the user's Up took it back. Desktop main's report
    lands first; the prompt's hook, stamped before the key, lands after, and
    the user cleared the text it holds."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    taken_at = start + timedelta(seconds=8)
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=taken_at)
    assert (taken.status_code, taken.json()["state"], taken.json()["reason"]) == (200, "returned", "taken_back")
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=start + timedelta(seconds=20))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reason, stored.taken_back_at) == ("returned", "taken_back", taken_at)
    assert len(tray_notes(client=library_api, page_id=page_id)) == 1
    assert [event[1:3] for event in tray_events(db_uri=factory_home.db_uri)] == [
        ("sending", None), ("next_step", None), ("returned", "taken_back"),
    ]


def test_a_send_resubmitted_after_a_take_back_is_read_again_and_can_be_taken_back_again(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    assert _take_back(library_api=library_api, send_id=answer["send_id"],
                      at=start + timedelta(seconds=8)).json()["state"] == "returned"
    # The user presses Enter on the words Up put back in the input.
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=8))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    again = start + timedelta(seconds=12)
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=again)
    assert (taken.json()["state"], taken.json()["reason"]) == ("returned", "taken_back")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).taken_back_at == again
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=start + timedelta(seconds=20))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "returned"
    assert [event[1:3] for event in tray_events(db_uri=factory_home.db_uri)] == [
        ("sending", None), ("next_step", None), ("returned", "taken_back"), ("next_step", None),
        ("returned", "taken_back"),
    ]


def test_a_take_back_whose_key_came_before_the_resubmitted_prompt_leaves_the_send(
    *, factory_home, library_api, writer,
):
    """Up took the queued message back and Enter resubmitted it at once. The
    resubmitted prompt's hook lands before desktop main's report, whose key
    took back the prompt before it."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    for seconds in (5, 9):
        hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
             received_at=start + timedelta(seconds=seconds))
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=start + timedelta(seconds=8))
    assert (taken.status_code, taken.json()["state"], taken.json()["reason"]) == (200, "next_step", None)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).taken_back_at is None
    drained = start + timedelta(seconds=20)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=drained)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).read_at == drained
    assert tray_notes(client=library_api, page_id=page_id) == []


def test_a_late_turn_end_stamped_before_the_queued_prompt_reads_the_send_at_the_prompt(
    *, factory_home, library_api, writer,
):
    """p-1's Stop was stamped before the prompt that holds the send, but its
    hook lands after the prompt's. The prompt ran from idle at its Enter."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    prompted = start + timedelta(seconds=10)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2",
         received_at=prompted)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)[_prompt(answer=answer)] == IDLE
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.updated_at) == ("read", prompted, prompted)


def test_a_take_back_after_a_prompt_that_turned_out_not_queued_leaves_the_send(
    *, factory_home, library_api, writer, monkeypatch,
):
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    prompted = start + timedelta(seconds=10)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2",
         received_at=prompted)
    with monkeypatch.context() as patched:
        patched.setattr(tray_joins, "read_drained_sends", lambda **_: None)
        hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
             received_at=start + timedelta(seconds=5))
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=prompted + timedelta(seconds=1))
    assert (taken.status_code, taken.json()["state"], taken.json()["reason"]) == (200, "next_step", None)


def _save(*, factory_home, version: int = 2) -> None:
    """The writer saves its page again."""
    write(db_uri=factory_home.db_uri, markdown=f"{FIRST}\nMondays run the poll late.\n", base_version=version - 1)


@pytest.mark.parametrize("prompt_lands", ["before_the_drain", "after_the_drain"])
def test_a_save_between_the_queued_prompt_and_its_drain_leaves_the_send_read(
    *, factory_home, library_api, writer, prompt_lands,
):
    """No tool step folded the queued prompt into the running turn, so its
    notes reach the writer only in the drained turn, which starts at the
    drain. A save before the drain came in the turn the prompt queued under,
    so it answers nothing. A save stores the time it happened, so the prompt
    comes just before it."""
    page_id, capability = writer
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=datetime.now(UTC))
    prompted = datetime.now(UTC)

    def queue() -> None:
        hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
             received_at=prompted)

    if prompt_lands == "before_the_drain":
        queue()
    _save(factory_home=factory_home)
    drained = datetime.now(UTC) + timedelta(seconds=5)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=drained)
    if prompt_lands == "after_the_drain":
        queue()
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.answered_version, stored.answered_at, stored.updated_at) == (
        "read", drained, None, None, drained,
    )
    assert [event[1] for event in tray_events(db_uri=factory_home.db_uri)] == ["sending", "next_step", "read"]


def test_a_save_after_a_tool_step_folded_the_queued_prompt_answers_the_send_at_the_turns_end(
    *, factory_home, library_api, writer,
):
    """A tool step folded the queued prompt into the running turn, which
    holds its notes from then on, so a save after the step answers the send
    at the end that ends that turn and drains the prompt's queue."""
    page_id, capability = writer
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=datetime.now(UTC))
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    _ran(capability=capability, prompt_id="p-1", call="test")
    _save(factory_home=factory_home)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    ended = datetime.now(UTC) + timedelta(seconds=5)
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.", prompt_id="p-1",
         received_at=ended)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.answered_version, stored.reply) == (
        "answered", ended, 2, "Mondays run the poll late.",
    )


def test_a_save_after_the_reading_turn_ended_leaves_a_send_a_late_prompt_hook_reads(
    *, factory_home, library_api, writer,
):
    """The queued prompt's hook stalled past the end of the turn a tool step
    folded it into, and a save of a later turn came first. That save
    answers a later prompt, not this one."""
    page_id, capability = writer
    start = datetime.now(UTC) - timedelta(seconds=10)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    _ran(capability=capability, prompt_id="p-1", call="test", received_at=start + timedelta(seconds=2))
    ended = start + timedelta(seconds=3)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=ended)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Next step.", prompt_id="p-3",
         received_at=start + timedelta(seconds=5))
    _save(factory_home=factory_home)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=1))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.answered_version) == ("read", ended, None)


def test_the_newest_save_of_the_drained_turn_answers_a_send_whose_prompt_hook_lands_after_it(
    *, factory_home, library_api, writer,
):
    """The queued prompt's hook stalled past the drain and past two saves the
    drained turn made, so no join saw the send read while they came. The
    prompt's own join reads it at the drain and answers it with the newer."""
    page_id, capability = writer
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=datetime.now(UTC))
    prompted = datetime.now(UTC)
    drained = prompted + timedelta(milliseconds=1)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=drained)
    _save(factory_home=factory_home, version=2)
    _save(factory_home=factory_home, version=3)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=prompted)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.answered_version) == ("answered", drained, 3)


def test_a_save_before_the_queued_prompt_leaves_the_send_read(*, factory_home, library_api, writer):
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    _save(factory_home=factory_home)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=datetime.now(UTC) + timedelta(seconds=5))
    drained = datetime.now(UTC) + timedelta(seconds=20)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=drained)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.answered_version) == ("read", drained, None)


def test_a_queued_prompt_that_carries_the_running_turns_prompt_id_drains_at_its_stop(
    *, factory_home, library_api, writer,
):
    """Claude Code gives a prompt queued under a running turn that turn's
    prompt id, and its Stop carries it too. Queued prompts drain together
    as one new turn, whose Stop carries a prompt id no prompt carried."""
    page_id, capability = writer
    start = datetime.now(UTC)
    first = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                          capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=first), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    second = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    library_api.post(_delivery(send_id=second["send_id"]), json=written(), headers=MAIN)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=second), prompt_id="p-1",
         received_at=start + timedelta(seconds=7))
    assert [_send(factory_home=factory_home, send_id=sent["send_id"]).state for sent in (first, second)] == [
        "next_step", "next_step",
    ]
    drained = start + timedelta(seconds=20)
    hook(capability=capability, kind="Stop", last_assistant_message="Tea began in China.", prompt_id="p-1",
         received_at=drained)
    # No tool step came after the prompts, so Claude Code runs them after
    # the running turn ends: its reply answers neither, and the writer works on.
    assert [(stored.state, stored.read_at, stored.reply) for stored in (
        _send(factory_home=factory_home, send_id=sent["send_id"]) for sent in (first, second)
    )] == [("read", drained, None), ("read", drained, None)]
    assert _projection(factory_home=factory_home).state == "working"
    replied = start + timedelta(seconds=24)
    hook(capability=capability, kind="Stop", last_assistant_message="GUAVA\n\nQUINCE", prompt_id="p-drained",
         received_at=replied)
    assert [(stored.state, stored.read_at, stored.reply, stored.answered_at) for stored in (
        _send(factory_home=factory_home, send_id=sent["send_id"]) for sent in (first, second)
    )] == [("answered", drained, "GUAVA\n\nQUINCE", replied), ("answered", drained, "GUAVA\n\nQUINCE", replied)]
    assert _projection(factory_home=factory_home).state == "idle"


def test_the_reply_of_a_turn_a_queued_prompt_folded_into_answers_its_send(*, factory_home, library_api, writer):
    """Claude Code folds a queued prompt into the running turn at its next
    tool step, so the turn's reply answers it."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    _ran(capability=capability, prompt_id="p-1", call="test", received_at=start + timedelta(seconds=8))
    drained = start + timedelta(seconds=20)
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.", prompt_id="p-1",
         received_at=drained)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.reply, stored.answered_at) == (
        "answered", drained, "Mondays run the poll late.", drained,
    )


@pytest.mark.parametrize("error", ["server_error", "rate_limit"])
def test_a_stop_failure_drains_the_queue_and_ends_the_running_turn(*, factory_home, library_api, writer, error):
    """Claude Code runs the queue when a turn fails, and a prompt after the
    failure comes from idle."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    failed = start + timedelta(seconds=10)
    hook(capability=capability, kind="StopFailure", error=error, prompt_id="p-1", received_at=failed)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at) == ("read", failed)
    assert _projection(factory_home=factory_home).state == "working"
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-drained",
         received_at=start + timedelta(seconds=20))
    assert _projection(factory_home=factory_home).state == "idle"
    hook(capability=capability, kind="UserPromptSubmit", prompt="Try again.", prompt_id="p-2",
         received_at=start + timedelta(seconds=30))
    queues = _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)
    assert (queues[_prompt(answer=answer)], queues["Try again."]) == ((True, failed), IDLE)


def test_an_interrupt_drains_the_queue_and_its_drained_turn_answers_the_send(*, factory_home, library_api, writer):
    """The user's Esc or Ctrl+C stops the running turn and submits the
    queued prompt at once, as Claude Code 2.1.337 did in this recorded run."""
    page_id, capability = writer
    start = datetime.now(UTC)
    running, drained_id = "19765756-c5a4-4d4f-9a52-6a1f3cc0e5a1", "d237a307-1c43-4b8e-a0a8-6d1f2f2b9e10"
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run sleep 4 five times.", prompt_id=running,
         received_at=start)
    set_state(db_uri=factory_home.db_uri, state="working")
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    library_api.post(_delivery(send_id=answer["send_id"]), json=written(), headers=MAIN)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id=running,
         received_at=start + timedelta(seconds=5))
    interrupted = start + timedelta(seconds=10)
    hook(capability=capability, kind="Interrupt", reason="stop", source="user", via="terminal", prompt_id=running,
         received_at=interrupted)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.reply) == ("read", interrupted, None)
    with read_transaction(db_uri=factory_home.db_uri) as session:
        ended = session.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "turn.ended").order_by(
            col(FactoryEventRow.seq).desc(),
        )).first()
    assert (ended.source, ended.data["reason"], ended.data["user_stop"], ended.at) == (
        "hook", "interrupt", True, interrupted,
    )
    assert _projection(factory_home=factory_home).state == "working"
    replied = start + timedelta(seconds=12)
    hook(capability=capability, kind="Stop", last_assistant_message="PAPAYA", prompt_id=drained_id,
         received_at=replied)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reply, stored.answered_at) == ("answered", "PAPAYA", replied)
    assert _projection(factory_home=factory_home).state == "idle"


def test_a_drained_turn_that_fails_too_leaves_the_writer_failed(*, factory_home, library_api, writer):
    """Claude Code 2.1.337 drains the queue before a StopFailure's hook, and
    the drained turn can fail as well."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    hook(capability=capability, kind="StopFailure", error="model_not_found", prompt_id="p-1",
         received_at=start + timedelta(seconds=10))
    assert _projection(factory_home=factory_home).state == "working"
    hook(capability=capability, kind="StopFailure", error="model_not_found", prompt_id="p-drained",
         received_at=start + timedelta(seconds=11))
    assert _projection(factory_home=factory_home).state == "failed"
    with read_transaction(db_uri=factory_home.db_uri) as session:
        failures = session.exec(select(FactoryEventRow.data).where(FactoryEventRow.kind == "failed").order_by(
            col(FactoryEventRow.seq),
        )).all()
    assert [failure.get("historical", False) for failure in failures] == [True, False]


def test_a_stop_failure_with_nothing_queued_leaves_the_writer_failed(*, factory_home, writer):
    _, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt="Summarize each section.", prompt_id="p-1")
    hook(capability=capability, kind="StopFailure", error="server_error", prompt_id="p-1")
    assert _projection(factory_home=factory_home).state == "failed"


def test_a_teammates_tool_step_folds_no_queued_prompt(*, factory_home, library_api, writer):
    """Only the main agent's tool step folds a queued prompt into the running turn."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    hook(capability=capability, kind="PostToolUse", prompt_id="p-1", received_at=start + timedelta(seconds=8),
         tool_use_id="toolu-touch", tool_response="k9-busy.txt", **TEAMMATE, **TEAMMATE_CALL)
    drained = start + timedelta(seconds=20)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=drained)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.reply) == ("read", drained, None)
    assert _projection(factory_home=factory_home).state == "working"


def test_a_save_in_a_drained_turn_answers_a_send_its_prompt_holds(*, factory_home, library_api, writer):
    """The writer's saves while it runs the drained prompts answer them, as
    in Claude Code 2.1.337's recorded run."""
    page_id, capability = writer
    running = "ff89c277-5d1e-4a8b-9c3f-0b2e7d6a4c11"
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    hook(capability=capability, kind="UserPromptSubmit", prompt="Summarize each section.", prompt_id=running)
    library_api.post(_delivery(send_id=answer["send_id"]), json=written(), headers=MAIN)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id=running)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id=running)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    _save(factory_home=factory_home)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == ("answered", 2)
    hook(capability=capability, kind="Stop", last_assistant_message="LYCHEE",
         prompt_id="2cea4061-8b1f-4f0e-9d7a-3e5c1b2a6f90")
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version, stored.reply) == ("answered", 2, "LYCHEE")


def test_a_message_queued_under_a_drained_turn_can_be_taken_back(*, factory_home, library_api, writer):
    """A prompt queued under the drained turn carries the drained turn's
    prompt id, and Up takes it back before that turn ends."""
    page_id, capability = writer
    start = datetime.now(UTC)
    first = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                          capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=first), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=start + timedelta(seconds=20))
    second = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert (second["delivered"], second["writer_state"]) == ("to_type", "working")
    library_api.post(_delivery(send_id=second["send_id"]), json=written(), headers=MAIN)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=second), prompt_id="p-drained",
         received_at=start + timedelta(seconds=22))
    assert _send(factory_home=factory_home, send_id=second["send_id"]).state == "next_step"
    taken = _take_back(library_api=library_api, send_id=second["send_id"], at=start + timedelta(seconds=23))
    assert (taken.status_code, taken.json()["state"], taken.json()["reason"]) == (200, "returned", "taken_back")
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.",
         prompt_id="p-drained", received_at=start + timedelta(seconds=30))
    stored = _send(factory_home=factory_home, send_id=first["send_id"])
    assert (stored.state, stored.reply) == ("answered", "Mondays run the poll late.")
    assert _send(factory_home=factory_home, send_id=second["send_id"]).state == "returned"
    assert _projection(factory_home=factory_home).state == "idle"


#: The lead's first prompt in Claude Code 2.1.337's recorded team run. The
#: lead turns its teammate's messages started fired no UserPromptSubmit, and
#: their Stops carried this id.
TEAM_PROMPT = "b7dfef2e-0569-438c-8a2a-1669eff729df"


def _queued_under_a_teammates_turn(*, factory_home, library_api, page_id: str, capability, start: datetime) -> dict:
    """The lead's own turn ends, then its teammate's message starts a lead
    turn that no hook reports, and Cowork types a send for the idle-looking
    writer. Claude Code queues it under that turn, whose prompt id it gets."""
    hook(capability=capability, kind="UserPromptSubmit", received_at=start, prompt_id=TEAM_PROMPT,
         prompt="Create an agent team with exactly one teammate named worker.")
    hook(capability=capability, kind="Stop", prompt_id=TEAM_PROMPT, received_at=start + timedelta(milliseconds=4_095),
         last_assistant_message="I've spawned a single teammate named `worker`.")
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id=TEAM_PROMPT,
         received_at=start + timedelta(seconds=100))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    return answer


def test_a_send_queued_under_a_turn_a_teammates_message_started_can_be_taken_back(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _queued_under_a_teammates_turn(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                            capability=capability, start=start)
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=start + timedelta(seconds=101))
    assert (taken.status_code, taken.json()["state"], taken.json()["reason"]) == (200, "returned", "taken_back")
    assert len(tray_notes(client=library_api, page_id=page_id)) == 1


def test_a_turn_a_teammates_message_started_drains_the_send_into_a_turn_whose_reply_answers_it(
    *, factory_home, library_api, writer,
):
    """That turn's Stop carries the lead's earlier prompt id and replies to
    the teammate, not to the send. Claude Code then runs the send as a
    drained turn, and the writer works on until that turn's Stop."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _queued_under_a_teammates_turn(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                            capability=capability, start=start)
    drained = start + timedelta(seconds=104)
    hook(capability=capability, kind="Stop", prompt_id=TEAM_PROMPT, received_at=drained,
         last_assistant_message="The worker reported that `k9-idle.txt` was created.")
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.reply) == ("read", drained, None)
    assert _projection(factory_home=factory_home).state == "working"
    with read_transaction(db_uri=factory_home.db_uri) as session:
        ended = session.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "turn.ended").order_by(
            col(FactoryEventRow.seq).desc(),
        )).first()
        lead = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "turn.started", FactoryEventRow.prompt_id == TEAM_PROMPT,
        ).order_by(col(FactoryEventRow.seq))).first()
    # It names the lead's own turn whose prompt id it carries, and the writer works on.
    assert (ended.data["turn_index"], ended.data.get("historical")) == (lead.data["turn_index"], True)
    hook(capability=capability, kind="Stop", prompt_id="5f0c2a9e-7d41-4b3a-9e62-1c8d0a7b3f55",
         received_at=start + timedelta(seconds=110), last_assistant_message="Mondays run the poll late.")
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reply) == ("answered", "Mondays run the poll late.")
    assert _projection(factory_home=factory_home).state == "idle"


#: The prompt id of a drained turn, which no UserPromptSubmit carried.
DRAINED_PROMPT = "2cea4061-6666-48c7-9f74-d229e45d1240"


@pytest.mark.parametrize("then", ["take_back", "drain"])
def test_a_teammates_turn_after_a_drained_turn_queues_a_send_under_the_drained_turns_prompt_id(
    *, factory_home, library_api, writer, then,
):
    """A teammate's message can start a lead turn right after a drained
    turn. That lead turn runs under the drained turn's prompt id, which only
    the drained turn's Stop carried, so a send Claude Code queues under it
    carries that id. Up can take it back, and the lead turn's Stop drains it
    into a turn of its own, while the writer works on."""
    page_id, capability = writer
    start = datetime.now(UTC)
    first = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                          capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=first), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=start + timedelta(seconds=20))
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.",
         prompt_id=DRAINED_PROMPT, received_at=start + timedelta(seconds=30))
    assert _send(factory_home=factory_home, send_id=first["send_id"]).state == "answered"
    second = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=second), prompt_id=DRAINED_PROMPT,
         received_at=start + timedelta(seconds=100))
    assert _send(factory_home=factory_home, send_id=second["send_id"]).state == "next_step"
    if then == "take_back":
        taken = _take_back(library_api=library_api, send_id=second["send_id"], at=start + timedelta(seconds=101))
        assert (taken.status_code, taken.json()["state"], taken.json()["reason"]) == (200, "returned", "taken_back")
        return
    drained = start + timedelta(seconds=104)
    hook(capability=capability, kind="Stop", prompt_id=DRAINED_PROMPT, received_at=drained,
         last_assistant_message="The worker reported that `k9-idle.txt` was created.")
    stored = _send(factory_home=factory_home, send_id=second["send_id"])
    assert (stored.state, stored.read_at, stored.reply) == ("read", drained, None)
    assert _projection(factory_home=factory_home).state == "working"
    hook(capability=capability, kind="Stop", prompt_id="9791e89f-229d-43bc-893d-9790c7361244",
         received_at=start + timedelta(seconds=110), last_assistant_message="The poll runs late on Mondays.")
    stored = _send(factory_home=factory_home, send_id=second["send_id"])
    assert (stored.state, stored.reply) == ("answered", "The poll runs late on Mondays.")
    assert _projection(factory_home=factory_home).state == "idle"


#: Claude Code 2.1.337's recorded run of a prompt queued while a 3 s Stop
#: hook ran: the ended turn's prompt id, which the queued prompt's hook
#: carried, and the prompt id of the drained turn that ran it.
PEAR_PROMPT, LYCHEE_PROMPT = "4e866645-58ec-449e-b902-09e1e2c0c704", "cb3bf2e1-240e-487a-92e7-6f152cce65a7"


def _queued_while_the_stop_hooks_run(*, factory_home, library_api, page_id: str, capability, start: datetime) -> dict:
    """The writer's turn ends, and Cowork types a send for the idle writer
    while that turn's Stop hooks still run. Claude Code queues it under the
    ended turn, whose prompt id its hook carries, and runs it as a drained
    turn once the hooks return."""
    hook(capability=capability, kind="UserPromptSubmit", prompt="Reply with the single word PEAR.",
         prompt_id=PEAR_PROMPT, received_at=start)
    hook(capability=capability, kind="Stop", last_assistant_message="PEAR", prompt_id=PEAR_PROMPT,
         received_at=start + timedelta(milliseconds=1_186))
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id=PEAR_PROMPT,
         received_at=start + timedelta(milliseconds=2_116))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    assert _projection(factory_home=factory_home).state == "working"
    return answer


def test_a_send_queued_while_the_stop_hooks_run_is_read_and_answered_by_its_drained_turn(
    *, factory_home, library_api, writer,
):
    """No hook reports the drain, and the drained turn's tool steps and its
    Stop carry a prompt id no prompt carried. The tool step counts toward the
    drained turn, and its Stop reads the send, answers it and ends the turn."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _queued_while_the_stop_hooks_run(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                              capability=capability, start=start)
    hook(capability=capability, kind="PostToolUse", prompt_id=LYCHEE_PROMPT, received_at=start + timedelta(seconds=4),
         tool_name="Read", tool_input={"file_path": "clock.md"}, tool_use_id="toolu-read", tool_response="The clock.")
    with read_transaction(db_uri=factory_home.db_uri) as session:
        step = session.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "tool.used")).one()
    assert "after_turn_end" not in step.data
    replied = start + timedelta(milliseconds=5_131)
    hook(capability=capability, kind="Stop", last_assistant_message="LYCHEE", prompt_id=LYCHEE_PROMPT,
         received_at=replied)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.reply) == ("answered", replied, "LYCHEE")
    assert _projection(factory_home=factory_home).state == "idle"
    queues = _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)
    assert queues[_prompt(answer=answer)] == (True, replied)


def test_a_send_queued_while_the_stop_hooks_run_and_taken_back_leaves_no_turn_running(
    *, factory_home, library_api, writer,
):
    """Up takes the queued send back before the hooks return, so nothing
    drains, and the user's next prompt runs at once."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _queued_while_the_stop_hooks_run(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                              capability=capability, start=start)
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=start + timedelta(milliseconds=2_500))
    assert (taken.status_code, taken.json()["state"], taken.json()["reason"]) == (200, "returned", "taken_back")
    hook(capability=capability, kind="UserPromptSubmit", prompt="Next step.", prompt_id="p-next",
         received_at=start + timedelta(seconds=10))
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)["Next step."] == IDLE
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-next",
         received_at=start + timedelta(seconds=12))
    assert _projection(factory_home=factory_home).state == "idle"


def test_a_send_queued_under_the_drained_turn_of_a_send_queued_while_the_stop_hooks_run_drains_at_its_end(
    *, factory_home, library_api, writer,
):
    """A prompt queued under that drained turn carries its prompt id, new to
    the sidecar. That turn's Stop carries it too: it answers the first send
    and drains the second into a turn of its own."""
    page_id, capability = writer
    start = datetime.now(UTC)
    first = _queued_while_the_stop_hooks_run(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                             capability=capability, start=start)
    second = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert (second["delivered"], second["writer_state"]) == ("to_type", "working")
    library_api.post(_delivery(send_id=second["send_id"]), json=written(), headers=MAIN)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=second), prompt_id=LYCHEE_PROMPT,
         received_at=start + timedelta(seconds=4))
    assert _send(factory_home=factory_home, send_id=second["send_id"]).state == "next_step"
    drained = start + timedelta(seconds=6)
    hook(capability=capability, kind="Stop", last_assistant_message="LYCHEE", prompt_id=LYCHEE_PROMPT,
         received_at=drained)
    stored = _send(factory_home=factory_home, send_id=first["send_id"])
    assert (stored.state, stored.reply) == ("answered", "LYCHEE")
    stored = _send(factory_home=factory_home, send_id=second["send_id"])
    assert (stored.state, stored.read_at, stored.reply) == ("read", drained, None)
    assert _projection(factory_home=factory_home).state == "working"
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.",
         prompt_id="9791e89f-229d-43bc-893d-9790c7361244", received_at=start + timedelta(seconds=9))
    stored = _send(factory_home=factory_home, send_id=second["send_id"])
    assert (stored.state, stored.reply) == ("answered", "Mondays run the poll late.")
    assert _projection(factory_home=factory_home).state == "idle"


def test_a_queue_the_user_sends_at_once_ends_at_its_drained_turns_stop(*, factory_home, library_api, writer):
    """Ctrl+X Ctrl+S sends the queued prompt at once and cuts the running
    turn with no hook. The drained turn's Stop, whose prompt id no prompt
    carried, ends both turns, reads the send and answers it."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    replied = start + timedelta(seconds=12)
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.",
         prompt_id=DRAINED_PROMPT, received_at=replied)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.reply) == ("answered", replied, "Mondays run the poll late.")
    assert _projection(factory_home=factory_home).state == "idle"
    hook(capability=capability, kind="UserPromptSubmit", prompt="Next step.", prompt_id="p-next",
         received_at=start + timedelta(seconds=20))
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)["Next step."] == IDLE


@pytest.mark.parametrize("order", ESC_ORDERS)
def test_the_users_stop_of_the_drained_turn_of_a_send_queued_while_the_stop_hooks_run_returns_the_send(
    *, factory_home, library_api, writer, order,
):
    """The user's Esc stops the drained turn before a tool step, so Claude
    Code puts the sent prompt back in its input. The turn's Interrupt
    carries a prompt id no prompt carried and drains the send as it ends it."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _queued_while_the_stop_hooks_run(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                              capability=capability, start=start)
    key = start + timedelta(seconds=4)
    _esc(capability=capability, library_api=library_api, send_id=answer["send_id"], key=key, order=order,
         prompt_id=LYCHEE_PROMPT)
    _taken_back(factory_home=factory_home, library_api=library_api, page_id=page_id, send_id=answer["send_id"], key=key)
    assert _projection(factory_home=factory_home).state == "idle"


def test_a_stop_ends_the_turns_a_tool_step_folded_into_it(*, factory_home, library_api, writer):
    """A send read at an idle prompt is answered by the reply of its turn,
    into which a queued prompt with the same prompt id folded."""
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    hook(capability=capability, kind="UserPromptSubmit", prompt="Then the lint.", prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    _ran(capability=capability, prompt_id="p-1", call="lint", received_at=start + timedelta(seconds=8))
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.", prompt_id="p-1",
         received_at=start + timedelta(seconds=20))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reply) == ("answered", "Mondays run the poll late.")
    assert _projection(factory_home=factory_home).state == "idle"


def test_a_save_while_a_prompt_is_queued_answers_a_send_the_running_turn_read(*, factory_home, library_api, writer):
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    hook(capability=capability, kind="UserPromptSubmit", prompt="Then the lint.", prompt_id="p-1")
    _save(factory_home=factory_home)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == ("answered", 2)


def test_only_the_writers_own_hooks_end_its_turns(*, factory_home, library_api, writer):
    """A failure from another source names no turn of the writer's hooks."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    append_event(db_uri=factory_home.db_uri, event=Failed(
        user_id=OWNER, project_id=PROJECT, work_item_id="wi_12", session_id=WRITER, harness="claude_code",
        source="launcher", at=start + timedelta(seconds=10), data=FailedData(reason="process_exit", exit_code=1),
    ))
    drained = start + timedelta(seconds=20)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=drained)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at) == ("read", drained)


def test_a_late_interrupt_that_names_an_earlier_turn_leaves_the_running_turn(*, factory_home, library_api, writer):
    """The user's Esc stopped p-1 and the next prompt started p-2 before
    p-1's Interrupt hook landed. The Interrupt ends p-1's turn alone."""
    page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1", received_at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the lint.", prompt_id="p-2",
         received_at=start + timedelta(seconds=5))
    assert _projection(factory_home=factory_home).state == "working"
    hook(capability=capability, kind="Interrupt", reason="stop", source="user", via="terminal", prompt_id="p-1",
         received_at=start + timedelta(seconds=6))
    assert _projection(factory_home=factory_home).state == "working"
    with read_transaction(db_uri=factory_home.db_uri) as session:
        ended = session.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "turn.ended").order_by(
            col(FactoryEventRow.seq).desc(),
        )).first()
    assert (ended.prompt_id, ended.data["turn_index"]) == ("p-1", _turn_started(factory_home=factory_home,
                                                                                  prompt_id="p-1").data["turn_index"])


def test_an_esc_that_rejects_a_dialog_closes_its_ask_and_drains_the_queue(*, factory_home, library_api, writer):
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    _dialog(capability=capability, prompt_id="p-1", call="test", received_at=start + timedelta(seconds=6))
    assert _projection(factory_home=factory_home).state == "needs_you"
    rejected = start + timedelta(seconds=10)
    hook(capability=capability, kind="Interrupt", reason="permission_denied", source="user", via="terminal",
         prompt_id="p-1", received_at=rejected)
    assert _hook_asks(factory_home=factory_home) == [("permission", "answered_in_tab", "tab")]
    # Claude Code runs the queued prompt at once as a new turn.
    projection = _projection(factory_home=factory_home)
    assert (projection.state, projection.blocking_asks) == ("working", {})
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).read_at == rejected
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.",
         prompt_id="p-drained", received_at=rejected + timedelta(seconds=3))
    assert _projection(factory_home=factory_home).state == "idle"
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reply) == ("answered", "Mondays run the poll late.")


def test_the_agent_lists_turn_events_neither_queue_nor_drain_a_prompt(*, factory_home, library_api, writer):
    """The agent list sees a turn start and end that the writer's own hooks
    also report, and its events never place a prompt."""
    page_id, capability = writer
    start = datetime.now(UTC)
    scope = dict(user_id=OWNER, project_id=PROJECT, work_item_id="wi_12", session_id=WRITER, harness="claude_code",
                 source="agent_view")
    append_event(db_uri=factory_home.db_uri, event=TurnStarted(
        **scope, at=start, data=TurnStartedData(turn_index=7, opened_by="user", prompt=None),
    ))
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1",
         received_at=start + timedelta(seconds=1))
    hook(capability=capability, kind="UserPromptSubmit", prompt="Then the lint.", prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    append_event(db_uri=factory_home.db_uri, event=TurnEnded(
        **scope, at=start + timedelta(seconds=8), data=TurnEndedData(turn_index=7, reason="stop"),
    ))
    queues = _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)
    assert (queues["Run the tests."], queues["Then the lint."]) == (IDLE, (True, None))


#: An in-process teammate and its Bash call, as Claude Code 2.1.337 reported them.
TEAMMATE = {"agent_id": "aworker2-abf942eec50562f7", "agent_type": "worker2"}
TEAMMATE_CALL = {"tool_name": "Bash", "tool_input": {
    "command": "touch k9-busy.txt && ls -l k9-busy.txt", "description": "Create k9-busy.txt and confirm it exists",
}}


def _teammate_dialog(*, capability, prompt_id: str, received_at: datetime | None = None) -> None:
    """A teammate that runs in the writer's process asks for a Bash call: its
    PermissionRequest names its agent and carries the lead's prompt id, and
    its dialog opens in the writer's tab."""
    hook(capability=capability, kind="PermissionRequest", prompt_id=prompt_id, received_at=received_at,
         permission_mode="default", **TEAMMATE, **TEAMMATE_CALL)


@pytest.mark.parametrize("opens", ["in_process", "pane"])
def test_a_prompt_leaves_a_teammates_dialog_open(*, factory_home, library_api, writer, opens):
    """Claude Code's UserPromptSubmit carries the same fields for the user's
    prompt and a task notification's, and a task notification can start the
    writer's turn while a teammate's dialog has focus. So no prompt closes a
    teammate's dialog: one in the writer's process, whose PermissionRequest
    names its agent, or one in its own pane, which comes with
    ``worker_permission_prompt``."""
    page_id, capability = writer
    start = datetime.now(UTC)
    opened = start + timedelta(seconds=1)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the team.", prompt_id="p-1", received_at=start)
    hook(capability=capability, kind="Stop", last_assistant_message="Started the team.", prompt_id="p-1",
         received_at=start + timedelta(milliseconds=500))
    if opens == "in_process":
        _teammate_dialog(capability=capability, prompt_id="p-1", received_at=opened)
    else:
        _worker_dialog(capability=capability, prompt_id="p-1", received_at=opened)
    hook(capability=capability, kind="UserPromptSubmit", prompt="<task-notification>The build finished.",
         prompt_id="p-2", received_at=opened + timedelta(seconds=10))
    assert _hook_asks(factory_home=factory_home) == [("permission", "open", None)]
    assert _projection(factory_home=factory_home).state == "needs_you"
    held = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert (held["delivered"], held["reason"]) == ("queued", "needs_you")


def test_a_prompt_closes_only_a_dialog_of_the_writers_own_opened_two_seconds_before_it(
    *, factory_home, library_api, writer,
):
    """The user may have queued a prompt while the dialog's hook was in flight."""
    page_id, capability = writer
    start = datetime.now(UTC)
    opened = start + timedelta(seconds=1)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1", received_at=start)
    _dialog(capability=capability, prompt_id="p-1", call="test", received_at=opened)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Then the lint.", prompt_id="p-1",
         received_at=opened + timedelta(seconds=DIALOG_PROMPT_GRACE_SECONDS, microseconds=-1))
    assert _hook_asks(factory_home=factory_home) == [("permission", "open", None)]
    hook(capability=capability, kind="UserPromptSubmit", prompt="And the docs.", prompt_id="p-1",
         received_at=opened + timedelta(seconds=DIALOG_PROMPT_GRACE_SECONDS))
    assert _hook_asks(factory_home=factory_home) == [("permission", "answered_in_tab", "tab")]


def _idle_notice(*, capability, received_at: datetime) -> None:
    """Claude Code's idle reminder, which it sends only while no dialog is on screen."""
    hook(capability=capability, kind="Notification", message="Claude is waiting for your input",
         notification_type="idle_prompt", received_at=received_at)


def test_the_idle_reminder_closes_a_pane_teammates_dialog_opened_two_seconds_before_it(
    *, factory_home, library_api, writer,
):
    """Claude Code sends the idle reminder and the teammate's dialog hooks
    without awaiting them, so a reminder sent just before the dialog opened
    can land after it. Only a dialog the grace older than the reminder
    closes."""
    page_id, capability = writer
    start = datetime.now(UTC)
    opened = start + timedelta(seconds=1)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the team.", prompt_id="p-1", received_at=start)
    _worker_dialog(capability=capability, prompt_id="p-1", received_at=opened)
    assert _projection(factory_home=factory_home).state == "needs_you"
    _idle_notice(capability=capability, received_at=opened + timedelta(milliseconds=50))
    _idle_notice(capability=capability, received_at=opened + timedelta(seconds=DIALOG_PROMPT_GRACE_SECONDS,
                                                                       microseconds=-1))
    assert _hook_asks(factory_home=factory_home) == [("permission", "open", None)]
    held = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert (held["delivered"], held["reason"]) == ("queued", "needs_you")
    _idle_notice(capability=capability, received_at=opened + timedelta(seconds=DIALOG_PROMPT_GRACE_SECONDS))
    assert _hook_asks(factory_home=factory_home) == [("permission", "answered_in_tab", "tab")]
    assert _projection(factory_home=factory_home).blocking_asks == {}


def test_the_idle_reminder_before_a_teammates_dialog_or_with_the_writers_own_leaves_it_open(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the team.", prompt_id="p-1", received_at=start)
    _idle_notice(capability=capability, received_at=start + timedelta(seconds=1))
    _worker_dialog(capability=capability, prompt_id="p-1", received_at=start + timedelta(seconds=2))
    # A reminder sent before the dialog opened lands after it.
    _idle_notice(capability=capability, received_at=start + timedelta(seconds=2))
    assert _hook_asks(factory_home=factory_home) == [("permission", "open", None)]
    # The writer's own dialog is not a teammate's.
    _dialog(capability=capability, prompt_id="p-1", call="test", received_at=start + timedelta(seconds=3))
    _idle_notice(capability=capability, received_at=start + timedelta(seconds=4))
    assert _hook_asks(factory_home=factory_home) == [
        ("permission", "answered_in_tab", "tab"), ("permission", "open", None),
    ]


#: The lead's prompts in Claude Code 2.1.337's recorded team run: the user's, then a task notification's.
LEAD_PROMPT, NOTIFIED_PROMPT = "6d5ee913-d753-48cd-9915-71a5c6052ed8", "1d12d9bb-4901-4217-be1f-ab2f9c5052e2"
#: The lead's Stops while its teammate runs.
TEAMMATE_RUNS = [{"id": "tejd92abc", "type": "teammate", "status": "running",
                  "description": "Worker2 runs touch k9-busy.txt"}]


@pytest.mark.parametrize("closer", ["PostToolUse", "SubagentStop"])
def test_an_in_process_teammates_dialog_stays_open_until_the_teammates_own_hook(
    *, factory_home, library_api, writer, closer,
):
    """Claude Code 2.1.337's recorded team run, in order. The teammate's
    PermissionRequest carries the lead's prompt id, its permission reminder
    names no agent, and the lead's turns start and end while the dialog has
    focus. Only the teammate's own hooks close it: its tool report, which
    carries the lead's prompt id of its own time, or its SubagentStop."""
    page_id, capability = writer
    start = datetime.now(UTC)

    def at(milliseconds: int) -> datetime:
        return start + timedelta(milliseconds=milliseconds)

    hook(capability=capability, kind="UserPromptSubmit", prompt="Spawn one more teammate named worker2.",
         prompt_id=LEAD_PROMPT, received_at=start)
    hook(capability=capability, kind="PostToolUse", prompt_id=LEAD_PROMPT, received_at=at(1_954), tool_name="Agent",
         tool_input={"description": "Worker2 runs touch k9-busy.txt", "name": "worker2"}, tool_use_id="toolu-agent",
         tool_response="Spawned.")
    _teammate_dialog(capability=capability, prompt_id=LEAD_PROMPT, received_at=at(3_225))
    hook(capability=capability, kind="PostToolUse", prompt_id=LEAD_PROMPT, received_at=at(4_483), tool_name="Bash",
         tool_input={"command": "sleep 25", "description": "Sleep for 25 seconds in background",
                     "run_in_background": True}, tool_use_id="toolu-sleep", tool_response="Started.")
    hook(capability=capability, kind="Stop", prompt_id=LEAD_PROMPT, received_at=at(5_545),
         last_assistant_message="I spawned worker2.", background_tasks=TEAMMATE_RUNS)
    assert _hook_asks(factory_home=factory_home) == [("permission", "open", None)]
    assert _projection(factory_home=factory_home).state == "needs_you"
    hook(capability=capability, kind="Notification", prompt_id=LEAD_PROMPT, received_at=at(9_260),
         message="Claude needs your permission", notification_type="permission_prompt")
    hook(capability=capability, kind="UserPromptSubmit", prompt="<task-notification>The sleep finished.",
         prompt_id=NOTIFIED_PROMPT, received_at=at(29_539))
    hook(capability=capability, kind="Stop", prompt_id=NOTIFIED_PROMPT, received_at=at(30_577),
         last_assistant_message="The background sleep finished.", background_tasks=TEAMMATE_RUNS)
    # The idle reminder closes only a pane teammate's dialog.
    _idle_notice(capability=capability, received_at=at(40_000))
    assert _hook_asks(factory_home=factory_home) == [("permission", "open", None)]
    held = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert (held["delivered"], held["reason"]) == ("queued", "needs_you")

    if closer == "PostToolUse":
        hook(capability=capability, kind="PostToolUse", prompt_id=NOTIFIED_PROMPT, received_at=at(55_271),
             tool_use_id="toolu-touch", tool_response="k9-busy.txt", **TEAMMATE, **TEAMMATE_CALL)
    else:
        hook(capability=capability, kind="SubagentStop", prompt_id=NOTIFIED_PROMPT, received_at=at(57_838),
             stop_hook_active=False, background_tasks=TEAMMATE_RUNS, **TEAMMATE)
    assert _hook_asks(factory_home=factory_home) == [("permission", "answered_in_tab", "tab")]
    assert _projection(factory_home=factory_home).blocking_asks == {}


def test_a_permission_reminder_under_a_newer_lead_prompt_belongs_to_the_teammates_dialog(
    *, factory_home, library_api, writer,
):
    """Claude Code's reminder of an in-process teammate's dialog names no
    agent and carries the lead's prompt id of its own time. When the lead
    took a new prompt since the teammate asked, the reminder still belongs to
    the teammate's card, so the lead's prompts never close it as one of the
    writer's own."""
    page_id, capability = writer
    start = datetime.now(UTC)

    def at(milliseconds: int) -> datetime:
        return start + timedelta(milliseconds=milliseconds)

    hook(capability=capability, kind="UserPromptSubmit", prompt="Spawn one more teammate named worker2.",
         prompt_id=LEAD_PROMPT, received_at=start)
    _teammate_dialog(capability=capability, prompt_id=LEAD_PROMPT, received_at=at(3_225))
    hook(capability=capability, kind="Stop", prompt_id=LEAD_PROMPT, received_at=at(5_545),
         last_assistant_message="I spawned worker2.", background_tasks=TEAMMATE_RUNS)
    hook(capability=capability, kind="UserPromptSubmit", prompt="<task-notification>The sleep finished.",
         prompt_id=NOTIFIED_PROMPT, received_at=at(6_000))
    hook(capability=capability, kind="Notification", prompt_id=NOTIFIED_PROMPT, received_at=at(9_260),
         message="Claude needs your permission", notification_type="permission_prompt")
    hook(capability=capability, kind="Stop", prompt_id=NOTIFIED_PROMPT, received_at=at(10_000),
         last_assistant_message="The background sleep finished.", background_tasks=TEAMMATE_RUNS)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Check the team.", prompt_id="p-later",
         received_at=at(20_000))
    assert _hook_asks(factory_home=factory_home) == [("permission", "open", None)]
    hook(capability=capability, kind="PostToolUse", prompt_id="p-later", received_at=at(55_271),
         tool_use_id="toolu-touch", tool_response="k9-busy.txt", **TEAMMATE, **TEAMMATE_CALL)
    assert _hook_asks(factory_home=factory_home) == [("permission", "answered_in_tab", "tab")]


@pytest.mark.parametrize("opens", ["in_process", "pane"])
def test_a_permission_reminder_while_only_a_teammates_dialog_is_open_opens_no_card_of_the_writers(
    *, factory_home, writer, opens,
):
    """Claude Code's permission reminder names no agent. While a teammate's
    dialog is the only one open, the reminder is that dialog's, as desktop
    main reads it, so the lead's next prompt has no card of the writer's own
    to close."""
    _, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Spawn one more teammate named worker2.",
         prompt_id=LEAD_PROMPT, received_at=start)
    if opens == "in_process":
        _teammate_dialog(capability=capability, prompt_id=LEAD_PROMPT, received_at=start + timedelta(seconds=1))
    else:
        _worker_dialog(capability=capability, prompt_id=LEAD_PROMPT, received_at=start + timedelta(seconds=1))
    hook(capability=capability, kind="Stop", prompt_id=LEAD_PROMPT, received_at=start + timedelta(seconds=2),
         last_assistant_message="I spawned worker2.", background_tasks=TEAMMATE_RUNS)
    hook(capability=capability, kind="UserPromptSubmit", prompt="<task-notification>The sleep finished.",
         prompt_id=NOTIFIED_PROMPT, received_at=start + timedelta(seconds=4))
    hook(capability=capability, kind="Notification", prompt_id=NOTIFIED_PROMPT,
         received_at=start + timedelta(seconds=7), message="Claude needs your permission",
         notification_type="permission_prompt")
    assert _hook_asks(factory_home=factory_home) == [("permission", "open", None)]


def test_a_request_with_no_agent_keeps_the_teammate_its_reminder_named(*, factory_home, writer):
    """A permission reminder that names a teammate opens the teammate's card.
    A PermissionRequest that reports the same dialog with no agent keeps the
    reminder's agent on the card, so the lead's next prompt leaves it open."""
    _, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Spawn one more teammate named worker2.",
         prompt_id=LEAD_PROMPT, received_at=start)
    hook(capability=capability, kind="Notification", prompt_id=LEAD_PROMPT, received_at=start + timedelta(seconds=1),
         message="Claude needs your permission", notification_type="permission_prompt", **TEAMMATE)
    hook(capability=capability, kind="PermissionRequest", prompt_id=LEAD_PROMPT,
         received_at=start + timedelta(seconds=1, milliseconds=100), permission_mode="default", **TEAMMATE_CALL)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Check the team.", prompt_id="p-later",
         received_at=start + timedelta(seconds=2 + DIALOG_PROMPT_GRACE_SECONDS))
    assert _hook_asks(factory_home=factory_home) == [("permission", "open", None)]


def test_another_agents_end_leaves_a_teammates_dialog_open(*, factory_home, writer):
    page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Spawn two teammates.", prompt_id=LEAD_PROMPT,
         received_at=start)
    _teammate_dialog(capability=capability, prompt_id=LEAD_PROMPT, received_at=start + timedelta(seconds=1))
    hook(capability=capability, kind="SubagentStop", prompt_id=LEAD_PROMPT, received_at=start + timedelta(seconds=2),
         stop_hook_active=False, agent_id="aworker3-02e943ce3f1e5ea2", agent_type="worker3")
    hook(capability=capability, kind="Interrupt", reason="stop", source="user", via="terminal",
         prompt_id=LEAD_PROMPT, received_at=start + timedelta(seconds=3))
    assert _hook_asks(factory_home=factory_home) == [("permission", "open", None)]


@pytest.mark.parametrize(("tool_name", "kind"), [("AskUserQuestion", "question"), ("ExitPlanMode", "plan_review")])
def test_a_prompt_leaves_a_question_or_plan_dialog_open(*, factory_home, writer, tool_name, kind):
    """Claude Code 2.1.337 fires the PermissionRequest of a question or a
    plan about 2.6 s before it draws the dialog, so a prompt can come after
    the hook and before the dialog, even past the grace."""
    page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Plan the migration.", prompt_id="p-1",
         received_at=start)
    hook(capability=capability, kind="PermissionRequest", prompt_id="p-1", received_at=start + timedelta(seconds=1),
         tool_name=tool_name, tool_input={})
    hook(capability=capability, kind="UserPromptSubmit", prompt="Also the docs.", prompt_id="p-1",
         received_at=start + timedelta(seconds=1 + DIALOG_PROMPT_GRACE_SECONDS + 1))
    assert _hook_asks(factory_home=factory_home) == [(kind, "open", None)]


#: Over the stream's 8,192-character cut and under the typed limit.
LONG_PROMPT = "Read the clock notes. " + "The clock drifts by a second on Mondays. " * 290


def _started_data(*, factory_home, prompt_id: str) -> dict:
    return _turn_started(factory_home=factory_home, prompt_id=prompt_id).data


def test_a_prompt_the_stream_cuts_is_listed_by_the_digest_of_its_whole_text(*, factory_home, library_api, writer):
    page_id, capability = writer
    assert 8_192 < len(LONG_PROMPT) == 11_912
    hook(capability=capability, kind="UserPromptSubmit", prompt=LONG_PROMPT, prompt_id="p-1")
    stored = _started_data(factory_home=factory_home, prompt_id="p-1")
    assert stored["prompt"] == LONG_PROMPT[:8_192]
    assert stored["prompt_digest"] == prompt_digest(text=LONG_PROMPT)
    (_, digest), _ = _recent(factory_home=factory_home, library_api=library_api, page_id=page_id)
    assert digest == prompt_digest(text=LONG_PROMPT) != prompt_digest(text=LONG_PROMPT[:8_192])
    # A prompt the stream keeps whole stores no digest of its own.
    assert "prompt_digest" not in _started_data(factory_home=factory_home, prompt_id="p-0")


@pytest.mark.parametrize("prompt", [
    "Use token=sk-ant-api03-" + "a" * 90 + " and go on.",
    LONG_PROMPT + " The key is api_key=sk-live-" + "b" * 40 + " for the clock service.",
], ids=["secret", "secret-past-the-cut"])
def test_a_prompt_redaction_changes_keeps_no_whole_digest_and_never_matches(
    *, factory_home, library_api, writer, prompt,
):
    """A prompt with a secret-shaped string keeps no digest of its whole
    text, even when the secret sits past the cut, so desktop main never
    confirms its submit and the sidecar never keeps a digest of a secret."""
    page_id, capability = writer
    hook(capability=capability, kind="UserPromptSubmit", prompt=prompt, prompt_id="p-1")
    stored = _started_data(factory_home=factory_home, prompt_id="p-1")
    assert "prompt_digest" not in stored
    assert stored["prompt"] != prompt
    (_, digest), _ = _recent(factory_home=factory_home, library_api=library_api, page_id=page_id)
    assert digest == prompt_digest(text=stored["prompt"]) != prompt_digest(text=prompt)


def test_a_tray_message_over_the_cut_is_read_and_listed_by_its_whole_digest(*, factory_home, library_api, writer):
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id, note="n" * 4000)
    second = add_note(client=library_api, page_id=page_id, note="m" * 4000, quote="The cause is the NTP poll.")
    third = add_note(client=library_api, page_id=page_id, note="o" * 4000, quote="Clock test")
    set_state(db_uri=factory_home.db_uri, state="idle")
    longer = send(client=library_api, page_id=page_id, notes=[second, third]).json()
    message = _prompt(answer=longer)
    assert longer["delivered"] == "to_type" and longer["send_id"] != answer["send_id"]
    assert 8_192 < len(message) <= 16_000
    library_api.post(_delivery(send_id=longer["send_id"]), json=written(), headers=MAIN)
    hook(capability=capability, kind="UserPromptSubmit", prompt=message, prompt_id="p-1")
    assert _send(factory_home=factory_home, send_id=longer["send_id"]).state == "read"
    assert _recent(factory_home=factory_home, library_api=library_api, page_id=page_id)[0][1] == prompt_digest(
        text=message,
    )


#: The order desktop main's key report, the prompt's hook and the typing
#: report reach the sidecar after an Esc that came between Cowork's Enter
#: and the prompt's relay.
RELAY_ORDERS = [
    ("key", "prompt", "report"), ("prompt", "key", "report"), ("report", "key", "prompt"),
    ("key", "report", "prompt"), ("report", "prompt", "key"), ("prompt", "report", "key"),
]


def _enter_key_prompt(
    *, library_api, capability, page_id: str, order: tuple[str, ...], entered: datetime, key: datetime,
    relayed: datetime,
) -> dict:
    """A send typed for the idle writer, Cowork's Enter at ``entered``, the
    user's Esc at ``key`` and the prompt's hook received at ``relayed``,
    reported in ``order``."""
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert answer["delivered"] == "to_type", answer
    reports = {
        "report": lambda: library_api.post(
            _delivery(send_id=answer["send_id"]), json=written(entered_at=entered), headers=MAIN,
        ),
        "key": lambda: _take_back(library_api=library_api, send_id=answer["send_id"], at=key),
        "prompt": lambda: hook(
            capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
            received_at=relayed,
        ),
    }
    for name in order:
        reports[name]()
    return answer


@pytest.mark.parametrize("order", RELAY_ORDERS, ids=["-".join(order) for order in RELAY_ORDERS])
def test_an_esc_between_coworks_enter_and_the_prompts_relay_returns_the_send_in_any_order(
    *, factory_home, library_api, writer, order,
):
    """Claude Code 2.1.337 puts the prompt back in its input for an Esc 50
    to 300 ms after Enter, with an Interrupt or, when the key cancels the
    prompt's hook, with none."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _enter_key_prompt(
        library_api=library_api, capability=capability, page_id=page_id, order=order, entered=start,
        key=start + timedelta(milliseconds=60), relayed=start + timedelta(milliseconds=120),
    )
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reason, stored.taken_back_at, stored.reading_turn_index) == (
        "returned", "taken_back", start + timedelta(milliseconds=60), None,
    )
    assert len(tray_notes(client=library_api, page_id=page_id)) == 1
    assert [event[1:3] for event in tray_events(db_uri=factory_home.db_uri)][-1] == ("returned", "taken_back")


@pytest.mark.parametrize("order", RELAY_ORDERS, ids=["-".join(order) for order in RELAY_ORDERS])
def test_an_esc_before_coworks_enter_leaves_the_send_its_prompt_read(*, factory_home, library_api, writer, order):
    """The key took back what the input held before Cowork's Enter."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _enter_key_prompt(
        library_api=library_api, capability=capability, page_id=page_id, order=order, entered=start,
        key=start - timedelta(milliseconds=60), relayed=start + timedelta(milliseconds=120),
    )
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    assert tray_notes(client=library_api, page_id=page_id) == []


@pytest.mark.parametrize("order", ESC_ORDERS)
def test_the_users_stop_returns_a_send_when_coworks_stop_was_stored_before_its_interrupt(
    *, factory_home, library_api, writer, order,
):
    """Cowork's Stop records ``stopped`` before Claude Code's Interrupt for
    the same Esc lands. The Interrupt still counts as the user's own stop
    of the reading turn, before any tool step."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _read_at_a_fresh_prompt(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                     capability=capability, at=start)
    set_state(db_uri=factory_home.db_uri, state="working")
    # The Stop's request time is the server's clock, and an observation dated
    # before it is stale. The key sits far enough past ``start`` for a slow
    # runner to post the Stop before it.
    key = start + timedelta(seconds=30)
    if order == "report_first":
        _take_back(library_api=library_api, send_id=answer["send_id"], at=key)
    _stop_now(library_api=library_api, at=key + timedelta(milliseconds=50))
    hook(capability=capability, kind="Interrupt", reason="stop", source="user", via="terminal", prompt_id="p-1",
         received_at=key + timedelta(milliseconds=100))
    if order == "hook_first":
        _take_back(library_api=library_api, send_id=answer["send_id"], at=key)
    _taken_back(factory_home=factory_home, library_api=library_api, page_id=page_id, send_id=answer["send_id"], key=key)


def test_a_late_stop_after_the_agent_lists_end_still_answers_the_send_its_turn_read(
    *, factory_home, library_api, writer,
):
    """The agent list's idle rows ended the reading turn before its Stop
    landed. The Stop is kept historical, so the writer stays as the list left
    it, and its reply answers the send."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _read_at_a_fresh_prompt(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                     capability=capability, at=start)
    scope = capability.scope
    append_event(db_uri=factory_home.db_uri, event=TurnEnded(
        user_id=scope.user_id, project_id=scope.project_id, session_id=capability.session_id,
        work_item_id=scope.work_item_id, harness="claude_code", source="agent_view",
        at=start + timedelta(seconds=5), source_event_id="turn.ended:2",
        data=TurnEndedData(turn_index=2, reason="unknown"),
    ))
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.", prompt_id="p-1",
         received_at=start + timedelta(seconds=6))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reply) == ("answered", "Mondays run the poll late.")
    with read_transaction(db_uri=factory_home.db_uri) as session:
        ended = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "turn.ended", FactoryEventRow.source == "hook",
        ).order_by(col(FactoryEventRow.seq).desc())).first()
    assert (ended.data["turn_index"], ended.data.get("historical")) == (2, True)


def test_a_late_stop_the_agent_lists_end_left_unstored_leaves_no_turn_running_for_the_next_send(
    *, factory_home, library_api, writer,
):
    """The agent list's idle rows ended the user's turn, nothing was queued
    under it, and its late Stop answered no send, so it keeps only its
    receipt and stores no turn end, since the agent list's end already
    settled the writer. The next prompt carries a new prompt
    id, which Claude Code gives only a prompt at an idle writer, so the
    tray's send in it reads at once."""
    page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1", received_at=start)
    scope = capability.scope
    append_event(db_uri=factory_home.db_uri, event=TurnEnded(
        user_id=scope.user_id, project_id=scope.project_id, session_id=capability.session_id,
        work_item_id=scope.work_item_id, harness="claude_code", source="agent_view",
        at=start + timedelta(seconds=5), source_event_id="turn.ended:2",
        data=TurnEndedData(turn_index=2, reason="unknown"),
    ))
    hook(capability=capability, kind="Stop", last_assistant_message="Tests pass.", prompt_id="p-1",
         received_at=start + timedelta(seconds=6))
    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert session.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "turn.ended", FactoryEventRow.source == "hook",
            col(FactoryEventRow.data)["turn_index"].as_integer() == 2,
        )).first() is None
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2",
         received_at=start + timedelta(seconds=10))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)[_prompt(answer=answer)] == IDLE
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run late.", prompt_id="p-2",
         received_at=start + timedelta(seconds=14))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reply) == ("answered", "Mondays run late.")


def _agent_list_end(*, factory_home, capability, at: datetime, turn: int) -> None:
    """The agent list's idle rows end the writer's turn ``turn`` at ``at``."""
    scope = capability.scope
    append_event(db_uri=factory_home.db_uri, event=TurnEnded(
        user_id=scope.user_id, project_id=scope.project_id, session_id=capability.session_id,
        work_item_id=scope.work_item_id, harness="claude_code", source="agent_view",
        at=at, source_event_id=f"turn.ended:{turn}", data=TurnEndedData(turn_index=turn, reason="unknown"),
    ))


def _hook_ends(*, factory_home) -> list[tuple[int, bool]]:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        rows = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "turn.ended", FactoryEventRow.source == "hook",
        ).order_by(col(FactoryEventRow.seq))).all()
    return [(row.data["turn_index"], row.data.get("historical") is True) for row in rows]


def test_a_late_stop_answers_the_send_its_turn_read_after_the_next_prompt_closed_that_turn(
    *, factory_home, library_api, writer,
):
    """The agent list's idle rows ended the reading turn at 5 s, the user's
    next prompt, with a new prompt id, came at 5.5 s and closed that turn
    there, and the reading turn's own Stop landed at 6 s. The Stop ends
    nothing, so the writer works on the user's prompt, but its reply is the
    reading turn's, so it answers the send. The user's prompt's own Stop
    answers nothing more."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _read_at_a_fresh_prompt(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                     capability=capability, at=start)
    reading = _send(factory_home=factory_home, send_id=answer["send_id"]).reading_turn_index
    _agent_list_end(factory_home=factory_home, capability=capability, at=start + timedelta(seconds=5), turn=reading)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Next step.", prompt_id="p-2",
         received_at=start + timedelta(seconds=5.5))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.", prompt_id="p-1",
         received_at=start + timedelta(seconds=6))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reply) == ("answered", "Mondays run the poll late.")
    assert _hook_ends(factory_home=factory_home)[-1] == (reading, True)
    assert _projection(factory_home=factory_home).state == "working"
    hook(capability=capability, kind="Stop", last_assistant_message="Next done.", prompt_id="p-2",
         received_at=start + timedelta(seconds=9))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reply) == ("answered", "Mondays run the poll late.")
    assert _projection(factory_home=factory_home).state == "idle"


def test_a_late_stop_of_the_users_turn_never_answers_a_send_the_next_prompt_read(
    *, factory_home, library_api, writer,
):
    """The agent list's idle rows ended the user's turn at 5 s, desktop main
    typed a tray send at once, and its prompt, with a new prompt id, read
    the send at 5.4 s before the user's turn's late Stop at 5.6 s. That Stop
    answers only the user's turn, which read nothing; the send's own turn
    runs on until its Stop answers it."""
    page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1", received_at=start)
    _agent_list_end(factory_home=factory_home, capability=capability, at=start + timedelta(seconds=5), turn=2)
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2",
         received_at=start + timedelta(seconds=5.4))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    hook(capability=capability, kind="Stop", last_assistant_message="Tests pass.", prompt_id="p-1",
         received_at=start + timedelta(seconds=5.6))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reply) == ("read", None)
    assert _projection(factory_home=factory_home).state == "working"
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run late.", prompt_id="p-2",
         received_at=start + timedelta(seconds=9))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reply) == ("answered", "Mondays run late.")


def test_a_drained_turns_own_stop_answers_its_send_after_coworks_stop_named_it(
    *, factory_home, library_api, writer,
):
    """A drained turn ends only at a hook's turn end: Cowork's ``stopped``
    naming it leaves it running, so its own Stop answers the send it read."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    drained = start + timedelta(seconds=20)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=drained)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).read_at == drained
    set_state(db_uri=factory_home.db_uri, state="working")
    _stop_now(library_api=library_api, at=start + timedelta(seconds=25))
    with read_transaction(db_uri=factory_home.db_uri) as session:
        stopped = session.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "stopped")).one()
    assert stopped.data["turn_index"] == 3
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.",
         prompt_id="p-drained", received_at=start + timedelta(seconds=30))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reply) == ("answered", "Mondays run the poll late.")


def test_a_drained_end_names_the_newest_turn_that_ran_not_a_taken_back_one(*, factory_home, library_api, writer):
    """A taken-back orphan never ran. The lead turn's end that drains the
    next orphan names the newest turn that carried its id and ran."""
    page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Summarize each section.", prompt_id="p-1",
         received_at=start)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    # A teammate's message started a lead turn under p-1, which no hook reports.
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=start + timedelta(seconds=10))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=start + timedelta(seconds=12))
    assert taken.json()["state"] == "returned"
    hook(capability=capability, kind="UserPromptSubmit", prompt="Then the lint.", prompt_id="p-1",
         received_at=start + timedelta(seconds=14))
    hook(capability=capability, kind="Stop", last_assistant_message="Lead done.", prompt_id="p-1",
         received_at=start + timedelta(seconds=20))
    with read_transaction(db_uri=factory_home.db_uri) as session:
        end = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "turn.ended", FactoryEventRow.source == "hook",
        ).order_by(col(FactoryEventRow.seq).desc())).first()
    assert (end.data["turn_index"], end.data.get("historical")) == (2, True)


def test_a_tray_prompts_labels_replace_the_input_receipts_spans_they_overlap(*, factory_home, library_api, writer):
    """Desktop main's input receipt read Cowork's typing as the user's. The
    send's labels name the fence, so no span calls it typed."""
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    prompt = _prompt(answer=answer)
    now = datetime.now(UTC)
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.add(FactoryPromptSubmission(
            launch_seq=capability.scope.launch_seq, id="next", kind="terminal", native_turn="conversation:2", at=now,
            prompt=_digest(sha256=hashlib.sha256(prompt.encode()).hexdigest()),
            spans=[{"start": 0, "end": len(prompt), "origin": "typed"}],
        ))
    hook(capability=capability, kind="UserPromptSubmit", prompt=prompt, prompt_id="p-1", received_at=now)
    started = _turn_started(factory_home=factory_home, prompt_id="p-1")
    labeled = [(span["origin"], started.data["prompt"][span["start"]:span["end"]]) for span in started.data["spans"]]
    assert labeled == [("tray_fence", answer["parts"][1]["text"]), ("typed", "Why only on Mondays?")]


def test_a_send_the_user_submits_again_from_history_labels_the_new_prompts_spans(
    *, factory_home, library_api, writer,
):
    """The user recalls an answered send's prompt from Claude Code's history
    and submits it again. The send keeps its answer, and the new prompt
    still names the page's fence and the user's notes."""
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    prompt = _prompt(answer=answer)
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt=prompt, prompt_id="p-1", received_at=start)
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.", prompt_id="p-1",
         received_at=start + timedelta(seconds=5))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "answered"
    hook(capability=capability, kind="UserPromptSubmit", prompt=prompt, prompt_id="p-2",
         received_at=start + timedelta(seconds=10))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reading_prompt_id, stored.reply) == ("answered", "p-1", "Mondays run the poll late.")
    started = _turn_started(factory_home=factory_home, prompt_id="p-2")
    labeled = [(span["origin"], started.data["prompt"][span["start"]:span["end"]]) for span in started.data["spans"]]
    assert labeled == [("tray_fence", answer["parts"][1]["text"]), ("typed", "Why only on Mondays?")]


def _kept_replay_agrees(*, factory_home, capability) -> bool:
    """Whether the writer's launch had a kept replay, after checking that the
    turns read from it match the turns read afresh."""
    with read_transaction(db_uri=factory_home.db_uri) as session:
        launch = session.get(FactoryEventRow, capability.scope.launch_seq)
        assert launch is not None
        key = tray_turns._LaunchKey(
            db_uri=str(session.get_bind().url), organization=organization_of(session=session), seq=launch.seq,
        )
        kept_before = key in tray_turns._REPLAYS
        kept = tray_turns.LaunchTurns(session=session, launch=launch)
    # The read's commit kept its replay, so the fresh one reads in a transaction of its own.
    tray_turns._REPLAYS.pop(key, None)
    with read_transaction(db_uri=factory_home.db_uri) as session:
        fresh = tray_turns.LaunchTurns(session=session, launch=session.get(FactoryEventRow, launch.seq))
    assert (kept._turns, kept._running, kept._ids, kept._list_ends) == (
        fresh._turns, fresh._running, fresh._ids, fresh._list_ends,
    )
    return kept_before


def test_the_kept_replay_of_a_launch_reads_the_turns_a_fresh_replay_reads(*, factory_home, library_api, writer):
    """A take-back, late hooks, a late tool step and Cowork's stop each
    leave the kept replay where a fresh one lands."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer: dict = {}
    steps = [
        lambda: answer.update(_working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                            capability=capability, at=start)),
        lambda: _ran(capability=capability, prompt_id="p-1", call="test", received_at=start + timedelta(seconds=1)),
        lambda: hook(capability=capability, kind="UserPromptSubmit", prompt="And lint.", prompt_id="p-1",
                     received_at=start + timedelta(seconds=2)),
        lambda: hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
                     received_at=start + timedelta(seconds=3)),
        lambda: _take_back(library_api=library_api, send_id=answer["send_id"], at=start + timedelta(seconds=4)),
        lambda: hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-1",
                     received_at=start + timedelta(seconds=7)),
        # A prompt and a tool step that land after the end their own times precede.
        lambda: hook(capability=capability, kind="UserPromptSubmit", prompt="Then format.", prompt_id="p-1",
                     received_at=start + timedelta(seconds=6)),
        lambda: _ran(capability=capability, prompt_id="p-1", call="late", received_at=start + timedelta(seconds=5)),
        lambda: hook(capability=capability, kind="UserPromptSubmit", prompt="Stop after lint.", prompt_id="p-drained",
                     received_at=start + timedelta(seconds=9)),
        lambda: set_state(db_uri=factory_home.db_uri, state="working"),
        # The Stop's observations must not predate its request on the server's clock, which a slow runner
        # reaches well after ``start``.
        lambda: _stop_now(library_api=library_api, at=start + timedelta(seconds=30)),
        lambda: hook(capability=capability, kind="Interrupt", prompt_id="p-drained", reason="stop", source="user",
                     via="terminal", received_at=start + timedelta(seconds=31)),
        lambda: hook(capability=capability, kind="UserPromptSubmit", prompt="Next.", prompt_id="p-2",
                     received_at=start + timedelta(seconds=40)),
    ]
    kept = 0
    for step in steps:
        step()
        kept += _kept_replay_agrees(factory_home=factory_home, capability=capability)
    assert kept >= len(steps) // 2
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).reason == "taken_back"


def test_a_replay_built_in_a_rolled_back_transaction_is_never_kept(*, factory_home, library_api, writer):
    """SQLite gives a rolled-back event's seq to the next event stored. A kept
    replay that took the rolled-back prompt, a late one placed before the
    replay's newest event, would skip the prompt stored in its place."""
    _, capability = writer
    _kept_replay_agrees(factory_home=factory_home, capability=capability)
    with read_transaction(db_uri=factory_home.db_uri) as session:
        newest = session.exec(select(FactoryEventRow.at).where(FactoryEventRow.session_id == WRITER).order_by(
            FactoryEventRow.seq.desc(),
        )).first()

    class RolledBack(Exception):
        pass

    with pytest.raises(RolledBack), write_transaction(db_uri=factory_home.db_uri) as session:
        launch = session.get(FactoryEventRow, capability.scope.launch_seq)
        gone = append_in_transaction(session=session, event=TurnStarted(
            user_id=OWNER, project_id=PROJECT, work_item_id="wi_12", session_id=WRITER, harness="claude_code",
            source="hook", prompt_id="p-gone", at=newest - timedelta(seconds=1),
            data=TurnStartedData(turn_index=7, opened_by="user", prompt="Rolled back."),
        )).row
        assert gone is not None
        tray_turns.LaunchTurns(session=session, launch=launch)
        raise RolledBack
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the tests.", prompt_id="p-1")
    assert _latest_turn_started(factory_home=factory_home).seq == gone.seq
    _kept_replay_agrees(factory_home=factory_home, capability=capability)



@pytest.mark.parametrize("list_ended_it", [False, True], ids=["list-turn-open", "list-turn-ended"])
def test_the_stop_of_a_prompt_whose_hook_never_came_ends_the_reading_turn_without_its_reply(
    *, factory_home, library_api, writer, list_ended_it,
):
    """While hooks were missing, the agent list saw the reading turn end and
    a later prompt's turn start, whose UserPromptSubmit never came. Once
    hooks are back, that prompt's Stop carries an id no hook carried, and
    the receipt's turn index names the list's turn. The Stop ends the
    reading turn, so the next prompt runs at once, but its reply is the
    later prompt's and answers no send, which is left Finished without
    answering. When the list ended its own turn too, the Stop is kept
    historical for the tray."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _read_at_a_fresh_prompt(factory_home=factory_home, library_api=library_api, page_id=page_id,
                                     capability=capability, at=start)
    scope = dict(user_id=OWNER, project_id=PROJECT, work_item_id="wi_12", session_id=WRITER, harness="claude_code",
                 source="agent_view")
    append_event(db_uri=factory_home.db_uri, event=TurnEnded(
        **scope, at=start + timedelta(seconds=5), source_event_id="turn.ended:2",
        data=TurnEndedData(turn_index=2, reason="unknown"),
    ))
    append_event(db_uri=factory_home.db_uri, event=TurnStarted(
        **scope, at=start + timedelta(seconds=10), source_event_id="turn.started:3",
        data=TurnStartedData(turn_index=3, opened_by="user"),
    ))
    hook(capability=capability, kind="PostToolUse", prompt_id="p-lost", received_at=start + timedelta(seconds=12),
         tool_name="Bash", tool_input={"command": "ls"}, tool_use_id="t-1", tool_response="done")
    if list_ended_it:
        append_event(db_uri=factory_home.db_uri, event=TurnEnded(
            **scope, at=start + timedelta(seconds=14), source_event_id="turn.ended:3",
            data=TurnEndedData(turn_index=3, reason="unknown"),
        ))
    hook(capability=capability, kind="Stop", last_assistant_message="Listed the files.", prompt_id="p-lost",
         received_at=start + timedelta(seconds=15))
    with read_transaction(db_uri=factory_home.db_uri) as session:
        ended = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "turn.ended", FactoryEventRow.source == "hook",
        ).order_by(col(FactoryEventRow.seq).desc())).first()
    assert (ended.data["turn_index"], ended.data.get("historical")) == (3, True if list_ended_it else None)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reply) == ("finished_unanswered", None)
    assert _projection(factory_home=factory_home).state == "idle"
    following = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=following), prompt_id="p-4",
         received_at=start + timedelta(seconds=20))
    assert _send(factory_home=factory_home, send_id=following["send_id"]).state == "read"


#: The writer's findings page with one question for the user, the tray's
#: passage still on line 3.
QUESTION_PAGE = (
    "# Clock test\n\nThe clock drifts.\n\n## Needs your word\n\n- [q1] Should the poll move to Tuesdays?\n\n"
    "Each of these waits on you in the Inbox, and your answer is written back here.\n"
)


def test_an_inbox_answer_during_the_reading_turn_answers_no_send_and_the_writers_crossing_save_does(
    *, factory_home, library_api, writer,
):
    """The user answers the findings page's question in the Inbox while the
    writer's turn reads a tray send. The answer goes under its item as the
    user's version, with a notice for the writer, and neither answers the
    send nor counts as a dialog the user answered in the tab. The writer
    then saves from the version it read, which crosses the answer: its own
    save answers the send with its own version, and the answer is written
    back on top of it as the user's."""
    page_id, capability = writer
    asked = write(db_uri=factory_home.db_uri, markdown=QUESTION_PAGE, base_version=1)
    assert asked.version == 2
    with read_transaction(db_uri=factory_home.db_uri) as session:
        (ask,) = session.exec(select(AskRow).where(AskRow.page_id == page_id, AskRow.state == "open")).all()
    added = add_note(client=library_api, page_id=page_id, version=2)
    answer = send(client=library_api, page_id=page_id, notes=[added], version=2).json()
    assert answer["delivered"] == "to_type", answer
    library_api.post(_delivery(send_id=answer["send_id"]), json=written(), headers=MAIN)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"

    answered = library_api.post(f"/api/v1/factory/asks/{ask.ask_id}/answer", headers=WINDOW,
                                json={"answers": [{"index": 0, "values": [], "text": "Yes, Tuesdays."}]})
    assert answered.status_code == 200, answered.text
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == ("read", None)
    assert factory_home.rows(sql="SELECT to_session, kind FROM factory_mail") == [(WRITER, "notice")]
    assert _projection(factory_home=factory_home).state == "working"

    saved = write(db_uri=factory_home.db_uri, markdown=QUESTION_PAGE + "\nThe poll runs late on Mondays.\n",
                  base_version=2)
    assert (saved.version, saved.concurrent_with) == (4, 3)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == ("answered", 4)
    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert session.get(LibraryPageRow, page_id).head_version == 5
    set_state(db_uri=factory_home.db_uri, state="idle")
    later = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id, version=5)],
                 version=5).json()
    assert (later["delivered"], later["asked_since_prompt"]) == ("to_type", False)
