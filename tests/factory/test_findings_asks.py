"""Each open question on a findings page is one Inbox ask, and the user's Inbox answer goes back under it."""

import uuid
from datetime import UTC, datetime

import pytest

from cowork import app_secret
from cowork.factory import library
from cowork.factory.ask_answers import PAGE_ANSWER_MAX_CHARS
from cowork.factory.ask_broker import get_ask_broker, withdraw_for_session_event, withdrawable
from cowork.factory.ask_records import Ask, Grant
from cowork.factory.events import ReasonData, SessionEnded, TurnEnded, TurnEndedData
from cowork.factory.findings_asks import ANSWERED_ON_PAGE_REASON, DROPPED_REASON, TRASHED_REASON
from cowork.factory.findings_section import read_needs_your_word
from cowork.factory.models import AskRow, LibraryPageRow
from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES
from cowork.factory.records import _waits_on_an_ask
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import write_transaction
from tests._launch_handoff import PROOF
from tests.factory.test_ask_broker import Hold

PAGES = "/api/v1/factory/library/pages"
WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF}
CLOSING = "Each of these waits on you in the Inbox, and your answer is written back here."


def page(*items: str, above: int = 0) -> str:
    return "\n".join([
        "## What I found", "", *(["Filler."] * above), "Text.", "", "## Needs your word", "", *items, "", CLOSING, "",
        "## How I checked", "", "I ran it.", "",
    ])


def questions(count: int) -> list[str]:
    return [f"- [q{n}] Question {n}?" for n in range(1, count + 1)]


def asks(factory_home, page_id: str) -> list[AskRow]:
    with write_transaction(db_uri=factory_home.db_uri) as session:
        rows = session.exec(
            AskRow.__table__.select().where(AskRow.page_id == page_id).order_by(AskRow.opened_seq)
        ).all()
        return [AskRow.model_validate(dict(row._mapping)) for row in rows]


def open_by_key(factory_home, page_id: str) -> dict[str, AskRow]:
    return {row.item_key: row for row in asks(factory_home, page_id) if row.state == "open"}


def stored_page(factory_home, page_id: str) -> LibraryPageRow:
    with write_transaction(db_uri=factory_home.db_uri) as session:
        row = session.get(LibraryPageRow, page_id)
        session.expunge(row)
        return row


def head_markdown(factory_home, page_id: str) -> str:
    with write_transaction(db_uri=factory_home.db_uri) as session:
        row = session.get(LibraryPageRow, page_id)
        return library._markdown(body=library._head_body(session=session, page=row))


def version_actors(factory_home, page_id: str) -> list[tuple[int, str, int | None]]:
    return factory_home.rows(
        sql="SELECT version, actor ->> 'kind', base_version FROM page_versions WHERE page_id = ? ORDER BY version",
        parameters=(page_id,),
    )


def answer(library_api, ask_id: str, text: str, headers=WINDOW):
    return library_api.post(
        f"/api/v1/factory/asks/{ask_id}/answer", headers=headers,
        json={"answers": [{"index": 0, "values": [], "text": text}]},
    )


def test_three_open_items_open_three_questions_on_the_pages_work_item(factory_home, write_report):
    written = write_report(title="Release plan", markdown=page(*questions(3)), work_item_id="wi_12")
    rows = asks(factory_home, written.page_id)
    assert [(row.kind, row.item_key, row.work_item_id, row.page_id, row.state) for row in rows] == [
        ("question", f"q{n}", "wi_12", written.page_id, "open") for n in (1, 2, 3)
    ]
    items = read_needs_your_word(page(*questions(3)))
    assert [row.line for row in rows] == [item.line for item in items]
    first = rows[0]
    assert (first.summary, first.questions, first.answerable_in) == ("Question 1?", [{"text": "Question 1?", "options": [], "multi_select": False, "is_other": True}], ["inbox"])
    # The sidecar opens it for the page's writer, with no harness.
    assert (first.session_id, first.harness, first.source) == ("start-12", None, "sidecar")
    assert stored_page(factory_home, written.page_id).open_asks == 3
    snapshot = {ask.item_key: ask for ask in read_factory_state(db_uri=factory_home.db_uri).open_asks}
    assert snapshot["q1"].page_title == "Release plan"


def test_only_a_findings_page_reads_its_section(factory_home, write_report):
    written = write_report(markdown=page(*questions(2)), kind="plan")
    assert asks(factory_home, written.page_id) == []


def test_twelve_open_items_open_ten_and_an_answer_opens_the_eleventh(factory_home, write_report, library_api, handoff_held):
    written = write_report(markdown=page(*questions(12)))
    assert sorted(open_by_key(factory_home, written.page_id), key=lambda key: int(key[1:])) == [f"q{n}" for n in range(1, 11)]
    q1 = open_by_key(factory_home, written.page_id)["q1"]
    assert answer(library_api, q1.ask_id, "Both together.").status_code == 200
    opened = open_by_key(factory_home, written.page_id)
    assert "q11" in opened and "q12" not in opened and "q1" not in opened
    assert stored_page(factory_home, written.page_id).open_asks == 10


def test_an_item_inside_a_code_fence_opens_none(factory_home, write_report):
    markdown = page("- [q1] Real?", "```markdown", "- [q2] An example?", "```")
    written = write_report(markdown=markdown)
    assert list(open_by_key(factory_home, written.page_id)) == ["q1"]


def test_an_already_answered_item_opens_nothing(factory_home, write_report):
    written = write_report(markdown=page("- [q1] First?", "  **Answer (user):** Yes.", "- [q2] Second?"))
    assert list(open_by_key(factory_home, written.page_id)) == ["q2"]


def test_a_dropped_key_withdraws_and_a_moved_item_keeps_its_ask_at_the_new_line(factory_home, write_report):
    written = write_report(markdown=page(*questions(3)))
    before = open_by_key(factory_home, written.page_id)
    write_report(markdown=page("- [q1] Question 1?", "- [q3] Question 3?", above=10), page_id=written.page_id, base_version=1)
    rows = {row.ask_id: row for row in asks(factory_home, written.page_id)}
    assert (rows[before["q2"].ask_id].state, len(rows)) == ("withdrawn", 3)
    kept = rows[before["q1"].ask_id]
    assert kept.state == "open"
    assert kept.line == before["q1"].line + 10
    assert head_markdown(factory_home, written.page_id).split("\n")[kept.line - 1] == "- [q1] Question 1?"
    withdrawn, = [event for event in factory_home.rows(
        sql="SELECT data ->> 'reason' FROM factory_events WHERE kind = 'ask.withdrawn'",
    )]
    assert withdrawn == (DROPPED_REASON,)
    assert stored_page(factory_home, written.page_id).open_asks == 2


def test_a_changed_question_cannot_inherit_an_earlier_answer(factory_home, write_report, library_api, handoff_held):
    written = write_report(markdown=page("- [q1] Keep seven days?"))
    before = open_by_key(factory_home, written.page_id)["q1"]
    assert answer(library_api, before.ask_id, "Yes.").status_code == 200
    write_report(markdown=page("- [q1] Keep ninety days?"), page_id=written.page_id, base_version=1)
    after = open_by_key(factory_home, written.page_id)["q1"]
    assert after.ask_id != before.ask_id
    assert after.questions[0]["text"] == "Keep ninety days?"
    assert "**Answer (user):**" not in head_markdown(factory_home, written.page_id)


def test_an_answer_line_written_outside_the_inbox_withdraws_the_ask_and_records_no_answer(factory_home, write_report):
    written = write_report(markdown=page(*questions(3)))
    q3 = open_by_key(factory_home, written.page_id)["q3"]
    write_report(markdown=page(*questions(3), "  **Answer (user):** Written by the agent."), page_id=written.page_id, base_version=1)
    row, = [row for row in asks(factory_home, written.page_id) if row.ask_id == q3.ask_id]
    assert (row.state, row.answer_text, row.answer_version) == ("withdrawn", None, None)
    assert factory_home.rows(sql="SELECT data ->> 'reason' FROM factory_events WHERE kind = 'ask.withdrawn'") == [
        (ANSWERED_ON_PAGE_REASON,),
    ]
    assert factory_home.rows(sql="SELECT count(*) FROM factory_mail") == [(0,)]


def test_an_outside_edit_that_closes_an_item_withdraws_its_ask(factory_home, write_report):
    written = write_report(markdown=page(*questions(2)))
    path, = factory_home.rows(sql="SELECT project_id || '/' || path FROM library_pages WHERE page_id = ?", parameters=(written.page_id,))
    (factory_home.home / "library" / path[0]).write_text(page("- [q1] Question 1?", "  **Answer (user):** In my editor.", "- [q2] Question 2?"))
    library.capture_outside_edits(db_uri=factory_home.db_uri)
    assert list(open_by_key(factory_home, written.page_id)) == ["q2"]


def test_the_inbox_answer_writes_back_as_the_user_with_a_notice_and_no_new_ask(
    factory_home, write_report, library_api, handoff_held,
):
    written = write_report(title="Release plan", markdown=page(*questions(3)))
    q1 = open_by_key(factory_home, written.page_id)["q1"]
    response = answer(library_api, q1.ask_id, "Both together.")
    assert response.status_code == 200, response.text
    markdown = head_markdown(factory_home, written.page_id)
    assert "- [q1] Question 1?\n  **Answer (user):** Both together.\n- [q2] Question 2?" in markdown
    assert version_actors(factory_home, written.page_id) == [(1, "session", None), (2, "user", 1)]
    row, = [row for row in asks(factory_home, written.page_id) if row.ask_id == q1.ask_id]
    assert (row.state, row.answer_text, row.answer_version, row.answered_in) == ("answered", "Both together.", 2, "inbox")
    assert "q1" not in open_by_key(factory_home, written.page_id)
    assert len(asks(factory_home, written.page_id)) == 3
    # The page's file gets the answer too.
    path, = factory_home.rows(sql="SELECT project_id || '/' || path FROM library_pages WHERE page_id = ?", parameters=(written.page_id,))
    assert (factory_home.home / "library" / path[0]).read_text() == markdown
    notice, = factory_home.rows(sql="SELECT to_session, kind, subject, body FROM factory_mail")
    to_session, kind, subject, body = notice
    assert (to_session, kind) == ("start-12", "notice")
    assert written.page_id in subject and "q1" in subject and written.page_id in body
    assert "Both together" not in subject + body and "Release plan" not in subject + body


def test_an_answer_keeps_the_users_line_breaks_in_the_record_and_one_line_on_the_page(
    factory_home, write_report, library_api, handoff_held,
):
    written = write_report(markdown=page(*questions(2)))
    q1 = open_by_key(factory_home, written.page_id)["q1"]
    assert answer(library_api, q1.ask_id, "Yes.\n```\n- [q2] not an item").status_code == 200
    assert "  **Answer (user):** Yes. ``` - [q2] not an item\n- [q2] Question 2?" in head_markdown(factory_home, written.page_id)
    assert list(open_by_key(factory_home, written.page_id)) == ["q2"]
    row, = [row for row in asks(factory_home, written.page_id) if row.ask_id == q1.ask_id]
    assert row.answer_text == "Yes.\n```\n- [q2] not an item"


def test_an_answer_without_the_window_proof_is_refused_and_appends_nothing(factory_home, write_report, library_api, handoff_held):
    written = write_report(markdown=page(*questions(1)))
    q1 = open_by_key(factory_home, written.page_id)["q1"]
    refused = answer(library_api, q1.ask_id, "Sneaky.", headers={})
    assert (refused.status_code, refused.json()["detail"]) == (403, "window_proof_required")
    assert stored_page(factory_home, written.page_id).head_version == 1
    assert open_by_key(factory_home, written.page_id)["q1"].ask_id == q1.ask_id


def test_a_save_that_crossed_the_inbox_answer_gets_the_answer_written_back(
    factory_home, write_report, library_api, handoff_held,
):
    written = write_report(markdown=page(*questions(2)))
    q1 = open_by_key(factory_home, written.page_id)["q1"]
    assert answer(library_api, q1.ask_id, "Both together.").status_code == 200
    # The writer read version 1, before the answer, and saves on top of it.
    crossing = write_report(markdown=page(*questions(2), above=1), page_id=written.page_id, base_version=1)
    assert (crossing.version, crossing.concurrent_with) == (3, 2)
    assert version_actors(factory_home, written.page_id) == [(1, "session", None), (2, "user", 1), (3, "session", 1), (4, "user", 3)]
    assert "- [q1] Question 1?\n  **Answer (user):** Both together.\n- [q2]" in head_markdown(factory_home, written.page_id)
    assert [row.item_key for row in asks(factory_home, written.page_id)] == ["q1", "q2"]
    assert list(open_by_key(factory_home, written.page_id)) == ["q2"]


def test_an_editor_save_that_crossed_the_inbox_answer_gets_the_answer_written_back(
    factory_home, write_report, library_api, handoff_held,
):
    written = write_report(markdown=page(*questions(2)))
    q1 = open_by_key(factory_home, written.page_id)["q1"]
    assert answer(library_api, q1.ask_id, "Both together.").status_code == 200
    # The user's editor opened version 1, before the answer, and saves on top of it.
    saved = library_api.post(f"{PAGES}/{written.page_id}/versions", headers=WINDOW, json={
        "base_version": 1, "body_markdown": page(*questions(2), above=1), "save_id": str(uuid.uuid4()),
    })
    assert saved.status_code == 201
    assert (saved.json()["version"], saved.json()["concurrent_with"]) == (3, 2)
    assert version_actors(factory_home, written.page_id) == [(1, "session", None), (2, "user", 1), (3, "user", 1), (4, "user", 3)]
    assert "- [q1] Question 1?\n  **Answer (user):** Both together.\n- [q2]" in head_markdown(factory_home, written.page_id)
    assert list(open_by_key(factory_home, written.page_id)) == ["q2"]


def test_an_answer_written_back_splits_the_users_run_and_stays_out_of_both(
    factory_home, write_report, library_api, handoff_held,
):
    written = write_report(markdown=page(*questions(2)))
    q1 = open_by_key(factory_home, written.page_id)["q1"]
    assert answer(library_api, q1.ask_id, "Both together.").status_code == 200

    def save(*, base_version, markdown):
        saved = library_api.post(f"{PAGES}/{written.page_id}/versions", headers=WINDOW, json={
            "base_version": base_version, "body_markdown": markdown, "save_id": str(uuid.uuid4()),
        })
        assert saved.status_code == 201
        return saved.json()["version"]

    # Version 3 drops the answer, so the sidecar writes it back as version 4, and version 5 keeps it.
    assert save(base_version=1, markdown=page(*questions(2), above=1)) == 3
    assert save(base_version=4, markdown=head_markdown(factory_home, written.page_id) + "\nMore.\n") == 5
    listed = library_api.get(f"{PAGES}/{written.page_id}/versions").json()
    assert [version["version"] for version in listed["versions"]] == [5, 4, 3, 2, 1]
    assert listed["runs"] == [
        {"first_version": 5, "last_version": 5, "base_version": 4},
        {"first_version": 3, "last_version": 3, "base_version": 1},
    ]


def test_a_later_version_that_drops_an_answer_line_opens_a_new_ask(factory_home, write_report, library_api, handoff_held):
    written = write_report(markdown=page(*questions(2)))
    q1 = open_by_key(factory_home, written.page_id)["q1"]
    assert answer(library_api, q1.ask_id, "Both together.").status_code == 200
    write_report(markdown=page(*questions(2)), page_id=written.page_id, base_version=2)
    reopened = open_by_key(factory_home, written.page_id)["q1"]
    assert reopened.ask_id != q1.ask_id
    assert stored_page(factory_home, written.page_id).head_version == 3


def test_delete_withdraws_the_pages_asks_and_restore_opens_them_again(factory_home, write_report, library_api, handoff_held):
    written = write_report(markdown=page(*questions(2)))
    before = open_by_key(factory_home, written.page_id)
    assert library_api.delete(f"{PAGES}/{written.page_id}", headers=WINDOW).status_code == 204
    assert open_by_key(factory_home, written.page_id) == {}
    assert stored_page(factory_home, written.page_id).open_asks == 0
    assert {reason for (reason,) in factory_home.rows(
        sql="SELECT data ->> 'reason' FROM factory_events WHERE kind = 'ask.withdrawn'",
    )} == {TRASHED_REASON}
    assert library_api.post(f"{PAGES}/{written.page_id}/restore", headers=WINDOW).status_code == 204
    after = open_by_key(factory_home, written.page_id)
    assert sorted(after) == ["q1", "q2"]
    assert not {row.ask_id for row in after.values()} & {row.ask_id for row in before.values()}


def test_the_bulk_trash_and_its_undo_withdraw_and_reopen(factory_home, write_report, library_api, handoff_held):
    written = write_report(markdown=page(*questions(1)))
    request = {"request_id": "6f0f4b39-1b0c-4f8f-8d3e-111111111111", "project_id": "alpha", "action": "trash",
               "pages": [{"page_id": written.page_id, "head_version": 1}]}
    assert library_api.post(f"{PAGES}/actions", headers=WINDOW, json=request).status_code == 200
    assert open_by_key(factory_home, written.page_id) == {}
    undo = library_api.post(f"{PAGES}/actions/{request['request_id']}/undo", headers=WINDOW, json={"project_id": "alpha"})
    assert undo.status_code == 200, undo.text
    assert list(open_by_key(factory_home, written.page_id)) == ["q1"]


def test_an_answer_to_a_page_in_the_trash_is_refused(factory_home, write_report, library_api, handoff_held):
    written = write_report(markdown=page(*questions(1)))
    q1 = open_by_key(factory_home, written.page_id)["q1"]
    assert library_api.delete(f"{PAGES}/{written.page_id}", headers=WINDOW).status_code == 204
    assert answer(library_api, q1.ask_id, "Too late.").status_code == 409


def _answer_in_transaction(factory_home, ask_id: str, text: str, **changes) -> None:
    """Run the answer's page write on its own, with the ask changed as given, as the broker would."""
    with write_transaction(db_uri=factory_home.db_uri) as session:
        row = session.get(AskRow, ask_id)
        row.answer_text = text
        for field, value in changes.items():
            setattr(row, field, value)
        library.answer_page_question_in_transaction(session=session, ask=row, settle=lambda: None)


def test_the_answers_write_refuses_a_page_in_the_trash_an_item_gone_and_another_project(factory_home, write_report):
    written = write_report(markdown=page(*questions(1)))
    q1 = open_by_key(factory_home, written.page_id)["q1"]
    for changes in ({"item_key": "q9"}, {"project_id": "beta"}):
        with pytest.raises(library.LibraryError) as refused:
            _answer_in_transaction(factory_home, q1.ask_id, "No.", **changes)
        assert refused.value.code == "ask_closed"
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.get(LibraryPageRow, written.page_id).trashed_at = datetime.now(UTC)
    with pytest.raises(library.LibraryError) as trashed:
        _answer_in_transaction(factory_home, q1.ask_id, "No.")
    assert trashed.value.code == "ask_closed"
    assert stored_page(factory_home, written.page_id).head_version == 1


def test_any_page_question_answers_first_and_none_queues_its_writers_own_asks(
    factory_home, write_report, library_api, handoff_held,
):
    written = write_report(markdown=page(*questions(3)))
    snapshot = [ask for ask in read_factory_state(db_uri=factory_home.db_uri).open_asks if ask.page_id]
    assert [ask.queue_blocked for ask in snapshot] == [False, False, False]
    q2 = open_by_key(factory_home, written.page_id)["q2"]
    response = answer(library_api, q2.ask_id, "Later.")
    assert response.status_code == 200, response.text
    # The writer's own permission, opened after its page's questions, answers at once and reads as its wait.
    broker = get_ask_broker(db_uri=factory_home.db_uri)
    broker.open(ask=Ask(
        ask_id="live", kind="permission", harness="claude_code", session_id="start-12", work_item_id="wi_12",
        summary="Run the test?", answerable_in=["inbox", "tab"], opened_at=datetime.now(UTC),
        grant=Grant(type="command", command="make test"),
    ), hold=Hold(), source="hook", tool_name="Bash", user_id="owner", project_id="alpha")
    live, = [ask for ask in read_factory_state(db_uri=factory_home.db_uri).open_asks if ask.ask_id == "live"]
    assert not live.queue_blocked
    refused = library_api.post("/api/v1/factory/asks/live/answer", headers=WINDOW, json={"decision": "deny"})
    assert refused.status_code == 200, refused.text


def test_a_page_question_alone_never_reads_as_its_writer_waiting(factory_home, write_report):
    write_report(markdown=page(*questions(2)))
    with write_transaction(db_uri=factory_home.db_uri) as session:
        assert not _waits_on_an_ask(session=session, session_id="start-12", at=datetime.now(UTC))


def test_the_session_rules_never_withdraw_a_page_question(factory_home, write_report):
    written = write_report(markdown=page(*questions(1)))
    assert not withdrawable(row=open_by_key(factory_home, written.page_id)["q1"])


def test_a_second_stale_save_after_a_write_back_gets_the_answer_written_back_again(
    factory_home, write_report, library_api, handoff_held,
):
    written = write_report(markdown=page(*questions(2)))
    q1 = open_by_key(factory_home, written.page_id)["q1"]
    assert answer(library_api, q1.ask_id, "Both together.").status_code == 200
    write_report(markdown=page(*questions(2), above=1), page_id=written.page_id, base_version=1)
    row, = [row for row in asks(factory_home, written.page_id) if row.ask_id == q1.ask_id]
    assert row.answer_version == 4
    # The writer saves again from its own text, based on its own version 3, still without the answer.
    write_report(markdown=page(*questions(2), above=2), page_id=written.page_id, base_version=3)
    assert version_actors(factory_home, written.page_id)[-2:] == [(5, "session", 3), (6, "user", 5)]
    assert "- [q1] Question 1?\n  **Answer (user):** Both together." in head_markdown(factory_home, written.page_id)
    assert list(open_by_key(factory_home, written.page_id)) == ["q2"]


def test_a_restore_based_before_the_answer_gets_no_write_back(factory_home, write_report, library_api, handoff_held):
    written = write_report(markdown=page(*questions(2)))
    q1 = open_by_key(factory_home, written.page_id)["q1"]
    assert answer(library_api, q1.ask_id, "Both together.").status_code == 200
    # The window showed version 1, and the user restores it on top of it: the restore is the user's own choice.
    library.restore_page_version(db_uri=factory_home.db_uri, owner_user_id="owner", page_id=written.page_id, version=1, base_version=1, restore_id=str(uuid.uuid4()))
    assert stored_page(factory_home, written.page_id).head_version == 3
    assert "Answer (user)" not in head_markdown(factory_home, written.page_id)
    reopened = open_by_key(factory_home, written.page_id)["q1"]
    assert reopened.ask_id != q1.ask_id


def test_a_restore_that_drops_a_key_withdraws_its_ask(factory_home, write_report):
    written = write_report(markdown=page("- [q1] Question 1?"))
    write_report(markdown=page(*questions(2)), page_id=written.page_id, base_version=1)
    q2 = open_by_key(factory_home, written.page_id)["q2"]
    library.restore_page_version(db_uri=factory_home.db_uri, owner_user_id="owner", page_id=written.page_id, version=1, base_version=2, restore_id=str(uuid.uuid4()))
    row, = [row for row in asks(factory_home, written.page_id) if row.ask_id == q2.ask_id]
    assert row.state == "withdrawn"
    assert list(open_by_key(factory_home, written.page_id)) == ["q1"]


def test_an_answer_that_meets_an_unkept_edit_closing_its_item_keeps_the_edit_and_the_close(
    factory_home, write_report, library_api, handoff_held,
):
    written = write_report(markdown=page(*questions(2)))
    q1 = open_by_key(factory_home, written.page_id)["q1"]
    path, = factory_home.rows(sql="SELECT project_id || '/' || path FROM library_pages WHERE page_id = ?", parameters=(written.page_id,))
    (factory_home.home / "library" / path[0]).write_text(page("- [q1] Question 1?", "  **Answer (user):** In my editor.", "- [q2] Question 2?"))
    refused = answer(library_api, q1.ask_id, "Both together.")
    assert refused.status_code == 409
    assert stored_page(factory_home, written.page_id).head_version == 2
    row, = [row for row in asks(factory_home, written.page_id) if row.ask_id == q1.ask_id]
    assert (row.state, row.answer_text) == ("withdrawn", None)


@pytest.mark.parametrize("text", ["   \n ", "x" * (PAGE_ANSWER_MAX_CHARS + 1)], ids=["blank", "too long"])
def test_a_blank_or_overlong_answer_is_refused_and_appends_nothing(factory_home, write_report, library_api, handoff_held, text):
    written = write_report(markdown=page(*questions(1)))
    q1 = open_by_key(factory_home, written.page_id)["q1"]
    assert answer(library_api, q1.ask_id, text).status_code == 422
    assert stored_page(factory_home, written.page_id).head_version == 1


def test_a_write_back_that_would_pass_the_size_limit_opens_a_new_ask_and_keeps_the_save(
    factory_home, write_report, library_api, handoff_held,
):
    written = write_report(markdown=page(*questions(1)))
    q1 = open_by_key(factory_home, written.page_id)["q1"]
    assert answer(library_api, q1.ask_id, "Both together.").status_code == 200
    near_limit = page(*questions(1))
    filler = "x" * (LIBRARY_MAX_BODY_BYTES - len(near_limit.encode()) - 10)
    crossing = write_report(markdown=near_limit + filler, page_id=written.page_id, base_version=1)
    assert crossing.version == 3 and stored_page(factory_home, written.page_id).head_version == 3
    assert open_by_key(factory_home, written.page_id)["q1"].ask_id != q1.ask_id


@pytest.mark.parametrize("event", [
    TurnEnded(user_id="owner", project_id="alpha", session_id="start-12", harness="claude_code", source="hook",
              data=TurnEndedData(turn_index=0, reason="stop")),
    SessionEnded(user_id="owner", project_id="alpha", session_id="start-12", harness="claude_code", source="launcher",
                 data=ReasonData(reason="end_agent")),
], ids=["turn end", "end agent"])
def test_the_writers_turn_end_and_end_leave_the_ask_open(factory_home, write_report, event):
    written = write_report(markdown=page(*questions(1)))
    with write_transaction(db_uri=factory_home.db_uri) as session:
        assert withdraw_for_session_event(session=session, event=event) == []
    assert list(open_by_key(factory_home, written.page_id)) == ["q1"]


def test_a_sidecar_restart_leaves_the_ask_open_and_answerable(factory_home, write_report, library_api, handoff_held):
    written = write_report(markdown=page(*questions(1)))
    get_ask_broker(db_uri=factory_home.db_uri).recover()
    q1 = open_by_key(factory_home, written.page_id)["q1"]
    assert q1.answerable_in == ["inbox"]
    assert answer(library_api, q1.ask_id, "Still here.").status_code == 200


def test_the_answer_stamps_no_new_ask_and_needs_no_harness_hold(factory_home, write_report):
    written = write_report(markdown=page(*questions(1)))
    q1 = open_by_key(factory_home, written.page_id)["q1"]
    answered = get_ask_broker(db_uri=factory_home.db_uri).answer(
        ask_id=q1.ask_id, body={"answers": [{"index": 0, "values": [], "text": "Direct."}]},
    )
    assert answered.state == "answered"
    assert answered.answered_at is not None and answered.answered_at <= datetime.now(UTC)
