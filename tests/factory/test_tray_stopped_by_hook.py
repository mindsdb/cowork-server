"""Desktop main's ``stopped`` reports (C15), replayed from round 11's live recording s120x32-a on
Claude Code 2.1.337: the user's UserPromptSubmit hook answers ``{"continue": false}`` for Cowork's
message, and Claude Code draws "Operation stopped by hook" for it, runs nothing of the prompt and fires
no Stop for it. Claude Code keeps the stopped prompt in the writer's conversation (round 12's live L1:
the writer answered the next prompt with the stopped message's codeword), so the send returns with
``stopped_by_hook``, closes for good, drops its reply, and its reading turn ends."""

from datetime import UTC, datetime, timedelta

import pytest

from cowork.factory import tray
from tests.factory.test_tray_joins import IDLE, _projection, _prompt, _queues, _send, writer  # noqa: F401
from tests.factory.test_tray_restores import _historical_sidecar_ends, _working_sent
from tests.factory.test_tray_screen_evidence import _sent_and_entered, _take_back, _turn_index
from tests.factory.tray_setup import hook, sends, tray_notes

#: The live recording's next prompt, which asked the writer about the stopped message.
NEXT = "Reply with the snd_ id my previous message began with, or the single word none."


@pytest.mark.parametrize("order", ["hook_first", "report_first"])
def test_a_hook_that_stops_the_prompt_at_an_idle_writer_returns_and_closes_the_send(
    *, factory_home, library_api, writer, order,
):
    """Live continuefalse: the relay's hook started 94 ms after Cowork's
    Enter and read the send, the user's hook answered ``{"continue": false}``,
    and the stop row drew at 132 ms with an empty box, no Stop and no
    Interrupt. The report of the stop row returns the send with
    ``stopped_by_hook``, closes it for good and ends the prompt's turn in
    either order. Desktop main's open list drops it, so its watch ends. The
    user's next prompt at 4974 ms runs at once, and its Stop at 8405 ms
    answers nothing, though its reply named the send: the writer had the
    stopped message in its context, so its notes may come twice."""
    page_id, capability = writer
    entered = datetime.now(UTC)
    answer = _sent_and_entered(factory_home=factory_home, library_api=library_api, page_id=page_id, entered=entered)
    send_id = answer["send_id"]
    drawn = entered + timedelta(milliseconds=132)

    def relay() -> None:
        hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
             received_at=entered + timedelta(milliseconds=96), started_at=entered + timedelta(milliseconds=94))

    def stopped() -> None:
        report = _take_back(library_api=library_api, send_id=send_id, at=drawn, evidence="stopped")
        assert (report.status_code, report.json()["state"], report.json()["reason"], report.json()["closed"]) == (
            200, "returned", "stopped_by_hook", True,
        )

    for step in ([relay, stopped] if order == "hook_first" else [stopped, relay]):
        step()
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reason, stored.taken_back_at, stored.taken_back_evidence) == (
        "returned", "stopped_by_hook", drawn, "stopped",
    )
    assert tray_notes(client=library_api, page_id=page_id) != []
    turn = _turn_index(factory_home=factory_home, prompt_id="p-1")
    assert _historical_sidecar_ends(factory_home=factory_home) == [(turn, False)]
    assert _projection(factory_home=factory_home).state == "idle"
    assert sends(client=library_api, page_id=page_id) == []

    hook(capability=capability, kind="UserPromptSubmit", prompt=NEXT, prompt_id="p-2",
         received_at=entered + timedelta(milliseconds=5066))
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)[NEXT] == IDLE
    hook(capability=capability, kind="Stop", last_assistant_message=send_id, prompt_id="p-2",
         received_at=entered + timedelta(milliseconds=8405))
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reply) == ("returned", None)
    assert _projection(factory_home=factory_home).state == "idle"


def test_a_hook_that_stops_a_queued_prompt_returns_and_closes_the_send_at_the_drain(
    *, factory_home, library_api, writer,
):
    """Live continuefalse-working: Cowork's Enter came while the writer
    wrote about clouds, the relay's hook started 44 ms later under the
    running turn's prompt id, and the user's hook answered
    ``{"continue": false}``. The message showed queued until the running
    turn's Stop at 3058 ms drained it, and the stop row drew then, with no
    Stop for the drained turn. The report of the stop row returns the send
    the drain read, closes it, and ends the drained turn, so the writer
    reads idle."""
    page_id, capability = writer
    start = datetime.now(UTC)
    entered = start + timedelta(milliseconds=1643)
    answer = _working_sent(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, start=start, entered=entered)
    send_id = answer["send_id"]
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=entered + timedelta(milliseconds=46), started_at=entered + timedelta(milliseconds=44))
    assert _send(factory_home=factory_home, send_id=send_id).state == "next_step"
    hook(capability=capability, kind="Stop", last_assistant_message="Clouds are visible masses.", prompt_id="p-1",
         received_at=entered + timedelta(milliseconds=3058))
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reply) == ("read", None)
    assert _projection(factory_home=factory_home).state == "working"

    drawn = entered + timedelta(milliseconds=3110)
    report = _take_back(library_api=library_api, send_id=send_id, at=drawn, evidence="stopped")
    assert (report.json()["state"], report.json()["reason"], report.json()["closed"]) == (
        "returned", "stopped_by_hook", True,
    )
    assert tray_notes(client=library_api, page_id=page_id) != []
    assert _historical_sidecar_ends(factory_home=factory_home) == [(stored.reading_turn_index, False)]
    assert _projection(factory_home=factory_home).state == "idle"
    hook(capability=capability, kind="UserPromptSubmit", prompt="Next step.", prompt_id="p-next",
         received_at=drawn + timedelta(seconds=5))
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)["Next step."] == IDLE


def test_a_stop_row_returns_an_answered_send_and_drops_its_reply(*, factory_home, library_api, writer):
    """The stop row is the user's hook's answer to Cowork's message itself,
    so it returns a send a reply already answered, as a restore does, and
    the returned row keeps no reply, answer time or answered version from the
    turn it never ran in."""
    page_id, capability = writer
    entered = datetime.now(UTC)
    answer = _sent_and_entered(factory_home=factory_home, library_api=library_api, page_id=page_id, entered=entered)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=entered + timedelta(milliseconds=96), started_at=entered + timedelta(milliseconds=94))
    hook(capability=capability, kind="Stop", last_assistant_message="Done.", prompt_id="p-1",
         received_at=entered + timedelta(milliseconds=120))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "answered"
    report = _take_back(library_api=library_api, send_id=answer["send_id"], at=entered + timedelta(milliseconds=132),
                        evidence="stopped")
    row = report.json()
    assert (row["state"], row["reason"], row["closed"], row["reply"], row["answered_at"], row["answered_version"]) == (
        "returned", "stopped_by_hook", True, None, None, None,
    )


def test_the_users_resubmit_after_a_stop_reads_nothing_and_its_stop_row_only_ends_its_turn(
    *, factory_home, library_api, writer, monkeypatch,
):
    """The user's hook stopped Cowork's message, which closed the send, and
    the user submitted it again from the box's history 3 s later. That
    prompt reads nothing, so the notes stay in the tray (the writer may get
    them twice). The hook stops it again, and desktop main, which keeps
    reporting a closed send's prompt (C21), reports the second stop row: the
    send stays as it is, the resubmitted prompt's turn ends, and the end is
    published. A retried report of the first stop row changes nothing."""
    page_id, capability = writer
    entered = datetime.now(UTC)
    answer = _sent_and_entered(factory_home=factory_home, library_api=library_api, page_id=page_id, entered=entered)
    send_id = answer["send_id"]
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=entered + timedelta(milliseconds=96), started_at=entered + timedelta(milliseconds=94))
    first = entered + timedelta(milliseconds=132)
    first_report = _take_back(library_api=library_api, send_id=send_id, at=first, evidence="stopped").json()
    again = entered + timedelta(seconds=3)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2",
         received_at=again + timedelta(milliseconds=96), started_at=again + timedelta(milliseconds=94))
    assert _send(factory_home=factory_home, send_id=send_id).state == "returned"
    assert tray_notes(client=library_api, page_id=page_id) != []
    assert _projection(factory_home=factory_home).state == "working"

    published: list[str] = []
    real = tray.notifier_for
    monkeypatch.setattr(tray, "notifier_for", lambda *, db_uri: published.append(db_uri) or real(db_uri=db_uri))
    second = again + timedelta(milliseconds=132)
    report = _take_back(library_api=library_api, send_id=send_id, at=second, evidence="stopped")
    assert report.json() == first_report | {"updated_at": report.json()["updated_at"]}
    assert published, "the stored turn end must reach the stream's readers"
    retried = _take_back(library_api=library_api, send_id=send_id, at=first, evidence="stopped")
    assert retried.json() == report.json()
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reason, stored.taken_back_at) == ("returned", "stopped_by_hook", second)
    assert _historical_sidecar_ends(factory_home=factory_home) == [
        (_turn_index(factory_home=factory_home, prompt_id=prompt_id), False) for prompt_id in ("p-1", "p-2")
    ]
    assert _projection(factory_home=factory_home).state == "idle"
