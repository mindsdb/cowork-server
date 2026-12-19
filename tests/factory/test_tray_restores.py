"""Desktop main's ``restored`` reports, replayed from live recordings on Claude Code 2.1.337, which
each test describes: Claude Code puts Cowork's message back in the writer's input box with no key at all when the user's
UserPromptSubmit hook blocks the prompt, and an Esc in the first tens of milliseconds after Enter can
land before the prompt's hook starts. Desktop main reports each restore at the time its mirror first
drew it, so the send returns, its turn ends, and only a prompt whose hook started after the draw reads
it again. Desktop main watches a send from its written report until the sidecar closes it for good, a
returned send included, so it reports every restore of the user's resubmits and a restore it drew
after a key that already returned the send."""

from datetime import UTC, datetime, timedelta

import pytest
from sqlmodel import col, select

from cowork.factory.models import FactoryEventRow
from cowork.factory.write_path import read_transaction
from tests.factory.test_tray_joins import (
    IDLE,
    _delivery,
    _projection,
    _prompt,
    _queues,
    _send,
    writer,  # noqa: F401
)
from cowork.factory.contract import HostedTabExit
from cowork.factory.hosted_tabs import record_exit
from cowork.factory.session_end import end_session
from tests.factory.test_tray_screen_evidence import _sent_and_entered, _sidecar_ends, _take_back, _turn_index
from tests.factory.tray_setup import (
    MAIN,
    WRITER,
    add_note,
    hook,
    hook_capability,
    launch,
    send,
    sends,
    set_state,
    spawn,
    tray_notes,
    written,
)


def _hook_ends(*, factory_home) -> list[tuple[int, bool]]:
    """Each hook ``turn.ended``'s turn and whether it is historical, in stream order."""
    with read_transaction(db_uri=factory_home.db_uri) as session:
        rows = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "turn.ended", FactoryEventRow.source == "hook",
        ).order_by(col(FactoryEventRow.seq))).all()
    return [(row.data["turn_index"], row.data.get("historical") is True) for row in rows]


def _restored(*, turn: int) -> dict:
    return {"turn_index": turn, "reason": "unknown", "restored": True}


def _next_prompt_runs_at_once(*, factory_home, library_api, page_id: str, capability, at: datetime) -> None:
    hook(capability=capability, kind="UserPromptSubmit", prompt="Next step.", prompt_id="p-next", received_at=at)
    assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)["Next step."] == IDLE


def test_a_blocked_prompt_at_an_idle_writer_returns_and_only_a_resubmit_reads_it_again(
    *, factory_home, library_api, writer,
):
    """Live on Claude Code 2.1.337: the relay's hook started 61 ms after
    Cowork's Enter and read the send, the user's hook blocked the prompt, and
    Claude Code put the message back in the box with no key, no Stop and no
    Interrupt. The restore's report returns the send and ends its turn. The
    user then submits the message again, which reads it, and a retried report
    of the first restore changes nothing."""
    page_id, capability = writer
    entered = datetime.now(UTC)
    answer = _sent_and_entered(factory_home=factory_home, library_api=library_api, page_id=page_id, entered=entered)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=entered + timedelta(milliseconds=70), started_at=entered + timedelta(milliseconds=61))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    drawn = entered + timedelta(milliseconds=140)
    restored = _take_back(library_api=library_api, send_id=answer["send_id"], at=drawn, evidence="restored")
    assert (restored.status_code, restored.json()["state"], restored.json()["reason"]) == (200, "returned", "taken_back")
    assert tray_notes(client=library_api, page_id=page_id) != []
    turn = _turn_index(factory_home=factory_home, prompt_id="p-1")
    assert _sidecar_ends(factory_home=factory_home) == [_restored(turn=turn)]
    assert _projection(factory_home=factory_home).state == "idle"
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2",
         received_at=drawn + timedelta(seconds=3), started_at=drawn + timedelta(seconds=2.9))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reading_turn_index) == ("read", _turn_index(factory_home=factory_home, prompt_id="p-2"))
    assert tray_notes(client=library_api, page_id=page_id) == []
    retried = _take_back(library_api=library_api, send_id=answer["send_id"], at=drawn, evidence="restored")
    assert (retried.status_code, retried.json()["state"]) == (200, "read")
    assert _sidecar_ends(factory_home=factory_home) == [_restored(turn=turn)]
    assert _projection(factory_home=factory_home).state == "working"


def _working_sent(*, factory_home, library_api, page_id: str, capability, start: datetime, entered: datetime) -> dict:
    """A send typed under the writer's running turn ``p-1``, which started at
    ``start``, with Cowork's Enter at ``entered``."""
    hook(capability=capability, kind="UserPromptSubmit", prompt="Write about clouds.", prompt_id="p-1",
         received_at=start)
    set_state(db_uri=factory_home.db_uri, state="working")
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert (answer["delivered"], answer["writer_state"]) == ("to_type", "working")
    report = library_api.post(_delivery(send_id=answer["send_id"]), json=written(entered_at=entered), headers=MAIN)
    assert report.json()["state"] == "next_step"
    return answer


@pytest.mark.parametrize("relay_ms", [45, 200])
@pytest.mark.parametrize("order", ["hook_first", "restore_first"])
def test_a_blocked_prompt_queued_under_a_working_turn_returns_and_the_drain_reads_nothing(
    *, factory_home, library_api, writer, order, relay_ms,
):
    """Live on Claude Code 2.1.337: Cowork's Enter came while the writer
    worked, the queued prompt's hook started 39 ms later under the running
    turn's prompt id, and the user's hook blocked it, so the message never
    left the box. The restore's report, landing before or after that hook's,
    and the hook's receipt before or after the draw, return the send, the
    prompt never drains, and the running turn's Stop leaves the writer
    idle."""
    page_id, capability = writer
    start = datetime.now(UTC)
    entered = start + timedelta(seconds=2)
    answer = _working_sent(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, start=start, entered=entered)
    started = entered + timedelta(milliseconds=39)
    drawn = entered + timedelta(milliseconds=60)

    def blocked() -> None:
        hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
             received_at=entered + timedelta(milliseconds=relay_ms), started_at=started)

    def restore() -> None:
        taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=drawn, evidence="restored")
        assert (taken.status_code, taken.json()["state"]) == (200, "returned")

    for step in ([blocked, restore] if order == "hook_first" else [restore, blocked]):
        step()
    assert (_send(factory_home=factory_home, send_id=answer["send_id"]).state) == "returned"
    # The running turn runs on.
    assert _projection(factory_home=factory_home).state == "working"
    hook(capability=capability, kind="Stop", last_assistant_message="Clouds are visible masses.", prompt_id="p-1",
         received_at=entered + timedelta(seconds=1.8))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reason, stored.read_at) == ("returned", "taken_back", None)
    assert tray_notes(client=library_api, page_id=page_id) != []
    assert _projection(factory_home=factory_home).state == "idle"
    _next_prompt_runs_at_once(factory_home=factory_home, library_api=library_api, page_id=page_id,
                              capability=capability, at=entered + timedelta(seconds=5))


def test_a_restore_that_lands_before_the_blocked_prompts_hook_ends_its_turn_as_it_lands(
    *, factory_home, library_api, writer,
):
    """Live on Claude Code 2.1.337: the box held the message again 138 ms
    after Enter, and the relay's hook, which started at 104 ms, reached the
    sidecar after the restore's report. That hook reads nothing and its turn
    ends as it lands, so the writer's next prompt runs at once."""
    page_id, capability = writer
    entered = datetime.now(UTC)
    answer = _sent_and_entered(factory_home=factory_home, library_api=library_api, page_id=page_id, entered=entered)
    drawn = entered + timedelta(milliseconds=138)
    restored = _take_back(library_api=library_api, send_id=answer["send_id"], at=drawn, evidence="restored")
    assert (restored.status_code, restored.json()["state"]) == (200, "returned")
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=drawn + timedelta(milliseconds=30), started_at=entered + timedelta(milliseconds=104))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reading_turn_index) == ("returned", None)
    assert _sidecar_ends(factory_home=factory_home) == [_restored(turn=_turn_index(factory_home=factory_home,
                                                                                   prompt_id="p-1"))]
    assert _projection(factory_home=factory_home).state == "idle"
    _next_prompt_runs_at_once(factory_home=factory_home, library_api=library_api, page_id=page_id,
                              capability=capability, at=drawn + timedelta(seconds=5))


@pytest.mark.parametrize("key_evidence", [None, "fresh"])
@pytest.mark.parametrize("order", ["hook_first", "restore_first"])
def test_an_early_esc_whose_hook_started_after_the_key_returns_at_the_restore(
    *, factory_home, library_api, writer, key_evidence, order,
):
    """Live on Claude Code 2.1.337: the user's Esc came 67 ms after Cowork's
    Enter, the relay's hook started 30 ms after the Esc, and Claude Code
    drew the message back in the box 135 ms after the Esc, then fired the
    Interrupt. By the key's time alone the prompt came after the key, so its
    hook reads the send. With ``fresh`` evidence the key's report already
    returned the send, and desktop main's watch of the returned send still
    reports the restore. The restore's draw, which came after the hook
    started, returns it in either order, and its turn ends once: the
    Interrupt that lands after the restored end is kept historical."""
    page_id, capability = writer
    entered = datetime.now(UTC)
    answer = _sent_and_entered(factory_home=factory_home, library_api=library_api, page_id=page_id, entered=entered)
    key = entered + timedelta(milliseconds=67)
    started = key + timedelta(milliseconds=30)
    drawn = key + timedelta(milliseconds=135)
    _take_back(library_api=library_api, send_id=answer["send_id"], at=key, evidence=key_evidence)

    def prompt() -> None:
        hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
             received_at=started + timedelta(milliseconds=10), started_at=started)

    def restore() -> None:
        _take_back(library_api=library_api, send_id=answer["send_id"], at=drawn, evidence="restored")

    for step in ([prompt, restore] if order == "hook_first" else [restore, prompt]):
        step()
    hook(capability=capability, kind="Interrupt", reason="stop", source="user", via="terminal", prompt_id="p-1",
         received_at=drawn + timedelta(milliseconds=20))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reason, stored.taken_back_at) == ("returned", "taken_back", drawn)
    turn = _turn_index(factory_home=factory_home, prompt_id="p-1")
    assert _sidecar_ends(factory_home=factory_home) == [_restored(turn=turn)]
    assert (turn, False) not in _hook_ends(factory_home=factory_home)
    assert _projection(factory_home=factory_home).state == "idle"
    _next_prompt_runs_at_once(factory_home=factory_home, library_api=library_api, page_id=page_id,
                              capability=capability, at=drawn + timedelta(seconds=5))


def test_the_interrupt_after_a_landing_restored_end_is_kept_historical(*, factory_home, library_api, writer):
    """Live on Claude Code 2.1.337: the relay's hook started before the Esc and
    landed after its report, so the prompt's turn ended as restored as it
    landed. Claude Code's Interrupt for the same Esc lands after that and ends
    nothing new."""
    page_id, capability = writer
    entered = datetime.now(UTC)
    answer = _sent_and_entered(factory_home=factory_home, library_api=library_api, page_id=page_id, entered=entered)
    key = entered + timedelta(milliseconds=60)
    _take_back(library_api=library_api, send_id=answer["send_id"], at=key, evidence="fresh")
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=key + timedelta(milliseconds=80), started_at=entered + timedelta(milliseconds=25))
    hook(capability=capability, kind="Interrupt", reason="stop", source="user", via="terminal", prompt_id="p-1",
         received_at=key + timedelta(milliseconds=150))
    turn = _turn_index(factory_home=factory_home, prompt_id="p-1")
    assert _sidecar_ends(factory_home=factory_home) == [_restored(turn=turn)]
    assert _hook_ends(factory_home=factory_home)[-1] == (turn, True)
    assert _projection(factory_home=factory_home).state == "idle"


@pytest.mark.parametrize("order", ["key_first", "hook_first"])
def test_a_kept_key_never_returns_a_prompt_whose_hook_started_after_it(*, factory_home, library_api, writer, order):
    """Live on Claude Code 2.1.337: a key with no evidence 50 ms after Cowork's
    Enter is kept for the prompt that reads the send. The prompt that comes
    is the user's own submit, whose hook started 2.9 s after the key, so it
    reads the send and its notes leave the tray once, whether the key's
    report lands before that prompt's hook or after it."""
    page_id, capability = writer
    entered = datetime.now(UTC)
    answer = _sent_and_entered(factory_home=factory_home, library_api=library_api, page_id=page_id, entered=entered)
    key = entered + timedelta(milliseconds=50)

    def prompt() -> None:
        hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2",
             received_at=key + timedelta(seconds=3), started_at=key + timedelta(seconds=2.9))

    if order == "hook_first":
        prompt()
    kept = _take_back(library_api=library_api, send_id=answer["send_id"], at=key, evidence=None)
    assert kept.json()["state"] == ("typed" if order == "key_first" else "read")
    if order == "key_first":
        prompt()
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    assert tray_notes(client=library_api, page_id=page_id) == []


def test_a_kept_key_before_the_prompts_hook_started_never_returns_it_at_the_typing_report(
    *, factory_home, library_api, writer,
):
    """Desktop main's typing report lands last: the key 50 ms after Cowork's
    Enter is kept, and the prompt whose hook started 30 ms after the key
    reads the send. The typing report then places the key after Enter and
    before the relay, but before the hook started too, so the send stays
    read."""
    page_id, capability = writer
    entered = datetime.now(UTC)
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    key = entered + timedelta(milliseconds=50)
    assert _take_back(library_api=library_api, send_id=answer["send_id"], at=key, evidence=None).json()["state"] == (
        "sending"
    )
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=key + timedelta(milliseconds=100), started_at=key + timedelta(milliseconds=30))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    report = library_api.post(_delivery(send_id=answer["send_id"]), json=written(entered_at=entered), headers=MAIN)
    assert (report.status_code, report.json()["state"]) == (200, "read")
    assert tray_notes(client=library_api, page_id=page_id) == []


@pytest.mark.parametrize("order", ["interrupt_first", "key_first"])
def test_the_users_esc_after_the_prompts_hook_started_returns_it_before_the_typing_report(
    *, factory_home, library_api, writer, order,
):
    """The relay's hook started 20 ms after Cowork's Enter and reached the
    sidecar at 200 ms, before desktop main's typing report. The user's Esc
    at 100 ms, after that hook started, stopped the turn before any tool
    step, so Claude Code put the prompt back: the key and the Interrupt
    return the send in either order, though the key came before the hook's
    receipt and no typing report places it yet."""
    page_id, capability = writer
    entered = datetime.now(UTC)
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    send_id = answer["send_id"]
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=entered + timedelta(milliseconds=200), started_at=entered + timedelta(milliseconds=20))
    assert _send(factory_home=factory_home, send_id=send_id).state == "read"
    key = entered + timedelta(milliseconds=100)

    def interrupt() -> None:
        hook(capability=capability, kind="Interrupt", reason="stop", source="user", via="terminal", prompt_id="p-1",
             received_at=entered + timedelta(milliseconds=250))

    if order == "interrupt_first":
        interrupt()
    _take_back(library_api=library_api, send_id=send_id, at=key, evidence=None)
    if order == "key_first":
        interrupt()
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reason, stored.taken_back_at) == ("returned", "taken_back", key)
    assert tray_notes(client=library_api, page_id=page_id) != []
    report = library_api.post(_delivery(send_id=send_id), json=written(entered_at=entered), headers=MAIN)
    assert (report.status_code, report.json()["state"]) == (200, "returned")


def test_a_kept_key_still_returns_a_prompt_whose_hook_started_before_it(*, factory_home, library_api, writer):
    """The relay's hook started 20 ms after Enter, the user's Esc came 30 ms
    later while the relay still waited on the sidecar, and the hook's post
    landed after the key's report: the key put that prompt back."""
    page_id, capability = writer
    entered = datetime.now(UTC)
    answer = _sent_and_entered(factory_home=factory_home, library_api=library_api, page_id=page_id, entered=entered)
    key = entered + timedelta(milliseconds=50)
    _take_back(library_api=library_api, send_id=answer["send_id"], at=key, evidence=None)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=key + timedelta(milliseconds=80), started_at=entered + timedelta(milliseconds=20))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "returned"


def test_a_key_with_no_evidence_counts_against_a_queued_prompt_from_its_hooks_start(
    *, factory_home, library_api, writer,
):
    """The queued prompt's hook started 30 ms after Cowork's Enter and
    reached the sidecar 400 ms later, before desktop main's typing report.
    The user's Up 100 ms after Enter came after that hook started, so it took
    the prompt back, though it came before the hook's receipt."""
    page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Write about clouds.", prompt_id="p-1",
         received_at=start)
    set_state(db_uri=factory_home.db_uri, state="working")
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    entered = start + timedelta(seconds=2)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=entered + timedelta(milliseconds=430), started_at=entered + timedelta(milliseconds=30))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=entered + timedelta(milliseconds=100),
                       evidence=None)
    assert (taken.status_code, taken.json()["state"], taken.json()["reason"]) == (200, "returned", "taken_back")


def _watched(*, library_api, page_id: str) -> list[tuple[str, str, bool]]:
    """The sends desktop main's watch reads: each one's id, state and ``closed``."""
    return [(row["send_id"], row["state"], row["closed"]) for row in sends(client=library_api, page_id=page_id)]


def test_a_hook_that_blocks_each_resubmit_returns_the_send_each_time(*, factory_home, library_api, writer):
    """Live on Claude Code 2.1.337: the relay's hook started 62 ms after
    Cowork's Enter, the user's hook blocked the prompt, and the box held the
    message again by 120 ms. The user pressed Enter on it at 2069 ms, the
    relay's hook started at 2112 ms under a new prompt id, the user's hook
    blocked it again, and the box held the message again. Desktop main still
    watches the returned send, so it reports that second restore too: the
    resubmit reads the send, the second restore returns it and ends the
    resubmit's turn, and the writer's next prompt runs at once and answers
    nothing."""
    page_id, capability = writer
    entered = datetime.now(UTC)
    answer = _sent_and_entered(factory_home=factory_home, library_api=library_api, page_id=page_id, entered=entered)
    send_id = answer["send_id"]
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=entered + timedelta(milliseconds=70), started_at=entered + timedelta(milliseconds=62))
    first = _take_back(library_api=library_api, send_id=send_id, at=entered + timedelta(milliseconds=120),
                       evidence="restored")
    assert (first.json()["state"], first.json()["closed"]) == ("returned", False)
    assert _watched(library_api=library_api, page_id=page_id) == [(send_id, "returned", False)]
    assert tray_notes(client=library_api, page_id=page_id) != []

    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-2",
         received_at=entered + timedelta(milliseconds=2120), started_at=entered + timedelta(milliseconds=2112))
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reading_prompt_id) == ("read", "p-2")
    assert tray_notes(client=library_api, page_id=page_id) == []
    second_drawn = entered + timedelta(milliseconds=2180)
    second = _take_back(library_api=library_api, send_id=send_id, at=second_drawn, evidence="restored")
    assert (second.json()["state"], second.json()["reason"], second.json()["closed"]) == (
        "returned", "taken_back", False,
    )
    assert tray_notes(client=library_api, page_id=page_id) != []
    assert _sidecar_ends(factory_home=factory_home) == [
        _restored(turn=_turn_index(factory_home=factory_home, prompt_id=prompt_id)) for prompt_id in ("p-1", "p-2")
    ]
    assert _projection(factory_home=factory_home).state == "idle"
    # The user cleared the box with Ctrl+C, which fires no hook at idle, and asked something else.
    _next_prompt_runs_at_once(factory_home=factory_home, library_api=library_api, page_id=page_id,
                              capability=capability, at=entered + timedelta(seconds=10))
    hook(capability=capability, kind="Stop", last_assistant_message="It builds the docs.", prompt_id="p-next",
         received_at=entered + timedelta(seconds=14))
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reply, stored.taken_back_at) == ("returned", None, second_drawn)
    assert _projection(factory_home=factory_home).state == "idle"


def test_an_early_esc_whose_restore_is_reported_after_its_interrupt_still_returns_the_send(
    *, factory_home, library_api, writer,
):
    """The early Esc above, live on Claude Code 2.1.337, with the restore's
    report retried past the Interrupt: the key's ``fresh`` report returned
    the send, the relay's hook, which started 30 ms after the key, read it,
    and the Interrupt ended its turn. The restore drawn 135 ms after the
    key still returns the send, and ends nothing more."""
    page_id, capability = writer
    entered = datetime.now(UTC)
    answer = _sent_and_entered(factory_home=factory_home, library_api=library_api, page_id=page_id, entered=entered)
    key = entered + timedelta(milliseconds=67)
    started = key + timedelta(milliseconds=30)
    drawn = key + timedelta(milliseconds=135)
    assert _take_back(library_api=library_api, send_id=answer["send_id"], at=key, evidence="fresh").json()["state"] == (
        "returned"
    )
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=started + timedelta(milliseconds=10), started_at=started)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    hook(capability=capability, kind="Interrupt", reason="stop", source="user", via="terminal", prompt_id="p-1",
         received_at=drawn + timedelta(milliseconds=20))
    restored = _take_back(library_api=library_api, send_id=answer["send_id"], at=drawn, evidence="restored")
    assert (restored.json()["state"], restored.json()["reason"], restored.json()["closed"]) == (
        "returned", "taken_back", False,
    )
    assert tray_notes(client=library_api, page_id=page_id) != []
    turn = _turn_index(factory_home=factory_home, prompt_id="p-1")
    assert _sidecar_ends(factory_home=factory_home) == []
    assert (turn, False) in _hook_ends(factory_home=factory_home)
    assert _projection(factory_home=factory_home).state == "idle"
    _next_prompt_runs_at_once(factory_home=factory_home, library_api=library_api, page_id=page_id,
                              capability=capability, at=drawn + timedelta(seconds=5))


def _historical_sidecar_ends(*, factory_home) -> list[tuple[int, bool]]:
    with read_transaction(db_uri=factory_home.db_uri) as session:
        rows = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.kind == "turn.ended", FactoryEventRow.source == "sidecar",
        ).order_by(col(FactoryEventRow.seq))).all()
    return [(row.data["turn_index"], row.data.get("historical") is True) for row in rows]


def test_one_up_that_recalls_two_queued_sends_returns_both(*, factory_home, library_api, writer):
    """Live on Claude Code 2.1.337: the writer ran ``sleep 20``. Cowork
    typed send A at 3166 ms and send B at 5237 ms, each queued under the
    running turn with its id, and the user's Up at 6083 ms took both back
    into one box taller than the screen. Desktop main reports a restore for
    each send whose own text shows in the box: both return, neither queued
    prompt ever drains, and the running turn's Interrupt at 12800 ms leaves
    the writer idle."""
    page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Run the Bash command sleep 20.", prompt_id="p-1",
         received_at=start)
    set_state(db_uri=factory_home.db_uri, state="working")
    answers = []
    for entered_ms, relay_ms in ((3166, 3253), (5237, 5319)):
        entered = start + timedelta(milliseconds=entered_ms)
        answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
        report = library_api.post(_delivery(send_id=answer["send_id"]), json=written(entered_at=entered), headers=MAIN)
        assert report.json()["state"] == "next_step"
        hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
             received_at=start + timedelta(milliseconds=relay_ms + 8), started_at=start + timedelta(milliseconds=relay_ms))
        answers.append(answer)
    queued = [_send(factory_home=factory_home, send_id=answer["send_id"]) for answer in answers]
    assert [stored.state for stored in queued] == ["next_step", "next_step"]
    drawn = start + timedelta(milliseconds=6405)
    for answer in answers:
        taken = _take_back(library_api=library_api, send_id=answer["send_id"], at=drawn, evidence="restored")
        assert (taken.json()["state"], taken.json()["closed"]) == ("returned", False)
    assert len(tray_notes(client=library_api, page_id=page_id)) == 2
    # Each queued prompt's turn ends where it waits; the turn it queued under runs on.
    ends = [(stored.reading_turn_index, True) for stored in queued]
    assert _historical_sidecar_ends(factory_home=factory_home) == ends
    assert _projection(factory_home=factory_home).state == "working"
    # A later restore of send A, as when the box draws it again, moves its
    # take-back and ends its turn no second time.
    again = _take_back(library_api=library_api, send_id=answers[0]["send_id"], at=drawn + timedelta(milliseconds=300),
                       evidence="restored")
    assert again.json()["state"] == "returned"
    assert _send(factory_home=factory_home, send_id=answers[0]["send_id"]).taken_back_at == drawn + timedelta(
        milliseconds=300,
    )
    assert _historical_sidecar_ends(factory_home=factory_home) == ends
    hook(capability=capability, kind="Interrupt", reason="stop", source="user", via="terminal", prompt_id="p-1",
         received_at=start + timedelta(milliseconds=12800))
    for answer in answers:
        stored = _send(factory_home=factory_home, send_id=answer["send_id"])
        assert (stored.state, stored.read_at) == ("returned", None)
    assert _projection(factory_home=factory_home).state == "idle"
    _next_prompt_runs_at_once(factory_home=factory_home, library_api=library_api, page_id=page_id,
                              capability=capability, at=start + timedelta(seconds=20))


@pytest.mark.parametrize("how", ["end_agent", "process_exit", "relaunch"])
def test_a_returned_send_stays_watched_until_its_writers_launch_ends(*, factory_home, library_api, writer, how):
    """A send a restore returned stays in desktop main's watch while its
    writer's launch runs, since the user can submit its message again. Once
    that launch ends, or a new launch of the writer starts, the sidecar
    closes it for good: it leaves the watch, a late restore answers it as it
    stands, and a prompt of the new launch that holds its message reads
    nothing."""
    page_id, capability = writer
    entered = datetime.now(UTC)
    answer = _sent_and_entered(factory_home=factory_home, library_api=library_api, page_id=page_id, entered=entered)
    send_id = answer["send_id"]
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=entered + timedelta(milliseconds=70), started_at=entered + timedelta(milliseconds=62))
    drawn = entered + timedelta(milliseconds=120)
    returned = _take_back(library_api=library_api, send_id=send_id, at=drawn, evidence="restored").json()
    assert _watched(library_api=library_api, page_id=page_id) == [(send_id, "returned", False)]
    # The Sent tab lists it with its reason while its note is back in the tray.
    assert [(row["send_id"], row["reason"]) for row in sends(client=library_api, page_id=page_id, open=False)] == [
        (send_id, "taken_back"),
    ]

    if how == "end_agent":
        end_session(db_uri=factory_home.db_uri, session_id=WRITER)
    elif how == "process_exit":
        record_exit(db_uri=factory_home.db_uri, session_id=WRITER, exited=HostedTabExit(quitting=False, pid=4242))
    else:
        seq = launch(db_uri=factory_home.db_uri, at=drawn + timedelta(seconds=1))
        spawn(db_uri=factory_home.db_uri, expected_seq=seq)
    assert _watched(library_api=library_api, page_id=page_id) == []
    late = _take_back(library_api=library_api, send_id=send_id, at=drawn + timedelta(seconds=2), evidence="restored")
    assert (late.status_code, late.json()) == (200, {**returned, "closed": True})
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.taken_back_at) == ("returned", drawn)
    if how == "relaunch":
        relaunched = hook_capability(db_uri=factory_home.db_uri, seq=seq)
        hook(capability=relaunched, kind="SessionStart", source="startup")
        hook(capability=relaunched, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-9")
        assert _send(factory_home=factory_home, send_id=send_id).state == "returned"
    assert tray_notes(client=library_api, page_id=page_id) != []


@pytest.mark.parametrize("second", ["same_message", "other_prompt"])
def test_an_esc_while_the_queued_messages_own_hook_runs_drains_it_with_a_second_prompt_hook(
    *, factory_home, library_api, writer, second,
):
    """Live on Claude Code 2.1.337: Cowork's message queued under the
    running turn p-1, the relay's hook at 84 ms under p-1's id, while the
    user's 9 s UserPromptSubmit hook still ran. The user's Esc interrupted
    p-1 at 1774 ms, which drained the message, and Claude Code fired its
    UserPromptSubmit again at 1817 ms under the drained turn's new id p-2.
    That prompt is the drained turn's own, so the Stop p-2 at 12709 ms ends
    the drained turn, answers the send and leaves the writer idle. A prompt
    of other text that comes then under p-2 is queued under the drained
    turn, as any prompt the user submits while it runs."""
    page_id, capability = writer
    start = datetime.now(UTC)
    entered = start + timedelta(milliseconds=1814)
    answer = _working_sent(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, start=start, entered=entered)
    send_id = answer["send_id"]
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=entered + timedelta(milliseconds=90), started_at=entered + timedelta(milliseconds=84))
    assert _send(factory_home=factory_home, send_id=send_id).state == "next_step"
    hook(capability=capability, kind="Interrupt", reason="stop", source="user", via="terminal", prompt_id="p-1",
         received_at=entered + timedelta(milliseconds=1780))
    assert _send(factory_home=factory_home, send_id=send_id).state == "read"
    text = _prompt(answer=answer) if second == "same_message" else "Write about rain."
    hook(capability=capability, kind="UserPromptSubmit", prompt=text, prompt_id="p-2",
         received_at=entered + timedelta(milliseconds=1825), started_at=entered + timedelta(milliseconds=1817))
    assert _projection(factory_home=factory_home).state == "working"
    if second == "other_prompt":
        assert _queues(factory_home=factory_home, library_api=library_api, page_id=page_id)[text][0] is True
        return
    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.", prompt_id="p-2",
         received_at=entered + timedelta(milliseconds=12709))
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reply) == ("answered", "Mondays run the poll late.")
    assert _projection(factory_home=factory_home).state == "idle"
    _next_prompt_runs_at_once(factory_home=factory_home, library_api=library_api, page_id=page_id,
                              capability=capability, at=entered + timedelta(seconds=20))


@pytest.mark.parametrize("second", ["send", "user_prompt"])
def test_a_prompt_queued_during_a_blocking_hook_runs_at_once_when_the_restore_lands_after_its_hook(
    *, factory_home, library_api, writer, second,
):
    """The relay's hook of Cowork's message A started 61 ms after its Enter
    and read A, and the user's slow hook blocked it after 5 s. Claude Code
    queued the next message while that hook ran, a tray send B or the
    user's own prompt, and ran it at once when the hook blocked A, under a
    new id, and its hook reached the sidecar at 5005 ms, before the restore
    of A drawn at 5040 ms. The restore returns A and lets B's prompt run:
    the writer still works, a send B reads at its prompt's time, and B's
    own Stop answers it and leaves the writer idle."""
    page_id, capability = writer
    start = datetime.now(UTC)
    first = _sent_and_entered(factory_home=factory_home, library_api=library_api, page_id=page_id, entered=start)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=first), prompt_id="p-a",
         received_at=start + timedelta(milliseconds=70), started_at=start + timedelta(milliseconds=61))
    prompt = "Write about rain."
    queued = None
    if second == "send":
        queued = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
        report = library_api.post(_delivery(send_id=queued["send_id"]),
                                  json=written(entered_at=start + timedelta(seconds=2)), headers=MAIN)
        assert report.json()["state"] == "next_step"
        prompt = _prompt(answer=queued)
    hook(capability=capability, kind="UserPromptSubmit", prompt=prompt, prompt_id="p-b",
         received_at=start + timedelta(milliseconds=5010), started_at=start + timedelta(milliseconds=5005))
    restored = _take_back(library_api=library_api, send_id=first["send_id"], at=start + timedelta(milliseconds=5040),
                          evidence="restored")
    assert (restored.json()["state"], restored.json()["reason"]) == ("returned", "taken_back")
    assert _projection(factory_home=factory_home).state == "working"
    if queued is not None:
        stored = _send(factory_home=factory_home, send_id=queued["send_id"])
        assert (stored.state, stored.read_at) == ("read", start + timedelta(milliseconds=5010))
    hook(capability=capability, kind="Stop", last_assistant_message="Rain falls.", prompt_id="p-b",
         received_at=start + timedelta(seconds=9))
    assert _projection(factory_home=factory_home).state == "idle"
    if queued is not None:
        stored = _send(factory_home=factory_home, send_id=queued["send_id"])
        assert (stored.state, stored.reply) == ("answered", "Rain falls.")
