"""Desktop main's ``hooks_running`` and ``hooks_done`` reports, and the drained turn's second prompt
hook, replayed from live recordings on Claude Code 2.1.337, which each test describes. Claude Code
queues Cowork's message only once the user's own UserPromptSubmit hooks for it
end, so the running turn's tool step folds it into that turn only after the hooks row clears. While
the row shows, the running turn's Stop drains it, and the drained turn's own Stop answers the send.
Times count milliseconds from each recording's start."""

from datetime import UTC, datetime, timedelta

import pytest

from tests.factory.test_tray_joins import _delivery, _projection, _prompt, _send, writer  # noqa: F401
from tests.factory.test_tray_screen_evidence import _take_back
from tests.factory.tray_setup import MAIN, add_note, hook, send, set_state, tray_events, tray_notes, written

#: The recordings' prompts.
THREE = "Run the Bash command `sleep 3` three times, one after another, then reply with the single word three."
ONE = "Run the Bash command `sleep 3` once, then reply with the single word one."
LONG = "Run the Bash command `sleep 8` once, then reply with the single word long."
SIX = "Run the Bash command `sleep 6` once, then reply with the single word six."
PEAR = "Reply with the single word pear."
RAIN = "Write about 300 words on rain as plain paragraphs, with no headings, and use no tool."
SNOW = "Write about 300 words on snow as plain paragraphs, with no headings, and use no tool."


def _ms(start: datetime, ms: int) -> datetime:
    return start + timedelta(milliseconds=ms)


def _hooks_row(*, library_api, send_id: str, result: str, at: datetime):
    response = library_api.post(_delivery(send_id=send_id), json={"result": result, "at": at.isoformat()},
                                headers=MAIN)
    assert response.status_code == 200, response.text
    return response.json()


def _queued_send(
    *, factory_home, library_api, page_id: str, capability, start: datetime, prompt: str, prompt_id: str,
    prompt_ms: int, entered_ms: int, relay_ms: int,
) -> dict:
    """The writer runs ``prompt`` from ``prompt_ms``, and Cowork's message,
    entered at ``entered_ms``, queues under it, its relay's hook at ``relay_ms``."""
    hook(capability=capability, kind="UserPromptSubmit", prompt=prompt, prompt_id=prompt_id,
         received_at=_ms(start, prompt_ms))
    set_state(db_uri=factory_home.db_uri, state="working")
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert (answer["delivered"], answer["writer_state"]) == ("to_type", "working")
    report = library_api.post(_delivery(send_id=answer["send_id"]), json=written(entered_at=_ms(start, entered_ms)),
                              headers=MAIN)
    assert report.json()["state"] == "next_step"
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id=prompt_id,
         received_at=_ms(start, relay_ms + 3), started_at=_ms(start, relay_ms))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    return answer


def _tool_step(*, capability, prompt_id: str, at: datetime, tool_use_id: str) -> None:
    hook(capability=capability, kind="PostToolUse", tool_name="Bash", tool_input={"command": "sleep 3"},
         tool_response="done", tool_use_id=tool_use_id, prompt_id=prompt_id, received_at=at)


@pytest.mark.parametrize("debounced", [True, False])
def test_a_tool_step_while_the_users_slow_hook_runs_folds_nothing(*, factory_home, library_api, writer, debounced):
    """Live on Claude Code 2.1.337: Cowork's message entered at 2390 ms
    while the writer ran three sleeps, the relay's hook at 2426 ms under the
    running turn's id, and the user's 5 s hook for it ran until 7435 ms. The
    hooks row drew at 2462 ms and cleared at 7321 ms; a tool result's render
    cleared it from 5310 to 5373 ms, which a desktop main that doesn't wait
    out a clear reports too. The three tool steps at 5288 ms came while the
    hook ran, so the running turn's Stop at 7595 ms drains the message and
    answers nothing, and the drained turn's Stop at 8786 ms answers the
    send."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _queued_send(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability,
                          start=start, prompt=THREE, prompt_id="35fc0f3b", prompt_ms=384, entered_ms=2390,
                          relay_ms=2426)
    send_id = answer["send_id"]
    _hooks_row(library_api=library_api, send_id=send_id, result="hooks_running", at=_ms(start, 2462))
    for index, ms in enumerate((5288, 5289, 5289)):
        _tool_step(capability=capability, prompt_id="35fc0f3b", at=_ms(start, ms), tool_use_id=f"tu-{index}")
    if not debounced:
        _hooks_row(library_api=library_api, send_id=send_id, result="hooks_done", at=_ms(start, 5310))
        _hooks_row(library_api=library_api, send_id=send_id, result="hooks_running", at=_ms(start, 5373))
    row = _hooks_row(library_api=library_api, send_id=send_id, result="hooks_done", at=_ms(start, 7321))
    assert row["state"] == "next_step"
    hook(capability=capability, kind="Stop", last_assistant_message="three\n\nI ran the three sleeps.",
         prompt_id="35fc0f3b", received_at=_ms(start, 7595))
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reply) == ("read", None)
    assert _projection(factory_home=factory_home).state == "working"
    hook(capability=capability, kind="Stop", last_assistant_message="ok", prompt_id="cdd1afcf",
         received_at=_ms(start, 8786))
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reply) == ("answered", "ok")
    assert _projection(factory_home=factory_home).state == "idle"


@pytest.mark.parametrize("done", ["after_stop", "before_stop"])
def test_a_users_hook_that_outlasts_the_running_turn_leaves_the_send_to_the_drained_turn(
    *, factory_home, library_api, writer, done,
):
    """Live on Claude Code 2.1.337: Cowork's message entered at 2359 ms,
    the relay's hook at 2392 ms, and the user's 10 s hook for it ran until
    12398 ms. The hooks row drew at 2479 ms, a tool result's render cleared
    it from 4536 to 4649 ms, and the running turn's Stop at 5226 ms cleared
    it at 5244 ms, though the hook still ran. The tool step at 4530 ms
    folds nothing, so that Stop answers nothing, whether the report of the
    clear lands before or after the Stop's hook, and the drained turn's
    Stop at 13517 ms answers the send."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _queued_send(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability,
                          start=start, prompt=ONE, prompt_id="a84eabd5", prompt_ms=416, entered_ms=2359,
                          relay_ms=2392)
    send_id = answer["send_id"]
    _hooks_row(library_api=library_api, send_id=send_id, result="hooks_running", at=_ms(start, 2479))
    _tool_step(capability=capability, prompt_id="a84eabd5", at=_ms(start, 4530), tool_use_id="tu-1")
    _hooks_row(library_api=library_api, send_id=send_id, result="hooks_done", at=_ms(start, 4536))
    _hooks_row(library_api=library_api, send_id=send_id, result="hooks_running", at=_ms(start, 4649))
    if done == "before_stop":
        _hooks_row(library_api=library_api, send_id=send_id, result="hooks_done", at=_ms(start, 5244))
    hook(capability=capability, kind="Stop", last_assistant_message="one", prompt_id="a84eabd5",
         received_at=_ms(start, 5226))
    if done == "after_stop":
        _hooks_row(library_api=library_api, send_id=send_id, result="hooks_done", at=_ms(start, 5244))
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reply) == ("read", None)
    assert _projection(factory_home=factory_home).state == "working"
    hook(capability=capability, kind="Stop", last_assistant_message="ok", prompt_id="ab5b1c01",
         received_at=_ms(start, 13517))
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reply) == ("answered", "ok")
    assert _projection(factory_home=factory_home).state == "idle"


def test_a_tool_step_after_the_hooks_row_clears_folds_the_message(*, factory_home, library_api, writer):
    """The first test's timeline with a user's hook that ends at 3000 ms,
    before the tool steps at 5288 ms: the row clears then, Claude Code
    queues the message, and the next tool step folds it into the running
    turn, whose Stop at 7595 ms answers the send."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _queued_send(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability,
                          start=start, prompt=THREE, prompt_id="35fc0f3b", prompt_ms=384, entered_ms=2390,
                          relay_ms=2426)
    send_id = answer["send_id"]
    _hooks_row(library_api=library_api, send_id=send_id, result="hooks_running", at=_ms(start, 2462))
    _hooks_row(library_api=library_api, send_id=send_id, result="hooks_done", at=_ms(start, 3000))
    _tool_step(capability=capability, prompt_id="35fc0f3b", at=_ms(start, 5288), tool_use_id="tu-1")
    hook(capability=capability, kind="Stop", last_assistant_message="three", prompt_id="35fc0f3b",
         received_at=_ms(start, 7595))
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reply) == ("answered", "three")
    assert _projection(factory_home=factory_home).state == "idle"


def test_a_stop_by_the_users_hook_on_a_queued_message_leaves_the_users_own_message_unattributed(
    *, factory_home, library_api, writer,
):
    """Live on Claude Code 2.1.337: Cowork's message entered at 2544 ms
    under the running turn, the relay's hook at 2585 ms, and the user's
    instant hook answered ``{"continue": false}``, so no hooks row drew. The
    user's PEAR queued beside it at 4140 ms. The running turn's Stop at
    10425 ms drained the queue, the stop row drew at 10546 ms, and PEAR ran
    as a drained turn until 12087 ms. The sidecar sees nothing of the stop
    before its row draws, so it reads the tool step at 9728 ms as a fold, as
    it reads any queued prompt with no hooks row. The stop row's report
    returns the send, closes it, and drops the reply that Stop gave it, and
    the PEAR turn's Stop answers nothing."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _queued_send(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability,
                          start=start, prompt=LONG, prompt_id="99a9fb8f", prompt_ms=380, entered_ms=2544,
                          relay_ms=2585)
    send_id = answer["send_id"]
    hook(capability=capability, kind="UserPromptSubmit", prompt=PEAR, prompt_id="99a9fb8f",
         received_at=_ms(start, 4143), started_at=_ms(start, 4140))
    _tool_step(capability=capability, prompt_id="99a9fb8f", at=_ms(start, 9728), tool_use_id="tu-1")
    hook(capability=capability, kind="Stop", last_assistant_message="long", prompt_id="99a9fb8f",
         received_at=_ms(start, 10425))
    report = _take_back(library_api=library_api, send_id=send_id, at=_ms(start, 10546), evidence="stopped").json()
    assert (report["state"], report["reason"], report["closed"], report["reply"], report["answered_at"]) == (
        "returned", "stopped_by_hook", True, None, None,
    )
    assert tray_notes(client=library_api, page_id=page_id) != []
    hook(capability=capability, kind="Stop", last_assistant_message="pear", prompt_id="0f33f8eb",
         received_at=_ms(start, 12087))
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reason, stored.reply) == ("returned", "stopped_by_hook", None)
    assert _projection(factory_home=factory_home).state == "idle"


def test_an_esc_while_the_users_slow_hook_runs_fires_the_prompt_hook_again_in_the_drained_turn(
    *, factory_home, library_api, writer,
):
    """Live on Claude Code 2.1.337: Cowork's message entered at 2304 ms
    under the running turn, the relay's hook at 2355 ms, and the user's 8 s
    hook ran. The hooks row drew at 2394 ms. The user's Esc at 3832 ms
    interrupted the turn at 3954 ms, which drained the message, and Claude
    Code fired its UserPromptSubmit again 17 ms later under the drained
    turn's new id. That prompt is the drained turn's own, so the drained
    turn's Stop at 13727 ms answers the send and leaves the writer idle."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _queued_send(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability,
                          start=start, prompt=ONE, prompt_id="0afafb9c", prompt_ms=390, entered_ms=2304,
                          relay_ms=2355)
    send_id = answer["send_id"]
    _hooks_row(library_api=library_api, send_id=send_id, result="hooks_running", at=_ms(start, 2394))
    hook(capability=capability, kind="Interrupt", reason="stop", source="user", via="terminal", prompt_id="0afafb9c",
         received_at=_ms(start, 3954))
    assert _send(factory_home=factory_home, send_id=send_id).state == "read"
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="a79e1aa9",
         received_at=_ms(start, 3974), started_at=_ms(start, 3971))
    assert _projection(factory_home=factory_home).state == "working"
    _hooks_row(library_api=library_api, send_id=send_id, result="hooks_done", at=_ms(start, 12090))
    hook(capability=capability, kind="Stop", last_assistant_message="ok", prompt_id="a79e1aa9",
         received_at=_ms(start, 13727))
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.reply) == ("answered", "ok")
    assert _projection(factory_home=factory_home).state == "idle"


def test_a_resubmit_of_the_queued_prompt_right_after_an_esc_runs_as_one_turn(*, factory_home, library_api, writer):
    """Live on Claude Code 2.1.337: the user's SIX queued under the running
    turn at 2208 ms with an instant hook. A script pressed Esc at 3005 ms,
    which interrupted the turn at 3129 ms, then Up at 3175 ms, which drew
    SIX from the history in an empty box, and Enter at 3289 ms. The prompt
    hook came under a new id at 3321 ms, 192 ms after the Interrupt, and one
    turn ran SIX until its Stop at 11136 ms. The sidecar reads that hook as
    the drained turn's own, so that Stop leaves the writer idle."""
    _page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt=ONE, prompt_id="8405adca", received_at=_ms(start, 401))
    set_state(db_uri=factory_home.db_uri, state="working")
    hook(capability=capability, kind="UserPromptSubmit", prompt=SIX, prompt_id="8405adca", received_at=_ms(start, 2208))
    hook(capability=capability, kind="Interrupt", reason="stop", source="user", via="terminal", prompt_id="8405adca",
         received_at=_ms(start, 3129))
    hook(capability=capability, kind="UserPromptSubmit", prompt=SIX, prompt_id="22737abe", received_at=_ms(start, 3321))
    _tool_step(capability=capability, prompt_id="22737abe", at=_ms(start, 10109), tool_use_id="tu-1")
    hook(capability=capability, kind="Stop", last_assistant_message="six", prompt_id="22737abe",
         received_at=_ms(start, 11136))
    assert _projection(factory_home=factory_home).state == "idle"


def test_the_users_identical_prompt_a_second_after_an_esc_drain_queues_under_the_drained_turn(
    *, factory_home, library_api, writer,
):
    """The previous test's timeline with the user's Up and Enter a person's
    second later: the Esc's Interrupt at 3129 ms drained SIX into a drained
    turn, and the user's identical SIX came 1074 ms later, as the user's
    re-entry after a Stop came in the next test's recording. It queues
    under the drained turn, so the drained turn's Stop at 9000 ms drains it
    and the writer still works, until its own Stop at 15000 ms."""
    _page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt=ONE, prompt_id="8405adca", received_at=_ms(start, 401))
    set_state(db_uri=factory_home.db_uri, state="working")
    hook(capability=capability, kind="UserPromptSubmit", prompt=SIX, prompt_id="8405adca", received_at=_ms(start, 2208))
    hook(capability=capability, kind="Interrupt", reason="stop", source="user", via="terminal", prompt_id="8405adca",
         received_at=_ms(start, 3129))
    hook(capability=capability, kind="UserPromptSubmit", prompt=SIX, prompt_id="22737abe", received_at=_ms(start, 4203))
    hook(capability=capability, kind="Stop", last_assistant_message="six", prompt_id="22737abe",
         received_at=_ms(start, 9000))
    assert _projection(factory_home=factory_home).state == "working"
    hook(capability=capability, kind="Stop", last_assistant_message="six", prompt_id="5d1e0c2a",
         received_at=_ms(start, 15000))
    assert _projection(factory_home=factory_home).state == "idle"


@pytest.mark.parametrize("reentry_ms", [5883, 5109])
def test_the_users_identical_prompt_under_a_drained_turn_is_no_second_prompt_hook(
    *, factory_home, library_api, writer, reentry_ms,
):
    """Live on Claude Code 2.1.337: the running turn's Stop at 4809 ms
    drained the user's SNOW, and the user entered SNOW again at 5883 ms,
    which queued under the drained turn. A Stop's drain never fires a prompt
    hook again, so it queues there even 300 ms after the Stop, at 5109 ms.
    The drained turn's Stop at 9946 ms drains it, a tray send typed at 10500
    ms queues under its turn, and that turn's Stop at 12815 ms drains the
    send, which no reply answers."""
    page_id, capability = writer
    start = datetime.now(UTC)
    hook(capability=capability, kind="UserPromptSubmit", prompt=RAIN, prompt_id="2975", received_at=_ms(start, 424))
    set_state(db_uri=factory_home.db_uri, state="working")
    hook(capability=capability, kind="UserPromptSubmit", prompt=SNOW, prompt_id="2975", received_at=_ms(start, 1764))
    hook(capability=capability, kind="Stop", last_assistant_message="Rain is ...", prompt_id="2975",
         received_at=_ms(start, 4809))
    hook(capability=capability, kind="UserPromptSubmit", prompt=SNOW, prompt_id="3962",
         received_at=_ms(start, reentry_ms))
    hook(capability=capability, kind="Stop", last_assistant_message="Snow begins (first copy)", prompt_id="3962",
         received_at=_ms(start, 9946))
    assert _projection(factory_home=factory_home).state == "working"
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    assert answer["writer_state"] == "working"
    report = library_api.post(_delivery(send_id=answer["send_id"]), json=written(entered_at=_ms(start, 10500)),
                              headers=MAIN)
    assert report.json()["state"] == "next_step"
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="9be9",
         received_at=_ms(start, 10590), started_at=_ms(start, 10580))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    hook(capability=capability, kind="Stop", last_assistant_message="Snow begins (second copy)", prompt_id="9be9",
         received_at=_ms(start, 12815))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.reply) == ("read", None)
    assert _projection(factory_home=factory_home).state == "working"


@pytest.mark.parametrize("body", [
    {"result": "hooks_running"},
    {"result": "hooks_done"},
    {"result": "hooks_running", "at": "2026-12-08T12:00:00+00:00", "evidence": "queued"},
    {"result": "hooks_done", "at": "2026-12-08T12:00:00+00:00", "entered_at": "2026-12-08T12:00:00+00:00"},
    {"result": "written", "entered_at": "2026-12-08T12:00:00+00:00", "at": "2026-12-08T12:00:00+00:00"},
])
def test_a_hooks_report_needs_its_time_and_nothing_else(*, factory_home, library_api, writer, body):
    page_id, _capability = writer
    answer = send(client=library_api, page_id=page_id, notes=[add_note(client=library_api, page_id=page_id)]).json()
    response = library_api.post(_delivery(send_id=answer["send_id"]), json=body, headers=MAIN)
    assert response.status_code in (400, 422), response.text


def test_a_hooks_report_keeps_the_latest_times_changes_nothing_else_and_a_return_drops_them(
    *, factory_home, library_api, writer,
):
    """The reports change neither the send's state nor its row, store no
    change event, and keep the latest draw and the latest clear, so a retry
    of an older report changes nothing. A return drops them, and a returned
    send records none."""
    page_id, capability = writer
    start = datetime.now(UTC)
    answer = _queued_send(factory_home=factory_home, library_api=library_api, page_id=page_id, capability=capability,
                          start=start, prompt=ONE, prompt_id="p-1", prompt_ms=0, entered_ms=2000, relay_ms=2040)
    send_id = answer["send_id"]
    events = tray_events(db_uri=factory_home.db_uri)
    before = _hooks_row(library_api=library_api, send_id=send_id, result="hooks_running", at=_ms(start, 2100))
    _hooks_row(library_api=library_api, send_id=send_id, result="hooks_done", at=_ms(start, 4000))
    retried = _hooks_row(library_api=library_api, send_id=send_id, result="hooks_running", at=_ms(start, 2050))
    assert retried == before
    assert tray_events(db_uri=factory_home.db_uri) == events
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.hooks_running_at, stored.hooks_done_at) == (
        "next_step", _ms(start, 2100), _ms(start, 4000),
    )
    _take_back(library_api=library_api, send_id=send_id, at=_ms(start, 5000), evidence="queued")
    stored = _send(factory_home=factory_home, send_id=send_id)
    assert (stored.state, stored.hooks_running_at, stored.hooks_done_at) == ("returned", None, None)
    # A send out of the open states keeps no hooks row: the user's resubmit is not Cowork's Enter.
    _hooks_row(library_api=library_api, send_id=send_id, result="hooks_running", at=_ms(start, 6000))
    assert _send(factory_home=factory_home, send_id=send_id).hooks_running_at is None
