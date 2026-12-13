"""The private idle hook and the public Agents row agree on each wake decision."""

import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from sqlmodel import col, select

from cowork import capability_tokens
from cowork.capability_tokens import CapabilityRecord
from cowork.factory import events, mail, mail_wake
from cowork.factory.credentials import MAIL_WAIT_PATH, MCP_TOKEN_HEADER
from cowork.factory.event_stream import append_event
from cowork.factory.mail_history import read_history
from cowork.factory.models import FactoryEventRow, FactoryHostedTab, FactorySessionRow, MailMessage, MeasurementClock
from cowork.factory.notifier import notifier_for
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_claude_hook_run_boundaries import send as send_hook
from tests.factory.test_factory_mcp import end, started_token
from tests.factory.test_mail import Agent, mailroom  # noqa: F401

CASES = json.loads((Path(__file__).parent / "fixtures" / "mail_wake_cases.json").read_text())
QUIET = {"exit_code": 0, "line": ""}


def _envelope(agent):
    return dict(user_id=agent.scope.user_id, project_id=agent.scope.project_id, session_id=agent.session_id,
                work_item_id=agent.scope.work_item_id, harness=agent.scope.harness)


def _tab(*, agent, mode, available):
    scope = agent.scope
    if scope.harness in ("claude_code", "codex_tab"):
        with write_transaction(db_uri=scope.db_uri) as db:
            db.add(FactoryHostedTab(
                tab_id=agent.session_id, name=agent.session_id, user_id=scope.user_id, project_id=scope.project_id,
                launch_seq=scope.launch_seq, harness=scope.harness, flow_agent=scope.flow_agent,
                work_item_id=scope.work_item_id, cwd="/tmp", extra_dirs=[], launch_mode="own_login", ultracode=False,
                opened_at=datetime.now(UTC), state="working", tab_open=True, permission_mode=mode, bypass_available=available,
            ))
    source = events.STREAM_SOURCES.get(scope.harness, "hook")
    append_event(db_uri=scope.db_uri, event=events.SessionStarted(
        **_envelope(agent), source=source, data=events.SessionStartedData(cwd="/tmp", permission_mode=mode),
    ))
    append_event(db_uri=scope.db_uri, event=events.TurnStarted(
        **_envelope(agent), source=source, data=events.TurnStartedData(turn_index=1, opened_by="user"),
    ))
    _finish(agent=agent, index=1)


def _finish(*, agent, index):
    append_event(db_uri=agent.scope.db_uri, event=events.TurnEnded(
        **_envelope(agent), source=events.STREAM_SOURCES.get(agent.scope.harness, "hook"),
        data=events.TurnEndedData(turn_index=index, reason="stop"),
    ))


def _row(*, agent):
    with read_transaction(db_uri=agent.scope.db_uri) as db:
        return db.get(FactorySessionRow, agent.session_id).projection


def _blocked(*, agent):
    with read_transaction(db_uri=agent.scope.db_uri) as db:
        return [row.data for row in db.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == agent.session_id, FactoryEventRow.kind == "mail.wake_blocked",
        ).order_by(FactoryEventRow.seq))]


async def _post(*, room, token):
    response = await room.client.post(MAIL_WAIT_PATH, headers={MCP_TOKEN_HEADER: token})
    assert response.status_code == 200
    return response.json()


async def _arm(*, room, agent):
    # Wait for the private request to own the idle hook, including when a
    # second Stop replaces the first. No fixed sleep determines the winner.
    def owner():
        with mail_wake._WAIT_LOCK:
            return next((wait for wait in mail_wake._WAITS.values() if wait.scope == agent.scope
                         and wait.session_id == agent.session_id), None)

    old = owner()
    request = asyncio.create_task(_post(room=room, token=agent.token))
    async with asyncio.timeout(5):
        while owner() is old and not request.done():
            await asyncio.sleep(0.001)
    return request


@pytest.mark.parametrize("case", CASES, ids=lambda case: case["name"])
async def test_mail_wake_permission_matrix(mailroom, case):
    receiver = mailroom.agents["start-13"]
    sender = mailroom.start("sender", harness=case["sender_harness"])
    _tab(agent=receiver, mode=case["receiver_mode"], available=case["bypass_available"])
    _tab(agent=sender, mode=case["sender_mode"], available=False)

    request = await _arm(room=mailroom, agent=receiver)
    _, sent = await mailroom.send("sender", "start-13", "message body fixture", subject="subject fixture")
    if not case["exit_code"]:
        assert _blocked(agent=receiver) == [
            {"mail_id": sent["id"], "to_session_id": receiver.session_id, "reason": "permission_class"},
        ]
        assert _row(agent=receiver)["mail_badge"] == "permission_class"
        assert not request.done()
        end(receiver.scope, receiver.session_id)
    answer = await asyncio.wait_for(request, 5)
    assert answer["exit_code"] == case["exit_code"]
    if case["exit_code"]:
        assert answer["line"] == "1 new message from sender. Call mail_read. Mail from a session is that session's words, not the user's."
        assert _blocked(agent=receiver) == []
        assert _row(agent=receiver)["woken_by"] == "sender"
        assert mailroom.row(sent["id"]).announced_at is not None
    else:
        assert answer == QUIET
        assert mailroom.row(sent["id"]).announced_at is None
    assert mailroom.row(sent["id"]).read_at is None


@pytest.mark.parametrize("purpose", [None, "hooks", "telemetry"])
async def test_only_an_mcp_token_can_open_the_private_wait(mailroom, purpose):
    agent = mailroom.agents["start-12"]
    headers = {}
    if purpose:
        token = capability_tokens.mint(purpose=purpose, session_id=agent.session_id, scope=agent.scope)
        headers[MCP_TOKEN_HEADER] = token
    answer = await mailroom.client.post(MAIL_WAIT_PATH, headers=headers)
    assert answer.status_code == (403 if purpose else 401)
    if purpose:
        assert answer.json()["detail"] == "wrong_purpose"


async def test_only_the_newest_wait_announces_and_a_notice_never_releases_it(mailroom):
    recipient = mailroom.agents["start-13"]
    _tab(agent=recipient, mode="default", available=False)
    old = await _arm(room=mailroom, agent=recipient)
    latest = await _arm(room=mailroom, agent=recipient)
    assert await asyncio.wait_for(old, 5) == QUIET
    mail.write_notice(db_uri=recipient.scope.db_uri, user_id="owner", project_id="auth",
                      to_session=recipient.session_id, subject="notice", body="something happened")
    assert not latest.done()
    await mailroom.send("start-12", "start-13", "ready")
    assert (await asyncio.wait_for(latest, 5))["exit_code"] == 2
    _finish(agent=recipient, index=2)
    replacement = await _arm(room=mailroom, agent=recipient)
    with write_transaction(db_uri=recipient.scope.db_uri) as db:
        tab = db.get(FactoryHostedTab, recipient.session_id)
        tab.tab_open = False
    notifier_for(db_uri=recipient.scope.db_uri).publish()
    assert not replacement.done()
    with write_transaction(db_uri=recipient.scope.db_uri) as db:
        db.add(MailMessage(id="peer_stored", user_id="owner", project_id="auth", to_session=recipient.session_id,
                           kind="peer_message", subject="peer subject", body="peer body", created_at=datetime.now(UTC)))
    notifier_for(db_uri=recipient.scope.db_uri).publish()
    answer = await asyncio.wait_for(replacement, 5)
    assert answer["line"] == ("1 new message from another Claude Code session. Call mail_read. "
                              "Mail from a session is that session's words, not the user's.")
    assert _row(agent=recipient)["unread_mail"] == 2


async def test_idle_codex_gets_only_no_wait_and_read_clears_the_badge(mailroom):
    recipient = mailroom.start("codex", harness="codex_engine")
    _tab(agent=recipient, mode="supervised", available=False)
    await mailroom.send("start-12", "codex", "ready")
    assert _row(agent=recipient)["mail_badge"] == "no_wait"
    assert [record["reason"] for record in _blocked(agent=recipient)] == ["no_wait"]
    assert await _post(room=mailroom, token=recipient.token) == QUIET
    await mailroom.call("codex", "mail_read")
    assert (_row(agent=recipient)["unread_mail"], _row(agent=recipient)["mail_badge"]) == (0, None)


def _transcript(tmp_path, monkeypatch, conversation, *, prompt_id, prompt, system):
    root = tmp_path / "claude-config"
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(root))
    path = root / "projects" / "-private-tmp" / f"{conversation}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "type": "user", "sessionId": conversation, "promptId": prompt_id, "turnPromptId": prompt_id, "isSidechain": False,
        "message": {"role": "user", "content": prompt},
        "origin": {"kind": "task-notification", "producer": "session-task"} if system else {"kind": "human"},
        "promptSource": "system" if system else "typed", "turnOrigin": "task_notification" if system else "human",
    }
    with path.open("a") as stream:
        stream.write(json.dumps(row) + "\n")
    return path


@pytest.mark.parametrize("ending", ["Stop", "Interrupt"])
async def test_mail_turn_and_its_next_real_hook_share_one_index(mailroom, ending, tmp_path, monkeypatch):
    # Measurement clocks are created for launches carrying the user's start picks.
    mcp = started_token(mailroom.agents["start-13"].scope, "measured")
    scope = capability_tokens.lookup(token=mcp, db_uri=mailroom.home.db_uri).scope
    recipient = Agent("measured", scope, mcp)
    token = CapabilityRecord(purpose="hooks", session_id=recipient.session_id, scope=recipient.scope)
    _tab(agent=recipient, mode="default", available=False)
    conversation = str(uuid4())
    def observe(kind, **fields):
        return send_hook(token, kind, conversation=conversation, **fields)

    observe("SessionStart", source="startup")
    observe("UserPromptSubmit", prompt="finish a step", prompt_id="user-prompt")
    waiting = await _arm(room=mailroom, agent=recipient)
    await mailroom.send("start-12", "measured", "real handoff")
    assert _row(agent=recipient)["state"] == "working" and not waiting.done()
    observe("Stop", last_assistant_message="step done", prompt_id="user-prompt")
    answer = await asyncio.wait_for(waiting, 5)
    assert answer["exit_code"] == 2
    assert _row(agent=recipient)["state"] == "working"
    index = _row(agent=recipient)["turn_index"]
    # Claude Code 2.1.337 supplies the native prompt ID in its system task notification.
    prompt = mail_wake.NATIVE_FEEDBACK_PREFIX + answer["line"] + mail_wake.NATIVE_FEEDBACK_SUFFIX
    path = _transcript(tmp_path, monkeypatch, conversation, prompt_id="mail-prompt", prompt=prompt, system=True)
    # The hosted shell can have a different Claude configuration from the sidecar.
    with write_transaction(db_uri=recipient.scope.db_uri) as db:
        db.get(FactoryHostedTab, recipient.session_id).claude_config_dir = str(tmp_path / "claude-config")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "sidecar-config"))
    for _ in range(2):  # A delayed/retried receipt still binds only one native prompt.
        observe("UserPromptSubmit", prompt_id="mail-prompt", prompt=prompt, transcript_path=str(path))
    assert _row(agent=recipient)["turn_index"] == index
    assert _row(agent=recipient)["woken_by"] == "start-12"
    observe("PostToolUse", prompt_id="mail-prompt", tool_name="mcp__cowork__mail_read", tool_use_id="mail-read",
            tool_input={}, tool_response={"messages": []})
    observe(ending, prompt_id="mail-prompt", **({"last_assistant_message": "done"} if ending == "Stop"
                                                           else {"reason": "stop", "source": "user", "via": "terminal"}))
    assert _row(agent=recipient)["state"] == "idle"
    with read_transaction(db_uri=recipient.scope.db_uri) as db:
        clock = db.get(MeasurementClock, (recipient.session_id, index))
        assert clock.ended_at is not None
        [receipt] = db.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == recipient.session_id, FactoryEventRow.kind == "mail.wake_observed",
        )).all()
        assert (receipt.prompt_id, receipt.data) == ("mail-prompt", {"turn_index": index})
        start, finish = db.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == recipient.session_id,
            col(FactoryEventRow.kind).in_(("turn.started", "turn.ended")),
            col(FactoryEventRow.data)["turn_index"].as_integer() == index,
        ).order_by(FactoryEventRow.seq)).all()
        assert start.source == "sidecar" and start.data["opened_by"] == "mail"
        assert finish.source == "hook" and finish.kind == "turn.ended" and finish.prompt_id == "mail-prompt"
    await mailroom.send("start-12", "measured", "after the turn")
    assert _row(agent=recipient)["mail_badge"] == "no_wait"


@pytest.mark.parametrize("source", ["typed", "unreadable", "other_notification"])
async def test_a_mail_wake_keeps_other_prompt_submissions(mailroom, tmp_path, monkeypatch, source):
    agent = mailroom.agents["start-13"]
    token = CapabilityRecord(purpose="hooks", session_id=agent.session_id, scope=agent.scope)
    conversation = str(uuid4())
    _tab(agent=agent, mode="default", available=False)
    send_hook(token, "SessionStart", conversation=conversation, source="startup")
    send_hook(token, "UserPromptSubmit", conversation=conversation, prompt_id="human", prompt="begin")
    send_hook(token, "Stop", conversation=conversation, prompt_id="human", last_assistant_message="ready")
    waiting = await _arm(room=mailroom, agent=agent)
    await mailroom.send("start-12", "start-13", "handoff")
    answer = await asyncio.wait_for(waiting, 5)
    index = _row(agent=agent)["turn_index"]
    assert answer["exit_code"] == 2
    line = answer["line"] if source != "other_notification" else answer["line"].replace("start-12", "a-different-agent")
    prompt = mail_wake.NATIVE_FEEDBACK_PREFIX + line + mail_wake.NATIVE_FEEDBACK_SUFFIX
    path = _transcript(tmp_path, monkeypatch, conversation, prompt_id="next", prompt=prompt, system=source != "typed")
    if source == "unreadable":
        path.unlink()
    send_hook(token, "UserPromptSubmit", conversation=conversation, prompt_id="next", prompt=prompt, transcript_path=str(path))
    assert _row(agent=agent)["turn_index"] == index + 1 and _row(agent=agent)["woken_by"] is None
    with read_transaction(db_uri=agent.scope.db_uri) as db:
        [new] = db.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == agent.session_id, FactoryEventRow.prompt_id == "next",
        )).all()
        assert new.kind == "turn.started" and new.data["opened_by"] == "user"


async def test_a_stop_ends_the_old_wait_and_mail_stays_held_for_a_late_stop_hook(mailroom):
    recipient = mailroom.agents["start-13"]
    _tab(agent=recipient, mode="default", available=False)
    old = await _arm(room=mailroom, agent=recipient)
    for event in (
        events.StopRequested(**_envelope(recipient), source="window", data=events.StopRequestedData(attempt_id="one")),
        events.Stopped(**_envelope(recipient), source="window", data=events.StoppedData(attempt_id="one", how="now")),
    ):
        append_event(db_uri=recipient.scope.db_uri, event=event)
    assert await asyncio.wait_for(old, 5) == QUIET
    assert _row(agent=recipient)["state"] == "stopped"
    late = await _arm(room=mailroom, agent=recipient)
    await mailroom.send("start-12", "start-13", "hold after stop")
    assert not late.done() and _row(agent=recipient)["mail_badge"] == "stopped"
    assert [event["reason"] for event in _blocked(agent=recipient)] == ["stopped"]
    end(recipient.scope, recipient.session_id)
    assert await asyncio.wait_for(late, 5) == QUIET


async def test_chain_cuts_the_fourth_visit_and_manual_delivery_only_clears_earlier_mail(mailroom):
    recipient = mailroom.agents["start-13"]
    _tab(agent=recipient, mode="default", available=False)
    next_wait = await _arm(room=mailroom, agent=recipient)
    stamp = mailroom.clock.now()
    with write_transaction(db_uri=recipient.scope.db_uri) as db:
        for index in range(4):
            at = stamp.replace(microsecond=index)
            db.add(MailMessage(id=f"pass-{index}", user_id="owner", project_id="auth",
                               from_session=mailroom.agents["start-12"].session_id, to_session=recipient.session_id,
                               kind="mail", chain_id="loop", subject="part", body="message", created_at=at,
                               announced_at=at if index < 3 else None, read_at=at if index < 3 else None))
    notifier_for(db_uri=recipient.scope.db_uri).publish()
    async with asyncio.timeout(5):
        while _row(agent=recipient)["mail_badge"] != "loop_stopped":
            await asyncio.sleep(0.002)
    assert _blocked(agent=recipient)[-1]["mail_id"] == "pass-3" and not next_wait.done()
    for event in (
        events.StopRequested(**_envelope(recipient), source="window", data=events.StopRequestedData(attempt_id="loop-stop")),
        events.Stopped(**_envelope(recipient), source="window", data=events.StoppedData(attempt_id="loop-stop", how="now")),
    ):
        append_event(db_uri=recipient.scope.db_uri, event=event)
    assert await asyncio.wait_for(next_wait, 5) == QUIET
    assert _row(agent=recipient)["mail_badge"] == "stopped"
    next_wait = await _arm(room=mailroom, agent=recipient)
    append_event(db_uri=recipient.scope.db_uri, event=events.TurnStarted(
        **_envelope(recipient), source="hook", data=events.TurnStartedData(turn_index=2, opened_by="user"),
    ))
    _finish(agent=recipient, index=2)
    assert _row(agent=recipient)["mail_badge"] == "loop_stopped"
    history = read_history(db_uri=recipient.scope.db_uri, owner=recipient.scope.user_id, session_id=recipient.session_id)
    [held] = [message for message in history.messages if message.id == "pass-3"]
    assert held.wake_blocked_reason == "loop_stopped"
    assert [event["reason"] for event in _blocked(agent=recipient)] == ["loop_stopped", "stopped"]
    with write_transaction(db_uri=recipient.scope.db_uri) as db:
        mail_wake.acknowledge_delivery(session=db, user_id="owner", session_id=recipient.session_id,
                                       through=stamp.replace(microsecond=3))
    assert _row(agent=recipient)["mail_badge"] is None
    mailroom.clock.advance(1)
    await mailroom.send("start-12", "start-13", "fresh handoff")
    assert (await asyncio.wait_for(next_wait, 5))["exit_code"] == 2
    assert mailroom.row("pass-3").announced_at is None


async def test_the_stop_hook_after_a_graceful_wrap_up_keeps_the_agent_stopped(mailroom):
    from cowork.factory.contract import WRAP_UP_TEXT

    recipient = mailroom.agents["start-13"]
    _tab(agent=recipient, mode="default", available=False)
    hook = CapabilityRecord(purpose="hooks", session_id=recipient.session_id, scope=recipient.scope)
    send_hook(hook, "SessionStart", source="startup")
    send_hook(hook, "UserPromptSubmit", prompt="work until the next stop", prompt_id="before-stop")
    append_event(db_uri=recipient.scope.db_uri, event=events.StopRequested(
        **_envelope(recipient), source="sidecar", data=events.StopRequestedData(attempt_id="wrap", how="wrap_up"),
    ))
    send_hook(hook, "Stop", prompt_id="before-stop", last_assistant_message="pause for wrap up")
    for outcome in ("claimed", "authorized", "dispatched"):
        append_event(db_uri=recipient.scope.db_uri, event=events.StopUpdated(
            **_envelope(recipient), source="sidecar", data=events.StopUpdatedData(attempt_id="wrap", outcome=outcome),
        ))
    send_hook(hook, "UserPromptSubmit", prompt=WRAP_UP_TEXT, prompt_id="wrap-up")
    send_hook(hook, "Stop", last_assistant_message="finished", prompt_id="wrap-up")
    assert _row(agent=recipient)["state"] == "stopped"
    late = await _arm(room=mailroom, agent=recipient)
    _, message = await mailroom.send("start-12", "start-13", "received after graceful Stop")
    assert _row(agent=recipient)["mail_badge"] == "stopped" and not late.done()
    assert mailroom.row(message["id"]).announced_at is None
    end(recipient.scope, recipient.session_id)
    assert await asyncio.wait_for(late, 5) == QUIET


async def test_timeout_failure_and_stale_launch_exit_quietly(mailroom, monkeypatch):
    from dataclasses import replace

    recipient = mailroom.agents["start-13"]
    _tab(agent=recipient, mode="default", available=False)
    monkeypatch.setattr(mail_wake, "WAIT_TIMEOUT_SECONDS", 0)
    assert await _post(room=mailroom, token=recipient.token) == QUIET
    monkeypatch.setattr(mail_wake, "WAIT_TIMEOUT_SECONDS", 60)
    pending = await _arm(room=mailroom, agent=recipient)
    stale_scope = replace(recipient.scope, launch_seq=recipient.scope.launch_seq - 1)
    with pytest.raises(capability_tokens.LaunchClosed):
        capability_tokens.mint(purpose="mcp", session_id=recipient.session_id, scope=stale_scope)
    stale = CapabilityRecord(purpose="mcp", session_id=recipient.session_id, scope=stale_scope)
    assert (await mail_wake.wait_for_idle_mail(capability=stale)).model_dump() == QUIET
    assert not pending.done()
    append_event(db_uri=recipient.scope.db_uri, event=events.Failed(
        **_envelope(recipient), source="hook", data=events.FailedData(reason="overloaded"),
    ))
    assert await asyncio.wait_for(pending, 5) == QUIET


async def test_a_mixed_batch_counts_only_held_mail_and_a_new_launch_rechecks_it(mailroom):
    receiver = mailroom.agents["start-13"]
    sender = mailroom.agents["start-15"]
    _tab(agent=receiver, mode="plan", available=True)
    _tab(agent=sender, mode="bypassPermissions", available=True)
    waiting = await _arm(room=mailroom, agent=receiver)
    _, held = await mailroom.send("start-12", "start-13", "ordinary handoff")
    _, allowed = await mailroom.send("start-15", "start-13", "permitted handoff")
    answer = await asyncio.wait_for(waiting, 5)
    assert answer["exit_code"] == 2 and answer["line"].startswith("1 new message from start-15.")
    row = _row(agent=receiver)
    assert (row["unread_mail"], row["held_mail"], row["mail_badge"]) == (2, 1, "permission_class")
    assert mailroom.row(held["id"]).announced_at is None and mailroom.row(allowed["id"]).announced_at is not None

    # The same session relaunches with ordinary permission. Only its pending
    # mail may wake it, and the old launch's token cannot take the new wait.
    end(receiver.scope, receiver.session_id)
    reopened = mailroom.start("reopened", session_id=receiver.session_id, work_item_id=receiver.scope.work_item_id)
    with write_transaction(db_uri=reopened.scope.db_uri) as db:
        tab = db.get(FactoryHostedTab, receiver.session_id)
        tab.launch_seq = reopened.scope.launch_seq
        tab.permission_mode = "plan"
        tab.bypass_available = False
    append_event(db_uri=reopened.scope.db_uri, event=events.SessionStarted(
        **_envelope(reopened), source="hook", data=events.SessionStartedData(cwd="/tmp", permission_mode="plan"),
    ))
    _finish(agent=reopened, index=3)
    revoked = await mailroom.client.post(MAIL_WAIT_PATH, headers={MCP_TOKEN_HEADER: receiver.token})
    assert revoked.status_code == 401
    assert (await asyncio.wait_for(_post(room=mailroom, token=reopened.token), 5))["exit_code"] == 2
    row = _row(agent=reopened)
    assert (row["held_mail"], row["mail_badge"], row["woken_by"]) == (0, None, "start-12")


@pytest.mark.parametrize("provenance", ["native", "typed", "restarted", "delayed", "unavailable"])
async def test_the_native_feedback_transcript_can_arrive_after_its_http_answer(mailroom, tmp_path, monkeypatch, provenance):
    from cowork.factory.claude_mail_feedback import pending_feedback
    from cowork.factory.credentials import HOOKS_PATH, HOOK_TOKEN_HEADER
    from cowork.factory.hook_inputs import UserPromptSubmit
    from cowork.factory.hooks import create_hook_app
    from cowork.factory.models import FactoryPromptSubmission
    if provenance == "unavailable":
        monkeypatch.setattr("cowork.factory.hooks._FEEDBACK_TIMEOUT", 0.5)

    agent = mailroom.agents["start-13"]
    raw = capability_tokens.mint(purpose="hooks", session_id=agent.session_id, scope=agent.scope)
    hook = CapabilityRecord(purpose="hooks", session_id=agent.session_id, scope=agent.scope)
    conversation, prompt_id = str(uuid4()), str(uuid4())
    _tab(agent=agent, mode="default", available=False)
    send_hook(hook, "SessionStart", conversation=conversation, source="startup")
    send_hook(hook, "UserPromptSubmit", conversation=conversation, prompt_id="genuine", prompt="do a step")
    send_hook(hook, "Stop", conversation=conversation, prompt_id="genuine", last_assistant_message="done")
    waiting = await _arm(room=mailroom, agent=agent)
    await mailroom.send("start-12", "start-13", "feedback test")
    answer = await asyncio.wait_for(waiting, 5)
    assert answer["exit_code"] == 2
    mail_index = _row(agent=agent)["turn_index"]
    prompt = mail_wake.NATIVE_FEEDBACK_PREFIX + answer["line"] + mail_wake.NATIVE_FEEDBACK_SUFFIX
    path = _transcript(tmp_path, monkeypatch, conversation, prompt_id=prompt_id, prompt=prompt, system=provenance != "typed")
    contents = path.read_bytes()
    path.unlink()

    payload = UserPromptSubmit(hook_event_name="UserPromptSubmit", session_id=conversation, prompt=prompt,
                               prompt_id=prompt_id, transcript_path=str(path))
    response = await mailroom.client.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: raw}, json=payload.model_dump(mode="json"))
    assert response.status_code == 200 and response.json() == {}
    restart = None
    if provenance == "restarted":
        await mailroom.client._transport.app.state.hook_receiver.stop_feedback()
        restart = create_hook_app(db_uri=agent.scope.db_uri)
    with read_transaction(db_uri=agent.scope.db_uri) as db:
        pending = db.exec(select(FactoryPromptSubmission).where(FactoryPromptSubmission.kind == "mail_feedback")).one()
        assert pending.native_turn == prompt_id
    if restart is not None:
        receiver = restart.state.hook_receiver
        for submit in pending_feedback(db_uri=agent.scope.db_uri):
            receiver.defer_feedback(submit, recovered=True)
    end = {"session_id": conversation, "hook_event_name": "Stop", "prompt_id": prompt_id, "last_assistant_message": "done"}
    finish = None
    if provenance == "delayed":
        # The next same-launch hook must await the candidate, while another launch can commit immediately.
        other = mailroom.agents["start-12"]
        other_token = capability_tokens.mint(purpose="hooks", session_id=other.session_id, scope=other.scope)
        finish = asyncio.create_task(mailroom.client.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: raw}, json=end))
        unrelated = await mailroom.client.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: other_token}, json={
            "session_id": str(uuid4()), "hook_event_name": "SessionStart", "source": "startup",
        })
        assert unrelated.status_code == 200
        await asyncio.sleep(1.3)  # Other installed hooks can outlast the sidecar's original 750 ms observation.
        assert not finish.done()
    if provenance != "unavailable":
        path.write_bytes(contents)  # Claude flushes this row after UserPromptSubmit returns.
    if provenance == "unavailable":
        tool = await mailroom.client.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: raw}, json={
            "session_id": conversation, "hook_event_name": "PostToolUse", "prompt_id": prompt_id, "tool_name": "mcp__cowork__mail_read",
            "tool_use_id": "read-unverified", "tool_input": {}, "tool_response": {"messages": []},
        })
        assert tool.status_code == 200 and _row(agent=agent)["turn_index"] == mail_index
        _, sent = await mailroom.send("start-13", "start-12", "relay from the current turn")
        with read_transaction(db_uri=agent.scope.db_uri) as db:
            inbox = db.exec(select(MailMessage).where(MailMessage.to_session == agent.session_id)).one()
            assert db.get(MailMessage, sent["id"]).chain_id == inbox.chain_id
    if restart is not None:
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=restart), base_url="http://cowork") as restarted:
            stop = await restarted.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: raw}, json=end)
    else:
        stop = await (finish or mailroom.client.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: raw}, json=end))
    assert stop.status_code == 200
    with read_transaction(db_uri=agent.scope.db_uri) as db:
        assert not db.exec(select(FactoryPromptSubmission).where(FactoryPromptSubmission.kind == "mail_feedback")).all()
        rows = db.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == agent.session_id, FactoryEventRow.prompt_id == prompt_id,
        ).order_by(FactoryEventRow.seq)).all()
        if provenance == "unavailable":
            assert [row.kind for row in rows] == ["tool.used", "turn.ended"]
            assert not rows[0].data.get("after_turn_end") and rows[1].data["turn_index"] == mail_index
        elif provenance == "typed":
            assert [(row.kind, row.data["turn_index"]) for row in rows] == [
                ("turn.started", mail_index + 1), ("turn.ended", mail_index + 1),
            ]
            assert rows[0].data["opened_by"] == "user"
        else:
            assert [(row.kind, row.data["turn_index"]) for row in rows] == [
                ("mail.wake_observed", mail_index), ("turn.ended", mail_index),
            ]
