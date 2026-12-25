"""Replay a hosted Claude tab's hooks over the production Unix listener and read its committed rows."""

import asyncio
import gc
import hashlib
import json
import os
import sqlite3
import sys
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from time import perf_counter
from uuid import uuid4

import pytest

from cowork.factory import events
from cowork.factory.contract import (
    HOSTED_TAB_EXIT_PATH, HOSTED_TAB_PATH, HOSTED_TAB_VISIBILITY_PATH, LAUNCH_SEQ_HEADER, STOP_NOW_PATH, STOP_OBSERVATION_PATH,
)
from cowork.factory.credentials import HOOKS_PATH, HOOK_TOKEN_HEADER
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.records import launch_pick
from tests.factory.test_factory_hooks_transport import BEARER, HASHES, SESSION, sidecar  # noqa: F401
from tests.factory.test_launch_go import DESKTOP

pytestmark = pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="Unix desktop socket")
CONVERSATION = "88db0200-6383-4954-a8d2-23dd4d6b2bf4"


def payload(kind, *, conversation=CONVERSATION, **fields):
    return {"hook_event_name": kind, "session_id": conversation, "cwd": "/test/project", **fields}


def tool(*, call, name="Read", result="done", **fields):
    return payload("PostToolUse", tool_name=name, tool_use_id=call, tool_input=fields, tool_response=result)


def launch(*, home, session_id, mode):
    return append_event(db_uri=home.db_uri, event=events.SessionLaunching(
        user_id="owner", project_id="project", work_item_id="item", session_id=session_id,
        harness="claude_code", source="launcher", data=events.SessionLaunchingData(
            name="Socket replay", mode="manual", flow_agent="build", launch_mode=mode,
        ),
    )).row.seq


async def register(*, server, session_id=SESSION):
    response = await server.api.put(f"/api/v1/factory/sessions/{session_id}/tokens", headers=BEARER, json=HASHES)
    assert response.status_code == 204, response.text


async def post(*, server, hook):
    response = await server.hooks.post(HOOKS_PATH, json=hook)
    assert (response.status_code, response.json()) == (200, {}), response.text


def rows(*, home, session_id=SESSION):
    return [(kind, conversation, home.stored_json(data)) for kind, conversation, data in home.rows(
        sql="SELECT kind, harness_session_id, data FROM factory_events WHERE session_id=? AND kind!='session.launching' ORDER BY seq",
        parameters=(session_id,),
    )]


def last_receipt(*, home, session_id=SESSION):
    [(receipt,)] = home.rows(sql="SELECT last_received_at FROM factory_claude_hook_state WHERE session_id=?", parameters=(session_id,))
    return receipt


def assert_recorded_reads(home, reads_per_turn):
    turn_counts = home.rows(sql="""
        SELECT t.turn_index, CAST(t.tool_calls ->> 'Read' AS INTEGER), t.tool_failures, r.complete
        FROM factory_turn_rollups t JOIN factory_turn_records r USING (session_id, turn_index)
        WHERE t.session_id=? ORDER BY t.turn_index
    """, parameters=(SESSION,))
    assert turn_counts == [(index, count, 0, True) for index, count in enumerate(reads_per_turn, start=1)]
    run_counts = home.rows(sql="""
        SELECT turns, CAST(tool_calls ->> 'Read' AS INTEGER), tool_failures FROM factory_run_rollups WHERE session_id=?
    """, parameters=(SESSION,))
    assert run_counts == [(len(reads_per_turn), sum(reads_per_turn), 0)]


async def test_order_identity_receipts_privacy_and_turn_end_on_the_production_socket(sidecar, factory_home):
    output = "Authorization: Bearer sk-test-123\n" + "界" * 3500
    answer = "Green🟢"
    async with sidecar() as server:
        await register(server=server)
        await post(server=server, hook=payload("SessionStart", source="startup"))
        await post(server=server, hook=payload("UserPromptSubmit", prompt="Read two files"))
        first = tool(call="tool-1", result=output, path="first.txt")
        await post(server=server, hook=first)
        before_retry = last_receipt(home=factory_home)
        await post(server=server, hook=first)
        assert last_receipt(home=factory_home) > before_retry
        await post(server=server, hook=tool(call="tool-2", name="AskUserQuestion", answers={"First?": answer},
                                           result={"answers": {"First?": answer}, "note": answer}))
        before_stop = rows(home=factory_home)
        assert [kind for kind, _, _ in before_stop] == ["session.started", "turn.started", "tool.used", "tool.used"]
        await post(server=server, hook=payload("Stop", last_assistant_message="done", background_tasks=[
            {"type": "shell"}, {"type": "subagent"},
        ]))
        mapped = rows(home=factory_home)
        assert [kind for kind, _, _ in mapped] == [kind for kind, _, _ in before_stop] + ["turn.ended"]
        assert all(conversation == CONVERSATION for _, conversation, _ in mapped)
        assert mapped[-1][2]["background_tasks"]["count"] == 2
        assert mapped[-1][2]["turn_index"] == mapped[1][2]["turn_index"]
        stored_output = mapped[2][2]["output"]
        assert stored_output.startswith("Authorization: Bearer [redacted]\n")
        assert stored_output.endswith("界") and 8190 <= len(stored_output.encode()) <= 8192
        assert mapped[3][2]["input"] == json.loads(mapped[3][2]["output"]) == {"answer_chars": [6]}
        assert answer not in json.dumps(mapped, ensure_ascii=False)
        await post(server=server, hook=payload(
            "PostToolUseFailure", tool_name="mcp__cowork__ask_user", tool_use_id="tool-3",
            tool_input={"answer": answer}, error=f"Request failed after accepting '{answer}'",
        ))
        failed_tool = rows(home=factory_home)[-1][2]
        assert not failed_tool["success"] and answer not in json.dumps(failed_tool, ensure_ascii=False)
        assert failed_tool["input"] == json.loads(failed_tool["output"]) == {"answer_chars": [6]}


async def test_a_tool_output_the_mapping_cuts_is_marked_through_the_adapter(sidecar, factory_home):
    """The mapping keeps 100 of 150 file names, whose JSON the append then stores whole, so only the
    mapping's cut can mark it."""
    names = [f"file-{index}.txt" for index in range(150)]
    async with sidecar() as server:
        await register(server=server)
        await post(server=server, hook=payload("SessionStart", source="startup"))
        await post(server=server, hook=payload("UserPromptSubmit", prompt="List the files"))
        await post(server=server, hook=tool(call="listed", name="Glob", result={"filenames": names}, pattern="*.txt"))
        await post(server=server, hook=tool(call="short", name="Glob", result={"filenames": names[:3]}, pattern="*.md"))
    marks = [(tool_use_id, factory_home.stored_json(fields)) for tool_use_id, fields in factory_home.rows(sql="""
        SELECT data ->> 'tool_use_id', partial_fields FROM factory_events
        WHERE session_id=? AND kind='tool.used' ORDER BY seq
    """, parameters=(SESSION,))]
    assert marks == [("listed", ["output"]), ("short", [])]
    listed = next(data for kind, _, data in rows(home=factory_home) if kind == "tool.used")
    assert json.loads(listed["output"]) == {"filenames": names[:100]}


async def test_large_tool_inputs_leave_room_for_the_redacted_output(sidecar, factory_home):
    tool_input = {f"section_{index}": "example " * 1024 for index in range(20)}
    async with sidecar() as server:
        await register(server=server)
        await post(server=server, hook=payload("SessionStart", source="startup"))
        await post(server=server, hook=payload("UserPromptSubmit", prompt="Summarize the sample"))
        for call, result in (
            ("short", "Indexed ✓"),
            ("structured", {"details": [{"credentials": ["sample"]}, {"credential": {"label": "example"}}], "status": "ok"}),
            ("long", "界" * 3000),
        ):
            await post(server=server, hook=tool(call=call, result=result, **tool_input))
    outputs = {data["tool_use_id"]: data["output"] for kind, _, data in rows(home=factory_home) if kind == "tool.used"}
    assert outputs["short"] == "Indexed ✓"
    assert json.loads(outputs["structured"]) == {
        "details": [{"credentials": "[redacted]"}, {"credential": "[redacted]"}], "status": "ok",
    }
    assert outputs["long"] == "界" * (8192 // len("界".encode()))


async def test_conversation_boundaries_and_duplicate_tool_survive_reopening_listener(sidecar, factory_home):
    other = str(uuid4())
    first_tool = tool(call="tool-across-restart", result="done")
    async with sidecar() as server:
        await register(server=server)
        for hook in (payload("SessionStart", source="startup"), payload("UserPromptSubmit", prompt="read"),
                     first_tool, payload("SessionEnd", reason="clear")):
            await post(server=server, hook=hook)
    async with sidecar() as server:
        await register(server=server)
        before = last_receipt(home=factory_home)
        await post(server=server, hook=first_tool)
        assert last_receipt(home=factory_home) > before
        for hook in (
            payload("SessionStart", source="clear", conversation=other),
            payload("PreCompact", trigger="manual", conversation=other),
            payload("SessionStart", source="compact", conversation=other),
            payload("UserPromptSubmit", prompt="continue", conversation=other),
        ):
            await post(server=server, hook=hook)
        latest = last_receipt(home=factory_home)
        await post(server=server, hook=payload("PostModelSwitch", conversation=other, source="resume", from_model="a", to_model="b"))
        assert last_receipt(home=factory_home) > latest
    mapped = rows(home=factory_home)
    assert [kind for kind, _, _ in mapped] == [
        "session.started", "turn.started", "tool.used", "conversation.ended", "conversation.started", "compacted", "turn.started",
    ]
    assert mapped[3][1:] == (CONVERSATION, {"reason": "clear"})
    assert mapped[4][1:] == (other, {"opened_by": "clear", "previous_harness_session_id": CONVERSATION})
    assert mapped[-1][2]["turn_index"] == mapped[1][2]["turn_index"] + 1


@pytest.mark.parametrize(("mode", "kind"), [("own_login", "limit.reached"), ("mindshub", "failed")])
async def test_rate_limit_uses_the_sidecars_launch_mode(sidecar, factory_home, mode, kind):
    session_id = str(uuid4())
    launch(home=factory_home, session_id=session_id, mode=mode)
    async with sidecar() as server:
        await register(server=server, session_id=session_id)
        await post(server=server, hook=payload("SessionStart", source="startup"))
        await post(server=server, hook=payload("StopFailure", error="rate_limit"))
    observed = rows(home=factory_home, session_id=session_id)
    assert [name for name, _, _ in observed] == ["session.started", kind]
    assert observed[-1][2]["session_state_transition"] == ("failed" if kind == "failed" else None)


async def test_notifications_subagents_model_changes_and_failures_over_the_private_socket(sidecar, factory_home):
    notifications = {
        "quota_auto_resume_fired": ("limit.resumed", {}),
        "quota_auto_resume_disabled": ("limit.resume_needed", {"notification_type": "quota_auto_resume_disabled"}),
        "quota_auto_resume_stale": ("limit.resume_needed", {"notification_type": "quota_auto_resume_stale"}),
        "idle_prompt": ("waiting.user", {"marked_new": True}),
        "permission_prompt": None,
    }
    cases = [(payload("Notification", notification_type=name, message="private detail"), expected)
             for name, expected in notifications.items()]
    agent = {"agent_id": "child", "agent_type": "Explore"}
    models = {"from_model": "sonnet", "to_model": "opus"}
    cases.extend([
        (payload("SubagentStart", **agent), ("subagent.started", agent)),
        (payload("SubagentStop", **agent), None),
        (payload("PostModelSwitch", source="command", **models), ("model.changed", {**models, "by": "tab"})),
        (payload("PostModelSwitch", source="picker", **models), ("model.changed", {**models, "by": "tab"})),
        (payload("PostModelSwitch", source="auto", **models), None),
        (payload("PostModelSwitch", source="sdk", **models), None),
        (payload("Elicitation", mcp_server_name="reader", message="private detail"), None),
        (payload("StopFailure", error="api_error", error_details="private detail"),
         ("failed", {"reason": "api_error", "status_code": None, "exit_code": None, "session_state_transition": "failed"})),
    ])
    async with sidecar() as server:
        await register(server=server)
        await post(server=server, hook=payload("SessionStart", source="startup"))
        expected_rows = rows(home=factory_home)
        for hook, expected in cases:
            previous = last_receipt(home=factory_home)
            await post(server=server, hook=hook)
            assert last_receipt(home=factory_home) > previous
            if expected is not None:
                kind, data = expected
                expected_rows.append((kind, CONVERSATION, data))
            observations = rows(home=factory_home)
            assert [row for row in observations if not row[0].startswith("ask.")] == expected_rows, hook["hook_event_name"]
        assert [kind for kind, _, _ in observations if kind.startswith("ask.")] == [
            "ask.opened", "ask.opened", "ask.answered", "ask.answered",
        ]


@pytest.mark.parametrize("exit_first", [True, False])
@pytest.mark.parametrize("quitting", [True, False])
async def test_hidden_tab_process_exit_and_app_quit_in_either_arrival_order(sidecar, factory_home, quitting, exit_first):
    session_id = str(uuid4())
    launch_seq = launch(home=factory_home, session_id=session_id, mode="own_login")
    headers = {**DESKTOP, LAUNCH_SEQ_HEADER: str(launch_seq)}
    async with sidecar() as server:
        await register(server=server, session_id=session_id)
        spawn = await server.api.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=headers, json={
            "harness_session_id": CONVERSATION, "pid": 42, "cwd": "/test/project", "worktree": None,
            "extra_dirs": [], "resume_effort": None, "permission_pick": None, "cowork_tools": "flags",
        })
        assert spawn.status_code == 204, spawn.text
        await post(server=server, hook=payload("SessionStart", source="startup"))
        await post(server=server, hook=payload("UserPromptSubmit", prompt="one turn"))
        before = rows(home=factory_home, session_id=session_id)
        hide = await server.api.put(HOSTED_TAB_VISIBILITY_PATH.format(session_id=session_id), headers=headers, json={"tab_open": False})
        assert hide.status_code == 204 and rows(home=factory_home, session_id=session_id) == before
        end = payload("SessionEnd", reason="prompt_input_exit")
        if not exit_first:
            await post(server=server, hook=end)
            assert rows(home=factory_home, session_id=session_id) == before
        exited = await server.api.post(HOSTED_TAB_EXIT_PATH.format(session_id=session_id), headers=headers, json={
            "quitting": quitting, "exit_code": 0, "pid": 42,
        })
        assert exited.status_code == 204, exited.text
        if exit_first:
            await post(server=server, hook=end)
        observed = rows(home=factory_home, session_id=session_id)
        endings = [data for kind, _, data in observed if kind == "session.ended"]
        if quitting:
            assert endings == [] and observed[-1][0] == "interrupted"
        else:
            assert len(endings) == 1
            assert endings[0]["reason"] == ("process_exit" if exit_first else "prompt_input_exit")
        # Claude can flush a last tool observation while its token is still in grace.
        # Its records keep the tool even after the launcher's result became visible.
        receipt = last_receipt(home=factory_home, session_id=session_id)
        await post(server=server, hook=tool(call="late-report", result="flushed on exit"))
        assert last_receipt(home=factory_home, session_id=session_id) > receipt
        assert rows(home=factory_home, session_id=session_id)[-1][0] == "tool.used"
        assert factory_home.rows(
            sql="SELECT projection ->> 'state' FROM factory_session_rows WHERE session_id=?",
            parameters=(session_id,),
        ) == [("interrupted" if quitting else "done",)]


async def test_an_app_quit_withdraws_the_open_permission_ask_and_interrupts_its_agent(sidecar, factory_home):
    session_id = str(uuid4())
    launch_seq = launch(home=factory_home, session_id=session_id, mode="own_login")
    headers = {**DESKTOP, LAUNCH_SEQ_HEADER: str(launch_seq)}
    async with sidecar() as server:
        await register(server=server, session_id=session_id)
        spawn = await server.api.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=headers, json={
            "harness_session_id": CONVERSATION, "pid": 42, "cwd": "/test/project", "worktree": None,
            "extra_dirs": [], "resume_effort": None, "permission_pick": None, "cowork_tools": "flags",
        })
        assert spawn.status_code == 204, spawn.text
        await post(server=server, hook=payload("SessionStart", source="startup"))
        await post(server=server, hook=payload("UserPromptSubmit", prompt="run the tests"))
        await post(server=server, hook=payload("PermissionRequest", tool_name="Bash", tool_input={"command": "npm test"}))
        before = (await server.api.get("/api/v1/factory/state", headers=BEARER)).json()
        waiting, = before["open_asks"]
        assert (waiting["session_id"], waiting["kind"]) == (session_id, "permission")
        exited = await server.api.post(HOSTED_TAB_EXIT_PATH.format(session_id=session_id), headers=headers, json={
            "quitting": True, "exit_code": 0, "pid": 42,
        })
        assert exited.status_code == 204, exited.text
        after = (await server.api.get("/api/v1/factory/state", headers=BEARER)).json()
    # A reopened agent resumes with no pending prompt, so its ask closes at the quit
    # and its work item has nothing left to wait on.
    assert after["open_asks"] == []
    agent, = (row for row in after["sessions"] if row["session_id"] == session_id)
    assert agent["state"] == "interrupted"
    observed = rows(home=factory_home, session_id=session_id)
    assert [kind for kind, _, _ in observed][-2:] == ["interrupted", "ask.withdrawn"]
    assert observed[-1][2]["ask_id"] == waiting["ask_id"]
    assert observed[-1][2]["reason"] == "Agent interrupted"


@pytest.mark.parametrize("quitting", [True, False])
@pytest.mark.parametrize("hook_first", [True, False])
async def test_native_stop_holds_claude_stop_until_idle_and_distinguishes_quit_from_exit(
    sidecar, factory_home, monkeypatch, quitting, hook_first,
):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    session_id = str(uuid4())
    pick = events.HarnessPick(harness="claude_code", mode="manual", launch_mode="own_login")
    launch_seq = append_event(db_uri=factory_home.db_uri, event=events.SessionLaunching(
        user_id="owner", project_id="project", session_id=session_id, harness=pick.harness, source="launcher",
        data=events.SessionLaunchingData(name="Native Stop", mode=pick.mode, flow_agent="coordinator",
                                        launch_mode=pick.launch_mode, started_by="user", launch=launch_pick(launched=pick)),
    )).row.seq
    headers = {**DESKTOP, LAUNCH_SEQ_HEADER: str(launch_seq)}
    async with sidecar() as server:
        await register(server=server, session_id=session_id)
        await post(server=server, hook=payload("SessionStart", source="startup"))
        await post(server=server, hook=payload("UserPromptSubmit", prompt="work"))
        request = await server.api.post(STOP_NOW_PATH, headers=DESKTOP, json={"session_id": session_id})
        assert request.status_code == 200, request.text
        command, = request.json()["commands"]

        async def observe(outcome):
            response = await server.api.post(STOP_OBSERVATION_PATH, headers=DESKTOP, json={
                "session_id": session_id, "attempt_id": command["attempt_id"],
                "outcome": outcome, "at": datetime.now(UTC).isoformat(),
            })
            assert response.status_code == 204, response.text

        await observe("authorized")
        await observe("dispatched")
        await post(server=server, hook=payload("Stop"))
        kinds = [kind for kind, _, _ in rows(home=factory_home, session_id=session_id)]
        assert kinds.count("turn.ended") == 1 and "stopped" not in kinds
        turn_sql = "SELECT turn_index, interrupted FROM factory_turn_records WHERE session_id=?"
        assert factory_home.rows(sql=turn_sql, parameters=(session_id,)) == []
        await observe("stopped")
        assert factory_home.rows(sql=turn_sql, parameters=(session_id,)) == [(1, True)]

        async def spawn():
            response = await server.api.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=headers, json={
                "harness_session_id": CONVERSATION, "pid": 42, "cwd": "/test/project", "worktree": None,
                "extra_dirs": [], "resume_effort": None, "permission_pick": None, "cowork_tools": "flags",
            })
            assert response.status_code == 204, response.text

        end = payload("SessionEnd", reason="prompt_input_exit")
        if hook_first:
            await spawn()
            await post(server=server, hook=end)
        receipt = await server.api.post(HOSTED_TAB_EXIT_PATH.format(session_id=session_id), headers=headers, json={
            "quitting": quitting, "exit_code": 0, "pid": 42,
        })
        assert receipt.status_code == 204, receipt.text
        if not hook_first:
            # A stop and its exit can also beat the first spawn receipt.
            await post(server=server, hook=end)
            await spawn()
    kinds = [kind for kind, _, _ in rows(home=factory_home, session_id=session_id)]
    assert kinds.count("turn.ended") == kinds.count("stopped") == 1
    assert factory_home.rows(sql="SELECT source FROM factory_events WHERE session_id=? AND kind='session.ended'",
                             parameters=(session_id,)) == ([] if quitting else [("launcher",)])
    state = "stopped" if quitting else "done"
    assert factory_home.rows(sql="""SELECT s.projection ->> 'state', t.state, t.closed_at IS NULL
                                    FROM factory_session_rows s JOIN factory_hosted_tabs t ON t.tab_id=s.session_id
                                    WHERE s.session_id=?""", parameters=(session_id,)) == [(state, state, quitting)]


async def test_stale_hooks_and_exit_callbacks_cannot_end_the_relaunched_session(sidecar, factory_home):
    session_id = str(uuid4())
    first = launch(home=factory_home, session_id=session_id, mode="own_login")
    async with sidecar() as server:
        await register(server=server, session_id=session_id)
        await post(server=server, hook=payload("SessionStart", source="startup"))
        await post(server=server, hook=payload("SessionEnd", reason="prompt_input_exit"))
        before = last_receipt(home=factory_home, session_id=session_id)
        second = launch(home=factory_home, session_id=session_id, mode="own_login")
        # A request authenticated with the first token before its replacement still names the first launch.
        await post(server=server, hook=tool(call="old-report"))
        assert last_receipt(home=factory_home, session_id=session_id) == before
        exit_path = HOSTED_TAB_EXIT_PATH.format(session_id=session_id)
        response = await server.api.post(exit_path, headers={**DESKTOP, LAUNCH_SEQ_HEADER: str(first)},
                                         json={"quitting": False, "exit_code": 0, "pid": 42})
        assert response.status_code == 412
        observed = rows(home=factory_home, session_id=session_id)
        assert [kind for kind, _, _ in observed] == ["session.started"]
        # Register a different secret for the replacement launch, just as the desktop does.
        token = "relaunch-synthetic-hook-token"
        hashes = {"hooks": hashlib.sha256(token.encode()).hexdigest()}
        registered = await server.api.put(f"/api/v1/factory/sessions/{session_id}/tokens",
                                          headers={**BEARER, LAUNCH_SEQ_HEADER: str(second)}, json=hashes)
        assert registered.status_code == 204, registered.text
        new_conversation = str(uuid4())
        response = await server.hooks.post(HOOKS_PATH, headers={HOOK_TOKEN_HEADER: token},
                                           json=payload("SessionStart", source="resume", conversation=new_conversation))
        assert response.status_code == 200
        assert [row[:2] for row in rows(home=factory_home, session_id=session_id)] == [
            ("session.started", CONVERSATION), ("session.started", new_conversation),
        ]


@pytest.mark.sqlite_only
async def test_a_rejected_write_rolls_back_the_receipt_and_the_same_tool_id_can_retry(sidecar, factory_home):
    async with sidecar() as server:
        await register(server=server)
        await post(server=server, hook=payload("SessionStart", source="startup"))
        receipt = last_receipt(home=factory_home)
        first = tool(call="retry-after-write")
        with closing(sqlite3.connect(factory_home.database)) as db:
            db.execute("""CREATE TRIGGER reject_tool BEFORE INSERT ON factory_events WHEN NEW.kind='tool.used'
                          BEGIN SELECT RAISE(ABORT, 'test storage unavailable'); END""")
            response = await server.hooks.post(HOOKS_PATH, json=first)
            assert response.status_code == 503
            assert last_receipt(home=factory_home) == receipt
            assert [kind for kind, _, _ in rows(home=factory_home)] == ["session.started"]
            db.execute("DROP TRIGGER reject_tool")
        await post(server=server, hook=first)
        assert last_receipt(home=factory_home) > receipt
        assert [kind for kind, _, _ in rows(home=factory_home)] == ["session.started", "tool.used"]


def replay_cases():
    yield payload("SessionStart", source="startup"), ("session.started",)
    for turn in range(11):
        used = tool(call=f"read-{turn}", path="example.txt")
        yield payload("UserPromptSubmit", prompt=f"Read file {turn}"), ("turn.started",)
        yield used, ("tool.used",)
        yield used, ()
        yield payload("Notification", notification_type="permission_prompt", message="look here"), ("ask.opened",)
        yield payload("Stop", last_assistant_message="Finished"), ("turn.ended", "ask.answered")
        yield payload("PreCompact", trigger="auto"), ("compacted",)
        yield payload("PostCompact", trigger="auto", compact_summary="done"), ()
        yield payload("SessionStart", source="compact"), ()
        yield payload("PostModelSwitch", source="resume", from_model="a", to_model="b"), ()


@contextmanager
def _frozen_heap():
    """Keep the test worker's own heap out of the measured hooks.

    A pytest worker carries the objects of every test it ran before this one,
    and late in a CI shard a full collection of them pauses the process for
    most of a second. The sidecar's own objects, made inside the block, are
    still collected as usual.
    """
    gc.collect()
    gc.freeze()
    try:
        yield
    finally:
        gc.unfreeze()


async def test_one_hundred_hooks_measure_missing_extra_and_storage_latency(sidecar, factory_home):
    """Use -s to capture the same measurement on the base and on the implementation."""
    missing = unexpected = emitted = 0
    latencies = []
    cases = list(replay_cases())
    async with sidecar() as server:
        await register(server=server)
        with _frozen_heap():
            (last_seq,), = factory_home.rows(sql="SELECT MAX(seq) FROM factory_events")
            for hook, expected in cases:
                started = perf_counter()
                await post(server=server, hook=hook)
                new = factory_home.rows(
                    sql="SELECT seq, kind FROM factory_events WHERE session_id=? AND seq>? ORDER BY seq",
                    parameters=(SESSION, last_seq),
                )
                elapsed = perf_counter() - started
                kinds = [kind for _, kind in new]
                matches = sum(kind in kinds for kind in expected)
                missing += len(expected) - matches
                unexpected += len(kinds) - matches
                assert tuple(kinds) == expected, hook["hook_event_name"]
                emitted += len(kinds)
                if new:
                    last_seq = new[-1][0]
                    latencies.append(elapsed)
    assert len(cases) == 100
    slowest = max(latencies, default=None)
    print(json.dumps({
        "inputs": len(cases), "expected_events": sum(len(expected) for _, expected in cases),
        "stored_events": emitted, "missing_per_100": missing, "unexpected_per_100": unexpected,
        "max_http_to_sql_read_ms": round(slowest * 1000, 2) if slowest is not None else None,
    }))
    assert (missing, unexpected) == (0, 0)
    assert slowest is not None and slowest <= 1
    assert_recorded_reads(factory_home, [1] * 11)


@pytest.mark.skipif(os.environ.get("FACTORY_HOOK_VOLUME") != "1", reason="set FACTORY_HOOK_VOLUME=1 for 4,097 tool reports")
async def test_permission_and_completion_after_4097_ordinary_tool_reports(sidecar, factory_home):
    async with sidecar() as server:
        await register(server=server)
        await post(server=server, hook=payload("SessionStart", source="startup"))
        await post(server=server, hook=payload("UserPromptSubmit", prompt="read files"))
        started = perf_counter()
        for index in range(4097):
            await post(server=server, hook=tool(call=f"r-{index}", path=f"file-{index}"))
        await post(server=server, hook=payload(
            "PermissionRequest", tool_name="Read", tool_input={"file_path": "another"},
        ))
        snapshot = (await server.api.get("/api/v1/factory/state", headers=BEARER)).json()
        waiting, = snapshot["open_asks"]
        assert waiting["answerable_in"] == ["tab"] and waiting["grant"]["paths"] == ["another"]
        await post(server=server, hook=payload("Stop", last_assistant_message="complete"))
        assert (await server.api.get("/api/v1/factory/state", headers=BEARER)).json()["open_asks"] == []
        observed = rows(home=factory_home)
        assert [kind for kind, _, _ in observed] == ["session.started", "turn.started"] + ["tool.used"] * 4097 + ["ask.opened", "turn.ended", "ask.answered"]
        assert [data["tool_use_id"] for kind, _, data in observed if kind == "tool.used"] == [f"r-{i}" for i in range(4097)]
        assert_recorded_reads(factory_home, [4097])
        print(json.dumps({"tool_reports": 4097, "permission_completed": True, "seconds": round(perf_counter() - started, 2)}))


async def test_only_the_observed_terminal_submission_marks_one_turn(sidecar, factory_home, monkeypatch):
    from tests.factory.test_start_box import START

    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    session_id = str(uuid4())
    launch_seq = launch(home=factory_home, session_id=session_id, mode="own_login")
    message = "🍃 use tabs"
    path = f"/api/v1/factory/sessions/{session_id}/submitted-input"
    spans = [{"start": 0, "end": 2, "origin": "typed"}, {"start": 2, "end": len(message), "origin": "pasted"}]
    body = {"launch_seq": launch_seq, "sha256": hashlib.sha256(message.encode()).hexdigest(),
            "length": len(message), "spans": spans, "conversation": CONVERSATION, "after_turn": 0}
    async with sidecar() as server:
        await register(server=server, session_id=session_id)
        spawn = await server.api.put(HOSTED_TAB_PATH.format(session_id=session_id),
                                     headers={**DESKTOP, LAUNCH_SEQ_HEADER: str(launch_seq)}, json={
            "harness_session_id": CONVERSATION, "pid": 42, "cwd": "/test/project", "worktree": None,
            "extra_dirs": [], "resume_effort": None, "permission_pick": None, "cowork_tools": "flags",
        })
        assert spawn.status_code == 204, spawn.text
        await post(server=server, hook=payload("SessionStart", source="startup"))
        assert (await server.api.post(path, headers=BEARER, json=body)).status_code == 403
        assert (await server.api.post(path, headers=START, json={**body, "launch_seq": launch_seq + 1})).status_code == 409

        async def attest():
            position = await server.api.get(path, headers=START, params={"launch_seq": launch_seq})
            assert position.status_code == 200, position.text
            response = await server.api.post(path, headers=START, json={**body, **position.json()})
            assert response.status_code == 204, response.text

        async def submit(text, **fields):
            await post(server=server, hook=payload("UserPromptSubmit", prompt=text, **fields))
            return rows(home=factory_home, session_id=session_id)[-1][2]["spans"]

        def turns_started():
            return sum(kind == "turn.started" for kind, _, _ in rows(home=factory_home, session_id=session_id))

        await attest()
        assert await submit(message, prompt_id="correct") == spans
        assert (await server.api.post(path, headers=START, json=body)).status_code == 409
        assert await submit(message, prompt_id="again") == []
        await attest()
        assert await submit("other") == []
        assert await submit(message) == []
        await attest()
        # A prompt that names an agent starts no turn of the writer's, so it stores no turn.started.
        started = turns_started()
        await post(server=server, hook=payload("UserPromptSubmit", prompt=message, agent_id="child"))
        assert turns_started() == started
        await attest()
        await attest()
        assert await submit(message) == []
        await attest()
        await post(server=server, hook=payload("SessionStart", source="clear"))
        assert await submit(message) == []
