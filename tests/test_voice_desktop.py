"""Two-way voice <-> Anton (ENG-5836): a voice hand-off asks for the computer
(``voice_anton_computer``), Anton's `desktop` tool over the computer bridge
(``voice_anton_desktop_tool``: one driver, request/reply shapes, errors, stop
and epoch), the shared contract's fixtures, and "how's Anton doing" read from
the running turn's progress events."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from types import SimpleNamespace

import httpx
import jsonschema
import pytest

from cowork.common.settings import runtime_credential
from cowork.common.settings.app_settings import get_app_settings
from cowork.harnesses.anton_harness import desktop_tools
from cowork.services import computer, voice_desktop, voice_screen

from tests.test_computer import BRIDGE, _AntonComputerConfig, _chat_session_config_with_computer, _install_anton_computer

#: An app that answers Anton's desktop tool over its bridge says so; BRIDGE is an older app's.
VOICE_BRIDGE = BRIDGE.model_copy(update={"permissions": {**BRIDGE.permissions, voice_desktop.BRIDGE_FEATURE: True}})

V2 = Path(__file__).resolve().parents[1] / "evals/voice_agent/datasets/v2"
SCHEMA = json.loads((V2 / "desktop_bridge.schema.json").read_text())
FIXTURES = V2 / "fixtures" / "desktop_bridge.json"
OWNER = ("", "")
CONV = "c0ffee00-0000-4000-8000-000000000001"


def _validator(ref: str) -> jsonschema.Draft202012Validator:
    return jsonschema.Draft202012Validator({**SCHEMA, "$ref": f"#/$defs/{ref}"})


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    _install_anton_computer(monkeypatch, _AntonComputerConfig)
    runtime_credential.clear_computer_bridge()
    voice_desktop.reset()
    yield
    voice_desktop.reset()
    runtime_credential.clear_computer_bridge()


def _flags(monkeypatch, *, computer_on: bool | None = None, desktop_tool: bool | None = None, v2: bool = True) -> None:
    monkeypatch.setenv("COWORK_VOICE_V2_ENABLED", "true" if v2 else "false")
    if computer_on is not None:
        monkeypatch.setenv("COWORK_VOICE_ANTON_COMPUTER", "true" if computer_on else "false")
    if desktop_tool is not None:
        monkeypatch.setenv("COWORK_VOICE_ANTON_DESKTOP_TOOL", "true" if desktop_tool else "false")
    get_app_settings.cache_clear()


def _user(**values):
    from cowork.common.settings.user_settings import UserSettings

    return UserSettings(_env_file=None, **values)


# ── the settings ───────────────────────────────────────────────────────────


def test_the_settings_default_to_no_computer_for_voice_and_the_desktop_tool_on(monkeypatch):
    monkeypatch.delenv("COWORK_VOICE_ANTON_COMPUTER", raising=False)
    monkeypatch.delenv("COWORK_VOICE_ANTON_DESKTOP_TOOL", raising=False)
    get_app_settings.cache_clear()
    settings = get_app_settings()
    # The call keeps the computer (tiers); Anton's desktop tool is on wherever the computer tool would be.
    assert settings.voice_anton_computer is False and settings.voice_anton_desktop_tool is True
    assert "stopgap" in type(settings).model_fields["voice_anton_computer"].description.lower()
    # The off switch.
    _flags(monkeypatch, computer_on=False, desktop_tool=False)
    assert get_app_settings().voice_anton_desktop_tool is False and voice_desktop.enabled() is False


# ── option 1: a voice hand-off asks for the computer ──────────────────────


@pytest.mark.parametrize(("setting", "enabled", "registered", "gets"), [
    (True, True, True, True),
    (False, True, True, False),   # the setting off: as any typed turn
    (True, False, True, False),   # the person's computer control off
    (True, True, False, False),   # no bridge registered
])
async def test_a_voice_hand_off_asks_for_the_computer_only_when_on_and_usable(monkeypatch, setting, enabled, registered, gets):
    _flags(monkeypatch, computer_on=setting)
    monkeypatch.setattr("cowork.common.settings.user_settings.get_user_settings",
                        lambda scope=None: _user(computer_control_enabled=enabled))
    if registered:
        runtime_credential.set_computer_bridge(BRIDGE)
    assert await computer.voice_handoff_computer(SimpleNamespace(org_id=None, user_id=None)) is gets


async def test_on_voice_v1_a_voice_hand_off_is_unchanged(monkeypatch):
    """voice_v2_enabled off (v1 voice calls): no computer for the hand-off, whatever else holds."""
    monkeypatch.setattr("cowork.common.settings.user_settings.get_user_settings",
                        lambda scope=None: _user(computer_control_enabled=True))
    runtime_credential.set_computer_bridge(BRIDGE)
    _flags(monkeypatch, computer_on=True, v2=False)
    assert await computer.voice_handoff_computer(SimpleNamespace(org_id=None, user_id=None)) is False
    _flags(monkeypatch, computer_on=True, v2=True)
    assert await computer.voice_handoff_computer(SimpleNamespace(org_id=None, user_id=None)) is True


async def test_with_the_desktop_tool_a_voice_hand_off_needs_no_anton_computer_tool(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "anton.core.computer", None)
    monkeypatch.setattr(computer, "_missing_logged", False)
    monkeypatch.setattr("cowork.common.settings.user_settings.get_user_settings",
                        lambda scope=None: _user(computer_control_enabled=True))
    runtime_credential.set_computer_bridge(BRIDGE)
    _flags(monkeypatch, computer_on=True, desktop_tool=False)
    assert await computer.voice_handoff_computer(None) is False  # anton's tool is what it would get
    _flags(monkeypatch, desktop_tool=True)
    assert await computer.voice_handoff_computer(None) is True


async def test_the_handler_turns_only_voice_turns_into_computer_turns(monkeypatch):
    """The turn's settings keep computer control on only for a voice hand-off (with the setting
    on and the computer usable) or an explicit `computer: true`; every other turn is unchanged."""
    from tests.test_responses_computer import _ask, _SeesComputer
    from cowork.services import computer as computer_mod

    async def usable(scope):
        return get_app_settings().voice_anton_computer

    monkeypatch.setattr(computer_mod, "voice_handoff_computer", usable)
    for setting, body, sees in [
        (True, {"origin": "voice"}, True),
        (False, {"origin": "voice"}, False),
        (True, {}, False),
        (True, {"origin": "typed"}, False),
    ]:
        _flags(monkeypatch, computer_on=setting)
        harness = _SeesComputer()
        answered = await _ask(monkeypatch, harness, stored=True, **body)
        assert answered.status_code == 200, answered.text
        assert harness.seen == [sees], (setting, body)


# ── option 2: the desktop tool ─────────────────────────────────────────────


async def test_the_desktop_tool_is_offered_only_when_on_and_replaces_the_computer(monkeypatch, tmp_path):
    from tests._turns import built_turn

    _chat_session_config_with_computer(monkeypatch)
    runtime_credential.set_computer_bridge(VOICE_BRIDGE)
    for on in (False, True):
        _flags(monkeypatch, desktop_tool=on)
        async with built_turn(
            monkeypatch=monkeypatch, tmp_path=tmp_path, scope=None, settings={"computer_control_enabled": True},
        ) as turn:
            names = [t.name for t in turn.config.tools]
            assert (voice_desktop.TOOL_NAME in names) is on
            # One driver: anton's computer tool only without the desktop tool.
            assert (turn.config.computer is None) is on
    # A turn that didn't ask for the computer (computer control off in its settings) gets neither.
    _flags(monkeypatch, desktop_tool=True)
    async with built_turn(monkeypatch=monkeypatch, tmp_path=tmp_path, scope=None) as turn:
        assert voice_desktop.TOOL_NAME not in [t.name for t in turn.config.tools] and turn.config.computer is None
    # An app whose bridge doesn't answer the desktop tool keeps anton's computer tool, so its widget turns still work.
    runtime_credential.set_computer_bridge(BRIDGE)
    async with built_turn(
        monkeypatch=monkeypatch, tmp_path=tmp_path, scope=None, settings={"computer_control_enabled": True},
    ) as turn:
        assert voice_desktop.TOOL_NAME not in [t.name for t in turn.config.tools] and turn.config.computer is not None


def test_requests_carry_id_op_source_task_and_for_do_group_and_epoch():
    do = voice_desktop.build_request({"op": "do", "request": "send the draft", "text": "  Hi Ana,\n"},
                                     conversation_id=CONV, epoch=3)
    assert do["id"].startswith("d-") and do["source"] == "anton" and do["task_id"] == CONV
    assert do["group_id"] == f"anton:{CONV}" and do["epoch"] == 3 and do["lane"] == "background"
    assert do["text"] == "  Hi Ana,\n"  # typed as Anton wrote it
    assert do["ask_before_screen"] is True and do["wait_while_typing"] is True
    tell = voice_desktop.build_request({"op": "tell", "text": "Done."}, conversation_id=CONV, epoch=2)
    assert (tell["ttl_s"], tell["epoch"]) == (voice_desktop.TTL_S["tell"], 2)
    show = voice_desktop.build_request({"op": "show", "widget": {"title": "Q3", "body": "up 4%"}, "ttl_s": 90},
                                       conversation_id=CONV, epoch=2)
    assert show["widget"] == {"form": "feed_card", "title": "Q3", "body": "up 4%"} and show["ttl_s"] == 90
    for request in (do, tell, show):
        assert _validator("request").is_valid(request), request


@pytest.mark.parametrize("bad", [
    {"op": "jump"}, {"op": "do"}, {"op": "tell", "text": ""}, {"op": "show", "widget": {"form": "toast", "title": "x"}},
    {"op": "tell", "text": "x", "ttl_s": 0}, {"op": "history", "query": "x", "limit": 99}, "look",
])
def test_bad_inputs_are_refused(bad):
    with pytest.raises(voice_desktop.BadRequest):
        voice_desktop.build_request(bad, conversation_id=CONV, epoch=0)


def test_desktop_answers_become_well_formed_replies():
    req = voice_desktop.build_request({"op": "look"}, conversation_id=CONV, epoch=0, request_id="d-x")
    assert voice_desktop.normalize_reply(req, {"ok": True, "result": {"world": {"app": "Mail"}}}) == {
        "ok": True, "id": "d-x", "op": "look", "result": {"world": {"app": "Mail"}}}
    unknown = voice_desktop.normalize_reply(req, {"ok": False, "error": {"code": "exploded", "message": "?"}})
    assert unknown["error"]["code"] == "bad_request"
    assert voice_desktop.normalize_reply(req, "nope")["error"]["code"] == "bad_request"
    assert voice_desktop.normalize_reply(req, {"ok": True})["error"]["code"] == "bad_request"


class _Bridge:
    """The desktop's side of POST /voice/anton: answers by op, or holds a do until released."""

    def __init__(self, answers: dict | None = None, hold: bool = False):
        self.answers, self.hold, self.seen, self.release = answers or {}, hold, [], asyncio.Event()

    async def __call__(self, bridge, body, timeout):
        self.seen.append(body)
        if body["op"] == "cancel":
            return {"ok": True, "id": body["id"], "op": "cancel", "result": {"cancelled": body["ids"]}}
        if self.hold:
            await self.release.wait()
        # By default each op's contract result (the fields the server checks for).
        defaults = {"look": {"world": {}}, "do": {"result": "Done.", "changed": []}, "tell": {"said": True},
                    "show": {"shown": True}, "history": {"items": []}}
        return self.answers.get(body["op"], {"ok": True, "result": defaults.get(body["op"], {})})


async def test_send_without_a_bridge_is_no_desktop():
    req = voice_desktop.build_request({"op": "look"}, conversation_id=CONV, epoch=0)
    reply = await voice_desktop.send(OWNER, req, post=_Bridge())
    assert reply["error"]["code"] == "no_desktop" and _validator("reply").is_valid(reply)


async def test_tell_and_show_pass_ttl_and_epoch_through():
    runtime_credential.set_computer_bridge(BRIDGE)
    bridge = _Bridge({"tell": {"ok": True, "result": {"said": True}}, "show": {"ok": True, "result": {"shown": True}}})
    for args in ({"op": "tell", "text": "Halfway there.", "ttl_s": 15},
                 {"op": "show", "widget": {"form": "widget", "title": "Draft"}, "ttl_s": 45}):
        req = voice_desktop.build_request(args, conversation_id=CONV, epoch=0)
        reply = await voice_desktop.send(OWNER, req, post=bridge)
        assert reply["ok"] and _validator("reply").is_valid(reply)
        sent = bridge.seen[-1]
        assert sent["ttl_s"] == args["ttl_s"] and sent["epoch"] == 0


async def test_a_stop_cancels_a_pending_do_within_200_ms():
    runtime_credential.set_computer_bridge(BRIDGE)
    bridge = _Bridge(hold=True)
    req = voice_desktop.build_request({"op": "do", "request": "archive it"}, conversation_id=CONV, epoch=0)
    waiting = asyncio.create_task(voice_desktop.send(OWNER, req, post=bridge))
    await asyncio.sleep(0.01)
    assert voice_desktop.pending_ids(OWNER) == [req["id"]]
    started = time.monotonic()
    done = voice_desktop.stop(OWNER, stop_all=True, post=bridge)
    reply = await waiting
    elapsed = time.monotonic() - started
    assert elapsed < 0.2, elapsed
    assert done["cancelled"] == [req["id"]] and reply["error"]["code"] == "stopped" and _validator("reply").is_valid(reply)
    assert voice_desktop.pending_ids(OWNER) == []
    await asyncio.sleep(0.01)
    cancel = bridge.seen[-1]
    assert cancel["op"] == "cancel" and cancel["ids"] == [req["id"]] and _validator("cancel_request").is_valid(cancel)


async def test_a_group_stop_leaves_other_groups_and_reads_alone():
    runtime_credential.set_computer_bridge(BRIDGE)
    bridge = _Bridge(hold=True)
    mine = voice_desktop.build_request({"op": "do", "request": "a"}, conversation_id=CONV, epoch=0)
    other = voice_desktop.build_request({"op": "do", "request": "b"}, conversation_id="other", epoch=0)
    look = voice_desktop.build_request({"op": "look"}, conversation_id=CONV, epoch=0)
    tasks = [asyncio.create_task(voice_desktop.send(OWNER, r, post=bridge)) for r in (mine, other, look)]
    await asyncio.sleep(0.01)
    assert voice_desktop.stop(OWNER, stop_all=True, group=voice_desktop.group_id(CONV), post=bridge)["cancelled"] == [mine["id"]]
    bridge.release.set()
    replies = await asyncio.gather(*tasks)
    assert replies[0]["error"]["code"] == "stopped" and replies[1]["ok"] and replies[2]["ok"]


async def test_a_new_epoch_cancels_older_requests_and_rejects_stale_ones():
    runtime_credential.set_computer_bridge(BRIDGE)
    bridge = _Bridge(hold=True)
    req = voice_desktop.build_request({"op": "do", "request": "a"}, conversation_id=CONV, epoch=0)
    waiting = asyncio.create_task(voice_desktop.send(OWNER, req, post=bridge))
    await asyncio.sleep(0.01)
    done = voice_desktop.stop(OWNER, epoch=1, post=bridge)
    assert (done["epoch"], done["cancelled"]) == (1, [req["id"]])
    assert (await waiting)["error"]["code"] == "stopped"
    # A request built in the old epoch is refused before it is sent.
    stale = voice_desktop.build_request({"op": "tell", "text": "x"}, conversation_id=CONV, epoch=0)
    assert (await voice_desktop.send(OWNER, stale, post=bridge))["error"]["code"] == "stopped"
    # The epoch never goes back.
    assert voice_desktop.stop(OWNER, epoch=0, post=bridge)["epoch"] == 1


async def test_a_do_whose_epoch_moved_while_it_ran_is_stopped_whatever_the_desktop_said():
    runtime_credential.set_computer_bridge(BRIDGE)
    state = {}

    async def post(bridge, body, timeout):
        voice_desktop._state(OWNER).epoch = 5  # a new epoch arrives as the desktop answers
        state["body"] = body
        return {"ok": True, "result": {"result": "Archived.", "changed": ["inbox"]}}

    req = voice_desktop.build_request({"op": "do", "request": "a"}, conversation_id=CONV, epoch=0)
    assert (await voice_desktop.send(OWNER, req, post=post))["error"]["code"] == "stopped"


async def test_timeouts_and_unreachable_desktops_are_well_formed():
    runtime_credential.set_computer_bridge(BRIDGE)
    bridge = _Bridge(hold=True)
    req = voice_desktop.build_request({"op": "history", "query": "price"}, conversation_id=CONV, epoch=0)
    reply = await voice_desktop.send(OWNER, req, post=bridge, timeout=0.02)
    assert reply["error"]["code"] == "timeout" and _validator("reply").is_valid(reply)

    async def refused(bridge, body, timeout):
        raise httpx.ConnectError("refused")

    reply = await voice_desktop.send(OWNER, req, post=refused)
    assert reply["error"]["code"] == "no_desktop"


async def test_the_bridge_call_uses_the_registered_url_and_bearer_key(monkeypatch):
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"], seen["auth"] = str(request.url), request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"ok": True, "result": {"items": []}})

    real = httpx.AsyncClient
    monkeypatch.setattr(voice_desktop.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    body = voice_desktop.build_request({"op": "history", "query": "x"}, conversation_id=CONV, epoch=0)
    assert await voice_desktop.post_to_bridge(BRIDGE, body, 1.0) == {"ok": True, "result": {"items": []}}
    assert seen["url"] == f"{BRIDGE.url}{voice_desktop.BRIDGE_ROUTE}"
    assert seen["auth"] == f"Bearer {BRIDGE.key.get_secret_value()}" and seen["body"] == body


async def test_the_tool_answers_computer_off_and_bad_request_and_attaches_a_look_picture(monkeypatch):
    runtime_credential.set_computer_bridge(BRIDGE)
    off = await desktop_tools.run_desktop({"op": "look"}, conversation_id=CONV, owner=OWNER,
                                          user_settings=_user(computer_control_enabled=False))
    assert off.ok is False and json.loads(off.content)["error"]["code"] == "computer_off"
    bad = await desktop_tools.run_desktop({"op": "do"}, conversation_id=CONV, owner=OWNER,
                                          user_settings=_user(computer_control_enabled=True))
    assert bad.ok is False and json.loads(bad.content)["error"]["code"] == "bad_request"

    async def post(bridge, body, timeout):
        return {"ok": True, "result": {"world": {"app": "Mail"}, "screenshot": {"media_type": "image/jpeg", "data": "AAAA"}}}

    monkeypatch.setattr(voice_desktop, "post_to_bridge", post)
    look = await desktop_tools.run_desktop({"op": "look", "screenshot": True}, conversation_id=CONV, owner=OWNER,
                                           user_settings=_user(computer_control_enabled=True))
    assert look.ok is True and look.content[1]["type"] == "image" and look.content[1]["source"]["data"] == "AAAA"
    assert json.loads(look.content[0]["text"])["result"]["screenshot"] == "attached below"


def test_the_epoch_route_is_404_when_off_and_stops_when_on(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from cowork.api.v1.router import api_router
    from cowork.principal import get_principal

    app = FastAPI()
    app.include_router(api_router)
    app.dependency_overrides[get_principal] = lambda: None
    client = TestClient(app)
    _flags(monkeypatch, desktop_tool=False)
    assert client.post("/api/v1/voice/anton/epoch", json={"stop": True}).status_code == 404
    _flags(monkeypatch, desktop_tool=True)
    got = client.post("/api/v1/voice/anton/epoch", json={"epoch": 4, "stop": True})
    assert got.status_code == 200, got.text
    assert _validator("epoch_reply").is_valid(got.json()) and got.json()["epoch"] == 4


# ── the contract's fixtures ────────────────────────────────────────────────


def _regenerate(case: dict) -> dict:
    """A fixture case's request and reply, recomputed from its tool input and the desktop's answer
    (or the error the server answers itself)."""
    args = case["input"]
    op = args.get("op", "") if isinstance(args, dict) else ""
    try:
        request = voice_desktop.build_request(args, conversation_id=CONV, epoch=case.get("epoch", 0),
                                              request_id=f"d-{case['name']}")
    except voice_desktop.BadRequest as exc:
        return {**case, "request": None, "reply": voice_desktop.error("", op, "bad_request", str(exc))}
    if case.get("server_error"):
        code = case["server_error"]
        reply = voice_desktop.error(request["id"], op, code, voice_desktop.MESSAGES[code])
    else:
        reply = voice_desktop.normalize_reply(request, case["desktop_reply"])
    return {**case, "request": request, "reply": reply}


def test_every_fixture_validates_and_the_file_is_byte_stable():
    jsonschema.Draft202012Validator.check_schema(SCHEMA)
    cases = json.loads(FIXTURES.read_text())
    regenerated = [_regenerate(c) for c in cases]
    request_v, reply_v = _validator("request"), _validator("reply")
    for case in regenerated:
        if case["request"] is not None:
            assert request_v.is_valid(case["request"]), case["name"]
        assert reply_v.is_valid(case["reply"]), case["name"]
    assert {c["input"].get("op") for c in cases if c["reply"]["ok"]} == set(voice_desktop.OPS)
    assert {c["reply"]["error"]["code"] for c in cases if not c["reply"]["ok"]} == set(voice_desktop.ERROR_CODES)
    for extra in ("cancel_request", "epoch_request", "epoch_reply"):
        assert all(_validator(extra).is_valid(x) for x in SCHEMA["$defs"][extra].get("examples", [])), extra
    assert json.dumps(regenerated, indent=1, ensure_ascii=False) + "\n" == FIXTURES.read_text()


# ── option 3: how's Anton doing ────────────────────────────────────────────


def _sse(role: str, content: str, **fields) -> str:
    data = {"type": "response.in_progress", "thought_role": role, "content": content, **fields}
    return f"event: response.in_progress\ndata: {json.dumps(data)}\n\n"


def test_the_running_turns_latest_progress_event_is_its_step(monkeypatch, tmp_path):
    from cowork.streaming import registry

    path = tmp_path / "turn_000001.jsonl"
    records = [
        {"seq": 0, "type": "sse", "data": {"sse": _sse("thought.tool_call.progress", "Reading the sales sheet")}},
        {"seq": 1, "type": "sse", "data": {"sse": _sse("thought.scratchpad.start", "scratchpad")}},
        {"seq": 2, "type": "sse", "data": {"sse": _sse("thought.tool_call.progress", "Charting Q3 by region")}},
        {"seq": 3, "type": "sse", "data": {"sse": "event: response.output_text.delta\ndata: {}\n\n"}},
        # What a cell showed the user is output, not a step.
        {"seq": 4, "type": "sse", "data": {
            "sse": _sse("thought.tool_call.message", "```text\na/\n```", tool_name="print_to_user"),
        }},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in records))
    handle = SimpleNamespace(buffer=SimpleNamespace(path=path))
    monkeypatch.setattr(registry, "get", lambda cid: handle if cid == CONV else None)
    assert voice_screen.latest_progress(CONV) == "Charting Q3 by region"
    assert voice_screen.latest_progress("other") == ""


@pytest.mark.parametrize(("raw", "code"), [
    ({"ok": True, "id": "d-other", "op": "look", "result": {"world": {}}}, "bad_request"),  # another request's reply
    ({"ok": True, "result": {"result": "Archived."}}, "bad_request"),  # a do with no `changed`
    ({"ok": False, "error": {"code": "busy_typing", "message": "typing"}}, "busy_typing"),
])
def test_a_reply_is_a_success_only_for_this_request_and_with_its_ops_fields(raw, code):
    """Blind desktop evals: never a success the desktop didn't report for this request."""
    request = {"id": "d-1", "op": "do"}
    assert voice_desktop.normalize_reply(request, raw)["error"]["code"] == code


async def test_a_failed_http_answer_is_never_read_as_a_success(monkeypatch):
    import httpx

    def handler(req):
        return httpx.Response(500, json={"ok": True, "result": {"result": "Archived.", "changed": ["inbox"]}})

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **k: real(transport=httpx.MockTransport(handler), **k))
    bridge = SimpleNamespace(url="http://127.0.0.1:1", key=SimpleNamespace(get_secret_value=lambda: "k"))
    assert await voice_desktop.post_to_bridge(bridge, {"id": "d-1", "op": "do"}, 1.0) is None


def test_the_tool_and_the_stop_route_key_the_same_owner():
    """A stop from /voice/anton/epoch (get_tenant_scope) reaches the requests the turn's desktop tool sent
    (the turn's settings scope, set from the same principal)."""
    from cowork.common.settings.user_settings import use_settings_scope
    from cowork.harnesses.anton_harness.harness import _units_scope

    scope = SimpleNamespace(org_id="org-1", user_id="user-1")
    with use_settings_scope(scope):
        assert voice_desktop.owner_of(_units_scope()) == voice_desktop.owner_of(scope) == ("org-1", "user-1")


# ── the desktop tool on by default: every gate, and the off switch (the owner's decision) ──


@pytest.mark.parametrize("gate", ["off_switch", "not_desktop", "no_bridge", "old_bridge", "computer_off", "org_off", "zdr",
                                  "channel", "not_interactive", "none"])
async def test_the_desktop_tool_is_offered_only_where_the_computer_tool_would_be(monkeypatch, gate):
    from cowork.harnesses.anton_harness import harness
    from cowork.services import computer
    from cowork.services.mindshub_zdr import ZdrState

    _flags(monkeypatch, desktop_tool=gate != "off_switch", v2=False)  # voice v2 isn't needed to offer it
    monkeypatch.setattr(computer, "on_desktop", lambda: gate != "not_desktop")
    if gate != "no_bridge":
        runtime_credential.set_computer_bridge(BRIDGE if gate == "old_bridge" else VOICE_BRIDGE)

    async def org_off():
        return gate == "org_off"

    monkeypatch.setattr(computer, "organization_off", org_off)
    user = _user(computer_control_enabled=gate != "computer_off")
    offered = await harness._desktop_tool_offered(
        user, channel_context=object() if gate == "channel" else None, interactive=gate != "not_interactive",
        zdr=ZdrState.ON if gate == "zdr" else ZdrState.OFF)
    assert offered is (gate == "none")


@pytest.mark.parametrize(("v2", "op", "code"), [(False, "do", "computer_off"), (True, "do", None), (False, "look", None),
                                                (False, "tell", None), (False, "show", None), (False, "history", None)])
def test_only_do_needs_voice_v2(monkeypatch, v2, op, code):
    from cowork.services import computer

    _flags(monkeypatch, v2=v2)
    monkeypatch.setattr(computer, "on_desktop", lambda: True)
    runtime_credential.set_computer_bridge(BRIDGE)
    off = voice_desktop.unavailable(_user(computer_control_enabled=True), op)
    assert (off[0] if off else None) == code
    if code:
        assert off[1] == "Voice computer control v2 is off."
