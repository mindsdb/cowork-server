"""Voice calls (ENG-4138, prototype): the server starts a GPT-Live session through
MindsHub Inference as the caller, with a fixed prompt and client delegation."""
from __future__ import annotations

import json

import httpx
import pytest

import cowork.services.voice as voice
from cowork.server import create_app

BEARER = "Bearer user-jwt"


@pytest.fixture(autouse=True)
def _fresh_status_cache():
    voice._status_cache.clear()
    from cowork.services import computer

    computer.forget_for_call()
    yield
    voice._status_cache.clear()


@pytest.fixture(autouse=True)
def zdr(monkeypatch):
    """ZDR off unless a test sets ``state.on``; ``state.asked`` holds each bearer it was read with."""
    from types import SimpleNamespace

    from cowork.api.v1.endpoints import voice as voice_ep

    from cowork.services.mindshub_zdr import ZdrState

    state = SimpleNamespace(on=False, asked=[])

    async def _zdr_state(*, bearer_token, org_id, user_id):
        state.asked.append(bearer_token)
        if isinstance(state.on, Exception):
            raise state.on
        if isinstance(state.on, ZdrState):
            return state.on
        return ZdrState.ON if state.on else ZdrState.OFF

    monkeypatch.setattr(voice_ep, "zdr_state", _zdr_state)
    return state


@pytest.fixture
def inference(monkeypatch):
    """MindsHub Inference: answers with `inference.answer`; records each request."""
    seen: list[httpx.Request] = []

    class Fake:
        answer = httpx.Response(201, json={"session": {"id": "live_1"}, "transport": {"type": "webrtc", "sdp": "answer"}})

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return Fake.answer

    monkeypatch.setattr(voice, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    monkeypatch.setenv("POD_NAMESPACE", "pr-cowork-1")
    Fake.seen = seen
    return Fake


async def _call(method: str, path: str, **kwargs) -> httpx.Response:
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.request(
            method, f"/api/v1/voice{path}", headers={"X-MindsHub-Authorization": BEARER}, **kwargs
        )


async def test_voice_checks_and_starts_on_the_desktop_origin(inference, private_inference_launch):
    await voice.available("test-voice")
    await voice.start_session("test-voice", "offer")

    assert [str(req.url) for req in inference.seen] == [f"{private_inference_launch}/v1/live/sessions"] * 2


async def test_starts_a_gpt_live_session_as_the_caller_with_the_fixed_session(inference):
    started = await _call("POST", "/session", json={"sdp": "offer-sdp"})

    assert started.status_code == 200, started.text
    assert started.json() == {"session": {"id": "live_1"}, "transport": {"type": "webrtc", "sdp": "answer"}}
    [request] = inference.seen
    assert str(request.url) == "https://api-pr-cowork-1.dev.mindshub.ai/v1/live/sessions"
    assert request.headers["Authorization"] == BEARER
    body = json.loads(request.content)
    instructions = body["session"].pop("instructions")
    assert body["session"] == {
        "model": "gpt-live-1",
        "delegation": {"type": "client"},
        "audio": {"output": {"voice": "marin"}},
    }
    # The fixed prompt, then the person's date and time (UTC with no zone sent).
    assert instructions.startswith(voice.VOICE_PROMPT + "\n\nIt is now ")
    assert "(UTC) where the user is" in instructions
    assert body["transport"] == {"type": "webrtc", "sdp": "offer-sdp"}


async def test_the_call_knows_the_persons_date_and_time_and_what_memory_holds_about_them(inference, monkeypatch):
    import cowork.api.v1.endpoints.voice as endpoint

    monkeypatch.setattr(endpoint, "_person_memory", lambda scope: {"profile": "Jorge, founder; lives in SF.", "rules": "Always use metric."})
    started = await _call("POST", "/session", json={"sdp": "offer-sdp", "timezone": "America/Los_Angeles"})

    assert started.status_code == 200, started.text
    instructions = json.loads(inference.seen[0].content)["session"]["instructions"]
    assert "(America/Los_Angeles) where the user is" in instructions
    assert "What you know about the user (background):\nJorge, founder; lives in SF." in instructions
    assert "The user's standing preferences (background):\nAlways use metric." in instructions


async def test_a_busy_file_store_starts_the_call_without_memory(inference, monkeypatch):
    import cowork.api.v1.endpoints.voice as endpoint
    from cowork.db.units import FilesystemBusy

    async def busy(fn, *, scope, deadline=True):
        raise FilesystemBusy("no slot")

    monkeypatch.setattr(endpoint, "run_efs", busy)
    started = await _call("POST", "/session", json={"sdp": "offer-sdp"})

    assert started.status_code == 200, started.text
    instructions = json.loads(inference.seen[0].content)["session"]["instructions"]
    assert "What you know about the user" not in instructions


def test_local_now_reads_the_persons_zone_or_falls_back_to_utc():
    from datetime import datetime, timezone

    at = datetime(2026, 11, 12, 4, 5, tzinfo=timezone.utc)
    assert voice.local_now("America/Los_Angeles", at) == "Wednesday, November 11, 2026, 8:05 PM (America/Los_Angeles)"
    assert voice.local_now("Not/AZone", at) == "Thursday, November 12, 2026, 4:05 AM (UTC)"
    assert voice.local_now(None, at).endswith("(UTC)")
    assert voice.voice_context(tz_name=None, memory={"profile": "x" * 5000}, now=at).count("x") == voice.MAX_MEMORY_CHARS


@pytest.mark.parametrize(("asked", "sent"), [("willow", "willow"), ("cedar", "cedar"), ("not-a-voice", "marin")])
async def test_the_session_speaks_in_the_chosen_voice_or_the_default(inference, asked, sent):
    started = await _call("POST", "/session", json={"sdp": "offer-sdp", "voice": asked})

    assert started.status_code == 200, started.text
    [request] = inference.seen
    assert json.loads(request.content)["session"]["audio"] == {"output": {"voice": sent}}


@pytest.mark.parametrize(
    ("status", "error", "expected", "words"),
    [
        (404, {"code": "live_not_enabled", "message": "x"}, 409, "aren't available"),
        (429, {"code": "rate_limit_exceeded", "message": "x"}, 429, "Too many"),
        (401, {"code": "unauthorized", "message": "x"}, 401, "Couldn't start"),
        # Inference words an empty wallet and too many open sessions for the person.
        (402, {"code": "wallet_empty", "message": "Your organization's balance is empty."}, 402, "balance is empty"),
        (402, {"code": "wallet_empty"}, 402, "balance can't cover"),
        (429, {"code": "too_many_live_sessions", "message": "You have 3 voice calls open."}, 429, "3 voice calls open"),
        (502, {"code": "upstream_error", "message": "x"}, 424, "Couldn't start"),
    ],
)
async def test_a_refusal_says_why(inference, status, error, expected, words):
    inference.answer = httpx.Response(status, json={"error": error})

    refused = await _call("POST", "/session", json={"sdp": "offer-sdp"})

    assert refused.status_code == expected
    assert words in refused.json()["detail"]["message"]


async def test_status_asks_inference_once_whether_live_voice_is_on(inference):
    inference.answer = httpx.Response(400, json={"error": {"code": "invalid_request", "param": "transport.type"}})

    assert (await _call("GET", "/status")).json()["available"] is True
    assert (await _call("GET", "/status")).json()["available"] is True
    assert len(inference.seen) == 1
    assert json.loads(inference.seen[0].content) == {}


async def test_status_is_off_where_inference_does_not_serve_it(inference):
    inference.answer = httpx.Response(404, json={"error": {"code": "live_not_enabled"}})

    assert (await _call("GET", "/status")).json()["available"] is False


async def test_an_off_is_asked_again_sooner_than_an_on(monkeypatch, inference):
    now = [1000.0]
    monkeypatch.setattr(voice.time, "monotonic", lambda: now[0])
    inference.answer = httpx.Response(404, json={"error": {"code": "live_not_enabled"}})
    assert (await _call("GET", "/status")).json()["available"] is False

    inference.answer = httpx.Response(400, json={"error": {"code": "invalid_request"}})
    now[0] += voice._STATUS_OFF_TTL_S - 1
    assert (await _call("GET", "/status")).json()["available"] is False
    now[0] += 1
    assert (await _call("GET", "/status")).json()["available"] is True

    inference.answer = httpx.Response(404, json={"error": {"code": "live_not_enabled"}})
    now[0] += voice._STATUS_OFF_TTL_S
    assert (await _call("GET", "/status")).json()["available"] is True
    assert len(inference.seen) == 2


async def test_a_caller_inference_refuses_is_not_cached_for_everyone(inference):
    inference.answer = httpx.Response(401, json={"error": {"code": "unauthorized"}})
    assert (await _call("GET", "/status")).json()["available"] is False

    inference.answer = httpx.Response(400, json={"error": {"code": "invalid_request"}})
    assert (await _call("GET", "/status")).json()["available"] is True


@pytest.mark.parametrize("status", [429, 500, 502, 503])
async def test_a_busy_or_failing_inference_is_not_cached_for_everyone(inference, status):
    inference.answer = httpx.Response(status, json={"error": {"code": "x"}})
    assert (await _call("GET", "/status")).json()["available"] is False

    inference.answer = httpx.Response(400, json={"error": {"code": "invalid_request"}})
    assert (await _call("GET", "/status")).json()["available"] is True


async def test_an_unreachable_inference_is_not_cached(monkeypatch, inference):
    def down(request):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(voice, "_client", lambda: httpx.AsyncClient(transport=httpx.MockTransport(down)))
    assert (await _call("GET", "/status")).json()["available"] is False
    assert voice._status_cache == {}


async def test_a_session_answer_that_isnt_json_is_a_bad_answer(inference):
    inference.answer = httpx.Response(201, content=b"<html>oops</html>")

    answered = await _call("POST", "/session", json={"sdp": "offer-sdp"})

    assert answered.status_code == 424
    assert answered.json()["detail"]["code"] == "bad_answer"


async def test_status_lists_the_voices_a_call_can_speak_in(inference):
    status = (await _call("GET", "/status")).json()

    assert status["defaultVoice"] == voice.DEFAULT_VOICE == "marin"
    assert status["voices"][0] == {"name": "cinder", "style": voice.VOICE_STYLES["cinder"]}
    assert [v["name"] for v in status["voices"]] == list(voice.VOICE_STYLES)


async def test_under_zdr_voice_is_unavailable_and_inference_is_not_asked(inference, zdr):
    zdr.on = True
    response = await _call("GET", "/status")
    assert response.json()["available"] is False
    assert inference.seen == []
    assert zdr.asked == ["user-jwt"]


@pytest.mark.parametrize("on", [True, RuntimeError("auth down")])
async def test_under_zdr_a_session_is_refused_before_mindshub_hears_anything(inference, zdr, on):
    zdr.on = on
    response = await _call("POST", "/session", json={"sdp": "v=0"})
    assert response.status_code == 403
    assert response.json()["detail"]["code"] == "zdr_restricted"
    assert inference.seen == []


@pytest.mark.parametrize(("on", "says_zdr"), [
    (True, True),
    (RuntimeError("auth down"), False),
    ("unknown", False),
])
@pytest.mark.parametrize("path", ["/session", "/operate"])
async def test_only_a_known_zdr_names_zdr_in_the_refusal(inference, zdr, on, says_zdr, path):
    from cowork.services.mindshub_zdr import ZdrState

    zdr.on = ZdrState.UNKNOWN if on == "unknown" else on
    body = {"sdp": "v=0"} if path == "/session" else {"messages": [{"role": "user", "content": "hi"}]}
    response = await _call("POST", path, json=body)
    assert response.status_code == 403
    message = response.json()["detail"]["message"]
    assert ("zero data retention" in message) is says_zdr
    assert inference.seen == []


@pytest.mark.parametrize(("on", "message"), [
    (True, "Dictation isn't available while zero data retention is on."),
    ("unknown", "Dictation is unavailable right now. Try again shortly."),
    (RuntimeError("auth down"), "Dictation is unavailable right now. Try again shortly."),
])
async def test_under_zdr_dictation_is_refused_in_its_own_words(inference, zdr, on, message):
    # Dictation's audio goes to the same non-ZDR voice model as a call.
    from cowork.services.mindshub_zdr import ZdrState

    zdr.on = ZdrState.UNKNOWN if on == "unknown" else on
    response = await _call("POST", "/session", json={"sdp": "v=0", "mode": "dictation"})
    assert response.status_code == 403
    assert response.json()["detail"] == {"code": "zdr_restricted", "message": message}
    assert inference.seen == []


async def test_dictation_only_listens_and_reads_no_memory(inference, monkeypatch):
    """ENG-4630: the composer's mic starts a session that only transcribes."""
    import cowork.api.v1.endpoints.voice as endpoint

    def no_memory(scope):
        raise AssertionError("dictation reads no memory")

    monkeypatch.setattr(endpoint, "_person_memory", no_memory)
    started = await _call("POST", "/session", json={"sdp": "offer-sdp", "mode": "dictation", "timezone": "UTC"})

    assert started.status_code == 200, started.text
    instructions = json.loads(inference.seen[0].content)["session"]["instructions"]
    assert instructions == voice.DICTATION_PROMPT
    assert "Never speak" in instructions


async def test_computer_mode_only_listens_for_a_command_and_reads_no_memory(inference, monkeypatch):
    """ENG-5748: the floating widget's push-to-talk transcribes like dictation,
    told that the speech is a command for the computer."""
    import cowork.api.v1.endpoints.voice as endpoint

    def no_memory(scope):
        raise AssertionError("computer mode reads no memory")

    monkeypatch.setattr(endpoint, "_person_memory", no_memory)
    started = await _call("POST", "/session", json={"sdp": "offer-sdp", "mode": "computer"})

    assert started.status_code == 200, started.text
    instructions = json.loads(inference.seen[0].content)["session"]["instructions"]
    assert instructions == voice.COMPUTER_PROMPT
    assert instructions.startswith(voice.DICTATION_PROMPT)
    assert "command for their computer" in instructions
    assert "computer" in voice.MODES


@pytest.mark.parametrize(("on", "message"), [
    (True, "Talking to your Mac isn't available while zero data retention is on."),
    ("unknown", "Talking to your Mac is unavailable right now. Try again shortly."),
    (RuntimeError("auth down"), "Talking to your Mac is unavailable right now. Try again shortly."),
])
async def test_under_zdr_computer_mode_is_refused(inference, zdr, on, message):
    from cowork.services.mindshub_zdr import ZdrState

    zdr.on = ZdrState.UNKNOWN if on == "unknown" else on
    response = await _call("POST", "/session", json={"sdp": "v=0", "mode": "computer"})
    assert response.status_code == 403
    assert response.json()["detail"] == {"code": "zdr_restricted", "message": message}
    assert inference.seen == []


async def test_an_unknown_session_mode_is_refused(inference):
    refused = await _call("POST", "/session", json={"sdp": "offer-sdp", "mode": "karaoke"})

    assert refused.status_code == 422
    assert inference.seen == []


def test_person_memory_is_empty_when_memory_mode_is_off_alone(monkeypatch):
    """memory_mode "off" alone, MEMORY_ENABLED left true: the call must not
    read stored memory, the same gate _persist_turn_memory uses."""
    import cowork.api.v1.endpoints.voice as endpoint
    from cowork.common.settings.user_settings import UserSettings
    from cowork.db.scoped import LOCAL_SCOPE

    monkeypatch.setattr(
        endpoint, "get_user_settings",
        lambda scope: UserSettings(_env_file=None, memory_enabled=True, memory_mode="off"),
    )
    # Not a raise: _person_memory's own try/except would catch it and return
    # {} either way, passing whether or not the gate actually ran.
    reads: list[object] = []
    monkeypatch.setattr(endpoint, "build_turn_memory", lambda scope: reads.append(scope) or {"global": {}})

    assert endpoint._person_memory(LOCAL_SCOPE) == {}
    assert reads == []


@pytest.mark.parametrize(("org_mode", "asked"), [(True, "org-a-jwt"), (False, "org-b-jwt")])
async def test_zdr_is_read_for_the_requests_own_org(zdr, org_mode, asked):
    # On the web a client-set header for another org must not answer ZDR; the desktop sends only that header.
    from starlette.requests import Request

    import cowork.api.v1.endpoints.voice as endpoint
    from cowork.db.scoped import TenantScope

    request = Request({"type": "http", "headers": [
        (b"authorization", b"Bearer org-a-jwt"), (b"x-mindshub-authorization", b"Bearer org-b-jwt"),
    ]})
    scope = TenantScope(org_mode=org_mode, org_id="org-a" if org_mode else None, user_id="u")

    await endpoint._zdr_state(request, scope)

    assert zdr.asked == [asked]


async def test_a_call_reads_zdr_memory_and_the_computer_at_once_and_caches_the_computer(inference, monkeypatch):
    """/voice/session's latency: the three reads overlap, and whether the Mac
    can be operated is kept per person for computer.CALL_CACHE_S."""
    import asyncio

    import cowork.api.v1.endpoints.voice as endpoint

    running: list[str] = []
    overlap: list[int] = []
    asked: list[int] = []

    async def slow(name, value):
        running.append(name)
        overlap.append(len(running))
        await asyncio.sleep(0.05)
        running.remove(name)
        return value

    async def call_memory(scope):
        return await slow("memory", {})

    async def computer_usable(scope, zdr):
        asked.append(1)
        return await slow("computer", True)

    monkeypatch.setattr(endpoint, "_call_memory", call_memory)
    monkeypatch.setattr(endpoint, "_computer_usable", computer_usable)
    for _ in range(2):
        started = await _call("POST", "/session", json={"sdp": "offer-sdp"})
        assert started.status_code == 200, started.text
    assert max(overlap) == 2  # memory and the computer read at once
    assert len(asked) == 1  # the second call took the cached answer
    assert voice.COMPUTER_SCREEN in json.loads(inference.seen[-1].content)["session"]["instructions"]

    from cowork.services import computer

    monkeypatch.setattr(computer, "CALL_CACHE_S", 0.0)
    await _call("POST", "/session", json={"sdp": "offer-sdp"})
    assert len(asked) == 2


async def test_a_call_under_zdr_is_refused_at_once_without_waiting_on_the_other_reads(inference, zdr, monkeypatch):
    """The memory read never finishes here: the refusal can only come back
    because it isn't awaited, and the read is cancelled."""
    import asyncio

    import cowork.api.v1.endpoints.voice as endpoint

    outcome: list[str] = []

    async def stuck_memory(scope):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            outcome.append("cancelled")
            raise
        return {}

    real_zdr_state = endpoint._zdr_state

    async def zdr_after_the_others_start(*args, **kwargs):
        # As a real read does: the other reads run while ZDR is fetched.
        for _ in range(5):
            await asyncio.sleep(0)
        return await real_zdr_state(*args, **kwargs)

    monkeypatch.setattr(endpoint, "_call_memory", stuck_memory)
    monkeypatch.setattr(endpoint, "_zdr_state", zdr_after_the_others_start)
    zdr.on = True
    refused = await asyncio.wait_for(_call("POST", "/session", json={"sdp": "offer-sdp"}), 30)
    assert refused.status_code == 403 and refused.json()["detail"]["code"] == "zdr_restricted"
    for _ in range(10):
        if outcome:
            break
        await asyncio.sleep(0)
    assert outcome == ["cancelled"]
    assert inference.seen == []


def test_the_cached_answer_is_per_person_and_forgotten_when_the_setting_changes(monkeypatch):
    from types import SimpleNamespace

    from cowork.services import computer

    ana, ben = SimpleNamespace(org_id="o", user_id="ana"), SimpleNamespace(org_id="o", user_id="ben")
    computer.cache_for_call(ana, 100.0, True)
    assert computer.cached_for_call(ana, 101.0) is True
    assert computer.cached_for_call(ben, 101.0) is None
    computer.forget_for_call(ben)
    assert computer.cached_for_call(ana, 101.0) is True
    computer.forget_for_call(ana)
    assert computer.cached_for_call(ana, 101.0) is None


async def test_turning_computer_control_on_reaches_the_next_call(inference, monkeypatch):
    """The settings route forgets the person's cached answer."""
    from cowork.services import computer

    import cowork.api.v1.endpoints.voice as endpoint

    answers = iter([False, True])

    async def usable(scope, zdr):
        return next(answers)

    monkeypatch.setattr(endpoint, "_computer_usable", usable)
    await _call("POST", "/session", json={"sdp": "offer-sdp"})
    assert voice.COMPUTER_SCREEN not in json.loads(inference.seen[-1].content)["session"]["instructions"]
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        try:
            saved = await client.put("/api/v1/settings/computer_control_enabled", json={"value": "true"})
            assert saved.status_code == 200, saved.text
            await _call("POST", "/session", json={"sdp": "offer-sdp"})
            assert voice.COMPUTER_SCREEN in json.loads(inference.seen[-1].content)["session"]["instructions"]
        finally:
            # The settings store outlives the test: put the switch back.
            await client.delete("/api/v1/settings/computer_control_enabled")
            computer.forget_for_call()


# ── ElevenLabs voices (ENG-6109): GPT-Live listens, ElevenLabs speaks ──────

SPEAKER = "speakerVoice01"
LIVE = "flash-voice-1"


@pytest.fixture
def elevenlabs(monkeypatch):
    """MindsHub audio available with a `live_voice` model, and a voice list."""
    from types import SimpleNamespace

    from cowork.api.v1.endpoints import audio as audio_ep
    from cowork.common.settings.app_settings import LIVE_VOICE_ROLE

    state = SimpleNamespace(model=LIVE, voices_fail=False, remembered={"id": SPEAKER, "name": "Ava"}, asked_list=0)

    class Settings:
        @property
        def voiceover_voice(self):
            return state.remembered

        def audio_model_for(self, role):
            return state.model if role == LIVE_VOICE_ROLE else None

    async def settings(scope):
        return Settings()

    async def voice_list(request):
        state.asked_list += 1
        if state.voices_fail:
            from fastapi import HTTPException

            raise HTTPException(status_code=502, detail="down")
        return [{"id": SPEAKER, "name": "Ava", "labels": {"accent": "american"}, "hasSample": True}], {}

    monkeypatch.setattr("cowork.api.v1.inference_upstream.load_settings", settings)
    monkeypatch.setattr(audio_ep, "_voice_list", voice_list)
    return state


def _text_only_answer(inference):
    inference.answer = httpx.Response(201, json={
        "session": {"id": "live_1", "output_modalities": ["text"]}, "transport": {"type": "webrtc", "sdp": "answer"},
    })


async def test_status_adds_the_elevenlabs_group_while_audio_is_available(inference, elevenlabs):
    inference.answer = httpx.Response(400, json={})  # live voice is on
    status = (await _call("GET", "/status")).json()

    assert status["available"] is True

    assert [v["name"] for v in status["voices"]] == list(voice.VOICE_STYLES)
    assert status["elevenlabsVoices"] == [
        {"id": SPEAKER, "name": "Ava", "description": None, "category": None, "labels": {"accent": "american"},
         "hasSample": True},
    ]
    assert status["elevenlabsDefaultVoice"] == {"id": SPEAKER, "name": "Ava"}


@pytest.mark.parametrize("why", ["no_model", "list_fails", "zdr"])
async def test_status_lists_only_gpt_live_voices_otherwise(inference, elevenlabs, zdr, why):
    if why == "no_model":
        elevenlabs.model = None
    elif why == "list_fails":
        elevenlabs.voices_fail = True
    else:
        zdr.on = True
    inference.answer = httpx.Response(400, json={})
    status = (await _call("GET", "/status")).json()
    assert status["elevenlabsVoices"] == [] and status["elevenlabsDefaultVoice"] is None
    if why == "zdr":
        assert elevenlabs.asked_list == 0


async def test_an_elevenlabs_call_asks_for_text_only_and_says_where_to_relay(inference, elevenlabs):
    started = await _call("POST", "/session", json={"sdp": "offer", "voice": "cedar", "elevenlabsVoice": SPEAKER})

    assert started.status_code == 200, started.text
    session = json.loads(inference.seen[-1].content)["session"]
    assert session["output_modalities"] == ["text"]
    # GPT-Live's voice stays, for an inference that drops the field.
    assert session["audio"] == {"output": {"voice": "cedar"}}
    # Today's inference drops the field, so GPT-Live still speaks: the app mutes it.
    assert started.json()["relay"] == {
        "url": "/api/v1/voice/relay", "ticketUrl": "/api/v1/voice/relay/tickets",
        "voice": SPEAKER, "voiceName": "Ava", "model": LIVE, "textOnly": False,
    }
    _text_only_answer(inference)
    again = await _call("POST", "/session", json={"sdp": "offer", "elevenlabsVoice": SPEAKER})
    assert again.json()["relay"]["textOnly"] is True


async def test_no_relay_where_this_server_serves_no_websocket(inference, elevenlabs, monkeypatch):
    import cowork.api.v1.endpoints.voice as endpoint

    monkeypatch.setattr(endpoint, "websocket_available", lambda: False)
    started = await _call("POST", "/session", json={"sdp": "offer", "elevenlabsVoice": SPEAKER})
    assert started.status_code == 200 and "relay" not in started.json()


@pytest.mark.parametrize("body", [
    {"sdp": "offer"},  # an app that predates ElevenLabs voices
    {"sdp": "offer", "elevenlabsVoice": SPEAKER, "mode": "dictation"},
])
async def test_without_an_elevenlabs_call_the_session_is_unchanged(inference, elevenlabs, body):
    _text_only_answer(inference)
    started = await _call("POST", "/session", json=body)
    assert "output_modalities" not in json.loads(inference.seen[-1].content)["session"]
    assert "relay" not in started.json()


async def test_without_audio_an_elevenlabs_call_speaks_in_gpt_live_s_voice(inference, elevenlabs):
    elevenlabs.model = None
    started = await _call("POST", "/session", json={"sdp": "offer", "elevenlabsVoice": SPEAKER})
    assert started.status_code == 200
    assert "output_modalities" not in json.loads(inference.seen[-1].content)["session"]
    assert "relay" not in started.json()


@pytest.mark.parametrize("bad", ["has space", "../x", "x" * 65, ""])
async def test_a_malformed_elevenlabs_voice_is_refused(inference, elevenlabs, bad):
    response = await _call("POST", "/session", json={"sdp": "offer", "elevenlabsVoice": bad})
    assert response.status_code == 422 and inference.seen == []


# ── The speech relay (ENG-6109): this server pipes the app to inference ────


@pytest.fixture
def relay(monkeypatch, elevenlabs):
    """The relay's store fresh, inference's base and credential, and a stand-in upstream socket."""
    from types import SimpleNamespace

    from cowork.services import voice_relay

    voice_relay.reset_store_for_tests()
    monkeypatch.setattr("cowork.api.v1.inference_upstream.upstream", lambda request: ("https://hub.example/v1", "mdb_person"))
    state = SimpleNamespace(connected=[], upstream=None, fail=False)

    class Upstream:
        def __init__(self):
            self.sent = []
            self.replies: asyncio.Queue = asyncio.Queue()
            self.closed = False
            self.close_code = None
            self.close_reason = ""

        async def send(self, text):
            self.sent.append(text)
            frame = json.loads(text)
            if frame["type"] == "text":
                await self.replies.put(json.dumps({"type": "audio", "utterance": frame["utterance"], "audio": "AAAA"}))
            if frame["type"] == "flush":
                await self.replies.put(json.dumps({"type": "done", "utterance": frame["utterance"]}))

        def __aiter__(self):
            return self

        async def __anext__(self):
            reply = await self.replies.get()
            if reply is None:
                raise ConnectionError("upstream dropped")
            if isinstance(reply, tuple):  # inference closes: (code, reason)
                self.close_code, self.close_reason = reply
                raise StopAsyncIteration
            return reply

        async def close(self):
            self.closed = True

    async def connect(url, credential):
        state.connected.append((url, credential))
        if state.fail is True:
            raise OSError("no route")
        if state.fail:
            from websockets.datastructures import Headers
            from websockets.exceptions import InvalidStatus
            from websockets.http11 import Response

            raise InvalidStatus(Response(state.fail, "refused", Headers()))
        state.upstream = Upstream()
        return state.upstream

    real_pipe = voice_relay.pipe
    monkeypatch.setattr(voice_relay, "pipe", lambda ws, claims, cred: real_pipe(ws, claims, cred, connect=connect))
    yield state
    voice_relay.reset_store_for_tests()


import asyncio  # noqa: E402

from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

RELAY_ORIGIN = {"origin": "http://testserver"}


def _relay_client() -> TestClient:
    return TestClient(create_app(), headers={"X-MindsHub-Authorization": BEARER})


def _relay_ticket(client: TestClient, voice_id: str = SPEAKER):
    return client.post("/api/v1/voice/relay/tickets", json={"voice": voice_id})


def test_a_relay_speaks_as_the_person_and_pipes_both_ways(relay):
    client = _relay_client()
    minted = _relay_ticket(client)
    assert minted.status_code == 200, minted.text
    assert minted.headers["cache-control"] == "no-store" and minted.json()["expires_in"] == 60
    ticket = minted.json()["ticket"]

    with client.websocket_connect(f"/api/v1/voice/relay?ticket={ticket}", headers=RELAY_ORIGIN) as ws:
        ws.send_text(json.dumps({"type": "start", "voice": SPEAKER, "model": LIVE, "output_format": "pcm_24000"}))
        ws.send_text(json.dumps({"type": "text", "utterance": "u1", "text": "Hello there"}))
        assert ws.receive_json() == {"type": "audio", "utterance": "u1", "audio": "AAAA"}
        ws.send_text(json.dumps({"type": "flush", "utterance": "u1"}))
        assert ws.receive_json() == {"type": "done", "utterance": "u1"}

    # The person's own credential, server-side, on inference's speech stream.
    assert relay.connected == [("wss://hub.example/v1/audio/speech/stream", "mdb_person")]
    assert [json.loads(f)["type"] for f in relay.upstream.sent] == ["start", "text", "flush"]
    assert relay.upstream.closed
    # The credential never reaches the browser.
    assert "mdb_person" not in minted.text


def test_a_ticket_opens_one_relay_only(relay):
    client = _relay_client()
    ticket = _relay_ticket(client).json()["ticket"]
    with client.websocket_connect(f"/api/v1/voice/relay?ticket={ticket}", headers=RELAY_ORIGIN):
        pass
    for bad in (ticket, "", "nope", ticket.rsplit(".", 1)[0] + ".AAAA"):
        with pytest.raises(WebSocketDisconnect) as closed:
            with client.websocket_connect(f"/api/v1/voice/relay?ticket={bad}", headers=RELAY_ORIGIN) as ws:
                ws.receive_text()
        assert closed.value.code == 4403


def test_a_tampered_seal_key_opens_nothing(relay):
    client = _relay_client()
    stored, key = _relay_ticket(client).json()["ticket"].rsplit(".", 1)
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect(f"/api/v1/voice/relay?ticket={stored}.{key[::-1]}", headers=RELAY_ORIGIN) as ws:
            ws.receive_text()
    assert closed.value.code == 4403 and relay.connected == []


def test_a_foreign_origin_is_refused(relay):
    client = _relay_client()
    ticket = _relay_ticket(client).json()["ticket"]
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect(f"/api/v1/voice/relay?ticket={ticket}", headers={"origin": "https://evil.example"}) as ws:
            ws.receive_text()
    assert closed.value.code == 4403 and relay.connected == []


@pytest.mark.parametrize(("frame", "code"), [
    ({"type": "start", "voice": "otherVoice", "model": LIVE}, "voice_not_allowed"),
    ({"type": "start", "voice": SPEAKER, "model": "pricier-model"}, "model_not_allowed"),
    ({"type": "speak_anything"}, "bad_frame"),
    ({"type": "text", "utterance": "u", "text": "x" * 20_000}, "frame_too_large"),
])
def test_a_frame_outside_the_protocol_closes_the_relay(relay, frame, code):
    client = _relay_client()
    ticket = _relay_ticket(client).json()["ticket"]
    with client.websocket_connect(f"/api/v1/voice/relay?ticket={ticket}", headers=RELAY_ORIGIN) as ws:
        ws.send_text(json.dumps(frame))
        assert ws.receive_json()["code"] == code
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()
    assert closed.value.code == 4400
    assert relay.upstream.sent == []


def test_an_unreachable_inference_is_a_clean_error(relay):
    relay.fail = True
    client = _relay_client()
    ticket = _relay_ticket(client).json()["ticket"]
    with client.websocket_connect(f"/api/v1/voice/relay?ticket={ticket}", headers=RELAY_ORIGIN) as ws:
        assert ws.receive_json() == {"type": "error", "code": "relay_unavailable", "message": "The voice relay isn't available right now."}
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()
    assert closed.value.code == 1011


def test_an_upstream_that_drops_mid_call_is_a_clean_error(relay):
    client = _relay_client()
    ticket = _relay_ticket(client).json()["ticket"]
    with client.websocket_connect(f"/api/v1/voice/relay?ticket={ticket}", headers=RELAY_ORIGIN) as ws:
        ws.send_text(json.dumps({"type": "start", "voice": SPEAKER}))
        relay.upstream.replies.put_nowait(None)
        assert ws.receive_json()["code"] == "relay_unavailable"


def test_an_idle_relay_closes(relay, monkeypatch):
    from cowork.services import voice_relay

    monkeypatch.setattr(voice_relay, "IDLE_S", 0.0)
    client = _relay_client()
    ticket = _relay_ticket(client).json()["ticket"]
    with client.websocket_connect(f"/api/v1/voice/relay?ticket={ticket}", headers=RELAY_ORIGIN) as ws:
        assert ws.receive_json()["code"] == "idle_timeout"
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()
    # The one close the app should answer by quietly reconnecting.
    assert closed.value.code == 1000


@pytest.mark.parametrize("why", ["zdr", "no_model", "no_websocket"])
def test_a_ticket_needs_zdr_off_audio_and_the_websocket(relay, elevenlabs, zdr, monkeypatch, why):
    import cowork.api.v1.endpoints.voice as endpoint

    if why == "zdr":
        zdr.on = True
    elif why == "no_model":
        elevenlabs.model = None
    else:
        monkeypatch.setattr(endpoint, "websocket_available", lambda: False)
    response = _relay_ticket(_relay_client())
    assert response.status_code == {"zdr": 403, "no_model": 403, "no_websocket": 404}[why]


def test_a_malformed_voice_gets_no_ticket(relay):
    assert _relay_ticket(_relay_client(), "../x").status_code == 422


@pytest.mark.parametrize("method", ["GET", "POST", "PUT", "DELETE"])
def test_no_http_route_answers_on_the_relay_path(method):
    """The cloud Ingress for /api/v1/voice/relay has no auth-url, as the realtime socket's hasn't."""
    response = _relay_client().request(method, "/api/v1/voice/relay")
    assert response.status_code in (404, 405)


@pytest.mark.parametrize("status", [401, 402, 403, 429])
def test_inference_refusing_the_handshake_closes_with_its_code(relay, status):
    relay.fail = status
    client = _relay_client()
    ticket = _relay_ticket(client).json()["ticket"]
    with client.websocket_connect(f"/api/v1/voice/relay?ticket={ticket}", headers=RELAY_ORIGIN) as ws:
        assert ws.receive_json()["code"] == f"upstream_{status}"
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()
    assert closed.value.code == 4000 + status


def test_inference_s_own_close_reaches_the_app_unchanged(relay):
    client = _relay_client()
    ticket = _relay_ticket(client).json()["ticket"]
    with client.websocket_connect(f"/api/v1/voice/relay?ticket={ticket}", headers=RELAY_ORIGIN) as ws:
        ws.send_text(json.dumps({"type": "start", "voice": SPEAKER}))
        relay.upstream.replies.put_nowait((4402, "insufficient_balance"))
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()
    assert (closed.value.code, closed.value.reason) == (4402, "insufficient_balance")


async def test_without_the_websocket_a_call_never_goes_text_only_and_status_offers_no_elevenlabs(
    inference, elevenlabs, monkeypatch,
):
    """A text-only session with no relay to speak it would be a silent call."""
    import cowork.api.v1.endpoints.voice as endpoint

    monkeypatch.setattr(endpoint, "websocket_available", lambda: False)
    _text_only_answer(inference)
    started = await _call("POST", "/session", json={"sdp": "offer", "elevenlabsVoice": SPEAKER})
    assert "output_modalities" not in json.loads(inference.seen[-1].content)["session"]
    assert "relay" not in started.json()
    inference.answer = httpx.Response(400, json={})
    status = (await _call("GET", "/status")).json()
    assert status["available"] is True and status["elevenlabsVoices"] == []
    assert elevenlabs.asked_list == 0


def _close_of(client, ticket, *frames):
    """The error frame (or None) and close code the app gets."""
    with client.websocket_connect(f"/api/v1/voice/relay?ticket={ticket}", headers=RELAY_ORIGIN) as ws:
        for frame in frames:
            ws.send_text(json.dumps(frame))
        error = None
        while True:
            try:
                message = ws.receive_json()
            except WebSocketDisconnect as closed:
                return error, closed.code
            if message.get("type") == "error":
                error = message["code"]


def test_no_real_failure_closes_with_a_bare_1000(relay, monkeypatch):
    """The app reads a clean 1000 as idle and reconnects quietly, so each
    failure must say itself: an error frame and a 4xxx or 1011 close."""
    from cowork.services import voice_relay

    client = _relay_client()
    seen = {}
    relay.fail = True
    seen["unreachable"] = _close_of(client, _relay_ticket(client).json()["ticket"])
    relay.fail = 402
    seen["refused"] = _close_of(client, _relay_ticket(client).json()["ticket"])
    relay.fail = False
    seen["bad_frame"] = _close_of(client, _relay_ticket(client).json()["ticket"], {"type": "nope"})
    monkeypatch.setattr(voice_relay, "MAX_RELAY_S", 0.0)
    seen["too_long"] = _close_of(client, _relay_ticket(client).json()["ticket"])
    for why, (error, code) in seen.items():
        assert code != 1000 and (code >= 4000 or code == 1011), (why, code)
        assert error is not None, why
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect("/api/v1/voice/relay?ticket=spent.key", headers=RELAY_ORIGIN) as ws:
            ws.receive_text()
    assert closed.value.code == 4403
