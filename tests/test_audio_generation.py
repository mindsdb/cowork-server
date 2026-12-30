"""Generated audio for videos (ENG-6108): the audio roles and the music
switch, the catalog's `kind: "audio"` rows, the remembered voice, how it all
reaches anton and its scratchpads, zero data retention, and the voice picker's
routes against a stand-in for inference's audio API.

Model and voice ids here are made up: the catalog and the voice list decide the real ones.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from cowork.common.settings import user_settings as us
from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.user_settings import Provider, UserSettings
from cowork.services import audio_generation as ag
from cowork.services.mindshub_zdr import ZdrState
from _async_stub import awaitable
from test_video_generation import _fetch, CHAT

TUNE = "tune-music-1"
TUNE_2 = "tune-music-2"
BANG = "bang-sfx-1"
SAY = "say-voice-1"
AUDIO_CATALOG = json.dumps({TUNE: True, TUNE_2: True, BANG: True, SAY: True})
ROLE_DEFAULTS = json.dumps({"music": TUNE, "sound_effects": BANG, "voiceover": SAY})
VOICE = "voiceAbc123"
SAMPLE = "https://storage.googleapis.com/eleven-public-prod/premade/voices/voiceAbc123/sample.mp3"


def _minds(**kw) -> UserSettings:
    return UserSettings(
        _env_file=None,
        planning_provider=Provider.MINDS_CLOUD,
        coding_provider=Provider.MINDS_CLOUD,
        minds_api_key=SecretStr("mdb_test"),
        **kw,
    )


def _with_audio(**kw) -> UserSettings:
    return _minds(
        minds_audio_model_enabled=kw.pop("enabled", AUDIO_CATALOG),
        minds_role_defaults=kw.pop("defaults", ROLE_DEFAULTS),
        **kw,
    )


# ── The roles, the switch and the voice ──────────────────────────────


def test_no_audio_model_until_the_catalog_lists_one():
    assert _minds().audio_models_for_agent == {}
    assert _minds(music_model=TUNE).audio_models_for_agent == {}


def test_each_role_follows_the_catalog_and_the_music_pick_wins():
    assert _with_audio().audio_models_for_agent == {"music": TUNE, "sound_effects": BANG, "voiceover": SAY}
    assert _with_audio(music_model=TUNE_2).audio_models_for_agent["music"] == TUNE_2
    # A retired pick falls back to the declared default.
    assert _with_audio(music_model="gone").audio_models_for_agent["music"] == TUNE


def test_a_locked_restricted_or_zdr_blocked_model_is_left_out():
    locked = json.dumps({TUNE: True, BANG: False, SAY: True})
    assert "sound_effects" not in _with_audio(enabled=locked).audio_models_for_agent
    blocked = _with_audio(minds_model_zdr_blocked=json.dumps([SAY]))
    assert "voiceover" not in blocked.audio_models_for_agent


def test_the_music_switch_and_the_gateway_turn_audio_off():
    assert _with_audio(music_generation_enabled=False).audio_models_for_agent == {}
    # Video's own switch leaves audio alone.
    assert _with_audio(video_generation_enabled=False).audio_models_for_agent != {}
    anthropic = UserSettings(
        _env_file=None, planning_provider=Provider.ANTHROPIC, coding_provider=Provider.ANTHROPIC,
        router_provider=Provider.ANTHROPIC, anthropic_api_key=SecretStr("sk-ant-test"),
        minds_audio_model_enabled=AUDIO_CATALOG, minds_role_defaults=ROLE_DEFAULTS,
    )
    assert anthropic.audio_models_for_agent == {}


def test_the_scopes_of_the_new_settings():
    assert us.setting_is_org_scoped("music_generation_enabled")
    assert us.setting_is_org_scoped("minds_audio_model_enabled")
    assert us.setting_is_operator_pinned("music_model")
    # The voice is the person's own.
    assert not us.setting_is_org_scoped("voiceover_voice_id")
    assert not us.setting_is_operator_pinned("voiceover_voice_id")


@pytest.mark.parametrize("voice_id", ["has space", "a/b", "x" * 65, "ünï"])
def test_a_voice_id_off_the_voice_list_shape_is_refused(voice_id):
    with pytest.raises(ValidationError):
        _minds(voiceover_voice_id=voice_id)


def test_the_remembered_voice():
    assert _minds().voiceover_voice is None
    chosen = _minds(voiceover_voice_id=VOICE, voiceover_voice_name="  Ava \n Warm ")
    assert chosen.voiceover_voice == {"id": VOICE, "name": "Ava Warm"}


def test_the_agent_env_names_each_model_and_the_voice():
    env = _with_audio(voiceover_voice_id=VOICE, voiceover_voice_name="Ava").audio_agent_env()
    assert env == {
        "ANTON_AUDIO_MUSIC_MODEL": TUNE, "ANTON_AUDIO_SFX_MODEL": BANG, "ANTON_AUDIO_VOICEOVER_MODEL": SAY,
        "ANTON_VOICEOVER_VOICE": VOICE, "ANTON_VOICEOVER_VOICE_NAME": "Ava",
    }
    assert _minds(voiceover_voice_id=VOICE).audio_agent_env() == {}


# ── The catalog ──────────────────────────────────────────────────────


def test_audio_rows_are_listed_apart_and_claim_only_the_audio_roles(monkeypatch):
    listing, asked = _fetch(monkeypatch, {
        "": (200, [{"id": "sonnet", "kind": "chat", "default_for": ["music", "planning"]}]),
        "?kind=audio": (200, [
            {"id": TUNE, "kind": "audio", "enabled": True, "default_for": ["music", "planning"]},
            {"id": BANG, "kind": "audio", "default_for": ["sound_effects", "video"]},
            {"id": SAY, "kind": "audio", "enabled": False, "disabled_reason": "zdr_restricted",
             "default_for": ["voiceover"]},
        ]),
    })
    assert "?kind=audio" in asked
    assert listing.ids == ["sonnet"]
    assert dict(listing.audio_models) == {TUNE: True, BANG: True, SAY: False}
    assert listing.role_defaults["music"] == TUNE and listing.role_defaults["planning"] == "sonnet"
    assert listing.role_defaults["sound_effects"] == BANG and "video" not in listing.role_defaults
    assert listing.disabled_reasons[SAY] == "zdr_restricted"


@pytest.mark.parametrize("answer", [(404, []), httpx.ConnectError("down")])
def test_a_failed_audio_fetch_leaves_audio_unknown(monkeypatch, answer):
    listing, _ = _fetch(monkeypatch, {"": CHAT, "?kind=audio": answer})
    assert listing.ids == ["sonnet"] and dict(listing.audio_models) == {} and listing.audios_known is False


def test_a_music_pick_is_checked_against_the_audio_models():
    from cowork.services import providers
    from cowork.services.providers import MindsModelListing

    listing = MindsModelListing(["sonnet"], {}, {}, {}, {}, {}, {}, {}, {}, {}, audio_models={TUNE: True})
    assert providers._generating_model_rejection(TUNE, listing, "audio") is None
    assert "not a audio model" in providers._generating_model_rejection("sonnet", listing, "audio")


# ── Availability and zero data retention ─────────────────────────────


@pytest.mark.parametrize(("settings", "reason"), [
    (_with_audio(music_generation_enabled=False), "audio_disabled"),
    (_minds(), "no_audio_model"),
    (_with_audio(minds_model_zdr_blocked=json.dumps([TUNE, BANG, SAY])), "zdr_restricted"),
    (_with_audio(), None),
])
def test_the_settings_reason(settings, reason):
    assert ag.settings_reason(settings) == reason


@pytest.mark.parametrize(("zdr", "reason"), [
    (ZdrState.OFF, None), (ZdrState.ON, "zdr_restricted"), (ZdrState.UNKNOWN, "zdr_unknown"),
])
async def test_availability_reads_zero_data_retention(zdr, reason):
    settings = _with_audio(voiceover_voice_id=VOICE, voiceover_voice_name="Ava")
    body = await ag.audio_availability(settings, scope=None, zdr_state=zdr)
    assert body["reason"] == reason and body["voice"] == {"id": VOICE, "name": "Ava"}
    assert body["models"] == ({"music": TUNE, "sound_effects": BANG, "voiceover": SAY} if reason is None else {})


# ── Handing it to anton and its scratchpads ──────────────────────────


def _anton():
    from pydantic_settings import BaseSettings

    class AntonWithAudio(BaseSettings):
        model_config = {"env_prefix": "ANTON_", "extra": "ignore"}
        planning_model: str = "default-planning"
        music_model: str | None = None
        sound_effects_model: str | None = None
        voiceover_model: str | None = None
        voiceover_voice: str | None = None
        voiceover_voice_name: str | None = None

    return AntonWithAudio()


def test_anton_gets_the_audio_models_and_the_voice():
    from cowork.harnesses.anton_harness.harness import _overlay_user_settings

    a = _anton()
    applied = _overlay_user_settings(a, _with_audio(voiceover_voice_id=VOICE, voiceover_voice_name="Ava"))
    assert {"music_model", "sound_effects_model", "voiceover_model", "voiceover_voice", "voiceover_voice_name"} <= set(applied)
    assert a.voiceover_voice_name == "Ava"
    assert (a.music_model, a.sound_effects_model, a.voiceover_model, a.voiceover_voice) == (TUNE, BANG, SAY, VOICE)


@pytest.mark.parametrize("zdr", [ZdrState.ON, ZdrState.UNKNOWN])
def test_anton_gets_no_audio_model_under_zero_data_retention(zdr):
    from cowork.harnesses.anton_harness.harness import _overlay_user_settings

    a = _anton()
    applied = _overlay_user_settings(a, _with_audio(voiceover_voice_id=VOICE), zdr=zdr)
    assert not {"music_model", "voiceover_voice"} & set(applied) and a.music_model is None


def test_the_pool_hands_its_pads_the_audio_models(monkeypatch):
    from cowork.services import scratchpad_runtime

    env = scratchpad_runtime._resolve_video_env(_with_audio(voiceover_voice_id=VOICE))
    assert env["ANTON_AUDIO_MUSIC_MODEL"] == TUNE and env["ANTON_VOICEOVER_VOICE"] == VOICE


# ── The voice picker's routes ────────────────────────────────────────


class _Inference:
    """Inference's audio API and ElevenLabs' bucket, stood in for."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.voices = {"voices": [
            {"voice_id": VOICE, "name": "Ava", "labels": {"accent": "american", "gender": "female"},
             "description": "warm, confident", "category": "premade", "preview_url": SAMPLE},
            {"voice_id": "voiceNoSample", "name": "Bo", "preview_url": "https://evil.example/x.mp3"},
            {"voice_id": "bad id", "name": "Skipped"},
        ]}
        self.speech = b"ID3" + b"s" * 100
        self.sample = b"ID3" + b"p" * 50
        self.sample_status = 200

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.host == "storage.googleapis.com":
            return httpx.Response(self.sample_status, content=self.sample, headers={"content-type": "audio/mpeg"})
        if request.url.path == "/v1/audio/voices":
            return httpx.Response(200, json=self.voices)
        if request.url.path == "/v1/audio/speech":
            return httpx.Response(200, stream=httpx.ByteStream(self.speech), headers={"content-type": "audio/mpeg"})
        return httpx.Response(404, json={"error": {"code": "not_found"}})


@pytest.fixture
def inference(monkeypatch):
    from cowork.api.v1.endpoints import audio

    fake = _Inference()
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: fake.handler(request)))
    monkeypatch.setattr(audio, "get_proxy_client", lambda: client)
    monkeypatch.setattr("cowork.api.v1.inference_upstream.upstream", lambda request: ("https://hub.example/v1", "mdb_person"))
    monkeypatch.setattr(ag, "_voices", {})
    monkeypatch.setattr(ag, "_samples", {})
    monkeypatch.setattr(ag, "_local_previews", None)
    return fake


@pytest.fixture
def audio_settings(monkeypatch):
    from cowork.services import mindshub_zdr

    holder = SimpleNamespace(settings=_with_audio(voiceover_voice_id=VOICE, voiceover_voice_name="Ava"), zdr=ZdrState.OFF)
    monkeypatch.setattr("cowork.api.v1.inference_upstream.load_settings", awaitable(lambda scope: holder.settings))
    monkeypatch.setattr(mindshub_zdr, "zdr_state_for", awaitable(lambda **_k: holder.zdr))
    return holder


@pytest.fixture
def client(monkeypatch):
    from cowork.server import create_app

    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    yield TestClient(create_app())
    get_app_settings.cache_clear()


def test_availability_route(client, audio_settings):
    body = client.get("/api/v1/audio/availability").json()
    assert body["available"] is True and body["models"]["voiceover"] == SAY
    audio_settings.zdr = ZdrState.ON
    assert client.get("/api/v1/audio/availability").json()["reason"] == "zdr_restricted"


def test_the_voice_list_hides_sample_urls_and_is_kept(client, audio_settings, inference):
    first = client.get("/api/v1/audio/voices").json()
    second = client.get("/api/v1/audio/voices").json()

    assert first == second == {"voices": [
        {"id": VOICE, "name": "Ava", "description": "warm, confident", "category": "premade",
         "labels": {"accent": "american", "gender": "female"}, "hasSample": True},
        {"id": "voiceNoSample", "name": "Bo", "labels": {}, "hasSample": False},
    ], "voice": {"id": VOICE, "name": "Ava"}}
    (asked,) = inference.requests
    assert asked.headers["authorization"] == "Bearer mdb_person"


def test_a_preview_speaks_the_line_with_the_voiceover_model(client, audio_settings, inference):
    response = client.post(f"/api/v1/audio/voices/{VOICE}/preview", json={"text": "  Meet   Acme. "})

    assert response.status_code == 200, response.text
    assert response.content == inference.speech and response.headers["content-type"] == "audio/mpeg"
    assert response.headers["x-content-type-options"] == "nosniff"
    (sent,) = inference.requests
    assert sent.headers["authorization"] == "Bearer mdb_person"
    assert json.loads(sent.content) == {"model": SAY, "input": "Meet Acme.", "voice": VOICE, "response_format": "mp3"}


def test_a_preview_is_capped_and_rate_limited(client, audio_settings, inference, monkeypatch):
    too_long = client.post(f"/api/v1/audio/voices/{VOICE}/preview", json={"text": "a" * (ag.MAX_PREVIEW_CHARS + 1)})
    assert too_long.status_code == 422 and too_long.json()["detail"]["code"] == "preview_too_long"
    monkeypatch.setattr(ag, "PREVIEW_LIMIT", 2)
    statuses = [client.post(f"/api/v1/audio/voices/{VOICE}/preview", json={"text": "Hi"}).status_code for _ in range(3)]
    assert statuses == [200, 200, 429]
    assert len(inference.requests) == 2


def test_a_preview_larger_than_a_clip_is_refused(client, audio_settings, inference, monkeypatch):
    monkeypatch.setattr(ag, "MAX_PREVIEW_BYTES", 10)
    assert client.post(f"/api/v1/audio/voices/{VOICE}/preview", json={"text": "Hi"}).status_code == 502


@pytest.mark.parametrize(("zdr", "reason"), [(ZdrState.ON, "zdr_restricted"), (ZdrState.UNKNOWN, "zdr_unknown")])
def test_zero_data_retention_refuses_every_picker_route(client, audio_settings, inference, zdr, reason):
    audio_settings.zdr = zdr
    for response in (
        client.get("/api/v1/audio/voices"),
        client.post(f"/api/v1/audio/voices/{VOICE}/preview", json={"text": "Hi"}),
        client.get(f"/api/v1/audio/voices/{VOICE}/sample"),
    ):
        assert response.status_code == 403 and response.json()["detail"]["code"] == reason
    assert inference.requests == []


def test_the_music_switch_refuses_every_picker_route(client, audio_settings, inference):
    audio_settings.settings = _with_audio(music_generation_enabled=False)
    response = client.post(f"/api/v1/audio/voices/{VOICE}/preview", json={"text": "Hi"})
    assert response.status_code == 403 and response.json()["detail"]["code"] == "audio_disabled"


def test_a_sample_comes_from_the_listed_url_on_elevenlabs_bucket_only(client, audio_settings, inference):
    response = client.get(f"/api/v1/audio/voices/{VOICE}/sample")
    assert response.status_code == 200 and response.content == inference.sample
    assert [r.url.host for r in inference.requests] == ["hub.example", "storage.googleapis.com"]
    # Kept: the second play asks nobody.
    assert client.get(f"/api/v1/audio/voices/{VOICE}/sample").status_code == 200
    assert len(inference.requests) == 2
    # A voice whose listed URL is off the bucket, or an unknown voice, has no sample.
    assert client.get("/api/v1/audio/voices/voiceNoSample/sample").status_code == 404
    assert client.get("/api/v1/audio/voices/unknownVoice/sample").status_code == 404
    assert all(r.url.host != "evil.example" for r in inference.requests)


def test_a_redirected_sample_is_not_followed(client, audio_settings, inference):
    inference.sample_status = 302
    assert client.get(f"/api/v1/audio/voices/{VOICE}/sample").status_code == 502
    assert [r.url.host for r in inference.requests].count("storage.googleapis.com") == 1


@pytest.mark.parametrize(("url", "allowed"), [
    (SAMPLE, True),
    ("http://storage.googleapis.com/eleven-public-prod/a.mp3", False),
    ("https://storage.googleapis.com/someone-else/a.mp3", False),
    ("https://storage.googleapis.com:8443/eleven-public-prod/a.mp3", False),
    ("https://user:pw@storage.googleapis.com/eleven-public-prod/a.mp3", False),
    ("https://storage.googleapis.com/eleven-public-prod/../other/a.mp3", False),
    ("https://storage.googleapis.com.evil.example/eleven-public-prod/a.mp3", False),
    ("https://169.254.169.254/eleven-public-prod/a.mp3", False),
])
def test_only_elevenlabs_public_bucket_is_fetched(url, allowed):
    assert ag.sample_url_allowed(url) is allowed


def test_a_bad_voice_id_never_reaches_inference(client, audio_settings, inference):
    response = client.post("/api/v1/audio/voices/..%2F..%2Fx/preview", json={"text": "Hi"})
    assert response.status_code in (404, 422)
    assert inference.requests == []


def test_an_audio_row_may_claim_the_calls_live_voice_and_anton_never_gets_it(monkeypatch):
    listing, _ = _fetch(monkeypatch, {
        "": (200, [{"id": "sonnet", "kind": "chat", "default_for": ["live_voice"]}]),
        "?kind=audio": (200, [{"id": "flash-1", "kind": "audio", "enabled": True, "default_for": ["live_voice"]}]),
    })
    assert listing.role_defaults["live_voice"] == "flash-1"
    settings = _with_audio(
        enabled=json.dumps({**json.loads(AUDIO_CATALOG), "flash-1": True}),
        defaults=json.dumps({**json.loads(ROLE_DEFAULTS), "live_voice": "flash-1"}),
    )
    assert settings.audio_model_for("live_voice") == "flash-1"
    assert "live_voice" not in settings.audio_models_for_agent
    assert "flash-1" not in settings.audio_agent_env().values()


def test_each_audio_model_s_roles_are_kept_for_the_music_list(monkeypatch):
    listing, _ = _fetch(monkeypatch, {"": CHAT, "?kind=audio": (200, [
        {"id": TUNE, "kind": "audio", "default_for": ["music"]},
        {"id": TUNE_2, "kind": "audio", "roles": ["music"]},
        {"id": SAY, "kind": "audio", "roles": ["voiceover", "planning"], "default_for": ["live_voice"]},
        {"id": BANG, "kind": "audio"},
    ])})
    assert dict(listing.audio_roles) == {
        TUNE: ("music",), TUNE_2: ("music",), SAY: ("voiceover", "live_voice"), BANG: (),
    }
    assert [m for m in listing.audio_models if "music" in listing.audio_roles[m]] == [TUNE, TUNE_2]
