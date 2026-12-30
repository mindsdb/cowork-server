"""Video generation (ENG-6075): the video role, its profile, the catalog, how
the model reaches anton and its scratchpads, zero data retention, and the
generate-clip routes against a stand-in for inference's video API.

Model ids here are made up: the catalog decides the real ones.
"""
from __future__ import annotations

import asyncio
import base64
import json
import subprocess
from collections import OrderedDict
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from cowork.common.settings import user_settings as us
from cowork.common.settings.app_settings import MINDS_FREE_MODEL, get_app_settings
from cowork.common.settings.user_settings import Provider, UserSettings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.services import providers
from cowork.services import video_generation as vg
from cowork.services.mindshub_zdr import ZdrState
from cowork.services.providers import MindsModelListing
from _async_stub import awaitable
from _fakes import FakeRequest, units_on_engine
from draft_host_support import make_artifact

REEL = "reel-video-1"
LOOP = "loop-video-2"
VIDEO_CATALOG = json.dumps({REEL: True, LOOP: True})


def _minds(**kw) -> UserSettings:
    return UserSettings(
        _env_file=None,
        planning_provider=Provider.MINDS_CLOUD,
        coding_provider=Provider.MINDS_CLOUD,
        minds_api_key=SecretStr("mdb_test"),
        **kw,
    )


def _with_video(**kw) -> UserSettings:
    return _minds(
        minds_video_model_enabled=kw.pop("enabled", VIDEO_CATALOG),
        minds_role_defaults=json.dumps({"video": REEL}),
        **kw,
    )


# ── The setting and its profile ──────────────────────────────────────


def test_the_profile_defaults():
    assert _minds().video_profile() == {"duration": 10, "ratio": "16:9", "resolution": "720p", "moderation": "auto"}


@pytest.mark.parametrize("field,value", [
    ("video_duration", 3), ("video_duration", 31), ("video_ratio", "2:1"),
    ("video_resolution", "4k"), ("video_moderation", "off"),
])
def test_a_profile_value_outside_its_choices_is_refused(field, value):
    with pytest.raises(ValidationError):
        _minds(**{field: value})


@pytest.mark.parametrize("ratio", ["16:9", "9:16", "4:3", "3:4", "1:1", "21:9"])
def test_every_ratio_is_accepted(ratio):
    assert _minds(video_ratio=ratio, video_moderation="low").video_ratio == ratio


def test_no_video_model_until_the_catalog_lists_one():
    # Nothing compiled in: without a listed video model there is none.
    assert _minds().resolved_video_model is None
    assert _minds().video_model_for_agent is None
    assert _minds(video_model=REEL).video_model_for_agent is None


def test_the_catalogs_declared_default_is_the_video_model():
    assert _with_video().video_model_for_agent == REEL


def test_a_pick_wins_while_listed_and_a_retired_one_falls_back():
    assert _with_video(video_model=LOOP).video_model_for_agent == LOOP
    assert _with_video(video_model="gone-video").video_model_for_agent == REEL


def test_a_locked_or_restricted_model_is_not_handed_over():
    assert _with_video(video_model=LOOP, enabled=json.dumps({REEL: True, LOOP: False})).video_model_for_agent is None
    locked_default = json.dumps({REEL: False, LOOP: True})
    # A locked declared default moves to an enabled one.
    assert _with_video(enabled=locked_default).video_model_for_agent == LOOP


def test_the_org_switch_and_the_gateway_turn_video_off():
    assert _with_video(video_generation_enabled=False).video_model_for_agent is None
    anthropic = UserSettings(
        _env_file=None, planning_provider=Provider.ANTHROPIC, coding_provider=Provider.ANTHROPIC,
        router_provider=Provider.ANTHROPIC, anthropic_api_key=SecretStr("sk-ant-test"),
        minds_video_model_enabled=VIDEO_CATALOG, minds_role_defaults=json.dumps({"video": REEL}),
    )
    assert anthropic.video_model_for_agent is None


def test_the_org_switch_is_org_scoped_and_the_video_model_is_pinnable():
    assert us.setting_is_org_scoped("video_generation_enabled")
    assert us.setting_is_org_scoped("minds_video_model_enabled")
    assert us.setting_is_operator_pinned("video_model")


def test_the_agent_env_names_the_model_and_profile():
    env = _with_video(video_ratio="9:16", video_duration=6).video_agent_env()
    assert env == {
        "ANTON_VIDEO_MODEL": REEL, "ANTON_SCRATCHPAD_VIDEO_MODEL": REEL, "ANTON_VIDEO_DURATION": "6",
        "ANTON_VIDEO_RATIO": "9:16", "ANTON_VIDEO_RESOLUTION": "720p", "ANTON_VIDEO_MODERATION": "auto",
    }
    assert _minds().video_agent_env() == {}


# ── The catalog ──────────────────────────────────────────────────────


def _fetch(monkeypatch, by_query):
    asked = []

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, **kw):
            query = url.partition("/models/")[2]
            asked.append(query)
            answer = by_query.get(query, (200, []))
            if isinstance(answer, Exception):
                raise answer
            status, rows = answer
            return type("R", (), {"status_code": status, "json": staticmethod(lambda: {"data": rows})})()

    monkeypatch.setattr(providers.httpx, "AsyncClient", _Client)
    providers._minds_models_cache.clear()
    listing = asyncio.run(providers.fetch_minds_models("https://api.mindshub.ai", "mdb_test", mindshub=True))
    return listing, asked


CHAT = (200, [{"id": "sonnet", "kind": "chat", "enabled": True}])


def test_video_rows_are_listed_apart_from_the_chat_models(monkeypatch):
    listing, asked = _fetch(monkeypatch, {
        "": CHAT,
        "?kind=video": (200, [
            {"id": REEL, "kind": "video", "enabled": True, "default_for": ["video"]},
            {"id": LOOP, "kind": "video", "enabled": False, "disabled_reason": "zdr_restricted"},
            {"id": "stray", "kind": "chat"},
        ]),
    })
    assert "?kind=video" in asked
    assert listing.ids == ["sonnet"]
    assert dict(listing.video_models) == {REEL: True, LOOP: False}
    assert listing.videos_known is True
    assert listing.role_defaults.get("video") == REEL
    assert listing.disabled_reasons[LOOP] == "zdr_restricted"


def test_only_a_video_row_may_claim_the_video_role(monkeypatch):
    listing, _ = _fetch(monkeypatch, {
        "": (200, [{"id": "sonnet", "kind": "chat", "default_for": ["video", "planning"]}]),
        "?kind=video": (200, [{"id": REEL, "kind": "video", "default_for": ["planning", "image", "video"]}]),
    })
    assert listing.role_defaults.get("video") == REEL
    assert listing.role_defaults.get("planning") == "sonnet"
    assert "image" not in listing.role_defaults


@pytest.mark.parametrize("answer", [(404, []), (500, []), httpx.ConnectError("down")])
def test_a_failed_video_fetch_leaves_video_unknown_not_the_listing_failed(monkeypatch, answer):
    listing, _ = _fetch(monkeypatch, {"": CHAT, "?kind=video": answer})
    assert listing.ids == ["sonnet"]
    assert dict(listing.video_models) == {}
    assert listing.videos_known is False


def test_a_listing_built_without_video_fields_still_builds():
    # Positional construction (as tests and older call sites do) keeps working.
    listing = MindsModelListing(["sonnet"], {}, {}, {}, {}, {}, {}, {}, {}, {})
    assert dict(listing.video_models) == {} and listing.videos_known is True


def test_a_video_pick_is_checked_against_the_video_models():
    listing = MindsModelListing(["sonnet"], {}, {"sonnet": True}, {}, {}, {}, {}, {}, {}, {},
                                video_models={REEL: True})
    assert providers._generating_model_rejection(REEL, listing, "video") is None
    assert "not a video model" in providers._generating_model_rejection("sonnet", listing, "video")
    unknown = listing._replace(video_models={}, videos_known=False)
    assert providers._generating_model_rejection("anything", unknown, "video") is None


@pytest.fixture()
def session(monkeypatch):
    import cowork.models.setting  # noqa: F401

    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    units_on_engine(monkeypatch, engine)
    with Session(engine) as s:
        yield s


def _listing(video_models, *, videos_known=True, role_defaults=None):
    return MindsModelListing(
        [MINDS_FREE_MODEL, "sonnet"], {}, {MINDS_FREE_MODEL: True, "sonnet": True}, {}, {}, {},
        role_defaults or {}, {}, {}, {}, video_models=video_models, videos_known=videos_known,
    )


def test_the_video_map_is_stored_and_a_failed_video_fetch_keeps_it(session):
    from cowork.services.settings import SettingService

    assert providers.persist_video_model_map(session, LOCAL_SCOPE, "{}", _listing({REEL: True}))
    session.commit()
    stored = SettingService(session, LOCAL_SCOPE).load().minds_video_model_enabled
    assert json.loads(stored) == {REEL: True}
    assert providers.persist_video_model_map(session, LOCAL_SCOPE, stored, _listing({}, videos_known=False)) is False
    # A good catalog that stops listing video models empties it.
    assert providers.persist_video_model_map(session, LOCAL_SCOPE, stored, _listing({}))
    session.commit()
    assert json.loads(SettingService(session, LOCAL_SCOPE).load().minds_video_model_enabled) == {}


def _picker(session, monkeypatch, listing, zdr=ZdrState.OFF) -> dict:
    from cowork.api.v1.endpoints import settings as ep
    from cowork.services import mindshub_zdr
    from cowork.services.settings import SettingService

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        return listing

    monkeypatch.setattr(ep, "fetch_minds_models", fake_fetch)
    monkeypatch.setattr(mindshub_zdr, "zdr_state_for", awaitable(lambda **_k: zdr))
    SettingService(session, LOCAL_SCOPE).upsert_setting("minds_api_key", "mdb_desktop")
    return asyncio.run(ep.recommended_models(FakeRequest(), LOCAL_SCOPE))


def test_settings_lists_the_video_models_and_says_video_is_available(session, monkeypatch):
    payload = _picker(session, monkeypatch, _listing({REEL: True, LOOP: True}, role_defaults={"video": REEL}))

    assert payload["videoModels"] == [REEL, LOOP]
    assert payload["videoModelDefault"] == REEL
    assert REEL not in payload["recommendedModels"]["minds-cloud"]
    video = payload["video"]
    assert video["available"] is True and video["reason"] is None and video["model"] == REEL
    assert video["profile"]["ratio"] == "16:9"
    assert video["choices"]["duration"] == {"min": 4, "max": 30}
    assert video["choices"]["ratios"] == ["16:9", "9:16", "4:3", "3:4", "1:1", "21:9"]


def test_settings_says_why_under_zero_data_retention(session, monkeypatch):
    payload = _picker(session, monkeypatch, _listing({REEL: True}, role_defaults={"video": REEL}), zdr=ZdrState.ON)

    assert payload["video"]["available"] is False
    assert payload["video"]["reason"] == "zdr_restricted"
    assert "zero data retention" in payload["video"]["message"]
    assert payload["video"]["model"] is None


def test_settings_says_why_with_no_video_model(session, monkeypatch):
    payload = _picker(session, monkeypatch, _listing({}))

    assert payload["videoModels"] == [] and "videoModelDefault" not in payload
    assert payload["video"]["reason"] == "no_video_model"


def test_a_failed_video_fetch_shows_the_stored_video_models(session, monkeypatch):
    from cowork.services.settings import SettingService

    SettingService(session, LOCAL_SCOPE).upsert_setting("minds_video_model_enabled", json.dumps({LOOP: True}))
    payload = _picker(session, monkeypatch, _listing({}, videos_known=False))
    assert payload["videoModels"] == [LOOP]


# ── Availability ─────────────────────────────────────────────────────


@pytest.mark.parametrize("settings,zdr,reason", [
    (_with_video(video_generation_enabled=False), ZdrState.OFF, "video_disabled"),
    (_minds(), ZdrState.OFF, "no_video_model"),
    (_with_video(), ZdrState.ON, "zdr_restricted"),
    (_with_video(), ZdrState.UNKNOWN, "zdr_unknown"),
    (_with_video(), ZdrState.OFF, None),
])
def test_the_reason_video_is_refused(monkeypatch, settings, zdr, reason):
    from cowork.services import mindshub_zdr

    monkeypatch.setattr(mindshub_zdr, "zdr_state_for", awaitable(lambda **_k: zdr))
    assert asyncio.run(vg.video_reason(settings, scope=LOCAL_SCOPE)) == reason


def test_zero_data_retention_is_not_asked_when_the_settings_already_refuse(monkeypatch):
    from cowork.services import mindshub_zdr

    asked = []
    monkeypatch.setattr(mindshub_zdr, "zdr_state_for", awaitable(lambda **_k: asked.append(1) or ZdrState.OFF))
    assert asyncio.run(vg.video_reason(_minds(), scope=LOCAL_SCOPE)) == "no_video_model"
    assert asked == []


def test_an_unreadable_zero_data_retention_answer_refuses(monkeypatch):
    from cowork.services import mindshub_zdr

    async def boom(**_k):
        raise RuntimeError("down")

    monkeypatch.setattr(mindshub_zdr, "zdr_state_for", boom)
    assert asyncio.run(vg.video_reason(_with_video(), scope=LOCAL_SCOPE)) == "zdr_unknown"


# ── Handing it to anton and its scratchpads ──────────────────────────




def _anton():
    from pydantic_settings import BaseSettings

    class AntonWithVideo(BaseSettings):
        model_config = {"env_prefix": "ANTON_", "extra": "ignore"}
        planning_model: str = "default-planning"
        video_model: str | None = None
        video_duration: int | None = None
        video_ratio: str | None = None
        video_resolution: str | None = None
        video_moderation: str | None = None

    return AntonWithVideo()


def test_anton_gets_the_video_model_and_profile():
    from cowork.harnesses.anton_harness.harness import _overlay_user_settings

    a = _anton()
    applied = _overlay_user_settings(a, _with_video(video_ratio="1:1", video_moderation="low"))

    assert {"video_model", "video_duration", "video_ratio", "video_resolution", "video_moderation"} <= set(applied)
    assert (a.video_model, a.video_ratio, a.video_moderation, a.video_duration) == (REEL, "1:1", "low", 10)


@pytest.mark.parametrize("zdr", [ZdrState.ON, ZdrState.UNKNOWN])
def test_anton_gets_no_video_model_under_zero_data_retention(zdr):
    from cowork.harnesses.anton_harness.harness import _overlay_user_settings

    a = _anton()
    applied = _overlay_user_settings(a, _with_video(), zdr=zdr)
    assert "video_model" not in applied and a.video_model is None


def test_an_anton_without_the_video_settings_is_skipped_not_crashed():
    from anton.config.settings import AntonSettings

    from cowork.harnesses.anton_harness.harness import _overlay_user_settings

    a = AntonSettings(_env_file=None)
    applied = _overlay_user_settings(a, _with_video())
    assert ("video_model" in applied) == hasattr(a, "video_model")


class _RuntimeWithOverlay:
    calls: list[dict] = []

    def __init__(self, name, *, coding_provider, coding_model, coding_api_key, coding_base_url,
                 workspace_path, workspace_env_overlay=None, cell_sandbox=None):
        type(self).calls.append({"workspace_env_overlay": workspace_env_overlay})


class _RuntimeWithImageModel:
    calls: list[dict] = []

    def __init__(self, name, *, coding_provider, coding_model, coding_api_key, coding_base_url,
                 workspace_path, workspace_env_overlay=None, image_model=None, cell_sandbox=None):
        type(self).calls.append({"image_model": image_model, "workspace_env_overlay": workspace_env_overlay})


@pytest.fixture
def sandbox_off(monkeypatch):
    monkeypatch.delenv("COWORK_CODE_SANDBOX", raising=False)
    us.get_app_settings.cache_clear()
    yield
    us.get_app_settings.cache_clear()


def _pad(runtime_cls, monkeypatch, tmp_path, *, image_model="", video_env=None):
    from cowork.services import scratchpad_runtime

    monkeypatch.setattr(runtime_cls, "calls", [])
    monkeypatch.setattr("anton.core.backends.local.LocalScratchpadRuntime", runtime_cls)
    scratchpad_runtime._make_runtime(
        "app", workspace=tmp_path, coding_provider="openai", coding_model="m",
        coding_api_key="k", coding_base_url="u", image_model=image_model, video_env=video_env,
    )
    (call,) = runtime_cls.calls
    return call


def test_a_pad_gets_the_video_variables_beside_the_image_ones(sandbox_off, monkeypatch, tmp_path):
    env = _with_video().video_agent_env()
    call = _pad(_RuntimeWithOverlay, monkeypatch, tmp_path, image_model="pic-1", video_env=env)
    assert call["workspace_env_overlay"] == {
        "ANTON_IMAGE_MODEL": "pic-1", "ANTON_SCRATCHPAD_IMAGE_MODEL": "pic-1", **env,
    }


def test_a_pad_with_anton_s_image_keyword_still_gets_the_video_variables(sandbox_off, monkeypatch, tmp_path):
    env = _with_video().video_agent_env()
    call = _pad(_RuntimeWithImageModel, monkeypatch, tmp_path, image_model="pic-1", video_env=env)
    assert call == {"image_model": "pic-1", "workspace_env_overlay": env}


def test_no_video_model_leaves_the_pad_call_as_it_was(sandbox_off, monkeypatch, tmp_path):
    assert _pad(_RuntimeWithOverlay, monkeypatch, tmp_path) == {"workspace_env_overlay": None}


def test_the_pool_hands_its_pads_the_video_model(sandbox_off, monkeypatch, tmp_path):
    from cowork.services import scratchpad_runtime

    settings = _with_video(video_ratio="21:9")
    monkeypatch.setattr("cowork.common.settings.user_settings.get_user_settings", lambda: settings)
    monkeypatch.setattr(_RuntimeWithOverlay, "calls", [])
    monkeypatch.setattr("anton.core.backends.local.LocalScratchpadRuntime", _RuntimeWithOverlay)
    monkeypatch.setattr(scratchpad_runtime, "_pads", {})

    scratchpad_runtime.get_or_create("app", workspace_path=str(tmp_path))

    (call,) = _RuntimeWithOverlay.calls
    assert call["workspace_env_overlay"]["ANTON_VIDEO_MODEL"] == REEL
    assert call["workspace_env_overlay"]["ANTON_VIDEO_RATIO"] == "21:9"


@pytest.mark.parametrize("state,held_back", [(ZdrState.OFF, False), (ZdrState.ON, True), (ZdrState.UNKNOWN, False)])
def test_a_remote_turn_goes_without_the_video_model_only_with_zdr_known_on(monkeypatch, state, held_back):
    from cowork.services import mindshub_teams
    from cowork.turnqueue import producer

    monkeypatch.setattr(mindshub_teams, "recent_org_zdr_state", lambda org_id, max_age_s: state)
    assert producer._video_zdr_on("org-a") is held_back
    assert producer._video_zdr_on(None) is False


# ── References ───────────────────────────────────────────────────────


def test_a_reference_becomes_a_data_url():
    ref = vg.as_reference("image", b"\x89PNG", "image/png")
    assert ref.data_url == "data:image/png;base64," + base64.b64encode(b"\x89PNG").decode()


def test_reference_limits():
    with pytest.raises(vg.VideoRequestRefused) as exc:
        vg.as_reference("image", b"x" * (vg.MAX_REFERENCE_BYTES["image"] + 1), "image/png")
    assert exc.value.status_code == 413
    with pytest.raises(vg.VideoRequestRefused):
        vg.as_reference("audio", b"", "audio/mpeg")
    with pytest.raises(vg.VideoRequestRefused):
        vg.media_type_for("image", "clip.mp4")
    assert vg.media_type_for("video", "a/b.MOV") == "video/mp4"
    with pytest.raises(vg.VideoRequestRefused):
        vg.check_references([vg.Reference("video", "data:", 16.0), vg.Reference("video", "data:", 16.0)])
    with pytest.raises(vg.VideoRequestRefused):
        vg.check_references([vg.Reference("audio", "data:")] * 6)
    vg.check_references([vg.Reference("video", "data:", 15.0), vg.Reference("video", "data:", 15.0)])



def test_the_input_total_counts_the_previous_video_as_inference_does():
    clip = vg.Reference("video", "data:", 20.0)
    previous = vg.Reference("video", "data:", 10.04)
    # 30.04 s: inside inference's 0.05 s slack.
    vg.check_references([clip], previous=previous)
    with pytest.raises(vg.VideoRequestRefused, match="previous video included"):
        vg.check_references([clip], previous=vg.Reference("video", "data:", 10.2))
    with pytest.raises(vg.VideoRequestRefused):
        vg.check_references([], previous=vg.Reference("video", "data:", 31.0))


def test_the_create_body_names_each_role():
    refs = [vg.Reference("image", "data:image/png;base64,AA"), vg.Reference("video", "data:video/mp4;base64,BB", 5)]
    body = vg.create_body(model=REEL, prompt="a cat", profile=_minds().video_profile(), references=refs,
                          previous_video="vid_1")
    assert body == {
        "model": REEL, "prompt": "a cat", "duration": 10, "ratio": "16:9", "resolution": "720p",
        "moderation": "auto", "reference_images": ["data:image/png;base64,AA"],
        "reference_videos": ["data:video/mp4;base64,BB"], "previous_video": "vid_1",
    }


@pytest.fixture
def ffmpeg(monkeypatch):
    """ffmpeg stood in for: records each command and writes its output file."""
    ran: list[list[str]] = []

    def run(args, **kw):
        ran.append(args)
        with open(args[-1], "wb") as out:
            out.write(b"cut")
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(vg.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(vg.subprocess, "run", run)
    return ran


def test_a_range_is_cut_to_24_fps_at_the_output_size(ffmpeg):
    assert vg.cut_range(b"video", start=2.0, end=8.5, ratio="9:16") == b"cut"
    (args,) = ffmpeg
    assert args[args.index("-ss") + 1] == "2.000" and args[args.index("-t") + 1] == "6.500"
    assert "scale=720:1280" in args[args.index("-vf") + 1] and "fps=24" in args[args.index("-vf") + 1]
    assert args[args.index("-r") + 1] == "24"
    # Read only as the local file the server wrote, by its container's demuxer.
    assert args[args.index("-protocol_whitelist") + 1] == "file"
    assert args[args.index("-f") + 1] == "mov"


@pytest.mark.parametrize("ratio,size", list(vg.OUTPUT_SIZES_720P.items()))
def test_each_ratio_has_its_output_size(ffmpeg, ratio, size):
    vg.cut_range(b"video", start=0, end=4, ratio=ratio)
    assert f"scale={size[0]}:{size[1]}" in ffmpeg[0][ffmpeg[0].index("-vf") + 1]


@pytest.mark.parametrize("start,end", [(0, 3.9), (0, 31)])
def test_a_range_outside_four_to_thirty_seconds_is_refused(ffmpeg, start, end):
    with pytest.raises(vg.VideoRequestRefused):
        vg.cut_range(b"video", start=start, end=end, ratio="16:9")
    assert ffmpeg == []


def test_a_frame_is_one_png(ffmpeg):
    assert vg.cut_frame(b"video", at=12.4, suffix=".m4v") == b"cut"
    (args,) = ffmpeg
    assert args[args.index("-frames:v") + 1] == "1" and args[args.index("-f") + 1] == "mov"


def test_no_ffmpeg_is_a_clear_refusal(monkeypatch):
    monkeypatch.setattr(vg.shutil, "which", lambda name: None)
    with pytest.raises(vg.VideoRequestRefused) as exc:
        vg.cut_frame(b"video", at=0)
    assert exc.value.status_code == 501


def test_ffmpeg_never_runs_on_a_multi_tenant_server(monkeypatch, ffmpeg):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    try:
        for cut in (lambda: vg.cut_frame(b"video", at=1), lambda: vg.cut_range(b"video", start=0, end=5, ratio="1:1")):
            with pytest.raises(vg.VideoRequestRefused) as exc:
                cut()
            assert exc.value.status_code == 501
        with pytest.raises(vg.VideoRequestRefused):
            vg._run_ffmpeg(["ffmpeg"])
        assert ffmpeg == []
    finally:
        get_app_settings.cache_clear()


def test_a_failed_cut_is_a_422(monkeypatch):
    def fail(args, **kw):
        raise subprocess.CalledProcessError(1, args, stderr=b"no frame")

    monkeypatch.setattr(vg.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(vg.subprocess, "run", fail)
    with pytest.raises(vg.VideoRequestRefused):
        vg.cut_frame(b"video", at=999)


def test_an_artifact_file_is_read_pinned_and_capped(tmp_path):
    from cowork.api.v1.endpoints.videos import _read_artifact_file

    source, folder, metadata = make_artifact(
        tmp_path, metadata={"type": "mixed", "primary": "clip.mp4"}, files={"clip.mp4": "MP4DATA", "still.png": "PNG"},
    )
    artifact = SimpleNamespace(source=source, folder=folder, metadata=metadata)
    assert _read_artifact_file(artifact, rel_path="clip.mp4", cap=1024) == b"MP4DATA"
    with pytest.raises(vg.VideoRequestRefused) as exc:
        _read_artifact_file(artifact, rel_path="clip.mp4", cap=3)
    assert exc.value.status_code == 413
    with pytest.raises(vg.VideoRequestRefused):
        _read_artifact_file(artifact, rel_path="missing.mp4", cap=1024)
    with pytest.raises(HTTPException):
        _read_artifact_file(artifact, rel_path="../secret.txt", cap=1024)
    (folder / "link.png").symlink_to(tmp_path / "project" / ".anton" / "artifacts" / "secret.txt")
    with pytest.raises(vg.VideoRequestRefused):
        _read_artifact_file(artifact, rel_path="link.png", cap=1024)


def test_a_stored_file_is_read_without_following_a_link(tmp_path):
    real = tmp_path / "upload.png"
    real.write_bytes(b"PNG")
    assert vg.read_stored_file(str(real), 10) == b"PNG"
    (tmp_path / "link.png").symlink_to(real)
    with pytest.raises(vg.VideoRequestRefused):
        vg.read_stored_file(str(tmp_path / "link.png"), 10)


def test_the_sidecar_matches_the_video_contract():
    from cowork.services.artifact_video import parse_sidecar_scenes

    sidecar = vg.video_sidecar(name="Launch teaser", duration=8.0, ratio="9:16", prompt="p", video_file="clip.mp4")
    assert sidecar["fps"] == 24 and sidecar["size"] == {"width": 720, "height": 1280}
    (scene,) = parse_sidecar_scenes(json.dumps(sidecar).encode())
    assert (scene.start, scene.end, scene.label) == (0, 8.0, "Launch teaser")


# ── The routes ───────────────────────────────────────────────────────


class _Inference:
    """Inference's video API, stood in for with httpx's mock transport."""

    def __init__(self):
        self.requests: list[httpx.Request] = []
        self.create_status = 200
        self.create_answer: dict = {"id": "vid_123", "status": "queued", "model": REEL, "secret": "x"}
        self.poll_answer: dict = {"id": "vid_123", "status": "completed", "progress": 100}
        self.content = b"\x00\x00\x00\x18ftypmp42" + b"m" * 1000

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if request.method == "POST" and path == "/v1/videos":
            return httpx.Response(self.create_status, json=self.create_answer)
        if path == "/v1/videos/vid_123":
            return httpx.Response(200, json=self.poll_answer)
        if path == "/v1/videos/vid_123/content":
            rng = request.headers.get("range")
            if rng == "bytes=0-9":
                return httpx.Response(206, stream=httpx.ByteStream(self.content[:10]), headers={
                    "content-type": "video/mp4", "content-range": f"bytes 0-9/{len(self.content)}",
                    "accept-ranges": "bytes", "x-upstream-secret": "no",
                })
            # Streamed, as a real body is.
            return httpx.Response(200, stream=httpx.ByteStream(self.content), headers={"content-type": "video/mp4"})
        return httpx.Response(404, json={"error": {"code": "not_found", "message": "Unknown video"}})


@pytest.fixture
def inference(monkeypatch):
    from cowork.api.v1.endpoints import videos

    fake = _Inference()
    # Looked up per request, so a test can swap the handler (_answering).
    client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: fake.handler(request)))
    monkeypatch.setattr(videos, "get_proxy_client", lambda: client)
    monkeypatch.setattr("cowork.api.v1.inference_upstream.upstream", lambda request: ("https://hub.example/v1", "mdb_person"))
    return fake


@pytest.fixture
def video_settings(monkeypatch):
    from cowork.services import mindshub_zdr

    holder = SimpleNamespace(settings=_with_video(), zdr=ZdrState.OFF)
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


def test_availability_route(client, video_settings):
    body = client.get("/api/v1/videos/availability").json()
    assert body["available"] is True and body["model"] == REEL
    video_settings.zdr = ZdrState.ON
    assert client.get("/api/v1/videos/availability").json()["reason"] == "zdr_restricted"


def test_create_sends_the_profile_with_the_persons_credential(client, video_settings, inference):
    response = client.post("/api/v1/videos/", json={"prompt": "a lighthouse at dusk", "ratio": "9:16"})

    assert response.status_code == 200
    # Only the job's own fields come back.
    assert response.json() == {"id": "vid_123", "status": "queued", "model": REEL}
    (sent,) = inference.requests
    assert sent.headers["authorization"] == "Bearer mdb_person"
    assert json.loads(sent.content) == {
        "model": REEL, "prompt": "a lighthouse at dusk", "duration": 10, "ratio": "9:16",
        "resolution": "720p", "moderation": "auto",
    }


@pytest.mark.parametrize("zdr,reason", [(ZdrState.ON, "zdr_restricted"), (ZdrState.UNKNOWN, "zdr_unknown")])
def test_zero_data_retention_refuses_every_route(client, video_settings, inference, zdr, reason):
    video_settings.zdr = zdr
    for response in (
        client.post("/api/v1/videos/", json={"prompt": "x"}),
        client.get("/api/v1/videos/vid_123"),
        client.get("/api/v1/videos/vid_123/content"),
    ):
        assert response.status_code == 403
        assert response.json()["detail"]["code"] == reason
    assert inference.requests == []


def test_the_org_switch_refuses(client, video_settings, inference):
    video_settings.settings = _with_video(video_generation_enabled=False)
    response = client.post("/api/v1/videos/", json={"prompt": "x"})
    assert response.status_code == 403 and response.json()["detail"]["code"] == "video_disabled"
    assert inference.requests == []


@pytest.mark.parametrize("body", [
    {"prompt": ""}, {"prompt": "x", "duration": 3}, {"prompt": "x", "duration": 31},
    {"prompt": "x", "ratio": "2:1"}, {"prompt": "x", "moderation": "off"},
    {"prompt": "x", "references": [{"role": "video", "source": {"type": "frame", "projectRef": "local",
                                                                  "artifactId": "00000000-0000-0000-0000-000000000001",
                                                                  "path": "a.mp4", "at": 1}}]},
    {"prompt": "x", "references": [{"role": "image", "source": {"type": "file"}}]},
])
def test_a_bad_request_never_reaches_inference(client, video_settings, inference, body):
    assert client.post("/api/v1/videos/", json=body).status_code == 422
    assert inference.requests == []


def test_a_model_the_person_cannot_use_is_refused(client, video_settings, inference):
    video_settings.settings = _with_video(enabled=json.dumps({REEL: True, LOOP: False}))
    assert client.post("/api/v1/videos/", json={"prompt": "x", "model": LOOP}).status_code == 422
    assert client.post("/api/v1/videos/", json={"prompt": "x", "model": "sonnet"}).status_code == 422
    assert inference.requests == []


def test_inference_refusals_keep_their_status_and_reason(client, video_settings, inference):
    inference.create_status = 400
    inference.create_answer = {"error": {"code": "content_policy_violation", "message": "Refused."}}
    response = client.post("/api/v1/videos/", json={"prompt": "x"})
    assert response.status_code == 400
    assert response.json()["detail"] == {"code": "content_policy_violation", "message": "Refused."}
    inference.create_status = 500
    assert client.post("/api/v1/videos/", json={"prompt": "x"}).status_code == 502


def test_poll_and_an_unknown_id(client, video_settings, inference):
    assert client.get("/api/v1/videos/vid_123").json() == {"id": "vid_123", "status": "completed", "progress": 100}
    assert client.get("/api/v1/videos/vid_999").status_code == 404
    assert client.get("/api/v1/videos/bad%2F..id").status_code == 404


def test_content_streams_with_range_passed_through(client, video_settings, inference):
    whole = client.get("/api/v1/videos/vid_123/content")
    assert whole.status_code == 200 and whole.content == inference.content
    assert whole.headers["content-type"] == "video/mp4"
    part = client.get("/api/v1/videos/vid_123/content", headers={"Range": "bytes=0-9"})
    assert part.status_code == 206 and part.content == inference.content[:10]
    assert part.headers["content-range"] == f"bytes 0-9/{len(inference.content)}"
    assert "x-upstream-secret" not in part.headers
    assert inference.requests[-1].headers["range"] == "bytes=0-9"


def _project(monkeypatch, tmp_path):
    from cowork.api.v1.endpoints import videos

    source, folder, metadata = make_artifact(
        tmp_path, metadata={"type": "mixed", "primary": "promo.mp4"},
        files={"promo.mp4": "SOURCEVIDEO", "still.png": "PNG", "voice.mp3": "MP3"},
    )
    recorded = []
    monkeypatch.setattr(videos, "_writable_source", awaitable(lambda scope, project_id: source))
    monkeypatch.setattr(videos, "_record_new_artifact", awaitable(lambda scope, src, slug: recorded.append(slug)))
    return source, folder, metadata, recorded


def test_a_finished_clip_is_kept_as_a_video_artifact(client, video_settings, inference, monkeypatch, tmp_path):
    source, _folder, _metadata, recorded = _project(monkeypatch, tmp_path)

    response = client.post("/api/v1/videos/vid_123/artifact", json={
        "projectId": "00000000-0000-0000-0000-0000000000aa", "title": "Launch teaser", "prompt": "a cat", "duration": 10,
    })

    assert response.status_code == 200, response.text
    body = response.json()
    saved = source.base / body["slug"]
    assert (saved / "clip.mp4").read_bytes() == inference.content
    sidecar = json.loads((saved / "clip.video.json").read_text())
    assert sidecar["duration"] == 10 and sidecar["scenes"][0]["label"] == "Launch teaser"
    metadata = json.loads((saved / "metadata.json").read_text())
    assert metadata["primary"] == "clip.mp4" and metadata["id"] == body["artifactId"]
    assert recorded == [body["slug"]]


def test_a_clip_is_not_kept_under_zero_data_retention(client, video_settings, inference, monkeypatch, tmp_path):
    source, *_ , recorded = _project(monkeypatch, tmp_path)
    video_settings.zdr = ZdrState.ON
    response = client.post("/api/v1/videos/vid_123/artifact", json={
        "projectId": "00000000-0000-0000-0000-0000000000aa", "title": "t",
    })
    assert response.status_code == 403 and recorded == [] and inference.requests == []


def _review(monkeypatch, source, folder, metadata):
    from cowork.api.v1 import artifact_scope
    from cowork.api.v1.artifact_scope import ResolvedArtifact, ReviewedRead

    asked = []

    async def review(scope, project_ref, artifact_id, *, read):
        asked.append((project_ref, artifact_id))
        resolved = ResolvedArtifact(source, folder, metadata, True)
        return ReviewedRead(resolved, read(resolved))

    monkeypatch.setattr(artifact_scope, "review_artifact_and_read", review)
    return asked


ARTIFACT = "00000000-0000-0000-0000-000000000001"


def test_artifact_references_reach_inference_as_data_urls(client, video_settings, inference, monkeypatch, tmp_path, ffmpeg):
    source, folder, metadata, _ = _project(monkeypatch, tmp_path)
    asked = _review(monkeypatch, source, folder, metadata)
    where = {"projectRef": "local", "artifactId": ARTIFACT}

    response = client.post("/api/v1/videos/", json={"prompt": "x", "ratio": "1:1", "references": [
        {"role": "image", "source": {"type": "artifact", **where, "path": "still.png"}},
        {"role": "audio", "source": {"type": "artifact", **where, "path": "voice.mp3"}},
        {"role": "image", "source": {"type": "frame", **where, "path": "promo.mp4", "at": 3}},
        {"role": "video", "source": {"type": "range", **where, "path": "promo.mp4", "start": 1, "end": 6}},
    ]})

    assert response.status_code == 200, response.text
    sent = json.loads(inference.requests[0].content)
    assert sent["reference_images"] == [
        "data:image/png;base64," + base64.b64encode(b"PNG").decode(),
        "data:image/png;base64," + base64.b64encode(b"cut").decode(),
    ]
    assert sent["reference_audios"] == ["data:audio/mpeg;base64," + base64.b64encode(b"MP3").decode()]
    assert sent["reference_videos"] == ["data:video/mp4;base64," + base64.b64encode(b"cut").decode()]
    assert len(asked) == 4 and all(a == ("local", ARTIFACT.replace("-", "")) for a in asked)
    # The range is cut at the clip's 1:1 output size.
    assert any("scale=720:720" in " ".join(args) for args in ffmpeg)


def test_a_reference_outside_the_artifact_never_reaches_inference(client, video_settings, inference, monkeypatch, tmp_path):
    source, folder, metadata, _ = _project(monkeypatch, tmp_path)
    _review(monkeypatch, source, folder, metadata)
    for path in ("../secret.txt", "missing.png", "promo.mp4"):
        response = client.post("/api/v1/videos/", json={"prompt": "x", "references": [
            {"role": "image", "source": {"type": "artifact", "projectRef": "local", "artifactId": ARTIFACT, "path": path}},
        ]})
        assert response.status_code in (400, 404, 422), path
    assert inference.requests == []


def test_an_uploaded_file_reference(client, video_settings, inference, monkeypatch, tmp_path):
    from cowork.api.v1.endpoints import videos

    upload = tmp_path / "upload.webp"
    upload.write_bytes(b"WEBP")
    monkeypatch.setattr(videos, "_file_bytes", awaitable(lambda scope, file_id, cap: (upload.read_bytes(), "photo.webp")))
    response = client.post("/api/v1/videos/", json={"prompt": "x", "references": [
        {"role": "image", "source": {"type": "file", "fileId": "00000000-0000-0000-0000-0000000000bb"}},
    ]})
    assert response.status_code == 200
    assert json.loads(inference.requests[0].content)["reference_images"] == [
        "data:image/webp;base64," + base64.b64encode(b"WEBP").decode(),
    ]


def test_the_routes_need_a_signed_in_caller_in_org_mode(monkeypatch):
    from cowork.server import create_app

    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    try:
        app_client = TestClient(create_app())
        for method, url in (("get", "/api/v1/videos/availability"), ("post", "/api/v1/videos/"),
                            ("get", "/api/v1/videos/vid_123"), ("get", "/api/v1/videos/vid_123/content")):
            kwargs = {"json": {"prompt": "x"}} if method == "post" else {}
            assert getattr(app_client, method)(url, **kwargs).status_code in (401, 403), url
    finally:
        get_app_settings.cache_clear()


# ── Inference's errors, the list, and keeping a clip ─────────────────


def _answering(inference, method_path, response):
    """Make the stand-in answer *response* for one (method, path)."""
    handler = inference.handler

    def patched(request):
        if (request.method, request.url.path) == method_path:
            inference.requests.append(request)
            if isinstance(response, Exception):
                raise response
            return response
        return handler(request)

    inference.handler = patched


@pytest.mark.parametrize("status_code,code", [(503, "service_overloaded"), (504, None), (502, None)])
def test_a_gateway_failure_on_create_says_it_may_have_started(client, video_settings, inference, status_code, code):
    body = {"error": {"code": code, "message": "Busy."}} if code else {}
    _answering(inference, ("POST", "/v1/videos"), httpx.Response(status_code, json=body))
    response = client.post("/api/v1/videos/", json={"prompt": "x"})
    assert response.status_code == status_code
    detail = response.json()["detail"]
    assert detail["mayHaveStarted"] is True
    assert detail["code"] == (code or "inference_unavailable")
    assert "List your videos" in detail["message"]


def test_a_create_that_timed_out_may_have_started_but_one_never_sent_did_not(client, video_settings, inference):
    _answering(inference, ("POST", "/v1/videos"), httpx.ReadTimeout("slow"))
    timed_out = client.post("/api/v1/videos/", json={"prompt": "x"})
    assert timed_out.status_code == 502 and timed_out.json()["detail"]["mayHaveStarted"] is True
    inference.handler = _Inference().handler
    inference.requests.clear()
    _answering(inference, ("POST", "/v1/videos"), httpx.ConnectError("refused"))
    refused = client.post("/api/v1/videos/", json={"prompt": "x"})
    assert refused.status_code == 502 and "mayHaveStarted" not in refused.json()["detail"]


@pytest.mark.parametrize("status_code,code", [
    (429, "rate_limited"), (403, "zdr_restricted"), (409, "video_not_ready"),
    (404, "video_not_found"), (410, "video_expired"),
])
def test_inference_error_codes_pass_through(client, video_settings, inference, status_code, code):
    error = httpx.Response(status_code, json={"error": {"code": code, "message": "No."}})
    _answering(inference, ("GET", "/v1/videos/vid_123/content"), error)
    response = client.get("/api/v1/videos/vid_123/content")
    assert response.status_code == status_code
    assert response.json()["detail"] == {"code": code, "message": "No."}


def test_a_poll_never_says_it_may_have_started(client, video_settings, inference):
    _answering(inference, ("GET", "/v1/videos/vid_123"), httpx.Response(503, json={"error": {"code": "service_overloaded"}}))
    response = client.get("/api/v1/videos/vid_123")
    assert response.status_code == 503 and "mayHaveStarted" not in response.json()["detail"]


def test_the_list_route_forwards_its_query_and_keeps_only_job_fields(client, video_settings, inference):
    rows = {"data": [{"id": "vid_1", "status": "in_progress", "secret": "no"}, "junk"], "has_more": True}
    _answering(inference, ("GET", "/v1/videos"), httpx.Response(200, json=rows))
    response = client.get("/api/v1/videos/", params={"limit": 5, "after": "vid_0", "order": "asc"})
    assert response.status_code == 200
    assert response.json() == {"data": [{"id": "vid_1", "status": "in_progress"}], "has_more": True}
    sent = inference.requests[-1]
    assert dict(sent.url.params) == {"limit": "5", "order": "asc", "after": "vid_0"}
    assert client.get("/api/v1/videos/", params={"after": "../x"}).status_code == 422
    video_settings.zdr = ZdrState.ON
    assert client.get("/api/v1/videos/").status_code == 403


def test_keeping_a_clip_without_a_project_says_so(client, video_settings, inference):
    response = client.post("/api/v1/videos/vid_123/artifact", json={"title": "Teaser"})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "project_required"
    assert "projectId" in response.json()["detail"]["message"]
    assert inference.requests == []


def test_a_video_reference_upload_may_be_video_or_audio_and_nothing_else_may(tmp_path):
    import io

    from cowork.services.upload_types import UnsupportedFileType, checked_upload

    mp4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64
    mp3 = b"ID3\x04" + b"\x00" * 64

    def read(data, name, purpose=""):
        return checked_upload(io.BytesIO(data), name, purpose=purpose).read()

    assert read(mp4, "clip.mp4", "video_reference") == mp4
    assert read(mp3, "voice.mp3", "video_reference") == mp3
    with pytest.raises(UnsupportedFileType):
        read(mp4, "clip.mp4")  # anywhere else, video stays refused
    with pytest.raises(UnsupportedFileType):
        read(b"plain text pretending", "clip.mp4", "video_reference")
    # Text and images upload as before under the new purpose.
    assert read(b"notes", "notes.txt", "video_reference") == b"notes"


# ── Media links ──────────────────────────────────────────────────────

USER_ID = "11111111-1111-4111-8111-111111111111"
ORG_ID = "22222222-2222-4222-8222-222222222222"


@pytest.fixture
def links(monkeypatch):
    from draft_host_support import configure_draft_env

    configure_draft_env(monkeypatch)
    yield SimpleNamespace(user_id=USER_ID, org_id=ORG_ID)
    get_app_settings.cache_clear()


def test_a_media_link_is_a_short_signed_url_for_the_clips_owner(links, video_settings, inference):
    from cowork.api.v1.endpoints import videos
    from cowork.draft_host.token import CLIP_TTL_SECONDS, DraftTokenError, verify_clip_token, verify_draft_token
    from draft_host_support import DRAFT_HOST, KEYS

    response = asyncio.run(videos.create_video_media_link("vid_123", FakeRequest(), links))
    body = json.loads(response.body)
    prefix = f"https://{DRAFT_HOST}/_v/"
    assert body["url"].startswith(prefix) and body["url"].endswith("/clip.mp4")
    token = body["url"][len(prefix):].split("/")[0]
    claims = verify_clip_token(token, env="staging", keys=KEYS)
    assert (claims["sub"], claims["org"], claims["vid"]) == (USER_ID, ORG_ID, "vid_123")
    assert claims["exp"] == body["expiresAt"] and CLIP_TTL_SECONDS == 600
    # Never a draft token.
    with pytest.raises(DraftTokenError):
        verify_draft_token(token, env="staging", keys=KEYS)
    # Inference was asked for the job as the caller first.
    assert inference.requests[0].url.path == "/v1/videos/vid_123"
    assert inference.requests[0].headers["authorization"] == "Bearer mdb_person"


def test_no_media_link_for_an_unfinished_or_refused_clip(links, video_settings, inference):
    from cowork.api.v1.endpoints import videos

    inference.poll_answer = {"id": "vid_123", "status": "in_progress"}
    with pytest.raises(HTTPException) as exc:
        asyncio.run(videos.create_video_media_link("vid_123", FakeRequest(), links))
    assert exc.value.status_code == 409 and exc.value.detail["code"] == "video_not_ready"
    video_settings.zdr = ZdrState.ON
    with pytest.raises(HTTPException) as exc:
        asyncio.run(videos.create_video_media_link("vid_123", FakeRequest(), links))
    assert exc.value.status_code == 403


def test_no_media_link_where_draft_links_are_off(video_settings, inference):
    from cowork.api.v1.endpoints import videos

    with pytest.raises(HTTPException) as exc:
        asyncio.run(videos.create_video_media_link("vid_123", FakeRequest(), SimpleNamespace(user_id=USER_ID, org_id=ORG_ID)))
    assert exc.value.status_code == 404 and exc.value.detail["code"] == "media_links_unavailable"
    assert inference.requests == []


@pytest.fixture
def clip_host(links, video_settings, inference, monkeypatch):
    """The draft host, minting a key for the link's user and reading ZDR with it."""
    from starlette.testclient import TestClient as StarletteClient

    from cowork.api.v1.endpoints import videos
    from cowork.draft_host.app import create_draft_app
    from cowork.draft_host.token import issue_clip_token
    from cowork.services import comments_proxy, mindshub_zdr
    from draft_host_support import DRAFT_HOST, KEYS

    minted = []
    monkeypatch.setattr(videos, "_clip_key", awaitable(lambda **kw: minted.append(kw) or "mdb_minted"))
    monkeypatch.setattr(comments_proxy, "_org_inference_base", lambda: "https://hub.example/v1")
    monkeypatch.setattr(mindshub_zdr, "zdr_state", awaitable(lambda **kw: video_settings.zdr))
    host = StarletteClient(create_draft_app(), base_url=f"https://{DRAFT_HOST}")
    token = issue_clip_token(env="staging", sub=USER_ID, org=ORG_ID, vid="vid_123", keys=KEYS, kid="k1")
    return SimpleNamespace(host=host, token=token, minted=minted, inference=inference, settings=video_settings)


FETCH_MEDIA = {"Sec-Fetch-Site": "cross-site", "Sec-Fetch-Dest": "video"}


def test_the_clip_link_streams_with_range_as_its_user(clip_host):
    url = f"/_v/{clip_host.token}/clip.mp4"
    whole = clip_host.host.get(url, headers=FETCH_MEDIA)
    assert whole.status_code == 200 and whole.content == clip_host.inference.content
    part = clip_host.host.get(url, headers={**FETCH_MEDIA, "Range": "bytes=0-9"})
    assert part.status_code == 206 and part.headers["content-range"].startswith("bytes 0-9/")
    assert part.headers["cache-control"] == "private, no-store"
    sent = clip_host.inference.requests[-1]
    assert sent.headers["authorization"] == "Bearer mdb_minted" and sent.headers["range"] == "bytes=0-9"
    assert clip_host.minted[0]["org_id"] == ORG_ID and clip_host.minted[0]["user_id"] == USER_ID


@pytest.mark.parametrize("zdr", [ZdrState.ON, ZdrState.UNKNOWN])
def test_the_clip_link_checks_zero_data_retention_on_every_request(clip_host, zdr):
    clip_host.settings.zdr = zdr
    response = clip_host.host.get(f"/_v/{clip_host.token}/clip.mp4", headers=FETCH_MEDIA)
    assert response.status_code == 403
    assert clip_host.inference.requests == []


def test_the_clip_link_checks_the_org_switch(clip_host):
    clip_host.settings.settings = _with_video(video_generation_enabled=False)
    assert clip_host.host.get(f"/_v/{clip_host.token}/clip.mp4", headers=FETCH_MEDIA).status_code == 403
    assert clip_host.minted == [] and clip_host.inference.requests == []


def test_the_clip_link_refuses_a_bad_token_another_name_or_no_fetch_metadata(clip_host):
    from cowork.draft_host.token import issue_draft_token
    from draft_host_support import KEYS

    draft = issue_draft_token(env="staging", sub=USER_ID, org=ORG_ID, proj=ORG_ID, art="4" * 32, keys=KEYS, kid="k1")
    assert clip_host.host.get(f"/_v/{draft}/clip.mp4", headers=FETCH_MEDIA).status_code == 401
    assert clip_host.host.get(f"/_v/{clip_host.token}/clip.mp4").status_code == 401
    assert clip_host.host.get(f"/_v/{clip_host.token}/other.mp4", headers=FETCH_MEDIA).status_code == 404
    # A clip token is not a draft token either.
    assert clip_host.host.get(f"/_t/{clip_host.token}/index.html", headers=FETCH_MEDIA).status_code == 401
    assert clip_host.inference.requests == []


def test_the_clip_key_is_minted_once_and_reused(monkeypatch):
    from cowork.api.v1.endpoints import videos
    from cowork.turnqueue import auth_keys

    mints = []
    monkeypatch.setattr(videos, "_clip_keys", OrderedDict())
    monkeypatch.setattr(videos, "_clip_key_locks", OrderedDict())
    monkeypatch.setattr(auth_keys, "mint_turn_key", awaitable(lambda **kw: mints.append(kw) or f"key{len(mints)}"))

    async def twice():
        return [await videos._clip_key(org_id=ORG_ID, user_id=USER_ID, workspace_id=None) for _ in range(2)]

    assert asyncio.run(twice()) == ["key1", "key1"]
    assert len(mints) == 1 and mints[0]["ttl_seconds"] >= 600


def test_the_clip_key_cache_keeps_the_most_recent_people_only(monkeypatch):
    from cowork.api.v1.endpoints import videos
    from cowork.turnqueue import auth_keys

    monkeypatch.setattr(videos, "_clip_keys", OrderedDict())
    monkeypatch.setattr(videos, "_clip_key_locks", OrderedDict())
    monkeypatch.setattr(videos, "_MAX_CLIP_KEYS", 3)
    monkeypatch.setattr(auth_keys, "mint_turn_key", awaitable(lambda **kw: f"key-{kw['user_id']}"))

    async def play(*users):
        for user in users:
            await videos._clip_key(org_id=ORG_ID, user_id=user, workspace_id=None)

    asyncio.run(play("a", "b", "c", "a", "d"))
    assert [k[1] for k in videos._clip_keys] == ["c", "a", "d"]
    assert len(videos._clip_key_locks) <= 3


# ── The cross-repo review (M1-M7) ────────────────────────────────────


@pytest.mark.parametrize("role,name,media_type", [
    ("video", "a.mp4", "video/mp4"), ("video", "a.mov", "video/mp4"), ("video", "a.m4v", "video/mp4"),
    ("audio", "a.mp3", "audio/mpeg"), ("audio", "a.wav", "audio/wav"), ("audio", "a.m4a", "audio/mp4"),
    ("audio", "a.ogg", "audio/ogg"), ("image", "a.png", "image/png"), ("image", "a.jpeg", "image/jpeg"),
    ("image", "a.jpg", "image/jpeg"), ("image", "a.webp", "image/webp"),
])
def test_the_one_reference_format_list(role, name, media_type):
    assert vg.media_type_for(role, name) == media_type


@pytest.mark.parametrize("role,name", [("video", "a.webm"), ("audio", "a.aac"), ("image", "a.gif")])
def test_formats_off_the_list_are_refused(role, name):
    with pytest.raises(vg.VideoRequestRefused):
        vg.media_type_for(role, name)


def test_the_upload_check_takes_the_same_list():
    import io

    from cowork.services.upload_types import UnsupportedFileType, checked_upload

    m4v = b"\x00\x00\x00\x18ftypM4V " + b"\x00" * 64
    assert checked_upload(io.BytesIO(m4v), "a.m4v", purpose="video_reference").read() == m4v
    for name, data in (("a.webm", b"\x1a\x45\xdf\xa3" + b"\x00" * 64), ("a.aac", b"\xff\xf1" + b"\x00" * 64)):
        with pytest.raises(UnsupportedFileType):
            checked_upload(io.BytesIO(data), name, purpose="video_reference").read()


def test_m4v_streams_as_mp4():
    from cowork.services import artifact_video

    assert artifact_video.video_media_type("clips/teaser.m4v") == "video/mp4"


def test_a_request_past_45_mib_of_references_is_refused_with_its_code():
    big = vg.Reference("video", "data:", 10, 30 * 1024 * 1024)
    with pytest.raises(vg.VideoRequestRefused) as exc:
        vg.check_references([big], previous=vg.Reference("video", "data:", 10, 16 * 1024 * 1024))
    assert exc.value.code == "references_too_large" and "45 MiB" in str(exc.value)
    vg.check_references([big], previous=vg.Reference("video", "data:", 10, 15 * 1024 * 1024))


def test_the_size_cap_reaches_the_client_as_a_coded_422(client, video_settings, inference, monkeypatch, tmp_path):
    source, folder, metadata, _ = _project(monkeypatch, tmp_path)
    _review(monkeypatch, source, folder, metadata)
    monkeypatch.setattr(vg, "MAX_REQUEST_REFERENCE_BYTES", 2)
    response = client.post("/api/v1/videos/", json={"prompt": "x", "references": [
        {"role": "image", "source": {"type": "artifact", "projectRef": "local", "artifactId": ARTIFACT, "path": "still.png"}},
    ]})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "references_too_large"
    assert inference.requests == []


def test_a_deny_detail_wins_over_the_generic_code(client, video_settings, inference):
    inference.create_status = 403
    inference.create_answer = {"error": {"code": "forbidden", "deny_detail": "zdr_restricted", "message": "No."}}
    response = client.post("/api/v1/videos/", json={"prompt": "x"})
    assert response.status_code == 403 and response.json()["detail"]["code"] == "zdr_restricted"


def test_a_zdr_blocked_video_model_is_zdr_not_no_model():
    blocked = _with_video(enabled=json.dumps({REEL: False}), minds_model_zdr_blocked=json.dumps([REEL]))
    assert vg.settings_reason(blocked) == "zdr_restricted"
    everything = _with_video(
        enabled=json.dumps({REEL: False, LOOP: False}), minds_model_zdr_blocked=json.dumps([REEL, LOOP]),
    )
    assert vg.settings_reason(everything) == "zdr_restricted"
    assert vg.settings_reason(_minds()) == "no_video_model"


def _mp4_with_duration(seconds: float) -> bytes:
    """An MP4 head with a version-0 movie header for *seconds* (timescale 1000)."""
    body = b"\x00" * 4 + (0).to_bytes(4, "big") * 2 + (1000).to_bytes(4, "big") + int(seconds * 1000).to_bytes(4, "big")
    mvhd = (8 + len(body)).to_bytes(4, "big") + b"mvhd" + body
    return b"\x00\x00\x00\x18ftypisom" + b"\x00" * 12 + (8 + len(mvhd)).to_bytes(4, "big") + b"moov" + mvhd


def test_the_movie_header_duration_is_read():
    assert vg.mp4_duration(_mp4_with_duration(12.5)) == 12.5
    assert vg.mp4_duration(b"no header here") is None


@pytest.fixture
def conformer(monkeypatch):
    """ffmpeg stood in for: writes an MP4 of ``holder.seconds``."""
    holder = SimpleNamespace(seconds=8.0, ran=[])

    def run(args, **kw):
        holder.ran.append(args)
        with open(args[-1], "wb") as out:
            out.write(_mp4_with_duration(holder.seconds))
        return subprocess.CompletedProcess(args, 0)

    monkeypatch.setattr(vg.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(vg.subprocess, "run", run)
    return holder


def test_a_whole_video_is_conformed_from_its_start(conformer):
    data, seconds = vg.conform_video(b"video", ratio="9:16", suffix=".mov")
    assert seconds == 8.0 and vg.mp4_duration(data) == 8.0
    (args,) = conformer.ran
    assert args[args.index("-ss") + 1] == "0.000" and args[args.index("-t") + 1] == "31.000"
    assert "scale=720:1280" in args[args.index("-vf") + 1] and args[args.index("-r") + 1] == "24"


@pytest.mark.parametrize("seconds,code", [(31.0, "reference_too_long"), (2.0, "reference_too_short")])
def test_a_whole_video_outside_the_limits_is_a_clear_refusal(conformer, seconds, code):
    conformer.seconds = seconds
    with pytest.raises(vg.VideoRequestRefused) as exc:
        vg.conform_video(b"video", ratio="16:9")
    assert exc.value.code == code


def _whole(where, path="promo.mp4"):
    return {"type": "artifact", **where, "path": path}


WHERE = {"projectRef": "local", "artifactId": ARTIFACT}


def test_a_desktop_whole_video_reference_is_conformed(client, video_settings, inference, monkeypatch, tmp_path, conformer):
    source, folder, metadata, _ = _project(monkeypatch, tmp_path)
    _review(monkeypatch, source, folder, metadata)
    response = client.post("/api/v1/videos/", json={"prompt": "x", "ratio": "4:3", "references": [
        {"role": "video", "source": _whole(WHERE)},
    ]})
    assert response.status_code == 200, response.text
    sent = json.loads(inference.requests[0].content)
    (video,) = sent["reference_videos"]
    assert base64.b64decode(video.split(",", 1)[1]) == _mp4_with_duration(8.0)
    assert any("scale=960:720" in " ".join(args) for args in conformer.ran)


def test_a_too_long_whole_video_never_reaches_inference(client, video_settings, inference, monkeypatch, tmp_path, conformer):
    source, folder, metadata, _ = _project(monkeypatch, tmp_path)
    _review(monkeypatch, source, folder, metadata)
    conformer.seconds = 45.0
    response = client.post("/api/v1/videos/", json={"prompt": "x", "references": [{"role": "video", "source": _whole(WHERE)}]})
    assert response.status_code == 422 and response.json()["detail"]["code"] == "reference_too_long"
    assert inference.requests == []


def test_previous_video_from_an_artifact_is_conformed_and_sent(client, video_settings, inference, monkeypatch, tmp_path, conformer):
    source, folder, metadata, _ = _project(monkeypatch, tmp_path)
    _review(monkeypatch, source, folder, metadata)
    response = client.post("/api/v1/videos/", json={"prompt": "continue", "previousVideo": _whole(WHERE)})
    assert response.status_code == 200, response.text
    sent = json.loads(inference.requests[0].content)
    assert sent["previous_video"].startswith("data:video/mp4;base64,")
    assert "reference_videos" not in sent


def test_previous_video_from_a_range_and_by_id(client, video_settings, inference, monkeypatch, tmp_path, conformer):
    source, folder, metadata, _ = _project(monkeypatch, tmp_path)
    _review(monkeypatch, source, folder, metadata)
    ranged = {"type": "range", **WHERE, "path": "promo.mp4", "start": 2, "end": 9}
    assert client.post("/api/v1/videos/", json={"prompt": "x", "previousVideo": ranged}).status_code == 200
    assert json.loads(inference.requests[-1].content)["previous_video"].startswith("data:video/mp4;base64,")
    assert client.post("/api/v1/videos/", json={"prompt": "x", "previousVideo": "vid_9"}).status_code == 200
    assert json.loads(inference.requests[-1].content)["previous_video"] == "vid_9"
    frame = {"type": "frame", **WHERE, "path": "promo.mp4", "at": 1}
    assert client.post("/api/v1/videos/", json={"prompt": "x", "previousVideo": frame}).status_code == 422


@pytest.fixture
def cloud(monkeypatch):
    """The routes as on a multi-tenant server: no ffmpeg."""
    monkeypatch.setattr(vg, "_org_mode", lambda: True)


def _sidecar(folder, **video):
    (folder / "promo.video.json").write_text(json.dumps({"scenes": [], **video}))


def test_the_cloud_sends_an_already_conformed_video_as_it_is(
    client, video_settings, inference, monkeypatch, tmp_path, ffmpeg, cloud,
):
    source, folder, metadata, _ = _project(monkeypatch, tmp_path)
    _review(monkeypatch, source, folder, metadata)
    _sidecar(folder, fps=24, size={"width": 1280, "height": 720}, duration=10)
    response = client.post("/api/v1/videos/", json={"prompt": "x", "ratio": "16:9", "references": [
        {"role": "video", "source": _whole(WHERE)},
    ]})
    assert response.status_code == 200, response.text
    (video,) = json.loads(inference.requests[0].content)["reference_videos"]
    assert base64.b64decode(video.split(",", 1)[1]) == b"SOURCEVIDEO"
    assert ffmpeg == []


@pytest.mark.parametrize("sidecar", [
    None, {"fps": 30, "size": {"width": 1280, "height": 720}, "duration": 10},
    {"fps": 24, "size": {"width": 720, "height": 1280}, "duration": 10},
    {"fps": 24, "size": {"width": 1280, "height": 720}, "duration": 40},
])
def test_the_cloud_refuses_a_video_that_needs_conforming(
    client, video_settings, inference, monkeypatch, tmp_path, ffmpeg, cloud, sidecar,
):
    source, folder, metadata, _ = _project(monkeypatch, tmp_path)
    _review(monkeypatch, source, folder, metadata)
    if sidecar is not None:
        _sidecar(folder, **sidecar)
    for body in (
        {"prompt": "x", "ratio": "16:9", "references": [{"role": "video", "source": _whole(WHERE)}]},
        {"prompt": "x", "ratio": "16:9", "previousVideo": _whole(WHERE)},
        {"prompt": "x", "references": [{"role": "video", "source": {"type": "file", "fileId": ARTIFACT}}]},
    ):
        response = client.post("/api/v1/videos/", json=body)
        assert response.status_code == 422
        assert response.json()["detail"]["code"] == "reference_needs_conform"
    assert inference.requests == [] and ffmpeg == []


def test_keeping_a_clip_names_it_as_the_agent_sees_it(client, video_settings, inference, monkeypatch, tmp_path):
    _project(monkeypatch, tmp_path)
    body = client.post("/api/v1/videos/vid_123/artifact", json={
        "projectId": "00000000-0000-0000-0000-0000000000aa", "title": "Launch teaser",
    }).json()
    assert body["agentPath"] == f".anton/artifacts/{body['slug']}/clip.mp4"
