"""Video artifacts (ENG-6072): time anchors on comments, the ``.video.json``
sidecar reader and scope line, and video files served with byte ranges.

The artifact is a made-up promo for a made-up site; nothing here names a real
product."""
from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import cowork.services.comments_proxy as comments_proxy
from cowork.api.v1.endpoints import artifact_workspace as workspace_ep
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, get_tenant_scope
from cowork.services import artifact_video
from cowork.services import local_artifact_comments as comments
from cowork.services.artifact_revisions import _anchor_line
from cowork.services.artifact_video import TimeAnchor, TimeAnchorRefused
from tests.support.pinned_responses import served_body

from draft_host_support import make_artifact, reviewed_and_read

ARTIFACT_HEX = "0123456789abcdef0123456789abcdef"
# Bytes 0..255 repeated: any slice of it says where it came from.
# An MP4 box header first, as a real file has: the content-safety exemption reads it.
VIDEO = (b"\x00\x00\x00\x18ftypmp42" + bytes(range(256)) * 4)[:1024]
SIDECAR = {
    "version": 1,
    "duration": 30.0,
    "fps": 30,
    "size": {"width": 1920, "height": 1080},
    "aspect": "16:9",
    "style": "playful",
    "scenes": [
        {"id": "intro", "start": 0, "end": 4.5, "label": "Acme intro", "source": "generated"},
        {"id": "features", "start": 4.5, "end": 16, "label": "Features", "source": "filmed"},
        {"id": "pricing", "start": 16, "end": 26, "label": "Pricing", "source": "filmed"},
        {"id": "outro", "start": 26, "end": 30, "label": "Try it", "source": "asset"},
    ],
    "variants": [{"name": "vertical", "file": "promo-9x16.mp4", "aspect": "9:16", "language": "en"}],
    "somethingNew": {"ignored": True},
}


# ── time anchors ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("selector", "expected"),
    [
        ('{"kind":"time","start":12.4,"end":15.0}', TimeAnchor(12.4, 15.0)),
        ('{"kind":"time","start":0}', TimeAnchor(0.0)),
        ('{"kind":"time","start":3,"end":null}', TimeAnchor(3.0)),
        # Other fields ride along.
        ('{"kind":"time","start":1,"end":2,"label":"logo"}', TimeAnchor(1.0, 2.0)),
        ('  {"kind": "time", "start": 7}', TimeAnchor(7.0)),
        ('{"kind":"time","start":1,"end":2,"variant":"9:16"}', TimeAnchor(1.0, 2.0, "9:16")),
        ('{"kind":"time","start":1,"variant":"vertical"}', TimeAnchor(1.0, None, "vertical")),
    ],
)
def test_a_valid_time_anchor_parses(selector, expected):
    assert artifact_video.parse_time_anchor(selector) == expected


@pytest.mark.parametrize(
    "selector",
    [
        None,
        "",
        "main > section:nth-of-type(2) > h2",
        '{"type":"text-quote","quote":"Fast setup","path":"index.html"}',
        '{"type":"doc-block","tab":null,"blocks":["b1"],"quote":""}',
        '{"kind":"region","x":1}',
        "{not json",
        '["kind","time"]',
    ],
)
def test_anything_else_is_not_a_time_anchor(selector):
    assert artifact_video.parse_time_anchor(selector) is None


@pytest.mark.parametrize(
    "selector",
    [
        '{"kind":"time"}',
        '{"kind":"time","start":-1}',
        '{"kind":"time","start":"12"}',
        '{"kind":"time","start":true}',
        '{"kind":"time","start":5,"end":5}',
        '{"kind":"time","start":5,"end":4}',
        '{"kind":"time","start":5,"end":"6"}',
        '{"kind":"time","start":1e999}',
        '{"kind":"time","start":NaN}',
        '{"kind":"time","start":0,"end":90000}',
        '{"kind":"time","start":1,"variant":""}',
        '{"kind":"time","start":1,"variant":9}',
        '{"kind":"time","start":1,"variant":"a\\nb"}',
        '{"kind":"time","start":1,"variant":"%s"}' % ("v" * 65),
    ],
)
def test_a_bad_time_anchor_is_refused(selector):
    with pytest.raises(TimeAnchorRefused):
        artifact_video.parse_time_anchor(selector)


@pytest.mark.parametrize(
    ("seconds", "shown"),
    [(0, "0:00"), (12.4, "0:12"), (15.99, "0:15"), (75, "1:15"), (725, "12:05"), (3723, "1:02:03")],
)
def test_times_read_as_a_player_shows_them(seconds, shown):
    assert artifact_video.format_time(seconds) == shown


# ── the sidecar and the scope line ───────────────────────────────────────


def _scenes():
    return artifact_video.parse_sidecar_scenes(json.dumps(SIDECAR).encode())


def test_the_sidecar_reader_keeps_the_scenes_and_ignores_the_rest():
    assert [scene.as_json() for scene in _scenes()] == [
        {"id": "intro", "start": 0.0, "end": 4.5, "label": "Acme intro"},
        {"id": "features", "start": 4.5, "end": 16.0, "label": "Features"},
        {"id": "pricing", "start": 16.0, "end": 26.0, "label": "Pricing"},
        {"id": "outro", "start": 26.0, "end": 30.0, "label": "Try it"},
    ]


def test_the_sidecar_reader_skips_malformed_scenes():
    sidecar = {"scenes": [
        {"id": "ok", "start": 1, "end": 2, "label": "Fine"},
        {"id": "no-label", "start": 2, "end": 3},
        {"id": "backwards", "start": 5, "end": 4, "label": "Backwards"},
        {"id": "text-times", "start": "1", "end": "2", "label": "Strings"},
        "not a scene",
        {"start": 3, "end": 4, "label": "Two\nlines   here"},
    ]}
    scenes = artifact_video.parse_sidecar_scenes(json.dumps(sidecar).encode())
    assert [(s.id, s.label) for s in scenes] == [("ok", "Fine"), ("5", "Two lines here")]


@pytest.mark.parametrize(
    "data",
    [
        b"",
        b"not json",
        b"\xff\xfe",
        b"[]",
        b'{"scenes": "intro"}',
        json.dumps({"scenes": [{"start": 0, "end": 1, "label": "x" * artifact_video.MAX_SIDECAR_BYTES}]}).encode(),
    ],
)
def test_anything_but_a_sidecar_has_no_scenes(data):
    assert artifact_video.parse_sidecar_scenes(data) == []


@pytest.mark.parametrize(
    ("anchor", "line"),
    [
        (TimeAnchor(12.4, 15.0), "At 0:12–0:15 (scene: Features)"),
        (TimeAnchor(12.4), "At 0:12 (scene: Features)"),
        (TimeAnchor(14.0, 20.0), "At 0:14–0:20 (scenes: Features, Pricing)"),
        (TimeAnchor(0.0, 30.0), "At 0:00–0:30 (scenes: Acme intro, Features, Pricing +1 more)"),
        # Past the last scene: the times alone.
        (TimeAnchor(31.0), "At 0:31"),
        # Within one second, one time.
        (TimeAnchor(12.1, 12.8), "At 0:12 (scene: Features)"),
    ],
)
def test_the_scope_line_names_the_times_and_the_scenes(anchor, line):
    assert artifact_video.scope_line(anchor, _scenes()) == line


def test_the_scope_line_without_a_sidecar_is_the_times_alone():
    assert artifact_video.scope_line(TimeAnchor(12.4, 15.0)) == "At 0:12–0:15"


def test_the_sidecar_is_read_from_the_artifact_folder(tmp_path):
    source, folder, _metadata = make_artifact(tmp_path, files={"promo.mp4": "", "promo.video.json": json.dumps(SIDECAR)})
    assert [s.id for s in artifact_video.read_sidecar_scenes(source, folder, "promo.mp4")] == [
        "intro", "features", "pricing", "outro",
    ]


def test_a_missing_oversized_or_linked_sidecar_reads_as_none(tmp_path):
    source, folder, _metadata = make_artifact(tmp_path, files={"promo.mp4": "", "big.mp4": ""})
    assert artifact_video.read_sidecar_scenes(source, folder, "promo.mp4") == []
    (folder / "big.video.json").write_text(" " * (artifact_video.MAX_SIDECAR_BYTES + 1))
    assert artifact_video.read_sidecar_scenes(source, folder, "big.mp4") == []
    outside = tmp_path / "elsewhere.json"
    outside.write_text(json.dumps(SIDECAR))
    (folder / "promo.video.json").symlink_to(outside)
    assert artifact_video.read_sidecar_scenes(source, folder, "promo.mp4") == []
    assert artifact_video.read_sidecar_scenes(source, folder, "../promo.mp4") == []


VARIANTS_SIDECAR = {
    "scenes": [{"id": "f", "start": 0, "end": 10, "label": "Features"}],
    "variants": [
        {"name": "default", "file": "promo.mp4", "aspect": "16:9", "language": "en", "extra": 1},
        {"name": "vertical", "file": "promo-9x16.mp4", "aspect": "9:16"},
        {"file": "promo-sq.mp4"},
        {"aspect": "1:1"},
        "junk",
    ],
}


def test_the_sidecar_reader_keeps_the_variants():
    sidecar = artifact_video.parse_sidecar(json.dumps(VARIANTS_SIDECAR).encode())
    assert [v.name for v in sidecar.variants] == ["default", "vertical", "promo-sq.mp4"]
    assert sidecar.variants[1].label == "9:16" and sidecar.variants[2].label == "promo-sq.mp4"
    assert [s.label for s in sidecar.scenes] == ["Features"]


@pytest.mark.parametrize("named", ["vertical", "9:16", "promo-9x16.mp4"])
def test_a_variant_is_matched_by_name_aspect_or_file(named):
    variants = artifact_video.parse_sidecar(json.dumps(VARIANTS_SIDECAR).encode()).variants
    found = artifact_video.match_variant(TimeAnchor(1.0, None, named), variants)
    assert found.name == "vertical"
    assert artifact_video.scope_line(TimeAnchor(12, 15, named), [], found) == "At 0:12–0:15 in the 9:16 version"


def test_an_unlisted_variant_is_refused_and_no_variants_means_no_check():
    variants = artifact_video.parse_sidecar(json.dumps(VARIANTS_SIDECAR).encode()).variants
    with pytest.raises(TimeAnchorRefused):
        artifact_video.match_variant(TimeAnchor(1.0, None, "square"), variants)
    assert artifact_video.match_variant(TimeAnchor(1.0, None, "square"), []) is None
    # Without a sidecar, the anchor's own name is the version.
    assert artifact_video.scope_line(TimeAnchor(3, None, "square")) == "At 0:03 in the square version"


def test_the_scope_line_is_bounded():
    scenes = [artifact_video.Scene(str(i), 0, 86400, "L" * 60) for i in range(50)]
    line = artifact_video.scope_line(TimeAnchor(80000, 86000, "v" * 64), scenes)
    assert len(line) <= artifact_video.MAX_SCOPE_LINE
    assert "+47 more" in line


def test_a_comment_sent_to_the_agent_names_its_version():
    selector = '{"kind":"time","start":12.4,"end":15,"variant":"9:16"}'
    assert _anchor_line(selector, "promo.mp4", "") == "At 0:12–0:15 in the 9:16 version in promo.mp4"


def test_a_comment_sent_to_the_agent_names_its_moment():
    selector = '{"kind":"time","start":12.4,"end":15}'
    assert _anchor_line(selector, "promo.mp4", "") == "At 0:12–0:15 in promo.mp4"
    # A malformed one is passed on as it is, as any selector is.
    assert "CSS selector" in _anchor_line('{"kind":"time","start":-3}', "promo.mp4", "")


# ── comments: the local journal ──────────────────────────────────────────


def _service(tmp_path, monkeypatch):
    folder = tmp_path / "artifact"
    folder.mkdir()
    monkeypatch.setattr(comments, "artifacts_sources_for_scan", lambda *, scope: [])
    monkeypatch.setattr(comments, "resolve_artifact_folder", lambda _sources, _artifact_id: (object(), folder, {}))
    return comments.LocalArtifactComments("11111111-1111-1111-1111-111111111111", scope=LOCAL_SCOPE)


def test_a_time_anchored_comment_round_trips(tmp_path, monkeypatch):
    service = _service(tmp_path, monkeypatch)
    selector = '{"kind":"time","start":12.4,"end":15.0}'
    created = service.create({"text": "This caption is too fast", "selector": selector})
    moment = service.create({"text": "Logo looks blurry here", "selector": '{"kind":"time","start":3}'})

    # Kept exactly as sent, and listed, resolved and filtered like any other.
    assert created["selector"] == selector
    listed = service.list_payload("open")["threads"]
    assert [t["selector"] for t in listed] == [selector, '{"kind":"time","start":3}']
    service.reply(created["id"], {"text": "Slowed it down"})
    resolved = service.status(created["id"], {"status": "resolved"})
    assert resolved["selector"] == selector
    assert [t["id"] for t in service.list_payload("open")["threads"]] == [moment["id"]]
    assert [t["id"] for t in service.list_payload("resolved")["threads"]] == [created["id"]]
    assert {t["id"] for t in service.list_payload("all")["threads"]} == {created["id"], moment["id"]}


@pytest.mark.parametrize(
    "selector",
    ['{"kind":"time","start":-1}', '{"kind":"time","start":9,"end":2}', '{"kind":"time"}',
     '{"kind":"time","start":1,"variant":""}'],
)
def test_a_bad_time_anchor_is_a_422_and_stores_nothing(tmp_path, monkeypatch, selector):
    service = _service(tmp_path, monkeypatch)
    with pytest.raises(HTTPException) as exc:
        service.create({"text": "Fix this", "selector": selector})
    assert exc.value.status_code == 422
    assert exc.value.detail.startswith("Invalid time anchor:")
    assert service.list_payload("all")["threads"] == []


@pytest.mark.parametrize(
    "selector",
    [
        None,
        "body",
        "main > section:nth-of-type(2) > h2",
        '{"type":"text-quote","quote":"Fast setup","path":"index.html"}',
        '{"type":"doc-block","tab":null,"blocks":["b1"],"quote":""}',
        "{an odd css-looking thing",
    ],
)
def test_other_selectors_are_kept_as_they_were(tmp_path, monkeypatch, selector):
    created = _service(tmp_path, monkeypatch).create({"text": "Fix this", "selector": selector})
    assert created["selector"] == selector


# ── comments: the cloud proxy ────────────────────────────────────────────


class _FakeUpstreamClient:
    def __init__(self):
        self.calls = []

    async def request(self, method, url, headers=None, content=None):
        self.calls.append(content)
        return httpx.Response(200, json={"id": "t1"}, headers={"content-type": "application/json"})


@pytest.fixture
def proxied(monkeypatch):
    from cowork.server import app

    fake = _FakeUpstreamClient()
    monkeypatch.setattr(comments_proxy, "resolve_inference_endpoint", lambda settings=None: ("https://hub.example/v1", "k"))
    monkeypatch.setattr(comments_proxy, "get_proxy_client", lambda: fake)
    return TestClient(app), fake


def test_a_cloud_thread_with_a_bad_time_anchor_never_goes_upstream(proxied):
    client, fake = proxied
    response = client.post(
        "/api/v1/artifact-comments/acme/promo/threads",
        json={"text": "Too fast", "selector": '{"kind":"time","start":15,"end":12}'},
    )
    assert response.status_code == 422
    assert "Invalid time anchor" in response.json()["detail"]
    assert fake.calls == []


@pytest.mark.parametrize(
    "selector",
    ['{"kind":"time","start":12.4,"end":15}', "#hero", '{"type":"text-quote","quote":"Hi"}'],
)
def test_a_cloud_thread_with_a_good_selector_goes_upstream_unchanged(proxied, selector):
    client, fake = proxied
    body = json.dumps({"text": "Too fast", "selector": selector}).encode()
    response = client.post(
        "/api/v1/artifact-comments/acme/promo/threads", content=body, headers={"content-type": "application/json"},
    )
    assert response.status_code == 200
    assert fake.calls == [body]


def test_a_cloud_body_that_is_not_json_is_left_to_upstream(proxied):
    client, fake = proxied
    response = client.post("/api/v1/artifact-comments/acme/promo/threads", content=b"not json")
    assert response.status_code == 200
    assert fake.calls == [b"not json"]


# ── the comment layer ────────────────────────────────────────────────────


def test_the_comment_layer_shows_a_time_anchor_as_a_general_comment():
    from cowork.services.comments_layer import LAYER_JS_V1, LAYER_JS_V2

    for js in (LAYER_JS_V1, LAYER_JS_V2):
        assert "d.comments.map(pageAnchored)" in js
        assert "JSON.parse(s).kind !== 'time'" in js


# ── serving: /drafts ─────────────────────────────────────────────────────

FILES = {
    "promo.mp4": "",
    "promo.webm": "",
    "promo.video.json": json.dumps(SIDECAR),
    "promo.poster.jpg": "",
    "notes.txt": "plain",
}


@pytest.fixture
def desktop(monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


@pytest.fixture
def served(tmp_path, monkeypatch):
    source, folder, metadata = make_artifact(tmp_path, files=FILES, metadata={"type": "video", "primary": "promo.mp4"})
    (folder / "promo.mp4").write_bytes(VIDEO)
    (folder / "promo.webm").write_bytes(VIDEO[:100])
    (folder / "promo.poster.jpg").write_bytes(b"\xff\xd8\xff\xe0 a stand-in poster")
    seen = []

    def review(*args):
        seen.append(args)
        return source, folder, metadata, True

    monkeypatch.setattr(workspace_ep, "review_artifact_and_read", reviewed_and_read(review))
    return seen


async def _get(rel, range_header="", if_range=""):
    return await workspace_ep.serve_private_draft(
        "local", ARTIFACT_HEX, rel, SimpleNamespace(query_params={}), LOCAL_SCOPE,
        range_header=range_header, if_range=if_range,
    )


async def test_a_whole_video_says_it_takes_ranges(desktop, served):
    response = await _get("promo.mp4")
    assert response.status_code == 200
    assert response.headers["content-type"] == "video/mp4"
    assert response.headers["accept-ranges"] == "bytes"
    assert "content-range" not in response.headers
    # Unchanged for every draft file: private, never sniffed, never run.
    assert response.headers["cache-control"] == "private, no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["content-security-policy"] == "sandbox"
    assert await served_body(response) == VIDEO


@pytest.mark.parametrize(
    ("header", "start", "end"),
    [
        ("bytes=0-9", 0, 10),
        ("bytes=100-355", 100, 356),
        # Open-ended, as a player seeking asks.
        ("bytes=1000-", 1000, len(VIDEO)),
        # A suffix: the last 24 bytes.
        ("bytes=-24", len(VIDEO) - 24, len(VIDEO)),
        # An end past the file is cut to it.
        ("bytes=1020-5000", 1020, len(VIDEO)),
    ],
)
async def test_a_range_of_a_video_is_a_206_with_those_bytes(desktop, served, header, start, end):
    response = await _get("promo.mp4", header)
    assert response.status_code == 206
    assert response.headers["content-range"] == f"bytes {start}-{end - 1}/{len(VIDEO)}"
    assert response.headers["content-length"] == str(end - start)
    assert response.headers["accept-ranges"] == "bytes"
    assert response.headers["content-type"] == "video/mp4"
    assert await served_body(response) == VIDEO[start:end]


@pytest.mark.parametrize("header", ["bytes=1024-", "bytes=5000-6000"])
async def test_a_range_past_the_end_is_a_416_naming_the_size(desktop, served, header):
    with pytest.raises(HTTPException) as exc:
        await _get("promo.mp4", header)
    assert exc.value.status_code == 416
    assert exc.value.headers == {"Content-Range": f"bytes */{len(VIDEO)}"}


@pytest.mark.parametrize("header", ["items=0-9", "bytes", "bytes=9-3"])
async def test_a_malformed_range_is_a_400(desktop, served, header):
    with pytest.raises(HTTPException) as exc:
        await _get("promo.mp4", header)
    assert exc.value.status_code == 400


@pytest.mark.parametrize(
    ("header", "if_range"),
    [("bytes=0-9,20-29", ""), ("bytes=0-9", '"an-etag"')],
)
async def test_several_ranges_or_an_if_range_get_the_whole_video(desktop, served, header, if_range):
    response = await _get("promo.mp4", header, if_range)
    assert response.status_code == 200
    assert await served_body(response) == VIDEO


async def test_a_webm_is_served_as_webm_with_ranges(desktop, served):
    response = await _get("promo.webm", "bytes=10-19")
    assert response.status_code == 206
    assert response.headers["content-type"] == "video/webm"
    assert await served_body(response) == VIDEO[10:20]


@pytest.mark.parametrize(
    ("rel", "media_type"),
    [("promo.video.json", "application/json"), ("promo.poster.jpg", "image/jpeg"), ("notes.txt", "text/plain")],
)
async def test_the_sidecar_and_poster_are_served_whole_with_their_types(desktop, served, rel, media_type):
    # Only videos take ranges: anything else ignores the header, as before.
    response = await _get(rel, "bytes=0-3")
    assert response.status_code == 200
    assert response.headers["content-type"].split(";")[0] == media_type
    assert "accept-ranges" not in response.headers
    await served_body(response)


async def test_the_sidecar_body_is_the_json_on_disk(desktop, served):
    response = await _get("promo.video.json")
    assert json.loads(await served_body(response)) == SIDECAR


@pytest.mark.parametrize("rel", ["../secret.txt", "promo.mp4/../../secret.txt", ".revisions/manifest.json"])
async def test_the_path_checks_still_refuse_with_a_range(desktop, served, rel):
    with pytest.raises(HTTPException) as exc:
        await _get(rel, "bytes=0-9")
    assert exc.value.status_code in (400, 404)


async def test_a_reviewer_refusal_still_refuses_the_video(desktop, tmp_path, monkeypatch):
    def refuse(*_args):
        raise HTTPException(status_code=404, detail="Artifact not found")

    monkeypatch.setattr(workspace_ep, "review_artifact_and_read", reviewed_and_read(refuse))
    with pytest.raises(HTTPException) as exc:
        await _get("promo.mp4", "bytes=0-9")
    assert exc.value.status_code == 404


# ── serving: the whole app ───────────────────────────────────────────────


@pytest.fixture
def app_client(desktop, served):
    from cowork.server import create_app

    client = TestClient(create_app())
    client.app.dependency_overrides[get_tenant_scope] = lambda: LOCAL_SCOPE
    return client


def test_the_range_header_reaches_the_route_through_the_whole_app(app_client, served):
    response = app_client.get(f"/api/v1/artifacts/drafts/local/{ARTIFACT_HEX}/promo.mp4", headers={"Range": "bytes=-16"})
    assert response.status_code == 206
    assert response.content == VIDEO[-16:]
    assert response.headers["content-range"] == f"bytes {len(VIDEO) - 16}-{len(VIDEO) - 1}/{len(VIDEO)}"
    unsatisfiable = app_client.get(
        f"/api/v1/artifacts/drafts/local/{ARTIFACT_HEX}/promo.mp4", headers={"Range": "bytes=9999-"},
    )
    assert unsatisfiable.status_code == 416
    assert unsatisfiable.headers["content-range"] == f"bytes */{len(VIDEO)}"


def test_a_video_range_goes_out_while_content_safety_checks_are_required(app_client, served, monkeypatch):
    """A video served as video/mp4 with nosniff keeps its ranges, so a player
    can seek; any other file still goes whole through the safety check."""
    monkeypatch.setenv("COWORK_CONTENT_SAFETY_REQUIRED", "true")
    url = f"/api/v1/artifacts/drafts/local/{ARTIFACT_HEX}"
    video = app_client.get(f"{url}/promo.mp4", headers={"Range": "bytes=0-9"})
    assert video.status_code == 206 and video.content == VIDEO[:10]
    assert video.headers["accept-ranges"] == "bytes" and video.headers["x-content-type-options"] == "nosniff"
    other = app_client.get(f"{url}/promo.video.json", headers={"Range": "bytes=0-9"})
    assert other.status_code == 503


def test_a_whole_video_goes_out_while_content_safety_checks_are_required(app_client, served, monkeypatch):
    monkeypatch.setenv("COWORK_CONTENT_SAFETY_REQUIRED", "true")
    url = f"/api/v1/artifacts/drafts/local/{ARTIFACT_HEX}"
    video = app_client.get(f"{url}/promo.mp4")
    assert video.status_code == 200 and video.content == VIDEO
    assert video.headers["x-content-type-options"] == "nosniff"
    assert app_client.get(f"{url}/promo.video.json").status_code == 503


MP4_HEAD = b"\x00\x00\x00\x18ftypisom"
WEBM_HEAD = b"\x1a\x45\xdf\xa3" + b"\x00" * 8
NOSNIFF = {"X-Content-Type-Options": "nosniff"}


@pytest.mark.parametrize("media_type,headers,head,allowed", [
    ("video/mp4", NOSNIFF, MP4_HEAD, True),
    ("video/webm", NOSNIFF, WEBM_HEAD, True),
    ("video/mp4", {}, MP4_HEAD, False),
    ("application/json", NOSNIFF, MP4_HEAD, False),
    ("text/plain", NOSNIFF, MP4_HEAD, False),
    # The extension alone isn't enough: a page or a script named .mp4 is checked.
    ("video/mp4", NOSNIFF, b"<html><body>", False),
    ("video/webm", NOSNIFF, MP4_HEAD, False),
    ("video/mp4", NOSNIFF, None, False),
])
@pytest.mark.parametrize("status_code", [200, 206])
async def test_only_a_nosniff_video_skips_the_safety_check(monkeypatch, media_type, headers, head, allowed, status_code):
    from contextlib import ExitStack

    from cowork.api.v1.pinned_response import PinnedStreamingResponse

    monkeypatch.setenv("COWORK_CONTENT_SAFETY_REQUIRED", "true")
    response = PinnedStreamingResponse(
        iter([b"0123456789"]), resources=ExitStack(), scope=LOCAL_SCOPE,
        media_type=media_type, status_code=status_code, headers=headers,
        head=None if head is None else (lambda: head),
    )
    sent = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "http.disconnect"}

    if allowed:
        await response({"type": "http", "method": "GET", "headers": []}, receive, send)
        assert sent[0]["status"] == status_code and sent[-1].get("body", b"") in (b"", b"0123456789")
    else:
        with pytest.raises(HTTPException) as exc:
            await response({"type": "http", "method": "GET", "headers": []}, receive, send)
        assert exc.value.status_code == 503 and sent == []


def test_a_range_request_without_the_bearer_is_refused(desktop, served, monkeypatch):
    from cowork.server import create_app

    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    get_app_settings.cache_clear()
    client = TestClient(create_app())
    for headers in ({}, {"Authorization": "Bearer not-the-token"}):
        response = client.get(
            f"/api/v1/artifacts/drafts/local/{ARTIFACT_HEX}/promo.mp4", headers={**headers, "Range": "bytes=0-9"},
        )
        assert response.status_code == 401
        assert response.content != VIDEO[:10]
    # The lookup that authorizes a reader never ran.
    assert served == []


# ── sound tracks (ENG-6108) ──────────────────────────────────────────────


def test_the_sidecars_audio_is_read_and_unknown_fields_ignored():
    sidecar = artifact_video.parse_sidecar(json.dumps({**SIDECAR, "audio": {
        "music": {"file": "promo.music.mp3", "source": "generated", "prompt": "upbeat", "on": True, "volume": 0.6},
        "voiceover": {
            "file": "promo.voice.mp3", "voice": {"id": "voice-a1", "name": "Ava"}, "speed": 1.0, "on": False,
            "lines": [
                {"start": 4, "end": 7.5, "text": "Meet  Acme.", "file": "line-1.mp3"},
                {"start": 9, "end": 8, "text": "backwards"}, {"start": 1, "text": "no end"}, "junk",
            ],
        },
        "sfx": "not a track",
        "future": {"x": 1},
    }}).encode())

    audio = sidecar.audio
    assert audio.music == artifact_video.AudioTrack("promo.music.mp3", True, 0.6)
    assert audio.voiceover.track.on is False
    assert (audio.voiceover.voice_id, audio.voiceover.voice_name) == ("voice-a1", "Ava")
    assert audio.voiceover.lines == (artifact_video.VoiceLine(4.0, 7.5, "Meet Acme.", "line-1.mp3"),)
    assert audio.sfx is None and audio.has("music") and audio.has("voice") and not audio.has("sfx")
    assert artifact_video.parse_sidecar(json.dumps(SIDECAR).encode()).audio.listed is False


@pytest.mark.parametrize(("anchor", "line"), [
    (TimeAnchor(12, 20, track="voice"), "Voice-over, 0:12–0:20 (scenes: Features, Pricing)"),
    (TimeAnchor(0, track="music"), "Music, whole video"),
    (TimeAnchor(3, 5, "9:16", "sfx"), "Sound effects, 0:03–0:05 in the 9:16 version (scenes: Acme intro, Features)"),
])
def test_a_track_scope_line(anchor, line):
    scenes = artifact_video.parse_sidecar_scenes(json.dumps(SIDECAR).encode())
    assert artifact_video.scope_line(anchor, scenes) == line


def test_a_track_anchor_round_trips_and_a_bad_track_is_refused():
    anchor = artifact_video.time_anchor_from_mapping({"kind": "time", "start": 12, "end": 20, "track": "voice"})
    assert anchor.as_json() == {"kind": "time", "start": 12.0, "end": 20.0, "track": "voice"}
    with pytest.raises(TimeAnchorRefused):
        artifact_video.time_anchor_from_mapping({"kind": "time", "start": 1, "track": "voiceover"})


async def test_a_sound_stem_streams_with_ranges(desktop, served, tmp_path):
    folder = served_folder(served, tmp_path)
    (folder / "promo.voice.mp3").write_bytes(VIDEO)
    response = await _get("promo.voice.mp3", "bytes=0-9")
    assert response.status_code == 206 and response.headers["content-type"] == "audio/mpeg"
    assert await served_body(response) == VIDEO[:10]


def served_folder(served, tmp_path):
    """The artifact folder the ``served`` fixture made."""
    (folder,) = {p.parent for p in tmp_path.rglob("promo.mp4")}
    return folder


@pytest.mark.parametrize("media_type,head", [
    ("audio/mpeg", b"ID3\x04\x00" + b"\x00" * 7),
    ("audio/mpeg", b"\xff\xfb\x90\x64" + b"\x00" * 8),
    ("audio/wav", b"RIFF\x24\x08\x00\x00WAVE"),
    ("audio/mp4", b"\x00\x00\x00\x20ftypM4A "),
])
async def test_a_nosniff_sound_stem_skips_the_safety_check(monkeypatch, media_type, head):
    from contextlib import ExitStack

    from cowork.api.v1.pinned_response import PinnedStreamingResponse

    monkeypatch.setenv("COWORK_CONTENT_SAFETY_REQUIRED", "true")
    response = PinnedStreamingResponse(
        iter([b"0123456789"]), resources=ExitStack(), scope=LOCAL_SCOPE,
        media_type=media_type, status_code=206, headers={"X-Content-Type-Options": "nosniff"},
        head=lambda: head,
    )
    sent = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "http.disconnect"}

    await response({"type": "http", "method": "GET", "headers": []}, receive, send)
    assert sent[0]["status"] == 206


@pytest.mark.parametrize("media_type,head", [
    ("audio/mpeg", b"<script>x</s"), ("audio/wav", b"RIFF\x00\x00\x00\x00AVI "), ("audio/mp4", b"PK\x03\x04" + b"\x00" * 8),
])
def test_a_stem_that_isnt_its_container_is_not_exempt(media_type, head):
    from cowork.api.v1.pinned_response import media_head_matches

    assert media_head_matches(media_type, head) is False


def test_a_draft_named_mp4_that_isnt_one_is_checked_as_before(app_client, served, tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_CONTENT_SAFETY_REQUIRED", "true")
    folder = served_folder(served, tmp_path)
    (folder / "promo.mp4").write_bytes(b"<html><script>alert(1)</script></html>")
    url = f"/api/v1/artifacts/drafts/local/{ARTIFACT_HEX}/promo.mp4"
    assert app_client.get(url).status_code == 503
    assert app_client.get(url, headers={"Range": "bytes=0-9"}).status_code == 503


@pytest.mark.parametrize(("track", "expected"), [
    ({"file": "promo.music.mp3", "volume": 0.25}, artifact_video.AudioTrack("promo.music.mp3", True, 0.25)),
    # The client's range: clamped to 0..1, 1 when missing.
    ({"file": "promo.music.mp3", "volume": 7}, artifact_video.AudioTrack("promo.music.mp3", True, 1.0)),
    ({"file": "promo.music.mp3", "volume": -1}, artifact_video.AudioTrack("promo.music.mp3", True, 0.0)),
    ({"file": "promo.music.wav", "on": False}, artifact_video.AudioTrack("promo.music.wav", False, 1.0)),
    # No stem file beside the video: no track, as the client reads it.
    ({"volume": 0.5}, None),
    ({"file": "../elsewhere.mp3"}, None),
    ({"file": "sub/dir.mp3"}, None),
    ({"file": ".hidden.mp3"}, None),
    ({"file": "promo.music.ogg"}, None),
])
def test_a_track_is_read_as_the_client_reads_it(track, expected):
    sidecar = artifact_video.parse_sidecar(json.dumps({**SIDECAR, "audio": {"music": track}}).encode())
    assert sidecar.audio.music == expected


@pytest.mark.parametrize("has_pread", [True, False])
def test_the_head_is_read_without_moving_the_offset(tmp_path, monkeypatch, has_pread):
    """Windows has no os.pread: the head is read by a seek there and back."""
    import os

    path = tmp_path / "clip.mp4"
    path.write_bytes(VIDEO)
    if not has_pread:
        monkeypatch.delattr(os, "pread", raising=False)
    fd = os.open(path, os.O_RDONLY)
    try:
        os.lseek(fd, 100, os.SEEK_SET)
        assert workspace_ep._read_head(fd, 12) == VIDEO[:12]
        assert os.lseek(fd, 0, os.SEEK_CUR) == 100
    finally:
        os.close(fd)
