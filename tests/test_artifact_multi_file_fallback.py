"""Multi-file HTML artifacts on an anton without the bundle module (ENG-5509).

The server imports `anton.core.artifacts.bundle` lazily and fails closed: with
an older anton every artifact reads as single-file, so the listing, the
download, versions, drafts and channel delivery behave as before. And the
COWORK_MULTI_FILE_ARTIFACTS switch reaches anton's settings and publisher only
where they take it. These run on any anton; the bundle's own behaviour is in
test_artifact_multi_file.py.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from cowork.common.settings.app_settings import get_app_settings
from cowork.services import artifact_bundle
from cowork.services.artifact_identity import ensure_full_id
from cowork.services.artifact_metadata import ArtifactMetadata
from cowork.services.artifact_revisions import current_source, revision_file

PAGE = '<!doctype html><img src="assets/logo.svg"><h1>Deck</h1>\n'
LOGO = '<svg xmlns="http://www.w3.org/2000/svg"><circle r="1"/></svg>'


@pytest.fixture
def no_bundle(monkeypatch):
    monkeypatch.setattr(artifact_bundle, "bundle_api", lambda: None)


@pytest.fixture
def deck(tmp_path):
    folder = tmp_path / "q4-deck"
    (folder / "assets").mkdir(parents=True)
    (folder / "index.html").write_text(PAGE)
    (folder / "assets" / "logo.svg").write_text(LOGO)
    document = {"id": uuid4().hex[:8], "slug": "q4-deck", "type": "html-app", "primary": "index.html"}
    (folder / "metadata.json").write_text(json.dumps(document))
    artifact_id, metadata = ensure_full_id(folder, ArtifactMetadata.model_validate(document))
    return folder, metadata, artifact_id


def test_the_listing_and_download_are_the_page_alone(no_bundle, deck):
    folder, metadata, _ = deck
    listed = artifact_bundle.list_files(folder, metadata)
    assert listed["multi_file"] is False
    assert [f["path"] for f in listed["files"]] == ["index.html"]
    download = artifact_bundle.build_download(folder, metadata, "auto")
    try:
        assert (download.filename, download.body.read()) == ("q4-deck.html", PAGE.encode())
    finally:
        download.body.close()


def test_versions_track_the_page_alone(no_bundle, deck):
    folder, metadata, artifact_id = deck
    first = current_source(folder, metadata, artifact_id)["revision"]
    assert "bundleHash" not in first
    (folder / "assets" / "logo.svg").write_text("<svg/>")
    assert current_source(folder, metadata, artifact_id)["revision"]["id"] == first["id"]
    assert revision_file(folder, metadata, first["id"], "index.html").data == PAGE.encode()
    with pytest.raises(FileNotFoundError):
        revision_file(folder, metadata, first["id"], "assets/logo.svg")


def test_drafts_serve_as_before(no_bundle):
    assert artifact_bundle.serves_as_bundle(ArtifactMetadata.model_validate({"type": "html-app"})) is False


def test_a_channel_turn_sends_the_page_itself(no_bundle, tmp_path):
    from cowork.channels.runtime import TurnFile, read_turn_files
    from cowork.services.artifact_roots import project_artifacts_base

    project = tmp_path / "project"
    project.mkdir()
    folder = project_artifacts_base(str(project)) / "deck"
    (folder / "assets").mkdir(parents=True)
    (folder / "index.html").write_text(PAGE)
    (folder / "assets" / "logo.svg").write_text(LOGO)
    (folder / "metadata.json").write_text(json.dumps({"type": "html-app", "primary": "index.html"}))
    files = read_turn_files(project_path=str(project), paths=[str(folder / "index.html")], max_bytes=1 << 20)
    assert files == [TurnFile(filename="index.html", data=PAGE.encode())]


# ── the switch ────────────────────────────────────────────────────────────


@pytest.mark.parametrize("on", [False, True])
def test_the_switch_reaches_antons_settings_and_publisher(monkeypatch, on):
    from cowork.harnesses.anton_harness.harness import _apply_server_flags
    from cowork.services.publish import multi_file_kwargs

    monkeypatch.setenv("COWORK_MULTI_FILE_ARTIFACTS", "true" if on else "false")
    get_app_settings.cache_clear()
    try:
        settings = SimpleNamespace(multi_file_artifacts=False)
        assert _apply_server_flags(settings) == (["multi_file_artifacts"] if on else [])
        assert settings.multi_file_artifacts is on

        def takes(path, *, multi_file=False):
            return multi_file

        def older(path):
            return None

        assert multi_file_kwargs(takes) == ({"multi_file": True} if on else {})
        assert multi_file_kwargs(older) == {}
        # An anton without the setting is left alone.
        assert _apply_server_flags(SimpleNamespace()) == []
    finally:
        get_app_settings.cache_clear()


def test_the_switch_is_off_by_default_and_on_for_staging():
    import yaml

    get_app_settings.cache_clear()
    assert type(get_app_settings()).model_fields["multi_file_artifacts"].default is False
    values = yaml.safe_load(
        (Path(__file__).parents[1] / "deployment" / "cowork-server" / "values-staging.yaml").read_text()
    )
    found = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("name") == "COWORK_MULTI_FILE_ARTIFACTS":
                found.append(node.get("value"))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(values)
    assert found == ["true"]


def test_the_bundle_gate_fails_once_the_lock_promises_the_module(monkeypatch):
    """The multi-file security tests skip only while the locked anton predates
    the bundle module; a floor past it makes a missing module a failure."""
    from packaging.version import Version

    from tests.support import anton_bundle

    monkeypatch.setattr(anton_bundle.importlib.util, "find_spec", lambda name: None)
    monkeypatch.setattr(anton_bundle, "anton_floor", lambda: Version("2.26.12.16.1rc1"))
    with pytest.raises(pytest.fail.Exception):
        anton_bundle.require_bundle()
    monkeypatch.setattr(anton_bundle, "anton_floor", lambda: anton_bundle.LAST_ANTON_WITHOUT_BUNDLE)
    with pytest.raises(pytest.skip.Exception):
        anton_bundle.require_bundle()
