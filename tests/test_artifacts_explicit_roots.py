"""The artifacts service works over roots it is given, not roots it discovers.

In org mode projects live at `<root>/<org_id>/<project>`, one level deeper than
the module-level scan looks, so discovery returns nothing there. The card also
carries projectId/projectName because the client must stop deriving an
artifact's project from its filesystem path.
"""
from __future__ import annotations

import asyncio
import io
import json
import os
import threading
import urllib.error
from pathlib import Path
from uuid import UUID

import pytest

from cowork.common.paths import pinned_dir
from cowork.db.scoped import LOCAL_SCOPE
from cowork.services import artifacts as a
from cowork.services import artifact_identity


def _make_artifact(base, slug, *, files: dict[str, str], meta: dict):
    folder = base / slug
    folder.mkdir(parents=True, exist_ok=True)
    for rel, body in files.items():
        path = folder / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    (folder / "metadata.json").write_text(json.dumps(meta))
    return folder


@pytest.fixture
def source(tmp_path):
    base = tmp_path / "org-1" / "proj" / ".anton" / "artifacts"
    base.mkdir(parents=True)
    return a.ProjectArtifacts(base=base, project_id="p-1", project_name="Proj")


def test_list_artifacts_reads_the_given_root(source):
    _make_artifact(source.base, "dash", files={"index.html": "<html></html>"},
                   meta={"slug": "dash", "name": "Dash", "type": "html-app"})

    cards = [card.to_json() for card in a.list_artifacts([source])]

    assert [c["slug"] for c in cards] == ["dash"]


def test_card_carries_project_identity(source):
    _make_artifact(source.base, "dash", files={"index.html": "<html></html>"},
                   meta={"slug": "dash", "name": "Dash", "type": "html-app"})

    card = a.list_artifacts([source])[0].to_json()

    assert card["projectId"] == "p-1"
    assert card["projectName"] == "Proj"


def test_list_artifacts_merges_several_roots(tmp_path):
    first = a.ProjectArtifacts(base=tmp_path / "a" / ".anton" / "artifacts",
                               project_id="p-1", project_name="A")
    second = a.ProjectArtifacts(base=tmp_path / "b" / ".anton" / "artifacts",
                                project_id="p-2", project_name="B")
    _make_artifact(first.base, "one", files={"a.md": "1"}, meta={"slug": "one", "type": "document"})
    _make_artifact(second.base, "two", files={"b.md": "2"}, meta={"slug": "two", "type": "document"})

    cards = [card.to_json() for card in a.list_artifacts([first, second])]

    assert {c["slug"]: c["projectName"] for c in cards} == {"one": "A", "two": "B"}


def test_list_artifacts_empty_for_no_sources():
    assert a.list_artifacts([]) == []


def test_list_artifacts_skips_a_missing_root(tmp_path):
    absent = a.ProjectArtifacts(base=tmp_path / "gone" / ".anton" / "artifacts",
                                project_id="p-9", project_name="Gone")
    assert a.list_artifacts([absent]) == []


def _file_identity(path: Path) -> tuple[int, int, int, int]:
    value = path.stat(follow_symlinks=False)
    return value.st_dev, value.st_ino, value.st_mtime_ns, value.st_ctime_ns


def test_list_derives_legacy_id_without_mutating_metadata(source):
    metadata = {
        "id": "a1b2c3d4",
        "slug": "dash",
        "createdAt": "2026-08-28T12:00:00Z",
        "primary": "index.html",
        "type": "html-app",
    }
    folder = _make_artifact(
        source.base,
        "dash",
        files={"index.html": "<html></html>"},
        meta=metadata,
    )
    metadata_path = folder / "metadata.json"
    before = metadata_path.read_bytes()
    before_identity = _file_identity(metadata_path)

    card = a.list_artifacts([source])[0].to_json()

    assert UUID(card["id"]).hex == card["id"]
    assert card["id"].startswith("a1b2c3d4")
    assert card["artifactKey"] == f"artifact/{UUID(card['id'])}"
    assert f"/drafts/{source.project_id}/{card['id']}/" in card["draftUrl"]
    assert metadata_path.read_bytes() == before
    assert _file_identity(metadata_path) == before_identity


def test_list_uses_stable_id_without_persisting_the_normalized_metadata(source):
    stable_id = "55555555-5555-4555-8555-555555555555"
    metadata = {
        "id": "a1b2c3d4",
        "stableId": stable_id,
        "slug": "dash",
        "createdAt": "2026-08-28T12:00:00Z",
        "type": "document",
    }
    folder = _make_artifact(
        source.base,
        "dash",
        files={"brief.md": "hello"},
        meta=metadata,
    )
    metadata_path = folder / "metadata.json"
    before = metadata_path.read_bytes()

    card = a.list_artifacts([source])[0].to_json()

    assert card["id"] == UUID(stable_id).hex
    assert metadata_path.read_bytes() == before
    assert json.loads(before)["stableId"] == stable_id


def test_list_derives_an_id_for_idless_metadata_without_persisting_it(source):
    folder = _make_artifact(
        source.base,
        "idless",
        files={"brief.md": "hello"},
        meta={
            "slug": "idless",
            "createdAt": "2026-08-28T12:00:00Z",
            "type": "document",
        },
    )
    metadata_path = folder / "metadata.json"

    card = a.list_artifacts([source])[0].to_json()

    assert UUID(card["id"]).hex == card["id"]
    assert "id" not in json.loads(metadata_path.read_text(encoding="utf-8"))


def test_list_call_graph_does_not_reach_mutating_identity_or_card_helpers(
    source, monkeypatch
):
    _make_artifact(
        source.base,
        "dash",
        files={"index.html": "<html></html>"},
        meta={"id": "a1b2c3d4", "slug": "dash", "type": "html-app"},
    )

    def unexpected(*_args, **_kwargs):
        pytest.fail("read-only listing reached a mutating helper")

    monkeypatch.setattr(artifact_identity, "ensure_full_id", unexpected)
    monkeypatch.setattr(artifact_identity, "_write_metadata", unexpected)
    monkeypatch.setattr(artifact_identity.os, "utime", unexpected)
    monkeypatch.setattr(a, "_is_modified", unexpected)
    monkeypatch.setattr(a, "_write_published_map_pinned", unexpected)

    assert a.list_artifacts([source])[0].to_json()["slug"] == "dash"


def test_list_does_not_self_heal_the_published_map(source, monkeypatch):
    folder = _make_artifact(
        source.base,
        "dash",
        files={"index.html": "<html></html>"},
        meta={
            "id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            "slug": "dash",
            "primary": "index.html",
            "type": "html-app",
        },
    )
    published_path = folder / ".published.json"
    published_path.write_text(
        json.dumps(
            {
                "index.html": {
                    "published": True,
                    "report_id": "report-id",
                    "published_mtime": 1,
                    "last_md5": "unchanged",
                }
            }
        ),
        encoding="utf-8",
    )
    before = published_path.read_bytes()
    before_identity = _file_identity(published_path)
    monkeypatch.setattr(
        "cowork.services.publish.compute_publish_md5",
        lambda *_args, **_kwargs: "unchanged",
    )
    monkeypatch.setattr(
        a,
        "_write_published_map_pinned",
        lambda *_args, **_kwargs: pytest.fail("listing attempted publish-map heal"),
    )

    card = a.list_artifacts([source])[0].to_json()

    assert card["modified"] is False
    assert published_path.read_bytes() == before
    assert _file_identity(published_path) == before_identity


def test_list_still_reports_a_real_published_content_change(source, monkeypatch):
    folder = _make_artifact(
        source.base,
        "dash",
        files={"index.html": "<html>changed</html>"},
        meta={
            "id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            "slug": "dash",
            "primary": "index.html",
            "type": "html-app",
        },
    )
    (folder / ".published.json").write_text(
        json.dumps(
            {
                "index.html": {
                    "published": True,
                    "report_id": "report-id",
                    "published_mtime": 1,
                    "last_md5": "before",
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "cowork.services.publish.compute_publish_md5",
        lambda *_args, **_kwargs: "after",
    )

    assert a.list_artifacts([source])[0].to_json()["modified"] is True


def test_read_only_list_card_matches_the_canonical_card_shape(source, monkeypatch):
    folder = _make_artifact(
        source.base,
        "dash",
        files={"index.html": "<html></html>"},
        meta={
            "id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa",
            "slug": "dash",
            "name": "Dashboard",
            "primary": "index.html",
            "type": "html-app",
        },
    )
    monkeypatch.setattr(a.time, "time", lambda: folder.stat().st_mtime + 1)

    listed = a.list_artifacts([source])[0].to_json()
    # The list names each card's own root, so its serve URL is built from that
    # root rather than found by a scan; the canonical card is given the same.
    canonical = a.card_for_folder(
        folder,
        scope=LOCAL_SCOPE,
        project_id=source.project_id,
        project_name=source.project_name,
        artifacts_base=source.base,
    ).to_json()

    assert listed == canonical


def test_serve_url_is_empty_in_org_mode(source, monkeypatch):
    folder = _make_artifact(source.base, "dash", files={"index.html": "<html></html>"},
                            meta={"slug": "dash", "type": "html-app"})
    monkeypatch.setattr(a, "_org_mode", lambda: True)

    card = a.card_for_folder(folder, project_id="p-1", project_name="Proj", scope=LOCAL_SCOPE).to_json()

    assert card["serveUrl"] == ""


def test_serve_url_still_built_in_desktop_mode(tmp_path, monkeypatch):
    # Paired with the test above: an unconditional `return ""` would pass that
    # one and silently break desktop preview.
    from cowork.common.settings.app_settings import get_app_settings

    projects_root = Path(get_app_settings().project.root_dir)
    base = projects_root / "served-proj" / ".anton" / "artifacts"
    folder = _make_artifact(base, "dash", files={"index.html": "<html></html>"},
                            meta={"slug": "dash", "type": "html-app"})
    monkeypatch.setattr(a, "_org_mode", lambda: False)

    assert a.serve_url_for(folder / "index.html", scope=LOCAL_SCOPE).startswith("/api/v1/artifacts/serve/")


def test_owner_side_access_fields_are_absent_in_org_mode(source, monkeypatch):
    # accessPassword is plaintext. Stripping it only at the list endpoint would
    # still leak it through inline chat cards, which call card_for_folder too.
    folder = _make_artifact(source.base, "dash", files={"index.html": "<html></html>"},
                            meta={"slug": "dash", "type": "html-app"})
    (folder / ".published.json").write_text(json.dumps({
        "index.html": {"report_id": "rid", "url": "u", "published": True,
                       "mode": "password", "access_password": "s3cret",
                       "requires_password": True, "emails": ["x@example.com"]},
    }))
    monkeypatch.setattr(a, "_org_mode", lambda: True)

    card = a.card_for_folder(folder, project_id="p-1", project_name="Proj", scope=LOCAL_SCOPE).to_json()

    assert "accessPassword" not in card
    assert "accessEmails" not in card
    assert card["accessMode"] == "password"  # the badge still needs the mode


def test_owner_side_access_fields_remain_in_desktop_mode(source, monkeypatch):
    folder = _make_artifact(source.base, "dash", files={"index.html": "<html></html>"},
                            meta={"slug": "dash", "type": "html-app"})
    (folder / ".published.json").write_text(json.dumps({
        "index.html": {"report_id": "rid", "url": "u", "published": True,
                       "mode": "password", "access_password": "s3cret",
                       "requires_password": True},
    }))
    monkeypatch.setattr(a, "_org_mode", lambda: False)

    card = a.card_for_folder(folder, scope=LOCAL_SCOPE).to_json()

    assert card["accessPassword"] == "s3cret"


def test_load_published_map_reads_record(source):
    folder = _make_artifact(source.base, "dash", files={"index.html": "<html></html>"},
                            meta={"slug": "dash", "type": "html-app"})
    (folder / ".published.json").write_text(json.dumps({"index.html": {"report_id": "rid"}}))

    assert a.load_published_map(folder)["index.html"]["report_id"] == "rid"


def test_load_published_map_empty_when_absent(source):
    folder = _make_artifact(source.base, "dash", files={"index.html": "<html></html>"},
                            meta={"slug": "dash", "type": "html-app"})
    assert a.load_published_map(folder) == {}


def test_delete_artifact_removes_folder_after_unpublish(source, monkeypatch):
    folder = _make_artifact(source.base, "dash", files={"index.html": "<html></html>"},
                            meta={"slug": "dash", "type": "html-app"})
    (folder / ".published.json").write_text(
        json.dumps({"index.html": {"report_id": "rid", "url": "u", "published": True}})
    )
    calls = []
    monkeypatch.setattr(
        "cowork.services.publish.unpublish_artifact",
        lambda art, **kw: calls.append((art, kw.get("api_key"))) or {"status": "ok"},
    )

    a.delete_artifact(folder, artifacts_base=source.base, api_key="k",
                      publish_url="https://api.staging.mindshub.ai")

    assert calls and calls[0][1] == "k"
    assert not folder.exists()


def test_delete_artifact_without_publish_record_just_removes_it(source, monkeypatch):
    folder = _make_artifact(source.base, "dash", files={"index.html": "<html></html>"},
                            meta={"slug": "dash", "type": "html-app"})
    calls = []
    monkeypatch.setattr("cowork.services.publish.unpublish_artifact",
                        lambda art, **kw: calls.append(art))

    a.delete_artifact(folder, artifacts_base=source.base, api_key="k",
                      publish_url="https://api.staging.mindshub.ai")

    assert calls == []
    assert not folder.exists()


def test_delete_artifact_keeps_folder_when_unpublish_fails(source, monkeypatch):
    folder = _make_artifact(source.base, "dash", files={"index.html": "<html></html>"},
                            meta={"slug": "dash", "type": "html-app"})
    (folder / ".published.json").write_text(
        json.dumps({"index.html": {"report_id": "rid", "published": True}})
    )

    def boom(art, **kw):
        raise RuntimeError("Unpublishing failed: HTTP Error 500")

    monkeypatch.setattr("cowork.services.publish.unpublish_artifact", boom)

    with pytest.raises(RuntimeError):
        a.delete_artifact(folder, artifacts_base=source.base, api_key="k",
                          publish_url="https://api.staging.mindshub.ai")
    assert folder.exists()


def test_delete_takes_down_a_page_whose_primary_file_is_gone(source, monkeypatch):
    # ENG-4455: the page used to be only logged as orphaned and left up, with
    # nothing left pointing at it once the folder went.
    folder = _make_artifact(source.base, "dash", files={"other.txt": "x"},
                            meta={"slug": "dash", "type": "document"})
    (folder / ".published.json").write_text(
        json.dumps({"index.html": {"report_id": "rid", "url": "https://view.example/r/1",
                                   "published": True}})
    )
    by_path, by_id = [], []
    monkeypatch.setattr("cowork.services.publish.unpublish_artifact",
                        lambda art, **kw: by_path.append(art))
    monkeypatch.setattr(a, "_unpublish_identifier",
                        lambda identifier, entry, **kw: by_id.append((identifier, kw["api_key"])))

    a.delete_artifact(folder, artifacts_base=source.base, api_key="k",
                      publish_url="https://api.staging.mindshub.ai")

    assert by_path == []
    assert by_id == [("rid", "k")]
    assert not folder.exists()


def test_delete_keeps_folder_when_a_missing_primary_page_fails_to_come_down(source, monkeypatch):
    folder = _make_artifact(source.base, "dash", files={"other.txt": "x"},
                            meta={"slug": "dash", "type": "document"})
    (folder / ".published.json").write_text(
        json.dumps({"index.html": {"report_id": "rid", "published": True}})
    )

    def boom(identifier, entry, **kw):
        raise RuntimeError("Unpublishing failed: HTTP Error 500")

    monkeypatch.setattr(a, "_unpublish_identifier", boom)

    with pytest.raises(RuntimeError):
        a.delete_artifact(folder, artifacts_base=source.base, api_key="k",
                          publish_url="https://api.staging.mindshub.ai")
    assert folder.exists()


def test_delete_artifact_rejects_folder_outside_the_given_root(source, tmp_path):
    outside = tmp_path / "elsewhere" / "evil"
    outside.mkdir(parents=True)
    (outside / "metadata.json").write_text(json.dumps({"slug": "evil", "type": "document"}))

    with pytest.raises(FileNotFoundError):
        a.delete_artifact(outside, artifacts_base=source.base, api_key="k",
                          publish_url="https://api.staging.mindshub.ai")
    assert outside.exists()


def test_list_artifacts_caps_before_building_cards(source, monkeypatch):
    """ENG-2436: the 80-item cap is applied before card work, not after —
    building a card for every one of 500 artifacts before slicing is the load
    this fixes. Also asserts the surviving 80 are the newest by mtime."""
    names = []
    for i in range(500):
        slug = f"artifact-{i:03d}"
        folder = _make_artifact(
            source.base, slug,
            files={"index.html": "<html></html>"},
            meta={"slug": slug, "name": slug, "type": "html-app"},
        )
        mtime = 1_000_000 + i  # strictly increasing: higher i == newer
        os.utime(folder / "metadata.json", (mtime, mtime))
        names.append((mtime, slug))

    build_calls = []
    original = a._listed_card_for_pinned_folder

    def counting_builder(folder, idx, **kwargs):
        build_calls.append(folder)
        return original(folder, idx, **kwargs)

    monkeypatch.setattr(a, "_listed_card_for_pinned_folder", counting_builder)

    cards = [card.to_json() for card in a.list_artifacts([source])]

    assert len(build_calls) <= 80
    assert len(cards) <= 80
    expected_slugs = [slug for _, slug in sorted(names, reverse=True)[:80]]
    assert [c["slug"] for c in cards] == expected_slugs


def test_list_artifacts_opens_each_root_once_in_the_build_pass(source, monkeypatch):
    """ENG-2436 follow-up: the build pass must open a source's root once, not
    once per surviving candidate — opening a root is an openat+stat per path
    component (worse in org mode, where it's <project>/.anton/artifacts), so
    re-opening it per card multiplies back the cost the two-pass cap just paid
    once for."""
    from contextlib import contextmanager

    for i in range(200):
        slug = f"artifact-{i:03d}"
        folder = _make_artifact(
            source.base, slug,
            files={"index.html": "<html></html>"},
            meta={"slug": slug, "name": slug, "type": "html-app"},
        )
        mtime = 1_000_000 + i
        os.utime(folder / "metadata.json", (mtime, mtime))

    open_calls = []
    original = artifact_identity.opened_artifact_root

    @contextmanager
    def counting_open(src):
        open_calls.append(src)
        with original(src) as root:
            yield root

    monkeypatch.setattr(artifact_identity, "opened_artifact_root", counting_open)

    cards = [card.to_json() for card in a.list_artifacts([source])]

    assert len(cards) == 80
    # One open for the collect pass, one for the build pass — not one per card.
    assert len(open_calls) == 2


def _nested_published_site(source, **entry):
    folder = _make_artifact(
        source.base, "site",
        files={"dist/index.html": "<html></html>"},
        meta={"id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa", "slug": "site",
              "primary": "dist/index.html", "type": "html-app"},
    )
    (folder / "dist" / ".published.json").write_text(json.dumps({"index.html": {
        "published": True, "report_id": "rid-1", "url": "https://view.example/r/1", "mode": "restricted",
        "published_mtime": 1, "last_md5": "before", **entry,
    }}))
    return folder


@pytest.mark.parametrize("digest,modified", [("before", False), ("after", True)])
def test_list_reads_the_record_beside_a_nested_page(source, monkeypatch, digest, modified):
    """The pinned listing finds the record in the page's own folder, walks the
    artifact once, and writes nothing."""
    folder = _nested_published_site(source)
    record = folder / "dist" / ".published.json"
    before = _file_identity(record)
    monkeypatch.setattr("cowork.services.publish.compute_publish_md5", lambda *_a, **_kw: digest)
    walks = []
    original = a._user_files_with_mtimes
    monkeypatch.setattr(a, "_user_files_with_mtimes", lambda f: walks.append(f) or original(f))

    card = a.list_artifacts([source])[0].to_json()

    assert card["publishedUrl"] == "https://view.example/r/1"
    assert card["accessMode"] == "restricted"
    assert card["modified"] is modified
    assert len(walks) == 1
    assert _file_identity(record) == before


def test_a_pinned_card_heals_the_record_beside_a_nested_page(source, monkeypatch):
    folder = _nested_published_site(source)
    monkeypatch.setattr("cowork.services.publish.compute_publish_md5", lambda *_a, **_kw: "before")

    with (
        artifact_identity.opened_artifact_root(source) as root,
        artifact_identity._opened_child_directory(root, folder.name) as pinned,
    ):
        card = a.card_for_folder(
            folder, scope=LOCAL_SCOPE, project_id="p-1", project_name="Proj",
            _pinned_folder=pinned, _pinned_root=root, artifacts_base=source.base,
        )

    assert card.modified is False
    healed = json.loads((folder / "dist" / ".published.json").read_text())["index.html"]
    assert healed["published_mtime"] == card.mtime
    assert not (folder / ".published.json").exists()


@pytest.mark.skipif(os.name == "nt", reason="no descriptor-relative opens on Windows")
def test_a_pinned_record_read_never_follows_a_link_out_of_the_artifact(source, tmp_path):
    """The page's folder can be swapped for a link after the primary is picked."""
    folder = _nested_published_site(source)
    outside = tmp_path / "outside"
    (folder / "dist").rename(outside)
    (folder / "dist").symlink_to(outside)

    with (
        artifact_identity.opened_artifact_root(source) as root,
        artifact_identity._opened_child_directory(root, folder.name) as pinned,
    ):
        io_folder = a._pinned_directory_path(pinned)
        page = io_folder / "dist" / "index.html"
        assert a._load_published_map(page.parent)
        assert a._load_page_record(page, folder=io_folder, pinned_folder=pinned) == {}


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="FIFOs require POSIX")
def test_a_fifo_in_place_of_the_publish_record_reads_as_no_record(tmp_path):
    record = tmp_path / ".published.json"
    os.mkfifo(record)
    read: list[dict] = []

    def load():
        with pinned_dir(tmp_path) as pinned:
            read.append(a._load_published_map_pinned(pinned))

    reader = threading.Thread(target=load, daemon=True)
    reader.start()
    reader.join(timeout=5)
    waited = reader.is_alive()
    if waited:
        # Opening the other end releases a reader blocked in open().
        os.close(os.open(record, os.O_RDWR | os.O_NONBLOCK))
        reader.join(timeout=5)

    assert not waited
    assert read == [{}]


# -- deleting an artifact whose live pages sit in subfolders -------------------


def _record(folder, report_id, **entry):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / ".published.json").write_text(json.dumps({"index.html": {
        "report_id": report_id, "url": f"https://view.example/r/{report_id}", "published": True, **entry,
    }}))


@pytest.fixture
def taken_down(monkeypatch):
    """The page ids the publishing service was asked to take down."""
    ids = []
    monkeypatch.setattr("cowork.services.publish.unpublish_identifier",
                        lambda identifier, entry, **kw: ids.append(identifier))
    return ids


def _delete(folder, source):
    a.delete_artifact(folder, artifacts_base=source.base, api_key="k", publish_url="https://api.staging.mindshub.ai")


def test_delete_takes_down_a_nested_page(source, taken_down):
    folder = _nested_published_site(source)
    assert a.has_live_pages(folder)

    _delete(folder, source)

    assert taken_down == ["rid-1"]
    assert not folder.exists()


def test_delete_takes_down_the_pages_of_earlier_primaries(source, taken_down):
    """The primary moved from the root to dist/, and its first page stayed up."""
    folder = _nested_published_site(source)
    _record(folder, "rid-root")
    _record(folder / "old" / "site", "rid-old")
    _record(folder / "down", "rid-down", published=False)

    _delete(folder, source)

    assert sorted(taken_down) == ["rid-1", "rid-old", "rid-root"]
    assert not folder.exists()


def test_delete_keeps_the_folder_when_a_nested_page_fails_to_come_down(source, monkeypatch):
    folder = _nested_published_site(source)

    def boom(*_args, **_kwargs):
        raise RuntimeError("Unpublishing failed: HTTP Error 500")

    monkeypatch.setattr("cowork.services.publish.unpublish_identifier", boom)

    with pytest.raises(RuntimeError):
        _delete(folder, source)
    assert a.has_live_pages(folder)


def test_delete_leaves_up_the_page_of_another_artifact_copied_inside(source, taken_down):
    folder = _nested_published_site(source)
    copy = _make_artifact(folder, "reference", files={"dist/index.html": "<html></html>"},
                          meta={"id": "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb", "slug": "reference", "type": "html-app"})
    _record(copy / "dist", "rid-other")

    _delete(folder, source)

    assert taken_down == ["rid-1"]


def test_a_pages_own_metadata_json_does_not_hide_its_record(source, taken_down):
    folder = _nested_published_site(source)
    (folder / "dist" / "metadata.json").write_text(json.dumps({"name": "Sales", "description": "Site data"}))

    _delete(folder, source)

    assert taken_down == ["rid-1"]


def test_a_copied_record_takes_its_page_down_once(source, taken_down):
    """A build folder copied whole carries its record: the second request for
    the same page would be refused as already gone and block the delete."""
    folder = _nested_published_site(source)
    _record(folder / "dist-copy", "rid-1")
    (folder / "dist-copy" / "index.html").write_text("<html></html>")

    _delete(folder, source)

    assert taken_down == ["rid-1"]


def test_delete_takes_down_the_static_page_of_an_artifact_now_fullstack(source, taken_down):
    folder = _nested_published_site(source)
    (folder / "metadata.json").write_text(json.dumps(
        {"slug": "site", "type": "fullstack-stateless-app", "primary": "dist/index.html"}
    ))

    _delete(folder, source)

    assert taken_down == ["rid-1"]
    assert not folder.exists()


def test_a_failed_delete_does_not_ask_for_a_finished_page_again(source, monkeypatch):
    folder = _nested_published_site(source)
    (folder / "metadata.json").write_text(json.dumps(
        {"slug": "site", "type": "fullstack-stateless-app", "primary": "dist/index.html"}
    ))
    _record(folder / "old", "rid-old")
    asked, failing = [], {"rid-old"}

    def unpublish(identifier, entry, **kw):
        asked.append(identifier)
        if identifier in failing:
            raise RuntimeError("remote unavailable")

    monkeypatch.setattr("cowork.services.publish.unpublish_identifier", unpublish)
    with pytest.raises(RuntimeError):
        _delete(folder, source)
    failing.clear()
    _delete(folder, source)

    assert asked == ["rid-1", "rid-old", "rid-old"]
    assert not folder.exists()


@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("origin", ["https://api.staging.mindshub.ai", None])
def test_desktop_deletes_an_artifact_with_a_stale_copy_of_a_record(source, monkeypatch, pinned, origin):
    """The build folder was copied while its page was live, then the page was
    unshared: the publisher no longer has the page the copy names."""
    publish_url = "https://api.staging.mindshub.ai"
    folder = _nested_published_site(source, published=False)
    _record(folder / "dist-copy", "rid-1", publisher_origin=origin)
    (folder / "dist-copy" / "index.html").write_text("<html></html>")

    def gone(identifier, **_kwargs):
        raise urllib.error.HTTPError(
            f"{publish_url}/delete/{identifier}", 404, "Not Found", {},
            io.BytesIO(json.dumps({"error": "report not found", "code": "report_not_found"}).encode()),
        )

    monkeypatch.setattr("cowork.services.publish.app_secret.held_handoff", lambda: object())
    monkeypatch.setattr("cowork.services.publish.desktop_publish_url", lambda: publish_url)
    monkeypatch.setattr("anton.publisher.unpublish", gone)
    monkeypatch.setattr("anton.publisher.list_published", lambda **_kwargs: [])

    if pinned:
        asyncio.run(a.delete_artifact_from_source(
            source=source, folder_name=folder.name, expected_artifact_id=None,
            api_key="k", publish_url=publish_url, scope=LOCAL_SCOPE,
        ))
    else:
        _delete(folder, source)
    assert not folder.exists()


def test_has_live_pages_is_false_without_a_live_record(source):
    folder = _nested_published_site(source, published=False)
    assert not a.has_live_pages(folder)
    assert not a.has_live_pages(folder / "gone")
