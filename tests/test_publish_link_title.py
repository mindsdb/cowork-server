"""publish_artifact sends the artifact's name as its link title."""
from __future__ import annotations

import json

import pytest

from cowork.schemas.artifact_access import ArtifactAccessRequest
from cowork.services import publish as p

ACCESS = ArtifactAccessRequest(mode="restricted", allowed_emails=[], owner_only=True)
MINDSHUB = "https://api.staging.mindshub.ai"


@pytest.fixture
def artifact(tmp_path):
    base = tmp_path / "org-1" / "proj" / ".anton" / "artifacts"
    folder = base / "rep"
    folder.mkdir(parents=True)
    (folder / "report.html").write_text("<html><title>Page</title></html>")
    (folder / "other.html").write_text("<html></html>")
    (folder / "metadata.json").write_text(json.dumps(
        {"slug": "rep", "name": "  Usage\n deck ", "type": "html-app", "primary": "report.html"}
    ))
    return folder, base


def _capture(monkeypatch, *, with_title=True):
    calls = []

    if with_title:
        def fake(file_path, *, title=None, **kw):
            calls.append({"file": file_path, "title": title})
            return {"view_url": "https://view.example/r/1", "report_id": "rid-1", "md5": "m"}
    else:
        def fake(file_path, **kw):
            calls.append({"file": file_path, "kwargs": kw})
            return {"view_url": "https://view.example/r/1", "report_id": "rid-1", "md5": "m"}

    monkeypatch.setattr("anton.publisher.publish", fake)
    return calls


def _capture_pages(monkeypatch):
    """The page as it was at the moment of each upload."""
    pages = []

    def fake(file_path, **kw):
        pages.append(file_path.read_text())
        return {"view_url": "https://view.example/r/1", "report_id": "rid-1", "md5": "m"}

    monkeypatch.setattr("anton.publisher.publish", fake)
    return pages


def test_the_artifacts_page_is_published_under_its_name(artifact, monkeypatch):
    folder, base = artifact
    calls = _capture(monkeypatch)
    p.publish_artifact(folder, artifacts_base=base, api_key="k", publish_url=MINDSHUB, access=ACCESS)
    assert calls[0]["title"] == "Usage deck"
    assert _entry(folder)["link_title"] == "Usage deck"


def _entry(folder):
    return json.loads((folder / ".published.json").read_text())["report.html"]


def test_another_page_keeps_its_own_title(artifact, monkeypatch):
    folder, base = artifact
    calls = _capture(monkeypatch)
    p.publish_artifact(folder / "other.html", artifacts_base=base, api_key="k", publish_url=MINDSHUB, access=ACCESS)
    assert calls[0]["title"] is None
    assert "link_title" not in json.loads((folder / ".published.json").read_text())["other.html"]


def test_no_title_for_an_anton_without_it_or_off_mindshub(artifact, monkeypatch):
    folder, base = artifact
    calls = _capture(monkeypatch, with_title=False)
    p.publish_artifact(folder, artifacts_base=base, api_key="k", publish_url=MINDSHUB, access=ACCESS)
    assert "title" not in calls[0]["kwargs"]

    calls = _capture(monkeypatch)
    p.publish_artifact(folder, artifacts_base=base, api_key="k",
                       publish_url="https://publisher.example.com", access=ACCESS)
    assert calls[0]["title"] is None


def test_a_long_name_is_cut_for_the_link(artifact, monkeypatch):
    folder, base = artifact
    meta = json.loads((folder / "metadata.json").read_text())
    meta["name"] = "x" * 500
    (folder / "metadata.json").write_text(json.dumps(meta))
    calls = _capture(monkeypatch)
    p.publish_artifact(folder, artifacts_base=base, api_key="k", publish_url=MINDSHUB, access=ACCESS)
    assert calls[0]["title"] == "x" * 200


def test_a_primary_in_a_subfolder_is_published_under_the_name(artifact, monkeypatch):
    folder, base = artifact
    (folder / "site").mkdir()
    (folder / "site" / "index.html").write_text("<html></html>")
    meta = json.loads((folder / "metadata.json").read_text())
    meta["primary"] = "site/index.html"
    (folder / "metadata.json").write_text(json.dumps(meta))
    calls = _capture(monkeypatch)
    p.publish_artifact(folder, artifacts_base=base, api_key="k", publish_url=MINDSHUB, access=ACCESS)
    assert calls[0]["title"] == "Usage deck"


def test_a_rename_during_the_publish_is_sent_right_after(artifact, monkeypatch):
    folder, base = artifact
    titles = []

    def renaming_publish(file_path, *, title=None, **kw):
        meta = json.loads((folder / "metadata.json").read_text())
        meta["name"] = "Renamed meanwhile"
        (folder / "metadata.json").write_text(json.dumps(meta))
        return {"view_url": "https://view.example/r/1", "report_id": "rid-1", "md5": "m"}

    def fake_set_title(report_id, title, *, artifact_key, api_key, publish_url, ssl_verify=True):
        titles.append((report_id, title))
        return {}

    monkeypatch.setattr("anton.publisher.publish", renaming_publish)
    monkeypatch.setattr("anton.publisher.set_title", fake_set_title, raising=False)
    p.publish_artifact(folder, artifacts_base=base, api_key="k", publish_url=MINDSHUB, access=ACCESS)
    assert titles == [("rid-1", "Renamed meanwhile")]
    assert _entry(folder)["link_title"] == "Renamed meanwhile"


def test_a_failing_title_lookup_does_not_fail_the_publish(artifact, monkeypatch):
    folder, base = artifact
    calls = _capture(monkeypatch)

    def boom(*_a, **_kw):
        raise RuntimeError("lookup failed")

    monkeypatch.setattr("cowork.services.artifact_rename.artifact_link_title", boom)
    result = p.publish_artifact(folder, artifacts_base=base, api_key="k", publish_url=MINDSHUB, access=ACCESS)
    assert result["url"] == "https://view.example/r/1"
    assert calls[0]["title"] is None


def test_a_failing_title_send_does_not_fail_the_publish(artifact, monkeypatch):
    folder, base = artifact

    def renaming_publish(file_path, *, title=None, **kw):
        meta = json.loads((folder / "metadata.json").read_text())
        meta["name"] = "Renamed meanwhile"
        (folder / "metadata.json").write_text(json.dumps(meta))
        return {"view_url": "https://view.example/r/1", "report_id": "rid-1", "md5": "m"}

    def boom(*_a, **_kw):
        raise RuntimeError("title route down")

    monkeypatch.setattr("anton.publisher.publish", renaming_publish)
    monkeypatch.setattr("anton.publisher.set_title", boom, raising=False)
    result = p.publish_artifact(folder, artifacts_base=base, api_key="k", publish_url=MINDSHUB, access=ACCESS)
    assert result["url"] == "https://view.example/r/1"
    # The link keeps the title the publish sent; a turn end retries the new name.
    assert _entry(folder)["link_title"] == "Usage deck"


def test_a_doc_is_published_under_its_name(tmp_path, monkeypatch):
    base = tmp_path / "org-1" / "proj" / ".anton" / "artifacts"
    folder = base / "plan"
    folder.mkdir(parents=True)
    (folder / "doc.cdoc.json").write_text(json.dumps({"title": "Plan", "tabs": []}))
    (folder / "doc.html").write_text("<html><title>Plan</title></html>")
    (folder / "metadata.json").write_text(json.dumps(
        {"slug": "plan", "name": "Plan", "type": "document", "primary": "doc.cdoc.json"}
    ))
    calls = _capture(monkeypatch)
    p.publish_artifact(folder, artifacts_base=base, api_key="k", publish_url=MINDSHUB, access=ACCESS)
    assert calls[0]["file"].name == "doc.html"
    assert calls[0]["title"] == "Plan"


def test_publishing_a_doc_sends_the_edits_its_page_had_not_caught_up_with(tmp_path, monkeypatch):
    from cowork.docs.service import create_doc, ops_change
    from cowork.docs.store import Write, mutate_batch

    base = tmp_path / "org-1" / "proj" / ".anton" / "artifacts"
    made = create_doc(base, title="Plan", markdown="Lead.", by="user")
    lead = made.doc["tabs"][0]["blocks"][0]["id"]
    mutate_batch(made.folder, [Write(ops_change([{"op": "update", "id": lead, "set": {"text": "Later."}}], by="user"),
                                     "user")])
    sent = _capture_pages(monkeypatch)
    p.publish_artifact(made.folder, artifacts_base=base, api_key="k", publish_url=MINDSHUB, access=ACCESS)
    assert "Later." in sent[0]


def test_a_doc_that_no_longer_loads_is_published_as_its_last_page(tmp_path, monkeypatch):
    from cowork.docs.service import create_doc
    from cowork.docs.store import DOC_FILENAME

    base = tmp_path / "org-1" / "proj" / ".anton" / "artifacts"
    made = create_doc(base, title="Plan", markdown="Lead.", by="user")
    (made.folder / DOC_FILENAME).write_text("not a doc")
    sent = _capture_pages(monkeypatch)
    p.publish_artifact(made.folder, artifacts_base=base, api_key="k", publish_url=MINDSHUB, access=ACCESS)
    assert len(sent) == 1 and "Lead." in sent[0]


def test_a_doc_being_saved_is_not_published_with_an_old_page(tmp_path, monkeypatch):
    from cowork.common.minds_tls import PublisherUnavailable
    from cowork.docs.model import DocError
    from cowork.docs.service import create_doc

    base = tmp_path / "org-1" / "proj" / ".anton" / "artifacts"
    made = create_doc(base, title="Plan", markdown="Lead.", by="user")
    calls = _capture(monkeypatch)

    def busy(folder):
        raise DocError("busy", "held")

    monkeypatch.setattr(p, "refresh_page", busy)
    with pytest.raises(PublisherUnavailable):
        p.publish_artifact(made.folder, artifacts_base=base, api_key="k", publish_url=MINDSHUB, access=ACCESS)
    assert calls == []
    # Its owner's change of the access can't wait: it may be closing the link.
    p.publish_artifact(made.folder, artifacts_base=base, api_key="k", publish_url=MINDSHUB, access=ACCESS, owner_save=True)
    assert len(calls) == 1
