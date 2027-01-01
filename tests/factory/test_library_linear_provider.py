from unittest.mock import Mock
from uuid import uuid4

import pytest

from cowork.factory.linear_contracts import LinearRefusal
from cowork.factory.linear_library_provider import LibraryDocumentProvider


@pytest.fixture
def provider(monkeypatch):
    monkeypatch.setattr("cowork.factory.linear_provider.DeveloperIntegrationService", Mock())
    issue_id, project_id = str(uuid4()), str(uuid4())
    provider = LibraryDocumentProvider(project=None, team="ENG", connection="tracker", sources=[])
    issue = {"id": issue_id, "title": "Notes", "identifier": "ENG-9", "state": {"name": "In Progress"}, "team": {"key": "ENG"},
             "url": "https://linear.app/test/issue/ENG-9", "archivedAt": None, "trashed": False}
    project = {"id": project_id, "name": "Library", "url": "https://linear.app/test/project/lib",
               "archivedAt": None, "trashed": False}
    team = {"key": "ENG", "issues": {"nodes": [issue]}, "projects": {"nodes": [project]}}
    requests = []

    def query(operation, **fields):
        requests.append(fields)
        return {"viewer": {"id": "viewer", "organization": {"id": "org"}}, "teams": {"nodes": [team]}}
    monkeypatch.setattr(provider, "_query", query)
    yield provider, team, requests
    provider.integrations.close()


def test_picker_search_and_identification_use_connected_team(provider):
    api, team, requests = provider
    issue, project = api.search_targets(query="eng-9")
    assert [issue.label, project.label] == ["ENG-9 · Notes", "Library"]
    assert issue.status == "In Progress" and project.status is None
    assert requests[-1]["team"] == team["key"]
    assert requests[-1]["issues"]["or"][1] == {"number": {"eq": 9}}
    assert requests[-1]["projects"] == {"name": {"containsIgnoreCase": "eng-9"}}
    identity = api.identify_target(kind="project", ref=project.ref)
    assert (identity.workspace_id, identity.viewer_id, identity.id) == ("org", "viewer", project.id)
    assert requests[-1]["includeIssues"] is False
    with pytest.raises(LinearRefusal, match="out_of_scope"):
        api.identify_target(kind="project", ref=str(uuid4()))
    team["projects"]["nodes"][0]["trashed"] = True
    assert api.search_targets(query="") == [issue]


def test_project_document_uses_its_selected_container(monkeypatch, provider):
    api, team, _ = provider
    api.container_kind = "project"
    project_id = team["projects"]["nodes"][0]["id"]
    document_id = str(uuid4())
    remote = {"id": document_id, "issue": None, "project": {"id": project_id},
              "url": "https://linear.app/test/document/page", "content": "hello",
              "trashed": False, "archivedAt": None}
    writes = []
    monkeypatch.setattr(api, "_query", lambda *a, **kw: {"documents": {"nodes": [remote]}})
    monkeypatch.setattr(api, "_mutate", lambda *a, **kw: writes.append(kw["input"]) or {"document": remote})
    assert api.create_document(document_id=document_id, issue_id=project_id, title="Page", body="hello").content == "hello"
    assert writes == [{"id": document_id, "projectId": project_id, "title": "Page", "content": "hello"}]
    assert api.read_document(document_id=document_id, issue_id=project_id).content == "hello"
    remote["project"] = None
    with pytest.raises(LinearRefusal, match="document_unavailable"):
        api.read_document(document_id=document_id, issue_id=project_id)


def test_a_team_key_linear_does_not_know_is_its_own_refusal(monkeypatch, provider):
    api, _, _ = provider
    query = api._query
    monkeypatch.setattr(api, "_query", lambda *a, **kw: {**query(*a, **kw), "teams": {"nodes": []}})
    with pytest.raises(LinearRefusal, match="team_unknown"):
        api.search_targets(query="")


def test_picker_refuses_unexpected_team_and_destination_url(provider):
    api, team, _ = provider
    team["issues"]["nodes"][0]["team"]["key"] = "OTHER"
    with pytest.raises(LinearRefusal, match="out_of_scope"):
        api.search_targets(query="")
    team["issues"]["nodes"].clear()
    team["projects"]["nodes"][0]["url"] = "file:///tmp/example"
    with pytest.raises(LinearRefusal, match="out_of_scope"):
        api.search_targets(query="")


def test_a_pasted_image_that_cannot_be_read_is_one_refusal(monkeypatch, provider):
    api, _, _ = provider
    read = Mock(return_value=b"image")
    api.integrations.pin_project_linear_image.return_value = read
    assert api.read_image(url="https://uploads.linear.app/a", max_bytes=9) == b"image"
    read.assert_called_once_with(url="https://uploads.linear.app/a", max_bytes=9)
    read.side_effect = OSError("connection reset by https://uploads.linear.app/a")
    with pytest.raises(LinearRefusal, match="^image_unavailable$"):
        api.read_image(url="https://uploads.linear.app/a", max_bytes=9)
