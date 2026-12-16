from uuid import UUID

from cowork import app_secret
from cowork.factory.repository_import_grant import folder_grant
from tests.factory.test_launch_go import HANDOFF


def test_grant_agrees_with_desktop_main_for_the_selected_project_and_unicode_path(monkeypatch):
    project = UUID("00000000-0000-4000-8000-000000000001")
    signed = HANDOFF.model_copy(update={"window_proof": "11" * 32})
    monkeypatch.setattr(app_secret, "_handoff", signed)
    # This test vector is also exercised by desktop main's server-auth.test.ts.
    grant = "821e1b6092f258c1e175ef53f1c4ff7672e23804c18e3ceff860bee42c57da53"
    assert folder_grant(project_id=project, folder="/checkouts/é") == grant
    assert folder_grant(project_id=UUID(int=2), folder="/checkouts/é") != grant
    monkeypatch.setattr(app_secret, "_handoff", None)
    assert folder_grant(project_id=project, folder="/checkouts/é") is None
