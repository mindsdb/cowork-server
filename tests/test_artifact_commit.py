"""The artifact commit service: who may change an artifact, and commit_staged end to end."""
from __future__ import annotations

from uuid import uuid4

import pytest

from cowork.services.artifact_commit import SlugCommit, SourceAccess, effective_source_access
from cowork.services.artifact_ownership import record_artifact_owner
from tests.test_artifact_ownership import make_project, project_root, scoped

pytestmark = pytest.mark.usefixtures("cleanup_tmp_projects")


@pytest.fixture
def org_id() -> str:
    return str(uuid4())


@pytest.fixture
def users() -> tuple[str, str]:
    return str(uuid4()), str(uuid4())


def test_the_recorded_owner_owns_and_everyone_else_views(tmp_path, org_id, users):
    project = make_project(tmp_path, org_id)
    root = project_root(project)
    with scoped(org_id) as session:
        record_artifact_owner(session, project.id, "mine", users[0], action="create")
        record_artifact_owner(session, project.id, "theirs", users[1], action="create")

    with scoped(org_id, users[0]) as session:
        access = effective_source_access(
            session, project_id=str(project.id), artifacts_base=root.base,
            slugs=["mine", "theirs", "nobody"], user_id=users[0],
        )

    assert access == {
        "mine": SourceAccess("owner", users[0], True),
        "theirs": SourceAccess("view", users[1], True),
        "nobody": SourceAccess("view", None, False),
    }


def test_a_turn_without_a_user_owns_nothing(tmp_path, org_id, users):
    project = make_project(tmp_path, org_id)
    root = project_root(project)
    with scoped(org_id) as session:
        record_artifact_owner(session, project.id, "mine", users[0], action="create")

    with scoped(org_id) as session:
        access = effective_source_access(
            session, project_id=str(project.id), artifacts_base=root.base, slugs=["mine"], user_id=None,
        )

    assert access["mine"].level == "view"


def test_the_wire_form_names_the_owner_only_for_not_owner():
    refused = SlugCommit("report", "refused", reason="not_owner", owner_id="u2", name="Report")
    saved = SlugCommit("chart", "saved", skipped=("latest.csv",))

    assert refused.wire("Ann") == {
        "slug": "report", "status": "refused", "reason": "not_owner", "owner": "Ann", "detail": None, "skipped": [],
    }
    assert saved.wire(None) == {
        "slug": "chart", "status": "saved", "reason": None, "owner": None, "detail": None,
        "skipped": ["latest.csv"],
    }


def test_a_silent_result_goes_on_the_wire_as_unchanged():
    assert SlugCommit("draft", "unchanged", silent=True).wire(None)["status"] == "unchanged"
