"""Project sharing test doubles (ENG-4943).

New projects are private to their creator in MindsHub mode. Tests written for
what members can do in a project shared with the whole org opt back into that
with ``projects_shared_with_the_org``: every project a ProjectService creates
in MindsHub mode is shared with everyone, as the migration leaves a project
other people already work in.
"""

from __future__ import annotations

import pytest

from cowork.services.project_access import stage_audience, visibility_applies
from cowork.services.projects import ProjectService


def share_with_org(session, project) -> None:
    """Share ``project`` with everyone in its org, as its owner's save does."""
    stage_audience(
        session,
        project,
        owner_user_id=project.created_by,
        org_allowed=True,
        team_ids=(),
        user_ids=(),
    )
    session.commit()


@pytest.fixture
def projects_shared_with_the_org(monkeypatch):
    original = ProjectService.create_project

    def create(self, *args, **kwargs):
        project = original(self, *args, **kwargs)
        if visibility_applies(self.session.scope):
            share_with_org(self.session, project)
        return project

    monkeypatch.setattr(ProjectService, "create_project", create)
