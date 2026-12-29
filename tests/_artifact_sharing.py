"""Artifact sharing test doubles (ENG-4337).

A member sees another's artifact only when its own sharing includes them.
Tests written for what a reviewer can do once they see one opt into that with
``artifacts_shared_with_the_org``: every artifact is shared with everyone, by
MindsHub's rule.
"""

from __future__ import annotations

import pytest

from cowork.api.v1.endpoints import artifacts, project_files
from cowork.services import artifact_visibility


@pytest.fixture
def artifacts_shared_with_the_org(monkeypatch):
    real = artifact_visibility.settle

    def settle(session, facts):
        settled = real(session, facts)
        others = settled.hidden | settled.ask.keys()
        return artifact_visibility.Settled(ask={key: str(facts[key].artifact_id) for key in others})

    monkeypatch.setattr(artifact_visibility, "settle", settle)
    monkeypatch.setattr(artifacts, "settle", settle)
    # These tests call its blocking halves, which never ask MindsHub themselves.
    monkeypatch.setattr(project_files, "settle", lambda _session, _facts: artifact_visibility.Settled())
    monkeypatch.setattr(artifact_visibility, "allowed_artifacts", lambda keys, *, scope: set(keys))
