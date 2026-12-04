"""Which of a project's artifacts a turn's agent must not change."""
from __future__ import annotations

from pathlib import Path

from cowork.services import artifact_ownership as ownership
from cowork.services.artifact_ownership import OwnerResolution, read_foreign_artifacts

_SOURCE = object()
_BASE = Path("/efs/proj/.anton/artifacts")


def _stub(monkeypatch, owners, *, source=_SOURCE):
    calls = []
    monkeypatch.setattr(ownership, "artifact_root_for_base", lambda session, project_id, base: source)

    def resolve(session, root, slugs):
        calls.append(tuple(slugs))
        return {slug: owners[slug] for slug in slugs}

    monkeypatch.setattr(ownership, "resolve_artifact_owners", resolve)
    return calls


def _read(slugs, user_id="user-1"):
    return read_foreign_artifacts(object(), project_id="proj-1", artifacts_base=_BASE, slugs=slugs, user_id=user_id)


def test_only_an_artifact_recorded_for_another_member_is_foreign(monkeypatch):
    _stub(monkeypatch, {
        "mine-1": OwnerResolution("user-1", "recorded"),
        "theirs-2": OwnerResolution("user-2", "recorded"),
        "nobody-3": OwnerResolution(None, "unknown"),
        "legacy-4": OwnerResolution("user-2", "legacy_path"),
        "local-5": OwnerResolution("user-2", "local"),
    })

    assert _read(("theirs-2", "nobody-3", "mine-1", "legacy-4", "local-5")) == ["theirs-2"]


def test_the_list_is_sorted(monkeypatch):
    _stub(monkeypatch, {
        "zeta-9": OwnerResolution("user-2", "recorded"),
        "alpha-1": OwnerResolution("user-3", "recorded"),
    })

    assert _read(("zeta-9", "alpha-1")) == ["alpha-1", "zeta-9"]


def test_a_turn_without_a_user_owns_nothing(monkeypatch):
    _stub(monkeypatch, {"theirs-2": OwnerResolution("user-2", "recorded")})

    assert _read(("theirs-2",), user_id=None) == ["theirs-2"]


def test_no_slugs_reads_no_owners(monkeypatch):
    calls = _stub(monkeypatch, {})

    assert _read(()) == []
    assert calls == []


def test_a_base_that_is_not_the_projects_root_lists_nothing(monkeypatch):
    calls = _stub(monkeypatch, {"theirs-2": OwnerResolution("user-2", "recorded")}, source=None)

    assert _read(("theirs-2",)) == []
    assert calls == []


def test_the_switch_is_on_by_default_and_reads_its_env(monkeypatch):
    from cowork.common.settings.app_settings import AppSettings

    monkeypatch.delenv("COWORK_FOREIGN_ARTIFACTS", raising=False)
    assert AppSettings().foreign_artifacts is True
    monkeypatch.setenv("COWORK_FOREIGN_ARTIFACTS", "false")
    assert AppSettings().foreign_artifacts is False


def test_with_staging_an_artifact_without_an_owner_is_foreign_too(monkeypatch):
    _stub(monkeypatch, {
        "mine-1": OwnerResolution("user-1", "recorded"),
        "theirs-2": OwnerResolution("user-2", "recorded"),
        "nobody-3": OwnerResolution(None, "unknown"),
    })

    listed = read_foreign_artifacts(
        object(), project_id="proj-1", artifacts_base=_BASE, slugs=("mine-1", "theirs-2", "nobody-3"),
        user_id="user-1", include_ownerless=True,
    )

    assert listed == ["nobody-3", "theirs-2"]


def test_staging_is_off_by_default_and_reads_its_env(monkeypatch):
    from cowork.common.settings.app_settings import TurnQueueSettings

    monkeypatch.delenv("COWORK_ARTIFACT_STAGING", raising=False)
    assert TurnQueueSettings().artifact_staging is False
    monkeypatch.setenv("COWORK_ARTIFACT_STAGING", "true")
    assert TurnQueueSettings().artifact_staging is True
