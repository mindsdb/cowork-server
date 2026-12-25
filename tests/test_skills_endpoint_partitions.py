"""The skills endpoint inside a person's partition.

Builtins are read-only wherever the skill store is partitioned, so the endpoint
refuses edits, renames into and deletes of a builtin slug there, and reports no
capability for them. A rename of the person's own skill works: the target slug
is computed for every scope, not only inside the org-mode lock block.
"""
from __future__ import annotations

import pytest
from fastapi import HTTPException

from cowork.api.v1.endpoints import skills as skills_ep
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.personal_resources import ALL_PERSONAL_RESOURCES
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession, TenantScope
from cowork.db.session import get_open_session
from cowork.schemas.skills import SkillUpdateRequest
from cowork.services.skills import BUILTIN_SKILL_SLUGS, SkillService

PARTITION_A = "44e92829-e701-599b-88f9-69f5bf1165eb"
SUB_A = "9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d"


def _person(*, resources=ALL_PERSONAL_RESOURCES) -> TenantScope:
    return TenantScope(personal=True, org_id=PARTITION_A, user_id=SUB_A, personal_resources=resources)


@pytest.fixture()
def skills_root(tmp_path, monkeypatch, personal_deployment):
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_SKILLS_DIR", str(tmp_path / "skills"))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path))
    get_app_settings.cache_clear()
    yield tmp_path / "skills"
    get_app_settings.cache_clear()


@pytest.fixture()
def scoped(skills_root):
    raw = get_open_session()
    try:
        yield lambda scope: ScopedSession(raw, scope)
    finally:
        raw.close()


def _builtin() -> str:
    return sorted(BUILTIN_SKILL_SLUGS)[0]


def test_listing_seeds_read_only_builtins_with_no_author(scoped):
    listed = skills_ep._list_skills(scoped(_person()), principal=None, viewer=None)["skills"]

    by_id = {skill["id"]: skill for skill in listed}
    assert set(BUILTIN_SKILL_SLUGS) <= set(by_id)
    builtin = by_id[_builtin()]
    assert builtin["isBuiltin"] is True
    assert builtin["capabilities"] == {"canEdit": False, "canDelete": False, "canDisable": False, "canShare": False}
    # No "Another member": the caller is the only actor a fallback could name.
    assert builtin["attribution"]["createdBy"] is None


def test_renaming_your_own_skill_works(scoped):
    scope = _person()
    SkillService(scope).create_skill("my-notes", "Do the thing.")

    renamed = skills_ep._update_skill(
        scoped(scope), skill_id="my-notes", body=SkillUpdateRequest(label="my-renamed"), principal=None, viewer=None
    )

    assert renamed["id"] == "my-renamed"
    assert renamed["capabilities"]["canEdit"] is True
    assert renamed["attribution"]["createdBy"] is None


def test_renaming_into_or_editing_a_builtin_is_refused(scoped):
    scope = _person()
    SkillService(scope).ensure_builtin_skills()
    SkillService(scope).create_skill("my-notes", "Do the thing.")

    with pytest.raises(HTTPException) as into:
        skills_ep._update_skill(
            scoped(scope), skill_id="my-notes", body=SkillUpdateRequest(label=_builtin()), principal=None, viewer=None
        )
    assert into.value.status_code == 403
    with pytest.raises(HTTPException) as edit:
        skills_ep._update_skill(
            scoped(scope), skill_id=_builtin(), body=SkillUpdateRequest(instructions="x"), principal=None, viewer=None
        )
    assert edit.value.status_code == 403
    with pytest.raises(HTTPException) as delete:
        skills_ep._delete_skill(scoped(scope), skill_id=_builtin(), principal=None, viewer=None)
    assert delete.value.status_code == 403


def test_with_shared_skills_a_builtin_copy_is_the_operator_views(scoped, skills_root):
    """Skills shared: the base store's builtin copy is mutable, but nobody
    created it, so only the operator view edits it. A builtin outside the
    Factory set: an edit of a Factory built-in as shipped answers 409 for
    everyone who may change it (tests/test_skill_adaptation.py)."""
    import shutil

    from cowork.factory.starter_skills import FACTORY_SKILL_SLUGS
    from cowork.services.skills import BUILTIN_SKILLS_DIR, SHARED_SKILL_REFUSAL

    builtin = min(BUILTIN_SKILL_SLUGS - FACTORY_SKILL_SLUGS)
    shutil.copytree(BUILTIN_SKILLS_DIR / builtin, skills_root / builtin)
    person = _person(resources=frozenset())
    for scope, editable in ((person, False), (LOCAL_SCOPE, True)):
        listed = {s["id"]: s for s in skills_ep._list_skills(scoped(scope), principal=None, viewer=None)["skills"]}
        assert listed[builtin]["capabilities"]["canEdit"] is editable

    with pytest.raises(HTTPException) as refused:
        skills_ep._update_skill(
            scoped(person), skill_id=builtin, body=SkillUpdateRequest(instructions="mine now"), principal=None, viewer=None
        )
    assert (refused.value.status_code, refused.value.detail) == (403, SHARED_SKILL_REFUSAL)
    edited = skills_ep._update_skill(
        scoped(LOCAL_SCOPE), skill_id=builtin, body=SkillUpdateRequest(instructions="the operator's"), principal=None, viewer=None
    )
    assert edited["declarative"] == "the operator's"


@pytest.fixture()
def desktop(tmp_path, monkeypatch):
    """The desktop sidecar: local tenancy, no trusted identity, no managed
    folder, every store under tmp_path. Yields its LOCAL_SCOPE session."""
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.delenv("COWORK_TRUST_IDENTITY_HEADERS", raising=False)
    monkeypatch.delenv("COWORK_MANAGED_DIR", raising=False)
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_SKILLS_DIR", str(tmp_path / "skills"))
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    raw = get_open_session()
    try:
        yield ScopedSession(raw, LOCAL_SCOPE)
    finally:
        raw.close()
        get_app_settings.cache_clear()


def test_a_desktop_rename_into_an_existing_name_answers_409(desktop):
    service = SkillService(LOCAL_SCOPE)
    service.create_skill("a-skill", "A.")
    service.create_skill("b-skill", "B.")

    with pytest.raises(HTTPException) as taken:
        skills_ep._update_skill(desktop, skill_id="a-skill", body=SkillUpdateRequest(label="b-skill"), principal=None, viewer=None)

    assert taken.value.status_code == 409
    assert service.get_skill("a-skill").instructions.strip() == "A."
    assert service.get_skill("b-skill").instructions.strip() == "B."
