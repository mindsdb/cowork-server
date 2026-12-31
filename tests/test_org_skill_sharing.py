"""Skill sharing in MindsHub mode: who sees, uses and changes a skill.

In MindsHub mode every member reads one skill store, and who each skill
is shared with is its row in ``skill_access``, under MindsHub's artifact
rule names (``org_allowed``, ``allowed_team_ids``, ``allowed_user_ids``),
plus ``always_on``: only its owner (a new skill's row), people by user id,
teams, or everyone at the org. A skill from before sharing gets a row
shared with everyone once, owned by its attribution's creator, the first
time SkillService reads its org's rows; a folder with no row after that is its
recorded creator's alone, or nobody's with none. Skills shared with
everyone or a team are recalled on demand like any other unless marked
always on, which puts them in every turn's prompt of the org or the team
they reach; they stay on demand for people named personally.

Handlers are called directly with an explicit SkillViewer, the suite's
convention for org routes (cowork.server wires the identity middleware only
when the process starts in MindsHub mode). MindsHub is stubbed at
get_mindshub_reply.
"""
from __future__ import annotations

import asyncio
import io
import json
import logging
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit
from uuid import UUID, uuid4

import httpx
import pytest
from anton.core.tools.skill_format import dump_skill
from fastapi import HTTPException
from sqlalchemy import event, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from cowork.api.v1.endpoints import mindshub_people as mindshub_people_ep
from cowork.api.v1.endpoints import mindshub_teams as mindshub_teams_ep
from cowork.api.v1.endpoints import skill_sharing as sharing_ep
from cowork.api.v1.endpoints import skills as skills_ep
from cowork.handlers import responses as responses_mod
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import (
    LOCAL_SCOPE,
    ScopedSession,
    TenantMismatchError,
    TenantScope,
    unsafe_unscoped_session,
)
from cowork.models.message import Message
from cowork.models.skill import META_CREATED_BY, Skill
from cowork.models.skill_access import SkillAccess
from cowork.principal import ORG_MANAGE_ROLE, Principal, caller_bearer
from cowork.models.skill_user_setting import LOCAL_PERSON_ID, SkillUserSetting
from cowork.schemas.skills import (
    SkillCreateRequest,
    SkillEnabledForMeRequest,
    SkillSharingRequest,
    SkillUpdateRequest,
)
from cowork.models.shared_resource import SharedResourceAttribution, SharedResourceMutation
from cowork.services import mindshub_people, mindshub_teams
from cowork.services.publish import ARTIFACT_ORG_REFUSAL, ShareOrgRequired
from cowork.services.shared_resources import SKILL, SKILL_PROJECT_REFERENCES, SharedResourceAccess
from cowork.services.skill_access import (
    access_row,
    access_rows,
    stage_access,
    stage_delete,
    stage_only_owner,
    stage_rename,
)
from cowork.services.sharing_contract import MAX_PEOPLE_PER_RULE, ShareRole
from cowork.services.skill_sharing import (
    SkillAccessRule,
    SkillViewer,
    access_rule_for,
    get_org_member_lookup,
    normalize_user_ids,
    resolve_skill_viewer,
)
from cowork.services import skills as skills_module
from cowork.services.skills import (
    BUILTIN_SKILL_SLUGS,
    SkillService,
    build_turn_skills,
    has_always_on_skills,
    link_turn_skills,
)
from cowork.services.skill_user_settings import off_for_me as user_off_for_me
from cowork.services.skill_user_settings import stage_enabled_for_me
from cowork.schemas.turn_skills import TurnSkillEntry
from cowork.turnqueue.producer import _fit_request
from tests._org_sharing import (
    ADMIN,
    ALICE,
    BOB,
    CAROL,
    DAVE,
    EMAILS,
    EVE,
    MAL,
    MEMBER_BEARER,
    TEAM_ALL,
    TEAM_ELSEWHERE,
    TEAM_ENG,
    TEAM_OPS,
    mindshub_sharing_answers,
    artifact_rule,
    auth_replies,
    member_request,
    mindshub_answers,
)

ORG_ID = "33333333-3333-4333-8333-333333333333"
# The wire code of a 503 for MindsHub that couldn't be asked, as the app and
# the other repos' builders name it.
MINDSHUB_UNREACHABLE = "mindshub_unreachable"
OTHER_ORG_ID = "44444444-4444-4444-8444-444444444444"

# A team's members change a skill only as its editors: someone a share adds
# without a role is a viewer (ENG-5283).
TEAM_EDITS = {f"team:{TEAM_ENG}": "editor"}
NOTHING_SHARED = {"orgAllowed": False, "allowedTeamIds": [], "allowedUserIds": [], "alwaysOn": False, "roles": {}}


def _viewer(
    user: str, *, teams=(), admin=False, share_org=False, write_org=False, share_artifacts_org=False,
    known=True, perms_known=True,
) -> SkillViewer:
    return SkillViewer(
        user_id=user,
        email=EMAILS[user],
        team_ids=frozenset(teams),
        teams_known=known,
        is_admin=admin,
        can_share_skills_org=admin or share_org,
        can_write_skills_org=admin or write_org,
        can_share_artifacts_org=admin or share_artifacts_org,
        permissions_known=admin or perms_known,
    )


def _principal(user: str, *, admin: bool = False) -> Principal:
    roles = frozenset({ORG_MANAGE_ROLE}) if admin else frozenset()
    return Principal(user_id=user, org_id=ORG_ID, email=EMAILS[user], roles=roles)


@pytest.fixture
def org(org_deployment, monkeypatch, tmp_path):
    """One org store and database; ``as_(user)`` is that member's request session."""
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    monkeypatch.setenv("COWORK_SKILLS_DIR", str(tmp_path / "skills"))
    monkeypatch.setenv("COWORK_MEMORY_DIR", str(tmp_path / "memory"))
    monkeypatch.delenv("COWORK_MANAGED_DIR", raising=False)
    get_app_settings.cache_clear()
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    sessions: list[ScopedSession] = []

    def as_(user: str, org_id: str = ORG_ID) -> ScopedSession:
        session = ScopedSession(Session(engine), TenantScope(org_mode=True, org_id=org_id, user_id=user))
        sessions.append(session)
        return session

    async def unit(work, *, scope):
        # A unit on this org's database, as the member the scope names.
        return work(as_(scope.user_id, scope.org_id))

    # Every unit the skills routes and a turn's start run, on this database.
    monkeypatch.setattr(skills_ep, "run_efs_unit", unit)
    monkeypatch.setattr(sharing_ep, "run_efs_unit", unit)
    monkeypatch.setattr(responses_mod, "run_db", unit)
    monkeypatch.setattr(responses_mod, "run_efs_unit", unit)
    try:
        yield SimpleNamespace(as_=as_)
    finally:
        for session in sessions:
            session.close()
        get_app_settings.cache_clear()


def _await(coroutine):
    """A route's coroutine, run to its end on the caller's thread. The org
    fixture runs its units inline, so a skills route never suspends, and it
    runs here inside another route's unit too, as a change injected while
    that route waits on a lock (_race_on) does, where asyncio.run can't."""
    try:
        coroutine.send(None)
    except StopIteration as done:
        return done.value
    coroutine.close()
    raise AssertionError("the route waited on something the org fixture doesn't run inline")


def _create(org, user: str, label: str, **viewer_kwargs) -> dict:
    return _await(skills_ep.create_skill(
        SkillCreateRequest(label=label, instructions=f"Body of {label}."),
        org.as_(user).scope,
        _principal(user),
        _viewer(user, **viewer_kwargs),
    ))


def _members(*user_ids: str, calls: list | None = None):
    """An org member lookup that knows ``user_ids`` (every test user by default)."""
    known = frozenset(user_ids or EMAILS)

    async def lookup(asked):
        asked = list(asked)
        if calls is not None:
            calls.append(asked)
        return frozenset(u for u in asked if u in known)

    return lookup


def _share(
    ctx, user: str, slug: str, viewer: SkillViewer | None = None, *, admin=False, members=None, **body,
) -> dict:
    """PUT /skills/{slug}/sharing as ``user``, running the org membership
    check (verify_people_in_org) first, as the route's dependency does."""
    request = SkillSharingRequest(**body)
    scoped = ctx.as_(user)
    viewer = viewer or _viewer(user, teams=(TEAM_ENG,), admin=admin)
    stored = _await(sharing_ep.stored_sharing_rule(slug, scoped.scope, viewer))
    verified = _await(
        sharing_ep.verify_people_in_org(request, viewer, stored, members or _members())
    )
    return _await(sharing_ep.set_skill_sharing(slug, request, scoped.scope, _principal(user, admin=admin), viewer, verified))


def _listed(org, user: str, viewer: SkillViewer) -> dict[str, dict]:
    listing = _await(skills_ep.list_skills(org.as_(user).scope, _principal(user), viewer))
    return {skill["id"]: skill for skill in listing["skills"] if not skill["isBuiltin"]}


def _refused(call, status: int, detail: str | None = None) -> None:
    with pytest.raises(HTTPException) as caught:
        call()
    assert caught.value.status_code == status
    if detail is not None:
        assert detail in caught.value.detail


def _legacy_skill(scope: TenantScope, slug: str, body: str = "Legacy body.", **metadata) -> None:
    """A skill written straight to the store, with no skill_access row: one
    from before sharing, or one an agent wrote."""
    root = SkillService(scope).root / slug
    root.mkdir(parents=True)
    skill = Skill(name=slug, description=slug, instructions=body, metadata=metadata)
    (root / "SKILL.md").write_text(dump_skill(skill))


def _row(org, slug: str) -> SkillAccess | None:
    return access_row(org.as_(ALICE), slug)


def _store_rule(org, slug: str, rule: SkillAccessRule) -> None:
    session = org.as_(ALICE)
    stage_access(session, slug, rule)
    session.commit()


@pytest.mark.parametrize("actor", [ALICE, ADMIN], ids=["owner", "administrator"])
def test_preexisting_grants_can_be_withdrawn_independently_of_the_factory_package(org, actor):
    _legacy_skill(org.as_(ALICE).scope, "docs", body="Our private documentation.")
    _attributed(org, "docs", ALICE)
    _store_rule(org, "docs", SkillAccessRule(owner_user_id=ALICE, allowed_team_ids=(TEAM_ENG,)))
    package = "cowork-factory:docs"

    def get(user, skill_id):
        return skills_ep._get_skill(
            org.as_(user), skill_id=skill_id, principal=_principal(user),
            viewer=_viewer(user, teams=(TEAM_ENG,)),
        )

    owner = get(ALICE, "docs")
    assert not owner["isBuiltin"] and not owner["canEdit"] and owner["capabilities"]["canShare"]
    assert "factoryOnly" not in owner
    assert get(BOB, "docs")["declarative"].strip() == "Our private documentation."
    _refused(lambda: _share(org, BOB, "docs", allowed_team_ids=[]), 403)
    shipped = get(BOB, package)
    assert shipped["id"] == shipped["label"] == package
    assert shipped["isBuiltin"] and not shipped["capabilities"]["canShare"]
    assert shipped["factoryOnly"] is True
    assert shipped["attribution"]["createdBy"] is None
    assert shipped["declarative"] != owner["declarative"]
    assert _me(org, BOB, package, False)["enabledForMe"] is False
    assert get(BOB, "docs")["enabledForMe"] is True
    assert "docs" in _turn(org, BOB, _viewer(BOB, teams=(TEAM_ENG,)))
    _refused(lambda: _share(org, ADMIN, package, admin=True, org_allowed=False), 403)

    _share(org, actor, "docs", admin=actor == ADMIN, allowed_team_ids=[])
    _refused(lambda: get(BOB, "docs"), 404)
    assert "docs" not in _turn(org, BOB, _viewer(BOB, teams=(TEAM_ENG,)))
    assert get(BOB, package)["declarative"] == shipped["declarative"]
    assert get(ALICE, "docs")["declarative"] == owner["declarative"]


def test_factory_packaged_read_failure_retries_before_marking_legacy_access_complete(org, monkeypatch):
    from cowork.services.skill_access import _backfilled

    db = org.as_(ALICE)
    _legacy_skill(db.scope, "docs")
    service = SkillService(db.scope, viewer=_viewer(ALICE), session=db)
    service.ensure_builtin_skills()
    package_dir = skills_module.BUILTIN_SKILLS_DIR / "docs"
    read_bytes = type(package_dir).read_bytes
    skills_module._packaged_factory_skill.cache_clear()

    def unreadable(path):
        if path == package_dir / "SKILL.md":
            raise OSError("temporarily unavailable")
        return read_bytes(path)

    with monkeypatch.context() as patch:
        patch.setattr(type(package_dir), "read_bytes", unreadable)
        service.list_visible_skills()
        assert not _backfilled(db)
        assert _row(org, "docs") is None

    fresh = SkillService(db.scope, viewer=_viewer(ALICE), session=db)
    entries = {entry.catalog_id for entry in fresh.list_visible_skills()}
    assert {"docs", "cowork-factory:docs"} <= entries
    assert _backfilled(db) and _row(org, "docs").org_allowed


def test_org_catalog_classifies_each_shipped_store_copy_once(org, monkeypatch):
    db = org.as_(ALICE)
    SkillService(db.scope).ensure_builtin_skills()
    skills_ep._list_skills(db, principal=_principal(ALICE), viewer=_viewer(ALICE))
    comparisons = []
    compare = SkillService._matches_factory_files

    def count(service, slug, expected):
        comparisons.append(slug)
        return compare(service, slug, expected)

    monkeypatch.setattr(SkillService, "_matches_factory_files", count)
    listed = skills_ep._list_skills(db, principal=_principal(ALICE), viewer=_viewer(ALICE))
    assert "cowork-factory:docs" in {entry["id"] for entry in listed["skills"]}
    assert sorted(comparisons) == sorted(skills_module.FACTORY_SKILL_SLUGS)


def test_existing_shipped_skill_url_and_switch_address_the_same_packaged_entry(org):
    db = org.as_(ALICE)
    SkillService(db.scope).ensure_builtin_skills()
    stage_enabled_for_me(db, "docs", False)
    db.commit()
    old = skills_ep._get_skill(db, skill_id="docs", principal=_principal(ALICE), viewer=_viewer(ALICE))
    package = skills_ep._get_skill(db, skill_id="cowork-factory:docs", principal=_principal(ALICE), viewer=_viewer(ALICE))
    assert old == package
    assert old["enabledForMe"] is False
    assert _me(org, ALICE, "cowork-factory:docs", True)["enabledForMe"] is True
    assert _off_rows(org, ALICE) == set()
    assert _me(org, ALICE, "docs", False)["enabledForMe"] is False


# ── the table ────────────────────────────────────────────────────────────────


def test_a_scope_keys_the_uuid_tables_by_its_org_as_a_uuid(org):
    """skill_access and skill_user_setting key their rows by an org UUID
    column, and the scoped session stamps, filters and checks them by the
    scope's org as a UUID: the same org written in capitals reads the same
    rows, another org's stay out of reach, and an org id that isn't a UUID
    fails closed rather than matching nothing or everything."""
    alice = org.as_(ALICE)
    stage_only_owner(alice, slug="notes", owner_user_id=ALICE)
    stage_enabled_for_me(alice, "notes", False)
    alice.commit()
    assert [row.org_id for row in alice.exec(alice.select(SkillAccess)).all()] == [UUID(ORG_ID)]
    assert [row.org_id for row in alice.exec(alice.select(SkillUserSetting)).all()] == [UUID(ORG_ID)]

    assert set(access_rows(org.as_(BOB, org_id=ORG_ID.upper()))) == {"notes"}
    assert access_rows(org.as_(BOB, org_id=OTHER_ORG_ID)) == {}
    with pytest.raises(TenantMismatchError):
        access_rows(org.as_(BOB, org_id="org-a"))
    with pytest.raises(TenantMismatchError):
        stage_enabled_for_me(org.as_(ALICE, org_id="org-a"), "notes", False)


def test_the_table_keeps_one_row_per_skill_per_org(org):
    session = org.as_(ALICE)
    stage_only_owner(session, slug="notes", owner_user_id=ALICE)
    session.commit()
    row = access_row(session, "notes")
    assert (row.org_id, row.owner_user_id, row.org_allowed, row.allowed_team_ids, row.allowed_user_ids,
            row.always_on) == (UUID(ORG_ID), UUID(ALICE), False, [], [], False)
    assert row.created_at is not None and row.modified_at is not None

    # A rule saved again updates the same row; always_on only sticks on a
    # skill shared with everyone or with a team.
    stage_access(session, "notes", SkillAccessRule(
        owner_user_id=ALICE, allowed_team_ids=(TEAM_ENG,), allowed_user_ids=(BOB,), always_on=True,
    ))
    session.commit()
    stage_access(session, "solo", SkillAccessRule(owner_user_id=ALICE, allowed_user_ids=(BOB,), always_on=True))
    session.commit()
    rows = access_rows(session)
    assert set(rows) == {"notes", "solo"}
    assert (rows["notes"].allowed_team_ids, rows["notes"].allowed_user_ids, rows["notes"].always_on) == (
        [TEAM_ENG], [BOB], True,
    )
    assert rows["solo"].always_on is False

    # Another org neither sees nor collides with these rows.
    other = org.as_(BOB, org_id=OTHER_ORG_ID)
    assert access_rows(other) == {}
    stage_only_owner(other, slug="notes", owner_user_id=BOB)
    other.commit()
    assert access_row(org.as_(ALICE), "notes").owner_user_id == UUID(ALICE)

    stage_rename(session, old_slug="notes", new_slug="solo")  # drops the stale row the new name had
    session.commit()
    assert set(access_rows(session)) == {"solo"}
    assert access_rows(session)["solo"].allowed_team_ids == [TEAM_ENG]
    stage_delete(session, "solo")
    session.commit()
    assert access_rows(session) == {}
    assert set(access_rows(other)) == {"notes"}


def test_a_skill_with_no_row_is_its_recorded_creators_or_nobodys():
    """Its SKILL.md's created_by decides nothing: the row does, or with no
    row the creator its attribution records."""
    assert access_rule_for(None) == SkillAccessRule()
    assert access_rule_for(None, ALICE) == SkillAccessRule(owner_user_id=ALICE)
    row = SkillAccess(org_id=ORG_ID, skill_slug="s", owner_user_id=BOB, org_allowed=True, always_on=True)
    assert access_rule_for(row) == SkillAccessRule(
        org_allowed=True, always_on=True, owner_user_id=BOB, roles=(("org", "viewer"),)
    )
    assert normalize_user_ids([f" {ALICE.upper()} ", ALICE, ""]) == (ALICE,)
    with pytest.raises(ValueError):
        normalize_user_ids(["a,b"])


# ── creating and listing ─────────────────────────────────────────────────────


def test_a_new_skill_is_only_its_creators(org):
    created = _create(org, ALICE, "alice-notes", teams=(TEAM_ENG,))

    assert created["section"] == "mine"
    assert created["access"] == NOTHING_SHARED
    assert "sharing" not in created
    assert created["canEdit"] is True
    assert created["owner"] == {"id": ALICE, "email": "alice@x.com", "isOwner": True}
    row = _row(org, "alice-notes")
    assert (row.owner_user_id, row.org_allowed, row.allowed_team_ids, row.allowed_user_ids) == (UUID(ALICE), False, [], [])
    # Nothing about access or ownership is in SKILL.md: the owner is the
    # row's, and the creator the attribution's.
    metadata = SkillService(org.as_(ALICE).scope).get_skill("alice-notes").metadata
    assert not {META_CREATED_BY, "share_org", "share_teams", "share_emails", "always_on", "created_by_email"} & set(
        metadata
    )
    assert "alice-notes" not in _listed(org, BOB, _viewer(BOB, teams=(TEAM_ENG,)))
    _refused(lambda: _await(skills_ep.get_skill("alice-notes", org.as_(BOB).scope, _principal(BOB), _viewer(BOB))), 404)


def test_an_upload_gets_a_row_shared_with_nobody_whatever_its_file_claims(org):
    skill = Skill(
        name="uploaded", description="u", instructions="x",
        metadata={"share_org": "true", META_CREATED_BY: DAVE, "share_teams": TEAM_OPS, "always_on": "true"},
    )
    uploaded = skills_ep._upload_skill_file(
        org.as_(ALICE),
        source=io.BytesIO(dump_skill(skill).encode()),
        filename="SKILL.md",
        principal=_principal(ALICE),
        viewer=_viewer(ALICE),
    )
    assert (uploaded["section"], uploaded["access"]) == ("mine", NOTHING_SHARED)
    # The file's claimed creator is dropped, not kept as a second owner.
    assert SkillService(org.as_(ALICE).scope).get_skill("uploaded").created_by is None
    assert _row(org, "uploaded").owner_user_id == UUID(ALICE)
    assert "uploaded" not in _listed(org, DAVE, _viewer(DAVE, teams=(TEAM_OPS,)))


# ── skills from before sharing ───────────────────────────────────────────────


def _attributed(org, slug: str, creator: str | None, *, pending: bool = False, expired: bool = False) -> None:
    """The SharedResourceAttribution a skill created through the API has:
    its creator, or a claim still pending for a create in flight, or, with
    ``expired``, for one a crash cut short."""
    session = org.as_(ALICE)
    session.add(SharedResourceAttribution(
        resource_kind=SKILL, resource_key=slug, created_by_id=creator, updated_by_id=creator,
        pending_claim_token=str(uuid4()) if pending else None,
        pending_claim_expires_at=(
            datetime.now(timezone.utc) + timedelta(minutes=-1 if expired else 5) if pending else None
        ),
    ))
    session.commit()


def test_a_skill_from_before_sharing_gets_a_row_shared_with_everyone_once(org):
    """The org's first read of its rows gives each skill of the store with no
    row one shared with everyone (what every member saw before sharing), owned by its
    attribution's creator; built-ins get none. Once: a folder written around
    the API afterwards is nobody's."""
    alice = org.as_(ALICE).scope
    _legacy_skill(alice, "house-style")
    _legacy_skill(alice, "alice-guide")
    _attributed(org, "alice-guide", ALICE)

    seen = _listed(org, BOB, _viewer(BOB))["house-style"]
    assert (seen["section"], seen["access"]["orgAllowed"], seen["access"]["alwaysOn"], seen["canEdit"]) == (
        "org", True, False, False,
    )
    # Changing someone else's skill shared with everyone takes skills.write_org.
    assert _listed(org, BOB, _viewer(BOB, write_org=True))["house-style"]["canEdit"] is True
    rows = access_rows(org.as_(ALICE))
    assert {slug: (row.org_allowed, row.owner_user_id, row.always_on) for slug, row in rows.items()} == {
        "house-style": (True, None, False), "alice-guide": (True, UUID(ALICE), False),
    }
    assert "house-style" in build_turn_skills(
        org.as_(BOB).scope, project_name="general", viewer=_viewer(BOB), session=org.as_(BOB),
    )

    _legacy_skill(alice, "written-later")
    assert "written-later" not in _listed(org, BOB, _viewer(BOB, write_org=True))
    assert _row(org, "written-later") is None
    assert _listed(org, ADMIN, _viewer(ADMIN, admin=True))["written-later"]["owner"]["id"] is None


def test_a_skill_from_before_sharing_that_fails_to_parse_still_gets_its_row_shared_with_everyone(org):
    """The one-time backfill gives every skill folder of the store its row,
    whether or not its SKILL.md parses then. One an agent left broken at the
    org's first read keeps the access every member had, so once the
    file is fixed the others see it again rather than losing it for good."""
    scope = org.as_(ALICE).scope
    _legacy_skill(scope, "onboarding")
    _legacy_skill(scope, "house-style")
    skill_file = SkillService(scope).root / "house-style" / "SKILL.md"
    readable = skill_file.read_text()
    skill_file.write_text("---\nname: [unclosed\n---\nBody.")

    # The org's first read runs the backfill, with house-style unreadable.
    listed = _listed(org, BOB, _viewer(BOB))
    assert ("onboarding" in listed, "house-style" in listed) == (True, False)
    row = _row(org, "house-style")
    assert (row.org_allowed, row.owner_user_id) == (True, None)
    skill_file.write_text(readable)
    assert _listed(org, BOB, _viewer(BOB))["house-style"]["section"] == "org"


def test_an_uploaded_skill_from_before_sharing_stays_shared_with_everyone_and_its_creator_keeps_it(org):
    """Its SKILL.md names another creator, which decides nothing: the
    attribution's creator owns it. They edit it, take it back from everyone
    and delete it with neither skills.write_org nor skills.share_org; a
    member who isn't its owner can't edit it."""
    alice_scope = org.as_(ALICE).scope
    _legacy_skill(alice_scope, "uploaded-guide", created_by=EVE)
    _attributed(org, "uploaded-guide", ALICE)
    _legacy_skill(alice_scope, "uploaded-notes", created_by=EVE)
    _attributed(org, "uploaded-notes", ALICE)
    alice = _viewer(ALICE)

    carol = _listed(org, CAROL, _viewer(CAROL))["uploaded-guide"]
    # Someone else's: listed by its owner's id, not as Carol's own (ENG-5106).
    assert carol["owner"]["isOwner"] is False
    assert (carol["section"], carol["access"]["orgAllowed"], carol["owner"]["id"], carol["canEdit"]) == (
        "org", True, ALICE, False,
    )
    _refused(
        lambda: _await(skills_ep.update_skill(
            "uploaded-guide", SkillUpdateRequest(instructions="Bob's edit."), org.as_(BOB).scope, _principal(BOB),
            _viewer(BOB),
        )),
        403,
        skills_ep.ORG_ALLOWED_EDIT_REFUSAL,
    )
    assert _listed(org, ALICE, alice)["uploaded-guide"]["canEdit"] is True
    edited = _await(skills_ep.update_skill(
        "uploaded-guide", SkillUpdateRequest(instructions="Alice's edit."), org.as_(ALICE).scope, _principal(ALICE), alice,
    ))
    assert edited["declarative"] == "Alice's edit."

    out = _share(org, ALICE, "uploaded-guide", alice, org_allowed=False)
    assert (out["access"]["orgAllowed"], out["section"]) == (False, "mine")
    assert "uploaded-guide" not in _listed(org, CAROL, _viewer(CAROL))
    # Sharing it with everyone again still takes skills.share_org.
    _refused(lambda: _share(org, ALICE, "uploaded-guide", alice, org_allowed=True), 403, "skills.share_org")

    _await(skills_ep.delete_skill("uploaded-notes", org.as_(ALICE).scope, _principal(ALICE), alice))
    assert _row(org, "uploaded-notes") is None
    assert "uploaded-notes" not in _listed(org, CAROL, _viewer(CAROL))


def test_two_backfills_of_one_org_at_once_write_each_row_once(org, monkeypatch):
    """Two replicas reading the org for the first time at once both find no
    settings row and both backfill: the unique keys decide, each skill gets
    one row, the org one settings row, and neither read fails."""
    import cowork.services.skill_access as skill_access
    from cowork.models.setting import Setting

    _legacy_skill(org.as_(ALICE).scope, "house-style")
    _attributed(org, "house-style", ALICE)
    # Each read the org's rows and its settings before either wrote.
    monkeypatch.setattr(skill_access, "_backfilled", lambda session: False)
    real_rows = skill_access.access_rows
    monkeypatch.setattr(skill_access, "access_rows", lambda session: {})

    skill_access.backfill_legacy_access(org.as_(ALICE), lambda: ["house-style"])
    skill_access.backfill_legacy_access(org.as_(BOB), lambda: ["house-style"])
    monkeypatch.setattr(skill_access, "access_rows", real_rows)

    session = org.as_(ALICE)
    rows = session.exec(session.select(SkillAccess)).all()
    assert [(row.skill_slug, row.org_allowed, row.owner_user_id) for row in rows] == [("house-style", True, UUID(ALICE))]
    marks = session.exec(session.select(Setting).where(Setting.key == skill_access.BACKFILL_SETTING_KEY)).all()
    assert [(mark.scope, mark.org_id) for mark in marks] == [("org", ORG_ID)]


def test_a_creator_id_that_is_not_a_uuid_leaves_the_skill_ownerless(org):
    """An attribution id that isn't a UUID (one the database has but
    skill_access.owner_user_id, a UUID column, can't hold) leaves the skill
    shared with everyone with no owner, rather than failing the org's first
    read every time."""
    _legacy_skill(org.as_(ALICE).scope, "old-skill")
    session = org.as_(ALICE)
    unsafe_unscoped_session(session).execute(
        text(
            "INSERT INTO shared_resource_attributions (id, org_id, resource_kind, resource_key, created_by_id)"
            " VALUES (:id, :org, :kind, :key, :creator)"
        ),
        {"id": uuid4().hex, "org": ORG_ID, "kind": SKILL, "key": "old-skill", "creator": "x" * 40},
    )
    session.commit()

    assert _listed(org, BOB, _viewer(BOB))["old-skill"]["section"] == "org"
    assert _row(org, "old-skill").owner_user_id is None


def test_the_backfill_leaves_a_create_in_flight_to_its_create(org):
    _legacy_skill(org.as_(ALICE).scope, "being-made")
    _attributed(org, "being-made", ALICE, pending=True)

    assert "being-made" not in _listed(org, BOB, _viewer(BOB, write_org=True))
    assert _row(org, "being-made") is None


def test_a_create_a_crash_cut_short_is_its_creators_and_recovery_gives_it_its_row(org):
    """A create that wrote the skill and crashed before its commit leaves
    the claim pending and no row, and the backfill skips it. The skill is
    still its creator's alone, so their listing reaches it, and once the
    claim's lease runs out the recovery that finalizes it commits the row
    the create would have: shared with nobody but its creator."""
    _legacy_skill(org.as_(ALICE).scope, "crashed")
    _attributed(org, "crashed", ALICE, pending=True, expired=True)

    assert "crashed" not in _listed(org, BOB, _viewer(BOB, write_org=True))
    assert _row(org, "crashed") is None

    seen = _listed(org, ALICE, _viewer(ALICE))["crashed"]
    assert (seen["section"], seen["access"], seen["canEdit"]) == ("mine", NOTHING_SHARED, True)
    row = _row(org, "crashed")
    assert (row.owner_user_id, row.org_allowed, row.allowed_team_ids, row.allowed_user_ids) == (UUID(ALICE), False, [], [])
    assert "crashed" not in _listed(org, BOB, _viewer(BOB, write_org=True))


def _record_coordination_locks(
    monkeypatch, held: list[tuple[str, str]] | None = None
) -> list[tuple[str, str]]:
    """Every coordination lock a call takes, in the order it takes them.
    ``held``, when given, holds the locks taken and not yet released."""
    taken: list[tuple[str, str]] = []
    real = SharedResourceAccess.coordination_lock

    @contextmanager
    def recording(self, namespace, key):
        taken.append((namespace, key))
        with real(self, namespace, key):
            if held is not None:
                held.append((namespace, key))
            try:
                yield
            finally:
                if held is not None:
                    held.pop()

    monkeypatch.setattr(SharedResourceAccess, "coordination_lock", recording)
    return taken


def test_a_listing_with_no_expired_claim_takes_no_coordination_lock(org, monkeypatch):
    """Project creates hold the org-wide project-references lock, so a
    listing that took it for every skill waited behind each of them. Only a
    claim whose lease ran out can need recovery, and a live one stays read-only."""
    for label in ("one", "two", "three"):
        _create(org, ALICE, label)
    _legacy_skill(org.as_(ALICE).scope, "being-made")
    _attributed(org, "being-made", ALICE, pending=True)
    taken = _record_coordination_locks(monkeypatch)

    for user, viewer in ((ALICE, _viewer(ALICE)), (BOB, _viewer(BOB)), (ADMIN, _viewer(ADMIN, admin=True))):
        listed = _listed(org, user, viewer)
        if user != BOB:
            assert {"one", "two", "three"} <= set(listed)
    assert _listed(org, ALICE, _viewer(ALICE))["being-made"]["canEdit"] is False

    assert taken == []


def test_a_listing_recovers_an_expired_claim_under_both_locks_in_order(org, monkeypatch):
    """The project-references lock comes first and the skill's second, the
    order every skill writer takes them in."""
    _create(org, ALICE, "steady")
    _legacy_skill(org.as_(ALICE).scope, "crashed")
    _attributed(org, "crashed", ALICE, pending=True, expired=True)
    held: list[tuple[str, str]] = []
    taken = _record_coordination_locks(monkeypatch, held)
    held_at_recovery: list[list[tuple[str, str]]] = []
    real_recover = SharedResourceAccess.recover_stale_claim

    def recover(self, kind, key, **kwargs):
        held_at_recovery.append(list(held))
        return real_recover(self, kind, key, **kwargs)

    monkeypatch.setattr(SharedResourceAccess, "recover_stale_claim", recover)

    seen = _listed(org, ALICE, _viewer(ALICE))["crashed"]

    # recover_stale_claim takes the skill's lock again inside, reentrantly.
    assert list(dict.fromkeys(taken)) == [(SKILL_PROJECT_REFERENCES, "all"), (SKILL, "crashed")]
    assert held_at_recovery == [[(SKILL_PROJECT_REFERENCES, "all"), (SKILL, "crashed")]]
    assert (seen["canEdit"], seen["attribution"]["createdBy"]["userId"]) == (True, ALICE)


@pytest.mark.parametrize("access_rows", [True, False], ids=["with-access-rows", "with-no-access-row"])
def test_the_skill_list_runs_the_same_statements_at_3_and_30_skills(org, access_rows):
    """A skill with no skill_access row, as one written after the one-time
    backfill by a server from before sharing has, takes its owner from the
    attribution rows, which the list reads once for every such skill."""

    def add(start: int, count: int) -> None:
        session = org.as_(ALICE)
        for i in range(start, start + count):
            slug = f"skill-{i:03d}"
            _legacy_skill(session.scope, slug)
            if access_rows:
                stage_only_owner(session, slug=slug, owner_user_id=ALICE)
            session.add(SharedResourceAttribution(
                resource_kind=SKILL, resource_key=slug, created_by_id=ALICE, updated_by_id=ALICE,
            ))
        session.commit()

    def counted() -> tuple[int, int]:
        session = org.as_(ALICE)
        statements: list[str] = []

        def record(_conn, _cursor, statement, _parameters, _context, _executemany):
            statements.append(statement)

        engine = session.get_bind()
        event.listen(engine, "before_cursor_execute", record)
        try:
            listing = skills_ep._list_skills(session, principal=_principal(ALICE), viewer=_viewer(ALICE))
        finally:
            event.remove(engine, "before_cursor_execute", record)
        return len(listing["skills"]), len(statements)

    # Warm-up: seeds the built-ins and, with a skill of the org's own to read,
    # runs the one-time backfill, so the skills added after it keep no row.
    _create(org, BOB, "bobs-first")
    counted()
    add(0, 3)
    small_skills, small = counted()
    add(3, 27)
    large_skills, large = counted()

    assert large_skills - small_skills == 27
    assert large == small, f"{small} statements at 3 skills, {large} at 30"


def test_a_claim_another_replica_recovered_keeps_the_sharing_set_since(org):
    """A recovery under production's session settings (rows outlive a
    commit) must judge the claim as the database holds it now. Judged from a
    row this session read earlier, it would finalize the skill a second time
    and put its sharing back to its creator alone."""
    from cowork.db.session import get_session_factory

    engine = org.as_(ALICE).get_bind()

    def production_session() -> ScopedSession:
        return ScopedSession(
            get_session_factory(engine)(),
            TenantScope(org_mode=True, org_id=ORG_ID, user_id=ALICE),
        )

    _legacy_skill(org.as_(ALICE).scope, "crashed")
    _attributed(org, "crashed", ALICE, pending=True, expired=True)
    listing = production_session()
    listing_access = SharedResourceAccess(listing, _principal(ALICE))
    held = listing_access._find(SKILL, "crashed")
    assert held is not None and held.pending_claim_token

    replica = production_session()
    assert skills_ep._recover_skill_claim(
        SharedResourceAccess(replica, _principal(ALICE)),
        SkillService(replica.scope, viewer=_viewer(ALICE), session=replica),
        "crashed",
    )
    _share(org, ALICE, "crashed", _viewer(ALICE, share_org=True), org_allowed=True)

    again = skills_ep._recover_skill_claim(
        listing_access,
        SkillService(listing.scope, viewer=_viewer(ALICE), session=listing),
        "crashed",
    )

    assert again is False
    assert _row(org, "crashed").org_allowed is True
    check = org.as_(ALICE)
    events = check.exec(check.select(SharedResourceMutation)).all()
    assert [e.action for e in events if e.resource_key == "crashed"].count("recover") == 1
    for session in (listing, replica):
        session.close()


def test_a_skill_made_after_the_backfill_with_no_row_is_its_creators(org):
    """A server from before sharing, still running during the rollout,
    creates a skill after the org's backfill: it records the creator but
    writes no row. The skill is its creator's alone, not nobody's: they see
    and change it, share it, and nobody else sees it until they do."""
    import cowork.services.skill_access as skill_access

    _create(org, BOB, "bob-notes")  # the org's first read: its backfill runs
    assert skill_access._backfilled(org.as_(BOB))
    _legacy_skill(org.as_(ALICE).scope, "made-during-rollout")
    _attributed(org, "made-during-rollout", ALICE)

    seen = _listed(org, ALICE, _viewer(ALICE))["made-during-rollout"]
    assert (seen["section"], seen["access"], seen["canEdit"], seen["owner"]["id"]) == (
        "mine", NOTHING_SHARED, True, ALICE,
    )
    assert "made-during-rollout" not in _listed(org, BOB, _viewer(BOB, write_org=True))
    assert _listed(org, ADMIN, _viewer(ADMIN, admin=True))["made-during-rollout"]["owner"]["id"] == ALICE

    _share(org, ALICE, "made-during-rollout", _viewer(ALICE), allowed_user_ids=[BOB])
    assert _row(org, "made-during-rollout").owner_user_id == UUID(ALICE)
    assert "made-during-rollout" in _listed(org, BOB, _viewer(BOB))


def test_a_new_skill_is_never_shared_with_everyone_while_it_is_being_created(org, monkeypatch):
    """The org's first read can land right after a create finalizes its
    claim. Its row commits with the claim, so the backfill never takes a new
    skill for one from before sharing and shares it with everyone."""
    real = SharedResourceAccess.finalize_claim
    seen: list[dict] = []

    def finalize_then_read(self, *args, **kwargs):
        finalized = real(self, *args, **kwargs)
        seen.append(_listed(org, CAROL, _viewer(CAROL)))
        return finalized

    monkeypatch.setattr(SharedResourceAccess, "finalize_claim", finalize_then_read)
    _create(org, ALICE, "brand-new")

    assert "brand-new" not in seen[0]
    row = _row(org, "brand-new")
    assert (row.org_allowed, row.owner_user_id) == (False, UUID(ALICE))


def test_the_listing_reads_the_orgs_rows_in_one_query(org, monkeypatch):
    for label in ("one", "two", "three"):
        _create(org, ALICE, label)
    import cowork.services.skill_access as skill_access

    calls: list[int] = []
    real = skill_access.access_rows

    def counted(session):
        calls.append(1)
        return real(session)

    monkeypatch.setattr(skill_access, "access_rows", counted)
    monkeypatch.setattr(skill_access, "access_row", lambda *a: pytest.fail("one query per skill"))
    assert {"one", "two", "three"} <= set(_listed(org, ALICE, _viewer(ALICE)))
    assert calls == [1]


def test_each_member_sees_a_skill_in_their_own_section(org):
    _create(org, ALICE, "team-skill")
    _share(org, ALICE, "team-skill", allowed_team_ids=[TEAM_ENG], allowed_user_ids=[CAROL], roles=TEAM_EDITS)

    # Its owner lists it by its audience too: shared with a team.
    assert _listed(org, ALICE, _viewer(ALICE, teams=(TEAM_ENG,)))["team-skill"]["section"] == "team"
    bob = _listed(org, BOB, _viewer(BOB, teams=(TEAM_ENG,)))["team-skill"]
    assert (bob["section"], bob["canEdit"], bob["owner"]["id"]) == ("team", True, ALICE)
    # Recipients see who owns it, by id (named through /hub/people/?ids=),
    # but only the owner or an admin sees the people.
    assert (bob["owner"]["email"], bob["access"]["allowedUserIds"]) == (None, [])
    carol = _listed(org, CAROL, _viewer(CAROL))["team-skill"]
    assert (carol["section"], carol["canEdit"]) == ("shared_with_me", False)
    assert "team-skill" not in _listed(org, DAVE, _viewer(DAVE, teams=(TEAM_OPS,)))
    # An admin sees and changes every skill, but their turns don't use
    # another member's private one.
    _create(org, DAVE, "dave-private")
    admin = _viewer(ADMIN, admin=True)
    seen = _listed(org, ADMIN, admin)["dave-private"]
    assert (seen["section"], seen["canEdit"]) == ("shared_with_me", True)
    assert "dave-private" not in build_turn_skills(
        org.as_(ADMIN).scope, project_name="general", viewer=admin, session=org.as_(ADMIN),
    )


def test_a_person_is_matched_by_user_id_not_email(org):
    _create(org, ALICE, "for-bob")
    _share(org, ALICE, "for-bob", allowed_user_ids=[BOB])

    assert "for-bob" in _listed(org, BOB, _viewer(BOB))
    # Bob's address on someone else's viewer reaches nothing.
    assert "for-bob" not in _listed(org, CAROL, replace(_viewer(CAROL), email="bob@x.com"))


def test_an_unreachable_team_listing_hides_team_only_skills(org):
    _create(org, ALICE, "team-only")
    _share(org, ALICE, "team-only", allowed_team_ids=[TEAM_ENG])
    _create(org, ALICE, "for-bob")
    _share(org, ALICE, "for-bob", allowed_user_ids=[BOB])

    blind = _viewer(BOB, known=False)
    assert set(_listed(org, BOB, blind)) == {"for-bob"}
    assert "team-only" not in build_turn_skills(
        org.as_(BOB).scope, project_name="general", viewer=blind, session=org.as_(BOB),
    )


def test_the_viewer_resolves_teams_and_permissions_from_mindshub_and_fails_closed(monkeypatch):
    mindshub_teams.reset_caches_for_tests()
    answers = {
        mindshub_teams.TEAMS_PATH: {"results": [{"id": TEAM_ENG, "display_name": "Eng", "is_default": False}]},
        mindshub_teams.ENTITLEMENTS_PATH: {"permissions": ["skills.share_org", "artifacts.share_org"]},
    }

    async def mindshub_read(path, bearer):
        return answers.get(path)

    monkeypatch.setattr(mindshub_teams, "get_mindshub_reply", auth_replies(mindshub_read))
    scope = TenantScope(org_mode=True, org_id=ORG_ID, user_id=BOB)
    viewer = asyncio.run(resolve_skill_viewer(scope=scope, principal=_principal(BOB), bearer_token="t"))
    assert (
        viewer.team_ids, viewer.teams_known, viewer.can_share_skills_org, viewer.can_write_skills_org,
        viewer.can_share_artifacts_org,
    ) == (frozenset({TEAM_ENG}), True, True, False, True)
    assert viewer.email == "bob@x.com"

    mindshub_teams.reset_caches_for_tests()
    answers.clear()
    blind = asyncio.run(resolve_skill_viewer(scope=scope, principal=_principal(BOB), bearer_token="t"))
    assert (blind.team_ids, blind.teams_known, blind.can_share_skills_org, blind.can_share_artifacts_org) == (
        frozenset(), False, False, False,
    )
    admin = asyncio.run(resolve_skill_viewer(
        scope=TenantScope(org_mode=True, org_id=ORG_ID, user_id=ADMIN),
        principal=_principal(ADMIN, admin=True), bearer_token="t",
    ))
    assert (admin.can_share_skills_org, admin.can_write_skills_org, admin.can_share_artifacts_org) == (
        True, True, True,
    )
    assert asyncio.run(resolve_skill_viewer(scope=LOCAL_SCOPE, principal=None, bearer_token="t")) is None
    mindshub_teams.reset_caches_for_tests()


# ── PUT /skills/{slug}/sharing ───────────────────────────────────────────────


def test_sharing_normalizes_people_and_keeps_teams(org):
    _create(org, ALICE, "shared")
    out = _share(
        org, ALICE, "shared",
        allowed_team_ids=[TEAM_ENG, TEAM_ENG], allowed_user_ids=[f" {CAROL.upper()}", CAROL, BOB],
    )

    assert out["access"] == {
        "orgAllowed": False, "allowedTeamIds": [TEAM_ENG], "allowedUserIds": [CAROL, BOB], "alwaysOn": False,
        # Everyone a share adds without a role uses the skill only.
        "roles": {f"team:{TEAM_ENG}": "viewer", f"user:{CAROL}": "viewer", f"user:{BOB}": "viewer"},
    }
    row = _row(org, "shared")
    assert (row.allowed_team_ids, row.allowed_user_ids) == ([TEAM_ENG], [CAROL, BOB])
    _refused(lambda: _share(org, ALICE, "shared", allowed_user_ids=["not an id"]), 400, "not a valid person id")


def test_a_team_named_in_uppercase_is_stored_canonical_and_reaches_the_team(org):
    """MindsHub lists a team by its lowercase UUID. An admin's share naming
    it in uppercase is stored lowercase, so the team's members see the
    skill."""
    _create(org, ALICE, "eng-guide")
    out = _share(org, ADMIN, "eng-guide", _viewer(ADMIN, admin=True), admin=True, allowed_team_ids=[TEAM_ENG.upper()])
    assert out["access"]["allowedTeamIds"] == [TEAM_ENG]
    assert _row(org, "eng-guide").allowed_team_ids == [TEAM_ENG]
    assert _listed(org, BOB, _viewer(BOB, teams=(TEAM_ENG,)))["eng-guide"]["section"] == "team"


def test_an_id_that_is_not_a_uuid_is_a_400_naming_it_and_asks_mindshub_nothing(org):
    """MindsHub keys people and teams by UUID. A person id that isn't one is
    a 400 naming it before any member lookup, never the retryable 503 a
    lookup MindsHub refuses would read as; a team id that isn't one is a 400
    too, an admin's included, and nothing is stored."""
    _create(org, ALICE, "shared")
    calls: list = []
    _refused(
        lambda: _share(org, ALICE, "shared", members=_members(calls=calls), allowed_user_ids=[BOB, "bob"]),
        400, "'bob' is not a valid person id.",
    )
    assert calls == []
    _refused(
        lambda: _share(org, ADMIN, "shared", _viewer(ADMIN, admin=True), admin=True, allowed_team_ids=["Eng"]),
        400, "'Eng' is not a valid team id.",
    )
    row = _row(org, "shared")
    assert (row.allowed_user_ids, row.allowed_team_ids) == ([], [])


def test_only_the_owner_or_an_admin_changes_teams_and_people(org):
    _create(org, ALICE, "shared")
    _share(org, ALICE, "shared", allowed_team_ids=[TEAM_ENG])

    _refused(lambda: _share(org, BOB, "shared", allowed_user_ids=[DAVE]), 403, "owner or an organization admin")
    admin = _viewer(ADMIN, admin=True)
    out = _share(org, ADMIN, "shared", admin, admin=True, allowed_team_ids=[TEAM_ENG, TEAM_OPS])
    # An admin may name a team they aren't in, and the owner stays the owner.
    assert out["access"]["allowedTeamIds"] == [TEAM_ENG, TEAM_OPS]
    assert _row(org, "shared").owner_user_id == UUID(ALICE)


def test_a_team_must_be_one_the_sharer_belongs_to(org):
    _create(org, ALICE, "shared")

    _refused(lambda: _share(org, ALICE, "shared", allowed_team_ids=[TEAM_OPS]), 400, "teams you belong to")
    blind = _viewer(ALICE, known=False)
    _refused(lambda: _share(org, ALICE, "shared", blind, allowed_team_ids=[TEAM_ENG]), 503)
    # Keeping a team already listed needs no listing.
    _share(org, ALICE, "shared", allowed_team_ids=[TEAM_ENG])
    _share(org, ALICE, "shared", blind, allowed_team_ids=[TEAM_ENG], allowed_user_ids=[BOB])


def test_sharing_with_everyone_takes_the_share_org_capability(org):
    _create(org, ALICE, "shared")

    _refused(lambda: _share(org, ALICE, "shared", org_allowed=True), 403, "skills.share_org")
    out = _share(org, ALICE, "shared", _viewer(ALICE, share_org=True), org_allowed=True)
    # Its owner's own skill moves to the org section once shared with everyone.
    assert (out["access"]["orgAllowed"], out["section"]) == (True, "org")
    assert _listed(org, ALICE, _viewer(ALICE, share_org=True))["shared"]["section"] == "org"
    assert _row(org, "shared").org_allowed is True
    # Its owner takes it back without the capability.
    out = _share(org, ALICE, "shared", _viewer(ALICE), org_allowed=False)
    assert (out["access"]["orgAllowed"], _row(org, "shared").org_allowed) == (False, False)


def test_sharing_with_everyone_also_takes_owning_the_skill_or_admin(org):
    """skills.share_org alone doesn't let someone a skill was shared with
    share it with everyone, or take that back: the owner or an admin decides."""
    _create(org, ALICE, "team-skill")
    _share(org, ALICE, "team-skill", allowed_team_ids=[TEAM_ENG], allowed_user_ids=[BOB])
    bob = _viewer(BOB, teams=(TEAM_ENG,), share_org=True)

    _refused(
        lambda: _share(org, BOB, "team-skill", bob, org_allowed=True), 403, sharing_ep.SHARING_OWNER_REFUSAL,
    )
    assert _row(org, "team-skill").org_allowed is False
    out = _share(org, ADMIN, "team-skill", _viewer(ADMIN, admin=True, share_org=True), admin=True, org_allowed=True)
    assert out["access"]["orgAllowed"] is True
    _refused(
        lambda: _share(org, BOB, "team-skill", bob, org_allowed=False), 403, sharing_ep.SHARING_OWNER_REFUSAL,
    )
    out = _share(org, ALICE, "team-skill", _viewer(ALICE, teams=(TEAM_ENG,), share_org=True), org_allowed=False)
    assert out["access"]["orgAllowed"] is False


def test_an_owners_skill_is_listed_by_its_audience(org):
    """The owner's section follows who the skill reaches: only them or
    people is "mine", a team is "team", everyone is "org"."""
    _create(org, ALICE, "mine")
    alice = _viewer(ALICE, teams=(TEAM_ENG,), share_org=True)
    assert _listed(org, ALICE, alice)["mine"]["section"] == "mine"
    out = _share(org, ALICE, "mine", alice, allowed_user_ids=[BOB])
    assert out["section"] == "mine"
    out = _share(org, ALICE, "mine", alice, allowed_team_ids=[TEAM_ENG], allowed_user_ids=[BOB])
    assert out["section"] == "team"
    assert _listed(org, ALICE, alice)["mine"]["section"] == "team"
    out = _share(org, ALICE, "mine", alice, org_allowed=True, allowed_team_ids=[TEAM_ENG])
    assert out["section"] == "org"
    assert _listed(org, ALICE, alice)["mine"]["section"] == "org"
    out = _share(org, ALICE, "mine", alice, org_allowed=False, allowed_team_ids=[])
    assert out["section"] == "mine"


def _with_default(viewer: SkillViewer) -> SkillViewer:
    """``viewer`` in an org whose default team (everyone) is TEAM_ALL."""
    return replace(viewer, team_ids=viewer.team_ids | {TEAM_ALL}, default_team_id=TEAM_ALL)


def test_sharing_with_the_default_team_is_sharing_with_everyone(org):
    _create(org, ALICE, "shared")

    member = _with_default(_viewer(ALICE, teams=(TEAM_ENG,)))
    _refused(lambda: _share(org, ALICE, "shared", member, allowed_team_ids=[TEAM_ALL]), 403, "skills.share_org")
    _refused(
        lambda: _share(org, ALICE, "shared", member, allowed_team_ids=[TEAM_ENG, TEAM_ALL]), 403, "skills.share_org",
    )
    assert _row(org, "shared").org_allowed is False

    sharer = _with_default(_viewer(ALICE, teams=(TEAM_ENG,), share_org=True))
    out = _share(org, ALICE, "shared", sharer, allowed_team_ids=[TEAM_ALL, TEAM_ENG])
    assert (out["access"]["orgAllowed"], out["access"]["allowedTeamIds"]) == (True, [TEAM_ENG])
    row = _row(org, "shared")
    assert (row.org_allowed, row.allowed_team_ids) == (True, [TEAM_ENG])


def test_a_stored_default_team_share_reads_as_shared_with_everyone(org):
    _create(org, ALICE, "everyone")
    _store_rule(org, "everyone", SkillAccessRule(owner_user_id=ALICE, allowed_team_ids=(TEAM_ALL,), always_on=True))
    bob = _with_default(_viewer(BOB))
    seen = _listed(org, BOB, bob)["everyone"]
    assert (seen["section"], seen["access"]["orgAllowed"], seen["access"]["allowedTeamIds"]) == ("org", True, [])
    # Everyone's edit rule: a member of the default team alone doesn't change it.
    assert seen["canEdit"] is False
    assert _listed(org, BOB, replace(bob, can_write_skills_org=True))["everyone"]["canEdit"] is True
    assert build_turn_skills(org.as_(BOB).scope, project_name="general", viewer=bob, session=org.as_(BOB))[
        "everyone"
    ].always_on is True
    # Rewritten as org_allowed the next time its access is saved.
    _share(org, ALICE, "everyone", _with_default(_viewer(ALICE)), allowed_user_ids=[CAROL])
    row = _row(org, "everyone")
    assert (row.org_allowed, row.allowed_team_ids, row.allowed_user_ids) == (True, [], [CAROL])


def test_the_viewer_learns_the_default_team_from_mindshub(monkeypatch):
    mindshub_teams.reset_caches_for_tests()

    async def mindshub_read(path, bearer):
        if path == mindshub_teams.TEAMS_PATH:
            return {"results": [{"id": TEAM_ENG}, {"id": TEAM_ALL, "is_default": True}]}
        return {"permissions": []}

    monkeypatch.setattr(mindshub_teams, "get_mindshub_reply", auth_replies(mindshub_read))
    viewer = asyncio.run(resolve_skill_viewer(
        scope=TenantScope(org_mode=True, org_id=ORG_ID, user_id=ALICE),
        principal=_principal(ALICE), bearer_token="t",
    ))
    assert viewer.default_team_id == TEAM_ALL
    mindshub_teams.reset_caches_for_tests()


def test_a_mindshub_mode_shared_only_body_changes_nothing(org):
    """The personal-partition body, {"shared": bool}, reaches the org route as
    an audience with nothing set, which keeps what the skill has."""
    _create(org, ALICE, "shared")
    out = _share(org, ALICE, "shared", shared=True)
    assert out["access"] == NOTHING_SHARED


def test_a_skill_the_caller_cannot_see_or_a_builtin_is_refused(org):
    _create(org, DAVE, "dave-private")
    _refused(lambda: _share(org, ALICE, "dave-private", org_allowed=False), 404)
    SkillService(org.as_(ALICE).scope).ensure_builtin_skills()
    builtin = sorted(BUILTIN_SKILL_SLUGS)[0]
    _refused(lambda: _share(org, ADMIN, builtin, _viewer(ADMIN, admin=True), admin=True, org_allowed=False), 403)


# ── changing a shared skill ──────────────────────────────────────────────────


def test_team_members_change_a_team_skill_and_recipients_only_read(org):
    _create(org, ALICE, "team-skill")
    _share(org, ALICE, "team-skill", allowed_team_ids=[TEAM_ENG], allowed_user_ids=[CAROL], roles=TEAM_EDITS)

    edited = _await(skills_ep.update_skill(
        "team-skill", SkillUpdateRequest(instructions="Bob's edit."), org.as_(BOB).scope, _principal(BOB),
        _viewer(BOB, teams=(TEAM_ENG,)),
    ))
    assert edited["declarative"] == "Bob's edit."
    _refused(
        lambda: _await(skills_ep.update_skill(
            "team-skill", SkillUpdateRequest(enabled=False), org.as_(CAROL).scope, _principal(CAROL), _viewer(CAROL),
        )),
        403,
        skills_ep.SKILL_EDIT_REFUSAL,
    )
    _refused(lambda: _await(skills_ep.delete_skill("team-skill", org.as_(CAROL).scope, _principal(CAROL), _viewer(CAROL))), 403)
    _refused(lambda: _await(skills_ep.delete_skill("team-skill", org.as_(DAVE).scope, _principal(DAVE), _viewer(DAVE))), 404)


def test_a_rename_moves_the_row_and_a_delete_removes_it(org):
    _create(org, ALICE, "team-skill")
    _share(org, ALICE, "team-skill", allowed_team_ids=[TEAM_ENG], allowed_user_ids=[CAROL], roles=TEAM_EDITS)
    bob = _viewer(BOB, teams=(TEAM_ENG,))

    renamed = _await(skills_ep.update_skill(
        "team-skill", SkillUpdateRequest(label="eng-skill"), org.as_(BOB).scope, _principal(BOB), bob,
    ))
    assert renamed["access"]["allowedTeamIds"] == [TEAM_ENG]
    assert _row(org, "team-skill") is None
    row = _row(org, "eng-skill")
    assert (row.owner_user_id, row.allowed_team_ids, row.allowed_user_ids) == (UUID(ALICE), [TEAM_ENG], [CAROL])
    assert "eng-skill" in _listed(org, CAROL, _viewer(CAROL))

    _await(skills_ep.delete_skill("eng-skill", org.as_(BOB).scope, _principal(BOB), bob))
    assert _row(org, "eng-skill") is None
    # A new skill of the old name starts over as its creator's alone.
    _create(org, DAVE, "eng-skill")
    assert "eng-skill" not in _listed(org, CAROL, _viewer(CAROL))
    assert _row(org, "eng-skill").owner_user_id == UUID(DAVE)


def test_a_skill_shared_with_everyone_takes_write_org_to_change_unless_you_own_it(org):
    _create(org, ALICE, "policy")
    _share(org, ALICE, "policy", _viewer(ALICE, share_org=True), org_allowed=True)

    def edit(user, viewer):
        return _await(skills_ep.update_skill(
            "policy", SkillUpdateRequest(instructions=f"{user} edit"), org.as_(user).scope, _principal(user), viewer,
        ))

    # Its owner keeps changing it, whoever it is shared with.
    assert edit(ALICE, _viewer(ALICE))["declarative"] == f"{ALICE} edit"
    _refused(lambda: edit(CAROL, _viewer(CAROL)), 403, "skills.write_org")
    _refused(
        lambda: _await(skills_ep.update_skill(
            "policy", SkillUpdateRequest(enabled=False), org.as_(BOB).scope, _principal(BOB), _viewer(BOB),
        )),
        403,
        "skills.write_org",
    )
    assert edit(BOB, _viewer(BOB, write_org=True))["declarative"] == f"{BOB} edit"
    assert edit(ADMIN, _viewer(ADMIN, admin=True))["declarative"] == f"{ADMIN} edit"


# ── concurrent changes ───────────────────────────────────────────────────────


def _race_on(monkeypatch, lock_name: str, slug: str, other_change) -> None:
    """Run ``other_change`` to its commit while the first request to take the
    skill's ``lock_name`` lock (coordination_lock or mutation_lock) waits on
    it, after that request read the skill's row."""
    real = getattr(SharedResourceAccess, lock_name)
    ran: list[bool] = []

    @contextmanager
    def lock(self, namespace, key, *args, **kwargs):
        if namespace == SKILL and key == slug and not ran:
            ran.append(True)
            other_change()
        with real(self, namespace, key, *args, **kwargs) as held:
            yield held

    monkeypatch.setattr(SharedResourceAccess, lock_name, lock)


def test_the_rows_are_read_from_the_database_not_the_sessions_copy(org):
    """A session that still holds a skill's row reads another session's
    committed change, not the copy it loaded before: what a re-check under a
    skill's lock needs, whoever else holds the row."""
    _create(org, ALICE, "shared")
    one, many = org.as_(ALICE), org.as_(ALICE)
    held = (access_row(one, "shared"), access_rows(many)["shared"])
    other = org.as_(ALICE)
    stage_access(other, "shared", SkillAccessRule(owner_user_id=ALICE, allowed_team_ids=(TEAM_ENG,)))
    other.commit()

    assert access_row(one, "shared").allowed_team_ids == [TEAM_ENG]
    assert access_rows(many)["shared"].allowed_team_ids == [TEAM_ENG]
    assert [row.allowed_team_ids for row in held] == [[TEAM_ENG], [TEAM_ENG]]


def test_two_concurrent_sharing_changes_both_land(org, monkeypatch):
    """Alice saves the team again from one tab while another tab's save, which
    took the team off and added Carol, commits first. The later save reads
    the row again under the skill's lock: read from before it waited, the
    team already looked shared, nothing was written, and the reply claimed a
    team the row no longer had."""
    _create(org, ALICE, "shared")
    _share(org, ALICE, "shared", allowed_team_ids=[TEAM_ENG])
    _race_on(
        monkeypatch, "coordination_lock", "shared",
        lambda: _share(org, ALICE, "shared", allowed_team_ids=[], allowed_user_ids=[CAROL]),
    )

    out = _share(org, ALICE, "shared", allowed_team_ids=[TEAM_ENG])

    row = _row(org, "shared")
    assert (row.allowed_team_ids, row.allowed_user_ids) == ([TEAM_ENG], [CAROL])
    assert (out["access"]["allowedTeamIds"], out["access"]["allowedUserIds"]) == ([TEAM_ENG], [CAROL])


def test_an_edit_rechecks_a_sharing_change_made_while_it_waited(org, monkeypatch):
    """Bob edits a skill shared with his team; while he waits on its lock,
    its owner takes it back from the team. The re-check under the lock reads
    the row again and refuses him."""
    _create(org, ALICE, "team-skill")
    _share(org, ALICE, "team-skill", allowed_team_ids=[TEAM_ENG])
    _race_on(
        monkeypatch, "mutation_lock", "team-skill",
        lambda: _share(org, ALICE, "team-skill", allowed_team_ids=[]),
    )

    _refused(
        lambda: _await(skills_ep.update_skill(
            "team-skill", SkillUpdateRequest(instructions="Bob's edit."), org.as_(BOB).scope, _principal(BOB),
            _viewer(BOB, teams=(TEAM_ENG,)),
        )),
        403,
        skills_ep.SKILL_EDIT_REFUSAL,
    )
    assert SkillService(org.as_(ALICE).scope).get_skill("team-skill").instructions == "Body of team-skill."


# ── the credential and MindsHub being unreachable ────────────────────


def test_a_credential_from_another_org_grants_nothing(org, monkeypatch):
    """A Member of this org presents, in X-MindsHub-Authorization, a
    credential from another org of theirs whose entitlements list
    skills.share_org. The viewer reads teams and permissions with the
    Authorization the gateway validated, so sharing a skill with everyone is still
    a 403, and every read to MindsHub carried that bearer."""
    mindshub_teams.reset_caches_for_tests()
    asked: list[tuple[str, str]] = []

    async def mindshub_read(path, bearer):
        asked.append((path, bearer))
        if bearer == "other-org-credential":
            return {"permissions": ["skills.share_org", "skills.write_org"], "results": []}
        if path == mindshub_teams.ENTITLEMENTS_PATH:
            return {"permissions": []}
        return {"results": [{"id": TEAM_ENG}]}

    monkeypatch.setattr(mindshub_teams, "get_mindshub_reply", auth_replies(mindshub_read))
    _create(org, ALICE, "shared")
    scope = org.as_(ALICE).scope
    viewer = asyncio.run(skills_ep.get_skill_viewer(member_request(), scope, _principal(ALICE)))

    assert (viewer.can_share_skills_org, viewer.can_write_skills_org, viewer.permissions_known) == (
        False, False, True,
    )
    _refused(lambda: _share(org, ALICE, "shared", viewer, org_allowed=True), 403, sharing_ep.SHARING_ORG_REFUSAL)
    assert _row(org, "shared").org_allowed is False
    assert {bearer for _path, bearer in asked} == {MEMBER_BEARER}
    mindshub_teams.reset_caches_for_tests()


def test_the_turn_reads_the_callers_teams_with_the_gateway_credential(monkeypatch):
    from cowork.api.v1.endpoints import responses as responses_ep

    built: list[str] = []

    class _Handler:
        def __init__(self, *, principal, mindshub_bearer, ui_locale=None):
            built.append(mindshub_bearer)
            raise RuntimeError("stop here")

    async def _admit(**_kwargs) -> None:
        return None

    async def _runtime_ready(_request) -> None:
        return None

    monkeypatch.setattr("cowork.handlers.responses.ResponsesHandler", _Handler)
    monkeypatch.setattr(responses_ep, "_refuse_while_answering", _admit)
    monkeypatch.setattr(responses_ep, "wait_for_request_agent_runtime", _runtime_ready)
    with pytest.raises(RuntimeError):
        asyncio.run(responses_ep.responses(SimpleNamespace(conversation=None), member_request(), None))
    assert built == [MEMBER_BEARER]


def test_an_unreachable_permissions_read_is_a_503_not_a_403(org):
    """While MindsHub can't list the caller's permissions, a change
    that rests on them answers 503 mindshub_unreachable, never the 403 that says
    they lack a permission they may hold."""
    _create(org, ALICE, "shared")
    blind = _viewer(ALICE, teams=(TEAM_ENG,), perms_known=False)

    for change in ({"org_allowed": True}, {"allowed_team_ids": [TEAM_ALL]}):
        with pytest.raises(HTTPException) as caught:
            _share(org, ALICE, "shared", replace(blind, team_ids=blind.team_ids | {TEAM_ALL}, default_team_id=TEAM_ALL),
                   **change)
        assert (caught.value.status_code, caught.value.detail["code"]) == (503, MINDSHUB_UNREACHABLE)
    assert _row(org, "shared").org_allowed is False
    # A change that needs no permission still goes through.
    assert _share(org, ALICE, "shared", blind, allowed_user_ids=[BOB])["access"]["allowedUserIds"] == [BOB]

    _share(org, ADMIN, "shared", _viewer(ADMIN, admin=True), admin=True, org_allowed=True)
    with pytest.raises(HTTPException) as caught:
        _share(org, BOB, "shared", _viewer(BOB, perms_known=False), always_on=True)
    assert (caught.value.status_code, caught.value.detail["code"]) == (503, MINDSHUB_UNREACHABLE)
    with pytest.raises(HTTPException) as caught:
        _await(skills_ep.update_skill(
            "shared", SkillUpdateRequest(instructions="Bob's edit."), org.as_(BOB).scope, _principal(BOB),
            _viewer(BOB, perms_known=False),
        ))
    assert (caught.value.status_code, caught.value.detail["code"]) == (503, MINDSHUB_UNREACHABLE)


def test_an_unreachable_team_listing_is_a_503_for_a_team_change(org):
    _create(org, ALICE, "team-skill")
    _share(org, ALICE, "team-skill", allowed_team_ids=[TEAM_ENG])
    _share(org, ALICE, "team-skill", allowed_user_ids=[CAROL])

    with pytest.raises(HTTPException) as caught:
        _share(org, ALICE, "team-skill", _viewer(ALICE, known=False), allowed_team_ids=[TEAM_ENG, TEAM_OPS])
    assert (caught.value.status_code, caught.value.detail["code"]) == (503, MINDSHUB_UNREACHABLE)
    # Carol, named on it, would be a 403 if her teams were known; unknown, a 503.
    with pytest.raises(HTTPException) as caught:
        _share(org, CAROL, "team-skill", _viewer(CAROL, known=False), always_on=True)
    assert (caught.value.status_code, caught.value.detail["code"]) == (503, MINDSHUB_UNREACHABLE)
    _refused(lambda: _share(org, CAROL, "team-skill", _viewer(CAROL), always_on=True), 403)


def test_the_viewer_knows_when_permissions_could_not_be_read(monkeypatch):
    mindshub_teams.reset_caches_for_tests()

    async def mindshub_read(path, bearer):
        return {"results": [{"id": TEAM_ENG}]} if path == mindshub_teams.TEAMS_PATH else None

    monkeypatch.setattr(mindshub_teams, "get_mindshub_reply", auth_replies(mindshub_read))
    scope = TenantScope(org_mode=True, org_id=ORG_ID, user_id=BOB)
    viewer = asyncio.run(resolve_skill_viewer(scope=scope, principal=_principal(BOB), bearer_token="t"))
    assert (viewer.teams_known, viewer.permissions_known, viewer.can_share_skills_org) == (True, False, False)
    admin = asyncio.run(resolve_skill_viewer(
        scope=TenantScope(org_mode=True, org_id=ORG_ID, user_id=ADMIN),
        principal=_principal(ADMIN, admin=True), bearer_token="t",
    ))
    assert (admin.permissions_known, admin.can_share_skills_org) == (True, True)
    mindshub_teams.reset_caches_for_tests()


def test_adding_a_team_while_the_teams_are_unreadable_is_a_503_even_for_an_admin(org):
    """The org's default team is never stored: named among the teams it is
    everyone. While the caller's teams can't be read the default team can't
    be told apart, so a change that adds a team is a 503, an admin's
    included, and nothing is written. Keeping the teams the skill has still
    saves."""
    _create(org, ALICE, "shared")
    _share(org, ALICE, "shared", allowed_team_ids=[TEAM_ENG])
    admin = _viewer(ADMIN, admin=True, known=False)
    with pytest.raises(HTTPException) as caught:
        _share(org, ADMIN, "shared", admin, admin=True, allowed_team_ids=[TEAM_ENG, TEAM_ALL])
    assert (caught.value.status_code, caught.value.detail["code"]) == (503, MINDSHUB_UNREACHABLE)
    row = _row(org, "shared")
    assert (row.org_allowed, row.allowed_team_ids) == (False, [TEAM_ENG])
    out = _share(org, ADMIN, "shared", admin, admin=True, allowed_team_ids=[TEAM_ENG], allowed_user_ids=[BOB])
    assert (out["access"]["allowedTeamIds"], out["access"]["allowedUserIds"]) == ([TEAM_ENG], [BOB])


def test_a_kept_team_the_org_deleted_stays_and_grants_nothing(org):
    """A team deleted after the skill was shared with it is kept on the
    owner's next save, which asks MindsHub for no list of the org's
    teams: its id matches no one's teams, so it grants nothing."""
    _create(org, ALICE, "shared")
    _store_rule(org, "shared", SkillAccessRule(owner_user_id=ALICE, allowed_team_ids=(TEAM_ENG, TEAM_ELSEWHERE)))
    out = _share(org, ALICE, "shared", _viewer(ALICE, teams=(TEAM_ENG,)), allowed_user_ids=[BOB])
    assert out["access"]["allowedTeamIds"] == [TEAM_ENG, TEAM_ELSEWHERE]
    assert "shared" not in _listed(org, CAROL, _viewer(CAROL, teams=(TEAM_OPS,)))


def test_a_skill_is_shared_with_at_most_mindshubs_number_of_people(org):
    _create(org, ALICE, "shared")
    people = [str(uuid4()) for _ in range(MAX_PEOPLE_PER_RULE + 1)]
    _refused(
        lambda: _share(org, ALICE, "shared", allowed_user_ids=people),
        400,
        f"A skill can be shared with at most {MAX_PEOPLE_PER_RULE} people.",
    )
    assert MAX_PEOPLE_PER_RULE == 100


# ── always on ────────────────────────────────────────────────────────────────


ALWAYS_ON_UNSHARED = "Only a skill shared with everyone or with a team can be always on."
ALWAYS_ON_ORG = sharing_ep.ALWAYS_ON_ORG_REFUSAL


def _stored_always_on(org, slug: str) -> bool:
    return _row(org, slug).always_on


def test_org_and_team_skills_are_on_demand_by_default(org):
    _legacy_skill(org.as_(ALICE).scope, "house-style")
    _create(org, ALICE, "team-skill")
    out = _share(org, ALICE, "team-skill", allowed_team_ids=[TEAM_ENG])

    assert out["access"]["alwaysOn"] is False
    listed = _listed(org, BOB, _viewer(BOB, teams=(TEAM_ENG,)))
    assert listed["house-style"]["access"]["alwaysOn"] is False
    assert listed["team-skill"]["access"]["alwaysOn"] is False


def test_always_on_needs_an_org_or_team_share(org):
    _create(org, ALICE, "private")
    _refused(lambda: _share(org, ALICE, "private", always_on=True), 400, ALWAYS_ON_UNSHARED)
    _refused(lambda: _share(org, ALICE, "private", allowed_user_ids=[BOB], always_on=True), 400, ALWAYS_ON_UNSHARED)
    # Shared with a team in the same request is enough.
    out = _share(org, ALICE, "private", allowed_team_ids=[TEAM_ENG], always_on=True)
    assert (out["access"]["alwaysOn"], _stored_always_on(org, "private")) == (True, True)


def test_a_skill_shared_with_everyone_takes_share_org_to_be_always_on(org):
    _legacy_skill(org.as_(ALICE).scope, "house-style")
    _create(org, ALICE, "rules")
    _share(org, ALICE, "rules", _viewer(ALICE, share_org=True), org_allowed=True)

    _refused(
        lambda: _share(org, ALICE, "rules", _viewer(ALICE, write_org=True), always_on=True), 403, ALWAYS_ON_ORG,
    )
    out = _share(org, BOB, "rules", _viewer(BOB, share_org=True), always_on=True)
    assert out["access"]["alwaysOn"] is True
    assert _listed(org, CAROL, _viewer(CAROL))["rules"]["access"]["alwaysOn"] is True
    _refused(lambda: _share(org, ALICE, "rules", always_on=False), 403, ALWAYS_ON_ORG)
    out = _share(org, ADMIN, "rules", _viewer(ADMIN, admin=True), admin=True, always_on=False)
    assert out["access"]["alwaysOn"] is False
    assert _stored_always_on(org, "rules") is False
    # A skill from before sharing is shared with everyone, so it can be made always on too.
    out = _share(org, BOB, "house-style", _viewer(BOB, share_org=True), always_on=True)
    assert (out["access"]["orgAllowed"], out["access"]["alwaysOn"]) == (True, True)
    assert (_row(org, "house-style").org_allowed, _row(org, "house-style").always_on) == (True, True)


def test_a_team_skill_takes_edit_rights_to_be_always_on(org):
    _create(org, ALICE, "team-skill")
    _share(org, ALICE, "team-skill", allowed_team_ids=[TEAM_ENG], allowed_user_ids=[CAROL], roles=TEAM_EDITS)

    # Carol only reads it (shared with her by id).
    _refused(lambda: _share(org, CAROL, "team-skill", _viewer(CAROL), always_on=True), 403)
    out = _share(org, BOB, "team-skill", _viewer(BOB, teams=(TEAM_ENG,)), always_on=True)
    assert out["access"]["alwaysOn"] is True
    _refused(lambda: _share(org, CAROL, "team-skill", _viewer(CAROL), always_on=False), 403)
    out = _share(org, ADMIN, "team-skill", _viewer(ADMIN, admin=True), admin=True, always_on=False)
    assert out["access"]["alwaysOn"] is False
    out = _share(org, ALICE, "team-skill", _viewer(ALICE), always_on=True)
    assert out["access"]["alwaysOn"] is True


def test_unsharing_from_the_org_and_every_team_clears_always_on(org):
    _create(org, ALICE, "team-skill")
    _share(org, ALICE, "team-skill", allowed_team_ids=[TEAM_ENG], always_on=True)

    out = _share(org, ALICE, "team-skill", allowed_team_ids=[], allowed_user_ids=[BOB])
    assert out["access"]["alwaysOn"] is False
    assert _stored_always_on(org, "team-skill") is False
    out = _share(org, ALICE, "team-skill", allowed_team_ids=[TEAM_ENG])
    assert out["access"]["alwaysOn"] is False


def test_the_sharing_body_accepts_the_camel_case_spelling(org):
    _create(org, ALICE, "team-skill")
    body = SkillSharingRequest.model_validate({"allowedTeamIds": [TEAM_ENG], "alwaysOn": True, "orgAllowed": None})
    assert (body.allowed_team_ids, body.always_on) == ([TEAM_ENG], True)
    out = _await(sharing_ep.set_skill_sharing(
        "team-skill", body, org.as_(ALICE).scope, _principal(ALICE), _viewer(ALICE, teams=(TEAM_ENG,)),
    ))
    assert out["access"]["alwaysOn"] is True


def test_always_on_survives_edits_renames_and_toggles(org):
    _create(org, ALICE, "team-skill")
    _share(org, ALICE, "team-skill", allowed_team_ids=[TEAM_ENG], always_on=True)
    alice = _viewer(ALICE, teams=(TEAM_ENG,))

    _await(skills_ep.update_skill(
        "team-skill", SkillUpdateRequest(label="renamed", instructions="New body."),
        org.as_(ALICE).scope, _principal(ALICE), alice,
    ))
    _await(skills_ep.update_skill("renamed", SkillUpdateRequest(enabled=False), org.as_(ALICE).scope, _principal(ALICE), alice))
    out = _await(skills_ep.update_skill(
        "renamed", SkillUpdateRequest(enabled=True), org.as_(ALICE).scope, _principal(ALICE), alice,
    ))
    assert out["access"]["alwaysOn"] is True
    assert _stored_always_on(org, "renamed") is True
    out = _share(org, ALICE, "renamed", allowed_user_ids=[CAROL])
    assert out["access"]["alwaysOn"] is True


# ── turns ────────────────────────────────────────────────────────────────────


def _turn_fixture(org):
    """Skills of every kind, as Bob (team eng) meets them."""
    alice = org.as_(ALICE).scope
    _legacy_skill(alice, "zeta-legacy", "Zeta body.")
    # An always_on key an agent wrote into SKILL.md means nothing.
    _legacy_skill(alice, "omega-legacy-claims", "Omega body.", always_on="true")
    _create(org, ALICE, "alpha-org")
    _share(org, ALICE, "alpha-org", _viewer(ALICE, share_org=True), org_allowed=True, always_on=True)
    _create(org, ALICE, "beta-team")
    _share(org, ALICE, "beta-team", allowed_team_ids=[TEAM_ENG], always_on=True)
    _create(org, ALICE, "delta-org")
    _share(org, ALICE, "delta-org", _viewer(ALICE, share_org=True), org_allowed=True)
    _create(org, ALICE, "eta-team")
    _share(org, ALICE, "eta-team", allowed_team_ids=[TEAM_ENG])
    _create(org, ALICE, "gamma-person")
    _share(org, ALICE, "gamma-person", allowed_user_ids=[BOB])
    _create(org, BOB, "bob-own")
    _create(org, DAVE, "dave-private")
    _create(org, ALICE, "off-org")
    _share(org, ALICE, "off-org", _viewer(ALICE, share_org=True), org_allowed=True)
    _await(skills_ep.update_skill(
        "off-org", SkillUpdateRequest(enabled=False), org.as_(ALICE).scope, _principal(ALICE),
        _viewer(ALICE, write_org=True),
    ))
    _create(org, ALICE, "elsewhere-team")
    _share(org, ALICE, "elsewhere-team", allowed_team_ids=[TEAM_ENG])
    SkillService(alice).update_skill("elsewhere-team", projects=["other"])


def test_the_pod_gets_only_visible_skills_with_always_on_first(org):
    _turn_fixture(org)

    block = build_turn_skills(
        org.as_(BOB).scope, project_name="general", viewer=_viewer(BOB, teams=(TEAM_ENG,)), session=org.as_(BOB),
    )

    always_on = [slug for slug, entry in block.items() if entry.always_on]
    assert always_on == ["alpha-org", "beta-team"]
    assert list(block)[:2] == always_on
    assert {"gamma-person", "bob-own", "zeta-legacy", "omega-legacy-claims", "delta-org", "eta-team"} <= set(block)
    assert not any(block[slug].always_on for slug in ("zeta-legacy", "omega-legacy-claims", "delta-org"))
    assert not {"dave-private", "off-org", "elsewhere-team"} & set(block)
    assert not any(block[slug].always_on for slug in BUILTIN_SKILL_SLUGS if slug in block)
    assert block["alpha-org"].files["SKILL.md"].startswith("---\n")
    # Without the rows (no session) every skill is nobody's but a built-in.
    blind = build_turn_skills(org.as_(BOB).scope, project_name="general", viewer=_viewer(BOB, teams=(TEAM_ENG,)))
    assert set(blind) <= set(BUILTIN_SKILL_SLUGS)


def test_a_turn_without_a_viewer_gets_only_skills_shared_with_everyone_always_on(org):
    """No caller credential (a scheduled or channel turn): the fail-closed
    viewer's set, so only skills shared with everyone apply always on, and no team-only
    skill is there to recall."""
    _turn_fixture(org)

    block = build_turn_skills(org.as_(BOB).scope, project_name="general", viewer=None, session=org.as_(BOB))
    assert [slug for slug, entry in block.items() if entry.always_on] == ["alpha-org"]
    assert not {"beta-team", "eta-team", "dave-private"} & set(block)
    assert {"alpha-org", "delta-org", "gamma-person", "bob-own"} <= set(block)


def test_a_turn_has_always_on_skills_exactly_when_its_block_flags_one(org, monkeypatch):
    """has_always_on_skills answers what build_turn_skills's block would
    say, for the same caller and project, and reads no SKILL.md while no row
    is always on."""
    _create(org, ALICE, "beta-team")
    _share(org, ALICE, "beta-team", allowed_team_ids=[TEAM_ENG])
    _create(org, ALICE, "gamma-person")
    _share(org, ALICE, "gamma-person", allowed_user_ids=[CAROL])

    def has_them(user: str, viewer: SkillViewer | None, project: str = "general") -> bool:
        return has_always_on_skills(org.as_(user).scope, project_name=project, viewer=viewer, session=org.as_(user))

    def answers(user: str, viewer: SkillViewer | None, project: str = "general") -> tuple[bool, bool]:
        block = build_turn_skills(org.as_(user).scope, project_name=project, viewer=viewer, session=org.as_(user))
        return has_them(user, viewer, project), any(entry.always_on for entry in block.values())

    # On demand everywhere: nothing is always on, and no SKILL.md is read.
    with monkeypatch.context() as patched:
        patched.setattr(skills_module, "_skill_from_dir", _refuse_to_parse)
        assert has_them(BOB, _viewer(BOB, teams=(TEAM_ENG,))) is False
    assert answers(BOB, _viewer(BOB, teams=(TEAM_ENG,))) == (False, False)

    _share(org, ALICE, "beta-team", always_on=True)
    assert answers(BOB, _viewer(BOB, teams=(TEAM_ENG,))) == (True, True)
    # Outside the team, or with the teams unknown, the team skill is not there.
    assert answers(CAROL, _viewer(CAROL)) == (False, False)
    assert answers(BOB, None) == (False, False)
    # A skill scoped to another project applies only there.
    SkillService(org.as_(ALICE).scope).update_skill("beta-team", projects=["other"])
    assert answers(BOB, _viewer(BOB, teams=(TEAM_ENG,))) == (False, False)
    assert answers(BOB, _viewer(BOB, teams=(TEAM_ENG,)), "other") == (True, True)


def _refuse_to_parse(*_args, **_kwargs):
    raise AssertionError("must not parse a SKILL.md")


def _turn_start(
    org, user: str, viewer: SkillViewer, question: str, *,
    session: ScopedSession | None = None, conversation: str | None = None, read_history: bool = True,
):
    """The request's first unit, and the always-on read after it, as handle()
    runs them for ``user``, with the viewer handle() resolved before them."""
    from cowork.handlers.responses import ResponsesHandler
    from cowork.schemas.responses import ResponsesRequest

    handler = ResponsesHandler(principal=_principal(user))
    handler.harness_name = "anton"
    handler._skill_viewer = viewer
    start = handler._read_turn_start(
        session or org.as_(user),
        request=ResponsesRequest(input=question, conversation=conversation),
        has_disabled_connections=False,
    )
    if start.always_on_unread:
        # handle()'s next step: the SKILL.md read, in a unit of its own.
        start = asyncio.run(handler._settle_always_on(start, read_history=read_history))
    return handler, start


def test_a_plain_question_goes_to_the_agent_when_an_always_on_skill_reaches_the_caller(org, monkeypatch):
    """The routing gate answers some plain questions itself, without the
    agent, and its answer would not follow an always-on skill. So a turn an
    always-on skill reaches goes to the agent with no gate call, though its
    history is still read; a caller it does not reach still meets the gate."""
    import cowork.handlers.responses as responses
    from cowork.handlers.response_routing import DELEGATED_AGENTIC, RouteDecision

    _create(org, ALICE, "house-style")
    _share(org, ALICE, "house-style", _viewer(ALICE, share_org=True), org_allowed=True, always_on=True)
    _create(org, ALICE, "team-rules")
    _share(org, ALICE, "team-rules", allowed_team_ids=[TEAM_ENG], always_on=True)
    gate_calls: list[dict] = []

    async def gate(**kwargs):
        gate_calls.append(kwargs)
        return RouteDecision(route=DELEGATED_AGENTIC, reason="router_declined_direct_response")

    monkeypatch.setattr(responses, "decide_route", gate)

    # ZDR off, as the next test has it: an org whose ZDR read is unknown counts as on, and that answer can be left
    # over from another test on the same worker.
    async def zdr_off(_self, *_args, **_kwargs):
        return False

    monkeypatch.setattr(responses.ResponsesHandler, "zdr_on", zdr_off)

    async def no_binding():
        return None, None

    async def route(handler, start):
        handler._router_binding = no_binding
        return await handler._route_request(
            conversation_id=start.conversation_id,
            harness_input=start.harness_input,
            gate_rows=start.gate_rows,
            has_attachments=False,
            has_disabled_connections=False,
            has_always_on_skills=start.always_on_skills,
        )

    bob = _viewer(BOB, teams=(TEAM_ENG,))
    _handler, earlier = _turn_start(org, BOB, bob, "Summarize last week")
    session = org.as_(BOB)
    session.add(Message(conversation_id=earlier.conversation_id, role="user", content="Summarize last week", seq=1))
    session.add(Message(conversation_id=earlier.conversation_id, role="assistant", content="Sales rose 4%.", seq=2))
    session.commit()
    handler, start = _turn_start(org, BOB, bob, "What is 12 times 7?", conversation=str(earlier.conversation_id))
    decision, turn_llm = asyncio.run(route(handler, start))
    assert start.always_on_skills is True
    assert [row.content for row in start.gate_rows] == ["Summarize last week", "Sales rose 4%."]
    assert (decision.route, decision.reason, turn_llm) == (DELEGATED_AGENTIC, "always_on_skills", None)
    assert gate_calls == []
    # A turn that shows no first take has no use for the history.
    _handler, unread = _turn_start(
        org, BOB, bob, "What is 12 times 7?", conversation=str(earlier.conversation_id), read_history=False,
    )
    assert (unread.always_on_skills, unread.gate_rows) == (True, [])

    # Only the team skill is always on now; Carol is in no team, so it doesn't reach her.
    _share(org, ALICE, "house-style", _viewer(ALICE, share_org=True), always_on=False)
    handler, start = _turn_start(org, CAROL, _viewer(CAROL), "What is 12 times 7?")
    decision, _turn_llm = asyncio.run(route(handler, start))
    assert start.always_on_skills is False
    assert decision.reason == "router_declined_direct_response"
    assert len(gate_calls) == 1


def test_handle_sends_a_plain_question_to_the_agent_without_the_gate(org, monkeypatch):
    """The request's own path: handle() reads the caller's teams from
    MindsHub, its first unit finds the team's always-on skill in the
    conversation's project, and the plain question goes to the agent with no
    gate call, after the key is minted and the first take started. Scoped to
    another project, the skill doesn't reach the turn, and the gate answers it."""
    import cowork.handlers.responses as responses
    from cowork.handlers.response_routing import DELEGATED_AGENTIC, DIRECT_CONTEXT, RouteDecision
    from cowork.handlers.responses import ResponsesHandler
    from cowork.schemas.responses import ResponsesRequest

    _create(org, ALICE, "team-rules")
    _share(org, ALICE, "team-rules", allowed_team_ids=[TEAM_ENG], always_on=True)
    SkillService(org.as_(ALICE).scope).update_skill("team-rules", projects=["general"])
    mindshub_sharing_answers(monkeypatch, teams=(TEAM_ENG,))
    calls: list[str] = []
    routes: list[tuple[str, str]] = []

    class _StopHere(Exception):
        pass

    async def allowed(_scope, _permission):
        return None

    async def no_secrets(_scope):
        return None

    async def unit(work, *, scope):
        return work(org.as_(BOB))

    async def gate(**_kwargs):
        calls.append("gate")
        return RouteDecision(route=DIRECT_CONTEXT, reason="direct", text="12 times 7 is 84.")

    def first_take(*_args, **_kwargs):
        calls.append("first_take")

    monkeypatch.setattr(responses, "require_product_permission", allowed)
    monkeypatch.setattr(responses, "register_vault_secrets", no_secrets)
    monkeypatch.setattr(responses, "run_db", unit)
    monkeypatch.setattr(responses, "decide_route", gate)
    monkeypatch.setattr(responses, "_start_first_take", first_take)
    # The LLM gate, whatever the org's provider: this test is about the skill,
    # not which gate decides.
    async def llm_gate(_self, _turn_llm):
        return None, None

    monkeypatch.setattr(ResponsesHandler, "_turn_gate", llm_gate)

    async def zdr_off(_self, *_args, **_kwargs):
        return False

    monkeypatch.setattr(ResponsesHandler, "zdr_on", zdr_off)

    def ask() -> None:
        handler = ResponsesHandler(principal=_principal(BOB), mindshub_bearer=MEMBER_BEARER)
        routed = handler._route_request

        async def mint():
            calls.append("mint")
            return None, None

        async def route(**kwargs):
            decision, turn_llm = await routed(**kwargs)
            routes.append((decision.route, decision.reason))
            return decision, turn_llm

        def to_the_agent():
            raise _StopHere

        async def answered(**_kwargs):
            raise _StopHere

        handler._router_binding = mint
        handler._route_request = route
        handler._get_harness = to_the_agent
        handler._handle_direct_response = answered
        with pytest.raises(_StopHere):
            asyncio.run(handler.handle(ResponsesRequest(input="What is 12 times 7?", stream=True)))

    ask()
    assert routes == [(DELEGATED_AGENTIC, "always_on_skills")]
    assert calls == ["mint", "first_take"]
    calls.clear()

    SkillService(org.as_(ALICE).scope).update_skill("team-rules", projects=["other"])
    ask()
    assert routes[-1] == (DIRECT_CONTEXT, "direct")
    assert calls == ["mint", "first_take", "gate"]


def test_a_failed_always_on_read_sends_the_turn_to_the_agent(org, monkeypatch, caplog):
    """Like a failed history read, a failed always-on read rolls back and
    sends the turn to the agent as a fallback (router_unavailable): the gate
    never answers past a skill it could not check, and the route names no
    always-on skill the read never found."""
    import cowork.handlers.responses as responses
    from cowork.handlers.response_routing import DELEGATED_AGENTIC

    def broken(*_args, **_kwargs):
        raise RuntimeError("store unreadable")

    # The database half, which the turn start's own unit reads.
    monkeypatch.setattr(responses, "has_always_on_rows", broken)
    session = org.as_(BOB)
    rollbacks: list[bool] = []
    rollback = session.rollback

    def counted_rollback() -> None:
        rollbacks.append(True)
        rollback()

    monkeypatch.setattr(session, "rollback", counted_rollback)
    with caplog.at_level(logging.ERROR, logger=responses.logger.name):
        handler, start = _turn_start(
            org, BOB, _viewer(BOB, teams=(TEAM_ENG,)), "What is 12 times 7?", session=session,
        )
    decision, turn_llm = asyncio.run(handler._route_request(
        conversation_id=start.conversation_id,
        harness_input=start.harness_input,
        gate_rows=start.gate_rows,
        has_attachments=False,
        has_disabled_connections=False,
        has_always_on_skills=start.always_on_skills,
    ))

    assert (start.always_on_skills, start.gate_rows) == (False, None)
    assert rollbacks == [True]
    assert (decision.route, decision.reason, decision.fallback, turn_llm) == (
        DELEGATED_AGENTIC, "router_unavailable", True, None,
    )
    failures = [
        record for record in caplog.records
        if record.name == responses.logger.name and record.levelno == logging.ERROR
    ]
    assert [record.getMessage() for record in failures] == [
        "[responses] could not read the turn's always-on skills; delegating"
    ]


def test_a_full_pool_during_the_always_on_read_refuses_the_request(org, monkeypatch):
    """No connection freeing in time is the request's 503 (server_busy), as
    for the history read, not a delegation: the agent would meet the same
    full pool."""
    import cowork.handlers.responses as responses

    def pool_full(*_args, **_kwargs):
        raise PoolTimeoutError("pool full")

    monkeypatch.setattr(responses, "has_always_on_rows", pool_full)
    with pytest.raises(PoolTimeoutError):
        _turn_start(org, BOB, _viewer(BOB, teams=(TEAM_ENG,)), "What is 12 times 7?")


def test_the_request_sheds_on_demand_skills_before_always_on_ones(monkeypatch):
    from cowork.turnqueue import producer

    monkeypatch.setattr(producer, "_MAX_REQUEST_BYTES", 2000)
    monkeypatch.setattr(producer, "_REQUEST_BYTES_MARGIN", 0)
    params = {
        "input": "hi",
        "skills": {
            "rule": {"files": {"SKILL.md": "---\nname: rule\n---\nshort"}, "always_on": True},
            "big": {"files": {"SKILL.md": "b" * 3000}},
        },
    }
    fitted = _fit_request(params, "conv")
    assert list(fitted["skills"]) == ["rule"]

    # Not even the always-on ones fit: the block stays, empty, so the pod
    # recalls nothing rather than fall back to a mounted skills tree.
    params = {"input": "hi", "skills": {"rule": {"files": {"SKILL.md": "r" * 3000}, "always_on": True}}}
    assert _fit_request(params, "conv")["skills"] == {}


def test_the_request_keeps_a_skill_a_host_tool_waits_for(monkeypatch):
    """Shedding the skill a host tool unlocks with would leave that tool locked
    for the whole turn, so it stays while the other on-demand skills go."""
    from cowork.turnqueue import producer

    monkeypatch.setattr(producer, "_MAX_REQUEST_BYTES", 2000)
    monkeypatch.setattr(producer, "_REQUEST_BYTES_MARGIN", 0)
    params = {
        "input": "hi",
        "host_tools": [{"name": "edit_doc", "unlock_skill": "doc-tools"}, {"name": "list_docs"}],
        "skills": {
            "doc-tools": {"files": {"SKILL.md": "d" * 1000}},
            "big": {"files": {"SKILL.md": "b" * 3000}},
        },
    }
    assert list(_fit_request(params, "conv")["skills"]) == ["doc-tools"]


def test_the_request_sheds_on_demand_skills_one_at_a_time_before_project_memory(monkeypatch):
    """The lowest ranked on-demand skill (the block's last) goes first, then
    the next, and only once none is left does project memory go; the
    always-on skills go last. The caller's block is left as it was."""
    from cowork.turnqueue import producer
    from cowork.turnqueue.producer import _request_wire_size

    monkeypatch.setattr(producer, "_REQUEST_BYTES_MARGIN", 0)
    memory = {"project": {"rules": "m" * 200}}
    skills = {
        "rule": {"files": {"SKILL.md": "r" * 100}, "always_on": True},
        "alpha": {"files": {"SKILL.md": "a" * 300}},
        "beta": {"files": {"SKILL.md": "b" * 300}},
        "gamma": {"files": {"SKILL.md": "c" * 300}},
    }

    def fit(budget: int) -> dict:
        monkeypatch.setattr(producer, "_MAX_REQUEST_BYTES", budget)
        return _fit_request({"input": "hi", "memory": memory, "skills": skills}, "conv")

    def size(*kept: str, with_memory: bool = True) -> int:
        params = {"input": "hi", "skills": {slug: skills[slug] for slug in kept}}
        return _request_wire_size({**params, "memory": memory} if with_memory else params)

    # Exactly room for all but gamma: gamma alone goes, and the memory stays.
    fitted = fit(size("rule", "alpha", "beta"))
    assert (list(fitted["skills"]), fitted["memory"]) == (["rule", "alpha", "beta"], memory)
    assert list(skills) == ["rule", "alpha", "beta", "gamma"]
    fitted = fit(size("rule", "alpha"))
    assert (list(fitted["skills"]), fitted["memory"]) == (["rule", "alpha"], memory)
    # Room for no on-demand skill: they all go, and the memory still stays.
    fitted = fit(size("rule"))
    assert (list(fitted["skills"]), fitted["memory"]) == (["rule"], memory)
    # One byte less: the memory goes too, and the always-on skill stays.
    fitted = fit(size("rule") - 1)
    assert ("memory" in fitted, list(fitted["skills"])) == (False, ["rule"])
    assert _request_wire_size(fitted) == size("rule", with_memory=False)


def test_the_shed_and_drop_warnings_carry_their_values_as_fields(monkeypatch, caplog):
    """The JSON log keeps a line's message template and drops its % values,
    so the shed and drop warnings say which turn and how much in fields: the
    conversation, how many skills went, and the request's size against its
    cap."""
    from cowork.turnqueue import producer

    monkeypatch.setattr(producer, "_MAX_REQUEST_BYTES", 2000)
    monkeypatch.setattr(producer, "_REQUEST_BYTES_MARGIN", 0)
    params = {
        "input": "hi",
        "memory": {"project": {"rules": "m" * 3000}},
        "skills": {"big": {"files": {"SKILL.md": "b" * 3000}}, "bigger": {"files": {"SKILL.md": "c" * 3000}}},
    }
    with caplog.at_level(logging.WARNING, logger="cowork.turnqueue.producer"):
        _fit_request(params, "conv-7")
    warned = {
        r.event: r for r in caplog.records
        if r.name == "cowork.turnqueue.producer" and r.levelno == logging.WARNING and hasattr(r, "event")
    }
    shed, dropped = warned["turn_skills_shed"], warned["turn_memory_dropped"]
    assert (shed.conversation_id, shed.count, shed.cap_bytes, shed.args) == ("conv-7", 2, 2000, ())
    assert shed.request_bytes > shed.cap_bytes
    assert (dropped.conversation_id, dropped.cap_bytes, dropped.args) == ("conv-7", 2000, ())
    # The deployments' JSON log keeps each of those fields.
    from cowork.common.structured_logging import make_formatter

    line = json.loads(make_formatter().format(shed))
    assert {k: line.get(k) for k in ("event", "conversation_id", "count", "request_bytes", "cap_bytes")} == {
        "event": "turn_skills_shed", "conversation_id": "conv-7", "count": 2,
        "request_bytes": shed.request_bytes, "cap_bytes": 2000,
    }


def test_the_producer_sends_the_skills_block(monkeypatch):
    """stream_remote_replies always puts ``skills`` on the job, ``{}`` when
    the caller sees nothing or no block was built."""
    from cowork.turnqueue import producer

    captured: list[dict] = []

    def capture(params, conversation_id):
        captured.append(params)
        raise RuntimeError("stop here")

    monkeypatch.setattr(producer, "_fit_request", capture)

    async def run(skills):
        async def noop(*a, **k):
            return None

        monkeypatch.setattr(producer, "require_product_permission", noop)

        async def has(*a, **k):
            return True

        monkeypatch.setattr(producer.product_permissions, "has_product_permission", has)

        class _Redis:
            async def delete(self, *a):
                return 0

        monkeypatch.setattr(producer, "get_redis", lambda: _Redis())

        async def oauth(**kwargs):
            return None

        async def datasource(**kwargs):
            return None

        monkeypatch.setattr(producer, "_mint_oauth_block", oauth)
        monkeypatch.setattr(producer, "_mint_datasource_block", datasource)
        gen = producer.stream_remote_replies(
            memory_writable=True,
            conversation_id="c", org_id=ORG_ID, user_id=BOB, input_text="hi", model="m",
            llm=producer.TurnLlm(block={"api_key": "k"}, turn_key_id=None, ttl_seconds=1200), skills=skills,
        )
        with pytest.raises(RuntimeError):
            await gen.__anext__()

    block = {
        "rule": TurnSkillEntry(files={"SKILL.md": "---\nname: rule\n---\nx"}, always_on=True),
        "notes": TurnSkillEntry(files={"SKILL.md": "---\nname: notes\n---\ny"}),
    }
    asyncio.run(run(block))
    asyncio.run(run({}))
    asyncio.run(run(None))
    # The wire the pod reads: always_on only on an always-on skill.
    assert captured[0]["skills"] == {
        "rule": {"files": {"SKILL.md": "---\nname: rule\n---\nx"}, "always_on": True},
        "notes": {"files": {"SKILL.md": "---\nname: notes\n---\ny"}},
    }
    assert captured[1]["skills"] == {}
    assert captured[2]["skills"] == {}


def test_a_turn_skill_entry_is_frozen():
    """The producer serializes the entries build_turn_skills made, so no field
    of one can be reassigned on the way, as in the pod's own model."""
    from pydantic import ValidationError

    entry = TurnSkillEntry(files={"SKILL.md": "x"})
    with pytest.raises(ValidationError):
        entry.always_on = True
    with pytest.raises(ValidationError):
        entry.files = {}
    assert entry == TurnSkillEntry(files={"SKILL.md": "x"})


# ── desktop and local deployments ────────────────────────────────────────────


def test_local_deployments_are_unchanged(monkeypatch, tmp_path):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_SKILLS_DIR", str(tmp_path / "skills"))
    monkeypatch.delenv("COWORK_MANAGED_DIR", raising=False)
    get_app_settings.cache_clear()
    try:
        service = SkillService(LOCAL_SCOPE)
        service.create_skill("desk", "Desk body.")
        assert SkillService(LOCAL_SCOPE).get_skill("desk").created_by is None
        assert build_turn_skills(LOCAL_SCOPE, project_name="general") == {
            "desk": TurnSkillEntry(files={"SKILL.md": (service.root / "desk" / "SKILL.md").read_text()})
        }
        # Nothing to ask outside MindsHub mode, so nothing is unknown.
        assert asyncio.run(sharing_ep.skill_sharing_capabilities(None)) == {
            "enabled": False, "canShareSkillsOrg": False, "canWriteSkillsOrg": False,
            "canShareArtifactsOrg": False, "permissionsKnown": True, "teamsKnown": True,
        }
    finally:
        get_app_settings.cache_clear()


def test_sharing_capabilities_report_the_viewer():
    assert asyncio.run(sharing_ep.skill_sharing_capabilities(_viewer(BOB, share_org=True))) == {
        "enabled": True, "canShareSkillsOrg": True, "canWriteSkillsOrg": False,
        "canShareArtifactsOrg": False, "permissionsKnown": True, "teamsKnown": True,
    }
    admin = asyncio.run(sharing_ep.skill_sharing_capabilities(_viewer(ADMIN, admin=True)))
    assert (admin["canShareSkillsOrg"], admin["canWriteSkillsOrg"], admin["canShareArtifactsOrg"]) == (
        True, True, True,
    )
    artifacts_only = asyncio.run(sharing_ep.skill_sharing_capabilities(_viewer(BOB, share_artifacts_org=True)))
    assert (artifacts_only["canShareSkillsOrg"], artifacts_only["canShareArtifactsOrg"]) == (False, True)


def test_sharing_capabilities_say_when_mindshub_could_not_be_asked(monkeypatch):
    """A false capability while MindsHub couldn't be asked is "couldn't
    ask", not "may not": the answer says which, so the app shows "Couldn't
    reach MindsHub" instead of a permission lock."""
    mindshub_sharing_answers(monkeypatch, teams=None, permissions=None)
    scope = TenantScope(org_mode=True, org_id=ORG_ID, user_id=BOB)
    viewer = asyncio.run(resolve_skill_viewer(scope=scope, principal=_principal(BOB), bearer_token=MEMBER_BEARER))
    answer = asyncio.run(sharing_ep.skill_sharing_capabilities(viewer))
    assert (answer["enabled"], answer["canShareSkillsOrg"], answer["permissionsKnown"], answer["teamsKnown"]) == (
        True, False, False, False,
    )
    mindshub_sharing_answers(monkeypatch, permissions=("skills.share_org",))
    viewer = asyncio.run(resolve_skill_viewer(scope=scope, principal=_principal(BOB), bearer_token=MEMBER_BEARER))
    answer = asyncio.run(sharing_ep.skill_sharing_capabilities(viewer))
    assert (answer["canShareSkillsOrg"], answer["permissionsKnown"], answer["teamsKnown"]) == (True, True, True)
    mindshub_teams.reset_caches_for_tests()


# ── people must be in the org ────────────────────────────────────────────────


def test_sharing_with_people_all_in_the_org_asks_mindshub_once(org):
    _create(org, ALICE, "shared")
    calls: list = []
    out = _share(org, ALICE, "shared", members=_members(calls=calls), allowed_user_ids=[BOB, CAROL.upper()])
    assert out["access"]["allowedUserIds"] == [BOB, CAROL]
    assert calls == [[BOB, CAROL]]


def test_sharing_with_someone_outside_the_org_is_refused_naming_them(org):
    _create(org, ALICE, "shared")
    _refused(
        lambda: _share(org, ALICE, "shared", allowed_user_ids=[BOB, EVE, MAL]),
        400,
        f"Skills can only be shared with people in your organization: {EVE}, {MAL}",
    )
    assert _row(org, "shared").allowed_user_ids == []


def test_sharing_with_people_while_mindshub_is_unreachable_is_a_503(org):
    _create(org, ALICE, "shared")

    async def unreachable(asked):
        return None

    _refused(lambda: _share(org, ALICE, "shared", members=unreachable, allowed_user_ids=[BOB]), 503)


def test_people_already_shared_with_are_not_asked_about_again(org):
    _create(org, ALICE, "shared")
    _share(org, ALICE, "shared", allowed_user_ids=[BOB])

    calls: list = []

    async def unreachable(asked):
        calls.append(list(asked))
        return None

    # Keeping bob, adding a team, and the sharer's own id: nothing to ask.
    out = _share(
        org, ALICE, "shared", members=unreachable, allowed_team_ids=[TEAM_ENG], allowed_user_ids=[BOB, ALICE],
    )
    assert out["access"]["allowedTeamIds"] == [TEAM_ENG]
    assert calls == []
    asked: list = []
    _share(org, ALICE, "shared", members=_members(calls=asked), allowed_user_ids=[BOB, CAROL])
    assert asked == [[CAROL]]


def test_an_id_added_without_the_check_is_a_conflict(org):
    """The route re-checks under the skill's lock: an id the dependency didn't
    confirm (the skill changed in between) isn't written."""
    _create(org, ALICE, "shared")
    _refused(
        lambda: _await(sharing_ep.set_skill_sharing(
            "shared", SkillSharingRequest(allowed_user_ids=[BOB]), org.as_(ALICE).scope, _principal(ALICE),
            _viewer(ALICE), frozenset(),
        )),
        409,
    )


def test_the_stored_rule_read_lets_a_database_failure_through(org, monkeypatch):
    """The check before PUT /sharing takes its lock reads the stored rule to
    ask MindsHub only about people it adds. None only for a skill the caller
    can't see or whose name is refused; a database failure raises rather
    than reading as "no stored rule", which would ask about every person
    kept and answer 503 for an edit that adds nobody."""
    from sqlalchemy.exc import OperationalError

    _create(org, ALICE, "shared")
    viewer = _viewer(ALICE)
    assert asyncio.run(sharing_ep.stored_sharing_rule("shared", org.as_(ALICE).scope, viewer)) == SkillAccessRule(
        owner_user_id=ALICE,
    )
    assert asyncio.run(sharing_ep.stored_sharing_rule("missing", org.as_(ALICE).scope, viewer)) is None
    assert asyncio.run(sharing_ep.stored_sharing_rule("Not A Slug", org.as_(ALICE).scope, viewer)) is None

    def database_down(self, skill, *, packaged=None):
        raise OperationalError("SELECT", {}, Exception("database is down"))

    monkeypatch.setattr(SkillService, "access_rule", database_down)
    with pytest.raises(OperationalError):
        asyncio.run(sharing_ep.stored_sharing_rule("shared", org.as_(ALICE).scope, viewer))


def test_the_route_lookup_asks_mindshub_by_id(monkeypatch):
    calls: list[tuple[str, str]] = []

    async def mindshub_read(path, bearer):
        calls.append((path, bearer))
        return {"results": [{"id": BOB.upper(), "name": "Bob", "email": "bob@x.com"}]}

    monkeypatch.setattr(mindshub_people, "get_mindshub_reply", auth_replies(mindshub_read))
    lookup = asyncio.run(get_org_member_lookup(member_request()))
    assert asyncio.run(lookup([BOB, EVE])) == frozenset({BOB})
    # With the gateway's credential, never the client-set one.
    assert calls == [(f"/me/org-members/?ids={BOB}%2C{EVE}", MEMBER_BEARER)]


def test_the_org_membership_lookup_batches_and_fails_closed(monkeypatch):
    calls: list[str] = []

    async def mindshub_read(path, bearer):
        calls.append(path)
        return {"results": [{"id": BOB, "name": "Bob", "email": "bob@x.com"}, {"id": EVE}]}

    monkeypatch.setattr(mindshub_people, "get_mindshub_reply", auth_replies(mindshub_read))
    found = asyncio.run(mindshub_people.org_members_by_ids(bearer_token="t", ids=[BOB.upper(), CAROL]))
    # Only what was asked; an id MindsHub didn't return is not a member.
    assert [(m.id, m.name) for m in found] == [(BOB, "Bob")]
    assert calls == [f"/me/org-members/?ids={BOB}%2C{CAROL}"]

    calls.clear()
    asyncio.run(mindshub_people.org_members_by_ids(bearer_token="t", ids=[str(uuid4()) for _ in range(60)]))
    assert len(calls) == 2

    async def down(path, bearer):
        return None

    monkeypatch.setattr(mindshub_people, "get_mindshub_reply", auth_replies(down))
    assert asyncio.run(mindshub_people.org_members_by_ids(bearer_token="t", ids=[BOB])) is None
    assert asyncio.run(mindshub_people.org_members_by_ids(bearer_token="", ids=[BOB])) is None
    assert asyncio.run(mindshub_people.org_members_by_ids(bearer_token="t", ids=[])) == []


# ── hub people ───────────────────────────────────────────────────────────────


def test_mindshub_people_names_stored_ids(monkeypatch):
    calls: list[str] = []

    async def mindshub_read(path, bearer):
        assert bearer == MEMBER_BEARER
        calls.append(path)
        return {"results": [{"id": BOB, "name": "Bob B", "email": "bob@x.com"}]}

    monkeypatch.setattr(mindshub_people, "get_mindshub_reply", auth_replies(mindshub_read))
    scope = TenantScope(org_mode=True, org_id=ORG_ID, user_id=ALICE)
    view = asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), scope, ids=f"{BOB}, {EVE},"))
    assert view.model_dump(by_alias=True) == {
        "reachable": True, "people": [{"id": BOB, "name": "Bob B", "email": "bob@x.com"}], "truncated": False,
    }
    # Uncached.
    asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), scope, ids=BOB))
    assert calls == [f"/me/org-members/?ids={BOB}%2C{EVE}", f"/me/org-members/?ids={BOB}"]

    async def down(path, bearer):
        return None

    monkeypatch.setattr(mindshub_people, "get_mindshub_reply", auth_replies(down))
    view = asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), scope, ids=BOB))
    assert view.model_dump(by_alias=True) == {"reachable": False, "people": [], "truncated": False}
    view = asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), LOCAL_SCOPE, ids=BOB))
    assert view.model_dump(by_alias=True) == {"reachable": True, "people": [], "truncated": False}


def test_mindshub_people_asks_mindshub_for_the_directory_without_params(monkeypatch):
    calls: list[str] = []

    async def mindshub_read(path, bearer):
        calls.append(path)
        return {"results": [], "truncated": False}

    monkeypatch.setattr(mindshub_people, "get_mindshub_reply", auth_replies(mindshub_read))
    scope = TenantScope(org_mode=True, org_id=ORG_ID, user_id=ALICE)
    asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), scope))
    assert calls == ["/me/org-members/"]


def test_mindshub_people_reads_the_org_directory_fresh_every_time(monkeypatch):
    """The app is the directory's only reader and keeps its own copy, so this
    server keeps none: every read asks MindsHub, so a member who
    joined a minute ago is listed."""
    calls: list[tuple[str, str]] = []

    async def mindshub_read(path, bearer):
        calls.append((path, bearer))
        return {
            "results": [{"id": BOB, "name": "Bob B", "email": "bob@x.com"}, {"name": "no id"}],
            "truncated": True,
        }

    monkeypatch.setattr(mindshub_people, "get_mindshub_reply", auth_replies(mindshub_read))
    scope = TenantScope(org_mode=True, org_id=ORG_ID, user_id=ALICE)
    view = asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), scope))
    assert view.model_dump(by_alias=True) == {
        "reachable": True, "people": [{"id": BOB, "name": "Bob B", "email": "bob@x.com"}], "truncated": True,
    }
    assert calls == [("/me/org-members/", MEMBER_BEARER)]
    asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), scope))
    assert calls == [("/me/org-members/", MEMBER_BEARER)] * 2
    asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), scope, ids=BOB))
    assert calls[-1][0] == f"/me/org-members/?ids={BOB}"
    # Another caller asks with their own credential.
    other = TenantScope(org_mode=True, org_id=ORG_ID, user_id=BOB)
    asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(bearer="other"), other))
    assert calls[-1] == ("/me/org-members/", "other")


def test_mindshub_people_failure_is_unreachable_and_the_next_read_asks_again(monkeypatch):
    calls: list[str] = []
    answers = [None, {"results": [{"id": BOB}]}]

    async def mindshub_read(path, bearer):
        calls.append(path)
        return answers[min(len(calls), len(answers)) - 1]

    monkeypatch.setattr(mindshub_people, "get_mindshub_reply", auth_replies(mindshub_read))
    scope = TenantScope(org_mode=True, org_id=ORG_ID, user_id=ALICE)
    view = asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), scope))
    assert view.model_dump(by_alias=True) == {"reachable": False, "people": [], "truncated": False}
    view = asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), scope))
    assert len(calls) == 2
    # A plain list or no flag from MindsHub: not truncated.
    assert view.model_dump(by_alias=True) == {
        "reachable": True, "people": [{"id": BOB, "name": "", "email": ""}], "truncated": False,
    }


def test_mindshub_people_a_refusal_from_mindshub_is_a_refusal_never_unreachable(monkeypatch):
    """MindsHub answers 403 to someone who is not a current member of the
    active org, and 429 to a caller it is throttling: it was asked and said
    no, so the directory and a lookup answer that refusal, never the
    retryable "couldn't reach MindsHub". Only no answer at all, or a 5xx, is
    unreachable."""
    from cowork.services import mindshub_client

    seen: list[str] = []
    status_code = 403
    real_client = httpx.AsyncClient

    def client(**kwargs):
        def handle(request: httpx.Request) -> httpx.Response:
            seen.append(request.url.path)
            return httpx.Response(status_code, json={"detail": "Not a member of this organization."})

        return real_client(transport=httpx.MockTransport(handle), **kwargs)

    monkeypatch.setattr(mindshub_client.httpx, "AsyncClient", client)
    scope = TenantScope(org_mode=True, org_id=ORG_ID, user_id=ALICE)
    for status_code, answered, code in ((403, 403, "mindshub_refused"), (401, 403, "mindshub_refused"),
                                        (400, 400, "mindshub_refused"), (429, 429, "mindshub_throttled")):
        for query in ({}, {"ids": BOB}, {"emails": "bob@x.com"}):
            with pytest.raises(HTTPException) as refused:
                asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), scope, **query))
            assert (refused.value.status_code, refused.value.detail["code"]) == (answered, code)
    assert seen and all(path.endswith("/me/org-members/") for path in seen)

    status_code = 503
    view = asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), scope, ids=BOB))
    assert view.model_dump(by_alias=True) == {"reachable": False, "people": [], "truncated": False}


def test_mindshub_people_outside_mindshub_mode_is_empty_and_reachable(monkeypatch):
    async def mindshub_read(path, bearer):
        raise AssertionError("MindsHub was asked outside MindsHub mode")

    monkeypatch.setattr(mindshub_people, "get_mindshub_reply", auth_replies(mindshub_read))
    view = asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), LOCAL_SCOPE))
    assert view.model_dump(by_alias=True) == {"reachable": True, "people": [], "truncated": False}
    view = asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), LOCAL_SCOPE, emails="bob@x.com"))
    assert view.model_dump(by_alias=True) == {"reachable": True, "people": [], "truncated": False}


def test_mindshub_people_finds_a_member_past_the_directory_cap_by_address(monkeypatch):
    """The directory the app lists is capped, so a member past the cap isn't
    on it. The address someone types still names them, asked of the access
    service, so the app shares with that person by id rather than inviting
    the address as someone outside the org."""
    calls: list[tuple[str, str]] = []

    async def mindshub_read(path, bearer):
        calls.append((path, bearer))
        if path == "/me/org-members/":
            return {"results": [{"id": EVE, "name": "Eve", "email": "eve@x.com"}], "truncated": True}
        return {"results": [{"id": BOB, "name": "Bob B", "email": "bob@x.com"}]}

    monkeypatch.setattr(mindshub_people, "get_mindshub_reply", auth_replies(mindshub_read))
    scope = TenantScope(org_mode=True, org_id=ORG_ID, user_id=ALICE)
    listed = asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), scope))
    assert listed.truncated and "bob@x.com" not in {p.email for p in listed.people}

    view = asyncio.run(
        mindshub_people_ep.get_mindshub_people(member_request(), scope, emails=" Bob@X.com, nobody@y.com,")
    )
    assert view.model_dump(by_alias=True) == {
        "reachable": True, "people": [{"id": BOB, "name": "Bob B", "email": "bob@x.com"}], "truncated": False,
    }
    # With the gateway's credential, lowercased, and uncached.
    asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), scope, emails="bob@x.com"))
    assert calls[1:] == [
        ("/me/org-members/?emails=bob%40x.com%2Cnobody%40y.com", MEMBER_BEARER),
        ("/me/org-members/?emails=bob%40x.com", MEMBER_BEARER),
    ]

    async def down(path, bearer):
        return None

    monkeypatch.setattr(mindshub_people, "get_mindshub_reply", auth_replies(down))
    view = asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), scope, emails="bob@x.com"))
    assert view.model_dump(by_alias=True) == {"reachable": False, "people": [], "truncated": False}


def test_mindshub_people_refuses_ids_and_emails_together(monkeypatch):
    async def mindshub_read(path, bearer):
        raise AssertionError("MindsHub was asked")

    monkeypatch.setattr(mindshub_people, "get_mindshub_reply", auth_replies(mindshub_read))
    scope = TenantScope(org_mode=True, org_id=ORG_ID, user_id=ALICE)
    with pytest.raises(HTTPException) as refused:
        asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), scope, ids=BOB, emails="bob@x.com"))
    assert refused.value.status_code == 400


def test_the_org_member_lookup_by_address_batches_and_fails_closed(monkeypatch):
    calls: list[str] = []

    async def mindshub_read(path, bearer):
        calls.append(path)
        return {"results": [{"id": BOB, "name": "Bob", "email": "Bob@x.com"}, {"id": EVE, "email": "eve@x.com"}]}

    monkeypatch.setattr(mindshub_people, "get_mindshub_reply", auth_replies(mindshub_read))
    found = asyncio.run(mindshub_people.org_members_by_emails(bearer_token="t", emails=["nobody@x.com", "BOB@x.com"]))
    # Only what was asked; an address MindsHub didn't return is no member's.
    assert [(m.id, m.name) for m in found] == [(BOB, "Bob")]
    assert calls == ["/me/org-members/?emails=nobody%40x.com%2Cbob%40x.com"]

    calls.clear()
    asyncio.run(mindshub_people.org_members_by_emails(bearer_token="t", emails=[f"p{i}@x.com" for i in range(60)]))
    assert len(calls) == 2

    async def down(path, bearer):
        return None

    monkeypatch.setattr(mindshub_people, "get_mindshub_reply", auth_replies(down))
    assert asyncio.run(mindshub_people.org_members_by_emails(bearer_token="t", emails=["bob@x.com"])) is None
    assert asyncio.run(mindshub_people.org_members_by_emails(bearer_token="", emails=["bob@x.com"])) is None
    assert asyncio.run(mindshub_people.org_members_by_emails(bearer_token="t", emails=[])) == []


def _never_asked(path, bearer):
    raise AssertionError(f"MindsHub was asked {path}")


def _refusal_body(response) -> tuple[int, dict]:
    return response.status_code, json.loads(response.body)


def test_mindshub_people_refuses_a_malformed_address_naming_it_before_asking_mindshub(monkeypatch):
    """MindsHub refuses a whole lookup for one address it doesn't take, which
    would leave every address in the batch at "couldn't check" however often
    the app asked again. Each address is checked first by MindsHub's own rule:
    one it wouldn't take answers 400 invalid_email naming every such address,
    and MindsHub is never asked."""
    monkeypatch.setattr(mindshub_people, "get_mindshub_reply", _never_asked)
    scope = TenantScope(org_mode=True, org_id=ORG_ID, user_id=ALICE)
    refused = asyncio.run(mindshub_people_ep.get_mindshub_people(
        member_request(), scope, emails="ann@acme.com, Jo@Acme.c, bob..smith@acme.com",
    ))
    assert _refusal_body(refused) == (400, {
        "code": "invalid_email", "detail": "Each entry must be an email address.",
        "emails": ["jo@acme.c", "bob..smith@acme.com"],
    })


def test_the_member_lookup_takes_an_address_exactly_when_mindshub_does():
    """is_email_address is MindsHub's rule, Django 6.0's validate_email,
    which MindsHub applies to each lowercased address. The expected answers
    are Django's own for these inputs: Django is MindsHub's dependency, not
    this server's, so they are copied here."""
    django_answers = {
        "ann@acme.com": True, "ann@acme.co.uk": True, "ann+tag@acme.io": True, "a@b.cd": True,
        "ann@localhost": True, "ann@[127.0.0.1]": True, "ann@[::1]": True, "ann@acme.xn--p1ai": True,
        "ann@bücher.de": True,
        "jo@acme.c": False, "bob..smith@acme.com": False, ".ann@acme.com": False, "ann.@acme.com": False,
        "ann@acme": False, "ann@-acme.com": False, "ann@acme-.com": False, "ann@acme..com": False,
        "ann@acme.c0m": False, "ann@[300.1.1.1]": False, '"ann smith"@acme.com': False,
        "ann smith@acme.com": False, "@acme.com": False, "ann@": False, "ann": False, "ann@acme.com.": False,
        # 320 characters, Django's bound, and one past it.
        "a" * 311 + "@acme.com": True, "a" * 312 + "@acme.com": False,
    }
    assert {address: mindshub_people.is_email_address(address) for address in django_answers} == django_answers


def test_mindshub_people_refuses_an_id_that_is_not_a_uuid_before_asking_mindshub(monkeypatch):
    """MindsHub keys people by UUID and refuses a whole lookup for one that
    isn't, so such an id answers 400 invalid_id naming it, and MindsHub is
    never asked. An id is asked in its canonical lowercase form."""
    monkeypatch.setattr(mindshub_people, "get_mindshub_reply", _never_asked)
    scope = TenantScope(org_mode=True, org_id=ORG_ID, user_id=ALICE)
    refused = asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), scope, ids=f"{BOB}, bob, 42"))
    assert _refusal_body(refused) == (
        400, {"code": "invalid_id", "detail": "Each id must be a UUID.", "ids": ["bob", "42"]},
    )

    asked: list[str] = []

    async def members(path, bearer):
        asked.append(path)
        return {"results": [{"id": BOB, "name": "Bob B", "email": "bob@x.com"}]}

    monkeypatch.setattr(mindshub_people, "get_mindshub_reply", auth_replies(members))
    view = asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), scope, ids=f"{BOB.upper()},{BOB}"))
    assert [p.id for p in view.people] == [BOB]
    assert asked == [f"/me/org-members/?ids={BOB}"]


def test_mindshub_people_refuses_more_than_four_lookups_worth_before_asking_mindshub(monkeypatch):
    """Each 50 values is one MindsHub lookup, asked in turn, so one request is
    bounded by count: more than 200 distinct ids or addresses answers 400 and
    asks MindsHub nothing. 200 are asked, in four lookups."""
    monkeypatch.setattr(mindshub_people, "get_mindshub_reply", _never_asked)
    scope = TenantScope(org_mode=True, org_id=ORG_ID, user_id=ALICE)
    ids = [str(uuid4()) for _ in range(mindshub_people_ep.MAX_IDS_PER_REQUEST + 1)]
    emails = [f"p{i}@x.com" for i in range(mindshub_people_ep.MAX_EMAILS_PER_REQUEST + 1)]
    for query in ({"ids": ",".join(ids)}, {"emails": ",".join(emails)}):
        with pytest.raises(HTTPException) as refused:
            asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), scope, **query))
        assert refused.value.status_code == 400

    asked: list[str] = []

    async def members(path, bearer):
        asked.append(path)
        return {"results": []}

    monkeypatch.setattr(mindshub_people, "get_mindshub_reply", auth_replies(members))
    asyncio.run(mindshub_people_ep.get_mindshub_people(member_request(), scope, emails=",".join(emails[:-1])))
    assert len(asked) == 4


# ── hub teams ────────────────────────────────────────────────────────────────


class _Clock:
    """A monotonic clock a test moves by hand."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


def _throttle_records(caplog, outcome: str) -> list:
    return [
        r for r in caplog.records
        if r.name == "cowork.services.mindshub_teams" and r.levelno == logging.WARNING
        and getattr(r, "event", None) == "mindshub_throttled" and r.outcome == outcome
    ]


def test_a_throttled_read_keeps_the_last_known_teams_and_permissions_for_a_while(monkeypatch, caplog):
    """MindsHub's 429 is its own state, never "unreachable": while it
    throttles the caller, the teams and permissions it last gave are served
    again and the throttle is logged, so team skills don't drop from turns.
    Only for _MAX_THROTTLED_AGE_S after MindsHub gave them, so a caller who
    keeps the throttle full can't keep a team or permission taken away;
    with no answer that recent, or none at all, they are unknown."""
    from cowork.services import mindshub_client
    from cowork.services.mindshub_client import MindsHubAnswer, MindsHubReply

    mindshub_teams.reset_caches_for_tests()
    clock = _Clock()
    monkeypatch.setattr(mindshub_client, "time", clock)
    throttled = {"on": False}
    asked: list[str] = []

    async def mindshub(path, bearer):
        asked.append(path)
        if throttled["on"]:
            return MindsHubReply(MindsHubAnswer.THROTTLED, status_code=429)
        if path == mindshub_teams.TEAMS_PATH:
            return MindsHubReply(MindsHubAnswer.OK, payload={"results": [{"id": TEAM_ENG}]}, status_code=200)
        return MindsHubReply(MindsHubAnswer.OK, payload={"permissions": ["skills.share_org"]}, status_code=200)

    monkeypatch.setattr(mindshub_teams, "get_mindshub_reply", mindshub)

    def read():
        return asyncio.run(mindshub_teams.fetch_teams_and_permissions(bearer_token="t", org_id=ORG_ID, user_id=BOB))

    # Throttled before MindsHub ever answered: nothing known to serve.
    throttled["on"] = True
    with caplog.at_level(logging.WARNING, logger="cowork.services.mindshub_teams"):
        teams, permissions = read()
    assert (teams.reachable, permissions.reachable) == (False, False)
    assert len(_throttle_records(caplog, "unknown")) == 2

    mindshub_teams.reset_caches_for_tests()
    throttled["on"] = False
    read()
    throttled["on"] = True
    caplog.clear()
    for elapsed in (61.0, 77.0, 93.0, 109.0):
        clock.now = 1000.0 + elapsed
        with caplog.at_level(logging.WARNING, logger="cowork.services.mindshub_teams"):
            teams, permissions = read()
        assert (teams.reachable, teams.team_ids, permissions.permissions) == (
            True, frozenset({TEAM_ENG}), frozenset({"skills.share_org"}),
        )
    assert len(_throttle_records(caplog, "served_last_known")) == 8
    # Asked again only once the throttled answer's short TTL passed.
    asked.clear()
    clock.now = 1000.0 + 110.0
    read()
    assert asked == []

    clock.now = 1000.0 + 125.0
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="cowork.services.mindshub_teams"):
        teams, permissions = read()
    assert (teams.reachable, permissions.reachable) == (False, False)
    assert len(_throttle_records(caplog, "unknown")) == 2
    mindshub_teams.reset_caches_for_tests()


def test_a_teams_read_mindshub_refuses_is_no_teams_not_unreachable(monkeypatch):
    """MindsHub's 403 is an answer: the caller is in no team and holds no
    permission it lists. Never "couldn't reach MindsHub", so a refusal that
    rests on it is a 403 or 400 naming the real cause, not a 503."""
    mindshub_teams.reset_caches_for_tests()
    monkeypatch.setattr(mindshub_teams, "get_mindshub_reply", mindshub_answers(403))
    teams, permissions = asyncio.run(
        mindshub_teams.fetch_teams_and_permissions(bearer_token="t", org_id=ORG_ID, user_id=BOB)
    )
    assert (teams.reachable, teams.team_ids, permissions.reachable, permissions.permissions) == (
        True, frozenset(), True, frozenset(),
    )
    monkeypatch.setattr(mindshub_teams, "get_mindshub_reply", mindshub_answers(503))
    mindshub_teams.reset_caches_for_tests()
    teams, permissions = asyncio.run(
        mindshub_teams.fetch_teams_and_permissions(bearer_token="t", org_id=ORG_ID, user_id=BOB)
    )
    assert (teams.reachable, permissions.reachable) == (False, False)
    mindshub_teams.reset_caches_for_tests()



def test_mindshub_teams_lists_the_callers_teams_and_caches_them(monkeypatch):
    mindshub_teams.reset_caches_for_tests()
    calls: list[str] = []

    async def mindshub_read(path, bearer):
        # With the gateway's credential, never the client-set one.
        assert bearer == MEMBER_BEARER
        calls.append(path)
        return {"results": [{"id": TEAM_ENG, "display_name": "Eng", "is_default": True}, {"display_name": "no id"}]}

    monkeypatch.setattr(mindshub_teams, "get_mindshub_reply", auth_replies(mindshub_read))
    scope = TenantScope(org_mode=True, org_id=ORG_ID, user_id=BOB)
    view = asyncio.run(mindshub_teams_ep.get_mindshub_teams(member_request(), scope))
    assert view.model_dump(by_alias=True) == {
        "reachable": True, "teams": [{"id": TEAM_ENG, "displayName": "Eng", "isDefault": True}],
    }
    asyncio.run(mindshub_teams_ep.get_mindshub_teams(member_request(), scope))
    assert calls == [mindshub_teams.TEAMS_PATH]
    mindshub_teams.reset_caches_for_tests()


def test_mindshub_teams_outside_mindshub_mode_is_empty_and_reachable(monkeypatch):
    """No organization, so no teams to share with, and no credential sent:
    on the desktop the Authorization is this server's own."""

    async def mindshub_read(path, bearer):
        raise AssertionError("MindsHub was asked outside MindsHub mode")

    monkeypatch.setattr(mindshub_teams, "get_mindshub_reply", auth_replies(mindshub_read))
    view = asyncio.run(mindshub_teams_ep.get_mindshub_teams(member_request(), LOCAL_SCOPE))
    assert view.model_dump(by_alias=True) == {"reachable": True, "teams": []}


def test_mindshub_teams_unreachable_lists_none(monkeypatch):
    mindshub_teams.reset_caches_for_tests()

    async def mindshub_read(path, bearer):
        return None

    monkeypatch.setattr(mindshub_teams, "get_mindshub_reply", auth_replies(mindshub_read))
    scope = TenantScope(org_mode=True, org_id=ORG_ID, user_id=BOB)
    view = asyncio.run(mindshub_teams_ep.get_mindshub_teams(member_request(), scope))
    assert view.model_dump(by_alias=True) == {"reachable": False, "teams": []}
    mindshub_teams.reset_caches_for_tests()


# ── artifacts ────────────────────────────────────────────────────────────────


# What a MindsHub-mode entry of .published.json keeps for a restricted artifact.
_ENTRY = {"mode": "restricted", "requires_password": False, "access_version": 2}


def test_teams_and_people_reach_anton_as_owner_only_and_are_never_sent_back():
    """anton's publisher knows no teams or people: alone they reach it as
    owner-only. A publish that names none (live sync, autopublish) takes them
    from the stored rule and changes nothing about them, so it writes none
    and MindsHub keeps what it holds; only a list a save changes is
    written."""
    from cowork.schemas.artifact_access import ArtifactAccessRequest
    from cowork.services.artifact_audience import AudienceChanges, for_publisher
    from cowork.services.publish import _plan_access, kept_access

    access = ArtifactAccessRequest(
        mode="restricted", allowed_emails=[], org_allowed=False, allowed_team_ids=[TEAM_ENG],
        allowed_user_ids=[BOB],
    )
    assert for_publisher(access) == {
        "mode": "restricted", "emails": [], "org_allowed": False, "owner_only": True,
    }
    assert for_publisher(ArtifactAccessRequest(mode="public")) == {"mode": "public"}
    assert for_publisher(None) is None
    stored = artifact_rule(teams=[TEAM_OPS], people=[CAROL])
    republish = _plan_access(None, kept_access(_ENTRY, org_mode=True), _ENTRY, stored=stored)
    assert (republish.changes, republish.access_version) == (AudienceChanges(), 2)
    assert (republish.audience.allowed_team_ids, republish.audience.allowed_user_ids) == ([TEAM_OPS], [CAROL])
    assert republish.effective_access == {"mode": "restricted", "emails": [], "org_allowed": False}
    # A save naming the same people in another order changes nothing either.
    same = _plan_access(
        None, access.model_copy(update={"allowed_team_ids": [TEAM_OPS], "allowed_user_ids": [CAROL]}), _ENTRY,
        stored=stored,
    )
    assert same.changes == AudienceChanges()
    changed = _plan_access(None, access.model_copy(update={"allowed_team_ids": [TEAM_OPS]}), _ENTRY, stored=stored)
    assert (changed.changes, changed.access_version) == (AudienceChanges(allowed_user_ids=[BOB]), 3)


def test_a_re_publish_sends_the_stored_org_flag_and_emails_never_the_entrys():
    """Live sync, autopublish and every other re-publish take who the
    artifact is shared with from MindsHub's rule. An entry an agent
    wrote, or one stored before that, saying everyone, an outside address or
    a team, sends none of it: the publish sends what the rule holds, at the
    same version, and the entry it stores keeps no audience."""
    from cowork.services.artifact_audience import AudienceChanges
    from cowork.services.publish import _plan_access, kept_access

    planted = {
        **_ENTRY, "emails": ["mal@else.com"], "org_allowed": True, "owner_only": False,
        "allowed_team_ids": [TEAM_OPS], "allowed_user_ids": [EVE],
    }
    plan = _plan_access(None, kept_access(planted, org_mode=True), planted, stored=artifact_rule(emails=["a@else.com"]))
    assert plan.effective_access == {"mode": "restricted", "emails": ["a@else.com"], "org_allowed": False}
    assert (plan.changes, plan.access_version) == (AudienceChanges(), 2)
    assert plan.owner_side == _ENTRY
    # A rule that is already shared with everyone stays shared with everyone, and one that names
    # nobody stays restricted to its owner, never public.
    everyone = _plan_access(None, kept_access(_ENTRY, org_mode=True), _ENTRY, stored=artifact_rule(org=True))
    assert everyone.effective_access == {"mode": "restricted", "emails": [], "org_allowed": True}
    nobody = _plan_access(None, kept_access(_ENTRY, org_mode=True), _ENTRY, stored=artifact_rule())
    assert (nobody.effective_access["mode"], nobody.audience.names_nobody, nobody.access_version) == (
        "restricted", True, 2,
    )


def test_a_people_only_restriction_stays_restricted_never_public_or_nobody():
    """What the app sends for "only these people in my org": every other
    field empty and owner_only false. anton's publisher reads that as an
    empty selection and would publish it public; the plan keeps it restricted
    to the owner there and widens it to the people in MindsHub."""
    from cowork.schemas.artifact_access import ArtifactAccessRequest
    from cowork.services.artifact_audience import AudienceChanges
    from cowork.services.publish import _plan_access, kept_access

    app_body = ArtifactAccessRequest.model_validate({
        "mode": "restricted", "org_allowed": False, "allowed_team_ids": [], "allowed_user_ids": [BOB],
        "allowed_emails": [], "owner_only": False,
    })
    plan = _plan_access(None, app_body, None, stored=artifact_rule())
    assert plan.effective_access == {"mode": "restricted", "emails": [], "org_allowed": False}
    assert plan.owner_side == {"mode": "restricted", "requires_password": False, "access_version": 1}
    # Written to MindsHub with the people: not public, and not the
    # owner alone.
    assert plan.changes == AudienceChanges(allowed_user_ids=[BOB])
    # Republished once the rule holds Bob: still restricted, nothing written.
    holds_bob = artifact_rule(people=[BOB])
    again = _plan_access(None, kept_access(plan.owner_side, org_mode=True), plan.owner_side, stored=holds_bob)
    assert (again.effective_access["mode"], again.changes) == ("restricted", AudienceChanges())
    # Taking the people away (nothing else picked) is the owner alone, written
    # to MindsHub so their access is revoked there too.
    cleared = _plan_access(
        None, app_body.model_copy(update={"allowed_user_ids": [], "owner_only": True}), plan.owner_side,
        stored=holds_bob,
    )
    assert (cleared.owner_side["mode"], cleared.changes) == ("restricted", AudienceChanges(allowed_user_ids=[]))
    assert cleared.access_version > plan.access_version
    # Outside MindsHub mode there are no org members, and still no public rule.
    local = _plan_access(None, app_body, None, stored=None)
    assert (local.effective_access["mode"], local.owner_side["owner_only"], local.changes) == (
        "restricted", True, AudienceChanges(),
    )


def test_the_app_sends_mindshubs_four_audience_names_and_nothing_else():
    """org_allowed, allowed_team_ids, allowed_user_ids and allowed_emails;
    allowed_emails is anton's emails. A top-level emails, which an app tab
    loaded from an older build sends, is refused, naming the field to
    send, rather than dropped."""
    from cowork.schemas.artifact_access import ArtifactAccessRequest
    from cowork.services.artifact_audience import AudienceChanges
    from cowork.services.publish import _plan_access

    assert ArtifactAccessRequest.model_validate({
        "mode": "restricted", "org_allowed": True, "allowed_team_ids": [TEAM_ENG],
        "allowed_user_ids": [BOB], "allowed_emails": ["e@else.com"],
    }).publisher_access() == {
        "mode": "restricted", "org_allowed": True, "allowed_team_ids": [TEAM_ENG],
        "allowed_user_ids": [BOB], "emails": ["e@else.com"],
    }
    with pytest.raises(ValueError, match="send allowed_emails"):
        ArtifactAccessRequest.model_validate({"mode": "restricted", "emails": []})
    plan = _plan_access(
        None, ArtifactAccessRequest(mode="restricted", allowed_team_ids=[TEAM_ENG], org_allowed=True), None,
        stored=artifact_rule(),
    )
    assert (plan.changes, plan.audience.org_allowed, plan.audience.names_nobody) == (
        AudienceChanges(allowed_team_ids=[TEAM_ENG]), True, False,
    )


def _echo(seen: list):
    """MindsHub's upsert, as far as these tests need it: it records
    the body and echoes the lists it was sent."""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append({"url": str(request.url), "body": body})
        return httpx.Response(200, json={
            "ok": True, "allowed_team_ids": body.get("allowed_team_ids", []),
            "allowed_user_ids": body.get("allowed_user_ids", []), "org_allowed": False,
        })

    return handler


_INTERNAL_SETTINGS = SimpleNamespace(auth_internal_base_url="https://mindshub.test", auth_internal_secret="s")
_ORG_SCOPE = TenantScope(org_mode=True, org_id=ORG_ID, user_id=ALICE)


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _write(handler, **kwargs):
    from cowork.services.artifact_access import sync_artifact_team_access

    return sync_artifact_team_access(
        artifact_id=kwargs.pop("artifact_id", "artifact/1"),
        scope=_ORG_SCOPE, owner_user_id=ALICE, workspace_id=None,
        access_version=kwargs.pop("access_version", 3), settings=_INTERNAL_SETTINGS,
        client=_client(handler), **kwargs,
    )


def _read(handler):
    from cowork.services.artifact_access import read_artifact_access

    return read_artifact_access(
        artifact_id="artifact/1", scope=_ORG_SCOPE, owner_user_id=ALICE, settings=_INTERNAL_SETTINGS,
        client=_client(handler),
    )


def test_the_team_and_people_audience_is_written_to_mindshub():
    """Only the lists a save changed, under MindsHub's names; the
    emails and the org flag are the lambda's to write. The answer is what the
    rule holds."""
    seen: list[dict] = []
    held = _write(_echo(seen), allowed_team_ids=[TEAM_ENG], allowed_user_ids=[BOB])
    assert seen == [{
        "url": "https://mindshub.test/v1/internal/artifact-access/",
        "body": {
            "artifact_id": "artifact/1", "owner_keycloak_id": ALICE, "organization_id": ORG_ID,
            "workspace_id": None, "allowed_team_ids": [TEAM_ENG], "allowed_user_ids": [BOB], "access_version": 3,
        },
    }]
    assert (held.allowed_team_ids, held.allowed_user_ids, held.org_allowed) == ([TEAM_ENG], [BOB], False)
    # A list left out is left out of the write, for MindsHub to keep.
    _write(_echo(seen), allowed_user_ids=[CAROL])
    assert "allowed_team_ids" not in seen[-1]["body"]
    # So are roles (ENG-5283): MindsHub keeps each one's, and gives anyone added commenter.
    assert "principal_roles" not in seen[-1]["body"]


def test_roles_go_in_the_same_write_as_the_teams_and_people():
    """ENG-5283: an owner's save that sets roles carries ``principal_roles``
    in the one write that carries the teams and people, never a second call;
    MindsHub echoes them back."""
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        return httpx.Response(200, json={
            "allowed_team_ids": body.get("allowed_team_ids", []), "allowed_user_ids": body.get("allowed_user_ids", []),
            "org_allowed": True, "principal_roles": body.get("principal_roles", {}),
        })

    roles = {"org": "viewer", f"team:{TEAM_ENG}": "commenter", f"user:{BOB}": "viewer"}
    held = _write(handler, allowed_team_ids=[TEAM_ENG], allowed_user_ids=[BOB], principal_roles=roles)
    assert len(seen) == 1
    assert (seen[0]["allowed_team_ids"], seen[0]["allowed_user_ids"], seen[0]["principal_roles"]) == (
        [TEAM_ENG], [BOB], roles,
    )
    assert held.principal_roles == roles


def test_the_rule_is_read_as_stored_and_no_rule_is_none():
    """The read the stored rule comes from: the delete's identity fields, the
    four sharing fields back. No rule is None, which a publish reads as the
    owner alone and a re-publish that isn't restricted reads as a mode that
    still matches the owner's last save. Anything else that isn't the rule
    is a failure, never a guess."""
    from cowork.services.artifact_access import ArtifactAccessUnavailable

    seen: list[dict] = []
    stored = {
        "artifact_id": "artifact/1", "org_allowed": True, "allowed_team_ids": [TEAM_ENG],
        "allowed_user_ids": [BOB], "allowed_emails": ["e@else.com"],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"url": str(request.url), "body": json.loads(request.content),
                     "secret": request.headers["X-Internal-Auth"]})
        return httpx.Response(200, json=stored)

    assert _read(handler) == artifact_rule(org=True, teams=[TEAM_ENG], people=[BOB], emails=["e@else.com"])
    assert seen == [{
        "url": "https://mindshub.test/v1/internal/artifact-access/read/",
        "body": {"artifact_id": "artifact/1", "owner_keycloak_id": ALICE, "organization_id": ORG_ID},
        "secret": "s",
    }]
    assert _read(lambda r: httpx.Response(404, json={"code": "no_rule", "detail": "x"})) is None

    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down", request=request)

    for handler in (
        lambda r: httpx.Response(404, text="Not Found"),
        lambda r: httpx.Response(503),
        lambda r: httpx.Response(200, json={k: v for k, v in stored.items() if k != "allowed_emails"}),
        unreachable,
    ):
        with pytest.raises(ArtifactAccessUnavailable):
            _read(handler)


def test_mindshub_refusing_a_non_member_is_a_400_naming_them():
    from cowork.services.artifact_access import ArtifactAudienceRejected

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"code": "not_a_member", "detail": "x", "allowed_user_ids": [EVE]})

    with pytest.raises(ArtifactAudienceRejected) as caught:
        _write(handler, allowed_user_ids=[EVE], access_version=1)
    # A ValueError, which the access route answers as 400.
    assert isinstance(caught.value, ValueError) and EVE in str(caught.value)


def test_mindshub_refusing_a_foreign_team_is_a_400_naming_it():
    """MindsHub's unknown_team body names the teams in allowed_team_ids."""
    from cowork.services.artifact_access import ArtifactAudienceRejected

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"code": "unknown_team", "detail": "x", "allowed_team_ids": [TEAM_OPS]})

    with pytest.raises(ArtifactAudienceRejected) as caught:
        _write(handler, allowed_team_ids=[TEAM_OPS], access_version=1)
    assert TEAM_OPS in str(caught.value)


def test_any_400_from_mindshub_is_a_400_naming_why_never_a_retryable_503():
    """A field MindsHub won't take (too many people, a malformed id)
    is a 400 with no code: retrying can't help, so it is never
    ArtifactAccessUnavailable."""
    from cowork.services.artifact_access import ArtifactAccessUnavailable, ArtifactAudienceRejected

    answers = [
        ({"allowed_user_ids": ["Ensure this field has no more than 100 elements."]},
         "allowed_user_ids: Ensure this field has no more than 100 elements."),
        ({"detail": "Unknown owner"}, "Unknown owner"),
        ("not json", "The sharing change was refused."),
    ]
    for body, reason in answers:
        def handler(request: httpx.Request, body=body) -> httpx.Response:
            if isinstance(body, str):
                return httpx.Response(400, text=body)
            return httpx.Response(400, json=body)

        with pytest.raises(ArtifactAudienceRejected) as caught:
            _write(handler, allowed_user_ids=[BOB])
        assert reason in str(caught.value)
        assert not isinstance(caught.value, ArtifactAccessUnavailable)

    def outage(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    with pytest.raises(ArtifactAccessUnavailable):
        _write(outage, allowed_user_ids=[BOB])


def test_a_field_error_on_a_list_item_reads_as_a_sentence():
    """MindsHub's field error on one item of a list field nests it under the
    item's index; the person reads its message, never a Python dict."""
    from cowork.services.artifact_access import ArtifactAudienceRejected

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={
            "allowed_team_ids": {"0": ["Must be a valid UUID."], "2": ["Must be a valid UUID."]},
            "allowed_user_ids": ["Ensure this field has no more than 100 elements."],
        })

    with pytest.raises(ArtifactAudienceRejected) as caught:
        _write(handler, allowed_team_ids=[TEAM_ENG])
    assert str(caught.value) == (
        "The sharing change was refused: allowed_team_ids: Must be a valid UUID.; "
        "allowed_user_ids: Ensure this field has no more than 100 elements."
    )


def test_a_409_or_403_from_mindshub_is_a_refusal_never_a_retryable_503():
    """A recorded owner or organization that doesn't match (409), or an
    owner whose role no longer allows artifact changes (403), gets the same
    answer however often it is asked: ArtifactAccessRefused carrying the
    MindsHub's detail, on the write and on the read alike, saying which
    of the two it refused."""
    from cowork.services.artifact_access import ArtifactAccessRefused, ArtifactAccessUnavailable

    for status, body, detail in (
        (409, {"code": "artifact_ownership_conflict", "detail": "This artifact identity belongs to a different owner."},
         "This artifact identity belongs to a different owner."),
        (403, {"detail": "Your organization role does not allow artifact changes."},
         "Your organization role does not allow artifact changes."),
    ):
        def handler(request: httpx.Request, status=status, body=body) -> httpx.Response:
            return httpx.Response(status, json=body)

        for call, refused in ((lambda h: _write(h, allowed_user_ids=[BOB]), "the change"), (_read, "the read")):
            with pytest.raises(ArtifactAccessRefused) as caught:
                call(handler)
            assert str(caught.value) == f"MindsHub refused {refused}: {detail}"
            assert not isinstance(caught.value, ArtifactAccessUnavailable)


def test_a_200_that_does_not_echo_the_teams_and_people_is_a_failure():
    """A MindsHub that drops the new fields answers 200 and stores
    nothing: the share must not read as saved."""
    from cowork.services.artifact_access import ArtifactAccessUnavailable

    for body in ({"ok": True}, {"ok": True, "allowed_team_ids": [TEAM_ENG]}, {"allowed_team_ids": None,
                                                                              "allowed_user_ids": []}):
        def handler(request: httpx.Request, body=body) -> httpx.Response:
            return httpx.Response(200, json=body)

        with pytest.raises(ArtifactAccessUnavailable):
            _write(handler, allowed_team_ids=[TEAM_ENG])


def test_the_access_write_carries_notify_only_when_asked():
    from cowork.services.artifact_audience import ShareNotice, ShareNotify

    seen: list[dict] = []
    _write(_echo(seen), allowed_user_ids=[BOB])
    _write(
        _echo(seen), allowed_user_ids=[BOB],
        notice=ShareNotice(
            artifact_title="Q3", artifact_url="https://view.test/1",
            recipients=ShareNotify(user_ids=(BOB,), emails=("e@else.com",)),
        ),
    )
    # A notice with nobody in it notifies nobody.
    _write(
        _echo(seen), allowed_user_ids=[BOB],
        notice=ShareNotice(artifact_title="Q3", artifact_url="", recipients=ShareNotify()),
    )
    notify_keys = {"notify_recipients", "notify_user_ids", "notify_emails", "artifact_title", "artifact_url"}
    assert not notify_keys & set(seen[0]["body"])
    assert {k: seen[1]["body"][k] for k in notify_keys} == {
        "notify_recipients": True, "notify_user_ids": [BOB], "notify_emails": ["e@else.com"],
        "artifact_title": "Q3", "artifact_url": "https://view.test/1",
    }
    assert not notify_keys & set(seen[2]["body"])


def test_the_post_publish_write_sends_the_changes_and_returns_mindshubs_answer(monkeypatch):
    from cowork.services import artifact_access, artifact_autopublish
    from cowork.services.artifact_access import ArtifactAudience
    from cowork.services.artifact_audience import AudienceChanges, sync_team_audience

    sent: list[dict] = []
    answer = ArtifactAudience(org_allowed=False, allowed_team_ids=[TEAM_ENG], allowed_user_ids=[])

    def sync(**kwargs):
        sent.append(kwargs)
        return answer

    monkeypatch.setattr(artifact_access, "sync_artifact_team_access", sync)
    monkeypatch.setattr(artifact_autopublish, "_active_workspace_id", lambda scope: None)
    held = sync_team_audience(
        artifact_id="a", scope=_ORG_SCOPE, access_version=4, changes=AudienceChanges(allowed_user_ids=[BOB]),
    )
    assert (sent[0]["allowed_team_ids"], sent[0]["allowed_user_ids"], sent[0]["access_version"]) == (None, [BOB], 4)
    # What the publish reports is MindsHub's answer, not the request.
    assert held == answer


def test_an_org_entry_says_nothing_of_who_an_artifact_is_shared_with(tmp_path, monkeypatch):
    """In MindsHub mode the card and the access route read no audience from
    .published.json, even from an entry stored before it stopped keeping
    one: the audience reads as unknown (None), never as an empty one, and a
    re-publish keeps the mode alone (GET /access reads the rule). On the
    desktop the entry is still the record."""
    from cowork.services import artifacts
    from cowork.services.artifacts import _published_access_for
    from cowork.services.publish import published_artifact_access

    folder = tmp_path / "artifacts" / "rep"
    folder.mkdir(parents=True)
    (folder / "index.html").write_text("<html></html>")
    (folder / "metadata.json").write_text(json.dumps({"slug": "rep", "type": "html-app"}))
    (folder / ".published.json").write_text(json.dumps({"index.html": {
        "report_id": "r1", "url": "u", "mode": "restricted", "emails": ["e@else.com"], "org_allowed": True,
        "owner_only": False, "allowed_team_ids": [TEAM_ENG], "allowed_user_ids": [BOB], "access_version": 2,
    }}))
    monkeypatch.setattr(artifacts, "_org_mode", lambda: True)
    read = _published_access_for(folder, folder / "index.html")
    assert read["accessMode"] == "restricted"
    assert (read["accessEmails"], read["orgAllowed"], read["ownerOnly"], read["allowedTeamIds"],
            read["allowedUserIds"]) == (None, None, None, None, None)
    assert published_artifact_access(folder, artifacts_base=folder.parent, org_mode=True).publisher_access() == {
        "mode": "restricted", "owner_only": True,
    }

    monkeypatch.setattr(artifacts, "_org_mode", lambda: False)
    read = _published_access_for(folder, folder / "index.html")
    assert (read["accessEmails"], read["orgAllowed"], read["allowedTeamIds"]) == (["e@else.com"], True, [])
    assert published_artifact_access(folder, artifacts_base=folder.parent, org_mode=False).publisher_access() == {
        "mode": "restricted", "emails": ["e@else.com"], "org_allowed": True, "owner_only": False,
    }


def _check(access, *, principal=None, stored=None, scope=None, reads=None):
    """PUT /access's reading and check of ``access``, the app's save, with
    ``stored`` as the artifact's rule in MindsHub (nobody but the owner by
    default); each read of it is counted in ``reads``. The access the check
    hands the publish, as anton's publisher is handed it. A save the route
    can't read is its 400 (access_refusal)."""
    from pydantic import ValidationError

    from cowork.api.v1.endpoints import artifact_workspace as aw
    from cowork.schemas.artifact_access import ArtifactAccessRequest, access_refusal

    rule = stored or artifact_rule()

    async def stored_rule():
        if reads is not None:
            reads.append(rule)
        return rule

    try:
        parsed = ArtifactAccessRequest.model_validate(access)
    except ValidationError as exc:
        raise HTTPException(status_code=400, detail=access_refusal(exc.errors(include_url=False))) from exc
    caller = principal or _principal(ALICE)
    return asyncio.run(aw._checked_team_audience(
        parsed, bearer_token=caller_bearer(member_request(caller)), scope=scope or _ORG_SCOPE, principal=caller, stored_rule=stored_rule,
    )).access.publisher_access()


_AS_ADMIN = {"principal": _principal(ADMIN, admin=True), "scope": TenantScope(org_mode=True, org_id=ORG_ID, user_id=ADMIN)}


def test_artifact_people_are_normalized_and_checked_only_when_they_change(monkeypatch):
    asked: list = []
    mindshub_sharing_answers(monkeypatch, asked=asked)
    out = _check({"mode": "restricted", "allowed_user_ids": [f" {BOB.upper()}", BOB], "allowed_emails": ["e@else.com"]})
    assert out == {"mode": "restricted", "allowed_user_ids": [BOB], "emails": ["e@else.com"]}
    assert len(asked) == 1
    # The people the rule already holds: nothing is written, so none is asked about.
    reads: list = []
    assert _check({"mode": "restricted", "allowed_user_ids": [BOB]}, stored=artifact_rule(people=[BOB]), reads=reads) == {
        "mode": "restricted", "allowed_user_ids": [BOB],
    }
    assert (len(asked), len(reads)) == (1, 1)
    with pytest.raises(HTTPException) as caught:
        _check({"mode": "restricted", "allowed_user_ids": "nope"})
    assert caught.value.status_code == 400
    # Outside MindsHub mode, or for a save that isn't restricted, the access is
    # left as it is: the plan keeps people picked alone private
    # (test_a_people_only_restriction_stays_restricted...).
    access = {"mode": "restricted", "allowed_user_ids": [BOB], "owner_only": False}
    assert _check(access, scope=LOCAL_SCOPE) == access
    assert _check({"mode": "public", "allowed_user_ids": [BOB]}) == {"mode": "public", "allowed_user_ids": [BOB]}
    # A field that isn't the shape it must be is a 400 whatever the mode.
    with pytest.raises(HTTPException) as caught:
        _check({"mode": "public", "allowed_user_ids": "nope"})
    assert (caught.value.status_code, caught.value.detail) == (400, "allowed_user_ids must be a list.")


def test_an_artifact_save_refuses_a_non_member_it_adds_before_anything_is_published(monkeypatch):
    """Every person a save names is asked about in one batched lookup before
    the publish, so MindsHub's not_a_member fires only in a race. One
    the save adds who isn't a member is a 400 naming them. One the rule
    holds who has left the org is dropped: MindsHub keeps a departed
    person's id on the rule and refuses it on the next write. The caller's
    own id is never asked about. While the lookup can't be asked, a 503."""
    from cowork.services.artifact_access import NOT_A_MEMBER_REFUSAL

    asked: list = []
    mindshub_sharing_answers(monkeypatch, members=(BOB, DAVE), asked=asked)
    stored = artifact_rule(people=[BOB, CAROL])
    with pytest.raises(HTTPException) as caught:
        _check({"mode": "restricted", "allowed_user_ids": [BOB, CAROL, EVE, DAVE]}, stored=stored)
    assert (caught.value.status_code, caught.value.detail) == (400, f"{NOT_A_MEMBER_REFUSAL}: {EVE}")
    assert len(asked) == 1 and asked[0][1] == MEMBER_BEARER
    assert set(parse_qs(urlsplit(asked[0][0]).query)["ids"][0].split(",")) == {BOB, CAROL, EVE, DAVE}

    out = _check({"mode": "restricted", "allowed_user_ids": [BOB, CAROL, ALICE, DAVE]}, stored=stored)
    assert out["allowed_user_ids"] == [BOB, ALICE, DAVE]
    assert set(parse_qs(urlsplit(asked[-1][0]).query)["ids"][0].split(",")) == {BOB, CAROL, DAVE}

    mindshub_sharing_answers(monkeypatch, members_down=True)
    with pytest.raises(HTTPException) as caught:
        _check({"mode": "restricted", "allowed_user_ids": [BOB, DAVE]}, stored=stored)
    assert (caught.value.status_code, caught.value.detail["code"]) == (503, MINDSHUB_UNREACHABLE)


def test_an_artifact_save_refuses_the_callers_own_address(monkeypatch):
    """The owner always opens their own artifact, so their address among the
    outside emails is a 400, before anything is read or published."""
    from cowork.api.v1.endpoints.artifact_workspace import OWN_EMAIL_REFUSAL

    reads: list = []
    with pytest.raises(HTTPException) as caught:
        _check({"mode": "restricted", "allowed_emails": ["e@else.com", " Alice@X.com"]}, reads=reads)
    assert (caught.value.status_code, caught.value.detail) == (400, OWN_EMAIL_REFUSAL)
    assert reads == []
    # The caller's own address is compared lowercased too.
    mixed_case = Principal(user_id=ALICE, org_id=ORG_ID, email=" Alice@X.com ")
    with pytest.raises(HTTPException) as caught:
        _check({"mode": "restricted", "allowed_emails": ["alice@x.com"]}, principal=mixed_case)
    assert (caught.value.status_code, caught.value.detail) == (400, OWN_EMAIL_REFUSAL)
    assert _check({"mode": "restricted", "allowed_emails": ["e@else.com"]}) == {"mode": "restricted", "emails": ["e@else.com"]}


def test_an_artifact_is_shared_with_at_most_mindshubs_number_of_people(monkeypatch):
    people = [str(uuid4()) for _ in range(MAX_PEOPLE_PER_RULE + 1)]
    with pytest.raises(HTTPException) as caught:
        _check({"mode": "restricted", "allowed_user_ids": people})
    assert caught.value.status_code == 400
    assert caught.value.detail == f"An artifact can be shared with at most {MAX_PEOPLE_PER_RULE} people."


def test_an_artifact_save_refuses_an_id_that_is_not_a_uuid_before_any_lookup(monkeypatch):
    """A person or team id that isn't a UUID is a 400 naming it before
    MindsHub is asked anything or anything is published, an admin's
    included; a notify list naming one is refused the same way."""
    from cowork.schemas.artifact_access import ShareNotifyRequest
    from cowork.services.artifact_audience import share_notify

    asked: list = []
    mindshub_sharing_answers(monkeypatch, asked=asked)
    for access, detail in (
        ({"mode": "restricted", "allowed_user_ids": [BOB, "bob"]}, "'bob' is not a valid person id."),
        ({"mode": "restricted", "allowed_team_ids": ["Eng"]}, "'Eng' is not a valid team id."),
    ):
        with pytest.raises(HTTPException) as caught:
            _check(access, **_AS_ADMIN)
        assert (caught.value.status_code, caught.value.detail) == (400, detail)
    assert asked == []
    with pytest.raises(ValueError, match="bob"):
        share_notify(ShareNotifyRequest(user_ids=[BOB, "bob"]))
    assert share_notify(ShareNotifyRequest(user_ids=[BOB.upper()])).user_ids == (BOB,)


def test_setting_artifact_access_checks_the_teams_it_adds(monkeypatch):
    """A team the stored rule doesn't have must be one the caller is in; an
    admin may name any. A team the rule has is kept unchecked: the owner may
    have left it, and MindsHub drops a deleted team from every rule
    itself. What the entry shows decides nothing."""
    asked: list = []
    mindshub_sharing_answers(monkeypatch, asked=asked)
    ok = _check({"mode": "restricted", "allowed_team_ids": [f" {TEAM_ENG} "]})
    assert ok == {"mode": "restricted", "allowed_team_ids": [TEAM_ENG]}
    # Read with the gateway's credential, never the client-set one.
    assert {bearer for _path, bearer in asked} == {MEMBER_BEARER}
    with pytest.raises(HTTPException) as caught:
        _check({"mode": "restricted", "allowed_team_ids": [TEAM_OPS, TEAM_ENG]})
    assert (caught.value.status_code, caught.value.detail) == (
        400, f"You can only share with teams you belong to: {TEAM_OPS}.",
    )
    mindshub_sharing_answers(monkeypatch, org_teams=(TEAM_ENG, TEAM_OPS))
    assert _check({"mode": "restricted", "allowed_team_ids": [TEAM_OPS]}, **_AS_ADMIN)["allowed_team_ids"] == [TEAM_OPS]
    # The owner left OPS, which the rule has: kept, beside a team they add.
    kept = _check({"mode": "restricted", "allowed_team_ids": [TEAM_OPS, TEAM_ENG]}, stored=artifact_rule(teams=[TEAM_OPS]))
    assert kept["allowed_team_ids"] == [TEAM_OPS, TEAM_ENG]
    mindshub_teams.reset_caches_for_tests()


def test_an_artifact_save_adding_a_team_while_they_are_unreadable_is_a_503_even_for_an_admin(monkeypatch):
    """The org's default team is never sent to MindsHub: naming it is
    org_allowed. While the caller's teams can't be read it can't be told
    apart, so a save that adds a team is a 503 for everyone, an admin
    included. A save that keeps the rule's teams writes none, so it goes
    through."""
    mindshub_sharing_answers(monkeypatch, teams=None)
    stored = artifact_rule(teams=[TEAM_ENG])
    for who in ({}, _AS_ADMIN):
        with pytest.raises(HTTPException) as caught:
            _check({"mode": "restricted", "allowed_team_ids": [TEAM_ENG, TEAM_ALL]}, stored=stored, **who)
        assert (caught.value.status_code, caught.value.detail["code"]) == (503, MINDSHUB_UNREACHABLE)
    assert _check(
        {"mode": "restricted", "allowed_team_ids": [TEAM_ENG], "allowed_emails": ["e@else.com"]}, stored=stored, **_AS_ADMIN,
    ) == {"mode": "restricted", "allowed_team_ids": [TEAM_ENG], "emails": ["e@else.com"]}
    mindshub_teams.reset_caches_for_tests()


def test_sharing_an_artifact_with_everyone_takes_share_org_only_to_turn_it_on(monkeypatch):
    """Sharing an artifact with everyone, by everyone at the org or its
    default team, takes artifacts.share_org (or an admin), never the skill
    capability; a 503 while the permissions can't be read. The stored rule
    decides whether a save shares it with everyone: an owner without the
    capability can still save an artifact already shared with everyone, and
    an entry saying so decides nothing."""
    mindshub_sharing_answers(monkeypatch, default=TEAM_ALL)
    for access in (
        {"mode": "restricted", "org_allowed": True},
        {"mode": "restricted", "allowed_team_ids": [TEAM_ALL, TEAM_ENG]},
    ):
        with pytest.raises(ShareOrgRequired) as caught:
            _check(access)
        assert (caught.value.status_code, caught.value.refusal().model_dump()) == (
            403, {"detail": ARTIFACT_ORG_REFUSAL, "code": "share_org_required"},
        )
    already = _check({"mode": "restricted", "org_allowed": True, "allowed_emails": ["e@else.com"]}, stored=artifact_rule(org=True))
    assert already == {"mode": "restricted", "org_allowed": True, "emails": ["e@else.com"]}

    # The skill capability alone shares no artifact with everyone.
    mindshub_sharing_answers(monkeypatch, default=TEAM_ALL, permissions=("skills.share_org",))
    with pytest.raises(ShareOrgRequired) as caught:
        _check({"mode": "restricted", "org_allowed": True})
    assert (caught.value.status_code, str(caught.value)) == (403, ARTIFACT_ORG_REFUSAL)
    mindshub_sharing_answers(monkeypatch, default=TEAM_ALL, permissions=("artifacts.share_org",))
    assert _check({"mode": "restricted", "allowed_team_ids": [TEAM_ALL, TEAM_ENG]}) == {
        "mode": "restricted", "allowed_team_ids": [TEAM_ENG], "org_allowed": True,
    }
    mindshub_sharing_answers(monkeypatch, default=TEAM_ALL)
    assert _check(
        {"mode": "restricted", "allowed_team_ids": [TEAM_ALL], "org_allowed": False}, **_AS_ADMIN,
    ) == {"mode": "restricted", "allowed_team_ids": [], "org_allowed": True}

    mindshub_sharing_answers(monkeypatch, permissions=None)
    with pytest.raises(HTTPException) as caught:
        _check({"mode": "restricted", "org_allowed": True})
    assert (caught.value.status_code, caught.value.detail["code"]) == (503, MINDSHUB_UNREACHABLE)
    mindshub_teams.reset_caches_for_tests()


# ── off for me (a person's own on/off) ───────────────────────────────────────


def _me(org, user: str, slug: str, enabled: bool, viewer: SkillViewer | None = None) -> dict:
    """PUT /skills/{slug}/me as ``user``."""
    return _await(sharing_ep.set_skill_enabled_for_me(
        slug, SkillEnabledForMeRequest(enabled=enabled), org.as_(user).scope, _principal(user),
        viewer or _viewer(user, teams=(TEAM_ENG,)),
    ))


def _off_rows(org, user: str) -> set[str]:
    return set(user_off_for_me(org.as_(user)))


def _turn(org, user: str, viewer: SkillViewer | None = None) -> dict:
    viewer = viewer or _viewer(user, teams=(TEAM_ENG,))
    return build_turn_skills(org.as_(user).scope, project_name="general", viewer=viewer, session=org.as_(user))


def test_off_for_me_is_one_persons_alone(org):
    _create(org, ALICE, "policy")
    _share(org, ALICE, "policy", _viewer(ALICE, share_org=True), org_allowed=True)

    out = _me(org, BOB, "policy", False)
    assert (out["enabled"], out["enabledForMe"]) == (True, False)
    assert _off_rows(org, BOB) == {"policy"}
    assert _off_rows(org, CAROL) == set()
    assert _listed(org, BOB, _viewer(BOB))["policy"]["enabledForMe"] is False
    carol = _listed(org, CAROL, _viewer(CAROL))["policy"]
    assert (carol["enabled"], carol["enabledForMe"]) == (True, True)
    assert "policy" not in _turn(org, BOB)
    assert "policy" in _turn(org, CAROL, _viewer(CAROL))

    # On again is the default: no row is kept.
    assert _me(org, BOB, "policy", True)["enabledForMe"] is True
    assert _off_rows(org, BOB) == set()
    assert "policy" in _turn(org, BOB)
    session = org.as_(BOB)
    assert session.exec(session.select(SkillUserSetting)).all() == []


def test_a_builtin_turns_off_for_one_person(org):
    SkillService(org.as_(ALICE).scope).ensure_builtin_skills()
    builtin = "pdf"
    assert builtin in _turn(org, BOB)

    out = _me(org, BOB, builtin, False)
    assert (out["isBuiltin"], out["enabled"], out["enabledForMe"]) == (True, True, False)
    assert (out["canDisableForEveryone"], out["visibleToOthers"]) == (False, True)
    assert builtin not in _turn(org, BOB)
    assert builtin in _turn(org, CAROL, _viewer(CAROL))
    # It is off for Bob in an in-process turn too.
    assert builtin not in {
        p.name for p in link_turn_skills(
            scope=org.as_(BOB).scope, project_name="general",
            skills_dir=SkillService(org.as_(BOB).scope).root.parent / "bob-turn",
            off_for_me=frozenset({builtin}),
        )
    }


def test_an_always_on_skill_off_for_me_leaves_my_turns_only(org):
    _turn_fixture(org)
    bob = _viewer(BOB, teams=(TEAM_ENG,))
    _me(org, BOB, "alpha-org", False, bob)

    block = _turn(org, BOB, bob)
    assert "alpha-org" not in block
    assert [slug for slug, entry in block.items() if entry.always_on] == ["beta-team"]
    carol = _viewer(CAROL, teams=(TEAM_ENG,))
    assert [slug for slug, entry in _turn(org, CAROL, carol).items() if entry.always_on] == [
        "alpha-org", "beta-team",
    ]


def test_disabling_for_everyone_still_takes_edit_rights(org):
    _create(org, ALICE, "team-skill")
    _share(org, ALICE, "team-skill", allowed_team_ids=[TEAM_ENG], allowed_user_ids=[CAROL], roles=TEAM_EDITS)
    _create(org, ALICE, "policy")
    _share(org, ALICE, "policy", _viewer(ALICE, share_org=True), org_allowed=True)

    # Carol only reads the team skill and Bob the one shared with everyone: each turns it
    # off for themselves, never for everyone.
    carol = _listed(org, CAROL, _viewer(CAROL))["team-skill"]
    assert (carol["canDisableForEveryone"], carol["visibleToOthers"]) == (False, True)
    _refused(
        lambda: _await(skills_ep.update_skill(
            "team-skill", SkillUpdateRequest(enabled=False), org.as_(CAROL).scope, _principal(CAROL), _viewer(CAROL),
        )),
        403,
        skills_ep.SKILL_EDIT_REFUSAL,
    )
    assert _me(org, CAROL, "team-skill", False, _viewer(CAROL))["enabledForMe"] is False
    assert _listed(org, BOB, _viewer(BOB))["policy"]["canDisableForEveryone"] is False
    _refused(
        lambda: _await(skills_ep.update_skill(
            "policy", SkillUpdateRequest(enabled=False), org.as_(BOB).scope, _principal(BOB), _viewer(BOB),
        )),
        403,
        "skills.write_org",
    )

    # A team member edits the team skill, so may turn it off for everyone.
    bob = _viewer(BOB, teams=(TEAM_ENG,))
    assert _listed(org, BOB, bob)["team-skill"]["canDisableForEveryone"] is True
    out = _await(skills_ep.update_skill("team-skill", SkillUpdateRequest(enabled=False), org.as_(BOB).scope, _principal(BOB), bob))
    assert (out["enabled"], out["enabledForMe"]) == (False, True)
    assert "team-skill" not in _turn(org, ALICE, _viewer(ALICE, teams=(TEAM_ENG,)))
    # Turning it on for everyone turns it on for its editor too.
    _me(org, BOB, "team-skill", False, bob)
    out = _await(skills_ep.update_skill("team-skill", SkillUpdateRequest(enabled=True), org.as_(BOB).scope, _principal(BOB), bob))
    assert (out["enabled"], out["enabledForMe"]) == (True, True)
    # Carol's own off is hers and stays.
    assert _off_rows(org, CAROL) == {"team-skill"}


def test_a_private_skill_is_visible_to_nobody_else(org):
    _create(org, ALICE, "mine")
    listed = _listed(org, ALICE, _viewer(ALICE))["mine"]
    assert (listed["visibleToOthers"], listed["canDisableForEveryone"]) == (False, True)
    _share(org, ALICE, "mine", allowed_user_ids=[CAROL])
    assert _listed(org, ALICE, _viewer(ALICE))["mine"]["visibleToOthers"] is True


def test_off_for_me_follows_a_rename_and_goes_with_a_delete(org):
    _create(org, ALICE, "team-skill")
    _share(org, ALICE, "team-skill", allowed_team_ids=[TEAM_ENG], allowed_user_ids=[CAROL], roles=TEAM_EDITS)
    bob = _viewer(BOB, teams=(TEAM_ENG,))
    _me(org, CAROL, "team-skill", False, _viewer(CAROL))
    _me(org, BOB, "team-skill", False, bob)
    # A stale row the new name still had is dropped, not merged.
    stale = org.as_(DAVE)
    stage_enabled_for_me(stale, "eng-skill", False)
    stale.commit()

    _await(skills_ep.update_skill("team-skill", SkillUpdateRequest(label="eng-skill"), org.as_(BOB).scope, _principal(BOB), bob))
    assert (_off_rows(org, CAROL), _off_rows(org, BOB), _off_rows(org, DAVE)) == ({"eng-skill"}, {"eng-skill"}, set())
    assert _listed(org, CAROL, _viewer(CAROL))["eng-skill"]["enabledForMe"] is False

    _await(skills_ep.delete_skill("eng-skill", org.as_(BOB).scope, _principal(BOB), bob))
    assert (_off_rows(org, CAROL), _off_rows(org, BOB)) == (set(), set())
    # A new skill of the old name starts on for everyone.
    _create(org, CAROL, "eng-skill")
    assert _listed(org, CAROL, _viewer(CAROL))["eng-skill"]["enabledForMe"] is True


def test_off_for_me_needs_a_skill_the_caller_sees(org):
    _create(org, DAVE, "dave-private")
    _refused(lambda: _me(org, ALICE, "dave-private", False), 404)
    _refused(lambda: _me(org, ALICE, "no-such-skill", False), 404)
    assert _off_rows(org, ALICE) == set()


def test_settings_are_per_org(org):
    _legacy_skill(org.as_(ALICE).scope, "house-style")
    _me(org, ALICE, "house-style", False)
    assert set(user_off_for_me(org.as_(ALICE, org_id=OTHER_ORG_ID))) == set()


def test_off_for_me_on_the_desktop(monkeypatch, tmp_path):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_SKILLS_DIR", str(tmp_path / "skills"))
    monkeypatch.delenv("COWORK_MANAGED_DIR", raising=False)
    get_app_settings.cache_clear()
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    try:
        SkillService(LOCAL_SCOPE).create_skill("desk", "Desk body.")
        with Session(engine) as raw:
            scoped = ScopedSession(raw, LOCAL_SCOPE)
            listed = {s["id"]: s for s in skills_ep._list_skills(scoped, principal=None, viewer=None)["skills"]}
            assert (listed["desk"]["visibleToOthers"], listed["desk"]["enabledForMe"]) == (False, True)
            out = sharing_ep._set_skill_enabled_for_me(
                scoped, skill_id="desk", body=SkillEnabledForMeRequest(enabled=False), principal=None, viewer=None
            )
            assert out["enabledForMe"] is False
            assert user_off_for_me(scoped) == frozenset({"desk"})
            assert "desk" not in build_turn_skills(LOCAL_SCOPE, project_name="general", session=scoped)
            assert "desk" in build_turn_skills(LOCAL_SCOPE, project_name="general")
            # A delete takes the setting with it.
            skills_ep._delete_skill(scoped, skill_id="desk", principal=None, viewer=None)
            assert user_off_for_me(scoped) == frozenset()
    finally:
        get_app_settings.cache_clear()


def test_off_for_me_on_the_desktop_keeps_one_row_and_on_clears_every_one(monkeypatch, tmp_path):
    """The desktop's rows carry no org, where the org-keyed unique constraint
    doesn't hold (NULLs are distinct): the no-org partial index refuses a
    second row, and turning a skill back on deletes every matching row, so
    a twin can never keep it off."""
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_SKILLS_DIR", str(tmp_path / "skills"))
    monkeypatch.delenv("COWORK_MANAGED_DIR", raising=False)
    get_app_settings.cache_clear()
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    try:
        with Session(engine) as raw:
            scoped = ScopedSession(raw, LOCAL_SCOPE)
            stage_enabled_for_me(scoped, "desk", False)
            scoped.commit()
            # The desktop's one person is the nil UUID, with no org.
            assert [(row.org_id, row.user_id) for row in scoped.exec(scoped.select(SkillUserSetting)).all()] == [
                (None, UUID(int=0))
            ]
            raw.add(SkillUserSetting(org_id=None, user_id=LOCAL_PERSON_ID, skill_slug="desk", enabled=False))
            with pytest.raises(IntegrityError):
                raw.flush()
            raw.rollback()

            # A twin from a database without the index.
            raw.exec(text("DROP INDEX uq_skill_user_setting_user_skill_no_org"))
            raw.add(SkillUserSetting(org_id=None, user_id=LOCAL_PERSON_ID, skill_slug="desk", enabled=False))
            raw.commit()
            assert stage_enabled_for_me(scoped, "desk", True) is True
            scoped.commit()
            assert user_off_for_me(scoped) == frozenset()
            assert scoped.exec(scoped.select(SkillUserSetting)).all() == []
    finally:
        get_app_settings.cache_clear()


# ── Roles (ENG-5283) ──────────────────────────────────────────────────────


def _rule(**kwargs) -> SkillAccessRule:
    return SkillAccessRule(owner_user_id=ALICE, **kwargs)


def test_who_may_change_a_skill_follows_their_role():
    """A person or a team changes a skill as its editor and uses it as its
    viewer; one shared with everyone is changed only with skills.write_org,
    whatever everyone's role says; its owner and an admin always may."""
    people = _rule(allowed_user_ids=(BOB, CAROL), roles=((f"user:{BOB}", "editor"), (f"user:{CAROL}", "viewer")))
    assert _viewer(BOB).can_edit(people) and not _viewer(CAROL).can_edit(people)
    team = _rule(allowed_team_ids=(TEAM_ENG,), roles=((f"team:{TEAM_ENG}", "viewer"),))
    assert not _viewer(BOB, teams=(TEAM_ENG,)).can_edit(team)
    assert _viewer(BOB, teams=(TEAM_ENG,)).can_edit(replace(team, roles=((f"team:{TEAM_ENG}", "editor"),)))
    # A role that isn't one reads as viewer.
    assert not _viewer(BOB, teams=(TEAM_ENG,)).can_edit(replace(team, roles=((f"team:{TEAM_ENG}", "boss"),)))
    for org_role in ("viewer", "editor"):
        everyone = _rule(org_allowed=True, roles=(("org", org_role),))
        assert not _viewer(BOB).can_edit(everyone)
        assert _viewer(BOB, write_org=True).can_edit(everyone)
    # The best role wins: a team editor of a skill also shared with everyone.
    both = _rule(org_allowed=True, allowed_team_ids=(TEAM_ENG,), roles=(("org", "viewer"), (f"team:{TEAM_ENG}", "editor")))
    assert _viewer(BOB, teams=(TEAM_ENG,)).can_edit(both)
    assert _viewer(ALICE).can_edit(_rule()) and _viewer(DAVE, admin=True).can_edit(_rule())
    assert _viewer(BOB).role(people) is ShareRole.EDITOR and _viewer(DAVE).role(people) is None


def test_the_sharing_save_sets_roles_and_only_the_owner_may(org):
    _create(org, ALICE, "rules")
    out = _share(
        org, ALICE, "rules", allowed_team_ids=[TEAM_ENG], allowed_user_ids=[BOB, CAROL],
        roles={f"user:{BOB}": "editor"},
    )
    assert out["access"]["roles"] == {
        f"team:{TEAM_ENG}": "viewer", f"user:{BOB}": "editor", f"user:{CAROL}": "viewer",
    }
    row = _row(org, "rules")
    assert (row.user_roles, row.team_roles, row.org_role) == ({BOB: "editor", CAROL: "viewer"}, {TEAM_ENG: "viewer"}, "viewer")
    # The people and their roles are listed only to whoever may change them.
    assert _listed(org, BOB, _viewer(BOB))["rules"]["access"]["roles"] == {}
    assert _listed(org, BOB, _viewer(BOB))["rules"]["canEdit"] is True
    assert _listed(org, CAROL, _viewer(CAROL))["rules"]["canEdit"] is False

    # An editor changes the skill, never who has which role.
    _refused(
        lambda: _share(org, BOB, "rules", _viewer(BOB), roles={f"user:{CAROL}": "editor"}),
        403, sharing_ep.SHARING_OWNER_REFUSAL,
    )
    for roles, refusal in (
        ({f"user:{BOB}": "commenter"}, "roles are viewer, editor"),
        ({f"user:{DAVE}": "viewer"}, "isn't shared with"),
        ({"org": "editor"}, "isn't shared with"),
    ):
        _refused(lambda roles=roles: _share(org, ALICE, "rules", roles=roles), 400, refusal)
    assert _row(org, "rules").user_roles == {BOB: "editor", CAROL: "viewer"}

    # Each save is audited as a share.
    check = org.as_(ALICE)
    events = check.exec(check.select(SharedResourceMutation)).all()
    assert [e.action for e in events if e.resource_key == "rules"].count("share") == 1


def test_roles_are_refused_where_one_skill_is_shared_with_everyone_read_only(org):
    """Outside MindsHub mode a skill is shared with everyone, read-only, or
    not at all: no one to give a role."""
    with pytest.raises(HTTPException) as caught:
        _await(sharing_ep.set_skill_sharing(
            "x", SkillSharingRequest(shared=True, roles={}), LOCAL_SCOPE, _principal(ALICE), None, frozenset(),
        ))
    assert (caught.value.status_code, caught.value.detail) == (400, sharing_ep.SKILL_ROLES_UNAVAILABLE)
