"""The sharing contract's names are the ones every model of an audience
uses: MindsHub's artifact rule, a skill's skill_access row and its rule, and
the saves the app sends. A model that renamed one of them would stop matching
what the app sends and MindsHub stores, so each is pinned to AudienceField.
The names, refusal codes, instructions to the agent, patterns, and bounds
themselves are the ones tests/fixtures/sharing_contract.yaml records."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from cowork.models.skill_access import SkillAccess
from cowork.schemas.artifact_access import ArtifactAccessRequest
from cowork.schemas.skills import SkillSharingRequest
from cowork.services import sharing_contract
from cowork.services.artifact_access import ArtifactAudience, ArtifactRule
from cowork.services.sharing_contract import AudienceField
from cowork.services.skill_sharing import SkillAccessRule

CONTRACT = yaml.safe_load((Path(__file__).parent / "fixtures" / "sharing_contract.yaml").read_text())
ORG_AUDIENCE = {AudienceField.ORG_ALLOWED, AudienceField.ALLOWED_TEAM_IDS, AudienceField.ALLOWED_USER_IDS}


def test_every_audience_model_uses_the_contract_names():
    assert [field.value for field in AudienceField] == CONTRACT["audience_fields"]
    # Beside the audience, each principal's role, under MindsHub's name.
    assert set(ArtifactRule.model_fields) == set(AudienceField) | {"principal_roles"}
    assert set(ArtifactAudience.model_fields) == ORG_AUDIENCE | {"principal_roles"}
    assert set(AudienceField) <= set(ArtifactAccessRequest.model_fields)
    assert ORG_AUDIENCE <= set(SkillSharingRequest.model_fields)
    assert ORG_AUDIENCE <= set(SkillAccessRule.__dataclass_fields__)
    assert ORG_AUDIENCE <= set(SkillAccess.model_fields)


def test_the_bounds_are_the_recorded_ones():
    """Each bound under the name the fixture records, and no bound it
    doesn't: one renamed or added here without the fixture fails. The names
    MindsHub's and the app's contract modules share are the same there."""
    bounds = {
        name for name, value in vars(sharing_contract).items()
        if name.isupper() and isinstance(value, int) and not isinstance(value, bool)
    }
    assert bounds == set(CONTRACT["bounds"])
    assert {name: getattr(sharing_contract, name) for name in CONTRACT["bounds"]} == CONTRACT["bounds"]


def test_the_refusal_codes_are_the_recorded_ones():
    """Each refusal code under the name the fixture records, and no code it
    doesn't. The app's contract module holds each under the same name."""
    codes = {
        name for name, value in vars(sharing_contract).items()
        if name.endswith("_CODE") and isinstance(value, str)
    }
    assert codes == set(CONTRACT["codes"])
    assert {name: getattr(sharing_contract, name) for name in CONTRACT["codes"]} == CONTRACT["codes"]


def test_the_instructions_to_the_agent_are_the_recorded_ones():
    """Each sentence the agent is told under the name the fixture records,
    word for word, and no sentence it doesn't. anton's publisher tells its
    own agent the same sentence under the same name."""
    instructions = {
        name for name, value in vars(sharing_contract).items()
        if name.endswith("_INSTRUCTION") and isinstance(value, str)
    }
    assert instructions == set(CONTRACT["instructions"])
    recorded = {name: getattr(sharing_contract, name) for name in CONTRACT["instructions"]}
    assert recorded == CONTRACT["instructions"]


def test_the_patterns_are_the_recorded_ones():
    """Each pattern under the name the fixture records, character for
    character, compiled with no flags, and no pattern it doesn't. The upload
    service checks a report's id against the same report-id pattern, also
    compiled with no flags: ignoring case would let [A-Za-z] match the
    Kelvin sign."""
    compiled = {
        name: value for name, value in vars(sharing_contract).items()
        if name.isupper() and isinstance(value, re.Pattern)
    }
    assert {name: value.pattern for name, value in compiled.items()} == CONTRACT["patterns"]
    assert {name: value.flags for name, value in compiled.items()} == {
        name: re.compile(value).flags for name, value in CONTRACT["patterns"].items()
    }


@pytest.mark.parametrize(
    ("key", "read"),
    [
        ("artifact/1", "artifact/1"),
        ("  artifact/1\t", "artifact/1"),
        ("k" * 512, "k" * 512),
        (" " * 10 + "k" * 512 + " " * 10, "k" * 512),
        ("k" * 513, ""),
        ("", ""),
        ("   ", ""),
        ("\t\n\u3000", ""),
        ("a\x00b", ""),
        ("a\ud800", ""),
        ("a\udfff", ""),
    ],
)
def test_an_artifact_id_is_read_as_mindshub_reads_it(key, read):
    """MindsHub's artifact-access serializers strip an artifact id, and
    refuse a blank one, one longer than MAX_ARTIFACT_ID_CHARS, and one
    holding a NUL or a lone surrogate."""
    assert sharing_contract.mindshub_artifact_id(key) == read


# ── Roles (ENG-5283) ──────────────────────────────────────────────────────

BOB_ID = "b2222222-2222-4222-8222-222222222222"
TEAM_ID = "7ea30000-0000-4000-8000-000000000e01"


def test_the_roles_are_the_recorded_ones():
    """One vocabulary of roles and principal keys, as the fixture records
    it: what each kind gives, and what someone newly added gets."""
    from cowork.services.sharing_contract import (
        DEFAULT_SHARE_ROLE,
        EMAIL_PRINCIPAL_PREFIX,
        ORG_PRINCIPAL,
        SHARE_ROLES,
        TEAM_PRINCIPAL_PREFIX,
        USER_PRINCIPAL_PREFIX,
        ShareRole,
    )

    assert [role.value for role in ShareRole] == CONTRACT["roles"]
    assert {kind.value: [r.value for r in roles] for kind, roles in SHARE_ROLES.items()} == CONTRACT["share_roles"]
    assert {kind.value: role.value for kind, role in DEFAULT_SHARE_ROLE.items()} == CONTRACT["default_share_role"]
    assert {
        "ORG_PRINCIPAL": ORG_PRINCIPAL, "USER_PRINCIPAL_PREFIX": USER_PRINCIPAL_PREFIX,
        "TEAM_PRINCIPAL_PREFIX": TEAM_PRINCIPAL_PREFIX, "EMAIL_PRINCIPAL_PREFIX": EMAIL_PRINCIPAL_PREFIX,
    } == CONTRACT["principals"]


@pytest.mark.parametrize("value", [None, "", "admin", "Editor", "owner", 3])
def test_anything_that_isnt_a_role_reads_as_a_viewer(value):
    """Fails closed: a missing or unknown role, and ``owner``, which is
    never given, are the least access."""
    from cowork.services.sharing_contract import ShareRole, role_or_viewer

    assert role_or_viewer(value) is ShareRole.VIEWER


def test_the_best_role_wins():
    from cowork.services.sharing_contract import ShareRole, allows, best_role

    assert best_role([ShareRole.VIEWER, None, ShareRole.EDITOR, ShareRole.COMMENTER]) is ShareRole.EDITOR
    assert best_role([None]) is None
    assert allows(ShareRole.OWNER, ShareRole.EDITOR) and not allows(ShareRole.VIEWER, ShareRole.COMMENTER)
    assert not allows(None, ShareRole.VIEWER)


def _principals(org=False, teams=(), users=(), emails=()):
    return sharing_contract.audience_principals(org_allowed=org, team_ids=teams, user_ids=users, emails=emails)


def test_a_save_gives_each_principal_its_role_and_the_default_to_the_rest():
    from cowork.services.sharing_contract import SharedKind, checked_roles

    principals = _principals(org=True, teams=[TEAM_ID], users=[BOB_ID], emails=["a@example.com"])
    # Keys are read lowercased, an address's included.
    sent = {"EMAIL:A@Example.com": "viewer", f"user:{BOB_ID.upper()}": "viewer"}
    assert checked_roles(SharedKind.ARTIFACT, sent, principals=principals) == {
        "org": "commenter", f"team:{TEAM_ID}": "commenter", f"user:{BOB_ID}": "viewer",
        "email:a@example.com": "viewer",
    }
    assert checked_roles(SharedKind.PROJECT, {}, principals=principals)["org"] == "editor"
    assert checked_roles(SharedKind.SKILL, {}, principals=principals)["org"] == "viewer"


@pytest.mark.parametrize(
    ("kind", "sent", "refusal"),
    [
        # A role the kind doesn't give.
        ("artifact", {f"user:{BOB_ID}": "owner"}, "roles are viewer, commenter, editor"),
        ("project", {f"user:{BOB_ID}": "commenter"}, "roles are viewer, editor"),
        ("skill", {f"user:{BOB_ID}": "owner"}, "roles are viewer, editor"),
        ("skill", {f"user:{BOB_ID}": None}, "roles are viewer, editor"),
        # Someone the audience doesn't name.
        ("artifact", {"user:c3333333-3333-4333-8333-333333333333": "viewer"}, "isn't shared with"),
        ("artifact", {"email:else@example.com": "viewer"}, "isn't shared with"),
        # Everyone, without org_allowed.
        ("project", {"org": "viewer"}, "isn't shared with"),
        ("skill", {"bob": "viewer"}, "isn't shared with"),
    ],
)
def test_a_role_the_kind_doesnt_give_or_for_someone_not_shared_with_is_refused(kind, sent, refusal):
    from cowork.services.sharing_contract import SharedKind, checked_roles

    with pytest.raises(ValueError, match=refusal):
        checked_roles(SharedKind(kind), sent, principals=_principals(users=[BOB_ID]))


def test_no_roles_sent_keeps_each_ones_and_fails_closed_on_what_isnt_one():
    from cowork.services.sharing_contract import SharedKind, checked_roles

    principals = _principals(org=True, users=[BOB_ID], teams=[TEAM_ID])
    kept = {"org": "viewer", f"user:{BOB_ID}": "bogus", "user:gone": "editor"}
    # Kept ones stay, a stored value that isn't a role is a viewer, someone
    # new gets the default, and a principal no longer shared with is dropped.
    assert checked_roles(SharedKind.PROJECT, None, principals=principals, kept=kept) == {
        "org": "viewer", f"team:{TEAM_ID}": "editor", f"user:{BOB_ID}": "viewer",
    }


def test_a_rows_roles_split_into_its_columns_and_back():
    from cowork.services.sharing_contract import SharedKind, joined_roles, split_roles

    roles = {"org": "editor", f"team:{TEAM_ID}": "viewer", f"user:{BOB_ID}": "editor"}
    split = split_roles(roles, kind=SharedKind.PROJECT)
    assert split == ("editor", {TEAM_ID: "viewer"}, {BOB_ID: "editor"})
    assert joined_roles(
        org_allowed=True, team_ids=[TEAM_ID], user_ids=[BOB_ID], org_role=split.org_role,
        team_roles=split.team_roles, user_roles=split.user_roles, kind=SharedKind.PROJECT,
    ) == roles
    # A principal its columns give no role, or one the kind doesn't give, reads as a viewer.
    assert joined_roles(
        org_allowed=False, team_ids=[TEAM_ID], user_ids=[BOB_ID], org_role="editor",
        team_roles={}, user_roles={BOB_ID: "commenter"}, kind=SharedKind.PROJECT,
    ) == {f"team:{TEAM_ID}": "viewer", f"user:{BOB_ID}": "viewer"}
