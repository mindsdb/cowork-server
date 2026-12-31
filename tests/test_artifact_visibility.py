"""Which artifacts of a shared project a member sees (ENG-4337)."""

from __future__ import annotations

import json
from uuid import UUID, uuid4

import httpx
import pytest
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from cowork.api.v1.endpoints.artifacts import _forget_deleted_folder
from cowork.common.settings.app_settings import TurnQueueSettings
from cowork.db.scoped import ScopedSession, TenantScope
from cowork.models.artifact_identity import ArtifactIdentity
from cowork.models.artifact_location import ArtifactLocation
from cowork.models.artifact_owner_choice import ArtifactOwnerChoice
from cowork.models.conversation import Conversation
from cowork.models.project import Project
from cowork.services import artifact_access, artifact_visibility
from cowork.services.artifact_access import (
    ArtifactAccessRefused,
    ArtifactAccessUnavailable,
    allowed_artifacts,
)
from cowork.services.artifact_locations import Location
from cowork.services.artifact_ownership import OwnerResolution
from cowork.services.artifact_visibility import ArtifactFacts, Seen, Settled, ask, settle
from cowork.services.sharing_contract import MAX_ARTIFACTS_PER_CHECK

ORG = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
ALICE = "11111111-1111-4111-8111-111111111111"
BOB = "22222222-2222-4222-8222-222222222222"
CAROL = "33333333-3333-4333-8333-333333333333"
BOBS_SCOPE = TenantScope(org_mode=True, org_id=ORG, user_id=BOB)
UNKNOWN = OwnerResolution(None, "unknown")


@pytest.fixture
def engine():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    return engine


@pytest.fixture
def session(engine):
    with Session(engine) as raw:
        yield ScopedSession(raw, BOBS_SCOPE)


def _artifact(session, *, owner=ALICE, bound_to=ALICE, choice=None, origin=None) -> ArtifactFacts:
    """An artifact, with the identity ``bound_to`` holds and its owner's
    ``choice``, an (access mode, published, only me) triple."""
    artifact_id = uuid4()
    key = f"artifact/{artifact_id}"
    if bound_to is not None:
        session.add(
            ArtifactIdentity(
                org_id=ORG, owner_keycloak_id=bound_to, local_artifact_id=artifact_id.hex, canonical_artifact_id=key
            )
        )
    if choice is not None:
        mode, published, owner_only = choice
        session.add(
            ArtifactOwnerChoice(
                org_id=UUID(ORG), artifact_key=key, access_mode=mode, published=published,
                owner_only=owner_only, owner_user_id=UUID(ALICE),
            )
        )
    session.commit()
    resolved = OwnerResolution(owner, "recorded") if owner else UNKNOWN
    return ArtifactFacts(artifact_id=artifact_id.hex, owner=resolved, origin=origin)


def _verdict(session, facts: ArtifactFacts) -> str:
    settled = settle(session, {"it": facts})
    return "hidden" if "it" in settled.hidden else "asked" if "it" in settled.ask else "seen"


@pytest.mark.parametrize(
    ("choice", "verdict"),
    [
        (("public", True, False), "seen"),
        (("website", True, False), "seen"),
        (("password", True, False), "hidden"),
        (("restricted", True, True), "hidden"),
        (("public", False, False), "hidden"),
        (("restricted", True, False), "asked"),
        (None, "asked"),
    ],
)
def test_the_owners_choice_decides_and_mindshubs_rule_the_rest(session, choice, verdict):
    assert _verdict(session, _artifact(session, choice=choice)) == verdict


def test_an_artifact_that_was_never_registered_was_never_shared(session):
    assert _verdict(session, _artifact(session, bound_to=None)) == "hidden"


@pytest.mark.parametrize("choice", [None, ("password", True, False), ("restricted", True, True)])
def test_the_owner_always_sees_their_own(session, choice):
    assert _verdict(session, _artifact(session, owner=BOB, bound_to=BOB, choice=choice)) == "seen"


def test_an_id_copied_from_another_persons_artifact_lends_no_sharing(session):
    facts = _artifact(session, owner=CAROL, bound_to=ALICE, choice=("public", True, False))

    assert _verdict(session, facts) == "hidden"


@pytest.mark.parametrize(("made_by", "verdict"), [(BOB, "seen"), (ALICE, "hidden")])
def test_an_artifact_with_no_owner_yet_is_its_creators(session, made_by, verdict):
    conversation = Conversation(topic="t", project_id=uuid4(), org_id=ORG, created_by=made_by)
    session.add(conversation)
    session.commit()

    facts = _artifact(session, owner=None, bound_to=None, origin=str(conversation.id))

    assert _verdict(session, facts) == verdict


def test_an_artifact_with_no_recorded_owner_is_its_identity_owners(session):
    assert _verdict(session, _artifact(session, owner=None, bound_to=BOB)) == "seen"
    assert _verdict(session, _artifact(session, owner=None, bound_to=None, origin="not-a-uuid")) == "hidden"


@pytest.mark.parametrize("scope", [TenantScope(org_mode=False), TenantScope(org_mode=True, org_id=ORG)])
def test_nothing_is_hidden_without_a_person_in_an_organization(engine, scope):
    facts = ArtifactFacts(artifact_id=uuid4().hex, owner=UNKNOWN)
    with Session(engine) as raw:
        assert settle(ScopedSession(raw, scope), {"it": facts}) == Settled()


def test_mindshubs_answer_completes_what_is_seen(monkeypatch):
    settled = Settled(frozenset({"kept"}), {"shared": "artifact/1", "not-shared": "artifact/2"})
    monkeypatch.setattr(artifact_visibility, "allowed_artifacts", lambda keys, *, scope: {"artifact/1"})

    assert ask(settled, scope=BOBS_SCOPE) == Seen(frozenset({"kept", "not-shared"}), frozenset({"shared"}))


@pytest.mark.parametrize("error", [ArtifactAccessUnavailable, ArtifactAccessRefused])
def test_no_answer_hides_what_was_asked_and_nothing_else(monkeypatch, error):
    def down(_keys, *, scope):
        raise error("down")

    monkeypatch.setattr(artifact_visibility, "allowed_artifacts", down)

    assert ask(Settled(ask={"it": "artifact/1"}), scope=BOBS_SCOPE) == Seen(frozenset({"it"}))


def _ask_mindshub(ids: set[str], handler) -> set[str]:
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        return allowed_artifacts(
            ids,
            scope=BOBS_SCOPE,
            settings=TurnQueueSettings(auth_internal_base_url="http://auth.internal", auth_internal_secret="secret"),
            client=client,
        )


def test_mindshub_is_asked_for_the_viewer_in_batches():
    batches: list[list[str]] = []

    def handler(request: httpx.Request):
        assert request.url.path == "/v1/internal/artifact-access/check-batch/"
        body = json.loads(request.content)
        assert body["viewer_sub"] == BOB
        batches.append(body["artifact_ids"])
        return httpx.Response(200, json={"allowed": [*body["artifact_ids"][:1], "artifact/never-asked"]})

    ids = {f"artifact/{number:04}" for number in range(MAX_ARTIFACTS_PER_CHECK + 1)}

    assert _ask_mindshub(ids, handler) == {"artifact/0000", f"artifact/{MAX_ARTIFACTS_PER_CHECK:04}"}
    assert [len(batch) for batch in batches] == [MAX_ARTIFACTS_PER_CHECK, 1]


@pytest.mark.parametrize(
    "answer", [httpx.Response(503), httpx.Response(404), httpx.Response(200, text="oops"), httpx.Response(200, json={})]
)
def test_an_unusable_answer_is_an_outage(answer):
    with pytest.raises(ArtifactAccessUnavailable):
        _ask_mindshub({"artifact/1"}, lambda _request: answer)


@pytest.mark.parametrize(
    ("folder", "conflicted", "verdict"), [("original", False, "seen"), ("copy", False, "hidden"), ("original", True, "hidden")]
)
def test_a_copied_folder_has_none_of_its_originals_sharing(session, folder, conflicted, verdict):
    project = Project(id=uuid4(), name="shared", path="/shared", org_id=ORG)
    facts = _artifact(session, choice=("public", True, False))
    session.add(project)
    session.add(
        ArtifactLocation(
            org_id=ORG, artifact_id=facts.artifact_id, project_id=project.id, slug="original", conflicted=conflicted
        )
    )
    session.commit()

    assert _verdict(session, facts._replace(location=Location(project.id, None, folder))) == verdict


def test_a_yes_is_reused_for_a_moment_and_a_no_never_is(monkeypatch):
    asked: list[list[str]] = []
    clock = [1_000.0]
    shared, other = f"artifact/{uuid4()}", f"artifact/{uuid4()}"

    def answer(_path, body, **_kwargs):
        asked.append(body.artifact_ids)
        return httpx.Response(200, json={"allowed": [shared]})

    monkeypatch.setattr(artifact_access, "_post_internal", answer)
    monkeypatch.setattr(artifact_access.time, "monotonic", lambda: clock[0])
    settings = TurnQueueSettings(auth_internal_base_url="http://auth.internal", auth_internal_secret="secret")

    for wait in (0.0, 1.0, artifact_access._ALLOWED_TTL_S):
        clock[0] += wait
        assert allowed_artifacts({shared, other}, scope=BOBS_SCOPE, settings=settings) == {shared}

    assert [len(ids) for ids in asked] == [2, 1, 2]


@pytest.mark.parametrize(("deleted", "verdict"), [("original", "hidden"), ("copy", "seen")])
def test_deleting_a_shared_artifact_leaves_none_of_its_sharing_to_a_copy(session, deleted, verdict):
    project = Project(id=uuid4(), name="shared", path="/shared", org_id=ORG)
    facts = _artifact(session, choice=("public", True, False))
    session.add(project)
    session.add(ArtifactLocation(org_id=ORG, artifact_id=facts.artifact_id, project_id=project.id, slug="original"))
    session.commit()

    left = "copy" if deleted == "original" else "original"
    _forget_deleted_folder(session, artifact_id=facts.artifact_id, location=Location(project.id, None, deleted))

    assert _verdict(session, facts._replace(location=Location(project.id, None, left))) == verdict
