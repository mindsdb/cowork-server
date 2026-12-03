"""Who besides its owner sees an artifact in the app (ENG-4337).

In MindsHub mode a co-member of a shared project lists, previews or reviews
an artifact in the project's shared base only when MindsHub's sharing rule
for it lets them in. The owner never waits on MindsHub. A MindsHub that can't
answer hides the artifact from everyone but its owner. The HTTP half calls the
app as a browser does, against a fake of MindsHub's internal check routes.
"""
from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Iterator
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from _org_sharing import ALICE, BOB, CAROL, MEMBER_BEARER
from cowork.common.settings.app_settings import TurnQueueSettings, get_app_settings
from cowork.db.scoped import TenantScope
from cowork.models.artifact_identity import ArtifactIdentity
from cowork.models.project_access import ProjectAccess
from cowork.models.shared_resource import SharedResourceAttribution
from cowork.services import artifact_visibility
from cowork.services.sharing_contract import MAX_ARTIFACTS_PER_CHECK

SETTINGS = TurnQueueSettings(auth_internal_base_url="http://auth.test", auth_internal_secret="test-secret")


class FakeMindsHub:
    """MindsHub's check and check-batch routes over a rule per key: "org"
    (everyone in the org), a list of people, or none at all, which is what
    "Only me", a password and a public link leave as far as the check goes."""

    def __init__(self) -> None:
        self.rules: dict[str, object] = {}
        self.calls: list[tuple[str, dict]] = []
        self.down = False
        self.failing_batches = 0
        self.inactive_org = False
        # Ids check-batch answers as `unavailable` (couldn't decide).
        self.undecided: set[str] = set()
        # Keys check/ denies with `retryable` (an outage on its side).
        self.retryable: set[str] = set()
        self.timeouts: list[float | None] = []

    def _allows(self, key: str, viewer: str) -> bool:
        rule = self.rules.get(key)
        return rule == "org" or (isinstance(rule, (list, tuple)) and viewer in rule)

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.calls.append((request.url.path, body))
        self.timeouts.append(request.extensions.get("timeout", {}).get("read"))
        assert request.headers["X-Internal-Auth"] == "test-secret"
        if self.down:
            return httpx.Response(503, json={"code": "artifact_access_unavailable"})
        if request.url.path.endswith("/check-batch/"):
            if self.failing_batches:
                self.failing_batches -= 1
                return httpx.Response(503, json={"code": "artifact_access_unavailable"})
            assert 1 <= len(body["artifact_ids"]) <= MAX_ARTIFACTS_PER_CHECK
            allowed = [key for key in body["artifact_ids"] if self._allows(key, body["viewer_sub"])]
            answer = {"allowed": allowed}
            if self.undecided:
                answer["unavailable"] = [key for key in body["artifact_ids"] if key in self.undecided]
            return httpx.Response(200, json=answer)
        assert request.url.path.endswith("/check/")
        # Visibility asks without MindsHub's activity check, canComment with it.
        assert isinstance(body["activity_check"], bool)
        if body["artifact_id"] in self.retryable:
            return httpx.Response(200, json={"allowed": False, "retryable": True})
        if body["activity_check"] and self.inactive_org:
            return httpx.Response(403, json={"code": "organization_inactive", "allowed": False})
        return httpx.Response(200, json={"allowed": self._allows(body["artifact_id"], body["viewer_sub"])})

    def checked(self) -> list[str]:
        return [path.rsplit("/", 2)[-2] for path, _body in self.calls]


@pytest.fixture()
def mindshub(monkeypatch) -> FakeMindsHub:
    fake = FakeMindsHub()
    transport = httpx.MockTransport(fake.handle)
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=transport, **kw))
    monkeypatch.setattr(artifact_visibility, "_client", None)
    monkeypatch.setattr(artifact_visibility, "TurnQueueSettings", lambda: SETTINGS)
    return fake


# ── the MindsHub calls ─────────────────────────────────────────────────────

SCOPE = TenantScope(org_mode=True, org_id=str(uuid4()), user_id=BOB)


async def test_a_single_check_asks_without_the_activity_check(mindshub):
    mindshub.rules["artifact/a"] = [BOB]

    assert await artifact_visibility.sharing_allows("artifact/a", SCOPE) is True
    assert await artifact_visibility.sharing_allows("artifact/b", SCOPE) is False
    assert mindshub.calls[0] == (
        "/v1/internal/artifact-access/check/",
        {"artifact_id": "artifact/a", "viewer_sub": BOB, "activity_check": False},
    )


async def test_no_key_never_asks(mindshub):
    assert await artifact_visibility.sharing_allows(None, SCOPE) is False
    assert await artifact_visibility.sharing_allows_many([], SCOPE) == set()
    assert mindshub.calls == []


async def test_a_long_list_is_asked_in_chunks(mindshub):
    keys = [f"artifact/{i}" for i in range(2 * MAX_ARTIFACTS_PER_CHECK + 50)]
    for key in keys[::3]:
        mindshub.rules[key] = "org"

    allowed = await artifact_visibility.sharing_allows_many(keys + keys[:10], SCOPE)

    assert allowed == set(keys[::3])
    assert [len(body["artifact_ids"]) for _path, body in mindshub.calls] == [
        MAX_ARTIFACTS_PER_CHECK, MAX_ARTIFACTS_PER_CHECK, 50,
    ]
    assert mindshub.checked() == ["check-batch"] * 3


async def test_answers_are_reused_briefly_and_failures_never(mindshub):
    mindshub.rules["artifact/a"] = "org"
    mindshub.down = True
    assert await artifact_visibility.sharing_allows("artifact/a", SCOPE) is False
    mindshub.down = False
    assert await artifact_visibility.sharing_allows("artifact/a", SCOPE) is True
    asked = len(mindshub.calls)
    assert await artifact_visibility.sharing_allows("artifact/a", SCOPE) is True
    assert await artifact_visibility.sharing_allows_many(["artifact/a", "artifact/b"], SCOPE) == {"artifact/a"}
    # The batch asked only about the key it had no answer for.
    assert [body.get("artifact_ids") for _path, body in mindshub.calls[asked:]] == [["artifact/b"]]
    assert await artifact_visibility.sharing_allows("artifact/b", SCOPE) is False
    assert len(mindshub.calls) == asked + 1


async def test_a_batch_waits_its_own_timeout_and_a_single_check_five_seconds(mindshub, monkeypatch):
    settings = SETTINGS.model_copy(update={"artifact_visibility_batch_timeout_seconds": 42.0})
    monkeypatch.setattr(artifact_visibility, "TurnQueueSettings", lambda: settings)
    await artifact_visibility.sharing_allows_many(["artifact/a"], SCOPE)
    await artifact_visibility.sharing_allows("artifact/b", SCOPE)
    assert mindshub.timeouts == [42.0, 5.0]


async def test_a_failed_chunk_counts_as_none_allowed(mindshub):
    keys = [f"artifact/{i}" for i in range(MAX_ARTIFACTS_PER_CHECK + 1)]
    for key in keys:
        mindshub.rules[key] = "org"
    mindshub.failing_batches = 1

    assert await artifact_visibility.sharing_allows_many(keys, SCOPE) == {keys[-1]}


async def test_an_unconfigured_or_down_mindshub_allows_nothing(mindshub, monkeypatch):
    mindshub.rules["artifact/a"] = "org"
    mindshub.down = True
    assert await artifact_visibility.sharing_allows("artifact/a", SCOPE) is False
    assert await artifact_visibility.sharing_allows_many(["artifact/a"], SCOPE) == set()

    monkeypatch.setattr(artifact_visibility, "TurnQueueSettings", lambda: TurnQueueSettings())
    mindshub.calls.clear()
    assert await artifact_visibility.sharing_allows("artifact/a", SCOPE) is False
    assert mindshub.calls == []


# ── over HTTP ──────────────────────────────────────────────────────────────


@pytest.fixture()
def client() -> Iterator[TestClient]:
    saved = {k: os.environ.get(k) for k in ("COWORK_TENANCY_MODE", "COWORK_IDENTITY_ENFORCE")}
    os.environ["COWORK_TENANCY_MODE"] = "org"
    os.environ["COWORK_IDENTITY_ENFORCE"] = "enforce"
    get_app_settings.cache_clear()
    try:
        from cowork.server import create_app

        test_client = TestClient(create_app())
        try:
            yield test_client
        finally:
            test_client.close()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        get_app_settings.cache_clear()


def _h(org: str, user: str) -> dict[str, str]:
    return {"X-User-Id": user, "X-Organization-Id": org, "Authorization": f"Bearer {MEMBER_BEARER}"}


def _engine():
    from cowork.db.session import get_engine

    return get_engine(get_app_settings().database.uri)


class World:
    def __init__(self, org: str, project: dict, artifacts: dict[str, str]) -> None:
        self.org, self.project, self.artifacts = org, project, artifacts

    @property
    def pid(self) -> str:
        return self.project["id"]

    def key(self, slug: str) -> str:
        return f"artifact/{UUID(self.artifacts[slug])}"


def _artifact(org: str, project: dict, owner: str, slug: str, *, published: bool) -> str:
    """``owner``'s artifact in the project's shared base; ``published`` gives
    it the server's identity alias, so MindsHub may hold a rule for it."""
    from cowork.services.artifact_ownership import artifact_resource_key
    from cowork.services.shared_resources import ARTIFACT

    artifact_id = uuid4().hex
    folder = Path(project["path"]) / ".anton" / "artifacts" / slug
    folder.mkdir(parents=True)
    (folder / "index.html").write_text(f"<html>{slug}</html>")
    (folder / "metadata.json").write_text(json.dumps({
        "id": artifact_id, "slug": slug, "name": slug, "type": "html-app", "primary": "index.html",
    }))
    with Session(_engine()) as raw:
        raw.add(SharedResourceAttribution(
            org_id=org, resource_kind=ARTIFACT, resource_key=artifact_resource_key(UUID(project["id"]), slug),
            created_by_id=owner, updated_by_id=owner,
        ))
        if published:
            raw.add(ArtifactIdentity(
                org_id=org, local_artifact_id=artifact_id, owner_keycloak_id=owner,
                canonical_artifact_id=f"artifact/{UUID(artifact_id)}",
            ))
        raw.commit()
    return artifact_id


@pytest.fixture()
def world(client, mindshub, granted_product_permissions) -> World:
    """Alice's project, shared with the whole org, holding one of her
    artifacts per sharing choice."""
    org = str(uuid4())
    res = client.post("/api/v1/projects/", json={"name": f"p-{uuid4().hex[:6]}"}, headers=_h(org, ALICE))
    assert res.status_code == 201, res.text
    project = res.json()
    with Session(_engine()) as raw:
        row = raw.exec(select(ProjectAccess).where(ProjectAccess.project_id == UUID(project["id"]))).first()
        row = row or ProjectAccess(project_id=UUID(project["id"]), org_id=org, owner_user_id=ALICE)
        row.org_allowed = True
        raw.add(row)
        raw.commit()
    artifacts = {
        slug: _artifact(org, project, ALICE, slug, published=slug != "never-published")
        for slug in ("only-me", "password", "named-carol", "org-wide", "named-bob", "never-published")
    }
    built = World(org, project, artifacts)
    mindshub.rules[built.key("named-carol")] = [CAROL]
    mindshub.rules[built.key("named-bob")] = [BOB]
    mindshub.rules[built.key("org-wide")] = "org"
    return built


HIDDEN = ["only-me", "password", "named-carol", "never-published"]
SHOWN = ["org-wide", "named-bob"]


def _listed(client, world: World, user: str) -> set[str]:
    res = client.get(f"/api/v1/artifacts/?project_id={world.pid}", headers=_h(world.org, user))
    assert res.status_code == 200, res.text
    return {card["slug"] for card in res.json()}


def _read_routes(world: World, artifact_id: str) -> list[tuple[str, str, dict | None]]:
    base = f"/api/v1/artifacts/workspace/{world.pid}/{artifact_id}"
    return [
        ("get", f"{base}/review", None),
        ("get", f"/api/v1/artifacts/drafts/{world.pid}/{artifact_id}/index.html", None),
        ("get", base, None),
        ("get", f"{base}/revisions", None),
        ("get", f"{base}/audience", None),
        ("get", f"{base}/access", None),
        ("get", f"{base}/stats", None),
        ("get", f"{base}/comment-images/{uuid4().hex}", None),
        ("post", "/api/v1/artifacts/shared-preview", {"project_id": world.pid, "artifact_id": artifact_id}),
    ]


def test_the_owner_lists_everything_without_asking_mindshub(client, world, mindshub):
    assert _listed(client, world, ALICE) == set(world.artifacts)
    assert mindshub.calls == []


def test_a_co_member_lists_only_what_the_sharing_rule_lets_them_see(client, world, mindshub):
    assert _listed(client, world, BOB) == set(SHOWN)
    # One batch for every card Bob doesn't own; the never-published one has no rule to ask about.
    assert mindshub.checked() == ["check-batch"]
    asked = set(mindshub.calls[0][1]["artifact_ids"])
    assert asked == {world.key(slug) for slug in world.artifacts if slug != "never-published"}
    assert _listed(client, world, CAROL) == {"org-wide", "named-carol"}


@pytest.mark.parametrize("slug", HIDDEN)
def test_a_co_member_the_rule_leaves_out_gets_404_on_every_read_route(client, world, slug):
    for method, path, body in _read_routes(world, world.artifacts[slug]):
        res = client.request(method, path, json=body, headers=_h(world.org, BOB))
        assert res.status_code == 404, (path, res.text)
        assert res.json()["detail"] == "Artifact not found", path


@pytest.mark.parametrize("slug", SHOWN)
def test_a_co_member_the_rule_lets_in_reviews_and_previews_but_never_edits(client, world, slug):
    artifact_id = world.artifacts[slug]
    headers = _h(world.org, BOB)
    review = client.get(f"/api/v1/artifacts/workspace/{world.pid}/{artifact_id}/review", headers=headers)
    assert review.status_code == 200, review.text
    assert review.json()["capabilities"]["role"] == "reviewer"
    assert review.json()["capabilities"]["canEdit"] is False
    draft = client.get(f"/api/v1/artifacts/drafts/{world.pid}/{artifact_id}/index.html", headers=headers)
    assert draft.status_code == 200, draft.text
    assert client.get(f"/api/v1/artifacts/workspace/{world.pid}/{artifact_id}", headers=headers).status_code == 403


@pytest.mark.parametrize("slug", HIDDEN + SHOWN)
def test_the_owner_reads_every_artifact_without_asking_mindshub(client, world, mindshub, slug):
    artifact_id = world.artifacts[slug]
    headers = _h(world.org, ALICE)
    assert client.get(f"/api/v1/artifacts/workspace/{world.pid}/{artifact_id}/review", headers=headers).status_code == 200
    assert client.get(
        f"/api/v1/artifacts/drafts/{world.pid}/{artifact_id}/index.html", headers=headers
    ).status_code == 200
    assert mindshub.calls == []


def test_a_mindshub_outage_hides_everything_from_co_members_only(client, world, mindshub):
    mindshub.down = True

    assert _listed(client, world, BOB) == set()
    review = f"/api/v1/artifacts/workspace/{world.pid}/{world.artifacts['org-wide']}/review"
    assert client.get(review, headers=_h(world.org, BOB)).status_code == 404
    mindshub.calls.clear()
    assert _listed(client, world, ALICE) == set(world.artifacts)
    assert client.get(review, headers=_h(world.org, ALICE)).status_code == 200
    assert mindshub.calls == []


def test_a_leftover_review_marker_grants_nothing(client, world):
    from cowork.services.artifact_journal import write_journal_file

    folder = Path(world.project["path"]) / ".anton" / "artifacts" / "only-me"
    write_journal_file(folder, "draft-review.json", content=json.dumps(
        {"version": 1, "scope": "organization", "orgId": world.org, "enabledBy": ALICE}
    ).encode())

    assert "only-me" not in _listed(client, world, BOB)
    review = f"/api/v1/artifacts/workspace/{world.pid}/{world.artifacts['only-me']}/review"
    assert client.get(review, headers=_h(world.org, BOB)).status_code == 404


def test_comments_access_opens_nothing_and_provisions_an_owner_only_rule(client, world, monkeypatch):
    from cowork.services import artifact_access, artifact_authorization_identity

    sent = []

    async def provision(artifact_id, scope, **kwargs):
        sent.append((artifact_id, scope.user_id, kwargs))
        return f"artifact/{artifact_id}"

    monkeypatch.setattr(artifact_access, "provision_draft_review_access", provision)
    monkeypatch.setattr(
        artifact_authorization_identity, "ensure_authorization_key",
        lambda local_id, scope, **_kw: f"artifact/{UUID(local_id)}",
    )
    artifact_id = world.artifacts["only-me"]
    path = f"/api/v1/artifacts/workspace/{world.pid}/{artifact_id}/comments-access"

    res = client.post(path, json={}, headers=_h(world.org, ALICE))

    assert res.status_code == 200, res.text
    assert res.json()["enabled"] is True and res.json()["capabilities"]["canEdit"] is True
    assert res.json()["scope"] == "owner"
    assert sent and sent[0][1] == ALICE
    folder = Path(world.project["path"]) / ".anton" / "artifacts" / "only-me"
    assert not (folder / ".revisions" / "draft-review.json").exists()
    review = f"/api/v1/artifacts/workspace/{world.pid}/{artifact_id}/review"
    assert client.get(review, headers=_h(world.org, BOB)).status_code == 404
    # A co-member can't turn it on either: 404, not 403, since they can't see it.
    assert client.post(path, json={}, headers=_h(world.org, BOB)).status_code == 404


async def test_the_draft_rule_is_written_owner_only():
    from cowork.services.artifact_access import provision_draft_review_access

    seen = {}

    def handle(request):
        seen.update(json.loads(request.content))
        return httpx.Response(200, json={"ok": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as http:
        await provision_draft_review_access(
            str(uuid4()), TenantScope(org_mode=True, org_id=str(uuid4()), user_id=ALICE),
            owner_user_id=ALICE, settings=SETTINGS, client=http,
        )

    assert seen["org_allowed"] is False and seen["artifact_id"].startswith("artifact-draft/")


@pytest.fixture()
def local_client(monkeypatch) -> Iterator[TestClient]:
    get_app_settings.cache_clear()
    from cowork.server import create_app

    test_client = TestClient(create_app())
    try:
        yield test_client
    finally:
        test_client.close()
        get_app_settings.cache_clear()


def test_the_desktop_never_asks_mindshub(local_client, mindshub, tmp_path):
    created = local_client.post("/api/v1/projects/", json={"name": f"desk-{uuid4().hex[:6]}"})
    assert created.status_code == 201, created.text
    project = created.json()
    folder = Path(project["path"]) / ".anton" / "artifacts" / "chart"
    folder.mkdir(parents=True)
    artifact_id = uuid4().hex
    (folder / "index.html").write_text("<html></html>")
    (folder / "metadata.json").write_text(json.dumps({"id": artifact_id, "slug": "chart", "type": "html-app"}))

    listed = local_client.get(f"/api/v1/artifacts/?project_id={project['id']}")
    review = local_client.get(f"/api/v1/artifacts/workspace/{project['id']}/{artifact_id}/review")

    assert listed.status_code == 200 and "chart" in {card["slug"] for card in listed.json()}
    assert review.status_code == 200, review.text
    assert mindshub.calls == []


# ── rules under a report's key from before stable ids ──────────────────────


def _legacy_key(report_id: str, owner: str) -> str:
    from cowork.services.publish import _report_rule_key

    return _report_rule_key({"report_id": report_id}, owner_user_id=owner)


def _published_before_stable_ids(world: World, slug: str, report_id: str) -> None:
    folder = Path(world.project["path"]) / ".anton" / "artifacts" / slug
    (folder / ".published.json").write_text(json.dumps({"index.html": {
        "report_id": report_id, "url": f"https://view.example/r/{report_id}", "published": True,
        "mode": "restricted",
    }}))


def test_a_rule_under_the_old_report_key_lets_its_audience_in(client, world, mindshub):
    """A report published restricted before stable ids keeps its rule under
    ``<user_dir>/<report_id>``; the gate asks it as publishing reads it."""
    _published_before_stable_ids(world, "never-published", "old-report")
    _published_before_stable_ids(world, "only-me", "other-report")
    mindshub.rules[_legacy_key("old-report", ALICE)] = [BOB]

    assert _listed(client, world, BOB) == set(SHOWN) | {"never-published"}
    for slug, status in (("never-published", 200), ("only-me", 404)):
        review = f"/api/v1/artifacts/workspace/{world.pid}/{world.artifacts[slug]}/review"
        assert client.get(review, headers=_h(world.org, BOB)).status_code == status, slug
    assert _listed(client, world, CAROL) == {"org-wide", "named-carol"}


def test_no_old_key_is_asked_without_a_published_report(client, world, mindshub):
    review = f"/api/v1/artifacts/workspace/{world.pid}/{world.artifacts['only-me']}/review"
    assert client.get(review, headers=_h(world.org, BOB)).status_code == 404
    assert [body.get("artifact_id") for _path, body in mindshub.calls] == [world.key("only-me")]


# ── the list's unknown owners ──────────────────────────────────────────────


def test_artifacts_nobody_owns_are_hidden_and_counted_once_per_list(client, world, caplog):
    import logging

    for slug in ("orphan-a", "orphan-b"):
        folder = Path(world.project["path"]) / ".anton" / "artifacts" / slug
        folder.mkdir(parents=True)
        (folder / "index.html").write_text("<html></html>")
        (folder / "metadata.json").write_text(json.dumps({"id": uuid4().hex, "slug": slug, "type": "html-app"}))

    with caplog.at_level(logging.WARNING):
        listed = _listed(client, world, BOB)

    assert not {"orphan-a", "orphan-b"} & listed
    [logged] = [r for r in caplog.records if getattr(r, "event", None) == "artifact_list_owner_unknown"]
    assert logged.count == 2


# ── project files ──────────────────────────────────────────────────────────


def _files(client, world: World, user: str) -> set[str]:
    res = client.get(f"/api/v1/projects/{world.project['name']}/files", headers=_h(world.org, user))
    assert res.status_code == 200, res.text
    return {row["path"] for row in res.json()["files"]}


def test_the_project_files_api_serves_an_artifact_folder_to_its_owner_only(client, world):
    """ENG-4337: the generic files routes reach the shared base too, so an
    artifact folder's files are its owner's alone there, whatever its rule;
    colleagues it is shared with read it through the artifacts API."""
    name = world.project["name"]
    (Path(world.project["path"]) / "notes.html").write_text("<html>shared</html>")
    alices = {path for path in _files(client, world, ALICE) if path.startswith(".anton/artifacts/")}
    assert ".anton/artifacts/only-me/index.html" in alices
    assert not any(path.startswith(".anton/artifacts/") for path in _files(client, world, BOB))
    assert "notes.html" in _files(client, world, BOB)

    for slug in ("only-me", "org-wide"):
        path = f".anton/artifacts/{slug}/index.html"
        for route in (f"/api/v1/projects/{name}/files/{path}", f"/api/v1/projects/{name}/files-raw/{path}"):
            assert client.get(route, headers=_h(world.org, BOB)).status_code == 404, route
            assert client.get(route, headers=_h(world.org, ALICE)).status_code == 200, route
        mount = client.post(
            "/api/v1/projects/preview-mount-file", json={"name": name, "path": path}, headers=_h(world.org, BOB)
        )
        assert mount.status_code == 404, mount.text
        put = client.put(
            f"/api/v1/projects/{name}/files/{path}", json={"content": "x"}, headers=_h(world.org, BOB)
        )
        assert put.status_code == 404, put.text
        assert client.delete(f"/api/v1/projects/{name}/files/{path}", headers=_h(world.org, BOB)).status_code == 404

    own = client.put(
        f"/api/v1/projects/{name}/files/.anton/artifacts/only-me/notes.md", json={"content": "x"},
        headers=_h(world.org, ALICE),
    )
    assert own.status_code == 200, own.text

    # A mount Bob takes on a shared file at the root reaches no artifact folder.
    mount = client.post(
        "/api/v1/projects/preview-mount-file", json={"name": name, "path": "notes.html"}, headers=_h(world.org, BOB)
    )
    assert mount.status_code == 200, mount.text
    token = mount.json()["token"]
    asset = f"/api/v1/projects/preview-asset/{token}/.anton/artifacts/org-wide/index.html"
    assert client.get(asset, headers=_h(world.org, BOB)).status_code == 404
    assert client.get(f"/api/v1/projects/preview-asset/{token}/notes.html", headers=_h(world.org, BOB)).status_code == 200


# ── public and website artifacts ───────────────────────────────────────────


def _owner_chose(world: World, slug: str, mode: str, *, published: bool = True, org: str | None = None) -> None:
    from cowork.models.artifact_owner_choice import ArtifactOwnerChoice

    with Session(_engine()) as raw:
        raw.add(ArtifactOwnerChoice(
            org_id=UUID(org or world.org), artifact_key=world.key(slug), access_mode=mode,
            published=published, owner_user_id=UUID(ALICE),
        ))
        raw.commit()


@pytest.fixture()
def chosen(client, world) -> World:
    """Alice's own recorded choice for more of her artifacts."""
    for slug in ("public", "website", "password-chosen", "unpublished-public", "public-elsewhere"):
        world.artifacts[slug] = _artifact(world.org, world.project, ALICE, slug, published=True)
    _owner_chose(world, "public", "public")
    _owner_chose(world, "website", "website")
    _owner_chose(world, "password-chosen", "password")
    _owner_chose(world, "unpublished-public", "public", published=False)
    # A row of another organization names nothing here.
    _owner_chose(world, "public-elsewhere", "public", org=str(uuid4()))
    return world


def test_public_and_website_artifacts_are_open_to_every_member_without_asking_mindshub(client, chosen, mindshub):
    mindshub.calls.clear()
    listed = _listed(client, chosen, BOB)

    assert {"public", "website"} <= listed
    assert not {"password-chosen", "unpublished-public", "public-elsewhere"} & listed
    asked = {key for _path, body in mindshub.calls for key in body.get("artifact_ids", [])}
    assert chosen.key("public") not in asked and chosen.key("website") not in asked

    for slug in ("public", "website"):
        mindshub.calls.clear()
        artifact_id = chosen.artifacts[slug]
        draft = client.get(f"/api/v1/artifacts/drafts/{chosen.pid}/{artifact_id}/index.html", headers=_h(chosen.org, BOB))
        assert draft.status_code == 200, draft.text
        assert mindshub.calls == []
        review = client.get(f"/api/v1/artifacts/workspace/{chosen.pid}/{artifact_id}/review", headers=_h(chosen.org, BOB))
        assert review.status_code == 200, review.text
        assert review.json()["capabilities"]["canEdit"] is False
        # Inference reads only the stable rule, which a public page has none of.
        assert review.json()["capabilities"]["canComment"] is False
        assert mindshub.checked() == ["check"]


@pytest.mark.parametrize("slug", ["password-chosen", "unpublished-public", "public-elsewhere"])
def test_password_and_unpublished_choices_stay_hidden(client, chosen, slug):
    review = f"/api/v1/artifacts/workspace/{chosen.pid}/{chosen.artifacts[slug]}/review"
    assert client.get(review, headers=_h(chosen.org, BOB)).status_code == 404


# ── the owner's recorded choice comes first ────────────────────────────────


def test_a_stale_rule_never_opens_an_artifact_its_owner_made_password(client, world, mindshub):
    """Switching to a password left MindsHub's org-wide rule behind (its
    delete is best-effort): the owner's choice says password, so no call."""
    mindshub.rules[world.key("password")] = "org"
    _owner_chose(world, "password", "password")
    mindshub.calls.clear()

    assert "password" not in _listed(client, world, BOB)
    review = f"/api/v1/artifacts/workspace/{world.pid}/{world.artifacts['password']}/review"
    assert client.get(review, headers=_h(world.org, BOB)).status_code == 404
    asked = {body.get("artifact_id") for _path, body in mindshub.calls} | {
        key for _path, body in mindshub.calls for key in body.get("artifact_ids", [])
    }
    assert world.key("password") not in asked


def test_a_restricted_choice_asks_only_the_stable_key(client, world, mindshub):
    """An old report key whose rule lets Bob in opens nothing once the owner
    saved a restricted choice: only the stable rule is asked."""
    _published_before_stable_ids(world, "only-me", "old-report")
    mindshub.rules[_legacy_key("old-report", ALICE)] = [BOB]
    _owner_chose(world, "only-me", "restricted")

    assert "only-me" not in _listed(client, world, BOB)
    review = f"/api/v1/artifacts/workspace/{world.pid}/{world.artifacts['only-me']}/review"
    assert client.get(review, headers=_h(world.org, BOB)).status_code == 404
    asked = {body.get("artifact_id") for _path, body in mindshub.calls} | {
        key for _path, body in mindshub.calls for key in body.get("artifact_ids", [])
    }
    assert _legacy_key("old-report", ALICE) not in asked


def test_a_public_choice_opens_nothing_for_a_copy_under_another_owner(client, world, mindshub):
    """A folder copied with the id keeps the identity alias, which is bound to
    its first owner; the copy's own owner differs, so the choice doesn't carry."""
    from cowork.services.artifact_ownership import artifact_resource_key

    _owner_chose(world, "only-me", "public")
    with Session(_engine()) as raw:
        row = raw.exec(select(SharedResourceAttribution).where(
            SharedResourceAttribution.resource_key == artifact_resource_key(UUID(world.pid), "only-me")
        )).one()
        row.created_by_id = CAROL
        raw.add(row)
        raw.commit()

    assert "only-me" not in _listed(client, world, BOB)
    review = f"/api/v1/artifacts/workspace/{world.pid}/{world.artifacts['only-me']}/review"
    assert client.get(review, headers=_h(world.org, BOB)).status_code == 404


# ── who may comment ─────────────────────────────────────────────────────────


def _can_comment(client, world: World, slug: str, user: str):
    review = client.get(f"/api/v1/artifacts/workspace/{world.pid}/{world.artifacts[slug]}/review", headers=_h(world.org, user))
    assert review.status_code == 200, review.text
    return review.json()["capabilities"]["canComment"]


def test_can_comment_follows_what_inference_checks(client, world, mindshub):
    """The owner, and a colleague the stable rule lets in, comment; one let
    in by a report's old key does not, since inference never reads it."""
    assert _can_comment(client, world, "only-me", ALICE) is True
    assert _can_comment(client, world, "org-wide", BOB) is True
    assert _can_comment(client, world, "named-bob", BOB) is True
    _published_before_stable_ids(world, "never-published", "old-report")
    mindshub.rules[_legacy_key("old-report", ALICE)] = [BOB]
    assert _can_comment(client, world, "never-published", BOB) is False


def test_list_cards_say_who_may_comment_as_the_review_does(client, chosen, mindshub):
    """A card's canComment matches the review: the stable rule only, so not a
    public choice nor a report's old key."""
    _published_before_stable_ids(chosen, "never-published", "old-report")
    mindshub.rules[_legacy_key("old-report", ALICE)] = [BOB]
    res = client.get(f"/api/v1/artifacts/?project_id={chosen.pid}", headers=_h(chosen.org, BOB))
    assert res.status_code == 200, res.text
    cards = {card["slug"]: card["capabilities"]["canComment"] for card in res.json()}
    assert cards == {
        "org-wide": True, "named-bob": True, "public": False, "website": False, "never-published": False,
    }
    for slug, expected in cards.items():
        assert _can_comment(client, chosen, slug, BOB) is expected
    owner = client.get(f"/api/v1/artifacts/?project_id={chosen.pid}", headers=_h(chosen.org, ALICE)).json()
    assert all(card["capabilities"]["canComment"] for card in owner)


# ── an owner's save, the cache, an admin's delete ───────────────────────────


async def test_an_owners_save_forgets_the_cached_answers(mindshub):
    mindshub.rules["artifact/a"] = "org"
    assert await artifact_visibility.sharing_allows("artifact/a", SCOPE) is True
    mindshub.rules.pop("artifact/a")
    assert await artifact_visibility.sharing_allows("artifact/a", SCOPE) is True  # cached

    artifact_visibility.forget_answers("artifact/a")

    assert await artifact_visibility.sharing_allows("artifact/a", SCOPE) is False


def test_an_admin_delete_of_someones_private_artifact_is_a_404(client, world, monkeypatch):
    admin = {**_h(world.org, CAROL), "X-User-Roles": "manage-organization"}
    res = client.delete(f"/api/v1/artifacts/{world.artifacts['only-me']}?project_id={world.pid}", headers=admin)
    assert res.status_code == 404, res.text
    assert (Path(world.project["path"]) / ".anton" / "artifacts" / "only-me").is_dir()


# ── a folder a PUT creates ──────────────────────────────────────────────────


def test_a_put_that_creates_an_artifact_folder_makes_the_writer_its_owner(client, world):
    from cowork.services.artifact_ownership import artifact_resource_key

    name = world.project["name"]
    path = f"/api/v1/projects/{name}/files/.anton/artifacts/bobs-note/metadata.json"
    body = {"content": json.dumps({"id": uuid4().hex, "slug": "bobs-note", "type": "html-app"})}
    assert client.put(path, json=body, headers=_h(world.org, BOB)).status_code == 200
    # Carol can't write into it, and Bob's second write claims nothing new.
    assert client.put(path, json=body, headers=_h(world.org, CAROL)).status_code == 404
    assert client.put(path, json=body, headers=_h(world.org, BOB)).status_code == 200

    with Session(_engine()) as raw:
        rows = raw.exec(select(SharedResourceAttribution).where(
            SharedResourceAttribution.resource_key == artifact_resource_key(UUID(world.pid), "bobs-note")
        )).all()
    assert [row.created_by_id for row in rows] == [BOB]
    assert "bobs-note" in _listed(client, world, BOB)
    assert "bobs-note" not in _listed(client, world, CAROL)


def test_an_existing_ownerless_folder_is_only_an_admins_to_write(client, world):
    """A folder nobody owns (an in-progress turn's, say) is refused to a member,
    so its files and provenance can't be rewritten; an org admin may, and
    claims nothing (ENG-4337)."""
    from cowork.services.artifact_ownership import artifact_resource_key

    folder = Path(world.project["path"]) / ".anton" / "artifacts" / "orphan"
    folder.mkdir(parents=True)
    (folder / "index.html").write_text("<html></html>")
    path = f"/api/v1/projects/{world.project['name']}/files/.anton/artifacts/orphan/index.html"
    admin = {**_h(world.org, CAROL), "X-User-Roles": "manage-organization"}
    assert client.put(path, json={"content": "x"}, headers=_h(world.org, BOB)).status_code == 404
    assert client.delete(path, headers=_h(world.org, BOB)).status_code == 404
    assert (folder / "index.html").read_text() == "<html></html>"
    assert client.put(path, json={"content": "x"}, headers=admin).status_code == 200
    with Session(_engine()) as raw:
        assert raw.exec(select(SharedResourceAttribution).where(
            SharedResourceAttribution.resource_key == artifact_resource_key(UUID(world.pid), "orphan")
        )).first() is None


# ── round 3 ─────────────────────────────────────────────────────────────────


def test_can_comment_asks_with_the_activity_check(client, world, mindshub):
    """Inference checks comments with MindsHub's activity check, so an
    inactive organization answers canComment false; visibility is unchanged."""
    assert _can_comment(client, world, "org-wide", BOB) is True
    # The lookup asks without it, canComment with it.
    assert [body["activity_check"] for path, body in mindshub.calls if path.endswith("/check/")] == [False, True]
    artifact_visibility.clear_answers()
    mindshub.inactive_org = True
    assert _can_comment(client, world, "org-wide", BOB) is False


def _alias(world: World, slug: str, *, folder_owner: str | None) -> None:
    """Rebind ``slug``'s folder: another owner, or none (an agent-written id)."""
    from cowork.services.artifact_ownership import artifact_resource_key

    with Session(_engine()) as raw:
        row = raw.exec(select(SharedResourceAttribution).where(
            SharedResourceAttribution.resource_key == artifact_resource_key(UUID(world.pid), slug)
        )).one()
        if folder_owner is None:
            raw.delete(row)
        else:
            row.created_by_id = folder_owner
            raw.add(row)
        raw.commit()


@pytest.mark.parametrize("choice", [None, "restricted"])
@pytest.mark.parametrize("folder_owner", [None, CAROL], ids=["ownerless", "another-owner"])
def test_a_folder_not_bound_to_its_alias_inherits_no_rule(client, world, mindshub, choice, folder_owner):
    """Its metadata carries the id of an artifact shared with Bob, but the
    folder is nobody's, or Carol's while the alias is Alice's: hidden."""
    mindshub.rules[world.key("only-me")] = [BOB, CAROL]
    if choice:
        _owner_chose(world, "only-me", choice)
    _alias(world, "only-me", folder_owner=folder_owner)

    assert "only-me" not in _listed(client, world, BOB)
    review = f"/api/v1/artifacts/workspace/{world.pid}/{world.artifacts['only-me']}/review"
    assert client.get(review, headers=_h(world.org, BOB)).status_code == 404


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64


def _upload(client, world: World, slug: str, user: str):
    path = f"/api/v1/artifacts/workspace/{world.pid}/{world.artifacts[slug]}/comment-images"
    return client.post(path, headers=_h(world.org, user), files={"file": ("shot.png", PNG, "image/png")})


def test_only_someone_who_may_comment_uploads_a_comment_image(client, chosen):
    assert _upload(client, chosen, "public", ALICE).status_code == 200
    assert _upload(client, chosen, "org-wide", BOB).status_code == 200
    # Bob sees the public page but inference won't take his comments.
    assert _upload(client, chosen, "public", BOB).status_code == 403
    assert _upload(client, chosen, "only-me", BOB).status_code == 404
    folder = Path(chosen.project["path"]) / ".anton" / "artifacts" / "public" / ".revisions" / "comment-images"
    assert len(list(folder.iterdir())) == 1


def test_a_put_in_another_spelling_of_the_artifacts_root_is_refused(client, world):
    """On a case-sensitive store `.Anton/artifacts` is another folder, so its
    absence must never let a PUT claim the real one."""
    from cowork.services.artifact_ownership import artifact_resource_key

    folder = Path(world.project["path"]) / ".anton" / "artifacts" / "orphan"
    folder.mkdir(parents=True)
    (folder / "index.html").write_text("<html></html>")
    name = world.project["name"]
    for spelling in (".Anton/artifacts", ".anton/Artifacts"):
        res = client.put(
            f"/api/v1/projects/{name}/files/{spelling}/orphan/x.md", json={"content": "x"}, headers=_h(world.org, BOB)
        )
        assert res.status_code == 404, (spelling, res.text)
    with Session(_engine()) as raw:
        assert raw.exec(select(SharedResourceAttribution).where(
            SharedResourceAttribution.resource_key == artifact_resource_key(UUID(world.pid), "orphan")
        )).first() is None


def test_a_put_never_takes_a_slug_someone_else_holds(client, world):
    """Carol's claim holds `raced` (her write in flight, or a folder removed
    outside the server, which keeps its record): Bob's PUT writes nothing."""
    from cowork.services.artifact_ownership import artifact_resource_key
    from cowork.services.shared_resources import ARTIFACT

    with Session(_engine()) as raw:
        raw.add(SharedResourceAttribution(
            org_id=world.org, resource_kind=ARTIFACT, resource_key=artifact_resource_key(UUID(world.pid), "raced"),
            created_by_id=CAROL, updated_by_id=CAROL,
        ))
        raw.commit()
    name = world.project["name"]
    res = client.put(
        f"/api/v1/projects/{name}/files/.anton/artifacts/raced/index.html", json={"content": "x"},
        headers=_h(world.org, BOB),
    )
    assert res.status_code == 404, res.text
    assert not (Path(world.project["path"]) / ".anton" / "artifacts" / "raced").exists()
    assert _owner_row(world, "raced").created_by_id == CAROL

# ── round 4: owner records stay true to the folders ─────────────────────────


def _owner_row(world: World, slug: str, project_id: str | None = None):
    from cowork.services.artifact_ownership import artifact_resource_key

    with Session(_engine()) as raw:
        return raw.exec(select(SharedResourceAttribution).where(
            SharedResourceAttribution.resource_key == artifact_resource_key(UUID(project_id or world.pid), slug)
        )).first()


def _backdate(world: World, slug: str, minutes: int) -> None:
    from datetime import datetime, timedelta, timezone

    from cowork.services.artifact_ownership import artifact_resource_key

    with Session(_engine()) as raw:
        row = raw.exec(select(SharedResourceAttribution).where(
            SharedResourceAttribution.resource_key == artifact_resource_key(UUID(world.pid), slug)
        )).one()
        row.created_at = datetime.now(timezone.utc) - timedelta(minutes=minutes)
        raw.add(row)
        raw.commit()


def test_a_delete_by_name_confirms_nothing_to_a_non_owner(client, world):
    admin = {**_h(world.org, CAROL), "X-User-Roles": "manage-organization"}
    for headers in (_h(world.org, BOB), admin):
        res = client.delete(f"/api/v1/artifacts/only-me?project_id={world.pid}", headers=headers)
        assert res.status_code == 404, res.text
    assert (Path(world.project["path"]) / ".anton" / "artifacts" / "only-me").is_dir()


def _give_back(client, world: World, slug: str):
    return client.post(
        f"/api/v1/projects/{world.pid}/artifacts/{slug}/remove", json={"action": "return"}, headers=_h(world.org, ALICE)
    )


def test_a_given_back_artifact_stays_its_owners(client, world, mindshub):
    """The owner record moves with the folder, so Bob keeps seeing his
    artifact in his own project and nobody else gains it."""
    _artifact(world.org, world.project, BOB, "bobs-chart", published=True)
    res = _give_back(client, world, "bobs-chart")
    assert res.status_code == 200, res.text
    dest = res.json()["moved_to_project_id"]

    def listed(user):
        got = client.get(f"/api/v1/artifacts/?project_id={dest}", headers=_h(world.org, user))
        return {card["slug"] for card in got.json()} if got.status_code == 200 else set()

    assert "bobs-chart" in listed(BOB)
    assert "bobs-chart" not in listed(ALICE) and "bobs-chart" not in listed(CAROL)
    assert _owner_row(world, "bobs-chart") is None
    assert _owner_row(world, "bobs-chart", project_id=dest).created_by_id == BOB


def test_a_failed_owner_move_leaves_the_folder_and_its_owner_in_place(client, world, monkeypatch):
    from cowork.services import artifact_ownership

    def fails(*_a, **_kw):
        raise RuntimeError("database gone")

    _artifact(world.org, world.project, BOB, "bobs-chart", published=True)
    monkeypatch.setattr(artifact_ownership, "rekey_artifact_owner", fails)
    # The owner record never left, so nothing moved: try again later.
    assert _give_back(client, world, "bobs-chart").status_code == 503

    assert (Path(world.project["path"]) / ".anton" / "artifacts" / "bobs-chart").is_dir()
    assert _owner_row(world, "bobs-chart").created_by_id == BOB


async def test_a_reviewers_doc_stream_ends_once_they_may_no_longer_see_it(client, world, mindshub, monkeypatch):
    """The stream re-runs the real lookup: a 404 once the rule drops Bob ends
    it, while any other failure keeps it open."""
    from starlette.requests import Request

    from cowork.api.v1.endpoints import docs

    made = client.post(
        "/api/v1/docs/", json={"projectId": world.pid, "title": "Plan", "markdown": "Body."}, headers=_h(world.org, ALICE)
    )
    assert made.status_code == 200, made.text
    doc_id = made.json()["card"]["id"]
    key = f"artifact/{UUID(doc_id)}"
    with Session(_engine()) as raw:
        raw.add(ArtifactIdentity(org_id=world.org, local_artifact_id=UUID(doc_id).hex, owner_keycloak_id=ALICE,
                                 canonical_artifact_id=key))
        raw.commit()
    mindshub.rules[key] = [BOB]
    monkeypatch.setattr(docs, "_RECHECK_S", 0.0)
    monkeypatch.setattr(docs, "_POLL_S", 0.01)

    async def connected():
        return {"type": "http.request", "body": b"", "more_body": True}

    bob = TenantScope(org_mode=True, org_id=world.org, user_id=BOB)
    response = await docs.doc_events(world.pid, doc_id, Request({"type": "http", "headers": []}, connected), bob)
    frames = response.body_iterator
    assert "doc.ready" in await frames.__anext__()

    real_resolve = docs._resolve

    async def flaky(*args, **kwargs):
        raise RuntimeError("file store busy")

    monkeypatch.setattr(docs, "_resolve", flaky)
    # A failed check keeps the stream open: nothing ends it within a few polls.
    pending = asyncio.ensure_future(frames.__anext__())
    await asyncio.sleep(0.2)
    assert not pending.done()
    monkeypatch.setattr(docs, "_resolve", real_resolve)
    mindshub.rules.pop(key)
    artifact_visibility.clear_answers()
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(pending, timeout=5)


def test_a_project_delete_stops_when_a_members_artifact_cant_be_given_back(client, world, monkeypatch):
    """Bob's folder can't move and his owner record can't go back: the
    delete answers 503 and takes nothing with it."""
    from cowork.services import artifact_ownership, task_objects

    _artifact(world.org, world.project, BOB, "bobs-chart", published=True)
    real = artifact_ownership.rekey_artifact_owner
    calls = []

    def first_only(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            return real(*args, **kwargs)
        raise RuntimeError("database gone")

    def refuse(*_a, **_kw):
        raise PermissionError("read-only store")

    monkeypatch.setattr(artifact_ownership, "rekey_artifact_owner", first_only)
    monkeypatch.setattr(task_objects.shutil, "move", refuse)
    res = client.delete(f"/api/v1/projects/{world.pid}", headers=_h(world.org, ALICE))

    assert res.status_code == 503, res.text
    assert (Path(world.project["path"]) / ".anton" / "artifacts" / "bobs-chart").is_dir()
    assert client.get(f"/api/v1/artifacts/?project_id={world.pid}", headers=_h(world.org, ALICE)).status_code == 200


def test_a_retried_delete_refuses_a_folder_whose_owner_record_was_lost(client, world, monkeypatch):
    """After a lost owner record Bob's folder is ownerless: the retry answers
    409 rather than deleting it, until an org admin forces the delete."""
    from cowork.services import artifact_ownership, task_objects

    _artifact(world.org, world.project, BOB, "bobs-chart", published=True)
    real = artifact_ownership.rekey_artifact_owner
    calls = []

    def first_only(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            return real(*args, **kwargs)
        raise RuntimeError("database gone")

    def refuse(*_a, **_kw):
        raise PermissionError("read-only store")

    with monkeypatch.context() as broken:
        broken.setattr(artifact_ownership, "rekey_artifact_owner", first_only)
        broken.setattr(task_objects.shutil, "move", refuse)
        assert client.delete(f"/api/v1/projects/{world.pid}", headers=_h(world.org, ALICE)).status_code == 503
    folder = Path(world.project["path"]) / ".anton" / "artifacts" / "bobs-chart"
    assert _owner_row(world, "bobs-chart") is None and folder.is_dir()

    retry = client.delete(f"/api/v1/projects/{world.pid}", headers=_h(world.org, ALICE))
    assert retry.status_code == 409, retry.text
    assert "no recorded owner" in retry.json()["detail"]
    # Force is an org admin's alone: the project's owner can't use it.
    assert client.delete(f"/api/v1/projects/{world.pid}?force=true", headers=_h(world.org, ALICE)).status_code == 409
    assert folder.is_dir()
    import cowork.principal

    monkeypatch.setattr(cowork.principal, "can_manage_org", lambda _principal: True)
    assert client.delete(f"/api/v1/projects/{world.pid}", headers=_h(world.org, ALICE)).status_code == 409
    forced = client.delete(f"/api/v1/projects/{world.pid}?force=true", headers=_h(world.org, ALICE))
    assert forced.status_code == 204, forced.text


def test_a_task_move_that_loses_an_owner_record_answers_503(client, world, monkeypatch):
    """The real move: Alice's task carries her artifact, whose folder can't
    move and whose owner record can't come back; the move answers 503 and
    the conversation stays where it was."""
    from cowork.models.task_object import TaskObject
    from cowork.services import artifact_ownership, task_objects
    from cowork.services.task_objects import KIND_ARTIFACT

    made = client.post("/api/v1/conversations/", json={"topic": "t", "projectId": world.pid}, headers=_h(world.org, ALICE))
    assert made.status_code in (200, 201), made.text
    conversation_id = made.json()["id"]
    with Session(_engine()) as raw:
        raw.add(TaskObject(conversation_id=UUID(conversation_id), project_id=UUID(world.pid), kind=KIND_ARTIFACT,
                           ref="only-me"))
        raw.commit()
    other = client.post("/api/v1/projects/", json={"name": f"p-{uuid4().hex[:6]}"}, headers=_h(world.org, ALICE)).json()
    real = artifact_ownership.rekey_artifact_owner
    calls = []

    def first_only(*args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            return real(*args, **kwargs)
        raise RuntimeError("database gone")

    def refuse(*_a, **_kw):
        raise PermissionError("read-only store")

    monkeypatch.setattr(artifact_ownership, "rekey_artifact_owner", first_only)
    monkeypatch.setattr(task_objects.shutil, "move", refuse)
    res = client.post(
        f"/api/v1/conversations/{conversation_id}/move", json={"projectId": other["id"]}, headers=_h(world.org, ALICE)
    )
    assert res.status_code == 503, res.text
    assert (Path(world.project["path"]) / ".anton" / "artifacts" / "only-me").is_dir()
    with Session(_engine()) as raw:
        from cowork.models.conversation import Conversation

        assert str(raw.get(Conversation, UUID(conversation_id)).project_id) == world.pid


async def test_ids_mindshub_could_not_decide_are_denied_and_never_cached(mindshub):
    """check-batch's `unavailable` lists ids it couldn't decide: denied for
    this request, asked again the next."""
    mindshub.rules["artifact/a"] = "org"
    mindshub.rules["artifact/b"] = "org"
    mindshub.undecided = {"artifact/b"}
    assert await artifact_visibility.sharing_allows_many(["artifact/a", "artifact/b"], SCOPE) == {"artifact/a"}
    mindshub.undecided = set()
    assert await artifact_visibility.sharing_allows_many(["artifact/a", "artifact/b"], SCOPE) == {"artifact/a", "artifact/b"}
    assert [body.get("artifact_ids") for _path, body in mindshub.calls][-1] == ["artifact/b"]


def test_a_sharing_save_gives_back_everyone_else_when_one_owner_record_is_lost(client, world, monkeypatch):
    """Bob and Carol are taken out; Bob's give-back loses an owner record:
    Carol's still moves, the share stays saved, and the save answers 503."""
    from cowork.services import project_give_back
    from cowork.services.task_objects import ArtifactOwnerLost

    _share_with(world, users=[BOB, CAROL])
    convs = {}
    for user in (BOB, CAROL):
        made = client.post("/api/v1/conversations/", json={"topic": user, "projectId": world.pid}, headers=_h(world.org, user))
        assert made.status_code in (200, 201), made.text
        convs[user] = made.json()["id"]
    real = project_give_back.give_back_conversation

    def lost_for_bob(service, conversation, source, dest):
        if str(conversation.id) == convs[BOB]:
            raise ArtifactOwnerLost("lost")
        return real(service, conversation, source, dest)

    monkeypatch.setattr(project_give_back, "give_back_conversation", lost_for_bob)
    res = client.put(f"/api/v1/projects/{world.pid}/sharing", json={"allowed_user_ids": []}, headers=_h(world.org, ALICE))

    assert res.status_code == 503, res.text
    from cowork.models.conversation import Conversation

    with Session(_engine()) as raw:
        assert str(raw.get(Conversation, UUID(convs[BOB])).project_id) == world.pid
        assert str(raw.get(Conversation, UUID(convs[CAROL])).project_id) != world.pid
        row = raw.exec(select(ProjectAccess).where(ProjectAccess.project_id == UUID(world.pid))).one()
        assert not row.org_allowed and row.allowed_user_ids == []


def _share_with(world: World, *, users) -> None:
    with Session(_engine()) as raw:
        row = raw.exec(select(ProjectAccess).where(ProjectAccess.project_id == UUID(world.pid))).one()
        row.org_allowed = False
        row.allowed_user_ids = list(users)
        raw.add(row)
        raw.commit()



async def test_a_retryable_denial_is_never_cached(mindshub):
    """check/'s `retryable` marks a denial from an outage: the next ask, a
    list's batch included, goes to MindsHub again."""
    mindshub.rules["artifact/a"] = "org"
    mindshub.retryable = {"artifact/a"}
    assert await artifact_visibility.sharing_allows("artifact/a", SCOPE) is False
    mindshub.retryable = set()
    assert await artifact_visibility.sharing_allows_many(["artifact/a"], SCOPE) == {"artifact/a"}
    assert mindshub.checked() == ["check", "check-batch"]


def test_a_sharing_save_still_tells_the_people_it_added_when_a_record_is_lost(client, world, monkeypatch):
    from _org_sharing import mindshub_sharing_answers
    from cowork.models.notice import Notice
    from cowork.services import project_give_back
    from cowork.services.task_objects import ArtifactOwnerLost

    mindshub_sharing_answers(monkeypatch)
    _share_with(world, users=[BOB])
    made = client.post("/api/v1/conversations/", json={"topic": "b", "projectId": world.pid}, headers=_h(world.org, BOB))
    assert made.status_code in (200, 201), made.text

    def lost(*_a, **_kw):
        raise ArtifactOwnerLost("lost")

    monkeypatch.setattr(project_give_back, "give_back_conversation", lost)
    res = client.put(
        f"/api/v1/projects/{world.pid}/sharing", json={"allowed_user_ids": [CAROL], "notify": True},
        headers=_h(world.org, ALICE),
    )
    assert res.status_code == 503, res.text
    with Session(_engine()) as raw:
        notices = raw.exec(select(Notice).where(Notice.org_id == world.org)).all()
    assert {n.user_id for n in notices} == {CAROL}


# ── round 9 ─────────────────────────────────────────────────────────────────


def _channel_conversation(world: World):
    from cowork.models.conversation import Conversation

    with Session(_engine()) as raw:
        conversation = Conversation(topic="slack", project_id=UUID(world.pid), org_id=world.org, created_by=None)
        raw.add(conversation)
        raw.commit()
        return conversation.id


def _binding(world: World, *, creator: str, conversation_id=None, group: str | None = None):
    from cowork.models.channel import ChannelBinding

    with Session(_engine()) as raw:
        binding = ChannelBinding(
            channel_type="slack", external_group_id=group or uuid4().hex, org_id=world.org, created_by=creator,
            anton_conversation_id=conversation_id, anton_project_id=UUID(world.pid),
        )
        raw.add(binding)
        raw.commit()
        return binding.id


def test_a_channel_turns_artifacts_belong_to_the_bindings_creator(world):
    """A channel conversation has no creator: its turn end records the member
    who set up the binding routing into it, a server-written row."""
    from cowork.db.scoped import ScopedSession
    from cowork.handlers.responses import ResponsesHandler
    from cowork.models.channel import ChannelSession

    pinned, served, nobody = (_channel_conversation(world) for _ in range(3))
    _binding(world, creator=BOB, conversation_id=pinned)
    binding_id = _binding(world, creator=CAROL)
    with Session(_engine()) as raw:
        raw.add(ChannelSession(binding_id=binding_id, external_session_key="s", anton_session_id=str(served)))
        raw.commit()
    scope = TenantScope(org_mode=True, org_id=world.org)
    with Session(_engine()) as raw:
        session = ScopedSession(raw, scope)
        creators = {c: ResponsesHandler._remote_artifacts_context(session, c).creator for c in (pinned, served, nobody)}
    assert creators == {pinned: BOB, served: CAROL, nobody: None}


def test_a_channel_conversation_two_creators_route_into_has_no_owner(world):
    from cowork.db.scoped import ScopedSession
    from cowork.services.channels import channel_artifact_owner

    conversation = _channel_conversation(world)
    _binding(world, creator=BOB, conversation_id=conversation)
    _binding(world, creator=CAROL, conversation_id=conversation)
    with Session(_engine()) as raw:
        assert channel_artifact_owner(ScopedSession(raw, TenantScope(org_mode=True, org_id=world.org)), conversation) is None


def _turn_end(world: World, slugs, creator: str, started_at):
    from cowork.db.scoped import ScopedSession
    from cowork.services.task_objects import record_new_artifacts

    with Session(_engine()) as raw:
        record_new_artifacts(
            ScopedSession(raw, TenantScope(org_mode=True, org_id=world.org, user_id=creator)),
            conversation_id=uuid4(), project_id=UUID(world.pid), slugs=list(slugs), creator=creator,
            turn_started_at=started_at,
        )


def _set_stamps(world: World, slug: str, **stamps) -> None:
    from cowork.services.artifact_ownership import artifact_resource_key

    with Session(_engine()) as raw:
        row = raw.exec(select(SharedResourceAttribution).where(
            SharedResourceAttribution.resource_key == artifact_resource_key(UUID(world.pid), slug)
        )).one()
        for field, value in stamps.items():
            setattr(row, field, value)
        raw.add(row)
        raw.commit()


def _clock(world: World):
    from cowork.db.scoped import ScopedSession
    from cowork.services.artifact_ownership import turn_clock

    with Session(_engine()) as raw:
        return turn_clock(ScopedSession(raw, TenantScope(org_mode=True, org_id=world.org)))


def test_a_turn_end_replaces_a_row_older_than_the_turn(world, caplog):
    """Alice's `only-me` was removed outside the server and her row stayed;
    Bob's turn made a new `only-me` after that row: it is his."""
    import logging
    import shutil
    from datetime import timedelta

    shutil.rmtree(Path(world.project["path"]) / ".anton" / "artifacts" / "only-me")
    started = _clock(world)
    _set_stamps(world, "only-me", created_at=started - timedelta(hours=1), modified_at=started - timedelta(hours=1))
    with caplog.at_level(logging.WARNING):
        _turn_end(world, ["only-me"], BOB, started)
    assert _owner_row(world, "only-me").created_by_id == BOB
    assert [r for r in caplog.records if getattr(r, "event", None) == "artifact_owner_replaced_stale"]


def test_a_turn_end_keeps_a_row_moved_in_during_the_turn(world):
    """A task move brought Alice's folder in after the turn began (rekey
    stamps modified_at): first writer wins."""
    from datetime import timedelta

    started = _clock(world)
    _set_stamps(world, "only-me", created_at=started - timedelta(hours=1), modified_at=started + timedelta(seconds=5))
    _turn_end(world, ["only-me"], BOB, started)
    assert _owner_row(world, "only-me").created_by_id == ALICE


def test_a_folder_in_the_turns_before_snapshot_is_never_claimed_again(world):
    """The slug was there when the turn began, so the turn end never names it,
    however old its row."""
    from datetime import timedelta

    from cowork.services.task_objects import snapshot_artifact_state, turn_artifact_changes

    base = Path(world.project["path"]) / ".anton" / "artifacts"
    started = _clock(world)
    before, before_mtimes = snapshot_artifact_state(base)
    _set_stamps(world, "only-me", created_at=started - timedelta(hours=1), modified_at=started - timedelta(hours=1))
    changes = turn_artifact_changes(
        conversation_id=uuid4(), artifacts_base=base, before=before, before_mtimes=before_mtimes,
    )
    assert "only-me" not in changes.created
    _turn_end(world, changes.created, BOB, started)
    assert _owner_row(world, "only-me").created_by_id == ALICE


def test_a_private_copy_with_the_same_id_never_shares_the_originals_allow(client, world, mindshub):
    """Bob's agent copies Alice's `named-carol` (shared with Carol), keeping
    its id: Carol lists the original only."""
    import shutil

    from cowork.services.artifact_ownership import artifact_resource_key
    from cowork.services.shared_resources import ARTIFACT

    base = Path(world.project["path"]) / ".anton" / "artifacts"
    shutil.copytree(base / "named-carol", base / "bobs-copy")
    with Session(_engine()) as raw:
        raw.add(SharedResourceAttribution(
            org_id=world.org, resource_kind=ARTIFACT, resource_key=artifact_resource_key(UUID(world.pid), "bobs-copy"),
            created_by_id=BOB, updated_by_id=BOB,
        ))
        raw.commit()
    listed = _listed(client, world, CAROL)
    assert "named-carol" in listed and "bobs-copy" not in listed


async def test_chunks_past_the_deadline_are_cancelled_and_awaited(monkeypatch):
    """A batch still out at the deadline is cancelled and awaited, so no task
    is left pending, and it counts as none allowed."""
    settings = SETTINGS.model_copy(update={"artifact_visibility_batch_timeout_seconds": 0.05})
    monkeypatch.setattr(artifact_visibility, "TurnQueueSettings", lambda: settings)

    async def hangs(_request):
        await asyncio.sleep(10)
        return httpx.Response(200, json={"allowed": []})

    before = asyncio.all_tasks()
    async with httpx.AsyncClient(transport=httpx.MockTransport(hangs)) as http:
        assert await artifact_visibility.sharing_allows_many(["artifact/a"], SCOPE, client=http) == set()
    assert not [task for task in asyncio.all_tasks() - before if not task.done()]
