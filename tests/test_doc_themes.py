"""A person's saved doc themes: each person's own in every mode, one name each whatever its case, at most 50."""
from __future__ import annotations

from uuid import UUID

import pytest
from sqlalchemy import delete

from cowork.db.personal_resources import ALL_PERSONAL_RESOURCES, PersonalResource
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession, TenantScope
from cowork.db.session import get_open_session
from cowork.models.doc_theme import DocTheme
from cowork.models.skill_user_setting import LOCAL_PERSON_ID
from cowork.principal import personal_partition_id
from cowork.services.doc_themes import DocThemeRefusal, DocThemeService, theme_owner_id

ORG = "0e5a1c3d-7b2f-4e8a-9c1d-3f5a7b9c1d2e"
OTHER_ORG = "1f6b2d4e-8c3a-4f9b-8d2e-4a6b8c0d2e3f"
DEPLOYMENT = "5f0c7d2e-8b1a-4c3e-9d4f-2a6b8c0e1f3a"
ALICE = "11111111-1111-4111-8111-111111111111"
BOB = "22222222-2222-4222-8222-222222222222"
SETTINGS_SHARED = ALL_PERSONAL_RESOURCES - {PersonalResource.SETTINGS}


def _org(user: str | None, org: str = ORG) -> TenantScope:
    return TenantScope(org_mode=True, org_id=org, user_id=user)


def _personal(user: str | None, *, sub: str = ALICE, resources=ALL_PERSONAL_RESOURCES) -> TenantScope:
    return TenantScope(personal=True, org_id=personal_partition_id(DEPLOYMENT, sub), user_id=user,
                       personal_resources=resources)


def _theme(name: str, **overrides) -> dict:
    return {"name": name, "font": "inter", "text": "#e6e6e6", "background": "#1e1f22", "pageWidth": 760,
            "tabs": "left", **overrides}


@pytest.fixture
def service():
    """One service per scope, each on its own session, as each request has
    one: a raw session refuses a second partition once it carries one."""
    sessions: dict[TenantScope, ScopedSession] = {}

    def for_scope(scope: TenantScope) -> DocThemeService:
        if scope not in sessions:
            sessions[scope] = ScopedSession(get_open_session(), scope)
        return DocThemeService(sessions[scope])

    try:
        yield for_scope
    finally:
        for session in sessions.values():
            session.close()
        with get_open_session() as raw:
            raw.exec(delete(DocTheme))
            raw.commit()


def _names(service: DocThemeService) -> list[str]:
    return [row.name for row in service.list_themes()]


def _refused(call, code: str, status: int) -> None:
    with pytest.raises(DocThemeRefusal) as err:
        call()
    assert (err.value.code, err.value.status) == (code, status)


def test_the_owner_is_the_scopes_person_else_the_desktops_one_person():
    assert theme_owner_id(None) == LOCAL_PERSON_ID
    assert theme_owner_id(LOCAL_SCOPE) == LOCAL_PERSON_ID
    assert theme_owner_id(_org(ALICE)) == UUID(ALICE)
    assert theme_owner_id(_personal(ALICE)) == UUID(ALICE)
    assert theme_owner_id(_personal(ALICE, resources=SETTINGS_SHARED)) == UUID(ALICE)


def test_a_partitioned_scope_with_no_person_has_no_themes_and_can_save_none(service):
    for scope in (_org(None), _personal(None)):
        assert theme_owner_id(scope) is None
        assert service(scope).list_themes() == []
        _refused(lambda: service(scope).create(_theme("Ocean")), "no_person", 403)
        _refused(lambda: service(scope).update(str(UUID(int=5)), _theme("Ocean")), "no_person", 403)
        _refused(lambda: service(scope).delete(str(UUID(int=5))), "no_person", 403)


def test_the_desktop_keeps_its_themes_as_its_one_person_with_no_org(service):
    desktop = service(LOCAL_SCOPE)
    first = desktop.create(_theme("Ocean", text="#E6E6E6", extra="x"))
    desktop.create(_theme("Paper", text="#1f2328", background="#ffffff", tabs="top"))
    assert (first.user_id, first.org_id, first.text, first.page_width) == (LOCAL_PERSON_ID, None, "#e6e6e6", 760)
    assert _names(desktop) == ["Ocean", "Paper"]
    desktop.delete(str(first.id))
    assert _names(desktop) == ["Paper"]


def test_in_org_mode_each_person_sees_and_deletes_only_their_own(service):
    alice, bob = service(_org(ALICE)), service(_org(BOB))
    mine = alice.create(_theme("Ocean"))
    bob.create(_theme("Ocean"))  # the same name is another person's own
    assert mine.org_id == UUID(ORG)
    assert _names(alice) == ["Ocean"] and _names(bob) == ["Ocean"]
    assert service(_org(ALICE, OTHER_ORG)).list_themes() == []
    _refused(lambda: bob.delete(str(mine.id)), "not_found", 404)
    _refused(lambda: bob.update(str(mine.id), _theme("Sea")), "not_found", 404)
    assert _names(alice) == ["Ocean"]


@pytest.mark.parametrize("resources, org_id", [
    (SETTINGS_SHARED, None),
    (ALL_PERSONAL_RESOURCES, UUID(personal_partition_id(DEPLOYMENT, ALICE))),
])
def test_on_a_trusted_identity_deployment_each_person_sees_only_their_own(service, resources, org_id):
    alice = service(_personal(ALICE, resources=resources))
    bob = service(_personal(BOB, sub=BOB, resources=resources))
    mine = alice.create(_theme("Ocean"))
    bob.create(_theme("Ocean"))
    assert mine.org_id == org_id
    assert _names(alice) == ["Ocean"] and _names(bob) == ["Ocean"]
    _refused(lambda: bob.delete(str(mine.id)), "not_found", 404)


@pytest.mark.parametrize("first, second", [("Ocean", " ocean "), ("Été", "ÉTÉ"), ("Straße", "STRASSE")])
def test_a_name_the_person_already_uses_in_any_case_is_taken(service, first, second):
    desktop = service(LOCAL_SCOPE)
    desktop.create(_theme(first))
    _refused(lambda: desktop.create(_theme(second)), "name_taken", 409)
    assert _names(desktop) == [first]


@pytest.mark.parametrize("name", ["Default", "light", " DARK ", "custom"])
def test_a_built_in_themes_name_and_custom_are_reserved(service, name):
    _refused(lambda: service(LOCAL_SCOPE).create(_theme(name)), "name_reserved", 409)


def test_overwriting_a_theme_keeps_its_id_and_its_place(service):
    desktop = service(LOCAL_SCOPE)
    ocean = desktop.create(_theme("Ocean"))
    desktop.create(_theme("Paper"))
    ident, created = ocean.id, ocean.created_at
    row = desktop.update(str(ident), _theme("OCEAN", font="mono", text="#FFFFFF", pageWidth=0, tabs="top"))
    assert (row.id, row.created_at) == (ident, created)
    assert (row.name, row.name_key, row.font, row.text, row.page_width, row.tabs) == (
        "OCEAN", "ocean", "mono", "#ffffff", 0, "top")
    assert _names(desktop) == ["OCEAN", "Paper"]


def test_an_overwrite_takes_neither_a_reserved_name_nor_another_themes(service):
    desktop = service(LOCAL_SCOPE)
    ident = str(desktop.create(_theme("Ocean")).id)
    desktop.create(_theme("Paper"))
    _refused(lambda: desktop.update(ident, _theme("paper", font="mono")), "name_taken", 409)
    _refused(lambda: desktop.update(ident, _theme("Dark", font="mono")), "name_reserved", 409)
    _refused(lambda: desktop.update(ident, _theme("Ocean", pageWidth=1)), "invalid_theme", 422)
    assert [(row.name, row.font) for row in desktop.list_themes()] == [("Ocean", "inter"), ("Paper", "inter")]


def test_overwriting_a_theme_deleted_meanwhile_is_not_found(service, monkeypatch):
    desktop = service(LOCAL_SCOPE)
    ident = desktop.create(_theme("Ocean")).id
    find = DocThemeService._find

    def find_then_lose(self, theme_id):
        row = find(self, theme_id)
        with get_open_session() as other:
            other.exec(delete(DocTheme).where(DocTheme.id == ident))
            other.commit()
        return row

    monkeypatch.setattr(DocThemeService, "_find", find_then_lose)
    _refused(lambda: desktop.update(str(ident), _theme("Ocean", font="mono")), "not_found", 404)


def test_at_the_limit_a_theme_can_still_be_overwritten(service):
    desktop = service(LOCAL_SCOPE)
    ids = [str(desktop.create(_theme(f"Theme {n}")).id) for n in range(50)]
    assert desktop.update(ids[0], _theme("Theme 0", font="mono")).font == "mono"


def test_a_person_keeps_at_most_fifty_themes(service):
    desktop = service(LOCAL_SCOPE)
    for n in range(50):
        desktop.create(_theme(f"Theme {n}"))
    _refused(lambda: desktop.create(_theme("One more")), "limit_reached", 409)
    assert len(desktop.list_themes()) == 50


def test_an_invalid_theme_is_refused_and_saves_nothing(service):
    desktop = service(LOCAL_SCOPE)
    with pytest.raises(DocThemeRefusal) as err:
        desktop.create(_theme("Ocean", background=None))
    assert (err.value.code, err.value.status) == ("invalid_theme", 422)
    assert "both" in err.value.message
    assert desktop.list_themes() == []


@pytest.mark.parametrize("theme_id", ["not-a-uuid", str(UUID(int=7))])
def test_an_unknown_id_is_not_found(service, theme_id):
    _refused(lambda: service(LOCAL_SCOPE).delete(theme_id), "not_found", 404)
    _refused(lambda: service(LOCAL_SCOPE).update(theme_id, _theme("Ocean")), "not_found", 404)


# ---------------------------------------------------------------- over HTTP


@pytest.fixture
def client(monkeypatch, service):
    from fastapi.testclient import TestClient

    from cowork.common.settings.app_settings import get_app_settings
    from cowork.server import create_app

    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    yield TestClient(create_app())
    get_app_settings.cache_clear()


def test_save_list_overwrite_and_delete_over_http(client):
    res = client.post("/api/v1/doc-themes/", json=_theme("Ocean", text="#E6E6E6", tabs="right", extra="x"))
    assert res.status_code == 201, res.text
    saved = res.json()
    assert {k: v for k, v in saved.items() if k not in ("id", "createdAt")} == {
        "name": "Ocean", "font": "inter", "text": "#e6e6e6", "background": "#1e1f22", "pageWidth": 760, "tabs": "right",
    }
    client.post("/api/v1/doc-themes/", json=_theme("Paper"))
    assert [t["name"] for t in client.get("/api/v1/doc-themes/").json()] == ["Ocean", "Paper"]

    put = client.put(f"/api/v1/doc-themes/{saved['id']}", json=_theme("Ocean", font="mono"))
    assert put.status_code == 200 and put.json() == {**saved, "font": "mono", "tabs": "left"}
    assert [t["font"] for t in client.get("/api/v1/doc-themes/").json()] == ["mono", "inter"]

    assert client.delete(f"/api/v1/doc-themes/{saved['id']}").status_code == 204
    assert [t["name"] for t in client.get("/api/v1/doc-themes/").json()] == ["Paper"]
    gone = client.delete(f"/api/v1/doc-themes/{saved['id']}")
    assert gone.status_code == 404 and gone.json()["detail"]["code"] == "not_found"


def _detail(res, status: int) -> dict:
    assert res.status_code == status, res.text
    return res.json()["detail"]


def test_http_refusals_carry_a_code_and_a_message(client):
    invalid = _detail(client.post("/api/v1/doc-themes/", json=_theme("Ocean", pageWidth=True)), 422)
    assert invalid["code"] == "invalid_theme" and "pageWidth" in invalid["message"]
    assert _detail(client.post("/api/v1/doc-themes/", json=_theme("dark")), 409)["code"] == "name_reserved"
    assert client.post("/api/v1/doc-themes/", json=_theme("Ocean")).status_code == 201
    taken = _detail(client.post("/api/v1/doc-themes/", json=_theme("OCEAN")), 409)
    assert taken["code"] == "name_taken" and "OCEAN" in taken["message"]
    assert _detail(client.delete("/api/v1/doc-themes/not-a-uuid"), 404)["code"] == "not_found"


def test_a_body_that_is_not_an_object_gets_fastapis_own_422(client):
    res = client.post("/api/v1/doc-themes/", json=["not", "a", "theme"])
    assert res.status_code == 422 and isinstance(res.json()["detail"], list)


def test_the_routes_answer_403_and_an_empty_list_to_a_scope_with_no_person(service):
    from fastapi import HTTPException

    from cowork.api.v1.endpoints import doc_themes

    scoped = service(_org(None)).session
    assert doc_themes.list_doc_themes(scoped) == []
    for call in (lambda: doc_themes.save_doc_theme(scoped, _theme("Ocean")),
                 lambda: doc_themes.overwrite_doc_theme(str(UUID(int=5)), scoped, _theme("Ocean")),
                 lambda: doc_themes.delete_doc_theme(str(UUID(int=5)), scoped)):
        with pytest.raises(HTTPException) as err:
            call()
        assert err.value.status_code == 403 and err.value.detail["code"] == "no_person"
