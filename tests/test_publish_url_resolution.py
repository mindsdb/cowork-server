"""Publishing resolves to the prod publish host, not to the retired 4nton.ai.

view.mindshub.ai serves the same publishing API as 4nton.ai, and 4nton.ai is
being retired for publishing. A prod (or unknown) provider endpoint falls back
to view.mindshub.ai, and a 4nton.ai URL from the environment or a saved
setting is replaced by it. Non-prod endpoints keep their own api host.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from pydantic import SecretStr

from cowork import app_secret
from cowork.api.v1.endpoints import artifacts as artifact_routes
from cowork.api.v1.endpoints import publish as publish_routes
from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.user_settings import UserSettings, get_user_settings, use_settings_scope
from cowork.db.scoped import LOCAL_SCOPE, TenantScope
from cowork.db.session import get_open_session
from cowork.models.setting import Setting
from cowork.services import artifacts, publish
from cowork.services.artifact_autopublish import org_publish_context
from cowork.services.artifacts import ProjectArtifacts
from cowork.services.providers import normalize_publish_url, publish_url_for_endpoint
from cowork.services.published_page_ownership import protects_publisher
from _self_hosted import enable_self_hosted
from tests._launch_handoff import GOOD


def _settings(*, publish_url: str = "", minds_url: str = "https://api.mindshub.ai/v1"):
    return SimpleNamespace(
        openai_base_url="",
        minds_url=minds_url,
        minds_api_key=SecretStr("mdb_key"),
        publish_url=publish_url,
    )


@pytest.mark.parametrize(
    "endpoint, expected",
    [
        ("https://api.mindshub.ai/v1", "https://view.mindshub.ai"),
        ("https://mdb.ai", "https://view.mindshub.ai"),
        ("", "https://view.mindshub.ai"),
        (None, "https://view.mindshub.ai"),
        ("https://api.staging.mindshub.ai/v1", "https://api.staging.mindshub.ai"),
        ("https://api.dev.mindshub.ai/v1", "https://api.dev.mindshub.ai"),
    ],
)
def test_publish_url_for_endpoint(endpoint, expected):
    assert publish_url_for_endpoint(endpoint) == expected


@pytest.mark.parametrize(
    "url",
    ["https://4nton.ai", "https://4nton.ai/", "http://4nton.ai", "https://4NTON.AI", "https://4nton.ai."],
)
def test_the_legacy_host_is_replaced(url):
    assert normalize_publish_url(url) == "https://view.mindshub.ai"


@pytest.mark.parametrize(
    "url",
    [
        "https://view.mindshub.ai",
        "https://api.staging.mindshub.ai",
        "http://publisher-api:8081",
        # Lookalikes and subdomains are not the publish host.
        "https://4nton.ai.customer.example",
        "https://cw-abc.4nton.ai",
        "",
        # `.hostname` raises on an unbalanced bracket.
        "http://[publisher",
    ],
)
def test_other_urls_are_kept(url):
    assert normalize_publish_url(url) == url


# (ANTON_PUBLISH_URL, publish_url setting, provider endpoint) -> publish URL.
# An empty ANTON_PUBLISH_URL reads as unset.
@pytest.mark.parametrize(
    "env_url, setting_url, minds_url, expected",
    [
        pytest.param("", "", "https://api.mindshub.ai/v1", "https://view.mindshub.ai", id="prod-default"),
        pytest.param("", "https://4nton.ai", "https://api.mindshub.ai/v1", "https://view.mindshub.ai", id="saved-legacy-setting"),
        pytest.param("https://4nton.ai", "", "https://api.mindshub.ai/v1", "https://view.mindshub.ai", id="legacy-env"),
        pytest.param(
            "http://publisher-api:8081", "https://4nton.ai", "https://api.mindshub.ai/v1", "http://publisher-api:8081",
            id="operator-override",
        ),
        pytest.param("", "", "https://api.staging.mindshub.ai/v1", "https://api.staging.mindshub.ai", id="staging-endpoint"),
        pytest.param(
            "", "http://publisher-api:8081", "https://api.mindshub.ai/v1", "http://publisher-api:8081", id="saved-setting",
        ),
    ],
)
def test_resolve_publish_endpoint(monkeypatch, env_url, setting_url, minds_url, expected):
    monkeypatch.setenv("ANTON_PUBLISH_URL", env_url)
    _publish_token(monkeypatch, None)
    settings = _settings(publish_url=setting_url, minds_url=minds_url)
    assert publish._resolve_publish_endpoint(settings) == (expected, "mdb_key")


MINDSHUB = "https://api.mindshub.ai/v1"
ROUTED = "http://model-route:8000/v1"
# The key each provider sends without COWORK_PUBLISH_TOKEN: a MindsHub endpoint
# sends its own model key, any other endpoint the MindsHub slot's key.
KEY_WITHOUT_TOKEN = {MINDSHUB: "mindshub_model_key", ROUTED: "mdb_key"}


def _provider_settings(openai_base_url: str):
    return SimpleNamespace(
        openai_base_url=openai_base_url,
        openai_compatible_api_key=SecretStr("mindshub_model_key"),
        openai_api_key=None,
        minds_url="https://minds.invalid",
        minds_api_key=SecretStr("mdb_key"),
        publish_url="",
    )


def _publish_token(monkeypatch, token: SecretStr | None) -> None:
    """AppSettings.publish_token, which COWORK_PUBLISH_TOKEN sets; get_app_settings is cached."""
    monkeypatch.setattr(
        publish, "get_app_settings", lambda: SimpleNamespace(publish_token=token, deployment_kind=None)
    )


@pytest.mark.parametrize("openai_base_url", [MINDSHUB, ROUTED], ids=["mindshub", "routed"])
def test_the_publish_token_replaces_the_provider_key(monkeypatch, openai_base_url):
    monkeypatch.setenv("ANTON_PUBLISH_URL", "http://publisher-api:8081")
    _publish_token(monkeypatch, SecretStr(" mdb_publish_token\n"))

    assert publish._resolve_publish_endpoint(_provider_settings(openai_base_url)) == (
        "http://publisher-api:8081", "mdb_publish_token",
    )


@pytest.mark.parametrize("token", [None, "", "  "], ids=["unset", "empty", "blank"])
@pytest.mark.parametrize("openai_base_url", [MINDSHUB, ROUTED], ids=["mindshub", "routed"])
def test_without_a_publish_token_the_provider_key_is_sent(monkeypatch, openai_base_url, token):
    monkeypatch.setenv("ANTON_PUBLISH_URL", "http://publisher-api:8081")
    _publish_token(monkeypatch, None if token is None else SecretStr(token))

    assert publish._resolve_publish_endpoint(_provider_settings(openai_base_url)) == (
        "http://publisher-api:8081", KEY_WITHOUT_TOKEN[openai_base_url],
    )


@pytest.mark.parametrize(("origin", "expected"), [
    ("https://api.mindshub.ai", "https://view.mindshub.ai"),
    ("https://api.dev.mindshub.ai", "https://api.dev.mindshub.ai"),
    ("https://api.staging.mindshub.ai", "https://api.staging.mindshub.ai"),
    ("https://api-pr-example-7.dev.mindshub.ai", "https://api-pr-example-7.dev.mindshub.ai"),
    ("http://gateway.example.test:8765", "http://gateway.example.test:8765"),
])
def test_desktop_publisher_comes_from_launch(monkeypatch, origin, expected):
    handoff = app_secret.LaunchHandoff.model_validate({**GOOD, "minds_api_origin": origin})
    monkeypatch.setattr(app_secret, "_handoff", handoff)
    monkeypatch.setenv("ANTON_PUBLISH_URL", "https://old.example.test")
    settings = _settings(publish_url="https://saved.example.test", minds_url="https://previous.example.test")
    assert publish._resolve_publish_endpoint(settings) == (expected, "mdb_key")


@pytest.mark.parametrize(("provider", "expected_key"), [
    ("https://inference.example.test:8443/v1", "mindshub_model_key"),
    ("https://inference.example.test/v1", "mdb_key"),
    ("http://inference.example.test:8443/v1", "mdb_key"),
    ("https://api.mindshub.ai/v1", "mdb_key"),
    ("https://unrelated.example.test/v1", "mdb_key"),
    ("http://[", "mdb_key"),
])
def test_desktop_publishing_keeps_provider_keys_on_their_own_origin(private_inference_launch, provider, expected_key):
    assert publish._resolve_publish_endpoint(_provider_settings(provider)) == (private_inference_launch, expected_key)


def test_explicit_default_port_and_default_port_are_the_same_provider_origin(monkeypatch):
    origin = "https://api.staging.mindshub.ai"
    handoff = app_secret.LaunchHandoff.model_validate({**GOOD, "minds_api_origin": origin})
    monkeypatch.setattr(app_secret, "_handoff", handoff)
    assert publish._resolve_publish_endpoint(_provider_settings(origin + ":443/v1")) == (origin, "mindshub_model_key")


# A hosted server publishes only where its deployment says, whatever an organization saved.

ORG_SCOPE = TenantScope(org_mode=True, org_id="org-1", user_id="user-1")
SAVED_PUBLISHER = "http://publisher.internal:8081"


@pytest.fixture
def hosted(org_deployment, monkeypatch):
    monkeypatch.delenv("ANTON_PUBLISH_URL", raising=False)
    monkeypatch.delenv("ENV", raising=False)


@pytest.fixture
def saved_publisher(hosted, isolated_settings_database):
    with get_open_session() as session:
        session.add(Setting(key="publish_url", value=SAVED_PUBLISHER, scope="org", org_id=ORG_SCOPE.org_id))
        session.commit()
    assert get_user_settings(ORG_SCOPE).publish_url == SAVED_PUBLISHER


@pytest.mark.parametrize(("env", "expected"), [
    ("prod", "https://view.mindshub.ai"),
    ("staging", "https://api.staging.mindshub.ai"),
    ("dev", "https://api.dev.mindshub.ai"),
])
@pytest.mark.parametrize("saved", [
    {"publish_url": SAVED_PUBLISHER},
    {"minds_url": "https://api.other.mindshub.ai/v1"},
    {"openai_base_url": "https://api.other.mindshub.ai/v1"},
], ids=["publish-url", "minds-url", "openai-base-url"])
def test_hosted_publishes_at_the_deployments_own_host(hosted, monkeypatch, env, expected, saved):
    monkeypatch.setenv("ENV", env)
    url, _key = publish._resolve_publish_endpoint(UserSettings(**saved))
    assert url == expected


def test_hosted_publishes_where_the_operators_variable_says(hosted, monkeypatch):
    monkeypatch.setenv("ANTON_PUBLISH_URL", "https://publisher.example.test")
    url, _key = publish._resolve_publish_endpoint(_settings(publish_url=SAVED_PUBLISHER))
    assert url == "https://publisher.example.test"


def test_hosted_publish_and_statistics_ignore_the_saved_publisher(saved_publisher):
    url, _key = org_publish_context(ORG_SCOPE, lock_ttl_s=60)
    assert url == "https://view.mindshub.ai"


async def test_hosted_take_down_ignores_the_saved_publisher(saved_publisher, monkeypatch):
    async def minted(self):
        return "turn-key"

    monkeypatch.setattr("cowork.services.artifact_publish_key.PublishKey.get", minted)
    with use_settings_scope(ORG_SCOPE):
        assert await artifact_routes.take_down_credential(ORG_SCOPE) == ("https://view.mindshub.ai", "turn-key")


# A self-hosted server publishes only where the operator says.


@pytest.fixture
def self_hosted(monkeypatch):
    monkeypatch.delenv("ANTON_PUBLISH_URL", raising=False)
    enable_self_hosted(monkeypatch)
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


def _operator_token() -> str:
    return get_app_settings().publish_token.get_secret_value().strip()


def test_self_hosted_without_a_publish_url_names_no_publisher(self_hosted):
    assert publish._resolve_publish_endpoint(_settings()) == ("", "")


@pytest.mark.parametrize("env_url, setting_url", [("http://publisher-api:8081", ""), ("", "http://publisher-api:8081")])
def test_self_hosted_publishes_where_the_operator_says_with_the_publish_token(
    self_hosted, monkeypatch, env_url, setting_url
):
    monkeypatch.setenv("ANTON_PUBLISH_URL", env_url)
    assert publish._resolve_publish_endpoint(_settings(publish_url=setting_url)) == (
        "http://publisher-api:8081", _operator_token(),
    )


@pytest.mark.parametrize("call", [
    lambda: publish.desktop_publish_credential(),
    lambda: publish.list_versions("/nowhere/page.html", scope=None),
    lambda: publish.activate_version("/nowhere/page.html", "abc", scope=None),
    lambda: publish.unpublish_identifier("report", {}, api_key="key", publish_url=""),
], ids=["publish", "versions", "rollback", "take-down"])
def test_self_hosted_without_a_publish_url_refuses_naming_the_setting(self_hosted, monkeypatch, call):
    monkeypatch.setattr(publish, "get_user_settings", lambda *a, **k: _settings())
    monkeypatch.setattr("anton.publisher.unpublish", lambda *a, **k: pytest.fail("reached the publisher"))
    with pytest.raises(ValueError, match="ANTON_PUBLISH_URL"):
        call()


def test_desktop_without_a_publish_url_still_derives_the_host(monkeypatch):
    monkeypatch.delenv("ANTON_PUBLISH_URL", raising=False)
    monkeypatch.delenv("COWORK_DEPLOYMENT_KIND", raising=False)
    get_app_settings.cache_clear()
    try:
        url, _key = publish._resolve_publish_endpoint(_settings())
    finally:
        get_app_settings.cache_clear()
    assert url == "https://view.mindshub.ai"


def test_an_empty_publish_url_protects_no_publisher(personal_deployment):
    assert protects_publisher("") is False
    assert protects_publisher("http://publisher-api:8081") is True


FULL_ID = "11111111111141118111111111111111"
MINDSHUB_PAGE = "https://view.mindshub.ai/a/remote-id"
OWN_PUBLISHER_PAGE = "https://publisher.internal/a/remote-id"


def _artifact(tmp_path, *, published: bool, url: str = MINDSHUB_PAGE):
    project = tmp_path / "project"
    folder = project / ".anton" / "artifacts" / "draft"
    folder.mkdir(parents=True)
    (folder / "metadata.json").write_text(json.dumps({"id": FULL_ID, "createdAt": "2026-08-28"}))
    (folder / "index.html").write_text("<html></html>")
    if published:
        (folder / ".published.json").write_text(
            json.dumps({"index.html": {"report_id": "remote-id", "published": True, "url": url}})
        )
    source = ProjectArtifacts(
        base=project / ".anton" / "artifacts", project_id="project-1", project_name=project.name,
        trusted_anchor=project, root_parts=(".anton", "artifacts"),
    )
    return source, folder


async def _delete(source):
    publish_url, api_key = publish._resolve_publish_endpoint(_settings())
    await artifacts.delete_artifact_from_source(
        source=source, folder_name="draft", expected_artifact_id=FULL_ID,
        api_key=api_key, publish_url=publish_url, scope=LOCAL_SCOPE,
    )


@pytest.fixture
def taken_down(monkeypatch):
    sent = []
    monkeypatch.setattr(
        "anton.publisher.unpublish",
        lambda identifier, *, api_key, publish_url, **_kw: sent.append((identifier, api_key, publish_url)) or {},
    )
    return sent


@pytest.mark.parametrize("trusted", [False, True], ids=["local", "identity-headers"])
@pytest.mark.parametrize("url", [MINDSHUB_PAGE, OWN_PUBLISHER_PAGE, ""], ids=["mindshub", "own-publisher", "no-link"])
async def test_self_hosted_without_a_publish_url_keeps_a_published_page(
    self_hosted, request, taken_down, tmp_path, trusted, url
):
    if trusted:
        request.getfixturevalue("personal_deployment")
    source, folder = _artifact(tmp_path, published=True, url=url)
    with pytest.raises(ValueError, match="ANTON_PUBLISH_URL"):
        await _delete(source)
    assert taken_down == []
    assert folder.exists()


async def test_self_hosted_without_a_publish_url_deletes_a_never_published_artifact(self_hosted, tmp_path):
    source, folder = _artifact(tmp_path, published=False)
    await _delete(source)
    assert not folder.exists()


async def test_self_hosted_with_a_publish_url_takes_the_page_down_there_with_the_token(
    self_hosted, monkeypatch, taken_down, tmp_path
):
    monkeypatch.setenv("ANTON_PUBLISH_URL", "http://publisher-api:8081")
    source, folder = _artifact(tmp_path, published=True, url=OWN_PUBLISHER_PAGE)
    await _delete(source)
    assert taken_down == [("remote-id", _operator_token(), "http://publisher-api:8081")]
    assert not folder.exists()


@pytest.fixture
def by_path(monkeypatch):
    def use(source):
        monkeypatch.setattr(publish, "get_user_settings", lambda *a, **k: _settings())
        monkeypatch.setattr(artifacts, "_scan_artifact_dirs", lambda *, scope: [source.base])
        monkeypatch.setattr(publish, "_scan_artifact_dirs", lambda *, scope: [source.base])
    return use


def test_self_hosted_path_delete_without_a_publish_url_of_a_never_published_artifact(
    self_hosted, by_path, taken_down, tmp_path
):
    source, folder = _artifact(tmp_path, published=False)
    by_path(source)
    artifact_routes.delete_artifact_endpoint(LOCAL_SCOPE, path=str(folder))
    assert taken_down == []
    assert not folder.exists()


def test_self_hosted_path_delete_without_a_publish_url_of_a_published_artifact(
    self_hosted, by_path, taken_down, tmp_path
):
    source, folder = _artifact(tmp_path, published=True)
    by_path(source)
    with pytest.raises(HTTPException) as refused:
        artifact_routes.delete_artifact_endpoint(LOCAL_SCOPE, path=str(folder))
    assert refused.value.status_code == 400 and "ANTON_PUBLISH_URL" in refused.value.detail
    assert taken_down == []
    assert folder.exists()


def test_self_hosted_stop_sharing_without_a_publish_url(self_hosted, by_path, taken_down, tmp_path):
    source, folder = _artifact(tmp_path, published=True)
    by_path(source)
    with pytest.raises(HTTPException) as refused:
        publish_routes.unpublish_artifact(LOCAL_SCOPE, path=str(folder / "index.html"))
    assert refused.value.status_code == 400 and "ANTON_PUBLISH_URL" in refused.value.detail
    assert taken_down == []


def test_self_hosted_stop_sharing_without_a_publish_url_of_a_page_its_record_doesnt_name(
    self_hosted, by_path, taken_down, tmp_path
):
    source, folder = _artifact(tmp_path, published=False)
    (folder / ".published.json").write_text(json.dumps({"other.html": {"report_id": "remote-id", "published": True}}))
    by_path(source)
    with pytest.raises(HTTPException) as missing:
        publish_routes.unpublish_artifact(LOCAL_SCOPE, path=str(folder / "index.html"))
    assert missing.value.status_code == 404 and missing.value.detail == "No published version on file"
    assert taken_down == []


def test_self_hosted_stop_sharing_without_a_publish_url_of_a_never_published_artifact(
    self_hosted, by_path, taken_down, tmp_path
):
    source, folder = _artifact(tmp_path, published=False)
    by_path(source)
    with pytest.raises(HTTPException) as missing:
        publish_routes.unpublish_artifact(LOCAL_SCOPE, path=str(folder / "index.html"))
    assert missing.value.status_code == 404 and missing.value.detail == "Artifact has no publish record"
    assert taken_down == []
