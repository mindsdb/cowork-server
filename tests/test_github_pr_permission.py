"""A GitHub PR permission refusal belongs to the saved credential that received it."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from anton.core.datasources.data_vault import LocalDataVault

from cowork.api.v1.endpoints.connectors import connections as endpoint
from cowork.db.scoped import LOCAL_SCOPE
from cowork.schemas.connectors import DirectSaveRequest
from cowork.services.connectors.connections import ConnectionsService
from cowork.services.connectors.developer_validation import ValidatedDeveloperIdentity
from cowork.services.connectors.identity import GITHUB_PR_REFUSAL_FIELD, VAULT_KEEP_SENTINEL
from cowork.services.connectors.persist import persist_connection, set_connection_label, vault_for_scope

TOKEN = "github_pat_test_first"
REPLACEMENT = "github_pat_test_second"


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_VAULT_DIR", str(tmp_path / "vault"))
    return ConnectionsService(LOCAL_SCOPE)


def save(name, token, method="fine-grained-pat", **fields):
    return persist_connection(
        "github", method, name, {"access_token": token, **fields}, replace_existing=True, scope=LOCAL_SCOPE,
    )


def warned(service):
    return {connection.name for connection in service.list() if connection.github_pr_permission_refused}


async def test_the_desktop_summary_reads_a_refusal_from_disk_until_the_token_is_replaced(service, monkeypatch):
    save("personal", TOKEN)
    save("work", TOKEN)
    assert all("github_pr_permission_refused" not in row.model_dump() for row in service.list())

    service.mark_github_pr_permission_refusal("personal", token=TOKEN)
    rows = await endpoint.list_connections(LOCAL_SCOPE, None)
    assert {row.name for row in rows if row.github_pr_permission_refused} == {"personal"}
    assert TOKEN not in str([row.model_dump() for row in rows])
    detail = ConnectionsService(LOCAL_SCOPE).get("github", "personal")
    assert detail.fields["access_token"] == VAULT_KEEP_SENTINEL
    assert GITHUB_PR_REFUSAL_FIELD not in detail.fields

    set_connection_label("github", "personal", "Personal", scope=LOCAL_SCOPE)
    save("personal", VAULT_KEEP_SENTINEL)
    service.patch_token("github", "personal", {"expires_at": "2027-01-01"})
    assert warned(service) == {"personal"}

    monkeypatch.setattr(
        endpoint, "validate_developer_connection",
        lambda *_: ValidatedDeveloperIdentity(account_email="me"),
    )
    result = endpoint.validate_and_save_developer_connection(
        DirectSaveRequest(
            connector_id="github", method="fine-grained-pat", name="personal", replace_existing=True,
            values={"access_token": REPLACEMENT, GITHUB_PR_REFUSAL_FIELD: "true"},
        ),
        LOCAL_SCOPE,
    )
    assert result["name"] == "personal"
    service.mark_github_pr_permission_refusal("personal", token=TOKEN)
    assert not warned(ConnectionsService(LOCAL_SCOPE))


def test_a_partial_update_preserves_the_warning_only_for_the_same_token(service):
    save("personal", TOKEN)
    service.mark_github_pr_permission_refusal("personal", token=TOKEN)
    service.patch_token("github", "personal", {"access_token": TOKEN})
    assert warned(service) == {"personal"}
    endpoint.patch_connection_token(
        "github", "personal", endpoint.PatchTokenBody(access_token=REPLACEMENT), LOCAL_SCOPE,
    )
    service.mark_github_pr_permission_refusal("personal", token=TOKEN)
    assert not warned(service)
    service.mark_github_pr_permission_refusal("personal", token=REPLACEMENT)
    assert warned(service) == {"personal"}


@pytest.mark.parametrize(("method", "token"), [
    ("fine-grained-pat", "ghp_classic"),
    ("classic-pat", "ghp_classic"),
    ("browser_oauth_builtin", "gho_oauth"),
    ("browser_oauth_builtin", TOKEN),
])
def test_a_different_credential_kind_cannot_set_the_warning(service, method, token):
    save("personal", token, method=method)
    service.mark_github_pr_permission_refusal("personal", token=token)
    assert not warned(service)


def test_connection_form_cannot_create_an_observation(service):
    save("personal", TOKEN, **{GITHUB_PR_REFUSAL_FIELD: "true"})
    assert not warned(service)


def test_an_older_record_uses_the_same_credential_as_the_request(service):
    persist_connection("github", None, "legacy", {"personal_access_token": TOKEN}, scope=LOCAL_SCOPE)
    service.mark_github_pr_permission_refusal("legacy", token=TOKEN)
    assert warned(service) == {"legacy"}
    service.patch_token("github", "legacy", {"access_token": REPLACEMENT})
    service.mark_github_pr_permission_refusal("legacy", token=TOKEN)
    assert not warned(service)


def test_a_late_refusal_does_not_recreate_a_deleted_connection(service):
    save("personal", TOKEN)
    assert service.delete("github", "personal")
    service.mark_github_pr_permission_refusal("personal", token=TOKEN)
    assert service.get("github", "personal") is None


@pytest.mark.parametrize("during_refusal", ["delete", "replace-suffixed-record"])
def test_a_vault_change_finishes_after_an_inflight_refusal_save(service, monkeypatch, during_refusal):
    save("name", TOKEN, account_email="first@example.com")

    def save_second(token):
        return persist_connection(
            "github", "fine-grained-pat", "name", {"access_token": token, "account_email": "second@example.com"},
            scope=LOCAL_SCOPE,
        )

    assert save_second(TOKEN) == "name-2"
    vault = vault_for_scope(LOCAL_SCOPE)
    original_save = vault.save
    writing = Event()
    finish_write = Event()
    started_change = Event()

    def delayed_save(*args, **kwargs):
        writing.set()
        assert finish_write.wait(5)
        return original_save(*args, **kwargs)

    def change():
        started_change.set()
        if during_refusal == "delete":
            return service.delete("github", "name-2")
        return save_second(REPLACEMENT)

    monkeypatch.setattr(service, "_vault", lambda: vault)
    monkeypatch.setattr(vault, "save", delayed_save)
    with ThreadPoolExecutor(max_workers=2) as pool:
        observation = pool.submit(service.mark_github_pr_permission_refusal, "name-2", token=TOKEN)
        assert writing.wait(5)
        changed = pool.submit(change)
        try:
            assert started_change.wait(5)
            with pytest.raises(TimeoutError):
                changed.result(timeout=0.2)
        finally:
            finish_write.set()
        observation.result(timeout=5)
        assert changed.result(timeout=5)
    if during_refusal == "delete":
        assert service.get("github", "name-2") is None
    else:
        assert service.runtime_fields("github", "name-2")["access_token"] == REPLACEMENT
        assert not warned(service)


def test_a_managed_connection_receives_no_vault_write(service, managed_dir):
    managed = LocalDataVault(managed_dir.vault_dir)
    managed.save("github", "managed", {"_method": "fine-grained-pat", "access_token": TOKEN})
    before = managed.read_record("github", "managed")
    service.mark_github_pr_permission_refusal("managed", token=TOKEN)
    assert managed.read_record("github", "managed") == before
    assert not warned(service)
