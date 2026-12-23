"""In org mode each member's saved connections are their own.

The org-mode vault holds API keys saved through the connector form. Keyed per
org, a member's vault reads listed every member's keys, a save of the same
account overwrote another member's record, and a member could untag files on
another member's connection. Keyed per (org, user), none of that reaches
another member, and the older org-wide records stay visible only to a channel
turn. The local cases pin that desktop keeps its one vault.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from cowork.db.scoped import LOCAL_SCOPE, TenantScope
from cowork.server import create_app
from cowork.services.connectors.connections import ConnectionsService
from cowork.services.connectors.persist import (
    connection_a_new_save_replaces,
    data_vault_at,
    own_vault_root,
    persist_connection,
    turn_vault_for_scope,
    vault_for_scope,
)

ORG_ID = "22222222-2222-4222-8222-222222222222"
ALICE_ID = "11111111-1111-4111-8111-111111111111"
BOB_ID = "33333333-3333-4333-8333-333333333333"
ALICE = TenantScope(org_mode=True, org_id=ORG_ID, user_id=ALICE_ID)
BOB = TenantScope(org_mode=True, org_id=ORG_ID, user_id=BOB_ID)
CHANNEL = TenantScope(org_mode=True, org_id=ORG_ID)

ENGINE = "roam_research"
METHOD = "graph-api-token"
ALICE_TOKEN = "alice-sentinel-token"
PICKED = [{"id": "page-1", "name": "Roadmap", "projects": ["proj"]}]


@pytest.fixture
def org_mode(monkeypatch, sharepoint_stores):
    from cowork.common.settings.app_settings import get_app_settings

    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    monkeypatch.setenv("AUTH_SERVICE_BASE_URL", "https://auth.example.com")
    get_app_settings.cache_clear()
    yield sharepoint_stores
    get_app_settings.cache_clear()


def _save(scope: TenantScope, token: str, *, label: str = "Team graph", vault=None) -> str:
    """Store a record as a save did before org saves were refused, and return its name.

    Only the refusal is lifted, so the record is the real save's.
    """
    with patch("cowork.services.connectors.persist._refuses_local_save", return_value=False):
        return persist_connection(
            ENGINE, METHOD, "", {"graph_name": "team-graph", "api_token": token},
            user_label=label, vault=vault or vault_for_scope(scope), scope=scope,
        )


def _with_picked_files(scope: TenantScope, name: str) -> None:
    assert ConnectionsService(scope).merge_picked_files(ENGINE, name, PICKED) is not None


def test_a_member_never_reads_another_members_connection(org_mode):
    name = _save(ALICE, ALICE_TOKEN)

    assert vault_for_scope(ALICE).read_record(ENGINE, name) is not None
    assert vault_for_scope(BOB).read_record(ENGINE, name) is None
    assert vault_for_scope(BOB).list_connections() == []
    assert turn_vault_for_scope(BOB).list_connections() == []


def test_saving_the_same_account_never_touches_another_members_record(org_mode):
    name = _save(ALICE, ALICE_TOKEN)
    same = {"graph_name": "team-graph", "api_token": ALICE_TOKEN}

    # The same values would replace Alice's record in her own vault...
    assert connection_a_new_save_replaces(ENGINE, METHOD, same, vault=vault_for_scope(ALICE)) is not None
    # ...but in Bob's they replace nothing...
    assert connection_a_new_save_replaces(ENGINE, METHOD, same, vault=vault_for_scope(BOB)) is None
    # ...and his save lands in his own vault.
    _save(BOB, ALICE_TOKEN, label="Bob's copy")

    fields = vault_for_scope(ALICE).read_record(ENGINE, name)["fields"]
    assert fields["_user_label"] == "Team graph"
    assert [c["name"] for c in vault_for_scope(BOB).list_connections()] == [name]


def test_a_channel_turn_keeps_the_org_folder_and_no_members_connections(org_mode):
    _save(ALICE, ALICE_TOKEN)

    assert own_vault_root(CHANNEL) != own_vault_root(ALICE)
    assert turn_vault_for_scope(CHANNEL).list_connections() == []


@pytest.fixture
def org_client(org_mode) -> TestClient:
    return TestClient(create_app())


def _headers(user_id: str) -> dict:
    return {"X-User-Id": user_id, "X-Organization-Id": ORG_ID, "Authorization": "Bearer caller"}


def test_a_member_cannot_untag_files_on_another_members_connection(org_client):
    name = _save(ALICE, ALICE_TOKEN)
    _with_picked_files(ALICE, name)
    path = f"/api/v1/connectors/connections/{ENGINE}/{name}/picked-files/page-1"

    bob = org_client.delete(path, params={"project": "proj"}, headers=_headers(BOB_ID))
    assert bob.status_code == 404
    fields = vault_for_scope(ALICE).read_record(ENGINE, name)["fields"]
    assert json.loads(fields["_picked_files"])[0]["projects"] == ["proj"]

    alice = org_client.delete(path, params={"project": "proj"}, headers=_headers(ALICE_ID))
    assert alice.status_code == 200
    assert alice.json()["files"][0]["projects"] == []


def test_the_replace_prompt_names_no_connection_in_an_org(org_client):
    _save(ALICE, ALICE_TOKEN)
    body = {
        "connector_id": ENGINE,
        "method": METHOD,
        "name": "",
        "values": {"graph_name": "team-graph", "api_token": ALICE_TOKEN},
    }

    bob = org_client.post("/api/v1/connectors/submissions/replaces", json=body, headers=_headers(BOB_ID))
    assert bob.status_code == 200
    assert bob.json() == {"replaces": None}

    # Nor her own: an org saves nothing here, so nothing is replaced.
    alice = org_client.post("/api/v1/connectors/submissions/replaces", json=body, headers=_headers(ALICE_ID))
    assert alice.status_code == 200
    assert alice.json() == {"replaces": None}


def test_older_org_wide_records_reach_only_a_channel_turn(org_client):
    # A record saved when the vault was one folder per org sits at the top of
    # that folder, next to the members' `users/` folders.
    org_folder = own_vault_root(CHANNEL)
    assert own_vault_root(BOB).parent.parent == org_folder
    name = _save(CHANNEL, "older-org-token", vault=data_vault_at(org_folder))

    assert vault_for_scope(BOB).read_record(ENGINE, name) is None
    assert vault_for_scope(BOB).list_connections() == []
    assert turn_vault_for_scope(BOB).list_connections() == []
    replaces = org_client.post(
        "/api/v1/connectors/submissions/replaces",
        json={
            "connector_id": ENGINE, "method": METHOD, "name": "",
            "values": {"graph_name": "team-graph", "api_token": "older-org-token"},
        },
        headers=_headers(BOB_ID),
    )
    assert replaces.status_code == 200
    assert replaces.json() == {"replaces": None}

    assert [c["name"] for c in turn_vault_for_scope(CHANNEL).list_connections()] == [name]


def test_desktop_keeps_its_one_vault(sharepoint_stores):
    name = _save(LOCAL_SCOPE, ALICE_TOKEN)

    assert own_vault_root(LOCAL_SCOPE) == sharepoint_stores / "home" / "data-vault"
    assert vault_for_scope(LOCAL_SCOPE).read_record(ENGINE, name) is not None
    assert vault_for_scope(None).read_record(ENGINE, name) is not None
