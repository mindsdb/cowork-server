"""The turn key that pins the desktop's LLM billing to its mounted organization."""

import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from cowork.common.settings import runtime_credential
from cowork.common.settings.runtime_credential import InferenceKey
from cowork.services import inference_key
from tests._logging_assertions import assert_log_fields

ORG_A = "org-a"
ORG_B = "org-b"


@pytest.fixture(autouse=True)
def clear_hand_over():
    runtime_credential.clear_minds_credential()
    inference_key._installed.clear()
    inference_key._unanswered.clear()
    inference_key._reset_retry_backoff()
    yield
    runtime_credential.clear_minds_credential()
    inference_key._installed.clear()
    inference_key._unanswered.clear()
    inference_key._reset_retry_backoff()


def _key(org=ORG_A, minutes_left=30, value="mdb_turn", instance_id="desktop-old"):
    return InferenceKey(
        value=value,
        organization_id=org,
        instance_id=instance_id,
        expires_at=datetime.now(timezone.utc) + timedelta(minutes=minutes_left),
    )


class TestInferenceCredential:
    def test_an_older_desktop_that_sends_no_org_keeps_the_session_token(self):
        runtime_credential.set_minds_credential("jwt")

        assert runtime_credential.get_inference_credential() == "jwt"

    def test_a_mounted_org_bills_its_key(self):
        runtime_credential.set_minds_credential("jwt")
        runtime_credential.set_organization(ORG_A)
        runtime_credential.set_inference_key(_key())

        assert runtime_credential.get_inference_credential() == "mdb_turn"

    @pytest.mark.parametrize(
        "key",
        [None, _key(minutes_left=-1), _key(org=ORG_B)],
        ids=["no-key", "expired", "other-org"],
    )
    def test_a_mounted_org_never_falls_back_to_the_session_token(self, key):
        runtime_credential.set_minds_credential("jwt")
        runtime_credential.set_organization(ORG_A)
        runtime_credential.set_inference_key(key)

        assert runtime_credential.get_inference_credential() is None

    @pytest.mark.parametrize("stored, expected", [(None, ""), ("mdb_stored", "mdb_stored")])
    def test_settings_loaded_before_a_sign_out_never_bill_the_login_token(self, stored, expected):
        from pydantic import SecretStr

        from cowork.common.settings.user_settings import (
            Provider,
            UserSettings,
            inference_api_key_str,
        )

        # Loaded while signed in, so the login token was copied over any stored key.
        settings = UserSettings(minds_api_key=SecretStr("jwt"))
        settings._runtime_minds_credential = True
        settings._stored_minds_api_key = SecretStr(stored) if stored else None

        assert runtime_credential.get_minds_credential() is None
        assert inference_api_key_str(settings, Provider.MINDS_CLOUD) == expected

    @pytest.mark.parametrize("stored, expected", [(None, ""), ("mdb_stored", "mdb_stored")])
    def test_a_sign_in_and_out_during_a_turn_never_bills_the_login_token(self, stored, expected):
        from pydantic import SecretStr

        from cowork.common.settings.user_settings import (
            Provider,
            UserSettings,
            get_user_settings,
            inference_api_key_str,
            use_turn_settings,
        )
        from cowork.db.scoped import LOCAL_SCOPE

        # The turn loads signed out; the sign-in and sign-out both land while it runs.
        turn = UserSettings(minds_api_key=SecretStr(stored) if stored else None)
        with use_turn_settings(LOCAL_SCOPE, turn):
            runtime_credential.hand_over("jwt", ORG_A)
            settings = get_user_settings(LOCAL_SCOPE)
            # Only the copy is marked, never the turn's shared snapshot.
            assert (settings._runtime_minds_credential, turn._runtime_minds_credential) == (True, False)
            runtime_credential.clear_minds_credential()

            assert inference_api_key_str(settings, Provider.MINDS_CLOUD) == expected
            assert inference_api_key_str(get_user_settings(LOCAL_SCOPE), Provider.MINDS_CLOUD) == expected

    def test_a_stored_key_with_no_desktop_login_still_bills(self):
        from pydantic import SecretStr

        from cowork.common.settings.user_settings import (
            Provider,
            UserSettings,
            inference_api_key_str,
        )

        settings = UserSettings(minds_api_key=SecretStr("mdb_stored"))

        assert inference_api_key_str(settings, Provider.MINDS_CLOUD) == "mdb_stored"

    def test_clearing_drops_the_org_and_key(self):
        runtime_credential.set_organization(ORG_A)
        runtime_credential.set_inference_key(_key())

        runtime_credential.clear_minds_credential()

        assert runtime_credential.get_organization() is None
        assert runtime_credential.get_inference_key() is None


@pytest.fixture
def http():
    with (
        patch.object(inference_key, "httpx") as mock,
        patch.object(inference_key, "_schedule_retry") as retry,
    ):
        mock.post.return_value.json.return_value = {"key": "mdb_new"}
        mock.schedule_retry = retry
        # A live hand-over for ORG_A, as the mint expects to find when it installs.
        runtime_credential.set_minds_credential("jwt")
        runtime_credential.set_organization(ORG_A)
        yield mock


class TestRefresh:
    def test_mints_for_the_org_with_the_session_token(self, http):
        inference_key.refresh_inference_key("jwt", ORG_A)

        url = http.post.call_args.args[0]
        kwargs = http.post.call_args.kwargs
        assert url.endswith("/v1/turn-keys/")
        assert kwargs["headers"] == {"Authorization": "Bearer jwt"}
        assert kwargs["json"]["organization_id"] == ORG_A
        # A duration, so auth sets the expiry on its own clock rather than the laptop's.
        assert kwargs["json"]["ttl_seconds"] == 3600
        assert "expiry_date" not in kwargs["json"]
        held = runtime_credential.get_inference_key()
        assert held.value == "mdb_new"
        assert held.organization_id == ORG_A
        assert held.instance_id == kwargs["json"]["instance_id"]

    def test_a_fresh_key_is_kept(self, http):
        runtime_credential.set_inference_key(_key(minutes_left=50))

        inference_key.refresh_inference_key("jwt", ORG_A)

        http.post.assert_not_called()

    def test_a_forced_refresh_replaces_even_a_fresh_key(self, http):
        # A view-only refusal means the held key's workspace no longer serves turns.
        runtime_credential.set_inference_key(_key(minutes_left=50))

        inference_key.refresh_inference_key("jwt", ORG_A, force=True)

        assert runtime_credential.get_inference_key().value == "mdb_new"

    def test_a_view_only_refusal_remints_off_the_callers_thread(self, http):
        with patch.object(inference_key, "threading") as threads:
            inference_key.remint_after_view_only()
        kwargs = threads.Thread.call_args.kwargs
        assert kwargs["target"] is inference_key.refresh_inference_key
        assert kwargs["args"] == ("jwt", ORG_A)
        assert kwargs["kwargs"] == {"force": True}

    def test_a_view_only_refusal_without_a_hand_over_mints_nothing(self):
        with patch.object(inference_key, "threading") as threads:
            inference_key.remint_after_view_only()
        threads.Thread.assert_not_called()

    def test_an_ageing_key_is_replaced_but_not_revoked(self, http):
        runtime_credential.set_inference_key(_key(minutes_left=40))

        inference_key.refresh_inference_key("jwt", ORG_A)

        assert runtime_credential.get_inference_key().value == "mdb_new"
        # The scratchpad and coding sessions still hold it; it expires on its own.
        http.delete.assert_not_called()

    def test_an_org_change_mints_at_once(self, http):
        runtime_credential.set_inference_key(_key(org=ORG_A, minutes_left=29))
        runtime_credential.set_organization(ORG_B)

        inference_key.refresh_inference_key("jwt", ORG_B)

        assert runtime_credential.get_inference_key().organization_id == ORG_B

    def test_a_failed_mint_keeps_a_live_key_for_the_same_org(self, http):
        held = _key(minutes_left=15)
        runtime_credential.set_inference_key(held)
        http.post.side_effect = RuntimeError("auth down")

        inference_key.refresh_inference_key("jwt", ORG_A)

        assert runtime_credential.get_inference_key() == held
        http.schedule_retry.assert_called_once()

    def test_a_failed_mint_drops_a_key_for_another_org(self, http):
        runtime_credential.set_inference_key(_key(org=ORG_A))
        http.post.return_value.raise_for_status.side_effect = RuntimeError("403")

        inference_key.refresh_inference_key("jwt", ORG_B)

        assert runtime_credential.get_inference_key() is None
        http.schedule_retry.assert_called_once()

    def test_a_failed_mint_drops_a_key_for_another_workspace(self, http):
        runtime_credential.set_inference_key(_key(minutes_left=29))
        http.post.side_effect = RuntimeError("auth down")

        with patch.object(inference_key, "desktop_workspace_pick", return_value="ws-2"):
            inference_key.refresh_inference_key("jwt", ORG_A)

        assert runtime_credential.get_inference_key() is None
        http.schedule_retry.assert_called_once()

    def test_a_key_minted_after_sign_out_is_revoked_not_installed(self, http):
        runtime_credential.clear_minds_credential()

        inference_key.refresh_inference_key("jwt", ORG_A)

        assert runtime_credential.get_inference_key() is None
        http.delete.assert_called_once()

    def test_a_key_minted_for_an_org_left_meanwhile_is_revoked(self, http):
        runtime_credential.set_organization(ORG_B)

        inference_key.refresh_inference_key("jwt", ORG_A)

        assert runtime_credential.get_inference_key() is None
        http.delete.assert_called_once()

    def test_mints_for_the_desktop_workspace_pick(self, http):
        with patch.object(inference_key, "desktop_workspace_pick", return_value="ws-1"):
            inference_key.refresh_inference_key("jwt", ORG_A)

        assert http.post.call_args.kwargs["json"]["workspace_id"] == "ws-1"
        assert runtime_credential.get_inference_key().workspace_id == "ws-1"

    def test_no_pick_sends_no_workspace(self, http):
        with patch.object(inference_key, "desktop_workspace_pick", return_value=None):
            inference_key.refresh_inference_key("jwt", ORG_A)

        assert "workspace_id" not in http.post.call_args.kwargs["json"]

    def test_a_changed_pick_mints_at_once(self, http):
        runtime_credential.set_inference_key(_key(minutes_left=29))

        with patch.object(inference_key, "desktop_workspace_pick", return_value="ws-2"):
            inference_key.refresh_inference_key("jwt", ORG_A)

        assert runtime_credential.get_inference_key().workspace_id == "ws-2"

    def test_a_stale_pick_falls_back_to_the_default(self, http):
        refused, minted = MagicMock(), MagicMock()
        refused.json.return_value = {"code": "workspace_not_found"}
        minted.json.return_value = {"key": "mdb_default"}
        http.post.side_effect = [refused, minted]

        with patch.object(
            inference_key, "desktop_workspace_pick", return_value="ws-gone"
        ):
            inference_key.refresh_inference_key("jwt", ORG_A)

        assert "workspace_id" not in http.post.call_args_list[1].kwargs["json"]
        held = runtime_credential.get_inference_key()
        assert held.value == "mdb_default"
        # Recorded against the pick, so the next hand-over doesn't re-mint for it again.
        assert held.workspace_id == "ws-gone"

    @pytest.mark.parametrize(("status", "code"), [(403, "permission_denied"), (409, "api_key_limit_reached")])
    def test_a_permanent_refusal_is_not_retried_every_minute(self, http, status, code):
        runtime_credential.set_inference_key(_key(org=ORG_B))
        http.post.return_value.status_code = status
        http.post.return_value.json.return_value = {"code": code}

        inference_key.refresh_inference_key("jwt", ORG_A)

        http.schedule_retry.assert_not_called()
        assert runtime_credential.get_inference_key() is None

    def test_an_unreadable_pick_fails_neither_the_hand_over_nor_the_retries(self, http):
        held = _key(minutes_left=40)
        runtime_credential.set_inference_key(held)

        with patch.object(inference_key, "desktop_workspace_pick", side_effect=RuntimeError("database is locked")):
            inference_key.refresh_inference_key("jwt", ORG_A)

        http.schedule_retry.assert_called_once()
        assert runtime_credential.get_inference_key() == held

    def test_a_bad_request_is_not_retried_every_minute(self, http):
        http.post.return_value.status_code = 400
        http.post.return_value.json.return_value = {"detail": "ttl_seconds exceeds the max turn-key TTL of 1800s"}

        inference_key.refresh_inference_key("jwt", ORG_A)

        http.schedule_retry.assert_not_called()

    def test_sign_out_revokes_every_live_key_this_process_installed(self, http):
        inference_key.refresh_inference_key("jwt", ORG_A)
        first = runtime_credential.get_inference_key()
        runtime_credential.set_organization(ORG_B)
        inference_key.refresh_inference_key("jwt", ORG_B)
        inference_key._installed["desktop-expired"] = _key(minutes_left=-1, instance_id="desktop-expired")

        inference_key.revoke_all_inference_keys("jwt")

        revoked = {c.args[0].rsplit("/", 2)[-2] for c in http.delete.call_args_list}
        assert revoked == {first.instance_id, runtime_credential.get_inference_key().instance_id}
        assert inference_key._installed == {}

    def test_a_refused_revoke_logs_the_key_and_status(self, http, owned_logger):
        logged = owned_logger(inference_key.logger.name, level=logging.WARNING)
        http.delete.return_value.is_success = False
        http.delete.return_value.status_code = 401

        inference_key.revoke_inference_key("jwt", _key(instance_id="desktop-abc"))

        assert_log_fields(
            logged.output(), event="turn_key_revoke_refused", instance_id="desktop-abc", status_code=401
        )

    def test_a_refused_mint_logs_the_org_and_code(self, http, owned_logger):
        logged = owned_logger(inference_key.logger.name, level=logging.WARNING)
        http.post.return_value.status_code = 403
        http.post.return_value.json.return_value = {"code": "permission_denied"}

        inference_key.refresh_inference_key("jwt", ORG_A)

        assert_log_fields(
            logged.output(),
            event="turn_key_refused",
            organization_id=ORG_A,
            status_code=403,
            reason="permission_denied",
        )

    def test_a_failed_mint_logs_the_org_and_error_type(self, http, owned_logger):
        logged = owned_logger(inference_key.logger.name, level=logging.WARNING)
        http.post.side_effect = RuntimeError("auth down")

        inference_key.refresh_inference_key("jwt", ORG_A)

        assert_log_fields(
            logged.output(), event="turn_key_mint_failed", organization_id=ORG_A, error_type="RuntimeError"
        )

    def test_sign_out_stops_the_retries_and_resets_the_backoff(self, http):
        with patch.object(inference_key.threading, "Timer") as timer:
            inference_key._retry_timer = timer.return_value
            inference_key._retry_delay = 480.0

            inference_key.revoke_all_inference_keys("jwt")

        timer.return_value.cancel.assert_called_once()
        assert inference_key._retry_delay == inference_key._RETRY_S

    def test_a_key_installed_as_sign_out_clears_the_hand_over_is_revoked(self, http, monkeypatch):
        real_set = runtime_credential.set_inference_key

        def sign_out_mid_install(key):
            real_set(key)
            if key is not None:
                runtime_credential.clear_minds_credential()

        monkeypatch.setattr(runtime_credential, "set_inference_key", sign_out_mid_install)

        inference_key.refresh_inference_key("jwt", ORG_A)

        assert runtime_credential.get_inference_key() is None
        http.delete.assert_called_once()
        assert inference_key._installed == {}

    def test_a_successful_mint_schedules_no_retry(self, http):
        inference_key.refresh_inference_key("jwt", ORG_A)

        http.schedule_retry.assert_not_called()

    def test_a_failed_revoke_is_ignored(self, http):
        http.delete.side_effect = RuntimeError("auth down")

        inference_key.revoke_inference_key("jwt", _key())


@pytest.fixture
def client():
    from cowork.server import create_app

    return TestClient(create_app(), client=("127.0.0.1", 40000))


class TestRoute:
    def test_an_org_on_the_hand_over_mints(self, client):
        with patch(
            "cowork.api.v1.endpoints.runtime_credential.refresh_inference_key"
        ) as refresh:
            response = client.put(
                "/api/v1/runtime-credential/minds",
                json={"value": "jwt", "organization_id": ORG_A},
            )

        assert response.status_code == 200
        refresh.assert_called_once_with("jwt", ORG_A)
        assert runtime_credential.get_organization() == ORG_A

    def test_a_read_during_sign_in_never_gets_the_login_token(self, client, monkeypatch):
        seen = []
        reader = threading.Thread(target=lambda: seen.append(runtime_credential.get_inference_credential()))
        pin = runtime_credential.set_organization

        def read_before_the_pin(organization_id):
            # Another thread bills between the token landing and its organization.
            reader.start()
            reader.join(0.2)
            pin(organization_id)

        monkeypatch.setattr(runtime_credential, "set_organization", read_before_the_pin)
        with patch("cowork.api.v1.endpoints.runtime_credential.refresh_inference_key"):
            client.put("/api/v1/runtime-credential/minds", json={"value": "jwt", "organization_id": ORG_A})
        reader.join(5)

        assert seen == [None]

    def test_a_sign_out_waits_for_a_hand_over_in_progress(self):
        # Interleaved, it could clear the token before the hand-over and the organization after it.
        runtime_credential.hand_over("jwt", ORG_A)
        sign_out = threading.Thread(target=runtime_credential.clear_minds_credential)
        with runtime_credential._credential_lock:
            sign_out.start()
            sign_out.join(0.2)
            held = (runtime_credential.get_minds_credential(), runtime_credential.get_organization())
        sign_out.join(5)

        assert held == ("jwt", ORG_A)
        assert runtime_credential.get_hand_over() == (None, None)

    def test_the_organization_read_waits_for_the_pin(self, monkeypatch):
        seen = []
        reader = threading.Thread(target=lambda: seen.append(runtime_credential.get_hand_over()))
        pin = runtime_credential.set_organization

        def read_before_the_pin(organization_id):
            reader.start()
            reader.join(0.2)
            pin(organization_id)

        monkeypatch.setattr(runtime_credential, "set_organization", read_before_the_pin)
        runtime_credential.hand_over("jwt", ORG_A)
        reader.join(5)

        assert seen == [("jwt", ORG_A)]

    def test_a_token_without_an_org_keeps_the_pin(self, client):
        runtime_credential.set_organization(ORG_A)
        with patch(
            "cowork.api.v1.endpoints.runtime_credential.refresh_inference_key"
        ) as refresh:
            client.put("/api/v1/runtime-credential/minds", json={"value": "jwt-2"})

        refresh.assert_called_once_with("jwt-2", ORG_A)
        assert runtime_credential.get_organization() == ORG_A

    def test_a_manual_key_round_trip_mints_a_fresh_turn_key(self, http, client):
        # A turn key with well over 45 minutes left, which a plain refresh would keep.
        old = _key(minutes_left=55, value="mdb_turn_old")
        inference_key._installed[old.instance_id] = old
        runtime_credential.set_inference_key(old)

        client.put("/api/v1/runtime-credential/minds", json={"value": "mdb_manual"})
        # The swap revoked it with the outgoing login token, and nothing still holds it.
        assert http.delete.call_args.args[0].endswith(f"/v1/turn-keys/{old.instance_id}/")
        assert http.delete.call_args.kwargs["headers"] == {"Authorization": "Bearer jwt"}
        assert runtime_credential.get_inference_key() is None
        assert runtime_credential.get_minds_credential() == "mdb_manual"
        http.post.assert_not_called()

        response = client.put("/api/v1/runtime-credential/minds", json={"value": "jwt", "organization_id": ORG_A})

        assert response.status_code == 200
        http.post.assert_called_once()
        assert runtime_credential.get_inference_credential() == "mdb_new"

    def test_the_terminal_reads_the_pinned_turn_key_not_the_login_token(self, client):
        runtime_credential.set_minds_credential("jwt")
        runtime_credential.set_organization(ORG_A)
        runtime_credential.set_inference_key(_key())

        response = client.get("/api/v1/runtime-credential/minds/inference-key")

        assert response.status_code == 200
        assert response.json() == {"value": "mdb_turn"}
        assert response.headers["cache-control"] == "no-store"

    def test_the_terminal_is_told_why_while_the_turn_key_is_missing(self, client):
        runtime_credential.set_minds_credential("jwt")
        runtime_credential.set_organization(ORG_A)

        response = client.get("/api/v1/runtime-credential/minds/inference-key")

        assert response.status_code == 409
        assert response.json()["detail"]["code"] == "turn_key_unavailable"
        assert "jwt" not in response.text

    def test_signed_out_the_terminal_gets_an_empty_value_as_before(self, client):
        response = client.get("/api/v1/runtime-credential/minds/inference-key")

        assert response.status_code == 200
        assert response.json() == {"value": ""}

    def test_a_mint_in_flight_during_a_manual_key_swap_is_not_kept(self, http, client):
        class SwapOnInstall(dict):
            # The swap lands after the pre-install check passed and before the key is held,
            # so only the post-install check can catch it.
            def __setitem__(self, instance_id, key):
                super().__setitem__(instance_id, key)
                response = client.put("/api/v1/runtime-credential/minds", json={"value": "mdb_manual"})
                assert response.status_code == 200

        with patch.object(inference_key, "_installed", SwapOnInstall()):
            inference_key.refresh_inference_key("jwt", ORG_A)

        # Unpinned by the swap, so the late key isn't held for the next sign-in.
        assert runtime_credential.get_inference_key() is None

    def test_the_organization_read_answers_the_pinned_org(self, client):
        runtime_credential.set_minds_credential("jwt")
        runtime_credential.set_organization(ORG_A)

        response = client.get("/api/v1/runtime-credential/minds/organization")

        assert response.json() == {"organizationId": ORG_A}

    def test_a_hand_entered_key_is_never_pinned(self, client):
        with patch(
            "cowork.api.v1.endpoints.runtime_credential.refresh_inference_key"
        ) as refresh:
            client.put(
                "/api/v1/runtime-credential/minds",
                json={"value": "mdb_byok", "organization_id": ORG_A},
            )

        refresh.assert_not_called()
        assert runtime_credential.get_organization() is None
        assert runtime_credential.get_inference_credential() == "mdb_byok"

    def test_sign_out_revokes_the_key(self, client):
        runtime_credential.set_minds_credential("jwt")
        runtime_credential.set_organization(ORG_A)
        held = _key()
        runtime_credential.set_inference_key(held)

        with patch(
            "cowork.api.v1.endpoints.runtime_credential.revoke_all_inference_keys"
        ) as revoke:
            client.put("/api/v1/runtime-credential/minds", json={"value": ""})

        revoke.assert_called_once_with("jwt")
        assert runtime_credential.get_inference_key() is None

    def test_sign_out_revokes_with_the_desktops_live_token(self, client):
        runtime_credential.set_minds_credential("expired-jwt")

        with patch(
            "cowork.api.v1.endpoints.runtime_credential.revoke_all_inference_keys"
        ) as revoke:
            client.put("/api/v1/runtime-credential/minds", json={"value": "", "revoke_token": "live-jwt"})

        revoke.assert_called_once_with("live-jwt")

    def test_switching_to_a_hand_entered_key_revokes_with_the_outgoing_token(self, client):
        runtime_credential.set_minds_credential("jwt")
        with patch(
            "cowork.api.v1.endpoints.runtime_credential.revoke_all_inference_keys"
        ) as revoke:
            client.put("/api/v1/runtime-credential/minds", json={"value": "mdb_byok"})

        # Revoke takes a session token; once the key replaces it, nothing could revoke them.
        revoke.assert_called_once_with("jwt")
        assert runtime_credential.get_minds_credential() == "mdb_byok"

    def test_replacing_a_hand_entered_key_revokes_nothing(self, client):
        runtime_credential.set_minds_credential("mdb_old")
        with patch(
            "cowork.api.v1.endpoints.runtime_credential.revoke_all_inference_keys"
        ) as revoke:
            client.put("/api/v1/runtime-credential/minds", json={"value": "mdb_new"})

        revoke.assert_not_called()

    def test_the_pre_stop_request_revokes_with_the_held_token(self, client):
        runtime_credential.set_minds_credential("jwt")
        runtime_credential.set_organization(ORG_A)
        with patch.object(inference_key, "revoke_all_inference_keys") as revoke:
            response = client.post("/api/v1/runtime-credential/minds/prepare-shutdown")

        assert response.status_code == 200
        revoke.assert_called_once_with("jwt")
        # Cleared, so the lifespan's own revoke then has nothing left to do.
        assert runtime_credential.get_minds_credential() is None

    def test_the_pre_stop_request_refuses_a_caller_that_is_not_loopback(self):
        from cowork.server import create_app

        runtime_credential.set_minds_credential("jwt")
        remote = TestClient(create_app(), client=("10.1.2.3", 40000))
        with patch.object(inference_key, "revoke_all_inference_keys") as revoke:
            response = remote.post("/api/v1/runtime-credential/minds/prepare-shutdown")

        assert response.status_code == 403
        revoke.assert_not_called()

    def test_sign_out_with_no_key_revokes_nothing(self, client):
        with patch(
            "cowork.api.v1.endpoints.runtime_credential.revoke_all_inference_keys"
        ) as revoke:
            client.put("/api/v1/runtime-credential/minds", json={"value": ""})

        revoke.assert_not_called()


def test_org_mode_holds_no_org_or_key(monkeypatch):
    from cowork.common.settings.app_settings import get_app_settings

    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    try:
        runtime_credential.set_organization(ORG_A)
        runtime_credential.set_inference_key(_key())
        assert runtime_credential.get_organization() is None
        assert runtime_credential.get_inference_key() is None
        assert runtime_credential.get_inference_credential() is None
    finally:
        get_app_settings.cache_clear()


class TestTimeBudget:
    """The hand-over waits on the mint, and the desktop gives up on it at 10s."""

    def test_each_call_gets_only_the_time_left(self, http):
        inference_key.refresh_inference_key("jwt", ORG_A)

        left = http.Timeout.call_args.args[0]
        assert 0 < left <= inference_key._MINT_BUDGET_S
        assert http.Timeout.call_args.kwargs["connect"] <= inference_key._CONNECT_S
        assert http.post.call_args.kwargs["timeout"] is http.Timeout.return_value

    def test_a_spent_budget_is_a_failed_mint(self, http, monkeypatch):
        monkeypatch.setattr(inference_key, "_MINT_BUDGET_S", 0)

        inference_key.refresh_inference_key("jwt", ORG_A)

        http.post.assert_not_called()
        http.schedule_retry.assert_called_once()
        assert runtime_credential.get_inference_key() is None

    def test_a_slow_response_is_cut_off_at_the_budget(self, http, monkeypatch):
        monkeypatch.setattr(inference_key, "_MINT_BUDGET_S", 0.2)
        released = threading.Event()
        # A response far past both the budget and the limit, so a slow runner stays under the limit
        # while a broken cut-off still fails it.
        http.post.side_effect = lambda *a, **k: released.wait(10) and MagicMock(is_success=False, is_server_error=False)

        started = time.monotonic()
        inference_key.refresh_inference_key("jwt", ORG_A)

        assert time.monotonic() - started < 5
        assert runtime_credential.get_inference_key() is None
        http.schedule_retry.assert_called_once()
        released.set()

    def test_a_mint_that_lands_after_the_budget_is_revoked(self, http, monkeypatch):
        monkeypatch.setattr(inference_key, "_MINT_BUDGET_S", 0.1)
        landed = MagicMock(is_success=True)
        # Held until the caller has given up, so the mint lands late however
        # slowly the runner schedules either thread.
        released = threading.Event()
        http.post.side_effect = lambda *a, **k: released.wait(5) and landed

        inference_key.refresh_inference_key("jwt", ORG_A)
        released.set()
        instance_id = http.post.call_args.kwargs["json"]["instance_id"]
        deadline = time.monotonic() + 2
        while not http.delete.called and time.monotonic() < deadline:
            time.sleep(0.02)

        assert http.delete.call_args.args[0].endswith(f"/v1/turn-keys/{instance_id}/")
        assert runtime_credential.get_inference_key() is None

    @pytest.mark.parametrize("status, revoked", [(502, True), (403, False)])
    def test_a_failure_that_lands_after_the_budget_is_revoked_only_if_it_may_have_committed(
        self, http, monkeypatch, status, revoked
    ):
        monkeypatch.setattr(inference_key, "_MINT_BUDGET_S", 0.1)
        landed = MagicMock(is_success=False, is_server_error=status >= 500, status_code=status)
        posted = threading.Event()
        released = threading.Event()
        http.post.side_effect = lambda *a, **k: released.wait(5) and (posted.set() or landed)

        inference_key.refresh_inference_key("jwt", ORG_A)
        released.set()
        instance_id = http.post.call_args.kwargs["json"]["instance_id"]
        assert posted.wait(2)
        deadline = time.monotonic() + (2 if revoked else 0.3)
        while not http.delete.called and time.monotonic() < deadline:
            time.sleep(0.02)

        if revoked:
            assert http.delete.call_args.args[0].endswith(f"/v1/turn-keys/{instance_id}/")
            # With the token the mint used, since the caller may have signed out by then.
            assert http.delete.call_args.kwargs["headers"] == {"Authorization": "Bearer jwt"}
        else:
            http.delete.assert_not_called()

    def test_a_mint_that_answers_as_the_budget_ends_is_kept_not_orphaned(self, http, monkeypatch):
        class AnsweredButNotExited:
            """The worker has its response and passed the hand-off, but hasn't exited yet."""

            def __init__(self, target, daemon):
                self.target = target

            def start(self):
                self.target()

            def join(self, timeout):
                pass

            def is_alive(self):
                return True

        monkeypatch.setattr(inference_key.threading, "Thread", AnsweredButNotExited)
        http.post.return_value = MagicMock(is_success=True, status_code=201)
        http.post.return_value.json.return_value = {"key": "mdb_turn_new"}

        inference_key.refresh_inference_key("jwt", ORG_A)

        http.delete.assert_not_called()
        assert runtime_credential.get_inference_key().value == "mdb_turn_new"

    def test_a_busy_lock_does_not_hold_up_the_hand_over(self, http, monkeypatch):
        monkeypatch.setattr(inference_key, "_MINT_BUDGET_S", 0.05)

        with inference_key._mint_lock:
            inference_key.refresh_inference_key("jwt", ORG_A)

        http.post.assert_not_called()
        http.schedule_retry.assert_called_once()

    def test_a_busy_lock_with_an_unreadable_pick_keeps_the_orgs_key(self, http, monkeypatch):
        monkeypatch.setattr(inference_key, "_MINT_BUDGET_S", 0.05)
        held = _key(minutes_left=40)
        runtime_credential.set_inference_key(held)

        with (
            inference_key._mint_lock,
            patch.object(inference_key, "desktop_workspace_pick", side_effect=RuntimeError("database is locked")),
        ):
            inference_key.refresh_inference_key("jwt", ORG_A)

        assert runtime_credential.get_inference_key() == held
        http.schedule_retry.assert_called_once()

    def test_a_busy_lock_drops_a_key_for_another_workspace(self, http, monkeypatch):
        monkeypatch.setattr(inference_key, "_MINT_BUDGET_S", 0.05)
        runtime_credential.set_inference_key(_key(minutes_left=29))

        with (
            inference_key._mint_lock,
            patch.object(inference_key, "desktop_workspace_pick", return_value="ws-2"),
        ):
            inference_key.refresh_inference_key("jwt", ORG_A)

        assert runtime_credential.get_inference_key() is None

    def test_revoke_has_a_short_timeout(self, http):
        inference_key.revoke_inference_key("jwt", _key())

        assert (
            http.delete.call_args.kwargs["timeout"] == inference_key._REVOKE_TIMEOUT_S
        )


class TestConcurrentMints:
    def test_a_slow_older_mint_cannot_install_over_a_newer_pick(self, http):
        import threading

        pick = {"ws": "ws-1"}
        first_post_started, release_first = threading.Event(), threading.Event()

        def post(url, json, **kwargs):
            response = MagicMock()
            response.json.return_value = {"key": f"mdb_{json.get('workspace_id')}"}
            if json.get("workspace_id") == "ws-1":
                first_post_started.set()
                release_first.wait(5)
            return response

        http.post.side_effect = post
        with patch.object(
            inference_key, "desktop_workspace_pick", side_effect=lambda: pick["ws"]
        ):
            old = threading.Thread(
                target=inference_key.refresh_inference_key, args=("jwt", ORG_A)
            )
            old.start()
            first_post_started.wait(5)
            pick["ws"] = "ws-2"  # the user switches workspace mid-mint
            new = threading.Thread(
                target=inference_key.refresh_inference_key, args=("jwt", ORG_A)
            )
            new.start()
            # Give the newer mint time to finish first if nothing holds it back.
            new.join(0.5)
            release_first.set()
            old.join(5)
            new.join(5)

        held = runtime_credential.get_inference_key()
        assert (held.workspace_id, held.value) == ("ws-2", "mdb_ws-2")


class TestManualKey:
    def test_a_refresh_with_a_hand_entered_key_never_mints(self, http):
        inference_key.refresh_inference_key("mdb_manual", ORG_A)

        http.post.assert_not_called()
        http.schedule_retry.assert_not_called()


class TestRetry:
    def test_retries_with_the_latest_hand_over(self):
        runtime_credential.set_minds_credential("jwt-latest")
        runtime_credential.set_organization(ORG_A)
        with patch.object(inference_key, "refresh_inference_key") as refresh:
            inference_key._retry()

        refresh.assert_called_once_with("jwt-latest", ORG_A)

    def test_retries_back_off_to_ten_minutes_and_reset_on_a_mint(self):
        runtime_credential.set_minds_credential("jwt")
        runtime_credential.set_organization(ORG_A)
        delays = []
        with patch.object(inference_key, "httpx") as http, patch.object(inference_key.threading, "Timer") as timer:
            http.post.return_value.json.return_value = {"key": "mdb_new"}
            timer.side_effect = lambda delay, fn: delays.append(delay) or MagicMock()
            for _ in range(6):
                inference_key._schedule_retry()
            inference_key.refresh_inference_key("jwt", ORG_A)
            inference_key._schedule_retry()

        assert delays == [60.0, 120.0, 240.0, 480.0, 600.0, 600.0, 60.0]

    def test_does_nothing_after_sign_out(self):
        with patch.object(inference_key, "refresh_inference_key") as refresh:
            inference_key._retry()

        refresh.assert_not_called()

    def test_only_one_retry_is_pending(self):
        with patch.object(inference_key.threading, "Timer") as timer:
            inference_key._schedule_retry()
            first = timer.return_value
            inference_key._schedule_retry()

        first.cancel.assert_called_once()
        assert timer.call_args.args == (inference_key._RETRY_S * 2, inference_key._retry)
        assert timer.return_value.daemon is True


class TestShutdown:
    """A quit or restart sends SIGTERM, not a blank hand-over, so the lifespan revokes too."""

    async def test_revokes_every_installed_key_with_the_session_token(self):
        from cowork import server

        runtime_credential.set_minds_credential("jwt")
        with patch.object(inference_key, "revoke_all_inference_keys") as revoke:
            await server._revoke_turn_keys()

        revoke.assert_called_once_with("jwt")
        # Cleared first, so a mint still in flight revokes its own key at its post-install check.
        assert runtime_credential.get_minds_credential() is None

    def test_a_mint_landing_after_the_shutdown_revoke_revokes_its_own_key(self, http):
        runtime_credential.clear_minds_credential()  # what the shutdown revoke does first

        inference_key._refresh("jwt", ORG_A, time.monotonic() + 5)

        assert runtime_credential.get_inference_key() is None
        assert http.delete.call_args.args[0].endswith(f"/v1/turn-keys/{http.post.call_args.kwargs['json']['instance_id']}/")

    async def test_does_nothing_when_signed_out(self):
        from cowork import server

        with patch.object(inference_key, "revoke_all_inference_keys") as revoke:
            await server._revoke_turn_keys()

        revoke.assert_not_called()

    async def test_a_failed_revoke_does_not_stop_shutdown(self, caplog):
        from cowork import server

        runtime_credential.set_minds_credential("jwt")
        with patch.object(inference_key, "revoke_all_inference_keys", side_effect=RuntimeError("boom")):
            await server._revoke_turn_keys()

        assert "Could not revoke turn keys at shutdown" in caplog.text


class _StatusError(Exception):
    def __init__(self, status_code):
        super().__init__(status_code)
        self.response = type("R", (), {"status_code": status_code})()


class TestUnansweredMint:
    """A mint can commit and still lose its answer; that key holds a cap slot until it expires."""

    def test_a_lost_answer_is_revoked_after_the_next_good_mint(self, http):
        http.post.side_effect = ConnectionResetError("reset after commit")
        inference_key._refresh("jwt", ORG_A, time.monotonic() + 5)
        lost = http.post.call_args.kwargs["json"]["instance_id"]
        assert lost in inference_key._unanswered

        http.post.side_effect = None
        inference_key._refresh("jwt", ORG_A, time.monotonic() + 5)

        deadline = time.monotonic() + 2
        while not http.delete.called and time.monotonic() < deadline:
            time.sleep(0.01)
        assert http.delete.call_args.args[0].endswith(f"/v1/turn-keys/{lost}/")
        assert inference_key._unanswered == {}

    def test_a_refusal_auth_answered_is_not_tracked(self, http):
        http.post.return_value.raise_for_status.side_effect = _StatusError(401)

        inference_key._refresh("jwt", ORG_A, time.monotonic() + 5)

        assert inference_key._unanswered == {}

    def test_a_server_error_is_tracked(self, http):
        http.post.return_value.raise_for_status.side_effect = _StatusError(502)

        inference_key._refresh("jwt", ORG_A, time.monotonic() + 5)

        assert list(inference_key._unanswered) == [http.post.call_args.kwargs["json"]["instance_id"]]

    def test_sign_out_revokes_a_lost_answer(self, http):
        inference_key._unanswered["desktop-lost"] = datetime.now(timezone.utc) + timedelta(minutes=30)
        inference_key._unanswered["desktop-expired"] = datetime.now(timezone.utc) - timedelta(minutes=1)

        inference_key.revoke_all_inference_keys("jwt")

        revoked = [c.args[0] for c in http.delete.call_args_list]
        assert revoked == [inference_key._turn_keys_url() + "desktop-lost/"]
        assert inference_key._unanswered == {}
