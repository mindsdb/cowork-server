"""The member answers a waiting custom connector test: allow a private host,
confirm the result, or cancel.

Each answer goes through a single-use id that only the member's form holds.
These run the real probe stream and the real routes, and record the stream and
answer shapes the renderer's tests load
(``tests/fixtures/connector_confirm_stream.json``). Run with
``COWORK_RECORD_FIXTURES=1`` to rewrite that file.
"""
from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path

import httpx
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from sqlmodel import Session, select

from cowork.api.v1.endpoints.connectors import submissions as submissions_endpoint
from cowork.api.v1.endpoints.connectors.submissions import allow_private_route, cancel_route, confirm_route
from cowork.api.v1.permissions import DesktopOnly, SingleUserOnly
from cowork.api.v1.route_walker import declared_permissions
from cowork.common.record_files import MAX_RECORD_BYTES
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, TenantScope
from cowork.handlers import probe as probe_handler
from cowork.models.custom_connector import CustomConnector
from cowork.schemas.connectors import ConnectorTestAnswer
from cowork.server import create_app
from cowork.services.connectors import connector_test_flow, connector_test_run, pending_tests as pending_module
from cowork.services.connectors.connector_test_flow import CANCELLED, CONNECTION_GONE, ENDED, NOT_ALLOWED, NOT_LISTED_NOW
from cowork.services.connectors.pending_tests import PendingTest, PendingTests
from cowork.services.connectors.persist import own_vault_for_scope, vault_for_scope
from cowork.services.connectors.sealed_vault import SEALED_FIELD, SealedDataVault
from tests._connector_test_request import with_test_request
# The mock API and the local vault, database and saved turn are the probe stream's own fixtures.
from tests.test_probe_test_request import ISSUED, PLANNER_FORM, SECRET, VALUES, api, connect, of, saved

FIXTURE = Path(__file__).parent / "fixtures" / "connector_confirm_stream.json"
OTHER_SCOPE = TenantScope(personal=True, org_id="other-person", user_id="other")


def _entry(scope=LOCAL_SCOPE, kind="confirm") -> PendingTest:
    return PendingTest(
        kind=kind, scope=scope, connector_id="planner", method=None, name="", conversation_id=None,
        form_id="fm_aaaaaaaaaa", form_spec={}, test_request={}, test_values={}, credentials={}, secret_names=[],
    )


class TestThePendingStore:
    def test_an_id_answers_only_its_own_scope_and_kind_and_stays_for_them(self):
        store = PendingTests()
        entry_id = store.put(_entry())

        assert store.pop(entry_id, "confirm", OTHER_SCOPE) is None
        assert store.pop(entry_id, "approval", LOCAL_SCOPE) is None
        assert store.pop(entry_id, "confirm", LOCAL_SCOPE) is not None
        assert store.pop(entry_id, "confirm", LOCAL_SCOPE) is None

    def test_an_entry_expires(self, monkeypatch):
        store = PendingTests()
        entry_id = store.put(_entry())
        now = pending_module.time.monotonic()
        monkeypatch.setattr(pending_module.time, "monotonic", lambda: now + 601)
        assert store.pop(entry_id, "confirm", LOCAL_SCOPE) is None

    def test_a_sixth_entry_drops_the_scopes_oldest_only(self):
        store = PendingTests()
        other = store.put(_entry(scope=OTHER_SCOPE))
        ids = [store.put(_entry()) for _ in range(6)]
        assert store.pop(ids[0], "confirm", LOCAL_SCOPE) is None
        assert all(store.pop(i, "confirm", LOCAL_SCOPE) for i in ids[1:])
        assert store.pop(other, "confirm", OTHER_SCOPE) is not None


class TestWhoMayAnswerATest:
    """A person allows a private address only on their own install. Confirm
    and cancel answer wherever a custom connector is tested, each scope for
    its own test (TestTheStore, and the shared deployment tests in
    test_probe_test_request.py)."""

    @pytest.mark.parametrize(("path", "permission"), [
        ("/allow-private", SingleUserOnly), ("/confirm", DesktopOnly), ("/cancel", DesktopOnly),
    ])
    def test_each_route_declares_who_may_call_it(self, path, permission):
        [route] = [r for r in create_app().routes if getattr(r, "path", "") == f"/api/v1/connectors/submissions{path}"]
        assert permission in declared_permissions(route)

    @pytest.fixture
    def shared_client(self, personal_deployment, tmp_path, monkeypatch):
        monkeypatch.setenv("COWORK_HOME", str(tmp_path / "home"))
        get_app_settings.cache_clear()
        return TestClient(create_app())

    @pytest.fixture
    def org_client(self, org_deployment, tmp_path, monkeypatch):
        monkeypatch.setenv("COWORK_HOME", str(tmp_path / "home"))
        get_app_settings.cache_clear()
        return TestClient(create_app())

    UNKNOWN = {"confirm_id": "no-such-test"}
    PERSON = {"X-User-Id": "11111111-1111-4111-8111-111111111111", "X-Organization-Id": "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"}

    def _shared(self, client, path, body):
        headers = {"Authorization": "Bearer personal-deployment-test-token", **self.PERSON}
        return client.post(f"/api/v1/connectors/submissions{path}", json=body, headers=headers)

    def test_allowing_a_private_address_is_refused_on_a_shared_deployment(self, shared_client):
        response = self._shared(shared_client, "/allow-private", {"approval_id": "no-such-test"})
        assert response.status_code == 403

    def test_confirm_runs_on_a_shared_deployment(self, shared_client):
        response = self._shared(shared_client, "/confirm", self.UNKNOWN)
        assert response.status_code == 404

    def test_cancel_runs_on_a_shared_deployment(self, shared_client):
        response = self._shared(shared_client, "/cancel", self.UNKNOWN)
        assert response.status_code == 204

    @pytest.mark.parametrize("path", ["/confirm", "/cancel"])
    def test_confirm_and_cancel_are_refused_in_org_mode(self, org_client, path):
        """DesktopOnly's require_local_tenancy gives the 403, before the body is read."""
        response = org_client.post(f"/api/v1/connectors/submissions{path}", json=self.UNKNOWN, headers=self.PERSON)
        assert response.status_code == 403


def _normal(value):
    """``value`` with every random id, timestamp and sequence replaced, for the fixture."""
    text = json.dumps(value, sort_keys=True)
    text = re.sub(r'"(confirm_id|approval_id|id|item_id|assistant_message_id)": "[^"]+"', r'"\1": "<\1>"', text)
    text = re.sub(r'"conversation_id": "[^"]+"', '"conversation_id": "<conversation_id>"', text)
    text = re.sub(r"planner-[0-9a-f]{8}", "planner-<slug>", text)
    return json.loads(text)


def _check_fixture(recorded: dict) -> None:
    """Compare with the committed fixture, or rewrite it when asked to."""
    if os.environ.get("COWORK_RECORD_FIXTURES") == "1":
        FIXTURE.write_text(json.dumps(recorded, indent=2, sort_keys=True) + "\n")
    assert json.loads(FIXTURE.read_text()) == recorded


class TestTheMemberAnswers:
    @pytest.mark.asyncio
    async def test_a_client_credentials_api_queried_by_post_saves_once_confirmed(self, api, saved, monkeypatch):
        events = await connect(PLANNER_FORM, VALUES, saved)
        [preview] = of(events, "connector.test_preview")
        assert saved.vault.list_connections() == []

        answer = await confirm_route(ConnectorTestAnswer(confirm_id=preview["confirm_id"]), LOCAL_SCOPE)

        [connection] = saved.vault.list_connections()
        assert answer["saved_slug"] == connection["name"]
        assert saved.vault.read_record("planner", connection["name"])["fields"]["client_secret"] == SECRET
        with Session(saved.engine) as session:
            assert [r.connector_id for r in session.exec(select(CustomConnector)).all()] == ["planner"]
        assert saved.turns[-1]["text"].startswith(f"Saved as `{connection['name']}`.")
        assert preview["confirm_id"] not in json.dumps(saved.turns)
        with pytest.raises(HTTPException) as again:
            await confirm_route(ConnectorTestAnswer(confirm_id=preview["confirm_id"]), LOCAL_SCOPE)
        assert again.value.status_code == 404
        recorded = {"stream": _normal(events), "confirm": _normal(answer)}

        events = await connect(PLANNER_FORM, VALUES, saved)
        [cancelled] = of(events, "connector.test_preview")
        await cancel_route(ConnectorTestAnswer(confirm_id=cancelled["confirm_id"]), LOCAL_SCOPE)
        assert saved.turns[-1]["text"] == f"Not saved: {CANCELLED}"
        recorded["private"] = await self._private_flow(api, saved, monkeypatch)
        _check_fixture(recorded)

    async def _private_flow(self, api, saved, monkeypatch) -> dict:
        monkeypatch.setattr(connector_test_run, "_RESOLVER", lambda host, port, type=None: [(None, None, None, "", ("10.0.0.5", 443))])
        events = await connect(PLANNER_FORM, VALUES, saved)
        asks = []
        [ask] = of(events, "connector.private_host_request")
        for _ in range(3):
            asks.append(ask)
            answer = await allow_private_route(ConnectorTestAnswer(approval_id=ask["approval_id"]), LOCAL_SCOPE)
            if "private_host_request" not in answer:
                break
            ask = answer["private_host_request"]
        assert [a["step"] for a in asks] == ["token", "data"]
        assert {r.url.host for r in api.requests[-2:]} == {"10.0.0.5"}
        assert set(answer) == {"preview", "confirm_id"}
        return {"stream": _normal(events), "allow": _normal(answer)}

    @pytest.mark.asyncio
    async def test_another_scope_cannot_answer_and_leaves_the_test_waiting(self, api, saved):
        [preview] = of(await connect(PLANNER_FORM, VALUES, saved), "connector.test_preview")
        answer = ConnectorTestAnswer(confirm_id=preview["confirm_id"])

        with pytest.raises(HTTPException) as exc:
            await confirm_route(answer, OTHER_SCOPE)
        assert exc.value.status_code == 404
        await cancel_route(answer, OTHER_SCOPE)
        await confirm_route(answer, LOCAL_SCOPE)
        assert len(saved.vault.list_connections()) == 1

    @pytest.mark.asyncio
    async def test_dont_allow_drops_the_test_and_says_so(self, api, saved, monkeypatch):
        monkeypatch.setattr(connector_test_run, "_RESOLVER", lambda host, port, type=None: [(None, None, None, "", ("10.0.0.5", 443))])
        [ask] = of(await connect(PLANNER_FORM, VALUES, saved), "connector.private_host_request")

        await cancel_route(ConnectorTestAnswer(approval_id=ask["approval_id"]), LOCAL_SCOPE)

        assert saved.turns[-1]["text"] == f"Not saved: {NOT_ALLOWED}" and api.requests == []
        with pytest.raises(HTTPException):
            await allow_private_route(ConnectorTestAnswer(approval_id=ask["approval_id"]), LOCAL_SCOPE)

    @pytest.mark.asyncio
    async def test_a_failure_after_allowing_returns_the_failure_patch(self, api, saved, monkeypatch):
        monkeypatch.setattr(connector_test_run, "_RESOLVER", lambda host, port, type=None: [(None, None, None, "", ("10.0.0.5", 443))])
        api.rows = {"access_token": ISSUED, "token_type": "bearer"}
        [ask] = of(await connect(PLANNER_FORM, VALUES, saved), "connector.private_host_request")
        answer = await allow_private_route(ConnectorTestAnswer(approval_id=ask["approval_id"]), LOCAL_SCOPE)
        answer = await allow_private_route(ConnectorTestAnswer(approval_id=answer["private_host_request"]["approval_id"]), LOCAL_SCOPE)

        assert answer["patch"]["form_error"] == "The data step's answer is a token, not data."
        assert saved.vault.list_connections() == []

    @pytest.mark.asyncio
    async def test_cancel_takes_exactly_one_id(self):
        for answer in (ConnectorTestAnswer(), ConnectorTestAnswer(approval_id="a", confirm_id="b")):
            with pytest.raises(HTTPException) as exc:
                await cancel_route(answer, LOCAL_SCOPE)
            assert exc.value.status_code == 422

    @pytest.mark.asyncio
    async def test_an_unknown_id_is_a_404(self):
        with pytest.raises(HTTPException) as exc:
            await confirm_route(ConnectorTestAnswer(confirm_id="nope"), LOCAL_SCOPE)
        assert exc.value.status_code == 404


FLAG = "flag-value-6150"
_RESERVED = re.compile(
    r"The saved connection planner can't be saved: the field name _sealed is reserved for "
    r"the sealed mark\. Rename the field and save again\."
)
_TOO_LARGE = re.compile(
    r"The saved connection planner is too large to save: sealed, its record file would be "
    rf"larger than the limit of {MAX_RECORD_BYTES} bytes\."
)


class TestAKeyedSaveTheVaultRefuses:
    """With a key file, SealedDataVault.save refuses a field named like the sealed mark and a record
    too large to read back once sealed. The member's form and the conversation give the vault's
    reason, built from the waiting entry and naming the connector, never a value, not a generic failure that submitting the
    form again can't get past."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("field", "value", "reason"),
        [(SEALED_FIELD, FLAG, _RESERVED), ("notes", FLAG + "x" * MAX_RECORD_BYTES, _TOO_LARGE)],
        ids=["field-named-like-the-mark", "too-large-once-sealed"],
    )
    async def test_the_form_and_the_conversation_say_why_and_nothing_is_saved(
        self, api, saved, key_file, sharepoint_stores, monkeypatch, caplog, field, value, reason,
    ):
        for module in (probe_handler, connector_test_flow):
            monkeypatch.setattr(module, "vault_for_scope", vault_for_scope)
        form = {**PLANNER_FORM, "fields": [*PLANNER_FORM["fields"], {"name": field, "label": field, "type": "text"}]}
        [preview] = of(await connect(form, {**VALUES, field: value}, saved), "connector.test_preview")

        with caplog.at_level(logging.DEBUG):
            answer = await confirm_route(ConnectorTestAnswer(confirm_id=preview["confirm_id"]), LOCAL_SCOPE)

        assert set(answer) == {"patch"} and answer["patch"]["_is_success"] is False
        assert reason.fullmatch(answer["patch"]["form_error"]), answer["patch"]["form_error"]
        assert saved.turns[-1]["text"] == f"Not saved: {answer['patch']['form_error']}"
        vault = own_vault_for_scope(LOCAL_SCOPE)
        assert isinstance(vault, SealedDataVault) and vault.list_connections() == []
        with Session(saved.engine) as session:
            assert session.exec(select(CustomConnector)).all() == []
        assert [r for r in caplog.records if r.name == submissions_endpoint.logger.name and r.levelno >= logging.ERROR] == []
        shown = json.dumps(answer) + json.dumps(saved.turns[-1]["text"]) + caplog.text
        assert FLAG not in shown and SECRET not in shown


CANCEL_URL = "/api/v1/connectors/submissions/cancel"
CONFIRM_URL = "/api/v1/connectors/submissions/confirm"
# The api fixture swaps httpx.AsyncClient for the mock provider; the app is called with the real one.
_APP_CLIENT = httpx.AsyncClient


async def _post(url: str, body: dict) -> httpx.Response:
    """POST through the real app, so the query string and body are parsed as a client sends them."""
    transport = httpx.ASGITransport(app=create_app())
    async with _APP_CLIENT(transport=transport, base_url="http://testserver") as client:
        return await client.post(url, json=body)


class TestWhyAWaitingTestEnded:
    """The cancel route records whether the member declined or the test ended another way."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("query", "text"), [
        ("?reason=declined", CANCELLED),
        ("", CANCELLED),
        ("?reason=ended", ENDED),
        ("?reason=something_newer", ENDED),
    ], ids=["declined", "no-reason", "ended", "unknown"])
    async def test_a_waiting_confirmation(self, api, saved, query, text):
        [preview] = of(await connect(PLANNER_FORM, VALUES, saved), "connector.test_preview")
        body = {"confirm_id": preview["confirm_id"]}

        assert (await _post(CANCEL_URL + query, body)).status_code == 204

        assert saved.turns[-1]["text"] == f"Not saved: {text}"
        assert (await _post(CONFIRM_URL, body)).status_code == 404
        assert saved.vault.list_connections() == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("query", "text"), [
        ("?reason=declined", NOT_ALLOWED),
        ("", NOT_ALLOWED),
        ("?reason=ended", ENDED),
        ("?reason=something_newer", ENDED),
    ], ids=["declined", "no-reason", "ended", "unknown"])
    async def test_a_waiting_private_address(self, api, saved, monkeypatch, query, text):
        monkeypatch.setattr(connector_test_run, "_RESOLVER", lambda host, port, type=None: [(None, None, None, "", ("10.0.0.5", 443))])
        [ask] = of(await connect(PLANNER_FORM, VALUES, saved), "connector.private_host_request")

        assert (await _post(CANCEL_URL + query, {"approval_id": ask["approval_id"]})).status_code == 204

        assert saved.turns[-1]["text"] == f"Not saved: {text}" and api.requests == []
        with pytest.raises(HTTPException):
            await allow_private_route(ConnectorTestAnswer(approval_id=ask["approval_id"]), LOCAL_SCOPE)


class TestADraftConversation:
    """The form can be submitted from a conversation that is not saved yet,
    under an id that is not a UUID. Every answer then still works, and no line
    is recorded, since there is no conversation to hold it."""

    @pytest.fixture(autouse=True)
    def _draft(self, saved):
        saved.conversation_id = "draft"

    @pytest.mark.asyncio
    async def test_confirm_saves_once_and_answers(self, api, saved):
        [preview] = of(await connect(PLANNER_FORM, VALUES, saved), "connector.test_preview")
        response = await _post(CONFIRM_URL, {"confirm_id": preview["confirm_id"]})
        [connection] = saved.vault.list_connections()
        assert response.status_code == 200 and response.json()["saved_slug"] == connection["name"]
        assert saved.turns == []

    @pytest.mark.asyncio
    async def test_cancel_answers(self, api, saved):
        [preview] = of(await connect(PLANNER_FORM, VALUES, saved), "connector.test_preview")
        assert (await _post(CANCEL_URL, {"confirm_id": preview["confirm_id"]})).status_code == 204
        assert saved.vault.list_connections() == [] and saved.turns == []

    @pytest.mark.asyncio
    async def test_a_failure_after_allowing_a_private_address_answers(self, api, saved, monkeypatch):
        monkeypatch.setattr(connector_test_run, "_RESOLVER", lambda host, port, type=None: [(None, None, None, "", ("10.0.0.5", 443))])
        api.rows = {"rows": []}
        [ask] = of(await connect(PLANNER_FORM, VALUES, saved), "connector.private_host_request")
        answer = await allow_private_route(ConnectorTestAnswer(approval_id=ask["approval_id"]), LOCAL_SCOPE)
        answer = await allow_private_route(ConnectorTestAnswer(approval_id=answer["private_host_request"]["approval_id"]), LOCAL_SCOPE)
        assert answer["patch"]["form_error"] == "The data step's answer holds no data."


GRANT_FORM = with_test_request({
    "form_id": "fm_dddddddddd", "engine": "planner", "title": "Connect Planner",
    "methods": [{
        "id": "oauth", "label": "Sign in", "submit_action": "oauth_launch",
        "oauth": {"auth_url": "https://planner.example.com/auth", "token_url": "https://planner.example.com/token"},
    }],
}, field="access_token")


class TestAGrantStaysSavedWhenItsTestIsNotConfirmed:
    """A provider's grant is saved before its test. However the test ends, the
    conversation and the form say that it stays and that only the connector's
    definition was skipped."""

    async def _waiting(self, saved, kind: str) -> tuple[dict, str]:
        """The event a grant's test waits on, and the slug its connection was saved under."""
        events = await connect(GRANT_FORM, {"access_token": "granted-token"}, saved, method="oauth")
        [waiting] = of(events, kind)
        [connection] = saved.vault.list_connections()
        return waiting, connection["name"]

    def _check(self, saved, slug: str, reason: str) -> None:
        """The line names the saved connection, which is still there, and no definition was kept."""
        assert saved.turns[-1]["text"] == (
            f"The connection stays saved as `{slug}`. It was not added to your connectors list: {reason}"
        )
        assert [c["name"] for c in saved.vault.list_connections()] == [slug]
        with Session(saved.engine) as session:
            assert session.exec(select(CustomConnector)).all() == []

    def _check_patch(self, patch: dict, slug: str, reason: str) -> None:
        """The form ends as saved, with the reason, and waits for nothing."""
        assert patch["title"] == f"Saved — {slug}" and patch["_is_success"] is True
        assert patch["subtitle"] == f"It was not added to your connectors list: {reason}" and patch["form_error"] is None
        assert patch["_awaiting_confirmation"] is False and patch["_awaiting_private_approval"] is False

    @pytest.mark.asyncio
    @pytest.mark.parametrize(("why", "reason"), [("declined", CANCELLED), ("ended", ENDED)])
    async def test_a_cancelled_preview(self, api, saved, why, reason):
        waiting, slug = await self._waiting(saved, "connector.test_preview")
        await cancel_route(ConnectorTestAnswer(confirm_id=waiting["confirm_id"]), LOCAL_SCOPE, reason=why)
        self._check(saved, slug, reason)

    @pytest.mark.asyncio
    async def test_a_private_address_that_is_not_allowed(self, api, saved, monkeypatch):
        monkeypatch.setattr(connector_test_run, "_RESOLVER", lambda host, port, type=None: [(None, None, None, "", ("10.0.0.5", 443))])
        waiting, slug = await self._waiting(saved, "connector.private_host_request")
        await cancel_route(ConnectorTestAnswer(approval_id=waiting["approval_id"]), LOCAL_SCOPE)
        self._check(saved, slug, NOT_ALLOWED)

    @pytest.mark.asyncio
    async def test_a_test_that_fails_once_the_address_is_allowed(self, api, saved, monkeypatch):
        monkeypatch.setattr(connector_test_run, "_RESOLVER", lambda host, port, type=None: [(None, None, None, "", ("10.0.0.5", 443))])
        api.rows = {"rows": []}
        waiting, slug = await self._waiting(saved, "connector.private_host_request")

        answer = await allow_private_route(ConnectorTestAnswer(approval_id=waiting["approval_id"]), LOCAL_SCOPE)

        self._check(saved, slug, "The data step's answer holds no data.")
        self._check_patch(answer["patch"], slug, "The data step's answer holds no data.")

    @pytest.mark.asyncio
    async def test_a_confirm_that_fails(self, api, saved, monkeypatch):
        waiting, slug = await self._waiting(saved, "connector.test_preview")

        def unreadable(connector_id, name):
            raise OSError("the vault cannot be read")

        with monkeypatch.context() as broken:
            broken.setattr(saved.vault, "read_record", unreadable)
            answer = await confirm_route(ConnectorTestAnswer(confirm_id=waiting["confirm_id"]), LOCAL_SCOPE)

        self._check(saved, slug, NOT_LISTED_NOW)
        self._check_patch(answer["patch"], slug, NOT_LISTED_NOW)

    @pytest.mark.asyncio
    async def test_a_connection_deleted_while_its_test_waited_is_not_called_saved(self, api, saved):
        waiting, slug = await self._waiting(saved, "connector.test_preview")
        saved.vault.delete("planner", slug)
        await cancel_route(ConnectorTestAnswer(confirm_id=waiting["confirm_id"]), LOCAL_SCOPE)
        assert saved.turns[-1]["text"] == f"Not saved: {CANCELLED}"

    @pytest.mark.asyncio
    async def test_confirming_a_deleted_connection_says_it_is_gone(self, api, saved):
        waiting, slug = await self._waiting(saved, "connector.test_preview")
        saved.vault.delete("planner", slug)

        answer = await confirm_route(ConnectorTestAnswer(confirm_id=waiting["confirm_id"]), LOCAL_SCOPE)

        assert set(answer) == {"patch"} and answer["patch"]["form_error"] == CONNECTION_GONE
        assert saved.turns[-1]["text"] == f"Not saved: {CONNECTION_GONE}"
        with Session(saved.engine) as session:
            assert session.exec(select(CustomConnector)).all() == []


@pytest.fixture(autouse=True)
def _fresh_store(monkeypatch):
    """Each test starts with no waiting tests, wherever the store is read."""
    fresh = PendingTests()
    for module in (pending_module, submissions_endpoint):
        monkeypatch.setattr(module, "pending_tests", fresh)
    from cowork.services.connectors import connector_test_flow

    monkeypatch.setattr(connector_test_flow, "pending_tests", fresh)
