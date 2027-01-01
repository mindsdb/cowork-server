"""The steps of a custom connector's connection test that wait on the member.

The probe stream starts a test; the allow-private and confirm routes continue
it. All three go through here, so a test continues and saves the same way
whichever one runs it.
"""
from __future__ import annotations

import dataclasses
import logging
import time
from typing import Any
from uuid import UUID

from cowork.db.scoped import ScopedSession, TenantScope
from cowork.db.units import conversation_writes, run_db
from cowork.services.connectors.connector_test_run import run_test_request
from cowork.services.connectors.custom_connectors import CustomConnectorService, UnstorableFormError
from cowork.services.connectors.pending_tests import PendingTest, pending_tests
from cowork.services.connectors.persist import ConnectionNotFoundError, persist_connection, vault_for_scope
from cowork.services.conversations import ConversationService

logger = logging.getLogger(__name__)

WAITING_FOR_APPROVAL = "Waiting for you to allow a private address."
WAITING_FOR_CONFIRMATION = "Waiting for you to confirm the test result."
NOT_ALLOWED = "you did not allow the private address."
CANCELLED = "you cancelled the test result."
CONNECTION_CHANGED = "The saved connection changed after this test. Submit the form again to test it as it is now."
CONNECTION_GONE = "The saved connection is gone. Connect it again first."
NOT_SAVED_NOW = "Cowork could not save the connection. Submit the form again."
NOT_LISTED_NOW = "Cowork could not finish adding it. Sign in again to add it."
# Any end the member did not choose: a new form, a closed panel, a cleared form.
ENDED = "the connection test ended before it was answered."


async def advance(entry: PendingTest) -> dict[str, Any]:
    """Run ``entry``'s test with the approvals it has, and park it for the member.

    Returns:
        ``{"private_host_request": {...}}`` with a new ``approval_id`` when a
        private host must be allowed first, else ``{"preview": {...},
        "confirm_id": ...}``.

    Raises:
        ConnectorTestError: when the test fails or its answer is not data.
    """
    outcome = await run_test_request(
        entry.test_request, entry.test_values, secret_names=entry.secret_names, approved=entry.approved,
    )
    if outcome.private_host is not None:
        host = outcome.private_host
        parked = dataclasses.replace(
            entry, kind="approval", asking=(host.key, host.addresses), approved=dict(entry.approved),
            created_at=time.monotonic(),
        )
        approval_id = pending_tests.put(parked)
        return {"private_host_request": {"approval_id": approval_id, **host.to_dict()}}
    parked = dataclasses.replace(
        entry, kind="confirm", asking=None, approved=dict(entry.approved), created_at=time.monotonic(),
    )
    confirm_id = pending_tests.put(parked)
    return {"preview": outcome.preview.to_dict(), "confirm_id": confirm_id}


async def save_definition(scope: TenantScope, connector_id: str, form_spec: dict) -> str | None:
    """Store a tested handcrafted form as the scope's custom connector.

    Local installs only for now: who may publish a connector to a whole
    organization is not decided yet.

    Returns:
        None when saved or skipped, else a line telling the user the
        connection is saved but the connector could not be.
    """
    if scope.org_mode:
        return None
    try:
        await run_db(
            lambda session: CustomConnectorService(session).upsert_from_form(connector_id, form_spec),
            scope=scope,
        )
    except UnstorableFormError as e:
        return f"\nThe connection is saved, but it was not added to your connectors list: {e}\n"
    except Exception:
        logger.exception("Could not save the custom connector definition for %s", connector_id)
        return "\nThe connection is saved, but it could not be added to your connectors list.\n"
    return None


async def save_confirmed(entry: PendingTest) -> tuple[str, str | None, str | None]:
    """Save the connection the member confirmed, and its definition when handcrafted.

    Returns:
        The saved slug, its user label, and a note when the definition could
        not be kept.

    Raises:
        ConnectionChangedError, ConnectionNotFoundError: when the connection a
            follow-up step adds to, or a grant saved, changed or went away
            while the test waited.
    """
    vault = vault_for_scope(entry.scope)
    slug = entry.grant_slug or persist_connection(
        entry.connector_id, entry.method, entry.extends_name or entry.name, entry.credentials,
        label=entry.label, user_label=entry.user_label, extends=bool(entry.extends_name),
        spec_form=entry.form_spec, tested_fields=entry.tested_fields, vault=vault, scope=entry.scope,
    )
    record = vault.read_record(entry.connector_id, slug)
    if record is None:
        raise ConnectionNotFoundError(f"No {entry.connector_id} connection named {slug!r} is saved any more.")
    user_label = str(record.get("fields", {}).get("_user_label", "")).strip() or None
    note = None
    if entry.handcrafted and not entry.extends_name:
        note = await save_definition(entry.scope, entry.connector_id, entry.form_spec)
    return slug, user_label, note


def saved_patch(form_id: str, slug: str) -> dict[str, Any]:
    """The form patch for a connection saved on the member's confirmation."""
    return {
        "form_id": form_id, "title": f"Connected — {slug}", "subtitle": "Saved after you confirmed the test result.",
        "status_text": None, "form_error": None, "_is_probing": False, "_is_success": True,
        "_awaiting_confirmation": False, "_awaiting_private_approval": False,
    }


def failed_patch(form_id: str, reason: str) -> dict[str, Any]:
    """The form patch for a test that failed or was not saved."""
    return {
        "form_id": form_id, "subtitle": "Update the form and try again.", "status_text": None,
        "form_error": reason, "_is_probing": False, "_is_success": False,
        "_awaiting_confirmation": False, "_awaiting_private_approval": False,
    }


def grant_saved_patch(form_id: str, slug: str) -> dict[str, Any]:
    """The form patch for a connection saved from a provider's grant."""
    return {
        "form_id": form_id,
        "title": f"Saved — {slug}",
        "subtitle": "Stored in the vault after the provider's authorization.",
        "status_text": None,
        "_is_probing": False,
        "_is_success": True,
        "actions": [{"id": "dismiss", "label": "Close", "kind": "cancel"}],
    }


def _grant_is_gone(entry: PendingTest) -> bool:
    """Whether the connection ``entry``'s grant saved was deleted since. A
    vault that cannot be read counts as still holding it."""
    try:
        return vault_for_scope(entry.scope).read_record(entry.connector_id, entry.grant_slug) is None
    except Exception:
        logger.exception("Could not check a %s connection after its test ended", entry.connector_id)
        return False


async def end_unconfirmed(entry: PendingTest, reason: str) -> dict[str, Any]:
    """Record that ``entry``'s test ended without a confirmed result, and
    return the form patch that says so.

    A provider's grant was saved before its test, so there the connection
    stays and only the connector's definition is skipped, unless someone
    deleted the connection while the test waited.
    """
    if entry.grant_slug is None or _grant_is_gone(entry):
        await record_outcome(entry, f"Not saved: {reason}")
        return failed_patch(entry.form_id, reason)
    skipped = f"It was not added to your connectors list: {reason}"
    await record_outcome(entry, f"The connection stays saved as `{entry.grant_slug}`. {skipped}")
    return {
        **grant_saved_patch(entry.form_id, entry.grant_slug), "subtitle": skipped, "form_error": None,
        "_awaiting_confirmation": False, "_awaiting_private_approval": False,
    }


def _save_outcome(session: ScopedSession, conversation_id: UUID, text: str) -> None:
    """Save ``text`` as an assistant turn with no events."""
    ConversationService(session).save_assistant_turn(conversation_id, text, [])


async def record_outcome(entry: PendingTest, text: str) -> None:
    """Add one fixed line to the conversation the test ran in, so a reload and
    the agent's next turn see how it ended. Never an id or a preview."""
    if not entry.conversation_id:
        return
    conversation_id = UUID(entry.conversation_id)
    try:
        async with conversation_writes(conversation_id):
            await run_db(lambda session: _save_outcome(session, conversation_id, text), scope=entry.scope)
    except Exception:
        # The form still shows the outcome; only the conversation misses the line.
        logger.exception("Could not record a connection test's outcome in its conversation")
