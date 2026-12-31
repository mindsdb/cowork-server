"""Single place that writes a connection to the vault.

Shared by every save path (the probe/form flow and the OAuth flows) so they all
get the same behavior: an identity-derived readable slug (with random fallback),
modify-flow sentinel resolution, explicit ``secure_keys``, and a non-destructive
save that never overwrites a different account.
"""
from __future__ import annotations

import logging
import uuid
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

from anton.utils.datasources import ensure_unique_user_label

from cowork.code_sandbox import PlantedLinkError, refuse_planted_links
from cowork.common.private_project import check_the_users_folder
from cowork.common.settings.app_settings import ConnectorSettings, get_app_settings
from cowork.creators import Changer, changer_for, turn_changer_for
from cowork.managed import (
    ManagedFolder,
    SharedConnection,
    SharedConnections,
    managed_folder,
    reads_shared_registry,
)
from cowork.services.connectors.identity import (
    GITHUB_PR_REFUSAL_FIELD,
    derive_connection_name,
    preserve_github_pr_refusal,
    resolve_keep_sentinels,
    resolve_unique_slug,
    secure_keys_for,
)
from cowork.services.connectors.layered_vault import LayeredDataVault, SharedFrom
from cowork.services.connectors.vault_lock import lock_for

if TYPE_CHECKING:
    from anton.core.datasources.data_vault import LocalDataVault

    from cowork.db.scoped import TenantScope

logger = logging.getLogger(__name__)


class ConnectionNotFoundError(LookupError):
    """An ``extends`` save named a connection that does not exist."""


class ConnectionExistsError(Exception):
    """A ``create_only`` save named a connection that already exists."""


ORG_LOCAL_SAVE_REFUSAL = "Connections for an organization are stored in its data vault, not on this server."


class OrgLocalSaveRefused(PermissionError):
    """A save for an organization reached this server's vault, which no org turn reads."""

    def __init__(self) -> None:
        super().__init__(ORG_LOCAL_SAVE_REFUSAL)


def _refuses_local_save(scope: "TenantScope | None") -> bool:
    """True for an org scope, with or without an org id, and for any save under org tenancy."""
    return (scope is not None and scope.org_mode) or get_app_settings().tenancy_mode == "org"


def own_vault_root(scope: "TenantScope | None" = None) -> Path:
    """The folder of the vault ``scope`` saves into (own_vault_for_scope), and
    the root its record locks are keyed by (vault_lock)."""
    from cowork.db.scoped import scoped_storage_root, scoped_user_storage_root

    # Org mode keys a member's vault per (org, user), as it does memory, so a
    # member never reads, replaces or edits another member's saved keys. The
    # top-level files of the org folder are older org-wide records with no
    # creator; members no longer see them. An org scope with no user (a
    # channel turn registering secrets to scrub) still reads that folder:
    # raising there would leave those older records unscrubbed in channel
    # history. Desktop passes no scope and gets vault_dir unchanged; on an org
    # deployment a missing scope RAISES rather than falling back, because the
    # fallback path is the shared namespace root and saved credentials must
    # never land there.
    base = Path(ConnectorSettings().vault_dir)
    if scope is not None and scope.org_mode and scope.user_id:
        return scoped_user_storage_root(base, scope, store="data-vault")
    return scoped_storage_root(base, scope, store="data-vault")


def data_vault_at(root: Path) -> LocalDataVault:
    """The vault in folder ``root``, the one way the server builds a vault.

    With COWORK_KEY_FILE set it is a SealedDataVault, which seals every
    non-bookkeeping value under the key file; otherwise anton's plain
    LocalDataVault, as on every deployment that hasn't turned sealing on.
    """
    from anton.core.datasources.data_vault import LocalDataVault

    from cowork.common.encryption import sealing_keys
    from cowork.services.connectors.sealed_vault import SealedDataVault

    keys = sealing_keys()
    return LocalDataVault(root) if keys is None else SealedDataVault(root, keys=keys)


def own_vault_for_scope(scope: "TenantScope | None" = None) -> LocalDataVault:
    """The vault ``scope`` saves into, without the operator's managed entries.

    Every read and save of a person's vault, their own or a connection they
    share, starts here, so under the code sandbox a link or hard-linked record
    left in it by agent code before the sandbox fails the read or save here
    (refuse_planted_links) instead of the server following it. Someone else
    reading what they share goes on without it (_shared_sources).

    On the desktop (protect_desktop_project_dirs) the vault is a folder in
    the Cowork home from before the upgrade, which an older build left open
    to other accounts where the umask allowed it. A record another account
    put there would be listed as the user's connection, in the turn's prompt
    and its code's environment. So the vault is used only while every entry
    in it is the user's (check_the_users_folder), and otherwise raises
    PrivateFolderRefused naming the entry.
    """
    root = own_vault_root(scope)
    refuse_planted_links(root)
    if get_app_settings().protect_desktop_project_dirs:
        check_the_users_folder(root)
    return data_vault_at(root)


def _registry_for(scope: "TenantScope | None", managed: ManagedFolder | None) -> SharedConnections:
    """The shared-connection registry ``scope`` reads (reads_shared_registry),
    read live: a malformed one shares nothing and logs an error naming the
    file (SharedRegistry.read_live)."""
    from cowork.db.personal_resources import PersonalResource

    if managed is None or not reads_shared_registry(scope, resource=PersonalResource.CONNECTIONS):
        return SharedConnections(())
    return SharedConnections.read_live(managed.shared_connections_file, logger=logger)


def _shared_sources(
    registry: tuple[SharedConnection, ...], *, own_partition: str | None
) -> tuple[SharedFrom, ...]:
    """The registry's entries other people share, in its order, each with its
    creator's own vault, never their layered one. Each creator's vault is
    opened once, for all of their entries.

    A creator's vault that refuse_planted_links refuses shares nothing: an
    error names the vault and each connection left out, and the reader's
    vault is built without them. So a link left in one person's vault fails
    only that person's own reads, not everyone's who reads what they share.
    """
    from cowork.db.scoped import scope_for_identity

    vaults: dict[tuple[str, str], LocalDataVault | None] = {}
    shared: list[SharedFrom] = []
    for entry in registry:
        if entry.partition_id == own_partition:
            continue
        key = (entry.partition_id, entry.user_id)
        if key not in vaults:
            creator = scope_for_identity(org_id=entry.partition_id, user_id=entry.user_id)
            try:
                vaults[key] = own_vault_for_scope(creator)
            except PlantedLinkError as error:
                vaults[key] = None
                left_out = ", ".join(
                    f"{other.engine}/{other.name}"
                    for other in registry
                    if (other.partition_id, other.user_id) == key
                )
                logger.error(
                    "the shared connections %s are left out until the vault %s is fixed: %s",
                    left_out, own_vault_root(creator), error,
                )
        vault = vaults[key]
        if vault is not None:
            shared.append(SharedFrom(entry=entry, vault=vault))
    return tuple(shared)


def vault_for_scope(scope: "TenantScope | None" = None) -> LocalDataVault | LayeredDataVault:
    """``scope``'s saved connections, for reading and for saving, in a
    request or an operator command.

    On the desktop without a managed folder, and in org tenancy, that is its
    own vault (own_vault_for_scope). With COWORK_MANAGED_DIR set or
    COWORK_TRUST_IDENTITY_HEADERS on, it is a LayeredDataVault: the managed
    folder's connections, the scope's own, then the ones others share with a
    person whose connections are personal (``shared/connections.json``).
    Every save there records its creator, and a save or delete of a
    connection the scope can't change raises SharedConnectionError. A scope
    with no person is the operator view (cowork.creators.changer_for).
    """
    from cowork.db.personal_resources import PersonalResource

    return _vault_changed_by(
        scope=scope, changer=changer_for(scope, resource=PersonalResource.CONNECTIONS)
    )


def _vault_changed_by(
    *, scope: "TenantScope | None", changer: Changer | None
) -> LocalDataVault | LayeredDataVault:
    """vault_for_scope's vault for ``scope``, whose saves and deletes
    ``changer`` makes."""
    own = own_vault_for_scope(scope)
    managed = managed_folder()
    if managed is None and not get_app_settings().trust_identity_headers:
        return own
    registry = _registry_for(scope, managed).root
    own_partition = None if scope is None else scope.org_id
    return LayeredDataVault(
        own=own,
        managed=None if managed is None else data_vault_at(managed.vault_dir),
        shared=_shared_sources(registry, own_partition=own_partition),
        shared_by_own=frozenset(
            (entry.engine, entry.name) for entry in registry if entry.partition_id == own_partition
        ),
        changer=changer,
    )


def turn_vault_for_scope(scope: "TenantScope | None") -> LocalDataVault | LayeredDataVault:
    """The saved connections an in-process turn and an artifact's live backend
    read for ``scope``.

    That is vault_for_scope's: the person's own where connections are
    personal, the base vault where they are shared, the operator's managed
    connections over either and the ones others share after them, and a
    refusal for ``scope=None`` on a partitioned deployment, so an unbound
    turn reads nobody's connections. A save through it, such as the agent's
    own in a turn, lands in the scope's own vault and outlives the turn. A
    turn with no person, such as a scheduled run where schedules are shared,
    is not the operator view: it changes no connection already in the base
    vault (cowork.creators.turn_changer_for).
    """
    from cowork.db.personal_resources import PersonalResource

    return _vault_changed_by(
        scope=scope, changer=turn_changer_for(scope, resource=PersonalResource.CONNECTIONS)
    )


def persist_connection(
    connector_id: str,
    method: str | None,
    name: str,
    credentials: dict,
    *,
    label: str | None = None,
    user_label: str | None = None,
    replace_existing: bool = False,
    extends: bool = False,
    spec_form: dict | None = None,
    create_only: bool = False,
    default_label: str | None = None,
    default_fields: dict[str, str] | None = None,
    vault=None,
    scope: "TenantScope | None" = None,
) -> str:
    """Persist a connection and return the slug used.

    ``name`` (explicit) wins; otherwise the connector's identity-derived slug
    (e.g. gmail → ``user-gmail-com``); otherwise a random fallback. An edit
    (a save carrying keep-sentinels) updates the named record in place; every
    other save is non-destructive — a different account gets a ``-N`` suffix.

    A human ``label`` ("Support", "Personal") — passed explicitly or as a
    ``label`` / ``_label`` field in ``credentials`` — is stored as the non-secret
    ``_label`` so it can name the connection without changing its identity/slug.
    An existing label is preserved when a later save doesn't set one.

    ``user_label`` — passed explicitly or as a ``user_label`` / ``_user_label``
    field in ``credentials`` — is the newer, globally-unique, de-duplicated
    replacement for ``label``; stored as ``_user_label`` and carried forward
    the same way. A brand-new connection that doesn't set one gets
    ``default_label`` when the caller supplied one (e.g. an OAuth connector's
    fetched account/org/workspace name), and otherwise no label at all.

    ``default_label`` only ever applies to a genuinely new connection (see the
    ``existing is None`` branch below) — unlike ``user_label``, it can never
    overwrite a name the user already set on a reconnect/re-save.

    ``replace_existing`` is reserved for an explicit reconnect of the named
    record. It replaces that record atomically after the caller has validated
    the new credential, while retaining its label and picked-file metadata.

    ``extends`` is a later step of a multi-step connect (credentials first,
    tokens after an OAuth grant) adding fields to the named record: stored
    fields this save omits are kept and resubmitted ones are replaced.
    Raises ``ConnectionNotFoundError`` when no record has that name.

    ``spec_form`` is the connection form for a connector the static registry
    doesn't hold (custom or handcrafted), so its ``secret: true`` fields are
    masked even when their names don't look secret.

    ``create_only`` saves under ``name`` only if no record holds it, checked
    under the same record lock as the write; it never falls back to a ``-N``
    suffix. Raises ``ConnectionExistsError`` when the name is taken.

    ``default_fields`` generalizes the same "default once, then sticky"
    behavior ``default_label``/``user_label`` already have, for any other
    per-connector bookkeeping key a caller wants seeded on a genuinely new
    connection but never silently reset on a later reconnect (e.g. HubSpot's
    MCP connector defaulting ``_access_mode`` to ``"read"`` — a token
    refresh/re-auth reaching this same save path must not clobber a value the
    user already upgraded to ``"write"``).

    ``scope`` names the vault saved into and the record lock the save takes
    (own_vault_root); a caller passing ``vault`` passes the scope it built
    that vault for.

    Raises ``OrgLocalSaveRefused`` before the vault is touched for an org
    scope, and for any save under org tenancy: an org's credentials live in
    auth's data vault.
    """
    if _refuses_local_save(scope):
        raise OrgLocalSaveRefused()
    if vault is None:
        vault = vault_for_scope(scope)

    cred = dict(credentials)
    if connector_id == "github":
        cred.pop(GITHUB_PR_REFUSAL_FIELD, None)
    label = str(
        label or cred.pop("label", "") or cred.pop("_label", "") or ""
    ).strip()
    user_label = str(
        user_label or cred.pop("user_label", "") or cred.pop("_user_label", "") or ""
    ).strip()

    base_slug = (
        (name or "").strip()
        or derive_connection_name(connector_id, method, cred)
        or f"{connector_id}-{uuid.uuid4().hex[:8]}"
    )
    # Locked for the same reason ConnectionsService's merge_picked_files/
    # remove_picked_file/patch_token are: this is a read-modify-write against
    # the vault record at (connector_id, base_slug) (the edit case — a brand
    # new connection can't race anything since nothing else references it
    # yet), and an unlocked interleaving with one of those would silently
    # revert whichever side saves first.
    root = own_vault_root(scope)
    with ExitStack() as locks:
        locks.enter_context(lock_for(vault_root=root, engine=connector_id, name=base_slug))
        # Resolve modify-flow "keep" sentinels against the record being
        # updated, so an unchanged secret keeps its stored value instead of
        # persisting the literal sentinel.
        target = vault.read_record(connector_id, base_slug)
        if create_only and target is not None:
            raise ConnectionExistsError(f"A {connector_id} connection named {base_slug!r} already exists.")
        if extends:
            if not (name or "").strip() or target is None:
                raise ConnectionNotFoundError(
                    f"No {connector_id} connection named {base_slug!r} to add these fields to."
                )
            stored = {k: v for k, v in target.get("fields", {}).items() if not k.startswith("_")}
            cred = {**stored, **cred}
        cred, is_edit = resolve_keep_sentinels(cred, target)
        payload = {**cred, "_connector_id": connector_id}
        if method:
            payload["_method"] = method
        elif extends and target["fields"].get("_method"):
            payload["_method"] = target["fields"]["_method"]
        secure_keys = secure_keys_for(connector_id, method, payload, spec_form)
        reconnecting_named_record = replace_existing and bool((name or "").strip()) and target is not None
        if is_edit or reconnecting_named_record or extends:
            slug = base_slug  # an edit targets the named connection — update in place
        else:
            slug = resolve_unique_slug(vault, connector_id, base_slug, payload, secure_keys)
            if slug != base_slug:
                # This save can replace an existing suffixed record while its request is in flight.
                locks.enter_context(lock_for(vault_root=root, engine=connector_id, name=slug))
        # Carry an existing label forward when this save didn't set one (a full save
        # overwrites the record), so editing other fields doesn't drop the label.
        # Same reasoning applies to _picked_files (Google Picker grants) below — a
        # full save here must not silently revoke files the user already granted
        # access to.
        existing = target if slug == base_slug else vault.read_record(connector_id, slug)
        # Carry forward a stored secret this save didn't resupply (e.g. Google
        # Ads' developer_token on a reconnect that doesn't re-collect it). Only
        # from `existing`, the record this save replaces: the record at
        # `base_slug` can belong to a different account that shares the slug.
        existing_fields = (existing or {}).get("fields", {})
        for key in secure_keys_for(connector_id, method, existing_fields, spec_form):
            if key not in payload and existing_fields.get(key):
                payload[key] = existing_fields[key]
        secure_keys = secure_keys_for(connector_id, method, payload, spec_form)
        if extends:
            # A field the record already held as a secret stays one, even if
            # this step's method would not classify it that way.
            secure_keys = sorted(set(secure_keys) | set(target.get("secure_keys") or []))
        if not label:
            label = str((existing or {}).get("fields", {}).get("_label", "")).strip()
        if label:
            payload["_label"] = label
        if not user_label:
            user_label = str((existing or {}).get("fields", {}).get("_user_label", "")).strip()
        if not user_label and existing is None:
            # Only a new connection takes the caller's default. No default
            # means no label; `_user_label` is never a guess like the engine id.
            user_label = str(default_label or "").strip()
        if user_label:
            payload["_user_label"] = ensure_unique_user_label(
                vault, user_label, exclude=(connector_id, slug)
            )
        existing_picked_files = (existing or {}).get("fields", {}).get("_picked_files")
        if existing_picked_files:
            payload.setdefault("_picked_files", existing_picked_files)
        for key, value in (default_fields or {}).items():
            # Carry the existing record's value forward when it has one —
            # never overwrite it. Falls back to `value` (the caller's
            # default) both for a genuinely new connection AND for an
            # existing record that predates this field entirely (found in
            # review: the record-exists-but-lacks-the-key case previously
            # left the key unset rather than backfilled, silently relying
            # on every downstream reader defaulting it the same way).
            prior = (existing.get("fields") or {}).get(key) if existing is not None else None
            payload.setdefault(key, prior if prior is not None else value)
        if connector_id == "github":
            preserve_github_pr_refusal(existing_fields, payload)
        vault.save(connector_id, slug, payload, secure_keys=secure_keys)
        return slug


_LABEL_FIELDS = ("label", "_label", "user_label", "_user_label")


def connection_a_new_save_replaces(
    connector_id: str,
    method: str | None,
    credentials: dict,
    *,
    vault,
    spec_form: dict | None = None,
) -> dict | None:
    """The saved connection that an unnamed save of ``credentials`` would overwrite.

    A connector named from its own fields (Roam's graph, Gmail's address) maps a
    second token for the same account onto the same record, so persist_connection
    replaces it in place. Returns ``{"name", "label"}`` for that record so the
    caller can ask first, or None when the save would create a new connection.
    Follows persist_connection's own naming so the two can't disagree.
    """
    cred = {k: v for k, v in credentials.items() if k not in _LABEL_FIELDS}
    base_slug = derive_connection_name(connector_id, method, cred)
    if not base_slug:
        return None
    payload = {**cred, "_connector_id": connector_id}
    if method:
        payload["_method"] = method
    secure_keys = secure_keys_for(connector_id, method, payload, spec_form)
    slug = resolve_unique_slug(vault, connector_id, base_slug, payload, secure_keys)
    record = vault.read_record(connector_id, slug)
    if record is None:
        return None
    fields = record.get("fields") or {}
    label = str(fields.get("_user_label") or fields.get("_label") or "").strip()
    return {"name": slug, "label": label}


def set_connection_label(engine: str, name: str, label: str, *, vault=None,
                         scope: "TenantScope | None" = None) -> str | None:
    """Set the human label on an existing connection in place. Returns the
    stored value (post-deduplication — may differ from the requested `label`),
    or None if the connection doesn't exist or `label` is blank. Used by the
    agent's learn-and-persist flow (e.g. after the user confirms which address
    is "Support") — updates only the non-secret ``_user_label`` and leaves the
    identity/slug and secrets untouched. ``scope`` names the vault and the
    record lock, as in persist_connection.
    """
    clean_label = str(label or "").strip()
    if not clean_label:
        return None
    if vault is None:
        vault = vault_for_scope(scope)
    with lock_for(vault_root=own_vault_root(scope), engine=engine, name=name):
        record = vault.read_record(engine, name)
        if record is None:
            return None
        fields = dict(record.get("fields") or {})
        stored = ensure_unique_user_label(vault, clean_label, exclude=(engine, name))
        fields["_user_label"] = stored
        vault.save(engine, name, fields, secure_keys=record.get("secure_keys"))
        return stored
