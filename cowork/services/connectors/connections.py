from __future__ import annotations

import json

from anton.core.datasources.data_vault import is_secret_key

from cowork.db.scoped import TenantScope
from cowork.schemas.connectors import ConnectionDetailResponse, ConnectionSummaryResponse
from cowork.services.connectors import app_held, slack_rest
from cowork.services.connectors.custom_mcp import is_custom_mcp
from cowork.services.connectors.identity import (
    GITHUB_PR_REFUSAL_FIELD,
    VAULT_KEEP_SENTINEL as _SENTINEL,
    connection_display_name,
    connection_label,
    fine_grained_github_token,
    preserve_github_pr_refusal,
)
from cowork.services.connectors.layered_vault import CREATED_BY_FIELD, LayeredDataVault
from cowork.services.connectors.persist import own_vault_root, vault_for_scope
from cowork.services.connectors.specs._registry import registry
from cowork.services.connectors.vault_lock import lock_for


class ConnectionsService:
    """Reads/writes the persisted connector vault (saved credentials).

    Org mode keys the vault per member (own_vault_root); local mode uses the
    shared root unchanged. ``scope``
    must be supplied by the caller (a request's ``TenantScope``, not
    recovered from anywhere else). The module-level ``service`` singleton
    below is LOCAL-MODE ONLY and must never be used to serve an org request.

    Every read and write goes through vault_for_scope, so a scope lists and
    reads the operator's managed connections and the ones others share with
    it beside its own. ``managed`` marks a connection the caller can't
    change, ``shared`` one shared with the caller (LayeredDataVault.is_shared),
    and every write to one the caller can't change raises
    SharedConnectionError.
    """

    def __init__(self, scope: TenantScope | None = None) -> None:
        self.scope = scope

    def _vault(self):
        return vault_for_scope(self.scope)

    def _lock(self, engine: str, name: str):
        """The record lock every read-modify-write here takes, keyed by this
        scope's own vault (vault_lock)."""
        return lock_for(vault_root=own_vault_root(self.scope), engine=engine, name=name)

    @staticmethod
    def _can_change_in(vault, engine: str, name: str) -> bool:
        return not isinstance(vault, LayeredDataVault) or vault.can_change(engine, name)

    @staticmethod
    def _is_shared_in(vault, engine: str, name: str) -> bool:
        return isinstance(vault, LayeredDataVault) and vault.is_shared(engine, name)

    def can_change(self, engine: str, name: str) -> bool:
        """Whether the caller may save or delete this connection: false for
        the operator's managed ones, for one someone else shares, and where
        connections are shared for one the caller didn't create
        (LayeredDataVault.can_change). True for one that doesn't exist."""
        return self._can_change_in(self._vault(), engine, name)

    def _read_record(self, vault, engine: str, name: str) -> dict | None:
        """Full on-disk record via read_record() when the vault supports
        it, else a load()+wrap fallback for older vault shims that only
        expose the fields dict. Shared by every method below — the fallback
        shape must stay consistent or callers reading `secure_keys` off it
        would silently regress."""
        if hasattr(vault, "read_record"):
            return vault.read_record(engine, name)
        raw = vault.load(engine, name)
        return {"engine": engine, "name": name, "fields": raw} if raw is not None else None

    @staticmethod
    def _load_picked_files(fields: dict) -> list[dict]:
        try:
            return json.loads(fields.get("_picked_files") or "[]")
        except (json.JSONDecodeError, TypeError):
            return []

    def list(self, specs: dict[str, dict] | None = None) -> list[ConnectionSummaryResponse]:
        """Summarize every saved connection for the connections list.

        Args:
            specs: Connector specs keyed by id, used for each card's label and
                logo. Defaults to the static registry; the endpoint passes the
                scope's catalog so custom connectors are named too.

        Returns:
            One summary per vault record.
        """
        specs = registry.get_connectors() if specs is None else specs
        vault = self._vault()
        result = []
        for item in vault.list_connections():
            engine = item.get("engine", "")
            name = item.get("name", "")
            spec = specs.get(engine) or {}
            # Load the record's fields to derive a human display name (label or
            # identity) so the card shows e.g. "Support" / "user@gmail.com"
            # instead of the opaque slug.
            record = self._read_record(vault, engine, name)
            fields = (record or {}).get("fields") if record else {}
            fields = fields or {}
            if is_custom_mcp(engine):
                fields = self._held_custom_fields(name)
            user_label = connection_label(fields)
            method = fields.get("_method")
            access_mode = None
            # A custom MCP connection runs the tools the user picked, so no
            # access mode describes it.
            if method == app_held.MCP_METHOD and not is_custom_mcp(engine):
                access_mode = app_held.effective_access_mode(own_vault_root(self.scope), engine, name, fields)
            elif slack_rest.is_slack_rest(engine, fields):
                access_mode = slack_rest.ACCESS_MODE
            result.append(ConnectionSummaryResponse(
                engine=engine,
                name=name,
                display_name=connection_display_name(fields, engine),
                created_at=item.get("created_at"),
                label=spec.get("label"),
                user_label=user_label,
                logo=spec.get("logo"),
                logo_color=spec.get("logo_color"),
                status=(fields or {}).get("status"),
                custom=bool(spec.get("custom")),
                managed=not self._can_change_in(vault, engine, name),
                shared=self._is_shared_in(vault, engine, name),
                method=method,
                access_mode=access_mode,
                github_pr_permission_refused=(
                    True if engine == "github" and fields.get(GITHUB_PR_REFUSAL_FIELD) == "true" else None
                ),
            ))
        return result

    def _held_custom_fields(self, name: str) -> dict[str, str]:
        """A custom MCP connection's fields as the list and detail show them:
        its method and the label held in memory, nothing from the vault file,
        which agent code can write."""
        fields = {"_method": "mcp"}
        label = app_held.held_custom(own_vault_root(self.scope), name).get("label")
        if label:
            fields["_label"] = label
        return fields

    def mcp_access_token(self, engine: str, name: str) -> str | None:
        """The stored access token of an MCP-method connection, for a server-side
        tool call on the user's behalf; None for any other connection."""
        record = self._read_record(self._vault(), engine, name)
        fields = (record or {}).get("fields") or {}
        if fields.get("_method") != "mcp":
            return None
        fields = app_held.overlay(own_vault_root(self.scope), engine, name, fields, keys=("access_token",))
        return fields.get("access_token") or None

    def get(self, engine: str, name: str) -> ConnectionDetailResponse | None:
        vault = self._vault()
        record = self._read_record(vault, engine, name)
        if record is None:
            return None

        if is_custom_mcp(engine):
            fields: dict = self._held_custom_fields(name)
        else:
            fields = app_held.overlay(
                own_vault_root(self.scope), engine, name, dict(record.get("fields") or {}), keys=("access_mode",)
            )
        # Mask secrets. Prefer the record's explicit secure_keys; fall back to the
        # name heuristic so records saved before secure_keys was persisted don't
        # leak their secret values through this endpoint.
        secure_keys = record.get("secure_keys")
        masked_keys: list[str] = []
        for key in list(fields):
            if not key.startswith("_") and is_secret_key(key, secure_keys):
                fields[key] = _SENTINEL
                masked_keys.append(key)

        display_name = connection_display_name(fields, engine)
        user_label = connection_label(fields)
        # Pop both out of `fields` (still needed — see below), just without
        # re-adding either as `fields["label"]`/`fields["user_label"]` the way
        # the old code echoed `_label`. `fields` is echoed back to the
        # frontend as the raw credential-field map (masked secrets aside);
        # `_user_label`/`_label` are bookkeeping, not credentials, and the
        # mask loop above skips `_`-prefixed keys entirely (only
        # `_connector_id`/`_method` are popped today) — leaving them in would
        # ship two internal keys to the client as if they were unknown form
        # fields, and if the edit form ever echoed them back unchanged on
        # save, `persist_connection` would pop `user_label` from `credentials`
        # again and treat it as an explicit value, closing an unintended loop.
        fields.pop("_user_label", None)
        fields.pop("_label", None)
        # Who created it is the vault's bookkeeping, not a credential field.
        fields.pop(CREATED_BY_FIELD, None)
        if engine == "github":
            fields.pop(GITHUB_PR_REFUSAL_FIELD, None)
        return ConnectionDetailResponse(
            engine=record.get("engine", engine),
            name=record.get("name", name),
            display_name=display_name,
            user_label=user_label,
            created_at=record.get("created_at"),
            updated_at=record.get("updated_at"),
            connector_id=fields.pop("_connector_id", None),
            method=fields.pop("_method", None),
            fields=fields,
            secure_keys=masked_keys,
            managed=not self._can_change_in(vault, engine, name),
            shared=self._is_shared_in(vault, engine, name),
        )

    def runtime_fields(self, engine: str, name: str) -> dict | None:
        """Return an internal-only credential copy for a connector runtime.

        API response models must continue to use :meth:`get`, which masks
        secrets. Coding integration adapters use this method only inside the
        local server process and never serialize its result.
        """
        record = self._read_record(self._vault(), engine, name)
        if record is None:
            return None
        # An MCP connection's token may be held in memory only, not in the file.
        return app_held.overlay(
            own_vault_root(self.scope), engine, name, dict(record.get("fields") or {}), keys=("access_token",)
        )

    def mark_github_pr_permission_refusal(self, name: str, *, token: str) -> None:
        """Remember a refusal only on the editable connection whose current token made the request."""
        vault = self._vault()
        with self._lock("github", name):
            if not self._can_change_in(vault, "github", name):
                return
            record = self._read_record(vault, "github", name)
            if record is None:
                return
            fields = dict(record.get("fields") or {})
            if not token or fine_grained_github_token(fields) != token or fields.get(GITHUB_PR_REFUSAL_FIELD) == "true":
                return
            fields[GITHUB_PR_REFUSAL_FIELD] = "true"
            vault.save("github", name, fields, secure_keys=record.get("secure_keys"))

    def patch_token(self, engine: str, name: str, updates: dict) -> bool:
        """Merge ``updates`` into an existing vault entry's fields.

        Generic by design — it writes whatever keys ``updates`` contains,
        merged over the record's existing fields; it does not itself
        restrict which keys can be written. Two real callers rely on that:
        the `PATCH .../token` endpoint restricts itself to
        ``access_token``/``expires_at``/``status`` (``refresh_token`` is
        never stored here — it lives in the OS keychain) via its own
        ``_PATCH_TOKEN_VAULT_FIELDS`` allowlist before calling this; the
        `PATCH .../access-mode` endpoint (ENG-487) reuses this same method
        to write ``_access_mode`` instead. Don't add a key restriction
        here — it would silently break the second caller.

        Returns ``False`` if the entry does not exist.
        """
        vault = self._vault()
        with self._lock(engine, name):
            record = self._read_record(vault, engine, name)
            if record is None:
                return False
            fields = dict(record.get("fields") or {})
            secure_keys = record.get("secure_keys")
            fields.update(updates)
            if engine == "github":
                preserve_github_pr_refusal(record.get("fields") or {}, fields)
            vault.save(engine, name, fields, secure_keys=secure_keys)
            return True

    def merge_picked_files(self, engine: str, name: str, files: list[dict]) -> list[dict] | None:
        """Merge newly Google-Picker-granted files into the connection's
        persisted `_picked_files` list (deduped by id), and store it back
        as a JSON string field.

        Each file carries a `projects` list — the project(s) it was
        explicitly added to (empty when picked from connection-details,
        which has no project context). On conflict (same file id picked
        again, possibly for a different project), the two `projects`
        lists are UNIONed rather than one overwriting the other — a file
        already showing under Project A shouldn't disappear from it just
        because it was also just added to Project B. Every other field
        (name, mimeType, etc.) is refreshed from the newest pick.

        Storing it as a vault field (not a side table) means it flows
        through the existing `inject_env` namespacing for free, without
        any extra plumbing. The leading underscore matters: it's the
        vault's existing convention for internal bookkeeping fields
        (`_label`, `_connector_id`, `_method`) that the agent-visible
        "Connected Data Sources" credential listing skips — this field is
        picker metadata, not a credential, and must not be listed
        alongside real OAuth tokens where the agent might mistake it for
        one and try to use it as an auth parameter.

        Returns the merged list, or None if the connection doesn't exist.
        """
        vault = self._vault()
        with self._lock(engine, name):
            record = self._read_record(vault, engine, name)
            if record is None:
                return None

            fields = dict(record.get("fields") or {})
            secure_keys = record.get("secure_keys")
            existing = self._load_picked_files(fields)

            by_id = {f["id"]: f for f in existing if isinstance(f, dict) and "id" in f}
            for f in files:
                fid = f.get("id")
                if fid is None:
                    continue
                prior = by_id.get(fid)
                if prior:
                    prior_projects = prior.get("projects") or []
                    incoming_projects = f.get("projects") or []
                    merged_projects = list(dict.fromkeys([*prior_projects, *incoming_projects]))
                    by_id[fid] = {**prior, **f, "projects": merged_projects}
                else:
                    by_id[fid] = f
            merged = list(by_id.values())

            fields["_picked_files"] = json.dumps(merged)
            vault.save(engine, name, fields, secure_keys=secure_keys)
            return merged

    def remove_picked_file(self, engine: str, name: str, file_id: str, project: str) -> list[dict] | None:
        """Untag one file from `project` — the inverse of merge_picked_files'
        union. Only removes `project` from that file's `projects` list; the
        entry itself is never dropped from `_picked_files` here, even if
        `project` was its only tag (it just becomes untagged, same as a file
        picked directly from connection-details with no project context —
        still visible there, invisible under any project's Project files).
        Only revokes our own bookkeeping of the grant (stops the agent from
        being told about the file for this project); does not revoke
        Google's own server-side record of it.

        A Notion page is dropped once its last project goes: Notion pages are
        only ever added to projects, and an untagged entry would read as
        connection-wide and reach every project's prompt.

        Returns the resulting list, or None if the connection doesn't exist.
        """
        vault = self._vault()
        with self._lock(engine, name):
            record = self._read_record(vault, engine, name)
            if record is None:
                return None

            fields = dict(record.get("fields") or {})
            secure_keys = record.get("secure_keys")
            existing = self._load_picked_files(fields)

            remaining = []
            for f in existing:
                if isinstance(f, dict) and f.get("id") == file_id:
                    f = {**f, "projects": [p for p in (f.get("projects") or []) if p != project]}
                    if engine == "notion" and not f["projects"]:
                        continue
                remaining.append(f)

            fields["_picked_files"] = json.dumps(remaining)
            vault.save(engine, name, fields, secure_keys=secure_keys)
            return remaining

    def picked_files_by_project(
        self, data_vault, project_name: str, engine: str = "google_drive",
    ) -> dict[str, list[dict]]:
        """Picked files of `engine`'s connections visible to `project_name`,
        keyed by connection name. Callers (the Anton harness, once per chat
        turn) use this to tell the agent about them: for google_drive, files a
        plain files.list()/files.search() call won't return, since the
        drive.file scope only covers files the app created plus these
        specifically granted ones; for notion, pages the user added to the
        project, which nothing else would point the agent at.

        A file is visible if it's explicitly tagged to `project_name`, or, for
        google_drive only, untagged (picked with no project context — a
        connection-wide grant meant to be usable everywhere, same as the
        connection's other credentials). A file tagged to OTHER projects only
        is excluded — that's the scoping leak this closes. Only the Project
        files rail's display (a UI list, not the agent's access) hides
        untagged Drive files outside every project; the agent must still be
        able to use them anywhere. A Notion page is only ever added to a
        project, so an untagged one reaches no project.

        Takes `data_vault` rather than using `self._vault()` so callers that
        run under a filtered/temp vault (e.g. disabled connections) get
        results scoped to that vault too.
        """
        picked_by_connection: dict[str, list[dict]] = {}
        for conn in data_vault.list_connections():
            if conn["engine"] != engine:
                continue
            name = conn["name"]
            fields = data_vault.load(engine, name) or {}
            scoped = [
                f for f in self._load_picked_files(fields)
                if isinstance(f, dict)
                and (project_name in (f.get("projects") or []) or (engine != "notion" and not f.get("projects")))
            ]
            if scoped:
                picked_by_connection[name] = scoped
        return picked_by_connection

    def delete(self, engine: str, name: str) -> bool:
        with self._lock(engine, name):
            deleted = self._vault().delete(engine, name)
            app_held.release(own_vault_root(self.scope), engine, name)
            return deleted

    def method(self, engine: str, name: str) -> str | None:
        """The connection's ``_method``; raises LookupError when it doesn't exist."""
        record = self._read_record(self._vault(), engine, name)
        if record is None:
            raise LookupError(f"{engine}/{name}")
        return (record.get("fields") or {}).get("_method")

    def hold_app_held(self, engine: str, name: str, values: dict) -> dict[str, str]:
        """Merge app-held values (app_held.VAULT_FIELD keys) into server memory."""
        return app_held.hold(own_vault_root(self.scope), engine, name, values)

    def strip_app_held(self, engine: str, name: str) -> bool:
        """Once memory holds both the token and the access mode, remove them
        from the vault file. Returns whether the file is now without them."""
        entry = app_held.held(own_vault_root(self.scope), engine, name)
        if not (entry.get("access_token") and entry.get("access_mode")):
            return False
        vault = self._vault()
        stripped_fields = ("access_token", "_access_mode")
        with self._lock(engine, name):
            record = self._read_record(vault, engine, name)
            if record is None:
                return False
            fields = dict(record.get("fields") or {})
            if any(key in fields for key in stripped_fields):
                for key in stripped_fields:
                    fields.pop(key, None)
                vault.save(engine, name, fields, secure_keys=record.get("secure_keys"))
            return True


# LOCAL-MODE-ONLY convenience singleton (unscoped, so scoped_storage_root
# returns the vault_dir unchanged). Desktop callers may keep using this. Any
# org-mode caller must construct its own ConnectionsService(scope) instead;
# using this singleton in org mode would read/write the unkeyed vault root.
service = ConnectionsService()
