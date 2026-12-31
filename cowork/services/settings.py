import json
import logging
from enum import Enum
from typing import Any

from cryptography.fernet import InvalidToken
from pydantic import SecretStr, ValidationError
from sqlmodel import Session, select

from cowork.app_secret import desktop_minds_api_origin
from cowork.common.encryption import UnopenableSettingError, decrypt, encrypt, sealing_keys
from cowork.common.event_clock import approvals_off_ms
from cowork.common.settings.runtime_credential import get_minds_credential
from cowork.common.settings.user_settings import (
    BUDGET_SETTING_KEYS,
    is_chosen_budget,
    default_turn_limits,
    reject_unknown_harness,
    UserSettings,
    invalidate_user_settings_cache,
    setting_is_operator_pinned,
    setting_is_org_scoped,
)
from cowork.db.personal_resources import PersonalResource
from cowork.db.scoped import ScopedSession, TenantScope, unsafe_unscoped_session
from cowork.models.setting import Setting
from cowork.schemas.settings import SettingResponse

logger = logging.getLogger(__name__)


def _mask_provider_keys(providers_json: str) -> str:
    """Mask each card's apiKey and show the desktop's active MindsHub destination.

    providers_json is non-sensitive (so GET /settings/ returns it verbatim),
    but each card embeds the raw provider key — the same secret that's masked
    in the sibling key fields. Mask it here so the list/get responses don't
    leak it (ENG-462). Fails closed: an unparseable value returns '[]' rather
    than risk echoing a raw key.
    """
    try:
        cards = json.loads(providers_json or "[]")
    except (ValueError, TypeError):
        return "[]"
    if isinstance(cards, list):
        origin = desktop_minds_api_origin()
        for card in cards:
            if not isinstance(card, dict):
                continue
            if card.get("apiKey"):
                card["apiKey"] = "***"
            if origin is not None and card.get("type") in ("minds-cloud", "minds_cloud"):
                card["mindsUrl"] = origin
    return json.dumps(cards)


class SettingService:
    """Read/write settings with per-scope routing.

    A key's write scope comes from ``setting_is_org_scoped``; reads resolve
    user → org → global (NULL-scope legacy/env row) → field default. Scope is
    explicit here, not inherited from ScopedSession (``settings`` stays in
    ``_TENANCY_DEFERRED_TABLES``). No scope, or a scope that keeps settings
    shared → operates on global rows only, the pre-split desktop behavior.

    A personal partition (a trusted-identity deployment with settings per
    person) routes like an org whose ``org_id`` is the person's partition, with
    one exception: an operator-pinned key (``setting_is_operator_pinned``: the
    model, its endpoint, memory and cost, and how the agent acts: act_first,
    proactive_dashboards, inline_visuals, proactive_mode) reads and writes the global row only,
    so it resolves from that row, then the environment, and a person's own row
    for it is ignored. Admin gating on org-key writes is an endpoint concern;
    this layer only routes.
    """

    def __init__(self, session: Session, scope: TenantScope | None = None) -> None:
        self.session = session
        self.scope = scope

    def _org_active(self) -> bool:
        """Whether rows are keyed by the scope's org or partition."""
        return bool(
            self.scope
            and self.scope.partitioned_for(PersonalResource.SETTINGS)
            and self.scope.org_id
        )

    def _deployment_wide(self, key: str) -> bool:
        """Whether ``key`` resolves on the global row alone in this scope: an
        operator-pinned key inside a personal partition."""
        return bool(self.scope and self.scope.personal and setting_is_operator_pinned(key))

    def _global_row(self, key: str) -> Setting | None:
        return self.session.exec(
            select(Setting).where(Setting.key == key, Setting.scope.is_(None))
        ).first()

    def _scoped_row(self, key: str, scope: str, *, org_id: str | None = None, user_id: str | None = None) -> Setting | None:
        stmt = select(Setting).where(Setting.key == key, Setting.scope == scope)
        if org_id is not None:
            stmt = stmt.where(Setting.org_id == org_id)
        if user_id is not None:
            stmt = stmt.where(Setting.user_id == user_id)
        return self.session.exec(stmt).first()

    def _fetch_row(self, key: str) -> Setting | None:
        """Winning row for read: user → org → global. A user row is identified
        by (org_id, user_id) — the same person in another org must not match."""
        if not self._org_active() or self._deployment_wide(key):
            return self._global_row(key)
        if self.scope.user_id:
            row = self._scoped_row(key, "user", org_id=self.scope.org_id, user_id=self.scope.user_id)
            if row is not None:
                return row
        row = self._scoped_row(key, "org", org_id=self.scope.org_id)
        if row is not None:
            return row
        return self._global_row(key)

    def _own_row(self, key: str) -> Setting | None:
        """Row at the key's own write scope, no fallback — delete/clear act on
        this so a tenant removes its own override, never a deployment row.
        An operator-pinned key in a personal partition has no override of its
        own, so its own row is the global one."""
        if not self._org_active() or self._deployment_wide(key):
            return self._global_row(key)
        if not setting_is_org_scoped(key) and self.scope.user_id:
            return self._scoped_row(key, "user", org_id=self.scope.org_id, user_id=self.scope.user_id)
        return self._scoped_row(key, "org", org_id=self.scope.org_id)

    def _fetch_all_rows(self) -> list[Setting]:
        """One resolved row per key: global → org → user, most-specific wins."""
        if not self._org_active():
            return list(
                self.session.exec(select(Setting).where(Setting.scope.is_(None))).all()
            )
        by_key: dict[str, Setting] = {}
        for row in self.session.exec(select(Setting).where(Setting.scope.is_(None))).all():
            by_key[row.key] = row
        for row in self.session.exec(
            select(Setting).where(Setting.scope == "org", Setting.org_id == self.scope.org_id)
        ).all():
            if not self._deployment_wide(row.key):
                by_key[row.key] = row
        if self.scope.user_id:
            for row in self.session.exec(
                select(Setting).where(
                    Setting.scope == "user",
                    Setting.org_id == self.scope.org_id,
                    Setting.user_id == self.scope.user_id,
                )
            ).all():
                if not self._deployment_wide(row.key):
                    by_key[row.key] = row
        return list(by_key.values())

    def _require_writable(self) -> None:
        """Mutations fail closed where settings are partitioned but no org (or
        partition) is in scope: a write would otherwise land in a global row
        visible to every tenant. Reads keep their global fallback — this guards
        writes/deletes only."""
        if (
            self.scope
            and self.scope.partitioned_for(PersonalResource.SETTINGS)
            and not self.scope.org_id
        ):
            from cowork.db.scoped import MissingTenantScopeError
            raise MissingTenantScopeError("settings write requires an organization in scope")

    def _require_write_target(self, key: str) -> None:
        """A personal-key write needs a user in scope — checked up front so a
        batch resolves every target BEFORE staging any row (all-or-nothing)."""
        if (
            self._org_active()
            and not self._deployment_wide(key)
            and not setting_is_org_scoped(key)
            and not self.scope.user_id
        ):
            raise ValueError(f"'{key}' is a personal setting but no user is in scope")

    def _new_row(self, key: str, store_val: str) -> Setting:
        """A fresh Setting stamped for the key's write scope."""
        if not self._org_active() or self._deployment_wide(key):
            return Setting(key=key, value=store_val)
        if setting_is_org_scoped(key):
            return Setting(key=key, value=store_val, scope="org", org_id=self.scope.org_id)
        if not self.scope.user_id:
            raise ValueError(f"'{key}' is a personal setting but no user is in scope")
        return Setting(
            key=key, value=store_val, scope="user",
            user_id=self.scope.user_id, org_id=self.scope.org_id,
        )

    def _write_row(self, key: str, store_val: str) -> None:
        row = self._own_row(key)
        if row is None:
            row = self._new_row(key, store_val)
        else:
            row.value = store_val
        self.session.add(row)

    @staticmethod
    def _validate_key(key: str) -> None:
        if key not in UserSettings.model_fields:
            raise ValueError(f"Unknown setting: '{key}'")

    @staticmethod
    def _raw_data(rows: list[Setting]) -> dict[str, str]:
        """Decrypted field → value map for ``rows``, before model validation.
        Stored values only: ``_with_runtime_key`` adds the desktop login.

        Split out of ``_load`` so ``load_pending`` can overlay in-flight values
        on the same footing as stored ones (both plaintext at this point).
        """
        data: dict[str, str] = {}
        for row in rows:
            if row.key not in UserSettings.model_fields:
                continue
            if UserSettings.field_is_sensitive(row.key):
                try:
                    decrypted = decrypt(row.value)
                except InvalidToken:
                    # Under a key file, a secret the key doesn't open is an
                    # error, never an unset setting the server then fills in.
                    if sealing_keys() is not None:
                        raise UnopenableSettingError(key=row.key) from None
                    # Wrong master key → treat as unset, not a load-wide failure.
                    logger.warning(
                        "settings: %r could not be decrypted (master key mismatch); treating as unset",
                        row.key,
                    )
                    continue
                # An empty credential is no credential: a blank sensitive value
                # (e.g. a key cleared in the UI, which upserts "") reads as unset,
                # so the provider is honestly not-configured rather than present.
                if not decrypted:
                    continue
                data[row.key] = decrypted
            else:
                data[row.key] = row.value
        return data

    @staticmethod
    def _effective_settings(data: dict[str, Any]) -> UserSettings:
        """Use the desktop's launch destinations for saved and pending settings."""
        origin = desktop_minds_api_origin()
        if origin is not None:
            from cowork.services.providers import publish_url_for_desktop_origin

            # Each service appends its own path. Legacy chat uses /api/v1,
            # whereas comments use /v1 even on that deployment.
            for name, value in (("minds_url", origin), ("publish_url", publish_url_for_desktop_origin(origin=origin))):
                if name in data and data[name] != value:
                    logger.debug("Ignoring %s in settings because the desktop supplied the MindsHub host", name)
                data[name] = value
        return UserSettings(**data)

    @staticmethod
    def _with_runtime_key(data: dict[str, Any]) -> UserSettings:
        """Settings from stored values, with the desktop's live login over any stored MindsHub key.

        Both are recorded, so a sign-out after this falls back to the stored key, never the login token.
        """
        stored_minds_key = data.get("minds_api_key")
        # The live login wins: an upgraded install may still hold a stale stored key. None outside local mode.
        runtime_minds_key = get_minds_credential()
        if runtime_minds_key:
            data = {**data, "minds_api_key": runtime_minds_key}
        settings = SettingService._effective_settings(data)
        if runtime_minds_key:
            settings._stored_minds_api_key = SecretStr(stored_minds_key) if stored_minds_key else None
            settings._runtime_minds_credential = True
        return settings

    @staticmethod
    def _load(rows: list[Setting]) -> UserSettings:
        return SettingService._with_runtime_key(SettingService._raw_data(rows))

    @staticmethod
    def _is_set(key: str, settings: UserSettings, set_keys: set[str]) -> bool:
        # Sensitive fields count as set only when they carry a non-empty value
        # (a blank row reads as unset, matching _load); other fields are set
        # whenever a row exists.
        if UserSettings.field_is_sensitive(key):
            return getattr(settings, key) is not None
        return key in set_keys

    @staticmethod
    def _to_response(key: str, settings: UserSettings, is_set: bool) -> SettingResponse:
        field_info = UserSettings.model_fields[key]
        is_sensitive = UserSettings.field_is_sensitive(key)
        field_val = getattr(settings, key)

        value = None
        if key == "web_search_provider" and field_val is None:
            # Unset: the provider turns use (MindsHub on MindsHub, else none).
            field_val = settings.resolved_web_search_provider
        if not is_sensitive and field_val is not None:
            value = field_val.value if isinstance(field_val, Enum) else str(field_val)
            if key == "providers_json":
                value = _mask_provider_keys(value)

        return SettingResponse(
            key=key,
            label=field_info.title or key,
            description=field_info.description or "",
            is_sensitive=is_sensitive,
            is_set=is_set,
            value=value,
            options=UserSettings.field_options(key),
            default=str(getattr(default_turn_limits(), key)) if key in BUDGET_SETTING_KEYS else None,
        )

    def load(self) -> UserSettings:
        return self._load(self._fetch_all_rows())

    def load_pending(self, updates: dict[str, Any]) -> UserSettings:
        """Settings as they WILL be once ``updates`` is written.

        A validator that reads the stored state answers a question about the
        PREVIOUS config, which is wrong whenever a request changes more than one
        related key at once — and the Settings form always does: it ships
        provider + credential + model in a single bulk PUT, and no UI path saves
        a provider without its model. Resolving against the pre-write DB there
        checked the new model against the OLD provider's catalog, which both
        rejected legitimate provider switches and skipped the check entirely on
        the switch INTO MindsHub (ENG-1358 review).

        Skips the write-diff sentinels (``None`` / ``***``) exactly as the
        writers do, and treats a blank credential as unset, matching ``_load``.
        Read-only: nothing here touches the session.
        """
        data: dict[str, Any] = self._raw_data(self._fetch_all_rows())
        for key, value in (updates or {}).items():
            if key not in UserSettings.model_fields:
                continue
            if value is None or value == "***":
                continue
            if UserSettings.field_is_sensitive(key) and not value:
                data.pop(key, None)  # clearing a key = unset, not empty-string
                continue
            data[key] = value
        # After the updates: a MindsHub key in this save is the stored key a sign-out falls back to.
        return self._with_runtime_key(data)

    def list_settings(self) -> list[SettingResponse]:
        rows = self._fetch_all_rows()
        settings = self._load(rows)
        set_keys = {row.key for row in rows}
        return [self._to_response(key, settings, self._is_set(key, settings, set_keys)) for key in UserSettings.model_fields]

    def get_setting(self, key: str) -> SettingResponse:
        self._validate_key(key)
        row = self._fetch_row(key)
        settings = self._load([row] if row else [])
        set_keys = {row.key} if row is not None else set()
        return self._to_response(key, settings, self._is_set(key, settings, set_keys))

    def stored_value(self, key: str) -> str | None:
        """The winning row's text for a setting that isn't sensitive, or None with no row. It loads no
        ``UserSettings``, so no other setting and no line in the environment or a .env file can change or fail it."""
        self._validate_key(key)
        if UserSettings.field_is_sensitive(key):
            raise ValueError(f"A sensitive setting is stored encrypted: '{key}'")
        row = self._fetch_row(key)
        return None if row is None else row.value

    def _encode_for_store(self, key: str, value: str) -> tuple[str, UserSettings]:
        """Validate ``value`` for ``key``; return (stored-string, model).

        The stored string is Fernet-encrypted for sensitive fields and the enum
        ``.value`` for enums. Raises ``ValueError`` for an unknown key or a
        value that fails the field's validation. One place for the encode rules
        that ``upsert_setting`` and ``save_all`` share.
        """
        self._validate_key(key)
        try:
            with reject_unknown_harness():
                validated = UserSettings.model_validate({key: value})
        except ValidationError as e:
            raise ValueError(str(e))
        field_val = getattr(validated, key)
        if UserSettings.field_is_sensitive(key):
            raw = field_val.get_secret_value() if isinstance(field_val, SecretStr) else str(field_val)
            return encrypt(raw), validated
        if isinstance(field_val, Enum):
            return field_val.value, validated
        return (str(field_val) if field_val is not None else value), validated

    def _opt_in_with_budgets(self, writes: dict[str, str]) -> None:
        """Saving a chosen budget (``is_chosen_budget``) turns the limits
        switch on at that scope, unless the switch is already stored there, or
        staged by the same write (an explicit off stays off). Without this, a
        budget saved by a renderer that predates the switch would be ignored
        until the next boot's ``enable_limits_for_saved_budgets``. The write's
        own switch is checked here, not looked up: the app's sessions don't
        autoflush, so a switch staged by this write isn't visible to the
        query, and adding another would break the unique key."""
        if "limits_enabled" in writes:
            return
        if not any(k in BUDGET_SETTING_KEYS and is_chosen_budget(k, v) for k, v in writes.items()):
            return
        if self._own_row("limits_enabled") is None:
            self.session.add(self._new_row("limits_enabled", "True"))

    def _stamp_approvals_off(self, *, writes: dict[str, str]) -> None:
        """A write of ``browser_approve_steps`` as false stamps
        ``browser_approve_steps_off_at`` with now, in epoch milliseconds by
        this server's clock, the clock that stamps each event's ``at_ms``.
        ``approvals_off_ms`` keeps it at or after every ``at_ms`` this process
        handed out, so a clock stepped back can't approve a step held before
        the write. Every such write moves it, one that finds approvals
        already off included, so a held step's card the person turns
        approvals off from stays theirs. The settings routes refuse a
        client's own value for it."""
        if writes.get("browser_approve_steps") == "False":
            self._write_row("browser_approve_steps_off_at", str(approvals_off_ms()))

    def _search_key_redirected(self, writes: dict[str, str]) -> bool:
        """Whether ``writes`` (stored strings) change the web search provider
        or its endpoint without a key of their own: the stored key must not go
        to a provider or an address it wasn't saved for, so it is cleared."""
        targets = [k for k in ("web_search_provider", "web_search_base_url") if k in writes]
        if not targets or "web_search_api_key" in writes:
            return False
        current = self.load()
        for key in targets:
            old = current.resolved_web_search_provider if key == "web_search_provider" else getattr(current, key)
            old = old.value if isinstance(old, Enum) else str(old or "")
            if writes[key].strip() != old.strip():
                return True
        return False

    def _clear_search_key(self) -> None:
        """Stage the removal of the stored web search key (see `_search_key_redirected`)."""
        row = self._own_row("web_search_api_key")
        if row is not None:
            self.session.delete(row)

    def upsert_setting(self, key: str, value: str) -> SettingResponse:
        self._require_writable()
        store_val, validated = self._encode_for_store(key, value)
        self._require_write_target(key)
        redirected = self._search_key_redirected({key: store_val})
        try:
            if redirected:
                self._clear_search_key()
            self._write_row(key, store_val)
            self._opt_in_with_budgets({key: store_val})
            self._stamp_approvals_off(writes={key: store_val})
            self.session.commit()
        except Exception:
            self.session.rollback()
            raise
        invalidate_user_settings_cache()
        if key in {"minds_url", "publish_url"} and desktop_minds_api_origin() is not None:
            return self.get_setting(key)
        return self._to_response(key, validated, True)

    def save_all(self, updates: dict[str, str]) -> list[str]:
        """Validate and upsert many settings in ONE transaction (all-or-nothing).

        Unlike ``bulk_upsert`` (best-effort, used by the .env sync) this raises
        on the first invalid key/value/target and writes NOTHING, so a
        Settings-form save can't half-apply. ``***`` (the unchanged-secret
        sentinel) and ``None`` are skipped, matching the client's write-diff.
        Returns the keys written.
        """
        encoded: dict[str, str] = {}
        for key, value in updates.items():
            if value is None or value == "***":
                continue
            store_val, _ = self._encode_for_store(key, value)  # raises → nothing staged
            encoded[key] = store_val
        # Resolve every write TARGET before staging any row, so a bad target
        # (e.g. a personal key with no user in scope) fails all-or-nothing
        # instead of leaving earlier rows staged for a caller to commit.
        self._require_writable()
        for key in encoded:
            self._require_write_target(key)
        redirected = self._search_key_redirected(encoded)
        try:
            if redirected:
                self._clear_search_key()
            for key, store_val in encoded.items():
                self._write_row(key, store_val)
            self._opt_in_with_budgets(encoded)
            self._stamp_approvals_off(writes=encoded)
            if encoded:
                self.session.commit()
        except Exception:
            self.session.rollback()
            raise
        if encoded:
            invalidate_user_settings_cache()
        return list(encoded.keys())

    def bulk_upsert(self, updates: dict[str, str]) -> list[str]:
        """Upsert multiple settings in a single transaction (best-effort).

        Returns the keys actually written. Skips None, masked placeholders
        (``***``), invalid values, and un-writable targets. Rolls back the whole
        batch on an unexpected mutation error rather than leaving it staged.
        """
        self._require_writable()
        written: list[str] = []
        try:
            for key, value in updates.items():
                if value is None or value == "***":
                    continue
                self._validate_key(key)
                try:
                    store_val, _ = self._encode_for_store(key, value)
                    self._require_write_target(key)
                except ValueError:
                    continue
                self._write_row(key, store_val)
                written.append(key)
            if written:
                self.session.commit()
        except Exception:
            self.session.rollback()
            raise
        if written:
            invalidate_user_settings_cache()
        return written

    def delete_setting(self, key: str) -> bool:
        self._validate_key(key)
        self._require_writable()
        self._require_write_target(key)
        row = self._own_row(key)
        if row is None:
            return False
        try:
            self.session.delete(row)
            self.session.commit()
        except Exception:
            self.session.rollback()
            raise
        invalidate_user_settings_cache()
        return True

    def clear_credentials(self) -> list[str]:
        """Delete all credential and provider-connectivity keys.

        Used by the logout flow to wipe API keys from the DB so
        ``config_ready`` returns ``False``.  Provider/model preferences
        are left intact so they survive a re-login cycle.
        """
        credential_keys = [
            field_name
            for field_name in UserSettings.model_fields
            if UserSettings.field_is_sensitive(field_name)
        ]
        # Also clear provider connectivity state and the UI provider
        # cards — stale entries from a previous account shouldn't bleed
        # into a fresh session.
        credential_keys += [
            "openai_base_url",
            "minds_url",
            "providers_json",
            "provider_status",
            "provider_status_details",
        ]
        self._require_writable()
        deleted: list[str] = []
        try:
            for key in credential_keys:
                row = self._own_row(key)
                if row is not None:
                    self.session.delete(row)
                    deleted.append(key)
            if deleted:
                self.session.commit()
        except Exception:
            self.session.rollback()
            raise
        if deleted:
            invalidate_user_settings_cache()
        return deleted


def unit_setting_service(session: ScopedSession) -> SettingService:
    """A ``run_db`` unit's SettingService, for the unit's scope.

    ``settings`` stays in ``_TENANCY_DEFERRED_TABLES`` (cowork/db/scoped.py),
    so the service queries the raw session and routes by scope itself, as
    SettingService's docstring says.
    """
    return SettingService(unsafe_unscoped_session(session), session.scope)
