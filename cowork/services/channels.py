from __future__ import annotations

from cryptography.fernet import InvalidToken
from sqlmodel import Session, select

from cowork.channels.plugin import ChannelPlugin, VerifyResult
from cowork.channels.registry import PluginRegistry, get_registry
from cowork.common.encryption import UnopenableSettingError, decrypt, encrypt
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import MissingTenantScopeError, ScopedSession, TenantScope
from cowork.db.units import run_db
from cowork.models.channel import ChannelInstallation
from cowork.models.setting import Setting
from cowork.schemas.channels import (
    ChannelConfigResponse,
    ChannelInstallationResponse,
    ChannelStatusItem,
    ChannelStatusResponse,
    CredentialFieldSpec,
    CredentialValue,
    PluginCapabilities,
    PluginResponse,
)

_KEY_PREFIX = "channel."


def _cred_key(channel_type: str, field: str) -> str:
    return f"{_KEY_PREFIX}{channel_type}.{field}"


def secret_credential_keys(*, registry: PluginRegistry | None = None) -> frozenset[str]:
    """The settings keys that hold a channel's secret credential, each stored
    sealed by ChannelConfigService.set_config."""
    registry = registry if registry is not None else get_registry()
    return frozenset(
        _cred_key(plugin.channel_type, field.name)
        for plugin in registry.all()
        for field in plugin.credentials.fields
        if field.secret
    )


class UnknownChannelError(Exception):
    """Raised when a channel_type has no registered plugin (→ 404 at the edge)."""


def is_org_ready(plugin: ChannelPlugin) -> bool:
    """Whether org-mode tenants can safely configure this channel.

    Always true in local mode — one tenant, nothing to resolve. In org mode,
    true iff the plugin has a per-org routing-key extractor (Slack, Discord
    today): without one, an inbound webhook can never resolve to an org, so
    configuring it would silently never deliver."""
    if get_app_settings().tenancy_mode != "org":
        return True
    return plugin.extract_routing_key is not None


def resolve_installation_by_external_account(
    session: Session, channel_type: str, external_account_id: str
) -> ChannelInstallation | None:
    """Which installation claims this platform account (Slack team_id, Discord
    guild_id, ...), looked up BEFORE any org scope exists — an inbound webhook
    has none yet; this lookup is what establishes one. Takes a raw Session, on
    purpose: a ScopedSession would need a scope we don't have until this
    returns. None means no installation claims this account at all; a
    returned row with org_id=None means the local/desktop installation
    matched — the caller decides what to do with either case."""
    return session.exec(
        select(ChannelInstallation).where(
            ChannelInstallation.channel_type == channel_type,
            ChannelInstallation.external_account_id == external_account_id,
        )
    ).first()


class ChannelConfigService:
    def __init__(self, session: ScopedSession, registry: PluginRegistry | None = None) -> None:
        self.session = session
        self.registry = registry if registry is not None else get_registry()


    def list_plugins(self) -> list[PluginResponse]:
        return [self._plugin_dto(p) for p in self.registry.all()]

    def list_installations(self) -> list[ChannelInstallationResponse]:
        rows = self.session.exec(self.session.select(ChannelInstallation)).all()
        return [ChannelInstallationResponse.model_validate(r, from_attributes=True) for r in rows]

    def status(self) -> ChannelStatusResponse:
        installs = {
            r.channel_type: r
            for r in self.session.exec(self.session.select(ChannelInstallation)).all()
        }
        items: list[ChannelStatusItem] = []
        for plugin in self.registry.all():
            row = installs.get(plugin.channel_type)
            items.append(
                ChannelStatusItem(
                    channel_type=plugin.channel_type,
                    display_name=plugin.display_name,
                    enabled=row.enabled if row else False,
                    status=row.status if row else "disconnected",
                    configured=self._is_configured(plugin),
                )
            )
        return ChannelStatusResponse(
            plugin_count=len(self.registry.all()),
            installation_count=len(installs),
            channels=items,
        )

    def get_config(self, channel_type: str) -> ChannelConfigResponse:
        plugin = self._require_plugin(channel_type)
        return self._config_dto(plugin)

    def load_credentials(self, channel_type: str) -> dict[str, str]:
        """Decrypted credential values for internal runtime use only — building
        the live adapter. NEVER exposed via the API (get_config masks secrets)."""
        plugin = self._require_plugin(channel_type)
        creds: dict[str, str] = {}
        for field in plugin.credentials.fields:
            row = self._fetch_setting(_cred_key(channel_type, field.name))
            if row is None:
                continue
            if not field.secret:
                creds[field.name] = row.value
                continue
            try:
                creds[field.name] = decrypt(row.value)
            except InvalidToken:
                raise UnopenableSettingError(key=row.key) from None
        return creds

    def set_config(self, channel_type: str, values: dict[str, str]) -> ChannelConfigResponse:
        plugin = self._require_plugin(channel_type)
        known = set(plugin.credentials.field_names())
        unknown = [name for name in values if name not in known]
        if unknown:
            raise ValueError(f"unknown credential field(s) for {channel_type!r}: {', '.join(sorted(unknown))}")

        for name, raw in values.items():
            field = plugin.credentials.get(name)
            assert field is not None  # guarded by the unknown check above
            store_val = encrypt(raw) if field.secret else raw
            self._upsert_setting(_cred_key(channel_type, name), store_val)

        self._ensure_installation(plugin)
        self.session.commit()
        return self._config_dto(plugin)

    def set_external_account_id(self, channel_type: str, external_account_id: str) -> None:
        """Stamp the pre-scope webhook-routing key onto this org's installation
        (creating it if this is the first thing configured). Raises IntegrityError
        if another org already claimed this platform account — the unique index
        is the actual guarantee; this call just surfaces the same failure a
        credential write already would."""
        plugin = self._require_plugin(channel_type)
        self._org_id()  # fail closed before touching anything, same as set_config
        self._ensure_installation(plugin)
        install = self._fetch_installation(channel_type)
        install.external_account_id = external_account_id
        self.session.add(install)
        self.session.commit()

    def delete_config(self, channel_type: str) -> bool:
        plugin = self._require_plugin(channel_type)
        removed = False
        for name in plugin.credentials.field_names():
            row = self._fetch_setting(_cred_key(channel_type, name))
            if row is not None:
                self.session.delete(row)
                removed = True
        install = self._fetch_installation(channel_type)
        if install is not None:
            self.session.delete(install)
            removed = True
        if removed:
            self.session.commit()
        return removed

    def _require_plugin(self, channel_type: str) -> ChannelPlugin:
        plugin = self.registry.get(channel_type)
        if plugin is None:
            raise UnknownChannelError(channel_type)
        return plugin

    def _plugin_dto(self, plugin: ChannelPlugin) -> PluginResponse:
        return PluginResponse(
            channel_type=plugin.channel_type,
            display_name=plugin.display_name,
            credentials=[
                CredentialFieldSpec(
                    name=f.name, label=f.label, secret=f.secret,
                    required=f.required, description=f.description,
                )
                for f in plugin.credentials.fields
            ],
            has_oauth=plugin.oauth is not None,
            webhook_paths=[w.path for w in plugin.webhooks],
            capabilities=PluginCapabilities.model_validate(
                plugin.capabilities, from_attributes=True
            ),
            org_ready=is_org_ready(plugin),
        )

    def _config_dto(self, plugin: ChannelPlugin) -> ChannelConfigResponse:
        fields: dict[str, CredentialValue] = {}
        for field in plugin.credentials.fields:
            row = self._fetch_setting(_cred_key(plugin.channel_type, field.name))
            is_set = row is not None
            # Secret values are never returned; non-secret values may be echoed.
            value = None
            if is_set and not field.secret:
                value = row.value
            fields[field.name] = CredentialValue(is_set=is_set, value=value)
        return ChannelConfigResponse(
            channel_type=plugin.channel_type,
            configured=self._is_configured(plugin),
            fields=fields,
        )

    def _is_configured(self, plugin: ChannelPlugin) -> bool:
        """A channel is configured once all required credential fields are set."""
        required = plugin.credentials.required_field_names()
        if not required:
            return False
        return all(
            self._fetch_setting(_cred_key(plugin.channel_type, name)) is not None
            for name in required
        )

    def _org_id(self) -> str | None:
        """Org-wide, not per-member: one installation's credentials serve the
        whole org, matching how provider credentials are already scoped
        (SettingService). Fails closed rather than falling back to a global
        row — a channel credential belonging to no specific org must never be
        readable or writable once org mode is on."""
        scope = self.session.scope
        if not scope.org_mode:
            return None
        if not scope.org_id:
            raise MissingTenantScopeError("channel config requires an organization in scope")
        return scope.org_id

    def _fetch_setting(self, key: str) -> Setting | None:
        # Not routed through SettingService (its keys are fixed UserSettings
        # fields; these are dynamic) but uses the same scope columns, org-wide.
        org_id = self._org_id()
        stmt = self.session.select(Setting).where(Setting.key == key)
        if org_id is None:
            stmt = stmt.where(Setting.scope.is_(None))
        else:
            stmt = stmt.where(Setting.scope == "org", Setting.org_id == org_id)
        return self.session.exec(stmt).first()

    def _upsert_setting(self, key: str, value: str) -> None:
        row = self._fetch_setting(key)
        if row is None:
            org_id = self._org_id()
            if org_id is None:
                row = Setting(key=key, value=value)
            else:
                row = Setting(key=key, value=value, scope="org", org_id=org_id)
        else:
            row.value = value
        self.session.add(row)

    def _fetch_installation(self, channel_type: str) -> ChannelInstallation | None:
        org_id = self._org_id()
        stmt = self.session.select(ChannelInstallation).where(
            ChannelInstallation.channel_type == channel_type
        )
        stmt = stmt.where(
            ChannelInstallation.org_id.is_(None) if org_id is None
            else ChannelInstallation.org_id == org_id
        )
        return self.session.exec(stmt).first()

    def _ensure_installation(self, plugin: ChannelPlugin) -> None:
        """Create the installation row on first config write. Enable/status are
        runtime concerns (a later slice) — left at their defaults here."""
        if self._fetch_installation(plugin.channel_type) is None:
            self.session.add(
                ChannelInstallation(
                    channel_type=plugin.channel_type,
                    display_name=plugin.display_name,
                    org_id=self._org_id(),
                )
            )


async def check_channel_connection(
    channel_type: str, *, scope: TenantScope, registry: PluginRegistry | None = None
) -> VerifyResult:
    """Calls the plugin's `verify` hook against the currently STORED
    credentials — proof they actually authenticate, not just that
    `_is_configured` found something typed into every required field.

    The credentials are read, and the routing key stamped, in units of their
    own, so no pooled connection waits on the platform's answer."""
    registry = registry if registry is not None else get_registry()
    plugin = registry.get(channel_type)
    if plugin is None:
        raise UnknownChannelError(channel_type)
    if plugin.verify is None:
        return VerifyResult(ok=False, detail=f"{plugin.display_name} has no connection test yet")
    credentials = await run_db(
        lambda session: ChannelConfigService(session, registry=registry).load_credentials(channel_type),
        scope=scope,
    )
    result = await plugin.verify(credentials)
    # Stamp the discovered routing key onto the installation (in org mode, so
    # webhooks can route to the right org; in local mode, for webhook deduping).
    # If another org claimed this platform account, IntegrityError surfaces the
    # conflict and the caller decides whether to proceed.
    if result.ok and result.routing_key:
        await run_db(
            lambda session: ChannelConfigService(session, registry=registry).set_external_account_id(
                channel_type, result.routing_key
            ),
            scope=scope,
        )
    return result


def channel_artifact_owner(session: ScopedSession, conversation_id) -> str | None:
    """Who owns what a channel conversation's turns make (ENG-4337): the
    member who created the binding routing into it, a server-written row.
    None when no binding names it, or its bindings name different people."""
    from uuid import UUID

    from cowork.models.channel import ChannelBinding, ChannelSession

    if not session.scope.org_mode:
        return None
    pinned = session.exec(
        session.select(ChannelBinding).where(ChannelBinding.anton_conversation_id == UUID(str(conversation_id)))
    ).all()
    served = session.exec(
        session.select(ChannelBinding)
        .join(ChannelSession, ChannelSession.binding_id == ChannelBinding.id)
        .where(ChannelSession.anton_session_id == str(conversation_id))
    ).all()
    creators = {binding.created_by for binding in [*pinned, *served]}
    if len(creators) != 1:
        return None
    return next(iter(creators)) or None
