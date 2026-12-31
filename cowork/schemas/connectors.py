import re
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cowork.services.connectors.custom_mcp import is_custom_mcp
from cowork.services.sharing_contract import MAX_PEOPLE_PER_RULE, MAX_TEAMS_PER_RULE

# Method ids are free-form per-connector strings (e.g. "personal-api-key",
# "service-account", "browser_oauth_builtin") — over a hundred distinct
# values across existing specs, not a fixed vocabulary, so this only
# catches the typo class of bug (stray case/whitespace/punctuation) rather
# than restricting to a known set. Existing ids mix hyphens and
# underscores (browser_oauth_builtin is the one underscore holdout among
# otherwise-hyphenated ids), so both are allowed.
_METHOD_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_-]*$")

# A connector id names vault records on disk and prefixes DS_* env vars, and
# a handcrafted one is model-chosen, so it is checked and rejected, never
# rewritten. No hyphen: the vault joins "{engine}-{name}" into one file name.
_ENGINE_ID_PATTERN = re.compile(r"[a-z][a-z0-9_]{1,63}")
_SYNTHESIZED_FORM_ID_PATTERN = re.compile(r"fm_[0-9a-f]+")
# Characters of a custom connection's trimmed name. Mirrors auth's ``MAX_NAME_LENGTH``
# (``auth/datavault/custom_api_contract.py``); both change in one release.
CUSTOM_CONNECTION_NAME_MAX = 128


class InvalidConnectorIdError(ValueError):
    """A connector id that cannot be used as a vault engine."""


def validate_engine_id(value: Any) -> str:
    """Return ``value`` when it is a usable connector id, else raise.

    Args:
        value: The candidate connector id, as sent by a client or the model.

    Returns:
        The same string, unchanged.

    Raises:
        InvalidConnectorIdError: when ``value`` is not a lowercase
        ``[a-z][a-z0-9_]`` id of 2 to 64 characters, or is a synthesized
        ``fm_<hex>`` form id.
    """
    if not isinstance(value, str) or not _ENGINE_ID_PATTERN.fullmatch(value):
        raise InvalidConnectorIdError(
            f"Invalid connector id {value!r}: use 2 to 64 lowercase letters, "
            "digits and underscores, starting with a letter (e.g. 'linkedin')."
        )
    if _SYNTHESIZED_FORM_ID_PATTERN.fullmatch(value):
        raise InvalidConnectorIdError(
            f"Invalid connector id {value!r}: that is a generated form id, not a "
            "connector. Set `engine` to the service's name (e.g. 'linkedin')."
        )
    if is_custom_mcp(value):
        raise InvalidConnectorIdError(
            f"Invalid connector id {value!r}: it is reserved for MCP servers the user adds in the app."
        )
    return value


class ConnectorField(BaseModel):
    name: str
    label: str
    type: str
    required: bool = False
    secret: bool = False
    placeholder: str | None = None
    description: str | None = None
    default: Any = None
    options: list[dict[str, Any]] | None = None
    #: A checkbox reads as a sentence beside the box, which is longer than the
    #: label the field is listed under. Only a boolean field uses it.
    checkbox_label: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _help_as_description(cls, data: Any) -> Any:
        """Keep a field's ``help`` (what the probe writes for a field it asks
        for) as its ``description`` when it has none, so it outlives storage."""
        if isinstance(data, dict) and not data.get("description") and isinstance(data.get("help"), str):
            return {**data, "description": data["help"]}
        return data


class OAuthConfig(BaseModel):
    auth_url: str
    token_url: str
    scopes: list[str] = []
    extra_auth_params: dict[str, str] = {}
    # Only meaningful when supports_revoke is True — where to POST the
    # token being revoked (RFC 7009-style: token in the form-encoded body).
    revoke_url: str | None = None
    # Some providers (Linear, confirmed 2026-07-16) require an EXACT
    # redirect_uri match, including port — unlike Google, which accepts
    # any 127.0.0.1 port. Set this to a fixed port pre-registered on the
    # provider's OAuth app; the desktop loopback server binds to it
    # directly instead of a random free port. Omit for providers that
    # accept any loopback port (the default, matches Google's behavior).
    redirect_port: int | None = None
    # The hostname advertised in a desktop loopback redirect URI. Keep this
    # restricted to loopback names: providers such as Supabase allow HTTP for
    # `localhost`, while the listener itself remains bound to 127.0.0.1.
    redirect_host: str = "127.0.0.1"

    @field_validator("redirect_host")
    @classmethod
    def _validate_redirect_host(cls, v: str) -> str:
        if v not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("redirect_host must be a loopback hostname")
        return v

    # A provider that refuses http redirect URLs (Slack, once the app is
    # distributed) gets an HTTPS one on the MindsHub auth host instead, which
    # forwards the browser to the loopback listener on `redirect_port`. The
    # desktop prefixes the auth host of its own environment, so this is a path.
    redirect_relay_path: str | None = None

    @field_validator("redirect_relay_path")
    @classmethod
    def _validate_redirect_relay_path(cls, v: str | None) -> str | None:
        if v is not None and not re.fullmatch(r"/v1/oauth/[a-z0-9-]+/desktop-callback", v):
            raise ValueError("redirect_relay_path must be /v1/oauth/<service>/desktop-callback")
        return v

    @model_validator(mode="after")
    def _relay_needs_a_fixed_port(self) -> "OAuthConfig":
        if self.redirect_relay_path and not self.redirect_port:
            raise ValueError("redirect_relay_path needs redirect_port: the relay forwards to a fixed port")
        return self

    # Set on the zero-field OAuth method (`browser_oauth_builtin`, or `mcp`
    # for HubSpot) — the service-id slug
    # (e.g. "google-drive") used in the /connectors/oauth/{service}/... web
    # fallback routes. The engine name and this slug have already diverged
    # historically (e.g. engine google_analytics_4 -> service
    # google-analytics), so it can't be derived by string transform;
    # renderer code reads this instead of a hardcoded engine->service map.
    service_id: str | None = None
    # Capability flags — does this provider issue refresh tokens / support
    # revoking a grant. Default True matches Google's (and most providers')
    # behavior; a connector without one or the other declares it explicitly.
    # False means "skip this behavior silently," never a faked success.
    supports_refresh: bool = True
    supports_revoke: bool = True
    # A refreshing provider whose code exchange may still omit the
    # refresh_token (Notion, sometimes). The connect then saves anyway and
    # the connection asks to reconnect once the access token expires.
    refresh_token_optional: bool = False
    # Client authentication method at the token endpoint. Most providers
    # accept credentials in the form body; Supabase Management API OAuth uses
    # HTTP Basic authentication.
    token_auth_style: str = "body"


class CloudMethod(BaseModel):
    """What a method collects and whether it runs when the deployment is hosted.

    A method without one of these is desktop-only. Clients render a method's
    cloud form as submittable only when both flags hold: the connector's
    `ConnectorMetadataResponse.cloud_available`, computed per request from
    auth's catalogue, and this method's static `available`. Neither overrides
    the other, and no server path enforces `available` yet.
    """

    # False while the hosted path can accept the form but not yet execute
    # against it. An available form has never been proof of execution
    # support, so this stays False until adapter tests establish the
    # driver/server/method row it depends on.
    available: bool = False
    # Cloud copy, never inherited from the desktop method. The desktop text
    # documents an SSL on/off toggle and CA fields the cloud form does not
    # offer in that shape, and a localhost server the hosted path refuses, so
    # rendering it to a cloud user would describe a form that cannot be submitted.
    description: str | None = None
    how_to: str | None = None
    # The COMPLETE cloud field list, not a delta on the desktop `fields`.
    # Two independent lists is what keeps the desktop form fixed while this
    # one changes.
    fields: list[ConnectorField] = []
    # "connector:method" of the engine a managed service is underneath, such
    # as "postgres:host-port". Its availability and the pair auth stores both
    # come from that engine; None means the method is an engine itself.
    engine: str | None = None


class ConnectorTestStep(BaseModel):
    """One HTTP request of a custom connector's connection test, as data.

    ``{{name}}`` placeholders stand for the member's values; the server fills
    them in when it runs the step (cowork/services/connectors/connector_test_run.py).
    """

    model_config = ConfigDict(extra="forbid")

    method: Literal["GET", "POST"]
    url: str
    headers: dict[str, str] = {}
    #: Two placeholders, user then password, sent as HTTP Basic auth.
    basic_auth: list[str] | None = Field(default=None, min_length=2, max_length=2)
    #: A form-encoded body. At most one of ``form`` and ``json_body``.
    form: dict[str, str] | None = None
    json_body: Any = None


class ConnectorTokenStep(ConnectorTestStep):
    """The step that fetches a token; ``token_field`` names it in the JSON answer."""

    token_field: str = Field(min_length=1, max_length=64)


class ConnectorTestRequest(BaseModel):
    """How the server tests a custom connector: an optional token step, then
    the data step whose answer the member is shown before anything is saved."""

    model_config = ConfigDict(extra="forbid")

    token: ConnectorTokenStep | None = None
    data: ConnectorTestStep


class ConnectorMethod(BaseModel):
    id: str
    label: str
    description: str | None = None
    recommended: bool = False
    hidden: bool = False
    submit_action: str | None = None
    oauth: OAuthConfig | None = None
    how_to: str | None = None
    help_url: str | None = None
    fields: list[ConnectorField] = []
    cloud: CloudMethod | None = None
    # Field(s) a saved connection is named after; read from the raw spec by
    # cowork/services/connectors/identity.py.
    name_from: str | list[str] | None = None
    test_request: ConnectorTestRequest | None = None

    @field_validator("id")
    @classmethod
    def _validate_id_format(cls, v: str) -> str:
        if not _METHOD_ID_PATTERN.match(v):
            raise ValueError(
                f"method id {v!r} must be lowercase alphanumeric with hyphens/underscores only"
            )
        return v


class ConnectorForm(BaseModel):
    form_id: str
    title: str
    subtitle: str | None = None
    logo: str | None = None
    logo_color: str | None = None
    methods: list[ConnectorMethod] | None = None
    fields: list[ConnectorField] | None = None
    #: A single-method form's test request; a multi-method form puts one on each method.
    test_request: ConnectorTestRequest | None = None


class ConnectorMetadataResponse(BaseModel):
    id: str
    label: str
    description: str
    category: str
    logo: str | None = None
    logo_url: str | None = None
    logo_color: str | None = None
    aliases: list[str] = []
    featured: bool = False
    # A short caveat the directory shows as a badge + tooltip on the tile —
    # something true about connecting that the user is better off knowing
    # before they start, not a status field. Set only where there is one;
    # None renders no badge at all.
    notice: str | None = None
    # Org (cloud) mode only: False marks a connector the hosted build can't
    # run yet, so the directory can list it under a desktop-only group instead
    # of hiding it. Always True on desktop, where the whole registry works.
    cloud_available: bool = True
    # A bot people ask from another app, not a data source (Microsoft Teams
    # (Bot)): the directory labels it, and connecting it saves no credential.
    bot: bool = False
    # Built in Cowork and stored per org (or per local install), not shipped
    # in the static registry.
    custom: bool = False
    # A custom connector saved before connection tests existed, which cannot
    # be connected until the agent builds it again.
    needs_rebuild: bool = False
    # Connects with a typed key or token, the kind a custom connector can
    # stand in for: not a database, and not only a sign-in redirect.
    api_key: bool = False


class CustomConnectorUpdate(BaseModel):
    """Changes to a custom connector; omitted fields stay as they are."""

    label: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = None
    category: str | None = Field(default=None, max_length=64)
    featured: bool | None = None
    spec: dict[str, Any] | None = None


class ConnectorCheck(BaseModel):
    """How a custom connector tests its credentials: a GET of ``path`` on the address the member types.

    The template's auth section places the values. There is no host: the
    member supplies it.
    """

    path: str


class ConnectorAuthSummary(BaseModel):
    """Where a custom connector puts the member's values: its auth type and the
    header or query parameter names that carry one. Never a template's text."""

    type: Literal["header", "basic", "query"]
    names: list[str] = []


class ConnectorSpecResponse(ConnectorMetadataResponse):
    keywords: list[str] = []
    form: ConnectorForm
    # Custom connectors only; None for every built-in and for a template saved without one.
    check: ConnectorCheck | None = None
    # Custom connectors only, and only beside a usable check.
    auth_summary: ConnectorAuthSummary | None = None
    # Agent-facing notes on using this connector's API once connected: traps,
    # efficient endpoints, auth quirks. The chat agent sees them only when a
    # connection of this engine exists; the credential prober sees them while
    # testing one. Declared so specs validate; excluded from API responses, read
    # them via ConnectorSpecRegistry.usage_notes_for.
    #
    # Writing rules: English, imperative, only what the agent cannot guess. No
    # #/##/### headings outside code fences (the text sits under a ### heading).
    # Written for both readers: no references to one reader's tools (e.g.
    # report_success), and never explain where credentials live or how env var
    # names are built, since each reader's own prompt does that and they differ.
    # Describe per-method differences by field name (`app_password`,
    # `access_token`), not by env var name.
    usage_notes: str | None = Field(default=None, exclude=True)


class CustomConnectionResponse(BaseModel):
    """A member's stored custom API connection, as auth lists it: never a value."""

    id: int
    connector_id: str
    name: str
    secure_keys: list[str] = []
    status: str
    credential_version: int
    created_at: datetime | None = None
    updated_at: datetime | None = None
    # The member deleted the template this connection was made from; it can
    # still be deleted, but not connected again.
    template_missing: bool = False


class CustomConnectRequest(BaseModel):
    """Connect a member's own custom connector: a name, the API address they type, and the field values."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    address: str = Field(min_length=1, max_length=300)
    values: dict[str, Any] = Field(default_factory=dict, repr=False)

    @field_validator("name")
    @classmethod
    def _name_trimmed(cls, value: str) -> str:
        """Store the name trimmed: a chat's toggle and the producer match it exactly, and the form trims.

        Measured after trimming, as auth measures it, so a name auth would refuse is refused here.
        """
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("name must not be blank")
        if len(trimmed) > CUSTOM_CONNECTION_NAME_MAX:
            raise ValueError(f"name must be at most {CUSTOM_CONNECTION_NAME_MAX} characters")
        return trimmed


class CustomConnectorAvailability(BaseModel):
    """Whether the caller can build a custom connector that is kept for reuse."""

    can_build: bool


class MatchRequest(BaseModel):
    query: str
    max_candidates: int = Field(default=3, ge=1, le=5)


class MatchCandidate(BaseModel):
    id: str
    confidence: float


class MatchResponse(BaseModel):
    candidates: list[MatchCandidate]
    needs_clarification: bool
    stage: str
    question: str | None = None


class SubmitFormRequest(BaseModel):
    connector_id: str | None = None
    method: str | None = None
    name: str = ""
    conversation_id: str | None = None
    values: dict[str, Any] = Field(default_factory=dict)
    skipped: list[str] = Field(default_factory=list)
    # Compat: the current client sends form_id + form_spec instead of
    # connector_id + method. Derive from these if connector_id is absent.
    form_id: str | None = None
    form_spec: dict[str, Any] | None = None

    def resolve_connector_id(self) -> str:
        """Return the connector id this submission saves under.

        Precedence: explicit ``connector_id``, the registry-stamped
        ``form_spec._connector_id``, the spec's declared ``engine``, then the
        legacy ``form_id`` fallthrough.

        Raises:
            InvalidConnectorIdError: when the resolved id is not a usable engine.
            ValueError: when nothing names a connector.
        """
        spec = self.form_spec or {}
        candidate = (
            self.connector_id
            or spec.get("_connector_id")
            or spec.get("engine")
            or (self.form_id.removesuffix("-connector") if self.form_id else None)
        )
        if not candidate:
            raise ValueError("connector_id is required")
        return validate_engine_id(candidate)

    def resolve_method(self) -> str | None:
        if self.method:
            return self.method
        if self.form_spec:
            return self.form_spec.get("selected_method") or self.form_spec.get("auth_method")
        return None


class SaveConnectionResponse(BaseModel):
    status: str
    submission_id: str
    engine: str
    name: str
    method: str | None
    user_label: str | None = None


class ConnectionSummaryResponse(BaseModel):
    engine: str
    name: str
    # Human-facing name for the card (label or derived identity); falls back to
    # `name` (the slug) client-side when null.
    display_name: str | None = None
    created_at: str | None = None
    label: str | None = None
    user_label: str | None = None
    logo: str | None = None
    logo_color: str | None = None
    # "needs_reconnect" when the connection's token was lost/revoked; absent
    # when healthy. Lets the catalogue card show a warning without requiring
    # the client to fetch each connection's full detail first.
    status: str | None = None
    # The connection's connector is a custom one built in Cowork.
    custom: bool = False
    # The caller can't change it: the operator's own, or one someone else
    # shares (ConnectionsService.can_change).
    managed: bool = False
    # Shared with the caller rather than theirs to change: in the
    # shared-connection registry (its creator sees it shared too), or, where
    # connections are left shared, another person's base-vault entry the caller
    # didn't create (LayeredDataVault.is_shared).
    shared: bool = False
    # A member's custom MCP server in org mode: the address auth stored, which
    # the web panel shows. None for every other connection.
    server_url: str | None = None
    # How it was connected ("mcp", "browser_oauth_builtin", ...), and for an
    # MCP connection its tool access ("read" | "write" | "none"), so the card
    # can show the access without fetching each connection's detail.
    method: str | None = None
    access_mode: str | None = None


class ConnectionDetailResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    engine: str
    name: str
    display_name: str | None = None
    user_label: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    connector_id: str | None = None
    method: str | None = None
    fields: dict[str, Any] = Field(default_factory=dict)
    # Names of fields in `fields` that were masked with VAULT_KEEP_SENTINEL —
    # lets the client show a "saved" indicator instead of the raw sentinel.
    secure_keys: list[str] = Field(default_factory=list, serialization_alias="secureKeys")
    # The caller can't change it: the operator's own, or one someone else
    # shares (ConnectionsService.can_change).
    managed: bool = False
    # Shared with the caller rather than theirs to change: in the
    # shared-connection registry (its creator sees it shared too), or, where
    # connections are left shared, another person's base-vault entry the caller
    # didn't create (LayeredDataVault.is_shared).
    shared: bool = False


class DirectSaveRequest(BaseModel):
    connector_id: str
    method: str | None = None
    name: str = ""
    replace_existing: bool = False
    values: dict[str, Any] = Field(default_factory=dict)


class DirectSaveResponse(BaseModel):
    ok: bool
    name: str
    label: str
    user_label: str | None = None


class PickedFile(BaseModel):
    """A Drive file the user explicitly granted access to via the Google
    Picker — drive.file scope only covers files the app created itself,
    so this is how existing files become accessible."""

    id: str
    name: str
    mime_type: str | None = Field(default=None, alias="mimeType")
    icon_url: str | None = Field(default=None, alias="iconUrl")
    url: str | None = None
    # Required by Drive API alongside `id` for many files not owned by the
    # connecting account (link-shared docs especially) — without it,
    # files.get()/files.export() return 404 notFound even with a valid,
    # correctly-granted token.
    resource_key: str | None = Field(default=None, alias="resourceKey")
    # Project names this file has been explicitly added to (via the chat
    # composer or a project's Project files rail) — empty when the file
    # was only ever picked from the connection-details "Pick files"
    # button, which has no project context. Drives per-project scoping
    # of the Project files display; the underlying Drive grant itself
    # remains connection-wide regardless of this list.
    projects: list[str] = Field(default_factory=list)

    model_config = ConfigDict(populate_by_name=True)


class PatchPickedFilesBody(BaseModel):
    files: list[PickedFile] = Field(default_factory=list)


class PickerTokenResponse(BaseModel):
    """What the SPA needs to build a Google Picker itself. `api_key` is
    auth's `picker_api_key` under a different name, so this pins a rename
    the client would otherwise only assert by hand."""

    access_token: str
    account_email: str = ""
    api_key: str
    app_id: str


class OAuthStartRequest(BaseModel):
    client_id: str = ""
    client_secret: str = ""
    extra_fields: dict[str, str] = Field(default_factory=dict)


class OAuthFinishRequest(BaseModel):
    """The one-time completion id auth put in the finish page's address fragment.

    Only bounded here: auth decides whether it is a valid id and answers any
    other with 410 ``expired``, so the finish page shows one message for both.
    """

    model_config = ConfigDict(extra="forbid")

    completion: str = Field(max_length=256)


class OAuthStartResponse(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    auth_url: str = Field(serialization_alias="authUrl")
    redirect_uri: str = Field(serialization_alias="redirectUri")
    started_at: str = Field(serialization_alias="startedAt")
    state: str


class DisabledConnection(BaseModel):
    engine: str
    name: str
    # Hosted datasource names are editable. The schedule stores the credential's
    # stable id, while other connectors use their immutable engine and slug.
    datasource_id: int | None = Field(default=None, ge=1, strict=True, exclude_if=lambda value: value is None)
    # A connection another member shared: matched by its id only, never a name.
    # The server sets it from the person's listing; what a request sends is ignored.
    shared: bool | None = Field(default=None, exclude_if=lambda value: value is not True)


# Far above any person's connection count; bounds the work one request asks for.
MAX_TOOL_CONTEXT_DISABLED = 200

# The display copy of a tool description, cut past this many characters and
# ending with an ellipsis; its size is measured on the full text.
TOOL_CONTEXT_DESCRIPTION_CHARS = 2000


class ToolContextRequest(BaseModel):
    """A chat's turned-off connections, as its next message would send them."""

    disabled_connections: list[DisabledConnection] = Field(default_factory=list, max_length=MAX_TOOL_CONTEXT_DISABLED)


class ToolContextTool(BaseModel):
    """One tool as a turn sends it: its registered name, its description cut
    to TOOL_CONTEXT_DESCRIPTION_CHARS for display with an ellipsis when cut,
    and the estimated tokens of its full definition."""

    name: str
    description: str
    est_tokens: int


class ConnectionToolContext(BaseModel):
    """One MCP connection's tools in turn order and their summed estimate.

    ``error`` is ``"unavailable"`` when the connection's record could not be
    read or its server could not be listed; ``tools`` is then empty.
    """

    engine: str
    name: str
    tools: list[ToolContextTool]
    est_tokens: int
    error: Literal["unavailable"] | None = None


class ToolContextResponse(BaseModel):
    """The tool-context answer: the caller's MCP connections left on, in turn
    order; empty in org mode or with an anton that has no helper."""

    connections: list[ConnectionToolContext]


class DatasourceTls(BaseModel):
    """Transport security for a cloud datasource connection.

    `system` and `custom_ca` verify the chain and the hostname and differ only
    in which authorities they trust. `encrypted` encrypts without checking who
    answered, `disabled` does neither, and `prefer` takes encryption where the
    server offers it. The default is `prefer`, because a self-hosted server
    usually has the certificate its installer generated for it, or none, and
    a form left at its default asks for nothing more.
    """

    model_config = ConfigDict(extra="forbid")

    mode: Literal["system", "custom_ca", "encrypted", "disabled", "prefer"] = "prefer"
    ca_pem: str | None = None


class DatasourceAudience(BaseModel):
    """Who besides its managers may use a connection. A manager sees all of
    it; anyone else only org_allowed, their own teams and themselves."""

    model_config = ConfigDict(extra="ignore")

    org_allowed: bool
    allowed_team_ids: list[str]
    allowed_user_ids: list[str]


class DatasourceCreateRequest(BaseModel):
    """A cloud datasource connection as the client submits it.

    Either structured fields or a DSN, never both; the normalizer in
    services/connectors/datasources.py turns it into auth's payload.
    """

    model_config = ConfigDict(extra="forbid")

    connector_id: str
    method: str
    name: str = Field(min_length=1, max_length=128)
    input_mode: Literal["structured", "dsn"] = "structured"
    dsn: str | None = None
    host: str | None = None
    port: int | None = None
    database: str | None = None
    # `schema` on the wire, since that is what the engine calls it; the field
    # is renamed here only because the name shadows an attribute of BaseModel.
    db_schema: str | None = Field(default=None, alias="schema")
    username: str | None = None
    password: str | None = None
    tls: DatasourceTls | None = None
    # The connection's query budget; auth applies its defaults when left out,
    # and accepts them only while datasource sharing is on.
    max_concurrent: int | None = Field(default=None, ge=1)
    max_per_minute: int | None = Field(default=None, ge=1, le=600)


class DatasourceEditRequest(DatasourceCreateRequest):
    """An edit, guarded by the connection revision the client read.

    Auth moves the revision on every edit, a rename included, so an edit made
    from a stale read is refused; the credential version is not the guard.
    """

    expected_revision: int = Field(ge=1)


class DatasourceConnectionResponse(BaseModel):
    """Auth's connection metadata, allowlisted.

    extra="ignore" so a field auth adds later is dropped here rather than
    forwarded to a client this server never vetted it for.
    """

    model_config = ConfigDict(extra="ignore")

    id: int
    connector_id: str
    method: str
    name: str
    status: str
    credential_version: int
    revision: int
    host_masked: str
    port: int | None = None
    database: str
    db_schema: str | None = Field(default=None, alias="schema")
    username: str
    tls_mode: str
    validation_error: str | None = None
    # The gateway's own word for a refusal, on the three routes that run a
    # validation attempt. Auth stores a verdict and not a cause, so without
    # this a failed connection can say nothing a caller could act on. Absent
    # everywhere no attempt was made.
    validation_code: str | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    # Present only while datasource sharing is on.
    description: str | None = None
    managed_by: Literal["person", "org_admins"] | None = None
    audience: DatasourceAudience | None = None
    editable: bool | None = None
    max_concurrent: int | None = None
    max_per_minute: int | None = None


class DatasourceSharedItem(BaseModel):
    """A connection another member shared with the caller: no host, port,
    database, username, credential or budget ever reaches this shape."""

    model_config = ConfigDict(extra="ignore")

    id: int
    connector_id: str
    name: str
    description: str = ""
    status: str
    audience: DatasourceAudience
    editable: bool = False


class DatasourceSharingAbility(BaseModel):
    """What the app needs for the caller's Share button, as auth answers it."""

    model_config = ConfigDict(extra="ignore")

    can_share: bool


class DatasourceSharedResponse(BaseModel):
    """The connections shared with the caller, and whether the caller may
    share. Empty and null while datasource sharing is off, and ``sharing``
    null when auth could not read the caller's roles."""

    shared_with_you: list[DatasourceSharedItem] = Field(default_factory=list)
    sharing: DatasourceSharingAbility | None = None


class DatasourceSharingRequest(BaseModel):
    """Who besides its managers may use a connection, replaced whole, and the
    name and description they see. All three audience fields are required, as
    auth requires them; an empty audience means its managers only."""

    model_config = ConfigDict(extra="forbid")

    org_allowed: bool
    allowed_team_ids: list[str] = Field(max_length=MAX_TEAMS_PER_RULE)
    allowed_user_ids: list[str] = Field(max_length=MAX_PEOPLE_PER_RULE)
    name: str | None = Field(default=None, min_length=1, max_length=128)
    description: str | None = Field(default=None, max_length=500)


class DatasourceSharingResponse(BaseModel):
    """A connection's name, description, manager and audience after a share."""

    model_config = ConfigDict(extra="ignore")

    id: int
    name: str
    description: str = ""
    managed_by: Literal["person", "org_admins"]
    revision: int
    org_allowed: bool
    allowed_team_ids: list[str]
    allowed_user_ids: list[str]


class ConnectorTestAnswer(BaseModel):
    """The member's answer to a waiting custom connector test: the id of the
    approval or confirmation it answers, exactly one of the two."""

    model_config = ConfigDict(extra="forbid")

    approval_id: str | None = Field(default=None, min_length=1, max_length=64)
    confirm_id: str | None = Field(default=None, min_length=1, max_length=64)
