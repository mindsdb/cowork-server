"""Cowork-side tool wrappers.

Anton's stock tools (PUBLISH_TOOL, CONNECT_DATASOURCE_TOOL, …) are
written for the CLI: they assume a Rich Console attached to a TTY,
they pop the system browser, and they hold the user's gaze with
animated spinners. None of that works inside the FastAPI process the
desktop app spawns.

We build cowork-flavoured wrappers that share the LLM-facing schema
(name / description / input_schema) so the model uses them
identically, but whose handlers do the actual work in a way that
makes sense for a server process: no console.print, no Live spinner,
no webbrowser.open. Status flows back to the desktop UI through the
normal SSE event stream and the response string the LLM renders.

PUBLISH_TOOL is overridden here, and CONNECT_DATASOURCE_TOOL keeps anton's
handler with a vault that matches only the asker's own connections. Add more
here as needed; same pattern.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import Awaitable, Callable, Iterable
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar
import uuid

from cowork.common.settings.app_settings import get_app_settings
from cowork.common.settings.user_settings import current_settings_scope
from cowork.db.scoped import LOCAL_SCOPE, MissingTenantScopeError, tenant_scope_required
from cowork.db.units import run_db
from cowork.deployment_identity import identity_for_turn
from cowork.schemas.connectors import InvalidConnectorIdError, validate_engine_id
from cowork.services.connectors.catalog import ConnectorCatalog
from cowork.services.connectors.connections import ConnectionsService
from cowork.services.connectors.custom_connectors import (
    NEEDS_REBUILD_FOR_AGENT,
    UnstorableFormError,
    check_handcrafted_form,
    handcrafted_form_allowed,
    has_test_requests,
    scope_is_one_persons,
)
from cowork.services.connectors.persist import vault_for_scope
from cowork.services.connectors.sharepoint import ENGINE as SHAREPOINT
from cowork.services.connectors.specs._registry import (
    TEAMS_BOT_CONNECTOR,
    ConnectorSpecRegistry,
    registry,
    served_form,
)


if TYPE_CHECKING:
    from cowork.harnesses.anton_harness.confirm_card import Decision
    from cowork.schemas.artifact_access import ArtifactAccessRequest
    from cowork.services.datasource_approval import DatasourceKey
    from cowork.services.publish import DatasourceApprovalRequired
    from cowork.services.publish_approval import PublishApproval, PublishAsk

logger = logging.getLogger(__name__)
T = TypeVar("T")


def _published_state(raw_path: str) -> dict:
    """Delegate to the publish service so the tool and GUI agree on where
    `.published.json` lives. Imported lazily to avoid a startup import cycle.

    Every helper here resolves paths in the turn's own scope, the one the
    producer binds (use_settings_scope): a person's partition where projects
    are personal. Unbound, the scan refuses on a partitioned deployment.
    """
    from cowork.common.settings.user_settings import current_settings_scope
    from cowork.services.publish import published_state
    return published_state(raw_path, scope=current_settings_scope())


def _publish_artifact(
    raw_path: str,
    access: ArtifactAccessRequest | None = None,
    approved_datasources: frozenset[DatasourceKey] | None = None,
    approval: PublishApproval | None = None,
) -> dict:
    """Desktop publish for the agent's own `publish_or_preview` tool.

    Resolves the artifact, its root and the credential the same way the HTTP
    endpoints do — `publish_artifact` takes all three explicitly now.
    """
    from cowork.common.settings.user_settings import current_settings_scope
    from cowork.services.publish import desktop_publish_context, publish_artifact

    scope = current_settings_scope()
    artifact, artifacts_base, api_key, publish_url = desktop_publish_context(
        raw_path, scope=scope
    )
    return publish_artifact(
        artifact, artifacts_base=artifacts_base,
        api_key=api_key, publish_url=publish_url, access=access, scope=scope,
        approved_datasources=approved_datasources, approval=approval,
    )


def _published_owner_state(raw_path: str) -> dict:
    """Raw owner-side `.published.json` entry (mode/access_password/…) so the
    tool can preserve prior access on re-publish. Lazily imported to avoid a
    startup import cycle."""
    from cowork.common.settings.user_settings import current_settings_scope
    from cowork.services.publish import published_owner_state
    return published_owner_state(raw_path, scope=current_settings_scope())


def _access_from_state(entry: dict) -> ArtifactAccessRequest:
    """Rebuild input access from a stored .published.json entry.

    Single source of truth: anton.publish_access.access_from_owner_side."""
    from anton.publish_access import access_from_owner_side

    from cowork.schemas.artifact_access import ArtifactAccessRequest
    return ArtifactAccessRequest.of_publisher(access_from_owner_side(entry))


# Cowork-flavoured description/prompt for the publish_or_preview tool.
# The CLI-flavoured copies inside anton-core's `tools.py` describe the
# interactive CLI flow ('ask' prompts the user, 'preview' opens a
# browser), which doesn't exist in the desktop process and confuses the
# LLM there, so we override them in `build_cowork_publish_tool`.
# Default hosts fill the placeholders with the desktop app and MindsHub
# publishing. A self-hosted deployment runs in the browser and publishes to
# its own publisher, so its text names neither.
_PUBLISH_DESCRIPTION = (
    "Preview, check, or publish an HTML dashboard / report. Pass as "
    "`file_path` the artifact's slug or the absolute path that "
    "`create_artifact` or `generate_artifact` returned. Actions: "
    "'ask' (default) and 'preview' check whether the file is already "
    "published and return the public URL if so — they DON'T publish; "
    "use them when generating a new file to confirm state. 'publish' "
    "actually publishes (or re-publishes if a report_id already exists) "
    "and returns the public URL. {panel} — but you should call "
    "action='publish' directly whenever the user asks to publish, "
    "share, deploy, or make-public any artifact you generated. No "
    "slash command, no extra confirmation."
)
_PUBLISH_PROMPT = (
    "{heading}\n"
    "- Publishing dashboards or reports to the web is done ONLY via the `publish_or_preview` tool.\n"
    "- When the user asks to publish / share / deploy / make-public a generated artifact, call this\n"
    "  tool with `action: 'publish'` directly. Don't ask the user to use a slash command or a UI\n"
    "  panel — {from_chat}.\n"
    "- To check whether something is already published (e.g. the user asks 'is it live?'), call with\n"
    "  `action: 'ask'` or `action: 'preview'` — both return the public URL if one exists, without\n"
    "  publishing or re-publishing.\n"
    "- Re-running with `action: 'publish'` on a file that was already published reuses its\n"
    "  `report_id` so the public URL stays stable across edits.\n"
    "- NEVER attempt to publish via scratchpad code. There is no `_get_env`, `publish_or_preview`,\n"
    "  or publish helper available in the scratchpad namespace — calling them will raise NameError.\n"
    "  The tool handles credential resolution internally; you do not need to fetch or pass an API key.\n"
    "- Do NOT upload, post, or share generated files (HTML, data, images) to external hosting\n"
    "  services (paste sites, gists, CDNs, file hosts) via scratchpad code — unless the user\n"
    "  explicitly names the service and confirms. This rule applies only to sharing generated\n"
    "  output with the public internet; reading public APIs and writing to the user's connected\n"
    "  datasources (databases, CRMs, etc.) is fine.\n"
    "ACCESS MODE:\n"
    "- Before publishing you MUST know the access mode. If the user stated it\n"
    "  (e.g. 'publish with password', 'share only with a@x.com', 'make it public'), use it:\n"
    "  set access_mode (+ password/emails/org_allowed/owner_only) accordingly.\n"
    "- If the user did NOT specify an access mode, ASK them in chat which one they want —\n"
    "  public (anyone with the link), password-protected, restricted to specific emails /\n"
    "  the whole organization, or private to themselves — and wait for their answer before\n"
    "  calling this tool with action='publish'. Do NOT silently default to public.\n"
    "- NEVER invent a password. If the user chooses password, get the value from them in chat\n"
    "  or point them to the publish panel (Access → Password).\n"
    "- For 'only me' / 'just for myself' / 'private to me', set access_mode='restricted' with\n"
    "  owner_only=true and no emails. Leaving emails empty WITHOUT owner_only publishes PUBLICLY.\n"
    "- Exception: when re-publishing an artifact that already has access on record and the user\n"
    "  says nothing new about access, omit these fields to keep its previous access (no need to\n"
    "  ask again).\n"
)
# Only where full-stack apps publish: the self-hosted publisher refuses them.
_FULLSTACK_CARD_RULE = (
    "- Publishing a full-stack app can show the user a card listing the connections whose\n"
    "  credentials it uploads. If they cancel, don't work around the card by editing\n"
    "  `.published.json`, `metadata.json` or the artifact's id.\n"
)
COWORK_PUBLISH_DESCRIPTION = _PUBLISH_DESCRIPTION.format(
    panel="In the desktop app the user can also publish via the Live Artifacts panel",
)
COWORK_PUBLISH_PROMPT = _PUBLISH_PROMPT.format(
    heading="CONTENT SHARING POLICY (desktop chat):",
    from_chat="publishing works straight from chat when MindsHub is configured",
) + _FULLSTACK_CARD_RULE
# A self-hosted deployment publishes to its own publisher, which takes HTML
# and Markdown only: `publish_artifact` refuses a full-stack artifact there
# (`FULLSTACK_PUBLISH_UNSUPPORTED`). The agent hears it before it builds one.
_SELF_HOSTED_FULLSTACK_EXCEPTION = (
    "Full-stack apps (a backend with its frontend) can't be published from this "
    "deployment: publish an HTML page or a Markdown document."
)
SELF_HOSTED_PUBLISH_DESCRIPTION = (
    _PUBLISH_DESCRIPTION.format(panel="The user can also publish from the Live Artifacts panel")
    + " "
    + _SELF_HOSTED_FULLSTACK_EXCEPTION
)
SELF_HOSTED_PUBLISH_PROMPT = _PUBLISH_PROMPT.format(
    heading="CONTENT SHARING POLICY:",
    from_chat="publishing works straight from chat",
)
# The tool never publishes a public website: only the owner's save in the
# Share panel turns one on.
WEBSITE_PUBLISH_PROMPT = (
    "PUBLIC WEBSITE:\n"
    "- An artifact's owner can make it a public website in its Share panel (\"Public website\").\n"
    "  This tool never does, and it has no access_mode for it.\n"
    "- When the user asks to make an artifact a website, tell them to choose \"Public website\" in\n"
    "  the artifact's Share panel. Don't publish it with another access mode instead.\n"
    "- When this tool answers that an artifact is a public website, don't publish it: saved changes\n"
    "  reach the site automatically, and who can open it is changed in the Share panel.\n"
)
WEBSITE_REQUEST_ANSWER = (
    "This tool can't make an artifact a public website. Tell the user to open the artifact's Share "
    "panel and choose \"Public website\"; only the artifact's owner can turn it on. Don't publish it "
    "with another access mode instead."
)
WEBSITES_UNAVAILABLE_ANSWER = (
    "Websites are not available on this deployment. Tell the user so, and don't publish the "
    "artifact with another access mode unless they choose one."
)


def _websites_offered() -> bool:
    """Whether the Share panel offers "Public website" here."""
    return get_app_settings().artifact_websites_offered()


def _website_request_answer() -> str:
    return WEBSITE_REQUEST_ANSWER if _websites_offered() else WEBSITES_UNAVAILABLE_ANSWER


def _website_answer(title: str, url: str) -> str:
    """What the tool answers for an artifact that is a live public website."""
    where = f" at {url}" if url else ""
    return (
        f"{title} is a public website{where}. Saved changes reach it automatically, so don't publish "
        "it. Who can open it is changed only in the artifact's Share panel, by its owner."
    )


# Appended where a first publish without access raises AccessChoiceRequired:
# a shared publish token has no owner to let in.
FIRST_PUBLISH_ACCESS_RULE = (
    "- This deployment can't publish a link only the user can open: never set owner_only, and\n"
    "  on a first publish always pass access_mode, asking the user which access they want first.\n"
)


def _resolve_publish_path(session: Any, raw_path: str) -> Path | None:
    """The existing path `raw_path` names, or None when nothing matches.

    A relative path is looked up in the session project's artifacts folder
    first (`<slug>`, `<slug>/<file>`, `artifacts/<slug>/...`), then under the
    project folder, where `.anton/artifacts/<slug>` resolves. `..` in a
    relative path is refused: resolving collapses it even through a missing
    folder, so `artifacts/../.anton/memory` would otherwise land in
    `.anton/memory`.
    """
    from cowork.services.artifacts import _candidate_relative_artifacts

    try:
        path = Path(raw_path).expanduser()
        workspace = getattr(session, "_workspace", None)
        base = getattr(workspace, "base", None)
        if not path.is_absolute() and base:
            if ".." in path.parts:
                return None
            # `as_posix()` drops the `.` segments and doubled slashes that
            # the helper would otherwise reject (`artifacts//<slug>`).
            matches = _candidate_relative_artifacts(
                path.as_posix(), [Path(workspace.artifacts_dir)]
            )
            if matches:
                return matches[0]
            path = Path(base) / path
        path = path.resolve()
        return path if path.exists() else None
    except (OSError, RuntimeError, ValueError):
        # NUL bytes, over-long names and unknown `~user` raise here.
        return None


_DATASOURCES_NOT_APPROVED = {
    "cancelled": (
        "PUBLISH FAILED: The user didn't approve sending these credentials, so nothing was published. "
        "Don't publish it another way; ask what they'd like to change."
    ),
    "timeout": (
        "PUBLISH FAILED: The user didn't answer in time, so nothing was published. "
        "The user can publish it from the Share dialog."
    ),
    "unavailable": (
        "PUBLISH FAILED: Confirmation isn't available in this conversation, so nothing was published. "
        "The user can publish it from the Share dialog."
    ),
    "error": "PUBLISH FAILED: The confirmation card failed, so nothing was published.",
}


#: Why a publish that asked first wasn't made. Only a refusal differs from the
#: connections card's answers.
_PUBLISH_NOT_ALLOWED = {
    **_DATASOURCES_NOT_APPROVED,
    "cancelled": (
        "PUBLISH FAILED: The user didn't allow this publish, so nothing was published. "
        "Don't publish it another way; ask what they'd like to change."
    ),
}


def _card_artifact_name(exc: DatasourceApprovalRequired, file_path: Path) -> str:
    """The artifact the card names: the published folder the server resolved,
    else the folder of the path the tool resolved, never the agent's `title`.
    The agent names folders too, so only word characters, `.` and `-` show."""
    name = exc.artifact_slug or (file_path.name if file_path.is_dir() else file_path.parent.name)
    return re.sub(r"[^\w.-]+", "-", name)[:80] or "this app"


async def _confirm_datasources(session: Any, artifact_name: str, pending: list[dict[str, str]]) -> str:
    """Show the card listing the connections whose credentials a publish
    would upload (confirm_card); only "confirmed" lets them leave."""
    from cowork.harnesses.anton_harness.confirm_card import confirm_card

    names = ", ".join(item["label"] for item in pending)
    return await confirm_card(
        session,
        key="publish",
        prompt=f'Publishing "{artifact_name}" will upload the credentials of these connections to MindsHub: {names}.',
        confirm=("publish", "Publish", "Upload these credentials with the app"),
        cancel_detail="Publish nothing",
        confirm_style="primary",
    )


#: Shows the person what a publish would do and returns their decision.
AskToPublish = Callable[["PublishAsk"], Awaitable["Decision"]]


async def _cowork_publish_or_preview(session: Any, tc_input: dict, *, ask: AskToPublish | None = None):
    """Server-side equivalent of anton.tools.handle_publish_or_preview.

    Mirrors the same `action` semantics:
      - 'ask' / 'preview' → return a string pointing the user at the
        Live Artifacts panel; the desktop UI already exposes preview
        and publish buttons there. We don't open a browser here.
      - 'publish' → call anton.publisher.publish directly, persist the
        result in `<output_dir>/.published.json`, return the view URL.

    With `ask`, a publish that someone other than the user could open, or
    that sends a connection's credentials for the first time, goes out only
    once `ask` answers "confirmed" to it. It asks once for both.
    """
    raw_path = tc_input.get("file_path", "")
    title = tc_input.get("title", "Dashboard")
    action = (tc_input.get("action") or "ask").lower()

    if not raw_path:
        return "publish_or_preview: missing file_path"

    file_path = _resolve_publish_path(session, raw_path)
    if file_path is None:
        # Echo only what the agent passed: the joined path could name a folder
        # outside the artifacts (e.g. `.anton/memory`).
        shown = raw_path if len(raw_path) <= 200 else raw_path[:200] + "…"
        return (
            f"Artifact not found: {shown!r}. Pass the artifact's slug "
            "(list_artifacts shows it) or the absolute path that "
            "create_artifact or generate_artifact returned."
        )

    abs_path = str(file_path)

    from cowork.models.artifact_owner_choice import AccessMode

    # 'ask'/'preview' are non-destructive: report current publish state so the
    # LLM can choose publish-vs-re-publish. State is resolved by the service so
    # fullstack (.published.json at the artifact root) and static (next to the
    # primary file) never disagree — the desync that gave fullstack a new URL
    # on every re-publish.
    #
    # Why the publish path is spelled out so directly: an earlier version told
    # the LLM "the user can publish from the Live Artifacts panel", which it
    # read as "publishing is the user's job" and never called action='publish'
    # even when explicitly asked. The wording below makes clear it CAN act.
    if action in ("ask", "preview"):
        state = _published_state(abs_path)
        # A website is kept live by saves; the tool never re-publishes it.
        owner_state = _published_owner_state(abs_path)
        if owner_state.get("mode") == AccessMode.WEBSITE and owner_state.get("published", True) is not False:
            return _website_answer(title, str(state.get("url") or owner_state.get("url") or ""))
        if state.get("published") and state.get("url"):
            return (
                f"{title} is already published at {state['url']}. "
                f"It is also visible inline + in the Live Artifacts panel. "
                f"If the user asks to re-publish, call this tool again with "
                f"action='publish' — the same report_id is reused so the URL stays stable."
            )
        from_chat = (
            "MindsHub publishing works directly from chat in the desktop app"
            if identity_for_turn() is None
            else "publishing works directly from chat"
        )
        return (
            f"{title} is at {file_path} and visible in the Live Artifacts "
            f"panel. It has NOT been published to the public web yet. If the "
            f"user asks to publish / share / make it public, call this tool "
            f"again with action='publish' — {from_chat}, no slash command needed."
        )

    if action != "publish":
        return f"publish_or_preview: unknown action '{action}'"

    # Resolve the access spec: explicit tool fields > preserve previous > the service's default.
    from pydantic import ValidationError

    from cowork.schemas.artifact_access import ArtifactAccessRequest, access_refusal

    access_mode = tc_input.get("access_mode")
    # NOTE: _published_owner_state (not _published_state): the latter drops
    # mode/access_password, which would silently reset to public.
    prev = _published_owner_state(abs_path)
    if prev.get("mode") == AccessMode.WEBSITE and prev.get("published", True) is not False:
        return _website_answer(title, str(prev.get("url") or ""))
    if access_mode == AccessMode.WEBSITE:
        return _website_request_answer()
    if access_mode == "password":
        pw = (tc_input.get("password") or "").strip()
        if not pw:
            return (
                "A password is required but was not provided. Tell the user to set it "
                "from the publish panel (Access → Password) — do NOT ask for the "
                "password in chat and never invent one."
            )
        access = ArtifactAccessRequest(mode=AccessMode.PASSWORD, password=pw)
    elif access_mode == "restricted":
        from anton.publish_access import parse_emails
        valid, invalid = parse_emails(tc_input.get("emails") or [])
        if invalid:
            # Parity with anton.tools: dropping these would collapse the
            # selection and publish PUBLICLY behind the user's back.
            return (
                "INVALID: these are not valid email addresses: "
                f"{', '.join(invalid)}. Fix them or omit them, then call the tool again."
            )
        access = ArtifactAccessRequest(
            mode=AccessMode.RESTRICTED,
            allowed_emails=valid,
            org_allowed=bool(tc_input.get("org_allowed")),
            owner_only=bool(tc_input.get("owner_only")),
        )
    elif access_mode == "public":
        access = ArtifactAccessRequest(mode=AccessMode.PUBLIC)
    else:
        # No access fields: preserve the artifact's previous access on re-publish.
        try:
            # None on a first publish, and for a taken-down website (which only
            # its owner publishes): publish_artifact applies the default
            # (owner-only, or a refusal where a shared publish token can't
            # publish privately).
            access = (
                _access_from_state(prev)
                if prev.get("report_id") and prev.get("mode") != AccessMode.WEBSITE
                else None
            )
        except ValidationError as exc:
            # The entry is a file the agent can write, so its access fields can
            # hold any type; publishing without them would change who sees it.
            reason = access_refusal(exc.errors(include_url=False))
            logger.info("Cowork publish refused: the kept access can't be read")
            return (
                f"PUBLISH FAILED: The access saved with this artifact can't be read: {reason} "
                "Tell the user to choose its access from the publish panel, and don't pick "
                "one for them."
            )

    # action == 'publish' — delegate to the service (single source of truth for
    # target resolution, fullstack bundling, vault secrets, access, history,
    # and report_id reuse).
    from anton.core.tools.side_effect import SideEffectResult, now_iso

    def _ok(message: str, **fields):
        return SideEffectResult(
            success=True, message=message, committed_at=now_iso(), **fields
        ).to_outcome()

    def _fail(message: str, reason: str = ""):
        return SideEffectResult.failed(message, reason=reason)

    from fastapi import HTTPException

    from cowork.services.datasource_approval import DatasourceKey
    from cowork.services.publish import (
        ARTIFACT_TOO_LARGE_MESSAGE,
        OWNED_BY_OTHER_USER_MESSAGE,
        AccessChoiceRequired,
        DatasourceApprovalRequired,
        PageNotPublishable,
        PublishApprovalRequired,
        PublishOwnedByOtherUser,
        PublishRejected,
        PublishTooLarge,
        ShareOrgRequired,
    )
    from cowork.services.publish_approval import PublishApproval
    from cowork.services.sharing_contract import SHARE_ORG_REQUIRED_INSTRUCTION

    try:
        # A thread of its own: a Markdown page renders in the conversion
        # process, for up to its 30 s, and the upload blocks too. This handler
        # runs on the server's event loop.
        publish = partial(asyncio.to_thread, _publish_artifact, abs_path, access=access)
        try:
            result = await (publish() if ask is None else publish(approval=PublishApproval()))
        except PublishApprovalRequired as exc:
            answer = await ask(exc.ask)
            if answer != "confirmed":
                reason = "publish_approval_declined" if answer == "cancelled" else f"publish_approval_{answer}"
                return _fail(_PUBLISH_NOT_ALLOWED[answer], reason=reason)
            try:
                result = await publish(approval=PublishApproval(allowed=exc.ask))
            except PublishApprovalRequired:
                return _fail(
                    "PUBLISH FAILED: Who can open it, its name, its files or its connections changed while the user "
                    "was deciding, so nothing was published. Tell the user, and publish again only if they ask.",
                    reason="publish_approval_changed",
                )
        except DatasourceApprovalRequired as exc:
            answer = await _confirm_datasources(session, _card_artifact_name(exc, file_path), exc.pending)
            if answer != "confirmed":
                reason = "datasource_approval_declined" if answer == "cancelled" else f"datasource_approval_{answer}"
                return _fail(_DATASOURCES_NOT_APPROVED[answer], reason=reason)
            approved = frozenset(DatasourceKey(item["engine"], item["name"]) for item in exc.pending)
            try:
                result = await publish(approved_datasources=approved)
            except DatasourceApprovalRequired:
                return _fail(
                    "PUBLISH FAILED: The app's connections changed while the user was deciding, so "
                    "nothing was published. Tell the user, and publish again only if they ask.",
                    reason="datasource_approval_changed",
                )
    except AccessChoiceRequired:
        logger.info("Cowork publish refused: no access chosen on a shared publish token")
        return _fail(
            "PUBLISH FAILED: This deployment can't publish a link only the user can open. "
            "Ask the user which access they want (password, specific people, organization or "
            "public) and call again with access_mode.",
            reason="access_choice_required",
        )
    except PublishOwnedByOtherUser:
        # The model can edit files, so spell out that it must not work around
        # the refusal (e.g. by dropping the stored report_id). Not a ban for the
        # rest of the conversation: the user may fix the account and ask again.
        logger.info("Cowork publish refused: %s", OWNED_BY_OTHER_USER_MESSAGE)
        return _fail(
            f"PUBLISH FAILED: {OWNED_BY_OTHER_USER_MESSAGE} The existing link belongs "
            "to another account. Do not retry, and do not publish this artifact under "
            "a new report on your own. Tell the user, and publish again only if they "
            "ask after resolving it.",
            reason="owned_by_other_user",
        )
    except PublishTooLarge:
        # Retrying the same files cannot succeed; the model can shrink them. Kept
        # before the generic HTTPException branch for this do-not-retry advice.
        logger.info("Cowork publish refused: %s", ARTIFACT_TOO_LARGE_MESSAGE)
        return _fail(
            f"PUBLISH FAILED: {ARTIFACT_TOO_LARGE_MESSAGE} Do not retry with the same files. "
            "Tell the user, or remove or shrink large files in the artifact "
            "(PDFs, images) and publish again.",
            reason="too_large",
        )
    except PageNotPublishable as exc:
        # The same file is refused on every try, and each try can hold the
        # server's one conversion for 30 s; the model can shorten the file.
        # Markdown, or a file shared as a page of its own (ENG-4687).
        message = exc.detail["message"]
        logger.info("Cowork publish refused: %s", message)
        what = "the Markdown" if exc.detail["code"] == "markdown_not_publishable" else "the file"
        return _fail(
            f"PUBLISH FAILED: {message} Do not retry with the same file. "
            f"Tell the user, or shorten or simplify {what} and publish again.",
            reason=exc.detail["code"],
        )
    except ShareOrgRequired as exc:
        # The reason is MindsHub's, and classify_upload_error already logged
        # the refusal. A PublishRejected, so kept before that branch, which
        # would drop the code.
        return _fail(f"PUBLISH FAILED: {exc} {SHARE_ORG_REQUIRED_INSTRUCTION}", reason=exc.code)
    except HTTPException as exc:
        # Typed refusals carry their text in `detail`; str(exc) would hand the
        # model "503: {'code': ...}".
        detail = exc.detail
        info = detail if isinstance(detail, dict) else {}
        message = info.get("message") or str(detail)
        reason = info.get("code") or "http_error"
        logger.info("Cowork publish refused: %s", message)
        return _fail(f"PUBLISH FAILED: {message}", reason=reason)
    except ValueError as exc:
        # The service raises ValueError for several distinct reasons. Only the
        # missing-API-key case warrants the STOP/"go configure a key" directive;
        # others (unsupported file type, unresolvable path) are real publish
        # failures — surfacing them as STOP would send the user chasing a key
        # they already have and block a legitimate retry.
        if "api key" in str(exc).lower():
            logger.info("Cowork publish blocked: %s", exc)
            return _fail(
                "STOP: No Minds API key configured. Tell the user to set their "
                "Minds API key in Settings (or in their .env) before publishing. "
                "Do NOT call this tool again until they confirm the key is set.",
                reason="missing_api_key",
            )
        logger.info("Cowork publish rejected: %s", exc)
        return _fail(f"PUBLISH FAILED: {exc}", reason="ValueError")
    except PublishRejected as exc:
        # publish_artifact has already logged the traceback.
        logger.warning("Cowork publish rejected: %s", exc)
        return _fail(f"PUBLISH FAILED: {exc}", reason="PublishRejected")
    except Exception as exc:
        logger.exception("Cowork publish tool failed")
        return _fail(f"PUBLISH FAILED: {exc}", reason=type(exc).__name__)

    inner = result.get("result", {}) if isinstance(result, dict) else {}
    view_url = result.get("url", "") if isinstance(result, dict) else ""
    report_id = inner.get("report_id") or None
    md5 = inner.get("md5") or None
    unapproved = result.get("unapprovedDatasources") if isinstance(result, dict) else None
    notes = ""
    if access is None and isinstance(result, dict) and result.get("accessMode") == AccessMode.RESTRICTED:
        notes += (
            " Only the user can open the link; they can change who can open it in the Share dialog."
        )
    # The service re-reads the entry under its lock, so the owner may have turned
    # the site back on since `prev` was read: trust the result, not `prev`.
    result_mode = result.get("accessMode") if isinstance(result, dict) else None
    if prev.get("mode") == AccessMode.WEBSITE and access is None and result_mode != AccessMode.WEBSITE:
        notes += (
            " It is no longer a public website: it was published with the default access, "
            "and only its owner can make it a website again in the Share panel."
        )
    if unapproved:
        notes += " It was published without the credentials of: " + ", ".join(
            item["label"] for item in unapproved
        ) + "."
    if not view_url:
        # Committed (the service returned) but the URL is missing — success is
        # true, external_url stays null so the ambiguity is explicit, not prose.
        return _ok(
            "Published, but no view URL was returned." + notes,
            resource_id=report_id,
            idempotency_key=report_id,
            content_hash=(f"md5:{md5}" if md5 else None),
        )
    return _ok(
        f"Published successfully! View URL: {view_url}" + notes,
        resource_id=report_id,
        external_url=view_url,
        idempotency_key=report_id,
        content_hash=(f"md5:{md5}" if md5 else None),
    )


#: What the publish tool of a Factory agent's turn adds: every publish someone
#: else could open waits for a card.
ASK_FIRST_PUBLISH_RULE = (
    "- In this chat, publishing something that anyone besides the user can open, or that uploads a\n"
    "  connection's credentials, shows the user a card first. Call the tool as usual and it waits for\n"
    "  their answer. If they don't allow it, don't publish or share it another way.\n"
)


def build_cowork_publish_tool(*, ask_first: bool = False):
    """Construct a ToolDef matching anton's PUBLISH_TOOL schema, but
    with the cowork-aware handler. Lazy-imports anton.tools so callers
    can build the session config without paying the import cost twice.

    The description and prompt are replaced with cowork-flavoured copy
    that says what to pass as `file_path` and tells the LLM publishing
    works directly from chat — no slash command, no UI dance. Without
    these overrides the LLM defaults to CLI-era guidance and refuses
    to call `action: 'publish'` even when the user explicitly asked.
    On a self-hosted deployment the copy names neither the desktop app
    nor MindsHub publishing. Where publishes go through a shared publish
    token, on either kind of host, the prompt also says a first publish
    must name its access. In MindsHub mode with websites on, the prompt
    also says websites are turned on only in the Share panel.

    `ask_first` is for a Factory agent's turn: a publish that someone other
    than the user could open waits for the person's answer on a card
    (publish_card), and the prompt says so.
    """
    from anton.tools import PUBLISH_TOOL
    from anton.core.tools.tool_defs import ToolDef

    from cowork.services.publish import uses_shared_publish_token

    self_hosted = identity_for_turn() is not None
    prompt = SELF_HOSTED_PUBLISH_PROMPT if self_hosted else COWORK_PUBLISH_PROMPT
    # The same scope _publish_artifact publishes in.
    if uses_shared_publish_token(current_settings_scope()):
        prompt += FIRST_PUBLISH_ACCESS_RULE
    if _websites_offered():
        prompt += WEBSITE_PUBLISH_PROMPT
    handler = _cowork_publish_or_preview
    if ask_first:
        from cowork.harnesses.anton_harness.publish_card import ask_to_publish

        prompt += ASK_FIRST_PUBLISH_RULE

        async def handler(session: Any, tc_input: dict):
            return await _cowork_publish_or_preview(session, tc_input, ask=partial(ask_to_publish, session))

    return ToolDef(
        name=PUBLISH_TOOL.name,
        description=SELF_HOSTED_PUBLISH_DESCRIPTION if self_hosted else COWORK_PUBLISH_DESCRIPTION,
        input_schema=PUBLISH_TOOL.input_schema,
        handler=handler,
        prompt=prompt,
    )


##################
# Connector Tools
##################

# Lookup Connector Tool
# The chat agent's "find the canonical spec for this service" path —
# same source of truth the in-app Connector Picker uses. Without this
# tool the LLM would hand-craft each form from training-data memory,
# producing slightly different shapes on each call (sometimes missing
# OAuth, sometimes bare username/password where the service has a
# proper OAuth path, etc.). Routing through the registry guarantees
# the chat-emitted form is byte-identical to what the picker emits.
#
# Mirrors POST /v1/connectors/specs/match:
# stage 1 exact match (id or alias, normalized) → stage 2 token-overlap.
# We don't reuse the route helpers directly to avoid a circular import
# (routes already pulls from anton_api), but the scoring stays in step.

def _lookup_normalize(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _lookup_score(query: str, c: dict) -> float:
    q_tokens = set(_lookup_normalize(query).split())
    if not q_tokens:
        return 0.0
    label_tokens = set(_lookup_normalize(c.get("label", "")).split())
    alias_tokens: set[str] = set()
    for alias in c.get("aliases", []):
        alias_tokens.update(_lookup_normalize(alias).split())
    keyword_tokens = set(_lookup_normalize(" ".join(c.get("keywords", []))).split())
    desc_tokens = set(_lookup_normalize(c.get("description", "")).split())
    score = 0.0
    score += 3.0 * len(q_tokens & label_tokens)
    score += 2.5 * len(q_tokens & alias_tokens)
    score += 1.0 * len(q_tokens & keyword_tokens)
    score += 0.4 * len(q_tokens & desc_tokens)
    return score


def _sharepoint_instruction() -> str:
    """What the agent tells a person who wants SharePoint, instead of collecting its key.

    SharePoint is saved only by its own form in Customize, which checks the
    key with Microsoft first, and that form exists only outside org mode.
    """
    if get_app_settings().tenancy_mode == "org":
        return (
            "Don't ask for SharePoint's key in chat. Tell the person SharePoint is "
            "available in the desktop app."
        )
    return (
        "Don't ask for SharePoint's key in chat and don't call request_credentials for it. "
        "Tell the person to set it up in Customize, under Connections, where Cowork checks "
        "the key with Microsoft. Once it is connected, they bring files into a project with "
        "\"Add files from SharePoint\"."
    )


_TEAMS_BOT_INSTRUCTION = (
    "Microsoft Teams (Bot) holds no data and isn't connected from chat. "
    "The person connects it themselves in Connect Apps and Data."
)


async def _names_the_listed_teams_bot(cid: str, query: str) -> bool:
    """Whether the lookup names Microsoft Teams (Bot) by id or alias, on an install that lists it."""
    asked = {_lookup_normalize(value) for value in (cid, query) if value}

    def named(catalog) -> bool:
        bot = catalog.get_connectors().get(TEAMS_BOT_CONNECTOR)
        if bot is None:
            return False
        names = {bot.get("id", ""), bot.get("label", ""), *bot.get("aliases", [])}
        return bool(asked & {_lookup_normalize(name) for name in names if name})

    return await _read_scope_catalog(named)


async def _cowork_lookup_connector(session: Any, tc_input: dict) -> str:
    """Tool handler for `lookup_connector`.

    Pulls a connector spec, built-in or one of this scope's custom ones, by id (slug) or by
    natural-language query. The returned `form` blob is what the LLM
    should pass to `request_credentials` verbatim — methods, OAuth
    blocks, how_to markdown, and help_url all already filled in. We
    also stamp `_connector_id` onto the form so submissions land via
    the registry-aware save path (POST /v1/connectors/{id}/save).
    """
    connectors = await _scope_connectors()

    cid = (tc_input.get("id") or "").strip()
    query = (tc_input.get("query") or "").strip()

    if not cid and not query:
        return "lookup_connector: provide either `id` (a connector slug) or `query` (a natural-language name)."
    if await _names_the_listed_teams_bot(cid, query):
        return json.dumps({"id": None, "match": "none", "message": _TEAMS_BOT_INSTRUCTION})

    def _present(connector: dict, confidence: float, stage: str) -> str:
        if connector.get("id") == SHAREPOINT:
            # No form: there is nothing for request_credentials to render.
            return json.dumps({
                "id": connector.get("id"),
                "label": connector.get("label"),
                "description": connector.get("description"),
                "category": connector.get("category"),
                "confidence": confidence,
                "stage": stage,
                "next_step": _sharepoint_instruction(),
            })
        # Stamp `_connector_id` into the form blob so the LLM doesn't
        # have to remember to copy it across. The vault save endpoint
        # uses this to route through POST /v1/connectors/{id}/save
        # (which bypasses anton-core's built-in datasource registry).
        form_blob = dict(served_form(connector))
        form_blob["_connector_id"] = connector.get("id")
        # Also copy the connector's logo onto the form if the form
        # itself doesn't carry one — the picker already does this for
        # the in-app picker path; mirroring it here keeps the chat-
        # emitted form visually identical.
        if "logo" not in form_blob and connector.get("logo"):
            form_blob["logo"] = connector["logo"]
        if "logo_color" not in form_blob and connector.get("logo_color"):
            form_blob["logo_color"] = connector["logo_color"]
        return json.dumps({
            "id": connector.get("id"),
            "label": connector.get("label"),
            "description": connector.get("description"),
            "category": connector.get("category"),
            # How to use the service once connected: base URL, auth header,
            # endpoints. Saved with a custom connector when it was built.
            "usage_notes": connector.get("usage_notes"),
            "confidence": confidence,
            "stage": stage,
            "form": form_blob,
            "next_step": (
                "Pass this `form` blob to `request_credentials` verbatim "
                "(only tweak `selected_method` or `subtitle` if needed). "
                "It already includes `_connector_id`, methods[], OAuth "
                "blocks, how_to markdown, and help_url where applicable."
            ),
        })

    # Stage 0 — explicit id always wins.
    if cid:
        c = connectors.get(cid)
        if c:
            return _present(c, 1.0, "id")
        # Fall through to query-style lookup if the id didn't match.
        if not query:
            return json.dumps({
                "id": None,
                "match": "none",
                "message": (
                    f"No connector with id `{cid}`. Retry with a `query` "
                    f"(natural-language), or: {_no_match_hint()}"
                ),
                "available_ids": sorted(connectors),
            })
        # If both were given and id missed, treat the id as part of the query.
        query = f"{cid} {query}".strip()

    # Stage 1 — exact match (id or alias) on the query.
    nq = _lookup_normalize(query)
    for c in connectors.values():
        if _lookup_normalize(c.get("id", "")) == nq:
            return _present(c, 1.0, "exact-id")
        for alias in c.get("aliases", []):
            if _lookup_normalize(alias) == nq:
                return _present(c, 1.0, "exact-alias")

    # Stage 2 — token-overlap. Return up to 3 candidates with confidence.
    scored: list[tuple[float, dict]] = []
    for c in connectors.values():
        s = _lookup_score(query, c)
        if s > 0:
            scored.append((s, c))
    scored.sort(reverse=True, key=lambda x: x[0])

    if not scored:
        return json.dumps({
            "id": None,
            "match": "none",
            "message": (
                "No connector matched the query. If the user may have meant a "
                f"listed one, ask them to clarify. Otherwise: {_no_match_hint()}"
            ),
            "available_ids": sorted(connectors),
        })

    top_score, top_c = scored[0]
    runner_up = scored[1][0] if len(scored) > 1 else 0.0

    # Top is dominant — single confident pick.
    if runner_up == 0.0 or top_score >= runner_up * 2:
        return _present(top_c, 0.85, "scored-single")

    # Otherwise return the top three with normalized confidence so the
    # LLM can either (a) pick one based on chat context or (b) ask the
    # user to clarify. We do NOT inline `form` for the runners-up to
    # keep the response small — the LLM can re-call lookup_connector
    # with an `id` once it picks.
    candidates = [
        {
            "id": c.get("id"),
            "label": c.get("label"),
            "description": c.get("description"),
            "confidence": round(s / top_score, 3),
        }
        for s, c in scored[:3]
    ]
    return json.dumps({
        "match": "ambiguous",
        "candidates": candidates,
        "message": (
            "Multiple connectors matched. Either ask the user to clarify, "
            "or call `lookup_connector` again with the chosen `id` to fetch "
            "the full form spec."
        ),
    })


_LOOKUP_CONNECTOR_SCHEMA = {
    "type": "object",
    "properties": {
        "id": {
            "type": "string",
            "description": "Connector slug (e.g. 'gmail', 'postgres', 'slack'). Use this when you already know the canonical id; matches exactly. Returns the full form spec including methods[], OAuth, how_to, help_url, and a stamped `_connector_id`.",
        },
        "query": {
            "type": "string",
            "description": "Natural-language query (e.g. 'google mail', 'my postgres database', 'send slack messages'). Runs id-or-alias exact match, then token-overlap scoring, returning a single confident hit or up to 3 candidates with confidence scores.",
        },
    },
}


_LOOKUP_CONNECTOR_PROMPT = (
    "Use `lookup_connector` to fetch the canonical form spec for any "
    "service the user names. The returned `form` blob is the SAME "
    "spec the in-app Connector Picker uses — pass it to "
    "`request_credentials` verbatim. The registry already encodes "
    "OAuth flows, how_to markdown, help URLs, and method-picker UI "
    "for services like Gmail, so handcrafting from training-data "
    "memory will produce a strictly worse form. Always lookup first; "
    "only handcraft when the registry returns no match."
)


def build_cowork_lookup_connector_tool():
    from anton.core.tools.tool_defs import ToolDef
    return ToolDef(
        name="lookup_connector",
        description=(
            "Look up the canonical connector spec for a service by id or "
            "natural-language query. Returns the same form blob the "
            "in-app Connector Picker uses — pass it straight to "
            "`request_credentials`."
        ),
        input_schema=_LOOKUP_CONNECTOR_SCHEMA,
        handler=_cowork_lookup_connector,
        # Deferred (ENG-764): unlocked when the model recalls the guided
        # data-source connection skill. No `prompt` — the procedure lives in
        # the `connect-datasource` SKILL.md; duplicating it here would re-enter
        # the system prompt on every turn once the tool sticks after unlock.
        unlock_skill="connect-datasource",
    )


_DATA_REQUEST_NOTE = (
    "When the API has no plain GET route that returns data, usage_notes must "
    "say how to fetch a small sample of data (method, path, body shape, token "
    "flow), because the connection test passes only once data comes back."
)
_TEST_REQUEST_NOTE = (
    "Every handcrafted form needs a `test_request`: the request Cowork sends to "
    "check that the API returns data, written as data with `{{field}}` "
    "placeholders. Give it an optional `token` step (method, url, form or "
    "json_body, basic_auth, token_field) and a `data` step that sends `{{token}}` "
    "or a secret field and fetches a few rows. Placeholders go only in the path, "
    "query, header values and bodies, never in the host, so when each customer "
    "has their own host, ask the user for it first and write it into the url. "
    "APIs that need signed requests or client certificates can't be tested this way."
)
_BUILD_CUSTOM_CONNECTOR = (
    "No built-in or saved connector matches. Build a custom connector: ask the "
    "user how the system is reached (a REST or GraphQL API, a database, or file "
    "exports; reaching a website through the browser isn't available yet). Then "
    "handcraft the form with `engine` set to the new connector's id and a "
    "`connector` block (label, description, category, usage_notes), and pass it "
    "to `request_credentials`. Credentials go only through that form, never chat. "
    f"{_TEST_REQUEST_NOTE} {_DATA_REQUEST_NOTE} Once its connection test passes it is saved for reuse."
)
_NO_CUSTOM_CONNECTOR = (
    "No built-in or saved connector matches, and custom connectors can't be "
    "saved for reuse on this deployment. Tell the user so. A handcrafted form "
    "passed to `request_credentials` still saves this connection once its test "
    "passes, but it won't be listed with the connectors. Still give the form a "
    f"`connector` block with usage_notes. {_TEST_REQUEST_NOTE} {_DATA_REQUEST_NOTE}"
)


def _no_match_hint() -> str:
    """What lookup_connector tells the agent when nothing matches: build a
    custom connector where one can be kept (scope_is_one_persons), else that
    none can be."""
    scope = current_settings_scope() or LOCAL_SCOPE
    return _BUILD_CUSTOM_CONNECTOR if scope_is_one_persons(scope) else _NO_CUSTOM_CONNECTOR


async def _read_scope_catalog(read: Callable[[ConnectorSpecRegistry], T]) -> T:
    """Apply ``read`` to the connectors this turn's scope sees, off the event loop.

    With no bound scope where one is required (org mode, or trusted identity
    headers), ``read`` gets the built-ins only: LOCAL_SCOPE there is the
    operator's view, not the caller's.
    """
    scope = current_settings_scope()
    if scope is None:
        if tenant_scope_required():
            logger.warning("connectors: no tenant scope is bound; custom connectors skipped")
            return read(registry)
        scope = LOCAL_SCOPE
    return await run_db(lambda session: read(ConnectorCatalog(session)), scope=scope)


async def _scope_connectors() -> dict[str, dict]:
    """Return built-in and custom connector specs visible to this turn's scope,
    as raw specs keyed by connector id. Microsoft Teams (Bot) is never among them:
    it holds no data, and only the person connects it, in Connect Apps and Data."""
    return await _read_scope_catalog(lambda catalog: {
        cid: c for cid, c in catalog.get_connectors().items() if cid != TEAMS_BOT_CONNECTOR
    })


async def scope_usage_notes(engines: Iterable[str]) -> dict[str, str]:
    """Return engine -> agent-facing usage notes for those of ``engines``
    that declare some, custom connectors included, in this turn's scope."""
    wanted = list(engines)
    return await _read_scope_catalog(lambda catalog: catalog.usage_notes_for(wanted))


# Request Credentials Tool
# After the lookup_connector tool surfaces the canonical form spec, the agent calls
# `request_credentials` to render the form for the user.

def _extends_refusal(engine: str, name: str) -> str | None:
    """Why a later step can't add fields to connection ``engine``/``name``, or
    None when it can: this turn's vault must hold it, and the asker must be
    able to change it (ConnectionsService.can_change), as submit_form checks.
    A connection someone shares with the asker reads like their own, so
    without the second check the form would render and its submission answer
    403.

    None when there is no tenant scope to read the vault with, so the form
    still renders and submit_form makes the same checks.
    """
    scope = current_settings_scope()
    try:
        vault = vault_for_scope(scope)
    except MissingTenantScopeError:
        logger.warning("request_credentials: no tenant scope to check extends_connection against")
        return None
    if vault.read_record(engine, name) is None:
        return (
            f"request_credentials: there is no {engine} connection named "
            f"{name!r} to extend. Use the name the first save reported."
        )
    if not ConnectionsService(scope).can_change(engine, name):
        return (
            f"request_credentials: the {engine} connection {name!r} is shared with the "
            "user and can't be changed here, so no step can add fields to it."
        )
    return None


def _ensure_form_id(spec: dict) -> dict:
    """Normalize a form spec — generate a form_id if missing, fall back
    to a default title. Mutates a copy and returns it.
    """
    out = dict(spec)
    if not out.get("form_id"):
        out["form_id"] = "fm_" + uuid.uuid4().hex[:10]
    if not out.get("title"):
        out["title"] = "Connect"
    has_methods = isinstance(out.get("methods"), list) and out.get("methods")
    if not has_methods and (
        "fields" not in out or not isinstance(out.get("fields"), list)
    ):
        out["fields"] = []
    return out


def _scrub_secret_values(spec: dict) -> dict:
    """Strip pre-filled `value`s from secret fields before the spec is
    serialized into the chat-visible ```data-vault-form``` block.

    `value` legitimately preserves non-secret inputs across re-renders, but a
    password value in the spec would persist a plaintext credential in chat
    history — guarantee in code what the prompt asks for in prose.
    """

    def scrub_fields(fields):
        out = []
        for f in fields:
            if isinstance(f, dict) and f.get("type") == "password" and "value" in f:
                f = {k: v for k, v in f.items() if k != "value"}
            out.append(f)
        return out

    out = dict(spec)
    if isinstance(out.get("fields"), list):
        out["fields"] = scrub_fields(out["fields"])
    if isinstance(out.get("methods"), list):
        methods = []
        for m in out["methods"]:
            if isinstance(m, dict) and isinstance(m.get("fields"), list):
                m = {**m, "fields": scrub_fields(m["fields"])}
            methods.append(m)
        out["methods"] = methods
    return out


async def _cowork_request_credentials(session: Any, tc_input: dict) -> str:
    """Tool handler for `request_credentials`.

    The LLM hands us a form spec; we wrap it in a `data-vault-form`
    markdown block (the renderer's MarkdownCode picks this up and
    publishes the spec into the per-conversation form store, which
    the right-rail DataVaultFormPanel mounts). The returned string
    instructs the LLM to relay the block verbatim.
    """
    spec = tc_input.get("spec") if isinstance(tc_input.get("spec"), dict) else tc_input
    if not isinstance(spec, dict):
        return "request_credentials: invalid spec — must be a JSON object with `title` and `fields`"

    connector_id = spec.get("_connector_id") or spec.get("engine")
    if not connector_id:
        return (
            "request_credentials: invalid spec — set `engine` to the service's "
            "connector id (e.g. 'linkedin'), or copy `_connector_id` from lookup_connector."
        )
    try:
        validate_engine_id(connector_id)
    except InvalidConnectorIdError as e:
        return f"request_credentials: {e}"
    if connector_id == SHAREPOINT:
        return f"request_credentials: {_sharepoint_instruction()}"
    if connector_id == TEAMS_BOT_CONNECTOR:
        return f"request_credentials: {_TEAMS_BOT_INSTRUCTION}"
    known = (await _scope_connectors()).get(connector_id)
    extends_name = spec.get("extends_connection")
    custom = bool(known and known.get("custom"))
    stored_test_request = has_test_requests(known.get("form") or {}) if custom else None
    handcrafted = handcrafted_form_allowed(
        known=known is not None, custom=custom, extends=extends_name is not None,
        stored_test_request=stored_test_request,
    )
    if spec.get("_connector_id") and stored_test_request is False and not tenant_scope_required():
        return f"request_credentials: {NEEDS_REBUILD_FOR_AGENT.format(connector_id=connector_id)}"
    if not spec.get("_connector_id") and not handcrafted:
        return (
            f"request_credentials: {connector_id!r} is already a connector. Call "
            f"lookup_connector with id {connector_id!r} and pass its form, with "
            "`_connector_id`, instead of a handcrafted spec."
        )

    spec = dict(spec)
    if spec.get("_connector_id") and known is None:
        # A stamped form saves an OAuth step through direct save, which only
        # takes known connectors; an unknown id must route by `engine`.
        spec["engine"] = spec.pop("_connector_id")
    spec.pop("extends_connection", None)
    if extends_name is not None:
        if not isinstance(extends_name, str) or not extends_name.strip():
            return "request_credentials: `extends_connection` must be the saved connection's name."
        if known is not None and spec.get("_connector_id"):
            return (
                "request_credentials: `extends_connection` applies only to handcrafted "
                "forms; a built-in connector's form saves its connection in one step."
            )
        refusal = _extends_refusal(connector_id, extends_name.strip())
        if refusal is not None:
            return refusal
        # The renderer submits `_existing_name` as the record name; the server
        # reads `_extends_connection` to merge instead of creating a sibling.
        spec["_extends_connection"] = extends_name.strip()
        spec["_existing_name"] = extends_name.strip()

    spec = _scrub_secret_values(_ensure_form_id(spec))
    if handcrafted:
        # Checked before the form renders, so the user never fills in a form
        # the server would refuse.
        try:
            check_handcrafted_form(spec)
        except UnstorableFormError as e:
            return f"request_credentials: {e}"
    block = "```data-vault-form\n" + json.dumps(spec, indent=2) + "\n```"
    return (
        "Form ready. Include the following markdown block VERBATIM in your "
        "next message so it renders for the user in the side panel — do not "
        "summarize or paraphrase the JSON.\n\n"
        "FORMATTING (critical): the opening ``` and the closing ``` must "
        "each be on their own line, with a blank line BEFORE the opening "
        "fence and AFTER the closing fence. Do not concatenate the fence "
        "onto the end of a sentence — markdown parsers won't recognise it "
        "as a code block if it isn't at the start of a line.\n\n"
        "After the user submits, the server tests the connection, and the "
        "credentials are saved once it passes (on a custom connector, once the "
        "user confirms its result) — your job is done. Do not call any "
        "tool to retrieve the submitted values, and do not re-emit the form "
        "unless the user asks for a new one.\n\n"
        f"{block}"
    )


_TEST_STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "method": {"type": "string", "enum": ["GET", "POST"]},
        "url": {"type": "string", "description": "https URL; {{field}} placeholders only in the path and query."},
        "headers": {"type": "object", "description": "Header values may use {{field}} or {{token}}."},
        "basic_auth": {"type": "array", "items": {"type": "string"}, "description": "Two placeholders: user, then password."},
        "form": {"type": "object", "description": "Form-encoded body."},
        "json_body": {"description": "JSON body; placeholders in its string values."},
        "token_field": {"type": "string", "description": "Token step only: the JSON key that holds the token."},
    },
    "required": ["method", "url"],
}
_TEST_REQUEST_SCHEMA = {
    "type": "object",
    "description": "REQUIRED on a handcrafted form (on each method of a multi-method form). " + _TEST_REQUEST_NOTE,
    "properties": {"token": _TEST_STEP_SCHEMA, "data": _TEST_STEP_SCHEMA},
    "required": ["data"],
}

_REQUEST_CREDENTIALS_SCHEMA = {
    "type": "object",
    "properties": {
        "form_id": {
            "type": "string",
            "description": "Stable form identifier. Reuse the same id when re-asking the same form so the user's typed values persist.",
        },
        "engine": {
            "type": "string",
            "description": "REQUIRED. Connector slug (e.g. 'postgres', 'gmail'): 2-64 lowercase letters, digits and underscores, starting with a letter, no hyphens. Unknown engines are saved as 'custom' connections under this id.",
        },
        "extends_connection": {
            "type": "string",
            "description": "Name of a connection saved earlier in this flow (the slug from 'Saved as `...`'). Set it on a follow-up step of a multi-step connect, e.g. tokens after an OAuth grant, so the new fields are added to that connection instead of creating a second one.",
        },
        "connector": {
            "type": "object",
            "description": "On every handcrafted form. Its usage_notes guide the connection test, and where lookup_connector says a custom connector can be saved, it is how the connector is listed for reuse once that test passes.",
            "properties": {
                "label": {"type": "string", "description": "Display name (e.g. 'Acme Planner')."},
                "description": {"type": "string", "description": "One line on what it connects to."},
                "category": {"type": "string", "description": "Picker category (e.g. 'database', 'crm', 'developer')."},
                "usage_notes": {"type": "string", "description": f"Short notes for using it later: base URL, auth header, key endpoints, quirks. {_DATA_REQUEST_NOTE} Never credential values."},
            },
        },
        "test_request": _TEST_REQUEST_SCHEMA,
        "_connector_id": {
            "type": "string",
            "description": "Slug of the canonical spec returned by `lookup_connector`. ALWAYS copy it over when the spec came from lookup (routes submissions to the registry-aware save endpoint); omit for handcrafted specs.",
        },
        "title": {"type": "string", "description": "Short headline (e.g. 'Connect to Postgres')."},
        "subtitle": {"type": "string"},
        "how_to": {
            "type": "string",
            "description": "Markdown setup walkthrough, shown behind a 'How to?' link (single-method forms; multi-method forms use per-method `how_to`).",
        },
        "help_url": {"type": "string", "description": "External help URL fallback when no `how_to` is given."},
        "logo": {
            "type": "string",
            "description": "Icon name: database|globe|cube|doc|code|image|folder|brain|sparkle|wifi|key|link|mindsdb. No URLs. Default 'database'.",
        },
        "logo_color": {"type": "string", "description": "CSS color for the icon."},
        "form_warning": {"type": "string", "description": "Amber banner above the fields."},
        "form_error": {"type": "string", "description": "Red banner above the fields (previous attempt failed)."},
        "fields": {
            "type": "array",
            "description": "Input fields, rendered in order (single-method form). Prefer `methods` when the service has several auth options.",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Field id (env-var-like)."},
                    "label": {"type": "string"},
                    "type": {
                        "type": "string",
                        "enum": ["text", "password", "url", "select", "textarea", "boolean"],
                    },
                    "required": {"type": "boolean"},
                    "secret": {
                        "type": "boolean",
                        "description": "True for any credential (password, API key, token, secret). It is masked wherever the connection is shown.",
                    },
                    "placeholder": {"type": "string"},
                    "default": {},
                    "value": {"description": "Pre-fill on re-render. NEVER for secrets — password values are scrubbed server-side."},
                    "options": {
                        "type": "array",
                        "description": "For type=select: [{value, label}].",
                        "items": {"type": "object"},
                    },
                    "error": {"type": "string", "description": "Red per-field text — set on a retry to flag the failing field."},
                    "warning": {"type": "string"},
                    "help": {"type": "string"},
                    "skipable": {"type": "boolean", "description": "Default true; false only for absolute requirements."},
                },
                "required": ["name", "label", "type"],
            },
        },
        "methods": {
            "type": "array",
            "description": (
                "Use INSTEAD of `fields` when the engine supports multiple auth methods "
                "(e.g. Gmail: OAuth / App Password / Service Account). The user picks a "
                "method, then fills only that method's fields. Mark the easiest one "
                "`recommended: true`."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "Stable method id (e.g. 'oauth', 'app-password'); drives the auth probe and is saved as `_method`."},
                    "label": {"type": "string"},
                    "description": {"type": "string", "description": "1-2 sentences for the picker card."},
                    "recommended": {"type": "boolean"},
                    "how_to": {"type": "string", "description": "Markdown walkthrough for THIS method."},
                    "help_url": {"type": "string"},
                    "submit_action": {
                        "type": "string",
                        "enum": ["oauth_launch"],
                        "description": "Set for OAuth methods — Submit runs a local PKCE browser flow and saves the refresh_token to the vault. Pair with `oauth`.",
                    },
                    "oauth": {
                        "type": "object",
                        "description": "Required when submit_action=oauth_launch.",
                        "properties": {
                            "auth_url": {"type": "string"},
                            "token_url": {"type": "string"},
                            "scopes": {"type": "array", "items": {"type": "string"}},
                            "extra_auth_params": {
                                "type": "object",
                                "description": "Extra auth-URL query params (e.g. {access_type: 'offline', prompt: 'consent'} for Google).",
                                "additionalProperties": {"type": "string"},
                            },
                        },
                        "required": ["auth_url", "token_url", "scopes"],
                    },
                    "fields": {
                        "type": "array",
                        "description": "Same shape as top-level `fields` items. Often just client_id/client_secret for OAuth; may be empty when the connector ships a hosted client.",
                        "items": {"type": "object"},
                    },
                    "actions": {"type": "array", "items": {"type": "object"}},
                    "test_request": _TEST_REQUEST_SCHEMA,
                },
                "required": ["id", "label", "fields"],
            },
        },
        "selected_method": {
            "type": "string",
            "description": "Pre-pick a method id from `methods[]` (skips the picker). Set only when the user clearly signalled a preference.",
        },
        "actions": {
            "type": "array",
            "description": "Optional custom buttons; defaults to Submit + Cancel.",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "label": {"type": "string"},
                    "kind": {"type": "string", "enum": ["primary", "skip", "cancel"]},
                    "field": {"type": "string", "description": "Only for kind='skip'."},
                },
                "required": ["id", "label"],
            },
        },
    },
    "required": ["engine", "title"],
}


_REQUEST_CREDENTIALS_PROMPT = (
    "DATA VAULT WORKFLOW — when the user asks to connect to a service or database:\n"
    "1. Call `lookup_connector` FIRST with the user's wording. When it returns a "
    "`form` spec, pass it to `request_credentials` VERBATIM (tweak only "
    "`selected_method` or `subtitle`), and copy `_connector_id` onto the spec. "
    "Registry specs already carry `methods[]`, OAuth blocks, `how_to`, and "
    "`help_url` — never strip or paraphrase them.\n"
    "2. Handcraft a spec ONLY when the registry has no match, using your own "
    "knowledge of the service's auth shape (host/port/user/password, API key, or "
    "OAuth). For engines with several auth options emit `methods[]` instead of "
    "`fields[]` and mark the simplest `recommended: true`; pre-set "
    "`selected_method` if the user already signalled a preference.\n"
    "3. Include the markdown block the tool returns VERBATIM in your next message "
    "(blank lines around the fence) so the form renders in the side panel.\n"
    "4. Your job is done — the server tests the connection and saves credentials "
    "on submit. Do NOT call `request_credentials` again unless the user asks to "
    "connect a different service or explicitly requests a new form.\n"
    "STRICT: field VALUES never appear in chat — don't echo them, don't include "
    "them in any form spec, don't paraphrase them. The chat-emitted form must "
    "FEEL identical to the in-app Connector Picker; the registry lookup is what "
    "guarantees that parity."
)


def build_cowork_request_credentials_tool():
    from anton.core.tools.tool_defs import ToolDef
    return ToolDef(
        name="request_credentials",
        description=(
            "Request credentials / configuration from the user via an interactive "
            "form rendered in the side panel. Returns a markdown block you must "
            "include verbatim in your next assistant message so the form appears."
        ),
        input_schema=_REQUEST_CREDENTIALS_SCHEMA,
        handler=_cowork_request_credentials,
        # `connect-datasource` SKILL.md (see lookup_connector above).
        unlock_skill="connect-datasource",
    )


# Label Connection Tool
# Lets the agent persist a human role label ("Support", "Personal") onto a saved
# connection — the learn-and-persist half of multi-account identity. The label
# shows up next to the connection (here and in Connected Data Sources) so the
# right account can be selected later; it does not change the connection's
# identity/slug or its secrets.

_LABEL_CONNECTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "engine": {"type": "string", "description": "The connection's engine, e.g. 'gmail'."},
        "name": {
            "type": "string",
            "description": "The connection's name/slug exactly as shown in Connected Data Sources.",
        },
        "label": {
            "type": "string",
            "description": "Human role label to assign, e.g. 'Support' or 'Personal'.",
        },
    },
    "required": ["engine", "name", "label"],
}

async def _cowork_label_connection(session: Any, tc_input: dict) -> str:
    """Tool handler for `label_connection` — persist a human label on a saved
    connection (learn-and-persist)."""
    engine = str(tc_input.get("engine", "")).strip()
    name = str(tc_input.get("name", "")).strip()
    label = str(tc_input.get("label", "")).strip()
    if not engine or not name or not label:
        return "label_connection: `engine`, `name`, and `label` are all required."
    from cowork.services.connectors.layered_vault import SharedConnectionError

    try:
        from cowork.common.settings.user_settings import current_settings_scope
        from cowork.services.connectors.persist import set_connection_label, turn_vault_for_scope

        # The turn's own vault: the label lands on the asker's connection, an
        # unbound turn on a partitioned deployment is refused, and a turn with
        # no person changes no connection already saved.
        scope = current_settings_scope()
        stored = set_connection_label(
            engine, name, label, vault=turn_vault_for_scope(scope), scope=scope
        )
    except SharedConnectionError as exc:
        # A connection the asker can't change, such as one shared with them.
        return f"label_connection: {exc}"
    except Exception as exc:
        logger.exception("Cowork label_connection failed")
        return f"label_connection: could not set label ({exc})"
    if stored is None:
        return f"label_connection: no connection `{engine}/{name}` found."
    if stored != label:
        return f"Labeled `{engine}/{name}` as “{stored}” (“{label}” was already taken by another connection)."
    return f"Labeled `{engine}/{name}` as “{stored}”."


def build_cowork_label_connection_tool():
    from anton.core.tools.tool_defs import ToolDef
    return ToolDef(
        name="label_connection",
        description=(
            "Assign a human role label (e.g. 'Support', 'Personal') to a saved "
            "connection so it can be identified and selected later. Use after the "
            "user clarifies which account is which — never guess."
        ),
        input_schema=_LABEL_CONNECTION_SCHEMA,
        handler=_cowork_label_connection,
        # `connect-datasource` SKILL.md (see lookup_connector above).
        unlock_skill="connect-datasource",
    )


#########################
# Connect Datasource Tool
#########################


async def _cowork_connect_datasource(session: Any, tc_input: dict) -> str:
    """Tool handler for `connect_new_datasource`: anton's own
    (anton.tools.handle_connect_datasource), matched only against the
    connections the asker can change.

    anton's handler updates the saved connection whose identity fields match
    the new one's. The turn's vault also lists connections the asker can't
    change, so it runs against that vault's ConnectingDataVault, where those
    match nothing and a new connection is saved as the asker's own. A turn
    with connections turned off reads a FilteredDataVault over it, whose
    connecting view lists them by label alone, so a paste never matches or
    relabels one.

    With a key file, a field named SEALED_FIELD is refused by name before
    anton's handler runs, as the sealed vault refuses it, even for a value
    anton would drop or an engine whose fields lack it, so the model hears one
    rule. A save the sealed vault refuses as too large (RecordTooLargeError)
    answers with its reason. anton has written an engine it doesn't know to
    ~/.anton/datasources.md by then, with the same field names any connect
    with them writes, and a retry with a smaller value keeps them, so anton
    drops none.

    On the desktop, an engine anton doesn't know is refused first while
    ~/.anton/datasources.md is a file that isn't the user's own
    (refuse_rewriting_another_accounts_datasources): anton would read that
    file and write it back as the user's. That check reads ~/.anton, and the
    process's first check that needs the account directory reads it too,
    which on macOS runs dscl, so it runs in a worker thread, off the event
    loop.
    """
    from anton.tools import handle_connect_datasource

    from cowork.common.encryption import sealing_keys
    from cowork.harnesses.anton_harness.settings import refuse_rewriting_another_accounts_datasources
    from cowork.services.connectors.layered_vault import FilteredDataVault, LayeredDataVault
    from cowork.services.connectors.sealed_vault import SEALED_FIELD, RecordTooLargeError, ReservedFieldError

    refused = await asyncio.to_thread(refuse_rewriting_another_accounts_datasources, str(tc_input.get("engine", "")))
    if refused is not None:
        return refused

    known_variables = tc_input.get("known_variables")
    if sealing_keys() is not None and isinstance(known_variables, dict) and SEALED_FIELD in known_variables:
        # anton's handler writes an engine it doesn't know to ~/.anton/datasources.md, this field
        # among its fields, before the sealed vault refuses the save. The model's retry with the
        # field renamed would then find that engine, and anton would drop the renamed field without
        # a word. anton names the connection only when it saves, so the refusal names the engine.
        return str(ReservedFieldError(connection=str(tc_input.get("engine", ""))))

    vault = session._data_vault
    # anton's handler reads the vault off the session, and a session runs its
    # tool calls one at a time, so the swap holds for this call alone.
    if isinstance(vault, (LayeredDataVault, FilteredDataVault)):
        session._data_vault = vault.for_connecting()
    try:
        return await handle_connect_datasource(session, tc_input)
    except RecordTooLargeError as exc:
        # A refusal of the person's input, as the pre-check's is: the reason names the connection
        # and the sizes, never a value, and nothing is logged.
        return str(exc)
    finally:
        session._data_vault = vault


def build_cowork_connect_datasource_tool():
    """anton's console-less connect_new_datasource, the one its ChatSession
    swaps in where there is no console, as cowork's turns have none, with
    _cowork_connect_datasource as its handler."""
    import dataclasses

    from anton.tools import CONNECT_DATASOURCE_TOOL_NO_CONSOLE

    return dataclasses.replace(CONNECT_DATASOURCE_TOOL_NO_CONSOLE, handler=_cowork_connect_datasource)


##################
# Skill Draft Tool
##################

# Anton has no native skill-write tool; before this, the skill-creator flow was
# prompt-only, so editing an existing skill let the agent hunt down and mutate
# the live store in place. This tool gives anton a structured draft-claim:
# it stages the skill under `.anton/skill_drafts/` (surfaced as a
# card, never auto-saved) and, when a skill of that name is already saved,
# pre-seeds the folder with its stored contents so an edit starts from — and
# Save upserts back — the saved version.


async def _cowork_create_skill_draft(session: Any, tc_input: dict) -> str:
    """Tool handler for `create_skill_draft` — claim (and seed) a draft folder."""
    from cowork.services.task_objects import stage_skill_draft

    workspace = getattr(session, "_workspace", None)
    base = getattr(workspace, "base", None)
    if base is None:
        return json.dumps({"error": "Skill-draft tools are unavailable: no workspace for this run."})
    drafts_root = Path(base) / ".anton" / "skill_drafts"
    return json.dumps(stage_skill_draft(drafts_root, tc_input.get("name")))


def build_cowork_create_skill_draft_tool():
    from anton.core.tools.tool_defs import ToolDef

    from cowork.services.task_objects import (
        CREATE_SKILL_DRAFT_DESCRIPTION,
        CREATE_SKILL_DRAFT_SCHEMA,
    )

    return ToolDef(
        name="create_skill_draft",
        description=CREATE_SKILL_DRAFT_DESCRIPTION,
        input_schema=CREATE_SKILL_DRAFT_SCHEMA,
        handler=_cowork_create_skill_draft,
    )


####################
# History Recall Tool
####################

# The summary that replaces older turns drops detail by design (ENG-664). This
# tool is the backstop: it searches the raw turns the summary covers, so a fact
# the summary flattened is still reachable without replaying the whole history
# (ENG-735). Registered only once a summary exists — see AntonHarness.

_RECALL_HISTORY_SCHEMA = {
    "type": "object",
    "properties": {
        "query": {
            "type": "string",
            "description": (
                "Words to look for in the earlier turns — the wording of the "
                "detail you need (names, paths, values, topic), not a question. "
                "Matching is on the START of each word, so drop endings and "
                "keep the stem: “passwo” finds “password(s)”, and the same "
                "applies to inflected endings in any other language. Keep "
                "every term at least 4 characters, and prefer 2-4 distinctive "
                "words over a sentence."
            ),
        },
        "limit": {
            "type": "integer",
            "description": "How many matching turns to return (default 3, max 10).",
        },
    },
    "required": ["query"],
}

_RECALL_HISTORY_PROMPT = (
    "The earlier part of this conversation is replaced by a compacted summary, "
    "and the raw turns behind it are archived. When you need a detail the "
    "summary dropped — an exact value, a path, a name, what was decided and "
    "why — call `recall_history` instead of guessing or asking the user to "
    "repeat something they already said."
)

_RECALL_HISTORY_LIMIT_DEFAULT = 3
_RECALL_HISTORY_LIMIT_MAX = 10


async def _cowork_recall_history(load_archive, tc_input: dict) -> str:
    """Tool handler for `recall_history` — search the archived earlier turns.

    `load_archive` is awaited for the archive as plain message dicts, so the
    handler stays a presentation layer: it never touches the DB, and the
    hosted path can supply the same archive off the shared mount instead.
    """
    from cowork.services.history_recall import format_turns, search_turns

    query = str(tc_input.get("query") or "").strip()
    if not query:
        return "recall_history: `query` is required."
    try:
        limit = int(tc_input.get("limit") or _RECALL_HISTORY_LIMIT_DEFAULT)
    except (TypeError, ValueError):
        limit = _RECALL_HISTORY_LIMIT_DEFAULT
    limit = max(1, min(limit, _RECALL_HISTORY_LIMIT_MAX))

    try:
        messages = await load_archive()
    except Exception as exc:
        logger.exception("Cowork recall_history failed")
        return f"recall_history: could not read the archive ({type(exc).__name__})."

    if not messages:
        return (
            "recall_history: nothing is archived for this conversation — every "
            "turn so far is already in your context."
        )

    turns = search_turns(messages, query, limit=limit)
    if not turns:
        return (
            f"recall_history: no earlier turn matches “{query}”. Try once more "
            "with fewer, more distinctive words, cut to their stems (matching "
            "is on word beginnings, minimum 4 characters) — then move on. Do "
            "not repeat this query."
        )
    return format_turns(turns)


_RECALL_HISTORY_DESCRIPTION = (
    "Search the earlier turns of THIS conversation that were compacted "
    "into the summary you were given. Use it when you need a specific "
    "detail the summary dropped (an exact value, path, name, or what "
    "was decided and why). Returns the matching turns verbatim, best "
    "match first, truncated to fit. The archive is searched literally, "
    "by word beginnings — it finds word forms, not synonyms, so query "
    "with words that would actually appear in the turn. One call is "
    "normally enough; if nothing matches, rephrase once, then move on. "
    "Not for searching files or data in the workspace: use the scratchpad."
)


def remote_recall_history_spec(*, timeout_s: int = 30) -> dict:
    """`recall_history` as a remote turn's ``host_tools`` entry, worded as on the desktop."""
    return {
        "name": "recall_history",
        "description": _RECALL_HISTORY_DESCRIPTION,
        "input_schema": _RECALL_HISTORY_SCHEMA,
        "prompt": _RECALL_HISTORY_PROMPT,
        "timeout_s": timeout_s,
    }


def build_cowork_recall_history_tool(load_archive):
    """`load_archive` is an async callable, awaited per tool call for the
    archived messages."""
    from anton.core.tools.tool_defs import ToolDef

    async def handler(_session, tc_input: dict) -> str:
        return await _cowork_recall_history(load_archive, tc_input)

    return ToolDef(
        name="recall_history",
        description=_RECALL_HISTORY_DESCRIPTION,
        input_schema=_RECALL_HISTORY_SCHEMA,
        handler=handler,
        prompt=_RECALL_HISTORY_PROMPT,
    )

