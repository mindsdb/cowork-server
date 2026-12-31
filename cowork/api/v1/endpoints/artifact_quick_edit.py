"""POST /api/v1/artifacts/workspace/{project_ref}/{artifact_id}/quick-edits (ENG-4227).

The artifact viewer's chat bar sends a change here. Jev routes it (anton's
``route_request``): a change that needs only the artifact's own files runs
anton's artifact editor right here, with no chat turn, checks the open
preview, and saves ONE new draft revision; a greeting or a question the
artifact itself answers, when the installed anton can reply, is answered
right here by a quick LLM (``done`` with status ``reply``), with no change,
no revision and no chat turn; anything else is handed back to the app
(``done`` with status ``agent``), which sends the message to the artifact's
chat as a normal turn.

The response is ``text/event-stream``:

* ``route``         ``{"route": "edit"|"agent"|"reply", "confidence": float, "ms": int, "reason": str}``;
  ``reply`` only when the app asks for it (``allowReply``) and the installed
  anton's router takes ``allow_reply`` and it has ``answer_request``;
  with no decisions model for the caller's provider, at once
  ``{"route": "agent", "confidence": 1, "ms": 0, "reason": "no_decisions_model"}``
  and neither Jev nor the editor runs; likewise ``"reason": "document_not_editable"``
  for a document the editor can't change (a PDF, or an OOXML package on an
  anton without ``OOXML_EDITS``)
* ``progress``      ``{"stage": str}``
* ``check_request`` ``{"check_id": "acheck:<hex>", "artifact_slug": str, "timeout_s": int}``,
  answered with the existing ``POST /api/v1/artifacts/checks/{check_id}``
  (same broker as a turn's checks, authorized against this request's owner)
* ``done``          ``{"status", "summary", "revisionId", "previousRevisionId", "changed", "check",
  "editId", "undoable", "ms"}``; status ``reply`` carries the answer as its
  ``summary``, and a reply that comes back empty or fails ends ``agent``
* ``error``         ``{"message": str}``

``anchor`` (ENG-6072), optional, scopes the change to a moment or a range of
a video: the comment selector's time anchor as an object,
``{"kind": "time", "start": 12.4, "end": 15.0}`` (``end`` left out for one
moment; ``start >= 0``, ``end > start``); anything else is a 422. The request
then reaches anton as ``"At 0:12–0:15 (scene: Features)\n<message>"``, the
scenes named from the video's ``<name>.video.json`` when it has one, and the
anchor and those scenes ride along as ``anchor=`` where anton's router and
editor take it. The scope line and the message together keep the message's
4,000-character cap. ``done`` then also carries ``scope``: ``{"anchor",
"scenes", "line", "message"}``, ``message`` being the scoped text the app
sends to the chat when the status is ``agent``. A video primary (``.mp4``,
``.webm``) is never edited here: it has no text source to journal, so the
route answers ``agent`` at once with ``"reason": "video_not_editable"``.

``images`` (at most 4 PNG, JPEG, GIF or WebP images of up to 5 MB, base64)
go to the editor's model beside the request and are never stored; the router
reads the text alone. Anything else there is a 422 before the stream starts.

Documents (ENG-4687): a Word, Excel or PowerPoint primary is edited like a
page when the installed anton has ``OOXML_EDITS``, and its edit lands as ONE
revision the same way. There is no page to check in the viewer, so no
``check_request`` is sent: anton's own checks for the kind (that the package
still opens) are the check.

``POST .../quick-edits/{edit_id}/undo`` puts back every file an applied
edit changed and removes those it created, all or nothing
(``services/artifact_quick_edits.py``); the tracked source's restore is
journalled as a revision.

Everything that can refuse the request does so before the stream starts, as
an ordinary HTTP error: 403 (permissions, owner), 501 (quick edits off or the
installed anton has no quick editor), 409 (a quick edit is already running on
the artifact, an agent repair still gates it, or ``expectedRevisionId`` is
stale, in the PUT draft route's shape), 404/422 as the neighbouring routes.

The editor works on the artifact folder on the event loop, as anton's editor
does inside an in-process turn; anton's workspace writes all-or-nothing and
never follows a link. This route's own file store work (the revision journal,
the file list the router reads) goes through ``run_efs``. A client that goes
away cancels the edit, and anton's editor restores every file it touched.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

from anton.core.artifacts.internal_files import PRESENTATION_PROGRAM_FILENAME
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from cowork.api.v1.endpoints import artifact_workspace
from cowork.api.v1.endpoints.artifact_workspace import ArtifactIdDep, ScopeDep, _not_found_detail, _owner_workspace
from cowork.api.v1.permissions import AuthenticatedInOrgMode, WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import TenantScope
from cowork.db.units import run_db, run_efs, run_to_completion
from cowork.harnesses.anton_harness.preview_checker import ask_preview
from cowork.page_checker import page_checker_kwargs
from cowork.preview_policy import preview_policy_kwargs
from cowork.principal import caller_bearer
from cowork.services import artifact_quick_edits
from cowork.services import artifact_video
from cowork.services.artifact_metadata import ArtifactMetadata
from cowork.services import quick_edit as quick_edit_service
from cowork.services import artifact_bundle
from cowork.services.artifact_revisions import (
    RepairAlreadyPending,
    RevisionConflict,
    RevisionValidationError,
    begin_quick_edit,
    is_document,
    list_revisions,
    record_quick_edit,
)
from cowork.services.comment_images import MAX_REQUEST_IMAGES, ImageRefused, decode_request_image
from cowork.services.product_permissions import require_product_permission
from cowork.services.quick_edit import AntonQuickEdit, QuickEditBackend
from cowork.streaming.preview_checks import PreviewCheckBroker, preview_checks
from cowork.streaming.sse import sse_frame
from cowork.streaming.turn_index import TurnOwner

logger = logging.getLogger(__name__)

router = APIRouter(dependencies=[Depends(require(AuthenticatedInOrgMode))])

_SSE_HEADERS = {
    "Cache-Control": "no-store",
    "X-Accel-Buffering": "no",
}

#: The whole edit, router to final check. Past it the edit is cancelled, which
#: restores its files, and the app hears "failed".
EDIT_TIMEOUT_S = 240.0
#: How often the stream looks for a client that went away while nothing is
#: being sent, and how often it sends a comment to keep proxies from closing it.
_DISCONNECT_POLL_S = 1.0
_KEEPALIVE_S = 15.0
#: The router reads the artifact's file names; more than this tells it nothing
#: more about whether a change is a quick one.
_MAX_ROUTER_FILES = 200
_MAX_FINDINGS = 20
_MAX_FINDING_TEXT = 1000
_MAX_STAGE = 40
#: What the app is told when the edit could not run; the reason is logged.
_ERROR_MESSAGE = "Couldn't run the quick edit. Try again, or ask the agent."
_TIMEOUT_SUMMARY = "The edit took too long, so nothing was changed."
#: A quick reply past this goes to the agent instead: anton's own limit when
#: its answer_request takes ``timeout_s``, and ours a little later.
REPLY_TIMEOUT_S = 30.0
_REPLY_GRACE_S = 5.0

#: The route event's reason when no decisions model serves the caller.
NO_DECISIONS_REASON = quick_edit_service.NO_DECISIONS_REASON
#: The route event's reason when the decisions model is Jev on MindsHub and the org has ZDR on.
ZDR_ON_REASON = quick_edit_service.ZDR_ON_REASON
#: The route event's reason for a document the editor can't change itself.
DOCUMENT_NOT_EDITABLE_REASON = "document_not_editable"
#: The route event's reason for a video, which only the agent re-renders.
VIDEO_NOT_EDITABLE_REASON = "video_not_editable"
#: The bar's message cap: what the person typed (or the client wrote, as for
#: an inserted clip). The scope line the server puts before it is bounded on
#: its own (artifact_video.MAX_SCOPE_LINE), so neither is ever cut or refused
#: for the other.
MAX_MESSAGE_CHARS = 4000
#: A scoped message: the scope line, a newline, then the message.
MAX_SCOPED_MESSAGE_CHARS = MAX_MESSAGE_CHARS + 1 + artifact_video.MAX_SCOPE_LINE

QUICK_EDIT_STATUSES = frozenset({"applied", "escalate", "failed", "noop"})


class _HistoryEntry(BaseModel):
    role: Literal["user", "assistant"]
    # A scoped message (``done.scope.message``) echoed back fits too.
    text: str = Field(max_length=MAX_SCOPED_MESSAGE_CHARS)


class _QuickEditImage(BaseModel):
    """An image pasted into the bar, sent to the editor's model with the
    request and never stored. Checked by its bytes (services/comment_images)."""

    name: str | None = Field(default=None, max_length=200)
    # Base64 of at most MAX_IMAGE_BYTES (5 MB), with room for its padding.
    data: str = Field(min_length=1, max_length=7_000_000)


class _QuickEditBody(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    # A time anchor scoping the change to part of a video (ENG-6072); None is
    # the whole artifact. Checked by artifact_video, as comment anchors are.
    anchor: dict[str, Any] | None = None
    images: list[_QuickEditImage] = Field(default_factory=list, max_length=MAX_REQUEST_IMAGES)
    # Earlier messages of the bar's thread, so "make it bigger" has a referent.
    history: list[_HistoryEntry] = Field(default_factory=list, max_length=20)
    expectedRevisionId: str | None = Field(default=None, min_length=1, max_length=80)
    conversationId: UUID | None = None
    forceRoute: Literal["edit", "agent"] | None = None
    # The app shows an answer in the bar (``done`` status ``reply``). An app
    # that does not send it never gets one: it would read it as a failure.
    allowReply: bool = False
    # The bar's model picker. A model the composer offers this person (GET
    # /api/v1/settings/recommended-models), else 422; null is their default.
    model: str | None = Field(default=None, min_length=1, max_length=200)
    # Ignored for a model without effort levels; null on one that has them
    # means "medium" (or the model's own default when it has no medium).
    reasoningEffort: Literal["low", "medium", "high"] | None = None

    @field_validator("anchor")
    @classmethod
    def _time_anchor(cls, value: dict[str, Any] | None) -> dict[str, Any] | None:
        if value is not None:
            # TimeAnchorRefused is a ValueError: a 422 naming the field.
            artifact_video.time_anchor_from_mapping(value)
        return value


@dataclass(frozen=True)
class QuickEditScope:
    """Where a time-scoped change applies (ENG-6072)."""

    anchor: artifact_video.TimeAnchor
    scenes: list[artifact_video.Scene]
    line: str
    # The sidecar variant the anchor's ``variant`` names, when the sidecar lists it.
    variant: artifact_video.Variant | None = None

    def anchor_json(self) -> dict:
        """The anchor as anton gets it: the time anchor (with its ``variant``),
        the scenes it covers and, when the sidecar lists that version, its
        details (``variantInfo``: name, file, aspect, language)."""
        found = {**self.anchor.as_json(), "scenes": [scene.as_json() for scene in self.scenes]}
        if self.variant is not None:
            found["variantInfo"] = self.variant.as_json()
        return found

    def scoped(self, message: str) -> str:
        return f"{self.line}\n{message}"


async def _quick_edit_scope(
    body: _QuickEditBody, scope: TenantScope, source: Any, folder: Path, metadata: ArtifactMetadata,
) -> QuickEditScope | None:
    """The request's scope, with the scenes named from the video's sidecar
    when the artifact's primary is a video that has one, and the anchor's
    ``variant`` and ``track`` checked against the sidecar's variants and
    sound tracks when it lists any (422 for one it doesn't). The scope line is bounded on its own, so the
    message keeps its whole cap and nothing is cut."""
    if body.anchor is None:
        return None
    anchor = artifact_video.time_anchor_from_mapping(body.anchor)
    video = _video_primary(metadata)
    sidecar = artifact_video.EMPTY_SIDECAR
    if video is not None:
        sidecar = await run_efs(partial(artifact_video.read_sidecar, source, folder, video), scope=scope)
    try:
        variant = artifact_video.match_variant(anchor, sidecar.variants)
        artifact_video.check_track(anchor, sidecar.audio)
    except artifact_video.TimeAnchorRefused as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    covered = artifact_video.scenes_at(anchor, sidecar.scenes)
    return QuickEditScope(
        anchor=anchor, scenes=covered, line=artifact_video.scope_line(anchor, covered, variant), variant=variant,
    )


def _video_primary(metadata: ArtifactMetadata) -> str | None:
    """The artifact's primary file when it is a video, as its metadata names it."""
    primary = (metadata.primary or "").strip().replace("\\", "/")
    return primary if artifact_video.is_video(primary) else None


def _anchor_kwargs(fn: Callable[..., Any], scope: QuickEditScope | None) -> dict:
    """``{"anchor": ...}`` for an anton entry point that takes it, else {}."""
    if scope is None:
        return {}
    try:
        takes = "anchor" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    return {"anchor": scope.anchor_json()} if takes else {}


#: The bar's effort when it sends none, on a model that takes one.
DEFAULT_EFFORT = "medium"


async def _model_choice(request: Request, scope: TenantScope, body: _QuickEditBody) -> tuple[str | None, str | None]:
    """The editor's (model, reasoning effort) for this request.

    The model is checked the way the composer offers it: one of the models
    GET /settings/recommended-models lists for the person's planning
    provider (or their configured default), and not one the catalog marks
    unavailable (an admin restriction, an empty wallet). A provider whose
    list is empty (an openai-compatible endpoint that lists nothing) takes a
    typed model, as the composer's free-text input does. The effort applies
    only to a model the catalog gives effort levels (``modelEfforts``): on
    one without, it is ignored; on one with, it must be one of them, and
    none means ``DEFAULT_EFFORT``. Raises 422 for anything else.
    """
    from cowork.api.v1.endpoints import settings as settings_ep

    user = await quick_edit_service.load_user_settings(scope)
    default_model = user.resolved_planning_model
    try:
        catalog = await settings_ep.recommended_models(request, scope)
    except HTTPException:
        raise
    except Exception:
        logger.warning("Could not read the model catalog for a quick edit", exc_info=True)
        if body.model is not None:
            raise HTTPException(status_code=422, detail="Couldn't check that model; try again.")
        return None, None
    provider = user.resolved_planning_provider.value.replace("_", "-")
    if body.model is not None:
        listed = list((catalog.get("recommendedModels") or {}).get(provider) or [])
        offered = body.model in listed or body.model == default_model or not listed
        if not offered or (catalog.get("modelEnabled") or {}).get(body.model) is False:
            raise HTTPException(status_code=422, detail="That model isn't available to you.")
    chosen = body.model or default_model
    entry = (catalog.get("modelEfforts") or {}).get(chosen) if chosen else None
    efforts = [str(e) for e in (entry or {}).get("efforts") or []]
    if not efforts:
        return body.model, None
    effort = body.reasoningEffort
    if effort is None:
        effort = DEFAULT_EFFORT if DEFAULT_EFFORT in efforts else (entry.get("default") or None)
    elif effort not in efforts:
        raise HTTPException(status_code=422, detail="That model doesn't take this reasoning effort.")
    return body.model, effort


def _lock_key(scope: TenantScope, artifact_id: str) -> str:
    return f"{scope.org_id or ''}:{artifact_id}"


def _broker_key(artifact_id: str) -> str:
    """The key this edit's preview checks are filed under. Never a
    conversation id, so no turn's end closes them."""
    return f"quick-edit:{artifact_id}"


def _artifact_kind(metadata: ArtifactMetadata) -> str:
    return metadata.type or "html-app"


def _router_input(
    anton: AntonQuickEdit, folder: Path, kind: str, source_path: str,
) -> tuple[list[str], dict]:
    """What the router reads from the folder, in one file store hop: the
    artifact's content files as anton's editor sees them, the optional
    context describe_artifact gives (name, description, the shape of its
    data, its outline) and the summaries of its latest revisions, each only
    when this anton's router takes it. An empty file list makes the router
    send the message to the agent."""
    files: list[str] = []
    if anton.workspace_cls is not None:
        try:
            entries = anton.workspace_cls(folder, kind=kind).map()
            files = [str(getattr(entry, "path", entry)) for entry in entries[:_MAX_ROUTER_FILES]]
        except Exception:
            logger.warning("Could not list the artifact's files for the quick edit router", exc_info=True)
    context: dict = {}
    if anton.describe_artifact is not None:
        try:
            described = anton.describe_artifact(folder)
        except Exception:
            described = None
        if isinstance(described, dict):
            context = {
                key: str(described.get(key) or "")
                for key in quick_edit_service.DESCRIBED_EXTRAS
                if key in anton.route_extras and key in described
            }
    if "recent_changes" in anton.route_extras:
        context["recent_changes"] = _recent_changes(folder, source_path)
    return files, context


def _recent_changes(folder: Path, source_path: str) -> list[str]:
    """The summaries of the artifact's latest revisions, oldest first,
    without the journal's own captures, which say nothing about a change."""
    try:
        revisions = list_revisions(folder, rel_path=source_path)
    except (OSError, ValueError, TimeoutError):
        return []
    summaries = [
        str(r.get("summary") or "") for r in revisions
        if (r.get("actor") or {}).get("kind") != "system" and r.get("summary")
    ]
    return list(reversed(summaries[: quick_edit_service.MAX_RECENT_CHANGES]))


#: What a refusal's body may say, kept short in the log.
_MAX_REFUSAL_TEXT = 200


def _refusal_reason(payload: object) -> tuple[str, str]:
    """(code, message) from a MindsHub error body, wherever it puts them
    ({"error": {...}}, {"detail": {...}} or top level)."""
    candidates = [payload]
    if isinstance(payload, dict):
        candidates += [payload.get("error"), payload.get("detail")]
    code = message = ""
    for item in candidates:
        if isinstance(item, dict):
            code = code or str(item.get("code") or item.get("type") or item.get("reason") or "")
            message = message or str(item.get("message") or item.get("detail") or "")
        elif isinstance(item, str) and not message:
            message = item
    return code[:_MAX_REFUSAL_TEXT], " ".join(message.split())[:_MAX_REFUSAL_TEXT]


def _jev_client(refusals: list[dict], *, transport=None):
    """An HTTP client for anton's route_request that notes every refused
    decision (status >= 400) with MindsHub's reason, or None when anton's
    HTTP library isn't importable (route_request then makes its own)."""
    try:
        import httpx2 as httpx
    except ImportError:
        return None

    async def note(response) -> None:
        if response.status_code < 400:
            return
        try:
            await response.aread()
            payload = response.json()
        except Exception:
            payload = None
        code, message = _refusal_reason(payload)
        refusals.append({"status": response.status_code, "code": code, "message": message})

    return httpx.AsyncClient(
        timeout=10.0, event_hooks={"response": [note]}, **({"transport": transport} if transport is not None else {}),
    )


def _capture_for_undo(anton: AntonQuickEdit, folder: Path, kind: str, source_path: str) -> dict | None:
    """Every file the editor may change, as it is now: the content files
    anton's workspace lists, the tracked source, and anton's presentation
    program (the editor snapshots it too)."""
    paths: list[str] = [source_path]
    if anton.workspace_cls is not None:
        try:
            paths += [str(getattr(e, "path", e)) for e in anton.workspace_cls(folder, kind=kind).map()]
        except Exception:
            logger.warning("Could not list the artifact's files for the quick edit's undo", exc_info=True)
            return None
    paths.append(PRESENTATION_PROGRAM_FILENAME)
    return artifact_quick_edits.capture(folder, paths)


def _finish_applied(
    folder: Path,
    metadata: ArtifactMetadata,
    artifact_id: str,
    *,
    source_path: str,
    base_revision_id: str,
    summary: str,
    conversation_id: str | None,
    before: dict | None,
    changed: list[str],
) -> tuple[dict | None, str | None]:
    """An applied edit's file store work, in one hop: the tracked source's
    revision, then the undo of every file the edit changed."""
    revision = record_quick_edit(
        folder, metadata, artifact_id, rel_path=source_path, base_revision_id=base_revision_id,
        summary=summary, conversation_id=conversation_id,
    )
    if before is None:
        return revision, None
    edit_id = artifact_quick_edits.new_edit_id()
    try:
        kept = artifact_quick_edits.save_undo(
            folder, edit_id=edit_id, before=before, changed=changed, source_path=source_path,
            revision_id=revision["id"] if revision else None,
            previous_revision_id=base_revision_id if revision else None,
            conversation_id=conversation_id,
        )
    except (OSError, ValueError):
        logger.warning("Could not keep the undo of a quick edit", exc_info=True)
        kept = None
    return revision, edit_id if kept else None


def _check_json(check: Any) -> dict | None:
    """The final check as the app shows it: never the screenshot."""
    if check is None:
        return None
    findings = []
    for finding in list(getattr(check, "findings", None) or [])[:_MAX_FINDINGS]:
        findings.append({
            "kind": str(getattr(finding, "kind", "") or ""),
            "message": str(getattr(finding, "message", "") or "")[:_MAX_FINDING_TEXT],
            "source": (str(getattr(finding, "source", "") or "")[:_MAX_FINDING_TEXT] or None),
        })
    return {
        "status": str(getattr(check, "status", "unverified")),
        "channel": str(getattr(check, "channel", "") or ""),
        "note": str(getattr(check, "note", "") or "")[:_MAX_FINDING_TEXT],
        "findings": findings,
    }


def _follows_edits(scope: TenantScope | None) -> bool:
    """Whether a published page follows a quick edit by itself: in MindsHub
    mode, where every change is published for the person. Desktop instead
    opens the review of the change, with Publish this change and Keep as
    draft (ENG-4409), and publishes nothing on its own."""
    return bool(getattr(scope, "org_mode", False))


def _has_published_page(folder: Path, *, org_mode: bool) -> bool:
    """Whether the artifact has a published page to follow its edits. Only
    decides whether the bar says "Publishing": the same check
    _sync_live_artifact makes first (publish.published_artifact_access),
    which raises for a draft."""
    from cowork.services.publish import published_artifact_access

    try:
        published_artifact_access(folder, artifacts_base=folder.parent, org_mode=org_mode)
    except Exception:
        return False
    return True


def _done(
    *,
    status_: str,
    summary: str = "",
    revision_id: str | None = None,
    previous_revision_id: str | None = None,
    changed: list[str] | None = None,
    check: dict | None = None,
    edit_id: str | None = None,
    published: bool | None = None,
    scope: dict | None = None,
    started: float,
) -> str:
    extra = {"scope": scope} if scope is not None else {}
    return sse_frame("done", {
        "status": status_,
        "summary": summary,
        "revisionId": revision_id,
        "previousRevisionId": previous_revision_id,
        "changed": list(changed or []),
        "check": check,
        # The id POST .../quick-edits/{editId}/undo takes; set when this
        # edit applied and its undo was kept.
        "editId": edit_id,
        "undoable": edit_id is not None,
        # A published artifact's page follows the edit, as after a save
        # (_sync_live_artifact): True once it went out, False when it
        # failed, None for a draft that isn't published.
        "published": published,
        "ms": _ms(started),
        **extra,
    })


def _ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


@dataclass
class QuickEditRun:
    """One quick edit, from the route to the end of its stream."""

    anton: AntonQuickEdit
    scope: TenantScope
    folder: Path
    metadata: ArtifactMetadata
    artifact_id: str
    body: _QuickEditBody
    # From begin_quick_edit: the tracked source and the head the edit follows.
    # A video primary has no journal (it is never edited here): no head.
    source_path: str
    base_revision_id: str | None
    started: float
    lock_key: str
    # The artifact's project, for republishing a published artifact's page
    # once the edit lands.
    project_id: str | None = None
    broker: PreviewCheckBroker = preview_checks
    # The bar's images as ``(base64, media type)``, checked; sent to the
    # editor's model with the request (quick_edit.with_request_images).
    images: list[tuple[str, str]] = field(default_factory=list)
    # The bar's model pick and effort (``_model_choice``); None: the person's own.
    model: str | None = None
    reasoning_effort: str | None = None
    # Tests replace it; None reads quick_edit.resolve_backend at call time.
    resolve_backend: Callable[[TenantScope], Any] | None = None
    # None reads EDIT_TIMEOUT_S at call time.
    edit_timeout_s: float | None = None
    # The caller's own credential on the web, for the ZDR read.
    org_bearer: str = ""
    # The part of a video the change is scoped to (ENG-6072); None: all of it.
    edit_scope: QuickEditScope | None = None
    _released: bool = field(default=False, init=False)
    # The context the router got, for a quick reply to read too.
    _route_context: dict = field(default_factory=dict, init=False)

    @property
    def document(self) -> bool:
        """Whether the tracked source is a document (ENG-4687)."""
        return is_document(self.source_path)

    @property
    def request(self) -> str:
        """The request as anton reads it: the message, after its scope line."""
        return self.edit_scope.scoped(self.body.message) if self.edit_scope is not None else self.body.message

    def _scope_json(self) -> dict | None:
        if self.edit_scope is None:
            return None
        return {
            "anchor": self.edit_scope.anchor.as_json(),
            **({"variant": self.edit_scope.variant.as_json()} if self.edit_scope.variant else {}),
            "scenes": [scene.as_json() for scene in self.edit_scope.scenes],
            "line": self.edit_scope.line,
            "message": self.request,
        }

    def _done(self, **kwargs: Any) -> str:
        return _done(scope=self._scope_json(), started=self.started, **kwargs)

    @property
    def kind(self) -> str:
        if self.document and not self.metadata.type:
            # Not "html-app": anton picks a document's checks by its kind.
            return "document"
        return _artifact_kind(self.metadata)

    def release(self) -> None:
        if not self._released:
            self._released = True
            quick_edit_service.quick_edit_locks.release(self.lock_key)

    async def _route(self, backend: QuickEditBackend, decisions) -> tuple[str, float, str]:
        body = self.body
        if body.forceRoute is not None:
            return body.forceRoute, 1.0, "forced"
        if not backend.route_base_url or not backend.route_api_key:
            # anton names a decisions model, but this caller has no endpoint
            # to ask it on (Jev opted out, or no key): the chat, as for no
            # decisions model at all.
            return "agent", 1.0, NO_DECISIONS_REASON
        files, context = await run_efs(
            partial(_router_input, self.anton, self.folder, self.kind, self.source_path), scope=self.scope,
        )
        extra: dict = {**context}
        model = backend.route_model or decisions.model
        if model:
            extra["model"] = model
        if "history" in self.anton.route_extras and body.history:
            # As the bar sent it: its own earlier messages, and the summaries
            # of its earlier edits as assistant entries.
            extra["history"] = [entry.model_dump() for entry in body.history]
        if "chat" in self.anton.route_extras and body.conversationId is not None:
            try:
                extra["chat"] = await run_db(
                    partial(quick_edit_service.router_chat, conversation_id=body.conversationId), scope=self.scope,
                )
            except Exception:
                logger.warning("Could not read the conversation for the quick edit router", exc_info=True)
        self._route_context = {key: extra[key] for key in quick_edit_service.REPLY_CONTEXT if key in extra}
        if self.anton.can_reply and body.allowReply:
            extra["allow_reply"] = True
        if "anchor" in self.anton.route_extras and self.edit_scope is not None:
            extra["anchor"] = self.edit_scope.anchor_json()
        refusals: list[dict] = []
        http = _jev_client(refusals)
        try:
            decision = await self.anton.route_request(
                self.request,
                files=files,
                kind=self.kind,
                base_url=backend.route_base_url,
                api_key=backend.route_api_key,
                **({"http": http} if http is not None else {}),
                **extra,
            )
        finally:
            if http is not None:
                await http.aclose()
        route = getattr(decision, "route", "agent")
        if route not in ("edit", "agent", "reply") or (
            route == "reply" and not (self.anton.can_reply and body.allowReply)
        ):
            route = "agent"
        try:
            confidence = float(getattr(decision, "confidence", 0.0) or 0.0)
        except (TypeError, ValueError):
            confidence = 0.0
        reason = str(getattr(decision, "reason", "") or "")
        if refusals and route == "agent":
            refusal = refusals[-1]
            # anton reports any refusal as "router_error"; the status and
            # MindsHub's reason (402 wallet_empty: no decision allowance left)
            # are only here, so they are logged here.
            logger.warning(
                "Quick edit router: Jev refused the decision with HTTP %s (%s: %s); the message goes to the agent",
                refusal["status"], refusal["code"] or "no code", refusal["message"] or "no message",
                extra={"event": "quick_edit_jev_refused", "status_code": refusal["status"],
                       "jev_error_code": refusal["code"], "artifact_id": self.artifact_id},
            )
        return route, confidence, reason

    async def _reply(self, backend: QuickEditBackend) -> str:
        """anton's quick answer to a message routed ``reply``, from the
        context the router got; "" (the agent takes it) when it has none,
        fails or takes too long. Touches no file.

        No ``role``: the editor here runs on anton's default role, and so
        does its reply."""
        try:
            params = set(inspect.signature(self.anton.answer_request).parameters)
        except (TypeError, ValueError):
            params = set()
        try:
            answer = await asyncio.wait_for(
                self.anton.answer_request(
                    self.request,
                    llm=quick_edit_service.with_request_images(
                        backend.llm, request=self.request, images=self.images,
                    ),
                    **self._route_context,
                    **({"timeout_s": REPLY_TIMEOUT_S} if "timeout_s" in params else {}),
                ),
                timeout=REPLY_TIMEOUT_S + _REPLY_GRACE_S,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.warning("Quick reply on %s failed; the message goes to the agent", self.artifact_id, exc_info=True)
            return ""
        return answer.strip() if isinstance(answer, str) else ""

    def _checker(self, emit: Callable[[str], None]):
        """The editor's checker chain, ending in the viewer's preview, asked
        through the preview check broker on THIS response's stream.

        None for a document: there is no page in the viewer to check, and
        anton's editor given no checker picks its own checks for the kind,
        which for a document is that the package still opens."""
        if self.document:
            return None
        owner = TurnOwner(org_id=self.scope.org_id, user_id=self.scope.user_id)

        async def publish(check_id: str, slug: str, timeout: int) -> bool:
            emit(sse_frame("check_request", {"check_id": check_id, "artifact_slug": slug, "timeout_s": timeout}))
            return True

        async def preview_checker(artifact_slug: str, timeout_s: float) -> dict | None:
            return await ask_preview(
                broker=self.broker,
                key=_broker_key(self.artifact_id),
                artifact_slug=artifact_slug,
                timeout_s=timeout_s,
                publish=publish,
                owner=owner,
            )

        checkers = self.anton.checkers
        slug = self.folder.name
        if checkers is not None and hasattr(checkers, "select_checker"):
            return checkers.select_checker(
                self.kind, slug=slug, preview_checker=preview_checker,
                **preview_policy_kwargs(checkers.select_checker),
                **page_checker_kwargs(checkers.select_checker),
            )
        if checkers is not None and hasattr(checkers, "PreviewChecker"):
            return checkers.PreviewChecker(preview_checker, slug=slug)
        return None

    async def _capture(self) -> dict | None:
        """The artifact's content files as they are before the edit, for its
        undo; None when they are too many or too large to keep."""
        return await run_efs(
            partial(_capture_for_undo, self.anton, self.folder, self.kind, self.source_path), scope=self.scope,
        )

    async def _save(self, result: Any, before: dict | None) -> tuple[dict | None, str | None]:
        """The applied edit's revision and its undo. Run to completion even
        when the client goes away now: the files are already written."""
        conversation_id = str(self.body.conversationId) if self.body.conversationId else None
        return await run_to_completion(run_efs(
            partial(
                _finish_applied,
                self.folder,
                self.metadata,
                self.artifact_id,
                source_path=self.source_path,
                base_revision_id=self.base_revision_id,
                summary=str(getattr(result, "summary", "") or ""),
                conversation_id=conversation_id,
                before=before,
                changed=[str(path) for path in (getattr(result, "changed", None) or [])],
            ),
            scope=self.scope,
            deadline=False,
        ))

    async def execute(self, emit: Callable[[str], None]) -> None:
        """Route, edit, check, save; each step's frame goes to ``emit``."""
        backend: QuickEditBackend | None = None
        try:
            if self.body.forceRoute == "agent":
                emit(sse_frame("route", {"route": "agent", "confidence": 1.0, "ms": 0, "reason": "forced"}))
                emit(self._done(status_="agent"))
                return
            if not quick_edit_service.edits_in_place(self.source_path):
                # A PDF, an OOXML package this anton can't patch, or a video:
                # the change is the agent's, even when the app forces the edit.
                reason = (
                    VIDEO_NOT_EDITABLE_REASON if artifact_video.is_video(self.source_path)
                    else DOCUMENT_NOT_EDITABLE_REASON
                )
                emit(sse_frame("route", {"route": "agent", "confidence": 1.0, "ms": 0, "reason": reason}))
                emit(self._done(status_="agent"))
                return
            user, decisions, blocked = await quick_edit_service.decisions_to_ask(
                self.anton, self.scope, org_bearer=self.org_bearer,
            )
            if blocked is not None:
                # No decisions model serves this person's provider (their own
                # OpenAI or Anthropic keys, say), or it is Jev and MindsHub
                # refuses it under ZDR: neither Jev nor the editor runs, not
                # even when the app forces the edit, and the app sends the
                # message to the chat.
                emit(sse_frame("route", {"route": "agent", "confidence": 1.0, "ms": 0, "reason": blocked}))
                emit(self._done(status_="agent"))
                return
            backend = await (self.resolve_backend or quick_edit_service.resolve_backend)(
                self.scope, user, decisions, model=self.model, reasoning_effort=self.reasoning_effort,
            )
            route_started = time.monotonic()
            route, confidence, reason = await self._route(backend, decisions)
            emit(sse_frame("route", {"route": route, "confidence": confidence, "ms": _ms(route_started), "reason": reason}))
            if route == "reply":
                # A reply changes nothing: the artifact is free for an edit now.
                self.release()
                answer = await self._reply(backend)
                emit(self._done(status_="reply" if answer else "agent", summary=answer))
                return
            if route == "agent":
                emit(self._done(status_="agent"))
                return

            before = await self._capture()

            def on_progress(event: dict) -> None:
                stage = event.get("stage") if isinstance(event, dict) else None
                if isinstance(stage, str) and stage:
                    emit(sse_frame("progress", {"stage": stage[:_MAX_STAGE]}))

            timeout_s = self.edit_timeout_s or EDIT_TIMEOUT_S
            try:
                result = await asyncio.wait_for(
                    self.anton.run_quick_edit(
                        self.folder,
                        self.request,
                        kind=self.kind,
                        llm=quick_edit_service.with_request_images(
                            backend.llm, request=self.request, images=self.images,
                        ),
                        checker=self._checker(emit),
                        history=[entry.model_dump() for entry in self.body.history],
                        on_progress=on_progress,
                        **artifact_bundle.multi_file_kwargs(self.anton.run_quick_edit),
                        **preview_policy_kwargs(self.anton.run_quick_edit),
                        **_anchor_kwargs(self.anton.run_quick_edit, self.edit_scope),
                    ),
                    timeout=timeout_s,
                )
            except asyncio.TimeoutError:
                # wait_for cancelled the edit, and a cancelled edit restores.
                logger.warning("Quick edit on %s timed out after %ss", self.artifact_id, timeout_s)
                emit(self._done(status_="failed", summary=_TIMEOUT_SUMMARY))
                return

            status_ = getattr(result, "status", "failed")
            if status_ not in QUICK_EDIT_STATUSES:
                status_ = "failed"
            changed = [str(path) for path in (getattr(result, "changed", None) or [])]
            summary = str(getattr(result, "summary", "") or "")
            revision = edit_id = published = None
            if status_ == "applied":
                revision, edit_id = await self._save(result, before)
                if (
                    revision is not None
                    and _follows_edits(self.scope)
                    and await run_efs(
                        partial(_has_published_page, self.folder, org_mode=True), scope=self.scope,
                    )
                ):
                    # A published page follows the edit, as after a save: the
                    # same change from the source editor goes live at once.
                    emit(sse_frame("progress", {"stage": "publishing"}))
                    published = await asyncio.shield(
                        artifact_workspace._sync_live_artifact(self.scope, self.folder, project_id=self.project_id)
                    )
                if self.body.conversationId is not None:
                    await quick_edit_service.record_quick_edit_in_conversation(
                        self.scope,
                        conversation_id=self.body.conversationId,
                        artifact_id=self.artifact_id,
                        artifact_slug=self.folder.name,
                        artifact_title=self.metadata.name or "",
                        edit=quick_edit_service.quick_edit_entry(
                            edit_id=edit_id,
                            request=self.request,
                            summary=summary,
                            changed=changed,
                            revision_id=revision["id"] if revision else None,
                            model=self.model or getattr(user, "resolved_planning_model", None),
                        ),
                    )
            emit(self._done(
                status_=status_,
                summary=summary,
                revision_id=revision["id"] if revision else None,
                previous_revision_id=self.base_revision_id if revision else None,
                changed=changed,
                check=_check_json(getattr(result, "check", None)),
                edit_id=edit_id,
                published=published,
            ))
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Quick edit on %s failed", self.artifact_id)
            emit(sse_frame("error", {"message": _ERROR_MESSAGE}))
        finally:
            if not self._released:
                # Released early (a reply), the key may be a newer edit's now.
                self.broker.close_conversation(_broker_key(self.artifact_id))
            if backend is not None:
                await asyncio.shield(backend.close())


async def quick_edit_events(run: QuickEditRun, request: Request) -> AsyncIterator[str]:
    """The response body: the edit's frames as they come.

    The edit runs in a task of its own, so a client that goes away (seen
    here, or as this generator being closed) cancels it, and the lock is
    released only once it has unwound, after anton restored the files.
    """
    queue: asyncio.Queue[str | None] = asyncio.Queue()
    worker = asyncio.ensure_future(_drive(run, queue))
    last_sent = time.monotonic()
    try:
        while True:
            try:
                frame = await asyncio.wait_for(queue.get(), timeout=_DISCONNECT_POLL_S)
            except asyncio.TimeoutError:
                if await request.is_disconnected():
                    logger.info("Quick edit client for %s went away; cancelling the edit", run.artifact_id)
                    return
                if time.monotonic() - last_sent >= _KEEPALIVE_S:
                    last_sent = time.monotonic()
                    yield ": keep-alive\n\n"
                continue
            if frame is None:
                return
            last_sent = time.monotonic()
            yield frame
    finally:
        if not worker.done():
            worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        run.release()


async def _drive(run: QuickEditRun, queue: asyncio.Queue) -> None:
    try:
        await run.execute(queue.put_nowait)
    finally:
        queue.put_nowait(None)


@router.post("/workspace/{project_ref}/{artifact_id}/quick-edits", dependencies=[Depends(require(WindowProof))])
async def quick_edit_artifact(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    body: _QuickEditBody,
    request: Request,
    scope: ScopeDep,
):
    """Edit the artifact's draft from the viewer's chat bar; see the module."""
    # The agent repair route's permissions: a quick edit is agent work on the
    # artifact's source.
    await require_product_permission(scope, "artifact.manage")
    await require_product_permission(scope, "product.execute")
    anton = quick_edit_service.anton_quick_edit() if get_app_settings().quick_edit_enabled else None
    if anton is None:
        raise HTTPException(
            status_code=status.HTTP_501_NOT_IMPLEMENTED,
            detail="Quick edits are not available on this server.",
        )
    started = time.monotonic()
    try:
        images = [decode_request_image(image.data) for image in body.images]
    except ImageRefused as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    source, folder, metadata, _capabilities = await _owner_workspace(scope, project_ref, artifact_id)
    model, reasoning_effort = await _model_choice(request, scope, body)
    edit_scope = await _quick_edit_scope(body, scope, source, folder, metadata)
    video = _video_primary(metadata)

    lock_key = _lock_key(scope, artifact_id)
    if not quick_edit_service.quick_edit_locks.acquire(lock_key):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"message": "A quick edit is already running on this artifact", "reason": "quick_edit_running"},
        )
    try:
        if video is not None:
            # A video has no text source for the journal to keep, and the
            # request goes to the agent at once (edits_in_place), so there is
            # no head to start from.
            begun = {"path": video, "revision": None}
        else:
            begun = await run_efs(
                partial(
                    begin_quick_edit, folder, metadata, artifact_id, expected_revision_id=body.expectedRevisionId,
                ),
                scope=scope,
            )
    except BaseException as exc:
        quick_edit_service.quick_edit_locks.release(lock_key)
        if isinstance(exc, RevisionConflict):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={"message": str(exc), "currentRevision": exc.current},
            ) from exc
        if isinstance(exc, RepairAlreadyPending):
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail={
                    "message": str(exc),
                    "reason": "repair_pending",
                    "repairId": exc.repair.get("id"),
                    "commentThreadId": exc.repair.get("commentThreadId"),
                },
            ) from exc
        if isinstance(exc, FileNotFoundError):
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_not_found_detail(exc)) from exc
        if isinstance(exc, (RevisionValidationError, TimeoutError)):
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        raise

    run = QuickEditRun(
        anton=anton,
        images=images,
        model=model,
        reasoning_effort=reasoning_effort,
        scope=scope,
        folder=folder,
        metadata=metadata,
        artifact_id=artifact_id,
        body=body,
        source_path=begun["path"],
        base_revision_id=begun["revision"]["id"] if begun["revision"] else None,
        started=started,
        lock_key=lock_key,
        org_bearer=caller_bearer(request),
        project_id=getattr(source, "project_id", None),
        edit_scope=edit_scope,
    )
    try:
        return StreamingResponse(
            quick_edit_events(run, request), media_type="text/event-stream", headers=_SSE_HEADERS,
        )
    except BaseException:
        run.release()
        raise


class _UndoBody(BaseModel):
    # The tracked source's head as the viewer has it (the done event's
    # revisionId, or the head it already held when the edit left the source
    # alone). Null skips that check; changed files are refused either way.
    expectedRevisionId: str | None = Field(default=None, min_length=1, max_length=80)


@router.post(
    "/workspace/{project_ref}/{artifact_id}/quick-edits/{edit_id}/undo",
    dependencies=[Depends(require(WindowProof))],
)
async def undo_quick_edit(
    project_ref: str,
    artifact_id: ArtifactIdDep,
    edit_id: str,
    body: _UndoBody,
    scope: ScopeDep,
):
    """Undo one quick edit: every file it changed goes back, every file it
    created goes, all or nothing.

    409: a quick edit is running on the artifact, a file the edit changed was
    changed again since (``reason: files_changed`` with ``paths``), it was
    already undone, or ``expectedRevisionId`` is stale (the draft PUT's
    shape). 404: no such edit, or its undo is no longer kept (only the last
    ten are).
    """
    await require_product_permission(scope, "artifact.manage")
    source, folder, metadata, _capabilities = await _owner_workspace(scope, project_ref, artifact_id)
    lock_key = _lock_key(scope, artifact_id)
    if not quick_edit_service.quick_edit_locks.acquire(lock_key):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"message": "A quick edit is already running on this artifact", "reason": "quick_edit_running"},
        )
    try:
        actor_id = str(scope.user_id) if scope and scope.user_id else None
        undone = await run_efs(
            partial(
                artifact_quick_edits.undo, folder, metadata, artifact_id, edit_id,
                expected_revision_id=body.expectedRevisionId, actor_id=actor_id,
            ),
            scope=scope,
        )
        conversation_id = undone.pop("conversationId", None)
        if conversation_id:
            try:
                conversation_uuid = UUID(str(conversation_id))
            except ValueError:
                conversation_uuid = None
            if conversation_uuid is not None:
                await quick_edit_service.record_undo_in_conversation(
                    scope, conversation_id=conversation_uuid, edit_id=edit_id,
                )
        # The published page goes back too, as after a revision restore.
        undone["published"] = (
            await artifact_workspace._sync_live_artifact(scope, folder, project_id=getattr(source, "project_id", None))
            if undone.get("revision") and _follows_edits(scope) else None
        )
        return undone
    except artifact_quick_edits.QuickEditFilesChanged as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"message": str(exc), "reason": "files_changed", "paths": exc.paths},
        ) from exc
    except artifact_quick_edits.QuickEditAlreadyUndone as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT, detail={"message": str(exc), "reason": "already_undone"},
        ) from exc
    except RevisionConflict as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"message": str(exc), "currentRevision": exc.current},
        ) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=_not_found_detail(exc)) from exc
    except (RevisionValidationError, TimeoutError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    finally:
        quick_edit_service.quick_edit_locks.release(lock_key)
