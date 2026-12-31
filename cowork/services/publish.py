"""Publish service — publish HTML artifacts to MindsHub.

Ported from cowork/server/routes/utilities.py (publish section).
Uses a local JSON state file for publish history tracking.
"""
from __future__ import annotations

import functools
import hashlib
import html as _html
import io
import json
import logging
import os
import re
import stat
import tempfile
import threading
import time
import urllib.error
import zipfile
from collections import OrderedDict
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple
from urllib.parse import urlparse

from fastapi import HTTPException
from pydantic import SecretStr

from cowork import app_secret
from cowork.code_sandbox import refuse_planted_links
from cowork.common.launch_environment import launch_value
from cowork.common.logger import log_context
from cowork.common.minds_tls import PublisherUnavailable, publisher_request_ssl_verify
from cowork.common.paths import atomic_write_file, cowork_home, pod_local_only
from cowork.common.private_project import new_file_mode, read_the_users_file
# Imported for its side effect on the module namespace as well as its use:
# tests monkeypatch `publish.get_app_settings`, so removing it because a
# linter sees no local call breaks them. noqa keeps that from recurring.
from cowork.common.settings.app_settings import get_app_settings  # noqa: F401
from cowork.services import app_written
from cowork.services.artifact_bundle import multi_file_kwargs

from cowork.models.artifact_owner_choice import AccessMode
from cowork.schemas.artifact_access import (
    PUBLISHER_EMAILS_FIELD,
    OWNER_ONLY_ACCESS,
    ArtifactAccessRequest,
    ArtifactAudienceView,
    ArtifactPublishResult,
    UnpublishResult,
)
from cowork.schemas.refusals import Refusal
from cowork.services.artifact_audience import (
    ENTRY_AUDIENCE_FIELDS,
    ORG_AUDIENCE_FIELDS,
    PUBLISHER_OWNER_ONLY_FIELD,
    AudienceChanges,
    ShareNotice,
    ShareNotify,
    for_publisher,
    notify_within,
    share_notice,
    sync_team_audience,
)
from cowork.services.connectors.persist import vault_for_scope
from cowork.services.datasource_approval import (
    AllowedDataVault,
    DatasourceKey,
    datasource_labels,
    declared_datasources,
    is_saved,
    record_approval,
    stored_approvals,
)
from cowork.services.publish_approval import PublishApproval, PublishAsk, PublishConnection
from cowork.services.sharing_contract import (
    ARTIFACTS_SHARE_ORG,
    LEGACY_RULE_USER_DIR_CHARS,
    MAX_ARTIFACT_ID_CHARS,
    REPORT_ID_PATTERN,
    SHARE_ORG_REQUIRED_CODE,
    AudienceField,
    SharedKind,
    checked_roles,
    mindshub_artifact_id,
)
from cowork.services.providers import (
    desktop_minds_credentials,
    desktop_publish_url,
    is_mindshub_publish_url,
    normalize_publish_url,
    publish_url_for_desktop_origin,
    publish_url_for_endpoint,
)
from cowork.common.settings.user_settings import Provider, get_user_settings, provider_api_key
from anton.core.artifacts.internal_files import REVISIONS_DIRNAME
from anton.publish_access import access_from_owner_side
from anton.publish_access import resolve_access as _resolve_access
from anton.publish_access import resolve_publish_target as _anton_resolve_publish_target
from cowork.docs.images import names_its_content
from cowork.docs.model import DocError
from cowork.docs.service import refresh_page
from cowork.docs.store import DOC_HTML, doc_digest, doc_file, doc_lock, is_doc_folder, is_doc_primary, page_digest
from cowork.schemas.export_child import PublishFileRequest, PublishMarkdownRequest
from cowork.services.artifact_metadata import WIDGET_PUBLISH_REFUSAL, is_widget
from cowork.services.file_page import (
    DOCUMENT_VIEWER_PATH,
    PUBLISHABLE_FILE_SUFFIXES,
    VIEWER_BASE_PATTERN,
    published_file_name,
)
from cowork.services.artifacts import (
    _content_mtime,
    _load_metadata,
    _load_published_map,
    _note_not_shared,
    _org_mode,
    PUBLISHABLE_STATIC_SUFFIXES,
    _scan_artifact_dirs,
    html_artifacts,
    is_live_entry,
    is_non_content_path,
    resolve_artifact_path,
)

# Type-only, matching connectors/persist.py: cowork.db.scoped drags in the
# session factory and the FastAPI dependency graph, and this module is imported
# from the harness turn path where that is dead weight.
if TYPE_CHECKING:
    from cowork.db.scoped import TenantScope
    from cowork.services.artifact_access import ArtifactRule
    from cowork.services.artifact_owner_choice import Narrowing
    from cowork.services.artifact_rename import AntonTitles

logger = logging.getLogger(__name__)


class PublishUrlMissing(ValueError):
    """A self-hosted server names no publisher; it publishes only where the operator says."""

    def __init__(self) -> None:
        super().__init__("This self-hosted server has no publisher. Set ANTON_PUBLISH_URL.")


class ComparisonPublishRefused(ValueError):
    """Publishing from a model-comparison side, which is never allowed.

    A ValueError so every caller's existing mapping applies unchanged: 400 on
    the REST paths, a failed tool result for the agent.
    """


class WidgetPublishRefused(ValueError):
    """Publishing or sharing a widget (metadata.json ``display: "widget"``),
    which is never allowed: a widget collects input in the chat and is no
    deliverable (ENG-4684).

    A ValueError, as ComparisonPublishRefused, so every caller's existing
    mapping applies unchanged: 400 on the REST paths, a failed tool result
    for the agent, a skip for autopublish.
    """

    def __init__(self) -> None:
        super().__init__(WIDGET_PUBLISH_REFUSAL)


def is_widget_folder(folder: Path) -> bool:
    """Whether ``folder`` is an artifact folder whose metadata.json makes it a
    widget. A folder without readable metadata is not one."""
    if not (folder / "metadata.json").is_file():
        return False
    metadata = _load_metadata(folder)
    return metadata is not None and is_widget(metadata.display)


def _in_widget_folder(published_dir: Path, artifacts_base: Path) -> bool:
    """Whether the page's folder is in a widget: only the folder directly below
    *artifacts_base* is an artifact. A metadata.json deeper in it, such as one
    a build left, says nothing about the artifact."""
    base = Path(os.path.realpath(artifacts_base))
    folder = Path(os.path.realpath(published_dir))
    if base not in folder.parents:
        return is_widget_folder(published_dir)
    return is_widget_folder(base / folder.relative_to(base).parts[0])


class _CodedRefusal(HTTPException):
    """An HTTPException whose detail is `{"code", "message"}`: clients match on the code."""

    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(status_code, detail={"code": code, "message": message})


# A local ownership check or the upload service refuses another account's page; the
# renderer matches on the code.
OWNED_BY_OTHER_USER_CODE = "artifact_owned_by_other_user"
OWNED_BY_OTHER_USER_MESSAGE = "This artifact was published by another owner."


class PublishOwnedByOtherUser(_CodedRefusal):
    """A local check or the upload service refused another account's report.

    An HTTPException, like ProductPermissionDenied, so any route that lets it
    through answers 409 with the code. Nobody retries it with a fresh
    report_id, which would publish a copy under a new URL.
    """

    def __init__(self) -> None:
        super().__init__(409, OWNED_BY_OTHER_USER_CODE, OWNED_BY_OTHER_USER_MESSAGE)


# A full-stack publish would send credentials of connections the person
# hasn't approved for this artifact.
DATASOURCE_APPROVAL_REQUIRED_CODE = "datasource_approval_required"
DATASOURCE_APPROVAL_REQUIRED_MESSAGE = (
    "Publishing this app uploads the credentials of connections you haven't approved."
)


class DatasourceApprovalRequired(_CodedRefusal):
    """Nothing was uploaded: the person must approve ``pending`` first, each
    ``{"engine", "name", "label"}``. The body lists them as ``detail.pending``.
    ``artifact_slug`` is the published folder's name, for the chat card."""

    def __init__(self, pending: list[dict[str, str]], *, artifact_slug: str = "") -> None:
        super().__init__(409, DATASOURCE_APPROVAL_REQUIRED_CODE, DATASOURCE_APPROVAL_REQUIRED_MESSAGE)
        self.pending = pending
        self.artifact_slug = artifact_slug
        self.detail = {**self.detail, "pending": pending}


# A publish that must ask first would do something the person hasn't allowed.
PUBLISH_APPROVAL_REQUIRED_CODE = "publish_approval_required"
PUBLISH_APPROVAL_REQUIRED_MESSAGE = "This publish waits for approval of who can open the page."


class PublishApprovalRequired(_CodedRefusal):
    """Nothing was uploaded or recorded: the publish was given a
    PublishApproval that doesn't cover ``ask``, which is all of what it would
    do (cowork.services.publish_approval)."""

    def __init__(self, ask: PublishAsk) -> None:
        super().__init__(409, PUBLISH_APPROVAL_REQUIRED_CODE, PUBLISH_APPROVAL_REQUIRED_MESSAGE)
        self.ask = ask


# A first publish that names no access, through a shared publish token: the
# publisher has no owner to let in, so a link only the owner opens can't exist.
ACCESS_CHOICE_REQUIRED_CODE = "access_choice_required"
ACCESS_CHOICE_REQUIRED_MESSAGE = (
    "Choose who can open this link: this deployment can't publish a link only you can open."
)


class AccessChoiceRequired(_CodedRefusal):
    def __init__(self) -> None:
        super().__init__(400, ACCESS_CHOICE_REQUIRED_CODE, ACCESS_CHOICE_REQUIRED_MESSAGE)


# The upload service's 413: the bundle is over its request size limit.
ARTIFACT_TOO_LARGE_CODE = "artifact_too_large"
ARTIFACT_TOO_LARGE_MESSAGE = (
    "This artifact is too large to publish. "
    "Remove or shrink large files in it, such as PDFs or images."
)
# Any 503 from the upload service other than an auth outage.
UPLOAD_UNAVAILABLE_CODE = "publish_unavailable"
UPLOAD_UNAVAILABLE_MESSAGE = "The publishing service is temporarily unavailable. Try again in a moment."


class PublishTooLarge(_CodedRefusal):
    """The upload service refused the bundle as too large.

    The same files are refused on every retry, so callers report it instead
    of retrying.
    """

    def __init__(self) -> None:
        super().__init__(413, ARTIFACT_TOO_LARGE_CODE, ARTIFACT_TOO_LARGE_MESSAGE)


class UploadServiceUnavailable(_CodedRefusal):
    """The upload service answered 503 without marking it as an auth outage."""

    def __init__(self) -> None:
        super().__init__(503, UPLOAD_UNAVAILABLE_CODE, UPLOAD_UNAVAILABLE_MESSAGE)


class PublishRejected(RuntimeError):
    """A publish failure whose text is safe to show the user.

    A plain RuntimeError from `publish_artifact` can carry local detail such as
    a shared-storage path, so org routes show this type's text and hide the
    other's.
    """


# A published Markdown page renders in the conversion process
# (_publish_markdown_body). Its refusals are typed, like PublishTooLarge, so a
# route answers with the status and the app reads the code.
MARKDOWN_NOT_PUBLISHABLE_CODE = "markdown_not_publishable"
MARKDOWN_TOO_LARGE_MESSAGE = (
    "This Markdown file is too large to publish. Publish a file under 2 MiB."
)
MARKDOWN_NOT_CONVERTED_MESSAGE = (
    "This Markdown file can't be published. "
    "Converting it took too long, used too much memory, or failed on something in the file."
)
CONVERSION_BUSY_CODE = "conversion_busy"
CONVERSION_BUSY_MESSAGE = "Another document is converting on this server. Try again in a moment."
MARKDOWN_CONVERSION_FAILED_CODE = "markdown_conversion_failed"
MARKDOWN_CONVERSION_FAILED_MESSAGE = "This Markdown file couldn't be converted for publishing."


class PageNotPublishable(_CodedRefusal):
    """A file that publishes as a page rendered from it can't be rendered:
    Markdown (MarkdownNotPublishable) or a file that isn't a web page
    (FileNotPublishable, ENG-4687). Nothing was published, and the same file
    is refused again, so callers report it instead of retrying."""


class MarkdownNotPublishable(PageNotPublishable):
    """The file is past publish's Markdown bound, or rendering it passed the
    conversion's time or memory limit or failed on the file's content."""

    def __init__(self, message: str) -> None:
        super().__init__(413, MARKDOWN_NOT_PUBLISHABLE_CODE, message)


class MarkdownRenderBusy(_CodedRefusal):
    """Another conversion holds this server process's one conversion slot."""

    def __init__(self) -> None:
        super().__init__(429, CONVERSION_BUSY_CODE, CONVERSION_BUSY_MESSAGE)


class MarkdownConversionFailed(_CodedRefusal):
    """The conversion process failed without passing a limit: a fault on this server."""

    def __init__(self) -> None:
        super().__init__(500, MARKDOWN_CONVERSION_FAILED_CODE, MARKDOWN_CONVERSION_FAILED_MESSAGE)


# A file that isn't a web page publishes as a page rendered in the conversion
# process too (ENG-4687, _publish_file_body), refused the same way.
FILE_NOT_PUBLISHABLE_CODE = "file_not_publishable"
FILE_TOO_LARGE_MESSAGE = "This file is too large to share as a page. Share a file under 25 MiB."
FILE_NOT_CONVERTED_MESSAGE = (
    "This file can't be shared as a page. "
    "Reading it took too long, used too much memory, or failed on something in the file."
)
FILE_CONVERSION_FAILED_CODE = "file_conversion_failed"
FILE_CONVERSION_FAILED_MESSAGE = "This file couldn't be converted for sharing."


class FileNotPublishable(PageNotPublishable):
    """The file is past publish's bound for a file page, or rendering it passed
    the conversion's time or memory limit or failed on the file's content."""

    def __init__(self, message: str) -> None:
        super().__init__(413, FILE_NOT_PUBLISHABLE_CODE, message)


class FileConversionFailed(_CodedRefusal):
    """The conversion process failed on a file page without passing a limit: a fault on this server."""

    def __init__(self) -> None:
        super().__init__(500, FILE_CONVERSION_FAILED_CODE, FILE_CONVERSION_FAILED_MESSAGE)


# Sharing an artifact with everyone takes MindsHub's artifacts.share_org,
# which MindsHub also checks when the rule is written.
ARTIFACT_ORG_REFUSAL = (
    f"Sharing an artifact with everyone in the organization requires the {ARTIFACTS_SHARE_ORG} "
    "permission or an organization admin."
)


# Why a publish that names roles and isn't the owner's own save of the
# Share dialog in MindsHub mode is refused.
ROLES_OWNER_SAVE_ONLY = "Roles can only be set by the artifact's owner, from its Share dialog, in an organization."


class ShareOrgRequired(PublishRejected):
    """Sharing an artifact with everyone in its organization was refused to
    someone without MindsHub's artifacts.share_org. MindsHub refuses a
    publish whose rule newly shares with everyone, and the upload service
    passes on its reason, which is this error's text, clipped as any upload
    service text is (classify_upload_error, _clip); the access route's own
    check refuses the same before anything publishes, with
    ARTIFACT_ORG_REFUSAL. Nothing was published either way.

    ``status_code`` and ``code`` are what a route answers: 403 with
    refusal(), never the 502 of a failed publish. The agent's publish tool
    tells the model not to publish wider instead
    (cowork.services.sharing_contract.SHARE_ORG_REQUIRED_INSTRUCTION)."""

    status_code: int = 403
    code: str = SHARE_ORG_REQUIRED_CODE

    def __init__(self, reason: str = ARTIFACT_ORG_REFUSAL) -> None:
        super().__init__(reason)

    def refusal(self) -> Refusal:
        """The body a route answers: the reason as ``detail``, and ``code``."""
        return Refusal(detail=str(self), code=self.code)


class AccessModeChanged(PublishRejected):
    """A re-publish in MindsHub mode that isn't a person's save (live
    sync, autopublish) found a .published.json entry that isn't restricted
    while MindsHub still holds a restricted rule for the artifact,
    under its identity or under a key the entry recorded. Only a restricted
    publish leaves a rule there, and a public or password one deletes it, so
    the entry's mode changed after the owner's last save: the pod can write
    that file, and metadata.json too. A re-publish of a page the entry names
    no key for is refused the same way, since no rule can be read for it.
    Refused before anything is uploaded, so the artifact never goes public
    or password-protected over the rule (_access_mode_refusal).

    Also a restricted re-publish of a page that takes the artifact's key while
    that key holds the rule of another page (_audience_refusal).

    Also a re-publish that would open the artifact wider than the sharing its
    owner last chose, as recorded where the pod can't write
    (cowork.services.artifact_owner_choice): a password artifact whose entry
    the pod rewrote to public, or one the record says is unpublished.

    No route shows its text. Live sync and autopublish log the refusal and
    report a failed publish, and the owner's own save (``owner_save``)
    never raises it; that save is what ends it."""

    def __init__(self) -> None:
        super().__init__("The artifact's sharing changed outside the Share dialog")


# html_upload's refusals of a website publish (400, field access/mode), which
# publish_artifact also raises itself before an upload that would get one.
WEBSITE_REQUIRES_PUBLISH_KEY_CODE = "website_requires_publish_key"
WEBSITE_NOT_SUPPORTED_CODE = "website_not_supported"
WEBSITE_REQUIRES_OWNER_CODE = "website_requires_owner"
WEBSITE_NOT_ENABLED_CODE = "website_not_enabled"
WEBSITE_REFUSALS = {
    WEBSITE_REQUIRES_PUBLISH_KEY_CODE: (
        "A public website can only be published from an organization's Share panel in Cowork."
    ),
    WEBSITE_NOT_SUPPORTED_CODE: "Only static artifacts can be published as a public website.",
    WEBSITE_REQUIRES_OWNER_CODE: (
        "Only the artifact's owner can make it a public website, by choosing \"Public website\" "
        "in the Share panel."
    ),
    WEBSITE_NOT_ENABLED_CODE: (
        "Public websites are turned off on this deployment. Choose another access option in the Share panel."
    ),
}


class WebsiteRefused(PublishRejected):
    """A website publish refused before anything changed: by html_upload, or
    by publish_artifact before the upload. The same publish is refused again
    until the artifact's access changes. Autopublish remembers only
    website_requires_owner (for WEBSITE_REFUSAL_TTL_S, or until a successful publish);
    the other codes are retried on its next pass. ``status_code`` and ``code`` are what a
    route answers, with refusal()."""

    status_code: int = 409

    def __init__(self, code: str, *, remembered: bool = False) -> None:
        super().__init__(WEBSITE_REFUSALS[code])
        self.code = code
        # True when this server answered from _website_refusals, with no upload.
        self.remembered = remembered

    def refusal(self) -> Refusal:
        return Refusal(detail=str(self), code=self.code)


# A website re-publish the upload service refused with
# WEBSITE_REQUIRES_OWNER_CODE, by published folder: the stamp of the entry it
# was refused under and when this memory ends. The refusal repeats until the
# owner saves, and each try uploads the whole bundle, so a re-publish that
# isn't the owner's save skips it meanwhile. A successful publish of the folder
# forgets it. Per process.
WEBSITE_REFUSAL_TTL_S = 15 * 60.0
_website_refusals: dict[str, tuple[tuple, float]] = {}
# Autopublish threads, live sync and request threads all touch the table.
_website_refusals_lock = threading.Lock()


def _clock() -> float:
    return time.monotonic()


def _entry_stamp(entry: Any) -> tuple:
    """What identifies the stored entry a publish read; an owner's save on
    any replica changes it."""
    entry = entry if isinstance(entry, dict) else {}
    return (entry.get("report_id"), entry.get("mode"), entry.get("published_mtime"), entry.get("last_md5"))


def _website_refusal_remembered(published_dir: Path, entry: Any) -> bool:
    with _website_refusals_lock:
        remembered = _website_refusals.get(str(published_dir))
        if remembered is None:
            return False
        stamp, until = remembered
        if _clock() >= until or stamp != _entry_stamp(entry):
            _website_refusals.pop(str(published_dir), None)
            return False
        return True


def _remember_website_refusal(published_dir: Path, entry: Any) -> None:
    now = _clock()
    with _website_refusals_lock:
        for key in [k for k, (_, until) in _website_refusals.items() if until <= now]:
            del _website_refusals[key]
        _website_refusals[str(published_dir)] = (_entry_stamp(entry), now + WEBSITE_REFUSAL_TTL_S)


class UploadError(NamedTuple):
    """An upload-service answer `classify_upload_error` left to its caller."""

    status: int
    code: str | None
    error: str | None


def _read_http_error_body(
    exc: Exception, *, publish_url: str | None = None, route: str = "",
) -> tuple[str, str | None, str | None]:
    """(body, code, error) of an HTTPError, from a single read.

    A second `read()` returns nothing, so every consumer goes through here once.
    Any failure to read gives an empty body rather than replacing `exc`.
    A missing route on the selected desktop publisher raises PublisherUnavailable.
    """
    try:
        body = exc.read(65_536).decode("utf-8", errors="replace")  # type: ignore[attr-defined]
    except Exception:
        return "", None, None
    try:
        payload = json.loads(body)
    except ValueError:
        payload = None
    if not isinstance(payload, dict):
        payload = {}
    code = payload.get("code")
    error = payload.get("error")
    if not isinstance(error, str) or not error.strip():
        error = payload.get("detail")
    if not isinstance(error, str) and getattr(exc, "code", None) == 429:
        # API Gateway's throttling text. Its other `message` answers, such as
        # "Missing Authentication Token" for a wrong URL, would mislead.
        error = payload.get("message")
    code = code if isinstance(code, str) else None
    error = error.strip() if isinstance(error, str) else None
    if (
        publish_url and publish_url == desktop_publish_url()
        and isinstance(exc, urllib.error.HTTPError) and exc.geturl() == f"{publish_url}/{route}"
        and exc.code in {404, 405, 501}
    ):
        # A private publisher can return plain text or a JSON error. Keep an
        # unknown or resource-specific answer distinct from a missing route.
        detail = error or payload.get("message") or body.strip()
        route_errors = {"", "{}", "not found", "route not found", "404 page not found"}
        if exc.code in {405, 501} or code in {"route_not_found", "method_not_allowed", "not_implemented"} or (
            not code and isinstance(detail, str) and detail.lower() in route_errors
        ):
            raise PublisherUnavailable("Publishing is unavailable on this MindsHub deployment.") from exc
        if isinstance(detail, str):
            error = detail
    return body, code, error


def classify_upload_error(
    exc: Exception, *, publish_url: str | None = None, route: str = "upload",
) -> UploadError | None:
    """Raise the typed error for an upload-service refusal, or return it for wording.

    413 is too large. A 503 is an auth outage only when the service says so
    (`auth_unavailable`); any other 503 is the upload service itself. A 403 is
    a denial with `permission_denied`, and MindsHub's refusal of a share with
    everyone with SHARE_ORG_REQUIRED_CODE (ShareOrgRequired, its reason,
    clipped, as the text). A 400 with one of html_upload's website codes is
    WebsiteRefused. A desktop deployment without an upload route raises
    PublisherUnavailable. Other HTTP answers come back as an UploadError;
    a failure that got no HTTP answer returns None.

    A failed asynchronous job (`PublishJobFailed`) carries the status /upload
    would have answered, and the answer's code when the job recorded one. A
    400 with a website code is WebsiteRefused, as for a synchronous answer.
    Any other refusal maps by status alone: its 503 is the upload service
    itself, and a 403 share_org_required or permission_denied comes back as an
    UploadError.
    """
    from anton.publisher import PublishJobFailed
    from cowork.services.product_permissions import ProductPermissionDenied, ProductPermissionUnavailable

    if isinstance(
        exc,
        (
            ProductPermissionDenied,
            ProductPermissionUnavailable,
            PublishTooLarge,
            UploadServiceUnavailable,
            ShareOrgRequired,
            WebsiteRefused,
        ),
    ):
        raise exc
    if isinstance(exc, PublishJobFailed):
        status, code, body, error = exc.status_code, getattr(exc, "code", None), str(exc), None
    elif isinstance(exc, urllib.error.HTTPError):
        status = exc.code
        body, code, error = _read_http_error_body(exc, publish_url=publish_url, route=route)
    else:
        return None
    if status == 400 and code in WEBSITE_REFUSALS:
        # Leaves publish_artifact before its own failure log. The deployments'
        # log keeps only this template, so the status and code go in fields it
        # keeps too.
        logger.warning(
            "Publish service answered HTTP %s code=%s body=%r", status, code, body[:200],
            extra={"status_code": status, "reason": code},
        )
        raise WebsiteRefused(code) from exc
    if isinstance(exc, PublishJobFailed):
        if status == 503:
            # Leaves publish_artifact before its failure log, like the typed
            # refusals below; str(exc) names the job to find in the worker's log.
            logger.warning(
                "Publish service answered HTTP %s code=%s body=%r", 503, None, body[:200],
                extra={"status_code": 503, "reason": "publish_job_failed"},
            )
            raise UploadServiceUnavailable() from exc
        return UploadError(status, None, exc.message)
    typed: HTTPException | ShareOrgRequired | None = None
    if status == 413:
        typed = PublishTooLarge()
    elif status == 503:
        typed = ProductPermissionUnavailable() if code == "auth_unavailable" else UploadServiceUnavailable()
    elif status == 403 and code == "permission_denied":
        typed = ProductPermissionDenied()
    elif status == 403 and code == SHARE_ORG_REQUIRED_CODE:
        typed = ShareOrgRequired(_clip(error)) if error else ShareOrgRequired()
    if typed is None:
        return UploadError(status, code, error)
    # A typed refusal leaves publish_artifact before its own failure log. The
    # deployments' log keeps only this template, so the status and code go in
    # fields it keeps too.
    logger.warning(
        "Publish service answered HTTP %s code=%s body=%r", status, code, body[:200],
        extra={"status_code": status, "reason": code},
    )
    raise typed from exc


# The answers of MindsHub's upload service that come before it writes the
# artifact's rule, its access gate or its files. 401, 402 and 403 come from
# its first step, which authorizes the caller, or from the edge (Cloudflare
# or API Gateway) before the upload service runs. A 403 share_org_required
# and a 409 with no code can also be MindsHub refusing the rule's write,
# which rolls that write back. Every other 409 is a check of the report, its
# key or its owner, made before the rule's write. 410 says the publish host
# moved, which it checks first. 413 and 429 are the edge's size limit and
# throttling, answered before the upload service runs. A 400 is not here: a
# full-stack bundle can be refused with one after its files are uploaded.
# Another publisher can answer any of these after it writes, so only
# MindsHub's own service is judged by them (_restore_after_refused_save).
_REFUSED_BEFORE_WRITING = frozenset({401, 402, 403, 409, 410, 413, 429})


def _refused_before_writing(exc: Exception) -> bool:
    """Whether a publish that raised ``exc`` ended before MindsHub's upload
    service changed who can open the artifact or what it serves. By status
    alone, never the code in the answer's body: anton raises the service's
    409 for another owner's artifact as ArtifactOwnedByOtherUserError, and
    every other answer as an HTTPError with the service's status. anton's
    own refusal of a state schema change comes before the request."""
    from anton.publisher import ArtifactOwnedByOtherUserError, StatePublishBlocked

    if isinstance(exc, (ArtifactOwnedByOtherUserError, StatePublishBlocked)):
        return True
    return isinstance(exc, urllib.error.HTTPError) and exc.code in _REFUSED_BEFORE_WRITING


def _restore_after_refused_save(
    *,
    narrowing: Narrowing | None,
    exc: Exception,
    publish_url: str,
    scope: TenantScope | None,
    project_id: str | None,
    artifact_slug: str,
) -> None:
    """After the owner's save narrowed the record (``narrowing``) and
    MindsHub's upload service refused it before writing anything (``exc``),
    put the record back (artifact_owner_choice.restore_after_refused_save).
    Any other ending leaves it narrowed, and so does any refusal from a
    publisher that isn't MindsHub's (is_mindshub_publish_url), whose order
    of writes this can't know. A restore that fails leaves it narrowed too,
    which refuses wider re-publishes and can hide the artifact from
    colleagues, and is logged: the save answers with the upload's refusal
    either way."""
    if (
        narrowing is None
        or scope is None
        or not is_mindshub_publish_url(publish_url)
        or not _refused_before_writing(exc)
    ):
        return
    from cowork.services.artifact_access import ArtifactAccessUnavailable
    from cowork.services.artifact_owner_choice import restore_after_refused_save

    try:
        restore_after_refused_save(narrowing=narrowing, scope=scope)
    except ArtifactAccessUnavailable:
        logger.warning(
            "Could not restore the sharing an artifact's owner chose after the upload service refused their save",
            exc_info=True,
            extra={
                "event": "artifact_owner_choice_restore_failed",
                **log_context(project_id=project_id, artifact_slug=artifact_slug),
            },
        )


def _clip(text: str) -> str:
    """Server text short enough to show, keeping the end where pip names the cause."""
    head, tail, gap = 100, 400, " … "
    if len(text) <= head + len(gap) + tail:
        return text
    return f"{text[:head]}{gap}{text[-tail:]}"


#: The files the publish store holds: its state. A save writes a new file
#: under a unique name and renames it over state.json (atomic_write_file).
_STATE_FILES = ("state.json",)


def _cowork_state_dir(*, scope: TenantScope | None) -> Path:
    base = os.environ.get("ANTON_COWORK_STATE_DIR")
    if base:
        path = Path(base).expanduser()
    else:
        # Consolidated under the cowork data root (was ~/.anton/cowork); the
        # desktop app migrates the existing state.json on first run. Org mode
        # relocates this off shared EFS storage via pod_local_only (see its
        # docstring): state.json holds publish_history below, which carries
        # no org_id segment, so left on cowork_home() every organization
        # would read every other organization's publish history.
        path = pod_local_only(cowork_home(), "publish")
    if get_app_settings().tenancy_mode != "org":
        # Publish history is part of the projects resource: a person whose
        # projects are personal reads and writes `<shared>/<partition>/publish`,
        # and LOCAL_SCOPE keeps the path above. scoped_storage_root refuses
        # `scope=None` on a deployment that trusts identity headers.
        from cowork.db.scoped import scoped_storage_root

        path = scoped_storage_root(path, scope, store="publish")
    # Under the code sandbox, a link or hard-linked file that agent code left
    # on the way to state.json, or at it, fails the read or write instead of
    # being followed. Only the store's own files are checked: the operator
    # view's store is cowork-home itself.
    refuse_planted_links(path, only=_STATE_FILES)
    path.mkdir(parents=True, exist_ok=True)
    return path


def _state_path(*, scope: TenantScope | None) -> Path:
    return _cowork_state_dir(scope=scope) / "state.json"


class _PublishStateReadError(OSError):
    """The server could not read existing history and must not overwrite it."""


def _load_state(*, scope: TenantScope | None) -> dict[str, Any]:
    """Read state.json for an update. A missing file starts a new history.

    An I/O failure propagates before the caller can replace any history.
    The listing and approval checks use _history_for_read instead.

    On the desktop (protect_desktop_project_dirs) the store is the Cowork
    home, which an older build left open to other accounts where the umask
    allowed it. Its publish history decides which saved connections a page
    keeps without asking (_last_published_at), so a file another account
    put there, or a link, is never read (read_the_users_file): it reads as
    {}, with a warning, and the next publish replaces it.
    """
    path = _state_path(scope=scope)
    try:
        if get_app_settings().protect_desktop_project_dirs:
            content = read_the_users_file(path)
            if content is None:
                _warn_state_left_unread()
                return {}
            text = content.decode("utf-8")
        else:
            text = path.read_text(encoding="utf-8")
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except FileNotFoundError:
        return {}
    except (json.JSONDecodeError, UnicodeDecodeError):
        return {}
    except OSError as exc:
        raise _PublishStateReadError(exc.errno, "Could not read the existing publish history") from exc


def _history_for_read(*, scope: TenantScope | None) -> list[dict[str, Any]]:
    """Show no history and inherit no approvals while the history file is unavailable."""
    try:
        return _load_state(scope=scope).get("publish_history", [])
    except _PublishStateReadError:
        return []


@functools.cache
def _warn_state_left_unread() -> None:
    """Warn, once, that the publish store's state.json is not the user's own file, so it reads as empty."""
    logger.warning(
        "Left the publish history unread: another account owns it, or it is a link. The next publish replaces it",
        extra={"event": "publish_state_left_unread", "reason": "not_the_users"},
    )


def _save_state(state: dict[str, Any], *, scope: TenantScope | None) -> None:
    path = _state_path(scope=scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    # A new 0600 file under a unique name, renamed over state.json, so a link
    # or a second name there is replaced, never written through.
    atomic_write_file(path, content=json.dumps(state, indent=2, sort_keys=True).encode("utf-8"))


def _record_publish(history_item: dict[str, Any], *, scope: TenantScope | None) -> None:
    """Prepend one publish to the history only after reading the existing entries."""
    state = _load_state(scope=scope)
    state["publish_history"] = [history_item, *state.get("publish_history", [])][:100]
    _save_state(state, scope=scope)


def _secret_str(val: SecretStr | str | None) -> str:
    """Unwrap a SecretStr (or plain string) to a plain string, defaulting to ''."""
    if val is None:
        return ""
    if isinstance(val, SecretStr):
        return val.get_secret_value()
    return str(val)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _lambda_artifact_key(result: dict) -> str:
    """The upload lambda's own `artifact_key` echo, or "" when it sent none.

    Kept apart from the `artifact_key` entry field, which falls back to cowork's
    canonical key: that fallback is indistinguishable from an echo, and the two
    imply DIFFERENT cloud comment scopes (stable key vs. composite), so mixing
    them routes comments to a scope with no access rule behind it.
    """
    return str(result.get("artifact_key") or "").strip()


def shared_with(entry: dict[str, Any]) -> str:
    """Which page an entry of `.published.json` says is live and who can open it, as a digest for ``app_written``, or
    its NOT_SHARED for an entry with no live page. The fields are named here: anton's reader of the entry can answer
    another one after an update."""
    if not is_live_entry(entry):
        return app_written.NOT_SHARED
    access = access_from_owner_side(entry)
    fields = [
        entry.get("report_id"), access.get("mode"), access.get("password"),
        sorted(str(email) for email in access.get(PUBLISHER_EMAILS_FIELD) or []),
        bool(access.get(AudienceField.ORG_ALLOWED)), bool(access.get(PUBLISHER_OWNER_ONLY_FIELD)),
    ]
    return app_written.digest(json.dumps(fields).encode())


def only_owner_can_open(entry: dict[str, Any], *, scope: TenantScope | None) -> bool:
    """Whether republishing the page ``entry`` records would open it for the person alone, worked out without a
    MindsHub credential. False for anything it can't tell."""
    if (scope is not None and scope.org_mode) or uses_shared_publish_token(scope):
        return False
    audience = _plan_access(None, kept_access(entry, org_mode=False), entry, stored=None).audience
    return audience is not None and audience.names_nobody


def _bundle(publish_source: Path, *, is_fullstack: bool) -> bytes:
    """The zip anton's publisher uploads for a page or a full-stack app."""
    from anton.publisher import _zip_fullstack, _zip_html

    if is_fullstack:
        return _zip_fullstack(publish_source)[0]
    return _zip_html(publish_source, **multi_file_kwargs(_zip_html))


def _bundled_files(publish_target: Path, *, is_fullstack: bool) -> dict[str, str]:
    """The files a publish uploads beside its page, or all of a full-stack app's, by their path in the bundle, each
    with its digest. A page rendered from its file (Markdown, say) goes out alone. Raises what the upload would."""
    if not is_fullstack and _renders_to_page(publish_target):
        return {}
    try:
        bundle = _bundle(publish_target, is_fullstack=is_fullstack)
    except Exception as exc:
        if _is_bundle_refusal(exc):
            raise PublishRejected(f"Publishing failed: {exc}") from exc
        raise RuntimeError(f"Publishing failed: {exc}") from exc
    with zipfile.ZipFile(io.BytesIO(bundle)) as files:
        return {
            name: app_written.digest(files.read(name)) for name in files.namelist()
            if is_fullstack or name != "index.html"
        }


def _name_part(folder: Path) -> dict[str, str]:
    """A doc's name, which its link shows, as ``app_written`` keeps it."""
    from cowork.services.artifact_rename import artifact_name

    return {app_written.NAME_PART: app_written.digest((artifact_name(folder) or "").encode())}


def _file_parts(folder: Path, files: Mapping[str, str]) -> dict[str, str]:
    """The files that go out with a doc's page, as ``app_written`` keeps them. The doc's own file is a part of its
    own."""
    own_file = doc_file(folder).name
    return {f"{app_written.FILE_PART}{name}": digest for name, digest in files.items() if name != own_file}


def _went_out_with_digests(folder: Path) -> bool:
    """Whether the doc in *folder* is shared by a publish that kept a digest of each file it sent."""
    return app_written.recorded(folder, app_written.SHARING_PART) not in (None, app_written.NOT_SHARED)


def _changed_parts(folder: Path, parts: Mapping[str, str]) -> list[str]:
    """Which of ``parts`` aren't what the app last wrote or published. A file the app has no digest of isn't either
    once the page went out, because it came to be there since. An image under the name of its own content is the
    exception: the doc's text already says what it holds, as for one the app stored before it kept digests."""
    changed = []
    for part, digest in parts.items():
        state = app_written.state(folder, part, digest)
        new_file = (
            state == "unknown" and part.startswith(app_written.FILE_PART) and _went_out_with_digests(folder)
            and not names_its_content(part.removeprefix(app_written.FILE_PART), digest)
        )
        if state == "changed" or new_file:
            changed.append(part)
    return changed


def _refuse_changed_doc(folder: Path, *, rendered: str | None, parts: Mapping[str, str]) -> None:
    """Raise DocChangedOutsideApp when the doc file its page was ``rendered`` from, the page itself, or one of
    ``parts``, isn't what the app last wrote or published. A doc file that no longer loads isn't, so ``rendered`` is
    None."""
    changed = _changed_parts(folder, {
        **parts, app_written.DOC_PART: rendered or "", app_written.PAGE_PART: page_digest(folder),
    })
    if changed or rendered is None:
        raise DocChangedOutsideApp(
            f"the app didn't write this itself: {', '.join(changed) or app_written.DOC_PART}"
        )


def doc_changed_outside_app(folder: Path) -> bool:
    """Whether the republish after an edit of the doc in *folder* would refuse its file or a file its page shows, or a
    page that couldn't be rendered again. The doc's name and what the page's file holds now are left out: the edit puts
    the doc's own title back and renders the page."""
    if app_written.recorded(folder, app_written.PAGE_PART) == app_written.WAITS:
        return True
    files = _bundled_files(folder / DOC_HTML, is_fullstack=False)
    return bool(_changed_parts(folder, {**_file_parts(folder, files), app_written.DOC_PART: doc_digest(folder)}))


def _note_sending(folder: Path, rendered: str) -> str | None:
    """Note, under the page's publish lock, that this publish sends the page ``rendered`` from the doc file with that
    digest, and answer the digest. A doc written since is rendered again first, so every write from here on is one on
    top of what goes out. None when the doc can't be read now, and then nothing of it counts as sent."""
    try:
        with doc_lock(folder):
            if doc_digest(folder) != rendered:
                rendered = refresh_page(folder)
            app_written.record(folder, {app_written.SENDING_PART: rendered})
    except DocError as exc:
        logger.warning("could not note what a doc's publish sends (%s)", exc.code, extra={"artifact_slug": folder.name})
        return None
    return rendered


def _count_as_sent(folder: Path, sent_name: Mapping[str, str]) -> None:
    """A doc's page is out: count the doc file it shows (``app_written.SENDING_PART``) and the name it was sent with as
    the app's own writes. An edit made during the upload can have put the doc's title back, so a name that is the
    app's own by now stays as it is."""
    with doc_lock(folder):
        sent = dict(sent_name)
        name = _name_part(folder)
        if app_written.state(folder, app_written.NAME_PART, name[app_written.NAME_PART]) == "ours":
            sent |= name
        doc = app_written.recorded(folder, app_written.SENDING_PART)
        if doc is not None:
            sent[app_written.DOC_PART] = doc
        app_written.record(folder, sent)
        app_written.drop(folder, app_written.SENDING_PART)


def take_doc_as_it_is(folder: Path) -> None:
    """Count a doc shared before the app kept digests as the app's own writes: its file, its name, its page's files
    and who can open it. One made or shared since is left alone, and so is each digest the app already has: what
    differs from it is someone else's."""
    if app_written.recorded(folder, app_written.SHARING_PART) is not None:
        return
    with doc_lock(folder):
        rendered = refresh_page(folder)
        app_written.record_missing(folder, {
            **_name_part(folder), **_file_parts(folder, _bundled_files(folder / DOC_HTML, is_fullstack=False)),
            app_written.DOC_PART: rendered,
            app_written.SHARING_PART: shared_with(_load_published_map(folder).get(DOC_HTML) or {}),
        })


def _write_published_map(published_json: Path, published_map: dict[str, Any]) -> None:
    """Write `.published.json` atomically.

    Two turns in one project (different conversations) can reconcile the same
    slug, and a publish thread abandoned by a timeout can still land here after
    the turn closed. A partially written record would lose `report_id` - and with
    it the ability to reuse or revoke the published URL - so the write goes to a
    sibling temp file under a unique name and is renamed over the record
    (atomic_write_file), so a link at either name is never written through.
    The record takes new_file_mode's mode: 0600 on the desktop, and the
    umask's elsewhere, as before.
    """
    try:
        atomic_write_file(
            published_json,
            content=(json.dumps(published_map, indent=2) + "\n").encode("utf-8"),
            create_mode=new_file_mode(),
        )
    except Exception:
        logger.warning("Could not write %s", published_json, exc_info=True)


def _keep_timed_out_report(
    report_id: str,
    *,
    ownership,
    published_json: Path,
    published_map: dict[str, Any],
    published_key: str,
    artifact_key: str | None,
    owner_side: dict,
) -> None:
    """Record the report a first publish's job is still building.

    The server named `report_id` when it accepted the job, and the build goes
    on after the poll gave up. Without a record every retry, autopublish's
    included, would publish the artifact as new and mint another report. The
    entry has the report and no url, md5 or mtime: no card shows a link, and
    the next publish sees a change and republishes that report. A failure to
    record leaves the report orphaned, as the logged prefix says.
    """
    try:
        if ownership is not None:
            ownership.record(report_id)
        published_map[published_key] = {
            "report_id": report_id,
            "url": "",
            "artifact_key": artifact_key or "",
            "lambda_artifact_key": "",
            "published": True,
            **owner_side,
        }
        _write_published_map(published_json, published_map)
    except Exception:
        logger.warning(
            "orphaned_publish identifier=%s url= reason=job_timeout_unrecorded", report_id, exc_info=True,
        )


class DesktopArtifact(NamedTuple):
    """An artifact and the artifacts root it sits under (desktop_artifact_and_base)."""

    artifact: Path
    artifacts_base: Path


class ResolvedReport(NamedTuple):
    """A published artifact's state file, its key, and its report id (_resolve_report_id)."""

    published_json: Path
    published_key: str
    report_id: str


def desktop_artifact_and_base(
    raw_path: str, *, scope: TenantScope | None
) -> DesktopArtifact:
    """(artifact, artifacts_base) for a desktop request path, resolved only
    inside ``scope``'s artifacts roots.

    Split from credential resolution so callers can validate cheap, local things
    first: `update_artifact` must still answer "no published version to update"
    for an unpublished artifact rather than "configure your API key".

    The loop only IDENTIFIES which root the artifact sits under;
    `resolve_artifact_path` has already rejected anything outside them.
    """
    artifact = resolve_artifact_path(raw_path, scope=scope, allow_dir=True)
    if artifact is None:
        raise FileNotFoundError("Artifact not found")
    for root in _scan_artifact_dirs(scope=scope):
        try:
            artifact.resolve().relative_to(root.resolve())
        except (ValueError, OSError):
            continue
        return DesktopArtifact(artifact, root)
    raise FileNotFoundError("Artifact is not in a known artifacts directory")


def desktop_publish_credential() -> tuple[str, str]:
    """(api_key, publish_url) from the active provider, for the desktop path."""
    publish_url, api_key = _resolve_publish_endpoint(get_user_settings())
    if not publish_url:
        raise PublishUrlMissing()
    if not api_key:
        raise ValueError("Configure your provider API key in Settings before publishing")
    return api_key, publish_url


class DocBeingSaved(PublisherUnavailable):
    """A doc's writers kept its lock too long to render the page this would send."""


class DocChangedOutsideApp(PublisherUnavailable):
    """A shared doc's republish that nobody asked for would send something the app didn't write itself."""


class PublishContext(NamedTuple):
    """What a desktop publish needs (desktop_publish_context)."""

    artifact: Path
    artifacts_base: Path
    api_key: str
    publish_url: str


def desktop_publish_context(
    raw_path: str, *, scope: TenantScope | None
) -> PublishContext:
    """The artifact, its artifacts root and the credential, for the desktop path.

    Keeps the pre-existing behavior - path resolution against the registered
    artifact roots of ``scope``, credential resolution from the active
    provider - in one place, so the publish functions themselves stay free of
    both. The org path supplies these four values from the DB and a minted turn
    key instead.
    """
    found = desktop_artifact_and_base(raw_path, scope=scope)
    api_key, publish_url = desktop_publish_credential()
    return PublishContext(
        artifact=found.artifact,
        artifacts_base=found.artifacts_base,
        api_key=api_key,
        publish_url=publish_url,
    )


def _a_hard_linked_file(folder: Path) -> Path | None:
    """The first regular file below ``folder`` with more than one name, or
    None. Links are not followed, and the revision journal, which anton never
    bundles, is left out."""
    for root, dirs, names in os.walk(folder):
        dirs[:] = [name for name in dirs if name.casefold() != REVISIONS_DIRNAME.casefold()]
        for name in names:
            path = Path(root) / name
            try:
                info = path.lstat()
            except OSError:
                continue
            if stat.S_ISREG(info.st_mode) and info.st_nlink > 1:
                return path
    return None


def _resolve_publish_target(
    artifact: Path, *, container_dirs: list[Path]
) -> tuple[Path, Path, str, bool]:
    """Decide what to publish + where `.published.json` lives + its key.

    Thin wrapper over the single source of truth in anton
    (`anton.publish_access.resolve_publish_target`); cowork supplies its own
    container dirs so the metadata-climb is bounded to `.anton/artifacts/` roots.

    `container_dirs` is required: the org path passes the artifact's own root,
    and a desktop path passes the scan of its scope
    (`_scan_artifact_dirs(scope=...)`), which only sees the desktop layout.

    Returns (publish_target, published_dir, published_key, is_fullstack).

    A doc (cowork.docs) is shared as its rendered page, doc.html, never as the
    JSON its metadata names as the primary. So every route that shares a doc's
    folder, re-publishes it, or reads how it is shared addresses the page, as
    the doc's own Share menu does.
    """
    target, published_dir, published_key, is_fullstack = _anton_resolve_publish_target(artifact, container_dirs)
    if is_doc_primary(published_key) and is_doc_folder(published_dir):
        return published_dir / DOC_HTML, published_dir, DOC_HTML, False
    return target, published_dir, published_key, is_fullstack


def _shared_publish_token() -> str:
    # This token belongs to the operator-configured publisher of a standalone
    # server. A desktop hand-off selects the account's deployment instead.
    if app_secret.held_handoff() is not None:
        return ""
    return _secret_str(get_app_settings().publish_token).strip()


def uses_shared_publish_token(scope: TenantScope | None) -> bool:
    """Whether this publish goes through COWORK_PUBLISH_TOKEN: the key
    _resolve_publish_endpoint substitutes outside org mode. The org path
    mints a turn key instead (artifact_workspace._owner_publish_context)."""
    org = scope is not None and scope.org_mode
    return not org and bool(_shared_publish_token())


def _resolve_publish_endpoint(settings) -> tuple[str, str]:
    """Resolve the desktop's launch-pinned publisher, or the standalone publisher.

    In standalone mode publishing follows the env the provider points at: a custom OpenAI-compatible
    MindsHub endpoint (dev/staging) wins over the default minds_url (prod) and
    authenticates with that provider's own key — so pointing the provider at
    dev/staging publishes there too. api key is "" when the chosen provider has none.

    A non-blank ``COWORK_PUBLISH_TOKEN`` (AppSettings.publish_token) replaces
    that key on every provider. A self-hosted publisher then never takes the
    model key, which the agent's code holds as its own OPENAI_API_KEY on a
    MindsHub endpoint. Under COWORK_CODE_SANDBOX=landlock, anton's launcher
    passes no COWORK_* name to the agent's code (`anton.core.backends.sandbox`),
    so the token stays out of it too.

    Resolution order for the publish base URL (first non-empty wins):
      1. ``ANTON_PUBLISH_URL`` env var — an operator/dev override that trumps
         the stored setting (the DB row would otherwise shadow env; see
         SettingService, which passes DB rows as init kwargs);
      2. the ``publish_url`` setting;
      3. the host derived from the active provider endpoint.

    A result on the retired 4nton.ai host becomes the prod publish host
    (`normalize_publish_url`): a saved setting may still name it.

    A self-hosted server never derives one: without 1. or 2. it answers
    ``("", "")`` and callers refuse with ``PublishUrlMissing``, taking a page
    down included: the link a publish record names is no opt-in.
    """
    desktop = desktop_minds_credentials(settings=settings)
    if desktop is not None:
        origin, key = desktop
        return publish_url_for_desktop_origin(origin=origin), key

    env_publish_url = os.environ.get("ANTON_PUBLISH_URL", "").strip()
    if not env_publish_url and not settings.publish_url and get_app_settings().deployment_kind == "self-hosted":
        return "", ""
    oai_host = (urlparse(settings.openai_base_url or "").hostname or "").lower()
    if oai_host.startswith("api") and oai_host.endswith(".mindshub.ai"):
        endpoint = settings.openai_base_url
        api_key = _secret_str(provider_api_key(settings, Provider.OPENAI_COMPATIBLE))
    else:
        endpoint, api_key = settings.minds_url, _secret_str(settings.minds_api_key)
    api_key = _shared_publish_token() or api_key
    publish_url = normalize_publish_url(
        env_publish_url or settings.publish_url or publish_url_for_endpoint(endpoint)
    )
    return publish_url, api_key


def list_publishable(*, scope: TenantScope | None) -> dict:
    settings = get_user_settings()
    history = _history_for_read(scope=scope)
    publish_url, api_key = _resolve_publish_endpoint(settings)
    return {
        "artifacts": html_artifacts(scope=scope),
        "publishReady": bool(api_key),
        "publishUrl": publish_url,
        "history": history[:40],
    }


# _normalize_emails / _resolve_access now live in anton.publish_access (single
# source of truth) and are imported at the top of this module.


def is_publishable_static(target: Path, artifacts_base: Path) -> bool:
    """A non-fullstack target publishes only when it is artifact content (not
    README, a generation input or a revision copy) of a kind that becomes a
    page: HTML, Markdown, or a file shown as a page of its own (ENG-4687)."""
    suffix = target.suffix.lower()
    return (
        suffix in PUBLISHABLE_STATIC_SUFFIXES or suffix in PUBLISHABLE_FILE_SUFFIXES
    ) and not is_non_content_path(target, artifacts_base)


def _renders_to_page(target: Path) -> bool:
    """Whether *target* publishes as a page rendered from it, not as itself:
    Markdown, and a file that isn't a web page (ENG-4687)."""
    suffix = target.suffix.lower()
    return suffix == ".md" or suffix in PUBLISHABLE_FILE_SUFFIXES


def _render_to_page(target: Path, out_dir: Path, *, background: bool = False) -> Path:
    """The page *target* publishes as, written to ``out_dir/index.html``."""
    if target.suffix.lower() == ".md":
        return _render_markdown_to_html(target, out_dir, background=background)
    return _render_file_to_html(target, out_dir, background=background)

# What Share and the agent's publish tool report for a full-stack artifact when
# the publish URL is not MindsHub's service (`is_mindshub_publish_url`).
FULLSTACK_PUBLISH_UNSUPPORTED = (
    "Full-stack apps can't be shared from this deployment. Its publishing "
    "service accepts HTML and Markdown artifacts only."
)

# Self-contained page wrapper for rendered Markdown. No external assets so
# the published bundle is a single index.html the viewer serves standalone.
# Styled to match Anton's dashboards (GitHub-dark palette + system fonts —
# see anton's generated reports) so a published doc looks of-a-piece with
# the dashboards/reports Anton produces, just tuned for long-form reading
# (comfortable column width + line-height).
_MD_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #0d1117; --bg2: #161b22; --bg3: #21262d;
    --border: #30363d; --text: #e6edf3; --muted: #8b949e;
    --accent: #58a6ff;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; background: var(--bg); color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.7; font-size: 16px; -webkit-font-smoothing: antialiased;
  }}
  .doc {{ max-width: 820px; margin: 0 auto; padding: 56px 24px 96px; }}
  h1, h2, h3, h4, h5 {{ line-height: 1.3; margin: 1.8em 0 0.6em; font-weight: 600; }}
  h1 {{ font-size: 2em; margin-top: 0; padding-bottom: 0.3em; border-bottom: 1px solid var(--border); letter-spacing: -0.4px; }}
  h2 {{ font-size: 1.5em; padding-bottom: 0.3em; border-bottom: 1px solid var(--border); }}
  h3 {{ font-size: 1.25em; }}
  p, ul, ol, blockquote, table, pre {{ margin: 0 0 1.1em; }}
  ul, ol {{ padding-left: 1.5em; }}
  li {{ margin: 0.3em 0; }}
  a {{ color: var(--accent); text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  strong {{ color: #fff; }}
  code {{ font-family: ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, monospace;
          font-size: 0.88em; background: var(--bg3); padding: 0.2em 0.4em; border-radius: 6px; }}
  pre {{ background: var(--bg2); border: 1px solid var(--border); padding: 16px; border-radius: 10px; overflow: auto; }}
  pre code {{ background: none; padding: 0; }}
  blockquote {{ margin-left: 0; padding: 0.2em 1em; color: var(--muted); border-left: 3px solid var(--accent); }}
  table {{ border-collapse: collapse; width: 100%; font-size: 0.95em; }}
  th, td {{ border: 1px solid var(--border); padding: 8px 13px; text-align: left; }}
  th {{ background: var(--bg2); font-weight: 600; }}
  tr:nth-child(even) td {{ background: rgba(255, 255, 255, 0.02); }}
  hr {{ border: none; border-top: 1px solid var(--border); margin: 2em 0; }}
  img {{ max-width: 100%; border-radius: 8px; }}
</style>
</head>
<body>
<main class="doc">
{body}
</main>
</body>
</html>
"""


# The line boundaries str.splitlines uses, so the title scan finds the same
# first heading without building a list of every line.
_LINE = re.compile(r"[^\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]*")


def _markdown_title(md_path: Path, md_text: str) -> str:
    """Page <title>: the first ATX `# ` heading if present, else the filename."""
    for line in _LINE.finditer(md_text):
        stripped = line.group().strip()
        if stripped.startswith("# "):
            return stripped[2:].strip() or md_path.stem
    return md_path.stem


# The most of a Markdown file publish reads. Python-Markdown renders an
# ordinary 2 MiB report in about 3 s on one fast core, leaving room for a
# replica's slower one inside the conversion's 30 s; real agent-written
# reports stay far below it. Measured with scripts/measure_export_capacity.py
# in the server's image at docker --cpus=1 --memory=1g: a 2 MiB report's page
# renders in 4.0 s and peaks at 123 MiB in the conversion process, under its
# 640 MiB org limit, while the server adds 18 MiB; 32 KB of "[a][" is refused
# at the 30 s wall clock.
PUBLISH_MARKDOWN_MAX_BYTES = 2 * 1024 * 1024


class _KeptPage(NamedTuple):
    page: bytes
    size: int


class _RenderedPages:
    """Pages publish rendered, and texts whose render the conversion stopped, by content digest.

    The "changed since publish" check renders a page each time it lists an
    edited artifact, so one render per edit serves every listing until the
    next, and one stopped render isn't run again by the next listing. Pages
    are kept as UTF-8, so each counts the bytes it holds (as a str, one emoji
    would make every character four bytes), least recently used out first.
    Listings run in several threads, so every read and write takes the lock.
    """

    def __init__(self, *, max_bytes: int, max_refused: int) -> None:
        self._max_bytes = max_bytes
        self._max_refused = max_refused
        self._pages: OrderedDict[str, _KeptPage] = OrderedDict()
        self._held_bytes = 0
        self._refused: OrderedDict[str, None] = OrderedDict()
        self._lock = threading.Lock()

    def page(self, key: str) -> bytes | None:
        with self._lock:
            kept = self._pages.get(key)
            if kept is None:
                return None
            self._pages.move_to_end(key)
            return kept.page

    def keep(self, key: str, page: bytes) -> None:
        size = len(page)
        if size > self._max_bytes:
            return
        with self._lock:
            if key in self._pages:
                return
            self._pages[key] = _KeptPage(page=page, size=size)
            self._held_bytes += size
            while self._held_bytes > self._max_bytes:
                _key, dropped = self._pages.popitem(last=False)
                self._held_bytes -= dropped.size

    def was_refused(self, key: str) -> bool:
        with self._lock:
            return key in self._refused

    def refuse(self, key: str) -> None:
        with self._lock:
            self._refused[key] = None
            self._refused.move_to_end(key)
            while len(self._refused) > self._max_refused:
                self._refused.popitem(last=False)


_RENDERED_PAGES = _RenderedPages(max_bytes=8 * 1024 * 1024, max_refused=256)


def _read_markdown(md_path: Path) -> str:
    """The file's text as ``Path.read_text`` reads it, refused past ``PUBLISH_MARKDOWN_MAX_BYTES``.

    The bound is checked on the bytes, before any decoding or copy.
    """
    with md_path.open("rb") as source:
        data = source.read(PUBLISH_MARKDOWN_MAX_BYTES + 1)
    if len(data) > PUBLISH_MARKDOWN_MAX_BYTES:
        raise MarkdownNotPublishable(MARKDOWN_TOO_LARGE_MESSAGE)
    return io.TextIOWrapper(io.BytesIO(data), encoding="utf-8", errors="replace").read()


def _render_markdown_to_html(md_path: Path, out_dir: Path, *, background: bool = False) -> Path:
    """Render a Markdown file to a standalone ``index.html`` in ``out_dir``.

    Returns the path to the generated file, which is what we hand to
    ``anton.publisher.publish`` (it zips it as index.html and serves it as a
    web page). The original ``.md`` is never modified — the registry and
    publish history still key off it, not this temp file.

    Python-Markdown runs in the export's conversion process
    (``cowork.services.export_runner``), which the server kills past its time
    or memory limit, so a hostile file can't hold the server. Raises
    ``MarkdownNotPublishable`` for a file past the bound or one the process
    stopped, ``MarkdownRenderBusy`` while another conversion runs, and
    ``MarkdownConversionFailed`` for one that failed. A *background* render,
    the "changed since publish" check, refuses at once a text whose render
    was stopped before; a person's publish always tries again.
    """
    md_text = _read_markdown(md_path)
    title = _markdown_title(md_path, md_text)
    key = hashlib.sha256(f"{title}\0{md_text}".encode()).hexdigest()
    page = _RENDERED_PAGES.page(key)
    if page is None:
        if background and _RENDERED_PAGES.was_refused(key):
            raise MarkdownNotPublishable(MARKDOWN_NOT_CONVERTED_MESSAGE)
        try:
            body = _publish_markdown_body(md_text)
        except MarkdownNotPublishable:
            _RENDERED_PAGES.refuse(key)
            raise
        page = _MD_HTML_TEMPLATE.format(title=_html.escape(title), body=body).encode("utf-8")
        _RENDERED_PAGES.keep(key, page)
    out_path = out_dir / "index.html"
    # As text, so the file's line endings stay the platform's, as before.
    out_path.write_text(page.decode("utf-8"), encoding="utf-8")
    return out_path


PUBLISH_FILE_MAX_BYTES = 25 * 1024 * 1024


def _render_file_to_html(path: Path, out_dir: Path, *, background: bool = False) -> Path:
    """Render a file that isn't a web page to a standalone ``index.html`` in ``out_dir`` (ENG-4687).

    The page shows what the file says and links to the file, which is copied
    beside it under ``published_file_name``, so the publisher bundles it and
    the link downloads it. Like ``_render_markdown_to_html``: the original is
    never modified, the page renders in the conversion process
    (``cowork.services.file_page``), and one render per version of the file
    serves every "changed since publish" check. Raises ``FileNotPublishable``
    for a file past the bound or one the conversion refused or stopped,
    ``MarkdownRenderBusy`` while another conversion runs, and
    ``FileConversionFailed`` for one that failed.
    """
    with path.open("rb") as source:
        data = source.read(PUBLISH_FILE_MAX_BYTES + 1)
    if len(data) > PUBLISH_FILE_MAX_BYTES:
        raise FileNotPublishable(FILE_TOO_LARGE_MESSAGE)
    suffix = path.suffix.lower()
    viewer_base = _document_viewer_base()
    key = hashlib.sha256(
        b"file\0" + f"{suffix}\0{path.name}\0{viewer_base}\0".encode() + data
    ).hexdigest()
    page = _RENDERED_PAGES.page(key)
    if page is None:
        if background and _RENDERED_PAGES.was_refused(key):
            raise FileNotPublishable(FILE_NOT_CONVERTED_MESSAGE)
        try:
            body = _publish_file_body(data, suffix=suffix, name=path.name, viewer_base=viewer_base)
        except FileNotPublishable:
            _RENDERED_PAGES.refuse(key)
            raise
        page = _MD_HTML_TEMPLATE.format(title=_html.escape(path.stem), body=body).encode("utf-8")
        _RENDERED_PAGES.keep(key, page)
    out_path = out_dir / "index.html"
    out_path.write_text(page.decode("utf-8"), encoding="utf-8")
    (out_dir / published_file_name(path.name)).write_bytes(data)
    return out_path


# A MindsHub publish host's first label, `api` or `view`, becomes `cowork` for
# the Cowork web app beside it: view.mindshub.ai is beside cowork.mindshub.ai,
# api.staging.mindshub.ai beside cowork.staging.mindshub.ai, and a PR
# environment's view-pr-cowork-<n>.dev.mindshub.ai beside
# cowork-pr-cowork-<n>.dev.mindshub.ai.
# Each segment is one separator then letters and digits, so a host has exactly
# one way to match (no backtracking over runs of "-").
_PUBLISH_HOST_LABEL = re.compile(r"^(?:api|view)((?:[.-][a-z0-9]+)*)\.mindshub\.ai$")


def document_viewer_base(*, web_origin: str, publish_url: str, override: str = "") -> str:
    """Where a shared document page loads the viewer's scripts from, or "" (ENG-4687).

    *override* (``COWORK_DOCUMENT_VIEWER_URL``) wins. A page published to
    MindsHub's own service (``is_mindshub_publish_url``) loads it from the
    Cowork web app of that host's environment, so the page and the viewer
    always come from the same environment, whatever the server's own settings
    name. Otherwise the server's Cowork web app (``COWORK_WEB_ORIGIN``,
    *web_origin*); with neither, pages of the file's text alone.
    """
    if override:
        base = override if override.endswith("/") else override + "/"
    else:
        beside = None
        if is_mindshub_publish_url(publish_url):
            host = (urlparse(normalize_publish_url(publish_url)).hostname or "").lower()
            beside = _PUBLISH_HOST_LABEL.match(host)
        if beside:
            origin = f"https://cowork{beside.group(1)}.mindshub.ai"
        elif web_origin.startswith("https://"):
            origin = web_origin.rstrip("/")
        else:
            return ""
        base = origin + DOCUMENT_VIEWER_PATH
    return base if re.match(VIEWER_BASE_PATTERN, base) else ""


def _document_viewer_base() -> str:
    """Where this server's shared document pages load the viewer from (ENG-4687,
    ``file_page.document_viewer_base``), or "" for pages of text alone."""
    # The viewer is an addition to a page that reads on its own, so settings
    # that can't be read give that page, never a failed publish.
    try:
        publish_url, _api_key = _resolve_publish_endpoint(get_user_settings())
        web_origin = get_app_settings().draft_frame_origin()
    except Exception as exc:  # noqa: BLE001
        logger.warning("shared document pages: no viewer, settings unreadable (%s)", type(exc).__name__)
        return ""
    return document_viewer_base(
        web_origin=web_origin,
        publish_url=publish_url,
        override=(launch_value("COWORK_DOCUMENT_VIEWER_URL") or "").strip(),
    )


def _publish_file_body(data: bytes, *, suffix: str, name: str, viewer_base: str = "") -> str:
    """The page body ``file_page`` renders for a file, in a conversion process."""
    from cowork.services.artifact_export import conversion_limits
    from cowork.services.export_runner import (
        ConversionBusy,
        ConversionError,
        ConversionOverrun,
        convert_in_child,
    )

    try:
        conversion = convert_in_child(
            request=PublishFileRequest(suffix=suffix, name=name[:255], viewer_base=viewer_base),
            source=data,
            limits=conversion_limits(org_mode=_org_mode()),
        )
    except ConversionBusy as exc:
        raise MarkdownRenderBusy() from exc
    except ConversionOverrun as exc:
        raise FileNotPublishable(FILE_NOT_CONVERTED_MESSAGE) from exc
    except ConversionError as exc:
        raise FileConversionFailed() from exc
    return conversion.data.decode("utf-8")


def _publish_markdown_body(md_text: str) -> str:
    """The page body Python-Markdown renders for *md_text*, in a conversion process."""
    from cowork.services.artifact_export import conversion_limits
    from cowork.services.export_runner import (
        ConversionBusy,
        ConversionError,
        ConversionOverrun,
        convert_in_child,
    )

    try:
        conversion = convert_in_child(
            request=PublishMarkdownRequest(),
            source=md_text.encode("utf-8"),
            limits=conversion_limits(org_mode=_org_mode()),
        )
    except ConversionBusy as exc:
        raise MarkdownRenderBusy() from exc
    except ConversionOverrun as exc:
        raise MarkdownNotPublishable(MARKDOWN_NOT_CONVERTED_MESSAGE) from exc
    except ConversionError as exc:
        raise MarkdownConversionFailed() from exc
    return conversion.data.decode("utf-8")


def kept_access(entry: Any, *, org_mode: bool) -> ArtifactAccessRequest:
    """The access a re-publish that isn't a person's save keeps (live sync, autopublish, an update):
    the entry's mode and password. A website entry is kept as a website without the owner's
    confirmation, so the upload service keeps it only where its own row already says website
    (_upload_access). In MindsHub mode a restricted entry doesn't say who the rule shares with, so
    this names nobody and publish_artifact takes all of it from MindsHub's rule (_plan_access);
    ``owner_only`` keeps a rule that names nobody restricted to its owner, never public. The pod can
    write the entry, so in MindsHub mode publish_artifact checks the mode this builds before
    anything uploads: one that isn't restricted while MindsHub still holds a rule, or one wider than
    the sharing the owner last chose (cowork.services.artifact_owner_choice), is refused
    (AccessModeChanged). Elsewhere the entry is the record (anton's access_from_owner_side)."""
    publisher_access = access_from_owner_side(entry)
    if org_mode and publisher_access.get("mode") == AccessMode.RESTRICTED:
        # The entry's audience fields aren't the record here, so they are
        # neither kept nor read.
        return ArtifactAccessRequest(mode=AccessMode.RESTRICTED, owner_only=True)
    return ArtifactAccessRequest.of_publisher(publisher_access)


def default_publish_access(
    access: ArtifactAccessRequest | None,
    password: str | None,
    *,
    report_id: str | None,
    previous: Any,
    scope: TenantScope | None,
) -> ArtifactAccessRequest | None:
    """The access a publish gets: the one it names (or a legacy bare
    password), else what a re-publish of a live page kept, else owner-only. A
    page taken down (Stop sharing) keeps its report_id for the same URL, but
    comes back like a first publish, not with the access it had. A shared
    publish token has no owner to let in, so an owner-only first publish
    through it is refused (AccessChoiceRequired)."""
    taken_down = isinstance(previous, dict) and previous.get("published") is False
    first_publish = report_id is None or taken_down
    if access is None and not password:
        access = (
            OWNER_ONLY_ACCESS
            if first_publish
            else kept_access(previous, org_mode=scope is not None and scope.org_mode)
        )
    names_only_the_owner = (
        access is not None and access.restricted and access.owner_only and not access.allowed_emails
    )
    if first_publish and names_only_the_owner and uses_shared_publish_token(scope):
        raise AccessChoiceRequired()
    return access


class AccessPlan(NamedTuple):
    """One publish's access (_plan_access)."""

    # What anton's publisher is given, as anton's resolve_access answers it,
    # and the versions it sends.
    effective_access: dict[str, Any]
    pwd_version: int
    access_version: int
    # What the entry stores: the mode, the password and the versions, and
    # outside MindsHub mode who a restricted rule shares with.
    owner_side: dict
    # Who the restricted rule shares with after this publish, as far as this
    # server knows; None for a publish that isn't restricted.
    audience: ArtifactRule | None
    # The team and people lists this publish changes, for
    # sync_team_audience to write.
    changes: AudienceChanges


def _plan_access(
    password: str | None,
    access: ArtifactAccessRequest | None,
    previous: Any,
    *,
    stored: ArtifactRule | None,
) -> AccessPlan:
    """anton's resolve_access, with the org audience around it. ``access``
    reaches anton in its publisher's shape here, once (for_publisher).

    In MindsHub mode ``stored`` is the artifact's rule as MindsHub stores it,
    read for every restricted publish (publish_artifact): the one record of
    who the artifact is shared with. A restricted publish takes each of the
    emails, the org flag, the teams and the people from ``access`` when it
    names it, else from ``stored``. So a re-publish that isn't a person's save
    (kept_access) sends what the rule holds and writes no team or person, and
    a team MindsHub dropped from the rule when it was deleted is never sent
    back. Only a team or people list that differs from the stored one is
    written (``changes``), and that bumps the version, as a changed email
    list does. The version is judged against what the rule holds, never
    against the entry, which keeps the mode, the password and the versions
    only.

    Outside MindsHub mode, and for a publish that isn't restricted,
    ``stored`` is None: the entry is the record anton's publisher keeps, and
    teams and people don't apply. Teams or people alone are restricted to
    them, never public (for_publisher).
    """
    from cowork.services.artifact_access import ArtifactRule

    prev_restricted = isinstance(previous, dict) and previous.get("mode") == AccessMode.RESTRICTED
    if stored is not None and access is not None and access.restricted:
        # Each audience field the access leaves out (None) is the rule's.
        access = access.model_copy(update={
            field.value: getattr(stored, field) for field in AudienceField if getattr(access, field) is None
        })
        if prev_restricted:
            previous = {
                **previous,
                PUBLISHER_EMAILS_FIELD: stored.allowed_emails,
                AudienceField.ORG_ALLOWED: stored.org_allowed,
                PUBLISHER_OWNER_ONLY_FIELD: not stored.allowed_emails and not stored.org_allowed,
            }
    effective_access, pwd_version, access_version, owner_side = _resolve_access(
        password, for_publisher(access), previous
    )
    if owner_side.get("mode") != AccessMode.RESTRICTED:
        return AccessPlan(
            effective_access, pwd_version, access_version, owner_side, None, AudienceChanges()
        )
    if stored is None or access is None:
        audience = ArtifactRule(
            org_allowed=bool(owner_side.get(AudienceField.ORG_ALLOWED)),
            allowed_emails=list(owner_side.get(PUBLISHER_EMAILS_FIELD) or []),
            allowed_team_ids=[],
            allowed_user_ids=[],
        )
        return AccessPlan(
            effective_access, pwd_version, access_version, owner_side, audience, AudienceChanges()
        )
    named = {field.value: [str(v) for v in getattr(access, field) or []] for field in ORG_AUDIENCE_FIELDS}
    audience = ArtifactRule(
        org_allowed=bool(owner_side.get(AudienceField.ORG_ALLOWED)),
        allowed_emails=list(owner_side.get(PUBLISHER_EMAILS_FIELD) or []),
        principal_roles=stored.principal_roles,
        **named,
    )
    # Roles only the owner's save names (publish_artifact refuses them on any
    # other publish), checked again against the audience this publish leaves,
    # and written only when they differ from what the rule holds.
    roles = (
        checked_roles(SharedKind.ARTIFACT, access.roles, principals=audience.principals())
        if access.roles is not None
        else None
    )
    if roles is not None:
        audience = audience.model_copy(update={"principal_roles": roles})
    changes = AudienceChanges(
        **{field: values for field, values in named.items() if set(values) != set(getattr(stored, field))},
        principal_roles=roles if roles is not None and roles != stored.roles() else None,
    )
    if changes and prev_restricted:
        # A changed audience or role invalidates the viewer grants already
        # issued, as a changed email list does.
        access_version = max(access_version, (previous.get("access_version", 0) or 0) + 1)
    owner_side = {
        **{k: v for k, v in owner_side.items() if k not in ENTRY_AUDIENCE_FIELDS},
        "access_version": access_version,
    }
    return AccessPlan(effective_access, pwd_version, access_version, owner_side, audience, changes)


def _rule_key(canonical_key: str | None, entry: Any) -> str:
    """The key an artifact's rule is stored under: its identity, else, for a
    legacy loose file with none, the key the upload service gave the publish
    ``entry`` records. The one source of that key, for the first key a
    re-publish checks (_prior_rule_keys) and for every write after it. A
    read of who a loose file is shared with never asks the entry's key
    (_audience_rule_keys), since the pod can write the entry."""
    if canonical_key:
        return canonical_key
    return str(entry.get("artifact_key") or "") if isinstance(entry, dict) else ""


def _prior_rule_keys(canonical_key: str | None, entry: Any) -> list[str]:
    """Every key a rule the last publish left could sit under: _rule_key's
    pick, then each key ``entry`` recorded for that publish (``artifact_key``
    and the lambda's ``lambda_artifact_key``) when it differs. The pod can
    write metadata.json, which moves _rule_key's pick, but not the rule the
    MindsHub already holds. Empty when none is known."""
    recorded = (
        [str(entry.get(field) or "") for field in ("artifact_key", "lambda_artifact_key")]
        if isinstance(entry, dict)
        else []
    )
    return [key for key in dict.fromkeys([_rule_key(canonical_key, entry), *recorded]) if key]


def _report_rule_key(entry: Any, *, owner_user_id: str | None) -> str:
    """The id the rule of the report ``entry`` records was stored under
    before the report had a stable id: ``<user_dir>/<report_id>``, with
    ``user_dir`` the upload service's folder for the owner
    (LEGACY_RULE_USER_DIR_CHARS). A report published restricted then, and
    not published since, still has its rule there, and an entry written
    then records no key for it. "" when the owner's id isn't a UUID, or the
    entry names no report in the upload service's form
    (REPORT_ID_PATTERN), or the id is longer than MindsHub takes
    (MAX_ARTIFACT_ID_CHARS). The upload service refuses to publish a report
    of another form, MindsHub holds no rule under an id that long, and the
    pod can write the report_id, so asking about one gains nothing and can
    fail the read."""
    from cowork.services.mindshub_client import canonical_uuid

    report_id = entry.get("report_id") if isinstance(entry, dict) else None
    owner = canonical_uuid(owner_user_id) if owner_user_id else None
    if not isinstance(report_id, str) or not REPORT_ID_PATTERN.fullmatch(report_id) or owner is None:
        return ""
    key = f"{hashlib.md5(owner.encode()).hexdigest()[:LEGACY_RULE_USER_DIR_CHARS]}/{report_id}"
    return key if len(key) <= MAX_ARTIFACT_ID_CHARS else ""


def _audience_rule_keys(canonical_key: str | None, entry: Any, *, owner_user_id: str | None) -> list[str]:
    """The keys a read of who the artifact is shared with asks MindsHub
    about, in order: the artifact's identity, then the report's id from
    before stable ids (_report_rule_key). The first rule held under them is
    the one the artifact is shared with, so a report whose rule hasn't moved
    off its old id yet is read as shared with that rule's audience. A loose
    file has no identity, and this server sends the upload service no key
    for it, so the upload service keeps its rule under the report's id. The
    old id names the report this publish uploads to, and MindsHub moves that
    rule's audience only to the stable id first published as that report.
    Never a key the entry recorded, a loose file's ``artifact_key``
    included: the pod can write those, and a rule under one may be another
    artifact's, whose audience would then be sent as this one's."""
    keys = [canonical_key or "", _report_rule_key(entry, owner_user_id=owner_user_id)]
    return [key for key in dict.fromkeys(keys) if key]


def _held_rule_keys(canonical_key: str | None, entry: Any, *, owner_user_id: str | None) -> list[str]:
    """Every key a rule could sit under that a re-publish checks before it
    goes ahead, in order: _prior_rule_keys, then the report's id from before
    stable ids (_report_rule_key). Any rule held under them refuses a
    re-publish that isn't restricted (_access_mode_refusal), and the access
    route shows it for such an entry (rule_held_over_entry), so a key an
    agent writes here adds a refusal, never an audience a publish sends.
    The old id never makes a page the entry names no key for checkable,
    because an agent can write the entry's report_id."""
    keys = [*_prior_rule_keys(canonical_key, entry), _report_rule_key(entry, owner_user_id=owner_user_id)]
    return [key for key in dict.fromkeys(keys) if key]


def _access_mode_refusal(
    canonical_key: str | None, entry: Any, *, reuses_report: bool, scope: TenantScope
) -> Literal["rule_held", "no_rule_key"] | None:
    """Why a re-publish in MindsHub mode that isn't a person's save and
    isn't restricted must not go ahead (AccessModeChanged), or None. The
    MindsHub holds a rule under one of the keys it checks
    (_held_rule_keys), the keys the last publish could have left it under
    and the report's id from before stable ids: ``rule_held``. Or the
    publish reuses a page the entry names no key for (_prior_rule_keys), so
    no rule can be read: ``no_rule_key``. A failed read raises."""
    if not _prior_rule_keys(canonical_key, entry):
        return "no_rule_key" if reuses_report else None
    if _held_rule(_held_rule_keys(canonical_key, entry, owner_user_id=scope.user_id), scope) is not None:
        return "rule_held"
    return None


def _audience_refusal(
    canonical_key: str | None, entry: Any, *, scope: TenantScope
) -> Literal["rule_of_another_page"] | None:
    """Why a restricted re-publish that isn't a person's save must not go
    ahead (AccessModeChanged), or None. ``entry`` says the page was last
    published under another key than the artifact's, and the rule under the
    artifact's key differs from the page's own: it belongs to the page the
    artifact published before, whose audience the owner never gave this one.
    A failed read raises."""
    if not canonical_key or not isinstance(entry, dict):
        return None
    if canonical_key in (entry.get("artifact_key"), entry.get("lambda_artifact_key")):
        return None
    held = _held_rule([canonical_key], scope)
    if held is None or held == _stored_rule([_report_rule_key(entry, owner_user_id=scope.user_id)], scope):
        return None
    return "rule_of_another_page"


def _choice_key_to_narrow(canonical_key: str | None, entry: Any, scope: TenantScope) -> str:
    """The key an owner's save narrows their recorded choice under before it
    uploads: the one the save records under (_rule_key), else, while nothing
    is recorded there, the report's id from before stable ids
    (_report_rule_key), where a page published without the artifact's
    identity keeps its choice until this save moves it."""
    from cowork.services.artifact_owner_choice import read_owner_choice

    key = _rule_key(canonical_key, entry)
    if read_owner_choice(keys=[key], scope=scope) is not None:
        return key
    return _report_rule_key(entry, owner_user_id=scope.user_id) or key


def _held_rule(keys: list[str], scope: TenantScope) -> ArtifactRule | None:
    """The first rule MindsHub holds under ``keys``, in order, or
    None when it holds none. A failed read raises, a 409 for a key
    MindsHub binds to another owner or holds for repair included: the
    rule there may be this artifact's."""
    for key in keys:
        rule = _read_rule(key, scope)
        if rule is not None:
            return rule
    return None


def _authorization_key(
    published_dir: Path, published_key: str, artifacts_base: Path, project_id: str | None,
    scope: TenantScope | None,
) -> str | None:
    """One identity spans private drafts, published versions, and comments:
    the artifact's, from the metadata in its root folder. The page the
    artifact publishes can sit in a subfolder of it. Any other file in a
    subfolder has no identity, like a legacy loose file, and keeps the
    service-generated key (None): under the artifact's key, sharing that file
    would replace who the artifact's own page is shared with."""
    from cowork.services.artifact_identity import artifact_key, ensure_full_id
    from cowork.services.artifact_rename import artifact_root, is_artifacts_page

    # The page's own folder is used unresolved, so ensure_full_id still
    # refuses a linked one.
    root = published_dir
    if not (published_dir / "metadata.json").is_file():
        root = artifact_root(published_dir, artifacts_base)
        if root is None or not is_artifacts_page(root, published_dir, published_key, artifacts_base):
            return None
    artifact_id, _metadata = ensure_full_id(root)
    if scope is not None and scope.org_mode:
        from cowork.services.artifact_authorization_identity import publish_authorization_key

        return publish_authorization_key(
            artifact_id, artifacts_base, root.name, project_id, scope
        )
    return artifact_key(artifact_id)


def _read_rule(rule_key: str, scope: TenantScope) -> ArtifactRule | None:
    """The artifact's rule as MindsHub stores it under ``rule_key``
    (read_artifact_access), or None when it holds none, as for an artifact
    with no key yet or a key MindsHub refuses as an artifact id
    (mindshub_artifact_id): the pod can write the keys an entry records,
    and MindsHub holds no rule under such a key but answers its read with a
    400. A failed read raises, so a publish never guesses who it shares
    with."""
    from cowork.services.artifact_access import read_artifact_access

    artifact_id = mindshub_artifact_id(rule_key)
    if not artifact_id:
        return None
    return read_artifact_access(
        artifact_id=artifact_id, scope=scope, owner_user_id=str(scope.user_id or "")
    )


def _stored_rule(keys: list[str], scope: TenantScope) -> ArtifactRule:
    """Who the artifact is shared with: the first rule MindsHub holds under
    ``keys`` (_held_rule), else nobody but the owner."""
    from cowork.services.artifact_access import ArtifactRule

    rule = _held_rule(keys, scope)
    return ArtifactRule.nobody() if rule is None else rule


def stored_rule_keys(
    artifact: Path, *, artifacts_base: Path, scope: TenantScope, project_id: str | None
) -> list[str]:
    """The keys stored_artifact_rule reads ``artifact``'s rule under
    (_audience_rule_keys), from its .published.json entry and its identity.
    The file store half of that read, so a caller can run it on the file
    store's threads and ask MindsHub (stored_rule_under) elsewhere."""
    _target, published_dir, published_key, _is_fullstack = _resolve_publish_target(
        artifact, container_dirs=[artifacts_base]
    )
    previous = _load_published_map(published_dir).get(published_key)
    canonical_key = _authorization_key(published_dir, published_key, artifacts_base, project_id, scope)
    return _audience_rule_keys(canonical_key, previous, owner_user_id=scope.user_id)


def stored_rule_under(keys: list[str], scope: TenantScope) -> ArtifactRule:
    """stored_artifact_rule's MindsHub half: the rule held under ``keys``
    (stored_rule_keys), else nobody but the owner."""
    return _stored_rule(keys, scope)


def stored_artifact_rule(
    artifact: Path, *, artifacts_base: Path, scope: TenantScope, project_id: str | None
) -> ArtifactRule:
    """Who ``artifact`` is shared with, as MindsHub's rule stores it, read
    under the artifact's identity and then its report's id from before
    stable ids (_audience_rule_keys), the keys the publish plans against.
    So a report whose rule still sits under its old id is checked and shown
    with that rule's audience, and a member re-saving their own artifact
    already shared with everyone keeps it so. What the access route checks
    a save against and shows; .published.json never says it in MindsHub
    mode."""
    keys = stored_rule_keys(artifact, artifacts_base=artifacts_base, scope=scope, project_id=project_id)
    return stored_rule_under(keys, scope)


def held_rule_keys_over_entry(
    artifact: Path, *, artifacts_base: Path, scope: TenantScope, project_id: str | None
) -> list[str]:
    """The keys rule_held_over_entry reads ``artifact``'s rule under
    (_held_rule_keys), from its live .published.json entry and its identity;
    none for no live entry. The file store half of that read, so a caller
    can run it on the file store's threads and ask MindsHub (held_rule_under)
    elsewhere."""
    _target, published_dir, published_key, _is_fullstack = _resolve_publish_target(
        artifact, container_dirs=[artifacts_base]
    )
    entry = _load_published_map(published_dir).get(published_key)
    if not isinstance(entry, dict) or not entry.get("published", True):
        return []
    canonical_key = _authorization_key(published_dir, published_key, artifacts_base, project_id, scope)
    return _held_rule_keys(canonical_key, entry, owner_user_id=scope.user_id)


def held_rule_under(keys: list[str], scope: TenantScope) -> ArtifactRule | None:
    """rule_held_over_entry's MindsHub half: the first rule held under
    ``keys`` (held_rule_keys_over_entry), or None."""
    return _held_rule(keys, scope)


def rule_held_over_entry(
    artifact: Path, *, artifacts_base: Path, scope: TenantScope, project_id: str | None
) -> ArtifactRule | None:
    """The rule MindsHub holds for ``artifact`` under a key its live
    .published.json entry's last publish could have left it under, or the
    report's id from before stable ids (_held_rule_keys, the keys
    _access_mode_refusal reads before a re-publish), or None: for no live
    entry, or no rule. The access route
    reads it for an entry that isn't restricted. Only a restricted publish
    leaves a rule in MindsHub mode, so a rule held there means the pod
    rewrote the entry's mode after the owner's last save, and the rule, not
    the entry, says who the artifact is shared with. A failed read raises."""
    keys = held_rule_keys_over_entry(artifact, artifacts_base=artifacts_base, scope=scope, project_id=project_id)
    return held_rule_under(keys, scope)


# Marks a publish history item written since publishes ask before sending
# a connection's credentials.
_APPROVAL_CHECKED = "approvalChecked"


class _ApprovalTarget(NamedTuple):
    """The folder a full-stack publish's connection approvals belong to."""

    published_dir: Path
    # What the publish uploads, as publish history names it.
    publish_target: Path
    artifact_key: str
    # The folder's .published.json entry; None for a page that isn't this owner's.
    entry: Any
    scope: TenantScope | None


def _last_publish(*, publish_target: Path, report_id: str, scope: TenantScope | None) -> dict[str, Any] | None:
    """The newest item of this server's publish history (state.json, which
    the agent's code can't write, unlike the entry) for the page
    ``publish_target`` went live as under ``report_id``."""
    artifact = str(publish_target)
    for item in _history_for_read(scope=scope):
        if isinstance(item, dict) and item.get("artifact") == artifact and item.get("reportId") == report_id:
            return item
    return None


def _last_published_at(target: _ApprovalTarget) -> float | None:
    """When this server last published the target as the live page its
    entry names, before publishes asked for approval, from its own publish
    history (_last_publish). None when the entry isn't a live page, the
    history no longer holds that publish, or the publish already asked."""
    entry = target.entry
    if not isinstance(entry, dict) or entry.get("published") is False:
        return None
    report_id = entry.get("report_id")
    if not isinstance(report_id, str) or not report_id:
        return None
    item = _last_publish(publish_target=target.publish_target, report_id=report_id, scope=target.scope)
    if item is None or item.get(_APPROVAL_CHECKED):
        return None
    try:
        return datetime.fromisoformat(str(item["publishedAt"])).timestamp()
    except (KeyError, ValueError):
        return None


def _inherited_connections(target: _ApprovalTarget, saved: list[DatasourceKey]) -> frozenset[DatasourceKey]:
    """The saved connections a page published before approvals were asked
    for keeps without asking: all of them, while metadata.json is unchanged
    since this server last published the page, since that publish sent the
    same credentials (one saved only after it is the exception). Otherwise
    none, and the person is asked."""
    if not saved:
        return frozenset()
    try:
        metadata = (target.published_dir / "metadata.json").lstat()
    except OSError:
        return frozenset()
    if not stat.S_ISREG(metadata.st_mode):
        return frozenset()
    published_at = _last_published_at(target)
    if published_at is None or metadata.st_mtime > published_at:
        return frozenset()
    return frozenset(saved)


class _Connections(NamedTuple):
    """One folder's connections as a full-stack publish sees them (_pending_connections)."""

    # Saved and allowed: the allow-list AllowedDataVault gets.
    sendable: frozenset[DatasourceKey]
    # Saved and not allowed, as metadata.json writes them: asked for first.
    pending: list[DatasourceKey]
    # Allowed in this request or inherited, not yet stored: a publish records them.
    unrecorded: frozenset[DatasourceKey]

    def with_pending_approved(self) -> _Connections:
        """As they are once the person allowed sending the pending ones."""
        added = frozenset(self.pending)
        return _Connections(sendable=self.sendable | added, pending=[], unrecorded=self.unrecorded | added)


def _pending_connections(
    target: _ApprovalTarget, *, approved: frozenset[DatasourceKey] | None, vault
) -> _Connections:
    """The connections metadata.json names, split by approval. A named
    connection the vault lacks has no credentials to send, so it is neither
    pending nor recorded as approved. A folder with no stored approval whose
    entry shows it published before inherits its connections
    (_inherited_connections)."""
    saved = [key for key in declared_datasources(target.published_dir) if is_saved(vault, *key)]
    stored = stored_approvals(
        artifact_key=target.artifact_key, artifact_dir=target.published_dir, scope=target.scope
    )
    inherited = frozenset() if stored else _inherited_connections(target, saved)
    unrecorded = (frozenset(approved or ()) | inherited) & frozenset(saved)
    allowed = stored | unrecorded
    return _Connections(
        sendable=allowed & frozenset(saved),
        pending=[key for key in saved if key not in allowed],
        unrecorded=unrecorded,
    )


def _datasource_vault(
    target: _ApprovalTarget, *, approved: frozenset[DatasourceKey] | None
) -> AllowedDataVault:
    """The vault a full-stack publish hands anton: only connections the
    person approved for this folder. Raises DatasourceApprovalRequired, before
    anything is uploaded, while metadata.json names a saved one they haven't."""
    source = vault_for_scope(target.scope)
    found = _pending_connections(target, approved=approved, vault=source)
    if found.pending:
        raise DatasourceApprovalRequired(
            datasource_labels(source, found.pending), artifact_slug=target.published_dir.name
        )
    return _allowed_vault(target, found, source=source)


def _allowed_vault(target: _ApprovalTarget, found: _Connections, *, source) -> AllowedDataVault:
    """The vault holding only ``found``'s sendable connections, once the new
    approvals among them are recorded."""
    if found.unrecorded:
        # Kept when the upload fails: the person approved sending them.
        record_approval(
            artifact_key=target.artifact_key,
            artifact_dir=target.published_dir,
            datasources=found.unrecorded,
            scope=target.scope,
        )
    return AllowedDataVault(source=source, allowed=found.sendable)


def _publish_ask(
    plan: AccessPlan,
    *,
    title: str,
    page: str,
    publish_target: Path,
    is_app: bool,
    files: tuple[str, ...],
    report_id: str | None,
    connections: _Connections | None,
    source,
    scope: TenantScope | None,
) -> PublishAsk:
    """What a publish planned as ``plan`` would do, for a person to allow (cowork.services.publish_approval)."""
    replaces = _last_publish(publish_target=publish_target, report_id=report_id, scope=scope) if report_id else None
    sent = sorted(connections.with_pending_approved().sendable) if connections is not None else []
    return PublishAsk(
        title=title,
        page=page,
        is_app=is_app,
        files=files,
        mode=AccessMode(plan.owner_side.get("mode", AccessMode.PUBLIC)),
        audience=plan.audience,
        password=plan.effective_access.get("password"),
        shared_account=uses_shared_publish_token(scope),
        report_id=report_id,
        replaces=str(replaces.get("url") or "") or None if replaces is not None else None,
        connections=tuple(
            PublishConnection.model_validate(item) for item in (datasource_labels(source, sent) if sent else [])
        ),
        new_connections=connections is not None and bool(connections.pending),
    )


def pending_datasources(raw_path: str, *, scope: TenantScope | None) -> list[dict[str, str]]:
    """The connections a publish of this artifact would send credentials for
    without the person's approval yet, for the publish dialog. Empty for
    anything but a full-stack app."""
    found = desktop_artifact_and_base(raw_path, scope=scope)
    publish_target, published_dir, published_key, is_fullstack = _resolve_publish_target(
        found.artifact, container_dirs=[found.artifacts_base]
    )
    if not is_fullstack:
        return []
    artifact_key = _authorization_key(published_dir, published_key, found.artifacts_base, None, scope)
    if not artifact_key:
        return []
    target = _ApprovalTarget(
        published_dir=published_dir,
        publish_target=publish_target,
        artifact_key=artifact_key,
        entry=_load_published_map(published_dir).get(published_key),
        scope=scope,
    )
    vault = vault_for_scope(scope)
    pending = _pending_connections(target, approved=None, vault=vault).pending
    return datasource_labels(vault, pending) if pending else []


CONFIRMED_BY_OWNER_FIELD = "confirmed_by_owner"


def _refuse_a_website(
    *, scope: TenantScope | None, owner_save: bool, is_fullstack: bool, project_id: str | None, artifact_slug: str,
) -> None:
    """Raise WebsiteRefused for a website publish this server never sends:
    outside MindsHub mode (only its publish key can carry one), for a
    full-stack artifact, or as the owner's save while websites are off here.
    Any other website publish goes to the upload service, which keeps a
    website only where its own access row already says so."""
    if scope is None or not scope.org_mode:
        code = WEBSITE_REQUIRES_PUBLISH_KEY_CODE
    elif is_fullstack:
        code = WEBSITE_NOT_SUPPORTED_CODE
    elif owner_save and not get_app_settings().artifact_websites_enabled():
        code = WEBSITE_NOT_ENABLED_CODE
    else:
        return
    logger.warning(
        "Refused a website publish before upload",
        extra={
            "event": "artifact_website_refused",
            "reason": code,
            **log_context(project_id=project_id, artifact_slug=artifact_slug),
        },
    )
    raise WebsiteRefused(code)


def _upload_access(effective_access: dict[str, Any], *, owner_save: bool) -> dict[str, Any]:
    """The access block anton's publisher sends. Only the owner's own save of
    a website carries CONFIRMED_BY_OWNER_FIELD, which lets the upload service
    create a website; every other publish goes without it, whatever reached
    this far."""
    access = {key: value for key, value in effective_access.items() if key != CONFIRMED_BY_OWNER_FIELD}
    if owner_save and access.get("mode") == AccessMode.WEBSITE:
        access[CONFIRMED_BY_OWNER_FIELD] = True
    return access


def _link_title_for_publish(
    titles: AntonTitles, publish_target: Path, published_dir: Path, published_key: str, artifacts_base: Path, publish_url: str,
) -> tuple[Path | None, str | None]:
    """(artifact root, link title) to send with this publish; (None, None)
    when no title goes out. The title is optional: a failed lookup never
    fails the publish."""
    from cowork.services.artifact_rename import artifact_link_title, artifact_root

    if not titles.publish_takes_title or not is_mindshub_publish_url(publish_url):
        return None, None
    try:
        root = artifact_root(publish_target, artifacts_base)
        if root is None:
            return None, None
        return root, artifact_link_title(root, published_dir, published_key, artifacts_base)
    except Exception:
        logger.warning("Could not read the artifact's link title", exc_info=True)
        return None, None


def _send_link_title(titles: AntonTitles, report_id: str, title: str, **kwargs) -> bool:
    """Best effort: the next rename, turn end or publish retries a failure.
    Whether the title was sent."""
    if titles.set_title is None:
        return False
    try:
        # Runs holding the publication owner and the artifact lock: bound it.
        titles.send(report_id, title, timeout=10, **kwargs)
    except Exception:
        logger.warning("Could not update the link title after a publish", exc_info=True)
        return False
    return True


def publish_artifact(
    artifact: Path,
    *,
    artifacts_base: Path,
    api_key: str,
    publish_url: str,
    password: str | None = None,
    access: ArtifactAccessRequest | None = None,
    scope: TenantScope | None = None,
    project_id: str | None = None,
    background: bool = False,
    notify: ShareNotify | None = None,
    stored: ArtifactRule | None = None,
    owner_save: bool = False,
    notices: list[ShareNotice] | None = None,
    job_budget_s: float | None = None,
    on_job_accepted: Callable[[dict], None] | None = None,
    approved_datasources: frozenset[DatasourceKey] | None = None,
    approval: PublishApproval | None = None,
    app_writes_only: bool = False,
) -> dict:
    """Zip an artifact and upload it, returning its public URL.

    A *background* publish, one no person asked for (autopublish), refuses at
    once a Markdown page whose render the conversion process stopped before.

    `artifact` is the artifact folder or a single legacy loose file (loose-HTML /
    chat-bubble / the Utilities per-page list); `_resolve_publish_target`
    normalizes both. `artifacts_base` is the container root that bounds its
    metadata-climb.

    `api_key`/`publish_url` come from the caller: desktop resolves them from the
    active provider (see `desktop_publish_context`), the org path mints a
    per-reconciliation turn key. That distinction is load-bearing - the upload
    lambda takes `owner_keycloak_id` from the token and folds md5(user_id)[:9]
    into the URL, so the key decides who owns the published artifact.

    `scope` selects the connector vault the publisher reads datasource secrets
    from; in org mode it is per member, so an unscoped lookup would resolve to
    the shared namespace root. Optional because the loose-file and Markdown paths carry no
    datasources at all, and because `vault_for_scope` fail-closes on an org
    deployment when it is missing - a caller that forgets it gets an error, not
    another org's secrets.

    `job_budget_s` caps how long an asynchronously accepted publish (server
    202) is polled; defaults to anton's. `on_job_accepted` is
    anton's callback, invoked with the 202 body the moment the server accepts
    the job, so a caller that abandons the thread on its own timeout can tell
    "upload still in flight" from "job accepted, still polling".

    `project_id` is the artifact's project; required in organization mode,
    where the owner lookup is keyed by it.

    `approved_datasources` is what the person approved in this action (the
    chat card or the publish dialog). A full-stack publish sends credentials
    only of connections approved for the artifact's folder, this action's
    included; it raises DatasourceApprovalRequired before uploading while
    metadata.json names any other saved one.

    `approval` is set only by a caller that asks a person before a publish
    someone else could open (a Factory agent's turn). Once this publish's
    access and connections are known, and before anything is uploaded or
    recorded, it raises PublishApprovalRequired unless `approval` covers all
    of it. That one approval includes the connections, so
    DatasourceApprovalRequired isn't raised and `approved_datasources` isn't
    read. None asks nothing more than that.

    `app_writes_only` is set only by the republish that follows a shared
    doc's edits by itself (cowork.docs.republish). It raises
    DocChangedOutsideApp before anything is uploaded when the doc, its page,
    its name, a file its page shows or, without an `approval`, who can open
    it isn't what the app itself last wrote (cowork.services.app_written).
    Any other publish of a doc is a person's. Once its upload is out, all of
    it counts as the app's own. One that fails leaves what waited waiting.

    `access` is who the publish opens the artifact for, under MindsHub's
    names (ArtifactAccessRequest): a person's save of the Share dialog as
    they chose it, what the desktop publish route or the agent's publish
    tool was asked for, or what kept_access rebuilds from the entry for a
    live sync, an autopublish or an update. It becomes anton's publisher's
    shape once, at the call into anton's resolve_access (_plan_access).

    `notify` is set only for a person's own save of the Share dialog with
    "Notify people" chosen: the individuals it added, by id and by address.
    MindsHub emails them (those the saved rule names); the write that carries
    the list is this server's post-publish write of the rule
    (sync_team_audience), made for a restricted MindsHub-mode share even
    without teams or people by id, so people added by address alone are
    emailed too. Every other publish (live sync, autopublish, a retry) leaves
    it None.

    `notices` collects the share notice MindsHub was asked to email, once
    that request is made, so the access route can push the same people
    (cowork.services.push.hooks.artifact_shared).

    `stored` is the artifact's rule the access route already read under the
    publish lock to check this save, so the save reads the rule once and is
    planned against the rule it was checked against. Every other caller
    leaves it None, and a restricted publish in MindsHub mode reads the rule
    itself.

    `owner_save` is True only for a person's own save of the Share dialog
    (PUT /access), whose access is what they chose. Any other publish in
    MindsHub mode (live sync, autopublish) takes its mode from the
    .published.json entry, which the pod can write. One that isn't
    restricted reads the rule first, under the artifact's identity and under
    each key the entry recorded. While MindsHub still holds one, the entry's
    mode changed after the owner's last save, and a re-publish of a page the
    entry names no key for can't be checked: either is refused
    (AccessModeChanged) and logged before anything is uploaded.

    A website publish is refused here outside MindsHub mode, for a full-stack
    artifact, and as the owner's save while COWORK_ARTIFACT_WEBSITES is off
    (_refuse_a_website). Only the owner's save sends confirmed_by_owner
    (_upload_access).

    In MindsHub mode the owner's save also records the mode it publishes in
    (cowork.services.artifact_owner_choice), where the pod can't write, and
    every other publish is checked against that record before anything
    uploads: one wider than the owner's choice is refused the same way. The
    save narrows the record before its upload, and puts back what it
    narrowed when MindsHub's upload service refuses it before writing
    anything (_refused_before_writing).
    """
    # Checked first, before anything that needs a credential: every publish
    # path -- the agent's tool, the desktop endpoint, the owner's access
    # change, autopublish -- ends here, so this is the one place a comparison
    # side is kept from sharing anything.
    from cowork.services.projects import path_in_comparison_sandbox

    if path_in_comparison_sandbox(artifacts_base):
        raise ComparisonPublishRefused(
            "Publishing is turned off while models are being compared. The user can "
            "publish this after continuing with this side as a task; do not try again here."
        )
    if scope is not None and scope.org_mode and project_id is None:
        raise ValueError("publish_artifact requires project_id in organization mode")
    if not api_key:
        raise ValueError("Publishing requires an API key")

    publish_target, published_dir, published_key, is_fullstack = _resolve_publish_target(
        artifact, container_dirs=[artifacts_base]
    )
    if not is_fullstack and not is_publishable_static(publish_target, artifacts_base):
        raise ValueError(
            "Only web pages, Markdown, PDF, Word, Excel, PowerPoint, CSV and text artifact content can be published"
        )
    is_doc = published_key == DOC_HTML and is_doc_folder(published_dir)
    # An organization's docs republish through a queue, which keeps no digests.
    kept_doc = is_doc and (scope is None or not scope.org_mode)
    # The digest of the doc file the page is rendered from.
    rendered: str | None = None
    if is_doc:
        # A doc's page follows its edits a moment later (cowork.docs.writer): send the latest.
        try:
            rendered = refresh_page(published_dir)
        except DocError as exc:
            if exc.code == "busy" and not owner_save:
                raise DocBeingSaved("This doc is being saved; try again in a moment.") from exc
            # A doc that no longer loads is shared as its last page, and so is a busy one
            # its owner saves the access of: that must not wait, it may be closing the link.
            logger.warning("could not refresh a doc's page before publishing it (%s)", exc.code,
                           extra={"artifact_slug": published_dir.name})
    from cowork.services.artifact_rename import artifact_root

    # The page can sit in a subfolder; its metadata, its revisions and the
    # card's mtime are the whole artifact's. A loose file has no artifact.
    artifact_dir = artifact_root(publish_target, artifacts_base) or published_dir
    # Every publish path ends here, so this is the one place a widget is kept
    # from going live or being shared; the routes also refuse it up front.
    if _in_widget_folder(published_dir, artifacts_base):
        raise WidgetPublishRefused()
    # anton bundles files from this folder by path. A file there with a second
    # name, such as a hard link a cell made to the project's `.anton/.env`,
    # would publish that file's current content on every publish.
    hard_linked = _a_hard_linked_file(published_dir)
    if hard_linked is not None:
        raise ValueError(
            "Can't publish an artifact holding a file with a second name (a hard link): "
            f"{hard_linked.relative_to(published_dir)}"
        )
    # Refuse before anything is built: `anton.publisher.publish` puts the
    # artifact's datasource credentials, in plaintext, in the body of a
    # full-stack upload, and a service that can't run the app would receive
    # them only to answer 400.
    if is_fullstack and not is_mindshub_publish_url(publish_url):
        raise ValueError(FULLSTACK_PUBLISH_UNSUPPORTED)
    def refuse_website(resolved: ArtifactAccessRequest | None) -> None:
        if resolved is not None and resolved.mode == AccessMode.WEBSITE:
            _refuse_a_website(
                scope=scope, owner_save=owner_save, is_fullstack=is_fullstack,
                project_id=project_id, artifact_slug=artifact_dir.name,
            )

    refuse_website(access)
    # Roles are the owner's own save's to set, in MindsHub mode: no other
    # publish (live sync, autopublish, Publish changes, the desktop) sends
    # them, so none can raise a role.
    if access is not None and access.roles is not None and (
        not owner_save or scope is None or not scope.org_mode
    ):
        raise ValueError(ROLES_OWNER_SAVE_ONLY)

    try:
        from anton.publisher import (
            PUBLISH_JOB_BUDGET_S, ArtifactOwnedByOtherUserError, PublishJobFailed, PublishJobTimeout,
            StatePublishBlocked, publish,
        )
    except Exception as exc:
        raise PublisherUnavailable("Anton publisher is unavailable") from exc

    ssl_verify = publisher_request_ssl_verify()
    from cowork.services.artifact_owner_choice import (
        OwnerChoice,
        narrow_before_save,
        record_owner_choice,
        republish_widening,
    )
    from cowork.services.published_page_ownership import PageClaim, publication_owner

    # The revision of the files about to be bundled, read before the bundle
    # is built so it names what goes live (ENG-4595). Never raises.
    from cowork.services.artifact_revisions import published_head_revision_id

    published_revision_id = published_head_revision_id(artifact_dir)

    with publication_owner(
        publish_target, published_dir=published_dir, publish_url=publish_url, scope=scope,
    ) as ownership:
        if kept_doc and rendered is not None:
            rendered = _note_sending(published_dir, rendered)
        published_json = published_dir / ".published.json"
        published_map: dict[str, Any] = {}
        if published_json.is_file():
            try:
                published_map = json.loads(published_json.read_text(encoding="utf-8"))
            except Exception:
                published_map = {}
        previous = published_map.get(published_key)
        report_id = previous.get("report_id") if isinstance(previous, dict) else None
        # The link this publish replaces with a new one, when no owner record
        # names its page: that page stays live with the old content.
        replaced_link: str | None = None
        # Whether MindsHub took the request to email the people this save
        # added: None when it asked nobody.
        notified: bool | None = None
        if ownership is not None:
            previous_url = previous.get("url", "") if isinstance(previous, dict) else ""
            claim = ownership.claim(report_id, url=previous_url)
            if claim is not PageClaim.OWNED:
                if claim is PageClaim.NO_OWNER_RECORD and previous_url and previous.get("published", True):
                    replaced_link = previous_url
                report_id = None
                previous = None

        # Before anything reads `access`: whether it is restricted decides
        # which org checks run below.
        access = default_publish_access(
            access, password, report_id=report_id, previous=previous, scope=scope
        )
        # A republish without an access keeps the entry's mode, which can be a
        # website: the gate applies to the mode the publish resolves to.
        refuse_website(access)
        if access is not None and access.mode == AccessMode.WEBSITE:
            if not owner_save and _website_refusal_remembered(published_dir, previous):
                logger.warning(
                    "Skipped a website re-publish the upload service refused",
                    extra={
                        "event": "artifact_website_refused",
                        "reason": WEBSITE_REQUIRES_OWNER_CODE,
                        **log_context(project_id=project_id, artifact_slug=artifact_dir.name),
                    },
                )
                raise WebsiteRefused(WEBSITE_REQUIRES_OWNER_CODE, remembered=True)
        canonical_artifact_key = _authorization_key(published_dir, published_key, artifacts_base, project_id, scope)
        from cowork.services.artifact_rename import anton_titles, artifact_name, link_shows, link_title

        # The artifact's name, sent once and compared after the upload: a
        # rename while a long upload runs is sent right after it.
        titles = anton_titles()
        title_root, sent_title = _link_title_for_publish(
            titles, publish_target, published_dir, published_key, artifacts_base, publish_url,
        )
        datasource_vault = None
        datasource_target = datasource_source = connections = None
        if is_fullstack:
            if not canonical_artifact_key:
                raise ValueError("A full-stack artifact needs its metadata to publish")
            datasource_target = _ApprovalTarget(
                published_dir=published_dir,
                publish_target=publish_target,
                artifact_key=canonical_artifact_key,
                # None when the page isn't this owner's (the claim above).
                entry=previous,
                scope=scope,
            )
            if approval is None:
                datasource_vault = _datasource_vault(datasource_target, approved=approved_datasources)
            else:
                # Read once here. The ask below names them, and only what it
                # named is recorded and sent.
                datasource_source = vault_for_scope(scope)
                connections = _pending_connections(datasource_target, approved=None, vault=datasource_source)
        org_scope = scope if scope is not None and scope.org_mode else None
        restricted = access is not None and access.restricted
        refusal = None
        if org_scope is not None and not owner_save:
            refusal = (
                _audience_refusal(canonical_artifact_key, previous, scope=org_scope)
                if restricted
                else _access_mode_refusal(
                    canonical_artifact_key, previous, reuses_report=report_id is not None, scope=org_scope
                )
            )
        if refusal is not None:
            logger.warning(
                "Refused a re-publish that could open the page to people its owner didn't choose",
                extra={
                    "event": "artifact_access_mode_changed",
                    "reason": refusal,
                    **log_context(project_id=project_id, artifact_slug=artifact_dir.name),
                },
            )
            raise AccessModeChanged()

        # Resolve the effective access (mode + version) from the request and the
        # prior publish. Versions bump only when the password / restricted list
        # changed so previously issued viewer grants invalidate. In MindsHub
        # mode who a restricted publish shares with starts from the artifact's
        # rule as MindsHub stores it: the one the caller read for this
        # save, else read here. A failed read fails the publish.
        if org_scope is None or not restricted:
            stored = None
        elif stored is None:
            stored = _stored_rule(
                _audience_rule_keys(canonical_artifact_key, previous, owner_user_id=org_scope.user_id), org_scope
            )
        plan = _plan_access(password, access, previous, stored=stored)
        files = (
            _bundled_files(publish_target, is_fullstack=is_fullstack) if approval is not None or kept_doc else {}
        )
        if approval is not None:
            ask = _publish_ask(
                plan,
                title=sent_title or link_title(artifact_name(artifact_dir)) or artifact_dir.name,
                # An app goes out as a folder, not as one file of it.
                page=f"{published_dir.name}/{'' if is_fullstack else published_key}",
                is_app=is_fullstack,
                files=tuple(files),
                publish_target=publish_target,
                report_id=report_id,
                connections=connections,
                source=datasource_source,
                scope=scope,
            )
            if not approval.covers(ask=ask):
                raise PublishApprovalRequired(ask)
            if connections is not None:
                datasource_vault = _allowed_vault(
                    datasource_target, connections.with_pending_approved(), source=datasource_source,
                )
        sent_name = _name_part(published_dir) if kept_doc else {}
        sent_files = _file_parts(published_dir, files) if kept_doc else {}
        if kept_doc and app_writes_only:
            # An approval already compares who the page opens for. Without an entry the page would go out as a new one,
            # which is no digest's.
            sharing = {} if approval is not None else {
                app_written.SHARING_PART: shared_with(previous) if isinstance(previous, dict) else "",
            }
            _refuse_changed_doc(published_dir, rendered=rendered, parts={**sent_name, **sent_files, **sharing})
        owner_side = plan.owner_side
        # Who the rule shares with: the plan's, then MindsHub's answer
        # to this publish's write, if it makes one.
        audience = plan.audience
        # The sharing the owner chose, recorded where the pod can't write
        # (cowork.services.artifact_owner_choice). Any other re-publish is
        # judged by the mode it resolved to, against the narrowest choice
        # recorded under a key its rule could sit under, and refused before
        # anything is uploaded when it would open the artifact wider. The
        # owner's own save narrows the record before the upload, records its
        # choice once the upload is live, and puts back what it narrowed when
        # MindsHub's upload service refuses it before writing anything.
        chosen = (
            OwnerChoice(
                access_mode=AccessMode(owner_side.get("mode", AccessMode.PUBLIC)), published=True
            )
            if org_scope is not None
            else None
        )
        if chosen is not None and not owner_save:
            widened = republish_widening(
                keys=[
                    *_prior_rule_keys(canonical_artifact_key, previous),
                    _report_rule_key(previous, owner_user_id=org_scope.user_id),
                ],
                mode=chosen.access_mode,
                scope=org_scope,
            )
            if widened is not None:
                logger.warning(
                    "Refused a re-publish that would open the artifact wider than its owner chose",
                    extra={
                        "event": "artifact_access_mode_changed",
                        "reason": widened.value,
                        **log_context(project_id=project_id, artifact_slug=artifact_dir.name),
                    },
                )
                raise AccessModeChanged()
        # Markdown, and a file that isn't a web page (ENG-4687), render to a
        # throwaway index.html that we hand to the publisher; `.html` and
        # fullstack publish their real target directly.
        # `publish_target` stays the original artifact so the registry, history,
        # and unpublish all key off the file the user actually sees.
        publish_source = publish_target
        md_tmp_dir: tempfile.TemporaryDirectory | None = None
        try:
            if not is_fullstack and _renders_to_page(publish_target):
                md_tmp_dir = tempfile.TemporaryDirectory(prefix="cowork-md-publish-")
                publish_source = _render_to_page(
                    publish_target, Path(md_tmp_dir.name), background=background
                )

            # Narrowed after the render, so a render that fails leaves the
            # record as it was.
            narrowing = (
                narrow_before_save(
                    key=_choice_key_to_narrow(canonical_artifact_key, previous, org_scope),
                    chosen=chosen,
                    scope=org_scope,
                )
                if chosen is not None and owner_save
                else None
            )
        except BaseException:
            # From the upload on, the finally below removes the rendered page.
            if md_tmp_dir is not None:
                md_tmp_dir.cleanup()
            raise

        title_kwargs = {"title": sent_title} if titles.publish_takes_title else {}
        title_kwargs |= multi_file_kwargs(publish)
        try:
            result = publish(
                publish_source,
                api_key=api_key,
                report_id=report_id,
                publish_url=publish_url,
                ssl_verify=ssl_verify,
                access=_upload_access(plan.effective_access, owner_save=owner_save),
                access_version=plan.access_version,
                pwd_version=plan.pwd_version,
                artifact_key=canonical_artifact_key,
                # Resolve datasource secrets from cowork's own vault
                # (`~/.cowork/data-vault`), not anton's default
                # (`~/.anton/data_vault`) — otherwise secrets are missed and
                # the published artifact has no DB connection in the cloud.
                # Scoped: in org mode the vault is per member, and an
                # unscoped lookup would resolve to the shared namespace root.
                vault=datasource_vault
                if datasource_vault is not None
                else AllowedDataVault(source=vault_for_scope(scope), allowed=frozenset()),
                # While the password is unchanged anton re-sends the hash stored
                # here, so a content-only re-publish keeps viewers' password grants.
                previous_access=previous if isinstance(previous, dict) else None,
                job_budget_s=PUBLISH_JOB_BUDGET_S if job_budget_s is None else job_budget_s,
                on_job_accepted=on_job_accepted,
                **title_kwargs,
            )
        except ArtifactOwnedByOtherUserError as exc:
            # Not a failure to log or wrap: the upload service holds this
            # report_id for another account.
            _restore_after_refused_save(
                narrowing=narrowing, exc=exc, publish_url=publish_url, scope=org_scope,
                project_id=project_id, artifact_slug=artifact_dir.name,
            )
            raise PublishOwnedByOtherUser() from exc
        except Exception as exc:
            # Before classify_upload_error, which raises the typed refusal.
            _restore_after_refused_save(
                narrowing=narrowing, exc=exc, publish_url=publish_url, scope=org_scope,
                project_id=project_id, artifact_slug=artifact_dir.name,
            )
            if isinstance(exc, PublishJobTimeout) and exc.report_id and report_id is None:
                _keep_timed_out_report(
                    exc.report_id,
                    ownership=ownership,
                    published_json=published_json,
                    published_map=published_map,
                    published_key=published_key,
                    artifact_key=canonical_artifact_key,
                    owner_side=owner_side,
                )
            try:
                upload_error = classify_upload_error(exc, publish_url=publish_url)
            except WebsiteRefused as refused:
                if refused.code == WEBSITE_REQUIRES_OWNER_CODE:
                    _remember_website_refusal(published_dir, previous)
                raise
            logger.exception("Publishing failed")
            # A 401's text ("Invalid token") says less than the credentials advice below.
            if (
                upload_error is not None
                and upload_error.error
                and 400 <= upload_error.status < 500
                and upload_error.status != 401
            ):
                raise PublishRejected(f"Publishing failed: {_clip(upload_error.error)}") from exc
            # Only network/HTTP failures get the "Connection failed" framing — a
            # gateway timeout (e.g. a fullstack artifact whose deps take too long
            # to install remotely) or a server-side 5xx reads very differently to
            # the user than an auth rejection, but neither applies to a local
            # failure (e.g. reading the artifact's files to zip it) that happened
            # before any request went out. urllib.error HTTPError is a URLError
            # subclass, so this covers both.
            if isinstance(exc, urllib.error.URLError):
                from anton.minds_client import describe_minds_connection_error

                headline, advice = describe_minds_connection_error(exc)
                raise PublishRejected(f"Publishing failed. {headline} {advice}") from exc
            # These texts come from the upload service or anton, never local paths.
            if isinstance(exc, (StatePublishBlocked, PublishJobFailed, PublishJobTimeout)) or _is_bundle_refusal(exc):
                raise PublishRejected(f"Publishing failed: {exc}") from exc
            raise RuntimeError(f"Publishing failed: {exc}") from exc
        finally:
            if md_tmp_dir is not None:
                md_tmp_dir.cleanup()

        with _website_refusals_lock:
            _website_refusals.pop(str(published_dir), None)
        # Owner-side state for the next publish, stored in the entry below and
        # never part of the response.
        password_hash = result.pop("password_hash", None)
        view_url = result.get("view_url", "")
        returned_report_id = result.get("report_id", "")
        if ownership is not None:
            try:
                ownership.record(returned_report_id)
            except Exception:
                if report_id is None:
                    # A new page went live with no record and no local entry;
                    # keep the orphaned_publish prefix.
                    logger.warning(
                        "orphaned_publish identifier=%s url=%s reason=owner_record_failed",
                        returned_report_id, view_url,
                    )
                raise
        echoed_key = _lambda_artifact_key(result)
        if returned_report_id:
            history_item = {
                "artifact": str(publish_target),
                "artifactName": published_key,
                "url": view_url,
                "reportId": returned_report_id,
                "publishedAt": _utc_now_iso(),
                # This publish asked before it sent any credentials, so it
                # passes none on (_last_published_at).
                _APPROVAL_CHECKED: True,
            }
            # Owner-side only: .published.json never enters the bundle. `owner_side`
            # carries `mode` (+ `access_password`/`pwd_version` for password, or
            # `emails`/`org_allowed`/`access_version` for restricted; in
            # MindsHub mode `access_version` alone, since who a restricted rule shares
            # with is MindsHub's rule's to say), and always
            # `requires_password` for back-compat with older readers. Password mode
            # also keeps the `password_hash` anton sent, handed back as
            # `previous_access` on the next publish.
            entry: dict[str, Any] = {
                "report_id": returned_report_id,
                "url": view_url,
                # The lambda's echo, else the key cowork sent. Comment routing reads
                # `lambda_artifact_key` below, not this field.
                "artifact_key": result.get("artifact_key") or canonical_artifact_key or "",
                # The lambda's raw echo, or "" from an older lambda that sends none.
                # Decides which scope the published page uses for comments; see
                # services/comments_scope. Deliberately NOT merged with the field
                # above, whose canonical fallback would read as an echo.
                "lambda_artifact_key": echoed_key,
                "last_md5": result.get("md5", ""),
                # Snapshot of the artifact's content mtime at publish time — the
                # cheap gate for the `modified` badge (see card_for_folder). Uses
                # the SAME basis as the card's `mtime` so the comparison is exact.
                "published_mtime": _content_mtime(artifact_dir),
                # The revision this publish put live, so the viewer can show
                # what a later draft changed against it (ENG-4595). None for a
                # folder with no editable source.
                "published_revision_id": published_revision_id,
                "published": True,
                # The address above is the one the upload service hands out
                # now: its link where it has one. An entry without this field
                # predates the check, and autopublish publishes it once more
                # so an address from before the artifact hosts becomes the
                # app's link (artifact_autopublish.has_current_link).
                "link_checked": True,
                **owner_side,
            }
            if password_hash:
                entry["password_hash"] = password_hash
            if app_secret.held_handoff() is not None:
                entry["publisher_origin"] = publish_url
            if sent_title is not None:
                # The title the link was given, so a turn end skips an unchanged name.
                entry["link_title"] = sent_title
            published_map[published_key] = entry
            _write_published_map(published_json, published_map)
            if sent_title is not None:
                link_shows(title_root, sent_title)
            if kept_doc:
                app_written.record(published_dir, {**sent_files, app_written.SHARING_PART: shared_with(entry)})
            if kept_doc and rendered is not None:
                try:
                    _count_as_sent(published_dir, sent_name)
                except (DocError, OSError):
                    logger.warning("could not remember what a doc's publish sent", exc_info=True,
                                   extra={"artifact_slug": published_dir.name})
            # The person allowed the name the ask showed, so a publish that
            # asked leaves a later rename to the next one, and so does one
            # that sends only what the app wrote.
            if sent_title is not None and approval is None and not app_writes_only:
                # The page is known to be the artifact's own: re-read the name only.
                current_title = link_title(artifact_name(title_root))
                if current_title and current_title != sent_title and _send_link_title(
                    titles, returned_report_id, current_title, artifact_key=canonical_artifact_key,
                    api_key=api_key, publish_url=publish_url, ssl_verify=ssl_verify,
                ):
                    entry["link_title"] = current_title
                    _write_published_map(published_json, published_map)
                    link_shows(title_root, current_title)
            if chosen is not None and owner_save:
                record_owner_choice(
                    key=_rule_key(canonical_artifact_key, entry),
                    replaces=_report_rule_key(entry, owner_user_id=org_scope.user_id),
                    choice=chosen,
                    scope=org_scope,
                    # "Only me": other members of its project don't see it
                    # in the app either (ENG-4943).
                    owner_only=(
                        chosen.access_mode is AccessMode.RESTRICTED
                        and audience is not None
                        and audience.names_nobody
                    ),
                )
            recipients = (
                notify_within(notify, audience)
                if notify and org_scope is not None and audience is not None
                else ShareNotify()
            )
            notice = (
                share_notice(published_dir, published_key, view_url, recipients=recipients)
                if recipients
                else None
            )
            notified = None if notice is None else True
            if plan.changes:
                # Only a restricted publish in MindsHub mode plans changes.
                assert org_scope is not None and audience is not None
                echoed = sync_team_audience(
                    artifact_id=_rule_key(canonical_artifact_key, entry), scope=org_scope,
                    access_version=plan.access_version, changes=plan.changes, notice=notice,
                )
                # Roles an answer leaves out stay the plan's.
                audience = audience.model_copy(update=echoed.model_dump(exclude_unset=True))
            elif notice is not None:
                # No teams or people changed, so the lambda's write was the
                # whole change; this one only asks MindsHub to email the
                # people the save added. Best effort: the share itself
                # already stands.
                assert org_scope is not None and audience is not None
                try:
                    echoed = sync_team_audience(
                        artifact_id=_rule_key(canonical_artifact_key, entry), scope=org_scope,
                        access_version=plan.access_version, changes=AudienceChanges(), notice=notice,
                    )
                    audience = audience.model_copy(update=echoed.model_dump(exclude_unset=True))
                except Exception:
                    notified = False
                    logger.warning(
                        "Could not ask MindsHub to notify the people an artifact was shared with",
                        exc_info=True,
                    )
            # Only a request MindsHub took: the access route pushes the same people.
            if notified and notices is not None:
                notices.append(notice)
            _record_publish(history_item, scope=scope)

        if scope is not None and scope.org_mode:
            # Org comment routing never reads the record, so only the echo can
            # point the renderer at the scope the published page uses.
            response_key = echoed_key or canonical_artifact_key or ""
        else:
            # The card's key: desktop routing finds the cloud scope in the record.
            response_key = canonical_artifact_key or echoed_key
        unapproved = (
            datasource_labels(datasource_vault.source, datasource_vault.refused)
            if datasource_vault is not None and datasource_vault.refused
            else []
        )
        return ArtifactPublishResult(
            url=view_url,
            access_mode=AccessMode(owner_side.get("mode", AccessMode.PUBLIC)),
            access_protected=bool(owner_side.get("requires_password")),
            artifact_key=response_key or "",
            unapproved_datasources=unapproved,
            replaced_link=replaced_link,
            notified=notified,
            result={k: v for k, v in result.items() if k != "file_payload"},
            **ArtifactAudienceView.of(audience).model_dump(),
        ).model_dump(by_alias=True, mode="json")


def _is_bundle_refusal(exc: BaseException) -> bool:
    """anton's refusal of a page whose bundle breaks a limit or rule
    (``PublishBundleError``): its text is written for the person and names
    no local path, so it is shown as is."""
    from anton.publisher import PublishBundleError

    return isinstance(exc, PublishBundleError)


def compute_publish_md5(artifact: Path, *, artifacts_base: Path) -> str | None:
    """Recompute the md5 of the publish bundle for an artifact.

    Matches the `last_md5` the lambda stores at publish time (md5 of the zip
    bytes `anton.publisher` produces). Mirrors `publish_artifact`'s source
    resolution exactly: markdown renders to a throwaway index.html first;
    static publishes the single primary file; fullstack publishes the
    artifact directory.

    `artifact` is the folder (or the single legacy loose file) and
    `artifacts_base` is its container root — both supplied by the caller, so this
    works identically on desktop and on the org layout the module-level FS scan
    cannot see. Without that, the "changed since publish" gate would silently
    never fire in an org deployment.

    Returns None when the artifact can't be resolved or bundled — the caller
    treats None as "can't tell" and does not flag the artifact as modified.
    Raises ``MarkdownRenderBusy`` while another conversion holds the slot, so
    a caller that would act on the answer can come back for it.
    """
    try:
        publish_target, _published_dir, _key, is_fullstack = _resolve_publish_target(
            artifact, container_dirs=[artifacts_base]
        )
    except Exception:
        return None
    if not is_fullstack and not is_publishable_static(publish_target, artifacts_base):
        return None

    md_tmp_dir: tempfile.TemporaryDirectory | None = None
    try:
        publish_source = publish_target
        if not is_fullstack and _renders_to_page(publish_target):
            md_tmp_dir = tempfile.TemporaryDirectory(prefix="cowork-md-md5-")
            publish_source = _render_to_page(
                publish_target, Path(md_tmp_dir.name), background=True
            )
        zipped = _bundle(publish_source, is_fullstack=is_fullstack)
    except MarkdownRenderBusy:
        raise
    except Exception:
        return None
    finally:
        if md_tmp_dir is not None:
            md_tmp_dir.cleanup()
    return hashlib.md5(zipped).hexdigest()


def _verify_desktop_publication(
    entry: dict, *, identifier: str, publish_url: str, api_key: str, known_down: bool = False
) -> bool:
    """Check the publisher. Return True if its current account lists this exact link,
    or, for a ``known_down`` page, if it answers with its list at all."""
    if publish_url != desktop_publish_url():
        raise ValueError("The publisher does not match the desktop launch.")
    recorded_origin = entry.get("publisher_origin")
    if recorded_origin == publish_url:
        return False
    if recorded_origin is None and entry.get("url"):
        # Older shares recorded only their viewer URL. The viewer may be on
        # a separate host, so ask this account's pinned publisher for its list.
        from anton.publisher import list_published

        try:
            pages = list_published(api_key=api_key, publish_url=publish_url, ssl_verify=publisher_request_ssl_verify())
        except urllib.error.HTTPError as exc:
            classify_upload_error(exc, publish_url=publish_url, route="list")
            raise RuntimeError("Could not verify this share with the current publisher.") from exc
        except (OSError, ValueError) as exc:
            raise RuntimeError("Could not verify this share with the current publisher.") from exc
        if isinstance(pages, list) and (known_down or any(
            isinstance(page, dict) and page.get("report_id") == identifier and page.get("view_url") == entry["url"]
            for page in pages
        )):
            return True
    raise ValueError("Could not confirm this share belongs to the current publisher. Its link may still be live.")


def unpublish_identifier(
    identifier: str, entry: dict, *, api_key: str, publish_url: str, known_down: bool = False
) -> None:
    """Take down a recorded page before Stop sharing or deleting its local files.
    ``known_down``: another record says this page was taken down already, so a
    publisher that no longer has it is no error."""
    if not publish_url:
        raise PublishUrlMissing()
    if not api_key:
        raise ValueError("Unpublishing requires an API key")
    desktop = app_secret.held_handoff() is not None
    account_listed_page = False
    if desktop:
        if entry.get("published") is False:
            return
        account_listed_page = _verify_desktop_publication(
            entry, identifier=identifier, publish_url=publish_url, api_key=api_key, known_down=known_down,
        )
    try:
        from anton.publisher import unpublish
    except Exception as exc:
        raise PublisherUnavailable("Anton publisher is unavailable") from exc

    ssl_verify = publisher_request_ssl_verify()
    try:
        result = unpublish(identifier, api_key=api_key, publish_url=publish_url, ssl_verify=ssl_verify)
    except Exception as exc:
        route = f"delete/{identifier}"
        failure = classify_upload_error(exc, publish_url=publish_url, route=route)
        message = str(exc) or "Unpublishing failed."
        if desktop:
            # A report 404 is scoped to the account. Without proof that this
            # account owned the link it may still be live under another owner.
            if (account_listed_page or known_down) and (
                isinstance(exc, urllib.error.HTTPError) and exc.geturl() == f"{publish_url}/{route}"
                and failure is not None and failure.status == 404
                and (failure.code in {"report_not_found", "artifact_not_found"}
                     or (failure.error or "").lower() in {"report not found", "report does not exist"})
            ):
                return
            raise RuntimeError("Could not confirm removal. The shared link may still be live.") from exc
        if "404" in message or "not found" in message.lower():
            logger.warning("orphaned_publish identifier=%s url=%s reason=unpublish_404", identifier, entry.get("url", ""))
            return
        logger.exception("Unpublishing failed (identifier=%s)", identifier)
        raise RuntimeError(f"Unpublishing failed: {message}") from exc
    if desktop and (
        not isinstance(result, dict)
        or result.get("deleted") is not True
        or result.get("report_id") != identifier
    ):
        raise RuntimeError("Could not confirm removal. The shared link may still be live.")


def unpublish_artifact(
    artifact: Path, *, artifacts_base: Path, api_key: str, publish_url: str,
    scope: TenantScope | None = None,
) -> dict:
    """Soft-delete a published artifact: drop it upstream, keep `report_id`.

    Desktop launches verify the publisher and distinguish a missing report
    from an unavailable route. Standalone servers retain their 404 handling.
    """
    # Mirror publish: resolve the same .published.json location + key
    # (primary file name) whether a folder or a file was passed.
    _publish_target, published_dir, published_key, _is_fullstack = _resolve_publish_target(
        artifact, container_dirs=[artifacts_base]
    )
    published_json = published_dir / ".published.json"
    if not published_json.is_file():
        raise FileNotFoundError("Artifact has no publish record")
    if not publish_url:
        # Nothing on file for this page answers 404, as a publisher without page ownership does;
        # an unreadable record refuses.
        try:
            entry = json.loads(published_json.read_text(encoding="utf-8")).get(published_key)
        except (OSError, ValueError, AttributeError):
            raise PublishUrlMissing() from None
        if not (isinstance(entry, dict) and (entry.get("report_id") or entry.get("last_md5"))):
            raise FileNotFoundError("No published version on file")
        raise PublishUrlMissing()
    if not api_key:
        raise ValueError("Unpublishing requires an API key")
    from cowork.services.published_page_ownership import PageClaim, publication_owner

    with publication_owner(
        _publish_target, published_dir=published_dir, publish_url=publish_url, scope=scope,
    ) as ownership:
        published_json = published_dir / ".published.json"
        if not published_json.is_file():
            raise FileNotFoundError("Artifact has no publish record")

        try:
            published_map: dict[str, Any] = json.loads(published_json.read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError("Could not read publish record") from exc

        entry = published_map.get(published_key)
        identifier = None
        if isinstance(entry, dict):
            identifier = entry.get("report_id") or entry.get("last_md5") or None
        if ownership is not None:
            url = entry.get("url", "") if isinstance(entry, dict) else ""
            claim = ownership.claim(entry.get("report_id") if isinstance(entry, dict) else None, url=url)
            if claim is not PageClaim.OWNED:
                # Cowork never sends a page id no owner record ties to this
                # artifact, so the page, if any, stays live; say so.
                _note_not_shared(published_dir, published_key)
                published_map.pop(published_key, None)
                _write_published_map(published_json, published_map)
                live = isinstance(entry, dict) and entry.get("published", True) is not False and bool(url)
                return UnpublishResult(
                    taken_down=False, live_link=url if live else None, reason=claim if live else None,
                ).model_dump(by_alias=True, mode="json")
            identifier = entry.get("report_id")
        if not identifier:
            raise FileNotFoundError("No published version on file")

        unpublish_identifier(identifier, entry, api_key=api_key, publish_url=publish_url)
        _note_not_shared(published_dir, published_key)

        # Soft-delete: keep report_id (and url) so a later re-publish reuses the
        # same public URL. Only flip `published` off so readers stop showing it as
        # live. The backend object is gone, but lambda re-mints at the same id when
        # we resend report_id on the next publish.
        if isinstance(entry, dict):
            entry["published"] = False
            published_map[published_key] = entry
            _write_published_map(published_json, published_map)
        return UnpublishResult(taken_down=True).model_dump(by_alias=True, mode="json")


def published_artifact_access(
    artifact: Path, *, artifacts_base: Path, org_mode: bool
) -> ArtifactAccessRequest:
    """Return the access a re-publish of a live artifact keeps (kept_access),
    or raise when it is not live.

    Credential resolution deliberately lives outside this helper. Callers can
    therefore distinguish an unpublished draft from a publish failure before
    minting an org turn key or asking Desktop for configured provider settings.
    """
    _publish_target, published_dir, published_key, _is_fullstack = _resolve_publish_target(
        artifact, container_dirs=[artifacts_base]
    )
    published_json = published_dir / ".published.json"
    if not published_json.is_file():
        raise FileNotFoundError("Artifact has no publish record")
    try:
        published_map: dict[str, Any] = json.loads(published_json.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError("Could not read publish record") from exc

    entry = published_map.get(published_key)
    if not isinstance(entry, dict) or not entry.get("published", True) or not entry.get("report_id"):
        raise FileNotFoundError("No published version to update")
    return kept_access(entry, org_mode=org_mode)


def update_artifact(
    raw_path: str,
    *,
    scope: TenantScope | None,
    approved_datasources: frozenset[DatasourceKey] | None = None,
    approval: PublishApproval | None = None,
    app_writes_only: bool = False,
) -> dict:
    """Re-publish an already-published artifact, preserving its URL and access.

    `publish_artifact` reuses the stored report_id (→ the lambda mints a new
    version at the same URL), but it would reset access to public if handed no
    access object. So reconstruct the prior access from `.published.json` and
    pass it through. The publish also refreshes `published_mtime` under its
    folder lock. Raises FileNotFoundError when there's nothing published to update.
    `approval` and `app_writes_only` are publish_artifact's.
    """
    # Path first, credential later: an artifact with nothing published must
    # report that, not "configure your API key".
    found = desktop_artifact_and_base(raw_path, scope=scope)
    artifact, artifacts_base = found.artifact, found.artifacts_base
    access = published_artifact_access(
        artifact, artifacts_base=artifacts_base, org_mode=scope is not None and scope.org_mode
    )

    # Delegates: reuses report_id (read from .published.json) + refreshes last_md5.
    api_key, publish_url = desktop_publish_credential()
    return publish_artifact(
        artifact, artifacts_base=artifacts_base, api_key=api_key,
        publish_url=publish_url, access=access, scope=scope,
        approved_datasources=approved_datasources, approval=approval, app_writes_only=app_writes_only,
    )


def update_ask(raw_path: str, *, scope: TenantScope | None) -> PublishAsk:
    """What `update_artifact` would do now, for a person to allow. Nothing is uploaded or recorded."""
    try:
        update_artifact(raw_path, scope=scope, approval=PublishApproval(asks_only=True))
    except PublishApprovalRequired as required:
        return required.ask
    raise AssertionError("an approval that only asks let a publish through")


def _resolve_report_id(raw_path: str, *, scope: TenantScope | None) -> ResolvedReport:
    """Resolve (published_json_path, published_key, report_id) for an artifact
    of ``scope``.

    Raises FileNotFoundError when the artifact has no live publish record.
    """
    artifact = resolve_artifact_path(raw_path, scope=scope, allow_dir=True)
    _publish_target, published_dir, published_key, _is_fullstack = _resolve_publish_target(
        artifact, container_dirs=_scan_artifact_dirs(scope=scope)
    )
    published_json = published_dir / ".published.json"
    if not published_json.is_file():
        raise FileNotFoundError("Artifact has no publish record")
    try:
        published_map: dict[str, Any] = json.loads(published_json.read_text(encoding="utf-8"))
    except Exception as exc:
        raise RuntimeError("Could not read publish record") from exc
    entry = published_map.get(published_key)
    report_id = entry.get("report_id") if isinstance(entry, dict) else None
    if not report_id:
        raise FileNotFoundError("Artifact is not published")
    return ResolvedReport(published_json, published_key, report_id)


def _publisher_http_detail(exc: Exception, *, publish_url: str | None = None, route: str = "") -> str:
    """Best-effort human message from an upstream HTTPError JSON body."""
    body, _code, error = _read_http_error_body(exc, publish_url=publish_url, route=route)
    return error or body or str(exc)


def list_versions(raw_path: str, *, scope: TenantScope | None) -> dict:
    """List the publish history (versions) of a live artifact.

    Returns {reportId, currentMd5, artifactType, versions: [...]} with versions
    newest-first, each tagged `isCurrent`.
    """
    settings = get_user_settings()
    publish_url, api_key = _resolve_publish_endpoint(settings)
    if not publish_url:
        raise PublishUrlMissing()
    if not api_key:
        raise ValueError("Configure your provider API key in Settings to view versions")

    report_id = _resolve_report_id(raw_path, scope=scope).report_id

    try:
        from anton.publisher import list_versions as _list_versions
    except Exception as exc:
        raise PublisherUnavailable("Anton publisher is unavailable") from exc

    ssl_verify = publisher_request_ssl_verify()
    from urllib.error import HTTPError
    try:
        data = _list_versions(report_id, api_key=api_key, publish_url=publish_url, ssl_verify=ssl_verify)
    except HTTPError as exc:
        detail = _publisher_http_detail(exc, publish_url=publish_url, route=f"versions/{report_id}")
        if exc.code == 404:
            raise FileNotFoundError(detail or "Report not found")
        raise RuntimeError(detail or "Could not fetch versions")
    except Exception as exc:
        logger.exception("Listing versions failed (report_id=%s)", report_id)
        raise RuntimeError("Could not fetch versions") from exc

    current = data.get("current_md5") or ""
    versions = [
        {
            "md5": v.get("md5", ""),
            "publishedAt": v.get("published_at", ""),
            "title": v.get("title", ""),
            "isCurrent": v.get("md5") == current,
        }
        for v in (data.get("versions") or [])
    ]
    versions.reverse()  # newest publish first
    return {
        "reportId": data.get("report_id", report_id),
        "currentMd5": current,
        "artifactType": data.get("artifact_type"),
        "versions": versions,
    }


def activate_version(raw_path: str, md5: str, *, scope: TenantScope | None) -> dict:
    """Roll the live URL back to an existing version (flips current_md5).

    On success, rewrites `.published.json` so the `modified` badge reflects the
    new reality: `last_md5` becomes the now-live version, and `published_mtime`
    is invalidated (the live content no longer matches the on-disk workspace, so
    the cheap mtime gate must fall through to the exact md5 comparison).
    """
    md5 = (md5 or "").strip()
    if not md5:
        raise ValueError("Missing target version (md5)")

    settings = get_user_settings()
    publish_url, api_key = _resolve_publish_endpoint(settings)
    if not publish_url:
        raise PublishUrlMissing()
    if not api_key:
        raise ValueError("Configure your provider API key in Settings before rolling back")

    try:
        from anton.publisher import activate_version as _activate_version
    except Exception as exc:
        raise PublisherUnavailable("Anton publisher is unavailable") from exc

    from cowork.services.published_page_ownership import publication_owner

    artifact = resolve_artifact_path(raw_path, scope=scope, allow_dir=True)
    publish_target, published_dir, _published_key, _is_fullstack = _resolve_publish_target(
        artifact, container_dirs=_scan_artifact_dirs(scope=scope)
    )
    # A publish holds the folder's lock across its read, upload and save of
    # .published.json; holding it across the rollback too keeps the two from
    # interleaving, so neither one's save loses the other's.
    with publication_owner(
        publish_target, published_dir=published_dir, publish_url=publish_url, scope=scope,
    ):
        report = _resolve_report_id(raw_path, scope=scope)
        published_json, published_key, report_id = (
            report.published_json, report.published_key, report.report_id
        )

        ssl_verify = publisher_request_ssl_verify()
        from urllib.error import HTTPError
        try:
            result = _activate_version(report_id, md5, api_key=api_key, publish_url=publish_url, ssl_verify=ssl_verify)
        except HTTPError as exc:
            detail = _publisher_http_detail(exc, publish_url=publish_url, route=f"activate/{report_id}")
            # 404 (unknown/pruned version), 409 (fullstack not supported), 400 (bad
            # request) are all caller-correctable → surface the message verbatim.
            if exc.code in (400, 404, 409):
                raise ValueError(detail or "Could not roll back to that version")
            raise RuntimeError(detail or "Roll back failed")
        except Exception as exc:
            logger.exception("Activate version failed (report_id=%s md5=%s)", report_id, md5)
            raise RuntimeError("Roll back failed") from exc

        # Reflect the rollback locally so the `modified` badge recomputes correctly.
        try:
            fresh_map = json.loads(published_json.read_text(encoding="utf-8"))
        except Exception:
            fresh_map = None
        fresh_entry = fresh_map.get(published_key) if isinstance(fresh_map, dict) else None
        if isinstance(fresh_entry, dict):
            fresh_entry["last_md5"] = md5
            fresh_entry["published_mtime"] = 0  # force exact md5 check
            fresh_map[published_key] = fresh_entry
            _write_published_map(published_json, fresh_map)

    return {
        "status": "ok",
        "currentMd5": result.get("current_md5", md5),
        "url": result.get("view_url", ""),
        "unchanged": bool(result.get("unchanged")),
    }


def published_state(raw_path: str, *, scope: TenantScope | None) -> dict:
    """Owner-side publish state for an artifact path, resolved exactly the way
    `publish_artifact` resolves it (so the chat tool and the GUI never disagree
    on where `.published.json` lives).

    Returns ``{"report_id", "url", "published"}``. `url` is blank unless the
    record is currently live (`published is True` and a url exists). `report_id`
    is returned even for soft-deleted records so a re-publish can reuse it.
    """
    blank = {"report_id": "", "url": "", "published": False}
    # resolve_artifact_path raises (not returns None) for paths outside a known
    # artifacts dir, so guard the whole resolution — the documented contract is
    # to return the blank default for any unresolvable path, never to raise.
    try:
        artifact = resolve_artifact_path(raw_path, scope=scope, allow_dir=True)
    except Exception:
        return dict(blank)
    if artifact is None:
        return dict(blank)
    _publish_target, published_dir, published_key, _is_fullstack = _resolve_publish_target(
        artifact, container_dirs=_scan_artifact_dirs(scope=scope)
    )
    entry = _load_published_map(published_dir).get(published_key)
    if not isinstance(entry, dict):
        return dict(blank)
    live = is_live_entry(entry)
    return {
        "report_id": str(entry.get("report_id") or ""),
        "url": str(entry.get("url") or "") if live else "",
        "published": live,
    }


def published_link_owner_recorded(raw_path: str, *, scope: TenantScope | None) -> bool | None:
    """Whether Cowork can still update or take down the artifact's live page,
    resolved exactly like `published_state`. True with no live page; False
    when no owner record ties the page to this artifact; None when that can't
    be read."""
    from cowork.services.published_page_ownership import link_owner_recorded

    state = published_state(raw_path, scope=scope)
    if not state["published"]:
        return True
    try:
        artifact = resolve_artifact_path(raw_path, scope=scope, allow_dir=True)
        publish_target, *_rest = _resolve_publish_target(artifact, container_dirs=_scan_artifact_dirs(scope=scope))
        publish_url, _api_key = _resolve_publish_endpoint(get_user_settings())
    except Exception:
        return None
    return link_owner_recorded(publish_target, state["report_id"], publish_url=publish_url)


def published_owner_state(raw_path: str, *, scope: TenantScope | None) -> dict:
    """Raw owner-side `.published.json` entry, resolved exactly like
    `publish_artifact`. Returns {} for any unresolvable/absent record. Unlike
    `published_state`, exposes the access fields (mode/access_password/emails/
    org_allowed) needed to preserve access on re-publish."""
    try:
        artifact = resolve_artifact_path(raw_path, scope=scope, allow_dir=True)
    except Exception:
        return {}
    if artifact is None:
        return {}
    _t, published_dir, published_key, _fs = _resolve_publish_target(
        artifact, container_dirs=_scan_artifact_dirs(scope=scope)
    )
    entry = _load_published_map(published_dir).get(published_key)
    return entry if isinstance(entry, dict) else {}
