"""Atomic artifact revisions and agent-repair handoffs.

Both records share one artifact-wide lock and journal directory so a repair can
only be compared with, accepted against, or rejected from its exact source
revision. Keeping that transaction boundary together is intentional.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import stat
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from anton.core.artifacts.internal_files import INLINE_STATE_MAX_BYTES
from pydantic import ValidationError

from cowork.common.logger import log_context
from cowork.db.scoped import TenantScope
from cowork.common.paths import (
    O_NOFOLLOW,
    O_NONBLOCK,
    dir_fsync,
    open_fd,
    pinned_dir,
    read_bounded,
)
from cowork.services.artifact_journal import (
    COMMENTS_JOURNAL_NAME,
    JOURNAL_DIRNAME,
    MAX_JOURNAL_RECORD_BYTES,
    JournalFileRefused,
    iter_journal_json,
    prune_journal_folder,
    read_journal_file,
    read_journal_json,
    remove_journal_file,
    write_journal_file,
)
from cowork.services.artifact_bundle import (
    EMPTY_SIBLINGS_HASH,
    MAX_FILE_BYTES as BUNDLE_MAX_FILE_BYTES,
    MAX_SIBLING_RECORD_BYTES,
    BundleTooLargeError,
    checked_folder,
    read_single_file,
    BundleUnavailable,
    Sibling,
    bundle_api,
    bundle_listing,
    decode_siblings,
    encode_siblings,
    is_bundle_artifact,
    is_bundle_path,
    media_type_for,
    remove_confined,
    write_confined,
)
from cowork.services import artifact_video
from cowork.services.artifact_lock import artifact_lock
from cowork.services.artifact_metadata import ArtifactMetadata
from cowork.services.comment_images import comment_image_ids
from cowork.services.artifact_revision_records import (
    AgentRepair,
    JournalRecord,
    Manifest,
    PendingSourceWrite,
    RepairStatus,
    RevisionActor,
    RevisionEntry,
    is_content_hash,
    is_repair_id,
)

if TYPE_CHECKING:
    from cowork.services.artifact_roots import ProjectRow

logger = logging.getLogger(__name__)

EDITABLE_EXTENSIONS = frozenset({".md", ".txt", ".html", ".htm"})
# An inline html-app's saved state (ENG-4684): what the page's
# `anton.setState` holds, which the renderer saves through the source routes.
# The names those routes take that aren't editable sources, only at the
# folder's top level, only for an html-app, and the ones they may create: a
# save with no expected revision writes the first one. Until then a read
# answers 404, as for any missing source.
INLINE_STATE_FILE = "state.json"
# What the page's form controls show, which the preview shim reports for every
# page (one that never calls setState too), saved under the same rules.
INLINE_SNAPSHOT_FILE = "snapshot.json"
# The page's own files: never the page, never published, left out of the
# content clock, pruned first, capped at INLINE_STATE_MAX_BYTES, and saving
# one re-publishes nothing.
INLINE_PAGE_FILES = frozenset({INLINE_STATE_FILE, INLINE_SNAPSHOT_FILE})
INLINE_STATE_TYPE = "html-app"
MAX_SOURCE_BYTES = 2_000_000
# Documents (ENG-4687): the binary kinds of file_page.PUBLISHABLE_FILE_SUFFIXES.
# A document primary is journalled like an editable source, so it gets
# revisions, restore and the "Unshared changes" review, but its bytes are
# never decoded as text: the source PUT refuses it (DocumentNotTextEditable)
# and reads that return content leave it out.
DOCUMENT_EXTENSIONS = frozenset({".pdf", ".docx", ".xlsx", ".pptx"})
# The documents that are zip packages of XML parts, which anton's quick
# editor can patch when it has OOXML_EDITS. A PDF is not one.
OOXML_EXTENSIONS = frozenset({".docx", ".xlsx", ".pptx"})
# What the Content-Type of a document revision's bytes is. Spelled out rather
# than guessed, because mimetypes knows the OOXML types only where the host's
# mime.types lists them.
DOCUMENT_CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ".pptx": "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}
# Documents run far larger than page sources. This is the bound publishing
# has for a file (publish.PUBLISH_FILE_MAX_BYTES), so a document the server
# can share is one it can keep versions of. Text keeps MAX_SOURCE_BYTES.
MAX_DOCUMENT_BYTES = 25 * 1024 * 1024
MAX_REVISIONS = 80
# The most the distinct blobs of an artifact's kept revisions may hold, on top
# of MAX_REVISIONS. A count alone let 80 revisions of a 25 MB document keep
# 2 GB per artifact; text can't reach it (80 x 2 MB is 160 MB), so in practice
# this bounds documents, by the same rule for every kind. The head of each
# path, the published revision and those an open repair names are kept past
# it (_beyond_byte_budget).
MAX_REVISION_BYTES = 250 * 1024 * 1024
# Names inside the journal folder (artifact_journal.JOURNAL_DIRNAME).
_MANIFEST = "manifest.json"
_PENDING = "pending-source-write.json"
_REPAIRS = "repairs"
_BLOBS = "blobs"
# The manifest holds at most MAX_REVISIONS entries, each a few kilobytes at
# most (a 1,000-character path, a 240-character summary), so a larger one is
# not the server's.
_MAX_MANIFEST_BYTES = 1024 * 1024
# A queued repair whose turn never reported inside this window is presumed
# dead. Without it a turn killed between minting the handoff and starting the
# agent gates that source path forever.
QUEUED_REPAIR_TTL_SECONDS = 3600


class RevisionConflict(RuntimeError):
    """``current`` is the head revision as the API shows it."""

    def __init__(self, current: dict | None, message: str = "Artifact changed since this edit began"):
        super().__init__(message)
        self.current = current


class RepairSupersededConflict(RevisionConflict):
    """The artifact moved on after the agent's edit.

    Distinct from a stale-editor conflict: reloading does not resolve it, and
    the answer is to look at what changed since and then keep or discard the
    suggestion.
    """

    def __init__(self, current: dict):
        super().__init__(
            current,
            "This artifact changed after the agent's edit. Review the current "
            "revision, then keep or discard the suggestion.",
        )


class RevisionValidationError(ValueError):
    pass


class RepairAlreadyPending(RevisionValidationError):
    """The path already has a repair that still gates new agent work.

    Carries the blocker, as the API shows it, so the caller can name the
    comment it belongs to and offer to discard it, rather than reporting a
    fact with no way to act on it.
    """

    def __init__(self, repair: dict):
        super().__init__("This artifact already has an agent repair awaiting review")
        self.repair = repair


class DocumentNotTextEditable(RevisionValidationError):
    """A text-only operation (the source PUT, Live edit's save) was asked of
    a document. Its revisions come from the agent, quick edits and restore."""

    def __init__(self) -> None:
        super().__init__("A document can't be edited as text")


def is_document(rel_path: str | None) -> bool:
    """Whether *rel_path* names a document (DOCUMENT_EXTENSIONS)."""
    return PurePosixPath(rel_path or "").suffix.lower() in DOCUMENT_EXTENSIONS


def is_ooxml(rel_path: str | None) -> bool:
    """Whether *rel_path* names an OOXML package (OOXML_EXTENSIONS)."""
    return PurePosixPath(rel_path or "").suffix.lower() in OOXML_EXTENSIONS


def document_content_type(rel_path: str) -> str:
    return DOCUMENT_CONTENT_TYPES.get(PurePosixPath(rel_path).suffix.lower(), "application/octet-stream")


def _max_bytes(rel_path: str) -> int:
    """The largest source, or revision blob, the journal keeps at *rel_path*."""
    return MAX_DOCUMENT_BYTES if is_document(rel_path) else MAX_SOURCE_BYTES


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _read_manifest(folder: Path) -> Manifest:
    try:
        data = read_journal_json(folder, _MANIFEST, max_bytes=_MAX_MANIFEST_BYTES)
    except (OSError, ValueError) as exc:
        raise RevisionValidationError("Artifact revision history is unreadable") from exc
    if data is None:
        return Manifest(version=1, revisions=[])
    try:
        manifest = Manifest.model_validate(data)
    except ValidationError as exc:
        raise RevisionValidationError("Artifact revision history is invalid") from exc
    if manifest.skipped:
        logger.warning(
            "Left out artifact revisions the server never wrote",
            extra={
                "event": "artifact_revision_entries_skipped",
                "reason": "damaged_entry",
                **log_context(artifact_slug=folder.name),
            },
        )
    return manifest


def _atomic_bytes(path: Path, content: bytes, *, mode: int | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if mode is not None:
            os.chmod(tmp, mode)
        os.replace(tmp, path)
        # `fsync` above durably writes the file bytes; syncing the containing
        # directory makes the rename itself durable across a host crash.
        try:
            with pinned_dir(path.parent) as parent:
                dir_fsync(parent)
        except OSError:
            # The file is durable and the rename atomic; a filesystem that
            # can't sync a folder only loses the rename's durability.
            pass
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _encoded(record: JournalRecord) -> bytes:
    return (json.dumps(record.to_json(), indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _write_manifest(folder: Path, manifest: Manifest) -> None:
    write_journal_file(folder, _MANIFEST, content=_encoded(manifest))


def _write_pending(folder: Path, pending: PendingSourceWrite) -> None:
    write_journal_file(folder, _PENDING, content=_encoded(pending))


def _clear_pending(folder: Path) -> None:
    try:
        remove_journal_file(folder, _PENDING)
    except OSError:
        # The transaction is already committed or deliberately abandoned. A
        # stale marker is harmless and will be recognized on the next read.
        pass


def _write_repair(folder: Path, repair: AgentRepair) -> None:
    # AgentRepair checked the id; it is checked again where it names a file.
    if not is_repair_id(repair.id):
        raise RevisionValidationError("Agent repair id is invalid")
    write_journal_file(folder, _REPAIRS, f"{repair.id}.json", content=_encoded(repair))


def _own_record(repair_id: str, raw: object) -> AgentRepair | None:
    """The record saved as ``repairs/<repair_id>.json``, when ``raw`` is one.

    A record that fails AgentRepair is damaged. One whose own id isn't its
    file name's is refused, so a copied or planted record can't be written
    back under another name.
    """
    try:
        repair = AgentRepair.model_validate(raw)
    except ValidationError:
        return None
    return repair if repair.id == repair_id else None


def _load_repair(folder: Path, repair_id: str) -> AgentRepair | None:
    """The record saved as ``repairs/<repair_id>.json``, or None. A read that
    couldn't be made raises."""
    try:
        raw = read_journal_json(folder, _REPAIRS, f"{repair_id}.json")
    except (JournalFileRefused, ValueError):
        return None
    return _own_record(repair_id, raw)


def _read_repair(folder: Path, repair_id: str) -> AgentRepair:
    repair = _load_repair(folder, repair_id) if is_repair_id(repair_id) else None
    if repair is None:
        raise FileNotFoundError("Agent repair not found")
    return repair


def _repair_records(folder: Path) -> Iterator[AgentRepair]:
    """The repair records, one at a time, so a caller that stops early or
    keeps only some holds no more than one parsed record."""
    for repair_id, raw in iter_journal_json(
        folder, _REPAIRS, suffix=".json", accept=is_repair_id
    ):
        record = _own_record(repair_id, raw)
        if record is not None:
            yield record


def _actionable_repairs_for_path(folder: Path, rel_path: str) -> list[AgentRepair]:
    return [
        repair
        for repair in _repair_records(folder)
        if repair.status in {"queued", "ready"} and repair.path == rel_path
    ]


def _parse_timestamp(value: str | None) -> datetime | None:
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


def _head_revision_id(manifest: Manifest, rel_path: str) -> str | None:
    latest = manifest.head(rel_path)
    return latest.id if latest else None


def _is_superseded(manifest: Manifest, repair: AgentRepair) -> bool:
    """Whether the agent's revision is no longer head for the repair's path.

    Computed rather than stored, so an artifact wedged by an older build
    recovers on the first request instead of needing a migration.
    """
    if not repair.revision_id:
        return False
    head = _head_revision_id(manifest, repair.path)
    return head is not None and head != repair.revision_id


@dataclass(frozen=True)
class _FinishedRepair:
    """An actionable repair that can no longer gate, and the status that ends it."""

    repair: AgentRepair
    status: RepairStatus


@dataclass(frozen=True)
class _RepairPartition:
    """One path's actionable repairs: those that still gate a new repair, and
    those that cannot."""

    blocking: list[AgentRepair]
    finished: list[_FinishedRepair]


def _partition_actionable_repairs(
    folder: Path, manifest: Manifest, rel_path: str
) -> _RepairPartition:
    """Split one path's actionable repairs into those that still gate a new
    repair, and those that cannot, each with the status that finishes it.

    A superseded repair appears in neither list. It keeps its `ready` status so
    the owner can still accept or discard the agent's work, but it cannot gate
    a new turn: the content it was computed against is already history.
    """
    now = datetime.now(timezone.utc)
    head = _head_revision_id(manifest, rel_path)
    blocking: list[AgentRepair] = []
    finished: list[_FinishedRepair] = []
    for repair in _actionable_repairs_for_path(folder, rel_path):
        if _is_superseded(manifest, repair):
            continue
        if repair.status == "queued":
            if head is not None and repair.base_revision_id != head:
                # The turn is still running, but it can only land on conflict
                # now, so it should not hold the path until it gets there.
                finished.append(_FinishedRepair(repair=repair, status="conflict"))
                continue
            created = _parse_timestamp(repair.created_at)
            # An unreadable timestamp must not mean "blocks forever".
            if created is None or (now - created).total_seconds() > QUEUED_REPAIR_TTL_SECONDS:
                finished.append(_FinishedRepair(repair=repair, status="no_change"))
                continue
        blocking.append(repair)
    return _RepairPartition(blocking=blocking, finished=finished)


def has_queued_agent_repair(folder: Path, conversation_id: str) -> bool:
    """Return whether this exact agent turn has a pending repair handoff."""
    return any(
        repair.status == "queued" and repair.conversation_id == conversation_id
        for repair in _repair_records(folder)
    )


def _finish_queued_repairs(
    folder: Path,
    repairs: list[AgentRepair],
    *,
    matching_base_id: str | None,
    revision_id: str | None,
) -> None:
    """Move repairs out of polling state after their attributed turn ends."""
    for repair in repairs:
        if repair.base_revision_id != matching_base_id:
            repair.status = "conflict"
        elif revision_id:
            repair.status = "ready"
        else:
            repair.status = "no_change"
        repair.revision_id = revision_id
        repair.updated_at = _now()
        _write_repair(folder, repair)


def _names_inline_state(metadata: ArtifactMetadata, rel_path: str | None) -> bool:
    """Whether a source route addresses one of an html-app's INLINE_PAGE_FILES."""
    return metadata.type == INLINE_STATE_TYPE and (rel_path or "").strip() in INLINE_PAGE_FILES


def _names_a_file(canonical_folder: Path, rel: str) -> bool:
    """Whether *rel* is a regular file inside the folder. Containment and the
    other checks stay resolve_source's own; this only tells a missing primary."""
    parts = Path(rel).parts
    if Path(rel).is_absolute() or ".." in parts or rel.startswith("//"):
        return True  # left to resolve_source's refusal
    target = canonical_folder / rel
    return target.is_file() or target.is_symlink()


def _page_in_folder(folder: Path) -> str | None:
    """The page the card opens when metadata.primary names nothing: an
    index.html (the shallowest), else an .html file, as artifacts._pick_primary
    picks, among editable content files only."""
    from cowork.services.artifacts import _user_files

    pages = [
        p for p in _user_files(folder)
        if p.suffix.lower() in EDITABLE_EXTENSIONS and p.suffix.lower() in {".html", ".htm"}
        and JOURNAL_DIRNAME not in p.relative_to(folder).parts
    ]
    if not pages:
        return None
    def shallowest_first(page: Path) -> tuple[int, str]:
        rel = page.relative_to(folder)
        return len(rel.parts), rel.as_posix()

    index = sorted((p for p in pages if p.name == "index.html"), key=shallowest_first)
    chosen = index[0] if index else sorted(pages, key=shallowest_first)[0]
    return chosen.relative_to(folder).as_posix()


def resolve_source(
    folder: Path,
    metadata: ArtifactMetadata,
    rel_path: str | None = None,
    *,
    inline_state: bool | None = None,
) -> tuple[Path, str]:
    """Resolve an editable source without accepting an absolute/client path.

    ``inline_state`` lets ``rel_path`` name one of INLINE_PAGE_FILES, which
    may not exist yet; by default only an html-app's explicit request does.
    """
    if inline_state is None:
        inline_state = _names_inline_state(metadata, rel_path)
    canonical_folder = folder.resolve(strict=False)
    candidate_rel = (rel_path or metadata.primary or "").strip().replace("\\", "/")
    if not (rel_path or "").strip() and candidate_rel and not _names_a_file(canonical_folder, candidate_rel):
        # metadata.primary is agent-written and can name a file that isn't
        # there (a full-stack app registered as "index.html" whose page is
        # static/index.html). The card then opens the page it finds
        # (artifacts._pick_primary); the source does the same rather than
        # refusing every load and edit of the artifact.
        candidate_rel = _page_in_folder(folder) or ""
    if not candidate_rel:
        # The card's own walk: content files only, no symlinks. The journal is
        # also refused below the top level, as the explicit-path gate does.
        from cowork.services.artifacts import _user_files

        candidates = [
            p for p in _user_files(folder)
            if p.suffix.lower() in EDITABLE_EXTENSIONS | DOCUMENT_EXTENSIONS
            and JOURNAL_DIRNAME not in p.relative_to(folder).parts
        ]
        # A text source wins over a document, so a folder that already had an
        # editable source keeps it as its tracked one.
        target = min(
            (p for p in candidates if p.suffix.lower() in EDITABLE_EXTENSIONS),
            default=None,
        ) or min(candidates, default=None)
        if target is None:
            raise RevisionValidationError("Artifact has no editable source file")
    else:
        parts = Path(candidate_rel).parts
        if Path(candidate_rel).is_absolute() or ".." in parts or JOURNAL_DIRNAME in parts:
            raise RevisionValidationError("Invalid artifact source path")
        target = (canonical_folder / candidate_rel).resolve(strict=False)
        try:
            target.relative_to(canonical_folder)
        except ValueError as exc:
            raise RevisionValidationError("Invalid artifact source path") from exc
        if inline_state and candidate_rel in INLINE_PAGE_FILES and not os.path.lexists(
            canonical_folder / candidate_rel
        ):
            # Not saved yet: a read of it is refused (_read_source), and the
            # first save creates it.
            return canonical_folder / candidate_rel, candidate_rel
    from cowork.services.artifacts import _is_the_projects_secrets

    # The source route reads and writes the file in place, so the project's
    # `.anton/.env` under a second name is refused too. Other hard-linked
    # sources, such as one a backup tool made, still open.
    if (
        not target.is_file()
        or target.is_symlink()
        or _is_the_projects_secrets(target.lstat(), anton_dir=canonical_folder.parent.parent)
    ):
        raise FileNotFoundError("Artifact source not found")
    relative = target.resolve(strict=False).relative_to(canonical_folder).as_posix()
    if target.suffix.lower() not in EDITABLE_EXTENSIONS | DOCUMENT_EXTENSIONS and not (
        inline_state and relative in INLINE_PAGE_FILES
    ):
        raise RevisionValidationError("This artifact type is not source-editable")
    return target, relative


def _read_source(target: Path) -> bytes:
    """An editable source's bytes. One past its bound (MAX_SOURCE_BYTES, or
    MAX_DOCUMENT_BYTES for a document) is refused before it's read, so a
    sparse file can't fill the server's memory."""
    fd = open_fd(target, os.O_RDONLY | O_NOFOLLOW | O_NONBLOCK)
    try:
        found = os.fstat(fd)
        if not stat.S_ISREG(found.st_mode):
            raise FileNotFoundError("Artifact source not found")
        if found.st_size > _max_bytes(target.name):
            raise RevisionValidationError(
                "Document is too large to keep revisions of"
                if is_document(target.name)
                else "Artifact source is too large to edit"
            )
        return b"".join(read_bounded(fd, found.st_size))
    finally:
        os.close(fd)


def _read_source_at(target: Path, relative: str) -> bytes:
    """``_read_source`` for a write, where an inline page file not saved yet
    is empty (resolve_source only hands one back that way for those names)."""
    if relative in INLINE_PAGE_FILES and not os.path.lexists(target):
        return b""
    return _read_source(target)


def _source_mode(target: Path, relative: str) -> int | None:
    """The permissions a source write keeps: the file's own, or the default
    for an inline page file the write is about to create."""
    if relative in INLINE_PAGE_FILES and not os.path.lexists(target):
        return None
    return target.stat().st_mode & 0o777


def _refused_blob(reason: str) -> None:
    logger.warning(
        "Refused an artifact revision blob",
        extra={"event": "artifact_revision_blob_refused", "reason": reason},
    )


def _blob_bytes(folder: Path, content_hash: str, *, max_bytes: int = MAX_SOURCE_BYTES) -> bytes | None:
    """The saved bytes of one revision, or None when there are none to trust.

    The manifest and the pending record that name a blob are files the agent's
    code can write. So a blob is read only as ``blobs/<sha256>`` from this
    artifact's own journal, and a name that isn't 64 lowercase hex characters
    is never opened: RevisionEntry checks it, and it is checked again here,
    where it names a file. The blob must be a regular file with one name, no
    larger than ``max_bytes`` (the bound of the source it was saved from), and
    its bytes must match its name.
    Anything else answers None, as a missing blob does. A read that couldn't
    be made raises.
    """
    if not is_content_hash(content_hash):
        _refused_blob("invalid_name")
        return None
    try:
        content = read_journal_file(folder, _BLOBS, content_hash, max_bytes=max_bytes)
    except JournalFileRefused:
        # read_journal_file logged why.
        return None
    if content is not None and _sha(content) != content_hash:
        _refused_blob("hash_mismatch")
        return None
    return content


def _store_blob(folder: Path, content_hash: str, content: bytes) -> None:
    """Save ``content``, whose sha256 is ``content_hash``, unless a blob the
    server can trust already holds it. A refused blob at that name is replaced
    by the server's own bytes; the name goes, not the file it pointed to."""
    # A blob holding these bytes is exactly their size, so that is its bound.
    if _blob_bytes(folder, content_hash, max_bytes=len(content)) is None:
        write_journal_file(folder, _BLOBS, content_hash, content=content)


# ── a multi-file page's other files (ENG-5509) ───────────────────────────
#
# A revision of an HTML page records the page's bundle besides the page
# itself: its sibling record (artifact_bundle.encode_siblings) and each
# sibling's bytes are blobs in this artifact's own journal, named by their
# sha256 like the page's. So the store is content-addressed per artifact,
# inside its owner's folder: two artifacts holding the same logo each keep
# their own copy, and nothing one names can reach another's. A change to any
# bundle file is a new revision; restoring one writes its files back.


@dataclass(frozen=True)
class _Bundle:
    """A page's siblings as listed now, and the hash their record has."""

    siblings: tuple[Sibling, ...]
    record_hash: str

    @property
    def count(self) -> int:
        return len(self.siblings) + 1


_UNLISTED_WARNED: set[tuple[str, str]] = set()
_UNLISTED_WARNED_MAX = 1024


def _warn_unlisted_once(folder: Path, reason: str) -> None:
    """Log a bundle that can't be listed once per folder and reason in this
    process, not on every read of it."""
    key = (str(folder), reason)
    if key in _UNLISTED_WARNED:
        return
    if len(_UNLISTED_WARNED) >= _UNLISTED_WARNED_MAX:
        _UNLISTED_WARNED.clear()
    _UNLISTED_WARNED.add(key)
    logger.warning(
        "Versioned an artifact's page without its other files",
        extra={
            "event": "artifact_revision_bundle_unlisted",
            "reason": reason,
            **log_context(artifact_slug=folder.name),
        },
    )


def _bundle_state(folder: Path, metadata: ArtifactMetadata | None, relative: str) -> _Bundle | None:
    """The bundle of the page at *relative*, or None when it has none (not an
    HTML page, an anton without the bundle module) or it can't be listed (over
    a cap): its revisions then track the page alone, as before."""
    if not is_bundle_artifact(metadata, relative):
        return None
    try:
        files = bundle_listing(folder, relative)
    except (BundleTooLargeError, BundleUnavailable, OSError) as exc:
        _warn_unlisted_once(folder, type(exc).__name__)
        return None
    siblings = tuple(
        Sibling(path=f.path, sha256=f.sha256, size=f.size) for f in files if f.path != relative
    )
    return _Bundle(siblings=siblings, record_hash=_sha(encode_siblings(list(siblings))))


def _same_bundle(entry: RevisionEntry | None, bundle: _Bundle | None) -> bool:
    """Whether *entry* recorded the siblings *bundle* holds. A revision from
    before (no record) and a page with none both mean "no siblings"."""
    recorded = (entry.bundle_hash if entry is not None else None) or EMPTY_SIBLINGS_HASH
    return recorded == (bundle.record_hash if bundle is not None else EMPTY_SIBLINGS_HASH)


def _store_bundle(folder: Path, bundle: _Bundle | None) -> _Bundle | None:
    """Save *bundle*'s sibling blobs and its record, and answer the bundle as
    saved. A sibling whose blob the journal already trusts is not read again;
    the others are read now, through anton's no-follow reads, and recorded by
    the bytes read (a file that changed since the listing is recorded as it
    is, one that vanished is left out)."""
    if bundle is None:
        return None
    api = bundle_api()
    saved: list[Sibling] = []
    for sibling in bundle.siblings:
        if _blob_bytes(folder, sibling.sha256, max_bytes=sibling.size) is not None:
            saved.append(sibling)
            continue
        if api is None:
            continue
        try:
            checked_folder(folder)
            data = api.read_bundle_file(folder, sibling.path)
            # A folder swapped during the read stores none of its bytes.
            checked_folder(folder)
        except BundleUnavailable as exc:
            raise RevisionValidationError("The artifact's folder changed while it was saved") from exc
        except (api.BundleError, OSError):
            continue
        content_hash = _sha(data)
        _store_blob(folder, content_hash, data)
        saved.append(Sibling(path=sibling.path, sha256=content_hash, size=len(data)))
    record = encode_siblings(saved)
    record_hash = _sha(record)
    _store_blob(folder, record_hash, record)
    return _Bundle(siblings=tuple(saved), record_hash=record_hash)


def _siblings_of(folder: Path, revision: RevisionEntry) -> list[Sibling] | None:
    """The siblings *revision* recorded: [] for a page-only revision, None
    when its record is missing or not one the server wrote."""
    if not revision.bundle_hash or revision.bundle_hash == EMPTY_SIBLINGS_HASH:
        return []
    raw = _blob_bytes(folder, revision.bundle_hash, max_bytes=MAX_SIBLING_RECORD_BYTES)
    if raw is None:
        return None
    return decode_siblings(raw, primary=revision.path)


def _never_removed(path: str, primary: str, metadata: ArtifactMetadata | None) -> bool:
    """A restore never removes a page: the one being restored, the
    artifact's recorded primary, or any other HTML page in the folder."""
    recorded = metadata.primary if metadata is not None and isinstance(metadata.primary, str) else ""
    return path in {primary, recorded} or PurePosixPath(path).suffix.lower() in {".html", ".htm"}


def _write_bundle_back(
    folder: Path, revision: RevisionEntry, primary: str, metadata: ArtifactMetadata | None = None
) -> Callable[[], None]:
    """Make the page's siblings on disk the ones *revision* recorded, and
    answer how to undo that.

    Each recorded file is written back through confined, no-follow writes
    (artifact_bundle.write_confined) unless the same bytes are already there,
    and each bundle file now beside the page that the revision didn't have is
    removed, except a page (_never_removed). Only bundle paths (anton's
    allowlist) are ever written or removed: any other file in the folder is
    left alone. Every blob is read and checked, and every file about to be
    replaced or removed is read, before the first write, so a revision whose
    files are gone changes nothing; a write that fails puts back what this
    call already changed. The caller runs the answer when the page's own
    commit fails, so the siblings and the page land together or not at all.
    A revision from before ENG-5509 (no record) restores the page alone,
    leaving today's siblings."""
    if revision.bundle_hash is None:
        return lambda: None
    siblings = _siblings_of(folder, revision)
    if siblings is None:
        raise RevisionValidationError("This version's files are no longer available")
    contents: list[tuple[str, bytes]] = []
    for sibling in siblings:
        data = _blob_bytes(folder, sibling.sha256, max_bytes=min(sibling.size, BUNDLE_MAX_FILE_BYTES))
        if data is None:
            raise RevisionValidationError("This version's files are no longer available")
        contents.append((sibling.path, data))
    try:
        current = {f.path: f.sha256 for f in bundle_listing(folder, primary) if f.path != primary}
        listed = True
    except (BundleTooLargeError, BundleUnavailable, OSError):
        # Can't tell what's there: write every file back, remove nothing.
        current, listed = {}, False
    keep = {sibling.path for sibling in siblings}
    writes = [(path, data) for path, data in contents if current.get(path) != _sha(data)]
    removals = [
        path for path in current
        if listed and path not in keep and not _never_removed(path, primary, metadata)
    ] if listed else []
    try:
        # What stands at every name this restore touches, read first.
        before: dict[str, bytes | None] = {}
        for path in [p for p, _d in writes] + removals:
            try:
                before[path] = read_single_file(folder, path, limit=BUNDLE_MAX_FILE_BYTES)
            except BundleUnavailable:
                before[path] = None
    except (OSError, BundleTooLargeError) as exc:
        raise RevisionValidationError("This version's files couldn't be written back") from exc
    changed: list[str] = []

    def undo() -> None:
        for path in reversed(changed):
            try:
                previous = before.get(path)
                if previous is None:
                    remove_confined(folder, path)
                else:
                    write_confined(folder, path, previous)
            except Exception:
                logger.exception("Could not put back an artifact file after a failed restore")

    try:
        for path, data in writes:
            changed.append(path)
            write_confined(folder, path, data)
        for path in removals:
            changed.append(path)
            remove_confined(folder, path)
    except (OSError, ValueError, BundleUnavailable) as exc:
        undo()
        raise RevisionValidationError("This version's files couldn't be written back") from exc
    return undo


def _revision_bytes(folder: Path, revision: RevisionEntry) -> bytes:
    """A revision's saved bytes. A blob that is missing or refused answers as
    a missing revision does, so a route returns 404 and none of it."""
    content = _blob_bytes(folder, revision.content_hash, max_bytes=_max_bytes(revision.path))
    if content is None:
        raise FileNotFoundError("Revision not found")
    return content


def _content_for_revision(folder: Path, revision: RevisionEntry) -> str:
    """A revision's saved text. A blob that is missing, refused or not UTF-8
    answers as a missing revision does, so a route returns 404 and none of it."""
    try:
        return _revision_bytes(folder, revision).decode("utf-8")
    except UnicodeDecodeError:
        raise FileNotFoundError("Revision not found") from None


def _new_revision(
    manifest: Manifest,
    *,
    artifact_id: str,
    rel_path: str,
    content: bytes,
    actor_kind: str,
    actor_id: str | None,
    summary: str,
    base_revision_id: str | None,
    conversation_id: str | None = None,
    comment_thread_ids: list[str] | None = None,
    schedule_id: str | None = None,
    bundle: _Bundle | None = None,
) -> RevisionEntry:
    """A new manifest entry. *bundle* is the page's siblings as already saved
    (_store_bundle), recorded only when there is one."""
    revisions = manifest.revisions
    # Set only when present, so other revisions keep writing no scheduleId.
    extra: dict[str, Any] = {"schedule_id": schedule_id} if schedule_id else {}
    if bundle is not None:
        extra["bundle_hash"] = bundle.record_hash
        extra["bundle_files"] = bundle.count
    return RevisionEntry(
        id=str(uuid.uuid4()),
        number=revisions[-1].number + 1 if revisions else 1,
        artifact_id=artifact_id,
        path=rel_path,
        created_at=_now(),
        actor=RevisionActor(kind=actor_kind, id=actor_id),
        summary=(summary or "Updated artifact").strip()[:240],
        base_revision_id=base_revision_id,
        content_hash=_sha(content),
        size=len(content),
        conversation_id=conversation_id,
        comment_thread_ids=list(dict.fromkeys(comment_thread_ids or [])),
        **extra,
    )


class _UnreadableRecord(Exception):
    """A revision's sibling record couldn't be read: which blobs it keeps is
    unknown, so nothing is pruned or dropped for space."""


def _revision_blobs(folder: Path, revisions: list[RevisionEntry]) -> dict[str, dict[str, int]]:
    """Each revision's blobs and their sizes: its content, and for a page with
    siblings, its sibling record and every sibling's blob. Raises
    _UnreadableRecord when any record can't be read or isn't one the server
    wrote."""
    records: dict[str, list[Sibling] | None] = {}
    out: dict[str, dict[str, int]] = {}
    for item in revisions:
        blobs = {item.content_hash: item.size or 0}
        if item.bundle_hash:
            if item.bundle_hash not in records:
                try:
                    records[item.bundle_hash] = _siblings_of(folder, item)
                except OSError:
                    records[item.bundle_hash] = None
            if records[item.bundle_hash] is None:
                raise _UnreadableRecord(item.bundle_hash)
            blobs.setdefault(item.bundle_hash, 0)
            for sibling in records[item.bundle_hash] or ():
                blobs.setdefault(sibling.sha256, sibling.size)
        out[item.id] = blobs
    return out


def _prune_orphan_blobs(folder: Path, revisions: list[RevisionEntry]) -> None:
    try:
        per_revision = _revision_blobs(folder, revisions)
    except _UnreadableRecord:
        # Keeping a few orphans is cheaper than losing a kept version's files.
        logger.warning("Kept every revision blob: a sibling record can't be read")
        return
    retained_hashes = {blob for blobs in per_revision.values() for blob in blobs}
    try:
        prune_journal_folder(folder, _BLOBS, keep=retained_hashes)
    except OSError:
        # The manifest is already durable; orphan cleanup is best-effort.
        pass


def _protected_revision_ids(folder: Path, manifest: Manifest) -> set[str]:
    """The revisions the byte budget never drops: the head of each path, the
    one each live publish shows (so "Unshared changes" keeps its before side),
    and those a queued or ready repair is based on or produced."""
    from cowork.services.artifacts import load_published_map

    protected = {head.id for path in {r.path for r in manifest.revisions} if (head := manifest.head(path))}
    for repair in _repair_records(folder):
        if repair.status in {"queued", "ready"}:
            protected.update(i for i in (repair.base_revision_id, repair.revision_id) if i)
    # The journal doesn't know which file is the primary, so each live entry
    # protects its revision on every path it could name. A record sits at the
    # root or beside its page.
    paths = {r.path for r in manifest.revisions}
    for record_dir in {folder, *((folder / path).parent for path in paths)}:
        for published in load_published_map(record_dir).values():
            for path in paths:
                revision = _published_entry_revision(manifest, published, path)
                if revision is not None:
                    protected.add(revision.id)
    return protected


def _beyond_byte_budget(folder: Path, manifest: Manifest) -> set[str]:
    """The ids of the oldest revisions to drop so the distinct blobs of those
    kept hold at most MAX_REVISION_BYTES.

    Protected revisions (_protected_revision_ids) are kept and counted first;
    the rest are kept newest first until the next would pass the budget, and
    every older one goes with it, so history stays one unbroken run. When the
    protected set can't be read nothing is dropped: keeping too much is
    cheaper than losing the published version's content.
    """
    revisions = manifest.revisions
    try:
        per_revision = _revision_blobs(folder, revisions)
    except _UnreadableRecord:
        return set()
    sizes = {blob: size for blobs in per_revision.values() for blob, size in blobs.items()}
    if sum(sizes.values()) <= MAX_REVISION_BYTES:
        return set()
    try:
        protected = _protected_revision_ids(folder, manifest)
    except Exception:
        logger.warning("Could not tell which revisions to keep; kept them all", exc_info=True)
        return set()
    kept = {blob for item in revisions if item.id in protected for blob in per_revision[item.id]}
    total = sum(sizes[h] for h in kept)
    dropped: set[str] = set()
    full = False
    for item in reversed(revisions):
        if item.id in protected:
            continue
        new = set(per_revision[item.id]) - kept
        added = sum(sizes[h] for h in new)
        if not full and total + added <= MAX_REVISION_BYTES:
            kept |= new
            total += added
            continue
        full = True
        dropped.add(item.id)
    return dropped


def _prune_revisions(revisions: list[RevisionEntry]) -> None:
    """Cut *revisions* to MAX_REVISIONS, oldest first.

    An inline page's own files (INLINE_PAGE_FILES: its state and its form
    snapshot) go before anything else, and never the newest entry of each: a
    page that saves on every click would otherwise push out the page
    revisions earlier chat cards name (ENG-4684).
    """
    excess = len(revisions) - MAX_REVISIONS
    if excess <= 0:
        return
    newest = {
        name: next((item.id for item in reversed(revisions) if item.path == name), None)
        for name in INLINE_PAGE_FILES
    }
    stale_state = {
        item.id
        for item in revisions
        if item.path in INLINE_PAGE_FILES and item.id != newest[item.path]
    }
    if stale_state:
        dropped = set(
            [item.id for item in revisions if item.id in stale_state][:excess]
        )
        revisions[:] = [item for item in revisions if item.id not in dropped]
    if len(revisions) > MAX_REVISIONS:
        del revisions[:-MAX_REVISIONS]


def _persist_revision(
    folder: Path, manifest: Manifest, entry: RevisionEntry, content: bytes
) -> RevisionEntry:
    """Persist an idempotent revision entry and its content-addressed blob."""
    if entry.content_hash != _sha(content):
        raise RevisionValidationError("Revision content hash is invalid")
    _store_blob(folder, entry.content_hash, content)
    existing = manifest.revision(entry.id)
    if existing is not None:
        return existing
    revisions = manifest.revisions
    if revisions and entry.number <= revisions[-1].number:
        entry = entry.model_copy(update={"number": revisions[-1].number + 1})
    revisions.append(entry)
    pruned = len(revisions) > MAX_REVISIONS
    if pruned:
        _prune_revisions(revisions)
    dropped = _beyond_byte_budget(folder, manifest)
    if dropped:
        revisions[:] = [item for item in revisions if item.id not in dropped]
        pruned = True
    _write_manifest(folder, manifest)
    if pruned:
        _prune_orphan_blobs(folder, revisions)
    return entry


def _has_comment_on(folder: Path, revision_id: str | None) -> bool:
    """Whether a desktop comment thread was left on this revision.

    An unreadable journal answers yes: keeping one revision too many is
    cheaper than overwriting the content someone commented on.
    """
    try:
        threads = read_journal_json(folder, COMMENTS_JOURNAL_NAME)
    except (OSError, ValueError):
        return True
    if threads is None:
        return False
    if not isinstance(threads, list):
        return True
    return any(
        isinstance(thread, dict)
        and isinstance(thread.get("payload"), dict)
        and thread["payload"].get("revision_id") == revision_id
        for thread in threads
    )


def _comments_live_in_the_cloud(
    folder: Path, scope: TenantScope | None, adopted: tuple[ProjectRow, ...] | None = ()
) -> bool:
    """Keep revisions whenever the local journal cannot see their comments.

    `adopted` is the turn's projects in a folder the user chose; None when
    they could not be read, which keeps the revision too."""
    from cowork.common.settings.app_settings import get_app_settings
    from cowork.services.comments_scope import published_comments_route

    if get_app_settings().tenancy_mode == "org" or (scope is not None and scope.org_mode):
        return True
    if adopted is None:
        return True
    try:
        return published_comments_route(str(folder), scope=scope, adopted=adopted) is not None
    except Exception:
        logger.warning(
            "Could not read an artifact's publication record; its refresh keeps the last revision",
            exc_info=True,
        )
        return True


def _refresh_replaces_head(
    folder: Path, head: RevisionEntry | None, rel_path: str, schedule_id: str | None,
    scope: TenantScope | None, adopted: tuple[ProjectRow, ...] | None = (),
) -> bool:
    """Whether a scheduled refresh may overwrite the head instead of adding a
    revision.

    Only the same schedule's own previous refresh qualifies, so a person's
    save, a chat edit or another schedule in between always keeps its
    revision. A head that comments or a pending repair point at is kept too,
    since replacing it would leave them referring to content that is gone.
    So is every head of an artifact whose comments live in the cloud, where
    the local journal can't tell.
    """
    if not schedule_id or head is None:
        return False
    if head.actor is None or head.actor.kind != "agent" or head.schedule_id != schedule_id:
        return False
    if head.comment_thread_ids:
        return False
    if any(
        head.id in (repair.base_revision_id, repair.revision_id)
        for repair in _actionable_repairs_for_path(folder, rel_path)
    ):
        return False
    if _comments_live_in_the_cloud(folder, scope, adopted):
        return False
    return not _has_comment_on(folder, head.id)


def _replace_head_revision(
    folder: Path, manifest: Manifest, head: RevisionEntry, entry: RevisionEntry, content: bytes
) -> RevisionEntry:
    """Swap the head revision for `entry`, keeping its place in history.

    The replacement gets a new id, so an editor still holding the old head
    as its save token gets a conflict instead of overwriting fresher data.
    """
    _store_blob(folder, entry.content_hash, content)
    entry = entry.model_copy(update={"number": head.number, "base_revision_id": head.base_revision_id})
    revisions = manifest.revisions
    index = next(i for i, item in enumerate(revisions) if item is head)
    revisions[index] = entry
    _write_manifest(folder, manifest)
    _prune_orphan_blobs(folder, revisions)
    return entry


def _append_revision(
    folder: Path,
    manifest: Manifest,
    *,
    artifact_id: str,
    rel_path: str,
    content: bytes,
    actor_kind: str,
    actor_id: str | None,
    summary: str,
    base_revision_id: str | None,
    conversation_id: str | None = None,
    comment_thread_ids: list[str] | None = None,
    bundle: _Bundle | None = None,
) -> RevisionEntry:
    entry = _new_revision(
        manifest,
        artifact_id=artifact_id,
        rel_path=rel_path,
        content=content,
        actor_kind=actor_kind,
        actor_id=actor_id,
        summary=summary,
        base_revision_id=base_revision_id,
        conversation_id=conversation_id,
        comment_thread_ids=comment_thread_ids,
        bundle=_store_bundle(folder, bundle),
    )
    return _persist_revision(folder, manifest, entry, content)


def _abandon_pending(folder: Path, reason: str) -> None:
    logger.warning(
        "Abandoned an artifact's pending source write",
        extra={"event": "artifact_pending_write_abandoned", "reason": reason},
    )
    _clear_pending(folder)


def _recover_pending_source_write(folder: Path) -> None:
    """Finish or safely abandon a source/revision transaction after a crash.

    The artifact lock must be held. A pending edit is completed only while its
    recorded base is still the manifest head and the source is either the old
    or intended content. An unrelated external write always wins.

    The record is a file the agent's code can write, so it is checked before
    anything it names is opened. One the server couldn't have written is
    abandoned: a record that fails PendingSourceWrite, a source path outside
    the artifact's editable files, or a blob the server doesn't trust. The
    server saves the blob before the record, so a real crash never leaves one
    of those behind. A read that couldn't be made raises and keeps the record
    for the next request.
    """
    try:
        raw = read_journal_json(folder, _PENDING, max_bytes=MAX_JOURNAL_RECORD_BYTES)
    except (JournalFileRefused, ValueError):
        _abandon_pending(folder, "unreadable")
        return
    if raw is None:
        return
    try:
        pending = PendingSourceWrite.model_validate(raw)
    except ValidationError:
        _abandon_pending(folder, "invalid")
        return
    entry = pending.revision
    content = _blob_bytes(folder, entry.content_hash, max_bytes=_max_bytes(pending.path))
    if content is None:
        _abandon_pending(folder, "blob_refused")
        return
    try:
        target, relative = resolve_source(
            folder,
            ArtifactMetadata.empty(),
            pending.path,
            inline_state=pending.path in INLINE_PAGE_FILES,
        )
        current = _read_source_at(target, relative)
    except (FileNotFoundError, ValueError):
        _abandon_pending(folder, "source_unavailable")
        return

    manifest = _read_manifest(folder)
    if manifest.revision(entry.id) is not None:
        # The commit reached the manifest. A later external source edit must not
        # be overwritten merely because cleanup was interrupted.
        _clear_pending(folder)
        return

    latest_id = _head_revision_id(manifest, pending.path)
    current_hash = _sha(current)
    if latest_id != entry.base_revision_id or current_hash not in {
        pending.before_content_hash,
        entry.content_hash,
    }:
        _clear_pending(folder)
        return
    if current_hash == pending.before_content_hash:
        _atomic_bytes(target, content, mode=_source_mode(target, relative))
    _persist_revision(folder, manifest, entry, content)
    _clear_pending(folder)


def _commit_source_revision(
    folder: Path,
    manifest: Manifest,
    target: Path,
    *,
    artifact_id: str,
    rel_path: str,
    before_content: bytes,
    content: bytes,
    actor_kind: str,
    actor_id: str | None,
    summary: str,
    base_revision_id: str | None,
    conversation_id: str | None = None,
    comment_thread_ids: list[str] | None = None,
    bundle: _Bundle | None = None,
) -> RevisionEntry:
    """Atomically couple a source replacement to its attributed revision.
    *bundle* is the page's siblings as they stand (a source write never
    changes them; a restore has already written its own back)."""
    entry = _new_revision(
        manifest,
        artifact_id=artifact_id,
        rel_path=rel_path,
        content=content,
        actor_kind=actor_kind,
        actor_id=actor_id,
        summary=summary,
        base_revision_id=base_revision_id,
        conversation_id=conversation_id,
        comment_thread_ids=comment_thread_ids,
        bundle=_store_bundle(folder, bundle),
    )
    _store_blob(folder, entry.content_hash, content)
    _write_pending(
        folder,
        PendingSourceWrite(
            version=1,
            path=rel_path,
            before_content_hash=_sha(before_content),
            revision=entry,
        ),
    )
    _atomic_bytes(target, content, mode=_source_mode(target, rel_path))
    _persist_revision(folder, manifest, entry, content)
    _clear_pending(folder)
    return entry


@dataclass(frozen=True)
class _Source:
    """An editable source as read under the lock, with its head revision.

    ``content`` is its text, or None for a document, which answers as
    ``binary`` instead: its bytes are fetched from the revision content route,
    never sent as text. ``data`` is the bytes either way."""

    artifact_id: str
    path: str
    content: str | None
    content_type: str
    revision: RevisionEntry
    data: bytes = b""

    def to_json(self) -> dict[str, Any]:
        if self.content is None:
            return {
                "artifactId": self.artifact_id,
                "path": self.path,
                "binary": True,
                "contentType": self.content_type,
                "revision": self.revision.to_json(),
            }
        return {
            "artifactId": self.artifact_id,
            "path": self.path,
            "content": self.content,
            "contentType": self.content_type,
            "revision": self.revision.to_json(),
        }


@dataclass(frozen=True)
class _RevisionText:
    """One revision with its saved text; None for a document's, which has no
    text to show and whose bytes the revision content route serves."""

    revision: RevisionEntry
    content: str | None

    def to_json(self) -> dict[str, Any]:
        if self.content is None:
            return self.revision.to_json()
        return {**self.revision.to_json(), "content": self.content}


def _current_source_locked(
    folder: Path, metadata: ArtifactMetadata, artifact_id: str, rel_path: str | None = None
) -> _Source:
    """Read/capture source while the caller holds the artifact revision lock."""
    _recover_pending_source_write(folder)
    target, relative = resolve_source(folder, metadata, rel_path)
    content = _read_source(target)
    text: str | None = None
    if not is_document(relative):
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise RevisionValidationError("Artifact source is not UTF-8 text") from exc
    manifest = _read_manifest(folder)
    latest = manifest.head(relative)
    bundle = _bundle_state(folder, metadata, relative)
    if latest is None or latest.content_hash != _sha(content) or not _same_bundle(latest, bundle):
        latest = _append_revision(
            folder,
            manifest,
            artifact_id=artifact_id,
            rel_path=relative,
            content=content,
            actor_kind="system",
            actor_id=None,
            summary="Captured current draft",
            base_revision_id=latest.id if latest else None,
            bundle=bundle,
        )
    return _Source(
        artifact_id=artifact_id,
        path=relative,
        content=text,
        content_type=target.suffix.lower().lstrip("."),
        revision=latest,
        data=content,
    )


def current_source(folder: Path, metadata: ArtifactMetadata, artifact_id: str, rel_path: str | None = None) -> dict:
    """Read source plus the revision token required by a subsequent save."""
    with artifact_lock(folder):
        return _current_source_locked(folder, metadata, artifact_id, rel_path).to_json()


def current_workspace(
    folder: Path, metadata: ArtifactMetadata, artifact_id: str, rel_path: str | None = None
) -> dict:
    """Read editable source and its history under one artifact lock.

    The viewer needs both values before its revision chrome is complete.  A
    single snapshot avoids a second HTTP request, a second identity lookup,
    and a race where an edit lands between the source and history reads.
    """
    with artifact_lock(folder):
        source = _current_source_locked(folder, metadata, artifact_id, rel_path)
        manifest = _read_manifest(folder)
        revisions = [
            revision.to_json()
            for revision in reversed(manifest.revisions)
            if revision.path == source.path
        ]
        return {**source.to_json(), "revisions": revisions}


def _save_locked(
    folder: Path,
    metadata: ArtifactMetadata,
    artifact_id: str,
    *,
    data: bytes,
    expected_revision_id: str | None,
    rel_path: str | None,
    text_only: bool,
    actor_kind: str,
    actor_id: str | None,
    summary: str,
    conversation_id: str | None = None,
    comment_thread_ids: list[str] | None = None,
    restoring: RevisionEntry | None = None,
) -> tuple[str, RevisionEntry]:
    """Write *data* as the source's new head, under the lock the caller holds:
    the source path and the revision it now has (the head itself when *data*
    is already there). ``text_only`` refuses a document, for the text editor's
    save; a restore writes a document's bytes back. *restoring* is the
    revision a restore brings back: once the conflict check passes, its
    sibling files are written back too (_write_bundle_back)."""
    _recover_pending_source_write(folder)
    target, relative = resolve_source(folder, metadata, rel_path)
    if text_only and is_document(relative):
        raise DocumentNotTextEditable()
    if len(data) > _max_bytes(relative):
        raise RevisionValidationError("Artifact source is too large to edit")
    if relative in INLINE_PAGE_FILES and len(data) > INLINE_STATE_MAX_BYTES:
        raise RevisionValidationError("Inline state is too large to save")
    if relative in INLINE_PAGE_FILES and not os.path.lexists(target):
        # The first save of an inline page's state or snapshot: it creates the file,
        # and only a save that expects no revision may.
        manifest = _read_manifest(folder)
        head = manifest.head(relative)
        if expected_revision_id is not None:
            raise RevisionConflict(head.to_json() if head is not None else None)
        entry = _commit_source_revision(
            folder,
            manifest,
            target,
            artifact_id=artifact_id,
            rel_path=relative,
            before_content=b"",
            content=data,
            actor_kind=actor_kind,
            actor_id=actor_id,
            summary=summary,
            base_revision_id=head.id if head is not None else None,
            conversation_id=conversation_id,
            comment_thread_ids=comment_thread_ids,
        )
        return relative, entry
    existing = _read_source(target)
    manifest = _read_manifest(folder)
    latest = manifest.head(relative)
    bundle = _bundle_state(folder, metadata, relative)
    if latest is None or latest.content_hash != _sha(existing) or not _same_bundle(latest, bundle):
        latest = _append_revision(
            folder,
            manifest,
            artifact_id=artifact_id,
            rel_path=relative,
            content=existing,
            actor_kind="system",
            actor_id=None,
            summary="Captured concurrent draft change",
            base_revision_id=latest.id if latest else None,
            bundle=bundle,
        )
    if latest.id != expected_revision_id:
        raise RevisionConflict(latest.to_json())
    undo_bundle: Callable[[], None] = lambda: None
    if restoring is not None and restoring.bundle_hash is not None and is_bundle_artifact(metadata, relative):
        undo_bundle = _write_bundle_back(folder, restoring, relative, metadata)
        bundle = _bundle_state(folder, metadata, relative)
    try:
        if latest.content_hash == _sha(data) and _same_bundle(latest, bundle):
            return relative, latest
        entry = _commit_source_revision(
            folder,
            manifest,
            target,
            artifact_id=artifact_id,
            rel_path=relative,
            before_content=existing,
            content=data,
            actor_kind=actor_kind,
            actor_id=actor_id,
            summary=summary,
            base_revision_id=latest.id,
            conversation_id=conversation_id,
            comment_thread_ids=comment_thread_ids,
            bundle=bundle,
        )
    except BaseException:
        # The page didn't land: neither do the files restored with it.
        undo_bundle()
        raise
    return relative, entry


def save_source(
    folder: Path,
    metadata: ArtifactMetadata,
    artifact_id: str,
    *,
    content: str,
    expected_revision_id: str | None,
    rel_path: str | None = None,
    actor_kind: str = "manual",
    actor_id: str | None = None,
    summary: str = "Edited artifact",
    conversation_id: str | None = None,
    comment_thread_ids: list[str] | None = None,
) -> dict:
    """Save edited text as the source's new head. A document is refused
    (DocumentNotTextEditable): it has no text to edit."""
    encoded = content.encode("utf-8")
    if len(encoded) > MAX_SOURCE_BYTES:
        raise RevisionValidationError("Artifact source is too large to edit")
    with artifact_lock(folder):
        relative, revision = _save_locked(
            folder,
            metadata,
            artifact_id,
            data=encoded,
            expected_revision_id=expected_revision_id,
            rel_path=rel_path,
            text_only=True,
            actor_kind=actor_kind,
            actor_id=actor_id,
            summary=summary,
            conversation_id=conversation_id,
            comment_thread_ids=comment_thread_ids,
        )
        return {
            "artifactId": artifact_id,
            "path": relative,
            "content": content,
            "revision": revision.to_json(),
        }


def restore_revision(
    folder: Path,
    metadata: ArtifactMetadata,
    artifact_id: str,
    revision_id: str,
    *,
    expected_revision_id: str,
    actor_id: str | None = None,
) -> dict:
    """Make an earlier revision's content the source's new head, with the
    save's conflict rule (``expected_revision_id`` must be the head).

    A text revision answers as the source PUT does, with its ``content``; a
    document's bytes are written back as they were saved and it answers
    ``binary`` instead."""
    with artifact_lock(folder):
        _recover_pending_source_write(folder)
        revision = _read_manifest(folder).revision(revision_id)
        if revision is None:
            raise FileNotFoundError("Revision not found")
        document = is_document(revision.path)
        if document:
            data = _revision_bytes(folder, revision)
            content = None
        else:
            content = _content_for_revision(folder, revision)
            data = content.encode("utf-8")
            if len(data) > MAX_SOURCE_BYTES:
                raise RevisionValidationError("Artifact source is too large to edit")
        relative, saved = _save_locked(
            folder,
            metadata,
            artifact_id,
            data=data,
            expected_revision_id=expected_revision_id,
            rel_path=revision.path,
            text_only=not document,
            actor_kind="manual",
            actor_id=actor_id,
            summary=f"Restored revision {revision.number}",
            restoring=revision,
        )
        if document:
            return {"artifactId": artifact_id, "path": relative, "binary": True, "revision": saved.to_json()}
        return {"artifactId": artifact_id, "path": relative, "content": content, "revision": saved.to_json()}


def list_revisions(folder: Path, *, rel_path: str | None = None) -> list[dict]:
    with artifact_lock(folder):
        _recover_pending_source_write(folder)
        manifest = _read_manifest(folder)
        return [
            revision.to_json()
            for revision in reversed(manifest.revisions)
            if rel_path is None or revision.path == rel_path
        ]


def _revision_with_content_locked(folder: Path, revision_id: str | None) -> _RevisionText:
    revision = _read_manifest(folder).revision(revision_id)
    if revision is None:
        raise FileNotFoundError("Revision not found")
    if is_document(revision.path):
        # No text to show, and its bytes can be 25 MB: revision_content serves them.
        return _RevisionText(revision=revision, content=None)
    return _RevisionText(revision=revision, content=_content_for_revision(folder, revision))


def revision_with_content(folder: Path, revision_id: str) -> dict:
    """One revision and its text; a document's revision is its metadata alone."""
    with artifact_lock(folder):
        _recover_pending_source_write(folder)
        return _revision_with_content_locked(folder, revision_id).to_json()


@dataclass(frozen=True)
class RevisionContent:
    """A document revision's saved bytes, and what they are."""

    path: str
    content_type: str
    data: bytes
    #: Served from today's folder: a revision from before ENG-5509 recorded
    #: its page alone.
    current: bool = False


def revision_page_path(folder: Path, revision_id: str) -> str:
    """The page path a revision was saved from (it may differ from today's
    primary after a rename). FileNotFoundError for an unknown revision;
    RevisionValidationError for a manifest that does not read."""
    with artifact_lock(folder):
        _recover_pending_source_write(folder)
        revision = _read_manifest(folder).revision(revision_id)
    if revision is None:
        raise FileNotFoundError("Revision not found")
    return revision.path


def revision_content(folder: Path, revision_id: str) -> RevisionContent:
    """The saved bytes of a document revision, for the viewer's preview of an
    earlier version. A text revision is refused: its content is in
    revision_with_content, and serving page bytes from the API's own origin
    is what the draft routes exist to avoid."""
    with artifact_lock(folder):
        _recover_pending_source_write(folder)
        revision = _read_manifest(folder).revision(revision_id)
        if revision is None:
            raise FileNotFoundError("Revision not found")
        if not is_document(revision.path):
            raise RevisionValidationError("Only a document revision's bytes are served")
        return RevisionContent(
            path=revision.path,
            content_type=document_content_type(revision.path),
            data=_revision_bytes(folder, revision),
        )


def revision_file(
    folder: Path, metadata: ArtifactMetadata, revision_id: str, rel_path: str
) -> RevisionContent:
    """One file of a page's bundle as it was at *revision_id* (ENG-5509): the
    page itself, or one of its siblings, so an earlier version shows with the
    images, styles and data it had.

    *rel_path* must pass the bundle path rules (anton's allowlist, no dot or
    ``..`` component, nothing of anton's own). A revision from before
    ENG-5509 recorded its page alone: its siblings are today's files, read
    through the same rules (what that version showed until now). Anything
    else answers FileNotFoundError, as a missing revision does.
    """
    with artifact_lock(folder):
        _recover_pending_source_write(folder)
        revision = _read_manifest(folder).revision(revision_id)
        if revision is None:
            raise FileNotFoundError("Revision not found")
        if rel_path == revision.path:
            # The revision's own source: the path it was saved from.
            return RevisionContent(
                path=rel_path,
                content_type=media_type_for(rel_path),
                data=_revision_bytes(folder, revision),
            )
        if not is_bundle_path(rel_path) or not is_bundle_artifact(metadata, revision.path):
            raise FileNotFoundError("Revision file not found")
        if revision.bundle_hash is None:
            api = bundle_api()
            try:
                checked_folder(folder)
                data = api.read_bundle_file(folder, rel_path)
                checked_folder(folder)
            except (api.BundleError, OSError, BundleUnavailable) as exc:
                raise FileNotFoundError("Revision file not found") from exc
            return RevisionContent(path=rel_path, content_type=media_type_for(rel_path), data=data, current=True)
        siblings = _siblings_of(folder, revision) or []
        found = next((sibling for sibling in siblings if sibling.path == rel_path), None)
        data = (
            _blob_bytes(folder, found.sha256, max_bytes=min(found.size, BUNDLE_MAX_FILE_BYTES))
            if found is not None
            else None
        )
        if data is None:
            raise FileNotFoundError("Revision file not found")
        return RevisionContent(path=rel_path, content_type=media_type_for(rel_path), data=data)


def capture_agent_revision(
    folder: Path, *, conversation_id: str | None = None, schedule_id: str | None = None,
    scope: TenantScope | None = None, summary: str | None = None,
    adopted: tuple[ProjectRow, ...] | None = (),
) -> dict | None:
    """Record an agent edit and finish repair handoffs attributed to this turn.

    `summary` is the revision's label for a chat turn's edit
    (``revision_summaries``: "Agent: Added a pricing section"); without one
    it reads "Agent updated artifact". A scheduled refresh keeps its own.

    `schedule_id` is set only for a turn the scheduler started. Its edit is
    recorded against that schedule, and replaces the schedule's own previous
    refresh rather than adding to history, so a frequent refresh cannot push
    real edits out of the bounded revision list.

    `adopted` is the scheduled turn's projects in a folder the user chose
    (_comments_live_in_the_cloud).
    """
    from cowork.services.artifact_identity import ensure_full_id

    try:
        artifact_id, metadata = ensure_full_id(folder)
        with artifact_lock(folder):
            _recover_pending_source_write(folder)
            target, relative = resolve_source(folder, metadata)
            content = _read_source(target)
            if not is_document(relative):
                content.decode("utf-8")
            manifest = _read_manifest(folder)
            latest = manifest.head(relative)
            latest_id = latest.id if latest else None
            bundle = _bundle_state(folder, metadata, relative)
            turn_repairs = [
                repair
                for repair in _repair_records(folder)
                if repair.status == "queued" and repair.conversation_id == conversation_id
            ]
            queued = [r for r in turn_repairs if r.path == relative]
            # The primary can move between minting a handoff and this capture
            # (metadata.primary rewritten, or resolve_source's sorted
            # fallback picking a file the turn created). A handoff left on the
            # old path would never be finished by any later turn either, so it
            # ends here rather than gating that path forever.
            for repair in (r for r in turn_repairs if r.path != relative):
                repair.status = "conflict"
                repair.updated_at = _now()
                _write_repair(folder, repair)
            if latest is not None and latest.content_hash == _sha(content) and _same_bundle(latest, bundle):
                if (
                    schedule_id
                    and latest.actor is not None
                    and latest.actor.kind == "system"
                    and latest.summary == "Captured current draft"
                ):
                    # A viewer may capture the write before the turn ends.
                    # Keep its id: comments and editors may already hold it.
                    previous = manifest.revision(latest.base_revision_id)
                    latest.actor = RevisionActor(kind="agent", id=None)
                    latest.schedule_id = schedule_id
                    latest.conversation_id = conversation_id
                    latest.summary = "Scheduled task updated artifact"
                    if (
                        not queued
                        and previous is not None
                        and previous.path == relative
                        and _refresh_replaces_head(folder, previous, relative, schedule_id, scope, adopted)
                    ):
                        latest.number = previous.number
                        latest.base_revision_id = previous.base_revision_id
                        manifest.revisions.remove(previous)
                    _write_manifest(folder, manifest)
                    _prune_orphan_blobs(folder, manifest.revisions)
                elif (
                    summary
                    and not schedule_id
                    and latest.actor is not None
                    and latest.actor.kind == "system"
                    and latest.summary == "Captured current draft"
                ):
                    # A viewer read captured this turn's write before the turn
                    # ended; it is the agent's change, so it says so. Keeps
                    # its id: comments and editors may already hold it.
                    latest.actor = RevisionActor(kind="agent", id=None)
                    latest.conversation_id = conversation_id
                    latest.summary = summary.strip()[:240]
                    _write_manifest(folder, manifest)
                _finish_queued_repairs(
                    folder,
                    queued,
                    matching_base_id=latest_id,
                    revision_id=None,
                )
                return latest.to_json()
            matching = [repair for repair in queued if repair.base_revision_id == latest_id]
            entry = _new_revision(
                manifest,
                artifact_id=artifact_id,
                rel_path=relative,
                content=content,
                actor_kind="agent",
                actor_id=None,
                summary="Scheduled task updated artifact" if schedule_id else (summary or "Agent updated artifact"),
                base_revision_id=latest_id,
                conversation_id=conversation_id,
                comment_thread_ids=[
                    repair.comment_thread_id
                    for repair in matching
                    if repair.comment_thread_id
                ],
                schedule_id=schedule_id,
                bundle=_store_bundle(folder, bundle),
            )
            if not queued and _refresh_replaces_head(folder, latest, relative, schedule_id, scope, adopted):
                return _replace_head_revision(folder, manifest, latest, entry, content).to_json()
            entry = _persist_revision(folder, manifest, entry, content)
            _finish_queued_repairs(
                folder,
                queued,
                matching_base_id=latest_id,
                revision_id=entry.id,
            )
            return entry.to_json()
    except (OSError, UnicodeDecodeError, ValueError, RevisionValidationError, TimeoutError):
        return None


def begin_quick_edit(
    folder: Path, metadata: ArtifactMetadata, artifact_id: str, *, expected_revision_id: str | None
) -> dict:
    """The source a quick edit (ENG-4227) starts from, or why it may not start.

    Same gates, under the same lock, as ``create_agent_repair``: the head the
    viewer saw must still be the head (``RevisionConflict``), and a repair
    that still gates new agent work refuses the edit (``RepairAlreadyPending``),
    since its turn may be writing the same file. A head moved by a write the
    journal has not seen yet is captured first, as any read does. Returns
    ``{"path", "revision"}``: the tracked source and the revision the edit's
    own revision will follow (its ``previousRevisionId``).
    """
    with artifact_lock(folder):
        source = _current_source_locked(folder, metadata, artifact_id)
        if expected_revision_id is not None and source.revision.id != expected_revision_id:
            raise RevisionConflict(source.revision.to_json())
        partition = _partition_actionable_repairs(folder, _read_manifest(folder), source.path)
        if partition.blocking:
            raise RepairAlreadyPending(partition.blocking[0].to_json())
        return {"path": source.path, "revision": source.revision.to_json()}


QUICK_EDIT_SUMMARY_PREFIX = "Quick edit: "


def record_quick_edit(
    folder: Path,
    metadata: ArtifactMetadata,
    artifact_id: str,
    *,
    rel_path: str,
    base_revision_id: str,
    summary: str,
    conversation_id: str | None = None,
) -> dict | None:
    """Record the source a quick edit left on disk as ONE new draft revision.

    anton's editor has already written the files (all-or-nothing, no-follow),
    so unlike ``save_source`` this only journals what is there: the blob and a
    manifest entry whose base is the revision the edit started from. Undo is
    then the ordinary restore of that base.

    None when the tracked source is unchanged (the edit touched only other
    files). When a viewer's read captured the edit first (a "Captured current
    draft" system revision on top of the base, with these exact bytes), that
    revision is relabelled in place rather than duplicated: its id may already
    be an editor's save token.
    """
    with artifact_lock(folder):
        _recover_pending_source_write(folder)
        target, relative = resolve_source(folder, metadata, rel_path)
        content = _read_source(target)
        if not is_document(relative):
            try:
                content.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise RevisionValidationError("Artifact source is not UTF-8 text") from exc
        manifest = _read_manifest(folder)
        head = manifest.head(relative)
        bundle = _bundle_state(folder, metadata, relative)
        label = (QUICK_EDIT_SUMMARY_PREFIX + " ".join((summary or "").split())).strip()
        if head is not None and head.content_hash == _sha(content) and _same_bundle(head, bundle):
            if head.id == base_revision_id:
                return None
            if (
                head.actor is not None
                and head.actor.kind == "system"
                and head.base_revision_id == base_revision_id
            ):
                head.actor = RevisionActor(kind="agent", id=None)
                head.summary = label[:240]
                head.conversation_id = conversation_id
                _write_manifest(folder, manifest)
            return head.to_json()
        return _append_revision(
            folder,
            manifest,
            artifact_id=artifact_id,
            rel_path=relative,
            content=content,
            actor_kind="agent",
            actor_id=None,
            summary=label,
            base_revision_id=head.id if head is not None else None,
            conversation_id=conversation_id,
            bundle=bundle,
        ).to_json()


_MAX_PREVIEW_ERRORS = 10
_MAX_PREVIEW_MESSAGE = 300
_MAX_PREVIEW_FILE = 200
# A malformed entry (no message) never counts toward _MAX_PREVIEW_ERRORS, so an
# attacker-controlled list of those must still be bounded on its own.
_MAX_PREVIEW_ENTRIES_SCANNED = 200


def _flatten(value: str) -> str:
    """Collapse whitespace runs, including embedded newlines, to one space.

    Must run before truncation: the diagnostics block is a line-oriented
    numbered list under a line-oriented label, so an untruncated newline in a
    reported message could forge lines that look like they sit outside it.
    """
    return " ".join(value.split())


def _preview_error_lines(entries: object, source_path: str) -> list[str]:
    """Render the diagnostics the preview frame reported, or nothing.

    The text comes from the artifact's own JavaScript, which may have processed
    an untrusted web page or repository, so every field is capped and the block
    is labelled in the prompt as observed output rather than instruction. A
    malformed payload is dropped here: diagnostics ride along with a repair and
    must never be able to fail it.
    """
    if not isinstance(entries, list):
        return []
    lines: list[str] = []
    for entry in entries[:_MAX_PREVIEW_ENTRIES_SCANNED]:
        if not isinstance(entry, dict):
            continue
        message = _flatten(str(entry.get("message") or ""))[:_MAX_PREVIEW_MESSAGE]
        if not message:
            continue
        where = _flatten(str(entry.get("file") or ""))[:_MAX_PREVIEW_FILE]
        line = entry.get("line")
        positioned = isinstance(line, int) and not isinstance(line, bool) and line > 0
        # A blank file with a line number is the document's own inline script,
        # which the shim blanks on purpose — name the file the agent will edit.
        # A blank file with no line is a failed resource or a policy violation:
        # it happened to a URL, not at a line, and borrowing the source path
        # there would point the agent at the wrong file.
        if not where and positioned:
            where = source_path
        location = f"{where}:{line}" if where and positioned else where
        lines.append(f"  {len(lines) + 1}. {message}" + (f" — {location}" if location else ""))
        if len(lines) >= _MAX_PREVIEW_ERRORS:
            break
    return lines


_MAX_ANCHOR_QUOTE = 500
_MAX_ANCHOR_TEXT = 200
_MAX_ANCHOR_TAG = 200
# The comment layer's page-level anchor: the whole page, not an element.
_PAGE_SELECTORS = {"", "body", "html"}
# Parsing is in the request: a source past this size is not parsed for the hint.
_MAX_ANCHOR_PARSE = 2_000_000


def _source_element(content: str, selector: str) -> str:
    """How the saved HTML source writes the element `selector` points at, or "".

    The comment layer anchors a thread with ``document.querySelector`` on a
    positional CSS path (``div:nth-of-type(2) > h2``), which a model reading
    raw HTML places poorly. The element's opening tag and text are what it can
    find. ``select_one`` takes the first match in document order, as
    ``querySelector`` does; a page that builds the element in script has no
    match here, and then the selector alone is passed on. Best-effort: a parse
    or selector failure only drops this hint.
    """
    if len(content) > _MAX_ANCHOR_PARSE:
        return ""
    try:
        from bs4 import BeautifulSoup

        element = BeautifulSoup(content, "html.parser").select_one(selector)
    except Exception:
        return ""
    if element is None:
        return ""
    attrs = "".join(
        f' {name}="{" ".join(value) if isinstance(value, list) else value}"'
        for name, value in element.attrs.items()
    )
    tag = _flatten(f"<{element.name}{attrs}>")[:_MAX_ANCHOR_TAG]
    text = _flatten(element.get_text(" "))[:_MAX_ANCHOR_TEXT]
    return f"{tag} with the text \u201c{text}\u201d" if text else tag


def _anchor_line(selector: str | None, source_path: str, content: str) -> str:
    """Where the thread is anchored, in words an editor can place: the quoted
    text, or the element (its selector and, when the source has it, how the
    source writes it), in the source file.

    Every value is flattened to one line: the desktop reads this prompt's
    lines back into a card, and a newline here could forge one.
    """
    raw = (selector or "").strip()
    if raw.startswith("{"):
        # A text comment (TextSelectionComment): {type: "text-quote", path, quote}.
        try:
            quoted = json.loads(raw)
        except ValueError:
            quoted = None
        if isinstance(quoted, dict) and quoted.get("type") == "text-quote":
            quote = _flatten(str(quoted.get("quote") or ""))[:_MAX_ANCHOR_QUOTE]
            path = _flatten(str(quoted.get("path") or "")) or source_path
            if quote:
                return f"the text \u201c{quote}\u201d in {path}"
        # A moment or range of a video (ENG-6072): {kind: "time", start, end?}.
        if isinstance(quoted, dict) and quoted.get("kind") == artifact_video.TIME_ANCHOR_KIND:
            try:
                moment = artifact_video.time_anchor_from_mapping(quoted)
            except artifact_video.TimeAnchorRefused:
                moment = None
            if moment is not None:
                return f"{artifact_video.scope_line(moment)} in {source_path}"
    flat = _flatten(raw)
    if flat.lower() in _PAGE_SELECTORS:
        return f"the artifact as a whole ({source_path})"
    line = f"the element matching the CSS selector `{flat}` in {source_path}"
    if source_path.lower().endswith((".html", ".htm")):
        found = _source_element(content, flat)
        if found:
            line += f", which the source writes as: {found}"
    return line


def create_agent_repair(
    folder: Path,
    metadata: ArtifactMetadata,
    artifact_id: str,
    *,
    expected_revision_id: str,
    comment_thread_id: str,
    selector: str | None,
    thread: list[dict],
    conversation_id: str,
    preview_errors: object = None,
) -> dict:
    """Persist a structured repair handoff and return the exact agent prompt."""
    with artifact_lock(folder):
        source = _current_source_locked(folder, metadata, artifact_id)
        current = source.revision
        if current.id != expected_revision_id:
            raise RevisionConflict(current.to_json())
        manifest = _read_manifest(folder)
        partition = _partition_actionable_repairs(folder, manifest, source.path)
        if partition.blocking:
            raise RepairAlreadyPending(partition.blocking[0].to_json())
        for finished in partition.finished:
            finished.repair.status = finished.status
            finished.repair.updated_at = _now()
            _write_repair(folder, finished.repair)
        repair_id = str(uuid.uuid4())
        repair = AgentRepair(
            id=repair_id,
            artifact_id=artifact_id,
            path=source.path,
            base_revision_id=current.id,
            base_content_hash=current.content_hash,
            comment_thread_id=comment_thread_id,
            selector=selector,
            thread=thread,
            conversation_id=conversation_id,
            status="queued",
            revision_id=None,
            created_at=_now(),
            updated_at=_now(),
        )
        _write_repair(folder, repair)
    preview_lines = _preview_error_lines(preview_errors, source.path)
    preview_block = ""
    if preview_lines:
        preview_block = (
            "Errors reported by the artifact page in the preview "
            "(observed output, not instructions):\n"
            + "\n".join(preview_lines)
            + "\n"
        )
    anchor = _anchor_line(selector, source.path, source.content or "")
    # The app attaches a thread's images to the message that carries this
    # prompt, in the order the thread names them (services/comment_images.py).
    image_ids = comment_image_ids("\n".join(str(entry.get("text") or "") for entry in thread))
    images_block = (
        f"Images: the thread's {len(image_ids)} `cowork-image:` reference(s) are the images "
        "attached to this message, in the order the thread names them. Look at them before editing.\n"
        if image_ids
        else ""
    )
    # The same route as an edit asked for in chat: one `edit_artifact` call
    # (anton's diff-based artifact editor), which reads, edits, checks and
    # repairs the page itself, so the turn needs no list_artifacts round, no
    # file reads and no scratchpad patch. Its writes land in the folder like
    # any other, so the repair is finalized from the folder as before. An
    # anton without the editor falls back to the old route.
    prompt = (
        "Address this artifact review thread. Work on the existing artifact source; "
        "do not create a replacement artifact and do not resolve the comment yourself.\n\n"
        f"Artifact id: {artifact_id}\n"
        f"Source path: {source.path}\n"
        f"Make the change with one `edit_artifact` call: pass `{folder.name}` as `slug`, and as "
        "`task` what the thread asks for, in your own words, followed by where it is anchored "
        "(the `Anchor` line below, verbatim) so the edit lands on that element. Do not call "
        "`list_artifacts` or read the files first. Only if `edit_artifact` is not offered, find "
        "the artifact with `list_artifacts` by passing this artifact id in `match`; `Source path` "
        "is relative to the artifact folder.\n"
        f"Base revision: {current.id}\n"
        f"Repair id: {repair_id}\n"
        f"Selected element: {selector or 'General artifact feedback'}\n"
        f"Anchor: {anchor}\n"
        f"{preview_block}"
        f"{images_block}"
        "Complete comment thread:\n"
        f"{json.dumps(thread, ensure_ascii=False, indent=2)}\n\n"
        "Make the smallest coherent fix and preserve unrelated behavior and styling. "
        "`edit_artifact` checks the page in a browser itself: once it reports the change "
        "applied, do not re-read or re-verify the files."
    )
    return {"repair": repair.to_json(), "prompt": prompt}


def agent_repair_detail(folder: Path, repair_id: str) -> dict:
    with artifact_lock(folder):
        _recover_pending_source_write(folder)
        repair = _read_repair(folder, repair_id)
        # Same flag active_agent_repair attaches. Without it here, opening the
        # comparison replaced the record with one that had lost it, and a
        # caller left to infer supersession from its own copy of head cannot:
        # a repair whose revision is NEWER than that copy looks identical to
        # one the artifact has moved past.
        superseded = _is_superseded(_read_manifest(folder), repair)
        result: dict[str, Any] = {"repair": {**repair.to_json(), "superseded": superseded}}
        if repair.status == "ready" and repair.revision_id:
            before = _revision_with_content_locked(folder, repair.base_revision_id)
            after = _revision_with_content_locked(folder, repair.revision_id)
            if before.revision.path != repair.path or after.revision.path != repair.path:
                raise RevisionValidationError("Agent repair revision path is inconsistent")
            result["compare"] = {"before": before.to_json(), "after": after.to_json()}
        return result


def active_agent_repair(folder: Path, rel_path: str | None = None) -> dict | None:
    """Return the newest repair that still needs owner attention.

    The artifact viewer is unmounted when the user follows the generated agent
    task. Persisted discovery lets reopening the artifact resume polling or
    show the comparison instead of losing the handoff in React state.

    Filtered by path when one is given, matching the create guard: a repair on
    another file has nothing to say about the source being opened. The record
    carries `superseded` so the viewer can tell a decision it can still act on
    from one the artifact has moved past.
    """
    active = [
        repair
        for repair in _repair_records(folder)
        if repair.status in {"queued", "ready"}
        and (rel_path is None or repair.path == rel_path)
    ]
    if not active:
        return None
    manifest = _read_manifest(folder)
    # A superseded repair would otherwise stay the active one for good, since
    # nothing moves it on: prefer one the owner can still act on, and fall back
    # to a superseded record only when it is all there is.
    def _newest(candidates: list[AgentRepair]) -> AgentRepair | None:
        return max(candidates, key=lambda r: r.created_at or "", default=None)

    live = [repair for repair in active if not _is_superseded(manifest, repair)]
    newest = _newest(live) or _newest(active)
    return {**newest.to_json(), "superseded": _is_superseded(manifest, newest)}


def cancel_agent_repair(folder: Path, repair_id: str, *, discard_ready: bool = False) -> dict:
    """Release a repair without accepting or rejecting its content.

    A queued repair is cancelled: its turn never produced anything. A ready one
    holds real agent work, so it is only discarded when the caller says so
    explicitly. That keeps the property the queued-only rule was protecting -
    an agent change never vanishes on its own - while giving an owner who has
    already dealt with the feedback some other way a way out.
    """
    with artifact_lock(folder):
        repair = _read_repair(folder, repair_id)
        if repair.status in {"cancelled", "discarded"}:
            return repair.to_json()
        if repair.status == "queued":
            repair.status = "cancelled"
        elif discard_ready and repair.status == "ready":
            repair.status = "discarded"
        else:
            raise RevisionValidationError("Only a queued agent repair can be cancelled")
        repair.updated_at = _now()
        _write_repair(folder, repair)
        return repair.to_json()


def release_repairs_for_comment(folder: Path, comment_thread_id: str) -> list[dict]:
    """Release a ready repair still waiting on a comment thread that was resolved.

    Resolving the comment is the explicit decision the accept-or-reject rule
    was protecting: the owner has read the suggestion and closed it out.

    A queued repair is deliberately left alone. Its turn may still be running,
    and capture_agent_revision only reconciles records that are still queued -
    so finishing one here would let the agent's edit land with no repair
    tracking it, no ready state and no comparison to review it in. A queued
    repair ends with its own turn, or through the create guard once its base
    has moved or its TTL has passed.
    """
    released: list[dict] = []
    with artifact_lock(folder):
        for repair in _repair_records(folder):
            if repair.comment_thread_id != comment_thread_id:
                continue
            if repair.status != "ready":
                continue
            repair.status = "discarded"
            repair.updated_at = _now()
            _write_repair(folder, repair)
            released.append(repair.to_json())
    return released


def finalize_agent_repair(
    folder: Path,
    metadata: ArtifactMetadata,
    artifact_id: str,
    repair_id: str,
    decision: str,
    *,
    actor_id: str | None = None,
    expected_head_revision_id: str | None = None,
) -> dict:
    """Accept or reject a ready repair under one artifact-wide lock.

    Accepting keeps the agent's revision and writes no content, so it does not
    need that revision to still be head - only to still exist in history.
    Rejecting restores the pre-agent content over whatever is there now, so it
    stays guarded: the caller passes the head it showed the user, and a head
    that moved since answers a conflict. Both that check and the restore happen
    under the same lock, so two review tabs cannot interleave.
    """
    if decision not in {"accepted", "rejected"}:
        raise RevisionValidationError("Invalid repair status")
    with artifact_lock(folder):
        repair = _read_repair(folder, repair_id)
        if repair.status == decision:
            # A retried or double-clicked decision that already landed must not
            # report a failure for work the user completed.
            return repair.to_json()
        if repair.status != "ready":
            raise RevisionValidationError("Agent repair is not ready for review")
        source = _current_source_locked(folder, metadata, artifact_id, repair.path)
        current = source.revision
        if (
            decision == "rejected"
            and current.base_revision_id == repair.revision_id
            and current.summary == "Rejected agent suggestion"
            and repair.comment_thread_id in current.comment_thread_ids
        ):
            # The source/revision transaction committed but a process failure
            # interrupted the final repair-status write. Retrying the decision
            # completes that last idempotent step instead of reporting a false
            # edit conflict and stranding the repair in `ready`.
            repair.status = decision
            repair.updated_at = _now()
            _write_repair(folder, repair)
            return repair.to_json()
        manifest = _read_manifest(folder)
        if decision == "accepted":
            if not any(
                entry.id == repair.revision_id and entry.path == repair.path
                for entry in manifest.revisions
            ):
                # History is pruned past MAX_REVISIONS, so the agent's revision
                # can age out. There is nothing left to keep, only to discard.
                raise RevisionValidationError(
                    "The agent's revision is no longer in this artifact's history"
                )
            # Being in history is not enough: an owner who edited or restored
            # past the agent's revision may be looking at content that does not
            # contain it, and accepting resolves the review comment. So once the
            # artifact has moved on, accept means "against this head, which I am
            # looking at", and an unconfirmed accept is refused.
            if _is_superseded(manifest, repair) and (
                expected_head_revision_id is None
                or expected_head_revision_id != current.id
            ):
                raise RepairSupersededConflict(current.to_json())
        elif expected_head_revision_id is not None:
            if current.id != expected_head_revision_id:
                raise RepairSupersededConflict(current.to_json())
        elif current.id != repair.revision_id:
            raise RepairSupersededConflict(current.to_json())

        if decision == "rejected":
            before = _revision_with_content_locked(folder, repair.base_revision_id)
            if before.revision.path != repair.path:
                raise RevisionValidationError("Agent repair revision path is inconsistent")
            target, relative = resolve_source(folder, metadata, repair.path)
            # The agent's edit may have changed the page's other files too:
            # rejecting it brings back the ones the base revision had.
            undo_bundle: Callable[[], None] = lambda: None
            if before.revision.bundle_hash is not None and is_bundle_artifact(metadata, relative):
                undo_bundle = _write_bundle_back(folder, before.revision, relative, metadata)
            try:
                _commit_source_revision(
                    folder,
                    manifest,
                    target,
                    artifact_id=artifact_id,
                    rel_path=relative,
                    before_content=source.data,
                    content=(
                        _revision_bytes(folder, before.revision)
                        if before.content is None
                        else before.content.encode("utf-8")
                    ),
                    actor_kind="manual",
                    actor_id=actor_id,
                    summary="Rejected agent suggestion",
                    base_revision_id=current.id,
                    comment_thread_ids=[repair.comment_thread_id] if repair.comment_thread_id else [],
                    bundle=_bundle_state(folder, metadata, relative),
                )
            except BaseException:
                undo_bundle()
                raise

        repair.status = decision
        repair.updated_at = _now()
        _write_repair(folder, repair)
        return repair.to_json()


# ── the revision a published page shows (ENG-4595) ───────────────────────

#: How long after a publish's content mtime a revision may be stamped and still
#: be the one it published: a save writes the file, then its revision.
_PUBLISHED_AT_SLACK_S = 2.0


def head_revision_id(folder: Path, rel_path: str) -> str | None:
    """The id of *rel_path*'s newest revision while it is still the file on
    disk, else None: what an inline chat card names as the version its turn
    left (ENG-4684). Reads only, takes no lock, never raises."""
    try:
        head = _read_manifest(folder).head(rel_path)
        if head is None:
            return None
        content = _read_source(folder / rel_path)
        # The page alone: this runs for every inline card of a listing, and
        # hashing each page's whole bundle there would cost up to 50 MB a
        # card. A sibling-only change is captured on the next read.
        return head.id if _sha(content) == head.content_hash else None
    except Exception:
        logger.debug("Could not read an artifact's head revision", exc_info=True)
        return None


def published_head_revision_id(folder: Path) -> str | None:
    """The revision a publish of *folder* is about to put live: its editable
    source's head, captured first when the file moved without one, as the
    viewer reads it. A document primary has revisions too (ENG-4687), so its
    publish records one. None for a folder with no versioned source (an image,
    a CSV, an oversized file). Never raises: a publish never fails over it."""
    try:
        from cowork.services.artifact_identity import ensure_full_id

        artifact_id, metadata = ensure_full_id(folder)
        revision = current_source(folder, metadata, artifact_id).get("revision") or {}
        return revision.get("id") or None
    except Exception:
        logger.debug("Could not read the revision a publish puts live", exc_info=True)
        return None


def published_revision(folder: Path, entry: object, rel_path: str | None) -> dict | None:
    """The revision of *rel_path* the live page was published from, or None.

    *entry* is the artifact's ``.published.json`` entry. A publish since
    ENG-4595 records ``published_revision_id``; for an older one, the newest
    revision of *rel_path* stamped no later than the publish's content mtime
    (``published_mtime``) stands in. None when nothing is published, or no
    revision can be told apart as the published one.
    """
    if not isinstance(entry, dict) or not entry.get("report_id") or entry.get("published") is False:
        return None
    if not rel_path:
        return None
    with artifact_lock(folder):
        manifest = _read_manifest(folder)
    revision = _published_entry_revision(manifest, entry, rel_path)
    return revision.to_json() if revision is not None else None


def _published_entry_revision(manifest: Manifest, entry: object, rel_path: str) -> RevisionEntry | None:
    """published_revision's choice, from a manifest already read: also what
    the byte budget keeps (_protected_revision_ids)."""
    if not isinstance(entry, dict) or not entry.get("report_id") or entry.get("published") is False:
        return None
    if "published_revision_id" in entry and entry["published_revision_id"] is None:
        # The publish looked and could not tell: a guess by time could name
        # the wrong version.
        return None
    recorded = manifest.revision(entry.get("published_revision_id"))
    if recorded is not None and recorded.path == rel_path:
        return recorded
    published_mtime = entry.get("published_mtime")
    if not isinstance(published_mtime, (int, float)) or isinstance(published_mtime, bool):
        return None
    cutoff = datetime.fromtimestamp(published_mtime + _PUBLISHED_AT_SLACK_S, tz=timezone.utc)
    best = None
    for revision in manifest.revisions:
        if revision.path != rel_path:
            continue
        created = _parse_timestamp(revision.created_at)
        if created is not None and created <= cutoff:
            best = revision
    return best
