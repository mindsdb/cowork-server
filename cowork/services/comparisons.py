"""Model comparisons: one task, two models, side by side.

Each side is an ordinary conversation in its own hidden sandbox project, so the
turn path, streaming, history and artifacts need nothing new to run it. What a
comparison adds is containment, enforced here and at the few places a turn can
reach outside its project:

* the model and effort a side was created with are the ones every turn uses;
* connectors whose job is contacting people are switched off;
* memory is read but never written;
* nothing is published, and the fast-answer router is skipped so both sides
  are measured on the agent.

A conversation is contained exactly while its project is a sandbox. That is
the one test, rather than "has a side row": continuing a side moves its
conversation into a real project, and from then on it is an ordinary task.
"""

from __future__ import annotations

import asyncio
import errno
import hashlib
import logging
import os
import re
import stat as stat_module
from collections.abc import Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from sqlalchemy.orm import defer

from cowork.common.logger import log_context
from cowork.common.private_project import check_before_reading, private_project_folder
from cowork.common.settings.app_settings import get_app_settings
from cowork.common.paths import (
    O_NOFOLLOW,
    PinnedDir,
    dir_link,
    dir_lstat,
    dir_mkdir,
    dir_open,
    dir_rename,
    dir_rmdir,
    dir_scandir,
    dir_unlink,
    is_child_name,
    open_pinned_child,
    opened_subdir_nofollow,
    pinned_dir,
)
from cowork.db.scoped import ScopedSession, TenantScope
from cowork.models.comparison import Comparison, ComparisonSide, ComparisonVerdict
from cowork.models.conversation import Conversation
from cowork.models.message import Message
from cowork.models.project import Project
from cowork.schemas.comparisons import SideUsageSnapshot
from cowork.schemas.responses import Role
from cowork.services.projects import (
    ProjectNotFoundError,
    ProjectService,
    display_label,
    is_comparison_sandbox,
)

logger = logging.getLogger(__name__)

SIDE_LABELS = ("a", "b")
#: Every side runs on Anton: the model pick is what is being compared, and it
#: only drives the Anton harness. A Coding Mode default must not turn a
#: comparison into two runs of the same external CLI.
COMPARISON_HARNESS = "anton"
VERDICT_WINNERS = frozenset({"a", "b", "tie", "neither"})

#: Connector categories whose purpose is reaching people, acting in the world
#: or spending money: chat, email, outreach sequences, campaigns, support
#: replies, meeting invites, signature requests, rides and orders, shipping
#: labels, the books, charges and refunds, ad spend, and pushing data out to
#: other tools (reverse ETL, event routing). Two agents running the same task
#: would each do it, so they are off in a comparison. Other categories stay on
#: -- building a dashboard from the CRM or the warehouse is the comparison
#: people run.
BLOCKED_CONNECTOR_CATEGORIES = frozenset(
    {
        "communication", "sales-engagement", "marketing", "support", "scheduling", "documents",
        "mobility", "logistics", "accounting", "billing", "ads", "data",
    }
)
#: Connectors that act in the world from a category that otherwise stays on:
#: a calendar event invites its attendees, an incident pages whoever is on
#: call, a status page posts publicly, a deploy target publishes a site or app,
#: a CI trigger usually deploys, and a feature flag changes production.
#: aws, gcp and azure stay on: they are where much of the data lives.
BLOCKED_CONNECTOR_ENGINES = frozenset(
    {
        "google_calendar", "pagerduty", "opsgenie", "statuspage",
        "netlify", "vercel", "render", "fly_io", "heroku", "cloudflare", "digitalocean",
        "circleci", "launchdarkly",
    }
)

# What a copied project may hold. Generous for documents and data files; it
# exists so a comparison started from a project with a vendored dependency tree
# fails fast instead of copying it twice.
_COPY_MAX_FILES = 2000
_COPY_MAX_BYTES = 256 * 1024 * 1024
_COPY_MAX_DEPTH = 32
_COPY_CHUNK = 1024 * 1024
#: From a project's `.anton`, only what shapes how the agent works there. Not
#: `artifacts`: each folder carries its artifact id and publish record, and a
#: copy would give a sandbox the identity of a live published artifact.
_ANTON_KEPT = frozenset({"anton.md", "memory"})


class ComparisonNotFoundError(LookupError):
    pass


class ComparisonConflictError(RuntimeError):
    """The request is valid but the comparison's state does not allow it now."""


class ProjectTooLargeToCopyError(ValueError):
    pass


@dataclass(frozen=True)
class ContinuedSide:
    conversation: Conversation
    #: False when some of the side's work stayed in its sandbox; continuing
    #: again into the same project carries the rest.
    carried_all: bool


@dataclass(frozen=True)
class ContinuedState:
    carry_incomplete: bool
    project_id: UUID | None


@dataclass(frozen=True)
class SideSpec:
    model: str
    reasoning_effort: str | None = None


class ComparisonService:
    """Comparisons are personal, like conversations: the org filter comes from
    the scoped session and the owner filter is applied here."""

    def __init__(self, session: ScopedSession) -> None:
        self.session = session

    def _own(self):
        stmt = self.session.select(Comparison)
        if self.session.scope.org_mode:
            stmt = stmt.where(Comparison.created_by == self.session.scope.user_id)
        return stmt

    def list_comparisons(self, limit: int = 50, offset: int = 0) -> list[Comparison]:
        return list(
            self.session.exec(
                self._own()
                # Only Continue reads it, and it can hold thousands of entries.
                .options(defer(Comparison.copied_files))
                .order_by(Comparison.created_at.desc(), Comparison.id)
                .offset(offset)
                .limit(limit)
            ).all()
        )

    def record_usage(self, comparison: Comparison, usage: dict) -> None:
        """Keep each side's cost as just read, for the history list."""
        for side in comparison.sides:
            read = usage.get(side.label)
            if read is None or not read.available:
                continue
            side.usage_snapshot = SideUsageSnapshot(
                estimated_cost_usd=read.estimated_cost_usd,
                tokens=read.input_tokens + read.output_tokens + read.cached_input_tokens + read.cache_write_tokens,
                partial=bool(read.truncated or read.unpriced_calls),
                included_calls=read.included_calls,
            ).model_dump()
            self.session.add(side)
        self.session.commit()

    def get_comparison(self, comparison_id: UUID) -> Comparison:
        comparison = self.session.exec(self._own().where(Comparison.id == comparison_id)).first()
        if comparison is None:
            raise ComparisonNotFoundError("Comparison not found")
        return comparison

    def side(self, comparison: Comparison, label: str) -> ComparisonSide:
        for side in comparison.sides:
            if side.label == label:
                return side
        raise ComparisonNotFoundError("Comparison side not found")

    def turn_count(self, side: ComparisonSide) -> int:
        """Turns in the side's conversation that the comparison shows.

        A turn is a user message the transcript API returns. A turn's tool
        calls are stored as rows too, and each tool result is a user-role row,
        so counting rows or user rows would count every tool call as a turn.
        """
        from cowork.services.conversations import _is_tool_row

        contents = self.session.exec(
            self.session.select(Message)
            .where(Message.conversation_id == side.conversation_id, Message.role == Role.user)
            .with_only_columns(Message.content)
        ).all()
        count = sum(1 for content in contents if not _is_tool_row(content))
        if side.continued_turn_count is not None:
            return min(count, side.continued_turn_count)
        return count

    def continued_sides(self, comparisons: list[Comparison]) -> dict[UUID, ContinuedState]:
        """For each continued side, by side id: whether some of its work is
        still in its sandbox, and the project its task is in now (where
        carrying the rest must go). Two queries however many comparisons.

        A continued side's sandbox outlives Continue only when something could
        not be carried, so the sandbox still being there is the answer."""
        continued = [side for c in comparisons for side in c.sides if side.continued_at is not None]
        if not continued:
            return {}
        sandbox_ids = {
            project.id
            for project in self.session.exec(
                self.session.select(Project).where(Project.id.in_([side.project_id for side in continued]))
            ).all()
            if is_comparison_sandbox(project.name)
        }
        task_projects = {
            conversation.id: conversation.project_id
            for conversation in self.session.exec(
                self.session.select(Conversation).where(
                    Conversation.id.in_([side.conversation_id for side in continued])
                )
            ).all()
        }
        return {
            side.id: ContinuedState(
                carry_incomplete=side.project_id in sandbox_ids,
                project_id=task_projects.get(side.conversation_id),
            )
            for side in continued
        }

    def turn_starts(self, side: ComparisonSide) -> list[datetime]:
        """When each of the side's turns started: its user messages, in order.

        Every turn, including any after the side was continued; the caller decides
        how many the comparison owns.
        """
        from cowork.services.conversations import _is_tool_row

        messages = self.session.exec(
            self.session.select(Message)
            .where(Message.conversation_id == side.conversation_id, Message.role == Role.user)
            .order_by(Message.seq, Message.created_at)
        ).all()
        return [m.created_at for m in messages if m.created_at is not None and not _is_tool_row(m.content)]

    def contained_side(self, conversation: Conversation) -> ComparisonSide | None:
        """The side a conversation is, while it is still contained.

        None for every ordinary conversation, and for a side once it has been
        continued into a real project.
        """
        # getattr: the turn path is also driven with conversation-shaped
        # stand-ins, and a containment check must not be what raises.
        project = getattr(conversation, "project", None)
        if project is None or not is_comparison_sandbox(getattr(project, "name", None)):
            return None
        return self.session.exec(
            self.session.select(ComparisonSide).where(
                ComparisonSide.conversation_id == conversation.id
            )
        ).first()

    def create_comparison(
        self,
        *,
        title: str,
        sides: list[SideSpec],
        source_project_id: UUID | None = None,
    ) -> Comparison:
        if len(sides) != len(SIDE_LABELS):
            raise ValueError("A comparison has exactly two sides")
        for spec in sides:
            if not spec.model or not spec.model.strip():
                raise ValueError("Each side needs a model")

        projects = ProjectService(self.session)
        source: Project | None = None
        if source_project_id is not None:
            source = projects.get_project(source_project_id)
            if is_comparison_sandbox(source.name):
                raise ValueError("Start a comparison from a project, not from another comparison")

        title = (title or "").strip()[:255] or "Untitled comparison"
        created: list[Project] = []
        try:
            comparison = Comparison(
                title=title,
                source_project_id=source.id if source else None,
                source_project_label=display_label(source)[:255] if source else None,
            )
            # Both sides get the same label: the harness writes it into the
            # system prompt, and the prompts should differ by nothing but the
            # model. The source project's name keeps the agent's framing the
            # same as in the real project.
            sandbox_label = display_label(source) if source else title
            org_mode = self.session.scope.org_mode
            manifests: list[dict[str, str]] = []
            for label, spec in zip(SIDE_LABELS, sides):
                sandbox = projects.create_comparison_sandbox(sandbox_label)
                created.append(sandbox)
                conversation = Conversation(
                    topic=title,
                    project_id=sandbox.id,
                    harness=COMPARISON_HARNESS,
                    model=spec.model.strip(),
                    reasoning_effort=spec.reasoning_effort,
                )
                self.session.add(conversation)
                self.session.flush()
                if not org_mode:
                    copy_skills_into(Path(sandbox.path), self.session.scope, project_name=sandbox.name)
                if source is not None and org_mode:
                    seed_hosted_side(Path(source.path), Path(sandbox.path), conversation.id)
                elif source is not None:
                    copied: dict[str, str] = {}
                    copy_project_files(Path(source.path), Path(sandbox.path), org_mode=False, manifest=copied)
                    manifests.append(copied)
                comparison.sides.append(
                    ComparisonSide(
                        label=label,
                        model=spec.model.strip(),
                        reasoning_effort=spec.reasoning_effort,
                        project_id=sandbox.id,
                        conversation_id=conversation.id,
                    )
                )
            if manifests:
                # A file that changed between the two copies is in neither
                # side's manifest, so Continue counts it as the side's work.
                first, *rest = manifests
                comparison.copied_files = {
                    path: digest for path, digest in first.items() if all(m.get(path) == digest for m in rest)
                }
            self.session.add(comparison)
            self.session.commit()
        except Exception:
            self.session.rollback()
            for sandbox in created:
                try:
                    projects.delete_project(sandbox.id)
                except Exception:
                    logger.exception("Could not remove comparison sandbox %s after a failed create", sandbox.id)
            raise
        self.session.refresh(comparison)
        return comparison

    def record_verdict(self, comparison_id: UUID, *, turn_index: int, winner: str) -> ComparisonVerdict:
        if winner not in VERDICT_WINNERS:
            raise ValueError(f"winner must be one of {sorted(VERDICT_WINNERS)}")
        if turn_index < 0:
            raise ValueError("turn_index must be zero or more")
        comparison = self.get_comparison(comparison_id)
        existing = next((v for v in comparison.verdicts if v.turn_index == turn_index), None)
        if existing is not None:
            existing.winner = winner
            verdict = existing
        else:
            verdict = ComparisonVerdict(comparison_id=comparison.id, turn_index=turn_index, winner=winner)
            comparison.verdicts.append(verdict)
        self.session.add(comparison)
        self.session.commit()
        self.session.refresh(verdict)
        return verdict

    def continue_side(
        self,
        comparison_id: UUID,
        label: str,
        destination_project_id: UUID,
        *,
        model_label: str | None = None,
        running_elsewhere: frozenset[str] = frozenset(),
    ) -> ContinuedSide:
        """Turn one side into an ordinary task in a real project.

        Reuses the task move: the conversation moves and its artifacts move
        with it. The side's other work comes too (see `_carry_side_work`). The
        side row stays, with the message count at the moment of continuing, so
        the comparison keeps showing what was compared.

        When some of the work could not be carried (an artifact that would
        not move included), the sandbox is kept and asking again, into the same
        project, carries the rest.
        """
        from cowork.services.conversations import ConversationService

        comparison = self.get_comparison(comparison_id)
        side = self.side(comparison, label)
        kept_sandbox = self._kept_sandbox(side) if side.continued_at is not None else None
        if side.continued_at is not None and kept_sandbox is None:
            raise ComparisonConflictError("This side was already continued")
        destination = ProjectService(self.session).get_project(destination_project_id)
        if is_comparison_sandbox(destination.name):
            raise ValueError("Continue into a project, not into a comparison")
        # Before anything is carried into it: a viewer of the project brings
        # no task into it (ENG-5283, ProjectRoleRefused).
        from cowork.services.project_access import VIEWER_RUN_REFUSAL, require_project_editor

        require_project_editor(self.session, destination.id, refusal=VIEWER_RUN_REFUSAL)
        if _side_running(side, running_elsewhere):
            raise ComparisonConflictError("Wait for this side to finish its turn, or stop it, then continue")

        conversations = ConversationService(self.session)
        conversation = conversations.get_conversation(side.conversation_id)
        if kept_sandbox is not None:
            return self._finish_carry(side, comparison, conversation, kept_sandbox, destination, model_label)
        turn_count = self.turn_count(side)

        # Move first, mark second, so a failure part-way is retryable: a retry
        # finds the conversation already in the destination (nothing left to
        # relocate) and only records the mark. Marking first would answer 409
        # to the retry while the conversation was still in its sandbox.
        source = conversation.project
        emptied_sandbox = None
        carried_all = True
        if source is not None and source.id != destination.id:
            carried_all = self._carry(side, comparison, conversation, source, destination, model_label)
            if carried_all and is_comparison_sandbox(source.name):
                emptied_sandbox = source
        conversation = conversations.update_conversation(conversation.id, project_id=destination.id)

        side.continued_turn_count = turn_count
        side.continued_at = datetime.now(timezone.utc)
        self.session.add(side)
        self.session.commit()
        self.session.refresh(conversation)
        # Everything the task needs now lives in its project, so the sandbox
        # would only be an unreachable copy. Kept when anything couldn't be
        # carried.
        if emptied_sandbox is not None:
            self._remove_sandbox(emptied_sandbox)
        return ContinuedSide(conversation=conversation, carried_all=carried_all)

    def _kept_sandbox(self, side: ComparisonSide) -> Project | None:
        """The continued side's sandbox, still there because not all of its
        work could be carried."""
        try:
            sandbox = ProjectService(self.session).get_project(side.project_id)
        except ProjectNotFoundError:
            return None
        return sandbox if is_comparison_sandbox(sandbox.name) else None

    def _finish_carry(
        self,
        side: ComparisonSide,
        comparison: Comparison,
        conversation: Conversation,
        sandbox: Project,
        destination: Project,
        model_label: str | None,
    ) -> ContinuedSide:
        if conversation.project_id != destination.id:
            raise ComparisonConflictError("This side was already continued into another project")
        carried_all = self._carry(side, comparison, conversation, sandbox, destination, model_label)
        self.session.add(side)
        self.session.commit()
        if carried_all:
            self._remove_sandbox(sandbox)
        return ContinuedSide(conversation=conversation, carried_all=carried_all)

    def _carry(
        self,
        side: ComparisonSide,
        comparison: Comparison,
        conversation: Conversation,
        sandbox: Project,
        destination: Project,
        model_label: str | None,
    ) -> bool:
        """Move the side's artifacts and carry its other work; True when
        nothing is left in the sandbox that the task still needs.

        Keep a sandbox for an unindexed folder or a retained row. A refused
        artifact can now be a link or a file, invisible to the folder scan,
        and deleting the sandbox would drop the row needed on retry."""
        from cowork.models.task_object import TaskObject
        from cowork.services.task_objects import KIND_ARTIFACT, TaskObjectService

        TaskObjectService(self.session).relocate_to_project(conversation, sandbox, destination)
        work_carried = _carry_side_work(
            side,
            sandbox=Path(sandbox.path),
            destination=Path(destination.path),
            folder_name=_carried_folder_name(comparison.title, model_label or side.model),
            org_mode=self.session.scope.org_mode,
            copied=comparison.copied_files or {},
        )
        self._hold_carried_workspace(side, destination)
        if not work_carried or _artifacts_left(Path(sandbox.path)):
            return False
        remaining = self.session.select(TaskObject).where(
            TaskObject.project_id == sandbox.id,
            TaskObject.kind == KIND_ARTIFACT,
        )
        return self.session.exec(remaining.limit(1)).first() is None

    def _hold_carried_workspace(self, side: ComparisonSide, destination: Project) -> None:
        # A partial carry can already have brought some folders. Check again on retry.
        hold_carried_workspace(self.session, destination, side.conversation_id)

    def _remove_sandbox(self, sandbox: Project) -> None:
        _release_project_runtime(sandbox.path)
        try:
            ProjectService(self.session).delete_project(sandbox.id)
        except Exception:
            logger.exception("Could not remove a continued side's sandbox %s", sandbox.id)

    def delete_comparison(self, comparison_id: UUID, *, running_elsewhere: frozenset[str] = frozenset()) -> None:
        """Remove the comparison and the sandboxes of the sides not continued.

        A continued side's sandbox is kept if it is still there: Continue removes
        it once the side's work is in its project, and keeps it only when
        something could not be carried, which deleting the comparison must not
        destroy.
        """
        comparison = self.get_comparison(comparison_id)
        for side in comparison.sides:
            if side.continued_at is None and _side_running(side, running_elsewhere):
                raise ComparisonConflictError("Stop both sides before deleting the comparison")
        project_ids = [side.project_id for side in comparison.sides if side.continued_at is None]
        self.session.delete(comparison)
        self.session.commit()
        projects = ProjectService(self.session)
        for project_id in project_ids:
            try:
                project = projects.get_project(project_id)
            except ProjectNotFoundError:
                continue
            if not is_comparison_sandbox(project.name):
                continue
            _release_project_runtime(project.path)
            try:
                projects.delete_project(project_id)
            except Exception:
                # The comparison is gone either way; a leftover sandbox is
                # hidden from every list and is only disk.
                logger.exception("Could not remove comparison sandbox %s", project_id)


def hold_carried_workspace(session: ScopedSession, destination: Project, conversation_id: UUID) -> None:
    """Record the legacy artifacts brought by Continue or a conversation give-back.

    After backfill the org list relies on both the held root and each folder's
    sort time. Record them independently so one failed write does not prevent
    the other. Run in the caller's file store unit after the move, with no
    pending writes, since either step may roll back the session. A failed
    record waits for a later project files PUT into the folder.
    """
    from cowork.services.artifact_locations import keeps_locations
    from cowork.services.artifact_roots import ProjectRow, recorded_source
    from cowork.services.artifact_sort_times import id_holder_times, record_sort_times
    from cowork.services.held_artifact_roots import hold_root, listable_folder_names

    if not keeps_locations(session.scope):
        return
    # Plain values: a failed commit expires every loaded row.
    project_id = destination.id
    context = log_context(project_id=project_id, conversation_id=conversation_id)
    # An org project's folder is never one the user chose
    # (ProjectService.directory_is_external).
    source = recorded_source(
        ProjectRow(id=project_id, name=destination.name, path=destination.path, external=False), conversation_id
    )
    try:
        folders = listable_folder_names(source)
    except Exception:
        logger.warning(
            "Could not read the artifact folders a carried workspace brought, so neither its root nor "
            "their sort times were recorded",
            exc_info=True,
            extra={"event": "held_artifact_root_not_recorded", **context},
        )
        return
    if not folders:
        return
    try:
        hold_root(session, project_id=project_id, conversation_id=conversation_id)
    except Exception:
        session.rollback()
        logger.warning(
            "Could not record the artifacts root a carried workspace brought",
            exc_info=True,
            extra={"event": "held_artifact_root_not_recorded", **context},
        )
    try:
        read = id_holder_times(base=source.base, slugs=folders)
        record_sort_times(session, project_id=project_id, times=read.times, conversation_id=conversation_id)
    except Exception:
        session.rollback()
        logger.warning(
            "Could not record the sort times of the artifact folders a carried workspace brought",
            exc_info=True,
            extra={"event": "artifact_sort_time_not_recorded", **context},
        )
        return
    if read.unreadable:
        # The event and level a turn end's or the self-heal's read logs
        # for folders whose time it could not read.
        logger.warning(
            "Could not read the metadata.json of artifact folders a carried workspace brought, so their "
            "sort times were not updated",
            extra={"event": "artifact_sort_times_unreadable", **context, "count": len(read.unreadable)},
        )


_FOLDER_UNSAFE = re.compile(r'[\x00-\x1f/\\:*?"<>|]+')


def _side_running(side: ComparisonSide, running_elsewhere: frozenset[str]) -> bool:
    """Whether a turn is running on the side: in this process, or, as the caller
    found in the shared turn index, on another replica. The registry alone
    knows only this process's runs."""
    from cowork.streaming.registry import registry

    conversation_id = str(side.conversation_id)
    handle = registry.get(conversation_id)
    return (handle is not None and handle.is_running) or conversation_id in running_elsewhere


def _folder_part(text: str, limit: int) -> str:
    first_line = (text or "").strip().splitlines()[0] if (text or "").strip() else ""
    cleaned = " ".join(_FOLDER_UNSAFE.sub(" ", first_line).split()).strip(" .")
    return cleaned[:limit].rstrip(" .")


def _artifacts_left(sandbox: Path) -> bool:
    """Whether the sandbox still holds an artifact, so it must not be removed.

    An artifact is a real directory in `.anton/artifacts` (dot-named ones are
    bookkeeping, such as locks). Only what the side made can be there: the
    copy of a source project leaves its artifacts out. An artifacts folder
    that cannot be read counts as holding one.
    """
    try:
        with pinned_dir(sandbox) as root:
            anton = open_pinned_child(root, ".anton")
            try:
                artifacts = open_pinned_child(anton, "artifacts")
                try:
                    with dir_scandir(artifacts) as scan:
                        return any(
                            not entry.name.startswith(".") and entry.is_dir(follow_symlinks=False)
                            for entry in scan
                        )
                finally:
                    artifacts.close()
            finally:
                anton.close()
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True


def _carried_folder_name(title: str, model_label: str) -> str:
    """`Build a dashboard (Claude Opus 5.5)`: which comparison, and which side."""
    name = _folder_part(title, 60) or "Comparison"
    label = _folder_part(model_label, 40)
    return f"{name} ({label})" if label else name


def _carry_side_work(
    side: ComparisonSide,
    *,
    sandbox: Path,
    destination: Path,
    folder_name: str,
    org_mode: bool,
    copied: dict[str, str] | None = None,
) -> bool:
    """Bring what a continued side worked on into the real project.

    Hosted: a task works in its own `conversations/<id>` folder, workspace and
    scratchpad session included, so that folder moves as a whole, to where a
    task in the destination would have had it. When the task already has that
    folder there (it ran in the project after a partial carry), the side's
    files are merged into it instead, its `.anton` agent state included but
    not its scratchpad environments (rebuilt on use), never replacing a file
    already there.

    Desktop: a task works in the project's own folder, and the sandbox also
    holds the copy of the source project the comparison started from (`copied`,
    its files' SHA-256 by relative path). Only what the side created or changed
    is copied, into one folder named for the comparison and the side, so
    nothing in the real project is overwritten.

    True when everything was carried, so the sandbox holds nothing the task
    still needs. The folder used is recorded on the side, so carrying again
    after a partial carry finishes the same folder.
    """
    if org_mode:
        return _carry_hosted_workspace(str(side.conversation_id), sandbox=sandbox, destination=destination)
    try:
        result = copy_side_changes(sandbox, destination, folder_name, copied=copied or {}, into=side.carried_folder)
    except OSError:
        logger.exception("Could not copy a continued side's work into its project")
        return False
    if result.folder is not None:
        side.carried_folder = result.folder
    return result.complete


def _carry_hosted_workspace(conversation: str, *, sandbox: Path, destination: Path) -> bool:
    """Move `conversations/<id>` from the sandbox into the destination, or
    merge it into the one already there. Both `conversations` folders are
    opened without following a link, and every step after is relative to them,
    so nothing on either side can redirect the move."""
    try:
        with ExitStack() as stack:
            try:
                source = stack.enter_context(opened_subdir_nofollow(sandbox, "conversations"))
                st = dir_lstat(source, conversation)
            except FileNotFoundError:
                # Only a side with no source workspace has nothing to carry.
                return True
            if not stat_module.S_ISDIR(st.st_mode):
                return False
            target = stack.enter_context(opened_subdir_nofollow(destination, "conversations", create=True))
            try:
                dir_lstat(target, conversation)
            except FileNotFoundError:
                dir_rename(source, conversation, target, conversation)
                return True
            return _merge_hosted_workspace(source, target, conversation)
    except OSError:
        logger.exception("Could not carry a continued side's workspace into its project")
        return False


def _merge_hosted_workspace(source: PinnedDir, target: PinnedDir, conversation: str) -> bool:
    """Join two existing workspaces. Propagate storage errors to give-back.
    A failed merge leaves the conversation at source, so an attempt's new
    files must not win over edits to the source on a later retry.
    """
    if not all(stat_module.S_ISDIR(dir_lstat(root, conversation).st_mode) for root in (source, target)):
        return False
    with closing(open_pinned_child(source, conversation)) as workspace:
        return _copy_changes(
            workspace, target, conversation, copied={}, into=conversation, agent_state=True, merge=True
        ).complete


@dataclass
class CarryResult:
    #: The folder in the project the work went into; None when there was nothing to carry.
    folder: str | None
    #: Files written this time.
    files: int
    #: Every changed file is in the folder, and nothing in the sandbox went unexamined.
    complete: bool


def copy_side_changes(
    sandbox_root: Path,
    destination_root: Path,
    folder_name: str,
    *,
    copied: dict[str, str],
    into: str | None = None,
    agent_state: bool = False,
) -> CarryResult:
    """Copy the sandbox files that are not an unchanged copy of the source into
    one folder of `destination_root`, named `folder_name` unless that is taken.
    With none to copy, no folder is made.

    `into` is the folder an earlier, partial carry used: carrying again
    finishes it, skips a file already there with the same content, and never
    overwrites one that differs, since the user may have edited it since.

    Same rules as `copy_project_files`: regular files and directories only,
    never through a link, and within the same budget. Left out: `.anton`
    (artifacts move separately; scratchpad environments are rebuilt on use),
    unless `agent_state`, for a task's own workspace, where `.anton` holds its
    agent state; its scratchpad environments are still left out.
    """
    with pinned_dir(sandbox_root) as src_root, pinned_dir(destination_root) as dst_parent:
        return _copy_changes(src_root, dst_parent, folder_name, copied=copied, into=into, agent_state=agent_state)


def _copy_changes(
    src_root: PinnedDir,
    dst_parent: PinnedDir,
    folder_name: str,
    *,
    copied: dict[str, str],
    into: str | None,
    agent_state: bool,
    merge: bool = False,
) -> CarryResult:
    changed, examined_all = _changed_files(src_root, copied, agent_state=agent_state, strict=merge)
    if not changed or (merge and not examined_all):
        return CarryResult(folder=into, files=0, complete=examined_all)
    if into is not None and (merge or _is_plain_child_dir(dst_parent, into)):
        name = into
    else:
        name, n = folder_name, 2
        while _child_exists(dst_parent, name):
            name, n = f"{folder_name} {n}", n + 1
        dir_mkdir(dst_parent, name)
    budget = _CopyBudget()
    failed = 0
    # Opened without following a link, like every step below it: the folder
    # was checked through its parent's handle, and this open keeps that.
    dst_root = open_pinned_child(dst_parent, name)
    added: dict[str, os.stat_result] = {}
    complete = False
    try:
        for rel, digest in changed.items():
            parts = rel.split("/")
            src_dirs, dst_dirs = [], []
            try:
                src, dst = src_root, dst_root
                for depth, part in enumerate(parts[:-1], start=1):
                    src = open_pinned_child(src, part)
                    src_dirs.append(src)
                    try:
                        dir_mkdir(dst, part)
                    except FileExistsError:
                        pass
                    else:
                        if merge:
                            added["/".join(parts[:depth])] = dir_lstat(dst, part)
                    dst = open_pinned_child(dst, part)
                    dst_dirs.append(dst)
                if digest is None:
                    failed += 1
                    continue
                created = _carry_file(src, dst, parts[-1], budget, merge=merge)
                if merge and created is not None:
                    added[rel] = created
            except ProjectTooLargeToCopyError:
                logger.warning("A continued side's work was larger than the copy budget; the rest stays in its sandbox")
                failed += 1
                break
            except OSError:
                if merge:
                    raise
                failed += 1
            finally:
                for d in reversed(src_dirs + dst_dirs):
                    d.close()
        complete = examined_all and failed == 0
    finally:
        if merge and not complete:
            _undo_workspace_additions(dst_root, added, changed)
        dst_root.close()
    return CarryResult(folder=name, files=budget.files, complete=complete)


def _undo_workspace_additions(
    root: PinnedDir, added: dict[str, os.stat_result], digests: dict[str, str | None]
) -> None:
    """Remove only this attempt's untouched files, then its empty folders."""
    for rel, created in reversed(added.items()):
        parts = rel.split("/")
        try:
            with ExitStack() as stack:
                parent = root
                for part in parts[:-1]:
                    parent = stack.enter_context(closing(open_pinned_child(parent, part)))
                name = parts[-1]
                if not os.path.samestat(created, dir_lstat(parent, name)):
                    continue
                if stat_module.S_ISDIR(created.st_mode):
                    dir_rmdir(parent, name)
                elif (
                    rel in digests
                    and _file_digest(parent, name) == digests[rel]
                    and os.path.samestat(created, dir_lstat(parent, name))
                ):
                    dir_unlink(parent, name)
        except OSError as error:
            if error.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST):
                logger.warning("Could not undo a workspace merge for %r", rel, exc_info=True)


def _is_plain_child_dir(parent: PinnedDir, name: str) -> bool:
    try:
        return stat_module.S_ISDIR(dir_lstat(parent, name).st_mode)
    except OSError:
        return False


def _child_exists(parent: PinnedDir, name: str) -> bool:
    try:
        dir_lstat(parent, name)
    except FileNotFoundError:
        return False
    return True


def _carry_file(
    src: PinnedDir, dst: PinnedDir, name: str, budget: _CopyBudget, *, merge: bool
) -> os.stat_result | None:
    """Put one changed file in the folder. Return the identity of a file
    added by a workspace merge, or None when there is nothing to undo.

    Written under a temporary name, then published with a hard link, which
    fails rather than replace a file that appeared meanwhile (a rename would
    replace it). So a copy cut short never leaves a partial file, and nothing
    in the project is overwritten.
    """
    try:
        existing = dir_lstat(dst, name)
    except FileNotFoundError:
        pass
    else:
        if merge and not stat_module.S_ISREG(existing.st_mode):
            raise NotADirectoryError(name)
        return None
    temp = f".carry-{os.urandom(8).hex()}.partial"
    before = budget.files
    try:
        _copy_file(src, dst, name, budget, dst_name=temp)
        if budget.files == before:
            raise OSError("Workspace source is no longer a regular file")
        created = dir_lstat(dst, temp) if merge else None
        try:
            dir_link(dst, temp, name)
        except FileExistsError:
            return None
        except OSError as error:
            if merge and error.errno not in (errno.EXDEV, errno.EPERM, errno.ENOTSUP, errno.EINVAL, errno.EACCES):
                raise
            # No hard links here, by whichever errno this filesystem uses for
            # it (Windows reports FAT and exFAT as EINVAL); the exclusive copy
            # never replaces a file either.
            return _publish_by_exclusive_copy(dst, temp, name)
        return created
    finally:
        try:
            dir_unlink(dst, temp)
        except OSError:
            pass


def _publish_by_exclusive_copy(dst: PinnedDir, temp: str, name: str) -> os.stat_result | None:
    """Without hard links: create `name` exclusively and copy the finished
    temporary file into it, so an existing name is still never replaced."""
    binary = getattr(os, "O_BINARY", 0)
    try:
        fd_out = dir_open(dst, name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW | binary, 0o644)
    except FileExistsError:
        return None
    try:
        fd_in = dir_open(dst, temp, os.O_RDONLY | O_NOFOLLOW | binary)
        try:
            while chunk := os.read(fd_in, _COPY_CHUNK):
                view = memoryview(chunk)
                while view:
                    view = view[os.write(fd_out, view):]
        finally:
            os.close(fd_in)
        created = os.fstat(fd_out)
    except BaseException:
        os.close(fd_out)
        # Created exclusively above, so the name is this copy's own.
        try:
            dir_unlink(dst, name)
        except OSError:
            pass
        raise
    os.close(fd_out)
    return created


def _changed_files(
    root: PinnedDir, copied: dict[str, str], *, agent_state: bool = False, strict: bool = False
) -> tuple[dict[str, str | None], bool]:
    """Sandbox files whose content is not in `copied`, by relative path, with
    their SHA-256 (None when unreadable); and whether every entry could be
    examined. Something the walk could not look into may be work, so it
    keeps the sandbox. A top-level `.anton` is left out, or with
    `agent_state` only its scratchpad environments."""
    changed: dict[str, str | None] = {}
    examined_all = True

    def walk(directory: PinnedDir, rel: str, depth: int) -> None:
        nonlocal examined_all
        with dir_scandir(directory) as scan:
            names = sorted(entry.name for entry in scan)
        if names and depth > _COPY_MAX_DEPTH:
            examined_all = False
            return
        for name in names:
            if not rel and name == ".anton" and not agent_state:
                continue
            # Copies of the person's own skills (copy_skills_into), which their
            # store already holds.
            if not rel and name == "skills" and not agent_state:
                continue
            if rel == ".anton/" and name == _SCRATCHPAD_VENVS:
                continue
            if strict and not is_child_name(name):
                examined_all = False
                continue
            try:
                st = dir_lstat(directory, name)
            except OSError:
                if strict:
                    raise
                examined_all = False
                continue
            path = f"{rel}{name}"
            if stat_module.S_ISDIR(st.st_mode):
                try:
                    child = open_pinned_child(directory, name)
                except OSError:
                    if strict:
                        raise
                    examined_all = False
                    continue
                try:
                    walk(child, f"{path}/", depth + 1)
                except OSError:
                    if strict:
                        raise
                    examined_all = False
                finally:
                    child.close()
            elif stat_module.S_ISREG(st.st_mode):
                digest = _file_digest(directory, name, strict=strict)
                # A file that can't be read can't be shown to be the original
                # copy, so it counts as changed and its failed copy is noticed.
                if digest is None or copied.get(path) != digest:
                    changed[path] = digest
            elif strict:
                examined_all = False

    walk(root, "", 0)
    return changed, examined_all


#: Under a workspace's `.anton`: per-pad Python environments, rebuilt on use.
_SCRATCHPAD_VENVS = "scratchpad-venvs"


def _file_digest(directory: PinnedDir, name: str, *, strict: bool = False) -> str | None:
    binary = getattr(os, "O_BINARY", 0)
    nonblock = getattr(os, "O_NONBLOCK", 0)
    try:
        fd = dir_open(directory, name, os.O_RDONLY | O_NOFOLLOW | nonblock | binary)
    except OSError:
        if strict:
            raise
        return None
    try:
        if not stat_module.S_ISREG(os.fstat(fd).st_mode):
            return None
        digest = hashlib.sha256()
        while chunk := os.read(fd, _COPY_CHUNK):
            digest.update(chunk)
        return digest.hexdigest()
    finally:
        os.close(fd)


def _release_project_runtime(project_path: str | None) -> None:
    """Stop a sandbox's backend previews and forget its scratchpad pads.

    The folder goes with the project, so a backend left running would serve a
    deleted sandbox until the server restarts, and its pads would stay
    registered under a workspace that no longer exists.
    """
    if not project_path:
        return
    from cowork.services import scratchpad_runtime
    from cowork.services.artifacts import stop_project_backends

    stop_project_backends(project_path)
    scratchpad_runtime.release_workspace(project_path)


def _blocked(engine: str | None) -> bool:
    from cowork.services.connectors.specs._registry import registry

    spec = registry.get_connector(engine or "")
    # A connector the catalog doesn't describe (a custom one) could do anything,
    # so it is off too.
    if spec is None:
        return True
    return spec.category in BLOCKED_CONNECTOR_CATEGORIES or engine in BLOCKED_CONNECTOR_ENGINES


async def listed_connections(scope: TenantScope, *, client=None) -> list[dict]:
    """The caller's connections as `{engine, name}` pairs, listed from where
    each surface reads them: the local vault on desktop, auth's turn-key
    connection list for a hosted turn (on ``client`` when given). Raises when
    the list cannot be read."""
    if scope.org_mode:
        from cowork.common.settings.app_settings import TurnQueueSettings
        from cowork.turnqueue.auth_keys import list_active_connections

        items = await list_active_connections(
            org_id=scope.org_id, user_id=scope.user_id, settings=TurnQueueSettings(), client=client,
        )
    else:
        from cowork.services.connectors.connections import ConnectionsService

        # The vault is read from files: off the event loop.
        items = await asyncio.to_thread(
            lambda: [{"engine": c.engine, "name": c.name} for c in ConnectionsService(scope).list()]
        )
    return [{"engine": item.get("engine"), "name": item.get("name")} for item in items]


async def blocked_connections(scope: TenantScope) -> list[dict]:
    """The caller's connections a comparison side must not use, as the
    `{engine, name}` pairs the turn path's `disabled` list already takes.

    Listed by `listed_connections`. Raises when the list cannot be read, so a
    caller fails the turn rather than running a side that might still reach a
    messaging app.
    """
    items = await listed_connections(scope)
    return [
        {"engine": item.get("engine"), "name": item.get("name")}
        for item in items
        if _blocked(item.get("engine"))
    ]


@dataclass
class _CopyBudget:
    files: int = 0
    bytes: int = 0
    #: Relative path -> SHA-256 of each file copied, when the caller wants them.
    manifest: dict[str, str] | None = None

    def take_file(self) -> None:
        self.files += 1
        if self.files > _COPY_MAX_FILES:
            raise ProjectTooLargeToCopyError(
                f"This project has more than {_COPY_MAX_FILES} files, too many to copy into a comparison"
            )

    def take_bytes(self, count: int) -> None:
        self.bytes += count
        if self.bytes > _COPY_MAX_BYTES:
            raise ProjectTooLargeToCopyError(
                f"This project holds more than {_COPY_MAX_BYTES // (1024 * 1024)} MB, too much to copy into a comparison"
            )


def copy_skills_into(sandbox_root: Path, scope: TenantScope, *, project_name: str) -> None:
    """Give a desktop side copies of the skills a new project works with.

    Copies, never the links a project gets: a link leads into the person's own
    skill store, and a side's code (there is no code sandbox on the desktop)
    could then rewrite their real skills. A skill that can't be copied is left
    out rather than failing the comparison.
    """
    from cowork.services.skill_links import project_skill_dirs
    from cowork.services.skills import SkillService

    try:
        wanted = project_skill_dirs(SkillService(scope).list_skills(), project_name=project_name)
    except Exception:
        logger.exception("Could not list skills for comparison sandbox %s", project_name)
        return
    if not wanted:
        return
    skills_root = sandbox_root / "skills"
    skills_root.mkdir(exist_ok=True)
    for slug, store_dir in wanted:
        try:
            (skills_root / slug).mkdir(exist_ok=True)
            copy_project_files(store_dir, skills_root / slug, org_mode=False, parts="files")
        except Exception:
            logger.exception("Could not copy skill %s into comparison sandbox %s", slug, project_name)


def seed_hosted_side(source_root: Path, sandbox_root: Path, conversation_id: UUID) -> None:
    """Copy a source project into a hosted side's sandbox.

    A hosted turn sees only its conversation workspace,
    `<sandbox>/conversations/<id>`, so the project's files go there, where the
    side can read them. Its instructions and memory stay at the sandbox root,
    where each turn stages them from (`stage_project_instructions`).
    """
    copy_project_files(source_root, sandbox_root, org_mode=True, parts="agent")
    budget = _CopyBudget()
    with pinned_dir(source_root) as src, opened_subdir_nofollow(
        sandbox_root, "conversations", str(conversation_id), create=True
    ) as workspace:
        _copy_children(src, workspace, budget, depth=0, top_level=True, org_mode=True, rel=None, parts="files")


def copy_project_files(
    source_root: Path,
    dest_root: Path,
    *,
    org_mode: bool,
    manifest: dict[str, str] | None = None,
    parts: str = "all",
) -> int:
    """Copy a project's files into a sandbox. Returns the number of files copied.

    Regular files and directories only, and never through a link: every
    component is opened relative to its pinned parent with `O_NOFOLLOW`. On a
    hosted deployment agents write into project trees on shared storage, so a
    link planted there must not turn this copy into a read of another org's
    files.

    Left out: the project's `.anton` state other than its instructions and
    memory, and on a hosted deployment the per-conversation workspaces under
    `conversations/`, which belong to other members.

    `manifest`, when given, is filled with each copied file's relative path
    and SHA-256 (the `.anton` files it keeps are not listed).

    `parts`: "all", "agent" (only the kept `.anton` state) or "files"
    (everything but it).
    """
    budget = _CopyBudget(manifest=manifest)
    with pinned_dir(source_root) as src, pinned_dir(dest_root) as dst:
        _copy_children(src, dst, budget, depth=0, top_level=True, org_mode=org_mode, rel="", parts=parts)
    return budget.files


def _copy_children(
    src: PinnedDir, dst: PinnedDir, budget: _CopyBudget, *, depth: int, top_level: bool, org_mode: bool,
    rel: str | None, parts: str = "all",
) -> None:
    """``rel`` is this directory's path within the copy, or None where files are
    not recorded (the kept ``.anton`` state)."""
    if depth > _COPY_MAX_DEPTH:
        return
    with dir_scandir(src) as scan:
        names = sorted(entry.name for entry in scan)
    for name in names:
        if top_level and org_mode and name.casefold() == "conversations":
            continue
        if top_level and parts != "all" and (name == ".anton") != (parts == "agent"):
            continue
        try:
            st = dir_lstat(src, name)
        except OSError:
            continue
        # lstat reports a link as a link, never as a directory or a file, so
        # links fall through both branches. The opens below repeat the refusal
        # for an entry swapped after this check.
        if stat_module.S_ISDIR(st.st_mode):
            if top_level and name == ".anton":
                _copy_anton_dir(src, dst, budget, org_mode=org_mode)
                continue
            _copy_subdir(
                src, dst, name, budget, depth=depth, org_mode=org_mode, rel=None if rel is None else f"{rel}{name}/"
            )
        elif stat_module.S_ISREG(st.st_mode):
            _copy_file(src, dst, name, budget, rel=None if rel is None else f"{rel}{name}")


def _copy_subdir(
    src: PinnedDir, dst: PinnedDir, name: str, budget: _CopyBudget, *, depth: int, org_mode: bool, rel: str | None = None
) -> None:
    try:
        child_src = open_pinned_child(src, name)
    except OSError:
        return
    try:
        try:
            dir_mkdir(dst, name)
        except FileExistsError:
            pass
        child_dst = open_pinned_child(dst, name)
        try:
            _copy_children(
                child_src, child_dst, budget, depth=depth + 1, top_level=False, org_mode=org_mode, rel=rel
            )
        finally:
            child_dst.close()
    finally:
        child_src.close()


def _copy_anton_dir(src: PinnedDir, dst: PinnedDir, budget: _CopyBudget, *, org_mode: bool) -> None:
    # On the desktop the source's .anton is checked first: the side would own
    # its copy of an instruction or memory file another account put in an
    # older .anton, and no later check could tell it from the user's. A
    # refusal names the entry and stops the comparison.
    check_before_reading(src.path)
    try:
        anton_src = open_pinned_child(src, ".anton")
    except OSError:
        return
    try:
        with _side_anton(dst) as anton_dst:
            with dir_scandir(anton_src) as scan:
                names = sorted(entry.name for entry in scan if entry.name in _ANTON_KEPT)
            for name in names:
                try:
                    st = dir_lstat(anton_src, name)
                except OSError:
                    continue
                if stat_module.S_ISDIR(st.st_mode):
                    _copy_subdir(anton_src, anton_dst, name, budget, depth=1, org_mode=org_mode)
                elif stat_module.S_ISREG(st.st_mode):
                    _copy_file(anton_src, anton_dst, name, budget)
    finally:
        anton_src.close()


@contextmanager
def _side_anton(dst: PinnedDir) -> Iterator[PinnedDir]:
    """The comparison side's .anton in ``dst``, made if missing, for the copy into it.

    On the desktop (protect_desktop_project_dirs) it is made private and
    checked first (private_project_folder), as every desktop write into a
    project's .anton is, so the instructions and memory copied into it are
    the user's alone wherever the projects folder is. Elsewhere it takes the
    default mode.
    """
    if get_app_settings().protect_desktop_project_dirs:
        with private_project_folder(dst) as anton:
            yield anton
        return
    try:
        dir_mkdir(dst, ".anton")
    except FileExistsError:
        pass
    anton = open_pinned_child(dst, ".anton")
    try:
        yield anton
    finally:
        anton.close()


def _copy_file(
    src: PinnedDir, dst: PinnedDir, name: str, budget: _CopyBudget, *, rel: str | None = None, dst_name: str | None = None
) -> None:
    binary = getattr(os, "O_BINARY", 0)
    # O_NONBLOCK so an entry swapped for a FIFO after the lstat cannot park
    # this thread in open() waiting for a writer; it has no effect on reading
    # a regular file.
    nonblock = getattr(os, "O_NONBLOCK", 0)
    try:
        fd_in = dir_open(src, name, os.O_RDONLY | O_NOFOLLOW | nonblock | binary)
    except OSError:
        if dst_name is not None:
            raise
        return
    try:
        # Re-checked on the open descriptor: the entry could have been swapped
        # for a FIFO or device after the lstat.
        if not stat_module.S_ISREG(os.fstat(fd_in).st_mode):
            return
        budget.take_file()
        fd_out = dir_open(dst, dst_name or name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | O_NOFOLLOW | binary, 0o644)
        digest = hashlib.sha256() if budget.manifest is not None and rel is not None else None
        try:
            while True:
                chunk = os.read(fd_in, _COPY_CHUNK)
                if not chunk:
                    break
                if digest is not None:
                    digest.update(chunk)
                # Counted as read, not from the stat, so a file that grows
                # mid-copy is still bounded.
                budget.take_bytes(len(chunk))
                view = memoryview(chunk)
                while view:
                    written = os.write(fd_out, view)
                    view = view[written:]
        finally:
            os.close(fd_out)
        if digest is not None:
            budget.manifest[rel] = digest.hexdigest()
    finally:
        os.close(fd_in)
