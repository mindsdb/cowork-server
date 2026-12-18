"""A Project's answers to whether Claude Code agents may work in each of its repositories and extra folders.

The window asks once per folder and saves the answers here. A launch carries them to desktop main
(``launch_claude_trust``), which records Claude Code's own lasting trust for each yes before a Claude Code tab
starts, and leaves each no off that tab's ``--add-dir`` list. A save names only folders the Project holds: one of
its resources by id, or one of its extra folders or its own Library folder by the path the Project stored, so no
answer can reach a folder the person never added.
"""

from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import PurePath
from uuid import UUID

from sqlmodel import Session, col, select

from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.contract import (
    ClaudeTrust,
    ClaudeTrustAnswer,
    ClaudeTrustAnswers,
    ClaudeTrustRefusalDetail,
    ClaudeTrustTarget,
    ClaudeTrustTargetKind,
    ClaudeTrustWaitFolder,
    ClaudeTrustWrite,
)
from cowork.factory.models import (
    FactoryProjectClaudeTrust, FactoryProjectExtraFolders, FactoryProjectLibraryFolder, FactoryWorktree,
)
from cowork.factory.shared_context import shared_context_is_on
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.services.project_repositories import ProjectRepositoryService
from cowork.services.projects import ProjectNotFoundError, ProjectService


class ClaudeTrustTargetUnknown(ValueError):
    """A save named a target the Project doesn't hold. The save stored nothing."""

    def __init__(self, *, kind: ClaudeTrustTargetKind, target: str) -> None:
        super().__init__("claude_trust_target_unknown")
        self.detail = ClaudeTrustRefusalDetail(kind=kind, target=target)


def _targets(*, session: Session, project_id: UUID) -> dict[ClaudeTrustTargetKind, set[str]]:
    """The targets the Project holds now. Raises ``ProjectNotFoundError`` for an unknown Project."""
    scoped = ScopedSession(session, LOCAL_SCOPE)
    project = ProjectService(scoped).get_project(project_id)
    resources = {resource.id for resource in ProjectRepositoryService(scoped).list_resources(project)}
    extra = session.get(FactoryProjectExtraFolders, project_id)
    folders = set(extra.folders) if extra is not None else set()
    library = session.get(FactoryProjectLibraryFolder, project_id)
    if library is not None:
        folders.add(library.folder)
    return {ClaudeTrustTargetKind.repository: resources, ClaudeTrustTargetKind.extra_folder: folders}


def _folder_name(folder: str) -> str:
    return PurePath(folder).name or folder


def _listed(*, session: Session, project_id: UUID) -> list[ClaudeTrustTarget]:
    """The folders a Claude Code agent of the Project gets, in the order a launch lists them: each resource with a
    folder on this computer, each extra folder, then the Project's own Library folder while its Shared context is on,
    as ``project_extra_folders._reads`` grants it. Raises ``ProjectNotFoundError`` for an unknown Project."""
    scoped = ScopedSession(session, LOCAL_SCOPE)
    project = ProjectService(scoped).get_project(project_id)
    listed: list[ClaudeTrustTarget] = []
    for resource in ProjectRepositoryService(scoped).list_resources(project):
        folder = resource.local_path if resource.kind == "repository" else resource.path
        if folder:
            listed.append(ClaudeTrustTarget(
                kind=ClaudeTrustTargetKind.repository, target=resource.id, name=resource.name, folder=folder,
            ))
    extra = session.get(FactoryProjectExtraFolders, project_id)
    for folder in extra.folders if extra is not None else []:
        listed.append(ClaudeTrustTarget(
            kind=ClaudeTrustTargetKind.extra_folder, target=folder, name=_folder_name(folder), folder=folder,
        ))
    library = session.get(FactoryProjectLibraryFolder, project_id)
    shown = {each.target for each in listed if each.kind == ClaudeTrustTargetKind.extra_folder}
    if library is not None and library.folder not in shown and shared_context_is_on(
        session=session, project_id=str(project_id),
    ):
        listed.append(ClaudeTrustTarget(
            kind=ClaudeTrustTargetKind.extra_folder, target=library.folder, name=_folder_name(library.folder),
            folder=library.folder, library=True,
        ))
    return listed


def _rows(*, session: Session, project_id: UUID) -> list[FactoryProjectClaudeTrust]:
    statement = (
        select(FactoryProjectClaudeTrust)
        .where(col(FactoryProjectClaudeTrust.project_id) == project_id)
        .order_by(col(FactoryProjectClaudeTrust.answered_at), col(FactoryProjectClaudeTrust.target))
    )
    return list(session.exec(statement))


def _held(*, session: Session, project_id: UUID) -> list[ClaudeTrustAnswer]:
    """The stored answers whose target the Project still holds. An answer for a removed repository or folder stays
    stored and is left out, so the folder is asked again if the person adds it back under the same id or path."""
    targets = _targets(session=session, project_id=project_id)
    return [
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind(row.target_kind), target=row.target, trusted=row.trusted)
        for row in _rows(session=session, project_id=project_id)
        if row.target in targets.get(ClaudeTrustTargetKind(row.target_kind), set())
    ]


def _answers(*, session: Session, project_id: UUID) -> ClaudeTrustAnswers:
    return ClaudeTrustAnswers(
        project_id=str(project_id), targets=_listed(session=session, project_id=project_id),
        answers=_held(session=session, project_id=project_id),
    )


def get_claude_trust(*, db_uri: str, project_id: UUID) -> ClaudeTrustAnswers:
    """The folders a Claude Code agent of the Project gets, and the Project's answers for the targets it holds now.
    Raises ``ProjectNotFoundError`` for an unknown Project."""
    with read_transaction(db_uri=db_uri) as session:
        return _answers(session=session, project_id=project_id)


def save_claude_trust(*, db_uri: str, project_id: UUID, write: ClaudeTrustWrite) -> ClaudeTrustAnswers:
    """Store each answer in ``write``, replacing the target's earlier one. Raises ``ClaudeTrustTargetUnknown`` for
    the first answer whose target the Project doesn't hold, and ``ProjectNotFoundError`` for an unknown Project,
    having stored nothing. The targets are read in the write's own transaction, so a folder removed since the window
    drew the question is refused rather than stored."""
    now = datetime.now(UTC)
    with write_transaction(db_uri=db_uri) as session:
        targets = _targets(session=session, project_id=project_id)
        for answer in write.answers:
            if answer.target not in targets[answer.kind]:
                raise ClaudeTrustTargetUnknown(kind=answer.kind, target=answer.target)
        for answer in write.answers:
            row = session.get(FactoryProjectClaudeTrust, (project_id, answer.kind.value, answer.target))
            if row is None:
                row = FactoryProjectClaudeTrust(
                    project_id=project_id, target_kind=answer.kind.value, target=answer.target,
                    trusted=answer.trusted, answered_at=now,
                )
            elif row.trusted != answer.trusted:
                row.trusted = answer.trusted
                row.answered_at = now
            session.add(row)
        session.flush()
        return _answers(session=session, project_id=project_id)


def launch_claude_trust(*, session: Session, project_id: str | None) -> ClaudeTrust:
    """The answers a Claude Code launch of ``project_id`` acts on. Empty for no Project, an ID that names none, or a
    Project with no answers."""
    if project_id is None:
        return ClaudeTrust()
    try:
        key = UUID(project_id)
    except ValueError:
        return ClaudeTrust()
    stored = select(FactoryProjectClaudeTrust.target).where(col(FactoryProjectClaudeTrust.project_id) == key).limit(1)
    if session.exec(stored).first() is None:
        return ClaudeTrust()
    try:
        answers = _held(session=session, project_id=key)
    except ProjectNotFoundError:
        return ClaudeTrust()
    def targets(kind: ClaudeTrustTargetKind, *, trusted: bool) -> list[str]:
        return [each.target for each in answers if each.kind == kind and each.trusted == trusted]

    return ClaudeTrust(
        trusted_resources=targets(ClaudeTrustTargetKind.repository, trusted=True),
        declined_resources=targets(ClaudeTrustTargetKind.repository, trusted=False),
        trusted_folders=targets(ClaudeTrustTargetKind.extra_folder, trusted=True),
        declined_folders=targets(ClaudeTrustTargetKind.extra_folder, trusted=False),
    )


def named_wait_folder(*, session: Session, project_id: str | None,
                      folder: ClaudeTrustWaitFolder) -> ClaudeTrustWaitFolder:
    """``folder``, a folder a Claude Code process asks to trust, with its repository's name as the Project's trust
    question shows it (``_listed``). Desktop main names a repository's worktree by its path's last part, a folder it
    made, so the name comes from the Project. A folder the person can't answer for, an extra folder, or a repository
    the Project no longer holds keeps the name desktop main sent."""
    if folder.kind != ClaudeTrustTargetKind.repository or not folder.answerable or project_id is None:
        return folder
    try:
        listed = _listed(session=session, project_id=UUID(project_id))
    except (ValueError, ProjectNotFoundError):
        return folder
    for target in listed:
        if target.target == folder.target:
            return folder.model_copy(update={"name": target.name})
    return folder


def declined_worktrees(*, trust: ClaudeTrust, cwd: str, folders: Sequence[FactoryWorktree]) -> set[str]:
    """The paths among a session's ``folders`` whose repository ``trust`` declines, which a Claude Code launch leaves
    off its ``--add-dir`` list. The working folder ``cwd`` is never among them: Claude Code always works there."""
    declined = set(trust.declined_resources)
    return {row.path for row in folders if row.resource_id in declined and row.path != cwd}
