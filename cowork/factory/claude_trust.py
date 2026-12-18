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
    CLAUDE_TRUST_SESSION_UNKNOWN,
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
    FactoryHostedTab, FactoryProjectClaudeTrust, FactoryProjectExtraFolders, FactoryProjectLibraryFolder,
    FactoryWorktree,
)
from cowork.factory.session_launches import last_launch_state_in_transaction
from cowork.factory.shared_context import shared_context_is_on
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.services.project_repositories import ProjectRepositoryService
from cowork.services.projects import ProjectNotFoundError, ProjectService


class ClaudeTrustTargetUnknown(ValueError):
    """A save named a target the Project doesn't hold. The save stored nothing."""

    def __init__(self, *, kind: ClaudeTrustTargetKind, target: str) -> None:
        super().__init__("claude_trust_target_unknown")
        self.detail = ClaudeTrustRefusalDetail(kind=kind, target=target)


class ClaudeTrustSessionUnknown(LookupError):
    """A read named a session that is no agent of the Project with a tab on its newest launch."""

    def __init__(self) -> None:
        super().__init__(CLAUDE_TRUST_SESSION_UNKNOWN)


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


def _waited_on(*, session: Session, project_id: UUID, session_id: str,
               listed: Sequence[ClaudeTrustTarget]) -> list[ClaudeTrustTarget]:
    """The targets among ``listed`` that the agent ``session_id`` waits to trust and the question answers: each
    folder its current tab's spawn named answerable (``FactoryHostedTab.trust_folders``), matched by kind and target,
    in that order. Raises ``ClaudeTrustSessionUnknown`` for a session of another Project, or one whose newest launch
    has no tab."""
    tab = session.get(FactoryHostedTab, session_id)
    latest = last_launch_state_in_transaction(session=session, session_id=session_id)
    if tab is None or latest is None or tab.launch_seq != latest[0].seq or tab.project_id != str(project_id):
        raise ClaudeTrustSessionUnknown()
    unseen = {(target.kind, target.target): target for target in listed}
    waited: list[ClaudeTrustTarget] = []
    for stored in tab.trust_folders:
        folder = ClaudeTrustWaitFolder.model_validate(stored)
        target = unseen.pop((folder.kind, folder.target), None) if folder.answerable else None
        if target is not None:
            waited.append(target)
    return waited


def get_claude_trust(*, db_uri: str, project_id: UUID, session_id: str | None = None) -> ClaudeTrustAnswers:
    """The folders a Claude Code agent of the Project gets, and the Project's answers for the targets it holds now.
    With ``session_id``, the folders are only those that agent waits to trust (``_waited_on``). Raises
    ``ProjectNotFoundError`` for an unknown Project, and ``ClaudeTrustSessionUnknown`` for a session the read can't
    use."""
    with read_transaction(db_uri=db_uri) as session:
        answers = _answers(session=session, project_id=project_id)
        if session_id is None:
            return answers
        waited = _waited_on(session=session, project_id=project_id, session_id=session_id, listed=answers.targets)
        return answers.model_copy(update={"targets": waited})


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
    """``folder``, a folder a Claude Code process asks to trust, with the names the window shows, from the Project's
    trust question (``_listed``). Desktop main names a repository's worktree by its path's last part, a folder it
    made, so its name comes from the Project's repository. A folder the person can't answer for, an extra folder,
    or a repository the Project no longer holds keeps the name desktop main sent. A folder inside a repository's
    checkout (``inside``) names the Project's repository whose folder is that checkout, or the checkout's last
    part."""
    named = folder.kind == ClaudeTrustTargetKind.repository and folder.answerable
    if not named and folder.inside is None:
        return folder
    try:
        listed = _listed(session=session, project_id=UUID(project_id)) if project_id is not None else []
    except (ValueError, ProjectNotFoundError):
        listed = []
    repositories = [target for target in listed if target.kind == ClaudeTrustTargetKind.repository]
    update: dict[str, str] = {}
    if named and (name := next((each.name for each in repositories if each.target == folder.target), None)):
        update["name"] = name
    if folder.inside is not None:
        holding = next((each.name for each in repositories if each.folder == folder.inside), None)
        update["inside"] = holding or _folder_name(folder.inside)
    return folder.model_copy(update=update)


def declined_worktrees(*, trust: ClaudeTrust, cwd: str, folders: Sequence[FactoryWorktree]) -> set[str]:
    """The paths among a session's ``folders`` whose repository ``trust`` declines, which a Claude Code launch leaves
    off its ``--add-dir`` list. The working folder ``cwd`` is never among them: Claude Code always works there."""
    declined = set(trust.declined_resources)
    return {row.path for row in folders if row.resource_id in declined and row.path != cwd}
