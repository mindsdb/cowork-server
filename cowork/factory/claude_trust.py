"""A Project's answers to whether Claude Code agents may work in each of its repositories and extra folders.

The window asks once per folder and saves the answers here. A launch carries them to desktop main
(``launch_claude_trust``), which records Claude Code's own lasting trust for each yes before a Claude Code tab
starts, and leaves each no off that tab's ``--add-dir`` list. A save names only folders the Project holds: one of
its resources by id, or one of its extra folders or its own Library folder by the path the Project stored, so no
answer can reach a folder the person never added.
"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePath
from typing import Self
from uuid import UUID

from sqlmodel import Session, col, delete, select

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
    """The folders a Claude Code agent of the Project may get: each resource with a folder on this computer, in the
    Project's order, each extra folder, then the Project's own Library folder while its Shared context is on, as
    ``project_extra_folders._reads`` grants it. A launch gets its work item's repositories among them. Raises
    ``ProjectNotFoundError`` for an unknown Project."""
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
    """The stored answers whose target the Project still holds. An answer for a removed repository stays stored and is
    left out, and a repository added back gets a new id, so the question asks about it again. An extra folder's
    answer is deleted when the folder leaves the list, unless it is the Project's own Library folder
    (``forget_folders``), so the question asks again about a folder the person adds back under the same path. A
    folder that was the Library folder before the Project moved it keeps its stored answer, which counts while the
    folder is one of the extra folders."""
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


def wait_folders(tab: FactoryHostedTab) -> list[ClaudeTrustWaitFolder]:
    """The folders ``tab``'s process asks to trust, as its spawn receipt named them (``FactoryHostedTab.trust_folders``,
    which stores them as JSON)."""
    return [ClaudeTrustWaitFolder.model_validate(stored) for stored in tab.trust_folders]


@dataclass(frozen=True)
class _Question:
    """The Project's trust question as it stands now: the targets it lists, by kind and target, and those the Project
    declined."""

    listed: dict[tuple[ClaudeTrustTargetKind, str], ClaudeTrustTarget]
    declined: frozenset[tuple[ClaudeTrustTargetKind, str]]

    @classmethod
    def of(cls, answers: ClaudeTrustAnswers) -> Self:
        return cls(
            listed={(target.kind, target.target): target for target in answers.targets},
            declined=frozenset((answer.kind, answer.target) for answer in answers.answers if not answer.trusted),
        )

    def answers(self, folder: ClaudeTrustWaitFolder) -> ClaudeTrustTarget | None:
        """The target the question answers ``folder`` by now, or None. Desktop main marked the folder answerable at the
        spawn, and since then the Project may have removed its target, so the question no longer lists it, or declined
        it. The question never offers a declined folder again, and a declined working folder, which Start again keeps
        and Claude Code always asks about, would only start the agent into the same prompt. So the agent's terminal
        answers a declined folder, and Trust on the Repositories card or the Extra folders row changes the answer."""
        key = (folder.kind, folder.target)
        if not folder.answerable or key in self.declined:
            return None
        return self.listed.get(key)

    def names(self, folder: ClaudeTrustWaitFolder) -> bool:
        """Whether ``folder``'s target is a resource id to look up: a repository desktop main matched to one of the
        Project's resources, which it marks answerable, or one the Project declined, whose answer names a resource."""
        return folder.kind == ClaudeTrustTargetKind.repository and (
            folder.answerable or (folder.kind, folder.target) in self.declined
        )


def _question(*, session: Session, project_id: str | None) -> _Question:
    """The trust question of ``project_id`` as it stands now. A Project that is unknown, or an ID that names none,
    lists no target."""
    try:
        answers = _answers(session=session, project_id=UUID(project_id)) if project_id is not None else None
    except (ValueError, ProjectNotFoundError):
        answers = None
    return _Question.of(answers) if answers is not None else _Question(listed={}, declined=frozenset())


def _waiting_tab(*, session: Session, project_id: UUID, session_id: str) -> FactoryHostedTab:
    """The tab of the agent ``session_id`` on its newest launch. Raises ``ClaudeTrustSessionUnknown`` for a session of
    another Project, or one whose newest launch has no tab."""
    tab = session.get(FactoryHostedTab, session_id)
    latest = last_launch_state_in_transaction(session=session, session_id=session_id)
    if tab is None or latest is None or tab.launch_seq != latest[0].seq or tab.project_id != str(project_id):
        raise ClaudeTrustSessionUnknown()
    return tab


def _waited_on(*, question: _Question, folders: Sequence[ClaudeTrustWaitFolder]) -> list[ClaudeTrustTarget]:
    """The targets the question answers among ``folders``, the folders an agent waits to trust (``_Question.answers``),
    in their order, each once. The target of the agent's working folder is marked ``working``."""
    waited: dict[tuple[ClaudeTrustTargetKind, str], ClaudeTrustTarget] = {}
    for folder in folders:
        target = question.answers(folder)
        if target is not None and (key := (target.kind, target.target)) not in waited:
            waited[key] = target.model_copy(update={"working": True}) if folder.working else target
    return list(waited.values())


def get_claude_trust(*, db_uri: str, project_id: UUID, session_id: str | None = None) -> ClaudeTrustAnswers:
    """The folders a Claude Code agent of the Project may get, and the Project's answers for the targets it holds now.
    With ``session_id``, the folders are only those that agent's current tab waits to trust and the question answers
    (``_waited_on``). Raises ``ProjectNotFoundError`` for an unknown Project, and ``ClaudeTrustSessionUnknown`` for a
    session the read can't use."""
    with read_transaction(db_uri=db_uri) as session:
        answers = _answers(session=session, project_id=project_id)
        if session_id is None:
            return answers
        tab = _waiting_tab(session=session, project_id=project_id, session_id=session_id)
        waited = _waited_on(question=_Question.of(answers), folders=wait_folders(tab))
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


def _launch_path(folder: str) -> str:
    """``folder``, an extra folder or Library folder as the Project stored it, under the path a launch resolves it to
    (``project_extra_folders._launch_folders``). A folder that no longer resolves, as through a link loop, keeps its
    stored path, since no launch passes it: the launch refuses such an extra folder and leaves out such a Library
    folder."""
    try:
        return str(Path(folder).resolve())
    except (OSError, RuntimeError):
        # Python before 3.13 raises a link loop as RuntimeError.
        return folder


def launch_claude_trust(*, session: Session, project_id: str | None) -> ClaudeTrust:
    """The answers a Claude Code launch of ``project_id`` acts on. Empty for no Project, an ID that names none, or a
    Project with no answers. A trusted extra folder comes under the path a launch resolves it to (``_launch_path``),
    since desktop main matches the launch's extra folders by that path, and a stored folder may have turned into a
    link since its Save. A declined one keeps the path the Project stored, which the launch's extra folders leave out
    already (``project_extra_folders._reads``)."""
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
        listed = _listed(session=session, project_id=key)
    except ProjectNotFoundError:
        return ClaudeTrust()
    def targets(kind: ClaudeTrustTargetKind, *, trusted: bool) -> list[str]:
        return [each.target for each in answers if each.kind == kind and each.trusted == trusted]

    declined_resources = targets(ClaudeTrustTargetKind.repository, trusted=False)
    return ClaudeTrust(
        trusted_resources=targets(ClaudeTrustTargetKind.repository, trusted=True),
        declined_resources=declined_resources,
        trusted_folders=[_launch_path(folder) for folder in targets(ClaudeTrustTargetKind.extra_folder, trusted=True)],
        declined_folders=targets(ClaudeTrustTargetKind.extra_folder, trusted=False),
        declined_checkouts=[
            each.folder for each in listed
            if each.kind == ClaudeTrustTargetKind.repository and each.target in declined_resources
        ],
    )


def declined_folders(*, session: Session, project_id: UUID) -> frozenset[str]:
    """The extra folders, the Project's own Library folder among them, that the Project declined for Claude Code, by
    the path the Project stored, which a Claude Code launch leaves off its extra folders
    (``project_extra_folders._reads``)."""
    rows = session.exec(select(FactoryProjectClaudeTrust.target).where(
        col(FactoryProjectClaudeTrust.project_id) == project_id,
        col(FactoryProjectClaudeTrust.target_kind) == ClaudeTrustTargetKind.extra_folder.value,
        col(FactoryProjectClaudeTrust.trusted).is_(False),
    ))
    return frozenset(rows)


def forget_folders(*, session: Session, project_id: UUID, folders: Collection[str]) -> None:
    """Delete the Project's answers for ``folders``, extra folders that left its list, inside the caller's write, so
    the question asks about a folder again if the person adds it back."""
    if folders:
        session.exec(delete(FactoryProjectClaudeTrust).where(
            col(FactoryProjectClaudeTrust.project_id) == project_id,
            col(FactoryProjectClaudeTrust.target_kind) == ClaudeTrustTargetKind.extra_folder.value,
            col(FactoryProjectClaudeTrust.target).in_(folders),
        ))


def declines_repository(*, session: Session, project_id: str, resource_id: str) -> bool:
    """Whether the Project answered Don't trust for its repository ``resource_id``, so a Claude Code agent of it gets
    no folder there (``repository_asks``)."""
    try:
        key = UUID(project_id)
    except ValueError:
        return False
    row = session.get(FactoryProjectClaudeTrust, (key, ClaudeTrustTargetKind.repository.value, resource_id))
    return row is not None and not row.trusted


def named_wait_folders(*, session: Session, project_id: str | None,
                       folders: Sequence[ClaudeTrustWaitFolder]) -> list[ClaudeTrustWaitFolder]:
    """``folders``, the folders a Claude Code process asks to trust as its spawn named them, as the agent's row and its
    event show them, read against the Project's trust question as it stands now (``_question``).

    A folder stays ``answerable`` only while the question answers it (``_Question.answers``). Desktop main names a
    repository's worktree by its path's last part, a folder it made, so a repository whose target names a resource
    (``_Question.names``) takes the name of the Project's repository; a repository the Project no longer holds, a
    folder whose target is no resource id, and an extra folder keep the name desktop main sent. A folder inside a
    repository's checkout keeps that checkout's path in ``inside``, and ``inside_name`` names the Project's
    repository whose folder is that checkout, or the checkout's last part."""
    question = _question(session=session, project_id=project_id)
    repositories = [target for target in question.listed.values() if target.kind == ClaudeTrustTargetKind.repository]
    shown: list[ClaudeTrustWaitFolder] = []
    for folder in folders:
        update: dict[str, str | bool] = {"answerable": question.answers(folder) is not None}
        if question.names(folder) and (
            name := next((each.name for each in repositories if each.target == folder.target), None)
        ):
            update["name"] = name
        if folder.inside is not None:
            holding = next((each.name for each in repositories if each.folder == folder.inside), None)
            update["inside_name"] = holding or _folder_name(folder.inside)
        shown.append(folder.model_copy(update=update))
    return shown


def declined_worktrees(*, trust: ClaudeTrust, cwd: str, folders: Sequence[FactoryWorktree]) -> set[str]:
    """The paths among a session's ``folders`` whose repository ``trust`` declines, which a Claude Code launch leaves
    off its ``--add-dir`` list. The working folder ``cwd`` is never among them: Claude Code always works there."""
    declined = set(trust.declined_resources)
    return {row.path for row in folders if row.resource_id in declined and row.path != cwd}
