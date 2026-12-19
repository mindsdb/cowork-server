"""The work item's branch, made at the first start of an agent that writes code.

The branch is made in each of the work item's repositories, in the user's own
checkout, with ``git branch --no-track``: no checkout, so HEAD, the working
files and ``git status`` stay as they were. It starts at the base branch's
commit on the repository's remote, after a fetch of that one branch, or at the
local base branch when the repository has no remote. Every base is fetched
before the first branch is made, so a base that can't be fetched leaves no
branch anywhere. The only ref this module deletes is one the same call made,
when the record of it fails, and only while it still points where the call
left it. Nothing here renames or force-creates a ref.

Before that, and again right before it, the name is checked free in each
repository: on the remote with ``git ls-remote``, among the local branches
without case, and in ``git worktree list``. A branch that is a leading path of
the name, or that sits under it, blocks it too, since Git can't keep both. A
repository that already has the work item's own branch passes, whether the
work item records it there or a call made it there and could not record it. A
repository that is no longer in the Project, or has no checkout on this
computer, keeps the agent from starting until the user fixes the Project.

A Fix my PR work item names its PR's head branch from its Start, and its Review
takes that branch instead of making one: ``git fetch`` brings the PR's head, and
the local branch is created there, or fast-forwarded to it, with no checkout. A
local branch checked out in any folder, the user's own checkout included, or one
with commits the PR lacks, keeps Review from starting, and Cowork changes
nothing: it never switches the user's checkout or drops a commit.

A work item with no repository and no branch takes the Project's repositories
as they are now, as creating it would have copied them, so a repository added
to the Project after the work item still counts. The branch's record writes
them into the work item.

Git runs in the environment desktop main sends, without the variables that
point Git at another repository, whether desktop main or the sidecar's own
environment sets them, with prompts off and a timeout. Desktop main calls the
branch route before it records the go, so the first session record carries
the branch.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, NamedTuple
from uuid import uuid4

from pydantic import BaseModel
from sqlmodel import Session, select

from cowork.coding.project_models import RepositoryResource
from cowork.coding.workspace import GitRunner, WorkspaceError
from cowork.factory import worktrees
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_records import Proposal, ask_from_row
from cowork.factory.branch_ownership import branch_generation
from cowork.factory.branch_names import is_usable_branch_name, proposed_name
from cowork.factory.git_worktree_list import checked_out_branches
from cowork.factory.handoff_answers import HandoffStart, branch_start
from cowork.factory.library import publish_auto_log
from cowork.factory.models import AskRow, FactoryWorkItemRepositoryRow
from cowork.factory.work_item_contracts import (
    PR_FIX,
    FlowAgent,
    WorkItem,
    WorkItemRepository,
    makes_branch,
)
from cowork.factory.work_item_lock import work_item_lock
from cowork.factory.work_item_repositories import (
    WorkItemProjectNotFound,
    WorkItemRepositoryError,
    resolve_work_item_repositories,
)
from cowork.factory.work_items import WorkItemNotFound, get_work_item, proposal_matches_checkouts, record_branch, retired_branch_tips
from cowork.factory.worktrees import checkout_problem, git_failure, project_repositories, without_cowork_variables
from cowork.factory.write_path import read_transaction

logger = logging.getLogger(__name__)

#: How long one Git command may run, ``git ls-remote`` included.
GIT_TIMEOUT_SECONDS = 20
#: How long the fetch of one base branch may run: it moves objects, and a
#: checkout whose copy of the base is weeks old can need many of them.
FETCH_TIMEOUT_SECONDS = 120
#: The variables that point Git at another repository, index or object store
#: than the checkout it runs in: what ``git rev-parse --local-env-vars``
#: prints, plus ``GIT_NAMESPACE``. ``GIT_CONFIG_PARAMETERS`` and
#: ``GIT_CONFIG_COUNT`` stay, as they carry the user's own settings.
REPOSITORY_VARIABLES = frozenset({
    "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR", "GIT_CONFIG", "GIT_DIR", "GIT_GRAFT_FILE",
    "GIT_IMPLICIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_NAMESPACE", "GIT_NO_REPLACE_OBJECTS", "GIT_OBJECT_DIRECTORY",
    "GIT_PREFIX", "GIT_REPLACE_REF_BASE", "GIT_SHALLOW_FILE", "GIT_WORK_TREE",
})
#: Cowork's words, in a 503, when Git made the branch, the record of it
#: failed, and Cowork removed what this call made.
NOT_RECORDED = "Cowork made the branch but could not record it, so it removed it again"
#: Cowork's words when the record failed and a branch this call made had moved
#: on before Cowork could remove it, so it stays.
NOT_RECORDED_KEPT = "Cowork made the branch but could not record it, and the branch here stays as it has new commits"

#: ``behind``, ``checked_out`` and ``diverged`` are Fix my PR's, for the PR's head branch in the user's checkout:
#: a local branch the PR has moved past, one a folder has checked out, and one with commits the PR lacks.
#: Mirrored as BranchRepositoryState in cowork's src/shared/factory-branch.ts.
CheckState = Literal["free", "taken", "unreachable", "missing", "own", "behind", "checked_out", "diverged"]
CreateState = Literal["created", "own"]
#: The states that keep the agent from starting until the user changes the name, the Project or the checkout.
BLOCKING: frozenset[CheckState] = frozenset({"taken", "missing", "checked_out", "diverged"})


class RepositoryCheck(BaseModel):
    resource_id: str
    repo: str
    state: CheckState
    #: Git's words for a taken or unreachable state, or Cowork's own sentence
    #: where Cowork found the state without Git saying it: a branch another one
    #: blocks, a repository with no checkout, or one no longer in the Project.
    git: str | None = None


class RepositoryCreated(BaseModel):
    resource_id: str
    repo: str
    state: CreateState
    git: str | None = None


#: ``no_remote_repository`` when the Project has checkouts but none with a remote, which a work item
#: with no repository runs in as plain folders. A branch needs a remote repository.
NoRepositoryReason = Literal["no_repository", "no_remote_repository"]


class BranchCheck(BaseModel):
    #: The name proposed or asked for, or the work item's own branch once it has one.
    name: str
    #: Whether ``name`` is the work item's own branch.
    own: bool
    refusal: NoRepositoryReason | None
    startable: bool
    repositories: list[RepositoryCheck]


class BranchResult(BaseModel):
    branch: str | None
    repositories: list[RepositoryCreated]


class InvalidBranchName(ValueError):
    pass


class NoRepository(Exception):
    """An agent that writes code, on a work item with no repository, in a Project with none it can branch in."""

    def __init__(self, reason: NoRepositoryReason):
        super().__init__(reason)
        self.reason = reason


def _no_repository_reason(*, db_uri: str, item: WorkItem) -> NoRepositoryReason:
    if item.repositories:
        return "no_repository"
    with read_transaction(db_uri=db_uri) as session:
        project = worktrees._project(session, project_id=item.project_id)
        return "no_remote_repository" if project.listed_folders() and not project.remote_repositories() else "no_repository"


#: Mirrored in cowork's src/shared/factory-branch.ts.
BlockedError = Literal["branch_taken", "branch_checked_out", "branch_diverged", "repository_missing"]


class BranchBlocked(Exception):
    """A repository holds the name, or can't take a branch until the user fixes the Project."""

    def __init__(self, repositories: list[RepositoryCheck]) -> None:
        states = {check.state for check in repositories}
        self.error: BlockedError = (
            "branch_taken" if "taken" in states else "branch_checked_out" if "checked_out" in states
            else "branch_diverged" if "diverged" in states else "repository_missing"
        )
        super().__init__(self.error)
        self.repositories = repositories


class AskChanged(Exception):
    """The ask the start answers is no next-agent ask for this work item and agent, or it closed."""


class GitFailed(Exception):
    """Git could not reach a remote, fetch the base, or make the branch."""

    def __init__(self, *, resource_id: str, repo: str, git: str) -> None:
        super().__init__(git)
        self.resource_id = resource_id
        self.repo = repo
        self.git = git


class _Checkout(NamedTuple):
    repository: WorkItemRepository
    path: Path
    base_remote: str | None = None


class _Checked(NamedTuple):
    check: RepositoryCheck
    #: None for a repository with no checkout to run Git in.
    checkout: _Checkout | None
    resume_tip: str | None = None
    remote_tip: str | None = None


class GitAnswer(NamedTuple):
    status: int
    output: str
    #: Git's words for a failure, else "".
    error: str


class _Git:
    """Git in one checkout, with the caller's environment, no prompt and a timeout."""

    def __init__(self, *, checkout: _Checkout, environment: dict[str, str]) -> None:
        self.checkout = checkout
        # Set after the caller's values, so a login shell's own setting can't turn prompts back on.
        self.environment = {**without_cowork_variables(environment), "GIT_TERMINAL_PROMPT": "0"}
        self._runner = GitRunner()

    def run(self, *args: str, timeout: int = GIT_TIMEOUT_SECONDS) -> GitAnswer:
        # An empty input closes Git's stdin, so nothing waits on it. Without the
        # repository variables, the checkout Git runs in is the repository it works on.
        result = self._runner.run(
            self.checkout.path, *args, check=False, input_text="", environment=self.environment,
            timeout=timeout, unset=REPOSITORY_VARIABLES,
        )
        return GitAnswer(result.returncode, result.stdout, git_failure(result) if result.returncode != 0 else "")

    def lines(self, *args: str) -> list[str]:
        answer = self.run(*args)
        if answer.status != 0:
            raise WorkspaceError(answer.error)
        return [line for line in answer.output.splitlines() if line]

    def remote(self) -> str | None:
        """The base branch's configured remote, else ``origin``, else the only remote."""
        remotes = [name for name in self.lines("remote") if not name.startswith("-")]
        if self.checkout.base_remote:
            if self.checkout.base_remote not in remotes:
                raise WorkspaceError(f"Checkout no longer has the imported remote {self.checkout.base_remote}")
            return self.checkout.base_remote
        answer = self.run("config", "--get", f"branch.{self.checkout.repository.base_branch}.remote")
        configured = answer.output.strip() if answer.status == 0 else ""
        if configured in remotes:
            return configured
        if "origin" in remotes:
            return "origin"
        return remotes[0] if len(remotes) == 1 else None


def checkout_identity(common: Path) -> str:
    """Identify the Git store a branch belongs to, including a clone replaced at the same path."""
    info = common.stat()
    return hashlib.sha256(f"{common.resolve()}\0{info.st_dev}\0{info.st_ino}".encode()).hexdigest()


def _conflict(name: str, branches: Iterable[str], *, fold: bool) -> str | None:
    """The first branch that is ``name``, a leading path of it, or under it."""
    wanted = name.casefold() if fold else name
    for branch in branches:
        held = branch.casefold() if fold else branch
        if held == wanted or wanted.startswith(f"{held}/") or held.startswith(f"{wanted}/"):
            return branch
    return None


def _held_words(*, name: str, branch: str) -> str:
    """Git's own words for a branch name that another branch blocks."""
    if branch.casefold() == name.casefold():
        return f"a branch named '{branch}' already exists"
    return f"'refs/heads/{branch}' exists; cannot create 'refs/heads/{name}'"


def _leading_paths(name: str) -> list[str]:
    parts = name.split("/")
    return ["/".join(parts[:depth]) for depth in range(1, len(parts))]


def _start_point(git: _Git, *, remote: str | None) -> str:
    """The ref a new branch starts at: the remote's base branch as fetched, or the local one with no remote."""
    base = git.checkout.repository.base_branch
    return f"refs/heads/{base}" if remote is None else f"refs/remotes/{remote}/{base}"


def _left_here(git: _Git, *, name: str, remote: str | None) -> bool:
    """Whether the local branch ``name`` is as this module makes it: no upstream,
    and on the base branch's line, at, after or behind its start point. A call
    that made the work item's branch and could not record it leaves it so."""
    if git.run("config", "--get", f"branch.{name}.merge").status == 0:
        return False
    branch, start = f"refs/heads/{name}", _start_point(git, remote=remote)
    return any(
        git.run("merge-base", "--is-ancestor", older, newer).status == 0
        for older, newer in ((start, branch), (branch, start))
    )


def _taken_locally(git: _Git, *, name: str, branches: list[str]) -> str | None:
    held = _conflict(name, branches, fold=True)
    if held is not None:
        return _held_words(name=name, branch=held)
    listing = git.run("worktree", "list", "--porcelain", "-z")
    if listing.status != 0:
        raise WorkspaceError(listing.error)
    worktrees = {branch: str(paths[-1]) for branch, paths in checked_out_branches(listing.output).items()}
    held = _conflict(name, worktrees, fold=True)
    if held is not None:
        return f"'{held}' is already used by worktree at '{worktrees[held]}'"
    return None


def _taken_on_remote(git: _Git, *, remote: str, name: str, retired_tip: str | None = None) -> str | None:
    """Git's words when the remote holds the name or a branch that blocks it."""
    patterns = [f"refs/heads/{name}", f"refs/heads/{name}/*", *(f"refs/heads/{path}" for path in _leading_paths(name))]
    answer = git.run("ls-remote", "--exit-code", "--heads", remote, *patterns)
    if answer.status == 2:
        return None
    if answer.status != 0:
        raise WorkspaceError(answer.error)
    refs = []
    for line in answer.output.splitlines():
        oid, _, ref = line.partition("\t")
        if ref and not (ref == f"refs/heads/{name}" and oid == retired_tip):
            refs.append(ref)
    held = _conflict(name, [ref.removeprefix("refs/heads/") for ref in refs if ref.startswith("refs/heads/")], fold=False)
    if held is None:
        return None
    return f"{remote} has refs/heads/{held}: {_held_words(name=name, branch=held)}"


def _check_one(git: _Git, *, name: str, own: bool, retired_tip: str | None = None) -> RepositoryCheck:
    """Free, taken or unreachable; ``own`` when ``name`` is the work item's own
    branch and this repository already holds it as this module makes it."""
    repository = git.checkout.repository
    try:
        remote = git.remote()
        branches = [ref.removeprefix("refs/heads/") for ref in git.lines("for-each-ref", "--format=%(refname)", "refs/heads/")]
        left_here = own and name in branches and _left_here(git, name=name, remote=remote)
        words = _taken_locally(git, name=name, branches=[branch for branch in branches if not (left_here and branch == name)])
        if words is None and remote is not None:
            words = _taken_on_remote(git, remote=remote, name=name, retired_tip=retired_tip)
    except WorkspaceError as error:
        return RepositoryCheck(resource_id=repository.resource_id, repo=repository.repo, state="unreachable", git=str(error))
    state: CheckState = "taken" if words is not None else "own" if left_here else "free"
    return RepositoryCheck(resource_id=repository.resource_id, repo=repository.repo, state=state, git=words)


def _fetch_base(git: _Git) -> str:
    """Fetch the base branch alone, and answer the ref a new branch starts at."""
    repository = git.checkout.repository
    try:
        remote = git.remote()
        start = _start_point(git, remote=remote)
        if remote is not None:
            # A full refspec updates the remote-tracking ref even where the clone's own refspec leaves
            # the base out, as a single-branch clone's does, and never takes a tag of the same name.
            answer = git.run(
                "fetch", "--no-tags", remote, f"+refs/heads/{repository.base_branch}:{start}",
                timeout=FETCH_TIMEOUT_SECONDS,
            )
            if answer.status != 0:
                raise WorkspaceError(answer.error)
    except WorkspaceError as error:
        raise GitFailed(resource_id=repository.resource_id, repo=repository.repo, git=str(error)) from error
    return start


def _make_one(git: _Git, *, name: str, start: str) -> _Made:
    """Make the branch at ``start`` with no checkout and no upstream, and identify this creation and checkout."""
    repository = git.checkout.repository
    try:
        oid, = git.lines("rev-parse", "--verify", "--end-of-options", f"{start}^{{commit}}")
        # A unique creation entry survives normal commits, while a replacement branch has its own log.
        message = f"Factory created {uuid4().hex}"
        answer = git.run("update-ref", "--no-deref", "--create-reflog", "-m", message,
                         f"refs/heads/{name}", oid, "0" * len(oid))
        if answer.status != 0:
            raise WorkspaceError(answer.error)
        common, = git.lines("rev-parse", "--path-format=absolute", "--git-common-dir")
        generation = branch_generation(Path(common), name, creation_message=message)
        return _Made(git, oid, generation, checkout_identity(Path(common)))
    except WorkspaceError as error:
        raise GitFailed(resource_id=repository.resource_id, repo=repository.repo, git=str(error)) from error


def _remote_head(git: _Git, *, remote: str, name: str) -> str:
    """Fetch the PR's head branch alone into its remote-tracking ref, and answer that ref."""
    tracking = f"refs/remotes/{remote}/{name}"
    answer = git.run("fetch", "--no-tags", remote, f"+refs/heads/{name}:{tracking}", timeout=FETCH_TIMEOUT_SECONDS)
    if answer.status != 0:
        raise WorkspaceError(answer.error)
    return tracking


def _check_adopt(git: _Git, *, name: str) -> RepositoryCheck:
    """Fix my PR: whether this checkout can take the PR's head branch ``name``, and how."""
    repository = git.checkout.repository

    def check(state: CheckState, words: str | None = None) -> RepositoryCheck:
        return RepositoryCheck(resource_id=repository.resource_id, repo=repository.repo, state=state, git=words)

    try:
        remote = git.remote()
        if remote is None:
            return check("unreachable", "This checkout has no remote to fetch the PR's branch from")
        tracking = _remote_head(git, remote=remote, name=name)
        branches = [ref.removeprefix("refs/heads/") for ref in git.lines("for-each-ref", "--format=%(refname)", "refs/heads/")]
        held = _conflict(name, [branch for branch in branches if branch != name], fold=True)
        if held is not None:
            return check("taken", _held_words(name=name, branch=held))
        listing = git.run("worktree", "list", "--porcelain", "-z")
        if listing.status != 0:
            raise WorkspaceError(listing.error)
        folders = checked_out_branches(listing.output).get(name)
        if folders:
            return check("checked_out", f"'{name}' is checked out at '{folders[-1]}'")
        if name not in branches:
            return check("free")
        local, head = (git.lines("rev-parse", "--verify", "--end-of-options", ref)[0] for ref in (f"refs/heads/{name}", tracking))
        if local == head:
            return check("own")
        if git.run("merge-base", "--is-ancestor", local, head).status == 0:
            return check("behind")
        return check("diverged", f"'{name}' has commits that {remote}/{name} doesn't")
    except WorkspaceError as error:
        return check("unreachable", str(error))


def _pr_head(git: _Git, *, name: str) -> str:
    """Fix my PR: fetch the PR's head branch ``name`` and answer its commit, where its branch starts."""
    try:
        remote = git.remote()
        if remote is None:
            raise WorkspaceError("This checkout has no remote to fetch the PR's branch from")
        head, = git.lines("rev-parse", "--verify", "--end-of-options", _remote_head(git, remote=remote, name=name))
        return head
    except WorkspaceError as error:
        repository = git.checkout.repository
        raise GitFailed(resource_id=repository.resource_id, repo=repository.repo, git=str(error)) from error


def _fast_forward(git: _Git, *, name: str, head: str) -> None:
    """Fix my PR: move the user's branch ``name`` along the PR to ``head``, only while it still points where it was
    read, so a commit made meanwhile stays."""
    repository = git.checkout.repository
    try:
        local, = git.lines("rev-parse", "--verify", "--end-of-options", f"refs/heads/{name}")
        if git.run("merge-base", "--is-ancestor", local, head).status != 0:
            raise WorkspaceError(f"'{name}' has commits that the PR's head doesn't")
        answer = git.run("update-ref", f"refs/heads/{name}", head, local)
        if answer.status != 0:
            raise WorkspaceError(answer.error)
    except WorkspaceError as error:
        raise GitFailed(resource_id=repository.resource_id, repo=repository.repo, git=str(error)) from error


def _restart_point(git: _Git, branch: str, retired_tip: str | None, remote_tip: str | None) -> str:
    if retired_tip and git.run("cat-file", "-e", f"{retired_tip}^{{commit}}").status == 0:
        return retired_tip
    if remote_tip and (remote := git.remote()):
        ref = f"refs/heads/{branch}"
        if git.run("ls-remote", "--heads", remote, ref).output.strip() == f"{remote_tip}\t{ref}":
            if git.run("fetch", "--no-tags", remote, ref, timeout=FETCH_TIMEOUT_SECONDS).status == 0:
                if git.run("cat-file", "-e", f"{remote_tip}^{{commit}}").status == 0:
                    return remote_tip
    return _fetch_base(git)


def _remove_made(made: list[_Made], *, name: str) -> list[_Made]:
    """Delete each branch this call made, only while it still points at the
    commit the call made it at. Answers the ones that stay."""
    kept: list[_Made] = []
    for entry in made:
        common, = entry.git.lines("rev-parse", "--path-format=absolute", "--git-common-dir")
        if (not entry.generation or checkout_identity(Path(common)) != entry.checkout_receipt
                or branch_generation(Path(common), name) != entry.generation):
            kept.append(entry)
            continue
        answer = entry.git.run("update-ref", "-d", f"refs/heads/{name}", entry.commit)
        if answer.status != 0:
            kept.append(entry)
    return kept


def branch_name_for(*, item: WorkItem, requested: str | None, prefix: str | None) -> str:
    """The work item's own branch once it has one, else the name asked for, else the proposed one."""
    if item.branch is not None:
        return item.branch
    name = requested if requested is not None else proposed_name(item=item, prefix=prefix)
    if not is_usable_branch_name(name):
        raise InvalidBranchName(name)
    return name


def branch_repositories(*, db_uri: str, item: WorkItem) -> tuple[list[WorkItemRepository], bool]:
    """The repositories the branch goes in, and whether they come from the
    Project rather than the work item: a work item with none takes the
    Project's current repositories, as creating it would have copied them."""
    if item.repositories:
        return item.repositories, False
    with read_transaction(db_uri=db_uri) as session:
        try:
            repositories = resolve_work_item_repositories(session=session, project_id=item.project_id, selection=None)
        except WorkItemProjectNotFound as error:
            raise WorkItemNotFound from error
        except WorkItemRepositoryError as error:
            # Creating a work item refuses such a Project too; the user fixes the repository there.
            logger.warning("A Project repository can't take a work item's branch", extra={"error": str(error)})
            return [], False
    return repositories, bool(repositories)


def _checkouts(*, db_uri: str, item: WorkItem, repositories: list[WorkItemRepository]) -> list[_Checked]:
    """Each repository's checkout on this computer, or the check that says why it has none."""
    with read_transaction(db_uri=db_uri) as session:
        resources = project_repositories(session, project_id=item.project_id)
    found: list[_Checked] = []
    for repository in repositories:
        resource: RepositoryResource | None = resources.get(repository.resource_id)
        problem = (
            f"Repository {repository.repo} is no longer in this Project" if resource is None
            else checkout_problem(resource)
        )
        if resource is None or problem is not None:
            found.append(_Checked(RepositoryCheck(
                resource_id=repository.resource_id, repo=repository.repo, state="missing", git=problem,
            ), None))
        else:
            checkout = _Checkout(repository=repository, path=Path(resource.local_path or "").expanduser(),
                                 base_remote=resource.remote_for_branch(repository.base_branch))
            found.append(_Checked(_unchecked(repository), checkout))
    return found


def _unchecked(repository: WorkItemRepository) -> RepositoryCheck:
    return RepositoryCheck(resource_id=repository.resource_id, repo=repository.repo, state="free")


def _check_all(
    *, db_uri: str, item: WorkItem, repositories: list[WorkItemRepository], name: str, environment: dict[str, str],
) -> list[_Checked]:
    """Each repository in work item order: its own branch, or the free-name check's answer.

    A repository that holds the work item's own branch, unrecorded, answers ``own``."""
    with read_transaction(db_uri=db_uri) as session:
        retired = {r.resource_id: (r.branch_checkout, r.retired_tip, r.retired_remote, r.retired_remote_tip) for r in session.exec(
            select(FactoryWorkItemRepositoryRow).where(FactoryWorkItemRepositoryRow.work_item_id == item.id)
        ) if r.branch_retired_at}
    pending = [repo for repo in repositories if repo.branch_created_at is None or repo.resource_id in retired]
    answers: dict[str, _Checked] = {}
    for checked in _checkouts(db_uri=db_uri, item=item, repositories=pending):
        if checked.checkout is not None:
            git = _Git(checkout=checked.checkout, environment=environment)
            if item.work_kind == PR_FIX:
                # Fix my PR's branch is the PR's head, so a retired branch restarts there, not at its old tip.
                answers[checked.check.resource_id] = _Checked(_check_adopt(git, name=name), checked.checkout)
                continue
            resume_tip = remote_tip = None
            if receipt := retired.get(checked.check.resource_id):
                try:
                    common, = git.lines("rev-parse", "--path-format=absolute", "--git-common-dir")
                    if receipt[0] == checkout_identity(Path(common)):
                        resume_tip = receipt[1]
                        if receipt[2] and (remote := git.remote()):
                            url = git.run("remote", "get-url", "--", remote)
                            if url.status == 0 and hashlib.sha256(url.output.encode()).hexdigest() == receipt[2]:
                                remote_tip = receipt[3]
                except (WorkspaceError, OSError, ValueError) as error:
                    answers[checked.check.resource_id] = _Checked(checked.check.model_copy(update={
                        "state": "unreachable", "git": str(error),
                    }), None)
                    continue
            checked = _Checked(_check_one(git, name=name, own=name == item.branch and checked.check.resource_id not in retired,
                                         retired_tip=remote_tip), checked.checkout, resume_tip, remote_tip)
        answers[checked.check.resource_id] = checked
    return [
        answers.get(repository.resource_id) or _Checked(RepositoryCheck(
            resource_id=repository.resource_id, repo=repository.repo, state="own",
        ), None)
        for repository in repositories
    ]


def check_branch(
    *, db_uri: str, item: WorkItem, flow_agent: FlowAgent, name: str, environment: dict[str, str],
) -> BranchCheck:
    """Whether ``flow_agent`` can start with ``name`` as the work item's branch."""
    own = name == item.branch
    if not makes_branch(flow_agent=flow_agent, work_kind=item.work_kind):
        return BranchCheck(name=name, own=own, refusal=None, startable=True, repositories=[])
    repositories, _ = branch_repositories(db_uri=db_uri, item=item)
    if not repositories:
        return BranchCheck(name=name, own=own, refusal=_no_repository_reason(db_uri=db_uri, item=item), startable=False,
                           repositories=[])
    checks = [checked.check for checked in _check_all(
        db_uri=db_uri, item=item, repositories=repositories, name=name, environment=environment,
    )]
    startable = all(check.state not in BLOCKING for check in checks)
    return BranchCheck(name=name, own=own, refusal=None, startable=startable, repositories=checks)


class _Made(NamedTuple):
    git: _Git
    commit: str
    generation: str | None
    checkout_receipt: str


def create_part_ref(repository: WorkItemRepository, source: Path, branch: str, revision: str) -> _Made:
    return _make_one(_Git(checkout=_Checkout(repository, source), environment={}), name=branch, start=revision)


def _start_answers(
    *, db_uri: str, ask_id: str, item: WorkItem, flow_agent: FlowAgent,
    approval: HandoffStart | None, resume_opened_seq: int | None,
) -> bool:
    """Whether ``ask_id`` is a next-agent ask, open or just answered with a go,
    that proposes ``flow_agent`` for this work item."""
    with read_transaction(db_uri=db_uri) as session:
        row = session.get(AskRow, ask_id)
        if row is not None and (row.handoff is not None or row.note_continuation is not None):
            if row.note_continuation is not None and (approval is not None or row.go_used_at is not None
                                                      or row.launch_session_id is not None):
                return False
            if approval is None:
                if resume_opened_seq is None:
                    return False
                if not worktrees.worktree_role_supported(flow_agent=flow_agent):
                    raise AskError(status_code=409, body={"reason": "code_worktree_unavailable"})
                # Resume an approval whose branch is already recorded, without touching Git.
                return bool(resume_opened_seq == row.opened_seq and row.go_pick and row.state == "answered" and item.branch and item.repositories
                            and all(repo.branch_created_at for repo in item.repositories)
                            and not retired_branch_tips(session=session, work_item_id=item.id)
                            and row.work_item_id == item.id and row.user_id == item.owner_user_id
                            and row.project_id == item.project_id and row.go_pick.get("flow_agent") == flow_agent
                            and row.proposal and proposal_matches_checkouts(Proposal.model_validate(row.proposal), item))
            if resume_opened_seq is not None:
                return False
            branch_start(session=session, row=row, item=item, flow_agent=flow_agent, answer=approval)
            return True
        if approval is not None or resume_opened_seq is not None:
            return False
        ask = ask_from_row(row=row) if row is not None else None
    if ask is None or ask.kind != "next_agent" or ask.proposal is None:
        return False
    still_starting = ask.state == "open" or (ask.state == "answered" and row is not None and row.go_pick is not None)
    return still_starting and ask.proposal.work_item_id == item.id and ask.proposal.flow_agent == flow_agent


def create_branch(
    *, db_uri: str, owner_user_id: str, work_item_id: str, ask_id: str, flow_agent: FlowAgent, name: str | None,
    prefix: str | None, environment: dict[str, str], approval: HandoffStart | None = None,
    resume_opened_seq: int | None = None,
) -> BranchResult:
    """Make the work item's branch in each repository that doesn't have it yet, and record it.

    A work item that already has its branch ignores ``name``. Every base is
    fetched first, so a fetch that fails makes nothing. One change records the
    branch and each repository made in this call, after the last one or at the
    first creation failure, so a retry makes only the ones still
    missing. A repository that already holds the branch unrecorded is recorded
    as made in this call. A failed record removes what this call made and
    answers ``GitFailed``, so a retry starts again. The start's own ask must
    propose this agent for this work item. For a hand-off, the supplied click
    is validated before Git. The branch, proposal snapshot and approval are
    then written in one transaction. A partial creation records its completed
    repositories and leaves that opening available for retry.
    """
    from cowork.factory.branch_worktrees import branch_operation_lock

    with work_item_lock(work_item_id), branch_operation_lock(db_uri=db_uri, work_item_id=work_item_id):
        item = get_work_item(db_uri=db_uri, owner_user_id=owner_user_id, work_item_id=work_item_id)
        if not makes_branch(flow_agent=flow_agent, work_kind=item.work_kind):
            if approval is not None or resume_opened_seq is not None:
                raise AskChanged
            return BranchResult(branch=item.branch, repositories=[])
        if not _start_answers(db_uri=db_uri, ask_id=ask_id, item=item, flow_agent=flow_agent,
                              approval=approval, resume_opened_seq=resume_opened_seq):
            raise AskChanged
        repositories, from_project = branch_repositories(db_uri=db_uri, item=item)
        if not repositories:
            raise NoRepository(_no_repository_reason(db_uri=db_uri, item=item))
        branch = branch_name_for(item=item, requested=name, prefix=prefix)
        def approve(session: Session, updated: WorkItem, complete: bool) -> None:
            row = session.get(AskRow, ask_id)
            if row is None or approval is None:
                raise AskChanged
            branch_start(session=session, row=row, item=updated, flow_agent=flow_agent, answer=approval,
                         recorded=True, complete=complete)

        result = create_repository_branches(db_uri=db_uri, item=item, branch=branch, repositories=repositories,
                                            environment=environment, from_project=from_project,
                                            after_record=approve if approval is not None else None)
    if approval is not None and approval.by_auto:
        publish_auto_log(db_uri=db_uri, owner_user_id=owner_user_id, work_item_id=work_item_id)
    return result


def create_repository_branches(*, db_uri: str, item: WorkItem, branch: str, repositories: list[WorkItemRepository],
                               environment: dict[str, str], from_project: bool = False,
                               after_record: Callable[[Session, WorkItem, bool], None] | None = None) -> BranchResult:
    """Create or restore the selected repositories while their branch operation is locked."""
    checked = _check_all(db_uri=db_uri, item=item, repositories=repositories, name=branch, environment=environment)
    checks = [entry.check for entry in checked]
    if any(check.state in BLOCKING for check in checks):
        raise BranchBlocked(checks)
    unreachable = next((check for check in checks if check.state == "unreachable"), None)
    if unreachable is not None:
        raise GitFailed(resource_id=unreachable.resource_id, repo=unreachable.repo, git=unreachable.git or "")
    created: dict[str, datetime] = {
        entry.check.resource_id: datetime.now(UTC) for entry in checked
        if entry.check.state == "own" and entry.checkout is not None
    }
    pr_fix = item.work_kind == PR_FIX
    to_make = [
        (_Git(checkout=entry.checkout, environment=environment), entry.check.state) for entry in checked
        if entry.check.state in (("free", "behind") if pr_fix else ("free",)) and entry.checkout is not None
    ]
    resume_tips = {e.check.resource_id: (e.resume_tip, e.remote_tip) for e in checked}
    # Fix my PR's branch starts at the PR's head, which its own fetch brings, not at the base.
    starts = [
        _pr_head(git, name=branch) if pr_fix else _restart_point(git, branch, *resume_tips[git.checkout.repository.resource_id])
        for git, _ in to_make
    ]
    made: list[_Made] = []
    failure: GitFailed | None = None
    for (git, state), start in zip(to_make, starts, strict=True):
        try:
            if state == "behind":
                # A fast-forward only moved the user's branch along the PR, so a failed record keeps it.
                _fast_forward(git, name=branch, head=start)
            else:
                made.append(_make_one(git, name=branch, start=start))
        except GitFailed as error:
            failure = error
            break
        created[git.checkout.repository.resource_id] = datetime.now(UTC)
    if created or (after_record is not None and failure is None):
        try:
            receipts = {entry.git.checkout.repository.resource_id: entry.checkout_receipt for entry in made}
            generations = {entry.git.checkout.repository.resource_id: entry.generation for entry in made}
            record_branch(
                db_uri=db_uri, owner_user_id=item.owner_user_id, work_item_id=item.id, branch=branch,
                created=created, adopt=repositories if from_project else None, checkout_receipts=receipts, generations=generations,
                after_record=(lambda db, updated: after_record(db, updated, failure is None)) if after_record else None,
            )
        except Exception as error:
            logger.exception("Could not record the work item's branch", extra={"work_item_id": item.id})
            kept = _remove_made(made, name=branch)
            if not created or (not kept and isinstance(error, (AskError, AskChanged))):
                raise
            first = kept[0].git.checkout.repository if kept else next(
                repository for repository in repositories if repository.resource_id in created
            )
            raise GitFailed(
                resource_id=first.resource_id, repo=first.repo, git=NOT_RECORDED_KEPT if kept else NOT_RECORDED,
            ) from error
    if failure is not None:
        raise failure
    return BranchResult(branch=branch, repositories=[
        RepositoryCreated(
            resource_id=repository.resource_id, repo=repository.repo,
            state="created" if repository.resource_id in created else "own",
        )
        for repository in repositories
    ])
