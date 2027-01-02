"""The work item's branch, made at the first start of an agent that writes code.

The branch is made in each of the work item's repositories, in the user's own
checkout, with ``git branch --no-track``: no checkout, so HEAD, the working
files and ``git status`` stay as they were. It starts at the base branch's
commit on the repository's remote, after a fetch of that one branch, or at the
local base branch when the repository has no remote. The repositories are
checked at once, and then their bases are fetched at once, one thread per
checkout (``checkout_threads``) and at most eight at a time. A remote that
refuses is asked once more, alone, once the others have answered. Every base is
fetched before the first branch is made, so a base that can't be fetched leaves
no branch anywhere, and the refusal names each repository that failed. The only
ref this module deletes is one the same call made, when a later step of its
creation or the record of it fails, and only while it still points where the
call left it. Nothing here renames or force-creates a ref.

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

A work item with no repository takes the only one its Project has that a
branch can go in, as it is now, so one added to the Project after the work item
still counts. The branch's record writes it into the work item. In a Project
with several, the user picks first: the check and the creation refuse such a
work item before any Git runs.

Git runs in the environment desktop main sends, without the variables that
point Git at another repository, whether desktop main or the sidecar's own
environment sets them, with prompts off and a timeout. Its words are shown
with any credential of the remote's URL and ``sshpass``'s password removed. Desktop main calls the
branch route before it records the go, so the first session record carries
the branch. The window reads where a creation stands, repository by
repository, from its run (``branch_runs``).
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
from collections.abc import Callable, Iterable
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, NamedTuple
from urllib.parse import unquote, urlsplit
from uuid import uuid4

from pydantic import BaseModel
from sqlmodel import Session, select

from cowork.coding.project_models import RepositoryResource
from cowork.coding.redaction import REDACTED, sanitize
from cowork.coding.workspace import GitRunner, WorkspaceError, git_timed_out
from cowork.factory import worktrees
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_records import Proposal, ask_from_row
from cowork.factory.branch_ownership import branch_generation
from cowork.factory.branch_names import is_usable_branch_name, proposed_name
from cowork.factory.branch_runs import ReportPhase, branch_run, no_run
from cowork.factory.checkout_threads import RemoteTurns, ask_remote, by_checkout, checkout_key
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
    NoRepositorySelected,
    WorkItemProjectNotFound,
    WorkItemRepositoryError,
    only_repository,
)
from cowork.factory.work_items import WorkItemNotFound, get_work_item, proposal_matches_checkouts, record_branch, retired_branch_tips
from cowork.factory.worktrees import (
    GIT_FAILURE_MAX_CHARS, checkout_problem, git_words, project_repositories, without_cowork_variables,
)
from cowork.factory.write_path import read_transaction

logger = logging.getLogger(__name__)

#: How long one Git command may run, ``git ls-remote`` included.
GIT_TIMEOUT_SECONDS = 20
#: How long the fetch of one base branch may run: it moves objects, and a
#: checkout whose copy of the base is weeks old can need many of them.
FETCH_TIMEOUT_SECONDS = 120
#: How many checkouts the check, and then the fetch, asks at once, since one host that all the remotes share can
#: refuse more connections than that.
CHECKOUTS_AT_ONCE = 8
#: The calls to remotes that run now. Every check and Start of this process shares the limit, so two of them at once
#: open no more connections to one host than one does. A call waits here before Git starts, so the wait takes nothing
#: from Git's timeout, and it holds its place for that one Git command only.
_remote_calls = threading.BoundedSemaphore(CHECKOUTS_AT_ONCE)
#: The variables that point Git at another repository, index or object store
#: than the checkout it runs in: what ``git rev-parse --local-env-vars``
#: prints, plus ``GIT_NAMESPACE``. ``GIT_CONFIG_PARAMETERS`` and
#: ``GIT_CONFIG_COUNT`` stay, as they carry the user's own settings.
REPOSITORY_VARIABLES = frozenset({
    "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_COMMON_DIR", "GIT_CONFIG", "GIT_DIR", "GIT_GRAFT_FILE",
    "GIT_IMPLICIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_NAMESPACE", "GIT_NO_REPLACE_OBJECTS", "GIT_OBJECT_DIRECTORY",
    "GIT_PREFIX", "GIT_REPLACE_REF_BASE", "GIT_SHALLOW_FILE", "GIT_WORK_TREE",
})
#: Cowork's words for a Git command that ran past its timeout: one that waits on the remote, and any other.
REMOTE_TIMED_OUT = "The remote did not answer in time"
GIT_TIMED_OUT = "Git did not finish in time"
#: The user info an http or https URL holds before its host, which can be a bare access token. ``sanitize`` removes a
#: password and keeps the user name.
_URL_USER = re.compile(r"""(https?://)[^\s/\\?#'"`<>@]+@""", re.IGNORECASE)
#: One word of a shell command, with its quoted parts and escaped characters. A quote that never closes takes the rest
#: of its line. The word never gives a part back (``++``, ``(?>``), so a long line can't make a search try every split.
_SHELL_WORD = r"""(?>(?:'[^']*'|"(?:[^"\\]|\\.)*+"|\\.|[^\s'"\\;&|])++(?:['"].*)?|['"].*)"""
#: The password ``sshpass`` takes on its command line, after any of its other options, or in ``SSHPASS`` for its
#: ``-e``. A shell repeats either when it can't run ``GIT_SSH_COMMAND``. ``-p`` of the command that ``sshpass`` runs
#: is a port, so only ``sshpass``'s own options, of which it has fewer than nine, may stand before the password.
_SSHPASS_PASSWORD = re.compile(
    rf"""(\bSSHPASS=|\bsshpass(?:\.exe)?(?:\s+-(?:v++(?=\s)|e\w*+|v*+[fdP]\s*{_SHELL_WORD})){{0,9}}+\s+-v*+p\s*){_SHELL_WORD}"""
)
#: A host with its end, as it stands after the ``@`` of a URL's login: a name with a dot whose last part starts with a
#: letter, ``localhost`` or an IP address. The last part of a version such as ``v2.1`` starts with a digit.
_HOST_AFTER_LOGIN = re.compile(
    r"@(?=(?:(?:[\w-]+\.)+[a-z][\w-]*|localhost|(?:\d{1,3}\.){3}\d{1,3}|\[[\da-f:.]+\])(?:[:/?#]|\Z))", re.IGNORECASE,
)
#: The settings that hold a URL Git may go to, in a value or, for ``insteadOf``, in the name.
_URL_SETTINGS = r"^(remote\..*\.url|url\..*\.insteadof)$"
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
#: ``no_repository_selected`` when the Project has several repositories a branch can go in, so the user picks.
#: Mirrored in cowork's src/shared/factory-branch.ts.
NoRepositoryReason = Literal["no_repository", "no_remote_repository", "no_repository_selected"]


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
    """An agent that writes code, on a work item with no repository, in a Project with none it can branch in, or
    with several."""

    def __init__(self, reason: NoRepositoryReason):
        super().__init__(reason)
        self.reason = reason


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


class GitFailure(BaseModel):
    """What Git, or Cowork for it, says of one repository where the branch step failed."""

    resource_id: str
    repo: str
    git: str


class GitFailed(Exception):
    """Git could not reach a remote, fetch a base, or make the branch, in each repository of ``failures``: at least
    one, in the work item's order."""

    def __init__(self, failures: list[GitFailure]) -> None:
        super().__init__("; ".join(failure.git for failure in failures))
        self.failures = failures


def _failure(repository: WorkItemRepository, words: str) -> GitFailure:
    return GitFailure(resource_id=repository.resource_id, repo=repository.repo, git=words)


class _Checkout(NamedTuple):
    repository: WorkItemRepository
    source: Path
    base_remote: str | None = None


class _RetiredBranch(NamedTuple):
    """Where a repository's retired branch stood, from its row, so the branch can go on from there."""

    checkout_receipt: str | None
    tip: str | None
    remote_identity: str | None
    remote_tip: str | None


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


def _url_login(url: str) -> str:
    """The ``user:password`` or the user that ``url`` holds before its host, or "". A password with a raw slash, ``?``
    or ``#`` in it ends the host early for a URL parser, which then reads the user as the host and the password's
    start as the port. A start that is no number can't be a port. One that is a number can, so it counts as a password
    only where a host follows a later ``@``."""
    rest = url.partition("://")[2]
    try:
        authority = urlsplit(url).netloc
    except ValueError:
        # A bracket in a password, where the parser wants an IPv6 address.
        authority = re.split(r"[/?#]", rest, maxsplit=1)[0]
    if "@" in authority:
        return authority.rpartition("@")[0]
    _, colon, port = authority.partition(":")
    if not colon or authority.startswith("["):
        return ""
    if port.isdecimal():
        ends = [match.start() for match in _HOST_AFTER_LOGIN.finditer(rest)]
        return rest[:ends[-1]] if ends else ""
    return rest.rpartition("@")[0]


def _url_passwords(url: str) -> set[str]:
    """What ``url`` says of its password: ``user:password`` and the password, each as written and decoded."""
    login = _url_login(url)
    password = login.partition(":")[2]
    return {form for text in (login, password) if password for form in (text, unquote(text))}


def _alone(text: str) -> str:
    """The pattern of ``text`` where no letter, digit or underscore runs on from it: a password as short as ``x``
    stands in many words, and in links that a person must open."""
    before = r"(?<!\w)" if re.match(r"\w", text) else ""
    after = r"(?!\w)" if re.search(r"\w\Z", text) else ""
    return f"{before}{re.escape(text)}{after}"


def _shown(words: str, *, urls: Iterable[str] = ()) -> str:
    """Git's words with any credential of the remote's URL removed, and capped only then: a cut inside a URL would
    leave the start of its credential with nothing to tell it by. ``urls`` are the checkout's own, since ssh repeats
    ``user:password`` with no URL around it, and Git repeats a URL it can't read as it stands."""
    # The longest first, since a password can stand in another. One pass, so that no password is looked for in a marker.
    if passwords := sorted({text for url in urls for text in _url_passwords(url)}, key=len, reverse=True):
        words = re.sub("|".join(_alone(password) for password in passwords), REDACTED, words)
    words = _SSHPASS_PASSWORD.sub(rf"\g<1>{REDACTED}", words)
    return _URL_USER.sub(rf"\g<1>{REDACTED}@", str(sanitize(words)))[:GIT_FAILURE_MAX_CHARS]


class _Git:
    """Git in one checkout, with the caller's environment, no prompt and a timeout. ``turns`` are the ones its step's
    checkouts take at their remotes, and with None it takes them alone."""

    def __init__(self, *, checkout: _Checkout, environment: dict[str, str], turns: RemoteTurns | None = None) -> None:
        self.checkout = checkout
        self.turns = turns
        # Set after the caller's values, so a login shell's own setting can't turn prompts back on.
        self.environment = {**without_cowork_variables(environment), "GIT_TERMINAL_PROMPT": "0"}
        self._runner = GitRunner()

    def run(self, *args: str, timeout: int = GIT_TIMEOUT_SECONDS) -> GitAnswer:
        asks_remote = args[0] in ("ls-remote", "fetch")
        # An empty input closes Git's stdin, so nothing waits on it. Without the
        # repository variables, the checkout Git runs in is the repository it works on.
        try:
            with _remote_calls if asks_remote else nullcontext():
                result = self._runner.run(
                    self.checkout.source, *args, check=False, input_text="", environment=self.environment,
                    timeout=timeout, unset=REPOSITORY_VARIABLES,
                    # A run that hands out its process also ends the helpers Git started, such as git-remote-https,
                    # when it times out. On Windows it would otherwise wait for them.
                    started=(lambda _process: None) if asks_remote else None,
                )
        except WorkspaceError as error:
            if not git_timed_out(error=error):
                raise
            # The runner's own words show the command line. The cause stays, so the error still reads as a timeout.
            raise WorkspaceError(REMOTE_TIMED_OUT if asks_remote else GIT_TIMED_OUT) from error.__cause__
        if result.returncode == 0:
            return GitAnswer(0, result.stdout, "")
        return GitAnswer(result.returncode, result.stdout, _shown(git_words(result), urls=self._urls() if asks_remote else ()))

    def _urls(self) -> list[str]:
        """Each URL the checkout's settings hold."""
        settings = self.run("config", "--get-regexp", _URL_SETTINGS).output
        return [word for word in settings.split() if "://" in word]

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


def _ls_remote(git: _Git, *args: str) -> GitAnswer:
    """``git ls-remote``, asked once more when the remote refuses it (``ask_remote``). Status 2 is Git's answer for
    ``--exit-code`` and no such branch."""
    def ask() -> GitAnswer:
        answer = git.run("ls-remote", *args)
        if answer.status not in (0, 2):
            raise WorkspaceError(answer.error)
        return answer

    return ask_remote(ask, git.turns)


def _fetch(git: _Git, *, remote: str, refspec: str) -> None:
    """``git fetch`` of ``refspec`` alone, asked once more when the remote refuses it (``ask_remote``). Raises
    ``WorkspaceError`` with Git's words."""
    def ask() -> None:
        answer = git.run("fetch", "--no-tags", remote, refspec, timeout=FETCH_TIMEOUT_SECONDS)
        if answer.status != 0:
            raise WorkspaceError(answer.error)

    ask_remote(ask, git.turns)


def _taken_on_remote(git: _Git, *, remote: str, name: str, retired_tip: str | None = None) -> str | None:
    """Git's words when the remote holds the name or a branch that blocks it."""
    patterns = [f"refs/heads/{name}", f"refs/heads/{name}/*", *(f"refs/heads/{path}" for path in _leading_paths(name))]
    answer = _ls_remote(git, "--exit-code", "--heads", remote, *patterns)
    if answer.status == 2:
        return None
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
    remote = git.remote()
    start = _start_point(git, remote=remote)
    if remote is not None:
        # A full refspec updates the remote-tracking ref even where the clone's own refspec leaves
        # the base out, as a single-branch clone's does, and never takes a tag of the same name.
        _fetch(git, remote=remote, refspec=f"+refs/heads/{git.checkout.repository.base_branch}:{start}")
    return start


def _make_one(git: _Git, *, name: str, start: str) -> _Made:
    """Make the branch at ``start`` with no checkout and no upstream, and identify this creation and checkout. A
    branch this call made and can't identify is deleted again, while it still points where the call made it."""
    repository = git.checkout.repository
    try:
        oid, = git.lines("rev-parse", "--verify", "--end-of-options", f"{start}^{{commit}}")
        # Read before the branch is made, so a checkout whose Git folder can't be read keeps none.
        common = Path(git.lines("rev-parse", "--path-format=absolute", "--git-common-dir")[0])
        receipt = checkout_identity(common)
        # A unique creation entry survives normal commits, while a replacement branch has its own log.
        message = f"Factory created {uuid4().hex}"
        answer = git.run("update-ref", "--no-deref", "--create-reflog", "-m", message,
                         f"refs/heads/{name}", oid, "0" * len(oid))
        if answer.status != 0:
            raise WorkspaceError(answer.error)
        try:
            generation = branch_generation(common, name, creation_message=message)
        except OSError:
            git.run("update-ref", "--no-deref", "-d", f"refs/heads/{name}", oid)
            raise
        return _Made(git, oid, generation, receipt)
    except WorkspaceError as error:
        raise GitFailed([_failure(repository, str(error))]) from error
    except OSError as error:
        words = f"Cowork could not read this checkout's Git folder: {error.strerror or error}"
        raise GitFailed([_failure(repository, words)]) from error


def _remote_head(git: _Git, *, remote: str, name: str) -> str:
    """Fetch the PR's head branch alone into its remote-tracking ref, and answer that ref."""
    tracking = f"refs/remotes/{remote}/{name}"
    _fetch(git, remote=remote, refspec=f"+refs/heads/{name}:{tracking}")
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
    remote = git.remote()
    if remote is None:
        raise WorkspaceError("This checkout has no remote to fetch the PR's branch from")
    head, = git.lines("rev-parse", "--verify", "--end-of-options", _remote_head(git, remote=remote, name=name))
    return head


def _fast_forward(git: _Git, *, name: str, head: str) -> None:
    """Fix my PR: move the user's branch ``name`` along the PR to ``head``, only while it still points where it was
    read, so a commit made meanwhile stays. Raises ``WorkspaceError`` with Git's words."""
    local, = git.lines("rev-parse", "--verify", "--end-of-options", f"refs/heads/{name}")
    if git.run("merge-base", "--is-ancestor", local, head).status != 0:
        raise WorkspaceError(f"'{name}' has commits that the PR's head doesn't")
    answer = git.run("update-ref", f"refs/heads/{name}", head, local)
    if answer.status != 0:
        raise WorkspaceError(answer.error)


def _restart_point(git: _Git, branch: str, retired_tip: str | None, remote_tip: str | None) -> str:
    """Where the branch starts: at a retired branch's tip while the checkout or the remote still has it, else at the
    base branch as fetched. A remote that doesn't answer for the retired branch fails the start, since the base
    would leave that branch's commits out."""
    if retired_tip and git.run("cat-file", "-e", f"{retired_tip}^{{commit}}").status == 0:
        return retired_tip
    if remote_tip and (remote := git.remote()):
        ref = f"refs/heads/{branch}"
        if _ls_remote(git, "--heads", remote, ref).output.strip() == f"{remote_tip}\t{ref}":
            _fetch(git, remote=remote, refspec=ref)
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
    """The repositories the branch goes in, and whether they come from the Project rather than the work item: a work
    item with none takes the Project's only one (``only_repository``). Raises ``NoRepository`` when there is none to
    take or the user has several to pick from."""
    if item.repositories:
        return item.repositories, False
    with read_transaction(db_uri=db_uri) as session:
        try:
            repositories = only_repository(session=session, project_id=item.project_id)
        except WorkItemProjectNotFound as error:
            raise WorkItemNotFound from error
        except NoRepositorySelected:
            raise NoRepository("no_repository_selected") from None
        except WorkItemRepositoryError as error:
            # Creating a work item refuses such a Project too; the user fixes the repository there.
            logger.warning("A Project repository can't take a work item's branch", extra={"error": str(error)})
            raise NoRepository("no_repository") from error
        if not repositories:
            project = worktrees._project(session, project_id=item.project_id)
            raise NoRepository("no_remote_repository" if project.listed_folders() else "no_repository")
    return repositories, True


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
            checkout = _Checkout(repository=repository, source=Path(resource.local_path or "").expanduser(),
                                 base_remote=resource.remote_for_branch(repository.base_branch))
            found.append(_Checked(_unchecked(repository), checkout))
    return found


def _unchecked(repository: WorkItemRepository) -> RepositoryCheck:
    return RepositoryCheck(resource_id=repository.resource_id, repo=repository.repo, state="free")


def _check_checkout(
    *, checkout: _Checkout, item: WorkItem, name: str, environment: dict[str, str], retired: _RetiredBranch | None,
    turns: RemoteTurns,
) -> _Checked:
    """The free-name check's answer for one repository's checkout. It runs Git only, so a pool's thread can run it."""
    git = _Git(checkout=checkout, environment=environment, turns=turns)
    if item.work_kind == PR_FIX:
        # Fix my PR's branch is the PR's head, so a retired branch restarts there, not at its old tip.
        return _Checked(_check_adopt(git, name=name), checkout)
    resume_tip = remote_tip = None
    if retired is not None:
        try:
            common, = git.lines("rev-parse", "--path-format=absolute", "--git-common-dir")
            if retired.checkout_receipt == checkout_identity(Path(common)):
                resume_tip = retired.tip
                if retired.remote_identity and (remote := git.remote()):
                    url = git.run("remote", "get-url", "--", remote)
                    if url.status == 0 and hashlib.sha256(url.output.encode()).hexdigest() == retired.remote_identity:
                        remote_tip = retired.remote_tip
        except (WorkspaceError, OSError, ValueError) as error:
            return _Checked(_unchecked(checkout.repository).model_copy(update={
                "state": "unreachable", "git": str(error),
            }), None)
    return _Checked(_check_one(git, name=name, own=name == item.branch and retired is None, retired_tip=remote_tip),
                    checkout, resume_tip, remote_tip)


def _check_all(
    *, db_uri: str, item: WorkItem, repositories: list[WorkItemRepository], name: str, environment: dict[str, str],
    report: ReportPhase = no_run,
) -> list[_Checked]:
    """Each repository in work item order: its own branch, or the free-name check's answer. The checks run at once,
    one thread per checkout, up to ``CHECKOUTS_AT_ONCE``.

    A repository that holds the work item's own branch, unrecorded, answers ``own``."""
    with read_transaction(db_uri=db_uri) as session:
        retired = {
            row.resource_id: _RetiredBranch(row.branch_checkout, row.retired_tip, row.retired_remote, row.retired_remote_tip)
            for row in session.exec(
                select(FactoryWorkItemRepositoryRow).where(FactoryWorkItemRepositoryRow.work_item_id == item.id)
            ) if row.branch_retired_at
        }
    pending = [repo for repo in repositories if repo.branch_created_at is None or repo.resource_id in retired]
    answers = {
        checked.check.resource_id: checked for checked in _checkouts(db_uri=db_uri, item=item, repositories=pending)
    }
    for repository in repositories:
        if repository.resource_id not in answers:
            report(repository.resource_id, "done")
        elif answers[repository.resource_id].checkout is None:
            report(repository.resource_id, "failed")

    turns = RemoteTurns()

    def check(checkout: _Checkout) -> _Checked:
        resource_id = checkout.repository.resource_id
        report(resource_id, "checking")
        checked = _check_checkout(checkout=checkout, item=item, name=name, environment=environment,
                                  retired=retired.get(resource_id), turns=turns)
        report(resource_id, "failed" if checked.check.state in BLOCKING | {"unreachable"} else "waiting")
        return checked

    checkouts = [checked.checkout for checked in answers.values() if checked.checkout is not None]
    answers.update({
        checked.check.resource_id: checked
        for checked in by_checkout(checkouts, check, at_once=CHECKOUTS_AT_ONCE) if checked is not None
    })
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
    try:
        repositories, _ = branch_repositories(db_uri=db_uri, item=item)
    except NoRepository as refusal:
        return BranchCheck(name=name, own=own, refusal=refusal.reason, startable=False, repositories=[])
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
            branch_start(session=session, db_uri=db_uri, row=row, item=item, flow_agent=flow_agent, answer=approval)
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
    fetched first, so a fetch that fails makes nothing, and ``GitFailed`` names
    each repository whose fetch failed. One change records the
    branch and each repository made in this call, after the last one or at the
    first creation failure, so a retry makes only the ones still
    missing. A repository that already holds the branch unrecorded is recorded
    as made in this call. A failed record removes what this call made and
    answers ``GitFailed``, so a retry starts again. The start's own ask must
    propose this agent for this work item. For a hand-off, the supplied click
    is validated before Git. The branch, proposal snapshot and approval are
    then written in one transaction. A partial creation records its completed
    repositories and leaves that opening available for retry. The window reads
    the creation's run (``branch_runs.branch_run``) once its ask, repositories
    and name are accepted; a creation refused for one of them starts none.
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
        branch = branch_name_for(item=item, requested=name, prefix=prefix)
        def approve(session: Session, updated: WorkItem, complete: bool) -> None:
            row = session.get(AskRow, ask_id)
            if row is None or approval is None:
                raise AskChanged
            branch_start(session=session, db_uri=db_uri, row=row, item=updated, flow_agent=flow_agent, answer=approval,
                         recorded=True, complete=complete)

        with branch_run(work_item_id=item.id, ask_id=ask_id, repositories=repositories) as report:
            result = create_repository_branches(db_uri=db_uri, item=item, branch=branch, repositories=repositories,
                                                environment=environment, from_project=from_project,
                                                after_record=approve if approval is not None else None, report=report)
    if approval is not None and approval.by_auto:
        publish_auto_log(db_uri=db_uri, owner_user_id=owner_user_id, work_item_id=work_item_id)
    return result


def create_repository_branches(*, db_uri: str, item: WorkItem, branch: str, repositories: list[WorkItemRepository],
                               environment: dict[str, str], from_project: bool = False,
                               after_record: Callable[[Session, WorkItem, bool], None] | None = None,
                               report: ReportPhase = no_run) -> BranchResult:
    """Create or restore the selected repositories while their branch operation is locked, and ``report`` each one's
    phase as it goes."""
    checked = _check_all(db_uri=db_uri, item=item, repositories=repositories, name=branch, environment=environment,
                         report=report)
    checks = [entry.check for entry in checked]
    if any(check.state in BLOCKING for check in checks):
        raise BranchBlocked(checks)
    unreachable = [
        GitFailure(resource_id=check.resource_id, repo=check.repo, git=check.git or "")
        for check in checks if check.state == "unreachable"
    ]
    if unreachable:
        raise GitFailed(unreachable)
    created: dict[str, datetime] = {
        entry.check.resource_id: datetime.now(UTC) for entry in checked
        if entry.check.state == "own" and entry.checkout is not None
    }
    pr_fix = item.work_kind == PR_FIX
    to_make = [
        (entry.checkout, entry.check.state) for entry in checked
        if entry.check.state in (("free", "behind") if pr_fix else ("free",)) and entry.checkout is not None
    ]
    resume_tips = {e.check.resource_id: (e.resume_tip, e.remote_tip) for e in checked}
    turns = RemoteTurns()

    def fetch(checkout: _Checkout) -> str | GitFailure:
        """The ref or commit the branch starts at, or why Git couldn't bring it here."""
        resource_id = checkout.repository.resource_id
        report(resource_id, "fetching")
        git = _Git(checkout=checkout, environment=environment, turns=turns)
        try:
            # Fix my PR's branch starts at the PR's head, which its own fetch brings, not at the base.
            start = _pr_head(git, name=branch) if pr_fix else _restart_point(git, branch, *resume_tips[resource_id])
        except WorkspaceError as error:
            report(resource_id, "failed")
            return _failure(checkout.repository, str(error))
        report(resource_id, "waiting")
        return start

    fetched = by_checkout([checkout for checkout, _ in to_make], fetch, at_once=CHECKOUTS_AT_ONCE)
    if failures := [answer for answer in fetched if isinstance(answer, GitFailure)]:
        raise GitFailed(failures)
    starts = [answer for answer in fetched if isinstance(answer, str)]
    made: list[_Made] = []
    #: The checkouts this call made the branch in. Another repository on one of them has the branch too, when it fits
    #: that repository's base.
    made_in: set[str] = set()
    failure: GitFailed | None = None
    for (checkout, state), start in zip(to_make, starts, strict=True):
        resource_id = checkout.repository.resource_id
        report(resource_id, "making")
        git = _Git(checkout=checkout, environment=environment)
        try:
            if state == "behind":
                # A fast-forward only moved the user's branch along the PR, so a failed record keeps it.
                _fast_forward(git, name=branch, head=start)
            elif (place := checkout_key(location=checkout)) not in made_in or not _left_here(
                git, name=branch, remote=git.remote(),
            ):
                made.append(_make_one(git, name=branch, start=start))
                made_in.add(place)
        except (GitFailed, WorkspaceError) as error:
            failure = error if isinstance(error, GitFailed) else GitFailed([_failure(checkout.repository, str(error))])
            break
        created[resource_id] = datetime.now(UTC)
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
            first = (kept or made)[0].git.checkout.repository if made else next(
                repository for repository in repositories if repository.resource_id in created
            )
            # The run names the repositories that the refusal names. Each other one waits for the next Start.
            for resource_id in created:
                report(resource_id, "failed" if resource_id == first.resource_id else "waiting")
            failures = [_failure(first, NOT_RECORDED_KEPT if kept else NOT_RECORDED)]
            if failure is not None:
                failures += failure.failures
            order = [repository.resource_id for repository in repositories]
            raise GitFailed(sorted(failures, key=lambda entry: order.index(entry.resource_id))) from error
        for resource_id in created:
            report(resource_id, "done")
    if failure is not None:
        raise failure
    return BranchResult(branch=branch, repositories=[
        RepositoryCreated(
            resource_id=repository.resource_id, repo=repository.repo,
            state="created" if repository.resource_id in created else "own",
        )
        for repository in repositories
    ])
