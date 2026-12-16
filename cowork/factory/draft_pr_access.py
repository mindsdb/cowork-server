"""What a draft PR's push or PR lacks on GitHub, in the words its agent and the user read.

Two things can stop ``pr_create_draft`` that the agent can't fix: the Project has no usable GitHub connection for the
repository, or the connection can't write there. Both refusals name what is missing and where the user fixes it. They
are also the only refusals that let an agent push for itself, and only where each ``git push`` and gh write asks the
user first (``ASKS_BEFORE_PUSH`` and ``ask_rules_dropped``).
"""

import json
import re
import shlex
from dataclasses import dataclass
from typing import Literal, NamedTuple

import httpx
from sqlmodel import Session

from cowork.coding.integrations import DeveloperAccessRefused, DeveloperConnectionUnusable
from cowork.coding.work_discovery import DeveloperItemNotFound
from cowork.coding.workspace import WorkspaceError
from cowork.factory.ask_records import DraftPrMissing, Harness
from cowork.factory.models import ClaudeManagedSettings
from cowork.factory.otlp_observations import MANAGED_RULES_ONLY

#: The harnesses whose tabs ask the user before each ``git push`` and gh write. Desktop main writes those rules at
#: each launch: cowork's src/main/factory/ask-rules.ts for Claude Code, and codex-rules.ts with codex-shell-check.ts
#: for a Codex tab. Two things change who answers there. In a Claude Code tab, an organization's managed setting
#: ``allowManagedPermissionRulesOnly`` makes Claude Code ignore the ask rules a launch passes, so the push stays local
#: when the launch's managed settings report turns it on or came truncated (``ask_rules_dropped``). Cowork reads that
#: report from Claude Code's telemetry, so it can't see the setting in a tab that sends its telemetry to the user's own
#: exporter, and the push is freed there. In a Codex tab, the user's own switch to "Approve for me", or a model that
#: defaults to it, lets Codex's reviewer agent answer a push that nobody answers in the Inbox within 30 seconds
#: (``CODEX_PERMISSION_HOLD_SECONDS``), and under the approval policy ``never`` Codex refuses each command with no ask.
#: The Codex engine on Full access or Approve for me, and Anton, push with no ask.
ASKS_BEFORE_PUSH: frozenset[Harness] = frozenset({"claude_code", "codex_tab"})

#: GitHub's refusal of a third-party app or a token that the organization hasn't let in.
_ORGANIZATION = re.compile(r"oauth app access restrictions|saml sso|saml enforcement", re.IGNORECASE)
#: GitHub's refusal of a push that changes a workflow file, in its OAuth, token and app wordings.
_WORKFLOW = re.compile(r"refusing to allow .* to create or update workflow", re.IGNORECASE)
_SIGN_IN = re.compile(r"authentication failed|invalid username or (?:token|password)|could not read username",
                      re.IGNORECASE)
#: GitHub's sentences for a push the account or token may not make. A remote the token can't see reads as not found.
_CONTENTS = re.compile(r"permission to \S+ denied|write access to repository not granted|repository not found",
                       re.IGNORECASE)
#: The HTTP status on Git's own line, never on a ``remote:`` line, which a server hook's own output can fill.
_REFUSED_STATUS = re.compile(r"returned error: (401|403)\b")
#: Git's line for a ref the remote refused after it took the credential, as a server hook or a branch rule does.
_REMOTE_REJECTED = re.compile(r"\[remote rejected\]")
#: A 403 that a connection with every permission gets too, and so does the user's own git: a rate limit, an archived
#: repository, or a network the organization doesn't allow. Each needs a space, so no repository or branch name in the
#: text can match.
_ANY_CONNECTION = re.compile(r"rate limit|abuse detection|was archived so|ip allow list", re.IGNORECASE)
#: GitHub's message for a token that may read the repository but not its pull requests.
_PULL_REQUESTS = re.compile(r"resource not accessible by", re.IGNORECASE)
#: The longest piece of GitHub's or Git's own words that a reason quotes.
SAID_MAX_CHARS = 300
#: A remote's progress line during a push, such as ``Resolving deltas: 100% (2/2)``, which says nothing about a refusal.
_PROGRESS = re.compile(r"^[A-Za-z ]+: +\d+%")


class Lack(NamedTuple):
    """What GitHub's refusal says the connection lacks. ``said`` holds GitHub's own words when no sentence Cowork
    knows named the gap, so ``missing`` is a guess from the HTTP status alone."""

    missing: DraftPrMissing
    said: str | None = None


def _bounded(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= SAID_MAX_CHARS else f"{text[:SAID_MAX_CHARS - 1].rstrip()}…"


def _remote_words(text: str) -> str | None:
    """The first ``remote:`` line that holds words and isn't a warning, without its prefix, else the first warning, or
    None when the remote printed none. GitHub warns of a large file on the line before it refuses a larger one."""
    found: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("remote:"):
            words = stripped.removeprefix("remote:").strip(" -*")
            if any(char.isalnum() for char in words) and not _PROGRESS.match(words):
                found.append(words)
    chosen = next((words for words in found if not words.casefold().startswith("warning")), found[0] if found else None)
    return _bounded(chosen) if chosen is not None else None


def git_summary(*, text: str) -> str:
    """One line of a failed push for the user: the remote's first words, else Git's refused ref or its error, else the
    first line, at most ``SAID_MAX_CHARS`` long. The agent's refusal keeps the whole text."""
    if (said := _remote_words(text)) is not None:
        return said
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    chosen = next((line.removeprefix("! ") for line in lines if line.startswith("! [")), None)
    chosen = chosen or next(
        (line.partition(": ")[2] for line in lines if line.startswith(("fatal: ", "error: "))), None,
    )
    return _bounded(chosen or (lines[0] if lines else text))


def push_missing(*, error: WorkspaceError) -> Lack | None:
    """What GitHub's refusal of a push says the connection lacks, or None when the failure isn't about access."""
    if isinstance(error, DeveloperConnectionUnusable):
        return Lack(missing="sign_in")
    text = str(error)
    if _ANY_CONNECTION.search(text):
        return None
    if _REMOTE_REJECTED.search(text):
        # The remote took the credential and then refused a ref. Only a workflow file names something the connection
        # lacks there: whatever else a server hook prints, even an HTTP error of its own, is not about this access.
        return Lack(missing="workflow") if _WORKFLOW.search(text) else None
    if _ORGANIZATION.search(text):
        return Lack(missing="organization")
    if _WORKFLOW.search(text):
        return Lack(missing="workflow")
    status = _REFUSED_STATUS.search("\n".join(line for line in text.splitlines()
                                              if not line.strip().startswith("remote:")))
    if _SIGN_IN.search(text) or (status is not None and status[1] == "401"):
        return Lack(missing="sign_in")
    if _CONTENTS.search(text):
        return Lack(missing="contents")
    if status is not None:
        # A 403 in words Cowork doesn't know, such as an organization's ban on classic tokens: Contents is the likely
        # gap, and GitHub's own sentence goes beside it.
        return Lack(missing="contents", said=_remote_words(text))
    return None


def pr_missing(*, error: WorkspaceError) -> Lack | None:
    """What GitHub's refusal of the branch's PR read or of the new PR says the connection lacks. The push landed
    before either call, so the repository exists and a not-found answer is a missing permission."""
    if isinstance(error, DeveloperConnectionUnusable):
        return Lack(missing="sign_in")
    if isinstance(error, DeveloperItemNotFound):
        return Lack(missing="pull_requests")
    if not isinstance(error, DeveloperAccessRefused):
        return None
    if error.response.status_code == 401:
        return Lack(missing="sign_in")
    reason = github_message(response=error.response)
    if _ANY_CONNECTION.search(reason):
        return None
    if _ORGANIZATION.search(reason):
        return Lack(missing="organization")
    if _PULL_REQUESTS.search(reason):
        return Lack(missing="pull_requests")
    return Lack(missing="pull_requests", said=_bounded(reason) if reason else None)


def github_message(*, response: httpx.Response) -> str:
    """GitHub's own ``message`` in a refusal's body, or "" when the body holds none."""
    try:
        body = json.loads(response.content)
    except ValueError:
        return ""
    message = body.get("message") if isinstance(body, dict) else None
    return message if isinstance(message, str) else ""


def missing_reason(*, missing: DraftPrMissing, repo: str, pushed: bool = False, said: str | None = None) -> str:
    """What is missing and where the user fixes it, in a few sentences that stand alone. ``pushed`` says that Cowork's
    push landed before GitHub refused, and ``said`` quotes GitHub when the class is a guess."""
    owner = repo.split("/")[0]
    if missing == "connection":
        reason = (f"{repo} has no GitHub connection in this project, so Cowork can't push to it. The user can pick one"
                  " in Project settings.")
    elif missing == "sign_in" and pushed:
        reason = (f"The push landed, but GitHub then stopped accepting this project's GitHub connection for {repo}, so"
                  " no PR opened. The user can reconnect GitHub in Connect Apps and Data.")
    elif missing == "sign_in":
        reason = (f"GitHub no longer accepts this project's GitHub connection for {repo}. The user can reconnect GitHub"
                  " in Connect Apps and Data.")
    elif missing == "contents":
        reason = (f"This project's GitHub connection can't push to {repo}. Its account needs write access to the"
                  " repository, and its token needs Contents: Read and write, or the repo scope on a classic token.")
    elif missing == "workflow":
        reason = (f"This project's GitHub connection can't push a change to a GitHub Actions workflow file in {repo}."
                  " Its token needs Workflows: Read and write, or the workflow scope on a classic token. A connection"
                  " made with GitHub's sign-in in the browser can't get that permission, so the user can connect GitHub"
                  " with a personal access token that has it.")
    elif missing == "pull_requests":
        reason = (f"The push landed, but this project's GitHub connection can't open a PR on {repo}. Its token needs"
                  " Pull requests: Read and write, or the repo scope on a classic token.")
    elif pushed:
        reason = (f"The push landed, but the {owner} organization on GitHub hasn't let this project's GitHub connection"
                  f" open a PR. An owner of {owner} can approve Cowork's GitHub app under Third-party access, or the"
                  " user can authorize the token for the organization's single sign-on.")
    else:
        reason = (f"The {owner} organization on GitHub hasn't let this project's GitHub connection in. An owner of"
                  f" {owner} can approve Cowork's GitHub app under Third-party access, or the user can authorize the"
                  " token for the organization's single sign-on.")
    return f'{reason} GitHub said: "{said}"' if said else reason


def connection_twice_reason(*, repo: str) -> str:
    return (f"{repo} is in this project more than once, with different GitHub hosts or accounts, so Cowork can't tell"
            " which one to push with. The user can keep one in Project settings.")


def connection_gone_reason(*, repo: str) -> str:
    return (f"The GitHub connection this project uses for {repo} is no longer in Connect Apps and Data, so Cowork can't"
            " push to it. The user can pick another one in Project settings.")


def connection_host_reason(*, repo: str, connection_host: str, repository_host: str) -> str:
    return (f"This project's GitHub connection for {repo} signs in to {connection_host}, not {repository_host}, so"
            f" Cowork can't push to it. The user can pick a connection for {repository_host} in Project settings.")


def reconnect_reason(*, repo: str) -> str:
    return (f"This project's GitHub connection for {repo} needs a reconnect, so Cowork can't push to it. The user can"
            " reconnect GitHub in Connect Apps and Data.")


def not_github_reason(*, repo: str, host: str, provider: Literal["gitlab", "bitbucket", "git"]) -> str:
    """Why Cowork opens no draft PR on ``host``. ``provider`` is the one ``repository_identity`` names: only a host it
    doesn't know (``git``) may be a GitHub Enterprise Server."""
    if provider != "git":
        return f"{repo} is on {host}, and Cowork opens draft PRs only on GitHub."
    return (f"{repo} is on {host}, and none of the user's GitHub connections signs in there. Cowork opens draft PRs"
            f" only on GitHub, so if {host} is a GitHub Enterprise Server, the user can connect GitHub for it in Connect"
            " Apps and Data.")


def ask_rules_dropped(*, session: Session, session_id: str, launch_seq: int | None) -> bool:
    """Whether this Claude Code launch's managed settings report turns on ``allowManagedPermissionRulesOnly``, under
    which Claude Code ignores the ask rules Cowork passes, or came truncated, so Cowork can't tell. A launch with no
    report, such as one whose telemetry goes to the user's own exporter, reads as False."""
    if launch_seq is None:
        return False
    row = session.get(ClaudeManagedSettings, (session_id, launch_seq))
    return row is not None and (row.settings_truncated or row.settings.get(MANAGED_RULES_ONLY) is True)


@dataclass(frozen=True)
class OwnGit:
    """Where an access refusal lets the agent push with the user's own git and gh, and what it would publish."""

    harness: Harness
    #: False when this Claude Code launch's managed settings drop Cowork's ask rules (``ask_rules_dropped``).
    asks_hold: bool
    repo: str
    #: The repository's web origin, such as ``https://github.com``.
    origin: str
    head: str
    base: str
    title: str
    #: The ``Depends-On:`` lines Cowork writes after the body, as the call's card showed them; "" for none.
    body_tail: str
    #: Whether the work item holds other repositories, which a public PR may not name when they are private.
    shares_item: bool
    #: The numbers of the branch's open PRs in the repository that Cowork's records know, which a push updates.
    prs: tuple[int, ...] = ()


def _code(text: str) -> str:
    """``text`` as a Markdown code span, whose fence is one backtick longer than any run of them in ``text``, as a PR
    title may hold."""
    run = max((len(found) for found in re.findall(r"`+", text)), default=0)
    fence = "`" * (run + 1)
    return f"{fence} {text} {fence}" if run else f"`{text}`"


def _pr_command(*, own: OwnGit) -> str:
    host = own.origin.removeprefix("https://")
    repo = own.repo if host == "github.com" else f"{host}/{own.repo}"
    return (f"gh pr create --draft --repo {shlex.quote(repo)} --base {shlex.quote(own.base)} --head"
            f" {shlex.quote(own.head)} --title {shlex.quote(own.title)} --body-file <file>")


def own_git_line(*, own: OwnGit, pushed: bool) -> str:
    """Whether the agent may push with the user's own git and gh instead, and the exact commands. A yes covers this
    repository and branch until the Project's connection can push: a deny, an unanswered ask and every other refusal
    carry no such line. When Cowork's records know the branch's open PR, the line names it and only the push, and
    nothing after a push that landed."""
    prs = " and ".join(f"{own.repo}#{number}" for number in own.prs)
    if not pushed:
        keep = "Keep the commits local and tell the user what is missing."
    elif prs:
        keep = f"Tell the user what is missing, and that the push landed on {prs}."
    else:
        keep = "Tell the user what is missing, and that the branch is pushed with no PR."
    if own.harness not in ASKS_BEFORE_PUSH:
        return f"Don't push with git or gh: here neither would ask the user first. {keep}"
    if not own.asks_hold:
        return ("Don't push with git or gh: the organization's managed Claude Code settings stop Cowork from asking"
                f" the user before each push. {keep} Say that those settings are why.")
    if pushed and prs:
        return (f"Tell the user what is missing. Cowork's push of {own.head} landed on {prs}, so nothing more needs to"
                " run.")
    tail = [line for line in own.body_tail.splitlines() if line]
    pr_step = (f"write the PR's body to a file outside your worktree and run {_code(_pr_command(own=own))}, with"
               " `<file>` that file's path. Use the title and body you gave pr_create_draft")
    if tail:
        lines = ", ".join(_code(line) for line in tail)
        pr_step += f" and end the body with a blank line and {lines}, each on a line of its own"
    pr_step += (". Show the user that body in your reply, since the command's ask shows only the file's name.")
    refspec = shlex.quote(f"{own.head}:refs/heads/{own.head}")
    push = (f"You may push with the user's own git: {_code(f'git push <remote> {refspec}')}, where `<remote>` is your"
            f" worktree's remote whose URL is {own.origin}/{own.repo}.")
    if pushed:
        steps = (f"Cowork's push of {own.head} landed. If the branch already has an open PR, that PR has the push, and"
                 f" you run nothing. If it has none yet, you may open it with the user's own gh: {pr_step}")
    elif prs:
        steps = f"{push} The push updates {prs}, so run no gh command."
    else:
        steps = (f"{push} If the branch already has an open PR, the push updates it, and you run no gh command. If it"
                 f" has none yet, {pr_step}")
    # Only a new PR's title and body could name another repository, and only one the user's gh opens stays off the
    # work item.
    private = (" A public repository's PR may not name a private repository of the work item."
               if own.shares_item and not prs else "")
    unseen = ("" if prs else " Cowork shows a PR opened with the user's own gh on the work item only once the project's"
              " GitHub connection works, so give the user its URL.")
    sandbox = (" Request escalated permissions for each command, since your sandbox has no network."
               if own.harness == "codex_tab" else "")
    stop = "stop and tell the user" if pushed else "keep the commits local and tell the user"
    return (f"Tell the user what is missing. {steps}{private}{sandbox} Run each command as a plain command. Each"
            f" command asks the user first or is refused: if the user denies it, or it is refused with no ask, {stop}."
            f" This holds for {own.repo} and {own.head} only, until the project's GitHub connection can push, so call"
            f" pr_create_draft first for each later push.{unseen}")
