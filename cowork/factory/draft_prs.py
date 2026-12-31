"""``pr_create_draft``: push a work item's branch and open its draft PR, only on the user's Allow once in Cowork's window.

One call shows one ask, or two in a Claude Code tab when the call adds Depends-On lines that the hook's ask came
without, or when the branch's open PR changed since the hook read it. In a Claude Code tab, the tab's ask rule
raises the draft PR ask first, through the PermissionRequest hook (``cowork.factory.claude_permission_asks``), and
the call reuses it: it acts on a window answer that ask already holds, or takes the ask over and waits for one.
Every other caller, such as a Build on Codex · MindsHub, whose engine approves Cowork's tools with no prompt, gets
the call's own ask. An answer at a tab's own prompt only lets the call reach the tool, so it never pushes.
"""

from __future__ import annotations

import asyncio
import html
import logging
import re
import time
import unicodedata
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import closing
from dataclasses import dataclass, replace
from functools import partial
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Literal, NamedTuple
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError, field_validator
from sqlmodel import Session, col, select

from cowork.capability_tokens import SessionScope
from cowork.coding.delivery import LfsRefused, ProjectDeliveryService
from cowork.coding.integrations import (
    DeveloperAccessRefused, DeveloperIntegrationService, github_base_url, github_host, github_origin_matches,
)
from cowork.coding.git_transport import is_local_git_source
from cowork.coding.project_models import CodeProject, RepositoryResource, remote_host, repository_identity
from cowork.coding.redaction import MAX_SANITIZED_STRING_CHARS, sanitize
from cowork.coding.workspace import GitRunner, WorkspaceError
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.ask_answers import ReachesPeopleAnswer, WindowAnswer, prepare_opening
from cowork.factory.ask_broker import AskHold, HoldLost, call_cancel_reason, finish_in_transaction, get_ask_broker
from cowork.factory.ask_records import (
    Ask, DraftPr, DraftPrFailure, DraftPrMissing, DraftPrTestResult, Grant, draft_pr_of,
)
from cowork.factory.branch_worktrees import branch_leases
from cowork.factory.claude_hook_decisions import HookAnswer, PermissionDecision
from cowork.factory.connector_reads import (
    FactoryConnectorRefusal, GitHubConnectionMissing, ProjectGitHubScope, ProjectRepository, project_github_repository,
)
from cowork.factory.contract import COWORK_MCP_SERVER, DRAFT_PR_TOOL, EngineWithdrawal
from cowork.factory.dialect import json_seq
from cowork.factory.draft_pr_access import (
    Lack, OwnGit, ask_rules_dropped, connection_gone_reason, connection_host_reason, connection_twice_reason,
    git_summary, missing_reason, not_github_reason, own_git_line, pr_missing, push_missing,
    reconnect_reason,
)
from cowork.factory.launch_frame import builds_a_part
from cowork.factory.mcp_questions import QuestionRequest
from cowork.factory.models import AskRow
from cowork.factory.notifier import notifier_for
from cowork.factory.pr_fix_start import pr_source
from cowork.factory.pr_provider import (
    FactoryPRProvider, PRSnapshot, PullRequestAccessRefused, PullRequestRefused,
)
from cowork.factory.pr_records import PRCaller, apply_pr_observations
from cowork.factory.project_connections import connector_read_scope
from cowork.factory.work_item_contracts import (
    PR_FIX, WRITERS, FlowAgent, PullRequestRef, WorkItem, WorkItemRepository,
)
from cowork.factory.work_items import WorkItemNotFound, get_agent_work_item
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock

logger = logging.getLogger(__name__)

#: The name a Claude Code tab gives the tool, which its PermissionRequest hook and ask rule carry.
DRAFT_PR_HOOK_TOOL = f"mcp__{COWORK_MCP_SERVER}__{DRAFT_PR_TOOL}"
#: The agents that write the work item's branch push it: Build, Debug for a Debug work item, and Review for its fixes.
#: A draft PR ask's ``agent`` (``ask_records.DraftPrAgent``) names the same three, which a test checks.
#: Mirrored as DRAFT_PR_AGENTS in cowork's src/shared/factory-contract.ts.
DRAFT_PR_AGENTS: frozenset[FlowAgent] = WRITERS
#: The window's two answers to a draft PR ask. Only Allow once pushes.
DraftPrDecision = Literal["allow_once", "deny"]
#: Why the call withdraws a tab's hook ask for its draft: the agent's retry raised a newer one, which answers the
#: call, or the call opens its own ask with the Depends-On lines that the hook's card lacked. The card names it.
_SUPERSEDED: EngineWithdrawal = "Superseded by a newer request"
#: What the window shows when the call ended before any ask could hold its answer.
_CALL_ENDED = "The agent's call ended before Cowork could push, so Cowork pushed nothing."
#: What the window shows when the call failed after the Allow once in a way Cowork didn't plan for.
_UNEXPECTED = "Cowork hit an unexpected error after the Allow once and couldn't confirm the push or the PR."
#: How long before the harness's tool timeout the call's ask closes unanswered. A late Allow once then still has this
#: long to push, read the branch's PRs and open the draft PR before the harness gives up on the call.
PUSH_ALLOWANCE_SECONDS = 30
#: GitHub's limit on a PR's title.
DRAFT_PR_TITLE_MAX_CHARS = 256
#: ``owner/name#number``, with at most ten digits, so the number always parses.
_PR_REF = re.compile(r"([A-Za-z0-9_-]+/[A-Za-z0-9_.-]+)#([1-9][0-9]{0,9})")
#: A ``Depends-On:`` line, which only Cowork writes, from ``merge_after``.
_DEPENDS_ON = re.compile(r"^\s*Depends-On\s*:", re.IGNORECASE | re.MULTILINE)
#: What GitHub's Markdown hides: an HTML comment or tag, and the backslash before an escaped punctuation mark.
_HIDDEN_MARKUP = re.compile(r"<!--.*?-->|</?[A-Za-z][^<>]*>", re.DOTALL)
_ESCAPE = re.compile(r"\\([!-/:-@\[-`{-~])")
#: A Markdown inline link, which GitHub shows as its text alone.
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
#: The default-ignorable characters outside the format category (``Cf``), which GitHub draws as nothing: the
#: combining grapheme joiner, the Hangul fillers, the Khmer inherent vowels and the variation selectors.
_IGNORABLE = re.compile("[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180f\u3164\ufe00-\ufe0f\uffa0\U000e0100-\U000e01ef]")
#: Markdown's emphasis, strikethrough and code-span marks, which GitHub hides around a word or inside one.
_MARKS = re.compile(r"[*_`~]")


class DraftPrRefusal(Exception):
    """A refusal code, with any detail after it, that the agent reads as the tool's result. ``shown`` is what the
    window shows on the answered ask when the refusal follows an Allow once: whole sentences for the user, which stand
    alone and never speak to the agent."""

    def __init__(self, text: str, *, shown: str) -> None:
        super().__init__(text)
        self.shown = shown

    def failure(self) -> DraftPrFailure:
        """What the answered ask records when this refusal follows its Allow once."""
        return DraftPrFailure(reason=self.shown)


class DraftPrNoAsk(DraftPrRefusal):
    """A refusal that no answer could change, such as a repository on a host that isn't GitHub. A Claude Code or Codex
    tab's PermissionRequest hook answers it with a deny in place of a card (``check_draft_hook``)."""


class DraftPrAccessRefusal(DraftPrNoAsk):
    """The Project has no usable GitHub connection for the repository, or GitHub refused the one it has. The text says
    what is missing, and whether the agent may push with the user's own git and gh instead."""

    def __init__(self, *, code: str, missing: DraftPrMissing, reason: str, own: OwnGit, pushed: bool = False) -> None:
        self.missing = missing
        super().__init__(f"{code}: {reason} {own_git_line(own=own, pushed=pushed)}", shown=reason)

    def failure(self) -> DraftPrFailure:
        return DraftPrFailure(missing=self.missing, reason=self.shown)


_TEST_RESULT_SHAPE = (
    "test_result needs status passed, not_run or failed. For failed, include a positive integer failed_count."
    " Otherwise omit failed_count"
)


class DraftPrInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    repo: str = Field(min_length=1, description="One of the work item's repositories, as owner/name.")
    head: str = Field(min_length=1, description="The work item's branch.")
    base: str = Field(min_length=1, description="The repository's base branch, as work_item_get lists it.")
    title: str = Field(
        min_length=1, max_length=DRAFT_PR_TITLE_MAX_CHARS,
        description=f"The PR's title, at most {DRAFT_PR_TITLE_MAX_CHARS} characters, as GitHub allows.",
    )
    body: str = Field(
        max_length=MAX_SANITIZED_STRING_CHARS,
        description=(
            "The PR's description, in full. A public repository's PR may not name a private repository of the"
            " work item. Leave out Depends-On lines: Cowork writes them from merge_after."
        ),
    )
    merge_after: list[str] = Field(
        default_factory=list,
        description="The work item's PRs that must merge before this one, in order, as owner/name#number.",
    )
    test_result: DraftPrTestResult | None = Field(
        default=None,
        description=f"Report the tests on this repository's proposed changes. {_TEST_RESULT_SHAPE}.",
    )

    @field_validator("title")
    @classmethod
    def _title_shows(cls, title: str) -> str:
        if not title.strip():
            raise ValueError("the title is blank")
        return title

    def draft(self, *, agent: FlowAgent, published_body_tail: str = "", open_pr: int | None = None) -> DraftPr:
        """The draft PR this call asks for. A ``DraftPr`` takes only ``DRAFT_PR_AGENTS``, so another agent raises
        ``ValidationError``."""
        return DraftPr(repo=self.repo, head=self.head, base=self.base, title=self.title, body=self.body,
                       merge_after=self.merge_after, agent=agent, test_result=self.test_result,
                       published_body_tail=published_body_tail, open_pr=open_pr)


#: A field name an agent may give in place of one of ``DraftPrInput``'s, and the field it means.
_FIELD_MEANT = {
    "branch": "head", "head_branch": "head", "base_branch": "base", "target": "base", "description": "body",
    "repository": "repo", "depends_on": "merge_after",
}
#: A field name the refusal repeats. Any other name is the caller's text, which the refusal leaves out.
_FIELD_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}")


def input_refusal(*, error: ValidationError) -> str:
    """``invalid_argument`` for arguments ``DraftPrInput`` refuses, naming each wrong or missing field and the fields
    the tool takes, so the agent can fix its call without asking anyone. A value check's hint, such as a blank title,
    is Cowork's own text; a field name the refusal repeats is a short identifier, never the caller's other text."""
    problems: list[str] = []
    for detail in error.errors():
        field = detail["loc"][0] if detail["loc"] else None
        if field == "test_result":
            # A union validation error can quote the caller's own status. Show the accepted shape instead.
            problems.append(_TEST_RESULT_SHAPE)
        elif detail["type"] == "extra_forbidden":
            if isinstance(field, str) and _FIELD_NAME.fullmatch(field):
                meant = _FIELD_MEANT.get(field.lower())
                problems.append(f"no field {field}" + (f" (use {meant})" if meant else ""))
            else:
                problems.append("an unknown field")
        elif detail["type"] == "missing":
            problems.append(f"{field} is missing")
        elif field is None:
            problems.append("its arguments must be one object")
        elif detail["type"] == "value_error":
            problems.append(f"{field}: {detail['ctx']['error']}")
        else:
            problems.append(f"{field}: {detail['msg']}")
    fields = [name + ("" if info.is_required() else " (optional)") for name, info in DraftPrInput.model_fields.items()]
    takes = ", ".join(fields[:-1]) + f" and {fields[-1]}"
    return f"invalid_argument: {'; '.join(dict.fromkeys(problems))}. {DRAFT_PR_TOOL} takes {takes}."


class DraftPrResult(BaseModel):
    repo: str
    number: int
    url: str
    state: Literal["draft", "open"]
    #: Where the PR falls in the merge order: one past the PRs in ``merge_after``.
    merge_order: int
    #: True when the branch already had this PR open: the call pushed the branch and returned the PR, and the PR's
    #: title and body stay as they were, whatever the call's title and body said.
    existing: bool = False
    #: The same fact in words, for the agent to tell the user; left off when the call opened the PR.
    note: str | None = Field(default=None, exclude_if=lambda value: value is None)


class PrRef(NamedTuple):
    """One of the work item's PRs, as ``merge_after`` names it."""

    repo: str
    number: int


def hook_draft_pr(*, fields: dict[str, JsonValue], agent: FlowAgent, open_pr: int | None) -> DraftPr | None:
    """The draft PR a Claude Code tab's call asks for, read from its PermissionRequest's tool input as the tool reads
    its arguments; None when the tool would refuse the input as it stands. ``open_pr`` is the branch's open PR, as
    ``check_draft_hook`` read it."""
    try:
        return DraftPrInput.model_validate(fields).draft(agent=agent, open_pr=open_pr)
    except ValidationError:
        return None


def ask_summary(*, draft: DraftPr) -> str:
    """The ask's question in English, which cowork's English ``asks.draftPr`` questions repeat word for word."""
    if draft.open_pr is not None:
        return f"Push to {draft.repo}#{draft.open_pr}?"
    return f"Open a draft PR on {draft.repo}?"


class DraftPrHookCheck(NamedTuple):
    """The hook's decision, or the exact revision a window answer could cover and the open PR it would push to."""

    refused: HookAnswer | None = None
    revision: str | None = None
    open_pr: int | None = None


def check_draft_hook(*, session_id: str, scope: SessionScope, fields: dict[str, JsonValue]) -> DraftPrHookCheck:
    """Run before a tab asks for permission. No Git or GitHub read runs in the shared hook queue or writer."""
    def deny(message: str) -> DraftPrHookCheck:
        return DraftPrHookCheck(refused=HookAnswer.of(PermissionDecision(behavior="deny", message=message)))

    if scope.flow_agent == "sub_session":
        return deny("wrong_agent")
    if scope.work_item_id is None or scope.flow_agent not in DRAFT_PR_AGENTS:
        return DraftPrHookCheck()
    try:
        args = DraftPrInput.model_validate(fields)
    except ValidationError as error:
        return deny(input_refusal(error=error))
    try:
        item = get_agent_work_item(
            db_uri=scope.db_uri, owner_user_id=scope.user_id, project_id=scope.project_id,
            work_item_id=scope.work_item_id, session_id=session_id, coordinator=False,
        )
        place = _place(session_id=session_id, scope=scope, item=item, args=args)
        revision = _tip(folder=place.folder, head=args.head)
        with closing(DeveloperIntegrationService(LOCAL_SCOPE)) as integrations:
            provider = FactoryPRProvider(project=place.project, integrations=integrations)
            if len(item.repositories) > 1:
                publication = _publication(item=item, place=place, args=args, provider=provider,
                                           own=provider.visibility(repo=place.binding))
                publication.check_history(place=place, revision=revision, integrations=integrations)
            open_pr = _open_pr(provider=provider, item=item, place=place, head=args.head)
        return DraftPrHookCheck(revision=revision, open_pr=open_pr)
    except DraftPrRefusal as refusal:
        return deny(str(refusal))
    except Exception:
        # Never include Git output, credentials or commit text in the log or the hook answer.
        logger.error("Couldn't check a draft PR call before its ask", extra={"session_id": session_id})
        return deny(_SCAN_FAILED)


def hook_decision(*, answer: ReachesPeopleAnswer) -> HookAnswer:
    """The PermissionRequest hook's answer for a draft PR ask: Allow once lets the call reach the tool, which then
    reads the same answer, and Deny names ``ask_denied`` to the agent."""
    if answer.decision == "allow_once":
        return HookAnswer.of(PermissionDecision(behavior="allow"))
    return HookAnswer.of(PermissionDecision(behavior="deny", message="ask_denied"))


def _decision(*, value: str | None) -> DraftPrDecision | None:
    """The window's decision on a draft PR ask, or None when there is none yet. ``validate_answer`` takes only Allow
    once or Deny on that ask, and any other value reads as Deny, so only Allow once can push."""
    if value is None:
        return None
    return "allow_once" if value == "allow_once" else "deny"


class DraftPrHold(AskHold):
    """The call's own wait: the window's decision, or None when the ask closed without one."""

    def __init__(self) -> None:
        self.answer: Future[DraftPrDecision | None] = Future()

    def deliver(self, *, answer: WindowAnswer) -> None:
        if self.answer.done() or not isinstance(answer, ReachesPeopleAnswer):
            raise HoldLost
        self.answer.set_result(_decision(value=answer.decision))

    def release(self) -> None:
        if not self.answer.done():
            self.answer.set_result(None)


class _Place(NamedTuple):
    """Where a call's push goes, as the checks of Cowork's own records find it."""

    repository: WorkItemRepository
    #: The work item's PRs that ``merge_after`` names, spelled as the work item lists them.
    merge_after: list[PrRef]
    project: CodeProject
    binding: ProjectRepository
    #: The name of the GitHub connection the repository's binding uses.
    connection: str
    #: The worktree on the branch that the calling session holds.
    folder: str
    #: False when this Claude Code launch's managed settings drop Cowork's ask rules (``ask_rules_dropped``).
    asks_hold: bool


@dataclass(frozen=True)
class _Target:
    """What the checks found for one call, before any ask opens."""

    item: WorkItem
    args: DraftPrInput
    place: _Place
    #: What the card shows and the allow publishes, with its ``published_body_tail``.
    draft: DraftPr
    #: The branch's tip in the worktree when the call arrived, which the allow pushes; None when it has no commit.
    revision: str | None


@dataclass(frozen=True)
class _Other:
    """Another repository that the title, the body or a Depends-On line may name: its binding in the Project, when
    it has one, and its visibility as GitHub reads it."""

    binding: ProjectRepository | None
    visibility: Literal["public", "private", "unknown"]


@dataclass(frozen=True)
class _Wait:
    ask_id: str
    hold: DraftPrHold | None
    expires_at: datetime
    #: The window's decision that the reused ask already held, when the call need not wait.
    decided: DraftPrDecision | None = None


class _Held(NamedTuple):
    """The ask a waiting call holds, and whether a Codex engine's call holds it, which decides the reason a cancel of
    the call withdraws that ask with (``ask_broker.call_cancel_reason``)."""

    ask_id: str
    engine: bool


def _names(text: str, repo: str) -> bool:
    """Whether ``text`` names ``repo`` (``owner/name``) as itself or inside its URL, in any case. A name that only
    starts another one, such as ``owner/name-server``, doesn't count; ``owner/name.git``, ``owner/name.wiki`` and
    ``owner/name.wiki.git`` do."""
    pattern = rf"(?<![\w.-]){re.escape(repo)}(?![\w-])(?!\.(?!(?:git|wiki(?:\.git)?)(?![\w.-]))[\w])"
    return re.search(pattern, text, re.IGNORECASE) is not None


def _shown(*, text: str) -> str:
    """``text`` as a reader of the PR on GitHub sees it: HTML comments and tags and Markdown's escaping backslashes
    dropped, HTML entities decoded, compatibility forms such as a fullwidth slash folded (NFKC), invisible format
    characters such as a zero-width space dropped, and an encoded slash (``%2F``) decoded. ``_plain`` drops
    Markdown's own marks too."""
    text = html.unescape(_ESCAPE.sub(r"\1", _HIDDEN_MARKUP.sub("", text)))
    text = "".join(char for char in unicodedata.normalize("NFKC", text) if unicodedata.category(char) != "Cf")
    return re.sub("%2f", "/", text, flags=re.IGNORECASE)


def _plain(*, text: str) -> str:
    """``_shown``'s text with each Markdown link reduced to its text, the default-ignorable characters dropped, and
    Markdown's emphasis, strikethrough and code-span marks dropped. A repository's name can hold ``_``, so this
    reading is matched against the name with its ``_`` dropped too. The check keeps ``_shown``'s reading beside it:
    there a ``*`` still keeps the word before it from joining the owner's name, as in ``x*acme/beta``."""
    return _MARKS.sub("", _IGNORABLE.sub("", _LINK.sub(r"\1", _shown(text=text))))


@dataclass(frozen=True)
class _Readings:
    """Text read as written, as GitHub shows it, and as plain text."""

    #: As written and as GitHub shows them (``_shown``).
    exact: tuple[str, ...]
    #: As plain text (``_plain``).
    plain: tuple[str, ...]

    @classmethod
    def of(cls, *, title: str, body: str) -> _Readings:
        return cls.texts(title, body)

    @classmethod
    def texts(cls, *values: str) -> _Readings:
        return cls(exact=(*values, *(_shown(text=value) for value in values)),
                   plain=tuple(_plain(text=value) for value in values))

    def name(self, *, repo: str) -> bool:
        """Whether any reading names ``repo``. The plain reading only adds matches, and it also matches a name that
        differs from ``repo`` only by a ``_``, such as ``owner/be_ta`` for ``owner/beta``."""
        bare = _MARKS.sub("", repo)
        return any(_names(text, repo) for text in self.exact) or any(_names(text, bare) for text in self.plain)


def _published_body_tail(*, body: str, depends_on: list[str]) -> str:
    """A ``Depends-On:`` line per PR URL, after a blank line when the caller's body isn't empty. The PR's body is the
    caller's body, as written, followed by this tail."""
    lines = "\n".join(f"Depends-On: {url}" for url in depends_on)
    if not lines:
        return ""
    return f"\n\n{lines}" if body else lines


def _requested(*, draft: DraftPr) -> DraftPr:
    """What the agent asked for: the draft without what Cowork adds, the tail that a tab's hook can't know and the
    branch's open PR, which can change between the hook and the call."""
    return draft.model_copy(update={"published_body_tail": "", "open_pr": None})


def _own_git(*, scope: SessionScope, item: WorkItem, args: DraftPrInput, origin: str, asks_hold: bool,
             body_tail: str = "", known_prs: bool = True) -> OwnGit:
    """The own-git line's facts. ``known_prs`` is False when GitHub's list of the branch's PRs just showed no open one,
    so the PRs Cowork's records hold no longer count."""
    prs = _branch_prs(item=item, repo=args.repo) if known_prs else ()
    return OwnGit(harness=scope.harness, asks_hold=asks_hold, repo=args.repo, origin=origin, head=args.head,
                  base=args.base, title=args.title, body_tail=body_tail, shares_item=len(item.repositories) > 1,
                  prs=prs)


class _Remote(NamedTuple):
    """The Project's remote of one repository: the provider ``repository_identity`` names, and the host."""

    provider: Literal["github", "gitlab", "bitbucket", "git"]
    host: str


def _remote(*, resource: RepositoryResource | None, home: ProjectRepository | None) -> _Remote | None:
    """``resource``'s remote, with its host as GitHub's API would serve it when ``home``, its GitHub repository, names
    one, which reads ssh.github.com on port 443 as github.com. None for a repository with no remote or no host."""
    source = resource.source_url if resource is not None else None
    if not source or is_local_git_source(source):
        return None
    provider, _ = repository_identity(source)
    host = (urlsplit(home.origin).hostname if home is not None else None) or remote_host(source_url=source)
    return _Remote(provider=provider, host=host.casefold()) if host else None


def _github_hosts(*, integrations: DeveloperIntegrationService) -> set[str]:
    """The hosts of the user's own GitHub connections in Connect Apps and Data, as the vault on disk saves them."""
    hosts: set[str] = set()
    for summary in integrations.connections.list():
        if summary.engine != "github":
            continue
        fields = integrations.connections.runtime_fields("github", summary.name)
        if fields is not None and (host := github_host(fields=fields)) is not None:
            hosts.add(host)
    return hosts


def _place(*, session_id: str, scope: SessionScope, item: WorkItem, args: DraftPrInput) -> _Place:
    """The checks that read only Cowork's own records and the saved connections in the vault: the caller, the
    arguments, the calling session's worktree, the repository's host and binding, and the saved state and host of the
    binding's connection. The call runs them before its ask opens and again after the allow. A tab's hook runs
    these checks before reading the repository or the outgoing history."""
    with read_transaction(db_uri=scope.db_uri) as db:
        part_agent = builds_a_part(session=db, session_id=session_id, item=item)
        leases = branch_leases(session=db, session_id=session_id)
        dropped = scope.harness == "claude_code" and ask_rules_dropped(
            session=db, session_id=session_id, launch_seq=scope.launch_seq,
        )
    if part_agent:
        # A part's work reaches the PR through Build's merge of the parts.
        raise DraftPrRefusal("wrong_agent", shown=(
            "This agent builds a part of the work item, whose work reaches the PR through Build, so Cowork pushed"
            " nothing."
        ))
    repository = next((row for row in item.repositories if row.repo.casefold() == args.repo.casefold()), None)
    if repository is None:
        raise DraftPrRefusal("unknown_repository", shown=(
            f"The agent asked for {args.repo}, which isn't one of the work item's repositories, so Cowork pushed"
            " nothing."
        ))
    if args.repo != repository.repo:
        # The card shows the repository as the work item lists it, the name work_item_get gives the agent.
        raise DraftPrRefusal(f"invalid_argument: repo is {repository.repo}", shown=(
            f"The agent spelled {repository.repo} as {args.repo}, so Cowork pushed nothing."
        ))
    if not item.branch or args.head != item.branch:
        raise DraftPrRefusal(
            f"invalid_argument: head must be the work item's branch, {item.branch or 'not made yet'}",
            shown=f"The agent asked to push {args.head}, which isn't the work item's branch, so Cowork pushed nothing.",
        )
    if args.base != repository.base_branch:
        raise DraftPrRefusal(
            f"invalid_argument: base must be {repository.repo}'s base branch, {repository.base_branch}",
            shown=(f"The agent asked for a PR into {args.base}, but {repository.repo}'s base branch is"
                   f" {repository.base_branch}, so Cowork pushed nothing."),
        )
    # Each of the work item's PRs, keyed without case, with its name as the work item lists it.
    linked = {PrRef(repo=pr.repo.casefold(), number=pr.number): pr.repo for pr in item.prs}
    merge_after: list[PrRef] = []
    for entry in args.merge_after:
        parsed = _PR_REF.fullmatch(entry)
        key = PrRef(repo=parsed[1].casefold(), number=int(parsed[2])) if parsed is not None else None
        if key is None or key not in linked or key.repo == repository.repo.casefold():
            raise DraftPrRefusal(
                f"invalid_argument: merge_after names {entry!r}, which isn't another of the work item's PRs",
                shown=(f"The agent's merge order named {entry}, which isn't another of the work item's PRs, so Cowork"
                       " pushed nothing."),
            )
        ref = PrRef(repo=linked[key], number=key.number)
        if entry != f"{ref.repo}#{ref.number}":
            raise DraftPrRefusal(
                f"invalid_argument: merge_after names {entry!r}; write it as {ref.repo}#{ref.number}",
                shown=(f"The agent's merge order spelled {ref.repo}#{ref.number} as {entry}, so Cowork pushed"
                       " nothing."),
            )
        if ref in merge_after:
            raise DraftPrRefusal(f"invalid_argument: merge_after names {entry!r} twice", shown=(
                f"The agent's merge order named {entry} twice, so Cowork pushed nothing."
            ))
        merge_after.append(ref)
    if _DEPENDS_ON.search(args.title) or _DEPENDS_ON.search(args.body):
        raise DraftPrRefusal(
            "invalid_argument: leave Depends-On lines out; Cowork writes them from merge_after",
            shown="The agent's title or body held a Depends-On line, which only Cowork writes, so Cowork pushed nothing.",
        )
    # The worktree comes before the connection: only the session that holds the branch may read that it can push
    # with the user's own git, and only there did desktop main write a Codex tab's rules that ask before each push.
    folder = next((
        entry.folder.path for entry in leases
        if entry.folder.resource_id == repository.resource_id and entry.tree.branch == args.head
        and entry.tree.holder_session_id == session_id and entry.folder.removed_at is None
        and entry.folder.owner_user_id == scope.user_id
    ), None)
    if folder is None:
        raise DraftPrRefusal(f"invalid_argument: you hold no worktree of {repository.repo} on {args.head}", shown=(
            f"This agent no longer holds {args.head} in {repository.repo}, so Cowork pushed nothing."
        ))
    try:
        project, _ = connector_read_scope(db_uri=scope.db_uri, project_id=scope.project_id)
    except ValueError:
        raise DraftPrRefusal("out_of_scope", shown=(
            "Cowork couldn't read this project's settings, so it pushed nothing."
        )) from None
    github = ProjectGitHubScope(project=project)
    resource = next((row for row in project.resources
                     if isinstance(row, RepositoryResource) and row.id == repository.resource_id), None)
    home = project_github_repository(row=resource) if resource is not None else None
    remote = _remote(resource=resource, home=home)
    own = partial(_own_git, scope=scope, item=item, args=args, asks_hold=not dropped)
    with closing(DeveloperIntegrationService(LOCAL_SCOPE)) as integrations:
        if remote is not None and remote.provider != "github" and remote.host != "github.com" and (
            remote.provider != "git" or remote.host not in _github_hosts(integrations=integrations)
        ):
            # No GitHub account of the user's can serve GitLab, Bitbucket or a self-hosted Gitea, and gh can't open
            # their PRs.
            reason = not_github_reason(repo=repository.repo, host=remote.host, provider=remote.provider)
            raise DraftPrNoAsk(f"out_of_scope: {reason} Keep the commits local and tell the user; don't push them with"
                               " git or gh.", shown=reason)
        try:
            binding, connection = github.binding(repo=repository.repo)
        except GitHubConnectionMissing as error:
            reason = (connection_twice_reason(repo=repository.repo) if error.twice else
                      missing_reason(missing="connection", repo=repository.repo))
            raise DraftPrAccessRefusal(code=str(error).partition(":")[0], missing="connection", reason=reason,
                                       own=own(origin=home.origin if home is not None else "https://github.com"),
                                       ) from None
        except FactoryConnectorRefusal as error:
            raise DraftPrRefusal(str(error), shown=(
                f"This project holds no GitHub repository {repository.repo} that Cowork can push to, so it pushed"
                " nothing."
            )) from None
        fields = integrations.connections.runtime_fields("github", connection)
    if fields is None:
        raise DraftPrAccessRefusal(code="connection_missing", missing="connection",
                                   reason=connection_gone_reason(repo=repository.repo), own=own(origin=binding.origin))
    if fields.get("status") == "needs_reconnect":
        raise DraftPrAccessRefusal(code="no_write_access", missing="sign_in",
                                   reason=reconnect_reason(repo=repository.repo), own=own(origin=binding.origin))
    if not github_origin_matches(fields=fields, origin=binding.origin):
        reason = connection_host_reason(repo=repository.repo,
                                        connection_host=github_base_url(fields=fields).removeprefix("https://"),
                                        repository_host=binding.origin.removeprefix("https://"))
        raise DraftPrAccessRefusal(code="connection_missing", missing="connection", reason=reason,
                                   own=own(origin=binding.origin))
    return _Place(repository=repository, merge_after=merge_after, project=project, binding=binding,
                  connection=connection, folder=folder, asks_hold=not dropped)


_SCAN_FAILED = (
    "invalid_argument: Cowork could not check all outgoing commit messages."
    " Check the connection and refresh the local checkout before retrying."
)


@dataclass(frozen=True)
class _Publication:
    """Names a public push must keep private, and the public PRs it can link."""

    private: tuple[str, ...]
    depends_on: list[str]

    def check_message(self, oid: str, message: str) -> None:
        readings = _Readings.texts(message)
        if any(readings.name(repo=name) for name in self.private):
            raise DraftPrNoAsk(
                f"invalid_argument: the message of commit {oid[:12]} names a private repository",
                shown=f"Commit {oid[:12]} named a private repository in its message, so Cowork pushed nothing.",
            )

    def check_history(self, *, place: _Place, revision: str | None, integrations: DeveloperIntegrationService) -> None:
        if not self.private or revision is None:
            return
        try:
            credentials = integrations.git_push_credentials(
                place.project, f"{place.binding.origin}/{place.binding.repo}", place.connection,
            )
            ProjectDeliveryService(git=GitRunner()).check_outgoing_messages(
                workspace_path=place.folder, revision=revision, remote_url=credentials.remote_url,
                environment=credentials.environment, check_message=self.check_message,
            )
        except DraftPrNoAsk:
            raise
        except Exception:
            raise DraftPrNoAsk(
                _SCAN_FAILED, shown="Cowork couldn't check all outgoing commit messages, so it pushed nothing.",
            ) from None


def _publication(*, item: WorkItem, place: _Place, args: DraftPrInput, provider: FactoryPRProvider,
                 own: str) -> _Publication:
    """Unless the destination is known to be private, only names known to be public may be published."""
    if own == "private":
        return _Publication(private=(), depends_on=[])
    github = ProjectGitHubScope(project=place.project)
    names = {row.repo.casefold(): row.repo for row in item.repositories
             if row.repo.casefold() != place.repository.repo.casefold()}
    for ref in place.merge_after:
        names.setdefault(ref.repo.casefold(), ref.repo)
    others = {key: _other(github=github, provider=provider, repo=name) for key, name in names.items()}
    private = tuple(name for key, name in names.items() if others[key].visibility != "public")
    if private:
        readings = _Readings.of(title=args.title, body=args.body)
        branch = _Readings.texts(args.head)
        for name in private:
            if readings.name(repo=name):
                raise DraftPrNoAsk(
                    f"invalid_argument: a public PR's title and body can't name the private repository {name}",
                    shown=(f"The PR's title or body named {name}, a private repository that a public PR may"
                           " not name, so Cowork pushed nothing."),
                )
            if branch.name(repo=name):
                raise DraftPrNoAsk(
                    "invalid_argument: the branch name contains a private repository's name",
                    shown="The branch name included a private repository's name, so Cowork pushed nothing.",
                )
    depends_on: list[str] = []
    if own == "public":
        for ref in place.merge_after:
            other = others[ref.repo.casefold()]
            if other.binding is not None and other.visibility == "public":
                depends_on.append(f"{other.binding.origin}/{other.binding.repo}/pull/{ref.number}")
    return _Publication(private=private, depends_on=depends_on)


def _check(*, session_id: str, scope: SessionScope, item: WorkItem, args: DraftPrInput) -> _Target:
    """Refuse a call the tool can't carry out, before it opens or reuses any ask."""
    place = _place(session_id=session_id, scope=scope, item=item, args=args)
    repository, project, binding = place.repository, place.project, place.binding
    with closing(DeveloperIntegrationService(LOCAL_SCOPE)) as integrations:
        provider = FactoryPRProvider(project=project, integrations=integrations)
        access = provider.access(repo=binding)
        if access.signed_out:
            # GitHub no longer takes the connection, so every visibility read below would fail too, and the push must.
            raise DraftPrAccessRefusal(
                code="no_write_access", missing="sign_in",
                reason=missing_reason(missing="sign_in", repo=repository.repo),
                own=_own_git(scope=scope, item=item, args=args, origin=binding.origin, asks_hold=place.asks_hold),
            )
        publication = _publication(item=item, place=place, args=args, provider=provider, own=access.visibility)
        # A connection that can't push gets its refusal below, so nothing asks which PR a push would update.
        open_pr = (None if access.push is False else
                   _open_pr(provider=provider, item=item, place=place, head=args.head))
    tail = _published_body_tail(body=args.body, depends_on=publication.depends_on)
    draft = args.draft(agent=scope.flow_agent, published_body_tail=tail, open_pr=open_pr)
    if access.push is False:
        # GitHub's read says the connection's account can't push, so no ask opens on the Codex harnesses. A Claude
        # Code tab's hook opened its card before the call, and ``create`` records this refusal on the allowed card. An
        # unknown answer goes on to the ask, and a fine-grained token's own grants still show only at the push.
        raise DraftPrAccessRefusal(
            code="no_write_access", missing="contents", reason=missing_reason(missing="contents", repo=repository.repo),
            own=_own_git(scope=scope, item=item, args=args, origin=binding.origin, asks_hold=place.asks_hold,
                         body_tail=draft.published_body_tail),
        )
    shown = prepare_opening(ask=_ask(ask_id="check", session_id=session_id, scope=scope, draft=draft, expires_at=None))
    if "inbox" not in shown.answerable_in:
        raise DraftPrRefusal(
            "invalid_argument: Cowork can't show the title and body in full. Leave credential-shaped name: value or"
            " name=value text out of them.",
            shown=("Cowork couldn't show the PR's title and body in full, since they hold text shaped like a"
                   " credential, so it pushed nothing."),
        )
    try:
        revision = _tip(folder=place.folder, head=args.head)
    except WorkspaceError as error:
        # Such as a worktree folder that is no longer on disk. A refusal, unlike a crash, lets ``create`` spend a
        # tab's window allow on this call, so a retry asks again.
        raise DraftPrRefusal(
            f"invalid_argument: your worktree of {repository.repo} on {args.head} can't be read: {_detail(error)}",
            shown=(f"Cowork couldn't read the agent's worktree of {repository.repo} on {args.head}, so it pushed"
                   " nothing."),
        ) from None
    if publication.private:
        with closing(DeveloperIntegrationService(LOCAL_SCOPE)) as integrations:
            publication.check_history(place=place, revision=revision, integrations=integrations)
    return _Target(item=item, args=args, place=place, draft=draft, revision=revision)


def _tip(*, folder: str, head: str) -> str | None:
    """The commit ``head`` names in the worktree, or None when the branch has no commit there."""
    found = GitRunner().run(Path(folder), "rev-parse", "--verify", "--quiet", f"refs/heads/{head}^{{commit}}",
                            check=False)
    if found.returncode != 0:
        return None
    return found.stdout.strip() or None


def _other(*, github: ProjectGitHubScope, provider: FactoryPRProvider, repo: str) -> _Other:
    try:
        binding, _ = github.binding(repo=repo)
    except FactoryConnectorRefusal:
        return _Other(binding=None, visibility="unknown")
    return _Other(binding=binding, visibility=provider.visibility(repo=binding))


def _ask(*, ask_id: str, session_id: str, scope: SessionScope, draft: DraftPr, expires_at: datetime | None) -> Ask:
    # The grant names the tool as a Claude Code tab's hook does, so the call's own ask has the hook ask's shape on
    # every harness.
    return Ask(
        ask_id=ask_id, kind="reaches_people", session_id=session_id, work_item_id=scope.work_item_id,
        harness=scope.harness, summary=ask_summary(draft=draft),
        grant=Grant(type="mcp_tool", tool_name=DRAFT_PR_HOOK_TOOL), draft_pr=draft, answerable_in=["inbox", "tab"],
        expires_at=expires_at, expiry_effect="no_answer" if expires_at is not None else None,
    )


class DraftPrCalls:
    """The broker's writer lock orders a call's admission, the window's answer and a cancel."""

    def __init__(self, *, db_uri: str) -> None:
        self.db_uri = db_uri
        self.broker = get_ask_broker(db_uri=db_uri)
        #: The ask each waiting call holds, by its request's identity.
        self._live: dict[str, _Held] = {}
        #: The calls whose checks run before any ask opens, by their request's identity: True once a cancel reached
        #: the call, which then opens no ask however long its checks take.
        self._checking: dict[str, bool] = {}
        # A cancel can reach the listener before its call does.
        self._cancelled: OrderedDict[str, float] = OrderedDict()

    def cancel(self, *, call_id: str, disconnected: bool) -> None:
        """The MCP client's cancel of the call, or the bridge's exit when ``disconnected``."""
        with writer_lock(db_uri=self.db_uri):
            held = self._live.get(call_id)
            if held is not None:
                self.broker.withdraw(ask_id=held.ask_id,
                                     reason=call_cancel_reason(engine=held.engine, disconnected=disconnected))
                return
            if call_id in self._checking:
                self._checking[call_id] = True
                return
            now = time.monotonic()
            while self._cancelled and (len(self._cancelled) >= 1024 or next(iter(self._cancelled.values())) <= now):
                self._cancelled.popitem(last=False)
            self._cancelled[call_id] = now + 30
            self._cancelled.move_to_end(call_id)

    def _begin(self, *, call_id: str) -> None:
        """Note a call whose checks start, cancelled already when its cancel reached the listener first."""
        with writer_lock(db_uri=self.db_uri):
            cancelled_until = self._cancelled.pop(call_id, None)
            self._checking[call_id] = cancelled_until is not None and cancelled_until > time.monotonic()

    def _end(self, *, call_id: str) -> None:
        with writer_lock(db_uri=self.db_uri):
            self._checking.pop(call_id, None)

    def _hook_asks(self, *, db: Session, session_id: str, scope: SessionScope, draft: DraftPr) -> list[AskRow]:
        """The open draft PR asks that this tab's hook raised in the call's launch for the same draft, the newest
        first. A hook's ask holds what the agent asked for, so it matches the call's draft without the call's
        ``published_body_tail``."""
        rows = db.exec(select(AskRow).where(
            AskRow.session_id == session_id, AskRow.user_id == scope.user_id, AskRow.project_id == scope.project_id,
            AskRow.work_item_id == scope.work_item_id, AskRow.state == "open", AskRow.source == "hook",
            AskRow.kind == "reaches_people", json_seq(col(AskRow.hook_match)["launch"]) == scope.launch_seq,
        ).order_by(col(AskRow.opened_seq).desc())).all()
        requested = _requested(draft=draft)
        return [row for row in rows
                if (stored := draft_pr_of(row=row)) is not None and _requested(draft=stored) == requested]

    def _close_answered_hook_asks(self, *, session_id: str, scope: SessionScope, args: DraftPrInput,
                                  failure: DraftPrFailure) -> None:
        """Close as answered each of the tab's open hook asks for a failed call's draft that holds a window answer.
        That answer was this call's, so a later call with the same arguments asks again. An Allow once among them
        keeps ``failure`` in the same write, since it didn't end with a PR on the work item."""
        requested = args.draft(agent=scope.flow_agent)
        with writer_lock(db_uri=self.db_uri):
            with write_transaction(db_uri=self.db_uri) as db:
                spent: list[str] = []
                for row in self._hook_asks(db=db, session_id=session_id, scope=scope, draft=requested):
                    if row.sent_at is not None:
                        if _decision(value=row.decision) == "allow_once" and (stored := draft_pr_of(row=row)):
                            row.draft_pr = stored.model_copy(update={"failure": failure}).model_dump(mode="json")
                        finish_in_transaction(session=db, row=row, state="answered", source="window", at=row.sent_at)
                        spent.append(row.ask_id)
            if spent:
                self.broker.release_closed(ask_ids=spent)
        if spent:
            notifier_for(db_uri=self.db_uri).publish()

    def _admit(self, *, session_id: str, scope: SessionScope, request: QuestionRequest, draft: DraftPr,
               call_id: str, revision: str | None) -> _Wait:
        with writer_lock(db_uri=self.db_uri):
            if self._checking.pop(call_id, False):
                raise DraftPrRefusal("no_answer", shown=_CALL_ENDED)
            now = datetime.now(UTC)
            # Counted as ask_user counts its wait, less the push allowance.
            expires_at = request.deadline(now=now, scope=scope) - timedelta(seconds=PUSH_ALLOWANCE_SECONDS)
            if expires_at <= now:
                raise DraftPrRefusal("no_answer", shown=_CALL_ENDED)
            hold = DraftPrHold()
            with write_transaction(db_uri=self.db_uri) as db:
                rows = self._hook_asks(db=db, session_id=session_id, scope=scope, draft=draft)
                row = rows[0] if rows else None
                closed: list[str] = []
                for older in rows[1:]:
                    # The agent asked again after an earlier hook let go, and the newest ask answers the call.
                    finish_in_transaction(session=db, row=older, state="withdrawn", source="sidecar",
                                          reason=_SUPERSEDED)
                    closed.append(older.ask_id)
                decided: DraftPrDecision | None = None
                stored = draft_pr_of(row=row) if row is not None else None
                changed = row is not None and (
                    draft.published_body_tail != "" or row.hook_match.get("draft_revision") != revision
                    or stored is None or stored.open_pr != draft.open_pr
                )
                if row is not None and row.sent_at is not None:
                    # The window answered the hook's ask, whose hook may or may not have carried it.
                    decided = _decision(value=row.decision)
                    finish_in_transaction(session=db, row=row, state="answered", source="window", at=row.sent_at)
                    closed.append(row.ask_id)
                    if decided == "allow_once" and changed:
                        # The allow covers only the checked tip, and the links and the open PR the card showed.
                        row, decided = None, None
                elif row is not None and changed:
                    # A late click on the old card must not answer the changed call.
                    finish_in_transaction(session=db, row=row, state="withdrawn", source="sidecar", reason=_SUPERSEDED)
                    closed.append(row.ask_id)
                    row = None
                elif row is not None:
                    # Only the tab's own prompt let the call through. The ask, which shows what the call publishes,
                    # becomes the call's own and waits for the window, and the tab's hooks no longer settle it.
                    row.source = "mcp"
                    row.hook_match = None
                    row.draft_pr = draft.model_dump(mode="json")
                    row.answerable_in = ["inbox", "tab"]
                    row.expires_at = expires_at
                    row.expiry_effect = "no_answer"
                    db.add(row)
                ask_id = row.ask_id if row is not None else None
            if closed:
                self.broker.release_closed(ask_ids=closed)
                notifier_for(db_uri=self.db_uri).publish()
            if ask_id is not None and decided is not None:
                return _Wait(ask_id=ask_id, hold=None, expires_at=expires_at, decided=decided)
            if ask_id is not None:
                self.broker.replace_hold(ask_id=ask_id, hold=hold)
                notifier_for(db_uri=self.db_uri).publish_state_change()
            else:
                ask_id = f"mcp-draft-pr-{call_id.removeprefix('mcp-question-')}"
                admitted = self.broker.open(
                    ask=_ask(ask_id=ask_id, session_id=session_id, scope=scope, draft=draft, expires_at=expires_at),
                    user_id=scope.user_id, project_id=scope.project_id, source="mcp", launch_seq=scope.launch_seq,
                    hold=hold, tool_name=DRAFT_PR_HOOK_TOOL,
                )
                if admitted is None:
                    raise DraftPrRefusal("unknown_session", shown=(
                        "The agent's session ended before Cowork could ask, so Cowork pushed nothing."
                    ))
            self._live[call_id] = _Held(ask_id=ask_id, engine=scope.harness == "codex_engine")
            return _Wait(ask_id=ask_id, hold=hold, expires_at=expires_at)

    async def _answer(self, *, wait: _Wait, call_id: str) -> DraftPrDecision | None:
        if wait.hold is None:
            return wait.decided
        result = asyncio.wrap_future(wait.hold.answer)
        remaining = max(0.0, (wait.expires_at - datetime.now(UTC)).total_seconds())
        try:
            try:
                decision = await asyncio.wait_for(asyncio.shield(result), timeout=remaining)
            except TimeoutError:
                # The writer lock picks the winner when the window reserved an answer just as the timer fired.
                await asyncio.to_thread(self.broker.settle_deadlines, ask_ids=[wait.ask_id], now=wait.expires_at)
                decision = await result
            if decision is None:
                return None
            # A cancel, a relaunch or the agent's end can withdraw the ask after the answer reached this wait and
            # before the record keeps it. The call stays live until the record keeps the answer, so the harness's
            # cancel still finds the ask to withdraw, and the call acts only on the answer the record keeps.
            kept = await asyncio.to_thread(self.broker.confirm, ask_id=wait.ask_id)
            if kept.state != "answered" or kept.decision != decision:
                return None
            return decision
        finally:
            held = self._live.get(call_id)
            if held is not None and held.ask_id == wait.ask_id:
                self._live.pop(call_id, None)

    async def create(self, *, session_id: str, scope: SessionScope, request: QuestionRequest, item: WorkItem,
                     args: DraftPrInput) -> DraftPrResult:
        call_id = request.ask_id(scope=scope, session_id=session_id)
        try:
            await asyncio.to_thread(self._begin, call_id=call_id)
            target = await asyncio.to_thread(_check, session_id=session_id, scope=scope, item=item, args=args)
            wait = await asyncio.to_thread(
                self._admit, session_id=session_id, scope=scope, request=request, draft=target.draft, call_id=call_id,
                revision=target.revision,
            )
        except DraftPrRefusal as refusal:
            await self._close_hook_asks(session_id=session_id, scope=scope, args=args, failure=refusal.failure())
            raise
        except Exception:
            # Such as a saved connection the vault can't open. A Claude Code tab's window may have allowed the hook's
            # card before this call, and that Allow once must not stay open for a retry to push on.
            await self._close_hook_asks(session_id=session_id, scope=scope, args=args,
                                        failure=DraftPrFailure(reason=_UNEXPECTED))
            raise
        finally:
            await asyncio.to_thread(self._end, call_id=call_id)
        decision = await self._answer(wait=wait, call_id=call_id)
        if decision is None:
            raise DraftPrRefusal("no_answer", shown="Nobody answered the ask in time, so Cowork pushed nothing.")
        if decision != "allow_once":
            raise DraftPrRefusal("ask_denied", shown="The ask was denied, so Cowork pushed nothing.")
        try:
            return await asyncio.to_thread(_push_and_open, session_id=session_id, scope=scope, target=target)
        except DraftPrRefusal as refusal:
            await self._keep_failure(ask_id=wait.ask_id, failure=refusal.failure())
            raise
        except Exception:
            # Such as a full disk under the push or a failed write that links the PR. What happened on GitHub is
            # unknown, so the words claim neither a push nor a PR.
            await self._keep_failure(ask_id=wait.ask_id, failure=DraftPrFailure(reason=_UNEXPECTED))
            raise

    async def _close_hook_asks(self, *, session_id: str, scope: SessionScope, args: DraftPrInput,
                               failure: DraftPrFailure) -> None:
        """Close the tab's answered hook asks for a call that failed before its own ask. A write that fails is logged,
        so the agent still reads the refusal or the error that called it."""
        try:
            await asyncio.to_thread(
                self._close_answered_hook_asks, session_id=session_id, scope=scope, args=args, failure=failure,
            )
        except Exception:
            logger.exception("Couldn't close a refused draft PR call's answered asks", extra={"session_id": session_id})

    async def _keep_failure(self, *, ask_id: str, failure: DraftPrFailure) -> None:
        """Record ``failure``. A write that fails is logged, so the agent still reads the refusal that called it."""
        try:
            await asyncio.to_thread(self._record_failure, ask_id=ask_id, failure=failure)
        except Exception:
            logger.exception("Couldn't record why a draft PR's Allow once ended with no PR on the work item",
                             extra={"ask_id": ask_id})

    def _record_failure(self, *, ask_id: str, failure: DraftPrFailure) -> None:
        """Keep on the answered ask why its Allow once didn't end with a PR on the work item, so the window says so
        too."""
        with write_transaction(db_uri=self.db_uri) as db:
            row = db.get(AskRow, ask_id)
            draft = draft_pr_of(row=row) if row is not None else None
            if row is None or draft is None:
                return
            row.draft_pr = draft.model_copy(update={"failure": failure}).model_dump(mode="json")
            db.add(row)
        notifier_for(db_uri=self.db_uri).publish_state_change()


def _fixed_pr(*, item: WorkItem) -> PrRef | None:
    """The user's PR that a Fix my PR item fixes, as its source names it; None for any other work item."""
    source = pr_source(item.sources) if item.work_kind == PR_FIX else None
    parsed = _PR_REF.fullmatch(source.ref) if source is not None else None
    return PrRef(repo=parsed[1], number=int(parsed[2])) if parsed is not None else None


def _own_prs(*, item: WorkItem, repo: str) -> set[int]:
    """The numbers of the work item's own PRs in ``repo``: the PRs it links, and a Fix my PR item's PR."""
    own = {pr.number for pr in item.prs if pr.repo.casefold() == repo.casefold()}
    fixed = _fixed_pr(item=item)
    if fixed is not None and fixed.repo.casefold() == repo.casefold():
        own.add(fixed.number)
    return own


def _branch_prs(*, item: WorkItem, repo: str) -> tuple[int, ...]:
    """The numbers of the branch's open PRs in ``repo`` that Cowork's records know, which a push of the branch
    updates: the work item's open and draft PRs on its branch, and a Fix my PR item's PR unless the work item records
    it merged or closed."""
    key = repo.casefold()
    mine = [pr for pr in item.prs if pr.repo.casefold() == key]
    found = {pr.number for pr in mine if pr.branch == item.branch and pr.state in ("draft", "open")}
    fixed = _fixed_pr(item=item)
    if fixed is not None and fixed.repo.casefold() == key and not any(
        pr.number == fixed.number and pr.state in ("merged", "closed") for pr in mine
    ):
        found.add(fixed.number)
    return tuple(sorted(found))


def _branch_pr(*, provider: FactoryPRProvider, item: WorkItem, place: _Place, head: str) -> PRSnapshot | None:
    """The oldest open or draft PR on the branch that the call returns: one of the work item's own PRs whatever its
    age, or another opened since the branch was made. A closed PR stays closed, and an open one from before the
    branch belongs to an earlier branch of the same name."""
    own = _own_prs(item=item, repo=place.repository.repo)
    created_after = place.repository.branch_created_at
    found = sorted(
        (pr for pr in provider.list_branch(repo=place.binding, branch=head, state="open")
         if pr.number in own or created_after is None or pr.opened_at >= created_after),
        key=lambda pr: (pr.opened_at, pr.number),
    )
    return found[0] if found else None


def _open_pr(*, provider: FactoryPRProvider, item: WorkItem, place: _Place, head: str) -> int | None:
    """The number of the PR an allowed push would update, for the ask to name. None when the branch has no open PR or
    GitHub's answer can't be read: the ask then shows the title and the body, which is everything the allow could
    publish, and the push reads the branch's PRs again."""
    try:
        pr = _branch_pr(provider=provider, item=item, place=place, head=head)
    except FactoryConnectorRefusal as refusal:
        logger.warning("Couldn't read the branch's open PR before a draft PR ask: %s", refusal)
        return None
    return pr.number if pr is not None else None


def _recheck(*, session_id: str, scope: SessionScope, target: _Target) -> _Target:
    """The checks of Cowork's own records again, after the allow, on the work item and the Project as they stand now.
    The push then goes where the checks before the ask sent it, or nowhere."""
    try:
        item = get_agent_work_item(
            db_uri=scope.db_uri, owner_user_id=scope.user_id, project_id=scope.project_id, work_item_id=target.item.id,
            session_id=session_id, coordinator=False,
        )
    except WorkItemNotFound:
        raise DraftPrRefusal("not_your_work_item", shown=(
            "The work item no longer lists this agent, so Cowork pushed nothing."
        )) from None
    place = _place(session_id=session_id, scope=scope, item=item, args=target.args)
    if (place.binding, place.connection) != (target.place.binding, target.place.connection):
        raise DraftPrRefusal(
            f"connection_ambiguous: {target.draft.repo}'s GitHub connection changed while the ask was open",
            shown=(f"This project's GitHub connection for {target.draft.repo} changed while the ask was open, so"
                   " Cowork pushed nothing."),
        )
    if place.folder != target.place.folder:
        raise DraftPrRefusal(
            f"invalid_argument: your worktree of {target.draft.repo} on {target.draft.head} changed while the ask was"
            " open",
            shown=(f"The agent's worktree of {target.draft.repo} on {target.draft.head} changed while the ask was"
                   " open, so Cowork pushed nothing."),
        )
    return replace(target, item=item, place=place)


def _push_and_open(*, session_id: str, scope: SessionScope, target: _Target) -> DraftPrResult:
    """Push the commit the call found on ``head`` with the repository's own connection, then return its open PR, whose
    title and body stay as they were, or open a draft one whose body is the card's body followed by its
    ``published_body_tail``. The PR joins the work item in the same write that records it, under the calling session
    when the item doesn't link it yet. A Fix my PR item's own PR that can't join it, such as one another work item
    records, still comes back."""
    target = _recheck(session_id=session_id, scope=scope, target=target)
    draft, place = target.draft, target.place
    binding, project = place.binding, place.project
    try:
        revision = _tip(folder=place.folder, head=draft.head)
    except WorkspaceError as error:
        raise DraftPrRefusal(f"push_failed: {_detail(error)}", shown=(
            f"Cowork couldn't read {draft.head} in the agent's worktree, so it pushed nothing."
        )) from None
    if revision != target.revision:
        # The allow covered the branch as the call found it.
        raise DraftPrRefusal(f"push_failed: {draft.head} moved while the ask was open", shown=(
            f"{draft.head} got new commits while the ask was open, so Cowork pushed nothing."
        ))
    if revision is None:
        raise DraftPrRefusal(f"push_failed: {draft.head} has no commit in your worktree", shown=(
            f"{draft.head} has no commit in the agent's worktree, so Cowork pushed nothing."
        ))
    with closing(DeveloperIntegrationService(LOCAL_SCOPE)) as integrations:
        provider = FactoryPRProvider(project=project, integrations=integrations)
        publication = _publication(item=target.item, place=place, args=target.args, provider=provider,
                                   own=provider.visibility(repo=binding))
        if _published_body_tail(body=draft.body, depends_on=publication.depends_on) != draft.published_body_tail:
            raise DraftPrRefusal(
                "push_failed: the public PR dependencies changed while the ask was open",
                shown="The PR links changed while the ask was open, so Cowork pushed nothing.",
            )
        try:
            credentials = integrations.git_push_credentials(
                project, f"{binding.origin}/{binding.repo}", place.connection,
            )
            ProjectDeliveryService(git=GitRunner()).push_commit(
                place.folder, revision, draft.head, credentials.remote_url, credentials.environment,
                check_message=publication.check_message if publication.private else None,
            )
        except LfsRefused:
            # Code mode's text tells the user to push the branch, and this refusal lets no agent push it.
            raise DraftPrRefusal(
                f"push_failed: {draft.repo} uses Git LFS, which Cowork can't push. Keep the commits local and tell the"
                " user; don't push it yourself.",
                shown=f"{draft.repo} uses Git LFS, which Cowork can't push, so it pushed nothing.",
            ) from None
        except WorkspaceError as error:
            if (lack := push_missing(error=error)) is not None:
                raise _no_write_access(lack=lack, scope=scope, target=target, pushed=False) from None
            detail = _detail(error)
            raise DraftPrRefusal(f"push_failed: {detail}", shown=(
                f"The push of {draft.head} to {draft.repo} failed, so no PR opened."
                f' Git said: "{git_summary(text=detail)}"'
            )) from None
        # Only the branch's PR list and create calls after this successful push can establish the settings warning.
        integrations.record_draft_pr_refusals = True
        # Whether GitHub was opening the PR when it failed, as opposed to listing the branch's PRs.
        opening = False
        try:
            pr = _branch_pr(provider=provider, item=target.item, place=place, head=draft.head)
            existing = pr is not None
            if pr is None and draft.open_pr is not None:
                # The card named the open PR and showed no title or body, so its allow can't publish them.
                raise DraftPrRefusal(
                    f"pr_closed: the push of {draft.head} landed, but {draft.repo}#{draft.open_pr} closed while the ask"
                    " was open, so no PR is open. Call the tool again to ask for a new draft PR",
                    shown=(f"The push landed, but {draft.repo}#{draft.open_pr} closed while the ask was open, so no PR"
                           " is open."),
                )
            if pr is None:
                opening = True
                try:
                    pr = provider.open_draft(
                        repo=binding, head=draft.head, base=draft.base, title=draft.title,
                        body=draft.body + draft.published_body_tail,
                    )
                except PullRequestRefused as refused:
                    # GitHub refuses a second open PR on the same head and base, so a call that lost the race to
                    # open the branch's PR returns the one the other call opened.
                    opening = False
                    pr = _branch_pr(provider=provider, item=target.item, place=place, head=draft.head)
                    if pr is None:
                        detail = _detail(refused)
                        raise DraftPrRefusal(f"pr_refused: {detail}", shown=(
                            "The push landed, but GitHub refused the draft PR."
                            f' GitHub said: "{git_summary(text=detail)}"'
                        )) from None
                    existing = True
        except PullRequestAccessRefused as error:
            raise _pr_step_refusal(error=error.refused, scope=scope, target=target, opening=opening) from None
        except FactoryConnectorRefusal as error:
            code = str(error)
            failed = ("GitHub didn't answer" if code == "provider_unavailable" else
                      "Cowork couldn't use GitHub's answer to")
            raise DraftPrRefusal(
                f"{code}: the push of {draft.head} landed, but {failed} the request for the draft PR, so the PR may be"
                " open" if opening else
                f"{code}: the push of {draft.head} landed, but {failed} the read of the branch's PRs, so no PR opened",
                shown=(f"The push landed, but Cowork couldn't read GitHub's answer to the new draft PR on {draft.repo},"
                       " so the PR may be open there." if opening else
                       f"The push landed, but Cowork couldn't read {draft.repo}'s PRs on GitHub, so it opened none."),
            ) from None
        except WorkspaceError as error:
            raise _pr_step_refusal(error=error, scope=scope, target=target, opening=opening) from None
    state = pr.state
    if state == "closed" or state == "merged":
        # GitHub lists and opens only open PRs here, so the call never links or returns another.
        raise DraftPrRefusal(f"provider_unavailable: GitHub answered with {pr.repo}#{pr.number}, which is {state}",
                             shown=(f"The push landed, but GitHub answered with {pr.repo}#{pr.number}, which is"
                                    f" {state}, so no PR opened."))
    link = _link(session_id=session_id, scope=scope, item=target.item, pr=pr, merge_after=draft.merge_after)
    fixed = _fixed_pr(item=target.item)
    if link is None and fixed is not None and (fixed.repo.casefold(), fixed.number) == (pr.repo.casefold(), pr.number):
        # Fix my PR takes a PR the Project's connection opened, such as an earlier work item's Build PR, which that
        # work item may still record. The push landed on the PR, which is the one the call was for.
        return DraftPrResult(
            repo=pr.repo, number=pr.number, url=f"{pr.origin}/{pr.repo}/pull/{pr.number}", state=state,
            merge_order=len(draft.merge_after) + 1, existing=True,
            note=f"{_existing_note(pr=pr)}; it stays linked to the work item that recorded it",
        )
    if link is None:
        raise DraftPrRefusal(
            f"pr_unlinked: the push landed and {pr.repo}#{pr.number} is open, but Cowork couldn't link it to the work"
            " item",
            shown=(f"The push landed and {pr.repo}#{pr.number} is open on GitHub, but Cowork couldn't link it to this"
                   " work item. Another work item may already list it."),
        )
    return DraftPrResult(repo=pr.repo, number=pr.number, url=f"{pr.origin}/{pr.repo}/pull/{pr.number}", state=state,
                         merge_order=len(link.merge_after) + 1, existing=existing,
                         note=_existing_note(pr=pr) if existing else None)


def _no_write_access(*, lack: Lack, scope: SessionScope, target: _Target, pushed: bool,
                     known_prs: bool = True) -> DraftPrAccessRefusal:
    """GitHub's refusal of the push, or of the PR after the push landed, for what the connection lacks. ``known_prs``
    is False when GitHub's list of the branch's PRs showed no open one."""
    draft = target.draft
    # GitHub's own words, with any credential removed, as every other refusal quotes them.
    said = _detail(WorkspaceError(lack.said)) if lack.said else None
    return DraftPrAccessRefusal(
        code="no_write_access", missing=lack.missing,
        reason=missing_reason(missing=lack.missing, repo=draft.repo, pushed=pushed, said=said),
        own=_own_git(scope=scope, item=target.item, args=target.args, origin=target.place.binding.origin,
                     asks_hold=target.place.asks_hold, body_tail=draft.published_body_tail, known_prs=known_prs),
        pushed=pushed,
    )


def _pr_step_refusal(*, error: WorkspaceError, scope: SessionScope, target: _Target, opening: bool) -> DraftPrRefusal:
    """GitHub's refusal of the branch's PR read or of the new PR, which come after the push landed."""
    if (lack := pr_missing(error=error)) is not None:
        # Cowork opens a PR only after GitHub's list of the branch's PRs showed no open one.
        return _no_write_access(lack=lack, scope=scope, target=target, pushed=True, known_prs=not opening)
    words = _detail(_githubs_words(error))
    draft = target.draft
    if isinstance(error, DeveloperAccessRefused) and opening:
        return DraftPrRefusal(f"provider_unavailable: GitHub refused the draft PR: {words}", shown=(
            f"The push landed, but GitHub refused the draft PR on {draft.repo}."
            f' GitHub said: "{git_summary(text=words)}"'
        ))
    if isinstance(error, DeveloperAccessRefused):
        return DraftPrRefusal(
            f"provider_unavailable: the push of {draft.head} landed, but GitHub refused the read of the branch's PRs,"
            f" so no PR opened: {words}",
            shown=(f"The push landed, but GitHub refused Cowork's read of {draft.repo}'s PRs, so it opened none."
                   f' GitHub said: "{git_summary(text=words)}"'),
        )
    if opening:
        # No answer, or one that isn't GitHub's: GitHub may have opened the PR before it went quiet.
        return DraftPrRefusal(
            f"provider_unavailable: the push of {draft.head} landed, but GitHub didn't answer the request for the draft"
            f" PR, so the PR may be open: {words}",
            shown=(f"The push landed, but GitHub didn't answer when Cowork opened the draft PR on {draft.repo}, so the"
                   " PR may be open there."),
        )
    return DraftPrRefusal(
        f"provider_unavailable: the push of {draft.head} landed, but GitHub didn't answer the read of the branch's PRs,"
        f" so no PR opened: {words}",
        shown=f"The push landed, but GitHub didn't answer when Cowork read {draft.repo}'s PRs, so it opened none.",
    )


def _existing_note(*, pr: PRSnapshot) -> str:
    """What the agent tells the user when the call returned a PR already open on the branch."""
    kind = "draft PR" if pr.state == "draft" else "PR"
    return f"returned the open {kind} #{pr.number}; its title and body stay as they were"


def _link(
    *, session_id: str, scope: SessionScope, item: WorkItem, pr: PRSnapshot, merge_after: list[str],
) -> PullRequestRef | None:
    """The work item's link for ``pr`` after this write: the item's own when it links the PR already, with the call's
    ``merge_after`` when it names any, or a new one under the calling session. None when the PR can't join the item,
    such as one another work item links."""
    applied = apply_pr_observations(
        db_uri=scope.db_uri, owner_user_id=scope.user_id, project_id=scope.project_id, work_item_id=item.id,
        observations=[pr], complete=False, caller=PRCaller(session_id=session_id, merge_after=tuple(merge_after)),
    )
    key = pr.repo.casefold(), pr.number
    return next((ref for ref in applied if (ref.repo.casefold(), ref.number) == key), None)


def _githubs_words(error: WorkspaceError) -> WorkspaceError:
    """GitHub's own reason when a refusal's body holds one, such as a rate limit or an archived repository."""
    if isinstance(error, DeveloperAccessRefused) and (message := error.github_message):
        return WorkspaceError(message)
    return error


def _detail(error: Exception) -> str:
    text = sanitize(str(error))
    return text if isinstance(text, str) else "Git failed"


_stores: dict[str, DraftPrCalls] = {}
_stores_lock = Lock()


def draft_pr_calls(*, db_uri: str) -> DraftPrCalls:
    with _stores_lock:
        if db_uri not in _stores:
            _stores[db_uri] = DraftPrCalls(db_uri=db_uri)
        return _stores[db_uri]
