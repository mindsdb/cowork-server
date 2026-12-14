"""``pr_create_draft``: push a work item's branch and open its draft PR, only on the user's Allow once in Cowork's window.

One call shows one ask. In a Claude Code tab, the tab's ask rule raises the draft PR ask first, through the
PermissionRequest hook (``cowork.factory.claude_permission_asks``), and the call reuses it: it acts on a window
answer that ask already holds, or takes the ask over and waits for one. Every other caller, such as a Build on
Codex · MindsHub, whose engine approves Cowork's tools with no prompt, gets the call's own ask. An answer at a
tab's own prompt only lets the call reach the tool, so it never pushes.
"""

from __future__ import annotations

import asyncio
import re
import time
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import closing
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from threading import Lock
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlmodel import col, select

from cowork.capability_tokens import SessionScope
from cowork.coding.delivery import ProjectDeliveryService
from cowork.coding.integrations import DeveloperIntegrationService
from cowork.coding.project_models import CodeProject
from cowork.coding.redaction import MAX_SANITIZED_STRING_CHARS, sanitize
from cowork.coding.workspace import GitRunner, WorkspaceError
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.ask_answers import ReachesPeopleAnswer, WindowAnswer, prepare_opening
from cowork.factory.ask_broker import AskHold, HoldLost, finish_in_transaction, get_ask_broker
from cowork.factory.ask_records import Ask, DraftPr
from cowork.factory.branch_worktrees import branch_leases
from cowork.factory.connector_reads import FactoryConnectorRefusal, ProjectGitHubScope, ProjectRepository
from cowork.factory.contract import ASK_USER_TIMEOUT_SECONDS, COWORK_MCP_SERVER
from cowork.factory.mcp_questions import QuestionRequest
from cowork.factory.models import AskRow
from cowork.factory.notifier import notifier_for
from cowork.factory.pr_provider import FactoryPRProvider, PRSnapshot
from cowork.factory.pr_records import apply_pr_observations
from cowork.factory.project_connections import connector_read_scope
from cowork.factory.work_item_contracts import FlowAgent, WorkItem, WorkItemRepository
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock

DRAFT_PR_TOOL = "pr_create_draft"
#: The name a Claude Code tab gives the tool, which its PermissionRequest hook and ask rule carry.
DRAFT_PR_HOOK_TOOL = f"mcp__{COWORK_MCP_SERVER}__{DRAFT_PR_TOOL}"
#: The work item's agents that push its branch: Build, Debug for a Debug work item, and Review for its fixes.
DRAFT_PR_AGENTS: frozenset[FlowAgent] = frozenset({"build", "debug", "review"})
#: Why the call withdrew its ask when the agent cancelled the call.
_CANCELLED = "Agent withdrew the request"
_PR_REF = re.compile(r"([A-Za-z0-9_-]+/[A-Za-z0-9_.-]+)#([1-9][0-9]*)")


class DraftPrRefusal(Exception):
    """A refusal code, with any detail after it, that the agent reads as the tool's result."""


class DraftPrInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    repo: str = Field(min_length=1, description="One of the work item's repositories, as owner/name.")
    head: str = Field(min_length=1, description="The work item's branch.")
    base: str = Field(min_length=1, description="The repository's base branch, as work_item_get lists it.")
    title: str = Field(min_length=1, max_length=MAX_SANITIZED_STRING_CHARS, description="The PR's title.")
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

    def draft(self, *, agent: FlowAgent) -> DraftPr:
        return DraftPr(repo=self.repo, head=self.head, base=self.base, title=self.title, body=self.body,
                       merge_after=self.merge_after, agent=agent)


class DraftPrResult(BaseModel):
    repo: str
    number: int
    url: str
    state: Literal["draft", "open"]
    #: Where the PR falls in the merge order: one past the PRs in ``merge_after``.
    merge_order: int


def hook_draft_pr(*, fields: dict, agent: FlowAgent) -> DraftPr | None:
    """The draft PR a Claude Code tab's call asks for, read from its PermissionRequest's tool input as the tool reads
    its arguments; None when the tool would refuse the input as it stands."""
    try:
        return DraftPrInput.model_validate(fields).draft(agent=agent)
    except ValidationError:
        return None


def ask_summary(*, draft: DraftPr) -> str:
    return f"Push {draft.head} and open a draft PR on {draft.repo} into {draft.base}?"


def hook_decision(*, answer: ReachesPeopleAnswer) -> dict:
    """The PermissionRequest hook's answer for a draft PR ask: Allow once lets the call reach the tool, which then
    reads the same answer, and Deny names ``ask_denied`` to the agent."""
    if answer.decision == "allow_once":
        decision: dict[str, object] = {"behavior": "allow"}
    else:
        decision = {"behavior": "deny", "message": "ask_denied"}
    return {"hookSpecificOutput": {"hookEventName": "PermissionRequest", "decision": decision}}


class DraftPrHold(AskHold):
    """The call's own wait: the window's decision, or None when the ask closed without one."""

    def __init__(self) -> None:
        self.answer: Future[str | None] = Future()

    def deliver(self, *, answer: WindowAnswer) -> None:
        if self.answer.done() or not isinstance(answer, ReachesPeopleAnswer):
            raise HoldLost
        self.answer.set_result(answer.decision)

    def release(self) -> None:
        if not self.answer.done():
            self.answer.set_result(None)


@dataclass(frozen=True)
class _Target:
    """What the checks found for one call, before any ask opens."""

    item: WorkItem
    repository: WorkItemRepository
    project: CodeProject
    binding: ProjectRepository
    folder: str
    draft: DraftPr
    #: The PR URLs that get a Depends-On line, one per ``merge_after`` PR whose repository and this one are public.
    depends_on: tuple[str, ...]


@dataclass(frozen=True)
class _Wait:
    ask_id: str
    hold: DraftPrHold | None
    expires_at: datetime
    #: The window's decision that the reused ask already held, when the call need not wait.
    decided: str | None = None


def _names(text: str, repo: str) -> bool:
    """Whether ``text`` names ``repo`` (``owner/name``) as itself or inside its URL, in any case. A name that only
    starts another one, such as ``owner/name-server``, doesn't count; ``owner/name.git`` does."""
    pattern = rf"(?<![\w.-]){re.escape(repo)}(?![\w-])(?!\.(?!git(?![\w.-]))[\w])"
    return re.search(pattern, text, re.IGNORECASE) is not None


def _body(*, body: str, depends_on: tuple[str, ...]) -> str:
    lines = "\n".join(f"Depends-On: {url}" for url in depends_on)
    if not lines:
        return body
    return f"{body.rstrip()}\n\n{lines}" if body.strip() else lines


def _check(*, session_id: str, scope: SessionScope, item: WorkItem, args: DraftPrInput) -> _Target:
    """Refuse a call the tool can't carry out, before it opens or reuses any ask."""
    if any(part.session_id == session_id for part in item.parts):
        # A part's work reaches the PR through Build's merge of the parts.
        raise DraftPrRefusal("wrong_agent")
    repository = next((row for row in item.repositories if row.repo.casefold() == args.repo.casefold()), None)
    if repository is None:
        raise DraftPrRefusal("unknown_repository")
    if not item.branch or args.head != item.branch:
        raise DraftPrRefusal(f"invalid_argument: head must be the work item's branch, {item.branch or 'not made yet'}")
    if args.base != repository.base_branch:
        raise DraftPrRefusal(f"invalid_argument: base must be {repository.repo}'s base branch, {repository.base_branch}")
    linked = {(pr.repo.casefold(), pr.number) for pr in item.prs}
    merge_after = []
    for entry in args.merge_after:
        parsed = _PR_REF.fullmatch(entry)
        if parsed is None or (parsed[1].casefold(), int(parsed[2])) not in linked or parsed[1].casefold() == repository.repo.casefold():
            raise DraftPrRefusal(f"invalid_argument: merge_after names {entry!r}, which isn't another of the work item's PRs")
        merge_after.append((parsed[1], int(parsed[2])))
    try:
        project, _ = connector_read_scope(db_uri=scope.db_uri, project_id=scope.project_id)
    except ValueError:
        raise DraftPrRefusal("out_of_scope") from None
    github = ProjectGitHubScope(project=project)
    try:
        binding, _ = github.binding(repo=repository.repo)
    except FactoryConnectorRefusal as error:
        raise DraftPrRefusal(str(error)) from None
    with read_transaction(db_uri=scope.db_uri) as db:
        folder = next((
            entry.folder.path for entry in branch_leases(session=db, session_id=session_id)
            if entry.folder.resource_id == repository.resource_id and entry.tree.branch == args.head
            and entry.tree.holder_session_id == session_id and entry.folder.removed_at is None
            and entry.folder.owner_user_id == scope.user_id
        ), None)
    if folder is None:
        raise DraftPrRefusal(f"invalid_argument: you hold no worktree of {repository.repo} on {args.head}")
    draft = args.draft(agent=scope.flow_agent)
    shown = prepare_opening(ask=_ask(ask_id="check", session_id=session_id, scope=scope, draft=draft, expires_at=None))
    if "inbox" not in shown.answerable_in:
        raise DraftPrRefusal(
            "invalid_argument: Cowork can't show the title and body in full. Leave credential-shaped name: value or"
            " name=value text out of them."
        )
    depends_on: list[str] = []
    with closing(DeveloperIntegrationService(LOCAL_SCOPE)) as integrations:
        provider = FactoryPRProvider(project=project, integrations=integrations)
        own = provider.visibility(repo=binding)
        if own != "private":
            # Only a repository GitHub reads as public may be named, so one whose read fails counts as private.
            names = {row.repo.casefold(): row.repo for row in item.repositories
                     if row.repo.casefold() != repository.repo.casefold()}
            for repo, _ in merge_after:
                names.setdefault(repo.casefold(), repo)
            bindings = {key: _binding(github=github, repo=name) for key, name in names.items()}
            visible = {key: provider.visibility(repo=found) if found is not None else "unknown"
                       for key, found in bindings.items()}
            for row in item.repositories:
                key = row.repo.casefold()
                if key in names and visible[key] != "public" and (_names(args.title, row.repo) or _names(args.body, row.repo)):
                    raise DraftPrRefusal(
                        f"invalid_argument: a public PR's title and body can't name the private repository {row.repo}"
                    )
            if own == "public":
                for repo, number in merge_after:
                    found = bindings[repo.casefold()]
                    if found is not None and visible[repo.casefold()] == "public":
                        depends_on.append(f"{found.origin}/{found.repo}/pull/{number}")
    return _Target(item=item, repository=repository, project=project, binding=binding, folder=folder, draft=draft,
                   depends_on=tuple(depends_on))


def _binding(*, github: ProjectGitHubScope, repo: str) -> ProjectRepository | None:
    try:
        binding, _ = github.binding(repo=repo)
    except FactoryConnectorRefusal:
        return None
    return binding


def _ask(*, ask_id: str, session_id: str, scope: SessionScope, draft: DraftPr, expires_at: datetime | None) -> Ask:
    return Ask(
        ask_id=ask_id, kind="reaches_people", session_id=session_id, work_item_id=scope.work_item_id,
        harness=scope.harness, summary=ask_summary(draft=draft), draft_pr=draft, answerable_in=["inbox", "tab"],
        expires_at=expires_at, expiry_effect="no_answer" if expires_at is not None else None,
    )


def _deadline(*, request: QuestionRequest | None, scope: SessionScope, now: datetime) -> datetime:
    if request is not None:
        return request.deadline(now=now, scope=scope)
    return now + timedelta(seconds=ASK_USER_TIMEOUT_SECONDS - 1)


class DraftPrCalls:
    """The broker's writer lock orders a call's admission, the window's answer and a cancel."""

    def __init__(self, *, db_uri: str) -> None:
        self.db_uri = db_uri
        self.broker = get_ask_broker(db_uri=db_uri)
        #: The ask each waiting call holds, by its request's identity.
        self._live: dict[str, str] = {}
        # A cancel can reach the listener before its call does.
        self._cancelled: OrderedDict[str, float] = OrderedDict()

    def cancel(self, *, call_id: str) -> None:
        with writer_lock(db_uri=self.db_uri):
            ask_id = self._live.get(call_id)
            if ask_id is not None:
                self.broker.withdraw(ask_id=ask_id, reason=_CANCELLED)
                return
            now = time.monotonic()
            while self._cancelled and (len(self._cancelled) >= 1024 or next(iter(self._cancelled.values())) <= now):
                self._cancelled.popitem(last=False)
            self._cancelled[call_id] = now + 30
            self._cancelled.move_to_end(call_id)

    def _hook_ask(self, *, db, session_id: str, scope: SessionScope, draft: DraftPr) -> AskRow | None:
        """The open draft PR ask that this tab's hook raised for the same call, the oldest first."""
        rows = db.exec(select(AskRow).where(
            AskRow.session_id == session_id, AskRow.user_id == scope.user_id, AskRow.project_id == scope.project_id,
            AskRow.work_item_id == scope.work_item_id, AskRow.state == "open", AskRow.source == "hook",
            AskRow.kind == "reaches_people", col(AskRow.hook_match)["launch"].as_integer() == scope.launch_seq,
        ).order_by(AskRow.opened_seq)).all()
        return next((row for row in rows if row.draft_pr is not None and DraftPr.model_validate(row.draft_pr) == draft), None)

    def _admit(self, *, session_id: str, scope: SessionScope, request: QuestionRequest | None, draft: DraftPr,
               call_id: str) -> _Wait:
        with writer_lock(db_uri=self.db_uri):
            if self._cancelled.get(call_id, 0) > time.monotonic():
                raise DraftPrRefusal("no_answer")
            now = datetime.now(UTC)
            expires_at = _deadline(request=request, scope=scope, now=now)
            if expires_at <= now:
                raise DraftPrRefusal("no_answer")
            hold = DraftPrHold()
            with write_transaction(db_uri=self.db_uri) as db:
                row = self._hook_ask(db=db, session_id=session_id, scope=scope, draft=draft)
                decided = None
                if row is not None and row.sent_at is not None:
                    # The window answered the hook's ask, whose hook may or may not have carried it.
                    decided = row.decision
                    finish_in_transaction(session=db, row=row, state="answered", source="window", at=row.sent_at)
                elif row is not None:
                    # Only the tab's own prompt let the call through. The ask becomes the call's own and waits
                    # for the window, and the tab's hooks no longer settle it.
                    row.source = "mcp"
                    row.hook_match = None
                    row.answerable_in = ["inbox", "tab"]
                    row.expires_at = expires_at
                    row.expiry_effect = "no_answer"
                    db.add(row)
                ask_id = row.ask_id if row is not None else None
            if ask_id is not None and decided is not None:
                self.broker.release_closed(ask_ids=[ask_id])
                notifier_for(db_uri=self.db_uri).publish()
                return _Wait(ask_id=ask_id, hold=None, expires_at=expires_at, decided=decided)
            if ask_id is not None:
                self.broker.replace_hold(ask_id=ask_id, hold=hold)
                notifier_for(db_uri=self.db_uri).publish_state_change()
            else:
                ask_id = f"mcp-draft-pr-{call_id.removeprefix('mcp-question-')}" if request is not None else str(uuid4())
                admitted = self.broker.open(
                    ask=_ask(ask_id=ask_id, session_id=session_id, scope=scope, draft=draft, expires_at=expires_at),
                    user_id=scope.user_id, project_id=scope.project_id, source="mcp", launch_seq=scope.launch_seq,
                    hold=hold, tool_name=DRAFT_PR_TOOL,
                )
                if admitted is None:
                    raise DraftPrRefusal("unknown_session")
            self._live[call_id] = ask_id
            return _Wait(ask_id=ask_id, hold=hold, expires_at=expires_at)

    async def _answer(self, *, wait: _Wait, call_id: str) -> str | None:
        if wait.hold is None:
            return wait.decided
        result = asyncio.wrap_future(wait.hold.answer)
        remaining = max(0.0, (wait.expires_at - datetime.now(UTC)).total_seconds())
        try:
            decision = await asyncio.wait_for(asyncio.shield(result), timeout=remaining)
        except TimeoutError:
            # The writer lock picks the winner when the window reserved an answer just as the timer fired.
            await asyncio.to_thread(self.broker.settle_deadlines, ask_ids=[wait.ask_id], now=wait.expires_at)
            decision = await result
        finally:
            if self._live.get(call_id) == wait.ask_id:
                self._live.pop(call_id, None)
        if decision is not None:
            await asyncio.to_thread(self.broker.confirm, ask_id=wait.ask_id)
        return decision

    async def create(self, *, session_id: str, scope: SessionScope, request: QuestionRequest | None, item: WorkItem,
                     args: DraftPrInput) -> DraftPrResult:
        target = await asyncio.to_thread(_check, session_id=session_id, scope=scope, item=item, args=args)
        call_id = request.ask_id(scope=scope, session_id=session_id) if request is not None else str(uuid4())
        wait = await asyncio.to_thread(
            self._admit, session_id=session_id, scope=scope, request=request, draft=target.draft, call_id=call_id,
        )
        decision = await self._answer(wait=wait, call_id=call_id)
        if decision is None:
            raise DraftPrRefusal("no_answer")
        if decision != "allow_once":
            raise DraftPrRefusal("ask_denied")
        return await asyncio.to_thread(_push_and_open, scope=scope, target=target)


def _push_and_open(*, scope: SessionScope, target: _Target) -> DraftPrResult:
    """Push ``head`` with the repository's own connection, then return its open PR or open a draft one."""
    draft, binding, project = target.draft, target.binding, target.project
    git = GitRunner()
    tip = git.run(Path(target.folder), "rev-parse", "--verify", "--quiet", f"refs/heads/{draft.head}^{{commit}}", check=False)
    revision = tip.stdout.strip()
    if tip.returncode != 0 or not revision:
        raise DraftPrRefusal(f"push_failed: {draft.head} has no commit in your worktree")
    with closing(DeveloperIntegrationService(LOCAL_SCOPE)) as integrations:
        try:
            connection = ProjectGitHubScope(project=project).connection(target=binding)
            credentials = integrations.git_push_credentials(project, f"{binding.origin}/{binding.repo}", connection)
            ProjectDeliveryService(git=git).push_commit(
                target.folder, revision, draft.head, credentials.remote_url, credentials.environment,
            )
        except FactoryConnectorRefusal as error:
            raise DraftPrRefusal(str(error)) from None
        except WorkspaceError as error:
            raise DraftPrRefusal(f"push_failed: {_detail(error)}") from None
        provider = FactoryPRProvider(project=project, integrations=integrations)
        created_after = target.repository.branch_created_at
        try:
            # Only an open or draft PR on the branch since the branch was made: a closed one stays closed.
            existing = sorted(
                (pr for pr in provider.list_branch(repo=binding, branch=draft.head, state="open")
                 if created_after is None or pr.opened_at >= created_after),
                key=lambda pr: (pr.opened_at, pr.number),
            )
            pr = existing[0] if existing else provider.open_draft(
                repo=binding, head=draft.head, base=draft.base, title=draft.title,
                body=_body(body=draft.body, depends_on=target.depends_on),
            )
        except FactoryConnectorRefusal as error:
            raise DraftPrRefusal(str(error)) from None
        except WorkspaceError as error:
            raise DraftPrRefusal(f"provider_unavailable: GitHub refused the draft PR: {_detail(error)}") from None
    _link(scope=scope, item=target.item, pr=pr)
    assert pr.state in ("draft", "open")
    return DraftPrResult(repo=pr.repo, number=pr.number, url=f"{pr.origin}/{pr.repo}/pull/{pr.number}", state=pr.state,
                         merge_order=len(draft.merge_after) + 1)


def _link(*, scope: SessionScope, item: WorkItem, pr: PRSnapshot) -> None:
    apply_pr_observations(
        db_uri=scope.db_uri, owner_user_id=scope.user_id, project_id=scope.project_id, work_item_id=item.id,
        observations=[pr], complete=False,
    )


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
