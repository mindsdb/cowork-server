"""Review's GitHub writes at Ask for reviews: ``pr_request_reviewers``, ``pr_thread_reply`` and ``pr_thread_resolve``.

Each call opens one Reaches other people card that shows the write whole, and only the person's Allow once in the
window writes on GitHub. The tests run the tools through the MCP route, on the draft PR tests' world: a work item with
two repositories, here in Review, with its own PR on ``acme/alpha``. GitHub is faked at the PR client the tools build
(``DeveloperIntegrationService.project_pull_request``), which a separate test checks against GitHub's REST paths.
"""

import asyncio
import json
from dataclasses import dataclass, field
from datetime import timedelta

import httpx
import pytest
from pydantic import JsonValue

from cowork.capability_tokens import SessionScope
from cowork.coding.integrations import DeveloperAccessRefused, DeveloperIntegrationService, DeveloperRequestRefused
from cowork.coding.project_models import ReviewThreadComment, UnresolvedReviewThread
from cowork.coding.workspace import WorkspaceError
from cowork.factory import auto_mode, mcp_questions, review_writes
from cowork.factory.ask_answers import AskError
from cowork.factory.connector_reads import ProjectGitHubScope
from cowork.factory.contract import COWORK_WRITE_TOOLS, REVIEW_WRITE_TOOLS
from cowork.factory.handoff_answers import answer_gate
from cowork.factory.handoffs import StepDoneInput, step_done
from cowork.factory.kept_asks import keepable
from cowork.factory.mcp_tools import TOOLS
from cowork.factory.models import AskRow, FactoryWorkItemRow
from cowork.factory.pr_provider import PRSnapshot
from cowork.factory.pr_records import PRCaller, apply_pr_observations
from cowork.factory.project_connections import connector_read_scope_in_session
from cowork.factory.work_item_contracts import WorkItemPatch
from cowork.factory.work_items import patch_work_item, start_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import draft_pr_world
from tests.factory.draft_pr_world import World, answer, asks, launch, opened, token, tool_call

world = draft_pr_world.world

#: The work item's own PR, and a PR on the same repository that isn't the work item's.
OWN, OTHER = 7, 8
REPO = "acme/alpha"
REVIEW_BOT = "lucas-review-bot"
#: The reply Review drafted for the first thread.
REPLY = "Fixed in the latest commit: the retry now backs off."


def _comment(*, n: int, author: str, body: str, thread: str) -> ReviewThreadComment:
    return ReviewThreadComment(id=f"C_{n}", database_id=1000 + n, author=author, body=body,
                               url=f"https://github.com/acme/alpha/pull/{OWN}#discussion_r{1000 + n}")


@dataclass
class FakePullRequest:
    """One PR's threads and writes, as the tools reach them through ``GitHubPullRequests``."""

    github: "FakeGitHub"
    number: int

    @property
    def url(self) -> str:
        return f"https://github.com/acme/alpha/pull/{self.number}"

    def unresolved_threads(self) -> list[UnresolvedReviewThread]:
        self.github.reads.append(self.number)
        if self.github.read_fails:
            raise WorkspaceError("GitHub did not answer")
        return [thread for thread in self.github.threads.get(self.number, []) if thread.id not in self.github.resolved]

    def request_reviewers(self, *, reviewers: list[str], team_reviewers: list[str]) -> None:
        if self.github.refuse_writes:
            raise DeveloperRequestRefused("Reviews may only be requested from collaborators.",
                                          response=httpx.Response(422))
        self.github.writes.append(("reviewers", self.number, tuple(reviewers), tuple(team_reviewers)))

    def reply(self, *, comment_id: int, body: str) -> str:
        self.github.writes.append(("reply", self.number, comment_id, body))
        thread = next(thread for thread in self.github.threads[self.number]
                      if thread.comments[0].database_id == comment_id)
        posted = _comment(n=len(thread.comments) + 50, author=self.github.signed_in_as, body=body, thread=thread.id)
        thread.comments.append(posted)
        if self.github.lose_reply:
            raise WorkspaceError("GitHub did not answer")
        return posted.url

    def resolve(self, thread_id: str) -> None:
        if self.github.refuse_writes:
            raise DeveloperAccessRefused("Resource not accessible by integration", response=httpx.Response(403))
        self.github.writes.append(("resolve", self.number, thread_id))
        self.github.resolved.add(thread_id)


@dataclass
class FakeGitHub:
    """GitHub's PRs on ``acme/alpha``, its account and each write the tools sent."""

    signed_in_as: str = REVIEW_BOT
    threads: dict[int, list[UnresolvedReviewThread]] = field(default_factory=dict)
    resolved: set[str] = field(default_factory=set)
    writes: list[tuple] = field(default_factory=list)
    reads: list[int] = field(default_factory=list)
    visibility: dict[str, str] = field(default_factory=lambda: {"acme/alpha": "public", "acme/beta": "private"})
    read_fails: bool = False
    refuse_writes: bool = False
    lose_reply: bool = False
    #: The connection each client was built on, so a test can check the Project's exact connection.
    connections: list[str] = field(default_factory=list)

    def integrations(self, _scope) -> "FakeIntegrations":
        return FakeIntegrations(self)


@dataclass
class FakeIntegrations:
    github: FakeGitHub

    def project_pull_request(self, *, project, origin, repo, number, connection_name) -> FakePullRequest:
        assert (origin, repo) == ("https://github.com", "acme/alpha")
        self.github.connections.append(connection_name)
        return FakePullRequest(github=self.github, number=number)

    def github_login(self, project, connection_name, *, github_origin) -> str:
        return self.github.signed_in_as

    def close(self) -> None:
        return None


@dataclass
class FakeProvider:
    github: FakeGitHub

    def visibility(self, *, repo) -> str:
        return self.github.visibility[repo.repo]


def _threads() -> list[UnresolvedReviewThread]:
    return [
        UnresolvedReviewThread(id="T_1", path="sync/retry.py", line=12, outdated=False, comments=[
            _comment(n=1, author="dana", body="This retries forever.", thread="T_1")]),
        UnresolvedReviewThread(id="T_2", path="sync/job.py", line=40, outdated=False, comments=[
            _comment(n=2, author="dana", body="Name this constant.", thread="T_2")]),
    ]


@dataclass
class Review:
    world: World
    github: FakeGitHub
    scope: SessionScope
    session_id: str

    @property
    def token(self) -> str:
        return token(self.scope, self.session_id)


def _link_pr(world: World, *, session_id: str, number: int) -> None:
    """Link ``acme/alpha#number`` to the work item, as the session's own draft PR call does."""
    at = draft_pr_world.START + timedelta(minutes=5)
    linked = apply_pr_observations(
        db_uri=world.db_uri, owner_user_id="owner", project_id=world.project_id, work_item_id=world.item_id,
        observations=[PRSnapshot(repo=REPO, number=number, branch=draft_pr_world.BRANCH, state="draft", opened_at=at,
                                 updated_at=at)],
        complete=False, caller=PRCaller(session_id=session_id),
    )
    assert [ref.number for ref in linked] == [number]


async def _sign_off(review: Review) -> None:
    receipt = step_done(session_id=review.session_id, scope=review.scope,
                        args=StepDoneInput(agent_step="sign_off", summary="Two findings, both fixed."))
    with read_transaction(db_uri=review.world.db_uri) as db:
        row = db.get(AskRow, receipt["gate_ask_id"])
    body = {"decision": "sign_off", "opened_seq": row.opened_seq}
    await asyncio.to_thread(answer_gate, db_uri=review.world.db_uri, owner="owner", ask_id=row.ask_id, body=body)


def _start_review(world: World, github: FakeGitHub, *, harness: str = "claude_code") -> Review:
    session_id = f"review-{harness}"
    with write_transaction(db_uri=world.db_uri) as db:
        db.get(FactoryWorkItemRow, world.item_id).work_kind = "feature"
    start_work_item(db_uri=world.db_uri, owner_user_id="owner", work_item_id=world.item_id, session_id=session_id,
                    flow_step="review", launch_id=f"go-{session_id}", start_line="Review the fix.")
    scope = launch(world, session_id, flow_agent="review", harness=harness)
    _link_pr(world, session_id=session_id, number=OWN)
    return Review(world=world, github=github, scope=scope, session_id=session_id)


@pytest.fixture
def github(world, monkeypatch) -> FakeGitHub:
    github = FakeGitHub(threads={OWN: _threads(), OTHER: _threads()})
    monkeypatch.setattr(review_writes, "DeveloperIntegrationService", github.integrations)
    monkeypatch.setattr(review_writes, "FactoryPRProvider", lambda *, project, integrations: FakeProvider(github))
    return github


@pytest.fixture
async def review(world, github) -> Review:
    """A Claude Code Review whose Sign off the person gave."""
    started = _start_review(world, github)
    await _sign_off(started)
    return started


@dataclass(frozen=True)
class Refused:
    text: str


async def _call(review: Review, name: str, **arguments: JsonValue) -> dict | Refused:
    reply = await tool_call(review.world, review.token, name, arguments)
    assert "error" not in reply, reply
    result = reply["result"]
    text = result["content"][0]["text"]
    if result["isError"]:
        return Refused(text)
    return json.loads(text)


def _reply(**changes: JsonValue) -> dict[str, JsonValue]:
    return {"repo": REPO, "number": OWN, "thread_id": "T_1", "body": REPLY, **changes}


def _resolve(**changes: JsonValue) -> dict[str, JsonValue]:
    return {"repo": REPO, "number": OWN, "thread_id": "T_2", **changes}


def _reviewers(**changes: JsonValue) -> dict[str, JsonValue]:
    return {"repo": REPO, "number": OWN, "reviewers": ["dana"], "team_reviewers": ["sync-owners"], **changes}


CALLS = {
    "pr_thread_reply": _reply,
    "pr_thread_resolve": _resolve,
    "pr_request_reviewers": _reviewers,
}


def _open_review_cards(world: World) -> list[AskRow]:
    return [row for row in asks(world) if row.review_write is not None and row.state == "open"]


async def _card(review: Review, task: asyncio.Task) -> AskRow:
    row = await opened(review.world, call=task)
    assert row is not None, task.result()
    assert row.review_write is not None
    return row


# --- AC1: one card per write, and Allow once writes once -------------------------------------------------------------


async def test_a_reply_opens_one_card_that_shows_it_whole_and_allow_once_posts_it_once(review):
    task = asyncio.create_task(_call(review, "pr_thread_reply", **_reply()))
    row = await _card(review, task)
    assert row.kind == "reaches_people" and row.summary == f"Reply to a review thread on {REPO}#{OWN}"
    assert row.review_write == {
        "action": "reply", "repo": REPO, "number": OWN, "url": f"https://github.com/acme/alpha/pull/{OWN}",
        "login": REVIEW_BOT, "thread_id": "T_1", "path": "sync/retry.py", "line": 12,
        "thread_url": f"https://github.com/acme/alpha/pull/{OWN}#discussion_r1001", "body": REPLY,
    }
    assert (row.grant["type"], row.grant["tool_name"]) == ("mcp_tool", "mcp__cowork__pr_thread_reply")
    assert review.github.writes == []
    await answer(review.world, row, {"decision": "allow_once"})
    result = await task
    assert result == {"url": f"https://github.com/acme/alpha/pull/{OWN}#discussion_r1051"}
    assert review.github.writes == [("reply", OWN, 1001, REPLY)]
    assert len([row for row in asks(review.world) if row.review_write is not None]) == 1
    # The write uses the Project's exact connection for the repository.
    assert set(review.github.connections) == {"work"}


async def test_a_resolve_opens_one_card_and_allow_once_resolves_the_thread(review):
    task = asyncio.create_task(_call(review, "pr_thread_resolve", **_resolve()))
    row = await _card(review, task)
    assert row.review_write["action"] == "resolve" and "body" not in row.review_write
    assert row.summary == f"Resolve a review thread on {REPO}#{OWN}"
    await answer(review.world, row, {"decision": "allow_once"})
    assert await task == {"thread_id": "T_2", "resolved": True}
    assert review.github.writes == [("resolve", OWN, "T_2")]


async def test_a_reviewer_request_opens_one_card_and_allow_once_requests_each_reviewer(review):
    task = asyncio.create_task(_call(review, "pr_request_reviewers", **_reviewers()))
    row = await _card(review, task)
    assert (row.review_write["reviewers"], row.review_write["team_reviewers"]) == (["dana"], ["sync-owners"])
    assert row.summary == f"Request reviewers on {REPO}#{OWN}"
    await answer(review.world, row, {"decision": "allow_once"})
    assert (await task)["reviewers"] == ["dana"]
    assert review.github.writes == [("reviewers", OWN, ("dana",), ("sync-owners",))]


async def test_a_reply_and_a_resolve_of_one_thread_are_two_cards(review):
    reply = asyncio.create_task(_call(review, "pr_thread_reply", **_reply()))
    await _card(review, reply)
    resolve = asyncio.create_task(_call(review, "pr_thread_resolve", **_resolve(thread_id="T_1")))
    await opened(review.world, count=2, call=resolve)
    first, second = _open_review_cards(review.world)
    assert (first.review_write["action"], second.review_write["action"]) == ("reply", "resolve")
    await answer(review.world, first, {"decision": "allow_once"})
    await answer(review.world, second, {"decision": "allow_once"})
    await reply, await resolve
    assert [write[0] for write in review.github.writes] == ["reply", "resolve"]


# --- AC2: Deny and no answer write nothing --------------------------------------------------------------------------


@pytest.mark.parametrize("tool", REVIEW_WRITE_TOOLS)
async def test_deny_writes_nothing(review, tool):
    task = asyncio.create_task(_call(review, tool, **CALLS[tool]()))
    row = await _card(review, task)
    await answer(review.world, row, {"decision": "deny"})
    assert await task == Refused("ask_denied")
    assert review.github.writes == []


@pytest.mark.parametrize("body", [
    {"decision": "allow_once", "note": "Looks right."}, {"decision": "send_back"},
    {"decision": "allow_once", "body": "An edited reply."},
])
async def test_the_card_takes_no_note_no_send_back_and_no_edit(review, body):
    task = asyncio.create_task(_call(review, "pr_thread_reply", **_reply()))
    row = await _card(review, task)
    with pytest.raises(AskError):
        await answer(review.world, row, body)
    assert review.github.writes == []
    await answer(review.world, row, {"decision": "deny"})
    assert await task == Refused("ask_denied")


async def test_no_answer_writes_nothing(review, monkeypatch):
    monkeypatch.setattr(mcp_questions, "ASK_USER_TIMEOUT_SECONDS", review_writes.WRITE_ALLOWANCE_SECONDS + 1.5)
    result = await _call(review, "pr_thread_reply", **_reply())
    assert result == Refused("no_answer")
    assert review.github.writes == []
    row, = [row for row in asks(review.world) if row.review_write is not None]
    assert row.state != "answered"


# --- AC3: Auto never answers the card -------------------------------------------------------------------------------


async def test_auto_leaves_each_card_to_the_person(review):
    patch_work_item(db_uri=review.world.db_uri, owner_user_id="owner", work_item_id=review.world.item_id,
                    patch=WorkItemPatch(mode="auto"))
    task = asyncio.create_task(_call(review, "pr_thread_reply", **_reply()))
    row = await _card(review, task)
    with read_transaction(db_uri=review.world.db_uri) as db:
        assert auto_mode.auto_offer(session=db, row=db.get(AskRow, row.ask_id)) is None
    with pytest.raises(AskError):
        await answer(review.world, row, {"decision": "allow_once", "by_auto": True})
    assert review.github.writes == []
    await answer(review.world, row, {"decision": "deny"})
    await task


# --- The checks before a card opens ---------------------------------------------------------------------------------


async def test_a_call_before_sign_off_opens_no_card_and_writes_nothing(world, github):
    review = _start_review(world, github)
    for tool in REVIEW_WRITE_TOOLS:
        result = await _call(review, tool, **CALLS[tool]())
        assert isinstance(result, Refused) and result.text.startswith("not_signed_off:"), result
    assert [row for row in asks(world) if row.review_write is not None] == []
    assert github.writes == [] and github.reads == []


async def test_a_sign_off_that_waits_for_its_answer_leaves_the_writes_closed(world, github):
    review = _start_review(world, github)
    step_done(session_id=review.session_id, scope=review.scope,
              args=StepDoneInput(agent_step="sign_off", summary="Two findings, both fixed."))
    result = await _call(review, "pr_thread_reply", **_reply())
    assert isinstance(result, Refused) and result.text.startswith("not_signed_off:")
    assert github.writes == []


@pytest.mark.parametrize("tool", REVIEW_WRITE_TOOLS)
async def test_a_pr_outside_the_work_item_opens_no_card(review, tool):
    result = await _call(review, tool, **CALLS[tool](number=OTHER))
    assert isinstance(result, Refused) and result.text.startswith(f"not_allowed: {REPO}#{OTHER} isn't one"), result
    assert _open_review_cards(review.world) == [] and review.github.reads == []


async def test_a_thread_of_another_pr_opens_no_card(review):
    review.github.threads[OTHER].append(UnresolvedReviewThread(
        id="T_9", path="x.py", line=1, outdated=False,
        comments=[_comment(n=9, author="dana", body="Elsewhere.", thread="T_9")],
    ))
    for tool in ("pr_thread_reply", "pr_thread_resolve"):
        result = await _call(review, tool, **CALLS[tool](thread_id="T_9"))
        assert isinstance(result, Refused) and result.text.startswith("thread_not_open:"), result
    assert _open_review_cards(review.world) == [] and review.github.writes == []


async def test_a_resolved_thread_opens_no_card(review):
    review.github.resolved.add("T_1")
    result = await _call(review, "pr_thread_reply", **_reply())
    assert isinstance(result, Refused) and result.text.startswith("thread_not_open:")
    assert _open_review_cards(review.world) == []


async def test_a_github_that_does_not_answer_the_read_opens_no_card(review):
    review.github.read_fails = True
    result = await _call(review, "pr_thread_reply", **_reply())
    assert isinstance(result, Refused) and result.text.startswith("provider_unavailable:")
    assert _open_review_cards(review.world) == []


async def test_credential_shaped_reply_text_opens_no_card(review):
    result = await _call(review, "pr_thread_reply", **_reply(body="Use this one: password=hunter2hunter2"))
    assert isinstance(result, Refused) and result.text.startswith("invalid_argument:"), result
    assert "hunter2" not in result.text
    assert _open_review_cards(review.world) == []


async def test_a_reply_on_a_public_pr_never_names_a_private_repository(review):
    result = await _call(review, "pr_thread_reply", **_reply(body="The fix also lands in acme/beta."))
    assert isinstance(result, Refused) and "private repository acme/beta" in result.text
    review.github.visibility["acme/alpha"] = "private"
    task = asyncio.create_task(_call(review, "pr_thread_reply", **_reply(body="The fix also lands in acme/beta.")))
    await _card(review, task)
    task.cancel()


@pytest.mark.parametrize("arguments", [
    {"repo": REPO, "number": OWN, "thread_id": "T_1"},
    {"repo": REPO, "number": OWN, "thread_id": "T_1", "body": "   "},
    {"repo": REPO, "number": OWN, "thread_id": "T_1", "body": REPLY, "extra": 1},
])
async def test_a_malformed_reply_is_refused_naming_its_field(review, arguments):
    reply = await tool_call(review.world, review.token, "pr_thread_reply", arguments)
    assert "error" in reply or reply["result"]["isError"], reply
    assert _open_review_cards(review.world) == []


async def test_reviewers_need_a_name_and_no_repeats(review):
    for arguments in (_reviewers(reviewers=[], team_reviewers=[]), _reviewers(reviewers=["dana", "dana"])):
        reply = await tool_call(review.world, review.token, "pr_request_reviewers", arguments)
        assert "error" in reply or reply["result"]["isError"], reply
    assert _open_review_cards(review.world) == []


# --- AC6: no double reply -------------------------------------------------------------------------------------------


async def test_a_reply_already_on_the_thread_opens_no_card(review):
    review.github.threads[OWN][0].comments.append(_comment(n=3, author=REVIEW_BOT, body=REPLY, thread="T_1"))
    result = await _call(review, "pr_thread_reply", **_reply())
    assert isinstance(result, Refused) and result.text.startswith(f"already_posted: {REVIEW_BOT} already posted")
    assert _open_review_cards(review.world) == [] and review.github.writes == []


async def test_a_reply_that_lands_while_the_card_waits_posts_nothing_more(review):
    task = asyncio.create_task(_call(review, "pr_thread_reply", **_reply()))
    row = await _card(review, task)
    # The same account posts the reply by hand while the card waits.
    review.github.threads[OWN][0].comments.append(_comment(n=3, author=REVIEW_BOT, body=REPLY, thread="T_1"))
    await answer(review.world, row, {"decision": "allow_once"})
    assert await task == {"url": f"https://github.com/acme/alpha/pull/{OWN}#discussion_r1003", "already_posted": True}
    assert review.github.writes == []


async def test_a_lost_reply_says_it_may_have_posted_and_the_next_call_finds_it(review):
    review.github.lose_reply = True
    task = asyncio.create_task(_call(review, "pr_thread_reply", **_reply()))
    await answer(review.world, await _card(review, task), {"decision": "allow_once"})
    result = await task
    assert isinstance(result, Refused) and result.text.startswith("may_have_posted:")
    again = await _call(review, "pr_thread_reply", **_reply())
    assert isinstance(again, Refused) and again.text.startswith("already_posted:")
    assert len(review.github.writes) == 1


async def test_a_spent_approval_writes_nothing_more(review):
    task = asyncio.create_task(_call(review, "pr_thread_resolve", **_resolve()))
    row = await _card(review, task)
    await answer(review.world, row, {"decision": "allow_once"})
    await task
    with read_transaction(db_uri=review.world.db_uri) as db:
        assert db.get(AskRow, row.ask_id).review_binding["abandoned"] is True
    second = asyncio.create_task(_call(review, "pr_thread_resolve", **_resolve()))
    # The thread is resolved now, so the second call opens no card.
    result = await second
    assert isinstance(result, Refused) and result.text.startswith("thread_not_open:")
    assert review.github.writes == [("resolve", OWN, "T_2")]


async def test_a_connection_that_now_signs_in_as_another_account_writes_nothing(review):
    task = asyncio.create_task(_call(review, "pr_thread_reply", **_reply()))
    row = await _card(review, task)
    review.github.signed_in_as = "someone-else"
    await answer(review.world, row, {"decision": "allow_once"})
    result = await task
    assert isinstance(result, Refused) and result.text.startswith("go_changed:")
    assert review.github.writes == []


async def test_a_github_refusal_names_githubs_reason(review):
    review.github.refuse_writes = True
    task = asyncio.create_task(_call(review, "pr_request_reviewers", **_reviewers()))
    await answer(review.world, await _card(review, task), {"decision": "allow_once"})
    result = await task
    assert isinstance(result, Refused) and result.text.startswith("github_refused:")
    assert "collaborators" in result.text


async def test_a_github_refusal_of_a_resolve_names_githubs_reason(review):
    review.github.refuse_writes = True
    task = asyncio.create_task(_call(review, "pr_thread_resolve", **_resolve()))
    await answer(review.world, await _card(review, task), {"decision": "allow_once"})
    result = await task
    assert isinstance(result, Refused) and result.text.startswith("github_refused:")
    assert "not accessible" in result.text
    assert review.github.writes == []


# --- Who gets the tools ---------------------------------------------------------------------------------------------


def test_only_review_is_served_the_review_writes_on_every_harness():
    for name in REVIEW_WRITE_TOOLS:
        assert name in COWORK_WRITE_TOOLS
        assert TOOLS[name].allowed_agents == {"review"}
        for harness in ("claude_code", "codex_tab", "codex_engine", "anton"):
            for agent in ("start_work", "build", "debug", "review", "pr_review", "answer", "coordinator"):
                scope = SessionScope(db_uri="", user_id="", project_id="", work_item_id="w", harness=harness,
                                     flow_agent=agent, launch_mode=None)
                assert TOOLS[name].allows(scope) == (agent == "review"), (name, harness, agent)


async def test_build_and_debug_calls_are_refused(world, github):
    for agent in ("build", "debug"):
        session_id = f"{agent}-1"
        scope = launch(world, session_id, flow_agent=agent, harness="claude_code")
        reply = await tool_call(world, token(scope, session_id), "pr_thread_reply", _reply())
        assert reply["result"] == {"content": [{"type": "text", "text": "not_allowed"}], "isError": True}, reply
    assert github.writes == [] and github.reads == []


async def test_a_review_write_card_is_not_kept_across_a_restart(review):
    task = asyncio.create_task(_call(review, "pr_thread_reply", **_reply()))
    row = await _card(review, task)
    with read_transaction(db_uri=review.world.db_uri) as db:
        assert not keepable(row=db.get(AskRow, row.ask_id))
    await answer(review.world, row, {"decision": "deny"})
    await task


# --- The GitHub client's own requests -------------------------------------------------------------------------------


def test_the_pr_client_posts_to_githubs_own_paths_on_the_projects_exact_connection(world):
    sent: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        assert request.headers["Authorization"] == "Bearer work-fixture"
        if request.url.path.endswith("/replies"):
            return httpx.Response(201, json={"html_url": "https://github.com/acme/alpha/pull/7#discussion_r2"})
        if request.url.path == "/graphql":
            return httpx.Response(200, json={"data": {"resolveReviewThread": {"thread": {"id": "T_1",
                                                                                           "isResolved": True}}}})
        return httpx.Response(201, json={})

    service = DeveloperIntegrationService(None, transport=httpx.MockTransport(respond))
    service.connections.runtime_fields = lambda provider, name: {"access_token": f"{name}-fixture"}
    with read_transaction(db_uri=world.db_uri) as db:
        project, _ = connector_read_scope_in_session(session=db, project_id=world.project_id)
    binding, connection = ProjectGitHubScope(project=project).binding(repo=REPO)
    pr = service.project_pull_request(project=project, origin=binding.origin, repo=binding.repo, number=OWN,
                                      connection_name=connection)
    assert pr.url == "https://github.com/acme/alpha/pull/7"
    pr.request_reviewers(reviewers=["dana"], team_reviewers=["sync-owners"])
    assert pr.reply(comment_id=1001, body=REPLY) == "https://github.com/acme/alpha/pull/7#discussion_r2"
    pr.resolve("T_1")
    reviewers, reply, resolve = sent
    assert (reviewers.method, reviewers.url.path) == ("POST", "/repos/acme/alpha/pulls/7/requested_reviewers")
    assert reviewers.read() == b'{"reviewers":["dana"],"team_reviewers":["sync-owners"]}'
    assert (reply.method, reply.url.path) == ("POST", "/repos/acme/alpha/pulls/7/comments/1001/replies")
    assert b"resolveReviewThread" in resolve.read()


def test_a_redirect_is_not_followed(world):
    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(307, headers={"Location": "https://example.test/steal"})

    service = DeveloperIntegrationService(None, transport=httpx.MockTransport(respond))
    service.connections.runtime_fields = lambda provider, name: {"access_token": f"{name}-fixture"}
    with read_transaction(db_uri=world.db_uri) as db:
        project, _ = connector_read_scope_in_session(session=db, project_id=world.project_id)
    binding, connection = ProjectGitHubScope(project=project).binding(repo=REPO)
    pr = service.project_pull_request(project=project, origin=binding.origin, repo=binding.repo, number=OWN,
                                      connection_name=connection)
    with pytest.raises(Exception):
        pr.request_reviewers(reviewers=["dana"], team_reviewers=[])
