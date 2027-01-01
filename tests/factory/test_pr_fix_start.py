"""Fix my PR starts only on an open PR, in the Project's repository, that the Project's GitHub account opened."""

from contextlib import closing
from types import SimpleNamespace

import httpx
import pytest

from cowork.coding.integrations import DeveloperIntegrationService
from cowork.coding.project_models import CodeProject, ProjectConnection, RepositoryResource
from cowork.factory import pr_fix_start, start_box
from cowork.factory.handoffs import HandoffError, first_writer
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH
from cowork.factory.pr_fix_start import PrFixRefused, PrFixTarget, check_own_pr
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.snapshot import _shows_permission_line
from cowork.factory.start_box import AgentProposal, ProposalRefused, _draft, propose_agent
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import PrFixNeedsStart, create_work_item, get_work_item
from tests.factory.test_connector_reads import thread_page
from cowork.factory.ask_records import Proposal
from cowork.factory.models import AskRow
from cowork.factory.work_item_contracts import short_work_item_id
from cowork.factory.write_path import read_transaction
from tests.factory.test_launch_go import OWNER
from tests.factory.test_start_box import START, _events, api, body  # noqa: F401

PR_URL = "https://github.com/acme/alpha/pull/4"
SIGNED_IN = "Opener"


def _pull(**changes):
    pull = {
        "title": "Fix the login redirect", "user": {"login": "opener"}, "state": "open", "draft": False, "html_url": PR_URL,
        "head": {"sha": "abcd", "ref": "fix/login", "repo": {"full_name": "acme/alpha"}}, "base": {"ref": "main"},
    }
    return {**pull, **changes}


@pytest.fixture
def start(monkeypatch):
    """Run the check over a recorded GitHub: ``pull`` is the PR's answer, ``user`` the connection's account."""
    requests: list[str] = []

    def run(*, text=PR_URL, pull=None, user=None, status=200, repos=None):
        answers = {
            "/user": user if user is not None else {"login": SIGNED_IN},
            "/repos/acme/alpha/pulls/4": pull if pull is not None else _pull(),
            "/repos/acme/alpha/pulls/4/reviews": [],
            "/graphql": thread_page([]),
            "/repos/acme/alpha/commits/abcd/check-runs": {"check_runs": []},
            "/repos/acme/alpha/commits/abcd/status": {"state": "success", "statuses": []},
        }

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request.url.path)
            assert request.headers["Authorization"] == "Bearer work-credential"
            if request.url.path == "/user" and status != 200:
                return httpx.Response(status, json={"message": "Bad credentials"})
            return httpx.Response(200, json=answers[request.url.path])

        project = CodeProject(
            id="alpha", name="auth", connections=[ProjectConnection(provider="github", name="work")],
            resources=repos if repos is not None else [RepositoryResource(
                id="alpha", name="acme/alpha", source_url="https://github.com/acme/alpha.git", connector_name="work",
            )],
        )
        service = DeveloperIntegrationService(None, transport=httpx.MockTransport(handler))
        monkeypatch.setattr(service.connections, "runtime_fields",
                            lambda provider, name: {"access_token": "work-credential"} if name == "work" else None)
        monkeypatch.setattr(pr_fix_start, "DeveloperIntegrationService", lambda scope: service)
        monkeypatch.setattr(pr_fix_start, "connector_read_scope", lambda **kwargs: (project, None))
        with closing(service):
            return check_own_pr(db_uri="unused", project_id="alpha", sources=_draft(text=text, kind="pr_fix").sources)

    run.requests = requests
    return run


def test_the_users_own_open_pr_names_its_repository_and_branches(start):
    assert start() == PrFixTarget(resource_id="alpha", repo="acme/alpha", number=4, head="fix/login", base="main",
                                   title="Fix the login redirect")
    # A draft PR is open too.
    assert start(pull=_pull(draft=True)).head == "fix/login"


@pytest.mark.parametrize(("case", "kwargs", "reason"), [
    ("someone else's PR", {"pull": _pull(user={"login": "teammate"})}, "pr_not_yours"),
    ("a closed PR", {"pull": _pull(state="closed")}, "pr_not_open"),
    ("a fork's PR", {"pull": _pull(head={"sha": "abcd", "ref": "fix/login", "repo": {"full_name": "opener/alpha"}})},
     "pr_head_in_fork"),
    ("a PR whose fork is gone", {"pull": _pull(head={"sha": "abcd", "ref": "fix/login", "repo": None})}, "pr_head_in_fork"),
    ("an issue link", {"text": "https://github.com/acme/alpha/issues/4"}, "pr_link_missing"),
    ("no link", {"text": "fix the login"}, "pr_link_missing"),
    ("a PR in another repository", {"text": "https://github.com/acme/other/pull/4"}, "pr_out_of_project"),
    ("a repository of the Project with no usable GitHub account", {"repos": [RepositoryResource(
        id="alpha", name="acme/alpha", source_url="https://github.com/acme/alpha.git", connector_name="gone",
    )]}, "pr_unreadable"),
    ("an account GitHub refuses", {"status": 401}, "pr_unreadable"),
    ("an account GitHub doesn't name", {"user": {"login": ""}}, "pr_unreadable"),
    ("a PR GitHub answers with no author", {"pull": _pull(user=None)}, "pr_unreadable"),
])
def test_each_failed_check_refuses_with_its_own_reason(start, case, kwargs, reason):
    with pytest.raises(PrFixRefused) as refused:
        start(**kwargs)
    assert refused.value.reason == reason, case


def test_a_refusal_before_github_reads_nothing(start):
    for text in ("fix the login", "https://github.com/acme/other/pull/4"):
        with pytest.raises(PrFixRefused):
            start(text=text)
    assert start.requests == []


def test_a_github_login_in_other_case_is_the_same_account(start):
    assert start(user={"login": "OPENER"}).repo == "acme/alpha"


# The Start box's route, with the PR check recorded: what a refusal and a pass leave behind.

TARGET = PrFixTarget(resource_id="alpha", repo="acme/alpha", number=4, head="fix/login", base="main")


@pytest.fixture
def pr_body(body, add_work_item_project_resources, tmp_path):  # noqa: F811
    checkout = tmp_path / "alpha"
    checkout.mkdir()
    add_work_item_project_resources(RepositoryResource(
        id="alpha", name="acme/alpha", source_url="https://github.com/acme/alpha", local_path=str(checkout),
        default_branch="staging",
    ))
    return {**body, "work_kind": "pr_fix", "text": PR_URL}


@pytest.mark.parametrize("reason", ["pr_not_yours", "pr_not_open", "pr_head_in_fork", "pr_out_of_project",
                                    "pr_link_missing", "pr_unreadable"])
async def test_a_refused_pr_answers_its_reason_and_makes_nothing(api, pr_body, factory_home, monkeypatch, reason):  # noqa: F811
    def refuse(**_):
        raise PrFixRefused(reason)

    monkeypatch.setattr(start_box, "check_own_pr", refuse)
    async with api as client:
        refused = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=pr_body)
    assert (refused.status_code, refused.json()) == (409, {"reason": reason})
    assert _events(home=factory_home) == []


async def test_the_users_own_pr_starts_review_alone_on_its_branch(api, pr_body, factory_home, monkeypatch):  # noqa: F811
    checked = []
    monkeypatch.setattr(start_box, "check_own_pr", lambda **kwargs: checked.append(kwargs) or TARGET)
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=pr_body)
        assert posted.status_code == 201, posted.text
        replay = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=pr_body)
        assert (replay.status_code, replay.json()) == (201, posted.json())
    # A replay finds its ask and reads GitHub no second time.
    assert len(checked) == 1
    assert [source.kind for source in checked[0]["sources"]] == ["pull_request"]
    item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=posted.json()["id"])
    assert (item.work_kind, item.state, item.branch) == ("pr_fix", "draft", "fix/login")
    assert [(repo.resource_id, repo.base_branch) for repo in item.repositories] == [("alpha", "main")]
    with read_transaction(db_uri=factory_home.db_uri) as session:
        proposal = Proposal.model_validate(session.get(AskRow, posted.json()["proposal_ask_id"]).proposal)
    # Review's first launch takes the PR's branch through the branch route, as Build's does.
    assert (proposal.flow_agent, proposal.branch) == ("review", "fix/login")
    assert proposal.start_line.startswith(f"Review on work item {short_work_item_id(work_item_id=item.id)} (pr fix). ")
    assert "pr-fix and review-own-pr" in proposal.start_line


async def test_no_edit_makes_a_work_item_fix_my_pr_or_moves_it_off_its_pr(api, body, pr_body, factory_home, monkeypatch):  # noqa: F811
    with pytest.raises(PrFixNeedsStart):
        create_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=body["project_id"],
                         item=WorkItemCreate(title="t", work_kind="pr_fix"))
    draft = create_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=body["project_id"],
                             item=WorkItemCreate(title="t", work_kind="small_fix"))
    monkeypatch.setattr(start_box, "check_own_pr", lambda **kwargs: TARGET)
    async with api as client:
        path = f"{FACTORY_WORK_ITEMS_PATH}/{draft.id}"
        made = await client.patch(path, headers=START, json={"work_kind": "pr_fix"})
        assert (made.status_code, made.json()) == (409, {"error": "work_kind_fixed"})
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=pr_body)
        path = f"{FACTORY_WORK_ITEMS_PATH}/{posted.json()['id']}"
        moved = await client.patch(path, headers=START, json={"work_kind": "small_fix"})
        assert (moved.status_code, moved.json()) == (409, {"error": "work_kind_fixed"})
        other = await client.patch(path, headers=START, json={"repositories": [{"resource_id": "alpha", "base_branch": "staging"}]})
        assert (other.status_code, other.json()) == (409, {"error": "repositories_fixed"})


def test_a_coordinator_cant_propose_fix_my_pr(factory_home, factory_work_item_project):
    run_factory_migrations(db_uri=factory_home.db_uri)
    draft = create_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=factory_work_item_project,
                             item=WorkItemCreate(title="No kind yet"))
    with pytest.raises(ProposalRefused):
        propose_agent(
            db_uri=factory_home.db_uri, owner=OWNER, project_id=factory_work_item_project, proposed_by_session_id="coord",
            proposed_by_name="coord-alpha", proposal=AgentProposal(
                flow_agent="review", work_item_id=draft.id, work_kind="pr_fix", start_line="Review it.",
            ),
        )
    assert factory_home.rows(sql="SELECT count(*) FROM asks") == [(0,)]


@pytest.mark.parametrize(("kind", "writer"), [("small_fix", "build"), ("feature", "build"), ("debug", "debug"),
                                              ("pr_fix", "review")])
def test_a_send_back_runs_the_kinds_first_writer_again(kind, writer):
    assert first_writer(kind) == writer


def test_a_work_item_with_no_kind_has_no_first_writer_yet():
    with pytest.raises(HandoffError, match="invalid_argument"):
        first_writer(None)


@pytest.mark.parametrize(("kind", "shows"), [("pr_fix", True), ("small_fix", False), (None, False)])
def test_a_coordinators_review_proposal_shows_its_permission_line_only_as_fix_my_prs_first_agent(kind, shows):
    row = SimpleNamespace(kind="next_agent", work_item_id="item", project_id="project")
    proposal = Proposal(flow_agent="review", work_item_id="item", work_kind=kind, start_line="Review it.",
                        harness="claude_code", launch_mode="own_login", working_folder="", proposed_by_session_id="coord")
    assert _shows_permission_line(row=row, proposal=proposal, handoff=None, open_handoffs=set()) is shows
