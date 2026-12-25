"""Fix my PR's Review takes the PR's head branch in the user's checkout, against real Git repositories.

It creates the local branch at the PR's head, or fast-forwards it there, with no checkout. It refuses, and changes
nothing, when a folder has the branch checked out or when the branch has commits the PR lacks.
"""

from __future__ import annotations

import pytest

from cowork.factory import work_item_branch
from cowork.factory.event_stream import stream_position
from cowork.factory.work_item_contracts import RepositorySelection, WorkItemCreate
from cowork.factory.work_items import create_work_item_in_transaction, record_branch
from cowork.factory.write_path import write_transaction
from tests.factory.test_work_item_branch import api, git, local_branches, snapshot  # noqa: F401

HEAD = "fix/login"


def pr_item(api, *, repository: str = "server") -> str:  # noqa: F811
    """A Fix my PR work item as its Start makes it: the PR's repository from its base, and the PR's head named."""
    with write_transaction(db_uri=api.db_uri) as session:
        return create_work_item_in_transaction(
            session=session, owner_user_id="owner", project_id=api.project_id, branch=HEAD,
            item=WorkItemCreate(title="Fix my PR", work_kind="pr_fix",
                                repositories=[RepositorySelection(resource_id=repository, base_branch="main")]),
        ).id


def push_pr_commit(repo, text: str) -> str:
    """Commit on the PR's head branch in the seed clone, push it, and answer the commit."""
    if HEAD in local_branches(repo.seed):
        git(repo.seed, "checkout", "-q", HEAD)
    else:
        git(repo.seed, "checkout", "-q", "-b", HEAD, "main")
    (repo.seed / "login.py").write_text(text)
    git(repo.seed, "add", ".")
    git(repo.seed, "commit", "-q", "-m", text)
    git(repo.seed, "push", "-q", "origin", HEAD)
    return git(repo.seed, "rev-parse", HEAD)


def upstream(repo, name: str) -> str:
    return git(repo, "config", "--default", "", "--get", f"branch.{name}.merge")


def test_a_pr_branch_the_checkout_lacks_is_created_at_the_prs_head(api):  # noqa: F811
    server = api.repository("server")
    head = push_pr_commit(server, "fix one\n")
    before = snapshot(server.checkout)
    item = pr_item(api)

    [checked] = api.check(item, flow_agent="review").json()["repositories"]
    assert checked["state"] == "free"
    created = api.create(item, flow_agent="review")
    assert created.status_code == 200, created.text
    assert created.json() == {"branch": HEAD, "repositories": [
        {"resource_id": "server", "repo": "example/server", "state": "created", "git": None},
    ]}
    assert git(server.checkout, "rev-parse", HEAD) == head
    assert upstream(server.checkout, HEAD) == ""
    assert snapshot(server.checkout) == before
    recorded = api.item(item)
    assert recorded.branch == HEAD and recorded.repositories[0].branch_created_at is not None


def test_a_pr_branch_at_the_prs_head_is_taken_as_it_is(api):  # noqa: F811
    server = api.repository("server")
    head = push_pr_commit(server, "fix one\n")
    git(server.checkout, "fetch", "-q", "origin", f"{HEAD}:{HEAD}")
    item = pr_item(api)

    assert api.check(item, flow_agent="review").json()["repositories"][0]["state"] == "own"
    assert api.create(item, flow_agent="review").status_code == 200
    assert git(server.checkout, "rev-parse", HEAD) == head


def test_a_pr_branch_behind_the_pr_is_fast_forwarded(api):  # noqa: F811
    server = api.repository("server")
    older = push_pr_commit(server, "fix one\n")
    git(server.checkout, "fetch", "-q", "origin", f"{HEAD}:{HEAD}")
    head = push_pr_commit(server, "fix two\n")
    before = snapshot(server.checkout)
    item = pr_item(api)

    checked = api.check(item, flow_agent="review").json()
    assert (checked["startable"], checked["repositories"][0]["state"]) == (True, "behind")
    assert git(server.checkout, "rev-parse", HEAD) == older
    assert api.create(item, flow_agent="review").status_code == 200
    assert git(server.checkout, "rev-parse", HEAD) == head
    assert snapshot(server.checkout) == before


@pytest.mark.parametrize("held", ["checked_out", "diverged"])
def test_a_pr_branch_the_user_holds_keeps_review_from_starting_and_changes_nothing(api, held):  # noqa: F811
    server = api.repository("server")
    push_pr_commit(server, "fix one\n")
    git(server.checkout, "fetch", "-q", "origin", f"{HEAD}:{HEAD}")
    if held == "checked_out":
        git(server.checkout, "checkout", "-q", HEAD)
    else:
        git(server.checkout, "checkout", "-q", HEAD)
        (server.checkout / "mine.py").write_text("unpushed\n")
        git(server.checkout, "add", "mine.py")
        git(server.checkout, "commit", "-q", "-m", "unpushed")
        git(server.checkout, "checkout", "-q", "main")
    push_pr_commit(server, "fix two\n")
    before = {**snapshot(server.checkout), "pr_branch": git(server.checkout, "rev-parse", HEAD)}
    item = pr_item(api)

    checked = api.check(item, flow_agent="review").json()
    assert (checked["startable"], checked["repositories"][0]["state"]) == (False, held)
    position = stream_position(db_uri=api.db_uri)
    refused = api.create(item, flow_agent="review")
    assert refused.status_code == 409
    assert refused.json()["error"] == f"branch_{held}"
    assert {**snapshot(server.checkout), "pr_branch": git(server.checkout, "rev-parse", HEAD)} == before
    assert api.item(item).repositories[0].branch_created_at is None
    assert api.events_since(position) == []


def test_a_failed_record_removes_a_created_pr_branch(api, monkeypatch):  # noqa: F811
    server = api.repository("server")
    push_pr_commit(server, "fix one\n")
    item = pr_item(api)

    def locked(**_):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(work_item_branch, "record_branch", locked)
    assert api.create(item, flow_agent="review").status_code == 503
    assert HEAD not in local_branches(server.checkout)
    monkeypatch.setattr(work_item_branch, "record_branch", record_branch)
    assert api.create(item, flow_agent="review").status_code == 200
    assert HEAD in local_branches(server.checkout)


def test_a_failed_record_keeps_a_fast_forwarded_pr_branch(api, monkeypatch):  # noqa: F811
    server = api.repository("server")
    push_pr_commit(server, "fix one\n")
    git(server.checkout, "fetch", "-q", "origin", f"{HEAD}:{HEAD}")
    head = push_pr_commit(server, "fix two\n")
    item = pr_item(api)

    def locked(**_):
        raise RuntimeError("database is locked")

    monkeypatch.setattr(work_item_branch, "record_branch", locked)
    assert api.create(item, flow_agent="review").status_code == 503
    # The user's branch only moved along the PR, so it stays there rather than being deleted.
    assert git(server.checkout, "rev-parse", HEAD) == head


def test_review_on_another_kind_still_takes_no_branch(api):  # noqa: F811
    server = api.repository("server")
    before = local_branches(server.checkout)
    item = api.work_item()
    checked = api.check(item, flow_agent="review").json()
    assert (checked["startable"], checked["repositories"]) == (True, [])
    assert api.create(item, flow_agent="review").json() == {"branch": None, "repositories": []}
    assert local_branches(server.checkout) == before
