"""Recorded GitHub responses and a migrated work item for PR polling tests."""

from datetime import UTC, datetime, timedelta

import httpx
import pytest
from sqlmodel import delete, select

from cowork.coding.integrations import DeveloperIntegrationService
from cowork.factory import events as ev
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.measurement_rollups import get_work_item_rollup
from cowork.factory.models import FactoryWorkItemRepositoryRow, FactoryWorkItemRow
from cowork.factory.pr_provider import PRSnapshot
from cowork.factory.pr_worker import poll_prs_once
from cowork.factory.records import confirm_session_worktrees, launch_pick
from cowork.factory.work_item_contracts import ConfirmedWorktree, RepositorySelection
from cowork.factory.work_item_repositories import resolve_work_item_repositories
from cowork.factory.work_items import get_work_item, join_work_item, start_work_item
from cowork.factory.write_path import read_transaction, write_transaction


BRANCH = "work/feature"
START = datetime(2026, 11, 2, 9, tzinfo=UTC)


def minute(value):
    return START + timedelta(minutes=value)


class RecordedWork:
    accounts = {"alpha": "work", "beta": "personal", "external": "work"}

    def __init__(self, *, db_uri, project, item_id):
        self.db_uri, self.project, self.item_id = db_uri, project, item_id
        self.item_number = int(item_id.removeprefix("wi_"))
        self.snapshots: dict[tuple[str, int], PRSnapshot] = {}
        self.calls = []
        self.unavailable = set()
        self.unavailable_checks = set()

    def select_repositories(self, *resource_ids):
        """Write the selection as a PATCH would, with no branch made in any of
        them. The PATCH route refuses a selection once a branch exists, and
        these tests change it after the fixture's first Build."""
        with write_transaction(db_uri=self.db_uri) as session:
            repositories = resolve_work_item_repositories(
                session=session, project_id=self.project,
                selection=[RepositorySelection(resource_id=name) for name in resource_ids],
            )
            session.exec(delete(FactoryWorkItemRepositoryRow).where(
                FactoryWorkItemRepositoryRow.work_item_id == self.item_number,
            ))
            session.add_all([
                FactoryWorkItemRepositoryRow(work_item_id=self.item_number, position=position, **repository.model_dump())
                for position, repository in enumerate(repositories)
            ])

    def start_build(self, *, name="build", created=0):
        start_work_item(db_uri=self.db_uri, owner_user_id="owner", work_item_id=self.item_id, session_id=name,
                        flow_step="build", launch_id=f"launch-{name}", start_line="Build the feature")
        self.create_branch(created=created)
        self.launch(name=name, started=created + 1, effective=created + 2, flow_agent="build")

    def create_branch(self, *, created):
        with write_transaction(db_uri=self.db_uri) as session:
            session.get(FactoryWorkItemRow, self.item_number).branch = BRANCH
            for row in session.exec(select(FactoryWorkItemRepositoryRow).where(
                FactoryWorkItemRepositoryRow.work_item_id == self.item_number
            )):
                row.branch_created_at = minute(created)

    def launch(self, *, name, started, effective, flow_agent="review"):
        join_work_item(db_uri=self.db_uri, owner_user_id="owner", work_item_id=self.item_id, session_id=name)
        pick = ev.HarnessPick(harness="claude_code", mode="manual", launch_mode="own_login")
        append_event(db_uri=self.db_uri, event=ev.SessionLaunching(
            user_id="owner", project_id=self.project, work_item_id=self.item_id, session_id=name,
            harness="claude_code", source="launcher", at=minute(started), data=ev.SessionLaunchingData(
                name=name, flow_agent=flow_agent, mode="manual",
                started_by="user", launch=launch_pick(launched=pick),
            ),
        ))
        with write_transaction(db_uri=self.db_uri) as session:
            confirm_session_worktrees(
                session=session, owner_user_id="owner", project_id=self.project, work_item_id=self.item_id,
                session_id=name, assignments=[
                    ConfirmedWorktree(repo=f"acme/{repo}", branch=BRANCH, confirmed_at=minute(effective))
                    for repo in ("alpha", "beta")
                ],
            )

    def pull(self, *, repo, number, opened, state="draft", changed=None, branch=BRANCH, head=None, ci="none", checked=None):
        changed = opened if changed is None else changed
        self.snapshots[repo, number] = PRSnapshot(
            repo=f"acme/{repo}", number=number, head_sha=head or f"{number:040x}", branch=branch, state=state,
            opened_at=minute(opened), updated_at=minute(changed), ci=ci, ci_updated_at=minute(checked or changed),
            merged_at=minute(changed) if state == "merged" else None,
            closed_at=minute(changed) if state in {"closed", "merged"} else None,
        )

    def integrations(self, scope):
        service = DeveloperIntegrationService(scope, transport=httpx.MockTransport(self.respond))
        service.connections.runtime_fields = lambda provider, name: {"access_token": f"{name}-fixture"}
        service.connections.list = lambda: pytest.fail("The worker must use the bound account")
        return service

    def respond(self, request):
        assert request.method == "GET" and request.url.host == "api.github.com"
        prefix, org, repo, *path = request.url.path.strip("/").split("/")
        assert (prefix, org) == ("repos", "acme")
        token = request.headers["Authorization"]
        assert token == f"Bearer {self.accounts[repo]}-fixture"
        self.calls.append((repo, tuple(path), token))
        if repo in self.unavailable:
            return httpx.Response(503)
        rows = [pr for (name, _), pr in self.snapshots.items() if name == repo]
        if path == ["pulls"]:
            assert request.url.params["state"] == "all"
            head = request.url.params["head"]
            return httpx.Response(200, json=[self.payload(pr) for pr in rows if head == f"acme:{pr.branch}"])
        if path[0] == "pulls":
            return httpx.Response(200, json=self.payload(self.snapshots[repo, int(path[1])]))
        assert path[0] == "commits"
        pr = next(pr for pr in rows if pr.head_sha == path[1])
        if path[2] == "status":
            return httpx.Response(200, json={"total_count": 0, "statuses": []})
        assert path[2] == "check-runs"
        if repo in self.unavailable_checks:
            return httpx.Response(503)
        checks = [] if pr.ci == "none" else [{
            "name": "lint", "status": "in_progress" if pr.ci == "pending" else "completed",
            "conclusion": "failure" if pr.ci == "failing" else "success", "updated_at": pr.ci_updated_at.isoformat(),
        }]
        return httpx.Response(200, json={"total_count": len(checks), "check_runs": checks})

    @staticmethod
    def payload(pr):
        return {
            "number": pr.number, "html_url": f"https://github.com/{pr.repo}/pull/{pr.number}",
            "head": {"repo": {"full_name": pr.repo}, "ref": pr.branch, "sha": pr.head_sha},
            "state": "closed" if pr.closed_at else "open", "draft": pr.state == "draft",
            "created_at": pr.opened_at.isoformat(), "updated_at": pr.updated_at.isoformat(),
            "closed_at": pr.closed_at.isoformat() if pr.closed_at else None,
            "merged_at": pr.merged_at.isoformat() if pr.merged_at else None,
            "title": "private pull title", "body": "private pull body",
        }

    def poll(self):
        poll_prs_once(db_uri=self.db_uri)

    def links(self):
        item = get_work_item(db_uri=self.db_uri, owner_user_id="owner", work_item_id=self.item_id)
        return {(pr.repo, pr.number): (pr.session_id, pr.state, pr.linked_by) for pr in item.prs}

    def events(self, kind):
        return [event for event in events_after(db_uri=self.db_uri, after=0) if event.kind == kind]

    def outcome(self):
        with read_transaction(db_uri=self.db_uri) as session:
            rollup = get_work_item_rollup(session=session, work_item_id=self.item_id)
            return rollup.outcome, rollup.finished_at
