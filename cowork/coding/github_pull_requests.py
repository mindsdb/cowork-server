from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal

import httpx

from cowork.coding.github_review_threads import read_unresolved_threads
from cowork.coding.project_models import (
    PullRequestAnnotation,
    PullRequestCheck,
    PullRequestFeedback,
    PullRequestStatus,
    UnresolvedReviewThread,
)
from cowork.coding.workspace import WorkspaceError

Request = Callable[..., httpx.Response]


class GitHubPullRequests:
    """A repository-scoped GitHub pull-request lifecycle client."""

    def __init__(
        self,
        request: Request,
        *,
        api: str,
        token: str,
        host: str,
        owner: str,
        repository: str,
        number: str,
        url: str,
    ) -> None:
        self._request = request
        self._api = api
        self._token = token
        self._host = host
        self._owner = owner
        self._repository = repository
        self._number = number
        self._url = url
        self._headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
        }

    def status(self, *, include_details: bool = True) -> PullRequestStatus:
        pull = self._request("GET", self._pull_url, headers=self._headers).json()
        head = str((pull.get("head") or {}).get("sha") or "")
        review_items, review_unavailable = self._status_items(f"{self._pull_url}/reviews", complete=not include_details)
        unavailable = ["review status"] if review_unavailable else []
        feedback = []
        author = None
        unresolved_threads = []
        if include_details:
            comments, comments_unavailable = self._optional_json(
                f"{self._pull_url}/comments",
                params={"per_page": 100},
            )
            threads, threads_unavailable = self._review_threads()
            feedback = self._feedback(review_items, comments if isinstance(comments, list) else [], threads)
            if comments_unavailable:
                unavailable.append("review comments")
            if threads_unavailable:
                unavailable.append("review threads")
        else:
            actor = pull["user"]
            author = actor["login"] if actor is not None else None
            unresolved_threads = read_unresolved_threads(
                graphql=self._graphql, owner=self._owner, repository=self._repository, number=int(self._number),
            )
        checks: dict[str, Any] = {}
        combined: dict[str, Any] = {}
        if head:
            runs, missing = self._status_items(
                f"{self._repo_url}/commits/{head}/check-runs", complete=not include_details, key="check_runs",
            )
            checks = {"check_runs": runs}
            if missing:
                unavailable.append("check runs")
            combined_payload, missing = self._optional_json(
                f"{self._repo_url}/commits/{head}/status",
            )
            combined = combined_payload if isinstance(combined_payload, dict) else {}
            if missing or not isinstance(combined_payload, dict):
                unavailable.append("commit status")
        else:
            unavailable.append("head commit")

        return PullRequestStatus(
            state=self._state(pull),
            author=author,
            unresolved_threads=unresolved_threads,
            head_branch=str((pull.get("head") or {}).get("ref") or ""),
            head_repository=((pull.get("head") or {}).get("repo") or {}).get("full_name") or None,
            base_branch=str((pull.get("base") or {}).get("ref") or ""),
            reviews=[
                {"author": str((item.get("user") or {}).get("login") or ""), "state": str(item.get("state") or "").lower()}
                for item in review_items if isinstance(item, dict)
            ],
            review_state=self._review_state(review_items),
            ci_state=self.ci_state(checks=checks, combined=combined),
            number=int(self._number),
            title=str(pull.get("title") or ""),
            url=str(pull.get("html_url") or self._url),
            updated_at=str(pull.get("updated_at") or datetime.now(UTC).isoformat()),
            checks=self._checks(checks, combined) if include_details else [],
            feedback=feedback,
            detail=f"Could not load {', '.join(unavailable)}" if unavailable else "",
        )

    def mark_ready(self) -> PullRequestStatus:
        pull = self._request("GET", self._pull_url, headers=self._headers).json()
        node_id = str(pull.get("node_id") or "")
        if not node_id:
            raise WorkspaceError("GitHub did not return the pull request identity")
        graph_url = (
            "https://api.github.com/graphql"
            if self._host == "github.com"
            else f"https://{self._host}/api/graphql"
        )
        payload = self._request(
            "POST",
            graph_url,
            headers={
                "Authorization": f"Bearer {self._token}",
                "Content-Type": "application/json",
            },
            json={
                "query": (
                    "mutation CodeReady($id: ID!) { "
                    "markPullRequestReadyForReview(input: {pullRequestId: $id}) "
                    "{ pullRequest { id } } }"
                ),
                "variables": {"id": node_id},
            },
        ).json()
        if payload.get("errors"):
            message = payload["errors"][0].get("message") or "GitHub could not mark this pull request ready"
            raise WorkspaceError(str(message))
        return self.status()

    def merge(self) -> PullRequestStatus:
        payload = self._request(
            "PUT",
            f"{self._pull_url}/merge",
            headers=self._headers,
            json={},
        ).json()
        if not payload.get("merged"):
            raise WorkspaceError(str(payload.get("message") or "GitHub could not merge this pull request"))
        return self.status()

    def resolve_thread(self, thread_id: str) -> PullRequestStatus:
        self.resolve(thread_id)
        return self.status()

    def resolve(self, thread_id: str) -> None:
        """Resolve one review thread, or raise ``WorkspaceError`` when GitHub didn't."""
        payload = self._graphql(
            "mutation CodeResolve($thread: ID!) { "
            "resolveReviewThread(input: {threadId: $thread}) { thread { id isResolved } } }",
            {"thread": thread_id},
        )
        resolved = ((payload.get("data") or {}).get("resolveReviewThread") or {}).get("thread") or {}
        if not resolved.get("isResolved"):
            raise WorkspaceError("GitHub did not resolve this review thread")

    def unresolved_threads(self) -> list[UnresolvedReviewThread]:
        """Every open review thread on the PR, each with its comments, read whole or not at all."""
        return read_unresolved_threads(
            graphql=self._graphql, owner=self._owner, repository=self._repository, number=int(self._number),
        )

    def request_reviewers(self, *, reviewers: list[str], team_reviewers: list[str]) -> None:
        """Ask the named people and teams to review the PR. GitHub notifies each of them."""
        self._request(
            "POST", f"{self._pull_url}/requested_reviewers", headers=self._headers,
            json={"reviewers": reviewers, "team_reviewers": team_reviewers},
        )

    def reply(self, *, comment_id: int, body: str) -> str:
        """Reply in the thread that ``comment_id`` opened, and return the reply's page."""
        payload = self._request(
            "POST", f"{self._pull_url}/comments/{comment_id}/replies", headers=self._headers, json={"body": body},
        ).json()
        url = payload.get("html_url") if isinstance(payload, dict) else None
        if not isinstance(url, str) or not url:
            raise WorkspaceError("GitHub did not return the reply")
        return url

    @property
    def url(self) -> str:
        """The PR's page on GitHub."""
        return self._url

    @property
    def _repo_url(self) -> str:
        return f"{self._api}/repos/{self._owner}/{self._repository}"

    @property
    def _pull_url(self) -> str:
        return f"{self._repo_url}/pulls/{self._number}"

    def _optional_json(self, url: str, **kwargs: Any) -> tuple[Any, bool]:
        try:
            return self._request("GET", url, headers=self._headers, **kwargs).json(), False
        except WorkspaceError:
            return {}, True

    def _status_items(self, url: str, *, complete: bool, key: str | None = None) -> tuple[list, bool]:
        items = []
        # Bound the summary to 1,000 records per collection and report oversized results as incomplete.
        for page in range(1, 11):
            params = {"per_page": 100}
            if page > 1:
                params["page"] = page
            try:
                response = self._request("GET", url, headers=self._headers, params=params)
                payload = response.json()
            except WorkspaceError:
                return items, True
            if key is not None and not isinstance(payload, dict):
                return items, True
            rows = payload.get(key) if key is not None else payload
            if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
                return items, True
            items.extend(rows)
            more = "next" in response.links or (key is not None and payload.get("total_count", 0) > len(items))
            if not complete or not more:
                return items, False
            if not rows:
                break
        return items, True

    def _graphql(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        # Derive the GraphQL endpoint from the selected API, including an Enterprise port.
        graph_url = f"{self._api.removesuffix('/v3')}/graphql"
        payload = self._request(
            "POST",
            graph_url,
            headers={"Authorization": f"Bearer {self._token}", "Content-Type": "application/json"},
            json={"query": query, "variables": variables},
        ).json()
        if payload.get("errors"):
            raise WorkspaceError(str(payload["errors"][0].get("message") or "GitHub GraphQL request failed"))
        return payload

    def _review_threads(self) -> tuple[list[dict[str, Any]], bool]:
        try:
            payload = self._graphql(
                "query CodeThreads($owner: String!, $repository: String!, $number: Int!) { "
                "repository(owner: $owner, name: $repository) { pullRequest(number: $number) { "
                "reviewThreads(first: 100) { nodes { id isResolved isOutdated path line comments(first: 100) { "
                "nodes { databaseId author { login } body url createdAt } } } } } } }",
                {"owner": self._owner, "repository": self._repository, "number": int(self._number)},
            )
        except WorkspaceError:
            return [], True
        pull = (((payload.get("data") or {}).get("repository") or {}).get("pullRequest") or {})
        nodes = ((pull.get("reviewThreads") or {}).get("nodes") or [])
        return [item for item in nodes if isinstance(item, dict)], False

    @staticmethod
    def _state(payload: dict[str, Any]) -> str:
        if payload.get("merged") or payload.get("merged_at"):
            return "merged"
        if payload.get("draft"):
            return "draft"
        return "closed" if payload.get("state") == "closed" else "open"

    @staticmethod
    def _review_state(reviews: list[dict[str, Any]]) -> str:
        latest: dict[str, str] = {}
        for review in reviews:
            actor = str((review.get("user") or {}).get("login") or review.get("id") or "")
            state = str(review.get("state") or "").upper()
            if actor and state in {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}:
                latest[actor] = state
        if "CHANGES_REQUESTED" in latest.values():
            return "changes_requested"
        if "APPROVED" in latest.values():
            return "approved"
        return "pending" if reviews else "none"

    @staticmethod
    def ci_state(*, checks: dict[str, Any], combined: dict[str, Any]) -> Literal["passing", "failing", "pending", "none"]:
        runs = checks.get("check_runs") if isinstance(checks, dict) else []
        runs = runs if isinstance(runs, list) else []
        statuses = combined.get("statuses") if isinstance(combined, dict) else []
        has_status = isinstance(statuses, list) and bool(statuses)
        combined_state = str(combined.get("state") or "").lower() if has_status else ""
        states = [
            GitHubPullRequests.check_state(status=item.get("status"), conclusion=item.get("conclusion"))
            for item in runs if isinstance(item, dict)
        ]
        if combined_state in {"failure", "error"} or "failing" in states:
            return "failing"
        if (has_status and combined_state != "success") or "pending" in states or len(states) != len(runs):
            return "pending"
        if runs or combined_state:
            return "passing"
        return "none"

    @staticmethod
    def check_state(*, status: object, conclusion: object) -> Literal["pending", "passing", "neutral", "failing"]:
        if status != "completed":
            return "pending"
        if conclusion in {"success", "skipped"}:
            return "passing"
        return "neutral" if conclusion == "neutral" else "failing"

    def _checks(self, checks: dict[str, Any], combined: dict[str, Any]) -> list[PullRequestCheck]:
        result: list[PullRequestCheck] = []
        for item in checks.get("check_runs", []) if isinstance(checks, dict) else []:
            if not isinstance(item, dict):
                continue
            # Delivery displays check labels case-insensitively. The aggregate uses GitHub's raw states.
            state = self.check_state(
                status=str(item.get("status") or "").lower(),
                conclusion=str(item.get("conclusion") or "").lower(),
            )
            output = item.get("output") if isinstance(item.get("output"), dict) else {}
            annotations = self._annotations(item) if state == "failing" else []
            result.append(PullRequestCheck(
                id=str(item.get("id") or ""),
                name=str(item.get("name") or "GitHub check"),
                state=state,
                url=str(item.get("details_url") or item.get("html_url") or ""),
                detail="\n\n".join(
                    str(output.get(key) or "").strip()
                    for key in ("title", "summary", "text")
                    if str(output.get(key) or "").strip()
                )[:20_000],
                annotations=annotations,
            ))
        for item in combined.get("statuses", []) if isinstance(combined, dict) else []:
            if not isinstance(item, dict):
                continue
            status = str(item.get("state") or "").lower()
            state = "passing" if status == "success" else "pending" if status in {"pending", "queued"} else "failing"
            result.append(PullRequestCheck(
                name=str(item.get("context") or "Commit status"),
                state=state,
                url=str(item.get("target_url") or ""),
            ))
        return result[:200]

    def _annotations(self, run: dict[str, Any]) -> list[PullRequestAnnotation]:
        count = int(((run.get("output") or {}).get("annotations_count") or 0))
        run_id = str(run.get("id") or "")
        if not count or not run_id:
            return []
        payload, unavailable = self._optional_json(
            f"{self._repo_url}/check-runs/{run_id}/annotations",
            params={"per_page": min(count, 50)},
        )
        if unavailable or not isinstance(payload, list):
            return []
        return [
            PullRequestAnnotation(
                path=str(item.get("path") or ""),
                start_line=item.get("start_line") if isinstance(item.get("start_line"), int) else None,
                end_line=item.get("end_line") if isinstance(item.get("end_line"), int) else None,
                level=str(item.get("annotation_level") or "notice"),
                title=str(item.get("title") or ""),
                message=str(item.get("message") or item.get("raw_details") or "")[:20_000],
            )
            for item in payload[:50]
            if isinstance(item, dict)
        ]

    @staticmethod
    def _feedback(
        reviews: list[dict[str, Any]],
        comments: list[dict[str, Any]],
        threads: list[dict[str, Any]],
    ) -> list[PullRequestFeedback]:
        result = [
            PullRequestFeedback(
                id=str(item.get("id") or ""),
                author=str((item.get("user") or {}).get("login") or ""),
                state=str(item.get("state") or "commented").lower(),
                body=str(item.get("body") or "")[:20_000],
                url=str(item.get("html_url") or ""),
                created_at=str(item.get("submitted_at") or ""),
            )
            for item in reviews
            if isinstance(item, dict) and (
                item.get("body") or str(item.get("state") or "").upper() == "CHANGES_REQUESTED"
            )
        ]
        if threads:
            for thread in threads:
                thread_comments = ((thread.get("comments") or {}).get("nodes") or [])
                comment = next((item for item in reversed(thread_comments) if isinstance(item, dict)), {})
                if not comment:
                    continue
                result.append(PullRequestFeedback(
                    id=str(comment.get("databaseId") or thread.get("id") or ""),
                    author=str((comment.get("author") or {}).get("login") or ""),
                    body=str(comment.get("body") or "")[:20_000],
                    url=str(comment.get("url") or ""),
                    path=str(thread.get("path") or ""),
                    line=thread.get("line") if isinstance(thread.get("line"), int) else None,
                    created_at=str(comment.get("createdAt") or ""),
                    thread_id=str(thread.get("id") or ""),
                    resolved=bool(thread.get("isResolved")),
                    outdated=bool(thread.get("isOutdated")),
                ))
        else:
            result.extend(
                PullRequestFeedback(
                    id=str(item.get("id") or ""),
                    author=str((item.get("user") or {}).get("login") or ""),
                    body=str(item.get("body") or "")[:20_000],
                    url=str(item.get("html_url") or ""),
                    path=str(item.get("path") or ""),
                    created_at=str(item.get("created_at") or ""),
                )
                for item in comments
                if isinstance(item, dict) and item.get("body")
            )
        return result[:200]
