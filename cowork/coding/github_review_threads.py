"""Read the discussions on a Project PR that still need a disposition."""

import json
from collections.abc import Callable, Iterator
from typing import Any

from cowork.coding.project_models import ReviewThreadComment, UnresolvedReviewThread
from cowork.coding.workspace import WorkspaceError

_COMMENT_FIELDS = "nodes { id fullDatabaseId author { login } body url } pageInfo { endCursor hasNextPage }"
_THREADS_QUERY = """
query FactoryReviewThreads($owner: String!, $repository: String!, $number: Int!, $after: String) {
  repository(owner: $owner, name: $repository) { pullRequest(number: $number) {
    reviewThreads(first: 25, after: $after) {
      pageInfo { endCursor hasNextPage }
      nodes { id isResolved isOutdated path line comments(first: 20) { %s } }
    }
  } }
}
""" % _COMMENT_FIELDS
_COMMENTS_QUERY = """
query FactoryReviewComments($thread: ID!, $after: String!) {
  node(id: $thread) { ... on PullRequestReviewThread { comments(first: 100, after: $after) { %s } } }
}
""" % _COMMENT_FIELDS

# As with the issue reader, leave space for the MCP envelope and the PR's other summary fields.
_MAX_DISCUSSION_BYTES = 4 * 1024 * 1024 - 128 * 1024
_MAX_GRAPHQL_PAGES = 100


def _nodes(*, first: dict, next_page: Callable[[str], dict]) -> Iterator[dict]:
    page = first
    cursors = set()
    while True:
        nodes = page["nodes"]
        if not isinstance(nodes, list):
            raise ValueError("Invalid review connection")
        yield from nodes
        info = page["pageInfo"]
        if info["hasNextPage"] is False:
            return
        cursor = info["endCursor"]
        if info["hasNextPage"] is not True or not nodes or not isinstance(cursor, str) or not cursor or cursor in cursors:
            raise ValueError("Incomplete review connection")
        cursors.add(cursor)
        page = next_page(cursor)


def read_unresolved_threads(
    *, graphql: Callable[[str, dict[str, Any]], dict], owner: str, repository: str, number: int,
) -> list[UnresolvedReviewThread]:
    """Return complete open discussions or let the Factory connector report provider_unavailable."""
    pages_left = _MAX_GRAPHQL_PAGES
    bytes_left = _MAX_DISCUSSION_BYTES

    def query(document: str, variables: dict) -> dict:
        nonlocal pages_left
        if not pages_left:
            raise WorkspaceError("Review discussions exceed the read limit")
        pages_left -= 1
        return graphql(document, variables)["data"]

    def threads(after: str | None) -> dict:
        data = query(_THREADS_QUERY, {"owner": owner, "repository": repository, "number": number, "after": after})
        return data["repository"]["pullRequest"]["reviewThreads"]

    result = []
    for node in _nodes(first=threads(None), next_page=threads):
        if node["isResolved"] is True:
            continue
        if node["isResolved"] is not False:
            raise ValueError("Missing review thread resolution")
        thread_id = node["id"]

        def replies(after: str, thread: str = thread_id) -> dict:
            return query(_COMMENTS_QUERY, {"thread": thread, "after": after})["node"]["comments"]

        comments = []
        for raw in _nodes(first=node["comments"], next_page=replies):
            comment = ReviewThreadComment(
                id=raw["id"], database_id=raw["fullDatabaseId"], body=raw["body"], url=raw["url"],
                author=raw["author"]["login"] if raw["author"] is not None else None,
            )
            # MCP wraps a JSON string in JSON. Count escaped text before retaining the discussion.
            bytes_left -= len(json.dumps(json.dumps(comment.model_dump()))) + 2
            if bytes_left < 0:
                raise WorkspaceError("Review discussions exceed the response limit")
            comments.append(comment)
        thread = UnresolvedReviewThread(
            id=thread_id, path=node["path"], line=node["line"], outdated=node["isOutdated"], comments=comments,
        )
        bytes_left -= len(json.dumps(json.dumps(thread.model_dump(exclude={"comments"})))) + 16
        if bytes_left < 0:
            raise WorkspaceError("Review discussions exceed the response limit")
        result.append(thread)
    return result
