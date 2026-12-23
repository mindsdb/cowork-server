"""Select a ticket or project for a Library document in the project's connected Linear team."""

from typing import Any, Literal
from urllib.parse import urlsplit
from uuid import UUID

from pydantic import BaseModel

from cowork.coding.integrations import LinkedFileTooLarge
from cowork.coding.project_models import CodeProject
from cowork.factory.connector_reads import _PROVIDER_ERRORS, linear_issue_team
from cowork.factory.linear_contracts import LinearRefusal
from cowork.factory.linear_documents import DocumentProvider
from cowork.factory.linear_provider import _refuses_unexpected_replies
from cowork.factory.work_item_contracts import SourceLink

TargetKind = Literal["issue", "project"]


class _Container(BaseModel):
    kind: TargetKind
    ref: str
    id: str
    label: str
    url: str


class LibraryLinearTarget(_Container):
    status: str | None = None


class LibraryLinearIdentity(_Container):
    workspace_id: str
    viewer_id: str


_TARGETS = """
query FactoryLibraryDocumentTargets(
    $team: String!, $issues: IssueFilter!, $projects: ProjectFilter!, $first: Int!,
    $includeIssues: Boolean!, $includeProjects: Boolean!
) {
  viewer { id organization { id } }
  teams(first: 1, filter: {key: {eq: $team}}) {
    nodes {
      key
      issues(first: $first, filter: $issues) @include(if: $includeIssues) {
        nodes { id identifier title url archivedAt trashed team { key } state { name } }
      }
      projects(first: $first, filter: $projects) @include(if: $includeProjects) {
        nodes { id name url archivedAt trashed }
      }
    }
  }
}
"""


class LibraryDocumentProvider(DocumentProvider):
    def __init__(self, *, project: CodeProject, connection: str, team: str, sources: list[SourceLink],
                 target_kind: TargetKind = "issue"):
        super().__init__(project=project, connection=connection, team=team, sources=sources)
        self.container_kind = target_kind

    def read_image(self, *, url: str, max_bytes: int) -> bytes:
        """The bytes of an image Linear stores. ``too_large`` stays true, and ``image_unavailable`` may pass."""
        try:
            read = self.integrations.pin_project_linear_image(project=self.project, connection_name=self.connection)
            return read(url=url, max_bytes=max_bytes)
        except LinkedFileTooLarge:
            raise LinearRefusal("too_large") from None
        except _PROVIDER_ERRORS:
            raise LinearRefusal("image_unavailable") from None

    def _targets(self, *, issues: dict, projects: dict, first: int,
                 kind: TargetKind | None = None) -> tuple[dict[str, Any], list[LibraryLinearTarget]]:
        data = self._query(_TARGETS, team=self.team, issues=issues, projects=projects, first=first,
                           includeIssues=kind != "project", includeProjects=kind != "issue")
        teams = data["teams"]["nodes"]
        if len(teams) != 1 or teams[0]["key"] != self.team:
            raise LinearRefusal("team_unknown")
        team = teams[0]
        targets: list[LibraryLinearTarget] = []
        for container in ("issue", "project"):
            if kind is not None and kind != container:
                continue
            for row in team[container + "s"]["nodes"]:
                if row["archivedAt"] or row["trashed"]:
                    continue
                if container == "issue" and row["team"]["key"] != self.team:
                    raise LinearRefusal("out_of_scope")
                url = urlsplit(row["url"])
                if url.scheme != "https" or url.netloc != "linear.app":
                    raise LinearRefusal("out_of_scope")
                label = f'{row["identifier"]} · {row["title"]}' if container == "issue" else row["name"]
                targets.append(LibraryLinearTarget(kind=container, ref=row["id"], id=row["id"],
                                                   label=label, url=row["url"],
                                                   status=row["state"]["name"] if container == "issue" else None))
        return data["viewer"], targets

    @_refuses_unexpected_replies
    def search_targets(self, *, query: str) -> list[LibraryLinearTarget]:
        term = query.strip()
        issues = {"title": {"containsIgnoreCase": term}} if term else {}
        projects = {"name": {"containsIgnoreCase": term}} if term else {}
        if linear_issue_team(identifier=term.upper()) == self.team:
            number = int(term.rpartition("-")[2])
            if number <= 2**53 - 1:  # Linear exposes issue numbers as double-precision values.
                issues = {"or": [issues, {"number": {"eq": number}}]}
        _, targets = self._targets(issues=issues, projects=projects, first=15)
        return targets

    @_refuses_unexpected_replies
    def identify_target(self, *, kind: TargetKind, ref: str) -> LibraryLinearIdentity:
        try:
            key = str(UUID(ref))
        except ValueError:
            raise LinearRefusal("out_of_scope") from None
        match = {"id": {"eq": key}}
        viewer, rows = self._targets(issues=match, projects=match, first=1, kind=kind)
        if len(rows) != 1 or rows[0].id != key:
            raise LinearRefusal("out_of_scope")
        return LibraryLinearIdentity(**rows[0].model_dump(exclude={"status"}), workspace_id=viewer["organization"]["id"],
                                     viewer_id=viewer["id"])
