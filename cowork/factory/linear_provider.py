"""Linear mutations for an approved work-item write, through the Project's selected connection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel

from cowork.coding.integrations import DeveloperIntegrationService
from cowork.coding.project_models import CodeProject
from cowork.coding.work_discovery import ProjectSourceOutOfScope, linear_issue_link
from cowork.coding.workspace import WorkspaceError
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.connector_reads import linear_issue_team, linear_team_refusal
from cowork.factory.linear_contracts import LinearChange, LinearRefusal, LinearUpdateInput, RelationEdit
from cowork.factory.work_item_contracts import SourceLink


class _Named(BaseModel):
    id: str
    name: str


class _Team(BaseModel):
    id: str
    key: str


class _Issue(BaseModel):
    id: str
    identifier: str
    url: str
    team: _Team
    title: str
    priority: int
    description: str | None
    state: _Named
    parent: dict[str, str] | None

    def source(self) -> SourceLink:
        if not linear_issue_link(self.url, self.identifier):
            raise LinearRefusal("linear_failed: Linear returned an invalid issue link")
        return SourceLink(provider="linear", ref=self.identifier, url=self.url)


_ISSUE_FIELDS = "id identifier url title priority description state { id name } team { id key } parent { id }"
_ISSUES = """
query FactoryLinearIssues($filter: IssueFilter!) {
  issues(filter: $filter, first: 1) { nodes { %s } }
}
""" % _ISSUE_FIELDS
_CREATE = """
mutation FactoryLinearCreate($input: IssueCreateInput!) {
  issueCreate(input: $input) { success issue { %s } }
}
""" % _ISSUE_FIELDS
_UPDATE = """
mutation FactoryLinearUpdate($id: String!, $input: IssueUpdateInput!) {
  issueUpdate(id: $id, input: $input) { success }
}
"""
_ADD_RELATION = """
mutation FactoryLinearAddRelation($input: IssueRelationCreateInput!) {
  issueRelationCreate(input: $input) { success }
}
"""
_REMOVE_RELATION = """
mutation FactoryLinearRemoveRelation($id: String!) { issueRelationDelete(id: $id) { success } }
"""


@dataclass(frozen=True)
class _Relation:
    left: _Issue
    right: _Issue
    kind: Literal["blocks", "related"]
    existing_id: str | None

    @property
    def text(self) -> str:
        verb = "blocks" if self.kind == "blocks" else "relates to"
        return f"{self.left.identifier} {verb} {self.right.identifier}"


class LinearProvider:
    def __init__(self, project: CodeProject, connection: str, team: str, sources: list[SourceLink]):
        self.project = project
        self.connection = connection
        self.team = team
        self.sources = [source for source in sources if source.provider == "linear"]
        self.integrations = DeveloperIntegrationService(LOCAL_SCOPE)

    def __enter__(self) -> LinearProvider:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.integrations.close()

    def _query(self, query: str, **variables: Any) -> dict[str, Any]:
        try:
            return self.integrations.project_linear_graphql(
                project=self.project, connection_name=self.connection, query=query, variables=variables,
            )
        except ProjectSourceOutOfScope:
            raise LinearRefusal("out_of_scope") from None
        except (WorkspaceError, ValueError) as exc:
            raise LinearRefusal(f"linear_failed: {exc}") from None

    def _find(self, ref: str) -> _Issue | None:
        issue_team = linear_issue_team(ref)
        if issue_team is not None:
            if issue_team != self.team:
                raise LinearRefusal(linear_team_refusal(self.team))
            match = {"number": {"eq": int(ref.rsplit("-", 1)[1])}}
        else:
            try:
                uuid = str(UUID(ref))
            except ValueError:
                raise LinearRefusal("out_of_scope") from None
            match = {"id": {"eq": uuid}}
        nodes = self._query(_ISSUES, filter={"team": {"key": {"eq": self.team}}, **match})["issues"]["nodes"]
        if not nodes:
            return None
        issue = _Issue.model_validate(nodes[0])
        if issue.team.key != self.team or ref not in (issue.id, issue.identifier):
            raise LinearRefusal("out_of_scope")
        return issue

    def _issue(self, ref: str) -> _Issue:
        found = self._find(ref)
        if found is None:
            raise LinearRefusal("out_of_scope")
        return found

    def _linked_issue(self, ref: str) -> _Issue:
        """The same team key and issue number can exist in two Linear workspaces."""
        issue = self._issue(ref)
        link = linear_issue_link(issue.url, issue.identifier)
        if not link:
            raise LinearRefusal("out_of_scope")
        matches = [source for source in self.sources if source.ref.casefold() == issue.identifier.casefold()]
        if matches:
            if any(linear_issue_link(source.url, source.ref) == link for source in matches):
                return issue
        else:
            # Older part rows store just a ticket_ref. Their parent identifies the work item's workspace.
            for source in self.sources:
                parent_link = linear_issue_link(source.url, source.ref)
                if parent_link and parent_link.rsplit("/issue/", 1)[0] == link.rsplit("/issue/", 1)[0]:
                    return issue
        raise LinearRefusal("out_of_scope")

    def _mutate(self, query: str, name: str, **variables: Any) -> dict[str, Any]:
        answer = self._query(query, **variables).get(name)
        if not isinstance(answer, dict) or answer.get("success") is not True:
            raise LinearRefusal("linear_failed: Linear did not confirm the write")
        return answer

    def reserved(self, id: str) -> SourceLink | None:
        """The issue that a create at the reserved UUID ``id`` left in this team, or None."""
        issue = self._find(id)
        return issue.source() if issue is not None else None

    def create(self, *, id: str, title: str, description: str, priority: int, parent: str | None) -> SourceLink:
        """Reuse a reserved issue UUID if the response or local receipt was lost after creation."""
        parent_id = self._linked_issue(parent).id if parent else None
        existing = self._find(id)
        if existing is not None:
            if (existing.parent or {}).get("id") != parent_id:
                raise LinearRefusal("out_of_scope")
            if (existing.title, existing.description or "", existing.priority) != (title, description, priority):
                raise LinearRefusal("go_changed")
            return existing.source()
        teams = self._query(
            "query FactoryLinearTeam($key: String!) { teams(first: 1, filter: {key: {eq: $key}}) { nodes { id key } } }",
            key=self.team,
        )["teams"]["nodes"]
        if len(teams) != 1 or teams[0]["key"] != self.team:
            raise LinearRefusal("out_of_scope")
        fields = {"id": id, "teamId": teams[0]["id"], "title": title, "description": description, "priority": priority}
        if parent_id:
            fields["parentId"] = parent_id
        result = self._mutate(_CREATE, "issueCreate", input=fields)
        created = _Issue.model_validate(result["issue"])
        if created.id != id or created.team.key != self.team or (created.parent or {}).get("id") != parent_id:
            raise LinearRefusal("linear_failed: Linear returned a different issue")
        return created.source()

    def _state(self, name: str) -> str:
        query = """query FactoryLinearState($filter: WorkflowStateFilter!) {
          workflowStates(first: 2, filter: $filter) { nodes { id name team { key } } }
        }"""
        rows = self._query(query, filter={"team": {"key": {"eq": self.team}}, "name": {"eq": name}})["workflowStates"]["nodes"]
        if len(rows) != 1 or rows[0]["name"] != name or rows[0]["team"]["key"] != self.team:
            raise LinearRefusal("invalid_argument")
        return rows[0]["id"]

    def _relation_id(self, left: _Issue, right: _Issue, kind: str) -> str | None:
        # Linear stores related links in one direction, but either endpoint may be the one being edited.
        for field in (("relations", "inverseRelations") if kind == "related" else ("relations",)):
            query = """query FactoryLinearRelations($id: String!, $after: String) {
              issue(id: $id) { team { key } links: %s(first: 100, after: $after) {
                nodes { id type issue { id } relatedIssue { id } } pageInfo { hasNextPage endCursor }
              } }
            }""" % field
            cursor = None
            seen = set()
            while True:
                item = self._query(query, id=left.id, after=cursor)["issue"]
                if item["team"]["key"] != self.team:
                    raise LinearRefusal("out_of_scope")
                page = item["links"]
                for link in page["nodes"]:
                    ids = (link["issue"]["id"], link["relatedIssue"]["id"])
                    pair = (left.id, right.id)
                    if link["type"] == kind and (ids == pair or kind == "related" and ids == pair[::-1]):
                        return link["id"]
                if not page["pageInfo"]["hasNextPage"]:
                    break
                cursor = page["pageInfo"]["endCursor"]
                if not cursor or cursor in seen:
                    raise LinearRefusal("linear_failed: Linear did not advance its relation cursor")
                seen.add(cursor)
        return None

    def _relation(self, issue: _Issue, edit: RelationEdit) -> _Relation:
        peer = self._issue(edit.issue)
        if issue.id == peer.id:
            raise LinearRefusal("invalid_argument")
        left, right = (peer, issue) if edit.type == "blocked_by" else (issue, peer)
        kind = "related" if edit.type == "related" else "blocks"
        return _Relation(left, right, kind, self._relation_id(left, right, kind))

    def preview(self, args: LinearUpdateInput) -> list[LinearChange]:
        item = self._linked_issue(args.issue)
        changes = []
        if args.status is not None:
            self._state(args.status)
            changes.append(LinearChange(label="status", before=item.state.name, after=args.status))
        if patch := args.description_patch:
            old = item.description or ""
            if not patch.old or old.count(patch.old) != 1:
                raise LinearRefusal("invalid_argument")
            changes.append(LinearChange(label="description", before=old, after=old.replace(patch.old, patch.new, 1)))
        for edit in args.relations:
            relation = self._relation(item, edit)
            changes.append(LinearChange(label="relation", before=relation.text if relation.existing_id else "",
                                        after=relation.text if edit.action == "add" else ""))
        if not changes or all(change.before == change.after for change in changes):
            raise LinearRefusal("invalid_argument")
        return changes

    def update(self, args: LinearUpdateInput, changes: list[LinearChange]) -> SourceLink:
        """Check every approved field first. A retry skips each effect Linear already applied."""
        item = self._linked_issue(args.issue)
        fields = {}
        relations = []
        edits = iter(args.relations)
        for change in changes:
            if change.label == "relation":
                edit = next(edits)
                relation = self._relation(item, edit)
                current = relation.text if relation.existing_id else ""
                if current == change.after:
                    continue
                if current != change.before or (relation.text if edit.action == "add" else "") != change.after:
                    raise LinearRefusal("go_changed")
                relations.append(relation)
            else:
                current = item.state.name if change.label == "status" else item.description or ""
                if current == change.after:
                    continue
                if current != change.before:
                    raise LinearRefusal("go_changed")
                if change.label == "status":
                    fields["stateId"] = self._state(change.after)
                else:
                    fields["description"] = change.after
        if fields:
            self._mutate(_UPDATE, "issueUpdate", id=item.id, input=fields)
        for relation in relations:
            if relation.existing_id:
                self._mutate(_REMOVE_RELATION, "issueRelationDelete", id=relation.existing_id)
            else:
                self._mutate(_ADD_RELATION, "issueRelationCreate", input={
                    "issueId": relation.left.id, "relatedIssueId": relation.right.id, "type": relation.kind,
                })
        return item.source()
