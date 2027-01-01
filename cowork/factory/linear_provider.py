"""Linear mutations for an approved work-item write, through the Project's selected connection."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from typing import Any, Literal, Self
from uuid import UUID

from pydantic import BaseModel

from cowork.coding.integrations import (
    DeveloperConnectionUnusable, DeveloperIntegrationService, DeveloperRequestRefused,
)
from cowork.coding.project_models import CodeProject
from cowork.coding.work_discovery import ProjectSourceOutOfScope, linear_issue_link
from cowork.coding.workspace import WorkspaceError
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.connector_reads import (
    _PROVIDER_ERRORS, LINEAR_CONNECTION_UNUSABLE, linear_issue_team, linear_team_refusal,
)
from cowork.factory.linear_contracts import (
    LinearChange, LinearRefusal, LinearRelationChange, LinearTextChange, LinearTicketCard, LinearUpdateInput,
    RelationEdit, canonical_ref,
)
from cowork.factory.work_item_contracts import SourceLink

_UNEXPECTED = "linear_failed: Linear returned an unexpected reply"
#: Linear rewrites a list's bullets and trims line ends when it saves Markdown.
_BULLET = re.compile(r"^([ \t]*)[*+](?=[ \t])", re.MULTILINE)


class ReservedIssueArchived(Exception):
    """The issue at the reserved UUID was archived or deleted in Linear, so its ticket needs another UUID."""


def _refuses_unexpected_replies[**P, R](call: Callable[P, R]) -> Callable[P, R]:
    """Answer a reply this module can't read as a refusal, so it never reaches the agent as a server error."""
    @wraps(call)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return call(*args, **kwargs)
        except _PROVIDER_ERRORS:
            raise LinearRefusal(_UNEXPECTED) from None
    return wrapped


def _normalized(text: str) -> str:
    """``text`` without the differences Linear itself makes when it saves Markdown."""
    lines = _BULLET.sub(r"\1-", text.replace("\r\n", "\n")).split("\n")
    return "\n".join(line.rstrip() for line in lines).strip("\n")


def _digest(text: str) -> str:
    return hashlib.sha256(_normalized(text).encode("utf-8", "surrogatepass")).hexdigest()


class _Named(BaseModel):
    id: str
    name: str


class _Team(BaseModel):
    id: str
    key: str
    name: str | None = None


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
    archivedAt: str | None = None
    trashed: bool | None = None

    @property
    def archived(self) -> bool:
        return self.archivedAt is not None or bool(self.trashed)

    def source(self) -> SourceLink:
        if not linear_issue_link(self.url, self.identifier):
            raise LinearRefusal("linear_failed: Linear returned an invalid issue link")
        return SourceLink(provider="linear", ref=self.identifier, url=self.url)


class _TeamKey(BaseModel):
    key: str


class NamedIssue(BaseModel):
    """One issue of the Project's team, as its link and its title need it."""

    identifier: str
    url: str
    title: str
    trashed: bool | None = None
    team: _TeamKey


class NamedTickets(BaseModel):
    """What Linear answered for the ids a text holds. An id of the Project's team that ``issues`` leaves out isn't in
    the team as this account sees it, or a person deleted it."""

    #: By upper-case reference.
    issues: dict[str, NamedIssue]
    #: The asked keys that name a team this account sees.
    team_keys: frozenset[str]


_ISSUE_FIELDS = (
    "id identifier url title priority description archivedAt trashed state { id name } team { id key } "
    "parent { id }"
)
_ISSUES = """
query FactoryLinearIssues($filter: IssueFilter!) {
  issues(filter: $filter, first: 1, includeArchived: true) { nodes { %s } }
}
""" % _ISSUE_FIELDS
#: The issues with these numbers in one team, and which of these keys name a team the account sees, in one request.
_NAMED_ISSUES = """
query FactoryLinearNamedIssues($filter: IssueFilter!, $first: Int!) {
  issues(filter: $filter, first: $first, includeArchived: true) { nodes { identifier url title trashed team { key } } }
}
"""
_NAMED_ISSUES_AND_TEAMS = """
query FactoryLinearNamedIssuesAndTeams($filter: IssueFilter!, $first: Int!, $keys: [String!]!) {
  issues(filter: $filter, first: $first, includeArchived: true) { nodes { identifier url title trashed team { key } } }
  teams(filter: { key: { in: $keys } }, first: 50) { nodes { key } }
}
"""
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

    @property
    def ends(self) -> tuple[str, frozenset[str] | tuple[str, str]]:
        """What makes two edits the same link: a related link has no direction."""
        pair = (self.left.id, self.right.id)
        return self.kind, frozenset(pair) if self.kind == "related" else pair


@dataclass(frozen=True)
class ReservedIssue:
    """The issue a create left at its reserved UUID, as Linear holds it now. A person may have moved it to another
    team, which keeps its UUID and gives it that team's identifier, or archived it."""

    source: SourceLink
    team: str
    archived: bool


@dataclass(frozen=True)
class UpdatePreview:
    """The changes an update would make now, and the digest of the description its patch was read against."""

    changes: list[LinearChange]
    description_digest: str | None


class LinearConnectionUnusable(LinearRefusal):
    """The Project's Linear account is gone from Cowork or needs reconnecting."""


class LinearRequestRefused(LinearRefusal):
    """Linear answered this one request and refused it, so the account and the connection work."""


class LinearMutationRejected(LinearRequestRefused):
    """Linear explicitly returned success=false, so this attempt cannot have landed."""


class LinearProvider:
    def __init__(self, project: CodeProject, connection: str, team: str, sources: list[SourceLink]):
        self.project = project
        self.connection = connection
        self.team = team
        self.sources = [source for source in sources if source.provider == "linear"]
        self.integrations = DeveloperIntegrationService(LOCAL_SCOPE)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.integrations.close()

    def _graphql(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        return self.integrations.project_linear_graphql(
            project=self.project, connection_name=self.connection, query=query, variables=variables,
        )

    def _query(self, query: str, /, **variables: Any) -> dict[str, Any]:
        try:
            return self._graphql(query, variables)
        except ProjectSourceOutOfScope:
            raise LinearRefusal("out_of_scope") from None
        except DeveloperConnectionUnusable:
            raise LinearConnectionUnusable(LINEAR_CONNECTION_UNUSABLE) from None
        except DeveloperRequestRefused as exc:
            raise LinearRequestRefused(f"linear_failed: {exc}") from None
        except (WorkspaceError, ValueError) as exc:
            raise LinearRefusal(f"linear_failed: {exc}") from None

    def _find(self, ref: str) -> _Issue | None:
        ref = canonical_ref(ref)
        issue_team = linear_issue_team(identifier=ref)
        if issue_team is not None:
            if issue_team != self.team:
                raise LinearRefusal(linear_team_refusal(team=self.team))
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

    @_refuses_unexpected_replies
    def named_tickets(self, *, refs: list[str], team_keys: list[str]) -> NamedTickets:
        """The issues of the Project's team that ``refs`` name, and which of ``team_keys`` are teams, in one request.
        Every failure raises ``LinearRefusal``, so an id this leaves out is one that Linear itself didn't have."""
        numbers = [int(ref.rsplit("-", 1)[1]) for ref in refs]
        variables: dict[str, Any] = {
            # Linear refuses a page of no issues.
            "filter": {"team": {"key": {"eq": self.team}}, "number": {"in": numbers}}, "first": max(len(numbers), 1),
        }
        if team_keys:
            answer = self._query(_NAMED_ISSUES_AND_TEAMS, **variables, keys=team_keys)
            keys = frozenset(_TeamKey.model_validate(node).key for node in answer["teams"]["nodes"])
        else:
            answer, keys = self._query(_NAMED_ISSUES, **variables), frozenset()
        issues = [NamedIssue.model_validate(node) for node in answer["issues"]["nodes"]]
        return NamedTickets(team_keys=keys, issues={
            issue.identifier: issue for issue in issues
            if issue.identifier in refs and issue.team.key == self.team and not issue.trashed
        })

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

    def _mutate(self, query: str, name: str, /, **variables: Any) -> dict[str, Any]:
        answer = self._query(query, **variables).get(name)
        success = answer.get("success") if isinstance(answer, dict) else None
        if success is not True:
            refusal = LinearMutationRejected if success is False else LinearRefusal
            raise refusal("linear_failed: Linear did not confirm the write")
        return answer

    @_refuses_unexpected_replies
    def resolve_team(self) -> _Team:
        """Look up the configured team key on this connection."""
        teams = self._query(
            "query FactoryLinearTeam($key: String!) { "
            "teams(first: 1, filter: {key: {eq: $key}}) { nodes { id key name } } }",
            key=self.team,
        )["teams"]["nodes"]
        if len(teams) != 1 or teams[0]["key"] != self.team:
            raise LinearRefusal("out_of_scope")
        return _Team.model_validate(teams[0])

    def team_name(self) -> str | None:
        """The team's name for the card, or None when Linear doesn't give it, since the key names the team too."""
        try:
            return self.resolve_team().name
        except LinearConnectionUnusable:
            # The card would open on an account that can't make the write.
            raise
        except (LinearRefusal, *_PROVIDER_ERRORS):
            return None

    @_refuses_unexpected_replies
    def reserved_issue(self, id: str) -> _Issue | None:
        """The issue that a create at the reserved UUID ``id`` left, in whatever team it is now, or None. Only the
        work item that reserved ``id`` creates there, so the issue is its own wherever a person moved it."""
        nodes = self._query(_ISSUES, filter={"id": {"eq": id}})["issues"]["nodes"]
        if not nodes:
            return None
        issue = _Issue.model_validate(nodes[0])
        if issue.id != id:
            raise LinearRefusal("out_of_scope")
        return issue

    def reserved(self, id: str) -> ReservedIssue | None:
        issue = self.reserved_issue(id)
        if issue is None:
            return None
        return ReservedIssue(source=issue.source(), team=issue.team.key, archived=issue.archived)

    @_refuses_unexpected_replies
    def create(self, *, id: str, title: str, description: str, priority: int, parent: str | None,
               approved_team_id: str | None = None, reviewed: LinearTicketCard | None = None) -> SourceLink:
        """Create the issue at its reserved UUID, or take over the one an earlier approval already left there.

        Only this work item reserves ``id``, so an issue there is its own, whatever text Linear made of it. It gets the
        text this approval published. Raises ``ReservedIssueArchived`` when the person archived or deleted it since."""
        parent_id = self._linked_issue(parent).id if parent else None
        existing = self._find(id)
        if existing is not None:
            if approved_team_id is not None and existing.team.id != approved_team_id:
                raise LinearRefusal("linear_changed")
            if (existing.parent or {}).get("id") != parent_id:
                raise LinearRefusal("out_of_scope")
            if existing.archived:
                raise ReservedIssueArchived
            changed: dict[str, Any] = {}
            if existing.title != title:
                changed["title"] = title
            if _normalized(existing.description or "") != _normalized(description):
                changed["description"] = description
            if existing.priority != priority:
                changed["priority"] = priority
            if changed:
                # Properties can retry an uncertain create unchanged. Editing an issue already in Linear
                # requires a fresh review of the fields that are about to be replaced.
                if approved_team_id is not None and (
                    reviewed is None or existing.title != reviewed.title or existing.priority != reviewed.priority
                    or _normalized(existing.description or "") != _normalized(reviewed.description)
                ):
                    raise LinearRefusal("linear_changed")
                self._mutate(_UPDATE, "issueUpdate", id=existing.id, input=changed)
            return existing.source()
        if reviewed is not None:
            raise LinearRefusal("linear_changed")
        team_id = approved_team_id or self.resolve_team().id
        fields = {"id": id, "teamId": team_id, "title": title, "description": description, "priority": priority}
        if parent_id:
            fields["parentId"] = parent_id
        result = self._mutate(_CREATE, "issueCreate", input=fields)
        created = _Issue.model_validate(result["issue"])
        if (created.id != id or created.team.key != self.team or created.team.id != team_id
                or (created.parent or {}).get("id") != parent_id):
            raise LinearRefusal("linear_failed: Linear returned a different issue")
        return created.source()

    def _state(self, name: str) -> str:
        query = """query FactoryLinearState($filter: WorkflowStateFilter!) {
          workflowStates(first: 2, filter: $filter) { nodes { id name team { key } } }
        }"""
        match = {"team": {"key": {"eq": self.team}}, "name": {"eq": name}}
        rows = self._query(query, filter=match)["workflowStates"]["nodes"]
        if len(rows) != 1 or rows[0]["name"] != name or rows[0]["team"]["key"] != self.team:
            raise LinearRefusal("invalid_argument: the team has no status with that exact name")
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
            raise LinearRefusal("invalid_argument: an issue can't relate to itself")
        left, right = (peer, issue) if edit.type == "blocked_by" else (issue, peer)
        kind = "related" if edit.type == "related" else "blocks"
        return _Relation(left, right, kind, self._relation_id(left, right, kind))

    @_refuses_unexpected_replies
    def preview(self, args: LinearUpdateInput) -> UpdatePreview:
        """The changes to show, without the ones Linear already holds."""
        item = self._linked_issue(args.issue)
        changes: list[LinearChange] = []
        digest = None
        if args.status is not None:
            self._state(args.status)
            if args.status != item.state.name:
                changes.append(LinearTextChange(label="status", before=item.state.name, after=args.status))
        if patch := args.description_patch:
            current = item.description or ""
            if current.count(patch.old) != 1:
                raise LinearRefusal(
                    "invalid_argument: description_patch.old must occur exactly once in the description")
            if patch.old != patch.new:
                changes.append(LinearTextChange(label="description", before=patch.old, after=patch.new))
                digest = _digest(current)
        named = set()
        for edit in args.relations:
            relation = self._relation(item, edit)
            if relation.ends in named:
                raise LinearRefusal("invalid_argument: name each relation once")
            named.add(relation.ends)
            if (relation.existing_id is None) == (edit.action == "add"):
                changes.append(LinearRelationChange(action=edit.action, type=relation.kind,
                                                    left=relation.left.identifier, right=relation.right.identifier))
        if not changes:
            raise LinearRefusal("invalid_argument: the issue already has every change")
        return UpdatePreview(changes, digest)

    @_refuses_unexpected_replies
    def update(
        self, args: LinearUpdateInput, changes: list[LinearChange], description_digest: str | None,
    ) -> SourceLink:
        """Apply exactly the approved changes. Every one is checked before the first write, and a failure after that
        names what Linear already took, since the agent can't repeat those."""
        item = self._linked_issue(args.issue)
        fields: dict[str, str] = {}
        relations: list[_Relation] = []
        for change in changes:
            if isinstance(change, LinearRelationChange):
                left, right = self._issue(change.left), self._issue(change.right)
                relation = _Relation(left, right, change.type, self._relation_id(left, right, change.type))
                if (relation.existing_id is None) == (change.action == "add"):
                    relations.append(relation)
            elif change.label == "status":
                if item.state.name == change.after:
                    continue
                if item.state.name != change.before:
                    raise LinearRefusal("go_changed")
                fields["stateId"] = self._state(change.after)
            else:
                current = item.description or ""
                # The card shows only the passage, so any other edit to the description since then asks again.
                if _digest(current) != description_digest or current.count(change.before) != 1:
                    raise LinearRefusal("go_changed")
                fields["description"] = current.replace(change.before, change.after, 1)
        applied: list[str] = []
        try:
            if fields:
                self._mutate(_UPDATE, "issueUpdate", id=item.id, input=fields)
                names = {"stateId": "status", "description": "description"}
                applied += [name for field, name in names.items() if field in fields]
            for relation in relations:
                if relation.existing_id:
                    self._mutate(_REMOVE_RELATION, "issueRelationDelete", id=relation.existing_id)
                    applied.append(f"removed {relation.text}")
                else:
                    self._mutate(_ADD_RELATION, "issueRelationCreate", input={
                        "issueId": relation.left.id, "relatedIssueId": relation.right.id, "type": relation.kind,
                    })
                    applied.append(f"added {relation.text}")
        except (LinearRefusal, *_PROVIDER_ERRORS) as error:
            if not applied:
                raise
            reason = str(error) if isinstance(error, LinearRefusal) else _UNEXPECTED
            raise LinearRefusal(f"{reason.removesuffix('.')}. Already applied: {', '.join(applied)}.") from None
        return item.source()
