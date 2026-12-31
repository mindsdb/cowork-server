"""Read and write an issue's findings document through its project's selected Linear connection."""

from functools import cached_property
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel

from cowork.factory.linear_contracts import LinearRefusal
from cowork.factory.linear_provider import LinearProvider, _refuses_unexpected_replies


class DocumentAccount(BaseModel):
    workspace_id: str
    viewer_id: str


class DocumentIdentity(BaseModel):
    issue_id: str
    workspace_id: str
    viewer_id: str


class DocumentBody(BaseModel):
    content: str
    url: str


class DocumentProvider(LinearProvider):
    container_kind: Literal["issue", "project"] = "issue"
    #: On the first sync after a ticket approval, the team's key might now belong to a different team.
    approved_team_id: str | None = None

    @cached_property
    def _account_call(self):
        return self.integrations.pin_project_linear_graphql(project=self.project, connection_name=self.connection)

    def _graphql(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        return self._account_call(query=query, variables=variables)

    @_refuses_unexpected_replies
    def account(self) -> DocumentAccount:
        """Use the same pinned connection for the window's account check and the write it approves."""
        viewer = self._query("query FactoryDocumentViewer { viewer { id organization { id } } }")["viewer"]
        return DocumentAccount(workspace_id=viewer["organization"]["id"], viewer_id=viewer["id"])

    @_refuses_unexpected_replies
    def identify(self, ref: str) -> DocumentIdentity:
        issue = self._linked_issue(ref)
        if issue.archived:
            raise LinearRefusal("out_of_scope")
        if self.approved_team_id is not None and issue.team.id != self.approved_team_id:
            raise LinearRefusal("destination_changed")
        return DocumentIdentity(issue_id=issue.id, **self.account().model_dump())

    @_refuses_unexpected_replies
    def read_document(self, *, issue_id: str, document_id: str) -> DocumentBody | None:
        nodes = self._query(
            """query FactoryFindingsDocument($filter: DocumentFilter!) {
                 documents(first: 1, filter: $filter, includeArchived: true) {
                   nodes { id content url archivedAt trashed issue { id } project { id } }
                 }
               }""",
            filter={"id": {"eq": document_id}},
        )["documents"]["nodes"]
        if not isinstance(nodes, list):
            raise LinearRefusal("document_unavailable")
        if not nodes:
            return None
        return self._document(nodes[0], issue_id=issue_id, document_id=document_id)

    def _document(self, doc: dict, *, issue_id: str, document_id: str) -> DocumentBody:
        if (doc["id"] != document_id or (doc[self.container_kind] or {}).get("id") != issue_id
                or doc["trashed"] or doc["archivedAt"]):
            raise LinearRefusal("document_unavailable")
        url = urlsplit(doc["url"])
        if url.scheme != "https" or url.netloc != "linear.app":
            raise LinearRefusal("document_unavailable")
        return DocumentBody(content=doc["content"] or "", url=doc["url"])

    def _acknowledgement(self, payload: dict, *, issue_id: str, document_id: str) -> DocumentBody:
        doc = payload.get("document")
        if not isinstance(doc, dict) or not isinstance(doc.get("content"), str):
            raise LinearRefusal("write_unconfirmed")
        return self._document(doc, issue_id=issue_id, document_id=document_id)

    @_refuses_unexpected_replies
    def create_document(self, *, document_id: str, issue_id: str, title: str, body: str) -> DocumentBody:
        result = self._mutate(
            """mutation FactoryFindingsCreate($input: DocumentCreateInput!) {
                 documentCreate(input: $input) { success document { id content url archivedAt trashed issue { id } project { id } } }
               }""",
            "documentCreate", input={"id": document_id, f"{self.container_kind}Id": issue_id, "title": title, "content": body},
        )
        return self._acknowledgement(result, issue_id=issue_id, document_id=document_id)

    @_refuses_unexpected_replies
    def update_document(self, *, document_id: str, issue_id: str, body: str) -> DocumentBody:
        result = self._mutate(
            """mutation FactoryFindingsUpdate($id: String!, $input: DocumentUpdateInput!) {
                 documentUpdate(id: $id, input: $input) { success document { id content url archivedAt trashed issue { id } project { id } } }
               }""",
            "documentUpdate", id=document_id, input={"content": body},
        )
        return self._acknowledgement(result, issue_id=issue_id, document_id=document_id)
