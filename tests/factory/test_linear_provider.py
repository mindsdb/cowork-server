"""Exercise the Project credential, scope, and GraphQL mutations through the real HTTP adapter."""

import json
from uuid import uuid4

import httpx
import pytest

from cowork.coding.integrations import DeveloperIntegrationService
from cowork.coding.project_models import CodeProject, ProjectConnection
from cowork.factory import linear_provider
from cowork.factory.connector_reads import LINEAR_CONNECTION_UNUSABLE
from cowork.factory.linear_contracts import LinearRefusal, LinearTextChange, LinearUpdateInput
from cowork.factory.work_item_contracts import SourceLink


#: The statuses of the fake team's workflow.
STATES = ("Todo", "In Progress", "Done")


class LinearService:
    def __init__(self, auth):
        self.auth = auth
        self.issues = {}
        self.links = {}
        self.posts = []
        self.refuse = None
        self.error_status = 200
        #: The GraphQL error that a refused operation answers.
        self.error = {"message": "The issue could not be saved"}
        #: An operation and the data it answers in place of its own.
        self.malformed = None

    def issue(self, number, *, team="ENG", uid=None, parent=None):
        uid = uid or str(uuid4())
        ref = f"{team}-{number}"
        self.issues[uid] = {
            "id": uid, "identifier": ref, "url": f"https://linear.app/example/issue/{ref}", "title": "Draft",
            "description": "One change.", "priority": 0, "state": {"id": "todo", "name": "Todo"},
            "team": {"id": f"team-{team}", "key": team}, "parent": {"id": parent} if parent else None,
            "archivedAt": None, "trashed": None,
        }
        return self.issues[uid]

    def respond(self, request):
        assert request.url == "https://api.linear.app/graphql"
        assert request.headers["Authorization"] == self.auth
        body = json.loads(request.content)
        op = body["query"].split()[1].split("(")[0]
        args = body["variables"]
        if op == self.refuse:
            return httpx.Response(self.error_status, json={"errors": [self.error]})
        if self.malformed is not None and op == self.malformed[0]:
            return httpx.Response(200, json={"data": self.malformed[1]})
        if op == "FactoryLinearIssues":
            match = args["filter"]
            team = match["team"]["key"]["eq"] if "team" in match else None
            if "number" in match:
                ref = f"{team}-{match['number']['eq']}"
                nodes = [issue for issue in self.issues.values() if issue["identifier"] == ref]
            else:
                nodes = [issue for issue in self.issues.values()
                         if team in (None, issue["team"]["key"]) and issue["id"] == match["id"]["eq"]]
            if "includeArchived: true" not in body["query"]:
                # Linear leaves archived and deleted issues out unless the query asks for them.
                nodes = [issue for issue in nodes if not (issue["archivedAt"] or issue["trashed"])]
            data = {"issues": {"nodes": nodes}}
        elif op == "FactoryLinearTeam":
            data = {"teams": {"nodes": [{"id": "team-ENG", "key": "ENG", "name": "Engineering"}]}}
        elif op == "FactoryLinearState":
            name = args["filter"]["name"]["eq"]
            data = {"workflowStates": {"nodes": [
                {"id": state.lower(), "name": state, "team": {"key": "ENG"}} for state in STATES if state == name
            ]}}
        elif op == "FactoryLinearRelations":
            issue = self.issues[args["id"]]
            field = "relatedIssue" if "links: inverseRelations" in body["query"] else "issue"
            nodes = [link for link in self.links.values() if link[field]["id"] == issue["id"]]
            data = {"issue": {"team": issue["team"], "links": {
                "nodes": nodes, "pageInfo": {"hasNextPage": False, "endCursor": None},
            }}}
        else:
            self.posts.append((op, args))
            if op == "FactoryLinearCreate":
                fields = args["input"]
                assert fields["id"] not in self.issues
                issue = self.issue(len(self.issues) + 1, uid=fields["id"], parent=fields.get("parentId"))
                issue.update(title=fields["title"], description=fields["description"], priority=fields["priority"])
                data = {"issueCreate": {"success": True, "issue": issue}}
            elif op == "FactoryLinearUpdate":
                issue = self.issues[args["id"]]
                if "stateId" in args["input"]:
                    state = args["input"]["stateId"]
                    issue["state"] = {"id": state, "name": state.title()}
                issue.update({field: args["input"][field] for field in ("title", "description", "priority")
                              if field in args["input"]})
                data = {"issueUpdate": {"success": True}}
            elif op == "FactoryLinearAddRelation":
                fields = args["input"]
                uid = str(uuid4())
                self.links[uid] = {"id": uid, "type": fields["type"], "issue": {"id": fields["issueId"]},
                                   "relatedIssue": {"id": fields["relatedIssueId"]}}
                data = {"issueRelationCreate": {"success": True}}
            else:
                assert op == "FactoryLinearRemoveRelation"
                del self.links[args["id"]]
                data = {"issueRelationDelete": {"success": True}}
        return httpx.Response(200, json={"data": data})


@pytest.fixture
def provider_for(monkeypatch):
    services = []

    def make(credentials, auth):
        remote = LinearService(auth)
        service = DeveloperIntegrationService(None, transport=httpx.MockTransport(remote.respond))
        services.append(service)
        monkeypatch.setattr(service.connections, "runtime_fields", lambda engine, name: credentials)
        monkeypatch.setattr(linear_provider, "DeveloperIntegrationService", lambda scope: service)
        project = CodeProject(id="alpha", name="Alpha", connections=[ProjectConnection(provider="linear", name="tracker")])
        source = SourceLink(provider="linear", ref="ENG-1", url="https://linear.app/example/issue/ENG-1/draft")
        return linear_provider.LinearProvider(project, "tracker", "ENG", [source]), remote

    yield make
    for service in services:
        service.close()


@pytest.mark.parametrize(("credentials", "auth"), [
    ({"access_token": "oauth-test"}, "Bearer oauth-test"), ({"api_key": "key-test"}, "key-test"),
])
def test_parent_and_part_retry_use_the_same_issue_id(provider_for, credentials, auth):
    provider, remote = provider_for(credentials, auth)
    args = dict(id=str(uuid4()), title="Edited title", description="Edited text", priority=1, parent=None)
    parent = provider.create(**args)
    assert parent.ref == "ENG-1" and parent.url.endswith("/issue/ENG-1")
    assert provider.create(**args) == parent
    fields = remote.posts[0][1]["input"]
    assert fields == {"teamId": "team-ENG", **{k: v for k, v in args.items() if k != "parent"}}
    child = provider.create(**{**args, "id": str(uuid4()), "parent": parent.ref})
    assert child.ref == "ENG-2" and remote.posts[1][1]["input"]["parentId"] == args["id"]
    assert len(remote.posts) == 2
    # The issue exists under another parent, so it isn't the one this request reserved the id for.
    with pytest.raises(LinearRefusal, match="out_of_scope"):
        provider.create(**{**args, "parent": child.ref})


def test_a_later_approval_takes_over_the_issue_and_publishes_only_what_differs(provider_for):
    provider, remote = provider_for({"api_key": "key"}, "key")
    args = dict(id=str(uuid4()), title="Retry the sync", description="- Keep retries bounded.", priority=1, parent=None)
    created = provider.create(**args)
    # Linear saves its own Markdown, which is no difference the person made.
    remote.issues[args["id"]]["description"] = "* Keep retries bounded.  \n"
    assert provider.create(**args) == created
    assert [op for op, _ in remote.posts] == ["FactoryLinearCreate"]
    for edited in ({"title": "Retry the sync twice"}, {"description": "- Keep retries bounded to three."}, {"priority": 4}):
        args |= edited
        assert provider.create(**args) == created
        assert remote.posts[-1] == ("FactoryLinearUpdate", {"id": args["id"], "input": edited})
    assert [op for op, _ in remote.posts].count("FactoryLinearCreate") == 1


@pytest.mark.parametrize("gone", [{"archivedAt": "2026-01-01T00:00:00Z"}, {"trashed": True}])
def test_an_issue_the_person_archived_asks_for_another_id(provider_for, gone):
    provider, remote = provider_for({"api_key": "key"}, "key")
    args = dict(id=str(uuid4()), title="Draft", description="Text", priority=0, parent=None)
    created = provider.create(**args)
    assert provider.reserved(args["id"]) == linear_provider.ReservedIssue(source=created, team="ENG", archived=False)
    remote.issues[args["id"]].update(gone)
    # Linear lists an archived or deleted issue only when the query asks for those too.
    assert provider.reserved(args["id"]) == linear_provider.ReservedIssue(source=created, team="ENG", archived=True)
    with pytest.raises(linear_provider.ReservedIssueArchived):
        provider.create(**args)
    assert len(remote.posts) == 1


def test_the_team_name_is_left_out_when_linear_does_not_give_it(provider_for):
    provider, remote = provider_for({"api_key": "key"}, "key")
    assert provider.team_name() == "Engineering"
    remote.refuse = "FactoryLinearTeam"
    assert provider.team_name() is None


def test_an_unknown_status_is_refused_before_a_card_opens(provider_for):
    provider, remote = provider_for({"api_key": "key"}, "key")
    remote.issue(1)
    with pytest.raises(LinearRefusal, match="invalid_argument: the team has no status with that exact name"):
        provider.preview(LinearUpdateInput(issue="ENG-1", status="done"))
    assert remote.posts == []


def test_a_preview_leaves_out_what_linear_already_holds(provider_for):
    provider, remote = provider_for({"api_key": "key"}, "key")
    item, peer = remote.issue(1), remote.issue(2)
    remote.links["held"] = {"id": "held", "type": "related", "issue": {"id": peer["id"]}, "relatedIssue": {"id": item["id"]}}
    held = {"action": "add", "type": "related", "issue": "ENG-2"}
    preview = provider.preview(LinearUpdateInput(issue="ENG-1", status="Done", relations=[held]))
    assert [change.label for change in preview.changes] == ["status"]
    with pytest.raises(LinearRefusal, match="invalid_argument: the issue already has every change"):
        provider.preview(LinearUpdateInput(issue="ENG-1", status="Todo", relations=[held]))
    twice = [{"action": "add", "type": "blocks", "issue": ref} for ref in ("ENG-2", peer["id"])]
    with pytest.raises(LinearRefusal, match="invalid_argument: name each relation once"):
        provider.preview(LinearUpdateInput(issue="ENG-1", relations=twice))


def test_a_description_patch_goes_through_after_linear_rewrote_the_bullets(provider_for):
    provider, remote = provider_for({"api_key": "key"}, "key")
    item, _ = remote.issue(1), remote.issue(2)
    item["description"] = "- Keep the cursor.\n- Retry once."
    args = LinearUpdateInput(issue="ENG-1", description_patch={"old": "Retry once.", "new": "Retry twice."},
                             relations=[{"action": "add", "type": "blocks", "issue": "ENG-2"}])
    preview = provider.preview(args)
    item["description"] = "* Keep the cursor.\n* Retry once.\n"
    assert provider.update(args, preview.changes, preview.description_digest).ref == "ENG-1"
    assert item["description"] == "* Keep the cursor.\n* Retry twice.\n"
    assert len(remote.links) == 1


def test_a_reserved_issue_is_found_in_whatever_team_it_is_now(provider_for):
    """A person may move the issue to another team, which keeps its UUID and gives it that team's identifier."""
    provider, remote = provider_for({"api_key": "key-test"}, "key-test")
    left = remote.issue(7)
    found = provider.reserved(left["id"])
    assert (found.source.ref, found.team) == ("ENG-7", "ENG")
    assert provider.reserved(str(uuid4())) is None
    left.update(identifier="OPS-4", url="https://linear.app/example/issue/OPS-4", team={"id": "team-OPS", "key": "OPS"})
    moved = provider.reserved(left["id"])
    assert (moved.source.ref, moved.team, moved.archived) == ("OPS-4", "OPS", False)
    assert remote.posts == []


def test_edited_fields_and_relations_retry_after_partial_success(provider_for):
    provider, remote = provider_for({"api_key": "key"}, "key")
    item, peer = remote.issue(1), remote.issue(2)
    args = LinearUpdateInput(issue="ENG-1", status="Done", description_patch={"old": "One", "new": "Two"},
                             relations=[{"action": "add", "type": "blocked_by", "issue": "ENG-2"}])
    preview = provider.preview(args)
    assert [change.model_dump() for change in preview.changes] == [
        {"label": "status", "before": "Todo", "after": "Done"},
        {"label": "description", "before": "One", "after": "Two"},
        {"label": "relation", "action": "add", "type": "blocks", "left": "ENG-2", "right": "ENG-1"},
    ]
    remote.refuse = "FactoryLinearAddRelation"
    # The agent can't repeat what Linear took, so the refusal names it.
    with pytest.raises(LinearRefusal, match="The issue could not be saved. Already applied: status, description."):
        provider.update(args, preview.changes, preview.description_digest)
    assert remote.issues[item["id"]]["description"] == "Two change."
    remote.refuse = None
    # What is left gets its own card, and the approval of the whole change is no approval to patch the new text.
    with pytest.raises(LinearRefusal, match="go_changed"):
        provider.update(args, preview.changes, preview.description_digest)
    rest = LinearUpdateInput(issue="ENG-1", relations=args.relations)
    left = provider.preview(rest)
    assert provider.update(rest, left.changes, left.description_digest).ref == "ENG-1"
    assert [op for op, params in remote.posts] == ["FactoryLinearUpdate", "FactoryLinearAddRelation"]
    assert remote.posts[-1][1]["input"] == {"type": "blocks", "issueId": peer["id"], "relatedIssueId": item["id"]}
    remove = LinearUpdateInput(issue="ENG-1", relations=[{"action": "remove", "type": "blocked_by", "issue": "ENG-2"}])
    preview = provider.preview(remove)
    assert (preview.changes[0].action, preview.changes[0].left, preview.changes[0].right) == ("remove", "ENG-2", "ENG-1")
    assert provider.update(remove, preview.changes, preview.description_digest).ref == "ENG-1" and remote.links == {}


def test_changed_description_refuses_before_any_mutation(provider_for):
    provider, remote = provider_for({"api_key": "key"}, "key")
    item = remote.issue(1)
    args = LinearUpdateInput(issue="ENG-1", status="Done", description_patch={"old": "One", "new": "Two"})
    preview = provider.preview(args)
    # A card shows only the passage, so an edit that leaves the passage alone asks again too.
    for edited in ("Edited by a teammate.", "One change. And a teammate's line."):
        item["description"] = edited
        with pytest.raises(LinearRefusal, match="go_changed"):
            provider.update(args, preview.changes, preview.description_digest)
    assert remote.posts == []


def test_other_team_and_ambiguous_patch_never_write(provider_for):
    provider, remote = provider_for({"api_key": "key"}, "key")
    item, peer = remote.issue(1), remote.issue(2, team="OPS")
    # The foreign identifier names its team. A UUID missing from the scoped query reveals nothing about its team.
    for ref, refusal in [("OPS-2", "out_of_scope: This project's Linear team is ENG."), (peer["id"], "out_of_scope")]:
        args = LinearUpdateInput(issue="ENG-1", relations=[{"action": "add", "type": "related", "issue": ref}])
        with pytest.raises(LinearRefusal) as error:
            provider.preview(args)
        assert str(error.value) == refusal
    item["description"] = "One. One."
    with pytest.raises(LinearRefusal, match="invalid_argument"):
        provider.preview(LinearUpdateInput(issue="ENG-1", description_patch={"old": "One", "new": "Two"}))
    assert remote.posts == []


@pytest.mark.parametrize("credentials", [None, {"access_token": "expired", "status": "needs_reconnect"}])
def test_a_gone_or_expired_account_refuses_the_card_reads_without_a_request(provider_for, credentials):
    provider, _ = provider_for(credentials, "no request expected")
    for read in (provider.team_name, lambda: provider.preview(LinearUpdateInput(issue="ENG-1", status="Done"))):
        with pytest.raises(LinearRefusal) as error:
            read()
        assert str(error.value) == LINEAR_CONNECTION_UNUSABLE


def test_revoked_credential_reports_the_provider_message(provider_for):
    provider, remote = provider_for({"api_key": "revoked"}, "revoked")
    remote.refuse = "FactoryLinearIssues"
    remote.error_status = 401
    with pytest.raises(LinearRefusal, match="linear_failed: The issue could not be saved"):
        provider.create(id=str(uuid4()), title="Draft", description="Text", priority=2, parent=None)
    assert remote.posts == []


def test_linked_identifiers_are_scoped_to_the_original_workspace(provider_for):
    provider, remote = provider_for({"api_key": "key"}, "key")
    parent = remote.issue(1)
    child = remote.issue(2, parent=parent["id"])
    args = LinearUpdateInput(issue=parent["identifier"], status="Done")
    preview = provider.preview(args)
    assert provider.preview(LinearUpdateInput(issue=child["identifier"], status="Done"))
    for issue in (parent, child):
        issue["url"] = issue["url"].replace("/example/", "/another-team/")
    with pytest.raises(LinearRefusal, match="out_of_scope"):
        provider.preview(args)
    with pytest.raises(LinearRefusal, match="out_of_scope"):
        provider.update(args, preview.changes, preview.description_digest)
    with pytest.raises(LinearRefusal, match="out_of_scope"):
        provider.preview(LinearUpdateInput(issue=child["identifier"], status="Done"))
    with pytest.raises(LinearRefusal, match="out_of_scope"):
        provider.create(id=str(uuid4()), title="Part", description="Child", priority=0, parent="ENG-1")
    assert remote.posts == []


def test_removing_a_symmetric_link_stored_on_the_other_endpoint(provider_for):
    provider, remote = provider_for({"api_key": "key"}, "key")
    target, peer = remote.issue(1), remote.issue(2)
    remote.links["original"] = {"id": "original", "type": "related",
                                "issue": {"id": peer["id"]}, "relatedIssue": {"id": target["id"]}}
    args = LinearUpdateInput(issue="ENG-1", relations=[{"action": "remove", "type": "related", "issue": "ENG-2"}])
    preview = provider.preview(args)
    assert [(change.action, change.type, change.left, change.right) for change in preview.changes] == [
        ("remove", "related", "ENG-1", "ENG-2")]
    assert provider.update(args, preview.changes, preview.description_digest).ref == "ENG-1"
    assert remote.posts == [("FactoryLinearRemoveRelation", {"id": "original"})]


@pytest.mark.parametrize("data", [{}, {"issues": None}, {"issues": {"nodes": [{"id": "only-an-id"}]}}],
                         ids=["no-issues", "null-issues", "partial-issue"])
def test_a_reply_this_module_cannot_read_is_a_refusal(provider_for, data):
    """It reaches the agent as linear_failed, never as a server error."""
    provider, remote = provider_for({"api_key": "key"}, "key")
    remote.issue(1)
    remote.malformed = ("FactoryLinearIssues", data)
    args = LinearUpdateInput(issue="ENG-1", status="Done")
    calls = {
        "create": lambda: provider.create(id=str(uuid4()), title="Draft", description="Text", priority=0, parent=None),
        "reserved": lambda: provider.reserved(str(uuid4())),
        "preview": lambda: provider.preview(args),
        "update": lambda: provider.update(args, [LinearTextChange(label="status", before="Todo", after="Done")], None),
    }
    for name, write in calls.items():
        with pytest.raises(LinearRefusal) as refused:
            write()
        assert str(refused.value) == "linear_failed: Linear returned an unexpected reply", name
    assert remote.posts == []


@pytest.mark.parametrize(("error", "reason"), [
    ({"message": "Argument Validation Error", "extensions": {"userPresentableMessage": "Title is too long"}},
     "Title is too long"),
    ({"message": "Argument Validation Error", "extensions": {"code": "INVALID_INPUT"}}, "Argument Validation Error"),
], ids=["readable", "generic"])
def test_a_refusal_carries_linears_readable_reason(provider_for, error, reason):
    """Linear writes a reason a person can read beside a generic message, and only the generic one is always there."""
    provider, remote = provider_for({"api_key": "key"}, "key")
    remote.refuse, remote.error_status, remote.error = "FactoryLinearCreate", 400, error
    with pytest.raises(LinearRefusal) as refused:
        provider.create(id=str(uuid4()), title="Draft", description="Text", priority=0, parent=None)
    assert str(refused.value) == f"linear_failed: {reason}"
