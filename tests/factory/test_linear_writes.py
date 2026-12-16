"""Linear writes use exactly the changes the person approved, with one receipt per external issue."""

import asyncio
from dataclasses import replace
from uuid import UUID

import pytest
from sqlmodel import select

from cowork import capability_tokens
from cowork.factory import linear_provider, linear_writes
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import get_ask_broker, settle_in_transaction
from cowork.factory.connector_reads import LINEAR_CONNECTION_MISSING
from cowork.factory.contract import LINEAR_CREATE_TOOL, LINEAR_UPDATE_TOOL
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.linear_contracts import LinearChange, LinearCreateInput, LinearRefusal, LinearUpdateInput
from cowork.factory.mcp_questions import QuestionRequest
from cowork.factory.models import AskRow, FactoryProjectLinearTeam, FactoryWorkItemRow, LinearWriteReceipt
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.work_item_contracts import SourceLink
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.project import Project
from tests.factory import test_factory_mcp as mcp
from tests.factory.draft_pr_world import BRIDGE
from tests.factory.test_handoffs import asks, running

caller = mcp.caller
CREATE = LinearCreateInput(title="Ticket draft", description="Original description")
PARTS = [
    {"label": label, "behavior": f"Build {label}", "repository_ids": [], "low_hours": 1.0, "high_hours": 2.0}
    for label in ("a", "b")
]


class FakeLinear:
    def __init__(self):
        self.created = []
        self.updated = []
        self.team = None
        #: Issues whose reply was lost, by their team and their reserved UUID.
        self.left = {}
        self.unreachable = False

    def open(self, *, team, **_):
        self.team = team
        return self

    def reserved(self, id):
        if self.unreachable:
            raise LinearRefusal("linear_failed: no reply")
        return self.left.get((self.team, id))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def create(self, **kwargs):
        self.created.append(kwargs)
        return self.issue(f"ENG-{len(self.created)}")

    def preview(self, args):
        return [LinearChange(label="status", before="Backlog", after=args.status)]

    def update(self, args, changes):
        self.updated.append((args, changes))
        return self.issue(args.issue)

    @staticmethod
    def issue(ref):
        return SourceLink(provider="linear", ref=ref, url=f"https://linear.app/company/issue/{ref}")


@pytest.fixture
def provider(monkeypatch):
    fake = FakeLinear()
    monkeypatch.setattr(linear_provider, "LinearProvider", fake.open)
    return fake


def world(caller, project, *, agent="start_work", harness=None):
    item, scope, sid, token, client = running(caller, project, role=agent, harness=harness)
    with write_transaction(db_uri=scope.db_uri) as db:
        seq = active_launch_in_transaction(session=db, session_id=sid).seq
        db.get(Project, UUID(project)).code_connections = [{"provider": "linear", "name": "team"}]
        db.add(FactoryProjectLinearTeam(project_id=UUID(project), connection_name="team", team_key="ENG"))
    return item, replace(scope, launch_seq=seq), sid, token, client


async def signed(caller, project, *, harness=None):
    item, scope, sid, token, client = world(caller, project, harness=harness)
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=CREATE.description)
    with write_transaction(db_uri=scope.db_uri) as db:
        gate = db.exec(select(AskRow).where(AskRow.session_id == sid, AskRow.kind == "sign_off")).one()
        settle_in_transaction(session=db, row=gate, decision="sign_off", source="window", answered_in="inbox")
        db.get(FactoryWorkItemRow, item.id).agent_step = "create_ticket"
    return item, scope, sid


def ask_answer(scope, ask_id, **body):
    return get_ask_broker(db_uri=scope.db_uri).answer(ask_id=ask_id, body=body, owner_for_mcp=lambda: scope.user_id)


async def wait_for_ask(scope, task):
    async with asyncio.timeout(8):
        while True:
            if task.done():
                await task
                pytest.fail("The call completed before the person answered")
            found = [row for row in asks(scope) if row.linear_write and row.state == "open"]
            if found:
                row, = found
                return row
            await asyncio.sleep(0.01)


def call(scope, sid, args, n=1):
    return asyncio.create_task(linear_writes.write_issue(session_id=sid, scope=scope,
        request=QuestionRequest(client="window", request_id=n, retry=False), args=args))


@pytest.mark.parametrize("accounts,team,issue,refusal", [
    ([], None, None, LINEAR_CONNECTION_MISSING),
    ([], None, "ENG-1", LINEAR_CONNECTION_MISSING),
    (["team"], None, None, "out_of_scope"),
    (["team"], None, "ENG-1", "out_of_scope"),
    (["team", "other"], None, None, "connection_ambiguous"),
    (["team", "other"], None, "ENG-1", "connection_ambiguous"),
    (["team"], "ENG", "OPS-1", "out_of_scope: This project's Linear team is ENG."),
])
async def test_mcp_linear_write_refusals_precede_approval_and_provider_calls(
    caller, factory_work_item_project, monkeypatch, accounts, team, issue, refusal,
):
    item, scope, sid = await signed(caller, factory_work_item_project)
    with write_transaction(db_uri=scope.db_uri) as db:
        project = db.get(Project, UUID(scope.project_id))
        project.code_connections = [{"provider": "linear", "name": name} for name in accounts]
        if team is None:
            db.delete(db.get(FactoryProjectLinearTeam, project.id))
        if issue:
            db.get(FactoryWorkItemRow, item.id).sources = [FakeLinear.issue(issue).model_dump(mode="json")]
    def unexpected_request(*args, **kwargs):
        pytest.fail("A refused Linear write contacted the provider")

    monkeypatch.setattr(linear_provider.LinearProvider, "_query", unexpected_request)
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, scope.user_id)
    token = capability_tokens.mint(purpose="mcp", session_id=sid, scope=scope)
    client = caller[2]
    client.headers["X-Cowork-MCP-Client"] = BRIDGE
    tool = LINEAR_UPDATE_TOOL if issue else LINEAR_CREATE_TOOL
    arguments = {"issue": issue, "status": "Done"} if issue else CREATE.model_dump()
    before = [row.ask_id for row in asks(scope)]
    reply = await asyncio.wait_for(mcp.rpc(client, token, "tools/call", name=tool, arguments=arguments), timeout=5)
    assert reply["result"] == {"isError": True, "content": [{"type": "text", "text": refusal}]}
    assert [row.ask_id for row in asks(scope)] == before


async def test_only_window_approval_posts_edited_text_once(caller, factory_work_item_project, provider, monkeypatch):
    item, scope, sid = await signed(caller, factory_work_item_project)
    from cowork.factory import handoff_answers
    linked = []
    monkeypatch.setattr(handoff_answers, "after_linear_ticket_created",
                        lambda **kwargs: linked.append(kwargs["item"].sources), raising=False)
    task = call(scope, sid, CREATE)
    row = await wait_for_ask(scope, task)
    assert row.linear_write == {"kind": "ticket", "team": "ENG", "priority": 0,
                                "title": CREATE.title, "description": CREATE.description}
    for invalid in ({"decision": "allow_once"}, {"decision": "allow_once", "by_auto": True},
                    {"decision": "allow_rule"}, {"decision": "send_back"}, {"decision": "deny", "note": "later"},
                    {"decision": "allow_once", "by_auto": True, "title": "Auto", "description": "Complete draft"},
                    {"decision": "allow_once", "title": " ", "description": "ok"}):
        with pytest.raises(AskError):
            ask_answer(scope, row.ask_id, **invalid)
    assert provider.created == []
    ask_answer(scope, row.ask_id, decision="allow_once", title="Edited", description="Edited body")
    assert await task == {"id": "ENG-1", "url": provider.issue("ENG-1").url}
    assert len(provider.created) == 1
    assert provider.created[0] | {"id": "uuid"} == {
        "id": "uuid", "priority": 0, "title": "Edited", "description": "Edited body", "parent": None,
    }
    assert linked == [[provider.issue("ENG-1")]]
    assert get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id).sources == linked[0]
    with pytest.raises(LinearRefusal, match="not_allowed"):
        await asyncio.wait_for(call(scope, sid, CREATE, 2), 2)


async def test_same_hook_card_holds_original_inputs_and_edited_decision(caller, factory_work_item_project, provider, monkeypatch):
    _, scope, sid = await signed(caller, factory_work_item_project)
    from cowork.factory import handoff_answers
    monkeypatch.setattr(handoff_answers, "after_linear_ticket_created", lambda **kw: None, raising=False)
    with write_transaction(db_uri=scope.db_uri) as db:
        hook = linear_writes.prepare_hook(db=db, scope=scope, session_id=sid, tool_name=LINEAR_CREATE_TOOL,
                                          arguments=CREATE.model_dump(), ask_id="hook-ticket")
    ask_answer(scope, hook.ask_id, decision="allow_once", title="Edited in the Inbox", description="A different answer")
    assert provider.created == []
    await call(scope, sid, CREATE)
    assert [r.ask_id for r in asks(scope) if r.linear_write] == [hook.ask_id]
    assert provider.created[0]["title"] == "Edited in the Inbox"


async def test_deny_timeout_and_scope_refusals_make_no_writes(caller, factory_work_item_project, provider, monkeypatch):
    item, scope, sid = await signed(caller, factory_work_item_project)
    task = call(scope, sid, CREATE)
    row = await wait_for_ask(scope, task)
    ask_answer(scope, row.ask_id, decision="deny")
    with pytest.raises(LinearRefusal, match="ask_denied"):
        await task
    # The waiting subscriber must stop at the refusal even if the item or Project changes concurrently.
    with pytest.raises(LinearRefusal, match="ask_denied"):
        linear_writes._state(db_uri=scope.db_uri, ask_id=row.ask_id, call_id="subscriber")
    with write_transaction(db_uri=scope.db_uri) as db:
        # As recorded by a harness's confirmation rather than a Cowork window answer.
        declined = db.get(AskRow, row.ask_id)
        declined.answered_in, declined.decision = "tab", "allow_once"
    with pytest.raises(LinearRefusal, match="no_answer"):
        linear_writes._state(db_uri=scope.db_uri, ask_id=row.ask_id, call_id="subscriber")
    from datetime import timedelta
    monkeypatch.setattr(QuestionRequest, "deadline", lambda self, *, now, scope: now + timedelta(seconds=0.25))
    with pytest.raises(LinearRefusal, match="no_answer"):
        await call(scope, sid, CREATE, 2)
    assert [r.state for r in asks(scope) if r.linear_write] == ["answered", "withdrawn"]
    with write_transaction(db_uri=scope.db_uri) as db:
        db.get(FactoryProjectLinearTeam, UUID(scope.project_id)).team_key = "BUG"
        db.get(FactoryWorkItemRow, item.id).sources = [provider.issue("ENG-6").model_dump()]
    with pytest.raises(LinearRefusal, match="not_allowed"):
        await call(scope, sid, CREATE, 3)
    with pytest.raises(LinearRefusal, match="not_allowed"):
        await call(scope, sid, LinearUpdateInput(issue="BUG-2", status="Todo"), 4)
    assert provider.created == provider.updated == []


async def test_update_uses_shown_changes_and_rechecks_project(caller, factory_work_item_project, provider):
    item, scope, sid, _, _ = world(caller, factory_work_item_project, agent="review")
    with write_transaction(db_uri=scope.db_uri) as db:
        db.get(FactoryWorkItemRow, item.id).sources = [provider.issue("ENG-1").model_dump()]
    args = LinearUpdateInput(issue="ENG-1", status="Done")
    task = call(scope, sid, args)
    row = await wait_for_ask(scope, task)
    assert row.linear_write["changes"] == [{"label": "status", "before": "Backlog", "after": "Done"}]
    with pytest.raises(AskError):
        ask_answer(scope, row.ask_id, decision="allow_once", by_auto=True)
    assert not provider.updated
    ask_answer(scope, row.ask_id, decision="deny")
    with pytest.raises(LinearRefusal, match="ask_denied"):
        await task
    task = call(scope, sid, args, 2)
    row = await wait_for_ask(scope, task)
    with write_transaction(db_uri=scope.db_uri) as db:
        db.get(FactoryProjectLinearTeam, UUID(scope.project_id)).team_key = "BUG"
    ask_answer(scope, row.ask_id, decision="allow_once")
    with pytest.raises(LinearRefusal, match="go_changed"):
        await task
    assert provider.updated == []


async def test_parts_share_one_approval_and_partial_receipts_survive(caller, factory_work_item_project, provider, monkeypatch):
    item, scope, sid, token, client = world(caller, factory_work_item_project, agent="build")
    await mcp.library_call(client, token, "step_done", agent_step="plan", summary="Build both", parts=PARTS)
    with write_transaction(db_uri=scope.db_uri) as db:
        plan = db.exec(select(AskRow).where(AskRow.session_id == sid, AskRow.kind == "plan_review")).one()
        settle_in_transaction(session=db, row=plan, decision="approve_review_edits", source="window", answered_in="inbox")
        row = db.get(FactoryWorkItemRow, item.id)
        row.sources = [provider.issue("ENG-12").model_dump()]
        row.parts = [{**p, "state": "proposed"} for p in PARTS]
        row.parts += [{**PARTS[0], "label": "from-combine", "state": "done"}]
        group = linear_writes.open_linear_parts(db=db, scope=scope, session_id=sid)
    def part(label):
        return LinearCreateInput(parent="ENG-12", part_label=label, title="Agent text", description="Ignored")
    with pytest.raises(LinearRefusal, match="invalid_argument"):
        await call(scope, sid, part("from-combine"), 9)
    # A part agent is still a Build launch, but cannot spend the parent's sub-issue grant.
    from cowork.factory import launch_frame
    with monkeypatch.context() as child:
        child.setattr(launch_frame, "launch_part_label", lambda **kw: "a")
        group_args = part("a").model_dump()
        with write_transaction(db_uri=scope.db_uri) as db, pytest.raises(LinearRefusal, match="not_allowed"):
            linear_writes.prepare_hook(db=db, scope=scope, session_id=sid, tool_name=LINEAR_CREATE_TOOL,
                                       arguments=group_args, ask_id="child-sub-issue")
    create = provider.create
    accepted = {}
    def lose_b_reply(**kwargs):
        issue_id = kwargs["id"]
        if issue_id not in accepted:
            accepted[issue_id] = create(**kwargs)
            if kwargs["title"] == "Build b":
                raise LinearRefusal("linear_failed: no reply")
        return accepted[issue_id]
    monkeypatch.setattr(provider, "create", lose_b_reply)
    tasks = [call(scope, sid, part(label), n) for n, label in enumerate(("a", "b"), 1)]
    ask_answer(scope, group.ask_id, decision="allow_once")
    first, failed = await asyncio.gather(*tasks, return_exceptions=True)
    assert first["id"] and str(failed) == "linear_failed: no reply"
    with read_transaction(db_uri=scope.db_uri) as db:
        assert linear_writes.created_part_source(session=db, work_item_id=item.id, label="a").ref == first["id"]
        assert linear_writes.created_part_source(session=db, work_item_id=item.id, label="b") is None
    assert (await call(scope, sid, part("b"), 4))["id"]
    assert sorted(r["title"] for r in provider.created) == ["Build a", "Build b"]
    assert {r["parent"] for r in provider.created} == {"ENG-12"}
    assert len([r for r in asks(scope) if r.linear_write]) == 1
    with pytest.raises(LinearRefusal, match="not_allowed"):
        await call(scope, sid, part("a"), 3)
    with read_transaction(db_uri=scope.db_uri) as db:
        assert {r.target for r in db.exec(select(LinearWriteReceipt))} == {"part:a", "part:b"}
    assert len(provider.created) == 2


async def test_update_lost_response_reuses_original_approval_and_receipt(caller, factory_work_item_project, provider, monkeypatch):
    item, scope, sid, _, _ = world(caller, factory_work_item_project, agent="build")
    with write_transaction(db_uri=scope.db_uri) as db:
        db.get(FactoryWorkItemRow, item.id).sources = [provider.issue("ENG-1").model_dump()]
    args = LinearUpdateInput(issue="ENG-1", status="Done")
    original_update = provider.update

    def lose_first_response(args, changes):
        original_update(args, changes)
        raise LinearRefusal("linear_failed: connection closed after send")

    monkeypatch.setattr(provider, "update", lose_first_response)
    task = call(scope, sid, args)
    row = await wait_for_ask(scope, task)
    ask_answer(scope, row.ask_id, decision="allow_once")
    with pytest.raises(LinearRefusal, match="connection closed"):
        await task
    # On retry a fresh patch preview could be empty or invalid. The authorized before/after values survive.
    monkeypatch.setattr(provider, "preview", lambda args: pytest.fail("recomputed a committed patch"))
    def already_applied(args, changes):
        assert provider.updated == [(args, changes)]
        return provider.issue(args.issue)
    monkeypatch.setattr(provider, "update", already_applied)
    assert (await call(scope, sid, args))["id"] == "ENG-1"
    assert (await call(scope, sid, args))["id"] == "ENG-1"
    assert len([r for r in asks(scope) if r.linear_write]) == len(provider.updated) == 1


def select_team(scope, *, connection="team", team="ENG"):
    """Correct the Project's Linear connection or team, as its settings do."""
    with write_transaction(db_uri=scope.db_uri) as db:
        db.get(Project, UUID(scope.project_id)).code_connections = [{"provider": "linear", "name": connection}]
        row = db.get(FactoryProjectLinearTeam, UUID(scope.project_id))
        row.connection_name, row.team_key = connection, team


async def approve_ticket(scope, sid, n):
    task = call(scope, sid, CREATE, n)
    row = await wait_for_ask(scope, task)
    ask_answer(scope, row.ask_id, decision="allow_once", title=CREATE.title, description=CREATE.description)
    return await task


@pytest.fixture
def failed_create(caller, factory_work_item_project, provider, monkeypatch):
    """A signed Plan whose first approved create failed, and the UUID that create reserved."""
    async def run(*, team="ENG", reason="out_of_scope"):
        _, scope, sid = await signed(caller, factory_work_item_project)
        monkeypatch.setattr("cowork.factory.handoff_answers.after_linear_ticket_created", lambda **_: None)
        select_team(scope, team=team)
        tried = []

        def fail(**kwargs):
            tried.append(kwargs["id"])
            raise LinearRefusal(reason)

        with monkeypatch.context() as broken:
            broken.setattr(provider, "create", fail)
            with pytest.raises(LinearRefusal, match=reason):
                await approve_ticket(scope, sid, 1)
        return scope, sid, tried[0]
    return run


@pytest.mark.parametrize(("first", "corrected"), [
    ({"team": "ENGG"}, {"team": "ENG"}),
    ({"reason": "linear_failed: the key was revoked"}, {"connection": "second"}),
], ids=["team", "connection"])
async def test_a_failed_create_leaves_the_ticket_creatable_once_the_project_is_corrected(
    failed_create, provider, first, corrected,
):
    scope, sid, first_id = await failed_create(**first)
    select_team(scope, **corrected)
    assert (await approve_ticket(scope, sid, 2))["id"] == "ENG-1"
    made, = provider.created
    assert made["id"] != first_id
    assert [source.ref for source in get_work_item(
        db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=scope.work_item_id).sources] == ["ENG-1"]


@pytest.mark.parametrize("corrected", [{"team": "OPS"}, {"connection": "second", "team": "OPS"}],
                         ids=["team", "connection-and-team"])
async def test_an_issue_an_earlier_create_left_behind_gets_no_twin(failed_create, provider, corrected):
    scope, sid, first_id = await failed_create(reason="linear_failed: no reply")
    provider.left[("ENG", first_id)] = provider.issue("ENG-7")
    select_team(scope, **corrected)
    with pytest.raises(LinearRefusal, match="go_changed: an earlier approval already created ENG-7 in team ENG"):
        await approve_ticket(scope, sid, 2)
    assert provider.created == []
    # Once the person archives it, Linear no longer lists it and the ticket can be created.
    provider.left.clear()
    assert (await approve_ticket(scope, sid, 3))["id"] == "ENG-1"
    assert provider.created[0]["id"] != first_id


async def test_a_replaced_connection_takes_over_the_issue_its_team_already_has(failed_create, provider):
    scope, sid, first_id = await failed_create(reason="linear_failed: no reply")
    provider.left[("ENG", first_id)] = provider.issue("ENG-7")
    select_team(scope, connection="second")
    await approve_ticket(scope, sid, 2)
    assert [made["id"] for made in provider.created] == [first_id]


async def test_a_failed_lookup_keeps_the_reserved_id_for_the_next_try(failed_create, provider):
    """Until Linear says whether the earlier create left an issue, another one could be its twin."""
    scope, sid, first_id = await failed_create(team="OPS")
    select_team(scope)
    provider.unreachable = True
    with pytest.raises(LinearRefusal, match="no reply"):
        await approve_ticket(scope, sid, 2)
    with read_transaction(db_uri=scope.db_uri) as db:
        assert db.get(LinearWriteReceipt, (scope.work_item_id, "ticket")).provider_id == first_id
    provider.unreachable = False
    assert (await approve_ticket(scope, sid, 3))["id"] == "ENG-1"
