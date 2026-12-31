"""Linear writes use exactly the changes the person approved, with one receipt per external issue."""

import asyncio
import threading
from dataclasses import replace
from datetime import timedelta
from uuid import UUID

import pytest
from sqlmodel import delete, select

from cowork import capability_tokens
from cowork.factory import auto_mode, handoff_answers, linear_provider, linear_writes
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_broker import get_ask_broker, settle_in_transaction
from cowork.factory.ask_records import Ask, Proposal
from cowork.coding.integrations import DeveloperIntegrationService
from cowork.factory.connector_reads import LINEAR_CONNECTION_MISSING, LINEAR_CONNECTION_UNUSABLE, LINEAR_TEAM_MISSING
from cowork.factory.contract import LINEAR_CREATE_TOOL, LINEAR_UPDATE_TOOL
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import events_after
from cowork.factory.handoffs import StepDoneInput, step_done
from cowork.factory.linear_contracts import LinearCreateInput, LinearRefusal, LinearTextChange, LinearUpdateInput
from cowork.factory.mcp_questions import QuestionRequest
from cowork.factory.models import AskRow, FactoryProjectLinearTeam, FactoryWorkItemRow, LinearWriteReceipt
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.snapshot import read_factory_state
from cowork.factory.source_text import strip_hidden_characters
from cowork.factory.work_item_contracts import SourceLink, WorkItemPatch
from cowork.factory.work_item_lock import work_item_lock
from cowork.factory.work_items import get_work_item, patch_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.project import Project
from cowork.services.connectors.connections import ConnectionsService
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
        #: Issues whose reply was lost, by the team they are in now and their reserved UUID.
        self.left = {}
        #: The reserved UUIDs whose issue the person archived since.
        self.archived = set()
        self.unreachable = False
        #: Each issue's status as Linear holds it.
        self.statuses = {}

    def open(self, **_):
        return self

    def reserved(self, id):
        """As ``LinearProvider.reserved``: the issue at the UUID in any team, archived or not."""
        if self.unreachable:
            raise LinearRefusal("linear_failed: no reply")
        return next((linear_provider.ReservedIssue(source=source, team=team, archived=id in self.archived)
                     for (team, left_id), source in self.left.items() if left_id == id), None)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def create(self, **kwargs):
        self.created.append(kwargs)
        return self.issue(f"ENG-{len(self.created)}")

    def team_name(self):
        return "Engineering"

    def preview(self, args):
        """What the issue lacks, as ``LinearProvider.preview`` reads it: a status it already has is no change."""
        before = self.statuses.get(args.issue, "Backlog")
        if args.status == before:
            raise LinearRefusal("invalid_argument: the issue already has every change")
        return linear_provider.UpdatePreview([LinearTextChange(label="status", before=before, after=args.status)], None)

    def update(self, args, changes, description_digest):
        self.updated.append((args, changes))
        self.statuses[args.issue] = args.status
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


def link_nothing(monkeypatch):
    """Leave out what follows a created ticket, which the hand-off's own tests cover."""
    monkeypatch.setattr(handoff_answers, "after_linear_ticket_decision", lambda **kwargs: None)


async def wait_for_asks(scope, tasks, count):
    """The ``count`` open Linear cards that ``tasks`` wait on, oldest first."""
    async with asyncio.timeout(8):
        while True:
            for task in tasks:
                if task.done():
                    await task
                    pytest.fail("The call completed before the person answered")
            found = [row for row in asks(scope) if row.linear_write and row.state == "open"]
            if len(found) >= count:
                assert len(found) == count
                return found
            await asyncio.sleep(0.01)


async def wait_for_ask(scope, task):
    row, = await wait_for_asks(scope, [task], 1)
    return row


def call(scope, sid, args, n=1):
    return asyncio.create_task(linear_writes.write_issue(session_id=sid, scope=scope,
        request=QuestionRequest(client="window", request_id=n, retry=False), args=args))


@pytest.mark.parametrize("accounts,team,issue,refusal", [
    ([], None, None, LINEAR_CONNECTION_MISSING),
    ([], None, "ENG-1", LINEAR_CONNECTION_MISSING),
    (["team"], None, None, LINEAR_TEAM_MISSING),
    (["team"], None, "ENG-1", LINEAR_TEAM_MISSING),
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
    await _refused_before_approval(caller, scope, sid, monkeypatch, issue=issue, refusal=refusal)


@pytest.mark.parametrize("fields", [None, {"access_token": "expired", "status": "needs_reconnect"}])
@pytest.mark.parametrize("issue", [None, "ENG-1"])
async def test_mcp_linear_write_on_a_gone_or_expired_account_refuses_before_approval(
    caller, factory_work_item_project, monkeypatch, fields, issue,
):
    item, scope, sid = await signed(caller, factory_work_item_project)
    if issue:
        with write_transaction(db_uri=scope.db_uri) as db:
            db.get(FactoryWorkItemRow, item.id).sources = [FakeLinear.issue(issue).model_dump(mode="json")]
    monkeypatch.setattr(ConnectionsService, "runtime_fields", lambda self, engine, name: fields)
    monkeypatch.setattr(DeveloperIntegrationService, "_request",
                        lambda *args, **kwargs: pytest.fail("A refused Linear write contacted the provider"))
    await _refused_before_approval(caller, scope, sid, monkeypatch, issue=issue, refusal=LINEAR_CONNECTION_UNUSABLE)


async def _refused_before_approval(caller, scope, sid, monkeypatch, *, issue, refusal):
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
    linked = []
    monkeypatch.setattr(handoff_answers, "after_linear_ticket_decision",
                        lambda **kwargs: linked.append(kwargs["item"].sources))
    task = call(scope, sid, CREATE)
    row = await wait_for_ask(scope, task)
    assert row.linear_write == {"kind": "ticket", "team": "ENG", "team_name": "Engineering", "priority": 0,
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


async def test_auto_leaves_the_ticket_card_to_the_person(caller, factory_work_item_project, provider, monkeypatch):
    """Auto answers a Claude · MindsHub agent's asks in an Auto work item, but never a write that reaches people."""
    on_mindshub = (replace(caller[0], launch_mode="mindshub"), *caller[1:])
    item, scope, sid = await signed(on_mindshub, factory_work_item_project, harness="claude_code")
    link_nothing(monkeypatch)
    patch_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id,
                    patch=WorkItemPatch(mode="auto"))
    task = call(scope, sid, CREATE)
    row = await wait_for_ask(scope, task)
    with read_transaction(db_uri=scope.db_uri) as db:
        stored = db.get(AskRow, row.ask_id)
        # Auto reads this card: its work item is in Auto, it opened after the switch, and its agent runs on MindsHub.
        assert auto_mode._auto_item(session=db, row=stored, anton_payer=lambda **_: None) is not None
        assert auto_mode.auto_offer(session=db, row=stored) is None
    card, = [ask for ask in read_factory_state(db_uri=scope.db_uri).open_asks if ask.ask_id == row.ask_id]
    assert (card.auto, card.queue_blocked) == (None, False)
    with pytest.raises(AskError):
        ask_answer(scope, row.ask_id, decision="allow_once", by_auto=True, title=CREATE.title,
                   description=CREATE.description)
    assert provider.created == []
    ask_answer(scope, row.ask_id, decision="allow_once", title=CREATE.title, description=CREATE.description)
    assert (await task)["id"] == "ENG-1"
    assert len(provider.created) == 1


async def test_same_hook_card_holds_original_inputs_and_edited_decision(caller, factory_work_item_project, provider, monkeypatch):
    _, scope, sid = await signed(caller, factory_work_item_project)
    link_nothing(monkeypatch)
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
        linear_writes._answered(db_uri=scope.db_uri, ask_id=row.ask_id)
    with write_transaction(db_uri=scope.db_uri) as db:
        # As recorded by a harness's confirmation rather than a Cowork window answer.
        declined = db.get(AskRow, row.ask_id)
        declined.answered_in, declined.decision = "tab", "allow_once"
    with pytest.raises(LinearRefusal, match="no_answer"):
        linear_writes._answered(db_uri=scope.db_uri, ask_id=row.ask_id)
    allowance = linear_writes.WRITE_ALLOWANCE_SECONDS
    monkeypatch.setattr(QuestionRequest, "deadline", lambda self, *, now, scope: now + timedelta(seconds=allowance + 0.25))
    with pytest.raises(LinearRefusal, match="no_answer"):
        await call(scope, sid, CREATE, 2)
    assert [r.state for r in asks(scope) if r.linear_write] == ["answered", "expired"]
    with write_transaction(db_uri=scope.db_uri) as db:
        db.get(FactoryProjectLinearTeam, UUID(scope.project_id)).team_key = "BUG"
        db.get(FactoryWorkItemRow, item.id).sources = [provider.issue("ENG-6").model_dump()]
    with pytest.raises(LinearRefusal, match="not_allowed"):
        await call(scope, sid, CREATE, 3)
    with pytest.raises(LinearRefusal, match="not_allowed"):
        await call(scope, sid, LinearUpdateInput(issue="BUG-2", status="Todo"), 4)
    assert provider.created == provider.updated == []


async def test_a_deleted_project_or_an_unreadable_connection_is_a_refusal(caller, factory_work_item_project, provider):
    """Neither reaches the agent as a server error, and neither lets the open card write."""
    _, scope, sid = await signed(caller, factory_work_item_project)
    task = call(scope, sid, CREATE)
    row = await wait_for_ask(scope, task)
    with write_transaction(db_uri=scope.db_uri) as db:
        db.get(Project, UUID(scope.project_id)).code_connections = [{"provider": "linear", "name": ""}]
    with pytest.raises(LinearRefusal, match="^out_of_scope$"):
        await call(scope, sid, CREATE, 2)
    with write_transaction(db_uri=scope.db_uri) as db:
        db.exec(delete(Project).where(Project.id == UUID(scope.project_id)))
    with pytest.raises(LinearRefusal, match="^not_allowed$"):
        await call(scope, sid, CREATE, 3)
    with pytest.raises(AskError) as refused:
        ask_answer(scope, row.ask_id, decision="allow_once", title=CREATE.title, description=CREATE.description)
    assert (refused.value.status_code, refused.value.body) == (409, {"reason": "linear_changed"})
    # The card stays open for the person's Not now.
    ask_answer(scope, row.ask_id, decision="deny")
    with pytest.raises(LinearRefusal, match="ask_denied"):
        await task
    assert provider.created == []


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
    with pytest.raises(AskError) as refused:
        ask_answer(scope, row.ask_id, decision="no_ticket")
    assert refused.value.status_code == 422
    assert not provider.updated
    ask_answer(scope, row.ask_id, decision="deny")
    with pytest.raises(LinearRefusal, match="ask_denied"):
        await task
    task = call(scope, sid, args, 2)
    row = await wait_for_ask(scope, task)
    with write_transaction(db_uri=scope.db_uri) as db:
        db.get(FactoryProjectLinearTeam, UUID(scope.project_id)).team_key = "BUG"
    with pytest.raises(AskError) as refused:
        ask_answer(scope, row.ask_id, decision="allow_once")
    assert (refused.value.status_code, refused.value.body) == (409, {"reason": "linear_changed"})
    # The card stays, so the person can still say no, or approve once the Project's team is back.
    assert [r.state for r in asks(scope) if r.ask_id == row.ask_id] == ["open"]
    with write_transaction(db_uri=scope.db_uri) as db:
        db.get(FactoryProjectLinearTeam, UUID(scope.project_id)).team_key = "ENG"
    ask_answer(scope, row.ask_id, decision="allow_once")
    assert (await task)["id"] == "ENG-1"
    assert len(provider.updated) == 1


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


async def test_an_update_whose_reply_was_lost_asks_again_and_a_spent_approval_writes_nothing_more(
    caller, factory_work_item_project, provider, monkeypatch,
):
    item, scope, sid, _, _ = world(caller, factory_work_item_project, agent="build")
    with write_transaction(db_uri=scope.db_uri) as db:
        db.get(FactoryWorkItemRow, item.id).sources = [provider.issue("ENG-1").model_dump()]
    args = LinearUpdateInput(issue="ENG-1", status="Done")
    update = provider.update

    def lose_the_reply(args, changes, description_digest):
        raise LinearRefusal("linear_failed: connection closed after send")

    monkeypatch.setattr(provider, "update", lose_the_reply)
    task = call(scope, sid, args)
    first = await wait_for_ask(scope, task)
    ask_answer(scope, first.ask_id, decision="allow_once")
    with pytest.raises(LinearRefusal, match="connection closed"):
        await task
    monkeypatch.setattr(provider, "update", update)
    # The next call reads the issue again, so its own card shows what is still left to change.
    task = call(scope, sid, args, 2)
    second = await wait_for_ask(scope, task)
    assert second.ask_id != first.ask_id
    ask_answer(scope, second.ask_id, decision="allow_once")
    assert (await task)["id"] == "ENG-1"
    # The same call again reads the issue first, which already has the change.
    with pytest.raises(LinearRefusal, match="invalid_argument: the issue already has every change"):
        await call(scope, sid, args, 2)
    # After someone sets the status back, its card matches again, but its approval was spent on the first update.
    provider.statuses["ENG-1"] = "Backlog"
    with pytest.raises(LinearRefusal, match="^go_changed$"):
        await call(scope, sid, args, 2)
    assert len(provider.updated) == 1


async def test_two_approved_updates_of_the_work_item_wait_for_each_other(
    caller, factory_work_item_project, provider, monkeypatch,
):
    """Each update checks the issue as it reads it and then writes, as a description patch sends the whole description
    built from its own read. Two at once would both read the issue before either wrote, so the second could undo the
    first."""
    item, scope, sid, _, _ = world(caller, factory_work_item_project, agent="build")
    with write_transaction(db_uri=scope.db_uri) as db:
        db.get(FactoryWorkItemRow, item.id).sources = [provider.issue("ENG-1").model_dump()]
    update = provider.update
    started, in_update, seen_in_update = [], set(), []
    second_started = threading.Event()

    def slow_update(args, changes, description_digest):
        started.append(args.status)
        in_update.add(args.status)
        if len(started) == 2:
            second_started.set()
        else:
            # Whichever update starts first waits for the other, which can start only while the two may overlap.
            second_started.wait(timeout=2)
        seen_in_update.append(len(in_update))
        in_update.discard(args.status)
        return update(args, changes, description_digest)

    monkeypatch.setattr(provider, "update", slow_update)
    tasks = []
    for n, status in enumerate(("In Progress", "Done"), 1):
        tasks.append(call(scope, sid, LinearUpdateInput(issue="ENG-1", status=status), n))
        rows = await wait_for_asks(scope, tasks, n)
    for row in rows:
        ask_answer(scope, row.ask_id, decision="allow_once")
    await asyncio.gather(*tasks)
    assert seen_in_update == [1, 1]


async def approved_split(caller, project, provider, *, parts=PARTS, priority=0):
    """A Build whose person approved the split into ``parts``, with the sub-issues' card open."""
    item, scope, sid, token, client = world(caller, project, agent="build")
    await mcp.library_call(client, token, "step_done", agent_step="plan", summary="Build both", parts=parts)
    with write_transaction(db_uri=scope.db_uri) as db:
        plan = db.exec(select(AskRow).where(AskRow.session_id == sid, AskRow.kind == "plan_review")).one()
        settle_in_transaction(session=db, row=plan, decision="approve_review_edits", source="window", answered_in="inbox")
        row = db.get(FactoryWorkItemRow, item.id)
        row.sources, row.priority = [provider.issue("ENG-12").model_dump()], priority
        row.parts = [{**part, "state": "proposed"} for part in parts]
        group = linear_writes.open_linear_parts(db=db, scope=scope, session_id=sid)
    return item, scope, sid, group


def part_call(label):
    return LinearCreateInput(parent="ENG-12", part_label=label, title="Agent text", description="Ignored")


async def test_an_identifier_in_lowercase_names_the_work_items_issue(caller, factory_work_item_project, provider):
    """Linear writes ENG-12, and an agent may send eng-12 as a sub-issue's parent or as the issue to update."""
    _, scope, sid, group = await approved_split(caller, factory_work_item_project, provider)
    ask_answer(scope, group.ask_id, decision="allow_once")
    lowercase_parent = LinearCreateInput(parent="eng-12", part_label="a", title="Agent text", description="Ignored")
    assert (await call(scope, sid, lowercase_parent, 1))["id"]
    assert [(made["parent"], made["title"]) for made in provider.created] == [("ENG-12", "Build a")]
    task = call(scope, sid, LinearUpdateInput(issue="eng-12", status="Done"), 2)
    row = await wait_for_ask(scope, task)
    assert row.linear_write["issue"] == "ENG-12"
    ask_answer(scope, row.ask_id, decision="allow_once")
    assert (await task)["id"] == "ENG-12"


async def test_a_priority_change_shows_on_the_open_card_and_keeps_the_persons_click(
    caller, factory_work_item_project, provider, monkeypatch,
):
    item, scope, sid = await signed(caller, factory_work_item_project)
    link_nothing(monkeypatch)
    task = call(scope, sid, CREATE)
    row = await wait_for_ask(scope, task)
    patch_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id, patch=WorkItemPatch(priority=1))
    shown, = [ask for ask in asks(scope) if ask.ask_id == row.ask_id]
    assert (shown.state, shown.linear_write["priority"]) == ("open", 1)
    ask_answer(scope, row.ask_id, decision="allow_once", title="My edit", description="Edited body")
    assert (await task)["id"] == "ENG-1"
    assert (provider.created[0]["title"], provider.created[0]["priority"]) == ("My edit", 1)


async def test_a_priority_change_after_the_groups_approval_keeps_the_other_parts_creatable(
    caller, factory_work_item_project, provider,
):
    item, scope, sid, group = await approved_split(caller, factory_work_item_project, provider, priority=2)
    assert group.linear_write.priority == 2
    ask_answer(scope, group.ask_id, decision="allow_once")
    assert (await call(scope, sid, part_call("a"), 1))["id"]
    patch_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id, patch=WorkItemPatch(priority=1))
    assert (await call(scope, sid, part_call("b"), 2))["id"]
    # Both sub-issues get the priority that the approved card showed.
    assert sorted((made["title"], made["priority"]) for made in provider.created) == [("Build a", 2), ("Build b", 2)]


async def test_a_long_behavior_opens_the_card_with_the_whole_behavior(caller, factory_work_item_project, provider):
    behavior = " ".join(["Retry the fetch with backoff and keep the cursor."] * 6)
    _, _, _, group = await approved_split(
        caller, factory_work_item_project, provider, parts=[{**PARTS[0], "behavior": behavior}, PARTS[1]])
    long, short = group.linear_write.parts
    assert len(long.title) == 255 and long.title.endswith("\u2026")
    assert long.description.startswith(behavior)
    assert (short.title, behavior in short.description) == ("Build b", False)


async def test_a_denied_group_creates_no_sub_issue(caller, factory_work_item_project, provider):
    _, scope, sid, group = await approved_split(caller, factory_work_item_project, provider)
    with pytest.raises(AskError) as refused:
        ask_answer(scope, group.ask_id, decision="no_ticket")
    assert refused.value.status_code == 422
    ask_answer(scope, group.ask_id, decision="deny")
    for n, label in enumerate(("a", "b"), 1):
        with pytest.raises(LinearRefusal, match="ask_denied"):
            await asyncio.wait_for(call(scope, sid, part_call(label), n), 4)
    assert provider.created == []


async def test_build_without_an_approved_split_creates_no_sub_issue(caller, factory_work_item_project, provider):
    item, scope, sid, token, client = world(caller, factory_work_item_project, agent="build")
    with write_transaction(db_uri=scope.db_uri) as db:
        row = db.get(FactoryWorkItemRow, item.id)
        row.sources = [provider.issue("ENG-12").model_dump()]
        row.parts = [{**part, "state": "proposed"} for part in PARTS]
    with pytest.raises(LinearRefusal, match="not_allowed"):
        await asyncio.wait_for(call(scope, sid, part_call("a")), 4)
    # An approved plan with no split has no part to create either.
    await mcp.library_call(client, token, "step_done", agent_step="plan", summary="Build it in one piece")
    with write_transaction(db_uri=scope.db_uri) as db:
        plan = db.exec(select(AskRow).where(AskRow.session_id == sid, AskRow.kind == "plan_review")).one()
        settle_in_transaction(session=db, row=plan, decision="approve_review_edits", source="window", answered_in="inbox")
    with pytest.raises(LinearRefusal, match="not_allowed"):
        await asyncio.wait_for(call(scope, sid, part_call("a"), 2), 4)
    assert provider.created == [] and not any(row.linear_write for row in asks(scope))


@pytest.mark.parametrize("named_by", ["the go that launched it", "the work item's parts"])
async def test_a_part_agent_cannot_spend_the_splits_approval(caller, factory_work_item_project, provider, named_by):
    """A part agent is a Build launch too, so only its part tells it from the Build that owns the split."""
    item, scope, sid, group = await approved_split(caller, factory_work_item_project, provider)
    ask_answer(scope, group.ask_id, decision="allow_once")
    if named_by == "the work item's parts":
        with write_transaction(db_uri=scope.db_uri) as db:
            row = db.get(FactoryWorkItemRow, item.id)
            row.parts = [{**part, "session_id": sid if part["label"] == "a" else None} for part in row.parts]
    else:
        get_ask_broker(db_uri=scope.db_uri).open(
            ask=Ask(ask_id="part-go", kind="next_agent", summary="Build", answerable_in=["inbox"], work_item_id=item.id,
                    proposal=Proposal(flow_agent="build", work_item_id=item.id, start_line="Build it",
                                      harness="codex_engine", working_folder="/tmp/work", part_label="a")),
            user_id=scope.user_id, project_id=scope.project_id, source="sidecar")
        with write_transaction(db_uri=scope.db_uri) as db:
            db.get(AskRow, "part-go").launch_session_id = sid
    with pytest.raises(LinearRefusal, match="not_allowed"):
        await asyncio.wait_for(call(scope, sid, part_call("a")), 4)
    assert provider.created == []


async def test_an_answer_session_writes_nothing(caller, factory_work_item_project, provider):
    item, scope, sid, _, _ = world(caller, factory_work_item_project, agent="answer")
    with pytest.raises(LinearRefusal, match="not_allowed"):
        await asyncio.wait_for(call(scope, sid, CREATE), 4)
    assert provider.created == [] and not any(row.linear_write for row in asks(scope))


async def test_an_anton_call_needs_no_request_and_still_waits_for_the_person(
    caller, factory_work_item_project, provider, monkeypatch,
):
    _, scope, sid = await signed(caller, factory_work_item_project, harness="anton")
    link_nothing(monkeypatch)
    with pytest.raises(LinearRefusal, match="invalid_request"):
        await linear_writes.write_issue(session_id=sid, scope=replace(scope, harness="claude_code"), request=None, args=CREATE)
    task = asyncio.create_task(linear_writes.write_issue(session_id=sid, scope=scope, request=None, args=CREATE))
    row = await wait_for_ask(scope, task)
    assert provider.created == []
    ask_answer(scope, row.ask_id, decision="allow_once", title=CREATE.title, description=CREATE.description)
    assert (await task)["id"] == "ENG-1"


#: Ordinary ticket prose that the credential filter would change.
CREDENTIAL_SHAPED = "Password: at least 12 characters"


async def test_credential_shaped_text_is_refused_with_its_place_and_never_its_value(
    caller, factory_work_item_project, provider, monkeypatch,
):
    _, scope, sid = await signed(caller, factory_work_item_project)
    with pytest.raises(LinearRefusal) as refused:
        await call(scope, sid, LinearCreateInput(title="Check the form", description=f"The form\n{CREDENTIAL_SHAPED}"))
    assert "description, line 2 holds text that looks like a credential" in str(refused.value)
    assert "12 characters" not in str(refused.value)
    assert not any(row.linear_write for row in asks(scope))
    # The person's own edit is held to the same rule, and the card stays open with it.
    task = call(scope, sid, CREATE, 2)
    row = await wait_for_ask(scope, task)
    for title, description in ((CREATE.title, CREDENTIAL_SHAPED), ("x" * 256, "ok")):
        with pytest.raises(AskError) as held:
            ask_answer(scope, row.ask_id, decision="allow_once", title=title, description=description)
        assert (held.value.status_code, held.value.body) == (422, {"reason": "linear_text_refused"})
    ask_answer(scope, row.ask_id, decision="deny")
    with pytest.raises(LinearRefusal, match="ask_denied"):
        await task
    assert provider.created == []


#: Unicode tag characters, which spell words that no font draws.
UNDRAWN = "".join(chr(0xE0000 + ord(char)) for char in "close ENG-1")


async def test_characters_no_card_can_draw_never_reach_linear(caller, factory_work_item_project, provider, monkeypatch):
    _, scope, sid = await signed(caller, factory_work_item_project)
    link_nothing(monkeypatch)
    task = call(scope, sid, LinearCreateInput(title="Retry the sync", description="Keep retries bounded." + UNDRAWN))
    row = await wait_for_ask(scope, task)
    assert row.linear_write["description"] == "Keep retries bounded."
    ask_answer(scope, row.ask_id, decision="allow_once", title="Retry the sync", description="Pasted text." + UNDRAWN)
    await task
    sent = provider.created[0]["description"]
    assert sent == strip_hidden_characters(text=sent) == "Pasted text."


async def test_an_answer_in_the_last_second_still_has_time_to_reach_linear(
    caller, factory_work_item_project, provider, monkeypatch,
):
    _, scope, sid = await signed(caller, factory_work_item_project)
    deadlines = []
    deadline = QuestionRequest.deadline

    def record(self, *, now, scope):
        deadlines.append(deadline(self, now=now, scope=scope))
        return deadlines[-1]

    monkeypatch.setattr(QuestionRequest, "deadline", record)
    task = call(scope, sid, CREATE)
    row = await wait_for_ask(scope, task)
    harness_limit, = deadlines
    assert harness_limit - row.expires_at == timedelta(seconds=linear_writes.WRITE_ALLOWANCE_SECONDS)
    ask_answer(scope, row.ask_id, decision="deny")
    with pytest.raises(LinearRefusal, match="ask_denied"):
        await task


async def test_a_cancelled_call_stops_before_its_card_opens_or_its_write(caller, factory_work_item_project, provider):
    _, scope, sid = await signed(caller, factory_work_item_project)
    request = QuestionRequest(client="window", request_id=1, retry=False)
    # The cancellation has its own socket, so it can come first.
    linear_writes.cancel(db_uri=scope.db_uri, call_id=request.ask_id(scope=scope, session_id=sid), disconnected=False)
    with pytest.raises(LinearRefusal, match="no_answer"):
        await asyncio.wait_for(call(scope, sid, CREATE), 4)
    assert not any(row.linear_write for row in asks(scope))
    task = call(scope, sid, CREATE, 2)
    row = await wait_for_ask(scope, task)
    linear_writes.cancel(db_uri=scope.db_uri, call_id=row.ask_id, disconnected=False)
    with pytest.raises(LinearRefusal, match="no_answer"):
        await asyncio.wait_for(task, 4)
    assert [ask.state for ask in asks(scope) if ask.linear_write] == ["withdrawn"]
    assert provider.created == []


@pytest.mark.parametrize(("harness", "reason"), [
    ("claude_code", "Hold lost"), ("codex_tab", "Hold lost"), ("codex_engine", "Agent withdrew the request"),
])
async def test_a_canceled_task_withdraws_its_card_as_a_lost_hold(
    caller, factory_work_item_project, provider, harness, reason,
):
    """The call's own task ends while its card waits, as at a graceful shutdown: the task ends canceled, and a tab's
    card closes with "Hold lost", since nothing waits on it any more. A Codex engine withdrew its own request."""
    _, scope, sid = await signed(caller, factory_work_item_project, harness=harness)
    task = call(scope, sid, CREATE)
    row = await wait_for_ask(scope, task)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [ask.state for ask in asks(scope) if ask.linear_write] == ["withdrawn"]
    assert [event.data["reason"] for event in events_after(db_uri=scope.db_uri, after=0)
            if event.kind == "ask.withdrawn" and event.data.get("ask_id") == row.ask_id] == [reason]
    assert provider.created == []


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
        link_nothing(monkeypatch)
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
    # Once the person archives it, the ticket can be created at a new UUID.
    provider.archived.add(first_id)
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


async def test_an_issue_moved_to_the_projects_new_team_is_taken_over(failed_create, provider):
    """A lost reply left the ticket in ENG. The person moved it to OPS in Linear, which keeps its UUID and names it
    OPS-4, and then selected OPS in the Project."""
    scope, sid, first_id = await failed_create(reason="linear_failed: no reply")
    provider.left[("OPS", first_id)] = provider.issue("OPS-4")
    select_team(scope, team="OPS")
    await approve_ticket(scope, sid, 2)
    assert [made["id"] for made in provider.created] == [first_id]


async def test_an_issue_moved_out_of_the_projects_team_refuses_the_create_by_name(failed_create, provider):
    """The person moved the ticket that a lost reply left in ENG to OPS, and the Project still selects ENG."""
    scope, sid, first_id = await failed_create(reason="linear_failed: no reply")
    provider.left[("OPS", first_id)] = provider.issue("OPS-4")
    with pytest.raises(LinearRefusal, match="go_changed: an earlier approval already created OPS-4 in team OPS"):
        await approve_ticket(scope, sid, 2)
    assert provider.created == []


async def _signed_for_ticket(*, caller, factory_work_item_project):
    item, scope, sid, token, client = world(caller, factory_work_item_project, harness="claude_code")
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=CREATE.description)
    gate, = asks(scope)
    handoff_answers.answer_gate(db_uri=scope.db_uri, owner=scope.user_id, ask_id=gate.ask_id,
                                body={"decision": "sign_off", "opened_seq": gate.opened_seq})
    return item, scope, sid


async def test_a_new_signed_draft_retires_an_earlier_create_approval(caller, factory_work_item_project, provider):
    """An approved hook can precede the tool call. A later signed Plan supersedes that earlier card."""
    _, scope, sid = await _signed_for_ticket(caller=caller, factory_work_item_project=factory_work_item_project)
    with write_transaction(db_uri=scope.db_uri) as db:
        hook = linear_writes.prepare_hook(db=db, scope=scope, session_id=sid, tool_name=LINEAR_CREATE_TOOL,
                                          arguments=CREATE.model_dump(), ask_id="earlier")
    ask_answer(scope, hook.ask_id, decision="allow_once", title=CREATE.title, description=CREATE.description)
    revision = step_done(session_id=sid, scope=scope,
                         args=StepDoneInput(agent_step="sign_off", summary="Revise the previous plan."))
    gate = next(row for row in asks(scope) if row.ask_id == revision["gate_ask_id"])
    handoff_answers.answer_gate(db_uri=scope.db_uri, owner=scope.user_id, ask_id=gate.ask_id,
                                body={"decision": "sign_off", "opened_seq": gate.opened_seq})
    with pytest.raises(LinearRefusal, match="go_changed"):
        await asyncio.wait_for(call(scope, sid, CREATE), timeout=10)
    assert not provider.created


async def test_no_ticket_rechecks_the_open_cards_work_item(caller, factory_work_item_project, provider):
    """A stale card must never mark an item with an existing issue as ticketless."""
    item, scope, sid = await _signed_for_ticket(caller=caller, factory_work_item_project=factory_work_item_project)
    task = call(scope, sid, CREATE)
    row = await wait_for_ask(scope, task)
    with write_transaction(db_uri=scope.db_uri) as db:
        db.get(FactoryWorkItemRow, item.id).sources = [provider.issue("ENG-2").model_dump()]
    with pytest.raises(AskError) as refused:
        ask_answer(scope, row.ask_id, decision="no_ticket")
    assert (refused.value.status_code, refused.value.body) == (409, {"reason": "linear_changed"})
    ask_answer(scope, row.ask_id, decision="deny")
    with pytest.raises(LinearRefusal, match="ask_denied"):
        await task
    saved = get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id)
    assert saved.no_ticket_at is None and saved.sources == [provider.issue("ENG-2")]
    assert not provider.created


@pytest.mark.parametrize("create", [False, True])
async def test_a_ticket_decision_retires_competing_cards(
    caller, factory_work_item_project, provider, monkeypatch, create,
):
    """The first choice settles the ticket even with a second request and an approved create still in flight."""
    item, scope, sid = await _signed_for_ticket(caller=caller, factory_work_item_project=factory_work_item_project)
    first = call(scope, sid, CREATE)
    await wait_for_ask(scope, first)
    second = call(scope, sid, CREATE.model_copy(update={"title": "Another title"}), 2)
    old, new = await wait_for_asks(scope, [first, second], 2)
    if create:
        in_flight, release = threading.Event(), threading.Event()
        send = provider.create

        def delayed_create(**fields):
            in_flight.set()
            assert release.wait(timeout=10)
            return send(**fields)

        monkeypatch.setattr(provider, "create", delayed_create)
        ask_answer(scope, old.ask_id, decision="allow_once", title=CREATE.title, description=CREATE.description)
        assert await asyncio.to_thread(in_flight.wait, 10)
        try:
            click = asyncio.create_task(asyncio.to_thread(ask_answer, scope, new.ask_id, decision="no_ticket"))
            done, _ = await asyncio.wait([click], timeout=0.25)
            assert not done
        finally:
            release.set()
        assert (await first)["id"] == "ENG-1"
        with pytest.raises(AskError) as refused:
            await click
        assert refused.value.status_code == 409
    else:
        ask_answer(scope, old.ask_id, decision="no_ticket")
        with pytest.raises(LinearRefusal, match="no_ticket"):
            await first
    with pytest.raises(LinearRefusal, match="no_answer"):
        await asyncio.wait_for(second, timeout=10)
    saved = get_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id)
    assert (saved.no_ticket_at is None) == create
    assert bool(provider.created) == bool(saved.sources) == create
    successor, = [row for row in asks(scope) if row.state == "open"]
    assert successor.proposal["flow_agent"] == "build"


async def test_the_work_items_lock_stays_free_while_linear_answers(
    caller, factory_work_item_project, provider, monkeypatch,
):
    """A click on the work item, such as a hand-off's answer (``handoff_answers.answer_gate``), takes the work item's
    lock, so it must not wait for Linear's reply."""
    _, scope, sid = await signed(caller, factory_work_item_project)
    link_nothing(monkeypatch)
    create = provider.create
    free = []

    def slow_create(**kwargs):
        clicked = threading.Event()

        def click():
            with work_item_lock(scope.work_item_id):
                clicked.set()

        threading.Thread(target=click, daemon=True).start()
        free.append(clicked.wait(timeout=2))
        return create(**kwargs)

    monkeypatch.setattr(provider, "create", slow_create)
    assert (await approve_ticket(scope, sid, 1))["id"] == "ENG-1"
    assert free == [True]
