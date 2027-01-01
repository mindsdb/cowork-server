"""Factory global search through the real search router, with two accounts in one store."""

import unicodedata
from datetime import UTC, datetime, timedelta
from typing import get_args
from uuid import UUID, uuid4

import pytest
from sqlalchemy import event
from sqlmodel import SQLModel, delete, select

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE
from cowork.db.session import get_engine
from cowork.db.units import unit_session
from cowork.factory.ask_broker import get_ask_broker, settle_in_transaction
from cowork.factory.ask_records import Ask, AskKind, Grant, Handoff, Proposal, ProposedPart, ask_row
from cowork.factory.contract import FACTORY_LIBRARY_PAGES_PATH, FACTORY_SIGNED_IN_HEADER
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.events import (
    END_AGENT_REASON, ReasonData, SessionEnded, SessionLaunching, SessionLaunchingData, SessionTrustPending,
)
from cowork.factory.go_records import GoPick, record_go
from cowork.factory.findings_document import findings_page_id
from cowork.factory.library import trash_page, write_page
from cowork.factory.library_contracts import SourcePageCreate, SourceText
from cowork.factory.library_intake import create_source_page
from cowork.factory.library_folder import list_library_folder
from cowork.factory.models import (
    FactorySessionRow,
    FactoryWorkItemRow,
    LibraryPageRow,
    MailMessage,
    PageVersionRow,
)
from cowork.factory.search import FACTORY_SEARCH_PATH, SEARCH_BLOCKING_ASK_KINDS, _agents, _work_items
from cowork.factory.stage_steps import StageStep, default_steps
from cowork.factory.work_item_contracts import WorkItemCreate, new_work_item_id, short_work_item_id
from cowork.factory.work_items import create_work_item, join_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.services.conversations import ConversationService
from tests._launch_handoff import PROOF
from tests.factory.conftest import _set_folder
from tests.factory.kept_cards import kept_card

WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF, FACTORY_SIGNED_IN_HEADER: "1"}


def _launch(*, db_uri, owner, project, item, session_id, name, harness="claude_code"):
    append_event(db_uri=db_uri, event=SessionLaunching(
        user_id=owner, project_id=project, work_item_id=item, session_id=session_id, harness=harness, source="launcher",
        data=SessionLaunchingData(name=name, flow_agent="build", mode="manual", model="test-model", effort="high"),
    ))


def _mail(*, db, owner, project, sender, recipient, subject, message_id):
    db.add(MailMessage(
        id=message_id, user_id=owner, project_id=project, from_session=sender, to_session=recipient,
        subject=subject, body="A zebra appears only in a body", kind="mail" if sender else "notice",
        created_at=datetime.now(UTC),
    ))


def _search(*, client, q):
    response = client.get(FACTORY_SEARCH_PATH, params={"q": q}, headers=WINDOW)
    assert response.status_code == 200, response.text
    return response.json()["results"]


def _change_item(*, db, item, **changes):
    row = db.get(FactoryWorkItemRow, item.id)
    for field, value in changes.items():
        setattr(row, field, value)


def _set_agent_state(*, db, session_id, state):
    row = db.get(FactorySessionRow, session_id)
    # A new dict marks the JSON column as changed.
    row.projection = {**row.projection, "state": state}


@pytest.mark.usefixtures("handoff_held")
def test_four_groups_match_only_their_fields_across_the_signed_in_accounts_projects(
    factory_home, factory_work_item_project, add_factory_project, write_report, library_api, monkeypatch,
):
    uri, project = factory_home.db_uri, factory_work_item_project
    other_project = add_factory_project(name="another")
    foreign = create_work_item(db_uri=uri, owner_user_id="other", project_id=project,
                               item=WorkItemCreate(title="Login flake in another account"))
    item = create_work_item(db_uri=uri, owner_user_id="owner", project_id=project,
                            item=WorkItemCreate(title="Fix the login flake", work_kind="small_fix"))
    _launch(db_uri=uri, owner="owner", project=project, item=item.id, session_id="agent-a", name="Start agent")
    _launch(db_uri=uri, owner="other", project=project, item=foreign.id, session_id="agent-b", name="Private login flake")
    _launch(db_uri=uri, owner="owner", project=other_project, item=None, session_id="agent-c", name="Another agent")
    page = write_report("Login flake: a shared fixture", "zebra", project=other_project, work_item_id=None)
    trash_page(db_uri=uri, owner_user_id="owner", page_id=findings_page_id(item.id))

    with write_transaction(db_uri=uri) as db:
        _change_item(db=db, item=item, state="in_progress", flow_step="review", agent_step="fix_plan")
        # Its agent determines the work item when the ask carries no explicit item ID.
        db.add(ask_row(ask=Ask(ask_id="ask-a", kind="question", session_id="agent-a", summary="Ready?",
                               answerable_in=["inbox"]), user_id="owner", project_id=project, source="sidecar"))
        _mail(db=db, owner="owner", project=project, sender="agent-a", recipient="user", subject="Login flake fixture", message_id="mail-a")
        _mail(db=db, owner="other", project=project, sender="agent-b", recipient="user", subject="Login flake", message_id="mail-b")
        _mail(db=db, owner="owner", project=project, sender=None, recipient="agent-a", subject="Login flake notice", message_id="notice")
        # References into a different account/project cannot import their labels.
        _mail(db=db, owner="owner", project=project, sender="agent-b", recipient="user", subject="Login flake bad sender", message_id="bad-owner")
        _mail(db=db, owner="owner", project=project, sender="agent-c", recipient="user", subject="Login flake bad project", message_id="bad-project")
        _mail(db=db, owner="owner", project=project, sender="agent-a", recipient="agent-b", subject="Old recipient", message_id="unavailable")
        _mail(db=db, owner="owner", project=project, sender="agent-a", recipient="claude_session:Docs: site", subject="Ask the guide", message_id="outside")
        _mail(db=db, owner="owner", project=project, sender="agent-a", recipient="claude_session:user", subject="Ask the namesake", message_id="namesake")

    hits = _search(client=library_api, q=" LOGIN FLAKE ")
    assert [(hit["type"], hit["id"]) for hit in hits] == [
        ("work_item", item.id), ("agent", "agent-a"), ("page", page.page_id), ("message", "mail-a"),
    ]
    work, agent, report, mail = hits
    assert [(hit["project_id"], hit["project_name"]) for hit in hits] == [
        (project, "alpha"), (project, "alpha"), (other_project, "another"), (project, "alpha"),
    ]
    assert "number" not in work
    assert (work["work_kind"], work["flow_step"], work["agent_step"], work["needs_you"], work["running"]) == (
        "small_fix", "review", "fix_plan", True, True,
    )
    assert (agent["work_item_title"], agent["harness"], agent["effort"], agent["model"], agent["group"]) == (
        item.title, "claude_code", "high", "test-model", "working",
    )
    assert (report["kind"], report["writer"], report["work_item_title"]) == ("findings", "start_work", None)
    assert (mail["title"], mail["sender_id"], mail["sender_name"], mail["recipient_name"], mail["work_item_title"]) == (
        "Login flake fixture", "agent-a", "Start agent", "user", item.title,
    )
    assert datetime.fromisoformat(mail["created_at"]).tzinfo is not None
    for needle in (short_work_item_id(item.id), item.id, short_work_item_id(item.id).upper()):
        assert [hit["id"] for hit in _search(client=library_api, q=needle)] == [item.id, "agent-a"]
    assert _search(client=library_api, q=short_work_item_id(foreign.id)) == []
    assert [hit["id"] for hit in _search(client=library_api, q="Start agent")] == ["agent-a"]
    # An outside session can hold any name, the user's own word included, so each such recipient is marked.
    assert [(hit["recipient_name"], hit["recipient_fallback"])
            for q in ("Login flake fixture", "Old recipient", "Ask the guide", "Ask the namesake")
            for hit in _search(client=library_api, q=q)] == [
        ("user", None), (None, None), ("Docs: site", "claude_session"), ("user", "claude_session"),
    ]
    # The page's text holds the word, while a message's body never matches.
    assert [(hit["type"], hit["id"]) for hit in _search(client=library_api, q="zebra")] == [("page", page.page_id)]
    for negative in ("start_work", "in the Trash", "private", "%", "_", "  "):
        assert _search(client=library_api, q=negative) == []

    # The same window with a different active sidecar owner finds that account's work item by its ID.
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "other")
    assert [hit["id"] for hit in _search(client=library_api, q=short_work_item_id(foreign.id))] == [foreign.id, "agent-b"]
    assert _search(client=library_api, q=short_work_item_id(item.id)) == []
    assert [hit["id"] for hit in _search(client=library_api, q="Login flake") if hit["type"] == "message"] == ["mail-b"]


@pytest.mark.usefixtures("handoff_held")
def test_each_group_matches_a_title_in_nfd_by_a_query_in_nfc_and_the_other_way_round(
    factory_home, factory_work_item_project, library_api,
):
    """The search composes each title and its needle in NFC before it folds their case (``write_path.casefold``),
    so a title that macOS or git wrote in NFD matches what the person types."""
    uri, project = factory_home.db_uri, factory_work_item_project
    nfd = unicodedata.normalize("NFD", "Résumé ガイド")
    item = create_work_item(db_uri=uri, owner_user_id="owner", project_id=project,
                            item=WorkItemCreate(title=f"Fix the {nfd}"))
    _launch(db_uri=uri, owner="owner", project=project, item=item.id, session_id="agent-a", name=f"Agent for {nfd}")
    with write_transaction(db_uri=uri) as db:
        _mail(db=db, owner="owner", project=project, sender="agent-a", recipient="user", subject=f"About the {nfd}",
              message_id="mail-a")

    for q in ("résumé ガイド", nfd.upper()):
        assert [(hit["type"], hit["id"]) for hit in _search(client=library_api, q=q)] == [
            ("work_item", item.id), ("agent", "agent-a"), ("page", findings_page_id(item.id)), ("message", "mail-a"),
        ], q


@pytest.mark.usefixtures("handoff_held")
def test_running_uses_own_agents_and_search_filters_before_its_limit(
    factory_home, factory_work_item_project, write_report, library_api,
):
    uri, project = factory_home.db_uri, factory_work_item_project
    item = create_work_item(db_uri=uri, owner_user_id="owner", project_id=project,
                            item=WorkItemCreate(title="Restore tests"))
    with write_transaction(db_uri=uri) as db:
        _change_item(db=db, item=item, state="in_progress")
    _launch(db_uri=uri, owner="other", project=project, item=item.id, session_id="foreign", name="Foreign")
    assert _search(client=library_api, q="Restore tests")[0]["running"] is False
    _launch(db_uri=uri, owner="owner", project=project, item=None, session_id="joined", name="Build agent")
    join_work_item(db_uri=uri, owner_user_id="owner", work_item_id=item.id, session_id="joined")
    work, agent, findings = _search(client=library_api, q="Restore tests")
    assert findings["id"] == findings_page_id(item.id)
    assert work["running"] is True and not work["needs_you"]
    assert (agent["id"], agent["work_item_title"]) == ("joined", item.title)
    with write_transaction(db_uri=uri) as db:
        _mail(db=db, owner="owner", project=project, sender="joined", recipient="user", subject="Rare result", message_id="first")
        for index in range(30):
            _mail(db=db, owner="other", project=project, sender="foreign", recipient="user", subject="Rare result",
                  message_id=f"foreign-{index}")
            _mail(db=db, owner="owner", project=project, sender="joined", recipient="user", subject="Frequent result",
                  message_id=f"frequent-{index}")
    rare, = _search(client=library_api, q="Rare result")
    assert (rare["id"], rare["work_item_title"]) == ("first", item.title)
    assert len(_search(client=library_api, q="Frequent result")) == 25


def _create(factory_home, project, title, *, owner="owner"):
    return create_work_item(db_uri=factory_home.db_uri, owner_user_id=owner, project_id=project,
                            item=WorkItemCreate(title=title))


@pytest.mark.usefixtures("handoff_held")
def test_an_exact_id_precedes_newer_title_matches(factory_home, factory_work_item_project, write_report, library_api):
    original = _create(factory_home, factory_work_item_project, "Original")
    for index in range(26):
        _create(factory_home, factory_work_item_project, f"Follow up {original.id} in project {index}")
    for query in (short_work_item_id(original.id), original.id):
        hits = [hit for hit in _search(client=library_api, q=query) if hit["type"] == "work_item"]
        assert len(hits) == 25
        assert hits[0]["id"] == original.id
        assert all(original.id in hit["title"] for hit in hits[1:])


@pytest.mark.usefixtures("handoff_held")
def test_only_the_whole_short_or_full_id_matches_a_work_item_and_its_agents(
    factory_home, factory_work_item_project, write_report, library_api,
):
    uri, project = factory_home.db_uri, factory_work_item_project
    item = _create(factory_home, project, "Plain title")
    titled = _create(factory_home, project, "Retry 3 times")
    _launch(db_uri=uri, owner="owner", project=project, item=item.id, session_id="launched", name="Plain agent")
    _launch(db_uri=uri, owner="owner", project=project, item=None, session_id="joined", name="Joined agent")
    join_work_item(db_uri=uri, owner_user_id="owner", work_item_id=item.id, session_id="joined")
    short = short_work_item_id(item.id)
    for needle in (short, item.id):
        work, *agents = _search(client=library_api, q=needle)
        assert (work["type"], work["id"]) == ("work_item", item.id)
        assert sorted((hit["type"], hit["id"], hit["work_item_title"]) for hit in agents) == [
            ("agent", "joined", item.title), ("agent", "launched", item.title),
        ]
    # A digit finds titles alone, as no work item has a number.
    assert [hit["id"] for hit in _search(client=library_api, q="3") if hit["type"] == "work_item"] == [titled.id]
    # A prefix shorter or longer than the short ID, or any other cut of the full ID, matches nothing.
    for needle in (short[:7], item.id[:9], item.id[:-1], item.id[1:], f"wi_{short}", f"#{short}"):
        assert _search(client=library_api, q=needle) == [], needle
    assert _search(client=library_api, q=new_work_item_id()) == []


@pytest.mark.usefixtures("handoff_held", "work_item_ids_against_creation_order")
def test_items_with_one_updated_at_fall_back_to_the_newest_created(
    factory_home, factory_work_item_project, write_report, library_api,
):
    tied = datetime(2026, 12, 1, tzinfo=UTC)
    items = [_create(factory_home, factory_work_item_project, f"Tied result {index}") for index in range(3)]
    with write_transaction(db_uri=factory_home.db_uri) as db:
        for index, item in enumerate(items):
            _change_item(db=db, item=item, updated_at=tied, created_at=tied + timedelta(minutes=index))
    hits = _search(client=library_api, q="Tied result")
    assert [hit["id"] for hit in hits if hit["type"] == "work_item"] == [item.id for item in reversed(items)]


@pytest.mark.usefixtures("handoff_held")
def test_work_item_needs_you_matches_the_inbox_ask_kinds(factory_home, factory_work_item_project, write_report, library_api):
    uri, project = factory_home.db_uri, factory_work_item_project
    for kind in get_args(AskKind):
        item = create_work_item(db_uri=uri, owner_user_id="owner", project_id=project,
                                item=WorkItemCreate(title=f"Ask category {kind}"))
        ask = (kept_card(original_id=f"original-{kind}", ask_id=kind, work_item_id=item.id, summary=kind)
               if kind == "kept_ask" else
               Ask(ask_id=kind, kind=kind, work_item_id=item.id, summary=kind, answerable_in=["inbox"]))
        with write_transaction(db_uri=uri) as db:
            db.add(ask_row(ask=ask, user_id="owner", project_id=project, source="sidecar"))
    hits = [hit for hit in _search(client=library_api, q="Ask category") if hit["type"] == "work_item"]
    assert {hit["title"].removeprefix("Ask category "): hit["needs_you"] for hit in hits} == {
        kind: kind in SEARCH_BLOCKING_ASK_KINDS for kind in get_args(AskKind)
    }


def _item_with_agent(*, uri, project, item_state, agent_owner="owner", agent_state=None, joined=False):
    # Without agent_state, the agent keeps the state its events reduce to.
    item = create_work_item(db_uri=uri, owner_user_id="owner", project_id=project, item=WorkItemCreate(title="Agent standing"))
    _launch(db_uri=uri, owner=agent_owner, project=project, item=None if joined else item.id, session_id="agent", name="Build")
    if joined:
        join_work_item(db_uri=uri, owner_user_id="owner", work_item_id=item.id, session_id="agent")
    with write_transaction(db_uri=uri) as db:
        _change_item(db=db, item=item, state=item_state)
        if agent_state is not None:
            _set_agent_state(db=db, session_id="agent", state=agent_state)
    return item


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("item_state", ["draft", "in_progress"])
@pytest.mark.parametrize("joined", [False, True], ids=["launched", "joined"])
@pytest.mark.parametrize("wait", ["trust_signal", "waiting_on_approval", "waiting_on_setup"])
def test_an_agent_waiting_on_the_user_puts_its_work_item_in_needs_you_beside_a_working_agent(
    factory_home, factory_work_item_project, write_report, library_api, wait, joined, item_state,
):
    uri, project = factory_home.db_uri, factory_work_item_project
    item = _item_with_agent(uri=uri, project=project, item_state=item_state, joined=joined,
                            agent_state=None if wait == "trust_signal" else wait)
    if wait == "trust_signal":
        # The agent list's observer reports a launch that shows its folder-trust prompt (claude_agent_view).
        append_event(db_uri=uri, event=SessionTrustPending(
            user_id="owner", project_id=project, session_id="agent", work_item_id=None if joined else item.id,
            harness="claude_code", source="agent_view",
        ))
    # A second agent on the same item keeps working, so one waiting agent is enough.
    _launch(db_uri=uri, owner="owner", project=project, item=item.id, session_id="busy", name="Busy")
    with write_transaction(db_uri=uri) as db:
        _set_agent_state(db=db, session_id="busy", state="working")
    # No ask names the item or its agents, so only an agent's own state can raise needs_you.
    work = _search(client=library_api, q="Agent standing")[0]
    assert (work["id"], work["needs_you"], work["running"]) == (item.id, True, True)


@pytest.mark.usefixtures("handoff_held")
def test_an_agent_that_opens_a_permission_ask_puts_its_work_item_in_needs_you_with_the_agent_needs_you(
    factory_home, factory_work_item_project, write_report, library_api,
):
    uri, project = factory_home.db_uri, factory_work_item_project
    item = _item_with_agent(uri=uri, project=project, item_state="in_progress")
    # The agent's needs_you state comes from the ask it opens, on its own work item, as the hook opens one.
    get_ask_broker(db_uri=uri).open(ask=Ask(
        ask_id="permission", kind="permission", summary="Run the tests?", grant=Grant(type="command", command="make test"),
        session_id="agent", harness="claude_code", work_item_id=item.id, answerable_in=["inbox", "tab"],
    ), user_id="owner", project_id=project, source="hook", tool_name="Bash")
    hits = _search(client=library_api, q="Agent standing")
    assert [(hit["id"], hit["state"]) for hit in hits if hit["type"] == "agent"] == [("agent", "needs_you")]
    assert [(hit["id"], hit["needs_you"], hit["running"]) for hit in hits if hit["type"] == "work_item"] == [(item.id, True, True)]


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize(("agent_owner", "agent_state", "running"), [
    ("owner", "working", True), ("owner", "waiting_outside", False), ("owner", "stopped", False),
    ("other", "waiting_on_trust", False),
], ids=["working", "waiting_outside", "stopped", "other_account_waiting"])
def test_an_agent_that_does_not_wait_on_the_user_leaves_its_work_item_out_of_needs_you(
    factory_home, factory_work_item_project, write_report, library_api, agent_owner, agent_state, running,
):
    item = _item_with_agent(uri=factory_home.db_uri, project=factory_work_item_project, item_state="in_progress",
                            agent_owner=agent_owner, agent_state=agent_state)
    work = _search(client=library_api, q="Agent standing")[0]
    assert (work["id"], work["needs_you"], work["running"]) == (item.id, False, running)


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("wait", ["trust_prompt", "permission_ask"])
def test_a_sub_session_that_waits_on_the_user_leaves_its_work_item_out_of_needs_you(
    factory_home, factory_work_item_project, write_report, library_api, wait,
):
    uri, project = factory_home.db_uri, factory_work_item_project
    item = _item_with_agent(uri=uri, project=project, item_state="in_progress")
    if wait == "permission_ask":
        get_ask_broker(db_uri=uri).open(ask=Ask(
            ask_id="permission", kind="permission", summary="Run the tests?", grant=Grant(type="command", command="make test"),
            session_id="agent", harness="claude_code", work_item_id=item.id, answerable_in=["inbox", "tab"],
        ), user_id="owner", project_id=project, source="hook", tool_name="Bash")
    with write_transaction(db_uri=uri) as db:
        row = db.get(FactorySessionRow, "agent")
        row.projection = {**row.projection, "flow_agent": "sub_session",
                          "state": "waiting_on_trust" if wait == "trust_prompt" else row.projection["state"]}
    work = _search(client=library_api, q="Agent standing")[0]
    assert (work["id"], work["needs_you"], work["running"]) == (item.id, False, True)


@pytest.mark.usefixtures("handoff_held")
@pytest.mark.parametrize("item_state", ["done", "dropped", "combined"])
def test_a_closed_work_item_with_a_waiting_agent_is_not_needs_you(
    factory_home, factory_work_item_project, write_report, library_api, item_state,
):
    item = _item_with_agent(uri=factory_home.db_uri, project=factory_work_item_project, item_state=item_state,
                            agent_state="waiting_on_trust")
    work = _search(client=library_api, q="Agent standing")[0]
    assert (work["id"], work["state"], work["needs_you"]) == (item.id, item_state, False)


@pytest.mark.usefixtures("handoff_held")
def test_pages_identify_the_writer_at_creation_and_the_project_of_a_personal_source(
    factory_home, factory_work_item_project, add_factory_project, write_report, library_api,
):
    uri, project = factory_home.db_uri, factory_work_item_project
    item = create_work_item(db_uri=uri, owner_user_id="owner", project_id=project,
                            item=WorkItemCreate(title="Build work"))
    for agent in ("Build A", "Build B"):
        _launch(db_uri=uri, owner="owner", project=project, item=item.id, session_id=agent, name=agent)
        write_page(db_uri=uri, owner_user_id="owner", project_id=project, work_item_id=item.id, session_id=agent,
                   flow_agent="build", harness="claude_code", kind="plan", title="Same report", markdown="Findings")
    _launch(db_uri=uri, owner="owner", project=project, item=item.id, session_id="Build A", name="Newer launch")
    found = _search(client=library_api, q="Same report")
    assert {(hit["writer"], hit["writer_name"], hit["writer_is_user"]) for hit in found} == {
        ("build", "Build A", False), ("build", "Build B", False),
    }

    other = add_factory_project(name="beta", display_name="Second Project")
    for project_id in (project, other):
        create_source_page(db_uri=uri, owner_user_id="owner", page=SourcePageCreate(
            project_id=project_id, title="Onboarding", source=SourceText(type="text", markdown="Welcome"),
        ))
    sources = _search(client=library_api, q="Onboarding")
    assert {(hit["project_id"], hit["project_name"]) for hit in sources} == {(project, "alpha"), (other, "Second Project")}
    assert all(hit["writer_is_user"] and hit["writer"] is None and hit["writer_name"] is None for hit in sources)


@pytest.mark.usefixtures("handoff_held")
def test_images_with_the_same_name_carry_their_relative_paths_after_the_notes(
    factory_home, factory_work_item_project, library_api, tmp_path,
):
    uri, project = factory_home.db_uri, factory_work_item_project
    notes = tmp_path / "notes"
    (notes / "reports").mkdir(parents=True)
    (notes / "login.md").write_text("# Login")
    (notes / "login.png").write_bytes(b"first")
    (notes / "reports" / "login.png").write_bytes(b"second")
    _set_folder(db_uri=uri, project_id=project, folder=notes)
    assert list_library_folder(db_uri=uri, project_id=UUID(project), owner_user_id="owner").listed == 3

    note, *images = _search(client=library_api, q="login")
    assert note["kind"] == "source" and "path" not in note
    assert sorted((hit["title"], hit["path"]) for hit in images) == [
        ("login.png", "login.png"), ("login.png", "reports/login.png"),
    ]


@pytest.mark.usefixtures("handoff_held")
def test_a_listed_source_is_never_the_persons_own_and_one_added_through_cowork_is(
    factory_home, factory_work_item_project, write_report, library_api, tmp_path,
):
    """A listed file's first read records its version 1 as an outside writer's, since nobody can know who wrote
    the file, so search never names the person as a listed source's writer, before its first read, after it, or
    even after the person saves it through Cowork. A source the person adds through Cowork's window is theirs."""
    uri, project = factory_home.db_uri, factory_work_item_project
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "onboarding.md").write_bytes(b"# Onboarding notes\n")
    _set_folder(db_uri=uri, project_id=project, folder=notes)
    assert list_library_folder(db_uri=uri, project_id=UUID(project), owner_user_id="owner").listed == 1
    added = create_source_page(db_uri=uri, owner_user_id="owner", page=SourcePageCreate(
        project_id=project, title="Onboarding checklist", source=SourceText(type="text", markdown="Welcome"),
    ))

    def writers() -> dict[str, bool]:
        return {hit["title"]: hit["writer_is_user"] for hit in _search(client=library_api, q="Onboarding")}

    # Until its first read, a listed page's title is its file's name.
    assert writers() == {"onboarding": False, "Onboarding checklist": True}
    with read_transaction(db_uri=uri) as db:
        listed = db.exec(select(LibraryPageRow.page_id).where(LibraryPageRow.page_id != added.page_id)).one()
    assert library_api.get(f"{FACTORY_LIBRARY_PAGES_PATH}/{listed}").json()["version"] == 1
    assert writers() == {"Onboarding notes": False, "Onboarding checklist": True}
    saved = library_api.post(f"{FACTORY_LIBRARY_PAGES_PATH}/{listed}/versions", headers=WINDOW, json={
        "base_version": 1, "body_markdown": "# Onboarding notes\n\nA line from Cowork's editor.\n",
        "save_id": str(uuid4()),
    })
    assert saved.status_code == 201, saved.text
    assert writers() == {"Onboarding notes": False, "Onboarding checklist": True}


@pytest.mark.usefixtures("handoff_held")
def test_a_page_matches_a_word_only_in_its_head_version_and_by_title_without_a_version(
    factory_home, factory_work_item_project, write_report, library_api,
):
    uri = factory_home.db_uri
    page = write_report("Quarterly notes", "An aardvark in the first version")
    write_report("Quarterly notes", "The okapi appears only in the head", base_version=1)
    archived = write_report("Archived notes", "An okapi in an archived page")
    trash_page(db_uri=uri, owner_user_id="owner", page_id=archived.page_id)
    write_report("Another owner's notes", "An okapi in another account", owner="other")
    assert [(hit["type"], hit["id"], hit["title"]) for hit in _search(client=library_api, q=" OKAPI ")] == [
        ("page", page.page_id, "Quarterly notes"),
    ]
    # Only the head version's text counts.
    assert _search(client=library_api, q="aardvark") == []

    versionless = write_report("Versionless report", "Body text")
    with write_transaction(db_uri=uri) as db:
        db.exec(delete(PageVersionRow).where(PageVersionRow.page_id == versionless.page_id))
    assert [hit["id"] for hit in _search(client=library_api, q="versionless")] == [versionless.page_id]


@pytest.mark.usefixtures("handoff_held")
def test_old_work_items_and_hidden_descriptions(factory_home, factory_work_item_project, write_report, library_api):
    reminder = datetime.now(UTC) + timedelta(days=30)
    expected = {}
    for label, state, item_type, snoozed in [
        ("Finished", "done", "work_item", None), ("Combined", "combined", "work_item", None),
        ("Dropped", "dropped", "work_item", None), ("A to-do", "draft", "todo", None),
        ("Reminded later", "in_progress", "work_item", reminder),
    ]:
        item = create_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project,
                                item=WorkItemCreate(title=f"Record: {label}", text="hidden description phrase"))
        with write_transaction(db_uri=factory_home.db_uri) as db:
            _change_item(db=db, item=item, state=state, item_type=item_type, snoozed_until=snoozed)
        expected[item.id] = (state, item_type, snoozed)
    hits = _search(client=library_api, q="Record:")
    assert {hit["id"] for hit in hits if hit["type"] == "page"} == {findings_page_id(key) for key in expected}
    hits = [hit for hit in hits if hit["type"] == "work_item"]
    assert {hit["id"]: (hit["state"], hit["item_type"],
            datetime.fromisoformat(hit["snoozed_until"]) if hit["snoozed_until"] else None) for hit in hits} == expected
    assert _search(client=library_api, q="hidden description phrase") == []


@pytest.mark.usefixtures("handoff_held")
def test_cowork_and_factory_search_in_one_store(factory_home, factory_work_item_project, write_report, library_api, monkeypatch):
    # Cowork's run_db retains its boot settings, while the Factory store reads the fixture home.
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    SQLModel.metadata.create_all(get_engine(factory_home.db_uri))
    with unit_session(scope=LOCAL_SCOPE) as session:
        task = ConversationService(session).create_conversation(topic="Shared needle ordinary chat",
                                                               project_id=UUID(factory_work_item_project))
        task_id = str(task.id)
    page = write_report("Shared needle finding", "body")
    cowork = library_api.get("/api/v1/search", params={"q": "Shared needle"})
    assert cowork.status_code == 200, cowork.text
    assert [(hit["type"], hit["id"]) for hit in cowork.json()["results"]] == [("task", task_id)]
    assert [(hit["type"], hit["id"]) for hit in _search(client=library_api, q="shared needle")] == [("page", page.page_id)]


@pytest.mark.usefixtures("handoff_held")
def test_only_the_signed_in_local_window_can_read_search(library_api, monkeypatch):
    for headers, expected in [({}, 403), ({**WINDOW, app_secret.WINDOW_PROOF_HEADER: "wrong"}, 403),
                              ({app_secret.WINDOW_PROOF_HEADER: PROOF}, 401)]:
        assert library_api.get(FACTORY_SEARCH_PATH, params={"q": ""}, headers=headers).status_code == expected
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "")
    assert library_api.get(FACTORY_SEARCH_PATH, headers=WINDOW).status_code == 401
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()
    assert library_api.get(FACTORY_SEARCH_PATH, headers=WINDOW).status_code in (401, 403)


@pytest.mark.usefixtures("nothing_held")
def test_standalone_sidecar_needs_a_window_even_with_an_owner(library_api):
    response = library_api.get(FACTORY_SEARCH_PATH, headers=WINDOW)
    assert response.status_code == 403
    assert response.headers["X-Cowork-Reason"] == "window_proof_required"


@pytest.mark.usefixtures("handoff_held")
def test_work_item_labels_require_a_canonical_id_in_the_same_account_and_project(
    factory_home, factory_work_item_project, add_factory_project, write_report, library_api,
):
    uri, project = factory_home.db_uri, factory_work_item_project
    other_project = add_factory_project(name="other-project")
    def make_item(*, owner, project_id, title):
        return create_work_item(db_uri=uri, owner_user_id=owner, project_id=project_id, item=WorkItemCreate(title=title))
    own = make_item(owner="owner", project_id=project, title="Available")
    foreign = make_item(owner="other", project_id=project, title="Other account")
    elsewhere = make_item(owner="owner", project_id=other_project, title="Other project")
    refs = [own.id, foreign.id, elsewhere.id, own.id.upper(), "{" + own.id + "}", f"urn:uuid:{own.id}",
            own.id + "tail", short_work_item_id(own.id), "wi_1"]
    for index, ref in enumerate(refs):
        _launch(db_uri=uri, owner="owner", project=project, item=ref, session_id=f"probe-{index}", name=f"Probe {index}")
    with write_transaction(db_uri=uri) as db:
        db.add(ask_row(ask=Ask(ask_id="no-item", kind="question", summary="Coordinator?", answerable_in=["inbox"]),
                       user_id="owner", project_id=project, source="sidecar"))
    assert {hit["id"]: hit["work_item_title"] for hit in _search(client=library_api, q="probe")} == {
        f"probe-{index}": own.title if ref == own.id else None for index, ref in enumerate(refs)
    }
    assert not _search(client=library_api, q=own.title)[0]["needs_you"]


@pytest.mark.sqlite_only
def test_search_looks_up_item_labels_by_primary_key_and_avoids_per_item_subqueries(factory_home, write_report):
    # Capture the real queries. A project-index lookup in the agent join scans every item
    # in that project for each agent. A correlated scan for running agents repeats per match.
    with read_transaction(db_uri=factory_home.db_uri) as db:
        connection = db.connection()
        queries = []
        def capture(conn, cursor, statement, parameters, context, executemany):
            queries.append((statement, parameters))
        event.listen(connection, "before_cursor_execute", capture)
        try:
            _agents(session=db, owner="owner", audience=None, needle="match")
            _work_items(session=db, owner="owner", audience=None, needle="match")
        finally:
            event.remove(connection, "before_cursor_execute", capture)
        # The agent search first reads the owner's coordinators, to leave out a deleted project's. The work item search
        # first reads what waits by itself or on the person, once for all its items.
        _, agent_query, *_, item_query = queries
        def plan(*, query):
            statement, parameters = query
            return [row[-1] for row in connection.exec_driver_sql("EXPLAIN QUERY PLAN " + statement, parameters)]
        # The work item's ID is its TEXT primary key, which SQLite looks up through the key's own index.
        assert any(step.startswith("SEARCH factory_work_items USING ") and "(id=?)" in step
                   for step in plan(query=agent_query)), plan(query=agent_query)
        assert all("CORRELATED" not in step for step in plan(query=item_query))


def _build_at(factory_home, project, *, title, agent_step, labels):
    """A work item whose Build is at ``agent_step``. Each of ``labels`` is one Build launch in turn, whose skill
    declares the step ``design`` under that label."""
    item = _create(factory_home, project, title)
    for label in labels:
        append_event(db_uri=factory_home.db_uri, event=SessionLaunching(
            user_id="owner", project_id=project, work_item_id=item.id, session_id=str(uuid4()), harness="claude_code",
            source="launcher", data=SessionLaunchingData(name="Build", flow_agent="build", mode="manual", stage_steps=[
                *default_steps("build", None)[:1], StageStep(id="design", label=label, kind="stop"),
            ]),
        ))
    with write_transaction(db_uri=factory_home.db_uri) as db:
        _change_item(db=db, item=item, state="in_progress", flow_step="build", agent_step=agent_step)
    return item


@pytest.mark.usefixtures("handoff_held")
def test_a_work_item_hit_names_a_step_its_current_agents_skill_declares(
    factory_home, factory_work_item_project, library_api,
):
    project = factory_work_item_project
    built_in = default_steps("build", None)[0].id
    for title, agent_step, labels in (
        ("Step label declared", "design", ["Design check"]), ("Step label launched again", "design", ["Old", "New"]),
        ("Step label built in", built_in, ["Design check"]), ("Step label not reported", None, ["Design check"]),
    ):
        _build_at(factory_home, project, title=title, agent_step=agent_step, labels=labels)
    _create(factory_home, project, "Step label not started")
    hits = [hit for hit in _search(client=library_api, q="Step label") if hit["type"] == "work_item"]
    assert {hit["title"].removeprefix("Step label "): hit["agent_step_label"] for hit in hits} == {
        "declared": "Design check", "launched again": "New", "built in": None, "not reported": None,
        "not started": None,
    }


@pytest.mark.usefixtures("handoff_held")
def test_a_work_item_hit_names_factorys_step_as_its_current_agent_was_launched_with_it(
    factory_home, factory_work_item_project, library_api,
):
    def split(item):
        with write_transaction(db_uri=factory_home.db_uri) as db:
            row = ask_row(ask=Ask(
                ask_id=str(uuid4()), kind="plan_review", summary="Two changes", answerable_in=["inbox"], work_item_id=item.id,
                handoff=Handoff(kind="plan", flow_agent="build", report_written=False),
                parts=[ProposedPart(label="api", behavior="Serve the list", low_hours=1, high_hours=2, repository_ids=[])],
            ), user_id="owner", project_id=item.project_id, source="sidecar")
            db.add(row)
            db.flush()
            settle_in_transaction(session=db, row=row, decision="approve_review_edits", source="window", answered_in="inbox")

    def launched(item, *, label, part):
        session_id = str(uuid4())
        if part:
            with write_transaction(db_uri=factory_home.db_uri) as db:
                row = ask_row(ask=Ask(
                    ask_id=str(uuid4()), kind="next_agent", summary="Build the api part", answerable_in=["inbox"],
                    work_item_id=item.id, proposal=Proposal(
                        flow_agent="build", work_item_id=item.id, start_line="Build", harness="claude_code",
                        launch_mode="own_login", working_folder="/tmp/work", part_label="api"),
                ), user_id="owner", project_id=item.project_id, source="sidecar")
                row.launch_session_id = session_id
                db.add(row)
        steps = None if label is None else [
            step.model_copy(update={"label": label}) if step.id == "code" else step for step in default_steps("build", None)]
        append_event(db_uri=factory_home.db_uri, event=SessionLaunching(
            user_id="owner", project_id=item.project_id, work_item_id=item.id, session_id=session_id, harness="claude_code",
            source="launcher", data=SessionLaunchingData(name="Build", flow_agent="build", mode="manual", stage_steps=steps),
        ))

    for title, launches, approved, expected in (
        ("Renamed once", [("Implement", False)], False, "Implement"),
        ("Renamed again", [("Implement", False), ("Write it", False)], False, "Write it"),
        # A later attempt with Factory's steps reports Factory's step, and a part of the split reports none.
        ("Renamed no more", [("Implement", False), (None, False)], False, None),
        ("Renamed split", [("Implement", False), (None, True)], True, "Implement"),
        # A part that no approved split names is the whole Build.
        ("Renamed unsplit", [("Implement", False), (None, True)], False, None),
    ):
        item = _create(factory_home, factory_work_item_project, title)
        if approved:
            split(item)
        for label, part in launches:
            launched(item, label=label, part=part)
        with write_transaction(db_uri=factory_home.db_uri) as db:
            _change_item(db=db, item=item, state="in_progress", flow_step="build", agent_step="code")
        (hit,) = [hit for hit in _search(client=library_api, q=title) if hit["type"] == "work_item"]
        assert (hit["agent_step"], hit["agent_step_label"]) == ("code", expected), title


@pytest.mark.usefixtures("handoff_held")
def test_the_step_labels_take_one_read_for_every_hit_and_none_at_built_in_steps(
    factory_home, factory_work_item_project, library_api,
):
    built_in = default_steps("build", None)[0].id
    for title, agent_step in (("Built 1", built_in), ("Built 2", built_in), ("Declared 1", "design"),
                              ("Declared 2", "design"), ("Declared 3", "design")):
        _build_at(factory_home, factory_work_item_project, title=title, agent_step=agent_step, labels=["Design check"])

    def statements(needle):
        sent = []

        def count(conn, cursor, statement, parameters, context, executemany):
            sent.append(statement)

        with read_transaction(db_uri=factory_home.db_uri) as db:
            connection = db.connection()
            event.listen(connection, "before_cursor_execute", count)
            try:
                hits = _work_items(session=db, owner="owner", audience=None, needle=needle)
            finally:
                event.remove(connection, "before_cursor_execute", count)
        return len(hits), len(sent)

    hits, without_labels = statements("built")
    assert hits == 2
    assert statements("declared 1") == (1, without_labels + 1)
    assert statements("declared") == (3, without_labels + 1)
    # The split plans of every hit with an agent in a part take one read too.
    for title in ("Part 1", "Part 2", "Part 3"):
        item = _create(factory_home, factory_work_item_project, title)
        session_id = str(uuid4())
        append_event(db_uri=factory_home.db_uri, event=SessionLaunching(
            user_id="owner", project_id=factory_work_item_project, work_item_id=item.id, session_id=session_id,
            harness="claude_code", source="launcher",
            data=SessionLaunchingData(name="Build", flow_agent="build", mode="manual"),
        ))
        with write_transaction(db_uri=factory_home.db_uri) as db:
            _change_item(db=db, item=item, state="in_progress", flow_step="build", agent_step="code")
            row = ask_row(ask=Ask(
                ask_id=str(uuid4()), kind="next_agent", summary="Build the api part", answerable_in=["inbox"],
                work_item_id=item.id, proposal=Proposal(
                    flow_agent="build", work_item_id=item.id, start_line="Build", harness="claude_code",
                    launch_mode="own_login", working_folder="/tmp/work", part_label="api"),
            ), user_id="owner", project_id=item.project_id, source="sidecar")
            row.launch_session_id = session_id
            db.add(row)
    assert statements("part 1") == (1, statements("part")[1])


@pytest.mark.usefixtures("handoff_held")
def test_a_start_on_its_way_runs_its_open_work_item_as_the_side_bar_shows_it(
    factory_home, factory_work_item_project, write_report, library_api,
):
    """Between the person's Start and the launch that uses its go, no agent of the item runs, and the side bar keeps
    the item In progress (``snapshot.handoffs_under_way``); search says the same."""
    uri, project = factory_home.db_uri, factory_work_item_project
    item = create_work_item(db_uri=uri, owner_user_id="owner", project_id=project,
                            item=WorkItemCreate(title="Retry the sync job"))
    get_ask_broker(db_uri=uri).open(ask=Ask(
        ask_id="go-build", kind="next_agent", summary="Start Build", answerable_in=["inbox"], work_item_id=item.id,
        proposal=Proposal(flow_agent="start_work", work_item_id=item.id, start_line="Start work", harness="claude_code",
                          launch_mode="own_login", working_folder="/tmp/work"),
    ), user_id="owner", project_id=project, source="sidecar")
    assert _search(client=library_api, q="Retry the sync job")[0]["running"] is False
    record_go(db_uri=uri, ask_id="go-build", pick=GoPick(
        flow_agent="start_work", harness="claude_code", launch_mode="own_login", model="claude-opus-5-5",
        effort="high", ultracode=False, mode="manual",
    ), start_line="Start work", go_by="click")
    assert _search(client=library_api, q="Retry the sync job")[0]["running"] is True
    with write_transaction(db_uri=uri) as db:
        _change_item(db=db, item=item, state="dropped")
    assert _search(client=library_api, q="Retry the sync job")[0]["running"] is False


@pytest.mark.usefixtures("handoff_held")
def test_an_agent_hit_names_its_stored_picks_launch_mode_after_the_agent_ends(
    factory_home, factory_work_item_project, library_api,
):
    uri, project = factory_home.db_uri, factory_work_item_project
    for session_id, harness, launch_mode in (
        ("agent-mindshub", "claude_code", "mindshub"), ("agent-own", "claude_code", "own_login"),
        ("agent-codex", "codex_engine", None),
    ):
        append_event(db_uri=uri, event=SessionLaunching(
            user_id="owner", project_id=project, work_item_id=None, session_id=session_id, harness=harness,
            source="launcher", data=SessionLaunchingData(
                name=f"Picked {session_id}", flow_agent="build", mode="manual", launch_mode=launch_mode,
                model="test-model", effort="high",
            ),
        ))
    append_event(db_uri=uri, event=SessionEnded(
        user_id="owner", project_id=project, session_id="agent-mindshub", harness="claude_code", source="launcher",
        data=ReasonData(reason=END_AGENT_REASON),
    ))
    hits = {hit["id"]: hit for hit in _search(client=library_api, q="Picked") if hit["type"] == "agent"}
    assert {session_id: (hit["launch_mode"], hit["state"]) for session_id, hit in hits.items()} == {
        "agent-mindshub": ("mindshub", "done"), "agent-own": ("own_login", "starting"), "agent-codex": (None, "starting"),
    }
