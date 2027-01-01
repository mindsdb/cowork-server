"""The coordinator's ``work_item_suggest``: one suggestion per work item or to-do, stored only for the project's
coordinator, refused whole on a bad call, served to the window while "Suggest each agent's picks" is on, and changing
nothing else."""

import logging
from dataclasses import replace
from typing import get_args
from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import OperationalError
from sqlmodel import Session, delete, select

from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory import coordinator_suggestions, events, library
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.inbox_new import marked_seqs, read_unread
from cowork.factory.kind_of_work import SHIPPED_PICKS, resolve_start_prefill, save_kind_of_work, seed_kind_of_work
from cowork.factory.model_menu import FactoryModelMenu, ModelMenuEntry, record_model_menu
from cowork.factory.models import AskRow, FactoryCoordinatorSuggestionRow, FactoryWorkItemRow, KindOfWorkRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.start_box import FactoryStartRequest, start_work_item
from cowork.factory.todos import capture_todo, delete_todo
from cowork.factory.work_item_contracts import SUGGESTION_NOTES_MAX_CHARS, TodoCapture, WorkItemCreate, WorkKind
from cowork.factory.work_items import create_work_item, join_work_item
from cowork.factory.work_settings import FactoryWorkSettings, write_work_settings
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_factory_mcp import agent_token, call, caller, rpc  # noqa: F401 - caller is a fixture

OPUS = "claude-opus-5-5"
SONNET = "claude-sonnet-5-5"
COORDINATOR = "coord-alpha"
REASON = "One flaky test in one fixture: a short ticket and a short plan."


def _menu(*ids: str) -> FactoryModelMenu:
    """The default harness's menu on Claude Code, listing ``ids`` with no levels known."""
    return FactoryModelMenu(harness="claude_code", models=[ModelMenuEntry(id=model, efforts=[]) for model in ids])


@pytest.fixture
def coordinator(caller, factory_work_item_project):
    """The project's coordinator, its token and the MCP client, with the default harness's menu known."""
    scope, _, client = caller
    scope = replace(scope, project_id=factory_work_item_project, harness="claude_code", launch_mode="own_login")
    token = agent_token(scope, COORDINATOR, flow_agent="coordinator", work_item_id=None)
    record_model_menu(db_uri=scope.db_uri, owner=scope.user_id,
                      menu=_menu(OPUS, SONNET))
    return scope, token, client


def _todo(scope, title: str = "Fix the flaky signup test"):
    return capture_todo(db_uri=scope.db_uri, owner=scope.user_id,
                        capture=TodoCapture(title=title, project_id=scope.project_id))


def _work_item(scope, *, owner: str | None = None, project_id: str | None = None, **fields):
    return create_work_item(
        db_uri=scope.db_uri, owner_user_id=owner or scope.user_id, project_id=project_id or scope.project_id,
        item=WorkItemCreate(title="Fix the flaky login test", **fields),
    )


def _stored(scope) -> dict[str, tuple]:
    with read_transaction(db_uri=scope.db_uri) as session:
        return {row.work_item_id: (row.work_kind, row.model, row.depth, row.reason, row.session_id)
                for row in session.exec(select(FactoryCoordinatorSuggestionRow)).all()}


def _set_state(scope, item_id: str, state: str) -> None:
    with write_transaction(db_uri=scope.db_uri) as session:
        row = session.get(FactoryWorkItemRow, item_id)
        row.state = state
        session.add(row)


def _suggest_picks(scope, on: bool) -> None:
    """Set "Suggest each agent's picks" as the window's route does, in the store the Factory reads."""
    with Session(db_session.get_engine(scope.db_uri)) as session:
        write_work_settings(ScopedSession(session, LOCAL_SCOPE),
                            settings=FactoryWorkSettings(suggest_picks=on, new_work_item_mode="manual"))


async def test_the_coordinator_suggests_for_a_todo_and_a_work_item_and_a_newer_suggestion_replaces_the_older(
    coordinator,
):
    scope, token, client = coordinator
    todo = _todo(scope)
    item = _work_item(scope, work_kind="debug")
    assert await call(client, token, "work_item_suggest", work_item_id=todo.id, work_kind="small_fix", depth="lean",
                      reason=REASON) == {"stored": True}
    assert await call(client, token, "work_item_suggest", work_item_id=item.id, model=SONNET,
                      reason="The fix is one line.") == {"stored": True}
    assert _stored(scope) == {
        todo.id: ("small_fix", None, "lean", REASON, COORDINATOR),
        item.id: (None, SONNET, None, "The fix is one line.", COORDINATOR),
    }
    # A newer call replaces the older one whole: the depth it leaves out is gone too.
    assert await call(client, token, "work_item_suggest", work_item_id=todo.id, work_kind="ops",
                      reason="One key to rotate\nand one CI secret to update.") == {"stored": True}
    assert _stored(scope)[todo.id] == ("ops", None, None, "One key to rotate and one CI secret to update.", COORDINATOR)
    # The coordinator reads its own suggestion back, and its list says which items are to-dos and which it suggested for.
    read = await call(client, token, "work_item_get", work_item_id=todo.id)
    assert (read["item_type"], read["suggestion"]["work_kind"], read["suggestion"]["coordinator_name"]) == (
        "todo", "ops", COORDINATOR,
    )
    other = _todo(scope, "Bump the lint config")
    listed = {entry["id"]: (entry["item_type"], entry["suggested"])
              for entry in (await call(client, token, "work_item_list", state="draft"))["work_items"]}
    assert listed == {todo.id: ("todo", True), item.id: ("work_item", True), other.id: ("todo", False)}
    assert (await call(client, token, "work_item_get", work_item_id=other.id))["suggestion"] is None


async def test_storing_a_suggestion_opens_no_ask_marks_nothing_new_starts_nothing_and_changes_no_pick(coordinator):
    scope, token, client = coordinator
    todo = _todo(scope)
    # A work item whose Plan card waits for the user's Start.
    receipt = start_work_item(db_uri=scope.db_uri, owner=scope.user_id, request=FactoryStartRequest(
        request_id=uuid4(), project_id=scope.project_id, text="Fix the flaky login test", work_kind="small_fix",
        pick={"model": SONNET, "effort": "medium", "ultracode": False}, memory_level=None, coordinator_prepares=True,
    ))

    def facts():
        with read_transaction(db_uri=scope.db_uri) as session:
            items = {row.id: (row.item_type, row.state, row.work_kind, row.mode, row.flow_step)
                     for row in session.exec(select(FactoryWorkItemRow)).all()}
            asks = [(row.ask_id, row.state, row.proposal, row.start_opening, row.go_recorded_at)
                    for row in session.exec(select(AskRow)).all()]
            new = (marked_seqs(session=session, user_id=scope.user_id), read_unread(session=session, user_id=scope.user_id))
        return items, asks, new, events_after(db_uri=scope.db_uri, after=0)

    before = facts()
    for target in (todo.id, receipt.id):
        stored = await call(client, token, "work_item_suggest", work_item_id=target, work_kind="small_fix",
                            model=OPUS, depth="thorough", reason=REASON)
        assert stored == {"stored": True}
    after = facts()
    # Every item keeps its type, state, kind, mode and step; every ask, the waiting card's picks and opening
    # included, stays as it was with no go; nothing is marked New; and no event, an agent's launch included, is written.
    assert after == before
    assert all(go_recorded_at is None for *_, go_recorded_at in after[1] if _[0] == receipt.proposal_ask_id)
    assert set(_stored(scope)) == {todo.id, receipt.id}


@pytest.mark.parametrize(("case", "arguments", "refusal"), [
    ("a kind outside the kinds of work", {"work_kind": "chores"}, "invalid_argument"),
    ("a depth other than lean or thorough", {"depth": "deep"}, "invalid_argument"),
    ("a model the menu doesn't list", {"model": "gpt-sol-6-1"},
     f"invalid_argument: the model isn't one the default harness's model menu lists. Pick one of {OPUS}, {SONNET},"
     " or leave model out."),
    ("Fix my PR", {"work_kind": "pr_fix"},
     "invalid_argument: Fix my PR starts only from the Start box, on the user's own PR. Suggest another kind."),
    ("a blank reason", {"reason": " \n "}, "invalid_argument: The reason must contain text"),
])
async def test_each_bad_argument_is_refused_and_stores_nothing_beside_an_allowed_one(
    coordinator, case, arguments, refusal,
):
    scope, token, client = coordinator
    todo = _todo(scope)
    assert await call(client, token, "work_item_suggest", **{"work_item_id": todo.id, "reason": REASON, **arguments}) == refusal
    assert _stored(scope) == {}
    # The allowed value of the same field stores.
    allowed = {"work_kind": "small_fix", "depth": "lean", "model": SONNET, "reason": REASON}
    field = next(iter(arguments))
    assert await call(client, token, "work_item_suggest", **{"work_item_id": todo.id, "reason": REASON,
                                                              field: allowed[field]}) == {"stored": True}
    assert set(_stored(scope)) == {todo.id}


async def test_both_depths_store(coordinator):
    scope, token, client = coordinator
    todos = [_todo(scope, title) for title in ("Rotate the staging deploy key", "Split the auth module")]
    for todo, depth in zip(todos, ("lean", "thorough"), strict=True):
        assert await call(client, token, "work_item_suggest", work_item_id=todo.id, depth=depth,
                          reason=REASON) == {"stored": True}
    assert [_stored(scope)[todo.id][2] for todo in todos] == ["lean", "thorough"]


async def test_a_kind_other_than_the_work_items_own_is_refused_and_its_own_kind_stores(coordinator):
    scope, token, client = coordinator
    item = _work_item(scope, work_kind="debug")
    refused = await call(client, token, "work_item_suggest", work_item_id=item.id, work_kind="feature", reason=REASON)
    assert refused == "invalid_argument: the work item already has a kind of work, which stays. Leave work_kind out."
    assert _stored(scope) == {}
    assert await call(client, token, "work_item_suggest", work_item_id=item.id, work_kind="debug",
                      reason=REASON) == {"stored": True}


async def test_with_no_menu_known_any_model_is_refused_with_a_hint_and_a_suggestion_without_one_stores(
    caller, factory_work_item_project,
):
    scope, _, client = caller
    scope = replace(scope, project_id=factory_work_item_project)
    token = agent_token(scope, COORDINATOR, flow_agent="coordinator", work_item_id=None)
    todo = _todo(scope)
    for model in (OPUS, "gpt-sol-6-1"):
        refused = await call(client, token, "work_item_suggest", work_item_id=todo.id, model=model, reason=REASON)
        assert refused == ("invalid_argument: Cowork doesn't know the default harness's model menu yet. "
                           "Leave model out.")
    assert _stored(scope) == {}
    assert await call(client, token, "work_item_suggest", work_item_id=todo.id, depth="lean",
                      reason=REASON) == {"stored": True}
    # The newest menu the window names decides, for this store and user alone.
    record_model_menu(db_uri=scope.db_uri, owner="another-user", menu=_menu(OPUS))
    assert (await call(client, token, "work_item_suggest", work_item_id=todo.id, model=OPUS, reason=REASON)).startswith(
        "invalid_argument: Cowork doesn't know")
    record_model_menu(db_uri=scope.db_uri, owner=scope.user_id, menu=_menu(SONNET))
    record_model_menu(db_uri=scope.db_uri, owner=scope.user_id, menu=_menu(OPUS))
    assert await call(client, token, "work_item_suggest", work_item_id=todo.id, model=OPUS, reason=REASON) == {"stored": True}
    assert (await call(client, token, "work_item_suggest", work_item_id=todo.id, model=SONNET, reason=REASON)).startswith(
        "invalid_argument: the model isn't one")
    assert _stored(scope)[todo.id][1] == OPUS


@pytest.mark.parametrize("state", ["done", "dropped", "combined"])
async def test_a_closed_todo_or_work_item_is_not_open_and_an_open_one_stores(coordinator, state):
    scope, token, client = coordinator
    closed_todo, closed_item, open_item = _todo(scope), _work_item(scope), _work_item(scope)
    _set_state(scope, closed_todo.id, state)
    _set_state(scope, closed_item.id, state)
    _set_state(scope, open_item.id, "in_progress")
    for target in (closed_todo.id, closed_item.id):
        assert await call(client, token, "work_item_suggest", work_item_id=target, reason=REASON) == "not_open"
    assert _stored(scope) == {}
    assert await call(client, token, "work_item_suggest", work_item_id=open_item.id, reason=REASON) == {"stored": True}


async def test_a_gone_todo_and_another_projects_or_owners_item_are_not_found(coordinator, add_factory_project):
    scope, token, client = coordinator
    removed = _todo(scope)
    delete_todo(db_uri=scope.db_uri, owner=scope.user_id, work_item_id=removed.id)
    elsewhere = _work_item(scope, project_id=add_factory_project(name="beta"))
    someone_elses = _work_item(scope, owner="another-user")
    mine = _todo(scope)
    for target in (removed.id, elsewhere.id, someone_elses.id, mine.id.upper(), mine.id[:8], str(uuid4())):
        assert await call(client, token, "work_item_suggest", work_item_id=target, reason=REASON) == "not_found", target
    assert _stored(scope) == {}
    assert await call(client, token, "work_item_suggest", work_item_id=mine.id, reason=REASON) == {"stored": True}


async def test_deleting_a_todo_removes_its_suggestion(coordinator):
    scope, token, client = coordinator
    kept, removed = _todo(scope, "Keep this one"), _todo(scope, "Undo this one")
    for todo in (kept, removed):
        assert await call(client, token, "work_item_suggest", work_item_id=todo.id, reason=REASON) == {"stored": True}
    delete_todo(db_uri=scope.db_uri, owner=scope.user_id, work_item_id=removed.id)
    assert set(_stored(scope)) == {kept.id}


async def test_only_the_projects_current_coordinator_suggests(coordinator):
    scope, token, client = coordinator
    todo = _todo(scope)
    build = agent_token(scope, "build-session", flow_agent="build", work_item_id=todo.id)
    start_work = agent_token(scope, "start-session", flow_agent="start_work", work_item_id=todo.id)
    for agent in (build, start_work):
        tools = {tool["name"] for tool in (await rpc(client, agent, "tools/list"))["result"]["tools"]}
        assert "work_item_suggest" not in tools
        assert await call(client, agent, "work_item_suggest", work_item_id=todo.id, reason=REASON) == "wrong_agent"
    # A replacement coordinator's newer launch takes over, and the one it replaces suggests nothing.
    successor = agent_token(scope, "coord-alpha-2", flow_agent="coordinator", work_item_id=None)
    assert await call(client, token, "work_item_suggest", work_item_id=todo.id, reason=REASON) == "wrong_agent"
    assert _stored(scope) == {}
    assert await call(client, successor, "work_item_suggest", work_item_id=todo.id, reason=REASON) == {"stored": True}
    assert _stored(scope)[todo.id][4] == "coord-alpha-2"


async def test_the_tool_tells_the_coordinator_to_leave_out_each_pick_that_equals_the_kinds_row(coordinator):
    scope, token, client = coordinator
    tools = {tool["name"]: tool for tool in (await rpc(client, token, "tools/list"))["result"]["tools"]}
    suggest = tools["work_item_suggest"]
    assert set(suggest["inputSchema"]["properties"]) == {
        "work_item_id", "work_kind", "model", "depth", "reason", "repositories", "repositories_from", "notes",
    }
    assert set(suggest["inputSchema"]["required"]) == {"work_item_id", "reason"}
    assert suggest["inputSchema"]["additionalProperties"] is False
    assert suggest["annotations"] == {"destructiveHint": False, "openWorldHint": False}
    assert "Leave out each pick that equals that row" in suggest["description"]
    # A reason alone still comes with the repositories and the notes.
    assert "Leave out every pick when they all fit." in suggest["description"]
    assert "Storing changes nothing" in suggest["description"]
    assert {value for option in suggest["inputSchema"]["properties"]["depth"]["anyOf"]
            for value in option.get("enum", [])} == {"lean", "thorough"}


async def test_the_window_reads_each_suggestion_and_none_while_suggestions_are_off(coordinator):
    scope, token, client = coordinator
    todo, item = _todo(scope), _work_item(scope)
    assert await call(client, token, "work_item_suggest", work_item_id=todo.id, work_kind="small_fix", depth="lean",
                      reason=REASON) == {"stored": True}

    def served() -> dict[str, dict | None]:
        state = read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id)
        return {entry.id: entry.suggestion and entry.suggestion.model_dump(mode="json", exclude={"stored_at"})
                for entry in state.work_items}

    assert served() == {
        todo.id: {"work_kind": "small_fix", "model": None, "depth": "lean", "reason": REASON,
                  "coordinator_name": COORDINATOR, "repositories": None, "repositories_from": None},
        item.id: None,
    }
    _suggest_picks(scope, on=False)
    # Off, the sidecar still stores a suggestion and the coordinator still reads it, but the window gets none.
    assert await call(client, token, "work_item_suggest", work_item_id=item.id, model=OPUS,
                      reason=REASON) == {"stored": True}
    assert served() == {todo.id: None, item.id: None}
    assert (await call(client, token, "work_item_get", work_item_id=item.id))["suggestion"]["model"] == OPUS
    _suggest_picks(scope, on=True)
    assert served()[item.id]["model"] == OPUS


@pytest.mark.parametrize("suggest_picks", [True, False])
async def test_the_notes_reach_the_window_and_the_agents_whatever_the_picks_setting_says(
    coordinator, factory_home, suggest_picks,
):
    """The notes are no pick, so they stand beside the suggestion, and the User story stays as it was."""
    scope, token, client = coordinator
    item = _work_item(scope, text="The login test fails.")
    notes = "- The retry is in `sync.py`.\n\n> \"Retry three times.\" (the project's Context)"
    page = library.get_page(db_uri=scope.db_uri, owner_user_id=scope.user_id, project_id=scope.project_id,
                            page_id=item.notes_page_id)
    _suggest_picks(scope, on=suggest_picks)

    async def served() -> tuple[str | None, str | None]:
        read = await call(client, token, "work_item_get", work_item_id=item.id)
        shown = read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id).model_dump(mode="json")
        row, = shown["work_items"]
        assert (row["suggestion"] is not None) is (suggest_picks and read["suggestion"] is not None)
        return read["coordinator_notes"], row["coordinator_notes"]

    # Both name the notes before there are any.
    assert await served() == (None, None)
    assert await call(client, token, "work_item_suggest", work_item_id=item.id, reason=REASON,
                      notes=f"\n{notes}\u200b\n\n") == {"stored": True}
    assert await served() == (notes, notes)
    assert library.get_page(db_uri=scope.db_uri, owner_user_id=scope.user_id, project_id=scope.project_id,
                            page_id=item.notes_page_id) == page
    # A newer suggestion replaces the older one whole, its notes included.
    assert await call(client, token, "work_item_suggest", work_item_id=item.id, reason=REASON) == {"stored": True}
    assert await served() == (None, None)


@pytest.mark.parametrize(("notes", "said"), [
    (" \n\u200b", "invalid_argument: The notes hold no text. Leave them out when you have none"),
    ("Deploy with the service account.\nAPI_KEY=sample-value", "invalid_argument: The notes, line 2: credential-shaped text"),
    ("x" * (SUGGESTION_NOTES_MAX_CHARS + 1), "invalid_argument"),
], ids=["blank", "a credential", "too long"])
async def test_notes_that_cannot_be_quoted_store_nothing(coordinator, notes, said):
    scope, token, client = coordinator
    item = _work_item(scope)
    refused = await call(client, token, "work_item_suggest", work_item_id=item.id, reason=REASON, notes=notes)
    assert refused.startswith(said) and "sample-value" not in refused
    assert _stored(scope) == {}
    assert await call(client, token, "work_item_suggest", work_item_id=item.id, reason=REASON,
                      notes="x" * SUGGESTION_NOTES_MAX_CHARS) == {"stored": True}


async def test_a_coordinator_whose_records_were_deleted_is_named_by_its_session(coordinator):
    scope, token, client = coordinator
    todo = _todo(scope)
    assert await call(client, token, "work_item_suggest", work_item_id=todo.id, reason=REASON) == {"stored": True}
    with write_transaction(db_uri=scope.db_uri) as session:
        row = session.get(FactoryCoordinatorSuggestionRow, todo.id)
        row.session_id = "a-session-with-no-launch"
        session.add(row)
    entry, = (entry for entry in read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id).work_items
              if entry.id == todo.id)
    assert entry.suggestion.coordinator_name == "a-session-with-no-launch"
    # A launch's name, as Agents shows it, wins once the session has one.
    append_event(db_uri=scope.db_uri, event=events.SessionLaunching(
        user_id=scope.user_id, project_id=scope.project_id, session_id="a-session-with-no-launch",
        harness="claude_code", source="launcher",
        data=events.SessionLaunchingData(name="coord-alpha-b", mode="manual", flow_agent="coordinator",
                                         launch_mode="own_login"),
    ))
    entry, = (entry for entry in read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id).work_items
              if entry.id == todo.id)
    assert entry.suggestion.coordinator_name == "coord-alpha-b"


async def test_a_setting_the_snapshot_cannot_read_shows_no_suggestion_and_logs_once(coordinator, monkeypatch, caplog):
    """The window reads the setting only when an item holds a suggestion, and a failed read shows none and warns, as
    the snapshot's open plans do."""
    scope, token, client = coordinator
    todo = _todo(scope)

    def unreadable(**_):
        raise OperationalError("SELECT value FROM settings", {}, Exception("locked"))

    monkeypatch.setattr(coordinator_suggestions, "work_settings_in_transaction", unreadable)
    with caplog.at_level(logging.WARNING, logger=coordinator_suggestions.__name__):
        state = read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id)
    assert [entry.suggestion for entry in state.work_items] == [None]
    assert [record for record in caplog.records if record.name == coordinator_suggestions.__name__] == []
    assert await call(client, token, "work_item_suggest", work_item_id=todo.id, reason=REASON) == {"stored": True}
    with caplog.at_level(logging.WARNING, logger=coordinator_suggestions.__name__):
        state = read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id)
    assert [entry.suggestion for entry in state.work_items] == [None]
    warned = [record for record in caplog.records if record.name == coordinator_suggestions.__name__]
    assert [(record.levelno, record.error_type) for record in warned] == [(logging.WARNING, "OperationalError")]


async def test_the_coordinators_read_lists_each_kinds_row_and_no_other_agents_does(coordinator):
    """The coordinator leaves out each pick that equals the kind's row, so its work_item_get names every kind's
    picks as the Start box opens them: a project's row over the user's, and the defaults under a removed row. It
    also names the models the coordinator can suggest."""
    scope, token, client = coordinator
    seed_kind_of_work(db_uri=scope.db_uri, owner=scope.user_id)
    with write_transaction(db_uri=scope.db_uri) as session:
        save_kind_of_work(session=session, owner=scope.user_id, project_id=UUID(scope.project_id),
                          work_kind="small_fix", pick=SHIPPED_PICKS["small_fix"].model_copy(
                              update={"model": OPUS, "effort": "low"}))
        session.exec(delete(KindOfWorkRow).where(KindOfWorkRow.owner_user_id == scope.user_id,
                                                 KindOfWorkRow.work_kind == "docs"))
    item = _work_item(scope)
    read = await call(client, token, "work_item_get", work_item_id=item.id)
    assert read["model_menu"] == [OPUS, SONNET]
    rows = {row["work_kind"]: row for row in read["kind_rows"]}
    assert list(rows) == list(get_args(WorkKind))
    assert {kind: tuple(rows[kind].values())[1:] for kind in ("feature", "small_fix", "architecture", "pr_review",
                                                               "general", "docs")} == {
        "feature": ("claude_code", "opus", "high", False),
        # The project's own row wins over the user's.
        "small_fix": ("claude_code", OPUS, "low", False),
        "architecture": ("claude_code", "opus", "xhigh", True),
        "pr_review": ("codex_engine", "gpt-sol-6-1", "high", False),
        "general": ("anton", SONNET, "medium", False),
        # With its row removed, the box recommends Opus at High.
        "docs": ("claude_code", "opus", "high", False),
    }
    # Each row is the Start box's own opening for that kind.
    with read_transaction(db_uri=scope.db_uri) as session:
        for kind in ("small_fix", "docs"):
            opening = resolve_start_prefill(session=session, owner=scope.user_id, project_id=scope.project_id,
                                            work_kind=kind, mode="manual").prefill
            assert (opening.harness, opening.model, opening.effort, opening.ultracode) == tuple(rows[kind].values())[1:]
    member = agent_token(scope, "start-session", flow_agent="start_work", work_item_id=item.id)
    join_work_item(db_uri=scope.db_uri, owner_user_id=scope.user_id, work_item_id=item.id, session_id="start-session")
    assert {"kind_rows", "model_menu"}.isdisjoint(await call(client, member, "work_item_get", work_item_id=item.id))
    tools = {tool["name"]: tool for tool in (await rpc(client, token, "tools/list"))["result"]["tools"]}
    assert "kind_rows lists each kind's row" in tools["work_item_suggest"]["description"]
    assert "The coordinator also gets kind_rows" in tools["work_item_get"]["description"]
