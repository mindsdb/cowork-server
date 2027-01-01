"""The revision that keys each work item by a UUID: a store seeded at its parent keeps every link, start line and
record through the upgrade, its downgrade and a second upgrade."""

import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from functools import partial
from typing import Any, get_args

import pytest
import sqlalchemy as sa
from alembic import command

from cowork.factory import handoffs
from cowork.factory.ask_records import Proposal
from cowork.factory.connection_rules import migration_engine
from cowork.factory.contract import StartHarness
from cowork.factory.cost_line_contracts import cost_line_key
from cowork.factory.events import END_AGENT_REASON
from cowork.factory.first_start import FactoryStartPick, first_proposal
from cowork.factory.lineage import factory_alembic_config, factory_heads, factory_script, run_factory_migrations
from cowork.factory.work_item_contracts import WorkItem, WorkKind, canonical_work_item_id

# These tests upgrade a store from an older revision.
pytestmark = pytest.mark.usefixtures("empty_factory_database")

PARENT = "b4e7d2a91c06"
AT = datetime(2026, 12, 1, tzinfo=UTC)
PROJECT = "project"
#: The ID a line is built with before the store has one, which ``seeded`` then swaps for the stored form.
PLACEHOLDER = "00000000-0000-4000-8000-000000000000"


@dataclass(frozen=True)
class SeedItem:
    """A work item as the parent revision stores it."""

    row_id: int
    number: int
    owner: str
    title: str
    work_kind: WorkKind
    created_at: datetime

    @property
    def public_id(self) -> str:
        return f"wi_{self.row_id}"


ADD_RETRY = SeedItem(row_id=4, number=1, owner="alex", title="Add retry", work_kind="feature", created_at=AT)
FIX_TYPO = SeedItem(
    row_id=7, number=1, owner="blair", title="Fix typo", work_kind="small_fix", created_at=AT + timedelta(hours=1),
)
WRITE_DOCS = SeedItem(
    row_id=9, number=2, owner="alex", title="Write docs", work_kind="docs", created_at=AT + timedelta(hours=2),
)
ITEMS = (ADD_RETRY, FIX_TYPO, WRITE_DOCS)
#: The row ids and numbers the downgrade gives the seeded items: creation order, numbered per owner.
DOWNGRADED = {
    ADD_RETRY.title: replace(ADD_RETRY, row_id=1, number=1),
    FIX_TYPO.title: replace(FIX_TYPO, row_id=2, number=1),
    WRITE_DOCS.title: replace(WRITE_DOCS, row_id=3, number=2),
}
ORPHAN = "wi_99"
HANDOFF_NOTE = "Check {docs} before you start."
COORDINATOR_LINE = "Build on work item 1 (feature): {retry} needs the retry from {docs}."
#: A coordinator's proposal of Build on Add retry, in the coordinator's own words.
COORDINATOR_PROPOSAL = {
    "flow_agent": "build", "work_item_id": ADD_RETRY.public_id, "harness": "claude_code", "working_folder": "",
    "start_line": COORDINATOR_LINE.format(retry="wi_4", docs="wi_9"),
    "proposed_by_session_id": "coordinator", "proposed_by_name": "Coordinator",
}


# --- Writing a store at the parent revision ------------------------------------------------------------------------


def upgrade_to(connection: sa.Connection, revision: str) -> None:
    config = factory_alembic_config()
    config.attributes["connection"] = connection
    command.upgrade(config, revision)


def downgrade_to(connection: sa.Connection, revision: str) -> None:
    config = factory_alembic_config()
    config.attributes["connection"] = connection
    command.downgrade(config, revision)


def _placeholder(column_type: sa.types.TypeEngine) -> Any:
    if isinstance(column_type, sa.JSON):
        return []
    if isinstance(column_type, sa.DateTime):
        return AT
    if isinstance(column_type, sa.Date):
        return date(2026, 12, 1)
    if isinstance(column_type, sa.Boolean):
        return False
    if isinstance(column_type, (sa.Integer, sa.Numeric, sa.Float)):
        return 0
    return "x"


def insert(connection: sa.Connection, table: str, **values: Any) -> None:
    """One row of ``table``, with a placeholder in each required column ``values`` leaves out. A primary key left
    out is the table's own row id."""
    reflected = sa.Table(table, sa.MetaData(), autoload_with=connection)
    row = dict(values)
    for column in reflected.columns:
        if (column.name in row or column.nullable or column.primary_key or column.server_default is not None
                or column.computed is not None):
            continue
        row[column.name] = _placeholder(column.type)
    connection.execute(sa.insert(reflected), row)


def seeded(value: Any, *, item: SeedItem) -> Any:
    """``value``, built with ``PLACEHOLDER``, as a store keyed by row id holds it: the line's head names ``item``'s
    number and each ID is its ``wi_<id>``."""
    if isinstance(value, str):
        return (value.replace(f"on work item {PLACEHOLDER[:8]} (", f"on work item {item.number} (", 1)
                .replace(PLACEHOLDER, item.public_id))
    if isinstance(value, dict):
        return {key: seeded(entry, item=item) for key, entry in value.items()}
    if isinstance(value, list):
        return [seeded(entry, item=item) for entry in value]
    return value


def work_item(item: SeedItem, *, item_id: str) -> WorkItem:
    return WorkItem(
        id=item_id, title=item.title, project_id=PROJECT, owner_user_id=item.owner, work_kind=item.work_kind,
        state="in_progress", created_at=item.created_at, updated_at=item.created_at,
    )


def first_start(item: SeedItem, *, item_id: str, harness: StartHarness) -> dict:
    """The first agent's proposal the current build writes for ``item`` keyed by ``item_id``."""
    pick = FactoryStartPick(model=None, effort=None, ultracode=False, harness=harness)
    return first_proposal(item=work_item(item, item_id=item_id), pick=pick, images=()).model_dump(mode="json")


def handoff(item: SeedItem, *, item_id: str, note: str) -> dict:
    """The hand-off to Build the current build writes for ``item``, with ``note`` on its own line."""
    built = work_item(item, item_id=item_id)
    heads = {
        harness: handoffs._start_line_head(item=built, next_agent="build", harness=harness, update_page_id=None)
        for harness in get_args(StartHarness)
    }
    return Proposal(
        flow_agent="build", work_item_id=item_id, work_kind=item.work_kind, harness="claude_code",
        start_line=heads["claude_code"] + "\n" + note, start_line_heads=heads, working_folder="",
    ).model_dump(mode="json")


def _ask(connection: sa.Connection, ask_id: str, *, work_item_id: str | None, **values: Any) -> None:
    defaults = {
        "user_id": ADD_RETRY.owner, "project_id": PROJECT, "source": "sidecar", "kind": "next_agent",
        "summary": ask_id, "opened_at": AT, "answerable_in": ["inbox"], "state": "open", "changes": [],
    }
    insert(connection, "asks", ask_id=ask_id, work_item_id=work_item_id, **(defaults | values))


def _event(connection: sa.Connection, seq: int, *, kind: str, work_item_id: str | None, **values: Any) -> None:
    defaults = {
        "event_id": f"event-{seq}", "schema_version": 1, "at": AT, "received_at": AT, "user_id": ADD_RETRY.owner,
        "project_id": PROJECT, "source": "launcher", "source_event_id": f"source-{seq}", "data": {},
    }
    insert(connection, "factory_events", seq=seq, kind=kind, work_item_id=work_item_id, **(defaults | values))


def _used_go(connection: sa.Connection, ask_id: str, *, item: SeedItem, harness: StartHarness, session_id: str,
             launch_seq: int, launch_data: dict) -> None:
    """A go a launch used, with that launch's event."""
    proposal = seeded(first_start(item, item_id=PLACEHOLDER, harness=harness), item=item)
    _ask(
        connection, ask_id, work_item_id=item.public_id, state="answered", decision="start", proposal=proposal,
        go_pick={"harness": harness}, go_start_line=proposal["start_line"], go_by="click", go_recorded_at=AT,
        go_used_at=AT, launch_session_id=session_id,
    )
    _event(
        connection, launch_seq, kind="session.launching", work_item_id=item.public_id, session_id=session_id,
        harness=harness, data=launch_data,
    )


def _hosted_tab(connection: sa.Connection, tab_id: str, *, item: SeedItem, harness: StartHarness,
                launch_seq: int, trust_step: bool = False) -> None:
    """The tab row of the process that registered on the launch at ``launch_seq``, which ran Codex's trust step
    when ``trust_step`` says so."""
    insert(
        connection, "factory_hosted_tabs", tab_id=tab_id, launch_seq=launch_seq, user_id=item.owner,
        project_id=PROJECT, harness=harness, name=tab_id, flow_agent="start_work", work_item_id=item.public_id,
        cwd="/factory", extra_dirs=[], trust_step=trust_step,
    )


def _advance_stream(connection: sa.Connection, *, last_seq: int) -> None:
    """Move the stream past the events a test adds after the seeded ones."""
    connection.exec_driver_sql("UPDATE factory_stream SET last_seq = ?", (last_seq,))


def _seed_items(connection: sa.Connection) -> None:
    for item in ITEMS:
        insert(
            connection, "factory_work_items", id=item.row_id, number=item.number, owner_user_id=item.owner,
            project_id=PROJECT, title=item.title, item_type="work_item", state="in_progress", mode="manual",
            work_kind=item.work_kind, priority=0, created_at=item.created_at, updated_at=item.created_at,
            sources=[], parts=[], prs=[], combined_from=[], work_kind_fixed=False,
        )
    connection.exec_driver_sql(
        "UPDATE factory_work_items SET combined_into = ? WHERE id = ?", (ADD_RETRY.public_id, WRITE_DOCS.row_id),
    )
    connection.exec_driver_sql(
        "UPDATE factory_work_items SET combined_from = ? WHERE id = ?",
        (json.dumps([WRITE_DOCS.public_id, ORPHAN]), ADD_RETRY.row_id),
    )
    connection.exec_driver_sql("INSERT INTO factory_work_item_counters VALUES ('alex', 2), ('blair', 1)")


def _seed_item_tables(connection: sa.Connection) -> None:
    for member_id, item, session_id in ((10, ADD_RETRY, "s-build"), (11, ADD_RETRY, "s-used"),
                                        (12, FIX_TYPO, "s-engine"), (13, WRITE_DOCS, "s-trust")):
        insert(connection, "factory_work_item_members", id=member_id, work_item_id=item.row_id, session_id=session_id)
    insert(
        connection, "factory_work_item_prompts", member_id=11, launch_id="go-used",
        text="Start work on work item 1 (feature). Read it with work_item_get for wi_4.", saved_at=AT,
    )
    for item, position, resource_id in ((ADD_RETRY, 0, "r1"), (ADD_RETRY, 1, "r2"), (FIX_TYPO, 0, "r1")):
        insert(
            connection, "factory_work_item_repositories", work_item_id=item.row_id, position=position,
            resource_id=resource_id, repo="Acme/Repo", base_branch="main",
        )
    insert(
        connection, "factory_pull_requests", owner_user_id=ADD_RETRY.owner, origin="github.com", repo="Acme/Repo",
        number=812, work_item_id=ADD_RETRY.row_id, session_id="s-build", state="open", opened_at=AT, updated_at=AT,
        head_sha="abc123", failing_checks=[],
    )
    for worktree_id, item, session_id, removed_at in ((20, ADD_RETRY, "s-build", None), (21, FIX_TYPO, "s-old", AT)):
        insert(
            connection, "factory_worktrees", id=worktree_id, public_id=f"wt_{worktree_id}", owner_user_id=item.owner,
            session_id=session_id, work_item_id=item.row_id, position=0, kind="worktree", resource_id="r1",
            path=f"/factory/workspaces/{session_id}", created_at=AT, removed_at=removed_at,
        )
    insert(
        connection, "factory_worktrees", id=22, owner_user_id=ADD_RETRY.owner, session_id="coordinator",
        project_id=PROJECT, position=0, kind="project_folder", path="/projects/acme", created_at=AT,
    )
    # A removed worktree's id is never given out again.
    connection.exec_driver_sql("UPDATE sqlite_sequence SET seq = 30 WHERE name = 'factory_worktrees'")
    insert(
        connection, "factory_branch_worktrees", worktree_id=20, work_item_id=ADD_RETRY.row_id, resource_id="r1",
        branch="wi-1-add-retry", holder_session_id="s-build",
    )
    insert(
        connection, "factory_branch_worktrees", worktree_id=21, work_item_id=FIX_TYPO.row_id, resource_id="r1",
        branch="wi-1-fix-typo",
    )
    for session_id, worktree_id, ask_id in (("s-build", 20, "go-build"), ("s-old", 21, "go-old")):
        insert(
            connection, "factory_branch_leases", session_id=session_id, worktree_id=worktree_id, ask_id=ask_id,
            opened_seq=1, position=0, acquired_at=AT, confirmed=True,
        )


def _seed_asks(connection: sa.Connection) -> None:
    _ask(
        connection, "handoff", work_item_id=ADD_RETRY.public_id, session_id="s-start",
        proposal=seeded(handoff(ADD_RETRY, item_id=PLACEHOLDER, note=HANDOFF_NOTE.format(docs="wi_9")), item=ADD_RETRY),
        handoff={"kind": "next", "flow_agent": "start_work", "report_written": True},
    )
    unused = seeded(first_start(WRITE_DOCS, item_id=PLACEHOLDER, harness="codex_tab"), item=WRITE_DOCS)
    _ask(
        connection, "go-unused", work_item_id=WRITE_DOCS.public_id, state="answered", decision="start",
        proposal=unused, go_pick={"harness": "codex_tab"}, go_start_line=unused["start_line"], go_by="click",
        go_recorded_at=AT,
    )
    # A Codex engine launch still open with no process on record: a failed start reopens its go.
    _used_go(connection, "go-engine", item=FIX_TYPO, harness="codex_engine", session_id="s-engine", launch_seq=10,
             launch_data={})
    # A Codex tab's trust step: Start again sends its go's line.
    _used_go(connection, "go-trust", item=WRITE_DOCS, harness="codex_tab", session_id="s-trust", launch_seq=11,
             launch_data={"trust_step": True})
    # A launch a process registered on: its line is history.
    _used_go(connection, "go-used", item=ADD_RETRY, harness="claude_code", session_id="s-used", launch_seq=12,
             launch_data={})
    # A Codex engine launch whose agent started a turn: its workspace was ready, so no failed start reopens its go.
    _used_go(connection, "go-engine-ran", item=FIX_TYPO, harness="codex_engine", session_id="s-engine-ran",
             launch_seq=13, launch_data={})
    _event(connection, 14, kind="turn.started", work_item_id=FIX_TYPO.public_id, session_id="s-engine-ran",
           harness="codex_engine", source="engine", data={"turn_index": 1})
    for tab_id, launch_seq, item, harness in (("s-used", 12, ADD_RETRY, "claude_code"),
                                              ("s-trust", 11, WRITE_DOCS, "codex_tab")):
        _hosted_tab(connection, tab_id, item=item, harness=harness, launch_seq=launch_seq)
    _ask(
        connection, "coordinator-proposal", work_item_id=ADD_RETRY.public_id, session_id="coordinator",
        proposal=COORDINATOR_PROPOSAL,
    )
    _ask(
        connection, "coordinator-changes", work_item_id=None, kind="work_item_change", session_id="coordinator",
        changes=[
            {"action": "combine", "work_item_id": WRITE_DOCS.public_id, "target_id": ADD_RETRY.public_id,
             "reason": "Same fix", "selected": True},
            {"action": "set_priority", "work_item_id": ORPHAN, "value": 1, "reason": "Gone", "selected": False},
            {"action": "combine", "work_item_id": FIX_TYPO.public_id, "target_id": ORPHAN, "reason": "Gone",
             "selected": False},
        ],
    )


def _seed_records(connection: sa.Connection) -> None:
    _event(connection, 1, kind="work_item.changed", work_item_id="wi_4", data={"note": "wi_4 changed"})
    _event(connection, 2, kind="work_item.changed", work_item_id="work")
    _event(connection, 3, kind="work_item.changed", work_item_id=ORPHAN)
    connection.exec_driver_sql("UPDATE factory_stream SET last_seq = 14")
    insert(connection, "library_pages", page_id="pg_1", owner_user_id=ADD_RETRY.owner, project_id=PROJECT,
           kind="findings", title="Findings", path="findings.md", work_item_id="wi_4", head_version=1, open_asks=0,
           created_at=AT, updated_at=AT)
    insert(connection, "library_tray_sends", send_id="snd_1", owner_user_id=ADD_RETRY.owner, project_id=PROJECT,
           page_id="pg_1", session_id="s-build", agent_name="Build", harness="claude_code", work_item_id="wi_9",
           state="typed", inline=True, parts=[], spans=[], created_at=AT, updated_at=AT)
    insert(connection, "library_source_requests", owner_user_id=FIX_TYPO.owner, request_id="req_1",
           project_id=PROJECT, work_item_id="wi_7", fingerprint="fp-wi_7")
    # A saved filter that names no item filters on nothing, whatever its form.
    for owner, library_filter, agents_filter in ((ADD_RETRY.owner, "wi_4", "wi_9"), (FIX_TYPO.owner, ORPHAN, ORPHAN),
                                                 ("casey", "not-an-item", "not-an-item")):
        insert(connection, "factory_library_work_item_filters", owner_user_id=owner, project_id=PROJECT,
               work_item_id=library_filter)
        insert(connection, "factory_agents_views", owner_user_id=owner, work_item_id=agents_filter)
    for session_id, item_id in (("s-build", "wi_4"), ("s-orphan", ORPHAN)):
        insert(connection, "factory_session_records", session_id=session_id, user_id=ADD_RETRY.owner,
               project_id=PROJECT, work_item_id=item_id)
    insert(connection, "factory_session_rows", session_id="s-build", user_id=ADD_RETRY.owner, project_id=PROJECT,
           projection={"work_item_id": "wi_4", "kept_branch_owners": [
               {"work_item_id": "wi_4", "branch": "wi-1-add-retry"}, {"work_item_id": ORPHAN, "branch": "gone"},
           ]})
    insert(connection, "factory_run_rollups", session_id="s-build", work_item_id="wi_4", estimates=[
        {"session_id": "s-build", "work_item_id": "wi_4"}, {"session_id": "s-build", "work_item_id": ORPHAN},
    ])
    insert(connection, "factory_work_item_rollups", work_item_id="wi_4", started_at=AT,
           first_estimate={"session_id": "s-build", "work_item_id": "wi_4"},
           cost_line={"key": "ck_retry", "work_item_id": "wi_4", "combined_into": "ck_other"})
    insert(connection, "factory_work_item_rollups", work_item_id=ORPHAN, started_at=AT)
    for scope, scope_id in (("item", "wi_4"), ("item", ORPHAN), ("run", "s-build")):
        insert(connection, "factory_measurement_slices", scope=scope, scope_id=scope_id, turn_index=-1,
               maker="anthropic", model="claude", effort="high")


def seed_store(connection: sa.Connection) -> None:
    """Two owners' work items and every record that names one, written at the parent revision."""
    _seed_items(connection)
    _seed_item_tables(connection)
    _seed_asks(connection)
    _seed_records(connection)


def seed_and_upgrade(factory_home, *, also: Callable[[sa.Connection], None] | None = None) -> None:
    """A store seeded at the parent revision, with the rows ``also`` adds, then migrated as a start migrates it."""
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            upgrade_to(connection, PARENT)
            seed_store(connection)
            if also is not None:
                also(connection)
    finally:
        engine.dispose()
    run_factory_migrations(db_uri=factory_home.db_uri)


# --- Reading it back -----------------------------------------------------------------------------------------------


def item_ids(factory_home) -> dict[str, Any]:
    """Each seeded item's stored ID, by title."""
    return dict(factory_home.rows(sql="SELECT title, id FROM factory_work_items"))


def links(factory_home) -> dict[str, set[tuple]]:
    """Every row keyed by a work item, with the item's title in place of its key."""
    joined = {
        "members": "SELECT c.id, w.title FROM factory_work_item_members c",
        "repositories": "SELECT c.position, c.resource_id, w.title FROM factory_work_item_repositories c",
        "pull_requests": "SELECT c.number, c.session_id, w.title FROM factory_pull_requests c",
        "worktrees": "SELECT c.id, c.session_id, c.path, c.removed_at IS NOT NULL, w.title FROM factory_worktrees c",
        "branch_worktrees": (
            "SELECT c.worktree_id, c.branch, c.holder_session_id, w.title FROM factory_branch_worktrees c"
        ),
    }
    return {
        name: set(factory_home.rows(sql=f"{select} LEFT JOIN factory_work_items w ON w.id = c.work_item_id"))
        for name, select in joined.items()
    }


SEEDED_LINKS = {
    "members": {(10, "Add retry"), (11, "Add retry"), (12, "Fix typo"), (13, "Write docs")},
    "repositories": {(0, "r1", "Add retry"), (1, "r2", "Add retry"), (0, "r1", "Fix typo")},
    "pull_requests": {(812, "s-build", "Add retry")},
    "worktrees": {
        (20, "s-build", "/factory/workspaces/s-build", 0, "Add retry"),
        (21, "s-old", "/factory/workspaces/s-old", 1, "Fix typo"),
        (22, "coordinator", "/projects/acme", 0, None),
    },
    "branch_worktrees": {(20, "wi-1-add-retry", "s-build", "Add retry"), (21, "wi-1-fix-typo", None, "Fix typo")},
}
SEEDED_LEASES = [("s-build", 20), ("s-old", 21)]
#: What the downgrade keeps. The build before the rekey refuses a removed branch folder recorded under another item's
#: key, so the removed branch worktree 21 goes with its lease, and the live one stays.
DOWNGRADED_LINKS = {
    **SEEDED_LINKS,
    "worktrees": SEEDED_LINKS["worktrees"] - {(21, "s-old", "/factory/workspaces/s-old", 1, "Fix typo")},
    "branch_worktrees": SEEDED_LINKS["branch_worktrees"] - {(21, "wi-1-fix-typo", None, "Fix typo")},
}
DOWNGRADED_LEASES = [("s-build", 20)]


def column_types(factory_home, *, column: str = "work_item_id") -> set[str]:
    tables = ("factory_work_item_members", "factory_work_item_repositories", "factory_pull_requests",
              "factory_branch_worktrees")
    return {
        kind for table in tables for (kind,) in factory_home.rows(sql=f"SELECT DISTINCT typeof({column}) FROM {table}")
    }


def json_column(factory_home, sql: str, parameters: tuple = ()) -> Any:
    (stored,) = factory_home.rows(sql=sql, parameters=parameters)[0]
    return None if stored is None else json.loads(stored)


def ask(factory_home, ask_id: str) -> dict:
    (proposal, changes, go_start_line, work_item_id), = factory_home.rows(
        sql="SELECT proposal, changes, go_start_line, work_item_id FROM asks WHERE ask_id = ?", parameters=(ask_id,),
    )
    return {"proposal": json.loads(proposal) if proposal else None, "changes": json.loads(changes),
            "go_start_line": go_start_line, "work_item_id": work_item_id}


def launchable_go(item: SeedItem, *, item_id: str, harness: StartHarness) -> dict:
    """A go a launch can still send, as the upgrade leaves it: its proposal and line read as this build writes them."""
    expected = first_start(item, item_id=item_id, harness=harness)
    return {"proposal": expected, "changes": [], "go_start_line": expected["start_line"], "work_item_id": item_id}


def kept_go(item: SeedItem, *, item_id: str, harness: StartHarness) -> dict:
    """A used go no launch sends again, as the upgrade leaves it: it names ``item_id``, and its line stays as its
    process received it."""
    used = seeded(first_start(item, item_id=PLACEHOLDER, harness=harness), item=item)
    return {"proposal": {**used, "work_item_id": item_id}, "changes": [], "go_start_line": used["start_line"],
            "work_item_id": item_id}


def stream_epoch(factory_home) -> int:
    return factory_home.rows(sql="SELECT epoch FROM factory_stream")[0][0]


def _assert_shared_shape(factory_home, *, kept: dict[str, set[tuple]], leases: list[tuple[str, int]]) -> None:
    """What every direction keeps: the links in ``kept``, the foreign keys, history and the worktree id mark."""
    assert links(factory_home) == kept
    assert factory_home.rows(sql="PRAGMA foreign_key_check") == []
    assert factory_home.rows(sql="SELECT seq FROM sqlite_sequence WHERE name = 'factory_worktrees'") == [(30,)]
    assert sorted(factory_home.rows(sql="SELECT session_id, worktree_id FROM factory_branch_leases")) == leases
    assert factory_home.rows(sql="SELECT member_id, text FROM factory_work_item_prompts") == [
        (11, "Start work on work item 1 (feature). Read it with work_item_get for wi_4."),
    ]
    assert factory_home.rows(sql="SELECT fingerprint FROM library_source_requests") == [("fp-wi_7",)]
    assert json_column(factory_home, "SELECT data FROM factory_events WHERE seq = 1") == {"note": "wi_4 changed"}


# --- The tests -----------------------------------------------------------------------------------------------------


def _assert_upgraded(factory_home, *, epoch_before: int) -> dict[str, str]:
    ids = item_ids(factory_home)
    assert sorted(ids) == sorted(item.title for item in ITEMS)
    # An upgrade never fabricates a person's ticket choice, including on an in-progress item.
    assert factory_home.rows(sql="SELECT no_ticket_at, no_ticket_by FROM factory_work_items") == [
        (None, None) for _ in ITEMS
    ]
    assert all(canonical_work_item_id(work_item_id=item_id) == item_id for item_id in ids.values())
    retry, typo, docs = (ids[item.title] for item in ITEMS)
    _assert_shared_shape(factory_home, kept=SEEDED_LINKS, leases=SEEDED_LEASES)
    assert column_types(factory_home) == {"text"}
    # Each item keeps the cost line key its old ID gives, so a line with no session record keeps one key.
    assert sorted(factory_home.rows(sql="SELECT title, line_key FROM factory_work_items")) == sorted(
        (item.title, cost_line_key(item.public_id)) for item in ITEMS
    )
    assert "number" not in {name for _, name, *_ in factory_home.rows(sql="PRAGMA table_info(factory_work_items)")}
    assert not factory_home.rows(sql="SELECT name FROM sqlite_master WHERE name = 'factory_work_item_counters'")
    assert stream_epoch(factory_home) > epoch_before

    # Every copy names the item by its UUID; an orphan's value is empty, or its row is gone.
    assert factory_home.rows(sql="SELECT seq, work_item_id FROM factory_events WHERE seq <= 3 ORDER BY seq") == [
        (1, retry), (2, "work"), (3, None),
    ]
    assert factory_home.rows(sql="SELECT combined_into FROM factory_work_items WHERE id = ?", parameters=(docs,)) == [
        (retry,),
    ]
    assert json_column(factory_home, "SELECT combined_from FROM factory_work_items WHERE id = ?", (retry,)) == [docs]
    assert sorted(factory_home.rows(sql="SELECT tab_id, work_item_id FROM factory_hosted_tabs")) == [
        ("s-trust", docs), ("s-used", retry),
    ]
    assert factory_home.rows(sql="SELECT owner_user_id, work_item_id FROM factory_library_work_item_filters") == [
        ("alex", retry),
    ]
    assert sorted(factory_home.rows(sql="SELECT owner_user_id, work_item_id FROM factory_agents_views")) == [
        ("alex", docs), ("blair", None), ("casey", None),
    ]
    assert sorted(factory_home.rows(sql="SELECT session_id, work_item_id FROM factory_session_records")) == [
        ("s-build", retry), ("s-orphan", None),
    ]
    assert factory_home.rows(sql="SELECT work_item_id FROM library_pages") == [(retry,)]
    assert factory_home.rows(sql="SELECT work_item_id FROM library_tray_sends") == [(docs,)]
    assert factory_home.rows(sql="SELECT work_item_id FROM library_source_requests") == [(typo,)]
    assert factory_home.rows(sql="SELECT work_item_id FROM factory_run_rollups") == [(retry,)]
    assert factory_home.rows(sql="SELECT work_item_id FROM factory_work_item_rollups") == [(retry,)]
    assert sorted(factory_home.rows(sql="SELECT scope, scope_id FROM factory_measurement_slices")) == [
        ("item", retry), ("run", "s-build"),
    ]
    assert json_column(factory_home, "SELECT projection FROM factory_session_rows") == {
        "work_item_id": retry, "kept_branch_owners": [{"work_item_id": retry, "branch": "wi-1-add-retry"}],
    }
    assert [json.loads(value) for value, in factory_home.rows(sql="SELECT value FROM factory_plan_estimates ORDER BY id")] == [
        {"session_id": "s-build", "work_item_id": retry}, {"session_id": "s-build", "work_item_id": None},
    ]
    assert json_column(factory_home, "SELECT first_estimate FROM factory_work_item_rollups") == {
        "session_id": "s-build", "work_item_id": retry,
    }
    assert json_column(factory_home, "SELECT cost_line FROM factory_work_item_rollups") == {
        "key": "ck_retry", "work_item_id": retry, "combined_into": "ck_other",
    }
    return ids


def _assert_upgraded_asks(factory_home, *, ids: dict[str, str]) -> None:
    retry, typo, docs = (ids[item.title] for item in ITEMS)
    # Each line a launch can still send reads as this build writes it.
    expected_handoff = handoff(ADD_RETRY, item_id=retry, note=HANDOFF_NOTE.format(docs=docs))
    assert ask(factory_home, "handoff") == {
        "proposal": expected_handoff, "changes": [], "go_start_line": None, "work_item_id": retry,
    }
    for ask_id, item, harness in (("go-unused", WRITE_DOCS, "codex_tab"), ("go-engine", FIX_TYPO, "codex_engine"),
                                  ("go-trust", WRITE_DOCS, "codex_tab")):
        assert ask(factory_home, ask_id) == launchable_go(item, item_id=ids[item.title], harness=harness)
    # A hand-off's card shows the head for the harness the user picks.
    built = work_item(ADD_RETRY, item_id=retry)
    assert handoffs.start_line_for_harness(
        start_line=expected_handoff["start_line"], item=built, next_agent="build", update_page_id=None,
        proposed="claude_code", picked="codex_tab",
    ) == expected_handoff["start_line_heads"]["codex_tab"] + "\n" + HANDOFF_NOTE.format(docs=docs)
    # A go a process received keeps the line it sent, and so does a go whose engine agent started a turn.
    for ask_id, item, harness in (("go-used", ADD_RETRY, "claude_code"), ("go-engine-ran", FIX_TYPO, "codex_engine")):
        assert ask(factory_home, ask_id) == kept_go(item, item_id=ids[item.title], harness=harness)
    # A coordinator's own words keep their head; only the IDs change.
    assert ask(factory_home, "coordinator-proposal")["proposal"]["start_line"] == COORDINATOR_LINE.format(
        retry=retry, docs=docs,
    )
    assert ask(factory_home, "coordinator-changes")["changes"] == [
        {"action": "combine", "work_item_id": docs, "target_id": retry, "reason": "Same fix", "selected": True},
        {"action": "combine", "work_item_id": typo, "target_id": None, "reason": "Gone", "selected": False},
    ]


def _assert_downgraded(factory_home, *, epoch_before: int) -> None:
    assert factory_home.rows(sql="SELECT id, number, owner_user_id, title FROM factory_work_items ORDER BY id") == [
        (item.row_id, item.number, item.owner, title) for title, item in DOWNGRADED.items()
    ]
    assert sorted(factory_home.rows(sql="SELECT * FROM factory_work_item_counters")) == [("alex", 2), ("blair", 1)]
    _assert_shared_shape(factory_home, kept=DOWNGRADED_LINKS, leases=DOWNGRADED_LEASES)
    # No removed branch worktree's records survive, so the build before the rekey checks its branch out into a new
    # folder. The live one keeps its folder and its lease.
    assert factory_home.rows(sql=(
        "SELECT b.worktree_id, w.removed_at IS NOT NULL FROM factory_branch_worktrees b "
        "JOIN factory_worktrees w ON w.id = b.worktree_id"
    )) == [(20, 0)]
    assert column_types(factory_home) == {"integer"}
    assert "line_key" not in {name for _, name, *_ in factory_home.rows(sql="PRAGMA table_info(factory_work_items)")}
    assert stream_epoch(factory_home) > epoch_before
    (table_sql,), = factory_home.rows(sql="SELECT sql FROM sqlite_master WHERE name = 'factory_work_items'")
    assert "AUTOINCREMENT" in table_sql and "UNIQUE (owner_user_id, number)" in table_sql

    retry, typo, docs = (DOWNGRADED[item.title] for item in ITEMS)
    assert factory_home.rows(sql="SELECT seq, work_item_id FROM factory_events WHERE seq <= 3 ORDER BY seq") == [
        (1, retry.public_id), (2, "work"), (3, None),
    ]
    assert json_column(factory_home, "SELECT combined_from FROM factory_work_items WHERE id = 1") == [docs.public_id]
    assert factory_home.rows(sql="SELECT work_item_id FROM library_source_requests") == [(typo.public_id,)]
    assert sorted(factory_home.rows(sql="SELECT scope, scope_id FROM factory_measurement_slices")) == [
        ("item", retry.public_id), ("run", "s-build"),
    ]
    cost_line = json_column(factory_home, "SELECT cost_line FROM factory_work_item_rollups")
    assert cost_line == {"key": "ck_retry", "work_item_id": retry.public_id, "combined_into": "ck_other"}
    # The heads name the numbers again, as the build before the rekey wrote them.
    assert ask(factory_home, "handoff")["proposal"] == seeded(
        handoff(ADD_RETRY, item_id=PLACEHOLDER, note=HANDOFF_NOTE.format(docs=docs.public_id)), item=retry,
    )
    for ask_id, item, harness in (("go-unused", docs, "codex_tab"), ("go-engine", typo, "codex_engine")):
        expected = seeded(first_start(item, item_id=PLACEHOLDER, harness=harness), item=item)
        assert ask(factory_home, ask_id)["go_start_line"] == expected["start_line"]
        assert ask(factory_home, ask_id)["proposal"] == expected
    assert ask(factory_home, "coordinator-proposal")["proposal"]["start_line"] == COORDINATOR_LINE.format(
        retry=retry.public_id, docs=docs.public_id,
    )


def test_the_rekey_keeps_every_link_and_its_downgrade_numbers_the_items_again(factory_home):
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            upgrade_to(connection, PARENT)
            seed_store(connection)
        epoch = stream_epoch(factory_home)
        run_factory_migrations(db_uri=factory_home.db_uri)
        with engine.connect() as connection:
            # Later factory revisions run on top of the rekey, so the store ends at every head of the lineage.
            assert factory_heads(connection=connection) == tuple(sorted(factory_script().get_heads()))
        ids = _assert_upgraded(factory_home, epoch_before=epoch)
        _assert_upgraded_asks(factory_home, ids=ids)

        epoch = stream_epoch(factory_home)
        with engine.begin() as connection:
            downgrade_to(connection, PARENT)
        _assert_downgraded(factory_home, epoch_before=epoch)

        epoch = stream_epoch(factory_home)
        run_factory_migrations(db_uri=factory_home.db_uri)
        again = item_ids(factory_home)
        assert all(canonical_work_item_id(work_item_id=item_id) == item_id for item_id in again.values())
        # A round trip mints new UUIDs, and each item's line key comes from the ID the downgrade gave it.
        assert set(again.values()).isdisjoint(ids.values())
        assert sorted(factory_home.rows(sql="SELECT title, line_key FROM factory_work_items")) == sorted(
            (title, cost_line_key(item.public_id)) for title, item in DOWNGRADED.items()
        )
        assert links(factory_home) == DOWNGRADED_LINKS
        assert factory_home.rows(sql="PRAGMA foreign_key_check") == []
        assert stream_epoch(factory_home) > epoch
        assert ask(factory_home, "handoff")["proposal"] == handoff(
            ADD_RETRY, item_id=again[ADD_RETRY.title], note=HANDOFF_NOTE.format(docs=again[WRITE_DOCS.title]),
        )
    finally:
        engine.dispose()


def test_an_empty_store_upgrades_and_downgrades(factory_home):
    """A first start runs the revision on a store with no work item, and a fresh store's worktree ids start at 1.
    The epoch moves each way all the same."""
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.begin() as connection:
            upgrade_to(connection, PARENT)
        epoch = stream_epoch(factory_home)
        run_factory_migrations(db_uri=factory_home.db_uri)
        assert factory_home.rows(sql="SELECT COUNT(*) FROM factory_work_items") == [(0,)]
        assert factory_home.rows(sql="SELECT seq FROM sqlite_sequence WHERE name = 'factory_worktrees'") == []
        with engine.begin() as connection:
            downgrade_to(connection, PARENT)
        assert factory_home.rows(sql="SELECT COUNT(*) FROM factory_work_item_counters") == [(0,)]
        run_factory_migrations(db_uri=factory_home.db_uri)
        assert factory_home.rows(sql="PRAGMA foreign_key_check") == []
        assert stream_epoch(factory_home) > epoch
    finally:
        engine.dispose()


def _seed_near_public_ids(connection: sa.Connection) -> None:
    _event(connection, 4, kind="work_item.changed", work_item_id="wi_4x")
    insert(connection, "factory_measurement_slices", scope="item", scope_id="wi_4x", turn_index=-1,
           maker="anthropic", model="claude", effort="high")


def test_a_text_value_that_is_not_exactly_a_public_id_keeps_its_text(factory_home):
    """``wi_4x`` starts as a public ID does but holds no row id, so it names no orphan: it keeps its text where an
    orphan's value empties, and its row where an orphan's row goes."""
    seed_and_upgrade(factory_home, also=_seed_near_public_ids)
    assert factory_home.rows(sql="SELECT work_item_id FROM factory_events WHERE seq = 4") == [("wi_4x",)]
    assert factory_home.rows(sql="SELECT scope_id FROM factory_measurement_slices WHERE scope_id = 'wi_4x'") == [
        ("wi_4x",),
    ]


def _seed_json_text_that_names_no_item(connection: sa.Connection) -> None:
    insert(connection, "factory_session_rows", session_id="s-other", user_id=ADD_RETRY.owner, project_id=PROJECT,
           projection={"work_item_id": "work", "kept_branch_owners": [{"work_item_id": "work", "branch": "work"}]})
    insert(connection, "factory_run_rollups", session_id="s-other", work_item_id="work",
           estimates=[{"session_id": "s-other", "work_item_id": "work"}])


def test_a_json_value_that_is_no_public_id_stays_as_it_is(factory_home):
    """Only a ``wi_<id>`` that names no item is an orphan inside JSON too, so other text keeps its field and its
    list entry."""
    seed_and_upgrade(factory_home, also=_seed_json_text_that_names_no_item)
    assert json_column(factory_home, "SELECT projection FROM factory_session_rows WHERE session_id = ?",
                       ("s-other",)) == {
        "work_item_id": "work", "kept_branch_owners": [{"work_item_id": "work", "branch": "work"}],
    }
    assert json_column(factory_home, "SELECT value FROM factory_plan_estimates WHERE session_id = ?",
                       ("s-other",)) == {"session_id": "s-other", "work_item_id": "work"}


def _seed_routed_go(connection: sa.Connection) -> None:
    """A coordinator's proposal whose card's Start answered a hand-off, and the hand-off's go that Start recorded with
    the card's line, which no launch used yet."""
    _ask(
        connection, "coordinator-routed", work_item_id=ADD_RETRY.public_id, session_id="coordinator",
        state="answered", decision="start", proposal=COORDINATOR_PROPOSAL,
    )
    _ask(
        connection, "routed-go", work_item_id=ADD_RETRY.public_id, session_id="s-routed",
        proposal=seeded(handoff(ADD_RETRY, item_id=PLACEHOLDER, note=HANDOFF_NOTE.format(docs="wi_9")), item=ADD_RETRY),
        handoff={"kind": "next", "flow_agent": "start_work", "report_written": True}, state="answered",
        decision="start", go_pick={"harness": "claude_code"}, go_start_line=COORDINATOR_PROPOSAL["start_line"],
        go_by="click", go_recorded_at=AT, go_proposal_ask_id="coordinator-routed",
    )


def test_a_coordinator_proposal_that_answered_a_hand_off_reads_its_new_ids(factory_home):
    """A failed launch of the hand-off's go reopens this card with its own proposal, whose Start then sends the
    proposal's line."""
    seed_and_upgrade(factory_home, also=_seed_routed_go)
    ids = item_ids(factory_home)
    retry, docs = ids[ADD_RETRY.title], ids[WRITE_DOCS.title]
    assert ask(factory_home, "coordinator-routed")["proposal"] == {
        **COORDINATOR_PROPOSAL, "work_item_id": retry, "start_line": COORDINATOR_LINE.format(retry=retry, docs=docs),
    }


def test_a_go_recorded_from_a_coordinators_proposal_keeps_the_coordinators_head(factory_home):
    """The hand-off's own proposal is in the sidecar's words, so its head names the short ID. Its go sends the
    coordinator's words, whose head the sidecar never wrote, so only their IDs change."""
    seed_and_upgrade(factory_home, also=_seed_routed_go)
    ids = item_ids(factory_home)
    retry, docs = ids[ADD_RETRY.title], ids[WRITE_DOCS.title]
    assert ask(factory_home, "routed-go") == {
        "proposal": handoff(ADD_RETRY, item_id=retry, note=HANDOFF_NOTE.format(docs=docs)), "changes": [],
        "go_start_line": COORDINATOR_LINE.format(retry=retry, docs=docs), "work_item_id": retry,
    }


def _seed_quit_before_spawn(connection: sa.Connection) -> None:
    _used_go(connection, "go-quit", item=ADD_RETRY, harness="claude_code", session_id="s-quit", launch_seq=15,
             launch_data={})
    insert(connection, "factory_hosted_exits", session_id="s-quit", launch_seq=15, sequence_supplied=True,
           quitting=True, at=AT)
    _advance_stream(connection, last_seq=15)


def test_a_go_whose_process_quit_before_its_spawn_receipt_keeps_its_line(factory_home):
    """A quit can land before the spawn receipt, which leaves the launch an exit and no tab. Its process received
    the line, and a failed launch reopens no go whose process is on record, so the line is history."""
    seed_and_upgrade(factory_home, also=_seed_quit_before_spawn)
    retry = item_ids(factory_home)[ADD_RETRY.title]
    assert ask(factory_home, "go-quit") == kept_go(ADD_RETRY, item_id=retry, harness="claude_code")


def _seed_engine_ended_before_its_turn(connection: sa.Connection) -> None:
    _used_go(connection, "go-engine-ended", item=FIX_TYPO, harness="codex_engine", session_id="s-engine-ended",
             launch_seq=15, launch_data={})
    _event(connection, 16, kind="session.ended", work_item_id=FIX_TYPO.public_id, session_id="s-engine-ended",
           harness="codex_engine", data={"reason": END_AGENT_REASON})
    _advance_stream(connection, last_seq=16)


def test_a_go_whose_agent_ended_before_its_first_turn_keeps_its_line(factory_home):
    """End agent on a Codex engine agent before its first turn leaves its launch no tab, exit, cancellation or
    turn, but ends it. A failed launch reopens only an open launch's go, so the line is history."""
    seed_and_upgrade(factory_home, also=_seed_engine_ended_before_its_turn)
    typo = item_ids(factory_home)[FIX_TYPO.title]
    assert ask(factory_home, "go-engine-ended") == kept_go(FIX_TYPO, item_id=typo, harness="codex_engine")


def _seed_start_again(connection: sa.Connection) -> None:
    """A Codex tab's trust step, whose process registered, and a Start again that no process registered on yet."""
    _used_go(connection, "go-start-again", item=WRITE_DOCS, harness="codex_tab", session_id="s-again",
             launch_seq=15, launch_data={"trust_step": True})
    _hosted_tab(connection, "s-again", item=WRITE_DOCS, harness="codex_tab", launch_seq=15)
    _event(connection, 16, kind="session.launching", work_item_id=WRITE_DOCS.public_id, session_id="s-again",
           harness="codex_tab", data={"relaunch": "start_again", "trust_step": False})
    _advance_stream(connection, last_seq=16)


def test_a_codex_tabs_start_again_go_reads_its_new_ids(factory_home):
    """A Start again that no process received still owes the agent its go's line, so the next Start again sends
    it."""
    seed_and_upgrade(factory_home, also=_seed_start_again)
    docs = item_ids(factory_home)[WRITE_DOCS.title]
    assert ask(factory_home, "go-start-again") == launchable_go(WRITE_DOCS, item_id=docs, harness="codex_tab")


def _seed_resumed_since_the_trust_step(connection: sa.Connection) -> None:
    """A Codex tab's trust step, a Start again whose process received the go's line, and a Resume after it."""
    _used_go(connection, "go-resumed", item=WRITE_DOCS, harness="codex_tab", session_id="s-resumed",
             launch_seq=15, launch_data={"trust_step": True})
    for seq, relaunch in ((16, "start_again"), (17, "resume")):
        _event(connection, seq, kind="session.launching", work_item_id=WRITE_DOCS.public_id, session_id="s-resumed",
               harness="codex_tab", data={"relaunch": relaunch, "trust_step": False})
    _hosted_tab(connection, "s-resumed", item=WRITE_DOCS, harness="codex_tab", launch_seq=17)
    _advance_stream(connection, last_seq=17)


def test_a_trust_step_go_resumed_since_keeps_its_line(factory_home):
    """Start again sends the go's line only while the session's newest launch owes it, and a Resume owes none, so the
    older trust step no longer makes the line one a launch can send."""
    seed_and_upgrade(factory_home, also=_seed_resumed_since_the_trust_step)
    docs = item_ids(factory_home)[WRITE_DOCS.title]
    assert ask(factory_home, "go-resumed") == kept_go(WRITE_DOCS, item_id=docs, harness="codex_tab")


def _seed_registered_start_again(connection: sa.Connection, *, trust_step_in_place: bool) -> None:
    """A Codex tab's trust step, and a Start again whose process registered. That process ran the trust step in place
    of the go's line when ``trust_step_in_place`` says so, and received the line otherwise."""
    _used_go(connection, "go-registered", item=WRITE_DOCS, harness="codex_tab", session_id="s-registered",
             launch_seq=15, launch_data={"trust_step": True})
    _event(connection, 16, kind="session.launching", work_item_id=WRITE_DOCS.public_id, session_id="s-registered",
           harness="codex_tab", data={"relaunch": "start_again", "trust_step": False})
    _hosted_tab(connection, "s-registered", item=WRITE_DOCS, harness="codex_tab", launch_seq=16,
                trust_step=trust_step_in_place)
    _advance_stream(connection, last_seq=16)


def test_a_registered_start_again_keeps_its_line(factory_home):
    """The process that registered on the Start again received the go's line, so the launch owes none and the line
    is history."""
    seed_and_upgrade(factory_home, also=partial(_seed_registered_start_again, trust_step_in_place=False))
    docs = item_ids(factory_home)[WRITE_DOCS.title]
    assert ask(factory_home, "go-registered") == kept_go(WRITE_DOCS, item_id=docs, harness="codex_tab")


def test_a_start_again_whose_process_ran_the_trust_step_reads_its_new_ids(factory_home):
    """Desktop main ran Codex's trust step in place of the Start again's line, so the launch still owes the line and
    the next Start again sends it."""
    seed_and_upgrade(factory_home, also=partial(_seed_registered_start_again, trust_step_in_place=True))
    docs = item_ids(factory_home)[WRITE_DOCS.title]
    assert ask(factory_home, "go-registered") == launchable_go(WRITE_DOCS, item_id=docs, harness="codex_tab")
