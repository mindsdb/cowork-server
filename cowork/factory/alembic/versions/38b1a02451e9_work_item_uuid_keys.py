"""Key each work item by a random UUID version 4 in place of an integer row id and a per-owner number.

``factory_work_items.id`` becomes the text of a fresh ``uuid4`` in canonical lowercase form, one per item across
the whole store, and people read its first 8 hex characters. ``number``, ``UNIQUE(owner_user_id, number)`` and
``factory_work_item_counters`` go. Every copy of an item's ID moves with it:

- The five foreign keys to an item become text: ``work_item_id`` in ``factory_work_item_members``,
  ``factory_work_item_repositories``, ``factory_pull_requests``, ``factory_worktrees`` and
  ``factory_branch_worktrees``. SQLite can't change a column's type, so each of the six tables is built again under
  its own name, with every constraint, index, ``ON DELETE CASCADE`` and AUTOINCREMENT it had. Their other keys stay,
  so a prompt's ``member_id`` and a lease's ``worktree_id`` still name their rows.
- Each text column that held the public ``wi_<id>`` gets the UUID: ``work_item_id`` in ``factory_events``,
  ``asks``, ``factory_hosted_tabs``, ``factory_library_work_item_filters``, ``factory_agents_views``,
  ``factory_session_records``, ``library_pages``, ``library_source_requests``, ``library_tray_sends``,
  ``factory_run_rollups`` and ``factory_work_item_rollups``; ``factory_work_items.combined_into``; and the
  ``scope_id`` of an item's ``factory_measurement_slices`` row.
- So does each copy inside JSON: ``asks.proposal`` ``$.work_item_id``; ``asks.changes`` ``$[*].work_item_id`` and
  ``$[*].target_id``; a session row's ``projection`` ``$.work_item_id`` and ``$.kept_branch_owners[*].work_item_id``;
  ``factory_work_item_rollups`` ``cost_line`` ``$.work_item_id`` and ``first_estimate`` ``$.work_item_id``;
  ``factory_run_rollups.estimates`` ``$[*].work_item_id``; and ``factory_work_items.combined_from`` ``$[*]``. A cost
  line's ``key`` and ``combined_into`` are cost line keys, not item IDs, and stay.

Cost line keys. A work item with no session record keys its cost line by its ID, and a combined item's line names its
target by that key. Each item gets a new ``line_key`` column set to the key its ``wi_<id>`` gives
(``cowork.factory.cost_line_contracts.cost_line_key``), so its line keeps that key after its saved line clears, and
a line combined into it names the key its own line has.

Start lines. A line the sidecar wrote names its item twice: its head, ``<agent> on work item <number> (<kind>)``, and
``work_item_get for wi_<id>``. Where a later launch can still send a line, its head names the short ID instead and
each ``wi_<id>`` of an item in the store becomes that item's UUID, so the line reads as this build writes it. A
coordinator's proposal holds the coordinator's own words, and so does a go recorded from one; only their ``wi_<id>``
change. The lines rewritten are:

- ``proposal.start_line`` and each ``proposal.start_line_heads`` line on an open ask; on an ask answered ``start``
  whose go was never recorded, a coordinator proposal whose card's Start answered a hand-off, which reopens with that
  hand-off; and on an ask whose go can still launch.
- ``go_start_line`` of a go that can still launch. That is a go no launch used yet, which the go check sends and a
  reopen copies onto the card. It is also a go whose launch is still open with no hosted tab, hosted exit or
  cancellation recorded for it, which a failed launch reopens with that line. A Codex engine launch whose agent
  started a turn isn't one: the engine reopens a go only before the agent's workspace is ready. And it is a go whose
  session's newest launch still owes that line: a Codex tab's trust step, or a Start again whose line no process
  received. The next Start again sends it.

Orphans. A value that is exactly ``wi_`` and a decimal row id with no leading zero, but names no item in the store,
names nothing after the upgrade either. It becomes NULL where the column or field may be empty. Its row goes where
the value is required: a Library work item filter, an item's rollup and an item's measurement slice. In a JSON list
its entry goes: a work item change, a kept branch owner and a ``combined_from`` entry. A cost line that names no item
becomes NULL. A value that isn't a ``wi_<id>`` at all stays as it is, except in a saved filter: a Library work item
filter or an Agents view filter that names no item in the store, in any form, goes too, as a filter the user saves
now does.

History stays as it was written: event bodies, ``factory_work_item_prompts.text``, mail, the start line of a used go
that no launch sends again, and ``library_source_requests.fingerprint``.

The stream's epoch moves, so each cursor a window holds from before gets ``cursor_stale`` and reads a fresh snapshot
with the new IDs. It moves on every store: even with no work item, clearing an orphan can change an event's row.

The downgrade undoes each step on a populated store. Items get integer ids in ``created_at`` order, ties broken by
UUID, and numbers per owner in that same order; each owner's counter holds its last number. Every copy gets the
``wi_<id>`` back, and a line's head names the number again. A UUID that names no item stays as it is. ``line_key``
goes. The build before the rekey keys a branch's folder by a hash of its item's ``wi_<id>``, and refuses a removed
folder recorded under another key, so the downgrade deletes each removed branch worktree's records first and that
build checks the branch out into a new folder. A branch worktree still in place keeps its records, but its key comes
from the UUID, or from the item's ``wi_<id>`` before the upgrade, which the new id need not match. So once that build
removes it, that build refuses to restore it ("The branch's recorded checkout has moved"). Before the downgrade,
remove each branch folder no agent holds, so the downgrade drops its records too. An upgrade after a downgrade mints
new UUIDs.
"""

import json
import re
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal

import sqlalchemy as sa
from alembic import op

revision = "38b1a02451e9"
down_revision = "b4e7d2a91c06"
branch_labels = None
depends_on = None

#: The temporary table of every item's IDs on both sides, which the SQL steps join.
_MAP = "work_item_rekey"
#: The suffix of a table built again, until it takes its old name.
_NEW = "__rekey"
#: The characters of a UUID that people read.
_SHORT_ID_CHARS = 8

#: A public work item ID: ``wi_`` and a decimal row id with no leading zero.
_PUBLIC_ID = re.compile(r"\bwi_[1-9][0-9]{0,18}\b")
#: A work item ID from here on: a UUID version 4 in canonical lowercase form.
_UUID = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}\b")
#: The namespace ``cowork.factory.cost_line_contracts.cost_line_key`` makes a cost line's key in.
_COST_LINE_KEY_NAMESPACE = uuid.UUID("5eed379c-32a6-4fbc-8c97-d255190f3652")
#: ``_PUBLIC_ID`` as a whole SQL value. In GLOB, ``_`` is a plain character.
_SQL_PUBLIC_ID = "({column} GLOB 'wi_[1-9]*' AND substr({column}, 4) NOT GLOB '*[^0-9]*' AND length({column}) <= 22)"

#: A launcher's launch, or an adapter's record that the launch's process ended
#: (``cowork.factory.session_launches.session_boundary``).
_LATER_BOUNDARY = """EXISTS (
    SELECT 1 FROM factory_events AS b WHERE b.session_id = l.session_id AND b.seq > l.seq AND (
        (b.kind = 'session.launching' AND b.source = 'launcher')
        OR (b.kind = 'session.ended' AND (
            b.source IN ('launcher', 'hook')
            OR (b.harness = 'codex_engine' AND b.source = 'engine')
            OR (b.harness = 'anton' AND b.source = 'anton_stream')
        ))
    )
)"""

#: A turn the launch's agent started. A Codex engine launch never gets a hosted tab or a hosted exit, and an engine
#: never sends ``session.ended``, so its turn is what shows that its agent ran. The engine reopens a go only before the
#: agent's workspace is ready (``cowork.factory.engine_launch``'s ``start_failed`` and
#: ``recover_unprepared_engine_launch``), which is before any turn.
_LATER_TURN = """EXISTS (
    SELECT 1 FROM factory_events AS r WHERE r.session_id = l.session_id AND r.seq > l.seq AND r.kind = 'turn.started'
)"""

#: The goes a launch can still send the start line of. ``cowork.factory.launches.fail_launch`` reopens a used go
#: whose launch is open with no tab, exit or cancellation recorded, and with no turn for a Codex engine launch.
#: ``cowork.factory.relaunch``'s Start again sends the go of a session whose newest launch is a Codex tab launch that
#: still owes its start line (``cowork.factory.session_launches.owes_start_line``): one that opened the trust step, or
#: a Start again that no process registered on or whose process ran the trust step in its place. A process registers
#: by moving the session's hosted-tab row onto the launch, and the row's ``trust_step`` says whether it ran the trust
#: step, so only a row on the launch with ``trust_step`` false received the line.
_LAUNCHABLE_GOES = f"""
SELECT a.ask_id FROM asks AS a WHERE a.go_start_line IS NOT NULL AND (
    a.go_used_at IS NULL
    OR (
        a.state = 'answered' AND a.decision = 'start' AND a.launch_session_id IS NOT NULL
        AND NOT EXISTS (SELECT 1 FROM factory_hosted_tabs AS t WHERE t.tab_id = a.launch_session_id)
        AND NOT EXISTS (SELECT 1 FROM factory_hosted_exits AS x WHERE x.session_id = a.launch_session_id)
        AND NOT EXISTS (SELECT 1 FROM factory_launch_cancellations AS c WHERE c.session_id = a.launch_session_id)
        AND EXISTS (
            SELECT 1 FROM factory_events AS l
            WHERE l.session_id = a.launch_session_id AND l.kind = 'session.launching' AND l.source = 'launcher'
              AND l.harness IN ('claude_code', 'codex_tab', 'codex_engine') AND NOT {_LATER_BOUNDARY}
              AND NOT (l.harness = 'codex_engine' AND {_LATER_TURN})
        )
    )
    OR EXISTS (
        SELECT 1 FROM factory_events AS l
        WHERE l.session_id = a.launch_session_id AND l.kind = 'session.launching' AND l.source = 'launcher'
          AND l.harness = 'codex_tab'
          AND (json_extract(l.data, '$.trust_step') = 1 OR (
              json_extract(l.data, '$.relaunch') = 'start_again' AND NOT EXISTS (
                  SELECT 1 FROM factory_hosted_tabs AS t
                  WHERE t.tab_id = l.session_id AND t.launch_seq = l.seq AND NOT t.trust_step
              )
          ))
          AND l.seq = (
              SELECT max(n.seq) FROM factory_events AS n
              WHERE n.session_id = l.session_id AND n.kind = 'session.launching' AND n.source = 'launcher'
          )
    )
)
"""


@dataclass(frozen=True)
class _Item:
    """One work item's IDs on both sides of the rekey."""

    row_id: int
    number: int
    uuid: str

    @property
    def public_id(self) -> str:
        return f"wi_{self.row_id}"

    @property
    def short_id(self) -> str:
        return self.uuid[:_SHORT_ID_CHARS]


def _cost_line_key(record_id: str) -> str:
    """``cowork.factory.cost_line_contracts.cost_line_key`` as it is at this revision: a cost line's key for a session
    id or a work item ID."""
    return str(uuid.uuid5(_COST_LINE_KEY_NAMESPACE, record_id))


@dataclass(frozen=True)
class _Rekey:
    """Which way the IDs move, with every item in the store by the ID its copies hold now."""

    upgrade: bool
    items: dict[str, _Item]

    @property
    def held(self) -> str:
        """The map column that holds the ID every text copy holds now."""
        return "public_id" if self.upgrade else "uuid"

    @property
    def gets(self) -> str:
        """The map column that holds the ID every text copy gets."""
        return "uuid" if self.upgrade else "public_id"

    @property
    def key_held(self) -> str:
        """The map column that holds the six tables' keys now; before the upgrade they hold the bare row id."""
        return "row_id" if self.upgrade else "uuid"

    @property
    def key_gets(self) -> str:
        return "uuid" if self.upgrade else "row_id"

    @property
    def key_type(self) -> sa.types.TypeEngine:
        return sa.String() if self.upgrade else sa.Integer()

    def item(self, value: Any) -> _Item | None:
        """The item ``value`` names, in the form the store holds now."""
        return self.items.get(value) if isinstance(value, str) else None

    def new_id(self, value: Any) -> str | None:
        """The ID ``value`` becomes, or None when it names no item."""
        item = self.item(value)
        if item is None:
            return None
        return item.uuid if self.upgrade else item.public_id

    def orphan(self, value: Any) -> bool:
        """Whether ``value`` is a public ID that names no item. Only the upgrade drops these."""
        return (self.upgrade and isinstance(value, str) and value not in self.items
                and _PUBLIC_ID.fullmatch(value) is not None)

    def mapped(self, value: Any) -> Any:
        """The new copy of ``value``: its item's other ID, None for an orphan, and any other value as it is."""
        new = self.new_id(value)
        if new is not None:
            return new
        return None if self.orphan(value) else value

    def line(self, text: str, *, item: _Item | None, sidecar: bool) -> str:
        """``text`` naming every item by its new ID. A line in the sidecar's own words also gets ``item``'s head."""
        if sidecar and item is not None:
            old, new = (item.number, item.short_id) if self.upgrade else (item.short_id, item.number)
            text = text.replace(f"on work item {old} (", f"on work item {new} (", 1)
        token = _PUBLIC_ID if self.upgrade else _UUID
        return token.sub(lambda match: self.new_id(match.group()) or match.group(), text)


def _rekey(*, items: list[_Item], upgrade: bool) -> _Rekey:
    return _Rekey(upgrade=upgrade, items={(item.public_id if upgrade else item.uuid): item for item in items})


def _items_to_upgrade(connection: sa.Connection) -> list[_Item]:
    """Each item with a fresh UUID."""
    rows = connection.exec_driver_sql("SELECT id, number FROM factory_work_items ORDER BY id").all()
    return [_Item(row_id=row_id, number=number, uuid=str(uuid.uuid4())) for row_id, number in rows]


def _items_to_downgrade(connection: sa.Connection) -> list[_Item]:
    """Each item with a row id in creation order, and a number in that order among its owner's items."""
    rows = connection.exec_driver_sql(
        "SELECT id, owner_user_id FROM factory_work_items ORDER BY created_at, id"
    ).all()
    numbers: dict[str, int] = {}
    items = []
    for row_id, (item_id, owner) in enumerate(rows, start=1):
        numbers[owner] = numbers.get(owner, 0) + 1
        items.append(_Item(row_id=row_id, number=numbers[owner], uuid=item_id))
    return items


def _create_map(connection: sa.Connection, *, rekey: _Rekey) -> None:
    connection.exec_driver_sql(
        f"CREATE TEMP TABLE {_MAP} (row_id INTEGER PRIMARY KEY, public_id TEXT NOT NULL UNIQUE, "
        "uuid TEXT NOT NULL UNIQUE, number INTEGER NOT NULL, line_key TEXT NOT NULL)"
    )
    rows = [
        (item.row_id, item.public_id, item.uuid, item.number, _cost_line_key(item.public_id))
        for item in rekey.items.values()
    ]
    if rows:
        connection.exec_driver_sql(
            f"INSERT INTO {_MAP} (row_id, public_id, uuid, number, line_key) VALUES (?, ?, ?, ?, ?)", rows,
        )


# --- The six tables keyed by a work item ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Rebuilt:
    """One table built again with its work item key in the new type."""

    name: str
    #: The column that names the work item.
    key: str
    #: The table's columns and constraints, given the key's type and whether items keep a number.
    elements: Callable[[sa.types.TypeEngine, bool], list[sa.schema.SchemaItem]]
    #: Whether the table is AUTOINCREMENT: always, or only while items keep a number.
    autoincrement: Literal["always", "numbered"] | None = None
    indexes: tuple[tuple[str, list[Any]], ...] = ()

    def autoincrements(self, *, numbered: bool) -> bool:
        return self.autoincrement == "always" or (self.autoincrement == "numbered" and numbered)


def _item_key(key_type: sa.types.TypeEngine, **options: Any) -> sa.Column:
    return sa.Column("work_item_id", key_type, sa.ForeignKey("factory_work_items.id", ondelete="CASCADE"), **options)


def _work_items(key_type: sa.types.TypeEngine, numbered: bool) -> list[sa.schema.SchemaItem]:
    number = [sa.Column("number", sa.Integer(), nullable=False), sa.UniqueConstraint("owner_user_id", "number")]
    # Only items keyed by a UUID keep the cost line key of their old ID.
    line_key = [sa.Column("line_key", sa.String())]
    return [
        sa.Column("id", key_type, primary_key=True),
        *(number if numbered else []),
        sa.Column("owner_user_id", sa.String(), nullable=False),
        sa.Column("project_id", sa.String(), nullable=False),
        sa.Column("title", sa.String(), nullable=False),
        sa.Column("item_type", sa.String(), nullable=False),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("flow_step", sa.String()),
        sa.Column("agent_step", sa.String()),
        sa.Column("work_kind", sa.String()),
        sa.Column("mode", sa.String(), nullable=False),
        sa.Column("priority", sa.Integer(), nullable=False),
        sa.Column("due", sa.Date()),
        sa.Column("branch", sa.String()),
        sa.Column("notes_page_id", sa.String()),
        sa.Column("parts_requested", sa.Integer()),
        sa.Column("combined_into", sa.String()),
        sa.Column("closed_reason", sa.String()),
        sa.Column("snoozed_until", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("sources", sa.JSON(), nullable=False),
        sa.Column("origin", sa.JSON()),
        sa.Column("parts", sa.JSON(), nullable=False),
        sa.Column("prs", sa.JSON(), nullable=False),
        sa.Column("combined_from", sa.JSON(), nullable=False),
        sa.Column("work_kind_fixed", sa.Boolean(), nullable=False),
        sa.Column("first_session_id", sa.String()),
        sa.Column("first_launch_id", sa.String()),
        *([] if numbered else line_key),
    ]


def _members(key_type: sa.types.TypeEngine, numbered: bool) -> list[sa.schema.SchemaItem]:
    return [
        sa.Column("id", sa.Integer(), primary_key=True),
        _item_key(key_type, nullable=False),
        sa.Column("session_id", sa.String(), unique=True, nullable=False),
    ]


def _repositories(key_type: sa.types.TypeEngine, numbered: bool) -> list[sa.schema.SchemaItem]:
    return [
        _item_key(key_type, primary_key=True),
        sa.Column("position", sa.Integer(), primary_key=True),
        sa.Column("resource_id", sa.String(), nullable=False),
        sa.Column("repo", sa.String(), nullable=False),
        sa.Column("base_branch", sa.String(), nullable=False),
        sa.Column("branch_created_at", sa.DateTime(timezone=True)),
        sa.UniqueConstraint("work_item_id", "resource_id"),
    ]


def _pull_requests(key_type: sa.types.TypeEngine, numbered: bool) -> list[sa.schema.SchemaItem]:
    return [
        sa.Column("owner_user_id", sa.String(), primary_key=True),
        sa.Column("origin", sa.String(), primary_key=True),
        sa.Column("repo", sa.String(collation="NOCASE"), primary_key=True),
        sa.Column("number", sa.Integer(), primary_key=True),
        _item_key(key_type, nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        sa.Column("state", sa.String(), nullable=False),
        sa.Column("superseded_by", sa.JSON()),
        sa.Column("opened_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("merged_at", sa.DateTime(timezone=True)),
        sa.Column("closed_at", sa.DateTime(timezone=True)),
        sa.Column("head_sha", sa.String(), nullable=False),
        sa.Column("ci", sa.String()),
        sa.Column("ci_updated_at", sa.DateTime(timezone=True)),
        sa.Column("failing_checks", sa.JSON(), nullable=False),
    ]


def _worktrees(key_type: sa.types.TypeEngine, numbered: bool) -> list[sa.schema.SchemaItem]:
    return [
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("public_id", sa.String(), unique=True),
        sa.Column("owner_user_id", sa.String(), nullable=False),
        sa.Column("session_id", sa.String(), nullable=False),
        _item_key(key_type, nullable=True),
        sa.Column("project_id", sa.String()),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("resource_id", sa.String()),
        sa.Column("source_path", sa.String()),
        sa.Column("path", sa.String(), nullable=False),
        sa.Column("root_path", sa.String()),
        sa.Column("commit", sa.String()),
        sa.Column("base_branch", sa.String()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("removed_at", sa.DateTime(timezone=True)),
        sa.Column("prepared_at", sa.DateTime(timezone=True)),
        sa.Column("setup", sa.Text()),
        sa.UniqueConstraint("session_id", "position"),
        sa.CheckConstraint("(work_item_id IS NULL) <> (project_id IS NULL)", name="ck_factory_worktrees_owner"),
    ]


def _branch_worktrees(key_type: sa.types.TypeEngine, numbered: bool) -> list[sa.schema.SchemaItem]:
    return [
        sa.Column(
            "worktree_id", sa.Integer(), sa.ForeignKey("factory_worktrees.id", ondelete="CASCADE"), primary_key=True,
        ),
        _item_key(key_type, nullable=False),
        sa.Column("resource_id", sa.String(), nullable=False),
        sa.Column("branch", sa.String(), nullable=False),
        sa.Column("holder_session_id", sa.String()),
        sa.UniqueConstraint("work_item_id", "resource_id", "branch"),
    ]


#: Parents first. Each child keeps the integer keys its own children name.
_REBUILT = (
    _Rebuilt(
        "factory_work_items", "id", _work_items, autoincrement="numbered",
        indexes=(("ix_factory_work_items_project_id", ["project_id"]),),
    ),
    _Rebuilt(
        "factory_work_item_members", "work_item_id", _members,
        indexes=(("ix_factory_work_item_members_work_item_id", ["work_item_id"]),),
    ),
    _Rebuilt(
        "factory_work_item_repositories", "work_item_id", _repositories,
        indexes=(("ix_factory_work_item_repositories_repo", [sa.text("repo COLLATE NOCASE")]),),
    ),
    _Rebuilt(
        "factory_pull_requests", "work_item_id", _pull_requests,
        indexes=(("ix_factory_pull_requests_item", ["work_item_id"]),),
    ),
    _Rebuilt(
        "factory_worktrees", "work_item_id", _worktrees, autoincrement="always",
        indexes=(("ix_factory_worktrees_work_item_id", ["work_item_id"]),),
    ),
    _Rebuilt("factory_branch_worktrees", "work_item_id", _branch_worktrees),
)


def _quoted(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _copy_rows(connection: sa.Connection, *, rebuilt: _Rebuilt, table: sa.Table, rekey: _Rekey) -> None:
    """Copy every row into ``table`` with its work item key from the map. A key that names no item is NULL, which
    each table refuses, so a broken row stops the revision rather than going."""
    lookup = f"(SELECT {{column}} FROM {_MAP} WHERE {rekey.key_held} = t.{_quoted(rebuilt.key)})"
    taken = {rebuilt.key: lookup.format(column=rekey.key_gets)}
    if rebuilt.name == "factory_work_items" and rekey.upgrade:
        # The upgrade gives each item the cost line key of its old ID.
        taken["line_key"] = lookup.format(column="line_key")
    if rebuilt.name == "factory_work_items" and not rekey.upgrade:
        # The downgrade gives each item its number back.
        taken["number"] = lookup.format(column="number")
    names = [column.name for column in table.columns]
    connection.exec_driver_sql(
        f"INSERT INTO {_quoted(table.name)} ({', '.join(_quoted(name) for name in names)}) "
        f"SELECT {', '.join(taken.get(name, 't.' + _quoted(name)) for name in names)} "
        f"FROM {_quoted(rebuilt.name)} AS t"
    )


def _sequence(connection: sa.Connection, *, name: str) -> int:
    """``name``'s AUTOINCREMENT mark: no new row takes an id at or below it."""
    return connection.exec_driver_sql(
        "SELECT coalesce(max(seq), 0) FROM sqlite_sequence WHERE name = ?", (name,),
    ).scalar_one()


def _keep_sequence(connection: sa.Connection, *, name: str, at_least: int) -> None:
    """Keep ``name``'s mark from before it was built again: the copy of its rows set it to their largest id alone,
    and an id freed by a deleted row must stay unused."""
    seq = max(_sequence(connection, name=name), at_least)
    connection.exec_driver_sql("DELETE FROM sqlite_sequence WHERE name = ?", (name,))
    if seq:
        connection.exec_driver_sql("INSERT INTO sqlite_sequence (name, seq) VALUES (?, ?)", (name, seq))


def _rebuild_tables(connection: sa.Connection, *, rekey: _Rekey) -> None:
    """Build the six tables again with the new key type. Each new table is made beside the old one and takes its
    name once the old one is dropped: renaming the old one aside instead would make SQLite point every child's
    foreign key at the old name. Index names are global, so the indexes are made last."""
    numbered = not rekey.upgrade
    # Items get new ids in either direction, so only a table AUTOINCREMENT on both sides keeps its mark.
    sequences = {
        rebuilt.name: _sequence(connection, name=rebuilt.name)
        for rebuilt in _REBUILT if rebuilt.autoincrement == "always"
    }
    for rebuilt in _REBUILT:
        table = op.create_table(
            rebuilt.name + _NEW, *rebuilt.elements(rekey.key_type, numbered),
            sqlite_autoincrement=rebuilt.autoincrements(numbered=numbered),
        )
        _copy_rows(connection, rebuilt=rebuilt, table=table, rekey=rekey)
    for rebuilt in _REBUILT:
        op.drop_table(rebuilt.name)
    for rebuilt in _REBUILT:
        op.rename_table(rebuilt.name + _NEW, rebuilt.name)
        for index, columns in rebuilt.indexes:
            op.create_index(index, rebuilt.name, columns)
    for name, seq in sequences.items():
        _keep_sequence(connection, name=name, at_least=seq)


def _drop_removed_branch_worktrees(connection: sa.Connection) -> None:
    """Delete each removed branch worktree's lease, branch and folder rows. The build before the rekey keys a branch's
    folder by a hash of its item's ``wi_<id>`` and refuses a removed folder recorded under another key, and the
    downgrade numbers the items again. With no record, that build checks the branch out into a new folder. Foreign
    keys are off while a revision runs, so no delete cascades and each table is named."""
    removed = connection.exec_driver_sql(
        "SELECT b.worktree_id FROM factory_branch_worktrees AS b "
        "JOIN factory_worktrees AS w ON w.id = b.worktree_id WHERE w.removed_at IS NOT NULL"
    ).all()
    if not removed:
        return
    ids = [(worktree_id,) for (worktree_id,) in removed]
    for table, key in (("factory_branch_leases", "worktree_id"), ("factory_branch_worktrees", "worktree_id"),
                       ("factory_worktrees", "id")):
        connection.exec_driver_sql(f"DELETE FROM {table} WHERE {key} = ?", ids)


def _restore_counters(connection: sa.Connection) -> None:
    op.create_table(
        "factory_work_item_counters",
        sa.Column("owner_user_id", sa.String(), primary_key=True),
        sa.Column("last_number", sa.Integer(), nullable=False),
    )
    connection.exec_driver_sql(
        "INSERT INTO factory_work_item_counters (owner_user_id, last_number) "
        "SELECT owner_user_id, max(number) FROM factory_work_items GROUP BY owner_user_id"
    )


# --- Text columns ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _TextCopy:
    """A text column that holds a work item's ID."""

    table: str
    column: str
    #: What the upgrade does with an orphan: empty the column, or delete the row where the value is required.
    orphan: Literal["null", "delete"] = "null"
    #: The rows whose value is an item's ID, when not every row's is.
    where: str = "1"
    #: Whether any value that names no item is an orphan, not only a ``wi_<id>``: a saved filter on nothing.
    filter: bool = False


_TEXT_COPIES = (
    _TextCopy("factory_events", "work_item_id"),
    _TextCopy("asks", "work_item_id"),
    _TextCopy("factory_hosted_tabs", "work_item_id"),
    _TextCopy("factory_library_work_item_filters", "work_item_id", orphan="delete", filter=True),
    _TextCopy("factory_agents_views", "work_item_id", filter=True),
    _TextCopy("factory_session_records", "work_item_id"),
    _TextCopy("library_pages", "work_item_id"),
    _TextCopy("library_source_requests", "work_item_id"),
    _TextCopy("library_tray_sends", "work_item_id"),
    _TextCopy("factory_run_rollups", "work_item_id"),
    _TextCopy("factory_work_item_rollups", "work_item_id", orphan="delete"),
    _TextCopy("factory_work_items", "combined_into"),
    _TextCopy("factory_measurement_slices", "scope_id", orphan="delete", where="scope = 'item'"),
)


def _rewrite_text(connection: sa.Connection, *, copy: _TextCopy, rekey: _Rekey) -> None:
    # A lookup per row: an UPDATE ... FROM can scan the map once for each row of an unindexed column.
    column = f"{copy.table}.{copy.column}"
    connection.exec_driver_sql(
        f"UPDATE {copy.table} SET {copy.column} = (SELECT {rekey.gets} FROM {_MAP} WHERE {rekey.held} = {column}) "
        f"WHERE {copy.column} IN (SELECT {rekey.held} FROM {_MAP}) AND ({copy.where})"
    )


def _drop_orphans(connection: sa.Connection, *, copy: _TextCopy) -> None:
    """Run after ``_rewrite_text``, so each public ID still in the column names no item."""
    if copy.filter:
        orphan = f"{copy.column} IS NOT NULL AND {copy.column} NOT IN (SELECT uuid FROM {_MAP})"
    else:
        orphan = _SQL_PUBLIC_ID.format(column=copy.column)
    if copy.orphan == "delete":
        connection.exec_driver_sql(f"DELETE FROM {copy.table} WHERE {orphan} AND ({copy.where})")
    else:
        connection.exec_driver_sql(f"UPDATE {copy.table} SET {copy.column} = NULL WHERE {orphan} AND ({copy.where})")


# --- JSON copies ----------------------------------------------------------------------------------------------------


def _with_mapped(value: Any, name: str, *, rekey: _Rekey) -> Any:
    """``value`` with its field ``name`` mapped, when ``value`` is an object that has one."""
    if not isinstance(value, dict) or name not in value:
        return value
    return {**value, name: rekey.mapped(value[name])}


def _names_an_orphan(value: Any, *, rekey: _Rekey) -> bool:
    return isinstance(value, dict) and rekey.orphan(value.get("work_item_id"))


def _rekeyed_projection(projection: Any, *, rekey: _Rekey) -> Any:
    projection = _with_mapped(projection, "work_item_id", rekey=rekey)
    owners = projection.get("kept_branch_owners") if isinstance(projection, dict) else None
    if not isinstance(owners, list):
        return projection
    kept = [_with_mapped(owner, "work_item_id", rekey=rekey) for owner in owners
            if not _names_an_orphan(owner, rekey=rekey)]
    return {**projection, "kept_branch_owners": kept}


def _rekeyed_cost_line(line: Any, *, rekey: _Rekey) -> Any:
    if _names_an_orphan(line, rekey=rekey):
        return None
    return _with_mapped(line, "work_item_id", rekey=rekey)


def _rekeyed_first_estimate(estimate: Any, *, rekey: _Rekey) -> Any:
    return _with_mapped(estimate, "work_item_id", rekey=rekey)


def _rekeyed_estimates(estimates: Any, *, rekey: _Rekey) -> Any:
    if not isinstance(estimates, list):
        return estimates
    return [_with_mapped(estimate, "work_item_id", rekey=rekey) for estimate in estimates]


def _rekeyed_combined_from(item_ids: Any, *, rekey: _Rekey) -> Any:
    if not isinstance(item_ids, list):
        return item_ids
    return [rekey.mapped(item_id) for item_id in item_ids if not rekey.orphan(item_id)]


@dataclass(frozen=True)
class _JsonCopy:
    """A JSON column whose value holds work item IDs."""

    table: str
    #: The table's primary key, a single column.
    key: str
    column: str
    rewrite: Callable[..., Any]


_JSON_COPIES = (
    _JsonCopy("factory_session_rows", "session_id", "projection", _rekeyed_projection),
    _JsonCopy("factory_work_item_rollups", "work_item_id", "cost_line", _rekeyed_cost_line),
    _JsonCopy("factory_work_item_rollups", "work_item_id", "first_estimate", _rekeyed_first_estimate),
    _JsonCopy("factory_run_rollups", "session_id", "estimates", _rekeyed_estimates),
    _JsonCopy("factory_work_items", "id", "combined_from", _rekeyed_combined_from),
)


def _stored(value: Any) -> str | None:
    """``value`` as its JSON column stores it; None is SQL NULL."""
    return None if value is None else json.dumps(value)


def _rewrite_json(connection: sa.Connection, *, copy: _JsonCopy, rekey: _Rekey) -> None:
    rows = connection.exec_driver_sql(
        f"SELECT {copy.key}, {copy.column} FROM {copy.table} WHERE {copy.column} IS NOT NULL"
    ).all()
    for key, stored in rows:
        value = json.loads(stored)
        rewritten = copy.rewrite(value, rekey=rekey)
        if rewritten != value:
            connection.exec_driver_sql(
                f"UPDATE {copy.table} SET {copy.column} = ? WHERE {copy.key} = ?", (_stored(rewritten), key),
            )


# --- Asks -----------------------------------------------------------------------------------------------------------


def _by_coordinator(proposal: Any) -> bool:
    """Whether a coordinator wrote ``proposal``'s line in its own words."""
    return isinstance(proposal, dict) and proposal.get("proposed_by_session_id") is not None


def _rekeyed_proposal(proposal: Any, *, rekey: _Rekey, item: _Item | None, sendable: bool) -> Any:
    proposal = _with_mapped(proposal, "work_item_id", rekey=rekey)
    if not sendable or not isinstance(proposal, dict):
        return proposal
    sidecar = not _by_coordinator(proposal)
    if isinstance(proposal.get("start_line"), str):
        proposal = {**proposal, "start_line": rekey.line(proposal["start_line"], item=item, sidecar=sidecar)}
    heads = proposal.get("start_line_heads")
    if isinstance(heads, dict):
        proposal = {**proposal, "start_line_heads": {
            harness: rekey.line(line, item=item, sidecar=sidecar) if isinstance(line, str) else line
            for harness, line in heads.items()
        }}
    return proposal


def _rekeyed_changes(changes: Any, *, rekey: _Rekey) -> Any:
    if not isinstance(changes, list):
        return changes
    return [
        _with_mapped(_with_mapped(change, "work_item_id", rekey=rekey), "target_id", rekey=rekey)
        for change in changes if not _names_an_orphan(change, rekey=rekey)
    ]


@dataclass(frozen=True)
class _AskRow:
    """The columns of an ask that hold or choose its copies of an item's ID."""

    ask_id: str
    work_item_id: str | None
    state: str
    decision: str | None
    go_recorded_at: str | None
    go_proposal_ask_id: str | None
    proposal: Any
    changes: Any
    go_start_line: str | None

    def sendable(self, *, launchable: set[str]) -> bool:
        """Whether a launch can still send the proposal's line: the card is open, or a reopen shows it again."""
        if self.state == "open" or self.ask_id in launchable:
            return True
        # A coordinator proposal whose card's Start answered a hand-off reopens with that hand-off's go.
        return self.state == "answered" and self.decision == "start" and self.go_recorded_at is None


_ASK_COLUMNS = (
    "ask_id, work_item_id, state, decision, go_recorded_at, go_proposal_ask_id, proposal, changes, go_start_line"
)


def _loaded(stored: str | None) -> Any:
    return None if stored is None else json.loads(stored)


def _rewrite_asks(connection: sa.Connection, *, rekey: _Rekey) -> None:
    """Each ask's proposal, changes and go start line. Runs before ``asks.work_item_id`` changes, so a line's head
    is found from the ask's own item."""
    launchable = set(connection.exec_driver_sql(_LAUNCHABLE_GOES).scalars())
    for row in connection.exec_driver_sql(f"SELECT {_ASK_COLUMNS} FROM asks").all():
        ask = _AskRow(**{**row._asdict(), "proposal": _loaded(row.proposal), "changes": _loaded(row.changes)})
        item = rekey.item(ask.work_item_id) or (
            rekey.item(ask.proposal.get("work_item_id")) if isinstance(ask.proposal, dict) else None
        )
        changed: dict[str, Any] = {}
        proposal = _rekeyed_proposal(ask.proposal, rekey=rekey, item=item, sendable=ask.sendable(launchable=launchable))
        if proposal != ask.proposal:
            changed["proposal"] = _stored(proposal)
        changes = _rekeyed_changes(ask.changes, rekey=rekey)
        if changes != ask.changes:
            changed["changes"] = _stored(changes)
        if ask.go_start_line is not None and ask.ask_id in launchable:
            sidecar = ask.go_proposal_ask_id is None and not _by_coordinator(ask.proposal)
            go_start_line = rekey.line(ask.go_start_line, item=item, sidecar=sidecar)
            if go_start_line != ask.go_start_line:
                changed["go_start_line"] = go_start_line
        if changed:
            assignments = ", ".join(f"{column} = ?" for column in changed)
            connection.exec_driver_sql(
                f"UPDATE asks SET {assignments} WHERE ask_id = ?", (*changed.values(), ask.ask_id),
            )


# --- The stream -----------------------------------------------------------------------------------------------------


def _move_stream_epoch(connection: sa.Connection) -> None:
    """A new epoch, as ``cowork.factory.epoch.next_epoch`` picks one, so no window resumes on the old IDs."""
    connection.execute(
        sa.text("UPDATE factory_stream SET epoch = max(epoch + 1, :now_ms), epoch_set_at = :at WHERE id = 1")
        .bindparams(sa.bindparam("at", type_=sa.DateTime(timezone=True))),
        {"now_ms": time.time_ns() // 1_000_000, "at": datetime.now(UTC)},
    )


def _rekey_store(connection: sa.Connection, *, rekey: _Rekey) -> None:
    _create_map(connection, rekey=rekey)
    _rewrite_asks(connection, rekey=rekey)
    for json_copy in _JSON_COPIES:
        _rewrite_json(connection, copy=json_copy, rekey=rekey)
    _rebuild_tables(connection, rekey=rekey)
    if rekey.upgrade:
        op.drop_table("factory_work_item_counters")
    else:
        _restore_counters(connection)
    for text_copy in _TEXT_COPIES:
        _rewrite_text(connection, copy=text_copy, rekey=rekey)
        if rekey.upgrade:
            _drop_orphans(connection, copy=text_copy)
    _move_stream_epoch(connection)
    connection.exec_driver_sql(f"DROP TABLE {_MAP}")


def upgrade() -> None:
    connection = op.get_bind()
    _rekey_store(connection, rekey=_rekey(items=_items_to_upgrade(connection), upgrade=True))


def downgrade() -> None:
    connection = op.get_bind()
    _drop_removed_branch_worktrees(connection)
    _rekey_store(connection, rekey=_rekey(items=_items_to_downgrade(connection), upgrade=False))
