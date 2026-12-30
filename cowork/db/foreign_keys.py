"""Foreign keys: the rows a SQLite database holds that break one, their repair,
and the IntegrityError a write gets when its parent row is gone.

The check and the repair read the schema from SQLite itself (``PRAGMA
foreign_key_check``, ``foreign_key_list`` and ``table_info``), never from the
app's models, so a migration that calls them still does what it did when it
was written, however the models change later.
"""

import logging
import sqlite3
from collections import Counter, defaultdict
from dataclasses import dataclass
from enum import StrEnum

import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError

logger = logging.getLogger(__name__)

# PostgreSQL's SQLSTATE for foreign_key_violation.
_POSTGRES_FOREIGN_KEY_VIOLATION = "23503"

# A delete can orphan the deleted row's own children, which the next round
# finds. This schema's deepest chain (a project, its conversations, their
# messages, their events) needs three rounds; the bound only stops a repair
# that never settles.
MAX_REPAIR_ROUNDS = 32


class OnDelete(StrEnum):
    """A foreign key's ON DELETE action, as ``PRAGMA foreign_key_list`` names it."""

    NO_ACTION = "NO ACTION"
    RESTRICT = "RESTRICT"
    SET_NULL = "SET NULL"
    SET_DEFAULT = "SET DEFAULT"
    CASCADE = "CASCADE"


@dataclass(frozen=True, kw_only=True)
class ForeignKeyViolation:
    """A row whose foreign key names a parent row that does not exist."""

    table: str
    # None for a WITHOUT ROWID table, which SQLite reports with no rowid.
    rowid: int | None
    parent_table: str
    # The child's columns that make up the key, in the key's order.
    columns: tuple[str, ...]
    on_delete: OnDelete
    # Whether every one of those columns may hold NULL. A primary key column
    # counts as NOT NULL: it is the row's identity, not a link to clear.
    nullable: bool

    @property
    def deletes_the_row(self) -> bool:
        """The repair's policy: a row whose key cascades, or can't be NULL,
        goes with its missing parent; any other row keeps its place and loses
        the dangling link."""
        return self.on_delete is OnDelete.CASCADE or not self.nullable


@dataclass(frozen=True, kw_only=True)
class TableRepair:
    """What the repair changed in one table."""

    table: str
    deleted_rows: int
    nulled_rows: int


@dataclass(frozen=True, kw_only=True)
class OrphanRepair:
    """The tables the repair changed, by name. Empty when it found nothing."""

    tables: tuple[TableRepair, ...]


class OrphanRepairError(RuntimeError):
    """The repair could not finish: a violation it can't address, or one that
    is still there after MAX_REPAIR_ROUNDS rounds."""


@dataclass(frozen=True, kw_only=True)
class _ForeignKey:
    parent_table: str
    columns: tuple[str, ...]
    on_delete: OnDelete


@dataclass(frozen=True, kw_only=True)
class _Column:
    not_null: bool
    in_primary_key: bool


def refused_by_foreign_key(error: IntegrityError) -> bool:
    """Whether *error* is the database refusing a write because a foreign key
    names a row that does not exist: SQLite's SQLITE_CONSTRAINT_FOREIGNKEY
    ("FOREIGN KEY constraint failed") or PostgreSQL's foreign_key_violation
    (SQLSTATE 23503). A unique, NOT NULL or CHECK refusal is not one."""
    driver_error = error.orig
    if isinstance(driver_error, sqlite3.Error):
        return driver_error.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_FOREIGNKEY
    # psycopg 3 names it sqlstate, psycopg2 pgcode.
    sqlstate = getattr(driver_error, "sqlstate", None) or getattr(driver_error, "pgcode", None)
    return sqlstate == _POSTGRES_FOREIGN_KEY_VIOLATION


def foreign_key_violations(connection: sa.Connection) -> tuple[ForeignKeyViolation, ...]:
    """Every row of the SQLite database behind *connection* whose foreign key
    names a missing parent row. SQLite checks this whether or not the
    connection enforces foreign keys."""
    found = connection.exec_driver_sql("PRAGMA foreign_key_check").fetchall()
    keys: dict[str, dict[int, _ForeignKey]] = {}
    columns: dict[str, dict[str, _Column]] = {}
    violations = []
    for table, rowid, _parent, key_id in found:
        if table not in keys:
            keys[table] = _foreign_keys(connection, table=table)
            columns[table] = _columns(connection, table=table)
        key = keys[table][key_id]
        violations.append(
            ForeignKeyViolation(
                table=table,
                rowid=rowid,
                parent_table=key.parent_table,
                columns=key.columns,
                on_delete=key.on_delete,
                nullable=all(
                    not columns[table][name].not_null and not columns[table][name].in_primary_key
                    for name in key.columns
                ),
            )
        )
    return tuple(violations)


def repair_orphans(connection: sa.Connection) -> OrphanRepair:
    """Repair every row of the SQLite database behind *connection* whose
    foreign key names a missing parent, until none is left.

    A row whose key is ON DELETE CASCADE or NOT NULL is deleted; any other has
    the key's columns set to NULL (ForeignKeyViolation.deletes_the_row). The
    connection must run with foreign keys off, as a migration does, so a
    delete cascades nowhere: a deleted row's own children are found by the
    next round's check, and the rounds go on until the check finds nothing.

    Runs in the caller's transaction and never commits. Logs one warning per
    table it changed, with counts only, never a row's contents; a database
    with nothing to repair changes no row and logs nothing. Raises
    OrphanRepairError, after changing rows the caller's rollback then undoes,
    when a violation sits in a WITHOUT ROWID table or the check still finds
    one after MAX_REPAIR_ROUNDS rounds.
    """
    deleted: Counter[str] = Counter()
    nulled: Counter[str] = Counter()
    rounds = 0
    while violations := foreign_key_violations(connection):
        if rounds == MAX_REPAIR_ROUNDS:
            raise OrphanRepairError(
                f"rows whose foreign key names a missing parent remain after {MAX_REPAIR_ROUNDS} rounds of repair"
            )
        rounds += 1
        _repair_one_round(connection, violations=violations, deleted=deleted, nulled=nulled)
    tables = tuple(
        TableRepair(table=table, deleted_rows=deleted[table], nulled_rows=nulled[table])
        for table in sorted(deleted.keys() | nulled.keys())
    )
    for repaired in tables:
        logger.warning(
            "Repaired rows whose foreign key named a missing parent",
            extra={
                "event": "orphan_rows_repaired",
                "table": repaired.table,
                "deleted_rows": repaired.deleted_rows,
                "nulled_rows": repaired.nulled_rows,
            },
        )
    return OrphanRepair(tables=tables)


def _repair_one_round(
    connection: sa.Connection,
    *,
    violations: tuple[ForeignKeyViolation, ...],
    deleted: Counter[str],
    nulled: Counter[str],
) -> None:
    """Delete or null the rows *violations* name, adding what changed to
    *deleted* and *nulled*. A row that one key deletes is not also nulled for
    another."""
    by_table: defaultdict[str, list[ForeignKeyViolation]] = defaultdict(list)
    for violation in violations:
        by_table[violation.table].append(violation)
    quote = connection.dialect.identifier_preparer.quote_identifier
    for table, found in by_table.items():
        if any(violation.rowid is None for violation in found):
            raise OrphanRepairError(
                f"table {table} is a WITHOUT ROWID table, and the repair finds a row by its rowid"
            )
        doomed = {violation.rowid for violation in found if violation.deletes_the_row}
        to_null: defaultdict[tuple[str, ...], set[int]] = defaultdict(set)
        for violation in found:
            if violation.rowid not in doomed:
                to_null[violation.columns].add(violation.rowid)
        if doomed:
            connection.exec_driver_sql(
                f"DELETE FROM {quote(table)} WHERE rowid = ?",
                [(rowid,) for rowid in sorted(doomed)],
            )
        for columns, rowids in to_null.items():
            cleared = ", ".join(f"{quote(column)} = NULL" for column in columns)
            connection.exec_driver_sql(
                f"UPDATE {quote(table)} SET {cleared} WHERE rowid = ?",
                [(rowid,) for rowid in sorted(rowids)],
            )
        deleted[table] += len(doomed)
        nulled[table] += len(set().union(*to_null.values()))


def _foreign_keys(connection: sa.Connection, *, table: str) -> dict[int, _ForeignKey]:
    """*table*'s foreign keys by the id ``PRAGMA foreign_key_check`` names
    them with."""
    rows = connection.exec_driver_sql(
        'SELECT id, seq, "table", "from", on_delete FROM pragma_foreign_key_list(?) ORDER BY id, seq',
        (table,),
    ).fetchall()
    keys: dict[int, _ForeignKey] = {}
    for key_id, _seq, parent_table, column, on_delete in rows:
        known = keys.get(key_id)
        keys[key_id] = _ForeignKey(
            parent_table=parent_table,
            columns=(*known.columns, column) if known is not None else (column,),
            on_delete=OnDelete(on_delete),
        )
    return keys


def _columns(connection: sa.Connection, *, table: str) -> dict[str, _Column]:
    rows = connection.exec_driver_sql(
        'SELECT name, "notnull", pk FROM pragma_table_info(?)',
        (table,),
    ).fetchall()
    return {name: _Column(not_null=bool(not_null), in_primary_key=pk > 0) for name, not_null, pk in rows}
