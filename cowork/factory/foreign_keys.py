"""``PRAGMA foreign_key_check`` before each migration commits, and the
one-time repair of rows it returns.

The app has run SQLite with foreign keys off, so an existing database can
hold rows whose foreign key names a row that is gone. The connection rules
turn foreign keys on, and every migration now checks them before it commits,
so those rows are repaired once, behind the backup, before the first start
that runs the factory lineage (``cowork.factory.start``).
"""

import logging
import sqlite3
from collections import Counter
from enum import StrEnum
from typing import NamedTuple

logger = logging.getLogger(__name__)


class ForeignKeyViolation(NamedTuple):
    """One row ``PRAGMA foreign_key_check`` returns."""

    table: str
    rowid: int | None
    parent: str
    fkid: int


class ForeignKeyCheckFailed(RuntimeError):
    """``PRAGMA foreign_key_check`` returned rows when ``step`` ran. The
    message names the step and the tables, never a row's values."""

    def __init__(self, *, step: str, violations: list[ForeignKeyViolation]) -> None:
        self.step = step
        self.tables = sorted({violation.table for violation in violations})
        super().__init__(
            f"{step} failed: {len(violations)} row(s) have a foreign key that names no row, "
            f"in: {', '.join(self.tables)}"
        )


class OrphanRepairStuck(RuntimeError):
    """A repair pass changed no row while ``PRAGMA foreign_key_check`` still
    returned rows, such as a row of a ``WITHOUT ROWID`` table."""


class RepairAction(StrEnum):
    DELETE = "delete"
    SET_NULL = "set_null"


class _ForeignKey(NamedTuple):
    columns: tuple[str, ...]
    on_delete: str
    nullable: bool


def foreign_key_violations(*, dbapi_connection: sqlite3.Connection) -> list[ForeignKeyViolation]:
    """Every row ``PRAGMA foreign_key_check`` returns, read inside the
    connection's open transaction."""
    rows = dbapi_connection.execute("PRAGMA foreign_key_check").fetchall()
    return [ForeignKeyViolation(table=row[0], rowid=row[1], parent=row[2], fkid=row[3]) for row in rows]


def check_foreign_keys(*, dbapi_connection: sqlite3.Connection, step: str) -> None:
    """Raise ``ForeignKeyCheckFailed`` naming ``step`` when
    ``PRAGMA foreign_key_check`` returns any row."""
    violations = foreign_key_violations(dbapi_connection=dbapi_connection)
    if violations:
        raise ForeignKeyCheckFailed(step=step, violations=violations)


def _quoted(*, name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _foreign_keys(*, dbapi_connection: sqlite3.Connection, table: str) -> dict[int, _ForeignKey]:
    """``table``'s foreign keys by the id ``PRAGMA foreign_key_check`` reports."""
    not_null = {
        row[1]: bool(row[3]) for row in dbapi_connection.execute(f"PRAGMA table_info({_quoted(name=table)})")
    }
    columns: dict[int, list[str]] = {}
    on_delete: dict[int, str] = {}
    # foreign_key_list rows: id, seq, table, from, to, on_update, on_delete, match.
    for row in dbapi_connection.execute(f"PRAGMA foreign_key_list({_quoted(name=table)})"):
        columns.setdefault(row[0], []).append(row[3])
        on_delete[row[0]] = row[6].upper()
    return {
        key_id: _ForeignKey(
            columns=tuple(names),
            on_delete=on_delete[key_id],
            nullable=not any(not_null.get(name, False) for name in names),
        )
        for key_id, names in columns.items()
    }


def _repair_action(*, key: _ForeignKey) -> RepairAction:
    """The repair's policy, which follows the key's ``ON DELETE`` action only
    for CASCADE: a CASCADE key, or a key with a NOT NULL column, deletes the
    row, and any other key (SET NULL, NO ACTION, RESTRICT) has its columns
    set to NULL."""
    if key.on_delete == "CASCADE" or not key.nullable:
        return RepairAction.DELETE
    return RepairAction.SET_NULL


def repair_orphans(*, dbapi_connection: sqlite3.Connection) -> Counter[tuple[str, RepairAction]]:
    """Repair every row ``PRAGMA foreign_key_check`` returns, inside the
    connection's open transaction, and return the rows changed per table and
    action.

    The connection must have foreign keys off, so a delete fires no
    ``ON DELETE`` action of its own. A deleted row's own children then show up
    in the next check, and the loop repairs them by their own key's action
    until the check returns nothing.
    """
    repairs: Counter[tuple[str, RepairAction]] = Counter()
    keys: dict[str, dict[int, _ForeignKey]] = {}
    while violations := foreign_key_violations(dbapi_connection=dbapi_connection):
        changed = 0
        for violation in violations:
            if violation.rowid is None:
                continue
            table_keys = keys.get(violation.table)
            if table_keys is None:
                table_keys = keys[violation.table] = _foreign_keys(dbapi_connection=dbapi_connection, table=violation.table)
            key = table_keys[violation.fkid]
            action = _repair_action(key=key)
            if action is RepairAction.DELETE:
                cursor = dbapi_connection.execute(
                    f"DELETE FROM {_quoted(name=violation.table)} WHERE rowid = ?", (violation.rowid,)
                )
            else:
                assignments = ", ".join(f"{_quoted(name=column)} = NULL" for column in key.columns)
                cursor = dbapi_connection.execute(
                    f"UPDATE {_quoted(name=violation.table)} SET {assignments} WHERE rowid = ?", (violation.rowid,)
                )
            # A row with two broken keys is reported twice; the second
            # repair finds it deleted already and changes nothing.
            if cursor.rowcount > 0:
                repairs[(violation.table, action)] += cursor.rowcount
                changed += cursor.rowcount
        if changed == 0:
            raise OrphanRepairStuck(
                "foreign_key_check still returns rows that no repair changed, in: "
                + ", ".join(sorted({violation.table for violation in violations}))
            )
    if repairs:
        logger.warning(
            "Repaired rows whose foreign key named no row",
            extra={
                "event": "factory_orphan_repair",
                "count": sum(repairs.values()),
                # Table names and counts only, never a row's values.
                "outcome": ", ".join(
                    f"{table}:{action}={count}" for (table, action), count in sorted(repairs.items())
                ),
            },
        )
    return repairs
