"""The Factory's SQL forms for SQLite and PostgreSQL.

The desktop's Factory keeps its records in SQLite (``cowork.db``), and
cowork-server's org mode keeps them in PostgreSQL. Each query that has no
form both databases read the same way picks its form here, from the dialect of
the session or connection it runs on. Everything else stays plain SQLAlchemy.

- ``JSON_DOCUMENT`` and ``NULLABLE_JSON_DOCUMENT`` are the column types for a
  JSON value: ``JSON`` on SQLite, ``JSONB`` on PostgreSQL. ``JSONB`` has an
  equality operator, so a full-row ``DISTINCT`` works, and it keeps
  ``none_as_null`` as the SQLite column does.
- ``insert_for`` gives the dialect's ``insert``, whose ``on_conflict_do_*``
  methods take the same arguments on both databases.
- ``folded`` folds a column for a case-insensitive match: SQLite's readers
  register ``casefold`` (NFC plus ``str.casefold``), and PostgreSQL uses
  ``lower()``, which folds fewer letters, such as German ß.
- ``integrity_kind`` reads which constraint refused a write from either
  driver's error.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import Connection
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

POSTGRESQL = "postgresql"
SQLITE = "sqlite"

#: A JSON value; ``JSONB`` on PostgreSQL.
JSON_DOCUMENT = sa.JSON().with_variant(postgresql.JSONB(), POSTGRESQL)
#: A JSON value whose Python ``None`` is SQL NULL, never the JSON ``null``.
NULLABLE_JSON_DOCUMENT = sa.JSON(none_as_null=True).with_variant(postgresql.JSONB(none_as_null=True), POSTGRESQL)
#: An integer that can pass 2**31: SQLite's INTEGER is 64-bit already, and
#: PostgreSQL's ``integer`` is 32-bit.
WIDE_INTEGER = sa.Integer().with_variant(sa.BigInteger(), POSTGRESQL)


def dialect_name(bind: Session | Connection | sa.Engine) -> str:
    """The dialect ``bind`` talks to: ``"sqlite"`` or ``"postgresql"``."""
    if isinstance(bind, Session):
        return bind.get_bind().dialect.name
    return bind.dialect.name


def on_postgresql(bind: Session | Connection | sa.Engine) -> bool:
    return dialect_name(bind) == POSTGRESQL


def is_postgresql_uri(db_uri: str) -> bool:
    return sa.engine.make_url(db_uri).get_backend_name() == POSTGRESQL


def insert_for(bind: Session | Connection | sa.Engine, table: Any):
    """The dialect's ``insert(table)``, with ``on_conflict_do_update`` and
    ``on_conflict_do_nothing``."""
    if on_postgresql(bind):
        return postgresql.insert(table)
    return sqlite.insert(table)


def folded(bind: Session | Connection | sa.Engine, expression: ColumnElement) -> ColumnElement:
    """``expression`` case folded in SQL, as ``write_path.casefold`` folds a
    needle in Python. On SQLite only the readers register ``casefold``."""
    if on_postgresql(bind):
        return sa.func.lower(expression)
    return sa.func.casefold(expression)


def contains_text(bind: Session | Connection | sa.Engine, haystack: ColumnElement, needle: str) -> ColumnElement:
    """True where ``needle``, already folded, occurs in ``haystack`` once it is
    folded the same way. ``instr`` and ``strpos`` read the needle as text, so a
    ``%`` or ``_`` in it matches only itself."""
    position = sa.func.strpos if on_postgresql(bind) else sa.func.instr
    return position(folded(bind, sa.func.coalesce(haystack, "")), needle) > 0


def greatest(bind: Session | Connection | sa.Engine, *values: Any) -> ColumnElement:
    """The largest of ``values``. SQLite's ``max`` returns NULL when one value is
    NULL, and PostgreSQL's ``GREATEST`` skips NULLs: guard a nullable value with
    ``coalesce`` or ``CASE`` before you call this."""
    if on_postgresql(bind):
        return sa.func.greatest(*values)
    return sa.func.max(*values)


def least(bind: Session | Connection | sa.Engine, *values: Any) -> ColumnElement:
    """The smallest of ``values``; ``greatest``'s NULL rule holds."""
    if on_postgresql(bind):
        return sa.func.least(*values)
    return sa.func.min(*values)


class IntegrityKind(StrEnum):
    UNIQUE = "unique"
    FOREIGN_KEY = "foreign_key"
    NOT_NULL = "not_null"
    CHECK = "check"
    OTHER = "other"


#: PostgreSQL's SQLSTATE codes for each kind (Appendix A of its manual).
_POSTGRESQL_SQLSTATE = {
    "23505": IntegrityKind.UNIQUE,
    "23503": IntegrityKind.FOREIGN_KEY,
    "23502": IntegrityKind.NOT_NULL,
    "23514": IntegrityKind.CHECK,
}
#: SQLite's extended result codes for each kind.
_SQLITE_EXTENDED = {
    2067: IntegrityKind.UNIQUE,  # SQLITE_CONSTRAINT_UNIQUE
    1555: IntegrityKind.UNIQUE,  # SQLITE_CONSTRAINT_PRIMARYKEY
    787: IntegrityKind.FOREIGN_KEY,  # SQLITE_CONSTRAINT_FOREIGNKEY
    1299: IntegrityKind.NOT_NULL,  # SQLITE_CONSTRAINT_NOTNULL
    275: IntegrityKind.CHECK,  # SQLITE_CONSTRAINT_CHECK
}


def integrity_kind(error: BaseException) -> IntegrityKind:
    """Which constraint refused a write, from either driver's error, wrapped
    in SQLAlchemy's ``IntegrityError`` or not."""
    original = getattr(error, "orig", error)
    sqlstate = getattr(original, "sqlstate", None) or getattr(original, "pgcode", None)
    if sqlstate:
        return _POSTGRESQL_SQLSTATE.get(sqlstate, IntegrityKind.OTHER)
    code = getattr(original, "sqlite_errorcode", None)
    if code is not None:
        return _SQLITE_EXTENDED.get(code, IntegrityKind.OTHER)
    return IntegrityKind.OTHER
