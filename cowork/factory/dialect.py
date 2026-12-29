"""The Factory's SQL forms for SQLite and PostgreSQL.

The desktop's Factory keeps its records in SQLite (``cowork.db``), and
cowork-server's org mode keeps them in PostgreSQL. Each query that has no
form both databases read the same way picks its form here, from the dialect of
the session or connection it runs on. Everything else stays plain SQLAlchemy.

- ``JSON_DOCUMENT`` and ``NULLABLE_JSON_DOCUMENT`` are the column types for a
  JSON value: ``JSON`` on SQLite, ``JSONB`` on PostgreSQL. ``JSONB`` has an
  equality operator, so a full-row ``DISTINCT`` works, and it keeps
  ``none_as_null`` as the SQLite column does. ``JSONB`` refuses NUL
  characters and lone surrogates, which a tool's output can hold, so the
  PostgreSQL column replaces them as it writes (``storable``).
- ``widen_for_postgresql`` gives the Factory's columns on PostgreSQL the
  range they have on SQLite: SQLite's ``INTEGER`` is 64-bit and it never
  enforces a ``VARCHAR`` length, so each integer column is ``bigint`` there
  and each string column has no length. A text column replaces a NUL character
  as a JSON one does, since PostgreSQL's text refuses it too. A column a model
  declares as plain ``sa.JSON`` gets ``JSON_DOCUMENT``'s ``JSONB`` there too.
- ``insert_for`` gives the dialect's ``insert``, whose ``on_conflict_do_*``
  methods take the same arguments on both databases. ``conflict_target`` names
  the key an upsert meets, which holds the organization on PostgreSQL.
- ``folded`` folds a column for a case-insensitive match: SQLite's readers
  register ``casefold`` (NFC plus ``str.casefold``), and PostgreSQL uses
  ``normalize`` and ``lower()``, which folds fewer letters, such as German ß.
- ``json_type_of``, ``json_array_length`` and ``json_array_elements`` read
  inside a JSON value where SQLAlchemy's JSON indexing has no form.
- ``contains_bytes`` searches a column of bytes, and ``utf8_text`` reads one as
  text.
- ``in_byte_order`` compares and sorts text by its bytes, as SQLite does.
- ``sqlite_code`` reads which SQLite result code a statement's error stands
  for, from either driver's error.
"""

from __future__ import annotations

import sqlite3
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.engine import Connection
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import Session
from sqlalchemy.sql.compiler import SQLCompiler
from sqlalchemy.sql.elements import ColumnElement
from sqlalchemy.sql.functions import FunctionElement
from sqlalchemy.sql.selectable import TableValuedAlias

from cowork.factory.organization_schema import ORGANIZATION_COLUMN, PERSON_COLUMN, PERSON_TABLES, SHARED_TABLES

POSTGRESQL = "postgresql"
SQLITE = "sqlite"


def storable(value: Any) -> Any:
    """``value`` with each NUL character in its keys and strings replaced by
    U+FFFD, and each lone surrogate by ``?``. PostgreSQL's ``jsonb`` and its
    text refuse both. SQLite's JSON stores them as they are, and its text
    stores a NUL."""
    if isinstance(value, dict):
        return {storable(key): storable(entry) for key, entry in value.items()}
    if isinstance(value, list):
        return [storable(entry) for entry in value]
    if isinstance(value, str):
        return value.encode("utf-8", "replace").decode("utf-8").replace("\x00", "\ufffd")
    return value


class _StorableJSONB(sa.TypeDecorator):
    """PostgreSQL's ``JSONB``, written through ``storable``."""

    impl = postgresql.JSONB
    cache_ok = True

    def process_bind_param(self, value: Any, dialect: sa.Dialect) -> Any:
        return storable(value)


class _StorableString(sa.TypeDecorator):
    """PostgreSQL's ``VARCHAR`` with no length, written through ``storable``.
    A value compared with the column goes through it too, so a lookup by the
    text as it was given finds the row."""

    impl = sa.String
    cache_ok = True

    def process_bind_param(self, value: str | None, dialect: sa.Dialect) -> str | None:
        return storable(value)


class _StorableText(_StorableString):
    """``_StorableString`` for a ``TEXT`` column."""

    impl = sa.Text
    cache_ok = True


#: A JSON value; ``JSONB`` on PostgreSQL.
JSON_DOCUMENT = sa.JSON().with_variant(_StorableJSONB(), POSTGRESQL)
#: A JSON value whose Python ``None`` is SQL NULL, never the JSON ``null``.
NULLABLE_JSON_DOCUMENT = sa.JSON(none_as_null=True).with_variant(_StorableJSONB(none_as_null=True), POSTGRESQL)


def widen_for_postgresql(metadata: sa.MetaData) -> None:
    """Give each integer column of ``metadata`` the type ``bigint`` on
    PostgreSQL, each text column a type with no length that takes a NUL
    (``storable``), and each plain ``JSON`` column the ``JSONB`` that
    ``JSON_DOCUMENT`` writes, unless the column names its PostgreSQL type
    itself. SQLite's ``INTEGER`` holds 64 bits, SQLite never enforces a length
    and its text holds a NUL, so the Factory's values and its contracts' bounds
    (``SQLITE_MAX``) assume all three. SQLite's columns keep their types."""
    for table in metadata.tables.values():
        for column in table.columns:
            kind = column.type
            if POSTGRESQL in kind._variant_mapping:
                continue
            # SQLModel's ``str`` columns are ``AutoString``, a decorator over ``String``.
            stored = kind.impl if isinstance(kind, sa.TypeDecorator) else kind
            if type(stored) is sa.Integer:
                column.type = kind.with_variant(sa.BigInteger(), POSTGRESQL)
            elif isinstance(stored, sa.String) and not isinstance(stored, sa.Enum):
                text = _StorableText if isinstance(stored, sa.Text) else _StorableString
                column.type = kind.with_variant(text(collation=stored.collation), POSTGRESQL)
            elif type(stored) is sa.JSON:
                column.type = kind.with_variant(_StorableJSONB(none_as_null=stored.none_as_null), POSTGRESQL)


def dialect_name(bind: Session | Connection | sa.Engine) -> str:
    """The dialect ``bind`` talks to: ``"sqlite"`` or ``"postgresql"``."""
    if isinstance(bind, Session):
        return bind.get_bind().dialect.name
    return bind.dialect.name


def on_postgresql(bind: Session | Connection | sa.Engine) -> bool:
    return dialect_name(bind) == POSTGRESQL


def inserted_rows(bind: Session | Connection, statement: Any) -> int:
    """How many rows the INSERT ``statement`` wrote, an upsert's updated rows
    included, read from its ``RETURNING``: psycopg answers ``rowcount`` -1 for
    an INSERT, where SQLite's driver counts the rows."""
    return len(bind.execute(statement.returning(sa.literal_column("1"))).all())


def is_postgresql_uri(db_uri: str) -> bool:
    return sa.engine.make_url(db_uri).get_backend_name() == POSTGRESQL


def bound_db_uri(bind: Session | Connection | sa.Engine) -> str:
    """The URI of the database ``bind`` talks to, its password included, as
    the settings name it. ``str()`` of a URL hides the password, so a key
    built from it never matches the configured ``db_uri`` on PostgreSQL."""
    engine = bind.get_bind() if isinstance(bind, Session) else bind
    return engine.engine.url.render_as_string(hide_password=False)


def insert_for(bind: Session | Connection | sa.Engine, table: Any):
    """The dialect's ``insert(table)``, with ``on_conflict_do_update`` and
    ``on_conflict_do_nothing``."""
    if on_postgresql(bind):
        return postgresql.insert(table)
    return sqlite.insert(table)


def conflict_target(bind: Session | Connection | sa.Engine, table: sa.Table, *columns: str) -> list[str]:
    """The key ``columns`` of ``table``'s rows, for ``on_conflict_do_update``. On
    PostgreSQL each key of a fenced table also holds the organization, and a
    person's own settings the person, which the models don't declare. A shared
    table's holds neither (``organization_schema``)."""
    if table.name in SHARED_TABLES or not on_postgresql(bind):
        return list(columns)
    person = [PERSON_COLUMN] if table.name in PERSON_TABLES else []
    return [ORGANIZATION_COLUMN, *person, *columns]


def folded(bind: Session | Connection | sa.Engine, expression: ColumnElement) -> ColumnElement:
    """``expression`` case folded in SQL, as ``write_path.casefold`` folds a
    needle in Python: NFC, then folded. On SQLite only the readers register
    ``casefold``. PostgreSQL normalizes with ``normalize`` and folds with
    ``lower()``, which folds fewer letters than ``str.casefold``, such as
    German ß, so its needle is folded with ``str.lower``
    (``library_text_index.folded_needle``)."""
    if on_postgresql(bind):
        return sa.func.lower(sa.func.normalize(expression, sa.literal_column("NFC")))
    return sa.func.casefold(expression)


def contains_text(bind: Session | Connection | sa.Engine, haystack: ColumnElement, needle: str) -> ColumnElement:
    """True where ``needle``, already folded, occurs in ``haystack`` once it is
    folded the same way. ``instr`` and ``strpos`` read the needle as text, so a
    ``%`` or ``_`` in it matches only itself."""
    position = sa.func.strpos if on_postgresql(bind) else sa.func.instr
    return position(folded(bind, sa.func.coalesce(haystack, "")), needle) > 0


def contains_bytes(bind: Session | Connection | sa.Engine, haystack: ColumnElement, needle: bytes) -> ColumnElement[bool]:
    """True where the bytes ``needle`` occur in the column of bytes
    ``haystack``: ``instr`` on SQLite, and ``position`` on PostgreSQL, whose
    ``strpos`` reads text only."""
    if on_postgresql(bind):
        return sa.func.position(sa.literal(needle, sa.LargeBinary).op("IN")(haystack)) > 0
    return sa.func.instr(haystack, needle) > 0


def utf8_text(bind: Session | Connection | sa.Engine, body: ColumnElement) -> ColumnElement[str]:
    """The column of UTF-8 bytes ``body`` read as text: a cast on SQLite, and
    ``convert_from`` on PostgreSQL, whose cast gives the bytes in hex.
    PostgreSQL's text holds no NUL, and ``convert_from`` fails the whole
    statement on one, also for a row that a later filter would drop. So bytes
    that hold a NUL read as SQL NULL there."""
    if on_postgresql(bind):
        text = sa.func.convert_from(body, sa.literal_column("'UTF8'"), type_=sa.String)
        return sa.case((~contains_bytes(bind, body, b"\x00"), text))
    return sa.cast(body, sa.String)


def greatest(bind: Session | Connection | sa.Engine, *values: Any) -> ColumnElement:
    """The largest of ``values``. SQLite's ``max`` returns NULL when one value is
    NULL, and PostgreSQL's ``GREATEST`` skips NULLs: guard a nullable value with
    ``coalesce`` or ``CASE`` before you call this."""
    if on_postgresql(bind):
        return sa.func.greatest(*values)
    return sa.func.max(*values)


def json_type_of(bind: Session | Connection | sa.Engine, document: ColumnElement, key: str) -> ColumnElement[str]:
    """The JSON type of ``document``'s member ``key``, as both databases name
    it (``object``, ``array``, ``null`` and so on), or SQL NULL when the key is
    missing: ``json_type`` on SQLite and ``jsonb_typeof`` on PostgreSQL. The
    two name the rest differently: a number (``integer`` or ``real`` against
    ``number``), a string (``text`` against ``string``) and a boolean (``true``
    or ``false`` against ``boolean``)."""
    if on_postgresql(bind):
        return sa.func.jsonb_typeof(document.op("->", return_type=postgresql.JSONB)(key))
    return sa.func.json_type(document, f"$.{key}")


def json_seq(member: Any) -> ColumnElement[int]:
    """A seq kept inside a JSON value, such as ``hook_match["launch"]``, read
    as a 64-bit integer. ``as_integer()`` casts to ``INTEGER``, which is
    32-bit on PostgreSQL, and a seq is a ``bigint`` there."""
    return sa.cast(member.as_string(), sa.BigInteger)


def json_array_length(bind: Session | Connection | sa.Engine, document: ColumnElement) -> ColumnElement[int]:
    """The length of the JSON array ``document``."""
    if on_postgresql(bind):
        return sa.func.jsonb_array_length(document)
    return sa.func.json_array_length(document)


def json_array_elements(bind: Session | Connection | sa.Engine, document: ColumnElement) -> TableValuedAlias:
    """Each element of the JSON array ``document``, as a table whose one
    column is ``value``: ``json_each`` on SQLite and ``jsonb_array_elements``
    on PostgreSQL, whose ``value`` is ``JSONB``, so ``value["key"]`` reads
    inside an element there."""
    if on_postgresql(bind):
        return sa.func.jsonb_array_elements(document).table_valued(sa.column("value", postgresql.JSONB))
    return sa.func.json_each(document).table_valued("value")


class in_byte_order(FunctionElement[str]):  # noqa: N801  (a SQL function, named as SQLAlchemy's are)
    """A text expression compared and sorted by its bytes, as SQLite's default
    ``BINARY`` collation compares it: the expression itself on SQLite, and
    the expression ``COLLATE "C"`` on PostgreSQL, whose default collation
    sorts by a language's rules, where ``/`` and ``0`` need not sort next to
    each other. It needs no session, so a query built without one keeps its
    SQLite text."""

    type = sa.String()
    name = "in_byte_order"
    inherit_cache = True


@compiles(in_byte_order)
def _in_byte_order_as_is(element: in_byte_order, compiler: SQLCompiler, **kw: Any) -> str:
    return compiler.process(element.clauses, **kw)


@compiles(in_byte_order, POSTGRESQL)
def _in_byte_order_in_c(element: in_byte_order, compiler: SQLCompiler, **kw: Any) -> str:
    return f'{compiler.process(element.clauses, **kw)} COLLATE "C"'


#: The SQLite result code each PostgreSQL SQLSTATE reads as.
_POSTGRESQL_SQLITE_CODES = {
    "55P03": sqlite3.SQLITE_BUSY,  # lock_not_available, as lock_timeout ends a wait
    "57014": sqlite3.SQLITE_BUSY,  # query_canceled, as statement_timeout or a cancel ends a statement
    "40001": sqlite3.SQLITE_BUSY,  # serialization_failure
    "40P01": sqlite3.SQLITE_BUSY,  # deadlock_detected
    "53100": sqlite3.SQLITE_FULL,  # disk_full
}
#: The SQLite result codes that say another writer holds the store.
SQLITE_BUSY_CODES = frozenset({sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED})


def sqlite_code(error: BaseException) -> int:
    """The primary SQLite result code ``error`` carries, wrapped in
    SQLAlchemy's error or not. A PostgreSQL error answers the code its
    SQLSTATE reads as: a lock wait that ran out or a deadlock is
    ``SQLITE_BUSY``, a full disk ``SQLITE_FULL``, and any other SQLSTATE 0."""
    original = getattr(error, "orig", error)
    sqlstate = getattr(original, "sqlstate", None) or getattr(original, "pgcode", None)
    if sqlstate:
        return _POSTGRESQL_SQLITE_CODES.get(sqlstate, 0)
    # Extended SQLite result codes carry the primary code in their low byte.
    return (getattr(original, "sqlite_errorcode", None) or 0) & 0xFF
