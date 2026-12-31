"""The Factory's tables on PostgreSQL, fenced by organization.

cowork-server's org mode keeps every organization's Factory records in one
PostgreSQL database. The desktop keeps one person's in a SQLite file. So the
organization exists only in the PostgreSQL schema, and one function derives
that schema from the models: ``organization_metadata``. The models, their keys
and the SQLite revisions know nothing of it.

Each fenced table differs from its model in four ways:

- a column ``org_id``, NOT NULL, which PostgreSQL fills from the transaction's
  organization (``CURRENT_ORGANIZATION``), so no insert names it;
- ``org_id`` first in its primary key, its unique constraints and its unique
  indexes. PostgreSQL checks a unique key without the policy, so a key that
  one organization already uses would otherwise refuse the other's row, as
  when one person works in two organizations;
- ``org_id`` in each foreign key to another fenced table. PostgreSQL checks a
  foreign key without the policy too, so a row could otherwise name another
  organization's parent, and that parent's delete would remove it. The nine
  keys to cowork's ``projects`` (``postgres_lineage.PROJECT_CASCADE_TABLES``)
  hold no organization, and PostgreSQL accepts another organization's project
  there. So a route that writes one of those rows first reads the project
  under ``caller.caller_scope``;
- row-level security, enabled and forced, with one policy (``fence_statements``).
  FORCE holds the tables' owner to the policy, and the application's role is
  their owner. A superuser and a role with BYPASSRLS skip every policy
  (``cowork.factory.cloud.fence_is_active``).

``write_path``'s transactions set the organization. A query on a connection
with none set sees no rows, and its insert is refused.

A table is fenced unless ``SHARED_TABLES`` names it, so a new model needs
nothing here.

The desktop's file holds one person's records, so a few models key a person's
own setting without naming the person. ``PERSON_TABLES`` names them. On
PostgreSQL each also gets a column ``person_id``, made as ``org_id`` is: filled
from the transaction's person (``CURRENT_PERSON``), next in the primary key,
and compared by the table's policy, so each person of an organization has
their own row. A transaction that names no person, such as one of the server's
own tasks, or one on cowork's own session, reads none of these rows and can't
insert one. A new model that holds one person's setting declares the person
itself, or goes there.
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateIndex

ORGANIZATION_COLUMN = "org_id"
#: The PostgreSQL setting that holds a transaction's organization.
ORGANIZATION_SETTING = "cowork.org_id"
#: The transaction's organization in SQL, or NULL without one. A connection
#: that set the setting in an earlier transaction answers an empty string
#: afterwards, not NULL, and an empty string is no UUID.
CURRENT_ORGANIZATION = f"NULLIF(current_setting('{ORGANIZATION_SETTING}', true), '')::uuid"
POLICY = "organization"

PERSON_COLUMN = "person_id"
#: The PostgreSQL setting that holds a transaction's person, and that person in SQL, or NULL without one.
PERSON_SETTING = "cowork.user_id"
CURRENT_PERSON = f"NULLIF(current_setting('{PERSON_SETTING}', true), '')"
#: The tables that hold one person's settings under a key that names no person. A teammate's row would otherwise be
#: read as the caller's own: their approval of a folder for Claude Code, or how far their window has notified.
PERSON_TABLES = frozenset({
    "factory_notifier_cursor",
    "factory_project_claude_trust",
    "factory_project_extra_folders",
    "factory_project_message_sessions",
    "factory_project_modes",
})

#: The Factory tables that hold no organization's records, and so have no
#: ``org_id`` and no policy: the prices of models, which are the same for
#: everyone; the commits this lineage ran at; and the desktop's import of Code
#: projects, which org mode never runs.
SHARED_TABLES = frozenset({
    "factory_price_catalog",
    "factory_price_entries",
    "factory_lineage_commits",
    "factory_code_project_aliases",
    "factory_code_project_import_files",
    "factory_code_project_import_state",
})


def organization_metadata(metadata: sa.MetaData) -> sa.MetaData:
    """A copy of ``metadata`` with every table fenced by organization, except
    ``SHARED_TABLES``. ``metadata`` itself stays as it is."""
    derived = sa.MetaData()
    for table in metadata.sorted_tables:
        copy = table.to_metadata(derived)
        _drop_sqlites_indexes(source=table, copy=copy)
        if table.name not in SHARED_TABLES:
            _key_by_organization(table=copy, autoincrement=table.autoincrement_column)
        if table.name in PERSON_TABLES:
            _key_by_person(table=copy)
        _write_constraints_in_one_order(copy)
    return derived


def fence_statements(metadata: sa.MetaData) -> list[str]:
    """The statements that fence each table of ``metadata`` except ``SHARED_TABLES``."""
    statements: list[str] = []
    for name in sorted(set(metadata.tables) - SHARED_TABLES):
        held_to = f"{ORGANIZATION_COLUMN} = {CURRENT_ORGANIZATION}"
        if name in PERSON_TABLES:
            held_to += f" AND {PERSON_COLUMN} = {CURRENT_PERSON}"
        statements += (
            f"ALTER TABLE {name} ENABLE ROW LEVEL SECURITY",
            f"ALTER TABLE {name} FORCE ROW LEVEL SECURITY",
            f"CREATE POLICY {POLICY} ON {name} USING ({held_to}) WITH CHECK ({held_to})",
        )
    return statements


def _drop_sqlites_indexes(*, source: sa.Table, copy: sa.Table) -> None:
    """A model can declare two indexes of one name, one for each dialect (``ddl_if``). ``Table.to_metadata`` copies
    both without that condition, and Alembic compares whichever of a name it meets last, so the copy keeps
    PostgreSQL's alone. Each is found by its whole statement."""
    sqlites = {_statement(index) for index in source.indexes if index._ddl_if and index._ddl_if.dialect == "sqlite"}
    for index in [index for index in copy.indexes if _statement(index) in sqlites]:
        copy.indexes.remove(index)


def _write_constraints_in_one_order(table: sa.Table) -> None:
    """A table's constraints are a set, whose order changes from one process to the next, and ``CREATE TABLE`` writes
    them in the order they were made. The baseline's revision id is a hash of that text."""
    for place, constraint in enumerate(sorted(table.constraints, key=_constraint_key)):
        constraint._creation_order = place


def _constraint_key(constraint: sa.Constraint) -> tuple[str, list[str], str, list[str], str]:
    """What tells two constraints of one table apart: a unique key and a foreign key can hold the same columns."""
    return (
        type(constraint).__name__,
        [column.name for column in constraint.columns],
        str(constraint.name or ""),
        [key.target_fullname for key in getattr(constraint, "elements", ())],
        str(getattr(constraint, "sqltext", "")),
    )


def _statement(index: sa.Index) -> str:
    return str(CreateIndex(index).compile(dialect=postgresql.dialect()))


def _key_by_organization(*, table: sa.Table, autoincrement: sa.Column | None) -> None:
    organization = sa.Column(
        ORGANIZATION_COLUMN, sa.Uuid(), primary_key=True, nullable=False, server_default=sa.text(CURRENT_ORGANIZATION),
    )
    keyed_by = list(table.primary_key.columns)
    table.append_column(organization)
    if autoincrement is not None:
        # A key of two columns counts up only where a column says so itself.
        table.c[autoincrement.name].autoincrement = True
    for constraint in list(table.constraints):
        if isinstance(constraint, sa.PrimaryKeyConstraint):
            table.append_constraint(sa.PrimaryKeyConstraint(organization, *keyed_by, **_options(constraint)))
        elif isinstance(constraint, sa.UniqueConstraint):
            table.constraints.remove(constraint)
            table.append_constraint(sa.UniqueConstraint(organization, *constraint.columns, **_options(constraint)))
        elif isinstance(constraint, sa.ForeignKeyConstraint):
            _reference_by_organization(table=table, key=constraint)
    for index in [index for index in table.indexes if index.unique]:
        table.indexes.remove(index)
        sa.Index(index.name, organization, *index.expressions, unique=True, **index.dialect_kwargs)


def _key_by_person(*, table: sa.Table) -> None:
    """Add the person right after the organization in ``table``'s primary key, the one unique key these tables have."""
    if any(isinstance(constraint, sa.UniqueConstraint) for constraint in table.constraints) or any(
        index.unique for index in table.indexes
    ):
        raise ValueError(f"{table.name}: a unique key besides the primary key would hold two people to one row")
    organization, *keyed_by = table.primary_key.columns
    person = sa.Column(
        PERSON_COLUMN, sa.String(), primary_key=True, nullable=False, server_default=sa.text(CURRENT_PERSON),
    )
    options = _options(table.primary_key)
    table.append_column(person)
    table.append_constraint(sa.PrimaryKeyConstraint(organization, person, *keyed_by, **options))


def _options(key: sa.PrimaryKeyConstraint | sa.UniqueConstraint) -> dict[str, object]:
    """What a key says besides its columns, such as ``deferrable`` and ``postgresql_nulls_not_distinct``."""
    return {"name": key.name, "deferrable": key.deferrable, "initially": key.initially, **key.dialect_kwargs}


def _reference_by_organization(*, table: sa.Table, key: sa.ForeignKeyConstraint) -> None:
    referred = {element.target_fullname.partition(".")[0] for element in key.elements}
    if referred & SHARED_TABLES:
        return
    if key.ondelete not in (None, "CASCADE"):
        # SET NULL would clear org_id with the rest of the key.
        raise ValueError(f"{table.name}: a key to a fenced table deletes with CASCADE or refuses, not {key.ondelete}")
    table.constraints.remove(key)
    for element in key.elements:
        element.parent.foreign_keys.discard(element)
        table.foreign_keys.discard(element)
    (parent,) = referred
    table.append_constraint(sa.ForeignKeyConstraint(
        [ORGANIZATION_COLUMN, *key.column_keys],
        [f"{parent}.{ORGANIZATION_COLUMN}", *(element.target_fullname for element in key.elements)],
        name=key.name, ondelete=key.ondelete, onupdate=key.onupdate, deferrable=key.deferrable, initially=key.initially,
    ))
