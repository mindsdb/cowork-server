"""Private projects, shared like artifacts (ENG-4943)

Adds who each project is shared with (``project_access``), the project each
person selected (``project_selections``), and whether an artifact's owner
chose to keep it to themselves (``artifact_owner_choices.owner_only``).

Every existing project of an org gets its audience, so nothing teams already
work on together disappears:

- The org's General (``general``) is shared with everyone, owned by nobody.
- A project someone other than its creator has worked in (a conversation, an
  artifact owner record, a schedule or a channel binding of someone else's)
  is shared with everyone, and its owner gets a one-time notice saying so
  (``shared_notice``).
- A project with no recorded creator stays shared with everyone, no notice.
- Any other project is private to its creator.

Desktop rows (no org) get nothing: sharing never applies there. Idempotent:
a project that already has a row keeps it.

Each person who has worked in an org keeps the org's selected project
(``Project.is_active``) as their own selection, where they can still see it.

Revision ID: d8e4a1f6c2b9
Revises: 27ad57520236
"""
from collections import defaultdict
from typing import Sequence, Union
from uuid import UUID, uuid4

import sqlalchemy as sa
from alembic import op

revision: str = "d8e4a1f6c2b9"
down_revision: Union[str, Sequence[str], None] = "27ad57520236"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

GENERAL = "general"
ARTIFACT_KIND = "artifact"
DEFAULT_PER_OWNER = "uq_project_access_default_per_owner"


def _has_table(name: str) -> bool:
    return name in sa.inspect(op.get_bind()).get_table_names()


def _has_index(table: str, name: str) -> bool:
    return name in {index["name"] for index in sa.inspect(op.get_bind()).get_indexes(table)}


def _columns(table: str) -> set[str]:
    return {column["name"] for column in sa.inspect(op.get_bind()).get_columns(table)}


def _timestamps() -> list[sa.Column]:
    return [
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=True),
        sa.Column("modified_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=True),
    ]


def _project_fk() -> sa.Column:
    return sa.Column("project_id", sa.Uuid(), sa.ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)


# Core tables for the backfill, typed so ids read and write as the models do.
_projects = sa.table(
    "projects",
    sa.column("id", sa.Uuid()),
    sa.column("name", sa.String()),
    sa.column("org_id", sa.String()),
    sa.column("created_by", sa.String()),
)
_projects_active = sa.table(
    "projects",
    sa.column("id", sa.Uuid()),
    sa.column("org_id", sa.String()),
    sa.column("is_active", sa.Boolean()),
    sa.column("modified_at", sa.DateTime(timezone=True)),
)
_conversations = sa.table(
    "conversations",
    sa.column("project_id", sa.Uuid()),
    sa.column("org_id", sa.String()),
    sa.column("created_by", sa.String()),
)
# Other work that ties someone to a project: (table, its project column).
_OTHER_WORK = (("schedules", "project_id"), ("channel_bindings", "anton_project_id"))
_selections = sa.table(
    "project_selections",
    sa.column("id", sa.Uuid()),
    sa.column("project_id", sa.Uuid()),
    sa.column("org_id", sa.String()),
    sa.column("user_id", sa.String()),
)
_attributions = sa.table(
    "shared_resource_attributions",
    sa.column("resource_kind", sa.String()),
    sa.column("resource_key", sa.String()),
    sa.column("created_by_id", sa.String()),
)
_access = sa.table(
    "project_access",
    sa.column("id", sa.Uuid()),
    sa.column("project_id", sa.Uuid()),
    sa.column("org_id", sa.String()),
    sa.column("owner_user_id", sa.String()),
    sa.column("org_allowed", sa.Boolean()),
    sa.column("allowed_team_ids", sa.JSON()),
    sa.column("allowed_user_ids", sa.JSON()),
    sa.column("shared_notice", sa.Boolean()),
    sa.column("is_default", sa.Boolean()),
)


def _project_of_key(key: str) -> UUID | None:
    """The project id an artifact owner record's key starts with
    (``<project_id>/<slug>``)."""
    head, sep, _ = (key or "").partition("/")
    if not sep:
        return None
    try:
        return UUID(head)
    except ValueError:
        return None


def backfill(conn) -> int:
    """Give every org project without an audience row its row. Returns how
    many rows it wrote."""
    projects = conn.execute(
        sa.select(_projects.c.id, _projects.c.name, _projects.c.org_id, _projects.c.created_by).where(
            _projects.c.org_id.is_not(None)
        )
    ).all()
    if not projects:
        return 0
    have = {row.project_id for row in conn.execute(sa.select(_access.c.project_id)).all()}
    workers: dict[UUID, set[str]] = defaultdict(set)
    for row in conn.execute(
        sa.select(_conversations.c.project_id, _conversations.c.created_by)
        .where(_conversations.c.created_by.is_not(None))
        .distinct()
    ).all():
        if row.project_id is not None:
            workers[row.project_id].add(row.created_by)
    for row in conn.execute(
        sa.select(_attributions.c.resource_key, _attributions.c.created_by_id).where(
            _attributions.c.resource_kind == ARTIFACT_KIND,
            _attributions.c.created_by_id.is_not(None),
        )
    ).all():
        project_id = _project_of_key(row.resource_key)
        if project_id is not None:
            workers[project_id].add(row.created_by_id)
    for table_name, project_column in _OTHER_WORK:
        if not _has_table(table_name):
            continue
        table = sa.table(table_name, sa.column(project_column, sa.Uuid()), sa.column("created_by", sa.String()))
        for row in conn.execute(
            sa.select(table.c[project_column], table.c.created_by)
            .where(table.c.created_by.is_not(None), table.c[project_column].is_not(None))
            .distinct()
        ).all():
            workers[row[0]].add(row.created_by)
    rows = []
    for project in projects:
        if project.id in have:
            continue
        creator = project.created_by
        if project.name == GENERAL:
            owner, org_allowed, notice = None, True, False
        elif not creator:
            owner, org_allowed, notice = None, True, False
        elif workers.get(project.id, set()) - {creator}:
            owner, org_allowed, notice = creator, True, True
        else:
            owner, org_allowed, notice = creator, False, False
        rows.append(
            {
                "id": uuid4(),
                "project_id": project.id,
                "org_id": project.org_id,
                "owner_user_id": owner,
                "org_allowed": org_allowed,
                "allowed_team_ids": [],
                "allowed_user_ids": [],
                "shared_notice": notice,
                "is_default": False,
            }
        )
    if rows:
        conn.execute(sa.insert(_access), rows)
    return len(rows)


def seed_selections(conn) -> int:
    """Each person who has a conversation in an org keeps the org's selected
    project as their own, where they can still see it (it is shared with
    everyone, or theirs). Returns how many selections it wrote."""
    active: dict[str, UUID] = {}
    for row in conn.execute(
        sa.select(_projects_active.c.id, _projects_active.c.org_id)
        .where(_projects_active.c.org_id.is_not(None), _projects_active.c.is_active.is_(True))
        .order_by(_projects_active.c.modified_at.desc())
    ).all():
        active.setdefault(row.org_id, row.id)
    if not active:
        return 0
    audience = {
        row.project_id: row
        for row in conn.execute(
            sa.select(_access.c.project_id, _access.c.owner_user_id, _access.c.org_allowed).where(
                _access.c.project_id.in_(list(active.values()))
            )
        ).all()
    }
    have = {(row.org_id, row.user_id) for row in conn.execute(sa.select(_selections.c.org_id, _selections.c.user_id)).all()}
    rows = []
    for row in conn.execute(
        sa.select(_conversations.c.org_id, _conversations.c.created_by)
        .where(_conversations.c.org_id.is_not(None), _conversations.c.created_by.is_not(None))
        .distinct()
    ).all():
        project_id = active.get(row.org_id)
        seen = audience.get(project_id)
        if project_id is None or (row.org_id, row.created_by) in have or seen is None:
            continue
        if not (seen.org_allowed or seen.owner_user_id == row.created_by):
            continue
        rows.append({"id": uuid4(), "project_id": project_id, "org_id": row.org_id, "user_id": row.created_by})
        have.add((row.org_id, row.created_by))
    if rows:
        conn.execute(sa.insert(_selections), rows)
    return len(rows)


def upgrade() -> None:
    # Each step is guarded: a database first built from the models already has it.
    if not _has_table("project_access"):
        op.create_table(
            "project_access",
            *_timestamps(),
            _project_fk(),
            sa.Column("org_id", sa.String(length=36), nullable=True),
            sa.Column("owner_user_id", sa.String(length=36), nullable=True),
            sa.Column("org_allowed", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("allowed_team_ids", sa.JSON(), nullable=False, server_default="[]"),
            sa.Column("allowed_user_ids", sa.JSON(), nullable=False, server_default="[]"),
            sa.Column("shared_notice", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("is_default", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("project_id", name="uq_project_access_project"),
        )
    if not _has_index("project_access", "ix_project_access_org_id"):
        op.create_index("ix_project_access_org_id", "project_access", ["org_id"])
    if not _has_index("project_access", DEFAULT_PER_OWNER):
        op.create_index(
            DEFAULT_PER_OWNER,
            "project_access",
            ["org_id", "owner_user_id"],
            unique=True,
            sqlite_where=sa.text("is_default"),
            postgresql_where=sa.text("is_default"),
        )
    if not _has_table("project_selections"):
        op.create_table(
            "project_selections",
            *_timestamps(),
            _project_fk(),
            sa.Column("org_id", sa.String(length=36), nullable=True),
            sa.Column("user_id", sa.String(length=36), nullable=False),
            sa.PrimaryKeyConstraint("id"),
            sa.UniqueConstraint("org_id", "user_id", name="uq_project_selections_person"),
        )
    if not _has_index("project_selections", "ix_project_selections_org_id"):
        op.create_index("ix_project_selections_org_id", "project_selections", ["org_id"])
    # Plain add_column, never batch_alter_table (see 520cc442e726).
    if _has_table("artifact_owner_choices") and "owner_only" not in _columns("artifact_owner_choices"):
        op.add_column(
            "artifact_owner_choices",
            sa.Column("owner_only", sa.Boolean(), nullable=False, server_default=sa.false()),
        )
    backfill(op.get_bind())
    seed_selections(op.get_bind())


def downgrade() -> None:
    if _has_table("artifact_owner_choices") and "owner_only" in _columns("artifact_owner_choices"):
        op.drop_column("artifact_owner_choices", "owner_only")
    if _has_table("project_selections"):
        op.drop_table("project_selections")
    if _has_table("project_access"):
        op.drop_table("project_access")
