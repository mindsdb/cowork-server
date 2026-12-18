"""Per-person sharing roles for projects and skills (ENG-5283)

Adds ``org_role``, ``team_roles`` and ``user_roles`` to ``project_access``
and ``skill_access``: each principal's role (cowork.services.sharing_contract
.ShareRole) beside the audience the row already holds. Every existing
principal keeps what it could do before:

- a project's people, teams and everyone are ``editor``;
- a skill's people are ``viewer``, its teams ``editor``, and everyone
  ``viewer`` (changing a skill shared with everyone still takes
  ``skills.write_org``). A skill shared with everyone as well as with teams
  was changed only with ``skills.write_org``, never by being in one of its
  teams, so its teams are ``viewer``.

Each step is skipped where a database created from the models has the
columns, and the backfill runs only where this migration added them. The
downgrade drops the columns, and with them every role: the older server
reads each audience as it did before.

Revision ID: e5283a1b2c3d
Revises: b4e7d1a9c3f2
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "e5283a1b2c3d"
down_revision: Union[str, Sequence[str], None] = "b4e7d1a9c3f2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

VIEWER = "viewer"
EDITOR = "editor"
# Each table's role for (everyone, a team, a person) before roles existed.
_ROLES_BEFORE = {
    "project_access": (EDITOR, EDITOR, EDITOR),
    "skill_access": (VIEWER, EDITOR, VIEWER),
}
# A team's role on a row shared with everyone too, where it differs.
_TEAM_ROLE_BESIDE_EVERYONE = {"skill_access": VIEWER}
_ROLE_COLUMNS = ("org_role", "team_roles", "user_roles")


def _columns(table: str) -> set[str]:
    return {column["name"] for column in sa.inspect(op.get_bind()).get_columns(table)}


def _has_table(name: str) -> bool:
    return name in sa.inspect(op.get_bind()).get_table_names()


def _ids(value) -> list[str]:
    """A JSON list column's ids, however the driver hands it back."""
    if isinstance(value, str):
        import json

        try:
            value = json.loads(value)
        except ValueError:
            return []
    return [str(v) for v in value or [] if str(v).strip()]


def _backfill(table: str) -> None:
    org_role, team_role, user_role = _ROLES_BEFORE[table]
    rows = sa.table(
        table,
        sa.column("id", sa.Uuid()),
        sa.column("org_allowed", sa.Boolean()),
        sa.column("allowed_team_ids", sa.JSON()),
        sa.column("allowed_user_ids", sa.JSON()),
        sa.column("org_role", sa.String()),
        sa.column("team_roles", sa.JSON()),
        sa.column("user_roles", sa.JSON()),
    )
    bind = op.get_bind()
    query = sa.select(rows.c.id, rows.c.org_allowed, rows.c.allowed_team_ids, rows.c.allowed_user_ids)
    for row in bind.execute(query).all():
        teams_role = _TEAM_ROLE_BESIDE_EVERYONE.get(table, team_role) if row.org_allowed else team_role
        bind.execute(
            rows.update()
            .where(rows.c.id == row.id)
            .values(
                org_role=org_role,
                team_roles={team: teams_role for team in _ids(row.allowed_team_ids)},
                user_roles={user: user_role for user in _ids(row.allowed_user_ids)},
            )
        )


def upgrade() -> None:
    for table, (org_role, _team, _user) in _ROLES_BEFORE.items():
        if not _has_table(table):
            continue
        existing = _columns(table)
        if set(_ROLE_COLUMNS) <= existing:
            continue
        # Plain add_column, never batch_alter_table: batch mode rebuilds the
        # table on SQLite and loses its partial unique index.
        if "org_role" not in existing:
            op.add_column(
                table, sa.Column("org_role", sa.String(length=16), nullable=False, server_default=org_role)
            )
        for name in ("team_roles", "user_roles"):
            if name not in existing:
                op.add_column(table, sa.Column(name, sa.JSON(), nullable=False, server_default="{}"))
        _backfill(table)


def downgrade() -> None:
    # Plain drops: SQLite drops a column in place, so a downgrade that fails
    # part way leaves no copied table behind.
    for table in _ROLES_BEFORE:
        if not _has_table(table):
            continue
        existing = _columns(table)
        for name in reversed(_ROLE_COLUMNS):
            if name in existing:
                op.drop_column(table, name)
