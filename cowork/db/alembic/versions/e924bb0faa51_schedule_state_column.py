"""schedules: one state column in place of enabled and three timestamps

A schedule's state was read from `enabled`, `paused_at`, `auto_paused_at` and
`missed_at`, in that order of precedence, and changed by a dozen writers that
each had to keep them consistent. It is now one `state` column, changed only
through cowork.schedule_lifecycle, and `state_changed_at` says when it entered
that state.

Each row gets the state it showed before: auto-paused, paused, missed, done
(a disabled one-off) or paused (a disabled recurring task), else active.

Revision ID: e924bb0faa51
Revises: c33e840ac409
"""
from alembic import op
import sqlalchemy as sa

revision = "e924bb0faa51"
down_revision = "c33e840ac409"
branch_labels = None
depends_on = None

_STATES = "'active', 'paused', 'auto_paused', 'missed', 'done', 'disabled'"
_OLD = ("enabled", "paused_at", "auto_paused_at", "missed_at")


def _open_transaction() -> None:
    # pysqlite starts its transaction at the first INSERT or UPDATE, not at
    # DDL. A table rebuild that runs first would commit on its own and stay
    # behind as _alembic_tmp_schedules if a later step rolls the run back.
    op.execute("UPDATE schedules SET cadence = cadence WHERE 1 = 0")


def upgrade() -> None:
    _open_transaction()
    # Guarded per object: a database first built from the models already has
    # the new columns and none of the old.
    existing = {c["name"] for c in sa.inspect(op.get_bind()).get_columns("schedules")}
    if "state" not in existing:
        with op.batch_alter_table("schedules") as batch:
            batch.add_column(sa.Column("state", sa.String(length=16), nullable=False, server_default="active"))
            batch.add_column(sa.Column("state_changed_at", sa.DateTime(timezone=True), nullable=True))
    if not set(_OLD) <= existing:
        return

    schedules = sa.table(
        "schedules",
        sa.column("cadence", sa.String()),
        sa.column("enabled", sa.Boolean()),
        sa.column("paused_at", sa.DateTime(timezone=True)),
        sa.column("auto_paused_at", sa.DateTime(timezone=True)),
        sa.column("missed_at", sa.DateTime(timezone=True)),
        sa.column("modified_at", sa.DateTime(timezone=True)),
        sa.column("state", sa.String()),
        sa.column("state_changed_at", sa.DateTime(timezone=True)),
    )
    c = schedules.c
    op.execute(schedules.update().values(
        state=sa.case(
            (c.auto_paused_at.is_not(None), "auto_paused"),
            (c.paused_at.is_not(None), "paused"),
            (c.missed_at.is_not(None), "missed"),
            (sa.and_(c.enabled == sa.false(), c.cadence == "once"), "done"),
            (c.enabled == sa.false(), "paused"),
            else_="active",
        ),
        state_changed_at=sa.func.coalesce(c.auto_paused_at, c.paused_at, c.missed_at, c.modified_at),
    ))
    checks = {c["name"] for c in sa.inspect(op.get_bind()).get_check_constraints("schedules")}
    with op.batch_alter_table("schedules") as batch:
        for name in _OLD:
            batch.drop_column(name)
        if "ck_schedules_state" not in checks:
            batch.create_check_constraint("ck_schedules_state", f"state IN ({_STATES})")


def downgrade() -> None:
    _open_transaction()
    with op.batch_alter_table("schedules") as batch:
        batch.add_column(sa.Column("enabled", sa.Boolean(), nullable=False, server_default=sa.true()))
        batch.add_column(sa.Column("paused_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("auto_paused_at", sa.DateTime(timezone=True), nullable=True))
        batch.add_column(sa.Column("missed_at", sa.DateTime(timezone=True), nullable=True))

    schedules = sa.table(
        "schedules",
        sa.column("enabled", sa.Boolean()),
        sa.column("paused_at", sa.DateTime(timezone=True)),
        sa.column("auto_paused_at", sa.DateTime(timezone=True)),
        sa.column("missed_at", sa.DateTime(timezone=True)),
        sa.column("state", sa.String()),
        sa.column("state_changed_at", sa.DateTime(timezone=True)),
    )
    c = schedules.c
    since = sa.func.coalesce(c.state_changed_at, sa.func.now())
    op.execute(schedules.update().values(
        enabled=c.state == "active",
        paused_at=sa.case((c.state == "paused", since), else_=None),
        auto_paused_at=sa.case((c.state == "auto_paused", since), else_=None),
        missed_at=sa.case((c.state == "missed", since), else_=None),
    ))
    with op.batch_alter_table("schedules") as batch:
        batch.drop_constraint("ck_schedules_state", type_="check")
        batch.drop_column("state_changed_at")
        batch.drop_column("state")
