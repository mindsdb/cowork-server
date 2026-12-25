"""Give each kept hook timing its owner and its harness, and keep the moment a
Codex tab's telemetry gap fired.

Each account's usage summary then counts its own hooks, per harness, and the
account's Delete all records removes them. The rows written before this
revision name neither, and no account's summary may count another account's
hooks, so the upgrade deletes them. The downgrade keeps the rows, without
their owner and harness.

A gap's ``due_at`` stays once its timer fires, and ``fired`` marks the fire,
so a day's telemetry state never reads a warning that began on a later day.
A gap that fired before this revision kept no moment, so the upgrade dates it
at the upgrade. The downgrade empties the fired gaps' ``due_at`` again.
"""

from datetime import UTC, datetime

import sqlalchemy as sa
from alembic import op

revision = "9bf248d8e84c"
down_revision = "5aa32511ba41"
branch_labels = None
depends_on = None

TABLE = "factory_hook_timings"
GAPS = "factory_codex_telemetry_gaps"
GAP_DUE_INDEX = "ix_factory_codex_gap_due"
_gaps = sa.table(GAPS, sa.column("due_at", sa.DateTime(timezone=True)), sa.column("fired", sa.Boolean()))


def upgrade() -> None:
    op.execute(f"DELETE FROM {TABLE}")
    op.drop_index("ix_factory_hook_timings_received_at", table_name=TABLE)
    with op.batch_alter_table(TABLE, recreate="always") as batch:
        batch.add_column(sa.Column("user_id", sa.String(), nullable=False))
        batch.add_column(sa.Column("harness", sa.String(), nullable=False))
        batch.create_check_constraint("ck_factory_hook_timings_harness", "harness IN ('claude_code', 'codex_tab')")
    op.create_index("ix_factory_hook_timings_user_received_at", TABLE, ["user_id", "received_at"])

    op.drop_index(GAP_DUE_INDEX, table_name=GAPS)
    op.add_column(GAPS, sa.Column("fired", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.execute(_gaps.update().where(_gaps.c.due_at.is_(None)).values(due_at=datetime.now(UTC), fired=True))
    with op.batch_alter_table(GAPS, recreate="always") as batch:
        batch.alter_column("due_at", existing_type=sa.DateTime(timezone=True), nullable=False)
    op.create_index(GAP_DUE_INDEX, GAPS, ["due_at"], sqlite_where=sa.text("fired = 0"))


def downgrade() -> None:
    op.drop_index(GAP_DUE_INDEX, table_name=GAPS)
    with op.batch_alter_table(GAPS, recreate="always") as batch:
        batch.alter_column("due_at", existing_type=sa.DateTime(timezone=True), nullable=True)
    op.execute(_gaps.update().where(_gaps.c.fired).values(due_at=None))
    with op.batch_alter_table(GAPS, recreate="always") as batch:
        batch.drop_column("fired")
    op.create_index(GAP_DUE_INDEX, GAPS, ["due_at"], sqlite_where=sa.text("due_at IS NOT NULL"))

    op.drop_index("ix_factory_hook_timings_user_received_at", table_name=TABLE)
    with op.batch_alter_table(TABLE, recreate="always") as batch:
        batch.drop_constraint("ck_factory_hook_timings_harness", type_="check")
        batch.drop_column("harness")
        batch.drop_column("user_id")
    op.create_index("ix_factory_hook_timings_received_at", TABLE, ["received_at"])
