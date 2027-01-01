"""Reconcile every outstanding Codex completion, including exports received during hook coverage."""

import sqlalchemy as sa
from alembic import op

revision = "6a83ec5d4192"
down_revision = "1eba17b9e5f5"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_conversation_records", sa.Column("codex_usage_only", sa.Boolean(), nullable=False, server_default="0"))
    op.add_column("factory_codex_observations", sa.Column("match_from", sa.DateTime(timezone=True)))
    op.execute("""
        UPDATE factory_codex_observations AS h SET match_from =
          CASE WHEN json_extract(h.payload, '$.latency_ms') IS NULL THEN c.began_at
               ELSE max(c.began_at, replace(replace(json_extract(h.payload, '$.began_at'), 'T', ' '), 'Z', '')) END
        FROM factory_turn_clocks AS c
        WHERE h.source = 'hook' AND NOT h.matched AND c.session_id = h.session_id
          AND c.turn_index = json_extract(h.payload, '$.turn_index')
    """)
    op.execute("""
        UPDATE factory_codex_observations SET due_at = CURRENT_TIMESTAMP
        WHERE source = 'completion' AND NOT matched AND due_at IS NULL
          AND NOT coalesce(json_extract(payload, '$.submitted'), 0)
    """)


def downgrade() -> None:
    if op.get_bind().scalar(sa.text("SELECT 1 FROM factory_conversation_records WHERE codex_usage_only LIMIT 1")):
        raise RuntimeError("The previous schema cannot distinguish usage-only Codex threads from active conversations.")
    op.drop_column("factory_codex_observations", "match_from")
    op.drop_column("factory_conversation_records", "codex_usage_only")
