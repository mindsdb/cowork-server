"""Record Codex attempts even when only their conversation is known."""

import sqlalchemy as sa
from alembic import op

revision = "14dc156a87b0"
down_revision = ("3c9ec1715df6", "9137e8a10e7d", "937ea2d4569c", "db28220a71ff", "ef7e5a025404", "f9e99f7715f4")
branch_labels = None
depends_on = None

REQUESTS = "factory_request_records"
CONVERSATIONS = "factory_conversation_records"
OBSERVATIONS = "factory_codex_observations"
GAPS = "factory_codex_telemetry_gaps"


def _session_key() -> sa.Column:
    return sa.Column("session_id", sa.String(), sa.ForeignKey("factory_session_records.session_id", ondelete="CASCADE"),
                     primary_key=True)


def upgrade() -> None:
    with op.batch_alter_table(REQUESTS) as batch:
        batch.alter_column("turn_index", existing_type=sa.Integer(), nullable=True)
        batch.add_column(sa.Column("kind", sa.String()))
        batch.add_column(sa.Column("price_source_url", sa.String()))
        batch.add_column(sa.Column("price_effective_from", sa.Date()))

    for name, type_ in (("usd_priced", sa.BigInteger()), ("unpriced_requests", sa.Integer()),
                        ("unattributed_requests", sa.Integer()), ("has_codex_measurements", sa.Boolean())):
        op.add_column(CONVERSATIONS, sa.Column(name, type_, server_default="0", nullable=False))
    op.execute("""
        WITH totals AS (
            SELECT session_id, conversation_index, COALESCE(SUM(usd_list), 0) AS priced,
                   COUNT(*) - COUNT(usd_list) AS unpriced
            FROM factory_request_records GROUP BY session_id, conversation_index
        )
        UPDATE factory_conversation_records AS c SET usd_priced = totals.priced, unpriced_requests = totals.unpriced
        FROM totals WHERE c.session_id = totals.session_id AND c."index" = totals.conversation_index
    """)

    op.create_table(
        OBSERVATIONS,
        _session_key(),
        sa.Column("launch_seq", sa.Integer(), primary_key=True),
        sa.Column("observation_id", sa.String(), primary_key=True),
        sa.Column("source", sa.String(), nullable=False),
        sa.Column("thread_id", sa.String(), nullable=False),
        sa.Column("counts_key", sa.String()),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("due_at", sa.DateTime(timezone=True)),
        sa.Column("matched", sa.Boolean(), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
    )
    op.create_index("ix_factory_codex_pair", OBSERVATIONS,
                    ["session_id", "launch_seq", "thread_id", "counts_key", "source", "matched", "at"])
    op.create_index("ix_factory_codex_due", OBSERVATIONS, ["due_at"], sqlite_where=sa.text("due_at IS NOT NULL"))
    op.create_table(GAPS, _session_key(), sa.Column("launch_seq", sa.Integer(), nullable=False),
                    sa.Column("due_at", sa.DateTime(timezone=True)))
    op.create_index("ix_factory_codex_gap_due", GAPS, ["due_at"], sqlite_where=sa.text("due_at IS NOT NULL"))


def downgrade() -> None:
    db = op.get_bind()
    if db.scalar(sa.text("SELECT 1 FROM factory_request_records WHERE turn_index IS NULL LIMIT 1")):
        raise RuntimeError("The previous schema cannot store a request without a user turn.")
    if db.scalar(sa.text("""
        SELECT EXISTS (
            SELECT 1 FROM factory_pending_requests WHERE json_extract(payload, '$.route') = 'codex_own_sign_in'
        ) OR EXISTS (
            SELECT 1 FROM factory_codex_observations
            WHERE due_at IS NOT NULL OR (NOT matched AND (
                source = 'vendor' OR (source = 'completion' AND NOT coalesce(json_extract(payload, '$.submitted'), 0))
            ))
        ) OR EXISTS (
            SELECT 1 FROM factory_turn_clocks WHERE opened_by = 'compaction' AND ended_at IS NULL
        )
    """)):
        raise RuntimeError("The previous build cannot settle pending Codex measurements. "
                           "Finish settlement or restore a pre-upgrade backup before downgrading.")
    op.drop_table(GAPS)
    op.drop_table(OBSERVATIONS)
    for name in ("has_codex_measurements", "unattributed_requests", "unpriced_requests", "usd_priced"):
        op.drop_column(CONVERSATIONS, name)
    with op.batch_alter_table(REQUESTS) as batch:
        batch.alter_column("turn_index", existing_type=sa.Integer(), nullable=False)
        batch.drop_column("kind")
        batch.drop_column("price_source_url")
        batch.drop_column("price_effective_from")
