"""Remember how the user selected a tray send's recipient and instruction."""

import sqlalchemy as sa
from alembic import op

revision = "1db8f02854ac"
down_revision = "db28220a71ff"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for name, default in (("recipient_kind", "writer"), ("recipient_reason", "wrote_page"), ("intent", "discuss")):
        op.add_column("library_tray_sends", sa.Column(name, sa.String(), nullable=False, server_default=default))
    for name in ("summary", "writer_context", "engine_instruction_id", "transfer_attempt_id"):
        op.add_column("library_tray_sends", sa.Column(name, sa.String(), nullable=True))


def downgrade() -> None:
    for name in ("transfer_attempt_id", "engine_instruction_id", "writer_context", "summary", "intent",
                 "recipient_reason", "recipient_kind"):
        op.drop_column("library_tray_sends", name)
