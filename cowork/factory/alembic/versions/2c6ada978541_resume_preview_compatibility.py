"""Upgrade stores that had already exercised the resume-note preview before mail merged."""

import sqlalchemy as sa
from alembic import op

revision = "2c6ada978541"
down_revision = "b96fb76fa81a"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # The preview already has note_continuation. Its stamp can predate lifecycle, mail, and per-kind seeds.
    script = op.get_context().script
    script.get_revision("c9df607abc41").module.upgrade()
    schema = sa.inspect(op.get_bind())
    for source, table, marker in (
        ("7e41c2a9d5f3", "factory_kind_of_work_seeds", "kinds"),
        ("b2c94ae75fd1", "factory_hosted_tabs", "bypass_available"),
        ("94b07d8f1ce2", "factory_hosted_tabs", "claude_config_dir"),
        ("d1a76f53be90", "factory_send_records", "mail_ids"),
    ):
        if marker not in {column["name"] for column in schema.get_columns(table)}:
            script.get_revision(source).module.upgrade()


def downgrade() -> None:
    """The canonical parent already includes these revisions."""
