"""Preserve the original recipient when unread peer mail moves to a successor."""

from itertools import groupby
from operator import itemgetter

import sqlalchemy as sa
from alembic import op

revision = "937ea2d4569c"
down_revision = "4d72b9ea6f31"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_mail", sa.Column("original_to_session", sa.String(255), nullable=True))
    op.add_column("factory_mail", sa.Column("prior_wake_session", sa.String(255), nullable=True))
    op.create_index("ix_factory_mail_history_original", "factory_mail",
                    ["user_id", "project_id", "original_to_session", "created_at", "id"],
                    sqlite_where=sa.text("kind IN ('mail', 'peer_message') AND to_session <> 'user' AND original_to_session IS NOT NULL"))
    # Earlier sidecars published the successor and left outstanding peer mail at the predecessor.
    # Follow only committed handoffs in the same project, including a chain spanning several upgrades.
    db = op.get_bind()
    handoffs = db.execute(sa.text("""
        SELECT user_id, project_id, json_extract(note_continuation, '$.target_session_id'), launch_session_id
        FROM asks
        WHERE go_used_at IS NOT NULL AND launch_session_id IS NOT NULL
          AND json_extract(note_continuation, '$.replacement_ask_id') IS NOT NULL
          AND json_extract(note_continuation, '$.target_session_id') IS NOT NULL
        ORDER BY user_id, project_id
    """))
    for (owner, project), group in groupby(handoffs, itemgetter(0, 1)):
        successors = {previous: following for _, _, previous, following in group}
        for previous in successors:
            following = successors[previous]
            seen = {previous}
            while following in successors and following not in seen:
                seen.add(following)
                following = successors[following]
            if following in seen:
                continue
            for intermediate in seen:
                successors[intermediate] = following
            scope = dict(owner=owner, project=project, previous=previous, following=following)
            transferred = db.execute(sa.text("""
                UPDATE factory_mail
                SET original_to_session = to_session,
                    prior_wake_session = CASE WHEN announced_at IS NOT NULL THEN to_session END,
                    to_session = :following
                WHERE user_id = :owner AND project_id = :project AND to_session = :previous
                  AND kind IN ('mail', 'peer_message') AND read_at IS NULL
            """), scope)
            if transferred.rowcount:
                # The existing legacy-projection reader recomputes unread and held counters from this mailbox.
                # The old recipient has no remaining peer mail to hold. Keep the successor's existing holds.
                db.execute(sa.text("""
                    UPDATE factory_session_rows
                    SET projection = CASE WHEN session_id = :previous
                                          THEN json_remove(projection, '$.unread_mail', '$.mail_holds')
                                          ELSE json_remove(projection, '$.unread_mail') END
                    WHERE user_id = :owner AND project_id = :project AND session_id IN (:previous, :following)
                """), scope)


def downgrade() -> None:
    op.execute("""
        UPDATE factory_session_rows SET projection = json_remove(projection, '$.unread_mail')
        WHERE (user_id, project_id, session_id) IN (
            SELECT user_id, project_id, to_session FROM factory_mail WHERE original_to_session IS NOT NULL AND read_at IS NULL
            UNION
            SELECT user_id, project_id, original_to_session FROM factory_mail WHERE original_to_session IS NOT NULL AND read_at IS NULL
        )
    """)
    op.execute("UPDATE factory_mail SET to_session = original_to_session WHERE original_to_session IS NOT NULL")
    op.drop_index("ix_factory_mail_history_original", table_name="factory_mail")
    op.drop_column("factory_mail", "prior_wake_session")
    op.drop_column("factory_mail", "original_to_session")
