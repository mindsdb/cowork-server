"""Use Claude Code family aliases for rows that still match the shipped picks."""

from alembic import op

revision = "ea6485dd20af"
down_revision = "feac0d64feaf"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Freeze the old picks here. Personal and project rows have no edit history,
    # so a saved copy of every shipped field follows the family too.
    op.execute("""
        WITH shipped(kind, family, effort, ultracode, mode) AS (VALUES
            ('feature',      'opus',   'high',   0, 'manual'),
            ('small_fix',    'sonnet', 'medium', 0, 'manual'),
            ('debug',        'opus',   'xhigh',  0, 'manual'),
            ('pr_fix',       'opus',   'high',   0, 'manual'),
            ('refactor',     'opus',   'high',   0, 'manual'),
            ('docs',         'sonnet', 'low',    0, 'auto'),
            ('security',     'opus',   'max',    0, 'manual'),
            ('ops',          'sonnet', 'medium', 0, 'manual'),
            ('architecture', 'opus',   'xhigh',  1, 'manual')
        )
        UPDATE factory_kind_of_work_picks AS pick SET model = shipped.family
        FROM shipped
        WHERE pick.work_kind = shipped.kind
          AND pick.harness = 'claude_code'
          AND pick.launch_mode = 'own_login'
          AND pick.model = 'claude-' || shipped.family || '-5-5'
          AND pick.effort = shipped.effort
          AND pick.ultracode = shipped.ultracode
          AND pick.mode = shipped.mode
    """)


def downgrade() -> None:
    # The previous launcher accepts aliases. A later explicit alias cannot be
    # distinguished from one written here, so leave both choices intact.
    pass
