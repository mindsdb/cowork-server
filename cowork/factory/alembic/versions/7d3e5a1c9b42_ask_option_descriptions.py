"""Store each ask question's options as a label and the agent's description of it."""

import sqlalchemy as sa
from alembic import op

revision = "7d3e5a1c9b42"
down_revision = "fa5d1dbf79d3"
branch_labels = None
depends_on = None

_asks = sa.table("asks", sa.column("ask_id", sa.String()), sa.column("questions", sa.JSON()))


def _rewrite(change) -> None:
    bind = op.get_bind()
    for ask_id, questions in bind.execute(sa.select(_asks.c.ask_id, _asks.c.questions)).all():
        if not any(question.get("options") for question in questions):
            continue
        rewritten = [{**question, "options": [change(option) for option in question.get("options", [])]}
                     for question in questions]
        bind.execute(_asks.update().where(_asks.c.ask_id == ask_id).values(questions=rewritten))


def upgrade() -> None:
    _rewrite(lambda option: {"label": option, "description": None} if isinstance(option, str) else option)


def downgrade() -> None:
    _rewrite(lambda option: option["label"] if isinstance(option, dict) else option)
