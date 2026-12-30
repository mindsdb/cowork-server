"""each person's built-in project reads as "My workspace" (ENG-5823)

A person's own built-in project (``projects.name`` ``_general-<id>``) read as
"General", the same as the org's General everyone sees, so people couldn't
tell which one they were working in. It now reads as "My workspace". Only
the label changes: the slug, and so the folder, stay. A label of "Personal"
(an earlier name for it) is renamed too. A built-in project its person
already renamed to anything else keeps its name; the org's General
(``general``) is left alone.

The downgrade gives the label "General" back to the built-in projects that
read "My workspace".

Revision ID: e5823c4d9a1f
Revises: a1c9e5766b24
Create Date: 2026-12-18 00:00:00.000000

"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "e5823c4d9a1f"
down_revision: Union[str, Sequence[str], None] = "a1c9e5766b24"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# `_` is a LIKE wildcard, so the prefix's own underscore is escaped.
_BUILTIN = "name LIKE '!_general-%' ESCAPE '!'"


def upgrade() -> None:
    op.execute(
        sa.text(
            "UPDATE projects SET display_name = 'My workspace' "
            f"WHERE {_BUILTIN} AND (display_name IS NULL OR display_name IN ('General', 'Personal'))"
        )
    )


def downgrade() -> None:
    op.execute(
        sa.text(f"UPDATE projects SET display_name = 'General' WHERE {_BUILTIN} AND display_name = 'My workspace'")
    )
