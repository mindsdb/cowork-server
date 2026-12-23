"""settings scope split

Replace the global UNIQUE(settings.key) with per-scope uniqueness: one row per
key for the deployment (scope NULL), per org, and per (org, user). init created
BOTH a table-level UNIQUE(key) AND a unique index; both go (SQLite via batch
rebuild, Postgres via drop_constraint). A CHECK pins the valid row shapes.
Downgrade restores UNIQUE(key) but preflights duplicates and aborts (schema
intact) if un-splitting is impossible.

Revision ID: c8e1a4f7b2d9
Revises: b3d7f1a9c5e2
Create Date: 2026-08-05 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

from cowork.db.model_built_store import to_add, to_drop


# revision identifiers, used by Alembic.
revision: str = "c8e1a4f7b2d9"
down_revision: Union[str, Sequence[str], None] = "b3d7f1a9c5e2"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

# The three valid row shapes. Kept identical to Setting.__table_args__.
_SHAPE_CHECK = (
    "(scope IS NULL AND org_id IS NULL AND user_id IS NULL) OR "
    "(scope = 'org' AND org_id IS NOT NULL AND user_id IS NULL) OR "
    "(scope = 'user' AND org_id IS NOT NULL AND user_id IS NOT NULL)"
)


def _key_unique_constraint(bind) -> tuple[bool, str | None]:
    """(exists, reflected_name) for the table-level UNIQUE(key) init created.
    On SQLite an unnamed constraint reflects with name=None but still exists."""
    for uc in sa.inspect(bind).get_unique_constraints("settings"):
        if uc["column_names"] == ["key"]:
            return True, uc["name"]
    return False, None


def _indexes(bind) -> set[str]:
    return {index["name"] for index in sa.inspect(bind).get_indexes("settings")}


def _has_shape_check(bind) -> bool:
    return any(
        check["name"] == "ck_settings_scope_shape" for check in sa.inspect(bind).get_check_constraints("settings")
    )


def _create_partial_unique_index(*, bind, name: str, columns: list[str], where: str) -> None:
    if not to_add(present=name in _indexes(bind)):
        return
    op.create_index(
        name, "settings", columns, unique=True, sqlite_where=sa.text(where), postgresql_where=sa.text(where)
    )


def upgrade() -> None:
    """Upgrade schema.

    A database first built from the models already has the CHECK, the plain
    lookup index and the three partial uniques, and never had the table-level
    UNIQUE(key): its upgrade skips those steps (to_add, to_drop).
    """
    bind = op.get_bind()
    # Old unique index goes first (both dialects).
    if to_drop(present="ix_settings_key" in _indexes(bind)):
        op.drop_index("ix_settings_key", table_name="settings")

    # Drop the table-level UNIQUE(key) constraint and add the CHECK, each
    # only where the table needs it.
    has_key_uc, uq_name = _key_unique_constraint(bind)
    add_shape_check = to_add(present=_has_shape_check(bind))
    if bind.dialect.name == "sqlite":
        if has_key_uc or add_shape_check:
            # init's UNIQUE(key) is unnamed (reflects as name=None); a naming
            # convention lets batch drop it by alembic's default uq_<table>_<col>.
            naming = {"uq": "uq_%(table_name)s_%(column_0_name)s"}
            with op.batch_alter_table("settings", schema=None, naming_convention=naming) as batch:
                if has_key_uc:
                    batch.drop_constraint("uq_settings_key", type_="unique")
                if add_shape_check:
                    batch.create_check_constraint("ck_settings_scope_shape", _SHAPE_CHECK)
    else:
        if has_key_uc:
            op.drop_constraint(uq_name or "settings_key_key", "settings", type_="unique")
        if add_shape_check:
            op.create_check_constraint("ck_settings_scope_shape", "settings", _SHAPE_CHECK)

    # Plain lookup index (reads resolve by key) + the three partial uniques.
    op.create_index("ix_settings_key", "settings", ["key"], unique=False)
    _create_partial_unique_index(bind=bind, name="uq_settings_key_global", columns=["key"], where="scope IS NULL")
    _create_partial_unique_index(
        bind=bind, name="uq_settings_key_org", columns=["key", "org_id"], where="scope = 'org'"
    )
    _create_partial_unique_index(
        bind=bind, name="uq_settings_key_user", columns=["key", "org_id", "user_id"], where="scope = 'user'"
    )


def downgrade() -> None:
    """Downgrade schema. Preflights duplicate keys and aborts (schema intact)
    before dropping anything if restoring UNIQUE(key) is impossible."""
    bind = op.get_bind()
    dupes = bind.exec_driver_sql(
        "SELECT key FROM settings GROUP BY key HAVING COUNT(*) > 1"
    ).fetchall()
    if dupes:
        raise RuntimeError(
            f"cannot downgrade settings scope split: {len(dupes)} key(s) have "
            "per-scope rows that would violate UNIQUE(key); consolidate first. "
            "Nothing was changed."
        )

    op.drop_index("uq_settings_key_user", table_name="settings")
    op.drop_index("uq_settings_key_org", table_name="settings")
    op.drop_index("uq_settings_key_global", table_name="settings")
    op.drop_index("ix_settings_key", table_name="settings")

    if bind.dialect.name == "sqlite":
        with op.batch_alter_table("settings", schema=None) as batch:
            batch.drop_constraint("ck_settings_scope_shape", type_="check")
            batch.create_unique_constraint("uq_settings_key", ["key"])
    else:
        op.drop_constraint("ck_settings_scope_shape", "settings", type_="check")
        op.create_unique_constraint("settings_key_key", "settings", ["key"])

    op.create_index("ix_settings_key", "settings", ["key"], unique=True)
