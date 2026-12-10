"""Remember the source and ordering of the current Factory catalog.

Revision ID: b724e18a53c9
Revises: 91bd1ee9a734
"""

import json
from datetime import datetime
from importlib.resources import files

import sqlalchemy as sa
from alembic import op

revision = "b724e18a53c9"
down_revision = "91bd1ee9a734"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("factory_price_catalog", sa.Column("publication_time", sa.BigInteger(), nullable=True))
    op.add_column("factory_price_catalog", sa.Column("accepted_aliases", sa.JSON(), nullable=False, server_default="{}"))
    connection = op.get_bind()
    catalog = sa.table(
        "factory_price_catalog",
        sa.column("observed_at", sa.DateTime()),
        sa.column("publication_time", sa.BigInteger()),
        sa.column("active_price_ids", sa.JSON()),
        sa.column("accepted_aliases", sa.JSON()),
    )
    previous = connection.execute(sa.select(catalog.c.observed_at, catalog.c.active_price_ids)).one_or_none()
    if previous is None:
        return

    # 91bd1ee9a734 always seeded this date. Only a successful live refresh
    # could advance it, even when that refresh changed no prices.
    if previous.observed_at != datetime(2026, 12, 2):
        connection.execute(catalog.update().values(publication_time=0))
        return

    # Restore the original bundle's routing metadata. An installation that
    # skips straight to a newer bundle imports that bundle at startup if
    # this dated asset no longer ships. Never infer spellings for live rows.
    snapshot = files("cowork.factory").joinpath("model-policy-2026-12-02.json")
    if not snapshot.is_file():
        return
    with snapshot.open("rb") as source:
        models = json.load(source)["models"]
    prices = sa.table("factory_price_entries", sa.column("alias"), sa.column("id"))
    ids = dict(connection.execute(
        sa.select(prices.c.alias, prices.c.id).where(prices.c.id.in_(previous.active_price_ids))
    ).all())
    spellings = {
        alias: model["accepted_aliases"]
        for alias, model in models.items() if alias in ids and model.get("accepted_aliases")
    }
    ordered_ids = [ids[alias] for alias in models if alias in ids]
    if len(ordered_ids) != len(previous.active_price_ids):
        ordered_ids = previous.active_price_ids
    connection.execute(catalog.update().values(accepted_aliases=spellings, active_price_ids=ordered_ids))


def downgrade() -> None:
    op.drop_column("factory_price_catalog", "accepted_aliases")
    op.drop_column("factory_price_catalog", "publication_time")
