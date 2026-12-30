"""An upgrade of a store that was first built from the models.

Such a store has no ``alembic_version`` table, yet it already holds what the
later revisions make. Startup refuses it unless the launch asks for it to be
upgraded in place (cowork/db/data_store_refusal.py). On that one run,
run_schema_migrations sets MODEL_BUILT_STORE_ATTRIBUTE on the Alembic config,
and the revisions that create, add or drop ask to_add and to_drop first, so
each one makes only what the store lacks.

On every other run both answer "yes" whatever the database holds. A stamped
database whose schema is not what its revision left fails on the revision's
own statement, as it always has.
"""

from alembic import op

#: Set to True on the Alembic config's ``attributes`` for the one upgrade of a
#: store that was first built from the models.
MODEL_BUILT_STORE_ATTRIBUTE = "model_built_store"


def upgrading_model_built_store() -> bool:
    """Whether the running upgrade is the one of a store built from the models."""
    config = op.get_context().config
    return config is not None and config.attributes.get(MODEL_BUILT_STORE_ATTRIBUTE) is True


def to_add(*, present: bool) -> bool:
    """Whether a revision makes a table, column, index or constraint: always,
    except that the upgrade of a model-built store skips one already *present*."""
    return not (present and upgrading_model_built_store())


def to_drop(*, present: bool) -> bool:
    """Whether a revision drops an index or constraint: always, except that
    the upgrade of a model-built store skips one that was never *present*."""
    return present or not upgrading_model_built_store()
