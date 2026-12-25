"""The factory: the server side a factory run drives.

Its API router (``cowork.factory.router``) mounts at ``/api/v1/factory``.

Its storage lives inside ``cowork.db``. Factory tables live on their own
Alembic lineage (``cowork.factory.alembic``, version table
``alembic_version_factory``), which migrates after the app's chain at every
start, behind a ``VACUUM INTO`` backup (``cowork.factory.start``). Factory
writes go through one connection that opens each transaction with
``BEGIN IMMEDIATE`` (``cowork.factory.write_path``). Every connection that the
factory's write path opens runs the same pragmas as the app's engine, and
the migration steps run them with foreign keys off
(``cowork.factory.connection_rules``).

The app's code reaches this package only through short hooks: in
``cowork.server.lifespan``, which refuses newer data before anything opens the
database read-write, ``cowork.dev_setup.run_dev_setup``, the app's ``cowork/db/alembic/env.py``,
which keeps the factory's tables out of its autogenerate
(``cowork.factory.autogenerate``), ``cowork.api.v1.router``, which mounts the
factory router, and ``cowork.cli.main``, which drops a dev run's launch values
(``cowork.factory.environment``).

The package holds no imports, so a module here that loads early at startup
pulls in only what it imports itself.
"""
