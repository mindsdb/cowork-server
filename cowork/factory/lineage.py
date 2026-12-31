"""The factory's Alembic lineage: its script folder, its version table, and
the migration step that runs it after the app's chain."""

import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlmodel import col

from cowork.db.migration_scripts import migration_script
from cowork.factory.connection_rules import migration_engine
from cowork.factory.dialect import is_postgresql_uri
from cowork.factory.foreign_keys import check_foreign_keys
from cowork.factory.models import FactoryLineageCommit
from cowork.factory.postgres_lineage import run_factory_postgres_migrations

FACTORY_VERSION_TABLE = "alembic_version_factory"
#: Read at call time, so a test can point the lineage at a copy that holds
#: revisions of its own.
FACTORY_SCRIPT_LOCATION = Path(__file__).resolve().parent / "alembic"
#: ``config.attributes`` key of the list ``env.py`` appends each applied
#: revision to, so a failure can name the revision that didn't apply.
APPLIED_REVISIONS_KEY = "factory_applied_revisions"

UNKNOWN_COMMIT = "unknown"
_COMMIT_SHAPE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
#: The folder that holds the ``cowork`` package: the checkout on a dev's Mac.
_CHECKOUT = Path(__file__).resolve().parents[2]


class CheckoutHead(NamedTuple):
    """What a checkout's ``HEAD`` names, read from its git files."""

    #: HEAD's full ref name, such as ``refs/heads/factory-m0``; ``None`` when
    #: HEAD is detached.
    ref: str | None
    #: The commit HEAD names: 40 lowercase hex digits, or 64 in a SHA-256
    #: repository.
    commit: str


class CheckoutUnreadable(Exception):
    """The folder holds a ``.git``, but no commit could be read from it."""


class FactoryMigrationFailed(RuntimeError):
    """A factory revision raised, or left a row ``PRAGMA foreign_key_check``
    returns. Nothing the step did was committed."""

    def __init__(self, *, revision: str, error: BaseException) -> None:
        self.revision = revision
        self.error_class = type(error).__name__
        super().__init__(f"factory migration {revision} failed: {self.error_class}")


def factory_alembic_config() -> Config:
    """The lineage's config. A start hands ``env.py`` its connection through
    ``config.attributes["connection"]``; without one, ``env.py`` runs the
    command line's path, which reads ``DATABASE_URI`` from the environment."""
    config = Config()
    config.set_main_option("script_location", str(FACTORY_SCRIPT_LOCATION))
    return config


def factory_script() -> ScriptDirectory:
    return migration_script(factory_alembic_config())


def factory_heads(*, connection: sa.Connection) -> tuple[str, ...]:
    """The revisions ``alembic_version_factory`` holds; empty when the factory
    lineage has never run on this database."""
    context = MigrationContext.configure(connection, opts={"version_table": FACTORY_VERSION_TABLE})
    return tuple(sorted(context.get_current_heads()))


def public_heads(*, connection: sa.Connection) -> tuple[str, ...]:
    return tuple(sorted(MigrationContext.configure(connection).get_current_heads()))


def newest_lineage_commit(*, connection: sa.Connection) -> str | None:
    """The commit of the newest ``factory_lineage_commits`` row, or None when
    the table is missing or empty."""
    if not sa.inspect(connection).has_table(FactoryLineageCommit.__tablename__):
        return None
    return connection.execute(
        sa.select(FactoryLineageCommit.commit).order_by(col(FactoryLineageCommit.id).desc()).limit(1)
    ).scalar()


def checkout_head(*, folder: Path = _CHECKOUT) -> CheckoutHead | None:
    """HEAD's full ref name and commit in ``folder``, read from its git files,
    or ``None`` when the folder holds no ``.git``.

    It reads ``HEAD`` and then the ref it names, loose or packed, in a plain
    checkout or a worktree. It runs no git process: cowork-server starts no
    subprocess outside the sites ``tests/test_no_subprocess_static.py`` lists.
    It reads only ``folder``'s own ``.git``, never a parent folder's, and no
    environment variable points it elsewhere.

    Raises ``CheckoutUnreadable`` when the folder holds a ``.git`` but its
    files can't be read, aren't UTF-8, or name no commit.
    """
    dot_git = folder / ".git"
    if not os.path.lexists(dot_git):
        return None
    try:
        git_dir = _git_dir(dot_git=dot_git)
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):
            return _head(ref=None, commit=head)
        ref = head.removeprefix("ref: ").strip()
        common_dir = _common_dir(git_dir=git_dir)
        for base in (git_dir, common_dir):
            loose = base / ref
            if loose.is_file():
                return _head(ref=ref, commit=loose.read_text(encoding="utf-8").strip())
        packed = common_dir / "packed-refs"
        for line in packed.read_text(encoding="utf-8").splitlines():
            sha, _, name = line.partition(" ")
            if name == ref:
                return _head(ref=ref, commit=sha)
    except (OSError, UnicodeDecodeError) as error:
        raise CheckoutUnreadable("the checkout's git files can't be read") from error
    raise CheckoutUnreadable("HEAD names a ref that no file holds")


def branches_folder(*, folder: Path) -> Path | None:
    """The git folder that holds the branches of the checkout at ``folder``, resolved, which a clone and its linked
    worktrees share. It is read from the checkout's git files, as ``checkout_head`` reads them, and it is None when
    ``folder`` holds no ``.git`` or its files can't be read."""
    dot_git = folder / ".git"
    try:
        if not os.path.lexists(dot_git):
            return None
        return _common_dir(git_dir=_git_dir(dot_git=dot_git)).resolve()
    except (OSError, RuntimeError, ValueError):
        return None


def checkout_commit(*, folder: Path = _CHECKOUT) -> str:
    """The commit checked out in ``folder`` (``checkout_head``), or
    ``UNKNOWN_COMMIT`` when the folder holds no checkout or it can't be read."""
    try:
        head = checkout_head(folder=folder)
    except CheckoutUnreadable:
        return UNKNOWN_COMMIT
    return UNKNOWN_COMMIT if head is None else head.commit


def _git_dir(*, dot_git: Path) -> Path:
    """A worktree's ``.git`` is a file that names its git folder."""
    if not dot_git.is_file():
        return dot_git
    target = dot_git.read_text(encoding="utf-8").strip().removeprefix("gitdir:").strip()
    return dot_git.parent / target


def _common_dir(*, git_dir: Path) -> Path:
    """A worktree's git folder names the folder that holds the branches."""
    commondir = git_dir / "commondir"
    if not commondir.is_file():
        return git_dir
    return git_dir / commondir.read_text(encoding="utf-8").strip()


def _head(*, ref: str | None, commit: str) -> CheckoutHead:
    if not _COMMIT_SHAPE.fullmatch(commit):
        raise CheckoutUnreadable("HEAD names no commit")
    return CheckoutHead(ref=ref, commit=commit)


def _pending_revisions(*, script: ScriptDirectory, current: tuple[str, ...]) -> list[str]:
    """The revisions an upgrade to every head applies, in the order it applies them.

    With several heads, that includes the revisions of a sibling branch that
    ``current`` doesn't descend from, as alembic's upgrade to ``heads`` does.
    """
    # Alembic's own traversal, so the list names the revisions in the order the upgrade runs them.
    steps = script.iterate_revisions("heads", current or "base", implicit_base=True)
    return [revision.revision for revision in reversed(list(steps))]


def record_lineage_commit(*, connection: sa.Connection) -> None:
    """Insert a ``factory_lineage_commits`` row naming the checkout's commit
    when either head differs from the newest row's.

    The row commits or rolls back with the transaction ``connection`` runs
    in. A start records twice. ``cowork.factory.start.after_public_migrations``
    records in a transaction of its own right after the app's chain commits, so
    a move of the app's chain keeps its row even when the factory step then fails.
    ``run_factory_migrations`` records again, inside its own transaction, when
    the factory heads move. Several heads are named in one column, sorted and
    joined with commas. Records nothing while the table doesn't exist, as
    on a database the factory lineage has never run on.
    """
    if not sa.inspect(connection).has_table(FactoryLineageCommit.__tablename__):
        return
    public_head = ",".join(public_heads(connection=connection))
    factory_head = ",".join(factory_heads(connection=connection))
    newest = connection.execute(
        sa.select(FactoryLineageCommit.public_head, FactoryLineageCommit.factory_head)
        .order_by(col(FactoryLineageCommit.id).desc())
        .limit(1)
    ).first()
    if newest is not None and tuple(newest) == (public_head, factory_head):
        return
    connection.execute(
        sa.insert(FactoryLineageCommit).values(
            commit=checkout_commit(),
            public_head=public_head,
            factory_head=factory_head,
            recorded_at=datetime.now(UTC),
        )
    )


def run_factory_migrations(*, db_uri: str) -> None:
    """Upgrade the factory lineage to every head of its script on its own connection.

    The script can hold several heads: two revisions that each name the same
    parent, from two pull requests that merged in either order. The upgrade
    applies both, and the version table then holds both.

    Every pending revision runs in one transaction with foreign keys off.
    ``env.py`` runs ``PRAGMA foreign_key_check`` after each revision, and this
    step runs it once more before the commit, after it records the checkout's
    commit. Any failure rolls the whole step back and raises
    ``FactoryMigrationFailed`` naming the revision.

    On PostgreSQL it runs the Factory's PostgreSQL lineage instead
    (``cowork.factory.postgres_lineage``), in one transaction under the
    migration lock, as org mode's ``db-migrate`` step runs it.
    """
    if is_postgresql_uri(db_uri):
        engine = sa.create_engine(db_uri, poolclass=sa.pool.NullPool, hide_parameters=True)
        try:
            with engine.begin() as connection:
                run_factory_postgres_migrations(connection)
        finally:
            engine.dispose()
        return
    config = factory_alembic_config()
    applied: list[str] = []
    config.attributes[APPLIED_REVISIONS_KEY] = applied
    engine = migration_engine(db_uri=db_uri)
    try:
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            current = factory_heads(connection=connection)
            script = migration_script(config)
            pending = _pending_revisions(script=script, current=current)
            try:
                if pending:
                    command.upgrade(config, "heads")
                record_lineage_commit(connection=connection)
                check_foreign_keys(
                    dbapi_connection=connection.connection.driver_connection, step="the factory migration"
                )
            except Exception as error:
                # The first pending revision env.py didn't record as applied;
                # after every revision applied, every head this step reached,
                # named as ``record_lineage_commit`` names them.
                reached = ",".join(sorted(script.get_heads())) if pending else ",".join(current) or "base"
                failed = next((revision for revision in pending if revision not in applied), reached)
                raise FactoryMigrationFailed(revision=failed, error=error) from error
    finally:
        engine.dispose()
