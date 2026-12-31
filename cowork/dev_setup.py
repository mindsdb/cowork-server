"""Storage bootstrap helpers.

Applies schema migrations and required base rows. This is safe to run at
startup for the local SQLite deployment and remains exposed as a CLI helper
for development/test environments.
"""

from pathlib import Path

from sqlmodel import Session as SQLSession

from cowork.common.settings.app_settings import get_app_settings
from cowork.db.migration_scripts import migration_script_inventory
from cowork.db.migrations import run_schema_migrations
from cowork.db.session import get_engine, sqlite_database_file
from cowork.factory import start as factory_start
from cowork.models.project import Project
from cowork.services.projects import GENERAL_PROJECT, GENERAL_PROJECT_ID


def _migrate_env_to_db_if_local(session) -> None:
    """One-time `.env` -> DB migration. Desktop-only, for the same reason as
    the skills migration below: migrate_env_to_db reads cowork_home()/".env"
    (cowork/migrations.py's _ENV_PATH) and upserts what it finds through an
    unscoped SettingService, i.e. into global rows no org owns. In org mode
    COWORK_HOME is /mnt/cowork-shared (deployment values.yaml), so that path
    is the ROOT of the shared tree every organization's agent writes into: a
    dropped .env there would seed this deployment's provider keys and
    endpoints at the next boot, for every tenant.
    """
    if get_app_settings().tenancy_mode == "org":
        return
    from cowork.migrations import migrate_env_to_db
    migrate_env_to_db(session)


def _distribute_skill_links() -> None:
    """Boot-time symlink fan-out of the skill store into project dirs.

    Desktop-only: in MindsHub mode this reads the unkeyed root and scans every
    project dir. Cloud turns get their skills in the request instead
    (cowork.handlers.responses.remote_turn_skills); the pod's org gets seeded lazily, see
    `_stage_remote_workspace_files` and `SkillService.ensure_builtin_skills`.
    The base store is LOCAL_SCOPE's, named explicitly because a deployment that
    trusts identity headers refuses a store with no scope. Wherever skills are
    partitioned (MindsHub mode, or single-tenant mode keeping skills per
    person) nothing is fanned out: each turn links its own skills.
    """
    from cowork.services.skill_links import reconcile_all, remove_skill_links, skill_partitions_enabled

    if skill_partitions_enabled():
        return
    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.services.skills import SkillService

    store = SkillService(LOCAL_SCOPE)
    reconcile_all(store.list_skills())
    # On the desktop a skill folder that isn't the user's is left out of the
    # list (SkillService._is_the_users_skill), and its links go too: an older
    # build may have linked it into every project, where each turn reads it.
    for slug in store.skills_left_out():
        remove_skill_links(slug)


def local_factory_store() -> str | None:
    """The local Factory store's URI: the app's own SQLite database on a local deployment, else None."""
    settings = get_app_settings()
    db_uri = settings.database.uri
    return db_uri if sqlite_database_file(db_uri=db_uri) is not None and settings.tenancy_mode == "local" else None


def run_dev_setup() -> str | None:
    """Migrate and seed the database, returning the prepared local Factory store URI."""
    settings = get_app_settings()
    db_uri = settings.database.uri

    database_file = sqlite_database_file(db_uri=db_uri)
    if database_file is not None:
        database_file.parent.mkdir(parents=True, exist_ok=True)

    engine = get_engine(db_uri)
    with migration_script_inventory():
        factory_start.before_public_migrations(db_uri=db_uri)
        run_schema_migrations(
            engine, db_uri, before_commit=factory_start.public_foreign_key_check(db_uri=db_uri),
            upgrade_unstamped_store=settings.upgrade_unstamped_store,
        )
        factory_start.after_public_migrations(db_uri=db_uri)
    factory_store = local_factory_store()
    if factory_store is not None:
        from cowork.factory.environment import factory_owner_user_id
        from cowork.factory.kind_of_work import seed_kind_of_work
        from cowork.factory.price_refresh import seed_prices

        seed_prices(db_uri=db_uri)
        if owner := factory_owner_user_id():
            seed_kind_of_work(db_uri=db_uri, owner=owner)

    with SQLSession(engine) as session:
        if session.get(Project, GENERAL_PROJECT_ID) is None:
            project_root = Path(settings.project.root_dir)
            general_path = project_root / GENERAL_PROJECT
            # Dir only on desktop: org mode never adopts this NULL-org row.
            if settings.tenancy_mode != "org":
                general_path.mkdir(parents=True, exist_ok=True)
            session.add(
                Project(
                    id=GENERAL_PROJECT_ID,
                    name=GENERAL_PROJECT,
                    path=str(general_path),
                    is_active=True,
                )
            )
            session.commit()

    # Migrate .env settings to DB (one-time, idempotent).
    from cowork.migrations import (
        backfill_minds_url,
        enable_limits_for_saved_budgets,
        normalize_retired_harness_rows,
    )

    with SQLSession(engine) as session:
        _migrate_env_to_db_if_local(session)
        # Rewrite the legacy MindsHub host (mdb.ai -> api.mindshub.ai) for
        # users who configured MindsHub before the default flipped. Idempotent;
        # runs every boot (not gated by the env-migration sentinel, since
        # affected users already passed it).
        backfill_minds_url(session)
        # Repair settings rows naming a harness we no longer ship, so the
        # read-side tolerance in UserSettings is a fallback, not the norm.
        normalize_retired_harness_rows(session)
        # A budget saved before the limits switch existed keeps applying:
        # turn the switch on at that row's scope. Every boot, all tenancies.
        enable_limits_for_saved_budgets(session)

    # Migrate harness-local memory into ~/.cowork/memory, then create the
    # canonical slot files. Desktop-only: both write the unkeyed root; org-mode
    # memory is org-first under the shared root and created on demand.
    if settings.tenancy_mode != "org":
        from cowork.harnesses.memory.migration import migrate_harness_memory_to_shared
        from cowork.harnesses.memory.runtime import ensure_all_layouts

        with SQLSession(engine) as session:
            migrate_harness_memory_to_shared(session)

        ensure_all_layouts()

    # Skill migration + builtin seeding write the unkeyed root via an unscoped
    # SkillService, so both are desktop-only. An org store is per-org and there
    # is no org-creation hook at boot, so org deployments seed lazily on first
    # read instead — see `SkillService.ensure_builtin_skills`.
    if get_app_settings().tenancy_mode != "org":
        from cowork.migrations import migrate_skills_to_files, seed_builtin_skills

        with SQLSession(engine) as session:
            migrate_skills_to_files(session)
            seed_builtin_skills(session)
            _distribute_skill_links()

    return factory_store

