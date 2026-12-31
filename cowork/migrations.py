"""One-time .env -> DB settings migration.

On first boot (or after an upgrade from .env-only to DB-backed settings),
this module reads ``~/.cowork/.env`` and seeds any missing settings into the
SQLite database.  A sentinel row (``_env_migrated_v2``) is written to the
``settings`` table so the migration never runs twice.

The v2 sentinel replaced the original ``_env_migrated`` sentinel (which read
from the now-legacy ``~/.anton/.env`` path).  Bumping to v2 lets users who
had the old sentinel fire against the wrong path get a fresh migration run
from the correct ``~/.cowork/.env`` location.

After migration the DB is **authoritative** for all overlapping fields.
The ``.env`` file continues to exist for:
  - The standalone ``anton`` CLI (reads ``AntonSettings`` from ``.env``)
  - Onboarding (writes ``.env`` first, then syncs to DB)
  - Fields that only exist in ``AntonSettings`` (workspace paths, etc.)

Cowork-server runtime code should read from ``get_user_settings()`` (DB),
never from the ``.env`` directly.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from cowork.common.settings.app_settings import default_minds_api_host, get_app_settings, read_settings_text

from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, select
from pydantic import ValidationError

from anton.core.tools.skill_format import normalize_name, DESC_MAX
from cowork.app_secret import desktop_minds_api_origin
from cowork.common.paths import cowork_home
from cowork.common.settings import invalidate_user_settings_cache
from cowork.common.settings.user_settings import (
    BUDGET_SETTING_KEYS,
    is_chosen_budget,
    ENV_ALIAS_TO_SETTING,
    UserSettings,
    normalize_provider_value,
)
from cowork.db.scoped import LOCAL_SCOPE
from cowork.models.setting import Setting
from cowork.models.skill import META_CREATED_AT, META_DISPLAY_NAME, Skill, SkillLegacy
from cowork.services.settings import SettingService
from cowork.services.skills import SeededBuiltins, SkillService, builtin_seeding_due

logger = logging.getLogger(__name__)

_ENV_PATH = cowork_home() / ".env"

# v2: path corrected from ~/.anton/.env to ~/.cowork/.env; bumped so users
# with the old sentinel (which may have found nothing) get a fresh run.
_MIGRATION_SENTINEL = "_env_migrated_v2"

# Map of .env keys -> DB setting keys for all fields that overlap between
# AntonSettings (.env) and UserSettings (DB). Derived from the single canonical
# alias map in user_settings (SETTING_ENV_ALIASES) so this table can no longer
# drift from the client's copy — see the note there, incl. why the model keys
# (ANTON_PLANNING_MODEL / ANTON_CODING_MODEL) are deliberately excluded
# (ENG-739). Drives both the first-boot .env→DB seed (migrate_env_to_db) and the
# POST /settings/raw merge sync.
_ENV_TO_SETTING: dict[str, str] = ENV_ALIAS_TO_SETTING


def _parse_env_file() -> dict[str, str]:
    """Read ``~/.cowork/.env`` into a dict, or return empty if absent.

    Empty, too, for a file the server may not read (read_settings_text),
    such as one another account planted in the desktop's Cowork home: its
    keys would otherwise become the user's settings rows.
    """
    result: dict[str, str] = {}
    try:
        for line in (read_settings_text(_ENV_PATH) or "").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            result[key.strip()] = val.strip().strip('"').strip("'")
    except Exception:
        logger.warning("Failed to read %s", _ENV_PATH, exc_info=True)
    return result


def _endpoint_host_port(value: str) -> tuple[str, int | None] | None:
    """The host and non-default port of a desktop provider address, including bare hosts."""
    if not value:
        return None
    try:
        url = httpx.URL(value if "://" in value else f"http://{value}")
    except httpx.InvalidURL:
        return None
    return (url.host, url.port) if url.host else None


def _normalize_provider_value(val: str, dotenv: dict[str, str], *, desktop: bool = False) -> str:
    """Preserve a desktop user's independent OpenAI-compatible endpoint on import."""
    minds_endpoint = True
    if desktop:
        from cowork.services.providers import is_minds_host

        # Mirrors mindsServesOpenAiCompatible in the desktop's shared/minds-endpoint.ts.
        base_url = dotenv.get("ANTON_OPENAI_BASE_URL", "").strip()
        if base_url:
            endpoint = _endpoint_host_port(base_url)
            minds_endpoint = endpoint is not None and (
                is_minds_host(base_url) or endpoint == _endpoint_host_port(dotenv.get("ANTON_MINDS_URL", "").strip())
            )
        else:
            minds_endpoint = not dotenv.get("ANTON_OPENAI_API_KEY")
    return normalize_provider_value(
        val, minds_key_present=bool(dotenv.get("ANTON_MINDS_API_KEY")), minds_endpoint=minds_endpoint
    )


def _env_settings(*, dotenv: dict[str, str]) -> Iterator[tuple[str, str]]:
    """Settings eligible for both the first-boot seed and subsequent raw imports."""
    desktop = desktop_minds_api_origin() is not None
    for env_key, setting_key in _ENV_TO_SETTING.items():
        val = dotenv.get(env_key)
        if not val:
            continue
        if desktop and setting_key in {"minds_url", "publish_url"}:
            logger.warning(
                "Ignoring imported %s because the desktop supplied the MindsHub origin at launch", env_key,
                extra={"event": "desktop_host_import_ignored", "env_name": env_key},
            )
            continue
        if setting_key.endswith("_provider"):
            val = _normalize_provider_value(val, dotenv, desktop=desktop)
        yield setting_key, val


def sync_env_vars_to_db(session: Session, dotenv: dict[str, str]) -> list[str]:
    """Upsert mapped settings and return the keys written."""
    svc = SettingService(session)
    updates = dict(_env_settings(dotenv=dotenv))
    for key, value in updates.items():
        svc._validate_key(key)
        try:
            UserSettings.model_validate({key: value})
        except ValidationError as e:
            raise ValueError(str(e)) from e

    return svc.bulk_upsert(updates)


def migrate_env_to_db(session: Session) -> bool:
    """Seed DB settings from .env if migration hasn't run yet.

    Returns True if the migration ran, False if it was already done or
    there was nothing to migrate.
    """
    svc = SettingService(session)

    # Check the persistent sentinel — survives server restarts.
    sentinel = svc._fetch_row(_MIGRATION_SENTINEL)
    if sentinel is not None:
        return False

    dotenv = _parse_env_file()

    if dotenv:
        migrated_keys: list[str] = []
        for setting_key, val in _env_settings(dotenv=dotenv):
            try:
                svc.upsert_setting(setting_key, val)
                migrated_keys.append(setting_key)
            except Exception as e:
                logger.debug("Skipping env migration for %s: %s", setting_key, e)

        if migrated_keys:
            logger.info(
                "Migrated %d settings from .env to database: %s",
                len(migrated_keys),
                ", ".join(migrated_keys),
            )

    # Write the sentinel so we never run again, even if we migrated
    # zero keys (empty .env or already-populated DB).
    session.add(Setting(key=_MIGRATION_SENTINEL, value="1"))
    session.commit()
    return True


# Legacy MindsHub host. The default base URL changed from https://mdb.ai to
# https://api.mindshub.ai (cowork "new urls", 2026-05-14) — but only for NEW
# seeds. No migration ever rewrote existing rows, and mdb.ai's /api/v1 path
# now 404s, so any user who configured MindsHub before that flip is stuck
# with a failing provider ("Endpoint not found — check the base URL") and no
# UI field to correct it. This backfill closes that gap.
def _replace_legacy_minds_url(*, value: str, origin: str) -> str:
    try:
        url = urlsplit(value)
        if url.scheme not in {"http", "https"} or (url.hostname or "").rstrip(".") != "mdb.ai":
            return value
        default_port = 443 if url.scheme == "https" else 80
        if url.username is not None or url.password is not None or url.port not in (None, default_port):
            return value
    except ValueError:
        return value
    target = urlsplit(origin)
    return url._replace(scheme=target.scheme, netloc=target.netloc).geturl()


def _backfill_provider_cards(*, value: str, origin: str) -> str:
    try:
        cards = json.loads(value)
    except ValueError:
        return value
    if not isinstance(cards, list):
        return value
    changed = False
    for card in cards:
        if not isinstance(card, dict) or card.get("type") not in ("minds-cloud", "minds_cloud"):
            continue
        url = card.get("mindsUrl")
        if isinstance(url, str):
            replacement = _replace_legacy_minds_url(value=url, origin=origin)
            if replacement != url:
                card["mindsUrl"] = replacement
                changed = True
    return json.dumps(cards) if changed else value


def normalize_retired_harness_rows(session: Session) -> bool:
    """Rewrite settings rows that name a harness no longer registered.

    Covers every scope (global, org, user). Idempotent and sentinel-free, so a
    stale row is repaired once at boot instead of being coerced on every read.
    Returns True if any row was rewritten.
    """
    from cowork.harnesses.base import available_harness_ids

    known = set(available_harness_ids())
    rows = session.exec(
        select(Setting).where(Setting.key.in_(("harness", "channels_harness")))
    ).all()
    changed = 0
    for row in rows:
        if row.value in known:
            continue
        logger.info(
            "settings: %s=%r (scope=%s) names a retired harness; rewriting to 'anton'",
            row.key, row.value, row.scope,
        )
        row.value = "anton"
        session.add(row)
        changed += 1
    if changed:
        session.commit()
        invalidate_user_settings_cache()
    return bool(changed)


def enable_limits_for_saved_budgets(session: Session) -> bool:
    """Turn ``limits_enabled`` on wherever a budget was saved without it.

    Only a user's Save in Settings (or a direct settings API call) stores a
    budget row, so one means the user chose a limit, unless it holds the old
    default: a renderer that predates the switch stores that when a field is
    cleared, to reset it (``is_chosen_budget``). For each scope (global, org,
    or user row) that holds a chosen budget and no ``limits_enabled`` row, this
    writes ``limits_enabled=True`` at that scope, as a Save would. A scope
    that already has the switch, on or off, is left alone, so turning it off
    sticks. Idempotent and sentinel-free: it also catches a budget saved later
    by a renderer that predates the switch. Returns True if any row was written.

    In org tenancy, global (unscoped) rows are skipped: they predate the
    per-org scopes, so they are no org's choice, and a global switch would
    reach every org without its own. A local install's rows are global, and
    are its own choice.
    """
    rows = session.exec(
        select(Setting).where(Setting.key.in_((*BUDGET_SETTING_KEYS, "limits_enabled")))
    ).all()
    if get_app_settings().tenancy_mode == "org":
        rows = [r for r in rows if r.scope is not None]
    has_switch = {(r.scope, r.org_id, r.user_id) for r in rows if r.key == "limits_enabled"}
    pending = {
        (r.scope, r.org_id, r.user_id)
        for r in rows
        if r.key != "limits_enabled" and is_chosen_budget(r.key, r.value)
    } - has_switch
    written = 0
    for scope, org_id, user_id in sorted(pending, key=lambda k: tuple(v or "" for v in k)):
        # Each insert on its own: replicas booting together race on the same
        # scope, and the unique index turns the loser's insert into a no-op.
        try:
            session.add(Setting(key="limits_enabled", value="True", scope=scope, org_id=org_id, user_id=user_id))
            session.commit()
            written += 1
        except IntegrityError:
            session.rollback()
    if written:
        invalidate_user_settings_cache()
        logger.info("settings: turned limits_enabled on for %d scope(s) with a saved budget", written)
    return bool(written)


def backfill_minds_url(session: Session) -> bool:
    """Rewrite the legacy MindsHub host (mdb.ai) to the env-appropriate host.

    Touches both ``providers_json`` (the per-provider ``mindsUrl`` the
    Test/ping uses) and the top-level ``minds_url``. Idempotent and
    sentinel-free: it only modifies rows that still contain the legacy
    host, so it is safe to run on every boot and self-heals rows that a
    later stale "Save settings" might re-introduce.

    Returns True if any row was rewritten.
    """
    desktop_origin = desktop_minds_api_origin()
    canonical = desktop_origin or default_minds_api_host()
    svc = SettingService(session)
    changed: list[str] = []
    keys = ("providers_json",) if desktop_origin is not None else ("providers_json", "minds_url")
    for key in keys:
        row = svc._fetch_row(key)
        if row is None:
            continue
        if key == "providers_json":
            new_val = _backfill_provider_cards(value=row.value, origin=canonical)
        else:
            new_val = _replace_legacy_minds_url(value=row.value, origin=canonical)
        if new_val != row.value:
            row.value = new_val
            session.add(row)
            changed.append(key)
    if changed:
        session.commit()
        invalidate_user_settings_cache()
        logger.info(
            "Backfilled legacy MindsHub host (mdb.ai -> %s) in: %s",
            canonical, ", ".join(changed),
        )
    return bool(changed)



#: Desktop-mode version marker: a DB sentinel row, since the store there is
#: unkeyed (one shared install, not per-org). See
#: ``SkillService.ensure_builtin_skills`` for the org-mode counterpart, which
#: shares ``BUILTIN_SKILLS_VERSION`` but keys its marker per org. It holds only
#: the number: an older build reads it with ``isdigit``.
BUILTIN_SKILLS_SENTINEL = "_builtin_skills_set"
#: Desktop-mode record of the last seeding (``SeededBuiltins`` as JSON), a
#: second raw row beside the sentinel.
BUILTIN_SKILLS_RECORD = "_builtin_skills_seeded"


def _put_raw_setting(session: Session, *, row: Setting | None, key: str, value: str) -> None:
    """Write ``value`` to the raw Setting row ``key`` (``row`` as fetched, or None).
    These keys aren't UserSettings fields, so they bypass SettingService
    validation (same pattern as the other migrations)."""
    if row is None:
        row = Setting(key=key, value=value)
    else:
        row.value = value
    session.add(row)


def seed_builtin_skills(session: Session) -> bool:
    """Copy packaged builtin skills into the canonical (unkeyed) skills store.

    Desktop path. Runs when ``builtin_seeding_due`` says so: the stored set
    version is below ``BUILTIN_SKILLS_VERSION``, or equal to it with a record of
    the last seeding that differs from the packaged builtins. Org deployments
    use ``SkillService.ensure_builtin_skills``, which keys the store per org.
    Returns True if seeding ran, False if skipped.
    """
    svc = SettingService(session)
    row = svc._fetch_row(BUILTIN_SKILLS_SENTINEL)
    record_row = svc._fetch_row(BUILTIN_SKILLS_RECORD)
    current = int(row.value) if row is not None and row.value.isdigit() else 0
    seeded = SeededBuiltins.parse(record_row.value if record_row is not None else None)

    # The base store, named explicitly: a deployment that trusts identity
    # headers refuses a store with no scope.
    store = SkillService(LOCAL_SCOPE)
    try:
        packaged = store.packaged_builtins_record()
        if not builtin_seeding_due(stored=current, seeded=seeded, packaged=packaged):
            return False
        copied = store._copy_builtin_skills(current, seeded=seeded)
    except OSError as exc:
        # The package or the store can't be read, or the store can't be
        # created. Boot carries on without builtins and tries again next start;
        # neither the version nor the record is advanced.
        logger.warning("Could not seed builtin skills: %s", type(exc).__name__)
        return False

    if copied:
        logger.info("Seeded %d builtin skill(s) into %s", copied, store.root)

    _put_raw_setting(session, row=row, key=BUILTIN_SKILLS_SENTINEL, value=str(packaged.version))
    _put_raw_setting(session, row=record_row, key=BUILTIN_SKILLS_RECORD, value=packaged.model_dump_json())
    session.commit()
    return True


def migrate_skills_to_files(session: Session) -> bool:
    """Seed skill files from ``skills_legacy`` if not already done.

    Returns True if the migration ran, False if it was skipped.
    """

    SKILL_MIGRATION_SENTINEL = "_skills_migrated"

    svc = SettingService(session)
    if svc._fetch_row(SKILL_MIGRATION_SENTINEL) is not None:
        return False

    # The base store, named explicitly, as in seed_builtin_skills.
    store = SkillService(LOCAL_SCOPE)
    rows = list(session.exec(select(SkillLegacy)).all())

    def _unique_slug(svc: SkillService, base: str, taken: set[str]) -> str:
        slug = base
        n = 2
        while slug in taken or svc._skill_dir(slug).exists():
            suffix = f"-{n}"
            slug = base[: 64 - len(suffix)].rstrip("-") + suffix
            n += 1
        return slug

    # Skills already written by a previous (partial) run, keyed by cowork_id, so
    # a retry skips them instead of re-creating them under a "-2" slug.
    existing_ids = {
        s.metadata.get("cowork_id")
        for s in store.list_skills()
        if s.metadata.get("cowork_id")
    }

    taken: set[str] = set()
    migrated = 0
    skipped = 0
    for row in rows:
        if str(row.id) in existing_ids:
            skipped += 1
            continue

        base = normalize_name(row.label or row.name or "")
        if not base:
            # Symbol/whitespace-only label normalizes to "" — fall back to an
            # id-derived slug so the skill is migrated rather than silently lost.
            base = normalize_name(f"skill-{row.id}")
            logger.warning("Legacy skill %s has no usable name; migrating as %r", row.id, base)
        slug = _unique_slug(store, base, taken)
        taken.add(slug)

        # when_to_use is dropped as a field; fold it into the description.
        description = (row.description or "").strip()
        when_to_use = (row.when_to_use or "").strip()
        if when_to_use:
            description = f"{description}. {when_to_use}" if description else when_to_use
        description = description[:DESC_MAX]

        metadata: dict[str, str] = {"cowork_id": str(row.id)}
        if row.name and row.name != slug:
            metadata[META_DISPLAY_NAME] = row.name
        if row.created_at:
            metadata[META_CREATED_AT] = row.created_at.replace(tzinfo=dt.timezone.utc).isoformat()

        try:
            skill = Skill(
                name=slug,
                instructions=row.instructions or "",
                description=description or row.name or slug,
                metadata=metadata,
            )
            store._write(skill)
            migrated += 1
        except (OSError, ValueError):
            logger.warning("Failed to migrate skill %r", slug, exc_info=True)

    if migrated:
        logger.info("Migrated %d skill(s) from skills_legacy to files at %s", migrated, store.root)

    # Only mark the migration done when every legacy row is accounted for —
    # written this run or already present from a prior run. If some _write
    # failed (e.g. unwritable/unmounted skills dir), leave the sentinel unset so
    # the next boot retries instead of silently dropping skills.
    if migrated + skipped != len(rows):
        logger.warning(
            "Skill migration incomplete (%d written, %d already present, %d total); "
            "will retry on next boot",
            migrated, skipped, len(rows),
        )
        return False

    session.add(Setting(key=SKILL_MIGRATION_SENTINEL, value="1"))
    session.commit()
    return True
