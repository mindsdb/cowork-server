"""Resolve current and pre-upgrade references to desktop Code Projects."""
from datetime import datetime
from uuid import UUID

from sqlalchemy import inspect
from sqlalchemy.engine import Engine

from cowork.common.datetime_utils import ensure_utc
from cowork.db.scoped import ScopedSession, tenant_scope_required
from cowork.factory.models import CodeProjectAlias
from cowork.models.project import Project


def has_desktop_catalogue(bind: ScopedSession | Engine) -> bool:
    """The factory installs these tables only on a file-backed desktop SQLite database."""
    engine = bind.get_bind() if isinstance(bind, ScopedSession) else bind
    url = engine.url
    if url.get_backend_name() != "sqlite" or url.database in (None, "", ":memory:", "file::memory:"):
        return False
    if url.query.get("mode") == "memory":
        return False
    if isinstance(bind, ScopedSession):
        return bind.has_table(CodeProjectAlias)
    return inspect(engine).has_table(CodeProjectAlias.__tablename__)


def project_uuid(value: str) -> UUID | None:
    try:
        return UUID(value)
    except ValueError:
        return None


def lookup_project_alias(session: ScopedSession, old_id: str) -> CodeProjectAlias | None:
    if session.scope.partitioned or tenant_scope_required() or not has_desktop_catalogue(session):
        return None
    alias = session.get(CodeProjectAlias, old_id)
    if alias is not None:
        return alias
    # A UUID-typed Projects route normalizes a valid legacy UUID spelling
    # (upper-case or hyphenless) before looking it up.
    identifier = project_uuid(old_id)
    if identifier is None:
        return None
    return session.exec(session.select(CodeProjectAlias).where(
        CodeProjectAlias.legacy_uuid == identifier
    ).order_by(CodeProjectAlias.legacy_id)).first()


def preferred_project_alias(session: ScopedSession, canonical_id: UUID) -> CodeProjectAlias | None:
    if session.scope.partitioned or tenant_scope_required() or not has_desktop_catalogue(session):
        return None
    return session.exec(session.select(CodeProjectAlias).where(
        CodeProjectAlias.project_id == canonical_id, CodeProjectAlias.preferred.is_(True)
    )).first()


def resolve_project_id(session: ScopedSession, old_id: str, *, legacy: bool = False) -> UUID | None:
    identifier = project_uuid(old_id)
    if not legacy and identifier is not None and session.get(Project, identifier) is not None:
        return identifier
    alias = lookup_project_alias(session, old_id)
    if alias is not None and (legacy or not alias.collision):
        return alias.project_id
    if legacy and identifier is not None and session.get(Project, identifier) is not None:
        return identifier
    return None


def saved_alias_applies(alias: CodeProjectAlias, created_at: datetime) -> bool:
    return not alias.collision or ensure_utc(created_at) <= ensure_utc(alias.imported_at)


def resolve_saved_project_id(session: ScopedSession, old_id: str, created_at: datetime) -> UUID | None:
    alias = lookup_project_alias(session, old_id)
    if alias is not None and saved_alias_applies(alias, created_at):
        return alias.project_id
    return resolve_project_id(session, old_id)
