"""A person's saved doc themes (cowork.models.doc_theme): list, save, overwrite, delete.

Every call takes the request's ScopedSession, which keys rows by the scope's
org where settings are partitioned. Every query here also filters by the
person (theme_owner_id), in every mode, so a deployment that leaves settings
shared, where rows carry no org, still shows each person only their own.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm.exc import StaleDataError

from cowork.db.personal_resources import PersonalResource
from cowork.db.scoped import ScopedSession, TenantScope
from cowork.docs.theme import (
    MAX_SAVED_THEMES,
    RESERVED_THEME_NAME_KEYS,
    ThemeError,
    theme_name_key,
    validate_theme,
)
from cowork.models.doc_theme import DocTheme
from cowork.services.skill_user_settings import personal_owner_id


def theme_owner_id(scope: TenantScope | None) -> UUID | None:
    return personal_owner_id(scope, PersonalResource.SETTINGS)


class DocThemeRefusal(Exception):
    """A list, save, overwrite or delete refused, with the HTTP status, a stable code the
    editor translates, and a sentence for the person."""

    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def _name_taken(name: str) -> DocThemeRefusal:
    return DocThemeRefusal(409, "name_taken", f"You already have a theme named “{name}”.")


def _not_found() -> DocThemeRefusal:
    return DocThemeRefusal(404, "not_found", "Theme not found.")


def _row_values(raw: Any) -> dict[str, Any]:
    """``raw`` as a row's columns: a valid theme under a name a saved theme may take, or DocThemeRefusal."""
    try:
        theme = validate_theme(raw)
    except ThemeError as err:
        raise DocThemeRefusal(422, "invalid_theme", str(err)) from None
    key = theme_name_key(theme["name"])
    if key in RESERVED_THEME_NAME_KEYS:
        raise DocThemeRefusal(409, "name_reserved", f"“{theme['name']}” is a name the app keeps for itself; choose another.")
    return {
        "name": theme["name"],
        "name_key": key,
        "font": theme["font"],
        "text": theme["text"],
        "background": theme["background"],
        "page_width": theme["pageWidth"],
        "tabs": theme["tabs"],
    }


class DocThemeService:
    def __init__(self, session: ScopedSession) -> None:
        self.session = session
        self.owner = theme_owner_id(session.scope)

    def _require_owner(self) -> UUID:
        if self.owner is None:
            raise DocThemeRefusal(403, "no_person", "Saved themes need a signed-in person.")
        return self.owner

    def _mine(self):
        return self.session.select(DocTheme).where(DocTheme.user_id == self.owner)

    def list_themes(self) -> list[DocTheme]:
        """The person's themes, oldest first; none for a scope with no person."""
        if self.owner is None:
            return []
        return list(self.session.exec(self._mine().order_by(DocTheme.created_at, DocTheme.id)).all())

    def _find(self, theme_id: str) -> DocTheme:
        """The person's own theme ``theme_id``, or DocThemeRefusal."""
        try:
            ident = UUID(theme_id)
        except ValueError:
            raise _not_found() from None
        row = self.session.exec(self._mine().where(DocTheme.id == ident)).first()
        if row is None:
            raise _not_found()
        return row

    def _commit(self, row: DocTheme, name: str) -> DocTheme:
        self.session.add(row)
        try:
            self.session.commit()
        except IntegrityError:
            # Another request saved the same name between the check and the commit.
            self.session.rollback()
            raise _name_taken(name) from None
        except StaleDataError:
            # Another request deleted the theme being overwritten.
            self.session.rollback()
            raise _not_found() from None
        self.session.refresh(row)
        return row

    def create(self, raw: Any) -> DocTheme:
        """Save ``raw`` as a new theme, or DocThemeRefusal."""
        owner = self._require_owner()
        values = _row_values(raw)
        mine = list(self.session.exec(self._mine()).all())
        if any(row.name_key == values["name_key"] for row in mine):
            raise _name_taken(values["name"])
        if len(mine) >= MAX_SAVED_THEMES:
            raise DocThemeRefusal(
                409, "limit_reached", f"You can keep {MAX_SAVED_THEMES} themes; delete one to save another."
            )
        row = DocTheme(
            **values,
            user_id=owner,
            # Set here, not by the database: SQLite's default keeps whole
            # seconds, and two saves in one second would list in any order.
            created_at=datetime.now(UTC),
        )
        return self._commit(row, values["name"])

    def update(self, theme_id: str, raw: Any) -> DocTheme:
        """Overwrite the person's theme ``theme_id`` with ``raw``, its name included, or DocThemeRefusal."""
        self._require_owner()
        values = _row_values(raw)
        row = self._find(theme_id)
        if self.session.exec(
            self._mine().where(DocTheme.name_key == values["name_key"], DocTheme.id != row.id)
        ).first():
            raise _name_taken(values["name"])
        for field, value in values.items():
            setattr(row, field, value)
        return self._commit(row, values["name"])

    def delete(self, theme_id: str) -> None:
        self._require_owner()
        self.session.delete(self._find(theme_id))
        self.session.commit()


__all__ = ["DocThemeRefusal", "DocThemeService", "theme_owner_id"]
