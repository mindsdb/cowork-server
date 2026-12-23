"""A person's saved doc theme: a named appearance they reuse across their docs.

The person saves a theme, may overwrite it and may delete it; a doc keeps its
own copy of the values, so neither changes a doc. Each person sees only their
own (cowork.services.doc_themes.theme_owner_id), in every mode. The org filter
alone isn't enough: a trusted-identity deployment that leaves settings shared
keeps every person's rows with no org.

Names are unique per person whatever their case: ``name_key`` is the name
trimmed and case-folded (cowork.docs.theme.theme_name_key), set in Python so
SQLite and Postgres compare non-ASCII names alike. Case folding can lengthen a
name (``ß`` folds to ``ss``), so the key has room for three characters per
character of the name.
"""

from __future__ import annotations

from uuid import UUID

import sqlalchemy as sa
from sqlmodel import Field

from cowork.models.base import BaseSQLModel


class DocTheme(BaseSQLModel, table=True):
    __tablename__ = "doc_theme"
    __table_args__ = (
        sa.UniqueConstraint("org_id", "user_id", "name_key", name="uq_doc_theme_org_user_name"),
        # NULLs are distinct in the constraint above, so rows with no org
        # (the desktop, and wherever settings are left shared) take their own
        # partial unique index.
        sa.Index(
            "uq_doc_theme_user_name_no_org",
            "user_id",
            "name_key",
            unique=True,
            postgresql_where=sa.text("org_id IS NULL"),
            sqlite_where=sa.text("org_id IS NULL"),
        ),
    )

    org_id: UUID | None = Field(default=None, index=True, description="Owning organization or partition")
    user_id: UUID = Field(description="The person who saved it, or LOCAL_PERSON_ID on the desktop")
    name: str = Field(max_length=40, description="The name as the person typed it, trimmed")
    name_key: str = Field(max_length=120, description="The name as names are compared")
    font: str = Field(max_length=16)
    text: str | None = Field(default=None, max_length=7)
    background: str | None = Field(default=None, max_length=7)
    page_width: int
    tabs: str = Field(max_length=16)
