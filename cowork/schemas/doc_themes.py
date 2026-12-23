from datetime import datetime
from uuid import UUID

from cowork.schemas.base import CamelResponse


class DocThemeResponse(CamelResponse):
    """A saved theme as the editor reads it: the doc theme's own keys, with its id."""

    id: UUID
    name: str
    font: str
    text: str | None
    background: str | None
    page_width: int
    tabs: str
    created_at: datetime | None = None
