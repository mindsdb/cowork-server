from datetime import datetime

import sqlalchemy as sa
from sqlmodel import Field, SQLModel


class TeamsContact(SQLModel, table=True):
    """Where to reach a person in Teams without being asked: their Microsoft ID in the bot's tenant
    and the Teams service address of their messages. The self-hosted recording proxy, which pairs
    Teams users with people, sends each pairing here over the Teams connector's signed route; Cowork
    never pairs anyone itself.

    Keyed by user alone, with no org: the route that fills it is mounted only where the Teams bot is
    set up, which is a self-hosted install serving one organization. A Microsoft ID names one person
    at a time (save_contact). A forgotten contact keeps its row, with no address and ``removed_at``,
    so a contact still on its way from the pairing that ended can't bring it back."""

    __tablename__ = "teams_contacts"

    user_id: str = Field(primary_key=True, max_length=36, description="The person's sub, as X-User-Id names them")
    tenant_id: str | None = Field(default=None, max_length=64, description="The Teams tenant")
    aad_object_id: str | None = Field(default=None, max_length=64, description="Their Microsoft Entra object id")
    service_url: str | None = Field(
        default=None, max_length=512, description="The Teams service address their messages came from"
    )
    paired_at: datetime | None = Field(
        default=None,
        sa_type=sa.DateTime(timezone=True),  # type: ignore
        description="When the proxy paired them, as the proxy sent it",
    )
    removed_at: datetime | None = Field(
        default=None,
        sa_type=sa.DateTime(timezone=True),  # type: ignore
        description="When their contact was last forgotten; NULL while it's kept",
    )
    updated_at: datetime = Field(
        sa_type=sa.DateTime(timezone=True),  # type: ignore
        description="When the proxy last sent it",
    )
