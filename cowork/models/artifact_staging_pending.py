"""Which conversations' artifact staging folders still wait for a commit."""
from datetime import datetime
from uuid import UUID

import sqlalchemy as sa
from sqlmodel import Field

from cowork.models.base import BaseSQLModel


class ArtifactStagingPending(BaseSQLModel, table=True):
    """One row per conversation whose turn staged artifacts and whose staging
    folder is not empty yet. The turn's producer writes it when it queues the
    turn; the turn end drops it once the staging folder is empty. A row left
    behind (a failed commit, an unconfirmed Stop, a server stopped mid-turn)
    is what the next turn of the conversation and the background pass retry,
    one replica at a time: ``claimed_until`` and ``claim_token`` are the
    claim, and only the holder of the token extends or releases it.
    """

    __tablename__ = "artifact_staging_pending"

    org_id: str | None = Field(
        default=None, index=True, max_length=36, description="Owning organization; NULL on local/desktop rows"
    )
    conversation_id: UUID = Field(unique=True, index=True)
    project_id: UUID
    user_id: str = Field(max_length=255)
    attempts: int = Field(default=0)
    claimed_until: datetime | None = Field(default=None, sa_type=sa.DateTime(timezone=True))  # type: ignore
    claim_token: str | None = Field(default=None, max_length=32)
    #: The latest staging turn of the conversation, whose controller run a retry waits out.
    correlation_id: str | None = Field(default=None, max_length=128)
