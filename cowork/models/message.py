from typing import TYPE_CHECKING, Any
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import JSON, Index, false
from sqlmodel import Column, Field, Relationship

from cowork.models.base import BaseSQLModel
from cowork.schemas.responses import Role, Message as OpenAIMessage


if TYPE_CHECKING:
    from cowork.models.message_event import MessageEvent


class Message(BaseSQLModel, table=True):
    __tablename__ = "messages"
    # Composite index for the per-conversation MAX(created_at) that derives a
    # conversation's last-activity time (ENG-961): with conversation_id as the
    # leading column the DB can seek to the max instead of scanning the group.
    __table_args__ = (
        Index("ix_messages_conversation_created", "conversation_id", "created_at"),
        # Backs the keyset pagination in get_messages_page, which orders by
        # seq. Declared here as well as in migration 3e4b5f7586d3 so tests
        # (which build the schema through metadata.create_all) exercise the
        # same index production has, and so autogenerate does not emit a DROP
        # for an index the model never mentions.
        Index("ix_messages_conversation_seq", "conversation_id", "seq"),
    )

    conversation_id: UUID = Field(
        ...,
        foreign_key="conversations.id",
        description="ID of the conversation that this message belongs to",
        index=True,
    )
    role: Role = Field(description="Role of the message")
    content: dict[str, Any] | BaseModel | str | list[Any] = Field(
        default_factory=dict,
        sa_column=Column(JSON),
        description="Content of the message as JSON",
    )
    harness: str | None = Field(
        default=None,
        description="Harness/agent that generated this message (e.g. 'anton', 'claude-code')",
    )
    origin: str | None = Field(
        default=None,
        max_length=16,
        description=(
            "Where a user message came from, when not typed: 'voice' for a request a voice call "
            "handed to the agent (ENG-5766), which the chat doesn't show as a bubble. NULL: typed."
        ),
    )
    # Authorship only — tenancy is scoped via the conversation (roots-only rule).
    created_by: str | None = Field(default=None, max_length=36, description="User who authored the message; NULL on local/desktop rows")
    seq: int = Field(
        default=0,
        sa_column_kwargs={"server_default": "0"},
        description=(
            "Per-conversation monotonic ordinal. Several block-messages "
            "(assistant tool_use, user tool_result, ...) can share one "
            "created_at (second precision); seq orders every message in the "
            "conversation deterministically, without depending on that "
            "resolution. Assigned as max(seq)+1 on insert. Rows written "
            "before this column existed all defaulted to 0 and were "
            "renumbered per conversation by migration 3e4b5f7586d3, so it "
            "is a total order within a conversation and cursor pagination "
            "can key on it alone."
        ),
    )

    pending: bool = Field(
        default=False,
        sa_column_kwargs={"server_default": false()},
        description=(
            "True while this turn's user message is in flight (ENG-1231). "
            "The message is persisted at turn start so a refresh/reconnect "
            "mid-turn still shows the question — get_messages (the UI view) "
            "includes it, but get_ordered_messages (replayed LLM history) "
            "excludes it so the harness doesn't double-feed the current input. "
            "Cleared when the turn terminates."
        ),
    )

    message_events: list["MessageEvent"] = Relationship(
        sa_relationship_kwargs={"order_by": "MessageEvent.sequence_number"}
    )

    def to_openai_message(self) -> OpenAIMessage:
        """Convert to the OpenAI-compatible message format used in the API."""
        content = self.content
        if isinstance(content, list):
            # Tool block-rows (tool_use / tool_result) must reach the model
            # verbatim so the next turn sees prior tool calls and results.
            if any(
                isinstance(block, dict) and block.get("type") in ("tool_use", "tool_result")
                for block in content
            ):
                return OpenAIMessage(role=self.role.value, content=content)
            text_parts = [
                block.get("text", "")
                for block in content
                if isinstance(block, dict) and block.get("type") == "input_text"
            ]
            content = "\n\n".join(text_parts) if text_parts else ""
        return OpenAIMessage(
            role=self.role.value,
            content=content,
        )