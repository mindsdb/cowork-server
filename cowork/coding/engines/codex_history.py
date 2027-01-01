"""Which copy of Cowork's instructions a Codex conversation still holds, read from the conversation's own rollout.

Codex keeps each developer text it was given for as long as the conversation lasts, so an answer that repeats an
unchanged text adds a second copy, and a changed one leaves the old text beside the new. A compaction drops them all."""

from collections.abc import Iterable, Sequence

from pydantic import BaseModel

#: Opens a text given again to a conversation that may hold an earlier copy, so the model knows which one counts.
REPLACES_EARLIER = "This text replaces every earlier copy of it in this conversation. Where they differ, follow this one.\n\n"


class _Part(BaseModel):
    #: None for a part that isn't text, such as an image.
    text: str | None = None


class _Message(BaseModel):
    role: str | None = None
    content: list[_Part] | None = None


class _MessageLine(BaseModel):
    payload: _Message


class _Compaction(BaseModel):
    replacement_history: list[_Message] | None = None


class _CompactionLine(BaseModel):
    payload: _Compaction


def developer_texts(rollout: Iterable[bytes]) -> list[str]:
    """Every developer text the model still sees, oldest first, from a rollout's lines. A compaction puts its own
    history in place of what came before it. Raises ``ValueError`` for a line that doesn't read as Codex writes it.
    Only the lines that can matter are parsed, since a long conversation's rollout runs to many megabytes. A quote
    inside a message is escaped there, so no message can pass for one of these lines."""
    texts: list[str] = []
    for line in rollout:
        if b'"type":"compacted"' in line:
            texts = _developer_parts(_CompactionLine.model_validate_json(line).payload.replacement_history or ())
        elif b'"role":"developer"' in line:
            texts += _developer_parts([_MessageLine.model_validate_json(line).payload])
    return texts


def _developer_parts(messages: Iterable[_Message]) -> list[str]:
    return [
        part.text for message in messages if message.role == "developer"
        for part in message.content or () if part.text is not None
    ]


def text_to_send(*, text: str, held: Sequence[str] | None) -> str:
    """What to give a conversation so that ``text`` is the copy it follows: nothing when its newest copy is already
    ``text``, and otherwise ``text`` after a line that says it replaces the earlier ones. ``held`` is what
    ``developer_texts`` read, or None when the rollout couldn't be read. A conversation that can't be read gets the
    text, since a second copy costs less than an agent without its rules."""
    again = REPLACES_EARLIER + text
    for earlier in reversed(held or ()):
        if earlier in (text, again):
            return ""
        if earlier.startswith(REPLACES_EARLIER):
            break
    return again
