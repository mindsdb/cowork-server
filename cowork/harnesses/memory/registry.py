"""
This module defines the canonical slots for shared harness memory.

These slots have been based on the Anton's memory system.
When a new harness is onboarded, it's memory mechanim should be mapped to these canonical slots.
If a particular aspect of a new harness's memory does not adhere to these slots, a new slot can be created.
"""
from enum import StrEnum
from dataclasses import dataclass


class MemorySlot(StrEnum):
    PROFILE = "profile"
    RULES = "rules"
    LESSONS = "lessons"


class StandardSlot(StrEnum):
    """The user's standards. Factory keeps their versions beside the memory slots' (``StandardsStore``), but
    they are no memory slot: neither the Memories listing nor ``memory.md``'s slot section names them."""

    CODING = "coding"
    WRITING = "writing"
    REVIEW = "review"


@dataclass(frozen=True)
class SlotMeta:
    filename: str
    description: str


SLOT_REGISTRY: dict[MemorySlot, SlotMeta] = {
    MemorySlot.PROFILE: SlotMeta("profile.md", "User identity, preferences"),
    MemorySlot.RULES: SlotMeta("rules.md", "Behavioral gates"),
    MemorySlot.LESSONS: SlotMeta("lessons.md", "Agent-learned knowledge"),
}


STANDARD_REGISTRY: dict[StandardSlot, SlotMeta] = {
    StandardSlot.CODING: SlotMeta("coding.md", "Coding standards"),
    StandardSlot.WRITING: SlotMeta("writing.md", "Writing standards"),
    StandardSlot.REVIEW: SlotMeta("review.md", "Review standards"),
}

#: A slot whose versions Factory's writer keeps (``cowork.factory.memory_versions``).
VersionedSlot = MemorySlot | StandardSlot
