"""Cowork's own skills that every turn can recall, and the product facts the direct answer inlines.

A turn on this server reads them from the harness's own skills (HOST_SKILLS_DIR).
A cloud turn carries them in its skills block.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

from cowork.schemas.turn_skills import TurnSkillEntry, TurnSkills

PRODUCT_SKILL = "cowork-product"


@cache
def _entry(slug: str) -> TurnSkillEntry:
    from cowork.harnesses.anton_harness.harness import HOST_SKILLS_DIR

    return TurnSkillEntry(files={"SKILL.md": (HOST_SKILLS_DIR / slug / "SKILL.md").read_text(encoding="utf-8")})


def with_host_skills(skills: TurnSkills) -> TurnSkills:
    """A cloud turn's skills plus the product skill, which replaces a person's of the same name.
    First in the block, so an oversized request drops it after every other on-demand skill."""
    return {PRODUCT_SKILL: _entry(PRODUCT_SKILL), **{slug: entry for slug, entry in skills.items() if slug != PRODUCT_SKILL}}


@cache
def product_facts() -> str:
    """The product skill's body. Never a user's own skill of that name."""
    from anton.core.memory.skills import SkillStore

    from cowork.harnesses.anton_harness.harness import HOST_SKILLS_DIR

    store = SkillStore(root=Path("/nonexistent/cowork-product-facts"), extra_roots=[HOST_SKILLS_DIR])
    return store.load(PRODUCT_SKILL).declarative_md.strip()
