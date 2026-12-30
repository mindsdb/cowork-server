"""The skills Cowork supplies to its agent, and the product facts the direct answer inlines.

A turn on this server reads them from the harness's own skills (HOST_SKILLS_DIR).
A cloud turn carries them in its skills block.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

from cowork.schemas.turn_skills import TurnSkillEntry, TurnSkills

PRODUCT_SKILL = "cowork-product"
INLINE_PAGES_SKILL = "inline-pages"
DASHBOARD_SKILL = "build-html-dashboard"


@cache
def _entry(slug: str) -> TurnSkillEntry:
    from cowork.harnesses.anton_harness.harness import HOST_SKILLS_DIR

    return TurnSkillEntry(files={"SKILL.md": (HOST_SKILLS_DIR / slug / "SKILL.md").read_text(encoding="utf-8")})


def with_host_skills(skills: TurnSkills) -> TurnSkills:
    """A cloud turn's skills plus Cowork's own: a person's own page skill wins, a person's `cowork-product` never does.
    Cowork's go first, so an oversized request drops them last, `inline-pages` before the dashboard skill it needs."""
    ours = [PRODUCT_SKILL, *(slug for slug in (DASHBOARD_SKILL, INLINE_PAGES_SKILL) if slug not in skills)]
    return {slug: _entry(slug) for slug in ours} | {slug: entry for slug, entry in skills.items() if slug != PRODUCT_SKILL}


@cache
def product_facts() -> str:
    """The product skill's body. Never a user's own skill of that name."""
    from anton.core.memory.skills import SkillStore

    from cowork.harnesses.anton_harness.harness import HOST_SKILLS_DIR

    store = SkillStore(root=Path("/nonexistent/cowork-product-facts"), extra_roots=[HOST_SKILLS_DIR])
    return store.load(PRODUCT_SKILL).declarative_md.strip()
