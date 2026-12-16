"""Built-in skills stay under anton's large-skill size unless listed here.

Past 8192 characters of instructions anton's recall_skill hands the agent an
excerpt matched to the request instead of the whole skill. For a procedure
that can drop a step the request didn't name: the presentations skill at 8743
characters lost its story section on an ordinary deck request.
"""
import re
from pathlib import Path

import pytest

ANTON_LARGE_SKILL_CHARS = 8192
BUILTINS = Path(__file__).resolve().parent.parent / "cowork" / "skills_builtin"
# Already over the line, and recalled as excerpts today. The three Factory skills
# came from factory-m0 over the line and are due a trim.
KNOWN_LARGE = {
    "documents", "pdf", "thermo-nuclear-code-quality-review",
    "coordinator", "findings-format", "kickoff-ticket",
}


def _instructions(skill_md: Path) -> str:
    text = skill_md.read_text(encoding="utf-8")
    front = re.match(r"^---\n.*?\n---\n", text, re.S)
    return (text[front.end():] if front else text).strip()


@pytest.mark.parametrize(
    "skill_md",
    sorted(p for p in BUILTINS.glob("*/SKILL.md") if p.parent.name not in KNOWN_LARGE),
    ids=lambda p: p.parent.name,
)
def test_builtin_skill_is_recalled_whole(skill_md: Path):
    size = len(_instructions(skill_md))
    assert size <= ANTON_LARGE_SKILL_CHARS, (
        f"{skill_md.parent.name} instructions are {size} characters; anton excerpts a skill over "
        f"{ANTON_LARGE_SKILL_CHARS}, so move request-specific steps into the request that needs them"
    )


def test_known_large_list_names_only_large_builtins():
    for name in KNOWN_LARGE:
        assert len(_instructions(BUILTINS / name / "SKILL.md")) > ANTON_LARGE_SKILL_CHARS, name
