"""The presentations skill stays under anton's large-skill size.

Past 8192 characters of instructions anton's recall_skill hands the agent an
excerpt matched to the request instead of the whole skill, which can drop the
story and outline steps from an ordinary deck request.
"""
import re
from pathlib import Path

ANTON_LARGE_SKILL_CHARS = 8192
SKILL = Path(__file__).resolve().parent.parent / "cowork" / "skills_builtin" / "presentations" / "SKILL.md"


def test_presentations_skill_is_recalled_whole():
    text = SKILL.read_text(encoding="utf-8")
    front = re.match(r"^---\n.*?\n---\n", text, re.S)
    body = text[front.end():].strip() if front else text.strip()
    assert len(body) <= ANTON_LARGE_SKILL_CHARS, (
        f"presentations instructions are {len(body)} characters; anton excerpts a skill over "
        f"{ANTON_LARGE_SKILL_CHARS}, so move request-specific steps into the request that needs them"
    )
