"""Both ways for the skill layers: which skill each Factory agent loads, at the head and at c65d15d95, a factory-m0
commit from before the skill layers, where every Factory skill is the packaged built-in.

skill_layers_both_ways.py seeds a person's machine for each scenario and asks its gos through the routes desktop
calls. The base rows come from fixtures/skill_layers_both_ways_c65d15d95.json, which the same module captured in a
worktree of c65d15d95 from that commit's own code. Each test here runs one scenario at the head and holds every cell to
its base row, except the cells ``CHANGES`` lists, each with the head's outcome and the reason it changed.
For Claude's shipped skills the comparison expects each referenced slug in cowork.requires to acquire the plugin's
namespace and every other byte to match the package. Codex snapshots keep the bare slugs. Plan, Build, Debug and Review
also load ``work-item-format``, a built-in that shipped after the base commit.

The numbers, over the 64 cells (``test_the_changes_and_their_numbers``):

- new catches: 9 cells, where the head loads the skill that the person, their team or the operator put in place of a
  built-in, which the base never read;
- new refusals or hides: 4 cells, 6.25 per 100 cells, each a case the head refuses or hides on purpose. A claiming skill
  that can't go in the bundle refuses the go, rather than run the built-in where the person replaced it. Codex keeps
  two skills of one name side by side, so a Factory task hides the other skill under a bundled name. None of the 51
  cells that must hold or stay free refuses or hides anything new;
- lost catches: 0. The base's own catch, a copy of a Factory skill in the user's Codex folder hidden from every task,
  holds.
"""

from pathlib import Path
from typing import Literal

import pytest
from pydantic import BaseModel

from cowork.factory.contract import ERROR_SKILL_HEADER, ERROR_SKILL_LAYER_HEADER
from cowork.factory.draft_prs import DRAFT_PR_AGENTS
from tests.factory import test_engine_launch
from tests.factory.skill_layers_both_ways import (
    SCENARIOS,
    CellOutcome,
    Row,
    Scenario,
    SkillAnswer,
    SkillLayerRuns,
    cell_id,
    run_claude_code_scenario,
    run_codex_scenario,
    skip_reason,
)
from tests.factory.test_launch_go import store  # noqa: F401 - the fixture

api = test_engine_launch.api
body = test_engine_launch.body
local_engine = test_engine_launch.local_engine

BASE_COMMIT = "c65d15d9546231ab734cd73be199b1a0c52b0e93"
BASE = SkillLayerRuns.model_validate_json(
    (Path(__file__).parent / "fixtures" / "skill_layers_both_ways_c65d15d95.json").read_text(encoding="utf-8"),
)
BASE_ROWS = {row.cell: row for row in BASE.rows}
CLAUDE_CODE = [scenario for scenario in SCENARIOS if scenario.route in ("go", "relaunch")]
CODEX = [scenario for scenario in SCENARIOS if scenario.route in ("engine_go", "code_task")]

#: The refusal of a go whose user's Build can't go in its bundle.
YOUR_BUILD_REFUSED = CellOutcome(status=409, detail="skill_unavailable", refused_skill={
    ERROR_SKILL_HEADER.lower(): "kickoff-ticket", ERROR_SKILL_LAYER_HEADER.lower(): "yours",
})
#: The files a thin skill of the user's carries at the head: the built-in it replaced, then its reference.
YOUR_FILES = ["replaced/built-in.md", "references/lint.md"]


class Change(BaseModel):
    """A cell whose head outcome differs from its base row, and why."""

    kind: Literal["catch", "refusal", "hide"]
    why: str
    #: The skill whose text and files the head answers in the base's place.
    skill: SkillAnswer | None = None
    #: The refusal the head answers.
    refusal: CellOutcome | None = None
    #: The skill Codex lists that the head hides.
    hides: str | None = None

    def head(self, *, base: CellOutcome) -> CellOutcome:
        if self.refusal is not None:
            return self.refusal
        if self.hides is not None:
            assert base.hidden is not None and base.hidden[self.hides] is False
            return base.model_copy(update={"hidden": {**base.hidden, self.hides: True}})
        assert self.skill is not None
        assert [skill.name for skill in base.skills].count(self.skill.name) == 1
        return base.model_copy(update={
            "skills": [self.skill if skill.name == self.skill.name else skill for skill in base.skills],
        })


CHANGES: dict[str, Change] = {
    "your_claiming_kickoff_ticket/small_fix/build": Change(
        kind="catch", skill=SkillAnswer(name="kickoff-ticket", text="yours", files=YOUR_FILES),
        why="The user's own Build claims the built-in (cowork.builtin), so Build loads it whole, with the shipped text "
            "beside it as replaced/built-in.md. The base read only the package.",
    ),
    "projects_limit_here/small_fix/build": Change(
        kind="catch", skill=SkillAnswer(name="kickoff-ticket", text="yours", files=YOUR_FILES),
        why="The same Build, limited to the work item's Project (alpha), reaches it, as its projects limit does in "
            "chat. Its twin, limited to another Project, stays the built-in.",
    ),
    "team_skill/small_fix/build": Change(
        kind="catch", skill=SkillAnswer(name="kickoff-ticket", text="team", files=["replaced/built-in.md"]),
        why="A team Git skill source switched on for the Project holds a claiming Build at its applied revision, "
            "which wins where no managed or user's skill holds the name. Its twin, a team Build that claims nothing, "
            "stays out.",
    ),
    "edited_seeded_copy/small_fix/build": Change(
        kind="catch",
        skill=SkillAnswer(name="kickoff-ticket", text="edited seeded copy", files=["replaced/built-in.md"]),
        why="The person added a line to the seeded copy, which still claims the built-in, so it no longer says what "
            "Cowork shipped and runs as theirs. Its twins, a copy with Finder's .DS_Store, an older shipped version "
            "and a copy switched off and on, stay the built-in.",
    ),
    "managed_skill/small_fix/build": Change(
        kind="catch", skill=SkillAnswer(name="kickoff-ticket", text="managed", files=["replaced/built-in.md"]),
        why="The operator's managed Build claims the built-in and wins over every other layer. Its twin, the same "
            "skill the person switched off for themselves, leaves the built-in.",
    ),
    "relaunch_after_an_edit/-/start_work": Change(
        kind="catch", skill=SkillAnswer(name="start-work", text="yours", files=YOUR_FILES),
        why="The restore reads back the bundle the go wrote, so the agent keeps the Start work it launched with, the "
            "user's, though they edited it after the go. The base answered the package on every relaunch.",
    ),
    "codex_your_claiming_start_work/small_fix/start_work": Change(
        kind="catch",
        skill=SkillAnswer(name="start-work", text="yours", files=["references/lint.md", "replaced/built-in.md"]),
        why="The engine task's snapshot bundles the user's Start work, as the Claude Code go does, and Codex lists it "
            "in the built-in's place.",
    ),
    "linked_skill_md/small_fix/build": Change(
        kind="catch", skill=SkillAnswer(name="kickoff-ticket", text="linked SKILL.md", files=YOUR_FILES),
        why="The user's Build keeps its SKILL.md as a link into their dotfiles, which the layer follows as chat does. "
            "Its twin, a whole folder linked into the store, stays out with a log line.",
    ),
    "file_under_the_limit/small_fix/build": Change(
        kind="catch", skill=SkillAnswer(name="kickoff-ticket", text="yours", files=YOUR_FILES),
        why="A 7 MB recording keeps the user's Build under the 8 MB limit per skill, so it goes in whole. The plugin's "
            "files leave the recording out, as they leave out every file that isn't UTF-8 text.",
    ),
    "nine_mb_file/small_fix/build": Change(
        kind="refusal", refusal=YOUR_BUILD_REFUSED,
        why="A 9 MB recording puts the user's Build over the 8 MB limit per skill. The go refuses with "
            "skill_unavailable and names the skill and its layer, rather than run the built-in where the person "
            "replaced it. The base never read the skill and launched the package.",
    ),
    "unreadable_file/small_fix/build": Change(
        kind="refusal", refusal=YOUR_BUILD_REFUSED,
        why="A reference file the server can't read refuses the go the same way, rather than run the built-in or a "
            "Build without its file. Its twin, the same file in a chat skill that claims nothing, launches.",
    ),
    "codex_home_same_name/small_fix/start_work": Change(
        kind="hide", hides="codex_home:start-work",
        why="Codex keeps two skills of one name side by side, so a Factory task hides the start-work in the user's "
            "own Codex folder, and the agent finds only the bundled one. Its twin, my-notes there, stays listed, and "
            "a Code New task hides neither.",
    ),
    "repository_same_name/small_fix/start_work": Change(
        kind="hide", hides="repository:start-work",
        why="The same hide reaches the repository's own start-work, since the hide holds in every scope Codex lists "
            "(Q3, option b). Its twin, the repository's lint-rules, stays listed.",
    ),
}


def as_the_head_answers(*, outcome: CellOutcome) -> CellOutcome:
    """A base row in the head's terms. The base's plugin skill was its SKILL.md alone and its answer had no files
    field, which the head answers as an empty list."""
    return outcome.model_copy(update={"skills": [
        skill if skill.files is not None else skill.model_copy(update={"files": []}) for skill in outcome.skills
    ]})


def expected(*, cell: str) -> CellOutcome:
    """Apply the newer skill requirements and the outcome in ``CHANGES`` to the base row."""
    row = BASE_ROWS[cell]
    base = as_the_head_answers(outcome=row.outcome)
    # Plan uses the ticket guidance and agents opening PRs use the PR shape.
    if row.flow_agent in {"start_work", *DRAFT_PR_AGENTS} and base.skills:
        shape = SkillAnswer(name="work-item-format", text="shipped", files=[])
        hidden = base.hidden
        if hidden is not None:
            hidden = {**hidden, "bundle:work-item-format": False}
        base = base.model_copy(update={"skills": [*base.skills, shape], "hidden": hidden})
    change = CHANGES.get(cell)
    return base if change is None else change.head(base=base)


def cells_of(*, scenario: Scenario) -> list[str]:
    return [cell_id(scenario=scenario.id, work_kind=work_kind, flow_agent=flow_agent)
            for work_kind, flow_agent in scenario.agents]


def check_rows(*, scenario: Scenario, rows: list[Row]) -> None:
    assert [row.cell for row in rows] == cells_of(scenario=scenario)
    for row in rows:
        why = CHANGES[row.cell].why if row.cell in CHANGES else "unchanged from the base"
        assert row.outcome == expected(cell=row.cell), f"{row.cell}: {why}"


def caught(*, outcome: CellOutcome) -> set[str]:
    """What an outcome catches: each skill it loads that isn't the package's, and each listed skill it hides."""
    return {f"{skill.name}: {skill.text}" for skill in outcome.skills if skill.text != "shipped"} | {
        label for label, hidden in (outcome.hidden or {}).items() if hidden
    }


@pytest.mark.parametrize("scenario", CLAUDE_CODE, ids=lambda scenario: scenario.id)
async def test_a_claude_code_scenario_answers_as_the_base_but_for_its_listed_changes(
    store, tmp_path, monkeypatch, request, scenario,  # noqa: F811 - the fixture
):
    if reason := skip_reason(scenario=scenario):
        pytest.skip(reason)
    managed = request.getfixturevalue("managed_dir").skills_dir if scenario.managed else None
    check_rows(scenario=scenario, rows=await run_claude_code_scenario(
        scenario=scenario, store=store, managed_skills=managed, tmp_path=tmp_path, monkeypatch=monkeypatch,
        claude_requires=True,
    ))


@pytest.mark.parametrize("scenario", CODEX, ids=lambda scenario: scenario.id)
async def test_a_codex_scenario_answers_as_the_base_but_for_its_listed_changes(
    api, body, local_engine, factory_home, tmp_path, monkeypatch, scenario,
):
    if reason := skip_reason(scenario=scenario):
        pytest.skip(reason)
    check_rows(scenario=scenario, rows=await run_codex_scenario(
        scenario=scenario, api=api, body=body, local_engine=local_engine, factory_home=factory_home,
        tmp_path=tmp_path, monkeypatch=monkeypatch,
    ))


def test_the_base_ran_every_cell_at_its_commit():
    assert BASE.commit == BASE_COMMIT
    assert [row.cell for row in BASE.rows] == [cell for scenario in SCENARIOS for cell in cells_of(scenario=scenario)]
    assert set(CHANGES) <= set(BASE_ROWS)


def test_the_changes_and_their_numbers():
    groups = {cell: scenario.group for scenario in SCENARIOS for cell in cells_of(scenario=scenario)}
    # Every cell that must change, or that the head newly refuses or hides, changed in the way its group names, and
    # no cell that must hold or stay free changed.
    assert {cell for cell, group in groups.items() if group in ("must_change", "new_refusal_or_hide")} == set(CHANGES)
    for cell, change in CHANGES.items():
        assert groups[cell] == ("must_change" if change.kind == "catch" else "new_refusal_or_hide"), cell
    catches = [cell for cell, change in CHANGES.items() if change.kind == "catch"]
    flagged = [cell for cell, change in CHANGES.items() if change.kind != "catch"]
    lost = [cell for cell in BASE_ROWS if caught(outcome=BASE_ROWS[cell].outcome) - caught(outcome=expected(cell=cell))]
    held = [cell for cell in BASE_ROWS if caught(outcome=BASE_ROWS[cell].outcome)]
    free = [cell for cell, group in groups.items() if group in ("must_hold", "must_stay_free")]
    assert (len(BASE.rows), len(catches), len(flagged), 100 * len(flagged) / len(BASE.rows)) == (64, 9, 4, 6.25)
    assert (len(free), lost) == (51, [])
    assert held == ["codex_home_marked_copy/small_fix/start_work", "code_new_task/-/build"]
