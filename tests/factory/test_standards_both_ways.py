"""Both ways for the user's standards: every flow agent on Claude Code, a Codex tab and a Codex · MindsHub engine
session, at its go and at its relaunch, with Memory on and off, through the routes desktop calls
(both_ways_standards.py). The base launches come from the fixture below, which the same module captured with no
standard saved, in an export of the tree that adds it: factory-m0 at 4ce9ed78f with the Claude Code frame's plan mode
lines. Against the earlier capture at bde243d45, which has no standards, only the Claude Code launches change, and
only by those lines. 4ce9ed78f names the factory-m0 commit this tree merged in last, not a commit that produces the
file: an export of 4ce9ed78f gives the Claude Code texts without the plan mode lines, so a recapture runs in the tree
that adds the fixture.

With no standard saved, every agent gets the base's memory.md and engine instructions byte for byte. With all three
saved, each agent gets exactly the standards it takes, with Memory on and off alike: after the rest of a hosted tab's
memory.md, and in an engine session's instructions after its memory and before the memory proposal instruction. An
engine session's go still answers an empty memory.md.

To capture the base again after a launch's text changes, export the tree to capture with `git archive`, and run its
tests/factory/both_ways_standards.py there as a test file with STANDARDS_BOTH_WAYS_CAPTURE naming this fixture's path
and STANDARDS_BOTH_WAYS_COMMIT the full factory-m0 commit the tree merged in last.
"""

from collections.abc import Callable
from pathlib import Path

import pytest

from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.memory_instructions import MEMORY_PROPOSAL_INSTRUCTION
from cowork.factory.standards import STANDARDS_HEADING, STANDARDS_PRECEDENCE
from cowork.factory.standards_contract import FACTORY_STANDARD_PATH
from cowork.factory.work_item_contracts import FlowAgent
from cowork.harnesses.memory.registry import STANDARD_REGISTRY, StandardSlot
from tests.factory.both_ways_standards import (
    CASES,
    StandardsCase,
    StandardsLaunch,
    StandardsLaunches,
    case_id,
    run_standards_case,
)
from tests.factory.test_launch_go import OWNER, Store, _client, store  # noqa: F401 - store is a fixture
from tests.factory.test_start_box import START

BASE_COMMIT = "4ce9ed78f41e923061241559b04bb97873ed938b"
BASE = StandardsLaunches.model_validate_json(
    (Path(__file__).parent / "fixtures" / "standards_launches_4ce9ed78f.json").read_text(encoding="utf-8"),
)
CODING, WRITING, REVIEW = StandardSlot.CODING, StandardSlot.WRITING, StandardSlot.REVIEW
#: Each standard as the user saves it.
TEXTS = {
    CODING: "- Name every new test file with a _spec suffix.\n- Prefer typed models over loose dicts.",
    WRITING: "Write full sentences that keep their articles.",
    REVIEW: "Name the file and line of each finding.",
}
#: The standards each agent takes, in the order it gets them, as the rows of Standards and learning name them.
TAKES: dict[FlowAgent, tuple[StandardSlot, ...]] = {
    "start_work": (WRITING,), "build": (CODING, WRITING), "review": (CODING, WRITING, REVIEW),
    "debug": (CODING, WRITING), "answer": (WRITING,), "pr_review": (CODING, WRITING, REVIEW), "coordinator": (WRITING,),
}


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    """The standards' saves, the relaunch route and the engine's go act for the signed-in account."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)


def _base(case: StandardsCase) -> list[StandardsLaunch]:
    return [launch for launch in BASE.launches if launch.case == case]


async def _run(
    *, store: Store, stored_memory_enabled: Callable[[str], None], case: StandardsCase, standards: bool,
) -> list[StandardsLaunch]:
    async with _client() as client:
        if standards:
            for kind, text in TEXTS.items():
                saved = await client.put(FACTORY_STANDARD_PATH.format(kind=kind.value), headers=START,
                                         json={"text": text, "source_name": f"{kind.value}.md"})
                assert saved.status_code == 200, saved.text
        return await run_standards_case(
            client=client, store=store, case=case, stored_memory_enabled=stored_memory_enabled,
        )


def _with_standards(launch: StandardsLaunch) -> StandardsLaunch:
    """``launch`` with the standards its agent takes where the head adds them: after a hosted tab's memory.md, and
    before an engine session's memory proposal instruction."""
    sections = [f"## {STANDARD_REGISTRY[kind].description}\n{TEXTS[kind]}" for kind in TAKES[launch.case.flow_agent]]
    block = "\n\n".join((STANDARDS_HEADING, STANDARDS_PRECEDENCE, *sections))
    if launch.engine_instructions is None:
        return launch.model_copy(update={"memory_md": "\n\n".join(filter(None, (launch.memory_md, block)))})
    assert launch.engine_instructions.endswith(MEMORY_PROPOSAL_INSTRUCTION)
    before = launch.engine_instructions.removesuffix(MEMORY_PROPOSAL_INSTRUCTION).removesuffix("\n\n")
    return launch.model_copy(update={"engine_instructions": "\n\n".join((before, block, MEMORY_PROPOSAL_INSTRUCTION))})


def test_the_fixture_holds_every_case_at_the_base():
    assert BASE.commit == BASE_COMMIT
    assert [(launch.case, launch.step) for launch in BASE.launches] == [
        (case, step) for case in CASES for step in ("go", "relaunch")
    ]


@pytest.mark.parametrize("case", CASES, ids=case_id)
async def test_no_standards_launch_as_the_base(store, stored_memory_enabled, case):
    head = await _run(store=store, stored_memory_enabled=stored_memory_enabled, case=case, standards=False)
    assert head == _base(case)


@pytest.mark.parametrize("case", CASES, ids=case_id)
async def test_all_three_standards_add_only_those_the_agent_takes(store, stored_memory_enabled, case):
    head = await _run(store=store, stored_memory_enabled=stored_memory_enabled, case=case, standards=True)
    assert head == [_with_standards(launch) for launch in _base(case)]
