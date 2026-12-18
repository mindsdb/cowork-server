"""Both ways for the user's standards: every flow agent on Claude Code, a Codex tab and a Codex · MindsHub engine
session, at its go and at its relaunch, with Memory on and off, through the routes desktop calls
(both_ways_standards.py). The base launches come from the fixture below, which the same module captured with no
standard saved, in an export of the tree that adds it: factory-m0 at 4ce9ed78f with the Claude Code frame's plan mode
lines. Against the earlier capture at bde243d45, which has no standards, only the Claude Code launches change, and
only by those lines. 4ce9ed78f names the factory-m0 commit this tree had merged in when it captured the fixture, not a
commit that produces the file: an export of 4ce9ed78f gives the Claude Code texts without the plan mode lines, so a
recapture runs in the tree that adds the fixture.
The test reads Review's and PR review's sign-off stop and Plan's ticket approval in the head's words,
each frame's sentence on the work item note's append, which the head's sidecar serves and the base's did not, with
Claude Code's plan mode line, which names appends (both_ways_frame.with_head_note_append), and Start work's hand-off
summary, which carries the ticket draft only (both_ways_frame.with_head_plan_hand_off). Start work's frame names no
append, so it keeps the base's words there but for its plan mode line.

With no standard saved, every agent gets the base's memory.md and engine instructions byte for byte, but for the memory
proposal instruction that ends an engine session's instructions, whose lines on repository facts came after the base
(``BASE_MEMORY_PROPOSAL_INSTRUCTION``). With all three saved, each agent gets exactly the standards it takes, with
Memory on and off alike: after the rest of a hosted tab's memory.md, and in an engine session's instructions after its
memory and before the memory proposal instruction. An engine session's go still answers an empty memory.md. Review's
and PR review's frames gained a line after the base, right after the one that reads the work item, that has the agent
list its provisional findings before it reads a repository's facts. Their hand-offs now send counts in the findings
argument (``with_review_findings``).
Every Claude Code frame gained a line after the base, right before its last lines, that has the agent run a
command that only reads in its own Bash call (``both_ways_frame.with_head_reads_apart``).

One case changes with the draft PR tool. The base's Build and Debug frames end with a hand-off that offers Start
Review on Sign off. With ``pr_create_draft`` served, the head's Build and Debug open their draft PRs after Sign off and
then name Review themselves, and Review's frame gains a Push fixes line before its hand-off
(``both_ways_draft_prs.with_draft_pr_hand_off``). The fixture keeps the base's text, and
``test_the_draft_pr_hand_off_changes_only_the_frames_of_the_agents_that_push`` pins which launches change.

To capture the base again after a launch's text changes, export the tree to capture with `git archive`, and run its
tests/factory/both_ways_standards.py there as a test file with STANDARDS_BOTH_WAYS_CAPTURE naming this fixture's path
and STANDARDS_BOTH_WAYS_COMMIT the full factory-m0 commit the tree merged in last.
"""

from collections.abc import Callable
from pathlib import Path

import pytest

from cowork.factory.draft_prs import DRAFT_PR_AGENTS
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.launch_frame import ANSWER_END_TEXT, FINDINGS_BEFORE_FACTS, FINDINGS_FIRST_AGENTS
from cowork.factory.memory_instructions import MEMORY_PROPOSAL_INSTRUCTION
from cowork.factory.standards import STANDARDS_HEADING, STANDARDS_PRECEDENCE
from cowork.factory.standards_contract import FACTORY_STANDARD_PATH
from cowork.factory.work_item_contracts import FlowAgent
from cowork.harnesses.memory.registry import STANDARD_REGISTRY, StandardSlot
from tests.factory.both_ways_draft_prs import with_draft_pr_hand_off
from tests.factory.both_ways_frame import (
    REACH_OTHER_AGENTS, with_default_factory_instructions, with_head_reads_apart,
    with_head_names, with_head_note_append, with_head_plan_hand_off, with_head_review_writes, with_head_send_back,
    with_head_sign_off_and_ticket,
)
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
BASE = StandardsLaunches.model_validate_json(with_head_review_writes(with_head_send_back(with_head_names(with_head_plan_hand_off(with_head_sign_off_and_ticket(
    (Path(__file__).parent / "fixtures" / "standards_launches_4ce9ed78f.json").read_text(encoding="utf-8"),
))))))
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


#: The memory proposal instruction that ends every engine session's instructions at the base. Repository facts came
#: after the base and add lines to it on reading and citing a repository's facts, so the head ends an engine session's
#: instructions with ``MEMORY_PROPOSAL_INSTRUCTION`` instead.
BASE_MEMORY_PROPOSAL_INSTRUCTION = (
    "When the user corrects you or states a preference for later work, call memory_propose once "
    "with the rule and the user's exact typed words as quote, without asking first, then keep working. "
    "A one-off instruction for the current task is not a rule."
)


def _with_head_instruction(launch: StandardsLaunch) -> StandardsLaunch:
    """``launch`` with the head's memory proposal instruction in place of the base's, which ends an engine session's
    instructions."""
    if launch.engine_instructions is None:
        return launch
    assert launch.engine_instructions.endswith(BASE_MEMORY_PROPOSAL_INSTRUCTION)
    before = launch.engine_instructions.removesuffix(BASE_MEMORY_PROPOSAL_INSTRUCTION)
    return launch.model_copy(update={"engine_instructions": before + MEMORY_PROPOSAL_INSTRUCTION})


#: The frame's line that reads the work item, which the head's Review and PR review frames follow with
#: ``FINDINGS_BEFORE_FACTS``.
READ_ITEM_LINE = "Read the work item, its description and its gates"


def with_review_findings(text: str, *, agent: str) -> str:
    """Read a captured Review or PR review frame with its provisional findings line and typed findings hand-off."""
    before, after = {
        "review": ("a findings object with numeric raised, confirmed and refuted counts, zeroes included",
                   "what the fixes and checks found, and what stayed pending"),
        "pr_review": ("a findings object with raised, confirmed and refuted counts, and which comments posted",
                      "which comments posted"),
    }[agent]
    summary = f"The summary carries {before}."
    assert text.count(summary) == 1
    text = text.replace(summary, f"The summary carries {after}. Send raised, confirmed and refuted as numbers "
                                 "in the findings argument, including zeroes.")
    lines = text.split("\n")
    at, = (index for index, line in enumerate(lines) if line.startswith(READ_ITEM_LINE))
    return "\n".join([*lines[:at + 1], FINDINGS_BEFORE_FACTS, *lines[at + 1:]])


def _with_head_frame(launch: StandardsLaunch) -> StandardsLaunch:
    """A Review or PR review ``launch`` with the head's findings instructions in the text that holds its frame:
    a Claude Code agent's memory.md or an engine session's instructions. A Codex tab's text holds no frame."""
    if launch.case.flow_agent not in FINDINGS_FIRST_AGENTS:
        return launch
    return launch.model_copy(update={
        field: with_review_findings(text, agent=launch.case.flow_agent) for field in ("memory_md", "engine_instructions")
        if (text := getattr(launch, field)) is not None and READ_ITEM_LINE in text
    })


#: The fields of a launch that hold its frame: a Claude Code agent's memory.md and an engine session's instructions.
FRAME_FIELDS = ("memory_md", "engine_instructions")


def _with_draft_pr_hand_off(launch: StandardsLaunch) -> StandardsLaunch:
    """``launch`` with the head's hand-off for a sidecar that serves ``pr_create_draft``, in the text that holds its
    frame."""
    return launch.model_copy(update={
        field: with_draft_pr_hand_off(text) for field in FRAME_FIELDS if (text := getattr(launch, field)) is not None
    })


def _with_head_note_append(launch: StandardsLaunch) -> StandardsLaunch:
    """``launch`` with the head's mentions of the note's append, in the text that holds its frame."""
    return launch.model_copy(update={
        field: with_head_note_append(text, agent=launch.case.flow_agent) for field in FRAME_FIELDS
        if (text := getattr(launch, field)) is not None
    })


#: The sentence that ends every frame's hand-off, which the head's Answer precedes with ``ANSWER_END_TEXT``.
NEVER_START_NEXT = " Never start the next agent yourself."


def _with_answer_end(launch: StandardsLaunch) -> StandardsLaunch:
    """An Answer ``launch`` with the head's last hand-off line, that End agent closes the question, in the text that
    holds its frame."""
    if launch.case.flow_agent != "answer":
        return launch
    update = {}
    for field in FRAME_FIELDS:
        if (text := getattr(launch, field)) is not None and NEVER_START_NEXT in text:
            assert text.count(NEVER_START_NEXT) == 1
            update[field] = text.replace(NEVER_START_NEXT, f" {ANSWER_END_TEXT}{NEVER_START_NEXT}")
    return launch.model_copy(update=update)


def _with_head_reads_apart(launch: StandardsLaunch) -> StandardsLaunch:
    """A Claude Code ``launch`` with the head's line on running reads in their own Bash call, in its memory.md."""
    if launch.case.harness != "claude_code" or launch.memory_md is None or REACH_OTHER_AGENTS not in launch.memory_md:
        return launch
    return launch.model_copy(update={"memory_md": with_head_reads_apart(launch.memory_md)})


def _base(case: StandardsCase) -> list[StandardsLaunch]:
    # The historical draft PR substitution recognizes Review by its original summary.
    launches = [_with_head_reads_apart(_with_answer_end(_with_head_frame(_with_draft_pr_hand_off(
                    _with_head_instruction(_with_head_note_append(launch))))))
                for launch in BASE.launches if launch.case == case]
    # The runtime's engine instructions carry the rules. Its go still returns empty memory_md.
    field = "engine_instructions" if case.harness == "codex_engine" else "memory_md"
    return [launch.model_copy(update={field: with_default_factory_instructions(getattr(launch, field), agent=case.flow_agent)})
            for launch in launches]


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


def test_the_draft_pr_hand_off_changes_only_the_frames_of_the_agents_that_push():
    """Every launch of Build, Debug and Review whose text holds a frame changes, and no other launch does. At the base,
    Build's and Debug's frames offer Start Review on Sign off."""
    changed = [launch for launch in BASE.launches if _with_draft_pr_hand_off(launch) != launch]
    # A Codex tab's text holds no frame.
    assert changed == [launch for launch in BASE.launches
                       if launch.case.flow_agent in DRAFT_PR_AGENTS and launch.case.harness != "codex_tab"]
    assert all("On Sign off, Cowork offers Start Review." in (launch.memory_md or launch.engine_instructions)
               for launch in changed if launch.case.flow_agent != "review")


@pytest.mark.parametrize("case", CASES, ids=case_id)
async def test_no_standards_launch_as_the_base(store, stored_memory_enabled, case):
    head = await _run(store=store, stored_memory_enabled=stored_memory_enabled, case=case, standards=False)
    assert head == _base(case)


@pytest.mark.parametrize("case", CASES, ids=case_id)
async def test_all_three_standards_add_only_those_the_agent_takes(store, stored_memory_enabled, case):
    head = await _run(store=store, stored_memory_enabled=stored_memory_enabled, case=case, standards=True)
    assert head == [_with_standards(launch) for launch in _base(case)]
