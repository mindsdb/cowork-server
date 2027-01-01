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
Build's and Review's frames gained a sentence after the base, right after their job skill's name, that has the agent
load the shared review skill with it (``both_ways_frame.with_head_shared_review``). Review's
frame lost its last stop, Ask for reviews, and gained a line on the PR's threads (``both_ways_frame.with_head_review_end``).

One case changes with the draft PR tool. The base's Build and Debug frames end with a hand-off that offers Start
Review on Sign off. With ``pr_create_draft`` served, the head's Build and Debug open their draft PRs after Sign off and
then name Review themselves, and Review's frame gains a Push fixes line before its hand-off
(``both_ways_draft_prs.with_draft_pr_hand_off``). The fixture keeps the base's text, and
``test_the_draft_pr_hand_off_changes_only_the_frames_of_the_agents_that_push`` pins which launches change.

To capture the base again after a launch's text changes, export the tree to capture with `git archive`, and run its
tests/factory/both_ways_standards.py there as a test file with STANDARDS_BOTH_WAYS_CAPTURE naming this fixture's path
and STANDARDS_BOTH_WAYS_COMMIT the full factory-m0 commit the tree merged in last.

The team's files run both ways too. A team source that is switched off changes no launch. Switched on, it adds the
team's standards that each agent takes and the user hasn't saved, and then its instruction file, after the user's
standards on every harness. Anton's base turns come from their own fixture (``ANTON_FIXTURE``), captured at
08fd3765f, before a team source reached an agent's text.
"""

from collections.abc import Callable, Collection
from pathlib import Path

import pytest

from cowork.factory.draft_prs import DRAFT_PR_AGENTS
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.launch_frame import ANSWER_END_TEXT, FINDINGS_BEFORE_FACTS, FINDINGS_FIRST_AGENTS
from cowork.factory.memory_instructions import MEMORY_PROPOSAL_INSTRUCTION
from cowork.factory.standards import STANDARDS_HEADING, STANDARDS_PRECEDENCE, TEAM_BEFORE_MEMORY_PRECEDENCE, TEAM_PRECEDENCE
from cowork.factory.standards_contract import FACTORY_STANDARD_PATH
from cowork.factory.work_item_contracts import FlowAgent
from cowork.harnesses.memory.registry import STANDARD_REGISTRY, StandardSlot
from tests.factory.both_ways_draft_prs import with_draft_pr_hand_off
from tests.factory.both_ways_frame import (
    REACH_OTHER_AGENTS, with_default_factory_instructions, with_head_reads_apart,
    with_head_names, with_head_note_append, with_head_plan_hand_off, with_head_send_back,
    with_head_review_end, with_head_shared_review, with_head_sign_off_and_ticket,
)
from tests.factory.both_ways_standards import (  # noqa: F401 - anton_store and starts are fixtures
    ANTON_AGENTS,
    CASES,
    AntonTurn,
    AntonTurns,
    StandardsCase,
    StandardsLaunch,
    StandardsLaunches,
    TeamSource,
    add_team_source,
    anton_store,
    case_id,
    run_anton_case,
    run_standards_case,
    starts,
)
from tests.factory.test_launch_go import OWNER, Store, _client, store  # noqa: F401 - store is a fixture
from tests.factory.test_start_box import START, api, body  # noqa: F401 - api and body are fixtures
from tests.factory.test_writer_relaunch import repository  # noqa: F401 - a fixture

BASE_COMMIT = "4ce9ed78f41e923061241559b04bb97873ed938b"
BASE = StandardsLaunches.model_validate_json(with_head_send_back(with_head_names(with_head_plan_hand_off(with_head_sign_off_and_ticket(
    (Path(__file__).parent / "fixtures" / "standards_launches_4ce9ed78f.json").read_text(encoding="utf-8"),
)))))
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
                   "what the fixes and checks found"),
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


def _with_head_shared_review(launch: StandardsLaunch) -> StandardsLaunch:
    """A Build or Review ``launch`` with the head's sentence on the shared review skill, in the text that holds its
    frame."""
    return launch.model_copy(update={
        field: with_head_shared_review(text, agent=launch.case.flow_agent) for field in FRAME_FIELDS
        if (text := getattr(launch, field)) is not None
    })


def _with_head_review_end(launch: StandardsLaunch) -> StandardsLaunch:
    """A Review ``launch`` whose frame ends at the sign-off stop, as the head's does."""
    return launch.model_copy(update={
        field: with_head_review_end(text, agent=launch.case.flow_agent) for field in FRAME_FIELDS
        if (text := getattr(launch, field)) is not None
    })


def _base(case: StandardsCase) -> list[StandardsLaunch]:
    # The historical draft PR substitution recognizes Review by its original summary.
    launches = [_with_head_review_end(_with_head_shared_review(_with_head_reads_apart(_with_answer_end(_with_head_frame(_with_draft_pr_hand_off(
                    _with_head_instruction(_with_head_note_append(launch))))))))
                for launch in BASE.launches if launch.case == case]
    # The runtime's engine instructions carry the rules. Its go still returns empty memory_md.
    field = "engine_instructions" if case.harness == "codex_engine" else "memory_md"
    return [launch.model_copy(update={field: with_default_factory_instructions(getattr(launch, field), agent=case.flow_agent)})
            for launch in launches]


async def _run(
    *, store: Store, stored_memory_enabled: Callable[[str], None], case: StandardsCase,
    standards: Collection[StandardSlot],
) -> list[StandardsLaunch]:
    async with _client() as client:
        for kind in standards:
            saved = await client.put(FACTORY_STANDARD_PATH.format(kind=kind.value), headers=START,
                                     json={"text": TEXTS[kind], "source_name": f"{kind.value}.md"})
            assert saved.status_code == 200, saved.text
        return await run_standards_case(
            client=client, store=store, case=case, stored_memory_enabled=stored_memory_enabled,
        )


#: The team's repository: a standard of every kind, and an instruction file for every agent.
TEAM_STANDARDS = {
    CODING: ("standards/coding-standards.md", "Team: keep each function short."),
    WRITING: ("standards/writing-register.md", "Team: write in the present tense."),
    REVIEW: ("standards/review-rules.md", "Team: run the change before you review it."),
}
TEAM_INSTRUCTIONS = ("AGENTS.md", "Team: ask before you add a dependency.")
TEAM_FILES = {path: text.encode() for path, text in (*TEAM_STANDARDS.values(), TEAM_INSTRUCTIONS)}


def _own_block(*, flow_agent: FlowAgent, saved: Collection[StandardSlot]) -> str:
    """The user's ``saved`` standards that ``flow_agent`` takes, or "" for none."""
    sections = [f"## {STANDARD_REGISTRY[kind].description}\n{TEXTS[kind]}" for kind in TAKES[flow_agent] if kind in saved]
    return "\n\n".join((STANDARDS_HEADING, STANDARDS_PRECEDENCE, *sections)) if sections else ""


def _team_block(
    *, flow_agent: FlowAgent, saved: Collection[StandardSlot], revision: str, precedence: str = TEAM_PRECEDENCE,
) -> str:
    """What the team's files add for ``flow_agent`` when the user has ``saved`` standards of their own."""

    def section(title: str, path: str, text: str) -> str:
        return f'## {title} from Team standards at {revision[:12]}: "{path}"\n{text}'

    standards = [section(STANDARD_REGISTRY[kind].description, *TEAM_STANDARDS[kind])
                 for kind in TAKES[flow_agent] if kind not in saved]
    instructions = section("AGENTS.md", *TEAM_INSTRUCTIONS)
    if not standards:
        return "\n\n".join(("# Your team's instructions", precedence, instructions))
    return "\n\n".join(("# Your team's standards", precedence, *standards, "# Your team's instructions", instructions))


def _with_blocks(launch: StandardsLaunch, *blocks: str) -> StandardsLaunch:
    """``launch`` with ``blocks`` where the head adds them: after a hosted tab's memory.md, and before an engine
    session's memory proposal instruction."""
    if launch.engine_instructions is None:
        return launch.model_copy(update={"memory_md": "\n\n".join(filter(None, (launch.memory_md, *blocks)))})
    assert launch.engine_instructions.endswith(MEMORY_PROPOSAL_INSTRUCTION)
    before = launch.engine_instructions.removesuffix(MEMORY_PROPOSAL_INSTRUCTION).removesuffix("\n\n")
    return launch.model_copy(update={
        "engine_instructions": "\n\n".join(filter(None, (before, *blocks, MEMORY_PROPOSAL_INSTRUCTION))),
    })


def _team_source(store: Store, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TeamSource:
    return add_team_source(
        root=tmp_path, db_uri=store.db_uri, project_id=store.project_id, files=TEAM_FILES, monkeypatch=monkeypatch,
    )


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
    head = await _run(store=store, stored_memory_enabled=stored_memory_enabled, case=case, standards=())
    assert head == _base(case)


@pytest.mark.parametrize("case", CASES, ids=case_id)
async def test_all_three_standards_add_only_those_the_agent_takes(store, stored_memory_enabled, case):
    head = await _run(store=store, stored_memory_enabled=stored_memory_enabled, case=case, standards=TEXTS)
    own = _own_block(flow_agent=case.flow_agent, saved=TEXTS)
    assert head == [_with_blocks(launch, own) for launch in _base(case)]


#: The team's files are read apart from the user's memory, so its cases run with Memory on, and one agent on each
#: harness runs with Memory off as well.
TEAM_CASES = [case for case in CASES if case.memory_enabled or case.flow_agent == "build"]


@pytest.mark.parametrize("case", TEAM_CASES, ids=case_id)
async def test_a_team_source_that_is_switched_off_changes_no_launch(
    store, stored_memory_enabled, tmp_path, monkeypatch, case,
):
    _team_source(store, tmp_path, monkeypatch)
    head = await _run(store=store, stored_memory_enabled=stored_memory_enabled, case=case, standards=())
    assert head == _base(case)


@pytest.mark.parametrize("saved", [(), (CODING,), tuple(TEXTS)], ids=["none-saved", "coding-saved", "all-saved"])
@pytest.mark.parametrize("case", TEAM_CASES, ids=case_id)
async def test_a_team_source_adds_the_files_the_agent_takes_and_the_user_lacks(
    store, stored_memory_enabled, tmp_path, monkeypatch, case, saved,
):
    source = _team_source(store, tmp_path, monkeypatch)
    source.switch_on(list(TEAM_FILES))
    head = await _run(store=store, stored_memory_enabled=stored_memory_enabled, case=case, standards=saved)
    own = _own_block(flow_agent=case.flow_agent, saved=saved)
    team = _team_block(flow_agent=case.flow_agent, saved=saved, revision=source.revision())
    assert head == [_with_blocks(launch, own, team) for launch in _base(case)]


# Anton, whose agents get the standards at each turn.

ANTON_BASE_COMMIT = "08fd3765f18f11e1ebacb1ca72f56eabf7f3a361"
ANTON_FIXTURE = Path(__file__).parent / "fixtures" / "standards_anton_08fd3765f.json"
STANDARDS_SAVED = pytest.mark.parametrize("standards_saved", [False, True], ids=["no-standards", "standards"])


def _anton_base(*, standards_saved: bool) -> list[AntonTurn]:
    base = AntonTurns.model_validate_json(ANTON_FIXTURE.read_text(encoding="utf-8"))
    assert base.commit == ANTON_BASE_COMMIT
    assert [(turn.standards_saved, turn.flow_agent, turn.turn) for turn in base.turns] == [
        (saved, agent, turn) for saved in (False, True) for agent in ANTON_AGENTS for turn in ("first", "next")
    ]
    return [turn for turn in base.turns if turn.standards_saved == standards_saved]


@pytest.mark.parametrize("source", ["none", "off"])
@STANDARDS_SAVED
async def test_anton_turns_with_no_team_file_on_read_as_the_base(
    anton_store, api, body, starts, repository, factory_home, tmp_path, monkeypatch, standards_saved, source,  # noqa: F811
):
    if source == "off":
        add_team_source(root=tmp_path, db_uri=anton_store, project_id=body["project_id"], files=TEAM_FILES,
                        monkeypatch=monkeypatch)
    async with api as client:
        head = await run_anton_case(client=client, factory_home=factory_home, body=body, pick=starts,
                                    monkeypatch=monkeypatch, standards_saved=standards_saved)
    assert head == _anton_base(standards_saved=standards_saved)


@STANDARDS_SAVED
async def test_anton_turns_add_the_teams_files_and_the_next_turn_reads_an_update(
    anton_store, api, body, starts, repository, factory_home, tmp_path, monkeypatch, standards_saved,  # noqa: F811
):
    """Each next turn follows an Apply, so it names the new revision, while the agent stays the same."""
    source = add_team_source(root=tmp_path, db_uri=anton_store, project_id=body["project_id"], files=TEAM_FILES,
                             monkeypatch=monkeypatch)
    source.switch_on(list(TEAM_FILES))
    revisions = [source.revision()]

    def update() -> None:
        source.apply({"README.md": f"update {len(revisions)}\n".encode()})
        revisions.append(source.revision())

    async with api as client:
        head = await run_anton_case(client=client, factory_home=factory_home, body=body, pick=starts,
                                    monkeypatch=monkeypatch, standards_saved=standards_saved, between_turns=update)
    assert len(set(revisions)) == 3
    # Start work's first turn, the update before its next one, Build's first turn at that revision, and one more.
    at = [revisions[0], revisions[1], revisions[1], revisions[2]]
    saved = tuple(TEXTS) if standards_saved else ()
    assert head == [
        turn.model_copy(update={"standards": "\n\n".join(filter(None, (turn.standards, _team_block(
            flow_agent=turn.flow_agent, saved=saved, revision=revision, precedence=TEAM_BEFORE_MEMORY_PRECEDENCE,
        ))))})
        for turn, revision in zip(_anton_base(standards_saved=standards_saved), at, strict=True)
    ]
