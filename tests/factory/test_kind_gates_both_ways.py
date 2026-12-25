"""Both ways for the gates a work item's kind of work decides: the hand-off, the go check and the kind PATCH, cell
by cell through the routes desktop calls and the MCP tool an agent calls (both_ways_kind_gates.py). The base column
comes from the fixture below, which the same module captured in an export of 73dd01a8174d, the merge base of the
change that lets a work item start with no kind.

Each gate's head column runs live and is diffed with the base. The cells that change must be exactly ``EXPECTED``,
each with its reason, and no cell may newly refuse a work item that holds a kind in a state the base's routes reach.
Every other cell, every flow of a work item with a kind from its Start among them, behaves as at the base.

Start work's draft instructions are read in the head's words (``with_head_draft_line``). The base's line
told Start work to save its findings and its draft before the sign-off. The head's says that Cowork adds the draft to the
work item's description when the person signs off. The fixture keeps the base's text, and a cell whose start line
differs in any other word still counts as changed.

To capture the base again, export 73dd01a8174d with `git archive`, copy both_ways_kind_gates.py into its
tests/factory, and run that file there as a test file with KIND_GATES_BOTH_WAYS_CAPTURE naming this fixture's path
and KIND_GATES_BOTH_WAYS_COMMIT the full commit. The capture prints and checks that it imported the export's own
cowork package. In the copy, ``Trace._engine_go`` drops ``library_folders`` from its ``use_go_in_transaction`` call:
that export's function takes no such argument, and the cell would record the TypeError as its outcome.
"""

import faulthandler
from collections.abc import Callable, Iterable
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict

from cowork.factory.handoffs import flow_agents
from cowork.factory.work_item_contracts import PR_FIX, WorkKind
from tests.factory.both_ways_frame import with_head_names
from tests.factory.both_ways_kind_gates import (  # noqa: F401 - caller and api are the run's fixtures
    CELLS,
    GATES,
    GO_CHANGES,
    KINDS,
    KindGateOutcome,
    PICKABLE,
    REACHED,
    STEP_DONE_SHAPES,
    WORK_ITEM_AGENTS,
    Bench,
    KindGatesColumn,
    api,
    caller,
    cell_id,
    changes,
    holds_a_kind,
    other_kind,
    reach,
    run_gate,
)


@pytest.fixture(autouse=True)
def _no_thread_dump_mid_gate():
    """CI dumps every thread's stack once a test passes two minutes (faulthandler_timeout=120 in
    scripts/test_shards.py). A gate here runs for minutes over many short-lived worker threads, and the dump walks
    the threads without the GIL, so one exiting mid-dump can crash the xdist worker. The gate's own
    pytest.mark.timeout(600) still fails a hung gate by name."""
    faulthandler.cancel_dump_traceback_later()
    yield


BASE_COMMIT = "73dd01a8174d0f428babcd51ee730dac275b5c55"
FIXTURE = Path(__file__).parent / "fixtures" / "kind_gates_73dd01a81.json"
BASE = KindGatesColumn.model_validate_json(FIXTURE.read_text(encoding="utf-8"))


def _base_draft_sentence(*, skill: str) -> str:
    """How Start work's start line told it to submit its draft at the base, where ``step_done`` saved the draft."""
    return (' Save the draft on the item and open its sign-off with step_done(agent_step="sign_off", summary=<draft>)'
            f"{skill}. Omit next and end your turn. Cowork opens the next prompt when the person signs off.")


def _head_draft_sentence(*, skill: str) -> str:
    """How the head's start line tells it, now that the person's Sign off adds the draft to the description."""
    return (' Open the draft\'s sign-off with step_done(agent_step="sign_off", summary=<draft>)'
            f"{skill}. Omit next and end your turn. Cowork adds the draft to the work item's description and opens the "
            "next prompt when the person signs off.")


#: The base's sentence with the head's, on a harness whose line names the role skill and on one whose line names none.
DRAFT_LINES = {
    _base_draft_sentence(skill=skill): _head_draft_sentence(skill=skill) for skill in (", as start-work says", "")
}


def with_head_draft_line(outcome: KindGateOutcome) -> KindGateOutcome:
    """``outcome``, a base cell's, with the draft sentence of each Start work start line in the head's words."""
    return outcome.model_copy(update={
        "steps": [step.model_copy(update={"start_line": _in_head_words(step.start_line)}) for step in outcome.steps],
    })


def _in_head_words(line: str | None) -> str | None:
    """``line`` with the base's draft sentence in the head's words. A Send back's note follows the sentence."""
    if line is None:
        return None
    for base, head in DRAFT_LINES.items():
        if base in line:
            before, after = line.split(base, 1)
            before = before.replace("Then save your findings with library_write.", "Then prepare the ticket draft.")
            return before + head + after
    return line


#: The base's outcome for each cell, by the cell's id, with its hints and start lines in the head's names.
NAMED_OUTCOMES = KindGatesColumn.model_validate_json(with_head_names(FIXTURE.read_text(encoding="utf-8"))).by_cell()
#: Those outcomes with Start work's draft sentence in the head's words.
BASE_OUTCOMES = {cell: with_head_draft_line(outcome) for cell, outcome in NAMED_OUTCOMES.items()}

#: The agents with a sign-off step, and the agents whose hand-off cells also run on Codex · MindsHub.
SIGNS_OFF = ("start_work", "build", "review", "debug", "pr_review")
ON_ENGINE = ("start_work", "build", "debug")
KINDED = tuple((kind, agent) for kind, agent in REACHED if kind is not None)
KINDED_SIGNS_OFF = tuple((kind, agent) for kind, agent in KINDED if agent in SIGNS_OFF)
NO_KIND = ((None, "start_work"),)
OTHER = other_kind


class ExpectedChange(BaseModel):
    """Cells whose outcome differs from the base's, for one reason."""

    model_config = ConfigDict(frozen=True)

    reason: str
    cells: list[str]


def _hand_off(scenario: str, pairs: Iterable[tuple[WorkKind | None, str]],
              values: Callable[[WorkKind | None], str | None] = lambda kind: None) -> list[str]:
    """The hand-off cells of ``scenario`` for ``pairs`` of kind and agent, on every harness each runs on: a
    ``step_done`` of an agent in ``ON_ENGINE`` that the routes reach runs on Codex · MindsHub too."""
    engine = scenario in STEP_DONE_SHAPES
    return [
        f"hand_off:{scenario}:{harness}:{agent}:{kind or 'none'}:{values(kind) or '-'}"
        for kind, agent in pairs
        for harness in (("claude_code", "codex_engine") if engine and agent in ON_ENGINE and (kind, agent) in REACHED
                        else ("claude_code",))
    ]


def _patch(state: str, kinds: Iterable[WorkKind | None], values: Callable[[WorkKind | None], Iterable[str]]) -> list[str]:
    return [f"kind_patch:{state}:claude_code:-:{kind or 'none'}:{value}" for kind in kinds for value in values(kind)]


def _go(scenario: str, pairs: Iterable[tuple[WorkKind | None, str | None]], harness: str = "claude_code") -> list[str]:
    return [f"go:{scenario}:{harness}:-:{kind or 'none'}:{value or '-'}" for kind, value in pairs]


GROUPS: list[ExpectedChange] = [
    # The hand-off on a work item with a kind, which the routes reach at both commits.
    ExpectedChange(
        reason="New allow: the head takes work_kind on a sign-off and ignores it on a work item with a kind, PR "
               "review and Fix my PR too, also once the work item is closed and reopened; the base refused it as an "
               "unknown field.",
        cells=[*_hand_off("sign_off_kind", KINDED_SIGNS_OFF, OTHER),
               *_hand_off("sign_off_same_kind",
                          [pair for pair in KINDED_SIGNS_OFF if pair[0] not in ("pr_review", PR_FIX)],
                          lambda kind: kind),
               *_hand_off("sign_off_pr_review", KINDED_SIGNS_OFF, lambda kind: "pr_review"),
               *_hand_off("sign_off_pr_fix", KINDED_SIGNS_OFF, lambda kind: PR_FIX),
               *_hand_off("reopened_sign_off_kind", KINDED_SIGNS_OFF, OTHER)],
    ),
    ExpectedChange(
        reason="Hint only: both refuse work_kind on a hand-off, for every agent and kind or none; the head adds 'Send "
               "work_kind only with your sign-off.' No agent's pick on a hand-off sets the kind (N1).",
        cells=_hand_off("next_kind", [(kind, agent) for kind in (None, *KINDS) for agent in WORK_ITEM_AGENTS], OTHER),
    ),
    ExpectedChange(
        reason="Hint only: both refuse work_kind on a progress step; the head adds 'Send work_kind only with your "
               "sign-off.'",
        cells=_hand_off("progress_kind", REACHED, OTHER),
    ),
    ExpectedChange(
        reason="Hint only: both refuse a sign-off that also sends next; the base refused work_kind as an unknown field "
               "with no hint, and the head says to omit next, and on a work item with no kind to pick one (N1).",
        cells=_hand_off("sign_off_next_kind", [pair for pair in REACHED if pair[1] in SIGNS_OFF], OTHER),
    ),
    ExpectedChange(
        reason="Refusal moved: the head refuses a sign-off once the work item is closed (not_open) before it reads "
               "work_kind, which the base refused first as an unknown field.",
        cells=[cell for kind, agent in REACHED for pick in (PICKABLE if kind is None else (OTHER(kind),))
               for cell in _hand_off("closed_sign_off_kind", [(kind, agent)], lambda _, pick=pick: pick)],
    ),
    ExpectedChange(
        reason="State, from pr_create_draft, which the base lacks: Build and Debug open their draft PRs after Sign "
               "off, so on Claude Code and Codex · MindsHub their Sign off opens no Review card, also after a reopen, "
               "and a sign-off that also sends next gets 'After approval, hand off with step_done(summary=..., "
               "next=...), omitting agent_step.' in place of 'End your turn. On Sign off, Cowork offers Start Review.'",
        cells=[cell for scenario in ("sign_off", "sign_off_next", "reopened_sign_off")
               for cell in _hand_off(scenario, [pair for pair in KINDED if pair[1] in ("build", "debug")])],
    ),
    # Start work on a work item with no kind, which only the head's routes reach.
    ExpectedChange(
        reason="Caught earlier: the base opened a sign-off with no kind that the person could not sign off "
               "(not_open); the head refuses the sign-off at once and says to pick a kind, also after a reopen.",
        cells=[*_hand_off("sign_off", NO_KIND), *_hand_off("reopened_sign_off", NO_KIND)],
    ),
    ExpectedChange(
        reason="New allow: Start work's pick sets the kind, and the person's sign-off opens that kind's next agent, "
               "also after a reopen.",
        cells=[cell for kind in PICKABLE for scenario in ("sign_off_kind", "reopened_sign_off_kind")
               for cell in _hand_off(scenario, NO_KIND, lambda _, kind=kind: kind)],
    ),
    ExpectedChange(
        reason="Hint only: both refuse PR review or Fix my PR as Start work's pick; the head names the eleven kinds "
               "it may pick.",
        cells=[*_hand_off("sign_off_pr_review", NO_KIND, lambda kind: "pr_review"),
               *_hand_off("sign_off_pr_fix", NO_KIND, lambda kind: PR_FIX)],
    ),
    ExpectedChange(
        reason="Hint only (N1 fixed): the base's hint says to omit next; the head's says to omit next and to pick a "
               "kind.",
        cells=_hand_off("sign_off_next", NO_KIND),
    ),
    ExpectedChange(
        reason="Refusal moved: the base wanted a signed-off draft first (sign_off_required); the head wants a kind "
               "first, also after a reopen.",
        cells=[*_hand_off("next", NO_KIND), *_hand_off("reopened_next", NO_KIND)],
    ),
    ExpectedChange(
        reason="New allow: Start work fills the window's sign-off with its pick, and the person's sign-off opens the "
               "next agent.",
        cells=_hand_off("window_sign_off", NO_KIND, lambda kind: "small_fix"),
    ),
    ExpectedChange(
        reason="New allow: an ended Start work on a work item with no kind runs again.",
        cells=_hand_off("ended_rerun", NO_KIND),
    ),
    ExpectedChange(
        reason="Refusal moved: the base refused any answer on a work item with no kind (not_open, 409); the head "
               "refuses only Start of a next agent, which needs the kind (invalid answer, 422).",
        cells=_hand_off("ended_start", NO_KIND),
    ),
    # Agents past Start work on a work item with no kind: no route reaches them at either commit.
    ExpectedChange(
        reason="Caught earlier, where no route reaches: the base let Build or Review sign off with no kind and "
               "refused the person's sign-off (not_open); the head refuses the agent's sign-off.",
        cells=_hand_off("sign_off", [(None, "build"), (None, "review")]),
    ),
    ExpectedChange(
        reason="Hint only, where no route reaches: with no kind the head's flow is Start work alone, so Build or "
               "Review gets no omit-next hint.",
        cells=_hand_off("sign_off_next", [(None, "build"), (None, "review")]),
    ),
    ExpectedChange(
        reason="Hint only, where no route reaches: both refuse the hand-off, and the head names the missing kind.",
        cells=_hand_off("next", [(None, "build"), (None, "debug"), (None, "answer"), (None, "pr_review")]),
    ),
    ExpectedChange(
        reason="New refusal, where no route reaches: the base ran a work item with no kind as a feature, so Review's "
               "final hand-off passed; the head wants a kind first.",
        cells=_hand_off("next", [(None, "review")]),
    ),
    ExpectedChange(
        reason="New refusal, where no route reaches: with no kind the head's flow is Start work alone, so Build's and "
               "Review's steps are not theirs.",
        cells=_hand_off("progress", [(None, "build"), (None, "review")]),
    ),
    # The kind PATCH.
    ExpectedChange(
        reason="New allow: the base refused a Start request with no kind; at the head the draft exists and takes the "
               "PATCH, a null kind that changes nothing too, also once dropped, which Reopen returns to a Draft, and "
               "once dropped and reopened.",
        cells=[cell for state in ("draft_started", "closed_draft_started", "reopened_draft_started")
               for cell in _patch(state, [None], lambda kind: ("general", "pr_review", "title", "null"))],
    ),
    ExpectedChange(
        reason="Refusal moved: the base refused the Start request with no kind; the head refuses the Change to Fix my "
               "PR, which only its own Start makes (work_kind_fixed), on the draft, dropped or reopened.",
        cells=[cell for state in ("draft_started", "closed_draft_started", "reopened_draft_started")
               for cell in _patch(state, [None], lambda kind: (PR_FIX,))],
    ),
    ExpectedChange(
        reason="State: the user's Change on a started work item is fixed at once, also after a reopen.",
        cells=[*_patch("start_work_no_kind", [None], lambda kind: ("general",)),
               *_patch("pick_signed_off", PICKABLE, lambda kind: (OTHER(kind),)),
               *_patch("reopened_pick", PICKABLE, lambda kind: (OTHER(kind),))],
    ),
    ExpectedChange(
        reason="New catch: a started work item can't become PR review, whose flow has no Start work.",
        cells=_patch("start_work_no_kind", [None], lambda kind: ("pr_review",)),
    ),
    ExpectedChange(
        reason="New refusal on a pick only the head stores: a started work item can't become PR review.",
        cells=[cell for state in ("pick_signed_off", "pick_next_waiting", "reopened_pick")
               for cell in _patch(state, PICKABLE, lambda kind: ("pr_review",))],
    ),
    ExpectedChange(
        reason="State: the Change reopens the waiting card for the new kind's next agent and fixes the kind; the base "
               "kept the card on the old kind.",
        cells=_patch("pick_next_waiting", PICKABLE, lambda kind: (OTHER(kind),)),
    ),
    ExpectedChange(
        reason="New refusal on a pick only the head stores: the head fixes the pick when the agent after Start work "
               "starts, so a later Change is refused; the base's launch left it open.",
        cells=[*_patch("pick_next_started", PICKABLE, lambda kind: (OTHER(kind), "pr_review")),
               *_patch("pick_answer_started", ["general"], lambda kind: (OTHER(kind), "pr_review"))],
    ),
    ExpectedChange(
        reason="State: the head fixed the pick when the agent after Start work started; a PATCH that changes no kind, "
               "a null kind the head refuses as work_kind_fixed (the base: request_invalid), or a Change to Fix my PR "
               "that both refuse, keeps it fixed.",
        cells=[*_patch("pick_next_started", PICKABLE, lambda kind: (kind, PR_FIX, "null", "title")),
               *_patch("pick_answer_started", ["general"], lambda kind: (kind, PR_FIX, "null", "title"))],
    ),
    ExpectedChange(
        reason="New refusal on a state only the head reaches: the head refuses a kind change on a closed started "
               "work item whose kind isn't fixed (work_kind_fixed); only a dropped Draft takes one, as a Draft does.",
        cells=[*_patch("closed_pick", PICKABLE, lambda kind: (OTHER(kind), "pr_review")),
               *_patch("closed_no_kind", [None], lambda kind: (OTHER(kind), "pr_review"))],
    ),
    ExpectedChange(
        reason="New allow (ENG-4780): the PATCH takes a null kind, which the base refused (request_invalid), so a "
               "Draft no agent has started, also dropped or reopened, goes back to no kind, and a work item with no "
               "kind keeps none.",
        cells=[*(cell for state in ("draft", "closed_draft")
                 for cell in _patch(state, [None, *(kind for kind in KINDS if kind != PR_FIX)], lambda kind: ("null",))),
               *(cell for state in ("draft_started", "closed_draft_started", "reopened_draft_started")
                 for cell in _patch(state, [kind for kind in KINDS if kind != PR_FIX], lambda kind: ("null",))),
               *_patch("start_work_no_kind", [None], lambda kind: ("null",)),
               *_patch("closed_no_kind", [None], lambda kind: ("null",))],
    ),
    ExpectedChange(
        reason="Refusal moved (ENG-4780): the base refused a null kind as request_invalid; the head refuses it as "
               "work_kind_fixed once an agent started the work item or its kind is Fix my PR, since the kind then "
               "decides the agents that follow.",
        cells=[*(cell for state in ("draft", "closed_draft") for cell in _patch(state, [PR_FIX], lambda kind: ("null",))),
               *(cell for state in ("start_work_fixed", "closed_fixed", "reopened_fixed")
                 for cell in _patch(state, KINDS, lambda kind: ("null",))),
               *(cell for state in ("closed_pick", "kind_next_started", "pick_next_waiting", "pick_signed_off",
                                    "reopened_pick")
                 for cell in _patch(state, PICKABLE, lambda kind: ("null",)))],
    ),
    # The go check.
    ExpectedChange(
        reason="New allow: a Start with no kind starts Start work, on each harness.",
        cells=[cell for harness in ("claude_code", "codex_tab", "codex_engine")
               for cell in _go("first_start", [(None, None)], harness)],
    ),
    ExpectedChange(
        reason="Start line only, from factory-m0: on a Codex tab, which PR review's skill doesn't reach, PR review's "
               "start line adds the sentence that reads the repository's facts after the provisional findings.",
        cells=_go("first_start", [("pr_review", None)], "codex_tab"),
    ),
    ExpectedChange(
        reason="New allow: the whole flow with no kind: Start work picks the kind at its sign-off, after a send back "
               "or a run again too, and the kind's next agent's card opens.",
        cells=[*_go("flow", [(None, "general"), (None, "small_fix")]), *_go("flow_send_back", [(None, "small_fix")]),
               *_go("flow_rerun", [(None, "small_fix")])],
    ),
    ExpectedChange(
        reason="New allow: a Start with no kind starts after the draft is dropped and reopened, and Start work's run "
               "again starts after the work item is closed and reopened.",
        cells=[*_go("reopened_first_start", [(None, None)]), *_go("rerun_reopened", [(None, None)])],
    ),
    ExpectedChange(
        reason="Refusal moved: the base refused the Start request with no kind; the head refuses the go once the work "
               "item is dropped or closed (go_work_item_closed).",
        cells=[*_go("dropped_first_start", [(None, None)]), *_go("rerun_closed", [(None, None)])],
    ),
    ExpectedChange(
        reason="Refusal moved: the base refused the Start request with no kind; at the head the Change reopens the "
               "first start on the new kind, so the old go is gone (go_not_found), as for a draft with a kind, also "
               "after a Drop and a Reopen.",
        cells=[*_go("draft_change", [(None, "small_fix"), (None, "pr_review")]),
               *_go("reopened_draft_change", [(None, "small_fix"), (None, "pr_review")])],
    ),
    ExpectedChange(
        reason="Refusal moved: the base refused the Start request with no kind; at the head the dropped draft takes "
               "the Change as a Draft does, and after the Reopen the go refuses go_changed and reopens the first "
               "start on the new kind, as the base does for a draft with a kind.",
        cells=_go("dropped_draft_change", [(None, "small_fix"), (None, "pr_review")]),
    ),
    ExpectedChange(
        reason="Reopen: the Change reopens the waiting card for the new kind's agent and fixes the kind; the base kept "
               "the card on the old kind, whose go refused go_changed or which still waits.",
        cells=_go("sign_off_change", [pair for pair in GO_CHANGES["sign_off_change"] if pair[1] != PR_FIX]),
    ),
    ExpectedChange(
        reason="S1 fixed: the Change reopens the waiting Run again or Send back card on the new kind, a Send back with "
               "the person's note, so its go starts; the base kept the card on the old kind, and its go refused "
               "go_changed.",
        cells=[*_go("rerun_change", GO_CHANGES["rerun_change"]), *_go("send_back_change", GO_CHANGES["send_back_change"])],
    ),
    ExpectedChange(
        reason="S1 fixed: the base refused Run again with no kind (not_open); the head runs it again, the Change "
               "reopens the rerun card on the new kind, and its go starts.",
        cells=_go("rerun_no_kind_change", GO_CHANGES["rerun_no_kind_change"]),
    ),
]
#: A flow's last agent with a Sign-off step: Review on each kind that runs it, and PR review.
SIGNED_LAST_AGENTS = [*((kind, "review") for kind in KINDS if "review" in flow_agents(kind)), ("pr_review", "pr_review")]
#: The cells where a last agent's closing note comes before the person's Sign off (ENG-5602).
SIGN_OFF_FIRST = ExpectedChange(
    reason="New refusal: a Review or PR review closing note before the person's Sign off answers sign_off_required "
           "(handoffs._check_final_note) and opens nothing; the base took it and left its final ask open. The note "
           "closes as it opens, so nothing else would show that the work was never signed off. The rule holds "
           "whatever the kind.",
    cells=[*_hand_off("next", SIGNED_LAST_AGENTS), *_hand_off("reopened_next", SIGNED_LAST_AGENTS)],
)
GROUPS.extend([
    SIGN_OFF_FIRST,
    ExpectedChange(
        reason="State only: Answer's closing note closes as it opens (handoffs.finish_final_handoff), so its final "
               "ask reads withdrawn with 'Work done' and not open, and the work item leaves Needs you (ENG-5602).",
        cells=[*_hand_off("next", [("general", "answer")]), *_hand_off("reopened_next", [("general", "answer")]),
               *_go("flow", [("general", None)]), *_go("flow_rerun", [("general", None)]),
               *_go("flow_send_back", [("general", None)])],
    ),
])
#: Each cell whose outcome differs from the base's, with the reason.
EXPECTED: dict[str, str] = {cell: group.reason for group in GROUPS for cell in group.cells}


def test_the_expected_table_names_each_cell_once():
    listed = [cell for group in GROUPS for cell in group.cells]
    assert len(listed) == len(set(listed))
    assert set(listed) <= {cell_id(cell) for cell in CELLS}


def test_the_fixture_holds_every_cell_at_the_base():
    assert BASE.commit == BASE_COMMIT
    ids = [cell_id(cell) for cell in CELLS]
    assert (len(BASE_OUTCOMES), set(BASE_OUTCOMES)) == (len(ids), set(ids))


def test_the_fixture_is_as_the_capture_wrote_it():
    assert BASE.dump() == FIXTURE.read_text(encoding="utf-8")


def test_only_start_works_draft_instructions_are_read_in_the_heads_words():
    captured = NAMED_OUTCOMES
    reworded = {cell for cell, outcome in captured.items() if BASE_OUTCOMES[cell] != outcome}
    for base, head in DRAFT_LINES.items():
        # The base holds each sentence the substitution replaces, once in a line, and no sentence of the head's.
        assert any(base in text for text in BASE.texts) and base != head
        assert max(text.count(base) for text in BASE.texts) == 1
        assert not any(head in text for text in BASE.texts)
    # Every start line that told Start work to save its draft is reworded, and nothing else is.
    assert reworded == {
        cell for cell, outcome in captured.items()
        if any("Save the draft on the item" in (step.start_line or "") for step in outcome.steps)
    }
    assert not any("Save the draft on the item" in (step.start_line or "")
                   for outcome in BASE_OUTCOMES.values() for step in outcome.steps)
    # Every reworded cell is a go, and each differs from the capture only in its draft instructions.
    assert reworded and all(cell.startswith("go:") for cell in reworded)
    for cell in reworded:
        for was, now in zip(captured[cell].steps, BASE_OUTCOMES[cell].steps, strict=True):
            assert was.model_copy(update={"start_line": None}) == now.model_copy(update={"start_line": None})
            if was.start_line != now.start_line:
                (base, head), = [pair for pair in DRAFT_LINES.items() if pair[0] in was.start_line]
                before, after = was.start_line.split(base)
                if before.endswith("Then save your findings with library_write."):
                    before = before.removesuffix("save your findings with library_write.") + "prepare the ticket draft."
                assert now.start_line == before + head + after
    # A start line that holds no draft sentence, such as PR review's, reads as captured.
    assert any(step.start_line for cell, outcome in captured.items() if cell not in reworded for step in outcome.steps)


@pytest.mark.timeout(600)
@pytest.mark.parametrize("gate", GATES)
async def test_the_head_changes_only_the_expected_cells(
    caller, api, factory_work_item_project, factory_home, gate,  # noqa: F811 - the fixtures imported above
):
    async with api as web:
        bench = Bench(caller=caller, project=factory_work_item_project, web=web, db_uri=factory_home.db_uri)
        head = await run_gate(bench, gate)
    # A cell that crashed ran no gate: its outcome is the bench's error, which would pass as an expected change.
    assert [cell_id(record.cell) for record in head if any(step.step == "crash" for step in record.outcome.steps)] == []
    found = changes(BASE_OUTCOMES, head)
    changed = {cell_id(change.cell) for change in found}
    expected = {cell for cell in EXPECTED if cell.startswith(f"{gate}:")}
    assert (sorted(changed - expected), sorted(expected - changed)) == ([], [])
    # The bar: no new refusal on a work item that holds a kind, where the base's routes reach the cell. A closing
    # note before the Sign off is refused whatever the kind (``SIGN_OFF_FIRST``), so the bar leaves it out.
    assert [cell_id(change.cell) for change in found if change.change == "new_refusal" and holds_a_kind(change.cell)
            and reach(change.cell) == "both" and cell_id(change.cell) not in SIGN_OFF_FIRST.cells] == []
