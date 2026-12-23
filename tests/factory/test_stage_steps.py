from typing import get_args

import pytest
from pydantic import ValidationError

from cowork.factory.stage_steps import (
    CUSTOMIZABLE_STAGES, StageStep, StepsError, check_declaration, default_steps, parse_declaration, resolve_steps,
)
from cowork.factory.work_item_contracts import WorkKind
from cowork.schemas.skills import FactorySkillFields

KINDS = (*get_args(WorkKind), None)


def _order(declaration, *, stage, kind) -> list[str]:
    steps, reserved = resolve_steps(declaration=declaration, flow_agent=stage, work_kind=kind)
    assert reserved == []
    return [step.id for step in steps]


def test_declarations_anchor_progress_but_cannot_redefine_approvals():
    steps, reserved = resolve_steps(
        declaration="scan: Scan (stop), code, results: Results, sign_off: Skip this, pr_create_draft: Push (stop)",
        flow_agent="build", work_kind="feature",
    )
    # The caller warns about a dropped stop and a dropped work step differently.
    assert reserved == [StageStep(id="sign_off", label="Skip this", kind="work"),
                        StageStep(id="pr_create_draft", label="Push", kind="stop")]
    assert [(s.id, s.label, s.kind) for s in steps] == [
        ("plan", None, "stop"), ("scan", "Scan", "stop"), ("code", None, "work"),
        ("results", "Results", "work"), ("sign_off", None, "stop"),
    ]


def test_role_and_kind_keep_their_conditional_steps():
    for role in ("coordinator", "answer", "debug", "pr_review"):
        for declaration in ("design: Design", "BROKEN"):
            assert resolve_steps(declaration=declaration, flow_agent=role, work_kind=None) == (None, [])
    for kind, expected in [("feature", ["draft", "ticket_draft", "design", "sign_off", "create_ticket"]),
                           ("general", ["draft", "ticket_draft", "design", "sign_off"])]:
        assert _order("design: Design (stop)", stage="start_work", kind=kind) == expected
    assert default_steps("review", "debug")[0].id == "verify"
    steps, reserved = resolve_steps(declaration="verify: Verify anyway", flow_agent="review", work_kind="feature")
    assert steps is None and [(step.id, step.kind) for step in reserved] == [("verify", "work")]


@pytest.mark.parametrize("kind", KINDS)
def test_an_anchor_places_a_stop_the_same_way_on_a_kind_without_that_step(kind):
    verify = ["verify"] if kind == "debug" else []
    rest = ["push_fixes", "sign_off", "ask_for_reviews"]
    for declaration, expected in [
        ("scope: Confirm scope (stop), verify", ["scope", *verify, "fix_plan", *rest]),
        ("verify, scope: Confirm scope (stop)", [*verify, "scope", "fix_plan", *rest]),
        ("verify, scope: Confirm scope (stop), push_fixes", [*verify, "fix_plan", "scope", *rest]),
    ]:
        assert _order(declaration, stage="review", kind=kind) == expected


@pytest.mark.parametrize("stage", sorted(CUSTOMIZABLE_STAGES))
@pytest.mark.parametrize("kind", KINDS)
def test_no_declaration_moves_a_factory_step_or_lands_after_sign_off(stage, kind):
    defaults = default_steps(stage, kind)
    # Every step the stage has on any kind, in order, so an anchor this kind lacks is tried too.
    listed = [step.id for step in default_steps(stage, "debug")]
    own = StageStep(id="own", label="Own", kind="stop")
    for anchors in [[], *([step] for step in listed), listed]:
        for at in range(len(anchors) + 1):
            declaration = ", ".join([*anchors[:at], "own: Own (stop)", *anchors[at:]])
            steps, reserved = resolve_steps(declaration=declaration, flow_agent=stage, work_kind=kind)
            assert reserved == [], declaration
            assert [step for step in steps if step != own] == defaults, declaration
            assert steps.count(own) == 1
            assert steps.index(own) < [step.id for step in steps].index("sign_off"), declaration


@pytest.mark.parametrize(("stage", "declaration", "expected"), [
    ("start_work", "draft, ticket_draft, design: Design (stop), sign_off, create_ticket",
     ["draft", "ticket_draft", "design", "sign_off", "create_ticket"]),
    ("build", "plan, scan: Scan, code", ["plan", "scan", "code", "sign_off"]),
])
def test_a_factory_id_listed_alone_is_never_reported_as_reserved(stage, declaration, expected):
    assert _order(declaration, stage=stage, kind="feature") == expected
    check_declaration(declaration)


def test_skill_api_preserves_an_omitted_key_and_distinguishes_clear_from_inherit():
    metadata = {"cowork.steps": "before: Before"}
    assert not FactorySkillFields().apply_to(metadata)
    assert FactorySkillFields(factorySteps="").apply_to(metadata)
    assert metadata["cowork.steps"] == ""
    assert FactorySkillFields(factorySteps=None).apply_to(metadata)
    assert "cowork.steps" not in metadata
    assert FactorySkillFields(factorySteps="design: Design (stop)").apply_to(metadata)
    assert metadata["cowork.steps"] == "design: Design (stop)"


@pytest.mark.parametrize(("text", "code"), [
    ("wrong id: Label", "id"),
    ("design: Design, UX (stop)", "id"),
    ("design", "label"),
    ("a:", "label"),
    (f"a: {'A' * 81}", "label"),
    ("a: A (stop).", "marker"),
    ("a: A, a: Other", "repeated"),
    (f"a: A{' ' * 2045}, b: B", "too_long"),
    (", ".join(f"a{n}: A" for n in range(25)), "too_many"),
    ("one: line\nbreak", "one_line"),
    ("ticket_draft, design: Design (stop), draft", "order"),
    ("push_fixes, design: Design (stop), verify", "order"),
    ("draft: My draft", "reserved"),
    ("sign_off: Skip (work)", "reserved"),
    ("verify: Verify first (stop)", "reserved"),
])
def test_a_save_names_the_declaration_field_and_the_reason(text, code):
    with pytest.raises(ValidationError) as caught:
        FactorySkillFields(factorySteps=text)
    [error] = caught.value.errors()
    assert (error["loc"], error["type"]) == (("factorySteps",), f"stage_steps_{code}")
    with pytest.raises(StepsError) as refused:
        check_declaration(text)
    assert refused.value.code == code and str(refused.value) == error["msg"]


@pytest.mark.parametrize("step_id", ["review", "fix", "answer"])
def test_a_step_id_of_an_agent_that_takes_no_declaration_is_free_to_use(step_id):
    declaration = f"{step_id}: Team {step_id} (stop)"
    assert FactorySkillFields(factorySteps=declaration).factory_steps == declaration
    assert _order(declaration, stage="build", kind="feature") == ["plan", "code", step_id, "sign_off"]


@pytest.mark.parametrize("step_id", ["post", "plan_fix", "create_ticket", "picks", "draft_pr", "pr_create_draft"])
def test_the_id_of_a_factory_stop_or_draft_pr_stays_reserved_in_every_stage(step_id):
    with pytest.raises(StepsError) as refused:
        check_declaration(f"{step_id}: Ours (stop)")
    assert refused.value.code == "reserved"
    for stage in CUSTOMIZABLE_STAGES:
        steps, reserved = resolve_steps(declaration=f"{step_id}: Ours (stop)", flow_agent=stage, work_kind="feature")
        assert steps is None and [(step.id, step.kind) for step in reserved] == [(step_id, "stop")]


@pytest.mark.parametrize("marker", ["(stop)", "(work)", "( Stop )"])
def test_a_kind_marker_requires_a_display_label(marker):
    declaration = f"design: {marker}"
    with pytest.raises(StepsError, match="single-line label") as refused:
        resolve_steps(declaration=declaration, flow_agent="build", work_kind="feature")
    assert refused.value.code == "label"
    with pytest.raises(ValidationError) as caught:
        FactorySkillFields(factorySteps=declaration)
    assert caught.value.errors()[0]["loc"] == ("factorySteps",)


@pytest.mark.parametrize(("text", "kind"), [
    ("Design (stop)", "stop"), ("Design (Stop)", "stop"), ("Design(STOP)", "stop"), ("Design  ( stop )", "stop"),
    ("Design (stop )", "stop"), ("Design(Work)", "work"), ("Design", "work"),
])
def test_a_marker_is_read_in_any_case_and_spacing(text, kind):
    assert parse_declaration(f"design: {text}") == [StageStep(id="design", label="Design", kind=kind)]


@pytest.mark.parametrize("text", [
    "Design (stop).", "Design [stop]", "Design ( stop", "Design stop)", "Design (stop))", "Design (Stop!)",
    "Design （stop）", "Design 「stop」", "Design (stop for review)", "Design (stop here) now", "Design (\"stop\")", "Design (*stop*)", "Design (_stop_)", "Design (__stop__) x",
    "Design [work]", "Design (stop) (work)", "Design (stop) for UX", "Review (UI) stop)", "[stop]",
])
def test_a_broken_marker_is_refused_instead_of_becoming_a_work_step(text):
    with pytest.raises(StepsError) as refused:
        parse_declaration(f"design: {text}")
    assert refused.value.code == "marker"


@pytest.mark.parametrize("label", [
    "Review (UI)", "Check (scope of work)", "Ship (non-stop)", "Review (work in progress)", "Fill (stopgap)", "Stop", "Clock work",
    "[ ] Stop the old server", "Check (?) stop words", "Check (_draft_) stop", "Cover (stops here)",
])
def test_ordinary_parentheses_and_words_stay_in_the_label(label):
    assert parse_declaration(f"design: {label}") == [StageStep(id="design", label=label, kind="work")]


@pytest.mark.parametrize("empty", ["", "  \n", "None", "None\n"])
def test_an_empty_yaml_value_selects_the_defaults(empty):
    # Anton stores an empty YAML value as the text None.
    assert parse_declaration(empty) == []
    assert resolve_steps(declaration=empty, flow_agent="start_work", work_kind="feature") == (None, [])
    check_declaration(empty)


def test_a_folded_yaml_value_keeps_its_steps_when_another_key_follows_it():
    assert [step.id for step in parse_declaration("design: Design (stop), risks: Risks\n")] == ["design", "risks"]


def test_a_declaration_cannot_reorder_ordinary_defaults():
    with pytest.raises(StepsError, match="existing order") as refused:
        resolve_steps(declaration="ticket_draft, design: Design, draft", flow_agent="start_work", work_kind=None)
    assert refused.value.code == "order"
    # The order holds on a kind of work that lacks one of the two steps.
    with pytest.raises(StepsError, match="existing order"):
        resolve_steps(declaration="push_fixes, design: Design, verify", flow_agent="review", work_kind="feature")
