import itertools
from typing import get_args

import pytest
from pydantic import ValidationError

from cowork.factory.stage_steps import (
    BUILD_STEPS, CUSTOMIZABLE_STAGES, KIND_STEP_KEYS, StageStep, StepsError, check_declaration, declaration_for,
    default_steps, parse_declaration, removable_steps, renamable_steps, resolve_steps, stage_steps, step_id_for, step_slots,
    taken_out,
)
from cowork.factory.work_item_contracts import WorkKind
from cowork.schemas.skills import FactorySkillFields

KINDS = (*get_args(WorkKind), None)


def _order(declaration, *, stage, kind) -> list[str]:
    steps, reserved = resolve_steps(declaration=declaration, flow_agent=stage, work_kind=kind, edits=False)
    assert reserved == []
    return [step.id for step in steps]


def test_declarations_anchor_progress_but_cannot_redefine_approvals():
    steps, reserved = resolve_steps(
        declaration="scan: Scan (stop), code, results: Results, sign_off: Skip this, pr_create_draft: Push (stop)",
        flow_agent="build", work_kind="feature", edits=False,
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
            assert resolve_steps(declaration=declaration, flow_agent=role, work_kind=None, edits=False) == (None, [])
    for kind, expected in [("feature", ["draft", "ticket_draft", "design", "sign_off", "create_ticket"]),
                           ("general", ["draft", "ticket_draft", "design", "sign_off"])]:
        assert _order("design: Design (stop)", stage="start_work", kind=kind) == expected
    assert default_steps("review", "debug")[0].id == "verify"
    steps, reserved = resolve_steps(declaration="verify: Verify anyway", flow_agent="review", work_kind="feature", edits=False)
    assert steps is None and [(step.id, step.kind) for step in reserved] == [("verify", "work")]


@pytest.mark.parametrize("kind", KINDS)
def test_an_anchor_places_a_stop_the_same_way_on_a_kind_without_that_step(kind):
    verify = ["verify"] if kind == "debug" else []
    rest = ["push_fixes", "sign_off"]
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
            steps, reserved = resolve_steps(declaration=declaration, flow_agent=stage, work_kind=kind, edits=False)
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
        steps, reserved = resolve_steps(declaration=f"{step_id}: Ours (stop)", flow_agent=stage, work_kind="feature", edits=False)
        assert steps is None and [(step.id, step.kind) for step in reserved] == [(step_id, "stop")]


@pytest.mark.parametrize("marker", ["(stop)", "(work)", "( Stop )"])
def test_a_kind_marker_requires_a_display_label(marker):
    declaration = f"design: {marker}"
    with pytest.raises(StepsError, match="single-line label") as refused:
        resolve_steps(declaration=declaration, flow_agent="build", work_kind="feature", edits=False)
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
    "Design （ＳＴＯＰ）", "Design (ｓｔｏｐ)", "Design （ｗｏｒｋ）",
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
    assert resolve_steps(declaration=empty, flow_agent="start_work", work_kind="feature", edits=False) == (None, [])
    check_declaration(empty)


def test_a_folded_yaml_value_keeps_its_steps_when_another_key_follows_it():
    assert [step.id for step in parse_declaration("design: Design (stop), risks: Risks\n")] == ["design", "risks"]


def test_a_declaration_cannot_reorder_ordinary_defaults():
    with pytest.raises(StepsError, match="existing order") as refused:
        resolve_steps(declaration="ticket_draft, design: Design, draft", flow_agent="start_work", work_kind=None, edits=False)
    assert refused.value.code == "order"
    # The order holds on a kind of work that lacks one of the two steps.
    with pytest.raises(StepsError, match="existing order"):
        resolve_steps(declaration="push_fixes, design: Design, verify", flow_agent="review", work_kind="feature", edits=False)


def test_a_person_can_rename_factorys_work_steps_and_remove_all_but_the_one_a_plans_go_starts():
    assert BUILD_STEPS == {"build": "code", "review": "push_fixes", "debug": "fix"}
    for stage, kind, rename, remove in [
        ("start_work", "feature", ["draft", "ticket_draft"], ["draft", "ticket_draft"]),
        ("start_work", "general", ["draft", "ticket_draft"], ["draft", "ticket_draft"]),
        ("build", "feature", ["code"], []),
        ("review", "feature", ["push_fixes"], []),
        ("review", "debug", ["verify", "push_fixes"], ["verify"]),
        ("debug", "debug", [], []),
    ]:
        assert (renamable_steps(stage, kind), removable_steps(stage, kind)) == (rename, remove), (stage, kind)


@pytest.mark.parametrize(("stage", "kind", "declaration", "applied", "ignored", "reserved"), [
    # Each step reads as its id, or as id=label under a name of the person's. ``reserved`` lists what the stage ignores
    # without its own text.
    ("start_work", "feature", "draft: Look around", ["draft=Look around", "ticket_draft", "sign_off", "create_ticket"],
     ["draft", "ticket_draft", "sign_off", "create_ticket"], ["draft"]),
    ("start_work", "general", "draft: (removed), ticket_draft: Answer it", ["ticket_draft=Answer it", "sign_off"],
     ["draft", "ticket_draft", "sign_off"], ["draft", "ticket_draft"]),
    ("start_work", "feature", "draft: ( Removed ), ticket_draft: (removed)", ["sign_off", "create_ticket"],
     ["draft", "ticket_draft", "sign_off", "create_ticket"], ["draft", "ticket_draft"]),
    ("build", "feature", "code: Implement, lint: Lint", ["plan", "code=Implement", "lint=Lint", "sign_off"],
     ["plan", "code", "lint=Lint", "sign_off"], ["code"]),
    ("review", "debug", "verify: (removed), push_fixes: Ship", ["fix_plan", "push_fixes=Ship", "sign_off"],
     ["verify", "fix_plan", "push_fixes", "sign_off"], ["verify", "push_fixes"]),
    ("review", "debug", "verify: Try it again", ["verify=Try it again", "fix_plan", "push_fixes", "sign_off"],
     ["verify", "fix_plan", "push_fixes", "sign_off"], ["verify"]),
    # A kind that lacks Verify has nothing to rename or remove, and the id still holds its place.
    ("review", "feature", "scope: Scope (stop), verify: Try it again", ["scope=Scope", "fix_plan", "push_fixes", "sign_off"],
     ["scope=Scope", "fix_plan", "push_fixes", "sign_off"], ["verify"]),
])
def test_edits_apply_only_where_the_stage_runs_the_persons_own_text(stage, kind, declaration, applied, ignored, reserved):
    for edits, expected, left_out in ((True, applied, []), (False, ignored, reserved)):
        steps, refused = resolve_steps(declaration=declaration, flow_agent=stage, work_kind=kind, edits=edits)
        shown = steps if steps is not None else default_steps(stage, kind)
        assert [step.id if step.label is None else f"{step.id}={step.label}" for step in shown] == expected
        assert [(entry.id, entry.kind) for entry in refused] == [(step_id, "work") for step_id in left_out]
    check_declaration(declaration, flow_agent=stage)
    assert FactorySkillFields.model_validate({f"factory_steps_{stage}": declaration})
    with pytest.raises(StepsError) as own_key:
        check_declaration(declaration)
    assert own_key.value.code == "reserved"


@pytest.mark.parametrize(("stage", "declaration", "code"), [
    ("build", "code: (removed)", "reserved"), ("review", "push_fixes: (removed)", "reserved"),
    ("build", "code: Implement (stop)", "reserved"), ("build", "plan: My plan", "reserved"),
    ("build", "plan: (removed)", "reserved"), ("start_work", "create_ticket: (removed)", "reserved"),
    ("start_work", "code: Implement", "reserved"), ("start_work", "design: (removed) (stop)", "marker"),
    ("start_work", "ticket_draft: Write, draft: Look around", "order"),
])
def test_no_key_renames_a_stop_removes_the_build_step_or_reorders(stage, declaration, code):
    with pytest.raises(StepsError) as refused:
        check_declaration(declaration, flow_agent=stage)
    assert refused.value.code == code
    if code == "reserved":
        # A file edited by hand can still hold it. Factory's own step then stays as it is, whoever wrote the text.
        entry, = parse_declaration(declaration)
        for edits in (True, False):
            assert resolve_steps(declaration=declaration, flow_agent=stage, work_kind="feature", edits=edits) == (None, [entry])


@pytest.mark.parametrize(("stage", "kind", "anchor"), [
    ("start_work", "feature", "draft"), ("start_work", "feature", "ticket_draft"), ("start_work", "general", "draft"),
    ("build", "feature", "code"), ("review", "feature", "verify"), ("review", "feature", "push_fixes"),
    ("review", "debug", "verify"), ("review", "debug", "push_fixes"),
])
@pytest.mark.parametrize("label", ["Implement", "(removed)", "Implement (stop)"])
@pytest.mark.parametrize("edits", [True, False])
def test_a_labeled_factory_step_keeps_the_stops_around_it_in_place(stage, kind, anchor, label, edits):
    """An edit that is ignored, and one that applies, both leave a stop where the bare id puts it."""
    def stops_and_factorys(declaration: str) -> list[str]:
        # A removed step is gone from its own place alone.
        return [step.id for step in stage_steps(declaration=declaration, flow_agent=stage, work_kind=kind, edits=edits)
                if step.id != anchor]

    for around in ("risks: Risks (stop), {}", "{}, risks: Risks (stop)", "a: A, {}, risks: Risks (stop)"):
        assert stops_and_factorys(around.format(f"{anchor}: {label}")) == stops_and_factorys(around.format(anchor))


@pytest.mark.parametrize("edits", [True, False])
def test_a_stop_before_code_stays_before_code_when_the_line_renames_it(edits):
    steps = stage_steps(declaration="risks: Risks (stop), code: Implement", flow_agent="build", work_kind="feature", edits=edits)
    assert steps == [
        StageStep(id="plan", kind="stop"), StageStep(id="risks", label="Risks", kind="stop"),
        StageStep(id="code", label="Implement" if edits else None, kind="work"), StageStep(id="sign_off", kind="stop"),
    ]


@pytest.mark.parametrize(("stage", "text"), [
    ("build", "code, sign_off, risks: Risks (stop)"), ("build", "sign_off, risks: Risks (stop), code"),
    ("start_work", "create_ticket, design: Design (stop)"), ("review", "sign_off, design: Design, push_fixes"),
])
def test_a_kinds_key_runs_each_step_on_the_side_of_the_approvals_where_it_is_written(stage, text):
    """A stop written after an approval would run before it, so the person would read one order and get another."""
    with pytest.raises(StepsError) as refused:
        check_declaration(text, flow_agent=stage)
    assert refused.value.code == "order"
    with pytest.raises(StepsError):
        resolve_steps(declaration=text, flow_agent=stage, work_kind="feature", edits=False, from_kind=True)


def test_a_kinds_key_may_name_steps_the_kind_lacks():
    """The key of a kind with no fix plan can still list it, as a skill's own steps can."""
    for kind in KINDS:
        steps = stage_steps(declaration="verify, fix_plan, push_fixes, design: Design (stop), sign_off",
                            flow_agent="review", work_kind=kind, edits=False, from_kind=True)
        ids = [step.id for step in steps]
        assert ids[-1] == "sign_off" and "design" in ids


def test_a_kinds_key_says_which_stops_it_leaves_out():
    text = "legal: (removed), risks: Risks (stop), code"
    check_declaration(text, flow_agent="build")
    assert taken_out(text) == ["legal"]
    steps = stage_steps(declaration=text, flow_agent="build", work_kind="feature", edits=False, from_kind=True)
    assert [step.id for step in steps] == ["plan", "risks", "code", "sign_off"]
    assert stage_steps(declaration="legal: (removed)", flow_agent="build", work_kind="feature", edits=False,
                       from_kind=True) == default_steps("build", "feature")
    # A skill has nothing above it to leave out, and one of Factory's stops is never left out.
    with pytest.raises(StepsError) as own_key:
        check_declaration(text)
    assert own_key.value.code == "marker"
    with pytest.raises(StepsError) as factorys:
        check_declaration("sign_off: (removed)", flow_agent="build")
    assert factorys.value.code == "reserved"
    assert taken_out("Legal: (removed)") == []
    written = declaration_for(steps=steps, flow_agent="build", work_kind="feature", edits=False, without=["legal"])
    assert taken_out(written) == ["legal"]
    assert stage_steps(declaration=written, flow_agent="build", work_kind="feature", edits=False, from_kind=True) == steps


def test_a_new_steps_id_holds_its_whole_label_or_a_digest_of_it():
    """The person's approval of a stop is kept under its id, so two labels never share one."""
    assert step_id_for(label="Design spec", taken=[]) == "design_spec"
    assert step_id_for(label="Résumé check", taken=[]) == "resume_check"
    made = [step_id_for(label=label, taken=[]) for label in (
        "確認", "承認", "Проверка", "Überprüfung №1", "Check α", "Check β", "2nd check", "3rd check",
        "Read every file the change touches before it goes out", "Read every file the change touches before it goes in",
    )]
    assert len(set(made)) == len(made)
    for step_id in made:
        check_declaration(f"{step_id}: Step (stop)")
        assert len(step_id) <= 40
    assert step_id_for(label="Design spec", taken=["design_spec"]) == "design_spec_1"
    assert step_id_for(label="Sign off", taken=[]) == "sign_off_1"


def _takes(steps: list[StageStep], *, flow_agent: str, own: set[str]) -> bool:
    """Whether a declaration can give the order: a step of the person's sits before Sign-off, never before Build's plan,
    and between Verify and Review's fix plan only while nothing after it needs a place or a name."""
    ids = [step.id for step in steps]
    placed = [ids.index(step_id) for step_id in own]
    if any(at > ids.index("sign_off") for at in placed):
        return False
    if flow_agent == "build":
        return all(at > ids.index("plan") for at in placed)
    if "verify" not in ids or not any(ids.index("verify") < at < ids.index("fix_plan") for at in placed):
        return True
    return steps[ids.index("push_fixes")].label is None and not any(at > ids.index("fix_plan") for at in placed)


@pytest.mark.parametrize("stage", sorted(CUSTOMIZABLE_STAGES))
@pytest.mark.parametrize("kind", ["feature", "debug", "general"])
def test_a_declaration_round_trips_every_list_it_can_give(stage, kind):
    own = [StageStep(id="risks", label="Risks", kind="stop"), StageStep(id="lint", label="Lint", kind="work")]
    choices = [
        [[step]] if step.id not in renamable_steps(stage, kind) else [
            [step], [step.model_copy(update={"label": f"My {step.id}"})],
            *([[]] if step.id in removable_steps(stage, kind) else []),
        ] for step in default_steps(stage, kind)
    ]
    for chosen in itertools.product(*choices):
        factory = list(itertools.chain(*chosen))
        for count in range(len(own) + 1):
            for places in itertools.combinations_with_replacement(range(len(factory) + 1), count):
                steps = list(factory)
                for place, step in reversed(list(zip(places, own))):
                    steps.insert(place, step)
                if not _takes(steps, flow_agent=stage, own={step.id for step in own[:count]}):
                    with pytest.raises(StepsError) as refused:
                        declaration_for(steps=steps, flow_agent=stage, work_kind=kind, edits=True)
                    assert refused.value.code == "order", steps
                    continue
                text = declaration_for(steps=steps, flow_agent=stage, work_kind=kind, edits=True)
                assert stage_steps(declaration=text, flow_agent=stage, work_kind=kind, edits=True) == steps, text
                check_declaration(text, flow_agent=stage)
                assert FactorySkillFields.model_validate({f"factory_steps_{stage}": text})
        # Each place the page offers beside these steps takes one.
        for slot in step_slots(steps=factory, flow_agent=stage, work_kind=kind, edits=True):
            assert _takes([*factory[:slot], own[0], *factory[slot:]], flow_agent=stage, own={"risks"})
    assert set(KIND_STEP_KEYS) == CUSTOMIZABLE_STAGES


@pytest.mark.parametrize(("steps", "code"), [
    ([("code", "Implement")], "reserved"), ([], "reserved"), ([("code", "(removed)")], "marker"),
])
def test_a_save_without_the_persons_own_text_changes_none_of_factorys_steps(steps, code):
    listed = [StageStep(id="plan", kind="stop"), *(StageStep(id=i, label=label, kind="work") for i, label in steps),
              StageStep(id="sign_off", kind="stop")]
    with pytest.raises(StepsError) as refused:
        declaration_for(steps=listed, flow_agent="build", work_kind="feature", edits=False)
    assert refused.value.code == code
