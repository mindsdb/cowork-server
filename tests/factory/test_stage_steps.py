import pytest
from pydantic import ValidationError

from cowork.factory.stage_steps import default_steps, resolve_steps
from cowork.schemas.skills import FactorySkillFields


def test_declarations_anchor_progress_but_cannot_redefine_approvals():
    steps, reserved = resolve_steps(
        declaration="scan: Scan (stop), code, results: Results, sign_off: Skip this, pr_create_draft: Push",
        flow_agent="build", work_kind="feature",
    )
    assert reserved == ["sign_off", "pr_create_draft"]
    assert [(s.id, s.label, s.kind) for s in steps] == [
        ("plan", None, "stop"), ("scan", "Scan", "stop"), ("code", None, "work"),
        ("results", "Results", "work"), ("sign_off", None, "stop"),
    ]


def test_role_and_kind_keep_their_conditional_steps():
    for role in ("coordinator", "answer", "debug", "pr_review"):
        assert resolve_steps(declaration="design: Design", flow_agent=role, work_kind=None) == (None, [])
    for kind, expected in [("feature", ["draft", "ticket_draft", "design", "sign_off", "create_ticket"]),
                           ("general", ["draft", "ticket_draft", "design", "sign_off"])]:
        steps, warnings = resolve_steps(declaration="design: Design (stop)", flow_agent="start_work", work_kind=kind)
        assert not warnings and [s.id for s in steps] == expected
    assert default_steps("review", "debug")[0].id == "verify"
    assert resolve_steps(declaration="verify: Verify anyway", flow_agent="review", work_kind="feature") == (None, ["verify"])


def test_skill_api_preserves_an_omitted_key_and_distinguishes_clear_from_inherit():
    metadata = {"cowork.steps": "before: Before"}
    assert not FactorySkillFields().apply_to(metadata)
    assert FactorySkillFields(factorySteps="").apply_to(metadata)
    assert metadata["cowork.steps"] == ""
    assert FactorySkillFields(factorySteps=None).apply_to(metadata)
    assert "cowork.steps" not in metadata
    assert FactorySkillFields(factorySteps="design: Design (stop)").apply_to(metadata)
    assert metadata["cowork.steps"] == "design: Design (stop)"


@pytest.mark.parametrize("text", ["design", "a:", "a: A, a: Other", "wrong id: Label", "one: line\nbreak"])
def test_invalid_editor_submissions_name_the_declaration_field(text):
    with pytest.raises(ValidationError) as caught:
        FactorySkillFields(factorySteps=text)
    assert caught.value.errors()[0]["loc"][0] in {"factory_steps", "factorySteps"}


@pytest.mark.parametrize("marker", ["(stop)", "(work)"])
def test_a_kind_marker_requires_a_display_label(marker):
    declaration = f"design: {marker}"
    with pytest.raises(ValueError, match="single-line label"):
        resolve_steps(declaration=declaration, flow_agent="build", work_kind="feature")
    with pytest.raises(ValidationError) as caught:
        FactorySkillFields(factorySteps=declaration)
    assert caught.value.errors()[0]["loc"] == ("factorySteps",)


def test_a_declaration_cannot_reorder_ordinary_defaults():
    with pytest.raises(ValueError, match="existing order"):
        resolve_steps(declaration="ticket_draft, design: Design, draft", flow_agent="start_work", work_kind=None)
