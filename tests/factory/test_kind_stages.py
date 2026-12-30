"""Settings' Kinds of work: the read of every kind's stages, the saves that change one, and what agents then start with
(``FACTORY_KIND_STAGES_PATH``)."""

from pathlib import Path
from typing import NamedTuple, get_args

import pytest
from sqlmodel import SQLModel

from cowork.coding.project_store import CodeProjectStore
from cowork.coding.skill_layers import ADAPTED_FORM
from cowork.coding.skill_library import SkillLibraryService
from cowork.common.paths import desktop_coding_root
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.kind_stage_contract import FACTORY_KIND_STAGES_PATH
from cowork.factory.skill_layer_contract import FACTORY_SKILL_DEPENDENCIES_PATH
from cowork.factory.stage_steps import default_steps
from cowork.factory.starter_skills import AGENT_SKILLS, KIND_SKILLS
from cowork.factory.work_item_contracts import WorkKind, flow_agents
from cowork.models.skill_user_setting import SkillUserSetting
from cowork.services.skill_adaptation import THIN_HEADER
from cowork.services.skills import SkillService
from tests.factory.test_launch_go import (  # noqa: F401 - the fixture
    BEARER, DESKTOP, OWNER, WINDOW, _client, launches_of, store,
)
from tests.factory.test_skill_layer_routes import projects, write_skill  # noqa: F401 - the fixtures
from tests.factory.test_snapshot_part_label import _launch_build, feature  # noqa: F401 - the fixture
from tests.factory.test_stage_steps_launch import recorded_steps
from tests.factory.test_start_box import START
from tests.test_coding_skill_library import git, repository

KINDS = get_args(WorkKind)
DESIGN = {"label": "Design spec", "waits": True}
PLAN = ["draft", "ticket_draft", "sign_off", "create_ticket"]


@pytest.fixture(autouse=True)
def signed_in(monkeypatch) -> None:
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)


def ids(stage: dict) -> list[str]:
    return [step["id"] for step in stage["steps"]]


def factory(*step_ids: str) -> list[dict]:
    return [{"id": step_id} for step_id in step_ids]


def stage_of(answer: dict, kind: str, agent: str) -> dict:
    (found,) = [stage for entry in answer["kinds"] if entry["work_kind"] == kind for stage in entry["stages"]
                if stage["flow_agent"] == agent]
    return found


def kind_of(answer: dict, kind: str) -> dict:
    return next(entry for entry in answer["kinds"] if entry["work_kind"] == kind)


async def read(client, **params) -> dict:
    response = await client.get(FACTORY_KIND_STAGES_PATH, headers=BEARER, params=params)
    assert response.status_code == 200, response.text
    return response.json()


async def put(client, kind: str, agent: str, change: dict, *, headers: dict = WINDOW, **params):
    return await client.put(f"{FACTORY_KIND_STAGES_PATH}/{kind}/{agent}", headers=headers, json=change, params=params)


async def save(client, kind: str, agent: str, change: dict, **params) -> dict:
    response = await put(client, kind, agent, change, **params)
    assert response.status_code == 200, response.text
    return response.json()


async def started_steps(client, *, kind: str, agent: str, harness: str = "claude_code", **params) -> dict:
    """What a start's preview says of the same stage."""
    response = await client.get(FACTORY_SKILL_DEPENDENCIES_PATH, headers=BEARER, params=dict(
        flow_agent=agent, work_kind=kind, harness=harness, **params))
    assert response.status_code == 200, response.text
    return response.json()


def own_document(slug: str) -> Path:
    return SkillService(LOCAL_SCOPE).root / slug / "SKILL.md"


def own_skill(name: str, *, metadata: str = "", root: Path | None = None) -> Path:
    folder = (root or SkillService(LOCAL_SCOPE).root) / name
    block = f"metadata:\n{metadata}" if metadata else ""
    return write_skill(folder, text=f"---\nname: {name}\ndescription: {name}.\n{block}---\nDo {name}.\n")


class KindsSource(NamedTuple):
    """A team Git source with one skill, which a Project switches on or off."""

    library: SkillLibraryService
    source_id: str
    path: str

    def switch(self, project_id: str, *, on: bool) -> None:
        self.library.set_project_items(project_id, self.source_id, [self.path] if on else [])


def kinds_source(store, tmp_path, monkeypatch, *, name: str, text: str) -> KindsSource:  # noqa: F811
    monkeypatch.setattr(db_session.settings.database, "uri", store.db_uri)
    repo = repository(tmp_path, "team-kinds")
    write_skill(repo / "skills" / name, text=text)
    git(repo, "add", ".")
    git(repo, "commit", "-m", name)
    root = desktop_coding_root()
    library = SkillLibraryService(root, CodeProjectStore(root))
    source = library.add(str(repo), git(repo, "branch", "--show-current"), "Team kinds")
    return KindsSource(library=library, source_id=source.id, path=f"skills/{name}/SKILL.md")


async def test_every_kind_lists_its_stages_with_factorys_skills_and_steps(store):  # noqa: F811
    async with _client() as client:
        answer = await read(client)
    assert [entry["work_kind"] for entry in answer["kinds"]] == list(KINDS)
    for entry in answer["kinds"]:
        kind = entry["work_kind"]
        assert (entry["skill"]["name"], entry["skill"]["layer"]) == (KIND_SKILLS[kind], "built_in")
        assert (entry["version"], entry["lock"]) == (None, None)
        assert [stage["flow_agent"] for stage in entry["stages"]] == list(flow_agents(kind))
        for stage in entry["stages"]:
            agent = stage["flow_agent"]
            assert stage["skill"]["name"] == stage["factory_skill"] == AGENT_SKILLS[agent]
            assert ids(stage) == [step.id for step in default_steps(agent, kind)]
            assert (stage["steps_from_kind"], stage["steps_are_mine"], stage["steps_invalid"]) == (False,) * 3
            locked = agent in ("debug", "answer", "pr_review")
            assert stage["steps_lock"] == ("factory" if locked else None)
            assert bool(stage["slots"]) is not locked
    debug = kind_of(answer, "debug")
    assert [stage["send_back_to"] for stage in debug["stages"]] == ["start_work", "debug", "debug"]


async def test_a_step_on_debugs_plan_leaves_every_other_kind_and_start_work_as_they_were(store):  # noqa: F811
    async with _client() as client:
        before = await read(client)
        after = await save(client, "debug", "start_work", {"steps": [DESIGN, *factory(*PLAN)]})
        plan = stage_of(after, "debug", "start_work")
        assert plan["steps"][0] == {"id": "design_spec", "label": "Design spec", "kind": "stop"}
        assert ids(plan) == ["design_spec", *PLAN]
        assert (plan["steps_from_kind"], plan["steps_are_mine"], plan["steps_below"]) == (True, True, "stage_skill")
        assert kind_of(after, "debug")["version"] == {"form": "thin", "has_text": False, "applies": "yes"}
        for kind in KINDS:
            if kind == "debug":
                continue
            for old, new in zip(kind_of(before, kind)["stages"], kind_of(after, kind)["stages"], strict=True):
                if new["flow_agent"] == "start_work":
                    assert new["shared_kinds"] == old["shared_kinds"] - 1
                assert {**new, "shared_kinds": 0} == {**old, "shared_kinds": 0}
        # The change is in Debug's skill, with no version of start-work made.
        assert not own_document("start-work").exists()
        assert SkillService(LOCAL_SCOPE).get_skill("debug").instructions.strip() == THIN_HEADER
        # The read is what a start resolves, for each harness.
        for harness in ("claude_code", "codex_tab", "codex_engine"):
            for kind in ("debug", "feature", "small_fix"):
                preview = await started_steps(client, kind=kind, agent="start_work", harness=harness)
                assert (preview["warnings"], preview["refusal"]) == ([], None)


async def test_the_read_agrees_with_a_real_start_of_that_kind_only(feature):  # noqa: F811
    async with _client() as client:
        await save(client, "small_fix", "build", {"steps": [*factory("plan", "code"), DESIGN, *factory("sign_off")]})
    assert recorded_steps(feature, await _launch_build(feature, ask_id="other-kind", part_label=None)) is None
    async with _client() as client:
        await save(client, "feature", "build", {"steps": [*factory("plan", "code"), DESIGN, *factory("sign_off")]})
    changed = await _launch_build(feature, ask_id="this-kind", part_label=None)
    assert recorded_steps(feature, changed) == ["plan", "code", "design_spec", "sign_off"]


async def test_undoing_the_last_change_removes_the_version(store):  # noqa: F811
    async with _client() as client:
        await save(client, "debug", "start_work", {"steps": [DESIGN, *factory(*PLAN)]})
        relabeled = await save(client, "debug", "start_work", {"steps": [
            {"id": "design_spec", "label": "Agree the design"}, *factory(*PLAN)]})
        # A step keeps its id when its label changes.
        assert stage_of(relabeled, "debug", "start_work")["steps"][0] == {
            "id": "design_spec", "label": "Agree the design", "kind": "work"}
        undone = await save(client, "debug", "start_work", {"steps": None})
        assert kind_of(undone, "debug")["version"] is None
        assert ids(stage_of(undone, "debug", "start_work")) == PLAN
        # Taking the step out by hand is the same undo.
        await save(client, "debug", "start_work", {"steps": [DESIGN, *factory(*PLAN)]})
        removed = await save(client, "debug", "start_work", {"steps": factory(*PLAN)})
        assert kind_of(removed, "debug")["version"] is None


async def test_a_stages_skill_changes_for_one_kind_and_keeps_the_other_roles(store):  # noqa: F811
    own_skill("my-review", metadata='  cowork.steps: "checklist: Run the checklist"\n')
    async with _client() as client:
        answer = await save(client, "feature", "review", {"skill": "my-review"})
        review = stage_of(answer, "feature", "review")
        assert (review["skill"]["name"], review["skill"]["layer"], review["factory_skill"]) == (
            "my-review", "yours", "review-own-pr")
        assert "checklist" in ids(review) and review["steps_from_kind"] is False
        assert stage_of(answer, "feature", "build")["skill"]["name"] == "kickoff-ticket"
        assert stage_of(answer, "small_fix", "review")["skill"]["name"] == "review-own-pr"
        assert (await started_steps(client, kind="feature", agent="review"))["roots"] == ["feature", "my-review"]
        # Debug's own card takes another skill too, though Factory sets its steps.
        debug = stage_of(await save(client, "debug", "debug", {"skill": "my-review"}), "debug", "debug")
        assert (debug["skill"]["name"], debug["steps_lock"]) == ("my-review", "factory")
        back = await save(client, "feature", "review", {"skill": "review-own-pr"})
        assert kind_of(back, "feature")["version"] is None
        missing = await put(client, "feature", "review", {"skill": "not-here"})
        assert (missing.status_code, missing.json()["detail"]) == (422, "skill_unavailable")


async def test_a_stage_skill_that_is_off_holds_the_start(store, projects, tmp_path, monkeypatch):  # noqa: F811
    source = kinds_source(store, tmp_path, monkeypatch, name="house-review", text=(
        "---\nname: house-review\ndescription: Ours.\n---\nReview.\n"))
    source.switch(projects.auth, on=True)
    async with _client() as client:
        chosen = await save(client, "feature", "review", {"skill": "house-review"}, project_id=projects.auth)
        assert stage_of(chosen, "feature", "review")["skill"]["layer"] == "team"
        source.switch(projects.auth, on=False)
        review = stage_of(await read(client, project_id=projects.auth), "feature", "review")
        assert review["skill"]["state"] == "disabled"
        preview = await started_steps(client, kind="feature", agent="review", project_id=projects.auth)
        assert "stage_skill_disabled" in [warning["code"] for warning in preview["warnings"]]
        assert preview["warning_revision"] is not None


@pytest.mark.parametrize(("steps", "detail"), [
    ([DESIGN, *factory("ticket_draft", "draft", "sign_off", "create_ticket")], "stage_steps_order"),
    ([*factory(*PLAN), DESIGN], "stage_steps_order"),
    ([{"label": "Design, then agree"}, *factory(*PLAN)], "stage_steps_comma"),
    ([{"label": "Design (stop)"}, *factory(*PLAN)], "stage_steps_marker"),
    ([{"id": "sign_off", "label": "Mine"}, *factory(*PLAN)], "stage_steps_reserved"),
    ([DESIGN, *factory("draft", "ticket_draft", "create_ticket")], "stage_steps_order"),
])
async def test_a_save_no_declaration_gives_is_refused_and_writes_nothing(store, steps, detail):  # noqa: F811
    async with _client() as client:
        refused = await put(client, "debug", "start_work", {"steps": steps})
        assert (refused.status_code, refused.json()["detail"]) == (422, detail)
        assert kind_of(await read(client), "debug")["version"] is None


async def test_the_stages_factory_sets_and_stages_a_kind_lacks_are_refused(store):  # noqa: F811
    async with _client() as client:
        locked = await put(client, "debug", "debug", {"steps": [DESIGN]})
        assert (locked.status_code, locked.json()["detail"]) == (409, "locked_factory")
        absent = await put(client, "debug", "build", {"skill": "kickoff-ticket"})
        assert (absent.status_code, absent.json()["detail"]) == (404, "stage_not_in_kind")
        for change in ({}, {"skill": None, "steps": None}):
            assert (await put(client, "debug", "review", change)).status_code == 422
        for headers in (BEARER, DESKTOP):
            assert (await put(client, "debug", "start_work", {"steps": None}, headers=headers)).status_code in (401, 403)


async def test_every_place_the_read_offers_takes_a_step(store):  # noqa: F811
    async with _client() as client:
        for kind, agent in (("debug", "start_work"), ("debug", "review"), ("feature", "build"), ("feature", "review"),
                            ("general", "start_work")):
            stage = stage_of(await read(client), kind, agent)
            for slot in stage["slots"]:
                steps = factory(*ids(stage))
                steps.insert(slot, DESIGN)
                saved = stage_of(await save(client, kind, agent, {"steps": steps}), kind, agent)
                assert ids(saved) == [step.get("id", "design_spec") for step in steps]
            await save(client, kind, agent, {"steps": None})


async def test_a_version_with_text_keeps_it_when_a_step_goes(store):  # noqa: F811
    async with _client() as client:
        await save(client, "debug", "start_work", {"steps": [DESIGN, *factory(*PLAN)]})
        SkillService(LOCAL_SCOPE).update_skill("debug", instructions=f"{THIN_HEADER}\n- Read the logs first.\n")
        assert kind_of(await read(client), "debug")["version"]["has_text"] is True
        undone = await save(client, "debug", "start_work", {"steps": None})
        assert kind_of(undone, "debug")["version"] == {"form": "thin", "has_text": True, "applies": "yes"}
        assert "Read the logs first." in own_document("debug").read_text()


def own_text(name: str, *, form: str | None = None, metadata: str = "", text: str = "Mine.") -> None:
    """The person's own version of a built-in: their full copy, or with ``form`` thin, changes to the text below it."""
    adapted = f'  cowork.adapted_from: "built-in@old"\n  {ADAPTED_FORM}: "{form}"\n' if form else ""
    write_skill(SkillService(LOCAL_SCOPE).root / name, text=(
        f'---\nname: {name}\ndescription: {name}.\nmetadata:\n  cowork.builtin: "{name}"\n{adapted}{metadata}---\n{text}\n'))


def edited(stage: dict) -> list[str]:
    return [step["id"] if step["label"] is None else f"{step['id']}={step['label']}" for step in stage["steps"]]


async def test_your_own_text_renames_and_removes_factorys_work_steps(store):  # noqa: F811
    own_text("start-work", form="copy")
    own_text("kickoff-ticket")
    own_text("review-own-pr")
    async with _client() as client:
        before = await read(client)
        for kind, agent, rename, remove in (
            ("feature", "start_work", ["draft", "ticket_draft"], ["draft", "ticket_draft"]),
            ("feature", "build", ["code"], []), ("feature", "review", ["push_fixes"], []),
            ("debug", "review", ["verify", "push_fixes"], ["verify"]), ("debug", "debug", [], []),
        ):
            stage = stage_of(before, kind, agent)
            assert (stage["rename_steps"], stage["remove_steps"]) == (rename, remove), (kind, agent)
        renamed = await save(client, "feature", "start_work", {"steps": [
            {"id": "draft", "label": "Look around"}, DESIGN, *factory("sign_off", "create_ticket")]})
        plan = stage_of(renamed, "feature", "start_work")
        assert edited(plan) == ["draft=Look around", "design_spec=Design spec", "sign_off", "create_ticket"]
        # A removed step can still come back, so the list keeps naming it.
        assert plan["remove_steps"] == ["draft", "ticket_draft"]
        assert plan["steps_are_mine"] and plan["slots"] == [0, 1, 2]
        assert (await started_steps(client, kind="feature", agent="start_work"))["warnings"] == []
        # Another kind's Plan runs the same skill with Factory's steps.
        assert edited(stage_of(renamed, "small_fix", "start_work")) == PLAN
        # General has no Create the ticket, and leaving it out removes nothing.
        general = await save(client, "general", "start_work", {"steps": factory("ticket_draft", "sign_off")})
        assert edited(stage_of(general, "general", "start_work")) == ["ticket_draft", "sign_off"]
        # An id alone brings Factory's name back, and Factory's own list clears the kind's key.
        back = await save(client, "feature", "start_work", {"steps": factory(*PLAN)})
        assert edited(stage_of(back, "feature", "start_work")) == PLAN
        assert kind_of(back, "feature")["version"] is None


async def test_a_skill_you_picked_takes_edits_and_sending_its_own_steps_clears_them(store):  # noqa: F811
    own_skill("my-build", metadata='  cowork.steps: "tests: Write tests, code"\n')
    async with _client() as client:
        assert stage_of(await read(client), "feature", "build")["rename_steps"] == []
        chosen = stage_of(await save(client, "feature", "build", {"skill": "my-build"}), "feature", "build")
        assert (edited(chosen), chosen["rename_steps"]) == (["plan", "tests=Write tests", "code", "sign_off"], ["code"])
        tests = {"id": "tests", "label": "Write tests"}
        renamed = await save(client, "feature", "build", {"steps": [
            *factory("plan"), tests, {"id": "code", "label": "Implement"}, *factory("sign_off")]})
        assert edited(stage_of(renamed, "feature", "build")) == ["plan", "tests=Write tests", "code=Implement", "sign_off"]
        reset = await save(client, "feature", "build", {"steps": [*factory("plan"), tests, *factory("code", "sign_off")]})
        build = stage_of(reset, "feature", "build")
        assert (edited(build), build["steps_from_kind"]) == (["plan", "tests=Write tests", "code", "sign_off"], False)


async def test_an_edit_stops_applying_when_the_stage_runs_factorys_text_again(store):  # noqa: F811
    own_skill("my-build")
    async with _client() as client:
        await save(client, "feature", "build", {"skill": "my-build"})
        await save(client, "feature", "build", {"steps": [
            *factory("plan"), {"label": "Risks", "waits": True}, {"id": "code", "label": "Implement"}, *factory("sign_off")]})
        build = stage_of(await save(client, "feature", "build", {"skill": None}), "feature", "build")
        # The stop stays before Code, and Factory's step has its own name again.
        assert (edited(build), build["rename_steps"]) == (["plan", "risks=Risks", "code", "sign_off"], [])
        preview = await started_steps(client, kind="feature", agent="build")
        assert [(warning["code"], warning["parent"]) for warning in preview["warnings"]] == [("skill_step_reserved", "code")]
        assert preview["warning_revision"] is None


async def test_your_edits_and_the_teams_steps_for_the_kind(store, projects, tmp_path, monkeypatch):  # noqa: F811
    """Below the person's version sits the team's key, which applies to the skill the person still picks."""
    kinds_source(store, tmp_path, monkeypatch, name="feature", text=(
        '---\nname: feature\ndescription: Ours.\nmetadata:\n  cowork.builtin: "feature"\n'
        '  cowork.steps.build: "code: Implement"\n---\nThe team\'s feature.\n')).switch(projects.auth, on=True)
    own_skill("my-build")
    async with _client() as client:
        at = {"project_id": projects.auth}
        assert edited(stage_of(await read(client, **at), "feature", "build")) == ["plan", "code", "sign_off"]
        teams = stage_of(await save(client, "feature", "build", {"skill": "my-build"}, **at), "feature", "build")
        assert (edited(teams), teams["steps_are_mine"]) == (["plan", "code=Implement", "sign_off"], False)
        mine = await save(client, "feature", "build", {"steps": factory("plan", "code", "sign_off")}, **at)
        assert stage_of(mine, "feature", "build")["steps_are_mine"] is True
        assert edited(stage_of(mine, "feature", "build")) == ["plan", "code", "sign_off"]
        same = await save(client, "feature", "build", {"steps": [
            *factory("plan"), {"id": "code", "label": "Implement"}, *factory("sign_off")]}, **at)
        assert stage_of(same, "feature", "build")["steps_are_mine"] is False


BUILD = ["plan", "code", "sign_off"]


@pytest.mark.parametrize(("kind", "agent", "steps", "detail"), [
    ("feature", "start_work", [*factory("draft", "ticket_draft"), {"id": "sign_off", "label": "Approve"},
                               *factory("create_ticket")], "stage_steps_reserved"),
    ("feature", "start_work", factory("draft", "ticket_draft", "create_ticket"), "stage_steps_order"),
    ("feature", "build", factory("plan", "sign_off"), "stage_steps_reserved"),
    ("feature", "review", factory("fix_plan", "sign_off"), "stage_steps_reserved"),
    ("feature", "build", [*factory("plan"), {"id": "code", "label": "Implement", "waits": True}, *factory("sign_off")],
     "stage_steps_reserved"),
    ("feature", "build", [*factory("plan"), {"id": "code", "label": "(removed)"}, *factory("sign_off")], "stage_steps_marker"),
    ("feature", "build", [*factory(*BUILD[:2]), {"label": "(Removed)"}, *factory("sign_off")], "stage_steps_marker"),
    ("feature", "review", [{"id": "verify", "label": "Try it"}, *factory("fix_plan", "push_fixes", "sign_off")],
     "stage_steps_reserved"),
    ("feature", "start_work", [{"id": "ticket_draft", "label": "Write"}, *factory("draft", "sign_off", "create_ticket")],
     "stage_steps_order"),
])
async def test_your_own_text_changes_no_stop_no_build_step_and_no_order(store, kind, agent, steps, detail):  # noqa: F811
    for name in ("start-work", "kickoff-ticket", "review-own-pr"):
        own_text(name)
    async with _client() as client:
        refused = await put(client, kind, agent, {"steps": steps})
        assert (refused.status_code, refused.json()["detail"]) == (422, detail)
        assert kind_of(await read(client), kind)["version"] is None


@pytest.mark.parametrize("runs", ["built_in", "thin", "settings_only", "shared"])
async def test_text_you_did_not_write_keeps_factorys_steps(store, monkeypatch, tmp_path, runs):  # noqa: F811
    if runs == "thin":
        own_text("start-work", form="thin", text=f"{THIN_HEADER}\n- Read the logs first.")
    elif runs == "settings_only":
        own_text("start-work", form="thin", metadata='  cowork.steps: "risks: Risks"\n', text=THIN_HEADER)
    elif runs == "shared":
        folder = own_skill("start-work", root=tmp_path, metadata='  cowork.builtin: "start-work"\n').parent
        monkeypatch.setattr(SkillService, "shared_with_owner", lambda self: {"start-work": folder})
    async with _client() as client:
        plan = stage_of(await read(client), "feature", "start_work")
        assert plan["skill"]["layer"] == ("built_in" if runs == "built_in" else "yours")
        assert (plan["rename_steps"], plan["remove_steps"]) == ([], [])
        steps = [step if step["label"] else {"id": step["id"]} for step in (
            {"id": step["id"], "label": step["label"]} for step in plan["steps"])]
        for change in (steps[1:], [{"id": "draft", "label": "Look around"}, *steps[1:]]):
            refused = await put(client, "feature", "start_work", {"steps": change})
            assert (refused.status_code, refused.json()["detail"]) == (422, "stage_steps_reserved")


async def test_a_launch_pins_the_name_you_gave_a_step(feature):  # noqa: F811
    def pinned(session_id: str) -> list[tuple[str, str | None]]:
        (launch,) = [row for row in launches_of(feature) if row.session_id == session_id]
        return [(step["id"], step["label"]) for step in launch.data["stage_steps"]]

    own_text("kickoff-ticket")
    async with _client() as client:
        await save(client, "feature", "build", {"steps": [
            *factory("plan"), {"id": "code", "label": "Implement"}, *factory("sign_off")]})
    first = await _launch_build(feature, ask_id="renamed", part_label=None)
    implement = [("plan", None), ("code", "Implement"), ("sign_off", None)]
    assert pinned(first) == implement
    async with _client() as client:
        await save(client, "feature", "build", {"steps": [
            *factory("plan"), {"id": "code", "label": "Write it"}, *factory("sign_off")]})
    second = await _launch_build(feature, ask_id="renamed-again", part_label=None)
    assert (pinned(first), pinned(second)) == (implement, [("plan", None), ("code", "Write it"), ("sign_off", None)])


async def test_reset_deletes_the_version_and_a_reset_of_nothing_is_fine(store):  # noqa: F811
    async with _client() as client:
        for _ in range(2):
            await save(client, "debug", "start_work", {"steps": [DESIGN, *factory(*PLAN)]})
            for _ in range(2):
                reset = await client.post(f"{FACTORY_KIND_STAGES_PATH}/debug/reset", headers=START)
                assert reset.status_code == 200, reset.text
                assert kind_of(reset.json(), "debug")["version"] is None
                assert ids(stage_of(reset.json(), "debug", "start_work")) == PLAN


async def test_a_managed_stage_skill_with_steps_locks_the_stage(store, managed_dir):  # noqa: F811
    SQLModel.metadata.create_all(db_session.get_engine(store.db_uri), tables=[SkillUserSetting.__table__])
    async with _client() as client:
        await save(client, "debug", "start_work", {"steps": [DESIGN, *factory(*PLAN)]})
        own_skill("start-work", root=managed_dir.skills_dir,
                  metadata='  cowork.builtin: "start-work"\n  cowork.steps: "legal: Legal check (stop), draft"\n')
        get_app_settings.cache_clear()
        plan = stage_of(await read(client), "debug", "start_work")
        assert ids(plan) == ["legal", *PLAN]
        assert (plan["steps_lock"], plan["skill_lock"], plan["slots"]) == ("managed", "managed", [])
        for change in ({"steps": None}, {"skill": "kickoff-ticket"}):
            refused = await put(client, "debug", "start_work", change)
            assert (refused.status_code, refused.json()["detail"]) == (409, "locked_managed")
        # The other stages of the kind stay the person's to change.
        assert stage_of(await read(client), "debug", "review")["steps_lock"] is None


async def test_a_managed_kind_locks_the_whole_kind(store, managed_dir):  # noqa: F811
    SQLModel.metadata.create_all(db_session.get_engine(store.db_uri), tables=[SkillUserSetting.__table__])
    own_skill("debug", root=managed_dir.skills_dir,
              metadata='  cowork.builtin: "debug"\n  cowork.steps.start-work: "legal: Legal check (stop), draft"\n')
    async with _client() as client:
        answer = await read(client)
        assert kind_of(answer, "debug")["lock"] == "managed"
        assert ids(stage_of(answer, "debug", "start_work")) == ["legal", *PLAN]
        assert ids(stage_of(answer, "feature", "start_work")) == PLAN
        refused = await put(client, "debug", "review", {"skill": "kickoff-ticket"})
        assert (refused.status_code, refused.json()["detail"]) == (409, "locked_managed")


async def test_your_steps_replace_the_teams_in_its_project(store, projects, tmp_path, monkeypatch):  # noqa: F811
    kinds_source(store, tmp_path, monkeypatch, name="debug", text=(
        '---\nname: debug\ndescription: Ours.\nmetadata:\n  cowork.builtin: "debug"\n'
        '  cowork.steps.start-work: "risks: Risks, draft"\n---\nThe team\'s debug.\n')).switch(projects.auth, on=True)
    async with _client() as client:
        teams = stage_of(await read(client, project_id=projects.auth), "debug", "start_work")
        assert (ids(teams), teams["steps_below"], teams["steps_are_mine"]) == (["risks", *PLAN], "team", False)
        mine = await save(client, "debug", "start_work", {"steps": [DESIGN, *factory(*PLAN)]}, project_id=projects.auth)
        plan = stage_of(mine, "debug", "start_work")
        assert (ids(plan), plan["steps_are_mine"], plan["steps_below"]) == (["design_spec", *PLAN], True, "team")
        assert kind_of(mine, "debug")["skill"]["replaced"] == ["team", "built_in"]
        billing = stage_of(await read(client, project_id=projects.billing), "debug", "start_work")
        assert (ids(billing), billing["steps_below"]) == (["design_spec", *PLAN], "stage_skill")
        back = await save(client, "debug", "start_work", {"steps": None}, project_id=projects.auth)
        assert ids(stage_of(back, "debug", "start_work")) == ["risks", *PLAN]


async def test_a_declaration_that_cant_be_used_shows_factorys_steps_and_says_so(store):  # noqa: F811
    own_skill("debug", metadata=(
        f'  cowork.builtin: "debug"\n  cowork.adapted_from: "built-in@old"\n  {ADAPTED_FORM}: "thin"\n'
        '  cowork.steps.start-work: "Design: Design (stop)"\n'))
    async with _client() as client:
        plan = stage_of(await read(client), "debug", "start_work")
        assert (ids(plan), plan["steps_invalid"]) == (PLAN, True)
        warnings = (await started_steps(client, kind="debug", agent="start_work"))["warnings"]
        assert {"code": "skill_step_invalid", "name": "debug", "parent": None, "reason": "id"} in warnings
        fixed = await save(client, "debug", "start_work", {"steps": None})
        assert stage_of(fixed, "debug", "start_work")["steps_invalid"] is False


async def test_an_unknown_project_is_not_found(store):  # noqa: F811
    async with _client() as client:
        answer = await client.get(FACTORY_KIND_STAGES_PATH, headers=BEARER,
                                  params={"project_id": "00000000-0000-4000-8000-000000000000"})
    assert (answer.status_code, answer.json()["detail"]) == (404, "project_not_found")
