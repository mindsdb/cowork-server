from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import get_args
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError
from sqlmodel import select

from cowork import app_secret
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.dev_setup import run_dev_setup
from cowork.factory.ask_records import Harness
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER, StartHarness
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.events import HarnessPick
from cowork.factory.kind_of_work import (
    _DEFAULT_FAMILY, RECOMMENDED_PICKS, list_kind_of_work, resolve_start_prefill, seed_kind_of_work,
)
from cowork.factory.kind_pick_contract import FACTORY_DEFAULT_PICKS_PATH, FACTORY_KIND_OF_WORK_PATH, FACTORY_START_PREFILL_PATH, DefaultFamily
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.model_menu import FactoryModelMenu, ModelMenuEntry, record_model_menu
from cowork.factory.models import KindOfWorkRow, KindOfWorkSeedRow, UserDefaultPickRow
from cowork.factory.schemas import factory_api_markers
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.project import Project
from cowork.server import create_app
from tests._launch_handoff import PROOF, TOKEN


BEARER = {"Authorization": f"Bearer {TOKEN}"}
WINDOW = {**BEARER, app_secret.WINDOW_PROOF_HEADER: PROOF, FACTORY_SIGNED_IN_HEADER: "1"}
CLAUDE_LINE = {"model": "claude-sonnet-5-5", "effort": "high", "ultracode": False}
CLAUDE_ROW = {**CLAUDE_LINE, "harness": "claude_code", "launch_mode": "own_login", "mode": "auto"}
CLAUDE_PATH = FACTORY_DEFAULT_PICKS_PATH + "/claude_code"
REFACTOR = FACTORY_KIND_OF_WORK_PATH + "/refactor"


def test_every_harness_maps_to_a_personal_default_family():
    assert set(_DEFAULT_FAMILY) == set(get_args(Harness))
    assert set(_DEFAULT_FAMILY.values()) == set(get_args(DefaultFamily))


def test_boot_seeds_each_owner_once_and_preserves_edits_and_deletions(factory_home, empty_factory_database, monkeypatch):
    query = "SELECT * FROM factory_kind_of_work_picks WHERE owner_user_id = ? ORDER BY work_kind"
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "alex")
    run_dev_setup()
    first = factory_home.rows(sql=query, parameters=("alex",))
    assert len(first) == 13
    for _ in range(10):
        run_dev_setup()
    assert factory_home.rows(sql=query, parameters=("alex",)) == first
    with write_transaction(db_uri=factory_home.db_uri) as db:
        rows = {row.work_kind: row for row in db.exec(select(KindOfWorkRow))}
        rows["docs"].model = "edited"
        db.delete(rows["feature"])
    run_dev_setup()
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "blair")
    run_dev_setup()
    assert len(factory_home.rows(sql=query, parameters=("blair",))) == 13
    with read_transaction(db_uri=factory_home.db_uri) as db:
        edited = {row.work_kind: row for row in list_kind_of_work(session=db, owner="alex", project_id=None)}
    assert len(edited) == 12
    assert "feature" not in edited
    assert edited["docs"].model == "edited"


def test_concurrent_initialization_commits_one_seed(factory_home):
    run_factory_migrations(db_uri=factory_home.db_uri)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = [pool.submit(seed_kind_of_work, db_uri=factory_home.db_uri, owner="alex") for _ in range(2)]
        for result in results:
            result.result()
    assert factory_home.rows(sql="SELECT count(*) FROM factory_kind_of_work_picks") == [(13,)]
    assert factory_home.rows(sql="SELECT owner_user_id FROM factory_kind_of_work_seeds") == [("alex",)]


def test_a_kind_shipped_after_an_owners_seed_arrives_once_and_stays_removed(factory_home):
    """An owner seeded before Fix my PR shipped holds the twelve older kinds, as the seed revision records them."""
    run_factory_migrations(db_uri=factory_home.db_uri)
    seed_kind_of_work(db_uri=factory_home.db_uri, owner="alex")
    kinds = "SELECT work_kind FROM factory_kind_of_work_picks WHERE owner_user_id = 'alex' ORDER BY work_kind"
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.delete(db.exec(select(KindOfWorkRow).where(KindOfWorkRow.work_kind == "pr_fix")).one())
        db.delete(db.exec(select(KindOfWorkRow).where(KindOfWorkRow.work_kind == "docs")).one())
        seed = db.get(KindOfWorkSeedRow, "alex")
        seed.kinds = [kind for kind in seed.kinds if kind != "pr_fix"]
    seed_kind_of_work(db_uri=factory_home.db_uri, owner="alex")
    with read_transaction(db_uri=factory_home.db_uri) as db:
        row = db.exec(select(KindOfWorkRow).where(KindOfWorkRow.work_kind == "pr_fix")).one()
        assert (row.harness, row.model, row.effort, row.mode) == ("claude_code", "opus", "high", "manual")
    after = [kind for (kind,) in factory_home.rows(sql=kinds)]
    assert "pr_fix" in after and "docs" not in after
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.delete(db.exec(select(KindOfWorkRow).where(KindOfWorkRow.work_kind == "pr_fix")).one())
    seed_kind_of_work(db_uri=factory_home.db_uri, owner="alex")
    assert "pr_fix" not in [kind for (kind,) in factory_home.rows(sql=kinds)]


@pytest.mark.parametrize("project_id", [None, "project-1"])
def test_duplicate_owner_kind_is_rejected_in_each_scope(factory_home, project_id):
    run_factory_migrations(db_uri=factory_home.db_uri)
    fields = dict(owner_user_id="alex", project_id=project_id, work_kind="docs", harness="claude_code",
                  launch_mode="own_login", model="claude-sonnet-5-5", effort="low", mode="manual", ultracode=False)
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.add(KindOfWorkRow(id="first", **fields))
    with pytest.raises(IntegrityError):
        with write_transaction(db_uri=factory_home.db_uri) as session:
            session.add(KindOfWorkRow(id="second", **fields))
    assert factory_home.rows(sql="SELECT id FROM factory_kind_of_work_picks") == [("first",)]


@pytest.fixture
def owner_client(factory_home, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "alex")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    get_app_settings.cache_clear()
    client = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    try:
        yield client
    finally:
        client.close()


@pytest.fixture
def picks(factory_home, factory_work_item_project, owner_client):
    run_factory_migrations(db_uri=factory_home.db_uri)
    seed_kind_of_work(db_uri=factory_home.db_uri, owner="alex")
    return owner_client


def test_get_lists_shipped_rows_then_only_this_owners_project_overrides(picks, factory_home, factory_work_item_project):
    headers = {"Authorization": f"Bearer {TOKEN}"}
    reply = picks.get(FACTORY_KIND_OF_WORK_PATH, headers=headers)
    assert reply.status_code == 200
    rows = reply.json()
    assert len(rows) == len({row["id"] for row in rows}) == 13
    assert all(row["project_id"] is None and row["owner_user_id"] == "alex" for row in rows)
    sonnet, opus, sol = "sonnet", "opus", "gpt-sol-6-1"
    assert {r["work_kind"]: (r["harness"], r["model"], r["effort"]) for r in rows} == {
        "feature": ("claude_code", opus, "high"), "small_fix": ("claude_code", sonnet, "medium"),
        "debug": ("claude_code", opus, "xhigh"), "pr_review": ("codex_engine", sol, "high"),
        "pr_fix": ("claude_code", opus, "high"),
        "refactor": ("claude_code", opus, "high"), "tests": ("codex_engine", sol, "medium"),
        "docs": ("claude_code", sonnet, "low"), "dependency_update": ("codex_engine", sol, "low"),
        "security": ("claude_code", opus, "max"), "ops": ("claude_code", sonnet, "medium"),
        "architecture": ("claude_code", opus, "xhigh"), "general": ("anton", "claude-sonnet-5-5", "medium"),
    }
    assert {r["work_kind"] for r in rows if r["mode"] == "auto"} == {"docs", "tests", "dependency_update"}
    assert {r["work_kind"] for r in rows if r["ultracode"]} == {"architecture"}
    assert all(r["launch_mode"] == ("own_login" if r["harness"] == "claude_code" else None) for r in rows)
    with write_transaction(db_uri=factory_home.db_uri) as db:
        fix = next(r for r in rows if r["work_kind"] == "small_fix")
        for owner, project in [("alex", factory_work_item_project), ("alex", str(uuid4())), ("blair", factory_work_item_project)]:
            db.add(KindOfWorkRow(**{**fix, "id": str(uuid4()), "owner_user_id": owner, "project_id": project, "effort": "high"}))
    params = {"project_id": factory_work_item_project}
    reply = picks.get(FACTORY_KIND_OF_WORK_PATH, headers=headers, params=params)
    assert reply.status_code == 200
    scoped = reply.json()
    assert scoped[:-1] == rows
    assert (scoped[-1]["owner_user_id"], scoped[-1]["project_id"]) == ("alex", factory_work_item_project)
    assert picks.get(FACTORY_KIND_OF_WORK_PATH, headers=headers).json() == rows
    # Each prefill reports the mode its work item starts in: the Docs row ships in Auto.
    for kind, source, model, effort, mode in [
        ("small_fix", "kind_of_work_table", sonnet, "high", "manual"),
        ("docs", "kind_of_work_table", sonnet, "low", "auto"),
        ("general", "kind_of_work_table", "claude-sonnet-5-5", "medium", "manual"),
    ]:
        response = picks.get(FACTORY_START_PREFILL_PATH, headers=headers, params={**params, "work_kind": kind})
        assert response.status_code == 200
        assert response.json() == {
            "prefill_source": source,
            "prefill": {"harness": "anton" if kind == "general" else "claude_code",
                        "launch_mode": None if kind == "general" else "own_login", "model": model,
                        "effort": effort, "ultracode": False, "mode": mode},
        }
    assert factory_home.rows(sql="SELECT count(*) FROM factory_events") == [(0,)]


@pytest.mark.parametrize("auth_on", [True, False])
def test_all_pick_reads_require_the_bearer_even_on_an_anonymous_server(factory_home, monkeypatch, auth_on):
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", str(auth_on).lower())
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    get_app_settings.cache_clear()
    client = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    try:
        for path in (FACTORY_KIND_OF_WORK_PATH, FACTORY_START_PREFILL_PATH, FACTORY_DEFAULT_PICKS_PATH):
            assert client.get(path, params={"work_kind": "docs"}).status_code == 401
    finally:
        client.close()


@pytest.mark.parametrize("harness", ["claude_code", "codex_engine", "anton", "codex_tab"])
def test_explicit_harness_must_be_launchable_in_this_build(picks, factory_work_item_project, harness):
    response = picks.get(
        FACTORY_START_PREFILL_PATH, headers={"Authorization": f"Bearer {TOKEN}"},
        params={"project_id": factory_work_item_project, "work_kind": "tests", "harness": harness},
    )
    if harness not in get_args(StartHarness):
        assert response.status_code == 422
        return
    assert response.status_code == 200
    assert response.json()["prefill"]["harness"] == harness
    source = "kind_of_work_table" if harness == "codex_engine" else "recommended"
    assert response.json()["prefill_source"] == source


def test_signed_out_reads_refuse_pick_routes(picks, monkeypatch):
    monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR)
    for path in (FACTORY_KIND_OF_WORK_PATH, FACTORY_START_PREFILL_PATH, FACTORY_DEFAULT_PICKS_PATH):
        reply = picks.get(path, params={"work_kind": "docs"}, headers={"Authorization": f"Bearer {TOKEN}"})
        assert reply.status_code == 401


def test_engine_project_default_precedes_user_default_only_after_a_launchable_kind_row(
    picks, factory_home, factory_work_item_project,
):
    project = factory_work_item_project
    fallback = HarnessPick(harness="codex_engine", model="personal", effort="medium", mode="manual")
    with write_transaction(db_uri=factory_home.db_uri) as session:
        stored = session.get(Project, UUID(project))
        stored.code_default_model = "project-model"
        stored.code_default_reasoning_effort = "high"
        stored.code_permission_mode = "supervised"

        def resolve(kind):
            return resolve_start_prefill(session=session, owner="alex", project_id=project, work_kind=kind, mode="manual",
                                         harness="codex_engine", supported_harnesses=("claude_code", "codex_engine"),
                                         user_default=fallback)

        kind = resolve("tests")
        assert (kind.prefill_source, kind.prefill.model, kind.prefill.effort) == ("kind_of_work_table", "gpt-sol-6-1", "medium")
        latest = resolve("general")
        assert latest.prefill_source == "project_default"
        assert latest.prefill.model_dump() == {"harness": "codex_engine", "launch_mode": None, "model": "project-model",
                                              "effort": "high", "ultracode": False, "mode": "manual"}
        stored.code_default_model = stored.code_default_reasoning_effort = None
        personal = resolve("general")
        assert personal.prefill_source == "user_default" and personal.prefill == fallback
        stored.code_default_model = "gpt-5.6-sol"
        assert resolve("general").prefill.model == "gpt"
        stored.code_default_model = "legacy/id-outside-start-grammar"
        assert resolve("general") == personal
        stored.code_default_reasoning_effort = "disabled"
        assert resolve("general") == personal
        stored.code_default_model = "project-model"
        # Code mode's stored custom level does not prevent the engine starting on the Project's model.
        assert resolve("general").prefill.effort is None

        assert resolve("general").prefill.model == "project-model"
        session.add(KindOfWorkRow(id=str(uuid4()), owner_user_id="alex", project_id=project, work_kind="tests",
                                  harness="codex_engine", model="invalid-override", effort="turbo",
                                  ultracode=False, mode="manual"))
        assert resolve("tests") == kind


@pytest.mark.parametrize(("effort", "mode", "model"), [
    ("high", "mindshub", "other-model"),
    ("turbo", "own_login", "sonnet"),
])
def test_project_claude_override_and_unsupported_fallback(picks, factory_home, factory_work_item_project, effort, mode, model):
    project = factory_work_item_project
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.add(KindOfWorkRow(id=str(uuid4()), owner_user_id="alex", project_id=project, work_kind="docs",
                                  harness="claude_code", launch_mode="mindshub", model="other-model", effort=effort,
                                  ultracode=False, mode="manual"))
    reply = picks.get(FACTORY_START_PREFILL_PATH, headers={"Authorization": f"Bearer {TOKEN}"},
                      params={"project_id": project, "work_kind": "docs", "harness": "claude_code"})
    assert reply.status_code == 200
    assert reply.json()["prefill_source"] == "kind_of_work_table"
    assert (reply.json()["prefill"]["model"], reply.json()["prefill"]["launch_mode"]) == (model, mode)


def test_unrecognized_stored_harness_skips_only_its_row(picks, factory_home, factory_work_item_project, caplog):
    project = factory_work_item_project
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.add(KindOfWorkRow(id="future-override", owner_user_id="alex", project_id=project, work_kind="docs",
                                  harness="future-harness", mode="manual", ultracode=False))
    headers = {"Authorization": f"Bearer {TOKEN}"}
    rows = picks.get(FACTORY_KIND_OF_WORK_PATH, headers=headers, params={"project_id": project})
    assert rows.status_code == 200
    assert len(rows.json()) == 13 and all(row["id"] != "future-override" for row in rows.json())
    reply = picks.get(FACTORY_START_PREFILL_PATH, headers=headers, params={"project_id": project, "work_kind": "docs"})
    assert reply.status_code == 200
    assert (reply.json()["prefill_source"], reply.json()["prefill"]["model"]) == ("kind_of_work_table", "sonnet")
    assert "future-override (fields: harness)" in caplog.text


def test_engine_prefill_checks_the_selected_models_cached_efforts(
    picks, factory_home, factory_work_item_project, monkeypatch,
):
    # A model in the listing with no levels advertises no effort control.
    levels = SimpleNamespace(ids=["limited", "no-effort"], efforts={"limited": {"efforts": ["low", "high"]}})
    monkeypatch.setattr("cowork.factory.kind_of_work.cached_minds_models", lambda url, *, api_key: levels)
    project = factory_work_item_project
    with write_transaction(db_uri=factory_home.db_uri) as session:
        stored = session.get(Project, UUID(project))
        stored.code_default_model = "limited"
        stored.code_default_reasoning_effort = "xhigh"
        row = KindOfWorkRow(id="engine-override", owner_user_id="alex", project_id=project, work_kind="tests",
                            harness="codex_engine", model="limited", effort="xhigh", mode="manual", ultracode=False)
        session.add(row)

        def resolve(kind):
            return resolve_start_prefill(session=session, owner="alex", project_id=project, work_kind=kind, mode="manual",
                                         harness="codex_engine", supported_harnesses=("codex_engine",))

        assert resolve("tests").prefill.model == "gpt-sol-6-1"
        opening = resolve("general")
        assert (opening.prefill_source, opening.prefill.model, opening.prefill.effort) == ("project_default", "limited", None)
        row.effort = stored.code_default_reasoning_effort = "high"
        assert resolve("tests").prefill.model == "limited"
        assert resolve("general").prefill.effort == "high"
        stored.code_default_model = "no-effort"
        assert resolve("general").prefill.effort is None


def test_a_codex_tab_kind_row_opens_the_start_only_with_a_codex_effort(picks, factory_home, factory_work_item_project):
    project = factory_work_item_project
    with write_transaction(db_uri=factory_home.db_uri) as session:
        row = KindOfWorkRow(id="codex-tab-override", owner_user_id="alex", project_id=project, work_kind="tests",
                            harness="codex_tab", model="gpt-5.5", effort="minimal", mode="manual", ultracode=False)
        session.add(row)

        def resolve():
            return resolve_start_prefill(session=session, owner="alex", project_id=project, work_kind="tests",
                                         mode="manual", harness="codex_tab")

        # A row the harness can't start falls through to the harness's recommendation.
        unusable = resolve()
        assert (unusable.prefill_source, unusable.prefill.model, unusable.prefill.effort) == (
            "recommended", "gpt-6.1-sol", "medium",
        )
        row.effort = "ultra"
        opening = resolve()
        assert (opening.prefill_source, opening.prefill.model, opening.prefill.effort) == (
            "kind_of_work_table", "gpt-5.5", "ultra",
        )


RECOMMENDED = {
    "claude_code": {"launch_mode": "own_login", "model": "opus", "effort": "high"},
    "codex_engine": {"launch_mode": None, "model": "gpt-sol-6-1", "effort": "medium"},
    "codex_tab": {"launch_mode": None, "model": "gpt-6.1-sol", "effort": "medium"},
    "anton": {"launch_mode": None, "model": "claude-sonnet-5-5", "effort": "medium"},
}


def test_every_harness_has_a_recommended_model_and_effort():
    # The window tells a sidecar whose prefill ends on the recommendation by this marker.
    assert "recommended-harness-picks" in factory_api_markers()
    assert RECOMMENDED_PICKS.keys() == set(get_args(Harness))
    for harness, pick in RECOMMENDED_PICKS.items():
        assert pick.model_dump() == {"model": RECOMMENDED[harness]["model"], "effort": RECOMMENDED[harness]["effort"]}


@pytest.mark.parametrize("harness", get_args(StartHarness))
@pytest.mark.parametrize("kind", [None, "refactor"])
def test_a_start_with_nothing_above_it_opens_on_the_harness_recommendation(
    picks, factory_work_item_project, handoff_held, harness, kind,
):
    """With no kind of work, and with a kind whose row is gone, each harness opens on its recommended model and
    effort, in the mode the work item starts in."""
    assert picks.delete(REFACTOR, headers=WINDOW).status_code == 204
    params = {"project_id": factory_work_item_project, "harness": harness, **({"work_kind": kind} if kind else {})}
    reply = picks.get(FACTORY_START_PREFILL_PATH, headers=BEARER, params=params)
    assert reply.status_code == 200, reply.text
    assert reply.json() == {
        "prefill_source": "recommended",
        "prefill": {"harness": harness, **RECOMMENDED[harness], "ultracode": False, "mode": "manual"},
    }


def test_a_saved_default_and_a_project_default_each_win_over_the_recommendation(
    picks, factory_home, factory_work_item_project, handoff_held,
):
    project = factory_work_item_project
    assert picks.put(CLAUDE_PATH, headers=WINDOW, json=CLAUDE_LINE).status_code == 200
    saved = _opening(picks, None, project, "claude_code")
    assert saved == {"prefill_source": "user_default",
                     "prefill": {**CLAUDE_LINE, "harness": "claude_code", "launch_mode": "own_login", "mode": "manual"}}
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.get(Project, UUID(project)).code_default_model = "project-model"
    engine = _opening(picks, None, project, "codex_engine")
    assert (engine["prefill_source"], engine["prefill"]["model"], engine["prefill"]["effort"]) == (
        "project_default", "project-model", None,
    )
    # A kind's row wins over all of them.
    assert _opening(picks, "small_fix", project)["prefill_source"] == "kind_of_work_table"


def test_a_saved_default_the_harness_cannot_start_falls_to_the_recommendation(picks, factory_home, handoff_held):
    """Only a saved line with nothing picked keeps the harness's own defaults. A line whose picks can't start,
    such as an effort Claude Code doesn't take, is no choice of those, so the start opens on the recommendation."""
    with write_transaction(db_uri=factory_home.db_uri) as session:
        session.add(UserDefaultPickRow(owner_user_id="alex", harness="claude_code", model="claude-sonnet-5-5",
                                       effort="turbo", ultracode=False))
    opening = _opening(picks, None, harness="claude_code")
    assert (opening["prefill_source"], opening["prefill"]["model"], opening["prefill"]["effort"]) == (
        "recommended", "opus", "high",
    )


def test_an_engine_recommendation_its_catalog_model_does_not_take_opens_on_the_harness_defaults(
    picks, factory_work_item_project, monkeypatch,
):
    """MindsHub's catalog lists the recommended engine model without the recommended effort, so the start opens on
    the engine's own model and effort and never on a pick the engine refuses."""
    levels = SimpleNamespace(ids=["gpt-sol-6-1"], efforts={"gpt-sol-6-1": {"efforts": ["low", "high"]}})
    monkeypatch.setattr("cowork.factory.kind_of_work.cached_minds_models", lambda url, *, api_key: levels)
    opening = _opening(picks, None, factory_work_item_project, "codex_engine")
    assert opening == {
        "prefill_source": "harness_default",
        "prefill": {"harness": "codex_engine", "launch_mode": None, "model": None, "effort": None, "ultracode": False,
                    "mode": "manual"},
    }
    levels.efforts["gpt-sol-6-1"]["efforts"].append("medium")
    assert _opening(picks, None, factory_work_item_project, "codex_engine")["prefill_source"] == "recommended"


@pytest.mark.parametrize(("catalog_efforts", "menu_efforts", "source"), [
    # The engine launches on what MindsHub's catalog takes, whatever the window's menu lists.
    (["low", "high"], ["low", "medium", "high"], "harness_default"),
    (["low", "medium", "high"], ["low", "high"], "harness_default"),
    (["low", "medium", "high"], ["low", "medium", "high"], "recommended"),
])
def test_an_engine_recommendation_needs_its_effort_in_the_catalog_and_in_the_engines_menu(
    picks, factory_home, factory_work_item_project, monkeypatch, catalog_efforts, menu_efforts, source,
):
    levels = SimpleNamespace(ids=["gpt-sol-6-1"], efforts={"gpt-sol-6-1": {"efforts": catalog_efforts}})
    monkeypatch.setattr("cowork.factory.kind_of_work.cached_minds_models", lambda url, *, api_key: levels)
    record_model_menu(db_uri=factory_home.db_uri, owner="alex", menu=FactoryModelMenu(
        harness="codex_engine", models=[ModelMenuEntry(id="gpt-sol-6-1", efforts=menu_efforts)],
    ))
    opening = _opening(picks, None, factory_work_item_project, "codex_engine")
    expected = ("gpt-sol-6-1", "medium") if source == "recommended" else (None, None)
    assert (opening["prefill_source"], opening["prefill"]["model"], opening["prefill"]["effort"]) == (source, *expected)


@pytest.mark.parametrize("catalog", [[], ["claude-sonnet-5-5"], ["claude-opus-5-6"]])
def test_personal_starts_use_claudes_alias_regardless_of_the_catalog(picks, factory_home, catalog):
    record_model_menu(db_uri=factory_home.db_uri, owner="alex", menu=FactoryModelMenu(
        harness="claude_code", models=[ModelMenuEntry(id=model, efforts=[]) for model in catalog],
    ))
    for kind, source in [(None, "recommended"), ("feature", "kind_of_work_table")]:
        opening = _opening(picks, kind)
        assert (opening["prefill_source"], opening["prefill"]["model"], opening["prefill"]["effort"]) == (
            source, "opus", "high",
        )


@pytest.mark.parametrize("project_override", [False, True])
def test_effort_only_edits_follow_the_next_release_until_a_model_is_pinned(
    picks, factory_home, factory_work_item_project, handoff_held, project_override,
):
    def release(*, model):
        record_model_menu(db_uri=factory_home.db_uri, owner="alex", menu=FactoryModelMenu(
            harness="claude_code", models=[ModelMenuEntry(id=model, efforts=["high", "max"])],
        ))

    project = factory_work_item_project if project_override else None
    params = {"project_id": project} if project else {}
    path = FACTORY_KIND_OF_WORK_PATH + "/feature"
    row = {**CLAUDE_ROW, "launch_mode": "mindshub", "model": "opus", "mode": "manual"}
    initial = picks.put(path, json=row, headers=WINDOW)
    assert initial.status_code == 200, initial.text
    assert initial.json()["model"] == "opus"
    release(model="claude-sonnet-5-5")
    assert _opening(picks, "feature")["prefill"]["model"] == "opus"
    release(model="claude-opus-5-6")
    opening = _opening(picks, "feature", project)
    assert opening["model_alias"] == "opus"
    displayed = opening["prefill"]
    assert displayed == {**row, "model": "claude-opus-5-6"}
    saved = picks.put(path, params=params, json={**displayed, "effort": "max"}, headers=WINDOW)
    assert (saved.json()["model"], saved.json()["model_alias"]) == ("claude-opus-5-6", "opus")
    release(model="claude-opus-5-7")
    rows = picks.get(FACTORY_KIND_OF_WORK_PATH, params=params, headers=BEARER).json()
    feature = next(r for r in rows if r["work_kind"] == "feature" and r["project_id"] == project)
    assert (feature["model"], feature["effort"]) == ("claude-opus-5-7", "max")
    assert _opening(picks, "feature", project)["prefill"] == {**row, "model": "claude-opus-5-7", "effort": "max"}
    # A Settings edit made before the window has received the 5.7 row sends the alias it read with 5.6.
    stale = {**displayed, "model": saved.json()["model_alias"], "effort": "high"}
    refreshed = picks.put(path, params=params, json=stale, headers=WINDOW).json()
    assert (refreshed["model"], refreshed["model_alias"]) == ("claude-opus-5-7", "opus")
    personal = {**row, "model": "claude-opus-5-7", "launch_mode": "own_login"}
    assert picks.put(path, params=params, json=personal, headers=WINDOW).json()["model"] == "opus"
    # From this same sign-in, typing a full id is a pin even if MindsHub also offers it.
    assert picks.put(path, params=params, json=personal, headers=WINDOW).json()["model"] == personal["model"]
    pinned = {**row, "model": "claude-opus-5-5"}
    fixed = picks.put(path, params=params, json=pinned, headers=WINDOW).json()
    assert fixed["model"] == pinned["model"] and "model_alias" not in fixed
    # An explicit pin is still a pin if the catalog catches up with it during a later edit.
    release(model=pinned["model"])
    assert picks.put(path, params=params, json={**pinned, "effort": "max"}, headers=WINDOW).status_code == 200
    release(model="claude-opus-5-7")
    opening = _opening(picks, "feature", project)
    assert opening["prefill"]["model"] == pinned["model"]
    assert "model_alias" not in opening
    assert picks.post(path + "/reset", params=params, headers=WINDOW).json()["model"] == "opus"


@pytest.mark.parametrize(("menu_harness", "efforts", "source"), [
    ("claude_code", ["low", "medium"], "harness_default"),
    ("claude_code", [], "harness_default"),
    ("claude_code", ["low", "medium", "high"], "recommended"),
    # Another harness's menu says nothing about what Claude Code's model takes.
    ("codex_tab", ["low", "medium"], "recommended"),
])
def test_a_recommendation_the_model_menu_gives_no_such_effort_opens_on_the_harness_defaults(
    picks, factory_home, menu_harness, efforts, source,
):
    """The window's newest model menu lists the recommended Claude model. The start opens on the recommendation
    only when that menu offers the model the recommended effort."""
    record_model_menu(db_uri=factory_home.db_uri, owner="alex", menu=FactoryModelMenu(
        harness=menu_harness, models=[ModelMenuEntry(id="claude-opus-5-6", efforts=efforts)],
    ))
    with read_transaction(db_uri=factory_home.db_uri) as session:
        opening = resolve_start_prefill(session=session, owner="alex", project_id=None, work_kind=None, mode="manual",
                                        harness="claude_code", claude_launch_mode="mindshub")
    model = "claude-opus-5-6" if menu_harness == "claude_code" else "opus"
    expected = (model, "high") if source == "recommended" else (None, None)
    assert (opening.prefill_source, opening.prefill.model, opening.prefill.effort) == (source, *expected)


def _opening(client, kind, project=None, harness=None):
    params = {"work_kind": kind} if kind is not None else {}
    if project is not None:
        params["project_id"] = project
    if harness is not None:
        params["harness"] = harness
    result = client.get(FACTORY_START_PREFILL_PATH, headers=BEARER, params=params)
    assert result.status_code == 200, result.text
    return result.json()


def test_kind_edits_are_scoped_and_reset_reads_the_shipped_values(picks, factory_home, factory_work_item_project, handoff_held):
    alpha = factory_work_item_project
    with write_transaction(db_uri=factory_home.db_uri) as db:
        project = Project(name="beta", path=str(factory_home.home / "projects" / "beta"))
        db.add(project)
        beta = str(project.id)
    params = {"project_id": alpha}
    shipped = next(r for r in picks.get(FACTORY_KIND_OF_WORK_PATH, headers=BEARER).json() if r["work_kind"] == "refactor")
    user = picks.put(REFACTOR, headers=WINDOW, json=CLAUDE_ROW)
    assert user.status_code == 200, user.text
    assert user.json() == {**shipped, **CLAUDE_ROW}
    override = {**CLAUDE_ROW, "effort": "low"}
    scoped = picks.put(REFACTOR, params=params, headers=WINDOW, json=override)
    assert scoped.status_code == 200, scoped.text
    assert scoped.json()["project_id"] == alpha
    assert scoped.json()["id"] != shipped["id"]
    assert _opening(picks, "refactor", alpha)["prefill"]["effort"] == "low"
    beta_opening = _opening(picks, "refactor", beta)
    assert beta_opening["prefill"]["effort"] == "high"
    assert picks.delete(REFACTOR, headers=WINDOW, params=params).status_code == 204
    assert _opening(picks, "refactor", alpha)["prefill"]["effort"] == "high"
    assert _opening(picks, "refactor", beta) == beta_opening
    scoped_reset = picks.post(REFACTOR + "/reset", params=params, headers=WINDOW)
    assert scoped_reset.status_code == 200
    assert (scoped_reset.json()["project_id"], scoped_reset.json()["model"]) == (alpha, shipped["model"])
    assert picks.post(REFACTOR + "/reset", headers=WINDOW).json() == shipped
    assert picks.put(REFACTOR, params={"project_id": str(uuid4())}, headers=WINDOW, json=override).status_code == 404


def test_project_deletion_removes_only_its_kind_overrides(
    owner_client, factory_home, empty_factory_database, handoff_held, monkeypatch,
):
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    run_dev_setup()
    with write_transaction(db_uri=factory_home.db_uri) as db:
        projects = [Project(name=name, path=str(factory_home.home / "projects" / name)) for name in ("alpha", "beta")]
        db.add_all(projects)
        alpha, beta = (str(project.id) for project in projects)
    for owner in ("alex", "blair"):
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, owner)
        for project in (alpha, beta):
            stored = owner_client.put(REFACTOR, params={"project_id": project}, headers=WINDOW, json=CLAUDE_ROW)
            assert stored.status_code == 200, stored.text
    deleted = owner_client.delete(f"/api/v1/projects/{alpha}", headers=WINDOW)
    assert deleted.status_code == 204, deleted.text
    assert factory_home.rows(sql="SELECT owner_user_id, project_id FROM factory_kind_of_work_picks "
                                 "WHERE project_id IS NOT NULL ORDER BY owner_user_id") == [("alex", beta), ("blair", beta)]
    for owner in ("alex", "blair"):
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, owner)
        assert _opening(owner_client, "refactor", beta)["prefill"]["model"] == CLAUDE_ROW["model"]
        assert _opening(owner_client, "refactor")["prefill"]["model"] == "opus"


def test_personal_default_survives_restarts_and_applies_to_every_project(
    owner_client, factory_home, empty_factory_database, handoff_held,
):
    # Start with a fresh public and Factory database so this also exercises the real startup migrations.
    run_dev_setup()
    with write_transaction(db_uri=factory_home.db_uri) as db:
        projects = [Project(name=name, path=str(factory_home.home / "projects" / name)) for name in ("alpha", "beta")]
        db.add_all(projects)
        project_ids = [str(project.id) for project in projects]
    picks = owner_client
    assert picks.delete(REFACTOR, headers=WINDOW).status_code == 204
    assert picks.delete(REFACTOR, headers=WINDOW).status_code == 204
    assert _opening(picks, "refactor")["prefill_source"] == "recommended"
    line = {**CLAUDE_LINE, "harness": "claude_code"}
    reply = picks.put(CLAUDE_PATH, headers=WINDOW, json=CLAUDE_LINE)
    assert (reply.status_code, reply.json()) == (200, line)
    for _ in range(10):
        run_dev_setup()
    rows = picks.get(FACTORY_KIND_OF_WORK_PATH, headers=BEARER).json()
    assert len(rows) == 12 and all(r["work_kind"] != "refactor" for r in rows)
    assert picks.get(FACTORY_DEFAULT_PICKS_PATH, headers=BEARER).json() == [line]
    for project in project_ids:
        assert _opening(picks, "refactor", project) == {
            "prefill_source": "user_default", "prefill": {**line, "launch_mode": "own_login", "mode": "manual"},
        }
        assert _opening(picks, "small_fix", project)["prefill_source"] == "kind_of_work_table"
    # A saved line with nothing picked keeps the harness's own model and effort, over the recommendation.
    cleared = picks.put(CLAUDE_PATH, headers=WINDOW, json={"model": None, "effort": None})
    assert cleared.status_code == 200
    opening = _opening(picks, "refactor")
    assert (opening["prefill_source"], opening["prefill"]["model"], opening["prefill"]["effort"]) == ("harness_default", None, None)
    assert picks.delete(CLAUDE_PATH, headers=WINDOW).status_code == 204
    assert picks.get(FACTORY_DEFAULT_PICKS_PATH, headers=BEARER).json() == []
    opening = _opening(picks, "refactor")
    assert (opening["prefill_source"], opening["prefill"]["model"], opening["prefill"]["effort"]) == (
        "recommended", "opus", "high",
    )
    restored = picks.post(REFACTOR + "/reset", headers=WINDOW)
    assert restored.status_code == 200
    assert (restored.json()["model"], restored.json()["effort"], restored.json()["mode"]) == ("opus", "high", "manual")
    assert factory_home.rows(sql="SELECT count(*) FROM factory_events") == [(0,)]


def test_each_codex_path_reads_only_its_own_personal_line(
    picks, factory_home, factory_work_item_project, handoff_held,
):
    # ``gpt`` is a MindsHub id, and the user's own Codex has no model by that name.
    engine_line = {"model": "gpt", "effort": "high", "ultracode": False}
    assert picks.put(FACTORY_DEFAULT_PICKS_PATH + "/codex", headers=WINDOW, json=engine_line).status_code == 200
    assert _opening(picks, "general")["prefill_source"] == "kind_of_work_table"
    project = factory_work_item_project
    assert _opening(picks, "general", project, "codex_engine")["prefill_source"] == "user_default"
    own = _opening(picks, "general", project, "codex_tab")
    assert (own["prefill_source"], own["prefill"]["model"], own["prefill"]["effort"]) == ("recommended", "gpt-6.1-sol", "medium")
    tab_line = {"model": "gpt-5.5", "effort": "ultra", "ultracode": False}
    saved = picks.put(FACTORY_DEFAULT_PICKS_PATH + "/codex_tab", headers=WINDOW, json=tab_line)
    assert (saved.status_code, saved.json()) == (200, {**tab_line, "harness": "codex_tab"})
    assert picks.get(FACTORY_DEFAULT_PICKS_PATH, headers=BEARER).json() == [
        {**engine_line, "harness": "codex"}, {**tab_line, "harness": "codex_tab"},
    ]
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.get(Project, UUID(project)).code_default_model = "project-model"
    engine = _opening(picks, "general", project, "codex_engine")
    assert (engine["prefill_source"], engine["prefill"]["model"]) == ("project_default", "project-model")
    own_pick = {**tab_line, "harness": "codex_tab", "launch_mode": None, "mode": "manual"}
    assert _opening(picks, "general", project, "codex_tab") == {"prefill_source": "user_default", "prefill": own_pick}
    with read_transaction(db_uri=factory_home.db_uri) as db:
        def resolve(**selection):
            return resolve_start_prefill(session=db, owner="alex", project_id=None, work_kind="general", mode="manual",
                                         **selection)

        # A hand-off that kept the user's own Codex reads that line, and the engine's line stays the engine's.
        handoff = resolve(fallback_harness="codex_tab", supported_harnesses=("codex_tab", "codex_engine"))
        assert (handoff.prefill_source, handoff.prefill.model_dump()) == ("user_default", own_pick)
        handoff = resolve(fallback_harness="codex_engine", supported_harnesses=("codex_tab", "codex_engine"))
        assert (handoff.prefill.harness, handoff.prefill.model) == ("codex_engine", "gpt")
        # Without a hand-off harness, the engine's line comes first, as in Settings.
        first = resolve(supported_harnesses=("codex_tab", "codex_engine"))
        assert (first.prefill.harness, first.prefill.model) == ("codex_engine", "gpt")


def test_own_codex_lines_take_codex_efforts_and_no_ultracode(picks, handoff_held):
    tab = FACTORY_DEFAULT_PICKS_PATH + "/codex_tab"
    kind = {"harness": "codex_tab", "model": "gpt-5.5", "mode": "manual"}
    for path, body in [(tab, {"effort": "minimal"}), (tab, {"effort": "none"}), (tab, {"ultracode": True}),
                       (REFACTOR, {**kind, "effort": "minimal"})]:
        refused = picks.put(path, headers=WINDOW, json=body)
        assert refused.status_code == 422, refused.text
    assert picks.get(FACTORY_DEFAULT_PICKS_PATH, headers=BEARER).json() == []
    for effort in ("low", "max", "ultra", None):
        assert picks.put(tab, headers=WINDOW, json={"effort": effort}).status_code == 200
        assert picks.put(REFACTOR, headers=WINDOW, json={**kind, "effort": effort}).status_code == 200


@pytest.mark.parametrize("model", [None, "limited"])
def test_codex_settings_refuse_efforts_the_effective_model_cannot_use(picks, monkeypatch, handoff_held, model):
    catalog = SimpleNamespace(ids=["gpt", "limited"], efforts={
        "gpt": {"efforts": ["low", "high"]}, "limited": {"efforts": ["low"]},
    })
    monkeypatch.setattr("cowork.factory.kind_of_work.cached_minds_models", lambda url, *, api_key: catalog)
    assert picks.put(CLAUDE_PATH, headers=WINDOW, json=CLAUDE_LINE).status_code == 200
    line = {"model": model, "effort": "low"}
    codex = FACTORY_DEFAULT_PICKS_PATH + "/codex"
    kind = {**line, "harness": "codex_engine", "mode": "manual"}
    saved = picks.put(REFACTOR, headers=WINDOW, json=kind)
    assert saved.status_code == 200, saved.text
    personal = picks.put(codex, headers=WINDOW, json=line)
    assert personal.status_code == 200, personal.text
    for path, body in [(REFACTOR, kind), (codex, line)]:
        refused = picks.put(path, headers=WINDOW, json={**body, "effort": "xhigh"})
        assert refused.status_code == 422
    assert saved.json() in picks.get(FACTORY_KIND_OF_WORK_PATH, headers=BEARER).json()
    assert personal.json() in picks.get(FACTORY_DEFAULT_PICKS_PATH, headers=BEARER).json()
    assert _opening(picks, "refactor")["prefill_source"] == "kind_of_work_table"
    assert _opening(picks, "refactor")["prefill"]["effort"] == "low"
    assert _opening(picks, "general", harness="codex_engine")["prefill_source"] == "user_default"
    assert _opening(picks, "general", harness="codex_engine")["prefill"]["effort"] == "low"


@pytest.mark.parametrize("effort", ["max", "ultra"])
def test_codex_start_requires_catalog_support_for_max_and_ultra(picks, monkeypatch, handoff_held, effort):
    model = "gpt-sol-6-1"
    catalog = SimpleNamespace(ids=[model], efforts={model: {"efforts": ["high", effort]}})
    monkeypatch.setattr("cowork.factory.kind_of_work.cached_minds_models", lambda url, *, api_key: catalog)
    personal = {"model": model, "effort": effort}
    kind = {**personal, "harness": "codex_engine", "mode": "manual"}
    edits = [(REFACTOR, kind), (FACTORY_DEFAULT_PICKS_PATH + "/codex", personal)]

    for path, body in edits:
        saved = picks.put(path, headers=WINDOW, json=body)
        assert saved.status_code == 200, saved.text
        refused = picks.put(path, headers=WINDOW, json={**body, "effort": "turbo"})
        assert refused.status_code == 422, refused.text
    for work_kind, source in [("refactor", "kind_of_work_table"), ("general", "user_default")]:
        opening = _opening(picks, work_kind, harness="codex_engine")
        assert (opening["prefill_source"], opening["prefill"]["effort"]) == (source, effort)

    # A catalog that lists the model without the recommended Medium opens on the engine's own effort. With no
    # catalog, the lower levels stay usable, so the start opens on the recommendation.
    for catalog, opens_on in (
        (SimpleNamespace(ids=[model], efforts={model: {"efforts": ["high"]}}), ("harness_default", None)),
        (None, ("recommended", "medium")),
    ):
        for path, body in edits:
            refused = picks.put(path, headers=WINDOW, json=body)
            assert refused.status_code == 422, refused.text
        for work_kind in ("refactor", "general"):
            opening = _opening(picks, work_kind, harness="codex_engine")
            assert (opening["prefill_source"], opening["prefill"]["effort"]) == opens_on


def test_two_owners_get_independent_defaults_and_kind_edits(picks, monkeypatch, handoff_held):
    assert picks.put(CLAUDE_PATH, headers=WINDOW, json=CLAUDE_LINE).status_code == 200
    assert picks.put(REFACTOR, headers=WINDOW, json=CLAUDE_ROW).status_code == 200
    with monkeypatch.context() as other:
        other.setenv(FACTORY_OWNER_USER_ID_VAR, "blair")
        assert picks.get(FACTORY_DEFAULT_PICKS_PATH, headers=BEARER).json() == []
        # The first write can precede this account's next development startup.
        assert picks.delete(REFACTOR, headers=WINDOW).status_code == 204
        assert picks.delete(CLAUDE_PATH, headers=WINDOW).status_code == 204
        assert _opening(picks, "refactor")["prefill_source"] == "recommended"
    assert _opening(picks, "refactor")["prefill"]["model"] == CLAUDE_ROW["model"]
    assert picks.get(FACTORY_DEFAULT_PICKS_PATH, headers=BEARER).json() == [{**CLAUDE_LINE, "harness": "claude_code"}]


def test_invalid_kind_and_default_writes_preserve_stored_values(picks, handoff_held):
    saved = picks.put(REFACTOR, headers=WINDOW, json=CLAUDE_ROW).json()
    assert picks.put(CLAUDE_PATH, headers=WINDOW, json=CLAUDE_LINE).status_code == 200
    for path, body in [
        (FACTORY_KIND_OF_WORK_PATH + "/custom", CLAUDE_ROW),
        (REFACTOR, {**CLAUDE_ROW, "model": "-invalid"}),
        (REFACTOR, {**CLAUDE_ROW, "mode": "invalid"}),
        (REFACTOR, {**CLAUDE_ROW, "harness": "anton"}),
        (REFACTOR, {**CLAUDE_ROW, "harness": "anton", "launch_mode": None, "ultracode": True}),
        (CLAUDE_PATH, {**CLAUDE_LINE, "model": "-invalid"}),
        (FACTORY_DEFAULT_PICKS_PATH + "/anton", {**CLAUDE_LINE, "ultracode": True}),
        (CLAUDE_PATH + "?project_id=alpha", CLAUDE_LINE),
    ]:
        assert picks.put(path, headers=WINDOW, json=body).status_code == 422
    assert saved in picks.get(FACTORY_KIND_OF_WORK_PATH, headers=BEARER).json()
    assert picks.get(FACTORY_DEFAULT_PICKS_PATH, headers=BEARER).json() == [{**CLAUDE_LINE, "harness": "claude_code"}]


def test_all_pick_writes_require_the_signed_in_window(picks, handoff_held, monkeypatch):
    before = picks.get(FACTORY_KIND_OF_WORK_PATH, headers=BEARER).json()
    user_defaults = picks.put(CLAUDE_PATH, headers=WINDOW, json=CLAUDE_LINE).json()
    for method, path, data in [
        ("PUT", REFACTOR, CLAUDE_ROW), ("DELETE", REFACTOR, None), ("POST", REFACTOR + "/reset", None),
        ("PUT", CLAUDE_PATH, {**CLAUDE_LINE, "effort": "low"}), ("DELETE", CLAUDE_PATH, None),
    ]:
        refused = picks.request(method, path, json=data, headers=BEARER)
        assert (refused.status_code, refused.headers.get("X-Cowork-Reason")) == (403, "window_proof_required")
        assert picks.request(method, path, json=data, headers={**BEARER, app_secret.WINDOW_PROOF_HEADER: PROOF}).status_code == 401
        with monkeypatch.context() as standalone:
            standalone.setattr(app_secret, "_handoff", None)
            refused = picks.request(method, path, json=data, headers=WINDOW)
            assert (refused.status_code, refused.headers.get("X-Cowork-Reason")) == (403, "window_proof_required")
    assert picks.get(FACTORY_KIND_OF_WORK_PATH, headers=BEARER).json() == before
    assert picks.get(FACTORY_DEFAULT_PICKS_PATH, headers=BEARER).json() == [user_defaults]
