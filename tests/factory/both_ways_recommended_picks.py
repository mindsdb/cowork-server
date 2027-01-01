"""Both ways for the picks a start opens on: the prefill route for each harness under each source of a pick, and the
card a coordinator's proposal opens.

The module imports only what the base commit 8f2262eae had. It ran in an export of that commit to capture
fixtures/recommended_picks_both_ways_8f2262eae.json, and test_recommended_picks_both_ways.py runs it at the head and
compares. To capture the base again, export the commit with `git archive`, copy this module into its tests/factory,
and run it there as a test file, without xdist, with RECOMMENDED_PICKS_CAPTURE naming the fixture's path and
RECOMMENDED_PICKS_COMMIT the full commit.

Must change: an opening that no kind's row, Code Project default or saved default pick fills, which the base left
on the harness's own model and effort, and a coordinator's proposal, whose card read none of them.
Must stay: every opening one of those fills, a saved line with nothing picked, and a recommendation the harness's
model menu or MindsHub's catalog can't take.
"""

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from uuid import UUID

import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.kind_of_work import _DEFAULT_FAMILY, seed_kind_of_work
from cowork.factory.kind_pick_contract import FACTORY_START_PREFILL_PATH
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.model_menu import FactoryModelMenu, ModelMenuEntry, record_model_menu
from cowork.factory.models import UserDefaultPickRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.start_box import AgentProposal, propose_agent
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import write_transaction
from cowork.models.project import Project
from cowork.server import create_app
from tests._launch_handoff import TOKEN

OWNER = "alex"
HARNESSES = ("claude_code", "codex_engine", "codex_tab", "anton")
#: The pick each harness's saved default line holds in the ``saved`` cases: a model and an effort it takes.
SAVED = {
    "claude_code": ("claude-sonnet-5-5", "low"),
    "codex_engine": ("gpt-sol-6-1", "high"),
    "codex_tab": ("gpt-6.1-sol", "high"),
    "anton": ("claude-sonnet-5-5", "low"),
}
LEVELS = ["low", "medium", "high"]

#: What fills the pick, or fails to. ``kind_*`` asks with a shipped kind of work, whose row is Claude Code's
#: (``feature``), the Codex engine's (``tests``) or Anton's (``general``), so each harness meets its own row once and
#: two rows that are another harness's.
Source = Literal[
    "none", "no_project", "kind_feature", "kind_tests", "kind_general", "project_default", "saved", "saved_effort_only",
    "saved_blank", "saved_unstartable", "menu_lacks_model", "menu_lacks_effort", "menu_of_another_harness",
    "catalog_lacks_effort",
]
SOURCES: tuple[Source, ...] = (
    "none", "no_project", "kind_feature", "kind_tests", "kind_general", "project_default", "saved", "saved_effort_only",
    "saved_blank", "saved_unstartable", "menu_lacks_model", "menu_lacks_effort", "menu_of_another_harness",
    "catalog_lacks_effort",
)
#: The sources a coordinator's proposal is read under. Its card is Claude Code's and follows no kind's row.
PROPOSAL_SOURCES: tuple[Source, ...] = ("none", "saved", "saved_blank", "saved_unstartable", "menu_lacks_model")

#: Every case, by name: each harness the route is asked for, and the route's own choice of harness, under each
#: source, then the proposal's card.
CASES: dict[str, tuple[str, str | None, Source]] = {
    **{f"prefill:{harness or 'any'}:{source}": ("prefill", harness, source)
       for harness in (*HARNESSES, None) for source in SOURCES},
    **{f"proposal:{source}": ("proposal", "claude_code", source) for source in PROPOSAL_SOURCES},
}


class Opening(BaseModel):
    """The pick one case opened on. ``source`` is the route's ``prefill_source``, and None on a proposal's card,
    which names none."""

    source: str | None
    harness: str
    launch_mode: str | None
    model: str | None
    effort: str | None
    ultracode: bool


class Openings(BaseModel):
    commit: str
    openings: dict[str, Opening]


@pytest.fixture
def both_ways_picks(factory_home, factory_work_item_project, monkeypatch):
    """A signed-in server over a migrated store that holds the shipped kind-of-work rows and one project."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    seed_kind_of_work(db_uri=factory_home.db_uri, owner=OWNER)
    client = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    try:
        yield client
    finally:
        client.close()


def _save_line(db_uri: str, harness: str, model: str | None, effort: str | None) -> None:
    with write_transaction(db_uri=db_uri) as session:
        session.add(UserDefaultPickRow(owner_user_id=OWNER, harness=_DEFAULT_FAMILY[harness], model=model,
                                       effort=effort, ultracode=False))


def _arrange(*, source: Source, harness: str, db_uri: str, project: str, monkeypatch) -> None:
    """Put the store, the window's model menu or MindsHub's catalog in the state ``source`` names, for ``harness``."""
    model, effort = SAVED[harness]
    if source == "project_default":
        with write_transaction(db_uri=db_uri) as session:
            stored = session.get(Project, UUID(project))
            stored.code_default_model = "project-model"
            stored.code_default_reasoning_effort = "high"
    elif source == "saved":
        _save_line(db_uri, harness, model, effort)
    elif source == "saved_effort_only":
        _save_line(db_uri, harness, None, effort)
    elif source == "saved_blank":
        _save_line(db_uri, harness, None, None)
    elif source == "saved_unstartable":
        # No harness takes this effort, so the line fills nothing.
        _save_line(db_uri, harness, model, "turbo")
    elif source == "menu_lacks_model":
        # The harness's own menu, with a model no recommendation names.
        record_model_menu(db_uri=db_uri, owner=OWNER, menu=FactoryModelMenu(
            harness=harness, models=[ModelMenuEntry(id="some-later-model", efforts=LEVELS)]))
    elif source == "menu_lacks_effort":
        # The harness's own menu lists every model a recommendation names, each without Medium and High.
        record_model_menu(db_uri=db_uri, owner=OWNER, menu=FactoryModelMenu(harness=harness, models=[
            ModelMenuEntry(id=name, efforts=["low"])
            for name in ("claude-opus-5-5", "claude-sonnet-5-5", "gpt-sol-6-1", "gpt-6.1-sol")]))
    elif source == "menu_of_another_harness":
        other = "codex_tab" if harness == "claude_code" else "claude_code"
        record_model_menu(db_uri=db_uri, owner=OWNER, menu=FactoryModelMenu(
            harness=other, models=[ModelMenuEntry(id="some-later-model", efforts=["low"])]))
    elif source == "catalog_lacks_effort":
        # MindsHub's catalog lists the engine's model without Medium, which only an engine start reads.
        levels = SimpleNamespace(ids=["gpt-sol-6-1"], efforts={"gpt-sol-6-1": {"efforts": ["low", "high"]}})
        monkeypatch.setattr("cowork.factory.kind_of_work.cached_minds_models", lambda url, *, api_key: levels)


def run_case(case: str, *, client: TestClient, db_uri: str, project: str, monkeypatch) -> Opening:
    surface, harness, source = CASES[case]
    # The route's own choice of harness has no line of its own to arrange, so Claude Code's stands in.
    _arrange(source=source, harness=harness or "claude_code", db_uri=db_uri, project=project, monkeypatch=monkeypatch)
    if surface == "proposal":
        item = create_work_item(db_uri=db_uri, owner_user_id=OWNER, project_id=project,
                                item=WorkItemCreate(title="Fix the export", work_kind="small_fix"))
        propose_agent(
            db_uri=db_uri, owner=OWNER, project_id=project, proposed_by_session_id="coord",
            proposed_by_name="coord-name",
            proposal=AgentProposal(flow_agent="start_work", work_item_id=item.id, start_line="Work on it."),
        )
        (card,) = read_factory_state(db_uri=db_uri).open_asks
        shown = card.proposal
        return Opening(source=None, harness=shown.harness, launch_mode=shown.launch_mode, model=shown.model,
                       effort=shown.effort, ultracode=shown.ultracode)
    params = {} if source == "no_project" else {"project_id": project}
    if harness is not None:
        params["harness"] = harness
    if source.startswith("kind_"):
        params["work_kind"] = source.removeprefix("kind_")
    reply = client.get(FACTORY_START_PREFILL_PATH, headers={"Authorization": f"Bearer {TOKEN}"}, params=params)
    assert reply.status_code == 200, reply.text
    prefill = reply.json()["prefill"]
    return Opening(source=reply.json()["prefill_source"], harness=prefill["harness"],
                   launch_mode=prefill["launch_mode"], model=prefill["model"], effort=prefill["effort"],
                   ultracode=prefill["ultracode"])


CAPTURE_PATH_VAR = "RECOMMENDED_PICKS_CAPTURE"
CAPTURE_COMMIT_VAR = "RECOMMENDED_PICKS_COMMIT"
_captured: dict[str, Opening] = {}


@pytest.fixture(scope="module")
def _capture_file():
    """Write the fixture once every case ran, and nothing when one failed or was left out."""
    yield
    if len(_captured) == len(CASES):
        openings = Openings(commit=os.environ[CAPTURE_COMMIT_VAR], openings=_captured)
        Path(os.environ[CAPTURE_PATH_VAR]).write_text(openings.model_dump_json(indent=1) + "\n", encoding="utf-8")


@pytest.mark.skipif(CAPTURE_PATH_VAR not in os.environ, reason=f"captures the fixture only with {CAPTURE_PATH_VAR} set")
@pytest.mark.parametrize("case", list(CASES))
def test_capture_openings(both_ways_picks, factory_home, factory_work_item_project, monkeypatch, _capture_file, case):
    _captured[case] = run_case(case, client=both_ways_picks, db_uri=factory_home.db_uri,
                               project=factory_work_item_project, monkeypatch=monkeypatch)
