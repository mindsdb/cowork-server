"""A work item's mode, both ways: what each agent of a work item starts in, at one commit's code.

``capture`` runs five groups of cells through the code of the commit whose ``cowork`` package it imports, and
test_work_item_mode_both_ways.py holds the head's run to the base's, which it reads from a fixture this module
wrote in an export of the base commit (git archive, with this module and its test copied in).

- ``first_start``: one Start box click in a project with no earlier work item, through the HTTP route, for each
  kind (Small fix and General ship in Manual, Docs in Auto), each Mode pill (none, Manual, Auto) and each value of
  the window's Ask in the Inbox, read back through the launch's go check.
- ``project_run``: eight clicks in a row across two projects, as a person starts work through a day, read back
  the same way. A later click's mode can depend on an earlier click's pick.
- ``later_go``: the go a hand-off, a Start or Cowork's Auto records for a later agent
  (``FactoryStartPick.go_pick``), for each work item mode, harness, value of Ask in the Inbox and flow agent, and
  for Claude Code each model (a current one, ``claude-haiku-4-5`` and none) and each launch mode (own sign-in and
  MindsHub). The project's coordinator runs on no work item: a commit whose ``go_pick`` takes no mode gets None,
  as its click recorder passes, and an older one gets ``manual``, as its own passes.
- ``plan_go``: the mode Approve plan sets (``go_mode`` and ``plan_decision``) for a tab seeded with each start
  mode, each flow agent that plans, and the person's approval or Auto's.
- ``plan_chain``: a go for Build or Start work, from each work item mode, value of Ask in the Inbox, model and
  mode of the person's own Claude Code settings (or settings that turn auto mode off), then the person's approval of its plan, with the work item still
  in its mode or switched before the approval. The tab, the go and the work item are the stored rows the hook
  route reads, so the cell's outcome is the approval's mode and whether it adds the writer's worktree rules.

Each cell's outcome is the go's ``mode``, ``permission_mode`` and ``ask_first``, or the approval's ``set_mode``
(and for ``plan_chain`` ``adds_rules``).
"""

import inspect
from datetime import UTC, datetime
from pathlib import Path
from typing import get_args
from uuid import uuid4

import cowork
from sqlalchemy import create_engine
from sqlmodel import Session

from cowork.db import session as db_session
from cowork.factory.ask_answers import PlanAnswer
from cowork.factory.claude_hook_decisions import plan_decision
from cowork.factory.claude_permission_asks import approval_edit_rules, go_mode
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH
from cowork.factory.first_start import FactoryStartPick
from cowork.factory.models import FACTORY_METADATA, AskRow, FactoryHostedTab
from cowork.factory.work_item_contracts import WorkItemCreate, WorkItemPatch
from cowork.factory.work_items import create_work_item, patch_work_item
from cowork.factory.worktree_edit_rules import NO_EDIT_RULES
from cowork.factory.write_path import write_transaction
from cowork.models.project import Project
from tests.factory.test_launch_go import OWNER, check
from tests.factory.test_start_box import START

PICK = {"model": "claude-opus-5-5", "effort": "high", "ultracode": False}
PLAN = {"plan": "# Plan\n\n1. Split the parser.", "planFilePath": "/plans/plan.md"}
KINDS = ("small_fix", "general", "docs")
PILLS = (None, "manual", "auto")
WRITERS_AND_READERS = ("start_work", "build", "review", "debug", "answer", "pr_review")
STARTS = (None, "default", "acceptEdits", "auto", "plan")
#: A current model, one whose generation Claude Code runs no auto mode for, and Claude Code's own model.
MODELS = ("claude-opus-5-5", "claude-haiku-4-5", None)
#: The person's own Claude Code settings: the mode they start an agent in when the go passes no flag, or
#: ``auto_off``, a file that sets ``disableAutoMode``, which starts the agent in ``default`` whatever the flag.
OWN_MODES = ("default", "acceptEdits", "auto", "auto_off")

#: The run of clicks: (project, kind, the Mode pill's pick or None, the window's Ask in the Inbox).
PROJECT_RUN = (
    ("alpha", "small_fix", "auto", True),
    ("alpha", "general", None, True),
    ("alpha", "docs", None, True),
    ("alpha", "small_fix", None, False),
    ("beta", "small_fix", None, True),
    ("alpha", "docs", "manual", True),
    ("alpha", "docs", None, True),
    ("alpha", "general", None, False),
)


def _project(home, *, name: str) -> str:
    engine = db_session.get_engine(home.db_uri)
    with Session(engine) as session:
        project = Project(name=name, path=str(home.home / "projects" / name))
        session.add(project)
        session.commit()
        return str(project.id)


async def _click(client, *, project_id: str, kind: str, pill: str | None, ask_first: bool) -> dict:
    """One Start box click, read back through the launch's go check."""
    request = {
        "request_id": str(uuid4()), "project_id": project_id, "work_kind": kind, "text": "Fix the flaky login test",
        "pick": {**PICK, "ask_first": True} if ask_first else PICK, "memory_level": None,
        **({"mode": pill} if pill is not None else {}),
    }
    posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
    assert posted.status_code == 201, posted.text
    launch = await check(client, session_id=str(uuid4()), ask_id=posted.json()["proposal_ask_id"])
    assert launch.status_code == 200, launch.text
    go = launch.json()
    return {"mode": go["mode"], "permission_mode": go["permission_mode"], "ask_first": go.get("ask_first", False)}


async def _first_starts(client, home) -> list[dict]:
    cells = []
    for kind in KINDS:
        for pill in PILLS:
            for ask_first in (False, True):
                project_id = _project(home, name=f"first-{len(cells)}")
                outcome = await _click(client, project_id=project_id, kind=kind, pill=pill, ask_first=ask_first)
                cells.append({"group": "first_start", "id": f"{kind}/{pill or 'no_pick'}/ask_first={ask_first}",
                              **outcome})
    return cells


async def _project_run(client, home) -> list[dict]:
    projects = {name: _project(home, name=name) for name in ("alpha", "beta")}
    cells = []
    for at, (project, kind, pill, ask_first) in enumerate(PROJECT_RUN, start=1):
        outcome = await _click(client, project_id=projects[project], kind=kind, pill=pill, ask_first=ask_first)
        cells.append({"group": "project_run", "id": f"{at}:{project}/{kind}/{pill or 'no_pick'}/ask_first={ask_first}",
                      **outcome})
    return cells


def _claude_pick(*, model: str | None, ask_first: bool, launch_mode: str = "own_login") -> FactoryStartPick:
    return FactoryStartPick(model=model, effort=None, ultracode=False, ask_first=ask_first, launch_mode=launch_mode)


def _codex_pick(harness: str, ask_first: bool) -> FactoryStartPick:
    return FactoryStartPick(harness=harness, model=None, effort=None, ultracode=False, ask_first=ask_first)


def _go(pick: FactoryStartPick, *, flow_agent: str, mode: str | None) -> dict:
    go = pick.go_pick(flow_agent=flow_agent, mode=mode)
    return {"mode": go.mode, "permission_mode": go.permission_mode, "ask_first": go.ask_first}


def _coordinator_mode() -> str | None:
    """The mode the commit's click recorder passes for an agent on no work item: None where its ``go_pick`` takes
    None, and ``manual`` before that."""
    annotation = inspect.signature(FactoryStartPick.go_pick).parameters["mode"].annotation
    return None if type(None) in get_args(annotation) else "manual"


def _later_gos() -> list[dict]:
    cells = []
    for mode in ("manual", "auto"):
        for ask_first in (False, True):
            for flow_agent in WRITERS_AND_READERS:
                for model in MODELS:
                    for launch_mode in ("own_login", "mindshub"):
                        pick = _claude_pick(model=model, ask_first=ask_first, launch_mode=launch_mode)
                        cells.append({"group": "later_go",
                                      "id": f"{mode}/claude_code/{model or 'no_model'}/{launch_mode}/ask_first={ask_first}/{flow_agent}",
                                      **_go(pick, flow_agent=flow_agent, mode=mode)})
                for harness in ("codex_tab", "codex_engine"):
                    cell = {"group": "later_go", "id": f"{mode}/{harness}/ask_first={ask_first}/{flow_agent}"}
                    try:
                        cells.append({**cell, **_go(_codex_pick(harness, ask_first), flow_agent=flow_agent, mode=mode)})
                    except ValueError as error:
                        cells.append({**cell, "refused": type(error).__name__})
    for ask_first in (False, True):
        cells.append({"group": "later_go", "id": f"coordinator/claude_code/ask_first={ask_first}",
                      **_go(_claude_pick(model=PICK["model"], ask_first=ask_first), flow_agent="coordinator",
                            mode=_coordinator_mode())})
    return cells


def _plan_gos() -> list[dict]:
    engine = create_engine("sqlite://")
    FACTORY_METADATA.create_all(engine)
    cells = []
    with Session(engine) as db:
        for start in STARTS:
            for flow_agent in WRITERS_AND_READERS:
                tab = f"tab-{start}-{flow_agent}"
                db.add(FactoryHostedTab(
                    tab_id=tab, user_id="owner", project_id="project", harness="claude_code", name=flow_agent,
                    flow_agent=flow_agent, cwd="/project", extra_dirs=[], launch_mode="own_login", ultracode=False,
                    state="running", tab_open=True, opened_at=datetime.now(UTC), permission_pick=start,
                    start_permission_mode=start,
                ))
                db.flush()
                mode = go_mode(db=db, session_id=tab, flow_agent=flow_agent)
                for by_auto in (False, True):
                    answer = PlanAnswer(decision="plan_accepted", by_auto=by_auto)
                    body = plan_decision(tool_input=PLAN, answer=answer, go_mode=mode, edit_rules=NO_EDIT_RULES).body()
                    (set_mode,) = [update for update in body["hookSpecificOutput"]["decision"]["updatedPermissions"]
                                   if update["type"] == "setMode"]
                    cells.append({"group": "plan_go", "id": f"{start or 'none'}/{flow_agent}/by={'auto' if by_auto else 'user'}",
                                  "set_mode": set_mode["mode"]})
    return cells


def _go_row(*, project_id: str, tab: str, go: dict) -> AskRow:
    """A next-agent ask whose recorded go launched ``tab``. Each other column the commit's table needs a value for
    is a JSON list, which starts empty."""
    given = {
        "ask_id": str(uuid4()), "user_id": OWNER, "project_id": project_id, "source": "launch", "kind": "next_agent",
        "summary": "Start", "secret": False, "messages_unchecked": False, "state": "answered",
        "opened_at": datetime.now(UTC), "launch_session_id": tab, "go_pick": go,
    }
    required = {column.name for column in AskRow.__table__.columns
                if not column.nullable and column.default is None and column.server_default is None}
    return AskRow(**given, **{name: [] for name in required - set(given)})


def _plan_chain(home, project_id: str) -> list[dict]:
    """The go, then the person's approval of the agent's plan, over the rows the hook route reads."""
    cells = []
    for item_mode in ("manual", "auto"):
        for switched in (False, True):
            for ask_first in (False, True):
                for own in OWN_MODES:
                    for model in MODELS[:2]:
                        for flow_agent in ("build", "start_work"):
                            go = FactoryStartPick(model=model, effort=None, ultracode=False, ask_first=ask_first).go_pick(
                                flow_agent=flow_agent, mode=item_mode)
                            item = create_work_item(db_uri=home.db_uri, owner_user_id=OWNER, project_id=project_id,
                                                    item=WorkItemCreate(title="Fix the flaky login test"))
                            now = item_mode if not switched else ("manual" if item_mode == "auto" else "auto")
                            patch_work_item(db_uri=home.db_uri, owner_user_id=OWNER, work_item_id=item.id,
                                            patch=WorkItemPatch(mode=now))
                            tab = str(uuid4())
                            with write_transaction(db_uri=home.db_uri) as db:
                                db.add(FactoryHostedTab(
                                    tab_id=tab, user_id=OWNER, project_id=project_id, harness="claude_code",
                                    name=flow_agent, flow_agent=flow_agent, work_item_id=item.id, cwd=str(home.home),
                                    worktree=str(home.home), extra_dirs=[], launch_mode="own_login", ultracode=False,
                                    state="running", tab_open=True, opened_at=datetime.now(UTC),
                                    # The flag the go passed, else the person's own mode, as the first hook reports it.
                                    permission_pick=go.permission_mode,
                                    start_permission_mode="default" if own == "auto_off" else go.permission_mode or own,
                                ))
                                db.add(_go_row(project_id=project_id, tab=tab, go=go.model_dump(mode="json")))
                                db.flush()
                                mode = go_mode(db=db, session_id=tab, flow_agent=flow_agent)
                                rules = approval_edit_rules(db=db, session_id=tab, flow_agent=flow_agent)
                            body = plan_decision(tool_input=PLAN, answer=PlanAnswer(decision="plan_accepted"),
                                                 go_mode=mode, edit_rules=rules).body()
                            updates = body["hookSpecificOutput"]["decision"]["updatedPermissions"]
                            (set_mode,) = [update["mode"] for update in updates if update["type"] == "setMode"]
                            cells.append({
                                "group": "plan_chain",
                                "id": (f"{item_mode}/{'switched' if switched else 'kept'}/ask_first={ask_first}/"
                                       f"own={own}/{model}/{flow_agent}"),
                                "set_mode": set_mode, "adds_rules": any(update["type"] == "addRules" for update in updates),
                            })
    return cells


async def capture(*, client, home, commit: str) -> dict:
    """Every cell's outcome at the code this process imports, under ``commit``'s name. ``tree`` names the folder
    that holds the ``cowork`` package, so a run can show it read the export it names."""
    async with client:
        cells = [*await _first_starts(client, home), *await _project_run(client, home)]
    chain = _plan_chain(home, _project(home, name="chain"))
    tree = Path(cowork.__path__[0]).parent.name
    return {"commit": commit, "tree": tree, "cells": [*cells, *_later_gos(), *_plan_gos(), *chain]}
