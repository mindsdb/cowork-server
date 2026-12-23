"""Replay saves, reads, opens and restarts over a few pages, with and without
outside edits, and count what the outside-change check keeps in each
direction: an outside version that nobody made, and an edit it lost."""

import random
from pathlib import Path
from typing import Literal

import pytest
from pydantic import BaseModel

from cowork.factory import start, write_path
from cowork.factory.library import get_page, list_pages, write_page
from cowork.factory.lineage import run_factory_migrations

OWNER = "owner"
PROJECT = "alpha"
PLAN_FILE = Path(__file__).with_name("library_outside_replay.json")

Action = Literal["save", "read", "open", "restart"]


class ReplayPlan(BaseModel):
    seed: int
    pages: int
    quiet_cycles: int
    edit_cycles: int
    outside_edits: int
    actions: list[Action]


class ReplayCount(BaseModel):
    cycles: int
    outside_edits: int
    kept_edits: int
    outside_versions: int
    saves_told_of_the_edit: int
    saves_after_an_edit: int


@pytest.fixture
def plan() -> ReplayPlan:
    return ReplayPlan.model_validate_json(PLAN_FILE.read_text())


def _page_file(home, page_id) -> Path:
    """The page's file, from its row alone: a read would run the check under test."""
    (path,), = home.rows(sql="SELECT path FROM library_pages WHERE page_id = ?", parameters=(page_id,))
    return home.home / "library" / PROJECT / path


def _replay(*, home, plan: ReplayPlan, cycles: int, edits: int, rng: random.Random, pages: list[str],
            known: dict[str, int]) -> ReplayCount:
    """Run ``cycles`` cycles. Before ``edits`` of them, chosen at random, an
    outside edit lands on the cycle's page, and that cycle's action is the
    next open, read, save or start to see the page."""
    store = {
        "db_uri": home.db_uri, "owner_user_id": OWNER, "project_id": PROJECT, "session_id": "writer",
        "flow_agent": "start_work", "harness": "claude_code", "work_item_id": "wi_12", "kind": "findings",
    }
    edit_cycles = set(rng.sample(range(cycles), edits))
    edit_bodies: list[bytes] = []
    saves_after_an_edit = saves_told = 0
    for cycle in range(cycles):
        index = rng.randrange(len(pages))
        page_id = pages[index]
        edited = cycle in edit_cycles
        if edited:
            body = f"outside edit {len(edit_bodies) + 1} on page {index}, cycle {cycle}\n".encode()
            edit_bodies.append(body)
            _page_file(home, page_id).write_bytes(body)
        action = rng.choice(plan.actions)
        if action == "save":
            # The writer saves from the version it last saw, as an agent that didn't read first does.
            result = write_page(**store, title=f"Page {index}", markdown=f"page {index}, cycle {cycle}\n",
                                page_id=page_id, base_version=known[page_id])
            if edited:
                saves_after_an_edit += 1
                saves_told += result.concurrent_with == result.version - 1
            known[page_id] = result.version
        elif action == "read":
            known[page_id] = get_page(db_uri=home.db_uri, owner_user_id=OWNER, page_id=page_id).version
        elif action == "open":
            list_pages(db_uri=home.db_uri, owner_user_id=OWNER, project_id=PROJECT)
            get_page(db_uri=home.db_uri, owner_user_id=OWNER, page_id=page_id)
        elif home.database is None:
            # The start's steps belong to the desktop and do nothing on PostgreSQL. There a restart becomes a read of
            # the page, which runs the outside check on it, and the writer's last-seen version stays unchanged, as
            # it does after a restart.
            get_page(db_uri=home.db_uri, owner_user_id=OWNER, page_id=page_id)
        else:
            write_path.dispose_engines()
            start.after_public_migrations(db_uri=home.db_uri)
    # The ->> operator reads one key of the actor as text on both SQLite and PostgreSQL.
    outside = home.rows(sql="""
        SELECT b.body FROM page_versions v JOIN page_blobs b ON b.sha256 = v.sha256
         WHERE v.actor ->> 'kind' = 'external'
        """)
    kept = sum(1 for body in edit_bodies if (body,) in outside)
    return ReplayCount(
        cycles=cycles, outside_edits=edits, kept_edits=kept, outside_versions=len(outside),
        saves_told_of_the_edit=saves_told, saves_after_an_edit=saves_after_an_edit,
    )


def test_outside_check_keeps_every_outside_edit_once_and_invents_none(factory_home, plan):
    run_factory_migrations(db_uri=factory_home.db_uri)
    rng = random.Random(plan.seed)
    known: dict[str, int] = {}
    pages = []
    for index in range(plan.pages):
        created = write_page(
            db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=PROJECT, session_id="writer",
            flow_agent="start_work", harness="claude_code", work_item_id="wi_12", kind="findings",
            title=f"Page {index}", markdown=f"page {index}\n",
        )
        pages.append(created.page_id)
        known[created.page_id] = created.version

    quiet = _replay(home=factory_home, plan=plan, cycles=plan.quiet_cycles, edits=0, rng=rng, pages=pages, known=known)
    print(f"quiet: {quiet.model_dump_json()}")
    assert quiet.outside_versions == 0, quiet

    edits = _replay(home=factory_home, plan=plan, cycles=plan.edit_cycles, edits=plan.outside_edits, rng=rng,
                    pages=pages, known=known)
    print(f"edits: {edits.model_dump_json()}")
    assert edits.kept_edits == plan.outside_edits, edits
    assert edits.outside_versions == plan.outside_edits, edits
    assert edits.saves_told_of_the_edit == edits.saves_after_an_edit, edits
