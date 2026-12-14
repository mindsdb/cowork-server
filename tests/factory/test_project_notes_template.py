"""The project's README, Context, State and Log pages: the coordinator's go makes the ones its project lacks, in the
go's own write and by the user, and a coordinator's relaunch makes them for a project whose coordinator started
before Cowork made them. No go or relaunch makes a second set."""

from typing import NamedTuple
from uuid import UUID, uuid4

import httpx
import pytest

from cowork import app_secret
from cowork import capability_tokens as caps
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.session import get_engine
from cowork.factory import launches
from cowork.factory.contract import (
    FACTORY_COORDINATOR_PATH, FACTORY_WORK_ITEMS_PATH, HOSTED_TAB_PATH, LAUNCH_FAILED_PATH, SESSION_END_PATH,
)
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.launches import TeamSourcesUnreadable
from cowork.factory.lineage import run_factory_migrations
from cowork.server import create_app
from tests.factory.test_hosted_tab_relaunch import Agent, exited, relaunch, seq_headers
from tests.factory.test_launch_go import DESKTOP, HANDOFF, OWNER, check
from tests.factory.test_start_box import PICK, START

#: Each page's title and first body in the project "alpha", as Cowork writes them.
TEMPLATE = {
    "context": ("Context", "## Rules\n\n## People\n\n## Repositories\n\n## Initiatives\n"),
    "log": ("Log", "# Log\n"),
    "readme": ("README", "# alpha\n\nWhat this project is.\n"),
    "state": ("State", "## Open work items\n\n## Waiting on\n\n## Decisions\n"),
}


@pytest.fixture
def api(factory_home, factory_work_item_project, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    monkeypatch.setattr(app_secret, "_handoff", HANDOFF)
    monkeypatch.setattr(caps, "_records", {})
    monkeypatch.setattr(caps, "_hosted_launches", {})
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769")


class Go(NamedTuple):
    ask_id: str
    session_id: str
    answer: httpx.Response


async def start_and_go(client: httpx.AsyncClient, *, project_id: str) -> Go:
    """The coordinator panel's Start, then desktop main's go check on its proposal."""
    posted = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json={
        "request_id": str(uuid4()), "project_id": project_id, "pick": PICK, "memory_level": None,
    })
    assert posted.status_code == 201, posted.text
    ask_id = posted.json()["proposal_ask_id"]
    session_id = str(uuid4())
    return Go(ask_id=ask_id, session_id=session_id, answer=await check(client, session_id=session_id, ask_id=ask_id))


async def registered(client: httpx.AsyncClient, *, session_id: str, seq: int) -> Agent:
    """Desktop main's record of the coordinator's spawned process on launch ``seq``."""
    agent = Agent(session_id=session_id, launch_seq=seq, conversation=str(uuid4()))
    put = await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=seq), json={
        "harness_session_id": agent.conversation, "pid": 4242, "cwd": "/work/coord", "worktree": None,
        "extra_dirs": [], "resume_effort": None, "permission_pick": None, "cowork_tools": "flags",
    })
    assert put.status_code == 204, put.text
    return agent


def project_pages(factory_home, *, project_id: str) -> dict[str, tuple]:
    """Each of the project's pages by kind: its id, title, head, pending marker, writer and work item."""
    rows = factory_home.rows(sql="""
        SELECT kind, page_id, title, head_version, pending_version, writer_session_id, writer_flow_agent, work_item_id
        FROM library_pages WHERE project_id = ? ORDER BY kind
        """, parameters=(project_id,))
    return {kind: tuple(rest) for kind, *rest in rows}


def assert_the_template(factory_home, *, project_id: str) -> dict[str, str]:
    """The project holds the four pages as Cowork first writes them, published to their files. Returns their ids."""
    pages = project_pages(factory_home, project_id=project_id)
    assert pages.keys() == TEMPLATE.keys()
    for kind, (page_id, title, head, pending, writer, writer_agent, work_item_id) in pages.items():
        assert (title, head, pending, writer, writer_agent, work_item_id) == (TEMPLATE[kind][0], 1, None, None, None, None)
        versions = factory_home.rows(sql="""
            SELECT version, base_version, json_extract(actor, '$.kind'), json_extract(actor, '$.id')
            FROM page_versions WHERE page_id = ?
            """, parameters=(page_id,))
        assert versions == [(1, None, "user", OWNER)], kind
        (path,), = factory_home.rows(sql="SELECT path FROM library_pages WHERE page_id = ?", parameters=(page_id,))
        assert (factory_home.home / "library" / project_id / path).read_bytes() == TEMPLATE[kind][1].encode(), kind
    return {kind: page[0] for kind, page in pages.items()}


async def test_the_coordinators_go_gives_its_project_the_four_pages_by_the_user(api, factory_home, factory_work_item_project):
    async with api as client:
        posted = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json={
            "request_id": str(uuid4()), "project_id": factory_work_item_project, "pick": PICK, "memory_level": None,
        })
        # The Start alone makes no page: the go does.
        assert project_pages(factory_home, project_id=factory_work_item_project) == {}
        go = await check(client, session_id=str(uuid4()), ask_id=posted.json()["proposal_ask_id"])
        assert go.status_code == 200, go.text
        assert (go.json()["flow_agent"], go.json()["work_item_id"]) == ("coordinator", None)
    assert_the_template(factory_home, project_id=factory_work_item_project)


async def test_the_readme_names_the_projects_label_on_its_one_heading_line(api, factory_home, add_factory_project):
    project_id = add_factory_project(name="q4", display_name="  Q4\tlaunch  plan ")
    async with api as client:
        go = await start_and_go(client, project_id=project_id)
        assert go.answer.status_code == 200, go.answer.text
    (path,), = factory_home.rows(
        sql="SELECT path FROM library_pages WHERE project_id = ? AND kind = 'readme'", parameters=(project_id,),
    )
    assert (factory_home.home / "library" / project_id / path).read_text() == "# Q4 launch plan\n\nWhat this project is.\n"


async def test_a_later_coordinator_go_makes_no_second_set(api, factory_home, factory_work_item_project):
    async with api as client:
        first = await start_and_go(client, project_id=factory_work_item_project)
        assert first.answer.status_code == 200, first.answer.text
        pages = assert_the_template(factory_home, project_id=factory_work_item_project)
        agent = await registered(client, session_id=first.session_id, seq=first.answer.json()["launch_seq"])
        ended = await client.post(SESSION_END_PATH.format(session_id=agent.session_id), headers=DESKTOP)
        assert ended.status_code == 204, ended.text
        await exited(client=client, agent=agent, quitting=False, exit_code=None, pid=4242)

        second = await start_and_go(client, project_id=factory_work_item_project)
        assert second.answer.status_code == 200, second.answer.text
    assert assert_the_template(factory_home, project_id=factory_work_item_project) == pages


async def test_a_launch_that_fails_after_the_go_keeps_the_pages(api, factory_home, factory_work_item_project):
    async with api as client:
        go = await start_and_go(client, project_id=factory_work_item_project)
        assert go.answer.status_code == 200, go.answer.text
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=go.session_id), headers=DESKTOP,
                                   json={"reason": "spawn_failed", "ask_id": go.ask_id})
        assert failed.status_code == 204, failed.text
        pages = assert_the_template(factory_home, project_id=factory_work_item_project)
        # The panel's next Start launches on the same pages.
        again = await start_and_go(client, project_id=factory_work_item_project)
        assert again.answer.status_code == 200, again.answer.text
    assert assert_the_template(factory_home, project_id=factory_work_item_project) == pages


async def test_a_go_that_rolls_back_late_takes_its_pages_back(api, factory_home, factory_work_item_project, monkeypatch):
    async with api as client:
        posted = await client.post(FACTORY_COORDINATOR_PATH, headers=START, json={
            "request_id": str(uuid4()), "project_id": factory_work_item_project, "pick": PICK, "memory_level": None,
        })
        ask_id = posted.json()["proposal_ask_id"]
        with monkeypatch.context() as patch:
            patch.setattr(launches, "GO_CHECK_BUDGET_SECONDS", -1.0)
            late = await check(client, session_id=str(uuid4()), ask_id=ask_id)
        assert (late.status_code, late.json()) == (503, {"detail": "go_check_late"})
        assert project_pages(factory_home, project_id=factory_work_item_project) == {}
        # The go stayed unused, so desktop main's retry launches, and makes the pages once.
        retried = await check(client, session_id=str(uuid4()), ask_id=ask_id)
        assert retried.status_code == 200, retried.text
    assert_the_template(factory_home, project_id=factory_work_item_project)


async def test_a_go_refused_after_the_pages_in_its_write_makes_none(api, factory_home, factory_work_item_project, monkeypatch):
    def unreadable(**_):
        raise TeamSourcesUnreadable

    monkeypatch.setattr(launches, "launch_plugin_skills", unreadable)
    async with api as client:
        go = await start_and_go(client, project_id=factory_work_item_project)
    assert (go.answer.status_code, go.answer.json()) == (409, {"detail": "team_sources_unreadable"})
    assert project_pages(factory_home, project_id=factory_work_item_project) == {}


async def test_a_relaunch_gives_an_older_coordinators_project_its_pages_once(
    api, factory_home, factory_work_item_project, monkeypatch,
):
    """A coordinator whose go came before Cowork made the pages gets them at its first relaunch, a restore here,
    and its next relaunch, a reopen after End agent, makes none."""
    async with api as client:
        with monkeypatch.context() as patch:
            # The go of a build that made no pages.
            patch.setattr(launches, "create_project_pages_in_transaction", lambda **_: [])
            go = await start_and_go(client, project_id=factory_work_item_project)
        assert go.answer.status_code == 200, go.answer.text
        assert project_pages(factory_home, project_id=factory_work_item_project) == {}
        agent = await registered(client, session_id=go.session_id, seq=go.answer.json()["launch_seq"])

        # The process crashed, so desktop main restores it.
        restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert restored.status_code == 200, restored.text
        pages = assert_the_template(factory_home, project_id=factory_work_item_project)

        agent = await registered(client, session_id=agent.session_id, seq=restored.json()["launch_seq"])
        ended = await client.post(SESSION_END_PATH.format(session_id=agent.session_id), headers=DESKTOP)
        assert ended.status_code == 204, ended.text
        await exited(client=client, agent=agent, quitting=False, exit_code=None, pid=4242)
        reopened = await relaunch(client=client, session_id=agent.session_id, intent="reopen", seq=agent.launch_seq)
        assert reopened.status_code == 200, reopened.text
    assert assert_the_template(factory_home, project_id=factory_work_item_project) == pages


async def test_a_work_agents_relaunch_makes_no_project_pages(api, factory_home, factory_work_item_project):
    """Only a coordinator's relaunch makes the project's pages: a Start work agent's restore makes none."""
    async with api as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
            "request_id": str(uuid4()), "project_id": factory_work_item_project, "work_kind": "small_fix",
            "text": "Fix the flaky login test", "pick": PICK, "memory_level": None,
        })
        assert posted.status_code == 201, posted.text
        session_id = str(uuid4())
        go = await check(client, session_id=session_id, ask_id=posted.json()["proposal_ask_id"])
        assert go.status_code == 200, go.text
        assert go.json()["flow_agent"] == "start_work"
        agent = await registered(client, session_id=session_id, seq=go.json()["launch_seq"])
        restored = await relaunch(client=client, session_id=session_id, intent="restore", seq=agent.launch_seq)
        assert restored.status_code == 200, restored.text
    # The work item's own description is the project's one page.
    assert project_pages(factory_home, project_id=factory_work_item_project).keys() == {"note"}


async def test_a_deleted_projects_coordinator_gets_no_pages(api, factory_home, factory_work_item_project, monkeypatch):
    """A coordinator whose project the user deleted gets no pages, from its save or from its relaunch."""
    from tests.factory.test_factory_mcp import library_call
    from tests.factory.test_project_notes_write_read import hooks, mcp_token

    async with api as client, hooks(factory_home) as mcp:
        with monkeypatch.context() as patch:
            # The go of a build that made no pages.
            patch.setattr(launches, "create_project_pages_in_transaction", lambda **_: [])
            go = await start_and_go(client, project_id=factory_work_item_project)
        assert go.answer.status_code == 200, go.answer.text
        seq = go.answer.json()["launch_seq"]
        agent = await registered(client, session_id=go.session_id, seq=seq)
        with get_engine(factory_home.db_uri).begin() as connection:
            connection.exec_driver_sql("DELETE FROM projects WHERE id = ?", (UUID(factory_work_item_project).hex,))
        token = mcp_token(factory_home, project_id=factory_work_item_project, session_id=go.session_id, seq=seq)
        saved = await library_call(mcp, token, "library_write", kind="state", title="State", markdown="x\n")
        assert saved == "not_found"
        restored = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
        assert restored.status_code == 200, restored.text
    assert project_pages(factory_home, project_id=factory_work_item_project) == {}
