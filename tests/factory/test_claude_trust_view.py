"""A Claude Code agent at its folder-trust prompt, as its row, its event and the Project's trust read for it show the
folders its spawn named, read against the Project's trust question as it stands now.

A folder the Project declined since the spawn, or no longer holds, can't be answered from the question, so its row
offers only the agent's terminal. Answer shows while any waiting folder can be answered, the first or a later one.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest

from cowork.coding.project_models import RepositoryResource
from cowork.factory import claude_agent_view
from cowork.factory.claude_agent_view import HOOK_TIMEOUT, observe_agent_view
from cowork.factory.claude_trust import save_claude_trust
from cowork.factory.contract import (
    FACTORY_PROJECT_CLAUDE_TRUST_PATH, HOSTED_TAB_PATH, AgentViewPoll, AgentViewSession, ClaudeTrustAnswer,
    ClaudeTrustTargetKind, ClaudeTrustWrite,
)
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import events_after
from cowork.factory.models import FactoryHostedTab
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import read_transaction
from tests.factory.conftest import _set_folder
from tests.factory.test_hosted_tab_relaunch import Agent, seq_headers
from tests.factory.test_launch_go import BEARER, OWNER, _client, check, recorded_go, store  # noqa: F401

PID = 7474


@pytest.fixture(autouse=True)
def signed_in(monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    monkeypatch.setattr(claude_agent_view, "_trackers", {})


@pytest.fixture
def repositories(store, tmp_path, add_work_item_project_resources) -> dict[str, Path]:
    """The Project's repositories api and web, each with a checkout on this computer."""
    checkouts = {}
    for name in ("api", "web"):
        checkout = tmp_path / "checkouts" / name
        checkout.mkdir(parents=True)
        add_work_item_project_resources(RepositoryResource(
            id=name, name=f"mindsdb/{name}", source_url=f"https://github.com/mindsdb/{name}", local_path=str(checkout),
        ))
        checkouts[name] = checkout
    return checkouts


def waiting(target: str, *, working: bool = False, answerable: bool = True, **extra) -> dict:
    """A repository's worktree as desktop main names it on the spawn receipt: by its path's last part."""
    return {"kind": "repository", "target": target, "name": f"{target}-1", "folder": f"/wt/{target}-1",
            "working": working, "answerable": answerable, **extra}


def decline(store, *targets: str) -> None:
    save_claude_trust(db_uri=store.db_uri, project_id=UUID(store.project_id), write=ClaudeTrustWrite(answers=[
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.repository, target=target, trusted=False) for target in targets
    ]))


async def go(client: httpx.AsyncClient, store, *, trust_folders: list[dict]) -> Agent:
    """A Start work agent whose process registered with ``trust_folders``."""
    recorded_go(store)
    session_id = str(uuid4())
    answer = await check(client, session_id=session_id)
    assert answer.status_code == 200, answer.text
    agent = Agent(session_id=session_id, launch_seq=answer.json()["launch_seq"], conversation=str(uuid4()))
    receipt = {
        "harness_session_id": agent.conversation, "pid": PID, "cwd": "/wt/api-1", "worktree": None,
        "extra_dirs": ["/wt/web-1"], "resume_effort": None, "permission_pick": None, "cowork_tools": "flags",
        "trust_folders": trust_folders,
    }
    put = await client.put(
        HOSTED_TAB_PATH.format(session_id=session_id), headers=seq_headers(seq=agent.launch_seq), json=receipt,
    )
    assert put.status_code == 204, put.text
    return agent


def poll_overdue(store, agent: Agent, *, after: timedelta = timedelta(seconds=1)) -> None:
    """One agent-list poll past the hook timeout that leaves the process off the list, as at its trust prompt."""
    now = datetime.now(UTC) + HOOK_TIMEOUT + after
    observe_agent_view(db_uri=store.db_uri, now=now, poll=AgentViewPoll(polled_at=now, sessions=[
        AgentViewSession(session_id=agent.session_id, launch_seq=agent.launch_seq, pid=PID,
                         spawned_at=now - HOOK_TIMEOUT * 2, row=None),
    ]))


def trust_event(store, agent: Agent) -> dict:
    (data,) = [row.data for row in events_after(db_uri=store.db_uri, after=0)
               if row.session_id == agent.session_id and row.kind == "session.trust_pending"]
    return data


def line_args(store, agent: Agent) -> dict:
    (row,) = [row for row in read_factory_state(db_uri=store.db_uri).model_dump(mode="json")["sessions"]
              if row["session_id"] == agent.session_id]
    assert row["line_code"] == "waiting_on_trust"
    return row["line_args"]


@pytest.mark.parametrize(("change", "answerable"), [
    # The question still answers a folder with no answer.
    (lambda store: None, True),
    # The person declined the working repository after the spawn: only the agent's terminal answers it now.
    (lambda store: decline(store, "api"), False),
])
async def test_a_folder_the_project_declined_since_the_spawn_is_no_longer_answerable(
    store, repositories, change, answerable,
):
    async with _client() as client:
        agent = await go(client, store, trust_folders=[waiting("api", working=True)])
        change(store)
        poll_overdue(store, agent)
    shown = {**waiting("api", working=True), "name": "mindsdb/api", "library": False, "answerable": answerable}
    expected = {"trust_folder": shown, **({"answerable_any": True} if answerable else {})}
    assert trust_event(store, agent) == {"prompt": "workspace_trust", **expected}
    args = line_args(store, agent)
    assert {key: args[key] for key in expected} == expected
    assert ("answerable_any" in args) is answerable


async def test_a_folder_whose_repository_the_project_no_longer_holds_is_not_answerable(store, repositories):
    # The spawn's own working folder, named by a repository the Project removed since the launch.
    gone = waiting("gone", working=True, folder="/wt/api-1")
    async with _client() as client:
        agent = await go(client, store, trust_folders=[gone])
        poll_overdue(store, agent)
    assert trust_event(store, agent) == {"prompt": "workspace_trust", "trust_folder": {
        **gone, "library": False, "answerable": False,
    }}


async def test_answer_shows_for_an_answerable_folder_after_one_the_question_cant_answer(store, repositories):
    async with _client() as client:
        agent = await go(client, store, trust_folders=[
            waiting("api", working=True, answerable=False, inside="/code/api"), waiting("web"),
        ])
        poll_overdue(store, agent)
    event = trust_event(store, agent)
    assert (event["trust_folder"]["answerable"], event["more_folders"], event["answerable_any"]) == (False, 1, True)
    args = line_args(store, agent)
    assert (args["trust_folder"]["answerable"], args["more_folders"], args["answerable_any"]) == (False, 1, True)


async def test_no_folder_the_question_answers_leaves_answerable_any_out(store, repositories):
    decline(store, "web")
    async with _client() as client:
        agent = await go(client, store, trust_folders=[waiting("api", working=True, answerable=False), waiting("web")])
        poll_overdue(store, agent)
    assert "answerable_any" not in trust_event(store, agent)
    assert "answerable_any" not in line_args(store, agent)


@pytest.mark.parametrize(("held", "inside_name"), [
    # The Project's repository whose folder is the checkout gives the line its name.
    (True, "mindsdb/api"),
    # With no such repository, the checkout's last part.
    (False, "elsewhere"),
])
async def test_a_folder_inside_a_checkout_keeps_the_checkouts_path_and_names_it_apart(
    store, repositories, held, inside_name,
):
    checkout = str(repositories["api"]) if held else "/code/elsewhere"
    sent = {"kind": "extra_folder", "target": f"{checkout}/docs", "name": "docs", "folder": f"{checkout}/docs",
            "working": False, "answerable": False, "inside": checkout}
    async with _client() as client:
        agent = await go(client, store, trust_folders=[sent])
        poll_overdue(store, agent)
    shown = {**sent, "library": False, "inside_name": inside_name}
    assert trust_event(store, agent)["trust_folder"] == shown
    assert line_args(store, agent)["trust_folder"] == shown
    with read_transaction(db_uri=store.db_uri) as db:
        assert db.get(FactoryHostedTab, agent.session_id).trust_folders == [{**sent, "library": False}]


async def test_a_declined_repository_still_shows_the_projects_name(store, repositories):
    """Desktop main marks a folder of a declined repository unanswerable, and its target still names the resource."""
    decline(store, "api")
    async with _client() as client:
        agent = await go(client, store, trust_folders=[waiting("api", working=True, answerable=False)])
        poll_overdue(store, agent)
    assert trust_event(store, agent)["trust_folder"]["name"] == "mindsdb/api"


async def test_an_overdue_poll_after_the_stored_wait_reads_no_folder_again(store, repositories, monkeypatch):
    calls = []
    named = claude_agent_view.named_wait_folders

    def counted(**arguments):
        calls.append(arguments["folders"])
        return named(**arguments)

    monkeypatch.setattr(claude_agent_view, "named_wait_folders", counted)
    async with _client() as client:
        agent = await go(client, store, trust_folders=[waiting("api", working=True)])
        poll_overdue(store, agent)
        poll_overdue(store, agent, after=timedelta(seconds=6))
    assert len(calls) == 1
    assert trust_event(store, agent)["trust_folder"]["name"] == "mindsdb/api"


def _wait_read(store, agent: Agent) -> str:
    return FACTORY_PROJECT_CLAUDE_TRUST_PATH.format(project_id=store.project_id) + f"?session_id={agent.session_id}"


async def test_the_trust_read_for_a_waiting_agent_marks_its_working_folder(store, repositories):
    async with _client() as client:
        agent = await go(client, store, trust_folders=[waiting("api", working=True), waiting("web")])
        read = await client.get(_wait_read(store, agent), headers=BEARER)
    assert read.status_code == 200, read.text
    assert [(target["target"], target.get("working", False)) for target in read.json()["targets"]] == [
        ("api", True), ("web", False),
    ]


async def test_the_trust_read_for_a_waiting_agent_leaves_out_a_folder_the_project_declined(store, repositories):
    """Start again keeps a declined working folder, so a Save could only start the agent into the same prompt."""
    decline(store, "api")
    async with _client() as client:
        agent = await go(client, store, trust_folders=[waiting("api", working=True), waiting("web")])
        read = await client.get(_wait_read(store, agent), headers=BEARER)
    assert read.status_code == 200, read.text
    assert [target["target"] for target in read.json()["targets"]] == ["web"]
    assert read.json()["answers"] == [{"kind": "repository", "target": "api", "trusted": False}]


async def test_a_library_folder_longer_than_an_extra_folder_registers_on_the_spawn_receipt(store):
    """A Library folder may be 4096 characters long, so a spawn that waits on one longer than an extra folder's
    bound registers, and the trust read lists it."""
    library = "/" + "/".join(["l" * 199] * 10)
    assert len(library) == 2000
    _set_folder(db_uri=store.db_uri, project_id=store.project_id, folder=Path(library), owner=OWNER)
    sent = {"kind": "extra_folder", "target": library, "name": "l" * 199, "folder": library, "library": True,
            "working": False, "answerable": True}
    async with _client() as client:
        agent = await go(client, store, trust_folders=[sent])
        read = await client.get(_wait_read(store, agent), headers=BEARER)
    assert read.status_code == 200, read.text
    assert [target["target"] for target in read.json()["targets"]] == [library]
