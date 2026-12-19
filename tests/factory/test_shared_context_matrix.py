"""Which pages each kind of caller reads by id, with the project's Shared context off and on.

The project holds a README, Context, State and Log, the coordinator's findings page, two sources (one added for a
work item), and two agents, Build on one work item and Review on another, each with a note, a findings page and a
plan. A third agent belongs to another project. Every caller reads every page. With the setting saved off, each
answer is the one ``library_read`` gives without the setting, so ``OFF`` holds at the commit before the setting too.
The setting is on until the project saves it off: a project that never saved it reads as ``ON``, which opens the
README, Context and State to every agent of the project and nothing else."""

from dataclasses import replace
from datetime import UTC, datetime

import pytest
from sqlmodel import select

from cowork import capability_tokens
from cowork.capability_tokens import SessionScope
from cowork.factory import library
from cowork.factory.library_contracts import SourcePageCreate, SourceText
from cowork.factory.library_intake import create_source_page
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import LibraryPageRow
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, join_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_factory_mcp import agent_token, end, library_call
from tests.factory.test_project_notes_write_read import hooks

OWNER = "owner"
PROJECT_PAGES = ("readme", "context", "state", "log")
PAGES = (*PROJECT_PAGES, "coordinator findings", "source", "source of Build's item", "Build's description",
         "Review's description", *(f"{agent}'s {kind}" for agent in ("Build", "Review")
                                  for kind in ("note", "findings", "plan")))
CALLERS = ("current coordinator", "older open coordinator", "Build", "Review", "Codex tab", "Anton",
           "another project's agent")
SOURCES = {"source", "source of Build's item"}
#: What each caller reads with the setting off.
OFF = {
    "current coordinator": {*PROJECT_PAGES, "coordinator findings", *SOURCES, "Build's description",
                            "Review's description", "Build's findings", "Review's findings"},
    "older open coordinator": {*SOURCES, "Build's description", "Review's description"},
    "Build": {*SOURCES, "Build's description", "Build's note", "Build's findings", "Build's plan"},
    "Review": {*SOURCES, "Review's description", "Review's note", "Review's findings", "Review's plan"},
    "Codex tab": {*SOURCES, "Build's description"},
    "Anton": {*SOURCES, "Build's description"},
    "another project's agent": set(),
}
#: What turning it on adds: the README, Context and State, for each agent of the project that read none of them.
ADDED = {caller: {"readme", "context", "state"} for caller in CALLERS
         if caller not in ("current coordinator", "another project's agent")}
#: What each caller reads with the setting on, saved or never saved.
ON = {caller: OFF[caller] | ADDED.get(caller, set()) for caller in CALLERS}


@pytest.fixture
def store(factory_home, factory_work_item_project, monkeypatch):
    monkeypatch.setattr(capability_tokens, "_records", {})
    run_factory_migrations(db_uri=factory_home.db_uri)
    return factory_home


async def project(mcp, *, db_uri: str, project_id: str, other_project_id: str) -> tuple[dict[str, str], dict[str, str]]:
    """The project above: each caller's token and each page's id."""
    items = {
        agent: create_work_item(db_uri=db_uri, owner_user_id=OWNER, project_id=project_id,
                                item=WorkItemCreate(title=f"{agent}'s work"))
        for agent in ("Build", "Review")
    }
    scope = SessionScope(db_uri=db_uri, user_id=OWNER, project_id=project_id, work_item_id=items["Build"].id,
                         harness="claude_code", flow_agent="build", launch_mode="own_login")
    coordinator = replace(scope, work_item_id=None, flow_agent="coordinator")
    tokens = {
        "older open coordinator": agent_token(coordinator, "older-coordinator"),
        "current coordinator": agent_token(coordinator, "coordinator"),
        "Build": agent_token(scope, "build"),
        "Review": agent_token(scope, "review", work_item_id=items["Review"].id, flow_agent="review"),
        "Codex tab": agent_token(scope, "codex-tab", harness="codex_tab"),
        "Anton": agent_token(scope, "anton", harness="anton", launch_mode=None),
        "another project's agent": agent_token(scope, "stranger", project_id=other_project_id, work_item_id=None),
    }
    for session_id, agent in (("build", "Build"), ("review", "Review"), ("codex-tab", "Build"), ("anton", "Build")):
        join_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=items[agent].id, session_id=session_id)
    with write_transaction(db_uri=db_uri) as session:
        created = library.create_project_pages_in_transaction(
            session=session, owner_user_id=OWNER, project_id=project_id, project_label="alpha", at=datetime.now(UTC),
        )
    library.publish_new_pages(db_uri=db_uri, page_ids=created)
    with read_transaction(db_uri=db_uri) as session:
        pages = {row.kind: row.page_id for row in session.exec(select(LibraryPageRow).where(
            LibraryPageRow.project_id == project_id, LibraryPageRow.kind.in_(PROJECT_PAGES),
        ))}
    for agent, item in items.items():
        pages[f"{agent}'s description"] = item.notes_page_id
        for kind in ("findings", "plan"):
            pages[f"{agent}'s {kind}"] = (await library_call(
                mcp, tokens[agent], "library_write", kind=kind, title=f"{agent} {kind}", markdown=f"{agent} {kind}\n",
            ))["page_id"]
        pages[f"{agent}'s note"] = (await library_call(
            mcp, tokens[agent], "resume_card_write", markdown=f"{agent} note\n"))["page_id"]
    pages["coordinator findings"] = (await library_call(
        mcp, tokens["current coordinator"], "library_write", kind="findings", title="Survey", markdown="Survey\n",
    ))["page_id"]
    for name, item_id in (("source", None), ("source of Build's item", items["Build"].id)):
        pages[name] = create_source_page(db_uri=db_uri, owner_user_id=OWNER, page=SourcePageCreate(
            project_id=project_id, work_item_id=item_id, title=name, source=SourceText(type="text", markdown=f"{name}\n"),
        )).page_id
    assert set(pages) == set(PAGES)
    return tokens, pages


async def readable(mcp, *, tokens: dict[str, str], pages: dict[str, str]) -> dict[str, set[str]]:
    """The pages each caller reads by id. Every other read answers ``not_found``."""
    found = {}
    for caller in CALLERS:
        answers = {name: await library_call(mcp, tokens[caller], "library_read", address=pages[name]) for name in PAGES}
        assert {str(answer) for answer in answers.values() if not (isinstance(answer, dict) and "page_id" in answer)} <= {
            "not_found", str({"error": "not_found"}),
        }, caller
        found[caller] = {name for name, answer in answers.items() if isinstance(answer, dict) and "page_id" in answer}
    return found


@pytest.mark.parametrize(("saved", "expected"), [(None, ON), (False, OFF), (True, ON)],
                         ids=["never saved", "saved off", "saved on"])
async def test_each_caller_reads_what_the_projects_saved_setting_allows(
    store, factory_work_item_project, add_factory_project, saved, expected,
):
    """A project that never saved the setting reads as on; one saved off reads what it did before the setting."""
    from tests.factory.test_shared_context import save_or_leave

    async with hooks(store) as mcp:
        tokens, pages = await project(mcp, db_uri=store.db_uri, project_id=factory_work_item_project,
                                      other_project_id=add_factory_project(name="beta"))
        save_or_leave(db_uri=store.db_uri, project_id=factory_work_item_project, saved=saved)
        assert await readable(mcp, tokens=tokens, pages=pages) == expected


async def test_turning_it_on_opens_the_readme_context_and_state_and_nothing_else(
    store, factory_work_item_project, add_factory_project,
):
    from tests.factory.test_shared_context import turn

    other = add_factory_project(name="beta")
    async with hooks(store) as mcp:
        tokens, pages = await project(mcp, db_uri=store.db_uri, project_id=factory_work_item_project, other_project_id=other)
        turn(db_uri=store.db_uri, project_id=factory_work_item_project, enabled=False)
        off = await readable(mcp, tokens=tokens, pages=pages)
        turn(db_uri=store.db_uri, project_id=factory_work_item_project, enabled=True)
        on = await readable(mcp, tokens=tokens, pages=pages)
        # Another project's setting opens or closes that project's pages alone.
        turn(db_uri=store.db_uri, project_id=other, enabled=False)
        other_off = await readable(mcp, tokens=tokens, pages=pages)
        turn(db_uri=store.db_uri, project_id=factory_work_item_project, enabled=False)
        off_again = await readable(mcp, tokens=tokens, pages=pages)
    assert off == OFF
    assert {caller: on[caller] - OFF[caller] for caller in CALLERS if on[caller] != OFF[caller]} == ADDED
    assert all(OFF[caller] <= on[caller] for caller in CALLERS)
    assert other_off == on
    assert off_again == OFF


async def test_an_ended_agent_reads_nothing_with_the_setting_on(store, factory_work_item_project, add_factory_project):
    from tests.factory.test_shared_context import turn

    async with hooks(store) as mcp:
        tokens, pages = await project(mcp, db_uri=store.db_uri, project_id=factory_work_item_project,
                                      other_project_id=add_factory_project(name="beta"))
        turn(db_uri=store.db_uri, project_id=factory_work_item_project, enabled=True)
        end(capability_tokens.lookup(token=tokens["Build"], db_uri=store.db_uri).scope, "build")
        for tool, arguments in (("library_read", {"address": pages["context"]}), ("project_context", {}),
                                ("session_findings", {})):
            answer = await library_call(mcp, tokens["Build"], tool, **arguments)
            assert answer in ("unknown_session", {"error": "unknown_session"}), tool
