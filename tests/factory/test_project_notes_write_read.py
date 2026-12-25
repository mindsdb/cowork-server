"""Who saves and reads the project's README, Context, State and Log pages over MCP.

The project's current coordinator, its newest open launch, saves Context and State on the version it read and adds
one dated Log entry per write; the README stays the user's. Every other session's save of these pages refuses with
``not_your_page``, audited, and leaves the page as it was. Only a coordinator reads them, by page ID or as
``project:<kind>``. ``work_item_list`` names the project and its repositories."""

import json
import os
import re
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from uuid import UUID

import httpx
import pytest

from cowork import capability_tokens as caps
from cowork.capability_tokens import SessionScope
from cowork.coding.project_models import LocalFolderResource, RepositoryResource
from cowork.db.session import get_engine
from cowork.factory import launches, library
from cowork.factory.ask_answers import AskError
from cowork.factory.contract import SESSION_END_PATH
from cowork.factory.hooks import create_hook_app
from cowork.factory.library import LibraryError, set_page_read_state, write_page
from cowork.factory.shared_context import SharedContextWrite, save_shared_context
from tests.factory.test_factory_mcp import _page_file, call, denials, kept_versions, library_call, started_from_the_box
from tests.factory.test_hosted_tab_relaunch import exited, relaunch
from tests.factory.test_launch_go import DESKTOP, OWNER
from tests.factory.test_project_notes_template import TEMPLATE, api, registered, start_and_go  # noqa: F401

REFUSED_WRITE = ("library_write", "not_your_page")


@dataclass(frozen=True)
class Launched:
    """An agent's launch and its MCP token."""

    session_id: str
    launch_seq: int
    name: str
    token: str


def mcp_token(factory_home, *, project_id: str, session_id: str, seq: int) -> str:
    return caps.mint(purpose="mcp", session_id=session_id, scope=SessionScope(
        db_uri=factory_home.db_uri, user_id=OWNER, project_id=project_id, work_item_id=None, harness="claude_code",
        flow_agent="coordinator", launch_mode="own_login", launch_seq=seq,
    ))


async def coordinator(client: httpx.AsyncClient, factory_home, *, project_id: str) -> Launched:
    """A coordinator started from its panel, through the go check, with its process registered."""
    go = await start_and_go(client, project_id=project_id)
    assert go.answer.status_code == 200, go.answer.text
    seq = go.answer.json()["launch_seq"]
    await registered(client, session_id=go.session_id, seq=seq)
    return Launched(
        session_id=go.session_id, launch_seq=seq, name=go.answer.json()["name"],
        token=mcp_token(factory_home, project_id=project_id, session_id=go.session_id, seq=seq),
    )


async def end_agent(client: httpx.AsyncClient, agent: Launched) -> None:
    """End agent, then the process's exit."""
    ended = await client.post(SESSION_END_PATH.format(session_id=agent.session_id), headers=DESKTOP)
    assert ended.status_code == 204, ended.text
    await exited(client=client, agent=agent, quitting=False, exit_code=None, pid=4242)


async def reopen(client: httpx.AsyncClient, factory_home, agent: Launched, *, project_id: str) -> Launched:
    reopened = await relaunch(client=client, session_id=agent.session_id, intent="reopen", seq=agent.launch_seq)
    assert reopened.status_code == 200, reopened.text
    seq = reopened.json()["launch_seq"]
    await registered(client, session_id=agent.session_id, seq=seq)
    return Launched(
        session_id=agent.session_id, launch_seq=seq, name=reopened.json()["name"],
        token=mcp_token(factory_home, project_id=project_id, session_id=agent.session_id, seq=seq),
    )


def start_work_agent(factory_home, *, project_id: str, text: str = "Fix the flaky login test", update_page_id=None) -> str:
    """A work item's first agent, from the Start box through the go check. Returns its MCP token."""
    scope = SessionScope(
        db_uri=factory_home.db_uri, user_id=OWNER, project_id=project_id, work_item_id=None, harness="claude_code",
        flow_agent="start_work", launch_mode="own_login",
    )
    _, token = started_from_the_box(scope=scope, text=text, update_page_id=update_page_id)
    return token


def hooks(factory_home) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_hook_app(db_uri=factory_home.db_uri)), base_url="http://cowork",
    )


def page_ids(factory_home, *, project_id: str) -> dict[str, str]:
    """Each project page's id by its kind. The project holds at most one page of each kind."""
    rows = factory_home.rows(
        sql="SELECT kind, page_id FROM library_pages WHERE project_id = ? AND kind IN ('readme', 'context', 'state', 'log')",
        parameters=(project_id,),
    )
    pages = dict(rows)
    assert len(pages) == len(rows), rows
    return pages


def saves(factory_home, page_id: str) -> list[tuple]:
    """Each version's number, base and actor."""
    return factory_home.rows(sql="""
        SELECT version, base_version, json_extract(actor, '$.kind'), json_extract(actor, '$.id')
        FROM page_versions WHERE page_id = ? ORDER BY version
        """, parameters=(page_id,))


def page_row(factory_home, page_id: str) -> tuple:
    (row,) = factory_home.rows(
        sql="SELECT title, writer_session_id, writer_flow_agent, work_item_id, read_at FROM library_pages WHERE page_id = ?",
        parameters=(page_id,),
    )
    return row


def as_they_stand(factory_home, page_ids_by_kind: dict[str, str]) -> dict[str, tuple]:
    """Each page's versions and file bytes, to compare after a refused save."""
    return {
        kind: (kept_versions(factory_home, page_id), _page_file(factory_home, page_id).read_bytes())
        for kind, page_id in page_ids_by_kind.items()
    }


def reports(factory_home, session_id: str) -> list[dict]:
    rows = factory_home.rows(
        sql="SELECT data FROM factory_events WHERE kind = 'report.written' AND session_id = ? ORDER BY seq",
        parameters=(session_id,),
    )
    return [json.loads(data) for data, in rows]


def today() -> str:
    """The sidecar's day, in its local time zone."""
    return datetime.now(UTC).astimezone().date().isoformat()


ENTRY_DAY = re.compile(r"\*\*(\d{4}-\d{2}-\d{2})\*\* · ")


def undated(markdown: str, *, days: set[str]) -> str:
    """``markdown`` with each entry's day, which must be one of ``days``, as ``DAY``: a write that crosses the
    sidecar's midnight may date its entry either day. An entry dated in 2026-01 is one the test wrote and stays."""
    for day in ENTRY_DAY.findall(markdown):
        assert day in days or day.startswith("2026-01-"), day
    return ENTRY_DAY.sub(lambda match: match.group(0) if match.group(1).startswith("2026-01-") else "**DAY** · ",
                         markdown)


async def test_the_current_coordinator_saves_context_and_state_on_the_version_it_read(
    api, factory_home, factory_work_item_project,
):
    project_id = factory_work_item_project
    async with api as client, hooks(factory_home) as mcp:
        coord = await coordinator(client, factory_home, project_id=project_id)
        state = await library_call(mcp, coord.token, "library_read", address="project:state")
        assert state == {"page_id": state["page_id"], "version": 1, "title": "State", "markdown": TEMPLATE["state"][1]}
        edit = "## Open work items\n\n- 3f9a1c2e: Build waits on your go\n\n## Waiting on\n\n## Decisions\n"
        # The page keeps its title, whatever the write names.
        saved = await library_call(mcp, coord.token, "library_write", kind="state", title="Renamed", markdown=edit,
                                   base_version=1)
        assert saved == {"page_id": state["page_id"], "version": 2, "concurrent_with": None}
        missing = await library_call(mcp, coord.token, "library_write", kind="state", title="State", markdown=edit)
        assert missing == {"error": "base_version_required", "head_version": 2, "page_id": state["page_id"]}
        for base_version in (3, 9):
            out_of_range = await library_call(mcp, coord.token, "library_write", kind="state", title="State",
                                              markdown=edit, base_version=base_version)
            assert out_of_range == "invalid_argument"
        # The user edits State too, so a save on an older version is refused, never saved over the head.
        raced = await library_call(mcp, coord.token, "library_write", kind="state", title="State",
                                   markdown=edit + "\n- Decided: retry twice\n", page_id=state["page_id"], base_version=1)
        assert raced == {"error": "base_version_stale", "head_version": 2, "page_id": state["page_id"]}

        context = await library_call(mcp, coord.token, "library_read", address="project:context")
        rules = "## Rules\n\n- Ship small PRs.\n\n## People\n\n## Repositories\n\n## Initiatives\n"
        kept = await library_call(mcp, coord.token, "library_write", kind="context", title="Context", markdown=rules,
                                  base_version=context["version"])
        assert kept == {"page_id": context["page_id"], "version": 2, "concurrent_with": None}

    assert page_row(factory_home, state["page_id"])[:4] == ("State", None, None, None)
    assert saves(factory_home, state["page_id"]) == [
        (1, None, "user", OWNER), (2, 1, "session", coord.session_id),
    ]
    assert _page_file(factory_home, state["page_id"]).read_text() == edit
    assert _page_file(factory_home, context["page_id"]).read_text() == rules
    # Each save names the coordinator that made it, since the page has no writer.
    assert [(report["page_id"], report["report_kind"], report["version"], report.get("concurrent_with"),
             report["actor_name"]) for report in reports(factory_home, coord.session_id)] == [
        (state["page_id"], "state", 2, None, coord.name), (context["page_id"], "context", 2, None, coord.name),
    ]
    assert coord.name == "coord-alpha"
    assert denials(factory_home, coord.session_id) == []


@pytest.mark.parametrize("kind", ["state", "context"])
async def test_a_users_edit_since_the_coordinators_read_refuses_its_save_until_it_reads_again(
    kind, api, factory_home, factory_work_item_project,
):
    """The user edits Context or State in their own editor after the coordinator read it. The coordinator's save
    on what it read is refused, so it never saves over the user's edit, and the edit is still on the page. Its next
    read shows the edit, and a save on that version lands."""
    project_id = factory_work_item_project
    async with api as client, hooks(factory_home) as mcp:
        coord = await coordinator(client, factory_home, project_id=project_id)
        read = await library_call(mcp, coord.token, "library_read", address=f"project:{kind}")
        page_file = _page_file(factory_home, read["page_id"])
        page_file.write_text("The user's edit\n")
        stale = await library_call(mcp, coord.token, "library_write", kind=kind, title=TEMPLATE[kind][0],
                                   markdown="The coordinator's edit\n", base_version=read["version"])
        assert stale == {"error": "base_version_stale", "head_version": 2, "page_id": read["page_id"]}
        assert page_file.read_text() == "The user's edit\n"
        again = await library_call(mcp, coord.token, "library_read", address=f"project:{kind}")
        assert (again["version"], again["markdown"]) == (2, "The user's edit\n")
        saved = await library_call(mcp, coord.token, "library_write", kind=kind, title=TEMPLATE[kind][0],
                                   markdown="The user's edit\nThe coordinator's edit\n", base_version=2)
        assert saved == {"page_id": read["page_id"], "version": 3, "concurrent_with": None}
    assert [(version, base, actor) for version, base, actor, _ in saves(factory_home, read["page_id"])] == [
        (1, None, "user"), (2, 1, "external"), (3, 2, "session"),
    ]
    assert page_file.read_text() == "The user's edit\nThe coordinator's edit\n"


@pytest.fixture
def zone(request):
    """The sidecar's local time zone for one test."""
    before = os.environ.get("TZ")
    os.environ["TZ"] = request.param
    time.tzset()
    yield request.param
    if before is None:
        os.environ.pop("TZ", None)
    else:
        os.environ["TZ"] = before
    time.tzset()


# UTC+14 and UTC-12: at any hour, one of them is on another day than UTC.
@pytest.mark.parametrize("zone", ["Etc/GMT-14", "Etc/GMT+12"], indirect=True)
async def test_each_log_write_puts_one_entry_on_top_with_the_sidecars_day(zone, api, factory_home, factory_work_item_project):
    project_id = factory_work_item_project
    async with api as client, hooks(factory_home) as mcp:
        coord = await coordinator(client, factory_home, project_id=project_id)
        log = await library_call(mcp, coord.token, "library_read", address="project:log")
        assert (log["title"], log["version"], log["markdown"]) == ("Log", 1, "# Log\n")
        before = today()
        first = await library_call(mcp, coord.token, "library_write", kind="log", title="Log",
                                   markdown="  3f9a1c2e closed: Done.\n\n")
        # A Log entry needs no base version, and an older one still lands on the head. Its line breaks fold to one
        # space, so the entry stays one line and can't start a heading of its own.
        second = await library_call(mcp, coord.token, "library_write", kind="log", title="Log",
                                    markdown="build-3f9a1c2e handed off\n\n# Build:\t next Review", base_version=1)
        after = today()
        assert first == {"page_id": log["page_id"], "version": 2, "concurrent_with": None}
        assert second == {"page_id": log["page_id"], "version": 3, "concurrent_with": None}
        read = await library_call(mcp, coord.token, "library_read", address="project:log")
        assert undated(read["markdown"], days={before, after}) == (
            "# Log\n\n**DAY** · build-3f9a1c2e handed off # Build: next Review\n\n**DAY** · 3f9a1c2e closed: Done.\n\n"
        )
        for empty in ("", "  \n\t "):
            assert await library_call(mcp, coord.token, "library_write", kind="log", title="Log", markdown=empty) == (
                "invalid_argument"
            )
        assert len(kept_versions(factory_home, log["page_id"])) == 3

        # The user's editor replaced the file, heading and all: the edit is kept first, and the entry goes on top.
        log_file = _page_file(factory_home, log["page_id"])
        log_file.write_text("Notes from the user\n")
        before = today()
        third = await library_call(mcp, coord.token, "library_write", kind="log", title="Log", markdown="Third")
        assert third == {"page_id": log["page_id"], "version": 5, "concurrent_with": None}
        assert undated(log_file.read_text(), days={before, today()}) == "**DAY** · Third\n\nNotes from the user\n"

        # The heading under the user's own lines still takes the entry right below it.
        log_file.write_text("Intro\n\n# Log\n\n**2026-01-01** · old\n\n")
        before = today()
        fourth = await library_call(mcp, coord.token, "library_write", kind="log", title="Log", markdown="Fourth")
        assert fourth == {"page_id": log["page_id"], "version": 7, "concurrent_with": None}
        assert undated(log_file.read_text(), days={before, today()}) == (
            "Intro\n\n# Log\n\n**DAY** · Fourth\n\n**2026-01-01** · old\n\n"
        )

        # An editor that saves a byte order mark keeps it first, and the heading still takes the entry.
        log_file.write_text("\ufeff# Log\n\n**2026-01-01** · old\n\n", encoding="utf-8")
        before = today()
        fifth = await library_call(mcp, coord.token, "library_write", kind="log", title="Log", markdown="Fifth")
        assert fifth == {"page_id": log["page_id"], "version": 9, "concurrent_with": None}
        assert undated(log_file.read_text(encoding="utf-8"), days={before, today()}) == (
            "\ufeff# Log\n\n**DAY** · Fifth\n\n**2026-01-01** · old\n\n"
        )
    assert [(version, kind) for version, _, kind, _ in saves(factory_home, log["page_id"])] == [
        (1, "user"), (2, "session"), (3, "session"), (4, "external"), (5, "session"), (6, "external"), (7, "session"),
        (8, "external"), (9, "session"),
    ]


async def test_a_log_entry_is_one_line_and_a_full_log_names_its_limit(
    api, factory_home, factory_work_item_project, monkeypatch,
):
    project_id = factory_work_item_project
    async with api as client, hooks(factory_home) as mcp:
        coord = await coordinator(client, factory_home, project_id=project_id)
        log = partial(library_call, mcp, coord.token, "library_write", kind="log", title="Log")
        assert await log(markdown="x" * 1001) == {"error": "invalid_argument", "max_chars": 1000}
        assert (await log(markdown="x" * 1000))["version"] == 2
        # The Log only grows. A full one refuses the next entry with the limit, and changes nothing.
        monkeypatch.setattr(library, "LIBRARY_MAX_BODY_BYTES", 1200)
        pages = page_ids(factory_home, project_id=project_id)
        before = as_they_stand(factory_home, pages)
        assert await log(markdown="y" * 300) == {"error": "page_file_too_large", "max_bytes": 1200}
        assert as_they_stand(factory_home, pages) == before


async def test_only_the_project_coordinator_saves_its_context_state_and_log(
    api, factory_home, factory_work_item_project,
):
    """A work item's agent, an agent started to update a page, and the coordinator on the README or on another page
    than the one its kind names are each refused, audited, and leave every page as it was."""
    project_id = factory_work_item_project
    async with api as client, hooks(factory_home) as mcp:
        coord = await coordinator(client, factory_home, project_id=project_id)
        pages = page_ids(factory_home, project_id=project_id)
        saved = await library_call(mcp, coord.token, "library_write", kind="state", title="State",
                                   markdown="## Open work items\n", base_version=1)
        assert saved["version"] == 2
        # The coordinator's own analysis page, which an update agent is then started on.
        survey = await library_call(mcp, coord.token, "library_write", kind="findings", title="Survey",
                                    markdown="Three flaky tests.\n")
        builder = start_work_agent(factory_home, project_id=project_id)
        updater = start_work_agent(factory_home, project_id=project_id, text=f"Bring library:{survey['page_id']} up to date",
                                   update_page_id=survey["page_id"])
        # A Start can't name a project page for its agent to update.
        with pytest.raises(AskError) as refused:
            start_work_agent(factory_home, project_id=project_id, text=f"Update library:{pages['state']}",
                             update_page_id=pages["state"])
        assert refused.value.body == {"detail": "update_page_not_found"}
        before = as_they_stand(factory_home, pages)

        others = [
            {"kind": "state", "title": "State", "markdown": "planted", "base_version": 2},
            {"kind": "context", "title": "Context", "markdown": "planted", "base_version": 1},
            {"kind": "log", "title": "Log", "markdown": "planted"},
            {"kind": "readme", "title": "README", "markdown": "planted", "page_id": pages["readme"], "base_version": 1},
            {"kind": "findings", "title": "State", "markdown": "planted", "page_id": pages["state"], "base_version": 2},
        ]
        for token in (builder, updater):
            for attempt in others:
                assert await library_call(mcp, token, "library_write", **attempt) == "not_your_page", attempt
        own = [
            {"kind": "readme", "title": "README", "markdown": "planted"},
            {"kind": "readme", "title": "README", "markdown": "planted", "page_id": pages["readme"], "base_version": 1},
            # A page ID that isn't the page its kind names.
            {"kind": "state", "title": "State", "markdown": "planted", "page_id": pages["context"], "base_version": 1},
            {"kind": "log", "title": "Log", "markdown": "planted", "page_id": pages["state"]},
            {"kind": "findings", "title": "State", "markdown": "planted", "page_id": pages["state"], "base_version": 2},
        ]
        for attempt in own:
            assert await library_call(mcp, coord.token, "library_write", **attempt) == "not_your_page", attempt
        assert as_they_stand(factory_home, pages) == before

        # The builder saves successive versions of its own analysis page.
        report = await library_call(mcp, builder, "library_write", kind="design", title="Report", markdown="one\n")
        assert report == {"page_id": report["page_id"], "version": 1, "concurrent_with": None}
        again = await library_call(mcp, builder, "library_write", kind="design", title="Report", markdown="two\n",
                                   base_version=1)
        assert again == {**report, "version": 2}
        updated = await library_call(mcp, updater, "library_write", kind="findings", title="Survey", markdown="Two.\n",
                                     page_id=survey["page_id"], base_version=1)
        assert updated == {"page_id": survey["page_id"], "version": 2, "concurrent_with": None}

    builder_id, updater_id = (
        session for (session,) in factory_home.rows(
            sql="""SELECT session_id FROM factory_events WHERE kind = 'session.launching'
                   AND json_extract(data, '$.flow_agent') = 'start_work' ORDER BY seq""",
        )
    )
    assert denials(factory_home, builder_id) == [REFUSED_WRITE] * len(others)
    assert denials(factory_home, updater_id) == [REFUSED_WRITE] * len(others)
    assert denials(factory_home, coord.session_id) == [REFUSED_WRITE] * len(own)


def shared_context_off(factory_home, *, project_id: str) -> None:
    """Save the Project with Shared context off. A Project that never saved the setting reads as on (ENG-5696),
    and these tests pin who reads and saves the project pages while it is off."""
    save_shared_context(db_uri=factory_home.db_uri, project_id=UUID(project_id), write=SharedContextWrite(enabled=False))


async def test_the_newest_open_coordinator_saves_and_every_coordinator_lands_on_the_same_page(
    api, factory_home, factory_work_item_project,
):
    project_id = factory_work_item_project
    shared_context_off(factory_home, project_id=project_id)
    write = {"kind": "state", "title": "State"}
    async with api as client, hooks(factory_home) as mcp:
        first = await coordinator(client, factory_home, project_id=project_id)
        state_id = page_ids(factory_home, project_id=project_id)["state"]
        assert (await library_call(mcp, first.token, "library_write", **write, markdown="first\n", base_version=1))[
            "version"] == 2
        await end_agent(client, first)

        # An ended coordinator's tools refuse it before any save, and the save itself refuses it too.
        assert await library_call(mcp, first.token, "library_write", **write, markdown="late\n", base_version=2) == (
            "unknown_session"
        )
        for kind, base_version in (("state", 2), ("log", None)):
            with pytest.raises(LibraryError, match="not_your_page"):
                write_page(
                    db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=project_id,
                    session_id=first.session_id, flow_agent="coordinator", harness="claude_code", work_item_id=None,
                    kind=kind, title="State", markdown="late\n", base_version=base_version,
                )

        second = await coordinator(client, factory_home, project_id=project_id)
        saved = await library_call(mcp, second.token, "library_write", **write, markdown="second\n", base_version=2)
        assert saved == {"page_id": state_id, "version": 3, "concurrent_with": None}

        # The first coordinator, reopened, is now the newest open one, and the second one no longer saves.
        first = await reopen(client, factory_home, first, project_id=project_id)
        before = as_they_stand(factory_home, page_ids(factory_home, project_id=project_id))
        for attempt in ({**write, "markdown": "stale\n", "base_version": 3}, {"kind": "log", "title": "Log", "markdown": "stale"}):
            assert await library_call(mcp, second.token, "library_write", **attempt) == "not_your_page"
        assert as_they_stand(factory_home, page_ids(factory_home, project_id=project_id)) == before
        # An empty Log entry gets the same refusal, since who writes is checked first.
        assert await library_call(mcp, second.token, "library_write", kind="log", title="Log", markdown="  \n") == (
            "not_your_page"
        )
        # Nor does it read them any more, by address or by page id, while the reopened one does. A kind that
        # isn't a project page is not_found for it too, as for any caller but the current coordinator.
        for address in ("project:state", state_id, "project:bogus"):
            assert await library_call(mcp, second.token, "library_read", address=address) == "not_found"
        for address in ("project:state", state_id):
            assert (await library_call(mcp, first.token, "library_read", address=address))["page_id"] == state_id
        reopened = await library_call(mcp, first.token, "library_write", **write, markdown="reopened\n", base_version=3)
        assert reopened == {"page_id": state_id, "version": 4, "concurrent_with": None}

    assert saves(factory_home, state_id) == [
        (1, None, "user", OWNER), (2, 1, "session", first.session_id), (3, 2, "session", second.session_id),
        (4, 3, "session", first.session_id),
    ]
    assert _page_file(factory_home, state_id).read_text() == "reopened\n"
    assert denials(factory_home, second.session_id) == [REFUSED_WRITE] * 3
    assert page_ids(factory_home, project_id=project_id).keys() == TEMPLATE.keys()


async def test_the_coordinators_saves_leave_the_project_pages_read_mark(api, factory_home, factory_work_item_project):
    project_id = factory_work_item_project
    async with api as client, hooks(factory_home) as mcp:
        coord = await coordinator(client, factory_home, project_id=project_id)
        pages = page_ids(factory_home, project_id=project_id)
        for kind in ("state", "log"):
            set_page_read_state(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=pages[kind], opened_version=1)
        read_marks = {kind: page_row(factory_home, pages[kind])[4] for kind in ("state", "log")}
        assert None not in read_marks.values()
        await library_call(mcp, coord.token, "library_write", kind="state", title="State", markdown="s\n", base_version=1)
        await library_call(mcp, coord.token, "library_write", kind="log", title="Log", markdown="An entry")
        assert {kind: page_row(factory_home, pages[kind])[4] for kind in ("state", "log")} == read_marks

        # The coordinator's own report reads as new again after each save, as every agent's does.
        survey = await library_call(mcp, coord.token, "library_write", kind="findings", title="Survey", markdown="a\n")
        set_page_read_state(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=survey["page_id"], opened_version=1)
        assert page_row(factory_home, survey["page_id"])[4] is not None
        await library_call(mcp, coord.token, "library_write", kind="findings", title="Survey", markdown="b\n",
                           base_version=1)
        assert page_row(factory_home, survey["page_id"])[4] is None


async def test_a_coordinator_that_predates_the_pages_gets_them_with_its_first_save(
    api, factory_home, factory_work_item_project, add_factory_project, monkeypatch,
):
    """Its go made no pages and it never relaunched: the save makes the missing ones by the user, then saves as the
    new page's version 2, with no base version to read first."""
    beta = add_factory_project(name="beta")
    async with api as client, hooks(factory_home) as mcp:
        with monkeypatch.context() as patch:
            # The go of a build that made no pages.
            patch.setattr(launches, "create_project_pages_in_transaction", lambda **_: [])
            alpha_coord = await coordinator(client, factory_home, project_id=factory_work_item_project)
            beta_coord = await coordinator(client, factory_home, project_id=beta)
        assert page_ids(factory_home, project_id=factory_work_item_project) == {}
        assert await library_call(mcp, alpha_coord.token, "library_read", address="project:state") == "not_found"

        saved = await library_call(mcp, alpha_coord.token, "library_write", kind="state", title="State",
                                   markdown="## Open work items\n")
        pages = page_ids(factory_home, project_id=factory_work_item_project)
        assert saved == {"page_id": pages["state"], "version": 2, "concurrent_with": None}
        # Only the save that made the page needs no base version.
        missing = await library_call(mcp, alpha_coord.token, "library_write", kind="state", title="State", markdown="x")
        assert missing == {"error": "base_version_required", "head_version": 2, "page_id": pages["state"]}

        before = today()
        logged = await library_call(mcp, beta_coord.token, "library_write", kind="log", title="Log", markdown="First")
        beta_pages = page_ids(factory_home, project_id=beta)
        assert logged == {"page_id": beta_pages["log"], "version": 2, "concurrent_with": None}
        after = today()

    assert pages.keys() == beta_pages.keys() == TEMPLATE.keys()
    assert saves(factory_home, pages["state"]) == [(1, None, "user", OWNER), (2, 1, "session", alpha_coord.session_id)]
    assert _page_file(factory_home, pages["state"]).read_text() == "## Open work items\n"
    for kind in ("readme", "context", "log"):
        assert saves(factory_home, pages[kind]) == [(1, None, "user", OWNER)]
        assert _page_file(factory_home, pages[kind]).read_text() == TEMPLATE[kind][1]
    assert undated(_page_file(factory_home, beta_pages["log"]).read_text(), days={before, after}) == (
        "# Log\n\n**DAY** · First\n\n"
    )
    assert _page_file(factory_home, beta_pages["readme"]).read_text() == "# beta\n\nWhat this project is.\n"


async def test_project_addresses_read_the_project_pages_for_its_coordinator_alone(
    api, factory_home, factory_work_item_project,
):
    project_id = factory_work_item_project
    shared_context_off(factory_home, project_id=project_id)
    async with api as client, hooks(factory_home) as mcp:
        coord = await coordinator(client, factory_home, project_id=project_id)
        pages = page_ids(factory_home, project_id=project_id)
        for kind, (title, body) in TEMPLATE.items():
            read = await library_call(mcp, coord.token, "library_read", address=f"project:{kind}")
            assert read == {"page_id": pages[kind], "version": 1, "title": title, "markdown": body}
            # By page ID too.
            assert await library_call(mcp, coord.token, "library_read", address=f"library:{pages[kind]}") == read
        line = await library_call(mcp, coord.token, "library_read", address="project:context#L3")
        assert line["markdown"].splitlines()[:3] == ["1: ## Rules", "2: ", "3: ## People"]
        heading = await library_call(mcp, coord.token, "library_read", address="project:readme#doc-alpha")
        assert heading["markdown"] == TEMPLATE["readme"][1]
        for unknown in ("project:notes", "project:", "project:findings"):
            assert await library_call(mcp, coord.token, "library_read", address=unknown) == {
                "error": "invalid_argument", "kinds": ["readme", "context", "state", "log"],
            }
        assert await library_call(mcp, coord.token, "library_read", address="project:state#bad anchor") == (
            "invalid_argument"
        )
        # Only the bare form is the project's address.
        assert await library_call(mcp, coord.token, "library_read", address="library:project:state") == "not_found"

        builder = start_work_agent(factory_home, project_id=project_id)
        for address in ("project:state", "project:readme#L1", "project:notes", pages["state"], f"library:{pages['log']}"):
            assert await library_call(mcp, builder, "library_read", address=address) == "not_found", address
    assert factory_home.rows(sql="SELECT count(*) FROM factory_events WHERE kind = 'security.denied'") == [(0,)]


async def test_work_item_list_names_the_project_and_its_repositories(
    api, factory_home, factory_work_item_project, add_work_item_project_resources,
):
    async with api as client, hooks(factory_home) as mcp:
        coord = await coordinator(client, factory_home, project_id=factory_work_item_project)
        listed = await call(mcp, coord.token, "work_item_list")
        assert listed == {"work_items": [], "project": {"label": "alpha", "repositories": []}}
        add_work_item_project_resources(
            RepositoryResource(id="api", name="API", source_url="https://github.com/example/api", default_branch="main"),
            # A local folder is no repository, so the list leaves it out.
            LocalFolderResource(id="notes", name="Notes", path="/work/notes", computer_id="this-mac"),
            RepositoryResource(id="web", name="Web", source_url="https://github.com/example/web", default_branch="staging"),
            # A checkout with no remote and no default branch names neither.
            RepositoryResource(id="scratch", name="Scratch", source_url="/work/scratch", computer_id="this-mac",
                               default_branch=""),
        )
        listed = await call(mcp, coord.token, "work_item_list", state="done")
    assert listed["project"] == {"label": "alpha", "repositories": [
        {"resource_id": "api", "repo": "example/api", "base_branch": "main"},
        {"resource_id": "web", "repo": "example/web", "base_branch": "staging"},
        {"resource_id": "scratch", "repo": None, "base_branch": None},
    ]}


async def test_work_item_list_refuses_once_the_project_is_gone(api, factory_home, factory_work_item_project):
    async with api as client, hooks(factory_home) as mcp:
        coord = await coordinator(client, factory_home, project_id=factory_work_item_project)
        with get_engine(factory_home.db_uri).begin() as connection:
            connection.exec_driver_sql("DELETE FROM projects WHERE id = ?", (UUID(factory_work_item_project).hex,))
        assert await library_call(mcp, coord.token, "work_item_list") == "project_not_found"
