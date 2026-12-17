"""Every caller's save of each kind of page and read of each project page, in one project with three coordinators.

The callers are a coordinator that ended, an older coordinator that is still open, the current coordinator (the
project's newest open coordinator launch), a work item's agent and an agent started to update a page. The older
coordinator calls again once the current one ends, since it then keeps the pages. Each caller saves a page of every
kind with ``library_write`` and reads each of the four project pages by page ID and as ``project:<kind>``. Each call
must give its row's answer, a refused save must be audited, and no call may change a page it doesn't save."""

from dataclasses import dataclass
from typing import Literal

from tests.factory.test_factory_mcp import library_call
from tests.factory.test_project_notes_template import api  # noqa: F401
from tests.factory.test_project_notes_write_read import (
    coordinator, end_agent, hooks, page_ids, reopen, shared_context_off, start_work_agent,
)

PROJECT_KINDS = ("readme", "context", "state", "log")
TITLES = {"readme": "README", "context": "Context", "state": "State", "log": "Log"}
#: The kinds each caller saves. ``empty log`` is a Log entry of whitespace alone.
SAVED = (*PROJECT_KINDS, "findings", "plan", "empty log")
#: Callers that keep no project page: each save of one is refused and audited, and each read finds nothing.
OUTSIDERS = ("older open coordinator", "start work agent", "update grant agent")
KEEPERS = ("current coordinator", "older coordinator, now current")

Operation = Literal["save", "read by id", "read as project:<kind>"]


@dataclass(frozen=True)
class Cell:
    """One call's answer and what it changed."""

    caller: str
    operation: Operation
    kind: str
    #: ``ok`` for a save, ``ok:<kind>@<version>`` for a read, or the refusal's error.
    answer: str
    #: Whether the call added a ``security.denied`` event.
    audited: bool
    project_pages_changed: bool
    other_pages_changed: bool


def reads(caller: str, answer: str | dict[str, str]) -> list[Cell]:
    """Each read of ``caller``'s row: every project page by ID and as ``project:<kind>``, then a kind of page that is
    no project page and a kind that doesn't exist. ``answer`` maps each kind to its answer, or is one for all."""
    def of(kind: str) -> str:
        return answer if isinstance(answer, str) else answer[kind]

    cells = [Cell(caller, operation, kind, of(kind), False, False, False)
             for kind in PROJECT_KINDS for operation in ("read by id", "read as project:<kind>")]
    return cells + [Cell(caller, "read as project:<kind>", kind, of(kind), False, False, False)
                    for kind in ("findings", "bogus")]


def keeper(caller: str, *, version: int, own_pages_saved: bool) -> list[Cell]:
    """The row of the coordinator that keeps the pages, whose earlier saves left Context, State and Log at ``version``.
    ``own_pages_saved``: it saved its own findings and plan pages under these titles before it kept the project's,
    so a save without a base version refuses."""
    others = "base_version_required" if own_pages_saved else "ok"
    saves = [
        Cell(caller, "save", "readme", "not_your_page", True, False, False),
        *(Cell(caller, "save", kind, "ok", False, True, False) for kind in ("context", "state", "log")),
        *(Cell(caller, "save", kind, others, False, False, False) for kind in ("findings", "plan")),
        Cell(caller, "save", "empty log", "invalid_argument", False, False, False),
    ]
    read = {"readme": "ok:readme@1", **{kind: f"ok:{kind}@{version}" for kind in ("context", "state", "log")},
            "findings": "invalid_argument", "bogus": "invalid_argument"}
    return saves + reads(caller, read)


def outsider(caller: str) -> list[Cell]:
    refused = [Cell(caller, "save", kind, "not_your_page", True, False, False) for kind in (*PROJECT_KINDS, "empty log")]
    own = [Cell(caller, "save", kind, "ok", False, False, False) for kind in ("findings", "plan")]
    return refused[:4] + own + refused[4:] + reads(caller, "not_found")


def ended(caller: str) -> list[Cell]:
    return [Cell(caller, "save", kind, "unknown_session", False, False, False) for kind in SAVED] + reads(
        caller, "unknown_session")


EXPECTED = [
    *keeper("current coordinator", version=2, own_pages_saved=False),
    *ended("ended coordinator"),
    *(cell for caller in OUTSIDERS for cell in outsider(caller)),
    *keeper("older coordinator, now current", version=3, own_pages_saved=True),
]


def pages_as_they_stand(factory_home, project_id: str) -> list[tuple]:
    """Each version of every page in the project, and each page's title, writer, read mark and trash mark."""
    versions = factory_home.rows(
        sql="SELECT p.page_id, p.kind, v.version, v.sha256, v.actor FROM page_versions v "
            "JOIN library_pages p USING (page_id) WHERE p.project_id = ? ORDER BY p.page_id, v.version",
        parameters=(project_id,),
    )
    pages = factory_home.rows(
        sql="SELECT page_id, kind, title, writer_session_id, read_at, trashed_at FROM library_pages "
            "WHERE project_id = ? ORDER BY page_id",
        parameters=(project_id,),
    )
    return [*versions, *pages]


def changes(before: list[tuple], after: list[tuple], *, saved_page: str | None) -> tuple[bool, bool]:
    """Whether a project page changed, and whether any other page but ``saved_page``, the one the call saved, did."""
    def split(rows: list[tuple]) -> tuple[list[tuple], list[tuple]]:
        return ([row for row in rows if row[1] in PROJECT_KINDS],
                [row for row in rows if row[1] not in PROJECT_KINDS and row[0] != saved_page])

    (project_before, other_before), (project_after, other_after) = split(before), split(after)
    return project_before != project_after, other_before != other_after


def denied_count(factory_home) -> int:
    (count,), = factory_home.rows(sql="SELECT count(*) FROM factory_events WHERE kind = 'security.denied'",
                                  parameters=())
    return count


async def calls(mcp, factory_home, *, project_id: str, caller: str, token: str) -> list[Cell]:
    """``caller``'s row: a save of each kind, then each read."""
    cells = []

    async def call(operation: Operation, kind: str, tool: str, arguments: dict) -> None:
        before, denied_before = pages_as_they_stand(factory_home, project_id), denied_count(factory_home)
        answer = await library_call(mcp, token, tool, **arguments)
        saved_page = answer.get("page_id") if isinstance(answer, dict) and operation == "save" else None
        project_changed, other_changed = changes(before, pages_as_they_stand(factory_home, project_id),
                                                 saved_page=saved_page)
        if isinstance(answer, str):
            outcome = answer
        elif "error" in answer:
            outcome = answer["error"]
        elif operation == "save":
            outcome = "ok"
        else:
            kind_of = {page_id: kind for kind, page_id in page_ids(factory_home, project_id=project_id).items()}
            outcome = f"ok:{kind_of.get(answer['page_id'], 'other')}@{answer['version']}"
        cells.append(Cell(caller, operation, kind, outcome, denied_count(factory_home) > denied_before,
                          project_changed, other_changed))

    for kind in SAVED:
        saved = "log" if kind == "empty log" else kind
        arguments = {"kind": saved, "title": TITLES.get(saved, f"Matrix {saved}"),
                     "markdown": "  \n" if kind == "empty log" else f"matrix {caller} {kind}\n"}
        if saved in PROJECT_KINDS:
            (head,), = factory_home.rows(sql="SELECT head_version FROM library_pages WHERE page_id = ?",
                                         parameters=(page_ids(factory_home, project_id=project_id)[saved],))
            arguments["base_version"] = head
        await call("save", kind, "library_write", arguments)
    pages = page_ids(factory_home, project_id=project_id)
    for kind in PROJECT_KINDS:
        await call("read by id", kind, "library_read", {"address": pages[kind]})
        await call("read as project:<kind>", kind, "library_read", {"address": f"project:{kind}"})
    for kind in ("findings", "bogus"):
        await call("read as project:<kind>", kind, "library_read", {"address": f"project:{kind}"})
    return cells


async def test_each_caller_saves_and_reads_the_project_pages_as_its_row_says(
    api, factory_home, factory_work_item_project,  # noqa: F811
):
    project_id = factory_work_item_project
    shared_context_off(factory_home, project_id=project_id)
    async with api as client, hooks(factory_home) as mcp:
        gone = await coordinator(client, factory_home, project_id=project_id)
        await end_agent(client, gone)
        first = await coordinator(client, factory_home, project_id=project_id)
        await end_agent(client, first)
        older = await coordinator(client, factory_home, project_id=project_id)
        # Reopened while the older one runs, the first holds the newest open launch and keeps the pages.
        current = await reopen(client, factory_home, first, project_id=project_id)
        granted = await library_call(mcp, current.token, "library_write", kind="findings", title="Granted",
                                     markdown="A page the updater may update.\n")
        assert "error" not in granted, granted
        callers = {
            "current coordinator": current.token, "ended coordinator": gone.token,
            "older open coordinator": older.token,
            "start work agent": start_work_agent(factory_home, project_id=project_id),
            "update grant agent": start_work_agent(factory_home, project_id=project_id,
                                                   text=f"Update library:{granted['page_id']}",
                                                   update_page_id=granted["page_id"]),
        }
        cells = []
        for caller, token in callers.items():
            cells += await calls(mcp, factory_home, project_id=project_id, caller=caller, token=token)
        # Once the current coordinator ends, the older one holds the newest open launch and keeps the pages.
        await end_agent(client, current)
        cells += await calls(mcp, factory_home, project_id=project_id, caller="older coordinator, now current",
                             token=older.token)
    assert len(cells) == 102
    assert cells == EXPECTED
    assert set(page_ids(factory_home, project_id=project_id)) == set(PROJECT_KINDS)
