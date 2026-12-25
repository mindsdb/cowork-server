"""The Start texts of the source titles' both-ways table (test_source_titles_both_ways.py), and the run that records
what each one makes.

Each cell is one text a person types or pastes into New work item, clicked through the Start route as the window
clicks it, and clicked again when the first click stops on ids that can't be linked. ``links`` is the label: the
tickets, issues and PRs a person would say the work item is about, which no code decided.

This module runs unchanged at the base, so it imports nothing the change adds. To capture a base, export the commit
with ``git archive``, copy this file and start_providers.py into its tests/factory, and run this file there as a test
file with SOURCE_TITLES_BOTH_WAYS_CAPTURE naming the fixture's path and SOURCE_TITLES_BOTH_WAYS_COMMIT the full commit.
"""

import os
from pathlib import Path
from uuid import uuid4

import cowork
from pydantic import BaseModel

from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH
from cowork.factory.start_box import FactoryStartRequest
from cowork.factory.work_items import get_work_item
from tests.factory.start_providers import PR_NUMBER, REPOSITORY, WORKSPACE, connect_project
from tests.factory.test_launch_go import OWNER
from tests.factory.test_start_box import START, api, body  # noqa: F401 - api and body are fixtures

CAPTURE_VAR = "SOURCE_TITLES_BOTH_WAYS_CAPTURE"
COMMIT_VAR = "SOURCE_TITLES_BOTH_WAYS_COMMIT"
TICKET = f"{WORKSPACE}/ENG-1234/export-drops-empty-rows"
ISSUE = f"https://github.com/{REPOSITORY}/issues/7"
PR = f"https://github.com/{REPOSITORY}/pull/{PR_NUMBER}"
ISSUE_REF, PR_REF = f"{REPOSITORY}#7", f"{REPOSITORY}#{PR_NUMBER}"


class Cell(BaseModel):
    text: str
    #: What a person would say the work item is about, in the order it should be linked.
    links: tuple[str, ...] = ()
    #: The ids a person would call wrong, since they name no ticket.
    wrong_ids: tuple[str, ...] = ()
    kind: str = "small_fix"


CELLS = (
    # A pasted link, alone and beside words.
    Cell(text=TICKET, links=("ENG-1234",)),
    Cell(text=f"{TICKET}\n\nContinue this ticket from a stopped session. Read its report first.", links=("ENG-1234",)),
    Cell(text=f"Pick this up and keep the old CSV format: {TICKET}", links=("ENG-1234",)),
    Cell(text=f"[ENG-1234 Export drops empty rows]({TICKET})", links=("ENG-1234",)),
    Cell(text=ISSUE, links=(ISSUE_REF,)),
    Cell(text=f"{ISSUE}\nOnly the UTF-16 half. Leave the rest.", links=(ISSUE_REF,)),
    Cell(text=PR, links=(PR_REF,), kind="pr_review"),
    Cell(text=f"{PR}\nLook hard at the redirect's allow list.", links=(PR_REF,), kind="pr_review"),
    Cell(text=PR, links=(PR_REF,), kind="pr_fix"),
    Cell(text=f"{TICKET}\n{ISSUE}", links=("ENG-1234", ISSUE_REF)),
    Cell(text=f"{ISSUE}\n{TICKET}", links=(ISSUE_REF, "ENG-1234")),
    # A bare id, as people type it.
    Cell(text="ENG-1234", links=("ENG-1234",)),
    Cell(text="eng-1234", links=("ENG-1234",)),
    Cell(text="Fix ENG-1234", links=("ENG-1234",)),
    Cell(text="Fix ENG-1234 before the release.", links=("ENG-1234",)),
    Cell(text="ENG-1234: the export drops empty rows", links=("ENG-1234",)),
    Cell(text="**ENG-1234** the export drops empty rows", links=("ENG-1234",)),
    Cell(text="Work on ENG-1234. Keep the public API as it is and add a test for the last row.", links=("ENG-1234",)),
    Cell(text="The export drops empty rows.\n\nTicket: ENG-1234", links=("ENG-1234",)),
    Cell(text="The export drops empty rows.\n\nENG-1234", links=("ENG-1234",)),
    Cell(text="ENG-1234\nENG-1235", links=("ENG-1234", "ENG-1235")),
    Cell(text="Fix ENG-1234 and ENG-1235", links=("ENG-1234", "ENG-1235")),
    Cell(text="work on eng-1234", links=("ENG-1234",)),
    Cell(text=f"ENG-1234 {TICKET}", links=("ENG-1234",)),
    Cell(text="Decode UTF-8 and UTF-16 the same way for ENG-1234", links=("ENG-1234",)),
    Cell(text="Fix ENG-1234.\n\nRelated:\n- ENG-9", links=("ENG-1234",)),
    Cell(text="ENG-1234\n\nIt broke when ENG-9 landed.", links=("ENG-1234",)),
    # Ids that name no ticket.
    Cell(text="ENG-99999", wrong_ids=("ENG-99999",)),
    Cell(text="Fix ENG-99999 before the release", wrong_ids=("ENG-99999",)),
    Cell(text="OPS-77", wrong_ids=("OPS-77",)),
    Cell(text="ENG-1234\nENG-99999", links=("ENG-1234",), wrong_ids=("ENG-99999",)),
    # Words that look like ids.
    Cell(text="Decode UTF-8 file names in the importer"),
    Cell(text="Replace SHA-1 with SHA-256 in the upload check"),
    Cell(text="Write every date as ISO-8601"),
    Cell(text="Move the summary step to GPT-5"),
    Cell(text="Patch CVE-2026-1234 in the image parser"),
    Cell(text="Rebase feat/ENG-1234-export on factory-m0 and fix the conflicts"),
    Cell(text="Rename the `ENG-1234` fixture to `ENG-1`"),
    Cell(text="Find why this fails:\n```\nERROR sync ENG-1234 timed out\n```"),
    Cell(text="Write the release notes from this log:\na1b2c3 fix: rows (ENG-1234)\nd4e5f6 feat: retry (ENG-1235)"),
    Cell(text="The HTTP-404 page shows no way back"),
    # A ticket named only in passing.
    Cell(text="Add CSV export, the same way ENG-9 did it for JSON"),
    Cell(text="Follow-up to ENG-9: the export also needs a header row"),
    Cell(text="Revert what ENG-1235 changed in the retry loop"),
    Cell(text=f"{TICKET}\nIt broke when ENG-9 landed.", links=("ENG-1234",)),
    Cell(text="Build the CSV export. Out of scope: ENG-9"),
    # No source at all.
    Cell(text="The export drops empty rows. It started on Monday."),
    Cell(text="Add a dark mode toggle to Settings"),
    Cell(text="Why does the sync job run twice?", kind="general"),
    Cell(text="![ENG-1234 screenshot](../images/a.png)\nThe button overlaps the title"),
    Cell(text="See https://example.com/ENG-1234 for the old behavior and restore it"),
)


class CellOutcome(BaseModel):
    text: str
    kind: str
    #: Each id the first click said it can't link, as "ref/result". Empty when the first click made the work item.
    stopped_on: list[str]
    links: list[str]
    title: str


class CellOutcomes(BaseModel):
    commit: str
    outcomes: list[CellOutcome]


async def run_cells(*, api, body, db_uri: str) -> list[CellOutcome]:  # noqa: F811
    outcomes = []
    names_ids = "shown_ticket_refs" in FactoryStartRequest.model_fields
    for cell in CELLS:
        request = {**body, "coordinator_prepares": True, "text": cell.text, "work_kind": cell.kind}
        stopped_on: list[str] = []
        for shown in ([], None):
            fields = {"shown_ticket_refs": [each.split("/")[0] for each in stopped_on]} if names_ids else {}
            response = await api.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
                **request, **fields, "request_id": str(uuid4())})
            if response.status_code == 201:
                break
            assert shown is not None and response.json().get("reason") == "tickets_unlinked", (cell.text, response.text)
            stopped_on = [f"{ticket['ref']}/{ticket['result']}" for ticket in response.json()["tickets"]]
        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=response.json()["id"])
        outcomes.append(CellOutcome(text=cell.text, kind=cell.kind, stopped_on=stopped_on, title=item.title,
                                    links=[source.ref for source in item.sources]))
    return outcomes


async def test_capture(api, body, factory_home, factory_work_item_project, monkeypatch):  # noqa: F811
    path = os.environ[CAPTURE_VAR]
    assert Path(cowork.__file__).is_relative_to(Path(__file__).parents[2]), "this run imports another checkout's cowork"
    connect_project(monkeypatch=monkeypatch, db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    outcomes = await run_cells(api=api, body=body, db_uri=factory_home.db_uri)
    Path(path).write_text(
        CellOutcomes(commit=os.environ[COMMIT_VAR], outcomes=outcomes).model_dump_json(indent=1) + "\n", encoding="utf-8")
