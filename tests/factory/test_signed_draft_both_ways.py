"""Which Plan drafts open a sign-off, and what the work item's description holds after the person signs one off,
both ways, cell by cell.

A cell is one draft that Start work sends with its sign-off (``DRAFTS``): drafts of 8,192 characters, the base's
bound, and of 8,193, 9,000, 65,536 and 65,537 characters, and a draft with a credential-shaped line. Each cell starts
Start work on a fresh work item (``running``), sends the draft with ``step_done`` over MCP, and, when a sign-off
opened, signs it off through the window's answer route. Its outcome (``DraftOutcome``) is the refusal ``step_done``
answered, how the sign-off showed the draft, what the description held after the submission and after the Sign
off, and how many versions the description holds at the end. The description's texts name the work item's first
description, the draft and the text the sign-off showed by placeholders, so the fixture stays small.

The module imports only what 62c673035 had, so the same cells run at the base and at the head. Run in an export of
62c673035 as a test file, with SIGNED_DRAFT_BOTH_WAYS_CAPTURE naming the fixture's path and
SIGNED_DRAFT_BOTH_WAYS_COMMIT the commit, ``test_capture_signed_drafts`` runs every cell and writes
fixtures/signed_draft_both_ways_62c673035.json. ``test_the_head_changes_only_the_expected_cells`` compares that
column with the head's (``HEAD``), which ``test_each_draft_at_the_head`` measures.
"""

import json
import os
from pathlib import Path

import pytest
from pydantic import BaseModel, ConfigDict
from sqlmodel import col, select

from cowork.factory.models import AskRow
from cowork.factory.write_path import read_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.test_handoffs import running

caller = mcp.caller
api = start_box.api

BASE_COMMIT = "62c673035"
FIXTURE = Path(__file__).parent / "fixtures" / f"signed_draft_both_ways_{BASE_COMMIT}.json"
#: The capture's settings: the fixture's path, and the commit the run is at.
CAPTURE_PATH_VAR = "SIGNED_DRAFT_BOTH_WAYS_CAPTURE"
CAPTURE_COMMIT_VAR = "SIGNED_DRAFT_BOTH_WAYS_COMMIT"

SENTENCE = "Check the upload client's retry path and the tests that cover it.\n"


def draft_of(size: int) -> str:
    """A draft of ``size`` characters that no redaction changes."""
    text = "## Draft\n\n" + SENTENCE * (size // len(SENTENCE) + 1)
    return text[:size - 1] + "."


#: Each cell's draft by the cell's name.
DRAFTS: dict[str, str] = {
    "8,192 characters": draft_of(8_192),
    "8,193 characters": draft_of(8_193),
    "9,000 characters": draft_of(9_000),
    "65,536 characters": draft_of(65_536),
    "65,537 characters": draft_of(65_537),
    "a credential-shaped line": "Deploy with the service account.\n\nAPI_KEY=sample-value\n",
}


class DraftOutcome(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The refusal ``step_done`` answered, or None when it took the draft.
    refused: str | None = None
    #: How the sign-off showed the draft: ``whole``, ``cut to N characters``, ``changed``, or None when no sign-off
    #: opened.
    shown: str | None = None
    #: The description after the submission, with placeholders.
    after_submission: str
    #: The answer route's status and refusal reason for the Sign off, or None when no sign-off opened.
    sign_off: str | None = None
    #: The description after the Sign off, with placeholders, or None when no sign-off opened.
    after_sign_off: str | None = None
    #: The versions the description holds at the end.
    versions: int


def _head_markdown(factory_home, page_id: str) -> tuple[str, int]:
    """The description's head text and its version."""
    (body, version), = factory_home.rows(sql="""
        SELECT b.body, p.head_version FROM library_pages p
        JOIN page_versions v ON v.page_id = p.page_id AND v.version = p.head_version
        JOIN page_blobs b ON b.sha256 = v.sha256
        WHERE p.page_id = ?""", parameters=(page_id,))
    return body.decode("utf-8"), version


def _placed(text: str, *, description: str, draft: str, shown: str | None) -> str:
    """``text`` with the draft, the text the sign-off showed and the first description each named by a placeholder."""
    for value, name in ((draft, "<draft>"), (shown, "<shown>"), (description, "<description>")):
        if value:
            text = text.replace(value, name)
    return text


def _shown(*, summary: str, draft: str) -> str:
    if summary == draft:
        return "whole"
    if draft.startswith(summary):
        return f"cut to {len(summary):,} characters"
    return "changed"


async def run_cell(*, caller, project: str, web, factory_home, draft: str) -> DraftOutcome:
    item, scope, _, token, client = running(caller, project)
    description, _ = _head_markdown(factory_home, item.notes_page_id)
    answered = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=draft)
    refused = answered if isinstance(answered, str) else None
    with read_transaction(db_uri=scope.db_uri) as db:
        gate = db.exec(select(AskRow).where(
            AskRow.work_item_id == item.id, AskRow.kind == "sign_off", AskRow.state == "open",
        ).order_by(col(AskRow.opened_seq))).first()
    shown = None if gate is None else gate.summary
    submitted, _ = _head_markdown(factory_home, item.notes_page_id)
    sign_off = after_sign_off = None
    if gate is not None:
        signed = await web.post(f"/api/v1/factory/asks/{gate.ask_id}/answer", headers=start_box.START,
                                json={"decision": "sign_off", "opened_seq": gate.opened_seq})
        sign_off = str(signed.status_code) if signed.status_code == 200 else f"{signed.status_code} {signed.text}"
        after, _ = _head_markdown(factory_home, item.notes_page_id)
        after_sign_off = _placed(after, description=description, draft=draft, shown=shown)
    _, versions = _head_markdown(factory_home, item.notes_page_id)
    return DraftOutcome(
        refused=refused, shown=None if shown is None else _shown(summary=shown, draft=draft),
        after_submission=_placed(submitted, description=description, draft=draft, shown=shown),
        sign_off=sign_off, after_sign_off=after_sign_off, versions=versions,
    )


@pytest.mark.skipif(CAPTURE_PATH_VAR not in os.environ, reason=f"captures the fixture only with {CAPTURE_PATH_VAR} set")
async def test_capture_signed_drafts(caller, api, factory_work_item_project, factory_home):
    async with api as web:
        cells = {
            name: (await run_cell(caller=caller, project=factory_work_item_project, web=web, factory_home=factory_home,
                                  draft=draft)).model_dump(exclude_defaults=True)
            for name, draft in DRAFTS.items()
        }
    column = {"commit": os.environ[CAPTURE_COMMIT_VAR], "cells": cells}
    Path(os.environ[CAPTURE_PATH_VAR]).write_text(json.dumps(column, indent=1) + "\n", encoding="utf-8")


#: The refusal's first sentence, which names the bound and the rule on credential-shaped text.
_RULE = ("draft_not_shown_in_full: Keep the draft within 65,536 characters and leave credential-shaped name: value or "
         "name=value text out of it.")
_SIGNED = DraftOutcome(
    shown="whole", after_submission="<description>", sign_off="200", after_sign_off="<draft>", versions=2,
)
#: Each cell's outcome at the head. Submitting writes nothing to the description; the Sign off saves the whole draft
#: as its next version. A draft the sign-off can't show whole opens nothing, and the refusal says why.
HEAD: dict[str, DraftOutcome] = {
    "8,192 characters": _SIGNED,
    "8,193 characters": _SIGNED,
    "9,000 characters": _SIGNED,
    "65,536 characters": _SIGNED,
    "65,537 characters": DraftOutcome(
        refused=f"{_RULE} This draft holds 65,537 characters.", after_submission="<description>", versions=1,
    ),
    "a credential-shaped line": DraftOutcome(
        refused=(f"{_RULE} Line 3 holds credential-shaped text after `API_KEY`, which the sign-off would hide. "
                 "Rephrase that line so no value follows a name."),
        after_submission="<description>", versions=1,
    ),
}
#: Each cell whose outcome differs from the base's, with the reason. The capture's column is the measure: a reason
#: here that the column contradicts is corrected to the column, never the other way round.
EXPECTED: dict[str, str] = {
    "8,192 characters": "The base saved the draft under a Plan draft heading when Start work submitted it; the head "
                        "saves it as the whole description when the person signs it off.",
    **dict.fromkeys(
        ("8,193 characters", "9,000 characters", "65,536 characters"),
        "The base refused a draft past its 8,192-character bound; the head shows the whole draft and saves it "
        "as the whole description when the person signs it off.",
    ),
    "65,537 characters": "Both refuse; the head's refusal states the 65,536-character bound and the draft's length.",
    "a credential-shaped line": "Both refuse; the head's refusal names the line and the name before the value.",
}


@pytest.mark.parametrize("name", DRAFTS)
async def test_each_draft_at_the_head(caller, api, factory_work_item_project, factory_home, name):
    async with api as web:
        outcome = await run_cell(caller=caller, project=factory_work_item_project, web=web, factory_home=factory_home,
                                 draft=DRAFTS[name])
    assert outcome == HEAD[name]


def test_the_head_changes_only_the_expected_cells():
    assert FIXTURE.exists(), (
        f"Capture the base column first: in an export of {BASE_COMMIT}, copy this file to tests/factory/ and run it "
        f"with {CAPTURE_PATH_VAR}={FIXTURE} and {CAPTURE_COMMIT_VAR}={BASE_COMMIT}."
    )
    base = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert base["commit"] == BASE_COMMIT
    assert set(base["cells"]) == set(DRAFTS)
    outcomes = {name: DraftOutcome.model_validate(cell) for name, cell in base["cells"].items()}
    changed = {name: (outcomes[name], HEAD[name]) for name in DRAFTS if outcomes[name] != HEAD[name]}
    assert sorted(changed) == sorted(EXPECTED), changed
    # The bar: the head refuses no draft the base took.
    assert [name for name in DRAFTS if outcomes[name].refused is None and HEAD[name].refused is not None] == []
