"""Findings pages from before the first stage was called Scope take today's headings once."""

import logging
from datetime import UTC, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.factory import library, scope_headings, start
from cowork.factory.findings_document import SCOPE_HEADINGS_RECEIPT, findings_page_id, passage_writer
from cowork.factory.findings_section import with_scope_headings
from cowork.factory.library_contracts import Anchor
from cowork.factory.models import FactoryFindingsHandoff, LibraryPageRow, PageVersionRow
from cowork.factory.scope_headings import rename_scope_headings_at_start
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, join_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_work_items

store = test_work_items.store

DRAFT = "## Story\n\nKeep both columns.\n\n## Scope\n\nOnly the export."
QUOTED = "> ## Story\n> \n> Keep both columns.\n> \n> ## Scope\n> \n> Only the export."


@pytest.fixture
def pages(store, monkeypatch):
    """Work items whose findings pages the code from before the rename wrote, and today's reads and sign-offs."""
    scope, project = store
    uri = scope["db_uri"]

    def sign(item, draft, key):
        with write_transaction(db_uri=uri) as db:
            library.save_findings_plan(
                session=db, item=item, signed_plan=draft, session_id="start_work", at=datetime.now(UTC), sign_off_id=key,
            )

    def report(item, stage, markdown, session=None):
        session = session or stage
        join_work_item(**scope, work_item_id=item.id, session_id=session)
        head = read(item)
        library.write_page(
            **scope, project_id=project, session_id=session, work_item_id=item.id, flow_agent=stage, harness="anton",
            kind="findings", title=head.title, page_id=head.page_id, base_version=head.version, markdown=markdown,
        )

    def older(*, title="Check the export", draft=DRAFT, finding="Read both columns.", session="start_work"):
        with monkeypatch.context() as before:
            before.setattr(library, "SCOPE_HEADING", "## Signed plan")
            before.setattr(library, "_MANAGED_FINDINGS", {"## Signed plan", "## Change log"})
            before.setitem(library.FLOW_AGENT_LABELS, "start_work", "Plan")
            before.setattr(library, "rename_scope_headings", lambda **_: None)
            item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title=title))
            report(item, "start_work", f"## Findings\n\n### Plan\n\n{finding}\n", session=session)
            sign(item, draft, "plan:first")
        with write_transaction(db_uri=uri) as db:
            db.delete(db.get(FactoryFindingsHandoff, (findings_page_id(item.id), SCOPE_HEADINGS_RECEIPT)))
        assert "## Signed plan" in read(item).body_markdown and "### Plan" in read(item).body_markdown
        return item

    def read(item):
        return library.get_page(**scope, page_id=findings_page_id(item.id))

    def edit(item, markdown):
        head = read(item)
        library.save_page_version(**scope, page_id=head.page_id, base_version=head.version, markdown=markdown,
                                  summary=None, save_id=str(uuid4()))

    def row(item):
        with read_transaction(db_uri=uri) as db:
            page = db.get(LibraryPageRow, findings_page_id(item.id))
            receipt = db.get(FactoryFindingsHandoff, (page.page_id, SCOPE_HEADINGS_RECEIPT))
            return SimpleNamespace(updated_at=page.updated_at, receipt=receipt and receipt.model_dump(),
                                   path=library.page_file_path(session=db, page=page))

    return SimpleNamespace(uri=uri, scope=scope, older=older, sign=sign, report=report, read=read, edit=edit, row=row,
                           start=lambda: rename_scope_headings_at_start(db_uri=uri))


def test_a_second_sign_off_after_the_pass_leaves_one_draft(pages):
    item = pages.older()
    before = pages.row(item)
    pages.start()
    text = pages.read(item).body_markdown
    assert f"## Scope\n\n{QUOTED}\n" in text
    assert "### Scope\n\nRead both columns." in text
    assert "Signed plan" not in text and "### Plan" not in text
    # The rename is no one's work on the page, so the Library's order holds.
    assert pages.row(item).updated_at == before.updated_at
    with read_transaction(db_uri=pages.uri) as db:
        saved = db.exec(select(PageVersionRow).where(
            PageVersionRow.page_id == findings_page_id(item.id)).order_by(PageVersionRow.version.desc())).first()
        assert saved.actor["kind"] == "auto" and saved.version == pages.row(item).receipt["signed_plan_version"]

    pages.sign(item, "Only the new draft.", "plan:second")
    text = pages.read(item).body_markdown
    assert text.count("\n## Scope\n") == 1
    assert "> Only the new draft." in text and "Keep both columns." not in text
    assert "Earlier scope notes" not in text


def test_a_draft_the_person_edited_stays_beside_the_next_one(pages):
    item = pages.older()
    pages.edit(item, pages.read(item).body_markdown.replace("> Keep both columns.", "> Keep three columns."))
    pages.start()
    assert pages.row(item).receipt["signed_plan_version"] is None
    pages.sign(item, "Only the new draft.", "plan:second")
    text = pages.read(item).body_markdown
    assert text.count("\n## Scope\n") == 1
    assert "> Only the new draft." in text and "> Keep three columns." in text
    assert "**Earlier scope notes**" in text


def test_an_edit_made_in_the_file_is_kept_as_its_own_version(pages):
    item = pages.older()
    path = pages.row(item).path
    head = pages.read(item).version
    path.write_text(path.read_text() + "\nWritten in an editor.\n")
    pages.start()
    after = pages.read(item)
    assert after.version == head + 2
    assert "Written in an editor." in after.body_markdown and "## Signed plan" not in after.body_markdown


def test_a_second_start_and_a_new_page_change_nothing(pages, store):
    scope, project = store
    item = pages.older()
    fresh = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="New"))
    own = "\n## Findings\n\n### Plan\n\nThe rollout.\n"
    pages.edit(fresh, pages.read(fresh).body_markdown + own)
    pages.start()
    versions = pages.read(item).version, pages.read(fresh).version
    pages.start()
    assert (pages.read(item).version, pages.read(fresh).version) == versions
    assert own in pages.read(fresh).body_markdown


def test_an_unreadable_page_waits_and_its_next_sign_off_renames_it_first(pages, caplog):
    unreadable, other = pages.older(title="Unreadable"), pages.older(title="Other", session="other")
    path = pages.row(unreadable).path
    path.chmod(0)
    try:
        with caplog.at_level(logging.WARNING, logger=scope_headings.logger.name):
            pages.start()
    finally:
        path.chmod(0o644)
    warned, = [record for record in caplog.records if record.name == scope_headings.logger.name]
    assert (warned.page_id, warned.reason) == (findings_page_id(unreadable.id), "page_file_unreadable")
    assert pages.row(unreadable).receipt is None
    assert "## Signed plan" not in pages.read(other).body_markdown

    # Without the rename here, the next start would move this draft to "Scope notes" and show the old one as signed.
    pages.sign(unreadable, "Only the new draft.", "plan:second")
    pages.start()
    text = pages.read(unreadable).body_markdown
    assert text.count("\n## Scope\n") == 1 and "Scope notes" not in text and "Signed plan" not in text
    assert "> Only the new draft." in text and "Keep both columns." not in text


def test_the_sidecars_start_renames_a_work_items_page_and_no_other(pages, store):
    scope, project = store
    item = pages.older()
    own = library.write_page(
        **scope, project_id=project, session_id="alone", work_item_id=None, flow_agent=None, harness="anton",
        kind="findings", title="Rollout", page_id=None, base_version=None,
        markdown="# Rollout\n\n## Signed plan\n\nThe lease.\n",
    )
    start.after_public_migrations(db_uri=pages.uri)
    assert "## Signed plan" not in pages.read(item).body_markdown
    kept = library.get_page(**scope, page_id=own.page_id)
    assert (kept.version, "## Signed plan" in kept.body_markdown) == (1, True)


def test_an_archived_page_holds_the_new_headings_when_it_is_restored(pages):
    item = pages.older()
    page_id = findings_page_id(item.id)
    library.trash_page(**pages.scope, page_id=page_id)
    pages.start()
    library.restore_trashed_page(**pages.scope, page_id=page_id)
    assert "## Signed plan" not in pages.read(item).body_markdown
    assert "## Signed plan" not in pages.row(item).path.read_text()


def test_a_note_on_an_older_passage_reaches_its_writer(pages):
    item = pages.older(finding="Passed.\n\n## Scope\n\nThe page's own.", draft="Keep both columns.")
    pages.start()
    pages.report(item, "build", "## Findings\n\n### Build\n\nPassed.\n")
    head = pages.read(item)
    lines = head.body_markdown.splitlines()

    def writer(heading, text="Passed.", mark=""):
        line = lines.index(mark + text, lines.index(heading)) + 1
        anchor = Anchor(page_id=head.page_id, version=head.version, block_line=line, quote=text, prefix="", suffix="")
        with read_transaction(db_uri=pages.uri) as db:
            return passage_writer(session=db, page=db.get(LibraryPageRow, head.page_id), anchor=anchor)

    assert writer("### Scope") == "start_work"
    assert writer("### Build") == "build"
    assert writer("## Scope", "Keep both columns.", mark="> ") == "start_work"
    assert writer("## Scope notes", "The page's own.") == "start_work"


@pytest.mark.parametrize("before, after", [
    pytest.param("## Signed plan\n\n> A\n", "## Scope\n\n> A\n", id="plain"),
    pytest.param("## **Signed plan** ##\r\n\r\n> A\r\n", "## Scope\r\n\r\n> A\r\n", id="styled-crlf"),
    pytest.param("Signed plan\n---\n\n> A\n", "Scope\n---\n\n> A\n", id="underlined"),
    pytest.param("## Scope\n\nMine.\n\n## Signed plan\n\n> A\n", "## Scope notes\n\nMine.\n\n## Scope\n\n> A\n", id="own-scope"),
    pytest.param("## Findings\n\n### Plan\n\nRead.\n", "## Findings\n\n### Scope\n\nRead.\n", id="stage"),
    pytest.param("## How I checked\n\n### Plan\n\nRan it.\n", "## How I checked\n\n### Scope\n\nRan it.\n", id="stage-checks"),
])
def test_headings_rename_and_the_rest_keeps_its_bytes(before, after):
    assert with_scope_headings(before) == after
    assert with_scope_headings("Lead.\n\n" + before + "\n## Rollout\n\nLast") == "Lead.\n\n" + after + "\n## Rollout\n\nLast"


@pytest.mark.parametrize("text", [
    pytest.param("> ## Signed plan\n> ### Plan\n", id="quote"),
    pytest.param("## Findings\n\n~~~md\n## Signed plan\n### Plan\n~~~\n", id="fence"),
    pytest.param("## Findings\n\n<!--\n## Signed plan\n### Plan\n-->\n", id="comment"),
    pytest.param("---\n## Signed plan\n---\n", id="front-matter"),
    pytest.param("## Rollout\n\n### Plan\n\nTuesday.\n", id="another-section"),
    pytest.param("## Findings\n\n#### Plan\n\nThe signed plan, and Plan.\n", id="text-and-deeper-heading"),
    pytest.param("## Change log\n\n**2026-12-23 11:20** · Plan: Ready.\n", id="log"),
])
def test_the_word_elsewhere_stays(text):
    assert with_scope_headings(text) == text
