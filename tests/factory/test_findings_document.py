"""One work item owns its Library document throughout the stages and retries."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.factory import library
from cowork.factory.findings_document import findings_page_id
from cowork.factory.models import LibraryPageRow, PageVersionRow
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, join_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_work_items

store = test_work_items.store


def test_stages_edit_one_document_and_another_items_member_cannot_write_it(store):
    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="A shared record"))
    other = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Elsewhere"))
    page_id = findings_page_id(item.id)
    for stage in ("start_work", "build", "review"):
        join_work_item(**scope, work_item_id=item.id, session_id=stage)
    join_work_item(**scope, work_item_id=other.id, session_id="other")

    def read(session):
        return library.get_agent_page(
            **scope, project_id=project, page_id=page_id, session_id=session, work_item_id=item.id, coordinator=False,
        )

    def write(stage, version, text, session=None):
        return library.write_page(
            **scope, project_id=project, session_id=session or stage, work_item_id=item.id,
            flow_agent=stage, kind="findings", harness="claude_code", title=f"{stage} report",
            markdown=text, base_version=version, page_id=page_id,
        )

    for stage in ("start_work", "build", "review"):
        head = read(stage)
        write(stage, head.version, head.body_markdown + f"\nFinding by {stage}.\n")
    with pytest.raises(library.LibraryError, match="base_version_stale"):
        write("build", head.version, "An edit based on the previous version")
    with pytest.raises(library.LibraryError, match="not_your_page"):
        write("build", read("build").version, "unrelated edit", session="other")
    with pytest.raises(library.LibraryError, match="not_found"):
        read("other")

    assert all(f"Finding by {stage}." in read("build").body_markdown for stage in ("start_work", "build", "review"))
    with read_transaction(db_uri=scope["db_uri"]) as db:
        assert db.exec(select(LibraryPageRow.page_id).where(
            LibraryPageRow.work_item_id == item.id, LibraryPageRow.kind == "findings",
        )).all() == [page_id]
        versions = db.exec(select(PageVersionRow).where(
            PageVersionRow.page_id == page_id,
        ).order_by(PageVersionRow.version)).all()
        assert [v.actor["id"] for v in versions if v.actor["kind"] == "session"] == ["start_work", "build", "review"]


def test_signed_plan_auto_and_three_handoffs_survive_duplicate_delivery(store):
    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Update the guide"))
    instant = datetime.now(UTC)
    page_id = findings_page_id(item.id)
    signed = "## Story\n\nThe signed draft.\n\n## Decisions\n\nA heading inside the plan."
    for _ in range(2):
        with write_transaction(db_uri=scope["db_uri"]) as db:
            assert library.save_findings_plan(
                session=db, item=item, signed_plan=signed, session_id="plan-session", at=instant,
                sign_off_id="plan:accepted",
            ) == page_id
    with write_transaction(db_uri=scope["db_uri"]) as db:
        library.append_auto_decision(
            session=db, item=item, line="Used the short path because the checks passed.", summary="Auto picked", at=instant,
        )
    for stage in ("start_work", "build", "review"):
        for _ in range(2):
            with write_transaction(db_uri=scope["db_uri"]) as db:
                assert library.append_findings_handoff(
                    session=db, item=item, stage=stage, handoff_id=f"handoff:{stage}", summary=f"Finished {stage.replace('_', ' ')}",
                    signed_plan=None, session_id=stage, at=instant,
                ) == page_id
    text = library.get_page(**scope, page_id=page_id).body_markdown
    assert text.count("The signed draft.") == 1
    assert "\n> ## Decisions\n" in text
    assert text.count("Used the short path because the checks passed.") == 1
    changes = text.split("\n## Change log\n", 1)[1]
    assert changes.count("Finished ") == 3
    assert all(f"Finished {name}" in changes for name in ("start work", "build", "review"))


def test_older_items_keep_their_pages_and_versions_at_their_original_links(store, page_of_kind):
    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Current item"))
    older = item.model_copy(update={"id": str(uuid4())})
    old_page = page_of_kind(kind="findings", project_id=project, work_item_id=older.id, owner=item.owner_user_id)
    with write_transaction(db_uri=scope["db_uri"]) as db:
        page = library.ensure_findings_page(session=db, item=older, at=datetime.now(UTC))
        assert page.page_id == findings_page_id(older.id)
    assert f"](library:{old_page})" in library.get_page(**scope, page_id=page.page_id).body_markdown
    assert library.get_page_version(**scope, page_id=old_page, version=1).body_markdown == "# findings\n"


@pytest.mark.parametrize("edited", [False, True])
def test_revised_signed_plan_replaces_only_its_own_text_and_publishes_the_file(store, edited):
    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Revise the plan"))
    page_id = findings_page_id(item.id)

    def sign(text, approval):
        with write_transaction(db_uri=scope["db_uri"]) as db:
            library.save_findings_plan(
                session=db, item=item, signed_plan=text, session_id="plan", at=datetime.now(UTC), sign_off_id=approval,
            )
        with read_transaction(db_uri=scope["db_uri"]) as db:
            row = db.get(LibraryPageRow, page_id)
            assert row.pending_version is None
            return library.page_file_path(session=db, page=row).read_text()

    assert "> Original plan" in sign("Original plan", "plan:first")
    head = library.get_page(**scope, page_id=page_id)
    text = head.body_markdown + "\nKeep this manual note.\n"
    if edited:
        text = text.replace("> Original plan", "> Edited plan note")
    library.save_page_version(**scope, page_id=page_id, base_version=head.version, markdown=text,
                              summary=None, save_id=str(uuid4()))
    revised = sign("Revised plan", "plan:second")
    assert revised.count("> Revised plan") == 1
    assert "> Original plan" not in revised
    assert ("> Edited plan note" in revised) == edited
    assert "Keep this manual note." in revised
    assert sign("Revised plan", "plan:second") == revised


def test_tray_keeps_the_author_of_an_earlier_passage_and_peer_reads_are_scoped(store):
    from dataclasses import replace

    from cowork.capability_tokens import SessionScope
    from cowork.factory import tray
    from cowork.factory.library_contracts import Anchor
    from cowork.factory.session_rows import read_session_rows
    from cowork.factory.shared_context_reads import session_findings
    from cowork.factory.tray_contracts import TrayNoteCreate
    from tests.factory.test_factory_mcp import launch
    from tests.factory.test_shared_context import turn

    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Scope provenance"))
    other = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="A separate item"))
    author = SessionScope(db_uri=scope["db_uri"], user_id=scope["owner_user_id"], project_id=project,
                          work_item_id=item.id, harness="claude_code", flow_agent="build", launch_mode="own_login")
    reader = replace(author, flow_agent="review")
    for key, token in (("build", author), ("review", reader), ("peer", reader),
                       ("other", replace(reader, work_item_id=other.id))):
        join_work_item(**scope, session_id=key, work_item_id=token.work_item_id)
        launch(token, key, f"Agent {key}")
    turn(db_uri=author.db_uri, project_id=project, enabled=True)
    page_id = findings_page_id(item.id)
    for stage in ("build", "review"):
        head = library.get_page(**scope, page_id=page_id)
        saved = library.write_page(
            **scope, project_id=project, session_id=stage, flow_agent=stage, harness="claude_code", work_item_id=item.id,
            kind="findings", title="Findings", markdown=head.body_markdown + f"\nFinding by {stage}.\n",
            page_id=page_id, base_version=head.version,
        )
    page = library.get_page(**scope, page_id=page_id)
    assert (page.writer_session_id, page.writer_name, page.writer_flow_agent) == ("review", "Agent review", "review")
    assert tray.list_notes(**scope, page_id=page_id).writer.session_id == "review"
    quote = "Finding by build."
    anchor = Anchor(page_id=page_id, version=saved.version,
                    block_line=page.body_markdown.splitlines().index(quote) + 1, quote=quote, prefix="", suffix="")
    tray.create_note(**scope, create=TrayNoteCreate(page_id=page_id, anchor=anchor, note="Why?", request_id=uuid4()))
    assert tray.list_notes(**scope, page_id=page_id).writer.session_id == "build"
    for stage in ("build", "review"):
        (agent,) = session_findings(scope=reader, session_id="peer", name=f"Agent {stage}").agents
        assert agent.findings.markdown.strip() == f"Finding by {stage}."
        assert agent.findings.version == saved.version - (stage == "build")
    assert session_findings(scope=replace(reader, work_item_id=other.id), session_id="other", name=None).agents == []
    with read_transaction(db_uri=scope["db_uri"]) as db:
        lines = {row.session_id: row.last_finding for row in read_session_rows(session=db)}
        assert (lines["build"], lines["review"]) == ("Finding by build.", "Finding by review.")
