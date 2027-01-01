"""One work item owns its Library document throughout the stages and retries."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.factory import library
from cowork.factory.findings_section import read_needs_your_word
from cowork.factory.findings_document import findings_page_id
from cowork.factory.library_contracts import PageActor
from cowork.factory.models import (
    FactoryFindingsHandoff, FactorySessionRow, FactoryWorkItemRow, LibraryPageRow, PageVersionRow,
)
from cowork.factory.work_item_contracts import SubSessionLink, WorkItemCreate
from cowork.factory.work_items import create_work_item, join_work_item
from cowork.factory.write_path import publish_library_page_after_commit, read_transaction, write_transaction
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


def quote_signed_plan(scope, item, *, plan):
    """Store the findings page as an earlier build left it at a sign-off: ``plan`` quoted under Signed plan, in a
    version its receipt names."""
    quoted = "\n".join("> " + line for line in plan.splitlines())
    with write_transaction(db_uri=scope["db_uri"]) as db:
        page = library.ensure_findings_page(session=db, item=item, at=datetime.now(UTC))
        body = f"# {page.title}\n\n## Signed plan\n\n{quoted}\n\n## Decisions\n\n## Findings\n\n## Change log\n"
        saved = library._save_version(
            session=db, page=page, body=body.encode(),
            actor=PageActor(kind="session", id="plan"), base_version=page.head_version, at=datetime.now(UTC),
            summary="Plan signed off",
        )
        db.add(FactoryFindingsHandoff(
            page_id=page.page_id, handoff_id="plan:earlier", signed_plan_version=saved.version,
        ))
        publish_library_page_after_commit(session=db, page_id=page.page_id)


def test_auto_and_three_handoffs_survive_duplicate_delivery(store):
    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Update the guide"))
    instant = datetime.now(UTC)
    page_id = findings_page_id(item.id)
    with write_transaction(db_uri=scope["db_uri"]) as db:
        library.append_auto_decision(
            session=db, item=item, stage="build", line="Used the short path because the checks passed.", summary="Auto picked", at=instant,
        )
    for stage in ("start_work", "build", "review"):
        for _ in range(2):
            with write_transaction(db_uri=scope["db_uri"]) as db:
                assert library.append_findings_handoff(
                    session=db, item=item, stage=stage, handoff_id=f"handoff:{stage}", summary=f"Finished {stage.replace('_', ' ')}",
                    session_id=stage, at=instant,
                ) == page_id
    text = library.get_page(**scope, page_id=page_id).body_markdown
    assert "## Signed plan" not in text
    assert text.count("Used the short path because the checks passed.") == 1
    changes = text.split("\n## Change log\n", 1)[1]
    assert changes.count("Finished ") == 3
    assert all(f"Finished {name}" in changes for name in ("start work", "build", "review"))


@pytest.mark.parametrize("plan, log", [
    pytest.param("", "", id="omitted"),
    pytest.param("## Signed plan\n\n> Short draft.\n\n",
                 "## Change log\n\n**2026-12-23 11:2x** · Build: Agent entry.\n", id="rewritten"),
])
def test_current_build_save_keeps_the_signed_plan_and_one_log_entry_per_handoff(store, plan, log):
    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Check the export"))
    page_id = findings_page_id(item.id)
    join_work_item(**scope, work_item_id=item.id, session_id="build")

    def handoff(*, stage, summary):
        with write_transaction(db_uri=scope["db_uri"]) as db:
            library.append_findings_handoff(
                session=db, item=item, stage=stage, session_id=stage, handoff_id=f"handoff:{stage}",
                summary=summary, at=datetime.now(UTC),
            )

    quote_signed_plan(scope, item, plan="## Story\n\nKeep both columns.")
    handoff(stage="start_work", summary="Ready to build.")
    head = library.get_page(**scope, page_id=page_id)
    changes = "## Decisions\n\nKeep the order for compatibility.\n\n## Findings\n\n### Build\n\nBoth columns exported."
    library.write_page(
        **scope, project_id=project, session_id="build", work_item_id=item.id, flow_agent="build", harness="anton",
        kind="findings", title=head.title, page_id=page_id, base_version=head.version, markdown=f"{plan}{changes}\n\n{log}",
    )
    for _ in range(2):
        handoff(stage="build", summary="Export verified.")
    handoff(stage="review", summary="Approved.")

    text = library.get_page(**scope, page_id=page_id).body_markdown
    assert text.count("## Signed plan") == text.count("## Change log") == 1
    assert "> ## Story\n> \n> Keep both columns." in text
    assert "Short draft." not in text
    assert changes in text
    assert text.count("· Plan: Ready to build.") == 1
    assert text.count("· Build: Export verified.") == 1
    assert text.count("· Review: Approved.") == 1
    assert "Agent entry." not in text


@pytest.mark.parametrize("writer", ["member", "first-report", "library-update"])
def test_agent_save_preserves_the_persons_plan_notes_and_log_entry(store, writer):
    from cowork.factory import events
    from cowork.factory.event_stream import append_event
    from cowork.factory.records import launch_pick

    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Revise the export"))
    page_id = findings_page_id(item.id)
    join_work_item(**scope, work_item_id=item.id, session_id="build")
    head = library.get_page(**scope, page_id=page_id)
    plan = "## Signed plan\n\n> Edited by the user.\n\n### Notes\n\nKeep the heading."
    log = "## Change log\n\nUser added a column."
    library.save_page_version(
        **scope, page_id=page_id, base_version=head.version,
        markdown=f"{plan}\n\n## Findings\n\n### Plan\n\nEarlier finding.\n\n{log}\n",
        summary=None, save_id=str(uuid4()),
    )
    current = library.get_page(**scope, page_id=page_id)
    target = {} if writer == "first-report" else {"page_id": page_id, "base_version": current.version}
    work_item_id = item.id
    if writer == "library-update":
        work_item_id = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Update")).id
        pick = events.HarnessPick(harness="claude_code", launch_mode="own_login", mode="manual")
        append_event(db_uri=scope["db_uri"], event=events.SessionLaunching(
            user_id=scope["owner_user_id"], project_id=project, session_id="updater", work_item_id=work_item_id,
            harness="claude_code", source="launcher", data=events.SessionLaunchingData(
                name="Updater", flow_agent="build", mode="manual", launch=launch_pick(launched=pick),
                started_by="library_update", update_page_id=page_id,
            ),
        ))
    saved = library.write_page(
        **scope, project_id=project, session_id="updater" if writer == "library-update" else "build",
        work_item_id=work_item_id, flow_agent="build", harness="claude_code",
        kind="findings", title=current.title, **target,
        markdown="## Signed plan\n\n> Agent draft.\n\n## Findings\n\nExtra column exported.\n\n## Change log\n\nAgent log.\n",
    )
    assert saved.page_id == page_id
    text = library.get_page(**scope, page_id=page_id).body_markdown
    assert plan in text and log in text
    assert text.count("## Signed plan") == text.count("## Change log") == 1
    assert "Extra column exported." in text
    assert "### Plan\n\nEarlier finding." in text
    assert "Agent draft." not in text and "Agent log." not in text


def test_agent_save_keeps_examples_and_sections_beside_the_log(store):
    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Check headings"))
    page_id = findings_page_id(item.id)
    join_work_item(**scope, work_item_id=item.id, session_id="build")
    head = library.get_page(**scope, page_id=page_id)
    examples = ("---\r\n## Signed plan\r\n---\r\n## Findings\r\n\r\n### Build\r\n"
                "~~~md\r\n## Change log\r\nExample\r\n~~~\r\n<!--\r\n## Change log\r\n-->\r\n")
    earlier = "## Earlier findings\r\n\r\nKeep this link."
    signed = "## Signed plan\r\n\r\n> ## Change log\r\n> A heading in the accepted draft.\r\n"
    log = "## Change log\r\n\r\nOriginal entry.\r\n"
    library.save_page_version(
        **scope, page_id=page_id, base_version=head.version, markdown=examples + signed + log + earlier,
        summary=None, save_id=str(uuid4()),
    )
    current = library.get_page(**scope, page_id=page_id)
    changed = examples.replace("### Build", "### Build\r\n\r\nChecked the sample.")
    library.write_page(
        **scope, project_id=project, session_id="build", work_item_id=item.id, flow_agent="build",
        harness="anton", kind="findings", title=current.title, page_id=page_id, base_version=current.version,
        markdown=changed + signed + "## Change log\r\nRewritten\r\n## Change log\r\nDuplicate\r\n" + earlier,
    )
    assert library.get_page(**scope, page_id=page_id).body_markdown == changed + signed + log + earlier
    with write_transaction(db_uri=scope["db_uri"]) as db:
        library.append_findings_handoff(
            session=db, item=item, stage="build", session_id="build", handoff_id="handoff:build",
            summary="Verified.", at=datetime.now(UTC),
        )
    result = library.get_page(**scope, page_id=page_id).body_markdown
    assert result.startswith(changed + signed + "## Change log\r\n\r\n**")
    assert result.endswith("· Build: Verified.\r\n\r\nOriginal entry.\r\n" + earlier)


def test_plain_findings_appended_after_the_log_survive_without_an_agent_handoff(store):
    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Check the count"))
    page_id = findings_page_id(item.id)
    join_work_item(**scope, work_item_id=item.id, session_id="build")
    with write_transaction(db_uri=scope["db_uri"]) as db:
        library.append_findings_handoff(
            session=db, item=item, stage="start_work", session_id="plan", handoff_id="handoff:plan",
            summary="Ready to build.", at=datetime.now(UTC),
        )
    head = library.get_page(**scope, page_id=page_id)
    entry = "**2026-12-23 11:2x** · Build: Agent entry.\n"

    def append(*, text):
        return library.write_page(
            **scope, project_id=project, session_id="build", work_item_id=item.id, flow_agent="build",
            harness="anton", kind="findings", title=head.title, page_id=page_id, base_version=head.version,
            markdown=head.body_markdown + text,
        )

    # Ignoring the only change must not count as a report for the hand-off.
    assert append(text=entry).version == head.version
    finding = "    assert total == 42\n\n**Build** · Tests: 42 passed.\n"
    append(text=entry + finding)
    result = library.get_page(**scope, page_id=page_id).body_markdown
    assert entry not in result
    assert result == head.body_markdown.replace("## Change log\n", f"## Build\n\n{finding}\n## Change log\n")


@pytest.fixture
def shared_build(store):
    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Preserve the record"))
    join_work_item(**scope, work_item_id=item.id, session_id="build")
    page_id = findings_page_id(item.id)

    def read():
        return library.get_page(**scope, page_id=page_id)

    def edit(markdown):
        library.save_page_version(**scope, page_id=page_id, base_version=read().version,
                                  markdown=markdown, summary=None, save_id=str(uuid4()))

    def save(markdown, version=None):
        return library.write_page(
            **scope, project_id=project, session_id="build", work_item_id=item.id, flow_agent="build", harness="anton",
            kind="findings", title="Build report", page_id=page_id if version else None,
            base_version=version, markdown=markdown,
        )

    return item, read, edit, save


def test_second_standalone_save_revises_only_build_and_keeps_answered_questions(shared_build):
    _, read, edit, save = shared_build
    decisions = "## Decisions\n\n- Keep the old field for compatibility."
    plan = "### Plan\n\nPrevious checks."
    questions = "## Needs your word\n\n- [q1] Keep the archive?\n  **Answer (user):** Yes."
    links = "## Earlier findings\n\n- [Earlier](library:pg_prior)"
    edit(f"{decisions}\n\n## Findings\n\n{plan}\n\n{questions}\n\n{links}\n")
    first = save("Provisional.")
    second = save("Verified the export.", first.version)
    text = read().body_markdown
    assert first.page_id == second.page_id == read().page_id
    assert "Provisional." not in text
    assert "## Build\n\nVerified the export." in text
    assert all(text.count(part) == 1 for part in (decisions, plan, questions, links))
    save("## Build\n\nFinal checks.\n", second.version)
    revised = read().body_markdown
    assert "Final checks." in revised and "Verified the export." not in revised
    assert all(revised.count(part) == 1 for part in (decisions, plan, questions, links))


@pytest.mark.parametrize("heading", ["## **Signed plan**", "Signed plan\n---"])
def test_formatting_cannot_remove_plan_protection_or_change_where_a_handoff_goes(store, shared_build, heading):
    scope, _ = store
    item, read, edit, save = shared_build
    log = "**Change log**\n---\n\nEarlier entry."
    edit(f"{heading}\n\n> Approved.\n\n## Findings\n\n{log}")
    old = read()
    proposed = old.body_markdown.replace("Approved.", "Shortened.").replace("Earlier entry.", "Edited.")
    proposed = proposed.replace("## Findings", "## Signed plan\n\n> Duplicate.\n\n## Findings\n\n### Build\n\nPassed.")
    save(proposed, old.version)
    text = read().body_markdown
    assert f"{heading}\n\n> Approved." in text and log in text and "Passed." in text
    assert all(word not in text for word in ("Shortened.", "Duplicate.", "Edited."))
    with write_transaction(db_uri=scope["db_uri"]) as db:
        library.append_findings_handoff(
            session=db, item=item, stage="build", session_id="build", handoff_id="handoff:build",
            summary="Verified.", at=datetime.now(UTC),
        )
    text = read().body_markdown
    assert "**Change log**\n---\n\n**" in text and "· Build: Verified.\n\nEarlier entry." in text
    assert text.count("Change log") == 1


def test_edit_above_log_and_fenced_example_after_it_survive_one_save(shared_build):
    _, read, edit, save = shared_build
    edit("## Decisions\n\nFirst choice.\n\n## Findings\n\n## Change log\n\nEarlier entry.")
    old = read()
    entry = "**2026-12-23 10:15** · Build: Example."
    example = f"### Build\n\n~~~text\n{entry}\n~~~\n"
    save(old.body_markdown.replace("First choice.", "New choice.") + f"\n\n{entry}\n\n{example}", old.version)
    text = read().body_markdown
    assert "New choice." in text and example in text.partition("## Change log")[0]
    assert text.count(entry) == 1 and text.endswith("## Change log\n\nEarlier entry.")


def test_ambiguous_stage_after_a_rewritten_log_is_refused(shared_build):
    _, read, edit, save = shared_build
    edit("## Decisions\n\nDo X.\n\n## Change log\n\nLogged.")
    old = read()
    proposed = old.body_markdown.replace("Do X.", "Do Y.").replace("Logged.", "Edited.")
    with pytest.raises(library.LibraryError, match="invalid_argument"):
        save(proposed + "\n\n### Build\n\nImportant check.\n", old.version)
    assert read().version == old.version


def test_partial_update_keeps_the_legacy_preamble_and_refuses_an_unlabelled_overwrite(shared_build):
    _, read, edit, save = shared_build
    edit("Original plain report.\n\n## Findings\n\nEarlier checks.\n\n## Change log\n\nLogged.")
    old = read()
    with pytest.raises(library.LibraryError, match="invalid_argument"):
        save("## Findings\n\nReplacement.", old.version)
    save("## Findings\n\n### Build\n\nNew checks.", old.version)
    text = read().body_markdown
    assert text.startswith("Original plain report.") and text.count("Earlier checks.") == 1
    assert "New checks." in text and "Logged." in text


@pytest.mark.parametrize("empty", [False, True])
def test_managed_only_changes_never_count_as_a_stage_report(shared_build, store, empty):
    from cowork.factory.handoffs import _report_written

    scope, _ = store
    item, read, edit, save = shared_build
    if not empty:
        edit("## Decisions\n\nDo X.\n\n## Findings\n\n## Change log\n\nLogged.")
    old = read()
    proposed = (old.body_markdown.removesuffix("## Change log\n") if empty
                else old.body_markdown + "\n\n**2026-12-23 10:15** · Build: Wrong.\n")
    assert save(proposed, old.version).version == old.version
    assert read().body_markdown == old.body_markdown
    with read_transaction(db_uri=scope["db_uri"]) as db:
        assert not _report_written(session=db, item=item, subject_session_id="build")


NEW_LAYOUT = """# Findings · The user's title

Read this first.

## Plan

The initial attempt advances the cursor.

### Decisions

**2026-12-28 09:00** · Started Build on Codex.

## Build

Old checks.

### Decisions

**2026-12-28 10:00** · Approved Build's plan as written.

- Keep the cursor, because the retry reads it.

## Session 1

The first part passed.

## Review

The replay recovered every row.

## Needs your word

- [q1] Keep the archive?
  **Answer (user):** Yes.

## Earlier description

### Problem

The retry loses rows.

## Change log

**2026-12-28 11:00** · Plan: Signed off as version 2 of the User story.
"""
OLD_LAYOUT = """# Findings · The user's title

Read this first.

## Signed plan

> Keep the cursor.

## Decisions

- Keep the cursor, because the retry reads it.

## Findings

### Plan

The initial attempt advances the cursor.

### Build

Old checks.

### Review

The replay recovered every row.

## Session 1

The first part passed.

## Needs your word

- [q1] Keep the archive?
  **Answer (user):** Yes.

## Earlier description

### Problem

The retry loses rows.

## Change log

**2026-12-28 11:00** · Plan: Signed off as version 2 of the User story.
"""
layouts = pytest.mark.parametrize("layout", [NEW_LAYOUT, OLD_LAYOUT], ids=["new-layout", "old-layout"])


@layouts
def test_a_stages_save_changes_its_own_section_and_nothing_else(shared_build, layout):
    _, read, edit, save = shared_build
    edit(layout)
    save(layout.replace("Old checks.", "The replay is **exact**."), read().version)
    assert read().body_markdown == layout.replace("Old checks.", "The replay is **exact**.")


@layouts
@pytest.mark.parametrize("theirs", [
    "Read this first.", "The initial attempt advances the cursor.", "The first part passed.",
    "The replay recovered every row.", "The retry loses rows.", "- [q1] Keep the archive?", "  **Answer (user):** Yes.",
])
def test_a_save_that_changes_what_another_wrote_is_refused_whole(shared_build, layout, theirs):
    _, read, edit, save = shared_build
    edit(layout)
    before = read()
    changed = layout.replace("Old checks.", "New checks.").replace(theirs, "Rewritten by Build.")
    with pytest.raises(library.LibraryError, match="invalid_argument") as refused:
        save(changed, before.version)
    assert "Keep" in refused.value.details["action"]
    assert (read().version, read().body_markdown) == (before.version, layout)


def test_a_stage_marks_another_stages_step_as_ran_in_its_own_section(shared_build):
    _, read, edit, save = shared_build
    plan = "## Plan\n\nSeen.\n\n### For you\n\n#### Apply the migration\n\nWaiting on you\n\n```sh\nmake migrate\n```\n"
    ran = "✅ Ran 30 Dec, 9:12 AM ET · the new table is there"
    edit(f"# T\n\n{plan}\n## Change log\n")
    before = read()
    with pytest.raises(library.LibraryError, match="invalid_argument") as refused:
        save(before.body_markdown.replace("Waiting on you", ran), before.version)
    assert refused.value.details["action"] == "Keep ## Plan as it is and write only under ## Build."
    mine = f"## Build\n\nPassed.\n\n### For you\n\n#### Apply the migration (Plan)\n\n{ran}\n"
    save(before.body_markdown.replace("## Change log", f"{mine}\n## Change log"), before.version)
    assert read().body_markdown == f"# T\n\n{plan}\n{mine}\n## Change log\n"


@layouts
def test_a_save_never_changes_the_title_or_the_change_log(shared_build, layout):
    _, read, edit, save = shared_build
    edit(layout)
    changed = layout.replace("The user's title", "Build's title").replace("11:00", "12:00").replace("version 2", "version 9")
    changed = changed.replace("> Keep the cursor.", "> Drop the cursor.")
    assert save(changed, read().version).version == read().version == 2
    save(changed.replace("Old checks.", "New checks."), read().version)
    assert read().body_markdown == layout.replace("Old checks.", "New checks.")


@layouts
def test_what_a_save_leaves_out_or_empties_stays(shared_build, layout):
    _, read, edit, save = shared_build
    edit(layout)
    before = read().version
    # A stage's heading with nothing under it, and the page's title alone, change nothing.
    assert save("# Findings · The user's title\n\n## Review\n\n## Plan\n\n## Change log\n", before).version == before
    if layout is NEW_LAYOUT:
        save("## Build\n\nNew checks.", before)
        assert read().body_markdown == layout.replace("Old checks.", "New checks.").replace(
            "\n- Keep the cursor, because the retry reads it.\n", "")
    else:
        save("## Findings\n\n### Build\n\nNew checks.", before)
        assert sorted(read().body_markdown.split()) == sorted(layout.replace("Old checks.", "New checks.").split())


@layouts
def test_text_below_another_section_goes_in_the_writers_own(shared_build, layout):
    _, read, edit, save = shared_build
    edit(layout)
    added = "The export has **every** row.\n\n"
    save(f"{layout}\n{added}", read().version)
    above = "## Session 1" if layout is NEW_LAYOUT else "## Earlier description"
    if layout is OLD_LAYOUT:
        added = f"## Build\n\n{added}"
    assert read().body_markdown == layout.replace(above, added + above)


def test_a_save_that_adds_another_stages_section_is_refused(shared_build):
    _, read, edit, save = shared_build
    for name in ("Review", "Session 2", "Earlier description"):
        before = read()
        with pytest.raises(library.LibraryError, match="invalid_argument") as refused:
            save(f"{before.body_markdown}\n## Build\n\nMine.\n\n## {name}\n\nNot mine.\n", before.version)
        assert refused.value.details["action"] == f"Keep ## {name} as it is and write only under ## Build."
        assert read().version == before.version


def test_a_whole_report_goes_in_the_writers_section_below_the_pages_title(shared_build):
    _, read, _, save = shared_build
    title = read().body_markdown
    assert title.count("\n") == 1 and title.startswith("# Findings · ")
    first = save("# Build report\n\nIt passes.\n\n## What I found\n\nOne row.\n\n## Change log\n\n**2026-12-28 11:00** · Build: Done.\n")
    assert read().body_markdown == f"{title}\n## Build\n\n### Build report\n\nIt passes.\n\n#### What I found\n\nOne row.\n"
    # The writer's next report takes the place of its last one.
    save("It passes twice.", first.version)
    assert read().body_markdown == f"{title}\n## Build\n\nIt passes twice.\n"


def test_the_writers_next_report_replaces_its_last_one_in_the_old_layout(shared_build):
    _, read, edit, save = shared_build
    decided = "### Decisions\n\n**2026-12-28 10:00** · Approved Build's plan as written.\n\n"
    # Cowork's decisions stand beside Build's old report and in the section that Auto starts for Build.
    page = OLD_LAYOUT.replace("### Review", f"{decided}### Review")
    page = page.replace("## Earlier description", f"## Build\n\n{decided}## Earlier description")
    edit(page)
    first = save(page.replace("Old checks.", "First checks."), read().version)
    second = save("# Build report\n\nThe replay passed twice.\n", first.version)
    assert read().body_markdown == page.replace("Old checks.", "#### Build report\n\nThe replay passed twice.")
    save("The replay passed three times.", second.version)
    assert read().body_markdown == page.replace("Old checks.", "The replay passed three times.")


@layouts
def test_the_writers_next_report_replaces_its_last_one_after_a_change_elsewhere_on_the_page(store, shared_build, layout):
    """Cowork's own version, such as the conversion's at the first start after an update, and the user's edit of
    another section leave the report as its writer's."""
    scope, _ = store
    _, read, edit, save = shared_build
    # The page's one line of decisions stands in Build's own section in the new layout, so Build writes it.
    decision = "- Keep the cursor, because the retry reads it.\n\n"
    edit(layout.replace(decision, ""))
    save(layout.replace("Old checks.", "First checks."), read().version)
    with write_transaction(db_uri=scope["db_uri"]) as db:
        page = db.get(LibraryPageRow, read().page_id)
        body = read().body_markdown.replace("The first part passed.", "The first part passed twice.")
        library._save_version(session=db, page=page, body=body.encode(), actor=PageActor(kind="auto", id=None),
                              base_version=page.head_version, at=datetime.now(UTC))
        publish_library_page_after_commit(session=db, page_id=page.page_id)
    edit(read().body_markdown.replace("The retry loses rows.", "The retry loses two rows."))
    for report in ("Second checks.", "Third checks."):
        save(report, read().version)
        body = read().body_markdown
        assert report in body and body.count("checks.") == 1
        assert "The first part passed twice." in body and "The retry loses two rows." in body and "recovered every row." in body


@layouts
def test_a_second_attempts_report_never_replaces_the_firsts_after_a_save_of_its_own(store, shared_build, layout):
    scope, project = store
    item, read, edit, save = shared_build
    edit(layout)
    save(layout.replace("Old checks.", "First checks."), read().version)
    join_work_item(**scope, work_item_id=item.id, session_id="again")

    def again(markdown):
        return library.write_page(
            **scope, project_id=project, session_id="again", work_item_id=item.id, flow_agent="build", harness="anton",
            kind="findings", title="Build report", page_id=read().page_id, base_version=read().version, markdown=markdown,
        )

    # A question of its own, and a line in the section that both attempts write.
    again(read().body_markdown.replace("- [q1] Keep the archive?", "- [q2] Keep the log?\n- [q1] Keep the archive?"))
    again(read().body_markdown.replace("First checks.", "First checks.\n\nThe second attempt starts."))
    before = read().body_markdown
    if layout is NEW_LAYOUT:
        with pytest.raises(library.LibraryError, match="invalid_argument"):
            again("Second checks.")
        assert read().body_markdown == before
    else:
        again("Second checks.")
        assert "First checks." in read().body_markdown and "## Build\n\nSecond checks.\n" in read().body_markdown


def test_a_block_left_open_in_the_old_layout_takes_in_no_section_below_it(shared_build):
    _, read, edit, save = shared_build
    edit(OLD_LAYOUT)
    first = save(OLD_LAYOUT.replace("Old checks.", "```sh\nmake"), read().version)

    def shown():
        return [name for name, _ in library.sections(markdown=read().body_markdown) if name.startswith("## ")]

    assert shown() == [line for line in OLD_LAYOUT.splitlines() if line.startswith("## ")]
    before = shown()
    save("All checks passed.", first.version)
    assert shown() == before and "make" not in read().body_markdown


@layouts
@pytest.mark.parametrize("opened", ["```sh", "<!-- The user's"], ids=["a fence", "a comment"])
@pytest.mark.parametrize("by", ["the user", "Build"])
def test_a_report_never_replaces_the_sections_that_an_open_block_took_in(store, shared_build, layout, opened, by):
    """The block takes in every section below it. Build's next save closes it with those sections inside."""
    scope, _ = store
    _, read, edit, save = shared_build
    edit(layout.replace("Old checks.", ""))
    save(layout.replace("Old checks.", "First checks."), read().version)
    opened_page = read().body_markdown.replace("First checks.", f"First checks.\n\n{opened}")
    if by == "the user":
        edit(opened_page)
    else:
        # The earlier build stored a page with the block open.
        with write_transaction(db_uri=scope["db_uri"]) as db:
            page = db.get(LibraryPageRow, read().page_id)
            library._save_version(session=db, page=page, body=opened_page.encode(), at=datetime.now(UTC),
                                  actor=PageActor(kind="session", id="build"), base_version=page.head_version)
            publish_library_page_after_commit(session=db, page_id=page.page_id)
    save(f"{read().body_markdown}\n## Needs your word\n\n- [q9] Close the block?\n", read().version)
    try:
        save("All checks passed.", read().version)
    except library.LibraryError as refused:
        assert layout is NEW_LAYOUT and refused.code == "invalid_argument"
    body = read().body_markdown
    for kept in ("The replay recovered every row.", "The first part passed.", "The retry loses rows.", "Signed off as version 2"):
        assert kept in body


def test_a_report_after_the_users_edit_goes_beside_the_one_in_the_old_layout(shared_build):
    _, read, edit, save = shared_build
    edit(OLD_LAYOUT)
    save("The replay passed twice.", read().version)
    above = "## Earlier description"
    assert read().body_markdown == OLD_LAYOUT.replace(above, f"## Build\n\nThe replay passed twice.\n\n{above}")


def test_a_second_attempts_report_never_replaces_the_firsts(store, shared_build):
    scope, project = store
    item, read, _, save = shared_build
    save("The first attempt's checks.")
    join_work_item(**scope, work_item_id=item.id, session_id="again")

    def again(markdown):
        return library.write_page(
            **scope, project_id=project, session_id="again", work_item_id=item.id, flow_agent="build", harness="anton",
            kind="findings", title="Build report", page_id=read().page_id, base_version=read().version, markdown=markdown,
        )

    with pytest.raises(library.LibraryError, match="invalid_argument") as refused:
        again("The second attempt's checks.")
    assert "Read the full findings page" in refused.value.details["action"]
    again(read().body_markdown + "\nThe second attempt's checks.\n")
    assert read().body_markdown.endswith("## Build\n\nThe first attempt's checks.\n\nThe second attempt's checks.\n")


def test_autos_decisions_stay_in_the_section_of_the_agent_that_asked(store, shared_build):
    scope, _ = store
    item, read, _, save = shared_build

    def decide(stage, line):
        with write_transaction(db_uri=scope["db_uri"]) as db:
            library.append_auto_decision(session=db, item=item, stage=stage, line=line, summary=line,
                                         at=datetime(2026, 12, 28, 12, 0, tzinfo=UTC))

    def section(name):
        return read().body_markdown.split(f"\n## {name}\n", 1)[1].split("\n## ", 1)[0]

    decide("build", "Approved Build's plan as written.")
    decide("start_work", "Started Build on Codex.")
    assert "Started Build on Codex." in section("Plan") and "Approved" in section("Build")
    # The first report goes above what Auto recorded, and a rewrite keeps it.
    save("The first checks.")
    assert section("Build").startswith("\nThe first checks.\n\n### Decisions\n\n**2026-12-28 ")
    save("## Build\n\nThe last checks.\n\n### Decisions\n\n- Keep the cursor, because the retry reads it.\n", read().version)
    decide("build", "Signed off Build's work.")
    lines = [line for line in section("Build").splitlines() if line]
    assert [line.split(" · ")[-1] for line in lines] == [
        "The last checks.", "### Decisions", "Signed off Build's work.", "Approved Build's plan as written.",
        "- Keep the cursor, because the retry reads it.",
    ]


def test_autos_first_decision_for_a_stage_goes_above_the_sessions_started_from_it(store, shared_build):
    scope, project = store
    item, read, edit, _ = shared_build
    # The first start of Session 1 failed, so its number went to the next session.
    for session_id, stage in (("failed", "start_work"), ("part", "build")):
        join_work_item(**scope, work_item_id=item.id, session_id=session_id)
        link = SubSessionLink(parent_session_id=stage, root_agent=stage, numbers=(1,), may_write=False)
        with write_transaction(db_uri=scope["db_uri"]) as db:
            db.add(FactorySessionRow(session_id=session_id, user_id=scope["owner_user_id"], project_id=project,
                                     projection={"sub_session": link.model_dump(mode="json")}))
    edit("# T\n\n## Plan\n\nSeen.\n\n## Session 1\n\nThe part passed.\n")
    with write_transaction(db_uri=scope["db_uri"]) as db:
        library.append_auto_decision(session=db, item=item, stage="build", line="Approved.", summary="Approved.",
                                     at=datetime(2026, 12, 28, 12, 0, tzinfo=UTC))
    assert [line for line in read().body_markdown.splitlines() if line.startswith("## ")] == [
        "## Plan", "## Build", "## Session 1"]


def test_a_new_question_goes_below_the_stages_and_above_the_change_log(shared_build):
    _, read, edit, save = shared_build
    edit("# T\n\n## Plan\n\nSeen.\n\n## Change log\n\nLogged.\n")
    save(read().body_markdown + "\n## Needs your word\n\n- [q1] Keep the archive?\n\n## Build\n\nPassed.\n", read().version)
    assert read().body_markdown == ("# T\n\n## Plan\n\nSeen.\n\n## Build\n\nPassed.\n\n## Needs your word\n\n"
                                    "- [q1] Keep the archive?\n\n## Change log\n\nLogged.\n")


ANSWERED = "- [q1] Which database?\n  **Answer (user):** Postgres, on the shared host"


@pytest.mark.parametrize(("page", "sent", "kept"), [
    ([ANSWERED], [ANSWERED, "- [q2] Which port?"], f"{ANSWERED}\n\n- [q2] Which port?"),
    ([], ["- [q1] Which database?", "- [q2] Which port?"], "- [q1] Which database?\n\n- [q2] Which port?"),
    # A copy of an entry adds only what the first one lacks, such as the person's answer.
    ([ANSWERED], ["- [q1] Which database?", f"{ANSWERED}\n- [q2] Which port?"], f"{ANSWERED}\n\n- [q2] Which port?"),
    ([ANSWERED, "- [q2] Which port?"], [ANSWERED, "- [q2] Which port?\n- [q3] Which host?"],
     f"{ANSWERED}\n\n- [q2] Which port?\n\n- [q3] Which host?"),
    # The save leaves the page's second section out.
    (["- [q2] Which port?", ANSWERED], ["- [q2] Which port?\n- [q3] Which host?"],
     f"- [q2] Which port?\n\n- [q3] Which host?\n\n{ANSWERED}"),
], ids=["a second one added", "two new ones", "a copy without the answer", "the page has two", "one of the pages two left out"])
def test_every_needs_your_word_section_of_a_save_ends_in_the_pages_one(shared_build, page, sent, kept):
    _, read, edit, save = shared_build

    def body(parts):
        return "# T\n\n## Plan\n\nSeen.\n\n" + "".join(f"## Needs your word\n\n{part}\n\n" for part in parts)

    edit(f"{body(page)}## Change log\n")
    save(f"{body(sent)}## Build\n\nPassed.\n", read().version)
    assert read().body_markdown == (
        f"# T\n\n## Plan\n\nSeen.\n\n## Build\n\nPassed.\n\n## Needs your word\n\n{kept}\n\n## Change log\n"
    )


@pytest.mark.parametrize("sent", [
    ["- [q2] Which port?", "- [q3] Which host?"], ["- [q1] Which database?", "- [q2] Which port?"],
], ids=["the entry", "the answer"])
def test_two_needs_your_word_sections_cannot_drop_an_entry_or_an_answer(shared_build, sent):
    _, read, edit, save = shared_build
    edit(f"# T\n\n## Needs your word\n\n{ANSWERED}\n")
    before = read()
    with pytest.raises(library.LibraryError, match="invalid_argument") as refused:
        save("# T\n\n" + "\n\n".join(f"## Needs your word\n\n{part}" for part in sent), before.version)
    assert refused.value.details == {"action": "Keep the existing entries under ## Needs your word."}
    assert read() == before


def test_a_repeated_question_with_a_code_block_costs_no_question_below_it(shared_build):
    _, read, edit, save = shared_build
    edit("# T\n\n## Needs your word\n\n- [q1] Which database?\n- [q2] Which port?\n\n## Change log\n")
    save(f"{read().body_markdown}\n## Needs your word\n\n- [q1] Which database?\n\n  ```\n  port: 80\n  ```\n\n- [q3] Which host?\n",
         read().version)
    assert [item.key for item in read_needs_your_word(read().body_markdown)] == ["q1", "q2", "q3"]


def test_a_new_question_under_a_key_the_page_has_is_refused_with_the_key(shared_build):
    """Cowork reads a key's first question alone, so the second one would never reach the user."""
    _, read, edit, save = shared_build
    edit("# T\n\n## Needs your word\n\n- [q1] Which database?\n\n## Change log\n")
    before = read()
    with pytest.raises(library.LibraryError, match="invalid_argument") as refused:
        save(f"{before.body_markdown}\n## Needs your word\n\n- [q1] Which host?\n", before.version)
    assert refused.value.details == {"action": (
        'With this save, Cowork couldn\'t read "- [q1] Which host?" or its answer under ## Needs your word. Give each'
        " question a key of its own, and close every code block above it.")}
    assert read() == before


@pytest.mark.parametrize("asked", ["Which database?", "Which database?\n  **Answer (user):** Postgres"], ids=["open", "answered"])
@pytest.mark.parametrize("bullet", ["-", "*"])
def test_a_new_question_under_a_used_key_in_the_same_section_is_refused_too(shared_build, asked, bullet):
    _, read, edit, save = shared_build
    edit(f"# T\n\n## Needs your word\n\n- [q1] {asked}\n- [q2] Which port?\n\n## Change log\n")
    before = read()
    port = "- [q2] Which port?\n"
    with pytest.raises(library.LibraryError, match="invalid_argument") as refused:
        save(before.body_markdown.replace(port, f"{port}{bullet} [q1] Which host?\n"), before.version)
    assert refused.value.details == {"action": (
        'With this save, Cowork couldn\'t read "- [q1] Which host?" or its answer under ## Needs your word. Give each'
        " question a key of its own, and close every code block above it.")}
    assert read() == before
    save(before.body_markdown.replace(port, f"{port}- [q3] Which host?\n"), before.version)
    assert [item.key for item in read_needs_your_word(read().body_markdown)] == ["q1", "q2", "q3"]


def test_a_section_that_repeats_a_key_already_takes_saves_and_no_third_question_under_it(shared_build):
    _, read, edit, save = shared_build
    edit("# T\n\n## Needs your word\n\n- [q1] Which database?\n- [q1] Which host?\n\n## Change log\n")
    save(f"{read().body_markdown}\n## Build\n\nPassed.\n", read().version)
    before = read()
    assert "- [q1] Which database?\n- [q1] Which host?" in before.body_markdown and "Passed." in before.body_markdown
    with pytest.raises(library.LibraryError, match="invalid_argument") as refused:
        save(before.body_markdown.replace("Which host?\n", "Which host?\n- [q1] Which port?\n"), before.version)
    assert '"- [q1] Which port?"' in refused.value.details["action"]
    assert read() == before


@pytest.mark.parametrize("sent", [[], [ANSWERED]], ids=["the page's", "the save's"])
def test_a_page_that_would_hide_an_answer_is_refused(sent):
    asked = "## Needs your word\n\n{}\n"
    hidden = asked.format(ANSWERED.replace("\n", "\n  ```\n", 1))
    head = asked.format(ANSWERED if not sent else ANSWERED.splitlines()[0])
    library._require_questions_read(page=asked.format(ANSWERED), head=head, sent=sent)
    with pytest.raises(library.LibraryError, match="invalid_argument"):
        library._require_questions_read(page=hidden, head=head, sent=sent)


def test_a_page_whose_second_section_repeats_a_key_still_takes_saves(shared_build):
    """The user wrote it so, and Cowork reads the key's first question alone, before the save as after it."""
    _, read, edit, save = shared_build
    edit("# T\n\n## Needs your word\n\n- [q1] Which database?\n\n## Needs your word\n\n- [q1] Which host?\n\n## Change log\n")
    save(f"{read().body_markdown}\n## Build\n\nPassed.\n", read().version)
    text = read().body_markdown
    assert "- [q1] Which database?\n\n- [q1] Which host?" in text and "## Build\n\nPassed." in text


@pytest.mark.parametrize("example", ["- ```sh\n  pytest -q\n  ```", "1. ```\n   pytest\n   ```\n2. Passed", "- Ran:\n  ```sh\n  pytest"])
def test_a_code_block_in_a_list_saves_as_sent_with_every_section_below_it(shared_build, example):
    _, read, edit, save = shared_build
    edit("# T\n\n## Plan\n\nSeen.\n\n## Review\n\nLooked.\n\n## Needs your word\n\n- [q1] Which port?\n\n## Change log\n")
    closed = f"{example}\n  ```" if "Ran" in example else example
    for state in (example, f"{closed}\n\nAgain."):
        save(f"## Build\n\n{state}\n", read().version)
        assert read().body_markdown == (
            f"# T\n\n## Plan\n\nSeen.\n\n## Build\n\n{closed if state == example else state}\n\n## Review\n\nLooked.\n\n"
            "## Needs your word\n\n- [q1] Which port?\n\n## Change log\n")


def test_a_section_the_user_added_can_be_answered_in_place(shared_build):
    _, read, edit, save = shared_build
    edit("# T\n\n## Build\n\nPassed.\n\n## My notes\n\nWhy twice?\n\n## Change log\n")
    save(read().body_markdown.replace("Why twice?", "Why twice?\n\nThe replay needs it."), read().version)
    assert read().body_markdown == ("# T\n\n## Build\n\nPassed.\n\n## My notes\n\nWhy twice?\n\nThe replay needs it."
                                    "\n\n## Change log\n")


@pytest.mark.parametrize("heading", ["## **Review**", "Review\n---", "## Review ##"])
def test_a_styled_heading_protects_its_stage_too(shared_build, heading):
    _, read, edit, save = shared_build
    edit(f"# T\n\n## Build\n\nPassed.\n\n{heading}\n\nLooked twice.\n")
    with pytest.raises(library.LibraryError, match="invalid_argument"):
        save(read().body_markdown.replace("twice", "once"), read().version)


def test_active_page_cannot_be_archived_and_an_old_archive_needs_restore_before_handoff(store, shared_build):
    from cowork.factory.work_items import adopt_existing_findings

    scope, _ = store
    item, read, _, save = shared_build
    old = read()
    library.trash_page(**scope, page_id=old.page_id)
    with write_transaction(db_uri=scope["db_uri"]) as db:
        db.get(FactoryWorkItemRow, item.id).state = "in_progress"
    adopt_existing_findings(db_uri=scope["db_uri"])

    def handoff():
        with write_transaction(db_uri=scope["db_uri"]) as db:
            return library.append_findings_handoff(
                session=db, item=item, stage="start_work", session_id="plan", handoff_id="handoff:plan",
                summary="Ready to build.", at=datetime.now(UTC),
            )

    for write in (handoff, lambda: save("Working.")):
        with pytest.raises(library.LibraryError, match="not_found") as refused:
            write()
        assert "Restore" in refused.value.details["action"]
    library.restore_trashed_page(**scope, page_id=old.page_id)
    assert read().version == old.version
    assert handoff() == old.page_id
    assert save("Working.").page_id == old.page_id
    with pytest.raises(library.LibraryError, match="kind_not_deletable"):
        library.trash_page(**scope, page_id=old.page_id)
    text = read().body_markdown
    assert "Working." in text and text.count("Ready to build.") == 1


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
def test_an_old_quote_of_the_plan_is_cowork_own_only_while_nobody_edited_it(store, edited):
    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Revise the plan"))
    page_id = findings_page_id(item.id)

    def quote():
        text = library.get_page(**scope, page_id=page_id).body_markdown
        with read_transaction(db_uri=scope["db_uri"]) as db:
            span = library._untouched_signed_block(session=db, page=db.get(LibraryPageRow, page_id), body=text)
        return None if span is None else text[slice(*span)]

    assert quote() is None
    quote_signed_plan(scope, item, plan="Original plan\n\nWith a second paragraph.")
    assert quote() == "> Original plan\n> \n> With a second paragraph."
    head = library.get_page(**scope, page_id=page_id)
    text = head.body_markdown + "\nKeep this manual note.\n"
    if edited:
        text = text.replace("> Original plan", "> Edited plan note")
    library.save_page_version(**scope, page_id=page_id, base_version=head.version, markdown=text,
                              summary=None, save_id=str(uuid4()))
    assert quote() == (None if edited else "> Original plan\n> \n> With a second paragraph.")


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
        assert agent.findings.markdown.strip() == f"## {stage.title()}\n\nFinding by {stage}."
        assert agent.findings.version == saved.version - (stage == "build")
    assert session_findings(scope=replace(reader, work_item_id=other.id), session_id="other", name=None).agents == []
    with read_transaction(db_uri=scope["db_uri"]) as db:
        lines = {row.session_id: row.last_finding for row in read_session_rows(session=db)}
        assert (lines["build"], lines["review"]) == ("Finding by build.", "Finding by review.")
