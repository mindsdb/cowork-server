"""One work item owns its Library document throughout the stages and retries."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from markdown_it import MarkdownIt
from sqlmodel import select

from cowork.factory import library
from cowork.factory.findings_document import findings_page_id
from cowork.factory.models import FactoryWorkItemRow, LibraryPageRow, PageVersionRow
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

    def handoff(*, stage, summary, signed_plan=None):
        with write_transaction(db_uri=scope["db_uri"]) as db:
            library.append_findings_handoff(
                session=db, item=item, stage=stage, session_id=stage, handoff_id=f"handoff:{stage}",
                summary=summary, signed_plan=signed_plan, at=datetime.now(UTC),
            )

    handoff(stage="start_work", summary="Ready to build.", signed_plan="## Story\n\nKeep both columns.")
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
            summary="Verified.", signed_plan=None, at=datetime.now(UTC),
        )
    result = library.get_page(**scope, page_id=page_id).body_markdown
    assert result.startswith(changed + signed + "## Change log\r\n\r\n**")
    assert result.endswith("· Build: Verified.\r\n\r\nOriginal entry.\r\n" + earlier)


def test_plain_findings_appended_after_the_log_survive_without_an_agent_handoff(store):
    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Check the count"))
    page_id = findings_page_id(item.id)
    join_work_item(**scope, work_item_id=item.id, session_id="build")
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
    assert finding in result.split("## Findings\n")[1].split("## Change log\n")[0]
    assert result.endswith("## Change log\n")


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

    def save(markdown, version=None, *, stage="build"):
        return library.write_page(
            **scope, project_id=project, session_id=stage, work_item_id=item.id, flow_agent=stage, harness="anton",
            kind="findings", title="Build report", page_id=page_id if version else None,
            base_version=version, markdown=markdown,
        )

    return item, read, edit, save


@pytest.mark.parametrize("stage", ["build", "review"])
@pytest.mark.parametrize("omit_decisions", [False, True])
def test_agent_save_replaces_the_findings_summary(store, shared_build, stage, omit_decisions):
    scope, _ = store
    item, read, _, save = shared_build
    if stage == "review":
        join_work_item(**scope, work_item_id=item.id, session_id=stage)
    old = "# Export draft\n\nTLDR; Checking the export.\n\n- **For you:** 2 steps"
    new = "# Export ready\n\nTLDR; The export passed.\n\n- **For you:** nothing"
    findings = "## Findings\n\n### Build\n\nExported the sample."
    decisions = "## Decisions\n\n- Keep the old field."
    first = save(f"{old}\n\n{findings}\n\n{decisions}")
    update = f"{new}\n\n{findings}"
    if not omit_decisions:
        update += f"\n\n{decisions}"
    save(update, first.version, stage=stage)
    text = read().body_markdown
    assert text.partition("## ")[0].strip() == new
    assert text.count("TLDR;") == text.count("**For you:**") == 1
    assert text.count(findings) == text.count(decisions) == 1


@pytest.mark.parametrize(("status", "prs"), [
    ("Waiting for\n  approval.", "- **PRs:** none"),
    ("Waiting.", "- **PRs:**\n  - [Export](https://example.org) is open."),
])
def test_summary_update_replaces_the_whole_field_list(shared_build, status, prs):
    _, read, _, save = shared_build
    old = (
        f"TLDR; Checking.\n\n- **Status:** {status}\n- **Work item:** Draft\n- **Agent:** Plan\n"
        f"{prs}\n- **For you:** 2 steps\n- **Evidence:** pending"
    )
    new = (
        "TLDR; Done.\n\n- **Status:** Complete.\n- **Work item:** Export\n- **Agent:** Build\n"
        "- **PRs:**\n  - [Export](https://example.org) is merged.\n- **For you:** nothing\n- **Evidence:** 42 rows"
    )
    findings = "\n\n## Findings\n\n### Build\n\nExported the sample."
    first = save(old + findings)
    save(new + findings, first.version)
    assert read().body_markdown == new + findings


def test_agent_can_save_the_summary_and_findings_separately(shared_build):
    _, read, _, save = shared_build
    first = save("TLDR; Checking.\n\n## Findings\n\n### Build\n\nStarted.")
    checks = "## Findings\n\n### Build\n\nTests passed."
    second = save(checks, first.version)
    assert read().body_markdown.strip() == f"TLDR; Checking.\n\n{checks}"
    save("TLDR; Verified.", second.version)
    assert read().body_markdown.strip() == f"TLDR; Verified.\n\n{checks}"


@pytest.mark.parametrize("report", ["Evidence: build 42 passed.", "- **Evidence:** build 42 passed."])
def test_replacing_the_summary_keeps_a_plain_report_above_the_first_section(shared_build, report):
    _, read, edit, save = shared_build
    edit(f"{report}\n\n## Change log\n\nLogged.")
    for summary in ("TLDR; Checking.", "TLDR; Verified.\n\n- **Evidence:** All checks passed.", "TLDR; Done."):
        save(f"{summary}\n\n## Findings\n\n### Build\n\nNew checks.", read().version)
        text = read().body_markdown
        assert text.startswith(summary) and text.count("TLDR;") == 1
        assert text.partition("## ")[0].count(report) == 1
        assert text.count("Logged.") == 1
    assert "All checks passed." not in text


def test_an_echoed_evidence_bullet_stays_a_report_on_later_saves(shared_build):
    _, read, edit, save = shared_build
    report = "- **Evidence:** 42 rows"
    log = "\n\n## Change log\n\nLogged."
    edit(report + log)
    for update in (f"TLDR; Checking.\n\n{report}{log}", f"TLDR; Checked.\n\n{report}{log}", "TLDR; Done."):
        save(update, read().version)
        assert read().body_markdown.count(report) == 1


@pytest.mark.parametrize("mention", [
    "<!-- Do not ship. -->", "~~~\nDo not ship.\n~~~", "The message said Do not ship.", "Do not ship.",
    "Intro\u2028word\n\nDo not ship.",
])
def test_only_a_complete_visible_paragraph_can_stand_in_for_an_earlier_report(shared_build, mention):
    _, read, edit, save = shared_build
    log = "\n\n## Change log\n\nLogged."
    edit("TLDR; Draft.\n\nDo not ship." + log)
    save(f"TLDR; Done.\n\n{mention}{log}", read().version)
    text = read().body_markdown
    assert mention in text
    visible = [token.content for token in MarkdownIt("commonmark").parse(text) if token.type == "inline"]
    assert visible.count("Do not ship.") == 1


@pytest.mark.parametrize("moved", [True, False])
def test_a_report_can_move_into_its_stage_but_a_summary_mention_keeps_it_in_place(shared_build, moved):
    _, read, edit, save = shared_build
    edit("Plan verified.\n\n## Change log\n\nLogged.")
    section = "## Findings\n\n### Plan\n\n" + ("Plan verified." if moved else "Other details.")
    save(f"TLDR; Plan verified.\n\n{section}", read().version)
    text = read().body_markdown
    assert section in text and text.splitlines().count("Plan verified.") == 1


@pytest.mark.parametrize("marker", ["TLDR; Done.\n\n", ""])
def test_the_writer_can_correct_and_retry_an_unshared_report(shared_build, marker):
    _, read, _, save = shared_build
    first = save("TLDR; Draft.\n\nBuild failed.")
    update = marker + "Build passed."
    saved = save(update, first.version)
    expected = (marker or "TLDR; Draft.\n\n") + "Build passed."
    assert read().body_markdown == expected
    assert save(update, saved.version).version == saved.version
    assert read().body_markdown == expected


@pytest.mark.parametrize("sections", ["", "\n\n## Change log\n\nLogged."])
def test_saving_only_a_summary_does_not_transfer_the_previous_writers_report(store, shared_build, sections):
    scope, _ = store
    item, read, _, save = shared_build
    join_work_item(**scope, work_item_id=item.id, session_id="review")
    save("Build failed." + sections)
    for update in ("TLDR; One.", "TLDR; Two.", "TLDR; Three.\n\nReview started.", "TLDR; Done.\n\nReview passed."):
        saved = save(update, read().version, stage="review")
    text = read().body_markdown
    assert text.count("Build failed.") == text.count("Review passed.") == 1
    assert "Review started." not in text and "### Review\n\nReview passed." in text
    assert save(update, saved.version, stage="review").version == saved.version
    assert read().body_markdown == text


def test_a_standalone_report_with_a_summary_revises_only_its_stage(shared_build):
    _, read, _, save = shared_build
    plan = "### Plan\n\nPrevious checks."
    first = save(f"## Findings\n\n{plan}\n\n### Build\n\nBuild failed.")
    update = "TLDR; Done.\n\nBuild passed."
    saved = save(update, first.version)
    text = read().body_markdown
    assert text.startswith("TLDR; Done.") and text.count(plan) == 1
    assert "Build failed." not in text and text.count("Build passed.") == 1
    assert "### Build\n\nBuild passed." in text.partition("## Findings")[2]
    assert save(update, saved.version).version == saved.version
    assert read().body_markdown == text


@pytest.mark.parametrize("prefix", ["# Export\n\n", "\n\n"])
def test_summary_omission_keeps_one_title_and_saving_the_same_update_twice_is_a_noop(shared_build, prefix):
    _, read, _, save = shared_build
    first = save("# Export\n\nTLDR; Finished.\n\n## Findings\n\n### Build\n\nDone.")
    update = prefix + "## Findings\n\n### Build\n\nChecked."
    saved = save(update, first.version)
    assert read().body_markdown == "# Export\n\nTLDR; Finished.\n\n## Findings\n\n### Build\n\nChecked."
    assert save(update, saved.version).version == saved.version


def test_changing_the_gap_below_a_title_does_not_duplicate_a_resubmitted_report(shared_build):
    _, read, edit, save = shared_build
    body = "Original report.\n\n## Change log\n\nLogged."
    edit(f"# Export\n\n{body}")
    save(f"# Export\nTLDR; Done.\n\n{body}", read().version)
    text = read().body_markdown
    assert text.count("# Export") == text.count("Original report.") == text.count("TLDR; Done.") == 1


@pytest.mark.parametrize("prefix", ["", "# Export\n\n", "---\ntitle: Export\n---\n\n# Export\n\n"])
def test_a_leading_byte_order_mark_stays_at_the_start_across_summary_edits(shared_build, prefix):
    _, read, edit, save = shared_build
    findings = "\n\n## Findings\n\n### Build\n\nReady."
    edit(f"\ufeff{prefix}TLDR; Draft.{findings}")
    update = f"{prefix}TLDR; Done.{findings}"
    save(update, read().version)
    assert read().body_markdown == "\ufeff" + update


def test_a_closed_comment_before_the_summary_survives_the_update(shared_build):
    _, read, _, save = shared_build
    body = "# Export\n\n<!-- keep -->\n\nTLDR; Draft.\n\n## Findings\n\n### Build\n\nReady."
    first = save(body)
    update = body.replace("Draft.", "Done.")
    save(update, first.version)
    assert read().body_markdown == update


@pytest.mark.parametrize("report", [
    "~~~md\nTLDR; Example.\n~~~", "<!--\nTLDR; Comment.\n-->", "<!--\nTLDR; example --> more.", "    TLDR; Code.",
])
def test_an_example_is_not_a_summary(shared_build, report):
    _, read, edit, save = shared_build
    edit(f"{report}\n\n## Findings\n\n### Build\n\nStarted.")
    save("TLDR; Done.\n\n## Findings\n\n### Build\n\nPassed.", read().version)
    assert read().body_markdown == f"TLDR; Done.\n\n{report}\n\n## Findings\n\n### Build\n\nPassed."


def test_summary_before_the_first_section_keeps_markdown_boundaries(shared_build):
    _, read, _, save = shared_build
    first = save("TLDR; Checking.")
    save("## Findings\n\n### Build\n\nStarted.", first.version)
    assert read().body_markdown == "TLDR; Checking.\n\n## Findings\n\n### Build\n\nStarted."


def test_restored_code_is_not_a_continuation_of_the_last_field(shared_build):
    _, read, edit, save = shared_build
    edit("    result = 42\n\n## Change log\n\nLogged.")
    for status in ("Draft.", "Done."):
        save(f"TLDR; Checking.\n\n- **Status:** {status}\n", read().version)
        assert f"{status}\n\n    result = 42" in read().body_markdown


def test_revising_only_the_summary_title_keeps_the_new_title(shared_build):
    _, read, _, save = shared_build
    body = "TLDR; Checked.\n\n## Findings\n\n### Build\n\nReady."
    first = save(f"# Draft\n\n{body}")
    save(f"# Final\n\n{body}", first.version)
    assert read().body_markdown == f"# Final\n\n{body}"


def test_unfinished_example_in_a_summary_update_cannot_hide_the_signed_plan(shared_build):
    _, read, edit, save = shared_build
    plan = "## Signed plan\n\n> Approved."
    edit(f"TLDR; Started.\n\n{plan}")
    save("TLDR; Done.\n\n~~~md\nsample", read().version)
    assert read().body_markdown == f"TLDR; Done.\n\n~~~md\nsample\n~~~\n\n{plan}"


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
    assert "### Build\n\nVerified the export." in text
    assert all(text.count(part) == 1 for part in (decisions, plan, questions, links))
    save("## Findings\n\n### Build\n\nFinal checks.\n", second.version)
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
            summary="Verified.", signed_plan=None, at=datetime.now(UTC),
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


@pytest.mark.parametrize("change", ["append", "remove", "title-spacing"])
def test_managed_only_changes_never_count_as_a_stage_report(shared_build, store, change):
    from cowork.factory.handoffs import _report_written

    scope, _ = store
    item, read, edit, save = shared_build
    if change == "title-spacing":
        edit("# Results\n\nTLDR; Draft.\n\n## Signed plan\n\n> Approved.")
        proposed = "# Results\nTLDR; Draft.\n\n## Signed plan\n\n> Proposed."
    elif change == "append":
        body = "## Decisions\n\nDo X.\n\n## Findings\n\n## Change log\n\nLogged."
        edit(body)
        proposed = body + "\n\n**2026-12-23 10:15** · Build: Wrong.\n"
    else:
        proposed = read().body_markdown.removesuffix("## Change log\n")
    old = read()
    assert proposed != old.body_markdown
    assert save(proposed, old.version).version == old.version
    assert read().body_markdown == old.body_markdown
    with read_transaction(db_uri=scope["db_uri"]) as db:
        assert not _report_written(session=db, item=item, subject_session_id="build")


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
                summary="Ready to build.", signed_plan="Approved.", at=datetime.now(UTC),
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
    assert "Working." in text and "Approved." in text and text.count("Ready to build.") == 1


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


def test_the_opening_can_be_selected_across_a_title_and_a_revised_summary(store, shared_build):
    from cowork.factory.findings_document import passage_writer
    from cowork.factory.library_contracts import Anchor

    scope, _ = store
    item, read, _, save = shared_build
    join_work_item(**scope, work_item_id=item.id, session_id="review")
    first = save("# Export\n\nTLDR; Ready for testing.")
    save("# Export\n\nTLDR; Ready for release.", first.version, stage="review")
    page = read()
    with read_transaction(db_uri=scope["db_uri"]) as db:
        for line, quote in ((1, "Export TLDR; Ready"), (3, "TLDR; Ready")):
            anchor = Anchor(page_id=page.page_id, version=page.version, quote=quote, prefix="", suffix="", block_line=line)
            row = db.get(LibraryPageRow, page.page_id)
            assert passage_writer(session=db, page=row, anchor=anchor) == "review"


def test_tray_keeps_the_writer_of_a_plain_report_when_review_adds_a_title(store, shared_build):
    from cowork.capability_tokens import SessionScope
    from cowork.factory import tray
    from cowork.factory.library_contracts import Anchor
    from cowork.factory.tray_contracts import TrayNoteCreate
    from tests.factory.test_factory_mcp import launch

    scope, project = store
    item, read, _, save = shared_build
    join_work_item(**scope, work_item_id=item.id, session_id="review")
    for stage in ("build", "review"):
        token = SessionScope(db_uri=scope["db_uri"], user_id=scope["owner_user_id"], project_id=project,
                             work_item_id=item.id, harness="anton", flow_agent=stage, launch_mode=None)
        launch(token, stage, f"Agent {stage}")
    report = "Exported 42 rows."
    first = save(report)
    save("# Export\n\nTLDR; Verified.\n\n## Findings\n\n### Review\n\nPassed.", first.version, stage="review")
    page = read()

    def note(quote):
        anchor = Anchor(page_id=page.page_id, version=page.version, quote=quote, prefix="", suffix="",
                        block_line=page.body_markdown.splitlines().index(quote) + 1)
        tray.create_note(**scope, create=TrayNoteCreate(page_id=page.page_id, anchor=anchor, note="Why?", request_id=uuid4()))
        return tray.list_notes(**scope, page_id=page.page_id).writer

    assert note(report).session_id == "build"
    assert note("TLDR; Verified.") is None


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
