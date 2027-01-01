"""Follow imported findings through Inbox answers and background refreshes."""

import asyncio
import threading

import pytest

from cowork.factory import findings_sync_worker as workers
from cowork.factory import library
from cowork.factory.findings_document import findings_writer, passage_writer
from cowork.factory.library_contracts import Anchor
from cowork.factory.models import LibraryPageRow
from cowork.factory.work_items import join_work_item
from cowork.factory.write_path import read_transaction

from tests.factory.test_findings_asks import answer, open_by_key, page
from tests.factory.test_findings_sync import world


def test_a_repeated_passage_follows_its_stage_and_rendered_words(world, factory_work_item_project):
    def save(stage, markdown):
        join_work_item(**world.target, session_id=stage)
        head = world.read()
        library.write_page(**world.target, project_id=factory_work_item_project, session_id=stage,
                           flow_agent=stage, harness="anton", kind="findings", title=head.title,
                           page_id=world.page, base_version=head.version, markdown=markdown)

    build = "## Findings\n\n### Build\n\nPassed.\n\nRetry only once.\n"
    save("build", build)
    save("review", build + "\n### Review\n\nPassed.\n\nRetry **only** once.\n")

    def anchor(head, line, quote):
        return Anchor(page_id=world.page, version=head.version, block_line=line, quote=quote, prefix="", suffix="")

    head = world.read()
    lines = head.body_markdown.splitlines()
    review = lines.index("### Review")
    first = anchor(head, lines.index("Passed.") + 1, "Passed.")
    second = anchor(head, lines.index("Passed.", review) + 1, "Passed.")
    formatted = anchor(head, lines.index("Retry **only** once.") + 1, "Retry only once.")
    with read_transaction(db_uri=world.db_uri) as db:
        page_row = db.get(LibraryPageRow, world.page)
        assert passage_writer(session=db, page=page_row, anchor=first) == "build"
        assert passage_writer(session=db, page=page_row, anchor=second) == "review"
        assert passage_writer(session=db, page=page_row, anchor=formatted) == "review"
        across = anchor(head, second.block_line, "Passed. Retry only once.")
        assert findings_writer(session=db, page=page_row, anchors=[second, formatted, across]) == "review"
        assert findings_writer(session=db, page=page_row, anchors=[first, second]) is None

    world.write(head.body_markdown.replace("Passed.", "Superseded.", 1))
    latest = world.read()
    surviving = anchor(latest, latest.body_markdown.splitlines().index("Passed.") + 1, "Passed.")
    with read_transaction(db_uri=world.db_uri) as db:
        assert passage_writer(session=db, page=db.get(LibraryPageRow, world.page), anchor=surviving) == "review"


@pytest.mark.parametrize("rewrite", [False, True])
def test_linear_list_reformat_keeps_the_card_only_for_an_unchanged_question(
    world, factory_home, library_api, handoff_held, rewrite,
):
    world.write(page("- [q1] Keep seven days?"))
    world.allow()
    before = open_by_key(factory_home, world.page)["q1"]
    document, = world.service.documents.values()
    prompt = "Keep ninety days?" if rewrite else "Keep seven days?"
    document["content"] = page(f"* [q1] {prompt}", "  * [q2] Example?", above=2)
    world.reconcile()
    current, = open_by_key(factory_home, world.page).values()
    assert current.questions[0]["text"] == prompt
    assert current.line == before.line + 2
    if rewrite:
        assert current.ask_id != before.ask_id
        assert answer(library_api, before.ask_id, "Yes.").status_code == 409
        assert "Yes." not in world.read().body_markdown
    else:
        assert current.ask_id == before.ask_id
    assert answer(library_api, current.ask_id, "No.").status_code == 200
    world.reconcile()
    assert f"* [q1] {prompt}\n  **Answer (user):** No." in document["content"]
    assert not open_by_key(factory_home, world.page)


async def test_an_in_flight_page_keeps_its_changed_image_for_the_next_scan(world):
    worker = workers.FindingsSyncWorker(db_uri=world.db_uri)
    stamps = {world.page: {"chart.png": (20, 3)}}
    due = {}
    worker._with_replaced_images(due, stamps, {world.page})
    assert not due and not worker.stamps
    worker._with_replaced_images(due, stamps, set())
    assert due == {world.page: None}


async def test_open_during_a_scan_respects_a_refusal_persisted_after_the_queue_read(world, monkeypatch):
    world.allow()
    world.service.hide_reserved = True
    monkeypatch.setattr(workers, "factory_owner_user_id", lambda: "owner")
    monkeypatch.setattr(workers, "SCAN_SECONDS", 60)
    worker = workers.FindingsSyncWorker(db_uri=world.db_uri)
    running, release, paused, resume = (threading.Event() for _ in range(4))
    reconcile = workers.reconcile_page
    stamps = workers.image_stamps
    calls = []

    def wait_for_open(**kwargs):
        calls.append(kwargs["page_id"])
        running.set()
        assert release.wait(5)
        return reconcile(**kwargs)

    def wait_for_refusal(**kwargs):
        if running.is_set() and not resume.is_set():
            paused.set()
            assert resume.wait(5)
        return stamps(**kwargs)

    monkeypatch.setattr(workers, "reconcile_page", wait_for_open)
    monkeypatch.setattr(workers, "image_stamps", wait_for_refusal)
    task = asyncio.create_task(worker.run())
    try:
        assert await asyncio.to_thread(running.wait, 5)
        worker.page_opened(owner="owner", page_id=world.page)
        assert await asyncio.to_thread(paused.wait, 5)
        release.set()
        async with asyncio.timeout(5):
            while worker.syncing:
                await asyncio.sleep(0.01)
            assert workers.due_pages(db_uri=world.db_uri, owner="owner")[world.page] == "document_unavailable"
            resume.set()
            # Completion wakes the scanner. Wait for it to read the fresh refusal.
            while worker.wake.is_set():
                await asyncio.sleep(0.01)
            assert ("owner", world.page) in worker.opened
            assert calls == [world.page]
            worker.next_retry[world.page] = worker.loop.time() - 1
            worker.wake.set()
            while len(calls) == 1:
                await asyncio.sleep(0.01)
            assert calls == [world.page, world.page]
    finally:
        release.set()
        resume.set()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
