"""Work item IDs, concurrent membership and before/after events on a migrated file-backed store."""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from threading import Barrier

import pytest
from pydantic import ValidationError

from cowork.factory.event_stream import events_after, sse_frame, stream_position
from cowork.factory.events import WorkItemChanges
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.work_item_contracts import (
    SHORT_WORK_ITEM_ID_CHARS,
    WorkItemCreate,
    WorkItemPatch,
    canonical_work_item_id,
    new_work_item_id,
    short_work_item_id,
)
from cowork.factory.models import FactoryWorkItemRow
from cowork.factory.work_items import (
    SessionAlreadyJoined,
    WorkItemAlreadyStarted,
    WorkItemNotFound,
    WorkKindFixed,
    create_work_item,
    get_work_item,
    join_work_item,
    list_project_work_items,
    owned_work_item_id,
    patch_work_item,
    read_listed_work_items,
    save_start_line,
    start_work_item,
)
from cowork.factory.write_path import dispose_engines, read_transaction
from tests.factory import test_session_end


ask_store = test_session_end.store


@pytest.fixture
def store(factory_home, factory_work_item_project):
    run_factory_migrations(db_uri=factory_home.db_uri)
    return {"db_uri": factory_home.db_uri, "owner_user_id": "primary"}, factory_work_item_project


def _race(*actions):
    barrier = Barrier(len(actions))

    def run(action):
        barrier.wait(timeout=10)
        return action()

    with ThreadPoolExecutor(max_workers=len(actions)) as workers:
        futures = [workers.submit(run, action) for action in actions]
        return [future.result(timeout=15) for future in futures]


def _frame_data(row):
    frame = sse_frame(row=row, epoch=1)
    return json.loads(next(line.removeprefix("data: ") for line in frame.splitlines() if line.startswith("data: ")))


@pytest.mark.parametrize("text", [None, "", "  first line\r\n$(id) \"quoted\" 'single' https://example.test/12\n"])
def test_create_publishes_the_description_with_the_item(store, factory_home, text):
    from cowork.factory.library import get_page
    from cowork.factory.work_item_contracts import SourceLink

    scope, project = store
    url = "https://example.test/12"
    draft = WorkItemCreate(title="Investigate login", sources=[SourceLink(provider="linear", ref="12", url=url)], text=text)
    item = create_work_item(**scope, project_id=project, item=draft)

    page = get_page(**scope, project_id=project, page_id=item.notes_page_id)
    expected = f"Investigate login\n\n{url}" if text is None else text
    assert (page.kind, page.version, page.work_item_id, page.body_markdown) == ("user_story", 1, item.id, expected)
    assert (factory_home.home / "library" / project / page.path).read_bytes() == expected.encode("utf-8")
    event, = events_after(db_uri=scope["db_uri"], after=0)
    assert event.data["notes_page_id"] == page.page_id


V4 = "3f9a1c2e-7b4d-4c1a-9e2f-5a6b7c8d9e0f"


def test_a_new_work_item_id_is_a_canonical_v4_uuid():
    ids = {new_work_item_id() for _ in range(100)}
    assert len(ids) == 100
    assert all(canonical_work_item_id(work_item_id=work_item_id) == work_item_id for work_item_id in ids)


@pytest.mark.parametrize("text", [
    V4.upper(), "{" + V4 + "}", "urn:uuid:" + V4, V4.replace("-", ""), V4 + " ", " " + V4, V4 + "0",
    # Versions 1 and 7 and the nil UUID parse as UUIDs but are no work item's ID.
    "3f9a1c2e-7b4d-1c1a-9e2f-5a6b7c8d9e0f", "3f9a1c2e-7b4d-7c1a-9e2f-5a6b7c8d9e0f",
    "00000000-0000-0000-0000-000000000000",
    "wi_3", "3", "#3", "wi-3f9a1c2e", short_work_item_id(V4), "",
])
def test_canonical_work_item_id_refuses_every_other_spelling(text):
    assert canonical_work_item_id(work_item_id=text) is None


def test_canonical_work_item_id_keeps_a_canonical_v4():
    assert canonical_work_item_id(work_item_id=V4) == V4


def test_the_short_id_is_the_first_eight_characters():
    assert SHORT_WORK_ITEM_ID_CHARS == 8
    assert short_work_item_id(V4) == "3f9a1c2e"
    assert short_work_item_id(work_item_id=V4) == "3f9a1c2e"


def test_parallel_creations_get_their_own_ids_and_survive_restarts(store):
    scope, project = store
    draft = WorkItemCreate(title="Investigate login", work_kind="debug")
    def create():
        return create_work_item(**scope, project_id=project, item=draft)
    first, second = _race(create, create)
    assert first.id != second.id
    assert all(canonical_work_item_id(work_item_id=item.id) == item.id for item in (first, second))
    other_scope = {**scope, "owner_user_id": "other"}
    other = create_work_item(**other_scope, project_id=project, item=draft)
    with pytest.raises(WorkItemNotFound):
        get_work_item(**scope, work_item_id=other.id)
    dispose_engines()
    third = create()
    assert len({first.id, second.id, other.id, third.id}) == 4
    assert get_work_item(**scope, work_item_id=first.id) == first
    rows = events_after(db_uri=scope["db_uri"], after=0)
    assert [row.kind for row in rows] == ["work_item.created"] * 4
    assert [row.seq for row in rows] == [1, 2, 3, 4]
    created = {row.work_item_id: row for row in rows}
    assert created[first.id].data == first.model_dump(mode="json")
    assert created[first.id].harness is created[first.id].session_id is None


def test_two_work_items_created_back_to_back_have_different_short_ids(store):
    scope, project = store
    first, second = (create_work_item(**scope, project_id=project, item=WorkItemCreate(title=title))
                     for title in ("First", "Second"))
    assert short_work_item_id(first.id) != short_work_item_id(second.id)


@pytest.mark.parametrize("spelling", [
    "wi_1", "1", "#1", lambda item: item.id.upper(), lambda item: "{" + item.id + "}",
    lambda item: "urn:uuid:" + item.id, lambda item: short_work_item_id(item.id),
], ids=["wi_1", "1", "#1", "uppercase", "braced", "urn", "short"])
def test_a_work_item_is_found_only_by_its_canonical_id(store, spelling):
    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Only by its ID"))
    text = spelling(item) if callable(spelling) else spelling
    with pytest.raises(WorkItemNotFound):
        get_work_item(**scope, work_item_id=text)
    with read_transaction(db_uri=scope["db_uri"]) as session:
        assert owned_work_item_id(session=session, owner_user_id="primary", work_item_id=text) is None


def test_owned_work_item_id_names_only_the_owners_item_in_the_project(store, add_factory_project):
    scope, project = store
    other_project = add_factory_project(name="another")
    own = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Own"))
    elsewhere = create_work_item(**scope, project_id=other_project, item=WorkItemCreate(title="Elsewhere"))
    foreign = create_work_item(**{**scope, "owner_user_id": "other"}, project_id=project,
                               item=WorkItemCreate(title="Foreign"))
    with read_transaction(db_uri=scope["db_uri"]) as session:
        def owned(work_item_id, project_id=None):
            return owned_work_item_id(session=session, owner_user_id="primary", work_item_id=work_item_id,
                                      project_id=project_id)
        assert (owned(own.id), owned(own.id, project), owned(elsewhere.id)) == (own.id, own.id, elsewhere.id)
        assert owned(elsewhere.id, project) is None
        assert owned(foreign.id) is None
        assert owned(new_work_item_id()) is None


def test_a_work_items_open_ask_count_leaves_out_the_trays_reopen_go(ask_store):
    def count():
        (summary,) = list_project_work_items(
            db_uri=ask_store.db_uri, owner_user_id=test_session_end.OWNER, project_id=ask_store.project_id,
            state=None, limit=10,
        )
        assert summary.id == ask_store.work_item_id
        return summary.open_asks

    go = test_session_end.open_ask(ask_store, "writer", "writer_reopen")
    assert test_session_end.ask_row(ask_store, go).state == "open"
    assert count() == 0
    test_session_end.open_ask(ask_store, "reader", "permission")
    assert count() == 1


def test_two_sessions_join_the_same_item_in_event_order_and_retries_are_noops(store):
    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Shared"))
    args = {**scope, "work_item_id": item.id}
    assert _race(*(lambda who=who: join_work_item(**args, session_id=who) for who in ("s1", "s2"))) == [item.id] * 2
    members = get_work_item(**args).session_ids
    assert sorted(members) == ["s1", "s2"]
    assert join_work_item(**args, session_id=members[0]) == item.id
    changes = events_after(db_uri=scope["db_uri"], after=1)
    assert [row.data["session_ids"] for row in changes] == [
        {"old": [], "new": members[:1]}, {"old": members[:1], "new": members},
    ]
    assert all(row.kind == "work_item.changed" and row.work_item_id == item.id for row in changes)


def test_one_session_racing_two_items_can_join_only_one(store):
    scope, project = store
    items = [create_work_item(**scope, project_id=project, item=WorkItemCreate(title=str(i))) for i in range(2)]
    def join(item):
        try:
            return join_work_item(**scope, work_item_id=item.id, session_id="shared")
        except SessionAlreadyJoined:
            return None
    winners = [result for result in _race(*(lambda item=item: join(item) for item in items)) if result]
    assert len(winners) == 1
    assert [get_work_item(**scope, work_item_id=item.id).session_ids for item in items] == [
        ["shared"] if item.id == winners[0] else [] for item in items
    ]
    assert stream_position(db_uri=scope["db_uri"]).last_seq == 3


def test_first_start_records_the_launched_agent_and_exact_prompt_once(store):
    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Review patch", work_kind="pr_review"))
    args = {**scope, "work_item_id": item.id}
    line = "Review 🚀\n" + "token=example-fixture " + "abc" * 3_000
    launch = {"session_id": "review", "start_line": line, "launch_id": "launch-1", "flow_step": "pr_review"}
    started = start_work_item(**args, **launch)
    assert (started.state, started.flow_step, started.agent_step, started.session_ids) == (
        "in_progress", "pr_review", None, ["review"],
    )
    assert [(prompt.session_id, prompt.text) for prompt in started.prompts] == [("review", line)]
    assert _race(lambda: start_work_item(**args, **launch),
                 lambda: save_start_line(**args, session_id="review", launch_id="launch-1", start_line=line)) == [started, started]
    with pytest.raises(WorkItemAlreadyStarted):
        start_work_item(**args, **{**launch, "session_id": "other"})
    with pytest.raises(WorkKindFixed):
        patch_work_item(**args, patch=WorkItemPatch(work_kind="tests", title="Must roll back"))
    with pytest.raises(WorkItemNotFound):
        save_start_line(**args, session_id="other", launch_id="orphan", start_line="orphan")
    dispose_engines()
    assert get_work_item(**args) == started
    started_event, = events_after(db_uri=scope["db_uri"], after=1)
    assert started_event.data["state"] == {"old": "draft", "new": "in_progress"}
    saved = started_event.data["prompts"]["new"][0]["text"]
    assert "token=[redacted]" in saved and "example-fixture" not in saved and len(saved) <= 8192
    assert patch_work_item(**args, patch=WorkItemPatch(title="Reviewed")).title == "Reviewed"
    assert join_work_item(**args, session_id="next") == item.id
    saved_next = save_start_line(**args, session_id="next", launch_id="launch-2", start_line="next")
    replay = save_start_line(**args, session_id="next", launch_id="launch-2", start_line="stale redelivery")
    assert replay == saved_next and [p.text for p in replay.prompts] == [line, "next"]
    retried_args = {**args, "session_id": "review", "launch_id": "launch-3", "start_line": "resume"}
    resumed = save_start_line(**retried_args)
    dispose_engines()
    assert save_start_line(**retried_args) == resumed
    assert [p.text for p in resumed.prompts] == [line, "next", "resume"]
    cursor = stream_position(db_uri=scope["db_uri"])
    assert start_work_item(**args, **launch) == resumed
    assert save_start_line(**args, session_id="review", launch_id="launch-1", start_line="old retry") == resumed
    with pytest.raises(WorkItemAlreadyStarted):
        start_work_item(**args, **{**launch, "launch_id": "different-first"})
    other = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Unrelated"))
    with pytest.raises(SessionAlreadyJoined):
        save_start_line(**{**args, "work_item_id": other.id}, session_id="review", launch_id="launch-1", start_line=line)
    assert stream_position(db_uri=scope["db_uri"]).last_seq == cursor.last_seq + 1


def test_concurrent_patches_preserve_truthful_old_and_new_values(store):
    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Triage"))
    args = {**scope, "work_item_id": item.id}
    _race(*(lambda priority=priority: patch_work_item(**args, patch=WorkItemPatch(priority=priority))
            for priority in (1, 3)))
    first, second = events_after(db_uri=scope["db_uri"], after=1)
    assert first.data["priority"]["old"] == 0
    assert first.data["priority"]["new"] == second.data["priority"]["old"]
    assert {first.data["priority"]["new"], second.data["priority"]["new"]} == {1, 3}
    due = date(2027, 1, 15)
    patch_work_item(**args, patch=WorkItemPatch(due=due))
    patch_work_item(**args, patch=WorkItemPatch(due=None))
    patch_work_item(**args, patch=WorkItemPatch(due=None))
    set_date, clear_date = events_after(db_uri=scope["db_uri"], after=3)
    assert set_date.data["due"] == {"old": None, "new": "2027-01-15"}
    assert clear_date.data["due"] == {"old": "2027-01-15", "new": None}


def test_event_failure_rolls_back_the_item_membership_and_prompt(store, monkeypatch):
    from cowork.factory import event_stream

    scope, project = store
    draft = WorkItemCreate(title="Atomic")
    original = event_stream._store_event
    def fail(**kwargs):
        original(**kwargs)
        raise RuntimeError("event failure")
    with monkeypatch.context() as m:
        m.setattr(event_stream, "_store_event", fail)
        with pytest.raises(RuntimeError, match="event failure"):
            create_work_item(**scope, project_id=project, item=draft)
    item = create_work_item(**scope, project_id=project, item=draft)
    with read_transaction(db_uri=scope["db_uri"]) as session:
        assert [listed.model_dump() for listed in read_listed_work_items(
            session=session, belongs=FactoryWorkItemRow.owner_user_id == "primary", with_repositories=True, with_dropped=True,
        )] == [item.model_dump()]
    args = {**scope, "work_item_id": item.id}
    with monkeypatch.context() as m:
        m.setattr(event_stream, "_store_event", fail)
        with pytest.raises(RuntimeError, match="event failure"):
            start_work_item(**args, session_id="first", flow_step="start_work", launch_id="first", start_line="Go!")
    assert stream_position(db_uri=scope["db_uri"]).last_seq == 1
    assert get_work_item(**args) == item
    started = start_work_item(**args, session_id="first", flow_step="start_work", launch_id="first", start_line="Go!")
    assert len(started.prompts) == 1
    # A started work item with no kind takes the user's pick, which is fixed at once.
    picked = patch_work_item(**args, patch=WorkItemPatch(work_kind="docs"))
    assert (picked.work_kind, picked.work_kind_fixed) == ("docs", True)
    with pytest.raises(WorkKindFixed):
        patch_work_item(**args, patch=WorkItemPatch(work_kind="tests"))


@pytest.mark.parametrize("data", [
    {"invented": {"old": None, "new": 1}},
    {"due": {"old": None, "new": "not-a-date"}},
    {"work_kind": {"old": None, "new": "invented"}},
    {"priority": {"old": 0, "new": "2"}},
])
def test_event_changes_use_the_record_field_types(data):
    with pytest.raises(ValidationError):
        WorkItemChanges.model_validate(data)


def test_upgrading_an_existing_factory_store_preserves_its_events_and_moves_the_epoch(factory_home):
    from alembic import command
    from sqlalchemy import inspect

    from cowork.factory import lineage
    from cowork.factory.connection_rules import migration_engine
    from cowork.factory.event_stream import append_event
    from cowork.factory.events import SessionStarted, SessionStartedData

    db_uri = factory_home.db_uri
    engine = migration_engine(db_uri=db_uri)
    try:
        run_factory_migrations(db_uri=db_uri)
        old = append_event(db_uri=db_uri, event=SessionStarted(
            user_id="tester", project_id="alpha", session_id="before", source="launcher",
            harness="codex_tab", data=SessionStartedData(cwd="/test", model="model"),
        )).row
        cursor = stream_position(db_uri=db_uri)
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, "b724e18a53c9")
            assert not inspect(connection).has_table("factory_work_items")
        run_factory_migrations(db_uri=db_uri)
        # Keying work items by UUID moves the epoch, so a window's cursor from before reads a fresh snapshot.
        after = stream_position(db_uri=db_uri)
        assert after.last_seq == cursor.last_seq and after.epoch > cursor.epoch
        preserved, = events_after(db_uri=db_uri, after=0)
        assert preserved.model_dump() == old.model_dump()
        assert "partial_fields" not in _frame_data(preserved)
        with engine.connect() as connection:
            tables = inspect(connection)
            for name, column in (("factory_work_items", "branch"), ("factory_work_items", "notes_page_id"),
                                 ("factory_work_item_repositories", "branch_created_at")):
                assert next(entry["nullable"] for entry in tables.get_columns(name) if entry["name"] == column)
    finally:
        engine.dispose()


def test_large_creation_event_keeps_every_field_and_complete_source_previews(store):
    from cowork.coding.redaction import MAX_SANITIZED_CHARS
    from cowork.factory.work_item_contracts import SourceLink, WorkItem

    scope, project = store
    sources = [
        SourceLink(provider="linear", ref=f"issue-{index}", url=f"https://example.test/{index}/" + "x" * 4_000)
        for index in range(120)
    ]
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Multiple sources", sources=sources))
    event, = events_after(db_uri=scope["db_uri"], after=0)
    assert set(event.data) == set(WorkItem.model_fields)
    assert _frame_data(event)["partial_fields"] == ["sources"]
    preview = WorkItem.model_validate(event.data)
    assert 0 < len(preview.sources) < len(sources)
    assert preview.sources[0].ref == "issue-0"
    assert sum(len(source.url) for source in preview.sources) < MAX_SANITIZED_CHARS
    assert preview.updated_at == item.updated_at and preview.mode == "manual"
    assert get_work_item(**scope, work_item_id=item.id).sources == sources


def test_only_complete_strings_are_inspected_for_the_work_item_preview(store):
    from cowork.coding.redaction import MAX_REDACTION_INPUT_CHARS, MAX_SANITIZED_STRING_CHARS, REDACTED

    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Draft"))
    args = {**scope, "work_item_id": item.id, "session_id": "agent"}
    join_work_item(**args)
    inspectable = "x" * MAX_REDACTION_INPUT_CHARS
    oversized = inspectable + "y"
    save_start_line(**args, launch_id="first", start_line=inspectable)
    save_start_line(**args, launch_id="next", start_line=oversized)

    first, second = events_after(db_uri=scope["db_uri"], after=2)
    assert first.data["prompts"]["new"][0]["text"] == inspectable[:MAX_SANITIZED_STRING_CHARS]
    assert second.data["prompts"]["new"][-1]["text"] == REDACTED
    assert _frame_data(second)["partial_fields"] == ["prompts"]
    assert [prompt.text for prompt in get_work_item(**scope, work_item_id=item.id).prompts] == [inspectable, oversized]


def test_membership_preview_marks_the_field_when_another_join_omits_a_member(store):
    from cowork.coding.redaction import MAX_SANITIZED_ITEMS

    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Shared"))
    args = {**scope, "work_item_id": item.id}
    members = [f"s{index}" for index in range(MAX_SANITIZED_ITEMS + 1)]
    for member in members:
        join_work_item(**args, session_id=member)
    complete, partial = events_after(db_uri=scope["db_uri"], after=MAX_SANITIZED_ITEMS)

    assert _frame_data(complete)["partial_fields"] == []
    message = _frame_data(partial)
    assert message["partial_fields"] == ["session_ids"]
    assert message["data"]["session_ids"] == {"old": members[:-1], "new": members[1:]}
    assert get_work_item(**args).session_ids == members


def test_events_written_before_preview_markers_reload_their_fields_after_upgrade(store):
    from alembic import command

    from cowork.factory import lineage
    from cowork.factory.connection_rules import migration_engine

    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Draft"))
    patch_work_item(**scope, work_item_id=item.id, patch=WorkItemPatch(title="Revised"))
    db_uri = scope["db_uri"]
    engine = migration_engine(db_uri=db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, "3ac16ed1db24")
        run_factory_migrations(db_uri=db_uri)
    finally:
        engine.dispose()

    created, changed = [_frame_data(row) for row in events_after(db_uri=db_uri, after=0)]
    assert set(created["partial_fields"]) == set(created["data"])
    assert set(changed["partial_fields"]) == {"title", "updated_at"}


def test_large_changes_keep_both_recent_prompt_histories_and_following_timestamp(store):
    from cowork.coding.redaction import MAX_SANITIZED_CHARS

    scope, project = store
    item = create_work_item(**scope, project_id=project, item=WorkItemCreate(title="Long investigation"))
    args = {**scope, "work_item_id": item.id, "session_id": "s1"}
    join_work_item(**args)
    # The closing JSON quote is past the text preview boundary. Trimming before
    # redaction would prevent the JSON credential pattern from matching.
    private_json = '{"api_key":"' + "private-fixture." * 320 + '"}'
    lines = [f"launch {index}: token=fixture-value " + private_json + "routine context " * 249 for index in range(30)]
    for index, line in enumerate(lines):
        save_start_line(**args, launch_id=str(index), start_line=line)
    event = events_after(db_uri=scope["db_uri"], after=0)[-1]
    assert set(event.data) == {"prompts", "updated_at"}
    assert set(event.data["prompts"]) == {"old", "new"}
    WorkItemChanges.model_validate(event.data)
    old, new = event.data["prompts"]["old"], event.data["prompts"]["new"]
    assert old[-1]["text"].startswith("launch 28: token=[redacted]")
    assert new[-1]["text"].startswith("launch 29: token=[redacted]")
    assert len(old) <= len(new) < len(lines)
    assert all(set(prompt) == {"text", "session_id", "saved_at"} for prompt in old + new)
    assert all("private-fixture" not in prompt["text"] for prompt in old + new)
    assert sum(len(prompt["text"]) for prompt in old + new) < MAX_SANITIZED_CHARS
    assert [prompt.text for prompt in get_work_item(**scope, work_item_id=item.id).prompts] == lines


def test_collection_previews_include_the_edited_repository_after_a_long_common_prefix():
    from cowork.coding.redaction import MAX_SANITIZED_ITEMS
    from cowork.factory.event_stream import bounded_data
    from cowork.factory.events import WorkItemChanged

    old = [{"resource_id": f"r{n}", "repo": f"owner/{n}", "base_branch": "main", "branch_created_at": None}
           for n in range(MAX_SANITIZED_ITEMS + 5)]
    new = [*old[:-1], {**old[-1], "base_branch": "release"}]
    event = WorkItemChanged(user_id="tester", project_id="alpha", work_item_id="wi_1",
                            data=WorkItemChanges.model_validate({"repositories": {"old": old, "new": new}}))
    preview = bounded_data(event=event)["repositories"]
    assert len(preview["new"]) == MAX_SANITIZED_ITEMS
    assert preview["old"][-1] == old[-1] and preview["new"][-1] == new[-1]
