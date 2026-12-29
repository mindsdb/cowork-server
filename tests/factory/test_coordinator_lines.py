"""The two fixed lines that tell the project's coordinator about new work, through desktop main's send queue: the
prepare line of a new work item and the suggest line of a new to-do, each built from the item's short id; and the
coordinator's start line, which says what they ask."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from sqlmodel import select

from cowork.factory import events, send_records
from cowork.factory import work_item_lifecycle as lifecycle
from cowork.factory.coordinator import coordinator_start_line
from cowork.factory.event_stream import append_event
from cowork.factory.ask_records import Proposal
from cowork.factory.contract import FACTORY_QUEUED_SENDS_PATH
from cowork.factory.models import AskRow, FactoryEventRow
from cowork.factory.send_record_contracts import (
    COORDINATOR_PREPARE_LINE, COORDINATOR_SUGGEST_LINE, SIGN_OFF_LINE, coordinator_line,
)
from cowork.factory.lifecycle_contracts import Confirmation
from cowork.factory.start_box import FactoryCoordinatorStartRequest, FactoryStartRequest, start_coordinator, start_work_item
from cowork.factory.todos import capture_todo
from cowork.factory.work_item_contracts import TodoCapture, WorkItemCreate
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import read_transaction
from tests.factory.test_send_records import (  # noqa: F401 - store is a fixture
    MAIN,
    OTHER_RECORD,
    _put,
    _queued,
    _record,
    _spans,
    _written,
    store,
)
from tests.factory.tray_setup import OWNER, hook, hook_capability, ready_writer, set_state, spawn

COORDINATOR = "5e0c1d2e-3b4a-4c5d-8e6f-9a0b1c2d3e4f"
#: The coordinator that replaces it.
REPLACEMENT = "6f1d2e3f-4c5b-4d6e-9f70-ab1c2d3e4f50"


def _ready_coordinator(*, db_uri: str, project_id: str, session_id: str = COORDINATOR) -> int:
    """The project's coordinator, launched with its tab and an idle row; the launch's seq."""
    seq = append_event(db_uri=db_uri, event=events.SessionLaunching(
        user_id=OWNER, project_id=project_id, session_id=session_id, harness="claude_code", source="launcher",
        data=events.SessionLaunchingData(name="coord-alpha", mode="manual", flow_agent="coordinator",
                                         launch_mode="own_login"),
    )).row.seq
    spawn(db_uri=db_uri, session_id=session_id, expected_seq=seq)
    set_state(db_uri=db_uri, state="idle", session_id=session_id)
    return seq


def _line(*, box: str, work_item_id: str, session_id: str = COORDINATOR) -> dict:
    return _queued(text=coordinator_line(box=box, work_item_id=work_item_id), box=box, session_id=session_id,
                   work_item_id=work_item_id)


def _not_found(response) -> bool:
    return (response.status_code, response.json()["detail"]) == (404, "not_found")


@pytest.fixture
def coordinator(store, factory_work_item_project) -> str:
    _ready_coordinator(db_uri=store.db_uri, project_id=factory_work_item_project)
    return factory_work_item_project


def _items(store, project_id: str):
    """A new work item and a new to-do of the project's owner."""
    item = create_work_item(db_uri=store.db_uri, owner_user_id=OWNER, project_id=project_id,
                            item=WorkItemCreate(title="Fix the flaky login test"))
    todo = capture_todo(db_uri=store.db_uri, owner=OWNER,
                        capture=TodoCapture(title="Fix the flaky signup test", project_id=project_id))
    return item, todo


def test_each_line_is_built_from_the_short_id():
    work_item_id = "3f9a1c2e-7b4d-4c1a-9e2f-5a6b7c8d9e0f"
    assert coordinator_line(box="coordinator_prepare", work_item_id=work_item_id) == (
        "Prepare work item 3f9a1c2e for Scope")
    assert coordinator_line(box="coordinator_suggest", work_item_id=work_item_id) == (
        "Suggest a kind of work, a model and a depth for to-do 3f9a1c2e")
    assert COORDINATOR_PREPARE_LINE == "Prepare work item {short_id} for Scope"
    assert COORDINATOR_SUGGEST_LINE == "Suggest a kind of work, a model and a depth for to-do {short_id}"


@pytest.mark.parametrize("box", ["coordinator_prepare", "coordinator_suggest"])
def test_a_coordinator_line_types_into_the_coordinator_with_its_item(*, store, library_api, coordinator, box):
    item, todo = _items(store, coordinator)
    target = item if box == "coordinator_prepare" else todo
    line = coordinator_line(box=box, work_item_id=target.id)
    sent = _put(client=library_api, body=_queued(text=line, box=box, session_id=COORDINATOR, work_item_id=target.id))
    assert sent.status_code == 200, sent.text
    assert (sent.json()["delivered"], sent.json()["record"]["box"]) == ("to_type", box)
    assert _record(store=store).text == line


@pytest.mark.parametrize("box", ["coordinator_prepare", "coordinator_suggest"])
def test_a_coordinator_line_must_be_its_fixed_line_for_its_item(*, store, library_api, coordinator, box):
    item, todo = _items(store, coordinator)
    target, other = (item, todo) if box == "coordinator_prepare" else (todo, item)
    line = coordinator_line(box=box, work_item_id=target.id)
    other_box = "coordinator_suggest" if box == "coordinator_prepare" else "coordinator_prepare"
    for body in (
        # Another text, as an older shell sends, the other box's line, another item's line, and the item's title.
        _queued(text=SIGN_OFF_LINE, box=box, session_id=COORDINATOR, work_item_id=target.id),
        _queued(text=coordinator_line(box=other_box, work_item_id=target.id), box=box, session_id=COORDINATOR,
                work_item_id=target.id),
        _queued(text=coordinator_line(box=box, work_item_id=other.id), box=box, session_id=COORDINATOR,
                work_item_id=target.id),
        _queued(text=f"{line} {target.title}", box=box, session_id=COORDINATOR, work_item_id=target.id),
    ):
        refused = _put(client=library_api, body=body)
        assert (refused.status_code, refused.json()["detail"]) == (409, "send_record_closed"), body
    for body in (
        # No item, an id that isn't the canonical full one, and an item on another box.
        _queued(text=line, box=box, session_id=COORDINATOR),
        _queued(text=line, box=box, session_id=COORDINATOR, work_item_id=target.id.upper()),
        _queued(text=line, box=box, session_id=COORDINATOR, work_item_id=target.id[:8]),
        _queued(text=line, box="dock", session_id=COORDINATOR, work_item_id=target.id),
        {**_written(box=box), "session_id": COORDINATOR, "work_item_id": target.id},
    ):
        refused = _put(client=library_api, body=body)
        assert refused.status_code == 422, body
    assert _record(store=store) is None
    assert _put(client=library_api, body=_queued(text=line, box=box, session_id=COORDINATOR,
                                                 work_item_id=target.id)).status_code == 200


@pytest.mark.parametrize("box", ["coordinator_prepare", "coordinator_suggest"])
def test_a_line_an_older_shell_queued_closes_so_the_sends_behind_it_go_on(
    *, store, library_api, coordinator, monkeypatch, box,
):
    item, todo = _items(store, coordinator)
    target = item if box == "coordinator_prepare" else todo
    old = _queued(text="An older line", box=box, session_id=COORDINATOR, work_item_id=target.id)
    with monkeypatch.context() as before:
        # The sidecar from before the line's words changed.
        before.setattr(send_records, "coordinator_line", lambda **_: "An older line")
        assert _put(client=library_api, body=old).status_code == 200
    # Desktop main's release check writes the record again each second, and drops its item on this refusal alone.
    for _ in range(2):
        refused = _put(client=library_api, body=old)
        assert (refused.status_code, refused.json()["detail"]) == (409, "send_record_closed")
        assert _record(store=store).state == "removed"
    # The sidecar's own words still type.
    assert _put(client=library_api, body=_line(box=box, work_item_id=target.id), record_id=OTHER_RECORD).status_code == 200


def test_a_coordinator_line_goes_only_to_a_coordinator_and_names_only_its_projects_item(
    *, store, library_api, coordinator, add_factory_project,
):
    item, _ = _items(store, coordinator)
    line = coordinator_line(box="coordinator_prepare", work_item_id=item.id)
    # Into another agent's tab, the line is refused, even for an item of that agent's project.
    ready_writer(db_uri=store.db_uri)
    into_build = _put(client=library_api, body=_queued(text=line, box="coordinator_prepare", work_item_id=item.id))
    assert (into_build.status_code, into_build.json()["detail"]) == (422, "invalid_argument")
    # An item of another project or of another user is not found.
    elsewhere = create_work_item(db_uri=store.db_uri, owner_user_id=OWNER, project_id=add_factory_project(name="beta"),
                                 item=WorkItemCreate(title="Fix the beta build"))
    someone_elses = create_work_item(db_uri=store.db_uri, owner_user_id="another-user", project_id=coordinator,
                                     item=WorkItemCreate(title="Fix someone else's build"))
    for target in (elsewhere, someone_elses):
        refused = _put(client=library_api, body=_queued(
            text=coordinator_line(box="coordinator_prepare", work_item_id=target.id), box="coordinator_prepare",
            session_id=COORDINATOR, work_item_id=target.id,
        ))
        assert (refused.status_code, refused.json()["detail"]) == (404, "not_found")
    assert _record(store=store) is None
    accepted = _put(client=library_api, body=_queued(text=line, box="coordinator_prepare", session_id=COORDINATOR,
                                                     work_item_id=item.id))
    assert accepted.status_code == 200, accepted.text


def test_a_queued_lines_rewrite_with_another_owners_item_is_not_found_and_changes_nothing(
    *, store, library_api, coordinator,
):
    item, _ = _items(store, coordinator)
    assert _put(client=library_api, body=_line(box="coordinator_prepare", work_item_id=item.id)).status_code == 200
    before = _record(store=store).model_dump()
    someone_elses = create_work_item(db_uri=store.db_uri, owner_user_id="another-user", project_id=coordinator,
                                     item=WorkItemCreate(title="Fix someone else's build"))
    # Desktop main's release check writes the record again, here with another owner's item and its line.
    assert _not_found(_put(client=library_api, body=_line(box="coordinator_prepare", work_item_id=someone_elses.id)))
    assert _record(store=store).model_dump() == before


@pytest.mark.parametrize("box", ["coordinator_prepare", "coordinator_suggest"])
def test_each_line_names_the_item_type_its_box_asks_about(*, store, library_api, coordinator, box):
    """The prepare line names a work item and the suggest line a to-do: the other type is not found."""
    item, todo = _items(store, coordinator)
    target, other = (item, todo) if box == "coordinator_prepare" else (todo, item)
    assert _not_found(_put(client=library_api, body=_line(box=box, work_item_id=other.id)))
    assert _record(store=store) is None
    assert _put(client=library_api, body=_line(box=box, work_item_id=target.id)).status_code == 200


def test_a_queued_suggest_line_is_not_found_once_a_start_made_its_todo_a_work_item(*, store, library_api, coordinator):
    _, todo = _items(store, coordinator)
    assert _put(client=library_api, body=_line(box="coordinator_suggest", work_item_id=todo.id)).status_code == 200
    before = _record(store=store).model_dump()
    start_work_item(db_uri=store.db_uri, owner=OWNER, request=FactoryStartRequest(
        request_id=uuid4(), project_id=coordinator, text=todo.title, work_kind="small_fix",
        pick={"model": None, "effort": None, "ultracode": False}, memory_level=None, work_item_id=todo.id,
    ))
    # Desktop main's release check drops a line the sidecar no longer finds.
    assert _not_found(_put(client=library_api, body=_line(box="coordinator_suggest", work_item_id=todo.id)))
    assert _record(store=store).model_dump() == before


@pytest.mark.parametrize(("box", "action"), [("coordinator_prepare", "drop"), ("coordinator_suggest", "done")])
def test_a_line_for_a_closed_item_is_not_found_when_it_queues_and_when_it_is_written_again(
    *, store, library_api, coordinator, box, action,
):
    item, todo = _items(store, coordinator)
    # A line queued while its item is open meets the close at its next release check.
    target = item if box == "coordinator_prepare" else todo
    assert _put(client=library_api, body=_line(box=box, work_item_id=target.id)).status_code == 200
    before = _record(store=store).model_dump()
    assert lifecycle.transition(db_uri=store.db_uri, owner=OWNER, ids=[target.id], action=action,
                                choice=Confirmation()).results[0].state in ("done", "dropped")
    assert _not_found(_put(client=library_api, body=_line(box=box, work_item_id=target.id)))
    assert _record(store=store).model_dump() == before
    # A new line for a closed item of that type is refused at its first write.
    fresh = (create_work_item(db_uri=store.db_uri, owner_user_id=OWNER, project_id=coordinator,
                              item=WorkItemCreate(title="Fix the flaky logout test"))
             if box == "coordinator_prepare" else
             capture_todo(db_uri=store.db_uri, owner=OWNER,
                          capture=TodoCapture(title="Fix the flaky logout test", project_id=coordinator)))
    lifecycle.transition(db_uri=store.db_uri, owner=OWNER, ids=[fresh.id], action=action, choice=Confirmation())
    refused = _put(client=library_api, record_id=OTHER_RECORD, body=_line(box=box, work_item_id=fresh.id))
    assert _not_found(refused)
    assert _record(store=store, record_id=OTHER_RECORD) is None


def test_a_replaced_coordinator_gets_no_line_and_its_replacement_does(*, store, library_api, coordinator):
    item, todo = _items(store, coordinator)
    assert _put(client=library_api, body=_line(box="coordinator_prepare", work_item_id=item.id)).status_code == 200
    before = _record(store=store).model_dump()
    # A replacement's launch is the project's newest open coordinator launch, while the old one still runs.
    _ready_coordinator(db_uri=store.db_uri, project_id=coordinator, session_id=REPLACEMENT)
    assert _not_found(_put(client=library_api, body=_line(box="coordinator_prepare", work_item_id=item.id)))
    assert _record(store=store).model_dump() == before
    assert _not_found(_put(client=library_api, record_id=OTHER_RECORD,
                           body=_line(box="coordinator_suggest", work_item_id=todo.id)))
    replacement = _put(client=library_api, record_id=OTHER_RECORD,
                       body=_line(box="coordinator_suggest", work_item_id=todo.id, session_id=REPLACEMENT))
    assert replacement.status_code == 200, replacement.text


@pytest.mark.parametrize("box", ["coordinator_prepare", "coordinator_suggest"])
def test_a_coordinator_line_is_cowork_s_words_with_no_typed_span_and_wants_no_answer(
    *, store, library_api, coordinator, box,
):
    item, todo = _items(store, coordinator)
    target = item if box == "coordinator_prepare" else todo
    line = coordinator_line(box=box, work_item_id=target.id)
    seq = _ready_coordinator(db_uri=store.db_uri, project_id=coordinator)
    capability = hook_capability(db_uri=store.db_uri, seq=seq, session_id=COORDINATOR)
    hook(capability=capability, kind="SessionStart", source="startup")
    assert _put(client=library_api, body=_queued(text=line, box=box, session_id=COORDINATOR,
                                                 work_item_id=target.id)).status_code == 200
    entered = datetime.now(UTC)
    written = _put(client=library_api, body={**_written(entered_at=entered, box=box), "session_id": COORDINATOR})
    assert written.status_code == 200, written.text
    hook(capability=capability, kind="UserPromptSubmit", prompt=line, prompt_id="p-1",
         received_at=entered + timedelta(seconds=1))
    assert _spans(store=store, prompt_id="p-1") == []
    hook(capability=capability, kind="Stop", last_assistant_message="", prompt_id="p-1")
    stored = _record(store=store)
    assert (stored.state, stored.read_at, stored.check_due_at) == ("written", None, None)
    with read_transaction(db_uri=store.db_uri) as db:
        assert db.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "send_record.changed")).all() == []
    # Each record is one line: ten to-dos type ten lines, and a second record of one to-do is its own send.
    assert _put(client=library_api, record_id=OTHER_RECORD, body=_queued(
        text=line, box=box, session_id=COORDINATOR, work_item_id=target.id,
    )).status_code == 200


@pytest.mark.parametrize("box", ["coordinator_prepare", "coordinator_suggest"])
def test_the_start_read_closes_a_typed_line_as_written_with_no_read_and_no_event(
    *, store, library_api, coordinator, box,
):
    """Desktop main quit after the line's Enter and before its ``written`` write landed, and the prompt took it."""
    item, todo = _items(store, coordinator)
    target = item if box == "coordinator_prepare" else todo
    line = coordinator_line(box=box, work_item_id=target.id)
    seq = _ready_coordinator(db_uri=store.db_uri, project_id=coordinator)
    capability = hook_capability(db_uri=store.db_uri, seq=seq, session_id=COORDINATOR)
    hook(capability=capability, kind="SessionStart", source="startup")
    assert _put(client=library_api, body=_queued(text=line, box=box, session_id=COORDINATOR,
                                                 work_item_id=target.id)).status_code == 200
    hook(capability=capability, kind="UserPromptSubmit", prompt=line, prompt_id="p-1",
         received_at=datetime.now(UTC) + timedelta(seconds=1))
    marked = _record(store=store)
    assert marked.state == "queued" and marked.typed_at is not None

    read = library_api.get(FACTORY_QUEUED_SENDS_PATH, headers=MAIN)

    assert (read.status_code, read.json()) == (200, {"tray": [], "records": [], "returned": []})
    stored = _record(store=store)
    assert (stored.state, stored.written_at, stored.read_at, stored.check_due_at) == (
        "written", marked.typed_at, None, None)
    with read_transaction(db_uri=store.db_uri) as db:
        assert db.exec(select(FactoryEventRow).where(FactoryEventRow.kind == "send_record.changed")).all() == []


def test_the_start_line_keeps_its_rules_and_says_what_each_typed_line_asks():
    line = coordinator_start_line(label="auth")
    assert line.startswith(
        'You are the coordinator for the Cowork project "auth". Answer the user\'s questions about this project\'s '
        "agents and work items. Read them with session_list, work_item_list and work_item_get."
    )
    assert ("Read linked Linear tickets with linear_issue_get. When a Linear tool's refusal gives setup steps, "
            "tell the user those steps and wait for the project's Linear setup before retrying.") in line
    for words in ("propose it with session_propose", "propose it with work_item_propose",
                  "When the user asks you for new work, add it as a work item with work_item_create",
                  "add it only after the user says yes. Apart from that, start and change nothing yourself.", "library_read as project:state, project:log and project:context",
                  "never write the README."):
        assert words in line
    assert (
        'When the user types "Prepare work item <short id> for Scope", the user just created that work item: '
        "read it with work_item_get, add what you know about it to its description with work_item_note_append, and "
        "store your suggestion with work_item_suggest, with the repositories its work needs from work_item_get's "
        "project_repositories: read its linked ticket, its Start text and the project's Context, pick the fewest "
        "repositories the work changes, and say which you read in repositories_from. Give as the reason one plain "
        "sentence on what the work changes, since its card shows it as what Scope will do."
    ) in line
    assert (
        'When the user types "Suggest a kind of work, a model and a depth for to-do <short id>", the user just added '
        "that to-do: read it with work_item_get and store your suggestion with work_item_suggest, with its repositories "
        "and its reason as for a work item."
    ) in line
    # On either typed line the coordinator first suggests for every other unstarted work item and open to-do that has
    # none, then answers the line, so a resumed coordinator, which keeps this line in its conversation, catches up on
    # the ones added while it was down. The sentence comes after the two lines it applies to, and the first-turn sweep follows it as before.
    either_line = (
        "On either line, first store a suggestion with work_item_suggest for every other unstarted work item and open "
        "to-do of this project that has none, then answer the line, so one added while you were stopped or not running "
        "gets one."
    )
    first_turn = (
        "In this first turn, store a suggestion with work_item_suggest for every unstarted work item and open to-do of "
        "this project that has none: work_item_list with state draft and limit 200 lists both, with suggested false "
        "for one with no suggestion."
    )
    assert line.count(either_line) == 1
    assert line.index('When the user types "Suggest a kind of work') < line.index(either_line) < line.index(first_turn)
    assert line.endswith(either_line + " " + first_turn)


def test_the_coordinators_start_line_holds_no_todos_title_or_note(store, factory_work_item_project):
    """The start line names the typed lines by their short-id placeholder, and a to-do's title or note never reaches
    it, even with open to-dos waiting for the sweep."""
    todo = capture_todo(db_uri=store.db_uri, owner=OWNER, capture=TodoCapture(
        title="Rotate the staging deploy key", note="The key sits in the deploy vault.", project_id=factory_work_item_project,
    ))
    receipt = start_coordinator(db_uri=store.db_uri, owner=OWNER, request=FactoryCoordinatorStartRequest(
        request_id=uuid4(), project_id=factory_work_item_project,
        pick={"model": None, "effort": None, "ultracode": False}, memory_level=None,
    ))
    with read_transaction(db_uri=store.db_uri) as db:
        line = Proposal.model_validate(db.get(AskRow, receipt.proposal_ask_id).proposal).start_line
    assert line == coordinator_start_line(label="alpha")
    for words in (todo.title, "deploy vault", todo.id, todo.id[:8]):
        assert words not in line
    assert line.count("<short id>") == 2
