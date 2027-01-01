"""A work item takes its source's own title, and a bare ticket id links as a pasted link does."""

import threading
import time
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from cowork.coding.project_models import RepositoryResource
from cowork.factory import linear_writes, snapshot, source_titles, start_box
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH, SHOWN_TICKET_REFS_MAX, TICKETS_UNLINKED
from cowork.factory.library import get_page
from cowork.factory.linear_contracts import LinearDraft
from cowork.factory.models import FactoryWorkItemRow
from cowork.factory.source_titles import StartSources, UnlinkedTicket, fill_source_titles_once
from cowork.factory.start_box import add_coordinator_work_item
from cowork.factory.work_item_contracts import SourceLink, WorkItemPatch
from cowork.factory.work_items import get_work_item, patch_work_item, take_ticket_title_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.start_providers import PR_NUMBER, REPOSITORY, WORKSPACE, connect_project, ticket
from tests.factory.test_launch_go import OWNER
from tests.factory.test_start_box import START, _events, api, body, receipt_of  # noqa: F401

TICKET = f"{WORKSPACE}/ENG-1234/slug"
ISSUE = f"https://github.com/{REPOSITORY}/issues/7"
PR = f"https://github.com/{REPOSITORY}/pull/{PR_NUMBER}"
NOTE = "Continue this ticket from a stopped session. Read its report first."


@pytest.fixture
def providers(monkeypatch, api, factory_home, factory_work_item_project):  # noqa: F811
    return connect_project(monkeypatch=monkeypatch, db_uri=factory_home.db_uri, project_id=factory_work_item_project)


@pytest.fixture
def create(api, body, factory_home):  # noqa: F811
    """Click Create as the window does, and answer the response with the work item it made, if any."""
    async def click(text: str, **fields):
        request = {**body, "request_id": str(uuid4()), "coordinator_prepares": True, "shown_ticket_refs": [],
                   "text": text, **fields}
        request = {key: value for key, value in request.items() if value is not None}
        response = await api.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
        item = None
        if response.status_code == 201:
            item = get_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=response.json()["id"])
        return SimpleNamespace(status=response.status_code, body=response.json(), item=item, request=request)

    return click


def row(home, item) -> FactoryWorkItemRow:
    with read_transaction(db_uri=home.db_uri) as db:
        found = db.get(FactoryWorkItemRow, item.id)
        db.expunge(found)
        return found


def note_title(home, item) -> str:
    return get_page(db_uri=home.db_uri, owner_user_id=OWNER, page_id=item.notes_page_id).title


def fill(home) -> None:
    fill_source_titles_once(db_uri=home.db_uri, owner=OWNER, stop=threading.Event())


@pytest.mark.parametrize(("text", "kind", "title"), [
    (f"{TICKET}\n\n{NOTE}", "small_fix", "Export drops empty rows"),
    (TICKET, "small_fix", "Export drops empty rows"),
    (TICKET.replace("linear.app", "linear.app:443"), "small_fix", "Export drops empty rows"),
    (f"{NOTE} {ISSUE}", "small_fix", "The importer fails on UTF-16"),
    (PR, "pr_review", "Fix the login redirect"),
    (PR, "pr_fix", "Fix the login redirect"),
    # The first link sets the title, whichever service holds it.
    (f"{ISSUE}\n{TICKET}", "small_fix", "The importer fails on UTF-16"),
    (f"{TICKET}\n{ISSUE}", "small_fix", "Export drops empty rows"),
    (f"{ISSUE}\n{PR}", "pr_fix", "The importer fails on UTF-16"),
    (f"{PR}\nENG-1234", "pr_review", "Fix the login redirect"),
])
async def test_the_first_source_sets_the_title(create, providers, factory_home, text, kind, title):
    made = await create(text, work_kind=kind)
    assert made.status == 201, made.body
    assert (made.item.title, note_title(factory_home, made.item)) == (title, title)
    note = get_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=made.item.notes_page_id)
    assert note.body_markdown == text
    assert row(factory_home, made.item).title_from == "source"


async def test_fix_my_pr_reads_its_pull_request_once(create, providers):
    await create(PR, work_kind="pr_fix")
    assert providers.requests.count(f"/repos/{REPOSITORY}/pulls/{PR_NUMBER}") == 1


async def test_text_alone_keeps_its_own_title_and_reads_nothing(create, providers, factory_home):
    made = await create("The export fails on empty rows. It started on Monday.")
    assert (made.item.title, providers.requests) == ("The export fails on empty rows.", [])
    assert row(factory_home, made.item).title_from == "text"


async def test_a_bare_id_links_and_plan_owes_no_ticket(create, providers, factory_home):
    from cowork.factory.handoffs import takes_linear_ticket

    linked, plain = await create("Fix ENG-1234 before the release"), await create("Fix the export")
    assert linked.item.sources == [SourceLink(provider="linear", ref="ENG-1234", url=TICKET)]
    assert linked.item.title == "Export drops empty rows"
    with read_transaction(db_uri=factory_home.db_uri) as db:
        assert not takes_linear_ticket(session=db, item=linked.item)
        assert takes_linear_ticket(session=db, item=plain.item)


@pytest.mark.parametrize("text", ["eng-1234", "- eng-1234", "**Eng-1234**", "_ENG-1234_"])
async def test_an_id_alone_on_its_line_links_however_it_is_written(create, providers, text):
    assert [source.ref for source in (await create(text)).item.sources] == ["ENG-1234"]


async def test_a_link_and_its_own_id_make_one_source(create, providers):
    made = await create(f"ENG-1234: the export {TICKET}")
    assert [source.ref for source in made.item.sources] == ["ENG-1234"]


@pytest.mark.parametrize(("text", "tickets"), [
    ("Fix ENG-99999 before the release", [("ENG-99999", "not_found")]),
    ("OPS-77", [("OPS-77", "not_found")]),
    ("Fix the login from OPS-77", [("OPS-77", "not_found")]),
    ("ENG-1234\nENG-99999", [("ENG-99999", "not_found")]),
])
async def test_an_id_that_isnt_there_stops_the_create_and_the_next_click_goes_on(
    create, providers, factory_home, text, tickets,
):
    stopped = await create(text)
    assert (stopped.status, stopped.body) == (409, {
        "reason": TICKETS_UNLINKED, "tickets": [{"ref": ref, "result": result} for ref, result in tickets],
    })
    assert _events(home=factory_home) == []
    made = await create(text, shown_ticket_refs=[ref for ref, _ in tickets])
    assert made.status == 201
    assert not {source.ref for source in made.item.sources} & {ref for ref, _ in tickets}


async def test_words_alone_on_their_lines_are_no_missing_tickets(create, providers):
    assert (await create("Support these encodings:\n- UTF-8\n- UTF-16")).status == 201
    # As the whole text it can only be a ticket, such as a mistyped key.
    assert (await create("EGN-1234")).body["tickets"] == [{"ref": "EGN-1234", "result": "not_found"}]


async def test_the_second_click_is_never_stopped(create, providers):
    text = "ENG-1234\nThe login broke after OPS-77"
    providers.linear_fails = 500
    assert (await create(text)).body["tickets"] == [{"ref": "ENG-1234", "result": "could_not_check"}]
    providers.linear_fails = None
    made = await create(text, shown_ticket_refs=["ENG-1234"])
    assert [source.ref for source in made.item.sources] == ["ENG-1234"]


async def test_a_retry_that_overlaps_the_first_click_answers_its_work_item(create, api, providers, factory_home, monkeypatch):  # noqa: F811
    """The retry's own read fails after the first click made the work item, so "nothing was made" would be false."""
    reads = []
    read = start_box.read_start_sources

    def first_commits_during_the_retrys_read(**kwargs):
        reads.append(kwargs)
        if len(reads) == 1:
            first.append(start_box.start_work_item(
                db_uri=factory_home.db_uri, owner=OWNER, request=start_box.FactoryStartRequest.model_validate(request)))
            return StartSources(unlinked=(UnlinkedTicket(ref="ENG-1234", result="could_not_check"),))
        return read(**kwargs)

    request = (await create("Fix the export")).request | {"request_id": str(uuid4()), "text": "ENG-1234"}
    first = []
    monkeypatch.setattr(start_box, "read_start_sources", first_commits_during_the_retrys_read)
    answer = await api.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=request)
    assert answer.status_code == 201, answer.text
    assert answer.json()["id"] == first[0].id


async def test_fix_my_pr_needs_no_other_repository_to_be_ready(create, providers, add_work_item_project_resources):
    add_work_item_project_resources(RepositoryResource(
        id="beta-repo", name="acme/beta", repository="acme/beta", provider="github",
        source_url="https://github.com/acme/beta.git", connector_name="code"))
    assert (await create(PR, work_kind="pr_fix")).status == 201


async def test_a_late_title_moves_no_inbox_entry_and_a_rename_does(create, providers, factory_home):
    providers.linear_fails = 500
    made = await create(TICKET)

    def changed_seq():
        with read_transaction(db_uri=factory_home.db_uri) as db:
            return snapshot._changed_seqs(session=db, owner_user_id=OWNER)[made.item.id]

    before = changed_seq()
    providers.linear_fails = None
    fill(factory_home)
    assert row(factory_home, made.item).title == "Export drops empty rows"
    assert changed_seq() == before
    patch_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=made.item.id,
                    patch=WorkItemPatch(title="My own title"))
    assert changed_seq() > before


@pytest.mark.parametrize("failure", [
    401, 403, 404, 410, 429, 500, httpx.ConnectError("no network"), httpx.ReadTimeout("slow"),
])
async def test_a_failed_read_never_says_not_found(create, providers, failure):
    providers.linear_fails = failure
    stopped = await create("Decode UTF-8 for ENG-1234\nOPS-77")
    # UTF-8 in a sentence is only a word while Linear can't say otherwise.
    assert (stopped.status, stopped.body["tickets"]) == (409, [
        {"ref": "ENG-1234", "result": "could_not_check"}, {"ref": "OPS-77", "result": "could_not_check"},
    ])


async def test_a_read_past_its_limit_says_it_couldnt_check(create, providers, monkeypatch):
    monkeypatch.setattr(source_titles, "SOURCE_READ_SECONDS", 0.2)
    release = threading.Event()
    providers.during = lambda request: release.wait(5)
    started = time.monotonic()
    try:
        stopped = await create("ENG-1234")
    finally:
        release.set()
    assert time.monotonic() - started < 3
    assert stopped.body["tickets"] == [{"ref": "ENG-1234", "result": "could_not_check"}]


async def test_a_deleted_ticket_isnt_found(create, providers):
    providers.tickets["ENG-1234"] = ticket("ENG-1234", "Deleted", trashed=True)
    assert (await create("ENG-1234")).body["tickets"] == [{"ref": "ENG-1234", "result": "not_found"}]


async def test_the_second_click_links_an_id_that_can_be_read_by_then(create, providers):
    providers.linear_fails = 500
    assert (await create("ENG-1234")).status == 409
    providers.linear_fails = None
    made = await create("ENG-1234", shown_ticket_refs=["ENG-1234"])
    assert ([source.ref for source in made.item.sources], made.item.title) == (["ENG-1234"], "Export drops empty rows")


async def test_a_project_without_a_team_checks_nothing(
    create, api, monkeypatch, factory_home, factory_work_item_project,  # noqa: F811
):
    providers = connect_project(
        monkeypatch=monkeypatch, db_uri=factory_home.db_uri, project_id=factory_work_item_project, linear=False)
    assert (await create("ENG-1234")).body["tickets"] == [{"ref": "ENG-1234", "result": "could_not_check"}]
    assert (await create("Fix ENG-1234")).status == 201
    assert providers.requests == []


async def test_an_older_windows_request_is_never_stopped(create, providers):
    made = await create("Fix ENG-99999", shown_ticket_refs=None)
    assert (made.status, made.item.sources) == (201, [])


async def test_the_request_bounds_the_ids_it_names(create, providers):
    assert (await create("x", shown_ticket_refs=["ENG-1"] * (SHOWN_TICKET_REFS_MAX + 1))).status == 422


async def test_a_repeated_click_reads_nothing_again(create, api, providers):  # noqa: F811
    made = await create(TICKET)
    before = list(providers.requests)
    providers.linear_fails = 500
    replay = await api.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=made.request)
    assert (replay.status_code, receipt_of(replay.json())) == (201, receipt_of(made.body))
    assert providers.requests == before


async def test_a_start_cowork_refuses_reads_nothing(create, providers):
    assert (await create(TICKET, shown_mode="auto")).status == 409
    assert (await create(TICKET, project_id=str(uuid4()))).status == 404
    assert providers.requests == []


async def test_an_unreadable_title_falls_back_and_fills_in_later(create, providers, factory_home):
    providers.linear_fails = httpx.ConnectError("no network")
    made = await create(f"{TICKET}\n\n{NOTE}")
    assert (made.status, made.item.title) == (201, "Continue this ticket from a stopped session.")
    fill(factory_home)
    assert row(factory_home, made.item).title_from == "text"
    providers.linear_fails = None
    fill(factory_home)
    assert row(factory_home, made.item).title == note_title(factory_home, made.item) == "Export drops empty rows"
    assert _events(home=factory_home)[-1].kind == "work_item.changed"
    asked = len(providers.requests)
    fill(factory_home)
    assert len(providers.requests) == asked


@pytest.mark.parametrize("status", [404, 500])
async def test_a_github_title_waits_for_access(create, providers, factory_home, status):
    providers.github_fails = status
    made = await create(ISSUE)
    assert (made.status, made.item.title) == (201, f"{REPOSITORY}#7")
    fill(factory_home)
    assert row(factory_home, made.item).title_from == "text"
    providers.github_fails = None
    fill(factory_home)
    assert row(factory_home, made.item).title == "The importer fails on UTF-16"


@pytest.mark.parametrize("change", ["gone", "another_workspace", "blank"])
async def test_a_source_with_no_title_to_give_keeps_the_texts_title_and_ends_the_wait(
    create, providers, factory_home, change,
):
    if change == "gone":
        del providers.tickets["ENG-1234"]
    elif change == "another_workspace":
        providers.tickets["ENG-1234"] = ticket("ENG-1234", "Their ticket", workspace="https://linear.app/other/issue")
    else:
        providers.tickets["ENG-1234"] = ticket("ENG-1234", " \u200e ")
    made = await create(f"{TICKET}\nThe export fails")
    assert (made.status, made.item.title) == (201, "The export fails")
    fill(factory_home)
    asked = len(providers.requests)
    fill(factory_home)
    assert (row(factory_home, made.item).title, len(providers.requests)) == ("The export fails", asked)


@pytest.mark.parametrize("when", ["before", "during"])
async def test_a_rename_always_wins(create, providers, factory_home, when):
    providers.linear_fails = 500
    made = await create(TICKET)
    providers.linear_fails = None

    def rename(request=None):
        patch_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=made.item.id,
                        patch=WorkItemPatch(title="My own title"))

    if when == "before":
        rename()
    else:
        providers.during = rename
    fill(factory_home)
    with write_transaction(db_uri=factory_home.db_uri) as db:
        take_ticket_title_in_transaction(session=db, owner_user_id=OWNER, work_item_id=made.item.id, title="Plan's ticket")
    assert row(factory_home, made.item).title == note_title(factory_home, made.item) == "My own title"


async def test_a_rename_to_the_same_words_keeps_them(create, providers, factory_home):
    providers.linear_fails = 500
    made = await create(f"{TICKET}\nThe export fails")
    patch_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=made.item.id,
                    patch=WorkItemPatch(title="The export fails"))
    providers.linear_fails = None
    fill(factory_home)
    assert row(factory_home, made.item).title == "The export fails"


async def test_a_closed_item_keeps_its_title(create, providers, factory_home):
    providers.linear_fails = 500
    made = await create(TICKET)
    providers.linear_fails = None

    def close(request):
        with write_transaction(db_uri=factory_home.db_uri) as db:
            db.get(FactoryWorkItemRow, made.item.id).state = "done"

    providers.during = close
    fill(factory_home)
    assert row(factory_home, made.item).title == "ENG-1234"


async def test_one_failing_item_leaves_the_rest_to_fill(create, providers, factory_home, monkeypatch):
    providers.linear_fails = providers.github_fails = 500
    linear, github = await create(TICKET), await create(ISSUE)
    providers.github_fails = None
    fill(factory_home)
    assert row(factory_home, linear.item).title == "ENG-1234"
    assert row(factory_home, github.item).title == "The importer fails on UTF-16"


@pytest.mark.parametrize(("text", "takes"), [("Fix the export", True), (ISSUE, True)])
async def test_plans_ticket_titles_the_work_item(create, providers, factory_home, monkeypatch, text, takes):
    from cowork.factory import handoff_answers
    from cowork.factory.models import LinearWriteReceipt

    made = await create(text)
    scope = SimpleNamespace(db_uri=factory_home.db_uri, user_id=OWNER, work_item_id=made.item.id)
    monkeypatch.setattr(handoff_answers, "after_linear_ticket_decision", lambda **_: None)
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.add(LinearWriteReceipt(work_item_id=made.item.id, target="ticket", ask_id="a", provider_id=str(uuid4())))
    source = SourceLink(provider="linear", ref="ENG-1235", url=f"{WORKSPACE}/ENG-1235/slug")
    draft = LinearDraft(title="Export keeps empty rows", description="d")
    linear_writes._record(scope=scope, session_id="s", key="ticket", source=source, title=draft.title)
    assert row(factory_home, made.item).title == note_title(factory_home, made.item) == "Export keeps empty rows"


async def test_a_providers_title_drops_what_a_person_cant_see(create, providers):
    providers.github[("issues", 7)] = "Fix\nthe \u202eexport\U000e0041 now"
    assert (await create(ISSUE)).item.title == "Fix the export now"


@pytest.mark.parametrize("readable", [True, False])
async def test_a_coordinators_item_takes_its_sources_title(
    api, providers, factory_home, factory_work_item_project, monkeypatch, readable,  # noqa: F811
):
    monkeypatch.setattr(start_box, "active_agent_launch_in_transaction", lambda **_: SimpleNamespace(session_id="coord"))
    providers.linear_fails = None if readable else 500
    item = add_coordinator_work_item(
        db_uri=factory_home.db_uri, owner=OWNER, project_id=factory_work_item_project, session_id="coord",
        title="The agent's words", description="Do it", source=SourceLink(provider="linear", ref="ENG-1234", url=TICKET),
    )
    assert item.title == ("Export drops empty rows" if readable else "The agent's words")
    providers.linear_fails = None
    fill(factory_home)
    assert row(factory_home, item).title == "Export drops empty rows"
