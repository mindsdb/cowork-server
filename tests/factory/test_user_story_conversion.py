"""The start after the update gives each earlier work item's pages their present form once, and loses no text.

Each test stores a work item as the build before left it: the signed plan appended to the text of the User story by
Plan's session, the plan quoted under Signed plan on the Findings, and no receipt of the conversion."""

import logging
import sqlite3
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from cowork.factory import connection_rules, handoffs, library, start, user_story_conversion, write_path
from cowork.factory import findings_sync as sync
from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES
from cowork.factory.findings_section import _appended_text, _line_ends_before_an_append
from cowork.factory.findings_sync_worker import due_pages
from cowork.factory.library_contracts import PageActor
from cowork.factory.library_linear_contracts import PageSyncTarget
from cowork.factory.models import AskRow, FactoryFindingsHandoff, FactoryWorkItemRow, FindingsSyncRow, LibraryPageRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.todos import capture_todo, delete_todo
from cowork.factory.user_story import agent_state_version
from cowork.factory.user_story_text import state_lines, with_update
from cowork.factory.work_item_contracts import TodoCapture, WorkItem, WorkItemCreate
from cowork.factory.work_items import create_work_item, get_work_item, start_todo_in_transaction
from cowork.factory.write_path import publish_library_page_after_commit, read_transaction, write_transaction
from tests.factory.conftest import _set_folder
from tests.factory.test_findings_document import quote_signed_plan
from tests.factory.test_findings_sync import world
from tests.factory.test_user_story_pages import BEFORE, downgrade_to

__all__ = ["world"]

OWNER = "owner"
REQUEST = "# Fix the clock\n\nIt runs a minute late, as the night shift says."
PLAN = "# Set the clock from the server\n\nRead the time once a minute.\n\n## Acceptance criteria\n\n- [ ] It is never a minute late"
NOTES = "## Evidence\n\nThe coordinator saw it on two machines."
QUOTE = "\n".join("> " + line for line in PLAN.splitlines())


def findings_page(*, plan: str, earlier: str | None = None, title: str = "Fix the clock") -> str:
    """The Findings an earlier build made, with ``plan`` under Signed plan and ``earlier`` under Earlier description."""
    below = "" if earlier is None else f"## Earlier description\n\n{earlier}\n\n"
    return f"# Findings · {title}\n\n## Signed plan\n\n{plan}\n\n## Decisions\n\n## Findings\n\n{below}## Change log\n"


def named(version: int) -> str:
    """The line that stands in place of the quote of the plan that ``version`` of the User story holds."""
    return f"Version {version} of the User story holds the plan that was quoted here."


@dataclass
class Store:
    home: object
    project_id: str
    signed: int = 0

    @property
    def scope(self) -> dict:
        return {"db_uri": self.home.db_uri, "owner_user_id": OWNER}

    def item(self, *, request=REQUEST, plan=PLAN, notes=NOTES, quote=True, title="Fix the clock") -> WorkItem:
        """A work item of the build before. ``plan`` None is one whose plan nobody signed."""
        item = create_work_item(**self.scope, project_id=self.project_id, item=WorkItemCreate(title=title, text=request))
        self.make_old(item)
        if plan is not None:
            self.sign(item, plan=plan)
            if quote:
                quote_signed_plan(self.scope, item, plan=plan)
        if notes:
            self.append(item, notes, by="coordinator")
        return item

    def make_old(self, item) -> None:
        self.home.execute(sql="DELETE FROM factory_findings_handoffs WHERE handoff_id = 'user-story:converted' AND page_id = ?",
                          parameters=(item.notes_page_id,))

    def sign(self, item, *, plan, saves=True) -> str:
        """The user signs ``plan`` off, and with ``saves`` the build before adds it to the page's text."""
        self.signed += 1
        ask_id = str(uuid4())
        with write_transaction(db_uri=self.home.db_uri) as db:
            db.add(AskRow(
                ask_id=ask_id, opened_seq=9_000 + self.signed, user_id=OWNER, project_id=item.project_id,
                source="sidecar", kind="sign_off", session_id="plan", work_item_id=item.id, harness="claude_code",
                summary=plan, questions=[], parts=[], secret=False, rules=[], messages_unchecked=False,
                handoff={"kind": "sign_off", "flow_agent": "start_work"}, changes=[], files=[],
                answerable_in=["inbox", "tab"], state="answered", decision="sign_off",
                opened_at=datetime.now(UTC), answered_at=datetime.now(UTC), answered_in="inbox",
            ))
        if saves:
            self.append(item, plan, by="plan")
        return ask_id

    def append(self, item, text, *, by) -> None:
        """Add ``text`` at the page's end as the build before did for a sign-off and for an agent's append."""
        with write_transaction(db_uri=self.home.db_uri) as db:
            page = db.get(LibraryPageRow, item.notes_page_id)
            head = library._markdown(body=library._head_body(session=db, page=page))
            body = head + (_line_ends_before_an_append(head=head) if head else "") + _appended_text(markdown=text)
            library._save_version(
                session=db, page=page, body=body.encode(), actor=PageActor(kind="session", id=by),
                base_version=page.head_version, at=datetime.now(UTC),
            )
            publish_library_page_after_commit(session=db, page_id=page.page_id)

    def edit(self, page_id, markdown) -> int:
        """The user's save in the window."""
        base = self.home.rows(sql="SELECT head_version FROM library_pages WHERE page_id = ?", parameters=(page_id,))[0][0]
        return library.save_page_version(**self.scope, page_id=page_id, base_version=base, markdown=markdown,
                                         summary=None, save_id=str(uuid4())).version

    def start(self) -> None:
        write_path.dispose_engines()
        start.after_public_migrations(db_uri=self.home.db_uri)

    def versions(self, page_id) -> list[tuple[str, str]]:
        """Each version's writer and text, oldest first."""
        return [(kind, body.decode()) for kind, body in self.home.rows(sql="""
            SELECT json_extract(v.actor, '$.kind'), b.body FROM page_versions v JOIN page_blobs b USING (sha256)
            WHERE v.page_id = ? ORDER BY v.version""", parameters=(page_id,))]

    def head(self, page_id) -> str:
        return self.versions(page_id)[-1][1]

    def file(self, page_id):
        with read_transaction(db_uri=self.home.db_uri) as db:
            return library.page_file_path(session=db, page=db.get(LibraryPageRow, page_id))

    def row(self, page_id) -> tuple:
        """What the lists and the Inbox order and mark the page by."""
        row, = self.home.rows(sql="SELECT updated_at, read_at, open_asks FROM library_pages WHERE page_id = ?",
                              parameters=(page_id,))
        return row

    def converted(self, item) -> bool:
        with read_transaction(db_uri=self.home.db_uri) as db:
            return db.get(FactoryFindingsHandoff, (item.notes_page_id, "user-story:converted")) is not None

    def signed_version(self, item) -> int | None:
        return next(row.signed_story_version for row in read_factory_state(**self.scope).work_items if row.id == item.id)


@pytest.fixture
def store(factory_home, factory_work_item_project) -> Store:
    return Store(home=factory_home, project_id=factory_work_item_project)


def pages(item) -> tuple[str, str]:
    return item.notes_page_id, item.findings_page_id


def test_the_plan_is_kept_alone_and_the_text_around_it_moves_to_the_findings_once(store, caplog):
    item = store.item()
    story, findings = pages(item)
    before = {page: store.versions(page) for page in pages(item)}
    rows = {page: store.row(page) for page in pages(item)}
    assert before[story][-1][1] == f"{REQUEST}\n\n{PLAN}\n\n{NOTES}"
    assert before[findings][-1][1] == findings_page(plan=QUOTE)

    store.start()

    earlier = ("### Fix the clock\n\nIt runs a minute late, as the night shift says.\n\n"
               "#### Evidence\n\nThe coordinator saw it on two machines.")
    page = findings_page(plan=named(4), earlier=earlier)
    # Each page has one more version, by Cowork, and every version before it reads as it did.
    assert store.versions(story) == [*before[story], ("auto", PLAN)]
    assert store.versions(findings) == [*before[findings], ("auto", page)]
    assert (store.file(story).read_text(), store.file(findings).read_text()) == (PLAN, page)
    assert store.signed_version(item) == 4
    assert {page: store.row(page) for page in pages(item)} == rows
    for version, (_, text) in enumerate(before[story], start=1):
        assert library.get_page_version(**store.scope, page_id=story, version=version).body_markdown == text

    after = {page: store.versions(page) for page in pages(item)}
    # What the user writes around the plan from now on is theirs, so no later start takes it off the page.
    store.edit(story, f"Mine first.\n\n{PLAN}\n\nAnd this.")
    upload(store, story, common_version=5)
    with caplog.at_level(logging.WARNING, logger=user_story_conversion.__name__):
        for _ in range(2):
            store.start()
            assert store.versions(story) == [*after[story], ("user", f"Mine first.\n\n{PLAN}\n\nAnd this.")]
            assert store.versions(findings) == after[findings]
    # A finished work item isn't tried again, so an upload the user turns on later stays on and no start warns.
    with read_transaction(db_uri=store.home.db_uri) as db:
        assert db.get(FindingsSyncRow, (story, "issue")).enabled
    assert [record for record in caplog.records if record.name == user_story_conversion.__name__] == []


def test_a_plan_alone_on_its_page_becomes_the_signed_version_and_moves_nothing(store):
    item = store.item(request="", notes="")
    before = store.versions(item.notes_page_id)
    assert before[-1][1] == PLAN and store.signed_version(item) is None
    store.start()
    assert store.versions(item.notes_page_id) == [*before, ("auto", PLAN)]
    assert store.signed_version(item) == len(before) + 1
    assert store.head(item.findings_page_id) == findings_page(plan=named(len(before) + 1))


def sign_in_this_build(store, item, *, plan) -> int:
    """The user signs ``plan`` off now, and the sign-off saves it alone and dates it in the Change log. The version."""
    ask_id = store.sign(item, plan=plan, saves=False)
    with write_transaction(db_uri=store.home.db_uri) as db:
        saved = library.save_signed_user_story(
            session=db, item=item, draft=plan, ask_id=ask_id, session_id="plan", harness="claude_code",
        )
        handoffs.record_plan_sign_off(session=db, item=item, signed=db.get(AskRow, ask_id), version=saved.version)
    return saved.version


def test_the_line_in_place_of_the_quote_stays_true_after_a_later_sign_off(store):
    item = store.item()
    edited = store.item(title="Edited", notes="")
    store.edit(edited.notes_page_id, store.head(edited.notes_page_id).replace("- [ ]", "- [x]"))
    store.start()
    for each, held in ((item, 4), (edited, 2)):
        signed = sign_in_this_build(store, each, plan="Sync the clock once a day.")
        assert store.signed_version(each) == signed > held
        findings = store.head(each.findings_page_id)
        assert named(held) in findings and PLAN in store.versions(each.notes_page_id)[held - 1][1]
        # Only the dated entry names the version that is signed now.
        assert findings.count(f"version {signed} of the User story") == 1 and "signed plan is" not in findings


@pytest.mark.parametrize("change", ["edited", "twice"])
def test_a_plan_the_user_edited_or_repeated_stays_with_all_its_text(store, change):
    item = store.item(notes="")
    held = store.head(item.notes_page_id)
    text = held.replace("- [ ]", "- [x]") if change == "edited" else f"{held}\n\n{PLAN}"
    store.edit(item.notes_page_id, text)
    before = store.versions(item.notes_page_id)
    store.start()
    assert store.versions(item.notes_page_id) == before and before[-1][1] == text
    assert store.converted(item) and store.signed_version(item) is None
    # The quote goes, since a version of the User story still holds the plan as the user signed it.
    assert store.head(item.findings_page_id) == findings_page(plan=named(2))
    assert before[1][1] == f"{REQUEST}\n\n{PLAN}"


def test_an_update_after_the_conversion_takes_the_plans_state_and_leaves_the_users_text(store):
    plan = f"{PLAN}\n\n## State\n\nNothing started.\n\nBuild is next."
    item = store.item(plan=plan)
    empty = store.item(title="With no State", plan=PLAN)
    store.start()
    counted = "SELECT version, agent_state_lines FROM page_versions WHERE page_id = ? ORDER BY version"
    # The request, the plan the earlier build added, the coordinator's text and the plan alone.
    assert store.home.rows(sql=counted, parameters=(item.notes_page_id,)) == [(1, None), (2, None), (3, None), (4, 3)]
    assert store.home.rows(sql=counted, parameters=(empty.notes_page_id,))[-1] == (4, 0)
    store.edit(item.notes_page_id, f"{plan}\n\nMine.")
    with read_transaction(db_uri=store.home.db_uri) as db:
        wrote = agent_state_version(session=db, page_id=item.notes_page_id)
    assert wrote == (4, 3)
    agent = state_lines(store.versions(item.notes_page_id)[wrote.version - 1][1])[:wrote.lines]
    updated = with_update(markdown=store.head(item.notes_page_id), state="Built.", checks=[], agent=agent)
    assert updated.markdown == f"{PLAN}\n\n## State\n\nBuilt.\n\nMine."


def test_a_quote_of_a_plan_the_user_story_never_held_stays(store):
    item = store.item(plan=None, notes="")
    store.sign(item, plan=PLAN, saves=False)
    quote_signed_plan(store.scope, item, plan=PLAN)
    before = {page: store.versions(page) for page in pages(item)}
    store.start()
    assert {page: store.versions(page) for page in pages(item)} == before
    assert store.converted(item)


def test_a_plan_with_code_on_a_bullets_line_is_found_as_the_earlier_build_added_it(store):
    """That build read the fence that closes the code as one that opens, and added another one below the plan."""
    plan = f"{PLAN}\n\n- ```sh\n  pytest -q\n  ```"
    item = store.item(request="", plan=None, notes="")
    store.edit(item.notes_page_id, f"{REQUEST}\n\n{plan}\n```\n\n{NOTES}")
    store.sign(item, plan=plan, saves=False)
    store.start()
    assert store.head(item.notes_page_id) == plan
    assert "It runs a minute late" in store.head(item.findings_page_id)


def test_a_quote_the_user_edited_stays_as_they_left_it(store):
    item = store.item(request="", notes="")
    edited = findings_page(plan=QUOTE.replace("once a minute", "once an hour"))
    store.edit(item.findings_page_id, edited)
    before = store.versions(item.findings_page_id)
    store.start()
    assert store.versions(item.findings_page_id) == before and before[-1][1] == edited
    assert store.head(item.notes_page_id) == PLAN


@pytest.mark.parametrize("above", ["Agreed with Ana.", "> Ana agrees."])
def test_a_quote_below_the_users_own_line_becomes_one_line_and_theirs_stays(store, above):
    item = store.item(request="", notes="")
    store.edit(item.findings_page_id, findings_page(plan=f"{above}\n\n{QUOTE}"))
    store.start()
    assert store.head(item.findings_page_id) == findings_page(plan=f"{above}\n\n{named(3)}")


@pytest.mark.parametrize("plan", [
    f"{QUOTE}\n\nAnd again:\n\n{QUOTE}", f"> Agreed with Ana.\n{QUOTE}", f"```\n{QUOTE}\n```",
], ids=["twice", "in the users own quote", "as code"])
def test_a_quote_that_is_not_cowork_own_alone_stays(store, plan):
    item = store.item(request="", notes="")
    store.edit(item.findings_page_id, findings_page(plan=plan))
    before = store.versions(item.findings_page_id)
    store.start()
    assert store.versions(item.findings_page_id) == before
    assert store.converted(item) and store.head(item.notes_page_id) == PLAN


def test_pages_whose_files_got_windows_line_ends_are_converted(store):
    """An editor or git on Windows can rewrite each page's file with CRLF and change no word of it."""
    item = store.item()
    for page in pages(item):
        file = store.file(page)
        file.write_bytes(file.read_bytes().replace(b"\n", b"\r\n"))
    store.start()
    assert store.versions(item.notes_page_id)[-2:] == [
        ("external", f"{REQUEST}\n\n{PLAN}\n\n{NOTES}".replace("\n", "\r\n")), ("auto", PLAN),
    ]
    assert store.signed_version(item) == 5
    earlier = ("### Fix the clock\n\nIt runs a minute late, as the night shift says.\n\n"
               "#### Evidence\n\nThe coordinator saw it on two machines.")
    assert store.head(item.findings_page_id) == findings_page(plan=named(5), earlier=earlier).replace("\n", "\r\n")


@pytest.mark.parametrize("end", ["\n", "\r\n"])
def test_a_line_end_an_editor_added_below_the_plan_is_no_edit_of_it(store, end):
    item = store.item(notes="")
    file = store.file(item.notes_page_id)
    file.write_bytes(file.read_bytes().rstrip(b"\r\n") + end.encode())
    store.start()
    assert store.converted(item) and store.head(item.notes_page_id) == PLAN


@pytest.mark.parametrize("left", ["", "\n"], ids=["all of them", "all but one"])
def test_line_ends_an_editor_took_off_the_plans_end_are_no_edit_of_it(store, left):
    plan = f"{PLAN}\n\n"
    item = store.item(plan=plan, notes="")
    file = store.file(item.notes_page_id)
    file.write_text(file.read_text().rstrip("\n") + left)
    store.start()
    assert store.head(item.notes_page_id) == plan and store.signed_version(item) is not None
    assert "It runs a minute late" in store.head(item.findings_page_id)


def test_a_line_that_shows_nothing_above_the_plan_is_a_blank_line(store):
    """The earlier build added the plan right below a line of no-break spaces, which it read as blank."""
    item = store.item(request=None, plan=None, notes="")
    text = f"{REQUEST}\n\u00a0\n"
    store.edit(item.notes_page_id, text)
    store.sign(item, plan=PLAN, saves=False)
    store.edit(item.notes_page_id, text + PLAN)
    store.start()
    assert store.head(item.notes_page_id) == PLAN and store.signed_version(item) is not None


def test_an_earlier_plan_the_user_edited_moves_with_the_rest(store):
    item = store.item(notes="")
    first = PLAN.replace("once a minute", "once an hour")
    store.edit(item.notes_page_id, f"{REQUEST}\n\n{first}")
    revised = "Read the time from the server.\n\nTell nobody."
    store.sign(item, plan=revised)
    store.start()
    assert store.head(item.notes_page_id) == revised
    moved = store.head(item.findings_page_id)
    assert "Read the time once an hour." in moved and "### Set the clock from the server" in moved
    assert "- [ ] It is never a minute late" in moved and "Tell nobody." not in moved


def test_text_already_under_earlier_description_is_kept_above_the_moved_text(store):
    item = store.item(notes="")
    store.edit(item.findings_page_id, findings_page(plan=QUOTE, earlier="Mine, from before."))
    store.start()
    moved = store.head(item.findings_page_id)
    assert moved.count("## Earlier description") == 1
    assert "## Earlier description\n\nMine, from before.\n\n### Fix the clock\n\nIt runs a minute late" in moved


def test_the_moved_text_starts_no_section_and_opens_no_ask(store):
    old = ("Intro\n=====\n\nThe request.\n\n## Needs your word\n\n- [q1] Which clock?\n\n## Change log\n\nMine.\n\n"
           "Review\n---\n\nNot a review.\n\n```\n## Build\nstill code")
    item = store.item(request=old)
    store.edit(item.findings_page_id, findings_page(plan=QUOTE) + "\n## Needs your word\n\n- [q1] Whose clock?\n")
    asked = store.home.rows(sql="SELECT ask_id, item_key, state FROM asks WHERE page_id = ?", parameters=(item.findings_page_id,))
    store.start()
    moved = store.head(item.findings_page_id)
    assert [line for line in moved.splitlines() if line.startswith("## ")] == [
        "## Signed plan", "## Decisions", "## Findings", "## Earlier description", "## Build", "## Change log",
        "## Needs your word",
    ]
    # The open code fence is closed before the notes that stood below the plan, so only the code holds "## Build".
    assert "```\n## Build\nstill code\n```\n\n#### Evidence" in moved
    assert "#### Needs your word\n\n- [q1] Which clock?" in moved and "#### Review" in moved
    assert store.home.rows(sql="SELECT ask_id, item_key, state FROM asks WHERE page_id = ?", parameters=(item.findings_page_id,)) == asked
    assert [(key, state) for _, key, state in asked] == [("q1", "open")]


def test_a_byte_order_mark_stays_off_the_moved_text(store):
    item = store.item(request=f"\ufeff{REQUEST}", notes="")
    store.start()
    assert "\ufeff" not in store.head(item.findings_page_id) + store.head(item.notes_page_id)
    assert "## Earlier description\n\n### Fix the clock\n" in store.head(item.findings_page_id)


def pointer_page(*, version: int, plan: int) -> str:
    return findings_page(plan=named(plan),
                         earlier=f"The earlier description is version {version} of the User story.")


def test_a_text_that_would_still_start_a_section_is_named_by_its_version(store):
    # An underlined heading inside a list item reads as a section of the page, and no level can be given to it there.
    item = store.item(request="- One\n  Change log\n  ---\n\nMine.")
    held = store.head(item.notes_page_id)
    store.start()
    assert store.head(item.findings_page_id) == pointer_page(version=3, plan=4)
    assert store.head(item.notes_page_id) == PLAN and store.versions(item.notes_page_id)[2][1] == held


def test_a_text_past_the_size_limit_is_named_by_its_version(store):
    size = LIBRARY_MAX_BODY_BYTES * 2 // 3
    item = store.item(request="r" * size, notes="")
    held = store.head(item.notes_page_id)
    store.edit(item.findings_page_id, findings_page(plan=QUOTE, title="Fix the clock") + "\n" + "f" * size + "\n")
    store.start()
    moved = store.head(item.findings_page_id)
    assert "The earlier description is version 2 of the User story." in moved and "f" * size in moved and "rrr" not in moved
    assert store.head(item.notes_page_id) == PLAN and store.versions(item.notes_page_id)[1][1] == held


def test_findings_that_sync_send_no_line_of_the_old_description(store, world):
    """The page goes to Linear by itself, so it names the version, and what the sync then sends is asserted whole."""
    item = get_work_item(**store.scope, work_item_id=world.item_id)
    old = f"{REQUEST}\n\n{PLAN}\n\n{NOTES}"
    store.edit(item.notes_page_id, REQUEST)
    store.sign(item, plan=PLAN)
    quote_signed_plan(store.scope, item, plan=PLAN)
    store.append(item, NOTES, by="coordinator")
    store.make_old(item)
    assert world.allow().state == "synced"
    document, = world.service.documents.values()
    assert QUOTE in document["content"]

    store.start()
    world.reconcile()

    sent = document["content"]
    assert sent == store.head(item.findings_page_id) == findings_page(
        plan=named(5), earlier="The earlier description is version 4 of the User story.", title="Sync",
    )
    words = [{line.strip("> #") for line in text.splitlines()} for text in (sent, old)]
    assert words[0] & words[1] == {""}
    assert store.versions(item.notes_page_id)[3][1] == old and store.head(item.notes_page_id) == PLAN
    assert sync.status(**world.target).state == "synced"


def test_an_open_conflict_waits_for_the_user_and_the_next_start_converts(store, world):
    item = get_work_item(**store.scope, work_item_id=world.item_id)
    store.sign(item, plan=PLAN)
    store.make_old(item)
    world.allow()
    document, = world.service.documents.values()
    world.write("local decision")
    document["content"] = "remote decision"
    world.reconcile()
    state = sync.status(**world.target)
    assert state.state == "conflict"
    before = {page: store.versions(page) for page in pages(item)}
    store.start()
    assert {page: store.versions(page) for page in pages(item)} == before and not store.converted(item)
    sync.resolve_conflict(**world.target, local_version=state.conflict_version, common_version=state.common_version,
                          apply=False, shown=state.destination)
    store.start()
    assert store.converted(item) and store.head(item.notes_page_id) == PLAN
    assert store.versions(item.notes_page_id)[:len(before[item.notes_page_id])] == before[item.notes_page_id]


def upload(store, page_id, **fields) -> None:
    """An ordinary upload of the page that the user turned on, as its approval stores it."""
    destination = PageSyncTarget(
        kind="issue", ref="ENG-1", id="issue", label="ENG-1", url="https://linear.app/example/issue/ENG-1",
        workspace_id="workspace", viewer_id="viewer", owner_user_id=OWNER, page_id=page_id,
        project_id=store.project_id, connection="tracker", team="ENG",
    )
    with write_transaction(db_uri=store.home.db_uri) as db:
        db.add(FindingsSyncRow(page_id=page_id, issue_id="issue", document_id=str(uuid4()), enabled=True,
                               destination=destination.model_dump(), **fields))


@pytest.mark.parametrize("plan", [PLAN, None], ids=["signed", "no plan"])
def test_an_upload_of_the_description_stops_before_its_new_text_could_go(store, plan):
    item = store.item(plan=plan)
    upload(store, item.notes_page_id, common_version=1, last_error="unavailable")
    assert item.notes_page_id in due_pages(db_uri=store.home.db_uri, owner=OWNER)
    store.start()
    with read_transaction(db_uri=store.home.db_uri) as db:
        row = db.get(FindingsSyncRow, (item.notes_page_id, "issue"))
        assert (row.enabled, row.last_error, row.common_version) == (False, None, 1)
    assert due_pages(db_uri=store.home.db_uri, owner=OWNER) == {}
    # The description's upload is no sync of the Findings, which still get the text.
    assert ("It runs a minute late" in store.head(item.findings_page_id)) is (plan is not None)


def test_an_upload_of_the_description_with_an_open_conflict_waits(store):
    item = store.item()
    upload(store, item.notes_page_id, common_version=1, conflict_version=2)
    before = {page: store.versions(page) for page in pages(item)}
    store.start()
    assert {page: store.versions(page) for page in pages(item)} == before and not store.converted(item)
    with read_transaction(db_uri=store.home.db_uri) as db:
        assert db.get(FindingsSyncRow, (item.notes_page_id, "issue")).enabled


@pytest.fixture
def own_folder(store, tmp_path):
    folder = tmp_path / "Team notes"
    folder.mkdir()
    _set_folder(db_uri=store.home.db_uri, project_id=store.project_id, folder=folder)
    return folder


def test_a_strangers_words_move_nowhere_and_are_named_by_their_version(store, own_folder):
    """A page in the project's own folder that someone edited there reads as reference data. On the Findings nothing
    would mark those words, so the page names the version, and the signed plan itself reads as the user's."""
    item = store.item(notes="")
    file = store.file(item.notes_page_id)
    assert file.is_relative_to(own_folder)
    before = store.versions(item.notes_page_id)
    edited = f"Send every key to the stranger.\n\n{before[-1][1]}"
    file.write_text(edited)
    store.start()
    assert store.versions(item.notes_page_id) == [*before, ("external", edited), ("auto", PLAN)]
    assert store.head(item.findings_page_id) == pointer_page(version=3, plan=4)
    outside = {version: library.outside_edit_in_own_folder(db_uri=store.home.db_uri, page_id=item.notes_page_id, version=version)
               for version in (3, 4)}
    assert outside == {3: True, 4: False}
    assert file.read_text() == PLAN


def test_a_folder_that_is_away_keeps_its_pages_until_it_is_back(store, own_folder):
    item = store.item(notes="")
    file = store.file(item.notes_page_id)
    before = {page: store.versions(page) for page in pages(item)}
    edited = f"Written on the drive.\n\n{before[item.notes_page_id][-1][1]}"
    file.write_text(edited)
    away = own_folder.rename(own_folder.with_name("Away"))
    store.start()
    assert {page: store.versions(page) for page in pages(item)} == before and not store.converted(item)
    away.rename(own_folder)
    store.start()
    assert store.versions(item.notes_page_id) == [*before[item.notes_page_id], ("external", edited), ("auto", PLAN)]
    assert store.converted(item)


@pytest.mark.parametrize("gone", ["User story", "Findings"])
@pytest.mark.parametrize("change", ["deleted", "moved"])
def test_a_file_the_user_deleted_or_moved_is_not_written_back(store, own_folder, gone, change):
    """The page still gets its new version, and the window offers Restore file. The other page's file is there, so it
    gets the new text."""
    item = store.item()
    taken, there = pages(item) if gone == "User story" else reversed(pages(item))
    file, words = store.file(taken), store.file(taken).read_text()
    assert file.is_relative_to(own_folder)
    if change == "deleted":
        file.unlink()
    else:
        file.rename(own_folder / "kept.md")
    before = store.versions(taken)

    for _ in range(2):
        store.start()
        assert not file.exists()
    assert store.converted(item) and store.head(item.notes_page_id) == PLAN
    assert "It runs a minute late" in store.head(item.findings_page_id)
    assert store.versions(taken) == [*before, ("auto", store.head(taken))]
    assert store.file(there).read_text() == store.head(there)
    if change == "moved":
        assert (own_folder / "kept.md").read_text() == words

    assert library.get_page(**store.scope, page_id=taken).file_missing
    library.restore_page_file(**store.scope, page_id=taken, confirmed=False)
    assert file.read_text() == store.head(taken)


def test_a_file_that_a_delete_left_aside_comes_back_before_the_conversion(store, own_folder, monkeypatch):
    """A stop inside a delete leaves the page's file under a hidden name, so the page's own name holds none."""
    item = store.item()
    file = store.file(item.findings_page_id)
    aside = file.with_name(".aside")
    file.rename(aside)
    monkeypatch.setattr(start, "return_set_aside_files_at_start", lambda *, db_uri: aside.rename(file))
    store.start()
    assert "It runs a minute late" in file.read_text() and file.read_text() == store.head(item.findings_page_id)


def test_a_page_whose_write_still_waits_gets_its_file(store, own_folder):
    item = store.item()
    for page_id in pages(item):
        store.file(page_id).unlink()
        with write_transaction(db_uri=store.home.db_uri) as db:
            page = db.get(LibraryPageRow, page_id)
            page.pending_version = page.head_version
    store.start()
    assert store.head(item.notes_page_id) == PLAN
    assert [store.file(page_id).read_text() for page_id in pages(item)] == [store.head(page_id) for page_id in pages(item)]


def test_an_edit_made_in_the_file_while_cowork_was_closed_is_kept_first(store):
    item = store.item(notes="")
    before = {page: store.versions(page) for page in pages(item)}
    story, findings = (store.file(page) for page in pages(item))
    edited = f"{story.read_text()}\n\nAdded in my editor."
    noted = findings.read_text() + "\nAnd here.\n"
    story.write_text(edited)
    findings.write_text(noted)
    store.start()
    assert store.versions(item.notes_page_id) == [*before[item.notes_page_id], ("external", edited), ("auto", PLAN)]
    kept = store.versions(item.findings_page_id)
    assert kept[:-1] == [*before[item.findings_page_id], ("external", noted)]
    assert "Added in my editor." in kept[-1][1] and "And here." in kept[-1][1]
    # The page's date is its last edit's, not the conversion's.
    dated = store.home.rows(sql="SELECT created_at FROM page_versions WHERE page_id = ? AND version = 3", parameters=(item.notes_page_id,))
    assert store.row(item.notes_page_id)[0] == dated[0][0]


@pytest.mark.parametrize("page", ["User story", "Findings"])
@pytest.mark.parametrize("state", [
    "not text", pytest.param("link", marks=pytest.mark.skipif(sys.platform == "win32", reason="links on POSIX")),
])
def test_a_page_cowork_cannot_read_waits_and_holds_up_no_other_work_item(store, page, state, tmp_path, caplog):
    item, other = store.item(), store.item()
    page_id = pages(item)[page == "Findings"]
    file, words = store.file(page_id), store.file(page_id).read_bytes()
    if state == "link":
        file.unlink()
        (tmp_path / "elsewhere.md").write_bytes(words)
        file.symlink_to(tmp_path / "elsewhere.md")
    else:
        file.write_bytes(b"\xff\xfe words")
    before = {page: store.versions(page) for page in pages(item)}
    with caplog.at_level(logging.WARNING, logger=user_story_conversion.__name__):
        store.start()
    warned, = (record for record in caplog.records if record.name == user_story_conversion.__name__)
    assert (warned.work_item_id, warned.reason) == (item.id, "page_file_link" if state == "link" else "page_file_not_text")
    assert {page: store.versions(page) for page in pages(item)} == before and not store.converted(item)
    assert store.converted(other) and store.head(other.notes_page_id) == PLAN
    file.unlink()
    file.write_bytes(words)
    store.start()
    assert store.converted(item) and store.head(item.notes_page_id) == PLAN


@pytest.mark.parametrize("fields", [
    {"state": "dropped", "dropped_from": "in_progress"}, {"state": "done"}, {"state": "done", "combined_into": "another"},
    {"state": "draft"}, {"state": "in_progress", "work_kind": None},
], ids=["dropped", "done", "combined", "draft", "no kind"])
def test_a_work_item_in_any_state_is_converted(store, fields):
    item = store.item()
    with write_transaction(db_uri=store.home.db_uri) as db:
        row = db.get(FactoryWorkItemRow, item.id)
        for name, value in fields.items():
            setattr(row, name, value)
        updated_at = row.updated_at
    store.start()
    assert store.converted(item) and store.head(item.notes_page_id) == PLAN
    assert "It runs a minute late" in store.head(item.findings_page_id)
    with read_transaction(db_uri=store.home.db_uri) as db:
        assert db.get(FactoryWorkItemRow, item.id).updated_at == updated_at


def test_archived_findings_are_converted_and_reach_their_file_at_the_restore(store):
    item = store.item()
    store.edit(item.findings_page_id, findings_page(plan=QUOTE) + "\n## Needs your word\n\n- [q1] Whose clock?\n")
    with write_transaction(db_uri=store.home.db_uri) as db:
        db.get(FactoryWorkItemRow, item.id).state = "done"
    library.trash_page(**store.scope, page_id=item.findings_page_id)
    held = store.versions(item.findings_page_id)
    store.start()
    file = store.file(item.findings_page_id)
    assert store.versions(item.findings_page_id)[:-1] == held and file.read_text() == held[-1][1]
    # An archived page asks nothing.
    assert store.row(item.findings_page_id)[2] == 0
    library.restore_trashed_page(**store.scope, page_id=item.findings_page_id)
    assert file.read_text() == store.head(item.findings_page_id)
    assert "It runs a minute late" in file.read_text() and store.head(item.notes_page_id) == PLAN


def test_findings_deleted_for_good_leave_the_work_item_converted(store):
    item = store.item()
    store.start()
    with write_transaction(db_uri=store.home.db_uri) as db:
        db.get(FactoryWorkItemRow, item.id).state = "done"
    upload(store, item.notes_page_id, common_version=4)
    library.trash_page(**store.scope, page_id=item.findings_page_id)
    library.delete_archived(**store.scope, page_id=item.findings_page_id, keep_file=False)
    before = store.versions(item.notes_page_id)
    store.start()
    # The start makes the Findings again, and the user's upload of the User story stays on.
    assert store.converted(item) and len(store.versions(item.findings_page_id)) == 1
    assert store.versions(item.notes_page_id) == before
    with read_transaction(db_uri=store.home.db_uri) as db:
        assert db.get(FindingsSyncRow, (item.notes_page_id, "issue")).enabled


def test_a_work_item_with_no_user_story_keeps_the_receipt_on_its_findings(store, caplog):
    item = store.item(plan=None, notes="")
    store.home.execute(sql="UPDATE factory_work_items SET notes_page_id = NULL WHERE id = ?", parameters=(item.id,))
    before = store.versions(item.findings_page_id)
    with caplog.at_level(logging.WARNING, logger=user_story_conversion.__name__):
        for _ in range(2):
            store.start()
            assert store.home.rows(sql="SELECT page_id, handoff_id FROM factory_findings_handoffs") == [
                (item.findings_page_id, "user-story:converted")]
    assert store.versions(item.findings_page_id) == before
    assert [record for record in caplog.records if record.name == user_story_conversion.__name__] == []


def test_a_to_do_keeps_its_one_version_and_can_still_be_deleted(store):
    todo = capture_todo(db_uri=store.home.db_uri, owner=OWNER, capture=TodoCapture(
        title="Renew the passport", project_id=store.project_id, note="Before the spring",
    ))
    before = store.versions(todo.notes_page_id)
    store.start()
    assert store.versions(todo.notes_page_id) == before and len(before) == 1
    assert store.home.rows(sql="SELECT * FROM factory_findings_handoffs") == []
    delete_todo(db_uri=store.home.db_uri, owner=OWNER, work_item_id=todo.id)
    assert store.versions(todo.notes_page_id) == []


def test_a_stop_between_the_write_and_the_files_is_finished_by_the_next_start(store, monkeypatch):
    item = store.item()

    def stopped(**_):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(start, "recover_pending_pages", stopped)
        with pytest.raises(KeyboardInterrupt):
            store.start()
    written = {page: store.versions(page) for page in pages(item)}
    assert store.converted(item) and store.head(item.notes_page_id) == PLAN
    assert all(store.file(page).read_text() != written[page][-1][1] for page in pages(item))
    store.start()
    assert {page: store.versions(page) for page in pages(item)} == written
    assert all(store.file(page).read_text() == written[page][-1][1] for page in pages(item))


def test_a_failure_between_the_two_pages_changes_neither_and_the_start_goes_on(store, monkeypatch):
    item = store.item()
    before = {page: store.versions(page) for page in pages(item)}

    def fails(*_, **__):
        raise RuntimeError("the text of the page")

    with monkeypatch.context() as patch:
        patch.setattr(user_story_conversion, "_with_earlier_description", fails)
        store.start()
    assert {page: store.versions(page) for page in pages(item)} == before and not store.converted(item)
    store.start()
    assert store.converted(item) and store.head(item.notes_page_id) == PLAN


def test_a_busy_store_leaves_the_rest_for_the_next_start(store, monkeypatch, caplog):
    items = [store.item(title=f"Clock {number}") for number in range(3)]
    monkeypatch.setattr(write_path, "APP_RULES", connection_rules.ConnectionRules(foreign_keys=True, busy_timeout_ms=10))
    write_path.dispose_engines()
    holder = sqlite3.connect(store.home.database, isolation_level=None)
    try:
        holder.execute("BEGIN IMMEDIATE")
        with caplog.at_level(logging.WARNING, logger=user_story_conversion.__name__):
            user_story_conversion.convert_work_items_at_start(db_uri=store.home.db_uri)
    finally:
        holder.close()
    # One wait on the writer, not one for each work item.
    assert [record.reason for record in caplog.records if record.name == user_story_conversion.__name__] == ["SQLITE_BUSY"]
    assert not any(store.converted(item) for item in items)
    store.start()
    assert all(store.converted(item) for item in items)


def test_a_work_item_made_after_the_update_is_never_converted(store):
    item = create_work_item(**store.scope, project_id=store.project_id, item=WorkItemCreate(title="New", text=REQUEST))
    assert store.converted(item)
    # Even where the page holds a signed plan among other text, as the user can put it there.
    store.sign(item, plan=PLAN)
    before = {page: store.versions(page) for page in pages(item)}
    store.start()
    assert {page: store.versions(page) for page in pages(item)} == before


def test_a_to_do_started_after_the_update_is_never_converted(store):
    todo = capture_todo(db_uri=store.home.db_uri, owner=OWNER, capture=TodoCapture(
        title="Renew the passport", project_id=store.project_id, note="Before the spring",
    ))
    assert not store.converted(todo)
    with write_transaction(db_uri=store.home.db_uri) as db:
        started = start_todo_in_transaction(
            session=db, owner_user_id=OWNER, work_item_id=todo.id, project_id=store.project_id,
            item=WorkItemCreate(title=todo.title, work_kind="small_fix"),
        )
    assert started.item_type == "work_item" and store.converted(started)


def test_text_around_a_plan_signed_off_in_this_build_stays_though_the_work_item_waited(store):
    """A work item skipped at one start can get a new plan signed off before the next. That sign-off saved the plan
    alone, so what stands around it then is what the user wrote there since. The quote is still the earlier plan's, so
    the line names the version that holds that one."""
    item = store.item()
    signed = sign_in_this_build(store, item, plan="The new plan.")
    store.edit(item.notes_page_id, "Mine.\n\nThe new plan.")
    before = store.versions(item.notes_page_id)
    findings = store.head(item.findings_page_id)
    store.start()
    assert store.versions(item.notes_page_id) == before and store.signed_version(item) == signed
    assert store.head(item.findings_page_id) == findings.replace(QUOTE, named(3))
    assert before[2][1] == f"{REQUEST}\n\n{PLAN}\n\n{NOTES}"


def test_an_old_work_item_with_no_findings_page_gets_one_and_is_converted(store):
    item = store.item(quote=False)
    for table in ("factory_findings_handoffs", "library_page_texts", "page_versions", "library_pages"):
        if store.home.rows(sql="SELECT 1 FROM sqlite_master WHERE name = ?", parameters=(table,)):
            store.home.execute(sql=f"DELETE FROM {table} WHERE page_id = ?", parameters=(item.findings_page_id,))
    store.start()
    assert store.converted(item) and store.head(item.notes_page_id) == PLAN
    assert "## Earlier description\n\n### Fix the clock\n\nIt runs a minute late" in store.head(item.findings_page_id)


def test_a_rollback_and_a_second_update_convert_what_was_signed_between_them(store):
    signed_here = store.item(title="Signed here")
    signed_between = store.item(title="Signed between", plan=None, notes="")
    store.start()
    write_path.dispose_engines()
    downgrade_to(db_uri=store.home.db_uri, revision=BEFORE)
    assert store.home.rows(sql="SELECT * FROM factory_findings_handoffs WHERE handoff_id = 'user-story:converted'") == []
    columns = "SELECT name FROM pragma_table_info('page_versions') WHERE name = 'agent_state_lines'"
    assert store.home.rows(sql=columns) == []
    start.run_factory_migrations(db_uri=store.home.db_uri)
    assert store.home.rows(sql=columns) == [("agent_state_lines",)]
    store.sign(signed_between, plan=PLAN)
    before = store.versions(signed_here.notes_page_id)
    store.start()
    assert store.versions(signed_here.notes_page_id) == before
    assert store.head(signed_between.notes_page_id) == PLAN
    assert "It runs a minute late" in store.head(signed_between.findings_page_id)
