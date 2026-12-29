"""Plan's draft waits in its sign-off, and becomes the work item's User story when the person signs off."""

import ast
from datetime import UTC, datetime
from pathlib import Path

import pytest

from cowork.capability_tokens import CapabilityRecord, SessionScope
from cowork.coding.redaction import MAX_SANITIZED_CHARS, MAX_SANITIZED_STRING_CHARS
from cowork.factory import library
from cowork.factory.ask_answers import prepare_opening, shows_start_draft
from cowork.factory.ask_broker import settle_in_transaction
from cowork.factory.ask_records import Ask, Handoff, Proposal
from cowork.factory.contract import (
    LIBRARY_MAX_BODY_BYTES, SESSION_END_PATH, START_DRAFT_MAX_CHARS, START_DRAFT_SIGN_OFF_REFUSALS,
)
from cowork.factory.library import get_page_version
from cowork.factory.mcp_tools import STEP_DONE, TOOLS
from cowork.factory.models import AskRow, FactoryWorkItemRow, LibraryPageRow
from cowork.factory.session_launches import active_launch_in_transaction
from cowork.factory.work_items import get_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_handoff_answers as handoff_answers
from tests.factory import test_start_box as start_box
from tests.factory.test_handoffs import asks, end_event, running
from tests.factory.test_launch_go import DESKTOP, OWNER
from tests.factory.test_work_item_note_append import TOOL, member, note_reports, note_text, versions
from tests.factory.work_item_reads import mcp_call, read_whole

caller = mcp.caller
api = start_box.api
body = start_box.body

SENTENCE = "Check the upload client's retry path and the tests that cover it.\n"


def draft_of(size: int) -> str:
    """A draft of ``size`` characters that no redaction changes."""
    text = "## Draft\n\n" + SENTENCE * (size // len(SENTENCE) + 1)
    return text[:size - 1] + "."


async def work_item_get(client, token, item):
    """``work_item_get`` over MCP, read whole."""
    return await read_whole(mcp_call(client, token), item.id)


async def user_story(client, token, item):
    return (await work_item_get(client, token, item))["user_story"]


async def answer(web, ask, decision, **fields):
    return await web.post(f"/api/v1/factory/asks/{ask.ask_id}/answer", headers=start_box.START,
                          json={"decision": decision, "opened_seq": ask.opened_seq, **fields})


def reports(factory_home, item):
    """Each ``report.written`` of the work item, on any page: its page and its kind."""
    return factory_home.rows(
        sql="""SELECT json_extract(data, '$.page_id'), json_extract(data, '$.report_kind') FROM factory_events
               WHERE kind = 'report.written' AND work_item_id = ? ORDER BY seq""",
        parameters=(item.id,),
    )


def version_text(scope, item, version):
    """The text of ``version`` of the work item's User story."""
    return get_page_version(
        db_uri=scope.db_uri, owner_user_id=scope.user_id, page_id=item.notes_page_id, version=version,
    ).body_markdown


def test_the_bound_is_its_own_and_larger_than_a_display_strings():
    assert START_DRAFT_MAX_CHARS == 65_536
    assert MAX_SANITIZED_STRING_CHARS == 8_192
    # The agent reads the bound in the tool's own description.
    assert "Keep the draft within 65,536 characters" in STEP_DONE.description
    assert "adds the draft to the work item's description" in STEP_DONE.description


@pytest.mark.parametrize("size", [9_000, 60_000, START_DRAFT_MAX_CHARS])
async def test_signing_off_makes_the_whole_draft_the_user_storys_next_version_once(
    caller, api, factory_home, factory_work_item_project, size,
):
    item, scope, sid, token, client = running(caller, factory_work_item_project)
    original = await user_story(client, token, item)
    draft = draft_of(size)
    assert len(draft) == size

    receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=draft)
    gate, = asks(scope)
    assert (receipt, gate.summary) == ({"gate_ask_id": gate.ask_id}, draft)
    # Submitting the draft writes nothing to the User story.
    assert await user_story(client, token, item) == original
    assert reports(factory_home, item) == []

    async with api as web:
        signed = await answer(web, gate, "sign_off")
        assert signed.status_code == 200, signed.text
        expected = {"version": original["version"] + 1, "markdown": draft}
        # The Sign off itself writes the User story's file, before any read asks for the page.
        held = note_text(factory_home, item.notes_page_id)
        assert held == expected["markdown"]
        assert await user_story(client, token, item) == expected
        # One new version by Plan's session holds the plan, and the request stays version 1.
        assert versions(factory_home, item.notes_page_id) == [
            (1, None, "user", scope.user_id), (2, 1, "session", sid),
        ]
        assert version_text(scope, item, 1) == original["markdown"]
        # The Sign off emits exactly one report.written, of kind user_story, which is what tells an open User story to
        # read again. The version is Plan's, the event names Plan's launch as other saves name theirs, and it carries
        # the source of the click that caused it.
        assert reports(factory_home, item) == [(item.notes_page_id, "user_story")]
        assert note_reports(factory_home, item.notes_page_id) == [(sid, "window", item.id, {
            "page_id": item.notes_page_id, "report_kind": "user_story", "version": expected["version"],
            "concurrent_with": None, "concurrent_actor": None, "actor_name": sid,
        })]
        # The next agent's ask and the findings name the version and hold no line of the draft.
        _, following = asks(scope)
        assert (following.handoff["kind"], following.summary) == (
            "next", "The signed plan is version 2 of the User story.",
        )
        findings = note_text(factory_home, item.findings_page_id)
        assert findings.count("Plan: Signed off as version 2 of the User story.") == 1
        assert SENTENCE.strip() not in findings and "## Draft" not in findings

        # A second Sign off, and the same draft sent again, add nothing.
        again = await answer(web, gate, "sign_off")
        assert (again.status_code, again.json()) == (409, {"reason": "ask_closed"})
        repeated = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=draft)
        assert repeated == {"gate_ask_id": gate.ask_id}
        assert len(asks(scope)) == 2
        assert await user_story(client, token, item) == expected
        assert reports(factory_home, item) == [(item.notes_page_id, "user_story")]


#: The first sentence of every ``draft_not_shown_in_full`` hint.
BOUND_RULE = (
    "draft_not_shown_in_full: Keep the draft within 65,536 characters and leave credential-shaped name: value or "
    "name=value text out of it."
)
PASSWORD_LINE = "password: correct-horse-battery-staple"
WITH_A_PASSWORD = draft_of(9_000) + f"\n\n{PASSWORD_LINE}\n"
WITH_A_HOOK_TOKEN = "Send the hook.\n\nCall it with X-Cowork-Hook-Token: <token> in the header.\n"


def credential_line(number: int, name: str) -> str:
    """The hint's sentence for the first line redaction changes, which names the line and the name, never the value."""
    return (f" Line {number} holds credential-shaped text after `{name}`, which the sign-off would hide. Rephrase that "
            "line so no value follows a name.")


@pytest.mark.parametrize(("draft", "hint"), [
    ("x" * (START_DRAFT_MAX_CHARS + 1), BOUND_RULE + " This draft holds 65,537 characters."),
    (WITH_A_PASSWORD, BOUND_RULE + credential_line(WITH_A_PASSWORD.split("\n").index(PASSWORD_LINE) + 1, "password")),
    ("Deploy with the service account.\n\nAPI_KEY=sample-value\n",
     BOUND_RULE + credential_line(3, "API_KEY")),
    (WITH_A_HOOK_TOKEN, BOUND_RULE + credential_line(3, "X-Cowork-Hook-Token")),
    ("Log in.\n\nAuthorization: Bearer abc123def456\n", BOUND_RULE + credential_line(3, "Authorization")),
    ("Prior [redacted] password: <placeholder>", BOUND_RULE + credential_line(1, "password")),
], ids=["one character over the bound", "a password line", "an env line", "a header placeholder", "a bearer token",
        "an existing redaction marker"])
async def test_a_draft_the_sign_off_cannot_show_in_full_opens_nothing(
    caller, factory_home, factory_work_item_project, draft, hint,
):
    item, scope, _, token, client = running(caller, factory_work_item_project)
    before = await mcp.library_call(client, token, "work_item_get", work_item_id=item.id)

    refused = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=draft)

    # The hint names the first line redaction changes, by its number and the name before the value, so the agent
    # knows which line to rephrase. It never holds the value.
    assert refused == hint
    for value in ("correct-horse", "sample-value", "<token>", "abc123"):
        assert value not in refused
    assert asks(scope) == []
    after = await mcp.library_call(client, token, "work_item_get", work_item_id=item.id)
    assert (after["user_story"], after["agent_step"]) == (before["user_story"], before["agent_step"])
    assert note_reports(factory_home, item.notes_page_id) == []


async def test_a_draft_sent_back_leaves_the_user_story_as_it_was(caller, api, factory_home, factory_work_item_project):
    item, scope, sid, token, client = running(caller, factory_work_item_project, kind="docs")
    original = await user_story(client, token, item)
    draft = draft_of(9_000)
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=draft)
    gate, = asks(scope)

    async with api as web:
        sent_back = await answer(web, gate, "send_back", note="Name the audience.")
        assert sent_back.status_code == 200, sent_back.text

    assert await user_story(client, token, item) == original
    assert note_text(factory_home, item.notes_page_id) == original["markdown"]
    assert len(versions(factory_home, item.notes_page_id)) == original["version"]
    assert reports(factory_home, item) == []
    # The fresh Start work's ask still shows the person the draft they sent back, whole.
    _, redo = asks(scope)
    assert (redo.handoff["redo_of"], redo.proposal["flow_agent"], redo.summary) == (sid, "start_work", draft)


@pytest.mark.parametrize(("role", "kind"), [("build", "docs"), ("debug", "debug"), ("review", "feature")])
async def test_another_agents_signed_off_summary_stays_out_of_the_user_story(
    caller, api, factory_home, factory_work_item_project, role, kind,
):
    item, scope, _, token, client = running(caller, factory_work_item_project, role=role, kind=kind)
    original = await user_story(client, token, item)
    receipt = await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Checks pass")
    gate, = asks(scope)
    assert (receipt, gate.handoff["flow_agent"]) == ({"gate_ask_id": gate.ask_id}, role)

    async with api as web:
        signed = await answer(web, gate, "sign_off")
        assert signed.status_code == 200, signed.text

    # Only Plan's sign-off carries a draft of the User story. Any other agent's summary is its own report.
    assert asks(scope)[0].decision == "sign_off"
    assert note_text(factory_home, item.notes_page_id) == original["markdown"]
    assert await user_story(client, token, item) == original
    assert reports(factory_home, item) == []


async def test_a_sign_off_the_person_opened_takes_the_whole_draft_and_saves_it_on_sign_off(
    caller, api, factory_home, factory_work_item_project,
):
    item, scope, sid, token, client = running(caller, factory_work_item_project)
    original = await user_story(client, token, item)
    draft = draft_of(20_000)
    async with api as web:
        opened = await web.post(f"/api/v1/factory/work-items/{item.id}/gate", headers=start_box.START,
                                json={"kind": "sign_off"})
        assert opened.status_code == 201, opened.text
        too_long = await mcp.library_call(client, token, "step_done", agent_step="sign_off",
                                          summary="x" * (START_DRAFT_MAX_CHARS + 1))
        assert too_long.startswith("draft_not_shown_in_full:")
        gate, = asks(scope)
        assert (gate.source, gate.summary) == ("window", "")

        assert await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=draft) == opened.json()
        gate, = asks(scope)
        assert gate.summary == draft
        assert await user_story(client, token, item) == original

        # An edit the person makes to the User story's file while the draft waits opens the sign-off again, which then
        # names the version it would replace, and stays a version of its own under the plan.
        mcp._page_file(factory_home, item.notes_page_id).write_text("The person's clarification\n", encoding="utf-8")
        refused = await answer(web, gate, "sign_off")
        assert (refused.status_code, refused.json()) == (409, {"reason": "ask_reopened"})
        gate, = asks(scope)
        assert (gate.state, gate.handoff["then"]["replaces_edit"]) == ("open", 2)
        assert (await answer(web, gate, "sign_off")).status_code == 200
    assert await user_story(client, token, item) == {"version": 3, "markdown": draft}
    assert version_text(scope, item, 2) == "The person's clarification\n"
    assert [(version, base, kind) for version, base, kind, _ in versions(factory_home, item.notes_page_id)] == [
        (1, None, "user"), (2, 1, "external"), (3, 2, "session"),
    ]
    assert note_text(factory_home, item.notes_page_id) == draft
    # The person's own edit is kept as a version with no event, so the Sign off still emits one report.written.
    assert reports(factory_home, item) == [(item.notes_page_id, "user_story")]
    assert [(session, source, data["version"]) for session, source, _, data in note_reports(factory_home, item.notes_page_id)] == [
        (sid, "window", 3),
    ]


def _not_text(file):
    file.write_bytes(b"caf\xe9 is not UTF-8\n")


def _a_link(file):
    elsewhere = file.with_name("elsewhere.md")
    elsewhere.write_text("Another file's words", encoding="utf-8")
    file.unlink()
    file.symlink_to(elsewhere)


def _past_the_size_limit(file):
    file.write_bytes(b"x" * (LIBRARY_MAX_BODY_BYTES + 1))


def _no_room_for_the_change_log(file):
    file.write_bytes(b"x" * (LIBRARY_MAX_BODY_BYTES - 20))


@pytest.mark.parametrize(("spoil", "reason"), [
    (_not_text, "page_file_not_text"), (_a_link, "page_file_link"), (_past_the_size_limit, "page_file_too_large"),
])
async def test_a_user_story_that_cannot_take_the_draft_refuses_the_sign_off_and_keeps_it_open(
    caller, api, factory_home, factory_work_item_project, spoil, reason,
):
    item, scope, _, token, client = running(caller, factory_work_item_project)
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=draft_of(9_000))
    gate, = asks(scope)
    file = mcp._page_file(factory_home, item.notes_page_id)
    request = file.read_text(encoding="utf-8")
    spoil(file)
    spoiled = (file.is_symlink(), file.read_bytes())

    async with api as web:
        refused = await answer(web, gate, "sign_off")
        assert (refused.status_code, refused.json()) == (409, {"reason": reason})
        # The window words each refusal in the list it shares with the sidecar.
        assert reason in START_DRAFT_SIGN_OFF_REFUSALS
        # Nothing of the answer stays: the sign-off is still open, no next ask opened, and the file is as it was.
        gate, = asks(scope)
        assert (gate.state, gate.decision) == ("open", None)
        assert (file.is_symlink(), file.read_bytes()) == spoiled
        assert len(versions(factory_home, item.notes_page_id)) == 1
        assert note_reports(factory_home, item.notes_page_id) == []

        # Once the file takes the draft again, the same sign-off signs off.
        if file.is_symlink():
            file.unlink()
        file.write_text(request, encoding="utf-8")
        assert (await answer(web, gate, "sign_off")).status_code == 200
    assert note_text(factory_home, item.notes_page_id) == draft_of(9_000)


@pytest.mark.parametrize(("spoil", "reason"), [
    (_not_text, "page_file_not_text"), (_no_room_for_the_change_log, "invalid_argument"),
])
async def test_unwritable_findings_roll_back_the_user_story_and_allow_retry(
    caller, api, factory_home, factory_work_item_project, spoil, reason,
):
    item, scope, _, token, client = running(caller, factory_work_item_project)
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=draft_of(9_000))
    gate, = asks(scope)
    file = mcp._page_file(factory_home, item.findings_page_id)
    original = file.read_bytes()
    spoil(file)
    async with api as web:
        refused = await answer(web, gate, "sign_off")
        assert (refused.status_code, refused.json()) == (409, {"detail": "findings", "reason": reason})
        same, = asks(scope)
        assert same.ask_id == gate.ask_id and same.state == "open"
        assert len(versions(factory_home, item.notes_page_id)) == 1
        file.write_bytes(original)
        assert (await answer(web, gate, "sign_off")).status_code == 200
    assert len(versions(factory_home, item.notes_page_id)) == 2


def _store_path(scope, item, path):
    """Store ``path`` as the User story page's path."""
    with write_transaction(db_uri=scope.db_uri) as db:
        page = db.get(LibraryPageRow, item.notes_page_id)
        page.path = path
        db.add(page)


def _notes_page(scope, item, page_id):
    """Point the work item's User story at ``page_id``, or at no page with None."""
    with write_transaction(db_uri=scope.db_uri) as db:
        row = db.get(FactoryWorkItemRow, item.id)
        row.notes_page_id = page_id
        db.add(row)


@pytest.mark.parametrize("reason", ["page_file_unreadable", "not_found"])
async def test_a_user_story_the_sign_off_cannot_read_or_find_refuses_it_and_keeps_it_open(
    caller, api, factory_home, factory_work_item_project, reason,
):
    """Two more codes that reach the answer route: a User story whose stored path no Library folder holds, so its file
    can't be read, and a work item that holds no User story page."""
    item, scope, _, token, client = running(caller, factory_work_item_project)
    draft = draft_of(9_000)
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=draft)
    gate, = asks(scope)
    file = mcp._page_file(factory_home, item.notes_page_id)
    held = file.read_bytes()
    with read_transaction(db_uri=scope.db_uri) as db:
        path = db.get(LibraryPageRow, item.notes_page_id).path
    if reason == "page_file_unreadable":
        # A page's file lives in the folder of its kind, so a User story under the findings folder names no file.
        _store_path(scope, item, f"findings/{Path(path).name}")
    else:
        _notes_page(scope, item, None)

    async with api as web:
        refused = await answer(web, gate, "sign_off")
        assert (refused.status_code, refused.json()) == (409, {"reason": reason})
        assert reason in START_DRAFT_SIGN_OFF_REFUSALS
        # Nothing of the answer stays: the sign-off is still open, no next ask opened, and the file is as it was.
        gate, = asks(scope)
        assert (gate.state, gate.decision) == ("open", None)
        assert file.read_bytes() == held
        assert len(versions(factory_home, item.notes_page_id)) == 1
        assert note_reports(factory_home, item.notes_page_id) == []

        # Once the User story's path and the work item's page are whole again, the same sign-off signs off.
        _store_path(scope, item, path)
        _notes_page(scope, item, item.notes_page_id)
        assert (await answer(web, gate, "sign_off")).status_code == 200
    assert note_text(factory_home, item.notes_page_id) == draft


async def test_a_signed_draft_then_build_and_review_appends_each_land_in_turn(
    caller, api, factory_home, factory_work_item_project,
):
    """The signed plan stands first, and what Build and then Review append follows it, each as its own version under
    its agent's session, with its own report.written."""
    item, scope, sid, token, client = running(caller, factory_work_item_project)
    draft = draft_of(9_000)
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=draft)
    gate, = asks(scope)
    async with api as web:
        assert (await answer(web, gate, "sign_off")).status_code == 200
    built, reviewed = "Built the retry, and a test that fails without it.", "Reviewed the retry: one finding, fixed."
    builder = member(scope, "builder", flow_agent="build")
    reviewer = member(scope, "reviewer", flow_agent="review")

    assert await mcp.library_call(client, builder, TOOL, work_item_id=item.id, markdown=built) == {"version": 3}
    assert await mcp.library_call(client, reviewer, TOOL, work_item_id=item.id, markdown=reviewed) == {"version": 4}

    assert note_text(factory_home, item.notes_page_id) == f"{draft}\n\n{built}\n\n{reviewed}"
    assert versions(factory_home, item.notes_page_id)[1:] == [
        (2, 1, "session", sid), (3, 2, "session", "builder"), (4, 3, "session", "reviewer"),
    ]
    assert [(session, source, data["version"], data["actor_name"])
            for session, source, _, data in note_reports(factory_home, item.notes_page_id)] == [
        (sid, "window", 2, sid), ("builder", "mcp", 3, "builder"), ("reviewer", "mcp", 4, "reviewer"),
    ]


def library_error_codes(*, entry: str) -> set[str]:
    """Each code of a ``LibraryError("...")`` in cowork/factory/library.py's function ``entry`` and in every function
    of that module it reaches, by a call or by passing the function on. A ``LibraryError`` whose code isn't a string
    literal fails the read, so no code goes unread."""
    tree = ast.parse(Path(library.__file__).read_text(encoding="utf-8"))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)}
    codes: set[str] = set()
    read: set[str] = set()
    waiting = [entry]
    while waiting:
        name = waiting.pop()
        if name in read:
            continue
        read.add(name)
        for node in ast.walk(functions[name]):
            if isinstance(node, ast.Name) and node.id in functions:
                waiting.append(node.id)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "LibraryError":
                code = node.args[0]
                assert isinstance(code, ast.Constant) and isinstance(code.value, str), ast.unparse(node)
                codes.add(code.value)
    return codes


def test_the_sign_off_refusals_are_every_code_the_user_storys_save_raises():
    """The window words each code in ``START_DRAFT_SIGN_OFF_REFUSALS``, so a code that ``save_signed_user_story``
    or a function it calls starts to raise, or one it stops raising, fails here until both sides list it."""
    raised = library_error_codes(entry="save_signed_user_story")
    assert raised == START_DRAFT_SIGN_OFF_REFUSALS, (
        f"raised and not listed: {sorted(raised - START_DRAFT_SIGN_OFF_REFUSALS)}; "
        f"listed and not raised: {sorted(START_DRAFT_SIGN_OFF_REFUSALS - raised)}"
    )


async def work_item_get_as(home, session_id, item_id):
    """``work_item_get`` as the launched session ``session_id`` reads it over MCP, read whole."""
    with read_transaction(db_uri=home.db_uri) as db:
        launch = active_launch_in_transaction(session=db, session_id=session_id)
    scope = SessionScope(
        db_uri=home.db_uri, user_id=launch.user_id, project_id=launch.project_id, work_item_id=launch.work_item_id,
        harness=launch.harness, flow_agent=launch.data["flow_agent"], launch_mode=launch.data.get("launch_mode"),
        launch_seq=launch.seq,
    )

    async def call(arguments: dict) -> str:
        result = await TOOLS["work_item_get"].respond(
            capability=CapabilityRecord("mcp", session_id, scope), arguments=arguments,
        )
        assert not result["isError"], result
        return result["content"][0]["text"]

    return await read_whole(call, item_id)


async def start_from(client, card):
    """Start the agent the open hand-off ``card`` offers, and answer its session."""
    assert (await answer(client, card, "start", pick=start_box.PICK)).status_code == 200
    return await handoff_answers._launch(client, card.ask_id)


@pytest.mark.parametrize("size", [60_000, START_DRAFT_MAX_CHARS])
async def test_a_sent_back_draft_reaches_the_next_start_work_agent_whole_with_the_note(api, body, factory_home, size):
    db_uri = factory_home.db_uri
    first_draft, first_note = draft_of(size), "Name the audience in the first line."
    second_draft, second_note = "For admins.\n\n" + draft_of(20_000), "Shorter."
    final_draft = "For admins, in one page.\n\n" + draft_of(9_000)

    def submit(session_id, draft):
        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        return handoff_answers._submit_draft(db_uri=db_uri, item=item, sid=session_id, draft=draft)

    async with api as client:
        item_id, first = await handoff_answers._start_item(client, body, "general")
        description = (await work_item_get_as(factory_home, first, item_id))["user_story"]
        gate = submit(first, first_draft)
        # A draft that waits for its answer is sent back to no one.
        assert "sent_back_draft" not in await work_item_get_as(factory_home, first, item_id)
        assert (await answer(client, gate, "send_back", note=first_note)).status_code == 200
        second = await start_from(client, handoff_answers._only_card(factory_home))

        read = await work_item_get_as(factory_home, second, item_id)
        assert read["sent_back_draft"] == {"draft": first_draft, "note": first_note}
        # The User story never held the draft the person sent back.
        assert read["user_story"] == description

        gate = submit(second, second_draft)
        # The new attempt still reads the sent-back draft while its own waits for an answer.
        assert (await work_item_get_as(factory_home, second, item_id))["sent_back_draft"]["draft"] == first_draft
        assert (await answer(client, gate, "send_back", note=second_note)).status_code == 200
        third = await start_from(client, handoff_answers._only_card(factory_home))

        # A second Send back carries its own draft and note, and nothing of the first.
        read = await work_item_get_as(factory_home, third, item_id)
        assert read["sent_back_draft"] == {"draft": second_draft, "note": second_note}
        assert read["user_story"] == description

        gate = submit(third, final_draft)
        assert (await answer(client, gate, "sign_off")).status_code == 200
        successor = handoff_answers._only_card(factory_home)
        assert successor.proposal.flow_agent == "answer"
        fourth = await start_from(client, successor)

        # The signed-off draft is the User story, and no agent reads a sent-back draft any more.
        for session_id in (first, second, third, fourth):
            read = await work_item_get_as(factory_home, session_id, item_id)
            assert "sent_back_draft" not in read, session_id
            assert read["user_story"]["version"] == description["version"] + 1
            assert read["user_story"]["markdown"] == final_draft


async def test_a_draft_whose_agent_ended_unanswered_reaches_the_next_start_work_agent_whole(api, body, factory_home):
    """End agent closes a Start work draft that waits for the person's answer. The person never answered it, so the
    next Start work agent on the item reads it whole, with no note, as it reads a sent-back draft. Beside it, a draft
    the person signs off is the User story, and then the agent reads no draft."""
    db_uri = factory_home.db_uri
    draft, final_draft = draft_of(START_DRAFT_MAX_CHARS), "For admins, in one page.\n\n" + draft_of(9_000)

    def submit(session_id, text):
        item = get_work_item(db_uri=db_uri, owner_user_id=OWNER, work_item_id=item_id)
        return handoff_answers._submit_draft(db_uri=db_uri, item=item, sid=session_id, draft=text)

    async with api as client:
        item_id, first = await handoff_answers._start_item(client, body, "general")
        description = (await work_item_get_as(factory_home, first, item_id))["user_story"]
        gate = submit(first, draft)
        ended = await client.post(SESSION_END_PATH.format(session_id=first), headers=DESKTOP)
        assert ended.status_code == 204, ended.text
        with read_transaction(db_uri=db_uri) as db:
            closed = db.get(AskRow, gate.ask_id)
            assert (closed.state, closed.decision, closed.summary) == ("withdrawn", None, draft)
        recovery = handoff_answers._only_card(factory_home)
        assert (recovery.handoff.kind, recovery.proposal) == ("ended", None)
        assert (await answer(client, recovery, "rerun")).status_code == 200
        second = await start_from(client, handoff_answers._only_card(factory_home))

        read = await work_item_get_as(factory_home, second, item_id)
        assert read["sent_back_draft"] == {"draft": draft, "note": None}
        # The User story never held the draft.
        assert read["user_story"] == description

        gate = submit(second, final_draft)
        # The new attempt still reads the earlier draft while its own waits for an answer.
        assert (await work_item_get_as(factory_home, second, item_id))["sent_back_draft"]["draft"] == draft
        assert (await answer(client, gate, "sign_off")).status_code == 200

        read = await work_item_get_as(factory_home, second, item_id)
        assert "sent_back_draft" not in read
        assert read["user_story"]["markdown"] == final_draft


async def test_a_sign_off_closed_unanswered_with_no_draft_keeps_the_sent_back_draft(
    caller, api, factory_work_item_project,
):
    """A sign-off the person opened by hand holds no draft until the agent sends one. End agent closes it, and the
    draft the person sent back before it still reaches the next Start work agent with its note."""
    item, scope, name, token, client = running(caller, factory_work_item_project, kind="docs")
    draft, sent_with = draft_of(9_000), "Name the audience."
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=draft)
    gate, = asks(scope)
    async with api as web:
        assert (await answer(web, gate, "send_back", note=sent_with)).status_code == 200
        _, redo = asks(scope)
        assert (await answer(web, redo, "not_now")).status_code == 200
        opened = await web.post(f"/api/v1/factory/work-items/{item.id}/gate", headers=start_box.START,
                                json={"kind": "sign_off"})
        assert opened.status_code == 201, opened.text
    end_event(scope, name, "end_agent")
    by_hand, = (row for row in asks(scope) if row.ask_id == opened.json()["gate_ask_id"])
    assert (by_hand.state, by_hand.summary) == ("withdrawn", "")

    again = member(scope, "next-attempt", flow_agent="start_work")
    read = await mcp.library_call(client, again, "work_item_get", work_item_id=item.id)
    assert read["sent_back_draft"] == {"draft": draft, "note": sent_with}


async def test_an_empty_sign_off_sent_back_keeps_the_earlier_sent_back_draft(caller, api, factory_work_item_project):
    """As a sign-off closed unanswered with no draft, a sign-off the person opened by hand and sent back before the
    agent sent a draft replaces nothing: the next Start work agent still reads the draft sent back before it."""
    item, scope, _, token, client = running(caller, factory_work_item_project, kind="docs")
    draft, sent_with = draft_of(9_000), "Name the audience."
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=draft)
    gate, = asks(scope)
    async with api as web:
        assert (await answer(web, gate, "send_back", note=sent_with)).status_code == 200
        _, redo = asks(scope)
        assert (await answer(web, redo, "not_now")).status_code == 200
        opened = await web.post(f"/api/v1/factory/work-items/{item.id}/gate", headers=start_box.START,
                                json={"kind": "sign_off"})
        assert opened.status_code == 201, opened.text
        by_hand, = (row for row in asks(scope) if row.ask_id == opened.json()["gate_ask_id"])
        assert by_hand.summary == ""
        assert (await answer(web, by_hand, "send_back", note="Try once more.")).status_code == 200

    again = member(scope, "next-attempt", flow_agent="start_work")
    read = await mcp.library_call(client, again, "work_item_get", work_item_id=item.id)
    assert read["sent_back_draft"] == {"draft": draft, "note": sent_with}


async def test_only_start_work_reads_the_sent_back_draft(caller, api, factory_work_item_project):
    item, scope, _, token, client = running(caller, factory_work_item_project, kind="docs")
    draft, sent_with = draft_of(9_000), "Name the audience."
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=draft)
    gate, = asks(scope)
    async with api as web:
        assert (await answer(web, gate, "send_back", note=sent_with)).status_code == 200
    readers = {
        "start_work": member(scope, "next-attempt", flow_agent="start_work"),
        "build": member(scope, "builder", flow_agent="build"),
        "review": member(scope, "reviewer", flow_agent="review"),
        "coordinator": mcp.agent_token(scope, "coord", flow_agent="coordinator", work_item_id=None),
    }
    read = {who: await mcp.library_call(client, reader, "work_item_get", work_item_id=item.id)
            for who, reader in readers.items()}
    assert read["start_work"]["sent_back_draft"] == {"draft": draft, "note": sent_with}
    for who in ("build", "review", "coordinator"):
        assert "sent_back_draft" not in read[who], who


async def test_a_sign_off_sent_back_with_no_draft_carries_none(caller, api, factory_work_item_project):
    item, scope, _, _, client = running(caller, factory_work_item_project, kind="docs")
    async with api as web:
        opened = await web.post(f"/api/v1/factory/work-items/{item.id}/gate", headers=start_box.START,
                                json={"kind": "sign_off"})
        assert opened.status_code == 201, opened.text
        gate, = asks(scope)
        assert gate.summary == ""
        assert (await answer(web, gate, "send_back", note="Start over.")).status_code == 200
    again = member(scope, "next-attempt", flow_agent="start_work")
    assert "sent_back_draft" not in await mcp.library_call(client, again, "work_item_get", work_item_id=item.id)


@pytest.mark.parametrize("decision", ["sign_off", "send_back"])
@pytest.mark.parametrize("opened_by", ["agent", "window"])
async def test_plans_draft_is_its_report_on_its_sign_off_and_the_ask_after_it(
    caller, api, factory_work_item_project, opened_by, decision,
):
    """Start work writes no findings page, since its ticket draft is its report. So its sign-off and the ask that the
    person's answer opens after it each say a report was written, and no card after Plan's draft reads "No report
    written", whether the agent or the person opened the sign-off."""
    item, scope, sid, token, client = running(caller, factory_work_item_project)
    async with api as web:
        if opened_by == "window":
            opened = await web.post(f"/api/v1/factory/work-items/{item.id}/gate", headers=start_box.START,
                                    json={"kind": "sign_off"})
            assert opened.status_code == 201, opened.text
            waiting, = asks(scope)
            assert (waiting.summary, waiting.handoff["report_written"]) == ("", False)
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=draft_of(9_000))
        gate, = asks(scope)
        assert gate.handoff["report_written"] is True
        sent_with = {"note": "Name the audience."} if decision == "send_back" else {}
        assert (await answer(web, gate, decision, **sent_with)).status_code == 200
    _, following = asks(scope)
    assert (following.session_id, following.handoff["kind"], following.handoff["report_written"]) == (sid, "next", True)


async def test_a_plan_that_sent_no_draft_wrote_no_report(caller, api, factory_work_item_project):
    """A sign-off the person opened and sent back before Plan sent its draft holds no report, so the ask after it
    still says none was written."""
    item, scope, sid, _, _ = running(caller, factory_work_item_project)
    async with api as web:
        opened = await web.post(f"/api/v1/factory/work-items/{item.id}/gate", headers=start_box.START,
                                json={"kind": "sign_off"})
        assert opened.status_code == 201, opened.text
        gate, = asks(scope)
        assert (await answer(web, gate, "send_back", note="Start over.")).status_code == 200
    _, following = asks(scope)
    assert (following.session_id, following.handoff["kind"]) == (sid, "next")
    assert following.handoff["report_written"] is False


async def test_another_agents_sent_back_summary_is_no_start_work_draft(caller, factory_work_item_project):
    item, scope, _, token, client = running(caller, factory_work_item_project, role="build", kind="docs")
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary="Checks pass")
    gate, = asks(scope)
    with write_transaction(db_uri=scope.db_uri) as db:
        settle_in_transaction(session=db, row=db.get(AskRow, gate.ask_id), decision="send_back", source="window",
                              answered_in="inbox")
    sent_back, = asks(scope)
    assert (sent_back.state, sent_back.decision, sent_back.handoff["flow_agent"]) == ("answered", "send_back", "build")
    earlier = member(scope, "earlier-start-work", flow_agent="start_work")
    assert "sent_back_draft" not in await mcp.library_call(client, earlier, "work_item_get", work_item_id=item.id)


NOW = datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC)
LONG = draft_of(60_000)


def opening(*, kind, flow_agent, summary=LONG, proposal=None, ask_kind=None):
    return Ask(
        ask_id="ask", kind=ask_kind or ("sign_off" if kind == "sign_off" else "next_agent"), session_id="session",
        work_item_id="item", harness="claude_code", summary=summary, proposal=proposal, answerable_in=["inbox", "tab"],
        opened_at=NOW, handoff=Handoff(kind=kind, flow_agent=flow_agent, report_written=False),
    )


@pytest.mark.parametrize("kind", ["sign_off", "next"])
def test_each_start_work_hand_off_that_carries_the_draft_shows_it_whole(kind):
    ask = opening(kind=kind, flow_agent="start_work")
    assert shows_start_draft(ask=ask)
    assert prepare_opening(ask=ask).summary == LONG


# Start work always has a next agent once its work item has a kind, so it never sends a final hand-off, and an ask
# that names one keeps the bound every summary keeps.
@pytest.mark.parametrize(("kind", "flow_agent"), [
    ("ended", "start_work"), ("final", "start_work"), ("sign_off", "build"), ("next", "build"),
    ("sign_off", "review"), ("plan", "build"), ("next", "answer"),
])
def test_every_other_hand_off_keeps_the_display_bound(kind, flow_agent):
    ask = opening(kind=kind, flow_agent=flow_agent, ask_kind="plan_review" if kind == "plan" else None)
    assert not shows_start_draft(ask=ask)
    assert prepare_opening(ask=ask).summary == LONG[:MAX_SANITIZED_STRING_CHARS]


def test_an_ask_with_no_hand_off_shows_no_draft():
    ask = Ask(ask_id="ask", kind="question", session_id="session", harness="claude_code", summary=LONG,
              answerable_in=["tab"], opened_at=NOW)
    assert not shows_start_draft(ask=ask)
    assert prepare_opening(ask=ask).summary == LONG[:MAX_SANITIZED_STRING_CHARS]


def test_the_draft_is_cut_at_its_own_bound_and_redacted():
    over = opening(kind="sign_off", flow_agent="start_work", summary="x" * (START_DRAFT_MAX_CHARS + 10))
    assert prepare_opening(ask=over).summary == "x" * START_DRAFT_MAX_CHARS
    secret = opening(kind="next", flow_agent="start_work", summary="Use it.\n\npassword: correct-horse-battery-staple\n")
    shown = prepare_opening(ask=secret).summary
    assert "correct-horse" not in shown and "[redacted]" in shown


def test_the_draft_spends_none_of_the_other_fields_budget():
    """The draft and the other display fields together pass the budget those fields share, and all show whole."""
    files = [f"{number:02d}" + "f" * 7_998 for number in range(12)]
    proposal = Proposal(flow_agent="build", work_item_id="item", work_kind="feature", start_line="Build it.",
                        harness="claude_code", model="claude-opus-5-5", working_folder="")
    ask = opening(kind="next", flow_agent="start_work", summary=draft_of(START_DRAFT_MAX_CHARS), proposal=proposal)
    ask = ask.model_copy(update={"files": files})
    assert len(ask.summary) + sum(map(len, files)) > MAX_SANITIZED_CHARS > sum(map(len, files))

    prepared = prepare_opening(ask=ask)

    assert (prepared.summary, prepared.files, prepared.proposal) == (ask.summary, files, proposal)
    assert prepared.answerable_in == ["inbox", "tab"]
