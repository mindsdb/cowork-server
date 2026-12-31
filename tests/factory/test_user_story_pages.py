"""The User story is the page of a work item's description: its kind over the old ``note`` pages, the version the
person signed off, and what a save over that version answers."""

import json
from datetime import date
from uuid import uuid4

import pytest
from alembic import command
from pydantic import BaseModel, ConfigDict, create_model

from cowork.factory import library, lineage
from cowork.factory.ask_records import Handoff, SignOffThen
from cowork.factory.connection_rules import migration_engine
from cowork.factory.contract import FACTORY_LIBRARY_PAGES_PATH
from cowork.factory.library_contracts import initial_path, page_folder
from cowork.factory.linear_contracts import LinearBinding, LinearCreateInput, LinearTicketCard
from cowork.factory.models import AskRow
from cowork.factory.snapshot import read_factory_state
from cowork.factory.todos import capture_todo
from cowork.factory.work_item_contracts import TodoCapture, WorkItemCreate
from cowork.factory.work_items import create_work_item, get_work_item
from cowork.factory.write_path import write_transaction
from tests.factory import test_factory_mcp as mcp
from tests.factory import test_start_box as start_box
from tests.factory.test_handoffs import asks, running
from tests.factory.test_linear_writes import call, link_nothing, provider, wait_for_ask, world  # noqa: F401 - provider is a fixture
from tests.factory.test_start_draft_sign_off import answer, version_text
from tests.factory.test_work_item_note_append import note_text, versions

caller = mcp.caller
api = start_box.api

#: The revision before the one that renames the kind.
BEFORE = "feac0d64feaf"
#: The one that renames the kind, and the one that joins it with its siblings.
RENAMES = "492f85de4b33"
JOINS = "09f61c61337d"
PLAN = "# Retry the sync\n\nRetry three times, then show the error."


def downgrade_to(*, db_uri: str, revision: str) -> None:
    """Step the store's factory lineage down to ``revision``."""
    engine = migration_engine(db_uri=db_uri)
    try:
        with engine.begin() as connection:
            config = lineage.factory_alembic_config()
            config.attributes["connection"] = connection
            command.downgrade(config, revision)
    finally:
        engine.dispose()


def kinds(home) -> dict[str, str]:
    return dict(home.rows(sql="SELECT page_id, kind FROM library_pages"))


def test_a_store_with_note_pages_migrates_and_its_pages_are_read_edited_and_published(
    factory_home, factory_work_item_project,
):
    """A work item's page and a to-do's, as the build before stored them: kind ``note``, a path under ``note/`` and a
    version that never reached its file. The migration renames the kind alone, and every read, save and publish then
    finds the file where it is."""
    uri = factory_home.db_uri
    lineage.run_factory_migrations(db_uri=uri)
    scope = {"db_uri": uri, "owner_user_id": "owner"}
    feature = create_work_item(**scope, project_id=factory_work_item_project,
                               item=WorkItemCreate(title="Fix the clock", text="Fix the clock, as asked"))
    todo = capture_todo(db_uri=uri, owner="owner", capture=TodoCapture(
        title="Renew the passport", project_id=factory_work_item_project, note="Renew the passport, as asked",
    ))
    downgrade_to(db_uri=uri, revision=BEFORE)
    pages = {feature.notes_page_id, todo.notes_page_id}
    assert {kinds(factory_home)[page_id] for page_id in pages} == {"note"}
    paths = dict(factory_home.rows(sql="SELECT page_id, path FROM library_pages"))
    assert all(paths[page_id].startswith("note/") for page_id in pages)
    file = mcp._page_file(factory_home, feature.notes_page_id)
    file.unlink()
    engine = migration_engine(db_uri=uri)
    with engine.begin() as connection:
        connection.exec_driver_sql("UPDATE library_pages SET pending_version = 1 WHERE page_id = ?",
                                   (feature.notes_page_id,))
    engine.dispose()

    lineage.run_factory_migrations(db_uri=uri)

    assert {kinds(factory_home)[page_id] for page_id in pages} == {"user_story"}
    assert dict(factory_home.rows(sql="SELECT page_id, path FROM library_pages")) == paths
    library.publish_pending_page(db_uri=uri, page_id=feature.notes_page_id)
    assert file.read_text(encoding="utf-8") == "Fix the clock, as asked"
    for item in (feature, todo):
        page = library.get_page(**scope, page_id=item.notes_page_id)
        assert (page.kind, page.version, page.body_markdown) == ("user_story", 1, f"{item.title}, as asked")
        saved = library.save_page_version(
            **scope, page_id=item.notes_page_id, base_version=1, markdown="Edited in the window", summary=None,
            save_id=str(uuid4()),
        )
        assert saved.version == 2
        assert note_text(factory_home, item.notes_page_id) == "Edited in the window"
        # An edit of the file in its old folder is read as the page's next version.
        mcp._page_file(factory_home, item.notes_page_id).write_text("Edited in the file", encoding="utf-8")
        assert library.get_page(**scope, page_id=item.notes_page_id).version == 3
    assert get_work_item(**scope, work_item_id=todo.id).item_type == "todo"


def test_the_documented_rollback_leaves_every_other_revision_applied(factory_home):
    """FACTORY.md's rollback steps down the rename and what follows it alone. The sidecar before it knows the rest."""
    lineage.run_factory_migrations(db_uri=factory_home.db_uri)
    downgrade_to(db_uri=factory_home.db_uri, revision=f"{RENAMES}@{BEFORE}")
    engine = migration_engine(db_uri=factory_home.db_uri)
    try:
        with engine.connect() as connection:
            heads = lineage.factory_heads(connection=connection)
    finally:
        engine.dispose()
    script = lineage.factory_script()
    gone, following = set(), {RENAMES}
    while following:
        revision = following.pop()
        gone.add(revision)
        following |= script.get_revision(revision).nextrev
    assert JOINS in gone
    applied = {step.revision for step in script.iterate_revisions(heads, "base")}
    assert applied == {step.revision for step in script.walk_revisions()} - gone
    lineage.run_factory_migrations(db_uri=factory_home.db_uri)


def older(model: type[BaseModel], *gone: str, **changed) -> type[BaseModel]:
    """``model`` as the build before had it: without the fields in ``gone``, which it then forbids."""
    kept = {name: (field.annotation, field) for name, field in model.model_fields.items() if name not in gone}
    return create_model(f"Older{model.__name__}", __config__=ConfigDict(extra="forbid"), **{**kept, **changed})


async def test_a_downgrade_leaves_no_field_on_an_ask_that_the_build_before_refuses(
    caller, api, factory_home, factory_work_item_project, provider, monkeypatch,  # noqa: F811
):
    """One ask the build before can't read fails its whole snapshot, so the downgrade takes the User story's fields
    off a Plan sign-off that replaces an edit and off a ticket's card, and leaves the rest of both as it was."""
    link_nothing(monkeypatch)
    edited, scope, _, token, client = running(caller, factory_work_item_project)
    window_save(scope, edited, base=1, markdown="Only the nightly sync.")
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=PLAN)
    item, scope, sid, token, client = world(caller, factory_work_item_project)
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=PLAN)
    async with api as web:
        gate, = (ask for ask in asks(scope) if ask.work_item_id == item.id)
        assert (await answer(web, gate, "sign_off")).status_code == 200
    create = call(scope, sid, LinearCreateInput(title="Retry the sync"))
    card = await wait_for_ask(scope, create)
    create.cancel()
    with write_transaction(db_uri=scope.db_uri) as db:
        row = db.get(AskRow, card.ask_id)
        row.linear_write = {**row.linear_write, "replaces_story": True}

    def stored(field: str) -> list[dict]:
        return [json.loads(value) for value, in factory_home.rows(
            sql=f"SELECT {field} FROM asks WHERE json_type({field}) = 'object' ORDER BY opened_seq")]

    handoffs, writes, bindings = stored("handoff"), stored("linear_write"), stored("linear_binding")
    assert [handoff["then"].pop("replaces_edit", None) for handoff in handoffs] == [2, None]
    assert ([write.pop("story_version") for write in writes], [binding.pop("story_version") for binding in bindings]) == (
        [2], [2])
    assert [write.pop("replaces_story") for write in writes] == [True]

    downgrade_to(db_uri=scope.db_uri, revision=BEFORE)

    assert (stored("handoff"), stored("linear_write"), stored("linear_binding")) == (handoffs, writes, bindings)
    then = older(SignOffThen, "replaces_edit")
    for model, rows in ((older(Handoff, then=(then | None, None)), handoffs),
                        (older(LinearTicketCard, "story_version", "replaces_story"), writes),
                        (older(LinearBinding, "story_version"), bindings)):
        for row in rows:
            model.model_validate(row)


def test_the_kinds_folder_is_the_same_wherever_a_path_is_made():
    assert page_folder(kind="user_story") == "note" and page_folder(kind="findings") == "findings"
    page_id = f"pg_{uuid4().hex}"
    path = initial_path(title="Fix the clock", kind="user_story", day=date(2026, 12, 4), page_id=page_id)
    assert path == f"note/2026-12-04-fix-the-clock-{page_id}.md"


async def sign_off(web, client, token, scope, *, draft, decision="sign_off", **fields):
    """Plan reports ``draft`` for sign-off and the person answers it with ``decision``."""
    await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=draft)
    gate = asks(scope)[-1]
    answered = await answer(web, gate, decision, **fields)
    assert answered.status_code == 200, answered.text
    return gate


def window_save(scope, item, *, base, markdown, save_id=None):
    return library.save_page_version(
        db_uri=scope.db_uri, owner_user_id=scope.user_id, page_id=item.notes_page_id, base_version=base,
        markdown=markdown, summary=None, save_id=save_id or str(uuid4()),
    )


def snapshot_version(scope, item):
    shown, = (row for row in read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id).work_items
              if row.id == item.id)
    return shown.signed_story_version


@pytest.mark.parametrize("decision", ["sign_off", "stop_here"])
async def test_the_signed_version_is_the_plans_own_and_reaches_the_snapshot(
    caller, api, factory_home, factory_work_item_project, decision,
):
    item, scope, sid, token, client = running(caller, factory_work_item_project)
    other, *_ = running(caller, factory_work_item_project)
    request = note_text(factory_home, item.notes_page_id)
    assert snapshot_version(scope, item) is None
    async with api as web:
        await sign_off(web, client, token, scope, draft=PLAN, decision=decision)
    assert versions(factory_home, item.notes_page_id) == [(1, None, "user", scope.user_id), (2, 1, "session", sid)]
    assert (version_text(scope, item, 1), version_text(scope, item, 2)) == (request, PLAN)
    assert snapshot_version(scope, item) == 2 and snapshot_version(scope, other) is None
    window_save(scope, item, base=2, markdown=f"{PLAN}\n\nLog each retry.")
    # A later edit is the person's own version, and the signed one stays the plan's.
    assert snapshot_version(scope, item) == 2
    # Only this work item's own sign-off signs a version of its page.
    gate = asks(scope)[0]
    window_save(scope, other, base=1, markdown="Another plan", save_id=gate.ask_id)
    assert snapshot_version(scope, other) is None


async def test_a_plan_sent_back_saves_nothing_and_signs_nothing(caller, api, factory_home, factory_work_item_project):
    item, scope, _, token, client = running(caller, factory_work_item_project)
    findings = note_text(factory_home, item.findings_page_id)
    async with api as web:
        await sign_off(web, client, token, scope, draft=PLAN, decision="send_back", note="Say why.")
    assert versions(factory_home, item.notes_page_id) == [(1, None, "user", scope.user_id)]
    assert snapshot_version(scope, item) is None
    # The Findings keep the page's title alone, with no line for the plan that nobody signed.
    assert note_text(factory_home, item.findings_page_id) == findings == f"# Findings · {item.title}\n"


async def test_a_save_from_before_the_signed_version_is_refused_and_restore_brings_the_old_text_back(
    caller, api, factory_home, factory_work_item_project,
):
    """An editor left open over the sign-off holds the request. Its save would put the request over the signed plan as
    if the person meant it, so it is refused by name, while a save from the signed version on, and an explicit
    restore, go through."""
    item, scope, _, token, client = running(caller, factory_work_item_project)
    request = note_text(factory_home, item.notes_page_id)
    async with api as web:
        await sign_off(web, client, token, scope, draft=PLAN)
        refused = await web.post(f"{FACTORY_LIBRARY_PAGES_PATH}/{item.notes_page_id}/versions", headers=start_box.START, json={
            "base_version": 1, "body_markdown": f"{request}\n\nOne more line.", "save_id": str(uuid4()),
        })
        assert (refused.status_code, refused.json()) == (
            409, {"detail": {"error": "user_story_signed", "signed_version": 2}},
        )
    assert note_text(factory_home, item.notes_page_id) == PLAN

    save_id = str(uuid4())
    assert window_save(scope, item, base=2, markdown="Edited after the sign-off.", save_id=save_id).version == 3
    # The same save sent again answers as the first did.
    assert window_save(scope, item, base=2, markdown="Edited after the sign-off.", save_id=save_id).version == 3
    restored = library.restore_page_version(
        db_uri=scope.db_uri, owner_user_id=scope.user_id, page_id=item.notes_page_id, version=1, base_version=3,
        restore_id=str(uuid4()),
    )
    assert restored.version == 4 and note_text(factory_home, item.notes_page_id) == request
    assert snapshot_version(scope, item) == 2


async def test_a_sign_off_names_the_edit_made_while_plan_ran_before_it_replaces_it(
    caller, api, factory_home, factory_work_item_project,
):
    """The sign-off's card says when its plan replaces an edit the person made since Plan started. An edit that lands
    after the card opened, saved in the window, opens the sign-off again, so no click replaces it unseen."""
    item, scope, _, token, client = running(caller, factory_work_item_project)
    async with api as web:
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=PLAN)
        gate, = asks(scope)
        assert "replaces_edit" not in gate.handoff["then"]
        window_save(scope, item, base=1, markdown="Only the nightly sync.")
        for decision in ("sign_off", "stop_here"):
            refused = await answer(web, gate, decision)
            assert (refused.status_code, refused.json()) == (409, {"reason": "ask_reopened"})
        reopened, = asks(scope)
        assert (reopened.state, reopened.handoff["then"]["replaces_edit"]) == ("open", 2)
        assert versions(factory_home, item.notes_page_id)[-1][0] == 2
        # The person read the card that names the edit, so this click replaces it, and the edit stays in History.
        assert (await answer(web, reopened, "sign_off")).status_code == 200
    assert note_text(factory_home, item.notes_page_id) == PLAN
    assert version_text(scope, item, 2) == "Only the nightly sync."


async def test_a_sign_off_opened_after_the_edit_names_it_at_once(caller, api, factory_work_item_project):
    async with api as web:
        item, scope, _, token, client = running(caller, factory_work_item_project)
        window_save(scope, item, base=1, markdown="Only the nightly sync.")
        await mcp.library_call(client, token, "step_done", agent_step="sign_off", summary=PLAN)
        gate, = asks(scope)
        assert gate.handoff["then"]["replaces_edit"] == 2
        assert (await answer(web, gate, "sign_off")).status_code == 200
