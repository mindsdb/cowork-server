"""A Project's Claude Code trust answers: the routes the window calls, the targets a save may name, and the go and
relaunch answers that carry them to desktop main."""

from pathlib import Path
from uuid import UUID, uuid4

import pytest
from sqlmodel import col, select

from cowork import app_secret

from cowork.coding.project_models import LocalFolderResource, RepositoryResource
from cowork.factory.claude_trust import (
    declined_worktrees, declines_repository, get_claude_trust, launch_claude_trust, save_claude_trust,
)
from cowork.factory.contract import (
    FACTORY_PROJECT_CLAUDE_TRUST_PATH,
    FACTORY_SIGNED_IN_HEADER,
    ClaudeTrust,
    ClaudeTrustAnswer,
    ClaudeTrustTargetKind,
    ClaudeTrustWrite,
    ExtraFoldersWrite,
)
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.models import FactoryProjectClaudeTrust, FactoryWorktree
from cowork.factory.project_extra_folders import launch_extra_folders, save_extra_folders
from cowork.factory.shared_context import SharedContextWrite, save_shared_context
from cowork.factory.write_path import read_transaction
from tests.factory import test_start_box
from tests.factory.conftest import _set_folder
from tests.factory.test_codex_tab import CODEX_PICK, codex_check
from tests.factory.test_hosted_tab_relaunch import exited, launched, relaunch
from tests.factory.test_launch_go import BEARER, OWNER, WINDOW, _client, check, recorded_go, store  # noqa: F401
from tests.factory.test_start_box import START

api = test_start_box.api
body = test_start_box.body


@pytest.fixture(autouse=True)
def user(tmp_path, monkeypatch) -> Path:
    home = (tmp_path / "user")
    home.mkdir()
    monkeypatch.setenv("HOME", str(home.resolve()))
    for name in ("CLAUDE_CONFIG_DIR", "CODEX_HOME"):
        monkeypatch.delenv(name, raising=False)
    return home.resolve()


def _path(project_id: str) -> str:
    return FACTORY_PROJECT_CLAUDE_TRUST_PATH.format(project_id=project_id)


def _folder(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _repository(add_resources, user: Path, name: str) -> str:
    checkout = _folder(user / name)
    add_resources(RepositoryResource(
        id=name, name=name, source_url=f"https://github.com/example/{name}", local_path=str(checkout),
    ))
    return name


def _answer(kind: str, target: str, trusted: bool) -> dict:
    return {"kind": kind, "target": target, "trusted": trusted}


def _rows(db_uri: str, project_id: str) -> list[tuple[str, str, bool]]:
    with read_transaction(db_uri=db_uri) as db:
        rows = db.exec(select(FactoryProjectClaudeTrust).where(col(FactoryProjectClaudeTrust.project_id) == UUID(project_id))).all()
        return sorted((row.target_kind, row.target, row.trusted) for row in rows)


async def test_a_project_with_no_answers_reads_none_and_an_unknown_project_is_not_found(api, body):
    async with api as client:
        read = await client.get(_path(body["project_id"]), headers=BEARER)
        assert read.json() == {"project_id": body["project_id"], "targets": [], "answers": []}
        unknown = _path(str(uuid4()))
        assert (await client.get(unknown, headers=BEARER)).status_code == 404
        saved = await client.put(unknown, headers=START, json={"answers": [_answer("repository", "app", True)]})
        assert (saved.status_code, saved.json()["detail"]) == (404, "project_not_found")


async def test_save_stores_each_answer_and_a_later_answer_replaces_the_earlier_one(
    api, body, user, factory_home, add_work_item_project_resources,
):
    app = _repository(add_work_item_project_resources, user, "app")
    web = _repository(add_work_item_project_resources, user, "web")
    shared = _folder(user / "shared")
    save_extra_folders(db_uri=factory_home.db_uri, project_id=UUID(body["project_id"]),
                       write=ExtraFoldersWrite(folders=[str(shared)]))
    path = _path(body["project_id"])
    async with api as client:
        first = await client.put(path, headers=START, json={"answers": [
            _answer("repository", app, True), _answer("repository", web, False), _answer("extra_folder", str(shared), False),
        ]})
        assert first.status_code == 200, first.text
        again = await client.put(path, headers=START, json={"answers": [_answer("repository", web, True)]})
        assert again.status_code == 200, again.text
        read = await client.get(path, headers=BEARER)
    assert sorted((each["kind"], each["target"], each["trusted"]) for each in read.json()["answers"]) == [
        ("extra_folder", str(shared), False), ("repository", "app", True), ("repository", "web", True),
    ]


async def test_the_read_lists_the_folders_a_claude_code_agent_gets_in_the_launchs_order(
    api, body, user, factory_home, add_work_item_project_resources,
):
    """The question asks about each folder a launch gives a Claude Code agent: each resource with a folder on this
    computer, each extra folder, then the Project's own Library folder while its Shared context is on, once."""
    app = _repository(add_work_item_project_resources, user, "app")
    add_work_item_project_resources(RepositoryResource(
        id="remote", name="remote", source_url="https://github.com/example/remote",
    ))
    docs = _folder(user / "docs")
    add_work_item_project_resources(LocalFolderResource(id="docs", name="Docs", path=str(docs), computer_id="local"))
    shared, notes = _folder(user / "shared"), _folder(user / "Documents" / "notes")
    project_id = body["project_id"]
    save_extra_folders(db_uri=factory_home.db_uri, project_id=UUID(project_id),
                       write=ExtraFoldersWrite(folders=[str(shared)]))
    _set_folder(db_uri=factory_home.db_uri, project_id=project_id, folder=notes, owner=OWNER)

    def target(kind: str, target: str, name: str, folder: Path, *, library: bool = False) -> dict:
        return {"kind": kind, "target": target, "name": name, "folder": str(folder), "library": library}

    resources = [target("repository", app, "app", user / "app"), target("repository", "docs", "Docs", docs)]
    async with api as client:
        async def listed() -> list[dict]:
            read = await client.get(_path(project_id), headers=BEARER)
            assert read.status_code == 200, read.text
            return read.json()["targets"]

        assert await listed() == [
            *resources, target("extra_folder", str(shared), "shared", shared),
            target("extra_folder", str(notes), "notes", notes, library=True),
        ]
        # A Library folder the list already names comes once, as the list's.
        save_extra_folders(db_uri=factory_home.db_uri, project_id=UUID(project_id),
                           write=ExtraFoldersWrite(folders=[str(notes), str(shared)]))
        assert await listed() == [
            *resources, target("extra_folder", str(notes), "notes", notes),
            target("extra_folder", str(shared), "shared", shared),
        ]
        # With Shared context off, a launch doesn't grant the Library folder, so the question doesn't ask about it.
        save_extra_folders(db_uri=factory_home.db_uri, project_id=UUID(project_id),
                           write=ExtraFoldersWrite(folders=[str(shared)]))
        save_shared_context(
            db_uri=factory_home.db_uri, project_id=UUID(project_id), write=SharedContextWrite(enabled=False),
        )
        assert await listed() == [*resources, target("extra_folder", str(shared), "shared", shared)]


@pytest.mark.parametrize("case", ["unknown_resource", "folder_not_listed", "parent_of_a_listed_folder", "worktree_path"])
async def test_a_save_naming_a_target_the_project_doesnt_hold_is_refused_and_stores_nothing(
    api, body, user, factory_home, add_work_item_project_resources, case,
):
    """Cowork never records trust for a folder the person didn't add: a parent folder, a worktree, or any folder the
    Project doesn't list is refused, and so is the whole save that names it."""
    app = _repository(add_work_item_project_resources, user, "app")
    shared = _folder(user / "projects" / "shared")
    save_extra_folders(db_uri=factory_home.db_uri, project_id=UUID(body["project_id"]),
                       write=ExtraFoldersWrite(folders=[str(shared)]))
    kind, target = {
        "unknown_resource": ("repository", "not-in-the-project"),
        "folder_not_listed": ("extra_folder", str(_folder(user / "elsewhere"))),
        "parent_of_a_listed_folder": ("extra_folder", str(user / "projects")),
        "worktree_path": ("extra_folder", str(_folder(user / "worktrees" / "app-1"))),
    }[case]
    async with api as client:
        refused = await client.put(_path(body["project_id"]), headers=START, json={"answers": [
            _answer("repository", app, True), _answer(kind, target, True),
        ]})
    assert refused.status_code == 422, refused.text
    assert refused.json()["detail"] == {"code": "claude_trust_target_unknown", "kind": kind, "target": target}
    assert refused.headers["X-MindsHub-Error-Code"] == "claude_trust_target_unknown"
    assert _rows(factory_home.db_uri, body["project_id"]) == []


async def test_a_save_needs_the_window_proof_the_hand_off_and_a_signed_in_owner(
    api, body, user, factory_home, add_work_item_project_resources, monkeypatch,
):
    """An agent holds the bearer but never the window's proof, so it can't answer for the person."""
    app = _repository(add_work_item_project_resources, user, "app")
    answers = {"answers": [_answer("repository", app, True)]}
    path = _path(body["project_id"])
    async with api as client:
        no_proof = await client.put(path, headers={**BEARER, FACTORY_SIGNED_IN_HEADER: "1"}, json=answers)
        assert (no_proof.status_code, no_proof.json()["detail"]) == (403, "window_proof_required")
        unmarked = await client.put(path, headers=WINDOW, json=answers)
        assert (unmarked.status_code, unmarked.json()["detail"]) == (401, "factory_assertion_required")
        monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR)
        no_account = await client.put(path, headers=START, json=answers)
        assert (no_account.status_code, no_account.json()["detail"]) == (401, "signed_in_account_required")
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
        monkeypatch.setattr(app_secret, "held_handoff", lambda: None)
        no_handoff = await client.put(path, headers=START, json=answers)
        assert (no_handoff.status_code, no_handoff.json()["detail"]) == (403, "window_proof_required")
    assert _rows(factory_home.db_uri, body["project_id"]) == []


async def test_a_save_without_the_bearer_is_refused(api, body, user, factory_home, add_work_item_project_resources):
    app = _repository(add_work_item_project_resources, user, "app")
    headers = {name: value for name, value in START.items() if name.lower() != "authorization"}
    async with api as client:
        refused = await client.put(_path(body["project_id"]), headers=headers, json={"answers": [_answer("repository", app, True)]})
    assert refused.status_code == 401, refused.text
    assert _rows(factory_home.db_uri, body["project_id"]) == []


def test_a_plain_folder_resource_is_a_target(
    factory_home, factory_work_item_project, add_work_item_project_resources, user,
):
    notes = _folder(user / "notes")
    add_work_item_project_resources(LocalFolderResource(id="notes", name="notes", path=str(notes), computer_id="this-mac"))
    answers = save_claude_trust(db_uri=factory_home.db_uri, project_id=UUID(factory_work_item_project), write=ClaudeTrustWrite(
        answers=[ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.repository, target="notes", trusted=True)],
    ))
    assert [each.target for each in answers.answers] == ["notes"]


def test_an_answer_for_a_removed_folder_is_left_out_of_reads_and_launches(
    factory_home, factory_work_item_project, add_work_item_project_resources, user,
):
    project_id = UUID(factory_work_item_project)
    shared, notes = _folder(user / "shared"), _folder(user / "notes")
    save_extra_folders(db_uri=factory_home.db_uri, project_id=project_id, write=ExtraFoldersWrite(folders=[str(shared), str(notes)]))
    save_claude_trust(db_uri=factory_home.db_uri, project_id=project_id, write=ClaudeTrustWrite(answers=[
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.extra_folder, target=str(shared), trusted=True),
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.extra_folder, target=str(notes), trusted=False),
    ]))
    save_extra_folders(db_uri=factory_home.db_uri, project_id=project_id, write=ExtraFoldersWrite(folders=[str(shared)]))
    with read_transaction(db_uri=factory_home.db_uri) as session:
        trust = launch_claude_trust(session=session, project_id=str(project_id))
    assert trust == ClaudeTrust(trusted_folders=[str(shared)])


def test_a_launch_names_the_checkout_of_each_declined_repository(
    factory_home, factory_work_item_project, add_work_item_project_resources, user,
):
    """Desktop main refuses to trust a linked worktree of a declined repository by its checkout, which a relaunch
    holds no worktree of."""
    project_id = UUID(factory_work_item_project)
    app = _repository(add_work_item_project_resources, user, "app")
    api = _repository(add_work_item_project_resources, user, "api")
    save_claude_trust(db_uri=factory_home.db_uri, project_id=project_id, write=ClaudeTrustWrite(answers=[
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.repository, target=app, trusted=True),
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.repository, target=api, trusted=False),
    ]))
    with read_transaction(db_uri=factory_home.db_uri) as session:
        trust = launch_claude_trust(session=session, project_id=str(project_id))
    assert trust == ClaudeTrust(trusted_resources=[app], declined_resources=[api], declined_checkouts=[str(user / api)])
    assert trust.model_dump(mode="json")["declined_checkouts"] == [str(user / api)]
    assert "declined_checkouts" not in ClaudeTrust(trusted_resources=[app]).model_dump(mode="json")


def _answers_now(db_uri: str, project_id: UUID) -> list[tuple[str, bool]]:
    return [(each.target, each.trusted) for each in get_claude_trust(db_uri=db_uri, project_id=project_id).answers]


def test_a_folder_removed_and_added_back_is_asked_again(factory_home, factory_work_item_project, user):
    project_id = UUID(factory_work_item_project)
    notes, shared = _folder(user / "notes"), _folder(user / "shared")

    def save(*folders: Path) -> None:
        save_extra_folders(db_uri=factory_home.db_uri, project_id=project_id,
                           write=ExtraFoldersWrite(folders=[str(folder) for folder in folders]))

    save(notes, shared)
    save_claude_trust(db_uri=factory_home.db_uri, project_id=project_id, write=ClaudeTrustWrite(answers=[
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.extra_folder, target=str(notes), trusted=True),
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.extra_folder, target=str(shared), trusted=False),
    ]))
    save(shared)
    save(notes, shared)
    assert _answers_now(factory_home.db_uri, project_id) == [(str(shared), False)]
    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert launch_claude_trust(session=session, project_id=str(project_id)) == ClaudeTrust(
            declined_folders=[str(shared)],
        )


def test_the_library_folder_keeps_its_answer_when_it_leaves_the_extra_folders(
    factory_home, factory_work_item_project, user,
):
    project_id = UUID(factory_work_item_project)
    notes = _folder(user / "Documents" / "notes")
    _set_folder(db_uri=factory_home.db_uri, project_id=str(project_id), folder=notes, owner=OWNER)
    save_extra_folders(db_uri=factory_home.db_uri, project_id=project_id, write=ExtraFoldersWrite(folders=[str(notes)]))
    save_claude_trust(db_uri=factory_home.db_uri, project_id=project_id, write=ClaudeTrustWrite(answers=[
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.extra_folder, target=str(notes), trusted=False),
    ]))
    save_extra_folders(db_uri=factory_home.db_uri, project_id=project_id, write=ExtraFoldersWrite(folders=[]))
    assert _answers_now(factory_home.db_uri, project_id) == [(str(notes), False)]


def test_the_working_folder_is_never_among_the_declined_worktrees():
    """A declined repository's worktree leaves the list, except the one the agent works in."""
    folders = [FactoryWorktree(resource_id=resource, path=path) for resource, path in (
        ("app", "/wt/app-1"), ("app", "/wt/app-2"), ("web", "/wt/web-1"), (None, "/project"),
    )]
    trust = ClaudeTrust(declined_resources=["app"])
    assert declined_worktrees(trust=trust, cwd="/wt/app-1", folders=folders) == {"/wt/app-2"}
    assert declined_worktrees(trust=trust, cwd="/wt/web-1", folders=folders) == {"/wt/app-1", "/wt/app-2"}


def test_a_repository_is_declined_only_by_a_dont_trust_answer(
    factory_home, factory_work_item_project, add_work_item_project_resources, user,
):
    app = _repository(add_work_item_project_resources, user, "app")
    web = _repository(add_work_item_project_resources, user, "web")
    _repository(add_work_item_project_resources, user, "docs")
    save_claude_trust(db_uri=factory_home.db_uri, project_id=UUID(factory_work_item_project), write=ClaudeTrustWrite(
        answers=[ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.repository, target=app, trusted=False),
                 ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.repository, target=web, trusted=True)],
    ))
    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert {
            resource: declines_repository(session=session, project_id=factory_work_item_project, resource_id=resource)
            for resource in ("app", "web", "docs")
        } == {"app": True, "web": False, "docs": False}
        assert declines_repository(session=session, project_id="not-a-uuid", resource_id="app") is False


def test_a_launch_with_no_project_or_an_unknown_one_carries_no_answers(factory_home):
    with read_transaction(db_uri=factory_home.db_uri) as session:
        assert launch_claude_trust(session=session, project_id=None) == ClaudeTrust()
        assert launch_claude_trust(session=session, project_id="not-a-uuid") == ClaudeTrust()
        assert launch_claude_trust(session=session, project_id=str(uuid4())) == ClaudeTrust()


async def test_the_go_and_a_relaunch_carry_the_answers_for_a_claude_code_tab(store, user, add_work_item_project_resources, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    app = _repository(add_work_item_project_resources, user, "app")
    web = _repository(add_work_item_project_resources, user, "web")
    shared = _folder(user / "shared")
    save_extra_folders(db_uri=store.db_uri, project_id=UUID(store.project_id), write=ExtraFoldersWrite(folders=[str(shared)]))
    recorded_go(store, ask_id="before-answers")
    async with _client() as client:
        before = await check(client, session_id=str(uuid4()), ask_id="before-answers")
    assert before.status_code == 200, before.text
    assert before.json()["claude_trust"] == ClaudeTrust().model_dump(mode="json")

    save_claude_trust(db_uri=store.db_uri, project_id=UUID(store.project_id), write=ClaudeTrustWrite(answers=[
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.repository, target=app, trusted=True),
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.repository, target=web, trusted=False),
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.extra_folder, target=str(shared), trusted=False),
    ]))
    expected = {
        "trusted_resources": [app], "declined_resources": [web], "trusted_folders": [], "declined_folders": [str(shared)],
        "declined_checkouts": [str(user / web)],
    }
    recorded_go(store, ask_id="after-answers")
    async with _client() as client:
        answer = await check(client, session_id=str(uuid4()), ask_id="after-answers")
        assert answer.status_code == 200, answer.text
        assert answer.json()["claude_trust"] == expected
        agent = await launched(client=client, store=store)
        await exited(client=client, agent=agent, quitting=True)
        relaunched = await relaunch(client=client, session_id=agent.session_id, intent="restore", seq=agent.launch_seq)
    assert relaunched.status_code == 200, relaunched.text
    assert relaunched.json()["claude_trust"] == expected
    # Neither gives a Claude Code tab the extra folder the Project declined.
    assert str(shared) not in answer.json()["extra_folders"]
    assert str(shared) not in relaunched.json()["extra_folders"]


def _moved_behind_a_link(folder: Path, user: Path) -> Path:
    """Move ``folder`` elsewhere and leave a link at its path, as after the person moved it to another disk. Answers
    the folder's new place."""
    moved = user / "moved" / folder.name
    moved.parent.mkdir(exist_ok=True)
    folder.rename(moved)
    folder.symlink_to(moved, target_is_directory=True)
    return moved


async def test_a_claude_code_go_leaves_out_a_declined_folder_and_names_each_folder_by_the_path_it_resolves_to(
    store, user, monkeypatch,
):
    """Each answer names the folder by the path the Project stored, and a launch resolves the path again, so a folder
    that turned into a link since its answer still meets it: the declined one stays off the launch, and the trusted
    one carries the path desktop main gets."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    shared, notes = _folder(user / "shared"), _folder(user / "notes")
    project_id = UUID(store.project_id)
    save_extra_folders(
        db_uri=store.db_uri, project_id=project_id, write=ExtraFoldersWrite(folders=[str(shared), str(notes)]),
    )
    save_claude_trust(db_uri=store.db_uri, project_id=project_id, write=ClaudeTrustWrite(answers=[
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.extra_folder, target=str(shared), trusted=False),
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.extra_folder, target=str(notes), trusted=True),
    ]))
    moved_shared, moved_notes = _moved_behind_a_link(shared, user), _moved_behind_a_link(notes, user)
    recorded_go(store, ask_id="claude-go")
    async with _client() as client:
        answer = await check(client, session_id=str(uuid4()), ask_id="claude-go")
    assert answer.status_code == 200, answer.text
    assert str(moved_notes) in answer.json()["extra_folders"]
    assert str(moved_shared) not in answer.json()["extra_folders"]
    assert answer.json()["claude_trust"] == {
        "trusted_resources": [], "declined_resources": [], "trusted_folders": [str(moved_notes)],
        "declined_folders": [str(shared)],
    }
    # A relaunch's folders follow the same rule for a Claude Code tab alone.
    for claude_code in (True, False):
        folders = launch_extra_folders(db_uri=store.db_uri, project_id=store.project_id, claude_code=claude_code)
        assert (str(moved_shared) in folders) is not claude_code


async def test_a_trusted_library_folder_that_turned_into_a_link_loop_keeps_its_stored_path_and_the_go_starts(
    store, user, monkeypatch,
):
    """A launch leaves out a Library folder that no longer opens, and its Trust names the folder as stored."""
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    library = user / "Documents" / "notes"
    library.parent.mkdir(parents=True)
    _set_folder(db_uri=store.db_uri, project_id=store.project_id, folder=library, owner=OWNER)
    save_claude_trust(db_uri=store.db_uri, project_id=UUID(store.project_id), write=ClaudeTrustWrite(answers=[
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.extra_folder, target=str(library), trusted=True),
    ]))
    library.symlink_to(library)
    recorded_go(store, ask_id="claude-go")
    async with _client() as client:
        answer = await check(client, session_id=str(uuid4()), ask_id="claude-go")
    assert answer.status_code == 200, answer.text
    assert answer.json()["claude_trust"]["trusted_folders"] == [str(library)]
    assert str(library) not in answer.json()["extra_folders"]


async def test_a_codex_go_carries_no_claude_code_answers_and_keeps_a_declined_folder(
    store, user, add_work_item_project_resources, monkeypatch,
):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    app = _repository(add_work_item_project_resources, user, "app")
    web = _repository(add_work_item_project_resources, user, "web")
    shared = _folder(user / "shared")
    project_id = UUID(store.project_id)
    save_extra_folders(db_uri=store.db_uri, project_id=project_id, write=ExtraFoldersWrite(folders=[str(shared)]))
    save_claude_trust(db_uri=store.db_uri, project_id=project_id, write=ClaudeTrustWrite(answers=[
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.repository, target=app, trusted=True),
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.repository, target=web, trusted=False),
        ClaudeTrustAnswer(kind=ClaudeTrustTargetKind.extra_folder, target=str(shared), trusted=False),
    ]))
    recorded_go(store, pick=CODEX_PICK, ask_id="codex-go")
    async with _client() as client:
        answer = await codex_check(client, session_id=str(uuid4()), ask_id="codex-go")
    assert answer.status_code == 200, answer.text
    assert answer.json()["claude_trust"] == ClaudeTrust().model_dump(mode="json")
    assert str(shared) in answer.json()["extra_folders"]


async def test_a_library_folder_longer_than_an_extra_folder_saves_its_answer(api, body, factory_home):
    """A Library folder may be 4096 characters long, so its answer saves past an extra folder's bound."""
    library = "/" + "/".join(["l" * 199] * 10)
    assert len(library) == 2000
    _set_folder(db_uri=factory_home.db_uri, project_id=body["project_id"], folder=Path(library), owner=OWNER)
    async with api as client:
        saved = await client.put(_path(body["project_id"]), headers=START, json={
            "answers": [_answer("extra_folder", library, True)],
        })
    assert saved.status_code == 200, saved.text
    assert saved.json()["answers"] == [_answer("extra_folder", library, True)]
    assert [target["target"] for target in saved.json()["targets"]] == [library]


@pytest.mark.parametrize("method", ["GET", "PUT"])
def test_the_bearer_gate_holds_with_authentication_off(factory_home, factory_work_item_project, monkeypatch, method):
    """The answers decide what every agent may work in, so both routes take desktop main's token on a server
    started with authentication off, as the extra folders route does."""
    from fastapi.testclient import TestClient

    from cowork.common.settings.app_settings import get_app_settings
    from cowork.server import create_app

    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "false")
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    client = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    try:
        answer = client.request(method, _path(factory_work_item_project), json={"answers": []} if method == "PUT" else None)
    finally:
        client.close()
    assert (answer.status_code, answer.json()["detail"]) == (401, "Unauthorized")
