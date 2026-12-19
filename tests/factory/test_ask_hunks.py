"""Conflict reads stay with the ask, the signed-in account and the session's prepared roots."""

import base64
import os
from datetime import UTC, datetime
from io import BytesIO
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from cowork import app_secret
from cowork.coding.contracts import CodingSession, TaskWorkspace, WorkspaceKind
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import ask_hunks
from cowork.factory.ask_broker import record_opening_in_transaction
from cowork.factory.ask_records import Ask, AskQuestion
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event
from cowork.factory.events import SessionLaunching, SessionLaunchingData
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.mcp_questions import QuestionInput
from cowork.factory.models import FactoryHostedTab, FactoryWorktree
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import write_transaction
from cowork.server import create_app
from tests._launch_handoff import PROOF, TOKEN


# The form of an MCP question's id (mcp_questions.QuestionRequest.ask_id), the only asks this route reads.
ASK_ID = "mcp-question-" + "0123456789abcdef" * 4
SEGMENT = "~" + base64.urlsafe_b64encode(ASK_ID.encode()).decode().rstrip("=")
HUNKS = f"/api/v1/factory/asks/{SEGMENT}/hunks?id_encoding=base64url"
WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF}
BLOCK = "<<<<<<< HEAD\nleft\n=======\nright\n>>>>>>> topic\n"


@pytest.fixture
def api(factory_home, handoff_held, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    client = TestClient(create_app(), base_url="http://127.0.0.1:26866", client=("127.0.0.1", 12345))
    client.headers.update({"Authorization": f"Bearer {TOKEN}", FACTORY_SIGNED_IN_HEADER: "1"})
    try:
        yield client
    finally:
        client.close()


def _launch(store, harness, owner="owner", *, project_id="project", work_item_id=None):
    return append_event(db_uri=store.db_uri, event=SessionLaunching(
        user_id=owner, project_id=project_id, work_item_id=work_item_id, session_id="agent", harness=harness, source="launcher",
        data=SessionLaunchingData(name="Agent", flow_agent="build" if work_item_id else "coordinator", mode="manual"),
    )).row.seq


def _question(store, files, *, harness="claude_code", owner="owner", roots=(), project_id="project", work_item_id=None,
              ask_id=ASK_ID):
    launch_seq = _launch(store, harness, owner, project_id=project_id, work_item_id=work_item_id)
    with write_transaction(db_uri=store.db_uri) as db:
        _, created = record_opening_in_transaction(
            db=db, launch_seq=launch_seq,
            ask=Ask(ask_id=ask_id, kind="question", summary="Which side?", harness=harness, session_id="agent",
                    questions=[AskQuestion(text="Which side?")], work_item_id=work_item_id,
                    answerable_in=["inbox", "tab"], files=[str(file) for file in files]),
            user_id=owner, project_id=project_id, source="mcp",
        )
        assert created
        if roots:
            db.add(FactoryHostedTab(
                tab_id="agent", launch_seq=launch_seq, user_id=owner, project_id=project_id, harness=harness, name="Agent",
                work_item_id=work_item_id, flow_agent="build" if work_item_id else "coordinator",
                cwd=str(roots[0]), extra_dirs=list(map(str, roots[1:])),
                launch_mode="own_login", ultracode=False, state="working", tab_open=True, opened_at=datetime.now(UTC),
            ))


def test_window_reads_the_named_files_live_under_their_own_repositories(api, factory_home, tmp_path):
    main, other = tmp_path / "frontend", tmp_path / "backend"
    for folder in (main, other):
        folder.mkdir()
    path = "same.txt"
    (main / path).write_text("outside the block\n" + BLOCK + "hidden middle\n" + BLOCK, newline="\n")
    (other / path).write_bytes(BLOCK.encode())
    (main / "unlisted.txt").write_text(BLOCK.replace("right", "unlisted"))
    _question(factory_home, [path, other / path, path], roots=[main, other])

    reply = api.get(HUNKS, params={"ignored_path": str(main / "unlisted.txt"), "id_encoding": "base64url"}, headers=WINDOW)
    assert reply.status_code == 200 and reply.headers["Cache-Control"] == "no-store"
    assert reply.json()["files"] == [
        {"path": path, "repository": "frontend", "hunks": BLOCK * 2, "incomplete": False},
        {"path": str(other / path), "repository": "backend", "hunks": BLOCK, "incomplete": False},
    ]
    (main / path).write_text("clean\n<<<<<<< unfinished\n")
    assert api.get(HUNKS, headers=WINDOW).json()["files"][0]["hunks"] == ""


def test_cap_counts_hunk_bytes_after_an_arbitrarily_long_clean_line(api, factory_home, tmp_path):
    folder = tmp_path / "repo"
    folder.mkdir()
    block = "<<<<<<< ours\n" + "é" * 9000 + "\n=======\nright\n>>>>>>> theirs\n"
    (folder / "source").write_text("p" * 12000 + "\n" + block, encoding="utf-8", newline="\n")
    _question(factory_home, ["source"], roots=[folder], harness="codex_tab")
    result = api.get(HUNKS, headers=WINDOW).json()["files"][0]
    assert result["hunks"] == block.encode()[:8192].decode("utf-8", "ignore")
    assert result["incomplete"]


def test_scan_budget_includes_only_completed_blocks(monkeypatch):
    complete = BLOCK.encode()
    partial = b"<<<<<<< unfinished\nours\n===="
    budget = len(complete + partial)
    monkeypatch.setattr(ask_hunks, "SCAN_BYTES_PER_FILE", budget)
    content = complete + partial + b"===\ntheirs\n>>>>>>> main\n"
    stream = BytesIO(content)
    assert ask_hunks._conflicts(stream, len(content)) == (BLOCK, True)
    assert stream.tell() == budget
    assert ask_hunks._conflicts(BytesIO(b"x" * budget), budget) == ("", False)
    assert ask_hunks._conflicts(BytesIO(b"x" * (budget + 1)), budget + 1) == ("", True)


def test_question_input_keeps_distinct_paths_in_order():
    args = QuestionInput(question="Which files?", files=["main.py", "other/main.py", "main.py"])
    assert args.files == ["main.py", "other/main.py"]


def test_removed_primary_keeps_only_absolute_secondary_reads(api, factory_home, factory_work_item_project, tmp_path):
    primary, secondary = tmp_path / "first", tmp_path / "second"
    secondary.mkdir()
    path = secondary / "source"
    path.write_bytes(BLOCK.encode())
    item = create_work_item(db_uri=factory_home.db_uri, owner_user_id="owner", project_id=factory_work_item_project,
                            item=WorkItemCreate(title="Decide merge"))
    _question(factory_home, ["source", path], roots=[primary, secondary], project_id=factory_work_item_project,
              work_item_id=item.id)
    with write_transaction(db_uri=factory_home.db_uri) as db:
        now = datetime.now(UTC)
        db.add(FactoryWorktree(owner_user_id="owner", session_id="agent", work_item_id=item.id,
                               position=0, kind="worktree", path=str(primary), resource_id=None, source_path=str(primary),
                               commit=None, created_at=now, removed_at=now))
    response = api.get(HUNKS, headers=WINDOW)
    assert response.status_code == 200
    assert response.json()["files"] == [{"path": str(path), "repository": "second", "hunks": BLOCK, "incomplete": False}]


@pytest.mark.skipif(os.name != "nt", reason="Windows workspace file handles")
def test_windows_workspace_file_read_and_outside_refusal(tmp_path):
    root = tmp_path / "project"
    root.mkdir()
    workspaces = ask_hunks.QuestionWorkspaces(root, {root: "project"})
    (root / "source").write_bytes(BLOCK.encode())
    assert ask_hunks._read_file("source", workspaces).hunks == BLOCK
    with pytest.raises(PermissionError):
        ask_hunks._read_file(str(tmp_path / "other"), workspaces)


def test_visible_files_survive_a_missing_and_a_refused_file(api, factory_home, tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = tmp_path / "other"
    outside.write_text(BLOCK.replace("right", "unrelated"))
    (repo / "ours").write_bytes(BLOCK.encode())
    _question(factory_home, ["missing", outside, "ours"], roots=[repo])
    response = api.get(HUNKS, headers=WINDOW)
    assert response.status_code == 200
    assert response.json() == {"files": [{"path": "ours", "repository": "repo", "hunks": BLOCK, "incomplete": False}]}


def test_only_missing_files_are_unavailable(api, factory_home, tmp_path):
    _question(factory_home, ["missing"], roots=[tmp_path])
    assert api.get(HUNKS, headers=WINDOW).status_code == 404


@pytest.mark.parametrize("harness", ["claude_code", "codex_engine"])
def test_relaunch_cannot_supply_an_old_questions_files(api, factory_home, tmp_path, monkeypatch, harness):
    (tmp_path / "source").write_text(BLOCK)
    if harness == "codex_engine":
        monkeypatch.setattr(ask_hunks, "_engine_roots", lambda *_: ask_hunks.QuestionWorkspaces(tmp_path, {tmp_path: "repo"}))
    _question(factory_home, ["source"], harness=harness, roots=[tmp_path] if harness == "claude_code" else [])
    assert api.get(HUNKS, headers=WINDOW).status_code == 200
    launch_seq = _launch(factory_home, harness)
    if harness == "claude_code":
        with write_transaction(db_uri=factory_home.db_uri) as db:
            tab = db.get(FactoryHostedTab, "agent")
            tab.launch_seq = launch_seq
            db.add(tab)
    assert api.get(HUNKS, headers=WINDOW).status_code == 404


def test_relaunch_during_a_file_read_discards_the_response(api, factory_home, tmp_path, monkeypatch):
    (tmp_path / "source").write_text(BLOCK)
    _question(factory_home, ["source"], roots=[tmp_path])
    read_file = ask_hunks._read_file

    def read_then_relaunch(name, roots):
        result = read_file(name, roots)
        _launch(factory_home, "claude_code")
        return result

    monkeypatch.setattr(ask_hunks, "_read_file", read_then_relaunch)
    response = api.get(HUNKS, headers=WINDOW)
    assert response.status_code == 404 and BLOCK not in response.text


def test_hosted_receipt_must_belong_to_the_questions_launch(api, factory_home, tmp_path):
    (tmp_path / "source").write_text(BLOCK)
    _question(factory_home, ["source"], roots=[tmp_path])
    with write_transaction(db_uri=factory_home.db_uri) as db:
        tab = db.get(FactoryHostedTab, "agent")
        tab.launch_seq = None
        db.add(tab)
    assert api.get(HUNKS, headers=WINDOW).status_code == 404


@pytest.mark.parametrize("path_kind", ["outside_relative", "outside_absolute", "outside_link", "swapped_root"])
def test_paths_resolving_outside_the_registered_root_return_no_text(api, factory_home, tmp_path, path_kind):
    folder, outside = tmp_path / "repo", tmp_path / "other"
    folder.mkdir()
    outside.mkdir()
    (outside / "source").write_text(BLOCK)
    if path_kind == "outside_relative":
        path = "../other/source"
    elif path_kind == "outside_absolute":
        path = str(outside / "source")
    elif path_kind == "outside_link":
        (folder / "link").symlink_to(outside, target_is_directory=True)
        path = "link/source"
    else:
        folder.rename(tmp_path / "moved")
        folder.symlink_to(outside, target_is_directory=True)
        path = "source"
    _question(factory_home, [path], roots=[folder])
    reply = api.get(HUNKS, headers=WINDOW)
    assert reply.status_code == 403 and BLOCK not in reply.text


def test_read_requires_proof_a_live_handoff_and_the_ask_owner(api, factory_home, monkeypatch):
    _question(factory_home, ["source"], owner="another account")
    assert api.get(HUNKS).status_code == 403
    assert api.get(HUNKS, headers=WINDOW).status_code == 404
    assert api.get(HUNKS, headers={**WINDOW, FACTORY_SIGNED_IN_HEADER: "0"}).status_code == 401
    monkeypatch.setattr(app_secret, "_handoff", None)
    assert api.get(HUNKS, headers=WINDOW).status_code == 403


@pytest.mark.parametrize("resource,expected", [("primary", 200), ("second", 200), ("extra", 403)])
def test_engine_reads_only_its_prepared_project_workspaces(api, factory_home, tmp_path, monkeypatch, resource, expected):
    paths = {key: tmp_path / key for key in ("primary", "second", "extra")}
    for folder in paths.values():
        folder.mkdir()
        (folder / "code.py").write_bytes(BLOCK.encode())
    workspaces = [TaskWorkspace(folder_id=key, folder_name=f"repo-{key}", source_path=str(folder),
                                workspace_path=str(folder), workspace_kind=WorkspaceKind.git_worktree)
                  for key, folder in paths.items() if key != "extra"]
    task = CodingSession(id="agent", title="Task", model="m", engine_id="codex", engine_adapter_version="1",
                         project_id="project", source_path=str(paths["primary"]), workspace_path=str(paths["primary"]),
                         workspace_kind=WorkspaceKind.git_worktree, workspaces=workspaces,
                         additional_dirs=[str(paths["second"]), str(paths["extra"])])
    service = Mock()
    service.get_session.return_value = task
    monkeypatch.setattr("cowork.coding.service.get_coding_service", lambda: service)
    file = "code.py" if resource == "primary" else str(paths[resource] / "code.py")
    _question(factory_home, [file], harness="codex_engine")
    reply = api.get(HUNKS, headers=WINDOW)
    service.get_session.assert_called_once_with("agent")
    assert reply.status_code == expected
    if expected == 200:
        assert reply.json() == {"files": [{"path": file, "repository": f"repo-{resource}", "hunks": BLOCK, "incomplete": False}]}
    else:
        assert BLOCK not in reply.text


def test_an_ask_id_that_holds_a_path_separator_reads_nothing(api, factory_home, tmp_path):
    # No MCP question's id holds one, so the route refuses such an id even where a row has it.
    main = tmp_path / "frontend"
    main.mkdir()
    (main / "same.txt").write_bytes(BLOCK.encode())
    ask_id = "question/✓"
    _question(factory_home, ["same.txt"], roots=[main], ask_id=ask_id)
    segment = "~" + base64.urlsafe_b64encode(ask_id.encode()).decode().rstrip("=")

    reply = api.get(f"/api/v1/factory/asks/{segment}/hunks?id_encoding=base64url", headers=WINDOW)

    assert reply.status_code == 404
    assert reply.json() == {"detail": "Question not found"}
