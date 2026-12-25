from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import pytest

from cowork.coding.contracts import CodingSession, TaskWorkspace, WorkspaceKind
from cowork.coding.integration_mcp import CodeIntegrationMcp
from cowork.coding.project_models import CodeProject, ProjectConnection, ProjectFolder
from cowork.coding.project_store import CodeProjectStore
from cowork.coding.store import CodingStore
from cowork.factory import events
from cowork.factory.event_stream import append_event
from cowork.factory.models import FactoryStreamState
from cowork.factory.write_path import write_transaction


pytestmark = pytest.mark.usefixtures("desktop_project_catalogue")


def test_agent_neutral_mcp_exposes_project_context_as_read_only_tools(tmp_path: Path, desktop_project_catalogue) -> None:
    source = tmp_path / "source"
    workspace = tmp_path / "workspace"
    source.mkdir()
    workspace.mkdir()
    project = CodeProject(
        id="product",
        name="Product",
        folders=[ProjectFolder(id="app", name="App", path=str(source), base_branch="staging")],
        connections=[ProjectConnection(provider="github", name="work", label="Work GitHub")],
    )
    CodeProjectStore(tmp_path).create(project)
    CodingStore(tmp_path).save_session(
        CodingSession(
            id="task-1",
            title="Task",
            engine_id="codex",
            engine_adapter_version="1",
            model="gpt-5.6-sol",
            project_id=project.id,
            project_name=project.name,
            source_path=str(source),
            workspace_path=str(workspace),
            workspace_kind=WorkspaceKind.git_worktree,
            workspaces=[
                TaskWorkspace(
                    folder_id="app",
                    folder_name="App",
                    source_path=str(source),
                    workspace_path=str(workspace),
                    workspace_kind=WorkspaceKind.git_worktree,
                    base_branch="staging",
                    task_branch="cowork/product/task-1",
                )
            ],
            guidance_summary="Team playbook · 3 active items",
            source_contexts=[{"provider": "github", "kind": "issue", "url": "https://github.com/example/repo/issues/1"}],
        )
    )

    # The engine starts this helper in a fresh interpreter, without pytest's
    # preloaded SQL models or the sidecar's server imports.
    requests = (
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "mindshub_project_context"}},
    )
    process = subprocess.run(
        [sys.executable, "-m", "cowork.coding.integration_mcp", str(tmp_path), "task-1"],
        env={**os.environ, "COWORK_HOME": str(tmp_path), "DATABASE_URI": desktop_project_catalogue.database.uri},
        input="".join(json.dumps(request) + "\n" for request in requests),
        capture_output=True, text=True, check=True, timeout=45,
    )
    tools, result = (json.loads(line)["result"] for line in process.stdout.splitlines())
    names = {item["name"] for item in tools["tools"]}
    assert names == {"mindshub_project_context", "mindshub_read_developer_context"}
    assert all("write" not in name and "publish" not in name for name in names)

    payload = json.loads(result["content"][0]["text"])
    assert payload["project"] == "Product"
    assert payload["folders"][0]["taskBranch"] == "cowork/product/task-1"
    # No saved credential in this test, so GitHub's own tools report unavailable.
    assert payload["connectedTools"] == [{"provider": "github", "label": "Work GitHub", "tools": "Unavailable"}]


def test_legacy_server_does_not_adopt_a_path_only_engines_factory_project(tmp_path: Path, desktop_project_catalogue) -> None:
    db_uri = desktop_project_catalogue.database.uri
    with write_transaction(db_uri=db_uri) as db:
        db.add(FactoryStreamState(id=1, epoch=1, last_seq=0, epoch_set_at=datetime.now(UTC)))
    project = CodeProjectStore(tmp_path).create(CodeProject(id="product", name="Product"))
    task = CodingSession(
        id="path-task", title="Review", engine_id="codex", engine_adapter_version="1", model="gpt",
        project_id=None, source_path="/source", workspace_path="/worktree", workspace_kind=WorkspaceKind.git_worktree,
    )
    CodingStore(tmp_path).save_session(task)
    with pytest.raises(RuntimeError, match="not linked to a Code Project"):
        CodeIntegrationMcp(tmp_path, task.id)
    append_event(db_uri=db_uri, event=events.SessionLaunching(
        user_id="owner", project_id=project.id, session_id=task.id, work_item_id="work",
        harness="codex_engine", source="launcher",
        data=events.SessionLaunchingData(name="Review", flow_agent="review", mode="manual"),
    ))
    with pytest.raises(RuntimeError, match="not linked to a Code Project"):
        CodeIntegrationMcp(tmp_path, task.id)
