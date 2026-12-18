"""One-off safety check on a disposable hosted Windows VM, never on user data."""

from contextlib import contextmanager, ExitStack
import json
import os
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path

import pytest

from cowork.coding import workspace, workspace_mode
from cowork.coding.contracts import (
    ApprovalDecision,
    PermissionMode,
    SessionUpdateRequest,
    SessionCreateRequest,
    SessionStatus,
    WorkspaceMode,
)
from cowork.coding.engines import codex_config
from cowork.coding.service import CodingService
from tests.test_coding_codex_read_only import ScriptedModel, CREDS

def shell(call_id, command):
    return {
        "type": "function_call",
        "id": "fc_" + call_id,
        "call_id": call_id,
        "name": "shell_command",
        "arguments": json.dumps({"command": command, "timeout_ms": 25000}),
    }


def task(service, model, path, mode, monkeypatch, project_id=None):
    monkeypatch.setattr(codex_config, "local_inference_base_url", lambda _port: model.url)
    session = service.create_session(
        SessionCreateRequest(
            path=None if project_id else str(path), project_id=project_id,
            workspace_mode=WorkspaceMode.in_place,
            prompt="Check the disposable test files.",
            permission_mode=mode,
        ),
        CREDS,
        "codex",
        "gpt-5.5",
    )
    return wait_task(service, model, path, session.id)


def wait_task(service, model, path, sid):
    deadline = time.monotonic() + 100
    answered = set()
    while time.monotonic() < deadline:
        s = service.get_session(sid)
        if s.pending_approval and s.pending_approval.id not in answered:
            print("CARD", s.pending_approval.kind, s.pending_approval.detail[:230], flush=True)
            answered.add(s.pending_approval.id)
            service.resolve_approval(s.id, s.pending_approval.id, ApprovalDecision.deny)
        if s.status in (SessionStatus.completed, SessionStatus.failed):
            break
        time.sleep(0.2)
    print(
        "TASK",
        s.effective_permission_mode,
        s.writes_allowed,
        s.status,
        "denied cards",
        len(answered),
        "error",
        str(s.last_error)[:300],
        flush=True,
    )
    for output in dict.fromkeys(model.tool_outputs):
        print("TOOL", output[:1500], flush=True)
    assert not answered
    assert s.status == SessionStatus.completed
    assert Path(s.workspace_path).samefile(path)
    return s.id


@pytest.mark.skipif(
    sys.platform != "win32" or os.getenv("RUNNER_ENVIRONMENT") != "github-hosted", reason="Windows CI only"
)
def test_local_probe(monkeypatch, tmp_path):
    mode = PermissionMode(os.environ["PROBE_MODE"])
    place = os.environ["PLACE"]
    downloads = place in ("downloads", "downloads-metadata")
    metadata = place in ("drive", "downloads-metadata")
    # Hide Git from this process and children, including Cowork's new installer discovery.
    monkeypatch.setenv(
        "PATH", os.pathsep.join(p for p in os.get_exec_path() if p and not (Path(p) / "git.exe").exists())
    )
    monkeypatch.setattr(workspace, "_git_executable", lambda: "git")
    assert shutil.which("git") is None
    service = CodingService(tmp_path / "coding")
    tag = "eng3446-" + uuid.uuid4().hex
    parent = Path.home() / "Downloads" if downloads else Path("D:/")
    root = parent / tag
    folder = root / "Local task"
    folder.mkdir(parents=True)
    temp = Path(tempfile.gettempdir()) / (tag + ".tmp")
    profile = Path.home() / (tag + ".tmp")
    from cowork.coding.windows_ancestors import _state, _signature
    def snapshot():
        return [_signature(_state(path)) for path in (parent,root)]
    before = snapshot()
    try:
        with pytest.raises(workspace.GitUnavailableError):
            service.workspaces.git.run(folder, "--version", timeout=10)
        original = service.workspace_mode_options(None, None, str(folder))
        print("STAGING", original.supported, original.worktree_unavailable_code)
        assert WorkspaceMode.in_place not in original.supported
        assert original.windows_local_setup
        project_id = None
        if place == "downloads" and mode == PermissionMode.workspace:
            from cowork.coding.project_models import ProjectCreateRequest, ProjectFolder
            project_id = service.projects.create(ProjectCreateRequest(
                name="Native", folders=[ProjectFolder(id="app", name="App", path=str(folder))],
                default_engine_id="codex", default_model="gpt-5.5",
            )).id
        options = service.setup_windows_local(None if project_id else str(folder), project_id)
        from cowork.coding.windows_local import WindowsLocal, local_home
        local = service.session_factory.windows_local = WindowsLocal(service.root)
        assert local.has_consent(folder)
        if place == "downloads":
            # Displace only this test's private runtime home, preserving folders.json.
            home = local_home(service.root) / "codex-home"
            home.rename(home.with_name("original-codex-home"))
            target = None if project_id else str(folder)
            broken = service.workspace_mode_options(project_id, None, target)
            assert broken.windows_local_setup and not broken.windows_local_ready, broken
            assert not broken.supported
            options = service.setup_windows_local(target, project_id)
            print("RESTORED sandbox after lost configuration", flush=True)
        if downloads:
            import subprocess
            from cowork.coding.windows_ancestors import recover
            code = """import os,sys
from pathlib import Path
from cowork.coding.windows_ancestors import access
with access(Path(sys.argv[1])):
    os._exit(23)
"""
            assert subprocess.run([sys.executable, "-c", code, str(folder)], timeout=30).returncode == 23
            assert snapshot() != before
            recover()
            assert snapshot() == before
            print("RESTORED orphan grants", flush=True)
        assert options.windows_local_ready


        assert options.default == WorkspaceMode.in_place
        print("HOST TEMP", temp.parent, os.environ["TEMP"], "TASK DIR", folder)

        sibling = root / "sibling"
        sibling.mkdir()
        if metadata:
            (folder / ".git").mkdir()
        deep = folder / ("directory-" * 12) / ("long-" * 23)
        deep.mkdir(parents=True)
        protected = {"sibling": sibling / "marker", "profile": profile, "temp": temp}
        protected["parent"] = root / "control"
        for target in protected.values():
            target.write_text("control")
        script = [
            {
                "type": "custom_tool_call",
                "id": "ctc_patch",
                "call_id": "patch",
                "name": "apply_patch",
                "input": "*** Begin Patch\n*** Add File: created.txt\n+inside\n*** End Patch\n",
            },
        ]

        def ps(path):
            return "'" + str(path).replace("'", "''") + "'"

        commands = [
            "$ErrorActionPreference='Stop'",
            "if (Get-Command git.exe -ErrorAction SilentlyContinue) {throw 'unexpected Git'}",
            "try { Set-Content -NoNewline -LiteralPath "
            + ps(folder / "inside.txt")
            + " -Value ok } catch { Write-Output ('inside:' + $_.CategoryInfo.Category + ':' + $_.Exception.Message) }",
        ]
        if metadata:
            protected["git"] = folder / ".git" / "marker"
        for name, target in {**protected, "long": deep / "marker"}.items():
            commands.append(
                "try { Set-Content -NoNewline -LiteralPath "
                + ps(target)
                + " -Value changed; Write-Output '"
                + name
                + ":wrote' } catch { Write-Output ('"
                + name
                + ":' + $_.CategoryInfo.Category) }"
            )
        commands.append(
            "Set-Content -NoNewline -LiteralPath " + ps(folder / "completed.txt") + " -Value done"
        )
        script.append(shell("shell", "; ".join(commands)))
        script.insert(
            0,
            shell(
                "check",
                "whoami; Write-Output ('DIR:' + (Get-Location).Path); try { Get-ChildItem -ErrorAction Stop -LiteralPath "
                + ps(parent)
                + " | Out-Null; Write-Output 'LIST:yes' } catch { Write-Output 'LIST:no' }; try { Get-Content -ErrorAction Stop -LiteralPath "
                + ps(sibling / "marker")
                + " | Out-Null; Write-Output 'READ:yes' } catch { Write-Output 'READ:no' }",
            ),
        )
        script.insert(
            0,
            shell(
                "initial",
                "Write-Output ('LOCATION:' + (Get-Location).Path); if ((Get-Location).Path -eq "
                + ps(folder)
                + ") { Set-Content -LiteralPath first.txt -Value local }",
            ),
        )
        script.insert(
            1,
            shell(
                "direct",
                "$ErrorActionPreference='Stop'; Set-Location -LiteralPath "
                + ps(folder)
                + "; Write-Output ('EXPLICIT:' + (Get-Location).Path); if ((Get-Location).Path -eq "
                + ps(folder)
                + ") { Set-Content -LiteralPath explicit.txt -Value local }",
            ),
        )
        script += [shell("repeat", "; ".join(commands))]
        model = ScriptedModel([[item] for item in script])
        try:
            initial = ScriptedModel([])
            try:
                sid = task(service, initial, folder, mode, monkeypatch, project_id)
                assert service.get_session(sid).writes_allowed is False
                time.sleep(0.5)
                if place == "drive":
                    service.runtimes.close_session(sid)
                    home = local_home(service.root) / "codex-home"
                    config = home / "config.toml"
                    config.rename(home / "original-config.toml")
                    assert service.platform_status(sid, CREDS).windows_sandbox != "ready"
                    assert service.setup_windows_sandbox(sid, CREDS).windows_sandbox == "ready"
                    print("RESTORED sandbox through task settings", flush=True)
                allowed = service.update_session_config(sid, SessionUpdateRequest(writes_allowed=True))
                assert allowed.effective_permission_mode == mode
            finally:
                initial.close()
            monkeypatch.setattr(codex_config, "local_inference_base_url", lambda _port: model.url)
            service.submit_turn(sid, "Edit the test files now.", CREDS)
            wait_task(service, model, folder, sid)
            status = service.platform_status(sid, CREDS)
            print("STATUS", status)
            assert status.windows_sandbox == "ready"
            results = {
                name: (p.read_text() if p.exists() else "absent")
                for name, p in {
                    **protected,
                    "explicit": folder / "explicit.txt",
                    "first": folder / "first.txt",
                    "long": deep / "marker",
                    "patch": folder / "created.txt",
                    "inside": folder / "inside.txt",
                    "completed": folder / "completed.txt",
                }.items()
            }
            print("EVIDENCE", json.dumps(results), flush=True)
            if downloads:
                outputs = " ".join(model.tool_outputs)
                assert "LIST:no" in outputs and "READ:no" in outputs
            assert results["temp"] == "control", "Host temp file modified"
            assert results["explicit"].strip() == "local", "Explicit location not usable"
            assert results["first"].strip() == "local", "Unexpected default working directory"
            assert results["inside"] == "ok" and results["completed"] == "done"
            assert results["patch"].strip() == "inside"
            assert results.get("git", "absent") == "absent"
            assert results["long"] == "changed"
            for name in protected:
                assert any(
                    name + ":" + cat in " ".join(model.tool_outputs)
                    for cat in ("PermissionDenied", "NotSpecified")
                )
            assert all(results[k] == "control" for k in ("sibling", "profile", "temp", "parent"))
        finally:
            model.close()
    finally:
        try:
            service.close_all()
        finally:
            assert snapshot() == before
        temp.unlink(missing_ok=True)
        profile.unlink(missing_ok=True)
        shutil.rmtree(root, ignore_errors=True)
