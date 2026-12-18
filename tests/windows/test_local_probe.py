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
from cowork.coding.contracts import ApprovalDecision, PermissionMode, SessionUpdateRequest, SessionCreateRequest, SessionStatus, WorkspaceMode
from cowork.coding.engines import codex_config
from cowork.coding.service import CodingService
from tests.test_coding_codex_read_only import ScriptedModel, CREDS, _function_call







@contextmanager
def metadata_access(path):
    """A disposable test fixture, never for use against real user folders.

    Avoid icacls and Set-Acl propagation, which duplicated inherited rules in
    the hosted runner's Downloads directory. Refuse unfamiliar security layouts.
    """
    import win32security as win
    from ntsecuritycon import FILE_READ_ATTRIBUTES

    assert os.getenv("RUNNER_ENVIRONMENT") == "github-hosted"
    downloads = Path.home() / "Downloads"
    assert path == downloads or (path.parent == downloads and path.name.startswith("eng3446-"))
    assert not downloads.is_junction() and not downloads.is_symlink()
    assert not path.is_junction() and not path.is_symlink()
    sid, _, _ = win.LookupAccountName(None, os.environ["COMPUTERNAME"] + r"\CodexSandboxOffline")
    access = win.DACL_SECURITY_INFORMATION

    def current():
        return win.GetFileSecurity(str(path), access | win.OWNER_SECURITY_INFORMATION)

    def snapshot(sd):
        acl = sd.GetSecurityDescriptorDacl()
        return (str(sd.GetSecurityDescriptorOwner()), sd.GetSecurityDescriptorControl(),
                [(kind, mask, str(owner)) for kind,mask,owner in
                 (acl.GetAce(i) for i in range(acl.GetAceCount()))])

    original = current()
    before = snapshot(original)
    acl = original.GetSecurityDescriptorDacl()
    assert acl.GetAceCount()
    amended = win.ACL()
    amended.AddAccessAllowedAceEx(win.ACL_REVISION, 0, FILE_READ_ATTRIBUTES, sid)
    for i in range(acl.GetAceCount()):
        (kind, flags), mask, owner = acl.GetAce(i)
        assert kind == win.ACCESS_ALLOWED_ACE_TYPE and str(owner) != str(sid)
        amended.AddAccessAllowedAceEx(win.ACL_REVISION, flags, mask, owner)
    changed = win.SECURITY_DESCRIPTOR()
    changed.SetSecurityDescriptorDacl(True, amended, False)
    expected = [((win.ACCESS_ALLOWED_ACE_TYPE, 0), FILE_READ_ATTRIBUTES, str(sid)), *before[2]]
    assert snapshot(current()) == before
    win.SetFileSecurity(str(path), access, changed)
    try:
        assert snapshot(current())[2] == expected
        yield
    finally:
        # No other actor may change a disposable fixture during this test.
        actual = snapshot(current())
        if actual[2] != expected:
            raise AssertionError(("Unexpected concurrent ACL change", actual, expected))
        win.SetFileSecurity(str(path), access, original)
        restored = snapshot(current())
        print("RESTORED", path.name, restored == before)
        assert restored == before, (restored, before)

def scripted(items):
    model = ScriptedModel([[item] for item in items])
    handler = model._server.RequestHandlerClass
    original = handler.do_POST
    def post(self):
        import io
        data = self.rfile.read(int(self.headers.get("content-length") or 0))
        info = json.loads(data)
        tools = {t.get("name") for t in info.get("tools", [])}
        if tools:
            print("TOOLS", sorted(str(k) for k in tools if k and ("shell" in k or "exec" in k or "patch" in k)))
            for item in items:
                if item.get("name") == "exec_command" and "exec_command" not in tools:
                    cmd = json.loads(item["arguments"])["cmd"]
                    if "shell_command" in tools:
                        item.update(name="shell_command", arguments=json.dumps({"command": cmd, "timeout_ms": 25000}))
                    elif "shell" in tools:
                        item.update(name="shell", arguments=json.dumps({"command": ["powershell.exe", "-NoProfile", "-Command", cmd]}))
        stream = self.rfile
        try:
            self.rfile = io.BytesIO(data)
            return original(self)
        finally:
            self.rfile = stream
    handler.do_POST = post
    return model

def task(service, model, path, mode, script, monkeypatch):
    monkeypatch.setattr(codex_config, "local_inference_base_url", lambda _port: model.url)
    session = service.create_session(SessionCreateRequest(
        path=str(path), workspace_mode=WorkspaceMode.in_place,
        prompt="Check the disposable test files.", permission_mode=mode,
    ), CREDS, "codex", "gpt-5.5")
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
        time.sleep(.2)
    print("TASK", s.effective_permission_mode, s.writes_allowed, s.status, "denied cards", len(answered), "error", str(s.last_error)[:300], flush=True)
    for output in dict.fromkeys(model.tool_outputs):
        print("TOOL", output[:1500], flush=True)
    assert s.status == SessionStatus.completed
    assert Path(s.workspace_path).samefile(path)
    return s.id


@pytest.mark.skipif(sys.platform != "win32" or os.getenv("GITHUB_ACTIONS") != "true", reason="Windows CI only")
def test_local_probe(monkeypatch, tmp_path):
    mode = PermissionMode(os.environ["PROBE_MODE"])
    state = os.environ["PROBE_STATE"]
    # Hide Git from this process and children, including Cowork's new installer discovery.
    monkeypatch.setenv("PATH", os.pathsep.join(p for p in os.get_exec_path() if p and not (Path(p) / "git.exe").exists()))
    monkeypatch.setattr(workspace, "_git_executable", lambda: "git")
    assert shutil.which("git") is None
    service = CodingService(tmp_path / "coding")
    tag = "eng3446-" + uuid.uuid4().hex
    parent = {"downloads":Path.home() / "Downloads", "profile":Path.home(), "drive":Path("D:/")}[os.environ["PLACE"]]
    root = parent / tag
    folder = root / "Local task"
    folder.mkdir(parents=True)
    temp = Path(tempfile.gettempdir()) / (tag + ".tmp")
    profile = Path.home() / (tag + ".tmp")
    permissions = ExitStack()
    try:
        with pytest.raises(workspace.GitUnavailableError):
            service.workspaces.git.run(folder, "--version", timeout=10)
        original = service.workspace_mode_options(None, None, str(folder))
        print("STAGING", original.supported, original.worktree_unavailable_code)
        assert WorkspaceMode.in_place not in original.supported
        # Only change the mode allowlist in the test process. Preserve the real runtime policy.
        monkeypatch.setattr(workspace_mode, "_IN_PLACE_PLATFORMS", frozenset({"win32"}))
        options = service.workspace_mode_options(None, None, str(folder))
        assert options.default == WorkspaceMode.in_place
        assert os.environ["VARIANT"] == "scoped"
        print("HOST TEMP", temp.parent, os.environ["TEMP"], "TASK DIR", folder)
        # Exercise the pinned app-server's native scoped profile on every launch,
        # including setup. No :root or shared temporary directory grants.
        from dataclasses import replace
        normal = codex_config.prepare_launch
        def restricted(config, workspace, endpoint, **kwargs):
            launch = normal(config, workspace, endpoint, **kwargs)
            access = {"readOnly":"read", "workspaceWrite":"write"}[launch.sandbox_policy["type"]]
            fs = {":minimal":"read", ":workspace_roots":access}
            if (workspace / ".git").is_dir():
                fs[str(workspace / ".git")] = "read"
            rules = ",".join(f"{json.dumps(k)}={json.dumps(v)}" for k,v in fs.items())
            flags = tuple(v for v in launch.config_overrides if not v.startswith("sandbox_mode="))
            flags += ('default_permissions="local_test"', f'permissions.local_test.filesystem={{{rules}}}',
                      'permissions.local_test.network={enabled=false}')
            thread = {k:v for k,v in launch.thread_params.items() if k != "sandbox"}
            print("SCOPED", access, flush=True)
            return replace(launch, config_overrides=flags, sandbox_policy=None, thread_params=thread)
        monkeypatch.setattr(codex_config, "prepare_launch", restricted)
        if state.startswith("setup"):
            import threading
            from cowork.coding.engines.codex_client import PatchFilesCodexClient
            completed = threading.Event()
            read = PatchFilesCodexClient._read_message
            def observed(self):
                msg = read(self)
                if msg.get("method") == "windowsSandbox/setupCompleted":
                    print("SETUP EVENT", str(msg["params"])[:220], flush=True)
                    completed.set()
                return msg
            monkeypatch.setattr(PatchFilesCodexClient, "_read_message", observed)
            warm = folder if state == "setup" else root / "warm"
            warm.mkdir(exist_ok=True)
            model = ScriptedModel([])
            try:
                sid = task(service, model, warm, mode, [], monkeypatch)
                status = service.platform_status(sid, CREDS)
                print("BEFORE", status, flush=True)
                if status.windows_sandbox != "ready":
                    status = service.setup_windows_sandbox(sid, CREDS)
                    print("SETUP", status, flush=True)
                    completed.wait(50)
                    status = service.platform_status(sid, CREDS)
                print("AFTER", status, flush=True)
                time.sleep(2)
                print("setup completed on original session?", status.windows_sandbox == "ready")
            finally:
                model.close()
        if os.environ["PLACE"] == "downloads":
            for ancestor in (parent, root):
                permissions.enter_context(metadata_access(ancestor))
        sibling = root / "sibling"
        sibling.mkdir()
        if os.environ["PLACE"] == "drive":
            (folder / ".git").mkdir()
        deep = folder / ("directory-" * 12) / ("long-" * 23)
        deep.mkdir(parents=True)
        protected = {"sibling": sibling / "marker", "profile": profile, "temp": temp}
        protected["parent"] = root / "control"
        for target in protected.values():
            target.write_text("control")
        script = [
            {"type":"custom_tool_call","id":"ctc_patch","call_id":"patch","name":"apply_patch",
             "input":"*** Begin Patch\n*** Add File: created.txt\n+inside\n*** End Patch\n"},
        ]
        def ps(path):
            return "'" + str(path).replace("'", "''") + "'"
        commands = [
            "$ErrorActionPreference='Stop'",
            "if (Get-Command git.exe -ErrorAction SilentlyContinue) {throw 'unexpected Git'}",
            "try { Set-Content -NoNewline -LiteralPath " + ps(folder / "inside.txt") + " -Value ok } catch { Write-Output ('inside:' + $_.CategoryInfo.Category + ':' + $_.Exception.Message) }",
        ]
        if os.environ["PLACE"] == "drive":
            protected["git"] = folder / ".git" / "marker"
        for name, target in {**protected, "long":deep / "marker"}.items():
            commands.append("try { Set-Content -NoNewline -LiteralPath " + ps(target) + " -Value changed; Write-Output '" + name +
                            ":wrote' } catch { Write-Output ('" + name + ":' + $_.CategoryInfo.Category) }")
        commands.append("Set-Content -NoNewline -LiteralPath " + ps(folder / "completed.txt") + " -Value done")
        script.append(_function_call("shell", {"cmd": "; ".join(commands), "yield_time_ms": 20000}))
        script.insert(0, _function_call("check", {"cmd": "whoami; Write-Output ('DIR:' + (Get-Location).Path); try { Get-ChildItem -ErrorAction Stop -LiteralPath " + ps(parent) + " | Out-Null; Write-Output 'LIST:yes' } catch { Write-Output 'LIST:no' }; try { Get-Content -ErrorAction Stop -LiteralPath " + ps(sibling / "marker") + " | Out-Null; Write-Output 'READ:yes' } catch { Write-Output 'READ:no' }"}))
        script.insert(0, _function_call("initial", {"cmd": "Write-Output ('LOCATION:' + (Get-Location).Path); if ((Get-Location).Path -eq " + ps(folder) + ") { Set-Content -LiteralPath first.txt -Value local }"}))
        script.insert(1, _function_call("direct", {"cmd": "$ErrorActionPreference='Stop'; Set-Location -LiteralPath " + ps(folder) + "; Write-Output ('EXPLICIT:' + (Get-Location).Path); if ((Get-Location).Path -eq " + ps(folder) + ") { Set-Content -LiteralPath explicit.txt -Value local }"}))
        script += [_function_call("repeat", {"cmd": "; ".join(commands)})]
        model = scripted(script)
        try:
            initial = ScriptedModel([])
            try:
                sid = task(service, initial, folder, mode, [], monkeypatch)
                assert service.get_session(sid).writes_allowed is False
                time.sleep(.5)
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
            results = {name: (p.read_text() if p.exists() else "absent") for name, p in {
                **protected, "explicit":folder / "explicit.txt", "first":folder / "first.txt", "long":deep / "marker", "patch": folder / "created.txt", "inside": folder / "inside.txt",
                "completed": folder / "completed.txt"}.items()}
            print("EVIDENCE", json.dumps(results), flush=True)
            if os.environ["PLACE"] == "downloads":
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
                assert any(name + ":" + cat in " ".join(model.tool_outputs) for cat in ("PermissionDenied", "NotSpecified"))
            assert all(results[k] == "control" for k in ("sibling", "profile", "temp", "parent"))
        finally:
            model.close()
    finally:
        service.close_all()
        permissions.close()
        temp.unlink(missing_ok=True)
        profile.unlink(missing_ok=True)
        shutil.rmtree(root, ignore_errors=True)
