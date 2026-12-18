"""Windows Local is opt-in per folder. Never elevate while enumerating modes."""
from __future__ import annotations

from pathlib import Path
import sys
import threading
from contextlib import contextmanager

from cowork.coding.contracts import PermissionMode

_SETUP = threading.Lock()
_ERROR = "Windows sandbox setup did not complete. Check the Windows prompt and try again."


def on_windows() -> bool:
    return sys.platform == "win32"


def local_home(root: Path) -> Path:
    # Do not reuse the worktree runtime's potentially unrestricted read profile.
    return root / "windows-local"


def profile(writable: bool, workspace: Path | None = None) -> tuple[str, ...]:
    from cowork.coding.engines.codex_config import toml_string

    protected = ""
    if workspace and (workspace / ".git").exists():
        protected = f',{toml_string(str(workspace / ".git"))}="read"'
    access = "write" if writable else "read"
    return (
        'default_permissions="cowork_local"',
        f'permissions.cowork_local.filesystem={{":minimal"="read",":workspace_roots"="{access}"{protected}}}',
        'permissions.cowork_local.network={enabled=false}',
    )


def check_controls(mode: PermissionMode, network: bool, extra) -> None:
    if mode == PermissionMode.full_access or network or extra:
        raise ValueError("Windows Local requires a single folder, sandboxed permissions and network off.")


def ready(client) -> bool:
    from openai_codex.generated.v2_all import WindowsSandboxReadinessResponse
    result = client.request("windowsSandbox/readiness", {}, response_model=WindowsSandboxReadinessResponse)
    return result.status.value == "ready"


@contextmanager
def _client(root: Path):
    from openai_codex.client import CodexConfig
    from cowork.coding.engines.codex_client import PatchFilesCodexClient
    from cowork.coding.engines.codex_config import prepare_home

    home = prepare_home(cowork_root=local_home(root))
    (home / "config.toml").touch(exist_ok=True)
    cwd = home.parent / "setup"
    cwd.mkdir(exist_ok=True)
    # Never load a project's config, start a thread or send a model credential for setup.
    with PatchFilesCodexClient(config=CodexConfig(
        cwd=str(cwd), env={"CODEX_HOME": str(home), "CODEX_API_KEY": "", "CODEX_ACCESS_TOKEN": ""},
        config_overrides=profile(False) + ("analytics.enabled=false", "feedback.enabled=false"),
    )) as client:
        timer = threading.Timer(100, client.close)
        timer.daemon = True
        timer.start()
        try:
            client.initialize()
            yield client, cwd
        finally:
            timer.cancel()


def _setup(root: Path) -> None:
    from openai_codex.generated.v2_all import WindowsSandboxSetupStartResponse
    from cowork.coding.engines.codex_events import payload_dict

    with _client(root) as (client, cwd):
        if ready(client):
            return
        response = client.request(
            "windowsSandbox/setupStart", {"mode": "elevated", "cwd": str(cwd)},
            response_model=WindowsSandboxSetupStartResponse,
        )
        if not response.started:
            raise RuntimeError(_ERROR)
        while True:
            event = client.next_notification()
            if event.method == "windowsSandbox/setupCompleted":
                if payload_dict(event.payload).get("success") is not True:
                    raise RuntimeError(_ERROR)
                break
    # The setup process continues to report its startup configuration.
    with _client(root) as (client, _):
        if not ready(client):
            raise RuntimeError(_ERROR)


def folder_key(folder: Path, root: Path) -> tuple[Path, int, int]:
    if folder.drive.startswith("\\\\") or any(p.is_junction() or p.is_symlink() for p in (folder, *folder.parents)):
        raise ValueError("Choose a local folder without redirects.")
    folder = folder.resolve(strict=True)
    if not folder.is_dir() or folder == folder.parent or folder == Path.home():
        raise ValueError("Choose a dedicated local project folder.")
    if folder.is_relative_to(root.resolve()) or root.resolve().is_relative_to(folder):
        raise ValueError("Choose a folder outside Cowork's storage.")
    if folder.is_relative_to(Path.home()):
        first = folder.relative_to(Path.home()).parts[0]
        if first.startswith(".") or first.lower() == "appdata":
            raise ValueError("Choose a project folder outside private application data.")
    info = folder.stat()
    return folder, info.st_dev, info.st_ino


class WindowsLocal:
    def __init__(self, root: Path):
        self.root = root
        self.enabled: set[tuple[Path, int, int]] = set()

    def configured(self, folder: Path) -> bool:
        return folder_key(folder, self.root) in self.enabled

    def enable(self, folder: Path) -> None:
        if sys.platform != "win32":
            raise ValueError("Windows Local requires the Windows desktop app.")
        key = folder_key(folder, self.root)
        if not _SETUP.acquire(blocking=False):
            raise RuntimeError("Windows sandbox setup is already running.")
        try:
            self.enabled.discard(key)
            _setup(self.root)
            if key != folder_key(folder, self.root):
                raise ValueError("The selected folder changed during setup.")
            self.enabled.add(key)
        except Exception as exc:
            raise RuntimeError(_ERROR) from exc
        finally:
            _SETUP.release()
