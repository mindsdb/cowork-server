"""Windows Local is opt-in per folder. Never elevate while enumerating modes."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import sys
import threading
from contextlib import contextmanager

from cowork.coding.contracts import PermissionMode

log = logging.getLogger(__name__)
_SETUP = threading.Lock()
# Covers the UAC prompt as well as setup, so leave room for a slow approval.
_SETUP_SECONDS = 300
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


def _readiness(client) -> str:
    from openai_codex.generated.v2_all import WindowsSandboxReadinessResponse
    result = client.request("windowsSandbox/readiness", {}, response_model=WindowsSandboxReadinessResponse)
    return result.status.value


def ready(client) -> bool:
    return _readiness(client) == "ready"


@contextmanager
def _client(root: Path, *, timeout: int = _SETUP_SECONDS):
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
        timer = threading.Timer(timeout, client.close)
        timer.daemon = True
        timer.start()
        try:
            client.initialize()
            yield client, cwd
        finally:
            timer.cancel()


def _setup(root: Path) -> None:
    from openai_codex.generated.v2_all import WindowsSandboxSetupStartResponse
    from cowork.coding import windows_setup
    from cowork.coding.engines.codex_config import persistent_home
    from cowork.coding.engines.codex_events import payload_dict

    with windows_setup.recorded(persistent_home(local_home(root)), persistent_home(root)), _client(root) as (client, cwd):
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


FolderKey = tuple[Path, int, int]


def folder_key(folder: Path, root: Path) -> FolderKey:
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
    """Folders the user set up. Persisted so consent outlives an app restart;
    the folder identity in each key makes a replaced folder ask again."""

    def __init__(self, root: Path):
        self.root = root
        self._path = local_home(root) / "folders.json"
        self.enabled: set[tuple[Path, int, int]] = self._load()

    def _load(self) -> set[tuple[Path, int, int]]:
        try:
            items = json.loads(self._path.read_text(encoding="utf8"))
            return {(Path(path), int(dev), int(ino)) for path, dev, ino in items}
        except FileNotFoundError:
            return set()
        except (OSError, ValueError, TypeError):
            log.warning("Ignoring unreadable Windows Local folder list")
            return set()

    def _save(self, enabled: set[FolderKey]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        items = sorted([str(path), dev, ino] for path, dev, ino in enabled)
        tmp.write_text(json.dumps(items), encoding="utf8")
        os.replace(tmp, self._path)

    def consented_key(self, folder: Path) -> FolderKey | None:
        key = folder_key(folder, self.root)
        return key if key in self.enabled else None

    def has_consent(self, folder: Path) -> bool:
        return self.consented_key(folder) is not None

    def status(self) -> str:
        """Query the isolated home without setup, elevation or opening a task."""
        if not on_windows():
            return "notConfigured"
        try:
            with _client(self.root, timeout=15) as (client, _):
                return _readiness(client)
        except Exception:
            log.warning("Could not verify Windows Local sandbox readiness", exc_info=True)
            return "unknown"

    def configured_key(self, folder: Path) -> FolderKey | None:
        key = self.consented_key(folder)
        if key is None or self.status() != "ready":
            return None
        # The readiness probe can take seconds. Keep the original identity.
        return key if self.consented_key(folder) == key else None

    def configured(self, folder: Path) -> bool:
        return self.configured_key(folder) is not None

    def enable(self, folder: Path, *, expected_identity: tuple[int, int] | None = None) -> None:
        if sys.platform != "win32":
            raise ValueError("Windows Local requires the Windows desktop app.")
        key = folder_key(folder, self.root)
        if expected_identity is not None and key[1:] != expected_identity:
            raise ValueError("The Windows Local folder has changed.")
        if not _SETUP.acquire(blocking=False):
            raise RuntimeError("Windows sandbox setup is already running.")
        try:
            self.enabled.discard(key)
            try:
                _setup(self.root)
            except Exception as exc:
                raise RuntimeError(_ERROR) from exc
            if key != folder_key(folder, self.root):
                raise ValueError("The selected folder changed during setup. Choose it again.")
            enabled = self.enabled | {key}
            try:
                self._save(enabled)
            except OSError as exc:
                raise RuntimeError("Could not save Windows Local folder consent. Try setup again.") from exc
            self.enabled = enabled
        finally:
            _SETUP.release()
