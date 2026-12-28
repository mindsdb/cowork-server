"""Run project checks and commit hooks under the task's sandbox.

Checks and hooks run code the agent may have written, so they get the same
effective write permission as the agent. Writable tasks get space for build
outputs and tool caches. Outbound traffic follows the task's network setting.
Only selected platform settings and explicit project variables are inherited.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from cowork.coding import windows_setup
from cowork.coding.contracts import PermissionMode
from cowork.coding.engines.codex_config import toml_string
from cowork.coding.workspace import WorkspaceError, _org_mode

logger = logging.getLogger(__name__)

# A new server variable stays private unless it is deliberately listed here.
# These names cover process launch, paths, locale and Git author identity on
# our supported platforms. Project-specific tools get overrides separately.
_PLATFORM_ENVIRONMENT = {
    "PATH", "PATHEXT", "HOME", "USER", "LOGNAME", "USERNAME", "SHELL", "TMP", "TEMP", "TMPDIR",
    "SYSTEMROOT", "WINDIR", "COMSPEC", "USERPROFILE", "HOMEDRIVE", "HOMEPATH",
    "XDG_CONFIG_HOME", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES", "PROGRAMFILES(X86)",
    "LANG", "LANGUAGE", "LC_ALL", "LC_CTYPE", "LC_MESSAGES", "LC_TIME", "TZ",
    "EMAIL", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM", "GIT_AUTHOR_NAME", "GIT_AUTHOR_EMAIL", "GIT_COMMITTER_NAME", "GIT_COMMITTER_EMAIL",
    # Toolchain homes that test runners resolve from the environment.
    "JAVA_HOME", "GOPATH", "GOROOT", "CARGO_HOME", "RUSTUP_HOME", "NVM_DIR", "PYENV_ROOT",
    "VIRTUAL_ENV", "CONDA_PREFIX", "ANDROID_HOME", "ANDROID_SDK_ROOT",
    # Corporate networks: a CA bundle is a machine setting, not a secret.
    # Proxy URLs pass only without credentials, see _PROXY_VARIABLES.
    "NO_PROXY",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS", "CURL_CA_BUNDLE",
    # The packaged desktop drops inherited CA paths. Pass its system-store
    # choices to checks and hooks, including the options older uv versions use.
    "UV_TLS_CA_STORE", "UV_SYSTEM_CERTS", "UV_NATIVE_TLS", "NODE_USE_SYSTEM_CA",
}
_PROXY_VARIABLES = {"HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"}
# The Windows offline sandbox derives its firewall exceptions from these
# variables, including values explicitly supplied by a project.
_WINDOWS_OFFLINE_EXCEPTIONS = _PROXY_VARIABLES | {
    "WS_PROXY", "WSS_PROXY", "CODEX_WINDOWS_SANDBOX_PROXY_PORTS", "CODEX_NETWORK_ALLOW_LOCAL_BINDING",
}
# Tools that otherwise write caches under the home folder, which the sandbox
# keeps read-only. A per-project cache keeps them working without letting a
# check poison a cache the person's own builds use.
_CACHE_VARIABLES = {
    "XDG_CACHE_HOME": "xdg",
    "UV_CACHE_DIR": "uv",
    "PIP_CACHE_DIR": "pip",
    "npm_config_cache": "npm",
    "YARN_CACHE_FOLDER": "yarn",
    "GOCACHE": "go-build",
    "PRE_COMMIT_HOME": "pre-commit",
}
SUPPORTED_COMMIT_HOOKS = ("pre-commit", "commit-msg")
HOOK_TIMEOUT_SECONDS = 600


@dataclass(frozen=True)
class CheckPolicy:
    """The task's boundary, as it applies to checks and commit hooks."""

    sandboxed: bool
    network_access: bool
    read_only: bool = False
    cache_root: Path | None = None
    sandbox_home: Path | None = None

    @classmethod
    def for_task(
        cls,
        permission_mode: PermissionMode,
        network_access: bool,
        *,
        cache_root: Path | None = None,
        sandbox_home: Path | None = None,
    ) -> CheckPolicy:
        # Full access already lets the agent run anything outside the sandbox,
        # so its checks gain nothing from one.
        return cls(
            sandboxed=permission_mode != PermissionMode.full_access,
            network_access=network_access,
            read_only=permission_mode == PermissionMode.read_only,
            cache_root=cache_root,
            sandbox_home=sandbox_home,
        )


def check_environment(
    base: Mapping[str, str],
    *,
    variables: Mapping[str, str] | None = None,
    ports: Mapping[str, int] | None = None,
    cache_root: Path | None = None,
) -> dict[str, str]:
    """Platform settings plus the variables explicitly assigned to the task."""
    environment = {
        name: value
        for name, value in base.items()
        if name.upper() in _PLATFORM_ENVIRONMENT
        or (name.upper() in _PROXY_VARIABLES and not _has_credentials(value))
    }
    if cache_root is not None:
        for name, folder in _CACHE_VARIABLES.items():
            path = cache_root / folder
            path.mkdir(parents=True, exist_ok=True)
            environment[name] = str(path)
    # The project's own variables are an explicit choice, so they win.
    environment.update(variables or {})
    environment.update({name: str(value) for name, value in (ports or {}).items()})
    return environment


# Files that make Git run a program or read its settings from somewhere else.
# A hook must not leave one behind for the next host-side Git command.
_GIT_CONTROL_FILES = ("config", "config.worktree", "commondir", "gitdir", "hooks", "modules")
_STASH_ENTRIES = ("stash", "stash.lock")
_GRANTS_FOLDERS_FOR_NEW_FILES = sys.platform.startswith("linux")
# Windows sets access on paths that exist, so a grant on a missing file
# does nothing there either.
_GRANTS_MISSING_FILES = sys.platform == "darwin"


def _has_credentials(url: str) -> bool:
    """Whether a proxy URL carries a user name or password."""
    candidate = url if "://" in url else f"http://{url}"
    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return True
    return "@" in parsed.netloc


def filter_storage(common: Path) -> list[Path]:
    """Where an installed content filter keeps its own copies of files.

    Git LFS stores every file it cleans under ``lfs``, even when Git is only
    comparing, so staging, status and diff all fail without write access to
    it. The folder holds content-addressed data and nothing Git executes.
    """
    # A link here would turn the grant into write access wherever it points.
    return [path for path in (common / "lfs",) if path.is_dir() and path.resolve() == path]


@dataclass(frozen=True)
class GitDirectories:
    """Where a repository keeps what a hook may change and what it must not."""

    common: Path
    private: Path

    def grants(self) -> dict[Path, str]:
        # A linked worktree shares its object database and refs with other
        # checkouts, so a hook may write only staging data and the stash.
        # The object database stays read-only: a hook could otherwise delete
        # history every checkout depends on. New objects go to a store of
        # the commit's own, which Cowork copies in afterwards. Only existing
        # paths are listed: on Linux the sandbox creates a stand-in for a
        # missing path, which Git then misreads.
        grants = {self.common: "read", self.private: "write", self.common / "objects": "read"}
        protected = [self.common / "objects" / "info"]
        protected += [self.private / name for name in (*_GIT_CONTROL_FILES, "worktrees", "info", "refs", "logs/refs", "packed-refs", "HEAD")]
        # Only existing paths are listed on Linux, where the sandbox would
        # create a stand-in for a missing one. Elsewhere a missing control file
        # is listed too, so a sandboxed step cannot create it at all.
        grants.update({
            path: "read"
            for path in protected
            if path.exists() or (not _GRANTS_FOLDERS_FOR_NEW_FILES and path.name in _GIT_CONTROL_FILES)
        })
        # Stash-backed formatters such as lint-staged keep their backup in
        # refs/stash. Git writes a ref by renaming a lock file into place.
        # macOS can grant exactly those files. Linux and Windows cannot grant
        # a file that does not exist yet, so there the refs folder itself is
        # writable while everything already in it, such as branches, tags and
        # notes, stays read-only.
        for refs in self._ref_folders():
            if not _GRANTS_MISSING_FILES:
                grants[refs] = "write"
                grants.update({entry: "read" for entry in refs.iterdir() if entry.name not in _STASH_ENTRIES})
            else:
                grants.update({refs / name: "write" for name in _STASH_ENTRIES})
        grants.update({path: "write" for path in filter_storage(self.common)})
        return grants

    def snapshot(self) -> tuple[set[Path], set[Path]]:
        """Control files and top-level refs entries, to compare after a step."""
        files = {
            path
            for path in (self.private / name for name in _GIT_CONTROL_FILES)
            if path.exists() or path.is_symlink()
        }
        refs = {entry for folder in self._ref_folders() for entry in folder.iterdir() if entry.name not in _STASH_ENTRIES}
        return files, refs

    def left_behind(self, before: tuple[set[Path], set[Path]]) -> tuple[set[Path], set[Path]]:
        """New control files in the task's Git directory, and new refs entries."""
        files, refs = self.snapshot()
        return files - before[0], refs - before[1]

    def _ref_folders(self) -> list[Path]:
        return [path for path in (self.common / "refs", self.common / "logs" / "refs") if path.is_dir()]


def is_runner_directory_error(result: subprocess.CompletedProcess[str]) -> bool:
    # Codex reports startup failures via stderr and exit 1. Git can also exit
    # 1, so require the Windows launch API and ERROR_DIRECTORY on the same line.
    return (
        result.returncode == 1
        and not result.stdout
        and re.search(r"\bCreateProcessWithLogonW\b[^\d\r\n]*\b267\b", result.stderr or "") is not None
    )


_grant_check_warned = False


def _grant_unknown(reason: object) -> None:
    # Without the check the retry never runs, so a failing lookup must not be silent.
    global _grant_check_warned
    if not _grant_check_warned:
        _grant_check_warned = True
        logger.warning("Cannot check the Windows sandbox folder grant; Git reads will not retry: %s", reason)
    return None


def _has_sandbox_read_grant(cwd: Path) -> bool | None:
    """Look for the read/execute grant added by Codex's background setup helper."""
    try:
        import ntsecuritycon
        import win32security
    except ImportError as exc:
        return _grant_unknown(exc)
    try:
        group, _, _ = win32security.LookupAccountName(None, "CodexSandboxUsers")
        descriptor = win32security.GetFileSecurity(str(cwd), win32security.DACL_SECURITY_INFORMATION)
        acl = descriptor.GetSecurityDescriptorDacl()
        if acl is None:
            return _grant_unknown("the folder has no access list")
        required = ntsecuritycon.FILE_GENERIC_READ | ntsecuritycon.FILE_GENERIC_EXECUTE
        for index in range(acl.GetAceCount()):
            ace = acl.GetAce(index)
            kind, flags = ace[0]
            if kind != win32security.ACCESS_ALLOWED_ACE_TYPE or flags & win32security.INHERIT_ONLY_ACE:
                continue
            if ace[2] == group and ace[1] & required == required:
                return True
        return False
    except win32security.error as exc:
        # First setup can create the local group during the initial launch.
        if exc.winerror == 1332:  # ERROR_NONE_MAPPED
            return False
        return _grant_unknown(exc)
    except OSError as exc:
        return _grant_unknown(exc)


def run_windows_read(
    cwd: Path, timeout: float, run: Callable[[float], subprocess.CompletedProcess[str]],
) -> subprocess.CompletedProcess[str]:
    """Retry a failed Windows runner launch once the sandbox group has its grant."""
    deadline = time.monotonic() + timeout
    # The grant may land between the failed launch and our first poll.
    before = _has_sandbox_read_grant(cwd)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise subprocess.TimeoutExpired("git", timeout)
    result = run(remaining)
    if before is not False or not is_runner_directory_error(result):
        return result

    # Codex grants read access in the background. The runner still
    # checks effective access, including any restrictions on the account.
    wait_until = min(deadline, time.monotonic() + 30)
    while time.monotonic() < wait_until:
        granted = _has_sandbox_read_grant(cwd)
        if granted is None:
            break
        if granted:
            remaining = deadline - time.monotonic()
            return run(remaining) if remaining > 0 else result
        time.sleep(max(0, min(0.2, wait_until - time.monotonic())))
    return result


def sandbox_codex() -> Path:
    try:
        from codex_cli_bin import bundled_codex_path

        return Path(bundled_codex_path())
    except (ImportError, FileNotFoundError) as exc:
        raise WorkspaceError("The sandbox for project checks is not available on this computer") from exc


def sandboxed_argv(
    argv: Sequence[str],
    policy: CheckPolicy,
    writable: Sequence[Path],
    *,
    git: GitDirectories | None = None,
    read_only: Sequence[Path] = (),
    storage: Sequence[Path] = (),
    codex: Path | None = None,
    for_setup: bool = False,
) -> list[str]:
    """Wrap a command so it runs inside the task's sandbox.

    ``read_only`` names paths inside a writable root that stay read-only, such
    as a repository's Git directory, which Codex protects only by default.
    ``storage`` names filter storage that stays writable even for a read.
    ``for_setup`` lets the command show Windows' administrator prompt.
    """
    if not policy.sandboxed:
        return list(argv)
    if policy.sandbox_home is not None and not for_setup:
        windows_setup.require(policy.sandbox_home)
    temp = Path(tempfile.gettempdir()).resolve()
    filesystem: dict[str, str] = {":root": "read"}
    roots: list[Path] = []
    if not policy.read_only:
        roots = [Path(path).resolve() for path in writable]
        if policy.cache_root is not None:
            roots.append(policy.cache_root.resolve())
        filesystem.update({":slash_tmp": "write", str(temp): "write"})
        filesystem.update({str(root): "write" for root in roots})
        filesystem.update({str(Path(path).resolve()): "read" for path in read_only})
        if git is not None:
            for path, access in git.grants().items():
                if path.resolve() != path:
                    raise WorkspaceError("Cannot grant commit access through symbolic links in Git metadata")
                filesystem[str(path)] = access
    filesystem.update({str(Path(path).resolve()): "write" for path in storage})
    network = "enabled=true"
    if not policy.read_only and sys.platform != "win32":
        sockets = ", ".join(f'{toml_string(str(path))}="allow"' for path in (*roots, temp))
        network += f", allow_local_binding=true, unix_sockets={{{sockets}}}"
    windows_offline = sys.platform == "win32" and not policy.network_access
    if windows_offline:
        # Codex's Windows CLI launches before the managed proxy is started, so
        # network-off runs under its offline identity instead. The pinned
        # version still lets that identity reach services on this computer,
        # so a check can connect to localhost here, as a writable check can
        # on macOS and Linux.
        network = "enabled=false"
    elif not policy.network_access:
        # Outbound traffic goes only through Codex's proxy, which allows no
        # domain; direct connections are refused by the sandbox itself.
        network += ", domains={}"
    files = ", ".join(f"{toml_string(path)}={toml_string(access)}" for path, access in filesystem.items())
    command = [
        str(codex or sandbox_codex()),
        "sandbox",
        "-c", 'default_permissions="checks"',
        "-c", f"permissions.checks.filesystem={{{files}}}",
        "-c", f"permissions.checks.network={{{network}}}",
    ]
    if sys.platform == "win32":
        command += ["-c", 'windows.sandbox="elevated"']
    elif not policy.network_access:
        command += ["-c", "features.network_proxy=true"]
    return [*command, "--", *_git_by_full_path(argv)]


def _git_by_full_path(argv: Sequence[str]) -> list[str]:
    # On Windows the sandbox starts the command as another account, which
    # does not search this process's PATH. A per-user Git install, the only
    # kind a standard user can make, is then never found by name.
    if sys.platform != "win32" or list(argv[:1]) != ["git"]:
        return list(argv)
    executable = shutil.which("git.exe")
    if not executable or not os.path.isabs(executable):
        return list(argv)
    return [executable, *argv[1:]]


def sandbox_environment(environment: Mapping[str, str], policy: CheckPolicy) -> dict[str, str]:
    """Keep the person's own Codex settings out of the sandbox launcher."""
    result = dict(environment)
    if sys.platform == "win32" and policy.sandboxed and not policy.network_access:
        result = {name: value for name, value in result.items() if name.upper() not in _WINDOWS_OFFLINE_EXCEPTIONS}
    if policy.sandboxed and policy.sandbox_home is not None:
        policy.sandbox_home.mkdir(parents=True, exist_ok=True)
        result["CODEX_HOME"] = str(policy.sandbox_home)
        if sys.platform == "win32":
            mirror = _mirror_git_settings(environment, policy.sandbox_home.parent / "sandbox-git-config")
            if mirror is not None:
                result["XDG_CONFIG_HOME"] = str(mirror)
    return result


# Git's settings under the XDG folder: config, the global ignore rules and the
# global attributes.
_XDG_GIT_FILES = ("config", "ignore", "attributes")


def _mirror_git_settings(environment: Mapping[str, str], mirror: Path) -> Path | None:
    """Copy Git's XDG settings to where the Windows sandbox can read them.

    Codex's Windows sandbox never grants its accounts ``~/.config``. Git there
    would skip the global ignore rules and commit files the person ignores.
    """
    source = Path(environment.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "git"
    target = mirror / "git"
    present = False
    for name in _XDG_GIT_FILES:
        try:
            content = (source / name).read_bytes()
        except FileNotFoundError:
            (target / name).unlink(missing_ok=True)
            continue
        # Git silently skips a missing include. Relocating the config changes
        # where relative paths resolve, including conditional includes.
        if name == "config" and re.search(
            rb"^(?:\xef\xbb\xbf)?[ \t]*\[[ \t]*include(?:if)?(?=[\s.\]])", content, re.IGNORECASE | re.MULTILINE,
        ):
            raise WorkspaceError(
                f"Cannot safely copy {source / name} for sandboxed Git. "
                "Check the file and move included settings into it before trying again."
            )
        target.mkdir(parents=True, exist_ok=True)
        # Steps run concurrently, so each copy replaces the file in one move.
        staged = target / f".{name}.{os.getpid()}.{threading.get_ident()}"
        staged.write_bytes(content)
        os.replace(staged, target / name)
        present = True
    return mirror if present else None


_UNREAD_SETTINGS = re.compile(r"^warning: unable to access '([^']+)': Permission denied", re.MULTILINE)


def unread_git_settings(stderr: str | None) -> WorkspaceError | None:
    """Git in the sandbox could not read a settings, ignore or attributes file.

    Git only warns and carries on without it, so a commit would include files
    the person ignores. Cowork stops instead.
    """
    if not stderr:
        return None
    match = _UNREAD_SETTINGS.search(stderr)
    if match is None:
        return None
    return WorkspaceError(
        f"Git in the sandbox could not read {match.group(1)}, so Cowork stopped rather than "
        "ignore those settings. Move the file out of that folder, such as into your user folder, and try again."
    )


def git_metadata(root: Path) -> list[Path]:
    """A folder's Git directories, which a check must not change."""
    if _org_mode():
        raise WorkspaceError("Local Code Project commands are not available on this deployment")
    paths = [root / ".git"]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--absolute-git-dir", "--git-common-dir"],
            cwd=str(root), capture_output=True, text=True, check=False,
        )
    except FileNotFoundError:
        if any(os.path.lexists(folder / ".git") for folder in (root, *root.parents)):
            raise WorkspaceError("Git is required to protect this repository during validation") from None
        return paths
    if result.returncode == 0:
        paths.extend((root / line).resolve() for line in result.stdout.splitlines() if line.strip())
    return paths


def git_directories(git_run, root: Path) -> GitDirectories:
    common = git_run(root, "rev-parse", "--git-common-dir").stdout.strip()
    private = git_run(root, "rev-parse", "--absolute-git-dir").stdout.strip()
    return GitDirectories(common=(root / common).resolve(), private=Path(private).resolve())


def hook_path(git_run, root: Path, name: str) -> Path | None:
    """The hook Git itself would run, honouring ``core.hooksPath``."""
    raw = git_run(root, "rev-parse", "--git-path", f"hooks/{name}").stdout.strip()
    path = Path(raw) if Path(raw).is_absolute() else root / raw
    if not path.is_file():
        return None
    if sys.platform != "win32" and not os.access(path, os.X_OK):
        # Git skips a hook it cannot execute, with only a hint.
        return None
    return path


def hook_argv(path: Path, *args: str) -> list[str]:
    if sys.platform != "win32":
        return [str(path), *args]
    # Let Git for Windows handle shebangs and its bundled interpreters.
    # Other Git steps inherit a disabled hooksPath. Override it only for
    # this explicit invocation of the already selected hook in the sandbox.
    return ["git", "-c", f"core.hooksPath={path.parent}", "hook", "run", path.name, "--", *args]


# Folders in the user's profile that Codex's Windows sandbox setup never lets
# its accounts read (USERPROFILE_ROOT_EXCLUSIONS in windows-sandbox-rs).
_SANDBOX_EXCLUDED_PROFILE_FOLDERS = frozenset({
    ".ssh", ".tsh", ".brev", ".gnupg", ".aws", ".azure", ".kube", ".docker", ".config", ".npm", ".pki", ".terraform.d",
})


def sandbox_excluded_folder(path: Path | str) -> Path | None:
    """The profile folder that keeps ``path`` out of the Windows sandbox, if any.

    Waiting or retrying never helps there, so callers say so up front instead
    of reporting the sandbox's launch error.
    """
    if sys.platform != "win32":
        return None
    profile = os.path.abspath(os.environ.get("USERPROFILE") or Path.home())
    folder = os.path.abspath(path)
    try:
        # normcase: Windows compares paths without regard to case.
        if os.path.commonpath([os.path.normcase(folder), os.path.normcase(profile)]) != os.path.normcase(profile):
            return None
    except ValueError:  # another drive
        return None
    parts = Path(os.path.relpath(folder, profile)).parts
    if not parts or parts[0].casefold() not in _SANDBOX_EXCLUDED_PROFILE_FOLDERS:
        return None
    return Path(profile) / parts[0]


def excluded_folder_message(folder: Path) -> str:
    return (
        f"Windows keeps the sandbox out of {folder}, so Code tasks can't work in a project there. "
        "Move the project to another folder, such as Documents, and choose it again."
    )


def refuse_excluded_folder(*paths: Path | str | None) -> None:
    for path in paths:
        folder = sandbox_excluded_folder(path) if path else None
        if folder is not None:
            raise WorkspaceError(excluded_folder_message(folder))


def run_sandboxed(
    argv: Sequence[str],
    *,
    cwd: Path,
    policy: CheckPolicy,
    environment: Mapping[str, str],
    writable: Sequence[Path],
    git: GitDirectories | None = None,
    read_only: Sequence[Path] = (),
    storage: Sequence[Path] = (),
    timeout: float = HOOK_TIMEOUT_SECONDS,
    for_setup: bool = False,
) -> subprocess.CompletedProcess[str]:
    if _org_mode():
        raise WorkspaceError("Local Code Project commands are not available on this deployment")
    if policy.sandboxed:
        refuse_excluded_folder(cwd, git.common if git is not None else None)
    result = subprocess.run(
        sandboxed_argv(argv, policy, writable, git=git, read_only=read_only, storage=storage, for_setup=for_setup),
        cwd=str(cwd),
        env=sandbox_environment(environment, policy),
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
        shell=False,
        timeout=timeout,
    )
    if policy.sandboxed:
        windows_setup.note_output(policy.sandbox_home, result.stderr)
    return result
