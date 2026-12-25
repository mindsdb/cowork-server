from __future__ import annotations

import os
import re
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from cowork.coding.contracts import PermissionMode, TerminalShellPreference, effective_permission_mode
from cowork.coding.engines.base import TASK_MODEL_HEADER, EngineInputReference, EngineSessionConfig
from cowork.coding.private_state import deny_other_children, private_filesystem, private_roots
from cowork.coding.site_gateway import behind_proxy
from cowork.coding.shells import resolve_shell, shell_environment
from cowork.coding.skill_models import SKILL_LIBRARY_FOLDER, SNAPSHOTS_FOLDER
from cowork.common.launch_environment import launch_value
from cowork.common.private_stores import private_stores
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.engine_branch_use import grant_factory_branch_writes
from cowork.factory.contract import COWORK_TOOL_TIMEOUT_SECONDS

#: The variable the Codex app-server reads its inference credential from
#: (``model_providers.mindshub.env_key``). On the desktop it holds the
#: session's own ``inference`` capability token (cowork.capability_tokens),
#: which the loopback inference proxy accepts; a remote runtime gives it the
#: lease's scoped token.
INFERENCE_KEY_ENV = "MINDSHUB_CODEX_API_KEY"

#: What the integration MCP server needs to find the server's stores. Codex
#: starts an MCP server with a bare environment (HOME, PATH and a few locale
#: variables) plus the server's ``env`` table, so each one it needs is passed
#: there. Paths only: the app-server's arguments are visible to every local
#: process.
INTEGRATION_MCP_ENVIRONMENT = ("COWORK_HOME", "COWORK_VAULT_DIR", "CONNECTOR_VAULT_DIR", "COWORK_MANAGED_DIR")

# Codex compacts at 90% of the context window the model catalog gives each
# served model, so those need no limit from us. This one applies only when the
# catalog didn't load and Codex runs on its bundled fallback metadata, whose
# window can overstate a MindsHub model's. It has to sit well above the
# instructions and tool schemas every request carries (about 35k tokens with
# Linear and GitHub attached), or Codex compacts after every tool call.
FALLBACK_AUTO_COMPACT_TOKEN_LIMIT = 100_000
AUTO_COMPACT_TOKEN_LIMIT_ENV = "MINDSHUB_CODE_AUTO_COMPACT_TOKEN_LIMIT"


@dataclass(frozen=True)
class CodexLaunchConfig:
    """Fully resolved Codex policy at the engine-adapter boundary."""

    approval_policy: str
    approvals_reviewer: str
    # None when a permissions profile in ``config_overrides`` carries the
    # sandbox. Codex drops the profile for any thread or turn that names a
    # sandbox policy of its own, so none may be sent with it.
    sandbox_policy: dict[str, Any] | None
    config_overrides: tuple[str, ...]
    thread_params: dict[str, Any]


def persistent_home(cowork_root: Path, *, factory: bool = False) -> Path:
    """Keep Codex thread state with Cowork so task IDs survive app restarts."""
    return cowork_root / ("factory-codex-home" if factory else "codex-home")


def prepare_home(*, cowork_root: Path, factory: bool = False) -> Path:
    """Create the persistent Codex home with mode 0700, and return it.

    Codex keeps thread rollouts there, and its shell snapshot, which records
    the session's inference token (``INFERENCE_KEY_ENV``). The mode keeps
    other OS accounts out, not an agent running as this user, which can read
    every session's snapshot. The mode is set at every start, so a home an
    earlier start created with the default mode is closed too.
    """
    home = persistent_home(cowork_root, factory=factory)
    shared_home = persistent_home(cowork_root)
    for directory in {home, shared_home}:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        directory.chmod(0o700)
    if factory:
        # Codex can find older rollouts by filename when they have no SQLite
        # record. Share only history, never configuration, trust or plugins.
        for name in ("sessions", "archived_sessions"):
            history = shared_home.resolve() / name
            history.mkdir(mode=0o700, exist_ok=True)
            link_history(link=home / name, history=history)
    return home


def link_history(*, link: Path, history: Path) -> None:
    """Link ``link`` to the shared ``history`` folder, so a Codex home finds the rollouts kept there.

    A directory symlink, or a junction on a standard Windows account, which
    can't create a symlink without Developer Mode (winerror 1314). A link
    already there is kept when it points at ``history``. Raises RuntimeError
    when anything else holds the name, and the OSError of any other refusal.
    """
    try:
        link.symlink_to(history, target_is_directory=True)
    except OSError as error:
        if sys.platform == "win32" and getattr(error, "winerror", None) == 1314:
            import _winapi

            try:
                _winapi.CreateJunction(str(history), str(link))
            except FileExistsError:
                pass
        elif not isinstance(error, FileExistsError):
            raise
        if not (link.is_symlink() or link.is_junction()) or link.resolve() != history:
            raise RuntimeError("A Codex home has a conflicting history directory.") from None


def user_skills_root() -> Path:
    """Locate skills installed for the user's regular Codex environment."""
    codex_home = os.environ.get("CODEX_HOME")
    return (Path(codex_home).expanduser() if codex_home else Path.home() / ".codex") / "skills"


def legacy_code_skills_root() -> Path:
    """Desktop Code's store for sessions created before skill snapshots."""
    return Path(get_app_settings().skill.root_dir).expanduser().parent / "code-skills"


def client_environment(
    codex_home: Path,
    project_environment: tuple[tuple[str, str], ...] = (),
    *,
    inference_api_key: str,
) -> dict[str, str]:
    """Build the app-server's added env without placing the user's MindsHub
    key in it: ``inference_api_key`` is the session's own credential for the
    inference proxy, never the user's key."""
    if not inference_api_key:
        raise RuntimeError("A Codex session needs its own inference credential.")
    environment = dict(project_environment)
    # Runtime-owned values win over project configuration. Otherwise a project
    # could accidentally point Codex at a different home or break the private
    # loopback credential used by the inference proxy.
    environment.update({
        "CODEX_HOME": str(codex_home),
        INFERENCE_KEY_ENV: inference_api_key,
        # Blank (Codex reads empty as unset): an inherited Codex login would turn on its analytics.
        "CODEX_API_KEY": "",
        "CODEX_ACCESS_TOKEN": "",
    })
    return environment


def turn_input(
    prompt: str,
    attachments: tuple[EngineInputReference, ...],
) -> list[dict[str, str]]:
    # Codex's ``mention`` input names an app, connector or skill, and a file
    # path sent that way never reaches the model. Files and folders are listed
    # as text instead, so the agent can read them from their paths.
    items: list[dict[str, str]] = [{"type": "text", "text": prompt}]
    references = [item for item in attachments if item.kind != "local_image"]
    if references:
        items.append({"type": "text", "text": _references_text(references)})
    items.extend({"type": "localImage", "path": item.path} for item in attachments if item.kind == "local_image")
    return items


def _references_text(references: list[EngineInputReference]) -> str:
    lines = ["Attached files and folders. Read them from these paths:"]
    for item in references:
        span = f", lines {item.line_start}-{item.line_end}" if item.line_start and item.line_end else ""
        lines.append(f"- {item.name}{span}: {item.path}")
    return "\n".join(lines)


def approval_policy(permission_mode: PermissionMode) -> str:
    return "never" if permission_mode == PermissionMode.full_access else "on-request"


def approvals_reviewer(permission_mode: PermissionMode) -> str:
    """Who answers a request to leave the sandbox: the person, or Codex's reviewer.

    Approve for me keeps the workspace sandbox and hands each request to the
    reviewer agent, which allows or denies it without opening a card.
    """
    return "auto_review" if permission_mode == PermissionMode.workspace else "user"


def sandbox_mode(permission_mode: PermissionMode) -> str:
    if permission_mode == PermissionMode.read_only:
        return "read-only"
    if permission_mode == PermissionMode.full_access:
        return "danger-full-access"
    return "workspace-write"


def sandbox_policy(
    permission_mode: PermissionMode,
    workspace: Path | None = None,
    additional_dirs: tuple[str, ...] = (),
    network_access: bool = False,
) -> dict[str, Any]:
    if permission_mode == PermissionMode.read_only:
        return {"type": "readOnly", "networkAccess": network_access}
    if permission_mode == PermissionMode.full_access:
        return {"type": "dangerFullAccess"}
    writable_roots = [str(workspace)] if workspace is not None else []
    writable_roots.extend(additional_dirs)
    return {
        "type": "workspaceWrite",
        "networkAccess": network_access,
        "writableRoots": writable_roots,
    }


PERMISSIONS_PROFILE = "cowork"
#: Sends every outside connection through Codex's proxy to the task's ``SiteGateway``, which decides. SOCKS is off
#: because it wouldn't pass through the gateway. Local binding lets commands run and reach servers on localhost.
_GATEWAY_NETWORK = (
    "{enabled=true,enable_socks5=false,allow_upstream_proxy=true,allow_local_binding=true,"
    'domains={"*"="allow","localhost"="allow","127.0.0.1"="allow","::1"="allow"}}'
)
_GATEWAY_INSTRUCTIONS = (
    "Shell commands can already reach localhost, source hosts such as github.com, and common package registries. "
    "To reach any other website, run the command normally: the app asks the user about that site while the command "
    "waits. Don't request network permission or escalation for this. If that connection is then reset, the user "
    "declined the site, so don't try it again."
)

#: How Codex approves the Factory's cowork MCP server's tools. Cowork's server
#: checks each tool against the agent's role, and a tool that writes to GitHub
#: or Linear opens its own Reaches other people ask in Cowork's window, so Codex
#: runs every cowork tool without an ask of its own. A Read only task declines
#: every Codex ask, which would stop that tool before the person saw its ask.
FACTORY_MCP_TOOLS_APPROVAL: Final = "approve"


def uses_permissions_profile(permission_mode: PermissionMode, platform: str | None = None) -> bool:
    """Whether the task's sandbox is a profile that keeps it out of Cowork's own state.

    Codex's built-in sandbox policies read the whole disk and cannot except a
    folder; a permissions profile can. Only the macOS sandbox is verified to
    hold one: on Linux a denied path that does not exist becomes a stand-in
    file, and Windows is untested.
    """
    return (platform or sys.platform) == "darwin" and permission_mode != PermissionMode.full_access


#: The folders inside each of a Project's extra folders that stay read-only
#: while the rest of the folder is writable: the agent settings Claude Code
#: loads from a folder it adds, and the Git store, whose hooks run commands.
EXTRA_FOLDER_READ_ONLY_NAMES = (".claude", ".git")


def permissions_profile(
    permission_mode: PermissionMode,
    additional_dirs: tuple[str, ...] = (),
    network_access: bool = False,
    private_rules: dict[str, str] | None = None,
    managed_writes: tuple[str, ...] = (),
    extra_folders: tuple[str, ...] = (),
) -> list[str]:
    """Config overrides for the effective workspace and private-storage permissions.

    A more specific path wins, so a denied entry holds inside a writable
    folder and a writable folder holds inside a denied one. So does each
    extra folder's ``.claude`` and ``.git``, which stay read-only inside it.
    """
    filesystem = {":root": "read"}
    if permission_mode != PermissionMode.read_only:
        filesystem.update({":workspace_roots": "write", ":slash_tmp": "write", ":tmpdir": "write"})
        filesystem.update({path: "write" for path in additional_dirs})
    filesystem.update(private_rules or {})
    if permission_mode != PermissionMode.read_only:
        filesystem.update({path: "write" for path in managed_writes})
    filesystem.update({
        str(Path(folder) / name): "read" for folder in extra_folders for name in EXTRA_FOLDER_READ_ONLY_NAMES
    })
    table = ",".join(f"{toml_string(path)}={toml_string(access)}" for path, access in filesystem.items())
    return [
        f"default_permissions={toml_string(PERMISSIONS_PROFILE)}",
        f"permissions.{PERMISSIONS_PROFILE}.filesystem={{{table}}}",
        f"permissions.{PERMISSIONS_PROFILE}.network={{enabled={'true' if network_access else 'false'}}}",
    ]


def private_workspace_roots(*, platform: str | None = None) -> tuple[set[Path], set[Path]]:
    """Where no task may pick its workspace: Cowork's private homes and Code mode's own storage, and the private
    stores no grant opens. ``platform`` names the system whose folders hold Cowork's data (``private_roots``),
    this machine's when None."""
    roots = {*private_roots(platform=platform), Path(get_app_settings().coding.root_dir).expanduser().resolve()}
    protected = {path.expanduser().resolve() for path in private_stores()}
    return roots, protected


def within(*, path: Path, roots: Iterable[Path]) -> bool:
    """Whether the resolved ``path`` is, or is inside, one of ``roots``: by name, or by file identity, so another
    spelling of a root on a case-insensitive disk, such as ``~/.COWORK-FACTORY``, counts too."""
    roots = list(roots)
    if any(path.is_relative_to(root) for root in roots):
        return True
    identities = set()
    for root in roots:
        try:
            found = os.stat(root)
        except OSError:
            continue
        identities.add((found.st_dev, found.st_ino))
    for folder in (path, *path.parents):
        try:
            found = os.stat(folder)
        except OSError:
            continue
        if (found.st_dev, found.st_ino) in identities:
            return True
    return False


def inside_private_storage(*, path: str | Path) -> bool:
    """Whether ``task_private_rules`` refuses ``path`` as a workspace Cowork doesn't manage."""
    roots, protected = private_workspace_roots()
    return within(path=Path(path).expanduser().resolve(), roots=(*roots, *protected))


def contains_private_storage(*, path: str | Path) -> bool:
    """Whether ``path`` holds any of Cowork's private storage, as the home folder does: ``within`` the other way
    round, over the same roots as ``inside_private_storage``."""
    folder = Path(path).expanduser().resolve()
    roots, protected = private_workspace_roots()
    return any(within(path=root, roots=(folder,)) for root in (*roots, *protected))


def task_private_rules(
    config: EngineSessionConfig, workspace: Path, *, platform: str | None = None,
) -> tuple[dict[str, str], tuple[str, ...]]:
    """The private rules of a profile built for ``platform``, this machine's when None, and the managed
    workspaces it writes. Raises ``ValueError`` for a workspace inside Cowork's private storage."""
    roots, protected = private_workspace_roots(platform=platform)
    if config.worker_storage_root:
        roots.add(Path(config.worker_storage_root).resolve())
    granted: set[Path] = set()
    managed: set[Path] = set()
    cache_rules: dict[str, str] = {}
    if config.cowork_root:
        root = Path(config.cowork_root).resolve()
        roots.add(root)
        # Current and legacy layouts put the task ID directly under the store.
        task_id = config.session_id
        if task_id and (task_id in {".", ".."} or Path(task_id).name != task_id):
            raise ValueError("Invalid task storage ID")
        task_dirs = {root / store / task_id for store in ("workspaces", "worktrees", "copies")} if task_id else set()
        for path in config.managed_workspaces:
            checkout = Path(path).resolve()
            if checkout in task_dirs:
                granted.add(checkout)
            elif checkout.parent in task_dirs:
                # Project preparation owns the per-task parent. Only recorded
                # resource directories get write access under that parent.
                granted.add(checkout.parent)
            else:
                continue
            managed.add(checkout)
        repositories = root / "repositories"
        for path in config.backing_repositories:
            repo = Path(path).resolve()
            if repo.parent == repositories and repo.name == Path(path).name:
                granted.add(repo)
        # The same rule works for all cache checkouts. Git only needs their
        # metadata, and the private-tree rules deny unrelated caches entirely.
        cache_rules = deny_other_children(repositories / "*", {".git"})
        home = persistent_home(root, factory=config.factory_mcp is not None)
        granted.update((home / "shell_snapshots", home / "skills"))
        snapshot = root / SKILL_LIBRARY_FOLDER / SNAPSHOTS_FOLDER / config.session_id
        if task_id and any(Path(path).resolve() == snapshot for path in config.skill_roots or ()):
            granted.add(snapshot)
        if config.skill_roots is None:
            granted.add(Path(get_app_settings().skill.root_dir).expanduser().resolve().parent / "code-skills")

    factory_reads = set()
    if config.factory_mcp and config.permission_mode == PermissionMode.read_only:
        factory_reads.update(map(Path, config.factory_workspaces))
        granted.update(factory_reads)
    grant_factory_branch_writes(config, granted, managed)
    # The runtime checked each of the Project's extra folders again as it opened, and that check lets only the
    # Library folder and the folders inside it sit in Cowork's private storage. Grant each such folder like a
    # workspace, so its parents stay traversable and every other child of them stays denied.
    library_grants = {
        folder for folder in (Path(path).resolve() for path in config.extra_folders)
        if within(path=folder, roots=roots) and not within(path=folder, roots=protected)
    }
    granted.update(library_grants)
    # A Factory agent's project Library images/ (``library.agent_images_folder``), whatever Shared context says.
    # ``:root`` reads the disk, so a grant opens only one inside Cowork's private storage, as the store's Library
    # folder is, and never one a protected store holds. It is no workspace: nothing here makes it writable.
    granted.update(
        folder for folder in (Path(path).resolve() for path in config.read_folders)
        if within(path=folder, roots=roots) and not within(path=folder, roots=protected)
    )
    allowed_workspaces = managed | factory_reads | library_grants
    for path in (workspace, *map(Path, config.additional_dirs)):
        selected = path.resolve()
        if within(path=selected, roots=protected) or (
            selected not in allowed_workspaces and within(path=selected, roots=roots)
        ):
            raise ValueError("Choose a workspace outside Cowork's private storage")
    rules = private_filesystem(roots, granted, protected)
    rules.update(cache_rules)
    return rules, tuple(map(str, sorted(managed)))


def interactive_shell(
    preference: TerminalShellPreference | str = TerminalShellPreference.auto,
) -> list[str]:
    """Compatibility seam for callers that resolve shells through Codex."""
    return resolve_shell(preference)


def interactive_shell_environment(
    command: list[str],
    working_directory: Path | None = None,
) -> dict[str, str]:
    return shell_environment(command, working_directory)


def uses_site_gateway(config: EngineSessionConfig, platform: str | None = None) -> bool:
    """Whether the task's commands reach the web through a ``SiteGateway``.

    A task with network access on needs none, and Read only and Plan tasks stay offline. The gateway needs the
    profile, a person at this computer to answer it, and a direct connection to the web. Codex's own model calls
    must go to Cowork's local proxy: any other address would pass through the gateway as if a command had asked.
    """
    permission = effective_permission_mode(config.permission_mode, config.task_mode, config.writes_allowed)
    return (
        uses_permissions_profile(permission, platform) and permission != PermissionMode.read_only
        and config.task_mode != "plan" and not config.network_access and not config.worker_storage_root
        and not config.inference_base_url and not behind_proxy(dict(config.environment))
    )


def terminal_workspace(
    cowork_root: Path,
    session_id: str,
    workspace: Path,
    label: str,
) -> Path:
    """Create a logical cwd whose basename is meaningful in shell prompts.

    Task isolation uses UUID-named directories. A managed symlink plus PWD
    lets ordinary shell prompts display a project/folder name while commands
    still operate on the exact same isolated files.
    """
    if not session_id:
        return workspace
    safe_label = re.sub(r"[^A-Za-z0-9._ -]+", "-", label).strip(" .-")[:64] or "Workspace"
    parent = cowork_root / "terminal-workspaces" / session_id
    alias = parent / safe_label
    try:
        parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(alias):
            if alias.is_symlink() and alias.resolve() == workspace.resolve():
                return alias
            if not alias.is_symlink():
                return workspace
            alias.unlink()
        alias.symlink_to(workspace.resolve(), target_is_directory=True)
        return alias
    except OSError:
        # Windows may disallow symlink creation without Developer Mode. The
        # terminal remains fully usable from its real isolated path.
        return workspace


def local_inference_base_url(port: int) -> str:
    return f"http://127.0.0.1:{port}/api/v1/coding/inference"


def responses_base_url(raw_url: str) -> str:
    base = (raw_url or "https://api.mindshub.ai").rstrip("/")
    return base if base.endswith("/v1") else f"{base}/v1"


def auto_compact_token_limit(*, has_catalog: bool) -> int | None:
    """Return the Codex compaction threshold to pass, or None to leave it to the catalog.

    The environment override exists for deterministic runtime verification
    and emergency tuning without shipping a desktop update. Invalid values
    are ignored instead of preventing Code Mode from launching.
    """
    raw_value = launch_value(AUTO_COMPACT_TOKEN_LIMIT_ENV)
    try:
        value = int(raw_value) if raw_value is not None else 0
    except ValueError:
        value = 0
    if value > 0:
        return value
    return None if has_catalog else FALLBACK_AUTO_COMPACT_TOKEN_LIMIT


_TOML_CONTROL_CHARACTER = re.compile(r"[\x00-\x1f\x7f]")


def toml_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    escaped = _TOML_CONTROL_CHARACTER.sub(lambda match: f"\\u{ord(match.group()):04X}", escaped)
    return f'"{escaped}"'


def toml_array(values: tuple[str, ...]) -> str:
    return "[" + ",".join(toml_string(value) for value in values) + "]"


# Codex retries a failed request at two layers: `request_max_retries` HTTP
# attempts per stream attempt, and `stream_max_retries` stream attempts per turn.
# Its defaults (4 and 5) multiply to 30 requests against an upstream that is
# down. Every request already passes through the loopback proxy, so keep the
# product small: one HTTP retry, two stream reconnects.
REQUEST_MAX_RETRIES = 1
STREAM_MAX_RETRIES = 2


def prepare_launch(
    config: EngineSessionConfig, workspace: Path, endpoint: str, *, platform: str | None = None,
    site_gateway: bool = False,
) -> CodexLaunchConfig:
    """Translate Cowork runtime controls into one consistent Codex launch policy for ``platform``, this
    machine's when None. A profile's private rules deny the folders ``platform`` keeps Cowork's data in.

    Pass ``site_gateway`` only when the app-server's environment points at a running gateway. Without one, the
    policy it selects would let commands reach any site.
    """
    platform = platform or sys.platform
    permission = effective_permission_mode(config.permission_mode, config.task_mode, config.writes_allowed)
    resolved_approval = "never" if config.task_mode == "plan" else approval_policy(permission)
    resolved_reviewer = approvals_reviewer(permission)
    resolved_sandbox = sandbox_mode(permission)
    resolved_policy: dict[str, Any] | None = sandbox_policy(
        permission,
        workspace,
        config.additional_dirs,
        config.network_access,
    )
    profile: list[str] = []
    if config.windows_local:
        from cowork.coding.windows_local import check_controls, profile as windows_profile
        check_controls(config.permission_mode, config.network_access, (*config.additional_dirs, *config.extra_folders))
        profile = list(windows_profile(permission != PermissionMode.read_only, workspace))
        profile.append('windows.sandbox="elevated"')
        resolved_policy = None
    elif uses_permissions_profile(permission, platform):
        private_rules, managed_writes = task_private_rules(config, workspace, platform=platform)
        profile = permissions_profile(
            permission, config.additional_dirs, config.network_access, private_rules, managed_writes,
            extra_folders=config.extra_folders,
        )
        if site_gateway:
            profile[-1] = f"permissions.{PERMISSIONS_PROFILE}.network={_GATEWAY_NETWORK}"
            profile.append("features.network_proxy=true")
        if permission != PermissionMode.read_only:
            # Codex keeps an approved command in the sandbox when a profile
            # denies reads, so approving it alone grants nothing. This lets the
            # agent ask for the network or a path for one command, inside it.
            profile.append("features.exec_permission_approvals=true")
        resolved_policy = None
    overrides = [
        'model_provider="mindshub"',
        f"model={toml_string(config.model)}",
        'model_providers.mindshub.name="MindsHub Inference"',
        f"model_providers.mindshub.base_url={toml_string(endpoint)}",
        f"model_providers.mindshub.env_key={toml_string(INFERENCE_KEY_ENV)}",
        'model_providers.mindshub.wire_api="responses"',
        f"model_providers.mindshub.http_headers={{{toml_string(TASK_MODEL_HEADER)}={toml_string(config.model)}}}",
        f"model_providers.mindshub.request_max_retries={REQUEST_MAX_RETRIES}",
        f"model_providers.mindshub.stream_max_retries={STREAM_MAX_RETRIES}",
        f"approval_policy={toml_string(resolved_approval)}",
        *(profile or [f"sandbox_mode={toml_string(resolved_sandbox)}"]),
        f"web_search={toml_string('live' if config.web_search else 'disabled')}",
        # Codex leaves its plan tool off by default, and the task's step list
        # comes from it.
        "tools.update_plan.enabled=true",
        # Nothing leaves outside the MindsHub proxy: no analytics, feedback or telemetry.
        "analytics.enabled=false",
        "feedback.enabled=false",
        'otel.exporter="none"',
        'otel.trace_exporter="none"',
        'otel.metrics_exporter="none"',
        # The app-server reads the inference credential from its own
        # environment, and every command it starts (the agent's shell calls
        # and the terminals) inherits that environment. Codex applies no
        # default exclusion of *KEY* names, so the policy blanks this one key.
        # A single `set` key merges with a project's own policy, where an
        # `exclude` list would replace the project's list and clash with its
        # `filters`. Codex's shell snapshot under codex-home still records the
        # token as `export MINDSHUB_CODEX_API_KEY=...`. codex-home's 0700 mode
        # (prepare_home) keeps other OS accounts out, not an agent running as
        # this user: every session shares codex-home and Codex's sandbox
        # doesn't limit reads, so an agent can read another session's token.
        # That token opens the same inference routes as the agent's own, for
        # as long as that session runs, a same-user read the design accepts.
        *(f"shell_environment_policy.set.{name}={toml_string(str(port))}" for name, port in config.factory_ports),
        f"shell_environment_policy.set.{INFERENCE_KEY_ENV}={toml_string('')}",
    ]
    if config.reasoning_effort:
        overrides.append(f"model_reasoning_effort={toml_string(config.reasoning_effort)}")
    if config.service_tier:
        overrides.append(f"service_tier={toml_string(config.service_tier)}")
    if config.personality and config.personality != "none":
        overrides.append(f"personality={toml_string(config.personality)}")
    servers = (config.factory_mcp,) if config.factory_mcp else config.mcp_servers
    if not servers and config.project_linked and config.session_id and config.cowork_root:
        overrides.extend([
            f"mcp_servers.mindshub_code.command={toml_string(sys.executable)}",
            "mcp_servers.mindshub_code.args=" + toml_array((
                "-m",
                "cowork.coding.integration_mcp",
                config.cowork_root,
                config.session_id,
            )),
            # An optional server still starting when a turn begins is left out
            # of that turn, and this one connects to each provider before it
            # lists tools, so make Codex wait for it.
            "mcp_servers.mindshub_code.required=true",
            "mcp_servers.mindshub_code.startup_timeout_sec=30",
        ])
        for name in INTEGRATION_MCP_ENVIRONMENT:
            value = launch_value(name)
            if value is not None:
                overrides.append(f"mcp_servers.mindshub_code.env.{name}={toml_string(value)}")
        configured_db = launch_value("DATABASE_URI")
        if configured_db and configured_db.startswith("sqlite:///"):
            from sqlalchemy.engine import URL
            from cowork.db.session import sqlite_database_file

            # Only forward an ordinary desktop file path. A server database URL
            # may embed credentials and the MCP's arguments are visible locally.
            database_file = sqlite_database_file(db_uri=configured_db)
            if database_file is not None and not str(database_file).startswith("file:"):
                file_uri = URL.create("sqlite", database=str(database_file.resolve()))
                overrides.append(f"mcp_servers.mindshub_code.env.DATABASE_URI={toml_string(str(file_uri))}")
    if config.factory_mcp:
        # Configured peers merge across Codex layers. The Factory home keeps
        # direct Code configuration separate, and untrusted project layers
        # cannot supply MCP servers. Plugins, Apps and skill installations can
        # also register peers independently of the mcp_servers table.
        workspace_key = toml_string(str(workspace.resolve()))
        overrides.extend([
            "project_root_markers=[]",
            f'projects={{ {workspace_key} = {{ trust_level = "untrusted" }} }}',
            "features.apps=false",
            "features.plugins=false",
            "features.skill_mcp_dependency_install=false",
            "mcp_servers.cowork.enabled=true",
            "mcp_servers.cowork.required=true",
            "mcp_servers.cowork.startup_timeout_sec=30",
            f"mcp_servers.cowork.tool_timeout_sec={COWORK_TOOL_TIMEOUT_SECONDS}",
            f"mcp_servers.cowork.default_tools_approval_mode={toml_string(FACTORY_MCP_TOOLS_APPROVAL)}",
        ])
    for server in servers:
        safe_name = re.sub(r"[^A-Za-z0-9_-]", "_", server.name)
        overrides.extend([
            f"mcp_servers.{safe_name}.command={toml_string(server.command)}",
            f"mcp_servers.{safe_name}.args={toml_array(server.args)}",
        ])
    thread_params = {
        "cwd": str(workspace),
        "model": config.model,
        "modelProvider": "mindshub",
        "approvalPolicy": resolved_approval,
        "approvalsReviewer": resolved_reviewer,
        "serviceTier": config.service_tier,
        "personality": config.personality,
    }
    if resolved_policy is not None:
        thread_params["sandbox"] = resolved_sandbox
    instructions = "\n\n".join(filter(None, (
        config.developer_instructions,
        # Saved Code tasks may describe a different connector in their original setup instructions.
        "In this Factory session, read GitHub and Linear through the cowork MCP server." if config.factory_mcp else "",
        _GATEWAY_INSTRUCTIONS if site_gateway else "",
    )))
    if instructions:
        thread_params["developerInstructions"] = instructions
    return CodexLaunchConfig(
        approval_policy=resolved_approval,
        approvals_reviewer=resolved_reviewer,
        sandbox_policy=resolved_policy,
        config_overrides=tuple(overrides),
        thread_params=thread_params,
    )
