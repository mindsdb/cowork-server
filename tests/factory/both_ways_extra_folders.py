"""Real runs of a Codex · MindsHub agent for a Project's extra folders, both ways, through the routes desktop calls.

A run opens Start work, Build and Review on the engine in one Code Project mode (both_ways_engine.run_agents) and
records every engine config each agent's runtime opened: its first turn, then its build turn. For each config it
records the folders the config names, its developer instructions, and the Codex launch prepare_launch builds from it:
on macOS, where a permissions profile carries the sandbox and holds each extra folder's read-only entries, and the
sandbox policy on Linux, where no profile does.

Codex reads the profile's filesystem table as a map from path to access, and the sidecar builds part of it from
Python sets, whose order changes from one process to the next. So a run records each table as a map sorted by
path, once, under a name made from a digest of it, and a launch records its table's name and writes its override
line as FILESYSTEM_TABLE; every other override line is kept as written. A fixture holds each table once in all.

A run's session and request ids come in a fixed order, so the paths Cowork derives from a session id are the same
at every commit. The run's own folder is written as <root>, the system's temporary folder as <tmp> with each random
folder name in it as <id>, each SHA-256 digest (the cowork MCP server's key) as <hex>, and each letter of a branch
worktree folder's digest name (``bw_`` and its digest, which the profile spells out letter by letter) as x. The
sidecar hands out a session's ports in the order its sessions ask, so each port a config names is written as <port>.

The module imports only what c65d15d95 had. test_extra_folders_both_ways.py runs it at the head, after it lists the
two folders use_test_home made through the route desktop calls, or lists none. The same module ran once in an export
of c65d15d95, which has no extra folders, to capture the fixture fixtures/extra_folders_engine_c65d15d95.json.
"""

import hashlib
import itertools
import json
import re
import tempfile
import tomllib
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from cowork.coding.contracts import PermissionMode, SessionStatus
from cowork.coding.engines.codex_config import PERMISSIONS_PROFILE, prepare_launch, toml_string
from cowork.common.settings.app_settings import get_app_settings
from tests.factory import both_ways_engine
from tests.factory.both_ways_engine import REPORTED_AGENTS, run_agents
from tests.support.coding.service_fakes import wait_for_status

#: The two folders a run at the head may list, in the user's home folder.
EXTRA_FOLDER_NAMES = ("factory-notes", "Prompts Folder")
#: The same folders as a capture writes them.
EXTRA_FOLDERS = tuple(f"<root>/user/{name}" for name in EXTRA_FOLDER_NAMES)
#: The filesystem override line as a capture writes it.
FILESYSTEM_TABLE = f"permissions.{PERMISSIONS_PROFILE}.filesystem=<filesystem>"

_FILESYSTEM_KEY = f"permissions.{PERMISSIONS_PROFILE}.filesystem="
_DIGEST = re.compile(r"[0-9a-f]{64}")
_BRANCH_FOLDER_LETTERS = re.compile(r"(?<=bw_)[0-9a-f]+")
_BRANCH_FOLDER_NOT_LETTER = re.compile(r"(bw_x*)\[![0-9a-f]\]")


class EngineLaunch(BaseModel):
    """One engine config an agent's runtime opened, and the Codex launch built from it."""

    agent: str
    task_mode: str
    permission_mode: PermissionMode
    additional_dirs: list[str]
    #: The config's extra folders, or None at a commit whose config has no such field.
    extra_folders: list[str] | None
    developer_instructions: str
    approval_policy: str
    approvals_reviewer: str
    #: The macOS launch's sandbox policy, which is None where the profile carries the sandbox.
    sandbox_policy: dict[str, Any] | None
    #: The macOS launch's -c overrides, with the profile's filesystem line as FILESYSTEM_TABLE.
    config_overrides: list[str]
    #: The name of the profile's filesystem table in ``filesystems``, or None for a launch with no profile.
    filesystem: str | None
    thread_params: dict[str, Any]
    linux_sandbox_policy: dict[str, Any] | None


class EngineLaunches(BaseModel):
    """A run's engine launches in one Project mode."""

    project_mode: PermissionMode
    launches: list[EngineLaunch]
    #: Each filesystem table the launches name, path to access sorted by path, by name. A fixture's runs hold none.
    filesystems: dict[str, dict[str, str]]


class ExtraFolderRuns(BaseModel):
    """A fixture of runs, one per Project mode, with the commit they ran at and every table their launches name."""

    commit: str
    filesystems: dict[str, dict[str, str]]
    runs: list[EngineLaunches]


def extra_folder_fixture(*, commit: str, runs: list[EngineLaunches]) -> ExtraFolderRuns:
    """``runs`` as a fixture, which holds each filesystem table once for all of them."""
    filesystems = {name: table for run in runs for name, table in run.filesystems.items()}
    return ExtraFolderRuns(
        commit=commit, filesystems=dict(sorted(filesystems.items())),
        runs=[run.model_copy(update={"filesystems": {}}) for run in runs],
    )


def use_test_home(*, tmp_path: Path, monkeypatch) -> list[Path]:
    """Make ``tmp_path/user`` the user's home folder, with no settings folder a variable moves, so no path from
    the real home reaches a capture, and make the two folders a run may list there, which it returns.

    The store's Library folder moves out of Cowork's home to ``tmp_path/library``. Every agent at the head reads its
    project's Library ``images/`` (``library.agent_images_folder``), which the profile grants only inside Cowork's
    private storage, so a Library in the home would change every table the base captured. The grant has its own
    tests (``test_coding_private_state``)."""
    home = tmp_path / "user"
    home.mkdir(exist_ok=True)
    monkeypatch.setenv("HOME", str(home.resolve()))
    monkeypatch.setenv("COWORK_LIBRARY_DIR", str((tmp_path / "library").resolve()))
    get_app_settings.cache_clear()
    for name in ("CLAUDE_CONFIG_DIR", "CODEX_HOME"):
        monkeypatch.delenv(name, raising=False)
    folders = [home.resolve() / name for name in EXTRA_FOLDER_NAMES]
    for folder in folders:
        folder.mkdir(exist_ok=True)
    return folders


def _split_filesystem(
    overrides: tuple[str, ...], *, ports: tuple[tuple[str, int], ...],
) -> tuple[list[str], dict[str, str] | None]:
    """The override lines with each port written as <port> and the filesystem line as FILESYSTEM_TABLE, and the
    filesystem table sorted by path."""
    numbered = {
        f"shell_environment_policy.set.{name}={toml_string(str(port))}": f'shell_environment_policy.set.{name}="<port>"'
        for name, port in ports
    }
    kept: list[str] = []
    table = None
    for line in overrides:
        line = numbered.get(line, line)
        if line.startswith(_FILESYSTEM_KEY):
            table = tomllib.loads(line)["permissions"][PERMISSIONS_PROFILE]["filesystem"]
            kept.append(FILESYSTEM_TABLE)
        else:
            kept.append(line)
    return kept, None if table is None else dict(sorted(table.items()))


def _captured(text: str, *, roots: list[str]) -> str:
    """``text`` as a capture writes it."""
    for root in roots:
        text = text.replace(root, "<root>")
    temporary = sorted({tempfile.gettempdir(), str(Path(tempfile.gettempdir()).resolve())}, key=len, reverse=True)
    for folder in temporary:
        text = text.replace(folder, "<tmp>")
    text = re.sub(r"(<tmp>/[A-Za-z-]+-)[a-z0-9_]{8}\b", r"\1<id>", text)
    text = _BRANCH_FOLDER_LETTERS.sub(lambda letters: "x" * len(letters[0]), text)
    text = _BRANCH_FOLDER_NOT_LETTER.sub(r"\1[!x]", text)
    return _DIGEST.sub("<hex>", text)


def _captured_table(table: dict[str, str], *, roots: list[str]) -> tuple[str, dict[str, str]]:
    """``table`` as a capture writes it, sorted by path, and its name: the first 12 letters of its SHA-256."""
    captured = dict(sorted(json.loads(_captured(json.dumps(table), roots=roots)).items()))
    return hashlib.sha256(json.dumps(captured).encode()).hexdigest()[:12], captured


async def run_extra_folder_agents(
    *, client, body: dict, local_engine, factory_home, tmp_path: Path, add_resources, monkeypatch,
    mode: PermissionMode,
) -> EngineLaunches:
    """Run Start work, Build and Review on a Project in ``mode`` and record each engine launch."""
    service, engine = local_engine
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    numbers = itertools.count(1)
    monkeypatch.setattr(both_ways_engine, "uuid4", lambda: UUID(f"00000000-0000-4000-8000-{next(numbers):012d}"))
    runs = await run_agents(client=client, body=body, local_engine=local_engine, factory_home=factory_home,
                            tmp_path=tmp_path, add_resources=add_resources, mode=mode)
    assert [run.agent for run in runs] == list(REPORTED_AGENTS)
    sessions = list(dict.fromkeys(config.session_id for config in engine.configs))
    agents = dict(zip(sessions, REPORTED_AGENTS, strict=True))
    roots = sorted({str(tmp_path), str(tmp_path.resolve())}, key=len, reverse=True)
    launches = []
    filesystems: dict[str, dict[str, str]] = {}
    for config in engine.configs:
        workspace = Path(wait_for_status(service, config.session_id, SessionStatus.completed).workspace_path)
        macos = prepare_launch(config, workspace, "http://127.0.0.1:9", platform="darwin")
        linux = prepare_launch(config, workspace, "http://127.0.0.1:9", platform="linux")
        overrides, filesystem = _split_filesystem(macos.config_overrides, ports=config.factory_ports)
        name = None
        if filesystem is not None:
            name, filesystems[name] = _captured_table(filesystem, roots=roots)
        extra_folders = getattr(config, "extra_folders", None)
        launch = EngineLaunch(
            agent=agents[config.session_id], task_mode=config.task_mode, permission_mode=config.permission_mode,
            additional_dirs=list(config.additional_dirs),
            extra_folders=None if extra_folders is None else list(extra_folders),
            developer_instructions=config.developer_instructions, approval_policy=macos.approval_policy,
            approvals_reviewer=macos.approvals_reviewer, sandbox_policy=macos.sandbox_policy,
            config_overrides=overrides, filesystem=name, thread_params=macos.thread_params,
            linux_sandbox_policy=linux.sandbox_policy,
        )
        launches.append(EngineLaunch.model_validate_json(_captured(launch.model_dump_json(), roots=roots)))
    return EngineLaunches(
        project_mode=mode, launches=launches,
        filesystems=dict(sorted(filesystems.items())),
    )
