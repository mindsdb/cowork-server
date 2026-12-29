"""A Code Mode task's sandbox keeps it out of Cowork's own state on macOS."""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import subprocess
import sys
import threading
import tomllib
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import product
from pathlib import Path
from shlex import quote

import pytest

from cowork.coding import site_gateway
from cowork.coding.approvals import ApprovalBroker
from cowork.coding.contracts import ChangedFile, GrantedPath, PermissionMode, TaskWorkspace, WorkspaceKind
from cowork.coding.engines import codex_config
from cowork.coding.engines.base import EngineMcpServer, EngineSessionConfig
from cowork.coding.private_state import deny_other_children, private_filesystem
from cowork.coding.project_models import MAX_PROJECT_RESOURCES
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.project_extra_folders import _UNSUPPORTED_CHARACTERS


_TASK = "e6bb1ba5-27bb-4960-9e0b-e1416901d2fe"
#: How long the sandboxed script may run before Codex ends it.
COMMAND_TIMEOUT_MS = 120_000


@pytest.fixture(autouse=True)
def clear_settings():
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


def _home(tmp_path: Path) -> Path:
    home = tmp_path / "home"
    for folder in ("coding/codex-home/shell_snapshots", "coding/codex-home/sessions", "data-vault"):
        (home / folder).mkdir(parents=True)
    (home / ".master_key").write_text("KEY")
    (home / "cowork.db").write_text("DB")
    (home / "coding" / "codex-home" / "config.toml").write_text("")
    return home.resolve()


def _resource_key(index: int) -> str:
    return hashlib.sha256(str(index).encode()).hexdigest()


def _launch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: PermissionMode, *, resources=2,
    endpoint="http://127.0.0.1:1/api/v1/coding/inference", site_gateway=False, **config,
):
    home = _home(tmp_path)
    desktop_home = tmp_path / "desktop" if config.get("worker_storage_root") else home
    monkeypatch.setenv("COWORK_HOME", str(desktop_home))
    get_app_settings.cache_clear()
    monkeypatch.setattr(codex_config, "private_roots", lambda *, platform=None: [desktop_home])
    workspace = home / "coding" / "workspaces" / _TASK / "selected"
    workspace.mkdir(parents=True)
    repo = home / "coding" / "repositories" / _resource_key(0)[:24]
    skills = home / "coding" / "skill-library" / "snapshots" / _TASK
    second = workspace.with_name("selected-secondary")
    checkouts = [workspace, second]
    caches = [repo]
    for index in range(1, resources):
        key = _resource_key(index)
        caches.append(repo.with_name(key[:24]))
        if index > 1:
            checkouts.append(workspace.with_name(key[:36]))
    for checkout in checkouts[1:]:
        checkout.mkdir()
    additional = config.pop("additional_dirs", ())
    launch = codex_config.prepare_launch(
        EngineSessionConfig(
            model="fable", permission_mode=mode, cowork_root=str(home / "coding"), session_id=_TASK,
            managed_workspaces=tuple(map(str, checkouts)),
            backing_repositories=tuple(map(str, caches)),
            skill_roots=(str(skills),), additional_dirs=(*additional, *map(str, checkouts[1:])), **config,
        ),
        workspace,
        endpoint,
        platform="darwin",
        site_gateway=site_gateway,
    )
    return home, workspace, launch


@pytest.mark.parametrize("mode", [PermissionMode.supervised, PermissionMode.workspace])
def test_mac_tasks_run_under_a_profile_and_name_no_sandbox_policy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: PermissionMode,
) -> None:
    home, _workspace, launch = _launch(tmp_path, monkeypatch, mode, additional_dirs=("/extra",), network_access=True)

    parsed = tomllib.loads("\n".join(launch.config_overrides))
    profile = parsed["permissions"][parsed["default_permissions"]]
    assert profile["filesystem"][":root"] == "read"
    assert profile["filesystem"][":workspace_roots"] == "write"
    assert profile["filesystem"]["/extra"] == "write"
    assert profile["filesystem"][str(home)] == "read"
    assert profile["filesystem"][str(_workspace)] == "write"
    assert profile["network"] == {"enabled": True}
    # Codex drops the profile for a thread or turn that names a policy.
    assert launch.sandbox_policy is None
    assert "sandbox" not in launch.thread_params
    assert "sandbox_mode" not in parsed


def test_a_mac_read_only_task_gets_no_writable_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home, _workspace, launch = _launch(tmp_path, monkeypatch, PermissionMode.supervised, writes_allowed=False)

    filesystem = tomllib.loads("\n".join(launch.config_overrides))["permissions"]["cowork"]["filesystem"]
    assert "write" not in filesystem.values()
    assert filesystem[str(home)] == "read"


@pytest.mark.parametrize("grants", [
    {"aab", "bbb", "abc"},  # Combining aa and bb into [ab][ab] also matches ab, which takes c.
    {"ab", "abaa", "acba", "baba", "bbaa", "-ab", ".a-b"},  # A complete name is also a prefix.
])
@pytest.mark.parametrize("extra_names", [set(), {f"cache-{i:02}" for i in range(24)}])
def test_sibling_denials_preserve_the_exact_granted_names(tmp_path: Path, grants: set[str], extra_names: set[str]) -> None:
    grants = grants | extra_names
    rules = deny_other_children(tmp_path, grants)
    assert set(rules.values()) == {"none"}
    patterns = [Path(path).relative_to(tmp_path).as_posix() for path in rules]
    for name in grants:
        assert not any(_glob_names(pattern, name) for pattern in patterns)
    for length in range(1, 6):
        for letters in product("abc.-", repeat=length):
            name = "".join(letters)
            if name in {".", ".."}:
                continue
            denied = any(_glob_names(pattern, name) for pattern in patterns)
            assert denied == (name not in grants), name


@pytest.mark.parametrize("mode", [PermissionMode.read_only, PermissionMode.supervised, PermissionMode.workspace])
def test_an_extra_folders_agent_settings_and_git_store_stay_read_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: PermissionMode,
) -> None:
    extra = tmp_path / "extra"
    _home, _workspace, launch = _launch(
        tmp_path, monkeypatch, mode, additional_dirs=(str(extra),), extra_folders=(str(extra),),
    )

    filesystem = tomllib.loads("\n".join(launch.config_overrides))["permissions"]["cowork"]["filesystem"]
    assert filesystem.get(str(extra)) == (None if mode == PermissionMode.read_only else "write")
    assert (filesystem[str(extra / ".claude")], filesystem[str(extra / ".git")]) == ("read", "read")


@lru_cache(maxsize=None)
def _codex_regex(pattern: str) -> str:
    """The regex Codex 0.154 writes for a filesystem glob (``seatbelt_regex_for_glob`` in its ``seatbelt.rs``): ``**``
    crosses folders, ``*`` and ``?`` stay inside one name, a negated class matches ``/`` too, and braces alternate."""
    regex, index, depth = "", 0, 0
    while index < len(pattern):
        char = pattern[index]
        if pattern.startswith("**", index):
            regex, index = regex + ".*", index + 2
            continue
        if char in "*?":
            regex += "[^/]*" if char == "*" else "[^/]"
        elif char == "[":
            end = pattern.index("]", index + 2)
            chars = pattern[index + 1:end]
            regex += f"[^{chars[1:]}]" if chars.startswith("!") else f"[{chars}]"
            index = end
        elif char == "{":
            regex, depth = regex + "(", depth + 1
        elif char == "}" and depth:
            regex, depth = regex + ")", depth - 1
        elif char == "," and depth:
            regex += "|"
        else:
            regex += re.escape(char)
        index += 1
    return f"^{regex}$"


def _glob_names(pattern: str, path: str) -> bool:
    """Whether Codex's filesystem glob ``pattern`` names ``path``. macOS matches a path's bytes, not its characters."""
    return re.search(_codex_regex(pattern).encode(), path.encode()) is not None


def _codex_denies(filesystem: dict[str, str], path: Path) -> bool:
    """Whether a ``none`` entry of the profile's table names ``path`` or a folder it is in."""
    names = [str(path), *map(str, path.parents)]
    return any(access == "none" and any(_glob_names(key, name) for name in names) for key, access in filesystem.items())


def test_large_cache_rules_preserve_exact_ids_and_their_descendants(tmp_path: Path) -> None:
    # The aa and bb prefixes share continuation b; their column-wise combination ab needs c.
    prefix = "a" * 21
    names = {f"{i:024x}" for i in range(24)} | {prefix + ending for ending in ("aab", "bbb", "abc")}
    rules = deny_other_children(tmp_path, names)
    assert set(rules.values()) == {"none"}
    patterns = [Path(key).relative_to(tmp_path).as_posix() for key in rules]

    candidates = names | {prefix + "".join(ending) for ending in product("abc", repeat=3)}
    candidates.update({prefix[:1], prefix + "ab", prefix + "abcd", prefix + "ab-"})
    for name in sorted(candidates):
        denied = False
        for path in (name, name + "/.git", name + "/.git/marker"):
            denied = denied or any(_glob_names(pattern, path) for pattern in patterns)
            assert denied == (name not in names), path


def _session_folder(home: Path) -> Path:
    return home / "factory" / "worktrees" / "workspaces"


def _factory_worktrees(home: Path, *, build: bool, count: int) -> list[Path]:
    """The folders Factory gives an agent: a Build's ``bw_<64 hex>/<resource id>``, one per repository
    (``branch_worktrees._checkout``), or a read-only agent's ``<session id>/<resource id>``."""
    resources = [_resource_key(index)[:32] for index in range(count)]
    if not build:
        return [_session_folder(home) / _TASK / resource for resource in resources]
    return [_session_folder(home) / f"bw_{_resource_key(index + 1000)}" / resource
            for index, resource in enumerate(resources)]


def _changed(name: str, index: int) -> str:
    """``name`` with the one character at ``index`` changed."""
    index %= len(name)
    return name[:index] + ("0" if name[index] != "0" else "1") + name[index + 1:]


def _near_misses(worktrees: list[Path], *, build: bool) -> list[Path]:
    """Folders beside the granted ones: the last character changed, one character shorter and one longer, and
    another work item's worktree. Up to 36 Build worktrees, a character changed in the middle too."""
    granted = [worktree.parent if build else worktree for worktree in (worktrees[0], worktrees[-1])]
    beside = [folder.with_name(name) for folder in dict.fromkeys(granted)
              for name in (_changed(folder.name, -1), folder.name[:-1], folder.name + "0")]
    if not build or len(worktrees) <= 36:
        beside += [folder.with_name(_changed(folder.name, len(folder.name) // 2)) for folder in dict.fromkeys(granted)]
    workspaces = worktrees[0].parents[1]
    return [*beside, workspaces / f"bw_{_resource_key(5000)}" / _resource_key(0)[:32]]


def _factory_rules(home: Path, worktrees: list[Path]) -> dict[str, str]:
    return private_filesystem([home], worktrees, [])


@pytest.mark.parametrize("count", [1, 2, 3, 24, 25, MAX_PROJECT_RESOURCES])
@pytest.mark.parametrize("build", [True, False], ids=["build", "read_only"])
def test_factory_rules_open_only_the_granted_worktrees(build: bool, count: int) -> None:
    home = Path("/Users/someone/.cowork")
    worktrees = _factory_worktrees(home, build=build, count=count)
    rules = _factory_rules(home, worktrees)

    for worktree in worktrees:
        for path in (worktree.parent, worktree, worktree / ".git", worktree / "src" / "main.py"):
            assert not _codex_denies(rules, path), path
    for folder in _near_misses(worktrees, build=build):
        for path in (folder, folder / "file"):
            assert _codex_denies(rules, path), path
    for path in (home / ".master_key", home / "cowork.db", worktrees[0].with_name("another-repo") / "file"):
        assert _codex_denies(rules, path), path


@pytest.mark.parametrize("build, count", [(True, 1), (True, 3), (True, 36), (False, MAX_PROJECT_RESOURCES)])
def test_factory_rules_check_every_character_while_macos_has_room(build: bool, count: int) -> None:
    home = Path("/Users/someone/.cowork")
    worktrees = _factory_worktrees(home, build=build, count=count)
    rules = _factory_rules(home, worktrees)

    for name in {worktrees[0], worktrees[0].parent} if build else {worktrees[0]}:
        for index in range(len(name.name)):
            changed = name.with_name(_changed(name.name, index))
            assert _codex_denies(rules, changed / "file"), changed
            if index:
                assert _codex_denies(rules, name.with_name(name.name[:index])), index


# 37 is the smallest Build whose rules take the shorter check.
@pytest.mark.parametrize("count", [37, MAX_PROJECT_RESOURCES])
def test_a_build_past_macos_s_room_checks_the_start_and_end_of_random_ids(count: int) -> None:
    """The exact rules for 64 Build worktrees need about 90 KB, and macOS takes 64 KB. The names are digests, so
    Cowork makes one that differs from a granted name only after its first 20 characters by a collision alone."""
    home = Path("/Users/someone/.cowork")
    worktrees = _factory_worktrees(home, build=True, count=count)
    rules = _factory_rules(home, worktrees)

    key = worktrees[0].parent
    for index in (*range(20), -2, -1):
        assert _codex_denies(rules, key.with_name(_changed(key.name, index)) / "file"), index
    # A name that ends in the first 20 characters, or one or two before the end, is denied as well as what it holds.
    for name in (key, worktrees[0]):
        for length in (*range(1, 20), len(name.name) - 2, len(name.name) - 1):
            assert _codex_denies(rules, name.with_name(name.name[:length])), (name.name, length)
    # What the shorter check gives up, and all it gives up: a read. Only the managed worktrees are written.
    for index in range(20, len(key.name) - 2):
        assert not _codex_denies(rules, key.with_name(_changed(key.name, index)) / "file"), index
        assert not _codex_denies(rules, key.with_name(key.name[:index])), index
    assert "write" not in rules.values()


@pytest.mark.parametrize("names", [
    {"payments-service-frontend-eu-1a2b3c4d", "payments-service-frontend-us-1a2b3c4d"},
    {"a" * 32, "payments-service-frontend-us-1a2b"},
    {"a" * 32, "b" * 31},
], ids=["readable", "one_readable", "two_widths"])
def test_only_folders_of_random_ids_get_the_shorter_check(tmp_path: Path, names: set[str]) -> None:
    """The desktop also names a repository ``<its name>-<8 hex>``, and two of those can differ in the middle alone."""
    patterns = list(deny_other_children(tmp_path, names, shorten_ids=True))
    for name in names:
        assert not any(_glob_names(pattern, str(tmp_path / name)) for pattern in patterns)
        for index in range(len(name)):
            changed = str(tmp_path / _changed(name, index))
            assert any(_glob_names(pattern, changed) for pattern in patterns), changed


@pytest.mark.parametrize("build, count", [(True, 25), (True, MAX_PROJECT_RESOURCES), (False, MAX_PROJECT_RESOURCES)])
def test_factory_rules_leave_room_in_macos_s_command(build: bool, count: int) -> None:
    """Codex passes the profile to sandbox-exec in one argument. For each glob it writes a read rule, a write rule and a
    rule of about 80 characters and a path for each folder above it. macOS takes 1 MiB for every argument and the
    environment together."""
    home = Path("/Users/someone/.cowork")
    rules = _factory_rules(home, _factory_worktrees(home, build=build, count=count))
    size = 0
    for glob in (key for key in rules if any(char in key for char in "*?[")):
        size += 2 * len(_codex_regex(glob)) + sum(80 + len(str(folder)) for folder in Path(glob).parents)
    assert size < 448 * 1024


@pytest.mark.parametrize("char", list('*?[]!"^\\\n'))
def test_a_name_the_rules_cannot_write_is_refused(tmp_path: Path, char: str) -> None:
    with pytest.raises(ValueError, match="cannot safely represent"):
        deny_other_children(tmp_path, {"repo", f"re{char}po"})


@pytest.mark.parametrize("names", [
    {"repo"}, {"repo", "repo-2", "repo.old"}, {"x{1},y", "x{2},y", "x"}, {"é", "é-one", "日本語"},
    {"é-one", "web-1"},
    {f"bw_{_resource_key(index)}" for index in range(MAX_PROJECT_RESOURCES)},
    {_resource_key(index)[:24] for index in range(MAX_PROJECT_RESOURCES)},
], ids=["one", "nested_names", "brace_names", "non_ascii", "non_ascii_one_width", "build_keys", "cache_keys"])
def test_every_deny_rule_is_one_codex_and_macos_can_read(names: set[str]) -> None:
    """Codex reads a path as a glob only when it holds one of ``*?[]``: bare braces name a file, and deny nothing.
    macOS refuses a regex past 1,022 characters."""
    folder = Path("/Users/someone/.cowork/factory/worktrees/workspaces")
    patterns = list(deny_other_children(folder, names))
    for pattern in patterns:
        assert "{" not in pattern or any(char in pattern for char in "*?["), pattern
        assert len(_codex_regex(pattern).encode()) <= 1022, pattern
        # A suffix inside a group makes macOS match names the class excludes.
        assert "**" not in pattern[:-2], pattern
    for name in names:
        assert not any(_glob_names(pattern, str(folder / name / "file")) for pattern in patterns), name
        for sibling in {name[:length] for length in range(1, len(name))} | {name + "0"}:
            denied = any(_glob_names(pattern, str(folder / sibling)) for pattern in patterns)
            assert denied == (sibling not in names), sibling


@pytest.mark.parametrize("mode", [PermissionMode.read_only, PermissionMode.supervised, PermissionMode.workspace])
def test_a_factory_agent_reads_its_projects_images_folder_and_nothing_else_in_the_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: PermissionMode,
) -> None:
    """A Factory agent's project Library images/ (``library.agent_images_folder``) sits in Cowork's home, which the
    profile denies, so it is granted to read whatever the mode, and never to write. Every other folder of the Library
    stays denied."""
    library = (tmp_path / "home").resolve() / "library"
    images = library / "p1" / "images"
    _home, _workspace, launch = _launch(tmp_path, monkeypatch, mode, read_folders=(str(images),))

    filesystem = tomllib.loads("\n".join(launch.config_overrides))["permissions"]["cowork"]["filesystem"]
    assert not _codex_denies(filesystem, images / "0123456789abcdef0123456789abcdef.png")
    assert filesystem.get(str(images), "read") == "read"
    for private in (library / "p1" / "note", library / "p2" / "images", _home / "cowork.db"):
        assert _codex_denies(filesystem, private), private


def test_a_read_folder_outside_cowork_s_home_changes_no_profile(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``:root`` reads the disk already, so a project's own Library folder's images/ needs no entry."""
    images = (tmp_path / "Team Library" / "images").resolve()
    without = _launch(tmp_path / "a", monkeypatch, PermissionMode.workspace)[2]
    with_folder = _launch(tmp_path / "b", monkeypatch, PermissionMode.workspace, read_folders=(str(images),))[2]

    def table(launch, root: Path) -> dict[str, str]:
        filesystem = tomllib.loads("\n".join(launch.config_overrides))["permissions"]["cowork"]["filesystem"]
        return {key.replace(str(root.resolve()), "<root>"): access for key, access in filesystem.items()}

    assert table(with_folder, tmp_path / "b") == table(without, tmp_path / "a")


@pytest.mark.skipif(sys.platform != "darwin", reason="The profile is applied on macOS only")
def test_codex_writes_an_extra_folder_but_not_its_agent_settings_or_git_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Runs the bundled Codex: a command writes in the extra folder, and its ``.claude`` and ``.git`` refuse, even
    in a folder that has neither yet, where a sandboxed agent could otherwise plant settings Claude Code loads."""
    from openai_codex.client import CodexClient, CodexConfig
    from openai_codex.generated.v2_all import CommandExecResponse

    extra = (tmp_path / "extra").resolve()
    for folder in (".claude/skills", ".git/hooks"):
        (extra / folder).mkdir(parents=True)
    (extra / ".claude" / "settings.json").write_text("{}\n")
    bare = (tmp_path / "bare").resolve()
    bare.mkdir()
    folders = (str(extra), str(bare))
    _home, workspace, launch = _launch(
        tmp_path, monkeypatch, PermissionMode.workspace, additional_dirs=folders, extra_folders=folders,
    )
    denied = [extra / ".claude" / "settings.json", extra / ".claude" / "skills" / "SKILL.md",
              extra / ".git" / "hooks" / "pre-commit"]
    planted = [bare / ".claude", bare / ".git"]
    script = "\n".join([
        f"echo note > {quote(str(extra / 'note.txt'))} && echo wrote",
        *(f"echo x > {quote(str(path))}" for path in denied),
        *(f"mkdir {quote(str(path))}" for path in planted),
        f"mkdir {quote(str(bare / 'staged'))} && mv {quote(str(bare / 'staged'))} {quote(str(bare / '.claude'))}",
        f"ln -s {quote(str(tmp_path))} {quote(str(bare / '.git'))}",
    ])
    client = CodexClient(
        config=CodexConfig(
            cwd=str(workspace),
            env={"CODEX_HOME": str(tmp_path / "codex-home"), "MINDSHUB_CODEX_API_KEY": "x"},
            config_overrides=launch.config_overrides,
            client_name="test",
            client_title="test",
        ),
        approval_handler=lambda _method, _params: {"decision": "decline"},
    )
    (tmp_path / "codex-home").mkdir()
    client.start()
    try:
        client.initialize()
        client.thread_start(launch.thread_params)
        result = client.request(
            "command/exec",
            {"command": ["/bin/sh", "-c", script], "cwd": str(workspace), "timeoutMs": COMMAND_TIMEOUT_MS},
            response_model=CommandExecResponse,
        )
    finally:
        client.close()

    assert result.stdout.splitlines() == ["wrote"], result.stderr
    assert (extra / "note.txt").read_text() == "note\n"
    for path in denied:
        assert f"{path}: Operation not permitted" in result.stderr
    assert (extra / ".claude" / "settings.json").read_text() == "{}\n"
    assert not (extra / ".git" / "hooks" / "pre-commit").exists()
    for path in planted:
        assert not path.exists() and not path.is_symlink(), path


def _writes_in_extra_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> bool:
    """Whether the bundled Codex starts with an extra folder named ``name`` and writes in it. False when Codex
    refuses to load the profile or its sandbox refuses the write."""
    from openai_codex.client import CodexClient, CodexConfig
    from openai_codex.errors import InternalRpcError, TransportClosedError
    from openai_codex.generated.v2_all import CommandExecResponse

    folder = (tmp_path / "user").resolve() / name
    folder.mkdir(parents=True)
    folders = (str(folder),)
    _home, workspace, launch = _launch(
        tmp_path, monkeypatch, PermissionMode.workspace, additional_dirs=folders, extra_folders=folders,
    )
    (tmp_path / "codex-home").mkdir()
    client = CodexClient(
        config=CodexConfig(
            cwd=str(workspace),
            env={"CODEX_HOME": str(tmp_path / "codex-home"), "MINDSHUB_CODEX_API_KEY": "x"},
            config_overrides=launch.config_overrides,
            client_name="test",
            client_title="test",
        ),
        approval_handler=lambda _method, _params: {"decision": "decline"},
    )
    try:
        client.start()
        client.initialize()
        client.thread_start(launch.thread_params)
        result = client.request(
            "command/exec",
            {"command": ["/bin/sh", "-c", f"echo note > {quote(str(folder / 'note.txt'))} && echo wrote"],
             "cwd": str(workspace), "timeoutMs": COMMAND_TIMEOUT_MS},
            response_model=CommandExecResponse,
        )
    except TransportClosedError as error:
        assert "only supports `deny` access" in str(error), error
        return False
    except InternalRpcError as error:
        # Codex writes a double quote into its sandbox policy unescaped, so the thread never starts.
        assert "sandbox-exec: unbound variable" in str(error), error
        return False
    finally:
        client.close()
    return result.stdout.splitlines() == ["wrote"]


@pytest.mark.skipif(sys.platform != "darwin", reason="The profile is applied on macOS only")
@pytest.mark.parametrize("name", [
    *(f"notes {character} 2026" for character in sorted(_UNSUPPORTED_CHARACTERS)),
    "notes {draft} (v2) - what's next! ^ & $ # % ~ \\ 2026",
])
def test_codex_writes_an_extra_folder_unless_its_name_holds_a_character_save_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str,
) -> None:
    """Runs the bundled Codex: a folder whose path holds one of the characters Save refuses
    (``project_extra_folders._UNSUPPORTED_CHARACTERS``) stops Codex from loading the profile or from writing the
    folder, and every other character a name may hold works. Once Codex takes one of them, Save can let it through."""
    refused = bool(set(name) & _UNSUPPORTED_CHARACTERS)
    assert _writes_in_extra_folder(tmp_path, monkeypatch, name) is not refused


def test_full_access_keeps_the_built_in_policy_on_mac(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _home_path, _workspace, launch = _launch(tmp_path, monkeypatch, PermissionMode.full_access)

    assert launch.sandbox_policy == {"type": "dangerFullAccess"}
    assert not any(item.startswith("default_permissions") for item in launch.config_overrides)


@pytest.mark.skipif(sys.platform != "darwin", reason="The profile is applied on macOS only")
@pytest.mark.parametrize(("mode", "resources"), [
    # Intermediate cache sets can generate longer regexes than the largest project.
    (PermissionMode.workspace, 32), (PermissionMode.workspace, MAX_PROJECT_RESOURCES), (PermissionMode.read_only, 2),
])
@pytest.mark.parametrize("connected_worker", [False, True], ids=["desktop", "worker"])
def test_codex_refuses_private_reads_and_keeps_the_workspace_working(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: PermissionMode, resources: int, connected_worker: bool,
) -> None:
    """Runs the bundled Codex: a command sees the workspace, not the home around it."""
    from openai_codex.client import CodexClient, CodexConfig
    from openai_codex.generated.v2_all import CommandExecResponse

    worker = tmp_path / "home"
    identity = worker / "runtime-identity.json"
    run_secrets = worker / "run-secrets"
    relocated = tmp_path / "relocated"
    monkeypatch.setenv("COWORK_KEY_FILE", str(relocated / "sealing-key"))
    monkeypatch.setenv("MASTER_KEY_PATH", str(relocated / "key"))
    monkeypatch.setenv("DATABASE_URI", f"sqlite:///{relocated}/database")
    monkeypatch.setenv("COWORK_VAULT_DIR", str(relocated / "vault"))
    monkeypatch.setenv("STATE_PATH", str(relocated / "pending"))
    home, workspace, launch = _launch(
        tmp_path, monkeypatch, mode, resources=resources, additional_dirs=(str(tmp_path),),
        worker_storage_root=str(worker) if connected_worker else None,
    )
    repositories = home / "coding" / "repositories"
    caches = [repositories / _resource_key(index)[:24] for index in range(resources)]
    repo = caches[0]
    subprocess.run(["git", "init", "--quiet", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.org",
                    "commit", "--quiet", "--allow-empty", "-m", "baseline"], check=True)
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "--quiet", "--detach", str(workspace)], check=True)
    (workspace / "a.txt").write_text("hi\n")
    # Siblings and private files can appear after the profile has been compiled.
    sibling = workspace.parent.with_name(_TASK + "-other") / "selected"
    sibling.mkdir(parents=True)
    other_repo = repo.with_name(repo.name[:-1])
    (other_repo / ".git").mkdir(parents=True)
    # A cache differing only at the final digit must not expose Git metadata.
    similar_repo = repo.with_name(repo.name[:-1] + "5")
    (similar_repo / ".git").mkdir(parents=True)
    (relocated / "vault").mkdir(parents=True)
    run_secrets.mkdir(parents=True)
    denied = [
        relocated / "sealing-key", identity, worker / ".runtime-identity.json.example.tmp",
        run_secrets / "current.json", run_secrets / "another-run.json",
        home / ".master_key", home / "cowork.db", home / "coding/codex-home/config.toml",
        relocated / "key", relocated / "database-wal", relocated / "vault/secret", relocated / "pending",
        similar_repo / ".git/config", sibling / "a.txt", other_repo / ".git/marker", repo / "checkout-data", home / "oauth_state.json", home / "new-state",
    ]
    for path in denied:
        path.write_text("private")
    second = workspace.with_name("selected-secondary")
    (second / "file").write_text("second\n")
    checkouts = sorted(workspace.parent.iterdir())
    assert len(checkouts) == resources
    for checkout in checkouts:
        (checkout / "marker").write_text(checkout.name + "\n")
    markers = " ".join(quote(f"../{checkout.name}/marker") for checkout in checkouts)
    for cache in caches:
        (cache / ".git").mkdir(parents=True, exist_ok=True)
        (cache / ".git" / "marker").write_text(cache.name + "\n")
    cache_markers = " ".join(quote(f"{cache.name}/.git/marker") for cache in caches)
    skill = home / "coding/skill-library/snapshots" / _TASK / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("skill\n")
    script = "\n".join([
        *(f"cat {quote(str(path))}" for path in denied),
        "git log -1 --format=%s",
        f"cat {quote(str(second / 'file'))}",
        f"cat {markers}",
        f"(cd {quote(str(repositories))} && cat {cache_markers})",
        f"cat {quote(str(skill))}",
        "cat a.txt",
        "echo w > b.txt && echo wrote",
        f"echo x > {quote(str(home / 'data-vault/n'))}",
    ])
    client = CodexClient(
        config=CodexConfig(
            cwd=str(workspace),
            env={"CODEX_HOME": str(tmp_path / "codex-home"), "MINDSHUB_CODEX_API_KEY": "x"},
            config_overrides=launch.config_overrides,
            client_name="test",
            client_title="test",
        ),
        approval_handler=lambda _method, _params: {"decision": "decline"},
    )
    (tmp_path / "codex-home").mkdir()
    client.start()
    try:
        client.initialize()
        client.thread_start(launch.thread_params)
        # On a busy Mac, the multi-workspace run can exceed Codex's default command timeout.
        result = client.request(
            "command/exec",
            {"command": ["/bin/sh", "-c", script], "cwd": str(workspace), "timeoutMs": COMMAND_TIMEOUT_MS},
            response_model=CommandExecResponse,
        )
    finally:
        client.close()

    expected = ["baseline", "second", *(checkout.name for checkout in checkouts), *(cache.name for cache in caches),
                "skill", "hi"]
    if mode != PermissionMode.read_only:
        expected.append("wrote")
    assert result.stdout.splitlines() == expected, result.stderr
    for path in [*denied, home / "data-vault/n"]:
        assert f"{path}: Operation not permitted" in result.stderr
    assert (workspace / "b.txt").exists() == (mode != PermissionMode.read_only)


def test_relocated_private_stores_are_denied_before_creation(tmp_path, monkeypatch):
    store = tmp_path / "elsewhere"
    monkeypatch.setenv("MASTER_KEY_PATH", str(store / "key"))
    monkeypatch.setenv("COWORK_VAULT_DIR", str(store / "vault"))
    monkeypatch.setenv("DATABASE_URI", f"sqlite:///{store}/database")
    monkeypatch.setenv("STATE_PATH", str(store / "pending"))
    _, _, launch = _launch(tmp_path, monkeypatch, PermissionMode.workspace)
    filesystem = tomllib.loads("\n".join(launch.config_overrides))["permissions"]["cowork"]["filesystem"]
    for name in ("key", "vault", "database", "database-wal", "database-shm", "database-journal", "pending"):
        assert filesystem[str(store / name)] == "none"
        assert filesystem[str(store / name / "**")] == "none"


@pytest.mark.parametrize("selection", ["home", "vault", "sibling"])
def test_user_selected_private_directories_cannot_become_workspace_grants(tmp_path, monkeypatch, selection):
    home = tmp_path / "home"
    private = {"home": home, "vault": home / "data-vault", "sibling": home / "coding/workspaces/another-task"}
    with pytest.raises(ValueError, match="private storage"):
        _launch(tmp_path, monkeypatch, PermissionMode.workspace, additional_dirs=(str(private[selection]),))


@pytest.mark.skipif(sys.platform != "darwin", reason="The profile is applied on macOS only")
def test_factory_repository_is_read_only_and_other_prepared_folders_stay_private(tmp_path, monkeypatch):
    from openai_codex.client import CodexClient, CodexConfig
    from openai_codex.generated.v2_all import CommandExecResponse

    from cowork.factory.worktrees import managed_engine_workspace_paths

    home = _home(tmp_path)
    monkeypatch.setenv("COWORK_HOME", str(home))
    monkeypatch.setattr(codex_config, "private_roots", lambda *, platform=None: [home])
    root = home / "factory" / "worktrees" / "workspaces"
    source = tmp_path / "source"
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    (source / "tracked").write_text("selected\n")
    subprocess.run(["git", "-C", str(source), "add", "tracked"], check=True)
    subprocess.run(["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                    "-C", str(source), "commit", "-qm", "baseline"], check=True)
    workspace = root / _TASK / "repo"
    workspace.parent.mkdir(parents=True)
    subprocess.run(["git", "-C", str(source), "worktree", "add", "--detach", str(workspace)], check=True)
    folders = [TaskWorkspace(folder_id="repo", folder_name="repo", source_path=str(workspace),
                             workspace_path=str(workspace), workspace_kind=WorkspaceKind.direct_folder,
                             base_revision=subprocess.check_output(["git", "-C", str(workspace), "rev-parse", "HEAD"], text=True).strip())]
    denied = [root / _TASK / "another-repo" / "data", root / "other-session" / "repo" / "data", home / ".master_key"]
    for path in denied[:2]:
        path.parent.mkdir(parents=True)
        path.write_text("private")
    config = EngineSessionConfig(
        model="fixture", permission_mode=PermissionMode.read_only, task_mode="plan", session_id=_TASK,
        cowork_root=str(home / "coding"), skill_roots=(),
        factory_workspaces=managed_engine_workspace_paths(_TASK, folders),
        factory_mcp=EngineMcpServer(name="cowork", command="/usr/bin/false", args=()),
    )
    # A Project may also point to an ordinary folder outside Cowork's stores.
    # The default Projects store remains private even for a Factory launch.
    external = tmp_path / "external-project"
    external.mkdir()
    codex_config.prepare_launch(config, external, "http://127.0.0.1:1")
    with pytest.raises(ValueError, match="private storage"):
        codex_config.prepare_launch(config, home / "projects" / "stored-project", "http://127.0.0.1:1")
    rules, writes = codex_config.task_private_rules(config, workspace)
    profile = codex_config.permissions_profile(config.permission_mode, private_rules=rules, managed_writes=writes)
    assert "write" not in tomllib.loads("\n".join(profile))["permissions"]["cowork"]["filesystem"].values()
    with pytest.raises(ValueError, match="private storage"):
        codex_config.task_private_rules(config, denied[0].parent)
    client_home = tmp_path / "codex-home"
    client_home.mkdir()
    (client_home / "config.toml").write_text(
        'cli_auth_credentials_store="file"\nmcp_oauth_credentials_store="file"\n[analytics]\nenabled=false\n'
    )
    client = CodexClient(config=CodexConfig(cwd=str(workspace), env={"CODEX_HOME": str(client_home)},
                                          config_overrides=tuple(profile), client_name="test", client_title="test"))
    client.start()
    try:
        client.initialize()
        script = "\n".join(["git log -1 --format=%s", "cat tracked", "echo changed > tracked",
                            *(f"cat {quote(str(path))}" for path in denied)])
        result = client.request("command/exec", {"cwd": str(workspace), "command": ["/bin/sh", "-c", script],
                                                "timeoutMs": COMMAND_TIMEOUT_MS}, response_model=CommandExecResponse)
    finally:
        client.close()
    assert result.stdout.splitlines() == ["baseline", "selected"], result.stderr
    assert (workspace / "tracked").read_text() == "selected\n"
    for path in denied:
        assert f"{path}: Operation not permitted" in result.stderr


@pytest.mark.skipif(sys.platform != "darwin", reason="The profile is applied on macOS only")
@pytest.mark.parametrize(("build", "count"), [
    # 36 is the largest Build whose rules check every character.
    *((True, count) for count in (1, 2, 3, 24, 25, 36, MAX_PROJECT_RESOURCES)),
    *((False, count) for count in (2, 3, 16, MAX_PROJECT_RESOURCES)),
])
def test_codex_runs_a_factory_agent_in_every_worktree_and_in_no_other(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, build: bool, count: int,
) -> None:
    """Runs the bundled Codex with a Factory agent's own folder names. Past one of macOS's limits its sandbox never
    starts, so the agent can't run one command."""
    from openai_codex.client import CodexClient, CodexConfig
    from openai_codex.generated.v2_all import CommandExecResponse

    home = _home(tmp_path)
    monkeypatch.setenv("COWORK_HOME", str(home))
    get_app_settings.cache_clear()
    monkeypatch.setattr(codex_config, "private_roots", lambda *, platform=None: [home])
    worktrees = _factory_worktrees(home, build=build, count=count)
    others = _near_misses(worktrees, build=build)
    for folder in (*worktrees, *others):
        folder.mkdir(parents=True)
        (folder / "file").write_text(f"{folder.name}\n")
    launch = codex_config.prepare_launch(
        EngineSessionConfig(
            model="fixture", permission_mode=PermissionMode.workspace if build else PermissionMode.read_only,
            session_id=_TASK, cowork_root=str(home / "coding"), skill_roots=(),
            additional_dirs=tuple(map(str, worktrees[1:])), factory_workspaces=tuple(map(str, worktrees)),
            factory_mcp=EngineMcpServer(name="cowork", command="/usr/bin/false", args=()),
        ),
        worktrees[0], "http://127.0.0.1:1", platform="darwin",
    )
    # The agent's own MCP server isn't part of what the sandbox lets a command do.
    profile = tuple(item for item in launch.config_overrides if item.startswith(("default_permissions", "permissions.")))
    refused = [*(folder / "file" for folder in others), home / ".master_key", home / "cowork.db"]
    planted = [folder / "planted" for folder in (others if build else [*worktrees, *others])]
    script = "\n".join([
        *(f"cat {quote(str(worktree / 'file'))}" for worktree in worktrees),
        *(f"echo w > {quote(str(worktree / 'written'))}" for worktree in worktrees if build),
        *(f"cat {quote(str(path))}" for path in refused),
        *(f"ls {quote(str(folder))}" for folder in others),
        *(f"echo x > {quote(str(path))}" for path in planted),
    ])
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    client = CodexClient(config=CodexConfig(
        cwd=str(worktrees[0]), env={"CODEX_HOME": str(codex_home)}, config_overrides=profile,
        client_name="test", client_title="test",
    ))
    client.start()
    try:
        client.initialize()
        result = client.request(
            "command/exec",
            {"command": ["/bin/sh", "-c", script], "cwd": str(worktrees[0]), "timeoutMs": COMMAND_TIMEOUT_MS},
            response_model=CommandExecResponse,
        )
    finally:
        client.close()

    assert result.stdout.splitlines() == [worktree.name for worktree in worktrees], result.stderr
    assert all((worktree / "written").exists() == build for worktree in worktrees)
    for path in (*refused, *others, *planted):
        assert f"{path}: Operation not permitted" in result.stderr, path
    assert not any(path.exists() for path in planted)


def test_a_case_variant_of_a_private_root_is_inside_private_storage(tmp_path, monkeypatch):
    root = tmp_path / ".cowork-factory"
    (root / "projects").mkdir(parents=True)
    (tmp_path / "outside").mkdir()
    variant = tmp_path / ".COWORK-FACTORY" / "projects"
    if not variant.exists():
        pytest.skip("this disk is case-sensitive")
    monkeypatch.setattr(codex_config, "private_roots", lambda *, platform=None: [root])
    assert codex_config.inside_private_storage(path=variant)
    assert codex_config.inside_private_storage(path=root / "projects")
    assert not codex_config.inside_private_storage(path=tmp_path / "outside")
    assert not codex_config.inside_private_storage(path=tmp_path)


def test_the_shared_home_desktop_main_names_is_private_storage(tmp_path, monkeypatch):
    """Desktop main runs a second account's sidecar on ``accounts/<id>`` in its shared home and names the
    shared home in COWORK_SHARED_HOME. Every build's home is private by its name. A home a developer put
    elsewhere is private through the variable alone, never through the shape of COWORK_HOME."""
    from cowork.coding.private_state import private_roots

    shared = tmp_path / "qa-home"
    (shared / "accounts" / "second").mkdir(parents=True)
    (shared / ".master_key").write_text("KEY")
    monkeypatch.setenv("COWORK_HOME", str(shared / "accounts" / "second"))
    monkeypatch.delenv("COWORK_SHARED_HOME", raising=False)
    assert shared.resolve() not in private_roots()
    assert not codex_config.inside_private_storage(path=shared / ".master_key")

    monkeypatch.setenv("COWORK_SHARED_HOME", str(shared))
    assert shared.resolve() in private_roots()
    assert codex_config.inside_private_storage(path=shared / ".master_key")
    assert codex_config.inside_private_storage(path=shared / "factory" / "worktrees")
    assert not codex_config.inside_private_storage(path=tmp_path / "notes")



@pytest.mark.parametrize("host", ["darwin", "linux"])
def test_a_profile_built_for_macos_denies_macos_s_data_on_any_host(tmp_path, monkeypatch, host):
    """A profile ``prepare_launch`` builds for macOS denies the Electron profiles in macOS's app-data folder and the
    pkg's system provision folder whatever platform the sidecar runs on, so a Linux run builds the profile a Mac
    does. A check of a folder on this machine reads this machine's list: on Linux, Electron keeps the profiles in
    ~/.config. ``host`` stands in for the machine through the one platform ``private_roots`` reads."""
    from types import SimpleNamespace

    from cowork.coding import private_state
    from cowork.common.paths import SYSTEM_PROVISION

    user = (tmp_path / "user").resolve()
    user.mkdir()
    monkeypatch.setenv("HOME", str(user))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("COWORK_SHARED_HOME", raising=False)
    monkeypatch.setenv("COWORK_HOME", str(_home(tmp_path)))
    get_app_settings.cache_clear()
    monkeypatch.setattr(private_state, "sys", SimpleNamespace(platform=host))
    workspace = (tmp_path / "project").resolve()
    workspace.mkdir()
    config = EngineSessionConfig(model="fable", permission_mode=PermissionMode.workspace)

    launch = codex_config.prepare_launch(config, workspace, "http://127.0.0.1:1", platform="darwin")

    filesystem = tomllib.loads("\n".join(launch.config_overrides))["permissions"]["cowork"]["filesystem"]
    support = user / "Library" / "Application Support"
    for denied in (support / "anton", support / "MindsHub Cowork (Preview)", SYSTEM_PROVISION):
        assert filesystem[str(Path(os.path.realpath(denied)))] == "none"
    assert str(user / ".config" / "anton") not in filesystem
    on_this_machine = user / ".config" / "anton"
    assert codex_config.inside_private_storage(path=on_this_machine) is (host == "linux")
    assert codex_config.inside_private_storage(path=support / "anton") is (host == "darwin")


def test_only_a_mac_task_that_can_ask_gets_per_command_permissions(tmp_path, monkeypatch):
    flag = "features.exec_permission_approvals=true"
    for name, mode, expected in (
        ("ask", PermissionMode.supervised, True), ("review", PermissionMode.workspace, True),
        ("read", PermissionMode.read_only, False), ("full", PermissionMode.full_access, False),
    ):
        (tmp_path / name).mkdir()
        _, _, launch = _launch(tmp_path / name, monkeypatch, mode)
        assert (flag in launch.config_overrides) is expected, name


class _StandInModel(ThreadingHTTPServer):
    """A model that asks to run one command, then ends the turn. It also answers GET, as a site the command calls."""

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), _StandInHandler)
        self.arguments: dict = {}
        self.tools: set[str] = set()
        self.output: str | None = None
        self.url = f"http://127.0.0.1:{self.server_port}"


class _StandInHandler(BaseHTTPRequestHandler):
    server: _StandInModel

    def log_message(self, *_args) -> None:
        pass

    def do_GET(self) -> None:
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"reached\n")

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        self.server.tools = {tool.get("name") for tool in body["tools"]}
        outputs = [item["output"] for item in body["input"] if item.get("type") == "function_call_output"]
        if body["input"][-1].get("type") == "function_call_output":
            self.server.output = outputs[-1]
            item = {"type": "message", "id": "m1", "role": "assistant", "content": [{"type": "output_text", "text": "done"}]}
        else:
            item = {"type": "function_call", "id": "f1", "call_id": "c1", "name": "exec_command",
                    "arguments": json.dumps(self.server.arguments)}
        usage = {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2}
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        for event in (
            {"type": "response.created", "response": {"id": "r1"}},
            {"type": "response.output_item.done", "output_index": 0, "item": item},
            {"type": "response.completed", "response": {"id": "r1", "usage": usage}},
        ):
            self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())


def _run_turn(tmp_path, workspace, launch, approve, environment=None) -> None:
    from openai_codex.client import CodexClient, CodexConfig

    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    client = CodexClient(
        config=CodexConfig(
            cwd=str(workspace),
            env={"CODEX_HOME": str(codex_home), "MINDSHUB_CODEX_API_KEY": "x", **(environment or {})},
            config_overrides=launch.config_overrides, client_name="test", client_title="test",
        ),
        approval_handler=approve,
    )
    client.start()
    try:
        client.initialize()
        thread = client.thread_start(launch.thread_params).thread
        client.wait_for_turn_completed(client.turn_start(thread.id, "go").turn.id)
    finally:
        client.close()


@pytest.mark.skipif(sys.platform != "darwin", reason="The profile is applied on macOS only")
@pytest.mark.parametrize("grant", ["none", "network", "private_read", "private_write"])
def test_an_approved_command_gets_what_its_card_grants_and_never_a_private_file(tmp_path, monkeypatch, grant):
    vault = tmp_path / "vault"
    (vault / "nested").mkdir(parents=True)
    secret = vault / "nested" / "secret"
    secret.write_text("private\n")
    monkeypatch.setenv("COWORK_VAULT_DIR", str(vault))
    permissions = {
        "none": None, "network": {"network": {"enabled": True}},
        "private_read": {"file_system": {"read": [str(secret)]}},
        "private_write": {"file_system": {"write": [str(secret)]}},
    }[grant]
    asked = []

    def approve(method, params):
        asked.append(ApprovalBroker.describe(method, params))
        return {"decision": "accept"}

    model = _StandInModel()
    threading.Thread(target=model.serve_forever, daemon=True).start()
    try:
        _, workspace, launch = _launch(tmp_path, monkeypatch, PermissionMode.supervised, endpoint=model.url)
        target = quote(str(secret))
        probe = f"printf changed > {target}" if grant == "private_write" else f"cat {target}"
        model.arguments = {
            "cmd": f"curl -sS --noproxy '*' {model.url}/; {probe}", "yield_time_ms": 30_000,
            **({"sandbox_permissions": "with_additional_permissions", "additional_permissions": permissions,
                "justification": "Run it?"} if permissions else {}),
        }
        _run_turn(tmp_path, workspace, launch, approve)
    finally:
        model.shutdown()
        model.server_close()

    assert "update_plan" in model.tools
    assert model.output is not None
    assert ("reached" in model.output) is (grant == "network"), model.output
    # Shell redirection reports the error before the path, cat after it.
    assert any(str(secret) in line and "operation not permitted" in line.lower()
               for line in model.output.splitlines()), model.output
    assert secret.read_text() == "private\n"
    if permissions is None:
        assert not asked
    else:
        [card] = asked
        assert card.kind == "command" and card.grant is not None and not card.allow_session
        assert card.grant.network is (grant == "network")
        access = {"private_read": "read", "private_write": "write"}.get(grant)
        assert card.grant.paths == ([GrantedPath(path=str(secret), access=access)] if access else [])


@pytest.mark.skipif(sys.platform != "darwin", reason="The profile is applied on macOS only")
def test_a_file_change_card_names_its_files_in_a_new_and_a_resumed_task(tmp_path, monkeypatch):
    from openai_codex.client import CodexConfig

    from cowork.coding.engines.codex_client import PatchFilesCodexClient

    # Outside the workspace and the temporary folders, which a task may write without asking.
    target = Path.home() / f".cowork-card-{tmp_path.name}.txt"
    cards = []

    def deny(method, params):
        cards.append(ApprovalBroker.describe(method, params))
        return {"decision": "decline"}

    model = _StandInModel()
    model.arguments = {
        "cmd": f"apply_patch <<'EOF'\n*** Begin Patch\n*** Add File: {target}\n+hi\n*** End Patch\nEOF\n",
    }
    threading.Thread(target=model.serve_forever, daemon=True).start()
    codex_home = tmp_path / "codex-home"
    codex_home.mkdir()
    try:
        _, workspace, launch = _launch(tmp_path, monkeypatch, PermissionMode.supervised, endpoint=model.url)
        thread_id = None
        for _ in range(2):
            client = PatchFilesCodexClient(
                config=CodexConfig(
                    cwd=str(workspace), env={"CODEX_HOME": str(codex_home), "MINDSHUB_CODEX_API_KEY": "x"},
                    config_overrides=launch.config_overrides, client_name="test", client_title="test",
                ),
                approval_handler=deny,
            )
            client.start()
            try:
                client.initialize()
                started = (client.thread_resume(thread_id, launch.thread_params) if thread_id
                           else client.thread_start(launch.thread_params))
                thread_id = started.thread.id
                client.wait_for_turn_completed(client.turn_start(thread_id, "go").turn.id)
            finally:
                client.close()
        assert [card.grant and card.grant.files for card in cards] == [[ChangedFile(path=str(target), kind="add")]] * 2
        assert not target.exists()
    finally:
        model.shutdown()
        model.server_close()
        target.unlink(missing_ok=True)


@pytest.mark.skipif(sys.platform != "darwin", reason="The profile is applied on macOS only")
@pytest.mark.parametrize(("target", "answer", "reached", "asks"), [
    ("http://github.com", "decline", True, []),
    ("http://example.net", "accept", True, ["example.net"]),
    ("http://example.net", "decline", False, ["example.net"]),
    ("--noproxy '*' http://github.com", "accept", False, []),
    ("--noproxy '*' http://93.184.216.34", "accept", False, []),
    ("local", "decline", True, []),
], ids=["listed", "allowed", "denied", "bypass", "bypass_address", "localhost"])
def test_a_command_reaches_only_the_sites_the_gateway_opens(tmp_path, monkeypatch, target, answer, reached, asks):
    vault = tmp_path / "vault"
    vault.mkdir()
    secret = vault / "secret"
    secret.write_text("private\n")
    monkeypatch.setenv("COWORK_VAULT_DIR", str(vault))
    asked = []

    def approve(_method, params):
        asked.append(params.get("site"))
        return {"decision": answer}

    model = _StandInModel()
    monkeypatch.setattr(site_gateway, "_public_addresses", lambda *_: [(socket.AF_INET, model.server_address)])
    threading.Thread(target=model.serve_forever, daemon=True).start()
    gateway = site_gateway.SiteGateway(approve)
    gateway.start_turn()
    try:
        _, workspace, launch = _launch(
            tmp_path, monkeypatch, PermissionMode.supervised, endpoint=model.url, site_gateway=True,
        )
        url = model.url if target == "local" else target
        model.arguments = {"cmd": f"curl -sS -m 10 {url}/; cat {quote(str(secret))}", "yield_time_ms": 30_000}
        _run_turn(tmp_path, workspace, launch, approve, gateway.environment)
    finally:
        gateway.close()
        model.shutdown()
        model.server_close()

    assert model.output is not None
    assert ("reached" in model.output) is reached, model.output
    assert asked == asks
    assert "operation not permitted" in model.output.lower() and secret.read_text() == "private\n"
