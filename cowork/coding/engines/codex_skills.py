"""Bind Codex skill exclusions to the skills this app-server actually discovers."""

from __future__ import annotations

import json
import os
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import tomllib

if TYPE_CHECKING:
    from openai_codex.client import CodexClient
    from openai_codex.generated.v2_all import SkillsListResponse

from cowork.coding.engines import codex_config
from cowork.coding.guidance_items import factory_document
from cowork.common.paths import dir_atomic_write, is_child_name, pinned_dir


def extra_skill_roots(configured: Sequence[str] | None) -> list[Path]:
    roots = [Path(path).expanduser() for path in configured or ()]
    if configured is None:
        # Old Code tasks predate task-scoped snapshots.
        code_root = codex_config.legacy_code_skills_root()
        code_root.mkdir(parents=True, exist_ok=True)
        roots.append(code_root)
    user_root = codex_config.user_skills_root()
    if all(user_root.resolve() != root.resolve() for root in roots):
        roots.append(user_root)
    return roots


#: The prefix of a Windows verbatim path, which Rust's ``std::fs::canonicalize`` returns and ``ntpath.realpath``
#: keeps when its input has one, and the form it takes for a network share.
_VERBATIM = "\\\\?\\"
_VERBATIM_UNC = "\\\\?\\UNC\\"


def without_verbatim_prefix(*, path: str) -> str:
    r"""``path`` without a Windows verbatim prefix, so a path Codex reports compares equal to the same path as Python
    resolves it: ``\\?\C:\x`` is ``C:\x``, and ``\\?\UNC\server\share\x`` is ``\\server\share\x``. Any other path is
    returned as it is."""
    if path.startswith(_VERBATIM_UNC):
        return "\\\\" + path[len(_VERBATIM_UNC):]
    if path.startswith(_VERBATIM):
        return path[len(_VERBATIM):]
    return path


def _plain(*, path: Path) -> Path:
    return Path(without_verbatim_prefix(path=str(path)))


def _skill_controls(config: dict) -> list[dict]:
    skills = config.get("skills", {})
    entries = skills.get("config", []) if isinstance(skills, dict) else None
    if not isinstance(entries, list):
        raise ValueError("Expected skills.config to be a list of Codex skill controls")
    for entry in entries:
        if not isinstance(entry, dict) or not isinstance(entry.get("enabled"), bool):
            raise ValueError("Expected a Codex skill control with an enabled flag")
        if any(key in entry and not isinstance(entry[key], str) for key in ("name", "path")):
            raise ValueError("Expected Codex skill selectors to be strings")
    return entries


class NativeSkillPolicy:
    """Apply live exclusions to the task's config and keep its native rollout path stable."""

    def __init__(
        self, home: Path, profile: Path, workspace: Path, allowed: frozenset[Path], *,
        bundled_names: frozenset[str] = frozenset(),
    ) -> None:
        self.workspace = workspace
        self.allowed = frozenset(_plain(path=path) for path in allowed)
        #: A Factory task's bundled skill folders. Codex discovers a ``SKILL.md`` nested inside one, which travels
        #: with the winner's folder but is no skill of the bundle's, so it is hidden.
        self.bundled_folders = frozenset(path.parent for path in self.allowed)
        #: A Factory task's bundled skill names. Codex keeps two skills of one name side by side, so any other
        #: skill it finds under one of these names, as in the user's own Codex skills folder, is hidden.
        self.bundled_names = frozenset(name.casefold() for name in bundled_names)
        self.source_config = home / "config.toml"
        self.hidden: frozenset[Path] = frozenset()
        self._lock = threading.Lock()
        self._retry = False
        profile.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Share history, shell state and installed extensions. The current
        # config is private to this task. Codex's SQLite stores use sqlite_home.
        shared = ["sessions", "archived_sessions", "shell_snapshots", "skills", "rules", "plugins", "memories", "hooks"]
        if sys.platform == "win32":
            shared.extend((".sandbox", ".sandbox-bin", ".sandbox-secrets"))
        for name in shared:
            (home / name).mkdir(mode=0o700, exist_ok=True)
        if sys.platform == "win32":
            # File hardlinks survive deleting or atomically replacing their
            # source. Remember the mappings so an uninstalled file goes away.
            links_file = profile / ".cowork-linked-files.json"
            try:
                previous = json.loads(links_file.read_bytes())
            except FileNotFoundError:
                previous = []
            for name in previous:
                if is_child_name(name) and not (home / name).is_file():
                    (profile / name).unlink(missing_ok=True)
        linked_files = []
        for source in home.iterdir():
            if source.name in ("config.toml", "tmp") or ".sqlite" in source.name:
                continue
            destination = profile / source.name
            if sys.platform == "win32" and source.is_file():
                linked_files.append(source.name)
                if destination.is_file() and not source.samefile(destination):
                    destination.unlink()
            if not os.path.lexists(destination):
                if sys.platform == "win32" and source.is_dir():
                    import _winapi

                    _winapi.CreateJunction(str(source.resolve()), str(destination))
                elif sys.platform == "win32" and source.is_file():
                    os.link(source, destination)
                else:
                    destination.symlink_to(source.absolute(), target_is_directory=source.is_dir())
        base = self._read_base()
        settings = tomllib.loads(base.decode())
        self._controls = _skill_controls(settings)
        self.sqlite_home = settings.get("sqlite_home", str(home))
        # A prior process may have crashed with a different overlay. A new
        # process starts from the current operator settings before discovery.
        with pinned_dir(profile, nofollow_base=True) as directory:
            dir_atomic_write(directory, "config.toml", content=base)
            if sys.platform == "win32":
                dir_atomic_write(directory, links_file.name, content=json.dumps(linked_files).encode())

    def _read_base(self) -> bytes:
        try:
            return self.source_config.read_bytes()
        except FileNotFoundError:
            return b""

    def _hidden(self, *, path: Path, name: str) -> bool:
        try:
            document = _plain(path=_plain(path=path).resolve(strict=True))
            if document in self.allowed:
                return False
            if any(document.is_relative_to(folder) for folder in self.bundled_folders):
                return True
            return name.casefold() in self.bundled_names or factory_document(document)
        except (OSError, RuntimeError, UnicodeError):
            # Native discovery just observed this file. Keep it out of a
            # turn until it can be classified, including a concurrent save.
            return True

    def refresh(self, client: CodexClient) -> SkillsListResponse:
        from openai_codex.generated.v2_all import (
            ConfigWriteResponse,
            SkillsListResponse,
        )

        with self._lock:
            # Only live skill controls are imported here. Every other setting,
            # including Factory's checked connector policy, stays as opened.
            try:
                original = _skill_controls(tomllib.loads(self._read_base().decode()))
            except (OSError, ValueError):
                original = self._controls
            params = {"cwds": [str(self.workspace)], "forceReload": True}
            result = client.request("skills/list", params, response_model=SkillsListResponse)
            found = {(Path(skill.path.root), skill.name) for group in result.data for skill in group.skills}
            hidden = frozenset(path for path, name in found if self._hidden(path=path, name=name))
            if hidden == self.hidden and original == self._controls and not self._retry:
                return result
            # Restoring an unmarked skill must keep the operator's own disabled entry.
            hidden_paths = {str(path) for path in hidden}
            entries = [entry for entry in original if entry.get("path") not in hidden_paths]
            entries.extend({"path": str(path), "enabled": False} for path in sorted(hidden))
            try:
                client.request(
                    "config/batchWrite",
                    {"edits": [{"keyPath": "skills.config", "value": entries, "mergeStrategy": "replace"}],
                     "reloadUserConfig": True},
                    response_model=ConfigWriteResponse,
                )
                result = client.request("skills/list", params, response_model=SkillsListResponse)
            except Exception:
                # A native reload may have partly succeeded. Always reapply
                # the current controls before a subsequent turn can start.
                self._retry = True
                raise
            self._controls = original
            self.hidden = hidden
            self._retry = False
            return result
