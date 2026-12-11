"""Repository memory tiers: the facts agents learned about one repository, shared by every Cowork project."""

import errno
import re
from pathlib import Path
from typing import NamedTuple

from sqlmodel import Session

from cowork.coding.git_transport import is_local_git_source
from cowork.coding.project_models import remote_host
from cowork.common.paths import dir_scandir, opened_subdir_nofollow
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.watched_files import REPOSITORY_KEY_PREFIX
from cowork.factory.work_item_repositories import WorkItemProjectNotFound, project_repository_resources
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.harnesses.memory.registry import MemorySlot
from cowork.harnesses.memory.store import REPOSITORY_TIERS_DIRNAME, GlobalMemoryStore, RepositoryMemoryStore

_HOST = re.compile(r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?")
_SEGMENT = re.compile(r"[a-z0-9_.-]+")
#: A host and a GitLab project under its deepest subgroups fit well within this.
_MAX_PARTS = 24
_MAX_KEY_CHARS = 512


class RepositoryTier(NamedTuple):
    #: The slot-version key, such as ``repo:github.com/mindsdb/cowork-server``.
    key: str
    #: The repository path's last segment, such as ``cowork-server``.
    name: str

    @property
    def path(self) -> str:
        """The key without its prefix: the host, then the repository path."""
        return self.key.removeprefix(REPOSITORY_KEY_PREFIX)

    @property
    def repo(self) -> str:
        """How an agent names the tier to ``memory_read`` and ``memory_propose``: ``owner/path`` on GitHub, and
        ``host/owner/path`` elsewhere."""
        host, _, path = self.path.partition("/")
        return path if host == "github.com" else self.path


def repository_parts(*, path: str) -> tuple[str, ...] | None:
    """The host and path segments of ``host/owner/.../name``, lowercased, or None when one can't name a folder."""
    if len(path) > _MAX_KEY_CHARS:
        return None
    parts = tuple(path.lower().split("/"))
    if not 3 <= len(parts) <= _MAX_PARTS or not _HOST.fullmatch(parts[0]):
        return None
    if any(not _SEGMENT.fullmatch(part) or part in {".", ".."} for part in parts[1:]):
        return None
    return parts


def repository_key(*, host: str, repo: str) -> str | None:
    """``repo:<host>/<path>`` for a work item's ``owner/path`` on ``host``, or None when it names no tier."""
    parts = repository_parts(path=f"{host}/{repo.strip('/').removesuffix('.git')}")
    return REPOSITORY_KEY_PREFIX + "/".join(parts) if parts else None


def tier_of(*, key: str) -> RepositoryTier | None:
    parts = repository_parts(path=key.removeprefix(REPOSITORY_KEY_PREFIX)) if key.startswith(REPOSITORY_KEY_PREFIX) else None
    if parts is None or key != REPOSITORY_KEY_PREFIX + "/".join(parts):
        return None
    return RepositoryTier(key=key, name=parts[-1])


def memory_root() -> Path:
    """The desktop's global memory tier, which holds the repository tiers in ``repositories/``."""
    return GlobalMemoryStore(scope=LOCAL_SCOPE).root


def repository_store(*, key: str) -> RepositoryMemoryStore:
    """The tier's store. Raises ``ValueError`` for a key ``tier_of`` refuses."""
    tier = tier_of(key=key)
    if tier is None:
        raise ValueError("Invalid repository memory key")
    return RepositoryMemoryStore(global_root=memory_root(), parts=tuple(tier.path.split("/")))


def _child_folders(*, root: Path, parts: tuple[str, ...]) -> tuple[list[str], bool] | None:
    """The folders directly inside ``repositories/<parts>`` and whether it holds a regular ``lessons.md``."""
    try:
        with opened_subdir_nofollow(root, REPOSITORY_TIERS_DIRNAME, *parts) as folder, dir_scandir(folder) as entries:
            listed = [(entry.name, entry.is_dir(follow_symlinks=False), entry.is_file(follow_symlinks=False))
                      for entry in entries]
    except OSError as error:
        # A missing folder, or a link planted where a folder should be, holds no tier.
        if error.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
            return None
        raise
    return [name for name, folder, _ in listed if folder], any(name == "lessons.md" and file for name, _, file in listed)


def repository_tier_keys(*, root: Path | None = None) -> list[str]:
    """Every repository tier under the memory root whose folder holds a ``lessons.md``, sorted."""
    root = memory_root() if root is None else root
    keys: list[str] = []
    pending: list[tuple[str, ...]] = [()]
    while pending:
        parts = pending.pop()
        found = _child_folders(root=root, parts=parts)
        if found is None:
            continue
        folders, has_facts = found
        if has_facts and (tier := tier_of(key=REPOSITORY_KEY_PREFIX + "/".join(parts))) is not None:
            keys.append(tier.key)
        if len(parts) < _MAX_PARTS:
            pending.extend((*parts, name) for name in folders
                           if (_HOST if not parts else _SEGMENT).fullmatch(name) and name not in {".", ".."})
    return sorted(keys)


def work_item_repository_tiers(
    *, session: Session, owner_user_id: str, project_id: str, work_item_id: str | None,
) -> list[RepositoryTier]:
    """The tiers of the work item's repositories, in the work item's order.

    Each host comes from the Project's repository resource. A repository the
    Project no longer holds, or one with no remote, has no tier.
    """
    if not work_item_id:
        return []
    try:
        item = get_work_item_in_transaction(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id)
        if item.project_id != project_id:
            return []
        resources = project_repository_resources(session=session, project_id=project_id)
    except (WorkItemNotFound, WorkItemProjectNotFound):
        return []
    tiers: dict[str, RepositoryTier] = {}
    for selected in item.repositories:
        resource = resources.get(selected.resource_id)
        if resource is None or not resource.source_url or is_local_git_source(resource.source_url):
            continue
        key = repository_key(host=remote_host(source_url=resource.source_url), repo=selected.repo)
        if key is not None and (tier := tier_of(key=key)) is not None:
            tiers.setdefault(key, tier)
    return list(tiers.values())


def fact_count(*, tier: RepositoryTier) -> int:
    """The facts the tier's ``lessons.md`` holds, as the launch memory adapter reads the file."""
    from anton.core.memory.hippocampus import _lesson_lines

    content = repository_store(key=tier.key).read(MemorySlot.LESSONS)
    return sum(1 for _, entry in _lesson_lines(content) if entry is not None)


def repository_facts_line(*, tiers: list[RepositoryTier]) -> str:
    """The ``memory.md`` line that names the work item's repositories and how many facts each holds."""
    if not tiers:
        return ""
    counts = ", ".join(f"{tier.repo} ({fact_count(tier=tier)})" for tier in tiers)
    return (f'Repository facts: {counts}. Read them with memory_read (scope "repository", repo as listed here) before '
            "you run checks.")


def matching_tier(*, tiers: list[RepositoryTier], repo: str | None) -> RepositoryTier | None:
    """The tier ``repo`` names, as ``owner/path`` or ``host/owner/path``, case-insensitively. With no ``repo``,
    the work item's only tier."""
    if repo is None:
        return tiers[0] if len(tiers) == 1 else None
    wanted = repo.strip().strip("/").removesuffix(".git").lower()
    for tier in tiers:
        if wanted in (tier.path, tier.path.split("/", 1)[1]):
            return tier
    return None


def repository_hint(*, tiers: list[RepositoryTier]) -> str:
    """What an agent can name as ``repo`` instead, for an ``invalid_argument`` refusal."""
    if not tiers:
        return "your work item has no repository with a remote, so it has no repository facts"
    return "name one of your work item's repositories as repo: " + ", ".join(tier.repo for tier in tiers)
