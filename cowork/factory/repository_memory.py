"""Repository memory tiers: the facts agents learned about one repository, shared by every Cowork project."""

import errno
import logging
import re
from pathlib import Path
from typing import NamedTuple

from sqlmodel import Session

from cowork.coding.git_transport import is_local_git_source
from cowork.coding.project_models import RepositoryResource, remote_host
from cowork.common.paths import dir_scandir, opened_subdir_nofollow
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.watched_files import REPOSITORY_KEY_PREFIX
from cowork.harnesses.memory.registry import MemorySlot
from cowork.harnesses.memory.store import REPOSITORY_TIERS_DIRNAME, GlobalMemoryStore, RepositoryMemoryStore

logger = logging.getLogger(__name__)
_HOST = re.compile(r"[a-z0-9](?:[a-z0-9.-]*[a-z0-9])?")
#: A forge's www host names the same repositories as its bare host, as ``repository_identity`` reads it.
_BARE_HOSTS = {"www.github.com": "github.com", "www.gitlab.com": "gitlab.com", "www.bitbucket.org": "bitbucket.org"}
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
    host = host.lower()
    parts = repository_parts(path=f"{_BARE_HOSTS.get(host, host)}/{repo.strip('/').lower().removesuffix('.git')}")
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
        # A folder this account can't read, such as one another user owns, hides only itself.
        if error.errno in (errno.EACCES, errno.EPERM):
            logger.warning("Skipping an unreadable repository memory folder", extra={"folder": "/".join(parts)})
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


def resource_tier(*, resource: RepositoryResource | None, repo: str) -> RepositoryTier | None:
    """The tier of a work item's ``owner/path`` on the host of the Project's ``resource``. None when the Project no
    longer holds the repository, when it has no remote, when its path can't name a folder, or when the Project's
    remote now names another path, so an edited remote never joins the work item's path to a new host."""
    if resource is None or not resource.source_url or is_local_git_source(resource.source_url):
        return None
    host = remote_host(source_url=resource.source_url)
    key = repository_key(host=host, repo=repo)
    if key is None or key != repository_key(host=host, repo=resource.repository or ""):
        return None
    return tier_of(key=key)


def work_item_repository_tiers(
    *, session: Session, owner_user_id: str, project_id: str, work_item_id: str | None,
) -> list[RepositoryTier]:
    """The tiers each repository's ``tier_key`` names, in the work item's order, so memory reads and writes use
    the key the work item's record shows."""
    # work_items imports this module to build each tier_key, so this import waits for the call.
    from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction

    if not work_item_id:
        return []
    try:
        item = get_work_item_in_transaction(session=session, owner_user_id=owner_user_id, work_item_id=work_item_id)
    except WorkItemNotFound:
        return []
    if item.project_id != project_id:
        return []
    tiers: dict[str, RepositoryTier] = {}
    for selected in item.repositories:
        tier = tier_of(key=REPOSITORY_KEY_PREFIX + selected.tier_key) if selected.tier_key is not None else None
        if tier is not None:
            tiers.setdefault(tier.key, tier)
    return list(tiers.values())


def fact_count(*, tier: RepositoryTier) -> int:
    """The facts the tier's ``lessons.md`` holds, as the launch memory adapter reads the file, each counted once as
    Memories lists it. A file that isn't UTF-8 counts none, as the adapter skips such a slot."""
    # memory_versions and repository_facts import launch_memory, which imports this module.
    from cowork.factory.memory_versions import entry_texts
    from cowork.factory.repository_facts import fact_id

    try:
        content = repository_store(key=tier.key).read(MemorySlot.LESSONS)
    except UnicodeDecodeError:
        logger.warning("Skipping repository facts with invalid UTF-8", extra={"key": tier.key})
        return 0
    return len({fact_id(text) for text in entry_texts(markdown=content, slot=MemorySlot.LESSONS.value)})


def repository_facts_line(*, tiers: list[RepositoryTier]) -> str:
    """The ``memory.md`` line that names the work item's repositories and how many facts each holds."""
    if not tiers:
        return ""
    counts = ", ".join(f"{tier.repo} ({fact_count(tier=tier)})" for tier in tiers)
    # The line names no time to read them: each agent's skill does, and a Review reads them after its findings.
    return f'Repository facts: {counts}. memory_read reads them (scope "repository", repo as listed here).'


def matching_tier(*, tiers: list[RepositoryTier], repo: str | None) -> RepositoryTier | None:
    """The tier ``repo`` names, case-insensitively: first the name memory.md and the hint give it (``repo``) or
    its ``host/owner/path``, then a host-less ``owner/path`` that only one tier has. With no ``repo``, the work
    item's only tier."""
    if repo is None:
        return tiers[0] if len(tiers) == 1 else None
    wanted = repo.strip().strip("/").lower().removesuffix(".git")
    for tier in tiers:
        if wanted in (tier.repo, tier.path):
            return tier
    # Two tiers on hosts other than GitHub can share a host-less path, which then names neither.
    hostless = [tier for tier in tiers if tier.path.split("/", 1)[1] == wanted]
    return hostless[0] if len(hostless) == 1 else None


def repository_hint(*, tiers: list[RepositoryTier]) -> str:
    """What an agent can name as ``repo`` instead, for an ``invalid_argument`` refusal."""
    if not tiers:
        return "your work item has no repository whose remote can name a facts folder, so it has no repository facts"
    return "name one of your work item's repositories as repo: " + ", ".join(tier.repo for tier in tiers)
