from __future__ import annotations

import os
import re
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlparse

from cowork.coding.contracts import CodingSession, TaskWorkspace, WorkspaceKind
from cowork.coding.git_transport import GitConfigEntry, with_git_config
from cowork.coding.integrations import DeveloperIntegrationService
from cowork.coding.project_models import (
    CodeProject,
    DeliveryPlan,
    DeliveryPlanItem,
    DeliveryRecord,
    DraftPullRequestRequest,
    DraftPullRequestSpec,
)
from cowork.coding.workspace import BLOB_BATCH, GitRunner, WorkspaceError

_REVISION = re.compile(r"^[0-9a-f]{40}([0-9a-f]{24})?$")
# A check that goes past either limit refuses publication. It never approves a prefix of a push.
_MAX_OUTGOING_COMMITS = 4096
_MAX_OUTGOING_COMMIT_BYTES = 16 * 1024 * 1024
_OBJECT_READ = {"GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_NO_LAZY_FETCH": "1"}
_LFS_POINTER = re.compile(
    r"^[0-9a-f]+ blob [0-9]+\nversion https://(?:git-lfs\.github\.com|hawser\.github\.com)/spec/v1\n"
    r"(?:ext-[^\n]+\n)*oid sha256:[0-9a-f]{64}\nsize [0-9]+(?:\n|$)",
    re.MULTILINE,
)
#: The ``http`` settings a push keeps from the user's own Git config. They choose only how Git reaches the host, never
#: which host or which credential the push sends: the proxy; the TLS library, certificate checks and client
#: certificate, which Git for Windows' installer and company setups write there; and the HTTP transport's tuning,
#: such as ``http.version`` set to HTTP/1.1 for a proxy that breaks HTTP/2 streams.
_REACH_SETTINGS = frozenset({
    "http.proxy", "http.proxyauthmethod", "http.proxysslcainfo",
    "http.sslbackend", "http.sslcainfo", "http.sslcapath", "http.schannelcheckrevoke", "http.schannelusesslcainfo",
    "http.sslverify", "http.sslversion", "http.sslcipherlist",
    "http.sslcert", "http.sslkey", "http.sslcertpasswordprotected", "http.sslcerttype", "http.sslkeytype",
    "http.version", "http.postbuffer", "http.lowspeedlimit", "http.lowspeedtime",
})


def _local_git_variables() -> frozenset[str]:
    """Keep inherited Git paths, grafts and command-line config out of the publication repository."""
    from cowork.factory.work_item_branch import REPOSITORY_VARIABLES

    return REPOSITORY_VARIABLES | {"GIT_CONFIG_PARAMETERS", "GIT_CONFIG_COUNT"}


class LfsRefused(WorkspaceError):
    """The commit to publish uses Git LFS, whose file contents a push without the Git LFS hook leaves behind."""


class ProjectDeliveryService:
    """Plan and perform explicit, ordered multi-repository delivery."""

    def __init__(self, git: GitRunner | None = None) -> None:
        self.git = git or GitRunner()

    def plan(
        self,
        session: CodingSession,
        project: CodeProject | None = None,
        integrations: DeveloperIntegrationService | None = None,
    ) -> DeliveryPlan:
        return self.plan_workspaces(
            session.workspaces,
            session.deliveries,
            project,
            integrations,
        )

    def plan_workspaces(
        self,
        workspaces: Sequence[TaskWorkspace],
        deliveries: list[DeliveryRecord],
        project: CodeProject | None = None,
        integrations: DeveloperIntegrationService | None = None,
    ) -> DeliveryPlan:
        """Build review/delivery state where the workspaces actually live."""

        items: list[DeliveryPlanItem] = []
        published = {
            str(item.folder_id): item
            for item in deliveries
            if item.action == "draft_pull_request" and item.status == "published" and item.folder_id
        }
        for workspace in workspaces:
            if workspace.workspace_kind != WorkspaceKind.git_worktree:
                continue
            state = self._state(workspace.workspace_path)
            remote = self.git.run(
                self._path(workspace.workspace_path),
                "remote",
                "get-url",
                "origin",
                check=False,
            ).stdout.strip() or None
            branch = state[0]
            base_branch = workspace.base_branch or self._source_branch(workspace.source_path)
            commits = self._commit_count(workspace.workspace_path, workspace.base_revision)
            existing = published.get(workspace.folder_id)
            pull_request_status = None
            status_error = None
            if existing:
                status, detail = "published", "Draft pull request created"
                if project and integrations and existing.external_url:
                    try:
                        pull_request_status = integrations.pull_request_status(
                            project,
                            existing.external_url,
                            existing.connection_name,
                        )
                    except WorkspaceError as exc:
                        status_error = str(exc)[:2_000]
            elif not branch:
                status, detail = "unavailable", "Check out the task branch before creating its draft pull request"
            elif state[1]:
                status, detail = "needs_commit", "Commit this folder's changes before creating its draft pull request"
            elif commits == 0:
                status, detail = "no_changes", "No committed task changes"
            elif not remote:
                status, detail = "unavailable", "Add an origin remote before creating a draft pull request"
            elif not base_branch:
                status, detail = "unavailable", "The task or base branch could not be determined"
            else:
                status, detail = "ready", ""
            items.append(
                DeliveryPlanItem(
                    folder_id=workspace.folder_id,
                    folder_name=workspace.folder_name,
                    workspace_path=workspace.workspace_path,
                    remote_url=remote,
                    base_branch=base_branch,
                    task_branch=branch,
                    head_revision=state[2],
                    status=status,
                    detail=detail,
                    external_url=existing.external_url if existing else None,
                    connection_name=existing.connection_name if existing else None,
                    pull_request_status=pull_request_status,
                    status_error=status_error,
                )
            )
        integration_statuses = integrations.statuses(project) if project and integrations else []
        return DeliveryPlan(items=items, integrations=integration_statuses)

    def create_draft_pull_requests(
        self,
        session: CodingSession,
        project: CodeProject,
        request: DraftPullRequestRequest,
        integrations: DeveloperIntegrationService,
    ) -> list[DeliveryRecord]:
        if not request.confirmed:
            raise WorkspaceError("Confirm draft pull-request creation before publishing branches")
        records: list[DeliveryRecord] = []
        requested = {item.folder_id: item for item in request.drafts}
        for item in self.plan(session).items:
            if item.status in {"no_changes", "published"}:
                continue
            if requested and item.folder_id not in requested:
                continue
            if item.status != "ready":
                records.append(self._failed(item, item.detail))
                continue
            draft = requested.get(item.folder_id)
            changed = confirmation_mismatch(item, draft)
            if changed:
                records.append(self._failed(item, changed))
                continue
            try:
                push = integrations.git_push_credentials(
                    project,
                    item.remote_url or "",
                    request.connection_name,
                )
                self.push_commit(
                    item.workspace_path,
                    item.head_revision or "",
                    item.task_branch or "",
                    push.remote_url,
                    push.environment,
                )
                external_url = integrations.create_draft_pull_request(
                    project,
                    repository_url=item.remote_url or "",
                    title=draft.title if draft else request.title,
                    body=draft.body if draft else request.body,
                    head=item.task_branch or "",
                    base_branch=item.base_branch or "",
                    connection_name=request.connection_name,
                )
                records.append(
                    DeliveryRecord(
                        provider="github",
                        action="draft_pull_request",
                        target_url=item.remote_url or "",
                        status="published",
                        external_url=external_url,
                        detail="Draft pull request created",
                        folder_id=item.folder_id,
                        folder_name=item.folder_name,
                        base_branch=item.base_branch,
                        task_branch=item.task_branch,
                        connection_name=request.connection_name,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - preserve partial delivery results across repositories.
                records.append(self._failed(item, str(exc)[:2_000]))
        return records

    @contextmanager
    def _publication_repository(
        self, *, workspace_path: str, revision: str, branch: str | None = None,
    ) -> Iterator[Path]:
        """Read the same objects for inspection and delivery, without the task's refs, grafts or Git config."""
        if not _REVISION.fullmatch(revision):
            raise WorkspaceError("The commit to publish could not be determined")
        root = self._path(workspace_path)
        unset = _local_git_variables()
        if branch is not None and self.git.run(
            root, "check-ref-format", "--branch", branch, check=False, unset=unset,
        ).returncode != 0:
            raise WorkspaceError("The task branch name is not a valid Git branch")
        common = self.git.run(root, "rev-parse", "--git-common-dir", unset=unset).stdout.rstrip("\n")
        objects = (root / common).resolve() / "objects"
        if "\n" in str(objects) or "\r" in str(objects):
            raise WorkspaceError("The task's object directory cannot be passed to Git")
        with tempfile.TemporaryDirectory(prefix="cowork-publish-", ignore_cleanup_errors=True) as scratch:
            clean = Path(scratch) / "repository.git"
            clean.mkdir()
            # An empty template keeps hooks from init.templateDir out too.
            self.git.run(
                clean, "init", "--quiet", "--bare", "--template=", ".", unset=unset,
                environment={**_OBJECT_READ, "GIT_DEFAULT_HASH": "sha256" if len(revision) == 64 else "sha1"},
            )
            (clean / "objects" / "info").mkdir(parents=True, exist_ok=True)
            # Git keeps a carriage return as part of the path, so Windows' text mode would hide every object.
            (clean / "objects" / "info" / "alternates").write_text(f"{objects}\n", encoding="utf-8", newline="\n")
            found = self.git.run(
                clean, "cat-file", "-e", f"{revision}^{{commit}}", check=False, unset=unset, environment=_OBJECT_READ,
            )
            if found.returncode != 0:
                raise WorkspaceError("The commit to publish is no longer in the task's repository")
            yield clean

    def check_outgoing_messages(
        self, *, workspace_path: str, revision: str, remote_url: str, environment: dict[str, str],
        check_message: Callable[[str, str], None],
    ) -> None:
        """Run the caller's check on each outgoing commit id and full message without pushing anything."""
        with self._publication_repository(workspace_path=workspace_path, revision=revision) as clean:
            isolated = self._isolated(clean=clean, remote_url=remote_url, environment=environment)
            revisions = self._outgoing_revisions(
                clean=clean, revision=revision, remote_url=remote_url, environment=isolated,
                unset=_local_git_variables() - {"GIT_CONFIG_COUNT"},
            )
            self._check_messages(clean=clean, revisions=revisions, check_message=check_message)

    def push_commit(
        self,
        workspace_path: str,
        revision: str,
        branch: str,
        remote_url: str,
        environment: dict[str, str],
        *,
        auth_in_git_config: bool = False,
        check_message: Callable[[str, str], None] | None = None,
    ) -> None:
        """Push one exact commit to one branch from a repository Cowork owns.

        The push carries the GitHub credential, so it runs outside the task's
        repository: hook managers keep their scripts in the task's files, and
        repository settings (URL rewrites, proxies, credential helpers) could
        send the credential elsewhere. A fresh bare repository borrows the
        task's objects through ``alternates``, so nothing is copied. The user's
        global and system Git config stay out too, except the settings that
        choose how Git reaches the host (``_isolated``), unless
        ``auth_in_git_config`` says the push authenticates with that config
        rather than with ``environment``.
        """
        with self._publication_repository(workspace_path=workspace_path, revision=revision, branch=branch) as clean:
            no_hooks = clean.parent / "no-hooks"
            no_hooks.mkdir()
            isolated = environment if auth_in_git_config else self._isolated(
                clean=clean, remote_url=remote_url, environment=environment,
            )
            # The runtime authenticates through its own config. Desktop sends only the connector's command config.
            unset = frozenset() if auth_in_git_config else _local_git_variables() - {"GIT_CONFIG_COUNT"}
            # Without the pre-push hook Git LFS never uploads file contents,
            # and the branch would land with pointer files in their place.
            attributes = self.git.run(
                clean, "grep", "--quiet", "-e", "filter=lfs", revision, "--", ":(glob)**/.gitattributes",
                check=False, unset=_local_git_variables(), environment=_OBJECT_READ,
            )
            if attributes.returncode not in (0, 1):
                raise WorkspaceError("Could not check Git LFS tracking before publishing")
            revisions = None if attributes.returncode == 0 else self._outgoing_revisions(
                clean=clean, revision=revision, remote_url=remote_url, environment=isolated, unset=unset,
            )
            if revisions is None or self._outgoing_lfs_pointer(clean=clean, revisions=revisions):
                raise LfsRefused(
                    "This repository uses Git LFS, which Code mode can't publish yet. "
                    "Push the task branch yourself, then create the pull request."
                )
            if check_message is not None:
                self._check_messages(clean=clean, revisions=revisions, check_message=check_message)
            self.git.run(
                clean,
                "-c",
                f"core.hooksPath={no_hooks}",
                "push",
                "--no-verify",
                remote_url,
                f"{revision}:refs/heads/{branch}",
                environment=isolated, unset=unset,
            )

    def _isolated(self, *, clean: Path, remote_url: str, environment: dict[str, str]) -> dict[str, str]:
        """``environment`` without the user's global and system Git config. Those files can rewrite the push's URL
        (``url.<base>.insteadOf``), which moves the push off the credential's remote, and add headers, cookies or
        credential helpers. Of the ``http`` settings that apply to ``remote_url``, read as Git reads them, the push
        keeps those that choose only how Git reaches the host (``_REACH_SETTINGS``)."""
        reach: list[GitConfigEntry] = []
        if urlparse(remote_url).scheme == "https":
            found = self.git.run(
                clean, "config", "--null", "--get-urlmatch", "http", remote_url, check=False, unset=_local_git_variables(),
            )
            # 1 means no http setting applies to the URL.
            if found.returncode not in (0, 1):
                raise WorkspaceError("Could not read Git's proxy and certificate settings before publishing")
            settings = (entry.partition("\n") for entry in found.stdout.split("\0") if entry)
            # A key with no ``=`` in the file, which Git reads as true, comes back with no newline and no value. An
            # empty value in the environment reads as false, so it goes back as true.
            reach = [GitConfigEntry(key=key, value=value if separator else "true")
                     for key, separator, value in settings if key in _REACH_SETTINGS]
        return {
            **with_git_config(environment=environment, entries=reach),
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
        }

    def _outgoing_revisions(
        self, *, clean: Path, revision: str, remote_url: str, environment: dict[str, str], unset: frozenset[str],
    ) -> str:
        """Git rev-list input for the pinned commit minus locally traversable heads at this destination."""
        refs = self.git.run(clean, "ls-remote", "--heads", "--", remote_url, environment=environment, unset=unset).stdout
        # Only LF separates records. Other Unicode line breaks are legal inside a ref name and cannot
        # start a second advertised tip, even if the rest of that name is a commit id.
        tips: set[str] = set()
        for line in refs.split("\n"):
            if line:
                tip, _, name = line.partition("\t")
                if not _REVISION.fullmatch(tip) or not name.startswith("refs/heads/"):
                    raise WorkspaceError("Could not read the destination's branches")
                tips.add(tip)
        revisions = [revision]
        if tips:
            known = self.git.run(
                clean, "cat-file", "--batch-check=%(objectname) %(objecttype)", input_text="\n".join(tips) + "\n",
                unset=_local_git_variables(), environment=_OBJECT_READ,
            )
            revisions.extend("^" + line.split()[0] for line in known.stdout.splitlines() if line.endswith(" commit"))
        return "\n".join(revisions) + "\n"

    def _check_messages(
        self, *, clean: Path, revisions: str, check_message: Callable[[str, str], None],
    ) -> None:
        # Walk every parent, including merged branches. Check sizes before asking Git to unpack the messages.
        unset = _local_git_variables()
        commits = self.git.run(
            clean, "--no-replace-objects", "-c", "core.commitGraph=false", "rev-list",
            f"--max-count={_MAX_OUTGOING_COMMITS + 1}", "--stdin", input_text=revisions, unset=unset,
            environment=_OBJECT_READ,
        ).stdout
        ids = commits.splitlines()
        if not ids:
            return
        if len(ids) > _MAX_OUTGOING_COMMITS:
            raise WorkspaceError("Too many outgoing commits to check every message")
        unreadable = "Could not read every outgoing commit message"
        if any(not _REVISION.fullmatch(oid) for oid in ids):
            raise WorkspaceError(unreadable)
        sizes = self.git.run(
            clean, "cat-file", "--batch-check", input_text=commits, unset=unset, environment=_OBJECT_READ,
        ).stdout.splitlines()
        if len(sizes) != len(ids):
            raise WorkspaceError(unreadable)
        total = 0
        for oid, header in zip(ids, sizes, strict=True):
            prefix, _, digits = header.rpartition(" ")
            if prefix != f"{oid} commit" or not re.fullmatch(r"[0-9]{1,20}", digits):
                raise WorkspaceError(unreadable)
            total += int(digits)
            if total > _MAX_OUTGOING_COMMIT_BYTES:
                raise WorkspaceError("The outgoing commits are too large to check every message")

        # Git frames each raw object by byte count. A delimiter in a message cannot hide the rest of that
        # message or the next commit. A binary file preserves those lengths on Windows and avoids lossy decoding.
        with tempfile.TemporaryFile() as raw:
            self.git.run(clean, *BLOB_BATCH, input_text=commits, stdout=raw, unset=unset, environment=_OBJECT_READ)
            raw.seek(0)
            for oid, header in zip(ids, sizes, strict=True):
                if raw.readline(128) != header.encode("ascii") + b"\n":
                    raise WorkspaceError(unreadable)
                size = int(header.rsplit(" ", 1)[1])
                data = raw.read(size)
                if len(data) != size or raw.read(1) != b"\n":
                    raise WorkspaceError(unreadable)
                metadata, separator, message = data.partition(b"\n\n")
                if not separator or b"\0" in data or any(
                    line.startswith(b"encoding ") and line.lower() not in (b"encoding utf8", b"encoding utf-8")
                    for line in metadata.split(b"\n")
                ):
                    raise WorkspaceError(unreadable)
                try:
                    text = message.decode("utf-8")
                except UnicodeDecodeError:
                    raise WorkspaceError(unreadable) from None
                check_message(oid, text)
            if raw.read(1):
                raise WorkspaceError(unreadable)

    def _outgoing_lfs_pointer(self, *, clean: Path, revisions: str) -> bool:
        # Git LFS pointers fit in 1 KiB. Walk all parents, including merged
        # branches, and read only small blobs, in bounded batches.
        unset = _local_git_variables()
        blobs = self.git.run(
            clean, "rev-list", "--objects", "--no-object-names", "--filter-provided-objects", "--filter=object:type=blob",
            "--filter=blob:limit=1025", "--stdin", input_text=revisions, unset=unset, environment=_OBJECT_READ,
        ).stdout.splitlines()
        for start in range(0, len(blobs), 256):
            batch = self.git.run(
                clean, *BLOB_BATCH, input_text="\n".join(blobs[start:start + 256]) + "\n", unset=unset,
                environment=_OBJECT_READ,
            )
            if _LFS_POINTER.search(batch.stdout):
                return True
        return False

    def _state(self, workspace_path: str) -> tuple[str | None, bool, str | None]:
        root = self._path(workspace_path)
        branch = self.git.run(root, "branch", "--show-current", check=False).stdout.strip() or None
        dirty = bool(self.git.run(root, "status", "--porcelain=v1", "--untracked-files=all").stdout.strip())
        head = self.git.run(root, "rev-parse", "--verify", "--quiet", "HEAD", check=False).stdout.strip()
        return branch, dirty, head if _REVISION.fullmatch(head) else None

    def _source_branch(self, source_path: str) -> str | None:
        branch = self.git.run(
            self._path(source_path),
            "symbolic-ref",
            "--short",
            "-q",
            "HEAD",
            check=False,
        ).stdout.strip()
        return branch or None

    def _commit_count(self, workspace_path: str, base_revision: str | None) -> int:
        if not base_revision:
            return 0
        result = self.git.run(
            self._path(workspace_path),
            "rev-list",
            "--count",
            f"{base_revision}..HEAD",
            check=False,
        )
        return int(result.stdout.strip()) if result.returncode == 0 and result.stdout.strip().isdigit() else 0

    @staticmethod
    def _path(value: str) -> Path:
        return Path(value)

    @staticmethod
    def _failed(item: DeliveryPlanItem, detail: str) -> DeliveryRecord:
        return DeliveryRecord(
            provider="github",
            action="draft_pull_request",
            target_url=item.remote_url or item.workspace_path,
            status="failed",
            detail=detail,
            folder_id=item.folder_id,
            folder_name=item.folder_name,
            base_branch=item.base_branch,
            task_branch=item.task_branch,
        )


def confirmation_mismatch(item: DeliveryPlanItem, confirmed: DraftPullRequestSpec | None) -> str | None:
    """Why a folder no longer matches what the person confirmed, if it doesn't."""
    if confirmed is None:
        return None
    pinned = (
        (confirmed.head_revision, item.head_revision),
        (confirmed.base_branch, item.base_branch),
        (confirmed.task_branch, item.task_branch),
        (confirmed.remote_url, item.remote_url),
    )
    if any(expected is not None and expected != current for expected, current in pinned):
        return "This folder changed after you confirmed its draft pull request. Review it and confirm again."
    return None
