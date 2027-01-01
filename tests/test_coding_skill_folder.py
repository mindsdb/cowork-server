"""A folder source's own folder: its status, and the read and write of a team skill's files in it
(``cowork.coding.skill_folder``), through the coding router's routes."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import stat
import subprocess
import uuid
from pathlib import Path
from typing import NamedTuple

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cowork import app_secret
from cowork.api.v1.endpoints import coding
from cowork.api.v1.router import api_router
from cowork.coding import skill_folder
from cowork.coding.contracts import SessionCreateRequest, SessionStatus
from cowork.coding.project_models import ProjectCreateRequest, ProjectFolder
from cowork.coding.service import CodingService
from cowork.coding.skill_folder import UNCOMMITTED_MAX, TeamSkillFolders
from cowork.coding.skill_folder_contract import (
    SKILL_FOLDER_REFUSAL_STATUS,
    SkillFolderRefusal,
    SkillFolderRefused,
)
from cowork.coding.skill_layers import SkillLayers, TeamLayerSource, layer_candidates
from cowork.coding.skill_library import MAX_DOCUMENT_BYTES, ReadableFile, readable_files
from cowork.coding.skill_models import TeamSkillFolderWrite, TeamSkillSource
from cowork.coding.workspace import WorkspaceError
from cowork.common.settings.app_settings import get_app_settings
from tests._launch_handoff import PROOF
from tests.support.coding.service_fakes import CREDS, FakeEngine, service_with, wait_for_status
from tests.test_coding_skill_library import GitSpy, add_skill, git, repository

pytestmark = pytest.mark.usefixtures("desktop_project_catalogue")

SKILL = "skills/review/SKILL.md"
WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF}
STATUS = "/api/v1/coding/skills/sources/{source_id}/folder"
FOLDER = "/api/v1/coding/skills/library/folder"


class Team(NamedTuple):
    service: CodingService
    source_id: str
    repo: Path
    branch: str

    @property
    def item_id(self) -> str:
        return f"{self.source_id}:{SKILL}"

    @property
    def folders(self) -> TeamSkillFolders:
        return TeamSkillFolders(self.service.skill_library)

    def skill_file(self, path: str = "SKILL.md") -> Path:
        return self.repo / "skills" / "review" / path

    def applied_revision(self) -> str:
        return self.service.skill_library.store.get(self.source_id).applied_revision

    def clone(self) -> Path:
        return self.service.skill_library.cache_for(self.source_id)[1]


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def tree_bytes(repo: Path) -> dict[str, bytes]:
    """Every file under ``repo`` outside ``.git``, with its bytes."""
    return {
        path.relative_to(repo).as_posix(): path.read_bytes()
        for path in repo.rglob("*")
        if path.is_file() and not path.is_symlink() and ".git" not in path.relative_to(repo).parts
    }


@pytest.fixture
def team(tmp_path: Path) -> Team:
    """A folder source whose review skill holds a reference and an executable script, beside team instructions."""
    repo = repository(tmp_path, "team-skills")
    add_skill(repo, "Review version one.")
    (repo / "skills" / "review" / "references").mkdir()
    (repo / "skills" / "review" / "references" / "lint.md").write_text("Lint first.\n", encoding="utf-8")
    script = repo / "skills" / "review" / "run.sh"
    script.write_text("#!/bin/sh\necho review\n", encoding="utf-8")
    script.chmod(0o755)
    (repo / "AGENTS.md").write_text("Team instructions.\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "references")
    branch = git(repo, "branch", "--show-current")
    service = service_with(tmp_path / "coding", FakeEngine())
    source = service.skill_library.add(str(repo), branch, "Team standards")
    return Team(service=service, source_id=source.id, repo=repo, branch=branch)


@pytest.fixture
def api(team: Team, monkeypatch, handoff_held):
    """The coding routes from a loopback window, over ``team``'s service."""
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    get_app_settings.cache_clear()
    monkeypatch.setattr(coding, "_service", lambda: team.service)
    app = FastAPI()
    app.include_router(api_router)
    with TestClient(app, client=("127.0.0.1", 12345)) as client:
        yield client
    get_app_settings.cache_clear()


def refused(response, refusal: SkillFolderRefusal) -> None:
    assert (response.status_code, response.headers.get("X-MindsHub-Error-Code")) == (
        SKILL_FOLDER_REFUSAL_STATUS[refusal], refusal.value,
    ), response.text


def write_body(team: Team, *, path: str = "SKILL.md", content: str = "Edited.\n", base: str | None = None) -> dict:
    if base is None:
        target = team.skill_file(path)
        base = sha(target.read_bytes()) if target.is_file() else "0" * 64
    return {"item_id": team.item_id, "path": path, "content": content, "base_sha256": base}


# ── the source's kind ──────────────────────────────────────────────────────────


def test_the_listing_names_a_folder_source_and_a_git_url_source(team: Team) -> None:
    git_url = git_url_source(team)
    kinds = {source.id: source.kind for source in team.service.skill_library.list().sources}
    assert kinds == {team.source_id: "folder", git_url: "git"}


def git_url_source(team: Team) -> str:
    """A Git URL source in the catalog, with no clone, as one added from a remote repository whose clone went."""
    source_id = str(uuid.uuid4())
    library = team.service.skill_library
    library.store.create(TeamSkillSource(
        id=source_id, name="Remote standards", repository="https://example.invalid/team/skills.git", branch="main",
        applied_revision="a" * 40, available_revision="a" * 40, cache_path=str(library.caches / source_id),
    ))
    return source_id


# ── the folder's status ────────────────────────────────────────────────────────


def test_a_clean_folder_on_the_source_branch(api, team: Team) -> None:
    answer = api.get(STATUS.format(source_id=team.source_id))
    assert answer.status_code == 200, answer.text
    assert answer.json() == {
        "source_id": team.source_id, "branch": team.branch, "on_source_branch": True,
        "uncommitted": [], "uncommitted_count": 0, "unapplied_commit": False,
    }


def test_uncommitted_edits_staged_unstaged_and_untracked_under_a_team_skill(team: Team) -> None:
    team.skill_file().write_text("Edited.\n", encoding="utf-8")
    team.skill_file("references/lint.md").write_text("Staged.\n", encoding="utf-8")
    git(team.repo, "add", "skills/review/references/lint.md")
    team.skill_file("draft.md").write_text("Untracked.\n", encoding="utf-8")
    # Changes outside the team skill folders don't count.
    (team.repo / "README.md").write_text("Elsewhere.\n", encoding="utf-8")
    (team.repo / "notes.md").write_text("Elsewhere.\n", encoding="utf-8")

    status = team.folders.status(team.source_id)

    assert status.uncommitted == [
        "skills/review/SKILL.md", "skills/review/draft.md", "skills/review/references/lint.md",
    ]
    assert (status.uncommitted_count, status.unapplied_commit, status.on_source_branch) == (3, False, True)


def test_an_untracked_file_alone_counts_and_the_list_stops_at_its_cap(team: Team) -> None:
    untracked = team.repo / "skills" / "review" / "drafts"
    untracked.mkdir()
    for index in range(UNCOMMITTED_MAX + 10):
        (untracked / f"draft-{index:03}.md").write_text("Untracked.\n", encoding="utf-8")

    status = team.folders.status(team.source_id)

    assert status.uncommitted_count == UNCOMMITTED_MAX + 10
    assert status.uncommitted == [f"skills/review/drafts/draft-{index:03}.md" for index in range(UNCOMMITTED_MAX)]


def test_a_commit_past_the_applied_revision_is_an_update_available(team: Team) -> None:
    add_skill(team.repo, "Review version two.")

    status = team.folders.status(team.source_id)

    assert (status.unapplied_commit, status.uncommitted, status.branch) == (True, [], team.branch)
    team.service.skill_library.refresh(team.source_id)
    team.service.skill_library.apply_update(team.source_id)
    assert team.folders.status(team.source_id).unapplied_commit is False


def test_another_branch_checked_out(team: Team) -> None:
    git(team.repo, "switch", "-c", "experiment")
    add_skill(team.repo, "Review on a side branch.")

    status = team.folders.status(team.source_id)

    # Apply takes commits on the source's branch only, which hasn't moved.
    assert (status.branch, status.on_source_branch, status.unapplied_commit) == ("experiment", False, False)
    # A source branch the folder no longer holds names no commit to apply.
    git(team.repo, "branch", "-D", team.branch)
    assert team.folders.status(team.source_id).unapplied_commit is False


def test_a_detached_head(team: Team) -> None:
    git(team.repo, "switch", "--detach", "HEAD")

    status = team.folders.status(team.source_id)

    assert (status.branch, status.on_source_branch) == (None, False)


def test_a_folder_that_keeps_its_refs_in_the_reftable_format_reads_its_branch_from_git(tmp_path: Path) -> None:
    repo = tmp_path / "reftable-skills"
    repo.mkdir()
    git(repo, "init", "--ref-format=reftable")
    git(repo, "config", "user.email", "cowork@example.invalid")
    git(repo, "config", "user.name", "Cowork Test")
    git(repo, "config", "maintenance.auto", "false")
    add_skill(repo, "Review version one.")
    branch = git(repo, "branch", "--show-current")
    service = service_with(tmp_path / "coding", FakeEngine())
    source = service.skill_library.add(str(repo), branch, "Reftable standards")

    status = TeamSkillFolders(service.skill_library).status(source.id)

    assert (status.branch, status.on_source_branch) == (branch, True)


class FailingGit(GitSpy):
    """Git that fails as it does in a broken repository (exit 128) for the commands ``failing`` names."""

    def __init__(self, *failing: str) -> None:
        super().__init__()
        self.failing = frozenset(failing)

    def run(self, cwd: Path, *args: str, **kwargs):
        if args[0] in self.failing:
            self.calls.append(args)
            return subprocess.CompletedProcess(["git", *args], 128, "", "fatal: bad object\n")
        return super().run(cwd, *args, **kwargs)


def test_a_branch_read_git_could_not_make_is_no_answer(api, team: Team, monkeypatch) -> None:
    """Git's 1 means "no such branch" or "detached"; any other failure refuses with its code and Git's message, so
    the page never shows a folder with no update, or a detached one, on a read that didn't happen."""
    add_skill(team.repo, "Review version two.")
    team.service.skill_library.git = FailingGit("rev-parse")
    answer = api.get(STATUS.format(source_id=team.source_id))
    refused(answer, SkillFolderRefusal.FOLDER_GIT_UNREADABLE)
    assert answer.json()["detail"] == "fatal: bad object"

    def unreadable(*, folder: Path):
        raise skill_folder.CheckoutUnreadable("the checkout's git files can't be read")

    monkeypatch.setattr(skill_folder, "checkout_head", unreadable)
    team.service.skill_library.git = FailingGit("symbolic-ref")
    answer = api.get(STATUS.format(source_id=team.source_id))
    refused(answer, SkillFolderRefusal.FOLDER_GIT_UNREADABLE)
    assert answer.json()["detail"] == "fatal: bad object"


def test_an_uncommitted_read_git_could_not_make_is_no_answer(api, team: Team) -> None:
    """A failed ``git status`` never reads as a folder with nothing uncommitted."""
    team.skill_file().write_text("An edit.\n", encoding="utf-8")
    team.service.skill_library.git = FailingGit("status")
    answer = api.get(STATUS.format(source_id=team.source_id))
    refused(answer, SkillFolderRefusal.FOLDER_GIT_UNREADABLE)
    assert answer.json()["detail"] == "fatal: bad object"


class UnstartableGit(GitSpy):
    """Git that the runner can't start or finish for the commands ``failing`` names, as when it times out."""

    def __init__(self, *failing: str) -> None:
        super().__init__()
        self.failing = frozenset(failing)

    def run(self, cwd: Path, *args: str, **kwargs):
        if args[0] in self.failing:
            raise WorkspaceError("Git timed out reading https://cowork:hunter2@example.invalid/team.git")
        return super().run(cwd, *args, **kwargs)


@pytest.mark.parametrize("command", ["status", "rev-parse", "cat-file"])
def test_a_status_read_git_could_not_start_or_finish_answers_its_code_redacted(
    api, team: Team, command: str,
) -> None:
    """The runner's own failure refuses as a Git read the status couldn't make, and the detail keeps out a
    credential Git's message names, as the router's answer for any other Git failure does."""
    team.service.skill_library.git = UnstartableGit(command)
    answer = api.get(STATUS.format(source_id=team.source_id))
    refused(answer, SkillFolderRefusal.FOLDER_GIT_UNREADABLE)
    assert "Git timed out" in answer.json()["detail"]
    assert "hunter2" not in answer.json()["detail"]


def test_a_source_with_no_team_skill_has_nothing_uncommitted(tmp_path: Path) -> None:
    """With no skill folder to name, the status reads nothing, rather than the whole repository."""
    repo = repository(tmp_path, "instructions-only")
    (repo / "AGENTS.md").write_text("Team instructions.\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "instructions")
    (repo / "AGENTS.md").write_text("Edited.\n", encoding="utf-8")
    service = service_with(tmp_path / "coding", FakeEngine())
    source = service.skill_library.add(str(repo), git(repo, "branch", "--show-current"), "Instructions")

    status = TeamSkillFolders(service.skill_library).status(source.id)

    assert (status.uncommitted, status.uncommitted_count) == ([], 0)


def test_git_reads_the_sources_folder_whatever_the_environment_points_it_at(team: Team, tmp_path: Path, monkeypatch) -> None:
    other = repository(tmp_path, "other")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    team.skill_file().write_text("Edited.\n", encoding="utf-8")

    status = team.folders.status(team.source_id)

    assert (status.branch, status.uncommitted) == (team.branch, [SKILL])


def test_the_status_read_leaves_the_folders_index_as_it_was(team: Team) -> None:
    """``git status`` refreshes a stale index entry and writes the index back when it may take the index's lock.
    A tracked file whose times moved, with its bytes unchanged, makes the entry stale."""
    stamp = team.skill_file().stat().st_mtime_ns + 5_000_000_000
    os.utime(team.skill_file(), ns=(stamp, stamp))
    index = team.repo / ".git" / "index"
    before = (index.read_bytes(), index.stat().st_mtime_ns)

    team.folders.status(team.source_id)

    assert (index.read_bytes(), index.stat().st_mtime_ns) == before


# ── the folder's files ─────────────────────────────────────────────────────────


def test_the_read_lists_the_working_trees_files_not_the_clones(api, team: Team) -> None:
    team.skill_file().write_text("Edited, not committed.\n", encoding="utf-8")
    team.skill_file("draft.md").write_text("A new file.\n", encoding="utf-8")
    team.skill_file("image.bin").write_bytes(b"\x89PNG\x00\x00")
    team.skill_file(".notes.md").write_text("Hidden.\n", encoding="utf-8")

    answer = api.get(FOLDER, params={"itemId": team.item_id})

    assert answer.status_code == 200, answer.text
    document = answer.json()
    assert [file["path"] for file in document["files"]] == ["SKILL.md", "draft.md", "references/lint.md", "run.sh"]
    assert {file["path"]: (file["size"], file["sha256"]) for file in document["files"]}["draft.md"] == (
        len(b"A new file.\n"), sha(b"A new file.\n"),
    )
    assert (document["item_id"], document["source_id"], document["skill_path"]) == (
        team.item_id, team.source_id, "skills/review",
    )
    assert (document["selected_path"], document["content"]) == ("SKILL.md", "Edited, not committed.\n")
    assert document["sha256"] == sha(team.skill_file().read_bytes())
    assert not (team.clone() / "skills" / "review" / "draft.md").exists()
    assert "Review version one." in (team.clone() / SKILL).read_text(encoding="utf-8")

    reference = api.get(FOLDER, params={"itemId": team.item_id, "path": "references/lint.md"})
    assert (reference.json()["selected_path"], reference.json()["content"]) == ("references/lint.md", "Lint first.\n")


def test_a_write_changes_only_that_file_keeps_crlf_and_the_files_mode(api, team: Team) -> None:
    before = tree_bytes(team.repo)
    content = "#!/bin/sh\r\necho reviewed\r\n"

    answer = api.put(FOLDER, json=write_body(team, path="run.sh", content=content), headers=WINDOW)

    assert answer.status_code == 200, answer.text
    assert (answer.json()["selected_path"], answer.json()["content"]) == ("run.sh", content)
    assert answer.json()["sha256"] == sha(content.encode("utf-8"))
    after = tree_bytes(team.repo)
    assert after.pop("skills/review/run.sh") == content.encode("utf-8")
    before.pop("skills/review/run.sh")
    assert after == before
    assert stat.S_IMODE(team.skill_file("run.sh").stat().st_mode) == 0o755
    assert team.folders.status(team.source_id).uncommitted == ["skills/review/run.sh"]


def test_the_folder_routes_run_no_git_command_that_writes(team: Team) -> None:
    spy = GitSpy()
    team.service.skill_library.git = spy
    folders = TeamSkillFolders(team.service.skill_library)

    folders.status(team.source_id)
    document = folders.read(team.item_id)
    folders.write(TeamSkillFolderWrite(
        item_id=team.item_id, path="SKILL.md", content="Edited.\n", base_sha256=document.sha256,
    ))

    # ls-files and check-attr run only where Git LFS is configured, as on CI: they ask whether the checkout
    # tracks LFS files, and neither runs a filter (GitWorkspace._tracks_lfs_files).
    assert {call[0] for call in spy.calls} <= {
        "cat-file", "check-attr", "config", "ls-files", "rev-parse", "status", "symbolic-ref",
    }


def test_the_write_asks_for_the_window_proof(api, team: Team) -> None:
    before = team.skill_file().read_bytes()
    for headers in ({}, {app_secret.WINDOW_PROOF_HEADER: "12" * 32}):
        answer = api.put(FOLDER, json=write_body(team), headers=headers)
        assert (answer.status_code, answer.json()["detail"]) == (403, "window_proof_required")
        assert team.skill_file().read_bytes() == before
    assert api.put(FOLDER, json=write_body(team), headers=WINDOW).status_code == 200


def test_an_edit_reaches_agents_only_after_a_commit_refresh_and_apply(team: Team, tmp_path: Path) -> None:
    """The clone and the team layer keep the applied revision while the folder holds the edit, and a task's snapshot
    holds the old text, until the edit is committed on the source's branch and the source is refreshed and applied."""
    service = team.service
    product = repository(tmp_path, "product")
    project = service.projects.create(ProjectCreateRequest(
        name="Product", folders=[ProjectFolder(id="product", name="Product", path=str(product))],
        default_engine_id="fake", default_model="fake-model",
    ))
    service.skill_library.set_project_items(project.id, team.source_id, [SKILL])
    applied = team.applied_revision()

    def team_layer() -> tuple[str | None, str]:
        source, cache = service.skill_library.cache_for(team.source_id)
        layers = SkillLayers(team=(TeamLayerSource(
            source_id=source.id, name=source.name, applied_revision=source.applied_revision, cache=cache,
            enabled_paths=frozenset({SKILL}),
        ),))
        [candidate] = layer_candidates(name="review", layers=layers, built_in=None)
        return candidate.version, candidate.document.decode("utf-8")

    def snapshot_text() -> str:
        task = service.create_session(SessionCreateRequest(project_id=project.id, prompt="Review"), CREDS, "fake",
                                      "fake-model")
        wait_for_status(service, task.id, SessionStatus.completed)
        root = Path(service.get_session(task.id).skill_roots[0])
        return (root / "review" / "SKILL.md").read_text(encoding="utf-8")

    edited = team.skill_file().read_text(encoding="utf-8").replace("Review version one.", "Review version two.")
    document = team.folders.read(team.item_id)
    team.folders.write(TeamSkillFolderWrite(
        item_id=team.item_id, path="SKILL.md", content=edited, base_sha256=document.sha256,
    ))

    assert team.applied_revision() == applied
    assert git(team.clone(), "rev-parse", "HEAD") == applied
    assert "Review version one." in (team.clone() / SKILL).read_text(encoding="utf-8")
    version, text = team_layer()
    assert version == applied and "Review version one." in text
    assert "Review version one." in snapshot_text()

    git(team.repo, "commit", "-am", "Review version two.")
    assert "Review version one." in snapshot_text()
    service.skill_library.refresh(team.source_id)
    service.skill_library.apply_update(team.source_id)

    assert team.applied_revision() == git(team.repo, "rev-parse", "HEAD") != applied
    version, text = team_layer()
    assert version == team.applied_revision() and "Review version two." in text
    assert "Review version two." in snapshot_text()


# ── refusals ───────────────────────────────────────────────────────────────────


def test_a_git_url_source_has_no_folder(api, team: Team) -> None:
    source_id = git_url_source(team)
    refused(api.get(STATUS.format(source_id=source_id)), SkillFolderRefusal.SOURCE_NOT_FOLDER)
    refused(api.get(FOLDER, params={"itemId": f"{source_id}:{SKILL}"}), SkillFolderRefusal.SOURCE_NOT_FOLDER)
    body = {**write_body(team), "item_id": f"{source_id}:{SKILL}"}
    refused(api.put(FOLDER, json=body, headers=WINDOW), SkillFolderRefusal.SOURCE_NOT_FOLDER)


def test_an_unknown_source_and_items_that_are_no_team_skill(api, team: Team) -> None:
    refused(api.get(STATUS.format(source_id=str(uuid.uuid4()))), SkillFolderRefusal.SOURCE_NOT_FOUND)
    for item_id in (
        f"{uuid.uuid4()}:{SKILL}", f"{team.source_id}:AGENTS.md", f"{team.source_id}:skills/missing/SKILL.md",
        "personal:review", team.source_id, f"../{team.source_id}:{SKILL}", f"{team.source_id}/..:{SKILL}",
    ):
        refused(api.get(FOLDER, params={"itemId": item_id}), SkillFolderRefusal.ITEM_NOT_FOUND)
    body = {**write_body(team), "item_id": f"{team.source_id}:AGENTS.md"}
    refused(api.put(FOLDER, json=body, headers=WINDOW), SkillFolderRefusal.ITEM_NOT_FOUND)
    assert (team.repo / "AGENTS.md").read_text(encoding="utf-8") == "Team instructions.\n"


def test_a_folder_that_is_gone(api, team: Team) -> None:
    body = write_body(team)
    shutil.rmtree(team.repo)
    refused(api.get(STATUS.format(source_id=team.source_id)), SkillFolderRefusal.FOLDER_UNAVAILABLE)
    refused(api.get(FOLDER, params={"itemId": team.item_id}), SkillFolderRefusal.FOLDER_UNAVAILABLE)
    refused(api.put(FOLDER, json=body, headers=WINDOW), SkillFolderRefusal.FOLDER_UNAVAILABLE)
    assert not team.repo.exists()


def test_a_folder_source_whose_clone_is_gone(api, team: Team) -> None:
    """The folder is still there, but Cowork's clone, where the source's team skills are found, went: the person
    reconnects the source in Project settings."""
    body = write_body(team)
    before = team.skill_file().read_bytes()
    shutil.rmtree(team.clone())

    refused(api.get(STATUS.format(source_id=team.source_id)), SkillFolderRefusal.SOURCE_UNAVAILABLE)
    refused(api.get(FOLDER, params={"itemId": team.item_id}), SkillFolderRefusal.SOURCE_UNAVAILABLE)
    refused(api.put(FOLDER, json=body, headers=WINDOW), SkillFolderRefusal.SOURCE_UNAVAILABLE)
    assert team.skill_file().read_bytes() == before


def test_a_source_removed_while_the_routes_read_it(api, team: Team, monkeypatch) -> None:
    """The source is in the catalog when the route looks it up and gone when it reads the source's clone: the route
    answers no such source, as it would have a moment later."""
    body = write_body(team)
    before = team.skill_file().read_bytes()

    def removed(source_id: str):
        raise KeyError(source_id)

    monkeypatch.setattr(team.service.skill_library, "cache_for", removed)
    refused(api.get(STATUS.format(source_id=team.source_id)), SkillFolderRefusal.SOURCE_NOT_FOUND)
    refused(api.get(FOLDER, params={"itemId": team.item_id}), SkillFolderRefusal.SOURCE_NOT_FOUND)
    refused(api.put(FOLDER, json=body, headers=WINDOW), SkillFolderRefusal.SOURCE_NOT_FOUND)
    assert team.skill_file().read_bytes() == before


def test_a_folder_that_is_no_longer_a_git_working_tree(api, team: Team) -> None:
    shutil.rmtree(team.repo / ".git")
    refused(api.get(STATUS.format(source_id=team.source_id)), SkillFolderRefusal.FOLDER_UNAVAILABLE)
    refused(api.get(FOLDER, params={"itemId": team.item_id}), SkillFolderRefusal.FOLDER_UNAVAILABLE)


def test_a_folder_inside_a_repository_that_holds_the_applied_revision(api, team: Team, tmp_path: Path) -> None:
    """The folder's own ``.git`` went to a folder above it, so Git would find the applied revision there."""
    shutil.move(team.repo / ".git", tmp_path / ".git")
    refused(api.get(STATUS.format(source_id=team.source_id)), SkillFolderRefusal.FOLDER_UNAVAILABLE)
    refused(api.get(FOLDER, params={"itemId": team.item_id}), SkillFolderRefusal.FOLDER_UNAVAILABLE)


def test_a_folder_swapped_for_an_unrelated_repository(api, team: Team, tmp_path: Path) -> None:
    shutil.rmtree(team.repo)
    other = repository(tmp_path, "team-skills")
    add_skill(other, "Someone else's review.")
    before = team.skill_file().read_bytes()

    refused(api.get(STATUS.format(source_id=team.source_id)), SkillFolderRefusal.FOLDER_UNAVAILABLE)
    refused(api.get(FOLDER, params={"itemId": team.item_id}), SkillFolderRefusal.FOLDER_UNAVAILABLE)
    body = {**write_body(team), "base_sha256": sha(before)}
    refused(api.put(FOLDER, json=body, headers=WINDOW), SkillFolderRefusal.FOLDER_UNAVAILABLE)
    assert team.skill_file().read_bytes() == before


@pytest.mark.parametrize("path", [
    "../../README.md",
    str(Path("/") / "etc" / "hosts"),
    "../../.git/config",
    "./SKILL.md",
    ".",
    "references/..",
    ".notes.md",
    "link.md",
    "missing.md",
    "image.bin",
])
def test_a_path_the_read_does_not_list(api, team: Team, path: str) -> None:
    """Paths out of the folder, absolute, into ``.git``, with a dot segment, through a link, unlisted or binary."""
    team.skill_file(".notes.md").write_text("Hidden.\n", encoding="utf-8")
    team.skill_file("link.md").symlink_to(team.repo / "README.md")
    team.skill_file("image.bin").write_bytes(b"\x89PNG\x00\x00")
    before = tree_bytes(team.repo)
    config = (team.repo / ".git" / "config").read_bytes()

    refused(api.get(FOLDER, params={"itemId": team.item_id, "path": path}), SkillFolderRefusal.FILE_NOT_LISTED)
    body = write_body(team, path=path, base="0" * 64)
    refused(api.put(FOLDER, json=body, headers=WINDOW), SkillFolderRefusal.FILE_NOT_LISTED)

    assert tree_bytes(team.repo) == before
    assert (team.repo / ".git" / "config").read_bytes() == config


#: A folder name macOS and Linux allow and ``named_folder`` refuses.
UNNAMED_FOLDER = "team\\odd"


@pytest.mark.skipif(os.name == "nt", reason="Windows has no file name with a backslash")
def test_a_team_skill_under_a_folder_name_the_walk_refuses(api, team: Team) -> None:
    """The Skills Library lists the skill as not actionable, and the folder routes refuse it as a file they don't
    list, never as a 400 with no code."""
    folder = team.repo / UNNAMED_FOLDER / "fix"
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text("---\nname: fix\ndescription: Fix it.\n---\nFix it.\n", encoding="utf-8")
    git(team.repo, "add", ".")
    git(team.repo, "commit", "-m", "fix")
    team.service.skill_library.refresh(team.source_id)
    team.service.skill_library.apply_update(team.source_id)
    item_id = f"{team.source_id}:{UNNAMED_FOLDER}/fix/SKILL.md"
    before = (folder / "SKILL.md").read_bytes()

    actionable = {item.id: item.actionable for item in team.service.skill_library.list().items}
    assert (actionable[item_id], actionable[team.item_id]) == (False, True)
    refused(api.get(FOLDER, params={"itemId": item_id}), SkillFolderRefusal.FILE_NOT_LISTED)
    body = {**write_body(team, base=sha(before)), "item_id": item_id}
    refused(api.put(FOLDER, json=body, headers=WINDOW), SkillFolderRefusal.FILE_NOT_LISTED)
    assert (folder / "SKILL.md").read_bytes() == before


def test_a_skill_folder_swapped_for_a_link(api, team: Team, tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    shutil.move(team.repo / "skills" / "review", elsewhere)
    (team.repo / "skills" / "review").symlink_to(elsewhere, target_is_directory=True)
    before = (elsewhere / "SKILL.md").read_bytes()

    refused(api.get(FOLDER, params={"itemId": team.item_id}), SkillFolderRefusal.FILE_NOT_LISTED)
    body = write_body(team, base=sha(before))
    refused(api.put(FOLDER, json=body, headers=WINDOW), SkillFolderRefusal.FILE_NOT_LISTED)
    assert (elsewhere / "SKILL.md").read_bytes() == before


def test_a_listed_file_that_turns_into_a_link_or_binary_before_its_read(api, team: Team, monkeypatch) -> None:
    """The listing and the open are two reads, so the open itself refuses what the listing would have left out."""
    team.skill_file("link.md").symlink_to(team.repo / "README.md")
    team.skill_file("image.bin").write_bytes(b"\x89PNG\x00\x00")
    listed = skill_folder.readable_files_in

    def stale_listing(directory, **kwargs):
        return [
            *listed(directory, **kwargs), *(ReadableFile(path=name, size=1, sha256="0" * 64) for name in ("link.md", "image.bin")),
        ]

    monkeypatch.setattr(skill_folder, "readable_files_in", stale_listing)
    refused(api.get(FOLDER, params={"itemId": team.item_id, "path": "link.md"}), SkillFolderRefusal.FILE_NOT_LISTED)
    refused(api.get(FOLDER, params={"itemId": team.item_id, "path": "image.bin"}), SkillFolderRefusal.FILE_INVALID)


def test_a_listed_file_that_goes_or_turns_into_a_link_before_its_write(api, team: Team, monkeypatch) -> None:
    """The write never creates a file and never writes through a link: the compare under the write refuses both."""
    readme = (team.repo / "README.md").read_bytes()
    team.skill_file("link.md").symlink_to(team.repo / "README.md")
    listed = skill_folder.readable_files_in

    def stale_listing(directory, **kwargs):
        return [*listed(directory, **kwargs), *(ReadableFile(path=name, size=1, sha256=sha(readme)) for name in ("link.md", "gone.md"))]

    monkeypatch.setattr(skill_folder, "readable_files_in", stale_listing)
    for path in ("link.md", "gone.md"):
        answer = api.put(FOLDER, json=write_body(team, path=path, base=sha(readme)), headers=WINDOW)
        refused(answer, SkillFolderRefusal.FILE_CHANGED)
    assert team.skill_file("link.md").is_symlink()
    assert (team.repo / "README.md").read_bytes() == readme
    assert not team.skill_file("gone.md").exists()
    assert not [entry for entry in team.skill_file().parent.iterdir() if entry.name.startswith(".cowork-")]


# Short ids: pytest puts the test id in PYTEST_CURRENT_TEST, and Linux refuses to start git with an environment
# string as long as the oversized content.
@pytest.mark.parametrize(
    "content",
    ["Text with a NUL\x00 in it.\n", "a" * (MAX_DOCUMENT_BYTES + 1), "Half \ud800 a pair."],
    ids=["nul", "too-large", "lone-surrogate"],
)
def test_content_that_is_not_a_skill_files_text(api, team: Team, content: str) -> None:
    """A NUL, one byte past the cap, and a lone surrogate, which has no UTF-8 bytes."""
    before = team.skill_file().read_bytes()
    # ASCII JSON carries a lone surrogate as an escape, as a window's ``JSON.stringify`` sends it.
    body = json.dumps(write_body(team, content=content))
    answer = api.put(FOLDER, content=body, headers={**WINDOW, "Content-Type": "application/json"})
    refused(answer, SkillFolderRefusal.FILE_INVALID)
    assert team.skill_file().read_bytes() == before


def test_content_at_the_cap_is_written(team: Team) -> None:
    content = "a" * MAX_DOCUMENT_BYTES
    document = team.folders.write(TeamSkillFolderWrite(
        item_id=team.item_id, path="references/lint.md", content=content,
        base_sha256=sha(team.skill_file("references/lint.md").read_bytes()),
    ))
    assert document.content == content


def test_a_stale_base_leaves_the_file_as_it_is(api, team: Team) -> None:
    read = api.get(FOLDER, params={"itemId": team.item_id}).json()
    team.skill_file().write_text("Someone else's save.\n", encoding="utf-8")

    answer = api.put(FOLDER, json=write_body(team, base=read["sha256"]), headers=WINDOW)

    refused(answer, SkillFolderRefusal.FILE_CHANGED)
    assert team.skill_file().read_text(encoding="utf-8") == "Someone else's save.\n"


def test_each_refusal_has_its_status() -> None:
    assert set(SKILL_FOLDER_REFUSAL_STATUS) == set(SkillFolderRefusal)
    assert {refusal: SkillFolderRefused(refusal).status for refusal in SkillFolderRefusal} == {
        SkillFolderRefusal.SOURCE_NOT_FOUND: 404,
        SkillFolderRefusal.SOURCE_UNAVAILABLE: 409,
        SkillFolderRefusal.ITEM_NOT_FOUND: 404,
        SkillFolderRefusal.SOURCE_NOT_FOLDER: 409,
        SkillFolderRefusal.FOLDER_UNAVAILABLE: 409,
        SkillFolderRefusal.FOLDER_UNREADABLE: 409,
        SkillFolderRefusal.FOLDER_GIT_UNREADABLE: 503,
        SkillFolderRefusal.FILE_NOT_LISTED: 404,
        SkillFolderRefusal.FILE_CHANGED: 409,
        SkillFolderRefusal.FILE_INVALID: 422,
        SkillFolderRefusal.FILE_UNWRITABLE: 409,
    }
    assert [refusal.value for refusal in SkillFolderRefusal] == [
        "skill_source_not_found", "skill_source_unavailable", "skill_item_not_found", "skill_source_not_folder",
        "skill_folder_unavailable", "skill_folder_unreadable", "skill_folder_git_unreadable", "skill_file_not_listed", "skill_file_changed", "skill_file_invalid", "skill_file_unwritable",
    ]


# ── a write the folder refuses, its answer, and the pinned listing ─────────────


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions that bind this account")
def test_a_folder_that_refuses_the_write_answers_unwritable(api, team: Team) -> None:
    """A read-only skill folder: the write can't make its copy beside the file, so it answers a code a later try,
    once the person fixes the folder, can land past."""
    before = team.skill_file().read_bytes()
    folder = team.skill_file().parent
    folder.chmod(0o555)
    try:
        refused(api.put(FOLDER, json=write_body(team), headers=WINDOW), SkillFolderRefusal.FILE_UNWRITABLE)
        assert team.skill_file().read_bytes() == before
    finally:
        folder.chmod(0o755)
    assert api.put(FOLDER, json=write_body(team), headers=WINDOW).status_code == 200


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EROFS, errno.EACCES])
def test_a_write_error_of_the_volume_answers_unwritable(api, team: Team, monkeypatch, code: int) -> None:
    before = team.skill_file().read_bytes()

    def full(*_args, **_kwargs):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(skill_folder, "dir_atomic_write", full)
    refused(api.put(FOLDER, json=write_body(team), headers=WINDOW), SkillFolderRefusal.FILE_UNWRITABLE)
    assert team.skill_file().read_bytes() == before


def test_the_write_answers_from_the_bytes_it_wrote_not_a_second_read(api, team: Team, monkeypatch) -> None:
    """A save that lands right after the write must not show as the person's own text: the answer holds the
    content sent and its hash, and the listing's entry for the file takes the written size and hash."""
    content = "Written by the editor.\r\n"

    def no_second_read(*_args, **_kwargs):
        raise AssertionError("the write read the file again")

    monkeypatch.setattr(skill_folder, "_read_listed_file", no_second_read)
    answer = api.put(FOLDER, json=write_body(team, content=content), headers=WINDOW)

    assert answer.status_code == 200, answer.text
    document = answer.json()
    data = content.encode("utf-8")
    assert (document["selected_path"], document["content"], document["sha256"]) == ("SKILL.md", content, sha(data))
    files = {file["path"]: (file["size"], file["sha256"]) for file in document["files"]}
    assert files["SKILL.md"] == (len(data), sha(data))
    assert files["references/lint.md"] == (len(b"Lint first.\n"), sha(b"Lint first.\n"))
    assert team.skill_file().read_bytes() == data


@pytest.mark.parametrize("swap", ["another folder", "nothing"])
def test_a_skill_folder_swapped_during_the_listing_refuses_as_changed(
    api, team: Team, monkeypatch, tmp_path, swap: str,
) -> None:
    """The listing walks the folder it opened. When the path names another folder, or none, once the walk ends,
    the read and the write refuse, and neither the folder moved away nor one put in its place changes."""
    folder = team.skill_file().parent
    moved = tmp_path / "moved-review"
    listed = skill_folder.readable_files_in
    swaps: list[Path] = []

    def swapping_listing(directory, **kwargs):
        files = listed(directory, **kwargs)
        shutil.move(folder, moved)
        if swap == "another folder":
            shutil.copytree(moved, folder)
        swaps.append(folder)
        return files

    def put_back() -> None:
        shutil.rmtree(folder, ignore_errors=True)
        shutil.move(moved, folder)

    monkeypatch.setattr(skill_folder, "readable_files_in", swapping_listing)
    refused(api.get(FOLDER, params={"itemId": team.item_id}), SkillFolderRefusal.FILE_CHANGED)
    put_back()
    before = team.skill_file().read_bytes()

    refused(api.put(FOLDER, json=write_body(team), headers=WINDOW), SkillFolderRefusal.FILE_CHANGED)

    assert len(swaps) == 2
    assert (moved / "SKILL.md").read_bytes() == before
    assert team.skill_file().is_file() is (swap == "another folder")
    put_back()
    assert team.skill_file().read_bytes() == before


def test_the_listing_walks_the_opened_folder_not_the_path(team: Team, tmp_path) -> None:
    """A folder below the skill swapped for a link mid-walk adds nothing from the link's target."""
    from cowork.common.paths import pinned_dir

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.md").write_text("Not the skill's.\n", encoding="utf-8")
    references = team.skill_file("references")
    shutil.rmtree(references)
    references.symlink_to(outside, target_is_directory=True)

    with pinned_dir(team.skill_file().parent) as directory:
        paths = [file.path for file in skill_folder.readable_files_in(directory)]

    assert paths == ["SKILL.md", "run.sh"]


@pytest.mark.parametrize("swap", ["link", "nothing"])
def test_a_listed_files_folder_that_turns_into_a_link_or_goes_before_the_write(
    api, team: Team, monkeypatch, tmp_path, swap: str,
) -> None:
    """The write opens each folder below the skill folder without following a link, so a subfolder swapped for a
    link after the listing refuses as a changed file, and the link's target keeps its bytes."""
    references = team.skill_file("references")
    base = sha((references / "lint.md").read_bytes())
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "lint.md").write_text("Lint first.\n", encoding="utf-8")
    listed = skill_folder.readable_files_in

    def swapping_listing(directory, **kwargs):
        files = listed(directory, **kwargs)
        shutil.rmtree(references)
        if swap == "link":
            references.symlink_to(outside, target_is_directory=True)
        return files

    monkeypatch.setattr(skill_folder, "readable_files_in", swapping_listing)
    answer = api.put(FOLDER, json=write_body(team, path="references/lint.md", base=base), headers=WINDOW)

    refused(answer, SkillFolderRefusal.FILE_CHANGED)
    assert (outside / "lint.md").read_text(encoding="utf-8") == "Lint first.\n"


# ── a folder or a file Cowork can't read ──────────────────────────────────────

#: POSIX permissions that bind this account: Windows has none, and root reads past them.
needs_permissions = pytest.mark.skipif(
    os.name == "nt" or os.geteuid() == 0, reason="needs POSIX permissions that bind this account",
)


@needs_permissions
def test_a_folder_on_the_skills_path_closed_to_this_account(api, team: Team) -> None:
    """The open of the skill folder fails with no permission: the read and the write answer an unreadable folder,
    never a 500, and the file stays as it is."""
    body = write_body(team)
    skills = team.repo / "skills"
    skills.chmod(0)
    try:
        refused(api.get(FOLDER, params={"itemId": team.item_id}), SkillFolderRefusal.FOLDER_UNREADABLE)
        refused(api.put(FOLDER, json=body, headers=WINDOW), SkillFolderRefusal.FOLDER_UNREADABLE)
    finally:
        skills.chmod(0o755)
    assert api.get(FOLDER, params={"itemId": team.item_id}).status_code == 200


@needs_permissions
@pytest.mark.parametrize("closed", ["references", "references/lint.md", "SKILL.md"])
def test_a_folder_or_file_closed_before_the_listing(api, team: Team, closed: str) -> None:
    """A subfolder or a file closed to this account before the walk reaches it: the listing raises rather than
    leave it out, so the read and the write answer an unreadable folder, never a listing that lacks the file or a
    file the read doesn't list, and every file stays as it is."""
    target = team.skill_file(closed)
    mode = stat.S_IMODE(target.stat().st_mode)
    before = {path: team.skill_file(path).read_bytes() for path in ("SKILL.md", "references/lint.md")}
    body = write_body(team)
    target.chmod(0)
    try:
        refused(api.get(FOLDER, params={"itemId": team.item_id}), SkillFolderRefusal.FOLDER_UNREADABLE)
        refused(
            api.get(FOLDER, params={"itemId": team.item_id, "path": "references/lint.md"}),
            SkillFolderRefusal.FOLDER_UNREADABLE,
        )
        refused(api.put(FOLDER, json=body, headers=WINDOW), SkillFolderRefusal.FOLDER_UNREADABLE)
    finally:
        target.chmod(mode)
    assert {path: team.skill_file(path).read_bytes() for path in before} == before


@needs_permissions
def test_the_librarys_own_listing_still_passes_over_a_closed_folder(team: Team) -> None:
    """Only the folder editor's listing is strict: the library's listing of a skill leaves out a subfolder closed
    to this account and still lists the rest."""
    folder = team.skill_file("references")
    folder.chmod(0)
    try:
        listed = [file.path for file in readable_files(team.skill_file("SKILL.md").parent)]
    finally:
        folder.chmod(0o755)
    assert "SKILL.md" in listed
    assert "references/lint.md" not in listed


@needs_permissions
@pytest.mark.parametrize("closed", ["references", "references/lint.md"])
def test_a_listed_folder_or_file_closed_after_the_listing(api, team: Team, monkeypatch, closed: str) -> None:
    """A subfolder or a file closed to this account between the listing and its open: the read, and the write
    of a file in a closed subfolder, answer an unreadable folder, never a 500 or a file the read doesn't list."""
    target = team.skill_file(closed)
    mode = stat.S_IMODE(target.stat().st_mode)
    base = sha(team.skill_file("references/lint.md").read_bytes())
    listed = skill_folder.readable_files_in

    def closing_listing(directory, **kwargs):
        files = listed(directory, **kwargs)
        target.chmod(0)
        return files

    monkeypatch.setattr(skill_folder, "readable_files_in", closing_listing)
    try:
        answer = api.get(FOLDER, params={"itemId": team.item_id, "path": "references/lint.md"})
        refused(answer, SkillFolderRefusal.FOLDER_UNREADABLE)
        target.chmod(mode)
        if closed == "references":
            body = write_body(team, path="references/lint.md", base=base)
            refused(api.put(FOLDER, json=body, headers=WINDOW), SkillFolderRefusal.FOLDER_UNREADABLE)
    finally:
        target.chmod(mode)
    assert team.skill_file("references/lint.md").read_text(encoding="utf-8") == "Lint first.\n"


@needs_permissions
def test_the_skill_folder_closed_before_the_listings_second_open(api, team: Team, monkeypatch) -> None:
    """The second open, which checks that the path still names the opened folder, fails with no permission: that
    is an unreadable folder, not a swapped one."""
    skills = team.repo / "skills"
    listed = skill_folder.readable_files_in

    def closing_listing(directory, **kwargs):
        files = listed(directory, **kwargs)
        skills.chmod(0)
        return files

    monkeypatch.setattr(skill_folder, "readable_files_in", closing_listing)
    try:
        refused(api.get(FOLDER, params={"itemId": team.item_id}), SkillFolderRefusal.FOLDER_UNREADABLE)
    finally:
        skills.chmod(0o755)


@pytest.mark.parametrize(("code", "refusal"), [
    (errno.EIO, SkillFolderRefusal.FOLDER_UNREADABLE),
    (errno.EACCES, SkillFolderRefusal.FOLDER_UNREADABLE),
    (errno.ENOENT, SkillFolderRefusal.FILE_CHANGED),
])
def test_a_listing_that_fails_mid_walk(api, team: Team, monkeypatch, code: int, refusal: SkillFolderRefusal) -> None:
    """A walk that fails with an I/O error or no permission is an unreadable folder. One that finds nothing where
    it looked is a folder that changed under it."""
    before = team.skill_file().read_bytes()

    def failing(_directory, **_kwargs):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(skill_folder, "readable_files_in", failing)
    refused(api.get(FOLDER, params={"itemId": team.item_id}), refusal)
    refused(api.put(FOLDER, json=write_body(team), headers=WINDOW), refusal)
    assert team.skill_file().read_bytes() == before


def test_a_file_read_that_fails_after_its_open(api, team: Team, monkeypatch) -> None:
    def failing(*_args, **_kwargs):
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(skill_folder, "read_bounded", failing)
    refused(api.get(FOLDER, params={"itemId": team.item_id}), SkillFolderRefusal.FOLDER_UNREADABLE)
