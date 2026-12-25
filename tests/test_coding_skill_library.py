from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import pytest
from tests.support.coding.service_fakes import CREDS, FakeEngine, service_with, wait_for_status

from cowork.coding import check_sandbox
from cowork.coding.contracts import SessionCreateRequest, SessionStatus
from cowork.coding.control_errors import StateConflict
from cowork.coding.guidance_items import TEAM_STANDARD_FILES, discover_guidance_items
from cowork.coding.project_models import CodeProject, ProjectCreateRequest, ProjectFolder, ProjectUpdateRequest
from cowork.coding.service import CodingService
from cowork.coding.skill_models import (
    ProjectSkillSource, SkillProjectAssignment, SkillSourceItemsRequest, TeamSkillSource,
)
from cowork.coding.workspace import GitRunner, WorkspaceError
from cowork.common.settings.app_settings import get_app_settings
from cowork.harnesses.memory.registry import StandardSlot
from cowork.services.skills import CodeSkillService, SkillService


pytestmark = pytest.mark.usefixtures("desktop_project_catalogue")

CODING_STANDARD = "standards/coding-standards.md"


class GitSpy(GitRunner):
    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []

    def run(self, cwd: Path, *args: str, **kwargs):
        self.calls.append(args)
        return super().run(cwd, *args, **kwargs)


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def repository(root: Path, name: str) -> Path:
    repo = root / name
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.email", "cowork@example.invalid")
    git(repo, "config", "user.name", "Cowork Test")
    # A commit starts a detached `git maintenance`, which since git 2.55 holds
    # .git/objects/maintenance.lock after the commit returns.
    git(repo, "config", "maintenance.auto", "false")
    (repo / "README.md").write_text(f"{name}\n", encoding="utf-8")
    git(repo, "add", ".")
    git(repo, "commit", "-m", "base")
    return repo


def add_skill(repo: Path, body: str, name: str = "review") -> str:
    skill = repo / "skills" / name
    skill.mkdir(parents=True, exist_ok=True)
    (skill / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: Apply the team's review standard.\n---\n{body}\n",
        encoding="utf-8",
    )
    git(repo, "add", ".")
    git(repo, "commit", "-m", f"skill: {body}")
    return f"skills/{name}/SKILL.md"


def write_files(root: Path, files: dict[str, bytes]) -> None:
    for relative, body in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)


def commit_files(repo: Path, files: dict[str, bytes]) -> None:
    write_files(repo, files)
    git(repo, "add", ".")
    git(repo, "commit", "-m", "team guidance")


def add_source(service: CodingService, repo: Path, name: str) -> str:
    return service.skill_library.add(str(repo), git(repo, "branch", "--show-current"), name).id


def add_product(service: CodingService, root: Path) -> CodeProject:
    return service.projects.create(ProjectCreateRequest(
        name="Product",
        folders=[ProjectFolder(id="product", name="Product", path=str(repository(root, "product")))],
        default_engine_id="fake",
        default_model="fake-model",
    ))


def save_unchecked(service: CodingService, project_id: str, switched_on: dict[str, list[str]]) -> None:
    """Switch paths on past the library's checks, as a project saved before the checks holds them."""
    bindings = [ProjectSkillSource(source_id=source_id, enabled_paths=paths) for source_id, paths in switched_on.items()]
    service.project_store.update(project_id, lambda current: setattr(current, "skill_sources", bindings))


def by_switch(service: CodingService, project_id: str, source_id: str, paths: list[str]) -> None:
    service.skill_library.set_project_items(project_id, source_id, paths)


def by_assignment(service: CodingService, project_id: str, source_id: str, paths: list[str]) -> None:
    service.skill_library.set_project_assignments(
        source_id, [SkillProjectAssignment(project_id=project_id, enabled_paths=paths)],
    )


def by_project_update(service: CodingService, project_id: str, source_id: str, paths: list[str]) -> None:
    others = [item for item in service.projects.get(project_id).skill_sources if item.source_id != source_id]
    service.projects.update(project_id, ProjectUpdateRequest(
        skill_sources=[*others, ProjectSkillSource(source_id=source_id, enabled_paths=paths)],
    ))


SwitchOn = Callable[[CodingService, str, str, list[str]], None]
EVERY_SAVE = pytest.mark.parametrize("switch_on", [by_switch, by_assignment, by_project_update])


class Undeliverable(NamedTuple):
    """Files agents can't load whole, and the refusal that names one of them."""

    files: dict[str, bytes]
    message: str


EVERY_UNDELIVERABLE = pytest.mark.parametrize("refused", [
    pytest.param(Undeliverable({CODING_STANDARD: b"x" * 96_001}, (
        "Product can’t use standards/coding-standards.md from Engineering: it is 96,001 bytes, and agents load at "
        "most 96,000. Shorten the file in the source, or switch it off for Product and save."
    )), id="standard-too-large"),
    pytest.param(Undeliverable({"AGENTS.md": b"x" * 96_001}, (
        "Product can’t use AGENTS.md from Engineering: it is 96,001 bytes, and agents load at most 96,000. "
        "Shorten the file in the source, or switch it off for Product and save."
    )), id="instructions-too-large"),
    pytest.param(Undeliverable({CODING_STANDARD: b"caf\xe9"}, (
        "Product can’t use standards/coding-standards.md from Engineering: it isn’t UTF-8 text. "
        "Save it as UTF-8 in the source, or switch it off for Product and save."
    )), id="standard-not-utf8"),
    pytest.param(Undeliverable({"AGENTS.md": b"caf\xe9"}, (
        "Product can’t use AGENTS.md from Engineering: it isn’t UTF-8 text. "
        "Save it as UTF-8 in the source, or switch it off for Product and save."
    )), id="instructions-not-utf8"),
    pytest.param(Undeliverable({"AGENTS.md": b"x" * 70_000, "docs/AGENTS.md": b"x" * 50_001}, (
        "Product can’t use AGENTS.md from Engineering: its instruction files would hold 120,001 bytes together, "
        "and agents load at most 120,000."
    )), id="instructions-too-large-together"),
])


def test_code_catalogue_never_inherits_cowork_skills(tmp_path: Path, monkeypatch) -> None:
    storage = tmp_path / "storage"
    monkeypatch.setenv("COWORK_HOME", str(storage))
    monkeypatch.setenv("COWORK_SKILLS_DIR", str(storage / "skills"))
    get_app_settings.cache_clear()
    try:
        cowork_skills = SkillService()
        cowork_skills.create_skill(
            label="prepare-documents",
            description="Prepare a polished document.",
            instructions="Use the document workflow.",
        )
        code_skills = CodeSkillService()
        service = service_with(tmp_path / "coding", FakeEngine())

        names = {item.path for item in service.skill_library.catalog(code_skills).items}

        assert code_skills.root != cowork_skills.root
        assert "thermo-nuclear-code-quality-review" in names
        assert "prepare-documents" not in names
    finally:
        get_app_settings.cache_clear()


def test_team_source_is_discoverable_versioned_and_project_scoped(tmp_path: Path) -> None:
    skills_repo = repository(tmp_path, "engineering-skills")
    skill_path = add_skill(skills_repo, "Review version one.")
    project_repo = repository(tmp_path, "product")
    other_repo = repository(tmp_path, "other")
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(
        ProjectCreateRequest(
            name="Product",
            folders=[ProjectFolder(id="product", name="Product", path=str(project_repo))],
            default_engine_id="fake",
            default_model="fake-model",
        )
    )
    other = service.projects.create(
        ProjectCreateRequest(
            name="Other",
            folders=[ProjectFolder(id="other", name="Other", path=str(other_repo))],
        )
    )

    source = service.skill_library.add(
        str(skills_repo),
        git(skills_repo, "branch", "--show-current"),
        "Engineering standards",
    )
    global_item = service.skill_library.list().items[0]
    assert global_item.path == skill_path
    assert global_item.enabled is False
    assert global_item.enabled_project_ids == []

    selected = service.skill_library.set_project_items(project.id, source.id, [skill_path])
    assert selected.items[0].enabled is True
    assert selected.items[0].enabled_project_ids == [project.id]
    assert service.skill_library.list(other.id).items[0].enabled is False

    add_skill(skills_repo, "Review version two.")
    refreshed = service.skill_library.refresh(source.id)
    assert refreshed.update_available is True
    assert refreshed.current_revision != refreshed.available_revision
    applied = service.skill_library.apply_update(source.id)
    assert applied.update_available is False
    assert applied.current_revision == applied.available_revision

    with pytest.raises(WorkspaceError, match="Remove this source from Product"):
        service.skill_library.remove(source.id)


def test_project_creation_saves_validated_skill_configuration_once(tmp_path: Path) -> None:
    skills_repo = repository(tmp_path, "engineering-skills")
    skill_path = add_skill(skills_repo, "Review standard.")
    project_repo = repository(tmp_path, "product")
    service = service_with(tmp_path, FakeEngine())
    source = service.skill_library.add(
        str(skills_repo),
        git(skills_repo, "branch", "--show-current"),
        "Engineering standards",
    )

    project = service.projects.create(
        ProjectCreateRequest(
            name="Product",
            folders=[ProjectFolder(id="product", name="Product", path=str(project_repo))],
            skill_sources=[ProjectSkillSource(source_id=source.id, enabled_paths=[skill_path])],
        )
    )

    assert project.skill_sources == [
        ProjectSkillSource(source_id=source.id, enabled_paths=[skill_path])
    ]
    assert service.skill_library.list(project.id).items[0].enabled is True

    with pytest.raises(KeyError, match="Skill source not found"):
        service.projects.create(
            ProjectCreateRequest(
                name="Invalid",
                folders=[ProjectFolder(id="invalid", name="Invalid", path=str(project_repo))],
                skill_sources=[ProjectSkillSource(source_id="missing", enabled_paths=[skill_path])],
            )
        )
    assert {item.name for item in service.projects.list().items} == {"Product", "general"}


def test_project_skill_assignments_are_atomic_across_projects(tmp_path: Path) -> None:
    skills_repo = repository(tmp_path, "engineering-skills")
    skill_path = add_skill(skills_repo, "Review standard.")
    service = service_with(tmp_path, FakeEngine())
    source = service.skill_library.add(
        str(skills_repo),
        git(skills_repo, "branch", "--show-current"),
        "Engineering standards",
    )
    projects = [
        service.projects.create(
            ProjectCreateRequest(
                name=name,
                folders=[ProjectFolder(id=name.lower(), name=name, path=str(repository(tmp_path, name.lower())))],
            )
        )
        for name in ("Product", "Inference")
    ]

    service.skill_library.set_project_assignments(
        source.id,
        [
            SkillProjectAssignment(project_id=project.id, enabled_paths=[skill_path])
            for project in projects
        ],
    )
    assert all(service.projects.get(project.id).skill_sources for project in projects)

    with pytest.raises(KeyError, match="Code Project not found"):
        service.skill_library.set_project_assignments(
            source.id,
            [
                SkillProjectAssignment(project_id=projects[0].id, enabled_paths=[]),
                SkillProjectAssignment(project_id="missing", enabled_paths=[skill_path]),
            ],
        )
    assert service.projects.get(projects[0].id).skill_sources


def test_source_catalogue_enforces_repository_branch_uniqueness(tmp_path: Path) -> None:
    skills_repo = repository(tmp_path, "engineering-skills")
    add_skill(skills_repo, "Review standard.")
    service = service_with(tmp_path, FakeEngine())
    branch = git(skills_repo, "branch", "--show-current")
    source = service.skill_library.add(str(skills_repo), branch, "Engineering standards")

    duplicate = TeamSkillSource(
        id="duplicate",
        name="Duplicate",
        repository=f"{skills_repo}/",
        branch=branch.upper(),
        applied_revision=source.current_revision,
        available_revision=source.available_revision,
        cache_path=str(tmp_path / "unused"),
    )
    with pytest.raises(StateConflict, match="already in the Skills Library"):
        service.skill_library.store.create(duplicate)


def test_task_receives_an_immutable_agent_neutral_skill_snapshot(tmp_path: Path) -> None:
    skills_repo = repository(tmp_path, "engineering-skills")
    skill_path = add_skill(skills_repo, "Review version one.")
    for folder, meta in (("sample", ""), ("copied", 'metadata:\n  cowork.builtin: "small-fix"\n')):
        child = skills_repo / "skills" / "review" / "resources" / folder
        child.mkdir(parents=True)
        (child / "SKILL.md").write_text(f"---\nname: {folder}\ndescription: Demo.\n{meta}---\n", encoding="utf-8")
        (child / "example.txt").write_text("Nested resource", encoding="utf-8")
    git(skills_repo, "add", ".")
    git(skills_repo, "commit", "-m", "Add nested skill examples")
    project_repo = repository(tmp_path, "product")
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    project = service.projects.create(
        ProjectCreateRequest(
            name="Product",
            folders=[ProjectFolder(id="product", name="Product", path=str(project_repo))],
            default_engine_id="fake",
            default_model="fake-model",
        )
    )
    source = service.skill_library.add(
        str(skills_repo),
        git(skills_repo, "branch", "--show-current"),
        "Engineering standards",
    )
    service.skill_library.set_project_items(project.id, source.id, [skill_path])

    first = service.create_session(
        SessionCreateRequest(project_id=project.id, prompt="Review this project"),
        CREDS,
        "fake",
        "fake-model",
    )
    wait_for_status(service, first.id, SessionStatus.completed)
    first = service.get_session(first.id)
    first_root = Path(first.skill_roots[0])
    assert (first_root / "review" / "resources" / "sample" / "example.txt").is_file()
    assert not (first_root / "review" / "resources" / "copied").exists()
    assert first.resolved_skills[0].version == source.current_revision
    assert first.resolved_skills[0].content_hash
    assert "Review version one." in (first_root / "review" / "SKILL.md").read_text(encoding="utf-8")
    assert engine.configs[0].skill_roots == (str(first_root),)

    add_skill(skills_repo, "Review version two.")
    service.skill_library.refresh(source.id)
    service.skill_library.apply_update(source.id)
    assert "Review version one." in (first_root / "review" / "SKILL.md").read_text(encoding="utf-8")

    second = service.create_session(
        SessionCreateRequest(project_id=project.id, prompt="Review this project again"),
        CREDS,
        "fake",
        "fake-model",
    )
    wait_for_status(service, second.id, SessionStatus.completed)
    second = service.get_session(second.id)
    second_root = Path(second.skill_roots[0])
    assert second_root != first_root
    assert "Review version two." in (second_root / "review" / "SKILL.md").read_text(encoding="utf-8")
    assert second.resolved_skills[0].version != first.resolved_skills[0].version

    service.delete_session(first.id)
    assert not first_root.exists()


def test_skill_document_exposes_contained_text_files_for_read_only_preview(tmp_path: Path) -> None:
    skills_repo = repository(tmp_path, "engineering-skills")
    add_skill(skills_repo, "Review version one.")
    reference = skills_repo / "skills" / "review" / "references" / "checklist.md"
    reference.parent.mkdir()
    reference.write_text("# Review checklist\n\nCheck the boundaries.\n", encoding="utf-8")
    binary = skills_repo / "skills" / "review" / "fixture.bin"
    binary.write_bytes(b"\x00\x01\x02")
    git(skills_repo, "add", ".")
    git(skills_repo, "commit", "-m", "add review reference")
    service = service_with(tmp_path, FakeEngine())
    source = service.skill_library.add(
        str(skills_repo),
        git(skills_repo, "branch", "--show-current"),
        "Engineering standards",
    )
    item = service.skill_library.list().items[0]

    main = service.skill_library.document(CodeSkillService(), item.id)
    reference_document = service.skill_library.document(
        CodeSkillService(), item.id, "references/checklist.md"
    )

    assert main.item.source_id == source.id
    assert main.selected_path == "SKILL.md"
    assert main.files == ["SKILL.md", "references/checklist.md"]
    assert "Review version one." in main.content
    assert "Check the boundaries." in reference_document.content

    with pytest.raises(WorkspaceError, match="not part of this skill"):
        service.skill_library.document(CodeSkillService(), item.id, "../../README.md")


def test_skill_document_resolves_by_id_without_running_git(tmp_path: Path) -> None:
    skills_repo = repository(tmp_path, "engineering-skills")
    add_skill(skills_repo, "Review version one.")
    service = service_with(tmp_path, FakeEngine())
    spy = GitSpy()
    service.skill_library.git = spy
    source = service.skill_library.add(
        str(skills_repo),
        git(skills_repo, "branch", "--show-current"),
        "Engineering standards",
    )
    item = service.skill_library.list().items[0]
    add_skill(skills_repo, "Review version two.")
    assert service.skill_library.refresh(source.id).update_available is True
    assert spy.calls
    spy.calls.clear()

    document = service.skill_library.document(CodeSkillService(), item.id)
    builtin = service.skill_library.document(CodeSkillService(), "personal:thermo-nuclear-code-quality-review")

    assert spy.calls == []
    assert document.item == item
    assert "Review version one." in document.content
    assert builtin.item.origin == "built_in"
    assert builtin.selected_path == "SKILL.md"
    with pytest.raises(KeyError, match="Skill library item not found"):
        service.skill_library.document(CodeSkillService(), f"{source.id}:skills/missing/SKILL.md")
    with pytest.raises(KeyError, match="Skill library item not found"):
        service.skill_library.document(CodeSkillService(), "personal:../escape")


def test_catalogue_folds_a_personal_skill_under_the_enabled_team_skill_of_the_same_name(
    tmp_path: Path, monkeypatch
) -> None:
    storage = tmp_path / "storage"
    monkeypatch.setenv("COWORK_HOME", str(storage))
    monkeypatch.setenv("COWORK_SKILLS_DIR", str(storage / "skills"))
    get_app_settings.cache_clear()
    try:
        code_skills = CodeSkillService()
        code_skills.create_skill(label="Review", description="My own review.", instructions="Review my way.")
        skills_repo = repository(tmp_path, "engineering-skills")
        skill_path = add_skill(skills_repo, "Review the team's way.")
        project_repo = repository(tmp_path, "product")
        service = service_with(tmp_path / "coding", FakeEngine())
        project = service.projects.create(
            ProjectCreateRequest(
                name="Product",
                folders=[ProjectFolder(id="product", name="Product", path=str(project_repo))],
            )
        )
        source = service.skill_library.add(
            str(skills_repo),
            git(skills_repo, "branch", "--show-current"),
            "Engineering standards",
        )

        unassigned = service.skill_library.catalog(code_skills, project.id)
        service.skill_library.set_project_items(project.id, source.id, [skill_path])
        assigned = service.skill_library.catalog(code_skills, project.id)
        unscoped = service.skill_library.catalog(code_skills)

        assert {item.id for item in unassigned.items} >= {f"{source.id}:{skill_path}", "personal:review"}
        reviews = [item for item in assigned.items if item.name.casefold() == "review"]
        assert [(item.id, item.origin, item.source_name) for item in reviews] == [
            (f"{source.id}:{skill_path}", "team", "Engineering standards")
        ]
        assert [(item.id, item.source_name) for item in reviews[0].supersedes] == [("personal:review", "Yours")]
        assert {item.id for item in unscoped.items} >= {f"{source.id}:{skill_path}", "personal:review"}
        assert all(item.supersedes == [] for item in unscoped.items)
    finally:
        get_app_settings.cache_clear()


def test_team_instructions_flow_through_the_agent_neutral_runtime_contract(tmp_path: Path) -> None:
    skills_repo = repository(tmp_path, "engineering-guidance")
    guidance = "Always run the focused checks.\n".ljust(48_000, "x")
    (skills_repo / "AGENTS.md").write_text(guidance + "After the guidance limit.", encoding="utf-8")
    git(skills_repo, "add", "AGENTS.md")
    git(skills_repo, "commit", "-m", "add team instructions")
    project_repo = repository(tmp_path, "product")
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    project = service.projects.create(
        ProjectCreateRequest(
            name="Product",
            folders=[ProjectFolder(id="product", name="Product", path=str(project_repo))],
            default_engine_id="fake",
            default_model="fake-model",
        )
    )
    source = service.skill_library.add(
        str(skills_repo),
        git(skills_repo, "branch", "--show-current"),
        "Engineering guidance",
    )
    service.skill_library.set_project_items(project.id, source.id, ["AGENTS.md"])

    created = service.create_session(
        SessionCreateRequest(project_id=project.id, prompt="Apply the team guidance"),
        CREDS,
        "fake",
        "fake-model",
    )
    wait_for_status(service, created.id, SessionStatus.completed)

    session = service.get_session(created.id)
    assert session.skill_roots == []
    assert session.resolved_skills[0].kind == "instructions"
    assert session.resolved_skills[0].version == source.current_revision
    assert "Always run the focused checks." in session.skill_instructions
    assert guidance in engine.configs[0].developer_instructions
    assert "After the guidance limit." not in session.skill_instructions


def test_guidance_discovery_and_snapshots_ignore_symlinks(tmp_path: Path) -> None:
    skills_repo = repository(tmp_path, "engineering-skills")
    add_skill(skills_repo, "Safe instructions.")
    secret = tmp_path / "secret.txt"
    secret.write_text("do not include", encoding="utf-8")
    link = skills_repo / "skills" / "review" / "secret.txt"
    try:
        link.symlink_to(secret)
    except OSError as exc:
        pytest.skip(f"symlinks unavailable on this platform: {exc}")
    git(skills_repo, "add", ".")
    git(skills_repo, "commit", "-m", "add symlink")

    service = service_with(tmp_path, FakeEngine())
    project_repo = repository(tmp_path, "product")
    project = service.projects.create(
        ProjectCreateRequest(
            name="Product",
            folders=[ProjectFolder(id="product", name="Product", path=str(project_repo))],
            default_engine_id="fake",
            default_model="fake-model",
        )
    )
    source = service.skill_library.add(
        str(skills_repo),
        git(skills_repo, "branch", "--show-current"),
        "Engineering standards",
    )
    skill_path = service.skill_library.list().items[0].path
    service.skill_library.set_project_items(project.id, source.id, [skill_path])
    created = service.create_session(
        SessionCreateRequest(project_id=project.id, prompt="Use the standard"),
        CREDS,
        "fake",
        "fake-model",
    )
    wait_for_status(service, created.id, SessionStatus.completed)

    snapshot = Path(service.get_session(created.id).skill_roots[0])
    assert not (snapshot / "review" / "secret.txt").exists()
    assert "do not include" not in "".join(
        path.read_text(encoding="utf-8") for path in snapshot.rglob("*") if path.is_file()
    )


def test_project_rejects_ambiguous_team_skill_names(tmp_path: Path) -> None:
    first_repo = repository(tmp_path, "first-skills")
    first_path = add_skill(first_repo, "First review standard.")
    second_repo = repository(tmp_path, "second-skills")
    second_path = add_skill(second_repo, "Second review standard.")
    project_repo = repository(tmp_path, "product")
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(
        ProjectCreateRequest(
            name="Product",
            folders=[ProjectFolder(id="product", name="Product", path=str(project_repo))],
        )
    )
    branch = git(first_repo, "branch", "--show-current")
    first = service.skill_library.add(str(first_repo), branch, "First standards")
    second = service.skill_library.add(str(second_repo), branch, "Second standards")
    service.skill_library.set_project_items(project.id, first.id, [first_path])

    with pytest.raises(WorkspaceError, match="already includes a team skill named 'review'"):
        service.skill_library.set_project_items(project.id, second.id, [second_path])


def test_source_update_cannot_remove_an_item_used_by_a_project(tmp_path: Path) -> None:
    skills_repo = repository(tmp_path, "engineering-skills")
    skill_path = add_skill(skills_repo, "Review standard.")
    project_repo = repository(tmp_path, "product")
    service = service_with(tmp_path, FakeEngine())
    project = service.projects.create(
        ProjectCreateRequest(
            name="Product",
            folders=[ProjectFolder(id="product", name="Product", path=str(project_repo))],
        )
    )
    source = service.skill_library.add(
        str(skills_repo),
        git(skills_repo, "branch", "--show-current"),
        "Engineering standards",
    )
    service.skill_library.set_project_items(project.id, source.id, [skill_path])
    (skills_repo / skill_path).unlink()
    (skills_repo / "AGENTS.md").write_text("Replacement guidance.\n", encoding="utf-8")
    git(skills_repo, "add", "-A")
    git(skills_repo, "commit", "-m", "remove review skill")
    service.skill_library.refresh(source.id)

    with pytest.raises(WorkspaceError, match="removes an item used by Product"):
        service.skill_library.apply_update(source.id)

    current = service.skill_library.list(project.id)
    assert current.sources[0].update_available is True
    assert current.items[0].path == skill_path


def test_missing_source_cache_does_not_hide_the_rest_of_the_library(tmp_path: Path) -> None:
    skills_repo = repository(tmp_path, "engineering-skills")
    add_skill(skills_repo, "Review standard.")
    service = service_with(tmp_path, FakeEngine())
    source = service.skill_library.add(
        str(skills_repo),
        git(skills_repo, "branch", "--show-current"),
        "Engineering standards",
    )
    cache = Path(service.skill_library.store.get(source.id).cache_path)
    cache.rename(cache.with_name(f"{cache.name}-missing"))

    page = service.skill_library.list()

    assert page.items == []
    assert page.sources[0].error == "The managed skill source cache is unavailable; reconnect the source"


def test_document_for_a_team_item_with_a_missing_cache_reports_the_source_conflict(tmp_path: Path) -> None:
    skills_repo = repository(tmp_path, "engineering-skills")
    add_skill(skills_repo, "Review standard.")
    service = service_with(tmp_path, FakeEngine())
    source = service.skill_library.add(
        str(skills_repo),
        git(skills_repo, "branch", "--show-current"),
        "Engineering standards",
    )
    (item,) = service.skill_library.list().items
    cache = Path(service.skill_library.store.get(source.id).cache_path)
    cache.rename(cache.with_name(f"{cache.name}-missing"))

    with pytest.raises(WorkspaceError, match="The managed skill source cache is unavailable; reconnect the source"):
        service.skill_library.document(CodeSkillService(), item.id)


def test_discovery_skips_vendor_trees_and_only_indexes_github_workflows(tmp_path: Path) -> None:
    (tmp_path / "skills" / "release").mkdir(parents=True)
    (tmp_path / "skills" / "release" / "SKILL.md").write_text("Release safely.\n", encoding="utf-8")
    (tmp_path / "node_modules" / "dependency").mkdir(parents=True)
    (tmp_path / "node_modules" / "dependency" / "SKILL.md").write_text("Ignore me.\n", encoding="utf-8")
    (tmp_path / ".github" / "workflows").mkdir(parents=True)
    (tmp_path / ".github" / "workflows" / "verify.yml").write_text("name: verify\n", encoding="utf-8")
    (tmp_path / ".github" / "dependabot.yml").write_text("version: 2\n", encoding="utf-8")

    items = discover_guidance_items(tmp_path)

    assert [(item.kind, item.path) for item in items] == [
        ("workflow", ".github/workflows/verify.yml"),
        ("skill", "skills/release/SKILL.md"),
    ]


def test_a_source_past_the_item_limit_still_lists_its_standards(tmp_path: Path) -> None:
    write_files(tmp_path, {f"skills/skill-{index:03}/SKILL.md": b"Do it.\n" for index in range(300)})
    write_files(tmp_path, {path: b"x" * size for size, path in enumerate(TEAM_STANDARD_FILES, start=1)})

    items = discover_guidance_items(tmp_path)

    assert [(item.kind, item.name, item.path, item.standard, item.size) for item in items[:3]] == [
        ("standard", "coding-standards.md", CODING_STANDARD, StandardSlot.CODING, 1),
        ("standard", "writing-register.md", "standards/writing-register.md", StandardSlot.WRITING, 2),
        ("standard", "review-rules.md", "standards/review-rules.md", StandardSlot.REVIEW, 3),
    ]
    # The standards take no skill's place.
    assert [item.kind for item in items[3:]] == ["skill"] * 250
    # A project can have everything the source lists on.
    paths = [item.path for item in items]
    assert ProjectSkillSource(source_id="source", enabled_paths=paths).enabled_paths == paths
    assert SkillSourceItemsRequest(enabled_paths=paths).enabled_paths == paths
    assert SkillProjectAssignment(project_id="project", enabled_paths=paths).enabled_paths == paths


@pytest.mark.parametrize("path", [
    "team/standards/coding-standards.md",
    "standards/team/coding-standards.md",
    "coding-standards.md",
    "Standards/coding-standards.md",
    "standards/Coding-Standards.md",
    "standards/other.md",
])
def test_a_standard_counts_only_at_its_exact_path(tmp_path: Path, path: str) -> None:
    write_files(tmp_path, {path: b"Prefer direct code.\n"})

    assert discover_guidance_items(tmp_path) == []


@pytest.mark.parametrize("linked", ["file", "folder"])
def test_a_linked_standard_is_not_listed(tmp_path: Path, linked: str) -> None:
    outside, cache = tmp_path / "outside", tmp_path / "cache"
    write_files(outside, {"coding-standards.md": b"Prefer direct code.\n"})
    cache.mkdir()
    link, target = cache / "standards", outside
    if linked == "file":
        link.mkdir()
        link, target = cache / CODING_STANDARD, outside / "coding-standards.md"
    try:
        link.symlink_to(target, target_is_directory=linked == "folder")
    except OSError as exc:
        pytest.skip(f"symlinks unavailable on this platform: {exc}")

    assert discover_guidance_items(cache) == []


def test_the_library_lists_a_standard_with_its_kind_and_text(tmp_path: Path) -> None:
    repo = repository(tmp_path, "engineering")
    commit_files(repo, {CODING_STANDARD: b"Prefer direct code.\n", "AGENTS.md": b"Run the checks.\n"})
    service = service_with(tmp_path, FakeEngine())
    add_source(service, repo, "Engineering")

    standard, instructions = service.skill_library.list().items

    assert standard.model_dump(mode="json", include={"kind", "standard", "name", "path"}) == {
        "kind": "standard", "standard": "coding", "name": "coding-standards.md", "path": CODING_STANDARD,
    }
    assert (instructions.kind, instructions.standard) == ("instructions", None)
    assert service.skill_library.document(CodeSkillService(), standard.id).content == "Prefer direct code.\n"


@EVERY_SAVE
@EVERY_UNDELIVERABLE
def test_a_save_refuses_a_file_agents_cant_load_whole(tmp_path: Path, switch_on: SwitchOn, refused: Undeliverable) -> None:
    repo = repository(tmp_path, "engineering")
    commit_files(repo, refused.files)
    service = service_with(tmp_path, FakeEngine())
    project = add_product(service, tmp_path)
    source_id = add_source(service, repo, "Engineering")

    with pytest.raises(WorkspaceError) as error:
        switch_on(service, project.id, source_id, sorted(refused.files))

    assert str(error.value) == refused.message
    assert service.projects.get(project.id).skill_sources == []


@EVERY_SAVE
def test_a_save_takes_files_at_the_limits(tmp_path: Path, switch_on: SwitchOn) -> None:
    files = {CODING_STANDARD: b"x" * 96_000, "AGENTS.md": b"x" * 96_000, "docs/AGENTS.md": b"x" * 24_000}
    repo = repository(tmp_path, "engineering")
    commit_files(repo, files)
    service = service_with(tmp_path, FakeEngine())
    project = add_product(service, tmp_path)
    source_id = add_source(service, repo, "Engineering")

    switch_on(service, project.id, source_id, sorted(files))

    [binding] = service.projects.get(project.id).skill_sources
    assert set(binding.enabled_paths) == set(files)


@EVERY_SAVE
def test_a_save_refuses_a_second_standard_of_one_kind(tmp_path: Path, switch_on: SwitchOn) -> None:
    service = service_with(tmp_path, FakeEngine())
    project = add_product(service, tmp_path)
    source_ids = []
    for name in ("Engineering", "Platform"):
        repo = repository(tmp_path, name.lower())
        commit_files(repo, {CODING_STANDARD: b"Prefer direct code.\n", "standards/review-rules.md": b"Read it all.\n"})
        source_ids.append(add_source(service, repo, name))
    first, second = source_ids
    switch_on(service, project.id, first, [CODING_STANDARD])

    with pytest.raises(WorkspaceError) as error:
        switch_on(service, project.id, second, [CODING_STANDARD])

    assert str(error.value) == (
        "Product already includes Coding standards from Engineering. Switch one of them off and save."
    )
    switch_on(service, project.id, second, ["standards/review-rules.md"])
    assert {item.source_id for item in service.projects.get(project.id).skill_sources} == {first, second}


@EVERY_UNDELIVERABLE
def test_an_update_refuses_a_file_agents_cant_load_whole_and_rolls_back(tmp_path: Path, refused: Undeliverable) -> None:
    repo = repository(tmp_path, "engineering")
    commit_files(repo, dict.fromkeys(refused.files, b"Short.\n"))
    service = service_with(tmp_path, FakeEngine())
    project = add_product(service, tmp_path)
    source_id = add_source(service, repo, "Engineering")
    service.skill_library.set_project_items(project.id, source_id, sorted(refused.files))
    applied = service.skill_library.store.get(source_id).applied_revision
    commit_files(repo, refused.files)
    service.skill_library.refresh(source_id)

    with pytest.raises(WorkspaceError) as error:
        service.skill_library.apply_update(source_id)

    assert str(error.value) == refused.message
    source, cache = service.skill_library.cache_for(source_id)
    assert source.applied_revision == applied != source.available_revision
    assert git(cache, "rev-parse", "HEAD") == applied


def test_an_update_refuses_a_second_standard_of_one_kind_and_rolls_back(tmp_path: Path) -> None:
    service = service_with(tmp_path, FakeEngine())
    project = add_product(service, tmp_path)
    source_ids = []
    for name in ("Engineering", "Platform"):
        repo = repository(tmp_path, name.lower())
        commit_files(repo, {CODING_STANDARD: b"Prefer direct code.\n"})
        source_ids.append(add_source(service, repo, name))
    save_unchecked(service, project.id, {source_id: [CODING_STANDARD] for source_id in source_ids})
    commit_files(repo, {CODING_STANDARD: b"Prefer boring code.\n"})
    service.skill_library.refresh(source_ids[1])
    applied = service.skill_library.store.get(source_ids[1]).applied_revision

    with pytest.raises(WorkspaceError, match="Product already includes Coding standards from Engineering"):
        service.skill_library.apply_update(source_ids[1])

    source, cache = service.skill_library.cache_for(source_ids[1])
    assert source.applied_revision == applied
    assert git(cache, "rev-parse", "HEAD") == applied


def test_an_old_oversize_file_refuses_no_other_change(tmp_path: Path) -> None:
    old_repo = repository(tmp_path, "engineering")
    commit_files(old_repo, {"AGENTS.md": b"x" * 130_000, "docs/AGENTS.md": b"Short.\n"})
    other_repo = repository(tmp_path, "platform")
    commit_files(other_repo, {"AGENTS.md": b"Run the checks.\n", CODING_STANDARD: b"Prefer direct code.\n"})
    service = service_with(tmp_path, FakeEngine())
    project = add_product(service, tmp_path)
    old, other = add_source(service, old_repo, "Engineering"), add_source(service, other_repo, "Platform")
    save_unchecked(service, project.id, {old: ["AGENTS.md"]})

    assert service.projects.update(project.id, ProjectUpdateRequest(name="Renamed")).name == "Renamed"
    service.skill_library.set_project_items(project.id, other, ["AGENTS.md", CODING_STANDARD])
    service.skill_library.set_project_items(project.id, old, ["AGENTS.md", "docs/AGENTS.md"])
    commit_files(other_repo, {"AGENTS.md": b"Run every check.\n"})
    service.skill_library.refresh(other)
    assert service.skill_library.apply_update(other).update_available is False

    enabled = {item.source_id: item.enabled_paths for item in service.projects.get(project.id).skill_sources}
    assert enabled == {old: ["AGENTS.md", "docs/AGENTS.md"], other: ["AGENTS.md", CODING_STANDARD]}


def test_old_files_over_the_limit_together_refuse_no_save_or_update_that_adds_none(tmp_path: Path) -> None:
    old_repo = repository(tmp_path, "engineering")
    commit_files(old_repo, {"AGENTS.md": b"x" * 70_000, "docs/AGENTS.md": b"x" * 70_000})
    other_repo = repository(tmp_path, "platform")
    commit_files(other_repo, {"AGENTS.md": b"Run the checks.\n", CODING_STANDARD: b"Prefer direct code.\n"})
    service = service_with(tmp_path, FakeEngine())
    project = add_product(service, tmp_path)
    old, other = add_source(service, old_repo, "Engineering"), add_source(service, other_repo, "Platform")
    save_unchecked(service, project.id, {old: ["AGENTS.md", "docs/AGENTS.md"], other: ["AGENTS.md"]})

    assert service.projects.update(project.id, ProjectUpdateRequest(name="Renamed")).name == "Renamed"
    service.skill_library.set_project_items(project.id, other, ["AGENTS.md", CODING_STANDARD])
    # An update that leaves the old files' bytes alone applies, in either source.
    for repo, source_id in ((other_repo, other), (old_repo, old)):
        commit_files(repo, {"skills/notes/SKILL.md": b"Take notes.\n"})
        service.skill_library.refresh(source_id)
        assert service.skill_library.apply_update(source_id).update_available is False


@EVERY_SAVE
def test_a_save_cant_switch_on_a_file_that_pushes_out_one_agents_get(tmp_path: Path, switch_on: SwitchOn) -> None:
    repo = repository(tmp_path, "engineering")
    commit_files(repo, {"a/AGENTS.md": b"x" * 60_000, "b/AGENTS.md": b"x" * 70_000, "c/AGENTS.md": b"x" * 70_000})
    service = service_with(tmp_path, FakeEngine())
    project = add_product(service, tmp_path)
    source_id = add_source(service, repo, "Engineering")
    save_unchecked(service, project.id, {source_id: ["b/AGENTS.md", "c/AGENTS.md"]})

    with pytest.raises(WorkspaceError, match="can’t use a/AGENTS.md from Engineering: its instruction files would "):
        switch_on(service, project.id, source_id, ["a/AGENTS.md", "b/AGENTS.md", "c/AGENTS.md"])

    [binding] = service.projects.get(project.id).skill_sources
    assert binding.enabled_paths == ["b/AGENTS.md", "c/AGENTS.md"]


@pytest.mark.parametrize("old", [b"x" * 97_000, b"caf\xe9"], ids=["too-large", "not-utf8"])
def test_an_old_file_agents_cant_load_refuses_an_update_only_once_it_changes(tmp_path: Path, old: bytes) -> None:
    repo = repository(tmp_path, "engineering")
    commit_files(repo, {"AGENTS.md": old})
    service = service_with(tmp_path, FakeEngine())
    project = add_product(service, tmp_path)
    source_id = add_source(service, repo, "Engineering")
    save_unchecked(service, project.id, {source_id: ["AGENTS.md"]})

    commit_files(repo, {"skills/notes/SKILL.md": b"Take notes.\n"})
    service.skill_library.refresh(source_id)
    assert service.skill_library.apply_update(source_id).update_available is False

    commit_files(repo, {"AGENTS.md": old + b"y"})
    service.skill_library.refresh(source_id)
    with pytest.raises(WorkspaceError, match="Product can’t use AGENTS.md from Engineering"):
        service.skill_library.apply_update(source_id)


def test_an_update_applies_without_a_sandbox_when_git_has_a_filter(tmp_path: Path, monkeypatch) -> None:
    """Git for Windows sets one for LFS, and a sandbox that can't start there would refuse every update."""
    repo = repository(tmp_path, "engineering")
    commit_files(repo, {"AGENTS.md": b"Rules.\n"})
    service = service_with(tmp_path, FakeEngine())
    source_id = add_source(service, repo, "Engineering")
    commit_files(repo, {"skills/notes/SKILL.md": b"Take notes.\n"})
    service.skill_library.refresh(source_id)
    _source, clone = service.skill_library.cache_for(source_id)
    git(clone, "config", "filter.lfs.process", "git-lfs filter-process")
    monkeypatch.setattr(check_sandbox, "refuse_excluded_folder", lambda *_: pytest.fail("The update started a sandbox"))
    assert service.skill_library.apply_update(source_id).update_available is False


def test_an_update_that_grows_the_instruction_files_past_the_limit_is_refused(tmp_path: Path) -> None:
    repo = repository(tmp_path, "engineering")
    commit_files(repo, {"AGENTS.md": b"x" * 70_000, "docs/AGENTS.md": b"x" * 70_000})
    service = service_with(tmp_path, FakeEngine())
    project = add_product(service, tmp_path)
    source_id = add_source(service, repo, "Engineering")
    save_unchecked(service, project.id, {source_id: ["AGENTS.md", "docs/AGENTS.md"]})
    commit_files(repo, {"docs/AGENTS.md": b"x" * 70_001})
    service.skill_library.refresh(source_id)

    with pytest.raises(WorkspaceError, match="can’t use docs/AGENTS.md from Engineering: its instruction files would "):
        service.skill_library.apply_update(source_id)


def test_a_sources_files_keep_the_bytes_git_holds(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / "gitconfig"
    config.write_text("[core]\n\tautocrlf = true\n", encoding="utf-8")
    repo = repository(tmp_path, "engineering")
    text = b"x" * 9 + b"\n"
    commit_files(repo, {CODING_STANDARD: text * 9_600})
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    service = service_with(tmp_path, FakeEngine())
    project = add_product(service, tmp_path)
    source_id = add_source(service, repo, "Engineering")

    service.skill_library.set_project_items(project.id, source_id, [CODING_STANDARD])

    _, cache = service.skill_library.cache_for(source_id)
    assert (cache / CODING_STANDARD).stat().st_size == 96_000


@EVERY_SAVE
def test_an_old_oversize_file_can_be_switched_off(tmp_path: Path, switch_on: SwitchOn) -> None:
    repo = repository(tmp_path, "engineering")
    commit_files(repo, {"AGENTS.md": b"x" * 130_000, "docs/AGENTS.md": b"x" * 97_000})
    service = service_with(tmp_path, FakeEngine())
    project = add_product(service, tmp_path)
    source_id = add_source(service, repo, "Engineering")
    save_unchecked(service, project.id, {source_id: ["AGENTS.md", "docs/AGENTS.md"]})

    switch_on(service, project.id, source_id, ["docs/AGENTS.md"])

    [binding] = service.projects.get(project.id).skill_sources
    assert binding.enabled_paths == ["docs/AGENTS.md"]


def test_a_code_task_gets_no_standard(tmp_path: Path) -> None:
    repo = repository(tmp_path, "engineering")
    commit_files(repo, {CODING_STANDARD: b"Prefer direct code.\n", "AGENTS.md": b"Run the checks.\n"})
    engine = FakeEngine()
    service = service_with(tmp_path, engine)
    project = add_product(service, tmp_path)
    source_id = add_source(service, repo, "Engineering")
    service.skill_library.set_project_items(project.id, source_id, ["AGENTS.md", CODING_STANDARD])

    created = service.create_session(
        SessionCreateRequest(project_id=project.id, prompt="Apply the team guidance"), CREDS, "fake", "fake-model",
    )
    wait_for_status(service, created.id, SessionStatus.completed)

    assert [item.source_path for item in service.get_session(created.id).resolved_skills] == ["AGENTS.md"]
    assert "Run the checks." in engine.configs[0].developer_instructions
    assert "Prefer direct code." not in engine.configs[0].developer_instructions


def test_legacy_skill_snapshot_view_on_resume_and_fork(tmp_path: Path) -> None:
    from cowork.coding.contracts import ResolvedSkill

    service = service_with(tmp_path, FakeEngine())
    repo = repository(tmp_path, "code")
    task = service.create_session(SessionCreateRequest(path=str(repo), prompt="Review"), CREDS, "fake", "test")
    task = wait_for_status(service, task.id, SessionStatus.completed)
    snapshot = service.skill_runtime.snapshots / task.id
    for slug, marker in (("personal-copy", True), ("ordinary", False), ("small-fix", True)):
        directory = snapshot / slug
        directory.mkdir(parents=True)
        metadata = 'metadata:\n  cowork.builtin: "small-fix"\n' if marker else ""
        (directory / "SKILL.md").write_text(f"---\nname: {slug}\ndescription: Test.\n{metadata}---\n", encoding="utf-8")
    task.skill_roots = [str(snapshot)]
    task.resolved_skills = [
        ResolvedSkill(id=identity, kind="skill", name=label, origin=origin, source_path=slug,
                      source_name="Stored task", content_hash="old")
        for identity, label, origin, slug in [
            ("personal:personal-copy", "My old copy", "personal", "personal-copy"),
            ("personal:ordinary", "Ordinary", "personal", "ordinary"),
            ("factory:small-fix", "small-fix", "built_in", "small-fix"),
        ]
    ]
    task.guidance_summary = "Project playbook · 3 skills"
    service.store.save_session(task)
    source = service.get_session(task.id)
    child = service.fork_session(task.id, CREDS)
    try:
        for record in (source, child):
            assert not record.factory_owned
            assert [item.id for item in record.resolved_skills] == ["personal:ordinary", "factory:small-fix"]
            assert record.guidance_summary == "Project playbook · 2 skills"
            runtime = service.runtimes.open(record, CREDS)
            assert runtime.session_id == record.engine_session_id
        assert (Path(child.skill_roots[0]) / "small-fix" / "SKILL.md").read_bytes() == (
            snapshot / "small-fix" / "SKILL.md"
        ).read_bytes()
    finally:
        service.close_all()
