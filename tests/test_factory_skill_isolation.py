"""The general library lists Factory skills, while ordinary chat and Code keep their own skills."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from anton.core.memory.skills import SkillStore
from anton.core.tools.skill_format import parse_skill_dir
from fastapi import HTTPException
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from cowork.api.v1.endpoints.skills import _get_skill
from cowork.coding.guidance_items import is_factory_guidance
from cowork.coding.project_models import CodeProject
from cowork.coding.skill_library import SkillLibraryService
from cowork.coding.skill_models import ProjectSkillSource, TeamSkillSource
from cowork.coding.skill_runtime import SkillRuntimeResolver
from cowork.common.settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession, TenantScope
from cowork.factory.starter_skills import FACTORY_BUILTIN_ORIGIN, FACTORY_SKILL_SLUGS
from cowork.managed import ManagedFolder
from cowork.models.shared_resource import SharedResourceAttribution
from cowork.principal import Principal
from cowork.services import skill_links
from cowork.services.shared_resources import SKILL
from cowork.services.skill_access import access_row, backfill_legacy_access, stage_only_owner
from cowork.services.skill_sharing import SkillViewer
from cowork.services.skills import (
    BUILTIN_SKILLS_DIR,
    BUILTIN_SKILLS_MARKER,
    BUILTIN_RUNTIME_SIDECAR,
    CodeSkillService,
    SkillService,
    build_turn_skills,
    link_turn_skills,
    managed_turn_skill_dirs,
    shared_turn_skills,
)
from tests._turns import built_turn


@pytest.fixture(autouse=True)
def isolated_stores(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_SKILLS_DIR", str(tmp_path / "skills"))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "projects"))
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


@pytest.fixture
def org_db():
    engine = create_engine("sqlite://", poolclass=StaticPool)
    SQLModel.metadata.create_all(engine)
    yield engine
    engine.dispose()


def write_skill(store: Path, slug: str, *, origin: str | None = None) -> Path:
    directory = store / slug
    directory.mkdir(parents=True, exist_ok=True)
    metadata = f"metadata:\n  {FACTORY_BUILTIN_ORIGIN}: {origin}\n" if origin else ""
    path = directory / "SKILL.md"
    path.write_text(
        f"---\nname: {slug}\ndescription: A personal skill.\n{metadata}---\nPersonal instructions.\n",
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("previous_version", [0, 4], ids=["fresh", "upgrade"])
def test_library_lists_factory_starters_and_chat_excludes_them(tmp_path, previous_version, org_db):
    scope = TenantScope(
        org_mode=True, org_id="6ba7b810-9dad-11d1-80b4-00c04fd430c8",
        user_id="11111111-1111-4111-8111-111111111111",
    )
    catalog = SkillService(scope)
    write_skill(catalog.root, "kickoff-ticket-lk", origin="kickoff-ticket")
    write_skill(catalog.root, "kickoff-ticket-checklist")
    if previous_version:
        (catalog.root / BUILTIN_SKILLS_MARKER).write_text(str(previous_version), encoding="utf-8")

    with Session(org_db) as raw:
        remote = build_turn_skills(scope, session=ScopedSession(raw, scope))
    linked = tmp_path / "turn-skills"
    link_turn_skills(scope=scope, project_name="auth", skills_dir=linked)
    names = {item.skill.name for item in catalog.list_visible_skills()}
    assert FACTORY_SKILL_SLUGS | {"kickoff-ticket-lk"} <= names
    for delivered in (set(remote), {path.name for path in linked.iterdir()}):
        assert delivered.isdisjoint(FACTORY_SKILL_SLUGS | {"kickoff-ticket-lk"})
        assert "kickoff-ticket-checklist" in delivered


@pytest.mark.parametrize("operation", ["rename", "delete"])
def test_desktop_upgrade_preserves_a_preexisting_unrelated_skill_named_docs(tmp_path, monkeypatch, operation):
    catalog = SkillService(LOCAL_SCOPE)
    user_file = write_skill(catalog.root, "docs")
    original = user_file.read_bytes()
    write_skill(catalog.root, "my-docs-copy", origin="docs")
    catalog._copy_builtin_skills(seeded_version=4)
    existing = tmp_path / "projects" / "auth"
    existing.mkdir(parents=True)
    monkeypatch.setattr(skill_links, "_external_project_dirs", lambda: {})
    stale = existing / "skills" / "my-docs-copy"
    skill_links._ensure_symlink(stale, catalog.root / "my-docs-copy")
    repo_skill = write_skill(tmp_path / "repo-owned", "feature")
    repo_link = existing / "skills" / "feature"
    skill_links._ensure_symlink(repo_link, repo_skill.parent)
    skills = catalog.list_skills()
    skill_links.reconcile_all(skills)
    assert not stale.exists()
    assert repo_link.resolve() == repo_skill.parent
    assert user_file.read_bytes() == original
    assert (existing / "skills" / "docs" / "SKILL.md").read_bytes() == original
    assert not (existing / "skills" / "kickoff-ticket").exists()

    new_project = tmp_path / "projects" / "other"
    new_project.mkdir()
    skill_links.reconcile_project(new_project, skills)
    assert (new_project / "skills" / "docs").is_dir()
    assert not (new_project / "skills" / "my-docs-copy").exists()
    assert not (new_project / "skills" / "kickoff-ticket").exists()

    if operation == "rename":
        catalog.update_skill("feature", label="my-feature")
    else:
        assert catalog.delete_skill("feature")
    assert repo_link.resolve(strict=True) == repo_skill.parent


async def test_chat_reads_only_ordinary_skills_from_the_project(tmp_path, monkeypatch):
    def populate(project):
        skills = project / "skills"
        write_skill(skills, "ordinary")
        write_skill(skills, "marked", origin="docs")
        source = write_skill(tmp_path / "external", "marked-link", origin="feature")
        skill_links._make_dir_link(skills / "marked-link", source.parent)

    async with built_turn(monkeypatch=monkeypatch, tmp_path=tmp_path, scope=None, before_build=populate) as turn:
        settings = turn.config.settings
        store = SkillStore(root=settings.skills_root, extra_roots=settings.skills_extra_roots)
        assert store.load("ordinary").declarative_md.strip() == "Personal instructions."
        assert store.load("marked") is None
        assert store.load("marked-link") is None
        assert {"marked", "marked-link"}.isdisjoint(row["label"] for row in store.list_summaries())
        project_skills = Path(turn.project.path) / "skills"
        assert (project_skills / "marked" / "SKILL.md").is_file()
        assert skill_links._is_dir_link(project_skills / "marked-link")


def test_shared_personal_copy_stays_out_of_the_turn(tmp_path, monkeypatch):
    catalog = SkillService(LOCAL_SCOPE)
    shared = tmp_path / "someone-elses-store"
    paths = (
        write_skill(shared, "their-build", origin="kickoff-ticket"),
        write_skill(shared, "docs"),
    )
    monkeypatch.setattr(catalog, "shared_with_owner", lambda: {p.parent.name: p.parent for p in paths})
    assert [skill.slug for skill in shared_turn_skills(service=catalog, project_name="auth")] == ["docs"]


@pytest.mark.parametrize("newline", [b"\n", b"\r\n", b"\r"])
def test_managed_folder_lists_a_factory_copy_but_only_installs_the_ordinary_skill(tmp_path, newline):
    folder = ManagedFolder.at(tmp_path / "managed")
    paths = (
        write_skill(folder.skills_dir, "their-build", origin="kickoff-ticket"),
        write_skill(folder.skills_dir, "docs"),
    )
    for path in paths:
        path.write_bytes(path.read_text(encoding="utf-8").encode().replace(b"\n", newline))
    assert set(folder.skill_dirs()) == {"their-build", "docs"}
    assert set(managed_turn_skill_dirs(folder)) == {"docs"}


@pytest.mark.parametrize("marker", [None, "docs"])
def test_a_new_reserved_name_keeps_an_existing_private_skills_audience(org_deployment, org_db, marker):
    org = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
    owner = "11111111-1111-4111-8111-111111111111"
    other = "22222222-2222-4222-8222-222222222222"
    owner_scope = TenantScope(org_mode=True, org_id=org, user_id=owner)
    store = SkillService(owner_scope)
    draft = write_skill(store.root, "docs", origin=marker)
    before = draft.read_bytes()
    (store.root / BUILTIN_SKILLS_MARKER).write_text("4", encoding="utf-8")
    with Session(org_db) as raw:
        owner_db = ScopedSession(raw, owner_scope)
        stage_only_owner(owner_db, slug="docs", owner_user_id=owner)
        owner_db.commit()
        assert store.ensure_builtin_skills()
        owner_view = SkillViewer(user_id=owner)
        response = _get_skill(
            owner_db, skill_id="docs", principal=Principal(user_id=owner, org_id=org), viewer=owner_view,
        )
        assert response["declarative"].strip() == "Personal instructions."
        assert response["access"]["orgAllowed"] is False
        assert response["capabilities"]["canEdit"] is False
        assert ("docs" in build_turn_skills(owner_scope, viewer=owner_view, session=owner_db)) == (marker is None)
    other_scope = TenantScope(org_mode=True, org_id=org, user_id=other)
    with Session(org_db) as raw:
        other_db = ScopedSession(raw, other_scope)
        viewer = SkillViewer(user_id=other)
        with pytest.raises(HTTPException) as refused:
            _get_skill(other_db, skill_id="docs", principal=Principal(user_id=other, org_id=org), viewer=viewer)
        assert refused.value.status_code == 404
        assert "docs" not in build_turn_skills(other_scope, viewer=viewer, session=other_db)
    assert draft.read_bytes() == before


@pytest.mark.parametrize("yaml_size, accepted", [(64 * 1024, True), (64 * 1024 + 1, False)])
def test_factory_header_limit_matches_anton_with_padded_delimiters(tmp_path, yaml_size, accepted):
    skill_dir = tmp_path / "my-docs"
    skill_dir.mkdir()
    yaml = "name: my-docs\ndescription: Instructions\nmetadata:\n  cowork.builtin: docs\n#"
    # Multibyte comment text and CR-only lines exercise Anton's character limit.
    yaml += "é" * (yaml_size - len(yaml))
    delimiter = "---" + " " * 5_000
    (skill_dir / "SKILL.md").write_bytes(f"{delimiter}\r{yaml}\r{delimiter}\rBody.".replace("\n", "\r").encode())
    assert (parse_skill_dir(skill_dir) is not None) == accepted
    assert is_factory_guidance(skill_dir, "SKILL.md") == accepted


def test_unclaimed_folder_with_a_private_resource_keeps_its_audience(org_deployment, org_db):
    org = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
    member = "11111111-1111-4111-8111-111111111111"
    scope = TenantScope(org_mode=True, org_id=org, user_id=member)
    catalog = SkillService(scope)
    catalog.ensure_builtin_skills()
    # Usage counters accompany a shipped skill. An unrelated resource is
    # a different case even when the visible Markdown is byte-for-byte public.
    SkillStore(root=catalog.root).increment_recommended("feature")
    counters = catalog.root / "feature" / BUILTIN_RUNTIME_SIDECAR
    assert json.loads(counters.read_text())["total_recalls"] == 1
    (catalog.root / "docs" / "private-reference.md").write_text("Organization-only draft.", encoding="utf-8")
    with Session(org_db) as raw:
        db = ScopedSession(raw, scope)
        backfill_legacy_access(db, lambda: [])
        reader = SkillService(scope, viewer=SkillViewer(user_id=member), session=db)
        listed = {entry.catalog_id for entry in reader.list_visible_skills()}
        assert {"cowork-factory:feature", "cowork-factory:docs"} <= listed
        assert "docs" not in listed
        with pytest.raises(HTTPException) as refused:
            _get_skill(db, skill_id="docs", principal=Principal(user_id=member, org_id=org), viewer=reader.viewer)
        assert refused.value.status_code == 404
        assert "docs" not in build_turn_skills(scope, session=db, viewer=reader.viewer)


def test_collision_that_predates_org_sharing_keeps_its_original_audience(org_deployment, org_db):
    org = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
    member = "11111111-1111-4111-8111-111111111111"
    scope = TenantScope(org_mode=True, org_id=org, user_id=member)
    catalog = SkillService(scope)
    write_skill(catalog.root, "docs")
    (catalog.root / BUILTIN_SKILLS_MARKER).write_text("4", encoding="utf-8")
    with Session(org_db) as raw:
        db = ScopedSession(raw, scope)
        db.add(SharedResourceAttribution(resource_kind=SKILL, resource_key="feature", created_by_id=member))
        db.commit()
        member_view = SkillViewer(user_id=member)
        assert "docs" in build_turn_skills(scope, session=db, viewer=member_view)
        assert access_row(db, "docs").org_allowed
        assert access_row(db, "feature").org_allowed
        assert access_row(db, "kickoff-ticket") is None
        response = _get_skill(db, skill_id="docs", principal=Principal(user_id=member, org_id=org), viewer=member_view)
        assert response["declarative"].strip() == "Personal instructions."
        assert response["access"]["orgAllowed"] is True


def test_collision_after_the_legacy_backfill_keeps_its_attributed_owner(org_deployment, org_db):
    org = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
    owner = "11111111-1111-4111-8111-111111111111"
    other = "22222222-2222-4222-8222-222222222222"
    scope = TenantScope(org_mode=True, org_id=org, user_id=owner)
    catalog = SkillService(scope)
    with Session(org_db) as raw:
        db = ScopedSession(raw, scope)
        backfill_legacy_access(db, lambda: [])
        write_skill(catalog.root, "docs")
        db.add(SharedResourceAttribution(resource_kind=SKILL, resource_key="docs", created_by_id=owner))
        db.commit()
        assert "docs" in build_turn_skills(scope, viewer=SkillViewer(user_id=owner), session=db)
    other_scope = TenantScope(org_mode=True, org_id=org, user_id=other)
    with Session(org_db) as raw:
        other_db = ScopedSession(raw, other_scope)
        assert "docs" not in build_turn_skills(other_scope, viewer=SkillViewer(user_id=other), session=other_db)


def test_code_selects_unrelated_project_and_personal_skills_with_factory_names(tmp_path):
    code = CodeSkillService(LOCAL_SCOPE)
    write_skill(code.root, "tests")
    write_skill(code.root, "my-start", origin="start-work")
    cache = tmp_path / "source"
    team_skill = write_skill(cache, "docs")
    copy = write_skill(cache, "their-start", origin="start-work")
    packaged = cache / "feature" / "SKILL.md"
    packaged.parent.mkdir()
    packaged.write_bytes((BUILTIN_SKILLS_DIR / "feature" / "SKILL.md").read_bytes())
    source = TeamSkillSource(
        id="team", name="Engineering", repository="sample", applied_revision="abc",
        available_revision="abc", cache_path=str(cache),
    )
    library = Mock(spec=SkillLibraryService)
    library.root = tmp_path / "library"
    library.cache_for.return_value = (source, cache)
    project = CodeProject(
        id="auth", name="auth", skill_sources=[
            ProjectSkillSource(source_id=source.id, enabled_paths=[
                path.relative_to(cache).as_posix() for path in (team_skill, copy, packaged)
            ]),
        ],
    )
    resolution = SkillRuntimeResolver(library).resolve("ordinary-code", project, code)
    expected = {"docs", "tests", "thermo-nuclear-code-quality-review"}
    assert {item.source_path for item in resolution.items} == {
        "docs/SKILL.md", "tests", "thermo-nuclear-code-quality-review",
    }
    assert {folder.name for folder in Path(resolution.roots[0]).iterdir()} == expected
