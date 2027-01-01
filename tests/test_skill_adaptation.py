"""Adapting a Factory built-in skill: the person's own version under the built-in's name.

The service half (cowork.services.skill_adaptation) runs on a desktop store
seeded from a copy of the packaged starter folders, so a test can ship a
change to one built-in. The routes half drives the skills routes through the
whole HTTP stack, on the desktop and where builtins are immutable.
"""

from __future__ import annotations

import errno
import logging
import os
import shutil
from collections import Counter
from pathlib import Path
from typing import NamedTuple

import pytest
import yaml
from fastapi import HTTPException
from fastapi.testclient import TestClient

import cowork.services.skills as skills_mod
from cowork import app_secret
from cowork.coding.contracts import ResolvedSkill
from cowork.coding.git_transport import is_local_git_source
from cowork.coding.project_models import CodeProject
from cowork.coding.project_store import CodeProjectStore
from cowork.coding.skill_layers import REPLACED_TEAM, FolderFile, SkillLayers, TeamLayerSource
from cowork.coding.skill_library import SkillLibraryService
from cowork.coding.skill_models import ProjectSkillSource
from cowork.coding.skill_runtime import SkillRuntimeResolver, resolve_factory_graph
from cowork.common.paths import desktop_coding_root
from cowork.common.settings.app_settings import get_app_settings
from cowork.common.structured_logging import EVENT_FIELDS
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession, TenantScope
from cowork.db.session import get_open_session
from cowork.factory.stage_steps import default_steps
from cowork.factory.starter_skills import FACTORY_BUILTIN_ORIGIN, FACTORY_SKILL_SLUGS
from cowork.schemas.skills import SkillUpdateRequest
from cowork.services import skill_adaptation
from cowork.services.skills import SkillStoreFolders
from cowork.factory.contract import PLUGIN_SKILL_FILES_MAX
from cowork.services.skill_adaptation import (
    ADAPT_FORM_UNAVAILABLE,
    ADAPT_UNAVAILABLE,
    ADAPTED_FORM,
    ADAPTED_FROM,
    NOT_ADAPTED,
    TEAM_SKILL_NOT_FOUND,
    TEAM_SOURCE_MOVING,
    TEAM_THIN_HEADER,
    TEAM_THIN_HEADER_MISSING,
    THIN_CHANGES_MISSING,
    AdaptRefusal,
    THIN_HEADER,
    THIN_HEADER_MISSING,
    AdaptationConflict,
    AdaptationState,
    AdaptedForm,
    ThinHeaderMissing,
    adapt,
    adaptation_of,
    already_named,
    already_replaces,
    builtin_edit_refusal,
    is_builtin_as_shipped,
    builtin_update,
    keep_mine,
    reset,
    team_name_mismatch,
    team_name_unusable,
    thin_body_refusal,
)
from cowork.services.skills import (
    BUILTIN_SKILLS_VERSION,
    SHARED_SKILL_REFUSAL,
    CodeSkillService,
    SkillAlreadyExistsError,
    SkillImmutableError,
    SkillNotFoundError,
    SkillService,
    builtin_fingerprint,
)
from tests._launch_handoff import PROOF, TOKEN
from tests.test_coding_skill_library import git, repository

SLUG = "kickoff-ticket"
SKILLS = "/api/v1/skills"
CODE = "X-MindsHub-Error-Code"
WINDOW = {app_secret.WINDOW_PROOF_HEADER: PROOF}


# ── fixtures and helpers ─────────────────────────────────────────────────────


def _folders(service: SkillService) -> SkillStoreFolders:
    """The folders the routes hand the adaptation functions: built from the service's scope
    and store name, as SkillStoreFolders.for_scope builds them for a request."""
    return SkillStoreFolders.for_scope(service._scope, store=service.store_name)



@pytest.fixture
def package(tmp_path, monkeypatch) -> Path:
    """A copy of the packaged starter folders, which the store reads in their place, so a
    test can ship a change to one built-in (ship_a_change)."""
    root = tmp_path / "package"
    shutil.copytree(skills_mod.BUILTIN_SKILLS_DIR, root)
    monkeypatch.setattr(skills_mod, "BUILTIN_SKILLS_DIR", root)
    skills_mod._packaged_factory_skill.cache_clear()
    yield root
    skills_mod._packaged_factory_skill.cache_clear()


@pytest.fixture
def stores(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("COWORK_SKILLS_DIR", str(tmp_path / "home" / "skills"))
    monkeypatch.setenv("COWORK_PROJECTS_DIR", str(tmp_path / "home" / "projects"))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.delenv("COWORK_MANAGED_DIR", raising=False)
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


@pytest.fixture
def desktop(stores, monkeypatch):
    """The desktop sidecar: local tenancy, no trusted identity."""
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.delenv("COWORK_TRUST_IDENTITY_HEADERS", raising=False)
    get_app_settings.cache_clear()


def seeded(skills_dir: Path | None = None, *, monkeypatch=None) -> SkillService:
    """The desktop store, seeded with every packaged built-in, as boot seeds it. A
    ``skills_dir`` makes a second store there."""
    if skills_dir is not None:
        monkeypatch.setenv("COWORK_SKILLS_DIR", str(skills_dir))
        get_app_settings.cache_clear()
    service = SkillService(LOCAL_SCOPE)
    service._copy_builtin_skills()
    return service


def body_for(slug: str, form: AdaptedForm) -> str:
    if form == AdaptedForm.THIN:
        return f"\n{THIN_HEADER}\n\n- Keep {slug} to one page.\n"
    return f"\n# My {slug}\n\nMy own steps, in my words.\n"


def ship_a_change(package: Path, slug: str) -> None:
    """The next release changes ``slug``'s shipped text."""
    skill_md = package / slug / "SKILL.md"
    skill_md.write_text(skill_md.read_text(encoding="utf-8") + "\nA step the next release adds.\n", encoding="utf-8")
    skills_mod._packaged_factory_skill.cache_clear()


def source_of(package: Path, slug: str = SLUG) -> str:
    return "built-in@" + builtin_fingerprint(package / slug)


def skill_md(service: SkillService, slug: str = SLUG) -> Path:
    return service.root / slug / "SKILL.md"


def frontmatter_and_body(path: Path) -> tuple[dict, str]:
    """The SKILL.md's frontmatter as YAML reads it, and its body as written."""
    _, frontmatter, body = path.read_text(encoding="utf-8").split("---\n", 2)
    return yaml.safe_load(frontmatter), body


def starting_texts(service: SkillService, slug: str = SLUG) -> Path:
    return service.root.parent / "skill-bases" / slug


def tree(root: Path) -> dict[str, bytes | None]:
    """Every entry under ``root`` by relative path, with a file's bytes and None for a folder."""
    return {
        path.relative_to(root).as_posix(): None if path.is_dir() else path.read_bytes()
        for path in sorted(root.rglob("*"))
    }


# ── the per-skill comparison ─────────────────────────────────────────────────


def test_a_change_to_one_built_in_flags_only_the_versions_made_from_it(package, desktop, monkeypatch, tmp_path):
    """Both ways: all 24 Factory names adapted in both forms, 48 cells, then the next
    release changes kickoff-ticket alone."""
    assert len(FACTORY_SKILL_SLUGS) == 24 and "debug" in FACTORY_SKILL_SLUGS
    forms = {form: seeded(tmp_path / form.value / "skills", monkeypatch=monkeypatch) for form in AdaptedForm}
    for form, service in forms.items():
        for slug in sorted(FACTORY_SKILL_SLUGS):
            adapt(service=service, folders=_folders(service), slug=slug, form=form, body=body_for(slug, form))

    # The release that ships the change raises the set's version too, as every release that
    # changes a built-in does; no state reads it.
    monkeypatch.setattr(skills_mod, "BUILTIN_SKILLS_VERSION", BUILTIN_SKILLS_VERSION + 1)
    ship_a_change(package, SLUG)

    states = {
        (form, slug): adaptation_of(service, service.get_skill(slug), folders=_folders(service)).state
        for form, service in forms.items()
        for slug in FACTORY_SKILL_SLUGS
    }
    assert len(states) == 48
    assert states[(AdaptedForm.COPY, SLUG)] == AdaptationState.UPDATE_AVAILABLE
    assert states[(AdaptedForm.THIN, SLUG)] == AdaptationState.SOURCE_CHANGED
    others = {cell: state for cell, state in states.items() if cell != (AdaptedForm.COPY, SLUG)}
    assert len(others) == 47
    false_flags = [cell for cell, state in others.items() if state == AdaptationState.UPDATE_AVAILABLE]
    assert len(false_flags) == 0, false_flags
    up_to_date = [cell for cell, state in others.items() if state == AdaptationState.UP_TO_DATE]
    assert len(up_to_date) == 46
    assert states[(AdaptedForm.COPY, "debug")] == states[(AdaptedForm.THIN, "debug")] == AdaptationState.UP_TO_DATE


def test_the_thin_header_is_the_line_the_desktop_mirrors():
    """mindsdb/cowork's skillAdaptContract.ts pins the same line as ADAPT_THIN_HEADER."""
    assert THIN_HEADER == "Follow `replaced/built-in.md`, with these changes:"


SETTINGS_ONLY = [{"enabled": False}, {"projects": ["auth"]}, {"enabled": False, "projects": ["auth"]}]


@pytest.mark.parametrize("settings", SETTINGS_ONLY, ids=["turned-off", "linked", "both"])
def test_a_built_in_changed_only_in_its_settings_is_still_the_built_in(package, desktop, settings):
    """Turning a built-in off or linking it into a project rewrites its SKILL.md, so it is
    no longer the packaged copy byte for byte, but it is no adaptation: no copy to flag, and
    no Reset. It can still be adapted, and the settings carry over."""
    service = seeded()
    changed = service.update_skill(SLUG, **settings)
    assert not service.is_packaged_skill(changed)

    assert adaptation_of(service, changed, folders=_folders(service)) is None
    assert is_builtin_as_shipped(service, changed, folders=_folders(service))
    with pytest.raises(AdaptationConflict, match=NOT_ADAPTED):
        reset(service=service, folders=_folders(service), slug=SLUG)
    with pytest.raises(AdaptationConflict, match=NOT_ADAPTED):
        keep_mine(service=service, folders=_folders(service), slug=SLUG)

    adapted = adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.COPY, body=body_for(SLUG, AdaptedForm.COPY))
    assert (adapted.enabled, adapted.projects) == (changed.enabled, changed.projects)
    assert adaptation_of(service, adapted, folders=_folders(service)).state == AdaptationState.UP_TO_DATE
    assert not is_builtin_as_shipped(service, adapted, folders=_folders(service))


def test_turning_every_built_in_off_flags_none_and_an_edit_still_flags(package, desktop):
    """Both ways over all 24 names: each built-in turned off reads as no adaptation and can
    be adapted; the same built-in with one word of its text changed reads as a copy."""
    service = seeded()
    for slug in sorted(FACTORY_SKILL_SLUGS):
        service.update_skill(slug, enabled=False)
    flagged = [slug for slug in FACTORY_SKILL_SLUGS if adaptation_of(service, service.get_skill(slug), folders=_folders(service)) is not None]
    assert flagged == []
    assert all(is_builtin_as_shipped(service, service.get_skill(slug), folders=_folders(service)) for slug in FACTORY_SKILL_SLUGS)

    edited = service.update_skill(SLUG, description="My own description.")
    assert adaptation_of(service, edited, folders=_folders(service)).state == AdaptationState.UPDATE_AVAILABLE
    assert not is_builtin_as_shipped(service, edited, folders=_folders(service))


def test_a_built_in_with_an_extra_file_is_no_longer_the_built_in(package, desktop):
    service = seeded()
    service.update_skill(SLUG, enabled=False)
    (service.root / SLUG / "notes.md").write_text("Mine.\n", encoding="utf-8")
    skill = service.get_skill(SLUG)
    assert adaptation_of(service, skill, folders=_folders(service)).state == AdaptationState.UPDATE_AVAILABLE
    assert not is_builtin_as_shipped(service, skill, folders=_folders(service))


@pytest.mark.parametrize("form", list(AdaptedForm), ids=lambda form: form.value)
def test_the_state_reads_the_recorded_form_and_source(package, desktop, form):
    service = seeded()
    adapted = adapt(service=service, folders=_folders(service), slug=SLUG, form=form, body=body_for(SLUG, form))
    assert adaptation_of(service, adapted, folders=_folders(service)).state == AdaptationState.UP_TO_DATE
    ship_a_change(package, SLUG)
    changed = adaptation_of(service, service.get_skill(SLUG), folders=_folders(service))
    assert changed.form == form
    assert changed.adapted_from != changed.current == source_of(package)
    expected = AdaptationState.SOURCE_CHANGED if form == AdaptedForm.THIN else AdaptationState.UPDATE_AVAILABLE
    assert changed.state == expected


def test_only_an_adapted_factory_skill_has_an_adaptation(package, desktop):
    service = seeded()
    # The packaged copy itself.
    assert adaptation_of(service, service.get_skill(SLUG), folders=_folders(service)) is None
    # A name outside the Factory set, carrying a Factory origin all the same.
    service.create_skill("my-notes", "Notes.")
    notes = service.get_skill("my-notes")
    notes.metadata[FACTORY_BUILTIN_ORIGIN] = "my-notes"
    assert adaptation_of(service, notes, folders=_folders(service)) is None
    # A Factory name whose skill names another built-in as its origin, or none.
    debug = service.update_skill("debug", instructions="Mine.")
    debug.metadata[FACTORY_BUILTIN_ORIGIN] = SLUG
    assert adaptation_of(service, debug, folders=_folders(service)) is None
    debug.metadata.pop(FACTORY_BUILTIN_ORIGIN)
    assert adaptation_of(service, debug, folders=_folders(service)) is None


@pytest.mark.parametrize(
    "metadata",
    [{}, {ADAPTED_FORM: "copy"}, {ADAPTED_FORM: "thin"}, {ADAPTED_FORM: "sideways", ADAPTED_FROM: "built-in@x"}],
    ids=["no-keys", "no-source", "thin-no-source", "unknown-form"],
)
def test_a_copy_edited_before_adapt_reads_as_a_copy_with_an_update(package, desktop, metadata):
    service = seeded()
    edited = service.update_skill(SLUG, instructions="\nMy edits from before Adapt.\n")
    edited.metadata.update(metadata)
    adaptation = adaptation_of(service, edited, folders=_folders(service))
    assert (adaptation.form, adaptation.adapted_from, adaptation.state) == (
        AdaptedForm.COPY, None, AdaptationState.UPDATE_AVAILABLE,
    )


def test_a_store_read_error_is_never_read_as_not_adapted(package, desktop, monkeypatch):
    """A failed read of the store's copy raises from every change and from DELETE's
    choice between Reset and removal, and leaves the folder as it was."""
    service = seeded()
    skill = service.get_skill(SLUG)
    before = skill_md(service).read_bytes()

    def unreadable(self, slug, expected):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(SkillService, "_matches_factory_files", unreadable)
    # The listing's reader keeps its answer.
    assert service.is_packaged_skill(skill) is False
    with pytest.raises(OSError):
        service.is_packaged_skill(skill, strict=True)
    with pytest.raises(OSError):
        adaptation_of(service, skill, folders=_folders(service))
    for change in (
        lambda: adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.COPY, body="Mine."),
        lambda: reset(service=service, folders=_folders(service), slug=SLUG),
    ):
        with pytest.raises(OSError):
            change()
    assert skill_md(service).read_bytes() == before
    assert not starting_texts(service).exists()


# ── Adapt ────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("seeded_copy", [True, False], ids=["over-the-seeded-copy", "folder-absent"])
@pytest.mark.parametrize("form", list(AdaptedForm), ids=lambda form: form.value)
def test_adapt_writes_the_package_frontmatter_the_body_and_the_two_keys(package, desktop, form, seeded_copy):
    service = seeded()
    if seeded_copy:
        (service.root / SLUG / "stats.json").write_text('{"total_recalls": 3}')
    else:
        shutil.rmtree(service.root / SLUG)
    before = {path.name for path in service.root.iterdir()}
    body = body_for(SLUG, form)

    adapt(service=service, folders=_folders(service), slug=SLUG, form=form, body=body)

    frontmatter, written_body = frontmatter_and_body(skill_md(service))
    shipped, _ = frontmatter_and_body(package / SLUG / "SKILL.md")
    assert written_body == body
    if form == AdaptedForm.THIN:
        assert written_body.lstrip().splitlines()[0] == THIN_HEADER
    assert (frontmatter["name"], frontmatter["description"]) == (shipped["name"], shipped["description"])
    metadata = frontmatter["metadata"]
    assert metadata[FACTORY_BUILTIN_ORIGIN] == SLUG
    assert metadata[ADAPTED_FROM] == source_of(package)
    assert metadata[ADAPTED_FORM] == form.value
    assert {key: metadata[key] for key in shipped["metadata"]} == shipped["metadata"]
    assert all(isinstance(value, str) for value in metadata.values()), metadata
    # One folder for the name and nothing else new in the store.
    assert {path.name for path in service.root.iterdir()} == before | {SLUG}
    expected_files = ["SKILL.md", "stats.json"] if seeded_copy else ["SKILL.md"]
    assert sorted(path.name for path in (service.root / SLUG).iterdir()) == expected_files
    # The shipped text it started from, beside the store.
    kept = starting_texts(service)
    assert [path.name for path in kept.iterdir()] == [source_of(package).removeprefix("built-in@") + ".md"]
    assert next(kept.iterdir()).read_bytes() == (package / SLUG / "SKILL.md").read_bytes()


def test_a_thin_body_without_its_first_line_or_a_change_is_refused_and_writes_nothing(package, desktop):
    service = seeded()
    before = skill_md(service).read_bytes()
    for body in ("Keep it short.", f"Intro.\n{THIN_HEADER}\n", f"{THIN_HEADER} and more\n- Short.\n", ""):
        with pytest.raises(ThinHeaderMissing, match=f"^{THIN_HEADER_MISSING}$"):
            adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.THIN, body=body)
    for body in (THIN_HEADER, f"{THIN_HEADER}\n", f"\ufeff{THIN_HEADER}\r\n \r\n\t\n"):
        with pytest.raises(ThinHeaderMissing, match=f"^{THIN_CHANGES_MISSING}$"):
            adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.THIN, body=body)
    assert skill_md(service).read_bytes() == before
    assert not starting_texts(service).exists()
    # A byte order mark, leading whitespace, trailing spaces and a Windows line ending still
    # begin with the line.
    adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.THIN, body=f"\ufeff\n  {THIN_HEADER} \t\r\n- Short.\r\n")


THIN_BODIES = {
    "plain": (f"{THIN_HEADER}\n- Short.\n", None),
    "trailing-space": (f"{THIN_HEADER}  \n- Short.\n", None),
    "carriage-return": (f"{THIN_HEADER}\r\n- Short.\r\n", None),
    "byte-order-mark": (f"\ufeff{THIN_HEADER}\n- Short.\n", None),
    "all-three": (f"\ufeff\n {THIN_HEADER} \r\n\n- Short.\n", None),
    "header-only": (f"{THIN_HEADER}\n", THIN_CHANGES_MISSING),
    "header-no-newline": (THIN_HEADER, THIN_CHANGES_MISSING),
    "header-then-blank-lines": (f"{THIN_HEADER}\r\n  \r\n\t\n", THIN_CHANGES_MISSING),
    "byte-order-mark-header-only": (f"\ufeff{THIN_HEADER} \r\n", THIN_CHANGES_MISSING),
    "no-header": ("- Short.\n", THIN_HEADER_MISSING),
    "header-with-more": (f"{THIN_HEADER} now\n- Short.\n", THIN_HEADER_MISSING),
    "header-second": (f"Intro.\n{THIN_HEADER}\n- Short.\n", THIN_HEADER_MISSING),
}


@pytest.mark.parametrize("case", list(THIN_BODIES))
def test_the_thin_check_reads_the_first_line_and_wants_a_change(case):
    body, refusal = THIN_BODIES[case]
    assert thin_body_refusal(body) == refusal


def test_adapt_refuses_a_name_already_replaced_and_a_name_outside_the_factory_set(package, desktop):
    service = seeded()
    adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.COPY, body="Mine.")
    adapted = skill_md(service).read_bytes()
    for form in AdaptedForm:
        with pytest.raises(AdaptationConflict, match=f"^{already_replaces(SLUG)}$"):
            adapt(service=service, folders=_folders(service), slug=SLUG, form=form, body=body_for(SLUG, form))
    assert skill_md(service).read_bytes() == adapted

    for slug in ("pdf", "my-notes"):
        with pytest.raises(SkillNotFoundError):
            adapt(service=service, folders=_folders(service), slug=slug, form=AdaptedForm.COPY, body="Mine.")
    assert not (service.root / "my-notes").exists()


def test_adapt_refuses_a_folder_it_cant_read_as_the_packaged_copy(package, desktop):
    """A SKILL.md the store can't parse, and a folder that is another name's through a link."""
    service = seeded()
    skill_md(service).write_text("not a skill", encoding="utf-8")
    with pytest.raises(AdaptationConflict, match=already_replaces(SLUG)):
        adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.COPY, body="Mine.")
    assert skill_md(service).read_text(encoding="utf-8") == "not a skill"

    shutil.rmtree(service.root / SLUG)
    (service.root / SLUG).symlink_to(service.root / "debug")
    debug = skill_md(service, "debug").read_bytes()
    with pytest.raises(AdaptationConflict, match=already_replaces(SLUG)):
        adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.COPY, body="Mine.")
    assert skill_md(service, "debug").read_bytes() == debug


def test_adapt_into_a_folder_made_since_it_looked_is_refused(package, desktop, monkeypatch):
    """A folder another request creates between the check and the write. The starting texts
    stay exactly as they were: the new one goes again, and an older one is never pruned."""
    import cowork.services.skill_adaptation as adaptation_mod

    service = seeded()
    before = skill_md(service).read_bytes()
    # A starting text kept from before, as a Reset whose last step failed leaves it.
    older = starting_texts(service) / ("0" * 64 + ".md")
    older.parent.mkdir(parents=True)
    older.write_text("An earlier release's text.\n", encoding="utf-8")
    texts = tree(service.root.parent / "skill-bases")
    monkeypatch.setattr(adaptation_mod.os.path, "lexists", lambda path: False)
    with pytest.raises(AdaptationConflict, match=already_replaces(SLUG)):
        adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.COPY, body="Mine.")
    assert skill_md(service).read_bytes() == before
    assert tree(service.root.parent / "skill-bases") == texts


@pytest.mark.parametrize("leftover", ["empty", "write-temp"])
def test_adapt_over_a_folder_a_crashed_create_left_adapts_as_if_it_were_absent(package, desktop, leftover):
    """A create that stops before its rename leaves the folder and at most its temp file,
    with no SKILL.md. Adapt discards it, as the store discards such a folder."""
    service = seeded()
    shutil.rmtree(service.root / SLUG)
    (service.root / SLUG).mkdir()
    if leftover == "write-temp":
        (service.root / SLUG / ".SKILL.md.k2j3q9.tmp").write_text("---\nname: kick", encoding="utf-8")

    adapted = adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.COPY, body="Mine.")

    assert sorted(path.name for path in (service.root / SLUG).iterdir()) == ["SKILL.md"]
    assert adaptation_of(service, adapted, folders=_folders(service)).state == AdaptationState.UP_TO_DATE


def test_adapt_keeps_a_folder_that_holds_a_persons_files_but_no_skill(package, desktop):
    """Both ways: a folder with no SKILL.md that holds anything but a write's temp file is
    someone's, so Adapt refuses it and leaves it as it is."""
    service = seeded()
    shutil.rmtree(service.root / SLUG)
    (service.root / SLUG).mkdir()
    (service.root / SLUG / "notes.md").write_text("Mine.\n", encoding="utf-8")
    with pytest.raises(AdaptationConflict, match=already_replaces(SLUG)):
        adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.COPY, body="Mine.")
    assert sorted(path.name for path in (service.root / SLUG).iterdir()) == ["notes.md"]


def test_every_change_refuses_a_name_the_managed_folder_holds(package, desktop, managed_dir):
    service = seeded()
    shutil.copytree(package / SLUG, managed_dir.skills_dir / SLUG)
    before = skill_md(service).read_bytes()
    for change in (
        lambda: adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.COPY, body="Mine."),
        lambda: keep_mine(service=service, folders=_folders(service), slug=SLUG),
        lambda: reset(service=service, folders=_folders(service), slug=SLUG),
    ):
        with pytest.raises(SkillImmutableError, match=SHARED_SKILL_REFUSAL):
            change()
    assert skill_md(service).read_bytes() == before


# ── Keep mine ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("form", list(AdaptedForm), ids=lambda form: form.value)
def test_keep_mine_moves_the_source_and_leaves_the_body_byte_for_byte(package, desktop, form):
    service = seeded()
    adapt(service=service, folders=_folders(service), slug=SLUG, form=form, body=body_for(SLUG, form))
    ship_a_change(package, SLUG)
    _, body = frontmatter_and_body(skill_md(service))
    assert adaptation_of(service, service.get_skill(SLUG), folders=_folders(service)).state != AdaptationState.UP_TO_DATE

    kept = keep_mine(service=service, folders=_folders(service), slug=SLUG)

    adaptation = adaptation_of(service, kept, folders=_folders(service))
    assert (adaptation.form, adaptation.adapted_from, adaptation.state) == (
        form, source_of(package), AdaptationState.UP_TO_DATE,
    )
    assert frontmatter_and_body(skill_md(service))[1] == body
    assert [path.name for path in starting_texts(service).iterdir()] == [
        source_of(package).removeprefix("built-in@") + ".md"
    ]


def test_keep_mine_records_a_copy_edited_before_adapt(package, desktop):
    service = seeded()
    service.update_skill(SLUG, instructions="\nMy edits from before Adapt.\n")
    _, body = frontmatter_and_body(skill_md(service))
    legacy = adaptation_of(service, service.get_skill(SLUG), folders=_folders(service))
    assert (legacy.adapted_from, legacy.state) == (None, AdaptationState.UPDATE_AVAILABLE)

    kept = keep_mine(service=service, folders=_folders(service), slug=SLUG)

    assert (kept.metadata[ADAPTED_FROM], kept.metadata[ADAPTED_FORM]) == (source_of(package), "copy")
    assert adaptation_of(service, kept, folders=_folders(service)).state == AdaptationState.UP_TO_DATE
    assert frontmatter_and_body(skill_md(service))[1] == body


def test_keep_mine_and_the_update_view_refuse_a_skill_that_replaces_no_built_in(package, desktop):
    service = seeded()
    before = skill_md(service).read_bytes()
    for change in (lambda: keep_mine(service=service, folders=_folders(service), slug=SLUG), lambda: builtin_update(service=service, folders=_folders(service), slug=SLUG)):
        with pytest.raises(AdaptationConflict, match=f"^{NOT_ADAPTED}$"):
            change()
    assert skill_md(service).read_bytes() == before
    # A folder with no skill the store can read, and one that is another name's through a link.
    shutil.rmtree(service.root / SLUG)
    with pytest.raises(AdaptationConflict, match=NOT_ADAPTED):
        keep_mine(service=service, folders=_folders(service), slug=SLUG)
    adapt(service=service, folders=_folders(service), slug="debug", form=AdaptedForm.COPY, body="Mine.")
    (service.root / SLUG).symlink_to(service.root / "debug")
    with pytest.raises(AdaptationConflict, match=NOT_ADAPTED):
        keep_mine(service=service, folders=_folders(service), slug=SLUG)
    with pytest.raises(SkillNotFoundError):
        keep_mine(service=service, folders=_folders(service), slug="pdf")


def test_a_keep_mine_whose_write_fails_keeps_the_text_the_update_view_diffs(package, desktop, monkeypatch):
    """The new starting text is written first and the older one dropped only after the
    skill is written, so a failed write leaves Review its diff."""
    service = seeded()
    adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.COPY, body="Mine.")
    started = source_of(package).removeprefix("built-in@") + ".md"
    ship_a_change(package, SLUG)
    before = skill_md(service).read_bytes()
    real = SkillService._write
    failed: list[bool] = []

    def fails_once(self, *args, **kwargs):
        if not failed:
            failed.append(True)
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(SkillService, "_write", fails_once)
    with pytest.raises(OSError):
        keep_mine(service=service, folders=_folders(service), slug=SLUG)

    assert failed and skill_md(service).read_bytes() == before
    assert [path.name for path in starting_texts(service).iterdir()] == [started]
    assert "+A step the next release adds.\n" in builtin_update(service=service, folders=_folders(service), slug=SLUG).diff


# ── the update view ──────────────────────────────────────────────────────────


def test_the_update_view_diffs_the_starting_text_against_the_built_in_shipped_now(package, desktop):
    import difflib

    service = seeded()
    old = (package / SLUG / "SKILL.md").read_text(encoding="utf-8")
    adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.COPY, body="Mine.")
    assert builtin_update(service=service, folders=_folders(service), slug=SLUG).diff == ""
    ship_a_change(package, SLUG)
    new = (package / SLUG / "SKILL.md").read_text(encoding="utf-8")

    update = builtin_update(service=service, folders=_folders(service), slug=SLUG)

    assert update.current == new
    assert update.diff == "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True), new.splitlines(keepends=True), fromfile="a/SKILL.md", tofile="b/SKILL.md",
        )
    )
    assert update.diff.startswith("--- a/SKILL.md\n+++ b/SKILL.md\n")
    assert "+A step the next release adds.\n" in update.diff

    shutil.rmtree(starting_texts(service))
    assert builtin_update(service=service, folders=_folders(service), slug=SLUG).model_dump() == {"diff": None, "current": new}


def test_the_update_view_ends_the_last_line_of_a_text_with_no_final_newline(package, desktop):
    """A starting text whose last line has no newline never runs into the diff's next line."""
    path = package / SLUG / "SKILL.md"
    path.write_bytes(path.read_bytes().rstrip(b"\n"))
    skills_mod._packaged_factory_skill.cache_clear()
    last = path.read_text(encoding="utf-8").rsplit("\n", 1)[1]
    service = seeded()
    adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.COPY, body="Mine.")
    assert builtin_update(service=service, folders=_folders(service), slug=SLUG).diff == ""
    ship_a_change(package, SLUG)

    diff = builtin_update(service=service, folders=_folders(service), slug=SLUG).diff

    assert f" {last}\n+A step the next release adds.\n" in diff
    assert all(line[:1] in (" ", "+", "-", "@") for line in diff.splitlines(keepends=True)), diff


def test_the_update_view_has_no_diff_without_a_recorded_source(package, desktop):
    service = seeded()
    service.update_skill(SLUG, instructions="\nMy edits from before Adapt.\n")
    update = builtin_update(service=service, folders=_folders(service), slug=SLUG)
    assert update.diff is None and update.current == (package / SLUG / "SKILL.md").read_text(encoding="utf-8")


def test_the_update_view_reads_no_file_a_recorded_source_points_outside_its_folder(package, desktop):
    service = seeded()
    adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.COPY, body="Mine.")
    (starting_texts(service).parent / "outside.md").write_text("planted\n", encoding="utf-8")
    adapted = service.get_skill(SLUG)
    adapted.metadata[ADAPTED_FROM] = "built-in@../outside"
    service._write(adapted)
    assert builtin_update(service=service, folders=_folders(service), slug=SLUG).diff is None


def test_the_update_view_raises_a_starting_text_it_cant_read(package, desktop):
    service = seeded()
    adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.COPY, body="Mine.")
    kept = next(starting_texts(service).iterdir())
    kept.unlink()
    kept.mkdir()  # an entry that exists and can't be read as a file
    with pytest.raises(IsADirectoryError):
        builtin_update(service=service, folders=_folders(service), slug=SLUG)


# ── Reset ────────────────────────────────────────────────────────────────────


def test_reset_puts_the_package_back_exactly(package, desktop):
    service = seeded()
    adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.THIN, body=body_for(SLUG, AdaptedForm.THIN))
    folder = service.root / SLUG
    (folder / "stats.json").write_text('{"total_recalls": 3}')
    (folder / "notes.md").write_text("mine")
    (folder / "scripts").mkdir()
    (folder / "scripts" / "run.sh").write_text("echo")
    assert starting_texts(service).exists()

    restored = reset(service=service, folders=_folders(service), slug=SLUG)

    assert skill_md(service).read_bytes() == (package / SLUG / "SKILL.md").read_bytes()
    assert sorted(path.name for path in folder.iterdir()) == ["SKILL.md", "stats.json"]
    assert (folder / "stats.json").read_text() == '{"total_recalls": 3}'
    assert service.is_packaged_skill(restored, strict=True)
    assert adaptation_of(service, restored, folders=_folders(service)) is None
    assert not starting_texts(service).exists()


def test_reset_replaces_a_skill_written_under_the_name_before_it_was_a_built_in(package, desktop):
    service = seeded()
    skill_md(service).write_text("---\nname: kickoff-ticket\ndescription: Mine.\n---\nMine.\n", encoding="utf-8")
    assert adaptation_of(service, service.get_skill(SLUG), folders=_folders(service)) is None
    assert service.is_packaged_skill(reset(service=service, folders=_folders(service), slug=SLUG), strict=True)
    # A folder whose SKILL.md the store can't parse is replaced too.
    skill_md(service).write_text("not a skill", encoding="utf-8")
    reset(service=service, folders=_folders(service), slug=SLUG)
    assert skill_md(service).read_bytes() == (package / SLUG / "SKILL.md").read_bytes()


def test_reset_takes_the_name_out_of_every_project_it_was_linked_into(package, desktop, monkeypatch, tmp_path):
    """A skill written under the name before it was a built-in links into every project;
    the built-in Reset puts back links into none, since ordinary chats never load it."""
    from cowork.services import skill_links

    monkeypatch.setattr(skill_links, "_external_project_dirs", lambda: {})
    service = seeded()
    skill_md(service).write_text("---\nname: kickoff-ticket\ndescription: Mine.\n---\nMine.\n", encoding="utf-8")
    project = tmp_path / "home" / "projects" / "auth"
    project.mkdir(parents=True)
    skill_links.reconcile_skill_links(service.get_skill(SLUG))
    link = project / "skills" / SLUG
    assert link.is_symlink()

    reset(service=service, folders=_folders(service), slug=SLUG)

    assert not os.path.lexists(link)


def test_reset_refuses_the_packaged_copy_an_absent_folder_and_a_name_outside_the_set(package, desktop):
    service = seeded()
    before = skill_md(service).read_bytes()
    with pytest.raises(AdaptationConflict, match=f"^{NOT_ADAPTED}$"):
        reset(service=service, folders=_folders(service), slug=SLUG)
    assert skill_md(service).read_bytes() == before
    shutil.rmtree(service.root / SLUG)
    with pytest.raises(AdaptationConflict, match=f"^{NOT_ADAPTED}$"):
        reset(service=service, folders=_folders(service), slug=SLUG)
    assert not (service.root / SLUG).exists()
    with pytest.raises(SkillNotFoundError):
        reset(service=service, folders=_folders(service), slug="pdf")


def test_reset_with_no_starting_text_kept_still_puts_the_package_back(package, desktop):
    service = seeded()
    service.update_skill(SLUG, instructions="\nMy edits from before Adapt.\n")
    assert not (service.root.parent / "skill-bases").exists()
    reset(service=service, folders=_folders(service), slug=SLUG)
    assert skill_md(service).read_bytes() == (package / SLUG / "SKILL.md").read_bytes()


def test_a_reset_whose_restore_fails_keeps_the_starting_text(package, desktop, monkeypatch):
    """Reset puts the package back first and drops the starting text after, so a failed
    restore leaves the version and its text as they were."""
    import cowork.services.skill_adaptation as adaptation_mod

    service = seeded()
    adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.COPY, body="Mine.")
    texts = tree(starting_texts(service))
    adapted = skill_md(service).read_bytes()

    def unwritable(**kwargs):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(adaptation_mod, "_restore_package", unwritable)
    with pytest.raises(OSError):
        reset(service=service, folders=_folders(service), slug=SLUG)

    assert texts and tree(starting_texts(service)) == texts
    assert skill_md(service).read_bytes() == adapted
    assert builtin_update(service=service, folders=_folders(service), slug=SLUG).diff == ""


# ── seeding ──────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("form", list(AdaptedForm), ids=lambda form: form.value)
def test_seeding_a_new_version_leaves_an_adapted_skill_as_it_is(package, desktop, monkeypatch, form):
    """The same seeding run updates a packaged copy of the release before, so it did run."""
    service = seeded()
    adapt(service=service, folders=_folders(service), slug=SLUG, form=form, body=body_for(SLUG, form))
    adapted = skill_md(service).read_bytes()
    earlier = {slug: builtin_fingerprint(package / slug) for slug in (SLUG, "debug")}
    ship_a_change(package, SLUG)
    ship_a_change(package, "debug")
    real = skills_mod.shipped_builtin_fingerprints
    monkeypatch.setattr(
        skills_mod, "shipped_builtin_fingerprints",
        lambda slug: real(slug) | {earlier[slug]} if slug in earlier else real(slug),
    )

    service._copy_builtin_skills(seeded_version=BUILTIN_SKILLS_VERSION)

    assert skill_md(service, "debug").read_bytes() == (package / "debug" / "SKILL.md").read_bytes()
    assert skill_md(service).read_bytes() == adapted


def test_a_copy_a_failed_refresh_left_at_an_earlier_release_is_still_the_built_in(api, package, monkeypatch):
    """The next release changes kickoff-ticket's frontmatter and text, and seeding's refresh
    of the unedited copy fails, so the store keeps the text an earlier release shipped. That
    copy is the built-in as shipped: no adaptation, Adapt offered, and Adapt writes the
    package shipped now."""
    service = seeded()
    earlier = skill_md(service).read_bytes()
    shipped_md = package / SLUG / "SKILL.md"
    text = shipped_md.read_text(encoding="utf-8")
    shipped_md.write_text(
        text.replace("\ndescription: ", "\ndescription: Newer. ", 1) + "\nA step the next release adds.\n",
        encoding="utf-8",
    )
    skills_mod._packaged_factory_skill.cache_clear()
    real = skills_mod.dir_atomic_write
    failed: list[str] = []

    def fails_once(folder, name, **kwargs):
        if not failed:
            failed.append(name)
            raise OSError(errno.EIO, "Input/output error")
        return real(folder, name, **kwargs)

    monkeypatch.setattr(skills_mod, "dir_atomic_write", fails_once)
    service._copy_builtin_skills(seeded_version=BUILTIN_SKILLS_VERSION)
    assert failed == ["SKILL.md"] and skill_md(service).read_bytes() == earlier

    stale = service.get_skill(SLUG)
    assert not service.is_packaged_skill(stale)
    assert is_builtin_as_shipped(service, stale, folders=_folders(service))
    assert adaptation_of(service, stale, folders=_folders(service)) is None
    listed = _listed(api)[SLUG]
    assert listed["canAdapt"] is True and "adaptation" not in listed
    refused = api.put(f"{SKILLS}/{SLUG}", json={"declarative": "My own steps."}, headers=WINDOW)
    assert (refused.status_code, refused.json()["detail"]) == (409, builtin_edit_refusal(SLUG))

    adapted = api.post(f"{SKILLS}/{SLUG}/adapt", json={"form": "copy", "declarative": "Mine."}, headers=WINDOW)

    assert adapted.status_code == 200, adapted.text
    frontmatter, _ = frontmatter_and_body(skill_md(service))
    assert frontmatter["description"].startswith("Newer. ")
    assert frontmatter["description"] == frontmatter_and_body(shipped_md)[0]["description"]
    assert frontmatter["metadata"][ADAPTED_FROM] == source_of(package)
    assert adapted.json()["adaptation"]["state"] == "up_to_date"


# ── routes ───────────────────────────────────────────────────────────────────


@pytest.fixture
def api(desktop, monkeypatch, handoff_held):
    """The desktop sidecar's routes, from the window: the hand-off's bearer token on every
    request, and WINDOW on each change."""
    from cowork.server import create_app

    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    get_app_settings.cache_clear()
    # No `with`: skipping the lifespan skips boot migrations and background workers.
    client = TestClient(create_app(), base_url="http://127.0.0.1", client=("127.0.0.1", 12345))
    client.headers["Authorization"] = f"Bearer {TOKEN}"
    try:
        yield client
    finally:
        client.close()


def _listed(api: TestClient) -> dict[str, dict]:
    answer = api.get(f"{SKILLS}/")
    assert answer.status_code == 200, answer.text
    return {skill["id"]: skill for skill in answer.json()["skills"]}


def test_the_routes_adapt_compare_keep_and_reset(api, package):
    seeded()
    listed = _listed(api)
    assert listed[SLUG]["canAdapt"] is True and "adaptation" not in listed[SLUG]
    # The built-in as shipped takes no edit (PUT answers 409), so the listing offers none:
    # the person adapts it, deletes it, or turns it off for themselves.
    capabilities = listed[SLUG]["capabilities"]
    assert (listed[SLUG]["canEdit"], capabilities["canEdit"], capabilities["canDisable"]) == (False, False, False)
    assert capabilities["canDelete"] is True
    assert "canAdapt" not in listed["pdf"] and "adaptation" not in listed["pdf"]
    assert listed["pdf"]["canEdit"] is True and listed["pdf"]["capabilities"]["canDisable"] is True
    thin = body_for(SLUG, AdaptedForm.THIN)

    adapted = api.post(f"{SKILLS}/cowork-factory:{SLUG}/adapt", json={"form": "thin", "declarative": thin}, headers=WINDOW)

    assert adapted.status_code == 200, adapted.text
    answer = adapted.json()
    current = source_of(package)
    assert answer["adaptation"] == {"form": "thin", "state": "up_to_date", "adaptedFrom": current, "current": current}
    assert (answer["id"], answer["declarative"], answer["isBuiltin"]) == (SLUG, thin, False)
    assert "canAdapt" not in answer and answer["canEdit"] is True
    listed = _listed(api)
    assert listed[SLUG]["adaptation"]["state"] == "up_to_date" and "canAdapt" not in listed[SLUG]
    catalog = listed[f"cowork-factory:{SLUG}"]
    assert "adaptation" not in catalog and "canAdapt" not in catalog

    ship_a_change(package, SLUG)
    assert api.get(f"{SKILLS}/{SLUG}").json()["adaptation"]["state"] == "source_changed"
    update = api.get(f"{SKILLS}/{SLUG}/update")
    assert update.status_code == 200, update.text
    assert set(update.json()) == {"diff", "current"}
    assert update.json()["diff"].startswith("--- a/SKILL.md\n+++ b/SKILL.md\n")
    assert update.json()["current"] == (package / SLUG / "SKILL.md").read_text(encoding="utf-8")

    kept = api.post(f"{SKILLS}/{SLUG}/keep-mine", headers=WINDOW)
    assert kept.status_code == 200, kept.text
    assert kept.json()["adaptation"]["adaptedFrom"] == source_of(package)
    assert kept.json()["adaptation"]["state"] == "up_to_date" and kept.json()["declarative"] == thin

    restored = api.post(f"{SKILLS}/cowork-factory:{SLUG}/reset", headers=WINDOW)
    assert restored.status_code == 200, restored.text
    assert restored.json()["canAdapt"] is True and restored.json()["isBuiltin"] is True
    assert "adaptation" not in restored.json()


def test_factory_skill_declarations_on_a_new_skill_round_trip_through_the_editor(api, package):
    service = seeded()
    slug = "build-lite"
    url = f"{SKILLS}/{slug}"
    created = api.post(f"{SKILLS}/", headers=WINDOW, json={
        "label": slug, "declarative": "Build in small steps.", "factoryRequires": "git-hygiene, test-first",
        "metadata": {FACTORY_BUILTIN_ORIGIN: "feature", "created_by": "somebody"},
    })
    assert created.status_code == 201, created.text
    assert created.json()["factoryRequires"] == "git-hygiene, test-first"
    assert "factoryAgents" not in created.json() and "factoryOnly" not in created.json()
    assert service.get_skill(slug).created_by is None
    assert FACTORY_BUILTIN_ORIGIN not in service.get_skill(slug).metadata

    legacy_edit = api.put(url, headers=WINDOW, json={"description": "My build steps."})
    assert legacy_edit.status_code == 200, legacy_edit.text
    assert _listed(api)[slug]["factoryRequires"] == api.get(url).json()["factoryRequires"] == "git-hygiene, test-first"
    # A library can be edited in any order. Missing helpers and cycles are reported at launch.
    for requires in ("absent-helper", slug, ""):
        edit = api.put(url, headers=WINDOW, json={"factoryRequires": requires})
        assert edit.status_code == 200, edit.text
        assert edit.json()["factoryRequires"] == service.get_skill(slug).metadata["cowork.requires"] == requires
    inherited = api.put(url, headers=WINDOW, json={"factoryRequires": None})
    assert inherited.status_code == 200, inherited.text
    assert "factoryRequires" not in inherited.json() and "cowork.requires" not in service.get_skill(slug).metadata


def test_a_skills_steps_round_trip_through_the_editor(api, package):
    service = seeded()
    slug, declared = "build-lite", "design: Design (stop), risks: Risks"
    url = f"{SKILLS}/{slug}"
    created = api.post(f"{SKILLS}/", headers=WINDOW, json={
        "label": slug, "declarative": "Build in small steps.", "factorySteps": declared,
    })
    assert created.status_code == 201, created.text
    # An edit that leaves the field out keeps the stored steps.
    unrelated = api.put(url, headers=WINDOW, json={"description": "My build steps."})
    assert unrelated.status_code == 200, unrelated.text
    for skill in (created.json(), unrelated.json(), api.get(url).json(), _listed(api)[slug]):
        assert skill["factorySteps"] == declared
    assert service.get_skill(slug).metadata["cowork.steps"] == declared
    # An empty value clears the steps, and null inherits them from the layer below, so the two read differently.
    cleared = api.put(url, headers=WINDOW, json={"factorySteps": ""})
    assert cleared.status_code == 200, cleared.text
    assert cleared.json()["factorySteps"] == api.get(url).json()["factorySteps"] == _listed(api)[slug]["factorySteps"] == ""
    inherited = api.put(url, headers=WINDOW, json={"factorySteps": None})
    assert inherited.status_code == 200, inherited.text
    for skill in (inherited.json(), api.get(url).json(), _listed(api)[slug]):
        assert "factorySteps" not in skill
    assert "cowork.steps" not in service.get_skill(slug).metadata


@pytest.mark.parametrize(("sent", "thin", "copy"), [
    ({}, None, "scan: Scan (stop)"),
    ({"factorySteps": None}, None, None),
    ({"factorySteps": ""}, "", ""),
    ({"factorySteps": "scan: Scan (stop)"}, "scan: Scan (stop)", "scan: Scan (stop)"),
    ({"factorySteps": "risks: Risks"}, "risks: Risks", "risks: Risks"),
])
@pytest.mark.parametrize("form", list(AdaptedForm), ids=lambda form: form.value)
def test_a_thin_version_of_a_built_in_stores_only_the_steps_the_person_sent(api, package, form, sent, thin, copy):
    path = package / SLUG / "SKILL.md"
    origin = f'  {FACTORY_BUILTIN_ORIGIN}: "{SLUG}"\n'
    text = path.read_text(encoding="utf-8")
    assert origin in text
    path.write_text(text.replace(origin, f'{origin}  cowork.steps: "scan: Scan (stop)"\n', 1), encoding="utf-8")
    skills_mod._packaged_factory_skill.cache_clear()
    service = seeded()

    answer = api.post(f"{SKILLS}/{SLUG}/adapt", headers=WINDOW, json={
        "form": form.value, "declarative": body_for(SLUG, form), **sent,
    })

    assert answer.status_code == 200, answer.text
    expected = thin if form == AdaptedForm.THIN else copy
    assert service.get_skill(SLUG).metadata.get("cowork.steps") == expected
    assert answer.json().get("factorySteps") == expected


def test_existing_skill_declarations_stay_readable_and_survive_unrelated_edits(api, package):
    service = seeded()
    service.import_skill(b'---\nname: imported-notes\ndescription: My notes.\nmetadata:\n'
                         b'  cowork.agents: "future-role: notes, build: one, build: two"\n'
                         b'  cowork.requires: "Older Notes"\n---\nMy notes.\n')
    url = f"{SKILLS}/imported-notes"
    for response in (api.get(url), api.put(url, headers=WINDOW, json={"description": "New description."})):
        assert response.status_code == 200, response.text
        assert response.json()["factoryAgents"] == "future-role: notes, build: one, build: two"
        assert response.json()["factoryRequires"] == "Older Notes"


def test_the_kind_editor_reads_the_adapted_declarations_and_keeps_the_packaged_skill(api, package):
    service = seeded()
    url = f"{SKILLS}/feature"
    packaged = api.get(f"{SKILLS}/cowork-factory:feature").json()
    assert "build: kickoff-ticket" in packaged["factoryAgents"]
    assert packaged["factoryRequires"] == "findings-format"
    assert api.put(url, headers=WINDOW, json={"factoryAgents": "build: build-lite"}).status_code == 409
    adapted = api.post(f"{url}/adapt", headers=WINDOW, json={"form": "copy", "declarative": "Follow my project."})
    assert adapted.status_code == 200, adapted.text
    for key in ("factoryAgents", "factoryRequires"):
        assert adapted.json()[key] == _listed(api)["feature"][key] == packaged[key]
    picked = "start-work: start-work, build: build-lite"
    edited = api.put(url, headers=WINDOW, json={"factoryAgents": picked, "factoryRequires": ""})
    assert edited.status_code == 200, edited.text
    assert edited.json()["factoryAgents"] == _listed(api)["feature"]["factoryAgents"] == picked
    assert api.get(url).json()["factoryRequires"] == ""
    assert service.get_skill("feature").metadata[FACTORY_BUILTIN_ORIGIN] == "feature"
    assert _listed(api)["cowork-factory:feature"]["factoryAgents"] == packaged["factoryAgents"]
    inherited = api.put(url, headers=WINDOW, json={"factoryAgents": None})
    assert "factoryAgents" not in inherited.json() and inherited.json()["factoryRequires"] == ""
    # Adapt's optional edit takes effect in the same write as the adaptation record.
    other = api.post(f"{SKILLS}/architecture/adapt", headers=WINDOW, json={
        "form": "thin", "declarative": body_for("architecture", AdaptedForm.THIN),
        "factoryAgents": "build: build-lite", "factoryRequires": None,
    })
    assert other.status_code == 200, other.text
    assert other.json()["factoryAgents"] == "build: build-lite" and "factoryRequires" not in other.json()


@pytest.mark.parametrize(("field", "invalid"), [
    ("factoryAgents", "build: Bad Name"), ("factoryRequires", "git-hygiene, Bad Name"),
    ("factoryAgents", "build: qa--gate"), ("factoryRequires", "git-hygiene-"),
    ("factoryAgents", "build: git-hygiene-"), ("factoryRequires", "qa--gate"),
    ("factoryAgents", "build: one, build: two"), ("factorySteps", "design: Design [stop]"),
    ("factoryStepsStartWork", "design: Design, sign_off: Mine"), ("factoryStepsBuild", "design: Design [stop]"),
    ("factoryStepsReview", "push_fixes, checks: Checks, verify"),
])
def test_a_malformed_factory_declaration_identifies_the_field_before_writing(api, package, field, invalid):
    service = seeded()
    service.create_skill("my-notes", "Notes.")
    original = skill_md(service, "my-notes").read_bytes()
    for answer in (
        api.post(f"{SKILLS}/", headers=WINDOW, json={"label": "new-notes", field: invalid}),
        api.put(f"{SKILLS}/my-notes", headers=WINDOW, json={field: invalid}),
        api.post(f"{SKILLS}/feature/adapt", headers=WINDOW, json={"form": "copy", "declarative": "Mine.", field: invalid}),
    ):
        assert answer.status_code == 422, answer.text
        assert answer.json()["detail"][0]["loc"] == ["body", field]
    assert skill_md(service, "my-notes").read_bytes() == original and not (service.root / "new-notes").exists()
    assert api.get(f"{SKILLS}/feature").json()["canAdapt"]


@pytest.mark.parametrize(("declaration", "code"), [
    ("Design: Design (stop)", "id"), ("design: Design [stop]", "marker"), ("sign_off: Skip it (work)", "reserved"),
    ("ticket_draft, design: Design (stop), draft", "order"),
])
def test_a_refused_step_declaration_answers_its_reason(api, package, declaration, code):
    seeded().create_skill("my-notes", "Notes.")
    answer = api.put(f"{SKILLS}/my-notes", headers=WINDOW, json={"factorySteps": declaration})
    assert answer.status_code == 422, answer.text
    [error] = answer.json()["detail"]
    assert (error["loc"], error["type"]) == (["body", "factorySteps"], f"stage_steps_{code}")


def test_an_oversized_serialized_header_preserves_the_previous_skill(api, package):
    service = seeded()
    service.create_skill("my-notes", "Keep these instructions.")
    before = {slug: skill_md(service, slug).read_bytes() for slug in ("my-notes", "feature")}
    # The declaration alone fits within 64 KiB. The other fields take the serialized header over it.
    requires = ",".join(["helper"] * 9360)
    for response in (
        api.post(f"{SKILLS}/", headers=WINDOW, json={"label": "new-notes", "factoryRequires": requires}),
        api.put(f"{SKILLS}/my-notes", headers=WINDOW, json={"factoryRequires": requires}),
        api.post(f"{SKILLS}/feature/adapt", headers=WINDOW, json={
            "form": "copy", "declarative": "Mine.", "factoryRequires": requires,
        }),
    ):
        assert response.status_code == 422, response.text
        assert "frontmatter" in response.json()["detail"]
    assert not (service.root / "new-notes").exists()
    for slug, original in before.items():
        assert skill_md(service, slug).read_bytes() == original
        assert api.get(f"{SKILLS}/{slug}").status_code == 200
    assert api.get(f"{SKILLS}/feature").json()["canAdapt"]
    assert not list(starting_texts(service, "feature").glob("*"))


def test_each_refusal_answers_its_status(api, package):
    seeded()
    thin_without_header = {"form": "thin", "declarative": "Keep it short."}
    for call, status, detail in (
        (lambda: api.post(f"{SKILLS}/my-notes/adapt", json={"form": "copy", "declarative": "x"}, headers=WINDOW), 404, None),
        (lambda: api.post(f"{SKILLS}/pdf/adapt", json={"form": "copy", "declarative": "x"}, headers=WINDOW), 404, None),
        (lambda: api.post(f"{SKILLS}/{SLUG}/adapt", json=thin_without_header, headers=WINDOW), 422, THIN_HEADER_MISSING),
        (lambda: api.post(f"{SKILLS}/{SLUG}/keep-mine", headers=WINDOW), 409, NOT_ADAPTED),
        (lambda: api.get(f"{SKILLS}/{SLUG}/update"), 409, NOT_ADAPTED),
        (lambda: api.post(f"{SKILLS}/{SLUG}/reset", headers=WINDOW), 409, NOT_ADAPTED),
    ):
        answer = call()
        assert answer.status_code == status, answer.text
        if detail is not None:
            assert answer.json()["detail"] == detail
    assert api.post(f"{SKILLS}/{SLUG}/adapt", json={"form": "copy", "declarative": "x"}, headers=WINDOW).status_code == 200
    again = api.post(f"{SKILLS}/{SLUG}/adapt", json={"form": "copy", "declarative": "y"}, headers=WINDOW)
    assert (again.status_code, again.json()["detail"]) == (409, already_replaces(SLUG))


def test_an_unreadable_package_answers_503(api, package, monkeypatch):
    seeded()
    (package / SLUG / "SKILL.md").unlink()
    skills_mod._packaged_factory_skill.cache_clear()
    answer = api.post(f"{SKILLS}/{SLUG}/reset", headers=WINDOW)
    assert (answer.status_code, answer.json()["detail"]) == (503, "Packaged skill is unavailable.")


def test_the_listing_leaves_out_an_adaptation_it_cant_read(api, package, monkeypatch, caplog):
    seeded()

    def unreadable(self, slug, expected):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(SkillService, "_matches_factory_files", unreadable)
    with caplog.at_level(logging.WARNING):
        listed = _listed(api)
    assert "adaptation" not in listed[SLUG] and "canAdapt" not in listed[SLUG]
    records = [
        record for record in caplog.records
        if record.name == "cowork.api.v1.endpoints.skills" and record.levelno == logging.WARNING
    ]
    assert {record.getMessage() for record in records} == {"Could not read a Factory skill's adaptation"}
    # One line per skill, naming it in a field the JSON formatter keeps.
    per_skill = Counter(record.skill for record in records)
    assert per_skill[SLUG] == 1 and set(per_skill) == set(FACTORY_SKILL_SLUGS) and set(per_skill.values()) == {1}
    assert "skill" in EVENT_FIELDS


def test_the_listing_reads_each_factory_skill_against_the_package_once(api, package, monkeypatch):
    """Each listed skill's adaptation and Adapt offer come from one read: one comparison
    with the built-in as shipped and at most one fingerprint of its package."""
    import cowork.services.skill_adaptation as adaptation_mod

    service = seeded()
    adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.COPY, body="Mine.")
    service.update_skill("debug", enabled=False)
    hashed: Counter[str] = Counter()
    compared: Counter[str] = Counter()
    real_fingerprint = adaptation_mod.builtin_fingerprint
    real_as_shipped = adaptation_mod.is_builtin_as_shipped

    def fingerprint(folder):
        hashed[folder.name] += 1
        return real_fingerprint(folder)

    def as_shipped(service, skill, *, folders):
        compared[skill.name] += 1
        return real_as_shipped(service, skill, folders=folders)

    monkeypatch.setattr(adaptation_mod, "builtin_fingerprint", fingerprint)
    monkeypatch.setattr(adaptation_mod, "is_builtin_as_shipped", as_shipped)
    listed = _listed(api)

    assert listed[SLUG]["adaptation"]["state"] == "up_to_date" and listed["debug"]["canAdapt"] is True
    assert hashed == Counter({SLUG: 1})
    assert compared[SLUG] == compared["debug"] == 1 and set(compared.values()) == {1}


def test_deleting_an_adapted_skill_puts_the_built_in_back(api, package):
    service = seeded()
    adapted = api.post(f"{SKILLS}/{SLUG}/adapt", json={"form": "copy", "declarative": "Mine."}, headers=WINDOW)
    assert adapted.status_code == 200, adapted.text
    (service.root / SLUG / "stats.json").write_text('{"total_recalls": 3}')

    deleted = api.delete(f"{SKILLS}/{SLUG}", headers=WINDOW)

    assert deleted.status_code == 204, deleted.text
    assert skill_md(service).read_bytes() == (package / SLUG / "SKILL.md").read_bytes()
    assert (service.root / SLUG / "stats.json").read_text() == '{"total_recalls": 3}'
    assert service.is_packaged_skill(service.get_skill(SLUG), strict=True)
    assert not starting_texts(service).exists()


@pytest.mark.parametrize("settings", [None, *SETTINGS_ONLY], ids=["packaged", "turned-off", "linked", "both"])
def test_deleting_a_built_in_still_removes_it(api, package, settings):
    """Today's delete for the built-in as shipped, its settings changed or not: the folder
    goes, and no Reset puts it back."""
    service = seeded()
    if settings is not None:
        service.update_skill(SLUG, **settings)
        listed = _listed(api)[SLUG]
        assert listed["canAdapt"] is True and "adaptation" not in listed
    deleted = api.delete(f"{SKILLS}/{SLUG}", headers=WINDOW)
    assert deleted.status_code == 204, deleted.text
    assert not (service.root / SLUG).exists()


def test_delete_never_picks_removal_on_a_read_it_couldnt_make(api, package, monkeypatch):
    service = seeded()
    before = skill_md(service).read_bytes()

    def unreadable(self, slug, expected):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(SkillService, "_matches_factory_files", unreadable)
    answer = api.delete(f"{SKILLS}/{SLUG}", headers=WINDOW)
    assert (answer.status_code, answer.json()["detail"]) == (503, "Packaged skill is unavailable.")
    assert skill_md(service).read_bytes() == before


# ── edits through PUT ────────────────────────────────────────────────────────


AS_SHIPPED_EDITS = {
    "text": {"declarative": "My own steps."},
    "description": {"description": "My own description."},
    "name": {"name": "My kickoff"},
    "label": {"label": "my-kickoff"},
    "turned-off": {"enabled": False},
    "projects": {"projects": ["auth"]},
}


@pytest.mark.parametrize("edit", list(AS_SHIPPED_EDITS))
@pytest.mark.parametrize("slug", [SLUG, "debug"])
def test_an_edit_of_a_factory_built_in_as_shipped_is_refused(api, package, slug, edit):
    """Any change to the built-in as shipped would make a copy Adapt never recorded, so it
    answers 409 and writes nothing. The person's own switch stays theirs."""
    service = seeded()
    before = tree(service.root)

    refused = api.put(f"{SKILLS}/{slug}", json=AS_SHIPPED_EDITS[edit], headers=WINDOW)

    assert (refused.status_code, refused.json()["detail"]) == (409, builtin_edit_refusal(slug))
    assert tree(service.root) == before
    off_for_me = api.put(f"{SKILLS}/{slug}/me", json={"enabled": False}, headers=WINDOW)
    assert off_for_me.status_code == 200, off_for_me.text
    assert off_for_me.json()["enabledForMe"] is False and tree(service.root) == before


def test_an_edit_of_a_built_in_turned_off_is_refused_too(api, package):
    """A built-in whose only change is the person's own settings is still the built-in."""
    service = seeded()
    service.update_skill(SLUG, enabled=False)
    before = skill_md(service).read_bytes()
    refused = api.put(f"{SKILLS}/{SLUG}", json={"enabled": True}, headers=WINDOW)
    assert (refused.status_code, refused.json()["detail"]) == (409, builtin_edit_refusal(SLUG))
    assert skill_md(service).read_bytes() == before


def _thin_version(service: SkillService) -> None:
    adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.THIN, body=body_for(SLUG, AdaptedForm.THIN))


def _adapted_copy(service: SkillService) -> None:
    adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.COPY, body=body_for(SLUG, AdaptedForm.COPY))


def _edited_before_adapt(service: SkillService) -> None:
    service.update_skill(SLUG, instructions="\nMy edits from before Adapt.\n")


def _own_skill(service: SkillService) -> None:
    service.create_skill("my-notes", "Notes.")


FREE_EDITS = {
    "thin-version-keeping-its-line": (SLUG, _thin_version, f"{THIN_HEADER}\n\n- Keep it to half a page.\n"),
    "adapted-copy": (SLUG, _adapted_copy, "My copy, edited."),
    "copy-edited-before-adapt": (SLUG, _edited_before_adapt, "Edited again."),
    "non-factory-built-in": ("pdf", None, "My own PDF steps."),
    "own-skill": ("my-notes", _own_skill, "More notes."),
}


@pytest.mark.parametrize("case", list(FREE_EDITS))
def test_an_edit_of_anything_but_the_built_in_as_shipped_stays_free(api, package, case):
    slug, setup, body = FREE_EDITS[case]
    service = seeded()
    if setup is not None:
        setup(service)

    edited = api.put(f"{SKILLS}/{slug}", json={"declarative": body}, headers=WINDOW)

    assert edited.status_code == 200, edited.text
    assert edited.json()["declarative"] == body
    assert frontmatter_and_body(skill_md(service, slug))[1] == body
    turned_off = api.put(f"{SKILLS}/{slug}", json={"enabled": False}, headers=WINDOW)
    assert turned_off.status_code == 200, turned_off.text
    assert turned_off.json()["enabled"] is False


def test_the_switch_of_a_thin_version_with_no_change_left_still_works(api, package):
    """A key can be taken out of the file by hand or by a newer built-in that ships the same value. The switch and the
    Projects change neither the text nor a key, so they aren't held to the rules for them."""
    service = seeded()
    _thin_version(service)
    document = skill_md(service)
    document.write_text(document.read_text(encoding="utf-8").split(THIN_HEADER)[0] + f"{THIN_HEADER}\n", encoding="utf-8",
                        newline="\n")
    turned_off = api.put(f"{SKILLS}/{SLUG}", json={"enabled": False}, headers=WINDOW)
    assert (turned_off.status_code, turned_off.json()["enabled"]) == (200, False), turned_off.text
    refused = api.put(f"{SKILLS}/{SLUG}", json={"declarative": f"{THIN_HEADER}\n"}, headers=WINDOW)
    assert (refused.status_code, refused.json()["detail"]) == (422, THIN_CHANGES_MISSING)


def test_an_edit_of_a_thin_version_keeps_its_first_line_and_a_change(api, package):
    service = seeded()
    _thin_version(service)
    before = skill_md(service).read_bytes()
    for body, refusal in (
        ("Just my own steps now.\n", THIN_HEADER_MISSING),
        (f"Intro.\n{THIN_HEADER}\n- Short.\n", THIN_HEADER_MISSING),
        (f"{THIN_HEADER}\n", THIN_CHANGES_MISSING),
    ):
        refused = api.put(f"{SKILLS}/{SLUG}", json={"declarative": body}, headers=WINDOW)
        assert (refused.status_code, refused.json()["detail"]) == (422, refusal)
        assert skill_md(service).read_bytes() == before

    kept = f"\ufeff{THIN_HEADER} \r\n- Keep it to half a page.\r\n"
    edited = api.put(f"{SKILLS}/{SLUG}", json={"declarative": kept}, headers=WINDOW)
    assert edited.status_code == 200, edited.text
    assert edited.json()["adaptation"]["form"] == "thin"
    # A change that leaves the body alone has nothing to check.
    assert api.put(f"{SKILLS}/{SLUG}", json={"description": "Mine."}, headers=WINDOW).status_code == 200


def test_a_thin_version_can_change_a_stages_steps_and_no_text(api, package):
    """A kind's page saves a version with no text of its own, and Skills reads and saves the same version."""
    service = seeded()
    url, empty = f"{SKILLS}/feature", f"{THIN_HEADER}\n"
    refused = api.post(f"{url}/adapt", json={"form": "thin", "declarative": empty}, headers=WINDOW)
    assert (refused.status_code, refused.json()["detail"]) == (422, THIN_CHANGES_MISSING)
    steps = "design: Design (stop), draft"
    adapted = api.post(f"{url}/adapt", headers=WINDOW, json={
        "form": "thin", "declarative": empty, "factoryStepsStartWork": steps})
    assert adapted.status_code == 200, adapted.text
    assert adapted.json()["factoryStepsStartWork"] == api.get(url).json()["factoryStepsStartWork"] == steps
    # The roles and requirements still come from the built-in, whatever a later release gives it.
    kept = {key for key in service.get_skill("feature").metadata if key.startswith("cowork.")}
    assert "cowork.steps.start-work" in kept and kept.isdisjoint({"cowork.agents", "cowork.requires", "cowork.steps"})
    assert api.put(url, json={"description": "Mine."}, headers=WINDOW).status_code == 200
    # Taking the last key out leaves a version that changes nothing.
    nothing = api.put(url, json={"factoryStepsStartWork": None}, headers=WINDOW)
    assert (nothing.status_code, nothing.json()["detail"]) == (422, THIN_CHANGES_MISSING)
    assert api.put(url, headers=WINDOW, json={
        "declarative": f"{THIN_HEADER}\n- Short.\n", "factoryStepsStartWork": None}).status_code == 200


def test_adapting_a_catalog_entry_outside_the_factory_set_answers_404_and_writes_nothing(api, package):
    service = seeded()
    before = tree(service.root)
    answer = api.post(
        f"{SKILLS}/cowork-factory:pdf/adapt", json={"form": "copy", "declarative": "Mine."}, headers=WINDOW,
    )
    assert answer.status_code == 404, answer.text
    assert tree(service.root) == before
    assert not (service.root.parent / "skill-bases").exists()


def test_reset_of_a_version_adapted_while_off_turns_the_built_in_on_again(api, package):
    """Adapt carries the person's off over to their version; Reset puts the package's bytes
    back, so the built-in is on again, as it shipped."""
    service = seeded()
    service.update_skill(SLUG, enabled=False)
    adapted = api.post(f"{SKILLS}/{SLUG}/adapt", json={"form": "copy", "declarative": "Mine."}, headers=WINDOW)
    assert adapted.status_code == 200, adapted.text
    assert adapted.json()["enabled"] is False

    restored = api.post(f"{SKILLS}/{SLUG}/reset", headers=WINDOW)

    assert restored.status_code == 200, restored.text
    assert skill_md(service).read_bytes() == (package / SLUG / "SKILL.md").read_bytes()
    assert restored.json()["enabled"] is True


def _adapted_first(service: SkillService) -> None:
    adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.COPY, body="Mine.")


WINDOW_PROOF_CASES = {
    "adapt": (None, lambda api, headers: api.post(
        f"{SKILLS}/{SLUG}/adapt", json={"form": "copy", "declarative": "Mine."}, headers=headers,
    ), 200),
    "edit": (_adapted_first, lambda api, headers: api.put(
        f"{SKILLS}/{SLUG}", json={"declarative": "Edited."}, headers=headers,
    ), 200),
    "keep-mine": (_adapted_first, lambda api, headers: api.post(f"{SKILLS}/{SLUG}/keep-mine", headers=headers), 200),
    "reset": (_adapted_first, lambda api, headers: api.post(f"{SKILLS}/{SLUG}/reset", headers=headers), 200),
    "delete": (_adapted_first, lambda api, headers: api.delete(f"{SKILLS}/{SLUG}", headers=headers), 204),
}


@pytest.mark.parametrize("action", list(WINDOW_PROOF_CASES))
def test_each_change_asks_for_the_window_proof(api, package, action):
    setup, call, done = WINDOW_PROOF_CASES[action]
    service = seeded()
    if setup is not None:
        setup(service)
    before = skill_md(service).read_bytes()
    for headers in ({}, {app_secret.WINDOW_PROOF_HEADER: "12" * 32}):
        refused = call(api, headers)
        assert (refused.status_code, refused.json()["detail"]) == (403, "window_proof_required")
        assert skill_md(service).read_bytes() == before
    answer = call(api, WINDOW)
    assert answer.status_code == done, answer.text
    assert skill_md(service).read_bytes() != before


def _every_adaptation_route(client: TestClient, headers: dict) -> list:
    answers = []
    for skill_id in (SLUG, f"cowork-factory:{SLUG}"):
        answers += [
            client.post(f"{SKILLS}/{skill_id}/adapt", json={"form": "copy", "declarative": "Mine."}, headers=headers),
            client.post(f"{SKILLS}/{skill_id}/keep-mine", headers=headers),
            client.post(f"{SKILLS}/{skill_id}/reset", headers=headers),
            client.get(f"{SKILLS}/{skill_id}/update", headers=headers),
        ]
    return answers


def _assert_refused_where_builtins_are_immutable(client: TestClient, headers: dict, tmp_path: Path) -> None:
    """Every route answers 403 and writes nothing, and no listed skill offers Adapt or reads as
    adapted, an edited copy of a built-in in the store included."""
    assert client.get(f"{SKILLS}/", headers=headers).status_code == 200  # seeds the store
    [seeded_copy] = list((tmp_path / "shared").rglob(f"skills/{SLUG}/SKILL.md"))
    seeded_copy.write_text(seeded_copy.read_text(encoding="utf-8") + "\nMy own extra step.\n", encoding="utf-8")
    listed = client.get(f"{SKILLS}/", headers=headers)
    assert listed.status_code == 200, listed.text
    assert not any("canAdapt" in skill or "adaptation" in skill for skill in listed.json()["skills"])
    before = seeded_copy.read_bytes()
    for answer in _every_adaptation_route(client, headers):
        assert (answer.status_code, answer.json()["detail"]) == (403, ADAPT_UNAVAILABLE), answer.text
    assert seeded_copy.read_bytes() == before
    assert list(tmp_path.rglob("skill-bases")) == []


def test_a_persons_partition_refuses_every_adaptation_route(stores, personal_deployment, package, monkeypatch, tmp_path):
    from cowork.server import create_app

    monkeypatch.setenv("COWORK_AUTH_TOKEN", "adaptation-test-token")
    monkeypatch.setenv("COWORK_IDENTITY_ENFORCE", "enforce")
    get_app_settings.cache_clear()
    headers = {
        "Authorization": "Bearer adaptation-test-token",
        "X-User-Id": "a1b2c3d4-0000-4000-8000-00000000a001",
        "X-Organization-Id": "7c1d5e9a-2b4f-4a6e-8d3c-9f0e1a2b3c4d",
    }
    _assert_refused_where_builtins_are_immutable(TestClient(create_app()), headers, tmp_path)


def test_an_org_refuses_every_adaptation_route(stores, package, monkeypatch, tmp_path):
    from tests.test_skill_routes_wire import MINDSHUB_HEADERS, _mindshub_client

    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    monkeypatch.setenv("COWORK_IDENTITY_ENFORCE", "enforce")
    get_app_settings.cache_clear()
    _assert_refused_where_builtins_are_immutable(_mindshub_client(), MINDSHUB_HEADERS, tmp_path)


def test_where_skills_are_left_shared_a_person_cant_adapt_the_operators_copy(
    stores, personal_deployment, package, tmp_path,
):
    """The base store's built-in copy has no creator, so only the operator view changes it
    (SkillService.may_change), and the listing offers Adapt to the operator view alone."""
    from cowork.api.v1.endpoints import skills as skills_ep

    person = TenantScope(
        personal=True, org_id="44e92829-e701-599b-88f9-69f5bf1165eb",
        user_id="9a8b7c6d-5e4f-4a3b-8c2d-1e0f9a8b7c6d", personal_resources=frozenset(),
    )
    service = seeded()
    raw = get_open_session()

    def refused(change) -> None:
        with pytest.raises(HTTPException) as refusal:
            skills_ep._change_adaptation(
                ScopedSession(raw, person), skill_id=SLUG, principal=None, viewer=None, change=change,
            )
        assert (refusal.value.status_code, refusal.value.detail) == (403, SHARED_SKILL_REFUSAL)

    try:
        for scope, may in ((person, False), (LOCAL_SCOPE, True)):
            listed = skills_ep._list_skills(ScopedSession(raw, scope), principal=None, viewer=None)["skills"]
            assert {skill["id"]: skill.get("canAdapt", False) for skill in listed}[SLUG] is may
        packaged = skill_md(service).read_bytes()
        # An edit: the person may change nothing there, which answers first; the operator
        # view gets the built-in's own refusal.
        for scope, answer in ((person, (403, SHARED_SKILL_REFUSAL)), (LOCAL_SCOPE, (409, builtin_edit_refusal(SLUG)))):
            with pytest.raises(HTTPException) as edit:
                skills_ep._update_skill(
                    ScopedSession(raw, scope), skill_id=SLUG, body=SkillUpdateRequest(instructions="Mine."),
                    principal=None, viewer=None,
                )
            assert (edit.value.status_code, edit.value.detail) == answer
        assert skill_md(service).read_bytes() == packaged
        refused(lambda service, folders, slug: adapt(service=service, folders=folders, slug=slug, form=AdaptedForm.COPY, body="Mine."))
        assert skill_md(service).read_bytes() == packaged
        assert not os.path.exists(service.root.parent / "skill-bases")
        # The operator view adapts it; the person still changes nothing.
        adapt(service=service, folders=_folders(service), slug=SLUG, form=AdaptedForm.COPY, body="The operator's.")
        adapted = skill_md(service).read_bytes()
        refused(keep_mine)
        refused(reset)
        assert skill_md(service).read_bytes() == adapted
    finally:
        raw.close()


# ── adapting a team's skill ──────────────────────────────────────────────────

LINT = "lint-check"
#: A Factory name the team's skill uses without claiming it (no ``cowork.builtin``).
UNCLAIMED = "debug"


class Team(NamedTuple):
    """A team's Git skill source in the desktop Code store's Skills Library, which the
    adapt route reads (launches.desktop_skill_library)."""

    library: SkillLibraryService
    source_id: str
    repo: Path

    def item(self, name: str) -> str:
        return f"{self.source_id}:skills/{name}/SKILL.md"

    def source(self) -> str:
        return f"team:{self.source_id}@{self.library.store.get(self.source_id).applied_revision}"

    def apply(self, name: str, *, body: str, claims: bool = False, steps: str | None = None) -> None:
        """Commit a change to the team's ``name``, then fetch and Apply it, as the Skills Library's Update does."""
        commit_team_skill(self.repo, name, body=body, claims=claims, steps=steps)
        self.library.refresh(self.source_id)
        self.library.apply_update(self.source_id)


def commit_team_skill(
    repo: Path, name: str, *, body: str, claims: bool = False, steps: str | None = None,
    files: dict[str, str] | None = None,
) -> None:
    """Commit the team's ``name``. A skill that ``claims`` its Factory name can declare its stage's ``steps``."""
    folder = repo / "skills" / name
    folder.mkdir(parents=True, exist_ok=True)
    metadata = f'metadata:\n  cowork.builtin: "{name}"\n  version: "7"\n' if claims else ""
    if steps is not None:
        metadata += f'  cowork.steps: "{steps}"\n'
    (folder / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: The team's {name}.\n{metadata}---\n{body}\n", encoding="utf-8", newline="\n",
    )
    for relative, text in (files or {}).items():
        (folder / relative).parent.mkdir(parents=True, exist_ok=True)
        (folder / relative).write_text(text, encoding="utf-8", newline="\n")
    git(repo, "add", ".")
    git(repo, "commit", "-m", f"{name}: {body}")


def connect_team(tmp_path: Path, *, kind: str) -> Team:
    """A team source holding a Factory skill it claims (kickoff-ticket), an ordinary skill
    with a reference file (lint-check) and a Factory name it doesn't claim (debug),
    connected as a local folder or as a Git URL."""
    repo = repository(tmp_path, "team-skills")
    commit_team_skill(repo, SLUG, body="The team's kickoff.", claims=True, files={"references/ticket.md": "Ticket.\n"})
    commit_team_skill(repo, LINT, body="Lint the team's way.", files={"references/rules.md": "Rule one.\n"})
    commit_team_skill(repo, UNCLAIMED, body="Debug the team's way.")
    root = desktop_coding_root()
    library = SkillLibraryService(root, CodeProjectStore(root))
    location = str(repo) if kind == "folder" else repo.as_uri()
    assert is_local_git_source(location) is (kind == "folder")
    source = library.add(location, git(repo, "branch", "--show-current"), "Team standards")
    return Team(library=library, source_id=source.id, repo=repo)


@pytest.fixture
def team(api, tmp_path) -> Team:
    return connect_team(tmp_path, kind="git")


def adapt_team(api: TestClient, slug: str, *, item: str, form: str, body: str):
    return api.post(
        f"{SKILLS}/{slug}/adapt", json={"form": form, "declarative": body, "teamItemId": item}, headers=WINDOW,
    )


def team_body(form: AdaptedForm) -> str:
    if form == AdaptedForm.THIN:
        return f"\n{TEAM_THIN_HEADER}\n\n- Keep the ticket to one page.\n"
    return "\n# My way\n\nMy own steps, in my words.\n"


def test_the_team_thin_header_names_the_replaced_team_skill_the_bundle_fills():
    assert TEAM_THIN_HEADER == f"Follow `{REPLACED_TEAM}`, with these changes:"
    assert REPLACED_TEAM == "replaced/team.md"


@pytest.mark.parametrize("form", list(AdaptedForm), ids=lambda form: form.value)
def test_a_team_skill_with_a_factory_name_adapts_in_both_forms(api, package, team, form):
    service = seeded()
    body = team_body(form)

    answer = adapt_team(api, SLUG, item=team.item(SLUG), form=form.value, body=body)

    assert answer.status_code == 200, answer.text
    source = team.source()
    assert answer.json()["adaptation"] == {"form": form.value, "state": "up_to_date", "adaptedFrom": source, "current": source}
    assert (answer.json()["declarative"], answer.json()["isBuiltin"]) == (body, False)
    frontmatter, written = frontmatter_and_body(skill_md(service))
    assert frontmatter["description"] == f"The team's {SLUG}."
    assert frontmatter["metadata"][FACTORY_BUILTIN_ORIGIN] == SLUG and frontmatter["metadata"]["version"] == "7"
    assert frontmatter["metadata"][ADAPTED_FROM] == source and frontmatter["metadata"][ADAPTED_FORM] == form.value
    assert written == body
    # A full copy takes the team folder's other files; a thin version follows replaced/team.md and its files.
    assert (service.root / SLUG / "references" / "ticket.md").is_file() is (form == AdaptedForm.COPY)
    # Deleting it puts the built-in back, as for a version of the built-in.
    assert api.delete(f"{SKILLS}/{SLUG}", headers=WINDOW).status_code == 204
    assert service.get_skill(SLUG).metadata.get(ADAPTED_FROM) is None
    assert sorted(path.name for path in (service.root / SLUG).iterdir()) == ["SKILL.md"]


def test_a_thin_team_version_keeps_the_team_header(api, package, team):
    seeded()
    built_in_header = body_for(SLUG, AdaptedForm.THIN)
    refused = adapt_team(api, SLUG, item=team.item(SLUG), form="thin", body=built_in_header)
    assert (refused.status_code, refused.json()["detail"]) == (422, TEAM_THIN_HEADER_MISSING)
    assert adapt_team(api, SLUG, item=team.item(SLUG), form="thin", body=team_body(AdaptedForm.THIN)).status_code == 200
    edit = api.put(f"{SKILLS}/{SLUG}", json={"declarative": "Mine alone."}, headers=WINDOW)
    assert (edit.status_code, edit.json()["detail"]) == (422, TEAM_THIN_HEADER_MISSING)


def _build_steps(service: SkillService, team: Team) -> list[str]:
    """The steps of a Build that starts now, in a Project that switches the team's Build skill on."""
    source, cache = team.library.cache_for(team.source_id)
    layer = TeamLayerSource(
        source_id=source.id, name=source.name, applied_revision=source.applied_revision, cache=cache,
        enabled_paths=frozenset({f"skills/{SLUG}/SKILL.md"}),
    )
    graph = resolve_factory_graph(
        work_kind=None, flow_agent="build", harness="claude_code", layers=SkillLayers(own=service, team=(layer,)),
    )
    assert graph.preview.warnings == []
    assert next(skill.layer for skill in graph.preview.skills if skill.name == SLUG) == "yours"
    return [step.id for step in graph.stage_steps or default_steps("build", None)]


@pytest.mark.parametrize(("form", "after"), [
    (AdaptedForm.THIN, ["plan", "code", "design", "risks", "sign_off"]),
    (AdaptedForm.COPY, ["plan", "code", "risks", "sign_off"]),
], ids=["thin", "copy"])
def test_a_stop_the_team_adds_later_reaches_a_thin_version_and_not_a_full_copy(api, package, team, form, after):
    service = seeded()
    team.apply(SLUG, body="The team's kickoff, with risks.", claims=True, steps="risks: Risks")
    answer = adapt_team(api, SLUG, item=team.item(SLUG), form=form.value, body=team_body(form))
    assert answer.status_code == 200, answer.text
    # The editor reads a missing field as inherited and a value as the version's own.
    assert answer.json().get("factorySteps") == (None if form == AdaptedForm.THIN else "risks: Risks")
    assert ("cowork.steps" in service.get_skill(SLUG).metadata) is (form == AdaptedForm.COPY)
    assert _build_steps(service, team) == ["plan", "code", "risks", "sign_off"]

    team.apply(SLUG, body="The team's kickoff, with a design.", claims=True, steps="design: Design (stop), risks: Risks")

    assert _build_steps(service, team) == after


def test_a_team_skill_with_any_other_name_adapts_as_a_full_copy(api, package, team):
    service = seeded()
    body = team_body(AdaptedForm.COPY)

    answer = adapt_team(api, LINT, item=team.item(LINT), form="copy", body=body)

    assert answer.status_code == 200, answer.text
    source = team.source()
    assert answer.json()["adaptation"] == {"form": "copy", "state": "up_to_date", "adaptedFrom": source, "current": source}
    frontmatter, written = frontmatter_and_body(skill_md(service, LINT))
    assert (frontmatter["name"], frontmatter["description"], written) == (LINT, f"The team's {LINT}.", body)
    assert frontmatter["metadata"][ADAPTED_FROM] == source and frontmatter["metadata"][ADAPTED_FORM] == "copy"
    assert (service.root / LINT / "references" / "rules.md").read_text(encoding="utf-8") == "Rule one.\n"
    assert _listed(api)[LINT]["adaptation"]["state"] == "up_to_date"
    again = adapt_team(api, LINT, item=team.item(LINT), form="copy", body=body)
    assert (again.status_code, again.json()["detail"]) == (409, already_named(LINT))
    assert again.headers[CODE] == "skill_name_taken"
    # No built-in holds the name, so deleting it removes it.
    assert api.delete(f"{SKILLS}/{LINT}", headers=WINDOW).status_code == 204
    assert not (service.root / LINT).exists()


@pytest.mark.parametrize("slug", [LINT, UNCLAIMED])
def test_a_thin_request_for_a_name_no_factory_skill_claims_answers_adapt_form_unavailable(api, package, team, slug):
    service = seeded()
    before = tree(service.root)

    answer = adapt_team(api, slug, item=team.item(slug), form="thin", body=team_body(AdaptedForm.THIN))

    assert (answer.status_code, answer.json()["detail"]) == (422, ADAPT_FORM_UNAVAILABLE)
    assert answer.headers["X-MindsHub-Error-Code"] == ADAPT_FORM_UNAVAILABLE
    assert tree(service.root) == before


def test_a_team_item_that_isnt_the_slugs_skill_is_refused(api, package, team):
    service = seeded()
    before = tree(service.root)
    mismatch = adapt_team(api, "my-lint", item=team.item(LINT), form="copy", body="Mine.")
    assert (mismatch.status_code, mismatch.json()["detail"]) == (422, team_name_mismatch(slug="my-lint", name=LINT))
    assert mismatch.headers[CODE] == "team_skill_mismatch"
    for slug, item in (
        (LINT, f"personal:{LINT}"),
        (LINT, f"no-such-source:skills/{LINT}/SKILL.md"),
        ("absent", f"{team.source_id}:skills/absent/SKILL.md"),
    ):
        missing = adapt_team(api, slug, item=item, form="copy", body="Mine.")
        assert (missing.status_code, missing.json()["detail"]) == (404, TEAM_SKILL_NOT_FOUND), item
        assert missing.headers[CODE] == "team_skill_not_found", item
    assert tree(service.root) == before


@pytest.mark.parametrize("name", ["code_review", "Review", "two--dashes"])
def test_a_team_skill_whose_name_no_skill_may_take_is_refused(api, package, team, name):
    """A team's folder may carry a name the store's own folders refuse. Adapt answers 422 with a reason, not a 500,
    and writes nothing."""
    commit_team_skill(team.repo, name, body="The team's way.")
    team.library.refresh(team.source_id)
    team.library.apply_update(team.source_id)
    service = seeded()
    before = tree(service.root)

    answer = adapt_team(api, name, item=team.item(name), form="copy", body="Mine.")

    assert (answer.status_code, answer.json()["detail"]) == (422, team_name_unusable(name))
    assert answer.headers[CODE] == "team_name_unusable"
    assert tree(service.root) == before


@pytest.mark.parametrize("kind", ["folder", "git"])
def test_adapt_reads_the_clone_at_the_applied_revision_not_the_folder(api, package, tmp_path, kind):
    """An edit the team hasn't committed, in the folder the source names, is in no copy."""
    team = connect_team(tmp_path, kind=kind)
    service = seeded()
    folder = team.repo / "skills" / LINT
    (folder / "SKILL.md").write_text(
        f"---\nname: {LINT}\ndescription: Not committed.\n---\nNot committed.\n", encoding="utf-8",
    )
    (folder / "references" / "rules.md").write_text("Not committed.\n", encoding="utf-8")
    (folder / "draft.md").write_text("Not committed.\n", encoding="utf-8")

    answer = adapt_team(api, LINT, item=team.item(LINT), form="copy", body="Mine.")

    assert answer.status_code == 200, answer.text
    frontmatter, _ = frontmatter_and_body(skill_md(service, LINT))
    assert frontmatter["description"] == f"The team's {LINT}."
    assert frontmatter["metadata"][ADAPTED_FROM] == f"team:{team.source_id}@{git(team.repo, 'rev-parse', 'HEAD')}"
    assert (service.root / LINT / "references" / "rules.md").read_text(encoding="utf-8") == "Rule one.\n"
    assert not (service.root / LINT / "draft.md").exists()


def test_adapt_refuses_while_the_clone_isnt_at_the_applied_revision(api, package, team):
    """Apply moves the clone before it records the revision; a read in between is refused."""
    service = seeded()
    commit_team_skill(team.repo, LINT, body="Lint the team's new way.")
    team.library.refresh(team.source_id)
    _, cache = team.library.cache_for(team.source_id)
    git(cache, "switch", "--detach", team.library.store.get(team.source_id).available_revision)

    answer = adapt_team(api, LINT, item=team.item(LINT), form="copy", body="Mine.")

    assert (answer.status_code, answer.json()["detail"]) == (503, TEAM_SOURCE_MOVING)
    assert answer.headers[CODE] == "team_skill_unavailable"
    assert not (service.root / LINT).exists()


@pytest.mark.parametrize("form", list(AdaptedForm), ids=lambda form: form.value)
def test_an_applied_update_flags_a_full_copy_and_keep_mine_clears_it(api, package, team, form):
    seeded()
    slug = SLUG if form == AdaptedForm.THIN else LINT
    body = team_body(form)
    assert adapt_team(api, slug, item=team.item(slug), form=form.value, body=body).status_code == 200
    recorded = team.source()

    team.apply(slug, body="The team's new way.")

    current = team.source()
    assert current != recorded
    expected = "source_changed" if form == AdaptedForm.THIN else "update_available"
    assert api.get(f"{SKILLS}/{slug}").json()["adaptation"] == {
        "form": form.value, "state": expected, "adaptedFrom": recorded, "current": current,
    }
    update = api.get(f"{SKILLS}/{slug}/update")
    assert update.status_code == 200, update.text
    assert update.json()["current"] == (team.repo / "skills" / slug / "SKILL.md").read_text(encoding="utf-8")
    assert "+The team's new way.\n" in update.json()["diff"]
    assert update.json()["diff"].startswith("--- a/SKILL.md\n+++ b/SKILL.md\n")

    kept = api.post(f"{SKILLS}/{slug}/keep-mine", headers=WINDOW)

    assert kept.status_code == 200, kept.text
    assert kept.json()["adaptation"] == {"form": form.value, "state": "up_to_date", "adaptedFrom": current, "current": current}
    assert kept.json()["declarative"] == body
    assert api.get(f"{SKILLS}/{slug}/update").json()["diff"] == ""


# ── a Code task's copy of a team skill ───────────────────────────────────────


def code_task_skill(team: Team, *, session_id: str) -> tuple[ResolvedSkill, Path]:
    """What a Code task in a Project that switches the team's lint-check on receives."""
    project = CodeProject(
        id="product", name="Product",
        skill_sources=[ProjectSkillSource(source_id=team.source_id, enabled_paths=[f"skills/{LINT}/SKILL.md"])],
    )
    resolution = SkillRuntimeResolver(team.library).resolve(session_id, project)
    [item] = [item for item in resolution.items if item.kind == "skill"]
    return item, Path(resolution.roots[0]) / LINT


def test_a_code_task_loads_the_persons_copy_in_place_of_the_team_skill_it_adapted(api, package, team):
    service = seeded()
    item, folder = code_task_skill(team, session_id="before")
    assert (item.origin, item.source_id) == ("team", team.source_id)
    assert "Lint the team's way." in (folder / "SKILL.md").read_text(encoding="utf-8")

    assert adapt_team(api, LINT, item=team.item(LINT), form="copy", body="My own lint.").status_code == 200

    item, folder = code_task_skill(team, session_id="adapted")
    assert (item.id, item.origin, item.source_name, item.source_path) == (f"adapted:{LINT}", "personal", "Yours", LINT)
    assert "My own lint." in (folder / "SKILL.md").read_text(encoding="utf-8")
    assert "Lint the team's way." not in (folder / "SKILL.md").read_text(encoding="utf-8")
    assert (folder / "references" / "rules.md").read_text(encoding="utf-8") == "Rule one.\n"

    # Turned off, the copy leaves the name to the team's skill.
    assert api.put(f"{SKILLS}/{LINT}", json={"enabled": False}, headers=WINDOW).status_code == 200
    item, folder = code_task_skill(team, session_id="off")
    assert item.origin == "team" and "Lint the team's way." in (folder / "SKILL.md").read_text(encoding="utf-8")

    # A copy of another source's skill of the name doesn't replace this one.
    assert api.put(f"{SKILLS}/{LINT}", json={"enabled": True}, headers=WINDOW).status_code == 200
    document = skill_md(service, LINT)
    document.write_text(document.read_text(encoding="utf-8").replace(team.source_id, "another-source"), encoding="utf-8")
    item, _ = code_task_skill(team, session_id="other-source")
    assert item.origin == "team"


# ── each refusal's code, and what a full copy takes ──────────────────────────


def test_each_adapt_refusal_code_is_named_once():
    assert [refusal.value for refusal in AdaptRefusal] == [
        "adapt_form_unavailable", "team_skill_mismatch", "team_name_unusable", "team_skill_not_found",
        "team_skill_unavailable", "team_skill_invalid", "team_skill_too_large", "skill_name_taken",
    ]
    assert ADAPT_FORM_UNAVAILABLE == AdaptRefusal.FORM_UNAVAILABLE == "adapt_form_unavailable"


def test_a_team_skill_whose_clone_is_gone_answers_unavailable(api, package, team):
    service = seeded()
    _, cache = team.library.cache_for(team.source_id)
    shutil.rmtree(cache)

    answer = adapt_team(api, LINT, item=team.item(LINT), form="copy", body="Mine.")

    assert (answer.status_code, answer.headers[CODE]) == (409, "team_skill_unavailable")
    assert not (service.root / LINT).exists()


def test_a_team_skill_md_with_no_frontmatter_answers_invalid(api, package, team):
    folder = team.repo / "skills" / "plain"
    folder.mkdir()
    (folder / "SKILL.md").write_text("No frontmatter here.\n", encoding="utf-8")
    git(team.repo, "add", ".")
    git(team.repo, "commit", "-m", "plain")
    team.library.refresh(team.source_id)
    team.library.apply_update(team.source_id)
    service = seeded()

    answer = adapt_team(api, "plain", item=team.item("plain"), form="copy", body="Mine.")

    assert (answer.status_code, answer.headers[CODE]) == (422, "team_skill_invalid")
    assert not (service.root / "plain").exists()


def test_a_name_someone_shares_answers_name_taken(api, package, team, monkeypatch):
    seeded()

    def shared(self, slug, *, creating=False):
        raise SkillAlreadyExistsError(f"A skill named '{slug}' is shared with you.")

    monkeypatch.setattr(SkillService, "_refuse_if_reserved", shared)
    answer = adapt_team(api, LINT, item=team.item(LINT), form="copy", body="Mine.")

    assert (answer.status_code, answer.headers[CODE]) == (409, "skill_name_taken")


def test_a_factory_name_the_person_already_adapted_answers_name_taken(api, package, team):
    seeded()
    assert adapt_team(api, SLUG, item=team.item(SLUG), form="copy", body="Mine.").status_code == 200

    again = adapt_team(api, SLUG, item=team.item(SLUG), form="copy", body="Mine again.")

    assert (again.status_code, again.json()["detail"], again.headers[CODE]) == (
        409, already_replaces(SLUG), "skill_name_taken",
    )


def test_keep_mine_after_the_team_removed_its_skill_answers_not_found(api, package, team):
    seeded()
    assert adapt_team(api, LINT, item=team.item(LINT), form="copy", body="Mine.").status_code == 200
    shutil.rmtree(team.repo / "skills" / LINT)
    git(team.repo, "add", "-A")
    git(team.repo, "commit", "-m", "drop lint-check")
    team.library.refresh(team.source_id)
    team.library.apply_update(team.source_id)

    kept = api.post(f"{SKILLS}/{LINT}/keep-mine", headers=WINDOW)

    assert (kept.status_code, kept.headers[CODE]) == (409, "team_skill_not_found")


def test_keep_mine_after_the_source_left_the_library_answers_not_found(api, package, team, monkeypatch):
    """A source removed from the library holds no newer revision, so the copy reads as up to date, and Keep mine
    has no team skill to read."""
    seeded()
    assert adapt_team(api, LINT, item=team.item(LINT), form="copy", body="Mine.").status_code == 200
    gone = team.library.store.get

    def removed(source_id):
        if source_id == team.source_id:
            raise KeyError(source_id)
        return gone(source_id)

    monkeypatch.setattr(team.library.store, "get", removed)
    monkeypatch.setattr("cowork.factory.launches.desktop_skill_library", lambda: team.library)
    kept = api.post(f"{SKILLS}/{LINT}/keep-mine", headers=WINDOW)

    assert (kept.status_code, kept.headers[CODE]) == (409, "team_skill_not_found")


def commit_full_skill(team: Team, name: str, *, extra: dict[str, bytes] | None = None) -> Path:
    """A team skill whose folder holds a script, a picture, a hidden file, a link, a nested Factory skill and the
    store's sidecar name, committed and applied."""
    folder = team.repo / "skills" / name
    (folder / "scripts").mkdir(parents=True)
    (folder / "SKILL.md").write_text(f"---\nname: {name}\ndescription: The team's {name}.\n---\nRun it.\n", encoding="utf-8")
    (folder / "scripts" / "run.sh").write_text("#!/bin/sh\necho run\n", encoding="utf-8")
    (folder / "scripts" / "run.sh").chmod(0o755)
    (folder / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00binary")
    (folder / ".notes.md").write_text("Hidden.\n", encoding="utf-8")
    (folder / "stats.json").write_text('{"uses": 99}\n', encoding="utf-8")
    (folder / "readme-link.md").symlink_to("../../README.md")
    nested = folder / "bundled-factory"
    nested.mkdir()
    (nested / "SKILL.md").write_text(
        '---\nname: bundled-factory\ndescription: Nested.\nmetadata:\n  cowork.builtin: "kickoff-ticket"\n---\nNested.\n',
        encoding="utf-8",
    )
    for relative, data in (extra or {}).items():
        (folder / relative).parent.mkdir(parents=True, exist_ok=True)
        (folder / relative).write_bytes(data)
    (team.repo / "README.md").write_text("The repository's readme.\n", encoding="utf-8")
    git(team.repo, "add", ".")
    git(team.repo, "commit", "-m", f"{name}: full folder")
    team.library.refresh(team.source_id)
    team.library.apply_update(team.source_id)
    return folder


def test_a_full_copy_takes_every_file_binary_ones_and_the_executable_bit(api, package, team):
    service = seeded()
    commit_full_skill(team, "runner")

    answer = adapt_team(api, "runner", item=team.item("runner"), form="copy", body="Mine.")

    assert answer.status_code == 200, answer.text
    copy = service.root / "runner"
    assert sorted(path.relative_to(copy).as_posix() for path in copy.rglob("*") if path.is_file()) == [
        "SKILL.md", "logo.png", "scripts/run.sh",
    ]
    assert (copy / "logo.png").read_bytes() == b"\x89PNG\r\n\x1a\n\x00\x00\x00binary"
    assert (copy / "scripts" / "run.sh").stat().st_mode & 0o100
    assert not (copy / "logo.png").stat().st_mode & 0o111


def test_a_full_copy_over_a_factory_built_in_keeps_none_of_the_built_ins_other_files(
    api, package, team, monkeypatch,
):
    """Files that sit in the store's folder for the built-in once its SKILL.md is the person's, as a file that lands
    there during the adapt does, go: the folder holds exactly the copy's files and the store's usage counters."""
    service = seeded()
    folder = service.root / SLUG
    (folder / "stats.json").write_text('{"uses": 3}\n', encoding="utf-8")
    write_with_starting_text = skill_adaptation._write_with_starting_text

    def landing(**kwargs):
        write_with_starting_text(**kwargs)
        (folder / "notes.md").write_text("The built-in's notes.\n", encoding="utf-8")
        (folder / "references").mkdir()
        (folder / "references" / "old.md").write_text("An old reference.\n", encoding="utf-8")

    monkeypatch.setattr(skill_adaptation, "_write_with_starting_text", landing)
    answer = adapt_team(api, SLUG, item=team.item(SLUG), form="copy", body="Mine.")

    assert answer.status_code == 200, answer.text
    assert sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()) == [
        "SKILL.md", "references/ticket.md", "stats.json",
    ]
    assert (folder / "stats.json").read_text(encoding="utf-8") == '{"uses": 3}\n'


@pytest.mark.skipif(os.name == "nt", reason="Windows has no file name with a backslash")
@pytest.mark.parametrize("form", list(AdaptedForm), ids=lambda form: form.value)
def test_a_team_skill_under_a_folder_name_the_walk_refuses_is_not_found(api, package, team, form):
    """A folder name macOS and Linux allow and the no-follow walk (named_folder) refuses: both forms answer as no
    such team skill, never a 500, and the store keeps the built-in."""
    folder = team.repo / "team\\odd" / SLUG
    folder.mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        f'---\nname: {SLUG}\ndescription: Odd.\nmetadata:\n  cowork.builtin: "{SLUG}"\n---\nOdd.\n', encoding="utf-8",
    )
    git(team.repo, "add", ".")
    git(team.repo, "commit", "-m", "odd")
    team.library.refresh(team.source_id)
    team.library.apply_update(team.source_id)
    service = seeded()
    before = tree(service.root)

    answer = adapt_team(api, SLUG, item=f"{team.source_id}:team\\odd/{SLUG}/SKILL.md", form=form.value, body=team_body(form))

    assert (answer.status_code, answer.headers[CODE]) == (404, "team_skill_not_found")
    assert tree(service.root) == before


@pytest.mark.parametrize("kind", ["git", "folder"])
def test_a_team_skill_at_the_repositorys_top_level_is_actionable_only_in_a_folder_source(
    api, package, tmp_path, kind,
):
    """A Git URL source's skill at the top level has no folder to name the copy, so Adapt answers not found and the
    Skills Library lists it as not actionable. A folder source's top-level skill stays editable."""
    team = connect_team(tmp_path, kind=kind)
    (team.repo / "SKILL.md").write_text("---\nname: top\ndescription: Top.\n---\nTop.\n", encoding="utf-8")
    git(team.repo, "add", ".")
    git(team.repo, "commit", "-m", "top")
    team.library.refresh(team.source_id)
    team.library.apply_update(team.source_id)
    items = {item.id: item for item in team.library.list().items}
    top = items[f"{team.source_id}:SKILL.md"]

    assert (top.actionable, items[team.item(LINT)].actionable) == (kind == "folder", True)
    if kind == "git":
        service = seeded()
        before = tree(service.root)
        answer = adapt_team(api, top.name, item=top.id, form="copy", body="Mine.")
        assert (answer.status_code, answer.headers[CODE]) == (404, "team_skill_not_found")
        assert tree(service.root) == before


def test_a_lowercase_skill_md_adapts_as_discovery_finds_it(api, package, team):
    folder = team.repo / "skills" / "lower"
    folder.mkdir()
    (folder / "skill.md").write_text("---\nname: lower\ndescription: The team's lower.\n---\nLower.\n", encoding="utf-8")
    (folder / "notes.md").write_text("Notes.\n", encoding="utf-8")
    git(team.repo, "add", ".")
    git(team.repo, "commit", "-m", "lower")
    team.library.refresh(team.source_id)
    team.library.apply_update(team.source_id)
    service = seeded()

    answer = adapt_team(
        api, "lower", item=f"{team.source_id}:skills/lower/skill.md", form="copy", body="Mine.",
    )

    assert answer.status_code == 200, answer.text
    frontmatter, written = frontmatter_and_body(service.root / "lower" / "SKILL.md")
    assert (frontmatter["description"], written) == ("The team's lower.", "Mine.")
    assert sorted(path.name for path in (service.root / "lower").iterdir()) == ["SKILL.md", "notes.md"]


@pytest.mark.parametrize("past", ["bytes", "files"])
def test_a_team_skill_past_a_full_copys_limits_is_refused(api, package, team, past):
    if past == "bytes":
        extra = {"model.bin": b"\x00" * (8 * 1024 * 1024)}
    else:
        extra = {f"refs/{index:03}.md": b"Ref.\n" for index in range(PLUGIN_SKILL_FILES_MAX)}
    commit_full_skill(team, "heavy", extra=extra)
    service = seeded()
    before = tree(service.root)

    answer = adapt_team(api, "heavy", item=team.item("heavy"), form="copy", body="Mine.")

    assert (answer.status_code, answer.headers[CODE]) == (422, "team_skill_too_large")
    assert tree(service.root) == before


@pytest.mark.parametrize(("code", "answer"), [
    (errno.EIO, (503, "team_skill_unavailable")), (errno.ELOOP, (404, "team_skill_not_found")),
])
def test_a_folder_read_that_fails_during_a_full_copy_writes_nothing(api, package, team, monkeypatch, code, answer):
    """A skill folder that turned into a link answers as no such skill; any other failed read answers as a read to
    try again, never as a copy without the files it couldn't read."""
    service = seeded()

    def failing(*_args, **_kwargs):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(skill_adaptation, "skill_folder_files", failing)
    refused = adapt_team(api, LINT, item=team.item(LINT), form="copy", body="Mine.")

    assert (refused.status_code, refused.headers[CODE]) == answer
    assert not (service.root / LINT).exists()


#: A file name macOS and Linux allow and the store's no-follow write (valid_parts) refuses.
UNTAKEABLE_FILE = "notes\\odd.md"


@pytest.mark.skipif(os.name == "nt", reason="Windows has no file name with a backslash")
@pytest.mark.parametrize("name", ["runner", SLUG])
def test_a_full_copy_that_meets_a_file_it_cant_take_refuses_the_whole_copy(api, package, team, name):
    """The copy never leaves the file out silently: it refuses, naming the file, and the store keeps what it held,
    the built-in for a Factory name and nothing for any other name."""
    folder = team.repo / "skills" / name
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "SKILL.md").exists():
        (folder / "SKILL.md").write_text(f"---\nname: {name}\ndescription: The team's {name}.\n---\nRun it.\n", encoding="utf-8")
    (folder / UNTAKEABLE_FILE).write_text("Odd.\n", encoding="utf-8")
    git(team.repo, "add", ".")
    git(team.repo, "commit", "-m", f"{name}: an odd file")
    team.library.refresh(team.source_id)
    team.library.apply_update(team.source_id)
    service = seeded()
    before = tree(service.root)

    answer = adapt_team(api, name, item=team.item(name), form="copy", body="Mine.")

    assert (answer.status_code, answer.headers[CODE]) == (422, "team_skill_invalid"), answer.text
    assert UNTAKEABLE_FILE in answer.json()["detail"]
    assert tree(service.root) == before


def test_a_copys_write_refuses_a_path_rather_than_skip_it(package):
    """The write's own check, behind the read's (_team_files), raises for a path it can't write below the folder, so
    adapt_team_skill takes the copy back rather than keep a copy short of a file."""
    service = seeded()

    with pytest.raises(ValueError, match="odd.md"):
        skill_adaptation._write_team_files(
            folders=_folders(service), slug=SLUG, files=[FolderFile(relative=UNTAKEABLE_FILE, content=b"Odd.\n")],
        )

    assert not [path for path in (service.root / SLUG).rglob("*") if "odd" in path.name]


# ── Code mode's Skills Library ───────────────────────────────────────────────


class OneProject:
    """The Code project store Code mode's Skills Library reads, holding one Project."""

    def __init__(self, project: CodeProject) -> None:
        self.project = project

    def list(self) -> list[CodeProject]:
        return [self.project]

    def get(self, project_id: str) -> CodeProject:
        if project_id != self.project.id:
            raise KeyError(project_id)
        return self.project


def code_catalog(team: Team, *, project_id: str | None = "product"):
    project = CodeProject(
        id="product", name="Product",
        skill_sources=[ProjectSkillSource(source_id=team.source_id, enabled_paths=[f"skills/{LINT}/SKILL.md"])],
    )
    library = SkillLibraryService(desktop_coding_root(), OneProject(project))
    return library, library.catalog(CodeSkillService(), project_id)


def test_code_modes_catalog_shows_the_persons_copy_in_effect_as_a_task_loads_it(api, package, team):
    seeded()
    _, before = code_catalog(team)
    [lint] = [item for item in before.items if item.name == LINT]
    assert (lint.id, lint.origin) == (team.item(LINT), "team")

    assert adapt_team(api, LINT, item=team.item(LINT), form="copy", body="My own lint.").status_code == 200

    library, page = code_catalog(team)
    [copy] = [item for item in page.items if item.name == LINT]
    task_item, _ = code_task_skill(team, session_id="catalog")
    assert (copy.id, copy.origin, copy.source_name, copy.enabled) == (task_item.id, "personal", "Yours", True)
    assert [(item.id, item.origin) for item in copy.supersedes] == [(team.item(LINT), "team")]
    assert all(item.id != team.item(LINT) for item in page.items)
    document = library.document(CodeSkillService(), copy.id)
    assert "My own lint." in document.content and "references/rules.md" in document.files

    # With no Project picked, nothing is in effect, so the team's item stays as it is.
    _, unscoped = code_catalog(team, project_id=None)
    assert [item.id for item in unscoped.items if item.name == LINT] == [team.item(LINT)]

    # Turned off, the copy leaves the name to the team's skill, as a task does.
    assert api.put(f"{SKILLS}/{LINT}", json={"enabled": False}, headers=WINDOW).status_code == 200
    _, off = code_catalog(team)
    assert [(item.id, item.supersedes) for item in off.items if item.name == LINT] == [(team.item(LINT), [])]


def test_a_copy_that_doesnt_reach_the_project_leaves_the_team_skill_in_effect(api, package, team):
    """A copy kept to other Projects loads in none of this Project's tasks, so the task and the catalog keep the
    team's skill."""
    seeded()
    assert adapt_team(api, LINT, item=team.item(LINT), form="copy", body="My own lint.").status_code == 200
    limited = api.put(f"{SKILLS}/{LINT}", json={"projects": ["Another"]}, headers=WINDOW)
    assert limited.status_code == 200, limited.text

    item, folder = code_task_skill(team, session_id="elsewhere")
    assert item.origin == "team" and "Lint the team's way." in (folder / "SKILL.md").read_text(encoding="utf-8")
    _, page = code_catalog(team)
    assert [(item.id, item.supersedes) for item in page.items if item.name == LINT] == [(team.item(LINT), [])]


def test_a_copy_of_a_team_skill_that_claims_a_factory_name_isnt_code_modes(api, package, team):
    """A copy that keeps the team's claim on a Factory name is Factory's to place, so Code mode's catalog keeps the
    team's item, as a Code task never loads the copy."""
    seeded()
    assert adapt_team(api, SLUG, item=team.item(SLUG), form="copy", body="Mine.").status_code == 200
    project = CodeProject(
        id="product", name="Product",
        skill_sources=[ProjectSkillSource(source_id=team.source_id, enabled_paths=[f"skills/{SLUG}/SKILL.md"])],
    )
    page = SkillLibraryService(desktop_coding_root(), OneProject(project)).catalog(CodeSkillService(), "product")

    assert [item.id for item in page.items if item.name == SLUG] == [team.item(SLUG)]


def test_keep_mine_and_the_update_of_a_name_with_no_skill_outside_the_factory_set_answer_not_found(api, package):
    seeded()
    for answer in (
        api.post(f"{SKILLS}/no-such-skill/keep-mine", headers=WINDOW), api.get(f"{SKILLS}/no-such-skill/update"),
    ):
        assert answer.status_code == 404, answer.text


def test_a_skill_at_the_sources_root_isnt_a_team_skill_to_adapt(api, package, team):
    """A skill file at the top of the source has no folder name of its own to adapt it under."""
    service = seeded()

    answer = adapt_team(api, LINT, item=f"{team.source_id}:SKILL.md", form="copy", body="Mine.")

    assert (answer.status_code, answer.headers[CODE]) == (404, "team_skill_not_found")
    assert not (service.root / LINT).exists()


def test_an_adapted_item_with_no_copy_behind_it_is_not_found(api, package, team):
    seeded()
    library, _ = code_catalog(team)

    with pytest.raises(KeyError):
        library.document(CodeSkillService(), f"adapted:{LINT}")


def test_a_code_task_leaves_the_stores_usage_counters_out_of_the_persons_copy(api, package, team):
    """Anton's usage counters beside the copy in Skills are no file of the skill's, so the task's copy and its hash
    stay the same however often the person uses the skill."""
    service = seeded()
    assert adapt_team(api, LINT, item=team.item(LINT), form="copy", body="My own lint.").status_code == 200
    item, _ = code_task_skill(team, session_id="unused")
    (service.root / LINT / "stats.json").write_text('{"uses": 3}\n', encoding="utf-8")

    used, used_folder = code_task_skill(team, session_id="used")

    assert used.id == f"adapted:{LINT}" and not (used_folder / "stats.json").exists()
    assert used.content_hash == item.content_hash
