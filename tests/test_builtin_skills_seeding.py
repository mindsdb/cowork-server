"""Seeding the packaged builtins into a per-org skill store.

A fresh org's store starts empty and there is no org-creation hook, so seeding
runs lazily on first read. The interesting cases are all about the version
marker: when it blocks a re-seed, and when it must NOT block one.
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import pytest

import cowork.services.skills as skills_mod
from sqlmodel import Session

from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, TenantScope
from cowork.migrations import BUILTIN_SKILLS_RECORD as DESKTOP_RECORD
from cowork.migrations import BUILTIN_SKILLS_SENTINEL
from cowork.models.setting import Setting
from cowork.services.settings import SettingService
from cowork.services.skills import (
    BUILTIN_SKILLS_DIR,
    BUILTIN_SKILLS_MARKER,
    BUILTIN_SKILLS_RECORD,
    BUILTIN_SKILLS_VERSION,
    CODE_BUILTIN_SKILLS_MARKER,
    CODE_BUILTIN_SKILLS_RECORD,
    CODE_BUILTIN_SKILLS_VERSION,
    CODE_ONLY_BUILTIN_SKILL_NAMES,
    CodeSkillService,
    SeededBuiltins,
    SkillImmutableError,
    SkillService,
    build_turn_skills,
    builtin_fingerprint,
)
from tests.test_builtin_skills_update import _shipped_script

# Loaded before any test patches BUILTIN_SKILLS_DIR, which the script reads as it loads.
SHIPPED_SCRIPT = _shipped_script()


def ensure_builtin_skills(scope) -> bool:
    """``SkillService(scope).ensure_builtin_skills()``, worded for the tests
    below: seeding is a scope-level fact, not a fact about one instance."""
    return SkillService(scope).ensure_builtin_skills()

ORG_A = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
ORG_B = "0f7f0b6a-3f0f-4c58-9e0c-6dbb3ac0f0a1"


def _org(org: str | None = ORG_A, user: str = "u") -> TenantScope:
    return TenantScope(org_mode=True, org_id=org, user_id=user)


@pytest.fixture()
def skills_root(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_SKILLS_DIR", str(tmp_path / "skills"))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path))
    get_app_settings.cache_clear()
    yield tmp_path / "skills"
    get_app_settings.cache_clear()


def _store(org: str = ORG_A) -> Path:
    """Where this org's skills actually live. Asked of the service rather than
    built by hand, so these tests survive the next move of the org layout."""
    return SkillService(_org(org)).root


def _packaged_slugs() -> set[str]:
    return SkillService(_org()).builtin_skill_names()


def test_a_fresh_org_gets_the_packaged_builtins(skills_root):
    assert ensure_builtin_skills(_org()) is True
    assert {s.name for s in SkillService(_org()).list_skills()} == _packaged_slugs()
    assert _packaged_slugs()  # the set is non-empty, or this proves nothing


def test_thermo_nuclear_review_is_code_only(skills_root):
    slug = "thermo-nuclear-code-quality-review"
    assert slug in CODE_ONLY_BUILTIN_SKILL_NAMES
    assert slug not in _packaged_slugs()
    ensure_builtin_skills(_org())
    with pytest.raises(ValueError, match="not found"):
        SkillService(_org()).get_skill(slug)
    with pytest.raises(ValueError, match="reserved for MindsHub Code"):
        SkillService(_org()).create_skill(slug, "Do a strict review.")
    assert slug not in build_turn_skills(_org(), None)

    code_skills = CodeSkillService(_org())
    assert code_skills.ensure_builtin_skills() is True
    skill = code_skills.get_skill(slug)

    assert skill.display_name == "Thermo-Nuclear Code Quality Review"
    assert "code judo" in skill.instructions


def test_code_builtins_seed_lazily_in_local_mode(skills_root):
    code_skills = CodeSkillService(LOCAL_SCOPE)

    assert code_skills.root == skills_root.parent / "code-skills"
    assert code_skills.list_skills() == []
    assert code_skills.ensure_builtin_skills() is True
    assert {skill.name for skill in code_skills.list_skills()} == CODE_ONLY_BUILTIN_SKILL_NAMES


def test_code_builtins_repair_an_empty_directory_after_seeding(skills_root):
    code_skills = CodeSkillService(LOCAL_SCOPE)
    slug = "thermo-nuclear-code-quality-review"
    broken = code_skills.root / slug
    broken.mkdir(parents=True)
    (code_skills.root / CODE_BUILTIN_SKILLS_MARKER).write_text(
        f"{CODE_BUILTIN_SKILLS_VERSION}\n",
        encoding="utf-8",
    )

    assert code_skills.ensure_builtin_skills() is True
    assert code_skills.get_skill(slug).display_name == "Thermo-Nuclear Code Quality Review"


def test_deleted_code_builtin_stays_deleted(skills_root):
    code_skills = CodeSkillService(LOCAL_SCOPE)
    assert code_skills.ensure_builtin_skills() is True
    # A deletion by an older release/on disk must still not be resurrected.
    shutil.rmtree(code_skills.root / "thermo-nuclear-code-quality-review")

    assert code_skills.ensure_builtin_skills() is False
    assert code_skills.list_skills() == []


@pytest.mark.parametrize("scope", [None, LOCAL_SCOPE, _org()], ids=["unscoped", "local", "org"])
@pytest.mark.parametrize("operation", ["create", "update", "rename", "import", "delete", "stage-delete"])
def test_code_store_itself_protects_builtins(skills_root, scope, operation):
    store = CodeSkillService(scope)
    store.ensure_builtin_skills()
    slug = "thermo-nuclear-code-quality-review"
    path = store.root / slug / "SKILL.md"
    before = path.read_bytes()
    personal = store.create_skill("personal-review", "Keep this editable.")
    actions = {
        "create": lambda: store.create_skill(slug, "Changed"),
        "update": lambda: store.update_skill(slug, instructions="Changed"),
        "rename": lambda: store.update_skill(personal.name, label=slug),
        "import": lambda: store.import_skill(before, "SKILL.md"),
        "delete": lambda: store.delete_skill(slug),
        "stage-delete": lambda: store.stage_delete(slug),
    }
    with pytest.raises(SkillImmutableError, match="immutable"):
        actions[operation]()
    assert path.read_bytes() == before
    assert store.get_skill(personal.name).instructions == "Keep this editable."


def test_seeding_is_per_org(skills_root):
    ensure_builtin_skills(_org(ORG_A))
    assert SkillService(_org(ORG_B)).list_skills() == []
    ensure_builtin_skills(_org(ORG_B))
    assert {s.name for s in SkillService(_org(ORG_B)).list_skills()} == _packaged_slugs()


def test_the_second_call_does_nothing(skills_root):
    ensure_builtin_skills(_org())
    assert ensure_builtin_skills(_org()) is False


def test_a_builtin_cannot_be_deleted(skills_root):
    """Packaged skill identities are immutable for every organization role."""
    ensure_builtin_skills(_org())
    svc = SkillService(_org())
    victim = sorted(_packaged_slugs())[0]
    with pytest.raises(PermissionError, match="immutable"):
        svc.delete_skill(victim)

    ensure_builtin_skills(_org())
    assert victim in {s.name for s in svc.list_skills()}


def test_local_builtin_copy_remains_deletable(skills_root):
    """Desktop keeps its historical, single-user editable-copy behavior."""
    import shutil

    victim = sorted(_packaged_slugs())[0]
    source = BUILTIN_SKILLS_DIR / victim
    target = skills_root / victim
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, target)

    assert SkillService(LOCAL_SCOPE).delete_skill(victim) is True
    assert not target.exists()


def test_a_lost_volume_reseeds(skills_root):
    """The marker lives with the skills, not in the DB. Wiping the store must
    look like a fresh org — a DB sentinel would survive and leave it empty."""
    ensure_builtin_skills(_org())
    import shutil

    shutil.rmtree(_store())

    assert ensure_builtin_skills(_org()) is True
    assert {s.name for s in SkillService(_org()).list_skills()} == _packaged_slugs()


def test_a_bumped_version_reseeds(skills_root, monkeypatch):
    ensure_builtin_skills(_org())
    marker = _store() / BUILTIN_SKILLS_MARKER
    assert marker.read_text().strip() == str(BUILTIN_SKILLS_VERSION)

    monkeypatch.setattr("cowork.services.skills.BUILTIN_SKILLS_VERSION", BUILTIN_SKILLS_VERSION + 1)
    assert ensure_builtin_skills(_org()) is True
    assert marker.read_text().strip() == str(BUILTIN_SKILLS_VERSION + 1)


def test_a_corrupt_marker_is_treated_as_unseeded(skills_root):
    _store().mkdir(parents=True)
    (_store() / BUILTIN_SKILLS_MARKER).write_text("not-a-number")
    assert ensure_builtin_skills(_org()) is True


def test_the_marker_is_invisible_to_readers(skills_root):
    """It is a plain file in the store's root, so it must not surface as a skill
    in either read path."""
    ensure_builtin_skills(_org())
    assert (_store() / BUILTIN_SKILLS_RECORD).is_file()
    for name in (BUILTIN_SKILLS_MARKER, BUILTIN_SKILLS_RECORD):
        assert name not in {s.name for s in SkillService(_org()).list_skills()}
        assert name not in build_turn_skills(_org(), None)


def test_local_mode_is_left_alone(skills_root):
    """Desktop seeds at boot into the unkeyed root; this must not double up."""
    assert ensure_builtin_skills(LOCAL_SCOPE) is False
    assert ensure_builtin_skills(None) is False
    assert not skills_root.exists() or list(skills_root.iterdir()) == []


def test_a_missing_org_still_fails_closed(skills_root):
    """Seeding must not soften the store's fail-closed contract: org mode without
    an org id raises, exactly as the SkillService construction right after it
    would. Only filesystem trouble degrades to a no-op."""
    from cowork.db.scoped import MissingTenantScopeError

    with pytest.raises(MissingTenantScopeError):
        ensure_builtin_skills(_org(None))


def test_a_turn_seeds_on_its_own(skills_root, tmp_path):
    """An org that has only ever chatted, never opened the skills menu, still
    gets the builtins into its turn payload."""
    project = tmp_path / "proj"
    project.mkdir()
    payload = build_turn_skills(_org(), str(project))
    assert _packaged_slugs() & set(payload)


def test_an_unwritable_store_does_not_break_reads(skills_root, monkeypatch):
    def _boom(*args, **kwargs):
        raise OSError("read-only filesystem")

    monkeypatch.setattr("cowork.services.skills.SkillService._copy_builtin_skills", _boom)
    assert ensure_builtin_skills(_org()) is False
    assert build_turn_skills(_org(), None) == {}


def test_a_poisoned_slug_does_not_break_the_org(skills_root, tmp_path):
    """The agent writes into its own org's tree on shared storage, so it can
    plant `skills/<builtin-slug>` as a symlink pointing out of the store. That
    one builtin is skipped; letting it propagate would 500 every skills read and
    every turn for the org — a tenant must not be able to do that to itself."""
    escaped = tmp_path / "escaped"
    store = _store()
    store.mkdir(parents=True, exist_ok=True)
    victim = min(_packaged_slugs())
    (store / victim).symlink_to(escaped, target_is_directory=True)

    ensure_builtin_skills(_org())

    assert not escaped.exists()                       # no write through the link
    names = {s.name for s in SkillService(_org()).list_skills()}
    assert victim not in names
    assert names == _packaged_slugs() - {victim}      # the rest still seeded
    assert build_turn_skills(_org(), None)            # and turns still work


def test_a_build_without_the_packaged_skills_is_not_marked_seeded(skills_root, monkeypatch):
    """Nothing to seed from is a packaging fault, not a seeded org. Marking it
    done would leave the org empty forever once the image is fixed."""
    import cowork.services.skills as skills_mod

    packaged = skills_mod.BUILTIN_SKILLS_DIR
    monkeypatch.setattr(skills_mod, "BUILTIN_SKILLS_DIR", Path("/nonexistent"))
    _store().mkdir(parents=True, exist_ok=True)     # store exists, just unseeded

    assert ensure_builtin_skills(_org()) is False
    assert not (_store() / BUILTIN_SKILLS_MARKER).exists()

    # A later build that ships them seeds normally. Restored narrowly rather than
    # with monkeypatch.undo(), which would also revert the fixture's env vars.
    monkeypatch.setattr(skills_mod, "BUILTIN_SKILLS_DIR", packaged)
    assert ensure_builtin_skills(_org()) is True
    assert {s.name for s in SkillService(_org()).list_skills()} == _packaged_slugs()


def test_a_symlink_planted_under_dest_does_not_break_the_org(skills_root, tmp_path):
    """Sibling of the poisoned-slug case: the agent can create the slug folder
    with a symlinked SKILL.md between our exists() check and the write. safe_join
    rejects it with ValueError, which must not escape and 500 the org."""
    escaped = tmp_path / "escaped.md"
    store = _store()
    victim = min(_packaged_slugs())
    (store / victim).mkdir(parents=True)
    (store / victim / "SKILL.md").symlink_to(escaped)   # dangling: exists() is False

    ensure_builtin_skills(_org())                        # must not raise

    assert not escaped.exists()                          # no write through the link
    names = {s.name for s in SkillService(_org()).list_skills()}
    assert names == _packaged_slugs() - {victim}         # the rest still seeded
    assert build_turn_skills(_org(), None)               # and turns still work


def test_file_mode_survives_seeding(skills_root, tmp_path, monkeypatch):
    """copytree preserved mode; the per-file copy must too, or a future builtin
    shipping an executable helper arrives without +x."""
    import cowork.services.skills as skills_mod

    packaged = tmp_path / "packaged"
    (packaged / "with-script" / "scripts").mkdir(parents=True)
    (packaged / "with-script" / "SKILL.md").write_text("---\nname: with-script\n---\nbody")
    helper = packaged / "with-script" / "scripts" / "run.sh"
    helper.write_text("#!/bin/sh\necho hi\n")
    helper.chmod(0o755)
    monkeypatch.setattr(skills_mod, "BUILTIN_SKILLS_DIR", packaged)

    assert ensure_builtin_skills(_org()) is True
    copied = _store() / "with-script" / "scripts" / "run.sh"
    assert copied.stat().st_mode & 0o111, "executable bit lost in the copy"


# ── personal partitions (local tenancy with trusted identity headers) ──────

PARTITION_A = "44e92829-e701-599b-88f9-69f5bf1165eb"
PARTITION_B = "55e92829-e701-599b-88f9-69f5bf1165eb"


def _person(*, partition: str = PARTITION_A, user: str = "alice", resources=None) -> TenantScope:
    from cowork.db.personal_resources import ALL_PERSONAL_RESOURCES

    return TenantScope(
        personal=True,
        org_id=partition,
        user_id=user,
        personal_resources=ALL_PERSONAL_RESOURCES if resources is None else resources,
    )


def test_every_person_gets_their_own_builtin_copies(skills_root, personal_deployment, tmp_path):
    alice, bob = _person(partition=PARTITION_A, user="alice"), _person(partition=PARTITION_B, user="bob")

    assert ensure_builtin_skills(alice) is True
    assert SkillService(alice).root == tmp_path / PARTITION_A / "skills"
    assert {s.name for s in SkillService(alice).list_skills()} == _packaged_slugs()
    # Bob's store is untouched until his own first read seeds it.
    assert SkillService(bob).list_skills() == []
    assert ensure_builtin_skills(bob) is True
    assert {s.name for s in SkillService(bob).list_skills()} == _packaged_slugs()


def test_a_persons_builtin_copy_is_immutable(skills_root, personal_deployment):
    alice = _person()
    ensure_builtin_skills(alice)
    victim = sorted(_packaged_slugs())[0]
    with pytest.raises(SkillImmutableError):
        SkillService(alice).delete_skill(victim)
    with pytest.raises(SkillImmutableError):
        SkillService(alice).update_skill(victim, instructions="changed")
    assert victim in {s.name for s in SkillService(alice).list_skills()}


def test_a_person_with_shared_skills_keeps_the_desktop_store(skills_root, personal_deployment):
    """Skills left off the personal list stay in the unkeyed store, seeded at
    boot. Its builtin copies are mutable there, but nobody created them, so
    only the operator view changes them."""
    shared = _person(resources=frozenset())
    assert ensure_builtin_skills(shared) is False
    assert SkillService(shared).root == skills_root

    victim = sorted(_packaged_slugs())[0]
    target = skills_root / victim
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(BUILTIN_SKILLS_DIR / victim, target)
    with pytest.raises(SkillImmutableError, match="shared with you"):
        SkillService(shared).delete_skill(victim)
    assert SkillService(LOCAL_SCOPE).delete_skill(victim) is True


def test_skill_links_run_only_where_skills_and_projects_are_shared(
    skills_root, personal_deployment, monkeypatch
):
    from cowork.common.settings.app_settings import get_app_settings
    from cowork.db.personal_resources import PersonalResource

    projects_only = frozenset({
        PersonalResource.PROJECTS, PersonalResource.CONVERSATIONS, PersonalResource.FILES,
        PersonalResource.PINS, PersonalResource.SCHEDULES,
    })

    # Skills personal on the deployment: the unkeyed store is the operator
    # view's alone, so nothing fans it out, the operator view included.
    assert SkillService(_person())._link_projects is False
    assert SkillService(_person(resources=frozenset({PersonalResource.SKILLS})))._link_projects is False
    assert SkillService(LOCAL_SCOPE)._link_projects is False

    # Skills shared, projects personal: a person's projects get no fan-out,
    # while the operator view's unkeyed projects still do.
    monkeypatch.setenv("COWORK_PERSONAL_RESOURCES", ",".join(sorted(projects_only)))
    get_app_settings.cache_clear()
    assert SkillService(_person(resources=projects_only))._link_projects is False
    assert SkillService(LOCAL_SCOPE)._link_projects is True

    # Both shared: today's stack.
    monkeypatch.setenv("COWORK_PERSONAL_RESOURCES", "")
    get_app_settings.cache_clear()
    assert SkillService(_person(resources=frozenset()))._link_projects is True
    assert SkillService(LOCAL_SCOPE)._link_projects is True
    assert SkillService(_org())._link_projects is False


def test_an_org_seeded_before_the_refresh_skill_gets_it(skills_root):
    """Version 2 ships scheduled-artifact-refresh to stores seeded at version 1."""
    ensure_builtin_skills(_org())
    shutil.rmtree(_store() / "scheduled-artifact-refresh")
    (_store() / BUILTIN_SKILLS_MARKER).write_text("1")

    assert ensure_builtin_skills(_org()) is True
    assert (_store() / "scheduled-artifact-refresh" / "SKILL.md").is_file()


# ── the seeding record: changes under one version number ───────────────────


@dataclass
class Package:
    """A packaged builtins folder of the test's own. ``ship`` changes a skill as
    a pull request into factory-m0 does: under the same version number, with
    every version it ever held listed as shipped, and introduced in the current
    number."""

    root: Path
    shipped: dict[str, set[str]] = field(default_factory=dict)

    def ship(self, slug: str, text: str) -> None:
        folder = self.root / slug
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "SKILL.md").write_text(_body(slug, text))
        self.shipped.setdefault(slug, set()).add(builtin_fingerprint(folder))
        skills_mod._packaged_builtin_fingerprints.cache_clear()


def _body(slug: str, text: str) -> str:
    return f"---\nname: {slug}\ndescription: {text}\n---\n\n{text}\n"


@pytest.fixture()
def package(skills_root, tmp_path, monkeypatch) -> Iterator[Package]:
    package = Package(root=tmp_path / "packaged")
    package.root.mkdir()
    monkeypatch.setattr(skills_mod, "BUILTIN_SKILLS_DIR", package.root)
    monkeypatch.setattr(
        skills_mod, "shipped_builtin_fingerprints", lambda slug: frozenset(package.shipped.get(slug, ()))
    )
    # Each skill here first shipped in the current number, as a pull request
    # into factory-m0 records it, so the introduced-in rule alone would take a
    # store at that number to have deleted a skill it lacks.
    monkeypatch.setattr(skills_mod, "builtin_introduced_in", lambda slug: skills_mod.BUILTIN_SKILLS_VERSION)
    skills_mod._packaged_builtin_fingerprints.cache_clear()
    yield package
    skills_mod._packaged_builtin_fingerprints.cache_clear()


def _text(store: Path, slug: str) -> str:
    return (store / slug / "SKILL.md").read_text()


def _record(store: Path) -> SeededBuiltins | None:
    return SeededBuiltins.parse((store / BUILTIN_SKILLS_RECORD).read_text())


@dataclass
class DesktopDb:
    """The desktop database's seeding rows, read and written raw, as
    ``seed_builtin_skills`` does."""

    session: Session
    store: Path

    def seed(self) -> bool:
        from cowork.migrations import seed_builtin_skills

        return seed_builtin_skills(self.session)

    def value(self, key: str) -> str | None:
        row = SettingService(self.session)._fetch_row(key)
        return None if row is None else row.value

    def put(self, key: str, value: str) -> None:
        row = SettingService(self.session)._fetch_row(key) or Setting(key=key, value=value)
        row.value = value
        self.session.add(row)
        self.session.commit()

    def clear(self) -> None:
        for key in (BUILTIN_SKILLS_SENTINEL, DESKTOP_RECORD):
            row = SettingService(self.session)._fetch_row(key)
            if row is not None:
                self.session.delete(row)
        self.session.commit()


@pytest.fixture()
def desktop(skills_root) -> Iterator[DesktopDb]:
    """The desktop database, with the sentinel and the record rows cleared
    before and after."""
    from cowork.db.session import get_open_session

    db = DesktopDb(session=get_open_session(), store=SkillService(LOCAL_SCOPE).root)
    db.clear()
    try:
        yield db
    finally:
        db.clear()
        db.session.close()


def test_a_second_change_under_one_number_reaches_an_org_seeded_after_the_first(package):
    package.ship("alpha", "first change")
    assert ensure_builtin_skills(_org()) is True
    assert _text(_store(), "alpha") == _body("alpha", "first change")

    package.ship("alpha", "second change")

    assert ensure_builtin_skills(_org()) is True
    assert _text(_store(), "alpha") == _body("alpha", "second change")
    assert (_store() / BUILTIN_SKILLS_MARKER).read_text() == f"{BUILTIN_SKILLS_VERSION}\n"
    assert ensure_builtin_skills(_org()) is False


def test_a_second_change_under_one_number_reaches_a_desktop_seeded_after_the_first(package, desktop):
    package.ship("alpha", "first change")
    assert desktop.seed() is True
    assert _text(desktop.store, "alpha") == _body("alpha", "first change")

    package.ship("alpha", "second change")

    assert desktop.seed() is True
    assert _text(desktop.store, "alpha") == _body("alpha", "second change")
    assert desktop.seed() is False


def test_a_deleted_builtin_stays_deleted_with_a_record(package, monkeypatch):
    package.ship("alpha", "first change")
    package.ship("beta", "beta")
    ensure_builtin_skills(_org())
    shutil.rmtree(_store() / "beta")
    package.ship("alpha", "second change")
    # The introduced-in rule would copy beta: the record alone keeps it deleted.
    monkeypatch.setattr(skills_mod, "builtin_introduced_in", lambda slug: 1 << 30)

    assert ensure_builtin_skills(_org()) is True

    assert _text(_store(), "alpha") == _body("alpha", "second change")
    assert not (_store() / "beta").exists()
    assert set(_record(_store()).builtins) == {"alpha", "beta"}


def test_a_deleted_builtin_stays_deleted_on_desktop_with_a_record(package, desktop, monkeypatch):
    package.ship("alpha", "first change")
    package.ship("beta", "beta")
    desktop.seed()
    shutil.rmtree(desktop.store / "beta")
    package.ship("alpha", "second change")
    monkeypatch.setattr(skills_mod, "builtin_introduced_in", lambda slug: 1 << 30)

    assert desktop.seed() is True

    assert _text(desktop.store, "alpha") == _body("alpha", "second change")
    assert not (desktop.store / "beta").exists()


def test_a_new_builtin_under_one_number_is_copied(package):
    package.ship("alpha", "alpha")
    ensure_builtin_skills(_org())

    # Introduced in the store's own number, so only the record says it is new.
    package.ship("gamma", "gamma")

    assert ensure_builtin_skills(_org()) is True
    assert _text(_store(), "gamma") == _body("gamma", "gamma")


def test_a_new_builtin_under_one_number_is_copied_on_desktop(package, desktop):
    package.ship("alpha", "alpha")
    desktop.seed()
    package.ship("gamma", "gamma")

    assert desktop.seed() is True
    assert _text(desktop.store, "gamma") == _body("gamma", "gamma")


def test_a_store_above_the_packaged_number_is_never_seeded(package):
    package.ship("alpha", "first change")
    ensure_builtin_skills(_org())
    # A newer build seeded it; this older one has another alpha and a new skill.
    (_store() / BUILTIN_SKILLS_MARKER).write_text(f"{BUILTIN_SKILLS_VERSION + 1}\n")
    package.ship("alpha", "older build's alpha")
    package.ship("gamma", "gamma")

    assert ensure_builtin_skills(_org()) is False
    assert _text(_store(), "alpha") == _body("alpha", "first change")
    assert not (_store() / "gamma").exists()
    assert (_store() / BUILTIN_SKILLS_MARKER).read_text() == f"{BUILTIN_SKILLS_VERSION + 1}\n"


def test_a_desktop_above_the_packaged_number_is_never_seeded(package, desktop):
    package.ship("alpha", "first change")
    desktop.seed()
    desktop.put(BUILTIN_SKILLS_SENTINEL, str(BUILTIN_SKILLS_VERSION + 1))
    package.ship("alpha", "older build's alpha")

    assert desktop.seed() is False
    assert _text(desktop.store, "alpha") == _body("alpha", "first change")
    assert desktop.value(BUILTIN_SKILLS_SENTINEL) == str(BUILTIN_SKILLS_VERSION + 1)


def test_an_old_store_without_a_record_seeds_by_the_introduced_in_rule(package, monkeypatch):
    """A store an older build seeded one number ago: a builtin it lacks that
    shipped by then stays deleted, a newer one is copied, a shipped copy is
    updated, and the store gets a record."""
    package.ship("alpha", "first change")
    package.ship("beta", "beta")
    store = _store()
    store.mkdir(parents=True)
    shutil.copytree(package.root / "alpha", store / "alpha")
    (store / BUILTIN_SKILLS_MARKER).write_text(f"{BUILTIN_SKILLS_VERSION - 1}\n")
    package.ship("alpha", "second change")
    package.ship("gamma", "gamma")
    introduced = {"alpha": 1, "beta": BUILTIN_SKILLS_VERSION - 1, "gamma": BUILTIN_SKILLS_VERSION}
    monkeypatch.setattr(skills_mod, "builtin_introduced_in", introduced.__getitem__)

    assert ensure_builtin_skills(_org()) is True

    assert _text(store, "alpha") == _body("alpha", "second change")
    assert not (store / "beta").exists()
    assert _text(store, "gamma") == _body("gamma", "gamma")
    assert _record(store) == SkillService(_org()).packaged_builtins_record()


def test_a_builtin_deleted_before_records_stays_deleted_after_an_edit_regenerates_the_manifest(package, monkeypatch):
    """A store an older build seeded at the number below this one, with no
    record, whose person deleted beta. A pull request edits beta and
    regenerates shipped.json, whose baseline (staging) lacks it: the manifest
    keeps beta's introduced-in number, so beta stays deleted."""
    package.ship("alpha", "alpha")
    package.ship("beta", "beta")
    store = _store()
    store.mkdir(parents=True)
    shutil.copytree(package.root / "alpha", store / "alpha")
    (store / BUILTIN_SKILLS_MARKER).write_text(f"{BUILTIN_SKILLS_VERSION - 1}\n")
    package.ship("beta", "beta, edited")
    head = {"beta": {"introduced": BUILTIN_SKILLS_VERSION - 2, "version": BUILTIN_SKILLS_VERSION - 1, "current": "b"}}
    entry = SHIPPED_SCRIPT.entry_for(
        "beta", "b-edited", BUILTIN_SKILLS_VERSION, {}, store_last=1, head=head,
    )
    introduced = {"alpha": 1, "beta": entry["introduced"]}
    monkeypatch.setattr(skills_mod, "builtin_introduced_in", introduced.__getitem__)

    assert ensure_builtin_skills(_org()) is True

    assert not (store / "beta").exists()
    assert entry["introduced"] == BUILTIN_SKILLS_VERSION - 2


def test_an_old_store_without_a_record_at_the_packaged_number_seeds_once_and_resurrects_nothing(package):
    package.ship("alpha", "first change")
    package.ship("beta", "beta")
    store = _store()
    store.mkdir(parents=True)
    shutil.copytree(package.root / "alpha", store / "alpha")
    (store / BUILTIN_SKILLS_MARKER).write_text(f"{BUILTIN_SKILLS_VERSION}\n")
    package.ship("alpha", "second change")

    assert ensure_builtin_skills(_org()) is True
    assert _text(store, "alpha") == _body("alpha", "second change")
    assert not (store / "beta").exists()
    assert ensure_builtin_skills(_org()) is False


def test_a_store_seeded_before_records_gets_the_builtins_added_after_it(package):
    """A store an older build seeded at the number below this one, with no
    record, crosses the number once: a builtin added since then arrives, and
    so does one added later under the same number, by the record."""
    package.ship("alpha", "alpha")
    store = _store()
    store.mkdir(parents=True)
    shutil.copytree(package.root / "alpha", store / "alpha")
    (store / BUILTIN_SKILLS_MARKER).write_text(f"{BUILTIN_SKILLS_VERSION - 1}\n")
    package.ship("beta", "beta")

    assert ensure_builtin_skills(_org()) is True
    assert _text(store, "beta") == _body("beta", "beta")
    package.ship("gamma", "gamma")
    assert ensure_builtin_skills(_org()) is True
    assert _text(store, "gamma") == _body("gamma", "gamma")
    assert ensure_builtin_skills(_org()) is False


def test_a_record_of_another_number_is_not_used(package, monkeypatch):
    """A build without the record moved the marker past the record: a builtin
    it brought and the person deleted is in no record, and must stay deleted."""
    package.ship("alpha", "alpha")
    ensure_builtin_skills(_org())
    monkeypatch.setattr(skills_mod, "BUILTIN_SKILLS_VERSION", BUILTIN_SKILLS_VERSION + 1)
    (_store() / BUILTIN_SKILLS_MARKER).write_text(f"{BUILTIN_SKILLS_VERSION + 1}\n")
    package.ship("beta", "beta")  # introduced in the new number, then deleted

    assert ensure_builtin_skills(_org()) is True
    assert not (_store() / "beta").exists()
    assert _record(_store()).version == BUILTIN_SKILLS_VERSION + 1


def test_a_corrupt_record_seeds_as_no_record(package):
    package.ship("alpha", "alpha")
    package.ship("beta", "beta")
    ensure_builtin_skills(_org())
    shutil.rmtree(_store() / "beta")
    (_store() / BUILTIN_SKILLS_RECORD).write_text("{not json")

    assert ensure_builtin_skills(_org()) is True
    assert not (_store() / "beta").exists()
    assert _record(_store()) == SkillService(_org()).packaged_builtins_record()


def test_the_integer_markers_keep_their_format(package, desktop):
    package.ship("alpha", "alpha")

    ensure_builtin_skills(_org())
    desktop.seed()
    code_skills = CodeSkillService(LOCAL_SCOPE)
    code_skills.ensure_builtin_skills()

    assert (_store() / BUILTIN_SKILLS_MARKER).read_text() == f"{BUILTIN_SKILLS_VERSION}\n"
    assert desktop.value(BUILTIN_SKILLS_SENTINEL) == str(BUILTIN_SKILLS_VERSION)
    assert (code_skills.root / CODE_BUILTIN_SKILLS_MARKER).read_text() == f"{CODE_BUILTIN_SKILLS_VERSION}\n"
    # The record sits beside each marker, under its own name.
    assert _record(_store()).builtins == {"alpha": builtin_fingerprint(package.root / "alpha")}
    assert SeededBuiltins.parse(desktop.value(DESKTOP_RECORD)) == SkillService(LOCAL_SCOPE).packaged_builtins_record()
    code_record = SeededBuiltins.parse((code_skills.root / CODE_BUILTIN_SKILLS_RECORD).read_text())
    assert code_record == SeededBuiltins(version=CODE_BUILTIN_SKILLS_VERSION, builtins={})
