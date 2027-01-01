"""Updating a store's copy of a packaged builtin when a new version ships.

A copy is replaced only when it is exactly a version we shipped, in one atomic
replace of its SKILL.md; one someone edited, one holding a link, and one someone
deleted are left as they are.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

import pytest

import cowork.services.skills as skills_mod
from cowork.common import paths
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, TenantScope
from cowork.services.skills import (
    BUILTIN_SKILLS_DIR,
    BUILTIN_SKILLS_MARKER,
    BUILTIN_SKILLS_SHIPPED,
    BUILTIN_SKILLS_VERSION,
    CODE_BUILTIN_SKILLS_VERSION,
    CODE_ONLY_BUILTIN_SKILL_NAMES,
    SkillService,
    builtin_fingerprint,
    build_turn_skills,
    fingerprint_skill_files,
)
from tests.support.coding.service_fakes import git, repository

ORG = "6ba7b810-9dad-11d1-80b4-00c04fd430c8"
SLUG = "pdf"
OLD_BODY = "---\nname: pdf\ndescription: An earlier shipped version.\n---\n\nUse pdftotext.\n"


def _org() -> TenantScope:
    return TenantScope(org_mode=True, org_id=ORG, user_id="u")


@pytest.fixture()
def skills_root(tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.setenv("COWORK_SKILLS_DIR", str(tmp_path / "skills"))
    monkeypatch.setenv("COWORK_SHARED_DIR", str(tmp_path))
    get_app_settings.cache_clear()
    yield tmp_path / "skills"
    get_app_settings.cache_clear()


def _store() -> Path:
    return SkillService(_org()).root


def _seed_at_previous_version_with(body: str, *, shipped: bool, monkeypatch) -> Path:
    """An org seeded one version ago whose pdf copy holds ``body``, plus a usage sidecar."""
    SkillService(_org()).ensure_builtin_skills()
    copy = _store() / SLUG
    (copy / "SKILL.md").write_text(body)
    (copy / "stats.json").write_text('{"total_recalls": 3}')
    (_store() / BUILTIN_SKILLS_MARKER).write_text(f"{BUILTIN_SKILLS_VERSION - 1}\n")
    if shipped:
        old = builtin_fingerprint(copy)
        real = skills_mod.shipped_builtin_fingerprints
        monkeypatch.setattr(
            skills_mod, "shipped_builtin_fingerprints",
            lambda slug: real(slug) | {old} if slug == SLUG else real(slug),
        )
    return copy


def test_an_unedited_copy_of_an_older_version_is_updated(skills_root, monkeypatch):
    copy = _seed_at_previous_version_with(OLD_BODY, shipped=True, monkeypatch=monkeypatch)

    assert SkillService(_org()).ensure_builtin_skills() is True

    assert (copy / "SKILL.md").read_bytes() == (BUILTIN_SKILLS_DIR / SLUG / "SKILL.md").read_bytes()
    assert (copy / "stats.json").read_text() == '{"total_recalls": 3}'
    # Nothing left behind that a listing could mistake for a skill.
    assert {s.name for s in SkillService(_org()).list_skills()} == SkillService(_org()).builtin_skill_names()
    assert SLUG in build_turn_skills(_org(), None)


def test_an_edited_copy_is_left_as_it_is(skills_root, monkeypatch):
    edited = OLD_BODY + "\nMy own extra step.\n"
    copy = _seed_at_previous_version_with(edited, shipped=False, monkeypatch=monkeypatch)

    SkillService(_org()).ensure_builtin_skills()

    assert (copy / "SKILL.md").read_text() == edited


def test_a_deleted_builtin_stays_deleted_when_a_new_version_ships(skills_root):
    SkillService(_org()).ensure_builtin_skills()
    shutil.rmtree(_store() / SLUG)
    (_store() / BUILTIN_SKILLS_MARKER).write_text(f"{BUILTIN_SKILLS_VERSION - 1}\n")

    SkillService(_org()).ensure_builtin_skills()

    assert not (_store() / SLUG).exists()
    assert (_store() / BUILTIN_SKILLS_MARKER).read_text().strip() == str(BUILTIN_SKILLS_VERSION)


def test_a_copy_holding_a_link_is_not_updated_or_written_through(skills_root, monkeypatch, tmp_path):
    copy = _seed_at_previous_version_with(OLD_BODY, shipped=False, monkeypatch=monkeypatch)
    outside = tmp_path / "outside.md"
    outside.write_text("not ours")
    (copy / "extra.md").symlink_to(outside)
    # Even if the files read through the link matched a shipped version, a copy
    # holding a link is never treated as one.
    as_if_regular = skills_mod.fingerprint_skill_files(
        {"SKILL.md": OLD_BODY.encode(), "extra.md": b"not ours"})
    monkeypatch.setattr(skills_mod, "shipped_builtin_fingerprints", lambda slug: frozenset({as_if_regular}))

    SkillService(_org()).ensure_builtin_skills()

    assert (copy / "SKILL.md").read_text() == OLD_BODY
    assert outside.read_text() == "not ours"


def test_a_slug_planted_as_a_link_is_not_updated(skills_root, monkeypatch, tmp_path):
    SkillService(_org()).ensure_builtin_skills()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "SKILL.md").write_text(OLD_BODY)
    shutil.rmtree(_store() / SLUG)
    (_store() / SLUG).symlink_to(elsewhere, target_is_directory=True)
    (_store() / BUILTIN_SKILLS_MARKER).write_text(f"{BUILTIN_SKILLS_VERSION - 1}\n")
    old = builtin_fingerprint(elsewhere)
    monkeypatch.setattr(skills_mod, "shipped_builtin_fingerprints", lambda slug: frozenset({old}))

    SkillService(_org()).ensure_builtin_skills()

    assert (elsewhere / "SKILL.md").read_text() == OLD_BODY
    assert os.path.islink(_store() / SLUG)


def test_desktop_updates_an_unedited_copy_and_keeps_a_deleted_one_deleted(skills_root, monkeypatch):
    from cowork.db.session import get_open_session
    from cowork.migrations import BUILTIN_SKILLS_SENTINEL, Setting, seed_builtin_skills
    from cowork.services.settings import SettingService

    store = SkillService(LOCAL_SCOPE)
    store._copy_builtin_skills()
    (store.root / SLUG / "SKILL.md").write_text(OLD_BODY)
    old = builtin_fingerprint(store.root / SLUG)
    real = skills_mod.shipped_builtin_fingerprints
    monkeypatch.setattr(skills_mod, "shipped_builtin_fingerprints",
                        lambda slug: real(slug) | {old} if slug == SLUG else real(slug))
    deleted = "gmail"
    shutil.rmtree(store.root / deleted)

    session = get_open_session()
    try:
        # A raw row, as migrations writes it: the sentinel isn't a user setting.
        row = SettingService(session)._fetch_row(BUILTIN_SKILLS_SENTINEL)
        if row is None:
            row = Setting(key=BUILTIN_SKILLS_SENTINEL, value="")
        row.value = str(BUILTIN_SKILLS_VERSION - 1)
        session.add(row)
        session.commit()
        assert seed_builtin_skills(session) is True
    finally:
        row = SettingService(session)._fetch_row(BUILTIN_SKILLS_SENTINEL)
        if row is not None:
            session.delete(row)
            session.commit()
        session.close()

    assert (store.root / SLUG / "SKILL.md").read_bytes() == (BUILTIN_SKILLS_DIR / SLUG / "SKILL.md").read_bytes()
    assert not (store.root / deleted).exists()


def test_every_packaged_builtin_is_in_the_shipped_list():
    """Run scripts/builtin_skills_shipped.py after changing a builtin, or stores
    holding the version you replaced can never be updated."""
    shipped = json.loads(BUILTIN_SKILLS_SHIPPED.read_text())
    for src in sorted(p for p in BUILTIN_SKILLS_DIR.iterdir() if (p / "SKILL.md").is_file()):
        entry = shipped.get(src.name)
        assert entry, f"{src.name} is missing from {BUILTIN_SKILLS_SHIPPED.name}"
        assert builtin_fingerprint(src) in entry["shipped"], f"{src.name}'s current content is not listed"
        # Edited without regenerating: the script, which refuses a change
        # without a version bump, never saw this content.
        assert entry["current"] == builtin_fingerprint(src), (
            f"{src.name} changed since {BUILTIN_SKILLS_SHIPPED.name} was written: bump the version, "
            "then run python scripts/builtin_skills_shipped.py"
        )
        store_version = (
            CODE_BUILTIN_SKILLS_VERSION if src.name in CODE_ONLY_BUILTIN_SKILL_NAMES else BUILTIN_SKILLS_VERSION
        )
        assert 1 <= entry["introduced"] <= entry["version"] <= store_version


@pytest.mark.parametrize("slug", (
    "answer-question", "find-and-fix", "kickoff-ticket", "pr-review", "review-own-pr", "start-work",
))
def test_shipped_factory_agent_skills_explain_separate_handoff(slug):
    skill = (BUILTIN_SKILLS_DIR / slug / "SKILL.md").read_text(encoding="utf-8")
    assert "When you hand off with `step_done(summary, next)`, omit `agent_step`." in skill


def _shipped_script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "builtin_skills_shipped.py"
    spec = importlib.util.spec_from_file_location("builtin_skills_shipped", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_new_builtin_is_introduced_in_the_bumped_version():
    script = _shipped_script()
    previous = {"pdf": {"introduced": 1, "version": 3, "current": "a"}}
    # Added and regenerated before the bump: refused, or stores at 3 would
    # take it for a builtin they deleted and never get it.
    with pytest.raises(script.NeedsVersionBump):
        script.entry_for("new-skill", "n", 3, previous, store_last=3)
    # After the bump: introduced in 4, and it stays 4 when regenerated again.
    entry = script.entry_for("new-skill", "n", 4, previous, store_last=3)
    assert entry == {"introduced": 4, "version": 4, "current": "n"}
    again = script.entry_for("new-skill", "n", 5, {**previous, "new-skill": entry}, store_last=4)
    assert again["introduced"] == 4 and again["version"] == 4


def test_a_changed_builtin_needs_a_version_bump():
    script = _shipped_script()
    previous = {"pdf": {"introduced": 1, "version": 3, "current": "old"}}
    with pytest.raises(script.NeedsVersionBump):
        script.entry_for("pdf", "new", 3, previous, store_last=3)
    assert script.entry_for("pdf", "new", 4, previous, store_last=3) == {
        "introduced": 1, "version": 4, "current": "new"}
    # Unchanged content keeps the version it shipped under.
    assert script.entry_for("pdf", "old", 4, previous, store_last=3)["version"] == 3


def test_a_change_is_compared_with_the_stores_last_version_not_the_skills():
    # A bump that changed only docx leaves pdf recorded at 3 while stores are
    # at 4. Editing pdf with the version still at 4 must be refused: stores at
    # marker 4 never re-seed, so the edit would never arrive.
    script = _shipped_script()
    released = {
        "pdf": {"introduced": 1, "version": 3, "current": "pdf-v3"},
        "docx": {"introduced": 1, "version": 4, "current": "docx-v4"},
    }
    with pytest.raises(script.NeedsVersionBump, match="above 4"):
        script.entry_for("pdf", "pdf-edited", 4, released, store_last=4)
    assert script.entry_for("pdf", "pdf-edited", 5, released, store_last=4)["version"] == 5


def test_the_heads_version_is_kept_only_above_the_baseline_and_not_above_the_store():
    script = _shipped_script()
    released = {"pdf": {"introduced": 1, "version": 3, "current": "pdf-v3"}}
    head = {
        "pdf": {"introduced": 1, "version": 4, "current": "pdf-v4"},
        "new-skill": {"introduced": 4, "version": 4, "current": "n"},
    }
    # The head recorded this content at 4, between the baseline's 3 and the store's 5.
    assert script.entry_for("pdf", "pdf-v4", 5, released, store_last=3, head=head)["version"] == 4
    assert script.entry_for("new-skill", "n", 5, released, store_last=3, head=head) == {
        "introduced": 4, "version": 4, "current": "n"}
    # Other content than the head recorded takes the store's version.
    assert script.entry_for("pdf", "pdf-v5", 5, released, store_last=3, head=head)["version"] == 5
    # Not above the baseline's: the baseline's stores are already there.
    assert script.entry_for("pdf", "pdf-v4", 5, released, store_last=4, head=head)["version"] == 5
    stale_new = {"new-skill": {**head["new-skill"], "introduced": 3}}
    assert script.entry_for("new-skill", "n", 5, released, store_last=3, head=stale_new)["introduced"] == 5
    # Introduced above its own version: not a manifest the script writes.
    inverted = {"new-skill": {**head["new-skill"], "introduced": 5}}
    assert script.entry_for("new-skill", "n", 5, released, store_last=3, head=inverted) == {
        "introduced": 5, "version": 5, "current": "n"}
    # Equal to the store's: added in 4 and edited again in 5, both since the baseline.
    edited_new = {"new-skill": {"introduced": 4, "version": 5, "current": "n2"}}
    assert script.entry_for("new-skill", "n2", 5, released, store_last=3, head=edited_new) == {
        "introduced": 4, "version": 5, "current": "n2"}
    # Above the store's: the constant was lowered after the manifest was written.
    lowered = {"pdf": {**head["pdf"], "version": 5}}
    assert script.entry_for("pdf", "pdf-v4", 4, released, store_last=3, head=lowered)["version"] == 4
    # No baseline manifest: the head's own manifest is not trusted.
    assert script.entry_for("pdf", "pdf-v4", 5, {}, store_last=0, bootstrap_introduced=1, head={
        "pdf": {"introduced": 2, "version": 4, "current": "pdf-v4"}}) == {
        "introduced": 1, "version": 5, "current": "pdf-v4"}


def test_an_edited_builtin_the_baseline_lacks_keeps_the_version_it_was_introduced_in():
    # Staging's manifest holds no Factory builtin, so each one is absent from
    # the baseline while the branch's own manifest records it.
    script = _shipped_script()
    staging = {"pdf": {"introduced": 1, "version": 6, "current": "pdf-v6"}}
    head = {"start-work": {"introduced": 12, "version": 16, "current": "sw-v16"}}

    edited = script.entry_for("start-work", "sw-edited", 25, staging, store_last=6, head=head)

    assert edited == {"introduced": 12, "version": 25, "current": "sw-edited"}
    # Unchanged content keeps what the head recorded, as before.
    assert script.entry_for("start-work", "sw-v16", 25, staging, store_last=6, head=head) == {
        "introduced": 12, "version": 16, "current": "sw-v16"}
    # A builtin new on the branch still takes the store's version.
    assert script.entry_for("brand-new", "b", 25, staging, store_last=6, head=head) == {
        "introduced": 25, "version": 25, "current": "b"}
    # A head value at or below the baseline's stores, or above the store's, is not kept.
    for stale in (6, 26):
        bad = {"start-work": {**head["start-work"], "introduced": stale}}
        assert script.entry_for("start-work", "sw-edited", 25, staging, store_last=6, head=bad)["introduced"] == 25


@pytest.fixture()
def manifest_branch(tmp_path, monkeypatch):
    """The manifest script on a scratch folder of builtins, without git.

    Each call writes the given skill bodies (and a shipped.json, if given), sets
    the store's version and the baseline manifest, runs the script as an author
    does (it writes shipped.json) or as CI does (--check), and returns its exit
    code and the shipped.json it leaves.
    """
    script = _shipped_script()
    builtins = tmp_path / "skills_builtin"
    builtins.mkdir()
    shipped = builtins / "shipped.json"
    state = {}
    monkeypatch.setattr(script, "BUILTIN_SKILLS_DIR", builtins)
    monkeypatch.setattr(script, "BUILTIN_SKILLS_SHIPPED", shipped)
    monkeypatch.setattr(script, "existing_refs", lambda: [])
    monkeypatch.setattr(script, "committed_fingerprints", lambda slug, refs: set())
    monkeypatch.setattr(script, "version_when_added", lambda slug, refs: 1)
    monkeypatch.setattr(script, "released_manifest", lambda: state["baseline"])
    monkeypatch.setattr(script, "store_versions", lambda: {
        "BUILTIN_SKILLS_VERSION": state["version"], "CODE_BUILTIN_SKILLS_VERSION": 1})

    def run(bodies: dict, *, version: int, baseline: dict, manifest: dict | None = None,
            check: bool = False) -> tuple[int, dict]:
        for slug, body in bodies.items():
            (builtins / slug).mkdir(exist_ok=True)
            (builtins / slug / "SKILL.md").write_text(body)
        if manifest is not None:
            shipped.write_text(script.render(manifest))
        state.update(version=version, baseline=baseline)
        monkeypatch.setattr(sys, "argv", ["builtin_skills_shipped.py", *(["--check"] if check else [])])
        code = script.main()
        return code, json.loads(shipped.read_text()) if shipped.exists() else {}

    return run


def _versions(manifest: dict) -> dict:
    return {slug: (entry["introduced"], entry["version"]) for slug, entry in manifest.items()}


def test_a_release_pr_with_two_bumps_of_one_store_passes_against_main(manifest_branch):
    # main after the last release: pdf and docx at 3. staging starts there.
    _, main = manifest_branch({"pdf": "pdf v3", "docx": "docx v3"}, version=3, baseline={})
    # PR A changes pdf and bumps 3 to 4; its check runs against staging (= main).
    assert manifest_branch({"pdf": "pdf v4"}, version=4, baseline=main)[0] == 0
    code, staging_a = manifest_branch({}, version=4, baseline=main, check=True)
    assert code == 0 and _versions(staging_a) == {"pdf": (1, 4), "docx": (1, 3)}
    # PR B changes docx. Without a bump, and then without regenerating, it fails.
    assert manifest_branch({"docx": "docx v5"}, version=4, baseline=staging_a)[0] == 1
    assert manifest_branch({}, version=5, baseline=staging_a, check=True)[0] == 1
    # Bumped 4 to 5 and regenerated, it passes against staging after PR A.
    assert manifest_branch({}, version=5, baseline=staging_a)[0] == 0
    code, staging_b = manifest_branch({}, version=5, baseline=staging_a, check=True)
    assert code == 0 and _versions(staging_b) == {"pdf": (1, 4), "docx": (1, 5)}

    # The release PR (staging into main) is checked against main's manifest,
    # where pdf is still 3. pdf keeps the 4 that staging recorded for it.
    code, released = manifest_branch({}, version=5, baseline=main, check=True)

    assert code == 0
    assert released == staging_b


def test_a_release_pr_with_a_new_builtin_and_a_later_bump_passes_against_main(manifest_branch):
    _, main = manifest_branch({"pdf": "pdf v3", "docx": "docx v3"}, version=3, baseline={})
    # PR A adds a builtin and bumps 3 to 4, so it is introduced in 4.
    assert manifest_branch({"new-skill": "new v4"}, version=4, baseline=main)[0] == 0
    code, staging_a = manifest_branch({}, version=4, baseline=main, check=True)
    assert code == 0 and _versions(staging_a)["new-skill"] == (4, 4)
    # PR B changes docx and bumps 4 to 5.
    assert manifest_branch({"docx": "docx v5"}, version=5, baseline=staging_a)[0] == 0
    code, staging_b = manifest_branch({}, version=5, baseline=staging_a, check=True)
    assert code == 0 and _versions(staging_b)["new-skill"] == (4, 4)

    # Against main, which lacks it, the builtin keeps the 4 it was introduced in.
    code, released = manifest_branch({}, version=5, baseline=main, check=True)

    assert code == 0
    assert released == staging_b


def test_a_main_hotfix_and_a_staging_pr_that_bump_to_the_same_version_are_refused(manifest_branch, capsys):
    # A hotfix on main changes pdf and bumps 3 to 4, while a staging PR changes
    # docx and also bumps 3 to 4. Stores that took the hotfix are at 4, so they
    # would never receive the docx change: the release PR must be refused.
    bodies = {"pdf": "pdf v3", "docx": "docx v3"}
    _, before = manifest_branch(bodies, version=3, baseline={})
    _, main = manifest_branch({"pdf": "pdf hotfix"}, version=4, baseline=before)
    _, staging = manifest_branch({**bodies, "docx": "docx v4"}, version=4, baseline=before, manifest=before)
    assert _versions(main) == {"pdf": (1, 4), "docx": (1, 3)}
    assert _versions(staging) == {"pdf": (1, 3), "docx": (1, 4)}
    # Syncing main into staging brings the hotfix and its manifest entry along.
    synced = {"pdf": main["pdf"], "docx": staging["docx"]}
    capsys.readouterr()

    code, _ = manifest_branch({"pdf": "pdf hotfix"}, version=4, baseline=main, manifest=synced, check=True)

    assert code == 1
    assert "refused: docx changed: bump its store's version above 4 first" in capsys.readouterr().out


@dataclass
class ManifestRepo:
    """The manifest script pointed at a scratch git repository with one builtin, `notes`."""

    root: Path
    script: ModuleType
    monkeypatch: pytest.MonkeyPatch

    def commit_notes(self, body: str, *, version: int) -> None:
        """Commit `notes` with this body and the store at this version, without regenerating."""
        (self.root / "cowork/services/skills.py").write_text(
            f"BUILTIN_SKILLS_VERSION = {version}\nCODE_BUILTIN_SKILLS_VERSION = 1\n")
        (self.root / "cowork/skills_builtin/notes/SKILL.md").write_text(body)
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", f"notes at {version}")

    def regenerate_and_commit(self) -> None:
        assert self.run(check=False) == 0
        git(self.root, "add", "-A")
        git(self.root, "commit", "-q", "-m", "regenerate shipped.json")

    def run(self, *, check: bool) -> int:
        self.monkeypatch.setattr(sys, "argv", ["builtin_skills_shipped.py", *(["--check"] if check else [])])
        return self.script.main()

    def shipped(self) -> list[str]:
        return json.loads((self.root / "cowork/skills_builtin/shipped.json").read_text())["notes"]["shipped"]


@pytest.fixture()
def manifest_repo(tmp_path, monkeypatch) -> ManifestRepo:
    """The script reads this repository's history, as CI does in a full clone.

    The baseline is the tag `before`, as CI's push check compares with the
    commit before the push.
    """
    script = _shipped_script()
    root = repository(tmp_path)
    builtins = root / "cowork/skills_builtin"
    (builtins / "notes").mkdir(parents=True)
    (root / "cowork/services").mkdir(parents=True)
    monkeypatch.setattr(script, "ROOT", root)
    monkeypatch.setattr(script, "REL_DIR", "cowork/skills_builtin")
    monkeypatch.setattr(script, "BUILTIN_SKILLS_DIR", builtins)
    monkeypatch.setattr(script, "BUILTIN_SKILLS_SHIPPED", builtins / "shipped.json")
    monkeypatch.setenv("BUILTIN_SKILLS_BASELINE_REF", "before")
    return ManifestRepo(root=root, script=script, monkeypatch=monkeypatch)


def test_a_version_only_another_branch_holds_does_not_make_the_check_stale(manifest_repo):
    # main ships notes v1 at 3.
    manifest_repo.commit_notes("notes v1", version=3)
    manifest_repo.regenerate_and_commit()
    git(manifest_repo.root, "tag", "before")
    # staging changes notes under a bump that main has not released.
    git(manifest_repo.root, "checkout", "-q", "-b", "staging")
    manifest_repo.commit_notes("notes v2", version=4)
    manifest_repo.regenerate_and_commit()
    git(manifest_repo.root, "update-ref", "refs/remotes/origin/staging", "HEAD")
    git(manifest_repo.root, "checkout", "-q", "-")
    staging_v2 = fingerprint_skill_files({"SKILL.md": b"notes v2"})
    assert staging_v2 not in manifest_repo.shipped()

    # A push to main, whose clone also holds origin/staging, passes.
    assert manifest_repo.run(check=True) == 0

    # Regenerating still records staging's version.
    assert manifest_repo.run(check=False) == 0
    assert staging_v2 in manifest_repo.shipped()


def test_a_builtin_changed_in_the_branchs_own_commits_still_makes_the_check_stale(manifest_repo, capsys):
    manifest_repo.commit_notes("notes v1", version=3)
    manifest_repo.regenerate_and_commit()
    git(manifest_repo.root, "tag", "before")
    capsys.readouterr()

    manifest_repo.commit_notes("notes v2", version=4)
    assert manifest_repo.run(check=True) == 1
    assert "is stale" in capsys.readouterr().out

    # Changed back, the file matches the content again, but this branch's
    # history holds a version its shipped list lacks.
    git(manifest_repo.root, "revert", "--no-edit", "HEAD")
    assert manifest_repo.run(check=True) == 1
    assert "is stale" in capsys.readouterr().out

    assert manifest_repo.run(check=False) == 0
    assert manifest_repo.run(check=True) == 0


def test_every_packaged_builtin_is_a_single_skill_file():
    """The update replaces SKILL.md in one atomic step; a builtin with more
    files would never be updated in place, so adding one needs a new design."""
    for src in sorted(p for p in BUILTIN_SKILLS_DIR.iterdir() if p.is_dir()):
        assert [p.name for p in src.rglob("*")] == ["SKILL.md"], src.name


def test_a_locked_file_on_desktop_does_not_stop_boot(skills_root, monkeypatch):
    """A Windows lock or antivirus scan makes the replace fail with an OSError.
    Boot carries on, the copy stays usable, and a later start retries it."""
    from cowork.db.session import get_open_session
    from cowork.migrations import BUILTIN_SKILLS_SENTINEL, Setting, seed_builtin_skills
    from cowork.services.settings import SettingService

    store = SkillService(LOCAL_SCOPE)
    store._copy_builtin_skills()
    (store.root / SLUG / "SKILL.md").write_text(OLD_BODY)
    old = builtin_fingerprint(store.root / SLUG)
    real = skills_mod.shipped_builtin_fingerprints
    monkeypatch.setattr(skills_mod, "shipped_builtin_fingerprints",
                        lambda slug: real(slug) | {old} if slug == SLUG else real(slug))

    def locked(*_args, **_kwargs):
        raise PermissionError(13, "The process cannot access the file")

    monkeypatch.setattr(os, "replace", locked)
    monkeypatch.setattr(os, "rename", locked)

    session = get_open_session()
    try:
        row = SettingService(session)._fetch_row(BUILTIN_SKILLS_SENTINEL)
        if row is None:
            row = Setting(key=BUILTIN_SKILLS_SENTINEL, value="")
        row.value = str(BUILTIN_SKILLS_VERSION - 1)
        session.add(row)
        session.commit()
        seed_builtin_skills(session)  # must not raise
    finally:
        row = SettingService(session)._fetch_row(BUILTIN_SKILLS_SENTINEL)
        if row is not None:
            session.delete(row)
            session.commit()
        session.close()

    assert (store.root / SLUG / "SKILL.md").read_text() == OLD_BODY
    assert not [p.name for p in (store.root / SLUG).iterdir() if p.name.endswith(".tmp")]


def test_a_deleted_builtin_does_not_come_back_from_a_leftover_copy(skills_root):
    """A folder an earlier update could leave beside the store is never used to
    put back a builtin the person deleted."""
    SkillService(_org()).ensure_builtin_skills()
    leftover = _store() / ".builtin-staging" / f"old-{SLUG}-0123456789ab"
    leftover.mkdir(parents=True)
    (leftover / "SKILL.md").write_text(OLD_BODY)
    shutil.rmtree(_store() / SLUG)
    (_store() / BUILTIN_SKILLS_MARKER).write_text(f"{BUILTIN_SKILLS_VERSION - 1}\n")

    SkillService(_org()).ensure_builtin_skills()

    assert not (_store() / SLUG).exists()


def test_a_skill_file_planted_as_a_link_is_not_written_through(skills_root, monkeypatch, tmp_path):
    copy = _seed_at_previous_version_with(OLD_BODY, shipped=False, monkeypatch=monkeypatch)
    outside = tmp_path / "outside.md"
    outside.write_text(OLD_BODY)
    (copy / "SKILL.md").unlink()
    (copy / "SKILL.md").symlink_to(outside)
    # Even if what the link points at is a shipped version.
    shipped = skills_mod.fingerprint_skill_files({"SKILL.md": OLD_BODY.encode()})
    monkeypatch.setattr(skills_mod, "shipped_builtin_fingerprints", lambda slug: frozenset({shipped}))

    SkillService(_org()).ensure_builtin_skills()

    assert outside.read_text() == OLD_BODY
    assert os.path.islink(copy / "SKILL.md")


@pytest.mark.parametrize("leftover", [
    pytest.param(".SKILL.md.0123abcd.tmp", id="a-skill-write"),
    pytest.param(f"{paths._staged_copy_prefix('SKILL.md')}{'0' * 16}.tmp", id="an-update-staged-copy"),
])
def test_a_temp_file_left_by_an_interrupted_write_does_not_block_the_update(skills_root, monkeypatch, leftover):
    copy = _seed_at_previous_version_with(OLD_BODY, shipped=True, monkeypatch=monkeypatch)
    (copy / leftover).write_text("half")

    SkillService(_org()).ensure_builtin_skills()

    assert (copy / "SKILL.md").read_bytes() == (BUILTIN_SKILLS_DIR / SLUG / "SKILL.md").read_bytes()


def test_a_dot_file_a_folder_visit_leaves_does_not_block_the_update(skills_root, monkeypatch):
    """Finder writes ``.DS_Store`` on a plain visit to the folder, which edits nothing."""
    copy = _seed_at_previous_version_with(OLD_BODY, shipped=True, monkeypatch=monkeypatch)
    (copy / ".DS_Store").write_bytes(b"\x00\x00\x00\x01Bud1")

    SkillService(_org()).ensure_builtin_skills()

    assert (copy / "SKILL.md").read_bytes() == (BUILTIN_SKILLS_DIR / SLUG / "SKILL.md").read_bytes()
    assert (copy / ".DS_Store").read_bytes() == b"\x00\x00\x00\x01Bud1"


@pytest.mark.parametrize("beside", [{"notes.md": "Mine."}, {".hidden": None}])
def test_a_copy_holding_a_file_or_folder_of_its_own_is_left_as_it_is(skills_root, monkeypatch, beside):
    copy = _seed_at_previous_version_with(OLD_BODY, shipped=True, monkeypatch=monkeypatch)
    for name, text in beside.items():
        if text is None:
            (copy / name).mkdir()
        else:
            (copy / name).write_text(text)

    SkillService(_org()).ensure_builtin_skills()

    assert (copy / "SKILL.md").read_text() == OLD_BODY


def test_a_chat_built_in_the_store_rewrote_with_a_switch_keeps_the_switch_and_its_text(skills_root, monkeypatch):
    """The store's bookkeeping makes the copy no shipped version's bytes. The manifest keeps the skill of each
    shipped version only for a Factory built-in (``shipped_skill_fingerprints``), so a chat built-in's copy stays as
    it is, and a replace never turns the skill back on."""
    from anton.core.tools.skill_format import dump_skill, parse_skill_text

    switched = parse_skill_text(OLD_BODY, SLUG)
    switched.metadata = {"enabled": "false", "updated_at": "2026-12-01T00:00:00+00:00"}
    copy = _seed_at_previous_version_with(dump_skill(switched), shipped=False, monkeypatch=monkeypatch)
    real = skills_mod.shipped_builtin_fingerprints
    old = fingerprint_skill_files({"SKILL.md": OLD_BODY.encode()})
    monkeypatch.setattr(
        skills_mod, "shipped_builtin_fingerprints", lambda slug: real(slug) | {old} if slug == SLUG else real(slug),
    )

    SkillService(_org()).ensure_builtin_skills()

    assert (copy / "SKILL.md").read_text() == dump_skill(switched)


FACTORY_SLUG = "kickoff-ticket"


@pytest.mark.parametrize("listed", [True, False])
def test_a_factory_built_in_the_store_rewrote_with_a_switch_is_updated_and_keeps_the_switch(
    skills_root, monkeypatch, listed,
):
    """A switch or a Projects pick rewrites the whole SKILL.md with the store's bookkeeping and edits nothing the
    skill says. The copy still counts as the older version it was seeded from, so a newer version's update lands,
    and the update keeps the switch, the Projects pick and the dates. A text no shipped version holds stays."""
    from anton.core.tools.skill_format import dump_skill, parse_skill_text

    packaged = (BUILTIN_SKILLS_DIR / FACTORY_SLUG / "SKILL.md").read_bytes()
    older = packaged.decode("utf-8") + "\nAn earlier shipped step.\n"
    bookkeeping = {"enabled": "false", "projects": "alpha", "updated_at": "2026-12-01T00:00:00+00:00"}
    switched = parse_skill_text(older, FACTORY_SLUG)
    switched.metadata = {**switched.metadata, **bookkeeping}
    SkillService(_org()).ensure_builtin_skills()
    copy = _store() / FACTORY_SLUG
    (copy / "SKILL.md").write_text(dump_skill(switched), encoding="utf-8", newline="\n")
    (_store() / BUILTIN_SKILLS_MARKER).write_text(f"{BUILTIN_SKILLS_VERSION - 1}\n")
    real = skills_mod.shipped_builtin_fingerprints
    older_bytes = fingerprint_skill_files({"SKILL.md": older.encode()})
    monkeypatch.setattr(
        skills_mod, "shipped_builtin_fingerprints",
        lambda slug: real(slug) | {older_bytes} if slug == FACTORY_SLUG else real(slug),
    )
    skills = skills_mod.shipped_skill_fingerprints(slug=FACTORY_SLUG)
    older_skill = skills_mod.shipped_skill_fingerprint(slug=FACTORY_SLUG, document=older.encode())
    monkeypatch.setattr(
        skills_mod, "shipped_skill_fingerprints", lambda *, slug: skills | ({older_skill} if listed else set()),
    )

    SkillService(_org()).ensure_builtin_skills()

    if not listed:
        assert (copy / "SKILL.md").read_text(encoding="utf-8") == dump_skill(switched)
        return
    updated = parse_skill_text((copy / "SKILL.md").read_text(encoding="utf-8"), FACTORY_SLUG)
    shipped = parse_skill_text(packaged.decode("utf-8"), FACTORY_SLUG)
    assert updated.instructions == shipped.instructions
    assert updated.metadata == {**shipped.metadata, **bookkeeping}
    assert SkillService(_org()).is_shipped_copy(slug=FACTORY_SLUG)
    # The next start finds the update in place and writes nothing.
    written = (copy / "SKILL.md").read_bytes()
    (_store() / BUILTIN_SKILLS_MARKER).write_text(f"{BUILTIN_SKILLS_VERSION - 1}\n")
    SkillService(_org()).ensure_builtin_skills()
    assert (copy / "SKILL.md").read_bytes() == written


def test_every_factory_built_in_lists_its_current_skill_among_the_shipped_ones():
    """Run scripts/builtin_skills_shipped.py after changing a Factory built-in, or a copy a switch rewrote can never
    count as the built-in again."""
    shipped = json.loads(BUILTIN_SKILLS_SHIPPED.read_text())
    for slug in sorted(skills_mod.FACTORY_SKILL_SLUGS):
        current = skills_mod.shipped_skill_fingerprint(
            slug=slug, document=(BUILTIN_SKILLS_DIR / slug / "SKILL.md").read_bytes(),
        )
        assert current in shipped[slug][skills_mod.SHIPPED_SKILLS_KEY], f"{slug}'s current skill is not listed"
