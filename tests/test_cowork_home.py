"""COWORK_HOME data-root isolation.

Every cowork path must derive from a single root so preview/stable desktop
builds can be fully isolated from a user's production ~/.cowork (ENG-324) by
setting one env var. These tests pin that contract.
"""
import ast
import logging
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path, PureWindowsPath

import pytest

from cowork.common import paths
from cowork.common.paths import (
    cowork_data_by_prefix,
    cowork_data_locations,
    cowork_home,
    pod_local_only,
    shared_cowork_home,
)
from cowork.common.settings.app_settings import (
    AppSettings,
    CodingSettings,
    OAuthSettings,
    StreamSettings,
    _env_file_chain,
    get_app_settings,
)
from cowork.db.scoped import LOCAL_SCOPE
from cowork.harnesses.anton_harness.settings import AntonHarnessSettings

_TESTS_DIR = Path(__file__).resolve().parent


def test_cowork_home_defaults_to_dot_cowork_for_installed_build(monkeypatch):
    # An installed wheel legitimately leaves COWORK_HOME unset (the desktop prod
    # build does this) and gets ~/.cowork.
    monkeypatch.delenv("COWORK_HOME", raising=False)
    monkeypatch.setattr(paths, "_running_from_source", lambda: False)
    assert cowork_home() == Path.home() / ".cowork"


def test_cowork_home_source_checkout_defaults_to_dev_home(monkeypatch, caplog):
    # A source run with COWORK_HOME unset bypassed the desktop app; it must use
    # ~/.cowork-dev rather than migrate the production ~/.cowork, and say so.
    monkeypatch.delenv("COWORK_HOME", raising=False)
    monkeypatch.setattr(paths, "_running_from_source", lambda: True)
    paths._dev_home_fallback.cache_clear()
    with caplog.at_level(logging.WARNING, logger=paths.logger.name):
        assert cowork_home() == Path.home() / ".cowork-dev"
    assert any(".cowork-dev" in r.getMessage() for r in caplog.records)
    paths._dev_home_fallback.cache_clear()


def _fake_repo(root, *, name="cowork-server", git="dir"):
    root.mkdir()
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "{name}"\n', encoding="utf-8"
    )
    if git == "dir":
        (root / ".git").mkdir()
    elif git == "file":
        (root / ".git").write_text("gitdir: /elsewhere\n", encoding="utf-8")
    return root


def test_source_checkout_is_a_git_tree_of_cowork_server(tmp_path):
    assert paths._is_source_checkout(_fake_repo(tmp_path / "clone")) is True
    assert (
        paths._is_source_checkout(_fake_repo(tmp_path / "worktree", git="file")) is True
    )


def test_docker_image_copy_without_git_is_not_a_source_checkout(tmp_path):
    # The hosted image runs from /app, a copy of the repo with .git deleted. It
    # relies on ~/.cowork, so it must not count as a source checkout.
    assert paths._is_source_checkout(_fake_repo(tmp_path / "app", git=None)) is False


def test_other_projects_are_not_a_source_checkout(tmp_path):
    assert (
        paths._is_source_checkout(_fake_repo(tmp_path / "other", name="anton")) is False
    )
    assert paths._is_source_checkout(tmp_path / "missing") is False


def test_cowork_home_honors_env_var(monkeypatch, tmp_path):
    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "cowork-preview"))
    assert cowork_home() == tmp_path / "cowork-preview"


def test_cowork_home_expands_user(monkeypatch):
    monkeypatch.setenv("COWORK_HOME", "~/.cowork-preview")
    assert cowork_home() == Path.home() / ".cowork-preview"


def test_shared_cowork_home_is_none_unless_desktop_main_names_it(monkeypatch, tmp_path):
    """Only a second account's sidecar gets COWORK_SHARED_HOME, never one whose
    COWORK_HOME merely sits in a folder named ``accounts``."""
    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "accounts" / "a1"))
    monkeypatch.delenv("COWORK_SHARED_HOME", raising=False)
    assert shared_cowork_home() is None
    monkeypatch.setenv("COWORK_SHARED_HOME", "")
    assert shared_cowork_home() is None


def test_shared_cowork_home_honors_env_var(monkeypatch, tmp_path):
    monkeypatch.setenv("COWORK_SHARED_HOME", str(tmp_path / "cowork-preview"))
    assert shared_cowork_home() == tmp_path / "cowork-preview"
    monkeypatch.setenv("COWORK_SHARED_HOME", "~/.cowork-preview")
    assert shared_cowork_home() == Path.home() / ".cowork-preview"


def _person_s_home(monkeypatch, user: Path) -> None:
    """``user`` as the person's home folder on every platform."""
    user.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("HOME", str(user))
    monkeypatch.setenv("USERPROFILE", str(user))
    monkeypatch.setenv("APPDATA", str(user / "AppData" / "Roaming"))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)


@pytest.mark.parametrize(("platform", "app_data"), [
    ("darwin", Path("Library", "Application Support")),
    ("win32", Path("AppData", "Roaming")),
    ("linux", Path(".config")),
])
def test_cowork_s_data_locations_name_each_build_s_data_exactly(monkeypatch, tmp_path, platform, app_data):
    """Each build's home, the installers' provision folders, ``~/.anton`` and
    each build's Electron profile in the platform's app-data folder, present
    or not. Only macOS's list holds the pkg's system provision folder. A
    person's ``~/.cowork-notes`` and another app's profile named like
    Cowork's are only found by prefix, which a read denial adds."""
    user = tmp_path / "user"
    _person_s_home(monkeypatch, user)
    (user / ".cowork-notes").mkdir()
    (user / app_data / "MindsHub Cowork Notes").mkdir(parents=True)

    locations = cowork_data_locations(platform=platform)

    assert locations == [
        user / ".cowork", user / ".cowork-dev", user / ".cowork-preview", user / ".cowork-stable",
        user / ".cowork-provision", user / ".anton",
        *(user / app_data / name for name in (
            "anton", "cowork", "MindsHub Cowork", "MindsHub Cowork (Dev)",
            "MindsHub Cowork (Preview)", "MindsHub Cowork (Staging)",
        )),
        *([Path("/Library/Application Support/MindsHub Cowork/.provision")] if platform == "darwin" else []),
    ]
    assert not any(location.exists() for location in locations if location != paths.SYSTEM_PROVISION)
    assert cowork_data_by_prefix(platform=platform) == [
        user / ".cowork-notes", user / app_data / "MindsHub Cowork Notes",
    ]


def test_every_reader_of_cowork_s_data_takes_the_one_list(monkeypatch, tmp_path):
    """Code mode's private roots, the desktop sandbox's denied roots on each
    platform and the roots a chat's working folder and a project's own
    Library folder may not overlap all hold every location of
    ``cowork_data_locations``, so a name added there reaches each of them."""
    from cowork import desktop_sandbox
    from cowork.coding.private_state import private_roots
    from cowork.common.private_stores import app_data_roots

    user = tmp_path / "user"
    _person_s_home(monkeypatch, user)
    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "home"))
    get_app_settings.cache_clear()
    monkeypatch.setattr(paths, "SYSTEM_PROVISION", tmp_path / "root" / "Library" / "MindsHub Cowork" / ".provision")
    here = cowork_data_locations(platform=sys.platform)
    try:
        assert set(here) <= set(app_data_roots())
        assert {Path(os.path.realpath(location)) for location in here} <= set(private_roots())
        home = tmp_path / "home"
        assert set(cowork_data_locations(platform="darwin")) <= set(desktop_sandbox._denied_roots(home))
        assert set(cowork_data_locations(platform="win32")) <= set(desktop_sandbox._windows_denied_roots(home))
    finally:
        get_app_settings.cache_clear()


def test_the_windows_lists_hold_only_absolute_windows_paths(monkeypatch, tmp_path):
    """anton's AppContainer sandbox refuses a denied root that is not absolute,
    and a Windows path is absolute only with a drive. The macOS pkg's system
    provision folder, /Library/Application Support/MindsHub Cowork/.provision,
    has none there, so no Windows list holds it. The person's home and the
    roaming AppData are Windows paths here on every platform the test runs on;
    off Windows they are relative names, so the test runs in ``tmp_path``,
    where no folder by those names exists."""
    from cowork import desktop_sandbox

    home = "C:\\Users\\person"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)
    monkeypatch.setenv("APPDATA", home + "\\AppData\\Roaming")
    monkeypatch.delenv("COWORK_SHARED_HOME", raising=False)

    for roots in (
        cowork_data_locations(platform="win32"),
        desktop_sandbox._windows_denied_roots(Path(home + "\\.cowork")),
    ):
        assert [str(root) for root in roots if not PureWindowsPath(str(root)).is_absolute()] == []
        assert paths.SYSTEM_PROVISION not in roots


def test_isolated_build_does_not_inherit_legacy_anton_env(monkeypatch, tmp_path):
    # An isolated build (COWORK_HOME set) must NOT read ~/.anton/.env — a path
    # var there (DATABASE_URI, …) would resolve every build onto the same DB
    # and defeat the isolation. Only <COWORK_HOME>/.env and local .env apply.
    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "cowork-preview"))
    legacy = str(Path.home() / ".anton" / ".env")
    assert legacy not in _env_file_chain()


def test_implicit_dev_home_ignores_legacy_database_uri(tmp_path):
    # Settings freezes its dotenv search path at import. Start with a fresh
    # home and simulate a checkout even when CI has stripped .git.
    legacy = tmp_path / ".anton" / ".env"
    legacy.parent.mkdir()
    legacy.write_text(f"DATABASE_URI=sqlite:///{tmp_path / '.cowork' / 'cowork.db'}\n", encoding="utf-8")
    env = dict(os.environ, HOME=str(tmp_path), USERPROFILE=str(tmp_path), COWORK_TENANCY_MODE="local")
    for key in ("COWORK_HOME", "DATABASE_URI", "DATABASE"):
        env.pop(key, None)
    probe = """
from cowork.common import paths
paths._running_from_source = lambda: True
from cowork.common.settings.app_settings import AppSettings
print(AppSettings().database.uri)
"""
    result = subprocess.run(
        [sys.executable, "-c", probe], cwd=tmp_path, env=env,
        capture_output=True, text=True, check=True, timeout=30,
    )
    assert result.stdout.strip() == f"sqlite:///{tmp_path / '.cowork-dev' / 'cowork.db'}"


def test_prod_build_still_reads_legacy_anton_env(monkeypatch):
    # The default (prod) home keeps the legacy fallback for un-migrated
    # installs, ordered BEFORE <COWORK_HOME>/.env so the migrated file wins.
    # Simulate an installed build: a source checkout would get ~/.cowork-dev.
    monkeypatch.delenv("COWORK_HOME", raising=False)
    monkeypatch.setattr(paths, "_running_from_source", lambda: False)
    chain = _env_file_chain()
    legacy = str(Path.home() / ".anton" / ".env")
    assert legacy in chain
    assert chain.index(legacy) < chain.index(str(cowork_home() / ".env"))


# Per-resource env vars that, when set, intentionally win over the
# COWORK_HOME-derived default. The test harness (conftest) injects some of
# these, so clear them all to observe the pure derivation.
_PER_RESOURCE_OVERRIDES = [
    "COWORK_LIBRARY_DIR",
    "DATABASE_URI",
    "MASTER_KEY_PATH",
    "STATE_PATH",
    "COWORK_PROJECTS_DIR",
    "PROJECTS_ROOT_DIR",
    "COWORK_FILES_DIR",
    "FILES_ROOT_DIR",
    "COWORK_SKILLS_DIR",
    "SKILLS_ROOT_DIR",
    "COWORK_VAULT_DIR",
    "CONNECTOR_VAULT_DIR",
    "COWORK_STREAMS_DIR",
    "COWORK_MEMORY_DIR",
    "MEMORY_ROOT_DIR",
    "COWORK_CODING_DIR",
    "ANTON_SKILLS_ROOT_DIR",
]


def test_all_settings_paths_derive_from_cowork_home(monkeypatch, tmp_path):
    home = tmp_path / "cowork-preview"
    monkeypatch.setenv("COWORK_HOME", str(home))
    for var in _PER_RESOURCE_OVERRIDES:
        monkeypatch.delenv(var, raising=False)
    get_app_settings.cache_clear()

    s = AppSettings(_env_file=None)
    assert s.database.uri == f"sqlite:///{home / 'cowork.db'}"
    assert Path(s.project.root_dir) == home / "projects"
    assert Path(s.file.root_dir) == home / "files"
    assert s.library_dir is None  # The Library uses the active database's sibling directory.
    assert Path(s.skill.root_dir) == home / "skills"
    assert Path(s.connector.vault_dir) == home / "data-vault"
    assert Path(s.memory.root_dir) == home / "memory"
    assert Path(s.coding.root_dir) == home / "coding"
    assert Path(s.master_key_path) == home / ".master_key"
    assert Path(StreamSettings(_env_file=None).dir) == home / "streams"
    assert Path(OAuthSettings(_env_file=None).state_path) == home / "oauth_state.json"
    assert Path(AntonHarnessSettings(_env_file=None).skills_root_dir) == home / "anton" / "skills"

    get_app_settings.cache_clear()


def test_explicit_database_uri_still_overrides_cowork_home(monkeypatch, tmp_path):
    # Per-resource env vars keep their precedence over the derived default.
    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("DATABASE_URI", "sqlite:////tmp/explicit.db")
    get_app_settings.cache_clear()

    library = tmp_path / "another-org" / "library"
    monkeypatch.setenv("COWORK_LIBRARY_DIR", str(library))
    assert AppSettings(_env_file=None).library_dir == library
    assert AppSettings(_env_file=None).database.uri == "sqlite:////tmp/explicit.db"

    get_app_settings.cache_clear()


def test_coding_root_derives_from_cowork_home(monkeypatch, tmp_path):
    home = tmp_path / "home"
    monkeypatch.setenv("COWORK_HOME", str(home))
    monkeypatch.delenv("COWORK_CODING_DIR", raising=False)
    get_app_settings.cache_clear()

    assert Path(CodingSettings(_env_file=None).root_dir) == home / "coding"

    get_app_settings.cache_clear()


def test_explicit_coding_dir_still_overrides_cowork_home(monkeypatch, tmp_path):
    # The desktop app points this at a per-organization subtree so one
    # organization's code tasks, workspaces and code projects stay its own.
    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("COWORK_CODING_DIR", "/explicit/coding")
    get_app_settings.cache_clear()

    assert CodingSettings(_env_file=None).root_dir == "/explicit/coding"

    get_app_settings.cache_clear()


def test_coding_service_honors_the_coding_dir_override(monkeypatch, tmp_path):
    """The behavioural half: the service must READ the setting, not recompute
    the path. Without that, the desktop's per-organization override is ignored
    and one organization's code tasks stay visible in the next."""
    from cowork.coding.service import get_coding_service

    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("COWORK_CODING_DIR", str(tmp_path / "orgs" / "org-b" / "coding"))
    get_app_settings.cache_clear()
    get_coding_service.cache_clear()
    try:
        assert get_coding_service().root == tmp_path / "orgs" / "org-b" / "coding"
    finally:
        get_coding_service.cache_clear()
        get_app_settings.cache_clear()


def test_explicit_state_path_still_overrides_cowork_home(monkeypatch, tmp_path):
    # OAuthSettings.state_path has no validation_alias, so pydantic-settings
    # falls back to the bare uppercased field name: STATE_PATH, not a
    # COWORK_-prefixed name (same pattern as MASTER_KEY_PATH). The cowork-server
    # Helm values file relies on this exact name to keep OAuth state off the
    # shared EFS tree; this pins it so a future validation_alias addition
    # can't silently change the env var cloud config depends on.
    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("STATE_PATH", "/home/app/oauth_state.json")

    assert OAuthSettings(_env_file=None).state_path == "/home/app/oauth_state.json"


# pod_local_only, the mechanism that keeps scratch/deployment-local state
# (connector-probe credential files, publish's state.json, the anton
# harness's temp data-vault dir) off the shared COWORK_HOME tree in org mode,
# since none of the three carry an org_id segment for scoped_storage_root to
# key on.
def test_pod_local_only_is_a_noop_in_local_mode(monkeypatch, tmp_path):
    monkeypatch.delenv("COWORK_TENANCY_MODE", raising=False)
    get_app_settings.cache_clear()

    local_path = tmp_path / "cowork" / "tmp"
    assert pod_local_only(local_path, "tmp") == local_path

    get_app_settings.cache_clear()


def test_pod_local_only_relocates_off_cowork_home_in_org_mode(monkeypatch, tmp_path):
    home = tmp_path / "cowork-shared"
    monkeypatch.setenv("COWORK_HOME", str(home))
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    monkeypatch.delenv("COWORK_POD_SCRATCH_DIR", raising=False)
    get_app_settings.cache_clear()

    resolved = pod_local_only(home / "tmp", "tmp")

    assert home not in resolved.parents
    assert resolved != home / "tmp"

    get_app_settings.cache_clear()


def test_pod_local_only_org_mode_defaults_under_system_temp_dir(monkeypatch, tmp_path):
    import tempfile

    home = tmp_path / "cowork-shared"
    monkeypatch.setenv("COWORK_HOME", str(home))
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    monkeypatch.delenv("COWORK_POD_SCRATCH_DIR", raising=False)
    get_app_settings.cache_clear()

    resolved = pod_local_only(home / "tmp", "tmp")

    assert resolved == Path(tempfile.gettempdir()) / "cowork" / "tmp"

    get_app_settings.cache_clear()


def test_pod_local_only_honors_explicit_scratch_dir_override(monkeypatch, tmp_path):
    home = tmp_path / "cowork-shared"
    scratch = tmp_path / "pod-scratch"
    monkeypatch.setenv("COWORK_HOME", str(home))
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    monkeypatch.setenv("COWORK_POD_SCRATCH_DIR", str(scratch))
    get_app_settings.cache_clear()

    assert pod_local_only(home / "tmp", "tmp") == scratch / "tmp"

    get_app_settings.cache_clear()


def test_the_suites_org_mode_scratch_stores_belong_to_this_test_process(org_deployment):
    """Each pytest-xdist worker is its own process. Org mode's pod-local stores
    in one dir shared between processes let one worker's publish state.json
    rename remove another's. Another process that loads this conftest gets a
    different dir, outside COWORK_HOME."""
    another_process = subprocess.run(
        [sys.executable, "-c", "import os, conftest; print(os.environ['COWORK_POD_SCRATCH_DIR'])"],
        env={**os.environ, "PYTHONPATH": f"{_TESTS_DIR}{os.pathsep}{_TESTS_DIR.parent}"},
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
    )
    home = Path(os.environ["COWORK_HOME"])
    resolved = pod_local_only(home / "publish", "publish")

    assert resolved.parent == Path(os.environ["COWORK_POD_SCRATCH_DIR"])
    assert Path(another_process.stdout.strip()) != resolved.parent
    assert home not in resolved.parents


def test_bearer_auth_token_env_derives_from_cowork_home(monkeypatch, tmp_path):
    # With COWORK_REQUIRE_AUTH=true the effective token is mirrored to
    # <cowork_home()>/.env so the desktop app can read it. A hardcoded
    # ~/.cowork/.env would leave an isolated build (COWORK_HOME set) writing
    # token state into another install's data home (ENG-868).
    from cowork.server import create_app

    home = tmp_path / "cowork-preview"
    # Redirect the OS home too, so a regression writes into tmp_path instead
    # of the developer's real ~/.cowork/.env.
    fake_os_home = tmp_path / "os-home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_os_home))
    monkeypatch.setenv("COWORK_HOME", str(home))
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", "tok-eng-868")
    get_app_settings.cache_clear()
    try:
        create_app()
        env_file = home / ".env"
        assert env_file.exists(), "auth token state must live under cowork_home()"
        assert "COWORK_AUTH_TOKEN=tok-eng-868" in env_file.read_text(encoding="utf-8")
    finally:
        get_app_settings.cache_clear()


# The test above covers every path resolved through a settings FIELD. It cannot
# cover the ones computed at import: the dotenv chain baked into
# `Settings.model_config`, the module-level `_ENV_PATH`s, and the memory
# migration's source list. Those are exactly the paths a per-account desktop
# session must not share, so they get a subprocess where COWORK_HOME is set
# before anything is imported.
_IMPORT_TIME_PATHS = r"""
import json, os
from pathlib import Path, PureWindowsPath

from cowork.common.settings import app_settings
from cowork.common.settings.app_settings import Settings
import cowork.migrations as migrations
import cowork.api.v1.endpoints.settings as settings_api
import cowork.harnesses.memory.migration as memory_migration
import cowork.services.publish as publish
from cowork.coding.service import get_coding_service
from cowork.common.paths import cowork_home
from cowork.db.scoped import LOCAL_SCOPE

paths = {
    # model_config, not _env_file_chain(): this is the value pydantic-settings
    # reads, so appending a shared path straight to model_config cannot slip
    # past this probe. On the desktop the files it reads checked count too.
    "dotenv_chain": [
        str(p) for p in (Settings.model_config.get("env_file") or ()) if os.path.isabs(str(p))
    ] + [str(p) for p in app_settings._SETTINGS_FILES_READ_CHECKED],
    "migrations_env": [str(migrations._ENV_PATH)],
    "settings_endpoint_env": [str(settings_api._ENV_PATH)],
    "memory_sources": [str(p) for p, _ in memory_migration._MIGRATION_SOURCES],
    "publish_state": [str(publish._state_path(scope=LOCAL_SCOPE))],
    "coding_root": [str(get_coding_service().root)],
    "home": [str(cowork_home())],
}
print("PATHS" + json.dumps(paths))
"""


def _import_time_paths(home: Path) -> dict[str, list[str]]:
    import json
    import subprocess
    import sys

    env = dict(os.environ)
    # The parent environment comes along for PATH and the interpreter, so the
    # overrides that would redirect a probed path have to go, exactly as
    # test_all_settings_paths_derive_from_cowork_home clears them. Without this
    # the test fails on a machine that legitimately sets one of them, while
    # production behaviour is correct.
    for var in (*_PER_RESOURCE_OVERRIDES, "ANTON_COWORK_STATE_DIR"):
        env.pop(var, None)
    env["COWORK_HOME"] = str(home)
    env["COWORK_TENANCY_MODE"] = "local"
    result = subprocess.run(
        [sys.executable, "-c", _IMPORT_TIME_PATHS],
        capture_output=True,
        text=True,
        env=env,
        cwd=Path(__file__).resolve().parent.parent,
    )
    line = next((ln for ln in result.stdout.splitlines() if ln.startswith("PATHS")), None)
    assert line, f"probe failed\nstdout:{result.stdout[-2000:]}\nstderr:{result.stderr[-2000:]}"
    return json.loads(line[len("PATHS"):])


def test_import_time_paths_follow_cowork_home(tmp_path):
    """Nothing a desktop session reads may sit outside its own COWORK_HOME.

    This is the invariant per-account isolation rests on: pointing one variable
    at an account's root has to take the whole world with it, including the
    dotenv chain, or an account reads another's provider secrets.
    """
    home = tmp_path / "account-root"
    home.mkdir()
    paths = _import_time_paths(home)

    # Resolved components, not a string prefix: `<home>-shared/state.json` and
    # `<home>/../shared/state.json` both START WITH str(home) while sitting
    # outside it, so a regression onto either would have passed.
    resolved_home = home.resolve()
    outside = {
        name: [p for p in group if not Path(p).resolve().is_relative_to(resolved_home)]
        for name, group in paths.items()
    }
    outside = {name: group for name, group in outside.items() if group}
    assert not outside, (
        "path(s) resolved outside COWORK_HOME, so two accounts would share them: "
        f"{outside}"
    )


def test_import_time_paths_move_with_cowork_home(tmp_path):
    """The control: the same probe against a different root must follow it, so a
    passing run above cannot just mean the probe found nothing."""
    first = tmp_path / "root-a"
    second = tmp_path / "root-b"
    first.mkdir()
    second.mkdir()

    a = _import_time_paths(first)
    b = _import_time_paths(second)

    assert a["dotenv_chain"] != b["dotenv_chain"]
    assert a["migrations_env"] != b["migrations_env"]
    assert a["memory_sources"] != b["memory_sources"]
    assert a["coding_root"] != b["coding_root"]


# The desktop app gives each organization its own stores by overriding the
# paths below, one per cowork_home()-derived store. A store added here without
# an override there is shared across organizations silently, which is the whole
# failure the overrides exist to prevent — so this fails until someone decides
# which side a new one belongs on.
#
# Mirrors `orgStoreEnv` in cowork's src/main/account-data.ts.
_PER_ORGANIZATION_OVERRIDES = {
    "COWORK_LIBRARY_DIR",
    "DATABASE_URI",
    "COWORK_PROJECTS_DIR",
    "COWORK_FILES_DIR",
    "COWORK_SKILLS_DIR",
    "COWORK_VAULT_DIR",
    "COWORK_MEMORY_DIR",
    "COWORK_STREAMS_DIR",
    "COWORK_CODING_DIR",
    "ANTON_SKILLS_ROOT_DIR",
    "ANTON_COWORK_STATE_DIR",
    "COWORK_SITE_LESSONS_DIR",
}


def _expression_identity(expression: ast.expr) -> str:
    return ast.dump(expression, include_attributes=False)


def _callsite(path: str, owner: str, expression: str) -> str:
    parsed = ast.parse(expression, mode="eval")
    return f"{path}:{owner}[{_expression_identity(parsed.body)}]"


_APP_SETTINGS_PATH = "cowork/common/settings/app_settings.py"

# Deliberately NOT per organization, each with the reason it stays shared.
_ACCOUNT_LEVEL_COWORK_HOME_CALLS = Counter(
    _callsite(*spec)
    for spec in (
        # The account owns the socket. Its receiver checks capabilities against the active organization store.
        ("cowork/factory/hook_listener.py", "start_hook_listener.home", "cowork_home()"),
        # The launch puts back the account's cowork-mcp, the one the hook listener installs and each mcp.json names.
        ("cowork/factory/launches.py", "reinstall_mcp_shim_if_missing.home", "cowork_home()"),
        # Desktop keeps the hosted Claude config under the account home, keyed by the active Project's ID.
        ("cowork/factory/permission_setting.py", "claude_mindshub_skips_asks", "cowork_home()"),
        # Each engine's token sits beside the account's socket; the registry binds it to its issuing store.
        ("cowork/factory/engine_mcp.py", "_mcp_file.home", "cowork_home()"),
        # Agents' worktrees check out the account's own repositories, each under its session's unique ID.
        # The row that names a folder lives in the active organization store, so no other store reaches it.
        ("cowork/factory/worktree_roots.py", "legacy_root", "cowork_home() / 'factory' / 'worktrees'"),
        # Open the managed legacy folders beneath the account's resolved home.
        ("cowork/factory/worktree_roots.py", "managed_directory.base", "cowork_home().resolve(strict=True)"),
        # Existing rows use this same account root when verifying a worktree's location.
        (
            "cowork/factory/worktrees.py",
            "_workspaces_root",
            "cowork_home().resolve() / 'factory' / 'worktrees' / 'workspaces'",
        ),
        # The account root, from which a start lists the account's stores: the root's own store and each
        # folder in its orgs folder, as desktop main lists them, so a Delete all's marker reaches a store that
        # is never served again. Each marker applies on that store's own database and Code root.
        ("cowork/factory/records_delete.py", "_apply_account_markers.root", "cowork_home()"),
        # The desktop's shared home and this sidecar's account root, from which an overlap check lists every
        # store on the desktop. COWORK_HOME stays at the account root for every organization's store
        # (orgStoreEnv), so neither changes with the store this sidecar serves.
        ("cowork/factory/other_stores.py", "_home", "shared_cowork_home() or cowork_home()"),
        ("cowork/factory/other_stores.py", "_other_databases.roots", "cowork_home()"),
        # What the app itself last wrote, by the full path of each artifact's folder, so no organization's store reads
        # another's. It sits outside the projects an agent's code writes in.
        ("cowork/services/app_written.py", "_folder", "cowork_home() / 'app-written'"),
        # The voice loop's round log sits beside the desktop's cowork-server.log: the install's, not an organization's.
        ("cowork/services/voice_computer.py", "round_log_path", "cowork_home() / 'logs' / ROUND_LOG"),
        # The dotenv and provider config must survive organization switches.
        ("cowork/server.py", "create_app.env_path", "cowork_home() / '.env'"),
        ("cowork/migrations.py", "_ENV_PATH", "cowork_home() / '.env'"),
        ("cowork/api/v1/endpoints/settings.py", "_ENV_PATH", "cowork_home() / '.env'"),
        (_APP_SETTINGS_PATH, "_env_file_chain.files", "str(cowork_home() / '.env')"),
        (_APP_SETTINGS_PATH, "OAuthSettings.state_path", "str(cowork_home() / 'oauth_state.json')"),
        (_APP_SETTINGS_PATH, "StorageSettings.shared_root", "str(cowork_home())"),
        (_APP_SETTINGS_PATH, "AppSettings.master_key_path", "str(cowork_home() / '.master_key')"),
        # Per-turn scratch holds nothing that outlives a turn.
        (
            "cowork/harnesses/anton_harness/harness.py",
            "_vault_scratch_dir",
            "pod_local_only(cowork_home() / 'tmp', 'tmp')",
        ),
        # A refusal root, not a store: no working folder and no project's own
        # Library folder may overlap any of Cowork's data, whichever
        # organization's stores sit under it.
        ("cowork/common/private_stores.py", "app_data_roots", "cowork_home()"),
        # Not stores either: the desktop's start gate judges the whole home,
        # whichever organization's stores sit under it, and its scratch
        # folder, before anything reads them, and again where a .env file the
        # start loads moved them.
        (_APP_SETTINGS_PATH, "_start_gate", "cowork_home()"),
        (_APP_SETTINGS_PATH, "_data_folders_read_afresh.home", "cowork_home()"),
        # Also not a store: a project outside the whole home, whichever
        # organization's stores sit under it, gets its skills/ checked, since
        # the desktop's one-time pass covers only what is inside it.
        (
            "cowork/services/skill_links.py",
            "checks_project_skills",
            "not Path(os.path.realpath(base)).is_relative_to(os.path.realpath(cowork_home()))",
        ),
        # The desktop sandbox denies the whole account root, every
        # organization's stores included, and keeps one person's temp files
        # and package caches in a folder under it.
        ("cowork/desktop_sandbox.py", "build_seatbelt_sandbox.home", "cowork_home()"),
        # A read-denial root for Code Mode tasks on Mac: the whole home is
        # private, whichever organization's stores sit under it.
        ("cowork/coding/private_state.py", "private_roots.roots", "cowork_home()"),
        # The code sandbox runs only with COWORK_CODE_SANDBOX=landlock, on a
        # self-hosted Linux stack, never on the desktop that switches
        # organizations. Its stores are keyed per person by scoped_storage_root.
        ("cowork/code_sandbox.py", "shared_files_dir", "cowork_home() / 'shared-files'"),
        # Only a PostgreSQL store, which has no folder of its own, reaches it. The
        # desktop that switches organizations keeps each store in a SQLite file,
        # whose folder holds that store's standards.
        ("cowork/harnesses/memory/store.py", "standards_folder", "cowork_home() / STANDARDS_DIRNAME"),
        (
            "cowork/code_sandbox.py",
            "_sandbox_root",
            "scoped_storage_root(cowork_home() / 'sandbox', scope, store='sandbox')",
        ),
        # What a cloud turn's copy of its project's files holds. Only a cloud
        # turn copies them, so the desktop never writes it, and an org
        # deployment keys it per organization through scoped_storage_root.
        (
            "cowork/services/project_file_copy.py",
            "copy_records_root",
            "scoped_storage_root(cowork_home() / 'project-file-copies', scope, store='project-file-copies')",
        ),
        ("cowork/code_sandbox.py", "_forbidden_roots.forbidden", "cowork_home()"),
        ("cowork/code_sandbox.py", "_trusted_roots", "cowork_home()"),
        ("cowork/code_sandbox.py", "_run_self_test.scratch", "cowork_home() / 'tmp'"),
        ("cowork/code_sandbox.py", "_refuse_linked_cowork_home_entries.home", "cowork_home()"),
        # This local-only backfill reads shared history solely to reject
        # unattributed page ids; it never runs on an org deployment.
        (
            "cowork/services/published_page_owner_backfill.py",
            "_candidates.global_root",
            "Path(os.environ.get('ANTON_COWORK_STATE_DIR') or cowork_home()).expanduser()",
        ),
        # These are read-only sources for a one-time legacy import.
        *(
            ("cowork/harnesses/memory/migration.py", "_MIGRATION_SOURCES", f"cowork_home() / '{path}'")
            for path in (
                "anton/memory/rules.md",
                "anton/memory/lessons.md",
                "anton/memory/profile.md",
                "hermes/memories/USER.md",
                "hermes/memories/MEMORY.md",
            )
        ),
    )
)

_PER_ORGANIZATION_COWORK_HOME_CALLS = {
    _callsite(path, owner, expression): override
    for path, owner, expression, override in (
        (_APP_SETTINGS_PATH, "DatabaseSettings.uri", "f\"sqlite:///{cowork_home() / 'cowork.db'}\"", "DATABASE_URI"),
        (_APP_SETTINGS_PATH, "ProjectSettings.root_dir", "str(cowork_home() / 'projects')", "COWORK_PROJECTS_DIR"),
        (_APP_SETTINGS_PATH, "FileSettings.root_dir", "str(cowork_home() / 'files')", "COWORK_FILES_DIR"),
        (_APP_SETTINGS_PATH, "CodingSettings.root_dir", "str(cowork_home() / 'coding')", "COWORK_CODING_DIR"),
        (_APP_SETTINGS_PATH, "SkillSettings.root_dir", "str(cowork_home() / 'skills')", "COWORK_SKILLS_DIR"),
        (_APP_SETTINGS_PATH, "ConnectorSettings.vault_dir", "str(cowork_home() / 'data-vault')", "COWORK_VAULT_DIR"),
        (_APP_SETTINGS_PATH, "MemorySettings.root_dir", "str(cowork_home() / 'memory')", "COWORK_MEMORY_DIR"),
        (_APP_SETTINGS_PATH, "StreamSettings.dir", "str(cowork_home() / 'streams')", "COWORK_STREAMS_DIR"),
        (
            _APP_SETTINGS_PATH,
            "AppSettings.site_lessons_dir",
            "str(cowork_home() / 'site_lessons')",
            "COWORK_SITE_LESSONS_DIR",
        ),
        (
            "cowork/harnesses/anton_harness/settings.py",
            "AntonHarnessSettings.skills_root_dir",
            "str(cowork_home() / 'anton' / 'skills')",
            "ANTON_SKILLS_ROOT_DIR",
        ),
        (
            "cowork/services/publish.py",
            "_cowork_state_dir.path",
            "pod_local_only(cowork_home(), 'publish')",
            "ANTON_COWORK_STATE_DIR",
        ),
    )
}


def _attribute_name(node: ast.expr) -> str | None:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return ".".join([node.id, *reversed(parts)])


def _assigned_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return node.target.id
    if (
        isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
    ):
        return node.targets[0].id
    if isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
        return node.target.id
    return None


def _call_expression(node: ast.Call, parents: dict[ast.AST, ast.AST]) -> str:
    """The smallest stable expression that distinguishes this path read."""
    current: ast.expr = node
    while current in parents:
        parent = parents[current]
        if isinstance(parent, ast.Lambda):
            current = parent.body
            break
        if not isinstance(parent, ast.expr) or isinstance(
            parent, (ast.Dict, ast.List, ast.Set, ast.Tuple)
        ):
            break
        current = parent
    return _expression_identity(current)


def _cowork_home_calls(path: str, source: str) -> Counter[str]:
    """Every real cowork_home call, keyed by its stable owning symbol.

    Parsed rather than grepped: the name appears in docstrings across the
    codebase. Import resolution covers direct aliases and qualified calls so a
    different import style cannot bypass the organization-store guard.
    """
    tree = ast.parse(source)
    parents = {
        child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)
    }
    direct_names: set[str] = set()
    module_names = {"cowork.common.paths"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "cowork.common.paths":
            direct_names.update(
                alias.asname or alias.name for alias in node.names if alias.name == "cowork_home"
            )
        elif isinstance(node, ast.ImportFrom) and node.module == "cowork.common":
            module_names.update(
                alias.asname or alias.name for alias in node.names if alias.name == "paths"
            )
        elif isinstance(node, ast.Import):
            module_names.update(
                alias.asname or alias.name
                for alias in node.names
                if alias.name == "cowork.common.paths"
            )

    found: Counter[str] = Counter()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _attribute_name(node.func)
        is_direct = isinstance(node.func, ast.Name) and node.func.id in direct_names
        if not is_direct and not any(
            name == f"{module}.cowork_home" for module in module_names
        ):
            continue

        scopes: list[str] = []
        binding: str | None = None
        current: ast.AST = node
        while current in parents:
            current = parents[current]
            binding = binding or _assigned_name(current)
            if isinstance(current, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                scopes.append(current.name)
        owner = ".".join([*reversed(scopes), *([binding] if binding else [])]) or "<module>"
        expression = _call_expression(node, parents)
        found[f"{path}:{owner}[{expression}]"] += 1
    return found


def _all_cowork_home_calls() -> Counter[str]:
    root = Path(__file__).resolve().parent.parent
    found: Counter[str] = Counter()
    for path in (root / "cowork").rglob("*.py"):
        relative = path.relative_to(root).as_posix()
        found.update(_cowork_home_calls(relative, path.read_text(encoding="utf-8")))
    return found


def _unclassified_cowork_home_calls(calls: Counter[str]) -> Counter[str]:
    known = Counter(_ACCOUNT_LEVEL_COWORK_HOME_CALLS)
    known.update(_PER_ORGANIZATION_COWORK_HOME_CALLS.keys())
    return calls - known


def test_every_cowork_home_reader_is_classified():
    calls = _all_cowork_home_calls()
    known = Counter(_ACCOUNT_LEVEL_COWORK_HOME_CALLS)
    known.update(_PER_ORGANIZATION_COWORK_HOME_CALLS.keys())
    unclassified = calls - known
    stale = known - calls
    assert not unclassified, (
        "These call sites derive a path from cowork_home() and are not classified as "
        "per-organization or account-level. Decide which, and if per-organization "
        "add the override to orgStoreEnv in cowork's src/main/account-data.ts: "
        f"{sorted(unclassified.elements())}"
    )
    assert not stale, (
        f"Remove or update stale cowork_home classifications: {sorted(stale.elements())}"
    )
    overrides = list(_PER_ORGANIZATION_COWORK_HOME_CALLS.values())
    assert len(overrides) == len(set(overrides)), "Each store needs its own desktop override"
    # The Library falls back to the database's directory, so it has no direct
    # cowork_home() call. Desktop still explicitly sets it per organization.
    assert {*overrides, "COWORK_LIBRARY_DIR"} == _PER_ORGANIZATION_OVERRIDES


def test_cowork_home_scan_catches_new_settings_and_qualified_calls():
    source = """
from cowork.common import paths as store_paths
from cowork.common.paths import cowork_home as data_home

class FutureSettings:
    root_dir = Field(default_factory=lambda: data_home() / "future")

def another_store():
    return store_paths.cowork_home() / "another"
"""
    calls = _cowork_home_calls("cowork/future.py", source)

    assert calls == Counter(
        {
            _callsite(
                "cowork/future.py", "FutureSettings.root_dir", "data_home() / 'future'"
            ): 1,
            _callsite(
                "cowork/future.py",
                "another_store",
                "store_paths.cowork_home() / 'another'",
            ): 1,
        }
    )
    assert _unclassified_cowork_home_calls(calls) == calls
    replaced = _cowork_home_calls("cowork/future.py", source.replace('"future"', '"replacement"'))
    assert replaced != calls
    assert _unclassified_cowork_home_calls(replaced) == replaced


def test_publish_state_dir_is_overridable_per_organization(monkeypatch, tmp_path):
    """publish's state.json holds publish_history, which carries no org_id, so
    left on cowork_home() every organization reads every other's. It is read
    with os.environ.get rather than a settings field, so it needs its own
    assertion."""
    from cowork.services import publish

    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("ANTON_COWORK_STATE_DIR", str(tmp_path / "orgs" / "org-b"))

    assert publish._cowork_state_dir(scope=LOCAL_SCOPE) == tmp_path / "orgs" / "org-b"


def test_every_per_organization_override_is_a_real_knob(monkeypatch, tmp_path):
    """Each name the desktop sets must actually move something. A typo there is
    silent: the store stays on the shared root and the organization reads the
    previous one's data."""
    from cowork.services import publish

    readers = {
        "DatabaseSettings.uri": lambda: AppSettings(_env_file=None).database.uri,
        "ProjectSettings.root_dir": lambda: AppSettings(_env_file=None).project.root_dir,
        "FileSettings.root_dir": lambda: AppSettings(_env_file=None).file.root_dir,
        "CodingSettings.root_dir": lambda: AppSettings(_env_file=None).coding.root_dir,
        "SkillSettings.root_dir": lambda: AppSettings(_env_file=None).skill.root_dir,
        "ConnectorSettings.vault_dir": lambda: AppSettings(_env_file=None).connector.vault_dir,
        "MemorySettings.root_dir": lambda: AppSettings(_env_file=None).memory.root_dir,
        "StreamSettings.dir": lambda: StreamSettings(_env_file=None).dir,
        "AppSettings.site_lessons_dir": lambda: AppSettings(_env_file=None).site_lessons_dir,
        "AntonHarnessSettings.skills_root_dir": lambda: AntonHarnessSettings(
            _env_file=None
        ).skills_root_dir,
        "_cowork_state_dir.path": lambda: publish._cowork_state_dir(scope=LOCAL_SCOPE),
    }
    owners = {
        callsite.split(":", 1)[1].split("[", 1)[0]
        for callsite in _PER_ORGANIZATION_COWORK_HOME_CALLS
    }
    assert set(readers) == owners

    home = tmp_path / "home"
    monkeypatch.setenv("COWORK_HOME", str(home))
    for callsite, env_name in _PER_ORGANIZATION_COWORK_HOME_CALLS.items():
        for name in _PER_ORGANIZATION_OVERRIDES:
            monkeypatch.delenv(name, raising=False)
        owner = callsite.split(":", 1)[1].split("[", 1)[0]
        target = tmp_path / "orgs" / "org-b" / owner.replace(".", "-")
        value = f"sqlite:///{target}" if env_name == "DATABASE_URI" else str(target)
        monkeypatch.setenv(env_name, value)
        get_app_settings.cache_clear()

        resolved = readers[owner]()

        assert str(target) in str(resolved), (
            f"{callsite} did not follow its declared override {env_name}: {resolved}"
        )
        assert str(home) not in str(resolved)

    get_app_settings.cache_clear()


def test_org_tenancy_reads_no_env_file_under_cowork_home(monkeypatch, tmp_path):
    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "shared"))
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    assert _env_file_chain() == [".env"]


def test_local_tenancy_still_reads_the_env_file_under_cowork_home(monkeypatch, tmp_path):
    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("COWORK_TENANCY_MODE", raising=False)
    assert str(tmp_path / "home" / ".env") in _env_file_chain()


# Run in its own interpreter: Settings fixes its env-file chain when the module
# is imported, so this process's import (local tenancy) can't show org's.
_COUNT_SETTINGS_FILE_CALLS = r"""
import builtins, io, json, os, sys

home = os.environ["COWORK_HOME"]
from cowork.common.settings import app_settings
from cowork.common.settings.user_settings import UserSettings
import cowork.harnesses.anton_harness.settings  # noqa: F401  (more Settings subclasses)

calls = []

def counted(fn, name):
    def call(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and os.fspath(path).startswith(home):
            calls.append(f"{name} {os.fspath(path)}")
        return fn(path, *args, **kwargs)
    return call

for name in ("stat", "lstat", "open", "scandir", "listdir"):
    setattr(os, name, counted(getattr(os, name), name))
builtins.open = io.open = counted(builtins.open, "open")

def subclasses(cls):
    for sub in cls.__subclasses__():
        yield sub
        yield from subclasses(sub)

built = 0
for cls in subclasses(app_settings.Settings):
    try:
        cls()
        built += 1
    except Exception:
        pass  # a required field: the files were still read before validation
UserSettings(**{"theme": "dark"})
print(json.dumps({"calls": calls, "built": built}))
"""


def test_constructing_every_settings_class_in_org_tenancy_touches_no_file_under_cowork_home(tmp_path):
    import json
    import subprocess
    import sys

    home = tmp_path / "shared"
    home.mkdir()
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in _PER_RESOURCE_OVERRIDES and key != "DATABASE_URI"
    }
    env.update(COWORK_HOME=str(home), COWORK_TENANCY_MODE="org")
    result = subprocess.run(
        [sys.executable, "-c", _COUNT_SETTINGS_FILE_CALLS],
        capture_output=True, text=True, env=env, cwd=tmp_path, timeout=120, check=True,
    )
    outcome = json.loads(result.stdout.strip().splitlines()[-1])
    assert outcome["built"] >= 10, outcome
    assert outcome["calls"] == []
