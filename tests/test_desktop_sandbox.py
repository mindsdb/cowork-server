"""COWORK_DESKTOP_SANDBOX: the agent's code under macOS Seatbelt on a desktop (cowork.desktop_sandbox)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

# Skip each test, not the module: a module-level skip happens at collection,
# before `-m` deselects the module, so every run that requires its
# prerequisites (COWORK_REQUIRE_SERVICES) would count it as left out.
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("anton.core.backends.seatbelt") is None,
    reason="the installed anton has no Seatbelt sandbox yet",
)

from cowork import desktop_sandbox  # noqa: E402
from cowork.common.settings.app_settings import get_app_settings  # noqa: E402


@pytest.fixture
def desktop(monkeypatch, tmp_path):
    """A desktop server with COWORK_DESKTOP_SANDBOX=on, its data home and user home in tmp_path."""
    user = tmp_path / "user"
    home = user / ".cowork"
    (home / "projects" / "p").mkdir(parents=True)
    (user / "Library" / "Keychains").mkdir(parents=True)
    (user / "Library" / "Application Support" / "MindsHub Cowork (Staging)").mkdir(parents=True)
    (user / ".cowork-stable" / "uv").mkdir(parents=True)
    (user / ".anton").mkdir()
    monkeypatch.setenv("HOME", str(user))
    monkeypatch.setenv("COWORK_HOME", str(home))
    monkeypatch.setenv("COWORK_DESKTOP_SANDBOX", "on")
    monkeypatch.delenv("COWORK_CODE_SANDBOX", raising=False)
    monkeypatch.delenv("COWORK_TENANCY_MODE", raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    get_app_settings.cache_clear()
    yield home
    get_app_settings.cache_clear()


def test_off_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv("COWORK_DESKTOP_SANDBOX", raising=False)
    get_app_settings.cache_clear()
    assert desktop_sandbox.build_seatbelt_sandbox(project_dir=tmp_path) is None


def test_on_a_mac_desktop_it_denies_every_cowork_home_and_grants_the_project(desktop):
    project = desktop / "projects" / "p"
    skill = desktop / "skills" / "s"
    skill.mkdir(parents=True)

    sandbox = desktop_sandbox.build_seatbelt_sandbox(project_dir=project, read_only_dirs=[skill])

    user = desktop.parent.resolve()
    support = user / "Library" / "Application Support"
    denied = set(sandbox.denied_roots)
    assert {
        desktop.resolve(),
        user / ".cowork-stable",
        user / ".anton",
        user / "Library" / "Keychains",
        support / "MindsHub Cowork (Staging)",
    } <= denied
    # Denied before they exist: prod's Electron profile, other builds' homes,
    # and the installers' credential staging folders.
    assert {
        support / "anton",
        user / ".cowork-dev",
        user / ".cowork-provision",
        Path("/Library/Application Support/MindsHub Cowork/.provision"),
    } <= denied
    assert not (support / "anton").exists()
    assert sandbox.project_dir == project.resolve()
    assert sandbox.private_dir == (desktop / desktop_sandbox.PRIVATE_DIR_NAME).resolve()
    assert skill.resolve() in sandbox.read_only_dirs
    assert not sandbox.allows_read(desktop / ".master_key")
    assert not sandbox.allows_read(support / "anton" / "Cookies")
    assert sandbox.allows_read(project / "data.csv")


def test_only_the_turns_attachments_are_grants_tools_may_take_files_from(desktop):
    project = desktop / "projects" / "p"
    skill = desktop / "skills" / "s"
    uploads = desktop / "files" / "conv-1"
    for folder in (skill, uploads):
        folder.mkdir(parents=True)

    sandbox = desktop_sandbox.build_seatbelt_sandbox(
        project_dir=project, read_only_dirs=[skill], attachment_dirs=[uploads]
    )

    assert sandbox.attachment_dirs == (uploads.resolve(),)
    assert sandbox.admits_attachment(uploads / "report.csv")
    assert not sandbox.admits_attachment(skill / "SKILL.md")
    assert sandbox.allows_read(skill / "SKILL.md")


def test_after_an_account_switch_cells_still_read_the_runtime_in_the_build_home(desktop, monkeypatch):
    """A non-prod build installs the server under its build-wide home; an
    account switch points COWORK_HOME at an account folder, so the runtime is
    granted where the process actually runs."""
    from anton.core.backends.local import LocalScratchpadRuntime

    build_home = desktop.parent / ".cowork-stable"
    account = build_home / "accounts" / "second"
    (account / "projects" / "p").mkdir(parents=True)
    runtime = build_home / "uv" / "tools" / "cowork-server"
    (runtime / "lib").mkdir(parents=True)
    (runtime / "lib" / "site.py").write_text("")
    monkeypatch.setenv("COWORK_HOME", str(account))
    monkeypatch.setattr(sys, "prefix", str(runtime))
    monkeypatch.setattr(LocalScratchpadRuntime, "_find_uv", staticmethod(lambda: None))
    get_app_settings.cache_clear()

    sandbox = desktop_sandbox.build_seatbelt_sandbox(project_dir=account / "projects" / "p")

    assert runtime.resolve() in sandbox.read_only_dirs
    assert sandbox.allows_read(runtime / "lib" / "site.py")
    assert not sandbox.allows_read(build_home / ".master_key")
    assert not sandbox.allows_read(account / ".master_key")
    assert sandbox.allows_read(account / "projects" / "p" / "data.csv")


@pytest.mark.parametrize("named", [False, True], ids=["unset", "named"])
def test_a_second_accounts_cells_may_not_read_the_shared_home_desktop_main_names(desktop, tmp_path, monkeypatch, named):
    """Desktop main runs a second account's sidecar on ``accounts/<id>`` in its shared home and names the
    shared home in COWORK_SHARED_HOME. Every build's home is denied by its name. A home a developer put
    elsewhere is denied through the variable alone, never through the shape of COWORK_HOME."""
    shared = tmp_path / "qa-home"
    account = shared / "accounts" / "second"
    (account / "projects" / "p").mkdir(parents=True)
    (shared / ".master_key").write_text("KEY")
    monkeypatch.setenv("COWORK_HOME", str(account))
    if named:
        monkeypatch.setenv("COWORK_SHARED_HOME", str(shared))
    else:
        monkeypatch.delenv("COWORK_SHARED_HOME", raising=False)
    get_app_settings.cache_clear()

    sandbox = desktop_sandbox.build_seatbelt_sandbox(project_dir=account / "projects" / "p")

    assert sandbox.allows_read(shared / ".master_key") is not named
    assert not sandbox.allows_read(account / ".master_key")
    assert sandbox.allows_read(account / "projects" / "p" / "data.csv")
    # An AppContainer on Windows reads only what is granted; its denied roots guide anton's own helpers.
    assert (shared in desktop_sandbox._windows_denied_roots(account)) is named


@pytest.mark.parametrize(
    "setting",
    [("COWORK_CODE_SANDBOX", "landlock"), ("COWORK_TENANCY_MODE", "org"), ("platform", "linux")],
)
def test_it_stays_off_where_it_does_not_apply(desktop, monkeypatch, setting):
    name, value = setting
    if name == "platform":
        monkeypatch.setattr(sys, "platform", value)
    else:
        monkeypatch.setenv(name, value)
    get_app_settings.cache_clear()
    assert not desktop_sandbox.desktop_sandbox_on()


def test_startup_refuses_an_anton_without_the_field(desktop, monkeypatch):
    from anton.core import session

    fields = dict(session.ChatSessionConfig.__dataclass_fields__)
    fields.pop("seatbelt_sandbox")
    monkeypatch.setattr(session.ChatSessionConfig, "__dataclass_fields__", fields)
    with pytest.raises(RuntimeError, match="seatbelt_sandbox"):
        desktop_sandbox.check_startup()


def test_the_backend_pool_carries_the_sandbox_to_its_pads(desktop):
    from cowork.services import scratchpad_runtime

    project = desktop / "projects" / "p"
    sandbox = desktop_sandbox.build_seatbelt_sandbox(project_dir=project)
    pad = scratchpad_runtime._make_runtime(
        "app", workspace=project, coding_provider="", coding_model="", coding_api_key="",
        coding_base_url="", seatbelt_sandbox=sandbox,
    )
    assert pad.seatbelt_sandbox is sandbox
    pool = scratchpad_runtime.WorkspaceScopedPool(str(project), seatbelt_sandbox=sandbox)
    from anton.core.backends import seatbelt

    assert seatbelt.seatbelt_of(pool) is sandbox


async def test_the_probe_runs_its_cells_under_the_sandbox(desktop, monkeypatch):
    from cowork.services.connectors import probe as probe_module

    seen: dict = {}

    def build(config):
        seen["config"] = config
        raise RuntimeError("stop before the session starts")

    monkeypatch.setattr(probe_module, "build_chat_session", build)
    sandbox = desktop_sandbox.build_seatbelt_sandbox(project_dir=desktop / "projects" / "p")
    probe = probe_module.CredentialProbe(
        engine="postgres", credentials={"password": "x"}, llm_client=object(), workspace=None,
        seatbelt_sandbox=sandbox,
    )
    [event async for event in probe.run()]
    assert seen["config"].seatbelt_sandbox is sandbox
    assert seen["config"].cell_sandbox is None


@pytest.mark.skipif(sys.platform != "darwin", reason="Seatbelt is macOS only")
async def test_a_real_cell_under_the_servers_sandbox_is_refused_the_data_home(desktop, monkeypatch):
    from anton.core.backends.local import LocalScratchpadRuntime

    monkeypatch.undo()  # the real HOME, so the pad's interpreter and caches resolve
    monkeypatch.setenv("COWORK_HOME", str(desktop))
    monkeypatch.setenv("COWORK_DESKTOP_SANDBOX", "on")
    monkeypatch.delenv("COWORK_CODE_SANDBOX", raising=False)
    monkeypatch.delenv("COWORK_TENANCY_MODE", raising=False)
    get_app_settings.cache_clear()
    (desktop / ".master_key").write_text("MARKER-key")
    project = desktop / "projects" / "p"
    sandbox = desktop_sandbox.build_seatbelt_sandbox(project_dir=project)
    pad = LocalScratchpadRuntime(
        "desktop", coding_provider="openai", coding_model="", coding_api_key="", coding_base_url="",
        workspace_path=project, seatbelt_sandbox=sandbox,
    )
    await pad.start()
    try:
        cell = await pad.execute(
            "import os\n"
            f"try:\n    open({str(desktop / '.master_key')!r}).read(); print('key read')\n"
            "except PermissionError:\n    print('key refused')\n"
            "open('written.txt', 'w').write('x'); print('project written')\n"
        )
        assert cell.error is None, cell.error
        assert cell.stdout.split() == ["key", "refused", "project", "written"]
    finally:
        await pad.close()


def test_on_a_windows_desktop_it_builds_an_appcontainer_that_denies_cowork_s_folders(desktop, monkeypatch):
    appcontainer = pytest.importorskip(
        "anton.core.backends.appcontainer", reason="the installed anton has no AppContainer sandbox yet"
    )
    user = desktop.parent
    appdata = user / "AppData" / "Roaming"
    (appdata / "MindsHub Cowork (Preview)").mkdir(parents=True)
    monkeypatch.setenv("APPDATA", str(appdata))
    # Off Windows, the standard library's own win32 branches (ssl, shutil) break
    # under a faked platform, so the runtime lookup is skipped.
    monkeypatch.setattr(desktop_sandbox, "_runtime_dirs", lambda: [])
    monkeypatch.setattr(sys, "platform", "win32")

    sandbox = desktop_sandbox.build_seatbelt_sandbox(project_dir=desktop / "projects" / "p")

    assert isinstance(sandbox, appcontainer.AppContainerSandbox)
    denied = set(sandbox.denied_roots)
    resolved = user.resolve()
    assert {desktop.resolve(), resolved / ".anton", resolved / "AppData" / "Roaming" / "MindsHub Cowork (Preview)",
            resolved / "AppData" / "Roaming" / "anton"} <= denied
    assert not any("Keychains" in str(path) for path in denied)
