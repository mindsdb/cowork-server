"""COWORK_DESKTOP_SANDBOX: the agent's code under macOS Seatbelt on a desktop (cowork.desktop_sandbox)."""

from __future__ import annotations

import sys

import pytest

seatbelt = pytest.importorskip(
    "anton.core.backends.seatbelt", reason="the installed anton has no Seatbelt sandbox yet"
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
    assert set(sandbox.denied_roots) == {
        desktop.resolve(),
        user / ".cowork-stable",
        user / ".anton",
        user / "Library" / "Keychains",
        user / "Library" / "Application Support" / "MindsHub Cowork (Staging)",
    }
    assert sandbox.project_dir == project.resolve()
    assert sandbox.private_dir == (desktop / desktop_sandbox.PRIVATE_DIR_NAME).resolve()
    assert skill.resolve() in sandbox.read_only_dirs
    assert not sandbox.allows_read(desktop / ".master_key")
    assert sandbox.allows_read(project / "data.csv")


def test_a_non_prod_build_reads_the_server_installed_in_its_data_home(desktop):
    (desktop / "uv" / "tools").mkdir(parents=True)
    sandbox = desktop_sandbox.build_seatbelt_sandbox(project_dir=desktop / "projects" / "p")
    assert (desktop / "uv").resolve() in sandbox.read_only_dirs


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
