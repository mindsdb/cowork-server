"""What a Factory Anton agent's turn hands anton so that each write outside Cowork asks first: its scratchpad steps, its
browser and its missing computer tool. An ordinary chat's turn keeps what the server's own settings say."""

from types import SimpleNamespace

import pytest
from anton.config.settings import AntonSettings
from anton.core.browser.config import BrowserConfig
from pydantic import BaseModel

from cowork.factory.anton_launch import AntonTurnWorkspace
from cowork.harnesses.anton_harness import harness
from cowork.harnesses.anton_harness import settings as anton_settings
from cowork.services import browser
from tests.factory.test_anton_factory_prompt import build_suffix, worktrees  # noqa: F401 - build_suffix is a fixture.

needs_anton_that_holds_writes = pytest.mark.skipif(
    not anton_settings.asks_before_outside_writes(),
    reason=(
        "Needs the anton paired with this branch (write_approval_scope and ask_every_control). GitHub CI runs the "
        "locked anton-agent; the desktop's make test runs the paired anton."
    ),
)
BY_POSITION = "click or drag by position (x, y) right away"


def _workspace(factory_home) -> AntonTurnWorkspace:
    return AntonTurnWorkspace(folders=worktrees(factory_home, "app"), ports={}, flow_agent="build")


@needs_anton_that_holds_writes
@pytest.mark.parametrize("server_setting", [("false", "all"), ("true", "own")], ids=["off", "on, some unchecked"])
async def test_a_factory_turn_asks_before_an_outside_write_whatever_the_servers_setting(
    factory_home, build_suffix, monkeypatch, server_setting,  # noqa: F811
):
    on, unchecked = server_setting
    monkeypatch.setenv("ANTON_WRITE_APPROVAL", on)
    monkeypatch.setenv("ANTON_WRITE_APPROVAL_UNCHECKED", unchecked)

    factory = (await build_suffix(_workspace(factory_home))).config.settings
    ordinary = (await build_suffix(None)).config.settings

    assert (factory.write_approval, factory.write_approval_scope) == (True, "outside")
    assert (ordinary.write_approval, ordinary.write_approval_scope) == (on == "true", "all")
    # The turn's own settings changed, not the ones another turn reads.
    assert AntonSettings().write_approval_scope == "all"


async def test_a_factory_turn_hands_anton_the_scope_its_checkout_and_the_relays_hosts(
    factory_home, build_suffix, monkeypatch,  # noqa: F811
):
    """On any anton: the settings the scope is set on are the ones the turn's session reads. The first checkout is
    the folder anton takes as the project, and the relay's hosts come from the server's environment."""
    scoped: list[AntonSettings] = []
    monkeypatch.setattr(harness, "ask_before_outside_writes", scoped.append)
    monkeypatch.setenv("ANTON_WRITE_RELAY_URL", "http://127.0.0.1:47100")
    monkeypatch.setenv("ANTON_WRITE_RELAY_HOSTS", "api.relay.invalid")
    workspace = AntonTurnWorkspace(folders=worktrees(factory_home, "app", "docs"), ports={}, flow_agent="build")

    factory = (await build_suffix(workspace)).config
    ordinary = (await build_suffix(None)).config

    assert len(scoped) == 1 and scoped[0] is factory.settings
    assert (factory.cell_working_directory, ordinary.cell_working_directory) == (workspace.folders[0], None)
    for config in (factory, ordinary):
        assert (config.settings.write_relay_url, config.settings.write_relay_hosts) == (
            "http://127.0.0.1:47100", "api.relay.invalid",
        )


def test_an_anton_that_cant_hold_an_outside_write_builds_no_factory_turn():
    """Its steps would run with no card, so the turn stops."""

    class OlderAntonSettings(BaseModel):
        write_approval: bool = False

    with pytest.raises(ValueError, match="write_approval_scope"):
        anton_settings.ask_before_outside_writes(OlderAntonSettings())


@pytest.mark.parametrize(("settings_fields", "browser_fields", "asks"), [
    ({"write_approval_scope": None}, {"ask_every_control": None}, True),
    ({}, {"ask_every_control": None}, False),
    ({"write_approval_scope": None}, {}, False),
], ids=["both", "steps don't ask", "the browser doesn't ask"])
def test_anton_asks_before_outside_writes_only_with_both_halves(monkeypatch, settings_fields, browser_fields, asks):
    monkeypatch.setattr("anton.config.settings.AntonSettings", SimpleNamespace(model_fields=settings_fields))
    monkeypatch.setattr("anton.core.browser.config.BrowserConfig", SimpleNamespace(model_fields=browser_fields))
    assert anton_settings.asks_before_outside_writes() is asks


async def test_a_factory_turns_browser_asks_on_every_control_and_it_gets_no_computer(
    factory_home, build_suffix, monkeypatch,  # noqa: F811
):
    """A click in another app raises no card, so a Factory agent gets no computer or desktop tool. Its prompt doesn't
    tell it to click by position, where each such click waits on a card."""
    asked: list[bool] = []

    async def browser_config(_user, *, ask_every_control, **_turn):
        asked.append(ask_every_control)
        return BrowserConfig(base_url="http://127.0.0.1:47000", profile="p", project="p", token="t" * 40)

    async def offered(_user, **_turn):
        return True

    monkeypatch.setattr(harness, "_browser_config", browser_config)
    monkeypatch.setattr(harness, "_desktop_tool_offered", offered)
    monkeypatch.setattr("cowork.services.voice_desktop.owner_of", lambda *_args, **_kwargs: "owner")

    factory = await build_suffix(_workspace(factory_home))
    ordinary = await build_suffix(None)

    assert asked == [True, False]
    assert ["desktop" in {tool.name for tool in built.config.tools} for built in (factory, ordinary)] == [False, True]
    assert getattr(factory.config, "computer", None) is None
    assert [BY_POSITION in built.suffix for built in (factory, ordinary)] == [False, True]


def test_an_anton_without_the_browser_rule_gives_a_factory_turn_no_browser(monkeypatch):
    """Such an anton refuses the argument, so no click runs with no card. Its ordinary turns keep their browser."""

    class OlderBrowserConfig(BrowserConfig):
        def __init__(self, **values):
            if "ask_every_control" in values:
                BrowserConfig(**values, no_such_field=True)
            super().__init__(**values)

    host = SimpleNamespace(url="http://127.0.0.1:47000", token="t" * 40)
    monkeypatch.setattr(browser, "get_browser_host", lambda: host)
    monkeypatch.setattr(browser, "BrowserConfig", OlderBrowserConfig)
    assert browser.desktop_browser_config(conversation_id="c", project_id="p", ask_every_control=True) is None
    assert browser.desktop_browser_config(conversation_id="c", project_id="p") is not None


@pytest.fixture
def desktop_browser(monkeypatch) -> None:
    """The app registered its browser, and the person and the organization leave it on."""

    async def organization_off() -> bool:
        return False

    host = SimpleNamespace(url="http://127.0.0.1:47000", token="t" * 40)
    monkeypatch.setattr(browser, "get_browser_host", lambda: host)
    monkeypatch.setattr(browser, "browser_runs", lambda _user: True)
    monkeypatch.setattr(browser, "desktop_organization_off", organization_off)
    monkeypatch.setattr("cowork.handlers.jev_route.browser_needs_zdr", lambda _user: False)
    monkeypatch.setattr("cowork.handlers.jev_route.own_decision_target", lambda _user: None)


async def test_the_browser_rule_reaches_antons_config_for_a_factory_turn_only(desktop_browser, monkeypatch):
    """On any anton: what the server passes, whether or not the installed anton takes it."""
    passed: list[dict[str, object]] = []
    monkeypatch.setattr(browser, "BrowserConfig", lambda **values: passed.append(values) or SimpleNamespace(**values))

    async def config(**asks) -> object:
        return await harness._browser_config(None, channel_context=None, conversation_id="c", project_id="p", **asks)

    assert await config(ask_every_control=True) is not None
    assert await config() is not None
    assert [values.get("ask_every_control") for values in passed] == [True, None]


@needs_anton_that_holds_writes
async def test_a_factory_turns_browser_config_asks_on_every_control(desktop_browser):
    """From the turn, through the app's own browser, to the config anton reads."""

    async def config(**asks) -> BrowserConfig:
        return await harness._browser_config(None, channel_context=None, conversation_id="c", project_id="p", **asks)

    assert (await config(ask_every_control=True)).ask_every_control is True
    assert (await config()).ask_every_control is False
