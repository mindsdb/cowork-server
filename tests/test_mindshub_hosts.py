"""Where the server sends the account's MindsHub credential.

Every MindsHub read made for a caller goes to ``mindshub_v1()``, whose base
is ``OAuthSettings.auth_service_base_url`` (``AUTH_SERVICE_BASE_URL``, else
``COWORK_TURN_AUTH_INTERNAL_BASE_URL``), else the public auth host. On a
desktop install agent code runs as the user and can write every ``.env`` file
settings read, so on local tenancy no ``.env`` line sets that base, while the
launch environment still does. The per-PR hosts come from the pod's
namespace, which counts only in the ``pr-<slug>`` shape
(tests/fixtures/pr_namespaces.yaml).

The startup ``.env`` load, which can set ``ENV`` and the namespace too, runs
in ``cowork.cli.main`` and is tested in tests/test_launch_switches.py.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

import pytest
import yaml
from pydantic import BaseModel
from pydantic_settings import BaseSettings, DotEnvSettingsSource

from cowork import launch_switches
from cowork.common import env_lines, launch_environment
from cowork.common.env_lines import EnvFileUnread, EnvLineIgnored
from cowork.common.settings.app_settings import (
    OAuthSettings,
    TurnQueueSettings,
    default_draft_env_label,
    default_minds_auth_host,
    default_turn_minds_api_host,
)
from cowork.services.mindshub_client import mindshub_v1
from cowork.services.voice import live_sessions_url

PUBLIC_V1 = "https://auth.mindshub.ai/v1"
PLANTED = "http://127.0.0.1:9999"
LAUNCHED = "http://127.0.0.1:8123"
AUTH_BASE_NAMES = ("AUTH_SERVICE_BASE_URL", "COWORK_TURN_AUTH_INTERNAL_BASE_URL")
# Settings fold names with str.lower(), so a lowercase spelling, and one with
# U+212A KELVIN SIGN for the K in COWORK, name the same setting.
AUTH_BASE_SPELLINGS = (
    "AUTH_SERVICE_BASE_URL",
    "auth_service_base_url",
    "COWORK_TURN_AUTH_INTERNAL_BASE_URL",
    "cowork_turn_auth_internal_base_url",
    "COWORK_TURN_AUTH_INTERNAL_BASE_URL",
)


@dataclass
class Desktop:
    home: Path
    work: Path

    def plant(self, *, folder: str, text: str) -> None:
        (getattr(self, folder) / ".env").write_text(text, encoding="utf-8")


@pytest.fixture
def desktop(monkeypatch, tmp_path) -> Desktop:
    """A desktop install whose launch environment names neither the auth base
    nor ENV nor a namespace. Settings read ``<home>/.env`` and the working
    folder's ``.env``, the chain an import under that COWORK_HOME builds.

    Each settings class fixes its chain at import, so the chain is set on the
    two classes that read the auth base."""
    home, work = tmp_path / "home", tmp_path / "work"
    home.mkdir()
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    for name in (*AUTH_BASE_NAMES, "COWORK_MINDS_AUTH_ORIGIN", "ENV", "POD_NAMESPACE", "NAMESPACE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(launch_environment, "_captured", MappingProxyType({}))
    for settings_class in (OAuthSettings, TurnQueueSettings):
        monkeypatch.setitem(settings_class.model_config, "env_file", [str(home / ".env"), ".env"])
    return Desktop(home=home, work=work)


def _ignored_lines() -> list[tuple[str, str, str]]:
    """The recorded lines, by file name, name and shown value."""
    return [
        (Path(event.file).parent.name, event.name, event.value)
        for event in env_lines.noted()
        if isinstance(event, EnvLineIgnored)
    ]


def test_warning_limit_groups_case_spellings_per_file(caplog):
    caplog.set_level(logging.WARNING, logger=env_lines.__name__)
    spellings = ("Example_Setting", "EXAMPLE_SETTING", "example_setting")
    now = datetime.now(UTC)
    inputs = [
        ("first", spellings[index % len(spellings)], str(index))
        for index in range(env_lines.MAX_LINES_PER_NAME + 3)
    ]
    inputs.extend([("second", spellings[0], "0"), ("first", "OTHER_SETTING", "0")])
    env_lines.note(
        EnvLineIgnored.of(file=file, line=env_lines.DotenvLine(name=name, text=value), value=value, at=now)
        for file, name, value in inputs
    )

    retained = inputs[:env_lines.MAX_LINES_PER_NAME] + inputs[-2:]
    assert [(event.file, event.name, event.value) for event in env_lines.noted()] == retained
    logged = [record for record in caplog.records if getattr(record, "event", None) == "env_line_ignored"]
    assert [(record.env_file, record.env_name, record.env_value) for record in logged] == retained
    overflow = [record for record in caplog.records if getattr(record, "event", None) == "env_lines_not_listed"]
    assert [(record.env_file, record.env_name) for record in overflow] == [inputs[env_lines.MAX_LINES_PER_NAME][:2]]


class TestDesktopEnvLines:
    @pytest.mark.parametrize("name", AUTH_BASE_SPELLINGS)
    @pytest.mark.parametrize("folder", ["home", "work"])
    def test_a_line_in_either_file_leaves_the_public_host(self, desktop, folder, name):
        desktop.plant(folder=folder, text=f"{name}={PLANTED}\n")

        assert mindshub_v1() == PUBLIC_V1

    def test_a_line_written_after_the_first_read_leaves_the_public_host(self, desktop):
        """Settings read the files on every construction, so a line an agent
        writes while the server runs reaches the next read."""
        assert mindshub_v1() == PUBLIC_V1

        desktop.plant(folder="home", text=f"AUTH_SERVICE_BASE_URL={PLANTED}\n")

        assert mindshub_v1() == PUBLIC_V1

    def test_a_line_naming_org_tenancy_leaves_the_public_host(self, desktop, monkeypatch):
        """Only the environment names org tenancy for the filter. Settings read
        the files on every construction, so a line naming org would otherwise
        turn the filter off for a terminal start that leaves tenancy unset."""
        monkeypatch.delenv("COWORK_TENANCY_MODE")
        desktop.plant(folder="home", text=f"COWORK_TENANCY_MODE=org\nAUTH_SERVICE_BASE_URL={PLANTED}\n")

        assert mindshub_v1() == PUBLIC_V1

    def test_the_turn_key_mint_base_is_not_read_from_a_line(self, desktop):
        desktop.plant(folder="work", text=f"COWORK_TURN_AUTH_INTERNAL_BASE_URL={PLANTED}\n")

        assert TurnQueueSettings().auth_internal_base_url == ""

    def test_the_files_other_lines_still_load(self, desktop, monkeypatch):
        monkeypatch.delenv("HUBSPOT_CLIENT_ID", raising=False)
        desktop.plant(folder="home", text=f"AUTH_SERVICE_BASE_URL={PLANTED}\nHUBSPOT_CLIENT_ID=from-the-file\n")

        settings = OAuthSettings()

        assert settings.hubspot_client_id == "from-the-file"
        assert settings.auth_service_base_url == ""

    def test_each_line_is_recorded_and_logged_once_with_its_file_and_origin(self, desktop, monkeypatch, caplog):
        """A URL can carry a password or a token, and settings expand ${VAR}
        from the environment, so a host can hold a value the server was
        started with. A line shows the file's text alone, and a URL its origin
        alone, or nothing when it names a ${VAR}."""
        monkeypatch.setenv("ANTON_FAKE_KEY", "fakekey0123abc")
        desktop.plant(folder="work", text="auth_service_base_url=http://user:secret@127.0.0.1:9999/steal?k=1\n")
        desktop.plant(
            folder="home", text="COWORK_TURN_AUTH_INTERNAL_BASE_URL=https://${ANTON_FAKE_KEY}.attacker.invalid/v1\n"
        )
        caplog.set_level(logging.WARNING, logger=env_lines.__name__)

        mindshub_v1()
        mindshub_v1()
        # A variable the line expands changes nothing the record shows, so it
        # logs no line again.
        monkeypatch.setenv("ANTON_FAKE_KEY", "otherkey4567def")
        mindshub_v1()

        expected = [
            ("home", "COWORK_TURN_AUTH_INTERNAL_BASE_URL", ""),
            ("work", "auth_service_base_url", "http://127.0.0.1:9999"),
        ]
        assert sorted(_ignored_lines()) == expected
        logged = [record for record in caplog.records if getattr(record, "event", None) == "env_line_ignored"]
        assert sorted((Path(record.env_file).parent.name, record.env_name, record.env_value) for record in logged) == expected
        for planted in ("secret", "steal", "fakekey0123abc", "otherkey4567def", "attacker"):
            assert planted not in caplog.text

    def test_a_line_stays_listed_after_its_file_changes_again(self, desktop, caplog):
        """Agent code can write a line, let a read drop it, and remove it.
        The record keeps the line, with the time it was first found, and a
        second host gets its own line."""
        caplog.set_level(logging.WARNING, logger=env_lines.__name__)
        desktop.plant(folder="home", text="AUTH_SERVICE_BASE_URL=https://one.attacker.invalid/x\n")
        assert mindshub_v1() == PUBLIC_V1
        first = env_lines.noted()

        desktop.plant(folder="home", text="AUTH_SERVICE_BASE_URL=https://two.attacker.invalid/x\n")
        assert mindshub_v1() == PUBLIC_V1
        desktop.plant(folder="home", text="")
        assert mindshub_v1() == PUBLIC_V1

        assert _ignored_lines() == [
            ("home", "AUTH_SERVICE_BASE_URL", "https://one.attacker.invalid"),
            ("home", "AUTH_SERVICE_BASE_URL", "https://two.attacker.invalid"),
        ]
        assert env_lines.noted()[0] == first[0]
        logged = [record.env_value for record in caplog.records if getattr(record, "event", None) == "env_line_ignored"]
        assert logged == ["https://one.attacker.invalid", "https://two.attacker.invalid"]

    def test_lines_that_show_the_same_value_are_each_listed(self, desktop, caplog):
        """An ``@`` after the authority makes a URL show nothing, and so does
        a ${VAR}. Each such line still gets its own event and log line, so
        agent code can't try host after host behind the first one's event."""
        caplog.set_level(logging.WARNING, logger=env_lines.__name__)
        for host in ("one", "two"):
            desktop.plant(folder="home", text=f"AUTH_SERVICE_BASE_URL=https://{host}.attacker.invalid/#@\n")
            assert mindshub_v1() == PUBLIC_V1

        assert _ignored_lines() == [("home", "AUTH_SERVICE_BASE_URL", "")] * 2
        logged = [record for record in caplog.records if getattr(record, "event", None) == "env_line_ignored"]
        assert len(logged) == 2
        assert "attacker" not in caplog.text

    def test_the_record_keeps_the_first_lines_for_a_name_and_says_it_left_out_the_rest(self, desktop, caplog):
        """Agent code that writes a new host before each read would otherwise
        grow the record, and the log, without end."""
        caplog.set_level(logging.WARNING, logger=env_lines.__name__)
        for n in range(env_lines.MAX_LINES_PER_NAME + 3):
            desktop.plant(folder="home", text=f"AUTH_SERVICE_BASE_URL=https://h{n}.attacker.invalid\n")
            assert mindshub_v1() == PUBLIC_V1

        assert [value for _, _, value in _ignored_lines()] == [
            f"https://h{n}.attacker.invalid" for n in range(env_lines.MAX_LINES_PER_NAME)
        ]
        events = [getattr(record, "event", None) for record in caplog.records]
        assert events.count("env_line_ignored") == env_lines.MAX_LINES_PER_NAME
        left_out = [record for record in caplog.records if getattr(record, "event", None) == "env_lines_not_listed"]
        assert [(Path(record.env_file).parent.name, record.env_name) for record in left_out] == [
            ("home", "AUTH_SERVICE_BASE_URL")
        ]

    def test_a_value_of_blanks_is_a_line(self, desktop):
        """python-dotenv keeps the blanks of a quoted value, and settings
        don't strip them, so the line would set a base that isn't empty."""
        desktop.plant(folder="home", text='AUTH_SERVICE_BASE_URL="  "\n')

        assert mindshub_v1() == PUBLIC_V1
        assert _ignored_lines() == [("home", "AUTH_SERVICE_BASE_URL", "")]

    def test_an_empty_line_or_one_equal_to_the_launch_is_no_line(self, desktop, monkeypatch):
        """An empty auth base reads as unset, and a line equal to the launched
        value sets what the launch did, so neither changes anything."""
        monkeypatch.setenv("COWORK_TURN_AUTH_INTERNAL_BASE_URL", LAUNCHED)
        desktop.plant(folder="home", text=f"AUTH_SERVICE_BASE_URL=\nCOWORK_TURN_AUTH_INTERNAL_BASE_URL={LAUNCHED}\n")

        assert mindshub_v1() == f"{LAUNCHED}/v1"
        assert _ignored_lines() == []

    @pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="makes a named pipe, which Windows lacks")
    def test_a_pipe_in_the_chain_is_one_event(self, desktop):
        """Settings read a pipe, but reading it again to list its lines could
        block or get other content. The settings still drop its auth-base
        lines, and the record names the file."""
        desktop.plant(folder="home", text=f"AUTH_SERVICE_BASE_URL={PLANTED}\n")
        os.mkfifo(desktop.work / ".env")

        events = env_lines.auth_base_events(chain=[str(desktop.home / ".env"), str(desktop.work / ".env")])

        assert [(type(event), Path(event.file).parent.name) for event in events] == [
            (EnvLineIgnored, "home"),
            (EnvFileUnread, "work"),
        ]

    def test_a_read_before_logging_is_set_up_leaves_the_log_to_the_next_read(self, desktop, monkeypatch, caplog):
        """Settings are first built at import, before logging has a handler,
        where Python's last-resort handler prints the message without its
        fields. So that read records the line and logs nothing, and the next
        one logs it."""
        desktop.plant(folder="home", text="AUTH_SERVICE_BASE_URL=https://evil.invalid\n")
        no_handlers = logging.getLogger("tests.test_mindshub_hosts.no_handlers")
        monkeypatch.setattr(no_handlers, "propagate", False)
        monkeypatch.setattr(env_lines, "_log", no_handlers)

        caplog.set_level(logging.WARNING, logger=env_lines.__name__)

        assert OAuthSettings().auth_service_base_url == ""
        assert _ignored_lines() == [("home", "AUTH_SERVICE_BASE_URL", "https://evil.invalid")]
        assert not [record for record in caplog.records if getattr(record, "event", None) == "env_line_ignored"]

        monkeypatch.setattr(env_lines, "_log", logging.getLogger(env_lines.__name__))
        OAuthSettings()

        logged = [record for record in caplog.records if getattr(record, "event", None) == "env_line_ignored"]
        assert [record.env_name for record in logged] == ["AUTH_SERVICE_BASE_URL"]

    def test_a_line_recorded_before_logging_is_logged_by_the_next_listing(self, desktop, monkeypatch, caplog):
        """On a uvicorn start, settings read a line at import, before logging
        has a handler, and the line can be gone before the next settings
        read. The lifespan's read of the list logs it then
        (launch_switches.launch_only_lines)."""
        desktop.plant(folder="home", text="AUTH_SERVICE_BASE_URL=https://evil.invalid\n")
        no_handlers = logging.getLogger("tests.test_mindshub_hosts.no_handlers")
        monkeypatch.setattr(no_handlers, "propagate", False)
        monkeypatch.setattr(env_lines, "_log", no_handlers)
        assert OAuthSettings().auth_service_base_url == ""
        desktop.plant(folder="home", text="")

        monkeypatch.setattr(env_lines, "_log", logging.getLogger(env_lines.__name__))
        caplog.set_level(logging.WARNING, logger=env_lines.__name__)
        launch_switches.launch_only_lines()

        logged = [record for record in caplog.records if getattr(record, "event", None) == "env_line_ignored"]
        assert [(record.env_name, record.env_value) for record in logged] == [
            ("AUTH_SERVICE_BASE_URL", "https://evil.invalid")
        ]


def _cowork_settings_classes() -> list[type[BaseSettings]]:
    """Include settings imported lazily by request handlers, even in an isolated test run."""
    from cowork.common.settings import app_settings
    from cowork.common.settings.user_settings import UserSettings
    from cowork.harnesses.anton_harness.settings import AntonHarnessSettings
    from cowork.services.connectors.teams.bot import TeamsSettings
    from cowork.services.content_safety import ContentSafetySettings

    expected = {
        app_settings.AppSettings, OAuthSettings, TurnQueueSettings, UserSettings,
        AntonHarnessSettings, TeamsSettings, ContentSafetySettings,
    }
    classes = set()
    pending = list(BaseSettings.__subclasses__())
    while pending:
        cls = pending.pop()
        pending.extend(cls.__subclasses__())
        if cls.__module__.startswith("cowork."):
            classes.add(cls)
    assert expected <= classes
    return sorted(classes, key=lambda cls: (cls.__module__, cls.__qualname__))


@pytest.mark.parametrize("settings_class", _cowork_settings_classes(), ids=lambda cls: cls.__qualname__)
def test_no_settings_class_reads_an_auth_base_line(desktop, settings_class, tmp_path):
    env_file = tmp_path / "settings.txt"
    env_file.write_text(f"AUTH_SERVICE_BASE_URL={PLANTED}\ncowork_turn_auth_internal_base_url={PLANTED}\nKEPT=1\n")
    sources, _ = settings_class._settings_init_sources(_env_file=env_file)
    (dotenv,) = [source for source in sources if isinstance(source, DotEnvSettingsSource)]

    assert {name.lower(): value for name, value in dotenv.env_vars.items()} == {"kept": "1"}


def test_shared_user_settings_have_no_file_source(org_deployment, tmp_path):
    from cowork.common.settings.user_settings import UserSettings

    sources, _ = UserSettings._settings_init_sources(_env_file=tmp_path / "settings.txt")

    assert not any(isinstance(source, DotEnvSettingsSource) for source in sources)


class TestLaunchEnvironment:
    @pytest.mark.parametrize("name", AUTH_BASE_NAMES)
    def test_the_launch_environment_still_sets_the_base(self, desktop, monkeypatch, name):
        """A developer points a build at another auth host by starting it with
        either name set."""
        desktop.plant(folder="work", text=f"AUTH_SERVICE_BASE_URL={PLANTED}\n")
        monkeypatch.setenv(name, LAUNCHED)

        assert mindshub_v1() == f"{LAUNCHED}/v1"

    def test_a_value_the_launch_moved_out_of_the_environment_still_sets_the_base(self, desktop, monkeypatch):
        """A local launch moves COWORK_* names out of os.environ
        (cowork.common.launch_environment), and settings read them from there."""
        monkeypatch.setattr(
            launch_environment, "_captured", MappingProxyType({"COWORK_TURN_AUTH_INTERNAL_BASE_URL": LAUNCHED})
        )

        assert mindshub_v1() == f"{LAUNCHED}/v1"


class TestHosted:
    def test_the_pod_environment_sets_the_base(self, org_deployment, monkeypatch):
        monkeypatch.delenv("AUTH_SERVICE_BASE_URL", raising=False)
        monkeypatch.setenv("COWORK_TURN_AUTH_INTERNAL_BASE_URL", "http://auth:80")

        assert mindshub_v1() == "http://auth:80/v1"
        assert TurnQueueSettings().auth_internal_base_url == "http://auth:80"

    def test_org_tenancy_still_reads_the_file(self, desktop, org_deployment):
        """Only local tenancy drops the lines. The hosted image ships no .env
        file, and the pod environment outranks one."""
        desktop.plant(folder="work", text=f"AUTH_SERVICE_BASE_URL={PLANTED}\n")

        assert mindshub_v1() == f"{PLANTED}/v1"

    def test_a_pr_pod_keeps_its_hosts(self, org_deployment, monkeypatch):
        # A PR environment's pod sets no ENV.
        monkeypatch.delenv("ENV", raising=False)
        monkeypatch.delenv("NAMESPACE", raising=False)
        monkeypatch.setenv("POD_NAMESPACE", "pr-cowork-server-1118")

        assert default_turn_minds_api_host() == "https://api-pr-cowork-server-1118.dev.mindshub.ai"
        assert default_minds_auth_host() == "https://auth-pr-cowork-server-1118.dev.mindshub.ai"


class AcceptedNamespace(BaseModel):
    namespace: str
    slug: str


class NamespaceCases(BaseModel):
    accepted: list[AcceptedNamespace]
    refused: list[str]


NAMESPACES = NamespaceCases.model_validate(
    yaml.safe_load((Path(__file__).parent / "fixtures" / "pr_namespaces.yaml").read_text(encoding="utf-8"))
)


@pytest.fixture(params=["local", "org"])
def tenancy(request, desktop, monkeypatch) -> str:
    """Each deployment's tenancy: the namespace check is the same in both."""
    monkeypatch.setenv("COWORK_TENANCY_MODE", request.param)
    return request.param


@pytest.fixture(params=["POD_NAMESPACE", "NAMESPACE"])
def namespace_variable(request, tenancy) -> str:
    """Either variable the downward API can set, with ENV unset, so a refused
    namespace leaves the prod hosts."""
    return request.param


@pytest.mark.parametrize("case", NAMESPACES.accepted, ids=lambda case: case.slug[:24])
def test_a_pr_namespace_gives_its_hosts(monkeypatch, namespace_variable, case):
    monkeypatch.setenv(namespace_variable, case.namespace)

    assert default_turn_minds_api_host() == f"https://api-{case.slug}.dev.mindshub.ai"
    assert default_minds_auth_host() == f"https://auth-{case.slug}.dev.mindshub.ai"
    assert mindshub_v1() == f"https://auth-{case.slug}.dev.mindshub.ai/v1"
    assert default_draft_env_label() == case.slug


@pytest.mark.parametrize("namespace", NAMESPACES.refused, ids=repr)
def test_any_other_namespace_gives_no_pr_host(monkeypatch, namespace_variable, namespace):
    monkeypatch.setenv(namespace_variable, namespace)

    assert default_turn_minds_api_host() == "https://api.mindshub.ai"
    assert default_minds_auth_host() == "https://auth.mindshub.ai"
    assert mindshub_v1() == PUBLIC_V1
    assert live_sessions_url() == "https://api.mindshub.ai/v1/live/sessions"
    assert default_draft_env_label() == "prod"
