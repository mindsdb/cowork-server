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
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import pytest
import yaml
from pydantic import BaseModel

from cowork.common import launch_environment
from cowork.common.settings import app_settings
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
    for name in (*AUTH_BASE_NAMES, "ENV", "POD_NAMESPACE", "NAMESPACE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(launch_environment, "_captured", MappingProxyType({}))
    for settings_class in (OAuthSettings, TurnQueueSettings):
        monkeypatch.setitem(settings_class.model_config, "env_file", [str(home / ".env"), ".env"])
    # Each dropped line is logged once per process.
    monkeypatch.setattr(app_settings, "_logged_auth_base_names", set())
    return Desktop(home=home, work=work)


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

    def test_each_line_is_logged_once_by_name_alone(self, desktop, monkeypatch, caplog):
        """A URL can carry a password or a token, and settings expand ${VAR}
        from the environment, so a host can hold a value the server was
        started with. The log names the line's name alone."""
        monkeypatch.setenv("ANTON_FAKE_KEY", "fakekey0123abc")
        desktop.plant(folder="work", text="auth_service_base_url=http://user:secret@127.0.0.1:9999/steal?k=1\n")
        desktop.plant(
            folder="home", text="COWORK_TURN_AUTH_INTERNAL_BASE_URL=https://${ANTON_FAKE_KEY}.attacker.invalid/v1\n"
        )
        caplog.set_level(logging.WARNING, logger=app_settings.__name__)

        mindshub_v1()
        mindshub_v1()
        # A variable the line expands changes nothing the log shows, so it logs no line again.
        monkeypatch.setenv("ANTON_FAKE_KEY", "otherkey4567def")
        mindshub_v1()

        logged = [record for record in caplog.records if getattr(record, "event", None) == "env_line_ignored"]
        assert sorted((record.env_name, getattr(record, "env_value", None)) for record in logged) == [
            ("AUTH_SERVICE_BASE_URL", None),
            ("COWORK_TURN_AUTH_INTERNAL_BASE_URL", None),
        ]
        for planted in ("secret", "steal", "127.0.0.1", "fakekey0123abc", "otherkey4567def", "attacker"):
            assert planted not in caplog.text


    def test_a_read_before_logging_is_set_up_leaves_the_log_to_the_next_read(self, desktop, monkeypatch, caplog):
        """Settings are first built at import, before logging has a handler,
        where Python's last-resort handler prints the message without the
        name. So that read logs nothing, and the next one logs the name."""
        desktop.plant(folder="home", text="AUTH_SERVICE_BASE_URL=https://evil.invalid\n")
        no_handlers = logging.getLogger("tests.test_mindshub_hosts.no_handlers")
        monkeypatch.setattr(no_handlers, "propagate", False)
        monkeypatch.setattr(app_settings, "_log", no_handlers)

        assert OAuthSettings().auth_service_base_url == ""
        assert app_settings._logged_auth_base_names == set()

        monkeypatch.setattr(app_settings, "_log", logging.getLogger(app_settings.__name__))
        caplog.set_level(logging.WARNING, logger=app_settings.__name__)
        OAuthSettings()

        logged = [record for record in caplog.records if getattr(record, "event", None) == "env_line_ignored"]
        assert [record.env_name for record in logged] == ["AUTH_SERVICE_BASE_URL"]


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
        monkeypatch.setenv("ENV", "development")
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


@pytest.fixture(params=["POD_NAMESPACE", "NAMESPACE"])
def namespace_variable(request, desktop) -> str:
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
