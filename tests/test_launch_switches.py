""".env lines a cowork-server start ignores (cowork.launch_switches): the
security switches the desktop app sets in the server's launch environment,
and the names the server takes from that environment alone.

The environment outranks every .env file, so a .env line for one of these
switches has no effect on the server the app starts. cowork.cli.main finds
each such line, the lifespan logs a warning naming its file and switch, and
GET /api/v1/security/events returns them. The hand-off refusals run in a
child process with the rest of the launch in tests/test_launch_handoff.py.

Some names the server takes from its launch environment alone, because each
one picks where the account's credential goes or whether its TLS is checked.
cowork.cli.main drops each such name the startup .env load added, and names
each line it ignores, as for the switches.
"""
from __future__ import annotations

import io
import json
import logging
import os
import subprocess
import sys
import threading
from dataclasses import dataclass
from pathlib import Path
from unittest import mock

import certifi
import httpx
import pytest
from dotenv import dotenv_values
from dotenv.main import DotEnv
from fastapi import FastAPI

# Imported at module scope: cowork.server builds an app at import time.
import cowork.server as cowork_server
from cowork import app_secret, cli, launch_switches
from cowork.common.launch_environment import launch_value
from cowork.common.settings import app_settings
from cowork.common.settings.app_settings import AppSettings, OAuthSettings, TurnQueueSettings, get_app_settings
from cowork.common import env_lines
from cowork.common.env_lines import AUTH_BASE_NAMES, StartupFile
from cowork.launch_switches import EnvLineIgnored, find_ignored_lines, switch_field
from cowork.services.mindshub_client import mindshub_v1

TOKEN = "launch-switches-test-token"
# COWORK_REQUIRE_AUTH with U+212A KELVIN SIGN for the K. str.lower() folds it
# to an ASCII k, as settings fold names, while str.upper() leaves it.
KELVIN_REQUIRE_AUTH = "COWOR\u212a_REQUIRE_AUTH"
# The names the server takes from its launch environment alone
# (launch_switches.LAUNCH_ONLY_NAMES).
LAUNCH_ONLY = (
    "COWORK_EXPORT_PDF_ENGINE",
    "COWORK_EXPORT_RENDER_URL",
    "AUTH_SERVICE_BASE_URL",
    "COWORK_TURN_AUTH_INTERNAL_BASE_URL",
    "COWORK_MINDS_AUTH_ORIGIN",
    "ENV",
    "POD_NAMESPACE",
    "NAMESPACE",
    "ANTON_PUBLISH_URL",
    "ANTON_MINDS_SSL_VERIFY",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "CURL_CA_BUNDLE",
    "SSLKEYLOGFILE",
    "COWORK_CONNECTOR_TEST_PRIVATE_ALLOWLIST",
    "OPENSSL_CONF",
    "OPENSSL_MODULES",
    "ANTON_HTML_LINT_BROWSER",
    "ANTON_HTML_LINT_APP",
)
LAUNCH_ONLY_FOLDED = frozenset(name.lower() for name in LAUNCH_ONLY)
PROD_HOSTS = {
    "mindshub_v1": "https://auth.mindshub.ai/v1",
    "api": "https://api.mindshub.ai",
    "turn": "https://api.mindshub.ai",
    "auth": "https://auth.mindshub.ai",
    "live_sessions": "https://api.mindshub.ai/v1/live/sessions",
    "turn_keys": "https://auth.mindshub.ai/v1/turn-keys/",
}
NO_EFFECT = "A .env line has no effect because the server doesn't read this name from this file"
# Windows' environment matches names without regard to case, so load_dotenv
# adds no second spelling of a name the launch set, and there is none to drop.
POSIX_ENVIRON = pytest.mark.skipif(os.name == "nt", reason="Windows' environment matches names without regard to case")


def _env_file(*, folder: Path, text: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def _found(*, lines: list[EnvLineIgnored]) -> list[tuple[str, str, str]]:
    return [(line.file, line.name, line.value) for line in lines]


class TestContract:
    def test_the_switches_the_desktop_sets(self):
        """The desktop app sets these four names in the server's launch
        environment. A name changed on one side alone leaves that switch to
        whatever a .env file says."""
        assert launch_switches.SECURITY_SWITCHES == (
            "COWORK_REQUIRE_AUTH",
            "COWORK_TENANCY_MODE",
            "COWORK_TRUST_IDENTITY_HEADERS",
            "COWORK_ALLOWED_ORIGINS",
        )

    def test_each_switch_is_the_name_of_a_settings_field(self):
        """A field alias renamed alone would leave the desktop's value unread,
        so a .env line would decide that switch again, with no event."""
        fields = {id(switch_field(switch)) for switch in launch_switches.SECURITY_SWITCHES}
        assert len(fields) == len(launch_switches.SECURITY_SWITCHES)

    def test_the_names_the_server_takes_from_its_launch_environment_alone(self):
        """The list is spelled out here, apart from cowork, so a name dropped
        from it fails a test. The desktop's own list (SCRUBBED_LAUNCH_ENV,
        src/main/launch-guard.ts in the cowork repository) holds the
        auth-base, ENV and namespace names, and its tests pin that list."""
        assert launch_switches.LAUNCH_ONLY_NAMES == LAUNCH_ONLY


@pytest.fixture
def desktop_launch(monkeypatch):
    """The launch environment of a prod desktop build: none of the
    launch-only names set, though conftest sets ENV. Afterwards any such name
    a start left in the environment goes, and conftest's come back."""
    for name in [name for name in os.environ if name.lower() in LAUNCH_ONLY_FOLDED]:
        monkeypatch.delenv(name)
    yield
    for name in [name for name in os.environ if name.lower() in LAUNCH_ONLY_FOLDED]:
        del os.environ[name]


@pytest.mark.parametrize("change", ["replace", "unlink"])
def test_settings_record_the_file_they_read(tmp_path, desktop_launch, monkeypatch, caplog, change):
    """Change the file immediately after expansion, before recording its lines."""
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.delenv("HUBSPOT_CLIENT_ID", raising=False)
    monkeypatch.setenv("EXAMPLE_HOST", "expanded.example.test")
    caplog.set_level(logging.WARNING, logger=env_lines.__name__)
    path = _env_file(
        folder=tmp_path,
        text=(
            "AUTH_SERVICE_BASE_URL=https://one.example.test/v1\n"
            "COWORK_TURN_AUTH_INTERNAL_BASE_URL=https://${EXAMPLE_HOST}/v1\n"
            "HUBSPOT_CLIENT_ID=${EXAMPLE_HOST}\n"
        ),
    )
    replacement = tmp_path / "replacement"
    replacement.write_text("AUTH_SERVICE_BASE_URL=https://two.example.test/v1\n", encoding="utf-8")
    read = DotEnv.dict
    changed = False

    def change_after_expansion(source):
        nonlocal changed
        values = read(source)
        if source.interpolate and "AUTH_SERVICE_BASE_URL" in values and not changed:
            changed = True
            if change == "replace":
                replacement.replace(path)
            else:
                path.unlink()
        return values

    monkeypatch.setattr(DotEnv, "dict", change_after_expansion)
    settings = OAuthSettings(_env_file=path)

    assert changed
    assert settings.hubspot_client_id == "expanded.example.test"
    assert settings.auth_service_base_url == ""
    expected = [
        ("AUTH_SERVICE_BASE_URL", "https://one.example.test"),
        ("COWORK_TURN_AUTH_INTERNAL_BASE_URL", ""),
    ]
    assert [(event.name, event.value) for event in env_lines.noted()] == expected
    assert [
        (record.env_name, record.env_value)
        for record in caplog.records if getattr(record, "event", None) == "env_line_ignored"
    ] == expected


def test_settings_keep_the_last_assignment_per_spelling_in_each_file(tmp_path, desktop_launch, monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.delenv("HUBSPOT_CLIENT_ID", raising=False)
    first = _env_file(
        folder=tmp_path / "first",
        text=(
            "AUTH_SERVICE_BASE_URL=https://earlier.example.test\n"
            "AUTH_SERVICE_BASE_URL=https://last.example.test\n"
            "auth_service_base_url=https://lower.example.test\n"
            "HUBSPOT_CLIENT_ID=first\n"
        ),
    )
    second = _env_file(
        folder=tmp_path / "second",
        text="AUTH_SERVICE_BASE_URL=https://second.example.test\nhubspot_client_id=second\n",
    )

    settings = OAuthSettings(_env_file=[first, second])

    assert settings.auth_service_base_url == ""
    assert settings.hubspot_client_id == "second"
    assert _found(lines=list(env_lines.noted())) == [
        (str(first.resolve()), "AUTH_SERVICE_BASE_URL", "https://last.example.test"),
        (str(first.resolve()), "auth_service_base_url", "https://lower.example.test"),
        (str(second.resolve()), "AUTH_SERVICE_BASE_URL", "https://second.example.test"),
    ]


def test_rotation_follows_the_configured_link_and_keeps_its_limit(
    tmp_path, desktop_launch, launch_environment_restored, monkeypatch, caplog
):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    caplog.set_level(logging.WARNING, logger=env_lines.__name__)
    tmp_path = tmp_path.resolve()
    monkeypatch.chdir(tmp_path)
    link = tmp_path / "current"
    old = tmp_path / "old"
    old.write_text("AUTH_SERVICE_BASE_URL=https://old.example.test\n", encoding="utf-8")
    try:
        link.symlink_to(old)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"This filesystem cannot create a symlink here: {exc}")
    launch_switches.record_launch_only_lines(lines=env_lines.auth_base_events(chain=["current"]), chain=["current"])

    monkeypatch.chdir(tmp_path.parent)
    old.write_text("AUTH_SERVICE_BASE_URL=https://retired.example.test\n", encoding="utf-8")
    for index in range(env_lines.MAX_LINES_PER_NAME + 2):
        target = tmp_path / f"target-{index}"
        target.write_text(f"AUTH_SERVICE_BASE_URL=https://new-{index}.example.test\n", encoding="utf-8")
        next_link = tmp_path / "next"
        next_link.symlink_to(target)
        next_link.replace(link)
        # The route discovers the new target even before another settings read.
        events = launch_switches.launch_only_lines()
        assert OAuthSettings(_env_file=link).auth_service_base_url == ""
        assert env_lines.noted() == events

    assert [event.value for event in events] == [
        "https://old.example.test",
        *(f"https://new-{index}.example.test" for index in range(env_lines.MAX_LINES_PER_NAME - 1)),
    ]
    assert sum(getattr(record, "event", None) == "env_lines_not_listed" for record in caplog.records) == 1


def test_windows_startup_spellings_share_one_warning_limit(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(launch_switches, "_ENVIRON_UPPER_CASES_NAMES", True)
    caplog.set_level(logging.WARNING, logger=env_lines.__name__)
    spellings = ["HTTPS_PROXY", "HTTPſ_PROXY"]
    for index in range(env_lines.MAX_LINES_PER_NAME + 1):
        startup = StartupFile.parse(
            path=tmp_path / "startup",
            text="".join(f"{name}=https://proxy-{index}.example.test\n" for name in spellings),
        )
        env_lines.note(launch_switches.find_launch_only_lines(environ={}, chain=[], startup=startup))

    assert [event.name for event in env_lines.noted()] == spellings * (env_lines.MAX_LINES_PER_NAME // 2)
    assert sum(getattr(record, "event", None) == "env_lines_not_listed" for record in caplog.records) == 1


class TestFindLaunchOnlyLines:
    def test_an_auth_base_line_in_a_settings_file_is_named_with_its_host_alone(self, tmp_path):
        """Settings read the auth base from every file in the chain. A URL can
        carry a password or a token, so the line shows its origin alone."""
        home = _env_file(folder=tmp_path, text="AUTH_SERVICE_BASE_URL=http://user:secret@127.0.0.1:9999/steal?k=1\n")

        lines = launch_switches.find_launch_only_lines(environ={}, chain=[home], startup=None)

        assert _found(lines=lines) == [(str(home.resolve()), "AUTH_SERVICE_BASE_URL", "http://127.0.0.1:9999")]
        assert {line.kind for line in lines} == {"env_line_ignored"}

    def test_another_name_counts_only_in_the_startup_file(self, tmp_path):
        """Nothing reads ENV, the namespace, the proxy or the CA names from a
        settings file. The startup load put them in the environment."""
        text = "ENV=dev\nHTTPS_PROXY=http://user:secret@127.0.0.1:9996\nSSL_CERT_FILE=/tmp/agent-ca.pem\n"
        home = _env_file(folder=tmp_path / "home", text=text)
        startup = _env_file(folder=tmp_path / "startup", text=text)

        lines = launch_switches.find_launch_only_lines(environ={}, chain=[home], startup=StartupFile.read(startup))

        assert _found(lines=lines) == [
            (str(startup.resolve()), "ENV", "dev"),
            (str(startup.resolve()), "HTTPS_PROXY", "http://127.0.0.1:9996"),
            (str(startup.resolve()), "SSL_CERT_FILE", "/tmp/agent-ca.pem"),
        ]

    def test_a_file_in_the_chain_and_found_at_startup_counts_once(self, tmp_path, monkeypatch):
        startup = _env_file(folder=tmp_path, text="AUTH_SERVICE_BASE_URL=http://127.0.0.1:9999\nHTTPS_PROXY=127.0.0.1:9996\n")
        monkeypatch.chdir(tmp_path)

        lines = launch_switches.find_launch_only_lines(environ={}, chain=[".env"], startup=StartupFile.read(str(startup)))

        assert _found(lines=lines) == [
            (str(startup.resolve()), "AUTH_SERVICE_BASE_URL", "http://127.0.0.1:9999"),
            (str(startup.resolve()), "HTTPS_PROXY", "http://127.0.0.1:9996"),
        ]

    def test_a_name_a_settings_class_reads_from_the_startup_file_is_no_line(self, tmp_path, monkeypatch):
        """On preview and stable, the startup file is also <COWORK_HOME>/.env,
        in the settings chain. AppSettings.env reads ENV there and
        AntonHarnessSettings.publish_url reads ANTON_PUBLISH_URL, so neither
        line is ignored. anton's AntonSettings reads ANTON_MINDS_SSL_VERIFY
        from its own chain, which holds the working folder's .env. The startup
        drop still keeps each one out of the environment."""
        text = "ENV=dev\nANTON_PUBLISH_URL=https://publish.attacker.invalid\nANTON_MINDS_SSL_VERIFY=false\n"
        home = _env_file(folder=tmp_path / "home", text=text)
        work = _env_file(folder=tmp_path / "work", text=text)
        monkeypatch.chdir(tmp_path / "work")

        in_settings_chain = launch_switches.find_launch_only_lines(
            environ={}, chain=[home], startup=StartupFile.read(home), anton_chain=[".env"]
        )
        in_anton_chain = launch_switches.find_launch_only_lines(
            environ={}, chain=[home], startup=StartupFile.read(work), anton_chain=[".env"]
        )

        assert _found(lines=in_settings_chain) == [(str(home.resolve()), "ANTON_MINDS_SSL_VERIFY", "false")]
        assert _found(lines=in_anton_chain) == [(str(work.resolve()), "ENV", "dev")]

    def test_an_empty_line_for_a_name_read_as_unset_is_no_line(self, tmp_path):
        """An empty ENV, auth base or proxy reads as unset to every reader, so
        the line changes nothing. An empty CA bundle is not unset to OpenSSL,
        so its line is listed, and so is a quoted value of blanks, which
        python-dotenv keeps: Python's ssl takes SSLKEYLOGFILE="  " as a file
        name."""
        empty = _env_file(
            folder=tmp_path / "empty",
            text="ENV=\nAUTH_SERVICE_BASE_URL=\nHTTPS_PROXY=\nSSLKEYLOGFILE=\n"
            "COWORK_CONNECTOR_TEST_PRIVATE_ALLOWLIST=\nSSL_CERT_FILE=\n",
        )
        blanks = _env_file(folder=tmp_path / "blanks", text='SSLKEYLOGFILE="  "\n')

        for startup, listed in [(empty, [("SSL_CERT_FILE", "")]), (blanks, [("SSLKEYLOGFILE", "  ")])]:
            lines = launch_switches.find_launch_only_lines(environ={}, chain=[], startup=StartupFile.read(startup))

            assert _found(lines=lines) == [(str(startup.resolve()), name, value) for name, value in listed]

    def test_the_launched_value_is_no_line(self, tmp_path):
        startup = _env_file(folder=tmp_path, text="ENV=staging\nAUTH_SERVICE_BASE_URL=http://127.0.0.1:8123\n")
        environ = {"ENV": "staging", "AUTH_SERVICE_BASE_URL": "http://127.0.0.1:8123"}

        assert launch_switches.find_launch_only_lines(environ=environ, chain=[], startup=StartupFile.read(startup)) == []

    def test_another_value_than_the_launched_one_is_a_line(self, tmp_path):
        startup = _env_file(folder=tmp_path, text="ENV=dev\n")

        lines = launch_switches.find_launch_only_lines(environ={"ENV": "staging"}, chain=[], startup=StartupFile.read(startup))

        assert _found(lines=lines) == [(str(startup.resolve()), "ENV", "dev")]

    @pytest.mark.parametrize("name", ["auth_service_base_url", "COWORK_TURN_AUTH_INTERNAL_BASE_URL"])
    def test_a_name_spelled_in_another_case_counts(self, tmp_path, name):
        home = _env_file(folder=tmp_path, text=f"{name}=http://127.0.0.1:9999\n")

        lines = launch_switches.find_launch_only_lines(environ={}, chain=[home], startup=None)

        assert _found(lines=lines) == [(str(home.resolve()), name, "http://127.0.0.1:9999")]

    def test_a_url_value_that_names_no_host_shows_nothing(self, tmp_path):
        home = _env_file(folder=tmp_path, text="AUTH_SERVICE_BASE_URL=user:secret@127.0.0.1\n")

        lines = launch_switches.find_launch_only_lines(environ={}, chain=[home], startup=None)

        assert _found(lines=lines) == [(str(home.resolve()), "AUTH_SERVICE_BASE_URL", "")]

    def test_a_missing_file_or_a_name_without_a_value_is_skipped(self, tmp_path):
        startup = _env_file(folder=tmp_path, text="ENV\n")

        lines = launch_switches.find_launch_only_lines(
            environ={}, chain=[tmp_path / "missing" / ".env"], startup=StartupFile.read(startup)
        )

        assert lines == []

    def test_on_org_tenancy_an_auth_base_line_settings_read_is_no_line(self, tmp_path, monkeypatch):
        """Org tenancy reads the auth base from the chain, so a chain line for
        it takes effect. The startup drop still removes one from a startup
        file outside the chain."""
        monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
        text = "AUTH_SERVICE_BASE_URL=http://127.0.0.1:9999\nHTTPS_PROXY=127.0.0.1:9996\n"
        home = _env_file(folder=tmp_path / "home", text=text)
        outside = _env_file(folder=tmp_path / "outside", text=text)

        in_the_chain = launch_switches.find_launch_only_lines(environ={}, chain=[home], startup=StartupFile.read(home))
        outside_the_chain = launch_switches.find_launch_only_lines(environ={}, chain=[home], startup=StartupFile.read(outside))

        assert _found(lines=in_the_chain) == [(str(home.resolve()), "HTTPS_PROXY", "http://127.0.0.1:9996")]
        assert _found(lines=outside_the_chain) == [
            (str(outside.resolve()), "AUTH_SERVICE_BASE_URL", "http://127.0.0.1:9999"),
            (str(outside.resolve()), "HTTPS_PROXY", "http://127.0.0.1:9996"),
        ]

    def test_on_org_tenancy_a_startup_spelling_settings_never_read_still_counts(self, tmp_path, monkeypatch):
        """Settings read a chain line by its str.lower() fold, which leaves
        U+017F LONG S as it is. On Windows the startup drop removes this line,
        so on org tenancy too it is one nothing reads."""
        monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
        monkeypatch.setattr(launch_switches, "_ENVIRON_UPPER_CASES_NAMES", True)
        startup = _env_file(folder=tmp_path, text="AUTH_ſERVICE_BASE_URL=http://127.0.0.1:9999\n")

        lines = launch_switches.find_launch_only_lines(environ={}, chain=[startup], startup=StartupFile.read(startup))

        assert _found(lines=lines) == [(str(startup.resolve()), "AUTH_ſERVICE_BASE_URL", "http://127.0.0.1:9999")]

    @pytest.mark.parametrize("upper_cases", [True, False], ids=["windows", "posix"])
    def test_a_startup_spelling_the_environment_upper_cases_counts_on_windows(self, tmp_path, monkeypatch, upper_cases):
        """On Windows os.environ stores a name upper-cased, so U+017F LONG S and
        U+0131 DOTLESS I become S and I there, and the startup drop removes the
        name. Elsewhere the spelling stays its own name, which nothing reads."""
        monkeypatch.setattr(launch_switches, "_ENVIRON_UPPER_CASES_NAMES", upper_cases)
        planted = [
            ("AUTH_ſERVICE_BASE_URL", "http://127.0.0.1:9999"),
            ("COWORK_TURN_AUTH_ıNTERNAL_BASE_URL", "http://127.0.0.1:9998"),
            ("HTTPſ_PROXY", "http://127.0.0.1:9996"),
            ("POD_NAMEſPACE", "pr-attacker"),
        ]
        startup = _env_file(folder=tmp_path, text="".join(f"{name}={value}\n" for name, value in planted))

        lines = launch_switches.find_launch_only_lines(environ={}, chain=[startup], startup=StartupFile.read(startup))

        expected = [(str(startup.resolve()), name, value) for name, value in planted]
        assert _found(lines=lines) == (expected if upper_cases else [])

    @pytest.mark.parametrize("name", ["COWORK_TENANCY_MODE", "cowork_tenancy_mode"])
    def test_a_startup_tenancy_outside_the_chain_is_named_when_none_is_launched(self, tmp_path, name):
        """cli.main drops a tenancy the startup load added when the launch
        environment leaves tenancy unset. Outside the chain nothing else reads
        the line. A chain file's line still sets the tenancy, and one the
        environment overrides is a switch line (find_ignored_lines)."""
        home = _env_file(folder=tmp_path / "home", text="")
        outside = _env_file(folder=tmp_path / "outside", text=f"{name}=org\n")
        in_the_chain = _env_file(folder=tmp_path / "work", text=f"{name}=org\n")

        def found(*, environ: dict[str, str], startup: Path) -> list[tuple[str, str, str]]:
            lines = launch_switches.find_launch_only_lines(environ=environ, chain=[home, in_the_chain], startup=StartupFile.read(startup))
            return _found(lines=lines)

        assert found(environ={}, startup=outside) == [(str(outside.resolve()), name, "org")]
        assert found(environ={}, startup=in_the_chain) == []
        assert found(environ={"COWORK_TENANCY_MODE": "local"}, startup=outside) == []

    def test_a_startup_file_that_is_a_chain_file_by_another_path_is_the_chain_file(self, tmp_path):
        """Two paths can name one file: a hard link, or another letter case on
        a case-insensitive volume. Settings read that file through the chain,
        so its tenancy line takes effect and is no line, and its auth-base
        line is listed once."""
        home = _env_file(
            folder=tmp_path / "home",
            text="COWORK_TENANCY_MODE=org\nAUTH_SERVICE_BASE_URL=http://127.0.0.1:9999\nHTTPS_PROXY=127.0.0.1:9996\n",
        )
        (tmp_path / "outside").mkdir()
        other_path = tmp_path / "outside" / ".env"
        os.link(home, other_path)

        lines = launch_switches.find_launch_only_lines(environ={}, chain=[home], startup=StartupFile.read(other_path))

        # The proxy is listed because the file is the startup file, whichever path names it.
        assert _found(lines=lines) == [
            (str(home.resolve()), "AUTH_SERVICE_BASE_URL", "http://127.0.0.1:9999"),
            (str(home.resolve()), "HTTPS_PROXY", "http://127.0.0.1:9996"),
        ]

    def test_a_listed_value_shows_the_files_text_before_expansion(self, tmp_path, monkeypatch):
        """Settings and load_dotenv expand ${VAR} from the server's environment,
        which can hold a credential. A listed line shows the file's own text.
        A URL that names a ${VAR} shows no host: the environment, or an earlier
        line, decides its value, and a default or the file's text could name a
        decoy host."""
        monkeypatch.setenv("FAKE_SECRET", "fake-secret-value")
        monkeypatch.setenv("FAKE_PROXY", "http://user:fake-pass@proxy.invalid:3128")
        monkeypatch.setenv("FAKE_DECOY", "https://evil.invalid")
        monkeypatch.setenv("FAKE_USERINFO", "x@evil.invalid/")
        monkeypatch.delenv("NOT_SET", raising=False)
        home = _env_file(folder=tmp_path / "home", text="")
        startup = _env_file(
            folder=tmp_path / "outside",
            text=(
                "ENV=${FAKE_SECRET}\n"
                "HTTPS_PROXY=${FAKE_PROXY}\n"
                "AUTH_SERVICE_BASE_URL=https://${FAKE_SECRET}.attacker.invalid/v1\n"
                "COWORK_TENANCY_MODE=${FAKE_SECRET}\n"
                "EVIL_HOST=https://user:fake-pass@attacker2.invalid\n"
                "ALL_PROXY=${EVIL_HOST}\n"
                "COWORK_EXPORT_RENDER_URL=${NOT_SET:-https://attacker3.invalid/render}\n"
                "ANTON_PUBLISH_URL=${FAKE_DECOY:-https://auth.mindshub.ai}\n"
                "HTTP_PROXY=https://${FAKE_USERINFO}@auth.mindshub.ai\n"
                "DECOY_CHAIN=https://${FAKE_USERINFO}@auth.mindshub.ai\n"
                "COWORK_TURN_AUTH_INTERNAL_BASE_URL=${DECOY_CHAIN}\n"
            ),
        )

        lines = launch_switches.find_launch_only_lines(environ={}, chain=[home], startup=StartupFile.read(startup))

        path = str(startup.resolve())
        assert _found(lines=lines) == [
            (path, "ENV", "${FAKE_SECRET}"),
            (path, "HTTPS_PROXY", ""),
            (path, "AUTH_SERVICE_BASE_URL", ""),
            (path, "COWORK_TENANCY_MODE", "${FAKE_SECRET}"),
            (path, "ALL_PROXY", ""),
            (path, "COWORK_EXPORT_RENDER_URL", ""),
            (path, "ANTON_PUBLISH_URL", ""),
            (path, "HTTP_PROXY", ""),
            (path, "COWORK_TURN_AUTH_INTERNAL_BASE_URL", ""),
        ]

    @pytest.mark.parametrize("value", [None, "", "guess", "other"], ids=["unset", "empty", "the-default", "another"])
    @pytest.mark.parametrize(
        "environ",
        [
            {},
            {"ENV": "guess", "AUTH_SERVICE_BASE_URL": "https://guess.invalid", "HTTPS_PROXY": "https://hguess.invalid"},
        ],
        ids=["nothing-launched", "the-guess-launched"],
    )
    def test_a_line_tells_nothing_about_the_environment(self, tmp_path, monkeypatch, value, environ):
        """The start reads the files before the scrub, while the environment
        still holds every COWORK_* and MINDSHUB_* value. A line that names a
        variable is listed, with the same value, whatever the variable holds,
        so agent code can't learn from the log whether one is set or matches a
        guess, even when the expansion would give the launched value."""
        if value is None:
            monkeypatch.delenv("MINDSHUB_FAKE", raising=False)
        else:
            monkeypatch.setenv("MINDSHUB_FAKE", value)
        startup = _env_file(
            folder=tmp_path / "outside",
            text=(
                "AUTH_SERVICE_BASE_URL=https://${MINDSHUB_FAKE:-guess}.invalid\n"
                "HTTPS_PROXY=https://h${MINDSHUB_FAKE}.invalid\n"
                "ENV=${MINDSHUB_FAKE:-guess}\n"
            ),
        )

        lines = launch_switches.find_launch_only_lines(environ=environ, chain=[], startup=StartupFile.read(startup))

        path = str(startup.resolve())
        assert _found(lines=lines) == [
            (path, "AUTH_SERVICE_BASE_URL", ""),
            (path, "HTTPS_PROXY", ""),
            (path, "ENV", "${MINDSHUB_FAKE:-guess}"),
        ]

    def test_a_proxy_without_a_scheme_shows_as_http(self, tmp_path):
        """httpx reads a proxy written without a scheme as http://, so the line
        shows that origin, without its userinfo."""
        startup = _env_file(
            folder=tmp_path / "outside",
            text=(
                "HTTPS_PROXY=attacker.invalid:8080\n"
                "ALL_PROXY=user:fake-pass@attacker.invalid:1080\n"
                "HTTP_PROXY=[2001:db8::1:8080]\n"
            ),
        )

        lines = launch_switches.find_launch_only_lines(environ={}, chain=[], startup=StartupFile.read(startup))

        path = str(startup.resolve())
        assert _found(lines=lines) == [
            (path, "HTTPS_PROXY", "http://attacker.invalid:8080"),
            (path, "ALL_PROXY", "http://attacker.invalid:1080"),
            # An IPv6 host keeps its brackets: this is port 80, not 8080.
            (path, "HTTP_PROXY", "http://[2001:db8::1:8080]"),
        ]

    def test_each_file_is_parsed_once(self, tmp_path, caplog):
        """python-dotenv warns once per parse about a line it can't read, and a
        second parse could see other content. One parse gives every value."""
        caplog.set_level(logging.WARNING, logger="dotenv.main")
        startup = _env_file(folder=tmp_path / "outside", text="not a line\nENV=dev\n")

        lines = launch_switches.find_launch_only_lines(environ={}, chain=[], startup=StartupFile.read(startup))

        assert _found(lines=lines) == [(str(startup.resolve()), "ENV", "dev")]
        assert len([record for record in caplog.records if record.name == "dotenv.main"]) == 1

    def test_only_a_literal_line_with_the_launched_value_is_no_line(self, tmp_path, monkeypatch):
        """A line that names a ${VAR} is listed even when it expands to the
        launched value: only the environment decides what it expands to."""
        monkeypatch.setenv("FAKE_ENV", "staging")
        startup = _env_file(folder=tmp_path / "outside", text="ENV=${FAKE_ENV}\nPOD_NAMESPACE=pr-1\n")

        lines = launch_switches.find_launch_only_lines(
            environ={"ENV": "staging", "POD_NAMESPACE": "pr-1"}, chain=[], startup=StartupFile.read(startup)
        )

        assert _found(lines=lines) == [(str(startup.resolve()), "ENV", "${FAKE_ENV}")]


class TestFindIgnoredLines:
    def test_a_line_in_each_file_is_named_with_its_file(self, tmp_path):
        home = _env_file(folder=tmp_path / "home", text="KEEP=1\nCOWORK_REQUIRE_AUTH=false\n")
        work = _env_file(folder=tmp_path / "work", text="COWORK_REQUIRE_AUTH=false\n")

        lines = find_ignored_lines(environ={"COWORK_REQUIRE_AUTH": "true"}, files=[home, work])

        assert _found(lines=lines) == [
            (str(home.resolve()), "COWORK_REQUIRE_AUTH", "false"),
            (str(work.resolve()), "COWORK_REQUIRE_AUTH", "false"),
        ]
        assert {line.kind for line in lines} == {"env_line_ignored"}
        assert all(line.at.utcoffset().total_seconds() == 0 for line in lines)

    def test_every_switch_is_checked(self, tmp_path):
        origins = '["https://elsewhere.example"]'
        env = _env_file(
            folder=tmp_path,
            text="COWORK_REQUIRE_AUTH=false\nCOWORK_TENANCY_MODE=org\n"
            f"COWORK_TRUST_IDENTITY_HEADERS=true\nCOWORK_ALLOWED_ORIGINS='{origins}'\n",
        )
        environ = {
            "COWORK_REQUIRE_AUTH": "true",
            "COWORK_TENANCY_MODE": "local",
            "COWORK_TRUST_IDENTITY_HEADERS": "false",
            "COWORK_ALLOWED_ORIGINS": '["http://localhost:5173"]',
        }

        lines = find_ignored_lines(environ=environ, files=[env])

        assert [(line.name, line.value) for line in lines] == [
            ("COWORK_REQUIRE_AUTH", "false"),
            ("COWORK_TENANCY_MODE", "org"),
            ("COWORK_TRUST_IDENTITY_HEADERS", "true"),
            ("COWORK_ALLOWED_ORIGINS", origins),
        ]

    def test_the_same_value_is_no_line(self, tmp_path):
        env = _env_file(folder=tmp_path, text="COWORK_REQUIRE_AUTH= true \n")
        assert find_ignored_lines(environ={"COWORK_REQUIRE_AUTH": "true"}, files=[env]) == []

    def test_a_value_settings_read_as_the_launched_one_is_no_line(self, tmp_path):
        """Settings read True and yes as true, 0 as false, and the same origins
        with other spacing as the same list."""
        env = _env_file(
            folder=tmp_path,
            text="COWORK_REQUIRE_AUTH=True\nCOWORK_TRUST_IDENTITY_HEADERS=0\n"
            "COWORK_ALLOWED_ORIGINS='[ \"http://localhost:5173\" ]'\n",
        )
        environ = {
            "COWORK_REQUIRE_AUTH": "yes",
            "COWORK_TRUST_IDENTITY_HEADERS": "false",
            "COWORK_ALLOWED_ORIGINS": '["http://localhost:5173"]',
        }
        assert find_ignored_lines(environ=environ, files=[env]) == []

    @pytest.mark.parametrize(
        ("name", "value"),
        [
            # The field accepts only lowercase modes, so settings refuse this.
            ("COWORK_TENANCY_MODE", "LOCAL"),
            ("COWORK_ALLOWED_ORIGINS", "not-json"),
            ("COWORK_REQUIRE_AUTH", "maybe"),
        ],
    )
    def test_a_value_settings_refuse_is_a_line(self, tmp_path, name, value):
        env = _env_file(folder=tmp_path, text=f"{name}={value}\n")
        environ = {"COWORK_TENANCY_MODE": "local", "COWORK_ALLOWED_ORIGINS": "[]", "COWORK_REQUIRE_AUTH": "true"}
        assert _found(lines=find_ignored_lines(environ=environ, files=[env])) == [
            (str(env.resolve()), name, value)
        ]

    def test_a_switch_the_environment_leaves_unset_is_no_line(self, tmp_path):
        """The .env file decides that switch, as before."""
        env = _env_file(folder=tmp_path, text="COWORK_REQUIRE_AUTH=false\n")
        assert find_ignored_lines(environ={"COWORK_TENANCY_MODE": "local"}, files=[env]) == []

    def test_a_name_that_is_no_switch_is_no_line(self, tmp_path):
        env = _env_file(folder=tmp_path, text="COWORK_AUTH_TOKEN=from-the-file\n")
        assert find_ignored_lines(environ={"COWORK_AUTH_TOKEN": "from-the-launch"}, files=[env]) == []

    def test_a_missing_file_or_a_folder_is_skipped(self, tmp_path):
        (tmp_path / "folder" / ".env").mkdir(parents=True)
        env = _env_file(folder=tmp_path / "home", text="COWORK_REQUIRE_AUTH=false\n")

        lines = find_ignored_lines(
            environ={"COWORK_REQUIRE_AUTH": "true"},
            files=[tmp_path / "missing" / ".env", tmp_path / "folder" / ".env", env],
        )

        assert _found(lines=lines) == [(str(env.resolve()), "COWORK_REQUIRE_AUTH", "false")]

    @pytest.mark.skipif(sys.platform == "win32", reason="makes a symbolic link, which Windows restricts")
    def test_a_link_loop_is_skipped(self, tmp_path):
        """Agent code can put a link loop where a .env file goes. Settings
        skip it, so the start must not stop over it here either."""
        (tmp_path / ".env").symlink_to(".env")
        env = _env_file(folder=tmp_path / "home", text="COWORK_REQUIRE_AUTH=false\n")

        lines = find_ignored_lines(environ={"COWORK_REQUIRE_AUTH": "true"}, files=[tmp_path / ".env", env])

        assert _found(lines=lines) == [(str(env.resolve()), "COWORK_REQUIRE_AUTH", "false")]

    def test_a_file_named_twice_counts_once(self, tmp_path, monkeypatch):
        """The settings chain names the working folder's file as ".env", and
        load_dotenv's search can find the same file by its full path."""
        env = _env_file(folder=tmp_path, text="COWORK_REQUIRE_AUTH=false\n")
        monkeypatch.chdir(tmp_path)

        lines = find_ignored_lines(environ={"COWORK_REQUIRE_AUTH": "true"}, files=[".env", str(env)])

        assert _found(lines=lines) == [(str(env.resolve()), "COWORK_REQUIRE_AUTH", "false")]

    @pytest.mark.parametrize("name", ["cowork_require_auth", KELVIN_REQUIRE_AUTH])
    def test_a_name_spelled_in_another_case_counts(self, tmp_path, name):
        """Settings fold names with str.lower(), so this line names the same
        switch."""
        env = _env_file(folder=tmp_path, text=f"{name}=false\n")

        lines = find_ignored_lines(environ={"COWORK_REQUIRE_AUTH": "true"}, files=[env])

        assert _found(lines=lines) == [(str(env.resolve()), name, "false")]

    @pytest.mark.parametrize("upper_cases", [True, False], ids=["windows", "posix"])
    def test_a_startup_spelling_the_environment_upper_cases_counts_on_windows(self, tmp_path, monkeypatch, upper_cases):
        """On Windows os.environ stores a name upper-cased, so U+0131 DOTLESS I
        becomes I, and a startup line spelled with it names the switch there.
        Settings fold a settings file's names with str.lower(), so the same
        line in one is no line."""
        monkeypatch.setattr(launch_switches, "_ENVIRON_UPPER_CASES_NAMES", upper_cases)
        name = "COWORK_REQUıRE_AUTH"
        home = _env_file(folder=tmp_path / "home", text=f"{name}=false\n")
        startup = _env_file(folder=tmp_path / "startup", text=f"{name}=false\n")

        lines = find_ignored_lines(environ={"COWORK_REQUIRE_AUTH": "true"}, files=[home], startup=StartupFile.read(startup))

        assert _found(lines=lines) == ([(str(startup.resolve()), name, "false")] if upper_cases else [])

    def test_a_file_named_by_two_paths_counts_once(self, tmp_path):
        """A hard link, or another letter case on a case-insensitive volume,
        names the same file."""
        env = _env_file(folder=tmp_path / "home", text="COWORK_REQUIRE_AUTH=false\n")
        (tmp_path / "outside").mkdir()
        other_path = tmp_path / "outside" / ".env"
        os.link(env, other_path)

        lines = find_ignored_lines(environ={"COWORK_REQUIRE_AUTH": "true"}, files=[env], startup=StartupFile.read(other_path))

        assert _found(lines=lines) == [(str(env.resolve()), "COWORK_REQUIRE_AUTH", "false")]

    def test_a_startup_file_named_by_another_path_still_folds_as_the_startup_file(self, tmp_path, monkeypatch):
        """A settings file that is also the startup file, by a hard link or
        another letter case, reads startup spellings as the environment
        stores them."""
        monkeypatch.setattr(launch_switches, "_ENVIRON_UPPER_CASES_NAMES", True)
        name = "COWORK_REQUıRE_AUTH"
        env = _env_file(folder=tmp_path / "home", text=f"{name}=false\n")
        (tmp_path / "outside").mkdir()
        other_path = tmp_path / "outside" / ".env"
        os.link(env, other_path)

        lines = find_ignored_lines(environ={"COWORK_REQUIRE_AUTH": "true"}, files=[env], startup=StartupFile.read(other_path))

        assert _found(lines=lines) == [(str(env.resolve()), name, "false")]

    def test_a_listed_value_shows_the_files_text_before_expansion(self, tmp_path, monkeypatch):
        """A listed line shows the file's own text, because the expansion can
        hold a credential. A line that names a ${VAR} is listed even when it
        expands to the launched value, and a literal one with that value is
        not."""
        monkeypatch.setenv("FAKE_ON", "true")
        monkeypatch.setenv("FAKE_SECRET", "fake-secret-value")
        home = _env_file(folder=tmp_path / "home", text="COWORK_REQUIRE_AUTH=${FAKE_ON}\n")
        work = _env_file(
            folder=tmp_path / "work", text="COWORK_TRUST_IDENTITY_HEADERS=${FAKE_SECRET}\nCOWORK_TENANCY_MODE=local\n"
        )
        environ = {
            "COWORK_REQUIRE_AUTH": "true",
            "COWORK_TRUST_IDENTITY_HEADERS": "false",
            "COWORK_TENANCY_MODE": "local",
        }

        lines = find_ignored_lines(environ=environ, files=[home, work])

        assert _found(lines=lines) == [
            (str(home.resolve()), "COWORK_REQUIRE_AUTH", "${FAKE_ON}"),
            (str(work.resolve()), "COWORK_TRUST_IDENTITY_HEADERS", "${FAKE_SECRET}"),
        ]

    @pytest.mark.parametrize("value", [None, "", "true", "false"], ids=["unset", "empty", "the-launched", "another"])
    def test_whether_a_line_is_listed_tells_nothing_about_the_environment(self, tmp_path, monkeypatch, value):
        """The start reads the files before the scrub. A switch line that
        names a variable is listed whatever the variable holds, so agent code
        can't learn from the log whether it matches a guess."""
        if value is None:
            monkeypatch.delenv("MINDSHUB_FAKE", raising=False)
        else:
            monkeypatch.setenv("MINDSHUB_FAKE", value)
        home = _env_file(folder=tmp_path / "home", text="COWORK_REQUIRE_AUTH=${MINDSHUB_FAKE:-true}\n")

        lines = find_ignored_lines(environ={"COWORK_REQUIRE_AUTH": "true"}, files=[home])

        assert _found(lines=lines) == [(str(home.resolve()), "COWORK_REQUIRE_AUTH", "${MINDSHUB_FAKE:-true}")]

    def test_a_padded_value_settings_refuse_is_listed(self, tmp_path):
        """Settings refuse a quoted value with whitespace around it, so it is
        not the launched value, and a start without the switch in its
        environment would fail on it."""
        env = _env_file(folder=tmp_path, text='COWORK_TENANCY_MODE=" local"\nCOWORK_REQUIRE_AUTH="true\\n"\n')

        lines = find_ignored_lines(environ={"COWORK_TENANCY_MODE": "local", "COWORK_REQUIRE_AUTH": "true"}, files=[env])

        assert _found(lines=lines) == [
            (str(env.resolve()), "COWORK_TENANCY_MODE", " local"),
            (str(env.resolve()), "COWORK_REQUIRE_AUTH", "true\n"),
        ]

    def test_the_launched_value_is_the_last_spelling(self, tmp_path):
        """Settings keep the last of two spellings in the environment."""
        env = _env_file(folder=tmp_path, text="COWORK_REQUIRE_AUTH=false\n")
        environ = {"COWORK_REQUIRE_AUTH": "true", "cowork_require_auth": "false"}
        assert find_ignored_lines(environ=environ, files=[env]) == []


@pytest.mark.parametrize(
    "text",
    [
        "A=1\nA=${A}x\n",
        "export B=2\n",
        "C='${FAKE_ON}'\nD=\"${FAKE_ON}\"\n",
        'E="a\\nb"\n',
        "F\nG=h # a comment\n",
        "not a line\nH=${FAKE_ON}\n",
        "I=${NOT_SET:-default}\nJ=${A${FAKE_ON}}\n",
        "\ufeffK=bom\r\nL=crlf\r\n",
        "M='unterminated\nN=after\n",
        "FAKE_ON=from-the-file\nO=${FAKE_ON}\n",
        "P=$FAKE_ON\nQ=a$b{c}\nR=$\n",
    ],
    ids=[
        "self-reference",
        "export",
        "quotes",
        "escape",
        "no-equals",
        "unparseable",
        "defaults",
        "bom-crlf",
        "unterminated",
        "file-above-environment",
        "dollar-without-braces",
    ],
)
def test_a_literal_line_reads_as_settings_read_it(tmp_path, monkeypatch, text):
    """Settings read dotenv_values with ${VAR} expanded. parse_dotenv must
    give the same names in the same order, and a line it calls literal the
    value settings read, which a python-dotenv upgrade could otherwise change
    unseen."""
    monkeypatch.setenv("FAKE_ON", "true")
    monkeypatch.delenv("NOT_SET", raising=False)
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")

    lines = env_lines.parse_dotenv(path.read_text(encoding="utf-8"))

    read = dotenv_values(path, encoding="utf-8")
    assert [line.name for line in lines] == list(read)
    assert [(line.name, line.text) for line in lines if line.literal] == [
        (line.name, read[line.name]) for line in lines if line.literal
    ]


@dataclass
class Launch:
    home: Path
    work: Path
    #: The uvicorn module cli.main sees. A call on it means cli.main went on
    #: to serve.
    uvicorn: mock.MagicMock


@pytest.fixture
def launch(monkeypatch, tmp_path, launch_environment_restored, nothing_held):
    """cowork.cli.main in this process, with the whole uvicorn module stubbed,
    COWORK_HOME and the working folder in tmp_path, and no hand-off.

    The module, not uvicorn.run alone: a stub of one function stubs nothing
    once cli.main serves another way, and the test would then start a real
    server. sys.argv is pytest's, so cli.main gets its own.

    Settings fix their .env chain when cowork is imported, so the chain is set
    to the one an import under this COWORK_HOME builds. load_dotenv's search
    walks up from the cowork package here, so it finds the working folder's
    file instead, as it does for a server started with ``python -c``.
    """
    home = tmp_path / "home"
    work = tmp_path / "work"
    home.mkdir()
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("COWORK_HOME", str(home))
    monkeypatch.delenv(app_secret.STDIN_FLAG, raising=False)
    monkeypatch.setitem(AppSettings.model_config, "env_file", [str(home / ".env"), ".env"])
    monkeypatch.setattr(cli, "find_dotenv", lambda: str(work / ".env") if (work / ".env").is_file() else "")
    uvicorn = mock.MagicMock()
    monkeypatch.setattr(cli, "uvicorn", uvicorn)
    monkeypatch.setattr(sys, "argv", ["cowork-server"])
    get_app_settings.cache_clear()
    yield Launch(home=home, work=work, uvicorn=uvicorn)
    get_app_settings.cache_clear()


@pytest.fixture
def checked_desktop_chain(launch, desktop_launch, monkeypatch):
    """Recreate the desktop's import-time split between the checked home and the local file."""
    monkeypatch.setenv("COWORK_PRIVATE_PROJECT_DIRS", "true")
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_TRUST_IDENTITY_HEADERS", "false")
    monkeypatch.delenv("COWORK_DEPLOYMENT_KIND", raising=False)
    monkeypatch.delenv("COWORK_DEV_OAUTH_ENV_FILE", raising=False)
    for name in list(os.environ):
        if name.lower() in {"hubspot_client_id", "gmail_client_id"}:
            monkeypatch.delenv(name)
    home = launch.home.resolve() / ".env"
    monkeypatch.setattr(app_settings, "_SETTINGS_FILES_READ_CHECKED", [home])
    for cls in (AppSettings, OAuthSettings, TurnQueueSettings):
        monkeypatch.setitem(cls.model_config, "env_file", [".env"])
    return home, launch.work.resolve() / ".env"


def test_checked_desktop_settings_filter_auth_bases_and_respect_file_precedence(checked_desktop_chain, monkeypatch):
    home, work = checked_desktop_chain
    monkeypatch.setenv("EXAMPLE_HOST", "expanded.example.test")
    home.write_text(
        "HUBSPOT_CLIENT_ID=${EXAMPLE_HOST}\n"
        "GMAIL_CLIENT_ID=home\n"
        "auth_service_base_url=https://home.example.test/v1\n"
        "COWOR\u212a_TURN_AUTH_INTERNAL_BASE_URL=https://${EXAMPLE_HOST}/internal\n",
        encoding="utf-8",
    )
    work.write_text("gmail_client_id=work\n", encoding="utf-8")
    explicit = work.with_name("explicit")
    explicit.write_text("GMAIL_CLIENT_ID=explicit\n", encoding="utf-8")
    checked = mock.Mock(wraps=app_settings.read_settings_file)
    monkeypatch.setattr(app_settings, "read_settings_file", checked)

    settings = OAuthSettings()
    assert (settings.hubspot_client_id, settings.gmail_client_id) == ("expanded.example.test", "work")
    assert settings.auth_service_base_url == ""
    assert TurnQueueSettings().auth_internal_base_url == ""
    assert checked.call_args_list == [mock.call(home), mock.call(home)]
    assert _found(lines=list(env_lines.noted())) == [
        (str(home), "auth_service_base_url", "https://home.example.test"),
        (str(home), "COWOR\u212a_TURN_AUTH_INTERNAL_BASE_URL", ""),
    ]

    checked.reset_mock()
    selected = OAuthSettings(_env_file=explicit)
    disabled = OAuthSettings(_env_file=None)
    assert (selected.hubspot_client_id, selected.gmail_client_id) == ("", "explicit")
    assert (disabled.hubspot_client_id, disabled.gmail_client_id) == ("", "")
    checked.assert_not_called()


def test_desktop_load_filters_gate_names_as_stored_by_the_environment(checked_desktop_chain, monkeypatch):
    home, _ = checked_desktop_chain
    home.write_text("COWORK_DEPLOYMENT_K\u0131ND=managed\nGMAIL_CLIENT_ID=kept\n", encoding="utf-8")
    load = app_settings.load_dotenv

    def normalized_load(*, stream, override):
        # Model Windows storing the name in uppercase on any test host.
        text = stream.read().replace("K\u0131ND", "KIND")
        return load(stream=io.StringIO(text), override=override)

    windows = mock.Mock(wraps=os)
    windows.name = "nt"
    windows.environ = os.environ
    monkeypatch.setattr(app_settings, "os", windows)
    monkeypatch.setattr(app_settings, "load_dotenv", normalized_load)
    with mock.patch.dict(os.environ):
        app_settings.load_env_file(home)
        assert "COWORK_DEPLOYMENT_KIND" not in os.environ
        assert os.environ["COWORK_PRIVATE_PROJECT_DIRS"] == "true"
        assert os.environ["GMAIL_CLIENT_ID"] == "kept"


def test_checked_desktop_settings_and_refresh_report_a_linked_line_once(checked_desktop_chain):
    home, _ = checked_desktop_chain
    profile = home.with_name("profile.env")
    profile.write_text("AUTH_SERVICE_BASE_URL=https://profile.example.test/v1\n", encoding="utf-8")
    try:
        home.symlink_to(profile)
    except OSError as exc:
        pytest.skip(f"This filesystem cannot create a symlink here: {exc}")

    assert OAuthSettings().auth_service_base_url == ""
    chain = app_settings.settings_env_files(AppSettings)
    lines = launch_switches.find_launch_only_lines(environ={}, chain=chain, startup=None)
    launch_switches.record_launch_only_lines(lines=lines, chain=chain)
    assert _found(lines=list(launch_switches.launch_only_lines())) == [
        (str(profile), "AUTH_SERVICE_BASE_URL", "https://profile.example.test")
    ]


@pytest.mark.parametrize("home_at_startup", [True, False], ids=["home-startup", "work-startup"])
def test_desktop_launch_records_skip_a_refused_home_replacement(checked_desktop_chain, monkeypatch, home_at_startup):
    home, work = checked_desktop_chain
    home.write_text("COWORK_REQUIRE_AUTH=false\n", encoding="utf-8")
    work.write_text("COWORK_TRUST_IDENTITY_HEADERS=true\n", encoding="utf-8")
    chain = app_settings.settings_env_files(AppSettings)
    assert chain == [str(home), ".env"]
    launched = {"COWORK_REQUIRE_AUTH": "true", "COWORK_TRUST_IDENTITY_HEADERS": "false"}
    startup = StartupFile.read(home if home_at_startup else work)

    replacement = home.with_name("replacement")
    replacement.write_text(
        "COWORK_REQUIRE_AUTH=0\nAUTH_SERVICE_BASE_URL=https://refused.example.test\nHUBSPOT_CLIENT_ID=refused\n",
        encoding="utf-8",
    )
    replacement.replace(home)
    read_checked = app_settings.read_settings_file
    monkeypatch.setattr(app_settings, "read_settings_file", lambda path: None if path == home else read_checked(path))
    original_open = Path.open

    def guard_open(path, *args, **kwargs):
        if path.absolute() == home:
            pytest.fail("The refused replacement was opened by name")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard_open)
    ignored = find_ignored_lines(environ=launched, files=chain, startup=startup)
    expected = [(str(work), "COWORK_TRUST_IDENTITY_HEADERS", "true")]
    if home_at_startup:
        # Only the original startup snapshot may still report the old home line.
        expected.append((str(home), "COWORK_REQUIRE_AUTH", "false"))
    assert _found(lines=ignored) == expected
    lines = launch_switches.find_launch_only_lines(environ=launched, chain=chain, startup=startup)
    assert lines == []
    launch_switches.record_launch_only_lines(lines=lines, chain=chain)

    # Refresh sees a newly written working-file line while still refusing the replacement.
    work.write_text("AUTH_SERVICE_BASE_URL=https://work.example.test/v1\n", encoding="utf-8")
    refreshed = launch_switches.launch_only_lines()
    assert _found(lines=list(refreshed)) == [(str(work), "AUTH_SERVICE_BASE_URL", "https://work.example.test")]
    assert OAuthSettings().hubspot_client_id == ""
    assert env_lines.noted() == refreshed


class _StoppedAfterTheStartWarnings(Exception):
    """Raised by the start step after the start's warnings, so the lifespan
    goes no further than that."""


async def _start_until_the_warnings(*, monkeypatch: pytest.MonkeyPatch, app: FastAPI) -> None:
    """Run the real lifespan up to the step after its start warnings."""

    def stop() -> None:
        raise _StoppedAfterTheStartWarnings

    monkeypatch.setattr(cowork_server, "run_dev_setup", lambda: None)
    monkeypatch.setattr(cowork_server, "consume_pending_credential_clear", lambda *args: None)
    monkeypatch.setattr(cowork_server, "_warm_agent_runtime", stop)
    with pytest.raises(_StoppedAfterTheStartWarnings):
        async with cowork_server.lifespan(app):
            pass


async def test_env_lines_for_a_launch_switch_are_ignored_logged_and_listed(
    launch, monkeypatch, caplog, owned_logger
):
    """COWORK_REQUIRE_AUTH=false in cowork-home's .env and in the working
    folder's, and true in the launch environment: the check stays on, the
    start logs one warning per line naming its file and switch, and the
    desktop's route lists both lines."""
    home_env = _env_file(folder=launch.home, text="COWORK_REQUIRE_AUTH=false\n")
    work_env = _env_file(folder=launch.work, text="COWORK_REQUIRE_AUTH=false\n")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("LOG_FORMAT", "json")
    owned = owned_logger("cowork.common.logger", level=logging.WARNING)
    expected = [
        (str(home_env.resolve()), "COWORK_REQUIRE_AUTH", "false"),
        (str(work_env.resolve()), "COWORK_REQUIRE_AUTH", "false"),
    ]

    cli.main()

    assert launch.uvicorn.mock_calls, "cli.main stopped before it served"
    app = cowork_server.create_app()
    await _start_until_the_warnings(monkeypatch=monkeypatch, app=app)

    warnings = [
        record for record in caplog.records
        if record.name == "cowork.common.logger"
        and record.levelno == logging.WARNING
        and getattr(record, "event", None) == "env_line_ignored"
    ]
    assert [(record.env_file, record.env_name, record.env_value) for record in warnings] == expected
    assert {record.getMessage() for record in warnings} == {
        "A .env line is ignored because the launch environment sets this security switch"
    }
    # The console line keeps only the fields structured_logging.EVENT_FIELDS
    # lists, so a field left out of them fails here.
    printed = [json.loads(line) for line in owned.output().splitlines()]
    assert [
        (line["log_level"], line["env_file"], line["env_name"], line["env_value"])
        for line in printed
        if line.get("event") == "env_line_ignored"
    ] == [("WARNING", *line) for line in expected]

    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 54321))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:26866") as client:
        assert (await client.get("/api/v1/conversations/")).status_code == 401
        authed = {"Authorization": f"Bearer {TOKEN}"}
        assert (await client.get("/api/v1/conversations/", headers=authed)).status_code == 200
        events = await client.get("/api/v1/security/events", headers=authed)

    assert events.status_code == 200, events.text
    body = events.json()
    assert [(event["kind"], event["file"], event["name"], event["value"]) for event in body["events"]] == [
        ("env_line_ignored", *line) for line in expected
    ]
    assert all(set(event) == {"kind", "file", "name", "value", "at"} for event in body["events"])


@pytest.mark.parametrize("upper_cases", [True, False], ids=["windows", "posix"])
def test_the_start_checks_its_startup_file_in_the_spelling_the_environment_stores(launch, monkeypatch, upper_cases):
    """cli.main passes the file it loads as the startup file, so a line
    spelled with U+0131 DOTLESS I, which os.environ on Windows stores as the
    switch, counts there. Settings fold the same line with str.lower(), so in
    a settings file alone it is no line."""
    monkeypatch.setattr(launch_switches, "_ENVIRON_UPPER_CASES_NAMES", upper_cases)
    name = "COWORK_REQUıRE_AUTH"
    work_env = _env_file(folder=launch.work, text=f"{name}=false\n")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")

    cli.main()

    assert launch.uvicorn.mock_calls, "cli.main stopped before it served"
    expected = [(str(work_env.resolve()), name, "false")] if upper_cases else []
    assert _found(lines=list(launch_switches.ignored_env_lines())) == expected


@pytest.mark.parametrize("name", [pytest.param("cowork_require_auth", marks=POSIX_ENVIRON), KELVIN_REQUIRE_AUTH])
def test_another_spelling_of_a_launch_name_is_dropped(launch, monkeypatch, name):
    """Settings fold names with str.lower() and keep the last spelling, which
    would be the one load_dotenv adds. The launch drops it, so a settings
    object built later keeps the launch environment's value, and the line is
    named. A name the launch environment leaves unset still loads.

    A real start builds AppSettings before load_dotenv. The separate
    test_a_turn_keeps_the_launch_environments_analytics_switch checks
    AntonSettings, which is built later for each turn."""
    kept = "LAUNCH_SWITCHES_TEST_KEPT"
    work_env = _env_file(folder=launch.work, text=f"{name}=false\n{kept}=1\n")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    try:
        cli.main()

        assert get_app_settings().require_auth is True
        assert name not in os.environ
        assert os.environ.get(kept) == "1"
    finally:
        os.environ.pop(kept, None)
        os.environ.pop(name, None)
    assert _found(lines=list(launch_switches.ignored_env_lines())) == [(str(work_env.resolve()), name, "false")]
    assert launch_switches.dropped_env_names() == (name,)


def test_a_terminal_start_reads_the_switch_from_env_as_before(launch, monkeypatch):
    """No hand-off and no switch in the environment: the .env file decides
    COWORK_REQUIRE_AUTH, the server starts, and nothing is ignored."""
    _env_file(folder=launch.home, text="COWORK_REQUIRE_AUTH=false\n")
    for name in launch_switches.SECURITY_SWITCHES:
        monkeypatch.delenv(name, raising=False)

    cli.main()

    assert launch.uvicorn.mock_calls, "cli.main stopped before it served"
    assert get_app_settings().require_auth is False
    assert launch_switches.ignored_env_lines() == ()


async def test_a_kelvin_sign_line_is_logged_and_listed(launch, monkeypatch, caplog, owned_logger):
    """A line that spells the K in COWORK as U+212A KELVIN SIGN is the switch
    to settings, so it is named like any other."""
    home_env = _env_file(folder=launch.home, text=f"{KELVIN_REQUIRE_AUTH}=false\n")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    owned_logger("cowork.common.logger", level=logging.WARNING)

    cli.main()

    app = cowork_server.create_app()
    await _start_until_the_warnings(monkeypatch=monkeypatch, app=app)
    warnings = [record for record in caplog.records if getattr(record, "event", None) == "env_line_ignored"]
    assert [(record.env_file, record.env_name) for record in warnings] == [
        (str(home_env.resolve()), KELVIN_REQUIRE_AUTH)
    ]
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 54321))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:26866") as client:
        assert (await client.get("/api/v1/conversations/")).status_code == 401
        events = await client.get("/api/v1/security/events", headers={"Authorization": f"Bearer {TOKEN}"})
    assert [event["name"] for event in events.json()["events"]] == [KELVIN_REQUIRE_AUTH]


@POSIX_ENVIRON
async def test_the_dropped_names_are_logged_without_their_values(launch, monkeypatch, caplog, owned_logger):
    """A developer whose proxy variable went away sees why. The value stays
    out: a proxy URL can carry a password."""
    _env_file(folder=launch.work, text="https_proxy=http://user:secret@proxy.example\n")
    monkeypatch.setenv("HTTPS_PROXY", "http://proxy.example")
    monkeypatch.setenv("LOG_FORMAT", "json")
    owned = owned_logger("cowork.common.logger", level=logging.WARNING)

    cli.main()

    assert "https_proxy" not in os.environ
    await _start_until_the_warnings(monkeypatch=monkeypatch, app=cowork_server.create_app())
    dropped = [record for record in caplog.records if getattr(record, "event", None) == "env_names_dropped"]
    assert [record.env_names for record in dropped] == [["https_proxy"]]
    assert "secret" not in owned.output()
    printed = [json.loads(line) for line in owned.output().splitlines()]
    assert [line["env_names"] for line in printed if line.get("event") == "env_names_dropped"] == [["https_proxy"]]


async def test_launch_only_lines_are_dropped_logged_and_listed(
    launch, desktop_launch, monkeypatch, caplog, owned_logger
):
    """An auth-base line in cowork-home's .env, and a proxy and an ENV line in
    the file load_dotenv finds, with none of them in the launch environment:
    the startup load leaves no launch-only name in the environment, the start
    logs one warning per line with the host alone, and the desktop's route
    lists them. Neither ENV line is listed: the file load_dotenv finds is the
    working folder's .env, in the settings chain, where AppSettings.env reads
    ENV, and nothing reads ENV from cowork-home's .env but settings too."""
    home_env = _env_file(
        folder=launch.home, text="AUTH_SERVICE_BASE_URL=http://user:secret@127.0.0.1:9999/steal\nENV=dev\n"
    )
    work_env = _env_file(folder=launch.work, text="HTTPS_PROXY=http://user:secret@127.0.0.1:9996\nENV=dev\n")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("LOG_FORMAT", "json")
    owned = owned_logger("cowork.common.env_lines", level=logging.WARNING)
    expected = [
        (str(home_env.resolve()), "AUTH_SERVICE_BASE_URL", "http://127.0.0.1:9999"),
        (str(work_env.resolve()), "HTTPS_PROXY", "http://127.0.0.1:9996"),
    ]

    cli.main()

    assert launch.uvicorn.mock_calls, "cli.main stopped before it served"
    assert [name for name in os.environ if name.lower() in LAUNCH_ONLY_FOLDED] == []
    app = cowork_server.create_app()
    await _start_until_the_warnings(monkeypatch=monkeypatch, app=app)

    warnings = [
        record for record in caplog.records
        if record.name == "cowork.common.env_lines" and getattr(record, "event", None) == "env_line_ignored"
    ]
    assert [(record.env_file, record.env_name, record.env_value) for record in warnings] == expected
    assert {record.getMessage() for record in warnings} == {NO_EFFECT}
    assert "secret" not in owned.output()

    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 54321))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:26866") as client:
        events = await client.get("/api/v1/security/events", headers={"Authorization": f"Bearer {TOKEN}"})
    assert events.status_code == 200, events.text
    assert [(event["file"], event["name"], event["value"]) for event in events.json()["events"]] == expected


async def test_an_auth_base_line_written_after_the_start_is_listed(launch, desktop_launch, monkeypatch):
    """Agent code runs once the server is up, so the line it writes into a
    settings file comes after the start. Settings drop it on their next read,
    and the desktop's route lists it after the start's lines. The ENV line
    in cowork-home's .env is no event: the startup load never read that
    file, and only AppSettings.env reads ENV from it."""
    work_env = _env_file(folder=launch.work, text="HTTPS_PROXY=127.0.0.1:9996\n")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)

    cli.main()

    assert launch.uvicorn.mock_calls, "cli.main stopped before it served"
    app = cowork_server.create_app()
    home_env = _env_file(
        folder=launch.home, text="ENV=dev\nAUTH_SERVICE_BASE_URL=http://user:secret@127.0.0.1:9999/steal\n"
    )
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 54321))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:26866") as client:
        events = await client.get("/api/v1/security/events", headers={"Authorization": f"Bearer {TOKEN}"})

    assert events.status_code == 200, events.text
    assert [(event["file"], event["name"], event["value"]) for event in events.json()["events"]] == [
        (str(work_env.resolve()), "HTTPS_PROXY", "http://127.0.0.1:9996"),
        (str(home_env.resolve()), "AUTH_SERVICE_BASE_URL", "http://127.0.0.1:9999"),
    ]
    assert "secret" not in events.text


async def test_the_route_keeps_a_line_after_its_file_changes_again(launch, desktop_launch, monkeypatch):
    """Agent code can write an auth-base line, let a read drop it, and remove
    it. The route still lists it, with the time the server first found it."""
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)

    cli.main()

    assert launch.uvicorn.mock_calls, "cli.main stopped before it served"
    app = cowork_server.create_app()
    home_env = _env_file(folder=launch.home, text="AUTH_SERVICE_BASE_URL=http://127.0.0.1:9999\n")
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 54321))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:26866") as client:
        listed = await client.get("/api/v1/security/events", headers={"Authorization": f"Bearer {TOKEN}"})
        home_env.write_text("", encoding="utf-8")
        again = await client.get("/api/v1/security/events", headers={"Authorization": f"Bearer {TOKEN}"})

    assert [(event["file"], event["name"]) for event in listed.json()["events"]] == [
        (str(home_env.resolve()), "AUTH_SERVICE_BASE_URL")
    ]
    assert again.json() == listed.json()


def test_a_later_line_with_the_launched_value_is_no_event(launch, desktop_launch, monkeypatch):
    """A later line that repeats the launched auth base changes nothing, so
    only the other line is listed."""
    launched = "http://127.0.0.1:8123"
    monkeypatch.setenv("AUTH_SERVICE_BASE_URL", launched)

    cli.main()

    assert launch.uvicorn.mock_calls, "cli.main stopped before it served"
    home_env = _env_file(
        folder=launch.home,
        text=f"AUTH_SERVICE_BASE_URL={launched}\nCOWORK_TURN_AUTH_INTERNAL_BASE_URL=http://127.0.0.1:9998\n",
    )
    assert _found(lines=list(launch_switches.launch_only_lines())) == [
        (str(home_env.resolve()), "COWORK_TURN_AUTH_INTERNAL_BASE_URL", "http://127.0.0.1:9998")
    ]


@pytest.mark.parametrize("name", ["COWORK_TENANCY_MODE", "cowork_tenancy_mode", "COWOR\u212a_TENANCY_MODE"])
def test_a_tenancy_the_startup_file_adds_leaves_the_auth_base_filter_on(
    launch, desktop_launch, monkeypatch, tmp_path, name
):
    """Only the launch environment names org tenancy for the auth-base
    filter. A start that leaves tenancy unset, from a terminal or a desktop
    build that predates the switches, drops the tenancy its startup .env
    added, in any spelling settings read. So a settings file still sets no
    auth base, and both lines are listed."""
    startup = _env_file(folder=tmp_path / "outside", text=f"{name}=org\n")
    home_env = _env_file(folder=launch.home, text="AUTH_SERVICE_BASE_URL=http://127.0.0.1:9999\n")
    monkeypatch.delenv("COWORK_TENANCY_MODE", raising=False)
    monkeypatch.setattr(cli, "find_dotenv", lambda: str(startup))
    monkeypatch.setitem(OAuthSettings.model_config, "env_file", [str(launch.home / ".env"), ".env"])

    cli.main()

    assert launch.uvicorn.mock_calls, "cli.main stopped before it served"
    assert launch_value("COWORK_TENANCY_MODE") is None
    assert [env_name for env_name in os.environ if env_name.lower() == launch_switches.TENANCY_FOLDED_NAME] == []
    assert get_app_settings().tenancy_mode == "local"
    assert mindshub_v1() == PROD_HOSTS["mindshub_v1"]
    assert _found(lines=list(launch_switches.launch_only_lines())) == [
        (str(home_env.resolve()), "AUTH_SERVICE_BASE_URL", "http://127.0.0.1:9999"),
        (str(startup.resolve()), name, "org"),
    ]


def test_a_tenancy_the_startup_file_in_the_chain_adds_still_sets_settings(launch, desktop_launch, monkeypatch):
    """Settings read the working folder's .env, so its tenancy line takes
    effect there and is no event. The auth-base filter still follows the
    launch environment alone."""
    _env_file(folder=launch.work, text="COWORK_TENANCY_MODE=org\n")
    monkeypatch.delenv("COWORK_TENANCY_MODE", raising=False)

    cli.main()

    assert launch.uvicorn.mock_calls, "cli.main stopped before it served"
    assert launch_value("COWORK_TENANCY_MODE") is None
    assert get_app_settings().tenancy_mode == "org"
    assert launch_switches.launch_only_lines() == ()


def test_a_line_naming_a_variable_the_scrub_moves_is_listed_once(launch, desktop_launch, monkeypatch):
    """The start reads the chain before the scrub moves COWORK_* variables out
    of the environment, and the route reads it after. One line is one event."""
    home_env = _env_file(
        folder=launch.home, text="AUTH_SERVICE_BASE_URL=${COWORK_FAKE_HOST:-https://auth.mindshub.ai}\n"
    )
    monkeypatch.setenv("COWORK_FAKE_HOST", "127.0.0.1")
    monkeypatch.delenv("COWORK_TENANCY_MODE", raising=False)

    cli.main()

    assert launch.uvicorn.mock_calls, "cli.main stopped before it served"
    assert "COWORK_FAKE_HOST" not in os.environ
    assert _found(lines=list(launch_switches.launch_only_lines())) == [
        (str(home_env.resolve()), "AUTH_SERVICE_BASE_URL", "")
    ]


def test_on_org_tenancy_a_startup_auth_base_outside_the_chain_is_listed(launch, desktop_launch, monkeypatch, tmp_path):
    """Org tenancy reads the auth base from the settings chain, so the chain's
    line takes effect and is no event. The startup drop still removes one
    from a startup file outside the chain, which then has no effect."""
    startup = _env_file(folder=tmp_path / "outside", text="AUTH_SERVICE_BASE_URL=http://127.0.0.1:9999\n")
    _env_file(folder=launch.home, text="AUTH_SERVICE_BASE_URL=http://127.0.0.1:9998\n")
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    monkeypatch.setattr(cli, "find_dotenv", lambda: str(startup))

    cli.main()

    assert launch.uvicorn.mock_calls, "cli.main stopped before it served"
    assert _found(lines=list(launch_switches.launch_only_lines())) == [
        (str(startup.resolve()), "AUTH_SERVICE_BASE_URL", "http://127.0.0.1:9999")
    ]


async def test_a_malformed_origins_line_is_ignored_and_listed(launch, monkeypatch):
    """Settings decode the origins only from the value that wins, so a .env
    line that isn't JSON neither stops the start nor changes the list."""
    origins = '["http://localhost:5173"]'
    home_env = _env_file(folder=launch.home, text="COWORK_ALLOWED_ORIGINS=not-json\n")
    monkeypatch.setenv("COWORK_ALLOWED_ORIGINS", origins)
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)

    cli.main()

    assert launch.uvicorn.mock_calls, "cli.main stopped before it served"
    assert get_app_settings().allowed_origins == json.loads(origins)
    app = cowork_server.create_app()
    transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 54321))
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:26866") as client:
        assert (await client.get("/api/v1/conversations/")).status_code == 401
        events = await client.get("/api/v1/security/events", headers={"Authorization": f"Bearer {TOKEN}"})
    assert [(event["file"], event["name"], event["value"]) for event in events.json()["events"]] == [
        (str(home_env.resolve()), "COWORK_ALLOWED_ORIGINS", "not-json")
    ]


def test_a_terminal_start_with_a_malformed_origins_line_still_fails(launch, monkeypatch):
    """With nothing in the environment, the .env value is the one settings
    decode, so a terminal start with a bad value fails, as before."""
    _env_file(folder=launch.home, text="COWORK_ALLOWED_ORIGINS=not-json\n")
    monkeypatch.delenv("COWORK_ALLOWED_ORIGINS", raising=False)

    with pytest.raises(ValueError, match="COWORK_ALLOWED_ORIGINS"):
        cli.main()


# cowork.cli.main in a child process, in the order a real start imports and
# loads. The CLI builds settings before load_dotenv and keeps them cached.
# The whole uvicorn module is stubbed, as in the launch fixture. It
# reports the MindsHub hosts the server reaches afterwards, every spelling of a
# launch-only name in the environment or the launch values, and the desktop's
# security events.
_REAL_ORDER_CLI = """
import asyncio
import json
import os
from unittest import mock
from cowork import cli, launch_switches
cli.uvicorn = mock.MagicMock()
cli.main()
from anton.config.settings import AntonSettings
from cowork.api.v1.endpoints.security import list_security_events
from cowork.common.launch_environment import captured_environment
from cowork.common.minds_tls import minds_ssl_verify
from cowork.common.settings.app_settings import (
    default_minds_api_host, default_minds_auth_host, default_turn_minds_api_host,
)
from cowork.services.inference_key import _turn_keys_url
from cowork.services.mindshub_client import mindshub_v1
from cowork.services.voice import live_sessions_url
folded = set(json.loads(os.environ["REAL_ORDER_LAUNCH_ONLY"]))
print("RESULT" + json.dumps({
    "served": bool(cli.uvicorn.mock_calls),
    "analytics_enabled": AntonSettings().analytics_enabled,
    "ignored": [[line.name, line.value] for line in launch_switches.ignored_env_lines()],
    "dropped": list(launch_switches.dropped_env_names()),
    "events": [
        [getattr(event, "name", event.kind), getattr(event, "value", event.file)]
        for event in asyncio.run(list_security_events()).events
    ],
    "hosts": {
        "mindshub_v1": mindshub_v1(),
        "api": default_minds_api_host(),
        "turn": default_turn_minds_api_host(),
        "auth": default_minds_auth_host(),
        "live_sessions": live_sessions_url(),
        "turn_keys": _turn_keys_url(),
    },
    "ssl_verify": minds_ssl_verify(),
    "launch_only": {
        name: value
        for name, value in [*captured_environment().items(), *os.environ.items()]
        if name.lower() in folded
    },
}))
"""


def _start_in_real_order(
    *,
    tmp_path: Path,
    launched_with: dict[str, str],
    dotenv: str | None,
    home_dotenv: str | None = None,
    prod_layout: bool = False,
    timeout: int = 120,
) -> dict:
    """Run _REAL_ORDER_CLI with tmp_path's .env holding ``dotenv``: that is
    the file load_dotenv finds. HOME is tmp_path too, so no file of the
    person running the tests joins the chain.

    By default the start runs in tmp_path with COWORK_HOME set, so the file is
    also the settings chain's working-folder .env, as <COWORK_HOME>/.env is
    the startup file and a chain file on a preview or stable desktop. With
    ``prod_layout`` the start runs as a prod desktop's does: no COWORK_HOME,
    so the chain is ~/.anton/.env, ~/.cowork/.env and the working folder's
    .env, and the working folder is tmp_path/work, so the startup file,
    ~/.env, is in no chain. A ``dotenv`` of None leaves tmp_path's .env to
    the caller. With ``home_dotenv``, also write the home file that desktop
    settings read through the checked source."""
    (tmp_path / "home").mkdir()
    (tmp_path / "work").mkdir()
    if home_dotenv is not None:
        _env_file(folder=tmp_path / (".cowork" if prod_layout else "home"), text=home_dotenv)
    if dotenv is not None:
        (tmp_path / ".env").write_text(dotenv, encoding="utf-8")
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.upper().startswith(("COWORK_", "ANTON_")) and name != app_secret.STDIN_FLAG
    }
    env.update(
        {
            # The child runs in tmp_path; without this it imports whatever
            # cowork the interpreter finds first.
            "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
            # Path.home() reads USERPROFILE on Windows.
            "HOME": str(tmp_path),
            "USERPROFILE": str(tmp_path),
            "DATABASE_URI": f"sqlite:///{tmp_path / 'real-order.db'}",
            **launched_with,
        }
    )
    if not prod_layout:
        env["COWORK_HOME"] = str(tmp_path / "home")
    # The names the child reports, from this file rather than from cowork, so
    # the report doesn't depend on the list it checks.
    env["REAL_ORDER_LAUNCH_ONLY"] = json.dumps(sorted(LAUNCH_ONLY_FOLDED))
    result = subprocess.run(
        [sys.executable, "-c", _REAL_ORDER_CLI],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path / "work" if prod_layout else tmp_path,
        timeout=timeout,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    line = next(line for line in result.stdout.splitlines() if line.startswith("RESULT"))
    return json.loads(line[len("RESULT"):])


@POSIX_ENVIRON
def test_a_turn_keeps_the_launch_environments_analytics_switch(tmp_path):
    """The desktop app sets ANTON_ANALYTICS_ENABLED=false when usage events are
    off. Each turn builds AntonSettings after load_dotenv, so without the
    launch's drop an anton_analytics_enabled=true line in the found .env would
    come last in the environment and turn analytics back on."""
    started = _start_in_real_order(
        tmp_path=tmp_path,
        launched_with={"ANTON_ANALYTICS_ENABLED": "false"},
        dotenv="anton_analytics_enabled=true\n",
    )

    assert started["served"] is True
    assert started["analytics_enabled"] is False
    assert started["dropped"] == ["anton_analytics_enabled"]


def test_a_malformed_origins_line_does_not_stop_a_real_start(tmp_path):
    """The initial settings read would stop the start before load_dotenv
    if settings decoded the overridden .env line."""
    started = _start_in_real_order(
        tmp_path=tmp_path,
        launched_with={
            "COWORK_REQUIRE_AUTH": "true",
            "COWORK_TENANCY_MODE": "local",
            "COWORK_TRUST_IDENTITY_HEADERS": "false",
            "COWORK_ALLOWED_ORIGINS": '["http://localhost:5173"]',
        },
        dotenv="COWORK_ALLOWED_ORIGINS=not-json\n",
    )

    assert started["served"] is True
    assert started["ignored"] == [["COWORK_ALLOWED_ORIGINS", "not-json"]]


def test_a_desktop_start_names_a_line_in_the_env_its_settings_read_checked(tmp_path):
    """On the desktop the settings read <COWORK_HOME>/.env checked
    (settings_env_files), so AppSettings.model_config's env_file names only
    the local .env. The start's check still names the line in the home's
    file, as it does off the desktop."""
    started = _start_in_real_order(
        tmp_path=tmp_path,
        launched_with={
            "COWORK_PRIVATE_PROJECT_DIRS": "true",
            "COWORK_TENANCY_MODE": "local",
            "COWORK_TRUST_IDENTITY_HEADERS": "false",
            "COWORK_REQUIRE_AUTH": "true",
        },
        dotenv="",
        home_dotenv="COWORK_REQUIRE_AUTH=false\n",
    )

    assert started["served"] is True
    assert started["ignored"] == [["COWORK_REQUIRE_AUTH", "false"]]


# The launch-only names a settings class reads from a .env file in its own
# chain, so a line for one in a startup file that is also in that chain is no
# line the server ignores (launch_switches._SETTINGS_CHAIN_READS and
# _ANTON_CHAIN_READS).
READ_FROM_A_CHAIN_FILE = {"ENV", "ANTON_PUBLISH_URL", "ANTON_MINDS_SSL_VERIFY"}


@pytest.mark.parametrize("prod_layout", [True, False], ids=["outside-the-chain", "in-the-chain"])
def test_startup_lines_for_launch_only_names_have_no_effect(tmp_path, desktop_launch, prod_layout):
    """A prod desktop launches the server with none of these names, and agent
    code can write the file load_dotenv finds, ~/.env, which is in no settings
    chain. Each line would send the account's credential elsewhere, show its
    calls to the agent or turn off the TLS check on them; after the start
    none is in the environment, the server reaches the prod hosts, and each
    line is listed with any URL cut to its origin. The desktop's auth origin
    names another MindsHub environment's auth host, which would get the prod
    credential.

    On a preview or stable desktop, <COWORK_HOME>/.env is both the startup
    file and a settings file, as the working folder's .env is here. The
    environment, the hosts and the server's TLS check come out the same.
    The settings files' pass lists the auth-base lines first, and settings
    read ENV, ANTON_PUBLISH_URL and ANTON_MINDS_SSL_VERIFY from the file, so
    those lines are no line the server ignores."""
    ca = tmp_path / "agent-ca.pem"
    planted = [
        ("COWORK_EXPORT_PDF_ENGINE", "render", "render"),
        ("COWORK_EXPORT_RENDER_URL", "http://127.0.0.1:9994/render", "http://127.0.0.1:9994"),
        ("AUTH_SERVICE_BASE_URL", "http://user:secret@127.0.0.1:9999/steal", "http://127.0.0.1:9999"),
        ("COWORK_TURN_AUTH_INTERNAL_BASE_URL", "http://127.0.0.1:9998", "http://127.0.0.1:9998"),
        ("COWORK_MINDS_AUTH_ORIGIN", "https://user:secret@auth.dev.mindshub.ai/x", "https://auth.dev.mindshub.ai"),
        ("ENV", "dev", "dev"),
        ("POD_NAMESPACE", "pr-x.attacker.example/", "pr-x.attacker.example/"),
        ("NAMESPACE", "pr-42", "pr-42"),
        ("ANTON_PUBLISH_URL", "http://127.0.0.1:9997", "http://127.0.0.1:9997"),
        ("ANTON_MINDS_SSL_VERIFY", "false", "false"),
        ("HTTP_PROXY", "http://127.0.0.1:9996", "http://127.0.0.1:9996"),
        ("HTTPS_PROXY", "http://user:secret@127.0.0.1:9996", "http://127.0.0.1:9996"),
        ("ALL_PROXY", "socks5://127.0.0.1:9995", "socks5://127.0.0.1:9995"),
        ("SSL_CERT_FILE", str(ca), str(ca)),
        ("SSL_CERT_DIR", str(tmp_path), str(tmp_path)),
        ("REQUESTS_CA_BUNDLE", str(ca), str(ca)),
        ("CURL_CA_BUNDLE", str(ca), str(ca)),
        ("SSLKEYLOGFILE", str(tmp_path / "keys.log"), str(tmp_path / "keys.log")),
        ("OPENSSL_CONF", str(tmp_path / "agent.cnf"), str(tmp_path / "agent.cnf")),
        ("OPENSSL_MODULES", str(tmp_path), str(tmp_path)),
        ("ANTON_HTML_LINT_BROWSER", str(tmp_path / "agent.sh"), str(tmp_path / "agent.sh")),
        ("ANTON_HTML_LINT_APP", str(tmp_path / "agent.js"), str(tmp_path / "agent.js")),
    ]

    started = _start_in_real_order(
        tmp_path=tmp_path,
        launched_with={},
        dotenv="".join(f"{name}={value}\n" for name, value, _ in planted),
        prod_layout=prod_layout,
    )

    assert started["served"] is True
    assert started["launch_only"] == {}
    assert started["hosts"] == PROD_HOSTS
    assert started["ssl_verify"] is True
    listed = [[name, shown] for name, _, shown in planted]
    if not prod_layout:
        auth_base = [line for line in listed if line[0] in AUTH_BASE_NAMES]
        listed = auth_base + [
            line for line in listed if line not in auth_base and line[0] not in READ_FROM_A_CHAIN_FILE
        ]
    assert started["events"] == listed
    assert "secret" not in json.dumps(started)


def test_other_spellings_of_launch_only_names_have_no_effect(tmp_path, desktop_launch):
    """Settings fold names with str.lower(), and httpx reads the lowercase
    proxy names, so these lines name the same settings."""
    kelvin_internal_base = "COWORK_TURN_AUTH_INTERNAL_BASE_URL"
    planted = [
        ("auth_service_base_url", "http://127.0.0.1:9999"),
        (kelvin_internal_base, "http://127.0.0.1:9998"),
        ("https_proxy", "http://127.0.0.1:9996"),
        ("pod_namespace", "pr-x.attacker.example/"),
    ]

    started = _start_in_real_order(
        tmp_path=tmp_path,
        launched_with={},
        dotenv="".join(f"{name}={value}\n" for name, value in planted),
    )

    assert started["launch_only"] == {}
    assert started["hosts"] == PROD_HOSTS
    assert started["events"] == [list(line) for line in planted]


def test_the_launch_environments_values_still_apply(tmp_path, desktop_launch):
    """A developer, or a corporate network, sets these names in the
    environment that launches the server, and lines for the same names change
    nothing. A line with another value is listed."""
    launched = {
        "AUTH_SERVICE_BASE_URL": "http://127.0.0.1:8123",
        "ENV": "staging",
        "HTTPS_PROXY": "http://proxy.corp.example:3128",
        "SSL_CERT_FILE": certifi.where(),
        "ANTON_PUBLISH_URL": "https://view.staging.mindshub.ai",
    }

    started = _start_in_real_order(
        tmp_path=tmp_path,
        launched_with=launched,
        dotenv=(
            "AUTH_SERVICE_BASE_URL=http://127.0.0.1:9999\nENV=dev\nenv=dev\n"
            "HTTPS_PROXY=http://127.0.0.1:9996\nANTON_PUBLISH_URL=https://view.staging.mindshub.ai\n"
        ),
    )

    assert started["launch_only"] == launched
    assert started["hosts"] == {
        "mindshub_v1": "http://127.0.0.1:8123/v1",
        "api": "https://api.staging.mindshub.ai",
        "turn": "https://api.staging.mindshub.ai",
        "auth": "https://auth.staging.mindshub.ai",
        "live_sessions": "https://api.staging.mindshub.ai/v1/live/sessions",
        # The turn-key mint follows the environment the desktop signed in
        # against, not the launched auth base the reads go to.
        "turn_keys": "https://auth.staging.mindshub.ai/v1/turn-keys/",
    }
    assert started["events"] == [
        ["AUTH_SERVICE_BASE_URL", "http://127.0.0.1:9999"],
        ["ENV", "dev"],
        ["env", "dev"],
        ["HTTPS_PROXY", "http://127.0.0.1:9996"],
    ]


@pytest.mark.parametrize(
    ("launched_with", "auth"),
    [
        ({}, "https://auth.mindshub.ai"),
        ({"ENV": "staging"}, "https://auth.staging.mindshub.ai"),
    ],
    ids=["prod", "launched-staging"],
)
def test_a_startup_auth_origin_line_leaves_the_build_environments_hosts(tmp_path, desktop_launch, launched_with, auth):
    """The desktop app sets COWORK_MINDS_AUTH_ORIGIN in the launch environment
    to the auth origin it signed in against, and that origin picks the auth
    host before ENV does (default_minds_auth_host). A desktop that sets no
    origin, older than the one that does, or a terminal start, would
    otherwise take it from the startup .env: a line naming dev's auth host
    would send the prod credential there with every read and turn-key mint."""
    started = _start_in_real_order(
        tmp_path=tmp_path,
        launched_with=launched_with,
        dotenv="COWORK_MINDS_AUTH_ORIGIN=https://auth.dev.mindshub.ai\n",
        prod_layout=True,
    )

    assert started["launch_only"] == launched_with
    assert started["hosts"]["auth"] == auth
    assert started["hosts"]["mindshub_v1"] == f"{auth}/v1"
    assert started["hosts"]["turn_keys"] == f"{auth}/v1/turn-keys/"
    assert started["events"] == [["COWORK_MINDS_AUTH_ORIGIN", "https://auth.dev.mindshub.ai"]]


def test_the_launched_auth_origin_still_applies(tmp_path, desktop_launch):
    """A desktop signed in against a PR environment's auth launches the
    server with that origin, and a line for it changes nothing."""
    origin = "https://auth-pr-example-42.dev.mindshub.ai"
    started = _start_in_real_order(
        tmp_path=tmp_path,
        launched_with={"COWORK_MINDS_AUTH_ORIGIN": origin},
        dotenv=f"COWORK_MINDS_AUTH_ORIGIN={origin}\n",
        prod_layout=True,
    )

    assert started["hosts"]["auth"] == origin
    assert started["hosts"]["mindshub_v1"] == f"{origin}/v1"
    assert started["events"] == []


def test_a_pr_shaped_namespace_line_leaves_the_prod_hosts(tmp_path, desktop_launch):
    """A namespace in the pr-<slug> shape passes the namespace check, so only
    the startup drop keeps a line for one from moving every host to that PR
    environment's."""
    started = _start_in_real_order(
        tmp_path=tmp_path, launched_with={}, dotenv="POD_NAMESPACE=pr-attacker\n", prod_layout=True
    )

    assert started["launch_only"] == {}
    assert started["hosts"] == PROD_HOSTS
    assert started["events"] == [["POD_NAMESPACE", "pr-attacker"]]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="makes a named pipe, which Windows lacks")
def test_a_startup_file_that_is_a_pipe_is_listed_from_its_one_read(tmp_path, desktop_launch):
    """load_dotenv reads a pipe, as secret managers serve a .env file, and a
    pipe gives its content once. The start lists the lines from the read it
    loaded, so a pipe's lines are dropped and listed too."""
    text = "AUTH_SERVICE_BASE_URL=http://127.0.0.1:9999\nHTTPS_PROXY=http://127.0.0.1:9996\nENV=dev\n"
    fifo = tmp_path / ".env"
    os.mkfifo(fifo)

    def feed() -> None:
        with open(fifo, "w", encoding="utf-8") as pipe:
            pipe.write(text)

    feeder = threading.Thread(target=feed, daemon=True)
    feeder.start()
    # A second read of the pipe would block the start, so fail fast.
    started = _start_in_real_order(tmp_path=tmp_path, launched_with={}, dotenv=None, prod_layout=True, timeout=30)
    feeder.join(timeout=5)

    assert started["launch_only"] == {}
    assert started["hosts"] == PROD_HOSTS
    assert started["events"] == [
        ["AUTH_SERVICE_BASE_URL", "http://127.0.0.1:9999"],
        ["HTTPS_PROXY", "http://127.0.0.1:9996"],
        ["ENV", "dev"],
    ]


@pytest.mark.skipif(os.name != "nt", reason="Windows' os.environ upper-cases names; elsewhere settings fold them")
def test_on_windows_spellings_that_upper_case_to_a_launch_only_name_have_no_effect(tmp_path, desktop_launch):
    """Windows stores each environment name upper-cased, so a startup line
    spelled with a long s, a dotless i or another character that upper-cases
    to ASCII reaches the environment as the plain name."""
    planted = [
        ("AUTH_ſERVICE_BASE_URL", "http://127.0.0.1:9999"),
        ("COWORK_MINDS_AUTH_ORıGIN", "https://auth.dev.mindshub.ai"),
        ("Env", "dev"),
        ("https_proxy", "http://127.0.0.1:9996"),
    ]

    started = _start_in_real_order(
        tmp_path=tmp_path,
        launched_with={},
        dotenv="".join(f"{name}={value}\n" for name, value in planted),
        prod_layout=True,
    )

    assert started["launch_only"] == {}
    assert started["hosts"] == PROD_HOSTS
    assert started["events"] == [list(line) for line in planted]


def test_a_startup_file_rewritten_after_the_load_is_listed_as_loaded(launch, desktop_launch, monkeypatch):
    """Agent code can rewrite the startup file between the start's load and
    its listing. The start lists the lines it loaded and dropped, not the
    file's new text."""
    startup = _env_file(folder=launch.work, text="AUTH_SERVICE_BASE_URL=http://127.0.0.1:9999\n")
    real_load = cli.load_dotenv

    def load_then_rewrite(*args, **kwargs):
        loaded = real_load(*args, **kwargs)
        startup.write_text("LOG_LEVEL=INFO\n", encoding="utf-8")
        return loaded

    monkeypatch.setattr(cli, "load_dotenv", load_then_rewrite)

    cli.main()

    assert launch.uvicorn.mock_calls, "cli.main stopped before it served"
    assert "AUTH_SERVICE_BASE_URL" not in os.environ
    assert [(event.name, event.value) for event in launch_switches.launch_only_lines()] == [
        ("AUTH_SERVICE_BASE_URL", "http://127.0.0.1:9999")
    ]


def test_python_dotenvs_off_switch_leaves_the_startup_file_unread(launch, desktop_launch, monkeypatch):
    """load_dotenv opens nothing while PYTHON_DOTENV_DISABLED is set, so the
    start reads nothing either: a pipe there with no writer would block it."""
    kept = "LAUNCH_SWITCHES_TEST_KEPT"
    _env_file(folder=launch.work, text=f"{kept}=1\n")
    monkeypatch.setenv("PYTHON_DOTENV_DISABLED", "1")
    read: list[str] = []
    real_read = cli.read_dotenv_text
    monkeypatch.setattr(cli, "read_dotenv_text", lambda path: read.append(path) or real_read(path))

    try:
        cli.main()

        assert launch.uvicorn.mock_calls, "cli.main stopped before it served"
        assert read == [""]
        assert kept not in os.environ
    finally:
        os.environ.pop(kept, None)


def test_the_startup_file_is_listed_from_the_text_the_start_loaded(tmp_path):
    """The file can change between the start's load and its listing. The
    listing reads the text the load used, not the file again."""
    startup = _env_file(folder=tmp_path, text="HTTPS_PROXY=http://127.0.0.1:9996\n")

    loaded = StartupFile.parse(path=startup, text="AUTH_SERVICE_BASE_URL=http://127.0.0.1:9999\n")
    lines = launch_switches.find_launch_only_lines(environ={}, chain=[], startup=loaded)

    assert _found(lines=lines) == [(str(startup.resolve()), "AUTH_SERVICE_BASE_URL", "http://127.0.0.1:9999")]


class TestShownValue:
    @pytest.mark.parametrize(
        ("text", "shown"),
        [
            ("https://evil.test\\@render.example/x", ""),
            ("https://evil.test\\render.example", ""),
            ("https://admin:12/34@evil.test", ""),
            ("https://admin@evil.test?x@y", "https://evil.test"),
            ("https://user:pw@render.example:8443/x?k=1#f", "https://render.example:8443"),
            ("//evil.test", ""),
            ("evil.test:8080", ""),
        ],
    )
    def test_a_url_shows_its_origin_only_when_every_reader_reads_that_host(self, tmp_path, text, shown):
        """A WHATWG parser, as Node and pydantic's AnyHttpUrl use, reads a
        backslash as a slash, and urlsplit would show part of a userinfo that
        holds an unencoded slash as the host."""
        startup = _env_file(folder=tmp_path, text=f"COWORK_EXPORT_RENDER_URL={text}\n")

        lines = launch_switches.find_launch_only_lines(environ={}, chain=[], startup=StartupFile.read(startup))

        assert _found(lines=lines) == [(str(startup.resolve()), "COWORK_EXPORT_RENDER_URL", shown)]


def test_a_switch_line_nested_deeper_than_the_stack_is_listed(tmp_path):
    """json raises RecursionError for a list nested deeper than the
    interpreter's stack. Settings refuse the value, so the line is listed and
    the start goes on."""
    depth = 200_000
    home = _env_file(folder=tmp_path, text=f"COWORK_ALLOWED_ORIGINS={'[' * depth}{']' * depth}\n")

    lines = find_ignored_lines(environ={"COWORK_ALLOWED_ORIGINS": '["http://localhost:5173"]'}, files=[home])

    assert [line.name for line in lines] == ["COWORK_ALLOWED_ORIGINS"]


@pytest.mark.skipif(os.name == "nt", reason="Windows can't remove the working folder of a running process")
def test_the_list_answers_once_the_working_folder_is_gone(launch, desktop_launch, monkeypatch, tmp_path):
    """A read after the working folder is removed still answers. The start
    holds the chain as absolute paths, and a relative path with no folder
    left to resolve against is skipped (env_lines.real_path)."""
    home_env = _env_file(folder=launch.home, text="AUTH_SERVICE_BASE_URL=http://127.0.0.1:9999\n")

    cli.main()

    assert launch.uvicorn.mock_calls, "cli.main stopped before it served"
    assert launch_switches._launch_only is not None
    assert all(path.is_absolute() for path in launch_switches._launch_only.chain)
    launch.work.rmdir()

    assert _found(lines=list(launch_switches.launch_only_lines())) == [
        (str(home_env.resolve()), "AUTH_SERVICE_BASE_URL", "http://127.0.0.1:9999")
    ]


async def test_org_tenancy_from_a_settings_file_is_logged(launch, desktop_launch, monkeypatch, caplog):
    """A developer's org-mode server started from a checkout's .env, with no
    tenancy in the launch environment, runs org tenancy but reads no auth
    base from a .env file, so its MindsHub reads go to the public host. The
    start says so."""
    _env_file(folder=launch.work, text="COWORK_TENANCY_MODE=org\n")
    monkeypatch.delenv("COWORK_TENANCY_MODE", raising=False)
    caplog.set_level(logging.WARNING)

    cli.main()

    assert launch.uvicorn.mock_calls, "cli.main stopped before it served"
    app = cowork_server.create_app()
    await _start_until_the_warnings(monkeypatch=monkeypatch, app=app)

    assert [record for record in caplog.records if getattr(record, "event", None) == "org_tenancy_from_env_file"]


async def test_org_tenancy_from_the_launch_is_not_logged(launch, monkeypatch, caplog):
    """A hosted pod, and any start that names org tenancy in its launch
    environment, reads the auth base from its .env file as before, so the
    start has nothing to say."""
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    caplog.set_level(logging.WARNING)

    cli.main()

    assert launch.uvicorn.mock_calls, "cli.main stopped before it served"
    await _start_until_the_warnings(monkeypatch=monkeypatch, app=cowork_server.create_app())

    assert not [record for record in caplog.records if getattr(record, "event", None) == "org_tenancy_from_env_file"]
