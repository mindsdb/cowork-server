"""PDF export settings come from the process environment only, and a bad one stops the start."""
from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel

from cowork import cli
from cowork.common.launch_environment import launch_value
from cowork.common.settings.app_settings import (
    EXPORT_PDF_ENGINE_VAR,
    EXPORT_RENDER_URL_VAR,
    AppSettings,
    _env_file_chain,
    get_export_pdf_settings,
    load_export_pdf_settings,
)
from cowork.page_checker import APP_ENV_VAR
from cowork.schemas.artifact_export import ExportPdfSettings
from cowork.server import create_app
from cowork.services.connectors import connector_test_run
from cowork.services.connectors.connector_test_run import (
    ALLOWLIST_ENV,
    CA_FILE_ENV,
    private_allowlist,
    started_certificates,
)


class RenderUrlCases(BaseModel, frozen=True):
    """The tables of render_pdf_cases.yaml this file reads."""

    refused_render_urls: list[str]
    accepted_render_urls: list[str]


CASES = RenderUrlCases.model_validate(
    yaml.safe_load((Path(__file__).parent / "fixtures" / "render_pdf_cases.yaml").read_text(encoding="utf-8"))
)

PDF_LINES = f"{EXPORT_PDF_ENGINE_VAR}=render\n{EXPORT_RENDER_URL_VAR}=http://127.0.0.1:9000\n"

# Several tests run cowork.cli.main in this process, which moves the
# server's own variables out of the environment.
pytestmark = pytest.mark.usefixtures("launch_environment_restored")


@pytest.fixture(autouse=True)
def _no_pdf_settings(monkeypatch):
    # setenv first so monkeypatch removes whatever a test or a .env load adds.
    for name in (EXPORT_PDF_ENGINE_VAR, EXPORT_RENDER_URL_VAR):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    get_export_pdf_settings.cache_clear()
    yield
    get_export_pdf_settings.cache_clear()


def test_an_unset_engine_offers_no_pdf():
    settings = load_export_pdf_settings(environ={})

    assert settings.engine is None
    assert settings.render_url is None


def test_a_render_url_without_the_engine_offers_no_pdf():
    settings = load_export_pdf_settings(environ={EXPORT_RENDER_URL_VAR: "http://127.0.0.1:9000"})

    assert settings.engine is None
    assert settings.render_url is None


@pytest.mark.parametrize("url", CASES.accepted_render_urls)
def test_render_with_an_http_url_turns_pdf_on(url):
    settings = load_export_pdf_settings(environ={EXPORT_PDF_ENGINE_VAR: "render", EXPORT_RENDER_URL_VAR: url})

    assert settings == ExportPdfSettings(engine="render", render_url=url)
    assert str(settings.render_url).rstrip("/") == url.rstrip("/")
    assert settings.timeout_seconds == 60.0
    assert settings.max_pdf_bytes == 48 * 1024 * 1024
    assert settings.max_pages == 500


def test_an_engine_other_than_render_fails_settings_load():
    with pytest.raises(ValueError, match=f"{EXPORT_PDF_ENGINE_VAR} must be 'render' or unset"):
        load_export_pdf_settings(environ={EXPORT_PDF_ENGINE_VAR: "chrome"})


def test_render_without_a_url_refuses_startup(monkeypatch):
    monkeypatch.setenv(EXPORT_PDF_ENGINE_VAR, "render")

    with pytest.raises(ValueError, match=f"needs {EXPORT_RENDER_URL_VAR}"):
        create_app()


@pytest.mark.parametrize("url", CASES.refused_render_urls)
def test_a_render_url_that_isnt_an_http_base_address_refuses_startup(monkeypatch, url):
    monkeypatch.setenv(EXPORT_PDF_ENGINE_VAR, "render")
    monkeypatch.setenv(EXPORT_RENDER_URL_VAR, url)

    with pytest.raises(ValueError, match=EXPORT_RENDER_URL_VAR):
        create_app()


def test_an_engine_other_than_render_refuses_startup(monkeypatch):
    monkeypatch.setenv(EXPORT_PDF_ENGINE_VAR, "chrome")

    with pytest.raises(ValueError, match=EXPORT_PDF_ENGINE_VAR):
        create_app()


def test_the_cli_refuses_to_start_before_serving(monkeypatch, uvicorn_stubbed):
    monkeypatch.setenv(EXPORT_PDF_ENGINE_VAR, "render")
    monkeypatch.setenv(EXPORT_RENDER_URL_VAR, "ftp://render.internal/")

    with pytest.raises(ValueError, match=EXPORT_RENDER_URL_VAR):
        cli.main()
    assert uvicorn_stubbed == []


def test_a_refused_render_url_stays_out_of_the_error():
    """The URL can carry credentials, so the message names the setting instead."""
    with pytest.raises(ValueError) as refused:
        load_export_pdf_settings(
            environ={
                EXPORT_PDF_ENGINE_VAR: "render",
                EXPORT_RENDER_URL_VAR: "ftp://user:secret@render.internal/",
            }
        )
    assert EXPORT_RENDER_URL_VAR in str(refused.value)
    assert "secret" not in str(refused.value)
    assert "render.internal" not in str(refused.value)


def test_pdf_settings_only_in_cowork_home_dotenv_offer_no_pdf(monkeypatch, tmp_path):
    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    (tmp_path / ".env").write_text(PDF_LINES + "COWORK_SERVER_HOST=0.0.0.0\n", encoding="utf-8")

    # The other settings read this file, so it is live.
    assert AppSettings(_env_file=_env_file_chain()).host == "0.0.0.0"
    assert get_export_pdf_settings().engine is None


def test_pdf_settings_only_in_the_dotenv_chain_offer_no_pdf_in_a_fresh_process(tmp_path):
    # A fresh process sets COWORK_HOME before anything imports, so a reader of
    # the .env chain built at import would see <COWORK_HOME>/.env. The working
    # directory is the same folder, so the chain's relative .env is that file too.
    (tmp_path / ".env").write_text(PDF_LINES + "COWORK_SERVER_HOST=0.0.0.0\n", encoding="utf-8")
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in (EXPORT_PDF_ENGINE_VAR, EXPORT_RENDER_URL_VAR)
    }
    env["COWORK_HOME"] = str(tmp_path)
    script = (
        "from cowork.common.settings.app_settings import AppSettings, get_export_pdf_settings\n"
        "print(AppSettings().host)\n"
        "print(get_export_pdf_settings().engine)\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script], env=env, cwd=tmp_path, capture_output=True, text=True, timeout=120
    )

    assert result.returncode == 0, result.stderr
    host, engine = result.stdout.splitlines()[-2:]
    # The other settings read the file in that process, so it is live there.
    assert host == "0.0.0.0"
    assert engine == "None"


def test_pdf_settings_written_through_settings_raw_offer_no_pdf_after_a_restart(monkeypatch, tmp_path, uvicorn_stubbed):
    from cowork.api.v1.endpoints import settings as settings_endpoint
    from cowork.db.session import get_open_session

    env_path = tmp_path / ".env"
    monkeypatch.setattr(settings_endpoint, "_ENV_PATH", env_path)

    async def _no_warm(session, scope=None):
        return False

    monkeypatch.setattr(settings_endpoint, "warm_enabled_model_map", _no_warm)
    session = get_open_session()
    try:
        asyncio.run(
            settings_endpoint.write_raw_settings(settings_endpoint._RawSettingsBody(content=PDF_LINES), session)
        )
    finally:
        session.close()

    _cli_loads_dotenv(monkeypatch, env_path=env_path)
    cli.main()

    # The server read its PDF settings before the .env joined the environment...
    assert get_export_pdf_settings().engine is None
    # ...and the .env's PDF settings never stay there, so a process that reads
    # them afresh offers no PDF either.
    assert EXPORT_PDF_ENGINE_VAR not in os.environ
    assert EXPORT_RENDER_URL_VAR not in os.environ
    assert load_export_pdf_settings(environ=os.environ).engine is None


@pytest.mark.parametrize("started_with", [None, "", "/src/cowork/dist/main/main/index.js"])
def test_a_dotenv_never_names_the_app_a_page_check_loads(monkeypatch, tmp_path, uvicorn_stubbed, started_with):
    # The name becomes the browser's first argument, and agent code can write the file.
    env_path = tmp_path / ".env"
    env_path.write_text(f"{APP_ENV_VAR}=--proxy-server=proxy.example.test:1\nWEB_CONCURRENCY=1\n", encoding="utf-8")
    for name in (APP_ENV_VAR, "WEB_CONCURRENCY"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    if started_with is not None:
        monkeypatch.setenv(APP_ENV_VAR, started_with)
    _cli_loads_dotenv(monkeypatch, env_path=env_path)

    cli.main()

    assert os.environ["WEB_CONCURRENCY"] == "1"  # the file was loaded
    assert os.environ.get(APP_ENV_VAR) == started_with


def test_a_dotenv_that_sets_web_concurrency_keeps_the_event_loop_that_starts_subprocesses(
    monkeypatch, tmp_path, uvicorn_stubbed
):
    # uvicorn reads WEB_CONCURRENCY as it builds its Config, after the .env
    # joined the environment. cli.main serves in one process whatever the
    # count, but a count above 1 sets use_subprocess, and on Windows uvicorn
    # then runs the server on the selector event loop, which can't start the
    # subprocesses anton's cells and artifact backends need.
    env_path = tmp_path / ".env"
    env_path.write_text(PDF_LINES + "WEB_CONCURRENCY=2\n", encoding="utf-8")
    monkeypatch.setenv("WEB_CONCURRENCY", "")
    monkeypatch.delenv("WEB_CONCURRENCY")
    _cli_loads_dotenv(monkeypatch, env_path=env_path)

    cli.main()

    assert os.environ["WEB_CONCURRENCY"] == "2"
    assert [(config.workers, config.use_subprocess) for config in uvicorn_stubbed] == [(1, False)]


def test_pdf_settings_the_server_started_with_are_the_ones_it_keeps(monkeypatch, tmp_path, uvicorn_stubbed):
    """The .env's render URL never replaces the one the server started with:
    not in the cached settings, and not in the launch values the server reads
    once the launch has moved its own variables out of the environment."""
    env_path = tmp_path / ".env"
    env_path.write_text(f"{EXPORT_RENDER_URL_VAR}=http://127.0.0.1:9999\n", encoding="utf-8")
    monkeypatch.setenv(EXPORT_PDF_ENGINE_VAR, "render")
    monkeypatch.setenv(EXPORT_RENDER_URL_VAR, "http://127.0.0.1:9000")
    _cli_loads_dotenv(monkeypatch, env_path=env_path)

    cli.main()

    assert EXPORT_PDF_ENGINE_VAR not in os.environ
    assert EXPORT_RENDER_URL_VAR not in os.environ
    assert (launch_value(EXPORT_PDF_ENGINE_VAR), launch_value(EXPORT_RENDER_URL_VAR)) == (
        "render",
        "http://127.0.0.1:9000",
    )
    assert str(get_export_pdf_settings().render_url) == "http://127.0.0.1:9000/"


@pytest.mark.parametrize("started_with", ["10.9.0.0/16", None])
def test_the_connection_test_allowlist_stays_as_the_server_started_with(
    monkeypatch, tmp_path, uvicorn_stubbed, started_with
):
    """<COWORK_HOME>/.env is writable by agent code, so a line there neither
    adds to the operator's list nor creates one."""
    env_path = tmp_path / ".env"
    env_path.write_text(f"{ALLOWLIST_ENV}=10.0.0.0/8\n", encoding="utf-8")
    if started_with is None:
        monkeypatch.delenv(ALLOWLIST_ENV, raising=False)
    else:
        monkeypatch.setenv(ALLOWLIST_ENV, started_with)
    private_allowlist.cache_clear()
    _cli_loads_dotenv(monkeypatch, env_path=env_path)

    try:
        cli.main()

        assert launch_value(ALLOWLIST_ENV) == started_with
        hosts, networks = private_allowlist()
        assert (hosts, [str(n) for n in networks]) == (frozenset(), [started_with] if started_with else [])
    finally:
        os.environ.pop(ALLOWLIST_ENV, None)
        private_allowlist.cache_clear()


def test_the_server_reads_the_connection_test_allowlist_as_it_starts(monkeypatch):
    """A value written to the environment after the start changes nothing."""
    monkeypatch.setenv(ALLOWLIST_ENV, "10.9.0.0/16")
    private_allowlist.cache_clear()
    try:
        create_app()
        monkeypatch.setenv(ALLOWLIST_ENV, "10.0.0.0/8")

        assert [str(n) for n in private_allowlist()[1]] == ["10.9.0.0/16"]
    finally:
        private_allowlist.cache_clear()


def test_the_connection_test_certificate_file_is_the_one_the_cli_started_with(
    monkeypatch, tmp_path, uvicorn_stubbed
):
    """A line in <COWORK_HOME>/.env names no certificate authority for tests."""
    env_path = tmp_path / ".env"
    env_path.write_text(f"{CA_FILE_ENV}={tmp_path / 'planted.pem'}\n", encoding="utf-8")
    monkeypatch.delenv(CA_FILE_ENV, raising=False)
    started_certificates.cache_clear()
    _cli_loads_dotenv(monkeypatch, env_path=env_path)

    try:
        cli.main()

        assert started_certificates() is None
    finally:
        os.environ.pop(CA_FILE_ENV, None)
        started_certificates.cache_clear()


def _forget_the_certificate_start():
    started_certificates.cache_clear()
    connector_test_run._shared_tls_context.cache_clear()


def test_the_server_reads_the_connection_test_certificate_file_as_it_starts(monkeypatch, tmp_path):
    started = tmp_path / "started.pem"
    started.write_text("started", encoding="ascii")
    monkeypatch.setenv(CA_FILE_ENV, str(started))
    _forget_the_certificate_start()
    try:
        create_app()
        monkeypatch.setenv(CA_FILE_ENV, str(tmp_path / "written-later.pem"))

        assert started_certificates().path == str(started)
    finally:
        _forget_the_certificate_start()


def test_a_single_user_install_starts_with_an_unreadable_certificate_file(monkeypatch, tmp_path):
    monkeypatch.setenv(CA_FILE_ENV, str(tmp_path / "missing.pem"))
    _forget_the_certificate_start()
    try:
        create_app()

        assert connector_test_run._tls_verify() is True
    finally:
        _forget_the_certificate_start()


@pytest.mark.parametrize("content", [None, "not a certificate"], ids=["unreadable", "no certificate"])
def test_a_shared_deployment_does_not_start_on_a_certificate_file_it_cannot_use(
    monkeypatch, tmp_path, personal_deployment, content
):
    bundle = tmp_path / "bundle.pem"
    if content is not None:
        bundle.write_text(content, encoding="ascii")
    monkeypatch.setenv(CA_FILE_ENV, str(bundle))
    _forget_the_certificate_start()
    try:
        with pytest.raises(ValueError, match=CA_FILE_ENV):
            create_app()
    finally:
        _forget_the_certificate_start()


def _cli_loads_dotenv(monkeypatch: pytest.MonkeyPatch, *, env_path: Path) -> None:
    """Make the CLI's .env search (find_dotenv) find ``env_path``, which the
    CLI then loads (load_env_file).

    On the desktop the server is installed under COWORK_HOME, so the CLI's
    search finds <COWORK_HOME>/.env walking up from the package.
    """
    monkeypatch.setattr(cli, "find_dotenv", lambda: str(env_path))
