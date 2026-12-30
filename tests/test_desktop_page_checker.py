"""The desktop app's browser loads the pages anton checks."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

import pytest

from anton.core.artifacts import render_check
from anton.core.backends.sandbox import CellSandbox
from anton.core.backends.seatbelt import SeatbeltSandbox

from cowork.common.settings.app_settings import get_app_settings
from cowork.page_checker import APP_ENV_VAR, BROWSER_ENV_VAR, page_checker_kwargs

# Per test, not importorskip: a run of only the service tests fails when a whole file skips.
_HAS_CHECKERS = importlib.util.find_spec("anton.core.artifacts.page_checker") is not None
pytestmark = pytest.mark.skipif(not _HAS_CHECKERS, reason="the installed anton takes no page checker")

if _HAS_CHECKERS:
    from anton.core.artifacts.page_checker import PageCheckRequest

    from cowork.services import desktop_page_checker
    from cowork.services.desktop_page_checker import DesktopPageChecker

HOSTS = ("cdn.example.test", "data.example.test")


@dataclasses.dataclass
class _NewConfig:
    page_checker: object = None


@pytest.fixture(autouse=True)
def desktop(monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.delenv("COWORK_TRUST_IDENTITY_HEADERS", raising=False)
    monkeypatch.delenv(render_check.RENDER_CHECK_ENV_VAR, raising=False)
    monkeypatch.setenv(BROWSER_ENV_VAR, sys.executable)
    monkeypatch.delenv(APP_ENV_VAR, raising=False)
    get_app_settings.cache_clear()
    yield
    get_app_settings.cache_clear()


@pytest.fixture
def org_mode(monkeypatch):
    monkeypatch.setenv("COWORK_TENANCY_MODE", "org")
    get_app_settings.cache_clear()


@pytest.fixture
def page(tmp_path) -> Path:
    path = tmp_path / "project" / "reports" / "page.html"
    path.parent.mkdir(parents=True)
    path.write_text("<h1>Sales</h1>")
    return path


@pytest.fixture
def browser(monkeypatch):
    """The browser's stand-in: ``answer`` is what it prints, ``visit`` runs while it is open."""
    runs = SimpleNamespace(envs=[], commands=[], answer={}, stdout=None, returncode=0, visit=lambda target: None)

    def run(command, *, env, **_):
        runs.envs.append(env)
        runs.commands.append(command)
        runs.visit(env["ANTON_HTML_LINT_TARGET"])
        stdout = runs.stdout
        if stdout is None:
            stdout = f"noise\nRESULT_JSON_START\n{json.dumps(runs.answer)}\nRESULT_JSON_END\n"
        return subprocess.CompletedProcess(command, runs.returncode, stdout, "")

    monkeypatch.setattr(desktop_page_checker.subprocess, "run", run)
    return runs


def _checker() -> DesktopPageChecker:
    return DesktopPageChecker(sys.executable)


def _seatbelt(page: Path, tmp_path: Path) -> SeatbeltSandbox:
    return SeatbeltSandbox(
        project_dir=page.parents[1], private_dir=tmp_path / "private", denied_roots=(tmp_path / "denied",),
    )


def _status(url: str, **headers: str) -> int:
    try:
        with urlopen(Request(url, headers=headers), timeout=2) as response:
            return response.status
    except HTTPError as error:
        return error.code


# ─── Who gets the checker ─────────────────────────────────────────


def test_an_anton_that_takes_a_checker_gets_the_apps_browser():
    assert isinstance(page_checker_kwargs(_NewConfig)["page_checker"], DesktopPageChecker)


def test_a_render_check_service_keeps_the_checks(monkeypatch):
    monkeypatch.setenv(render_check.RENDER_CHECK_ENV_VAR, "http://render.test")
    assert page_checker_kwargs(_NewConfig) == {}


def test_a_shared_deployment_starts_no_browser(org_mode, browser, page):
    assert page_checker_kwargs(_NewConfig) == {}
    with pytest.raises(RuntimeError, match="not available"):
        _checker().load(PageCheckRequest(path=page))
    assert browser.commands == []


def test_a_checker_that_cannot_be_built_never_fails_the_turn(monkeypatch):
    def broken():
        raise RuntimeError("boom")

    monkeypatch.setattr(render_check, "configured_url", broken)
    assert page_checker_kwargs(_NewConfig) == {}


# ─── What the browser is asked ────────────────────────────────────


def test_a_page_is_loaded_with_the_hosts_it_may_reach(browser, page, monkeypatch):
    monkeypatch.chdir(page.parent)
    assert _checker().check(PageCheckRequest(path=Path("page.html"), hosts=HOSTS)) == []
    env = browser.envs[0]
    assert env["ANTON_HTML_LINT_TARGET"] == str(page.resolve())
    assert env["ANTON_HTML_LINT_HOSTS"] == ",".join(HOSTS)
    assert (env["ANTON_HTML_LINT_STATIC"], env["ANTON_HTML_LINT_HTTP_ONLY"]) == ("1", "0")
    # A bare Electron runs the script it is given first.
    assert browser.commands[0][:2] == [sys.executable, env["ANTON_HTML_LINT_RUNNER"]]
    assert Path(env["ANTON_HTML_LINT_RUNNER"]).is_file()


def test_an_app_run_from_source_loads_the_page_itself(browser, page, monkeypatch):
    monkeypatch.setenv(APP_ENV_VAR, "/src/cowork/dist/main/main/index.js")
    assert _checker().check(PageCheckRequest(path=page)) == []
    assert browser.commands[0][:2] == [sys.executable, "/src/cowork/dist/main/main/index.js"]


def test_a_running_app_is_loaded_by_its_address(browser):
    url = "http://127.0.0.1:5555/"
    assert _checker().check(PageCheckRequest(url=url)) == []
    env = browser.envs[0]
    assert env["ANTON_HTML_LINT_TARGET"] == url
    assert env["ANTON_HTML_LINT_STATIC"] == "0"


def test_only_web_addresses_are_loaded(browser):
    assert _checker().check(PageCheckRequest(url="file:///etc/hosts")) is None
    assert browser.commands == []


def test_a_sandboxed_page_is_served_with_only_the_files_the_agent_may_read(browser, page, tmp_path, monkeypatch):
    monkeypatch.setenv("COWORK_AUTH_TOKEN", "secret")
    project = page.parents[1]
    (project / "style.css").write_text("h1{}")
    (tmp_path / "outside.txt").write_text("private")
    (project / "link.txt").symlink_to(tmp_path / "outside.txt")
    seen = {}

    def visit(target):
        seen["page"] = urlopen(target, timeout=2).read()
        for name in ("../style.css", "missing.js", "../link.txt", "%2e%2e/%2e%2e/outside.txt", "/reports/page.html"):
            seen[name] = _status(urljoin(target, name))
        seen["other host"] = _status(target, Host="evil.test")

    browser.visit = visit
    policy = _seatbelt(page, tmp_path)
    assert _checker().check(PageCheckRequest(path=page, read_policy=policy, hosts=HOSTS)) == []
    assert seen == {
        "page": b"<h1>Sales</h1>", "../style.css": 200, "missing.js": 404, "../link.txt": 404,
        "%2e%2e/%2e%2e/outside.txt": 404, "/reports/page.html": 404, "other host": 404,
    }
    env = browser.envs[0]
    assert "COWORK_AUTH_TOKEN" not in env
    assert (env["ANTON_HTML_LINT_STATIC"], env["ANTON_HTML_LINT_HTTP_ONLY"]) == ("1", "1")
    assert env["ANTON_HTML_LINT_TARGET"] == env["ANTON_HTML_LINT_SCOPE"] + "page.html"


def test_a_file_the_policy_refuses_is_not_served(browser, page, tmp_path, monkeypatch):
    # A desktop policy grants its whole project, so the refusal is made here.
    allows_read = SeatbeltSandbox.allows_read
    monkeypatch.setattr(
        SeatbeltSandbox, "allows_read", lambda self, path: Path(path).name != "refused.js" and allows_read(self, path),
    )
    for name in ("allowed.js", "refused.js"):
        (page.parent / name).write_text("1")
    seen = {}

    def visit(target):
        seen.update({name: _status(urljoin(target, name)) for name in ("allowed.js", "refused.js")})

    browser.visit = visit
    assert _checker().check(PageCheckRequest(path=page, read_policy=_seatbelt(page, tmp_path))) == []
    assert seen == {"allowed.js": 200, "refused.js": 404}


def test_the_shared_server_sandbox_is_refused(browser, page, tmp_path):
    project, home, tmp = page.resolve().parents[1], tmp_path.resolve() / "home", tmp_path.resolve() / "tmp"
    home.mkdir()
    tmp.mkdir()
    policy = CellSandbox(project_dir=project, home_dir=home, tmp_dir=tmp, user_name="person")
    assert policy.allows_read(page.resolve())
    checker = _checker()
    assert checker.check(PageCheckRequest(path=page, read_policy=policy)) is None
    assert browser.commands == []
    assert not checker.exists(sandboxed=True) and not checker.can_load(sandboxed=True)
    assert "sandbox" in checker.skip_reason(sandboxed=True)


# ─── What it answers ──────────────────────────────────────────────


def test_what_the_browser_reports_becomes_findings(browser, page):
    browser.answer = {
        "consoleErrors": [{"message": "x is undefined", "line": 3}, {"message": "no line"}],
        "failedRequests": [{"url": "missing.js", "error": "404"}],
        "blockedRequests": [{"url": "https://evil.test/a.js"}],
        "crashed": True,
        "overlaps": [{"a": f"a{n}", "b": "b"} for n in range(7)],
        "emptyPage": True,
    }
    browser.answer["overlaps"].insert(1, "not a pair")
    findings = _checker().check(PageCheckRequest(path=page))
    assert [f.kind for f in findings] == (
        ["console_error"] * 2 + ["failed_request", "blocked_request", "crashed"] + ["overlap"] * 4 + ["empty_page"]
    )
    assert findings[0].detail == "x is undefined (line 3)"
    assert findings[1].detail == "no line"
    assert "missing.js" in findings[2].detail and "404" in findings[2].detail


@pytest.mark.parametrize("stdout", ["", "RESULT_JSON_START\n{", "RESULT_JSON_START\n{nope\nRESULT_JSON_END",
                                    'RESULT_JSON_START\n{"consoleErrors": ["text"]}\nRESULT_JSON_END'])
def test_an_unreadable_answer_is_not_a_clean_page(browser, page, stdout):
    browser.stdout = stdout
    assert _checker().check(PageCheckRequest(path=page)) is None


def test_a_browser_that_crashes_is_logged_without_its_output(browser, page, caplog):
    browser.stdout, browser.returncode = "private page text", -11
    with caplog.at_level(logging.WARNING, logger=desktop_page_checker.__name__):
        assert _checker().check(PageCheckRequest(path=page)) is None
    record, = caplog.records
    assert "SIGSEGV" in record.getMessage() and "private" not in record.getMessage()
    assert record.reason == "no_result"


@pytest.mark.parametrize(("error", "reason"), [
    (subprocess.TimeoutExpired("browser", 8), "timeout"), (PermissionError("/private/path"), "spawn_failed"),
])
def test_a_browser_that_does_not_run_gives_no_answer(monkeypatch, page, caplog, error, reason):
    def run(*_, **__):
        raise error

    monkeypatch.setattr(desktop_page_checker.subprocess, "run", run)
    with caplog.at_level(logging.WARNING, logger=desktop_page_checker.__name__):
        assert _checker().check(PageCheckRequest(path=page)) is None
    assert [record.reason for record in caplog.records] == [reason]


def test_a_missing_browser_is_reported_not_ignored(page):
    checker = DesktopPageChecker("/no/such/browser")
    assert checker.exists(sandboxed=False) and not checker.can_load(sandboxed=False)
    assert checker.check(PageCheckRequest(path=page)) is None
    assert "/no/such/browser" in checker.skip_reason(sandboxed=False)


def test_the_quick_editor_checks_a_page_in_the_apps_browser(browser, page):
    from anton.core.artifact_editor import checkers

    chain = checkers.select_checker("html-app", slug="sales", **page_checker_kwargs(checkers.select_checker))
    used = [getattr(checker, "page_checker", None) for checker in chain.checkers]
    assert any(isinstance(checker, DesktopPageChecker) for checker in used)
