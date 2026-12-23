"""Loads a page in the desktop app's own Chromium for anton's page checks.

The app's binary, started with ANTON_HTML_LINT_* set, loads one page headless,
prints what went wrong and exits (cowork's src/main/html-lint-host.ts). Under
the desktop sandbox the page is served over loopback, so the browser gets only
the files the agent's code could read itself.
"""

from __future__ import annotations

import http.server
import json
import mimetypes
import os
import secrets
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from anton.core.artifacts import html_lint
from anton.core.artifacts.file_io import artifact_io_paths
from anton.core.artifacts.html_lint import HtmlFinding
from anton.core.artifacts.page_checker import PageChecker, PageCheckRequest
from anton.core.backends.sandbox import agent_env
from anton.core.backends.seatbelt import SeatbeltSandbox
from anton.utils.datasources import scrub_output
from anton.utils.nofollow import open_read_nofollow

from cowork.common.logger import get_logger
from cowork.services.artifacts import _org_mode

logger = get_logger(__name__)

TIMEOUT_SECONDS = 8
_MAX_OVERLAPS = 5
_RESULT_START = "RESULT_JSON_START"
_RESULT_END = "RESULT_JSON_END"
# The desktop app sets it when it runs from source: the app a bare Electron loads.
APP_ENV_VAR = "ANTON_HTML_LINT_APP"
# What a bare Electron loads for a desktop app that names none. A packaged app loads only itself.
_RUNNER_SCRIPT = Path(html_lint.__file__).with_name("_html_lint_runner.js")


class DesktopPageChecker(PageChecker):
    """The app's browser. It runs outside any sandbox, so it refuses a session under the shared-server one."""

    renders_preview = False

    def __init__(self, browser: str) -> None:
        self._configured = browser

    def exists(self, *, sandboxed: bool) -> bool:
        # A configured browser that is missing still counts, so its failure is reported.
        return not sandboxed

    def can_load(self, *, sandboxed: bool) -> bool:
        return not sandboxed and self._browser() is not None

    def skip_reason(self, *, sandboxed: bool) -> str:
        if sandboxed:
            return "skipped: agent code runs in a sandbox on this deployment, which starts no browser"
        if self._browser() is None:
            return f"the app's browser was not found (not a file, not on PATH): {self._configured!r}"
        return (
            "the app's browser started but the check produced no result "
            f"(timeout of {TIMEOUT_SECONDS}s, crash or malformed output)"
        )

    def load(self, request: PageCheckRequest) -> list[HtmlFinding] | None:
        policy = request.read_policy
        if policy is not None and not isinstance(policy, SeatbeltSandbox):
            return None
        if request.url is not None:
            if not request.url.lower().startswith(("http://", "https://")):
                return None
            return self._run(request.url, policy=policy)
        if policy is None:
            # Absolute: Electron resolves a relative path against its own folder.
            return self._run(str(request.path.resolve()), policy=None, hosts=request.hosts)
        with _page_origin(request.path, policy) as (url, scope):
            return self._run(url, policy=policy, scope=scope, hosts=request.hosts)

    def _browser(self) -> str | None:
        if os.path.isfile(self._configured) and os.access(self._configured, os.X_OK):
            return self._configured
        return shutil.which(self._configured)

    def _run(
        self, target: str, *, policy: SeatbeltSandbox | None, scope: str | None = None,
        hosts: tuple[str, ...] | None = None,
    ) -> list[HtmlFinding] | None:
        """Run the browser on a path or a URL. ``scope`` is the URL prefix failures count under;
        ``hosts``, set for a static page, are the only external hosts it may reach."""
        if _org_mode():
            raise RuntimeError("Checking a page in the app's browser is not available on this deployment.")
        browser = self._browser()
        if browser is None:
            return None
        env = {
            **(os.environ if policy is None else agent_env(os.environ, host_basics=True)),
            "ANTON_HTML_LINT_HTTP_ONLY": "0" if policy is None else "1",
            "ANTON_HTML_LINT_TARGET": target,
            "ANTON_HTML_LINT_STATIC": "0" if hosts is None else "1",
            "ANTON_HTML_LINT_HOSTS": ",".join(hosts or ()),
            "ANTON_HTML_LINT_RUNNER": str(_RUNNER_SCRIPT),
        }
        if scope:
            env["ANTON_HTML_LINT_SCOPE"] = scope
        # The last switch keeps Electron off X11, whose cursor code crashes on a long HOME.
        app = os.environ.get(APP_ENV_VAR) or str(_RUNNER_SCRIPT)
        command = [browser, app, "--headless=new", "--disable-gpu", "--ozone-platform=headless"]
        started = time.monotonic()
        try:
            proc = subprocess.run(
                command, env=env, capture_output=True, timeout=TIMEOUT_SECONDS, text=True,
                encoding="utf-8", errors="replace",
            )
        except OSError as exc:
            return _no_result("spawn_failed", started, error_class=type(exc).__name__)
        except subprocess.TimeoutExpired:
            return _no_result("timeout", started)
        result = _read_result(proc.stdout)
        if result is None:
            return _no_result("no_result", started, returncode=proc.returncode)
        try:
            return _findings(result)
        except Exception as exc:  # noqa: BLE001 - the block parsed but has another shape
            return _no_result("malformed_result", started, error_class=type(exc).__name__)


@contextmanager
def _page_origin(page: Path, policy: SeatbeltSandbox) -> Iterator[tuple[str, str]]:
    """Serve the project on loopback under an unguessable path for one check.

    Yields the page's URL and its folder's, which failures count under. The page keeps
    its place in the project, so ``../style.css`` still resolves."""
    root, folder = artifact_io_paths(page.parent, policy)
    base = policy.project_dir
    page_dir = folder.relative_to(base)
    prefix = f"/{secrets.token_urlsafe(24)}/"

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def do_GET(self) -> None:
            path = unquote(urlsplit(self.path).path)
            relative = Path(path.removeprefix(prefix))
            allowed_host = f"127.0.0.1:{self.server.server_port}"
            if (
                self.headers.get("Host") != allowed_host or not path.startswith(prefix)
                or relative.is_absolute() or ".." in relative.parts or not relative.parts
            ):
                self.send_error(404)
                return
            try:
                target = _listed_entry(base, relative)
                if target is None or not policy.allows_read(target):
                    raise PermissionError
                fd = open_read_nofollow(root, target)
            except (OSError, ValueError):
                self.send_error(404)
                return
            with os.fdopen(fd, "rb") as asset:
                self.send_response(200)
                self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
                self.send_header("Content-Length", str(os.fstat(fd).st_size))
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                shutil.copyfileobj(asset, self.wfile)

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        try:
            origin = f"http://127.0.0.1:{server.server_port}{prefix}"
            scope = origin + (quote(page_dir.as_posix()) + "/" if page_dir.parts else "")
            yield origin + quote((page_dir / page.name).as_posix()), scope
        finally:
            server.shutdown()
            thread.join()


def _listed_entry(base: Path, relative: Path) -> Path | None:
    """``relative`` under ``base``, each name taken from its folder's listing and never from the request."""
    current = base
    for name in relative.parts:
        listed = next((entry for entry in os.listdir(current) if entry == name), None)
        if listed is None:
            return None
        current = current / listed
    return current


def _no_result(
    reason: str, started: float, *, error_class: str | None = None, returncode: int | None = None,
) -> None:
    """Log why a check gave nothing. Never the browser's output, which can hold paths and page text."""
    extra: dict[str, object] = {
        "event": "html_lint_failed", "reason": reason,
        "duration_ms": round((time.monotonic() - started) * 1000),
    }
    if error_class is not None:
        extra["error_class"] = error_class
    if returncode is None:
        logger.warning("The page check gave no result", extra=extra)
        return
    # The only argument is the exit code, so the formatter may keep it.
    extra["_diagnostic_safe_template"] = True
    logger.warning("The page check gave no result: browser exit %s", _describe_exit(returncode), extra=extra)


def _describe_exit(returncode: int) -> str:
    try:
        return f"{returncode} ({signal.Signals(-returncode).name})" if returncode < 0 else str(returncode)
    except ValueError:
        return str(returncode)


def _read_result(stdout: str) -> dict | None:
    _, started, rest = stdout.partition(_RESULT_START)
    blob, ended, _ = rest.partition(_RESULT_END)
    if not started or not ended:
        return None
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _findings(result: dict) -> list[HtmlFinding]:
    """anton's findings for what the runner reported, credentials removed."""
    found: list[tuple[str, str]] = []
    for error in result.get("consoleErrors") or []:
        message, line = error.get("message", ""), error.get("line")
        found.append(("console_error", f"{message} (line {line})" if line else message))
    for failed in result.get("failedRequests") or []:
        found.append(("failed_request", f"{failed.get('url', '?')} ({failed.get('error', 'unknown error')})"))
    for blocked in result.get("blockedRequests") or []:
        found.append(("blocked_request", blocked.get("url", "?")))
    if result.get("crashed"):
        found.append(("crashed", "renderer process crashed while loading the page"))
    for pair in (result.get("overlaps") or [])[:_MAX_OVERLAPS]:
        if isinstance(pair, dict):
            found.append(("overlap", f"\"{pair.get('a', '?')}\" and \"{pair.get('b', '?')}\""))
    if result.get("emptyPage"):
        found.append((
            "empty_page",
            "page rendered with no visible text or elements: could be intentional (content added later) "
            "or a sign the markup/script is broken; worth opening to confirm",
        ))
    return [HtmlFinding(kind=kind, detail=scrub_output(detail)) for kind, detail in found]
