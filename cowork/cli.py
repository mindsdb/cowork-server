"""CLI entry points for cowork server and developer setup commands."""

import atexit
import functools
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import NoReturn

import uvicorn
from uvicorn.main import STARTUP_FAILURE

from cowork import app_secret
from cowork.common.launch_environment import scrub_launch_environment
from cowork.common.settings.app_settings import (
    EXPORT_PDF_ENGINE_VAR,
    EXPORT_RENDER_URL_VAR,
    get_app_settings,
    get_export_pdf_settings,
)
from cowork.dev_setup import run_dev_setup

# Long enough for in-flight requests to finish, short enough that a supervisor
# never has to escalate to SIGKILL.
SHUTDOWN_GRACE_SECONDS = 5
# Once the desktop app's pipe closes, nobody reads the responses still open,
# so the wait for them shrinks to this and leaves the rest of the time to the
# app's lifespan shutdown, which ends the turns in progress.
STDIN_CLOSED_DRAIN_SECONDS = 1
# How long after the desktop app's pipe closes the process ends, whatever its
# shutdown is still doing: under the 5 s a stopped server has to go.
STDIN_CLOSED_EXIT_SECONDS = 4.5

_log = logging.getLogger(__name__)


def main() -> None:
    # Read the PDF export settings before the .env file below joins the
    # environment: they come from the environment the server started with.
    # On the desktop that file can be <COWORK_HOME>/.env, which
    # POST /settings/raw writes.
    get_export_pdf_settings()
    # Taken from the spawn environment only, before the .env file below joins
    # it: that file is writable by agent code.
    stdin_protocol = os.environ.get(app_secret.STDIN_FLAG)
    # The launch hand-off comes first, before anything else could read stdin,
    # and whatever the settings say about tenancy: the .env file could
    # otherwise name org tenancy to skip it. A hand-off that is missing, late
    # or incomplete stops the start with one line naming the problem.
    if stdin_protocol == str(app_secret.HANDOFF_PROTOCOL):
        try:
            app_secret.read_handoff_from_stdin()
        except app_secret.LaunchHandoffError as error:
            raise SystemExit(f"{app_secret.SERVER_REFUSAL_PREFIX}{error}") from None
    started_with = {name: os.environ.get(name) for name in (EXPORT_PDF_ENGINE_VAR, EXPORT_RENDER_URL_VAR)}
    try:
        from dotenv import load_dotenv
        load_dotenv(override=False)
    except ImportError:
        pass
    # Whatever reads these variables from here on sees the PDF settings the
    # server started with, as does the copy the scrub below captures.
    for name, value in started_with.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    settings = get_app_settings()
    # The desktop app always runs local tenancy, so a hand-off start whose
    # settings name org tenancy got that from the .env file, which agent code
    # can write. It stops here with one line the desktop shows; create_app
    # refuses the same start for a caller that builds the app directly.
    if app_secret.held_handoff() is not None and settings.tenancy_mode == "org":
        raise SystemExit(
            f"{app_secret.SERVER_REFUSAL_PREFIX}the desktop app's launch hand-off needs local tenancy, "
            "and the settings name org tenancy (COWORK_TENANCY_MODE)"
        )
    if stdin_protocol == str(app_secret.SECRET_PROTOCOL) and settings.tenancy_mode != "org":
        app_secret.read_from_stdin()
    # Every process this server starts inherits its environment: git, project
    # commands, terminals, the Codex app-server and anton's cells. Move this
    # server's own COWORK_* and MINDSHUB_* variables out of it, now that the
    # cached settings hold them; the server reads them from
    # cowork.common.launch_environment from here on.
    scrub_launch_environment()
    port = settings.port
    host = settings.host
    # A SIGTERM from the desktop, a logout or a system shutdown must end the
    # process even while a task's event stream is still open; without a bound
    # uvicorn waits for that connection forever and keeps the port.
    config = uvicorn.Config(
        "cowork.server:app",
        host=host,
        port=port,
        reload=False,
        # Left unset, uvicorn takes a worker count from WEB_CONCURRENCY, which
        # the .env file can set, and each worker process reads the PDF
        # settings afresh. Server.run below runs this process alone either
        # way; the count keeps the config saying so.
        workers=1,
        log_config=str(Path(__file__).with_name("logging.json")),
        timeout_graceful_shutdown=SHUTDOWN_GRACE_SECONDS,
    )
    server = uvicorn.Server(config)
    stdin_closed = threading.Event()
    # Only when the launch hand-off says the desktop holds stdin open.
    app_secret.watch_pipe(
        on_closed=functools.partial(_stop_for_closed_stdin, server=server, stdin_closed=stdin_closed)
    )
    # What uvicorn.run does for one process without reload.
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    if stdin_closed.is_set():
        _end_after_closed_stdin(code=0 if server.started else STARTUP_FAILURE)
    if not server.started:
        sys.exit(STARTUP_FAILURE)


def _stop_for_closed_stdin(*, server: uvicorn.Server, stdin_closed: threading.Event) -> None:
    """Stop the server the way a SIGTERM does, then end the process if its
    shutdown runs past STDIN_CLOSED_EXIT_SECONDS.

    Runs on the thread that watches stdin (cowork.app_secret.watch_pipe),
    which is a daemon thread, so a shutdown that finishes in time ends the
    process (_end_after_closed_stdin) before the wait below does. A forced
    exit skips what the lifespan shutdown had left, such as closing Code mode
    runtimes and launched artifact backends, and the exit handlers.
    """
    stdin_closed.set()
    # Uvicorn reads the bound when its shutdown starts, after should_exit.
    server.config.timeout_graceful_shutdown = STDIN_CLOSED_DRAIN_SECONDS
    server.should_exit = True
    time.sleep(STDIN_CLOSED_EXIT_SECONDS)
    _log.error(
        "Server shutdown overran after the desktop app closed stdin; exiting now",
        extra={"event": "desktop_stdin_closed_forced_exit"},
    )
    os._exit(1)


def _end_after_closed_stdin(*, code: int) -> NoReturn:
    """End the process once the server stopped because the desktop app
    closed stdin, without the interpreter's teardown.

    The exit handlers run first, as at a normal exit (logging's flush,
    multiprocessing's child cleanup, weakref finalizers). The teardown after
    them only frees this server's objects, which takes several seconds of CPU
    and would carry the exit past 5 s; it persists nothing. Python threads
    stop running during that teardown, so _stop_for_closed_stdin's deadline
    could not cut it short either.
    """
    atexit._run_exitfuncs()
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.flush()
    os._exit(code)


def dev_setup_main() -> None:
    """Run local dev setup (schema create + base seed data)."""
    run_dev_setup()


if __name__ == "__main__":
    main()
