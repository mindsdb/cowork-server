"""CLI entry points for cowork server and developer setup commands."""

import argparse
import atexit
import functools
import io
import logging
import os
import sys
import threading
import time
from collections.abc import Collection, Mapping, Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import NoReturn

import truststore
import uvicorn
from dotenv import find_dotenv, load_dotenv
from uvicorn.main import STARTUP_FAILURE

from cowork import app_secret, launch_switches
from cowork.coding.processes import terminate_descendants
from cowork.common.env_lines import StartupFile, read_dotenv_text
from cowork.common.launch_environment import scrub_launch_environment, scrub_python_launch_environment
from cowork.common.settings.app_settings import (
    AppSettings,
    _launcher_keeps_folders_private,
    get_app_settings,
    get_export_pdf_settings,
    load_env_file,
    settings_env_files,
)
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.realtime.limits import uvicorn_ws_options

# Long enough for in-flight requests to finish, short enough that a supervisor
# never has to escalate to SIGKILL.
SHUTDOWN_GRACE_SECONDS = 5
# The desktop app closes its pipe when it quits or crashes, and also when it
# stops this server. After a quit or a crash nobody reads the responses still
# open. After a stop the window may, but an open event stream never ends by
# itself, so a longer wait would only spend the 5 s the server has to go. The
# wait for open responses shrinks to this, and the rest of the time goes to
# the app's lifespan shutdown, which ends the turns in progress.
STDIN_CLOSED_DRAIN_SECONDS = 1
# How long the process lives once the desktop app's pipe has closed and the
# server has started, whatever its shutdown is still doing. The desktop's stop
# spends up to 1 s asking the server to checkpoint Code mode tasks before it
# sends SIGTERM and closes the pipe, so 1 s plus this, plus the 0.3 s for
# child processes below, stays under the 5 s a stopped server has to go. A
# pipe that closes during startup lets startup finish first
# (_stop_for_closed_stdin).
STDIN_CLOSED_EXIT_SECONDS = 3.5
# How long that forced exit waits for this server's child processes to end
# before it kills them.
STDIN_CLOSED_CHILDREN_SECONDS = 0.3
_STARTED_POLL_SECONDS = 0.05

_log = logging.getLogger(__name__)


def _drop_added_names(*, spawned: Mapping[str, str], folded: Collection[str]) -> list[str]:
    """Delete each name the startup ``.env`` load added to ``os.environ``
    whose ``str.lower()`` spelling is in ``folded``, and return them.
    ``spawned`` is the environment the server started with."""
    names = [name for name in os.environ if name not in spawned and name.lower() in folded]
    for name in names:
        del os.environ[name]
    return names


def _dotenv_disabled() -> bool:
    """Whether python-dotenv's own switch, ``PYTHON_DOTENV_DISABLED``, turns
    ``load_dotenv`` off, read as ``dotenv.main._load_dotenv_disabled`` reads
    it."""
    return os.environ.get("PYTHON_DOTENV_DISABLED", "").casefold() in {"1", "true", "t", "yes", "y"}


def main(argv: Sequence[str] | None = None) -> None:
    """Run the server. ``argv`` defaults to ``sys.argv[1:]``, as the
    ``cowork-server`` console script runs it."""
    _parse_arguments(argv)
    # A packaged desktop drops inherited CA paths. Select the system store
    # for Python's TLS clients before reading settings or importing the app.
    # A context built earlier keeps its original roots.
    truststore.inject_into_ssl()
    # The database module initializes logging and caches application settings.
    # Keep that before the startup file joins the environment and before
    # Uvicorn configures logging, as in the original dev setup import.
    from cowork.db import session  # noqa: F401

    # The environment the server was started with, before the .env file below
    # joins it: settings read it above every .env file, so a .env line for a
    # name set here has no effect.
    spawned = dict(os.environ)
    settings = get_app_settings()
    # Read the PDF export settings before the .env file below joins the
    # environment: they come from the environment the server started with.
    # On the desktop that file can be <COWORK_HOME>/.env, which
    # POST /settings/raw writes.
    get_export_pdf_settings()
    # Taken from the spawn environment only, before the .env file below joins
    # it: that file is writable by agent code.
    stdin_protocol = os.environ.get(app_secret.STDIN_FLAG)
    app_secret.record_launch_protocol(stdin_protocol)
    # The launch hand-off comes first, before anything else could read stdin,
    # and whatever the settings say about tenancy: the .env file could
    # otherwise name org tenancy to skip it. A hand-off that is missing, late
    # or incomplete stops the start with one line naming the problem.
    if stdin_protocol == str(app_secret.HANDOFF_PROTOCOL):
        try:
            app_secret.read_handoff_from_stdin()
        except app_secret.LaunchHandoffError as error:
            raise SystemExit(f"{app_secret.SERVER_REFUSAL_PREFIX}{error}") from None
    # Found and read once, so the lines checked below are the ones loaded
    # here: a second read could see other lines, since the file can change in
    # between and a pipe gives its content once. No file found is "", which
    # loads nothing, and so does python-dotenv's own off switch, which
    # load_dotenv would honor before it opened the file.
    dotenv_path = "" if _dotenv_disabled() else find_dotenv()
    if dotenv_path and _launcher_keeps_folders_private():
        # Keep the desktop's ownership check and recheck any moved data
        # folders. Only the bytes accepted by that read may reach diagnostics.
        startup_text = load_env_file(Path(dotenv_path))
    else:
        startup_text = read_dotenv_text(dotenv_path)
        load_dotenv(stream=io.StringIO(startup_text), override=False)
    startup = StartupFile.parse(path=dotenv_path, text=startup_text) if dotenv_path and startup_text is not None else None
    # Settings fold environment names with str.lower() and keep the last of
    # two spellings, which is the one load_env_file just added. A settings
    # object built from here on reads the environment again: each turn's
    # AntonSettings reads ANTON_* names, so an anton_analytics_enabled=true
    # line would win over the ANTON_ANALYTICS_ENABLED=false the desktop app
    # sets when usage events are off. Drop each name the file spells in
    # another case than a started name; the lifespan logs the names.
    dropped = _drop_added_names(spawned=spawned, folded={name.lower() for name in spawned})
    launch_switches.record_dropped_names(names=dropped)
    # The server takes these names from the environment it started with alone
    # (launch_switches.LAUNCH_ONLY_NAMES): the PDF export settings, the
    # MindsHub auth base and the desktop's auth origin, ENV and the namespace,
    # the publish host and its TLS check, the proxy and CA settings, the TLS
    # key log, the OpenSSL config and the page check's browser and app. Drop
    # each one the file added, in any spelling. load_dotenv never overwrote a started
    # value, so whatever reads them from here on, the copy the scrub below
    # captures included, sees the launch environment's. The Factory owner comes
    # from the launcher alone in the same way: a value the file added can't name
    # the owner.
    #
    # Only the launch environment names org tenancy for the auth-base filter
    # (app_settings.dotenv_may_set_auth_base), which reads the environment
    # from here on: an org tenancy the file added would let every settings
    # .env file set the auth base again. Drop it in any spelling too.
    # Settings still read a tenancy from the files in their chain, and the
    # start lists the line when the file is outside it
    # (launch_switches.find_launch_only_lines).
    _drop_added_names(
        spawned=spawned,
        folded=launch_switches.LAUNCH_ONLY_FOLDED_NAMES
        | {launch_switches.TENANCY_FOLDED_NAME, FACTORY_OWNER_USER_ID_VAR.lower()},
    )
    # The launcher's Factory owner stands as it started, even had the load
    # changed it, so no settings file can name the owner.
    if FACTORY_OWNER_USER_ID_VAR in spawned:
        os.environ[FACTORY_OWNER_USER_ID_VAR] = spawned[FACTORY_OWNER_USER_ID_VAR]
    # anton's own settings read some ANTON_* names from their own chain
    # (launch_switches.find_launch_only_lines). Imported here, as the server
    # imports it anyway, after the drops above.
    from anton.config.settings import AntonSettings

    # The files settings read. The one load_dotenv loaded is checked as well,
    # from the text it loaded.
    settings_files = settings_env_files(AppSettings)
    launch_switches.record_ignored_lines(
        lines=launch_switches.find_ignored_lines(environ=spawned, files=settings_files, startup=startup)
    )
    launch_switches.record_launch_only_lines(
        lines=launch_switches.find_launch_only_lines(
            environ=spawned,
            chain=settings_files,
            startup=startup,
            anton_chain=list(AntonSettings.model_config.get("env_file") or ()),
        ),
        chain=settings_files,
    )
    # The desktop app always runs local tenancy, so a hand-off start whose
    # settings name org tenancy got that from the .env file, which agent code
    # can write. It stops here with one line the desktop shows; create_app
    # refuses the same start for a caller that builds the app directly.
    if app_secret.held_handoff() is not None and settings.tenancy_mode == "org":
        raise SystemExit(
            f"{app_secret.SERVER_REFUSAL_PREFIX}the desktop app's launch hand-off needs local tenancy, "
            "and the settings name org tenancy (COWORK_TENANCY_MODE)"
        )
    # The desktop app sets COWORK_REQUIRE_AUTH=true in the launch environment.
    # A hand-off start whose launch environment turns it off stops here with
    # one line the desktop shows. The same value in a .env file alone does
    # not: with the hand-off create_app keeps the bearer check on whatever the
    # settings say, and agent code can write that file.
    if (
        app_secret.held_handoff() is not None
        and any(name.lower() == "cowork_require_auth" for name in spawned)
        and not settings.require_auth
    ):
        raise SystemExit(
            f"{app_secret.SERVER_REFUSAL_PREFIX}the desktop app's launch hand-off needs bearer auth on, "
            "and the launch environment turns it off (COWORK_REQUIRE_AUTH)"
        )
    if stdin_protocol == str(app_secret.SECRET_PROTOCOL) and settings.tenancy_mode != "org":
        app_secret.read_from_stdin()
    # Every process this server starts inherits its environment: git, project
    # commands, terminals, the Codex app-server and anton's cells. Move this
    # server's own COWORK_* and MINDSHUB_* variables out of it, now that the
    # cached settings hold them. For older desktop launchers, capture any
    # connector secrets that still arrived in the environment too.
    scrub_launch_environment(desktop_handoff=app_secret.held_handoff() is not None)
    scrub_python_launch_environment()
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
        # the .env file can set. Server.run below serves in this process
        # whatever the count, but a count above 1 sets the config's
        # use_subprocess, and on Windows uvicorn then runs the server on the
        # selector event loop, which can't start a subprocess: anton's cells
        # and artifact backends would fail to launch.
        workers=1,
        log_config=str(Path(__file__).with_name("logging.json")),
        timeout_graceful_shutdown=SHUTDOWN_GRACE_SECONDS,
        **uvicorn_ws_options(),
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


def _parse_arguments(argv: Sequence[str] | None) -> None:
    """Answer --help and --version, and refuse any other argument, before
    anything starts: the stdin read, the settings and the database included.
    The server takes its configuration from the environment and .env files
    alone, so a mistyped flag must not start it against a real Cowork home."""
    parser = argparse.ArgumentParser(
        prog="cowork-server",
        description=(
            "Run the Cowork server. It takes no arguments: its configuration comes from the "
            "environment and from <COWORK_HOME>/.env (COWORK_HOME defaults to ~/.cowork)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"cowork-server {_server_version()}")
    parser.parse_args(argv)


def _server_version() -> str:
    try:
        return version("cowork-server")
    except PackageNotFoundError:
        # A source checkout run without installing the package.
        return "unknown"


def _stop_for_closed_stdin(*, server: uvicorn.Server, stdin_closed: threading.Event) -> None:
    """Stop the server the way a SIGTERM does, then end the process if its
    shutdown runs past STDIN_CLOSED_EXIT_SECONDS.

    Runs on the thread that watches stdin (cowork.app_secret.watch_pipe),
    which is a daemon thread, so a shutdown that finishes in time ends the
    process (_end_after_closed_stdin) before the wait below does.

    A pipe that closes while the server is still starting lets the startup
    finish, its migrations included: a migration cut in half can leave a
    database the next start refuses. Uvicorn finishes a startup whatever
    should_exit says and then runs its shutdown, so the deadline counts from
    the moment the server has started. A startup that fails returns from
    Server.run, and cli.main ends the process.

    A forced exit skips what the lifespan shutdown had left, such as closing
    Code mode runtimes and launched artifact backends, and the exit handlers.
    So it first stops this process's child processes, those in sessions of
    their own included.
    """
    stdin_closed.set()
    # Uvicorn reads the bound when its shutdown starts, after should_exit.
    server.config.timeout_graceful_shutdown = STDIN_CLOSED_DRAIN_SECONDS
    server.should_exit = True
    while not server.started:
        time.sleep(_STARTED_POLL_SECONDS)
    time.sleep(STDIN_CLOSED_EXIT_SECONDS)
    _log.error(
        "Server shutdown overran after the desktop app closed stdin; exiting now",
        extra={"event": "desktop_stdin_closed_forced_exit"},
    )
    try:
        terminate_descendants(os.getpid(), timeout=STDIN_CLOSED_CHILDREN_SECONDS)
    except Exception:
        _log.exception("Could not stop the server's child processes before the forced exit")
    os._exit(1)


def _end_after_closed_stdin(*, code: int) -> NoReturn:
    """End the process once the server stopped because the desktop app
    closed stdin, without the rest of the interpreter's exit.

    The exit handlers run first (logging's flush, multiprocessing's child
    cleanup, weakref finalizers). Two steps of a normal exit are skipped.
    The first is threading._shutdown, which runs threading's exit hooks
    (concurrent.futures pools finish their queued work) and joins every
    non-daemon thread. So a non-daemon thread still running here, such as an
    AnyIO worker thread still running a ``def`` route, ends mid-work instead
    of being joined. The second is the teardown that frees this server's
    objects, about 1 to 1.5 s of CPU on a fresh server, which the 5 s budget
    may not have left after the lifespan shutdown. Python threads stop
    running during that teardown, so _stop_for_closed_stdin's deadline could
    not cut it short either.
    """
    atexit._run_exitfuncs()
    for stream in (sys.stdout, sys.stderr):
        if stream is not None:
            stream.flush()
    os._exit(code)


def dev_setup_main() -> None:
    """Run local dev setup (schema create + base seed data)."""
    # Importing the database initializes settings and loads provider clients.
    # Keep this out of the server's imports before it selects its TLS roots.
    from cowork.dev_setup import run_dev_setup

    run_dev_setup()


if __name__ == "__main__":
    main()
