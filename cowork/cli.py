"""CLI entry points for cowork server and developer setup commands."""

import os
from pathlib import Path

import uvicorn
from dotenv import find_dotenv, load_dotenv

from cowork import app_secret, launch_switches
from cowork.common.launch_environment import scrub_launch_environment
from cowork.common.settings.app_settings import (
    EXPORT_PDF_ENGINE_VAR,
    EXPORT_RENDER_URL_VAR,
    AppSettings,
    get_app_settings,
    get_export_pdf_settings,
)
from cowork.dev_setup import run_dev_setup

# Long enough for in-flight requests to finish, short enough that a supervisor
# never has to escalate to SIGKILL.
SHUTDOWN_GRACE_SECONDS = 5


def main() -> None:
    # The environment the server was started with, before the .env file below
    # joins it: settings read it above every .env file, so a .env line for a
    # name set here has no effect.
    spawned = dict(os.environ)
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
    # Found once, so the lines checked below come from the file loaded here.
    # No file found is "", which loads nothing.
    dotenv_path = find_dotenv()
    load_dotenv(dotenv_path, override=False)
    # Settings fold environment names with str.lower() and keep the last of
    # two spellings, which is the one load_dotenv just added. A settings
    # object built from here on reads the environment again: each turn's
    # AntonSettings reads ANTON_* names, so an anton_analytics_enabled=true
    # line would win over the ANTON_ANALYTICS_ENABLED=false the desktop app
    # sets when usage events are off. Drop each name the file spells in
    # another case than a started name; the lifespan logs the names.
    spawned_names = {name.lower() for name in spawned}
    dropped = [name for name in os.environ if name not in spawned and name.lower() in spawned_names]
    for name in dropped:
        del os.environ[name]
    launch_switches.record_dropped_names(names=dropped)
    # Whatever reads these variables from here on sees the PDF settings the
    # server started with, as does the copy the scrub below captures.
    for name, value in started_with.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    settings = get_app_settings()
    # The files settings read, and the one load_dotenv loaded.
    env_files = list(AppSettings.model_config.get("env_file") or ())
    if dotenv_path:
        env_files.append(dotenv_path)
    launch_switches.record_ignored_lines(
        lines=launch_switches.find_ignored_lines(environ=spawned, files=env_files)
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
    # cached settings hold them; the server reads them from
    # cowork.common.launch_environment from here on.
    scrub_launch_environment()
    port = settings.port
    host = settings.host
    # A SIGTERM from the desktop, a logout or a system shutdown must end the
    # process even while a task's event stream is still open; without a bound
    # uvicorn waits for that connection forever and keeps the port.
    uvicorn.run(
        "cowork.server:app",
        host=host,
        port=port,
        reload=False,
        # Left unset, uvicorn takes a worker count from WEB_CONCURRENCY, which
        # the .env file can set, and each worker process reads the PDF
        # settings afresh.
        workers=1,
        log_config=str(Path(__file__).with_name("logging.json")),
        timeout_graceful_shutdown=SHUTDOWN_GRACE_SECONDS,
    )


def dev_setup_main() -> None:
    """Run local dev setup (schema create + base seed data)."""
    run_dev_setup()


if __name__ == "__main__":
    main()
