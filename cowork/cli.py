"""CLI entry points for cowork server and developer setup commands."""

import os
from pathlib import Path

import uvicorn
from dotenv import find_dotenv

from cowork import app_secret
from cowork.common.launch_environment import scrub_launch_environment
from cowork.common.settings.app_settings import (
    EXPORT_PDF_ENGINE_VAR,
    EXPORT_RENDER_URL_VAR,
    get_app_settings,
    get_export_pdf_settings,
    load_env_file,
)
from cowork.dev_setup import run_dev_setup

# Long enough for in-flight requests to finish, short enough that a supervisor
# never has to escalate to SIGKILL.
SHUTDOWN_GRACE_SECONDS = 5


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
    # python-dotenv looks for the file in this package's folder and each one
    # above it. A desktop build that installs the server under the Cowork
    # home finds <COWORK_HOME>/.env, which another account may have planted
    # while an older build left the home open, so on the desktop the file is
    # read checked, and it never decides whether the server keeps its folders
    # private (load_env_file).
    dotenv_path = find_dotenv()
    if dotenv_path:
        load_env_file(Path(dotenv_path))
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
