"""Stdlib logging with a shared JSON envelope and explicit diagnostic fields."""

import logging
import os
import re
import sys
import traceback
from datetime import UTC, datetime
from http import HTTPMethod
from math import isfinite
from pathlib import Path
from uuid import UUID

import structlog

EVENT_FIELDS = frozenset(
    [
        "event",
        "reason",
        "outcome",
        "operation",
        "provider",
        "error_type",
        "error_class",
        "status_code",
        "request_id",
        "request_id_source",
        "turn_request_id",
        "artifact_slug",
        "artifact_slugs",
        # The slugs a turn-end artifact record writes rows for
        # (cowork.db.units.drain_turn_end_records).
        "touched",
        "sqlstate",
        "provider_error",
        "conversation_id",
        "project_id",
        # Generated identifiers for a Library backfill or pending file write.
        "work_item_id",
        "page_id",
        # A Library page's version (cowork.factory.library).
        "version",
        # The Library folder and the hidden file in it that a Library page's
        # delete marker records, when nothing could look for the file there
        # (cowork.factory.library_purge._set_aside_folder), and the hidden
        # file a delete could not put back (_put_back).
        "library_folder",
        "set_aside_file",
        # The file a Library page's delete put back beside a file that took
        # its name, under a kept name (cowork.factory.library_purge._put_back).
        "kept_file",
        # Basename of a legacy Code project skipped by the desktop import.
        "project_file",
        "schedule_id",
        "turn_id",
        # The turn whose saved question refused a stale start
        # (cowork.streaming.registry).
        "saved_turn_id",
        # A turn's run, the run holding its conversation's turn claim, and
        # that run's pod (cowork.streaming.turn_claim).
        "run_id",
        "holder_run_id",
        "holder_pod",
        "pod",
        "job_id",
        "trace_id",
        "method",
        "route",
        # The host an outbound fetch went to, never its full URL, which can
        # carry credentials (cowork.services.providers.fetch_minds_models).
        "host",
        "duration_ms",
        "user_id",
        "organization_id",
        "workspace_id",
        "attempt",
        "attempts",
        "count",
        # A realtime WebSocket connection, how it closed, and the ticket that
        # opened it as a sha256 prefix, never the ticket (cowork.realtime).
        "connection_id",
        "close_code",
        "ticket_digest",
        # The page origin a refused realtime handshake named; "host" above
        # carries the Host it was sent to (cowork.api.v1.permissions).
        "origin",
        # A heal sweep pass's projects that fell short, and those it listed
        # again only because an earlier pass fell short
        # (cowork.services.artifact_heal_sweep.run_heal_sweep).
        "failed_count",
        "retried_count",
        # The branch volumes the daily task gave a date to go, and the pods it
        # stopped (cowork.factory.branch_volume_tasks.run_daily_delete).
        "dated_count",
        "stopped_count",
        # A turn request's size and the cap it was shed to fit
        # (cowork.turnqueue.producer._fit_request).
        "request_bytes",
        "cap_bytes",
        # A cloud turn's copy of its project's files: the files and bytes it
        # holds, how many it wrote this turn and how many it left out
        # (cowork.handlers.responses.stage_remote_workspace).
        "files",
        "bytes",
        "copied",
        "copied_bytes",
        "not_copied",
        # Why that copy was refused (cowork.services.project_file_copy
        # .ProjectFilesRefusal), on its project_files_staged line and the
        # refused turn's line.
        "refusal",
        # Why a direct answer handed its turn to the agent
        # (cowork.handlers.direct_answer.Delegated.why).
        "why",
        # Jev's probability of a direct answer, 0 to 1, on the
        # router_gate_decided line (cowork.handlers.response_routing
        # .RouteDecision.p_direct).
        "p_direct",
        # A direct answer's first-event budget and whether Jev expected a web
        # search, on its direct_answer_timeout line
        # (cowork.handlers.direct_answer.start_answer).
        "timeout_seconds",
        "needs_search",
        # A first take's time to its first word, on its first_take_finished
        # line (cowork.handlers.first_take.FirstTake._write_safely).
        "first_word_ms",
        # A remote turn reply's number and the last one the relay applied
        # (cowork.turnqueue.producer.stream_remote_replies).
        "reply_n",
        "last_reply_n",
        "slot",
        "model_alias",
        "managed_connection_file",
        # A saved connection that won't open with the key file, named as
        # engine/name or its record's file name
        # (cowork.services.connectors.sealed_vault.SealedRecordError).
        "connection",
        # A vault folder the no-key start check can't search
        # (cowork.services.sealing.refuse_sealed_state_without_key_file).
        "vault_folder",
        "retryable",
        "statement_fingerprint",
        # cowork.common.loop_watchdog and the lifespan's step timings.
        "stack",
        "in_flight",
        "limiter",
        # The key of the file store share a refused request waited for
        # A user, an organization, its copy share or a shared resource such as doc:<slug>.
        "share",
        "step",
        "steps",
        # Whether the sidecar held a Factory owner at the end of startup,
        # never the owner's id (cowork.server._StartupClock.finished).
        "factory_owner_present",
        # A desktop turn key's client-side id, desktop-<uuid>; not a secret
        # (cowork.services.inference_key).
        "instance_id",
        # A turn key mint's purpose and the lifetimes it asked for and got
        # (cowork.turnqueue.auth_keys._request_turn_key).
        "purpose",
        "requested_ttl_seconds",
        # The revisions a SQLite migration starts from and goes to, and the
        # size of the copy it took first (cowork.db.migrations._migrate_sqlite_file).
        "from_revision",
        "to_revision",
        "backup_bytes",
        # A table the orphan repair changed and how many of its rows it
        # deleted or nulled (cowork.db.foreign_keys.repair_orphans).
        "table",
        "deleted_rows",
        "nulled_rows",
        "ttl_seconds",
        # A .env line the launch environment overrides: its file, the name as
        # the line spells it, and its value (cowork.server.lifespan).
        "env_file",
        "env_name",
        "env_value",
        # The .env names cowork.cli.main dropped because they spell a launch
        # environment name in another case, names only.
        "env_names",
        # A factory session, and the event its session record failed to take
        # (cowork.factory.records.update_session_records).
        "session_id",
        "seq",
        "event_kind",
        # How many of a session's events a records delete removed, beside its
        # other rows in deleted_rows (cowork.factory.records_delete).
        "deleted_events",
        # The store a records marker belongs to, as its folder from the
        # account root: "." or orgs/<organization id or bucket name>
        # (cowork.factory.records_delete._store_folder); or a store whose
        # folders an overlap check could not read, as its folder from the
        # desktop's shared home (cowork.factory.other_stores._store_label).
        "store_folder",
        # A Factory ask whose stored deadline More time could not move
        # (cowork.factory.ask_routes.more_time).
        "ask_id",
        # A skill's folder name in its store: a Factory skill whose adaptation
        # the skills listing couldn't read
        # (cowork.api.v1.endpoints.skills._read_adaptation), and the Factory
        # skill a launch refused (factory_skill_unavailable) or whose linked
        # folder in the Skills library stays out (factory_skill_link_skipped),
        # both in cowork.coding.skill_layers, with the layer it comes from.
        "skill",
        "layer",
        # A team Git skill source a Factory launch leaves out
        # (factory_team_source_unavailable, in cowork.coding.skill_layers
        # and cowork.factory.team_guidance).
        "source_id",
        # A tray send join that failed or left out a page's file
        # (cowork.factory.tray_joins).
        "join",
    ]
)
HEALTH_PATHS = frozenset(
    [
        "/health",
        "/api/v1/health",
        "/api/v1/health/",
        "/api/v1/health/live",
        "/api/v1/health/ready",
    ]
)


def safe_exception_traceback(exc_info: tuple) -> str | None:
    """Keep types and stack locations, excluding values, source, notes and locals."""
    if not exc_info or exc_info[1] is None:
        return None
    lines, seen = [], set()

    def visit(error, tb):
        if error is None or id(error) in seen:
            return
        seen.add(id(error))
        for frame in traceback.extract_tb(tb):
            lines.append(
                f'  File "{Path(frame.filename).name}", line {frame.lineno}, in {frame.name}'
            )
        lines.append(f"{type(error).__name__}: [error details omitted]")
        if isinstance(error, BaseExceptionGroup):
            for child in error.exceptions:
                visit(child, child.__traceback__)
        cause = error.__cause__ or (
            None if error.__suppress_context__ else error.__context__
        )
        if cause is not None:
            visit(cause, cause.__traceback__)

    visit(exc_info[1], exc_info[2])
    return "\n".join(lines)


def _event_schema(logger, method_name, event_dict):
    record = event_dict["_record"]
    if event_dict.get("exc_info"):
        # Exception messages may repeat a request or provider payload.
        event_dict["message"] = "Operation failed"
        event_dict.setdefault("event", "operation_failed")
        event_dict.setdefault("operation", record.funcName)
    args = event_dict.pop("positional_args", ())
    # Keep static message templates; formatting positional values can expose
    # provider replies, generated code, private paths or credential strings.
    if (
        args
        and isinstance(record.msg, str)
        and not getattr(record, "_diagnostic_safe_template", False)
    ):
        event_dict["message"] = record.msg
    if not record.name.startswith(("cowork", "anton", "uvicorn", "__main__")):
        event_dict["message"] = "Dependency diagnostic"
        event_dict.setdefault("event", "dependency_diagnostic")
    if record.name == "asyncio" and isinstance(record.msg, str):
        # asyncio appends task/callback reprs after its static first line.
        # Keep the actionable condition without copying those private values.
        conditions = {
            "Task was destroyed but it is pending!": "asyncio_task_destroyed",
            "Task exception was never retrieved": "asyncio_unretrieved_exception",
            "Future exception was never retrieved": "asyncio_unretrieved_exception",
            "Unhandled exception in event loop": "asyncio_unhandled_exception",
        }
        first_line = record.msg.splitlines()[0] if record.msg else ""
        if first_line in conditions:
            event_dict.update(message=first_line, event=conditions[first_line])
    errors = [
        arg
        for arg in (args.values() if isinstance(args, dict) else args)
        if isinstance(arg, BaseException)
    ]
    if errors:
        event_dict["message"] = "Operation failed"
        event_dict["error_type"] = type(errors[0]).__name__
        event_dict.setdefault("event", "operation_failed")
        event_dict.setdefault("operation", record.funcName)
    # ASGI lifespan.failed messages reach Uvicorn as already formatted text,
    # without exc_info. Keep only source coordinates and exception classes.
    lifecycle_trace = None
    if (
        record.name == "uvicorn.error"
        and Path(record.pathname).parent.name == "lifespan"
        and record.funcName == "send"
        and isinstance(record.msg, str)
    ):
        safe_lines = []
        for line in record.msg.splitlines():
            frame = re.fullmatch(
                r'\s*File "([^"\n]+)", line ([0-9]+), in ([A-Za-z0-9_<>.]+)', line
            )
            error = re.match(r"^([A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception)):", line)
            if frame:
                safe_lines.append(f"{Path(frame[1]).name}:{frame[2]} in {frame[3]}")
            elif error:
                safe_lines.append(error[1])
        lifecycle_trace = "\n".join(safe_lines)
        event_dict.update(
            message="Application lifecycle failed", event="lifecycle_failed"
        )
    context = structlog.contextvars.get_contextvars()
    if not isinstance(record.msg, str):
        event_dict["message"] = "Operation diagnostic"
    event_dict.setdefault(
        "event",
        "operation_failed"
        if record.levelno >= logging.WARNING
        else "operation_progress",
    )
    event_dict.setdefault("operation", record.funcName)
    payload = {
        "logged_at": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
        "logger": record.name,
        "log_level": record.levelname,
        "message": event_dict["message"],
    }
    if event_dict.get("event") == "memory_forget":
        for key, allowed in (("action", ("removed", "requested")), ("tier", ("global", "project"))):
            value = getattr(record, key, None)
            if isinstance(value, str) and value in allowed:
                payload[key] = value
    if event_dict.get("event") == "direct_answer_timeout":
        phase = getattr(record, "phase", None)
        if phase in ("first_event", "idle", "total", "close"):
            payload["phase"] = phase
    for field in EVENT_FIELDS:
        value = event_dict.get(field)
        if (
            field in ("artifact_slugs", "touched", "env_names")
            and isinstance(value, (list, tuple))
            and all(type(slug) is str for slug in value)
        ):
            payload[field] = list(value)
            continue
        if isinstance(value, UUID):
            value = str(value)
        if type(value) in (str, bool, int) or (
            type(value) is float and isfinite(value)
        ):
            payload[field] = value
    # This event carries aggregate counts only. Keep these names private to its producer and reject
    # arbitrary strings, mixed lists and provider payloads, including on a malformed log record.
    if record.name == "cowork.factory.mindshub_reads" and payload.get("event") == "factory_anton_usage_comparison":
        for key in ("local_requests", "gateway_requests", "included_requests", "unpriced_requests", "unknown_local"):
            value = getattr(record, key, None)
            if type(value) is int and value >= 0:
                payload[key] = value
        for key in ("local_tokens", "gateway_paid_tokens"):
            value = getattr(record, key, None)
            if (isinstance(value, (list, tuple)) and len(value) == 4
                    and all(type(count) is int and count >= 0 for count in value)):
                payload[key] = list(value)
    # Turns already have a server-generated request ID in the response protocol.
    # Keep it separately when an HTTP request also supplies a correlation ID.
    correlation = context.get("request_id")
    if correlation:
        if payload.get("request_id") and payload["request_id"] != correlation:
            payload["turn_request_id"] = payload["request_id"]
        payload["request_id"] = correlation
    if lifecycle_trace:
        payload["exception"] = lifecycle_trace
    exc_info = event_dict.get("exc_info")
    if exc_info:
        payload["exc_info"] = exc_info
        if isinstance(exc_info, tuple) and exc_info[1] is not None:
            payload["error_type"] = type(exc_info[1]).__name__
    return payload


def make_formatter():
    log_format = os.environ.get("LOG_FORMAT", "json")
    if log_format not in {"json", "text"}:
        raise ValueError("LOG_FORMAT must be json or text")
    renderer = (
        structlog.processors.JSONRenderer(
            separators=(",", ":"), ensure_ascii=False, allow_nan=False
        )
        if log_format == "json"
        else structlog.processors.KeyValueRenderer(
            key_order=["logged_at", "log_level", "logger", "message"]
        )
    )
    return structlog.stdlib.ProcessorFormatter(
        pass_foreign_args=True,
        foreign_pre_chain=[
            structlog.processors.EventRenamer("message"),
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.ExtraAdder(allow=EVENT_FIELDS),
        ],
        processors=[
            _event_schema,
            structlog.processors.ExceptionRenderer(safe_exception_traceback),
            renderer,
        ],
    )


class AccessLogFilter(logging.Filter):
    """Filter exact probe routes before removing raw paths and query strings."""

    def __init__(self):
        super().__init__()
        self.mode = os.environ.get("ACCESS_LOG_MODE", "errors")
        if self.mode not in {"errors", "all"}:
            raise ValueError("ACCESS_LOG_MODE must be errors or all")

    def filter(self, record):
        if (
            record.name != "uvicorn.access"
            or not isinstance(record.args, tuple)
            or len(record.args) != 5
        ):
            return True
        _, method, target, _, status = record.args
        path = target.split("?", 1)[0]
        if method in {"GET", "HEAD"} and path in HEALTH_PATHS and 200 <= status < 300:
            return False
        if status < 400 and self.mode == "errors":
            return False
        record.msg, record.args = "HTTP request completed", ()
        record.event = "http_access"
        record.method = method if method in HTTPMethod else "OTHER"
        record.status_code = status
        if status >= 400:
            record.levelno = logging.ERROR if status >= 500 else logging.WARNING
            record.levelname = logging.getLevelName(record.levelno)
        return True


class ServerDiagnosticFilter(logging.Filter):
    def filter(self, record):
        # RequestLoggingMiddleware already emitted this escaping exception,
        # with its correlation. Uvicorn re-logs the same object after unwinding.
        return not (
            record.name.startswith("uvicorn.")
            and record.exc_info
            and getattr(record.exc_info[1], "_cowork_diagnostic_logged", False)
        )


def console_handler(access: bool = False):
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(make_formatter())
    from cowork.common.logger import _add_privacy_filters

    _add_privacy_filters(target=handler)
    if access:
        handler.addFilter(AccessLogFilter())
    else:
        handler.setLevel(os.environ.get("LOG_LEVEL", "WARNING").upper())
    return handler
