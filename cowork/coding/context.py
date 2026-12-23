from __future__ import annotations

import hashlib
import json
import re
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from cowork.coding.contracts import CodingSession, InputReference
from cowork.coding.engines.base import EngineCredentials, EngineInputReference
from cowork.coding.redaction import redact_text
from cowork.coding.workspace_files import WorkspaceFileBrowser

_EXCLUDED_WORKSPACE_DIRECTORIES = {
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "node_modules",
    "venv",
}
_MAX_WORKSPACE_FILES_SCANNED = 20_000


def workspace_files(session: CodingSession, query: str = "", limit: int = 40) -> list[dict[str, str]]:
    """Return bounded, deterministic file suggestions from a task workspace."""
    roots = [
        (item.folder_name, Path(item.workspace_path).resolve())
        for item in session.workspaces
    ] or [("", Path(session.workspace_path).resolve())]
    needle = query.casefold().strip()
    matches: list[dict[str, str]] = []
    visited = 0
    requested = max(1, min(limit, 100))
    for folder_name, root in roots:
        for current_root, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = sorted(name for name in dirs if name not in _EXCLUDED_WORKSPACE_DIRECTORIES)
            entries = [(item, True) for item in dirs] + [(item, False) for item in sorted(files)]
            for name, is_directory in entries:
                visited += 1
                if visited > _MAX_WORKSPACE_FILES_SCANNED:
                    return matches
                path = Path(current_root, name)
                try:
                    relative = path.relative_to(root).as_posix() + ("/" if is_directory else "")
                except ValueError:
                    continue
                label = f"{folder_name}/{relative}" if folder_name else relative
                if needle and needle not in label.casefold():
                    continue
                matches.append({"name": label, "path": str(path), "kind": "mention"})
                if len(matches) >= requested:
                    return matches
    return matches


def message_attachments(attachments: list[InputReference] | tuple[InputReference, ...]) -> dict:
    """What the timeline shows of a message's attachments, as event data.

    Only the label the composer showed and the kind: the transcript needs no
    disk path, so none is stored with the message.
    """
    if not attachments:
        return {}
    return {"attachments": [{"name": item.name, "kind": item.kind} for item in attachments]}


def require_attachments_exist(attachments: list[InputReference] | tuple[InputReference, ...]) -> None:
    """Reject absolute attachment paths that are already missing.

    A new task validates its attachments against the prepared workspace only
    when its first turn starts, so check the obvious failure up front.
    """
    for item in attachments:
        if item.resource_id and item.relative_path:
            continue
        path = Path(item.path)
        if path.is_absolute() and not path.exists():
            raise ValueError(f"Attached file is unavailable: {item.name}")


def validate_references(
    session: CodingSession,
    attachments: list[InputReference] | tuple[InputReference, ...],
) -> tuple[EngineInputReference, ...]:
    """Resolve attachments and map source paths into an isolated worktree."""
    resolved: list[EngineInputReference] = []
    mappings = [
        (Path(item.source_path).resolve(), Path(item.workspace_path).resolve())
        for item in session.workspaces
    ] or [(Path(session.source_path).resolve(), Path(session.workspace_path).resolve())]
    browser = WorkspaceFileBrowser(session)
    workspace = mappings[0][1]
    for item in attachments:
        path = (
            browser.absolute_path(item.resource_id, item.relative_path)
            if item.resource_id and item.relative_path
            else Path(item.path)
        )
        if not path.is_absolute():
            path = workspace / path
        try:
            path = path.resolve(strict=True)
        except (FileNotFoundError, OSError) as exc:
            raise ValueError(f"Attached file is unavailable: {item.name}") from exc
        if item.kind == "local_image" and not path.is_file():
            raise ValueError(f"Image attachment is not a file: {item.name}")
        if item.kind == "mention" and not (path.is_file() or path.is_dir()):
            raise ValueError(f"Referenced path is not a file or folder: {item.name}")
        if item.content_hash and path.is_file():
            actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
            if actual_hash != item.content_hash:
                raise ValueError(f"Referenced file changed; select its lines again: {item.name}")
        for source, mapped_workspace in mappings:
            try:
                relative = path.relative_to(source)
            except ValueError:
                continue
            workspace_file = mapped_workspace / relative
            if workspace_file.is_file() or workspace_file.is_dir():
                path = workspace_file
            break
        resolved.append(EngineInputReference(
            name=item.name,
            path=str(path),
            kind=item.kind,
            resource_id=item.resource_id,
            relative_path=item.relative_path,
            line_start=item.line_start,
            line_end=item.line_end,
            content_hash=item.content_hash,
        ))
    return tuple(resolved)


class FolderUnavailable(ValueError):
    """A folder ``validate_directories`` could not resolve: it doesn't exist, can't be reached, or is a link loop."""

    def __init__(self, folder: str) -> None:
        self.folder = folder
        super().__init__(f"Additional folder is unavailable: {folder}")


class NotAFolder(ValueError):
    """A path ``validate_directories`` resolved to something other than a folder."""

    def __init__(self, folder: str) -> None:
        self.folder = folder
        super().__init__(f"Additional folder is not a directory: {folder}")


def validate_directories(directories: list[str]) -> list[str]:
    """Resolve existing folders once, preserving the user's order. Raises ``FolderUnavailable`` or ``NotAFolder``
    for the first folder that fails."""
    resolved: list[str] = []
    for value in directories:
        try:
            path = Path(value).expanduser().resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            # Python before 3.13 raises a link loop as RuntimeError.
            raise FolderUnavailable(value) from exc
        if not path.is_dir():
            raise NotAFolder(value)
        normalized = str(path)
        if normalized not in resolved:
            resolved.append(normalized)
    return resolved


def safe_engine_error(message: str, credentials: EngineCredentials | None) -> str:
    safe = message[:8_192] or "Unknown coding-agent error"
    secrets = (credentials.minds_api_key,) if credentials and credentials.minds_api_key else ()
    return redact_text(safe, secrets)


@dataclass(frozen=True)
class EngineFailure:
    """A terminal engine failure as the UI should present it."""

    message: str
    code: str = ""
    detail: str = ""
    model: str = ""
    # Whose budget a budget_exceeded failure names, and its period, so the card can say so.
    budget_scope: str = ""
    budget_period: str = ""
    # A per-model budget's alias; the app turns it into the catalog label.
    budget_model: str = ""
    # A spent window's name ("5h"/"7d") and reset instant, for the composer lip.
    window: str = ""
    reset_at: str = ""
    # "off" when a plan stop happened only because balance use beyond the plan is off.
    balance_use: str = ""

    def event_data(self) -> dict[str, str]:
        fields = (
            ("code", self.code),
            ("detail", self.detail),
            ("model", self.model),
            ("budget_scope", self.budget_scope),
            ("budget_period", self.budget_period),
            ("budget_model", self.budget_model),
            ("window", self.window),
            ("reset_at", self.reset_at),
            ("balance_use", self.balance_use),
        )
        return {key: value for key, value in fields if value}


FAILURE_MESSAGES = {
    "insufficient_credits": "This model needs credits. Add credits or choose another model.",
    "model_authentication_failed": (
        "Your sign-in does not match this server. Sign in again, or switch back to the environment you signed into."
    ),
    "model_unavailable": "This model is not available to your account. Choose another model.",
    "zdr_restricted": (
        "Zero data retention is on for your organization, so this model isn't available. Choose another model."
    ),
    "workspace_read_only": (
        "You can no longer use the MindsHub workspace this key belongs to "
        "(your access there is view-only or was removed), so it can't run models. "
        "Ask a workspace Admin for access, or use a key from another workspace."
    ),
    "model_upstream_unavailable": "The model service is temporarily unavailable. Try again in a moment.",
    "rate_limited": "MindsHub is receiving requests from your organization too quickly. Wait a moment, then continue.",
    "included_allowance_exhausted": "You have no free allowance left. Add credits to continue now.",
    "window_allowance_exhausted": (
        "You've used your plan's allowance for now. Add credits to continue now, or wait for it to reset."
    ),
    "model_not_in_tier": "Your plan doesn't include this model. Upgrade your plan, add credits, or choose another model.",
    "free_air_daily_spend_fuse_exceeded": (
        "Free models are paused until the daily budget resets. Add credits to continue now."
    ),
    "budget_exceeded": (
        "A spending budget is used up. An administrator can raise it in Budgets, "
        "or choose a model that is still available."
    ),
}

# The gateway's `balance_use` on a plan stop made only because balance use beyond the plan is off.
# Older inference builds omit it, and the stop then reads as the empty-wallet one.
BALANCE_USE_OFF = "off"
BALANCE_USE_CODES = frozenset({"window_allowance_exhausted", "model_not_in_tier"})
_PLAN_WINDOW_NAMES = {"5h": "5-hour", "7d": "weekly"}
MODEL_NOT_IN_TIER_BALANCE_OFF_MESSAGE = (
    "Your plan doesn't include this model. Upgrade, or turn on balance use in Billing "
    "(and add funds if your balance is empty) to use it at API rates."
)


def window_balance_off_message(window: str | None, reset_at: str | None, *, now: datetime | None = None) -> str:
    """The spent-window copy while balance use beyond the plan is off."""
    name = _PLAN_WINDOW_NAMES.get(window or "")
    lead = f"You've used your {name} allowance." if name else "You've used your plan's allowance."
    until = _paused_until(reset_at, now)
    paused = f" Paused until {until}." if until else ""
    return (
        f"{lead}{paused} Turn on balance use in Billing, and add funds if your balance is empty, "
        "to keep going at API rates."
    )


def balance_off_message(code: str, window: str | None = None, reset_at: str | None = None) -> str | None:
    """Copy pointing at the Billing setting for a plan stop made with balance use off, else None."""
    if code == "window_allowance_exhausted":
        return window_balance_off_message(window, reset_at)
    if code == "model_not_in_tier":
        return MODEL_NOT_IN_TIER_BALANCE_OFF_MESSAGE
    return None


def _paused_until(reset_at: str | None, now: datetime | None) -> str:
    # UTC, as the server knows no timezone: "14:00 UTC" today, "9 Dec 14:00 UTC" later.
    if not isinstance(reset_at, str):
        return ""
    try:
        when = datetime.fromisoformat(reset_at)
    except ValueError:
        return ""
    if when.utcoffset() is None:
        return ""
    when = when.astimezone(UTC)
    today = (now or datetime.now(UTC)).astimezone(UTC).date()
    if when.date() == today:
        return when.strftime("%H:%M UTC")
    return f"{when.day} {when.strftime('%b %H:%M')} UTC"


# Whose budget a budget_exceeded failure names; any other scope keeps neutral wording.
_BUDGET_SCOPE_OWNERS = {
    "org": "Your organization's",
    "workspace": "This workspace's",
    "api_key": "This API key's",
    "team": "Your team's",
    "user": "Your",
    "all_members": "Your",
}
BUDGET_SCOPE_PATTERN = re.compile(r"[a-z_]{1,32}")
# The periods a budget_exceeded failure can name; anything else is left out.
BUDGET_PERIOD_ADJECTIVES = {"day": "daily", "month": "monthly", "year": "yearly"}
# A per-model budget's catalog alias, as the gateway sends it.
BUDGET_MODEL_PATTERN = re.compile(r"[A-Za-z0-9._:/-]{1,128}")

_FAILURE_MARKERS = (
    ("insufficient_credits", ("402 payment required", "wallet has no balance", "insufficient credits")),
    ("model_authentication_failed", ("401 unauthorized", "403 forbidden", "invalid api key")),
    ("model_unavailable", ("404 not found: the model",)),
    ("rate_limited", ("429 too many requests",)),
    (
        "model_upstream_unavailable",
        (
            "unexpected status 500", "unexpected status 502", "unexpected status 503", "unexpected status 504",
            "service unavailable", "bad gateway", "gateway timeout",
        ),
    ),
)

# Codex appends the request URL to its status lines; for a transient upstream
# failure that is our own loopback proxy address, which tells the user nothing.
_URL_SUFFIX = re.compile(r",?\s*url:\s*\S+")


def classify_engine_failure(
    message: str,
    credentials: EngineCredentials | None = None,
    model: str = "",
) -> EngineFailure:
    """Map a raw engine error onto a stable code with a user-facing message.

    The inference proxy answers deterministic upstream rejections with a JSON
    error body carrying one of the ``FAILURE_MESSAGES`` codes; Codex surfaces
    that body verbatim. The prose markers cover the status lines Codex reports
    for responses that reached it without the rewrite.
    """
    safe = safe_engine_error(message, credentials)
    error = _embedded_error(safe)
    code = _string_field(error, "code") or next(
        (code for code, markers in _FAILURE_MARKERS if any(marker in safe.casefold() for marker in markers)),
        "",
    )
    if code not in FAILURE_MESSAGES:
        return EngineFailure(message=safe)
    detail = _URL_SUFFIX.sub("", safe).strip() if code == "model_upstream_unavailable" else safe
    if code == "budget_exceeded":
        scope = _string_field(error, "budget_scope")
        scope = scope if BUDGET_SCOPE_PATTERN.fullmatch(scope) else ""
        period = _string_field(error, "budget_period")
        period = period if period in BUDGET_PERIOD_ADJECTIVES else ""
        budget_model = _string_field(error, "budget_model")
        budget_model = budget_model if BUDGET_MODEL_PATTERN.fullmatch(budget_model) else ""
        adjective = BUDGET_PERIOD_ADJECTIVES.get(period)
        budget = f"{adjective} spending budget" if adjective else "spending budget"
        if budget_model:
            budget = f"{budget} for {_budget_model_label(budget_model)}"
        owner = _BUDGET_SCOPE_OWNERS.get(scope)
        lead = f"{owner} {budget}" if owner else f"A {budget}"
        others = " Other models still work." if budget_model else ""
        who = "An owner or admin" if scope == "org" else "An administrator"
        text = (
            f"{lead} is used up.{others} {who} can raise it in Budgets, or choose a model that is still available."
        )
        return EngineFailure(
            message=text, code=code, detail=detail, model=model, budget_scope=scope, budget_period=period,
            budget_model=budget_model,
        )
    if code in BALANCE_USE_CODES:
        window = _string_field(error, "window") if code == "window_allowance_exhausted" else ""
        window = window if window in _PLAN_WINDOW_NAMES else ""
        reset_at = _string_field(error, "reset_at") if code == "window_allowance_exhausted" else ""
        balance_use = BALANCE_USE_OFF if _string_field(error, "balance_use") == BALANCE_USE_OFF else ""
        text = balance_off_message(code, window, reset_at) if balance_use else FAILURE_MESSAGES[code]
        return EngineFailure(
            message=text, code=code, detail=detail, model=model, window=window, reset_at=reset_at,
            balance_use=balance_use,
        )
    return EngineFailure(message=FAILURE_MESSAGES[code], code=code, detail=detail, model=model)


def _budget_model_label(model: str) -> str:
    # Imported lazily: providers pulls in the settings stack, which coding modules avoid at import.
    from cowork.services.providers import budget_model_label

    return budget_model_label(model)


def _embedded_error(text: str) -> dict:
    start = text.find("{")
    if start < 0:
        return {}
    try:
        payload = json.loads(text[start:])
    except json.JSONDecodeError:
        return {}
    error = payload.get("error") if isinstance(payload, dict) else None
    return error if isinstance(error, dict) else {}


def _string_field(error: dict, key: str) -> str:
    value = error.get(key)
    return value if isinstance(value, str) else ""


def is_context_exhaustion_error(message: str | None) -> bool:
    """Identify terminal model-context failures that cannot resume the same thread."""
    normalized = (message or "").casefold()
    return (
        "maximum context length" in normalized
        or "context length exceeded" in normalized
        or "context_length_exceeded" in normalized
        or "too many tokens" in normalized
        or (
            "context window" in normalized
            and any(
                marker in normalized
                for marker in ("exhaust", "ran out", "too long", "full", "limit reached")
            )
        )
    )


def slash_command(prompt: str) -> tuple[str, str]:
    stripped = prompt.strip()
    if not stripped.startswith("/"):
        return "", ""
    parts = stripped[1:].split(maxsplit=1)
    if not parts:
        return "", ""
    return parts[0].lower(), parts[1] if len(parts) > 1 else ""


def goal_directive(argument: str) -> tuple[str, str | None]:
    """Normalize the human-facing ``/goal`` grammar."""
    if not argument:
        return "view", None
    parts = argument.split(maxsplit=1)
    verb = parts[0]
    remainder = parts[1] if len(parts) > 1 else ""
    lowered = verb.lower()
    if lowered in {"view", "status"}:
        if remainder.strip():
            raise ValueError(f"/goal {lowered} does not accept an objective")
        return "view", None
    if lowered in {"pause", "resume", "clear"}:
        if remainder.strip():
            raise ValueError(f"/goal {lowered} does not accept an objective")
        return lowered, None
    if lowered in {"set", "edit"}:
        objective = remainder.strip()
        if not objective:
            raise ValueError(f"Add an objective after /goal {lowered}")
        return lowered, objective
    return "set", argument.strip()


def goal_status_text(goal: dict) -> str:
    objective = str(goal.get("objective") or "Untitled goal")
    status = str(goal.get("status") or "unknown")
    tokens = goal.get("tokensUsed")
    budget = goal.get("tokenBudget")
    usage = ""
    if isinstance(tokens, int):
        usage = f" · {tokens:,} tokens"
        if isinstance(budget, int):
            usage += f" of {budget:,}"
    return f"Goal ({status}): {objective}{usage}"
