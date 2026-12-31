from __future__ import annotations

import errno
import functools
import json
import logging
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, NamedTuple

from cowork.common.paths import dir_atomic_write, pinned_dir
from cowork.common.private_project import PrivateFolderRefused, read_the_users_file, refuse_writing_on_others_fuse
from cowork.common.settings.app_settings import get_app_settings

_log = logging.getLogger(__name__)

_IS_WINDOWS = os.name == "nt"

_OUTCOME_TTL = timedelta(minutes=20)

#: The most outcomes a save keeps, newest first. Every start adds one, and a
#: server whose sign-ins start without the desktop's window proof, such as a
#: self-hosted one, could otherwise grow the file without bound within
#: _OUTCOME_TTL. No person has this many sign-ins in flight at once.
_OUTCOMES_MAX = 64

_RESERVED_VAULT_KEYS = frozenset({
    "auth_type", "access_token", "refresh_token", "token_type",
    "scope", "expires_at", "account_email", "account_name",
})

# File workers handle starts, callbacks and polls concurrently. Serialize
# each whole-file update and terminal consume, including the Windows rename.
_LOCK = threading.Lock()


@functools.cache
def _warn_left_unread(name: str) -> None:
    """Warn, once per file, that the desktop's state file ``name`` is not the user's own file, so it reads as empty."""
    _log.warning(
        "Left %s unread: another account owns it, or it is a link. The next sign-in start replaces it",
        name,
        extra={"event": "oauth_state_left_unread", "reason": "not_the_users"},
    )


def _dated(outcome: dict[str, Any]) -> datetime | None:
    """When a stored outcome was saved, from its ``_ts``, or None when that is missing, not ISO text, or has no time zone."""
    try:
        saved = datetime.fromisoformat(outcome["_ts"])
    except (KeyError, ValueError, TypeError) as exc:
        _log.debug("Could not date an OAuth outcome: %s", type(exc).__name__)
        return None
    return saved if saved.tzinfo is not None else None


def _expired(outcome: dict[str, Any], *, now: datetime) -> bool:
    """Whether a stored outcome is older than _OUTCOME_TTL.

    An outcome that can't be dated (_dated) reads as live, as one saved now
    would.
    """
    saved = _dated(outcome)
    return saved is not None and now - saved > _OUTCOME_TTL


def _newest_outcomes(outcomes: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """The _OUTCOMES_MAX newest of ``outcomes``, by their ``_ts``; one that can't be dated counts as the oldest."""
    if len(outcomes) <= _OUTCOMES_MAX:
        return outcomes
    oldest = datetime.min.replace(tzinfo=timezone.utc)
    newest = sorted(outcomes.items(), key=lambda item: _dated(item[1]) or oldest, reverse=True)
    return dict(newest[:_OUTCOMES_MAX])


class PendingSignIn(NamedTuple):
    """A service's sign-in in progress, and whether a callback's state is the one it was started under (OAuthStateStore.match_pending)."""

    #: The sign-in in progress, or None when the service has none.
    pending: dict[str, Any] | None
    #: Whether the callback's state is the one ``pending`` was started under.
    matches: bool


def pending_sign_in(pending: dict[str, Any] | None, *, state: str) -> PendingSignIn:
    """``pending``, a service's sign-in in progress or None, and whether a callback's ``state`` is the one it was started under; an empty state never is."""
    if not pending:
        return PendingSignIn(pending=None, matches=False)
    return PendingSignIn(pending=pending, matches=bool(state) and state == str(pending.get("state", "")).strip())


def _live_request(data: dict[str, Any], service: str, *, state: str, current: bool, now: datetime) -> bool:
    """Check issuance before exchanging a code and again before storing its result.

    Legacy files without an outcomes table identify a request by the
    service's current pending record. Once the table exists, a missing
    outcome means the request expired or was evicted.
    """
    if "_outcomes" not in data:
        return current
    issued = data["_outcomes"].get(state)
    return bool(
        issued
        and issued.get("status") == "pending"
        and not _expired(issued, now=now)
        and issued.get("_service", service if current else None) == service
    )


class OAuthStateStore:
    def __init__(self, state_path: str):
        self._path = Path(state_path)

    def _load(self) -> dict[str, Any]:
        # Only a missing file or folder reads as empty. Any other failed read
        # raises, so the change that called it never saves over entries it
        # could not read. A file that is not UTF-8 JSON holding an object is
        # corrupt, and the next save replaces it. So is an entry, an outcome
        # or a pending sign-in that is not an object, which is left out. On
        # the desktop a file another account owns, or a link, is never read
        # (_read): it reads as empty, and the next save replaces it.
        try:
            content = self._read()
        except (FileNotFoundError, NotADirectoryError):
            return {}
        if content is None:
            _warn_left_unread(self._path.name)
            return {}
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            return {}
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return {}
        if not isinstance(data, dict):
            return {}
        entries = {key: value for key, value in data.items() if isinstance(value, dict)}
        for key, entry in entries.items():
            if key == "_outcomes":
                entries[key] = {
                    state: outcome
                    for state, outcome in entry.items()
                    if isinstance(outcome, dict) and outcome.get("status") in ("pending", "success", "error")
                }
            elif not isinstance(entry.get("pending", {}), dict):
                entry["pending"] = {}
        return entries

    def _read(self) -> bytes | None:
        """The file's bytes, or None for a desktop file that isn't the user's own.

        On the desktop (protect_desktop_project_dirs) an older build left the
        home open to other accounts where the umask allowed it, and a file
        planted there could hand the callback another account's client and
        verifier. So the file is read only when it is a regular file the user
        owns (read_the_users_file). Elsewhere the operator's file is read as
        it is, through a link and whoever owns it, as before.
        """
        if get_app_settings().protect_desktop_project_dirs:
            return read_the_users_file(self._path)
        return self._path.read_bytes()

    def _save(self, *, data: dict[str, Any]) -> None:
        # Outcomes older than _OUTCOME_TTL go with every save, so the ones
        # never polled don't pile up, and past _OUTCOMES_MAX the oldest go
        # too. A failed save logs its errno, or a refusal's reason, and
        # raises.
        now = datetime.now(timezone.utc)
        outcomes = data.get("_outcomes")
        if outcomes:
            data["_outcomes"] = _newest_outcomes(
                {state: outcome for state, outcome in outcomes.items() if not _expired(outcome, now=now)}
            )
        text = json.dumps(data, indent=2)
        try:
            if get_app_settings().protect_desktop_project_dirs:
                self._save_private(content=text.encode("utf-8"))
            else:
                # The operator's file stays as it was: written in place,
                # through a link at the name, with the mode the umask gives a
                # new file, in a folder made with the default mode.
                self._path.parent.mkdir(parents=True, exist_ok=True)
                self._path.write_text(text, encoding="utf-8")
        except OSError as exc:
            reason = exc.reason if isinstance(exc, PrivateFolderRefused) else errno.errorcode.get(exc.errno, "unknown")
            _log.warning("Could not save the OAuth state file", extra={"event": "oauth_state_save_failed", "reason": reason})
            raise

    def _save_private(self, *, content: bytes) -> None:
        """Save ``content`` as the desktop's state file, private to the user.

        The file holds a connector's client secret. dir_atomic_write renames a
        new 0600 file over the name, so an older, wider file ends at 0600, and
        a link or a second name planted there is replaced, never written
        through. The file's own folder, when missing, is created 0700; folders
        above it take the default mode. An existing folder keeps its mode,
        since it can be a home folder the user chose. On Windows, Python gives
        a folder made with 0o700 an owner-only access list that drops the
        entries the profile passes down, so there the folder takes the
        default. On Linux nothing is written in a folder on a FUSE mount
        another account made, or one whose mount can't be checked, whose
        program would get the client secret: that raises
        PrivateFolderRefused (refuse_writing_on_others_fuse).
        """
        folder_mode = 0o777 if _IS_WINDOWS else 0o700
        self._path.parent.mkdir(mode=folder_mode, parents=True, exist_ok=True)
        with pinned_dir(self._path.parent) as folder:
            refuse_writing_on_others_fuse(folder, path=self._path)
            dir_atomic_write(folder, self._path.name, content=content)

    def read_all(self) -> dict[str, Any]:
        """The whole file: each service's entry and the stored outcomes."""
        with _LOCK:
            return self._load()

    def set_pending(
        self,
        service: str,
        *,
        state: str,
        verifier: str,
        redirect_uri: str,
        started_at: str,
        client_id: str = "",
        client_secret: str = "",
        extra_fields: dict[str, str] | None = None,
    ) -> None:
        with _LOCK:
            data = self._load()
            entry = data.get(service) or {}
            entry["pending"] = {
                "state": state,
                "verifier": verifier,
                "redirectUri": redirect_uri,
                "startedAt": started_at,
                "clientId": client_id,
                "clientSecret": client_secret,
                "extraFields": {k: v for k, v in (extra_fields or {}).items() if v and k not in _RESERVED_VAULT_KEYS},
            }
            entry.setdefault("lastSuccessAt", "")
            entry.setdefault("lastError", "")
            entry.setdefault("lastErrorAt", "")
            data[service] = entry
            data.setdefault("_outcomes", {})[state] = {
                "status": "pending", "_service": service, "_ts": datetime.now(timezone.utc).isoformat(),
            }
            self._save(data=data)

    def get_pending(self, service: str) -> dict[str, Any] | None:
        with _LOCK:
            entry = self._load().get(service) or {}
        pending = entry.get("pending") or {}
        return pending if pending else None

    def set_outcome(self, state: str, outcome: dict[str, Any]) -> None:
        with _LOCK:
            data = self._load()
            outcomes = data.setdefault("_outcomes", {})
            outcomes[state] = {**outcome, "_ts": datetime.now(timezone.utc).isoformat()}
            self._save(data=data)

    def get_outcome(self, state: str, *, consume_terminal: bool = False) -> dict[str, Any] | None:
        with _LOCK:
            data = self._load()
            outcomes = data.get("_outcomes", {})
            entry = outcomes.get(state)
            if entry is None:
                return None
            if _expired(entry, now=datetime.now(timezone.utc)):
                outcomes.pop(state)
                self._save(data=data)
                return None
            if consume_terminal and entry.get("status") in {"success", "error"}:
                outcomes.pop(state)
                self._save(data=data)
        return {k: v for k, v in entry.items() if k not in ("_ts", "_service")}

    def clear_outcome(self, state: str) -> None:
        with _LOCK:
            data = self._load()
            data.get("_outcomes", {}).pop(state, None)
            self._save(data=data)

    def finish_sign_in(self, service: str, *, state: str, outcome: dict[str, Any]) -> bool:
        """Finish only this service's live request, preserving a newer start.

        While the provider responds the user may start again. The old poll
        still needs its result, but the current verifier belongs to the new
        sign-in. Older releases only identify the service in its pending
        record, so accept an untagged outcome only with that exact match.
        """
        if not state or outcome.get("status") not in ("success", "error"):
            return False
        with _LOCK:
            data = self._load()
            entry = data.get(service) or {}
            current = (entry.get("pending") or {}).get("state") == state
            now = datetime.now(timezone.utc)
            if not _live_request(data, service, state=state, current=current, now=now):
                return False
            data.setdefault("_outcomes", {})[state] = {**outcome, "_ts": now.isoformat()}
            if current:
                entry["pending"] = {}
                if outcome["status"] == "error":
                    entry["lastError"] = outcome["error"]
                    entry["lastErrorAt"] = now.isoformat()
                else:
                    entry["lastSuccessAt"] = now.isoformat()
                    entry["lastError"] = ""
                    entry["lastErrorAt"] = ""
            self._save(data=data)
            return True

    def match_pending(self, service: str, *, state: str) -> PendingSignIn:
        """The service's sign-in in progress, and whether ``state`` is the one it was started under, in one locked read that saves nothing.

        The provider's callback route takes no credential, so any caller can
        send any state. A state that isn't the sign-in's in progress changes
        nothing: the sign-in stays, and nothing is saved, so neither a state
        this server never issued nor an older sign-in's late callback can
        clear a newer sign-in. finish_sign_in holds an error callback to the
        same rule.
        """
        with _LOCK:
            data = self._load()
            entry = data.get(service) or {}
            found = pending_sign_in(entry.get("pending") or None, state=state)
            if found.matches and not _live_request(data, service, state=state, current=True, now=datetime.now(timezone.utc)):
                return PendingSignIn(pending=None, matches=False)
            return found

    def clear_pending(self, service: str, *, error: str = "") -> None:
        with _LOCK:
            data = self._load()
            entry = data.get(service) or {}
            entry["pending"] = {}
            now = datetime.now(timezone.utc).isoformat()
            if error:
                entry["lastError"] = error
                entry["lastErrorAt"] = now
            else:
                entry["lastSuccessAt"] = now
                entry["lastError"] = ""
                entry["lastErrorAt"] = ""
            data[service] = entry
            self._save(data=data)
