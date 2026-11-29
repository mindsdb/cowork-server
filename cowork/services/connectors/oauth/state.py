from __future__ import annotations

import errno
import functools
import json
import logging
import os
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from cowork.common.paths import dir_atomic_write, pinned_dir
from cowork.common.private_project import read_the_users_file

_log = logging.getLogger(__name__)

_IS_WINDOWS = os.name == "nt"

_OUTCOME_TTL = timedelta(minutes=20)

_RESERVED_VAULT_KEYS = frozenset({
    "auth_type", "access_token", "refresh_token", "token_type",
    "scope", "expires_at", "account_email", "account_name",
})

# One lock for every store in the process, held across each read and each
# read-change-save. A sign-in start and the status poll run on the event loop,
# and the provider's callback runs on a file-store thread. Each change reads
# the whole file and writes it back, so without the lock one change can drop
# another's. On Windows, a read that holds the file open also makes the save's
# rename over it fail.
_LOCK = threading.Lock()


@functools.cache
def _warn_left_unread(name: str) -> None:
    """Warn, once per file, that the state file ``name`` is not the user's own file, so it reads as empty."""
    _log.warning(
        "Left %s unread: another account owns it, or it is a link. The next sign-in start replaces it",
        name,
        extra={"event": "oauth_state_left_unread", "reason": "not_the_users"},
    )


def _expired(outcome: dict[str, Any], *, now: datetime) -> bool:
    """Whether a stored outcome is older than _OUTCOME_TTL.

    An outcome whose ``_ts`` is missing, not ISO text, or has no time zone
    can't be dated, and reads as live, as one saved now would.
    """
    try:
        return now - datetime.fromisoformat(outcome["_ts"]) > _OUTCOME_TTL
    except (KeyError, ValueError, TypeError) as exc:
        _log.debug("Could not date an OAuth outcome: %s", type(exc).__name__)
        return False


class OAuthStateStore:
    def __init__(self, state_path: str):
        self._path = Path(state_path)

    def _load(self) -> dict[str, Any]:
        # Only a missing file or folder reads as empty. Any other failed read
        # raises, so the change that called it never saves over entries it
        # could not read. A file that is not UTF-8 JSON holding an object is
        # corrupt, since every save renames a whole file into place, and the
        # next save replaces it. So is an entry, an outcome or a pending
        # sign-in that is not an object, which is left out. A file another
        # account owns, or a link, is never read (read_the_users_file): an
        # older build left the home open where the umask allowed it, and a
        # file planted there could hand the callback another account's client
        # and verifier. It reads as empty, and the next save replaces it.
        try:
            content = read_the_users_file(self._path)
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
                entries[key] = {state: outcome for state, outcome in entry.items() if isinstance(outcome, dict)}
            elif not isinstance(entry.get("pending", {}), dict):
                entry["pending"] = {}
        return entries

    def _save(self, *, data: dict[str, Any]) -> None:
        # The file holds a connector's client secret, so only the user may
        # read it. dir_atomic_write renames a new 0600 file over the name, so
        # an older, wider file ends at 0600, and a link or a second name
        # planted there is replaced, never written through. The file's own
        # folder, when missing, is created 0700; folders above it take the
        # default mode. An existing folder keeps its mode, since it can be a
        # home folder the user chose. On Windows, Python gives a folder made
        # with 0o700 an owner-only access list that drops the entries the
        # profile passes down, so there the folder takes the default.
        # Outcomes older than _OUTCOME_TTL go with every save, so the ones
        # never polled don't pile up.
        now = datetime.now(timezone.utc)
        outcomes = data.get("_outcomes")
        if outcomes:
            data["_outcomes"] = {state: outcome for state, outcome in outcomes.items() if not _expired(outcome, now=now)}
        content = json.dumps(data, indent=2).encode("utf-8")
        folder_mode = 0o777 if _IS_WINDOWS else 0o700
        try:
            self._path.parent.mkdir(mode=folder_mode, parents=True, exist_ok=True)
            with pinned_dir(self._path.parent) as folder:
                dir_atomic_write(folder, self._path.name, content=content)
        except OSError as exc:
            _log.warning(
                "Could not save the OAuth state file",
                extra={"event": "oauth_state_save_failed", "reason": errno.errorcode.get(exc.errno, "unknown")},
            )
            raise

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
            data.setdefault("_outcomes", {})[state] = {"status": "pending", "_ts": datetime.now(timezone.utc).isoformat()}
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
        return {k: v for k, v in entry.items() if k != "_ts"}

    def clear_outcome(self, state: str) -> None:
        with _LOCK:
            data = self._load()
            data.get("_outcomes", {}).pop(state, None)
            self._save(data=data)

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
