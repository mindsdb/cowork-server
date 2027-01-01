"""Read a Code Project's own permission mode for the agents a next-agent ask starts.

The ask's setting itself, and the rule that turns this mode into an agent's
mode, live in ``cowork.factory.permission_contracts``.
"""

import json
import os
import re
from typing import get_args

from sqlmodel import Session

from cowork.coding.contracts import PermissionMode
from cowork.common.paths import cowork_home, read_bounded
from cowork.factory.contract import PermissionModeFlag
from cowork.factory.watched_files import open_named_file
from cowork.factory.work_item_repositories import WorkItemProjectNotFound, local_project_in_transaction
from cowork.services.project_repositories import code_settings


def project_permission_mode(*, session: Session, project_id: str) -> PermissionMode | None:
    """The Code Project's own permission mode, read in the caller's transaction the way Code mode reads it
    (``code_settings``). None when the desktop's active store holds no such Project; any other failure raises."""
    try:
        project = local_project_in_transaction(session=session, project_id=project_id)
    except WorkItemProjectNotFound:
        return None
    return code_settings(project).permission_mode


def claude_mindshub_skips_asks(*, project_id: str) -> bool | None:
    """Read this project's hosted Claude settings as desktop main does. An unreadable setting holds Auto."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", project_id):
        return None
    try:
        with open_named_file(base=cowork_home(), parts=("claude-mindshub", project_id, "settings.json")) as fd:
            size = os.fstat(fd).st_size
            if size > 64 * 1024 * 1024:  # Desktop's MAX_CONFIG_FILE_BYTES.
                return None
            content = b"".join(read_bounded(fd, size)).decode("utf-8-sig")
        settings = json.loads(content, parse_constant=_invalid_json_number) if content.strip() else {}
    except FileNotFoundError:
        return False
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(settings, dict) or not isinstance(settings.get("enabledPlugins", {}), dict):
        return None
    permissions = settings.get("permissions", {})
    if not isinstance(permissions, dict):
        return None
    if any("disableAutoMode" in obj and obj["disableAutoMode"] != "disable" for obj in (settings, permissions)):
        return None
    mode = permissions.get("defaultMode", "default")
    if mode not in (*get_args(PermissionModeFlag), "manual"):
        return None
    return mode in ("dontAsk", "bypassPermissions")


def _invalid_json_number(_value: str) -> None:
    raise ValueError("Invalid JSON number")
