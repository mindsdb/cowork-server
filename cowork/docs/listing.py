"""Puts a new doc in the artifacts list as soon as its folder is made.

In org tenancy the list and the lookup by slug open only the roots and folders
the database names (held_artifact_roots, artifact_sort_times). A turn end
writes those rows for the folders of its turn: too late for a call later in
the same turn, and never for a doc a person makes outside one.
"""
from __future__ import annotations

import logging
from pathlib import Path
from uuid import UUID

from cowork.common.logger import log_context
from cowork.db.scoped import TenantScope
from cowork.db.units import unit_session
from cowork.services.artifact_autopublish import (
    request_project_location_check,
    request_self_heal_for_untimed_folders,
)
from cowork.services.artifact_locations import keeps_locations
from cowork.services.artifact_sort_times import id_holder_times, record_sort_times
from cowork.services.held_artifact_roots import hold_root

logger = logging.getLogger(__name__)


def record_new_doc(*, scope: TenantScope, project_id: str | None, artifacts_base: Path, slug: str) -> None:
    """Record that ``artifacts_base``, the project's shared root, holds an
    artifact folder, and the time the list sorts ``slug`` by. Reads the file
    store before it opens a session, so run it on a file store thread.

    Never raises, since the doc exists already: a failure is logged, and the
    project's location check, which writes both rows, is asked for."""
    if not project_id or not keeps_locations(scope):
        return
    base = Path(artifacts_base)
    try:
        read = id_holder_times(base=base, slugs=[slug])
        with unit_session(scope=scope) as session:
            hold_root(session, project_id=UUID(str(project_id)))
            record_sort_times(session, project_id=UUID(str(project_id)), times=read.times)
    except Exception:
        logger.error(
            "Could not record a new doc for the artifacts list",
            exc_info=True,
            extra={"event": "new_doc_not_listed", **log_context(project_id=project_id, artifact_slug=slug)},
        )
        request_project_location_check(artifacts_base=base, scope=scope, project_id=str(project_id))
        return
    # The folder was just made, so one with no time failed to read, whatever the reason.
    request_self_heal_for_untimed_folders(
        folders={slug}.difference(read.times), artifacts_base=base, scope=scope, project_id=str(project_id),
    )
