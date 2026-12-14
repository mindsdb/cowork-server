"""The artifact_locations rows (cowork/models/artifact_location.py).

Org tenancy only: there `COWORK_HOME` is the shared file store, where every
listing and stat goes to the file server. Every function here is a database
step and takes a scoped session; the file store steps that find or open the
folders run on their own threads (cowork/db/units.py, run_efs).

Only a writer that checked every root of a project (a lookup's scan, the
backfill's walk) writes a row, with record_checked_folders, since a writer
that saw fewer roots could miss another folder holding the id. A row moves
with a task's folders and is deleted with its folder.

The folder a row names keeps the id while it holds it. Another folder of the
project holding the same id, such as one whose metadata a member rewrote, is
a duplicate: it is logged, the row stays as it was, and a lookup that finds
both answers with the row's folder. Every lookup opens the row's folder
first, so a row whose folder no longer holds the id is found there, and the
lookup's scan moves or drops it, though only to a folder with the same
recorded owner (record_checked_folders). An id is marked conflicted only when
no row can say which folder keeps it: two folders found before any row
exists, or with a row a lookup just found no longer holding the id.
Its lookups then list the project's roots and answer 409 when two of its
folders are in the roots that decide the lookup (the caller's own, or every
member's when the caller's own hold none), as before rows existed. The mark
clears once a strict count of every root finds the folder the row names
alone: a lookup's, at most once per id every 15 minutes on each replica
(cowork.api.v1.artifact_scope._open_or_scan), or the backfill's walk while
its pass runs.

A turn end sees only the folders it made, so it writes no row; it logs a
folder holding an id whose row names another folder of the project
(record_made_folder). A full listing of the project's shared root (a turn
end with no list of the folders its tools touched, the scheduled self-heal)
logs each listed folder the same way (record_listed_folders), so a copy no
turn end claims is logged too, except that a row naming a folder of that
shared root which the listing read and found gone or holding another id (a
rename) is stale, not a second folder, and is left for the id's next lookup
to move. Neither marks a row conflicted: a mark only changes a lookup while
the row's folder holds the id, and then the row's folder answers. A listing
that could not read a folder, or the root itself, asks for the project's
location check, which lists it again
(artifact_autopublish.request_self_heal_for_unread_folders). A folder
whose name is not valid UTF-8 counts toward a conflict, but no row names
it, since no row can store it.
"""
from __future__ import annotations

import logging
from collections.abc import Sequence
from enum import Enum
from typing import NamedTuple
from uuid import UUID

from sqlalchemy.exc import IntegrityError

from cowork.common.logger import log_context
from cowork.db.scoped import ScopedSession, TenantScope
from cowork.models.artifact_location import ArtifactLocation
from cowork.services.artifact_identity import ListedIds, storable_name

logger = logging.getLogger(__name__)


class Location(NamedTuple):
    """Where one artifact's folder is: the project's shared artifacts root
    when `conversation_id` is None, else that conversation's legacy root."""

    project_id: UUID
    conversation_id: UUID | None
    slug: str


class LocationRow(NamedTuple):
    """An artifact id's row: the folder it names, and whether the id is
    conflicted, held by two folders of that folder's project."""

    location: Location
    conflicted: bool


class RecordOutcome(Enum):
    """What record_checked_folders left in the table for one id."""

    #: No row, and no folder to record.
    NOTHING = "nothing"
    #: The row names the one folder holding the id.
    RECORDED = "recorded"
    #: The row marks the id conflicted.
    CONFLICTED = "conflicted"
    #: The row is gone: its folder no longer holds the id, and no folder does.
    DROPPED = "dropped"
    #: The row stays as it was: it names a folder the writer did not find,
    #: which may still hold the id, or one of two or more folders holding the
    #: id, the others logged as duplicates.
    KEPT = "kept"


def keeps_locations(scope: TenantScope) -> bool:
    """Whether this caller's artifacts have rows: org tenancy, with an org."""
    return bool(scope.org_mode and scope.org_id)


def _row(session: ScopedSession, artifact_id: str) -> ArtifactLocation | None:
    return session.exec(
        session.select(ArtifactLocation).where(ArtifactLocation.artifact_id == artifact_id)
    ).first()


def _location(row: ArtifactLocation) -> Location:
    return Location(row.project_id, row.conversation_id, row.slug)


def _log_conflicted(location: Location) -> None:
    logger.warning(
        "an artifact id is held by two folders of one project; its lookups list the project's roots",
        extra=log_context(project_id=location.project_id, artifact_slug=location.slug),
    )


def _log_duplicate(location: Location, *, duplicate: str) -> None:
    logger.warning(
        "an artifact id is also held by a folder its location row does not name; the row's folder keeps the id",
        extra=log_context(
            project_id=location.project_id,
            conversation_id=location.conversation_id,
            artifact_slugs=(location.slug, duplicate),
        ),
    )


def _may_move(session: ScopedSession, stale: Location, to: Location) -> bool:
    """Whether a row whose folder `stale` no longer holds its id may move to
    `to`, the one folder found holding it: when `stale` has no recorded owner,
    or `to` has the same one. A folder whose id is briefly unreadable or gone,
    as while its owner's agent rewrites it, never hands the id to another
    member's copy."""
    from cowork.services.artifact_ownership import recorded_owner

    def owner_of(folder: Location) -> str | None:
        return recorded_owner(
            session, project_id=folder.project_id, conversation_id=folder.conversation_id, slug=folder.slug,
        )

    owner = owner_of(stale)
    if owner is None or owner_of(to) == owner:
        return True
    logger.warning(
        "an artifact id's location row keeps naming its folder: the one folder found holding the id has another owner",
        extra=log_context(
            project_id=stale.project_id,
            conversation_id=stale.conversation_id,
            artifact_slugs=(stale.slug, to.slug),
        ),
    )
    return False


def _insert(
    session: ScopedSession, *, artifact_id: str, location: Location, conflicted: bool,
) -> ArtifactLocation | None:
    """Add `artifact_id`'s row. None once it is written, or the row another
    writer recorded between the caller's read and this insert."""
    if conflicted:
        _log_conflicted(location)
    session.add(ArtifactLocation(
        artifact_id=artifact_id,
        project_id=location.project_id,
        conversation_id=location.conversation_id,
        slug=location.slug,
        conflicted=conflicted,
    ))
    try:
        session.commit()
        return None
    except IntegrityError:
        session.rollback()
        row = _row(session, artifact_id)
        if row is None:
            raise
        return row


def _write(session: ScopedSession, row: ArtifactLocation, *, location: Location, conflicted: bool) -> None:
    if conflicted and not row.conflicted:
        _log_conflicted(location)
    row.project_id, row.conversation_id, row.slug = location
    row.conflicted = conflicted
    session.add(row)
    session.commit()


def find_location(session: ScopedSession, artifact_id: str) -> LocationRow | None:
    """The row of `artifact_id` in the caller's organization."""
    if not keeps_locations(session.scope):
        return None
    row = _row(session, artifact_id)
    return LocationRow(_location(row), row.conflicted) if row is not None else None


def record_made_folder(session: ScopedSession, *, artifact_id: str, location: Location) -> None:
    """Note that a turn made `location`, a folder holding `artifact_id`.

    A turn sees only the folders it made, and an older folder without a row
    may hold the same id, so it writes no row: the id's first lookup lists
    every root of the project and records what it finds. When the id's row
    names another folder of `location`'s project, `location` is logged as a
    duplicate and the row stays as it was.
    """
    if not keeps_locations(session.scope):
        return
    row = _row(session, artifact_id)
    if row is not None:
        _log_if_held_elsewhere(row, location=location)


def record_listed_folders(session: ScopedSession, *, project_id: UUID, listing: ListedIds) -> None:
    """Note what a full listing of `project_id`'s shared artifacts root found:
    each folder named in `listing.ids`, holding the id it maps to. As for a
    folder a turn made (record_made_folder), a listed folder whose id has a
    row naming another folder of the project is logged as a duplicate, and
    no row is written or marked. So a copy no turn end claims, such as one a
    shell `cp -r` makes, is logged too. One query reads every id's row.

    A row naming a folder of this shared root is not logged when the listing
    read that folder and shows it gone or holding another id. After a
    rename, such as a shell `mv brief brief-renamed`, the row is stale
    rather than one of two folders, and the id's next lookup moves it. A
    folder the listing could not stat or read (`listing.unreadable`) may
    still hold the id, so its copy is logged, and so is one whose row names
    a legacy conversation root, which this listing cannot see. The caller
    asks for the project's location check when the listing could not read a
    folder (artifact_autopublish.request_self_heal_for_unread_folders),
    since an unread copy is not logged here.
    """
    if not keeps_locations(session.scope) or not listing.ids:
        return
    rows = session.exec(
        session.select(ArtifactLocation).where(ArtifactLocation.artifact_id.in_(set(listing.ids.values())))
    ).all()
    by_id = {row.artifact_id: row for row in rows}
    for slug, artifact_id in listing.ids.items():
        row = by_id.get(artifact_id)
        if row is None:
            continue
        if (
            row.conversation_id is None
            and row.project_id == project_id
            and row.slug not in listing.unreadable
            and listing.ids.get(row.slug) != artifact_id
        ):
            continue
        _log_if_held_elsewhere(row, location=Location(project_id, None, slug))


def _log_if_held_elsewhere(row: ArtifactLocation, *, location: Location) -> None:
    """Log `location`, a folder holding `row`'s id, as a duplicate when it is
    another folder of the project the row names. A conflicted id is already
    known to be held twice."""
    if row.conflicted:
        return
    current = _location(row)
    if current != location and current.project_id == location.project_id:
        _log_duplicate(current, duplicate=location.slug)


def record_checked_folders(
    session: ScopedSession,
    *,
    artifact_id: str,
    folders: Sequence[Location],
    replaces: Location | None = None,
) -> RecordOutcome:
    """Record what a writer found after it checked every root of one project
    for `artifact_id`: `folders`, every folder there holding the id.

    An id with no row gets one: for its one folder, or marked conflicted for
    two or more. An existing row keeps the folder it names unless the writer
    has just found that folder no longer holds the id and says so in
    `replaces`: then the row moves to what the writer found, marked
    conflicted for two or more folders, or is dropped when it found nothing.
    It moves to one other folder only when that folder has the same recorded
    owner, or the stale one has none (_may_move). Without `replaces`, two
    folders found never mark a row that is not conflicted: the folders other
    than the row's are logged as duplicates, since the row's folder may
    still hold the id, as one the writer could not read does. Otherwise the
    row stays as it was, since the folder it names may still hold the id:
    one in another project, or one the writer could not read. A conflicted
    row whose folder is the one folder found is no longer conflicted, so a
    writer passes a lone
    folder that may change a row only from a count that read every root and
    folder past every cache (the lookup's _strictly_held, the backfill's
    walk): a folder whose read failed is never taken for one holding no id.

    A folder whose name no row can store (artifact_identity.storable_name)
    counts toward a conflict, and a row never names it. When every folder
    found is such a one, nothing is written.
    """
    if not keeps_locations(session.scope):
        return RecordOutcome.NOTHING
    storable = [folder for folder in folders if storable_name(folder.slug)]
    row = _row(session, artifact_id)
    if folders and not storable:
        return RecordOutcome.NOTHING if row is None else RecordOutcome.KEPT
    if row is None:
        if not folders:
            return RecordOutcome.NOTHING
        conflicted = len(folders) > 1
        row = _insert(session, artifact_id=artifact_id, location=storable[0], conflicted=conflicted)
        if row is None:
            return RecordOutcome.CONFLICTED if conflicted else RecordOutcome.RECORDED
    current = _location(row)
    stale = replaces is not None and current == replaces
    if not folders:
        if not stale:
            return RecordOutcome.KEPT
        session.delete(row)
        session.commit()
        return RecordOutcome.DROPPED
    if len(folders) > 1:
        if stale:
            _write(session, row, location=storable[0], conflicted=True)
            return RecordOutcome.CONFLICTED
        if current.project_id != storable[0].project_id:
            return RecordOutcome.KEPT
        if row.conflicted:
            return RecordOutcome.CONFLICTED
        for folder in folders:
            if folder != current:
                _log_duplicate(current, duplicate=folder.slug)
        return RecordOutcome.KEPT
    if current == storable[0]:
        if row.conflicted:
            _write(session, row, location=current, conflicted=False)
        return RecordOutcome.RECORDED
    if not stale or not _may_move(session, current, storable[0]):
        return RecordOutcome.KEPT
    _write(session, row, location=storable[0], conflicted=False)
    return RecordOutcome.RECORDED


def move_locations(
    session: ScopedSession, *, project_id: UUID, moved: dict[str, str], to_project_id: UUID,
) -> None:
    """Follow folders moved from `project_id`'s shared root to `to_project_id`'s:
    `moved` maps each old slug to its new one."""
    if not keeps_locations(session.scope) or not moved:
        return
    rows = session.exec(
        session.select(ArtifactLocation).where(
            ArtifactLocation.project_id == project_id,
            ArtifactLocation.conversation_id.is_(None),
            ArtifactLocation.slug.in_(list(moved)),
        )
    ).all()
    for row in rows:
        row.project_id, row.slug = to_project_id, moved[row.slug]
        session.add(row)
    session.commit()


def forget_location(session: ScopedSession, artifact_id: str, location: Location) -> None:
    """Delete `artifact_id`'s row when it names `location`, the folder just
    deleted. A row naming another folder stays: that folder still holds the
    id. So does a conflicted row, since another folder of the project may
    still hold it; the next lookup's scan decides."""
    if not keeps_locations(session.scope):
        return
    row = _row(session, artifact_id)
    if row is not None and not row.conflicted and _location(row) == location:
        session.delete(row)
        session.commit()
