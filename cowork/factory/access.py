"""Who reads a Factory record in org mode, and who changes it.

A record belongs to a project and to its author, the person whose agent or window made it. Everyone who sees the
project reads the record, and its author alone changes it. ``Audience`` is the first rule, for one caller in one
transaction: a list filters by ``Audience.clause``, and a read of one record asks ``Audience.sees``.

An author keeps their own record when its project is deleted, and loses it when the project is no longer shared with
them, since a project they can't see is not found, everywhere (``cowork.services.project_access``). While MindsHub
can't say which teams they are in, they keep their own records, and a team's other projects read as not shared.

The rules here answer ``cloud.CLOUD_ROUTES``: each open route names one. ``AuthorWrites`` is checked by the gate
(``cloud.FactoryCaller``) before the route runs. The other two say which check the route's own transaction makes.

The desktop has one person per store, so it has no audience: ``caller_audience`` answers None there, and a read with
none filters nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal, NamedTuple

from pydantic import JsonValue
from sqlalchemy import and_, or_
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import Session

from cowork.db.scoped import ScopedSession
from cowork.factory.ask_ids import decode_ask_id
from cowork.factory.caller import caller_scope, in_org_mode
from cowork.factory.models import AskRow, FactorySendRecordRow, FactorySessionRow, FactoryWorkItemRow
from cowork.factory.work_item_contracts import canonical_work_item_id
from cowork.services.mindshub_client import MINDSHUB_TTL_FAIL_S, TEAMS_UNREACHABLE, MindsHubUnreachable
from cowork.services.project_access import audiences, current_viewer, lost_access
from cowork.services.projects import ProjectService

#: Whose records a list answers with: the caller's own, or everyone's in the projects the caller sees.
Whose = Literal["me", "everyone"]

#: The refusal's code when someone who can read a record asks to change it. cowork's src/shared/factory-contract.ts
#: mirrors it.
NOT_AUTHOR = "not_author"


class RecordOwner(NamedTuple):
    """Whose a stored record is, and where."""

    author: str
    project_id: str


@dataclass(frozen=True)
class Audience:
    """The records ``reader`` sees, read in one transaction. A project narrowed after it still counts in it, so each
    transaction reads its own (``caller_audience``)."""

    reader: str
    #: The projects shared with the reader, by id.
    visible: frozenset[str]
    #: The projects that exist and aren't shared with the reader, once that is known (``lost_access``).
    lost: frozenset[str]
    #: MindsHub couldn't name the reader's teams, so a project missing from ``visible`` may be theirs to see.
    teams_unanswered: bool
    whose: Whose = "everyone"

    def sees(self, owner: RecordOwner) -> bool:
        if owner.author == self.reader:
            return owner.project_id not in self.lost
        return self.whose == "everyone" and owner.project_id in self.visible

    def clause(self, *, author: ColumnElement[str], project_id: ColumnElement[str]) -> ColumnElement[bool]:
        """``sees`` in SQL, over a table's author and project columns."""
        own = and_(author == self.reader, project_id.not_in(sorted(self.lost)))
        if self.whose == "me":
            return own
        return or_(own, self.teammates(author=author, project_id=project_id))

    def teammates(self, *, author: ColumnElement[str], project_id: ColumnElement[str]) -> ColumnElement[bool]:
        """The records other people made in the projects the reader sees."""
        return and_(author != self.reader, project_id.in_(sorted(self.visible)))


def caller_audience(*, session: Session, whose: Whose = "everyone") -> Audience | None:
    """The caller's audience in ``session``'s transaction, or None on the desktop. The route reads the caller's teams
    first (``cloud.learn_callers_teams``), so nothing here waits for MindsHub."""
    if not in_org_mode():
        return None
    scoped = ScopedSession(session, caller_scope())
    viewer = current_viewer(scoped.scope)
    shared = audiences(scoped, ProjectService(scoped).list_org_projects())
    return Audience(
        reader=str(scoped.scope.user_id),
        visible=frozenset(str(project) for project, audience in shared.items() if viewer.sees(audience)),
        lost=frozenset(str(project) for project, audience in shared.items() if lost_access(viewer, audience)),
        teams_unanswered=viewer.teams_unanswered(), whose=whose,
    )


def readable(
    *, audience: Audience | None, reader: str, author: ColumnElement[str], project_id: ColumnElement[str],
) -> ColumnElement[bool]:
    """The records ``reader`` reads, over a table's author and project columns: the ones ``audience`` sees in org
    mode, and the reader's own on the desktop."""
    return author == reader if audience is None else audience.clause(author=author, project_id=project_id)


def teams_unreachable() -> MindsHubUnreachable:
    """The 503 for a refusal that a team could turn around. MindsHub isn't asked again for the caller's teams before
    the time it names passes."""
    return MindsHubUnreachable(TEAMS_UNREACHABLE, retry_after=int(MINDSHUB_TTL_FAIL_S))


def readable_owner(*, session: Session, owner: RecordOwner | None, reader: str) -> RecordOwner | None:
    """``owner`` when ``reader``, the caller, may read their record, else None, the same for a record that isn't
    there. While MindsHub can't name the caller's teams it raises ``MindsHubUnreachable`` for both, so the answer
    tells nobody that the record exists. On the desktop a record is its author's alone."""
    audience = caller_audience(session=session)
    if audience is None:
        return owner if owner is not None and owner.author == reader else None
    if owner is not None and audience.sees(owner):
        return owner
    if audience.teams_unanswered:
        raise teams_unreachable()
    return None


# ── the record a request names ────────────────────────────────────────────


@dataclass(frozen=True)
class RecordAsk:
    """What a request names its record by."""

    path: Mapping[str, str]
    query: Mapping[str, str]
    #: The request's JSON, for a rule with ``by_body``; None when it isn't JSON.
    body: JsonValue = None


def work_item_owner(*, session: Session, work_item_id: str) -> RecordOwner | None:
    if canonical_work_item_id(work_item_id=work_item_id) is None:
        return None
    row = session.get(FactoryWorkItemRow, work_item_id)
    return None if row is None else RecordOwner(author=row.owner_user_id, project_id=row.project_id)


def session_owner(*, session: Session, session_id: str) -> RecordOwner | None:
    # PostgreSQL refuses a NUL in a bound text value, and no id holds one.
    row = None if "\x00" in session_id else session.get(FactorySessionRow, session_id)
    return None if row is None else RecordOwner(author=row.user_id, project_id=row.project_id)


def _named_work_item(session: Session, asked: RecordAsk) -> RecordOwner | None:
    return work_item_owner(session=session, work_item_id=asked.path["work_item_id"])


def _named_ask(session: Session, asked: RecordAsk) -> RecordOwner | None:
    ask_id = decode_ask_id(asked.path["ask_id"], asked.query.get("id_encoding"))
    row = None if ask_id is None or "\x00" in ask_id else session.get(AskRow, ask_id)
    return None if row is None else RecordOwner(author=row.user_id, project_id=row.project_id)


def _named_send_record(session: Session, asked: RecordAsk) -> RecordOwner | None:
    """The stored send's owner, or, for the write that makes one, the owner of the agent its body names."""
    record_id = asked.path["record_id"]
    row = None if "\x00" in record_id else session.get(FactorySendRecordRow, record_id)
    if row is not None:
        return RecordOwner(author=row.owner_user_id, project_id=row.project_id)
    agent = asked.body.get("session_id") if isinstance(asked.body, dict) else None
    return session_owner(session=session, session_id=agent) if isinstance(agent, str) else None


# ── the rules ─────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class AudienceReads:
    """The route answers with records the caller sees, which its own read filters (``caller_audience`` or
    ``readable_owner``)."""


@dataclass(frozen=True)
class CheckedInItsWrite:
    """The route's write checks the caller itself, since what it checks can change while the write waits for its lock:
    an editor adds work to a project, and a project's owner or an admin stops an agent. ``by`` names the check."""

    by: str


@dataclass(frozen=True)
class AuthorWrites:
    """Only the record's author. The gate refuses anyone else who can read it with 403 ``NOT_AUTHOR``, and everyone
    who can't with 404 ``missing``, as it answers for a record that isn't there. No code moves a stored record to
    another author, so the answer still holds when the route's write runs."""

    record: Callable[[Session, RecordAsk], RecordOwner | None]
    missing: str
    by_body: bool = False
    #: False for a route whose work needs an agent's process, which org mode doesn't run yet. A teammate still learns
    #: that the record isn't theirs, and for its author the route stays closed.
    served: bool = True


RouteRule = AudienceReads | CheckedInItsWrite | AuthorWrites

EDITS_WORK_ITEM = AuthorWrites(record=_named_work_item, missing="work_item_not_found")
ANSWERS_ASK = AuthorWrites(record=_named_ask, missing="ask_not_found", served=False)
SENDS_TEXT = AuthorWrites(record=_named_send_record, missing="not_found", by_body=True, served=False)
