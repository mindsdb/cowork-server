"""Create the signed work item's Linear ticket from its Properties, independently of Plan."""

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated, Literal, NamedTuple

from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel, Field, ValidationError, field_validator
from sqlmodel import Session

from cowork.api.v1.permissions import WindowProof, require
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import findings_sync, linear_writes
from cowork.factory.connector_reads import LINEAR_TEAM_MISSING
from cowork.factory.contract import LINEAR_TICKET_REFUSALS, WORK_ITEM_LINEAR_TICKET_PATH
from cowork.factory.handoffs import signed_draft_in_transaction
from cowork.factory.launch_routes import factory_route
from cowork.factory.linear_contracts import (
    LINEAR_TITLE_MAX_CHARS, LinearBinding, LinearDraft, LinearRefusal, LinearTicketCard,
)
from cowork.factory.linear_documents import DocumentAccount, DocumentProvider
from cowork.factory.linear_provider import ReservedIssueArchived
from cowork.factory.models import AskRow, LinearWriteReceipt
from cowork.factory.notifier import notifier_for
from cowork.factory.start_routes import start_owner
from cowork.factory.work_item_contracts import SourceLink, WorkItem
from cowork.factory.work_item_lock import linear_write_lock, work_item_lock
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)
Owner = Annotated[str, Depends(start_owner)]
router = APIRouter(prefix=factory_route(WORK_ITEM_LINEAR_TICKET_PATH), dependencies=[Depends(require(WindowProof))])


class TicketPreview(BaseModel):
    card: LinearTicketCard
    connection: str
    revision: str


class CreateTicket(LinearDraft):
    """The displayed text including edits and explicit consent to publish and sync Findings."""

    revision: str = Field(pattern=r"^[0-9a-f]{64}$")
    sync_findings: Literal[True]

    @field_validator("sync_findings", mode="before")
    @classmethod
    def _consent(cls, value: object) -> object:
        if value is not True:
            raise ValueError("Confirm sharing Findings")
        return value


class TicketCreated(BaseModel):
    source: SourceLink
    findings_sync_started: bool


class _Destination(NamedTuple):
    provider: DocumentProvider
    account: DocumentAccount
    team_id: str
    team_name: str | None

    @property
    def reservation_prefix(self) -> str:
        # A Properties approval has no agent ask. Its receipt identifies the workspace even after a lost reply.
        return "properties:" + linear_writes.write_fingerprint("workspace", self.account.workspace_id) + ":"


@contextmanager
def _errors() -> Iterator[None]:
    try:
        yield
    except WorkItemNotFound:
        code = "not_found"
    except LinearRefusal as error:
        code = "linear_team_missing" if str(error) == LINEAR_TEAM_MISSING else str(error).partition(":")[0]
        if code not in LINEAR_TICKET_REFUSALS:
            code = "linear_failed"
    except ReservedIssueArchived:
        code = "linear_changed"
    else:
        return
    raise HTTPException(status_code=LINEAR_TICKET_REFUSALS[code], detail=code)


def _eligible(*, db: Session, owner: str, work_item_id: str) -> WorkItem:
    item = get_work_item_in_transaction(session=db, owner_user_id=owner, work_item_id=work_item_id)
    if (item.no_ticket_at is None or item.state in ("combined", "dropped") or item.findings_page_id is None
            or linear_writes.parent_ticket(item) is not None):
        raise LinearRefusal("not_allowed")
    return item


def _preview(*, db: Session, item: WorkItem, destination: _Destination) -> TicketPreview:
    """Bind the editable draft to its owner, signed text, Findings page and selected account and team."""
    signed = signed_draft_in_transaction(session=db, item=item)
    if signed is None:
        raise LinearRefusal("not_allowed")
    _, connection, team = linear_writes.linear_connection(db=db, project_id=item.project_id)
    if (connection, team) != (destination.provider.connection, destination.provider.team):
        raise LinearRefusal("linear_changed")
    try:
        draft = LinearDraft(title=item.title[:LINEAR_TITLE_MAX_CHARS], description=signed.draft)
    except ValidationError:
        raise LinearRefusal("linear_text_refused") from None
    if linear_writes.hidden_text(draft) is not None:
        raise LinearRefusal("linear_text_refused")
    card = LinearTicketCard(team=team, team_name=destination.team_name, priority=item.priority, **draft.model_dump())
    revision = linear_writes.write_fingerprint("properties", [
        item.owner_user_id, item.project_id, item.id, item.findings_page_id, item.title, signed.draft, item.priority,
        connection, destination.account.model_dump(), team, destination.team_id,
    ])
    return TicketPreview(card=card, connection=connection, revision=revision)


@contextmanager
def _destination(*, db_uri: str, owner: str, work_item_id: str) -> Iterator[_Destination]:
    with read_transaction(db_uri=db_uri) as db:
        item = _eligible(db=db, owner=owner, work_item_id=work_item_id)
        project, connection, team = linear_writes.linear_connection(db=db, project_id=item.project_id)
    with DocumentProvider(project=project, connection=connection, team=team, sources=item.sources) as provider:
        # Resolve both before the transaction that rechecks the card. All calls on this provider use one login.
        account = provider.account()
        selected = provider.resolve_team()
        if not selected.id or not account.viewer_id or not account.workspace_id:
            raise LinearRefusal("linear_failed")
        yield _Destination(provider, account, selected.id, selected.name)


class _Recovery(NamedTuple):
    fresh: bool = False
    issue_id: str | None = None
    card: LinearTicketCard | None = None


def _review(shown: TicketPreview, recovery: _Recovery) -> TicketPreview:
    """A lost reply may have left a real issue that someone has since edited."""
    if recovery.card is None:
        return shown
    revision = linear_writes.write_fingerprint("recovery", [
        shown.revision, recovery.issue_id, recovery.card.model_dump(exclude={"team_name"}),
    ])
    return TicketPreview(card=recovery.card, connection=shown.connection, revision=revision)


@router.get("")
def preview_ticket(*, owner: Owner, work_item_id: str, response: Response) -> TicketPreview:
    response.headers["Cache-Control"] = "no-store"
    db_uri = get_app_settings().database.uri
    with _errors(), _destination(db_uri=db_uri, owner=owner, work_item_id=work_item_id) as destination:
        recovery = _recovery(db_uri=db_uri, owner=owner, work_item_id=work_item_id, destination=destination)
        with read_transaction(db_uri=db_uri) as db:
            item = _eligible(db=db, owner=owner, work_item_id=work_item_id)
            return _review(_preview(db=db, item=item, destination=destination), recovery)


def _recovery(*, db_uri: str, owner: str, work_item_id: str, destination: _Destination) -> _Recovery:
    """An uncertain delivery keeps its id. Only an archived issue can give up its reservation."""
    with read_transaction(db_uri=db_uri) as db:
        receipt = db.get(LinearWriteReceipt, (work_item_id, "ticket"))
        if receipt is None:
            return _Recovery()
        linear_writes.refuse_a_second_issue(receipt)
        # Check the account before revealing a previous attempt's issue id, then check the draft again to reserve.
        item = _eligible(db=db, owner=owner, work_item_id=work_item_id)
        _preview(db=db, item=item, destination=destination)
        reserved = receipt.provider_id
        if receipt.ask_id.startswith("properties:"):
            if not receipt.ask_id.startswith(destination.reservation_prefix):
                raise LinearRefusal("linear_changed")
            same_connection = True
        else:
            # Plan's earlier approval records its connection and team, without an account id. A different
            # connection can't establish that the old one never created the issue simply by not seeing it.
            ask = db.get(AskRow, receipt.ask_id)
            binding = LinearBinding.model_validate(ask.linear_binding) if ask is not None and ask.linear_binding else None
            same_connection = binding is not None and binding.connection == destination.provider.connection
    earlier = destination.provider.reserved_issue(reserved)
    if earlier is None:
        if not same_connection:
            raise LinearRefusal("linear_changed")
        return _Recovery()
    if earlier.archived:
        return _Recovery(fresh=True)
    if (earlier.team.key != destination.provider.team or earlier.team.id != destination.team_id
            or earlier.parent is not None):
        raise LinearRefusal("linear_changed")
    try:
        draft = LinearDraft(title=earlier.title, description=earlier.description or "")
        card = LinearTicketCard(team=earlier.team.key, team_name=destination.team_name,
                                priority=earlier.priority, **draft.model_dump())
    except ValidationError:
        raise LinearRefusal("linear_text_refused") from None
    if linear_writes.hidden_text(card) is not None:
        raise LinearRefusal("linear_text_refused")
    return _Recovery(issue_id=earlier.id, card=card)


class _LinkedTicket(NamedTuple):
    source: SourceLink
    target: findings_sync.SyncTarget
    team_id: str


def _create(*, db_uri: str, owner: str, work_item_id: str, body: CreateTicket) -> _LinkedTicket:
    with _destination(db_uri=db_uri, owner=owner, work_item_id=work_item_id) as destination:
        recovery = _recovery(db_uri=db_uri, owner=owner, work_item_id=work_item_id, destination=destination)
        with work_item_lock(work_item_id), write_transaction(db_uri=db_uri) as db:
            item = _eligible(db=db, owner=owner, work_item_id=work_item_id)
            shown = _preview(db=db, item=item, destination=destination)
            reviewed = None
            if shown.revision != body.revision:
                shown = _review(shown, recovery)
                if shown.revision != body.revision:
                    raise LinearRefusal("linear_changed")
                reviewed = shown.card
            approval_id = destination.reservation_prefix + shown.revision
            issue_id = linear_writes.reserve_write_in_transaction(
                db=db, work_item_id=item.id, key="ticket", ask_id=approval_id, fresh=recovery.fresh,
            )
        source = destination.provider.create(
            id=issue_id, parent=None, title=body.title, description=body.description,
            priority=shown.card.priority, approved_team_id=destination.team_id, reviewed=reviewed,
        )
    with work_item_lock(work_item_id), write_transaction(db_uri=db_uri) as db:
        receipt = db.get(LinearWriteReceipt, (work_item_id, "ticket"))
        if receipt is None or receipt.provider_id != issue_id or receipt.ask_id != approval_id:
            raise LinearRefusal("linear_changed")
        receipt.source = source.model_dump(mode="json")
        linear_writes.record_ticket_in_transaction(db=db, owner=owner, work_item_id=work_item_id, source=source,
                                                   title=body.title)
    notifier_for(db_uri=db_uri).publish()
    target = findings_sync.SyncTarget(
        **destination.account.model_dump(), issue_id=issue_id, owner_user_id=owner, project_id=item.project_id,
        work_item_id=item.id, page_id=item.findings_page_id, connection=shown.connection, team=shown.card.team,
        ticket=source.ref, ticket_url=source.url,
    )
    return _LinkedTicket(source, target, destination.team_id)


@router.post("")
def create_ticket(*, owner: Owner, work_item_id: str, body: CreateTicket) -> TicketCreated:
    """Only the owner's window grants publication. Linking the issue never advances a stage or wakes an agent."""
    db_uri = get_app_settings().database.uri
    with _errors(), linear_write_lock(work_item_id=work_item_id, target="ticket"):
        if linear_writes.hidden_text(body) is not None:
            raise LinearRefusal("linear_text_refused")
        linked = _create(db_uri=db_uri, owner=owner, work_item_id=work_item_id, body=body)
    # An issue already linked stays linked if sync can't start. set_consent verifies the new issue's UUID and
    # account against the card before publishing any Findings, even if the connection changed during creation.
    try:
        state = findings_sync.set_consent(db_uri=db_uri, owner_user_id=owner, work_item_id=work_item_id,
                                          shown=linked.target, enabled=True, approved_team_id=linked.team_id)
    except Exception as error:
        logger.warning("Could not start Findings sync for the linked ticket",
                       extra={"work_item_id": work_item_id, "error_type": type(error).__name__})
        started = False
    else:
        started = state.state in ("synced", "pending", "conflict")
    return TicketCreated(source=linked.source, findings_sync_started=started)
