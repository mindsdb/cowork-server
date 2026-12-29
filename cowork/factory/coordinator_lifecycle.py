"""Project-scoped offers to restart a stopped coordinator or replace the current one."""

import asyncio
import logging
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any, Literal, NamedTuple
from uuid import UUID, uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator
from sqlmodel import Session, col, select

from cowork.factory.ask_broker import finish_in_transaction, record_opening_in_transaction, withdraw_in_transaction
from cowork.factory.ask_records import Ask, Proposal, ReplaceReason
from cowork.factory.contract import HostedHarness
from cowork.factory.coordinator_successors import visible_coordinator
from cowork.factory.dialect import on_postgresql
from cowork.factory.events import STREAM_SOURCES, SessionLaunchingData
from cowork.factory.library import _head_body, _markdown
from cowork.factory.library_contracts import PageActor
from cowork.factory.library_listing import listed
from cowork.factory.models import (
    STOPPED_COORDINATOR, STOPPED_COORDINATOR_POSTGRESQL, AskRow, FactoryEventRow, FactorySessionRow, LibraryPageRow,
    PageVersionRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.session_launches import active_agent_launch_in_transaction, uncancelled_launch
from cowork.factory.session_resume import ResumeNote
from cowork.factory.session_state import SessionProjection
from cowork.factory.stop_commands import StopBatch, StopRequest, claim_stop, lifecycle_stop_capability, settle_expired_ends
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)
LifecycleKind = Literal["coordinator_replace", "coordinator_restart"]


class CoordinatorChanged(ValueError):
    """The user's card no longer names the current coordinator or its open offer."""


#: The most a stored launch check may hold once encoded, its detail included.
LAUNCH_CHECK_MAX_BYTES = 4096
#: The most launch checks one accepted Replace or one hold keeps.
LAUNCH_CHECKS_MAX = 32


class LaunchCheck(BaseModel):
    """One of desktop main's launch checks as the window showed it. Mirrors cowork's ``LaunchCheck`` in
    src/shared/factory-launch-checks.ts, whose every variant carries a code, a level and, for some, a detail.
    Desktop main compares an accepted warning with a fresh one field by field, so the detail comes back as sent."""

    model_config = ConfigDict(extra="forbid")
    code: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    level: Literal["refusal", "wait", "warning"]
    detail: dict[str, Any] | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _fits(self) -> "LaunchCheck":
        # Encoding also refuses a value the store's own write couldn't encode.
        if len(self.model_dump_json().encode()) > LAUNCH_CHECK_MAX_BYTES:
            raise ValueError("launch_check_too_large")
        return self


#: The most repository checkouts one accepted Replace keeps, and the longest path. Mirrors cowork's
#: ``CODEX_CHECKOUTS_MAX`` and ``CHECKOUT_PATH_MAX_CHARS`` in src/shared/factory-launch.ts.
CODEX_CHECKOUTS_MAX = 64
CHECKOUT_PATH_MAX_CHARS = 4096


class CodexCheckout(BaseModel):
    """A repository checkout a Codex tab's checks read, as the Replace click checked it. Mirrors cowork's
    ``CodexCheckout`` in src/shared/factory-launch.ts, whose ``isCheckoutPath`` this path passes too."""

    model_config = ConfigDict(extra="forbid")
    path: str = Field(min_length=1, max_length=CHECKOUT_PATH_MAX_CHARS)
    base_ref: str | None = Field(default=None, min_length=1, max_length=1024)
    include_copy: bool = False

    @model_validator(mode="after")
    def _checkout_path(self) -> "CodexCheckout":
        path = self.path
        if "\0" in path or not (path.startswith("/") or path == "~" or path.startswith("~/")) or ".." in path.split("/"):
            raise ValueError("invalid_checkout_path")
        return self


class AcceptedChecks(BaseModel):
    """What a Replace click accepted: the warnings it showed, the skill graph's warning revision, and on a Codex
    tab the checkouts its checks read. Desktop main launches the successor with exactly these (cowork's
    ``LaunchOptions.acknowledgedWarnings``, ``skillWarningRevision`` and ``codexCheckouts``), so a warning the click
    never showed holds the start."""

    model_config = ConfigDict(extra="forbid")
    acknowledged_warnings: list[LaunchCheck] = Field(default_factory=list, max_length=LAUNCH_CHECKS_MAX)
    skill_warning_revision: str | None = Field(default=None, min_length=1, max_length=128)
    codex_checkouts: list[CodexCheckout] = Field(default_factory=list, max_length=CODEX_CHECKOUTS_MAX)

    @model_validator(mode="after")
    def _warnings_only(self) -> "AcceptedChecks":
        if any(check.level != "warning" for check in self.acknowledged_warnings):
            raise ValueError("only_warnings_are_accepted")
        return self


class ReplaceHold(BaseModel):
    """Why desktop main started no successor for an accepted Replace. ``checks`` when a launch check refused,
    waited, or warned with a warning the click didn't accept, with those checks; otherwise the launcher's own
    refusal code, such as ``go_refused`` with its ``go``."""

    model_config = ConfigDict(extra="forbid")
    code: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    go: str | None = Field(default=None, min_length=1, max_length=64, pattern=r"^[a-z0-9_]+$")
    checks: list[LaunchCheck] = Field(default_factory=list, max_length=LAUNCH_CHECKS_MAX)


class ReplaceStart(BaseModel):
    """``AskRow.replace_start`` on an accepted Replace."""

    accepted: AcceptedChecks
    hold: ReplaceHold | None = None
    held_at: AwareDatetime | None = None


#: Why a Replace closed without a successor, on the Restart card that follows it: its note changed after the
#: old coordinator wrote it, or its text can't open a session. Kept in the Replace ask's ``launch_failure_reason``.
ReplaceRefusal = Literal["note_changed", "note_invalid"]


class LifecycleCard(BaseModel):
    ask_id: str
    session_id: str
    kind: LifecycleKind
    #: ``offer`` until Replace, ``writing`` while the old coordinator writes its note, then ``starting`` while
    #: desktop main starts the successor from it, or ``held`` when that start waits on ``hold``.
    stage: Literal["offer", "writing", "starting", "held"]
    note: ResumeNote | None
    stopped_at: AwareDatetime | None
    hold: ReplaceHold | None = Field(default=None, exclude_if=lambda value: value is None)
    #: On a Restart card, why the Replace before it in this stop started nothing.
    replace_refused: ReplaceRefusal | None = Field(default=None, exclude_if=lambda value: value is None)


class LifecycleAction(BaseModel):
    """A click on a lifecycle card. ``replace`` sends the checks the click accepted. ``accept`` replaces them on a
    start held for checks, after the window showed the new ones, and ``retry`` clears any other hold, so desktop
    main starts the successor again from the same note."""

    model_config = ConfigDict(extra="forbid")
    project_id: UUID
    session_id: str
    ask_id: str
    action: Literal["replace", "cancel", "accept", "retry"]
    accepted: AcceptedChecks | None = None

    @model_validator(mode="after")
    def _accepted_with_its_actions(self) -> "LifecycleAction":
        # A Replace with nothing to accept may leave ``accepted`` out. An accept always sends it.
        if self.accepted is not None and self.action not in ("replace", "accept"):
            raise ValueError("accepted_names_replace_or_accept")
        if self.action == "accept" and self.accepted is None:
            raise ValueError("accept_needs_accepted")
        return self


def current_launch(*, session: Session, owner: str, project_id: str) -> FactoryEventRow | None:
    launch = active_agent_launch_in_transaction(
        session=session, user_id=owner, project_id=project_id, flow_agent="coordinator",
    )
    if launch is not None:
        return launch
    # A stopped coordinator can outlive its process. Never revive an earlier coordinator when its successor ends.
    latest = _newest_coordinator_launch(session=session, owner=owner, project_id=project_id)
    if latest and latest.session_id:
        record = session.get(FactorySessionRow, latest.session_id)
        if record and record.projection.get("state") == "stopped":
            return latest
    return None


def _newest_coordinator_launch(*, session: Session, owner: str, project_id: str) -> FactoryEventRow | None:
    """The project's newest visible, uncancelled coordinator launch, open or not."""
    return session.exec(select(FactoryEventRow).where(
        FactoryEventRow.user_id == owner, FactoryEventRow.project_id == project_id,
        FactoryEventRow.kind == "session.launching", FactoryEventRow.source == "launcher",
        col(FactoryEventRow.data)["flow_agent"].as_string() == "coordinator", uncancelled_launch(),
        visible_coordinator(col(FactoryEventRow.session_id)),
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()


def superseded_coordinator(*, session: Session, owner: str, project_id: str, session_id: str) -> bool:
    """Whether a later coordinator took over the project from the coordinator ``session_id``: the project's newest
    visible, uncancelled coordinator launch names another session, as after a replacement or a fresh start once
    it ended. A reopen of the earlier one would run a second coordinator beside the current one."""
    latest = _newest_coordinator_launch(session=session, owner=owner, project_id=project_id)
    return latest is not None and latest.session_id != session_id


def _asks(*, owner: str, project_id: str, session_id: str):
    return select(AskRow).where(AskRow.user_id == owner, AskRow.project_id == project_id, AskRow.session_id == session_id,
                                col(AskRow.kind).in_(("coordinator_replace", "coordinator_restart")))


def _open_card(
    session: Session, launch: FactoryEventRow, kind: LifecycleKind, at: datetime, reason: ReplaceReason | None,
) -> AskRow:
    """The coordinator's open lifecycle card, which a Replace card opens with ``reason``. An open card answers every
    later signal as it stands, so it keeps the reason it opened with."""
    scope = dict(owner=launch.user_id, project_id=launch.project_id, session_id=launch.session_id)
    existing = session.exec(_asks(**scope).where(AskRow.state == "open")).first()
    if existing:
        return existing
    pick = SessionLaunchingData.model_validate(launch.data)
    proposal = Proposal(flow_agent="coordinator", start_line="", working_folder="", harness=launch.harness,
                        launch_mode=pick.launch_mode, replaces=launch.session_id,
                        replace_reason=reason) if kind == "coordinator_replace" else None
    ask = Ask(ask_id=f"coordinator-{uuid4()}", kind=kind, session_id=launch.session_id, harness=launch.harness,
              proposal=proposal, opened_at=at, answerable_in=["inbox"],
              summary="Replace the coordinator?" if proposal else "Restart the coordinator from its note?")
    record_opening_in_transaction(
        db=session, ask=ask, user_id=launch.user_id, project_id=launch.project_id, source="sidecar",
    )
    row = session.get(AskRow, ask.ask_id)
    assert row is not None
    return row


def left_stopped(session: Session, record: FactorySessionRow) -> bool:
    """Whether the person closed the coordinator ``record``'s Restart card with Leave it stopped during its current
    stop. A later stop has a later ``state_since``, so it clears this, and a coordinator that isn't stopped never is."""
    if record.projection.get("state") != "stopped":
        return False
    stopped = SessionProjection.model_validate(record.projection).state_since
    return session.exec(_asks(owner=record.user_id, project_id=record.project_id, session_id=record.session_id)
                        .where(AskRow.kind == "coordinator_restart", AskRow.state == "answered",
                               AskRow.decision == "cancel", col(AskRow.closed_at) >= stopped).limit(1)).first() is not None


def _restart_offered(session: Session, record: FactorySessionRow) -> bool:
    """Whether the stopped coordinator ``record`` gets a Restart card: it has a note to start again from, and the
    person didn't close this stop's card with Leave it stopped (``left_stopped``). A later stop offers Restart
    again, and the Start box resumes a coordinator left stopped with no card. While desktop main still ends its
    process, the card waits, and the event that says it is done opens it (``observe_event``)."""
    if record.projection.get("ending_process") is not None:
        return False
    if record.projection.get("line_code") == "stopped_no_note" or not _resume_page(
        session, record.user_id, record.project_id, record.session_id,
    ):
        return False
    return not left_stopped(session, record)


def _offer_for_current(session: Session, launch: FactoryEventRow, reason: ReplaceReason) -> AskRow | None:
    record = session.get(FactorySessionRow, launch.session_id)
    at = datetime.now(UTC)
    if record is not None and record.projection.get("state") == "stopped":
        # The incumbent can have stopped while a stale window or tool call was in flight. Keep its staged
        # replacement or show Restart. A stopped session cannot take another request to write its note.
        if not _restart_offered(session, record):
            return None
        return _open_card(session, launch, "coordinator_restart", at, None)
    return _open_card(session, launch, "coordinator_replace", at, reason)


def propose_replacement(*, db_uri: str, owner: str, project_id: str, session_id: str) -> str:
    with write_transaction(db_uri=db_uri) as session:
        launch = current_launch(session=session, owner=owner, project_id=project_id)
        if launch is None or launch.session_id != session_id:
            raise CoordinatorChanged
        card = _offer_for_current(session, launch, "proposed")
        if card is None or card.kind != "coordinator_replace":
            raise CoordinatorChanged
    notifier_for(db_uri=db_uri).publish_state_change()
    return card.ask_id


def _resume_page(session: Session, owner: str, project_id: str, session_id: str) -> LibraryPageRow | None:
    return session.exec(select(LibraryPageRow).where(
        LibraryPageRow.writer_session_id == session_id, LibraryPageRow.owner_user_id == owner,
        LibraryPageRow.project_id == project_id, LibraryPageRow.kind == "resume", listed(),
    )).first()


def reviewing_replacement(*, session: Session, owner: str, project_id: str, session_id: str, ask_id: str) -> bool:
    ask = session.get(AskRow, ask_id)
    if not ask or (ask.user_id, ask.project_id, ask.session_id, ask.kind, ask.state) != (
        owner, project_id, session_id, "coordinator_replace", "open",
    ) or ask.sent_at is None:
        return False
    record = session.get(FactorySessionRow, session_id)
    if (record is None or record.projection.get("state") != "stopped"
            or record.projection.get("line_code") == "stopped_no_note"):
        return False
    # A page the predecessor wrote before this Replace is not the requested hand-off.
    return session.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.user_id == owner, FactoryEventRow.project_id == project_id,
        FactoryEventRow.session_id == session_id,
        FactoryEventRow.kind == "resume_card.written", FactoryEventRow.seq > ask.opened_seq,
        FactoryEventRow.received_at >= ask.sent_at,
    ).limit(1)).first() is not None


class ReplaceNoteRefused(ValueError):
    """The note an accepted Replace would start the successor from is not the one its old coordinator wrote for
    it, or can't open a session. ``reason`` is a ``ReplaceRefusal``."""

    def __init__(self, reason: ReplaceRefusal) -> None:
        super().__init__(reason)
        self.reason: ReplaceRefusal = reason


class BoundNote(NamedTuple):
    page_id: str
    version: int
    markdown: str


def bound_note(*, session: Session, owner: str, project_id: str, session_id: str, ask_id: str,
               page_id: str, version: int) -> BoundNote:
    """The note an accepted Replace starts its successor from: the head of the stopped coordinator's resume page,
    when that head is ``page_id`` at ``version`` and the coordinator's own session wrote it after the Replace was
    sent. Nobody read it, so nothing records it as reviewed. Raises ``CoordinatorChanged`` when the Replace is no
    longer waiting on its note, and ``ReplaceNoteRefused`` when the head is another writer's or another version."""
    if not reviewing_replacement(session=session, owner=owner, project_id=project_id, session_id=session_id,
                                 ask_id=ask_id):
        raise CoordinatorChanged
    ask = session.get(AskRow, ask_id)
    page = _resume_page(session, owner, project_id, session_id)
    if page is None or (page.page_id, page.head_version) != (page_id, version):
        raise ReplaceNoteRefused("note_changed")
    head = session.get(PageVersionRow, (page.page_id, page.head_version))
    if (head is None or PageActor.model_validate(head.actor) != PageActor(kind="session", id=session_id)
            or head.created_at < ask.sent_at):
        raise ReplaceNoteRefused("note_changed")
    markdown = _markdown(body=_head_body(session=session, page=page))
    if not markdown.strip():
        raise ReplaceNoteRefused("note_invalid")
    return BoundNote(page_id=page.page_id, version=page.head_version, markdown=markdown)


def refuse_replacement(*, session: Session, ask_id: str, reason: ReplaceRefusal) -> None:
    """Close an accepted Replace whose note can't start its successor. The old coordinator stays stopped with its
    note as written, and its Restart card opens (``reconcile_stopped_coordinators``) with the reason."""
    ask = session.get(AskRow, ask_id)
    if ask is None or ask.kind != "coordinator_replace" or ask.state != "open":
        return
    ask.launch_failure_reason = reason
    withdraw_in_transaction(session=session, row=ask, reason=reason)


def finish_replacement(*, session: Session, owner: str, project_id: str, session_id: str, ask_id: str) -> None:
    ask = session.get(AskRow, ask_id)
    if not ask or (ask.user_id, ask.project_id, ask.session_id, ask.kind) != (
        owner, project_id, session_id, "coordinator_replace",
    ):
        raise CoordinatorChanged
    if ask.state == "answered" and ask.decision == "start":
        return
    if ask.state != "open" or not ask.sent_at:
        raise CoordinatorChanged
    ask.decision = "start"
    finish_in_transaction(session=session, row=ask, state="answered", source="window")


def read_card(*, session: Session, owner: str, project_id: str, session_id: str) -> LifecycleCard | None:
    scope = dict(owner=owner, project_id=project_id, session_id=session_id)
    ask = session.exec(_asks(**scope).where(AskRow.state == "open")).first()
    if ask is None:
        return None
    record = session.get(FactorySessionRow, session_id)
    row = SessionProjection.model_validate(record.projection)
    stage = "offer"
    start = ReplaceStart.model_validate(ask.replace_start) if ask.replace_start else None
    if ask.kind == "coordinator_replace" and ask.sent_at:
        stage = "writing"
        if reviewing_replacement(session=session, ask_id=ask.ask_id, **scope):
            stage = "held" if start and start.hold else "starting"
    note = None
    if stage in ("starting", "held") or ask.kind == "coordinator_restart":
        page = _resume_page(session, owner, project_id, session_id)
        if page:
            version = session.get(PageVersionRow, (page.page_id, page.head_version))
            actor = PageActor.model_validate(version.actor)
            note = ResumeNote(
                page_id=page.page_id, version=page.head_version, written_at=version.created_at,
                writer_kind=actor.kind, writer_name=row.name if actor.kind == "session" else None,
                markdown=_markdown(body=_head_body(session=session, page=page)),
                changed_since_stop=version.created_at > row.state_since,
            )
    return LifecycleCard(ask_id=ask.ask_id, session_id=session_id, kind=ask.kind, stage=stage,
                         note=note, stopped_at=row.state_since if row.state == "stopped" else None,
                         hold=start.hold if stage == "held" and start else None,
                         replace_refused=_replace_refused(session, record) if ask.kind == "coordinator_restart" else None)


def _replace_refused(session: Session, record: FactorySessionRow) -> ReplaceRefusal | None:
    """Why the Replace before this stop's Restart card started nothing, when its note refused it."""
    stopped = SessionProjection.model_validate(record.projection).state_since
    refused = session.exec(_asks(owner=record.user_id, project_id=record.project_id, session_id=record.session_id)
                           .where(AskRow.kind == "coordinator_replace", AskRow.state == "withdrawn",
                                  col(AskRow.launch_failure_reason).in_(("note_changed", "note_invalid")),
                                  col(AskRow.closed_at) >= stopped)
                           .order_by(col(AskRow.closed_at).desc()).limit(1)).first()
    return refused.launch_failure_reason if refused else None


def act(*, db_uri: str, owner: str, request: LifecycleAction) -> StopBatch:
    """Answer a lifecycle card from the window. Replace answers a Replace card, and keeps the checks the click
    accepted for the successor's start. Cancel closes either card: Keep this one on a Replace, which the running
    coordinator goes on past, and Leave it stopped on a Restart, which no later signal of the same stop opens again
    (``_restart_offered``). Accept and Retry answer a held start (``_answer_hold``)."""
    project_id = str(request.project_id)
    commands = []
    now = datetime.now(UTC)
    kinds = ("coordinator_replace", "coordinator_restart") if request.action == "cancel" else ("coordinator_replace",)
    if request.action in ("accept", "retry"):
        _answer_hold(db_uri=db_uri, owner=owner, request=request)
        return StopBatch(commands=[], pending=False)
    with write_transaction(db_uri=db_uri) as session:
        ask = session.get(AskRow, request.ask_id)
        if not ask or (ask.user_id, ask.project_id, ask.session_id) != (
            owner, project_id, request.session_id,
        ) or ask.kind not in kinds:
            raise CoordinatorChanged
        if ask.state == "answered" and ask.decision == request.action == "cancel":
            return StopBatch(commands=[], pending=False)
        launch = current_launch(session=session, owner=owner, project_id=project_id)
        if ask.state != "open" or launch is None or launch.session_id != request.session_id:
            raise CoordinatorChanged
        if request.action == "cancel":
            record = session.get(FactorySessionRow, request.session_id)
            # A Restart card answers one stop, so once its coordinator runs again Leave it stopped is refused, as
            # Restart is (``session_resume.confirm_resume``).
            stopped = record is not None and record.projection.get("state") == "stopped"
            if ask.sent_at or (ask.kind == "coordinator_restart" and not stopped):
                raise CoordinatorChanged
            ask.decision = "cancel"
            finish_in_transaction(session=session, row=ask, state="answered", source="window", at=now)
        elif ask.sent_at is None:
            record = session.get(FactorySessionRow, request.session_id)
            request_stop = StopRequest(session_id=request.session_id, how="wrap_up")
            ask.sent_at = now
            ask.replace_start = ReplaceStart(accepted=request.accepted or AcceptedChecks()).model_dump(mode="json")
            session.add(ask)
            if record.projection["state"] in ("starting", "waiting_on_trust", "waiting_on_setup"):
                # A stale Start can reach the offer before its incumbent gets a prompt.
                ask.decision = "replace_on_start"
            else:
                command, changed = claim_stop(session, record, request=request_stop, ready_only=False, at=now)
                if not changed:
                    raise CoordinatorChanged
                if command is not None:
                    commands.append(command)
    notifier_for(db_uri=db_uri).publish_state_change()
    return StopBatch(commands=commands, pending=request.action == "replace")


def _answer_hold(*, db_uri: str, owner: str, request: LifecycleAction) -> None:
    """Clear a held start, so desktop main starts the successor again from the same note. Accept answers a hold for
    checks with the checks the window showed since. Retry answers any other hold, and with no hold it does
    nothing, since the start is already due or a launch whose answer was lost still holds the reservation."""
    with write_transaction(db_uri=db_uri) as session:
        ask = session.get(AskRow, request.ask_id)
        if not ask or (ask.user_id, ask.project_id, ask.session_id, ask.kind, ask.state) != (
            owner, str(request.project_id), request.session_id, "coordinator_replace", "open",
        ) or not ask.sent_at or not ask.replace_start:
            raise CoordinatorChanged
        start = ReplaceStart.model_validate(ask.replace_start)
        if start.hold is None:
            if request.action == "accept":
                raise CoordinatorChanged
            return
        if (request.action == "accept") != (start.hold.code == "checks"):
            raise CoordinatorChanged
        accepted = request.accepted if request.action == "accept" else start.accepted
        ask.replace_start = ReplaceStart(accepted=accepted).model_dump(mode="json")
        session.add(ask)
    notifier_for(db_uri=db_uri).publish_state_change()


class ReadyReplacement(BaseModel):
    """An accepted Replace whose old coordinator stopped with the note it wrote for it, for desktop main to start
    the successor from (cowork's src/main/factory/coordinator-replacement.ts)."""

    project_id: str
    ask_id: str
    session_id: str
    harness: HostedHarness
    page_id: str
    version: int
    accepted: AcceptedChecks


class FactoryReadyReplacements(BaseModel):
    """``GET FACTORY_COORDINATOR_REPLACEMENTS_PATH``. Mirrored in cowork's src/shared/factory-contract.ts."""

    replacements: list[ReadyReplacement]


def ready_replacements(*, db_uri: str, owner: str) -> list[ReadyReplacement]:
    """The owner's accepted Replaces, in every project, whose note is written and whose start nothing holds. A note
    that another writer changed since is listed too: the start refuses it and closes the Replace with that reason."""
    ready = []
    with read_transaction(db_uri=db_uri) as session:
        asks = session.exec(select(AskRow).where(
            AskRow.user_id == owner, AskRow.kind == "coordinator_replace", AskRow.state == "open",
            col(AskRow.sent_at).is_not(None), col(AskRow.replace_start).is_not(None),
        ).order_by(col(AskRow.opened_seq))).all()
        for ask in asks:
            start = ReplaceStart.model_validate(ask.replace_start)
            if start.hold is not None or not reviewing_replacement(
                session=session, owner=owner, project_id=ask.project_id, session_id=ask.session_id, ask_id=ask.ask_id,
            ):
                continue
            page = _resume_page(session, owner, ask.project_id, ask.session_id)
            if page is None:
                continue
            ready.append(ReadyReplacement(project_id=ask.project_id, ask_id=ask.ask_id, session_id=ask.session_id,
                                          harness=ask.harness, page_id=page.page_id, version=page.head_version,
                                          accepted=start.accepted))
    return ready


class HoldRequest(BaseModel):
    """Desktop main's report that it started no successor for an accepted Replace, and why."""

    model_config = ConfigDict(extra="forbid")
    project_id: UUID
    session_id: str
    ask_id: str
    hold: ReplaceHold


def hold_replacement(*, db_uri: str, owner: str, request: HoldRequest) -> None:
    """Keep why the successor's start is held, for the row and the card to show with Retry or Replace anyway. A
    Replace that closed, or whose start is held already, keeps what it has."""
    with write_transaction(db_uri=db_uri) as session:
        ask = session.get(AskRow, request.ask_id)
        if not ask or (ask.user_id, ask.project_id, ask.session_id, ask.kind) != (
            owner, str(request.project_id), request.session_id, "coordinator_replace",
        ) or ask.state != "open" or not ask.replace_start:
            raise CoordinatorChanged
        start = ReplaceStart.model_validate(ask.replace_start)
        if start.hold is not None:
            return
        ask.replace_start = start.model_copy(update={"hold": request.hold, "held_at": datetime.now(UTC)}).model_dump(mode="json")
        session.add(ask)
    notifier_for(db_uri=db_uri).publish_state_change()


def stale_start(*, session: Session, owner: str, project_id: str) -> bool:
    launch = current_launch(session=session, owner=owner, project_id=project_id)
    if launch is None:
        return False
    _offer_for_current(session, launch, "second_start")
    return True


def observe_event(*, session: Session, event: FactoryEventRow) -> None:
    if event.session_id is None or event.work_item_id is not None:
        return
    record = session.get(FactorySessionRow, event.session_id)
    if (record is None or record.user_id != event.user_id or record.project_id != event.project_id
            or record.projection.get("flow_agent") != "coordinator" or record.projection.get("harness") != event.harness):
        return
    scope = dict(owner=event.user_id, project_id=event.project_id, session_id=event.session_id)
    ask = session.exec(_asks(**scope).where(AskRow.state == "open")).first()
    state = record.projection["state"]
    if ask:
        if ask.decision == "replace_on_start" and lifecycle_stop_capability(SessionProjection.model_validate(record.projection)):
            ask.decision = "replace"
            claim_stop(session, record, request=StopRequest(session_id=record.session_id, how="wrap_up"),
                       ready_only=False, at=event.received_at, defer_command=True)
            return
        # Stop now supersedes this wrap-up. A completed Stop without its fresh note cannot offer Start.
        stop_now = event.kind == "stop.requested" and event.data.get("how") == "now"
        # A new conversation can abandon the wrap-up, and a terminal turn can resume the reviewed incumbent.
        abandoned = (ask.kind == "coordinator_replace" and ask.sent_at is not None and ask.decision != "replace_on_start"
                     and state != "stopped" and not record.projection.get("stop_attempt"))
        # A quit cuts the wrap-up off: desktop main's quitting exit records the launcher's interrupt, and an exit
        # that beat it shows as the restore's relaunch. The restored coordinator gets the same request once it can
        # take one, as a stale Start's incumbent does, so the user's Replace still starts its successor.
        quit_cut = (event.kind == "interrupted" and event.source == "launcher"
                    or event.kind == "session.launching" and event.data.get("relaunch") == "restore")
        if abandoned and quit_cut:
            ask.decision = "replace_on_start"
            session.add(ask)
            return
        if ask.kind == "coordinator_replace" and (
            stop_now or state == "stopped" and not reviewing_replacement(session=session, ask_id=ask.ask_id, **scope)
        ):
            withdraw_in_transaction(session=session, row=ask, reason="coordinator_stopped")
        elif abandoned or state in ("done", "failed") or (
            # A coordinator at the start prompt of its confirmed Resume goes back to the stop this card offers.
            ask.kind == "coordinator_restart" and state != "stopped" and not record.projection.get("held_stop")
        ):
            withdraw_in_transaction(session=session, row=ask, reason="coordinator_state_changed")
        else:
            return
    if state in ("done", "failed"):
        return
    launch = current_launch(session=session, owner=event.user_id, project_id=event.project_id)
    if launch is None or launch.session_id != event.session_id:
        return
    if state == "stopped":
        if _restart_offered(session, record):
            _open_card(session, launch, "coordinator_restart", event.received_at, None)
    elif (event.kind == "compacted" and event.source == STREAM_SOURCES.get(event.harness, "hook")
          and event.seq > launch.seq and event.at >= launch.at):
        _open_card(session, launch, "coordinator_replace", event.received_at, "compacted")


def _due_restarts(session: Session) -> Iterator[FactoryEventRow]:
    # Exclude existing offers in SQL, including accepted replacements writing their note. Most periodic reads
    # see only an empty result. Stopped rows from older stores get a restart offer on the first reconciliation.
    open_card = select(AskRow.ask_id).where(
        AskRow.session_id == FactorySessionRow.session_id, AskRow.user_id == FactorySessionRow.user_id,
        AskRow.project_id == FactorySessionRow.project_id, AskRow.state == "open",
        col(AskRow.kind).in_(("coordinator_replace", "coordinator_restart")),
    ).exists()
    # The candidate clause repeats the partial index's own text, so each database's planner can use the index.
    candidate = STOPPED_COORDINATOR_POSTGRESQL if on_postgresql(session) else STOPPED_COORDINATOR
    candidates = session.exec(select(FactorySessionRow).where(
        ~open_card, visible_coordinator(col(FactorySessionRow.session_id)),
        candidate,
    ))
    for record in candidates:
        if not _restart_offered(session, record):
            continue
        launch = current_launch(session=session, owner=record.user_id, project_id=record.project_id)
        if launch and launch.session_id == record.session_id:
            yield launch


def reconcile_stopped_coordinators(*, db_uri: str, now: datetime | None = None) -> None:
    now = now or datetime.now(UTC)
    settle_expired_ends(db_uri=db_uri, now=now)
    with read_transaction(db_uri=db_uri) as reader:
        if next(_due_restarts(reader), None) is None:
            return
    with write_transaction(db_uri=db_uri) as session:
        for launch in list(_due_restarts(session)):
            _open_card(session, launch, "coordinator_restart", now, None)
    notifier_for(db_uri=db_uri).publish_state_change()


async def watch_coordinators(*, db_uri: str) -> None:
    while True:
        try:
            await asyncio.to_thread(reconcile_stopped_coordinators, db_uri=db_uri)
        except Exception:
            logger.exception("Could not check stopped coordinators for restart")
        await asyncio.sleep(5)
