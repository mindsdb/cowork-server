"""Where a writer's prompts sit against its turns, and which turns each turn
end ends, for the Library tray and for the turn clocks.

Claude Code 2.1.337 runs UserPromptSubmit at Enter even for a prompt it
queues under a running turn, and it gives that prompt the running turn's
``prompt_id``. Up or Ctrl+P can take a queued prompt back into the input
until the queue drains. A prompt is queued when its ``turn.started`` came
while an earlier turn of the same launch ran. It is queued too when it
carries a ``prompt_id`` that an earlier prompt or turn end of the launch
carried, since Claude Code gives a prompt submitted at an idle writer a new
one. Such a prompt that comes while no turn runs in view is an orphan. Either
Claude Code queued it while the Stop hooks of the turn that carried its id
still ran, and runs it as a drained turn once they return, or a teammate's
message started a turn of the lead's that fires no UserPromptSubmit and runs
under the previous turn's ``prompt_id``, a drained turn's included, so a
prompt queued under that turn carries its id, and its end carries it too.

The running turn's next main-agent tool step folds every queued prompt into
it, the ``tool.used`` its PostToolUse or PostToolUseFailure hook reports:
desktop main registers no PostToolBatch hook, which Claude Code waits on. A
subagent's or a teammate's step (``from_agent``) folds none. Claude Code
2.1.337 queues a message only once its UserPromptSubmit hooks end, so a
tool step while a slow hook of the user's still runs folds nothing. The
sidecar sees that only through desktop main's reports on a tray send: the
writer's screen drew Claude Code's "running UserPromptSubmit hooks" row after
Cowork's Enter (``hooks_running_at``), and that row cleared
(``hooks_done_at``). While the row shows, a step folds no prompt that holds
the send, and after it clears, only a later step does (``_folds``). A prompt
the user typed gets no such report and folds at the next step. A turn end drains whatever is still queued: Claude Code runs it
at once as one turn of its own, the drained turn, which has a new
``prompt_id`` and fires no UserPromptSubmit. Every turn end does: a Stop, a
StopFailure, and an Interrupt that the user's Esc or Ctrl+C fired, a dialog's
Esc included, since those keys stop the turn and submit the queue rather than
take it back. Only Up and Ctrl+P take it back, and those fire no hook.

Up or Ctrl+P take every queued prompt back at once, and desktop main reports
a take-back of a tray send at the key's time (a ``tray_send.changed`` event
from the window that returns the send as ``taken_back``). A prompt taken back
before the turn end never runs: it ends with the turn it was queued under,
or at the take-back when no turn runs in view, as for an orphan. An end
whose ``prompt_id`` no prompt carried that comes next ends the orphan's turn
there instead: the key came after Claude Code drained the orphan, as the
user's Esc on its drained turn does. A key after the turn end changes no turn
here, even one the tray still counts as a take-back within
``TRAY_DRAIN_MARGIN_SECONDS`` of the end: Claude Code
drains its queue about 25 ms after its Stop hooks return, and before an
Interrupt's or a StopFailure's hook lands, so by then the drained turn runs.
A take-back the user makes on a prompt of their own reaches no report, and
its prompt counts as queued.

A turn end of the writer's own hooks (a ``turn.ended``, or a StopFailure's
``failed`` or ``limit.reached``, which names no turn) ends every running
turn, the drained turn and the prompts folded into the running turn
included, and drains the prompts still queued into a new drained turn. A
queued prompt whose own ``prompt_id`` the end carries ran on its own, since
no running turn gave it that id, so the end ends it too. Two ends are older
than the running turns, and each ends only the turns up to the one it names,
draining nothing: one whose ``prompt_id`` only ended turns carry, and one
whose ``prompt_id`` no prompt carried while no drained turn runs and no
prompt is queued. An end whose ``prompt_id`` no prompt or end carried while
a prompt is queued ends the drained turn that ran the queue, though no end
in view drained it: the Stop hooks before an orphan returned, or the user's
Ctrl+X Ctrl+S ran the queue at once. Claude Code 2.1.337 backgrounds the
running tool then, fires that tool's PostToolUse with
``backgroundedToDeliverMessage`` under the running turn's ``prompt_id``, and
runs the queue under a new ``prompt_id``.
So does any end of a launch with a pending orphan, but one that carries the
orphan's own ``prompt_id``, the end of the lead turn it queued under, which
drains it as any queued prompt. A prompt with a new ``prompt_id`` queued
while an orphan waits shares the id of the orphan's drained turn. The adapter
names a drained turn's end after the newest prompt it drained, and it marks
an end historical when a drained turn runs on after it, a StopFailure's
included, so the writer reads working until the drained turn's own end
(``claude_hook_adapter``).

One drain fires a UserPromptSubmit after all: when the user's Esc drains a
queued prompt whose own UserPromptSubmit hook of the user's still runs,
Claude Code 2.1.337 fires that prompt's hooks again at the drain, under the
drained turn's new ``prompt_id``, 17 to 43 ms after the Interrupt's hook in
the live recordings. A prompt with a new id that holds the text of a prompt
the running drained turn ran, and whose hook's relay started within
``REFIRE_WINDOW`` of the relay start of the user's own stop that drained it,
is that drained turn's own (``_refires``):
it runs beside the drained turn rather than queued under it, so the drained
turn's Stop, which carries its id, ends them both. The user's own identical
prompt queued under a drained turn carries the same id and text, so only the
drain's kind and time tell them apart: a Stop's drain never refires, and a
re-entry needs the user's Up and Enter after the drain, which no person
presses within the window. A script's Up and Enter 46 and 160 ms after the
Interrupt took the queued prompt back before it drained and submitted it
again at once, so one turn ran, which the refire reading ends right.

The user's own Esc or Ctrl+C on a running turn (``user_stop``) before the
turn shows anything puts the turn's prompt back in Claude Code's input, when
nothing waits in its queue (``LaunchTurns.restores``). The sidecar sees no
streamed text, so it counts every such stop before a main-agent tool step.

A ``stopped`` event, which Cowork's Stop records, ends the running turns up
to the one it names and drains the queued prompts up to it, and never ends a
drained turn, which ends only at a hook's turn end. A ``stopped`` event that
names no turn ends none. The user's Interrupt that lands after it under the
prompt id of a turn it ended confirms that stop as the user's own
(``confirmed_at``): desktop main may store ``stopped`` before Claude Code's
Interrupt hook for the same Esc lands.

A phantom end (``tray_phantoms``) ends every running turn and drains the
queued prompts at it, when only drained turns, orphans and queued prompts
run then; it ends none while a turn of a prompt hook runs. It ends only the
turns stored before it: a prompt whose hook reached the sidecar before the
phantom's time but was stored after it ran at once at the idle writer the
screen showed, unless it is an orphan.

A restored end (``tray_phantoms``) ends only the turn it names, as the
user's own stop: at the user's take-back key, desktop main saw nothing of
that turn on the screen, or saw Cowork's message back in the input box, so
the key put the turn's prompt back in Claude Code's input and Claude Code
runs nothing. A restored end of a prompt still queued takes it out of the
queue, as when the user's UserPromptSubmit hook blocks a prompt queued
under a running turn: it never drains, and it ends with the turn it was
queued under, or at the restored end when no turn runs in view, as a
take-back's prompt does. That end is ``historical`` while the turn it
queued under runs on. A restored end that leaves no turn in view lets each
queued prompt with an id of its own that came before it run
(``_ran_at_once``): the user's hook blocked the prompt that turn ran, so
Claude Code ran the next prompt it had queued while that hook ran at once,
with a new id. The restored end is then ``historical``, since that prompt's
turn runs on.

The replay of a launch's stored events is kept per launch (``_REPLAYS``), so
a hook replays only the events stored since. Only a committed transaction's
replay is kept, since SQLite reuses a rolled-back event's ``seq``. A start
or end placed before a stored event, or a step stored late before the
replay's newest event, replays the launch again, and that full replay reads
the launch's main-agent steps once.

Only the writer's own hooks and Cowork's Stop place a turn. The agent list's
``turn.started`` and ``turn.ended`` events never do, but for one case: when
the agent list ended every running turn of the writer's hooks with nothing
queued under them, a prompt with a ``prompt_id`` no prompt or end carried
came at an idle writer, since Claude Code gives a prompt it queues the
running turn's id. Those turns end at the list's end, and the prompt runs
at once. A late Stop of such a turn ends nothing here, and it stores no end
of its own (``claude_hook_adapter``) unless a send that turn read takes its
reply (``list_closed``), which keeps it historical.

Every place compares by the events' own times, then by their order in the
stream, so a hook that lands late still sits where it happened. A Stop's
time is when the sidecar answers the hook, since Claude Code drains its
queue only after its Stop hooks return, so a prompt whose hook came while
the sidecar handled it sits before it. Every other hook's time is its
receipt (``claude_hook_adapter``).
"""

from bisect import bisect_left
from collections import OrderedDict
from copy import copy
from dataclasses import dataclass
from datetime import datetime, timedelta
from threading import Lock
from typing import Literal, NamedTuple

from sqlalchemy import and_, event, or_
from sqlalchemy.orm import SessionTransaction
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import Session, col, select
from sqlmodel.sql.expression import Select

from cowork.factory.contract import TRAY_RECENT_PROMPTS
from cowork.factory.dialect import bound_db_uri
from cowork.factory.models import AskRow, FactoryEventRow, LibraryTraySendRow
from cowork.factory.tray_contracts import TRAY_OPEN_STATES, TrayPrompt
from cowork.factory.tray_message import prompt_digest
from cowork.factory.write_path import organization_of

#: The stream order of an event not stored yet, which follows every stored
#: event: SQLite's largest row id.
UNSTORED_SEQ = 2**63 - 1

#: The ``turn.started`` and ``turn.ended`` events that place a turn: the
#: writer's own hooks'.
_HOOK_TURN_KINDS = ("turn.started", "turn.ended")
#: A StopFailure's events, which name no turn.
_FAILURE_KINDS = ("failed", "limit.reached")
#: The main agent's steps that fold a queued prompt.
_STEP_KIND = "tool.used"
#: How many launches' replays the process keeps (``_REPLAYS``).
_REPLAYS_KEPT = 64
#: How soon after the user's own stop that drained a queued prompt Claude
#: Code's second UserPromptSubmit for that prompt comes, between the two
#: hooks' relay starts (``_refires``).
REFIRE_WINDOW = timedelta(milliseconds=500)


class Place(NamedTuple):
    """Where one of the writer's events sits: by its own time, then by its
    order in the stream. Places compare in that order."""

    at: datetime
    seq: int


class PromptQueue(NamedTuple):
    """Whether Claude Code queued a prompt, and when its queue drained."""

    queued: bool
    #: The time of the turn end that drained the prompt into a drained turn,
    #: or that ended it when a tool step folded it or it ran on its own; None
    #: for a prompt that is not queued, and while no such end has come.
    drained_at: datetime | None
    #: The time of the turn end that ended the prompt's turn: the drained
    #: turn's own end for a drained prompt. None while the turn runs.
    ended_at: datetime | None = None


class PendingPrompt(NamedTuple):
    """A prompt's ``turn.started`` the stream is about to store."""

    place: Place
    turn_index: int
    prompt_id: str | None
    #: ``stored_prompt_digest`` of the prompt as the stream stores it.
    digest: str | None = None
    #: ``TurnStartedData.hook_started_at`` as the stream stores it, which
    #: places a refired prompt as its stored row does (``_refires``).
    started_at: datetime | None = None


class PendingEnd(NamedTuple):
    """A Stop's or an Interrupt's ``turn.ended`` the stream is about to
    store. ``turn_index`` is None while the adapter is still naming it."""

    place: Place
    turn_index: int | None
    prompt_id: str | None
    #: ``TurnEndedData.user_stop``.
    user_stop: bool = False


def launch_events(*, launch: FactoryEventRow) -> tuple[ColumnElement[bool], ...]:
    """The writer's own events in ``launch`` and after it."""
    return (
        FactoryEventRow.session_id == launch.session_id, FactoryEventRow.user_id == launch.user_id,
        FactoryEventRow.project_id == launch.project_id, FactoryEventRow.seq > launch.seq,
    )


def placed_after(*, place: Place) -> ColumnElement[bool]:
    """The events after ``place``: by their own time, then by their order in
    the stream. The bound on the time alone lets SQLite read the range from
    ``ix_factory_events_measurement_time``."""
    return and_(col(FactoryEventRow.at) >= place.at, or_(
        col(FactoryEventRow.at) > place.at, col(FactoryEventRow.seq) > place.seq,
    ))


def placed_before(*, place: Place) -> ColumnElement[bool]:
    """The events before ``place``: by their own time, then by their order in
    the stream, read by time as ``placed_after`` reads them."""
    return and_(col(FactoryEventRow.at) <= place.at, or_(
        col(FactoryEventRow.at) < place.at, col(FactoryEventRow.seq) < place.seq,
    ))


class _Start(NamedTuple):
    place: Place
    turn_index: int
    prompt_id: str | None
    #: A pending prompt's ``stored_prompt_digest``; a stored one's is read
    #: from its row when needed (``_refires``).
    digest: str | None = None
    #: ``TurnStartedData.hook_started_at``.
    started_at: datetime | None = None


class _End(NamedTuple):
    place: Place
    kind: Literal["hook", "stopped", "phantom", "restored"]
    #: None for a StopFailure, which names no turn.
    turn_index: int | None
    prompt_id: str | None
    #: The user's own Esc or Ctrl+C stopped the running turn (``user_stop``).
    user_stop: bool
    #: An Interrupt's ``TurnEndedData.hook_started_at``.
    started_at: datetime | None = None


class _MailPrompt(NamedTuple):
    place: Place
    turn_index: int
    prompt_id: str


class _TakeBack(NamedTuple):
    """Desktop main's report that the user's Up or Ctrl+P took the queue back."""

    place: Place


class _ListEnd(NamedTuple):
    """The agent list's ``turn.ended`` of a turn of the writer's hooks."""

    place: Place
    turn_index: int


class _HookGate(NamedTuple):
    """Desktop main's reports of the hooks row for a queued prompt that
    holds a tray send: its latest draw, and its latest clear, or None."""

    running_at: datetime
    done_at: datetime | None


@dataclass
class _Turn:
    index: int
    start: Place
    prompt_id: str | None
    #: Another turn ran when the turn's prompt came.
    queued: bool
    #: The prompt took the id of the turn it queued under: a running turn
    #: carries its id, or a drained turn ran, whose id no prompt carried.
    shared: bool
    #: Queued, and no turn end has drained or ended it yet.
    pending: bool
    #: The turn end the prompt left the queue at, still running.
    drained: Place | None = None
    #: Claude Code runs it in a drained turn, with a prompt id no prompt
    #: carried. A queued prompt with an id of its own ran on its own: the
    #: turn it came under had ended, and that end's hook landed late.
    drained_turn: bool = False
    #: The end that drained it was the user's own Esc or Ctrl+C, which can
    #: fire its UserPromptSubmit again (``_refires``).
    drained_by_user_stop: bool = False
    #: When that end's relay started, or its time when the relay sent no
    #: start (``_refires``).
    drain_began: datetime | None = None
    #: Queued by its prompt id alone while no turn of the writer's ran in
    #: view: Claude Code queued it while the Stop hooks of the turn that
    #: carried its id still ran, and drains it once they return, or under a
    #: lead turn a teammate's message started, whose end carries that id.
    orphan: bool = False
    #: The turn end that ended the turn.
    stop: Place | None = None
    #: That end was the user's own Esc or Ctrl+C on a running turn.
    user_stop: bool = False
    #: A take-back closed it before it ran, so no turn end ended it.
    taken_back: bool = False
    #: Cowork's Stop ended it (a ``stopped`` event).
    cowork_stop: bool = False
    #: The user's Interrupt that came after Cowork's Stop ended the turn and
    #: confirmed that stop as the user's own (``user_stop``).
    confirmed: Place | None = None
    #: The end that ended it was another turn's: one whose prompt id the
    #: turn didn't carry, which drained no queue, so its reply isn't the
    #: turn's (``replied_at``).
    foreign_end: bool = False
    #: A prompt with a new id ended it at the agent list's end of it
    #: (``_start``), so its own Stop, which comes later, ends nothing.
    list_closed: bool = False


class PhantomTurn(NamedTuple):
    """A drained turn or an orphan that runs with no hook of its own since it opened."""

    #: The turn the phantom end names: the newest prompt the drained turn ran.
    turn_index: int
    #: The turn end that drained its queue; None for an orphan, whose queue
    #: drained with no end in view.
    drained_by: Place | None


@dataclass
class _Replay:
    """A launch's turns after its stored events up to ``seq`` (``_REPLAYS``).
    Its turns are shared with every ``LaunchTurns`` that loads it, which
    copies a turn before it changes it."""

    turns: dict[int, _Turn]
    running: dict[int, _Turn]
    ids: set[str]
    #: The newest stored event the replay applied, by place; None before the first.
    last: Place | None
    #: The stream order of the newest stored event the replay applied, or
    #: the launch's before the first.
    seq: int
    #: Where the agent list ended each running turn of the writer's hooks
    #: that nothing was queued under (``_ListEnd``).
    list_ends: dict[int, Place]


class _Row(NamedTuple):
    kind: str
    source: str
    at: datetime
    seq: int
    prompt_id: str | None
    turn_index: int | None
    user_stop: bool | None
    phantom: bool | None
    restored: bool | None
    #: ``hook_started_at`` as stored, an ISO 8601 time.
    hook_started_at: str | None

    def started_at(self) -> datetime | None:
        return None if self.hook_started_at is None else datetime.fromisoformat(self.hook_started_at)


def _items(*, rows: list[_Row]) -> list[_Start | _End | _TakeBack | _ListEnd | _MailPrompt]:
    items: list[_Start | _End | _TakeBack | _ListEnd | _MailPrompt] = []
    for row in rows:
        place = Place(at=row.at, seq=row.seq)
        if row.kind == "tray_send.changed":
            items.append(_TakeBack(place=place))
        elif row.kind == "turn.ended" and row.source == "agent_view":
            if row.turn_index is not None:
                items.append(_ListEnd(place=place, turn_index=row.turn_index))
        elif row.kind == "mail.wake_observed":
            if row.turn_index is not None and row.prompt_id is not None:
                items.append(_MailPrompt(place=place, turn_index=row.turn_index, prompt_id=row.prompt_id))
        elif row.kind == "turn.started":
            assert row.turn_index is not None
            items.append(_Start(
                place=place, turn_index=row.turn_index, prompt_id=row.prompt_id, started_at=row.started_at(),
            ))
        elif row.kind == "turn.ended" and row.source == "sidecar":
            kind = "restored" if row.restored is True else "phantom"
            items.append(_End(place=place, kind=kind, turn_index=row.turn_index, prompt_id=None, user_stop=False))
        elif row.kind != "stopped":
            items.append(_End(
                place=place, kind="hook", turn_index=row.turn_index, prompt_id=row.prompt_id, user_stop=row.user_stop is True,
                started_at=row.started_at(),
            ))
        elif row.turn_index is not None:
            # A stop that names no turn found none running, so it ends none.
            items.append(_End(place=place, kind="stopped", turn_index=row.turn_index, prompt_id=None, user_stop=False))
    return items


class _LaunchKey(NamedTuple):
    db_uri: str
    #: Each organization on PostgreSQL counts its events from 1, so two of them have a launch with one ``seq``.
    organization: str | None
    seq: int


#: Each launch's replay of its stored events, by store and launch, so a
#: hook replays only the events stored since the last one: a writer's
#: launch can hold hundreds of turns, and the hooks wait on the writer lock.
#: It keeps only replays of committed events (``_keep_replay``).
_REPLAYS: OrderedDict[_LaunchKey, _Replay] = OrderedDict()
_REPLAYS_LOCK = Lock()
#: The ``Session.info`` key of the replays a session's open transaction
#: built, which ``_REPLAYS`` takes when that transaction commits.
_PENDING_REPLAYS = "tray_turns.pending_replays"


def _kept_replay(*, session: Session, key: _LaunchKey) -> _Replay | None:
    """The newest replay of the launch ``key`` names that ``session`` may
    start from: its own transaction's, or else a committed one."""
    pending: dict[_LaunchKey, _Replay] | None = session.info.get(_PENDING_REPLAYS)
    if pending is not None and key in pending:
        return pending[key]
    with _REPLAYS_LOCK:
        return _REPLAYS.get(key)


def _keep_replay(*, session: Session, key: _LaunchKey, replay: _Replay) -> None:
    """Keep ``replay`` for the rest of the session's transaction, and for
    every later one once that transaction commits. A replay may hold events
    its own transaction stored, and a rollback must take them with it:
    SQLite gives a rolled-back event's ``seq`` to the next event stored, so
    a replay that outlived the rollback would skip that event."""
    pending = session.info.get(_PENDING_REPLAYS)
    if pending is None:
        pending = session.info[_PENDING_REPLAYS] = {}
        event.listen(session, "after_commit", _publish_replays)
        event.listen(session, "after_soft_rollback", _drop_replays)
    pending[key] = replay


def _publish_replays(session: Session) -> None:
    pending: dict[_LaunchKey, _Replay] = session.info[_PENDING_REPLAYS]
    with _REPLAYS_LOCK:
        for key, replay in pending.items():
            _REPLAYS[key] = replay
            _REPLAYS.move_to_end(key)
        while len(_REPLAYS) > _REPLAYS_KEPT:
            _REPLAYS.popitem(last=False)
    pending.clear()


def _drop_replays(session: Session, previous_transaction: SessionTransaction) -> None:
    # Any rollback drops them, a savepoint's included: the next replay reads its events again.
    session.info[_PENDING_REPLAYS].clear()


class LaunchTurns:
    """The turn starts and turn ends of one launch, read once, with at most
    one start or end the stream is about to store, which place each of its
    prompts and name the turns each end ends."""

    def __init__(
        self, *, session: Session, launch: FactoryEventRow, prompt: PendingPrompt | None = None,
        end: PendingEnd | None = None,
    ) -> None:
        self._session = session
        self._launch = launch
        # A full replay reads the launch's main steps once, for ``_last_step``.
        self._steps: list[Place] | None = None
        pending: list[_Start | _End | _TakeBack | _ListEnd | _MailPrompt] = []
        if prompt is not None:
            pending.append(_Start(
                place=prompt.place, turn_index=prompt.turn_index, prompt_id=prompt.prompt_id, digest=prompt.digest,
                started_at=prompt.started_at,
            ))
        if end is not None:
            pending.append(_End(
                place=end.place, kind="hook", turn_index=end.turn_index, prompt_id=end.prompt_id, user_stop=end.user_stop,
            ))
        key = _LaunchKey(db_uri=bound_db_uri(session), organization=organization_of(session=session), seq=launch.seq)
        cached = _kept_replay(session=session, key=key)
        rows = self._rows_since(replay=cached) if cached is not None else None
        stored = [] if rows is None or cached is None or cached.last is None else [cached.last]
        stored.extend(Place(at=row.at, seq=row.seq) for row in rows or [])
        late = bool(stored) and any(item.place < max(stored) for item in pending)
        if cached is None or rows is None or late:
            self._load(replay=_Replay(
                turns={}, running={}, ids=set(), last=None, seq=launch.seq, list_ends={},
            ))
            self._steps = [Place(at=at, seq=seq) for at, seq in self._session.exec(self._main_steps().order_by(
                col(FactoryEventRow.at), col(FactoryEventRow.seq),
            )).all()]
            rows = self._rows_since(replay=None)
            assert rows is not None
            if any(item.place < Place(at=row.at, seq=row.seq) for item in pending for row in rows):
                # A start or end placed before stored events replays with them.
                self._apply(items=[*_items(rows=rows), *pending])
                return
        else:
            self._load(replay=cached)
        self._apply(items=_items(rows=rows))
        _keep_replay(session=session, key=key, replay=self._snapshot())
        self._apply(items=pending)

    def _load(self, *, replay: _Replay) -> None:
        """Start from ``replay``, with copies of its running turns."""
        self._turns = dict(replay.turns)
        self._running = {index: copy(turn) for index, turn in replay.running.items()}
        self._turns.update(self._running)
        self._owned = set(self._running)
        self._ids = set(replay.ids)
        self._last = replay.last
        self._seq = replay.seq
        self._list_ends = dict(replay.list_ends)

    def _snapshot(self) -> _Replay:
        """The replay so far, for ``_REPLAYS``, with copies of the running
        turns, which later starts and ends here change."""
        running = {index: copy(turn) for index, turn in self._running.items()}
        self._owned = set(self._running)
        return _Replay(
            turns={**self._turns, **running}, running=running, ids=set(self._ids), last=self._last, seq=self._seq,
            list_ends=dict(self._list_ends),
        )

    def _writable(self, *, turn: _Turn) -> _Turn:
        """``turn``, copied first when a stored replay shares it."""
        if turn.index in self._owned:
            return turn
        turn = copy(turn)
        self._turns[turn.index] = turn
        self._owned.add(turn.index)
        return turn

    def _apply(self, *, items: list[_Start | _End | _TakeBack | _ListEnd | _MailPrompt]) -> None:
        for item in sorted(items, key=lambda item: item.place):
            if isinstance(item, _Start):
                self._start(item)
            elif isinstance(item, _MailPrompt):
                turn = self._running.get(item.turn_index)
                if turn is not None and turn.prompt_id is None:
                    turn.prompt_id = item.prompt_id
                    self._ids.add(item.prompt_id)
            elif isinstance(item, _TakeBack):
                self._take_back(place=item.place)
            elif isinstance(item, _ListEnd):
                self._list_end(item)
            else:
                self._end(item)
            if item.place.seq != UNSTORED_SEQ:
                self._last = item.place
                self._seq = max(self._seq, item.place.seq)

    def _rows_since(self, *, replay: _Replay | None) -> list[_Row] | None:
        """The launch's turn starts, turn ends and take-backs stored after
        ``replay``, or all of them; None when ``replay`` no longer holds:
        an event stored since sits before its newest, or a step stored
        since sits before it and would fold a prompt differently."""
        data = col(FactoryEventRow.data)
        query = select(
            FactoryEventRow.kind, FactoryEventRow.source, FactoryEventRow.at, FactoryEventRow.seq,
            FactoryEventRow.prompt_id, col(FactoryEventRow.turn_index), data["user_stop"].as_boolean(),
            data["phantom"].as_boolean(), data["restored"].as_boolean(), data["hook_started_at"].as_string(),
        ).where(
            *launch_events(launch=self._launch), or_(
                and_(col(FactoryEventRow.kind).in_((*_HOOK_TURN_KINDS, *_FAILURE_KINDS, "mail.wake_observed")), FactoryEventRow.source == "hook"),
                and_(FactoryEventRow.kind == "turn.started", FactoryEventRow.source == "sidecar",
                     data["opened_by"].as_string() == "mail"),
                and_(FactoryEventRow.kind == "turn.ended", FactoryEventRow.source == "sidecar", or_(
                    data["phantom"].as_boolean().is_(True), data["restored"].as_boolean().is_(True),
                )),
                FactoryEventRow.kind == "stopped",
                and_(FactoryEventRow.kind == "turn.ended", FactoryEventRow.source == "agent_view"),
                and_(
                    FactoryEventRow.kind == "tray_send.changed", FactoryEventRow.source == "window",
                    data["state"].as_string() == "returned", data["reason"].as_string() == "taken_back",
                ),
            ),
        )
        if replay is None:
            return [_Row(*row) for row in self._session.exec(query).all()]
        if replay.last is not None:
            kept = self._session.exec(select(FactoryEventRow.at).where(FactoryEventRow.seq == replay.last.seq)).first()
            moved = self._session.exec(select(FactoryEventRow.seq).where(
                *launch_events(launch=self._launch), FactoryEventRow.seq > replay.seq,
                FactoryEventRow.kind == _STEP_KIND, FactoryEventRow.source == "hook",
                placed_before(place=replay.last),
            ).limit(1)).first()
            if kept != replay.last.at or moved is not None:
                return None
        rows = [_Row(*row) for row in self._session.exec(query.where(FactoryEventRow.seq > replay.seq)).all()]
        if replay.last is not None and any(Place(at=row.at, seq=row.seq) < replay.last for row in rows):
            return None
        return rows

    def _start(self, start: _Start) -> None:
        if start.turn_index in self._turns:
            return
        # A prompt at an idle writer gets a new prompt id, so one that carries
        # an earlier turn's id came while a turn no hook reported ran.
        reused = start.prompt_id is not None and start.prompt_id in self._ids
        if start.prompt_id is not None and not reused and self._running and all(
            not turn.pending and turn.index in self._list_ends for turn in self._running.values()
        ):
            # The agent list saw every running turn end, and a prompt Claude
            # Code queued would carry the running turn's id, so this one came
            # at an idle writer: those turns' late ends, which nothing queued
            # under them kept, never come (``claude_hook_adapter``).
            for turn in list(self._running.values()):
                self._close(turn=turn, place=self._list_ends[turn.index])
                turn.list_closed = True
        running = self._running.values()
        # A pending orphan drains into a turn no prompt hook names, so a prompt
        # with a new id queued under that turn carries its id.
        unseen = any(turn.drained_turn or (turn.orphan and turn.pending) for turn in running)
        refired = unseen and start.prompt_id is not None and not reused and self._refires(start=start)
        queued = (bool(self._running) or reused) and not refired
        shared = queued and (start.prompt_id is None or reused or unseen)
        orphan = reused and not any(not turn.pending for turn in running)
        turn = _Turn(
            index=start.turn_index, start=start.place, prompt_id=start.prompt_id, queued=queued, shared=shared,
            pending=queued, orphan=orphan,
        )
        self._turns[turn.index] = self._running[turn.index] = turn
        self._owned.add(turn.index)
        if start.prompt_id is not None:
            self._ids.add(start.prompt_id)

    def _refires(self, *, start: _Start) -> bool:
        """Whether ``start``, whose prompt id no prompt carried, holds the
        text of a prompt the running drained turn ran, and came within
        ``REFIRE_WINDOW`` of the user's own stop that drained it: Claude Code
        fired that prompt's UserPromptSubmit again at the drain, under the
        drained turn's id, since the user's Esc drained it while the user's
        own hook for it still ran. Read only while a drained turn runs. The
        window runs between the two hooks' relay starts, since Claude Code
        fires both at the drain and a relay can deliver either late, and
        from a hook's receipt when its relay sent no start."""
        began = start.started_at or start.place.at
        drained = [
            turn.start.seq for turn in self._running.values()
            if turn.drained_turn and turn.drain_began is not None and turn.drained_by_user_stop
            and began - turn.drain_began <= REFIRE_WINDOW
        ]
        if not drained:
            return False
        stored = [start.place.seq] if start.digest is None else []
        rows = dict(self._session.exec(select(FactoryEventRow.seq, FactoryEventRow.data).where(
            col(FactoryEventRow.seq).in_([*drained, *stored]),
        )).all())
        digest = start.digest if start.digest is not None else stored_prompt_digest(data=rows.get(start.place.seq))
        return digest is not None and digest in {stored_prompt_digest(data=rows.get(seq)) for seq in drained}

    def _list_end(self, end: _ListEnd) -> None:
        """Note where the agent list ended a running turn of the writer's
        hooks with nothing queued under it. The turn runs on for the tray
        until a hook's end, or until a prompt with a new id shows it ended."""
        turn = self._running.get(end.turn_index)
        if turn is not None and not turn.pending and not any(other.pending for other in self._running.values()):
            self._list_ends[end.turn_index] = end.place

    def _take_back(self, *, place: Place) -> None:
        running = list(self._running.values())
        in_view = any(not turn.pending for turn in running)
        for turn in running:
            if not turn.pending:
                continue
            if in_view:
                # It ends with the turn it was queued under.
                turn.pending = False
            else:
                # No turn it could end with runs in view: its prompt never runs.
                self._close(turn=turn, place=place)
                turn.taken_back = True

    def _close(self, *, turn: _Turn, place: Place, user_stop: bool = False) -> None:
        turn.pending = False
        turn.stop = place
        turn.user_stop = user_stop
        del self._running[turn.index]

    def _drain(self, *, turn: _Turn, end: _End) -> None:
        turn.pending = False
        turn.drained = end.place
        turn.drained_turn = turn.shared
        # Cowork's Stop presses the same Esc as the user's own stop.
        turn.drained_by_user_stop = end.user_stop or end.kind == "stopped"
        turn.drain_began = end.started_at or end.place.at

    def _end(self, end: _End) -> None:
        self._end_turns(end)
        if end.prompt_id is not None:
            # A turn ran under this id, a drained turn's included, so a later
            # prompt that carries it came under a turn no hook reported.
            self._ids.add(end.prompt_id)

    def _end_turns(self, end: _End) -> None:
        running = list(self._running.values())
        if end.kind == "stopped":
            last_step = self._last_step(turns=running, end=end)
            gates = self._hook_gates(turns=running)
            for turn in running:
                if end.turn_index is None or turn.index > end.turn_index:
                    continue
                if turn.pending and not _folds(turn=turn, last_step=last_step, end=end, gate=gates.get(turn.index)):
                    self._drain(turn=turn, end=end)
                elif not turn.drained_turn:
                    # A drained turn ends only at a hook's turn end.
                    self._close(turn=turn, place=end.place)
                    turn.cowork_stop = True
            return
        if end.kind == "phantom":
            self._end_phantom(end=end, running=running)
            return
        if end.kind == "restored":
            turn = self._running.get(end.turn_index) if end.turn_index is not None else None
            if turn is not None and turn.queued and any(
                other is not turn and not other.pending for other in running
            ):
                # A queued prompt the box holds again never drains: it ends
                # with the turn it was queued under, as a take-back's does.
                turn.pending = False
            elif turn is not None:
                self._close(turn=turn, place=end.place, user_stop=True)
                for other in self._ran_at_once(before=end.place):
                    other.queued = other.pending = False
            return
        if end.user_stop:
            self._confirm_stop(end=end)
        carried = any(turn.prompt_id == end.prompt_id for turn in running)
        draining = any(turn.drained_turn for turn in running)
        pending = any(turn.pending for turn in running)
        # An id no prompt or turn end carried is a drained turn's.
        new = end.prompt_id is not None and not carried and end.prompt_id not in self._ids
        if end.prompt_id is not None and not carried and not (new and (draining or pending)):
            if new and not running:
                self._end_taken_back(end=end)
                return
            # An end older than the running turns: a delayed Stop of an ended
            # turn, or one whose prompt hook never came. The running turns it
            # ends had ended before it, with no end of their own in view.
            for turn in running:
                if not turn.pending and end.turn_index is not None and turn.index <= end.turn_index:
                    self._close(turn=turn, place=end.place, user_stop=end.user_stop)
                    turn.foreign_end = True
            return
        last_step = self._last_step(turns=running, end=end)
        gates = self._hook_gates(turns=running)
        for turn in running:
            own = not turn.shared and turn.prompt_id is not None and turn.prompt_id == end.prompt_id
            if turn.pending and not own and (new or (turn.orphan and turn.prompt_id != end.prompt_id)):
                # Its queue drained with no end in view: the Stop hooks of the
                # turn it queued under returned, or the user's Ctrl+X Ctrl+S
                # ran it at once under a new id. This end, which no prompt
                # hook names, ends the drained turn that ran it.
                self._drain(turn=turn, end=end)
                self._close(turn=turn, place=end.place, user_stop=end.user_stop)
            elif turn.pending and not own and not _folds(
                turn=turn, last_step=last_step, end=end, gate=gates.get(turn.index),
            ):
                self._drain(turn=turn, end=end)
            else:
                self._close(turn=turn, place=end.place, user_stop=end.user_stop)

    def _end_phantom(self, *, end: _End, running: list[_Turn]) -> None:
        """End at the phantom end ``end`` the turns stored before it. A turn
        whose prompt was stored after it, though placed before it, came while
        the sidecar stored that end: when nothing the end saw still runs, its
        prompt ran at once at the idle writer the screen showed, unless it
        is an orphan, which waits for the Stop hooks of the turn that
        carried its id."""
        seen = [turn for turn in running if turn.start.seq < end.place.seq]
        if any(not turn.pending and not _unconfirmed(turn=turn) for turn in seen):
            # A turn of a prompt hook runs, so the screen's idle was wrong.
            return
        for turn in seen:
            if turn.pending:
                self._drain(turn=turn, end=end)
            self._close(turn=turn, place=end.place)
        stored_before = {turn.index for turn in seen}
        for turn in running:
            if turn.index not in stored_before and not turn.orphan:
                turn.queued = turn.shared = turn.pending = False

    def _end_taken_back(self, *, end: _End) -> None:
        """End at ``end`` the newest turns, when a take-back closed them as
        never run: the key came after Claude Code drained their queue, as the
        user's Esc on the drained turn does, so this end, whose prompt ID no
        prompt carried, is that drained turn's."""
        newest = max(self._turns.values(), key=lambda turn: turn.start, default=None)
        if newest is None or not newest.taken_back:
            return
        taken = newest.stop
        for turn in list(self._turns.values()):
            if turn.taken_back and turn.stop == taken:
                turn = self._writable(turn=turn)
                turn.stop = end.place
                turn.user_stop = end.user_stop

    def _confirm_stop(self, *, end: _End) -> None:
        """Take the user's Interrupt that lands after Cowork's Stop ended its
        turn as that stop's own: the turns that stop ended under the
        Interrupt's ``prompt_id`` stopped by the user's key (``restores``).
        Desktop main may store Cowork's ``stopped`` before Claude Code's
        Interrupt hook for the same Esc lands."""
        if any(turn.prompt_id == end.prompt_id for turn in self._running.values()):
            return
        for turn in list(self._turns.values()):
            if turn.cowork_stop and turn.confirmed is None and turn.prompt_id == end.prompt_id:
                turn = self._writable(turn=turn)
                turn.user_stop = True
                turn.confirmed = end.place

    def _ran_at_once(self, *, before: Place) -> list[_Turn]:
        """The queued prompts with ids of their own that came before a
        restored end at ``before``, when that end left no turn running in
        view: the user's hook blocked the prompt of the turn they queued
        under, so Claude Code ran the next prompt in its queue at once, with
        a new id, as it gives a prompt it queues the running turn's id."""
        running = list(self._running.values())
        if any(not turn.pending for turn in running):
            return []
        return [turn for turn in running if _own_id_before(turn=turn, before=before)]

    def runs_beside(self, *, turn_index: int, place: Place) -> bool:
        """Whether a turn other than ``turn_index`` runs in view after a
        restored end of ``turn_index`` at ``place``: one that runs in view
        now, or a queued prompt that end lets run (``_ran_at_once``)."""
        others = [turn for turn in self._running.values() if turn.index != turn_index]
        return any(not turn.pending or _own_id_before(turn=turn, before=place) for turn in others)

    def _hook_gates(self, *, turns: list[_Turn]) -> dict[int, _HookGate]:
        """The hooks row desktop main reported for each queued prompt of
        ``turns`` that holds an open tray send Cowork typed
        (``hooks_running_at`` and ``hooks_done_at``), by the prompt's turn.
        A closed send's prompt is the user's own submit, which desktop main
        reports no hooks row for."""
        pending = [turn.index for turn in turns if turn.pending]
        if not pending:
            return {}
        rows = self._session.exec(select(
            LibraryTraySendRow.reading_turn_index, LibraryTraySendRow.hooks_running_at, LibraryTraySendRow.hooks_done_at,
        ).where(
            LibraryTraySendRow.session_id == self._launch.session_id,
            LibraryTraySendRow.owner_user_id == self._launch.user_id,
            LibraryTraySendRow.project_id == self._launch.project_id,
            col(LibraryTraySendRow.reading_turn_index).in_(pending),
            col(LibraryTraySendRow.state).in_(TRAY_OPEN_STATES),
            col(LibraryTraySendRow.hooks_running_at).is_not(None),
        )).all()
        gates: dict[int, _HookGate] = {}
        for turn_index, running_at, done_at in rows:
            assert turn_index is not None and running_at is not None
            gates[turn_index] = _HookGate(running_at=running_at, done_at=done_at)
        return gates

    def _main_steps(self, *, after: Place | None = None, before: Place | None = None) -> Select[tuple[datetime, int]]:
        """The main agent's tool steps between ``after`` and ``before``, or
        all of them. A subagent's or a teammate's step folds no prompt."""
        query = select(FactoryEventRow.at, FactoryEventRow.seq).where(
            *launch_events(launch=self._launch), FactoryEventRow.kind == _STEP_KIND, FactoryEventRow.source == "hook",
            col(FactoryEventRow.data)["from_agent"].as_boolean().is_not(True),
        )
        if after is not None:
            query = query.where(placed_after(place=after))
        if before is not None:
            query = query.where(placed_before(place=before))
        return query

    def _last_step(self, *, turns: list[_Turn], end: _End) -> Place | None:
        """The main agent's last tool step before ``end`` after the first
        queued prompt of ``turns``; None when no prompt is queued."""
        pending = [turn.start for turn in turns if turn.pending]
        if not pending:
            return None
        if self._steps is not None:
            index = bisect_left(self._steps, end.place) - 1
            return self._steps[index] if index >= 0 and min(pending) < self._steps[index] else None
        found = self._session.exec(self._main_steps(after=min(pending), before=end.place).order_by(
            col(FactoryEventRow.at).desc(), col(FactoryEventRow.seq).desc(),
        ).limit(1)).first()
        return None if found is None else Place(at=found[0], seq=found[1])

    def place(self, *, turn_index: int) -> PromptQueue:
        """Whether the prompt of ``turn_index`` was queued, and when its queue drained."""
        turn = self._turns.get(turn_index)
        if turn is None or not turn.queued:
            return PromptQueue(queued=False, drained_at=None)
        drained = turn.drained or turn.stop
        return PromptQueue(
            queued=True, drained_at=drained.at if drained else None, ended_at=turn.stop.at if turn.stop else None,
        )

    def drain(self, *, turn_index: int) -> Place | None:
        """The turn end that drained the prompt of ``turn_index`` into a
        drained turn, which starts there. None for a prompt that ran on its
        own or that a tool step folded into the running turn, while no end
        drained it, and when the end that drained it also ended its drained
        turn: that turn ran at some time before the end, which no hook
        shows."""
        turn = self._turns.get(turn_index)
        if turn is None or not turn.drained_turn or turn.drained is None or turn.drained == turn.stop:
            return None
        return turn.drained

    def own_end(self, *, turn_index: int) -> Place | None:
        """The turn end that ended ``turn_index`` as its own end, so its
        reply is the turn's (``replied_at``); None while the turn runs and
        when another turn's end ended it."""
        turn = self._turns.get(turn_index)
        return None if turn is None or turn.stop is None or turn.foreign_end else turn.stop

    def ended_at(self, *, place: Place) -> frozenset[int]:
        """The turns the turn end at ``place`` ended."""
        return frozenset(turn.index for turn in self._turns.values() if turn.stop == place)

    def replied_at(self, *, place: Place) -> frozenset[int]:
        """The turns the turn end at ``place`` ended as their own end, so
        its reply is theirs: ``ended_at`` without the turns another turn's
        end ended (``_Turn.foreign_end``)."""
        return frozenset(
            turn.index for turn in self._turns.values() if turn.stop == place and not turn.foreign_end
        )

    def list_closed(self, *, prompt_id: str | None) -> frozenset[int]:
        """The turns whose own prompt carried ``prompt_id`` that a prompt
        with a new id ended at the agent list's end of them (``_start``).
        Their own Stop lands after that prompt and ends nothing, but its
        reply is still theirs."""
        if prompt_id is None:
            return frozenset()
        return frozenset(
            turn.index for turn in self._turns.values()
            if turn.list_closed and not turn.shared and turn.prompt_id == prompt_id
        )

    def confirmed_at(self, *, place: Place) -> frozenset[int]:
        """The turns Cowork's Stop ended that the user's Interrupt at
        ``place`` confirmed as the user's own stop (``_confirm_stop``)."""
        return frozenset(turn.index for turn in self._turns.values() if turn.confirmed == place)

    def phantom(self, *, place: Place, margin: timedelta) -> PhantomTurn | None:
        """The drained turn or orphan that the writer works on at ``place``
        only by the sidecar's reading, when no hook of its own came since it
        opened more than ``margin`` before ``place``: one with a
        ``prompt_id`` no hook carried before it opened, as its tool steps
        and the prompts queued under it carry. None while a turn of a prompt
        hook runs, or no such turn runs."""
        running = list(self._running.values())
        unconfirmed = [turn for turn in running if _unconfirmed(turn=turn)]
        if not unconfirmed or any(not turn.pending and not _unconfirmed(turn=turn) for turn in running):
            return None
        opened = max(turn.drained if turn.drained is not None else turn.start for turn in unconfirmed)
        if place.at - opened.at <= margin or self._heard_since(place=opened):
            return None
        drained = [turn.drained for turn in unconfirmed if turn.drained is not None]
        return PhantomTurn(turn_index=max(turn.index for turn in unconfirmed), drained_by=max(drained, default=None))

    def _heard_since(self, *, place: Place) -> bool:
        """Whether a hook after ``place`` carried a ``prompt_id`` no hook of
        the launch carried by then."""
        hooks = (*launch_events(launch=self._launch), FactoryEventRow.source == "hook",
                 col(FactoryEventRow.prompt_id).is_not(None))
        after = set(self._session.exec(select(FactoryEventRow.prompt_id).distinct().where(
            *hooks, placed_after(place=place),
        )).all())
        if not after:
            return False
        before = set(self._session.exec(select(FactoryEventRow.prompt_id).distinct().where(
            *hooks, ~placed_after(place=place), col(FactoryEventRow.prompt_id).in_(after),
        )).all())
        return bool(after - before)

    def drains_at(self, *, place: Place) -> bool:
        """Whether the turn end at ``place`` left a queued prompt running: in
        a drained turn, or on its own."""
        return any(turn.drained == place and turn.stop is None for turn in self._turns.values())

    def ended_before(self, *, prompt_id: str | None, place: Place) -> int | None:
        """The newest turn that a turn end before ``place`` ended: the newest
        that carries ``prompt_id`` when one does. None when none ended."""
        ended = [
            turn for turn in self._turns.values() if turn.stop is not None and turn.stop < place and not turn.taken_back
        ]
        carrying = [turn.index for turn in ended if turn.prompt_id == prompt_id]
        return max(carrying or [turn.index for turn in ended], default=None)

    def is_open(self, *, turn_index: int) -> bool:
        """Whether ``turn_index`` is a turn of this launch that no turn end ended yet."""
        turn = self._turns.get(turn_index)
        return turn is not None and turn.stop is None

    def drained_turn(self, *, place: Place) -> int | None:
        """The drained turn that ran at ``place``, by the newest prompt it
        ran; None when none ran. A pending orphan's queue drains once the
        Stop hooks before it return, with no end in view, so its drained turn
        may run then too."""
        drained = [
            turn.index for turn in self._turns.values()
            if (turn.drained_turn and turn.drained is not None and turn.drained < place
                or turn.orphan and turn.start < place)
            and (turn.stop is None or place < turn.stop)
        ]
        return max(drained, default=None)

    def runs_at(self, *, place: Place) -> bool:
        """Whether a turn of this launch ran at ``place``."""
        return any(
            turn.start < place and (turn.stop is None or place < turn.stop) for turn in self._turns.values()
        )

    def runs_unlisted_at(self, *, place: Place) -> bool:
        """Whether a turn of this launch ran at ``place`` that the agent list
        had not ended before it. A list end alone leaves a turn running for
        ``runs_at``, since its hook end may still come, and never does once
        the tab's hooks stop."""
        return any(
            turn.start < place and (turn.stop is None or place < turn.stop)
            and (turn.index not in self._list_ends or place < self._list_ends[turn.index])
            for turn in self._turns.values()
        )

    def ran_to(self, *, place: Place, end: datetime) -> bool:
        """Whether a turn of this launch that started before ``place`` had
        no end before ``end``, from a hook or from the agent list."""
        return any(
            turn.start < place
            and all(ended is None or ended.at >= end for ended in (turn.stop, self._list_ends.get(turn.index)))
            for turn in self._turns.values()
        )

    def never_ended_from(self, *, place: Place) -> bool:
        """Whether a turn of this launch that started before ``place`` has no
        end, from a hook or from the agent list."""
        return any(
            turn.start < place and turn.stop is None and turn.index not in self._list_ends
            for turn in self._turns.values()
        )

    def waits_in_queue(self, *, turn_index: int) -> bool:
        """Whether the prompt of ``turn_index`` was queued and never left
        the queue to run: no turn end drained or ended it yet. A take-back
        that took it out of the queue, as the user's Up takes every queued
        prompt, leaves it to end with the turn it queued under."""
        turn = self._turns.get(turn_index)
        return turn is not None and turn.queued and turn.drained is None and turn.stop is None

    def fresh_end(self, *, turn_index: int, prompt: Place, alone: bool) -> bool:
        """Whether a take-back key that put the prompt of ``turn_index`` back
        in the input may end it: it has no end, it is no prompt waiting in a
        queue, the main agent took no tool step after its prompt at
        ``prompt``, and, with ``alone``, no other turn runs. The screen's
        ``fresh`` read, nothing of the turn shown, needs ``alone``. Its
        ``restored`` read, Cowork's message back in the input box, doesn't."""
        turn = self._turns.get(turn_index)
        if turn is None or turn.stop is not None or turn.pending or (alone and list(self._running) != [turn_index]):
            return False
        return self._session.exec(self._main_steps(after=prompt).limit(1)).first() is None

    def runs_turn_at(self, *, turn_index: int, place: Place) -> bool:
        """Whether ``turn_index`` ran at ``place``: its prompt came before it
        and left any queue it waited in before it, and no turn end ended it
        by then."""
        turn = self._turns.get(turn_index)
        if turn is None or turn.pending or not turn.start < place:
            return False
        if turn.drained is not None and not turn.drained < place:
            return False
        return turn.stop is None or place < turn.stop

    def restores(self, *, turn_index: int, prompt: Place) -> bool:
        """Whether the turn end of ``turn_index`` put its prompt at
        ``prompt`` back in Claude Code's input: the user's own Esc or Ctrl+C
        stopped it before the main agent took a tool step after the prompt,
        with nothing in its queue. A stop with a prompt queued submits that
        prompt instead, as desktop main's ``restores`` reads it too."""
        turn = self._turns.get(turn_index)
        if turn is None or turn.stop is None or not turn.user_stop:
            return False
        if any(other.drained == turn.stop for other in self._turns.values()):
            return False
        return self._session.exec(self._main_steps(after=prompt, before=turn.stop).limit(1)).first() is None


def stored_prompt_digest(*, data: object) -> str | None:
    """The digest of the whole prompt a stored ``turn.started``'s ``data``
    holds: its ``prompt_digest`` when the stream cut the prompt, else the
    digest of its stored text. None for a turn with no prompt."""
    if not isinstance(data, dict):
        return None
    digest = data.get("prompt_digest")
    if isinstance(digest, str):
        return digest
    prompt = data.get("prompt")
    return prompt_digest(text=prompt) if isinstance(prompt, str) and prompt else None


def _unconfirmed(*, turn: _Turn) -> bool:
    """Whether ``turn`` runs only by the sidecar's reading of its hooks: a
    drained turn, whose prompt id no prompt carried, or an orphan whose
    queue drains with no end in view."""
    return (turn.drained_turn and turn.drained is not None) or (turn.orphan and turn.pending)


def _own_id_before(*, turn: _Turn, before: Place) -> bool:
    """Whether the prompt of ``turn`` carries an id of its own, which no
    turn it could queue under gave it, and came before ``before``."""
    return not turn.shared and not turn.orphan and turn.prompt_id is not None and turn.start < before


def _folds(*, turn: _Turn, last_step: Place | None, end: _End, gate: _HookGate | None) -> bool:
    """Whether the main agent's last tool step before ``end``, at
    ``last_step``, folded the queued prompt of ``turn`` into the running
    turn: a step after the prompt folds it, unless desktop main reported the
    hooks row for it (``gate``) before ``end``. Claude Code queues the
    message only once its UserPromptSubmit hooks end, so then only a step
    after the row's latest clear folds it, and none while the row drew again
    after that clear: a tool result's render clears the row for about 60 to
    110 ms while the hooks still run."""
    if last_step is None or not turn.start < last_step:
        return False
    if gate is None or gate.running_at >= end.place.at:
        return True
    return gate.done_at is not None and gate.running_at < gate.done_at < last_step.at


def launch_of(*, session: Session, session_id: str, seq: int) -> FactoryEventRow | None:
    """The session's newest launcher launch stored before ``seq``."""
    return session.exec(select(FactoryEventRow).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.source == "launcher",
        FactoryEventRow.kind == "session.launching", FactoryEventRow.seq < seq,
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()


def latest_prompt(*, session: Session, launch: FactoryEventRow) -> Place | None:
    """The writer's latest ``turn.started`` of its own hooks in ``launch``, by
    the events' own times and then their order in the stream; None before its
    first prompt. The agent list's turn events place no prompt."""
    found = session.exec(select(FactoryEventRow.at, FactoryEventRow.seq).where(
        *launch_events(launch=launch), FactoryEventRow.kind == "turn.started", FactoryEventRow.source == "hook",
    ).order_by(col(FactoryEventRow.at).desc(), col(FactoryEventRow.seq).desc()).limit(1)).first()
    return None if found is None else Place(at=found[0], seq=found[1])


def recent_prompts(*, session: Session, launch: FactoryEventRow) -> list[TrayPrompt]:
    """The writer's latest ``TRAY_RECENT_PROMPTS`` prompts in ``launch``, each
    from a ``turn.started`` that holds its prompt, newest first by the events'
    own times and then their order in the stream.

    A prompt's digest is the one the hook stored for the whole prompt when
    the stream cut it (``prompt_digest`` on its ``turn.started``), and
    otherwise that of the prompt as stored. Whether Claude Code queued the
    prompt, and when its queue drained, come from ``LaunchTurns``."""
    data = col(FactoryEventRow.data)
    found = session.exec(select(
        FactoryEventRow.at, col(FactoryEventRow.turn_index), data["prompt"].as_string(), data["prompt_digest"].as_string(),
    ).where(
        *launch_events(launch=launch), FactoryEventRow.kind == "turn.started", FactoryEventRow.source == "hook",
        data["prompt"].as_string().is_not(None),
    ).order_by(col(FactoryEventRow.at).desc(), col(FactoryEventRow.seq).desc()).limit(TRAY_RECENT_PROMPTS)).all()
    turns = LaunchTurns(session=session, launch=launch)
    prompts = []
    for at, turn_index, prompt, stored in found:
        queue = turns.place(turn_index=turn_index)
        prompts.append(TrayPrompt(
            at=at, digest=stored or prompt_digest(text=prompt), queued=queue.queued, drained_at=queue.drained_at,
        ))
    return prompts


def asked_since_prompt(*, session: Session, launch: FactoryEventRow, prompt: Place | None) -> bool:
    """Whether a dialog in the writer's tab opened an ask in ``launch`` after
    its latest prompt, and the user answered it there, placed by the
    ``ask.opened`` event's own time and then its order in the stream. A lone
    digit typed since then may answer that dialog rather than start a draft.

    Only an ask the writer's hooks opened (``source`` ``hook``: a permission,
    plan, question or form dialog) counts. An ``ask_user`` call that Claude
    Code canceled is also closed as answered in the tab, but Claude Code
    cancels it when the user presses Esc, so no key went to a dialog. For
    the same reason an ask an Interrupt closed doesn't count: the user's Esc
    or Ctrl+C rejected the dialog or stopped its turn
    (``claude_permission_asks``). An ask answered in the window leaves no
    key in the tab, and ``waiting.user`` is Claude Code's idle reminder, not
    a dialog, so neither counts."""
    asks = select(AskRow.ask_id).join(FactoryEventRow, col(FactoryEventRow.seq) == col(AskRow.opened_seq)).where(
        *launch_events(launch=launch), FactoryEventRow.kind == "ask.opened", AskRow.session_id == launch.session_id,
        AskRow.user_id == launch.user_id, AskRow.project_id == launch.project_id, AskRow.source == "hook",
        AskRow.answered_in == "tab", col(AskRow.hook_match)["interrupted"].as_boolean().is_not(True),
    )
    if prompt is not None:
        asks = asks.where(placed_after(place=prompt))
    return session.exec(asks.limit(1)).first() is not None


class TypingReads(NamedTuple):
    """What desktop main reads of a tab's prompts just before it types into it: a tray send into the page's
    writer, or a Stop's wrap-up into the agent's own tab (``stop_commands``)."""

    #: A dialog in the tab opened an ask since its latest prompt,
    #: and the user answered it there (``asked_since_prompt``).
    asked_since_prompt: bool
    #: The tab's latest prompts in its launch, newest first (``recent_prompts``).
    recent_prompts: list[TrayPrompt]


#: The reads of an answer that types nothing.
NO_TYPING_READS = TypingReads(asked_since_prompt=False, recent_prompts=[])


def typing_reads(*, session: Session, launch: FactoryEventRow) -> TypingReads:
    """What desktop main reads of ``launch``'s prompts just before it types into its tab."""
    return TypingReads(
        asked_since_prompt=asked_since_prompt(
            session=session, launch=launch, prompt=latest_prompt(session=session, launch=launch),
        ),
        recent_prompts=recent_prompts(session=session, launch=launch),
    )
