"""Keep a hosted Claude Code tab's resume effort only while the agent runs at it.

Desktop main passes ``--effort`` to a resumed agent only while
``FactoryHostedTab.resume_effort`` is set, so a level the user changed during
the session survives a restore. Claude Code reports the level in force on each
hook as ``effort: {"level": ...}``, with no field that says where the level
came from. One main-thread Stop at a level other than the resume effort means
the user changed it with ``/effort``, and the resume effort is cleared.

Some turns run at a level of their own, which the next turn drops: a prompt
that holds ``ultrathink`` runs its turn at ``xhigh``, and a skill whose
frontmatter names an effort runs its turn at that level. Their Stops clear
nothing. Ultracode runs at the session's own level, so its Stops report that
level and need no rule of their own.

The agent's composer saves a pick for the next resume
(``cowork.factory.session_picks``) and never changes the running process's
level, so that process's Stops go on reporting the level it ran at. A Stop at
that level clears no composer pick; a Stop at another level means a
``/effort`` since, which clears it. The sidecar's ``effort.changed`` then
moves the agent's pick to the Stop's level, so the row shows the level the
agent runs at. An agent on Default effort carries no resume effort, so a Stop
at another level than the one its process ran at moves its pick the same way.

Each Stop's level stays on its own ``turn.ended`` (``TurnEndedData.effort``).
"""

import re
from collections.abc import Iterator

from pydantic import TypeAdapter, ValidationError
from sqlmodel import Session, col, select

from cowork.coding.redaction import MAX_SANITIZED_STRING_CHARS
from cowork.factory import hook_inputs
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import EffortChanged, EffortChangedData, TurnStartedData
from cowork.factory.measurement_contracts import Effort
from cowork.factory.models import FactoryEventRow, FactoryHostedTab, FactorySessionRow
from cowork.factory.session_state import SessionProjection

_EFFORT_LEVEL = TypeAdapter(Effort)

#: Claude Code's own test for the keyword that runs one turn at ``xhigh``.
_ULTRATHINK = re.compile(r"\bultrathink\b", re.IGNORECASE | re.ASCII)

#: Claude Code's tool that runs a skill the model picked.
_SKILL_TOOL = "Skill"


def stop_effort_level(*, payload: hook_inputs.ClaudeHook) -> str | None:
    """The level a main-thread Stop reported. None for any other hook, a Stop
    with no ``effort`` field, a subagent's or teammate's Stop, and a level that
    is no effort name."""
    if not isinstance(payload, hook_inputs.Stop) or payload.effort is None or payload.agent_id is not None:
        return None
    try:
        return _EFFORT_LEVEL.validate_python(payload.effort.level)
    except ValidationError:
        return None


def may_run_at_its_own_level(*, db: Session, session_id: str, launch_seq: int, turn_index: int) -> bool:
    """Whether the turn may have run at a level of its own: its prompt holds
    ``ultrathink`` or starts a command, which may be a skill that names an
    effort, or the turn ran the Skill tool. A turn whose prompt the store
    doesn't hold whole, past its 8,192-character cut or never seen, may have
    too, since nothing says it didn't. A records delete reads this before it
    removes the start of the turn the agent is in, and keeps the answer on
    the agent's row (``SessionProjection.deleted_turn_at_own_level``), where
    the turn's Stop then reads it.

    Another session's message that came while the turn ran stores a start of
    its own under the turn's index, so every start of the turn counts."""
    starts = db.exec(select(FactoryEventRow).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.seq > launch_seq,
        FactoryEventRow.kind == "turn.started", FactoryEventRow.turn_index == turn_index,
    ).order_by(col(FactoryEventRow.seq))).all()
    if not starts:
        return _deleted_turn_at_own_level(db=db, session_id=session_id, launch_seq=launch_seq, turn_index=turn_index)
    if any(_may_set_a_level(started=started) for started in starts):
        return True
    # The Stop is the turn's end, so every tool use since its start is the turn's own.
    return _ran_a_skill(db=db, session_id=session_id, after_seq=starts[0].seq)


def _may_set_a_level(*, started: FactoryEventRow) -> bool:
    """Whether the prompt of ``started`` may set the level of its turn, or isn't in the store whole."""
    try:
        prompt = TurnStartedData.model_validate(started.data).prompt
    except ValidationError:
        return True
    if prompt is None or len(prompt) >= MAX_SANITIZED_STRING_CHARS:
        return True
    return prompt.lstrip().startswith("/") or _ULTRATHINK.search(prompt) is not None


def _deleted_turn_at_own_level(*, db: Session, session_id: str, launch_seq: int, turn_index: int) -> bool:
    """Whether a turn the store holds no start of may have run at a level of
    its own. Only a turn whose start a records delete removed, and that is
    still the agent's row's turn (``deleted_turn_index``), says it didn't:
    when its start said so, and it ran no Skill tool since. The delete
    removed every earlier tool use of the launch, and the row numbers no
    turn since, so each tool use of the launch left in the store is that
    turn's own."""
    stored = db.get(FactorySessionRow, session_id)
    if stored is None:
        return True
    row = SessionProjection.model_validate(stored.projection)
    if row.deleted_turn_index != turn_index or row.deleted_turn_at_own_level:
        return True
    return _ran_a_skill(db=db, session_id=session_id, after_seq=launch_seq)


def _ran_a_skill(*, db: Session, session_id: str, after_seq: int) -> bool:
    skill = db.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.seq > after_seq,
        FactoryEventRow.kind == "tool.used", col(FactoryEventRow.data)["tool_name"].as_string() == _SKILL_TOOL,
    ).limit(1)).first()
    return skill is not None


def _stop_levels(*, db: Session, session_id: str, launch_seq: int, after_seq: int, newest_first: bool) -> Iterator[str]:
    """The levels that the main-thread Stops of launch ``launch_seq`` stored
    after ``after_seq`` reported at turns that ran at no level of their own,
    newest or oldest first."""
    data = col(FactoryEventRow.data)
    order = col(FactoryEventRow.seq).desc() if newest_first else col(FactoryEventRow.seq)
    stops = db.exec(select(data["effort"].as_string(), FactoryEventRow.turn_index).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.seq > max(launch_seq, after_seq),
        FactoryEventRow.kind == "turn.ended", FactoryEventRow.source == "hook",
        data["effort"].as_string().is_not(None), col(FactoryEventRow.turn_index).is_not(None),
    ).order_by(order)).all()
    for level, turn_index in stops:
        if not may_run_at_its_own_level(db=db, session_id=session_id, launch_seq=launch_seq, turn_index=turn_index):
            yield level


def window_pick(*, db: Session, session_id: str, launch_seq: int) -> FactoryEventRow | None:
    """The newest effort pick the agent's composer saved since launch
    ``launch_seq`` began (``cowork.factory.session_picks``)."""
    return db.exec(select(FactoryEventRow).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.seq > launch_seq,
        FactoryEventRow.kind == "effort.changed", FactoryEventRow.source == "window",
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()


def running_level(*, db: Session, tab: FactoryHostedTab, launch_seq: int) -> str | None:
    """The level the tab's process of launch ``launch_seq`` runs at, as far
    as the store knows. A main-thread Stop reports the level in force, so the
    launch's newest Stop at a turn of no level of its own says it. Before any
    such Stop, the process runs at the level its launch passed: the tab's
    resume effort as the process spawned, or, once a composer pick replaced
    that, the level the pick kept as its ``running_effort``. None when the
    launch passed no level and no Stop has reported one."""
    for level in _stop_levels(db=db, session_id=tab.tab_id, launch_seq=launch_seq, after_seq=launch_seq,
                              newest_first=True):
        return level
    picked = window_pick(db=db, session_id=tab.tab_id, launch_seq=launch_seq)
    if picked is not None:
        return EffortChangedData.model_validate(picked.data).running_effort
    return tab.resume_effort


def _level_at_pick(*, db: Session, tab: FactoryHostedTab, launch_seq: int, picked: FactoryEventRow) -> str | None:
    """The level the process ran at when the composer saved ``picked``: its
    ``running_effort``, or, when no record said, the level the launch's first
    Stop after the pick reported at a turn of no level of its own. None until
    that Stop."""
    before = EffortChangedData.model_validate(picked.data).running_effort
    if before is not None:
        return before
    return next(_stop_levels(db=db, session_id=tab.tab_id, launch_seq=launch_seq, after_seq=picked.seq,
                             newest_first=False), None)


def _pick_moved_to_stop_level(*, db: Session, session_id: str, level: str) -> None:
    """Store the sidecar's ``effort.changed`` that moves the agent's pick to
    ``level``, the level its Stop reported, after the user's ``/effort``. The resume then passes no ``--effort``, and so no
    Ultracode, which desktop main passes only beside it, so the event turns
    the pick's Ultracode off too."""
    stored = db.get(FactorySessionRow, session_id)
    if stored is None:
        return
    agent = SessionProjection.model_validate(stored.projection)
    append_in_transaction(session=db, event=EffortChanged(
        user_id=stored.user_id, project_id=stored.project_id, session_id=session_id,
        work_item_id=agent.work_item_id, harness="claude_code", source="sidecar",
        data=EffortChangedData(from_effort=agent.pick.effort, to_effort=level, ultracode=False),
    ))


def observe_stop_effort(
    *, db: Session, tab: FactoryHostedTab, payload: hook_inputs.ClaudeHook, launch_seq: int, turn_index: int,
) -> None:
    """Clear ``tab.resume_effort`` when this main-thread Stop reports another
    level and its turn ran at no level of its own. The caller passes only a
    current hook on the tab's own launch.

    A composer pick saved during the launch stays while the Stop reports the
    level the process ran at when the pick was saved, since Cowork never
    changes a running process's level. When no record said that level, the
    launch's first Stop after the pick sets it. A Stop after a ``/effort``
    also moves the agent's pick to the Stop's level
    (``_pick_moved_to_stop_level``), since the row would go on showing a pick
    the agent no longer runs on. A process launched with no level names its
    own only in its first Stop, so a ``/effort`` before that Stop moves nothing."""
    level = stop_effort_level(payload=payload)
    if level is None or level == tab.resume_effort:
        return
    if tab.resume_effort is None:
        running = running_level(db=db, tab=tab, launch_seq=launch_seq)
        if running is None or level == running or may_run_at_its_own_level(
            db=db, session_id=tab.tab_id, launch_seq=launch_seq, turn_index=turn_index,
        ):
            return
        _pick_moved_to_stop_level(db=db, session_id=tab.tab_id, level=level)
        return
    picked = window_pick(db=db, session_id=tab.tab_id, launch_seq=launch_seq)
    if picked is not None:
        before = _level_at_pick(db=db, tab=tab, launch_seq=launch_seq, picked=picked)
        if before is None or level == before:
            return
    if may_run_at_its_own_level(db=db, session_id=tab.tab_id, launch_seq=launch_seq, turn_index=turn_index):
        return
    tab.resume_effort = None
    tab.ultracode = False
    _pick_moved_to_stop_level(db=db, session_id=tab.tab_id, level=level)
    db.add(tab)
