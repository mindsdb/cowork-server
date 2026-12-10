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

Each Stop's level stays on its own ``turn.ended`` (``TurnEndedData.effort``).
"""

import re

from pydantic import TypeAdapter, ValidationError
from sqlmodel import Session, col, select

from cowork.coding.redaction import MAX_SANITIZED_STRING_CHARS
from cowork.factory import hook_inputs
from cowork.factory.events import TurnStartedData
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
    the turn's Stop then reads it."""
    started = db.exec(select(FactoryEventRow).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.seq > launch_seq,
        FactoryEventRow.kind == "turn.started", col(FactoryEventRow.data)["turn_index"].as_integer() == turn_index,
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
    if started is None:
        return _deleted_turn_at_own_level(db=db, session_id=session_id, launch_seq=launch_seq, turn_index=turn_index)
    try:
        prompt = TurnStartedData.model_validate(started.data).prompt
    except ValidationError:
        return True
    if prompt is None or len(prompt) >= MAX_SANITIZED_STRING_CHARS:
        return True
    if prompt.lstrip().startswith("/") or _ULTRATHINK.search(prompt) is not None:
        return True
    # The Stop is the turn's end, so every tool use since its start is the turn's own.
    return _ran_a_skill(db=db, session_id=session_id, after_seq=started.seq)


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


def observe_stop_effort(
    *, db: Session, tab: FactoryHostedTab, payload: hook_inputs.ClaudeHook, launch_seq: int, turn_index: int,
) -> None:
    """Clear ``tab.resume_effort`` when this main-thread Stop reports another
    level and its turn ran at no level of its own. The caller passes only a
    current hook on the tab's own launch."""
    level = stop_effort_level(payload=payload)
    if tab.resume_effort is None or level is None or level == tab.resume_effort:
        return
    if may_run_at_its_own_level(db=db, session_id=tab.tab_id, launch_seq=launch_seq, turn_index=turn_index):
        return
    tab.resume_effort = None
    db.add(tab)
