"""The picks an agent suggests for the next agent with its hand-off, and the effort and Ultracode a Claude Code
writer suggests for its own build with its plan.

``step_done`` takes both as ``recommended_harness``, ``recommended_model``, ``recommended_effort`` and
``recommended_ultracode``, the names ``session_propose`` gives them. With "Suggest each agent's picks" on
(``cowork.factory.work_settings``), a hand-off's next-agent ask opens on the suggested picks and stores them as its
proposal's ``recommended_*`` fields beside ``suggested_by``, while the ask's ``start_opening`` stays the picks the
card would open on without a suggestion. With the setting off, the suggestion is dropped where it arrives.
"""

import logging
from typing import Protocol

from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlmodel import Session

from cowork.common.encryption import KeyFileError, UnopenableSettingError
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.ask_records import SuggestedPicks, harness_offers
from cowork.factory.contract import LaunchMode
from cowork.factory.events import HarnessPick
from cowork.services.settings import SettingService

logger = logging.getLogger(__name__)


class SuggestionRefused(ValueError):
    """The suggested picks fit no start on the harness they land on. The message tells the agent what to change."""


def anton_on_mindshub(*, session: Session) -> bool:
    """Whether the person's Anton agents run on MindsHub, not on their own provider key: each role of an Anton turn
    calls MindsHub by the person's settings (``UserSettings.anton_on_mindshub``), which every turn reads afresh.
    Read in the caller's transaction."""
    return SettingService(session, LOCAL_SCOPE).load().anton_on_mindshub


class AntonPayerRead(Protocol):
    """A read of whether the person's Anton agents run on MindsHub, in the caller's transaction, as
    ``anton_on_mindshub`` answers it, or None when the person's settings can't be read."""

    def __call__(self, *, session: Session) -> bool | None: ...


def read_anton_on_mindshub(*, session: Session) -> bool | None:
    """``anton_on_mindshub``, or None when the person's settings can't be read: a stored value they refuse, a
    secret the server's key doesn't open, or a read the database fails. Auto reads it this way, so such a failure
    leaves each Anton ask to the person. It logs the failure. The read has a savepoint of its own
    (``plan_picks.suggests_picks``)."""
    try:
        with session.begin_nested():
            return anton_on_mindshub(session=session)
    except (ValidationError, SQLAlchemyError, UnopenableSettingError, KeyFileError) as error:
        logger.warning(
            "The person's settings can't be read, so Auto takes their Anton agents as off MindsHub",
            extra={"error_type": type(error).__name__},
        )
        return None


def runs_on_mindshub(
    *, session: Session, harness: str, launch_mode: LaunchMode | None, anton_payer: AntonPayerRead = anton_on_mindshub,
) -> bool:
    """Whether an agent on this harness and Claude path runs on MindsHub, not on the person's own sign-in or key:
    Claude · MindsHub, Codex · MindsHub, and Anton while the person's settings run it on MindsHub. ``anton_payer``
    reads those settings in the caller's transaction, only for Anton: by default ``anton_on_mindshub``, whose
    failure raises, and for Auto a read that answers None on a failure, which counts as off MindsHub."""
    if harness == "anton":
        return anton_payer(session=session) is True
    return harness == "codex_engine" or (harness == "claude_code" and launch_mode == "mindshub")


def suggested_pick(*, prefill: HarnessPick, suggested: SuggestedPicks, suggester_on_mindshub: bool) -> HarnessPick:
    """The pick a next-agent ask opens on: ``prefill`` with each suggested field in its place.

    A suggestion that names another harness takes that harness's own model and effort where it names none, since
    the prefill's belong to the harness it leaves. ``step_done`` names no Claude path, so a suggestion never
    changes the one the prefill holds: Claude Code stays on the path the person's own picks set. Only a
    suggestion that moves to Claude Code from another harness has no path to keep, and it takes the path the
    suggesting agent is paid on: Claude · MindsHub after an agent on MindsHub, and Claude · your sign-in after
    one on the person's sign-in or provider key.

    Raises ``SuggestionRefused`` for an effort the landing harness doesn't offer, and for Ultracode off Claude Code.
    """
    harness = suggested.harness or prefill.harness
    moved = harness != prefill.harness
    model = suggested.model if (moved or suggested.model is not None) else prefill.model
    effort = suggested.effort if (moved or suggested.effort is not None) else prefill.effort
    ultracode = suggested.ultracode if suggested.ultracode is not None else (False if moved else prefill.ultracode)
    if not harness_offers(harness=harness, effort=effort):
        raise SuggestionRefused(f"{harness} offers no {effort} effort. Suggest one of its own efforts, or name the harness.")
    if ultracode and harness != "claude_code":
        raise SuggestionRefused("Only Claude Code takes Ultracode. Leave recommended_ultracode out, or suggest claude_code.")
    launch_mode = None
    if harness == "claude_code":
        if moved:
            launch_mode = "mindshub" if suggester_on_mindshub else "own_login"
        else:
            launch_mode = prefill.launch_mode
    return HarnessPick(
        harness=harness, launch_mode=launch_mode, model=model, effort=effort, ultracode=ultracode, mode=prefill.mode,
    )
