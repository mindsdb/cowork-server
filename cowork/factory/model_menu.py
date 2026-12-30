"""The window publishes the newest Claude release in each MindsHub family and its effort levels.

The sidecar keeps the latest menu per user and store in memory until restart. The coordinator's
``work_item_suggest`` requires an exact ID from that menu even for a personal start. A ``step_done`` hand-off
chooses a family and follows the destination sign-in. The menu also supplies the effort levels used to apply a
coordinator's depth and to carry a person's effort across a Draft's change of kind.
"""

import threading
from typing import Self, get_args

from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlmodel import Session

from cowork.coding.contracts import ReasoningEffort
from cowork.factory.ask_records import SuggestedPicks, harness_offers
from cowork.factory.contract import (
    CLAUDE_MODEL_ALIASES, ClaudeStartEffort, CodexEffort, LaunchMode, ModelId, StartHarness, claude_model_version,
)
from cowork.factory.dialect import bound_db_uri
from cowork.factory.events import HarnessPick
from cowork.factory.kind_pick_contract import CODEX_START_EFFORTS
from cowork.factory.suggested_picks import SuggestionRefused

#: The most models one menu names.
MODEL_MENU_MAX_MODELS = 200


class ModelMenuEntry(BaseModel):
    """One model the menu lists. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(extra="forbid", strict=True)

    id: ModelId
    #: The effort levels the menu offers the model, each one the menu's harness takes. Empty for a
    #: model the menu offers none: the window launches it on the harness's own effort, so a depth records no effort.
    efforts: list[ReasoningEffort] = Field(max_length=len(CODEX_START_EFFORTS))


class FactoryModelMenu(BaseModel):
    """The PUT's body. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(extra="forbid", strict=True)

    #: The harness whose menu the window publishes, currently Claude Code on MindsHub.
    harness: StartHarness
    #: The models the harness's model menu lists, in the menu's order.
    models: list[ModelMenuEntry] = Field(max_length=MODEL_MENU_MAX_MODELS)

    @model_validator(mode="after")
    def _efforts_the_harness_takes(self) -> Self:
        # A Start pick names its effort from ``CODEX_START_EFFORTS``, and the harness must offer it.
        for entry in self.models:
            if any(effort not in CODEX_START_EFFORTS or not harness_offers(harness=self.harness, effort=effort)
                   for effort in entry.efforts):
                raise ValueError("each model's efforts are levels the menu's harness takes")
        return self

    @property
    def ids(self) -> list[str]:
        """The model ids the menu lists, in its order."""
        return [entry.id for entry in self.models]

    def efforts_of(self, *, model: str) -> list[str]:
        """The levels the menu offers ``model``: empty for a model it doesn't list, or offers none."""
        return next((list(entry.efforts) for entry in self.models if entry.id == model), [])


_lock = threading.Lock()
#: The newest menu by store and user.
_menus: dict[tuple[str, str], FactoryModelMenu] = {}


def record_model_menu(*, db_uri: str, owner: str, menu: FactoryModelMenu) -> None:
    """Keep ``menu`` as the owner's newest, in place of any earlier one."""
    with _lock:
        _menus[db_uri, owner] = menu


def model_menu(*, db_uri: str, owner: str) -> FactoryModelMenu | None:
    """The owner's newest menu, or None while the window has named none since the sidecar started."""
    with _lock:
        return _menus.get((db_uri, owner))


def model_menu_in_transaction(*, session: Session, owner: str) -> FactoryModelMenu | None:
    """``model_menu`` for the store ``session`` writes, for a caller in a transaction that holds no ``db_uri``."""
    return model_menu(db_uri=bound_db_uri(session), owner=owner)


def _claude_models(*, menu: FactoryModelMenu | None, launch_mode: LaunchMode) -> dict[str, str]:
    """The window sends MindsHub's newest id per family. Personal sign-ins use Claude Code's own aliases."""
    if launch_mode == "own_login":
        return {alias: alias for alias in CLAUDE_MODEL_ALIASES}
    if menu is None or menu.harness != "claude_code":
        return {}
    return {version.family: model for model in menu.ids if (version := claude_model_version(model=model))}


def resolve_claude_alias(*, menu: FactoryModelMenu | None, launch_mode: LaunchMode, model: str) -> str:
    """Keep a version pin verbatim. Leave an alias to Claude Code until its family appears on the menu."""
    if model not in CLAUDE_MODEL_ALIASES or launch_mode == "own_login":
        return model
    return _claude_models(menu=menu, launch_mode=launch_mode).get(model, model)


class ClaudeSuggestionUnavailable(SuggestionRefused):
    """The destination no longer offers a suggested family or effort. A signed report needs a fresh Start."""


def resolve_suggested_claude_model(*, menu: FactoryModelMenu | None, launch_mode: LaunchMode, model: str) -> str:
    """A hand-off suggests a family even when the agent named a particular release."""
    models = _claude_models(menu=menu, launch_mode=launch_mode)
    version = claude_model_version(model=model)
    family = version.family if version else model
    if family in models:
        return models[family]
    hint = f"Suggest one of {', '.join(models.values())}, or leave recommended_model out." if models else (
        "No Claude models are listed yet. Leave recommended_model out."
    )
    raise ClaudeSuggestionUnavailable(f"Claude Code does not list that model family. {hint}")


def claude_handoff_pick(
    *, session: Session, menu: FactoryModelMenu | None, pick: HarnessPick, suggested: SuggestedPicks | None = None,
) -> HarnessPick:
    """Clear unsupported inherited levels and tell the agent when an explicit choice cannot run."""
    # The window offers family aliases independently of any releases listed on MindsHub.
    if pick.model in CLAUDE_MODEL_ALIASES:
        menu = None
    levels = model_levels(session=session, menu=menu, harness=pick.harness, model=pick.model)
    if suggested and suggested.effort is not None and suggested.effort not in levels:
        choices = f" Choose from {', '.join(levels)}." if levels else ""
        raise ClaudeSuggestionUnavailable(
            f"Claude Code does not offer that effort for this model.{choices} You can leave recommended_effort out."
        )
    if suggested and suggested.ultracode and "xhigh" not in levels:
        raise ClaudeSuggestionUnavailable("This model does not offer Ultracode. Leave recommended_ultracode out.")
    return pick.model_copy(update={
        "effort": pick.effort if pick.effort in levels else None,
        "ultracode": pick.ultracode and "xhigh" in levels,
    })


def model_levels(*, session: Session, menu: FactoryModelMenu | None, harness: str, model: str | None) -> list[str]:
    """The effort levels ``harness`` takes for ``model``, lowest first: the levels the newest model menu offers the
    model when the menu is that harness's and lists it, none when the menu lists it with no levels (the window
    launches it on the harness's own effort), and otherwise the harness's own. The Haiku alias takes no level.
    Other Claude aliases offer every Claude level, a Codex engine model the levels its catalog advertises, and a
    Codex tab and Anton every Codex level."""
    if menu is not None and menu.harness == harness and model is not None and model in menu.ids:
        listed = menu.efforts_of(model=model)
        return [effort for effort in CODEX_START_EFFORTS if effort in listed]
    if harness == "claude_code":
        return [] if model == "haiku" else list(get_args(ClaudeStartEffort))
    if harness == "codex_engine":
        from cowork.factory.kind_of_work import EngineStartEfforts

        engine = EngineStartEfforts(session)
        return [effort for effort in CODEX_START_EFFORTS if engine.offers(model, effort)]
    return list(get_args(CodexEffort))
