"""The models the default harness's model menu lists, with the effort levels it offers each, as the window last named
them.

The window names the default harness's id and each model its menu lists, with that model's levels, whenever that menu
loads or changes (``PUT FACTORY_MODEL_MENU_PATH``, ``cowork.factory.start_routes``). The sidecar has no model catalog of
its own: it keeps the newest menu per user and store in memory, so a restart forgets it until the window names it
again. The coordinator's ``work_item_suggest`` refuses a model outside that menu, and any model while no menu is known,
and a start maps a suggested depth onto the levels the menu offers the start's model
(``cowork.factory.coordinator_suggestions``).
"""

import threading
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from cowork.coding.contracts import ReasoningEffort
from cowork.factory.ask_records import harness_offers
from cowork.factory.contract import ModelId, StartHarness
from cowork.factory.kind_pick_contract import CODEX_START_EFFORTS

#: The most models one menu names.
MODEL_MENU_MAX_MODELS = 200


class ModelMenuEntry(BaseModel):
    """One model the menu lists. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(extra="forbid", strict=True)

    id: ModelId
    #: The effort levels the menu offers the model, each one the menu's harness takes. Empty when the window doesn't
    #: know the model's levels: the sidecar then maps a depth onto the harness's own levels.
    efforts: list[ReasoningEffort] = Field(max_length=len(CODEX_START_EFFORTS))


class FactoryModelMenu(BaseModel):
    """The PUT's body. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(extra="forbid", strict=True)

    #: The default harness, as the Start box names it: the first harness it can launch, in the order Claude Code,
    #: Codex, Anton.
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
        """The levels the menu offers ``model``: empty for a model it doesn't list, or whose levels it doesn't know."""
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
