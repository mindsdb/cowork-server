"""The model ids the default harness's model menu lists, as the window last named them.

The window names the default harness's id and the model ids its menu lists whenever that menu loads or changes
(``PUT FACTORY_MODEL_MENU_PATH``, ``cowork.factory.start_routes``). The sidecar has no model catalog of its own: it keeps
the newest list per user and store in memory, so a restart forgets it until the window names it again. The coordinator's
``work_item_suggest`` refuses a model outside that list, and any model while no list is known
(``cowork.factory.coordinator_suggestions``).
"""

import threading

from pydantic import BaseModel, ConfigDict, Field

from cowork.factory.contract import ModelId, StartHarness

#: The most model ids one menu names.
MODEL_MENU_MAX_MODELS = 200


class FactoryModelMenu(BaseModel):
    """The PUT's body. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(extra="forbid", strict=True)

    #: The default harness, as the Start box names it: the first harness it can launch, in the order Claude Code,
    #: Codex, Anton.
    harness: StartHarness
    #: The model ids the harness's model menu lists, in the menu's order.
    models: list[ModelId] = Field(max_length=MODEL_MENU_MAX_MODELS)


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
