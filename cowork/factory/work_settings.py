"""The person's two Factory settings on Settings › Factory › Work, kept in the sidecar's user settings.

"Suggest each agent's picks" is on until the person turns it off. With it on, a hand-off's next-agent ask opens on
the picks the agent that hands off suggests, and a plan ask on the effort and Ultracode the plan suggests
(``cowork.factory.suggested_picks``). With it off, the sidecar drops each of those suggestions
where it arrives. It still stores the project coordinator's suggestions for work items and to-dos, but the window shows
none and a start records none (``cowork.factory.coordinator_suggestions``).

"Mode for new work items" is Manual until the person picks Auto. Auto starts each new work item and coordinator in
Auto, whatever its kind's row or its project's last pick says. With Manual, those two decide
(``cowork.factory.kind_of_work.starting_mode``).

Each is set only from the window: the Work routes (``cowork.factory.work_settings_routes``) and the settings
routes that write any user setting (``cowork.api.v1.endpoints.settings``) both take the window's proof, so an
agent that holds the bearer token can turn neither on. A setting counts only once it is saved: a line in a ``.env``
file or the environment, which any program of the person's can write, sets neither. Such a program can still write
the database file itself, which holds the saved rows, so the proof guards the routes and not the file.
"""

import logging

from pydantic import BaseModel, ConfigDict, ValidationError
from sqlmodel import Session

from cowork.common.settings.user_settings import UserSettings
from cowork.db.scoped import ScopedSession
from cowork.factory.caller import caller_scope
from cowork.factory.work_item_contracts import WorkItemMode
from cowork.services.settings import unit_setting_service

logger = logging.getLogger(__name__)

SUGGEST_PICKS_SETTING = "factory_suggest_picks"
NEW_WORK_ITEM_MODE_SETTING = "factory_new_work_item_mode"


class FactoryWorkSettings(BaseModel):
    """The body and answer of the settings' routes. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(extra="forbid", strict=True)

    suggest_picks: bool
    new_work_item_mode: WorkItemMode


def read_work_settings(session: ScopedSession) -> FactoryWorkSettings:
    """The two saved rows, each with its field's default where none is saved. Nothing else is read, so neither a line in
    the environment or a .env file nor another setting's secret the key can't open changes or fails this read."""
    service = unit_setting_service(session)

    def saved(name: str) -> str | bool:
        value = service.stored_value(name)
        return UserSettings.model_fields[name].default if value is None else value

    # A row holds text, such as "True", which the strict model takes only here.
    return FactoryWorkSettings.model_validate({
        "suggest_picks": saved(SUGGEST_PICKS_SETTING), "new_work_item_mode": saved(NEW_WORK_ITEM_MODE_SETTING),
    }, strict=False)


def write_work_settings(session: ScopedSession, *, settings: FactoryWorkSettings) -> FactoryWorkSettings:
    """Write both settings in one commit (``SettingService.save_all``), so a write that fails leaves both as they
    were."""
    unit_setting_service(session).save_all({
        SUGGEST_PICKS_SETTING: str(settings.suggest_picks), NEW_WORK_ITEM_MODE_SETTING: settings.new_work_item_mode,
    })
    return read_work_settings(session)


def work_settings_in_transaction(*, session: Session) -> FactoryWorkSettings:
    """The person's two settings, read in the caller's Factory transaction."""
    return read_work_settings(ScopedSession(session, caller_scope()))


def _accepted_work_settings(*, session: Session) -> FactoryWorkSettings | None:
    """The person's two settings, or None when a stored value is one they refuse. The log names the error's type and
    not the value. A read the database fails still raises."""
    try:
        return work_settings_in_transaction(session=session)
    except ValidationError as error:
        logger.warning(
            "The person's Factory work settings can't be read, so a new work item takes its Mode as in Manual and no "
            "suggested pick is recorded",
            extra={"error_type": type(error).__name__},
        )
        return None


def new_work_item_mode_in_transaction(*, session: Session) -> WorkItemMode:
    """The person's mode for new work items, read in the caller's Factory transaction. A stored value the
    settings refuse counts as Manual, so it neither stops a Start nor turns Auto on."""
    settings = _accepted_work_settings(session=session)
    return "manual" if settings is None else settings.new_work_item_mode


def keeps_suggestions_in_transaction(*, session: Session) -> bool:
    """Whether "Suggest each agent's picks" is on, read in the caller's Factory transaction. A stored value the
    settings refuse counts as off, so a start records no suggestion, as the window then shows none."""
    settings = _accepted_work_settings(session=session)
    return settings is not None and settings.suggest_picks
