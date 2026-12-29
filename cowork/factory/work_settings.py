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
file or the environment, which any program of the person's can write, sets neither.
"""

from pydantic import BaseModel, ConfigDict
from sqlmodel import Session

from cowork.common.settings.user_settings import UserSettings
from cowork.db.scoped import ScopedSession
from cowork.factory.caller import caller_scope
from cowork.factory.work_item_contracts import WorkItemMode
from cowork.services.settings import unit_setting_service

SUGGEST_PICKS_SETTING = "factory_suggest_picks"
NEW_WORK_ITEM_MODE_SETTING = "factory_new_work_item_mode"


class FactoryWorkSettings(BaseModel):
    """The body and answer of the settings' routes. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(extra="forbid", strict=True)

    suggest_picks: bool
    new_work_item_mode: WorkItemMode


def read_work_settings(session: ScopedSession) -> FactoryWorkSettings:
    # Reads these two rows alone, as the branch prefix reads its own, so another setting's secret the key can't
    # open never fails this read.
    service = unit_setting_service(session)
    rows = {name: service.get_setting(name) for name in (SUGGEST_PICKS_SETTING, NEW_WORK_ITEM_MODE_SETTING)}
    # With no row saved, ``get_setting`` answers from the environment and the .env files, so the field's own default
    # stands in.
    stored = UserSettings.model_validate({
        name: row.value if row.is_set else UserSettings.model_fields[name].default for name, row in rows.items()
    })
    return FactoryWorkSettings(
        suggest_picks=stored.factory_suggest_picks, new_work_item_mode=stored.factory_new_work_item_mode,
    )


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

