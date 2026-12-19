"""The person's Factory settings kept in the sidecar's user settings: two on Settings › Factory › Work, and the
remembered "Ask in the Inbox for this agent" for Claude Code.

"Suggest each agent's picks" is on until the person turns it off. With it on, a hand-off's next-agent ask opens on
the picks the agent that hands off suggests, and a plan ask on the effort and Ultracode the plan suggests
(``cowork.factory.suggested_picks``). With it off, the sidecar drops each of those suggestions
where it arrives. It still stores the project coordinator's suggestions for work items and to-dos, but the window shows
none and a start records none (``cowork.factory.coordinator_suggestions``).

"Mode for new work items" is Manual until the person picks Auto. A work item started with no kind of work starts
in it (``cowork.factory.kind_of_work.starting_mode``).

"Ask in the Inbox for this agent" is on for Claude Code until the person turns it off on a start card. Each Claude
Code start card, and the Start box, read it, so a click on one card holds for every later Claude Code agent. Its own
route stores it alone, so a save of the Work settings never writes back a value a card changed meanwhile.

Each is set only from the window: the Work routes (``cowork.factory.work_settings_routes``) and the settings
routes that write any user setting (``cowork.api.v1.endpoints.settings``) both take the window's proof, so an
agent that holds the bearer token can turn neither on.
"""

from pydantic import BaseModel, ConfigDict
from sqlmodel import Session

from cowork.common.settings.user_settings import UserSettings
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.work_item_contracts import WorkItemMode
from cowork.services.settings import unit_setting_service

SUGGEST_PICKS_SETTING = "factory_suggest_picks"
NEW_WORK_ITEM_MODE_SETTING = "factory_new_work_item_mode"
CLAUDE_ASK_FIRST_SETTING = "factory_claude_ask_first"


class FactoryWorkSettings(BaseModel):
    """The body and answer of the settings' routes. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(extra="forbid", strict=True)

    suggest_picks: bool
    new_work_item_mode: WorkItemMode


def read_work_settings(session: ScopedSession) -> FactoryWorkSettings:
    # Reads these two rows alone, as the branch prefix reads its own, so another setting's secret the key can't
    # open never fails this read.
    service = unit_setting_service(session)
    stored = UserSettings.model_validate({
        name: service.get_setting(name).value for name in (SUGGEST_PICKS_SETTING, NEW_WORK_ITEM_MODE_SETTING)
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
    return read_work_settings(ScopedSession(session, LOCAL_SCOPE))


class FactoryClaudeAskFirst(BaseModel):
    """The body and answer of the remembered "Ask in the Inbox for this agent" routes. Mirrored in cowork's
    src/shared/factory-contract.ts."""

    model_config = ConfigDict(extra="forbid", strict=True)

    on: bool


def read_claude_ask_first(session: ScopedSession) -> FactoryClaudeAskFirst:
    """On when nothing is stored. Reads this row alone, as ``read_work_settings`` reads its own."""
    stored = UserSettings.model_validate({
        CLAUDE_ASK_FIRST_SETTING: unit_setting_service(session).get_setting(CLAUDE_ASK_FIRST_SETTING).value,
    })
    return FactoryClaudeAskFirst(on=stored.factory_claude_ask_first)


def write_claude_ask_first(session: ScopedSession, *, setting: FactoryClaudeAskFirst) -> FactoryClaudeAskFirst:
    unit_setting_service(session).save_all({CLAUDE_ASK_FIRST_SETTING: str(setting.on)})
    return read_claude_ask_first(session)
