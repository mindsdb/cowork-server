"""The window's routes for the person's Factory settings (``cowork.factory.work_settings``): the two on Settings ›
Factory › Work, and the remembered "Ask in the Inbox for this agent" for Claude Code."""

from fastapi import APIRouter, Depends

from cowork.api.v1.endpoints.guards import require_single_user
from cowork.api.v1.permissions import WindowProof, require
from cowork.db.scoped import LOCAL_SCOPE
from cowork.db.units import run_db
from cowork.factory.contract import FACTORY_CLAUDE_ASK_FIRST_PATH, FACTORY_WORK_SETTINGS_PATH
from cowork.factory.launch_routes import factory_route
from cowork.factory.work_settings import (
    FactoryClaudeAskFirst,
    FactoryWorkSettings,
    read_claude_ask_first,
    read_work_settings,
    write_claude_ask_first,
    write_work_settings,
)

router = APIRouter()


@router.get(
    factory_route(FACTORY_WORK_SETTINGS_PATH), dependencies=[Depends(require_single_user)],
    response_model=FactoryWorkSettings,
)
async def get_work_settings() -> FactoryWorkSettings:
    """Suggestions on and Manual when nothing is stored."""
    return await run_db(read_work_settings, scope=LOCAL_SCOPE)


@router.put(
    factory_route(FACTORY_WORK_SETTINGS_PATH),
    dependencies=[Depends(require(WindowProof)), Depends(require_single_user)],
    response_model=FactoryWorkSettings,
)
async def put_work_settings(body: FactoryWorkSettings) -> FactoryWorkSettings:
    return await run_db(lambda session: write_work_settings(session, settings=body), scope=LOCAL_SCOPE)


@router.get(
    factory_route(FACTORY_CLAUDE_ASK_FIRST_PATH), dependencies=[Depends(require_single_user)],
    response_model=FactoryClaudeAskFirst,
)
async def get_claude_ask_first() -> FactoryClaudeAskFirst:
    """On when nothing is stored."""
    return await run_db(read_claude_ask_first, scope=LOCAL_SCOPE)


@router.put(
    factory_route(FACTORY_CLAUDE_ASK_FIRST_PATH),
    dependencies=[Depends(require(WindowProof)), Depends(require_single_user)],
    response_model=FactoryClaudeAskFirst,
)
async def put_claude_ask_first(body: FactoryClaudeAskFirst) -> FactoryClaudeAskFirst:
    return await run_db(lambda session: write_claude_ask_first(session, setting=body), scope=LOCAL_SCOPE)
