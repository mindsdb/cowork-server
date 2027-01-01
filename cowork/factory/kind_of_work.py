"""Shipped picks and the opening that the Start box shows for a kind of work."""

import logging
import re
from collections.abc import Sequence
from functools import cached_property
from typing import get_args
from uuid import UUID, uuid4

from pydantic import ValidationError
from sqlalchemy import or_
from sqlmodel import Session, col, select

from cowork.coding.project_models import canonical_model_id
from cowork.coding.reasoning import advertised_levels
from cowork.common.settings.user_settings import Provider, inference_api_key_str
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.ask_records import Harness
from cowork.factory.contract import (
    CLAUDE_MODEL_ALIASES, MODEL_ID_PATTERN, ClaudeStartEffort, CodexEffort, LaunchMode, StartHarness, start_launch_mode,
)
from cowork.factory.events import HarnessPick
from cowork.factory.kind_pick_contract import (
    CODEX_START_EFFORTS, DefaultFamily, KindOfWorkPick, KindPickWrite, RecommendedPick, ResolvedKindPick, StartPrefill,
)
from cowork.factory.model_menu import FactoryModelMenu, model_levels, model_menu_in_transaction, resolve_claude_alias
from cowork.factory.models import KindOfWorkRow, KindOfWorkSeedRow, UserDefaultPickRow
from cowork.factory.project_modes import remembered_mode
from cowork.factory.work_item_contracts import WorkItemMode, WorkKind
from cowork.factory.work_settings import new_work_item_mode_in_transaction
from cowork.factory.write_path import write_transaction
from cowork.services.projects import ProjectService
from cowork.services.providers import cached_minds_models
from cowork.services.settings import SettingService

logger = logging.getLogger(__name__)

#: The default-pick family each harness's start reads. Mirrored in cowork's
#: DEFAULT_FAMILY (src/shared/factory-contract.ts).
_DEFAULT_FAMILY: dict[Harness, DefaultFamily] = {
    "claude_code": "claude_code", "codex_engine": "codex", "codex_tab": "codex_tab", "anton": "anton",
}


_OPUS = "opus"
_SONNET = "sonnet"
_ANTON_SONNET = "claude-sonnet-5-5"
#: MindsHub's id for the model the Codex engine's shipped rows run.
_ENGINE_SOL = "gpt-sol-6-1"
#: The same model under the id the user's own Codex lists it by.
_CODEX_TAB_SOL = "gpt-6.1-sol"


def _claude(model: str, effort: str, *, auto: bool = False, ultracode: bool = False) -> HarnessPick:
    return HarnessPick(harness="claude_code", launch_mode="own_login", model=model, effort=effort,
                       mode="auto" if auto else "manual", ultracode=ultracode)


def _codex(effort: str, *, auto: bool = False) -> HarnessPick:
    return HarnessPick(harness="codex_engine", model=_ENGINE_SOL, effort=effort, mode="auto" if auto else "manual")


SHIPPED_PICKS: dict[WorkKind, HarnessPick] = {
    "feature": _claude(_OPUS, "high"),
    "small_fix": _claude(_SONNET, "medium"),
    "debug": _claude(_OPUS, "xhigh"),
    "pr_review": _codex("high"),
    "pr_fix": _claude(_OPUS, "high"),
    "refactor": _claude(_OPUS, "high"),
    "tests": _codex("medium", auto=True),
    "docs": _claude(_SONNET, "low", auto=True),
    "dependency_update": _codex("low", auto=True),
    "security": _claude(_OPUS, "max"),
    "ops": _claude(_SONNET, "medium"),
    "architecture": _claude(_OPUS, "xhigh", ultracode=True),
    "general": HarnessPick(harness="anton", model=_ANTON_SONNET, effort="medium", mode="manual"),
}

#: The model and effort each harness recommends, which a start opens on when no kind's row, Code Project default or
#: saved default pick fills them (``resolve_start_prefill``). Both Claude paths read the ``claude_code`` line, as
#: they read one saved default.
RECOMMENDED_PICKS: dict[Harness, RecommendedPick] = {
    "claude_code": RecommendedPick(model=_OPUS, effort="high"),
    "codex_engine": RecommendedPick(model=_ENGINE_SOL, effort="medium"),
    "codex_tab": RecommendedPick(model=_CODEX_TAB_SOL, effort="medium"),
    "anton": RecommendedPick(model=_ANTON_SONNET, effort="medium"),
}


def seed_kind_of_work(*, db_uri: str, owner: str) -> None:
    """One transaction installs this user's rows and records that they received them."""
    with write_transaction(db_uri=db_uri) as session:
        _ensure_seed(session=session, owner=owner)


def _ensure_seed(*, session: Session, owner: str) -> None:
    """Install the shipped row of each kind this owner hasn't received yet, once: a row the owner removed stays
    removed, and a kind Factory adds later arrives at the owner's next read."""
    seed = session.get(KindOfWorkSeedRow, owner)
    if seed is None:
        seed = KindOfWorkSeedRow(owner_user_id=owner)
        session.add(seed)
    received = set(seed.kinds)
    missing = [kind for kind in SHIPPED_PICKS if kind not in received]
    if not missing:
        return
    held = set(session.exec(select(KindOfWorkRow.work_kind).where(
        KindOfWorkRow.owner_user_id == owner, col(KindOfWorkRow.project_id).is_(None),
    )))
    for kind in missing:
        if kind not in held:
            session.add(KindOfWorkRow(id=str(uuid4()), owner_user_id=owner, work_kind=kind, **SHIPPED_PICKS[kind].model_dump()))
    # A new list, so the JSON column records the change.
    seed.kinds = [*seed.kinds, *missing]


def kind_row_for_edit(
    *, session: Session, owner: str, project_id: UUID | None, work_kind: WorkKind,
) -> KindOfWorkRow | None:
    """Find only the row the editor selected, including on an owner's first write."""
    if project_id is not None:
        ProjectService(ScopedSession(session, LOCAL_SCOPE)).get_project(project_id)
    _ensure_seed(session=session, owner=owner)
    return session.exec(select(KindOfWorkRow).where(
        KindOfWorkRow.owner_user_id == owner,
        KindOfWorkRow.project_id == (str(project_id) if project_id else None),
        KindOfWorkRow.work_kind == work_kind,
    )).one_or_none()


def _kind_pick(
    *, row: KindOfWorkRow, menu: FactoryModelMenu | None, claude_launch_mode: LaunchMode | None = None,
) -> KindOfWorkPick:
    """Resolve for the path the agent will take, keeping the configured sign-in for Auto's checks."""
    pick = KindOfWorkPick.model_validate(row, from_attributes=True)
    if pick.harness == "claude_code" and pick.launch_mode and pick.model:
        model = resolve_claude_alias(menu=menu, launch_mode=claude_launch_mode or pick.launch_mode, model=pick.model)
        if model != pick.model:
            return pick.model_copy(update={"model": model, "model_alias": pick.model})
    return pick


def save_kind_of_work(
    *, session: Session, owner: str, project_id: UUID | None, work_kind: WorkKind, pick: KindPickWrite | HarnessPick,
) -> KindOfWorkPick:
    row = kind_row_for_edit(session=session, owner=owner, project_id=project_id, work_kind=work_kind)
    menu = model_menu_in_transaction(session=session, owner=owner)
    if pick.harness == "claude_code" and pick.launch_mode and pick.model:
        # Settings sends the whole displayed row even for an effort change. A new override starts on the personal row.
        previous = row
        if previous is None and project_id is not None:
            previous = kind_row_for_edit(session=session, owner=owner, project_id=None, work_kind=work_kind)
        if previous and previous.harness == "claude_code" and previous.model in CLAUDE_MODEL_ALIASES:
            # On a sign-in switch the window may still show the old path's release.
            paths = {pick.launch_mode, previous.launch_mode}
            if any(path and pick.model == resolve_claude_alias(menu=menu, launch_mode=path, model=previous.model)
                   for path in paths):
                pick = pick.model_copy(update={"model": previous.model})
    if row is None:
        row = KindOfWorkRow(id=str(uuid4()), owner_user_id=owner, project_id=str(project_id) if project_id else None,
                            work_kind=work_kind, **pick.model_dump())
        session.add(row)
    else:
        row.sqlmodel_update(pick.model_dump())
    return _kind_pick(row=row, menu=menu)


def list_kind_of_work(
    *, session: Session, owner: str, project_id: str | None, work_kind: WorkKind | None = None,
    claude_launch_mode: LaunchMode | None = None,
) -> list[KindOfWorkPick]:
    """List user rows before this project's overrides, within a single snapshot."""
    scope = col(KindOfWorkRow.project_id)
    query = select(KindOfWorkRow).where(
        KindOfWorkRow.owner_user_id == owner, or_(scope.is_(None), scope == project_id),
    )
    if work_kind is not None:
        query = query.where(KindOfWorkRow.work_kind == work_kind)
    rows = session.exec(query.order_by(scope.is_not(None), KindOfWorkRow.work_kind))
    menu = model_menu_in_transaction(session=session, owner=owner)
    picks = []
    for row in rows:
        try:
            picks.append(_kind_pick(row=row, menu=menu, claude_launch_mode=claude_launch_mode))
        except ValidationError as error:
            fields = ", ".join(".".join(map(str, issue["loc"])) for issue in error.errors(include_input=False))
            logger.warning("Skipping invalid kind-of-work row %s (fields: %s)", row.id, fields)
    return picks


def starting_mode(
    *, session: Session, owner: str, project_id: str | None, work_kind: WorkKind | None,
) -> WorkItemMode:
    """The mode a new work item starts in. A Claude Code coordinator holds no work item, so its launch reads the mode
    here too, with no kind (``launches.coordinator_go_pick``).

    The person's mode for new work items set to Auto wins, so a pick of Manual in the Start box then counts for its
    own work item only. Else it is the Mode the Start box last picked in the project
    (``project_modes.remembered_mode``), else its kind's row's, the project's row over the user's, else Manual. A
    setting the app refuses counts as Manual (``work_settings.new_work_item_mode_in_transaction``). ``project_id`` is
    a Project's id as text: ``start_box.start_work_item`` and ``kind_of_work_routes.start_prefill`` write it from
    their request's UUID."""
    if new_work_item_mode_in_transaction(session=session) == "auto":
        return "auto"
    remembered = None if project_id is None else remembered_mode(session=session, project_id=UUID(project_id))
    if remembered is not None:
        return remembered
    rows = [] if work_kind is None else list_kind_of_work(
        session=session, owner=owner, project_id=project_id, work_kind=work_kind,
    )
    return rows[-1].mode if rows else "manual"


class EngineStartEfforts:
    """The Codex engine efforts Settings can save and Start can use in this transaction."""

    def __init__(self, session: Session) -> None:
        self.session = session

    @cached_property
    def _catalog(self):
        settings = SettingService(self.session, LOCAL_SCOPE).load()
        levels = cached_minds_models(settings.minds_url, api_key=inference_api_key_str(settings, Provider.MINDS_CLOUD))
        return settings.coding_agent_model, levels

    def offers(self, model: str | None, effort: str | None) -> bool:
        if effort is None:
            return True
        if effort not in CODEX_START_EFFORTS:
            return False
        default_model, levels = self._catalog
        offered = advertised_levels(canonical_model_id(model or default_model), levels)
        if offered is None:
            # Keep older picks usable offline. Max and Ultra require an advertised level.
            return effort not in {"max", "ultra"}
        return effort in offered


def _usable_pick(pick: HarnessPick, engine_efforts: EngineStartEfforts) -> bool:
    if pick.model is not None and re.fullmatch(MODEL_ID_PATTERN, pick.model) is None:
        return False
    if pick.harness == "claude_code":
        return pick.launch_mode in ("own_login", "mindshub") and (pick.effort is None or pick.effort in get_args(ClaudeStartEffort))
    if pick.harness == "codex_engine" and not engine_efforts.offers(pick.model, pick.effort):
        return False
    if pick.harness == "codex_tab" and pick.effort is not None and pick.effort not in get_args(CodexEffort):
        return False
    return pick.launch_mode is None and not pick.ultracode


def _menu_offers_model_at_effort(*, session: Session, owner: str, harness: Harness, model: str, effort: str) -> bool:
    """Whether a start on ``harness`` can pick ``model`` at ``effort``. When the newest model menu the window named
    is that harness's, the menu must list the model and offer it the effort. With no menu known, or with another
    harness's, the effort must be among the harness's own levels for the model (``model_menu.model_levels``)."""
    if harness == "claude_code" and model in CLAUDE_MODEL_ALIASES:
        return effort in get_args(ClaudeStartEffort)

    menu = model_menu_in_transaction(session=session, owner=owner)
    if menu is not None and menu.harness == harness and model not in menu.ids:
        return False
    return effort in model_levels(session=session, menu=menu, harness=harness, model=model)


def startable_pick(*, session: Session, pick: HarnessPick) -> bool:
    """Whether a Start can launch ``pick`` now: a harness a Start launches, with a model, effort, launch mode and
    Ultracode that harness takes, as ``resolve_start_prefill`` checks each source's pick."""
    return pick.harness in get_args(StartHarness) and _usable_pick(pick, EngineStartEfforts(session))


def personal_kind_behind_override(*, session: Session, owner: str, project_id: str, work_kind: WorkKind) -> bool:
    """Whether Settings would show an unusable project override over the effective personal row.

    Resolve against the rows Settings can open now. This also works for asks saved before the link existed.
    """
    rows = list_kind_of_work(session=session, owner=owner, project_id=project_id, work_kind=work_kind)
    if len(rows) != 2:
        return False
    personal, override = rows  # list_kind_of_work orders each kind's personal row first.
    efforts = EngineStartEfforts(session)
    return not _usable_pick(override, efforts) and _usable_pick(personal, efforts)


def resolve_start_prefill(
    *, session: Session, owner: str, project_id: str | None, work_kind: WorkKind | None, mode: WorkItemMode,
    harness: Harness | None = None, supported_harnesses: Sequence[Harness] = get_args(StartHarness),
    user_default: HarnessPick | None = None, fallback_harness: Harness | None = None,
    record_handoff_scope: bool = False, claude_launch_mode: LaunchMode | None = None,
) -> StartPrefill:
    """Choose the first launchable pick. A harness selection narrows every source to that harness. With no kind of
    work, the kind-of-work table is skipped, since its read with no kind returns every kind's rows.

    Below the kind's row, the Code Project's default and the saved default pick, a start opens on the harness's
    recommended pick (``RECOMMENDED_PICKS``) when the harness's model menu lists its model and the model takes
    that effort. A saved default line with nothing picked is the person's choice of the harness's own model and
    effort, so it opens on those, as does a recommendation the harness can't take.

    ``mode`` is the work item's mode at this start, which the pick reports whatever its source: for a new work
    item the mode it starts in (``starting_mode``), and for one that exists its own mode. No Start picks it."""
    if not supported_harnesses or (harness is not None and harness not in supported_harnesses):
        raise ValueError("This Start box cannot launch the selected harness")
    engine_efforts = EngineStartEfforts(session)

    def available(pick: HarnessPick) -> bool:
        if pick.harness not in supported_harnesses or (harness is not None and harness != pick.harness):
            return False
        return _usable_pick(pick, engine_efforts)

    rows = [] if work_kind is None else list_kind_of_work(
        session=session, owner=owner, project_id=project_id, work_kind=work_kind,
        claude_launch_mode=claude_launch_mode,
    )
    for row in reversed(rows):
        if available(row):
            fields = {**row.model_dump(), "mode": mode}
            if record_handoff_scope:
                pick = ResolvedKindPick(**fields, personal_row_behind_override=row.project_id is None and len(rows) == 2)
            else:
                pick = HarnessPick.model_validate(fields)
            return StartPrefill(prefill=pick, prefill_source="kind_of_work_table", model_alias=row.model_alias)

    default = user_default if user_default is not None and available(user_default) else None
    if fallback_harness not in supported_harnesses:
        # Without an available hand-off harness, use the first family shown in Settings.
        fallback_harness = min(supported_harnesses, key=lambda item: get_args(DefaultFamily).index(_DEFAULT_FAMILY[item]))
    selected = harness or (default.harness if default else fallback_harness)
    if selected == "codex_engine" and project_id is not None:
        project = ProjectService(ScopedSession(session, LOCAL_SCOPE)).get_project(UUID(project_id))
        # Unset SQL columns must fall through. Code mode's serialization supplies a model even for NULL.
        # A Code Project can carry a legacy alias or a model ID outside the Start request's grammar.
        model = canonical_model_id(project.code_default_model) if project.code_default_model else None
        if model is not None and re.fullmatch(MODEL_ID_PATTERN, model) is None:
            model = None
        effort = project.code_default_reasoning_effort
        if not engine_efforts.offers(model, effort):
            effort = None
        if model is not None or effort is not None:
            pick = HarnessPick(harness=selected, model=model, effort=effort, mode=mode)
            return StartPrefill(prefill=pick, prefill_source="project_default")
    launch_mode = claude_launch_mode if selected == "claude_code" and claude_launch_mode else start_launch_mode(harness=selected)
    keeps_harness_defaults = False
    if default is None:
        stored = session.get(UserDefaultPickRow, (owner, _DEFAULT_FAMILY[selected]))
        if stored is not None and (stored.model is not None or stored.effort is not None or stored.ultracode):
            candidate = HarnessPick(harness=selected, launch_mode=launch_mode,
                                    model=stored.model, effort=stored.effort, ultracode=stored.ultracode, mode=mode)
            if available(candidate):
                default = candidate
        else:
            keeps_harness_defaults = stored is not None
    if default is not None:
        original_model = default.model
        if default.harness == "claude_code" and default.launch_mode and default.model:
            model = resolve_claude_alias(menu=model_menu_in_transaction(session=session, owner=owner),
                                         launch_mode=default.launch_mode, model=default.model)
            default = default.model_copy(update={"model": model})
        return StartPrefill(prefill=default.model_copy(update={"mode": mode}), prefill_source="user_default",
                            model_alias=original_model if original_model != default.model else None)
    if not keeps_harness_defaults:
        recommended = RECOMMENDED_PICKS[selected]
        model = recommended.model
        if selected == "claude_code" and launch_mode:
            model = resolve_claude_alias(menu=model_menu_in_transaction(session=session, owner=owner),
                                         launch_mode=launch_mode, model=model)
        pick = HarnessPick(harness=selected, launch_mode=launch_mode, mode=mode, model=model, effort=recommended.effort)
        if available(pick) and _menu_offers_model_at_effort(
            session=session, owner=owner, harness=selected, model=model, effort=recommended.effort,
        ):
            return StartPrefill(prefill=pick, prefill_source="recommended",
                                model_alias=recommended.model if model != recommended.model else None)
    pick = HarnessPick(harness=selected, launch_mode=launch_mode, mode=mode)
    return StartPrefill(prefill=pick, prefill_source="harness_default")
