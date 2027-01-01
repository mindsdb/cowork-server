"""The go check and its failure path, for a hosted tab or a Codex engine session.

For a hosted tab, Claude Code's or Codex's (``codex_tab``), desktop main asks
``use_go`` whether a next-agent ask's go is recorded and unused, and launches
only on its yes. For a Codex
engine session, ``engine_launch.launch_engine`` runs the same check through
``approved_launch`` and ``use_go_in_transaction`` before the engine task
starts. The yes is one write: it marks the go used for the new session, joins
the session to the work item and saves the exact start line there, and
appends ``session.launching``. A hand-off's yes in a hosted tab reserves the
click instead, and its work item advances when desktop main registers the
spawned process (``hosted_tabs.record_spawned``). The project's coordinator
works on no work item and runs in a hosted tab, so its yes joins none.
For a hosted tab, desktop main then registers the session's tokens against
that event's ``seq``.

When a step after the yes fails, ``fail_launch`` ends that launch with
``session.ended`` and reopens the ask for a fresh click. Desktop main calls
it for a hosted tab through the launch-failed route, and
``engine_launch`` calls it with harness ``codex_engine`` when a Codex task
fails to start. The work item keeps the join, and a retried go on an
in-progress work item joins again and saves its start line under the same
launch id. A failed coordinator launch withdraws its ask instead, since the
coordinator's start card opens a fresh one on each Start.
"""

import json
import logging
import os
import sys
import time
from collections.abc import Collection, Sequence
from contextlib import ExitStack
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Literal, NamedTuple, TypedDict, get_args
from urllib.parse import quote

from sqlmodel import Session, col, select

from cowork.coding.skill_layers import (
    BUNDLE_FILE,
    EXHAUSTED_ERRNOS,
    ManagedLayer,
    SkillBundle,
    SkillLayers,
    SkillUnavailable,
    bundle_plugin_skills,
    log_skill_unavailable,
    pinned_manifest,
    verified_plugin_page,
)
from cowork.coding.skill_library import SkillLibraryService
from cowork.coding.skill_runtime import (
    FactorySkillGraph, SkillReader, SkillRuntimeResolver, remove_skill_snapshot, resolve_factory_graph, stage_skills,
)
from cowork.common.paths import cowork_home, desktop_coding_root
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession, tenant_scope_required
from cowork.factory.ask_broker import finish_in_transaction, get_ask_broker, reopen_launch_ask, withdraw_in_transaction
from cowork.factory.ask_records import Harness, Proposal, proposal_of
from cowork.factory.auto_mode import (
    GO_MODE_CHANGED, GO_OWN_LOGIN_CHANGED, GO_WORK_ITEM_CLOSED, GO_WORK_ITEM_MODE_CHANGED,
    log_auto_not_started_in_transaction,
)
from cowork.factory.contract import (
    COORDINATOR_RUNNING,
    ClaudeTrust,
    ERROR_SKILL_CHAIN_HEADER,
    ERROR_SKILL_HEADER,
    ERROR_SKILL_LAYER_HEADER,
    ERROR_SKILL_SOURCE_HEADER,
    EXTRA_FOLDER_UNAVAILABLE,
    GO_CHECK_BUDGET_SECONDS,
    HOSTED_HARNESSES,
    PLUGIN_SKILLS_MAX,
    GoCheckAnswer,
    GoCheckRequest,
    GoRefusal,
    LaunchFailedReason,
    LaunchMode,
    PluginSkill,
    SideloadAnswer,
    StartHarness,
    supports_launch_mode,
)
from cowork.factory.coordinator import CoordinatorProject, coordinator_project
from cowork.factory.coordinator_successors import AbandonedReplacement, replacement_reservation
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import (
    HarnessPick,
    PrefillSource,
    ReasonData,
    SessionEnded,
    SessionLaunching,
    SessionLaunchingData,
    StartedBy,
    SuggestedModelEffort,
)
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.first_start import (
    claude_permission, first_agent, first_start_row, is_original_opening, reopen_for_kind,
)
from cowork.factory.go_records import (
    CODEX_HARNESSES, GO_DECISION, GoPick, auto_may_start, auto_needs_click, codex_asks_first, engine_go_holds,
    recorded_pick,
)
from cowork.factory.hook_listener import install_mcp_shim
from cowork.factory.kind_of_work import resolve_start_prefill, starting_mode
from cowork.factory.kind_pick_contract import StartPrefill
from cowork.factory.launch_frame import factory_frame, names_split_part, with_frame
from cowork.factory.launch_memory import FactoryLaunchMemory, memory_project_path
from cowork.factory.library import (
    AfterResponse, agent_images_folder, create_project_pages_in_transaction, publish_new_pages_after,
    publish_pending_page,
)
from cowork.factory.message_sessions import message_sessions_instruction, project_message_sessions
from cowork.factory.models import AskRow, FactoryEventRow, FactoryHostedExit, FactoryHostedTab, FactoryLaunchCancellation, FactorySessionRow
from cowork.factory.repository_memory import work_item_repository_tiers
from cowork.factory.notifier import notifier_for
from cowork.factory.other_stores import other_stores_library_folders
from cowork.factory.otlp_store import skill_switches
from cowork.factory.claude_trust import launch_claude_trust
from cowork.factory.project_extra_folders import go_extra_folders
from cowork.factory.records import launch_pick
from cowork.factory.session_launches import (
    active_agent_launch_in_transaction,
    last_launch_state_in_transaction,
    taken_launch_names,
)
from cowork.factory.shared_context import shared_context_instruction
from cowork.factory.standards import desktop_library_folders, effective_memory_folder, launch_standards, with_standards
from cowork.factory.start_box import (
    NotStarted,
    coordinator_proposal_starts,
    first_agent_may_start,
    go_item_closed,
    notify_proposer_in_transaction,
)
from cowork.factory.stage_steps import StageStep, stage_steps as resolved_stage_steps, stage_steps_instruction
from cowork.factory.starter_skills import AGENT_SKILLS, launch_skills_instruction
from cowork.factory.team_guidance import (
    NO_TEAM_GUIDANCE, TeamGuidance, TeamSourcesUnreadable, desktop_skill_library, read_team_guidance, team_bindings,
    team_layer_sources,
)
from cowork.factory.work_item_contracts import FlowAgent, WorkItem, WorkKind, makes_branch, short_work_item_id
from cowork.factory.work_item_repositories import WorkItemProjectNotFound, local_project_in_transaction
from cowork.factory.work_items import (
    SessionAlreadyJoined,
    WorkItemNotFound,
    get_work_item_in_transaction,
    launch_work_item_in_transaction,
    proposal_matches_checkouts,
    restore_failed_handoff,
)
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock
from cowork.managed import managed_folder
from cowork.models.project import Project
from cowork.services.skill_user_settings import off_for_me
from cowork.services.skills import SkillService

logger = logging.getLogger(__name__)


class GoRefused(Exception):
    """The go check's no. ``detail`` is the contract's ``GoRefusal``, a 503's
    ``go_check_late`` or ``anton_start_unconfirmed``, or another code for a
    request desktop main should never send. ``headers`` go on the answer, as
    ``skill_refusal_headers`` for ``skill_unavailable``."""

    def __init__(
        self, *, status_code: int,
        detail: GoRefusal | Literal["session_launched", "work_item_not_found", "go_check_late", "anton_start_unconfirmed"],
        headers: dict[str, str] | None = None,
    ):
        self.status_code = status_code
        self.detail = detail
        self.headers = headers
        super().__init__(detail)


def skill_refusal_headers(*, error: SkillUnavailable) -> dict[str, str]:
    """The headers of a 409 ``skill_unavailable`` that name the refused skill, its layer and, for a team skill, its
    source, each percent-encoded as ``project_extra_folders.refusal_headers`` encodes a folder, because a header
    carries only Latin-1."""
    headers = {ERROR_SKILL_HEADER: quote(error.name, safe=""), ERROR_SKILL_LAYER_HEADER: quote(error.layer, safe="")}
    if error.source_name is not None:
        headers[ERROR_SKILL_SOURCE_HEADER] = quote(error.source_name, safe="")
    return headers


class LaunchNotFound(LookupError):
    """The session has no open launch that a go check made."""


def launch_memory(*, db_uri: str, ask_id: str) -> str:
    """``memory.md``'s memory for a launch from ``ask_id``: the user's global
    ``profile.md`` and ``rules.md``, then the Cowork project's ``rules.md`` and
    ``lessons.md``, then a line naming the work item's repositories and their
    fact counts. Empty when none holds text or the ask is unknown, and global
    only when the ask's project has no row here. The go check adds the user's
    standards and the team's files (``go_team_guidance``) once it knows the
    agent (``use_go_in_transaction``)."""
    with read_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        if row is None:
            return ""
        project_path = memory_project_path(session=db, project_id=row.project_id)
        tiers = work_item_repository_tiers(
            session=db, owner_user_id=row.user_id, project_id=row.project_id, work_item_id=row.work_item_id,
        )
    return FactoryLaunchMemory().compose(project_path=project_path, repositories=tiers)


def go_team_guidance(*, db_uri: str, ask_id: str) -> TeamGuidance:
    """The team's standards and instruction files that ``ask_id``'s project switches on, read before the go's write,
    since the read starts git. None of them for an unknown ask, whose go the go check refuses."""
    with read_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        bindings = team_bindings(session=db, project_id=row.project_id) if row is not None else ()
    return read_team_guidance(bindings=bindings)


def go_memory_folder(*, db_uri: str, ask_id: str, library_folders: Sequence[Path]) -> str | None:
    """The Claude Code memory folder a go on ``ask_id`` takes (``effective_memory_folder``), read and checked before
    the go's write, since the check reads the disk. ``library_folders`` are the ones the go answers. None for an
    unknown ask, whose go the go check refuses."""
    with read_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        if row is None:
            return None
        owner, project_id = row.user_id, row.project_id
    return effective_memory_folder(db_uri=db_uri, owner=owner, project_id=project_id, library_folders=library_folders)


def launch_read_folders(*, db_uri: str, project_id: str) -> list[str]:
    """The folders a hosted tab's launch in ``project_id`` reads and never writes, which its answer carries as
    ``read_folders``: the project's Library ``images/`` (``library.agent_images_folder``), whatever Shared context
    says, or none when that folder can't be granted, which never fails the launch."""
    images = agent_images_folder(db_uri=db_uri, project_id=project_id)
    return [str(images)] if images is not None else []


def go_read_folders(*, db_uri: str, ask_id: str) -> list[str]:
    """``launch_read_folders`` for a go on ``ask_id``'s project, read before the go's write, since it reads and may
    make a folder. None for an unknown ask, whose go the go check refuses."""
    # A go's ask id is one bare name, a uuid with a prefix such as ``start-``, so ``basename`` changes none, and an id
    # it would change names no go's ask. Snyk counts a returned path leaf as a sanitizer, and then treats the row it
    # selects, whose project's Library folder becomes a path, as clean.
    key = os.path.basename(ask_id)
    if key != ask_id:
        return []
    with read_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, key)
        project_id = row.project_id if row is not None else None
        proposal = proposal_of(row=row) if row is not None else None
    if project_id is None:
        return []
    parents = proposal.sub_session.read_folders if proposal is not None and proposal.sub_session is not None else []
    return [*launch_read_folders(db_uri=db_uri, project_id=project_id), *parents]


def factory_skill_layers(*, session: Session, project_id: str) -> SkillLayers:
    """The layers above the built-in for an agent in the Cowork Project ``project_id`` (``project_skill_layers``). A
    Project this store doesn't hold has no name and no team sources, so a skill limited to Projects stays out."""
    try:
        project: Project | None = local_project_in_transaction(session=session, project_id=project_id)
    except WorkItemProjectNotFound:
        project = None
    return project_skill_layers(session=session, project=project)


def project_skill_layers(
    *, session: Session, project: Project | None, library: SkillLibraryService | None = None,
) -> SkillLayers:
    """The layers above the built-in for an agent in ``project`` (``with_project``), or in a new Project when it is
    None (``new_project_skill_layers``)."""
    layers = new_project_skill_layers(session=session)
    if project is None:
        return layers
    return with_project(layers, session=session, project=project, library=library)


def new_project_skill_layers(*, session: Session) -> SkillLayers:
    """The layers above the built-in for an agent in a new Project, which every Project's layers start from
    (``with_project``): the operator's managed skills, less the ones the desktop user turned off for themselves, as
    chat leaves them out, and, where the server serves one desktop user, that user's own skills in Cowork's Skills
    library. Org mode reserves the packaged slugs, so no store of a user's joins there, and has no one person whose
    switches apply. With no Project, only a skill that no ``projects`` limits joins, and no team source does."""
    local = not tenant_scope_required()
    folder = managed_folder()
    off = off_for_me(ScopedSession(session, LOCAL_SCOPE)) if local and folder is not None else frozenset()
    return SkillLayers(
        managed=ManagedLayer.read(root=folder.skills_dir, off=off) if folder is not None else None,
        own=SkillService(LOCAL_SCOPE) if local else None,
    )


def with_project(
    layers: SkillLayers, *, session: Session, project: Project, library: SkillLibraryService | None = None,
) -> SkillLayers:
    """A new Project's ``layers`` (``new_project_skill_layers``) with ``project``'s name, which a skill's ``projects``
    limits it by, as in chat, and, where the server serves one desktop user, the team's Git skill sources switched on
    for ``project`` (``team_layer_sources``, which reads them through ``library``). A read of many Projects builds
    ``layers`` once and passes it to each."""
    return replace(
        layers,
        project_name=project.name,
        team=team_layer_sources(session=session, project=project, library=library)
        if not tenant_scope_required() else (),
    )


def hosted_skill_runtime() -> SkillRuntimeResolver:
    """The resolver over the desktop Code store's skill snapshots (``desktop_skill_library``), where an engine
    agent's bundle goes too."""
    return SkillRuntimeResolver(desktop_skill_library())


def checked_skill_graph(*, work_kind: WorkKind | None, flow_agent: FlowAgent, layers: SkillLayers,
                        harness: Harness) -> FactorySkillGraph:
    graph = resolve_factory_graph(work_kind=work_kind, flow_agent=flow_agent, harness=harness, layers=layers)
    refusal = graph.preview.refusal
    if refusal is not None:
        headers = {ERROR_SKILL_HEADER: quote(refusal.name, safe="")}
        if refusal.chain:
            headers[ERROR_SKILL_CHAIN_HEADER] = quote(json.dumps(refusal.chain, separators=(",", ":")), safe="")
        raise GoRefused(status_code=409, detail=refusal.code, headers=headers)
    return graph


def check_skill_warnings(graph: FactorySkillGraph, acknowledged: str | None) -> None:
    if graph.preview.warning_revision is not None and graph.preview.warning_revision != acknowledged:
        raise GoRefused(status_code=409, detail="skill_warnings_changed")


def hosted_skill_names(bundle: SkillBundle, *, harness: Harness, plugin_enabled: bool | None) -> set[str]:
    if harness == "claude_code" and plugin_enabled is False:
        return set()
    return {entry.name for entry in bundle.skills}


def _hosted_start_lines(
    *, line: str, proposal: Proposal | None, harness: Harness, work_kind: WorkKind | None, flow_agent: FlowAgent,
    role: str, names: set[str], locked: bool,
) -> tuple[str, str | None]:
    """Render the recorded generated head. A user-edited head and everything after the head stay as approved."""
    head = (proposal.start_line_heads or {}).get(harness) if proposal is not None else None
    if harness == "codex_tab" and flow_agent == "coordinator" and proposal is not None:
        head = proposal.start_line
    render = partial(launch_skills_instruction, flow_agent=flow_agent, role=role, work_kind=work_kind,
                     harness=harness, namespace_skill=not locked, generated_head=head)
    if harness != "claude_code":
        return render(line=line, available_names=names), None
    if not head or not line.startswith(head):
        return line, None
    suffix = line[len(head):]
    primary = render(line=head, available_names=names)
    without = render(line=head, available_names=()) if names else primary
    return primary + suffix, without + suffix if without != primary else None


def hosted_prompt_memory(
    *, session: Session, project_id: str, memory: str, harness: Harness, item: WorkItem | None, flow_agent: FlowAgent,
    part_label: str | None, role: str | None, role_available: bool, locked: bool,
    team: TeamGuidance = NO_TEAM_GUIDANCE,
    stage_steps: list[StageStep] | None = None,
) -> tuple[str, str | None]:
    """The launch frame, the line that says the project shares its pages when it does, the Claude Code sessions a
    Claude Code agent may message when the project lists any, and the shared memory with the user's standards and
    ``team``'s files, plus Claude's alternative if desktop omits the selected skill."""
    # Only Claude Code has SendMessage.
    sessions = project_message_sessions(session=session, project_id=project_id) if harness == "claude_code" else []
    memory = with_frame(
        stage_steps_instruction(stage_steps),
        shared_context_instruction(session=session, project_id=project_id, flow_agent=flow_agent),
        message_sessions_instruction(names=sessions),
        with_standards(
            memory_md=memory, standards=launch_standards(session=session), flow_agent=flow_agent, team=team,
        ),
    )
    frame = partial(factory_frame, item=item, flow_agent=flow_agent, harness=harness, part_label=part_label,
                    skill_slug=role, namespace_skill=not locked, messages_sessions=bool(sessions),
                    stage_steps=stage_steps)
    without = with_frame(frame(skill_available=False), memory)
    if harness != "claude_code" or item is None or flow_agent == "coordinator" or not role_available:
        return without, None
    return with_frame(frame(skill_available=True), memory), without


def check_skill_delivery(bundle: SkillBundle, *, harness: Harness, paging: bool) -> int | None:
    if harness == "codex_tab":
        for skill in bundle.skills:
            if skill.skipped_files:
                raise GoRefused(status_code=409, detail="skill_files_unsupported",
                                headers={ERROR_SKILL_HEADER: quote(skill.name, safe="")})
    if len(bundle.skills) <= PLUGIN_SKILLS_MAX:
        return None
    if not paging:
        raise GoRefused(status_code=409, detail="skill_paging_required")
    return PLUGIN_SKILLS_MAX


def resolve_plugin_skills(
    *, runtime: SkillRuntimeResolver, session_id: str, work_kind: WorkKind | None, flow_agent: FlowAgent,
    layers: SkillLayers, harness: Harness = "claude_code", namespace_requires: bool = False,
    go: GoCheckRequest | None = None,
) -> list[PluginSkill]:
    graph = checked_skill_graph(work_kind=work_kind, flow_agent=flow_agent, layers=layers, harness=harness)
    if go is not None:
        check_skill_warnings(graph, go.skill_warning_revision)
    runtime.resolve(session_id, None, factory_graph=graph)
    try:
        return bundle_plugin_skills(snapshot=runtime.snapshots / session_id, bundle=runtime.factory_bundle(session_id),
                                   namespace_requires=namespace_requires, limit=PLUGIN_SKILLS_MAX)
    except BaseException:
        runtime.cleanup(session_id)
        raise


def launch_plugin_skills(
    *, session: Session, session_id: str, project_id: str, work_kind: WorkKind | None, flow_agent: FlowAgent,
    harness: Harness = "claude_code", namespace_requires: bool = False,
    go: GoCheckRequest | None = None,
) -> list[PluginSkill]:
    return resolve_plugin_skills(
        runtime=hosted_skill_runtime(), session_id=session_id, work_kind=work_kind, flow_agent=flow_agent,
        layers=dependency_layers(session=session, project_id=project_id), harness=harness,
        namespace_requires=namespace_requires, go=go,
    )


def dependency_layers(*, session: Session, project_id: str) -> SkillLayers:
    layers = factory_skill_layers(session=session, project_id=project_id)
    if tenant_scope_required() or layers.project_name is None:
        return layers

    def disabled_team_names() -> frozenset[str]:
        try:
            catalog = desktop_skill_library().list()
        except (OSError, ValueError) as error:
            if isinstance(error, OSError) and error.errno in EXHAUSTED_ERRNOS:
                raise
            raise TeamSourcesUnreadable("The team's skill sources could not be read") from error
        return frozenset(skill.name for skill in catalog.items if skill.kind == "skill"
                         and project_id not in skill.enabled_project_ids)

    return replace(layers, disabled_team_names=disabled_team_names)


def kind_stage_steps(
    *, session: Session, project_id: str, work_kind: WorkKind, flow_agent: FlowAgent,
) -> list[StageStep]:
    """The steps a start of ``flow_agent`` on ``work_kind`` in the Project would pin now. Raises ``SkillUnavailable``,
    ``TeamSourcesUnreadable`` and ``StepsError``."""
    stage = stage_skills(reader=SkillReader(dependency_layers(session=session, project_id=project_id)),
                         work_kind=work_kind, flow_agent=flow_agent)
    return resolved_stage_steps(declaration=stage.declaration, flow_agent=flow_agent, work_kind=work_kind,
                                edits=stage.edits_steps, from_kind=stage.steps_from_kind)


class RelaunchSkills(NamedTuple):
    skills: list[PluginSkill]
    resolved_afresh: bool
    bundle: SkillBundle
    digest: str


def _log_unreadable_bundle(session_id: str, error: Exception) -> None:
    logger.warning(
        "The session's pinned skill bundle could not be read",
        extra={"event": "factory_skill_bundle_unreadable", "session_id": session_id, "error_class": type(error).__name__},
    )


def relaunch_plugin_skills(
    *, session: Session, session_id: str, project_id: str, work_kind: WorkKind | None, flow_agent: FlowAgent,
    harness: Harness = "claude_code", namespace_requires: bool = False, expected_digest: str | None = None,
    reopen_ended: bool = False,
) -> RelaunchSkills | None:
    runtime = hosted_skill_runtime()
    snapshot = runtime.snapshots / session_id
    if not reopen_ended:
        try:
            bundle, digest = pinned_manifest(snapshot, expected_digest)
            files = verified_plugin_page(
                snapshot=snapshot, bundle=bundle, namespace_requires=namespace_requires, limit=PLUGIN_SKILLS_MAX,
                offset=0, verify_all=True,
            )
            return RelaunchSkills(files, False, bundle, digest)
        except (ValueError, OSError) as error:
            if isinstance(error, OSError) and error.errno in EXHAUSTED_ERRNOS:
                raise
            _log_unreadable_bundle(session_id, error)
            if expected_digest is not None:
                raise GoRefused(status_code=409, detail="skill_unavailable") from error
            if harness == "codex_tab":
                # A historical Codex launch may have run without project skills.
                if isinstance(error, FileNotFoundError) and not (snapshot / BUNDLE_FILE).exists():
                    return None
                raise GoRefused(status_code=409, detail="skill_unavailable") from error
    files = launch_plugin_skills(
        session=session, session_id=session_id, project_id=project_id, work_kind=work_kind, flow_agent=flow_agent,
        harness=harness, namespace_requires=namespace_requires,
    )
    try:
        bundle, digest = pinned_manifest(snapshot)
    except BaseException:
        runtime.cleanup(session_id)
        raise
    return RelaunchSkills(files, True, bundle, digest)


def reinstall_mcp_shim_if_missing(*, helper: str | None = None) -> None:
    """Install or repair the MCP bridge and mail-wait shims with this sidecar's interpreter."""
    if sys.platform == "win32":
        # The engine starts the installed Python module directly on Windows.
        from cowork.factory.windows_mcp import check_listener

        check_listener()
        return
    home = cowork_home()
    install_mcp_shim(home=home, helper=helper)


def _launch_names(*, flow_agent: FlowAgent, work_item_id: str) -> list[str]:
    """Names to try in order: the agent and the work item's short ID, ``build-3f9a1c2e``, then
    ``build-3f9a1c2e-b`` to ``build-3f9a1c2e-z``, then ``build-3f9a1c2e-27`` on. The letter keeps its hyphen:
    ``b`` to ``f`` are hex digits, so a bare letter would read as a longer ID."""
    base = f"{flow_agent.replace('_', '-')}-{short_work_item_id(work_item_id=work_item_id)}"
    letters = [f"{base}-{letter}" for letter in "bcdefghijklmnopqrstuvwxyz"]
    return [base, *letters]


def unique_launch_name(
    *, session: Session, user_id: str, project_id: str, flow_agent: FlowAgent, work_item_id: str,
) -> str:
    """The first name no open launch in the project holds, read under the write lock."""
    candidates = _launch_names(flow_agent=flow_agent, work_item_id=work_item_id)
    taken = taken_launch_names(session=session, user_id=user_id, project_id=project_id, prefix=candidates[0])
    for name in candidates:
        if name not in taken:
            return name
    suffix = len(candidates) + 1
    while True:
        name = f"{candidates[0]}-{suffix}"
        if name not in taken:
            return name
        suffix += 1


def _session_has_launched(*, session: Session, session_id: str) -> bool:
    launched = session.exec(select(FactoryEventRow.seq).where(
        FactoryEventRow.session_id == session_id, FactoryEventRow.kind == "session.launching",
    ).limit(1)).first()
    used = session.exec(select(AskRow.ask_id).where(AskRow.launch_session_id == session_id).limit(1)).first()
    return launched is not None or used is not None


class _Recommended(TypedDict):
    recommended: SuggestedModelEffort | None
    recommended_ultracode: bool | None
    recommended_harness: Harness | None
    agent_suggested: bool


def _recommended(*, proposal: Proposal | None) -> _Recommended:
    """What the start's proposal recommended, for the launch's ``LaunchPick``: the picks an agent's hand-off
    suggested, which its card showed beside the agent's name (``Proposal.suggested_by``), or the coordinator's
    suggestion that the Start box or Plan's card opened on, which the Start box's own proposal keeps at the click
    (``start_box._record_suggestion``). None of each when the proposal holds no suggestion, as for a hand-off or a
    Start while "Suggest each agent's picks" is off. A coordinator's ``session_propose`` stores its ``recommended_*``
    fields with no ``suggested_by``, and its card shows none of them, so its start records no recommendation."""
    if proposal is None or (proposal.suggested_by is None and proposal.proposed_by_session_id is not None) or all(
        value is None for value in (
            proposal.recommended_harness, proposal.recommended_model, proposal.recommended_effort,
            proposal.recommended_ultracode,
        )
    ):
        return _Recommended(recommended=None, recommended_ultracode=None, recommended_harness=None, agent_suggested=False)
    return _Recommended(
        recommended=SuggestedModelEffort(model=proposal.recommended_model, effort=proposal.recommended_effort),
        recommended_ultracode=proposal.recommended_ultracode, recommended_harness=proposal.recommended_harness,
        agent_suggested=proposal.suggested_by is not None,
    )


def _join(*, session: Session, row: AskRow, work_item: WorkItem, pick: GoPick, session_id: str) -> None:
    """Join the session to the work item and save the start line once, under the go's ask id as its launch id."""
    try:
        launch_work_item_in_transaction(
            session=session, owner_user_id=row.user_id, work_item_id=work_item.id, session_id=session_id,
            flow_step=pick.flow_agent, launch_id=row.ask_id, start_line=row.go_start_line,
            advance=row.handoff is not None,
        )
    except SessionAlreadyJoined:
        raise GoRefused(status_code=409, detail="session_launched") from None


def _withdraw_own_card(*, session: Session, row: AskRow) -> None:
    """Withdraw the work item's own open first agent's card once the go of ``row``, a coordinator's proposal, started
    the Draft, since a Start on that card can start no agent (``first_agent_may_start``)."""
    own = first_start_row(session=session, owner=row.user_id, work_item_id=row.work_item_id)
    if own is not None and own.state == "open":
        withdraw_in_transaction(session=session, row=own, reason="go_changed")


def _started_by(*, row: AskRow, flow_agent: FlowAgent) -> StartedBy:
    """An ask that names a Library page records its agent's go as that page's
    update: the Start box's, or a hand-off's run again of that agent. A
    hand-off ask the window opened, as the work item page's Start and the
    ended card's Rerun and Start do, records the user's click on it as the
    user's start. Every other hand-off's next-agent ask records each later
    agent's go, and a coordinator's proposal records the go the user clicked
    on it. The Start box and the coordinator's start card record Start work's
    and the coordinator's go."""
    if flow_agent == "sub_session":
        return "sub_session"
    if row.update_page_id is not None:
        return "library_update"
    if row.note_continuation is not None and flow_agent == "coordinator":
        return "user"
    if row.handoff is not None:
        # The go of an ask the window opened is the user's start only when a click recorded it. Auto records
        # a go only on an ask an agent's hand-off opened, and that go launches while the work item stays in
        # Auto and its agent runs on MindsHub (``approved_launch``), as the flow's own next step.
        return "user" if row.source == "window" and row.go_by == "click" else "flow_step"
    proposal = proposal_of(row=row)
    if proposal is not None and proposal.proposed_by_session_id is not None:
        return "proposal"
    return "user" if row.start_request_digest is not None or flow_agent == "start_work" else "flow_step"


def _coordinator_project(*, session: Session, row: AskRow) -> CoordinatorProject:
    """The project the coordinator launches for, with the coordinator's launch name: the project's, or for a
    replacement its predecessor's. Each user runs one coordinator per project."""
    try:
        project = coordinator_project(session=session, project_id=row.project_id)
    except WorkItemProjectNotFound:
        raise GoRefused(status_code=404, detail="project_not_found") from None
    # The start route refuses a second coordinator first. This refuses one
    # whose go was recorded before the first coordinator launched.
    incumbent = active_agent_launch_in_transaction(
        session=session, user_id=row.user_id, project_id=row.project_id, flow_agent="coordinator",
    )
    if replacement_reservation(session=session, owner=row.user_id, project_id=row.project_id, except_ask=row.ask_id):
        raise GoRefused(status_code=409, detail=COORDINATOR_RUNNING)
    binding = row.note_continuation or {}
    if binding.get("replacement_ask_id"):
        previous = binding["target_session_id"]
        if incumbent is None or incumbent.session_id == previous:
            # The predecessor may be stopped with its process already gone. The
            # continuation rechecked its card and state in this transaction.
            return project.model_copy(update={"name": session.get(FactorySessionRow, previous).projection["name"]})
    if incumbent is not None or binding.get("replacement_ask_id"):
        raise GoRefused(status_code=409, detail=COORDINATOR_RUNNING)
    return project


#: A go check's refusal whose write commits before its caller raises it: the
#: go's ask closes, or the Start box's card reopens for a changed kind.
CommittedRefusal = Literal["go_changed", "go_work_item_closed", "coordinator_running"]


def _first_agent_refusal(
    *, session: Session, row: AskRow, proposal: Proposal | None, pick: GoPick, item: WorkItem,
) -> CommittedRefusal | None:
    """The Start's check again, for a first agent's go: the Start box's or a coordinator's proposal. The go
    launches on a Draft, or again on the item its own failed launch started, and never once the item closed or
    another first agent started it. A later agent's go joins the In progress item."""
    by_coordinator = proposal is not None and proposal.proposed_by_session_id is not None
    if row.start_request_digest is None and not by_coordinator:
        return None
    if item.state not in ("draft", "in_progress"):
        return "go_work_item_closed"
    if by_coordinator:
        starts = coordinator_proposal_starts(
            session=session, ask_id=row.ask_id, flow_agent=pick.flow_agent, item=item,
        )
    else:
        # The Start box's own go. Its kind check follows, and reopens its card for a changed Draft kind.
        starts = first_agent_may_start(session=session, ask_id=row.ask_id, item=item)
    return None if starts else "go_changed"


def _first_agent_refused(
    *, session: Session, row: AskRow, proposal: Proposal | None, pick: GoPick, item: WorkItem,
) -> CommittedRefusal | None:
    """A first agent's refusal (``_first_agent_refusal``), whose go's ask closes in this write. Its proposer, if a
    coordinator, gets the notice, so no answered ask keeps a go that can't launch."""
    refused = _first_agent_refusal(session=session, row=row, proposal=proposal, pick=pick, item=item)
    if refused is None:
        return None
    not_started: NotStarted = "work_item_closed" if refused == "go_work_item_closed" else "work_item_changed"
    withdraw_in_transaction(session=session, row=row, reason=refused)
    notify_proposer_in_transaction(session=session, row=row, started=None, not_started=not_started)
    return refused


class ApprovedLaunch(NamedTuple):
    row: AskRow
    pick: GoPick
    #: None only for the coordinator, which launches on no work item.
    item: WorkItem | None


class CheckoutChanged(GoRefused):
    def __init__(self, opened_seq: int):
        super().__init__(status_code=409, detail="go_changed")
        self.opened_seq = opened_seq


class PermissionChanged(GoRefused):
    """An unused go needs a fresh card: one that shows the current permissions, or one that waits for the user's
    own Start because Auto's go no longer stands (``reopen_changed_permission``)."""

    def __init__(self, opened_seq: int, *, detail: GoRefusal = "go_changed"):
        super().__init__(status_code=409, detail=detail)
        self.opened_seq = opened_seq


class GoWorkItemClosed(GoRefused):
    """A hand-off's go whose work item is no longer in progress. A go Auto recorded then closes with its ask
    (``drop_closed_auto_go``), and a click's go stays as it is."""

    def __init__(self, opened_seq: int):
        super().__init__(status_code=409, detail=GO_WORK_ITEM_CLOSED)
        self.opened_seq = opened_seq


def _checkouts_ready(proposal: Proposal, item: WorkItem) -> bool:
    branch_ready = not makes_branch(flow_agent=proposal.flow_agent, work_kind=item.work_kind) or (
        item.branch and item.repositories and all(repo.branch_created_at for repo in item.repositories)
    )
    return bool(branch_ready) and proposal_matches_checkouts(proposal, item)


def _publish_auto_log(*, db_uri: str, page_id: str | None) -> None:
    """Publish the line a write that just committed added to a work item's Auto decision log: the start Auto
    recorded did not happen (``reopen_launch_ask``)."""
    if page_id is not None:
        publish_pending_page(db_uri=db_uri, page_id=page_id)


def refresh_changed_checkout(*, db_uri: str, ask_id: str, opened_seq: int) -> None:
    """Give an approval from an older build a fresh card for its current checkouts."""
    with write_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        if row is None or row.opened_seq != opened_seq or row.state != "answered" or row.launch_session_id is not None:
            return
        item = get_work_item_in_transaction(session=db, owner_user_id=row.user_id, work_item_id=row.work_item_id)
        proposal = Proposal.model_validate(row.proposal)
        if _checkouts_ready(proposal, item):
            return
        proposal = proposal.model_copy(update={"repositories": item.repositories, "branch": item.branch})
        auto_log_page_id = reopen_launch_ask(session=db, row=row, reason="repositories_changed", proposal=proposal)
    notifier_for(db_uri=db_uri).publish()
    _publish_auto_log(db_uri=db_uri, page_id=auto_log_page_id)


def coordinator_go_pick(*, session: Session, row: AskRow, pick: GoPick) -> GoPick:
    """The pick a coordinator's go launches. The coordinator holds no work item, so on Claude Code it starts in the
    Mode the project's next work item with no kind would (``kind_of_work.starting_mode``), read at the launch and
    whatever its go holds: a replacement's go copies the pick of the go it replaces (``note_continuation``). So does
    the go that resumes an ended coordinator from its note, which starts it as a new session in the Mode of that
    moment and not in the mode it last ran in. A Codex pick stays as it is, since ``approved_launch`` gave it Ask in
    the Inbox."""
    if pick.harness != "claude_code":
        return pick
    mode = starting_mode(session=session, owner=row.user_id, project_id=row.project_id, work_kind=None)
    claude = claude_permission(mode=mode, model=pick.model)
    return GoPick.model_validate({
        **pick.model_dump(), "mode": mode, "permission_mode": claude.permission_mode, "ask_first": claude.ask_first,
    })


def _go_work_item(*, session: Session, row: AskRow) -> WorkItem | None:
    """The work item ``row``'s go joins, or None for the coordinator's go and for a work item that is gone."""
    if row.work_item_id is None:
        return None
    try:
        return get_work_item_in_transaction(session=session, owner_user_id=row.user_id, work_item_id=row.work_item_id)
    except WorkItemNotFound:
        return None


def _auto_go_left_auto(*, session: Session, row: AskRow) -> bool:
    """Whether ``row``'s go is one Auto recorded for a work item that is no longer in Auto. The person took
    the work item back, so the start is theirs to click."""
    if row.go_by != "auto":
        return False
    item = _go_work_item(session=session, row=row)
    return item is not None and item.mode != "auto"


def _work_item_mode_changed(*, row: AskRow, pick: GoPick, item: WorkItem | None) -> bool:
    """Whether ``row``'s go no longer fits its work item's Mode at the go check, as after a switch on the work item's
    page. Its card opens again, so the next click binds the Mode the card shows. A Codex go fits while the work item
    holds the Mode the go recorded, though both Modes start a Codex agent alike. A Claude Code go fits while the Mode
    gives the pick's model the permission mode the go recorded (``first_start.claude_permission``), and one recorded
    with no permission mode, as an older build recorded it, launches as it was clicked. A continuation keeps the mode
    its agent started in, the coordinator holds no work item, and a sub-session starts in its parent's permission
    mode, not the work item's (``sub_sessions``)."""
    if item is None or row.note_continuation is not None or pick.flow_agent == "sub_session":
        return False
    if pick.harness in CODEX_HARNESSES:
        return pick.mode != item.mode
    if pick.harness != "claude_code" or pick.permission_mode is None:
        return False
    return pick.permission_mode != claude_permission(mode=item.mode, model=pick.model).permission_mode


def reopen_changed_permission(*, db_uri: str, ask_id: str, opened_seq: int) -> None:
    """Give an unused go that no longer stands a fresh card, so the user's next click binds what the card shows
    then: a go whose Code Project turned to or from Read only, a Claude Code or Codex go whose work item's Mode
    changed since the click (``_work_item_mode_changed``), a go Auto recorded for a work item that went back to
    Manual, and a go Auto recorded whose agent would not run on MindsHub or would not ask before it writes. A go whose
    work item is gone or closed (``go_item_closed``) gets no card, as in ``fail_launch``, since no go on that work item
    can start. Each is read again here, in the write."""
    with write_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        if (row is None or row.opened_seq != opened_seq or row.state != "answered" or row.decision != GO_DECISION
                or row.go_pick is None or row.launch_session_id is not None or go_item_closed(session=db, row=row)):
            return
        pick = GoPick.model_validate(row.go_pick)
        if _auto_go_left_auto(session=db, row=row):
            reason = GO_MODE_CHANGED
        elif row.go_by == "auto" and not auto_may_start(session=db, pick=pick):
            reason = GO_OWN_LOGIN_CHANGED
        elif _work_item_mode_changed(row=row, pick=pick, item=_go_work_item(session=db, row=row)):
            reason = GO_WORK_ITEM_MODE_CHANGED
        elif engine_go_holds(session=db, project_id=row.project_id, pick=pick) and not (
                row.go_by == "auto" and auto_needs_click(project_id=row.project_id, pick=pick)):
            return
        else:
            reason = "permission_changed"
        auto_log_page_id = reopen_launch_ask(session=db, row=row, reason=reason)
    notifier_for(db_uri=db_uri).publish()
    _publish_auto_log(db_uri=db_uri, page_id=auto_log_page_id)


def reopen_refused_send_back_go(*, db_uri: str, owner: str | None, ask_id: str, opened_seq: int | None,
                                folder: str) -> None:
    """Give a Send back's new attempt that the go check refused for the Project's extra ``folder`` its card again,
    with the reason and the folder (``Ask.launch_failure_folder``), so the person sees the note they sent back and
    why the agent didn't start. A Send back records its own go (``Handoff.sent_back`` ``starts``), so no card
    showed a Start the refusal could answer. The reopened card waits on the person's Start (``sent_back`` ``waits``),
    and the go check refuses that Start again with no write while the folder is still missing. A go of another
    opening than ``opened_seq`` names, a go that was used, and a go whose work item is gone or closed stay as they
    are. Each fact is read again here, in the write."""
    with write_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        if (row is None or row.user_id != owner or (opened_seq is not None and row.opened_seq != opened_seq)
                or row.state != "answered" or row.decision != GO_DECISION or row.go_used_at is not None
                or row.launch_session_id is not None or row.handoff is None or row.handoff.get("sent_back") != "starts"
                or go_item_closed(session=db, row=row)):
            return
        auto_log_page_id = reopen_launch_ask(session=db, row=row, reason=EXTRA_FOLDER_UNAVAILABLE, folder=folder)
    notifier_for(db_uri=db_uri).publish()
    _publish_auto_log(db_uri=db_uri, page_id=auto_log_page_id)


def drop_closed_auto_go(*, db_uri: str, ask_id: str, opened_seq: int) -> None:
    """Close the ask of an unused go Auto recorded whose work item closed before the go launched, so no answered
    ask keeps a go that can't launch, and add to the work item's Auto decision log that the agent did not start,
    in the same write. A go a click recorded stays as it is, and its card says the work item closed. Each fact
    is read again here, in the write."""
    with write_transaction(db_uri=db_uri) as db:
        row = db.get(AskRow, ask_id)
        if (row is None or row.opened_seq != opened_seq or row.state != "answered" or row.decision != GO_DECISION
                or row.go_by != "auto" or row.launch_session_id is not None or row.work_item_id is None):
            return
        try:
            item = get_work_item_in_transaction(session=db, owner_user_id=row.user_id, work_item_id=row.work_item_id)
        except WorkItemNotFound:
            return
        if item.state == "in_progress":
            return
        auto_log_page_id = log_auto_not_started_in_transaction(session=db, row=row, reason=GO_WORK_ITEM_CLOSED)
        withdraw_in_transaction(session=db, row=row, reason=GO_WORK_ITEM_CLOSED)
    notifier_for(db_uri=db_uri).publish()
    _publish_auto_log(db_uri=db_uri, page_id=auto_log_page_id)


def approved_launch(*, session: Session, request: GoCheckRequest) -> ApprovedLaunch:
    """The go check's reads: a recorded, unused go this request may launch, and its work item. Raises
    ``GoRefused``, having written nothing, otherwise."""
    if session.get(FactoryLaunchCancellation, request.session_id) is not None:
        raise GoRefused(status_code=409, detail="go_cancelled")
    row = session.get(AskRow, request.ask_id)
    if row is not None and request.expected_opened_seq is not None and row.opened_seq != request.expected_opened_seq:
        raise GoRefused(status_code=409, detail="go_changed")
    if row is None or row.kind != "next_agent" or row.state != "answered" or row.go_recorded_at is None or row.decision != GO_DECISION:
        raise GoRefused(status_code=404, detail="go_not_found")
    if row.go_used_at is not None or row.launch_session_id is not None:
        raise GoRefused(status_code=409, detail="go_used")
    # A go an older build recorded can hold Ask in the Inbox off on Codex. The go check's write keeps the pick it
    # launches (``go_write_in_transaction``).
    pick = codex_asks_first(pick=GoPick.model_validate(row.go_pick))
    # record_go refuses such a go; this refuses any other way one was stored.
    if row.go_by not in ("click", "auto"):
        raise GoRefused(status_code=409, detail="go_invalid_origin")
    # Auto's go on a work item that closed starts nothing, whatever else changed since Auto recorded it, so it
    # closes with its ask (``drop_closed_auto_go``) before the rechecks below can open its card again.
    if row.go_by == "auto" and go_item_closed(session=session, row=row):
        raise GoWorkItemClosed(row.opened_seq)
    # record_go refuses Auto's go on the user's own sign-in. Anton's provider and whether it can ask before a
    # write can change after the go, so Auto's go is read again here. One whose harness now runs on the person's own
    # sign-in or key, or whose agent would now write without asking, opens its card again
    # (``reopen_changed_permission``).
    if row.go_by == "auto" and not auto_may_start(session=session, pick=pick):
        raise PermissionChanged(row.opened_seq, detail="go_auto_own_login")
    if row.go_by == "auto" and auto_needs_click(project_id=row.project_id, pick=pick):
        raise PermissionChanged(row.opened_seq, detail="go_auto_skips_asks")
    # The go's pick names the harness the request launches: Claude Code with
    # the user's own login, a Codex tab on the user's own Codex sign-in, or a
    # Codex engine session; neither Codex path has a launch mode. The
    # coordinator launches in a hosted tab and on no work item, and every
    # other agent joins one.
    coordinator = pick.flow_agent == "coordinator"
    # Only a Codex tab opens Codex's trust step before its agent starts.
    if (pick.harness != request.harness or not supports_launch_mode(harness=request.harness, mode=pick.launch_mode)
            or coordinator != (row.work_item_id is None) or (coordinator and pick.harness not in HOSTED_HARNESSES)
            or (request.trust_step and pick.harness != "codex_tab")):
        raise GoRefused(status_code=409, detail="go_unsupported")
    if _session_has_launched(session=session, session_id=request.session_id):
        raise GoRefused(status_code=409, detail="session_launched")
    work_item = None
    if row.work_item_id is not None:
        try:
            work_item = get_work_item_in_transaction(
                session=session, owner_user_id=row.user_id, work_item_id=row.work_item_id,
            )
        except WorkItemNotFound:
            raise GoRefused(status_code=404, detail="work_item_not_found") from None
        if work_item.project_id != row.project_id:
            raise GoRefused(status_code=404, detail="work_item_not_found")
    # Auto's go stands only while the work item is in Auto. Its card opens again for the user's own Start.
    if _auto_go_left_auto(session=session, row=row):
        raise PermissionChanged(row.opened_seq)

    if row.handoff is not None:
        from cowork.factory.handoffs import approved_start_draft, current_flow_session

        if work_item.state != "in_progress":
            raise GoWorkItemClosed(row.opened_seq)
        if (row.handoff["kind"] != "next" or row.session_id is None
                or row.handoff.get("flow_agent") != work_item.flow_step
                or current_flow_session(session=session, item=work_item) != row.session_id
                or row.proposal is None or row.proposal.get("work_kind") != work_item.work_kind
                or row.proposal.get("flow_agent") != pick.flow_agent):
            raise GoRefused(status_code=409, detail="go_changed")
        # A stored but unused click from an older release may predate approval of the draft.
        if work_item.flow_step == "start_work" and pick.flow_agent != "start_work" and not approved_start_draft(
            session=session, item=work_item, subject_session_id=row.session_id,
        ):
            raise GoRefused(status_code=409, detail="go_changed")
        proposal = Proposal.model_validate(row.proposal)
        if not _checkouts_ready(proposal, work_item):
            raise CheckoutChanged(row.opened_seq)
    if row.handoff is not None or pick.harness in ("codex_engine", "anton"):
        from cowork.factory.worktrees import worktree_role_supported

        if not worktree_role_supported(flow_agent=pick.flow_agent):
            raise GoRefused(status_code=409, detail="go_unsupported")
    if pick.harness == "codex_engine":
        if row.user_id != factory_owner_user_id():
            raise GoRefused(status_code=404, detail="work_item_not_found")
        if pick.flow_agent == "coordinator" or pick.permission_mode or pick.ultracode:
            raise GoRefused(status_code=409, detail="go_unsupported")
        # The engine's folders and task are prepared from this read, so a switched Mode is refused here, before them.
        # A hosted tab's go is checked in the write (``go_write_in_transaction``), after a first agent's refusal, so
        # an engine go with such a refusal goes on to the write, which closes its ask rather than opening its card.
        mode_changed = _work_item_mode_changed(row=row, pick=pick, item=work_item) and _first_agent_refusal(
            session=session, row=row, proposal=proposal_of(row=row), pick=pick, item=work_item,
        ) is None
        if mode_changed or not engine_go_holds(session=session, project_id=row.project_id, pick=pick):
            raise PermissionChanged(row.opened_seq)
    return ApprovedLaunch(row=row, pick=pick, item=work_item)


class GoWrite(NamedTuple):
    """The go check's write: its answer, or a first agent's refusal whose write commits, and the project pages a
    coordinator's go created, which the caller publishes once the write commits (``library.publish_new_pages_after``)."""

    answer: GoCheckAnswer | CommittedRefusal
    created_page_ids: list[str]


def use_go_in_transaction(
    *, session: Session, request: GoCheckRequest, memory_md: str, extra_folders: list[str],
    library_folders: list[str], auto_memory_directory: str | None = None, released_asks: list[str] | None = None,
    engine_start_line: str | None = None, engine_stage_steps: list[StageStep] | None = None,
) -> GoCheckAnswer | CommittedRefusal:
    """The go check's write (``go_write_in_transaction``) for a caller that publishes no project pages: a Codex
    engine session's go or an Anton agent's, which ``approved_launch`` never lets launch the coordinator, so it creates
    none."""
    return go_write_in_transaction(
        session=session, request=request, memory_md=memory_md, extra_folders=extra_folders,
        library_folders=library_folders, auto_memory_directory=auto_memory_directory, released_asks=released_asks,
        engine_start_line=engine_start_line, engine_stage_steps=engine_stage_steps,
    ).answer


def go_write_in_transaction(
    *, session: Session, request: GoCheckRequest, memory_md: str, extra_folders: list[str],
    library_folders: list[str], auto_memory_directory: str | None = None, released_asks: list[str] | None = None,
    engine_stage_steps: list[StageStep] | None = None,
    engine_start_line: str | None = None, rollback: ExitStack | None = None, read_folders: Sequence[str] = (),
    team: TeamGuidance = NO_TEAM_GUIDANCE,
) -> GoWrite:
    """The go check's write, for a hosted tab's go and a Codex engine session's alike. A first agent's refused
    go returns its code with its write made here, and the caller raises it once that write commits.

    A coordinator's go gives the project each of its README, Context, State and Log pages that it lacks
    (``library.create_project_pages_in_transaction``), so a refusal later in this write takes them back with it.

    ``auto_memory_directory`` is the Claude Code memory folder the caller read and checked before the write
    (``go_memory_folder``). Only a Claude Code go answers it, so a Codex go's caller passes none.
    ``library_folders`` are every saved Library folder of this build's stores, which the caller read before the write
    (``standards.desktop_library_folders``); a Codex engine session's caller and an Anton agent's pass none.
    ``read_folders`` are the folders a hosted tab reads and never writes (``go_read_folders``), read before the write
    too; a Codex engine session and an Anton agent grant theirs where their runtime opens, so their callers pass
    none. ``team`` is what the project's team sources give a hosted tab (``go_team_guidance``), read before the write
    as well; the other two harnesses read theirs where their runtime opens."""
    row, pick, work_item = approved_launch(session=session, request=request)
    if pick.flow_agent == "coordinator":
        pick = coordinator_go_pick(session=session, row=row, pick=pick)
    if pick != recorded_pick(go=row):
        # The go keeps the pick it launches, which each relaunch and the next replacement read.
        row.go_pick = pick.model_dump(mode="json")
    proposal = proposal_of(row=row)
    if pick.flow_agent == "coordinator" and row.note_continuation is None:
        from cowork.factory.coordinator_lifecycle import stale_start

        if stale_start(session=session, owner=row.user_id, project_id=row.project_id):
            withdraw_in_transaction(session=session, row=row, reason=COORDINATOR_RUNNING)
            return GoWrite(answer=COORDINATOR_RUNNING, created_page_ids=[])
    if work_item is not None:
        refused = _first_agent_refused(session=session, row=row, proposal=proposal, pick=pick, item=work_item)
        if refused is not None:
            return GoWrite(answer=refused, created_page_ids=[])
        # A sub-session starts from an agent's work, so only on a work item that started.
        open_states = ("in_progress",) if pick.flow_agent == "sub_session" else ("draft", "in_progress")
        if work_item.state not in open_states:
            raise GoRefused(status_code=409, detail="go_work_item_closed")
    redo_of = (row.handoff or {}).get("redo_of")
    attempt = 1
    if redo_of is not None:
        predecessor = session.exec(select(FactoryEventRow).where(
            FactoryEventRow.session_id == redo_of, FactoryEventRow.work_item_id == work_item.id,
            FactoryEventRow.user_id == row.user_id, FactoryEventRow.project_id == row.project_id,
            FactoryEventRow.kind == "session.launching", FactoryEventRow.source == "launcher",
            col(FactoryEventRow.data)["flow_agent"].as_string() == pick.flow_agent,
        ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()
        if predecessor is None:
            raise GoRefused(status_code=409, detail="go_changed")
        attempt = SessionLaunchingData.model_validate(predecessor.data).attempt + 1
    prefill = None
    prefill_source: PrefillSource = "harness_default"
    # A work item's first start follows the draft's kind, and a draft with no kind starts Start work, which picks
    # one. The coordinator has no work item.
    if row.start_request_digest is not None and work_item is not None:
        if (proposal is None or proposal.work_kind != work_item.work_kind
                or pick.flow_agent != first_agent(work_item.work_kind)):
            # Older stores may already hold a Draft edit with its original
            # approval. Commit a fresh opening before refusing that old go.
            if work_item.state == "draft" and work_item.work_kind is not None:
                reopen_for_kind(session=session, item=work_item)
                return GoWrite(answer="go_changed", created_page_ids=[])
            raise GoRefused(status_code=409, detail="go_changed")
        if row.start_opening is None and not is_original_opening(session=session, row=row):
            # Older starts kept the displayed pick only on a reopened proposal.
            prefill = HarnessPick.model_validate({**proposal.model_dump(), "mode": "manual"})
    # A Claude Code or Codex go binds its work item's Mode at the click. After a switch of the Mode, its card opens
    # again (``reopen_changed_permission``), after the refusals above that close the go or reopen its card for a
    # changed kind.
    if _work_item_mode_changed(row=row, pick=pick, item=work_item):
        raise PermissionChanged(row.opened_seq)
    if row.start_opening is not None:
        opening = StartPrefill.model_validate(row.start_opening)
        prefill, prefill_source = opening.prefill, opening.prefill_source
    elif work_item is None and row.start_request_digest is not None:
        # Only the coordinator's own start is a Start request with no work item. Its card sends no opening, and
        # its picks open on the defaults for its harness with no kind of work, so the launch records that read.
        opening = resolve_start_prefill(
            session=session, owner=row.user_id, project_id=row.project_id, work_kind=None, mode=pick.mode,
            harness=pick.harness, supported_harnesses=tuple(HOSTED_HARNESSES),
        )
        prefill, prefill_source = opening.prefill, opening.prefill_source

    continues = None
    continued_launch = None
    if row.note_continuation is not None:
        from cowork.factory.library import LibraryError
        from cowork.factory.note_continuation import consume_continuation
        from cowork.factory.session_resume import ResumeError

        if released_asks is None or (request.trust_step and not row.note_continuation.get("replacement_ask_id")):
            raise GoRefused(status_code=409, detail="go_changed")
        try:
            continues, continued_launch, released = consume_continuation(session=session, row=row, pick=pick)
            attempt = continued_launch.attempt
            released_asks.extend(released)
        except (ResumeError, WorkItemNotFound, LibraryError):
            raise GoRefused(status_code=409, detail="go_changed") from None

    # A continued agent keeps the steps its stage pinned, and its Resume shows no skill warning to confirm. A
    # coordinator's replacement starts from a card that does.
    confirms = request if continued_launch is None or row.note_continuation.get("replacement_ask_id") else None
    deliver_skills = pick.harness in HOSTED_HARNESSES
    # The skill's declared steps and stops hold the stage on every launch, also on one that can't load the skill: a
    # Codex tab in a plain folder, or Claude Code with Factory's plugin off.
    stage_steps = engine_stage_steps
    if pick.harness == "codex_tab":
        from cowork.factory.worktrees import coordinator_has_worktree

        deliver_skills = bool(work_item.repositories) if work_item else coordinator_has_worktree(
            session=session, project_id=row.project_id,
        )
        if not deliver_skills:
            # A plain folder gets no Codex copies. A missing skill or cycle still refuses the go.
            try:
                graph = checked_skill_graph(work_kind=work_item.work_kind if work_item else None, flow_agent=pick.flow_agent,
                                   layers=dependency_layers(session=session, project_id=row.project_id), harness=pick.harness)
                if confirms is not None:
                    check_skill_warnings(graph, confirms.skill_warning_revision)
            except TeamSourcesUnreadable as error:
                raise GoRefused(status_code=409, detail="team_sources_unreadable") from error
            except SkillUnavailable as error:
                raise GoRefused(status_code=409, detail="skill_unavailable", headers=skill_refusal_headers(error=error)) from error
            stage_steps = graph.stage_steps
    locked, plugin_enabled, hooks_locked = skill_switches(
        session=session, user_id=row.user_id, launch_mode=pick.launch_mode,
    )
    plugin_skills: list[PluginSkill] = []
    if deliver_skills:
        try:
            plugin_skills = launch_plugin_skills(
                session=session, session_id=request.session_id, project_id=row.project_id,
                work_kind=work_item.work_kind if work_item else None, flow_agent=pick.flow_agent,
                harness=pick.harness, namespace_requires=pick.harness == "claude_code" and not locked, go=confirms,
            )
        except SkillUnavailable as error:
            # Raised inside the write, so the go stays unused for a click once the skill is fixed.
            log_skill_unavailable(error=error, session_id=request.session_id)
            raise GoRefused(
                status_code=409, detail="skill_unavailable", headers=skill_refusal_headers(error=error),
            ) from error
        except TeamSourcesUnreadable as error:
            raise GoRefused(status_code=409, detail="team_sources_unreadable") from error
    role = AGENT_SKILLS[pick.flow_agent]
    next_offset = None
    start_line_without_plugin = None
    start_line = engine_start_line or row.go_start_line
    role_available = True
    bundle_digest = ""
    if deliver_skills:
        if rollback is not None:
            rollback.callback(hosted_skill_runtime().cleanup, request.session_id)
        manifest, bundle_digest = pinned_manifest(hosted_skill_runtime().snapshots / request.session_id)
        role = manifest.agent_skill or role
        names = hosted_skill_names(manifest, harness=pick.harness, plugin_enabled=plugin_enabled)
        role_available = role in names
        stage_steps = manifest.stage_steps
        next_offset = check_skill_delivery(manifest, harness=pick.harness, paging=request.skill_paging)
        start_line, start_line_without_plugin = _hosted_start_lines(
            line=start_line, proposal=proposal, harness=pick.harness, work_kind=work_item.work_kind if work_item else None,
            flow_agent=pick.flow_agent, role=role, names=names, locked=locked,
        )
    if continued_launch is not None:
        # A continued agent goes on with the steps its stage started with, though its skill changed since.
        stage_steps = continued_launch.stage_steps
    elif work_item is not None and names_split_part(session=session, item=work_item, proposal=proposal):
        stage_steps = None
    row.go_start_line = start_line
    row.go_start_line_without_plugin = start_line_without_plugin

    # The PTY still needs setup and a process. Reserve this exact click first,
    # leaving the predecessor in charge until the desktop confirms the spawn.
    # The coordinator joins no work item.
    row.launch_session_id = request.session_id
    replaces = continues if (row.note_continuation or {}).get("replacement_ask_id") else None
    if (row.handoff is None and replaces is None) or pick.harness not in HOSTED_HARNESSES:
        row.go_used_at = datetime.now(UTC)
        if work_item is not None:
            _join(session=session, row=row, work_item=work_item, pick=pick, session_id=request.session_id)
            if work_item.state == "draft":
                _withdraw_own_card(session=session, row=row)
    session.add(row)
    created_page_ids: list[str] = []
    sub_session = proposal.sub_session if proposal is not None else None
    if work_item is None:
        project = _coordinator_project(session=session, row=row)
        name = project.name
        created_page_ids = create_project_pages_in_transaction(
            session=session, owner_user_id=row.user_id, project_id=row.project_id, project_label=project.label,
            at=datetime.now(UTC),
        )
    elif sub_session is not None:
        from cowork.factory.sub_sessions import sub_session_name

        name = sub_session_name(
            session=session, user_id=row.user_id, project_id=row.project_id, work_item_id=row.work_item_id,
            link=sub_session.link,
        )
    else:
        name = unique_launch_name(
            session=session, user_id=row.user_id, project_id=row.project_id,
            flow_agent=pick.flow_agent, work_item_id=work_item.id,
        )
    approved = HarnessPick.model_validate(pick.model_dump())
    launched_pick = approved
    # The effort the user's shell exports overrides the pick on every Claude Code launch, the coordinator's included.
    if pick.harness == "claude_code" and request.shell_effort_override:
        launched_pick = approved.model_copy(update={"effort": request.shell_effort_override})
    data = SessionLaunchingData(
        stage_steps=stage_steps,
        name=name, flow_agent=pick.flow_agent, sub_session=sub_session.link if sub_session is not None else None,
        launch_mode=pick.launch_mode, model=pick.model,
        effort=launched_pick.effort, ultracode=pick.ultracode, mode=pick.mode,
        telemetry=request.telemetry if pick.harness in HOSTED_HARNESSES else None,
        launch=launch_pick(launched=launched_pick, approved=approved, prefill=prefill, prefill_source=prefill_source,
                           resolved_prefill_model=row.start_opening["prefill"].get("resolved_model") if row.start_opening else None,
                           by_auto=row.go_by == "auto", **_recommended(proposal=proposal)),
        started_by=_started_by(row=row, flow_agent=pick.flow_agent), update_page_id=row.update_page_id,
        harness_version=request.harness_version, attempt=attempt, redo_of=redo_of, continues=continues, replaces=replaces, trust_step=request.trust_step,
        # Only Claude Code has the first-run setup the field names.
        first_run_setup=request.first_run_setup and pick.harness == "claude_code",
    )
    launched = append_in_transaction(session=session, event=SessionLaunching(
        user_id=row.user_id, project_id=row.project_id, session_id=request.session_id,
        work_item_id=work_item.id if work_item else None, harness=pick.harness, source="launcher", data=data,
        harness_session_id=request.session_id if pick.harness == "anton" else None,
    ))
    if pick.harness in HOSTED_HARNESSES:
        launched.row.skill_bundle_digest = bundle_digest
    if continues is not None:
        from cowork.factory.session_resume import mark_resume_confirmed_in_transaction

        mark_resume_confirmed_in_transaction(session=session, owner=row.user_id, session_id=request.session_id,
                                             turn_seq=0, expected_input=row.go_start_line)
    answer_memory = memory_md
    memory_without_plugin = None
    if pick.harness in HOSTED_HARNESSES:
        answer_memory, memory_without_plugin = hosted_prompt_memory(
            session=session, project_id=row.project_id, memory=memory_md, harness=pick.harness, item=work_item, flow_agent=pick.flow_agent,
            role=role, role_available=role_available, locked=locked, part_label=proposal.part_label if proposal else None,
            team=team,
            stage_steps=stage_steps,
        )
    launched_sub_session = None
    if sub_session is not None:
        from cowork.factory.sub_sessions import sub_session_launch

        launched_sub_session = sub_session_launch(
            session=session, owner=row.user_id, session_id=request.session_id, link=sub_session.link,
        )
    return GoWrite(answer=GoCheckAnswer(
        session_id=request.session_id, launch_seq=launched.row.seq, name=name, flow_agent=pick.flow_agent,
        work_item_id=work_item.id if work_item else None, harness=request.harness, launch_mode=pick.launch_mode,
        project_id=row.project_id if pick.launch_mode == "mindshub" else None,
        sub_session=launched_sub_session,
        model=pick.model, effort=pick.effort, ultracode=pick.ultracode, mode=pick.mode,
        permission_mode=pick.permission_mode, ask_first=pick.ask_first, start_line=start_line,
        plan_approved=_part_plan_approved(session=session, pick=pick, proposal=proposal, item=work_item),
        memory_md=answer_memory, memory_without_plugin=memory_without_plugin,
        start_line_without_plugin=start_line_without_plugin,
        # Codex has no memory folder setting, so only Claude Code's answer names one.
        auto_memory_directory=auto_memory_directory if pick.harness == "claude_code" else None,
        extra_folders=extra_folders, library_folders=library_folders, read_folders=list(read_folders),
        plugin_skills=plugin_skills, plugin_skills_next=next_offset, sideload_locked=locked,
        hooks_locked=hooks_locked and pick.harness == "claude_code",
        factory_plugin_enabled=plugin_enabled if pick.harness == "claude_code" else None,
        claude_trust=launch_claude_trust(session=session, project_id=row.project_id)
        if request.harness == "claude_code" else ClaudeTrust(),
    ), created_page_ids=created_page_ids)


def part_takes_worktree_rules(*, pick: GoPick) -> bool:
    """Whether the user's approval of a split plan gives the Build part this pick starts its worktree edit rules: a
    Claude Code Build whose go picked Ask in the Inbox, as Manual's does, or auto mode, as Auto's does, since a
    settings file that turns auto mode off starts that part in ``default``. A part never plans, so no approval of
    its own adds them. A go an older build recorded with neither keeps asking for each edit."""
    return (pick.harness == "claude_code" and pick.flow_agent == "build"
            and (pick.ask_first or pick.permission_mode == "auto"))


def _part_plan_approved(*, session: Session, pick: GoPick, proposal: Proposal | None, item: WorkItem | None) -> bool:
    """Whether a Claude Code Build part starts with its worktree edit rules: its pick takes them
    (``part_takes_worktree_rules``), and the user approved the split plan that started it."""
    from cowork.factory.handoffs import split_plan_approved_by_user

    return (part_takes_worktree_rules(pick=pick) and item is not None
            and proposal is not None and proposal.part_label is not None
            and split_plan_approved_by_user(session=session, item=item))


def read_sideload(*, db_uri: str, user_id: str, project_id: str | None) -> SideloadAnswer:
    """Desktop main's checks before a hosted launch: the user's sideload lock, and whether an agent started for
    the Project ``project_id`` names works in the Project's own folder. Raises ``WorkItemNotFound`` when
    ``project_id`` names no Project."""
    from cowork.factory.worktrees import runs_in_project_folder

    with read_transaction(db_uri=db_uri) as db:
        # The check doesn't name the launch mode, so a lock on either one counts. The go reads its own mode's report.
        modes = [skill_switches(session=db, user_id=user_id, launch_mode=mode) for mode in get_args(LaunchMode)]
        enabled = [switches.factory_plugin_enabled for switches in modes if switches.factory_plugin_enabled is not None]
        return SideloadAnswer(
            sideload_locked=any(switches.sideload_locked for switches in modes),
            factory_plugin_enabled=all(enabled) if enabled else None,
            project_folder=project_id is not None and runs_in_project_folder(session=db, project_id=project_id),
        )


def use_go(*, db_uri: str, request: GoCheckRequest, after_response: AfterResponse | None = None) -> GoCheckAnswer:
    """The go check: claim the approved opening, record the launch and answer
    its picks in one write. Raises ``GoRefused``, having written nothing,
    otherwise. A hosted hand-off advances its work item when the desktop
    records the spawned process, and a refused check leaves its opening
    unchanged. The exception is a first agent's go, the Start box's or a
    coordinator's proposal, whose refusal commits a write first. A changed
    Draft kind reopens the Start box's card with ``go_changed``. A work item
    that closed (``go_work_item_closed``), or that another first agent started
    (``go_changed``), closes the go's ask and leaves a coordinator proposer its
    notice.

    Prepare the shim, the memory, the team's files (``go_team_guidance``),
    Claude Code's memory folder, the Project's extra folders, its Library
    ``images/`` (``go_read_folders``) and every saved Library folder of this
    build's stores first, outside the writer lock, since the folders' checks
    read the disk, the team's files come from git and the Library folders come
    from every store. One read of the other stores' Library folders serves the
    memory folder's check, the extra folders' check and the answer. A listed
    folder that fails its check raises ``ExtraFolderUnavailable`` before any write, and
    a memory folder Cowork now refuses answers None. Reading the approved
    bundle inside the transaction keeps a failed plugin read from consuming
    the go.
    """
    if request.harness not in HOSTED_HARNESSES:
        raise GoRefused(status_code=409, detail="go_unsupported")
    started = time.monotonic()
    try:
        reinstall_mcp_shim_if_missing(helper="cowork-mcp" if request.harness == "codex_tab" else None)
    except OSError:
        raise GoRefused(status_code=409, detail="mcp_shim_unavailable") from None
    memory_md = launch_memory(db_uri=db_uri, ask_id=request.ask_id)
    team = go_team_guidance(db_uri=db_uri, ask_id=request.ask_id)
    # One read of the other stores' Library folders serves the memory folder's check, the extra folders' check and the
    # answer, so each other store is opened once and all three use one list.
    others = other_stores_library_folders(db_uri=db_uri)
    library_folders = desktop_library_folders(db_uri=db_uri, others=others)
    # The go check refuses a request whose harness isn't its go's pick, so only a Claude Code request needs the folder.
    auto_memory_directory = (
        go_memory_folder(db_uri=db_uri, ask_id=request.ask_id, library_folders=library_folders)
        if request.harness == "claude_code" else None
    )
    extra_folders = go_extra_folders(db_uri=db_uri, ask_id=request.ask_id, others=others)
    read_folders = go_read_folders(db_uri=db_uri, ask_id=request.ask_id)
    released_asks: list[str] = []
    written: GoWrite | None = None

    def consume() -> None:
        nonlocal written
        with ExitStack() as rollback:
            with write_transaction(db_uri=db_uri) as db:
                written = go_write_in_transaction(
                    session=db, request=request, memory_md=memory_md, extra_folders=extra_folders,
                    library_folders=[str(folder) for folder in library_folders],
                    auto_memory_directory=auto_memory_directory, released_asks=released_asks, rollback=rollback,
                    read_folders=read_folders, team=team,
                )
                if time.monotonic() - started > GO_CHECK_BUDGET_SECONDS:
                    raise GoRefused(status_code=503, detail="go_check_late")
            rollback.pop_all()

    with writer_lock(db_uri=db_uri):
        try:
            consume()
        except AbandonedReplacement as abandoned:
            released_asks.clear()
            fail_launch(db_uri=db_uri, session_id=abandoned.session_id, ask_id=abandoned.ask_id,
                        reason="spawn_failed", abandoned_replacement=True)
            consume()
    if released_asks:
        get_ask_broker(db_uri=db_uri).release_closed(ask_ids=released_asks)
    notifier_for(db_uri=db_uri).publish()
    publish_new_pages_after(db_uri=db_uri, page_ids=written.created_page_ids, after_response=after_response)
    if not isinstance(written.answer, GoCheckAnswer):
        raise GoRefused(status_code=409, detail=written.answer)
    return written.answer


def fail_launch(
    *, db_uri: str, session_id: str, reason: LaunchFailedReason, ask_id: str | None = None,
    expected_opened_seq: int | None = None, harnesses: Collection[StartHarness] = HOSTED_HARNESSES,
    abandoned_replacement: bool = False, folder: str | None = None,
) -> None:
    """Cancel an attempt once, including a check still queued when desktop timed out. The go's ask reopens
    for a fresh click, except a coordinator's or a sub-session's, which is withdrawn: its start opens a fresh one. A go whose
    work item is gone or closed (``go_item_closed``) keeps its answered ask, since no go on that item can start. A
    hosted or Anton launch's skill snapshot goes once the cancellation commits, since every relaunch of a cancelled launch
    refuses (``relaunch._relaunch_in_transaction``).

    ``harnesses`` names the harnesses the caller launches: the launch-failed route's hosted tabs by default,
    and the Codex engine for ``engine_launch``. A launch of any other harness is not the caller's to end.
    ``folder`` is the extra folder an ``extra_folder_unavailable`` failure names, which the reopened ask keeps."""
    snapshot_owned = False
    with write_transaction(db_uri=db_uri) as db:
        prior = db.get(FactoryLaunchCancellation, session_id)
        if prior is not None:
            if ask_id is not None and prior.ask_id != ask_id:
                raise LaunchNotFound(session_id)
            # This cancellation is already durable. A retry can finish disk cleanup
            # if the sidecar quit after committing the cancellation.
            latest = last_launch_state_in_transaction(session=db, session_id=session_id)
            if latest and latest[0].harness in (*HOSTED_HARNESSES, "anton") and latest[0].harness in harnesses:
                remove_skill_snapshot(coding_root=desktop_coding_root(), session_id=session_id)
            return

        go = db.exec(select(AskRow).where(AskRow.launch_session_id == session_id)).first()
        reopen = True
        if go is not None:
            if ask_id is not None and ask_id != go.ask_id:
                raise LaunchNotFound(session_id)
            latest = last_launch_state_in_transaction(session=db, session_id=session_id)
            if latest is None or latest[0].harness not in harnesses:
                raise LaunchNotFound(session_id)
            launch, active = latest
            if abandoned_replacement:
                if go.go_used_at is not None or not (go.note_continuation or {}).get("replacement_ask_id"):
                    raise LaunchNotFound(session_id)
                review = db.get(AskRow, go.note_continuation["replacement_ask_id"])
                reopen = review is not None and review.state == "open"
            elif not active or db.get(FactoryHostedTab, session_id) is not None or db.get(FactoryHostedExit, session_id) is not None:
                raise LaunchNotFound(session_id)
            if launch.harness == "anton" and reason == "go_check_unanswered":
                # A check that already committed owns the first turn. A lost HTTP answer
                # must not turn that launch into a second chat or release its folders.
                return
            # An engine snapshot belongs to its Code task.
            snapshot_owned = launch.harness in (*HOSTED_HARNESSES, "anton")
            if go.handoff is not None:
                from cowork.factory.handoffs import current_flow_session

                item = get_work_item_in_transaction(session=db, owner_user_id=go.user_id, work_item_id=go.work_item_id)
                if launch.harness == "anton" and go.go_used_at is None:
                    # Anton advanced the role when it bound the chat. Its first question
                    # failed, so restore that handoff in the same write that reopens it.
                    go.go_used_at = launch.at
                    db.flush()
                current = current_flow_session(session=db, item=item)
                pending = go.go_used_at is None
                reopen = item.state == "in_progress" and current == (go.session_id if pending else session_id)
                if reopen and not pending:
                    restore_failed_handoff(
                        session=db, owner=go.user_id, item_id=item.id, launch_seq=launch.seq, session_id=session_id,
                    )
                # Also retire dependent gates from attempts started by an older
                # desktop which advanced the role before the process existed.
                for dependent in db.exec(select(AskRow).where(
                    AskRow.session_id == session_id, AskRow.work_item_id == item.id,
                    col(AskRow.handoff).is_not(None), AskRow.state == "open",
                )).all():
                    finish_in_transaction(session=db, row=dependent, state="withdrawn", source="sidecar", reason=reason)
            if launch.harness == "anton":
                from cowork.factory.anton_launch import discard_empty_anton_chat

                discard_empty_anton_chat(session=db, session_id=session_id)
            append_in_transaction(session=db, event=SessionEnded(
                user_id=launch.user_id, project_id=launch.project_id, session_id=session_id,
                work_item_id=launch.work_item_id, harness=launch.harness, source="launcher",
                data=ReasonData(reason=reason),
            ))
        elif ask_id is not None and reason == "go_check_unanswered":
            # The check may be queued, or its transport may never have reached us.
            # Bind the cancellation to its attempt before any later check may commit.
            go = db.get(AskRow, ask_id)
            if go is None or go.kind != "next_agent" or (go.go_pick and go.go_pick.get("harness") not in harnesses):
                raise LaunchNotFound(session_id)
        else:
            raise LaunchNotFound(session_id)

        from cowork.factory.branch_worktrees import release_in_transaction
        release_in_transaction(session=db, session_id=session_id, owner=go.user_id)
        db.add(FactoryLaunchCancellation(session_id=session_id, ask_id=go.ask_id))
        if abandoned_replacement and not reopen:
            withdraw_in_transaction(session=db, row=go, reason=reason)
            go.launch_session_id = None
        auto_log_page_id = None
        if (reopen and go.state == "answered" and go.decision == GO_DECISION and go.launch_session_id in (None, session_id)
                and (expected_opened_seq is None or go.opened_seq == expected_opened_seq)
                and not go_item_closed(session=db, row=go)):
            proposal = proposal_of(row=go)
            if proposal is not None and proposal.flow_agent == "coordinator" and go.note_continuation is None:
                withdraw_in_transaction(session=db, row=go, reason=reason)
            else:
                auto_log_page_id = reopen_launch_ask(session=db, row=go, reason=reason, folder=folder)
        elif go.launch_session_id == session_id:
            # The go's own launch failed and its ask stays closed, as once its work item moved on. A go Auto
            # recorded still gets the line that says its agent did not start.
            auto_log_page_id = log_auto_not_started_in_transaction(session=db, row=go, reason=reason)
    notifier_for(db_uri=db_uri).publish()
    _publish_auto_log(db_uri=db_uri, page_id=auto_log_page_id)
    if snapshot_owned:
        remove_skill_snapshot(coding_root=desktop_coding_root(), session_id=session_id)
