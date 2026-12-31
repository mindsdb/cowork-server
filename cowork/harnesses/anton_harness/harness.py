import asyncio
from collections.abc import AsyncIterator
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import cache, partial
import inspect
import os
from pathlib import Path
import shutil
import tempfile
from typing import TYPE_CHECKING, Any, NamedTuple
from uuid import UUID

from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from cowork.build_info import account_kwargs, supported_kwargs, surface_kwarg
from cowork.page_checker import page_checker_kwargs
from cowork.preview_policy import preview_policy_kwargs
from cowork.desktop_sandbox import build_seatbelt_sandbox
from cowork.code_sandbox import (
    build_cell_sandbox,
    code_sandbox_on,
    live_apps_on,
    refuse_a_linked_project,
    refuse_planted_links,
    shared_files_dir,
)
from cowork.common.chat_session import build_chat_session, close_session_scratchpads
from cowork.common.history_scrub import scrub_credentials, scrubbed_openai_dump
from cowork.common.logger import get_logger, log_context
from cowork.common.paths import cowork_home, makedirs_below_nofollow, pod_local_only
from cowork.common.private_project import (
    SKILL_COPY_FILE_MAX_BYTES,
    SKILL_COPY_SKILL_MAX_BYTES,
    SKILL_COPY_SKILL_MAX_ENTRIES,
    SKILL_COPY_TURN_MAX_BYTES,
    SKILL_COPY_TURN_MAX_ENTRIES,
    PrivateFolderRefused,
    SkillCopyOutcome,
    SkillCopySkip,
    check_the_users_folder,
    copy_project_skills,
    make_folder_following_no_link,
    pinned_project,
    private_project_folder,
    shown_from_home,
    warn_of_folders_others_can_change,
)
from cowork.common.settings.app_settings import get_app_settings
from cowork.factory.environment import factory_desktop_owner, factory_owner_user_id
from cowork.factory.work_item_contracts import WRITERS
from cowork.common.settings.user_settings import (
    Provider,
    current_settings_scope,
    effective_turn_limits,
    mindshub_url_configured,
)
from cowork.deployment_identity import identity_for_turn, learned_memory_scope
from cowork.db.personal_resources import PersonalResource
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession, TenantScope, scoped_user_storage_root, tenant_scope_required
from cowork.db.units import DatabaseBusy, run_db, run_efs, run_on_unit_threads, run_to_completion, unit_session
from cowork.harnesses.base import ChannelContext, FileInputBlock, TextInputBlock, question_text, register
from cowork.harnesses.anton_harness.agent_files import AgentFiles, read_conversation_attachments
from cowork.harnesses.anton_harness.preview_checker import build_preview_checker, preview_checker_kwargs
from cowork.harnesses.memory.policy import memory_policy, memory_reads_off
from cowork.harnesses.memory.turn_layout import (
    TurnMemoryLayout,
    empty_turn_memory,
    person_turn_memory,
)
from cowork.harnesses.anton_harness.stream_formatter import (
    ArtifactCreated,
    SkillCreated,
    TurnContext,
    TurnHistory,
    TurnMemoryRead,
    format_responses_stream,
)
from cowork.managed import managed_folder
from cowork.models.conversation import Conversation
from cowork.harnesses.anton_harness.scratchpad_cell_replay import SCRATCHPAD_REPLAY_ROLES, extract_scratchpad_cells
from cowork.harnesses.anton_harness.settings import AntonHarnessSettings
from cowork.services.connectors.connections import service
from cowork.services.connectors.notion_pages import describe_project_pages
from cowork.services.conversation_folders import ConversationFolderService, folder_refusal
from cowork.services.conversations import read_earlier_answers
from cowork.services.mindshub_teams import ZdrState
from cowork.services.user_progress import desktop_plan, user_progress
from cowork.services.live_apps import (
    TurnLiveApps,
    current_live_app_launcher,
    live_app_host_for_turn,
    prompt_email,
    release_stop_notices,
    stop_time_text,
    turn_live_apps,
)
from cowork.services.projects import display_label, is_comparison_sandbox
from cowork.services.skill_links import (
    checks_project_skills,
    links_apply_to,
    ordinary_project_skill_dirs,
    sync_turn_skill_links,
)
from cowork.services.skills import artifact_skill_dirs, link_turn_skills, managed_turn_skill_dirs, reads_shared_skills
from cowork.streaming.addons import AddonChannel, addons
from cowork.streaming.liveness import ModelWaitTicker
from cowork.streaming.preview_checks import preview_checks

if TYPE_CHECKING:
    from cowork.factory.anton_launch import AntonTurnWorkspace
    from anton.core.browser.config import BrowserConfig
    from anton.core.session import ChatSession

    from cowork.capability_tokens import SessionScope
    from cowork.schemas.artifact_card import ArtifactCard
    from cowork.services.conversations import ReplayHistory


logger = get_logger(__name__)

# Anton stamps live input in UTC but older versions omit its offset. Keep this
# interpretation cache-stable and shared by live turns and persisted history.
_MESSAGE_TIME_CONTEXT = (
    "\n\nMESSAGE TIMES: Message send-time prefixes are UTC, including live and "
    "historical prefixes formatted as [YYYY-MM-DD HH:MM] without a timezone label. "
    "Use the latest message timestamp as the current time, and convert that instant "
    "to the user's timezone before reasoning about local dates or scheduling. "
    "Never attach a local UTC offset to the unchanged UTC clock reading."
)


#: Skills this harness ships for its own tools, read-only: the first of
#: anton's extra skill roots on every turn.
HOST_SKILLS_DIR = Path(__file__).parent / "skills"


def _vault_scratch_dir() -> Path:
    """Where a turn's temporary folder is staged when it needs one: the
    empty memory tiers of a turn with no person, and the links to the
    operator's managed skills and to the skills others share with the asker
    (see ``_new_turn_scratch_dir``).

    Local mode: cowork_home()/tmp, unchanged. Org mode: relocated off shared
    EFS storage by pod_local_only (see its docstring), because this directory
    carries no org_id segment: left on cowork_home() it would put every
    organization's temporary turn files under the same shared, readable
    location.
    """
    return pod_local_only(cowork_home() / "tmp", "tmp")


def _new_turn_scratch_dir() -> Path:
    """A fresh per-turn folder under ``_vault_scratch_dir()``.

    ``_build_chat_session`` returns it, and ``stream_response`` removes it, with
    everything under it, when the turn ends.
    """
    base = _vault_scratch_dir()
    base.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="cowork-turn-", dir=base))


class BuiltChatSession(NamedTuple):
    """One in-process turn, as ``_build_chat_session`` builds it."""

    session: "ChatSession"
    # The turn's scratch folder (_new_turn_scratch_dir), which stream_response
    # removes when the turn ends, or None when the turn made none.
    turn_scratch_dir: Path | None
    # What _persist_history_compaction needs to map this turn's compaction
    # onto the saved messages (_seed_history); None with history compaction off.
    seed_info: dict | None
    # The turn's TurnMemoryLayout.learns: False when its tiers are two empty
    # scratch folders, so it reads and writes nobody's learned memory.
    learns: bool
    # The launch records whose stop the turn's prompt tells, which the turn
    # claimed (turn_live_apps) and hands back unless it finishes.
    live_app_notices: tuple[UUID, ...] = ()


def _turn_cortex(*, layout: TurnMemoryLayout, mode: str, llm_client):
    """The turn's Cortex over its two learned tiers.

    The one place an in-process turn builds its Cortex, so the operator's
    read-only managed memory layer joins the turn here: every turn with a
    managed folder gets its rules and lessons, a turn with no person included.
    The argument is passed directly, never through supported_kwargs: create_app
    refuses a managed folder on an anton without it (cortex_takes_managed_layer),
    and a dropped layer would silently lose the operator's rules.
    """
    from anton.core.memory.cortex import Cortex
    from anton.core.memory.hippocampus import Hippocampus

    managed = managed_folder()
    managed_layer = (
        {} if managed is None else {"managed_hc": Hippocampus(managed.memory_dir)}
    )
    return Cortex(
        global_hc=Hippocampus(layout.global_dir),
        project_hc=Hippocampus(layout.project_dir),
        mode=mode,
        llm_client=llm_client,
        **managed_layer,
    )


#: Settings copied from the Cowork DB onto anton's own settings object, in
#: order. The last three are non-nullable ints with defaults — unlike the
#: entries above them, ``db_val`` is never None, so they ALWAYS override anton's
#: own defaults (and any ANTON_* env value) for Cowork sessions.
#: ``max_turn_tokens`` is the per-turn spend ceiling.
_OVERLAID_SETTINGS: tuple[str, ...] = (
    "planning_provider", "planning_model",
    "coding_provider", "coding_model",
    "memory_enabled", "memory_mode",
    "episodic_memory", "proactive_dashboards", "act_first",
    "max_tool_rounds", "max_continuations", "max_turn_tokens",
)


def _overlay_user_settings(anton_settings, user, *, zdr: ZdrState = ZdrState.OFF) -> list[str]:
    """Copy the Cowork DB's settings onto anton's settings object.

    Extracted from ``_build_chat_session`` so it can be tested against a REAL
    ``AntonSettings``. It previously lived inline, and the only test of it
    re-implemented this loop in the test body — so dropping a key from the tuple
    (silently disabling a user-facing setting) or removing the skew guard below
    (a total agent outage) both shipped green.

    Returns the attrs actually applied, so a caller or test can assert on it.

    *zdr*: the org's ZDR state. Unknown turns Jev off like on; web search goes only when it is known on.

    The three budgets come from ``effective_turn_limits``, so the
    ``limits_enabled`` switch decides them.

    **The skew guard is the load-bearing part.** uv.lock pins anton to a
    release, and a PyPI-channel install takes any release at or above the
    floor in ``pyproject.toml``, so cowork-server can ship a setting whose
    field has only reached anton's ``staging`` — it arrives on main at the
    weekly release, not when the anton PR merges. pydantic raises
    ``ValueError: "AntonSettings" object has no field "x"`` on setattr of an
    unknown field, and this runs on EVERY session build, so an unguarded overlay
    turns a one-week ordering gap into a total agent outage rather than a
    missing setting.
    """
    applied: list[str] = []
    limits = effective_turn_limits(user)._asdict()
    values = [
        (attr, limits[attr] if attr in limits else getattr(user, attr, None))
        for attr in _OVERLAID_SETTINGS
    ]
    # anton's `image_model` (ANTON_IMAGE_MODEL), which its generate_image tool
    # and scratchpad helper draw with. Resolved rather than raw: the planning and
    # coding pins are corrected afterwards from the built client
    # (_apply_client_models), and nothing corrects this one, so a pin MindsHub no
    # longer serves or the wallet cannot pay for is swapped here (ENG-1632).
    # None where no image model can be served, so anton offers no image tool
    # (UserSettings.image_model_for_agent).
    values.append(("image_model", getattr(user, "image_model_for_agent", None)))
    # The video model (ENG-6075), the same way. Video models are not covered
    # by zero data retention, so none goes while ZDR is on or unknown. A clip's
    # duration, shape and the rest are generate_video's own arguments.
    video_model = getattr(user, "video_model_for_agent", None) if zdr is ZdrState.OFF else None
    if video_model is not None:
        values.append(("video_model", video_model))
    # The audio models and the remembered voice (ENG-6108), the same way:
    # none while zero data retention is on or unknown.
    audio_models = getattr(user, "audio_models_for_agent", None) if zdr is ZdrState.OFF else None
    if audio_models:
        values.extend((f"{role}_model", model) for role, model in audio_models.items())
        values.append(("voiceover_voice", getattr(user, "voiceover_voice_id", None) or None))
        values.append(("voiceover_voice_name", getattr(user, "voiceover_voice_name", None) or None))
    for attr, db_val in values:
        if db_val is None:
            continue
        if not hasattr(anton_settings, attr):
            logger.warning(
                "anton settings has no field %r — skipping overlay; the pinned "
                "anton predates this setting (harmless: anton falls back to its "
                "own default until the next release)", attr,
            )
            continue
        # Provider enum -> string value for AntonSettings. The DB enum uses
        # snake_case (openai_compatible, minds_cloud) but AntonSettings /
        # LLMClient expect kebab-case (openai-compatible, minds-cloud).
        if hasattr(db_val, "value"):
            db_val = db_val.value.replace("_", "-")
        setattr(anton_settings, attr, db_val)
        applied.append(attr)
    # The Jev opt-out covers anton's completion check too, so an organization
    # that turns Jev off sends it nothing. Only ever turns it off: on leaves
    # anton's own setting alone. An organization MindsHub refuses Jev to needs
    # no switch: anton stops asking after the first refusal. Under ZDR it is never asked at all.
    zdr_on = zdr is not ZdrState.OFF
    jev_off = zdr_on or getattr(user, "jev_decisions_enabled", True) is False
    if jev_off and hasattr(anton_settings, "verifier_jev"):
        anton_settings.verifier_jev = "off"
        applied.append("verifier_jev")
    # The same pattern for classify(): only ever turns it off. An anton that
    # predates the setting has no classify() to turn off. Under ZDR it is off too.
    classify_off = zdr_on or getattr(user, "jev_classify_enabled", True) is False
    if classify_off and hasattr(anton_settings, "classify_jev"):
        anton_settings.classify_jev = "off"
        applied.append("classify_jev")
    # Under ZDR MindsHub drops native web search, so the scratchpad's web_search() goes
    # when its coding model runs there. An anton that predates the setting keeps it.
    web_search_off = zdr is ZdrState.ON and getattr(user, "resolved_coding_provider", None) is Provider.MINDS_CLOUD
    if web_search_off and hasattr(anton_settings, "scratchpad_web_search"):
        anton_settings.scratchpad_web_search = "off"
        applied.append("scratchpad_web_search")
    applied.extend(_apply_server_flags(anton_settings))
    return applied


def _apply_server_flags(anton_settings) -> list[str]:
    """The deployment's switches for anton behaviour (not per person): today
    COWORK_MULTI_FILE_ARTIFACTS onto ``multi_file_artifacts`` (ENG-5509).

    Only ever turns a switch on, and only on an anton that has the field
    (the skew guard above): off leaves anton's own default, which is off.
    """
    applied: list[str] = []
    if getattr(get_app_settings(), "multi_file_artifacts", False) is True and hasattr(anton_settings, "multi_file_artifacts"):
        anton_settings.multi_file_artifacts = True
        applied.append("multi_file_artifacts")
    return applied


def _apply_user_credentials(anton_settings, user) -> None:
    """Copy the caller's provider keys, URLs and router role onto anton's
    settings, as every in-process turn does after ``_overlay_user_settings``.
    Shared with the quick edit (``anton_settings_for_user``)."""
    from pydantic import SecretStr

    # API keys: UserSettings stores SecretStr, AntonSettings uses plain str
    for attr in ("anthropic_api_key", "openai_api_key", "minds_api_key"):
        db_val = getattr(user, attr, None)
        if db_val is not None:
            setattr(anton_settings, attr, db_val.get_secret_value() if isinstance(db_val, SecretStr) else db_val)

    # URLs (skip empty strings so AntonSettings.model_post_init derivations
    # and AntonSettings' own publish_url default are preserved)
    for attr in ("minds_url", "openai_base_url", "publish_url"):
        db_val = getattr(user, attr, None)
        if db_val:
            setattr(anton_settings, attr, db_val)

    # A self-hosted server without MINDS_URL gives anton no MindsHub key or URL: its mandatory
    # MINDS_API_KEY and anton's own default host are no opt-in.
    if not mindshub_url_configured(user):
        anton_settings.minds_api_key = None
        anton_settings.minds_url = ""

    # Routing & summarization role → anton's router_* fields. The LLM
    # client is actually built by build_llm_client (which reads the
    # resolved router model directly), so this only keeps AntonSettings
    # consistent for any path that reads it. Guarded so an anton build
    # predating ENG-648 (no router_* fields) doesn't raise.
    router_provider = getattr(user, "router_provider", None)
    if router_provider is not None and hasattr(anton_settings, "router_provider"):
        anton_settings.router_provider = (
            router_provider.value.replace("_", "-")
            if hasattr(router_provider, "value") else router_provider
        )
    router_model = getattr(user, "router_model", None)
    if router_model is not None and hasattr(anton_settings, "router_model"):
        anton_settings.router_model = router_model

    _apply_web_search_provider(anton_settings, user)


def _apply_web_search_provider(anton_settings, user) -> None:
    """The organization's own web search (``web_search_provider``, ENG-6076)
    onto anton's fallback ``web_search`` tool settings, which anton uses only
    when the turn's model has no native web search. Applied only when a
    provider and its key are both set: otherwise anton's settings are left
    exactly as they were. A search endpoint that can't be used
    (`_search_endpoint_refusal`) leaves them as they were too, with a warning."""
    from pydantic import SecretStr

    from cowork.common.settings.user_settings import WebSearchProvider

    provider = getattr(user, "web_search_provider", None)
    key = getattr(user, "web_search_api_key", None)
    key = key.get_secret_value() if isinstance(key, SecretStr) else (key or "")
    if provider not in (WebSearchProvider.EXA, WebSearchProvider.BRAVE) or not key:
        return
    base_url = (getattr(user, "web_search_base_url", "") or "").strip() if provider is WebSearchProvider.EXA else ""
    refusal = _search_endpoint_refusal(base_url, anton_settings) if base_url else None
    if refusal is not None:
        # The key was saved for that endpoint: it never goes to another one.
        logger.warning(
            "The organization's web search endpoint can't be used; the turn has no web search provider",
            extra={"event": "web_search_provider_skipped", "reason": refusal},
        )
        return
    anton_settings.external_search_provider = provider.value
    if provider is WebSearchProvider.EXA:
        anton_settings.exa_api_key = key
        if base_url:
            anton_settings.exa_base_url = base_url
    else:
        anton_settings.brave_api_key = key


def _search_endpoint_refusal(base_url: str, anton_settings) -> str | None:
    """Why the organization's search endpoint can't go to this turn's anton,
    or None. The installed anton must take one (``exa_base_url``). On a
    server with organization tenancy it never does: anton's own client isn't
    pinned to a vetted address, so a name that resolves elsewhere later
    (DNS rebinding) would reach an internal address. The server's own early
    search keeps using it, through the pinned egress (`fast_search`). A
    desktop's own machine may name any address."""
    from cowork.handlers.jev_route import _hosted

    if "exa_base_url" not in type(anton_settings).model_fields:
        return "anton_without_exa_base_url"
    if _hosted():
        return "org_tenancy"
    return None


def anton_settings_for_user(user):
    """``AntonSettings`` for *user* (their ``UserSettings``) the way a turn of
    theirs builds them, minus the workspace paths: the DB overlay, then the
    keys and URLs. For callers outside a turn that need anton's view of the
    person's providers, such as the quick edit's decisions-model check."""
    from anton.config.settings import AntonSettings

    anton_settings = AntonSettings()
    _overlay_user_settings(anton_settings, user)
    _apply_user_credentials(anton_settings, user)
    return anton_settings


def _apply_client_models(anton_settings, llm_client) -> list[str]:
    """Keep runtime context consistent with the models the client will use.

    Guard both sides for older Anton versions without the router role.
    """
    applied: list[str] = []
    for attr in ("planning_model", "coding_model", "router_model"):
        if hasattr(anton_settings, attr) and hasattr(llm_client, attr):
            setattr(anton_settings, attr, getattr(llm_client, attr))
            applied.append(attr)
    return applied


def _load_workspace_env_if_safe(workspace) -> dict[str, str]:
    """Read `<project>/.anton/.env`, unless org mode. Returns {} in org mode.

    `workspace` is an `anton.workspace.Workspace`; left unannotated since that
    type is only ever imported locally in `_build_chat_session`, not at
    module scope.

    Extracted from `_build_chat_session` so the guard is testable without
    constructing a full ChatSession.

    Does NOT call `Workspace.apply_env_to_process()` — that would load every
    key from the file into THIS PROCESS's os.environ, not a child process's,
    cowork-server's own, for the rest of its life, which two turns on
    different projects can race on. `Workspace.load_env()` reads the file
    without touching os.environ; the returned dict is threaded to the
    scratchpad subprocess instead (see `ChatSessionConfig.workspace_env_
    overlay`). The org-mode guard stays even though `_build_chat_session`
    itself is already unreachable in org mode (`stream_response`'s own
    check) — this is defense in depth, not the only line of defense.

    Every failure here degrades to `{}`: this runs on the first line of every
    in-process turn, so it must never be able to raise one.
    """
    if get_app_settings().tenancy_mode == "org":
        return {}
    # Workspace.load_env predates the anton.core.artifacts.internal_files
    # constants the server imports at startup, so every anton this server can
    # start with has it, and this guard serves only an anton too old to start
    # this server. It degrades rather than raises: an absent overlay costs the
    # project's .env, raising costs every turn.
    loader = getattr(workspace, "load_env", None)
    if loader is None:
        logger.warning("installed anton has no Workspace.load_env; no project .env overlay")
        return {}
    try:
        return loader() or {}
    except Exception:
        logger.warning("could not read the project .env; continuing without it", exc_info=True)
        return {}


def _apply_overlay_fallback(workspace, overlay: dict[str, str], overlay_kwargs: dict) -> bool:
    """Load the project .env the old way when the installed anton cannot carry it.

    Returns whether it applied. Extracted so the fallback is testable without
    constructing a full ChatSession, like the org-mode guard above. Gated on a
    non-empty overlay, which org mode never produces, so the untrusted shared
    .env is not reachable from here. Refused under the code sandbox: the
    project's .env is the agent's to write, and loading it into this
    process's own environment would hand the agent's lines to the server.
    """
    if not (overlay and not overlay_kwargs):
        return False
    if code_sandbox_on():
        raise RuntimeError(
            "The installed anton can't carry the project's .env to its scratchpad, "
            "and loading it into the server's own environment is refused under "
            "COWORK_CODE_SANDBOX=landlock."
        )
    workspace.apply_env_to_process()
    return True


def _initialize_workspace(workspace, *, base: Path, protect: bool, sandboxed: bool) -> None:
    """Run anton's ``Workspace.initialize`` for the project at ``base``.

    Under the code sandbox, .anton, .anton/memory, anton.md and .env never
    follow a link. refuse_links is passed directly, never through
    supported_kwargs: create_app refuses the sandbox on an anton without it
    (_anton_sandbox_gap). Off the sandbox a project may link them on purpose,
    such as anton.md to ../AGENTS.md, and they are followed.

    With ``protect`` (the desktop), .anton and its memory folder are made
    private and their entries checked first (private_project_folder), since the
    installed anton may predate project privacy, and both stay pinned through
    the call. A link the user made to the user's own file passes those checks.
    A project folder or .anton that is itself a link is refused, saying so.
    Those checks hold through the turn only while no other account can
    change the project folder or a folder above it. Such a folder is the
    user's sharing model: the turn goes on, and on POSIX one warning names
    it (warn_of_folders_others_can_change).

    The harness runs it on run_efs: on Windows, the first list applied to an
    existing .anton passes down to every file below it before returning.
    """
    with ExitStack() as held:
        if protect:
            project = held.enter_context(pinned_project(base))
            warn_of_folders_others_can_change(base)
            held.enter_context(private_project_folder(project, memory=True))
        if sandboxed:
            workspace.initialize(refuse_links=True)
        else:
            workspace.initialize()


def _make_project_folder(base: Path, folder: Path, *, sandboxed: bool) -> None:
    """Create ``folder``, one of the server's own folders in the project at
    ``base`` (its ``skills/`` and ``.anton/*``).

    Under the code sandbox the project is the agent's to write and this
    process isn't locked, so a link planted below ``base`` raises OSError
    instead of being followed (makedirs_below_nofollow). Off, the folder is
    made the plain way, as on the desktop, where a project may link these
    folders on purpose.
    """
    if sandboxed:
        makedirs_below_nofollow(base, target=folder)
    else:
        folder.mkdir(parents=True, exist_ok=True)


#: The warning for a project skill a turn leaves out (copy_project_skills),
#: by the reason. Each names the skill, then the entry at or below it that
#: left it out, both as arguments, so the log's fixed message holds no path.
_SKILL_LEFT_OUT = {
    SkillCopySkip.ANOTHER_ACCOUNT: (
        "Left %s out of the project's skills: %s belongs to another account on this computer. "
        "Remove it, or ask an administrator to"
    ),
    SkillCopySkip.UNREADABLE: (
        "Left %s out of the project's skills: Cowork can't read %s to check it. "
        "Give your account read access to it, or remove it"
    ),
    SkillCopySkip.CHANGED: (
        "Left %s out of the project's skills: %s changed while Cowork copied it. The next turn copies it again"
    ),
    # A link the copy leaves out may be one a library root installed holds,
    # which the user can't remove, so the three link warnings say what to do
    # with a link in the user's own folders.
    SkillCopySkip.LINK_TO_NOTHING: (
        "Left %s out of the project's skills: %s is a link to nothing. If the link is in a folder of yours, "
        "remove it, or point it at a file of yours"
    ),
    SkillCopySkip.LOOP: (
        "Left %s out of the project's skills: %s leads back into a folder Cowork is already copying. If the link "
        "is in a folder of yours, remove it"
    ),
    SkillCopySkip.LINK_TARGET_NOT_THE_USERS: (
        "Left %s out of the project's skills: %s is a link, and another account owns what it leads to or can "
        "change it, or your account can't read it. If the link is in a folder of yours, remove it, or point it at "
        "a file or folder of yours"
    ),
    # A second name of a skill entry may be outside the user's folders.
    SkillCopySkip.ROOT_OWNED: (
        "Left %s out of the project's skills: root, or an account that can act as root, owns %s, as a run with "
        "sudo can leave it. Ask an administrator to verify this entry and all its names before repairing it. "
        "For an unsafe link, have them remove only the link and leave its target unchanged"
    ),
    # The two below are entries of a library a link leads to, which the user
    # can't change.
    SkillCopySkip.ROOTS_WRITABLE: (
        "Left %s out of the project's skills: %s belongs to root, or to an account that can act as root, in a "
        "library a link leads to, and its group or others can write it, so another account may have changed it. "
        "Whoever owns it can take that access away with chmod go-w"
    ),
    SkillCopySkip.ROOTS_UNREADABLE: (
        "Left %s out of the project's skills: %s belongs to root, or to an account that can act as root, in a "
        "library a link leads to, and your account can't read it"
    ),
    SkillCopySkip.NOT_A_FILE_OR_FOLDER: (
        "Left %s out of the project's skills: %s is neither a file nor a folder"
    ),
    SkillCopySkip.NOT_A_FOLDER: (
        "Left %s out of the project's skills: %s is a file, or a link to a file, not a folder. Make it a folder "
        "of yours, or a link to one"
    ),
    SkillCopySkip.VIRTUAL_ENVIRONMENT: (
        "Left %s out of the project's skills: %s is a Python virtual environment, as its pyvenv.cfg shows, "
        "and Cowork doesn't copy one. Make the environment in a folder of its own, such as .venv in the skill"
    ),
    SkillCopySkip.OTHER_DEVICE: (
        "Left %s out of the project's skills: %s is a folder another disk is mounted on, which Cowork doesn't copy"
    ),
    SkillCopySkip.OVER_SIZE_CAP: (
        f"Left %s out of the project's skills: %s is larger than the {SKILL_COPY_FILE_MAX_BYTES:,} bytes "
        "a turn copies of one file"
    ),
    # Logged once per run (_warn_project_skill_past_the_totals).
    SkillCopySkip.OVER_TOTAL: (
        "Left %s out of the project's skills: %s comes past the totals a turn copies, in name order: "
        f"{SKILL_COPY_SKILL_MAX_BYTES:,} bytes and {SKILL_COPY_SKILL_MAX_ENTRIES:,} files and folders of one "
        f"skill, and {SKILL_COPY_TURN_MAX_BYTES:,} bytes and {SKILL_COPY_TURN_MAX_ENTRIES:,} files and folders "
        "of all the project's skills"
    ),
}

#: The warning for a skill a turn has without some of its files, past the
#: copy's limits. anton reads a skill's SKILL.md, stats.json and the files at
#: its top, so the skill still works, and the line is logged once per run.
_SKILL_COPIED_IN_PART = (
    "Copied %s without some of its files: a turn copies at most "
    f"{SKILL_COPY_FILE_MAX_BYTES:,} bytes of one file, {SKILL_COPY_SKILL_MAX_BYTES:,} bytes and "
    f"{SKILL_COPY_SKILL_MAX_ENTRIES:,} files and folders of one skill, and {SKILL_COPY_TURN_MAX_BYTES:,} bytes "
    f"and {SKILL_COPY_TURN_MAX_ENTRIES:,} files and folders of all the project's skills, in name order. "
    "The skill's SKILL.md and stats.json count toward neither total"
)


#: The reasons an entry is past the copy's limits (_SKILL_COPIED_IN_PART).
_PAST_THE_LIMITS = frozenset({SkillCopySkip.OVER_SIZE_CAP, SkillCopySkip.OVER_TOTAL})


@cache
def _warn_project_skill_copied_in_part(shown: str) -> None:
    """Warn once per run that the turn copied the skill named ``shown`` from ``~`` without the files past the copy's limits."""
    logger.warning(
        _SKILL_COPIED_IN_PART, shown, extra={"event": "project_skill_copied_in_part", "reason": "over_size_cap"}
    )


@cache
def _warn_project_skill_past_the_totals(skill: str, entry: str) -> None:
    """Warn once per run that the turn left out the entry at the top of skills/, ``skill``, named from ``~``, past the copy's totals; ``entry`` is the same entry.

    The totals cut the same entries at each turn, so the line is logged once
    per run, as for a skill copied in part.
    """
    logger.warning(
        _SKILL_LEFT_OUT[SkillCopySkip.OVER_TOTAL],
        skill,
        entry,
        extra={"event": "project_skill_left_out", "reason": SkillCopySkip.OVER_TOTAL.value},
    )


def _report_project_skills(outcomes: list[SkillCopyOutcome]) -> None:
    """Log what the turn's copy of the project's skills left out.

    A skill left out whole gets a warning that says why (_SKILL_LEFT_OUT),
    a skill folder that is itself a Python virtual environment included,
    except an entry the copy leaves out by its name, such as .git, which is
    no skill, and an entry past the copy's totals, which gets one warning
    per run that names the totals (_warn_project_skill_past_the_totals). A
    skill the turn has without the files past the copy's limits gets one
    warning per run (_warn_project_skill_copied_in_part), and one without
    some other entries, such as a link to nothing, one debug line.
    """
    for outcome in outcomes:
        if outcome.left_out is not None and outcome.left_out.reason is SkillCopySkip.EXCLUDED:
            logger.debug(
                "Left %s out of the project's skills by its name",
                shown_from_home(outcome.skill),
                extra={"event": "project_skill_entries_left_out", "reason": SkillCopySkip.EXCLUDED.value},
            )
        elif outcome.left_out is not None and outcome.left_out.reason is SkillCopySkip.OVER_TOTAL:
            _warn_project_skill_past_the_totals(shown_from_home(outcome.skill), shown_from_home(outcome.left_out.path))
        elif outcome.left_out is not None:
            logger.warning(
                _SKILL_LEFT_OUT[outcome.left_out.reason],
                shown_from_home(outcome.skill),
                shown_from_home(outcome.left_out.path),
                extra={"event": "project_skill_left_out", "reason": outcome.left_out.reason.value},
            )
        elif outcome.skipped:
            if any(skipped.reason in _PAST_THE_LIMITS for skipped in outcome.skipped):
                _warn_project_skill_copied_in_part(shown_from_home(outcome.skill))
            first = outcome.skipped[0]
            logger.debug(
                "Copied %s without %s of its entries, among them %s (%s)",
                shown_from_home(outcome.skill),
                len(outcome.skipped),
                shown_from_home(first.path),
                first.reason.value,
                extra={"event": "project_skill_entries_left_out", "reason": first.reason.value},
            )


def _inside_project(base: Path, *, folder: Path) -> Path:
    """``folder``, the agent's context folder (anton's context_dir, which
    ANTON_CONTEXT_DIR sets), written below the project at ``base`` so
    _make_project_folder makes it without following links. anton resolves
    the folder against the resolved project, so a folder below ``base``
    resolved counts as inside too.

    The harness calls it under the code sandbox, where the server makes no
    folder of its own outside the project: a folder outside it raises
    RuntimeError naming the setting.
    """
    folder = Path(os.path.abspath(folder))
    for root in (Path(os.path.abspath(base)), Path(os.path.realpath(base))):
        if folder.is_relative_to(root):
            return base / folder.relative_to(root)
    raise RuntimeError(
        f"The agent's context folder {folder} is outside the project {base}, and under "
        "COWORK_CODE_SANDBOX=landlock the server makes its folders only inside the "
        "project. Unset ANTON_CONTEXT_DIR, or set it to a folder inside the project."
    )


settings = AntonHarnessSettings()


def _anton_approval_kind() -> str | None:
    """anton's approval capability, or None for an anton that predates it.
    Such an anton's artifact brief reads any elicitor as someone who can
    confirm it, so a scheduled run there gets no elicitor. Read with
    getattr, so the anton floor doesn't move."""
    from anton.core.interaction import elicit

    return getattr(elicit, "APPROVAL_KIND", None)


def build_elicitor(
    conversation_id: str, *, interactive: bool = True, write_approval: bool = False
):
    """The question strategy for this conversation's turn.

    With questions off (COWORK_ASK_USER_ENABLED=false) it is None, the kill
    switch: anton registers `ask_user` only when an elicitor supports
    "choice", so the model reverts to asking in plain text with no
    silent-failure window. No write waits on a card there either, because
    check_write_approval_startup refuses to start the server with
    ANTON_WRITE_APPROVAL on and questions off.

    An interactive turn gets an elicitor that takes "choice": the model's
    questions, the browser hand-over and the confirmation cards reach the
    person watching the turn.

    ``write_approval`` is the turn's own AntonSettings.write_approval, the
    value anton's write gate reads, not this server's import-time settings.

    A scheduled run (``interactive`` False) with ``write_approval`` on gets
    an elicitor that takes only approval cards (anton's APPROVAL_KIND). A
    person who opens the run can still approve a held write. A question, a
    browser hand-over or a tool's own confirmation card (confirm_card) still
    comes back at once, because the elicitor doesn't take "choice": nobody
    waits to answer them, so they would only wait out their timeout. anton's
    write gate remembers a card nobody answered (WriteGate.unanswered, which
    ask_approval_choice sets and reads for every approval card) and refuses
    the turn's later cards without asking, so the run waits out one card at
    most.

    On an anton that predates APPROVAL_KIND, a scheduled run gets no
    elicitor even with ``write_approval`` on. That anton's artifact brief
    reads any elicitor as someone who can confirm it, so an approvals-only
    elicitor would stop a changed repeat brief at its confirmation. With no
    elicitor, that anton refuses the held write at once.

    A scheduled run with ``write_approval`` off gets None. With no write
    gate, nothing remembers an unanswered card, so each approval card the run
    raises, such as a browser step, would wait out its timeout with nobody
    watching.

    The kill switch holds only as long as the ChatSessionConfig built from
    this value is not also given a `console`: with elicitor=None and a
    console present, anton constructs its own CLIElicitor (which does
    support "choice"), silently reopening the switch. See
    tests/test_ask_user_flag.py for the guard.
    """
    if not get_app_settings().ask_user_enabled:
        return None
    from cowork.harnesses.anton_harness.elicitor import CoworkElicitor
    from cowork.streaming.answers import broker

    # timeout_s deliberately not passed: elicitor.DEFAULT_TIMEOUT_S is the one
    # place the number lives, so this call site does not restate it.
    if not interactive:
        approval_kind = _anton_approval_kind()
        if not write_approval or approval_kind is None:
            return None
        return CoworkElicitor(conversation_id, broker, supported_kinds=(approval_kind,))
    return CoworkElicitor(conversation_id, broker)


def _split_turn_into_rows(history_slice: list) -> list[dict]:
    """Extract this turn's tool block-rows from anton's raw history slice.

    Delegates to anton rather than reimplementing: the pod entrypoint
    (`anton.cloud_turn.__main__`) builds the same rows for a cloud turn, and the
    two must agree byte for byte. Desktop and SaaS read the same `messages`
    table, so a divergence would not fail here — it would surface as an invalid
    tool_use -> tool_result sequence many turns later, in whichever path did not
    write the row. anton owns the implementation (ENG-1808) and the turn's
    messages (`ChatSession.turn_messages`). The cancel guard stays on this
    side, which is the only side that knows whether a turn ended cleanly, and
    so does the choice to store no rows for a turn that compacted
    (`_captured_turn_history`).

    Imported inside the function, like every other anton import in this file.
    `anton.cloud_turn.__init__` re-exports the pod entrypoint's contract and
    session builder, so a module-level import here would pull
    `anton.cloud_turn.session` into every process that merely loads this
    harness — the pod's session machinery, which the desktop path never uses.
    The function itself has no imports of its own beyond `__future__`.
    """
    from anton.cloud_turn.history_rows import split_turn_into_rows

    return split_turn_into_rows(history_slice)


def _narration(message: dict) -> list[str]:
    content = message.get("content")
    if message.get("role") != "assistant" or not isinstance(content, list):
        return []
    return [b["text"] for b in content if isinstance(b, dict) and b.get("type") == "text" and isinstance(b.get("text"), str)]


def _joined_rounds(texts: list[str]) -> str:
    """The rounds' text as the stream formatter joins it into the answer."""
    joined = ""
    for text in texts:
        if joined and not joined.endswith("\n\n"):
            joined += "\n\n"
        joined += text
    return joined


def _without_repeated_narration(history: list[dict]) -> list[dict]:
    """Replay each turn as the model saw it live.

    A turn's tool rows keep the text written beside each tool call, and its
    answer row repeats all of that text before the final reply. When the answer
    starts with exactly those rounds, only the final reply is replayed, which
    makes the history byte-identical to the live one and keeps the prompt cache
    valid across turns. Otherwise the text is dropped from the tool rows, so
    they replay like rows saved before this change.
    """
    out: list[dict] = []
    narrated_at: list[int] = []
    for message in history:
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(b, dict) and b.get("type") in ("tool_use", "tool_result") for b in content
        ):
            if _narration(message):
                narrated_at.append(len(out))
            out.append(message)
            continue
        if message.get("role") == "assistant" and isinstance(content, str) and narrated_at:
            lead = _joined_rounds([t for i in narrated_at for t in _narration(out[i])])
            rest = content[len(lead):] if content.startswith(lead) else None
            if rest is not None and lead and not lead.endswith("\n\n") and rest:
                rest = rest[2:] if rest.startswith("\n\n") else None
            # Live anton appends no empty reply, so an empty one cannot match.
            if not rest:
                for i in narrated_at:
                    out[i] = {**out[i], "content": [
                        b for b in out[i]["content"] if not (isinstance(b, dict) and b.get("type") == "text")
                    ]}
            else:
                message = {**message, "content": rest}
            narrated_at = []
        elif message.get("role") == "user":
            narrated_at = []
        out.append(message)
    return out


def _captured_turn_history(*, session: "ChatSession", seed_len: int | None, compacted: bool) -> TurnHistory | None:
    """The tool block-rows of a turn that completed cleanly, or None when it
    has none.

    They come from `ChatSession.turn_messages()`, which holds every message
    the turn appended, those a mid-turn compaction or hard truncation folded
    out of `session.history` included. A turn that compacted ran near or over
    the model's context window, and rows this process captures have no size
    cap (`reject_unreplayable_tool_rows` in cowork/handlers/_turn_history.py),
    so its rows are read and not stored: the formatter finds the answer's
    figures in them, and the next turn replays this one as text only. A turn
    that did not compact stores its rows.

    An anton without `turn_messages` (a local editable anton older than
    mindsdb/anton#585) gets the slice of `session.history` past `seed_len`,
    and no rows after a compaction: the compaction replaced the list, so the
    slice could drop rows or keep a tool_result whose tool_use was folded
    away. A session with neither
    `turn_messages` nor `history` has no rows.
    """
    if hasattr(session, "turn_messages"):
        turn_slice = session.turn_messages()
    elif seed_len is not None and not compacted:
        turn_slice = session.history[seed_len:]
    else:
        return None
    # Drop this turn's user input (and anything before the first assistant
    # message) so the slice starts where the model replied.
    while turn_slice and (
        not isinstance(turn_slice[0], dict)
        or turn_slice[0].get("role") != "assistant"
    ):
        turn_slice = turn_slice[1:]
    rows = _split_turn_into_rows(turn_slice)
    if not rows:
        return None
    return TurnHistory(rows=[], read=rows) if compacted else TurnHistory(rows=rows)


def _turn_revision_summaries(session, seed_len: int | None, request: str):
    """What this turn says about the artifacts it changed, for their revision
    labels (revision_summaries): the editor's summaries and the final reply
    from the turn's part of session.history, and the request. None when the
    history can't be read; the revisions then keep the generic label."""
    from cowork.services.revision_summaries import summaries_from_messages

    try:
        history = list(getattr(session, "history", None) or [])
        # A compaction mid-turn replaces the list; its tail is then the turn.
        turn = history[seed_len:] if seed_len is not None and seed_len <= len(history) else history[-40:]
        return summaries_from_messages(turn, request=request)
    except Exception:
        logger.warning("Could not read this turn's edits for the revision labels", exc_info=True)
        return None


def _turn_progress(*, session: "ChatSession", seed_len: int | None) -> list[str]:
    """The running turn's last steps as Jev reads them when it decides where
    a message sent mid-turn goes. Read from the same messages
    `_captured_turn_history` stores."""
    from cowork.handlers.response_routing import progress_lines

    if hasattr(session, "turn_messages"):
        return progress_lines(session.turn_messages())
    if seed_len is not None:
        return progress_lines(session.history[seed_len:])
    return []


def _turn_memory_read(*, session: "ChatSession", learns: bool) -> TurnMemoryRead | None:
    """What the turn's prompt held from learned memory, or None before anton
    has built the prompt (ChatSession.memory_read stays None until then) and
    on an anton build, or a test double, without ChatSession.memory_read.

    ``learns`` is the turn's memory layout's (BuiltChatSession.learns). A
    layout that may not learn hands anton two empty scratch tiers, so the turn
    read nobody's learned memory, whatever anton reports for them.
    """
    read = getattr(session, "memory_read", None)
    if read is None:
        return None
    return TurnMemoryRead(read=read.learned and learns, entries=read.entries)


def _left_out_connections_guidance(disabled_connections: list[dict]) -> str:
    """Tell a scheduled run which connections its task leaves out, so a run
    that needed one says which instead of failing vaguely."""
    names = ", ".join(f"{d['name']} ({d['engine']})" for d in disabled_connections)
    return (
        "\n\n## Connections this task leaves out\n"
        f"This scheduled task is set not to use: {names}. If the task needs one of them, "
        "don't work around it: say which connection it needs, and that it can be turned back "
        "on in the task's settings.\n"
    )


def _picked_files_guidance(picked_by_connection: dict[str, list[dict]]) -> str:
    """Prompt text naming the Google-Picker-granted Drive files, or "".

    A plain files.list()/files.search() call does NOT return these files (the
    google_drive connector's drive.file scope only covers files the app
    created itself, plus these specifically granted ones), so the agent has
    to be told about them by name. The general Drive API rules
    (supportsAllDrives, corpora) are not here: they apply to every Drive
    connection and come from google_drive.json's usage_notes.
    """
    if not picked_by_connection:
        return ""

    def _describe(f: dict, conn_name: str) -> str:
        line = f"- {f.get('name', 'untitled')} (id: {f.get('id')}, connection: {conn_name}"
        resource_key = f.get("resourceKey") or f.get("resource_key")
        if resource_key:
            line += f", resourceKey: {resource_key}"
        return line + ")"

    picked_lines = [
        _describe(f, conn_name)
        for conn_name, files in picked_by_connection.items()
        for f in files
    ]
    return (
        "\n\nIMPORTANT — additional Google Drive files the user has explicitly granted "
        "access to via the Google Picker, which a plain files.list()/files.search() call "
        "will NOT return (the google_drive connector's scope only covers files this app "
        "created itself, plus these specifically granted ones):\n"
        + "\n".join(picked_lines)
        + "\nWhenever you list, search, or enumerate Drive files for the user, you MUST "
        "include every file above IN ADDITION to whatever files.list()/files.search() "
        "returns — do not report only the API call's results. To read one of these "
        "files' content, call files.get(fileId=...) directly with its id above; do not "
        "expect it to appear in a files.list() response first. If a file above has a "
        "resourceKey listed, you MUST send it or the call will fail with a 404 notFound "
        "even though access was actually granted — either add header "
        "'X-Goog-Drive-Resource-Keys: <id>/<resourceKey>' to the request, or pass "
        "resourceKey=<resourceKey> as a query parameter."
    )


def _learns_this_turn(conversation, learns: bool) -> bool:
    """Whether the turn may write memory: its layout's say, except on a
    model-comparison side, which reads memory like any task but never writes
    it, since two agents on the same task would each record the same lessons."""
    # Factory desktop supplies this field even while signed out. Its memory
    # modes enable proposals reviewed by the window, never autonomous learning.
    if factory_desktop_owner() is not None:
        return False
    if is_comparison_sandbox(getattr(getattr(conversation, "project", None), "name", None)):
        return False
    return learns


def _turn_style_context(channel: ChannelContext | None) -> str:
    """Lead block of the system-prompt suffix: desktop guidance for UI turns,
    support-chat guidance for channel turns.

    Both branches name how a finished file reaches the user: the channel branch
    says "I'm sending the file", the UI branch points at the Live Artifacts
    panel. Without the UI half, anton pasted the artifact's local path as a
    markdown link — inert in chat (ENG-1636).

    The UI branch is asserted byte-for-byte by test_channel_context.py
    (cache-stable prompt prefix) — change both together.
    """
    if channel is None:
        return (
            "The Cowork UI displays progress, tool usage, and actions "
            "as separate structured activity rows, so do not narrate each step "
            "(\"let me check\", \"now I'll query\"). When a request needs tool work, "
            "open your reply with one short sentence telling the user what you are "
            "about to do; after that, keep assistant text focused on the user-facing "
            "answer. "
            "Files you create as artifacts appear automatically in the Live Artifacts "
            "panel beside the chat, where the user previews them and uses the Download "
            "control (and Open, on desktop). When a file is ready, tell the user it is "
            "in the Live Artifacts panel and can be downloaded there — do NOT hand them "
            "its location on disk. Never put a file's local path (for example "
            "C:\\Users\\... or /Users/...) into your reply as a markdown link or as "
            "text: such a link does nothing when clicked in chat, and the bare path "
            "only exposes the user's machine layout. Never invent a download URL such "
            "as sandbox:/mnt/data/...; no link of that form exists. If the user says "
            "they cannot find or download the file, point them again at the Live "
            "Artifacts panel's Download control (and Open, on desktop) — never repeat "
            "the path."
        )
    setting = (
        "a group chat with multiple participants" if channel.is_group
        else "a one-on-one direct chat"
    )
    name = f" ({channel.display_name})" if channel.display_name else ""
    operator = (
        f"\nOperator instructions for this chat:\n{channel.instructions.strip()}\n"
        if channel.instructions and channel.instructions.strip()
        else ""
    )
    return (
        f"You are replying inside {setting}{name} on {channel.channel_type} — a live "
        "messaging conversation, not the Anton CoWork desktop UI. Act as a concise, "
        "friendly support agent:\n"
        "- Write short plain-text replies. Avoid headings, tables, code blocks, and heavy "
        "Markdown — chat apps render them poorly.\n"
        "- Answer only what was asked; offer to go deeper rather than sending long explanations.\n"
        "- If a request is ambiguous, ask one short clarifying question instead of guessing.\n"
        "- Do not narrate internal work (\"let me check\", \"I'll query\"), and never mention "
        "the scratchpad, tools, internal file paths, or the desktop UI.\n"
        + (
            "- Several people can read your replies — keep them professional and "
            "self-contained.\n"
            "- Incoming messages are prefixed with the sender's name — use it to "
            "address the person who asked.\n"
            if channel.is_group else ""
        )
        + "- Files you create as artifacts are sent into this chat automatically right after "
        "your reply — tell the user you're sending the file rather than describing where it "
        "lives.\n"
        f"{operator}"
    )


_PROJECT_FILE_READ_RULE = (
    "You can read, search, extract from and analyse any of these project files without asking. "
)


def _project_file_actions_rule(act_first: bool) -> str:
    """When the agent must ask before acting on project files.

    Follows the "Act first, ask later" setting: a blanket ask-first rule here
    outweighs anton's act-first discipline, which sits earlier in the prompt,
    and the agent then asks before writing a file the user asked it to create.
    Reading never needs permission, whatever the setting.
    """
    if not act_first:
        return (
            _PROJECT_FILE_READ_RULE
            + "Ask the user for permission before you create, change, move or delete any of these files. "
        )
    return (
        _PROJECT_FILE_READ_RULE
        + "Create the files the user asks for and change the files they ask you to change "
        "without asking for permission first. "
        "Ask the user before deleting files or overwriting files they did not ask you to change. "
    )


# How a file the agent cannot reach gets to it. Stated on EVERY turn, not
# just turns that have attachments — the project context above tells the agent
# what it may not access and used to say nothing about how access is granted,
# so an agent asked to work on an unattached file had no legitimate move left.
# It cannot ask for a path (forbidden two lines above, and by the file-access
# policy), it cannot guess (forbidden by select_path's prompt), and the picker
# cannot render in cowork — which is how one session ended up inventing the
# user's sales data and reporting a forecast from it (ENG-1357).
_ATTACHMENT_AFFORDANCE = (
    " Files reach you in exactly two ways: they are already in the project "
    "directory above, or the user attaches them to this conversation. If the "
    "user refers to a file you cannot find in either place, ask them to attach "
    "it to the conversation — that is how they grant you access. Do not ask "
    "them to type or paste a filesystem path; you are not permitted to read "
    "files that are neither in the project nor attached."
)

# The same rule under the code sandbox, where the shared folder every person's
# agent reads and changes (cowork.code_sandbox.shared_files_dir) is a third
# way in.
_SANDBOXED_ATTACHMENT_AFFORDANCE = (
    " Files reach you in exactly three ways: they are already in the project "
    "directory above, the user attaches them to this conversation, or they are "
    "in the shared folder at `{shared}`. If the user refers to a file you cannot "
    "find in any of these places, ask them to attach it to the conversation, "
    "which is how they grant you access. Do not ask them to type or paste a "
    "filesystem path; you are not permitted to read files that are not in the "
    "project, attached, or in the shared folder."
)


# The same rule for a Factory agent, whose files are the folders Factory
# assigned it (_factory_file_access_rules), not the Project folder.
_FACTORY_ATTACHMENT_AFFORDANCE = (
    " Files reach you in exactly two ways: they are already in a folder assigned "
    "to you above, or the user attaches them to this conversation. If the user "
    "refers to a file you cannot find in either place, ask them to attach it to "
    "the conversation, which is how they grant you access. Do not ask them to "
    "type or paste a filesystem path; you are not permitted to read files that "
    "are neither in your assigned folders nor attached."
)

_SANDBOXED_FACTORY_ATTACHMENT_AFFORDANCE = (
    " Files reach you in exactly three ways: they are already in a folder assigned "
    "to you above, the user attaches them to this conversation, or they are in "
    "the shared folder at `{shared}`. If the user refers to a file you cannot "
    "find in any of these places, ask them to attach it to the conversation, "
    "which is how they grant you access. Do not ask them to type or paste a "
    "filesystem path; you are not permitted to read files that are not in your "
    "assigned folders, attached, or in the shared folder."
)


def _attachment_affordance(*, factory: bool = False) -> str:
    """How a file the agent cannot reach gets to it: _ATTACHMENT_AFFORDANCE,
    or under the code sandbox _SANDBOXED_ATTACHMENT_AFFORDANCE. A Factory
    agent's (``factory``) names its assigned folders in place of the project."""
    if not code_sandbox_on():
        return _FACTORY_ATTACHMENT_AFFORDANCE if factory else _ATTACHMENT_AFFORDANCE
    template = _SANDBOXED_FACTORY_ATTACHMENT_AFFORDANCE if factory else _SANDBOXED_ATTACHMENT_AFFORDANCE
    return template.format(shared=shared_files_dir())


# What the agent may reach beside the project, in the project context.
_OTHER_FILES_RULE = (
    "The only other files that you are allowed to access are any items that are attached to the conversation. "
    "Access to any files not attached to the conversation or located outside the project is strictly forbidden. "
)

# Whose the code sandbox's shared folder is, and how to use it.
_SHARED_FOLDER_USE = (
    "Every person's agent on this deployment can read and change the shared folder: use it to hand files "
    "to other people, never put anything private there, and read and write it in the scratchpad."
)


def _other_files_rule(*, sandboxed: bool) -> str:
    """_OTHER_FILES_RULE, or under the code sandbox the same rule with the
    shared folder allowed, named, and said to be every person's agent's."""
    if not sandboxed:
        return _OTHER_FILES_RULE
    return (
        "The only other files that you are allowed to access are any items that are attached to the conversation, "
        f"and the files in the shared folder at `{shared_files_dir()}`. "
        f"{_SHARED_FOLDER_USE} "
        "Access to any other files outside the project is strictly forbidden. "
    )


# What the agent hears about long-running services under the code sandbox, in
# place of the full-stack artifact and `launch_backend`, which anton refuses
# there.
_SANDBOXED_BACKENDS_RULE = (
    "App backends are off on this deployment because your code runs in a sandbox, so never "
    "build a full-stack artifact or call `launch_backend`; build static artifacts instead. "
    "Never give the person a runtime-local address such as `127.0.0.1:<port>` or "
    "`localhost:<port>`, which their browser can't open: point them to the artifact in Cowork, "
    "or to the link `publish_or_preview` returns, even when that link is on a `.localhost` name."
)

# What the agent hears about long-running services with live apps on
# (cowork.code_sandbox.live_apps_on): a full-stack artifact runs as a live app
# in an app slot outside this server, which anton launches.
_LIVE_APPS_RULE = (
    "Live apps are on: a full-stack artifact runs as a live app in an app slot outside this server, "
    "at its own address, and only the person who launched it can open it. Build a full-stack app "
    "with `generate_artifact`, which launches it; start one you built by hand with `launch_backend`, "
    "and call it again to relaunch a stopped app. A cell that changes a running app's files "
    "relaunches it by itself. The person approves an app's first launch, and each relaunch after "
    "its backend, its requirements or its connections change. Give the address from "
    "the launch result as visible text in backticks, never a `127.0.0.1` or `localhost:<port>` "
    "address. When a launch names a connection that is missing or not approved, ask the person to "
    "add it or rename theirs to match, or their operator to approve it. When a launch is refused "
    "because every app slot is taken, tell the person who holds each slot and since when, and that "
    "they can wait or ask their operator for more slots. Before the first launch of an app someone "
    "let the person duplicate, read its `backend.py` and tell the person what it reads and what it "
    "writes. When the relay refuses a call that writes, say the connection is approved for reads "
    "only, and that the operator can approve it for writes. "
)


def _live_apps_rule(apps: TurnLiveApps | None) -> str:
    """_LIVE_APPS_RULE, then the turn's own live apps: the copies in its
    project, the person's running apps, and each stop they haven't heard of."""
    rule = _LIVE_APPS_RULE
    if apps is None:
        return rule
    if apps.received:
        copies = "; ".join(f"`{app.slug}`, from {prompt_email(app.owner_email)}" for app in apps.received)
        rule += f"Apps someone let the person duplicate, copied into this project and not launched yet: {copies}. "
    for app in apps.running:
        rule += f"The person's live app `{app.slug}` is running at `{app.address}`. "
    for app in apps.stopped:
        stopped_at = stop_time_text(app.stopped_at or app.started_at)
        rule += (
            f"The person's live app `{app.slug}` stopped at {stopped_at} since their last "
            f"message: {app.stop_text}. Tell them once, and offer to relaunch it. "
        )
    return rule


def _factory_agent_scope(*, session_id: str) -> "SessionScope | None":
    """The scope of the Factory Anton agent whose turn runs in this context: the
    launch the turn's observer read once at the turn's start and pinned for its
    records (``anton_events.turn_launch``). The turn's tools and its records
    therefore name the same launch. Any other chat gets None, and so does a
    turn whose launch read failed, which the observer logs and leaves
    unrecorded, so the chat still answers."""
    from cowork.factory.anton_events import turn_launch

    launch = turn_launch()
    return launch.tool_scope if launch is not None and launch.scope.session_id == session_id else None


def _factory_skill_dirs(session_id: str) -> dict[str, Path]:
    """The skills pinned by this Factory launch. Older launches have no manifest."""
    from cowork.coding.skill_layers import read_bundle
    from cowork.coding.skill_models import SKILL_LIBRARY_FOLDER, SNAPSHOTS_FOLDER
    from cowork.common.paths import desktop_coding_root

    from cowork.factory.anton_events import turn_launch
    from cowork.factory.anton_launch import verified_anton_skills

    launch = turn_launch()
    if launch is not None and launch.scope.session_id == session_id:
        pinned = verified_anton_skills(session_id, launch.skill_bundle_digest)
        if pinned is not None:
            return dict(pinned)
    snapshot = desktop_coding_root() / SKILL_LIBRARY_FOLDER / SNAPSHOTS_FOLDER / session_id
    try:
        bundle = read_bundle(snapshot=snapshot)
    except FileNotFoundError:
        return {}
    return {skill.name: snapshot / skill.name for skill in bundle.skills}


async def _turn_zdr_state(user) -> ZdrState:
    """ZDR for this in-process turn's org, asked with the stored MindsHub key; UNKNOWN when the read fails."""
    from cowork.services.mindshub_zdr import zdr_state_for

    try:
        return await zdr_state_for(scope=_units_scope(), settings=user)
    except Exception:
        logger.warning("Could not read ZDR for the turn", exc_info=True)
        return ZdrState.UNKNOWN


async def _turn_zdr_on(user) -> bool:
    """``_turn_zdr_state`` as a yes/no; unknown counts as on (it only keeps Jev and the browser off)."""
    return await _turn_zdr_state(user) is not ZdrState.OFF


def _units_scope() -> TenantScope:
    """The scope a turn's own database units run under: the one its settings
    resolve against (use_settings_scope). stream_response runs only in local
    mode, where an unbound scope is LOCAL_SCOPE, as get_user_settings has it."""
    return current_settings_scope() or LOCAL_SCOPE


@dataclass(frozen=True)
class _AttachedFile:
    """An attachment's stored path and file name, as a database unit read them,
    and its copy inside the project (``staged``, "" when there is none)."""

    path: str
    filename: str
    staged: str = ""
    # The file's id: the turn's `[image n]` labels name it (ENG-5498).
    file_id: str = ""
    # An image's web copy in the project, uniquely named and scaled for a page
    # (FileService.stage_web_images), "" when there is none.
    web: str = ""

    @property
    def usable_path(self) -> str:
        """The path to hand the agent: the copy in the project when there is one.

        The stored file sits in the files store, outside the project; on a
        server whose store is partitioned (``<root>/<partition>/files/...``)
        anton's generate_artifact refuses it as outside the workspace, so an
        uploaded screenshot never reaches a page (ENG-5493). The project copy
        is inside the workspace, where every anton tool takes it.
        """
        return self.web or self.staged or self.path


def _attached_files(
    session: ScopedSession, *, conversation_id: UUID, project_path: str | None = None,
) -> list[_AttachedFile]:
    from cowork.services.files import FileService, attachment_purpose, staged_attachment_path

    service = FileService(session)
    if project_path:
        # The same copy a cloud turn gets (responses._produce_remote), made for
        # a turn run here too, every turn, so a file attached at message 4 is
        # still in the project at message 40. Idempotent and best-effort.
        try:
            service.stage_conversation_attachments(conversation_id, project_path)
        except Exception:
            logger.warning(
                "attachments: could not copy the conversation's files into its project",
                exc_info=True, extra=log_context(conversation_id=conversation_id),
            )
    web: dict[str, Path] = {}
    if project_path:
        # Pasted screenshots all arrive as `image.png`, and anton's page builder
        # copies an attached image next to the page by its name and embeds it,
        # with a size budget a retina screenshot can pass alone: an image's
        # web copy is uniquely named and scaled down (ENG-5493).
        try:
            web = service.stage_web_images(conversation_id, project_path)
        except Exception:
            logger.warning(
                "attachments: could not make web copies of the conversation's images",
                exc_info=True, extra=log_context(conversation_id=conversation_id),
            )
    out: list[_AttachedFile] = []
    for row in service.list_file_rows(purpose=attachment_purpose(str(conversation_id))):
        staged = ""
        if project_path and row.path:
            copy = staged_attachment_path(project_path, conversation_id, row.id, Path(row.path).name)
            try:
                if copy is not None and copy.is_file():
                    staged = str(copy)
            except OSError:
                staged = ""
        copy = web.get(str(row.id))
        try:
            web_path = str(copy) if copy is not None and copy.is_file() else ""
        except OSError:
            web_path = ""
        out.append(_AttachedFile(
            path=row.path or "", filename=row.filename, staged=staged, file_id=str(row.id), web=web_path,
        ))
    return out


def _replay_history(session: ScopedSession, *, conversation_id: UUID) -> "ReplayHistory":
    from cowork.services.conversations import ConversationService

    return ConversationService(session).get_replay_history(
        conversation_id, event_roles=SCRATCHPAD_REPLAY_ROLES,
    )


def _archived_messages(session: ScopedSession, *, conversation_id: UUID) -> list[dict]:
    from cowork.services.conversations import ConversationService

    return ConversationService(session).archived_messages(conversation_id)


async def _turn_skills_off_for_me(scope: TenantScope | None) -> frozenset[str]:
    """The skills the turn's person turned off for themselves
    (cowork.services.skill_user_settings.off_for_me), in one database unit.

    No scope on a partitioned deployment names no person, so nothing; the
    desktop's no scope is LOCAL_SCOPE's one person. A failed read logs and
    turns nothing off, rather than failing the turn over a preference. A wait
    for a connection that runs out is the turn's failure, so it propagates.
    """
    from cowork.services.skill_user_settings import off_for_me

    if scope is None:
        if tenant_scope_required():
            return frozenset()
        scope = LOCAL_SCOPE
    try:
        return await run_db(off_for_me, scope=scope)
    except PoolTimeoutError:
        raise
    except Exception:
        logger.exception("turn skills: couldn't read the person's skill settings")
        return frozenset()


async def _read_attachments(
    conversation, *, scope: TenantScope | None, project_path: str | None = None,
) -> list[_AttachedFile] | None:
    """The conversation's attachments, read in a database unit, or None when
    they could not be looked up.

    ``scope`` is the turn's bound scope (use_settings_scope), never one derived
    from the row. No scope on a partitioned deployment (tenant_scope_required)
    is an invariant violation, and so is a conversation of another org or
    person, wherever the scope partitions conversations: both log and list
    nothing. The check keys on conversations, not files: a conversation shared
    across persons carries no org_id, while each person's attachments to it
    are still filtered by the files partition in the read below. A failed read
    logs too. A wait for a connection that runs out is the turn's failure, not
    a missing listing, so it propagates.

    With ``project_path`` (the turn's project folder), the attachments are
    copied into it first and each row carries its copy (``_AttachedFile.staged``).
    """
    try:
        if scope is None:
            if tenant_scope_required():
                logger.warning(
                    "attachments: no tenant scope is bound on a partitioned deployment; "
                    "listing skipped (conversation %s)", conversation.id,
                )
                return None
            scope = LOCAL_SCOPE
        if (
            scope.partitioned_for(PersonalResource.CONVERSATIONS)
            and conversation.org_id != scope.org_id
        ):
            logger.warning(
                "attachments: conversation %s org %r does not match scope org %r — listing skipped",
                conversation.id, conversation.org_id, scope.org_id,
            )
            return None
        return await run_db(
            partial(_attached_files, conversation_id=conversation.id, project_path=project_path), scope=scope,
        )
    except PoolTimeoutError:
        raise
    except Exception:
        # Never crash a turn over attachment context — but don't fail
        # silently either. A swallowed error here is indistinguishable from
        # "no attachments", which is exactly how the agent ends up telling
        # the user no files were uploaded (the Cyberdeck bug this helper
        # exists to fix). Log it so the failure is diagnosable.
        logger.warning(
            "Failed to build conversation attachment context; "
            "the agent will not see attached files this turn",
            exc_info=True,
            extra=log_context(conversation_id=getattr(conversation, "id", None)),
        )
        return None


async def _conversation_attachment_context(conversation, *, scope: TenantScope | None) -> str:
    """Prompt fragment telling the agent which files are attached to this
    conversation, and how the user can attach more.

    Uploads are stored under the files dir (``.cowork/files/<uuid>/<name>``),
    which is OUTSIDE the project workspace. An agent that only scans the
    project root therefore never sees them and wrongly tells the user no
    files were uploaded (the Cyberdeck bug). Handing it the exact paths lets
    it read them on demand on any turn — not just the turn they arrived on.

    Never returns "": every turn carries ``_attachment_affordance()`` so the
    agent always knows attaching is the route to a file it cannot reach
    (ENG-1357). Two distinct outcomes, and the distinction is load-bearing:

    * **Known-empty** (no rows, or none still on disk) — say so, and name
      attachment as the remedy.
    * **Unknown** (no tenant scope in org mode, org mismatch, or a failed
      read; see _read_attachments): emit the affordance ALONE. Asserting
      "no files are attached" here would turn a failure to look into a
      confident false negative, which is the Cyberdeck bug in the other
      direction: the user attached a file and the agent flatly denies it
      exists.
    """
    return _attachment_context_for(
        await _read_attachments(conversation, scope=scope), conversation=conversation,
    )


def _attachment_context_for(rows: list[_AttachedFile] | None, *, conversation, factory: bool = False) -> str:
    """``_conversation_attachment_context`` for rows already read: None is a
    listing that could not be read. ``factory`` gives a Factory agent's
    affordance (_attachment_affordance)."""
    if rows is None:
        return _attachment_affordance(factory=factory)
    # Only list files that still exist on disk — a row whose file was
    # deleted would otherwise hand the agent a dead path to chase.
    # Resolve one row at a time: a single bad row (e.g. a path the OS
    # rejects) must not abort the whole list and hide every OTHER
    # attachment — skip the bad one and keep going.
    attached: list[str] = []
    for row in rows:
        try:
            if row.usable_path and Path(row.usable_path).exists():
                named = f"{row.filename}, file id {row.file_id}" if row.file_id else row.filename
                attached.append(f"  - {row.usable_path}  ({named})")
        except Exception:
            logger.warning(
                "Skipping unresolvable attachment %r while building context for conversation %s",
                row.filename, getattr(conversation, "id", "<unknown>"),
                exc_info=True,
            )
    if not attached:
        return (
            " No files are currently attached to this conversation."
            + _attachment_affordance(factory=factory)
        )
    return (
        " The user has attached the following files to THIS conversation. "
        "Read them directly from these absolute paths whenever the user refers "
        "to uploaded or reference materials, and never report them missing just "
        "because a scan of the project folder didn't list them. To put an "
        "attached image (a screenshot, a logo) into an artifact, pass its path "
        "below, exactly as written, in generate_artifact's `attachments`. When the "
        "user writes [image 1], [image 2]…, the line before each image in their "
        "message names its file id, and the file with that id below is the one "
        "they mean:\n"
        + "\n".join(attached)
    )


def _stored_folder_paths(session: ScopedSession, *, conversation_id: UUID) -> list[str]:
    _conversation, rows = ConversationFolderService(session).list_folders(conversation_id)
    return [row.path for row in rows]


_FOLDER_CHECK_TIMEOUT_S = 5.0


def _usable_folder_paths(paths: list[str], project_path: str | None) -> list[str]:
    """The stored folder paths that still pass the working-folder rules. Touches the filesystem."""
    return [path for path in paths if folder_refusal(path, project_path) is None]


async def _working_folder_paths(conversation, channel_context: ChannelContext | None) -> list[str]:
    """The chat's working folders the agent may use this turn, as absolute paths.

    Read in a database unit of its own, since the harness gets the conversation
    detached. Empty for a channel turn: the people in a Slack or Telegram chat
    are not the desktop user who added the folders. Each folder is checked
    again, so one that vanished or now resolves into Cowork's own data is left
    out. Fails closed: an error offers no folders and is logged. A wait for a
    connection that runs out is the turn's failure, so it propagates.
    """
    if channel_context is not None:
        return []
    try:
        scope = _units_scope()
        if scope.org_mode:
            return []
        paths = await run_db(
            partial(_stored_folder_paths, conversation_id=conversation.id), scope=scope,
        )
        project_path = conversation.project.path if conversation.project else None
        # Each check stats the folder, which can hang on a network share that stopped
        # answering; a timeout offers no folders, through the handler below.
        return await asyncio.wait_for(
            asyncio.to_thread(_usable_folder_paths, paths, project_path),
            timeout=_FOLDER_CHECK_TIMEOUT_S,
        )
    except PoolTimeoutError:
        raise
    except Exception:
        logger.warning(
            "Failed to load working folders for conversation %s; none are offered this turn",
            getattr(conversation, "id", "<unknown>"),
            exc_info=True,
        )
        return []


def _file_access_rules(folder_paths: list[str], *, sandboxed: bool) -> str:
    """The prompt sentences that say which files outside the project are allowed.

    Without working folders this is _other_files_rule's text, so a chat that
    never adds one sends an unchanged prompt.
    """
    if not folder_paths:
        return _other_files_rule(sandboxed=sandboxed)
    return (
        "The only other files that you are allowed to access are any items that are attached to the conversation "
        "and the files in the working folders below. "
        "Access to any files not attached to the conversation and located outside both the project and the "
        "working folders is strictly forbidden. "
    )


def _factory_file_access_rules(
    *, folders: tuple[Path, ...], folder_paths: list[str], sandboxed: bool, read_folders: tuple[Path, ...],
) -> str:
    """The prompt sentences that say which files a Factory agent may reach: every folder Factory assigned it, read
    and write, then what _file_access_rules allows beside an ordinary chat's project, and the images its project's
    Library holds (``AntonTurnWorkspace.read_folders``), read only."""
    others = "any items that are attached to the conversation"
    if folder_paths:
        others += " and the files in the working folders below"
    if read_folders:
        others += f", the images in {', '.join(f'`{folder}`' for folder in read_folders)}, which you may read only"
    shared = ""
    if sandboxed:
        others += f", and the files in the shared folder at `{shared_files_dir()}`"
        shared = " " + _SHARED_FOLDER_USE
    return (
        f"You may read and write the files in every folder assigned to you: {', '.join(map(str, folders))}. "
        f"The only other files that you are allowed to access are {others}, and the artifacts, skill drafts and "
        f"output folder named above.{shared} Access to any other file is strictly forbidden. "
    )


def _works_in_project(*, workspace: "AntonTurnWorkspace", base: Path) -> bool:
    """Whether a Factory agent works in the Project folder itself, as one in a Project with no repository does
    (``cowork.factory.worktrees._no_repository_rows``). Its prompt then names the Project as its files, as an
    ordinary chat's does, since a checkout of its own doesn't exist, with the exceptions in .anton/ that a Factory
    agent's file-access rules name (``_factory_exceptions``)."""
    return workspace.folders[0].resolve() == base.resolve()


def _factory_exceptions(*, artifacts_dir: Path, skill_drafts_dir: Path, output_dir: Path) -> str:
    """The folders under the Project's .anton/ that a Factory agent may reach, which _factory_file_access_rules
    calls "the artifacts, skill drafts and output folder named above". Anton writes its output, such as the
    reading-files skill's extracted text, to the Project's output folder (anton's ``ChatSessionConfig``
    ``output_dir``), never to the checkout."""
    return (
        f"(the artifacts under `{artifacts_dir}`, the skill drafts under `{skill_drafts_dir}` and the output folder "
        f"`{output_dir}` are the exceptions)"
    )


def _factory_project_paragraph(
    *, label: str, folders: tuple[Path, ...], base: Path, exceptions: str, attachments: Path,
) -> str:
    """The opening of a Factory agent's project context: its checkout, its other repositories, and the Project
    folder it must leave alone but for ``exceptions`` (``_factory_exceptions``) and ``attachments``, the folder where
    the turn copies the chat's attachments (``cowork.factory.anton_launch.conversation_folder``), whose paths the
    attachment list hands the agent (``_AttachedFile.usable_path``)."""
    others = f", and your other repositories are {', '.join(map(str, folders[1:]))}" if len(folders) > 1 else ""
    return (
        f"You are operating in the project {label} as a Factory agent. Your checkout is {folders[0]}{others}. "
        "Read and change the work item's files there. "
        # Before the Project sentence: anton caches the rules after "are the exceptions)." for every chat, and moves a
        # later paragraph that names a path, such as this conversation's folder, to the per-chat tail whole.
        f"You may also read the copies of the files attached to this conversation under `{attachments}`. "
        f"The Project folder at {base} is the user's own checkout, which you must not read or change {exceptions}. "
    )


def _working_folders_context(paths: list[str]) -> str:
    """Prompt fragment granting the agent the chat's working folders, or "" for none."""
    if not paths:
        return ""
    listed = "\n".join(f"  - {path}" for path in paths)
    return (
        " The user has also added these working folders to THIS conversation:\n"
        + listed
        + "\nYou may read and write files in them through the scratchpad, using these absolute paths."
        " Before you change, move or delete any file in a working folder, ask the user for permission first."
        " Keep creating artifacts in the project as usual."
        " Leave any .anton/ directory inside a working folder alone."
        " To find or read a file in a working folder, list, search and read it in the scratchpad;"
        " do not use read_text_file or select_path for it, because they cannot open working-folder files."
        " When the user names a file without saying which folder, search the project and every working folder"
        " before saying it is missing. If it is not found, say so and ask; never answer about a different file instead."
    )


@register
class AntonHarness:
    id: str = "anton"
    label: str = "Anton"
    formatter = staticmethod(format_responses_stream)

    async def stream_response(
        self,
        *,
        conversation: Conversation,
        input: list[TextInputBlock | FileInputBlock],
        # Per-conversation model pick (the composer's dropdown) — overrides
        # roles on the planning provider for this call only; see _build_chat_session.
        model: str | None = None,
        # Per-task reasoning-effort pick (the composer's Effort sub-picker) —
        # overrides planning/coding effort for this call only; see
        # _build_chat_session and providers.build_llm_client's effort_override.
        reasoning_effort: str | None = None,
        disabled_connections: list[dict] | None = None,
        # Observability pass-through (see ResponsesRequest / HarnessProvider):
        # forwarded to Anton's per-turn TraceContext so they land on the
        # Langfuse trace the LLM router records. Generic so new eval/telemetry
        # tags or metadata need no change here.
        trace_tags: list[str] | None = None,
        trace_metadata: dict[str, str] | None = None,
        channel_context: ChannelContext | None = None,
        tool_messages: bool = False,
        # Keeps the turn alive while a model call is quiet (see HarnessProvider).
        model_wait: ModelWaitTicker | None = None,
        interactive: bool = True,
        ui_locale: str | None = None,
        # The scheduler's own turn (see HarnessProvider).
        schedule_id: str | None = None,
        docs: bool = False,
        # The handler's ZDR read for this turn; None reads it here (_turn_zdr_state).
        zdr: ZdrState | None = None,
        # The org's brand (see HarnessProvider).
        brand: dict | None = None,
    ) -> AsyncIterator[str]:
        if get_app_settings().tenancy_mode == "org":
            # Org-mode turns must run on the remote worker, never in this
            # process: _build_chat_session below hands the LLM a `scratchpad`
            # tool (anton/core/session.py) that spawns a per-named-venv
            # subprocess and pipes agent-written Python into it, exactly the
            # code execution this whole EFS-hardening task exists to keep out
            # of cowork-server. The remote-turn producer normally routes
            # streaming requests to the worker over Redis (see
            # handlers/responses.py's _select_producer), but two callers
            # reach this method directly, bypassing that gate entirely: the
            # legacy non-streaming branch in handlers/responses.py.handle
            # (ResponsesRequest.stream defaults to False, and any client can
            # leave it unset), and _produce/_run_turn's in-process fallback
            # whenever COWORK_TURN_BACKEND isn't "remote". The channel-ingress
            # runtime (cowork/channels/runtime.py) now routes through the
            # remote gate itself, so this refusal is just a safety net there.
            raise RuntimeError(
                "Turns must run on the remote worker in this deployment; "
                "in-process execution is disabled."
            )
        turn_scratch_dir: Path | None = None
        # Attribute + surface any artifact this turn created or edited. Anton's
        # artifact tools record what they touch as they run
        # (ChatSession.artifacts_touched), and that set — not a bare diff of the
        # artifacts dir — is what bounds the turn's cards: every conversation in
        # a project shares one artifacts directory, so a concurrent sibling
        # turn's brand-new artifact would otherwise land in this turn's diff and
        # be carded onto the wrong conversation (ENG-1933). The dir snapshot is
        # still taken, to tell CREATED from EDITED within that set.
        from cowork.services.task_objects import (
            finalize_turn_skill_drafts,
            record_new_artifacts,
            turn_artifact_changes,
            publish_and_card_turn_artifacts,
            snapshot_artifact_state,
            snapshot_skill_drafts,
            snapshot_stray_skills,
        )
        project_path = Path(conversation.project.path)
        artifacts_base = project_path / ".anton" / "artifacts"
        # Names AND content mtimes: a name diff only reveals artifacts the turn
        # CREATED, and the reconciler must also see the ones it EDITED.
        before_slugs, before_mtimes = await run_efs(
            partial(snapshot_artifact_state, artifacts_base), scope=_units_scope(), deadline=False
        )
        # Capture ids while the conversation is unambiguously attached — the
        # end-of-turn finally must not depend on the session still being live.
        conv_id = conversation.id
        conv_project_id = conversation.project_id
        # Same reason: reading the relation after the turn could hit an expired
        # session, so both of the card's project values are read now. The label
        # is what the card shows, beside project_id which carries the identity
        # (ENG-1676). The name addresses the card's serve URL, because
        # serve_artifact_file (GET /api/v1/artifacts/serve/{project_name}/...)
        # resolves that segment by name, through
        # services.artifacts._project_artifacts_base.
        conv_project_label = display_label(conversation.project)
        conv_project_name = conversation.project.name
        # Skill drafts surface as cards (never auto-saved). Anton has no
        # skill-draft tool (it runs anton-core's own registry), so routing is
        # prompt + dir-diff only — consistent with its artifact flow. The
        # stray-skills relocation in finalize_turn_skill_drafts is the backstop.
        skill_drafts_base = project_path / ".anton" / "skill_drafts"
        before_drafts = snapshot_skill_drafts(skill_drafts_base)
        before_strays = snapshot_stray_skills(project_path / "skills")
        cards: list[ArtifactCard] = []
        skill_drafts: list[dict] = []
        new_slugs: list[str] = []
        touched_slugs: set[str] = set()
        # The revision the turn end captured per touched folder; the inline
        # cards name it (ENG-4684).
        turn_revisions: dict[str, str] = {}
        turn_scope = None
        turn_history: TurnHistory | None = None
        memory_read: TurnMemoryRead | None = None
        session = None
        seed_info: dict | None = None
        # Messages the person adds while the turn runs (ENG-4194); None when
        # the installed anton can't take them.
        addon_channel: AddonChannel | None = None
        # The live-app stops this turn's prompt tells (built.live_app_notices)
        # go back unless the turn finishes, so the person's next turn tells them.
        built: BuiltChatSession | None = None
        turn_finished = False
        # The names the project's artifacts had when a Factory agent's turn
        # started: the turn's end holds the ones that changed since.
        names_before: dict[str, str | None] | None = None
        # True when the turn's checks refused a folder it would use
        # (PrivateFolderRefused), such as the project's .anton: the turn end
        # then reads nothing in .anton, where the refused entry may be.
        folders_refused = False
        # Where this turn's part of session.history starts, once known: the
        # turn end reads its edits and reply there for the revision labels.
        turn_seed_len: int | None = None

        async def record_turn_cleanup():
            nonlocal new_slugs, touched_slugs, turn_scope, skill_drafts, turn_revisions
            if names_before is not None and not folders_refused:
                # A Factory agent's rename waits for the next publish the person allows, whose card names it.
                try:
                    await run_efs(
                        partial(hold_turn_names, artifacts_base, before=names_before), scope=_units_scope(),
                        deadline=False,
                    )
                except Exception:
                    logger.warning(
                        "Could not hold the names this turn gave its artifacts",
                        exc_info=True, extra=log_context(conversation_id=conv_id),
                    )
            if factory_store is not None and (factory_workspace is None or session is None):
                # Acquisition may have completed on the worker just as this turn was cancelled.
                await run_on_unit_threads(lease.close)
            # The live-app stops the turn's prompt told go back unless the
            # turn finished, so the person's next turn tells them. Here, so
            # the same shield covers it and its failure skips nothing.
            if built is not None and built.live_app_notices and not turn_finished:
                try:
                    await release_stop_notices(built.live_app_notices)
                except Exception:
                    logger.warning(
                        "Could not hand back this turn's live-app stop notices",
                        exc_info=True,
                        extra={"event": "live_app_notices_unreleased", **log_context(conversation_id=conv_id)},
                    )
            if session is not None and seed_info is not None and getattr(session, "last_compaction", None) is not None:
                # Best-effort: a missing compaction does not lose the answer.
                try:
                    await run_db(
                        lambda db: self._persist_history_compaction(
                            conversation, session, seed_info, database_session=db,
                        ),
                        scope=_units_scope(),
                    )
                except Exception:
                    logger.exception(
                        "[anton_harness] failed to persist history compaction",
                        extra=log_context(conversation_id=conv_id),
                    )
            if folders_refused:
                # No turn ran, so it made no artifact and no skill draft, and
                # the listing below would read the refused .anton.
                return
            try:
                summaries = _turn_revision_summaries(session, turn_seed_len, question_text(input))
                # It waits on each touched artifact's lock and parses its
                # journal, so it runs off the event loop the server shares.
                changes = await run_efs(
                    partial(
                        turn_artifact_changes,
                        conversation_id=conv_id,
                        artifacts_base=artifacts_base,
                        before=before_slugs,
                        before_mtimes=before_mtimes,
                        tracked_new=getattr(session, "artifacts_touched", None),
                        tracked_edits=getattr(session, "artifacts_touched", None),
                        schedule_id=schedule_id,
                        scope=_units_scope(),
                        summaries=summaries,
                    ),
                    scope=_units_scope(),
                    deadline=False,
                )
                new_slugs, touched_slugs, turn_scope = changes.created, changes.touched, _units_scope()
                turn_revisions = changes.revisions
                if new_slugs:
                    await run_db(
                        partial(
                            record_new_artifacts,
                            conversation_id=conv_id,
                            project_id=conv_project_id,
                            slugs=new_slugs,
                            creator=getattr(conversation, "created_by", None),
                            artifact_ids=changes.created_ids,
                        ),
                        scope=turn_scope,
                    )
            except Exception:
                logger.warning(
                    "Could not index artifacts created this turn",
                    exc_info=True,
                    extra=log_context(
                        conversation_id=conv_id, project_id=conv_project_id, artifact_slugs=new_slugs or None,
                    ),
                )
            skill_drafts = finalize_turn_skill_drafts(project_path, before_drafts, before_strays)

        from cowork.factory.anton_events import registered_anton_store, turn_observer
        from cowork.factory.anton_launch import anton_turn_workspace
        from cowork.factory.worktree_file_routes import SessionWorkingFolders
        from cowork.services.artifact_rename import (
            hold_turn_names, link_titles_below, names_given, sync_turn_link_titles,
        )

        factory_store = registered_anton_store()
        observes_usage = interactive and channel_context is None and schedule_id is None
        observer = turn_observer() if observes_usage else None
        if observer is not None and observer.launch.scope.session_id != str(conv_id):
            observer = None
        lease = ExitStack()
        factory_workspace = None
        try:
            if factory_store is not None:
                workspace = anton_turn_workspace(db_uri=factory_store, conversation_id=str(conv_id),
                                                 project_id=str(conv_project_id))
                factory_workspace = await run_on_unit_threads(partial(lease.enter_context, workspace))
            if factory_workspace is not None:
                names_before = await run_efs(
                    partial(link_titles_below, artifacts_base), scope=_units_scope(), deadline=False,
                )
            if factory_workspace is not None and observes_usage and observer is None:
                # The registry can time out reading the launch. The independent workspace check above
                # still knows this is a Factory agent. Retry before starting any paid model request.
                raise DatabaseBusy("Factory could not open this agent's turn records")
            if observer is not None and not await run_on_unit_threads(observer.wait_for_opener):
                raise DatabaseBusy("Factory could not commit this agent's turn records")
            with observer.usage_context() if observer is not None else nullcontext():
                try:
                    built = await self._build_chat_session(
                        conversation,
                        **({"factory_workspace": factory_workspace} if factory_workspace is not None else {}),
                        model=model,
                        reasoning_effort=reasoning_effort,
                        disabled_connections=disabled_connections or [],
                        channel_context=channel_context,
                        tool_messages=tool_messages,
                        interactive=interactive,
                        ui_locale=ui_locale,
                        docs=docs,
                        zdr=zdr,
                        brand=brand,
                        **({"scheduled": True} if schedule_id is not None else {}),
                    )
                except PrivateFolderRefused:
                    folders_refused = True
                    raise
            session, turn_scratch_dir, seed_info = built.session, built.turn_scratch_dir, built.seed_info
            if model_wait is not None:
                model_wait.attach(session=session)
            # Length of the seeded history, for an anton without
            # `turn_messages`: everything it appends past this index is this
            # turn's block-messages (tool_use / tool_result / text) until a
            # compaction replaces the list (_captured_turn_history). Guarded
            # for that fallback slice only: an anton build (or test double)
            # with neither `turn_messages` nor `.history` skips capture and
            # falls back to text-only replay.
            seed_len = len(session.history) if hasattr(session, "history") else None
            turn_seed_len = seed_len
            compacted = False  # set if anton compacts or hard-truncates history mid-turn
            addon_channel = addons.open(
                str(conv_id), session,
                task=question_text(input),
                progress=partial(_turn_progress, session=session, seed_len=seed_len),
                **({"usage_observer": observer} if observer is not None else {}),
            )
            # Forward trace annotations only if the installed anton's
            # turn_stream accepts them. Every anton this server can start with
            # does (anton #218 predates the anton.core.artifacts.internal_files
            # constants the server imports at startup), so the gate serves only
            # an anton too old to start this server.
            turn_kwargs: dict = {}
            _turn_params = inspect.signature(session.turn_stream).parameters
            if "trace_tags" in _turn_params:
                turn_kwargs["trace_tags"] = trace_tags
            if "trace_metadata" in _turn_params:
                turn_kwargs["trace_metadata"] = trace_metadata
            # A Factory agent saves images in its checkout, outside the project, and its tab reads them through the
            # session's worktree file route, for the signed-in account that route serves, which anton_turn_workspace
            # checked owns this agent.
            working_folders = None
            if factory_workspace is not None and (owner := factory_owner_user_id()):
                working_folders = SessionWorkingFolders(db_uri=factory_store, owner=owner, session_id=str(conv_id))
            yield TurnContext(
                question=question_text(input),
                files=AgentFiles.on_this_server(
                    project_path,
                    project_id=conv_project_id,
                    attachments=await read_conversation_attachments(conversation_id=conv_id, scope=_units_scope()),
                ),
                # A copy: the session appends this turn to its own list.
                history=list(getattr(session, "history", ())),
                # Read from the saved answers, since the session's history is
                # what anton seeds the model with, not the figures' events.
                earlier_answers=await read_earlier_answers(conversation_id=conv_id, scope=_units_scope()),
                working_folders=working_folders,
            )
            # The turn's record of the learned memory it read goes out once,
            # with the first event after anton builds the prompt, which it does
            # before its first model call. A turn that fails or is stopped after
            # anton builds its prompt carries it too.
            try:
                stream = session.turn_stream(self._to_anton_input(input), **turn_kwargs)
                if observer is not None:
                    from cowork.factory.anton_usage import observed_events

                    stream = observed_events(events=stream, observer=observer)
                async for event in stream:
                    # Under context pressure anton summarizes or hard-truncates
                    # history mid-turn, replacing session.history, and says so
                    # with this event.
                    if type(event).__name__ == "StreamContextCompacted":
                        compacted = True
                    yield event
                    if memory_read is None:
                        memory_read = _turn_memory_read(session=session, learns=built.learns)
                        if memory_read is not None:
                            yield memory_read
                    if addon_channel is not None:
                        for addon_event in addon_channel.drain():
                            yield addon_event
            except (Exception, asyncio.CancelledError):
                # A turn that fails or is stopped after anton builds its prompt,
                # before any event after it: the stop usually lands on the first
                # model call. The yield doesn't absorb the cancel, since the
                # bare raise sends it on once the consumer asks for the next
                # event. GeneratorExit isn't caught: a yield during aclose()
                # raises RuntimeError.
                if memory_read is None:
                    memory_read = _turn_memory_read(session=session, learns=built.learns)
                    if memory_read is not None:
                        yield memory_read
                # Added messages the model never saw go back to the app, which
                # runs them next, however the turn ended.
                if addon_channel is not None:
                    for addon_event in addon_channel.take_returned():
                        yield addon_event
                raise
            # A turn that built its prompt and sent no event after it.
            if memory_read is None:
                memory_read = _turn_memory_read(session=session, learns=built.learns)
                if memory_read is not None:
                    yield memory_read
            if addon_channel is not None:
                for addon_event in addon_channel.take_returned():
                    yield addon_event
            # Turn completed cleanly: capture its tool block-rows. Skipped on
            # cancel/error (this line never runs), so a partial turn falls
            # back to text-only replay and anton's own dangling-tool_use
            # sealing keeps its in-memory history valid. A turn that compacted
            # hands its rows to the formatter and stores none.
            turn_history = _captured_turn_history(session=session, seed_len=seed_len, compacted=compacted)
            turn_finished = True
        finally:
            # Keep the worktree lease until the last process that could write
            # it exits, even if the turn itself is cancelled.
            if session is not None:
                if factory_workspace is not None:
                    async def stop_backends_and_release():
                        await session.close_worktree_backends()
                        await run_on_unit_threads(lease.close)

                    close_session_scratchpads(
                        session, owner=f"conversation {conv_id}", after_close=stop_backends_and_release,
                    )
                else:
                    close_session_scratchpads(session, owner=f"conversation {conv_id}")
            if addon_channel is not None:
                addons.close(str(conv_id), addon_channel)
            # A preview check still open when the turn ends resolves to "no
            # answer", and a late answer from the app is a 404.
            preview_checks.close_conversation(str(conv_id))
            if model_wait is not None:
                model_wait.detach()
            if turn_scratch_dir:
                shutil.rmtree(turn_scratch_dir, ignore_errors=True)
            # Every exit records its artifacts. Repeated Stop/shutdown cancels
            # wait for this step, while each database wait runs off the loop.
            await run_to_completion(record_turn_cleanup())
        # Autopublish and cards live in the normal-completion path, matching what
        # cards already did: on Stop/cancel neither runs, and the next turn in this
        # project heals it (if there is one — an abandoned conversation never does).
        # Inline, so the card carries its published URL rather than appearing
        # without one and needing a later refresh.
        cards = await publish_and_card_turn_artifacts(
            artifacts_base,
            new_slugs=new_slugs,
            touched_slugs=touched_slugs,
            revisions=turn_revisions,
            scope=turn_scope,
            project_id=str(conv_project_id) if conv_project_id else None,
            project_name=conv_project_name,
            project_label=conv_project_label,
        )
        for card in cards:
            yield ArtifactCreated(card)
        for draft in skill_drafts:
            yield SkillCreated(draft)
        if turn_history is not None:
            yield turn_history
        # Last, once everything the person waits for is out: a rename the
        # agent made shows on the artifact's shared link too. A Factory
        # agent's doesn't (record_turn_cleanup).
        if factory_workspace is None:
            await sync_turn_link_titles(
                artifacts_base, turn_scope or _units_scope(),
                project_id=str(conv_project_id) if conv_project_id else None,
                tracked=set(getattr(session, "artifacts_touched", None) or ()),
                given=names_given((turn_history.read or turn_history.rows) if turn_history is not None else ()),
            )

    @staticmethod
    def _stamp_message(m) -> dict:
        """Embed a USER message's created_at as a `[YYYY-MM-DD HH:MM] ` prefix
        so the agent always knows WHEN something was said (even resuming a
        conversation days/weeks later). Absolute stamps are fixed per
        message, so the history prefix stays byte-stable across turns
        (cache-safe).

        User-only, matching anton's own live-turn stamping
        (core_agent/anton/core/session.py's _stamp_user_content). An earlier
        version stamped assistant replies too, which meant Anton's own prior
        replies came back to it prefixed with a timestamp in its replayed
        history, and it would imitate that visible convention in new
        output — most visible on short turns like "hi"/"who are you?" with
        little else to anchor generation.

        Also scrubs content before replay via `scrubbed_openai_dump`: anton
        only scrubs a user turn's OWN input as it arrives, not history read
        back from storage, so a credential typed in an earlier turn would
        otherwise reappear unmasked here on every later turn (ENG-1849).
        Vault secrets for the whole conversation are already registered by
        the time this runs (`restore_namespaced_env` above, in
        `_build_chat_session`), so this catches anything vaulted since the
        message was first persisted, not just what was known at persist time.

        Extracted (not an inline closure) so this can be unit-tested
        directly against fake messages, same reasoning as _seed_history.
        """
        om = scrubbed_openai_dump(m)
        created_at = getattr(m, "created_at", None)
        # Naive database timestamps are UTC; aware timestamps must be converted.
        if created_at is not None:
            created_at = (
                created_at.replace(tzinfo=timezone.utc)
                if created_at.tzinfo is None else created_at.astimezone(timezone.utc)
            )
        # Same bytes as anton's live stamp, so the replayed message keeps the prompt cache.
        ts = created_at.strftime("%Y-%m-%d %H:%M") if created_at else None
        if m.role == "user" and ts and isinstance(om.get("content"), str) and om["content"]:
            om["content"] = f"[{ts}] {om['content']}"
        return om

    @staticmethod
    def _seed_history(ordered_messages: list, history_summary: str | None, cutoff_id, stamp) -> tuple[list[dict], dict]:
        """Build initial_history as [summary] + [messages after cutoff] when
        the saved compaction is still valid, else full history.

        Returns `(initial_history, seed_info)` — `seed_info` is what
        `_persist_history_compaction` needs to map this turn's compaction
        result back onto `ordered_messages`.

        Anton's `_summarize_history` never cuts mid tool_use/tool_result pair,
        so `cutoff_id` always lands on a clean boundary: the tail's first
        message is a real user text or an assistant message, never an orphan
        tool_result. That makes the `role == "user"` separator check below
        both safe and sufficient.
        """
        tail_start = 0
        if history_summary and cutoff_id:
            for i, m in enumerate(ordered_messages):
                if m.id == cutoff_id:
                    tail_start = i + 1
                    break
            else:
                history_summary = None  # cutoff message is gone — stale

        tail = _without_repeated_narration([stamp(m) for m in ordered_messages[tail_start:]])
        if history_summary:
            summary_msg = {"role": "user", "content": scrub_credentials(history_summary)}
            if tail and tail[0].get("role") == "user":
                # Same fix anton's own _summarize_history applies: two
                # consecutive user messages break/degrade most providers.
                initial_history = [
                    summary_msg,
                    {"role": "assistant", "content": "Understood — using that as reference."},
                    *tail,
                ]
                synthetic_prefix_len = 2
            else:
                initial_history = [summary_msg, *tail]
                synthetic_prefix_len = 1
        else:
            initial_history = tail
            synthetic_prefix_len = 0

        seed_info = {
            "ordered_messages": ordered_messages,
            "tail_start": tail_start,
            "synthetic_prefix_len": synthetic_prefix_len,
        }
        return initial_history, seed_info

    @staticmethod
    def _recall_history_tool(conversation: Conversation, user):
        """The archive-search tool for this turn, or None when there is nothing
        to search (ENG-735).

        Withheld in two cases:
        - no summary saved yet — the whole history is still replayed, so the
          tool's description and prompt would be dead prompt weight
        - compaction switched off — nothing will ever be archived

        The DB stays on this side of the boundary: the tool receives a callable
        that returns the archive, so its handler holds no session and the
        hosted path can hand it the same data read off the shared mount.
        """
        if not user.history_compaction_enabled:
            return None
        if not conversation.history_summary_cutoff_id:
            return None

        from .tools import build_cowork_recall_history_tool

        conversation_id = conversation.id
        scope = _units_scope()

        # Read per call, not here: most turns never call the tool, and the
        # archive only changes when a compaction lands at turn end. Each call
        # is its own unit, so no connection is held while the agent works.
        async def load_archive() -> list[dict]:
            return await run_db(partial(_archived_messages, conversation_id=conversation_id), scope=scope)

        return build_cowork_recall_history_tool(load_archive)

    @staticmethod
    def compaction_cutoff_index(seed_info: dict, covered_through: int, total: int) -> int | None:
        """Index of the last seeded message a compaction covers, or None.

        `covered_through` counts entries of the `initial_history` that was
        seeded, which starts with `synthetic_prefix_len` non-real entries (the
        summary, plus an assistant separator when one was needed) — so they
        come off before the count maps onto real messages.

        Returns None when the compaction covers nothing real or lands outside
        the list: both mean "don't save a cutoff", not an error. The hosted
        path shares this because `covered_through` arrives from the pod there,
        where an out-of-range value is untrusted input rather than a bug.
        """
        covered = covered_through - seed_info["synthetic_prefix_len"]
        if covered <= 0:
            return None
        idx = seed_info["tail_start"] + covered - 1
        return idx if 0 <= idx < total else None

    @staticmethod
    def _persist_history_compaction(
        conversation: Conversation, session, seed_info: dict,
        *, database_session: ScopedSession | None = None,
    ) -> None:
        """Save anton's compacted summary + cutoff if it compacted this turn.

        `getattr` (not `session.last_compaction` directly): an anton build
        predating this property must no-op here, not raise — cowork-server and
        anton ship and deploy independently.
        """
        compaction = getattr(session, "last_compaction", None)
        if compaction is None:
            return
        ordered_messages = seed_info["ordered_messages"]
        idx = AntonHarness.compaction_cutoff_index(
            seed_info, compaction["covered_through"], len(ordered_messages),
        )
        if idx is None:
            return
        from cowork.services.conversations import ConversationService

        if database_session is not None:
            ConversationService(database_session).update_history_compaction(
                conversation.id, compaction["summary"], ordered_messages[idx].id,
            )
            return
        with unit_session(scope=_units_scope()) as session:
            ConversationService(session).update_history_compaction(
                conversation.id, compaction["summary"], ordered_messages[idx].id,
            )

    @staticmethod
    def _to_anton_input(input_blocks: list[dict]) -> str | list[dict]:
        if len(input_blocks) == 1 and input_blocks[0].get("type") == "text":
            return input_blocks[0]["text"]
        anton_blocks = []
        for block in input_blocks:
            if block.get("type") == "text":
                anton_blocks.append({"type": "text", "text": block["text"]})
            elif block.get("type") == "image":
                anton_blocks.append(block)
            elif block.get("type") == "file":
                anton_blocks.append({
                    "type": "text",
                    "text": f"[Attached file '{block['filename']}' is at: {block['path']}]",
                })
        # Anton stamps plain strings, but leaves image/file block lists alone.
        # Put the clock on this turn too, so a resumed chat cannot mistake the
        # last historical message's timestamp for now. Keep it out of the
        # system prompt so the settled prompt prefix remains cache-stable.
        if anton_blocks:
            stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            anton_blocks.insert(0, {"type": "text", "text": f"[{stamp}]"})
        return anton_blocks
        
    async def _build_chat_session(
        self,
        conversation: Conversation,
        model: str | None = None,
        reasoning_effort: str | None = None,
        disabled_connections: list[dict] | None = None,
        channel_context: ChannelContext | None = None,
        tool_messages: bool = False,
        interactive: bool = True,
        ui_locale: str | None = None,
        docs: bool = False,
        zdr: ZdrState | None = None,
        scheduled: bool = False,
        factory_workspace: "AntonTurnWorkspace | None" = None,
        brand: dict | None = None,
    ) -> BuiltChatSession:
        """Build the same core runtime the Anton CLI uses, scoped to one project
        (_build_turn_session). The live-app stops its prompt tells ride on the
        result; a build that fails hands them back (release_stop_notices).

        ``docs``: the client shows docs, so the doc tools are registered, with
        the short docs section of the prompt (DOC_PROMPT, on ``list_docs``) and
        the ``doc-tools`` skill that unlocks the rest. Without it the agent never
        hears of docs and writes none the client can't show.
        """
        notices: list[UUID] = []
        try:
            built = await self._build_turn_session(
                conversation,
                model=model,
                reasoning_effort=reasoning_effort,
                disabled_connections=disabled_connections,
                channel_context=channel_context,
                tool_messages=tool_messages,
                interactive=interactive,
                ui_locale=ui_locale,
                live_app_notices=notices,
                **({"factory_workspace": factory_workspace} if factory_workspace is not None else {}),
                docs=docs,
                zdr=zdr,
                scheduled=scheduled,
                brand=brand,
            )
        except BaseException:
            if notices:
                try:
                    await run_to_completion(release_stop_notices(notices))
                except Exception:
                    logger.warning(
                        "Could not hand back this turn's live-app stop notices",
                        exc_info=True,
                        extra={
                            "event": "live_app_notices_unreleased",
                            **log_context(conversation_id=getattr(conversation, "id", None)),
                        },
                    )
            raise
        return built._replace(live_app_notices=tuple(notices))

    async def _build_turn_session(
        self,
        conversation: Conversation,
        *,
        model: str | None,
        reasoning_effort: str | None,
        disabled_connections: list[dict] | None,
        channel_context: ChannelContext | None,
        tool_messages: bool,
        interactive: bool,
        live_app_notices: list[UUID],
        ui_locale: str | None = None,
        docs: bool,
        zdr: ZdrState | None = None,
        scheduled: bool = False,
        factory_workspace: "AntonTurnWorkspace | None" = None,
        brand: dict | None = None,
    ) -> BuiltChatSession:
        """_build_chat_session's work. ``live_app_notices`` gets the launch
        records whose stop the turn's prompt tells, which the turn claimed
        (turn_live_apps)."""
        from anton.chat_session import build_runtime_context
        from anton.config.settings import AntonSettings
        from anton.context.self_awareness import SelfAwarenessContext
        # from anton.core.memory.episodes import EpisodicMemory
        from anton.core.session import ChatSessionConfig, SystemPromptContext
        # from anton.memory.history_store import HistoryStore
        from anton.workspace import Workspace
        # Cowork override — anton's stock PUBLISH_TOOL prints to a Rich
        # Console and pops a webbrowser, both of which die in the FastAPI
        # process. The wrapper exposes the same schema to the LLM but
        # routes through a server-aware handler.
        from cowork.factory.anton_bridge import agent_prompt, agent_tools

        from .tools import (
            build_cowork_connect_datasource_tool,
            build_cowork_publish_tool,
            build_cowork_lookup_connector_tool,
            build_cowork_label_connection_tool,
            build_cowork_request_credentials_tool,
            build_cowork_create_skill_draft_tool,
            scope_usage_notes,
        )
        from .schedule_connector_reporting import build_blocked_connector_tool
        from .schedule_tools import build_schedule_tools
        from .share_tools import build_share_tool
        from .view_tools import build_view_tool
        from .images_tool import AttachedImages, build_images_tool
        CONNECT_DATASOURCE_TOOL = build_cowork_connect_datasource_tool()
        # A Factory agent asks on a card before a publish, a share or an edit to
        # a shared doc that someone other than the person could see.
        ask_first = factory_workspace is not None
        if ask_first:
            from cowork.services import app_written

            await run_on_unit_threads(app_written.note_agent_ran)
        PUBLISH_TOOL = build_cowork_publish_tool(ask_first=ask_first)
        LOOKUP_CONNECTOR_TOOL = build_cowork_lookup_connector_tool()
        REQUEST_CREDENTIALS_TOOL = build_cowork_request_credentials_tool()
        LABEL_CONNECTION_TOOL = build_cowork_label_connection_tool()
        CREATE_SKILL_DRAFT_TOOL = build_cowork_create_skill_draft_tool()
        from .doc_tools import DocToolContext, build_doc_tools
        doc_tool_ctx = DocToolContext(
            artifacts_base=Path(conversation.project.path) / ".anton" / "artifacts",
            conversation_id=str(conversation.id),
            project_id=str(conversation.project_id) if conversation.project_id else None,
            project_name=conversation.project.name,
            project_label=display_label(conversation.project),
        ) if docs else None
        DOC_TOOLS = build_doc_tools(doc_tool_ctx, ask_first=ask_first) if doc_tool_ctx is not None else []

        try:
            from anton.core.datasources.data_vault import LocalDataVault
        except Exception:  # pragma: no cover
            LocalDataVault = None

        base = Path(conversation.project.path)

        # Build AntonSettings for workspace/path resolution (fields only
        # in AntonSettings like memory_dir, context_dir, artifacts_dir).
        # Then overlay the DB-authoritative values for all fields that
        # overlap between AntonSettings and UserSettings (API keys,
        # provider, model, memory flags, etc.) so the DB is the single
        # source of truth — no .env reload needed.
        from cowork.common.settings.user_settings import get_user_settings
        from cowork.services.providers import web_tool_kwargs_for

        anton_settings = AntonSettings()
        anton_settings.resolve_workspace(str(base))

        # Under the code sandbox, a project reached through a link is refused
        # before the server writes into it, and the server's own folders in
        # it never follow a link (_make_project_folder).
        sandboxed = code_sandbox_on()
        if sandboxed:
            refuse_a_linked_project(base)
        if factory_workspace is not None:
            # A Factory agent leaves the git status of the Project and of its
            # own working folders as it found them, though its turns fill an
            # .anton folder in each and copy the chat's attachments into the
            # Project (_read_attachments below), and its git add -A commits
            # none of it.
            from cowork.factory.anton_launch import ignore_anton_folder, ignore_conversation_folder

            for root in (base, *factory_workspace.folders):
                ignore_anton_folder(root=root)
            ignore_conversation_folder(root=base, conversation_id=conversation.id)

        # Adopted desktop projects keep their sharing permissions.
        project_skills_dir = base / "skills"
        skills_checked = checks_project_skills(base)
        if skills_checked and not sandboxed:
            # A link at skills/, even one to nothing, is left for the turn's
            # copy, which follows the user's own link or says why not
            # (copy_project_skills).
            make_folder_following_no_link(project_skills_dir)
        else:
            _make_project_folder(base, project_skills_dir, sandboxed=sandboxed)
        anton_settings.skills_root = project_skills_dir

        # Host skills: read-only, they back
        # the deferred tool bundles (e.g. `connect-datasource` unlocks the
        # interactive connection tools). The operator's managed skills follow
        # them, so a host skill keeps its name, and a person's turn adds the
        # skills others share with them after those (both linked into the
        # turn's scratch folder below).
        anton_settings.skills_extra_roots = [HOST_SKILLS_DIR]
        if docs:
            # The `doc-tools` skill unlocks the doc tools and holds the writing guide;
            # a client without docs never hears of it.
            from cowork.docs.prompt import DOC_SKILLS_ROOT

            anton_settings.skills_extra_roots.append(DOC_SKILLS_ROOT)

        user = await run_on_unit_threads(get_user_settings)
        # The handler's read (made with the caller's bearer) wins; the stored key's is the fallback.
        if zdr is None:
            zdr = await _turn_zdr_state(user)
        _overlay_user_settings(anton_settings, user, zdr=zdr)

        RECALL_HISTORY_TOOL = self._recall_history_tool(conversation, user)
        elicitor = build_elicitor(
            str(conversation.id),
            interactive=interactive,
            write_approval=anton_settings.write_approval is True,
        )
        # Asks the user's open preview whether an edited artifact runs. Only
        # where the cowork app tails the turn: a scheduled run or a channel
        # bot has no preview to answer, and would only wait out the timeout.
        preview_checker = (
            build_preview_checker(str(conversation.id))
            if interactive and channel_context is None
            else None
        )
        # Every change to a scheduled task waits on a card the user confirms,
        # so the tools exist only where someone can: not in a scheduled run
        # (a task must not rewrite itself unattended), a channel bot, or a
        # deployment with questions off.
        schedule_tools = (
            build_schedule_tools(project_id=conversation.project_id)
            if interactive and elicitor is not None and channel_context is None
            else []
        )
        # Sharing an artifact from chat waits on a card the same way (ENG-5386).
        if interactive and elicitor is not None and channel_context is None:
            schedule_tools.append(build_share_tool(ask_first=ask_first))
        # Looking at an artifact as the preview shows it, and the word that
        # online images are fine in Cowork (ENG-5493): for a turn in the app.
        # The conversation's attached images, filled once they are read below
        # (ENG-5493): add_images_to_artifact puts them in an existing artifact.
        attached_images = AttachedImages()
        if interactive and channel_context is None:
            schedule_tools.append(build_view_tool())
            schedule_tools.append(build_images_tool(attached_images))
        if scheduled and not interactive and disabled_connections:
            schedule_tools.append(build_blocked_connector_tool(disabled_connections))
        # A Factory Anton agent's chat gets Cowork's Factory tools and the
        # Library line (cowork.factory.anton_bridge); every other chat, and a
        # turn the agent's records don't follow, gets neither.
        factory_scope = _factory_agent_scope(session_id=str(conversation.id)) if interactive else None

        _apply_user_credentials(anton_settings, user)

        workspace = Workspace(base)
        await run_efs(
            partial(
                _initialize_workspace,
                workspace,
                base=base,
                protect=get_app_settings().protect_desktop_project_dirs,
                sandboxed=sandboxed,
            ),
            scope=_units_scope(),
        )
        workspace_env_overlay = _load_workspace_env_if_safe(workspace)
        if factory_workspace is not None:
            workspace_env_overlay.update({name: str(port) for name, port in factory_workspace.ports.items()})

        overlay_kwargs = supported_kwargs(
            ChatSessionConfig, workspace_env_overlay=workspace_env_overlay
        )
        _apply_overlay_fallback(workspace, workspace_env_overlay, overlay_kwargs)

        anton_dir = base / ".anton"

        def _settings_path(value: object, fallback: Path) -> Path:
            raw = str(value or "").strip()
            if not raw:
                return fallback
            path = Path(raw).expanduser()
            return path if path.is_absolute() else base / path

        artifacts_dir = anton_dir / "artifacts"
        # Skills the agent builds stage here, a sibling of artifacts and the one
        # .anton/ folder besides the artifacts the agent writes in. It is never
        # the live skills store, so a built skill is surfaced as a draft card
        # rather than auto-saved.
        skill_drafts_dir = anton_dir / "skill_drafts"
        context_dir = _settings_path(getattr(anton_settings, "context_dir", None), anton_dir / "context")
        if sandboxed:
            context_dir = _inside_project(base, folder=context_dir)
        episodes_dir = anton_dir / "episodes"
        # On a deployment that trusts identity headers the project's
        # .anton/memory is never this turn's project tier (person_turn_memory);
        # anton's Workspace above still creates it, empty.
        for directory in (artifacts_dir, skill_drafts_dir, context_dir, episodes_dir):
            _make_project_folder(base, directory, sandboxed=sandboxed)

        llm_client = self._build_llm_client(effort=reasoning_effort, model=model, settings=user)
        _apply_client_models(anton_settings, llm_client)
        self_awareness = SelfAwarenessContext(context_dir)

        from cowork.common.settings.user_settings import current_settings_scope

        # TODO: Is episodic memory required given that we are handling history outside of the harness?
        # episodic = EpisodicMemory(episodes_dir, enabled=settings.episodic_memory)
        # episodic.resume_session(conversation_id)
        # history_store = HistoryStore(episodes_dir)
        # initial_history = history_store.load(conversation_id)

        # What the conversation has stored, each read in a database unit of its
        # own, before anything below opens a connector: no pooled connection is
        # held past these reads, and the conversation may be detached.
        #
        # Conversation-attached uploads land in the files dir
        # (.cowork/files/<uuid>/<name>), OUTSIDE the project directory — so
        # the agent must be told their exact paths or it scans only the
        # project root and wrongly reports "no files uploaded" (Cyberdeck bug).
        # Read once: the prompt lists them, and the code sandbox grants their
        # folders read-only.
        attachment_rows = await _read_attachments(
            conversation, scope=current_settings_scope(), project_path=str(base),
        )
        attached_images.fill(attachment_rows)
        if doc_tool_ctx is not None:
            # An attached image may go in a doc (copied beside it).
            doc_tool_ctx.attached_files = frozenset(
                Path(p) for a in attachment_rows or [] for p in (a.path, a.staged) if p
            )
        attachment_context = _attachment_context_for(
            attachment_rows, conversation=conversation, factory=factory_workspace is not None,
        )
        # Canonical order (ConversationService._MESSAGE_ORDER: seq, role, id);
        # the bare `conversation.messages` relationship is unordered and would
        # scramble a turn's tool_use/tool_result block-rows. The same unit
        # reads the stored scratchpad events the cells below are rebuilt from,
        # and only those.
        history = await run_db(
            partial(_replay_history, conversation_id=conversation.id), scope=_units_scope(),
        )
        ordered_messages = history.messages
        # Landlock grants agent code no working folder, so a sandboxed turn offers none.
        folder_paths = [] if sandboxed else await _working_folder_paths(conversation, channel_context)

        # App backends are refused under the code sandbox (`sandboxed`), so
        # the agent is never told to build one, unless live apps run them in
        # app slots outside this server for a turn with a launcher, the only
        # turn that gets a host (live_app_host_for_turn). A model-comparison
        # side gets neither: a live app is shareable and holds a capped slot,
        # and nothing leaves a comparison until the user continues with a side.
        comparison_side = is_comparison_sandbox(conversation.project.name)
        launcher = current_live_app_launcher() if live_apps_on() and not comparison_side else None
        offers_live_apps = launcher is not None
        turn_apps = (
            await turn_live_apps(
                launcher, project_id=conversation.project.id, artifacts_dir=artifacts_dir, claimed_into=live_app_notices
            )
            if launcher is not None
            else None
        )
        if offers_live_apps:
            backends_rule = _live_apps_rule(turn_apps)
        elif sandboxed:
            backends_rule = _SANDBOXED_BACKENDS_RULE
        elif factory_workspace is not None:
            backends_rule = "Artifact backends started by this turn stop when your reply ends."
        else:
            backends_rule = "For a service that must keep running, build a full-stack artifact and start it with `launch_backend`."
        # The desktop app's own browser, when it registered one and the
        # person turned the browser on: anton registers its `browser` tool
        # only then. Never for a channel turn.
        turn_browser = await _browser_config(
            user, channel_context=channel_context,
            conversation_id=str(conversation.id), project_id=conversation.project_id, zdr=zdr,
        )
        # The folders in .anton/ the agent may reach. A Factory agent's file-access rules also name the output
        # folder, so its paragraph does too, whether it works in a checkout or in the Project folder.
        if factory_workspace is None:
            anton_folder_exceptions = (
                f"(the artifacts under `{str(artifacts_dir)}` and the skill drafts under `{str(skill_drafts_dir)}` "
                "are the exceptions)"
            )
        else:
            anton_folder_exceptions = _factory_exceptions(
                artifacts_dir=artifacts_dir, skill_drafts_dir=skill_drafts_dir, output_dir=anton_dir / "output",
            )
        # A Factory agent works in checkouts of its own, and the Project folder
        # is the user's, so its prompt names the checkouts as its files. One in
        # a Project with no repository works in the Project folder itself.
        if factory_workspace is not None and not _works_in_project(workspace=factory_workspace, base=base):
            from cowork.factory.anton_launch import conversation_folder

            project_paragraph = _factory_project_paragraph(
                label=display_label(conversation.project), folders=factory_workspace.folders, base=base,
                exceptions=anton_folder_exceptions,
                attachments=conversation_folder(root=base, conversation_id=conversation.id),
            )
            working_directory = (
                f"Your scratchpad's working directory is {factory_workspace.folders[0]}: "
                "bare relative paths like `open('data.csv')` resolve from the checkout root."
            )
        else:
            project_paragraph = (
                # Conversational only. The next line hands the agent the real path,
                # so the name here never has to resolve to anything (ENG-1676).
                f"You are operating in the project {display_label(conversation.project)}. "
                f"You have access to all of the files in the project at {str(base)} except for the .anton/ directory "
                f"{anton_folder_exceptions}. "
            )
            working_directory = (
                f"Your scratchpad's working directory is {str(base)} — bare relative paths like `open('data.csv')` "
                "resolve from the project root."
            )
        file_access_rules = (
            _file_access_rules(folder_paths, sandboxed=sandboxed) if factory_workspace is None
            else _factory_file_access_rules(folders=factory_workspace.folders, folder_paths=folder_paths,
                                            sandboxed=sandboxed, read_folders=factory_workspace.read_folders)
        )
        turn_lessons = _site_lessons_config(user, turn_browser, write=not comparison_side)
        lessons_kwargs = supported_kwargs(ChatSessionConfig, site_lessons=turn_lessons) if turn_lessons is not None else {}
        # The desktop app's computer bridge, for a turn the floating widget
        # sent with `computer: true` (ENG-5748): anton registers its
        # `computer` tool only then. Dropped, with its prompt note, by an
        # anton without the field.
        # Such a turn gets the `desktop` tool instead where the app's bridge
        # serves it (ENG-5836): one driver, so no `computer` tool beside it.
        if await _desktop_tool_offered(user, channel_context=channel_context, interactive=interactive, zdr=zdr):
            from .desktop_tools import build_desktop_tool
            from cowork.services.voice_desktop import owner_of

            schedule_tools.append(build_desktop_tool(conversation_id=str(conversation.id), owner=owner_of(_units_scope())))
            turn_computer = None
        else:
            turn_computer = await _computer_config(user, channel_context=channel_context, zdr=zdr)
        computer_kwargs = (
            supported_kwargs(ChatSessionConfig, computer=turn_computer) if turn_computer is not None else {}
        )
        project_context = (
            project_paragraph
            + "Everything else in .anton/ is off limits. Do not mention the .anton/ directory in your responses. "
            "You can perform operations on these files via the scratchpad. "
            + _project_file_actions_rule(anton_settings.act_first)
            + file_access_rules
            + "Read text files with `read_text_file` (`end_line=-1` returns the whole file), several in one step. Read in the scratchpad only data that goes straight into scratchpad code or a file that needs special parsing: printed scratchpad output over 12,000 characters is cut in the middle. Use the scratchpad for everything else you do with files. "
            + working_directory
            # Each turn's scratchpad processes are killed when the turn ends
            # (close_session_scratchpads), with their whole process group.
            + " Processes and threads a scratchpad cell starts are stopped when your reply ends: "
            "variables carry over to the next turn, running servers do not. "
            + backends_rule
            # Only a turn with a browser hears about it. Where no listed
            # element fits, a step by position is the way in; whether a step
            # waits for the person is the browser tool's own prompt's to say.
            + (
                " In the browser, when no listed element fits (a slider, a map, a date grid, a canvas, a drag "
                "handle), click or drag by position (x, y) right away instead of reading the page again."
                if turn_browser is not None
                else ""
            )
            + attachment_context
            + _working_folders_context(folder_paths)
        )
        output_context = (
            # Artifacts live under `<base>/.anton/artifacts/<slug>/`, one
            # folder per output. The agent never picks the folder name itself
            # — it calls `create_artifact` to claim one, then writes
            # files into the absolute path the tool returns. Provenance
            # (which conversation, which turns) is tracked server-side
            # and stamped into each folder's metadata.json + README.md
            # automatically.
            f"User-facing artifacts (HTML dashboards, CSVs, PDFs, datasets, {'' if sandboxed and not offers_live_apps else 'fullstack apps, '}etc.) live under `{str(artifacts_dir)}/`. "
            "Workflow:\n"
            "  1. Call `create_artifact(name, description, type)` BEFORE writing any output. "
            "It returns `{slug, path, ...}` — write your files into the returned `path`.\n"
            "  2. To MODIFY an existing artifact, call `list_artifacts()` to find it; its folder is `<root>/<slug>`. "
            "Read the files you will change with `read_text_file`.\n"
            "  3. Use absolute paths from a scratchpad cell so the file always lands in the right place: "
            "`with open(f\"{path}/dashboard.html\", \"w\") as f: ...`\n"
            "Never write to the legacy `.anton/output/` directory — it's no longer scanned by the artifacts view."
        )
        # A skill is NOT an artifact and is NOT auto-saved. When the agent builds
        # or improves a skill (e.g. via skill-creator), it stages a DRAFT via the
        # create_skill_draft tool — the turn-end diff surfaces it as a card the
        # user saves/downloads. Editing an existing skill goes through the same
        # tool (it pre-seeds the draft from the saved version), NEVER by editing
        # the live `skills/` directory in place.
        skill_output_context = (
            "Skills you build or improve for the user (e.g. while running the skill-creator skill) "
            "are DRAFTS — never auto-saved. Workflow:\n"
            "  1. Call `create_skill_draft(name)` FIRST to claim a folder; it returns `{slug, path, skill_file}`. "
            "If a skill of that name is already saved, the folder comes pre-filled with its current contents "
            "so you edit from the saved version.\n"
            "  2. Write the SKILL.md to `skill_file` and any sibling files into `path` (one folder per skill).\n"
            "  3. A skill is NOT an artifact: never call `create_artifact` for a skill, and NEVER write a skill "
            "into the project `skills/` directory (that is the live store — editing it there bypasses the draft).\n"
            "The staged skill surfaces as a card the user explicitly saves or downloads; it is not saved until they do."
        )

        # When connections are disabled, the turn reads its vault through a
        # FilteredDataVault that hides them, because anton lists the vault's
        # connections in the prompt and in the agent's environment.
        data_vault = None
        turn_scratch_dir: Path | None = None
        if LocalDataVault is not None:
            from cowork.services.connectors import app_held

            # The asker's own connections, with the operator's managed ones
            # over them and the ones others share with the asker after them,
            # from the turn's bound scope (use_settings_scope), never the
            # operator view _units_scope falls back to: an unbound turn on a
            # partitioned deployment is refused here rather than handed the
            # base vault. A connection the agent saves through it lands in
            # the asker's own vault, stamped with its creator.
            data_vault = app_held.scoped_turn_vault(
                current_settings_scope(),
                frozenset((d["engine"], d["name"]) for d in disabled_connections or ()),
            )
            # anton builds the cell's DS_* environment one connection at a
            # time and leaves out one that fails, so a sealed connection that
            # won't open stops the turn here, naming it, instead.
            from cowork.common.encryption import sealing_keys

            if sealing_keys() is not None:
                from cowork.services.connectors.sealed_vault import (
                    SealedRecordError,
                    refuse_unopenable_connections,
                )

                try:
                    refuse_unopenable_connections(vault=data_vault)
                except SealedRecordError as error:
                    logger.error(
                        "A saved connection can't be opened, so the turn stops",
                        extra={
                            "event": "sealed_connection_unopenable",
                            "connection": error.connection,
                            "reason": error.cause,
                        },
                    )
                    raise
            if factory_workspace is not None:
                # A work-item chat reaches GitHub and Linear through their hosted
                # MCP servers, never with a token in a cell's environment. Each
                # connector tool that isn't a known read asks first, whatever
                # its service (confirm_connector_writes below).
                from .factory_tools import FactoryConnectionsVault

                data_vault = FactoryConnectionsVault(source=data_vault)
            # Registers this turn's DS_* names and values for scrubbing, and
            # touches no process state, so a concurrent turn's are left alone.
            from anton.utils.datasources import restore_namespaced_env

            restore_namespaced_env(data_vault)

        # HubSpot's MCP connector (ENG-487) and any future MCP-based one:
        # discover tools BEFORE ChatSessionConfig/ChatSession exist — see
        # anton/core/mcp/wiring.py's module docstring for why this can't
        # happen after construction. Uses whichever data_vault was resolved
        # above (filtered or source), so a connection disabled for this turn
        # via `disabled_connections` is excluded here the same way its env
        # vars already are. discover_mcp_tools_async itself skips every
        # connection whose `_method` isn't "mcp" — safe to pass the full,
        # unfiltered connection list for every other connector.

        # This turn's connections, listed once for MCP discovery and the usage notes.
        vault_connections = data_vault.list_connections() if data_vault is not None else []
        mcp_tool_defs: list = []
        mcp_sessions: list = []
        if data_vault is not None:
            from anton.core.mcp import wiring as mcp_wiring

            mcp_tool_defs, mcp_sessions = await mcp_wiring.discover_mcp_tools_async(
                data_vault, vault_connections
            )

        try:
            if factory_workspace is not None:
                from .factory_tools import confirm_connector_writes, hosted_connections, rate_custom_tools

                custom_tools = (
                    await rate_custom_tools(vault=data_vault, connections=vault_connections)
                    if data_vault is not None
                    else {}
                )
                hosted = (
                    hosted_connections(vault=data_vault, connections=vault_connections)
                    if data_vault is not None
                    else []
                )
                mcp_tool_defs = confirm_connector_writes(tools=mcp_tool_defs, custom_tools=custom_tools, hosted=hosted)
            # Google Drive: Picker-granted files are per-project connection data
            # (ConnectionsService.picked_files_by_project), so they are rendered
            # here rather than from the connector spec.
            integration_guidance = ""
            connector_usage_notes: dict[str, str] = {}
            if data_vault is not None:
                integration_guidance = _picked_files_guidance(
                    service.picked_files_by_project(data_vault, conversation.project.name)
                )
                # Agent-facing API notes for this turn's connected engines.
                # `data_vault` is already filtered by `disabled_connections`.
                connector_usage_notes = await scope_usage_notes(
                    c["engine"] for c in vault_connections
                )

                integration_guidance += describe_project_pages(
                    service.picked_files_by_project(data_vault, conversation.project.name, engine="notion")
                )
                if factory_workspace is not None:
                    from .factory_tools import enterprise_connections_guidance

                    integration_guidance += enterprise_connections_guidance(names=data_vault.enterprise_connections())
            if not interactive and disabled_connections:
                # A scheduled task left these out, so they're hidden from the
                # turn; without a word the agent would just say it can't.
                integration_guidance += _left_out_connections_guidance(disabled_connections)

            cells = extract_scratchpad_cells(history.events)
            os.environ["ANTON_SCRATCHPAD_PERSIST_SESSION"] = "true"

            replayable = [m for m in ordered_messages if m.role in {"user", "assistant"}]
            # Replay [summary] + [messages after cutoff] instead of full history
            # when a saved compaction is still valid (ENG-664). Disabled → plain
            # full history and `seed_info = None`, which skips persistence too.
            if user.history_compaction_enabled:
                initial_history, seed_info = self._seed_history(
                    replayable,
                    conversation.history_summary,
                    conversation.history_summary_cutoff_id,
                    self._stamp_message,
                )
            else:
                initial_history = _without_repeated_narration([self._stamp_message(m) for m in replayable])
                seed_info = None

            # The memory of the person who asked: their own tiers, or the
            # deployment's shared ones, read through the same resolvers as the
            # /memory API. A turn with no person on a trusted-identity
            # deployment, every turn there while memory is off, and a turn
            # whose own settings (desktop, hosted org mode) say memory is
            # off, gets two empty tiers in its scratch folder, memory off and
            # no background passes, so it reads and writes nobody's memory.
            # The layout is picked before any real tier's folder is made or
            # read.
            memory_state = memory_policy(memory_enabled=anton_settings.memory_enabled)
            memory_off = memory_state.off or memory_reads_off(
                memory_enabled=anton_settings.memory_enabled,
                memory_mode=anton_settings.memory_mode,
                read_in_off_mode=factory_owner_user_id() is not None,
            )
            memory_layout: TurnMemoryLayout | None = None
            if not memory_off:
                memory_layout = person_turn_memory(
                    scope=current_settings_scope(),
                    project_path=base,
                    project_id=conversation.project_id,
                )
                if memory_layout is None:
                    logger.warning(
                        "memory: conversation %s has no person; the turn reads no "
                        "learned memory and writes none",
                        conversation.id,
                    )
            if memory_layout is None:
                if turn_scratch_dir is None:
                    turn_scratch_dir = _new_turn_scratch_dir()
                memory_layout = empty_turn_memory(turn_scratch_dir / "memory")
            if not memory_off:
                # anton's Hippocampus writes the tiers by path, so under the code
                # sandbox a link or hard-linked file that agent code left in one,
                # the person's own or the shared store, fails the turn instead of
                # being written through. With memory off the turn has only the
                # empty tiers in its scratch folder and uses no stored tier.
                for tier in (memory_layout.global_dir, memory_layout.project_dir):
                    refuse_planted_links(tier)
                if get_app_settings().protect_desktop_project_dirs:
                    # anton reads every file in the global tier into the
                    # prompt. On the desktop it is a folder from before the
                    # upgrade, so a file another account planted there while
                    # it was open refuses the turn, naming it. The project
                    # tier passed its checks in _initialize_workspace.
                    await run_efs(
                        partial(check_the_users_folder, memory_layout.global_dir), scope=_units_scope()
                    )
            memory_layout.global_dir.mkdir(parents=True, exist_ok=True)
            memory_layout.project_dir.mkdir(parents=True, exist_ok=True)
            cortex = _turn_cortex(
                layout=memory_layout,
                mode=(
                    anton_settings.memory_mode
                    if anton_settings.memory_enabled
                    and _learns_this_turn(conversation, memory_layout.learns)
                    else "off"
                ),
                llm_client=llm_client,
            )

            # The operator's managed skills: each readable folder
            # (ManagedFolder.skill_dirs) linked into the turn's scratch folder,
            # which anton reads as the read-only root after the host skills.
            # anton drops a whole root's skills when it can't stat one folder
            # in it, so the turn never hands it the managed folder itself: a
            # managed skill the server can't read is left out alone, and the
            # asker's own, the host's and the shared skills still load. The
            # turn's own skills folder, which anton ranks above every
            # read-only root, never links a slug the managed folder reserves
            # (linked_turn_skills), and neither do the fan-outs into projects
            # (reconcile_skill_links, reconcile_project).
            # The skills the asker turned off for themselves, read once for
            # the whole turn: none of them is linked or followed by an
            # artifact build, whichever root holds it.
            off_for_me = await _turn_skills_off_for_me(current_settings_scope())
            if factory_workspace is not None and factory_workspace.pinned_skills is not None:
                pinned = dict(factory_workspace.pinned_skills)
            else:
                pinned = await asyncio.to_thread(_factory_skill_dirs, str(conversation.id)) if factory_scope else {}
            if pinned:
                if turn_scratch_dir is None:
                    turn_scratch_dir = _new_turn_scratch_dir()
                factory_skills_dir = turn_scratch_dir / "factory-skills"
                sync_turn_skill_links(skills_dir=factory_skills_dir, wanted=pinned, strict=True)
                anton_settings.skills_extra_roots.append(factory_skills_dir)
            managed = managed_folder()
            managed_skill_dirs: dict[str, Path] = {}
            if managed is not None:
                if turn_scratch_dir is None:
                    turn_scratch_dir = _new_turn_scratch_dir()
                managed_skills_dir = turn_scratch_dir / "managed-skills"
                managed_skill_dirs = {
                    slug: path
                    for slug, path in managed_turn_skill_dirs(managed).items()
                    if slug not in off_for_me
                }
                sync_turn_skill_links(skills_dir=managed_skills_dir, wanted=managed_skill_dirs)
                anton_settings.skills_extra_roots = [
                    *anton_settings.skills_extra_roots,
                    managed_skills_dir,
                ]

            # Skills. Where nothing fans links into this turn's project
            # (skill_links.links_apply_to), the turn links its own from the
            # asker's store, builtins seeded first. A project that is the
            # asker's alone takes them in its skills folder; a shared project's
            # folder is every person's at once, so the turn's scratch folder
            # takes them instead. The skills others share with the asker are
            # linked into the scratch folder too, which anton reads as its last
            # host root: read-only, after the managed skills.
            turn_scope = current_settings_scope()
            # The folders a sandboxed cell reads beside its project: every
            # read-only skill root, each linked skill's own folder (the
            # managed ones included, since Landlock checks where a link
            # resolves), and each attachment's folder.
            read_only_dirs: list[Path] = [*pinned.values(), *managed_skill_dirs.values()]
            if links_apply_to(turn_scope):
                # The project's skills/ holds links into the one shared store.
                read_only_dirs.append(Path(get_app_settings().skill.root_dir))
            else:
                if turn_scope is not None and turn_scope.partitioned_for(
                    PersonalResource.PROJECTS
                ):
                    turn_skills_dir = project_skills_dir
                else:
                    if turn_scratch_dir is None:
                        turn_scratch_dir = _new_turn_scratch_dir()
                    turn_skills_dir = turn_scratch_dir / "skills"
                shared_skills_dir = None
                if reads_shared_skills(turn_scope):
                    if turn_scratch_dir is None:
                        turn_scratch_dir = _new_turn_scratch_dir()
                    shared_skills_dir = turn_scratch_dir / "shared-skills"
                    anton_settings.skills_extra_roots = [
                        *anton_settings.skills_extra_roots,
                        shared_skills_dir,
                    ]
                read_only_dirs += link_turn_skills(
                    scope=turn_scope,
                    project_name=conversation.project.name,
                    skills_dir=turn_skills_dir,
                    shared_skills_dir=shared_skills_dir,
                    off_for_me=off_for_me,
                )
                if turn_skills_dir != project_skills_dir:
                    read_only_dirs.append(turn_skills_dir)
                anton_settings.skills_root = turn_skills_dir
            # The asker's own skills in the store that an artifact build
            # follows without a recall (anton's SkillStore.list_for_artifacts).
            own_artifact_skill_dirs = artifact_skill_dirs(
                scope=turn_scope,
                project_name=conversation.project.name,
                off_for_me=off_for_me,
            )
            kept_skills_dir: Path | None = None
            if skills_checked and anton_settings.skills_root == project_skills_dir:
                if turn_scratch_dir is None:
                    turn_scratch_dir = _new_turn_scratch_dir()
                kept_skills_dir = turn_scratch_dir / "project-skills"
                copied = await run_efs(
                    partial(
                        copy_project_skills,
                        project_skills_dir,
                        kept_skills_dir,
                        store_skills=own_artifact_skill_dirs,
                    ),
                    scope=_units_scope(),
                )
                _report_project_skills(copied)
                # A project skill that links to one of those store folders
                # is read there, through a link in the turn's own folder, not
                # copied: an artifact build still follows it, and anton's
                # stats.json updates stay with it.
                in_store = {outcome.skill.name: outcome.in_store for outcome in copied if outcome.in_store}
                sync_turn_skill_links(skills_dir=kept_skills_dir, wanted=in_store)
                read_only_dirs += [kept_skills_dir, *in_store.values()]
                anton_settings.skills_root = kept_skills_dir
            if anton_settings.skills_root in (project_skills_dir, kept_skills_dir) or pinned:
                # Adopted folders can contain their own skills, outside the
                # catalog. Anton also ranks its writable root ahead of pins.
                # The checked copy above is filtered the same way, after the
                # copy, so no skill is read before its check.
                ordinary_dirs = await asyncio.to_thread(
                    ordinary_project_skill_dirs, anton_settings.skills_root, excluded=frozenset(pinned),
                )
                if ordinary_dirs is not None:
                    if turn_scratch_dir is None:
                        turn_scratch_dir = _new_turn_scratch_dir()
                    view = turn_scratch_dir / "ordinary-project-skills"
                    sync_turn_skill_links(skills_dir=view, wanted=ordinary_dirs)
                    anton_settings.skills_root = view
                    read_only_dirs.append(view)
            if factory_workspace is not None and factory_workspace.flow_agent in WRITERS and "anton-git-pr" not in pinned:
                from cowork.services.skills import BUILTIN_SKILLS_DIR

                if turn_scratch_dir is None:
                    turn_scratch_dir = _new_turn_scratch_dir()
                root = turn_scratch_dir / "writer-skills"
                shipped = BUILTIN_SKILLS_DIR / "anton-git-pr"
                sync_turn_skill_links(skills_dir=root, wanted={"anton-git-pr": shipped})
                anton_settings.skills_extra_roots.insert(0, root)
                read_only_dirs.append(shipped)
            # The skills an artifact build follows without a recall: the
            # host's, the managed folder's and the asker's own, never one
            # another person shares, whose text would otherwise steer every
            # build the asker runs.
            anton_settings.skills_artifact_roots = [
                HOST_SKILLS_DIR,
                *managed_skill_dirs.values(),
                *own_artifact_skill_dirs,
            ]
            read_only_dirs += anton_settings.skills_extra_roots
            if factory_workspace is not None:
                # The project's pasted images, which the work item's description links.
                read_only_dirs += factory_workspace.read_folders
            attachment_dirs = [Path(row.path).parent for row in attachment_rows or () if row.path]
            # None with the sandbox off, and then not passed at all. Built in a
            # worker thread: it lists every person's partition and opens the
            # session's folders, file work that would otherwise hold the event
            # loop and every request on it. to_thread copies the context, so
            # the settings scope still applies there.
            cell_sandbox = await asyncio.to_thread(
                build_cell_sandbox, scope=turn_scope, project_dir=base,
                read_only_dirs=[*read_only_dirs, *attachment_dirs],
            )
            # The desktop's Seatbelt sandbox for the same spawns, None when it
            # is off; never with the Landlock policy.
            seatbelt_sandbox = None if cell_sandbox is not None else await asyncio.to_thread(
                build_seatbelt_sandbox, project_dir=base, read_only_dirs=read_only_dirs,
                attachment_dirs=attachment_dirs,
                **({"worktree_dirs": factory_workspace.folders} if factory_workspace is not None else {}),
            )
            # None with live apps off, for a turn that names nobody with an
            # email, or on a comparison side, and then not passed at all.
            live_app_host = (
                None if comparison_side else live_app_host_for_turn(project_id=conversation.project.id)
            )

            # "Suggest next steps" (ENG-5349): what the person has done so
            # far, read only with the setting on. Never fails the turn; the
            # plan gives up after a moment rather than hold it.
            progress: dict = {}
            if user.proactive_mode is not False:
                progress = await user_progress(
                    _units_scope(), conversation.id,
                    connectors_total=len(vault_connections), plan=await desktop_plan(),
                )

            # The identity only where the operator set COWORK_DEPLOYMENT_KIND.
            deployment = identity_for_turn()
            deployment_kwargs = {} if deployment is None else {"deployment_identity": deployment}

            config = ChatSessionConfig(
                llm_client=llm_client,
                **deployment_kwargs,
                # Every turn, with or without an identity: anton's forget
                # tool refuses where it is "shared", so one person's "forget"
                # never removes a line everyone reads, as the memory API
                # refuses that delete (SHARED_DELETE_REFUSED).
                learned_memory_scope=learned_memory_scope(
                    off=memory_off,
                    learns=memory_layout.learns,
                    shared=memory_state.shared,
                ),
                settings=anton_settings,
                self_awareness=self_awareness,
                cortex=cortex,
                # A turn that may not learn runs no end-of-turn memory pass
                # either. Passed directly, as _turn_cortex passes managed_hc:
                # every anton the floor admits has the field, and a dropped
                # one would silently bring the memory passes back.
                background_memory=_learns_this_turn(conversation, memory_layout.learns),
                # episodic=episodic,
                system_prompt_context=SystemPromptContext(
                    runtime_context=build_runtime_context(anton_settings),
                    suffix=(
                        _turn_style_context(channel_context)
                        + _MESSAGE_TIME_CONTEXT
                        + f"{project_context}"
                        + f"{output_context}"
                        + agent_prompt(scope=factory_scope)
                        + f"{skill_output_context}"
                        + f"{integration_guidance}"
                        # The user's standards for a Factory agent's role (AntonTurnWorkspace.standards).
                        + (f"\n\n{factory_workspace.standards}" if factory_workspace and factory_workspace.standards
                           else "")
                        + (computer_widget_context() if computer_kwargs else "")
                    ),
                ),
                workspace=workspace,
                **({
                    "cell_working_directory": factory_workspace.folders[0],
                    "worktree_dirs": factory_workspace.folders,
                } if factory_workspace is not None else {}),
                data_vault=data_vault,
                # Dropped, not raised, on an anton that predates the field: the
                # uv.lock pin and the anton-agent floor must include it, or the
                # Drive API rules are lost.
                **supported_kwargs(ChatSessionConfig, connector_usage_notes=connector_usage_notes),
                **overlay_kwargs,
                initial_history=initial_history,
                # history_store=history_store,
                session_id=str(conversation.id),
                elicitor=elicitor,
                # Surfaced on langfuse traces (Langfuse-Tags / metadata) so calls
                # are attributed to the active harness. self.id == "anton".
                harness=self.id,
                # WHERE the user is, which `harness` cannot say: this one server
                # serves both the desktop sidecar and the multi-tenant web build,
                # and both report harness="anton" (ENG-1459). Only the deployment
                # knows which, so it is resolved here rather than by anton.
                **surface_kwarg(ChatSessionConfig),
                # WHO the user is, so anton keys `turn_completed` on the account
                # rather than the machine (ENG-2121). Opaque ids from the held
                # MindsHub JWT only; {} when there is none or the installed
                # anton predates the fields.
                **account_kwargs(ChatSessionConfig),
                # This harness rebuilds the session every message, so the verifier
                # latch has to outlive it or a persistent failure diagnoses each time.
                **supported_kwargs(ChatSessionConfig, shared_verifier_latch=True),
                **supported_kwargs(ChatSessionConfig, scheduled_run=scheduled and not interactive),
                # Whether the client renders a tool's message to the user (the
                # brief when the agent acts first); without it the tool hands
                # the content to the agent. Dropped by an anton without the field.
                **supported_kwargs(ChatSessionConfig, tool_messages=tool_messages),
                # Chart blocks, inline artifacts and widgets (ENG-4684), which
                # this chat draws: on unless the agent setting turned them off
                # (ENG-4904). Dropped by an anton without the field, which
                # still decides from `surface`.
                **supported_kwargs(ChatSessionConfig, inline_visuals=user.inline_visuals is not False),
                # "Suggest next steps" (ENG-5349): on unless the agent setting
                # turned it off. Dropped by an anton without the fields.
                **supported_kwargs(ChatSessionConfig, proactive_mode=user.proactive_mode is not False),
                **supported_kwargs(ChatSessionConfig, user_progress=progress or None),
                # The app's language (ENG-4149): one line in anton's prompt.
                # Dropped by an anton without the field, which then answers
                # in the user's language as it always has.
                **supported_kwargs(ChatSessionConfig, ui_locale=ui_locale),
                # The org's brand for anton's artifact builders (ENG-5738):
                # colours, font, radius, the logo as data:, guidelines and
                # styles. Dropped by an anton without the field, whose pages
                # then follow only the Brand guidelines skill the agent reads.
                **supported_kwargs(ChatSessionConfig, brand=brand),
                # The hosts the turn's pages may load from. Dropped by an anton
                # without the field, which then builds pages to its own default.
                **preview_policy_kwargs(ChatSessionConfig),
                # The desktop app's browser, which loads the pages anton checks. Dropped
                # by an anton without the field, which starts that browser itself.
                **page_checker_kwargs(ChatSessionConfig),
                # The artifact editor's "does it run in the open preview?"
                # check (ENG-4207). Dropped by an anton without the field,
                # whose editor then has no preview check at all.
                **preview_checker_kwargs(ChatSessionConfig, preview_checker),
                # Read above, with the prompt line it brings. Passed directly:
                # every anton the floor admits has the field.
                browser=turn_browser,
                # The person's site lessons, read above; {} without them.
                **lessons_kwargs,
                # The Mac's computer bridge (ENG-5748), read above with the
                # prompt note it brings; {} for most turns.
                **computer_kwargs,
                proactive_dashboards=anton_settings.proactive_dashboards,
                act_first=anton_settings.act_first,
                # Hosted web search stays off when COWORK_OPENAI_COMPATIBLE_API
                # puts planning on the Responses API. The client above uses
                # this same settings snapshot, even if settings change mid-build.
                # Off only when ZDR is known on: a failed read keeps web search.
                **web_tool_kwargs_for(user.resolved_planning_provider, zdr_on=zdr is ZdrState.ON),
                # "Conversation started" stamp for the cache-stable prompt prefix
                # (anton 2a). The live current time is rendered separately in the
                # volatile tail, so resuming days later still reports the real "now".
                started_at=conversation.created_at,
                tools=[
                    CONNECT_DATASOURCE_TOOL,
                    PUBLISH_TOOL,
                    LOOKUP_CONNECTOR_TOOL,
                    REQUEST_CREDENTIALS_TOOL,
                    LABEL_CONNECTION_TOOL,
                    CREATE_SKILL_DRAFT_TOOL,
                    *DOC_TOOLS,
                    # FETCH_SUBMISSION_TOOL,
                    # UPDATE_FORM_TOOL,
                    *([RECALL_HISTORY_TOOL] if RECALL_HISTORY_TOOL else []),
                    *schedule_tools,
                    *agent_tools(scope=factory_scope, session_id=str(conversation.id)),
                    *mcp_tool_defs,
                ],
                mcp_sessions=mcp_sessions,
                # Passed directly, never through supported_kwargs: create_app
                # refuses the sandbox on an anton without the field, and a
                # dropped policy would run every cell unlocked.
                **({"cell_sandbox": cell_sandbox} if cell_sandbox is not None else {}),
                # Passed directly too: startup refuses COWORK_DESKTOP_SANDBOX=on
                # on an anton without the field.
                **({"seatbelt_sandbox": seatbelt_sandbox} if seatbelt_sandbox is not None else {}),
                # Passed directly as well: create_app refuses live apps on an
                # anton whose ChatSessionConfig takes no live_app_host.
                **({"live_app_host": live_app_host} if live_app_host is not None else {}),
                cells=cells
            )
            # Not `ChatSession(config)` directly: every construction of anton's
            # executor inside cowork-server goes through build_chat_session, which
            # refuses in org mode. stream_response already refuses earlier on this
            # path, so this is the second of two gates rather than the only one,
            # but keeping the construction uniform is what lets the static test
            # (tests/test_no_subprocess_static.py) treat any other ChatSession(...)
            # call under cowork/ as a new, unreviewed execution site.
            session = build_chat_session(config)
            return BuiltChatSession(
                session=session,
                turn_scratch_dir=turn_scratch_dir,
                seed_info=seed_info,
                learns=memory_layout.learns,
            )
        except Exception:
            # The turn never starts, so nothing else removes its scratch folder.
            if turn_scratch_dir is not None:
                shutil.rmtree(turn_scratch_dir, ignore_errors=True)
            # Mirrors anton's own build_cloud_chat_session fix (ENG-1816
            # code review): ChatSession.close() is what closes mcp_sessions,
            # so a failure ANYWHERE below MCP discovery — not just
            # build_chat_session's own construction — would otherwise leak
            # every MCP transport this turn opened (found in review: the
            # original narrower try/except here missed _seed_history() raising
            # before build_chat_session is ever called).
            if mcp_sessions:
                await mcp_wiring.close_mcp_sessions(mcp_sessions)
            raise

    @staticmethod
    def _build_llm_client(effort: str | None = None, *, model: str | None = None, settings=None):
        from cowork.services.providers import build_llm_client
        return build_llm_client(effort_override=effort, model_override=model, settings=settings)


#: What a turn with the `computer` tool hears about where it is (ENG-5748):
#: the person spoke from the floating widget, and its answer card is small.
#: ``{computer}`` is the registered helper's computer, "Mac" or "PC" (ENG-5822).
_COMPUTER_WIDGET_CONTEXT_TEMPLATE = (
    "\n\nThe user is talking to you from the floating voice widget on their {computer}. Act on the {computer} "
    "with the `computer` tool. Keep every reply to one or two short sentences: it shows in a small answer card."
)


def computer_widget_context(platform: str | None = None) -> str:
    """``_COMPUTER_WIDGET_CONTEXT_TEMPLATE`` for *platform*, the registered helper's when None."""
    from cowork.services import computer_platform

    return _COMPUTER_WIDGET_CONTEXT_TEMPLATE.format(computer=computer_platform.words(platform).computer)


async def _computer_config(
    user, *, channel_context: ChannelContext | None, zdr: ZdrState | None = None,
):
    """anton's computer for an in-process turn: the desktop app's bridge, or None.

    None for a channel turn, whose chat people other than the Mac's owner can
    write to; and whenever cowork.services.computer.computer_reason gives a
    reason, the same check /computer/status answers with: an anton without
    the tool, computer_control_enabled off (as it is for every turn that
    didn't ask for the computer: the handler runs those on a copy with it
    off), no bridge registered (always so where more than one person shares
    this process), the organization's switch off, or zero data retention,
    since the tool sends the screen to the model.
    """
    from cowork.services.computer import computer_decisions, computer_reason, desktop_computer_config

    if channel_context is not None:
        return None

    async def read_zdr() -> ZdrState:
        # The turn's read, when it has one; else read here.
        return zdr if zdr is not None else await _turn_zdr_state(user)

    reason, turn_zdr = await computer_reason(user, read_zdr=read_zdr)
    if reason is not None:
        return None
    # The browser's decisions model scores the steps' risk; under ZDR only
    # the organization's own. The fast planner is the session's coding model,
    # from the same provider settings as every turn: nothing overrides it here.
    return desktop_computer_config(
        decisions=computer_decisions(user, zdr_on=turn_zdr is not ZdrState.OFF), user_settings=user,
    )


async def _desktop_tool_offered(
    user, *, channel_context: ChannelContext | None, interactive: bool, zdr: ZdrState | None = None,
) -> bool:
    """Whether an in-process turn gets the `desktop` tool (ENG-5836): a
    turn someone watches in the app (no channel turn), an app whose bridge
    serves the tool, and the computer usable by the same check as the
    `computer` tool's (computer_reason), minus anton having that tool: so
    only a turn that asked for the computer, since every other runs with
    computer_control_enabled off."""
    from cowork.services import voice_desktop
    from cowork.services.computer import computer_reason

    if channel_context is not None or not interactive:
        return False
    if not voice_desktop.bridge_serves():
        return False  # an app without the desktop tool's bridge keeps the `computer` tool

    async def read_zdr() -> ZdrState:
        return zdr if zdr is not None else await _turn_zdr_state(user)

    reason, _zdr = await computer_reason(user, read_zdr=read_zdr, agent=False)
    return reason is None


def _site_lessons_config(user, turn_browser, *, write: bool) -> Any | None:
    """anton's site lessons for a turn with the desktop app's browser and
    ``learn_from_sites`` on, in the person's own folder. A model-comparison
    side reads them but never writes, as it does memory. None otherwise, and
    on an anton without them."""
    from cowork.services.browser import site_lessons_config_class

    if turn_browser is None or not user.learn_from_sites:
        return None
    config_class = site_lessons_config_class()
    if config_class is None:
        return None
    base = Path(get_app_settings().site_lessons_dir).expanduser()
    folder = scoped_user_storage_root(base, current_settings_scope(), store="site_lessons")
    return config_class(dir=folder, write=write)


async def _browser_config(
    user, *, channel_context: ChannelContext | None, conversation_id: str, project_id,
    zdr: ZdrState | None = None,
) -> "BrowserConfig | None":
    """anton's browser for an in-process turn: the desktop app's own browser,
    with the task's own session, or None.

    None for a channel turn: it comes from a chat where people other than the
    desktop's owner can write, and the browser holds the owner's sign-ins.
    None when the person turned the browser off or there is no decisions
    model to pick its steps (cowork.services.browser.browser_runs), when the
    app registered no browser, which is always the case where more than one
    person shares this process
    (cowork.common.settings.runtime_credential.get_browser_host), and when a
    signed-in desktop's organization turned the browser off, read before each
    turn (cowork.services.browser.desktop_organization_off).
    The web's browser never reaches an in-process turn: web turns run
    remotely, and the producer gives them the router.

    The organization's own decision model, when it set one up, goes with the
    config: anton then asks it for the browser's steps rather than Jev on
    MindsHub, as the route gate does (jev_route.gate_mode).
    """
    from cowork.services.browser import browser_runs, desktop_browser_config, desktop_organization_off

    if channel_context is not None or not browser_runs(user):
        return None
    from cowork.handlers.jev_route import browser_needs_zdr

    # Under ZDR MindsHub refuses Jev, so a browser whose steps it would pick doesn't run.
    # *zdr*: the turn's read, when it has one; else read here.
    if browser_needs_zdr(user) and (zdr is not ZdrState.OFF if zdr is not None else await _turn_zdr_on(user)):
        return None
    from cowork.handlers.jev_route import decision_model_for, own_decision_target

    target = own_decision_target(user)
    decisions = (target, decision_model_for(user)) if target else None
    config = desktop_browser_config(conversation_id=conversation_id, project_id=project_id, decisions=decisions)
    if config is None or await desktop_organization_off():
        return None
    return config
