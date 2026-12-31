"""Quick edits from the artifact viewer's chat bar (ENG-4227): the server side
that is not HTTP.

The viewer's bar sends a change. Jev routes it (anton's ``route_request``):
a change that needs only the artifact's own files runs anton's artifact editor
right here (``run_quick_edit``), with no chat turn; anything else goes to the
artifact's chat as a normal agent turn, which the app sends itself.

This module holds what the route needs around that:

* ``anton_quick_edit()``: the installed anton's router and quick editor (and,
  when it has one, its quick reply), or None. Imported lazily and feature-detected, so the server keeps working with
  an anton that has neither; the route then answers 501 and the capability
  ``canQuickEdit`` is false.
* ``quick_edit_available()``: the setting and the anton support together.
* ``edits_in_place()``: whether the editor can change a given source itself.
  A document (ENG-4687) can be edited only when it is an OOXML package and
  the installed anton has ``OOXML_EDITS``; a PDF always goes to the agent.
* ``QuickEditLocks``: one quick edit per artifact at a time in this process.
* ``resolve_backend()``: the editor's LLM and the router's Jev endpoint for
  the caller, from the same settings and keys a turn of theirs would use.
* ``record_quick_edit_in_conversation()`` / ``record_undo_in_conversation()``:
  the artifact's conversation keeps ONE message per run of quick edits, so
  the agent's later turns know what changed and the chat shows one card.
"""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from types import ModuleType
from typing import Any
from uuid import UUID, uuid4

from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import ScopedSession, TenantScope

logger = logging.getLogger(__name__)

__all__ = [
    "AntonQuickEdit",
    "QUICK_EDIT_HARNESS",
    "QuickEditBackend",
    "QuickEditLocks",
    "anton_quick_edit",
    "Decisions",
    "decisions_for",
    "decisions_for_scope",
    "decisions_to_ask",
    "direct_edit_available",
    "edits_in_place",
    "ooxml_edits_available",
    "zdr_blocks",
    "quick_edit_available",
    "quick_edit_locks",
    "QUICK_EDIT_GROUP_EVENT",
    "group_text",
    "quick_edit_entry",
    "record_quick_edit_in_conversation",
    "record_undo_in_conversation",
    "resolve_backend",
    "with_request_images",
]

#: The ``harness`` the conversation note's messages are saved under, as a
#: direct answer's are saved under ``cowork-direct``.
QUICK_EDIT_HARNESS = "cowork-quick-edit"


@dataclass(frozen=True)
class AntonQuickEdit:
    """The installed anton's quick-edit API (anton ``artifact_editor``)."""

    route_request: Callable[..., Any]
    run_quick_edit: Callable[..., Any]
    # anton.core.artifact_editor.checkers, for the editor's checker chain.
    checkers: ModuleType | None
    # anton.core.artifact_editor.workspace.ArtifactWorkspace, for the file
    # list the router reads. None: the router gets no file list.
    workspace_cls: type | None
    # router.describe_artifact(folder) -> {"name", "description", "data"},
    # optional context for the router; None when this anton has none.
    describe_artifact: Callable[..., Any] | None = None
    # The optional keywords this anton's route_request takes beyond the
    # contract's (name, description, data, history).
    route_extras: frozenset[str] = frozenset()
    # router.decisions_available(settings) / decisions_config(settings):
    # whether a decisions model serves the person's configured provider, and
    # which. None when this anton has neither: decisions are then unavailable.
    decisions_available: Callable[..., Any] | None = None
    decisions_config: Callable[..., Any] | None = None
    # reply.answer_request(message, *, llm, name, description, data, outline,
    # recent_changes, history, chat) -> str: a short answer in the bar for a
    # message routed ``reply``, "" to hand it to the agent. None when this
    # anton has none.
    answer_request: Callable[..., Any] | None = None

    @property
    def can_reply(self) -> bool:
        """Whether the router may answer ``reply``: only when this anton's
        route_request takes ``allow_reply`` and it has answer_request."""
        return self.answer_request is not None and "allow_reply" in self.route_extras


def anton_quick_edit() -> AntonQuickEdit | None:
    """The installed anton's router and quick editor, or None when it has
    neither. Never raises: an anton that fails to import them is one without."""
    try:
        # The dotted import, not `from package import quick`: it consults
        # sys.modules, so a module that is absent (or hidden) reads as absent
        # even after the package was imported.
        import anton.core.artifact_editor.quick
        import anton.core.artifact_editor.router

        quick = sys.modules["anton.core.artifact_editor.quick"]
        router = sys.modules["anton.core.artifact_editor.router"]
        if quick is None or router is None:
            return None
    except Exception:
        return None
    route_request = getattr(router, "route_request", None)
    run_quick_edit = getattr(quick, "run_quick_edit", None)
    if not callable(route_request) or not callable(run_quick_edit):
        return None
    try:
        from anton.core.artifact_editor import checkers
    except Exception:
        checkers = None
    try:
        from anton.core.artifact_editor.workspace import ArtifactWorkspace
    except Exception:
        ArtifactWorkspace = None
    describe = getattr(router, "describe_artifact", None)
    try:
        import inspect

        params = set(inspect.signature(route_request).parameters)
    except (TypeError, ValueError):
        params = set()
    return AntonQuickEdit(
        route_request=route_request,
        run_quick_edit=run_quick_edit,
        checkers=checkers,
        workspace_cls=ArtifactWorkspace,
        describe_artifact=describe if callable(describe) else None,
        route_extras=frozenset(params & ROUTE_EXTRAS),
        decisions_available=_callable(router, "decisions_available"),
        decisions_config=_callable(router, "decisions_config"),
        answer_request=_answer_request(),
    )


def _answer_request() -> Callable[..., Any] | None:
    """anton's quick reply (``artifact_editor.reply.answer_request``), or None."""
    try:
        import anton.core.artifact_editor.reply  # noqa: F401

        reply = sys.modules["anton.core.artifact_editor.reply"]
    except Exception:
        return None
    return _callable(reply, "answer_request") if reply is not None else None


#: route_request's optional context, passed only when this anton takes it.
ROUTE_EXTRAS = frozenset({
    "name", "description", "data", "outline", "history", "recent_changes", "chat", "allow_reply", "anchor",
})
#: The router's context answer_request reads too.
REPLY_CONTEXT = ("name", "description", "data", "outline", "recent_changes", "history", "chat")
#: From describe_artifact(folder).
DESCRIBED_EXTRAS = ("name", "description", "data", "outline")
#: The artifact's latest revision summaries the router reads.
MAX_RECENT_CHANGES = 6
#: The conversation's latest text messages the router reads, and their size.
MAX_CHAT = 4
MAX_CHAT_TEXT = 300


def _message_text(content: object) -> str:
    """A saved message's visible text: a string, or its text blocks. Tool
    blocks give nothing, so a tool row reads as empty."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            b["text"] for b in content
            if isinstance(b, dict) and b.get("type") in ("text", "input_text", "output_text")
            and isinstance(b.get("text"), str)
        )
    return ""


def router_chat(session: ScopedSession, *, conversation_id: UUID) -> list[dict]:
    """The conversation's last MAX_CHAT text messages, oldest first, as
    ``[{role, text}]`` clipped to MAX_CHAT_TEXT: what the person and the
    agent said just before the bar message. Tool rows and quick-edit group
    records are skipped. Empty for a conversation the caller does not own."""
    from cowork.services.conversations import ConversationService

    try:
        rows = ConversationService(session).get_recent_messages(
            conversation_id, roles=("user", "assistant"), limit=MAX_CHAT * 6,
        )
    except ValueError:
        return []
    chat: list[dict] = []
    for message in rows:
        if message.harness == QUICK_EDIT_HARNESS:
            continue
        text = " ".join(_message_text(message.content).split())
        if text:
            role = getattr(message.role, "value", message.role)
            chat.append({"role": str(role), "text": text[:MAX_CHAT_TEXT]})
    return chat[-MAX_CHAT:]


def _callable(module: object, name: str) -> Callable[..., Any] | None:
    value = getattr(module, name, None)
    return value if callable(value) else None


def quick_edit_available() -> bool:
    """Whether this server can run a quick edit at all: the setting is on and
    the installed anton has the quick editor."""
    return bool(get_app_settings().quick_edit_enabled) and anton_quick_edit() is not None


def ooxml_edits_available() -> bool:
    """Whether the installed anton's quick editor can patch OOXML packages
    (Word, Excel, PowerPoint). Read from the module-level ``OOXML_EDITS``
    flag without calling anything, so an anton from before it reads as one
    that can't. Never raises."""
    try:
        import anton.core.artifact_editor as editor
    except Exception:
        return False
    return getattr(editor, "OOXML_EDITS", False) is True


def edits_in_place(rel_path: str | None) -> bool:
    """Whether a quick edit of the tracked source *rel_path* can run here.

    Text sources always can; a video never does. A document can only when it is an OOXML package
    and this anton has ``OOXML_EDITS``. A PDF can't at all: there is no part
    to patch, so a change to it is the agent's. A message the editor can't
    take still reaches the chat, as with no decisions model."""
    from cowork.services.artifact_revisions import is_document, is_ooxml
    from cowork.services.artifact_video import is_video

    if is_video(rel_path):
        # A video is rendered, not patched: a change to it is the agent's
        # (ENG-6072).
        return False
    if not is_document(rel_path):
        return True
    return is_ooxml(rel_path) and ooxml_edits_available()


# ── one quick edit per artifact ──────────────────────────────────────────

#: A lock older than this is presumed left behind (a response whose body was
#: never iterated never runs the release). Well past the edit's own timeout.
LOCK_STALE_AFTER_S = 15 * 60


@dataclass
class QuickEditLocks:
    """The artifacts a quick edit is running on in this process.

    In process, like the preview check broker the edit asks through: the edit
    and the stream that carries its checks live on the request that started
    it. An agent repair, which another process may hold, is refused through
    the revision journal instead (``begin_quick_edit``).
    """

    _held: dict[str, float] = field(default_factory=dict)
    clock: Callable[[], float] = time.monotonic

    def acquire(self, key: str) -> bool:
        now = self.clock()
        since = self._held.get(key)
        if since is not None and now - since < LOCK_STALE_AFTER_S:
            return False
        self._held[key] = now
        return True

    def release(self, key: str) -> None:
        self._held.pop(key, None)

    def held(self, key: str) -> bool:
        since = self._held.get(key)
        return since is not None and self.clock() - since < LOCK_STALE_AFTER_S

    def reset(self) -> None:
        self._held.clear()


quick_edit_locks = QuickEditLocks()


# ── is there a decisions model for this person? ──────────────────────────


@dataclass(frozen=True)
class Decisions:
    """Whether a decisions model (Jev) can route this person's bar messages:
    anton's ``decisions_config`` answer, ``(base_url, api_key, model)``."""

    available: bool
    model: str | None = None
    base_url: str | None = None
    api_key: str | None = field(default=None, repr=False)


NO_DECISIONS = Decisions(available=False)

#: Why the caller's decisions model can't be asked (``decisions_to_ask``):
#: none serves their provider, or it is Jev on MindsHub and the org has ZDR on.
NO_DECISIONS_REASON = "no_decisions_model"
ZDR_ON_REASON = "zdr_on"

#: Stands in for the MindsHub key a hosted org's edit mints only once it runs
#: (it keeps no stored key), so anton can say whether a model would serve it.
_MINTED_KEY = "minted-for-this-edit"


def _hosted_minted(user) -> bool:
    """Whether this person's MindsHub calls run on a key minted per call:
    a hosted org on MindsHub with no stored key, as remote turns are."""
    from cowork.common.settings.app_settings import TurnQueueSettings
    from cowork.common.settings.user_settings import Provider, provider_api_key_str

    return (
        user.resolved_planning_provider is Provider.MINDS_CLOUD
        and not provider_api_key_str(user, Provider.MINDS_CLOUD)
        and TurnQueueSettings().is_remote
    )


def decisions_for(anton: AntonQuickEdit | None, user) -> Decisions:
    """anton's answer for *user* (their ``UserSettings``), read from
    ``AntonSettings`` built the way their turns build them, so a person on
    their own OpenAI or Anthropic keys gets "unavailable". Unavailable too
    for an anton without ``decisions_available`` / ``decisions_config``, and
    for an organization that turned Jev off (``jev_decisions_enabled``: it
    must not receive their text). Never raises."""
    if anton is None or anton.decisions_available is None or anton.decisions_config is None:
        return NO_DECISIONS
    try:
        if getattr(user, "jev_decisions_enabled", True) is False:
            return NO_DECISIONS
        from cowork.harnesses.anton_harness.harness import anton_settings_for_user

        from cowork.common.settings.user_settings import Provider, inference_api_key_str, mindshub_url_configured

        settings = anton_settings_for_user(user)
        # Only what the person configured decides. AntonSettings also reads
        # the process's ANTON_* environment and ~/.anton/.env, and derives an
        # OpenAI base URL from the MindsHub URL; on a machine that once used
        # MindsHub that made a person on their own Anthropic key look like a
        # MindsHub one. A turn overlays only non-empty values; this gate
        # clears the two that decide "MindsHub" when the person has none.
        if hasattr(settings, "openai_base_url"):
            settings.openai_base_url = getattr(user, "openai_base_url", None) or ""
        if hasattr(settings, "minds_api_key"):
            # The key turns bill with, so a desktop's decisions bill its pinned organization.
            # A self-hosted server without MINDS_URL leaves it empty, as the turn's settings do.
            settings.minds_api_key = (
                inference_api_key_str(user, Provider.MINDS_CLOUD) if mindshub_url_configured(user) else ""
            ) or ""
            if _hosted_minted(user):
                settings.minds_api_key = _MINTED_KEY
        if not anton.decisions_available(settings):
            return NO_DECISIONS
        config = anton.decisions_config(settings)
    except Exception:
        logger.warning("Could not tell whether a decisions model serves this person", exc_info=True)
        return NO_DECISIONS
    if not isinstance(config, (tuple, list)) or len(config) != 3:
        return NO_DECISIONS
    base_url, api_key, model = (str(v) if v else None for v in config)
    if not model:
        return NO_DECISIONS
    if api_key == _MINTED_KEY:
        # The edit's minted key and its base replace these (resolve_backend).
        base_url, api_key = None, None
    decisions = Decisions(available=True, model=model, base_url=base_url, api_key=api_key)
    from cowork.handlers.jev_route import decision_model_for, gate_mode

    if _decisions_on_mindshub(decisions) and gate_mode(user) == "jev":
        # In MindsHub mode the decisions model is the one chosen in Settings
        # while MindsHub lists it, else Jev: the model every other decision asks.
        decisions = replace(decisions, model=decision_model_for(user))
    return decisions


async def load_user_settings(scope: TenantScope):
    """The caller's ``UserSettings``, read off the event loop."""
    from cowork.common.settings.user_settings import get_user_settings
    from cowork.db.units import run_on_unit_threads

    return await run_on_unit_threads(partial(get_user_settings, scope))


async def decisions_for_scope(anton: AntonQuickEdit | None, scope: TenantScope) -> tuple[Any, Decisions]:
    """The caller's settings and whether a decisions model serves them."""
    if anton is None or anton.decisions_available is None:
        return None, NO_DECISIONS
    user = await load_user_settings(scope)
    return user, decisions_for(anton, user)


def _decisions_on_mindshub(decisions: Decisions) -> bool:
    """Whether the decisions model is Jev on MindsHub: a minted key (no base yet) or a MindsHub host."""
    from cowork.services.providers import is_minds_host

    return decisions.base_url is None or is_minds_host(decisions.base_url)


async def zdr_blocks(decisions: Decisions, *, scope: TenantScope, user, org_bearer: str = "") -> bool:
    """Whether ZDR rules out asking *decisions*: Jev on MindsHub while the org has ZDR on.

    An org's own decision model isn't on MindsHub, so it is never blocked. Unknown counts as on."""
    if not decisions.available or not _decisions_on_mindshub(decisions):
        return False
    from cowork.services.mindshub_zdr import zdr_on_for

    try:
        return await zdr_on_for(scope=scope, settings=user, org_bearer=org_bearer)
    except Exception:
        logger.warning("Could not read ZDR for a quick edit; not asking Jev", exc_info=True)
        return True


async def decisions_to_ask(
    anton: AntonQuickEdit | None, scope: TenantScope, *, org_bearer: str = "",
) -> tuple[Any, Decisions, str | None]:
    """The caller's settings, their decisions model, and why it can't be
    asked: ``NO_DECISIONS_REASON`` when none serves their provider,
    ``ZDR_ON_REASON`` when it is Jev on MindsHub and the org has ZDR on
    (``zdr_blocks``), None when it can. The quick-edit bar and the voice
    call's operator both decide with it."""
    user, decisions = await decisions_for_scope(anton, scope)
    if not decisions.available:
        return user, decisions, NO_DECISIONS_REASON
    if await zdr_blocks(decisions, scope=scope, user=user, org_bearer=org_bearer):
        return user, decisions, ZDR_ON_REASON
    return user, decisions, None


async def direct_edit_available(scope: TenantScope, *, org_bearer: str = "") -> bool:
    """``quickEditDirect``: whether the bar can edit directly for the caller,
    not only hand the message to the chat. False under ZDR when the decisions
    model is Jev on MindsHub (``zdr_blocks``). Never raises."""
    try:
        _user, _decisions, blocked = await decisions_to_ask(anton_quick_edit(), scope, org_bearer=org_bearer)
    except Exception:
        logger.warning("Could not read whether quick edits can run directly", exc_info=True)
        return False
    return blocked is None


# ── the editor's LLM and the router's endpoint ───────────────────────────


@dataclass
class QuickEditBackend:
    """What one quick edit calls: the editor's LLM, and where to route."""

    llm: Any
    # Jev's decisions endpoint, as anton's route_request takes it: the base
    # URL ``/decisions`` is appended to, and its key. None: no router here,
    # so every message goes to the agent unless the app forces the edit.
    route_base_url: str | None = None
    route_api_key: str | None = field(default=None, repr=False)
    route_model: str | None = None
    # The correlation id of a turn key minted for this edit, revoked by
    # ``close``. None when the edit runs on stored keys.
    minted_correlation_id: str | None = None

    async def close(self) -> None:
        if self.minted_correlation_id:
            from cowork.turnqueue.producer import revoke_turn_key_quietly

            await revoke_turn_key_quietly(self.minted_correlation_id)
            self.minted_correlation_id = None


async def resolve_backend(
    scope: TenantScope,
    user=None,
    decisions: Decisions | None = None,
    *,
    model: str | None = None,
    reasoning_effort: str | None = None,
) -> QuickEditBackend:
    """The editor's LLM and the router's endpoint, for the caller.

    The caller's own settings, as their turns read them; the router's
    endpoint and model are anton's ``decisions_config``. Where the hosted
    server keeps no MindsHub key (remote turns mint one per turn), a short
    turn key is minted here the same way, routes too, and is revoked by
    ``close()``. Raises when no LLM can be built (no provider key): the route
    reports it as an error event.

    ``model`` / ``reasoning_effort`` are the bar's pick, already checked
    against the composer's catalog (``artifact_quick_edit._model_choice``),
    applied the way a turn applies the composer's: ``build_llm_client``'s
    ``model_override`` and ``effort_override``. None keeps the person's own
    settings. Routing never uses them: Jev is ``decisions_config``'s.
    """
    from cowork.common.settings.app_settings import TurnQueueSettings
    from cowork.services.providers import build_llm_client

    settings = user if user is not None else await load_user_settings(scope)
    decisions = decisions or NO_DECISIONS
    if _hosted_minted(settings):
        return await _minted_backend(
            scope, settings, TurnQueueSettings(), decisions, model=model, reasoning_effort=reasoning_effort,
        )
    return QuickEditBackend(
        llm=build_llm_client(effort_override=reasoning_effort, model_override=model, settings=settings),
        route_base_url=decisions.base_url,
        route_api_key=decisions.api_key,
        route_model=decisions.model,
    )


async def _minted_backend(
    scope: TenantScope, settings, queue_settings, decisions: Decisions,
    *, model: str | None = None, reasoning_effort: str | None = None,
) -> QuickEditBackend:
    """A MindsHub LLM on a turn key minted for this edit (hosted orgs keep no
    stored key), as the routing gate mints one (``_router_binding``)."""
    from anton.core.llm.client import LLMClient
    from anton.core.llm.openai import OpenAIProvider

    from cowork.common.settings.app_settings import MINDS_FREE_MODEL
    from cowork.services.providers import router_model_ids
    from cowork.turnqueue.producer import mint_llm_block, turn_coding_model, turn_zdr_blocked

    corr = f"quick-edit-{uuid4()}"
    zdr_blocked = turn_zdr_blocked(settings, scope.org_id)
    block = await mint_llm_block(
        org_id=scope.org_id,
        user_id=scope.user_id,
        correlation_id=corr,
        settings=queue_settings,
        workspace_id=getattr(settings, "hub_workspace_id", "") or None,
        coding_model=turn_coding_model(settings, scope.org_id, zdr_blocked),
        zdr_blocked=zdr_blocked,
    )
    backend = QuickEditBackend(llm=None, minted_correlation_id=corr)
    try:
        routers = router_model_ids(settings, org_id=scope.org_id, user_id=scope.user_id)

        def _provider(role_model: str) -> Any:
            # A router takes no effort, so its role gets a provider without one.
            effort = reasoning_effort if role_model not in routers else None
            return OpenAIProvider(
                api_key=block["api_key"],
                base_url=block["base_url"],
                flavor=OpenAIProvider.FLAVOR_MINDS_PASSTHROUGH,
                **({"reasoning_effort": effort} if effort else {}),
            )

        planning_model = model or settings.resolved_planning_model or MINDS_FREE_MODEL
        coding_model = model or block.get("coding_model") or planning_model
        backend.llm = LLMClient(
            planning_provider=_provider(planning_model),
            planning_model=planning_model,
            coding_provider=_provider(coding_model),
            coding_model=coding_model,
        )
        if decisions.available:
            backend.route_base_url = block["base_url"]
            backend.route_api_key = block["api_key"]
            backend.route_model = decisions.model
        return backend
    except BaseException:
        await backend.close()
        raise


class RequestImagesLLM:
    """The editor's LLM, with the bar's images beside the request (ENG-4410).

    anton's editor takes the request as text only. Every call it makes goes
    through ``plan_stream`` / ``code_stream``, so the images are added there,
    to a copy of the user message that holds the request, as the editor adds
    its own screenshots. Anything else is the wrapped client's.

    A model that takes no images refuses the first call that carries them:
    that call is made again without them, and so is every call after it, so
    the edit still runs on the text.
    """

    def __init__(self, llm: Any, *, request: str, images: list[tuple[str, str]]) -> None:
        self._llm = llm
        self._request = request.strip()
        self._images = list(images)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._llm, name)

    def _blocks(self) -> list[dict]:
        return [
            {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}
            for data, media_type in self._images
        ]

    def _with_images(self, messages: list[dict]) -> list[dict]:
        out = list(messages)
        for i, message in enumerate(out):
            if not isinstance(message, dict) or message.get("role") != "user":
                continue
            content = message.get("content")
            blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
            if not isinstance(blocks, list):
                continue
            at = next((
                j for j, block in enumerate(blocks)
                if isinstance(block, dict) and block.get("type") == "text"
                and self._request in str(block.get("text") or "")
            ), None)
            if at is None:
                continue
            out[i] = {**message, "content": [*blocks[: at + 1], *self._blocks(), *blocks[at + 1:]]}
            return out
        # The request was not found as written: the first user message carries them.
        for i, message in enumerate(out):
            if isinstance(message, dict) and message.get("role") == "user":
                content = message.get("content")
                blocks = [{"type": "text", "text": content}] if isinstance(content, str) else list(content or [])
                out[i] = {**message, "content": [*blocks, *self._blocks()]}
                break
        return out

    async def _stream(self, name: str, messages: list[dict], kwargs: dict):
        from anton.core.llm.provider import is_image_refusal

        stream_fn = getattr(self._llm, name)
        if not self._images:
            stream = stream_fn(messages=messages, **kwargs)
        else:
            stream = stream_fn(messages=self._with_images(messages), **kwargs)
        sent = False
        try:
            try:
                async for event in stream:
                    sent = True
                    yield event
                return
            except Exception as exc:
                if sent or not self._images or not is_image_refusal(exc):
                    raise
                logger.info("The quick edit's model takes no images; editing on the text alone")
                self._images = []
            await _close(stream)
            stream = stream_fn(messages=messages, **kwargs)
            async for event in stream:
                yield event
        finally:
            await _close(stream)

    def plan_stream(self, *, messages: list[dict], **kwargs: Any):
        return self._stream("plan_stream", messages, kwargs)

    def code_stream(self, *, messages: list[dict], **kwargs: Any):
        return self._stream("code_stream", messages, kwargs)


async def _close(stream: Any) -> None:
    closer = getattr(stream, "aclose", None)
    if closer is not None:
        await closer()


def with_request_images(llm: Any, *, request: str, images: list[tuple[str, str]]) -> Any:
    """``llm``, sending ``images`` (``(base64, media type)`` pairs) with the
    request; ``llm`` itself when there are none."""
    return RequestImagesLLM(llm, request=request, images=images) if images else llm


# ── the conversation's record of quick edits ──────────────────────────────
#
# Consecutive quick edits on one artifact in one conversation, with no other
# message between them, are ONE assistant message (harness
# ``cowork-quick-edit``): a "group". Its content is compact model-facing
# text, rebuilt on every change, so the agent's later turns (which replay
# saved messages) know what changed. Its structured data rides as one event
# on the message, ``{"type": QUICK_EDIT_GROUP_EVENT, "kind":
# "quick_edit_group", ...}``: the messages API already returns each
# message's events, and an event without ``thought_role`` is never replayed
# to the model. No new column.

QUICK_EDIT_GROUP_EVENT = "response.quick_edit_group"
QUICK_EDIT_GROUP_KIND = "quick_edit_group"
#: A group past this many edits is closed and the next edit starts another,
#: so one message and its text stay small.
MAX_GROUP_EDITS = 50
_MAX_REQUEST = 4000
_MAX_TEXT_REQUEST = 200
_MAX_SUMMARY = 500
_MAX_TEXT_FILES = 6


def _clip(text: object, limit: int) -> str:
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def quick_edit_entry(
    *, edit_id: str | None, request: str, summary: str, changed: list[str],
    revision_id: str | None, model: str | None, at: str | None = None,
) -> dict:
    """One edit as the group lists it."""
    from datetime import datetime, timezone

    return {
        "editId": edit_id,
        "request": str(request or "")[:_MAX_REQUEST],
        "summary": _clip(summary, _MAX_SUMMARY),
        "changed": [str(p) for p in changed][:200],
        "revisionId": revision_id,
        "at": at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": model,
        "undone": False,
    }


def group_text(group: dict) -> str:
    """The model-facing text of a group: what was asked, what changed."""
    lines = [f"Changes made directly in the viewer of artifact `{group.get('artifactSlug') or group.get('artifactId')}`:"]
    for number, edit in enumerate(group.get("edits") or [], start=1):
        files = list(edit.get("changed") or [])
        shown = ", ".join(files[:_MAX_TEXT_FILES]) + (f" +{len(files) - _MAX_TEXT_FILES} more" if len(files) > _MAX_TEXT_FILES else "")
        where = f" ({shown})" if shown else ""
        undone = " (undone)" if edit.get("undone") else ""
        lines.append(
            f'{number}. Asked: "{_clip(edit.get("request"), _MAX_TEXT_REQUEST)}" → {_clip(edit.get("summary"), _MAX_SUMMARY)}{where}{undone}'
        )
    lines.append("These are draft changes; nothing was published.")
    return "\n".join(lines)


def _group_event(message, session):
    """The group event of *message*, or None."""
    from cowork.models.message_event import MessageEvent

    for event in session.exec(
        session.select(MessageEvent).where(MessageEvent.message_id == message.id)
    ).all():
        data = event.event_data
        if isinstance(data, dict) and data.get("type") == QUICK_EDIT_GROUP_EVENT:
            return event
    return None


def _turn_in_flight(session, conversation_id: UUID) -> bool:
    from cowork.models.message import Message

    return session.exec(
        session.select(Message)
        .where(Message.conversation_id == conversation_id)
        .where(Message.pending == True)  # noqa: E712 — SQL boolean column
        .limit(1)
    ).first() is not None


def _save_group_edit(
    session: ScopedSession, *, conversation_id: UUID, artifact_id: str, artifact_slug: str,
    artifact_title: str, edit: dict,
) -> bool:
    """Add *edit* to the conversation's quick-edit group for the artifact:
    the latest message when it is that group, else a new one. False (nothing
    written) while a turn runs in the conversation: its question is saved
    pending, and a message now would land between it and its answer."""
    from cowork.services.conversations import ConversationService

    service = ConversationService(session)
    # Raises ValueError for a conversation the caller does not own.
    service.get_conversation(conversation_id)
    if _turn_in_flight(session, conversation_id):
        return False
    latest = session.exec(
        service._ordered_messages(conversation_id, include_pending=True, newest_first=True).limit(1)
    ).first()
    event = None
    if latest is not None and latest.role == "assistant" and latest.harness == QUICK_EDIT_HARNESS:
        event = _group_event(latest, session)
        data = event.event_data if event is not None else None
        if not (
            isinstance(data, dict)
            and data.get("artifactId") == artifact_id
            and len(data.get("edits") or []) < MAX_GROUP_EDITS
        ):
            event = None
    if event is not None:
        group = dict(event.event_data)
        group["edits"] = [*group.get("edits", []), edit]
        group["artifactSlug"], group["artifactTitle"] = artifact_slug, artifact_title
        # Reassigned, not mutated: the JSON columns see a new value.
        event.event_data = group
        latest.content = group_text(group)
        session.add(event)
        session.add(latest)
        session.commit()
        return True
    group = {
        "type": QUICK_EDIT_GROUP_EVENT,
        "kind": QUICK_EDIT_GROUP_KIND,
        "artifactId": artifact_id,
        "artifactSlug": artifact_slug,
        "artifactTitle": artifact_title,
        "edits": [edit],
    }
    service.save_assistant_turn(conversation_id, group_text(group), [group], harness=QUICK_EDIT_HARNESS)
    return True


#: How many of a conversation's newest quick-edit groups an undo looks in.
_UNDO_LOOKBACK = 50


def _mark_undone(session: ScopedSession, *, conversation_id: UUID, edit_id: str) -> bool:
    """Mark *edit_id* undone in the group that lists it, and rebuild its
    text. False when no recent group lists it."""
    from cowork.models.message import Message
    from cowork.services.conversations import ConversationService

    service = ConversationService(session)
    service.get_conversation(conversation_id)
    groups = session.exec(
        service._ordered_messages(conversation_id, include_pending=True, newest_first=True)
        .where(Message.harness == QUICK_EDIT_HARNESS)
        .limit(_UNDO_LOOKBACK)
    ).all()
    for message in groups:
        event = _group_event(message, session)
        if event is None or not isinstance(event.event_data, dict):
            continue
        edits = event.event_data.get("edits") or []
        if not any(isinstance(e, dict) and e.get("editId") == edit_id for e in edits):
            continue
        group = dict(event.event_data)
        group["edits"] = [
            {**e, "undone": True} if isinstance(e, dict) and e.get("editId") == edit_id else e for e in edits
        ]
        event.event_data = group
        message.content = group_text(group)
        session.add(event)
        session.add(message)
        session.commit()
        return True
    return False


async def _conversation_write(conversation_id: UUID, scope: TenantScope, fn) -> bool:
    from cowork.db.units import conversation_writes, run_db

    try:
        async with conversation_writes(conversation_id):
            return await run_db(fn, scope=scope)
    except Exception:
        logger.warning("Could not update the quick edits of conversation %s", conversation_id, exc_info=True)
        return False


async def record_quick_edit_in_conversation(
    scope: TenantScope, *, conversation_id: UUID, artifact_id: str, artifact_slug: str,
    artifact_title: str, edit: dict,
) -> bool:
    """Add an applied quick edit to the artifact's conversation (see the
    section comment). Under the conversation's write lock, as a direct
    answer is saved. Skipped (False) while a turn runs there, for a
    conversation the caller does not own, and on any failure: the edit is
    saved either way."""
    return await _conversation_write(conversation_id, scope, partial(
        _save_group_edit, conversation_id=conversation_id, artifact_id=artifact_id,
        artifact_slug=artifact_slug, artifact_title=artifact_title, edit=edit,
    ))


async def record_undo_in_conversation(scope: TenantScope, *, conversation_id: UUID, edit_id: str) -> bool:
    """Mark an undone quick edit in its conversation's group."""
    return await _conversation_write(conversation_id, scope, partial(
        _mark_undone, conversation_id=conversation_id, edit_id=edit_id,
    ))
