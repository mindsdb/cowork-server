from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, AsyncIterator, Literal, Protocol
from typing_extensions import TypedDict

from cowork.models.conversation import Conversation

if TYPE_CHECKING:
    from cowork.services.mindshub_teams import ZdrState
    from cowork.streaming.liveness import ModelWaitTicker


class TextInputBlock(TypedDict):
    type: Literal["text"]
    text: str


class FileInputBlock(TypedDict):
    type: Literal["file"]
    path: str
    filename: str


def prompt_text(blocks: Iterable[Mapping[str, Any]]) -> str:
    """The text of a turn's input blocks: what the user sent, with any
    context the client appended to it."""
    return " ".join(block["text"] for block in blocks if block.get("type") == "text")


def question_text(blocks: Iterable[Mapping[str, Any]]) -> str:
    """`prompt_text` without the turn's web search results block, which the
    server puts ahead of an agent turn's input (ENG-6076): what a turn's
    question, revision labels and add-on task read. Every other block reads
    as `prompt_text` reads it."""
    from cowork.handlers.fast_search import RESULTS_TAG

    prefix = f"<{RESULTS_TAG} "
    return prompt_text(
        b for b in blocks if not (b.get("type") == "text" and str(b.get("text", "")).startswith(prefix))
    )


@dataclass(frozen=True)
class ChannelContext:
    """Origin of a turn that arrived via a chat channel (Telegram, Slack, ...).

    None on the harness call means the turn came from the desktop UI. Harnesses
    use it to swap desktop-oriented prompt guidance for chat/support-mode
    guidance; harnesses without channel-aware prompts accept and ignore it.
    """

    channel_type: str
    is_group: bool = False
    display_name: str | None = None
    instructions: str | None = None


class HarnessProvider(Protocol):
    id: str
    label: str
    # Called as formatter(stream, model, event_sink, form_blocks=..., routers=...); the
    # in-process UI turn passes form_blocks=True (format_responses_stream). A turn
    # whose client shows web sources also passes web_sources= (ENG-6076); others
    # never do, so a formatter without that keyword keeps working.
    formatter: AsyncIterator[str]
    # Whether this harness is offered in org (multi-tenant) deployments.
    # Defaults True for implementers that don't set it (see _harness_options).
    supports_org_mode: bool

    async def stream_response(
        self,
        *,
        conversation: Conversation,
        input: list[TextInputBlock | FileInputBlock],
        # Per-conversation model pick (the composer's dropdown), overriding
        # this harness's planning/router/coding roles for just this call.
        # None keeps the account-wide default for every role, as before.
        model: str | None = None,
        # Per-task reasoning-effort pick (the composer's Effort sub-picker),
        # overriding this harness's planning/coding effort for just this
        # call. None keeps the account-wide default for every role, as
        # before. Mirrors `model` above but applies differently underneath
        # (see providers.build_llm_client's effort_override param) — harnesses
        # without an effort concept accept and ignore it.
        reasoning_effort: str | None = None,
        disabled_connections: list[dict] | None = None,
        # Optional observability pass-through (see ResponsesRequest). Forwarded
        # to the trace the harness emits; harnesses without tracing accept and
        # ignore them. Generic on purpose so callers can add eval/telemetry
        # data without changing the harness contract.
        trace_tags: list[str] | None = None,
        trace_metadata: dict[str, str] | None = None,
        channel_context: ChannelContext | None = None,
        # True only for a client that renders a tool's message to the user
        # as an agent message (the cowork UI). A channel bot or the
        # non-streaming API gets only the answer text.
        tool_messages: bool = False,
        # Liveness hook for silent model calls (cowork/streaming/liveness.py).
        # A harness with an anton session attaches it so the producer can keep
        # the turn alive while a model call is quiet; other harnesses accept
        # and ignore it.
        model_wait: "ModelWaitTicker | None" = None,
        # False when nobody is there to answer, as in a scheduled run. A
        # harness withholds tools that need the user's confirmation then.
        interactive: bool = True,
        # The app's language (a UI_LOCALE_NAMES tag; cowork.common.ui_locale),
        # or None when the turn has no request behind it. A harness tells its
        # agent to reply in it when the user's message does not say.
        ui_locale: str | None = None,
        # Set only on a turn the scheduler started, never from the request,
        # since people keep chatting in a scheduled run's conversation. A
        # harness that records artifact revisions attributes them to it.
        schedule_id: str | None = None,
        # True only for a client that shows docs (ResponsesRequest.docs): a
        # harness with doc tools registers them then. Others accept and
        # ignore it.
        docs: bool = False,
        # The org's ZDR state the handler read for this turn (with the caller's
        # bearer); None when it read none. Harnesses without ZDR rules ignore it.
        zdr: "ZdrState | None" = None,
        # The org's brand for the agent's artifact builders (ENG-5738,
        # cowork.services.org_branding.turn_brand); None without one.
        # Harnesses without artifact builders ignore it.
        brand: dict | None = None,
    ) -> AsyncIterator[str]:
        ...


@dataclass(frozen=True)
class _UnloadedHarness:
    load: Callable[[], type[HarnessProvider]]
    supports_org_mode: bool


def _load_anton() -> type[HarnessProvider]:
    from cowork.harnesses.anton_harness.harness import AntonHarness

    return AntonHarness


# Listing harnesses or opening a memory slot needs only the provider's metadata.
# Its registration decorator replaces this entry when a turn first loads the runtime.
_registry: dict[str, type[HarnessProvider] | _UnloadedHarness] = {
    "anton": _UnloadedHarness(_load_anton, supports_org_mode=True),
}


def register(cls: type[HarnessProvider]) -> type[HarnessProvider]:
    _registry[cls.id] = cls
    return cls


def get_harness(name: str) -> HarnessProvider:
    cls = _registry.get(name)
    if cls is None:
        available = ", ".join(_registry) or "none"
        raise ValueError(f"Unknown harness {name!r}. Available: {available}")
    if isinstance(cls, _UnloadedHarness):
        cls = cls.load()
    # available_harness_ids() only HIDES a single-tenant harness from the
    # picker. The chosen harness is an org-scoped user setting, so a stored row
    # naming one would still resolve here and run it against unscoped
    # cowork_home() paths, which on an org deployment is shared storage every
    # organization can read. Enforce the flag where the instance is built, not
    # only where the list is rendered.
    from cowork.common.settings.app_settings import get_app_settings

    if get_app_settings().tenancy_mode == "org" and not getattr(cls, "supports_org_mode", True):
        raise ValueError(f"Harness {name!r} does not support multi-tenant deployments.")
    return cls()


def available_harness_ids() -> list[str]:
    """Registered harness ids offered to users. In org mode, harnesses that
    don't support multi-tenancy are hidden (Anton-only for now); the getattr
    default keeps every other harness available."""
    from cowork.common.settings.app_settings import get_app_settings

    org_mode = get_app_settings().tenancy_mode == "org"
    return [
        hid for hid, cls in _registry.items()
        if not org_mode or getattr(cls, "supports_org_mode", True)
    ]
