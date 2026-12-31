"""User-facing turn-failure mapping.

Ported from the bundled server (mindsdb/cowork PR #156), which is being
retired in favour of this package.

A turn can die on a cryptic provider 400 — most notably an image that
reaches an Anthropic-backed model as an OpenAI-style ``image_url``
content block instead of Anthropic's ``image`` block. The raw provider
JSON is useless (and unsafe) to show a user, so we recognise the failure
and trade it for a clean, actionable message plus a stable ``code``.

A turn can also die on a billing decision from the wallet-model inference
gateway: 402 (wallet empty), 429 (free allowance spent, free serving paused
fleet-wide, or a velocity limit), 404 (unknown model), or 503 (billing/auth
policy service down). The gateway names each with an ``X-MindsHub-Reason``
header, which we prefer over status/message heuristics to route to the right,
actionable copy. A 403 refused by an admin model rule keeps the credential
rejection's reason and names the rule on ``X-MindsHub-Deny-Detail`` instead.

Everything we haven't explicitly mapped stays generic — provider
internals must never leak into the chat, so unmapped failures surface as
``GENERIC_TURN_ERROR_MESSAGE`` under the ``anton_error`` code.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from typing import NamedTuple
from urllib.parse import urlparse

from anton.core.llm.provider import (
    AllowanceExhaustedError,
    BudgetExceededError,
    FreeServingPausedError,
    ModelCallTimeoutError,
    WalletEmptyError,
)
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from cowork.coding.context import (
    BALANCE_USE_CODES,
    BALANCE_USE_OFF,
    BUDGET_MODEL_PATTERN,
    BUDGET_PERIOD_ADJECTIVES,
    BUDGET_SCOPE_PATTERN,
    balance_off_message,
)
from cowork.app_secret import desktop_minds_api_origin
from cowork.common.settings.app_settings import default_minds_url
from cowork.db.units import FilesystemBusy, busy_retry_seconds
from cowork.schemas.mindshub_usage import PAID_PLAN_TIERS, PLAN_WINDOWS, is_one_of

# Curated copy for the unsupported-image case. Surfaced verbatim.
IMAGE_FORMAT_USER_MESSAGE = (
    "Sorry, I couldn't process that image. Try uploading it as a PNG or JPEG."
)

# Wire-level code for the unsupported-image case.
IMAGE_FORMAT_CODE = "image_format"

# ENG-1992: distinct from IMAGE_FORMAT_CODE on purpose. That copy tells the
# user to re-upload as PNG/JPEG — correct for an actually-malformed image
# file, wrong here: the failure is an internal serialization mismatch, not
# anything wrong with the image itself, and by the time this code reaches
# the client the conversation has ALREADY been repaired server-side. Telling
# the user to re-upload would be both inaccurate and unnecessary.
CONTENT_RECOVERY_CODE = "content_recovery"
CONTENT_RECOVERY_USER_MESSAGE = (
    "An image earlier in this conversation couldn't be sent to the model "
    "due to an internal formatting issue. I've fixed it automatically — "
    "you can keep going."
)

# ENG-2689: the same permanence, the opposite remedy. `content_recovery` above
# says "I've fixed it, keep going", which is true for a serialization mismatch
# WE caused. It is false for an image the provider refused as too large: the
# conversation is unstuck (that image is stripped either way) but the thing the
# user wanted done still hasn't happened, and only they can fix it by attaching
# something smaller. Telling them it is fixed is how a user concludes the
# product is broken — the reported session ended in "scrap the whole thing".
#
# anton's message carries the provider's own remedy sentence ("Please resize
# the image and try again"), which is more specific than anything we can write
# here, so this path passes that message through instead of replacing it — the
# one place in this module where the provider's prose is better than ours.
CONTENT_TOO_LARGE_CODE = "content_too_large"
CONTENT_TOO_LARGE_USER_MESSAGE = (
    "An image in this conversation is too large for the model to accept, so "
    "it's been removed and the conversation can continue. Attach a smaller "
    "or lower-resolution copy if you still need it."
)

# Codes whose turns leave a poisoned image in the conversation's stored
# history, so the caller must run `repair_image_content` before returning.
# A set rather than a second `or` at each of the three call sites: the repair
# and the copy are different decisions, and keeping the repair keyed on one
# name means the NEXT permanent image rejection is added here once instead of
# being forgotten at two of three sites. Not named `*_CODE` on purpose — the
# wire-vocabulary inventory test collects those, and this is not a wire code.
CONTENT_REPAIR_CODES: frozenset[str] = frozenset(
    {CONTENT_RECOVERY_CODE, CONTENT_TOO_LARGE_CODE}
)

# Curated copy for an empty wallet or a legacy TokenLimitExceeded failure.
# Known allowance and free-serving-pause refusals have their own codes below.
# Without this the turn would die mid-stream
# with no completion event and no error frame — the SSE connection just closes
# and the renderer's spinner stops, which reads as "Anton is dead" rather than
# an out-of-credits message. The desktop renders a card for the `token_limit`
# code with a single Add-credits button (ENG-1169) — so this copy must not
# instruct actions the card doesn't offer (the old text advertised a "bring your
# own key" button that no longer exists).
#
# NOTE, corrected 2026-08-13: this comment used to claim the server text
# "always outranks the client's fallback copy". That is no longer true —
# ENG-1304 made the desktop card use FIXED client copy for `token_limit` and
# ignore this string (`ChatView.jsx`), because the gateway's wording predated
# pay-as-you-go. So editing this message alone changes nothing a desktop user
# sees; the client must change too. It still reaches non-desktop consumers and
# is the fallback for a client that doesn't hardcode.
# A spent free allowance has its own ALLOWANCE_EXHAUSTED_CODE below. Because
# that code is one an older renderer has no branch for, the delivery order
# matters: the cowork card must reach users
# BEFORE this server change, or a user who has just spent their free grant
# falls through to a buttonless alert at the paid-conversion moment. That is a
# release-ordering constraint, not a merge-ordering one.
TOKEN_LIMIT_USER_MESSAGE = (
    "You're out of credits. Add credits to keep working."
)

# Wire-level code for the out-of-credits case. Named `token_limit` for wire
# back-compat with clients already branching on it. It covers an empty wallet,
# a gateway 402 with no reason, and a plain anton `TokenLimitExceeded`.
TOKEN_LIMIT_CODE = "token_limit"

# Curated copy + wire code for a spent or absent FREE allowance (gateway 429
# `included_allowance_exhausted`). Kept apart from `token_limit` and its
# out-of-credits card: they are different situations.
# MindsHub decides it, and the logic is exact. This reason fires ONLY for a
# model the Free tier covers (`covered_by_tier` "free") on an org that has
# NEVER topped up, because a model Free does not cover always needs the
# wallet. So the person seeing this card has not spent money. Credits
# genuinely unlock the rest of the catalog for them, because the models
# Free does not cover need a wallet they do not have.
# The same reason also fires for an org with NO free grant at all: MindsHub zeroes
# the allowance of an org that is not `free_grant_eligible`, so its first
# request for a model the Free tier covers lands here and nothing ever
# refills. The denial does not say which case it is.
# The card learns that from the MindsHub usage read instead:
# `cowork/services/mindshub_usage.py` relays MindsHub's `free_grant_eligible: false` as
# `freeTokens.limit` 0, and the card says there is no grant when it reads that.
# The failure frame's `reset_at` only supplies the refill time. This string is
# the fallback for consumers that don't render the card, including the channel
# replies `cowork/channels/runtime.py` posts to Slack and Discord, which read
# no `reset_at`. So it makes no refill claim and never states how large the
# allowance or its window is: either would be false for one of the two cases,
# and the window is plan config.
ALLOWANCE_EXHAUSTED_CODE = "included_allowance_exhausted"
ALLOWANCE_EXHAUSTED_USER_MESSAGE = (
    "You have no free allowance left. "
    "Add credits to keep working now."
)

# Curated copy + wire code for a spent subscription window (gateway 429
# `window_allowance_exhausted`, ENG-4186). A Plus or Pro plan covers the model,
# one of its rolling windows (5 hours or 7 days) is used up, and the wallet
# cannot pay. Credits (with balance use on) lift it, else it holds until the
# window frees up; `balance_use: "off"` makes the copy name that setting.
# The gate names that instant on `X-MindsHub-Reset-At`, which rides the failure
# frame as `reset_at`, and which window is spent in the body's `window`, which
# rides it as `window`. The copy names neither: this string is the fallback
# for consumers that do not render the card, and never states a size, because
# the product never shows allowance sizes.
WINDOW_ALLOWANCE_EXHAUSTED_CODE = "window_allowance_exhausted"
WINDOW_ALLOWANCE_EXHAUSTED_USER_MESSAGE = (
    "You've used your plan's allowance for now. "
    "Add credits to keep working now, or wait for it to reset."
)

# Curated copy + wire code for a model the plan does not cover (gateway 403
# `model_not_in_tier`, ENG-4186), when the wallet cannot pay for it either.
# Not an admin's rule, so it never shares the model_restricted card: upgrading
# to the tier the body's `required_tier` names, or adding credits, lifts it.
# `required_tier` rides the failure frame beside the code. With balance use
# beyond the plan off, `balance_use: "off"` rides it too and the copy names that setting.
MODEL_NOT_IN_TIER_CODE = "model_not_in_tier"
MODEL_NOT_IN_TIER_USER_MESSAGE = (
    "Your plan doesn't include this model. "
    "Upgrade your plan or add credits to use it."
)

# Curated copy + wire code for the fleet-wide free-Air spend fuse (gateway 429
# `free_air_daily_spend_fuse_exceeded`). The gate trips it when the day's
# budget for serving free models is spent, and then denies every org
# whose wallet cannot pay until the end of the UTC day. The gate names that
# instant on `X-MindsHub-Reset-At`, which rides the failure frame as
# `reset_at`. The user did nothing to cause this, so the copy must not read as
# their own allowance running out. Adding credits lifts it at once, because a
# wallet that can pay is not subject to the fuse.
FREE_SERVING_PAUSED_CODE = "free_serving_paused"
FREE_SERVING_PAUSED_USER_MESSAGE = (
    "Free models are paused for everyone until the daily budget resets. "
    "Add credits to keep working now."
)

# Curated copy + wire code for a spent budget (gateway 402 `budget_exceeded`).
# Credits do not lift it, so the card sends the user to the console's Budgets tab.
# The gate sends no reset instant, so this code is not in RESET_AT_CODES.
BUDGET_EXCEEDED_CODE = "budget_exceeded"
# The copy when the gateway did not say whose budget it is.
BUDGET_EXCEEDED_USER_MESSAGE = (
    "A spending budget is used up. "
    "An administrator can raise it in Budgets."
)
# Whose budget the gateway's `budget_scope` names; any other scope gets the copy above.
# `user` and `all_members` both cap the caller's own spend.
_BUDGET_SCOPE_OWNERS = {
    "org": "Your organization's",
    "workspace": "This workspace's",
    "api_key": "This API key's",
    "team": "Your team's",
    "user": "Your",
    "all_members": "Your",
}
# One definition of the budget fields' shapes, shared with the coding path.
_BUDGET_SCOPE_PATTERN = BUDGET_SCOPE_PATTERN
_BUDGET_PERIOD_ADJECTIVES = BUDGET_PERIOD_ADJECTIVES
_BUDGET_MODEL_PATTERN = BUDGET_MODEL_PATTERN

# Codes whose failure frame carries the gate's `X-MindsHub-Reset-At` instant as
# `reset_at`, so the card can say when the free way forward comes back.
# responses.py branches on this set for an in-process turn, and
# `turnqueue/producer.py` keeps the hosted worker's `reset_at` only for it. Not
# named `*_CODE` on purpose: the wire-vocabulary inventory test collects those,
# and this is not a wire code.
RESET_AT_CODES: frozenset[str] = frozenset(
    {ALLOWANCE_EXHAUSTED_CODE, WINDOW_ALLOWANCE_EXHAUSTED_CODE, FREE_SERVING_PAUSED_CODE}
)

# Curated copy + wire code for a VELOCITY rate-limit (gateway 429
# `rate_limited`) — the org exceeded requests/tokens per minute, NOT its credit
# balance. A 429's status cannot tell it apart from an allowance stop, so only
# the reason header or the body code selects it. It must never render as
# out-of-credits, which tells the user to buy something that cannot raise a
# per-minute ceiling. The gateway is explicit that the two are different
# (`rate_limited()` in minds/inference/errors.py: "the caller should slow down
# and retry after retry_after seconds, not wait for an allowance reset or add
# credits").
# Copy names the remedy (wait) and rules out the one the user would otherwise
# assume, because they have just been shown a credits card for this.
RATE_LIMITED_CODE = "rate_limited"
RATE_LIMITED_USER_MESSAGE = (
    "Too many requests too quickly. Wait a moment and continue — "
    "this isn't a credits problem."
)

# Curated copy + wire code for a transient billing/auth policy outage — the
# gateway couldn't reach the service that decides whether a call is paid for
# (gateway 503 `policy_unavailable`). This is retryable and must NOT be shown
# as out-of-credits: the user has done nothing wrong and just needs to retry.
POLICY_UNAVAILABLE_CODE = "policy_unavailable"
POLICY_UNAVAILABLE_USER_MESSAGE = (
    "Billing is temporarily unavailable. Please retry in a moment."
)

# Wire code + fallback copy for a model the provider can't serve — the gateway's
# 404 (`X-MindsHub-Reason: unknown_model`, body `code: model_not_found`), a BYOK
# OpenAI 404 carrying the same body code, or the equivalent from Gemini/Anthropic.
# Adding credits can't fix it, so this steers to Settings rather than to the
# out-of-credits card.
#
# The code mirrors the OpenAI-dialect `error.code` that every one of those
# providers emits (and that anton's `classify_404` keys on), so one name travels
# the whole path — gateway → anton → here → the renderer's card. It renames the
# server-invented `unknown_model` wire code (ENG-1282 gave that one a card, so
# the rename moves in lockstep with ChatView.jsx and the inventory test below).
#
# The rename is not cosmetic: under the old name this code could only ever be
# produced by the reason-header branch, whose copy is generic. anton's typed
# ModelUnavailableError — the one that NAMES the model — carries code
# `model_not_found`, so it could never match `MODEL_UNAVAILABLE_CODES` and the
# model id never reached the card. One shared name is what closes ENG-1358.
#
# The copy is only a fallback. anton's ModelUnavailableError carries curated text
# that NAMES the rejected model, and `friendly_turn_error` prefers it — this is
# for a version-skewed anton that sends the reason header without the typed error.
MODEL_NOT_FOUND_CODE = "model_not_found"
MODEL_NOT_FOUND_USER_MESSAGE = (
    "That model isn't available. Switch to another model in Settings."
)

# Curated copy for a provider auth failure — the credential the model gateway
# sees is invalid (revoked / rotated / never provisioned / org drift), so calls
# come back 401 mid-conversation. The desktop renders a richer card for the
# `provider_auth` code (Reconnect MindsHub / Open Settings); this is the fallback
# text. Distinct from token_limit (out of credits) and from the config-absence
# case (no provider configured at all).
AUTH_ERROR_USER_MESSAGE = (
    "Your MindsHub session is no longer valid — reconnect to keep going, or "
    "update your provider key in Settings."
)

# Wire-level code for the auth case. The renderer branches on it to offer a
# "Reconnect" action (re-provision the key in place) instead of "Subscribe".
AUTH_ERROR_CODE = "provider_auth"

# Canonical Anton exception name after its remote scrubber converts an
# exception to ``"TypeName: message"``. Remote errors no longer carry Python
# type identity, so an exact name is the only typed discriminator left.
PROVIDER_AUTH_ERROR_TYPE_NAME = "ProviderAuthError"

# Anton's pre-typed 401 copy, still emitted by the remote worker pods. Those run
# the `minds-anton-scratchpad` image, whose anton is pinned in
# scratchpad-controller (`values-staging.yaml`, `values-prod.yaml`) and bumped
# independently of this server's vendored dep — `turnqueue/producer.py` says so
# and relies on it to let the repos deploy in any order. Until both pins carry
# anton's ProviderAuthError, dropping this prefix would silently downgrade every
# hosted 401 to the generic code and take the Reconnect card with it.
#
# Safe here in a way the in-process `is_auth_error` is not: `remote_turn_error`
# only ever reads anton's own `_scrub` output, never an arbitrary tool
# exception, and the match is anchored to the start of the message.
LEGACY_AUTH_ERROR_MESSAGE_PREFIX = "invalid api key"

# Wire-level codes for the model-403 case — the gateway rejected the requested
# MODEL (the credential itself is fine). Only older pre-wallet gateway/anton
# versions emit these: access_denied meant a plan/tier exclusion and disabled an
# admin kill switch. The current gateway never sends them — it denies a model
# the wallet can't pay for as a 402 ``wallet_empty`` (mapped to ``token_limit``
# above) — so this branch exists purely as back-compat for version-skewed
# deployments. The codes mirror the gateway's own ``error.code`` values so
# nothing is lost in translation, and the renderer keys its card on them.
MODEL_ACCESS_DENIED_CODE = "model_access_denied"
MODEL_DISABLED_CODE = "model_disabled"

# Curated copy + wire code for an admin model rule: an administrator in the
# caller's organization restricted this model. The gateway refuses the call
# with a 403 whose reason stays `permission_denied`, and names the rule on its
# own `X-MindsHub-Deny-Detail: model_restricted` header and in the body's
# `error.deny_detail`. Credits cannot lift it, so the card offers another model
# and never a top-up. The card names the model from the frame's `model`; this
# string is the fallback for consumers that don't render the card, such as the
# channel replies.
MODEL_RESTRICTED_CODE = "model_restricted"
MODEL_RESTRICTED_USER_MESSAGE = (
    "An admin in your organization restricted this model. "
    "Choose another model in Settings."
)

# The org's zero data retention rules the model out (deny detail `zdr_restricted`).
# Like the admin rule, credits can't lift it, so the card offers another model.
ZDR_RESTRICTED_CODE = "zdr_restricted"
ZDR_RESTRICTED_USER_MESSAGE = (
    "Zero data retention is on for your organization, so this model isn't available. "
    "Choose another model in Settings."
)

# The key belongs to a MindsHub workspace its owner may now only view (deny detail
# `workspace_read_only`). Sent under GENERIC_TURN_ERROR_CODE with this copy: the renderer has
# no card for it, and its generic card shows the message.
WORKSPACE_READ_ONLY_USER_MESSAGE = (
    "You can no longer use the MindsHub workspace this key belongs to "
    "(your access there is view-only or was removed), so it can't run models. "
    "Ask a workspace Admin for access, or use a key from another workspace."
)

# Every code that means "the turn died on the MODEL, and picking another one is
# the remedy": the two legacy 403s, the live 404, and the admin model rule. They
# share a renderer card; only its copy differs.
# Public: responses.py branches on this to decide whether the failure frame
# carries `model`. Shared rather than re-listed there, so the two can't drift —
# and so a merge conflict in that elif-chain has no tuple members to silently
# drop (the ENG-1358 re-review's rebase hazard).
MODEL_UNAVAILABLE_CODES = frozenset(
    {
        MODEL_ACCESS_DENIED_CODE,
        MODEL_DISABLED_CODE,
        MODEL_NOT_FOUND_CODE,
        MODEL_RESTRICTED_CODE,
        ZDR_RESTRICTED_CODE,
    }
)

# Fallback copy if the exception somehow carries no usable message — anton
# normally supplies curated, user-facing copy which we pass through verbatim.
# Deliberately neutral: this legacy denial isn't necessarily fixable with
# credits, so the copy steers to picking another model rather than to billing.
MODEL_UNAVAILABLE_FALLBACK_MESSAGE = (
    "That model isn't available right now. Switch to another model in Settings."
)

# The X-MindsHub-Reason header values the inference gateway sets to name the
# billing decision precisely. Preferred over status/message heuristics.
#
# The inference service (its `denial_error()` and `credential_rejected()`)
# emits eleven reasons today: unknown_model,
# rate_limited, wallet_empty, included_allowance_exhausted,
# window_allowance_exhausted, model_not_in_tier,
# free_air_daily_spend_fuse_exceeded, budget_exceeded, policy_unavailable,
# permission_denied and invalid_credentials. Any other gate reason fails closed
# to policy_unavailable.
#
# This module maps the first nine, below. permission_denied (403) and
# invalid_credentials (401) are credential rejections with no reason mapping
# here: they fall through to the rest of `friendly_turn_error`'s ladder, where
# `is_auth_error` picks up anton's typed ProviderAuthError for a 401 and a 403
# stays generic. The one exception is a permission_denied that carries the
# deny detail below: `_is_model_restricted` maps that to MODEL_RESTRICTED_CODE.
_REASON_WALLET_EMPTY = "wallet_empty"
_REASON_ALLOWANCE_EXHAUSTED = "included_allowance_exhausted"
_REASON_WINDOW_ALLOWANCE_EXHAUSTED = "window_allowance_exhausted"
_REASON_MODEL_NOT_IN_TIER = "model_not_in_tier"
_REASON_FREE_AIR_FUSE = "free_air_daily_spend_fuse_exceeded"
_REASON_BUDGET_EXCEEDED = "budget_exceeded"
_REASON_POLICY_UNAVAILABLE = "policy_unavailable"
_REASON_UNKNOWN_MODEL = "unknown_model"
_REASON_RATE_LIMITED = "rate_limited"

# Not a reason. The gateway adds this detail beside a `permission_denied` 403
# when an admin model rule refused the call rather than the credential. It
# rides the `X-MindsHub-Deny-Detail` header and the body's `error.deny_detail`,
# so a client that reads only the reason still sees the same 403 as before.
_DENY_DETAIL_MODEL_RESTRICTED = "model_restricted"
_DENY_DETAIL_ZDR_RESTRICTED = "zdr_restricted"
_DENY_DETAIL_WORKSPACE_READ_ONLY = "workspace_read_only"

# Wire-level code for a transient provider incident that didn't clear within
# anton's retry budget (ENG-673) — the model provider (or an upstream it depends
# on) was overloaded/erroring mid-stream and backoff-retry ran out of time. The
# renderer keys a card on it (retry, and — for BYOK/direct users — a MindsHub
# cross-provider-failover nudge), so it's distinct from the model-gate codes.
PROVIDER_OVERLOADED_CODE = "provider_overloaded"

# Fallback copy if the exception carries no usable message — anton normally
# supplies curated, user-facing copy which we pass through verbatim.
PROVIDER_OVERLOADED_FALLBACK_MESSAGE = (
    "The model provider is having a temporary incident and didn't recover in "
    "time. Try again in a moment."
)

# Redacted stand-in for any failure we haven't mapped — never the raw
# provider text.
GENERIC_TURN_ERROR_MESSAGE = "An unexpected error occurred."

# Wire-level code for an unmapped failure. Kept stable so existing
# clients (which may branch on it) keep working after the migration.
GENERIC_TURN_ERROR_CODE = "anton_error"

# Message for a turn the watchdog ended after it made no progress
# (TurnLifecycle.timed_out), not the model, provider, or user Stop. Paired
# with GENERIC_TURN_ERROR_CODE, not a code of its own — same as
# TurnInterrupted below.
INTERRUPTED_TURN_MESSAGE = "The response was interrupted before it finished. Please try again."

# The server stopped while the turn ran: a shutdown, or a crash that boot
# recovery finds afterwards. A code of its own because the next step differs
# from anton_error: nothing about the request or the agent failed, the answer
# streamed so far is kept, and sending the question again works once the
# server is back. A proxy that outlives the server can send the same frame to
# a client whose stream the crash cut.
TURN_LOST_CODE = "turn_lost"
TURN_LOST_MESSAGE = (
    "The server stopped before this answer finished. The answer ends where it "
    "was cut off. Please send your question again."
)

# anton ended a model call that sent no output within its deadline. Its own
# message names the deadline, so it passes through; this is the fallback for
# an empty one. A code of its own because the next step differs from
# anton_error: the model, not the agent, went silent.
MODEL_TIMEOUT_CODE = "model_timeout"
MODEL_TIMEOUT_USER_MESSAGE = "The model didn't respond, so this turn was ended. Please try again."

# The UI heard nothing for its idle window and cancelled the turn with
# reason "stalled". Saved as a failure with this code, so a reload shows the
# stall card instead of a partial answer that reads like a Stop. Same
# sentence the UI shows live.
STALLED_CODE = "stalled"
STALLED_TURN_MESSAGE = "The response stalled and was ended. Please try sending again."

# Curated copy for scratchpad-controller literals that carry no "TypeName:"
# prefix at all (main.py's own turn_failed publishes), so the type-name parse
# in remote_turn_error never sees them. Matched by prefix/suffix rather than
# passed through verbatim: some carry an optional "; stderr tail: ..." suffix
# or an interpolated correlation_id, neither of which must reach the user.
POD_STREAM_ENDED_PREFIX = "pod stream ended without a terminal event"
POD_STREAM_ENDED_USER_MESSAGE = "The turn ended unexpectedly. Please try again."
TURN_ABORTED_TIMEOUT_PREFIX = "turn aborted: hard turn timeout"
# The controller's other turn ceiling, which also counts time a question waited
# on the user. Same outcome for the user, so the same copy.
TURN_ABORTED_WALL_CLOCK_PREFIX = "turn aborted: wall-clock limit"
TURN_ABORTED_TIMEOUT_USER_MESSAGE = (
    "This turn took too long and was stopped. Try again with a smaller request."
)
TURN_ABORTED_STALL_PREFIX = "turn aborted: no output within stall window"
TURN_ABORTED_STALL_USER_MESSAGE = (
    "This turn stopped producing output and was ended. Please try again."
)
# MissingOrganization (_scratchpad_id_for_job): "job {correlation_id} has no
# organization_id; ...". The correlation_id prefix varies per job — matched
# on the static suffix, which doesn't. A data-integrity condition, not
# something a plain retry is guaranteed to fix, so the copy steers to
# support rather than implying "just try again" will resolve it.
MISSING_ORGANIZATION_SUFFIX = (
    "has no organization_id; refusing to run a turn without an "
    "organization-scoped workspace"
)
# Anchored at the front as well, because the suffix test alone is the one
# match here that a scrubbed "TypeName: message" could satisfy: an exception
# whose message merely ENDS with the controller's phrasing would take this
# branch ahead of its own, trading (say) the provider-auth card for workspace
# copy.
#
# "job " is what the live path sends: _run_job catches MissingOrganization
# while resolving the scratchpad id and publishes the message verbatim, then
# returns before dispatching, so the exception never reaches _fail_job and
# _handle_anton_turn_k8s's own guard never fires. The typed shape is kept as
# defensive cover for a controller change that lets it through, not because
# anything emits it today.
MISSING_ORGANIZATION_PREFIXES = ("job ", "MissingOrganization:")
MISSING_ORGANIZATION_USER_MESSAGE = (
    "This task's workspace couldn't be set up. Please try again — if it "
    "keeps happening, contact support."
)
# The two failures whose user-facing sentence we author ourselves: anton's
# no-terminal-event fallback (anton/cloud_turn/__main__.py) and
# scratchpad-controller's PEL reclaim (pel_reclaim.py's ORPHANED_ERROR).
# Both are fixed constants at their source with nothing interpolated, so they
# are matched WHOLE rather than on the "TypeName:" prefix — an exception class
# of either name wrapping provider text then cannot ride the prefix through to
# the user, and this module keeps its promise never to pass raw provider text
# on. Drift at either source falls through to the generic message, which is
# the safe direction to fail.
SELF_AUTHORED_TURN_FAILURES = frozenset({
    "TurnInterrupted: The turn ended unexpectedly. Please try again.",
    "TurnWorkerLost: the worker running this turn stopped before it finished; "
    "the turn was not retried",
})

# scratchpad-controller publishes a cancel two ways. main.py's own cancel
# branch sends this bare literal, and nothing else produces it, so it is
# proof of a cancel on its own.
REMOTE_CANCEL_LITERAL = "cancelled"
# A keepalive-driven cancel instead unwinds through _run_job's CancelledError
# handler into _fail_job, which shapes it as "ExceptionType: message". That
# is the only shape reachable while the pod is still starting, because the
# per-stream-line cancel check needs stream lines to run and none exist
# before the pod is Running.
#
# Ambiguous on its own: a controller replica without a shutdown drain also
# sends it when its whole process is cancelled, as SIGINT in a local run
# cancels every job task (a draining controller ends those turns with
# "TurnInterrupted" instead). A hosted SIGTERM never gets there: as PID 1
# such a controller ignores it until the kubelet kills it, and a peer later
# reports the turn as lost. Reading this string as a cancel would end the
# turn with partial text, no error frame and no lookup id: the one failure
# class that would come out of this change LESS visible. Callers confirm it
# against the cancel flag before treating it as a Stop.
REMOTE_CANCEL_VIA_FAIL_JOB = "RuntimeError: cancelled"

# live_pod.py raises a bare RuntimeError from two places when the pod never
# reaches Running: a terminal phase before Running (kubelet rejected or
# evicted it) and the poll deadline expiring (no gVisor capacity, a quota
# block, a cold node still pulling the image). Both are caught by
# _handle_anton_turn_k8s's own generic except Exception, so neither carries a
# type prefix. The deadline one is the capacity/image-pull class, which is
# the one that clusters — matched on the family rather than one raise site,
# and on markers rather than the interpolated timeout, which can be retuned.
# pod_name/phase are k8s-controlled (safe), but a fixed message is returned
# anyway rather than echoing internal names to the user.
LIVE_POD_PREFIX = "live pod "
LIVE_POD_NEVER_RAN_MARKERS = ("before Running", "did not reach Running within")
LIVE_POD_NEVER_RAN_USER_MESSAGE = (
    "This task's sandbox failed to start. Please try again."
)
# live_pod.py's PodIdentityMismatch: "pod {name} belongs to scratchpad {a!r},
# not {b!r}" — a refusal to run in another scratchpad's workspace. The
# squatting pod is not discarded, so a plain retry hits it again until the
# reaper clears it; the copy steers to support rather than promising a retry
# will work, and never echoes the two scratchpad ids the message carries.
POD_IDENTITY_MISMATCH_PREFIX = "pod "
POD_IDENTITY_MISMATCH_MARKER = "belongs to scratchpad"
POD_IDENTITY_MISMATCH_USER_MESSAGE = (
    "This task's sandbox couldn't be started safely. Please try again — if it "
    "keeps happening, contact support."
)

# The exception-shaped type name the remote producer sends when no reply
# arrives for a turn. `cowork.turnqueue.producer.UNRESPONSIVE_WORKER_ERROR` is
# built from this constant, so the string it puts on the reply stream and the
# branch below cannot drift apart.
WORKER_UNRESPONSIVE_TYPE_NAME = "TurnWorkerUnresponsive"

# Wire-level code for "the worker never answered". Distinct from
# GENERIC_TURN_ERROR_CODE on purpose: this one means the turn never ran, which
# is an infrastructure fault, while anton_error means anton ran and raised
# something we don't recognise. They were indistinguishable until 2026-08-31,
# when every scratchpad pod failed to start and the resulting outage read as an
# agent bug for four hours.
WORKER_UNRESPONSIVE_CODE = "worker_unresponsive"

WORKER_UNRESPONSIVE_MESSAGE = (
    "The agent didn't start, so this turn never ran. That's a fault on our "
    "side rather than a problem with your request. Try again in a moment."
)

# Wire code for a request refused because no database connection, or no file
# store slot, freed within POOL_TIMEOUT. Before a stream exists the sentence
# is a 503's `detail` (cowork.server). Inside one it is a response.failed
# frame that carries `retry_after` and `retry_at`, as rate_limited does. The
# web UI waits for Retry-After, or the frame's `retry_at`, before it offers a
# retry, and the sentence names the wait for clients that read neither.
SERVER_BUSY_CODE = "server_busy"


def server_busy_message(retry_after: int) -> str:
    unit = "second" if retry_after == 1 else "seconds"
    return f"Cowork is busy. Try again in about {retry_after} {unit}."


# Message for a cloud turn refused because the copy of its project's files
# was refused (ProjectFilesRefused in cowork.services.project_file_copy, whose
# ProjectFilesRefusal says why), so the turn does not run on files the project
# may no longer back. Only NOT_EMPTIED, a copy that could not finish and could
# not empty its folder, reaches a stored conversation, and a later turn tries
# that copy again; no route stores a conversation or project whose name gets
# the other refusals. It rides GENERIC_TURN_ERROR_CODE, which the renderer
# draws as the message alone, so no renderer change goes with it.
PROJECT_FILES_REFUSED_MESSAGE = "Cowork couldn't prepare this project's files; try again."


def is_image_format_error(exc: Exception) -> bool:
    """Detect the Anthropic 400 raised when an image reaches the model as
    the OpenAI-style ``image_url`` content block instead of Anthropic's
    ``image`` block. Surfaces as e.g.::

        Input tag 'image_url' found using 'type' does not match any of
        the expected tags: 'image'

    The block format is built upstream (anton-core / the provider
    adapter), so we can't repair it here — but we can recognise the
    failure and trade the raw provider JSON for a clean message.
    """
    s = str(exc).lower()
    if "image_url" in s and ("expected tag" in s or "does not match" in s):
        return True
    # Other phrasings of "this image content block was rejected".
    return "image" in s and ("unsupported image" in s or "could not process image" in s)


# ENG-2689's discriminator, deliberately NOT an isinstance check against
# `anton.core.llm.provider.ContentTooLargeError`. The class NAME is the only
# thing that survives the remote hop (`anton.cloud_turn.__main__._scrub` emits
# "<Type>: <message>"), so keying on it here keeps both transports on one rule.
# `code` is checked too because it is the attribute anton actually declares,
# and a future rename of the class should not silently downgrade this to the
# wrong card.
CONTENT_TOO_LARGE_TYPE_NAME = "ContentTooLargeError"


_CONTENT_SHAPE_PHRASES = (
    "supported values are",
    "does not match any of the expected tags",
)

# Quoted content-block type names. Quoted because these dialects quote both the
# offending tag and the permitted ones; an unquoted provider falls through to
# the generic handling, which is the safe direction to be wrong in.
_CONTENT_BLOCK_TOKENS = (
    "image", "image_url", "input_image", "input_file", "input_audio",
    "input_text", "output_text", "refusal", "tool_use", "tool_result",
    "document", "computer_screenshot",
)


def _names_a_content_block(message_low: str) -> bool:
    return any(
        f"'{tok}'" in message_low or f'"{tok}"' in message_low
        for tok in _CONTENT_BLOCK_TOKENS
    )


# The offending field, when the stringified error happens to carry one. This
# path only ever sees a repr of the provider body (anton is unimportable or
# older), so there is no structured param to read — but recovering it when it
# IS there removes the last family of false positives: `modalities` legitimately
# takes the value 'image', so "Supported values are: 'image', 'audio'" for a bad
# `modalities` otherwise looks exactly like a content-block rejection and costs
# the user every image in the conversation. No match means we fall back to the
# token rule rather than guessing.
_PARAM_IN_REPR = re.compile(r"""['"]param['"]\s*:\s*['"]([^'"]+)['"]""")


def _param_points_at_content(message: str) -> bool | None:
    """True/False when a param is recoverable, None when there is none to read."""
    found = _PARAM_IN_REPR.search(message)
    if found is None:
        return None
    param = found.group(1).lower()
    return ".content[" in param or param.endswith(".content")


def is_content_too_large_error(exc: Exception) -> bool:
    """Whether the provider refused this turn because an image is too BIG.

    A strict subset of `is_content_validation_error`: anton raises a subclass,
    so everything true here is also true there. It must therefore be checked
    FIRST wherever both are consulted, or the broader detector wins and the
    user is told an unfixed problem was fixed.
    """
    if type(exc).__name__ == CONTENT_TOO_LARGE_TYPE_NAME:
        return True
    return getattr(exc, "code", None) == CONTENT_TOO_LARGE_CODE


def is_content_validation_error(exc: Exception) -> bool:
    """Detect a permanent, content-SHAPED provider rejection — a content block
    in conversation history reached the model in a shape it doesn't parse
    (ENG-1992), not a provider-availability issue. Retrying the identical
    request fails identically every time, since the same translation runs
    fresh from stored history on every call — the request never changes
    between attempts.

    A strict superset of the older, narrower `is_image_format_error`: this
    recognizes BOTH known dialects (OpenAI Responses' "Invalid value: 'x'.
    Supported values are: ..." and Anthropic's "Input tag 'x' found using
    'type' does not match any of the expected tags"), and the caller that
    detects this repairs the conversation's stored history (unlike
    `is_image_format_error`, whose own docstring says it can't).

    Also matches the too-large family (ENG-2689), whose anton type subclasses
    this one — which is why `is_content_too_large_error` is consulted FIRST
    wherever both are, and why this detector must not be "tightened" to
    exclude it: the repair it gates is correct for both.
    """
    try:
        from anton.core.llm.provider import ContentValidationError

        if isinstance(exc, ContentValidationError):
            return True
    except Exception:
        # anton not importable / the type moved — fall back to the stable
        # provider-message phrasings below.
        pass
    s = str(exc).lower()
    # Corroboration required. These phrases are generic enum-validation prose —
    # a provider emits "Supported values are: ..." for any bad enum, including
    # `reasoning_effort` and `tool_choice`. Acting on the phrase alone makes
    # this function's caller strip EVERY image from the conversation's stored
    # history and tell the user it fixed things, while the real configuration
    # error goes unaddressed (review of ENG-2689). Verified: before this guard,
    # a `reasoning_effort` typo did exactly that.
    #
    # anton applies the same rule at the source; this fallback only runs when
    # anton is unimportable or older, so the two must agree or the looser one
    # decides.
    if not any(p in s for p in _CONTENT_SHAPE_PHRASES):
        return False
    # A param the provider named, when we can recover it, is decisive either way.
    points_at_content = _param_points_at_content(s)
    if points_at_content is not None:
        return points_at_content
    return ".content[" in s or _names_a_content_block(s)


def is_token_limit_error(exc: Exception) -> bool:
    """Detect an out-of-credits failure: anton's ``TokenLimitExceeded`` or an
    exhausted credit balance (a 402 / "insufficient credits" message). Both map
    to the ``token_limit`` code so the client shows the curated out-of-credits
    card instead of a generic crash. ``friendly_turn_error`` maps anton's
    allowance and free-serving-pause subclasses to their own codes before
    this runs.
    """
    try:
        from anton.core.llm.provider import TokenLimitExceeded

        if isinstance(exc, TokenLimitExceeded):
            return True
    except Exception:
        # anton not importable / the type moved — fall back to matching the
        # stable messages the upstream constructs for these cases.
        pass
    s = str(exc).lower()
    # 429 token-allowance exhausted (the original case).
    if "429" in s and "limit exceeded for tokens" in s:
        return True
    # Spent credit balance — a 402, or any "insufficient/no credits|quota"
    # phrasing. Scoped to credit/quota/token context so unrelated 402s or
    # "insufficient permissions" don't get mislabelled.
    if "402" in s and ("credit" in s or "quota" in s or "token" in s):
        return True
    if "insufficient" in s and ("credit" in s or "quota" in s):
        return True
    if "out of credit" in s or "no credit" in s or "out of quota" in s:
        return True
    return False


def model_unavailable_info(exc: Exception) -> tuple[str, str] | None:
    """``(code, model)`` when the turn died on the legacy gateway's structured
    model-403 — anton's ``ModelUnavailableError`` carrying
    ``code ∈ {model_access_denied, model_disabled}`` and the model alias.
    Only pre-wallet gateway/anton versions raise it; kept as back-compat.
    The duck-typed fallback accepts any code in ``MODEL_UNAVAILABLE_CODES``, so
    anton's ``model_not_found`` 404 and its ``ModelRestrictedError`` subclass
    (``model_restricted``) still name the model when the type isn't importable.

    Prefers the typed check; falls back to duck-typing on the ``code``/
    ``model`` attributes so a version-skewed anton (type not importable /
    moved) still maps correctly. Deliberately NO string matching: a message
    mentioning "model" or "403" must never trigger the plan card — only the
    structured code the gateway emitted can.
    """
    try:
        from anton.core.llm.provider import ModelUnavailableError

        if isinstance(exc, ModelUnavailableError):
            return exc.code, exc.model
    except Exception:
        pass
    code = getattr(exc, "code", None)
    if isinstance(code, str) and code in MODEL_UNAVAILABLE_CODES:
        return code, str(getattr(exc, "model", "") or "")
    return None


def provider_overloaded_info(exc: Exception) -> tuple[str, str] | None:
    """``(code, model)`` when the turn died on a transient provider incident
    that outlasted anton's retry budget — anton's ``ProviderOverloadedError``
    carrying ``code == provider_overloaded`` and the model alias (ENG-673).

    Prefers the typed check; falls back to duck-typing on ``code``/``model`` so a
    version-skewed anton (type not importable / moved) still maps. Deliberately
    NO string matching — only the structured code triggers the card.
    """
    try:
        from anton.core.llm.provider import ProviderOverloadedError

        if isinstance(exc, ProviderOverloadedError):
            return exc.code, str(getattr(exc, "model", "") or "")
    except Exception:
        pass
    code = getattr(exc, "code", None)
    if code == PROVIDER_OVERLOADED_CODE:
        return code, str(getattr(exc, "model", "") or "")
    return None


def is_model_timeout_error(exc: Exception) -> bool:
    """Whether ``exc`` is anton's ``ModelCallTimeoutError``: a model call sent
    no output within its deadline.

    Typed check first; it keeps matching if anton ever changes the class's
    wire code. The duck-typed fallback keys on the structured ``code`` and
    excludes anything carrying ``.response`` or ``.request``. An SDK error fills ``.code`` from a body a
    BYOK endpoint controls, and the OpenAI and Anthropic SDKs set ``.request``
    on every error, including the bare ``APIError`` that a mid-stream SSE
    error frame raises with no ``.response``. anton also wraps that bare error
    into its own fixed-code error (``except openai.APIError`` in
    ``OpenAIProvider``'s stream readers), so it should never arrive here
    unwrapped.
    """
    if isinstance(exc, ModelCallTimeoutError):
        return True
    return (
        getattr(exc, "code", None) == MODEL_TIMEOUT_CODE
        and not hasattr(exc, "response")
        and not hasattr(exc, "request")
    )


def is_auth_error(exc: Exception) -> bool:
    """Whether ``exc`` is Anton's canonical LLM-provider auth failure.

    Provider and tool errors can contain arbitrary 401 or invalid-key text. Only
    Anton's typed exception proves the failed credential belongs to the active
    LLM provider and may select the reconnect/update-key card.

    Imported lazily, so an anton without this symbol loses one error card rather
    than failing the app import. The billing subclasses at the top of this
    module import eagerly because the anton-agent floor in pyproject.toml ships
    them.
    """
    try:
        from anton.core.llm.provider import ProviderAuthError

        return isinstance(exc, ProviderAuthError)
    except Exception:
        # A version-skewed anton predates the typed error, so its 401 still
        # arrives as the bare ConnectionError copy the pods emit.
        return isinstance(exc, ConnectionError) and str(exc).lower().startswith(
            LEGACY_AUTH_ERROR_MESSAGE_PREFIX
        )


def auth_error_detail(provider_label: str, reconnectable: bool) -> str:
    """Provider-aware copy for an auth failure.

    MindsHub (managed) → the fix is to re-provision the key in place
    ("reconnect"); a BYOK provider → the user must fix their own key in Settings,
    so do NOT tell them to reconnect MindsHub.
    """
    if reconnectable:
        return "Your MindsHub session is no longer valid — reconnect to keep going."
    return f"Your {provider_label} API key is no longer valid — update it in Settings."


_UNSET: object = object()


def _cause_chain(*, exc: BaseException) -> Iterator[BaseException]:
    """``exc`` and every exception it was chained from, outermost first.

    anton wraps the provider SDK's error (``raise ... from exc``), so the
    response a reader needs usually sits on a cause rather than on the
    exception handed in. Follows ``__cause__``, falling back to
    ``__context__``, and stops at an exception it has already yielded, so a
    cyclic chain cannot loop.
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)


def _response_url_host(resp: object) -> str | None:
    """Hostname the request that produced ``resp`` was sent to, lowercased.

    httpx carries the URL on the response itself (``resp.url``) and on its
    ``request``; the SDKs' status errors expose that response. Returns ``None``
    when no URL is available (a synthetic error, or headers attached directly
    to the exception with no response object).
    """
    # Everything is guarded: this runs inside turn-failure handling, which
    # must never raise. Notably httpx.Response.url is a property that RAISES
    # (RuntimeError) when the response has no request attached — getattr does
    # not swallow that.
    try:
        url = getattr(resp, "url", None)
        if url is None:
            url = getattr(getattr(resp, "request", None), "url", None)
        if url is None:
            return None
        # httpx.URL exposes .host directly; anything else is parsed as a string.
        host = getattr(url, "host", None)
        if not host:
            host = urlparse(str(url)).hostname
    except Exception:
        return None
    return str(host).lower() if host else None


def _http_error_context(
    exc: BaseException,
) -> tuple[int | None, str | None, str | None]:
    """Extract ``(status, reason, host)`` from a turn failure — the upstream
    HTTP status, the gateway's ``X-MindsHub-Reason`` header, and the hostname
    the failing request was sent to.

    anton wraps the provider SDK's ``APIStatusError`` in a ``ConnectionError`` /
    ``TokenLimitExceeded`` (``raise ... from exc``), so the structured status and
    the response headers live on the chained cause, not the exception we're
    handed. We walk the ``__cause__`` / ``__context__`` chain looking for a
    response carrying ``X-MindsHub-Reason`` (wallet_empty /
    included_allowance_exhausted / policy_unavailable / unknown_model), which
    names the billing decision exactly and lets us skip brittle status/message
    matching. When the header is found, the status and host are taken from that
    SAME exception so the trio always describes one response; otherwise they
    come from the first exception in the chain with a ``status_code``. The host
    lets callers tell a gateway billing decision from a BYOK provider's own
    status. Returns ``(None, None, None)`` for a plain exception with no HTTP
    context.

    anton's typed billing stops and its ``TransientProviderError`` carry a
    ``status_code`` but no response, so for them the host is None. The
    bare-status rule depends on that: pairing a wrapper's status with a later
    entry's host would read an upstream 503 the gateway relayed as the
    gateway's own. The body-code rung reads its host off the response that
    carried the body instead (``_gateway_body_denial``).
    """
    status: int | None = None
    host: str | None = None
    for cur in _cause_chain(exc=exc):
        code = getattr(cur, "status_code", None)
        # httpx.Headers (case-insensitive) on the SDK error's `.response`,
        # or a headers mapping some clients attach directly to the error.
        resp = getattr(cur, "response", None)
        headers = getattr(resp, "headers", None)
        if headers is None:
            headers = getattr(cur, "headers", None)
        reason = None
        if headers is not None:
            try:
                reason = headers.get("x-mindshub-reason") or headers.get(
                    "X-MindsHub-Reason"
                )
            except Exception:
                reason = None
        if reason:
            # The header names the billing decision; report the status and
            # origin of the exception that carries it, never a mix of chain
            # entries.
            if not isinstance(code, int):
                code = getattr(resp, "status_code", None)
            return (
                code if isinstance(code, int) else None,
                str(reason).strip().lower(),
                _response_url_host(resp),
            )
        if status is None and isinstance(code, int):
            status = code
            host = _response_url_host(resp)
    return status, None, host


def _configured_minds_host() -> str | None:
    """Hostname of the MindsHub API URL this install is configured to call.

    Read from user settings (``minds_url``); when settings can't be loaded
    (e.g. no DB in a bare context), use the desktop launch origin or the
    standalone server's environment-aware default.
    """
    url: str | None
    try:
        from cowork.common.settings.user_settings import get_user_settings

        url = get_user_settings().minds_url
    except Exception:
        url = None
    if not url:
        url = desktop_minds_api_origin() or default_minds_url()
    if "://" not in url:
        url = f"https://{url}"
    try:
        host = urlparse(url).hostname
    except Exception:
        return None
    return host.lower() if host else None


def _from_minds_gateway(host: str | None) -> bool:
    """Whether the failing request went to the configured MindsHub gateway.

    Gates body-code reads, the body deny detail, the bare-status 402/503
    billing fallbacks and, through ``_origin_is_known_third_party``, the reason
    header. A self-hosted ``minds_url`` that never resolves makes this False
    for the real gateway; the typed billing rung in ``friendly_turn_error``
    covers that case. The same statuses from a BYOK provider mean something
    else entirely and must not surface billing copy. An unknown origin (no URL
    on the failure) is treated as not-the-gateway, so ambiguous failures stay
    generic.
    """
    if not host:
        return False
    expected = _configured_minds_host()
    return expected is not None and host == expected


class _BodyDenial(NamedTuple):
    """The gateway's body ``code``, read off one exception in a failure's cause chain."""

    code: str
    # Host of the response on the same exception that carries the body, never
    # another chain entry's, as in `_DenyDetail`. anton's typed billing stops
    # carry no response of their own, so the host `_http_error_context`
    # reports for them is None; the SDK error they are raised from holds both
    # the body and the response.
    host: str | None


def _gateway_body_denial(*, exc: BaseException) -> _BodyDenial | None:
    """The gateway's body ``code`` from anywhere in the cause chain, if any.

    Fallback discriminator for a lane that delivers the body but loses the
    ``X-MindsHub-Reason`` header — the failure mode ENG-1363 reports on the
    Anthropic ``/v1/messages`` door. The gateway sets ``code`` and ``reason`` to
    the same value, so one substitutes for the other.

    Reads both dialects: the OpenAI SDK peels the ``error`` envelope so ``code``
    sits at top level, while a proxy may deliver it nested. Returns only values
    this module knows, so an unrelated provider ``code`` can never be mistaken
    for a gateway denial (ENG-1537).

    **The caller must host-gate this** on the returned ``host``, exactly like
    the bare-status rule below. A response body is third-party-controlled on a
    BYOK ``OPENAI_COMPATIBLE`` provider, so without the gate any endpoint could
    send ``{"code": "wallet_empty"}`` and put our billing CTA — and the MindsHub
    top-up link — in front of a user who has no MindsHub balance at all. The
    allowlist alone does not prevent that: it constrains WHICH verdict can be
    selected, not WHO can select one.
    """
    known = (
        _REASON_WALLET_EMPTY,
        _REASON_ALLOWANCE_EXHAUSTED,
        _REASON_WINDOW_ALLOWANCE_EXHAUSTED,
        _REASON_MODEL_NOT_IN_TIER,
        _REASON_FREE_AIR_FUSE,
        _REASON_BUDGET_EXCEEDED,
        _REASON_POLICY_UNAVAILABLE,
        _REASON_UNKNOWN_MODEL,
        _REASON_RATE_LIMITED,
    )
    for cur in _cause_chain(exc=exc):
        body = getattr(cur, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], dict):
            body = body[0]  # Gemini's single-element-array dialect
        if isinstance(body, dict):
            env = body.get("error") if isinstance(body.get("error"), dict) else {}
            code = body.get("code") or env.get("code")
            if isinstance(code, str) and code in known:
                return _BodyDenial(
                    code=code, host=_response_url_host(getattr(cur, "response", None))
                )
    return None


def retry_after_seconds(exc: BaseException) -> float | None:
    """The ``Retry-After`` hint from anywhere in the cause chain, in seconds.

    The gateway sends it on every velocity 429 as integer seconds. The renderer
    needs it to time-gate its Retry button: an ungated retry re-sends a large
    context into the limiter that just refused it, which is the same
    amplification loop the fix removed — only user-initiated (ENG-1537).

    Integer-seconds form only. The HTTP-date form is legal but nothing in use
    emits it, and misreading a date as a number would gate the button for
    centuries; unparseable, negative and non-finite values are dropped so the
    caller falls back to an ungated (but honest) card.
    """
    for cur in _cause_chain(exc=exc):
        resp = getattr(cur, "response", None)
        headers = getattr(resp, "headers", None) or getattr(cur, "headers", None)
        if headers is not None:
            try:
                raw = headers.get("retry-after") or headers.get("Retry-After")
            except Exception:
                raw = None
            if raw is not None:
                try:
                    secs = float(str(raw).strip())
                except (TypeError, ValueError):
                    secs = None
                if (
                    secs is not None
                    and secs == secs  # not NaN
                    and secs not in (float("inf"), float("-inf"))
                    and secs >= 0
                ):
                    # Clamped HERE, at the source, so `retry_after` and
                    # `retry_at` can never disagree on the wire. Unclamped, a
                    # hostile or unit-confused header put 999999999999 on the
                    # payload while `retry_at` was dropped for being out of
                    # datetime range — two fields describing one wait, one
                    # absurd and one absent (review: pnewsam). Desktop reads
                    # only `retry_at`, but the interval exists for non-desktop
                    # consumers and is reachable through the reason header,
                    # which is not host-gated.
                    return min(secs, _MAX_RETRY_AFTER_S)
    return None


# Largest `Retry-After` we will honour, in seconds — applied by BOTH
# `retry_after_seconds` and `retry_at_instant` so the interval and the instant
# always describe the same wait. Anything beyond a day is either hostile or a
# unit error (an endpoint emitting epoch-millis), and every consumer clamps far
# below it anyway: the desktop card gates at 10 minutes, and anton cards
# immediately above its own 60s cap.
_MAX_RETRY_AFTER_S = 86_400.0


def retry_at_instant(retry_after: float | None) -> str | None:
    """``retry_after`` seconds as an absolute, offset-bearing UTC instant.

    The renderer time-gates its Retry button, and it needs an anchor. It cannot
    use the message's own ``created_at``: cowork-server serialises that naive
    and offset-less, so JavaScript parses it as LOCAL time — west of UTC the
    button gates for hours, east of it the gate silently no-ops. A test suite
    pinned to ``TZ=UTC`` cannot see either.

    So the anchor is computed here, where the clock and the interval are both
    known, and sent as an explicit instant. Offset-bearing on purpose: an
    unqualified ISO string would reintroduce exactly the parsing ambiguity this
    exists to remove (ENG-1537).
    """
    # Bounded before the arithmetic. `timedelta` raises OverflowError past the
    # datetime range, and this runs INSIDE the terminal error handler — an
    # unhandled raise there skips `persist()` and `buffer.close("error")`, so
    # the SSE buffer never terminates and the client spins on keepalives
    # forever with no failure frame. A hint beyond a day is meaningless anyway:
    # the renderer clamps its gate to 10 minutes, and anton cards immediately
    # above its own 60s cap.
    if retry_after is None or not (0 <= retry_after <= _MAX_RETRY_AFTER_S):
        return None
    return (
        datetime.now(timezone.utc) + timedelta(seconds=float(retry_after))
    ).isoformat().replace("+00:00", "Z")


def gate_reset_at(exc: BaseException) -> str | None:
    """The ``X-MindsHub-Reset-At`` instant from anywhere in the cause chain.

    Read whatever the denial reason, so the caller decides which codes carry
    it (``RESET_AT_CODES``). The auth gate sets it from the billing window's
    end on an allowance denial (`inference_authorize.py`,
    ``reset_at=window.end``) and from the end of the UTC day on the free-Air
    spend fuse, and deliberately leaves it unset on a velocity denial — so its
    presence is itself a signal.

    Passed through as the opaque ISO string the gate sent; the renderer owns
    formatting and the fallback copy for a missing value, because only it knows
    the viewer's locale and timezone. Returned as-is rather than parsed here: a
    server-side parse would have to pick a timezone, and picking the wrong one
    shifts the time the user reads (ENG-1537).
    """
    for cur in _cause_chain(exc=exc):
        resp = getattr(cur, "response", None)
        headers = getattr(resp, "headers", None) or getattr(cur, "headers", None)
        if headers is not None:
            try:
                raw = headers.get("x-mindshub-reset-at") or headers.get("X-MindsHub-Reset-At")
            except Exception:
                raw = None
            if raw:
                return str(raw)
    return None


def _origin_is_known_third_party(host: str | None) -> bool:
    """Whether the failing request provably went somewhere that is NOT our gateway.

    Deliberately three-valued, unlike ``_from_minds_gateway``: this answers
    "do we KNOW it was someone else", so an unknown origin (``host is None``)
    is not treated as third-party.

    That distinction is the whole reason the header carrier could be gated at
    all. A flat ``not _from_minds_gateway(host)`` also rejects the
    unknown-origin case, which breaks
    ``test_reason_header_maps_even_without_request_url`` — a deliberate test
    asserting the header still maps when the response carries no URL.

    Leaving unknown-origin trusted is safe, and checked (ENG-1686). A real SDK
    error always carries its request, so ``host`` resolves for every genuine
    HTTP response. There are exactly two routes to ``host is None``, and a
    remote server can choose neither:

    1. a response with no request attached — its ``.url`` raises
       ``RuntimeError``, which is our own client plumbing, not the peer's;
    2. an exception carrying ``headers`` with **no response object at all**
       (``_http_error_context`` falls back to ``getattr(cur, "headers", None)``,
       and ``_response_url_host`` names this case too). Nothing in anton or
       cowork-server raises such an exception today, so the lane is unreachable
       rather than merely unlikely — but a future client that attaches headers
       directly to an error would reopen it silently, which is why it is named
       here rather than left to be rediscovered.
    """
    return host is not None and not _from_minds_gateway(host)


class _DenyDetail(NamedTuple):
    """The gateway's deny detail, read off one response in a failure's cause chain."""

    detail: str
    # Status and host of the same response that carries the detail, never a
    # mix of chain entries, as in `_http_error_context`.
    status: int | None
    host: str | None
    # True for the X-MindsHub-Deny-Detail header, False for the body's
    # `error.deny_detail`. The two carriers are trusted differently.
    from_header: bool


def _body_deny_detail(*, body: object) -> str | None:
    """``deny_detail`` from a gateway error body, in either SDK's dialect.

    The OpenAI SDK peels the ``error`` envelope, so the field sits at top
    level; the Anthropic SDK keeps the envelope, so it sits under ``error``.
    """
    if not isinstance(body, dict):
        return None
    envelope = body.get("error") if isinstance(body.get("error"), dict) else {}
    value = body.get("deny_detail") or envelope.get("deny_detail")
    if not isinstance(value, str) or not value.strip():
        return None
    return value.strip().lower()


def _deny_detail(*, exc: BaseException) -> _DenyDetail | None:
    """The first deny detail anywhere in the cause chain, header before body.

    Walks the chain the same way `_http_error_context` does, because anton
    wraps the SDK error that carries the response (``raise ... from exc``).
    """
    for cur in _cause_chain(exc=exc):
        resp = getattr(cur, "response", None)
        code = getattr(cur, "status_code", None)
        if not isinstance(code, int):
            code = getattr(resp, "status_code", None)
        status = code if isinstance(code, int) else None
        headers = getattr(resp, "headers", None)
        if headers is None:
            headers = getattr(cur, "headers", None)
        header_value = None
        if headers is not None:
            try:
                header_value = headers.get("x-mindshub-deny-detail") or headers.get(
                    "X-MindsHub-Deny-Detail"
                )
            except Exception:
                header_value = None
        if header_value:
            return _DenyDetail(
                detail=str(header_value).strip().lower(),
                status=status,
                host=_response_url_host(resp),
                from_header=True,
            )
        body_value = _body_deny_detail(body=getattr(cur, "body", None))
        if body_value is not None:
            return _DenyDetail(
                detail=body_value,
                status=status,
                host=_response_url_host(resp),
                from_header=False,
            )
    return None


def _is_model_restricted(*, exc: BaseException, detail: str = _DENY_DETAIL_MODEL_RESTRICTED) -> bool:
    """Whether the MindsHub gateway refused this turn over an admin model rule.

    Needs a 403 carrying the ``model_restricted`` deny detail, trusted by the
    same origin rules as the reason: the header unless the response provably
    came from someone else (``_origin_is_known_third_party``), the body only
    from the configured gateway host (``_from_minds_gateway``). A BYOK
    endpoint controls its whole response, so without these rules it could put
    the admin copy in front of a user whose organization restricted nothing.
    """
    found = _deny_detail(exc=exc)
    if found is None or found.status != 403:
        return False
    if found.detail != detail:
        return False
    if found.from_header:
        return not _origin_is_known_third_party(found.host)
    return _from_minds_gateway(found.host)


def _map_gateway_reason(reason: str) -> tuple[str, str] | None:
    """Map an ``X-MindsHub-Reason`` header value to ``(code, user_message)``.

    An empty wallet is "out of credits". A spent or absent free allowance is
    NOT, because that user has never paid, so it has its own code and copy.
    A spent subscription window and a model outside the plan's tier are not
    either: waiting or upgrading lifts them as well as credits do.
    The free-Air spend fuse is neither: free serving is paused for
    every org whose wallet cannot pay, not just this one, so it has its own code
    and copy too. A spent budget is not out of credits either: an admin
    raises it. A policy outage is transient. An unknown model can't be fixed
    with credits.

    A velocity ``rate_limited`` is NOT out of credits and must never share that
    card: the ceiling is per-minute tokens, so buying credits cannot lift it and
    the remedy is to wait. The gateway's explicit reason distinguishes it from
    other 429s; the status alone cannot.
    """
    if reason == _REASON_RATE_LIMITED:
        return RATE_LIMITED_CODE, RATE_LIMITED_USER_MESSAGE
    if reason == _REASON_ALLOWANCE_EXHAUSTED:
        return ALLOWANCE_EXHAUSTED_CODE, ALLOWANCE_EXHAUSTED_USER_MESSAGE
    if reason == _REASON_WINDOW_ALLOWANCE_EXHAUSTED:
        return WINDOW_ALLOWANCE_EXHAUSTED_CODE, WINDOW_ALLOWANCE_EXHAUSTED_USER_MESSAGE
    if reason == _REASON_MODEL_NOT_IN_TIER:
        return MODEL_NOT_IN_TIER_CODE, MODEL_NOT_IN_TIER_USER_MESSAGE
    if reason == _REASON_FREE_AIR_FUSE:
        return FREE_SERVING_PAUSED_CODE, FREE_SERVING_PAUSED_USER_MESSAGE
    if reason == _REASON_BUDGET_EXCEEDED:
        return BUDGET_EXCEEDED_CODE, BUDGET_EXCEEDED_USER_MESSAGE
    if reason == _REASON_WALLET_EMPTY:
        return TOKEN_LIMIT_CODE, TOKEN_LIMIT_USER_MESSAGE
    if reason == _REASON_POLICY_UNAVAILABLE:
        return POLICY_UNAVAILABLE_CODE, POLICY_UNAVAILABLE_USER_MESSAGE
    if reason == _REASON_UNKNOWN_MODEL:
        return MODEL_NOT_FOUND_CODE, MODEL_NOT_FOUND_USER_MESSAGE
    return None


class GatewayDenial(NamedTuple):
    """A denial the MindsHub gateway named for one request, in its own words."""

    # One of PROBE_DENIAL_REASONS: the X-MindsHub-Reason value, or the body
    # `code` that carries the same value.
    reason: str
    # The gate's X-MindsHub-Reset-At instant, as the opaque ISO string it sent.
    # The gate sets it on the allowance, plan-window and free-Air fuse denials only.
    reset_at: str | None


# The gateway reasons `gateway_denial` reports. The credential and model
# reasons (invalid_credentials, permission_denied, unknown_model) stay out:
# the Settings probe reads a 401 or 403 as a rejected key by its status, and it
# always sends a model the gateway serves. model_not_in_tier is a 403 too, but
# it names a billing decision rather than a rejected key, so it is reported.
PROBE_DENIAL_REASONS: frozenset[str] = frozenset(
    {
        _REASON_WALLET_EMPTY,
        _REASON_ALLOWANCE_EXHAUSTED,
        _REASON_WINDOW_ALLOWANCE_EXHAUSTED,
        _REASON_MODEL_NOT_IN_TIER,
        _REASON_FREE_AIR_FUSE,
        _REASON_BUDGET_EXCEEDED,
        _REASON_RATE_LIMITED,
        _REASON_POLICY_UNAVAILABLE,
    }
)


def gateway_denial(*, exc: BaseException) -> GatewayDenial | None:
    """The billing or policy denial the gateway named for ``exc``, or None.

    The Settings health probe's classifier. It reads the same two carriers as
    `friendly_turn_error`, with the same trust rules: the X-MindsHub-Reason
    header unless the response provably came from someone else, then the body
    `code` only from the configured gateway host. Never raises; every helper
    it calls is guarded.
    """
    _status, reason, host = _http_error_context(exc)
    if reason in PROBE_DENIAL_REASONS and not _origin_is_known_third_party(host):
        return GatewayDenial(reason=reason, reset_at=gate_reset_at(exc))
    body_denial = _gateway_body_denial(exc=exc)
    if (
        body_denial is not None
        and body_denial.code in PROBE_DENIAL_REASONS
        and _from_minds_gateway(body_denial.host)
    ):
        return GatewayDenial(reason=body_denial.code, reset_at=gate_reset_at(exc))
    return None


def friendly_turn_error(
    exc: Exception, model_info: tuple[str, str] | None | object = _UNSET
) -> tuple[str, str] | None:
    """Map a known, cryptic turn failure to ``(code, user_message)``.

    A spent budget's copy names whose budget it is when the gateway said so.
    """
    friendly = _classify_turn_error(exc, model_info)
    if friendly is not None and friendly[0] == BUDGET_EXCEEDED_CODE:
        return BUDGET_EXCEEDED_CODE, budget_exceeded_message(
            gate_budget_scope(exc), gate_budget_period(exc), gate_budget_model(exc)
        )
    if friendly is not None and friendly[0] in BALANCE_USE_CODES and gate_balance_use(exc) == BALANCE_USE_OFF:
        # Balance use beyond the plan is off: point at that setting, not at credits.
        return friendly[0], balance_off_message(friendly[0], gate_window(exc), gate_reset_at(exc))
    return friendly


def _classify_turn_error(
    exc: Exception, model_info: tuple[str, str] | None | object = _UNSET
) -> tuple[str, str] | None:
    """``friendly_turn_error`` before the budget copy names its scope.

    Returns ``None`` when the exception isn't one we have curated copy
    for — the caller then falls back to the generic redacted message.

    ``model_info`` lets a caller that already resolved ``model_unavailable_info``
    (the streaming handler needs the rejected model for the card) pass it in so
    it isn't computed twice; omit it and it's resolved on demand.
    """
    # The database had no connection, or the file store no slot, to give
    # within POOL_TIMEOUT. Matched first: it is not a provider failure, so
    # nothing below applies to it.
    if isinstance(exc, (PoolTimeoutError, FilesystemBusy)):
        return SERVER_BUSY_CODE, server_busy_message(busy_retry_seconds())

    # Not a provider failure either: a sealed connection that won't open. Its
    # message names the connection and the cause, never a value, so it reaches
    # the person in the generic frame, which shows the message as it is.
    from cowork.services.connectors.sealed_vault import SealedRecordError

    if isinstance(exc, SealedRecordError):
        return GENERIC_TURN_ERROR_CODE, f"{exc} Ask your operator: Cowork's log names it too."

    # A desktop project's .anton, or an entry in it, the server won't use. The
    # message names the folder or entry relative to the project and what to
    # do, never a full path or a value.
    from cowork.common.private_project import PrivateFolderRefused

    if isinstance(exc, PrivateFolderRefused):
        return GENERIC_TURN_ERROR_CODE, str(exc)

    # anton's model-call deadline. Its message is curated copy that names the
    # deadline, so it passes through. Checked before every rung that walks the
    # cause chain: anton raises it `from None` inside the deadline's handler,
    # but `__context__` still holds whatever the call was doing when the
    # deadline fired, such as an SDK retry sleeping after a gateway 429. Read
    # through the chain, that response would relabel the deadline.
    if is_model_timeout_error(exc):
        return MODEL_TIMEOUT_CODE, str(exc) or MODEL_TIMEOUT_USER_MESSAGE

    status, reason, host = _http_error_context(exc)

    # The gateway's explicit reason header wins — it names the billing decision
    # exactly, so we never have to guess from a status code or message text.
    #
    # Origin-checked (ENG-1686). This used to read "unconditional on origin:
    # only the gateway sets X-MindsHub-Reason", which is an assumption about
    # well-behaved upstreams rather than something enforced: on a BYOK
    # OPENAI_COMPATIBLE provider the response is entirely third-party
    # controlled, so any endpoint could set the header and choose which billing
    # card the user sees — including the out-of-credits CTA for a wallet that
    # is fine. The body-`code` twin below is gated for exactly this reason and
    # the argument is carrier-agnostic.
    #
    # Skipped rather than returned-None on purpose: a spoofed header should
    # lose its authority, not suppress the rest of the ladder.
    if reason is not None and not _origin_is_known_third_party(host):
        mapped = _map_gateway_reason(reason)
        if mapped is not None:
            # ...except for unknown_model, where anton's typed error is strictly
            # better than the header: `classify_404` already resolved this to a
            # ModelUnavailableError whose copy NAMES the rejected model ("The
            # model 'deepseek-v4-flash' isn't available: …"), while the header
            # only says *that* a model was rejected. Returning the header copy
            # here threw the model id away and left the user with nothing to act
            # on. Billing types use the same curated copy as the header.
            if mapped[0] == MODEL_NOT_FOUND_CODE:
                if model_info is _UNSET:
                    model_info = model_unavailable_info(exc)
                if model_info is not None:
                    return MODEL_NOT_FOUND_CODE, str(exc) or mapped[1]
            return mapped

    # Same decision from the body's `code` when the header didn't survive the
    # trip (ENG-1363's Anthropic lane strips it). The gateway sets both fields
    # to the same value, so this is the identical decision from a second
    # carrier, not a heuristic. It must stay above the legacy token-limit
    # detector so a recognized reason keeps its specific classification.
    body_denial = _gateway_body_denial(exc=exc)
    # NOTE: strict here (provably-gateway), unlike the header above. The header
    # needs the looser three-valued check because an existing test requires an
    # unknown origin to still map; the body carrier has no such constraint, so
    # it stays as tight as it can be. Don't "unify" these without re-reading
    # test_reason_header_maps_even_without_request_url.
    #
    # The host is the one on the response that carried the body, not `host`
    # above: anton's typed billing stops carry the status but no response, so
    # `host` is None for them and this rung would never see the gateway.
    if body_denial is not None and _from_minds_gateway(body_denial.host):
        mapped = _map_gateway_reason(body_denial.code)
        if mapped is not None:
            return mapped

    # An admin model rule. Its reason is `permission_denied`, which neither rung
    # above maps, so the deny detail decides it, under the same origin rules.
    # anton's typed error names the model while the fallback copy cannot, so
    # its message wins when present, as for unknown_model above.
    if _is_model_restricted(exc=exc):
        if model_info is _UNSET:
            model_info = model_unavailable_info(exc)
        if model_info is not None and model_info[0] == MODEL_RESTRICTED_CODE and str(exc):
            return MODEL_RESTRICTED_CODE, str(exc)
        return MODEL_RESTRICTED_CODE, MODEL_RESTRICTED_USER_MESSAGE

    # Zero data retention rules the model out: same origin rules, same card.
    if _is_model_restricted(exc=exc, detail=_DENY_DETAIL_ZDR_RESTRICTED):
        if model_info is _UNSET:
            model_info = model_unavailable_info(exc)
        if model_info is not None and model_info[0] == ZDR_RESTRICTED_CODE and str(exc):
            return ZDR_RESTRICTED_CODE, str(exc)
        return ZDR_RESTRICTED_CODE, ZDR_RESTRICTED_USER_MESSAGE

    # The key's owner may now only view its workspace: same origin rules, its own copy.
    if _is_model_restricted(exc=exc, detail=_DENY_DETAIL_WORKSPACE_READ_ONLY):
        # On a desktop the held key stays bound to that workspace for up to an hour; replace it now.
        from cowork.services.inference_key import remint_after_view_only

        remint_after_view_only()
        return GENERIC_TURN_ERROR_CODE, WORKSPACE_READ_ONLY_USER_MESSAGE

    # Anton exhausted its rate-limit wait budget and re-raised with the code;
    # keep that verdict.
    # Read the code attribute DIRECTLY rather than via provider_overloaded_info:
    # that helper's version-skew duck-type only accepts
    # ``code == provider_overloaded``, so under the exact skew its own docstring
    # exists for (anton's type not importable), an exhausted rate-limit wait
    # would otherwise lose its specific verdict.
    # `not hasattr(exc, "response")` is load-bearing, not defensive noise.
    # `openai.APIStatusError` populates `.code` FROM THE RESPONSE BODY, and on a
    # BYOK OPENAI_COMPATIBLE provider that body is third-party-controlled — so
    # without this an endpoint could both select this verdict and, because
    # `str(exc)` embeds its body, have its own text rendered as our user-facing
    # copy (a clickable "click https://evil.example to fix" was executed against
    # the unguarded version). anton's ProviderOverloadedError carries no
    # `.response`; every SDK error does. That keeps the version-skew case this
    # hoist exists for — the duck-type still works when anton's type isn't
    # importable — while excluding every SDK exception.
    #
    # Host-gating instead would ALSO disable the skew case, because anton's
    # re-raise carries no URL and `_from_minds_gateway(None)` is False.
    if getattr(exc, "code", None) == RATE_LIMITED_CODE and not hasattr(exc, "response"):
        return RATE_LIMITED_CODE, str(exc) or RATE_LIMITED_USER_MESSAGE

    # Anton's mindshub_billing_stop builds these types only for a response that
    # is not provably from a third party, so the type is the verdict.
    # Self-hosted sets minds_url to a nonresolving host while model calls go to
    # MindsHub, so this module's _origin_is_known_third_party and
    # _from_minds_gateway treat the real gateway as foreign and skip its header
    # and body code. Checked before is_token_limit_error, which matches every
    # TokenLimitExceeded. Only the imported types count: a reason attribute or a
    # class with the same name does not. The wallet line returns what
    # is_token_limit_error would; it mirrors _REMOTE_TYPE_MAPPINGS and holds if
    # anton ever reparents the type.
    if isinstance(exc, WalletEmptyError):
        return _map_gateway_reason(_REASON_WALLET_EMPTY)
    if isinstance(exc, AllowanceExhaustedError):
        return _map_gateway_reason(_REASON_ALLOWANCE_EXHAUSTED)
    if isinstance(exc, FreeServingPausedError):
        return _map_gateway_reason(_REASON_FREE_AIR_FUSE)
    if isinstance(exc, BudgetExceededError):
        return _map_gateway_reason(_REASON_BUDGET_EXCEEDED)

    # Precedence per ENG-673: token_limit / the billing-status fallback /
    # provider_auth / the ENG-598 model gate all WIN over provider_overloaded
    # (ranked below, after auth). These exception types are disjoint in practice
    # (a ProviderOverloadedError is never a 401 / quota / model-403), so the
    # order is behavior-preserving — made explicit so the stated contract and the
    # code can't silently drift apart (Sam's review).
    #
    # Out-of-credits first: a credit/quota failure must not be misread as auth
    # or a model gate. Covers anton's typed TokenLimitExceeded and the stable
    # message heuristics.
    if is_token_limit_error(exc):
        return TOKEN_LIMIT_CODE, TOKEN_LIMIT_USER_MESSAGE

    # Bare-status fallback for a gateway that omits the reason header (older
    # versions). Gated on the failing request having gone to the configured
    # MindsHub gateway: a BYOK provider's own 402/503 is not a billing decision,
    # so it falls through, usually to the generic redacted message. A gateway
    # 429 alone does not identify which limit fired and must stay unclassified.
    # 402 means out-of-credits; 503 is a transient policy outage.
    if status in (402, 503) and _from_minds_gateway(host):
        if status == 503:
            return POLICY_UNAVAILABLE_CODE, POLICY_UNAVAILABLE_USER_MESSAGE
        return TOKEN_LIMIT_CODE, TOKEN_LIMIT_USER_MESSAGE
    if model_info is _UNSET:
        model_info = model_unavailable_info(exc)
    if model_info is not None:
        # Legacy pre-wallet gateway/anton denial — its ModelUnavailableError
        # message is already curated user copy, so pass it through verbatim.
        return model_info[0], str(exc) or MODEL_UNAVAILABLE_FALLBACK_MESSAGE
    if is_auth_error(exc):
        return AUTH_ERROR_CODE, AUTH_ERROR_USER_MESSAGE
    # A transient-incident timeout (ENG-673) — anton's message is already curated
    # ("<provider> is experiencing an incident…"); pass it through. Ranked after
    # auth/quota/model-gate per the precedence note above.
    overloaded = provider_overloaded_info(exc)
    if overloaded is not None:
        return overloaded[0], str(exc) or PROVIDER_OVERLOADED_FALLBACK_MESSAGE
    # Checked before is_image_format_error: a content-SHAPE mismatch (this
    # detector) and a genuinely corrupt/unsupported image FILE (that one)
    # are different failures with different correct copy — this one has
    # already been auto-repaired server-side, that one needs the user to
    # re-upload. The two detectors' phrasings don't overlap.
    # Checked before is_content_validation_error: anton's too-large type is a
    # SUBCLASS of the content-validation one, so the broader detector matches
    # it too and would answer with the "already fixed, keep going" copy for a
    # failure the user still has to act on (ENG-2689).
    if is_content_too_large_error(exc):
        return CONTENT_TOO_LARGE_CODE, str(exc) or CONTENT_TOO_LARGE_USER_MESSAGE
    if is_content_validation_error(exc):
        return CONTENT_RECOVERY_CODE, CONTENT_RECOVERY_USER_MESSAGE
    if is_image_format_error(exc):
        return IMAGE_FORMAT_CODE, IMAGE_FORMAT_USER_MESSAGE
    return None


class _RemoteTypeMapping(NamedTuple):
    """What ``remote_turn_error`` returns for one scrubbed exception type name."""

    code: str
    message: str
    # True when anton's own message is curated copy that beats `message`, which
    # is then only the fallback for an empty one. False discards the pod's text.
    passes_message_through: bool = False


# The exception type names `remote_turn_error` recognises, keyed by the name
# anton's `_scrub` puts before the colon. The name is the only discriminator
# that survives the remote hop, so the table maps names, never imported types:
# this repo's pinned anton can be older than the worker image's, and an import
# of a class it lacks would fail on the error path.
_REMOTE_TYPE_MAPPINGS: dict[str, _RemoteTypeMapping] = {
    # Not a model or provider failure: nothing ran. The producer synthesises
    # this when the reply stream stays silent past its idle bound, so the
    # remedy is to look at the worker, not at the turn's content.
    WORKER_UNRESPONSIVE_TYPE_NAME: _RemoteTypeMapping(
        WORKER_UNRESPONSIVE_CODE, WORKER_UNRESPONSIVE_MESSAGE
    ),
    # The MindsHub billing stops, each named by its own anton type so the
    # hosted card matches the desktop one. The reset instant does not ride the
    # error string: the worker sends it as `reset_at` beside `error`, and
    # `turnqueue/producer.py` keeps it for the RESET_AT_CODES only.
    "WalletEmptyError": _RemoteTypeMapping(TOKEN_LIMIT_CODE, TOKEN_LIMIT_USER_MESSAGE),
    "AllowanceExhaustedError": _RemoteTypeMapping(
        ALLOWANCE_EXHAUSTED_CODE, ALLOWANCE_EXHAUSTED_USER_MESSAGE
    ),
    # ENG-4186's two plan stops, under the names anton's billing stops follow.
    # Inert until the worker image's anton raises them: a worker that predates
    # them reports the stop under whatever type it falls back to, and the card
    # is the one that type maps to. The worker sends `window` and
    # `required_tier` beside `error`, as it does `reset_at`, and the producer
    # keeps each for its own code only.
    "WindowAllowanceExhaustedError": _RemoteTypeMapping(
        WINDOW_ALLOWANCE_EXHAUSTED_CODE, WINDOW_ALLOWANCE_EXHAUSTED_USER_MESSAGE
    ),
    "ModelNotInTierError": _RemoteTypeMapping(
        MODEL_NOT_IN_TIER_CODE, MODEL_NOT_IN_TIER_USER_MESSAGE
    ),
    "FreeServingPausedError": _RemoteTypeMapping(
        FREE_SERVING_PAUSED_CODE, FREE_SERVING_PAUSED_USER_MESSAGE
    ),
    "BudgetExceededError": _RemoteTypeMapping(
        BUDGET_EXCEEDED_CODE, BUDGET_EXCEEDED_USER_MESSAGE
    ),
    # Older worker images raise the parent type for every billing stop, and so
    # does any plain raise of it. Both keep the out-of-credits card.
    "TokenLimitExceeded": _RemoteTypeMapping(TOKEN_LIMIT_CODE, TOKEN_LIMIT_USER_MESSAGE),
    "ProviderOverloadedError": _RemoteTypeMapping(
        PROVIDER_OVERLOADED_CODE, PROVIDER_OVERLOADED_FALLBACK_MESSAGE,
        passes_message_through=True,
    ),
    # anton's model-call deadline. Its message is curated copy that names the
    # deadline, so it passes through like the overload copy above.
    "ModelCallTimeoutError": _RemoteTypeMapping(
        MODEL_TIMEOUT_CODE, MODEL_TIMEOUT_USER_MESSAGE,
        passes_message_through=True,
    ),
    # _scrub sends "Type: message" — the structured `code` doesn't survive,
    # so 403-gate and 404-not-found are indistinguishable here. Default to
    # the CONSERVATIVE one: model_not_found steers to Settings and promises
    # nothing, while model_access_denied renders a "Top up balance" button
    # that is simply wrong for a model that doesn't exist — and since the
    # current gateway no longer emits the 403 codes at all, not-found is
    # also the likelier case.
    #
    # The message is returned for the SSE `error` field and the DB sidecar,
    # not for the card: both model cards render their own literal copy and
    # never read `m.content` (ChatView.jsx). So the choice of code decides
    # everything the user sees, which is why it errs conservative.
    #
    # Known gap, not fixed here: this path also can't supply `model` —
    # producer.py emits response_failed_sse without it, so a remote/hosted
    # turn still shows the UNNAMED copy. Naming it needs anton to carry the
    # code+model through _scrub's wire format (tracked separately).
    "ModelUnavailableError": _RemoteTypeMapping(
        MODEL_NOT_FOUND_CODE, MODEL_UNAVAILABLE_FALLBACK_MESSAGE,
        passes_message_through=True,
    ),
    # An admin in the organization restricted the model. anton raises this
    # subclass of ModelUnavailableError only for the gateway's own 403, and its
    # message names the model, so it passes through like its parent's. The
    # name is matched exactly, so the parent's row above never catches it.
    "ModelRestrictedError": _RemoteTypeMapping(
        MODEL_RESTRICTED_CODE, MODEL_RESTRICTED_USER_MESSAGE,
        passes_message_through=True,
    ),
    # Zero data retention rules the model out; anton names the model in its message.
    "ZdrRestrictedError": _RemoteTypeMapping(
        ZDR_RESTRICTED_CODE, ZDR_RESTRICTED_USER_MESSAGE,
        passes_message_through=True,
    ),
    # The key's owner may only view its MindsHub workspace; anton's copy says what to do.
    "WorkspaceReadOnlyError": _RemoteTypeMapping(
        GENERIC_TURN_ERROR_CODE, WORKSPACE_READ_ONLY_USER_MESSAGE,
        passes_message_through=True,
    ),
    PROVIDER_AUTH_ERROR_TYPE_NAME: _RemoteTypeMapping(AUTH_ERROR_CODE, AUTH_ERROR_USER_MESSAGE),
    # Unlike its sibling below, the message is passed through: anton built
    # it around the provider's own "resize the image" sentence, which is
    # more actionable than any constant here. A remote payload
    # names the concrete subclass, never the parent.
    CONTENT_TOO_LARGE_TYPE_NAME: _RemoteTypeMapping(
        CONTENT_TOO_LARGE_CODE, CONTENT_TOO_LARGE_USER_MESSAGE,
        passes_message_through=True,
    ),
    # The repair itself (stripping the offending image blocks
    # from stored history) is triggered by the caller, keyed on this
    # same code — see producer.py. The curated message anton constructs
    # is already safe to show verbatim, but the code is what the client
    # keys its (different, "already fixed") copy on, so return the
    # stable curated constant rather than passing `message` through.
    "ContentValidationError": _RemoteTypeMapping(
        CONTENT_RECOVERY_CODE, CONTENT_RECOVERY_USER_MESSAGE
    ),
}


def remote_turn_error(
    error: str | None,
    budget_scope: str | None = None,
    budget_period: str | None = None,
    budget_model: str | None = None,
) -> tuple[str, str]:
    """Map a remote pod's ``turn_failed`` error STRING to ``(code, message)``.

    The in-process path classifies exceptions (`friendly_turn_error`); remote
    turns arrive as scrubbed strings shaped ``"ExceptionType: message"`` (see
    anton.cloud_turn._scrub), so this keys on the type-name prefix through
    ``_REMOTE_TYPE_MAPPINGS``. Curated anton copy (overloaded / model-gate /
    too-large) passes through; everything unmapped gets the generic redacted
    message — never the raw provider text.
    """
    text = (error or "").strip()
    # Our own curated sentences, matched whole. Same generic code as any other
    # unmapped failure (no card exists for either), but the sentence survives
    # instead of being discarded for the fully generic message.
    if text in SELF_AUTHORED_TURN_FAILURES:
        return GENERIC_TURN_ERROR_CODE, text.partition(":")[2].strip()
    # Matched ahead of the type-name parse below: none of these carry a
    # "TypeName:" prefix, so that parse would never recognize them. Prefix
    # matched (not exact), each can carry an optional "; stderr tail: ..."
    # suffix that must never reach the user — so a fixed message is
    # returned rather than any part of the wire text.
    if text.startswith(POD_STREAM_ENDED_PREFIX):
        return GENERIC_TURN_ERROR_CODE, POD_STREAM_ENDED_USER_MESSAGE
    if text.startswith((TURN_ABORTED_TIMEOUT_PREFIX, TURN_ABORTED_WALL_CLOCK_PREFIX)):
        return GENERIC_TURN_ERROR_CODE, TURN_ABORTED_TIMEOUT_USER_MESSAGE
    if text.startswith(TURN_ABORTED_STALL_PREFIX):
        return GENERIC_TURN_ERROR_CODE, TURN_ABORTED_STALL_USER_MESSAGE
    if text.startswith(MISSING_ORGANIZATION_PREFIXES) and text.endswith(
        MISSING_ORGANIZATION_SUFFIX
    ):
        return GENERIC_TURN_ERROR_CODE, MISSING_ORGANIZATION_USER_MESSAGE
    if text.startswith(LIVE_POD_PREFIX) and any(
        marker in text for marker in LIVE_POD_NEVER_RAN_MARKERS
    ):
        return GENERIC_TURN_ERROR_CODE, LIVE_POD_NEVER_RAN_USER_MESSAGE
    if text.startswith(POD_IDENTITY_MISMATCH_PREFIX) and POD_IDENTITY_MISMATCH_MARKER in text:
        return GENERIC_TURN_ERROR_CODE, POD_IDENTITY_MISMATCH_USER_MESSAGE
    type_name, _, message = text.partition(":")
    message = message.strip()
    mapping = _REMOTE_TYPE_MAPPINGS.get(type_name)
    if mapping is not None:
        if mapping.code == BUDGET_EXCEEDED_CODE:
            return mapping.code, budget_exceeded_message(budget_scope, budget_period, budget_model)
        if mapping.passes_message_through and message:
            return mapping.code, message
        return mapping.code, mapping.message
    # anton's pre-typed 401 copy from older worker images. Keyed on the message
    # as well as the name, so it cannot live in the name-only table above.
    if type_name == "ConnectionError" and message.lower().startswith(
        LEGACY_AUTH_ERROR_MESSAGE_PREFIX
    ):
        return AUTH_ERROR_CODE, AUTH_ERROR_USER_MESSAGE
    return GENERIC_TURN_ERROR_CODE, GENERIC_TURN_ERROR_MESSAGE


def remote_error_label(*, error: str | None) -> str:
    """A fixed label for a pod's failure string, for a log line.

    Takes remote_turn_error's branches in its order, plus the two cancel
    strings, and names the one the string takes. The string can quote the
    provider, so no part of it is returned: each label is a constant here or
    a type name the mapping table holds, and ``unmapped`` covers everything
    else.
    """
    text = (error or "").strip()
    if text in SELF_AUTHORED_TURN_FAILURES:
        return text.partition(":")[0]
    if text.startswith(POD_STREAM_ENDED_PREFIX):
        return "pod_stream_ended"
    if text.startswith((TURN_ABORTED_TIMEOUT_PREFIX, TURN_ABORTED_WALL_CLOCK_PREFIX)):
        return "turn_aborted_timeout"
    if text.startswith(TURN_ABORTED_STALL_PREFIX):
        return "turn_aborted_stall"
    if text.startswith(MISSING_ORGANIZATION_PREFIXES) and text.endswith(MISSING_ORGANIZATION_SUFFIX):
        return "missing_organization"
    if text.startswith(LIVE_POD_PREFIX) and any(marker in text for marker in LIVE_POD_NEVER_RAN_MARKERS):
        return "live_pod_never_ran"
    if text.startswith(POD_IDENTITY_MISMATCH_PREFIX) and POD_IDENTITY_MISMATCH_MARKER in text:
        return "pod_identity_mismatch"
    if text in (REMOTE_CANCEL_LITERAL, REMOTE_CANCEL_VIA_FAIL_JOB):
        return "cancelled"
    type_name, _, message = text.partition(":")
    if type_name in _REMOTE_TYPE_MAPPINGS:
        return type_name
    if type_name == "ConnectionError" and message.strip().lower().startswith(LEGACY_AUTH_ERROR_MESSAGE_PREFIX):
        return "ConnectionError"
    return "unmapped"


def clean_budget_scope(value: object) -> str | None:
    """``value`` when it is a well-formed scope name, else None. Unknown names pass, for newer scopes."""
    if isinstance(value, str) and _BUDGET_SCOPE_PATTERN.fullmatch(value):
        return value
    return None


def clean_budget_period(value: object) -> str | None:
    """``value`` when it is a period the copy can name (``day``, ``month``, ``year``), else None."""
    return value if isinstance(value, str) and value in _BUDGET_PERIOD_ADJECTIVES else None


def clean_budget_model(value: object) -> str | None:
    """``value`` when it is a header-safe catalog alias, else None."""
    return value if isinstance(value, str) and _BUDGET_MODEL_PATTERN.fullmatch(value) else None


def budget_model_label(model: str) -> str:
    """The catalog label for a budget's model alias, or the alias when the catalog has none."""
    from cowork.services.providers import budget_model_label as _label

    return _label(model)


def budget_exceeded_message(scope: str | None, period: str | None = None, model: str | None = None) -> str:
    """The budget_exceeded copy naming whose budget is spent, its period and its model, when known."""
    adjective = _BUDGET_PERIOD_ADJECTIVES.get(period or "")
    budget = f"{adjective} spending budget" if adjective else "spending budget"
    if model:
        # A per-model budget stops that model only.
        budget = f"{budget} for {budget_model_label(model)}"
    owner = _BUDGET_SCOPE_OWNERS.get(scope or "")
    others = " Other models still work." if model else ""
    if owner is None:
        return f"A {budget} is used up.{others} An administrator can raise it in Budgets."
    # Only org budgets are certainly the org owners'; others may be managed below the org.
    who = "An owner or admin" if scope == "org" else "An administrator"
    return f"{owner} {budget} is used up.{others} {who} can raise it in Budgets."


def _gate_budget_field(exc: BaseException, name: str, clean) -> str | None:
    """A ``budget_<name>`` field from anywhere in the cause chain: anton's attribute, the
    ``X-MindsHub-Budget-<Name>`` header, then the body. Only read once the denial is the gateway's."""
    attr, header = f"budget_{name}", f"x-mindshub-budget-{name}"
    for cur in _cause_chain(exc=exc):
        value = clean(getattr(cur, attr, None))
        if value is not None:
            return value
        resp = getattr(cur, "response", None)
        headers = getattr(resp, "headers", None) or getattr(cur, "headers", None)
        if headers is not None:
            try:
                raw = headers.get(header)
                if raw is None and hasattr(headers, "items"):
                    # A plain dict is case-sensitive; match the header name in any casing.
                    raw = next((v for k, v in headers.items() if str(k).lower() == header.lower()), None)
            except Exception:
                raw = None
            value = clean(raw)
            if value is not None:
                return value
        body = getattr(cur, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], dict):
            body = body[0]
        if isinstance(body, dict):
            env = body.get("error") if isinstance(body.get("error"), dict) else {}
            value = clean(body.get(attr) or env.get(attr))
            if value is not None:
                return value
    return None


def clean_plan_window(value: object) -> str | None:
    """``value`` when it names a plan window (``5h`` or ``7d``), else None."""
    return value if is_one_of(value, PLAN_WINDOWS) else None


def clean_required_tier(value: object) -> str | None:
    """``value`` when it names a tier a model can require (``plus`` or ``pro``), else None."""
    return value if is_one_of(value, PAID_PLAN_TIERS) else None


def _gate_body_field(exc: BaseException, name: str, clean) -> str | None:
    """A denial field the gateway sends only in the body, from anywhere in the cause chain.

    ENG-4186's ``window`` and ``required_tier`` are top-level body fields beside
    ``reset_at``, with no header. Read from anton's attribute of the same name,
    then the exception's ``body`` (top level, or inside the ``error`` envelope
    a proxy may keep), then the response's own JSON: the OpenAI SDK keeps only
    the ``error`` envelope as ``body``, which drops top-level fields, but the
    response it holds still has them. Only read once the denial is the
    gateway's, and every value passes ``clean`` first. Never raises.
    """
    for cur in _cause_chain(exc=exc):
        value = clean(getattr(cur, name, None))
        if value is not None:
            return value
        body = getattr(cur, "body", None)
        if isinstance(body, list) and body and isinstance(body[0], dict):
            body = body[0]
        if isinstance(body, dict):
            env = body.get("error") if isinstance(body.get("error"), dict) else {}
            value = clean(body.get(name)) or clean(env.get(name))
            if value is not None:
                return value
        resp = getattr(cur, "response", None)
        if resp is not None:
            try:
                payload = resp.json()
            except Exception:
                payload = None
            if isinstance(payload, dict):
                env = payload.get("error") if isinstance(payload.get("error"), dict) else {}
                value = clean(payload.get(name)) or clean(env.get(name))
                if value is not None:
                    return value
    return None


def gate_window(exc: BaseException) -> str | None:
    """Which plan window a window_allowance_exhausted denial names, from anywhere in the cause chain."""
    return _gate_body_field(exc, "window", clean_plan_window)


def gate_required_tier(exc: BaseException) -> str | None:
    """The tier a model_not_in_tier denial names, from anywhere in the cause chain."""
    return _gate_body_field(exc, "required_tier", clean_required_tier)


def clean_balance_use(value: object) -> str | None:
    """``"off"`` when ``value`` says balance use beyond the plan is off, else None."""
    return BALANCE_USE_OFF if value == BALANCE_USE_OFF else None


def gate_balance_use(exc: BaseException) -> str | None:
    """``"off"`` when a plan stop names balance use beyond the plan as off, from anywhere in the cause chain."""
    return _gate_body_field(exc, "balance_use", clean_balance_use)


def gate_budget_scope(exc: BaseException) -> str | None:
    """Whose budget a budget_exceeded denial names, from anywhere in the cause chain."""
    return _gate_budget_field(exc, "scope", clean_budget_scope)


def gate_budget_period(exc: BaseException) -> str | None:
    """The spent budget's period a budget_exceeded denial names, from anywhere in the cause chain."""
    return _gate_budget_field(exc, "period", clean_budget_period)


def gate_budget_model(exc: BaseException) -> str | None:
    """The model a per-model budget_exceeded denial names, from anywhere in the cause chain."""
    return _gate_budget_field(exc, "model", clean_budget_model)


def response_failed_payload(
    error: str,
    code: str,
    *,
    reconnectable: bool | None = None,
    provider_label: str | None = None,
    model: str | None = None,
    retry_after: float | None = None,
    retry_at: str | None = None,
    reset_at: str | None = None,
    budget_scope: str | None = None,
    budget_period: str | None = None,
    budget_model: str | None = None,
    window: str | None = None,
    required_tier: str | None = None,
    balance_use: str | None = None,
    request_id: str | None = None,
    assistant_message_id: str | None = None,
) -> dict:
    """Wire payload for a ``response.failed`` event (SSE + DB sidecar).

    ``reconnectable`` / ``provider_label`` are included only for the
    ``provider_auth`` case so the renderer can offer "Reconnect" (MindsHub) vs
    "Open Settings" (BYOK); ``model`` only for the model-403 case so the card
    can name the locked model ("Sonnet needs credits"); ``retry_after`` only for
    ``rate_limited`` so the card can time-gate its Retry; ``budget_scope``,
    ``budget_period`` and ``budget_model`` only for ``budget_exceeded``, naming whose budget is spent, its
    period and its model; ``window`` only for ``window_allowance_exhausted``
    (which plan window is spent) and ``required_tier`` only for
    ``model_not_in_tier`` — omitted otherwise to keep the shape unchanged for every other failure. ``balance_use``
    (``"off"``) only on those two codes when balance use beyond the plan is off. All additive: an older
    client ignores fields it doesn't read.

    ``request_id`` is the producing turn's own correlation id — present on
    every remote-backend and in-process failure regardless of code, including
    the fully generic ``anton_error`` bucket, so a user report of "An
    unexpected error occurred" can still be pinned to this turn's server-side
    logs. Every producer that builds this payload sets one. Boot recovery,
    which seals a turn a restart killed, has none to offer and omits it.

    ``assistant_message_id`` is the persisted assistant Message's
    id when the failed turn still produced one (e.g. partial text before an
    error) — lets the client anchor delete/rekey logic on it immediately,
    without waiting for a reload. Omitted, not null, when nothing was
    persisted.
    """
    payload = {"type": "response.failed", "code": code, "error": error}
    if reconnectable is not None:
        payload["reconnectable"] = reconnectable
    if provider_label is not None:
        payload["provider_label"] = provider_label
    if model is not None:
        payload["model"] = model
    if retry_after is not None:
        payload["retry_after"] = retry_after
    if retry_at is not None:
        payload["retry_at"] = retry_at
    if reset_at is not None:
        payload["reset_at"] = reset_at
    if budget_scope is not None:
        payload["budget_scope"] = budget_scope
    if budget_period is not None:
        payload["budget_period"] = budget_period
    if budget_model is not None:
        payload["budget_model"] = budget_model
    if window is not None:
        payload["window"] = window
    if required_tier is not None:
        payload["required_tier"] = required_tier
    if balance_use is not None:
        payload["balance_use"] = balance_use
    if request_id is not None:
        payload["request_id"] = request_id
    if assistant_message_id is not None:
        payload["assistant_message_id"] = assistant_message_id
    return payload


def response_failed_sse(
    error: str,
    code: str,
    *,
    reconnectable: bool | None = None,
    provider_label: str | None = None,
    model: str | None = None,
    retry_after: float | None = None,
    retry_at: str | None = None,
    reset_at: str | None = None,
    budget_scope: str | None = None,
    budget_period: str | None = None,
    budget_model: str | None = None,
    window: str | None = None,
    required_tier: str | None = None,
    balance_use: str | None = None,
    request_id: str | None = None,
    assistant_message_id: str | None = None,
) -> str:
    """Build a ``response.failed`` SSE frame (same wire shape the renderer's
    parser already handles, plus the optional auth/model/retry-after fields)."""
    payload = response_failed_payload(
        error,
        code,
        reconnectable=reconnectable,
        provider_label=provider_label,
        model=model,
        retry_after=retry_after,
        retry_at=retry_at,
        reset_at=reset_at,
        budget_scope=budget_scope,
        budget_period=budget_period,
        budget_model=budget_model,
        window=window,
        required_tier=required_tier,
        balance_use=balance_use,
        request_id=request_id,
        assistant_message_id=assistant_message_id,
    )
    return f"event: response.failed\ndata: {json.dumps(payload)}\n\n"
