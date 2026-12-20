"""A work item's mode sets its Claude Code agents' permission mode at each go (``first_start.claude_permission``)."""

import pytest

from cowork.factory.contract import claude_model_version, lacks_auto_mode, runs_auto_mode
from cowork.factory.first_start import FactoryStartPick

PICK = {"model": "claude-opus-5-5", "effort": "high", "ultracode": False}


@pytest.mark.parametrize("sent_ask_first", [False, True])
@pytest.mark.parametrize(("mode", "permission_mode", "ask_first"), [("manual", "default", True), ("auto", "auto", False)])
def test_a_claude_code_agent_of_a_work_item_starts_in_the_permission_mode_its_mode_sets(
    sent_ask_first, mode, permission_mode, ask_first,
):
    """Manual starts each Claude Code agent in ``default`` with Ask in the Inbox, and Auto in ``auto``, whatever the
    window sent as Ask in the Inbox."""
    go = FactoryStartPick(**PICK, ask_first=sent_ask_first).go_pick(flow_agent="build", mode=mode)
    assert (go.mode, go.permission_mode, go.ask_first) == (mode, permission_mode, ask_first)


@pytest.mark.parametrize("sent_ask_first", [False, True])
def test_the_coordinator_starts_as_manual_starts_an_agent(sent_ask_first):
    """The project's coordinator runs on no work item, so it starts in ``default`` with Ask in the Inbox, as Manual
    starts an agent, whatever the window sent."""
    go = FactoryStartPick(**PICK, ask_first=sent_ask_first).go_pick(flow_agent="coordinator", mode=None)
    assert (go.permission_mode, go.ask_first) == ("default", True)


@pytest.mark.parametrize("mode", ["manual", "auto"])
@pytest.mark.parametrize("sent_ask_first", [False, True])
def test_a_codex_tab_keeps_the_windows_ask_in_the_inbox_in_each_mode(mode, sent_ask_first):
    """A Codex tab takes no Claude Code flag in either mode, and its Ask in the Inbox stays as the window sent it."""
    pick = FactoryStartPick(harness="codex_tab", model=None, effort=None, ultracode=False, ask_first=sent_ask_first)
    go = pick.go_pick(flow_agent="build", mode=mode)
    assert (go.mode, go.permission_mode, go.ask_first) == (mode, None, sent_ask_first)


@pytest.mark.parametrize(("model", "permission_mode", "ask_first"), [
    ("claude-opus-5-5", "auto", False),
    ("claude-sonnet-5-5[1m]", "auto", False),
    ("claude-opus-4-6", "auto", False),
    # No model, or an alias, gets Claude Code's current model, which runs auto mode.
    (None, "auto", False),
    ("sonnet", "auto", False),
    # Claude Code runs no auto mode on a version older than its family's minimum, so Auto starts it as Manual does.
    ("claude-haiku-4-5", "default", True),
    ("claude-opus-4-5", "default", True),
])
def test_auto_starts_a_model_with_no_auto_mode_as_manual_does(model, permission_mode, ask_first):
    go = FactoryStartPick(model=model, effort=None, ultracode=False).go_pick(flow_agent="build", mode="auto")
    assert (go.mode, go.permission_mode, go.ask_first) == ("auto", permission_mode, ask_first)


#: Each model id and whether Claude Code runs auto mode on it, as its permission modes page lists the models: Opus
#: 4.6 or later, Sonnet 4.6 or later, Haiku 5.5 or later, and any Fable. A version reads as (major, minor), with
#: minor 0 when the id names none, and a dated id's 8-digit date is no minor version. No model, an alias and an id
#: the sidecar can't read count as running it. Cowork's src/shared/factory-contract.test.ts runs the same ids
#: through the paired sidecar's ``lacks_auto_mode`` and the window's ``claudeLacksAutoMode``.
AUTO_MODE_MODELS: list[tuple[str | None, bool]] = [
    (None, True),
    ("", True),
    ("sonnet", True),
    ("opus", True),
    ("haiku", True),
    ("fable", True),
    ("best", True),
    ("default", True),
    ("claude-opus-4-1", False),
    ("claude-opus-4-1-20250805", False),
    ("claude-opus-4-5", False),
    ("claude-opus-4-6", True),
    ("claude-opus-4-7[1m]", True),
    ("claude-opus-4-8", True),
    ("claude-opus-5-5", True),
    ("claude-opus-5-5[1m]", True),
    ("claude-opus-6", True),
    ("claude-sonnet-4-20250514", False),
    ("claude-sonnet-4.5", False),
    ("claude-sonnet-4-5-20250929", False),
    ("claude-sonnet-4-6", True),
    ("claude-sonnet-5-5", True),
    ("claude-haiku-4-5", False),
    ("claude-haiku-5", False),
    ("claude-haiku-5-5", True),
    ("claude-fable-5-2", True),
    ("claude-3-opus-20240229", False),
    ("claude-3-5-haiku-20241022", False),
    ("claude-3-7-sonnet-20250219", False),
    ("us.anthropic.claude-sonnet-4-6-v1:0", True),
    ("gpt-sol-6-1", True),
]
#: The ids above that name no Claude family and version the sidecar reads.
UNREAD_MODELS = {None, "", "sonnet", "opus", "haiku", "fable", "best", "default", "us.anthropic.claude-sonnet-4-6-v1:0",
                 "gpt-sol-6-1"}


@pytest.mark.parametrize(("model", "runs"), AUTO_MODE_MODELS, ids=[repr(model) for model, _ in AUTO_MODE_MODELS])
def test_auto_mode_runs_on_each_familys_minimum_version_or_later(model, runs):
    assert (claude_model_version(model=model) is None) is (model in UNREAD_MODELS)
    assert lacks_auto_mode(model=model) is not runs
    # The offer of auto mode on a Bash ask needs a full id the sidecar reads, so an alias or an unread id offers none.
    assert runs_auto_mode(model=model) is (runs and model not in UNREAD_MODELS)
