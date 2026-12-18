"""A work item's mode sets its Claude Code agents' permission mode at each go (``first_start.claude_permission``)."""

import pytest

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


@pytest.mark.parametrize(("sent_ask_first", "permission_mode"), [(False, None), (True, "default")])
def test_the_coordinator_keeps_the_windows_ask_in_the_inbox(sent_ask_first, permission_mode):
    """The project's coordinator runs on no work item, so the window's Ask in the Inbox sets its permission mode."""
    go = FactoryStartPick(**PICK, ask_first=sent_ask_first).go_pick(flow_agent="coordinator", mode=None)
    assert (go.permission_mode, go.ask_first) == (permission_mode, sent_ask_first)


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
    # No model, or an alias, gets Claude Code's current model, which runs auto mode.
    (None, "auto", False),
    ("sonnet", "auto", False),
    # Claude Code runs no auto mode on an older generation, so Auto starts it as Manual does.
    ("claude-haiku-4-5", "default", True),
])
def test_auto_starts_a_model_with_no_auto_mode_as_manual_does(model, permission_mode, ask_first):
    go = FactoryStartPick(model=model, effort=None, ultracode=False).go_pick(flow_agent="build", mode="auto")
    assert (go.mode, go.permission_mode, go.ask_first) == ("auto", permission_mode, ask_first)
