"""The choices a Claude Code permission card offers, against the prompts Claude Code 2.1.348 showed.

Each case is a PermissionRequest payload Claude Code sent, with its folders shortened, beside the rows its own prompt
showed for it in the terminal. The card offers each row for the session only.
"""

import pytest

from cowork.factory.ask_answers import PermissionAnswer
from cowork.factory.claude_permission_choices import DENY_NOTE, hook_decision, offered_choices
from cowork.factory.hook_inputs import PermissionRequest
from cowork.factory.permission_choices import PermissionChoice
from cowork.factory.worktree_edit_rules import auto_mode_edit_asks
from tests.factory.test_worktree_edit_rules import CARVE_OUT_VECTOR

CWD = "/work"
HOME = "/Users/me"


def _request(tool: str, fields: dict, suggestions: list | None, *, mode: str = "default",
             model: str | None = "claude-opus-5-5") -> PermissionRequest:
    return PermissionRequest(
        session_id="conversation", cwd=CWD, hook_event_name="PermissionRequest", tool_name=tool, tool_input=fields,
        permission_suggestions=suggestions, permission_mode=mode, model=model,
    )


def _rules(*rules: dict, destination: str = "localSettings") -> dict:
    return {"type": "addRules", "rules": list(rules), "behavior": "allow", "destination": destination}


def _choices(request: PermissionRequest) -> list[PermissionChoice]:
    return [item.choice for item in offered_choices(request, auto_mode_asks=(), home=HOME)]


def _updates(request: PermissionRequest) -> list[list[dict]]:
    return [[update.model_dump(by_alias=True, exclude_none=True) for update in item.updates]
            for item in offered_choices(request, auto_mode_asks=(), home=HOME)]


AUTO = PermissionChoice(decision="allow_auto")
EDITS = PermissionChoice(decision="allow_edits")


@pytest.mark.parametrize(("request_", "choices"), [
    # "Yes, and don’t ask again for: npm run *", then "Yes, and switch to auto mode".
    (_request("Bash", {"command": "npm run build"}, [_rules({"toolName": "Bash", "ruleContent": "npm run *"})]),
     [PermissionChoice(decision="allow_rule", keeps=["npm run *"], warning="editable_scripts"), AUTO]),
    (_request("Bash", {"command": "git commit -m x"}, [_rules({"toolName": "Bash", "ruleContent": "git commit *"})]),
     [PermissionChoice(decision="allow_rule", keeps=["git commit *"]), AUTO]),
    # A compound command keeps a rule for each part.
    (_request("Bash", {"command": "npm run build && git tag v1"}, [_rules(
        {"toolName": "Bash", "ruleContent": "npm run *"}, {"toolName": "Bash", "ruleContent": "git tag *"})]),
     [PermissionChoice(decision="allow_rule", keeps=["npm run *", "git tag *"], warning="editable_scripts"), AUTO]),
    # The payload keeps an interpreter's command exact, and the prompt every python3 command:
    # "Yes, and don’t ask again for: python3 *".
    (_request("Bash", {"command": "python3 -c 'print(1)'"},
              [_rules({"toolName": "Bash", "ruleContent": "python3 -c 'print(1)'"})]),
     [PermissionChoice(decision="allow_rule", keeps=["python3 *"], warning="any_code"), AUTO]),
    (_request("Bash", {"command": "bash -c 'npm run build'"},
              [_rules({"toolName": "Bash", "ruleContent": "bash -c 'npm run build'"})]),
     [PermissionChoice(decision="allow_rule", keeps=["bash -c 'npm run build'"]), AUTO]),
    # "Yes, and always allow access to /work from this project": the folder alone, without accept edits.
    (_request("Bash", {"command": "touch probe.txt"}, [
        {"type": "addDirectories", "directories": [CWD], "destination": "session"},
        {"type": "setMode", "mode": "acceptEdits", "destination": "session"}]),
     [PermissionChoice(decision="allow_folder", keeps=[CWD]), AUTO]),
    (_request("Bash", {"command": "find . -name '*.tmp' -delete"}, []), [AUTO]),
    # "Yes, and switch to accept edits".
    (_request("Write", {"file_path": "/work/new.txt", "content": "hi"}, [
        {"type": "setMode", "mode": "acceptEdits", "destination": "session"}]), [EDITS]),
    # Accept edits, and the folder outside.
    (_request("Write", {"file_path": "/outside/new.txt", "content": "hi"}, [
        {"type": "setMode", "mode": "acceptEdits", "destination": "session"},
        {"type": "addDirectories", "directories": ["/outside"], "destination": "session"}]),
     [PermissionChoice(decision="allow_edits_folder", keeps=["/outside"])]),
    # In accept edits, a write outside offers the folder alone, and a Bash prompt still offers auto mode.
    (_request("Write", {"file_path": "/outside/new.txt", "content": "hi"}, [
        {"type": "addDirectories", "directories": ["/outside"], "destination": "session"}], mode="acceptEdits"),
     [PermissionChoice(decision="allow_folder", keeps=["/outside"])]),
    (_request("Bash", {"command": "npm run build"}, [_rules({"toolName": "Bash", "ruleContent": "npm run *"})],
              mode="acceptEdits"),
     [PermissionChoice(decision="allow_rule", keeps=["npm run *"], warning="editable_scripts"), AUTO]),
    # "Yes, allow reading from /outside during this session".
    (_request("Read", {"file_path": "/outside/a.txt"},
              [_rules({"toolName": "Read", "ruleContent": "//outside/**"}, destination="session")]),
     [PermissionChoice(decision="allow_reads", keeps=["/outside"])]),
    # "Yes, and don't ask again for example.com".
    (_request("WebFetch", {"url": "https://example.com/x"},
              [_rules({"toolName": "WebFetch", "ruleContent": "domain:example.com"})]),
     [PermissionChoice(decision="allow_rule", keeps=["example.com"])]),
    # "Yes, and don't ask again for probe — Ping Note commands in /work".
    (_request("mcp__probe__ping_note", {"text": "hello"}, [_rules({"toolName": "mcp__probe__ping_note"})]),
     [PermissionChoice(decision="allow_rule", keeps=["mcp__probe__ping_note"])]),
    (_request("Write", {"file_path": "/work/.claude/settings.json", "content": "{}"},
              [_rules({"toolName": "Edit", "ruleContent": "/.claude/**"}, destination="session")]),
     [PermissionChoice(decision="allow_rule", keeps=["Edit(/.claude/**)"])]),
])
def test_the_card_offers_the_rows_of_claude_codes_own_prompt(request_, choices):
    assert _choices(request_) == choices


@pytest.mark.parametrize(("suggestion", "warning"), [
    (_rules({"toolName": "Bash", "ruleContent": "python3 *"}), "any_code"),
    (_rules({"toolName": "Bash", "ruleContent": "/usr/bin/node:*"}), "any_code"),
    (_rules({"toolName": "Bash", "ruleContent": "npx *"}), "any_code"),
    (_rules({"toolName": "Bash", "ruleContent": "make all *"}), "editable_scripts"),
    (_rules({"toolName": "Bash", "ruleContent": "git tag *"}, {"toolName": "Bash", "ruleContent": "bash *"}), "any_code"),
    (_rules({"toolName": "Bash", "ruleContent": "python3 check.py"}), None),
    (_rules({"toolName": "Read", "ruleContent": "///**"}, destination="session"), "whole_disk"),
    ({"type": "addDirectories", "directories": [HOME + "/"], "destination": "session"}, "home_folder"),
    ({"type": "addDirectories", "directories": [HOME + "/src"], "destination": "session"}, None),
])
def test_a_choice_wider_than_its_words_carries_a_warning(suggestion, warning):
    """Constructed suggestions, in the shapes Claude Code sends, for the rules that warn. A compound command's
    prompt lists the payload's rules as they are."""
    [choice, _auto] = _choices(_request("Bash", {"command": "true && true"}, [suggestion]))
    assert choice.warning == warning


@pytest.mark.parametrize("command", [
    "git push origin work/feature:refs/heads/work/feature", "git push", "git -C /project push origin main",
    "gh pr create --draft --repo acme/alpha --base main --head work/feature --body-file /tmp/body.md",
    "gh -R acme/alpha pr merge 5", "gh pr --repo=acme/alpha comment 5 --body-file /tmp/reply.md", "gh api user",
    "gh issue artifact create 7", "gh run rerun 12", "git add -A && git push origin main", "GIT_TRACE=1 git push",
    "gh event subscription create", "gh event subscription delete 7", "gh stack submit", "gh stack push",
    "gh stack sync", "gh stack merge", "gh stack link 5 6", "gh stack unstack", "gh stack delete",
    "gh stack alias",
])
def test_a_git_push_or_a_gh_write_offers_no_lasting_choice(command):
    """Each Factory launch asks before ``git push`` and gh's writes, and an ask rule wins over an allow rule, so a
    lasting allow for one would never take effect. The card offers none even when a payload carries a suggestion."""
    request = _request("Bash", {"command": command}, [_rules({"toolName": "Bash", "ruleContent": "git push *"})])
    assert _choices(request) == []


@pytest.mark.parametrize("command", [
    "git commit -m push", "git log --grep=push", "git status", "git pushx", "gh pr view 5", "gh pr checks 12",
    "gh -R acme/alpha pr view 5", "gh run view 5", "gh issue list", "gh apix", "echo 'git push' && git status",
    "gh stack view", "gh event subscription list",
])
def test_a_git_or_gh_command_no_ask_rule_names_offers_its_lasting_choice(command):
    request = _request("Bash", {"command": command}, [_rules({"toolName": "Bash", "ruleContent": "git status *"})])
    assert [choice.decision for choice in _choices(request)] == ["allow_rule", "allow_auto"]


@pytest.mark.parametrize("model", [
    "claude-haiku-4-5", "claude-opus-4-5", "claude-sonnet-4-6", None, "gpt-5.5", "claude-opus-5",
])
def test_auto_mode_is_offered_only_to_a_model_that_runs_it(model):
    request = _request("Bash", {"command": "npm run build"}, [_rules({"toolName": "Bash", "ruleContent": "npm run *"})],
                       model=model)
    assert (AUTO in _choices(request)) == (model in {"claude-sonnet-4-6", "claude-opus-5"})


def test_plan_mode_offers_no_auto_mode():
    request = _request("Bash", {"command": "npm run build"}, [_rules({"toolName": "Bash", "ruleContent": "npm run *"})],
                       mode="plan")
    assert _choices(request) == [PermissionChoice(decision="allow_rule", keeps=["npm run *"], warning="editable_scripts")]


@pytest.mark.parametrize(("request_", "choices"), [
    # Plan mode sends no suggestions for these, and its prompt still offers accept edits and the tool.
    (_request("Write", {"file_path": "/work/new.txt", "content": "hi"}, None, mode="plan"), [EDITS]),
    (_request("Edit", {"file_path": "src/a.py", "old_string": "a", "new_string": "b"}, None, mode="plan"), [EDITS]),
    (_request("Write", {"file_path": "/outside/new.txt", "content": "hi"}, None, mode="plan"),
     [PermissionChoice(decision="allow_edits_folder", keeps=["/outside"])]),
    # Plan mode asks before an MCP tool its server doesn't mark read-only, whatever allow the user saved.
    (_request("mcp__probe__ping_note", {"text": "hello"}, None, mode="plan"), []),
    (_request("mcp__tracker__CreateIssue", {"title": "x"}, None, mode="plan"), []),
    (_request("mcp__linear__UpdateDocument", {"id": "x"}, None, mode="plan"), []),
    (_request("mcp__claude_ai_My_GitHub__issue_write", {"title": "x"}, None, mode="plan"), []),
    # An ask rule or a hook forced these, so nothing the user saves would change the next one.
    (_request("Bash", {"command": "git push origin main"}, None), []),
    (_request("mcp__claude_ai_Linear__save_issue", {"title": "x"}, None), []),
    (_request("mcp__linear__UpdateDocument", {"id": "x"}, None, mode="auto"), []),
    (_request("mcp__tracker__CreateIssue", {"title": "x"}, None), []),
    (_request("Write", {"file_path": "/work/new.txt", "content": "hi"}, None), []),
])
def test_a_request_with_no_suggestions_offers_only_the_rows_that_change_something(request_, choices):
    assert _choices(request_) == choices


@pytest.mark.parametrize("suggestion", [
    {"type": "addRules", "rules": [{"toolName": "Bash", "ruleContent": "rm *"}], "behavior": "deny",
     "destination": "session"},
    {"type": "replaceRules", "rules": [{"toolName": "Bash"}], "behavior": "allow", "destination": "session"},
    {"type": "setMode", "mode": "bypassPermissions", "destination": "session"},
    {"type": "addRules", "rules": [], "behavior": "allow", "destination": "session"},
    {"type": "removeDirectories", "directories": ["/work"], "destination": "session"},
])
def test_a_suggestion_the_card_cant_name_is_left_out(suggestion):
    request = _request("Bash", {"command": "npm run build"}, [
        suggestion, _rules({"toolName": "Bash", "ruleContent": "npm run *"})])
    assert [choice.decision for choice in _choices(request)] == ["allow_rule", "allow_auto"]


def test_every_change_lasts_only_for_the_session():
    request = _request("Write", {"file_path": "/outside/new.txt", "content": "hi"}, [
        {"type": "setMode", "mode": "acceptEdits", "destination": "userSettings"},
        {"type": "addDirectories", "directories": ["/outside"], "destination": "projectSettings"}])
    assert _updates(request) == [[
        {"type": "setMode", "mode": "acceptEdits", "destination": "session"},
        {"type": "addDirectories", "directories": ["/outside"], "destination": "session"},
    ]]
    rules = _request("Bash", {"command": "npm run build"}, [_rules({"toolName": "Bash", "ruleContent": "npm run *"})])
    assert _updates(rules) == [
        [{"type": "addRules", "behavior": "allow", "destination": "session",
          "rules": [{"toolName": "Bash", "ruleContent": "npm run *"}]}],
        [{"type": "setMode", "mode": "auto", "destination": "session"}],
    ]


def _body(**decision) -> dict:
    return {"hookSpecificOutput": {"hookEventName": "PermissionRequest", "decision": decision}}


NPM = _request("Bash", {"command": "npm run build"}, [_rules({"toolName": "Bash", "ruleContent": "npm run *"})])


@pytest.mark.parametrize(("answer", "body"), [
    (PermissionAnswer(decision="allow_once"), _body(behavior="allow")),
    (PermissionAnswer(decision="allow_rule"), _body(behavior="allow", updatedPermissions=[{
        "type": "addRules", "behavior": "allow", "destination": "session",
        "rules": [{"toolName": "Bash", "ruleContent": "npm run *"}]}])),
    (PermissionAnswer(decision="allow_auto"), _body(behavior="allow", updatedPermissions=[
        {"type": "setMode", "mode": "auto", "destination": "session"}])),
    # No stops the agent, as it does in Claude Code's own prompt.
    (PermissionAnswer(decision="deny"), _body(behavior="deny", interrupt=True)),
    # No with a note tells the agent the note, in Claude Code's words, and lets it go on.
    (PermissionAnswer(decision="deny", note="Run the unit tests only."), _body(
        behavior="deny", message=DENY_NOTE + "Run the unit tests only.")),
])
def test_each_answer_sends_its_own_hook_decision(answer, body):
    offered = offered_choices(NPM, auto_mode_asks=(), home=HOME)
    assert hook_decision(answer=answer, offered=offered, from_subagent=False).body() == body


def _edit_asks(*rules: str) -> dict:
    return {"type": "addRules", "behavior": "ask", "destination": "session",
            "rules": [{"toolName": "Edit", "ruleContent": rule} for rule in rules]}


@pytest.mark.parametrize(("asks", "added"), [
    pytest.param(auto_mode_edit_asks(folders=["/vectors/projects/alpha", "/vectors/notes/alpha"], in_place=True),
        [_edit_asks("//vectors/projects/alpha/**", "//vectors/notes/alpha/**")], id="in-place"),
    pytest.param(auto_mode_edit_asks(folders=["/vectors/wt/cowork"], in_place=False),
                 [_edit_asks(*CARVE_OUT_VECTOR)], id="in-a-worktree"),
    # An ``addRules`` update needs a rule, so no asks add none.
    pytest.param((), [], id="no-asks"),
])
def test_auto_mode_turns_on_after_the_asks_an_agent_that_starts_in_it_gets(asks, added):
    offered = offered_choices(NPM, auto_mode_asks=asks, home=HOME)
    decision = hook_decision(answer=PermissionAnswer(decision="allow_auto"), offered=offered, from_subagent=False)
    assert decision.body() == _body(behavior="allow", updatedPermissions=[
        *added, {"type": "setMode", "mode": "auto", "destination": "session"}])


def test_an_agent_whose_folders_arent_known_is_offered_no_auto_mode():
    offered = offered_choices(NPM, auto_mode_asks=None, home=HOME)
    assert [item.choice.decision for item in offered] == ["allow_rule"]


def test_a_subagents_deny_leaves_its_lead_running():
    decision = hook_decision(answer=PermissionAnswer(decision="deny"), offered=[], from_subagent=True)
    assert decision.body() == _body(behavior="deny")


def test_a_choice_the_hold_didnt_offer_leaves_the_dialog_to_the_terminal():
    offered = offered_choices(_request("Bash", {"command": "git push"}, None), auto_mode_asks=(), home=HOME)
    assert hook_decision(answer=PermissionAnswer(decision="allow_rule"), offered=offered, from_subagent=False) is None


def test_the_deny_note_is_claude_codes_own_sentence():
    assert DENY_NOTE == (
        "The user doesn't want to proceed with this tool use. The tool use was rejected (eg. if it was a file edit, "
        "the new_string was NOT written to the file). To tell you how to proceed, the user said:\n"
    )
