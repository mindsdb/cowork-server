import pytest

from cowork.factory.ask_answers import PermissionAnswer
from cowork.factory.ask_records import Grant
from cowork.factory.claude_permission_grants import hook_decision, permission_grant
from cowork.factory.hook_inputs import PermissionRequest


def _request(tool: str, fields: dict, *, cwd: str | None = "/project") -> PermissionRequest:
    return PermissionRequest(
        session_id="conversation", cwd=cwd, hook_event_name="PermissionRequest",
        tool_name=tool, tool_input=fields,
        permission_suggestions=[{"type": "setMode", "mode": "acceptEdits", "destination": "userSettings"}],
    )


@pytest.mark.parametrize(("tool", "fields", "expected"), [
    ("Bash", {"command": "pnpm test", "description": "Tests"}, Grant(
        type="command", command="pnpm test", remember="Bash(pnpm test)",
    )),
    ("Bash", {"command": "git add -u"}, Grant(type="command", command="git add -u", remember="Bash(git add -u)")),
    ("Bash", {"command": "redis-cli PING"}, Grant(type="command", command="redis-cli PING", remember="Bash(redis-cli PING)")),
    ("Bash", {"command": "curl -fsSL -XPUT https://example.org/u@path"}, Grant(
        type="command", command="curl -fsSL -XPUT https://example.org/u@path",
        remember="Bash(curl -fsSL -XPUT https://example.org/u@path)",
    )),
    ("Write", {"file_path": "/project/a", "content": "private document"}, Grant(type="file_write", paths=["/project/a"])),
    ("NotebookEdit", {"notebook_path": "/project/a.ipynb"}, Grant(type="file_write", paths=["/project/a.ipynb"])),
    ("Read", {"file_path": "/project/a"}, Grant(type="other", tool_name="Read", paths=["/project/a"])),
    ("WebFetch", {"url": "https://example.org:8443/help?name=item"}, Grant(type="network", hosts=["example.org:8443"])),
    ("mcp__local__inspect", {"path": "/project/a"}, Grant(type="mcp_tool", tool_name="mcp__local__inspect", paths=["/project/a"])),
    ("OtherTool", {"file_path": "/project/input", "path": "/project/output"}, Grant(
        type="other", tool_name="OtherTool", paths=["/project/input", "/project/output"],
    )),
])
def test_grant_shows_the_operation_with_only_its_concrete_scope(tool, fields, expected):
    assert permission_grant(_request(tool, fields)) == expected


@pytest.mark.parametrize(("tool", "fields"), [
    ("Bash", {}), ("Write", {"content": "text"}), ("Edit", {"file_path": 42}),
    ("Bash", {"command": "make check", "dangerouslyDisableSandbox": True}),
    ("Bash", {"command": "make check token=example"}), ("Bash", {"command": "a" * 9000}),
    ("Bash", {"command": "client --access-token fixture-value"}),
    ("Bash", {"command": "redis-cli -a fixture-value PING"}),
    ("Bash", {"command": "redis-cli AUTH fixture-value"}),
    ("Bash", {"command": "mysql -pfixture-value"}),
    ("mcp__local__run", {"command": "valkey-cli AUTH fixture-value"}),
    ("Bash", {"command": "client '--password' 'fixture value'"}),
    ("Bash", {"command": "sh -c 'client --password fixture-value'"}),
    ("Bash", {"command": "sh -c 'curl --user demo:fixture-value https://example.org'"}),
    ("Bash", {"command": "/usr/bin/curl -sSu demo:fixture-value https://example.org"}),
    ("Bash", {"command": "curl -Nsu demo:fixture-value https://example.org"}),
    ("Bash", {"command": "curl --proxy-tlspassword fixture-value https://example.org"}),
    ("Bash", {"command": "curl -Udemo:fixture-value https://example.org"}),
    ("Bash", {"command": "curl -b session=fixture-value https://example.org"}),
    ("Bash", {"command": "git fetch https://demo:fixture-value@example.org/repo"}),
    ("mcp__local__run", {"command": "curl --proxy-user=demo:fixture-value https://example.org"}),
    ("mcp__local__run", {"command": "client --api_key fixture-value"}),
    ("Read", {"file_path": "/net/reports"}), ("Glob", {"path": "/project/../net/reports"}),
    ("WebFetch", {"url": "file:///project/a"}), ("WebFetch", {"url": "https://user:pass@example.org"}),
    ("WebFetch", {"url": "https://example.org:invalid"}), ("AskUserQuestion", {"path": "unused"}),
    ("ExitPlanMode", {"path": "unused"}), ("mcp__local__inspect", {"query": "some text"}),
    ("OtherTool", {"path": "/project/a", "another_destination": "/project/b"}),
])
def test_unavailable_or_incomplete_grants_leave_the_prompt_in_the_terminal(tool, fields):
    assert permission_grant(_request(tool, fields)) is None


def test_searches_default_to_their_session_working_directory():
    assert permission_grant(_request("Grep", {"pattern": "test"}, cwd="/net/vol")) is None
    assert permission_grant(_request("Grep", {"pattern": "test"})).paths == ["/project"]


@pytest.mark.parametrize(("tool", "field"), [("Read", "file_path"), ("Grep", "path"), ("Glob", "path")])
def test_relative_paths_need_an_absolute_working_directory(tool, field):
    for cwd in (None, "", "relative", "/net/share"):
        assert permission_grant(_request(tool, {field: "docs"}, cwd=cwd)) is None
    assert permission_grant(_request(tool, {field: "/project/docs"}, cwd=None)).paths == ["/project/docs"]
    assert permission_grant(_request(tool, {field: "docs"}, cwd="/project")).paths == ["docs"]


@pytest.mark.parametrize("command", [
    "bash", "/bin/sh -c true", "python3.12 check.py", "node test.js",
    "pnpm test && pnpm lint", "cat 'two words.txt'", "ENV=dev pnpm test",
])
def test_only_unambiguous_literal_commands_can_be_remembered(command):
    grant = permission_grant(_request("Bash", {"command": command}))
    assert grant.command == command
    assert grant.remember is None


@pytest.mark.parametrize("command", [
    "git push origin work/feature:refs/heads/work/feature", "git push", "git -C /project push origin main",
    "gh pr create --draft --repo acme/alpha --base main --head work/feature --body-file /tmp/body.md",
    "gh -R acme/alpha pr merge 5", "gh pr --repo=acme/alpha comment 5 --body-file /tmp/reply.md", "gh api user",
    "gh issue artifact create 7", "gh run rerun 12",
])
def test_a_git_push_or_a_gh_write_offers_no_remember(command):
    """A launch's ask rule for ``git push`` and gh's writes wins over any allow rule, so a remembered allow would never
    take effect."""
    grant = permission_grant(_request("Bash", {"command": command}))
    assert grant.command == command
    assert grant.remember is None


@pytest.mark.parametrize("command", [
    "git commit -m push", "git log --grep=push", "git status", "git pushx", "gh pr view 5", "gh pr checks 12",
    "gh -R acme/alpha pr view 5", "gh run view 5", "gh issue list", "gh apix",
])
def test_a_git_or_gh_command_no_ask_rule_names_can_be_remembered(command):
    assert permission_grant(_request("Bash", {"command": command})).remember == f"Bash({command})"


def test_remember_translates_only_the_exact_confirmed_rule_for_this_session():
    grant = permission_grant(_request("Bash", {"command": "pnpm test"}))
    answer = PermissionAnswer(decision="allow_rule", rule="Bash(pnpm test)")
    assert hook_decision(grant, answer).body() == {
        "hookSpecificOutput": {
            "hookEventName": "PermissionRequest", "decision": {
                "behavior": "allow", "updatedPermissions": [{
                    "type": "addRules", "destination": "session", "behavior": "allow",
                    "rules": [{"toolName": "Bash", "ruleContent": "pnpm test"}],
                }],
            },
        },
    }
    wider = PermissionAnswer(decision="allow_rule", rule="Bash(pnpm test:*)")
    assert hook_decision(grant, wider) is None
    assert hook_decision(grant.model_copy(update={"remember": wider.rule}), wider) is None


@pytest.mark.parametrize(("choice", "behavior"), [("allow_once", "allow"), ("deny", "deny")])
def test_once_and_deny_return_no_permission_changes(choice, behavior):
    grant = permission_grant(_request("Bash", {"command": "pnpm test"}))
    assert hook_decision(grant, PermissionAnswer(decision=choice)).body() == {
        "hookSpecificOutput": {"hookEventName": "PermissionRequest", "decision": {"behavior": behavior}},
    }
