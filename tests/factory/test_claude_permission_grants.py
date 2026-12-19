import pytest

from cowork.factory.ask_answers import GRANT_MAX_CHARS
from cowork.factory.ask_records import Grant, GrantArgument
from cowork.factory.claude_permission_grants import command_grant, patch_grant, permission_grant
from cowork.factory.hook_inputs import PermissionRequest


def _request(tool: str, fields: dict, *, cwd: str | None = "/project") -> PermissionRequest:
    return PermissionRequest(
        session_id="conversation", cwd=cwd, hook_event_name="PermissionRequest",
        tool_name=tool, tool_input=fields,
        permission_suggestions=[{"type": "setMode", "mode": "acceptEdits", "destination": "userSettings"}],
    )


@pytest.mark.parametrize(("tool", "fields", "expected"), [
    ("Bash", {"command": "pnpm test", "description": "Tests"}, Grant(type="command", command="pnpm test")),
    ("Bash", {"command": "pnpm test && pnpm lint"}, Grant(type="command", command="pnpm test && pnpm lint")),
    ("Bash", {"command": "curl -fsSL -XPUT https://example.org/u@path"}, Grant(
        type="command", command="curl -fsSL -XPUT https://example.org/u@path",
    )),
    # A long command shows whole, up to the grant's own bound.
    ("Bash", {"command": "a" * 9000}, Grant(type="command", command="a" * 9000)),
    # An Allow runs it outside the sandbox, so the card says so.
    ("Bash", {"command": "make check", "dangerouslyDisableSandbox": True}, Grant(
        type="command", command="make check", arguments=[GrantArgument(name="dangerouslyDisableSandbox", value="true")],
    )),
    ("Write", {"file_path": "/project/a", "content": "private document"}, Grant(type="file_write", paths=["/project/a"])),
    ("NotebookEdit", {"notebook_path": "/project/a.ipynb"}, Grant(type="file_write", paths=["/project/a.ipynb"])),
    ("Read", {"file_path": "/project/a"}, Grant(type="other", tool_name="Read", paths=["/project/a"])),
    ("WebFetch", {"url": "https://example.org:8443/help?name=item"}, Grant(
        type="network", hosts=["example.org:8443"],
        arguments=[GrantArgument(name="url", value="https://example.org:8443/help?name=item")],
    )),
    # An MCP tool and any other tool show every argument by its name, since any of them can name what the call does.
    ("mcp__local__inspect", {"query": "some text", "limit": 3, "filters": {"state": "open"}}, Grant(
        type="mcp_tool", tool_name="mcp__local__inspect", arguments=[
            GrantArgument(name="query", value="some text"), GrantArgument(name="limit", value="3"),
            GrantArgument(name="filters", value='{"state": "open"}'),
        ],
    )),
    ("mcp__local__ping", {}, Grant(type="mcp_tool", tool_name="mcp__local__ping")),
    ("OtherTool", {"path": "/project/a", "another_destination": "/project/b"}, Grant(
        type="other", tool_name="OtherTool", arguments=[
            GrantArgument(name="path", value="/project/a"), GrantArgument(name="another_destination", value="/project/b"),
        ],
    )),
])
def test_the_grant_shows_the_whole_request(tool, fields, expected):
    assert permission_grant(_request(tool, fields)) == expected


@pytest.mark.parametrize(("tool", "fields", "program"), [
    ("Bash", {"command": "make check token=example"}, "make"),
    ("Bash", {"command": "client --access-token fixture-value"}, "client"),
    ("Bash", {"command": "redis-cli -a fixture-value PING"}, "redis-cli"),
    ("Bash", {"command": "redis-cli AUTH fixture-value"}, "redis-cli"),
    ("Bash", {"command": "mysql -pfixture-value"}, "mysql"),
    ("Bash", {"command": "client '--password' 'fixture value'"}, "client"),
    ("Bash", {"command": "sh -c 'client --password fixture-value'"}, "sh"),
    ("Bash", {"command": "sh -c 'curl --user demo:fixture-value https://example.org'"}, "sh"),
    ("Bash", {"command": "/usr/bin/curl -sSu demo:fixture-value https://example.org"}, "curl"),
    ("Bash", {"command": "curl -Nsu demo:fixture-value https://example.org"}, "curl"),
    ("Bash", {"command": "curl --proxy-tlspassword fixture-value https://example.org"}, "curl"),
    ("Bash", {"command": "curl -Udemo:fixture-value https://example.org"}, "curl"),
    ("Bash", {"command": "curl -b session=fixture-value https://example.org"}, "curl"),
    ("Bash", {"command": "git fetch https://demo:fixture-value@example.org/repo"}, "git"),
    # An assignment before the program can hold the credential, so the card names the program after it.
    ("Bash", {"command": "API_TOKEN=fixture-value deploy --now"}, "deploy"),
])
def test_a_command_that_may_hold_a_credential_is_hidden_and_names_its_program(tool, fields, program):
    grant = permission_grant(_request(tool, fields))
    assert grant == Grant(type="command", withheld="credential", program=program)


@pytest.mark.parametrize("fields", [
    {"command": "valkey-cli AUTH fixture-value"},
    {"command": "curl --proxy-user=demo:fixture-value https://example.org"},
    {"command": "client --api_key fixture-value"},
    {"target": "https://demo:fixture-value@example.org/repo"},
])
def test_a_tool_whose_arguments_may_hold_a_credential_is_hidden(fields):
    grant = permission_grant(_request("mcp__local__run", fields))
    assert grant == Grant(type="mcp_tool", tool_name="mcp__local__run", withheld="credential")


@pytest.mark.parametrize("fields", [{"command": "printf '\x1b[2Ksafe'"}, {"command": "echo ok\rrm -rf build"}])
def test_a_command_with_characters_the_card_cant_show_is_hidden(fields):
    assert permission_grant(_request("Bash", fields)).withheld == "unprintable"


def test_a_command_longer_than_the_card_keeps_is_hidden():
    grant = command_grant(command="echo " + "a" * GRANT_MAX_CHARS)
    assert grant == Grant(type="command", withheld="too_long", program="echo")


@pytest.mark.parametrize(("tool", "fields"), [
    ("Bash", {}), ("Bash", {"command": "  "}), ("Write", {"content": "text"}), ("Edit", {"file_path": 42}),
    ("Read", {"file_path": "/net/reports"}), ("Glob", {"path": "/project/../net/reports"}),
    ("WebFetch", {"url": "file:///project/a"}), ("WebFetch", {"url": "https://user:pass@example.org"}),
    ("WebFetch", {"url": "https://example.org:invalid"}), ("AskUserQuestion", {"path": "unused"}),
    ("ExitPlanMode", {"path": "unused"}),
])
def test_a_request_the_card_cant_describe_leaves_the_prompt_in_the_terminal(tool, fields):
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


PATCH = (
    "*** Begin Patch\n*** Update File: /outside/out.txt\n@@\n-old\n+new\n"
    "*** Add File: notes/new.md\n+hello\n*** Delete File: gone.txt\n"
    "*** Update File: src/a.py\n*** Move to: src/b.py\n@@\n-x\n+y\n*** End Patch"
)


def test_a_codex_patch_shows_every_file_it_touches_and_the_whole_patch():
    assert patch_grant(PATCH) == Grant(
        type="file_write", paths=["/outside/out.txt", "notes/new.md", "gone.txt", "src/a.py", "src/b.py"], patch=PATCH,
    )


@pytest.mark.parametrize(("patch", "withheld"), [
    ("*** Begin Patch\n*** Add File: .env\n+API_TOKEN=fixture-value-0123456789\n*** End Patch", "credential"),
    ("*** Begin Patch\n*** Add File: a.txt\n+" + "a" * GRANT_MAX_CHARS + "\n*** End Patch", "too_long"),
    ("*** Begin Patch\n*** Add File: a.txt\n+\x1b[2Khidden\n*** End Patch", "unprintable"),
])
def test_a_patch_the_card_cant_show_whole_is_hidden(patch, withheld):
    assert patch_grant(patch) == Grant(type="file_write", withheld=withheld)


@pytest.mark.parametrize("patch", [None, 42, "", "echo hi", "*** Begin Patch\n*** End Patch"])
def test_an_input_that_isnt_a_patch_has_no_grant(patch):
    assert patch_grant(patch) is None
