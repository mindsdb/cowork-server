from __future__ import annotations

import shlex
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from cowork.coding import approvals
from cowork.coding.approvals import COMMAND_METHOD, GRANT_PATHS, PATCH_FILES, SITE_METHOD, ApprovalBroker, SiteRule
from cowork.coding.command_approvals import command_warning
from cowork.coding.contracts import ApprovalDecision, ApprovalGrant, ChangedFile, GrantedPath


def request_in_thread(broker: ApprovalBroker, method: str, params: dict):
    result: list[dict[str, str]] = []
    thread = threading.Thread(target=lambda: result.append(broker.request("session-1", method, params)))
    thread.start()
    return thread, result


def wait_for_opened(opened: list) -> None:
    deadline = time.monotonic() + 1
    while not opened and time.monotonic() < deadline:
        time.sleep(0.005)
    assert opened


def test_approval_blocks_until_explicit_one_time_decision() -> None:
    opened = []
    closed = []
    broker = ApprovalBroker(lambda session_id, pending: opened.append((session_id, pending)), lambda *args: closed.append(args), lambda _: [])
    thread, result = request_in_thread(broker, "item/commandExecution/requestApproval", {"command": "git status"})
    wait_for_opened(opened)
    assert len(opened) == 1 and thread.is_alive()

    pending = opened[0][1]
    broker.resolve("session-1", pending.id, ApprovalDecision.approve_once)
    assert closed[0][2] == ApprovalDecision.approve_once
    with pytest.raises(KeyError):
        broker.resolve("session-1", pending.id, ApprovalDecision.approve_once)
    thread.join(timeout=1)

    assert result == [{"decision": "accept"}]
    assert len(closed) == 1


def test_only_the_open_approvals_own_id_is_waiting_until_it_closes() -> None:
    opened = []
    broker = ApprovalBroker(lambda session_id, pending: opened.append(pending), lambda *_: None, lambda _: [])
    assert not broker.is_waiting(session_id="session-1", approval_id="none-yet")
    thread, result = request_in_thread(broker, "item/commandExecution/requestApproval", {"command": "git status"})
    wait_for_opened(opened)
    pending = opened[0]
    assert broker.is_waiting(session_id="session-1", approval_id=pending.id)
    assert not broker.is_waiting(session_id="session-1", approval_id="another-approval")
    assert not broker.is_waiting(session_id="session-2", approval_id=pending.id)
    broker.resolve("session-1", pending.id, ApprovalDecision.deny)
    thread.join(timeout=1)
    assert result == [{"decision": "decline"}]
    assert not broker.is_waiting(session_id="session-1", approval_id=pending.id)


def test_session_approval_is_only_offered_for_narrow_policy_amendment() -> None:
    opened = []
    broker = ApprovalBroker(lambda _session, pending: opened.append(pending), lambda *_args: None, lambda _: [])
    thread, result = request_in_thread(
        broker,
        "item/commandExecution/requestApproval",
        {"command": "/bin/zsh -lc 'npm test'", "cwd": "/repo", "proposedExecpolicyAmendment": ["npm", "test"]},
    )
    wait_for_opened(opened)
    pending = opened[0]
    assert pending.allow_session is True
    broker.resolve("session-1", pending.id, ApprovalDecision.approve_session)
    thread.join(timeout=1)
    assert result == [{"decision": "accept"}]


@pytest.mark.parametrize(
    ("amendment", "rule", "warning"),
    [
        (["python", "-m", "pytest"], "python -m pytest", "any_code"),
        (["pnpm", "test"], "pnpm test", "editable_scripts"),
        (["git", "status"], "git status", None),
    ],
)
def test_always_allow_shows_the_rule_it_keeps_and_warns_of_an_interpreter(amendment, rule, warning) -> None:
    pending = ApprovalBroker.describe(
        "item/commandExecution/requestApproval",
        {"command": shlex.join(["/bin/zsh", "-lc", shlex.join(amendment)]), "cwd": "/repo", "proposedExecpolicyAmendment": amendment},
    )
    assert (pending.allow_session, pending.session_rule, pending.model_dump(mode="json")["session_warning"]) == (
        True, rule, warning,
    )


@pytest.mark.parametrize("amendment", [["psql", "postgres://u:pw@h/db"], ["curl", "-H", "Authorization: Bearer abcdefghijklmnopqrstuvwxyz0123"]])
def test_always_allow_is_not_offered_for_a_rule_the_card_would_show_redacted(amendment) -> None:
    pending = ApprovalBroker.describe(
        "item/commandExecution/requestApproval",
        {"command": shlex.join(["/bin/zsh", "-lc", shlex.join(amendment)]), "cwd": "/repo", "proposedExecpolicyAmendment": amendment},
    )
    assert (pending.allow_session, pending.session_rule) == (False, None)


def test_an_access_card_lists_each_path_and_the_network_its_click_grants() -> None:
    pending = ApprovalBroker.describe("item/permissions/requestApproval", {
        "itemId": "call-1", "cwd": "/repo", "reason": "Run the integration suite",
        "permissions": {"network": {"enabled": True}, "fileSystem": {
            "read": ["/etc/hosts"], "write": ["/repo/out"],
            "entries": [
                {"path": {"type": "special", "value": {"kind": "root"}}, "access": "read"},
                {"path": {"type": "special", "value": {"kind": "project_roots", "subpath": "build"}}, "access": "write"},
                {"path": {"type": "glob_pattern", "pattern": "/repo/**/*.env"}, "access": "deny"},
                {"path": {"type": "path", "path": "/repo/cache"}, "access": "write"},
            ],
        }},
    })
    assert pending.detail == "Run the integration suite"
    assert pending.grant == ApprovalGrant(network=True, paths=[
        GrantedPath(path="/etc/hosts", access="read"), GrantedPath(path="/repo/out", access="write"),
        GrantedPath(path="/", access="read"), GrantedPath(path="/repo/build", access="write"),
        GrantedPath(path="/repo/**/*.env", access="deny"), GrantedPath(path="/repo/cache", access="write"),
    ])


def test_a_command_card_lists_what_the_command_asks_to_run_with() -> None:
    command = {"command": "/bin/zsh -lc 'curl https://example.com'", "cwd": "/repo"}
    pending = ApprovalBroker.describe("item/commandExecution/requestApproval", {
        **command, "additionalPermissions": {"network": {"enabled": True}, "fileSystem": {
            "read": None, "write": ["/out"], "entries": [{"path": {"type": "path", "path": "/out"}, "access": "write"}],
        }},
    })
    assert pending.kind == "command" and not pending.allow_session
    # Codex sends the path twice, and the card lists it once.
    assert pending.grant == ApprovalGrant(network=True, paths=[GrantedPath(path="/out", access="write")])
    assert ApprovalBroker.describe("item/commandExecution/requestApproval", command).grant is None


@pytest.mark.parametrize(("permissions", "other"), [
    # A special path that is no one folder, and a field this card doesn't know, show as Codex sent them.
    ({"fileSystem": {"entries": [{"path": {"type": "special", "value": {"kind": "minimal"}}, "access": "read"}]}},
     '{"fileSystem": {"entries": [{"access": "read", "path": {"type": "special", "value": {"kind": "minimal"}}}]}}'),
    ({"network": {"enabled": True, "hosts": ["example.com"]}}, '{"network": {"enabled": true, "hosts": ["example.com"]}}'),
    ({"macos": {"automation": True}}, '{"macos": {"automation": true}}'),
])
def test_an_access_card_shows_what_it_cant_name_as_codex_sent_it(permissions, other) -> None:
    pending = ApprovalBroker.describe("item/permissions/requestApproval", {"permissions": permissions})
    assert pending.grant is not None and pending.grant.other == other
    assert not pending.grant.network
    # The grant shows the request, so with no reason the detail doesn't repeat it.
    assert pending.detail == "Codex asks for more access."


def test_an_access_card_lists_its_first_paths_and_shows_the_rest_as_codex_sent_them() -> None:
    write = [f"/repo/{index}" for index in range(GRANT_PATHS + 1)]
    grant = ApprovalBroker.describe("item/permissions/requestApproval", {"permissions": {"fileSystem": {"write": write}}}).grant
    assert grant is not None and [path.path for path in grant.paths] == write[:GRANT_PATHS]
    assert grant.other == f'{{"morePaths": [{{"access": "write", "path": "/repo/{GRANT_PATHS}"}}]}}'


def test_a_grant_shows_a_credential_in_a_path_or_in_what_it_cant_name_redacted() -> None:
    access = ApprovalBroker.describe("item/permissions/requestApproval", {"permissions": {
        "fileSystem": {"write": ["https://user:secret@example.com/x"]}, "auth": {"token": "Bearer abcdefghijklmnopqrstuvwxyz0123"},
    }}).grant
    assert access is not None and access.paths == [GrantedPath(path="https://user:[redacted]@example.com/x", access="write")]
    assert access.other == '{"auth": {"token": "[redacted]"}}'
    change = ApprovalBroker.describe("item/fileChange/requestApproval", {"grantRoot": "/mnt/postgres://u:pw@h/db"}).grant
    assert change == ApprovalGrant(write_root="/mnt/postgres://u:[redacted]@h/db")


def test_a_file_change_card_names_its_patchs_files_and_the_folder_it_asks_to_write_under() -> None:
    pending = ApprovalBroker.describe("item/fileChange/requestApproval", {
        "itemId": "call-9", "reason": "Edit the docs", "grantRoot": "/repo/docs",
        PATCH_FILES: [{"path": "/repo/docs/a.md", "kind": "update"}, {"path": "/out/b.md", "kind": "add"},
                      {"path": "/out/c.md", "kind": "rename"}, {"kind": "delete"}],
    })
    assert (pending.kind, pending.detail) == ("file_change", "Edit the docs")
    assert pending.grant == ApprovalGrant(
        files=[ChangedFile(path="/repo/docs/a.md", kind="update"), ChangedFile(path="/out/b.md", kind="add")],
        write_root="/repo/docs",
    )
    files_only = ApprovalBroker.describe(
        "item/fileChange/requestApproval", {PATCH_FILES: [{"path": "/out/b.md", "kind": "delete"}]},
    )
    assert files_only.grant == ApprovalGrant(files=[ChangedFile(path="/out/b.md", kind="delete")])
    assert ApprovalBroker.describe("item/fileChange/requestApproval", {"itemId": "call-9"}).grant is None


def test_a_patch_past_the_cards_limit_lists_its_other_files_under_other(monkeypatch) -> None:
    monkeypatch.setattr(approvals, "GRANT_PATHS", 2)
    files = [{"path": f"/out/{index}.md", "kind": "add"} for index in range(3)]
    grant = ApprovalBroker.describe("item/fileChange/requestApproval", {PATCH_FILES: files}).grant
    assert grant is not None and [file.path for file in grant.files] == ["/out/0.md", "/out/1.md"]
    assert grant.other == '{"moreFiles": [{"path": "/out/2.md", "kind": "add"}]}'


@pytest.mark.parametrize(
    ("prefix", "warning"),
    [
        ("python3 -m pytest", "any_code"),
        ("/usr/bin/python3.12 -c", "any_code"),
        ("bash -lc", "any_code"),
        ("NODE_ENV=test node", "any_code"),
        ("NODE_ENV=test npm test", "editable_scripts"),
        ("make", "editable_scripts"),
        ("git status", None),
        ("pythonic-tool run", None),
        ("", None),
    ],
)
def test_a_rules_warning_names_its_program_past_any_assignments(prefix, warning) -> None:
    assert command_warning(prefix) == warning


@pytest.mark.parametrize(
    "prefix",
    ["pytest", "pytest tests/test_sample.py", "py.test -q", "jest --watch", "vitest run", "mocha", "rspec spec",
     "phpunit", "ctest -V", "./node_modules/.bin/vitest", "CI=1 jest"],
)
def test_a_rule_for_a_test_runner_warns_that_it_runs_files_the_agent_can_edit(prefix) -> None:
    """A lasting rule for a test runner runs whatever ``conftest.py`` or test file the agent wrote, so the card
    warns, as for ``npm test``."""
    assert command_warning(prefix) == "editable_scripts"


@pytest.mark.parametrize("prefix", ["pytester", "jester run", "pyxtest", "ctester"])
def test_a_program_named_like_a_test_runner_gets_no_warning(prefix) -> None:
    assert command_warning(prefix) is None


@pytest.mark.parametrize(
    ("prefix", "warning"),
    [
        ("npm view *", None),
        ("npm view left-pad version", None),
        ("NODE_ENV=x pnpm ls", None),
        ("cargo tree *", None),
        ("go version", None),
        ("npm run *", "editable_scripts"),
        ("npm install *", "editable_scripts"),
        ("npm *", "editable_scripts"),
        ("npm --prefix x view", "editable_scripts"),
        ("go list *", "editable_scripts"),
        ("cargo build", "editable_scripts"),
        ("make help", "editable_scripts"),
    ],
)
def test_a_rule_for_a_subcommand_that_runs_no_script_warns_of_none(prefix, warning) -> None:
    assert command_warning(prefix) == warning


def test_cancel_and_wrong_session_fail_closed() -> None:
    opened = []
    broker = ApprovalBroker(lambda _session, pending: opened.append(pending), lambda *_args: None, lambda _: [])
    thread, result = request_in_thread(broker, "permission/request", {"reason": "network"})
    wait_for_opened(opened)
    pending = opened[0]
    with pytest.raises(KeyError):
        broker.resolve("another-session", pending.id, ApprovalDecision.approve_once)
    broker.cancel_session("session-1")
    thread.join(timeout=1)
    assert result == [{"decision": "decline"}]


def test_approval_details_redact_inline_credentials() -> None:
    pending = ApprovalBroker._describe(
        "item/commandExecution/requestApproval",
        {"command": "curl -H 'Authorization: Bearer top-secret' https://example.invalid?api_key=also-secret"},
    )
    assert "top-secret" not in pending.detail
    assert "also-secret" not in pending.detail
    assert pending.detail.count("[redacted]") == 2


def test_persistence_failure_turns_an_approval_into_a_denial() -> None:
    opened = []

    def fail_close(*_args) -> None:
        raise OSError("disk unavailable")

    broker = ApprovalBroker(lambda _session, pending: opened.append(pending), fail_close, lambda _: [])
    thread, result = request_in_thread(broker, "item/commandExecution/requestApproval", {"command": "npm test"})
    wait_for_opened(opened)

    with pytest.raises(OSError, match="disk unavailable"):
        broker.resolve("session-1", opened[0].id, ApprovalDecision.approve_once)

    thread.join(timeout=1)
    assert result == [{"decision": "decline"}]


def test_open_persistence_failure_does_not_leave_a_resolvable_waiter() -> None:
    broker = ApprovalBroker(
        lambda *_args: (_ for _ in ()).throw(OSError("disk unavailable")),
        lambda *_args: None,
        lambda _: [],
    )

    with pytest.raises(OSError, match="disk unavailable"):
        broker.request("session-1", "permission/request", {"reason": "network"})

    assert broker._waiters == {}


def test_concurrent_approval_for_one_task_is_denied_instead_of_hiding_the_visible_request() -> None:
    opened = []
    broker = ApprovalBroker(lambda _session, pending: opened.append(pending), lambda *_args: None, lambda _: [])
    first_thread, first_result = request_in_thread(broker, "permission/request", {"reason": "network"})
    wait_for_opened(opened)

    second_result = broker.request("session-1", "permission/request", {"reason": "filesystem"})

    assert second_result == {"decision": "decline"}
    assert len(opened) == 1
    broker.cancel_session("session-1")
    first_thread.join(timeout=1)
    assert first_result == [{"decision": "decline"}]


def test_read_only_session_declines_before_cards_and_remembered_grants() -> None:
    refused = []
    broker = ApprovalBroker(
        lambda *_: pytest.fail("a Read only task must not show an approval card"),
        lambda *_: pytest.fail("a Read only refusal has no card to close"),
        lambda _: ["npm test"],
        is_read_only=lambda session_id: session_id == "session-1",
        on_refuse=lambda session_id, pending: refused.append((session_id, pending)),
    )
    params = {"command": "/bin/zsh -lc 'npm test'", "proposedExecpolicyAmendment": ["npm", "test"]}
    assert broker.request("session-1", "item/commandExecution/requestApproval", params) == {"decision": "decline"}
    assert broker.request("session-1", "item/fileChange/requestApproval", {"reason": "edit"}) == {"decision": "decline"}
    assert [pending.kind for _, pending in refused] == ["command", "file_change"]


@pytest.mark.parametrize("save_fails", [False, True])
def test_decision_claimed_before_deadline_waits_for_persistence(monkeypatch, save_fails) -> None:
    now = 0.0
    monkeypatch.setattr("cowork.coding.approvals.monotonic", lambda: now)
    opened, closed = [], []
    saving, release = threading.Event(), threading.Event()

    def record_close(_session, _pending, outcome, _grant):
        closed.append(outcome)
        saving.set()
        assert release.wait(5)
        if save_fails:
            raise OSError("disk unavailable")

    broker = ApprovalBroker(lambda _session, pending: opened.append(pending), record_close, lambda _: [])
    approval = broker.begin_request("task", "permission/request", {})
    with ThreadPoolExecutor(max_workers=1) as executor:
        saving_decision = executor.submit(broker.resolve, "task", opened[0].id, ApprovalDecision.approve_once)
        try:
            assert saving.wait(5)
            now = 3601.0
            # A timer that woke just before cancel() may still run its callback.
            broker._expire(broker._waiters["task"])
            approval.withdraw()
            assert not approval.future.done()
            assert broker.request("task", "permission/request", {}) == {"decision": "decline"}
        finally:
            release.set()
        if save_fails:
            with pytest.raises(OSError, match="disk unavailable"):
                saving_decision.result(timeout=5)
        else:
            assert saving_decision.result(timeout=5) == opened[0]
    assert approval.future.result(timeout=5) == {"decision": "decline" if save_fails else "accept"}
    assert closed == [ApprovalDecision.approve_once]


def test_late_answer_expires_before_the_timer_callback_runs(monkeypatch) -> None:
    now = 0.0
    monkeypatch.setattr("cowork.coding.approvals.monotonic", lambda: now)
    opened, closed = [], []
    broker = ApprovalBroker(lambda _session, pending: opened.append(pending), lambda *args: closed.append(args), lambda _: [])
    approval = broker.begin_request("task", "permission/request", {})
    now = 3600.0
    with pytest.raises(KeyError, match="no longer pending"):
        broker.resolve("task", opened[0].id, ApprovalDecision.approve_once)
    assert approval.future.result(timeout=5) == {"decision": "decline"}
    assert closed == [("task", opened[0], "expired", None)]


def test_unwritable_expiry_still_declines_and_releases_its_waiter():
    opened, attempted = [], []

    def fail_close(_session, _pending, outcome, grant):
        attempted.append((outcome, grant))
        raise OSError("disk unavailable")

    broker = ApprovalBroker(lambda _, pending: opened.append(pending), fail_close, lambda _: [], timeout=0)
    handle = broker.begin_request("task", "permission/request", {})
    assert handle.future.result(timeout=5) == {"decision": "decline"}
    assert attempted == [("expired", None)]
    assert not broker._waiters
    with pytest.raises(KeyError, match="no longer pending"):
        broker.resolve("task", opened[0].id, ApprovalDecision.approve_session)


def test_peer_withdrawal_marks_approval_unanswerable_before_cleanup():
    opened, outcomes = [], []
    withdrawn = threading.Event()
    broker = ApprovalBroker(
        lambda _, pending: opened.append(pending),
        lambda _session, _pending, outcome, grant: outcomes.append((outcome, grant)),
        lambda _: [],
    )
    handle = broker.begin_request("task", "permission/request", {}, withdrawn=withdrawn)
    withdrawn.set()
    with pytest.raises(KeyError, match="no longer pending"):
        broker.resolve("task", opened[0].id, ApprovalDecision.approve_once)
    handle.withdraw()
    assert handle.future.result(timeout=1) == {"decision": "decline"}
    assert outcomes == [("withdrawn", None)]


def test_abandon_on_closed_connection_cannot_cancel_a_new_approval() -> None:
    opened, closed = [], []
    broker = ApprovalBroker(lambda _session, pending: opened.append(pending), lambda *args: closed.append(args), lambda _: [])
    first = broker.begin_request("task", "permission/request", {})
    first.abandon()
    assert first.future.result(timeout=5) == {"decision": "decline"}
    second = broker.begin_request("task", "permission/request", {})
    first.abandon()
    first.withdraw()
    assert not second.future.done()
    broker.resolve("task", opened[1].id, ApprovalDecision.approve_once)
    assert second.future.result(timeout=5) == {"decision": "accept"}
    assert [close[2] for close in closed] == ["withdrawn", ApprovalDecision.approve_once]


def test_overlapping_requests_share_no_permission_and_leave_no_deadline_thread():
    opened, closed = [], []
    broker = ApprovalBroker(lambda _session, pending: opened.append(pending), lambda *args: closed.append(args), lambda _: [])
    first = broker.begin_request("task", "permission/request", {})
    timer = broker._waiters["task"].timer
    try:
        for _ in range(20):
            extra = broker.begin_request("task", "permission/request", {})
            assert extra.future.done() and extra.future.result() == {"decision": "decline"}
        assert len(opened) == 1
    finally:
        first.abandon()
    timer.join(timeout=1)
    assert not timer.is_alive()
    assert not broker._waiters
    assert len(closed) == 1 and first.future.result() == {"decision": "decline"}


DECLINED, ACCEPTED = {"decision": "decline"}, {"decision": "accept"}
ONE, TWO = (SITE_METHOD, {"site": "one.net"}), (SITE_METHOD, {"site": "two.net"})
COMMAND, OTHER_COMMAND = (COMMAND_METHOD, {"command": "make"}), (COMMAND_METHOD, {"command": "make test"})


def recording_broker(**options):
    """A broker with what it opened, by the words on the card, and what it closed, by the outcome."""
    opened, closed = [], []
    grants = options.pop("grants", [])
    broker = ApprovalBroker(
        lambda _task, pending: opened.append(pending),
        lambda _task, pending, outcome, grant: closed.append((pending.id, outcome, grant)),
        lambda _task: grants, **options,
    )
    return broker, opened, closed


@pytest.mark.parametrize(("first", "second"), [(ONE, COMMAND), (COMMAND, ONE), (ONE, TWO)])
def test_a_request_that_meets_a_site_card_waits_its_turn_without_holding_its_caller(first, second) -> None:
    broker, opened, closed = recording_broker()
    ahead = broker.begin_request("task", *first)
    # This returns while the first card is open: the caller is the engine's input worker, or its only reader.
    behind = broker.begin_request("task", *second)
    assert len(opened) == 1 and not behind.future.done()
    assert broker.is_waiting(session_id="task", approval_id=opened[0].id)

    broker.resolve("task", opened[0].id, ApprovalDecision.deny)
    assert ahead.future.result(timeout=1) == DECLINED
    assert len(opened) == 2 and opened[1].method == second[0] and not behind.future.done()
    broker.resolve("task", opened[1].id, ApprovalDecision.approve_once)
    assert behind.future.result(timeout=1) == ACCEPTED
    assert [outcome for _, outcome, _ in closed] == [ApprovalDecision.deny, ApprovalDecision.approve_once]
    assert not broker._waiters and not broker._lines


def test_requests_open_in_the_order_they_came_and_none_is_refused_unseen() -> None:
    broker, opened, _ = recording_broker()
    requests = [broker.begin_request("task", *each) for each in (COMMAND, ONE, OTHER_COMMAND, TWO)]
    for turn, request in enumerate(requests):
        assert len(opened) == turn + 1
        broker.resolve("task", opened[turn].id, ApprovalDecision.approve_once)
        assert request.future.result(timeout=1) == ACCEPTED
    assert [pending.detail.split(".")[0] for pending in opened] == [
        "make", "A command wants to connect to one", "make test", "A command wants to connect to two",
    ]


def test_another_tasks_site_card_holds_nothing_up() -> None:
    broker, opened, _ = recording_broker()
    broker.begin_request("task", *ONE)
    broker.begin_request("another-task", *COMMAND)
    assert len(opened) == 2


@pytest.mark.parametrize(("close", "outcome"), [
    (lambda broker: broker.cancel_session("task"), "cancelled"),
    (lambda broker: broker.cancel_session("task", shutdown=True), "withdrawn"),
    (lambda broker: broker.end_turn("task"), "withdrawn"),
])
def test_closing_a_task_settles_its_line_and_shows_none_of_it(close, outcome) -> None:
    broker, opened, closed = recording_broker()
    requests = [broker.begin_request("task", *each) for each in (ONE, COMMAND, TWO)]
    close(broker)
    assert [request.future.result(timeout=1) for request in requests] == [DECLINED] * 3
    # Only the card that was shown has a close to record.
    assert len(opened) == 1 and closed == [(opened[0].id, outcome, None)]
    assert not broker._waiters and not broker._lines


def test_a_long_line_settles_at_once() -> None:
    broker, opened, _ = recording_broker()
    requests = [broker.begin_request("task", SITE_METHOD, {"site": f"{number}.net"}) for number in range(3_000)]
    broker.cancel_session("task")
    assert all(request.future.result(timeout=1) == DECLINED for request in requests) and len(opened) == 1


def test_a_request_withdrawn_in_the_line_never_shows_its_card() -> None:
    broker, opened, closed = recording_broker()
    broker.begin_request("task", *ONE)
    called_off, marked = broker.begin_request("task", *COMMAND), threading.Event()
    late = broker.begin_request("task", *OTHER_COMMAND, withdrawn=marked)
    last = broker.begin_request("task", *TWO)
    called_off.withdraw()
    assert called_off.future.result(timeout=1) == DECLINED
    # The engine's reader sets this mark before its worker can withdraw the request.
    marked.set()
    broker.resolve("task", opened[0].id, ApprovalDecision.approve_once)
    assert late.future.result(timeout=1) == DECLINED
    assert [pending.session_rule for pending in opened] == ["one.net", "two.net"] and len(closed) == 1
    late.withdraw()
    assert not last.future.done()


def test_allowing_a_site_for_the_task_answers_the_same_site_in_the_line() -> None:
    grants: list[str] = []
    broker, opened, _ = recording_broker(grants=grants)
    broker.begin_request("task", *COMMAND)
    same = broker.begin_request("task", *ONE)
    other = broker.begin_request("task", *TWO)
    grants.append(SiteRule("one.net").grant)
    # A remembered site needs no card, so a new request for it doesn't wait for one.
    assert broker.begin_request("task", *ONE).future.result(timeout=1) == ACCEPTED
    broker.resolve("task", opened[0].id, ApprovalDecision.deny)
    assert same.future.result(timeout=1) == ACCEPTED
    assert opened[-1].session_rule == "two.net" and not other.future.done()


def test_stop_declines_the_next_in_line_before_its_card_opens() -> None:
    stopping = False
    broker, opened, _ = recording_broker(is_stopping=lambda _task: stopping)
    broker.begin_request("task", *ONE)
    behind = broker.begin_request("task", *COMMAND)
    stopping = True
    broker.resolve("task", opened[0].id, ApprovalDecision.approve_once)
    assert behind.future.result(timeout=1) == DECLINED and len(opened) == 1


def test_a_card_that_cannot_open_in_its_turn_fails_its_own_request_only() -> None:
    opened = []

    def open_card(_task, pending) -> None:
        if pending.detail == "make":
            raise OSError("disk unavailable")
        opened.append(pending)

    broker = ApprovalBroker(open_card, lambda *_: None, lambda _task: [])
    first = broker.begin_request("task", *ONE)
    broken, last = broker.begin_request("task", *COMMAND), broker.begin_request("task", *TWO)
    assert broker.resolve("task", opened[0].id, ApprovalDecision.approve_once) == opened[0]
    assert first.future.result(timeout=1) == ACCEPTED
    with pytest.raises(OSError, match="disk unavailable"):
        broken.future.result(timeout=1)
    assert opened[-1].session_rule == "two.net" and not last.future.done()


def test_a_close_that_cannot_be_saved_still_opens_the_next_card() -> None:
    opened = []

    def fail_close(*_args) -> None:
        raise OSError("disk unavailable")

    broker = ApprovalBroker(lambda _task, pending: opened.append(pending), fail_close, lambda _task: [])
    broker.begin_request("task", *ONE)
    broker.begin_request("task", *COMMAND)
    with pytest.raises(OSError, match="disk unavailable"):
        broker.resolve("task", opened[0].id, ApprovalDecision.approve_once)
    assert [pending.method for pending in opened] == [SITE_METHOD, COMMAND_METHOD]


def test_the_next_card_opens_only_after_the_last_ones_close_is_saved() -> None:
    order = []
    broker = ApprovalBroker(
        lambda _task, pending: order.append(("open", pending.method)),
        lambda _task, pending, *_: order.append(("close", pending.method)), lambda _task: [],
    )
    broker.begin_request("task", *ONE)
    broker.begin_request("task", *COMMAND)
    broker.cancel_session("another-task")
    broker.resolve("task", broker._waiters["task"].pending.id, ApprovalDecision.deny)
    assert order == [("open", SITE_METHOD), ("close", SITE_METHOD), ("open", COMMAND_METHOD)]


def test_a_requests_hour_starts_when_its_card_opens(monkeypatch) -> None:
    now = 0.0
    monkeypatch.setattr("cowork.coding.approvals.monotonic", lambda: now)
    broker, opened, _ = recording_broker()
    broker.begin_request("task", *ONE)
    behind = broker.begin_request("task", *COMMAND)
    now = 3_500.0
    broker.resolve("task", opened[0].id, ApprovalDecision.approve_once)
    now = 7_000.0
    broker.resolve("task", opened[1].id, ApprovalDecision.approve_once)
    assert behind.future.result(timeout=1) == ACCEPTED


def test_site_and_command_requests_from_many_threads_each_get_a_card() -> None:
    broker, opened, closed = recording_broker()
    calls = [(SITE_METHOD, {"site": f"{number}.net"}) if number % 2 else COMMAND for number in range(1, 41)]
    first = broker.begin_request("task", *ONE)
    with ThreadPoolExecutor(max_workers=len(calls)) as executor:
        answers = [executor.submit(broker.request, "task", *call) for call in calls]
        deadline = time.monotonic() + 10
        while len(broker._lines.get("task", ())) < len(calls) and time.monotonic() < deadline:
            time.sleep(0.001)
        for turn in range(len(calls) + 1):
            broker.resolve("task", opened[turn].id, ApprovalDecision.approve_once)
        assert [answer.result(timeout=5) for answer in answers] == [ACCEPTED] * len(calls)
    assert first.future.result(timeout=1) == ACCEPTED and len(closed) == len(opened) == len(calls) + 1
