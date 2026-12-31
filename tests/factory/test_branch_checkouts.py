"""The branch step's Git across a work item's repositories: which failures its refusal names, what runs at once, and
what its words may show. Real repositories on disk; a test that needs a slow or refusing remote wraps the Git runner."""

from __future__ import annotations

import hashlib
import subprocess
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import psutil
import pytest
from sqlmodel import select

from cowork.coding.project_models import RepositoryResource
from cowork.coding.workspace import GitRunner, WorkspaceError
from cowork.factory import checkout_threads, work_item_branch
from cowork.factory.models import FactoryWorkItemRepositoryRow
from cowork.factory.work_item_branch import GIT_TIMED_OUT, REMOTE_TIMED_OUT, _shown
from cowork.factory.work_item_contracts import RepositorySelection, WorkItemPatch
from cowork.factory.work_items import patch_work_item
from cowork.factory.worktrees import GIT_FAILURE_MAX_CHARS
from cowork.factory.write_path import write_transaction
from tests.factory.test_pr_fix_branch import HEAD, pr_item, push_pr_commit
from tests.factory.test_work_item_branch import DESKTOP_ENV, Repository, api, branch_name, git, local_branches  # noqa: F401

NAMES = ("first", "second", "third")


def _dead(repository: Repository) -> None:
    git(repository.checkout, "remote", "set-url", "origin", str(repository.remote.parent / "absent.git"))


def _wrap_git(monkeypatch, around: Callable[[Path, tuple[str, ...], Callable[[], subprocess.CompletedProcess]], object]) -> None:
    """Run every Git command through ``around``, which gets its checkout, its arguments and the real run."""
    run = GitRunner.run
    monkeypatch.setattr(GitRunner, "run", lambda self, cwd, *args, **options: around(
        Path(cwd), args, lambda: run(self, cwd, *args, **options),
    ))


def _failures(response) -> list[tuple[str, str]]:
    assert (response.status_code, response.json()["error"]) == (503, "git_failed"), response.text
    return [(failure["resource_id"], failure["repo"]) for failure in response.json()["failures"]]


def test_every_dead_remote_is_named_in_work_item_order_and_nothing_is_fetched(api, monkeypatch):  # noqa: F811
    repositories = [api.repository(name) for name in NAMES]
    _dead(repositories[0])
    _dead(repositories[2])
    item = api.work_item()
    commands = []
    _wrap_git(monkeypatch, lambda cwd, args, run: (commands.append(args[0]), run())[1])

    failed = api.create(item)

    assert _failures(failed) == [("first", "example/first"), ("third", "example/third")]
    assert all(failure["git"] for failure in failed.json()["failures"])
    assert "fetch" not in commands and "update-ref" not in commands
    assert all(branch_name(item) not in local_branches(repository.checkout) for repository in repositories)
    assert api.item(item).branch is None


def test_every_base_that_cannot_be_fetched_is_named_after_the_others_finish_and_no_branch_is_made(api, monkeypatch):  # noqa: F811
    repositories = [api.repository(name) for name in NAMES]
    for repository in (repositories[0], repositories[2]):
        git(repository.seed, "push", "-q", "origin", ":staging")
    tip = repositories[1].advance_remote_staging()
    item = api.work_item()

    failed = api.create(item)

    assert _failures(failed) == [("first", "example/first"), ("third", "example/third")]
    # The fetch that worked ran to its end, and still made no branch.
    assert git(repositories[1].checkout, "rev-parse", "origin/staging") == tip
    assert all(branch_name(item) not in local_branches(repository.checkout) for repository in repositories)
    assert api.item(item).branch is None


@pytest.mark.parametrize("command", ["ls-remote", "fetch"])
def test_a_slow_remote_does_not_hold_up_another(api, monkeypatch, command):  # noqa: F811
    slow, quick = api.repository("slow"), api.repository("quick")
    item = api.work_item()
    quick_answered = threading.Event()
    waited = []

    def around(cwd, args, run):
        if args[0] != command:
            return run()
        if cwd == slow.checkout:
            # The slow remote answers only once the quick one has, which never happens while they take turns.
            waited.append(quick_answered.wait(timeout=20))
            return run()
        answer = run()
        quick_answered.set()
        return answer

    _wrap_git(monkeypatch, around)
    created = api.create(item)

    assert created.status_code == 200, created.text
    assert waited == [True]
    assert [repository["resource_id"] for repository in created.json()["repositories"]] == ["slow", "quick"]
    assert branch_name(item) in local_branches(quick.checkout)


def test_two_repositories_on_one_checkout_never_run_git_at_once(  # noqa: F811
    api, add_work_item_project_resources, monkeypatch,  # noqa: F811
):
    server = api.repository("server")
    add_work_item_project_resources(RepositoryResource(
        id="mirror", name="mirror", source_url="https://github.com/example/mirror", local_path=str(server.checkout),
        default_branch="main",
    ))
    item = api.work_item()
    busy = threading.Lock()
    commands, overlapped = [], []

    def around(cwd, args, run):
        commands.append(args[0])
        if not busy.acquire(blocking=False):
            overlapped.append(args[0])
            return run()
        try:
            return run()
        finally:
            busy.release()

    _wrap_git(monkeypatch, around)
    created = api.create(item)

    # The branch made for the first repository, at the newer base of the two, is the second one's as well.
    assert created.status_code == 200, created.text
    assert [repository.resource_id for repository in api.item(item).repositories if repository.branch_created_at] == [
        "server", "mirror"]
    assert commands.count("ls-remote") == 2 and commands.count("fetch") == 2 and commands.count("update-ref") == 1
    assert overlapped == []


@pytest.mark.parametrize("hangs", [False, True], ids=["another-line", "git-hangs"])
def test_a_second_repository_on_a_checkout_whose_branch_does_not_fit_its_base_is_named(  # noqa: F811
    api, add_work_item_project_resources, monkeypatch, hangs,  # noqa: F811
):
    server = api.repository("server")
    server.advance_remote_staging()
    git(server.seed, "checkout", "-q", "main")
    git(server.seed, "commit", "-q", "--allow-empty", "-m", "a commit staging lacks")
    git(server.seed, "push", "-q", "origin", "main")
    add_work_item_project_resources(RepositoryResource(
        id="mirror", name="mirror", source_url="https://github.com/example/mirror", local_path=str(server.checkout),
        default_branch="main",
    ))
    item = api.work_item()

    def around(cwd, args, run):
        if hangs and args[0] == "merge-base":
            error = subprocess.TimeoutExpired(["git", *args], 20)
            raise WorkspaceError(f"Git could not run: {error}") from error
        return run()

    _wrap_git(monkeypatch, around)
    failed = api.create(item)

    assert _failures(failed) == [("mirror", "example/mirror")]
    words = failed.json()["failures"][0]["git"]
    assert words == GIT_TIMED_OUT if hangs else "cannot lock ref" in words
    assert [repository.resource_id for repository in api.item(item).repositories if repository.branch_created_at] == [
        "server"]


def test_a_branch_someone_else_makes_during_the_fetch_is_never_taken_as_the_work_items(api, monkeypatch):  # noqa: F811
    """It stands where the Start's own branch would, and only the Start's own serves another repository there."""
    server = api.repository("server")
    item = api.work_item()
    name = branch_name(item)

    def around(cwd, args, run):
        answer = run()
        if args[0] == "fetch":
            git(server.checkout, "update-ref", f"refs/heads/{name}", "refs/remotes/origin/staging")
        return answer

    _wrap_git(monkeypatch, around)
    failed = api.create(item)

    assert _failures(failed) == [("server", "example/server")]
    assert "cannot lock ref" in failed.json()["failures"][0]["git"]
    assert name in local_branches(server.checkout)
    assert api.item(item).branch is None
    assert not any(repository.branch_created_at for repository in api.item(item).repositories)


@pytest.mark.parametrize("command", ["ls-remote", "fetch"])
def test_a_check_and_a_fetch_ask_a_few_checkouts_at_a_time(api, monkeypatch, command):  # noqa: F811
    """One host that all the remotes share can refuse the calls past its limit."""
    monkeypatch.setattr(work_item_branch, "CHECKOUTS_AT_ONCE", 2)
    for name in NAMES:
        api.repository(name)
    item = api.work_item()
    asking, most = [], []
    two_ask, third_asks = threading.Event(), threading.Event()

    def around(cwd, args, run):
        if args[0] != command:
            return run()
        asking.append(cwd)
        most.append(len(asking))
        if len(asking) == 2:
            two_ask.set()
        if len(asking) == 3:
            third_asks.set()
        # The first two stay on their calls for as long as a third one could take to join them.
        two_ask.wait(timeout=20)
        third_asks.wait(timeout=0.5)
        try:
            return run()
        finally:
            asking.remove(cwd)

    _wrap_git(monkeypatch, around)
    assert api.create(item).status_code == 200
    assert max(most) == 2


def test_two_starts_at_once_share_one_limit_of_calls_to_remotes(api, monkeypatch):  # noqa: F811
    """One host can serve the remotes of both, so the second Start adds no calls past the limit."""
    monkeypatch.setattr(work_item_branch, "_remote_calls", threading.BoundedSemaphore(2))
    items = []
    for names in (("first", "second"), ("third", "fourth")):
        for name in names:
            api.repository(name)
        items.append(api.work_item())
        patch_work_item(db_uri=api.db_uri, owner_user_id="owner", work_item_id=items[-1], patch=WorkItemPatch(
            repositories=[RepositorySelection(resource_id=name) for name in names],
        ))
    asks = [api.ask(item) for item in items]
    counting = threading.Lock()
    asking, most, askers = 0, {"ls-remote": 0, "fetch": 0}, set()
    past_the_limit = threading.Event()

    def around(cwd, args, run):
        nonlocal asking
        if args[0] not in most:
            return run()
        with counting:
            asking += 1
            askers.add(cwd.name)
            most[args[0]] = max(most[args[0]], asking)
            if asking > 2:
                past_the_limit.set()
        # Each call stays for as long as one past the limit could take to join it.
        past_the_limit.wait(timeout=0.5)
        try:
            return run()
        finally:
            with counting:
                asking -= 1

    _wrap_git(monkeypatch, around)
    with ThreadPoolExecutor(max_workers=2) as starts:
        created = list(starts.map(lambda start: api.create(start[0], ask_id=start[1]), zip(items, asks, strict=True)))

    assert [response.status_code for response in created] == [200, 200], [response.text for response in created]
    assert askers == {"first", "second", "third", "fourth"}
    assert most == {"ls-remote": 2, "fetch": 2}


@pytest.mark.parametrize("command", ["ls-remote", "fetch"])
def test_the_remotes_that_a_shared_host_refused_are_asked_again_one_at_a_time(api, monkeypatch, command):  # noqa: F811
    """A host that takes one call at a time refuses the others however often they ask it together."""
    repositories = [api.repository(name) for name in NAMES]
    item = api.work_item()
    host = threading.Lock()
    asked, refused = [], []
    all_ask = threading.Barrier(len(NAMES))

    def around(cwd, args, run):
        if args[0] != command:
            return run()
        if cwd.name not in asked:
            asked.append(cwd.name)
            all_ask.wait(timeout=20)
        if not host.acquire(blocking=False):
            refused.append(cwd.name)
            return subprocess.CompletedProcess(args, 128, "", "Connection closed by remote host")
        try:
            time.sleep(0.3)
            return run()
        finally:
            host.release()

    _wrap_git(monkeypatch, around)
    created = api.create(item)

    assert created.status_code == 200, created.text
    assert len(refused) == len(NAMES) - 1
    assert all(branch_name(item) in local_branches(repository.checkout) for repository in repositories)


def test_dead_remotes_are_asked_again_only_until_the_second_asks_failed_for_long_enough(api, monkeypatch):  # noqa: F811
    """They go one at a time, so each dead remote would add its own wait to the check."""
    monkeypatch.setattr(checkout_threads, "SECOND_ASKS_FAIL_FOR", 0.2)
    for name in NAMES:
        api.repository(name)
    item = api.work_item()
    asked = []

    def around(cwd, args, run):
        if args[0] != "ls-remote":
            return run()
        asked.append(cwd.name)
        if asked.count(cwd.name) == 2:
            time.sleep(0.3)
        return subprocess.CompletedProcess(args, 128, "", f"{cwd.name}, ask {asked.count(cwd.name)}")

    _wrap_git(monkeypatch, around)
    failed = api.create(item)

    # Every refusal is still named, in the words of its first ask.
    assert [failure["git"] for failure in failed.json()["failures"]] == [f"{name}, ask 1" for name in NAMES]
    assert len(asked) == len(NAMES) + 1


@pytest.mark.parametrize("command", ["ls-remote", "fetch"])
def test_a_remote_that_hangs_ends_with_the_helpers_git_started(api, monkeypatch, command, tmp_path):  # noqa: F811
    """A helper that Git leaves behind keeps Git's output open, and on Windows the Start would wait for it."""
    server = api.repository("server")
    item = api.work_item()
    pids, script = tmp_path / "pids", tmp_path / "upload-pack"
    # The check asks first, and a fetch asks second.
    script.write_text(
        f"#!/bin/sh\necho $$ >> '{pids}'\n"
        f"[ $(wc -l < '{pids}') -lt {1 if command == 'ls-remote' else 2} ] && exec git upload-pack \"$@\"\n"
        "sleep 30\n",
    )
    script.chmod(0o755)
    git(server.checkout, "config", "remote.origin.uploadpack", f"'{script}'")
    run_git = GitRunner.run
    monkeypatch.setattr(GitRunner, "run", lambda self, cwd, *args, **options: run_git(
        self, cwd, *args, **{**options, "timeout": 3},
    ))
    failed = api.create(item)

    helper = int(pids.read_text().split()[-1])
    left = psutil.pid_exists(helper) and psutil.Process(helper).status() != psutil.STATUS_ZOMBIE
    if left:
        for process in [*psutil.Process(helper).children(recursive=True), psutil.Process(helper)]:
            process.kill()
    assert [failure["git"] for failure in failed.json()["failures"]] == [REMOTE_TIMED_OUT]
    assert not left
    run = api.http.get(f"/api/v1/factory/work-items/{item}/branch-run").json()["run"]
    assert (run["running"], [repository["phase"] for repository in run["repositories"]]) == (False, ["failed"])


def test_two_repositories_on_linked_worktrees_of_one_clone_take_turns_and_share_the_branch(  # noqa: F811
    api, add_work_item_project_resources, monkeypatch, tmp_path,  # noqa: F811
):
    """Their checkouts are two folders with one set of branches."""
    server = api.repository("server")
    linked = tmp_path / "linked"
    git(server.checkout, "worktree", "add", "-q", "--detach", str(linked))
    add_work_item_project_resources(RepositoryResource(
        id="mirror", name="mirror", source_url="https://github.com/example/mirror", local_path=str(linked),
        default_branch="staging",
    ))
    item = api.work_item()
    busy = threading.Lock()
    commands, overlapped = [], []

    def around(cwd, args, run):
        commands.append(args[0])
        if not busy.acquire(blocking=False):
            overlapped.append(args[0])
            return run()
        try:
            return run()
        finally:
            busy.release()

    _wrap_git(monkeypatch, around)
    created = api.create(item)

    assert created.status_code == 200, created.text
    assert [repository.resource_id for repository in api.item(item).repositories if repository.branch_created_at] == [
        "server", "mirror"]
    assert commands.count("update-ref") == 1 and overlapped == []


@pytest.mark.parametrize("refusals", [1, 2])
def test_a_remote_that_refuses_the_check_is_asked_once_more(api, monkeypatch, refusals):  # noqa: F811
    api.repository("server")
    asked = []

    def around(cwd, args, run):
        if args[0] == "ls-remote":
            asked.append(args)
            if len(asked) <= refusals:
                return subprocess.CompletedProcess(args, 128, "", "Connection closed by remote host")
        return run()

    _wrap_git(monkeypatch, around)
    [repository] = api.check(api.work_item()).json()["repositories"]

    assert len(asked) == 2
    assert repository["state"] == ("free" if refusals == 1 else "unreachable")


@pytest.mark.parametrize("refusals", [1, 2])
def test_a_remote_that_refuses_a_fetch_is_asked_once_more(api, monkeypatch, refusals):  # noqa: F811
    """The bases are fetched at once, so a remote can refuse one of the connections for a moment."""
    repositories = [api.repository(name) for name in NAMES]
    item = api.work_item()
    asked = []

    def around(cwd, args, run):
        if args[0] == "fetch" and cwd == repositories[1].checkout:
            asked.append(args)
            if len(asked) <= refusals:
                return subprocess.CompletedProcess(args, 128, "", "Connection closed by remote host")
        return run()

    _wrap_git(monkeypatch, around)
    created = api.create(item)

    assert len(asked) == 2
    if refusals == 1:
        assert created.status_code == 200, created.text
        assert all(branch_name(item) in local_branches(repository.checkout) for repository in repositories)
    else:
        assert _failures(created) == [("second", "example/second")]
        assert all(branch_name(item) not in local_branches(repository.checkout) for repository in repositories)


@pytest.mark.parametrize(("command", "words"), [
    ("ls-remote", REMOTE_TIMED_OUT), ("fetch", REMOTE_TIMED_OUT), ("for-each-ref", GIT_TIMED_OUT),
])
def test_a_git_command_that_runs_out_of_time_shows_no_command_line_and_is_not_asked_again(  # noqa: F811
    api, monkeypatch, command, words,  # noqa: F811
):
    api.repository("server")
    item = api.work_item()
    asked = []

    def around(cwd, args, run):
        if args[0] != command:
            return run()
        asked.append(args)
        error = subprocess.TimeoutExpired(["git", *args], 20)
        raise WorkspaceError(f"Git could not run: {error}") from error

    _wrap_git(monkeypatch, around)
    failed = api.create(item)

    assert _failures(failed) == [("server", "example/server")]
    assert [failure["git"] for failure in failed.json()["failures"]] == [words]
    assert len(asked) == 1


def test_a_git_that_cannot_run_keeps_its_own_words(api, monkeypatch):  # noqa: F811
    api.repository("server")
    item = api.work_item()

    def around(cwd, args, run):
        if args[0] == "ls-remote":
            raise WorkspaceError("Git could not run: no such program")
        return run()

    _wrap_git(monkeypatch, around)
    assert [failure["git"] for failure in api.create(item).json()["failures"]] == ["Git could not run: no such program"]


@pytest.mark.parametrize("command", ["ls-remote", "fetch"])
@pytest.mark.parametrize("remote", [
    "https://jdoe:hunter2-secret@github.com", "https://hunter2-secret@github.com",
    "ssh://jdoe:hunter2-secret@github.com",
], ids=["password", "bare-token", "ssh-password"])
def test_gits_words_never_show_a_credential_of_the_remotes_url(api, monkeypatch, command, remote):  # noqa: F811
    api.repository("server")
    item = api.work_item()

    def around(cwd, args, run):
        if args[0] != command:
            return run()
        return subprocess.CompletedProcess(
            args, 128, "", f"fatal: could not read Password for '{remote}': terminal prompts disabled",
        )

    _wrap_git(monkeypatch, around)
    if command == "ls-remote":
        [repository] = api.check(item).json()["repositories"]
        assert "hunter2" not in repository["git"] and "github.com" in repository["git"]
    [failure] = api.create(item).json()["failures"]
    assert "hunter2" not in failure["git"] and "github.com" in failure["git"]


@pytest.mark.parametrize("setting", ["remote.origin.url", "url.{}.insteadOf"], ids=["remote", "instead-of"])
@pytest.mark.parametrize(("url", "words", "shown"), [
    ("ssh://jdoe:hunter2-secret@example.com/server",
     "jdoe:hunter2-secret@example.com: Permission denied (publickey).\nfatal: Could not read from remote repository.",
     "[redacted]@example.com: Permission denied (publickey).\nfatal: Could not read from remote repository."),
    ("ssh://jdoe:hunter2%21secret@example.com:2222/server",
     "jdoe:hunter2!secret@example.com: Permission denied (publickey).", "[redacted]@example.com: Permission denied (publickey)."),
    ("https://jdoe:hunter2/secret@example.com/server",
     "fatal: unable to access 'https://jdoe:hunter2/secret@example.com/server/': URL rejected: Port number was not a decimal number",
     "fatal: unable to access 'https://[redacted]@example.com/server/': URL rejected: Port number was not a decimal number"),
    ("https://jdoe:2468/secret@example.com/server",
     "fatal: unable to access 'https://jdoe:2468/secret@example.com/server/': Could not resolve host: jdoe",
     "fatal: unable to access 'https://[redacted]@example.com/server/': Could not resolve host: jdoe"),
], ids=["ssh", "ssh-encoded", "raw-slash", "digits-and-a-raw-slash"])
def test_gits_words_never_show_a_password_that_stands_outside_a_url_git_can_read(  # noqa: F811
    api, monkeypatch, setting, url, words, shown,  # noqa: F811
):
    repository = api.repository("server")
    item = api.work_item()
    git(repository.checkout, "config", setting.format(url), url if setting == "remote.origin.url" else "work:")

    def around(cwd, args, run):
        return subprocess.CompletedProcess(args, 128, "", words) if args[0] == "ls-remote" else run()

    _wrap_git(monkeypatch, around)
    assert [checked["git"] for checked in api.check(item).json()["repositories"]] == [shown]
    assert [failure["git"] for failure in api.create(item).json()["failures"]] == [shown]


@pytest.mark.parametrize("password", ["hunter2", "'hunter2 secret'", '"hunter2 secret"'], ids=["bare", "quoted", "double-quoted"])
def test_gits_words_never_show_the_password_of_sshpass(api, password):  # noqa: F811
    repository = api.repository("server")
    git(repository.checkout, "remote", "set-url", "origin", "ssh://jdoe@example.invalid/server")
    environment = {**DESKTOP_ENV, "GIT_SSH_COMMAND": f"sshpass-absent; sshpass -p {password} absent-ssh"}
    [checked] = api.check(api.work_item(), environment=environment).json()["repositories"]
    assert "sshpass -p [redacted] absent-ssh" in checked["git"] and "hunter2" not in checked["git"]


SSO_LINK = "https://github.com/orgs/example/sso?authorization_request=AXB12x34"


@pytest.mark.parametrize(("words", "shown"), [
    ("sshpass -v -p hunter2 ssh: not found", "sshpass -v -p [redacted] ssh: not found"),
    ("sshpass -vp hunter2 ssh: not found", "sshpass -vp [redacted] ssh: not found"),
    ("sshpass -phunter2 ssh: not found", "sshpass -p[redacted] ssh: not found"),
    ("sshpass -P 'pass word:' -p hunter2 ssh: not found", "sshpass -P 'pass word:' -p [redacted] ssh: not found"),
    ("SSHPASS=hunter2 sshpass -e ssh: not found", "SSHPASS=[redacted] sshpass -e ssh: not found"),
    ("SSHPASS='hunter2 secret'; sshpass -e ssh", "SSHPASS=[redacted]; sshpass -e ssh"),
    (r"sshpass -p 'hunter2'\''secret' ssh", "sshpass -p [redacted] ssh"),
    (r'sshpass -p "hunter2\"secret" ssh', "sshpass -p [redacted] ssh"),
    (r"sshpass -p hunter2\ secret ssh", "sshpass -p [redacted] ssh"),
    ("sshpass -p 'hunter2 secret ssh: Unterminated quoted string\nfatal: no", "sshpass -p [redacted]\nfatal: no"),
    ("sshpass -p hunter2'secret ssh: Unterminated quoted string\nfatal: no", "sshpass -p [redacted]\nfatal: no"),
])
def test_every_way_to_give_sshpass_its_password_is_removed(words, shown):
    assert _shown(words) == shown


@pytest.mark.timeout(20)
@pytest.mark.parametrize("words", [
    "sshpass" + " -P 'a" * 4000, "sshpass" + " -v" * 20000, "sshpass -" + "v" * 40000, "SSHPASS=" + "'a" * 20000,
    "sshpass -P '" * 20000,
], ids=["quotes-that-never-close", "options", "letters", "quotes-in-a-word", "commands"])
def test_long_words_from_git_are_read_at_once(words):
    """The words are a remote's too, and a Start waits while they are read."""
    begun = time.monotonic()
    _shown(words)
    assert time.monotonic() - begun < 5


@pytest.mark.parametrize("words", [
    "sshpass -e ssh -p 2222 git@example.com: Permission denied (publickey).",
    "sshpass -f /home/jdoe/pass ssh -p 2222: No such file or directory",
    "ssh -p 2222 git@example.com: Connection refused",
    "sshpass: command not found",
])
def test_the_port_that_sshpass_hands_to_ssh_stays(words):
    assert _shown(words) == words


@pytest.mark.parametrize(("url", "words", "shown"), [
    ("https://hunter2:x@github.com/example/server",
     f"fatal: unable to access 'https://hunter2:x@github.com/example/server/'\nTo fix it, visit {SSO_LINK} and try the next box.",
     f"fatal: unable to access 'https://[redacted]@github.com/example/server/'\nTo fix it, visit {SSO_LINK} and try the next box."),
    ("ssh://jdoe:x@example.com/server", "jdoe:x@example.com: Permission denied (publickey), next box: x.",
     "[redacted]@example.com: Permission denied (publickey), next box: [redacted]."),
    ("ssh://jdoe:!hunter2!@example.com/server", "Permission denied for jdoe!hunter2!now", "Permission denied for jdoe[redacted]now"),
    ("https://jdoe:hun[ter2@example.com/server", "fatal: bad URL 'https://jdoe:hun[ter2@example.com/server'",
     "fatal: bad URL 'https://[redacted]@example.com/server'"),
    ("https://jdoe:hun#ter2@example.com/server", "fatal: bad URL 'https://jdoe:hun#ter2@example.com/server'",
     "fatal: bad URL 'https://[redacted]@example.com/server'"),
    ("ssh://jdoe:hunter2@[2001:db8::1]:2222/server", "jdoe:hunter2@2001:db8::1: Permission denied (publickey).",
     "[redacted]@2001:db8::1: Permission denied (publickey)."),
], ids=["one-letter-and-a-link", "one-letter-ssh", "edges-that-are-no-letters", "bracket", "hash", "ipv6-host"])
def test_a_password_goes_only_where_it_stands_alone(url, words, shown):
    assert _shown(words, urls=[url]) == shown


@pytest.mark.parametrize(("url", "words"), [
    ("https://example.com:8443/server@v2", "fatal: unable to access 'https://example.com:8443/server@v2/': Could not resolve host: example.com"),
    ("https://example.com:8443/server@v2.1", "fatal: unable to access 'https://example.com:8443/server@v2.1/': Could not resolve host: example.com"),
    ("ssh://git@example.com/server", "git@example.com: Permission denied (publickey)."),
    ("ssh://[2001:db8::1]:2222/srv/server@example.com", "ssh: connect to host 2001:db8::1 port 2222: Connection refused"),
    ("ssh://git@[2001:db8::1]/server", "git@2001:db8::1: Permission denied (publickey)."),
], ids=["at-sign-in-the-path", "version-in-the-path", "user-alone", "ipv6-host", "user-at-an-ipv6-host"])
def test_gits_words_stay_whole_for_a_url_with_no_password(api, monkeypatch, url, words):  # noqa: F811
    repository = api.repository("server")
    git(repository.checkout, "remote", "set-url", "origin", url)
    _wrap_git(monkeypatch, lambda cwd, args, run: subprocess.CompletedProcess(args, 128, "", words) if args[0] == "ls-remote" else run())
    assert [failure["git"] for failure in api.create(api.work_item()).json()["failures"]] == [words]


def test_a_login_the_remote_refused_is_named_and_not_that_none_is_left(api, monkeypatch):  # noqa: F811
    """Git drops a refused login from its credential helper, so the second ask has none to send."""
    api.repository("server")
    refused = "remote: Invalid username or token.\nfatal: Authentication failed for 'https://github.com/example/server/'"
    answers = iter([refused, "fatal: could not read Username for 'https://github.com': terminal prompts disabled"])

    def around(cwd, args, run):
        return subprocess.CompletedProcess(args, 128, "", next(answers)) if args[0] == "ls-remote" else run()

    _wrap_git(monkeypatch, around)
    assert [failure["git"] for failure in api.create(api.work_item()).json()["failures"]] == [refused]
    assert next(answers, None) is None


def test_gits_words_keep_githubs_sign_on_link_whole(api, monkeypatch):  # noqa: F811
    api.repository("server")
    link = "https://github.com/orgs/example/sso?authorization_request=AB12CD34EF56"
    words = f"ERROR: The 'example' organization has enabled or enforced SAML SSO.\nTo access it, visit {link} and try again."

    def around(cwd, args, run):
        return subprocess.CompletedProcess(args, 128, "", words) if args[0] == "ls-remote" else run()

    _wrap_git(monkeypatch, around)
    [failure] = api.create(api.work_item()).json()["failures"]
    assert failure["git"] == words


def test_a_long_banner_before_the_url_never_cuts_its_credential_short_of_the_redaction(api, monkeypatch):  # noqa: F811
    api.repository("server")
    item = api.work_item()
    refusal = "fatal: unable to access 'https://jdoe:hunter2-secret@github.com/example/server/'"
    # The cap on Git's words falls inside the password.
    banner = "b" * (GIT_FAILURE_MAX_CHARS - refusal.index("-secret") - 1)

    def around(cwd, args, run):
        if args[0] == "ls-remote":
            return subprocess.CompletedProcess(args, 128, "", f"{banner}\n{refusal}")
        return run()

    _wrap_git(monkeypatch, around)
    [failure] = api.create(item).json()["failures"]
    assert "hunter2" not in failure["git"] and failure["git"].startswith(banner)
    assert len(failure["git"]) <= GIT_FAILURE_MAX_CHARS


def test_a_pr_branch_that_stops_answering_after_the_check_is_named(api, monkeypatch):  # noqa: F811
    server = api.repository("server")
    push_pr_commit(server, "fix one\n")
    item = pr_item(api)
    fetches = []

    def around(cwd, args, run):
        if args[0] == "fetch":
            fetches.append(args)
            # The check's fetch works, and then the start's fetch is refused both times it asks.
            if len(fetches) in (2, 3):
                return subprocess.CompletedProcess(args, 128, "", "Connection closed by remote host")
        return run()

    _wrap_git(monkeypatch, around)
    failed = api.create(item, flow_agent="review")

    assert _failures(failed) == [("server", "example/server")]
    assert HEAD not in local_branches(server.checkout)


@pytest.mark.parametrize(("command", "refused"), [("ls-remote", (2, 3)), ("fetch", (1, 2))])
def test_a_retired_branch_waits_for_its_remote_rather_than_start_again_at_the_base(  # noqa: F811
    api, monkeypatch, command, refused,  # noqa: F811
):
    """The branch's commits are only on the remote. A remote that doesn't answer for them, or doesn't send them, fails
    the start, which a retry then takes from the branch's tip."""
    server = api.repository("server")
    item = api.work_item()
    name = api.create(item).json()["branch"]
    tip = server.advance_remote_staging()
    server.push_remote_branch(name)
    git(server.checkout, "branch", "-D", name)
    with write_transaction(db_uri=api.db_uri) as session:
        row = session.exec(select(FactoryWorkItemRepositoryRow).where(
            FactoryWorkItemRepositoryRow.work_item_id == item,
        )).one()
        row.branch_retired_at = datetime.now(UTC)
        row.retired_remote = hashlib.sha256(f"{server.remote}\n".encode()).hexdigest()
        row.retired_remote_tip = tip
        session.add(row)
    asked = []

    def refuse_the_restart(cwd, args, run):
        if args[0] == command:
            asked.append(args)
            if len(asked) in refused:
                return subprocess.CompletedProcess(args, 128, "", "Connection closed by remote host")
        return run()

    _wrap_git(monkeypatch, refuse_the_restart)
    assert _failures(api.create(item)) == [("server", "example/server")]
    assert name not in local_branches(server.checkout) and len(asked) == refused[-1]
    assert api.create(item).status_code == 200
    assert git(server.checkout, "rev-parse", name) == tip
