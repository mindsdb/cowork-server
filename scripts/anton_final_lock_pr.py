"""Refresh the bot PR from the checked-out staging commit without repeated pushes, and merge a candidate one."""

from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import anton_final_lock as selection  # noqa: E402


# The release PR's check, in the PR pipeline. A required status check on main names the job.
CHECK_WORKFLOW = "dev-build-deploy.yml"
CHECK_JOB = "final-release-lock"
CHECK_STEP = "Require anton's newest final on the release PR"
# How long to wait for the release PR's run to finish before it can be rerun.
RUN_WAIT_ATTEMPTS = 40
RUN_WAIT_SECONDS = 60.0
# The only files a bump changes, and the only ones a candidate bump may change before the App merges it.
LOCK_PATHS = ("pyproject.toml", "uv.lock", "cowork/release-requirements.txt")
LOCK_FILES = set(LOCK_PATHS)
CONTRACT_PATH = "cowork/release-requirements.txt"
# The PR pipeline's aggregate check, from GitHub Actions; the ruleset's required checks are added to it.
PR_TESTS = "PR tests"
ACTIONS_APP = 15368
PASSED = {"success", "skipped", "neutral"}
# How long the merge waits for the candidate PR's checks, which take about ten minutes.
MERGE_WAIT_ATTEMPTS = 30
MERGE_WAIT_SECONDS = 60.0
# uv's index can lag PyPI's JSON by a few minutes after an upload, so the lock waits up to five.
LOCK_ATTEMPTS = 6
LOCK_WAIT_SECONDS = 60.0


class StagingMoved(RuntimeError):
    """The prepared lock no longer belongs to the current staging commit."""


def run(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def lock_blobs(commit: str) -> list[str]:
    """The lock files' blobs in `commit`, or in the index for an empty `commit`."""
    return [run("git", "rev-parse", f"{commit}:{path}") for path in LOCK_PATHS]


def prepare_commit(base: str, previous: str, title: str) -> bool:
    """Keep the proposal, and its CI, while it still applies to staging as built."""
    run("git", "add", "--", *LOCK_PATHS)
    tree = run("git", "write-tree")
    if previous:
        parent = run("git", "rev-parse", f"{previous}^")
        old_tree = run("git", "rev-parse", f"{previous}^{{tree}}")
        if parent == base and old_tree == tree:
            return False
        # Staging moved but left the lock files alone, so the same change still applies.
        if lock_blobs(previous) == lock_blobs("") and lock_blobs(parent) == lock_blobs(base):
            return False
    if tree == run("git", "rev-parse", f"{base}^{{tree}}"):
        raise RuntimeError("The relock produced no change; refusing to publish an empty bump")
    run("git", "commit", "-m", title)
    return True


def relock(version: str) -> None:
    """Lock `version`, drop an allowance that doesn't name it, and refresh the export.

    A final also sets a candidate floor to it. uv locks a candidate under a
    final floor, so a candidate leaves the floor alone.
    """
    pyproject = Path("pyproject.toml")
    text = pyproject.read_text()
    if selection.is_final(version):
        text = selection.raise_floor(text, version)
    if selection.allowed_prereleases(text).get(selection.PACKAGE) != version:
        text = selection.drop_allowance(text)
    pyproject.write_text(text)
    lock(version)
    run(sys.executable, "scripts/release_contract.py")
    run(sys.executable, "scripts/release_contract.py", "--check")


def lock(version: str, *, sleep=time.sleep, attempts: int = LOCK_ATTEMPTS) -> None:
    """Lock `version`, retrying with a fresh index while uv can't see it yet."""
    pin = f"anton-agent=={version}"
    args = ["uv", "lock", "--upgrade-package", pin]
    for attempt in range(attempts):
        result = subprocess.run(args, text=True, capture_output=True)
        if result.returncode == 0:
            return
        # uv wraps its message, so compare with whitespace collapsed.
        unseen = f"no version of {pin} " in " ".join(result.stderr.split()) + " "
        if not unseen or attempt + 1 == attempts:
            sys.stderr.write(result.stderr)
            raise subprocess.CalledProcessError(result.returncode, args, result.stdout, result.stderr)
        print(f"uv can't see {pin} yet; retrying in {LOCK_WAIT_SECONDS:.0f}s ({attempt + 2}/{attempts})",
              file=sys.stderr)
        sleep(LOCK_WAIT_SECONDS)
        args = ["uv", "lock", "--refresh-package", "anton-agent", "--upgrade-package", pin]


def remote_head(branch: str) -> str:
    value = run("git", "ls-remote", "origin", f"refs/heads/{branch}")
    return value.split()[0] if value else ""


def pin_lines(export: str) -> Counter:
    """Each pin with its marker, so a package pinned per platform counts once per line."""
    return Counter(line.split(" \\")[0].strip() for line in export.splitlines()
                   if (match := selection.PIN.match(line)) and match.group(1).lower() != selection.PACKAGE)


def other_pin_changes(before: str, after: str) -> list[str]:
    """Pins besides anton-agent's that a relock removes or adds."""
    old, new = pin_lines(before), pin_lines(after)
    return ([f"removed `{line}`" for line in sorted((old - new).elements())]
            + [f"added `{line}`" for line in sorted((new - old).elements())])


def main() -> None:
    repo, branch = os.environ["REPO"], os.environ["BRANCH"]
    locked, version = os.environ["LOCKED"], os.environ.get("VERSION", "")
    base = run("git", "rev-parse", "HEAD")
    # Never publish a resolution made from staging that has already moved.
    # The workflow retries this condition from fresh staging in the same run.
    if remote_head("staging") != base:
        raise StagingMoved("Staging moved during relock; retry from its new head")
    prs = json.loads(run("gh", "pr", "list", "--repo", repo, "--base", "staging",
                         "--head", branch, "--state", "open", "--json", "number,title,body,isCrossRepository"))
    prs = [item for item in prs if not item.get("isCrossRepository")]
    number = str(prs[0]["number"]) if prs else ""
    final = bool(version) and selection.is_final(version)
    bot = os.environ["APP_SLUG"] + "[bot]"
    previous = remote_head(branch)
    if previous:
        run("git", "fetch", "--depth=2", "origin", previous)
    bot_id = run("gh", "api", f"/users/{bot}", "--jq", ".id")
    email = f"{bot_id}+{bot}@users.noreply.github.com"
    if number and previous and run("git", "log", "-1", "--format=%ae %ce", previous) != f"{email} {email}":
        # A person took the open PR over, for example to fix a failing test.
        proposed = selection.locked_version(run("git", "show", f"{previous}:{CONTRACT_PATH}"))
        if not (selection.is_candidate(proposed) and (final or selection.is_frozen())):
            print(f"::warning::#{number} has a commit from someone else; the bot leaves it to them",
                  file=sys.stderr)
            return
        # Only the relock to the final goes in before the release, not a candidate someone is fixing.
        why = "anton published a newer final" if final else "staging is frozen"
        run("gh", "pr", "close", number, "--repo", repo, "--comment",
            f"Closing: {why}, so only the relock to anton's final goes in before the "
            "release. The commits pushed here stay on this PR.")
        number = ""
    if not version:
        # Nothing to propose, so an open proposal is stale. The freeze also
        # closes a candidate PR: only the relock to the final goes in before the release.
        if number:
            state = selection.freeze_state()
            reason = (f"staging locks `{locked}`, and anton has no newer release candidate" if state is False
                      else f"staging is frozen and locks `{locked}`, which no newer final replaces" if state
                      else f"staging locks `{locked}`, which no newer final replaces")
            run("gh", "pr", "close", number, "--repo", repo, "--comment",
                f"Closing: {reason}. The bot proposes again when there is something to lock.")
        return

    # No ticket IDs in titles or bodies: Linear would link every bot PR and reopen the ticket.
    title = (f"fix(deps): lock anton-agent's final {version} instead of {locked}" if final
             else f"fix(deps): lock anton-agent's release candidate {version} instead of {locked}")
    # A person who closed this exact proposal without merging declined it, for
    # example because the final lacks the candidate's code. Don't reopen it.
    # A newer final or a newly locked candidate changes the title and is proposed.
    if not number:
        closed = json.loads(run("gh", "pr", "list", "--repo", repo, "--base", "staging", "--head", branch,
                                "--state", "closed", "--limit", "50",
                                "--json", "number,title,mergedAt,isCrossRepository"))
        for proposal in closed:
            if proposal["title"] != title or proposal.get("isCrossRepository"):
                continue
            if proposal["mergedAt"]:
                if final:
                    continue
                # Staging moved off a candidate the bot merged, for example by a revert. Don't undo that.
                print(f"#{proposal['number']} merged this candidate and staging has moved off it; "
                      "not proposing it again", file=sys.stderr)
                return
            # The issue endpoint records the latest closing actor, including
            # after a reopen. Bot cleanup is not a person's rejection. Reading
            # the actor also handles proposals closed before this distinction.
            closer = run("gh", "api", f"repos/{repo}/issues/{proposal['number']}",
                         "--jq", '.closed_by.login // ""')
            if closer != bot:
                print(f"#{proposal['number']} was closed outside bot cleanup; not reopening",
                      file=sys.stderr)
                return
    run("git", "config", "user.name", bot)
    run("git", "config", "user.email", email)
    changed = prepare_commit(base, previous, title)
    if remote_head("staging") != base:
        raise StagingMoved("Staging moved during relock; retry from its new head")
    if changed:
        # An explicit lease also handles an absent branch. Never overwrite a
        # concurrent human update or a branch recreated since it was inspected.
        run("git", "push", f"--force-with-lease=refs/heads/{branch}:{previous}",
            "origin", f"HEAD:refs/heads/{branch}")
    # The commit this run built from staging, or found already there: the only one the merge accepts.
    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a") as handle:
            handle.write(f"head={run('git', 'rev-parse', 'HEAD') if changed else previous}\n")
    others = other_pin_changes(run("git", "show", f"{base}:{CONTRACT_PATH}"), Path(CONTRACT_PATH).read_text())
    # The working tree holds the relock whether or not this run committed it.
    if run("git", "diff", "--name-only", base, "--", "pyproject.toml"):
        others.append("removes anton-agent's pre-release allowance from `pyproject.toml`")
    body = (final_body(locked, version) if final
            else candidate_body(locked, version, others))
    # A body file avoids shell interpolation and preserves literal Markdown.
    body_path = Path(os.environ["RUNNER_TEMP"]) / "anton-final-lock-pr.md"
    body_path.write_text(body)
    if number:
        if (prs[0].get("title"), prs[0].get("body")) != (title, body):
            run("gh", "pr", "edit", number, "--repo", repo, "--title", title, "--body-file", str(body_path))
    else:
        run("gh", "pr", "create", "--repo", repo, "--base", "staging", "--head", branch,
            "--title", title, "--body-file", str(body_path))


def final_body(locked: str, version: str) -> str:
    return (
        f"Staging locks `{locked}`. This proposes final `{version}`, sets "
        "a release-candidate `anton-agent` floor in `pyproject.toml` to it, and removes "
        "anton-agent's production pre-release allowance.\n\n"
        "Before merging, check that the final contains the anton changes staging needs, "
        "and let CI finish. The staging → main release PR's `final-release-lock` check stays "
        "red until staging locks anton's newest final, so merge this first. anton's final "
        "usually lands during the release freeze, when only the Infrastructure team can merge "
        "into staging.\n\n"
        "The bot refreshes this branch when staging or the proposed lock changes, and closes "
        "it once there is nothing to propose. If this final is wrong for staging, close this PR "
        f"without merging: the bot won't propose this final again over `{locked}`. The release "
        "PR then stays red until staging locks anton's newest final by hand, or an allowance "
        "ships a candidate that no final has followed."
    )


def candidate_body(locked: str, version: str, others: list[str]) -> str:
    merge = ("The bot merges this as the release-train App once every check passes and staging "
             "isn't frozen. To stop the merge, mark this PR a draft or request changes; a newer "
             "candidate still updates it. To take it over, push to this branch: the bot then leaves it.")
    if others:
        merge = ("This also changes the following, so a person reviews and merges it:\n\n"
                 + "\n".join(f"- {line}" for line in others))
    return (
        f"Staging locks `{locked}`. This locks anton's newest release candidate, `{version}`, "
        "so staging tests the agent code that ships next. It leaves the "
        "`anton-agent` floor alone and removes an anton-agent pre-release allowance that "
        "doesn't name the new lock.\n\n"
        f"{merge}\n\n"
        "A newer candidate updates this PR. When staging freezes, the bot closes it, or turns "
        "it into the relock to anton's final.\n\n"
        "To skip this candidate, close this PR without merging: the bot won't propose it "
        "again, and proposes the next one."
    )


def refresh_staging() -> None:
    """Discard this run's generated lock/commit in its disposable CI checkout."""
    run("git", "fetch", "--depth=1", "origin", "refs/heads/staging")
    run("git", "reset", "--hard", "FETCH_HEAD")
    locked = selection.locked_version(selection.CONTRACT.read_text())
    version = selection.select(locked, frozen=selection.freeze_state())
    # Replace every old decision, including clearing a previously selected final.
    os.environ.update(LOCKED=locked, VERSION=version or "")
    if version:
        relock(version)


def retry_staging(*, attempts: int = 3) -> None:
    """Retry staging races only; API, resolution and push-lease errors still fail."""
    for attempt in range(attempts):
        try:
            main()
            return
        except StagingMoved:
            if attempt + 1 == attempts:
                raise
            print(f"Staging moved; refreshing for attempt {attempt + 2}/{attempts}", file=sys.stderr)
            refresh_staging()


def release_file(repo: str, sha: str, path: str) -> str:
    return run("gh", "api", "-H", "Accept: application/vnd.github.raw", f"repos/{repo}/contents/{path}?ref={sha}")


def release_should_pass(repo: str, sha: str) -> bool:
    """What `final-release-lock` would conclude now on the release PR's head."""
    locked = selection.locked_version(release_file(repo, sha, "cowork/release-requirements.txt"))
    allowed = selection.allowed_prereleases(release_file(repo, sha, "pyproject.toml")).get(selection.PACKAGE)
    return selection.release_verdict(locked, selection.fetch_releases(), allowed)[0]


def latest_check(repo: str, sha: str) -> tuple[dict, dict] | None:
    """The newest dev-build-deploy run on `sha` whose `final-release-lock` ran, and that job."""
    runs = json.loads(run("gh", "api", f"repos/{repo}/actions/workflows/{CHECK_WORKFLOW}/runs"
                          f"?head_sha={sha}&event=pull_request&per_page=20", "--jq", "[.workflow_runs[] | {id, status}]"))
    for workflow_run in runs:
        # A rerun job gets the highest id, past the default page of 30.
        jobs = json.loads(run("gh", "api", f"repos/{repo}/actions/runs/{workflow_run['id']}/jobs?filter=latest&per_page=100",
                              "--jq", f'[.jobs[] | select(.name == "{CHECK_JOB}") | {{id, status, conclusion, steps}}]'))
        job = next((job for job in jobs if job["conclusion"] not in ("skipped", "cancelled")), None)
        if job is not None:
            return workflow_run, job
    return None


def newest_final_passed(job: dict) -> bool:
    """Whether the job's newest-final step passed. The pre-release step can fail on its own,
    and a rerun can't change that, so only this step's result is compared."""
    step = next((step for step in job.get("steps") or [] if step["name"] == CHECK_STEP), None)
    return (step or job)["conclusion"] == "success"


def release_pr(repo: str) -> tuple[int, str] | None:
    prs = json.loads(run("gh", "pr", "list", "--repo", repo, "--base", "main", "--head", "staging",
                         "--state", "open", "--json", "number,headRefOid,isCrossRepository"))
    own = [item for item in prs if not item.get("isCrossRepository")]
    return (own[0]["number"], own[0]["headRefOid"]) if own else None


def rerun_release_check(repo: str, *, sleep=time.sleep, attempts: int = RUN_WAIT_ATTEMPTS,
                        interval: float = RUN_WAIT_SECONDS) -> None:
    """Rerun `final-release-lock` on the open release PR when its result is out of date.

    The check reads PyPI, so a rerun turns it red once anton publishes a newer
    final, with no push to staging. It reruns only when its last result differs
    from what it would conclude now: GitHub caps a run at 50 reruns. GitHub
    can't rerun a job while its run is in progress, so this waits for the run.
    A needed rerun that GitHub refuses fails, rather than leave a stale green.
    """
    found = release_pr(repo)
    if found is None:
        print("No open release PR; nothing to rerun", file=sys.stderr)
        return
    number, sha = found
    for attempt in range(attempts):
        if attempt and release_pr(repo) != (number, sha):
            # A new head runs its own check, which reads PyPI. Rerunning the old
            # one would share its concurrency group and could cancel it.
            print(f"#{number}'s head moved; its new run checks PyPI", file=sys.stderr)
            return
        check = latest_check(repo, sha)
        if check is None:
            print(f"#{number} has no {CHECK_JOB} run yet; its first run reads PyPI", file=sys.stderr)
            return
        workflow_run, job = check
        if workflow_run["status"] == "completed":
            break
        if attempt + 1 == attempts:
            # Its own check read PyPI when it ran; the next hourly run retries.
            print(f"::warning::#{number}'s run {workflow_run['id']} is still in progress; "
                  "the next run retries", file=sys.stderr)
            return
        print(f"#{number}'s run {workflow_run['id']} is in progress; waiting {interval:.0f}s", file=sys.stderr)
        sleep(interval)
    passed = newest_final_passed(job)
    if release_should_pass(repo, sha) == passed:
        print(f"#{number}'s {CHECK_JOB} is current ({'passed' if passed else 'failed'})", file=sys.stderr)
        return
    if release_pr(repo) != (number, sha):
        print(f"#{number}'s head moved; its new run checks PyPI", file=sys.stderr)
        return
    run("gh", "api", "--method", "POST", f"repos/{repo}/actions/jobs/{job['id']}/rerun")
    print(f"Reran {CHECK_JOB} on #{number}: it {'passed' if passed else 'failed'} and is out of date",
          file=sys.stderr)


def api_json(*args: str):
    return json.loads(run("gh", "api", *args))


def frozen_now(repo: str) -> bool:
    value = run("gh", "api", f"repos/{repo}/properties/values",
                "--jq", '.[] | select(.property_name == "staging_frozen") | .value')
    return value.strip().lower() == "true"


def checks_state(repo: str, sha: str) -> tuple[str, str]:
    """`passed`, `pending` or `failed` for every check and status on `sha`, with why.

    The App bypasses staging's rulesets, so its merge doesn't wait for their
    required checks: this does. Each required check, and the PR pipeline's
    aggregate, must be present from its own app and pass; nothing else may be
    running or red. A rerun check counts by its newest run.
    """
    rules = api_json(f"repos/{repo}/rules/branches/staging", "--jq",
                     '[.[] | select(.type == "required_status_checks")'
                     ' | .parameters.required_status_checks[] | {context, app: .integration_id}]')
    required = {PR_TESTS: ACTIONS_APP, **{rule["context"]: rule.get("app") for rule in rules}}
    lines = run("gh", "api", "--paginate", f"repos/{repo}/commits/{sha}/check-runs?filter=latest&per_page=100",
                "--jq", ".check_runs[] | {id, name, status, conclusion, app: .app.id}")
    checks = sorted((json.loads(line) for line in lines.splitlines() if line), key=lambda check: check["id"])
    results: dict[str, str | None] = {}
    # Newest id per name. No two workflows here share a check name.
    for check in checks:
        if required.get(check["name"]) not in (None, check["app"]):
            continue  # another app reusing a required check's name
        results[check["name"]] = check["conclusion"] if check["status"] == "completed" else None
    # A status never stands in for a required check run from its app; any status must still be green.
    statuses = {status["context"]: {"success": "success", "pending": None}.get(status["state"], "failure")
                for status in api_json(f"repos/{repo}/commits/{sha}/status", "--jq", "[.statuses[] | {context, state}]")}
    failed = sorted({f"{name}" for name, conclusion in results.items() if conclusion not in (None, *PASSED)}
                    | {f"{name} (status)" for name, state in statuses.items() if state == "failure"})
    if failed:
        return "failed", ", ".join(failed)
    for name, app in required.items():
        if name not in results and app is None and name in statuses:
            results[name] = statuses[name]
    waiting = sorted({name for name, conclusion in results.items() if conclusion is None}
                     | {f"{name} (status)" for name, state in statuses.items() if state is None}
                     | {name for name in required if name not in results})
    if waiting:
        return "pending", ", ".join(waiting)
    unmet = sorted(name for name in required if results[name] != "success")
    if unmet:
        return "failed", ", ".join(unmet)
    return "passed", ""


def lock_blobs_at(repo: str, commit: str) -> list[str | None]:
    """The lock files' blobs in `commit`, from directory listings, which name a blob of any size."""
    listed = api_json(f"repos/{repo}/contents?ref={commit}", "--jq", "[.[] | {path, sha}]")
    listed += api_json(f"repos/{repo}/contents/cowork?ref={commit}", "--jq", "[.[] | {path, sha}]")
    shas = {entry["path"]: entry["sha"] for entry in listed}
    return [shas.get(path) for path in LOCK_PATHS]


def applies_to_staging(repo: str, parent: str) -> bool:
    """Whether staging's lock files are still the ones the PR was built on."""
    staging = run("gh", "api", f"repos/{repo}/git/ref/heads/staging", "--jq", ".object.sha")
    return staging == parent or lock_blobs_at(repo, staging) == lock_blobs_at(repo, parent)


def open_bot_pr(repo: str, branch: str) -> dict | None:
    """The bot branch's open PR into staging, skipping forks."""
    prs = json.loads(run("gh", "pr", "list", "--repo", repo, "--base", "staging", "--head", branch, "--state", "open",
                         "--json", "number,headRefOid,title,isCrossRepository,isDraft,reviewDecision,latestReviews"))
    return next((item for item in prs if not item.get("isCrossRepository")), None)


def held_by_person(item: dict) -> bool:
    """A draft or a change request stops the App's merge."""
    return bool(item.get("isDraft") or item.get("reviewDecision") == "CHANGES_REQUESTED"
                or any(review.get("state") == "CHANGES_REQUESTED" for review in item.get("latestReviews") or []))


def retryable_merge_error(stderr: str) -> bool:
    """405s for a PR GitHub isn't ready to merge, and 409 for a moved head; not a rule refusal."""
    text = stderr.lower()
    return "http 409" in text or ("http 405" in text and ("not mergeable" in text or "base branch was modified" in text))


def merge_candidate(repo: str, branch: str, proposed: str, *, sleep=time.sleep,
                    attempts: int = MERGE_WAIT_ATTEMPTS, interval: float = MERGE_WAIT_SECONDS) -> None:
    """Merge the bot's candidate PR as the release-train App once it is safe to.

    The App bypasses review, required checks and the freeze, so each is
    checked here: a candidate lock, no freeze, and the one commit this run
    built or confirmed, changing only the lock files and no pin besides
    anton-agent's, on lock files staging still has, with every check green.
    It waits for the checks. A final relock, a failing check or a person's
    push leaves the PR open.
    """
    current = open_bot_pr(repo, branch)
    if not current:
        print("No open bot PR to merge", file=sys.stderr)
        return
    number, sha, title = current["number"], current["headRefOid"], current["title"]
    if held_by_person(current):
        print(f"#{number} is a draft or has changes requested; a person merges it", file=sys.stderr)
        return
    if not proposed or sha != proposed:
        print(f"#{number}'s head isn't the commit this run built; it isn't merged", file=sys.stderr)
        return
    head_lock = release_file(repo, sha, CONTRACT_PATH)
    locked = selection.locked_version(head_lock)
    if not selection.is_candidate(locked):
        print(f"#{number} locks `{locked}`, not a release candidate; a person merges it", file=sys.stderr)
        return
    commits = api_json(f"repos/{repo}/pulls/{number}/commits", "--jq", "[.[] | {sha, parents: [.parents[].sha]}]")
    if len(commits) != 1 or commits[0]["sha"] != sha or len(commits[0]["parents"]) != 1:
        print(f"#{number} has more than the bot's one commit; a person merges it", file=sys.stderr)
        return
    parent = commits[0]["parents"][0]
    files = set(api_json(f"repos/{repo}/pulls/{number}/files", "--jq", "[.[].filename]"))
    # The bot's only pyproject.toml change is removing an allowance, a person's decision to undo.
    if not files <= LOCK_FILES - {"pyproject.toml"}:
        print(f"#{number} changes {', '.join(sorted(files - (LOCK_FILES - {'pyproject.toml'})))}; a person merges it",
              file=sys.stderr)
        return
    others = other_pin_changes(release_file(repo, parent, CONTRACT_PATH), head_lock)
    if others:
        print(f"#{number} also changes {'; '.join(others)}; a person merges it", file=sys.stderr)
        return
    for attempt in range(attempts):
        state, names = checks_state(repo, sha)
        if state != "pending" or attempt + 1 == attempts:
            break
        print(f"#{number}'s checks are running ({names}); waiting {interval:.0f}s", file=sys.stderr)
        sleep(interval)
    if state != "passed":
        print(f"#{number} stays open: checks {state} ({names})", file=sys.stderr)
        return
    # A person, staging and the freeze can act while the checks run; read them just before merging.
    current = open_bot_pr(repo, branch)
    if not current or current["headRefOid"] != sha or held_by_person(current):
        print(f"#{number} changed while its checks ran; it isn't merged", file=sys.stderr)
        return
    if not applies_to_staging(repo, parent):
        print(f"Staging changed the lock files since #{number}; the next run rebuilds it", file=sys.stderr)
        return
    if frozen_now(repo):
        print(f"Staging is frozen; #{number} isn't merged", file=sys.stderr)
        return
    merge = ["gh", "api", "--method", "PUT", f"repos/{repo}/pulls/{number}/merge", "-f", f"sha={sha}",
             "-f", "merge_method=squash", "-f", f"commit_title={title} (#{number})"]
    result = subprocess.run(merge, capture_output=True, text=True,
                            env={**os.environ, "GH_TOKEN": os.environ["MERGE_TOKEN"]})
    if result.returncode:
        if retryable_merge_error(result.stderr):
            # Not mergeable yet, or staging or the head moved: the next run looks again.
            print(f"::warning::GitHub didn't merge #{number} yet: {result.stderr.strip()}", file=sys.stderr)
            return
        raise subprocess.CalledProcessError(result.returncode, merge, result.stdout, result.stderr)
    print(f"Merged #{number}, which locks `{locked}`", file=sys.stderr)


if __name__ == "__main__":
    # This opt-in resets generated files. The workflow uses a disposable checkout;
    # direct/manual calls retain the non-destructive, single-attempt behavior.
    if sys.argv[1:] == ["--retry-staging"]:
        retry_staging()
    elif sys.argv[1:] == ["--rerun-release-check"]:
        rerun_release_check(os.environ["REPO"])
    elif sys.argv[1:] == ["--merge-candidate"]:
        merge_candidate(os.environ["REPO"], os.environ["BRANCH"], os.environ.get("PROPOSED_HEAD", ""))
    elif sys.argv[1:2] == ["--relock"] and len(sys.argv) == 3:
        relock(sys.argv[2])
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit(f"Unknown arguments: {sys.argv[1:]}")
