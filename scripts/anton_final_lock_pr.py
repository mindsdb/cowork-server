"""Refresh the bot PR from the checked-out staging commit without repeated pushes."""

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


class StagingMoved(RuntimeError):
    """The prepared lock no longer belongs to the current staging commit."""


def run(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def prepare_commit(base: str, previous: str, title: str) -> bool:
    """Keep CI intact only when both the staging parent and proposed tree match."""
    run("git", "add", "--", "pyproject.toml", "uv.lock", "cowork/release-requirements.txt")
    tree = run("git", "write-tree")
    if previous:
        parent = run("git", "rev-parse", f"{previous}^")
        old_tree = run("git", "rev-parse", f"{previous}^{{tree}}")
        if parent == base and old_tree == tree:
            return False
    if tree == run("git", "rev-parse", f"{base}^{{tree}}"):
        raise RuntimeError("The relock produced no change; refusing to publish an empty bump")
    run("git", "commit", "-m", title)
    return True


def relock(version: str) -> None:
    """Lock the final, raise a candidate floor to it, drop the candidate's allowance, and refresh the export."""
    pyproject = Path("pyproject.toml")
    pyproject.write_text(selection.drop_allowance(selection.raise_floor(pyproject.read_text(), version)))
    run("uv", "lock", "--upgrade-package", f"anton-agent=={version}")
    run(sys.executable, "scripts/release_contract.py")
    run(sys.executable, "scripts/release_contract.py", "--check")


def remote_head(branch: str) -> str:
    value = run("git", "ls-remote", "origin", f"refs/heads/{branch}")
    return value.split()[0] if value else ""


def main() -> None:
    repo, branch = os.environ["REPO"], os.environ["BRANCH"]
    locked, version = os.environ["LOCKED"], os.environ.get("VERSION", "")
    base = run("git", "rev-parse", "HEAD")
    # Never publish a resolution made from staging that has already moved.
    # The workflow retries this condition from fresh staging in the same run.
    if remote_head("staging") != base:
        raise StagingMoved("Staging moved during relock; retry from its new head")
    prs = json.loads(run("gh", "pr", "list", "--repo", repo, "--base", "staging",
                         "--head", branch, "--state", "open", "--json", "number"))
    number = str(prs[0]["number"]) if prs else ""
    if not version:
        # Nothing to propose: staging locks the final it should, or a candidate
        # newer than any final. Either way an open proposal is stale.
        if number:
            reason = (f"staging locks final `{locked}`, which nothing replaces now"
                      if os.environ.get("LOCKED_FINAL") == "true"
                      else f"staging now locks `{locked}`, which no final replaces")
            run("gh", "pr", "close", number, "--repo", repo, "--comment",
                f"Closing: {reason}. The bot proposes again when a final should replace it.")
        return

    title = f"fix(deps): lock anton-agent's final {version} instead of {locked} (ENG-4355)"
    # A person who closed this exact proposal without merging declined it, for
    # example because the final lacks the candidate's code. Don't reopen it.
    # A newer final or a newly locked candidate changes the title and is proposed.
    bot = os.environ["APP_SLUG"] + "[bot]"
    if not number:
        closed = json.loads(run("gh", "pr", "list", "--repo", repo, "--base", "staging", "--head", branch,
                                "--state", "closed", "--limit", "50", "--json", "number,title,mergedAt"))
        for proposal in closed:
            if proposal["title"] != title or proposal["mergedAt"]:
                continue
            # The issue endpoint records the latest closing actor, including
            # after a reopen. Bot cleanup is not a person's rejection. Reading
            # the actor also handles proposals closed before this distinction.
            closer = run("gh", "api", f"repos/{repo}/issues/{proposal['number']}",
                         "--jq", '.closed_by.login // ""')
            if closer != bot:
                print(f"#{proposal['number']} was closed outside bot cleanup; not reopening",
                      file=sys.stderr)
                return
    previous = remote_head(branch)
    if previous:
        run("git", "fetch", "--depth=2", "origin", previous)
    bot_id = run("gh", "api", f"/users/{bot}", "--jq", ".id")
    run("git", "config", "user.name", bot)
    run("git", "config", "user.email", f"{bot_id}+{bot}@users.noreply.github.com")
    changed = prepare_commit(base, previous, title)
    if remote_head("staging") != base:
        raise StagingMoved("Staging moved during relock; retry from its new head")
    if changed:
        # An explicit lease also handles an absent branch. Never overwrite a
        # concurrent human update or a branch recreated since it was inspected.
        run("git", "push", f"--force-with-lease=refs/heads/{branch}:{previous}",
            "origin", f"HEAD:refs/heads/{branch}")
    body = (
        f"Staging locks `{locked}`. This proposes final `{version}` for ENG-4355, sets "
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
    # A body file avoids shell interpolation and preserves literal Markdown.
    body_path = Path(os.environ["RUNNER_TEMP"]) / "anton-final-lock-pr.md"
    body_path.write_text(body)
    if number:
        run("gh", "pr", "edit", number, "--repo", repo, "--title", title, "--body-file", str(body_path))
    else:
        run("gh", "pr", "create", "--repo", repo, "--base", "staging", "--head", branch,
            "--title", title, "--body-file", str(body_path))


def refresh_staging() -> None:
    """Discard this run's generated lock/commit in its disposable CI checkout."""
    run("git", "fetch", "--depth=1", "origin", "refs/heads/staging")
    run("git", "reset", "--hard", "FETCH_HEAD")
    locked = selection.locked_version(selection.CONTRACT.read_text())
    final = selection.is_final(locked)
    version = selection.select(locked, frozen=selection.is_frozen())
    # Replace every old decision, including clearing a previously selected final.
    os.environ.update(LOCKED=locked, VERSION=version or "", LOCKED_FINAL=str(final).lower())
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
            # Its own check read PyPI when it ran; the six-hourly run retries.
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


if __name__ == "__main__":
    # This opt-in resets generated files. The workflow uses a disposable checkout;
    # direct/manual calls retain the non-destructive, single-attempt behavior.
    if sys.argv[1:] == ["--retry-staging"]:
        retry_staging()
    elif sys.argv[1:] == ["--rerun-release-check"]:
        rerun_release_check(os.environ["REPO"])
    elif sys.argv[1:2] == ["--relock"] and len(sys.argv) == 3:
        relock(sys.argv[2])
    elif not sys.argv[1:]:
        main()
    else:
        raise SystemExit(f"Unknown arguments: {sys.argv[1:]}")
