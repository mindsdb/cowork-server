"""Exercise the actual terminal PR check and deployment admission steps from Actions."""

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import yaml


WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"

# The verifier reads this title prefix to find the run that tested the same merge.
RUN_NAME = (
    "PR ${{ github.event.pull_request.number }} ${{ github.sha }} ${{ github.event.action }}"
    "${{ (github.event.action == 'labeled' || github.event.action == 'unlabeled') && "
    "format(' {0}', github.event.label.name) || '' }}"
    " | ${{ github.event.pull_request.title }}"
)
# Label runs on one head share a group and never cancel each other; revisions do.
LABEL_KEY = (
    "${{ (github.event.action == 'labeled' || github.event.action == 'unlabeled') && "
    "format('label-{0}', github.event.pull_request.head.sha) || 'revision' }}"
)
LABEL_CANCEL = "${{ github.event.action != 'labeled' && github.event.action != 'unlabeled' }}"
# Each job whose group a label run keys on its head, by the group's job segment.
LABEL_GROUPS = {
    "promotion-evidence": "staging-evidence",
    "run-unit-tests": "unit",
    "run-service-tests": "services",
    "wheels-available": "wheels-available",
    "codeql": "codeql",
    "workflow-lint": "workflow-lint",
    "final-release-lock": "lock",
}
FRESH_JOBS = ("run-unit-tests", "run-service-tests", "wheels-available", "codeql", "workflow-lint",
              "final-release-lock")
NOT_SUPERSEDED = "needs.ordinary-evidence.outputs.superseded != 'true'"
PREVIEW_SUITE_GROUP = {
    "group": "${{ github.workflow_ref }}-integration-tests-pr-env",
    "cancel-in-progress": True,
}
# Every variable the terminal step reads, as a passing fresh run on a PR into staging sets them.
PR_TESTS_ENV = dict(
    BASE="staging", FACTORY_CONTRACT="skipped", FACTORY_LINEAGE="success", WINDOW_PROOF_GROWTH="success", ORDINARY="false", ORDINARY_RESULT="skipped", ORDINARY_URL="", SUPERSEDED="",
    REUSE="false", PROMOTION_RESULT="skipped", STAGING_URL="", AGGREGATE_URL="",
    UNITS="success", SERVICES="success", WHEELS="success", CODEQL="success", LINT="success", FINAL_LOCK="skipped",
)
CANCELED_NOTICE = "::error title=PR tests canceled::"
SUPERSEDED_NOTICE = "::error title=PR tests superseded::"


def jobs(name):
    return yaml.safe_load((WORKFLOWS / name).read_text())["jobs"]


def verifier_argv(job):
    return shlex.split(jobs("dev-build-deploy.yml")[job]["steps"][-1]["run"])


def flag_values(argv, flag):
    return [argv[i + 1] for i, arg in enumerate(argv) if arg == flag]


def run_shell(script, env):
    return subprocess.run(
        ["bash", "-c", script],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
        timeout=10,
    )


@pytest.mark.parametrize(
    ("overrides", "passes"),
    [
        ({}, True),
        ({"UNITS": "cancelled"}, False),
        ({"SERVICES": "skipped"}, False),
        ({"WHEELS": "failure"}, False),
        ({"BASE": "factory-m0", "CODEQL": "skipped", "FACTORY_CONTRACT": "success"}, True),
        ({"BASE": "factory-m0", "CODEQL": "skipped", "FACTORY_CONTRACT": "failure"}, False),
        ({"BASE": "factory-m0", "CODEQL": "skipped", "FACTORY_CONTRACT": "skipped"}, False),
        ({"FACTORY_LINEAGE": "failure"}, False),
        ({"WINDOW_PROOF_GROWTH": "failure"}, False),
        ({"WINDOW_PROOF_GROWTH": "skipped"}, False),
        ({"BASE": "main", "FINAL_LOCK": "skipped"}, False),
        ({"LINT": "failure"}, False),
        # CodeQL skips only on a PR into factory-m0, whose own copy of this result also reads FACTORY_CONTRACT.
        ({"CODEQL": "skipped"}, False),
        ({"BASE": "main", "FINAL_LOCK": "success", "CODEQL": "skipped"}, False),
        ({"BASE": "feature", "CODEQL": "skipped"}, False),
        ({"BASE": "factory-m0", "FACTORY_CONTRACT": "success", "CODEQL": "skipped"}, True),
        ({"BASE": "factory-m0", "FACTORY_CONTRACT": "success", "CODEQL": "failure"}, False),
        ({"BASE": "factory-m0", "FACTORY_CONTRACT": "success", "CODEQL": "cancelled"}, False),
        ({"REUSE": "true", "SERVICES": "skipped", "STAGING_URL": "source", "AGGREGATE_URL": "aggregate",
          "PROMOTION_RESULT": "success"}, True),
        ({"REUSE": "true", "SERVICES": "skipped", "STAGING_URL": "source", "AGGREGATE_URL": "",
          "PROMOTION_RESULT": "success"}, False),
        ({"REUSE": "true", "SERVICES": "skipped", "STAGING_URL": "source", "AGGREGATE_URL": "aggregate",
          "PROMOTION_RESULT": "failure"}, False),
        # A fallback that a newer push replaced skips every fresh check and stays red.
        ({"SUPERSEDED": "true", "WHEELS": "skipped",
          **{name: "skipped" for name in ("UNITS", "SERVICES", "CODEQL", "LINT")}}, False),
    ],
)
def test_pr_tests_requires_its_fresh_or_forwarded_groups(tmp_path, overrides, passes):
    env = PR_TESTS_ENV | {"GITHUB_STEP_SUMMARY": str(tmp_path / "summary")}
    terminal = jobs("dev-build-deploy.yml")["pr-tests"]
    assert terminal["if"] == "always()"
    assert terminal["steps"][-1] == {"name": "Reject cancellation", "if": "cancelled()", "run": "exit 1"}
    assert run_shell(terminal["steps"][-1]["run"], {}).returncode != 0
    result = run_shell(terminal["steps"][0]["run"], env | overrides)
    assert (result.returncode == 0) is passes, result.stderr


@pytest.mark.parametrize(("overrides", "notice"), [
    ({}, None),
    ({"UNITS": "cancelled", "SERVICES": "cancelled"}, CANCELED_NOTICE),
    # A newer push cancels the release check, so the unit tests skip behind it.
    ({"PROMOTION_RESULT": "cancelled", "UNITS": "skipped", "SERVICES": "skipped"}, CANCELED_NOTICE),
    # A label lookup that timed out leaves no notice once the fresh tests pass.
    ({"ORDINARY_RESULT": "cancelled"}, None),
    # A manual cancel during the lookup skips every fresh check.
    ({"ORDINARY_RESULT": "cancelled",
      **{name: "skipped" for name in ("UNITS", "SERVICES", "WHEELS", "CODEQL", "LINT")}}, CANCELED_NOTICE),
    ({"SUPERSEDED": "true", "ORDINARY_RESULT": "success", "WHEELS": "skipped",
      **{name: "skipped" for name in ("UNITS", "SERVICES", "CODEQL", "LINT")}}, SUPERSEDED_NOTICE),
])
def test_pr_tests_says_when_another_event_stopped_its_tests(tmp_path, overrides, notice):
    step = jobs("dev-build-deploy.yml")["pr-tests"]["steps"][0]
    assert step["env"]["SUPERSEDED"] == "${{ needs.ordinary-evidence.outputs.superseded }}"
    result = run_shell(step["run"], PR_TESTS_ENV | {"GITHUB_STEP_SUMMARY": str(tmp_path / "summary")} | overrides)
    # The notice explains the failure; it never decides it.
    assert (result.returncode == 0) is (notice is None), result.stderr
    for each in (CANCELED_NOTICE, SUPERSEDED_NOTICE):
        assert (each in result.stdout) is (each == notice), each
    assert result.stdout.count(CANCELED_NOTICE) <= 1


def test_a_forwarded_release_links_the_staging_aggregate(tmp_path):
    summary = tmp_path / "summary"
    env = PR_TESTS_ENV | dict(
        GITHUB_STEP_SUMMARY=str(summary), BASE="main", REUSE="true", SERVICES="skipped",
        FINAL_LOCK="success", PROMOTION_RESULT="success",
        STAGING_URL="https://example.test/attempt", AGGREGATE_URL="https://example.test/job",
    )
    step = jobs("dev-build-deploy.yml")["pr-tests"]["steps"][0]
    assert step["env"]["AGGREGATE_URL"] == "${{ needs.promotion-evidence.outputs.aggregate-url }}"
    result = run_shell(step["run"], env)
    assert result.returncode == 0, result.stderr
    assert "[aggregate](https://example.test/job)" in summary.read_text()


@pytest.mark.parametrize(("url", "source_result", "wheels", "passes"), [
    ("source", "success", "success", True),
    ("", "success", "success", False),
    ("source", "cancelled", "success", False),
    # The package index can change after the source ran, so wheels always run fresh.
    ("source", "success", "failure", False),
    ("source", "success", "skipped", False),
])
def test_label_claim_requires_the_ordinary_source(tmp_path, url, source_result, wheels, passes):
    env = PR_TESTS_ENV | {name: "skipped" for name in ("UNITS", "SERVICES", "CODEQL", "LINT", "FINAL_LOCK")}
    env.update(GITHUB_STEP_SUMMARY=str(tmp_path / "summary"), WHEELS=wheels,
               ORDINARY="true", ORDINARY_URL=url, ORDINARY_RESULT=source_result)
    result = run_shell(jobs("dev-build-deploy.yml")["pr-tests"]["steps"][0]["run"], env)
    assert (result.returncode == 0) is passes, result.stderr


def test_wheel_availability_runs_on_every_event_but_a_superseded_one():
    wheels = jobs("dev-build-deploy.yml")["wheels-available"]
    assert wheels["if"] == "${{ !cancelled() && " + NOT_SUPERSEDED + " }}"


def rendered_jobs(workflow):
    """Yield the name and runner of every job a reusable workflow creates, as Actions names them."""
    for job_id, job in jobs(workflow).items():
        matrix = job.get("strategy", {}).get("matrix")
        if matrix is None:
            combos = [{}]
        elif set(matrix) == {"include"}:
            combos = matrix["include"]
        else:
            assert len(matrix) == 1, f"{workflow}:{job_id} has a matrix shape this test does not expand"
            [(axis, values)] = matrix.items()
            combos = [{axis: value} for value in values]
        for combo in combos:
            name = job.get("name")
            if name is None:
                name = job_id + (" (" + ", ".join(str(value) for value in combo.values()) + ")" if combo else "")
            runner = str(job["runs-on"])
            for key, value in combo.items():
                name = name.replace("${{ matrix." + key + " }}", str(value))
                runner = runner.replace("${{ matrix." + key + " }}", str(value))
            assert "${{" not in name + runner, f"{workflow}:{job_id}"
            yield name, runner


def test_the_staging_group_is_every_job_the_staging_publisher_tests_with():
    publisher = jobs("publish-staging.yml")
    argv = verifier_argv("promotion-evidence")
    groups, runners, prefixes = set(), set(), set()
    for workflow in ("tests-unit.yml", "tests-services.yml"):
        [caller] = [job_id for job_id, job in publisher.items() if job.get("uses") == "./.github/workflows/" + workflow]
        assert "name" not in publisher[caller], caller
        prefixes.add(caller + " / ")
        for name, runner in rendered_jobs(workflow):
            groups.add(caller + " / " + name)
            if runner != "ubuntu-latest":
                runners.add(caller + " / " + name + "=" + runner)
    assert set(flag_values(argv, "--group")) == groups
    assert set(flag_values(argv, "--runner")) == runners
    assert set(flag_values(argv, "--complete-prefix")) == prefixes
    # The release PR still runs these two itself: the manifest against its own base, then the aggregate.
    unit = jobs("tests-unit.yml")
    assert "if" not in unit["builtin-skills-manifest"]
    assert unit["unit-tests"]["if"] == "always()"


def test_the_producer_title_and_group_match_the_verifier():
    caller = yaml.safe_load((WORKFLOWS / "dev-build-deploy.yml").read_text())
    assert caller["run-name"] == RUN_NAME
    assert caller["jobs"]["pr-tests"]["name"] == "PR tests"
    argv = verifier_argv("ordinary-evidence")
    assert flag_values(argv, "--pr-workflow") == ["dev-build-deploy.yml"]
    assert flag_values(argv, "--pr-group") == ["PR tests"]


def test_revision_groups_are_entered_when_the_run_starts():
    workflow = jobs("dev-build-deploy.yml")
    evidence = workflow["ordinary-evidence"]
    # No needs and a label-only condition, so GitHub skips it at run start on a revision event.
    assert "needs" not in evidence and "concurrency" not in evidence
    assert "(github.event.action == 'labeled' || github.event.action == 'unlabeled')" in evidence["if"]
    for job_id in LABEL_GROUPS:
        needs = workflow[job_id]["needs"]
        assert set([needs] if isinstance(needs, str) else needs) <= {"ordinary-evidence", "promotion-evidence"}, job_id
    for job_id in ("run-unit-tests", "run-service-tests"):
        assert "needs.promotion-evidence.result != 'cancelled'" in workflow[job_id]["if"], job_id


def test_a_release_pr_label_skips_the_ordinary_lookup():
    workflow = jobs("dev-build-deploy.yml")
    release = "github.head_ref == 'staging' && github.base_ref == 'main'"
    assert workflow["ordinary-evidence"]["if"].endswith("&& !(" + release + ")")
    assert workflow["promotion-evidence"]["if"].endswith(release)


def test_each_wait_fits_inside_its_job_timeout():
    workflow = jobs("dev-build-deploy.yml")
    ordinary = verifier_argv("ordinary-evidence")
    assert flag_values(ordinary, "--ordinary-wait-seconds") == ["1200"]
    assert workflow["ordinary-evidence"]["timeout-minutes"] == 23
    promotion = verifier_argv("promotion-evidence")
    assert flag_values(promotion, "--promotion-wait-seconds") == ["1200"]
    assert workflow["promotion-evidence"]["timeout-minutes"] == 25


def test_a_forwarded_release_names_its_aggregate_job():
    evidence = jobs("dev-build-deploy.yml")["promotion-evidence"]
    argv = verifier_argv("promotion-evidence")
    assert flag_values(argv, "--aggregate") == ["unit-tests / unit-tests"]
    assert "unit-tests / unit-tests" in flag_values(argv, "--group")
    # A miswired url leaves STAGING_URL empty, so `PR tests` fails every release PR.
    assert evidence["steps"][-1]["id"] == "verify"
    assert evidence["outputs"] == {
        "reuse": "${{ steps.verify.outcome == 'success' && steps.verify.outputs.reuse == 'true' }}",
        "url": "${{ steps.verify.outputs.reuse_url }}",
        "aggregate-url": "${{ steps.verify.outputs.reuse_aggregate_url }}",
    }


def test_fresh_groups_name_jobs_that_only_a_fresh_label_run_creates():
    caller = jobs("dev-build-deploy.yml")
    fresh_groups = flag_values(verifier_argv("ordinary-evidence"), "--pr-fresh-group")
    assert fresh_groups == [
        "run-unit-tests / unit-tests",
        "run-service-tests / service-tests",
        "run-service-tests / factory-postgres",
    ]
    for name in fresh_groups:
        job_id, inner = name.split(" / ")
        called = jobs(Path(caller[job_id]["uses"]).name)
        assert "name" not in caller[job_id] and "name" not in called[inner], name
        assert "needs.ordinary-evidence.outputs.ordinary != 'true'" in caller[job_id]["if"], name


def test_a_superseded_fallback_skips_every_fresh_check():
    caller = jobs("dev-build-deploy.yml")
    # Each output reads a verifier output by name, and a renamed one reads empty without an error.
    assert caller["ordinary-evidence"]["steps"][-1]["id"] == "verify"
    assert caller["ordinary-evidence"]["outputs"] == {
        "ordinary": "${{ steps.verify.outcome == 'success' && steps.verify.outputs.ordinary == 'true' }}",
        "url": "${{ steps.verify.outputs.ordinary_url }}",
        "superseded": "${{ steps.verify.outcome == 'success' && steps.verify.outputs.superseded == 'true' }}",
    }
    for name in FRESH_JOBS:
        assert NOT_SUPERSEDED in caller[name]["if"], name


def test_codeql_skips_only_prs_into_factory_m0():
    assert jobs("dev-build-deploy.yml")["codeql"]["if"] == (
        "${{ !cancelled() && github.base_ref != 'factory-m0' && "
        "needs.ordinary-evidence.outputs.ordinary != 'true' && "
        "needs.ordinary-evidence.outputs.superseded != 'true' }}")
    # The final result reads the same base, so a skipped scan can't pass on any other PR.
    assert jobs("dev-build-deploy.yml")["pr-tests"]["steps"][0]["env"]["BASE"] == "${{ github.base_ref }}"


def test_the_broad_shards_measure_coverage_with_sys_monitoring():
    step = next(step for step in jobs("tests-unit.yml")["unit-test-shards"]["steps"]
                if step.get("name") == "Run broad shard")
    # A coverage setting that sys.monitoring can't serve, such as branches on
    # Python 3.12, sends coverage.py back to its default tracer with only a warning.
    probe = ("import coverage; c = coverage.Coverage(source=['cowork'], data_file=None); "
             "c.start(); c.stop(); print(dict(c.sys_info())['core'])")
    env = {key: value for key, value in os.environ.items() if not key.startswith("COV")}
    result = subprocess.run(
        [sys.executable, "-c", probe], cwd=WORKFLOWS.parents[1], capture_output=True, text=True, timeout=60,
        env={**env, "COVERAGE_CORE": step["env"]["COVERAGE_CORE"]},
    )
    assert result.stdout.strip() == "SysMonitor", result.stderr


def test_each_check_cancels_only_its_own_prs_superseded_revision():
    caller = jobs("dev-build-deploy.yml")
    for job_id, segment in LABEL_GROUPS.items():
        assert caller[job_id]["concurrency"] == {
            "group": "pr-" + segment + "-${{ github.event.number }}-" + LABEL_KEY,
            "cancel-in-progress": LABEL_CANCEL,
        }, job_id


def test_a_push_cancels_every_label_group_of_the_previous_head():
    sha = "0" * 40
    caller = jobs("dev-build-deploy.yml")
    stop = caller["stop-label-checks"]
    assert stop["if"] == "github.event.action == 'synchronize' && github.event.pull_request.labels[0] != null"
    assert "needs" not in stop
    assert stop["permissions"] == {}
    assert stop["concurrency"]["cancel-in-progress"] is True
    assert sorted(stop["strategy"]["matrix"]["job"]) == sorted(LABEL_GROUPS.values())
    for job_id, segment in LABEL_GROUPS.items():
        label_group = caller[job_id]["concurrency"]["group"].replace(LABEL_KEY, "label-" + sha)
        stop_group = (stop["concurrency"]["group"]
                      .replace("${{ matrix.job }}", segment)
                      .replace("${{ github.event.before }}", sha))
        assert stop_group == label_group, job_id


def test_a_push_into_factory_m0_builds_an_image_only_with_a_deploy_label():
    caller = jobs("dev-build-deploy.yml")
    # Another PR's preview can use the image, so a PR into any other branch builds without a label.
    assert ("((github.event.action == 'opened' || github.event.action == 'reopened' || "
            "github.event.action == 'synchronize') && "
            "(github.base_ref != 'factory-m0' || "
            "contains(github.event.pull_request.labels.*.name, 'deploy') || "
            "contains(github.event.pull_request.labels.*.name, 'deploy-to-dev')) || "
            "(github.event.action == 'labeled' && (github.event.label.name == 'deploy' || "
            "github.event.label.name == 'deploy-to-dev' || github.event.label.name == 'redeploy' && "
            ) in " ".join(caller["build-deploy"]["if"].split())
    # A skipped build must not skip the comment that says the environment is gone.
    assert "!cancelled()" in caller["pr-env-status"]["if"]
    assert caller["pr-env-comment"]["if"] == (
        "${{ !cancelled() && needs.pr-env-status.result == 'success' && needs.pr-env-status.outputs.status != '' }}")


def test_redeploy_rebuilds_and_redeploys_the_preview():
    caller = jobs("dev-build-deploy.yml")
    assert ("github.event.label.name == 'redeploy' && contains(github.event.pull_request.labels.*.name, 'deploy')"
            in caller["build-deploy"]["if"])
    assert ("github.event.action == 'labeled' && github.event.label.name == 'redeploy'"
            in caller["pr-env-status"]["if"])
    # The preview writer admits every labeled event except `deploy-to-dev`.
    writer = jobs("build-deploy.yml")["deploy-pr-env"]["if"]
    assert "(github.event.action != 'labeled' || github.event.label.name != 'deploy-to-dev')" in writer


def test_a_new_revision_stops_the_preview_suite():
    stop = jobs("dev-build-deploy.yml")["stop-pr-env-tests"]
    suite = jobs("build-deploy.yml")["integration-tests-pr-env"]
    assert stop["concurrency"] == suite["concurrency"] == PREVIEW_SUITE_GROUP
    assert "needs" not in stop
    assert stop["permissions"] == {}
    assert "github.event.action == 'synchronize'" in stop["if"]
    assert "github.event.action == 'unlabeled' && github.event.label.name == 'deploy'" in stop["if"]


def test_writers_hold_the_locks_and_superseded_builds_cancel():
    workflow = jobs("build-deploy.yml")
    assert workflow["deploy-pr-env"]["concurrency"] == {
        "group": "${{ github.workflow_ref }}-deploy-pr-env",
        "cancel-in-progress": False,
        "queue": "max",
    }
    # A PR caller's first attempt cancels a superseded build. A re-run keeps its
    # original event, which can name an older revision, so it waits instead. Push
    # callers never cancel.
    for job_id in ("build", "scan"):
        assert workflow[job_id]["concurrency"] == {
            "group": "${{ github.workflow_ref }}-" + job_id + "-${{ inputs.pr-environment && "
                     "(github.event.action == 'labeled' || github.event.action == 'unlabeled') && "
                     "github.run_id || 'revision' }}",
            "cancel-in-progress": "${{ inputs.pr-environment && github.run_attempt == '1' }}",
        }, job_id


GUARD_CASES = {
    # case: (DEPLOY_LABEL, live PR changes, event labels, skips)
    "test merge moved only": ("deploy", {}, ["deploy"], False),
    "head moved": ("deploy", {"head": "newer"}, ["deploy"], True),
    "closed": ("deploy", {"state": "closed"}, ["deploy"], True),
    "label removed": ("deploy", {"labels": []}, ["deploy"], True),
    "mixed case": ("deploy", {"labels": ["Deploy"]}, ["deploy"], False),
    "pin added": ("deploy", {"labels": ["deploy", "argocd-envs:x"]}, ["deploy"], True),
    "customer pin removed": ("deploy", {"labels": ["deploy"]}, ["deploy", "customer:example"], True),
    "fork head": ("deploy", {"repo": "fork/project"}, ["deploy"], True),
    "deploy-to-dev removed, deploy kept": ("deploy-to-dev", {"labels": ["deploy"]}, ["deploy", "deploy-to-dev"], True),
    "pin added on the dev lane": ("deploy-to-dev", {"labels": ["deploy-to-dev", "argocd-envs:x"]},
                                  ["deploy-to-dev"], False),
}


def fake_gh(tmp_path, script):
    gh = tmp_path / "gh"
    gh.write_text("#!/bin/sh\n" + script + "\n")
    gh.chmod(0o755)
    return {"PATH": f"{tmp_path}:{os.environ['PATH']}"}


@pytest.mark.parametrize("case", GUARD_CASES)
def test_each_queued_deploy_rechecks_the_live_pr(tmp_path, case):
    label, live, event_labels, skips = GUARD_CASES[case]
    freshness = jobs("build-deploy.yml")["deploy-pr-env"]["steps"][0]
    live_pr = tmp_path / "pull.json"
    live_pr.write_text(json.dumps({
        "state": live.get("state", "open"),
        # GitHub recomputes the test merge without a PR event; the guard ignores it.
        "merge_commit_sha": "recomputed",
        "head": {"sha": live.get("head", "head"), "repo": {"full_name": live.get("repo", "org/project")}},
        "labels": [{"name": name} for name in live.get("labels", event_labels)],
    }))
    output = tmp_path / "output"
    output.touch()
    result = run_shell(freshness["run"], fake_gh(tmp_path, 'cat "$LIVE_PR"') | {
        "LIVE_PR": str(live_pr), "GITHUB_REPOSITORY": "org/project", "GITHUB_EVENT_NAME": "pull_request",
        "GITHUB_OUTPUT": str(output), "GITHUB_SHA": "tested", "PR_NUMBER": "2", "HEAD_SHA": "head",
        "DEPLOY_LABEL": label, "EVENT_LABELS": json.dumps(event_labels),
    })
    assert result.returncode == 0, result.stderr
    assert ("superseded=true" in output.read_text()) is skips
    assert ("::warning title=PR changed::" in result.stdout) is skips


@pytest.mark.parametrize(("tip", "skips"), [("a" * 40, False), ("b" * 40, True), ("", False)])
def test_a_push_deploys_only_while_its_commit_is_the_branch_tip(tmp_path, tip, skips):
    freshness = next(step for step in jobs("build-deploy.yml")["deploy-argocd"]["steps"]
                     if step.get("id") == "freshness")
    git = tmp_path / "git"
    git.write_text('#!/bin/sh\nprintf "%s\\trefs/heads/staging\\n" "$TIP"\n')
    git.chmod(0o755)
    output = tmp_path / "output"
    output.touch()
    result = run_shell(freshness["run"], {
        "PATH": f"{tmp_path}:{os.environ['PATH']}", "TIP": tip, "GITHUB_EVENT_NAME": "push",
        "GITHUB_SHA": "a" * 40, "GITHUB_REF_NAME": "staging", "GITHUB_OUTPUT": str(output),
    })
    assert result.returncode == 0, result.stderr
    assert ("superseded=true" in output.read_text()) is skips
    notice = (f"::notice title=Deploy skipped::{'a' * 40} is no longer the tip of staging (now {tip}). "
              "That commit's run deploys instead.")
    assert (notice in result.stdout) is skips


def test_a_failed_pr_read_fails_the_deploy_instead_of_writing(tmp_path):
    freshness = jobs("build-deploy.yml")["deploy-pr-env"]["steps"][0]
    output = tmp_path / "output"
    output.touch()
    result = run_shell(freshness["run"], fake_gh(tmp_path, "exit 1") | {
        "GITHUB_REPOSITORY": "org/project", "GITHUB_EVENT_NAME": "pull_request", "GITHUB_OUTPUT": str(output),
        "PR_NUMBER": "2", "HEAD_SHA": "head", "DEPLOY_LABEL": "deploy", "EVENT_LABELS": '["deploy"]',
    })
    assert result.returncode != 0
    assert output.read_text() == ""


def test_every_writer_runs_one_guard_and_rechecks_after_the_rollout():
    workflow = jobs("build-deploy.yml")
    writer = workflow["deploy-pr-env"]
    freshness = writer["steps"][0]
    assert freshness["id"] == "freshness"
    assert freshness["env"]["EVENT_LABELS"] == "${{ toJson(github.event.pull_request.labels.*.name) }}"
    assert "merge_commit_sha" not in (WORKFLOWS / "build-deploy.yml").read_text()
    assert writer["env"]["DEPLOY_LABEL"] == "deploy"
    assert workflow["deploy-argocd"]["env"]["DEPLOY_LABEL"] == "deploy-to-dev"
    assert freshness in workflow["deploy-argocd"]["steps"]
    assert all("freshness.outputs.superseded" in step["if"] for step in writer["steps"][1:])
    argocd = next(step for step in writer["steps"] if step.get("id") == "argocd")
    assert argocd["uses"].startswith("mindsdb/github-actions/argocd-pr-env-deploy@")
    record = writer["steps"][-1]
    assert record["id"] == "rollout"
    assert record["if"] == "steps.freshness.outputs.superseded != 'true' && steps.argocd.outputs.obsolete != 'true'"
    assert (record["env"], record["run"]) == (freshness["env"], freshness["run"])
    assert writer["outputs"]["deployed"] == (
        "${{ steps.rollout.outcome == 'success' && steps.rollout.outputs.superseded != 'true' }}"
    )


@pytest.mark.parametrize(("labels", "status"), [(["deploy"], "up"), (["Deploy"], "up"), (["deploy-to-dev"], "absent")])
def test_the_environment_comment_reads_the_deploy_label_in_any_case(tmp_path, labels, status):
    step = jobs("dev-build-deploy.yml")["pr-env-status"]["steps"][0]
    live_pr = tmp_path / "pull.json"
    live_pr.write_text(json.dumps({"state": "open", "head": {"sha": "head"}, "labels": [{"name": n} for n in labels]}))
    output = tmp_path / "output"
    output.touch()
    result = run_shell(step["run"], fake_gh(tmp_path, 'cat "$LIVE_PR"') | {
        "LIVE_PR": str(live_pr), "GITHUB_REPOSITORY": "org/project", "GITHUB_OUTPUT": str(output),
        "PR_NUMBER": "2", "HEAD_SHA": "head", "DEPLOYED": "true",
    })
    assert result.returncode == 0, result.stderr
    assert output.read_text() == f"status={status}\n"


# Points the step's cowork remote at a local repository, fails the first FAILURES
# calls of the git command FAILING names, skips the waits, and passes every other
# call through.
# Actions runs a bash step with -e and pipefail.
COWORK_REMOTE_STUB = (
    "set -eo pipefail\n"
    "sleep() { :; }\n"
    'git() { if [[ "$*" == "-C tooling remote add origin https://github.com/mindsdb/cowork.git" ]]; then '
    'command git -C tooling remote add origin "$COWORK_URL"; '
    'elif [[ "$3" == "$FAILING" && $FAILURES -gt 0 ]]; then FAILURES=$((FAILURES - 1)); return 128; '
    'else command git "$@"; fi; }\n'
)
PAIRED_SCRIPT = "scripts/factory_paired_contract.py"


def factory_contract_steps():
    return {step.get("name"): step for step in jobs("dev-build-deploy.yml")["factory-contract"]["steps"]}


def cowork_origin(*, tmp_path, branches):
    """A local cowork whose branches each hold the given script text, or none."""
    origin = tmp_path / "cowork-origin"
    identity = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@invalid",
                "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@invalid"}

    def git(*args):
        subprocess.run(["git", "-C", str(origin), *args], check=True, capture_output=True, env={**os.environ, **identity})

    origin.mkdir()
    git("init", "-q", "-b", "root")
    git("config", "uploadpack.allowFilter", "true")
    git("config", "uploadpack.allowAnySHA1InWant", "true")
    git("commit", "-q", "--allow-empty", "-m", "root")
    for branch, script in branches.items():
        git("checkout", "-q", "-b", branch, "root")
        if script is not None:
            (origin / "scripts").mkdir(exist_ok=True)
            (origin / PAIRED_SCRIPT).write_text(script)
            git("add", "-A")
            git("commit", "-q", "-m", branch)
    return origin.as_uri()


def fetch_paired_script(*, tmp_path, branches, failing="", failures=0):
    step = factory_contract_steps()["Fetch the paired-test script from cowork"]
    return subprocess.run(
        ["bash", "-c", COWORK_REMOTE_STUB + step["run"]], cwd=tmp_path, capture_output=True, text=True, timeout=30,
        env={**os.environ, "FAILING": failing, "FAILURES": str(failures),
             "COWORK_URL": cowork_origin(tmp_path=tmp_path, branches=branches)},
    )


@pytest.mark.parametrize(("failing", "failures"), [("", 0), ("fetch", 2), ("show", 2)])
def test_factory_contract_takes_the_script_from_coworks_factory_m0(tmp_path, failing, failures):
    result = fetch_paired_script(
        tmp_path=tmp_path, branches={"factory-m0": "m0\n", "ci/paired-change": "branch\n"},
        failing=failing, failures=failures,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "factory_paired_contract.py").read_text() == "m0\n"
    assert result.stdout.startswith("Paired-test script from cowork factory-m0 at ")


def test_factory_contract_names_a_script_that_coworks_factory_m0_lacks(tmp_path):
    result = fetch_paired_script(tmp_path=tmp_path, branches={"factory-m0": None, "ci/paired-change": "branch\n"})
    assert result.returncode == 1
    assert "cowork's factory-m0 has no scripts/factory_paired_contract.py" in result.stdout
    assert not (tmp_path / "factory_paired_contract.py").exists()


@pytest.mark.parametrize("failing", ["fetch", "show"])
def test_factory_contract_fails_when_it_cannot_download_the_script(tmp_path, failing):
    result = fetch_paired_script(tmp_path=tmp_path, branches={"factory-m0": "m0\n"}, failing=failing, failures=3)
    assert result.returncode == 1
    assert "Paired-test script from cowork" not in result.stdout


def test_factory_contract_merges_both_sides_before_it_installs():
    steps = jobs("dev-build-deploy.yml")["factory-contract"]["steps"]
    named = factory_contract_steps()
    merge = named["Merge each side with its factory-m0"]
    assert merge["env"] == {"PR_HEAD": "${{ github.event.pull_request.head.sha }}", "HEAD_REF": "${{ github.head_ref }}"}
    assert merge["run"] == (
        'python3 factory_paired_contract.py prepare --pr-side cowork-server --server-head "$PR_HEAD"'
        ' --pair-branch "$HEAD_REF"'
    )
    order = [step.get("name") or step["uses"].split("@")[0] for step in steps]
    assert order == [
        "Fetch the paired-test script from cowork", "Merge each side with its factory-m0", "actions/setup-node",
        "astral-sh/setup-uv", "Run the paired Factory tests",
    ]
    assert named["Run the paired Factory tests"]["run"] == "python3 factory_paired_contract.py test"


def test_factory_contract_cannot_fail_and_leave_pr_tests_green():
    job = jobs("dev-build-deploy.yml")["factory-contract"]
    assert job["if"] == "github.base_ref == 'factory-m0'"
    assert "permissions" not in job
    for part in (job, *job["steps"]):
        assert "continue-on-error" not in part
    assert [step for step in job["steps"] if "if" in step] == []
    pr_tests = jobs("dev-build-deploy.yml")["pr-tests"]
    assert "factory-contract" in pr_tests["needs"]
    assert pr_tests["steps"][0]["env"]["FACTORY_CONTRACT"] == "${{ needs.factory-contract.result }}"
