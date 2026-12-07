"""Exercise the actual terminal PR check and deployment admission steps from Actions."""

import json
import os
import shlex
import subprocess
from pathlib import Path

import pytest
import yaml


WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def jobs(name):
    return yaml.safe_load((WORKFLOWS / name).read_text())["jobs"]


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
        ({"BASE": "main", "FINAL_LOCK": "skipped"}, False),
        ({"REUSE": "true", "SERVICES": "skipped", "STAGING_URL": "source", "PROMOTION_RESULT": "success"}, True),
        ({"REUSE": "true", "SERVICES": "skipped", "STAGING_URL": "source", "PROMOTION_RESULT": "failure"}, False),
    ],
)
def test_pr_tests_requires_its_fresh_or_forwarded_groups(tmp_path, overrides, passes):
    env = dict(
        GITHUB_STEP_SUMMARY=str(tmp_path / "summary"), BASE="staging",
        ORDINARY="false", REUSE="false", UNITS="success", SERVICES="success",
        WHEELS="success", CODEQL="success", LINT="success", FINAL_LOCK="skipped",
        ORDINARY_RESULT="skipped", PROMOTION_RESULT="skipped", STAGING_URL="", ORDINARY_URL="",
    )
    terminal = jobs("dev-build-deploy.yml")["pr-tests"]
    assert terminal["if"] == "always()"
    assert terminal["steps"][-1]["if"] == "cancelled()"
    assert run_shell(terminal["steps"][-1]["run"], {}).returncode != 0
    result = run_shell(terminal["steps"][0]["run"], env | overrides)
    assert (result.returncode == 0) is passes, result.stderr


@pytest.mark.parametrize(("url", "source_result", "passes"), [
    ("source", "success", True), ("", "success", False), ("source", "cancelled", False),
])
def test_label_claim_requires_the_ordinary_source(tmp_path, url, source_result, passes):
    env = {name: "skipped" for name in ("UNITS", "SERVICES", "WHEELS", "CODEQL", "LINT", "FINAL_LOCK")}
    env.update(GITHUB_STEP_SUMMARY=str(tmp_path / "summary"),
               ORDINARY="true", ORDINARY_URL=url, ORDINARY_RESULT=source_result)
    result = run_shell(jobs("dev-build-deploy.yml")["pr-tests"]["steps"][0]["run"], env)
    assert (result.returncode == 0) is passes, result.stderr


def test_eligible_staging_group_covers_every_native_and_broad_job():
    workflow = jobs("tests-unit.yml")
    verify = jobs("dev-build-deploy.yml")["promotion-evidence"]["steps"][-1]
    argv = shlex.split(verify["run"])
    source_groups = {argv[i + 1] for i, arg in enumerate(argv) if arg == "--group"}
    shard_ids = [shard["number"] for shard in workflow["unit-test-shards"]["strategy"]["matrix"]["include"]]
    native_os = workflow["export-tests-desktop"]["strategy"]["matrix"]["os"]
    assert source_groups == {
        "service-tests / service-tests", "unit-tests / collect-tests", "unit-tests / unit-tests",
        "unit-tests / builtin-skills-manifest", *(f"unit-tests / unit-test-shards-{n}" for n in shard_ids),
        *(f"unit-tests / export-tests-desktop ({os_name})" for os_name in native_os),
    }
    assert "if" not in workflow["builtin-skills-manifest"]
    assert workflow["unit-tests"]["if"] == "always()"


@pytest.mark.parametrize(("approved", "state", "head", "merge", "labels"), [
    (True, "open", "newest", "merge", ["deploy"]), (False, "open", "older", "merge", ["deploy"]),
    (False, "open", "newest", "merge", []), (False, "closed", "newest", "merge", ["deploy"]),
    (False, "open", "newest", "outdated", ["deploy"]),
])
def test_each_queued_preview_rechecks_the_live_revision(tmp_path, approved, state, head, merge, labels):
    writer = jobs("build-deploy.yml")["deploy-pr-env"]
    freshness = writer["steps"][0]
    assert all("freshness.outputs.superseded" in step["if"] for step in writer["steps"][1:])
    assert freshness in jobs("build-deploy.yml")["deploy-argocd"]["steps"]
    fake_gh = tmp_path / "gh"
    fake_gh.write_text('#!/bin/sh\ncat "$LIVE_PR"\n')
    fake_gh.chmod(0o755)
    live_pr = tmp_path / "pull.json"
    live_pr.write_text(json.dumps({
        "state": state, "merge_commit_sha": "merge", "head": {"sha": "newest", "repo": {"full_name": "org/project"}},
        "labels": [{"name": name} for name in labels],
    }))
    output = tmp_path / "output"
    output.touch()
    result = run_shell(freshness["run"], {
        "PATH": f"{tmp_path}:{os.environ['PATH']}", "LIVE_PR": str(live_pr),
        "GITHUB_REPOSITORY": "org/project", "GITHUB_EVENT_NAME": "pull_request",
        "GITHUB_OUTPUT": str(output), "PR_NUMBER": "2", "GITHUB_SHA": merge, "DEPLOY_LABEL": "deploy", "HEAD_SHA": head,
    })
    assert result.returncode == 0, result.stderr
    assert ("superseded=true" not in output.read_text()) is approved
