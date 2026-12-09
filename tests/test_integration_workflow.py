"""Contract tests for permanent-environment integration workflow wiring."""

from pathlib import Path

import pytest
import yaml

from tests.integration import test_post_deploy


ROOT = Path(__file__).resolve().parents[1]
BUILD_DEPLOY = (ROOT / ".github/workflows/build-deploy.yml").read_text()
INTEGRATION = (ROOT / ".github/workflows/tests-integration.yml").read_text()
PUBLISH = (ROOT / ".github/workflows/publish.yml").read_text()
README = (ROOT / "README.md").read_text()


@pytest.fixture(autouse=True)
def _canonical_prod_cowork_target(monkeypatch) -> None:
    """Standing-identity tests start from the one permitted key destination."""
    monkeypatch.setenv("COWORK_BASE_URL", test_post_deploy.PROD_COWORK_BASE_URL)


def test_every_job_runs_on_a_github_hosted_runner() -> None:
    """No workflow names a runner inside a cluster, or lets a caller pick one."""
    workflows = ROOT / ".github/workflows"
    for path in sorted(workflows.glob("*.y*ml")):
        jobs = yaml.safe_load(path.read_text(encoding="utf-8")).get("jobs", {})
        for job_id, job in jobs.items():
            if "runs-on" not in job:
                continue
            runs_on = str(job["runs-on"])
            assert runs_on == "${{ matrix.os }}" or runs_on.endswith("-latest"), (
                f"{path.name}:{job_id} runs on {runs_on}"
            )
    # The linter config declares no self-hosted runner labels.
    actionlint = yaml.safe_load((ROOT / ".github/actionlint.yaml").read_text(encoding="utf-8"))
    assert "self-hosted-runner" not in actionlint


def test_a_stalled_suite_ends_within_half_an_hour() -> None:
    """The PR, staging, and production callers all wait on this one job."""
    suite = yaml.safe_load(INTEGRATION)["jobs"]["integration-tests"]
    assert suite["timeout-minutes"] == 30


def test_the_cross_replica_test_skips_where_no_pod_is_reachable(monkeypatch) -> None:
    """CI cannot reach a pod, so the test skips even where skips are failures."""
    monkeypatch.setenv("COWORK_REQUIRE_INTEGRATION", "true")
    monkeypatch.delenv("COWORK_BASE_URL_A", raising=False)
    monkeypatch.delenv("COWORK_BASE_URL_B", raising=False)

    with pytest.raises(pytest.skip.Exception, match="two reachable pods"):
        test_post_deploy.test_reconnect_works_on_the_other_replica("conversation", {})


def test_provisioning_sends_the_access_service_token_as_a_pair(monkeypatch) -> None:
    monkeypatch.delenv("TEST_USER_CF_ACCESS_CLIENT_ID", raising=False)
    monkeypatch.delenv("TEST_USER_CF_ACCESS_CLIENT_SECRET", raising=False)
    assert test_post_deploy._access_headers() == {}

    monkeypatch.setenv("TEST_USER_CF_ACCESS_CLIENT_ID", "caller-id")
    with pytest.raises(pytest.fail.Exception, match="are a pair"):
        test_post_deploy._access_headers()

    monkeypatch.setenv("TEST_USER_CF_ACCESS_CLIENT_SECRET", "caller-secret")
    assert test_post_deploy._access_headers() == {
        "CF-Access-Client-Id": "caller-id",
        "CF-Access-Client-Secret": "caller-secret",
    }


def test_prod_build_deploy_refuses_a_non_main_dispatch() -> None:
    """A branch-selected manual run must not enter the production workflow."""
    build_deploy = PUBLISH.split("  build-deploy:\n", 1)[1].split("\n  release:\n", 1)[
        0
    ]

    assert "push:\n    branches: [main]" in PUBLISH
    assert "build-environment: production" in build_deploy
    assert "if: github.ref == 'refs/heads/main'" in build_deploy


def test_prod_standing_key_docs_require_authoritative_environment_guards() -> None:
    """The workflow guard must not be presented as protection for the key."""
    normalized_readme = " ".join(README.split())
    for required in (
        "The identity is a dedicated account, never a person's",
        "Never add the address to the staff roster",
        "organization's UUID as `/v1/authenticate/` returns it",
        "can_admins_bypass: false",
        "only entry is the `main` branch",
        "Workflow code is therefore defense in depth, not the authority",
        "protected_branches: false",
        "custom_branch_policies: true",
        "deployment-branch-policies",
    ):
        assert required in normalized_readme


def test_all_permanent_environments_fail_on_missing_prerequisites() -> None:
    """Production must not turn nine skipped post-deploy tests into green CI."""
    assert "dev|staging|prod) enforce=true ;;" in INTEGRATION


def test_prod_uses_a_standing_identity_without_provisioner_fallback() -> None:
    """The prod branch must never mutate the fixed emailsink user."""
    assert '[[ "$DEPLOY_ENV" == "prod" ]]' in INTEGRATION
    assert "COWORK_TEST_IDENTITY_MODE=standing" in INTEGRATION
    non_prod_step, prod_step = INTEGRATION.split(
        "- name: Run integration tests (non-prod)", 1
    )[1].split("- name: Run integration tests (prod)", 1)
    assert "TEST_USER_PROVISION_SECRET" in non_prod_step
    assert "COWORK_TEST_API_KEY" not in non_prod_step
    assert "TEST_USER_PROVISION_SECRET" not in prod_step
    assert "COWORK_TEST_API_KEY: ${{ secrets.COWORK_TEST_API_KEY }}" in prod_step
    assert "COWORK_TEST_USER_EMAIL: ${{ vars.COWORK_TEST_USER_EMAIL }}" in prod_step
    assert "COWORK_TEST_ORG_ID: ${{ vars.COWORK_TEST_ORG_ID }}" in prod_step


def test_prod_inputs_are_named_once_before_the_suite_runs() -> None:
    """A missing prod credential is named once, not once per test.

    Without this the first signal is seven identical session-fixture errors,
    which reads as a broken suite rather than as unset configuration. That is
    how prod run 34790453832 reported it.

    The preflight sits ABOVE the non-prod run step so it stays outside the
    window test_prod_uses_a_standing_identity_without_provisioner_fallback
    asserts is free of the prod key name.
    """
    marker = "- name: Check the prod standing-identity inputs"
    assert marker in INTEGRATION
    preflight = INTEGRATION.split(marker, 1)[1].split(
        "- name: Run integration tests (non-prod)", 1
    )[0]
    assert "if: inputs.deploy-env == 'prod'" in preflight
    for name in ("COWORK_TEST_API_KEY", "COWORK_TEST_USER_EMAIL", "COWORK_TEST_ORG_ID"):
        assert name in preflight
    assert "::error::Required prod integration inputs are empty" in preflight


def test_standing_identity_mode_fails_before_a_configured_provisioner(
    monkeypatch,
) -> None:
    monkeypatch.setenv("COWORK_REQUIRE_INTEGRATION", "true")
    monkeypatch.setenv("COWORK_TEST_IDENTITY_MODE", "standing")
    monkeypatch.delenv("COWORK_TEST_API_KEY", raising=False)
    monkeypatch.delenv("COWORK_TEST_USER_EMAIL", raising=False)
    monkeypatch.delenv("COWORK_TEST_ORG_ID", raising=False)
    monkeypatch.setenv(
        "TEST_USER_PROVISION_URL",
        "http://auth.prod.svc.cluster.local/v1/internal/test-users/",
    )
    monkeypatch.setenv("TEST_USER_PROVISION_SECRET", "must-not-be-sent")
    monkeypatch.setattr(
        test_post_deploy.httpx,
        "post",
        lambda *_args, **_kwargs: pytest.fail("prod fell back to provisioning"),
    )
    monkeypatch.setattr(
        test_post_deploy.httpx,
        "get",
        lambda *_args, **_kwargs: pytest.fail("incomplete identity reached auth"),
    )

    with pytest.raises(pytest.fail.Exception, match="standing requires"):
        test_post_deploy._provision_identity()


@pytest.mark.parametrize(
    "base_url",
    [
        "https://attacker.example",
        "http://cowork.mindshub.ai",
        "https://cowork.mindshub.ai.evil.example",
        "https://cowork.mindshub.ai/other",
    ],
)
def test_prod_standing_identity_rejects_a_different_target_before_network(
    monkeypatch, base_url
) -> None:
    monkeypatch.setenv("COWORK_REQUIRE_INTEGRATION", "true")
    monkeypatch.setenv("COWORK_TEST_IDENTITY_MODE", "standing")
    monkeypatch.setenv("COWORK_BASE_URL", base_url)
    monkeypatch.setenv("COWORK_TEST_API_KEY", "mdb_deadbeef.must-not-be-sent")
    monkeypatch.setenv("COWORK_TEST_USER_EMAIL", "cowork-ci@mindshub.ai")
    monkeypatch.setenv("COWORK_TEST_ORG_ID", "org-id")
    monkeypatch.setattr(
        test_post_deploy.httpx,
        "get",
        lambda *_args, **_kwargs: pytest.fail(
            "network reached before production target validation"
        ),
    )

    with pytest.raises(pytest.fail.Exception, match="refusing to send"):
        test_post_deploy._provision_identity()


@pytest.mark.parametrize(
    "email",
    [
        "cowork-postdeploy@emailsink.dev",
        "cowork-ci@mindsdb.com",
        "attacker@example.com",
    ],
)
def test_prod_standing_identity_rejects_an_uncontrolled_email_before_network(
    monkeypatch, email
) -> None:
    monkeypatch.setenv("COWORK_REQUIRE_INTEGRATION", "true")
    monkeypatch.setenv("COWORK_TEST_IDENTITY_MODE", "standing")
    monkeypatch.setenv("COWORK_TEST_API_KEY", "mdb_deadbeef.must-not-be-sent")
    monkeypatch.setenv("COWORK_TEST_USER_EMAIL", email)
    monkeypatch.setenv("COWORK_TEST_ORG_ID", "org-id")
    monkeypatch.setattr(
        test_post_deploy.httpx,
        "get",
        lambda *_args, **_kwargs: pytest.fail(
            "network reached before configured-email validation"
        ),
    )

    with pytest.raises(pytest.fail.Exception) as failure:
        test_post_deploy._provision_identity()
    assert str(failure.value) == (
        "COWORK_TEST_USER_EMAIL must use a controlled, non-staff @mindshub.ai "
        "account; @emailsink.dev and the staff @mindsdb.com domain are not "
        "permitted in prod. COWORK_REQUIRE_INTEGRATION is set, so this "
        "environment is supposed to have it and the absence is a defect rather "
        "than a skip."
    )


def test_prod_standing_identity_is_resolved_live_without_a_mutating_post(
    monkeypatch,
) -> None:
    monkeypatch.setenv("COWORK_REQUIRE_INTEGRATION", "true")
    monkeypatch.setenv("COWORK_TEST_IDENTITY_MODE", "standing")
    monkeypatch.setenv("COWORK_TEST_API_KEY", "mdb_deadbeef.dedicated-key")
    monkeypatch.setenv("COWORK_TEST_USER_EMAIL", "cowork-ci@mindshub.ai")
    monkeypatch.setenv("COWORK_TEST_ORG_ID", "org-id")
    monkeypatch.setenv(
        "TEST_USER_PROVISION_URL",
        "http://auth.prod.svc.cluster.local/v1/internal/test-users/",
    )
    monkeypatch.setenv("TEST_USER_PROVISION_SECRET", "must-not-be-sent")
    calls = []

    class Response:
        status_code = 200
        headers = {"X-Billing-Segment": "free"}

        @staticmethod
        def json():
            return {
                "valid": True,
                "auth_method": "api_key",
                "key_type": "user",
                "key_prefix": "mdb_deadbeef",
                "email": "cowork-ci@mindshub.ai",
                "user_id": "user-id",
                "organization_id": "org-id",
                "entitlements": {"permissions": {"admin": {"hub": False}}},
            }

    def get(url, **kwargs):
        calls.append((url, kwargs))
        return Response()

    monkeypatch.setattr(test_post_deploy.httpx, "get", get)
    monkeypatch.setattr(
        test_post_deploy.httpx,
        "post",
        lambda *_args, **_kwargs: pytest.fail("prod fell back to provisioning"),
    )

    identity = test_post_deploy._provision_identity()

    assert identity == {
        "api_key": "mdb_deadbeef.dedicated-key",
        "email": "cowork-ci@mindshub.ai",
        "user_id": "user-id",
        "organization_id": "org-id",
    }
    assert len(calls) == 1
    assert calls[0][0] == test_post_deploy.PROD_AUTHENTICATE_URL
    assert calls[0][1]["follow_redirects"] is False
    assert (
        calls[0][1]["headers"]["Authorization"] == "Bearer mdb_deadbeef.dedicated-key"
    )


@pytest.mark.parametrize(
    ("hub_admin", "billing_segment", "message"),
    [
        (True, "free", "Hub admin"),
        (False, "employee", "non-employee"),
    ],
)
def test_prod_standing_identity_rejects_privileged_principal(
    monkeypatch,
    hub_admin,
    billing_segment,
    message,
) -> None:
    monkeypatch.setenv("COWORK_REQUIRE_INTEGRATION", "true")
    monkeypatch.setenv("COWORK_TEST_IDENTITY_MODE", "standing")
    monkeypatch.setenv("COWORK_TEST_API_KEY", "mdb_deadbeef.dedicated-key")
    monkeypatch.setenv("COWORK_TEST_USER_EMAIL", "cowork-ci@mindshub.ai")
    monkeypatch.setenv("COWORK_TEST_ORG_ID", "org-id")

    class Response:
        status_code = 200
        headers = {"X-Billing-Segment": billing_segment}

        @staticmethod
        def json():
            return {
                "valid": True,
                "auth_method": "api_key",
                "key_type": "user",
                "key_prefix": "mdb_deadbeef",
                "email": "cowork-ci@mindshub.ai",
                "user_id": "user-id",
                "organization_id": "org-id",
                "entitlements": {"permissions": {"admin": {"hub": hub_admin}}},
            }

    monkeypatch.setattr(
        test_post_deploy.httpx, "get", lambda *_args, **_kwargs: Response()
    )
    monkeypatch.setattr(
        test_post_deploy.httpx,
        "post",
        lambda *_args, **_kwargs: pytest.fail("prod fell back to provisioning"),
    )

    with pytest.raises(pytest.fail.Exception, match=message):
        test_post_deploy._provision_identity()


@pytest.mark.parametrize(
    ("auth_method", "key_type", "key_prefix"),
    [
        ("api_key", None, "mdb_deadbeef"),
        ("api_key", "instance", "mdb_deadbeef"),
        ("api_key", "turn", "mdb_deadbeef"),
        ("jwt", "user", None),
        ("api_key", "user", None),
        ("api_key", "user", "mdb_different"),
    ],
)
def test_prod_standing_identity_rejects_a_non_user_api_key(
    monkeypatch, auth_method, key_type, key_prefix
) -> None:
    monkeypatch.setenv("COWORK_REQUIRE_INTEGRATION", "true")
    monkeypatch.setenv("COWORK_TEST_IDENTITY_MODE", "standing")
    monkeypatch.setenv("COWORK_TEST_API_KEY", "mdb_deadbeef.dedicated-key")
    monkeypatch.setenv("COWORK_TEST_USER_EMAIL", "cowork-ci@mindshub.ai")
    monkeypatch.setenv("COWORK_TEST_ORG_ID", "org-id")

    class Response:
        status_code = 200
        headers = {"X-Billing-Segment": "free"}

        @staticmethod
        def json():
            return {
                "valid": True,
                "auth_method": auth_method,
                "key_type": key_type,
                "key_prefix": key_prefix,
                "email": "cowork-ci@mindshub.ai",
                "user_id": "user-id",
                "organization_id": "org-id",
                "entitlements": {"permissions": {"admin": {"hub": False}}},
            }

    monkeypatch.setattr(
        test_post_deploy.httpx,
        "get",
        lambda *_args, **_kwargs: Response(),
    )

    with pytest.raises(pytest.fail.Exception, match="standing user API key"):
        test_post_deploy._provision_identity()


def test_prod_standing_identity_rejects_a_non_mindsdb_key_before_network(
    monkeypatch,
) -> None:
    monkeypatch.setenv("COWORK_REQUIRE_INTEGRATION", "true")
    monkeypatch.setenv("COWORK_TEST_IDENTITY_MODE", "standing")
    monkeypatch.setenv("COWORK_TEST_API_KEY", "not-a-mindsdb-key")
    monkeypatch.setenv("COWORK_TEST_USER_EMAIL", "cowork-ci@mindshub.ai")
    monkeypatch.setenv("COWORK_TEST_ORG_ID", "org-id")
    monkeypatch.setattr(
        test_post_deploy.httpx,
        "get",
        lambda *_args, **_kwargs: pytest.fail("invalid key reached auth"),
    )

    with pytest.raises(pytest.fail.Exception, match="beginning with mdb_"):
        test_post_deploy._provision_identity()


def test_prod_standing_identity_rejects_a_different_organization(monkeypatch) -> None:
    monkeypatch.setenv("COWORK_REQUIRE_INTEGRATION", "true")
    monkeypatch.setenv("COWORK_TEST_IDENTITY_MODE", "standing")
    monkeypatch.setenv("COWORK_TEST_API_KEY", "mdb_deadbeef.dedicated-key")
    monkeypatch.setenv("COWORK_TEST_USER_EMAIL", "cowork-ci@mindshub.ai")
    monkeypatch.setenv("COWORK_TEST_ORG_ID", "dedicated-org-id")

    class Response:
        status_code = 200
        headers = {"X-Billing-Segment": "free"}

        @staticmethod
        def json():
            return {
                "valid": True,
                "auth_method": "api_key",
                "key_type": "user",
                "key_prefix": "mdb_deadbeef",
                "email": "cowork-ci@mindshub.ai",
                "user_id": "user-id",
                "organization_id": "different-live-org-id",
                "entitlements": {"permissions": {"admin": {"hub": False}}},
            }

    monkeypatch.setattr(
        test_post_deploy.httpx,
        "get",
        lambda *_args, **_kwargs: Response(),
    )

    with pytest.raises(pytest.fail.Exception, match="different organization"):
        test_post_deploy._provision_identity()
