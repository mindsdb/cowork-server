"""The /api Ingress authenticates people only, so a turn key is refused.

The ingress `auth-url` points nginx at auth's forward-auth endpoint. The generic
`/v1/authenticate/` accepts a turn key, which every scratchpad cell in a cloud
turn can read; `/v1/person/authenticate/` refuses it. Pointing the gate at the
person endpoint stops cell code from calling this API as the turn's member.

dev, staging and prod all use the person endpoint; the base `values.yaml` keeps
the per-environment placeholder.
"""
from __future__ import annotations

from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parents[1] / "deployment" / "cowork-server"

AUTH_URL = "nginx.ingress.kubernetes.io/auth-url"
PERSON_SUFFIX = "/v1/person/authenticate/"


def _auth_url(values_name: str) -> str:
    deployment = yaml.safe_load((CHART / values_name).read_text())["deployment"]
    return deployment["ingress"]["annotations"][AUTH_URL]


def test_dev_and_staging_authenticate_people_only():
    for name in ("values-dev.yaml", "values-staging.yaml"):
        assert _auth_url(name).endswith(PERSON_SUFFIX), name


def test_prod_authenticates_people_only():
    assert _auth_url("values-prod.yaml").endswith(PERSON_SUFFIX)


def test_the_base_keeps_the_per_environment_placeholder():
    # The base value is a placeholder each environment overrides; no environment
    # should silently inherit a real authenticate endpoint from it.
    base = yaml.safe_load((CHART / "values.yaml").read_text())["deployment"]
    assert base["ingress"]["annotations"][AUTH_URL] == "auth-url"
