"""The cowork-server chart's values: datasource switches, the draft-preview
host, the pod's shutdown and who may reach the pod.

Cloud datasource grants for hosted turns sit behind ``COWORK_TURN_DATASOURCE_ENABLED``
and ``COWORK_DATASOURCE_CAPABILITIES``. Three facts about the values files hold
the rollout together, and each fails quietly on its own:

- Each switch is a scalar under ``deployment:``, ``datasourceTurnsEnabled`` and
  ``datasourceCapabilities``, rendered into one env entry. The base leaves both
  off, and only the environments this file lists may set them. A PR environment
  composes the base alone, and an environment declaring the env name itself
  would render it twice.
- The producer identity must come from the shared ``datasource-service-keys``
  bundle and never from the legacy shared internal secret. auth's chart guard
  covers auth's own references only, so a renamed bundle or key is caught here
  on this side. The references are optional: without the Secret the producer
  raises ``ProductPermissionUnavailable`` on the first datasource turn, which is
  the same closed door, and a namespace that has no bundle yet still deploys.
- No env name may be declared twice across the base and a per-environment
  file: a duplicate renders fine and then either fails the upgrade or silently
  empties the variable. The controller's guard exists because that emptied its
  worker image in prod; this chart had no such guard.

The draft-preview host is one Ingress, one container port and the
``COWORK_DRAFT_*`` variables, all in the base and templated from two
per-environment names, ``draftHost`` and ``webOrigin``. None of them fails at
render time when they disagree: a wrong port answers 502, a host the listener
does not know answers 404 (``draft_host_unknown``), a host outside the web
build's list is refused by the page, and a wrong web origin blocks the frame
(CSP frame-ancestors). So the tests pin every reference to its one name, keep
the per-environment files to the names alone, and pin the names themselves.

The shutdown values hold answers in progress through a rollout
(README.md, "What a shutdown does to answers in progress"). Each environment
renders the base values with its own file merged over them, and a PR
environment renders the base alone, so each is checked as rendered:

- No values file sets the image's command or args, which would replace the
  Dockerfile's CMD and its uvicorn drain bound, and none sets a ``UVICORN_*``
  variable, which uvicorn reads as an option outside the command.
- The preStop sleep keeps the pod serving while the ingress stops routing to it.
- The grace period covers the preStop, the pre-drain, uvicorn's bound and the
  lifespan teardown's bounded waits, each read from where it is set.
- A rollout starts every new pod before it stops an old one.

The probes keep a slow dependency from restarting or unrouting the pod:
readiness reads ``/api/v1/health/ready`` and liveness ``/api/v1/health/live``,
neither of which touches the database, the file store or settings, and the
liveness delay leaves the boot room to finish. The ``deployment`` subchart
that renders them is pinned to one version, so a new release of it can't
change them unreviewed.

The NetworkPolicy decides who may reach the pod. dev, staging and prod each
turn it on and set nothing else in it, the base keeps it off, and every
rendering admits only the labeled ingress controller pods in
``infrastructure``.

The ingress's body limit is the server's largest body cap, so the ingress
never refuses a body the server would take.
"""

from __future__ import annotations

import inspect
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import pytest
import yaml

from _hosted_command import graceful_shutdown_seconds, hosted_command, image_cmd, image_env
from cowork.common.settings.app_settings import AppSettings, TurnQueueSettings
from cowork.services.connectors.datasource_capabilities import DatasourceManifest, load_datasource_capabilities

CHART = Path(__file__).resolve().parents[1] / "deployment" / "cowork-server"
BASE = CHART / "values.yaml"
ENVIRONMENTS = sorted(CHART.glob("values-*.yaml"))
ENV_KEYS = ("globalEnvs", "globalEnvsSecondary", "extraEnvs")
BUNDLE = "datasource-service-keys"
FLAG = "COWORK_TURN_DATASOURCE_ENABLED"
CAPABILITIES = "COWORK_DATASOURCE_CAPABILITIES"
# Environments the release gate has switched datasource grants on in; the
# gate's own change adds the environment here and sets both deployment scalars
# in its values file.
ENABLED_ENVIRONMENTS: frozenset[str] = frozenset({"staging", "prod"})
LABELS_FLAG = "COWORK_TURN_DATASOURCE_LABELS_ENABLED"
DRAFTS_FLAG = "COWORK_TURN_CONNECTOR_DRAFTS_ENABLED"
CUSTOM_API_FLAG = "COWORK_TURN_CUSTOM_API_ENABLED"
# Environments where auth, the inference gateway and the pod's anton serve custom
# API connections; the change that turns one on adds it here and to its values file.
CUSTOM_API_ENVIRONMENTS: frozenset[str] = frozenset({"staging", "prod"})
CUSTOM_MCP_FLAG = "COWORK_TURN_CUSTOM_MCP_ENABLED"
# Environments whose turns carry custom MCP servers; the change that turns one on
# adds it here and to its values file, after auth's and the gateway's switch.
CUSTOM_MCP_ENVIRONMENTS: frozenset[str] = frozenset({"staging"})
# The exact methods each enabled environment offers.
OFFERED_METHODS: dict[str, frozenset[str]] = {
    "staging": frozenset({"mysql:host-password", "postgres:host-port"}),
    "prod": frozenset({"mysql:host-password", "postgres:host-port"}),
}
# The draft host of each environment. cowork's web build frames exactly these
# (src/shared/draft-link-origins.ts there) and refuses a link to any other.
DRAFT_HOSTS = {
    "dev": "draft-dev.mindshub.co",
    "staging": "draft-staging.mindshub.co",
    "prod": "draft.mindshub.co",
}
DRAFT_HOST = "{{ $.Values.draftHost }}"
# The browser router each environment's web app calls: its own host under
# /browser, where the router is served.
BROWSER_ROUTER_URLS = {
    "dev": "https://cowork.dev.mindshub.ai/browser",
    "staging": "https://cowork.staging.mindshub.ai/browser",
    "prod": "https://cowork.mindshub.ai/browser",
}
# The Ingress refuses to render without a host, which would make it a catch-all.
REQUIRED_DRAFT_HOST = '{{ required "set deployment.draftHost to enable ingress_secondary" $.Values.draftHost }}'


@dataclass(frozen=True)
class _Env:
    name: str
    value: str | None = None
    secret: str | None = None
    key: str | None = None
    optional: bool = False


def _block(path: Path, key: str) -> dict:
    """One top-level block of a values file, such as ``deployment:``."""
    return (yaml.safe_load(path.read_text()) or {}).get(key) or {}


def _deployment(path: Path) -> dict:
    """The ``deployment:`` block of a values file, the subchart's own values."""
    return _block(path, "deployment")


def _env(path: Path) -> list[_Env]:
    """Every entry of the three env lists the subchart renders into the container."""
    entries: list[_Env] = []
    deployment = _deployment(path)
    for key in ENV_KEYS:
        for raw in deployment.get(key) or []:
            if not isinstance(raw, dict) or "name" not in raw:
                continue
            ref = (raw.get("valueFrom") or {}).get("secretKeyRef") or {}
            entries.append(
                _Env(
                    name=raw["name"],
                    value=raw.get("value"),
                    secret=ref.get("name"),
                    key=ref.get("key"),
                    optional=ref.get("optional") is True,
                )
            )
    return entries


def _entry(entries: list[_Env], name: str) -> _Env:
    matches = [entry for entry in entries if entry.name == name]
    assert len(matches) == 1, f"expected {name} once, found {len(matches)}"
    return matches[0]


@pytest.fixture(scope="module")
def base() -> list[_Env]:
    return _env(BASE)


@pytest.mark.parametrize("name", [
    "COWORK_PUSH_ENABLED",
    "COWORK_PUSH_APNS_TOPIC",
    "COWORK_PUSH_APNS_KEY_P8",
    "COWORK_PUSH_APNS_KEY_ID",
    "COWORK_PUSH_APNS_TEAM_ID",
    "COWORK_PUSH_FCM_SERVICE_ACCOUNT_JSON",
])
def test_push_settings_use_optional_secret_keys(base, name):
    assert _entry(base, name) == _Env(
        name=name, secret="cowork-push", key=name, optional=True,
    )
    for env_values in ENVIRONMENTS:
        assert not [entry for entry in _env(env_values) if entry.name == name], (
            f"{env_values.name} overrides the shared push secret reference"
        )


def test_datasource_grants_are_off_in_the_base_and_on_only_where_the_gate_passed(base):
    assert _deployment(BASE)["datasourceTurnsEnabled"] == "false"
    assert _entry(base, FLAG).value == "{{ $.Values.datasourceTurnsEnabled }}"
    for env_values in ENVIRONMENTS:
        environment = env_values.stem.removeprefix("values-")
        expected = "true" if environment in ENABLED_ENVIRONMENTS else None
        assert _deployment(env_values).get("datasourceTurnsEnabled") == expected, f"{env_values.name} flips the grants"
        assert not [e for e in _env(env_values) if e.name == FLAG], (
            f"{env_values.name} declares {FLAG}; set deployment.datasourceTurnsEnabled instead"
        )


def test_connection_labels_are_on_in_the_base_and_an_environment_may_only_opt_out(base):
    """Labels act only where grants are on, so the base turns them on everywhere;
    an environment's values file may set "false" as its rollback, nothing else."""
    assert _deployment(BASE)["datasourceLabelsEnabled"] == "true"
    assert _entry(base, LABELS_FLAG).value == "{{ $.Values.datasourceLabelsEnabled }}"
    for env_values in ENVIRONMENTS:
        assert _deployment(env_values).get("datasourceLabelsEnabled") in (None, "false"), (
            f"{env_values.name} sets datasourceLabelsEnabled to something other than the \"false\" rollback"
        )
        assert not [e for e in _env(env_values) if e.name == LABELS_FLAG], (
            f"{env_values.name} declares {LABELS_FLAG}; set deployment.datasourceLabelsEnabled instead"
        )


def test_connector_drafts_are_on_in_the_base_and_an_environment_may_only_opt_out(base):
    """Templates are on in every environment from the base; an environment's
    values file may set "false" as its rollback, nothing else."""
    assert _deployment(BASE)["connectorDraftsEnabled"] == "true"
    assert _entry(base, DRAFTS_FLAG).value == "{{ $.Values.connectorDraftsEnabled }}"
    for env_values in ENVIRONMENTS:
        assert _deployment(env_values).get("connectorDraftsEnabled") in (None, "false"), (
            f"{env_values.name} sets connectorDraftsEnabled to something other than the \"false\" rollback"
        )
        assert not [e for e in _env(env_values) if e.name == DRAFTS_FLAG], (
            f"{env_values.name} declares {DRAFTS_FLAG}; set deployment.connectorDraftsEnabled instead"
        )


def test_custom_api_turns_are_off_in_the_code_and_the_base_and_on_only_where_listed(base, monkeypatch):
    """Turns carry custom connections only where auth, the gateway and the pod's anton
    serve them; a PR environment, which renders the base alone, stays off."""
    monkeypatch.delenv(CUSTOM_API_FLAG, raising=False)
    assert TurnQueueSettings().custom_api_enabled is False
    assert _deployment(BASE)["customApiTurnsEnabled"] == "false"
    assert _entry(base, CUSTOM_API_FLAG).value == "{{ $.Values.customApiTurnsEnabled }}"
    for env_values in ENVIRONMENTS:
        environment = env_values.stem.removeprefix("values-")
        expected = "true" if environment in CUSTOM_API_ENVIRONMENTS else None
        assert _deployment(env_values).get("customApiTurnsEnabled") == expected, f"{env_values.name} flips custom API turns"
        assert not [e for e in _env(env_values) if e.name == CUSTOM_API_FLAG], (
            f"{env_values.name} declares {CUSTOM_API_FLAG}; set deployment.customApiTurnsEnabled instead"
        )


def test_custom_mcp_turns_are_off_in_the_code_and_the_base_and_on_only_where_listed(base, monkeypatch):
    """Each environment's own change, after auth's and the gateway's, turns it on; a PR
    environment, which renders the base alone, stays off."""
    monkeypatch.delenv(CUSTOM_MCP_FLAG, raising=False)
    assert TurnQueueSettings().custom_mcp_enabled is False
    assert _deployment(BASE)["customMcpTurnsEnabled"] == "false"
    assert _entry(base, CUSTOM_MCP_FLAG).value == "{{ $.Values.customMcpTurnsEnabled }}"
    for env_values in ENVIRONMENTS:
        environment = env_values.stem.removeprefix("values-")
        expected = "true" if environment in CUSTOM_MCP_ENVIRONMENTS else None
        assert _deployment(env_values).get("customMcpTurnsEnabled") == expected, f"{env_values.name} flips custom MCP turns"
        assert not [e for e in _env(env_values) if e.name == CUSTOM_MCP_FLAG], (
            f"{env_values.name} declares {CUSTOM_MCP_FLAG}; set deployment.customMcpTurnsEnabled instead"
        )


WEBSITES_FLAG = "COWORK_ARTIFACT_WEBSITES"
# Environments where mindshub_services serves websites (ArtifactWebsites=on);
# prod joins once spec section 8's prerequisites are met.
WEBSITES_ENVIRONMENTS: frozenset[str] = frozenset({"dev", "staging"})


def test_websites_are_off_in_the_code_and_the_base_and_on_only_where_listed(base, monkeypatch):
    """A PR environment, which renders the base alone, offers no websites."""
    monkeypatch.delenv(WEBSITES_FLAG, raising=False)
    assert AppSettings().artifact_websites_enabled() is False
    assert not [e for e in base if e.name == WEBSITES_FLAG]
    for env_values in ENVIRONMENTS:
        environment = env_values.stem.removeprefix("values-")
        declared = [e for e in _env(env_values) if e.name == WEBSITES_FLAG]
        if environment in WEBSITES_ENVIRONMENTS:
            assert [e.value for e in declared] == ["on"], f"{env_values.name} must turn websites on"
        else:
            assert declared == [], f"{env_values.name} turns websites on"


def test_datasource_methods_are_offered_exactly_where_the_gate_passed(base):
    """The list of methods a deployment may run, empty until a gate says
    otherwise, and set only where grants are on."""
    assert _deployment(BASE)["datasourceCapabilities"] == ""
    assert _entry(base, CAPABILITIES).value == "{{ $.Values.datasourceCapabilities }}"
    assert set(OFFERED_METHODS) == ENABLED_ENVIRONMENTS
    for env_values in ENVIRONMENTS:
        environment = env_values.stem.removeprefix("values-")
        if environment not in ENABLED_ENVIRONMENTS:
            assert "datasourceCapabilities" not in _deployment(env_values), (
                f"{env_values.name} offers a method where grants are off"
            )
        else:
            # The configured list is pinned as written, so a leftover pair cannot
            # switch an engine on later when an image marks its spec available.
            raw = _deployment(env_values)["datasourceCapabilities"]
            configured = DatasourceManifest.model_validate_json(raw)
            assert set(configured.enabled) == OFFERED_METHODS[environment], env_values.name
            # Then loaded as the server loads it, against the shipped specs: a
            # wrong-version value, or an engine whose spec is not marked
            # available, turns a method off with only a warning.
            caps = load_datasource_capabilities(AppSettings(COWORK_DATASOURCE_CAPABILITIES=raw))
            offered = {
                f"{connector}:{method}"
                for connector, methods in caps.methods.items()
                for method, available in methods.items()
                if available and caps.cloud_target(connector, method) == (connector, method)
            }
            assert offered == OFFERED_METHODS[environment], env_values.name
        assert not [e for e in _env(env_values) if e.name == CAPABILITIES], (
            f"{env_values.name} declares {CAPABILITIES}; set deployment.datasourceCapabilities instead"
        )


def test_no_values_file_offers_the_factory_to_an_organization(base):
    """An organization's id stays out of this public repository, so every
    environment reads its list from the cluster, and offers the Factory to
    nobody until the key is there (README.md, "Required cluster secrets")."""
    assert _entry(base, "COWORK_FACTORY_CLOUD_ORG_IDS") == _Env(
        name="COWORK_FACTORY_CLOUD_ORG_IDS", secret="mindsdb-secrets", key="COWORK_FACTORY_CLOUD_ORG_IDS", optional=True,
    )
    for env_values in ENVIRONMENTS:
        assert not [e for e in _env(env_values) if e.name == "COWORK_FACTORY_CLOUD_ORG_IDS"], env_values.name


def test_the_gateway_address_is_the_service_name_and_is_set(base):
    """An address, not a permission: it does nothing while the feature is off,
    and without it a saved connection is never checked and waits forever. The
    Service name resolves namespace-relative, so one value is right everywhere."""
    assert _entry(base, "COWORK_TURN_DATASOURCE_GATEWAY_BASE_URL").value == "http://mindshub-inference"


def test_the_producer_identity_is_the_producer_role_of_the_shared_bundle(base):
    references = {
        "COWORK_TURN_DATASOURCE_PRODUCER_KEY_ID": "DATASOURCE_PRODUCER_KEY_ID",
        "COWORK_TURN_DATASOURCE_PRODUCER_KEY": "DATASOURCE_PRODUCER_KEY",
    }
    for name, key in references.items():
        entry = _entry(base, name)
        assert (entry.secret, entry.key, entry.optional) == (BUNDLE, key, True), (
            f"{name} must reference {BUNDLE}/{key}, optional"
        )


@pytest.mark.parametrize("env_values", ENVIRONMENTS, ids=lambda p: p.name)
def test_no_env_name_is_declared_twice_per_environment(base, env_values):
    names = [entry.name for entry in base + _env(env_values)]
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    assert not duplicates, f"{env_values.name} renders {duplicates} more than once with values.yaml"


def test_the_draft_host_is_off_in_the_base():
    """A PR environment renders the base alone: no draft Ingress, and an empty
    COWORK_DRAFT_PORT, which starts no listener."""
    deployment = _deployment(BASE)
    assert (deployment["draftHost"], deployment["webOrigin"]) == ("", "")
    assert deployment["ingress_secondary"]["enabled"] is False


def test_every_draft_host_reference_is_the_draft_host_name(base):
    """The host the links point at, the hosts the listener answers for, the
    Ingress host and the upstream Host the Ingress pins are one name, so a typo
    cannot split them. The frame origin is the other name."""
    secondary = _deployment(BASE)["ingress_secondary"]
    assert _entry(base, "COWORK_DRAFT_HOSTS").value == DRAFT_HOST
    assert _entry(base, "COWORK_DRAFT_ORIGIN").value == "{{ with $.Values.draftHost }}https://{{ . }}{{ end }}"
    assert [host["host"] for host in secondary["hosts"]] == [REQUIRED_DRAFT_HOST]
    assert secondary["annotations"]["nginx.ingress.kubernetes.io/upstream-vhost"] == DRAFT_HOST
    assert _entry(base, "COWORK_WEB_ORIGIN").value == "{{ $.Values.webOrigin }}"


def test_the_draft_port_is_the_draft_listener(base):
    """The draft Ingress, the Service port it targets, the container port and
    COWORK_DRAFT_PORT are one port, and the Service sends it to the container
    port named draft, never to the API's. The listener binds
    COWORK_SERVER_HOST, not the command's --host. A drift answers 502 or puts
    the API app behind the draft host."""
    deployment = _deployment(BASE)
    port = {p["name"]: p["containerPort"] for p in deployment["additionalPorts"]}["draft"]
    service = {p["name"]: p for p in deployment["service"]["additionalPorts"]}["draft"]
    paths = [path for host in deployment["ingress_secondary"]["hosts"] for path in host["paths"]]
    assert port != deployment["service"]["targetPort"]
    assert _entry(base, "COWORK_DRAFT_PORT").value == f"{{{{ if $.Values.draftHost }}}}{port}{{{{ end }}}}"
    assert (service["port"], service["targetPort"]) == (port, "draft")
    assert [(p["path"], p["serviceName"], p["servicePort"]) for p in paths] == [("/_t/", deployment["name"], port)]
    assert _entry(base, "COWORK_SERVER_HOST").value == "0.0.0.0"


@pytest.mark.parametrize("env_values", ENVIRONMENTS, ids=lambda p: p.name)
def test_an_environment_names_its_draft_host_and_nothing_more(env_values):
    """The rest stays in the base, so an override cannot pull one reference
    away from the others. Helm replaces a list wholesale, so an environment
    that set the ports or the Ingress hosts would drop the base's. The web app
    is served from the primary Ingress host, the only page allowed to frame a
    draft. An environment the web build has no draft host for keeps the base,
    which is off."""
    environment = env_values.stem.removeprefix("values-")
    deployment = _deployment(env_values)
    expected = DRAFT_HOSTS.get(environment)
    assert deployment.get("draftHost") == expected, f"{env_values.name} names a draft host the web build does not frame"
    if expected is None:
        assert "webOrigin" not in deployment and "ingress_secondary" not in deployment, env_values.name
    else:
        primary = [host["host"] for host in (deployment.get("ingress") or {}).get("hosts") or []]
        assert primary and deployment.get("webOrigin") == f"https://{primary[0]}", env_values.name
        assert deployment.get("ingress_secondary") == {"enabled": True}, env_values.name
    assert "additionalPorts" not in deployment
    assert "additionalPorts" not in (deployment.get("service") or {})


# What a pod's teardown may run past the waits that have a bound: the
# closes of the scratchpads, the launched backends and the HTTP clients.
UNBOUNDED_TEARDOWN_MARGIN_SECONDS = 10
PRESTOP = ["/bin/sh", "-c", "sleep 15"]
# Each file as an environment renders it; "values.yaml" alone is a PR environment.
RENDERED = [BASE, *ENVIRONMENTS]


def _merged(base: dict, overlay: dict) -> dict:
    """Helm's merge of an overlay onto the base: maps merge key by key, any
    other value replaces."""
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merged(merged[key], value)
        else:
            merged[key] = value
    return merged


def _rendered(path: Path, key: str = "deployment") -> dict:
    """The values an environment renders a top-level block with, ``deployment:`` by default."""
    return _block(BASE, key) if path == BASE else _merged(_block(BASE, key), _block(path, key))


def _prestop_seconds(deployment: dict) -> int:
    command = deployment["lifecycle"]["preStop"]["exec"]["command"]
    return int(re.fullmatch(r"sleep (\d+)", command[-1]).group(1))


def _timeout_default(function) -> float:
    return inspect.signature(function).parameters["timeout"].default


@pytest.mark.parametrize("values", RENDERED, ids=lambda p: p.name)
def test_no_values_file_replaces_the_images_command(values):
    """The Dockerfile's CMD carries uvicorn's drain bound; a chart command or
    args would replace it (tests/_hosted_command.py)."""
    image = _deployment(values).get("image") or {}
    assert "command" not in image and "args" not in image, f"{values.name} sets the container command"
    uvicorn_options = [
        entry.name for entry in _env(values)
        if entry.name.startswith("UVICORN_") or entry.name == "WEB_CONCURRENCY"
    ]
    assert not uvicorn_options, f"{values.name} sets uvicorn options outside the command: {uvicorn_options}"


def test_the_image_command_is_the_final_stages_last_cmd(monkeypatch, tmp_path):
    """Docker runs the final stage's last CMD; a CMD in an earlier stage, or
    an earlier one in the final stage, never reaches the image."""
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text(
        "FROM python AS builder\n"
        'CMD ["builder", "--timeout-graceful-shutdown", "2"]\n'
        "FROM python AS final\n"
        'CMD ["replaced"]\n'
        'CMD ["final", "--timeout-graceful-shutdown", "20"]\n'
    )
    monkeypatch.setattr("_hosted_command.DOCKERFILE", dockerfile)

    assert image_cmd() == ["final", "--timeout-graceful-shutdown", "20"]


def test_the_image_bounds_mallocs_arenas():
    """Without a bound, glibc keeps up to 8 arenas per CPU the pod sees, each
    holding the memory its threads freed, and a hosted pod climbs to its limit
    between deploys (the Dockerfile's ENV comment has the prod numbers)."""
    arenas = image_env().get("MALLOC_ARENA_MAX")
    assert arenas is not None, "the image no longer sets MALLOC_ARENA_MAX"
    assert arenas.isdigit() and 1 <= int(arenas) <= 4, f"MALLOC_ARENA_MAX={arenas!r} is not a small bound"


@pytest.mark.parametrize("values", RENDERED, ids=lambda p: p.name)
def test_no_values_file_replaces_the_images_arena_bound(values):
    """A container env entry replaces the image's ENV, so a values file could
    drop the bound with no change to the Dockerfile."""
    assert "MALLOC_ARENA_MAX" not in [entry.name for entry in _env(values)], f"{values.name} sets MALLOC_ARENA_MAX"


def test_the_image_env_is_the_final_stages_and_skips_comments(monkeypatch, tmp_path):
    """Docker sets only the final stage's ENV, joins continuation lines and
    drops comment lines inside them, so a comment naming the setting must
    never count as setting it."""
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text(
        "FROM python AS builder\n"
        "ENV MALLOC_ARENA_MAX=9\n"
        "FROM python AS final\n"
        "# ENV MALLOC_ARENA_MAX=2\n"
        'ENV PATH="/app/.venv/bin:$PATH" \\\n'
        "    # MALLOC_ARENA_MAX=3 \\\n"
        "    HOME=/home/app\n"
    )
    monkeypatch.setattr("_hosted_command.DOCKERFILE", dockerfile)

    assert image_env() == {"PATH": "/app/.venv/bin:$PATH", "HOME": "/home/app"}


@pytest.mark.parametrize("values", RENDERED, ids=lambda p: p.name)
def test_the_pod_leaves_the_ingress_before_sigterm(values):
    assert _rendered(values)["lifecycle"] == {"preStop": {"exec": {"command": PRESTOP}}}
    assert _prestop_seconds(_rendered(values)) == 15


@pytest.mark.parametrize("values", RENDERED, ids=lambda p: p.name)
def test_the_grace_period_covers_the_whole_shutdown(values):
    """Counted from the pod's deletion: the preStop sleep, the pre-drain that
    ends remote turns before uvicorn sees SIGTERM, uvicorn's drain bound, then
    the lifespan teardown's bounded waits (the draft listener's own drain,
    another pass over turns, the artifact backfills' stop, channel tasks,
    scratchpad closes, and last the turn-end artifact records a file store
    stall left waiting), and a margin for its unbounded closes.

    The channel drain cancels the tasks still running at its timeout, then
    waits up to its cancel_timeout for them to unwind: a cancelled channel turn
    writes its controller cancel flag, which takes up to
    CANCEL_REQUEST_SECONDS, before it ends."""
    from cowork.channels.webhooks import drain_background_tasks
    from cowork.common.chat_session import drain_scratchpad_closes
    from cowork.db.units import TURN_END_RECORD_DRAIN_SECONDS
    from cowork.draft_host.listener import (
        _GRACEFUL_SHUTDOWN_SECONDS as DRAFT_LISTENER_DRAIN_SECONDS,
    )
    from cowork.server import LOCATION_BACKFILL_SHUTDOWN_SECONDS
    from cowork.streaming.cancellation import CANCEL_REQUEST_SECONDS
    from cowork.streaming.registry import TURN_SHUTDOWN_GRACE_SECONDS

    channel_cancel_wait = (
        inspect.signature(drain_background_tasks).parameters["cancel_timeout"].default
    )
    assert channel_cancel_wait >= CANCEL_REQUEST_SECONDS
    deployment = _rendered(values)
    teardown = (
        DRAFT_LISTENER_DRAIN_SECONDS
        + TURN_SHUTDOWN_GRACE_SECONDS
        + LOCATION_BACKFILL_SHUTDOWN_SECONDS
        + _timeout_default(drain_background_tasks) + channel_cancel_wait
        + _timeout_default(drain_scratchpad_closes)
        + TURN_END_RECORD_DRAIN_SECONDS
    )
    needed = (
        _prestop_seconds(deployment)
        + TURN_SHUTDOWN_GRACE_SECONDS
        + graceful_shutdown_seconds(hosted_command())
        + teardown
        + UNBOUNDED_TEARDOWN_MARGIN_SECONDS
    )
    assert deployment["terminationGracePeriodSeconds"] >= needed, (
        f"{values.name}: grace {deployment['terminationGracePeriodSeconds']}s, shutdown needs {needed}s"
    )


@pytest.mark.parametrize("values", RENDERED, ids=lambda p: p.name)
def test_a_rollout_starts_every_new_pod_before_it_stops_an_old_one(values):
    assert _rendered(values)["deploymentStrategy"] == {
        "type": "RollingUpdate",
        "rollingUpdate": {"maxSurge": "100%", "maxUnavailable": 0},
    }


# The liveness delay the boot has: kill comes at this plus failureThreshold *
# periodSeconds, and staging boots under load took about 120s on 28 Oct.
LIVENESS_DELAY_SECONDS = 180
DEPLOYMENT_SUBCHART_VERSION = "1.0.47"


@pytest.mark.parametrize("values", RENDERED, ids=lambda p: p.name)
def test_readiness_reads_the_route_that_does_no_io(values):
    probe = _rendered(values)["readinessProbe"]
    assert probe["enabled"] is True
    assert probe["path"] == "/api/v1/health/ready"


@pytest.mark.parametrize("values", RENDERED, ids=lambda p: p.name)
def test_liveness_reads_live_and_leaves_the_boot_its_delay(values):
    probe = _rendered(values)["livenessProbe"]
    assert probe["enabled"] is True
    assert probe["path"] == "/api/v1/health/live"
    assert probe["initialDelaySeconds"] == LIVENESS_DELAY_SECONDS
    # The process may still be killed for a real hang: 60s of failures.
    assert probe["failureThreshold"] * probe["periodSeconds"] == 60


def test_both_probe_routes_are_async_so_they_never_wait_for_a_thread():
    """A sync route runs on anyio's default threads, which sync dependencies
    and file reads fill, so a probe there would fail with the pool and not
    with the process."""
    from cowork.api.v1.endpoints import health

    assert inspect.iscoroutinefunction(health.live)
    assert inspect.iscoroutinefunction(health.ready)


def test_the_deployment_subchart_is_pinned_to_one_version():
    requirements = yaml.safe_load((CHART / "requirements.yaml").read_text())
    (subchart,) = [dep for dep in requirements["dependencies"] if dep["alias"] == "deployment"]
    assert subchart["version"] == DEPLOYMENT_SUBCHART_VERSION


def test_hosted_logs_slow_statements_and_leaves_both_session_timeouts_off(base):
    """The slow-statement line is what the two PostgreSQL timeouts get chosen
    from, so it is on everywhere hosted, and neither timeout is set yet."""
    assert _entry(base, "SLOW_STATEMENT_LOG_MS").value == "1000"
    for path in [BASE, *ENVIRONMENTS]:
        names = {entry.name for entry in _env(path)}
        assert "STATEMENT_TIMEOUT_MS" not in names, path.name
        assert "IDLE_IN_TRANSACTION_TIMEOUT_MS" not in names, path.name


@pytest.mark.parametrize("env_values", ENVIRONMENTS, ids=lambda p: p.name)
def test_an_environment_names_its_own_browser_router(base, env_values, monkeypatch):
    """The router is served on the web app's own host under /browser, so the
    URL is that host's: a typo would send every browser call, with the
    caller's credential, somewhere else. The base sets none, so a PR
    environment takes its own from where it is deployed, and an environment
    without a router offers no browser. The value passes the app setting's
    own check."""
    from cowork.common.settings.app_settings import AppSettings

    environment = env_values.stem.removeprefix("values-")
    assert [entry for entry in base if entry.name == "COWORK_BROWSER_ROUTER_URL"] == []
    entries = [entry for entry in _env(env_values) if entry.name == "COWORK_BROWSER_ROUTER_URL"]
    expected = BROWSER_ROUTER_URLS.get(environment)
    if expected is None:
        assert entries == [], f"{env_values.name} sets a browser router this test does not list"
        return
    [entry] = entries
    primary = [host["host"] for host in (_deployment(env_values).get("ingress") or {}).get("hosts") or []]
    assert entry.value == expected == f"https://{primary[0]}/browser", env_values.name
    monkeypatch.setenv("COWORK_BROWSER_ROUTER_URL", entry.value)
    assert AppSettings().browser_router_url == expected


def test_the_scope_key_file_is_the_routers_secret_mounted_where_the_server_reads_it(base):
    """The producer reads COWORK_BROWSER_SCOPE_KEY_FILE on every scope. If the
    path, the mount and the Secret's item drift apart the file is missing,
    every _scope gets 403 scope_key_invalid, and only a log line shows it. The
    volume is optional, so a namespace with no router starts as usual."""
    deployment = _deployment(BASE)
    path = Path(_entry(base, "COWORK_BROWSER_SCOPE_KEY_FILE").value)
    [volume] = [v for v in deployment.get("volumes") or [] if (v.get("secret") or {}).get("secretName") == "browser-proxy"]
    assert volume["secret"]["optional"] is True
    [mount] = [m for m in deployment.get("volumeMounts") or [] if m["name"] == volume["name"]]
    assert mount.get("readOnly") is True
    [item] = [i for i in volume["secret"]["items"] if i["key"] == "scope_key"]
    assert path == Path(mount["mountPath"]) / item["path"]


def test_every_named_environment_admits_only_the_ingress_controllers():
    """dev, staging and prod run org mode, where the pod trusts the identity
    headers of whoever reaches it, so each renders the policy. A PR
    environment renders the base, which keeps it off, and its deploy turns it
    on with a parameter of its own. Every rendering admits the same peer, the
    labeled controller pods in ``infrastructure``, and nothing wider. An
    environment sets ``enabled`` and nothing else, so the port and the pod
    labels, which fail silently when they drift, stay the base's."""
    assert _rendered(BASE, "networkPolicy")["enabled"] is False
    assert {path.stem.removeprefix("values-") for path in ENVIRONMENTS} == {"dev", "staging", "prod"}
    for path in ENVIRONMENTS:
        assert set(_block(path, "networkPolicy")) == {"enabled"}, path.name
    for path in RENDERED:
        policy = _rendered(path, "networkPolicy")
        assert policy["enabled"] is (path != BASE), path.name
        assert policy["ingressController"] == {
            "enabled": True,
            "namespaceSelector": {"kubernetes.io/metadata.name": "infrastructure"},
            "podSelector": {"nginx-ingress-controller": "true"},
        }, path.name
        assert policy["nodeCidrs"] == [], path.name
        assert (policy["port"], policy["podSelectorLabels"]) == ("", {}), path.name
        assert policy["extraIngress"] == [], path.name


def test_the_ingress_body_limit_is_the_servers_largest_body_cap():
    """The ingress and the server cap request bodies together (README.md,
    "Request size limits"). A smaller ingress limit refuses an upload the
    server accepts, with nginx's own page in place of the server's sentence,
    and every rendering keeps the base's annotation."""
    from cowork.api import body_limits

    largest = max(body_limits.DEFAULT_BODY_MAX_BYTES, *(route.max_bytes for route in body_limits.UPLOAD_ROUTES))
    assert largest == body_limits.UPLOAD_MAX_BYTES
    for path in RENDERED:
        size = _rendered(path)["ingress"]["annotations"]["nginx.ingress.kubernetes.io/proxy-body-size"]
        match = re.fullmatch(r"(\d+)m", size)
        assert match, (path.name, size)
        assert int(match.group(1)) * 1024 * 1024 == largest, path.name


SPECULATIVE_SEARCH_FLAG = "COWORK_TURN_SPECULATIVE_SEARCH_ENABLED"


def test_speculative_search_is_off_in_the_code_and_on_only_in_dev_and_pr_environments(base, monkeypatch):
    """ENG-6076: a search started beside Jev sends every short message to the
    search provider, so staging and prod keep it off until its owner signs
    off; dev and PR environments (the base alone) measure it."""
    monkeypatch.delenv(SPECULATIVE_SEARCH_FLAG, raising=False)
    assert TurnQueueSettings().speculative_search_enabled is False
    assert _deployment(BASE)["speculativeSearchEnabled"] == "true"
    assert _entry(base, SPECULATIVE_SEARCH_FLAG).value == "{{ $.Values.speculativeSearchEnabled }}"
    for env_values in ENVIRONMENTS:
        environment = env_values.stem.removeprefix("values-")
        expected = "false" if environment in {"staging", "prod"} else None
        assert _deployment(env_values).get("speculativeSearchEnabled") == expected, environment
        assert not [e for e in _env(env_values) if e.name == SPECULATIVE_SEARCH_FLAG]
