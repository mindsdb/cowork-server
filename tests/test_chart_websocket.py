"""The realtime WebSocket's chart switch and its Ingress."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

CHART = Path(__file__).resolve().parents[1] / "deployment" / "cowork-server"
TEMPLATE = CHART / "templates" / "ingress-websocket.yaml"


def _deployment(name: str) -> dict:
    return yaml.safe_load((CHART / name).read_text())["deployment"]


def test_the_base_turns_the_websocket_on_and_renders_the_switch():
    base = _deployment("values.yaml")
    assert base["websocketEnabled"] == "true"
    env = {entry["name"]: entry.get("value") for entry in base["globalEnvs"]}
    assert env["COWORK_WS_ENABLED"] == "{{ $.Values.websocketEnabled }}"


def test_prod_keeps_it_off_until_staging_proves_it():
    assert _deployment("values-prod.yaml")["websocketEnabled"] == "false"
    for name in ("values-dev.yaml", "values-staging.yaml"):
        assert "websocketEnabled" not in _deployment(name)


def test_the_websocket_ingress_reaches_the_socket_path_only():
    text = TEMPLATE.read_text()
    assert "- path: /api/v1/ws$" in text
    assert "pathType: ImplementationSpecific" in text
    assert 'nginx.ingress.kubernetes.io/use-regex: "true"' in text
    # nginx matches the location against the normalized URI but would forward the raw one:
    # /api/v1/x/../ws matches "^/api/v1/ws$" and would reach /api/v1/x/{path} unauthenticated.
    assert "nginx.ingress.kubernetes.io/rewrite-target: /api/v1/ws" in text
    assert 'nginx.ingress.kubernetes.io/enable-access-log: "false"' in text
    assert 'nginx.ingress.kubernetes.io/proxy-read-timeout: "3600"' in text
    assert 'nginx.ingress.kubernetes.io/proxy-send-timeout: "3600"' in text
    # No auth-url: the ticket is the credential. No snippets: PR environments refuse them.
    # Annotation keys, not prose: the template's comment explains why there is no auth-url.
    assert "nginx.ingress.kubernetes.io/auth-" not in text
    assert "snippet:" not in text
    assert "nginx.ingress.kubernetes.io/affinity" not in text
    assert "{{- if and (eq (toString $d.websocketEnabled) \"true\")" in text


def test_the_websocket_ingress_fails_on_an_empty_host_and_follows_the_class_rule():
    text = TEMPLATE.read_text()
    # An empty host would render a catch-all rule.
    assert 'required "deployment.ingress.hosts[].host must be set for the WebSocket Ingress" .host' in text
    # Same class rule as the /api Ingress: the annotation only without ingressClassName.
    assert "{{- if not $d.ingress.ingressClassName }}" in text
    assert "kubernetes.io/ingress.class:" in text
    assert "{{- with $d.ingress.ingressClassName }}" in text
    assert "ingressClassName: {{ . }}" in text


def test_the_anchored_path_keeps_the_ticket_route_behind_auth():
    """ingress-nginx renders a use-regex path as a case-insensitive "^<path>" location.
    Without the "$", /api/v1/ws/tickets would skip auth-url, and cowork-server would
    trust identity headers the client sent. Paths that normalize onto /api/v1/ws are
    the rewrite-target's job (test above), not this regex's."""
    location = re.compile("^" + "/api/v1/ws$", re.IGNORECASE)
    assert location.match("/api/v1/ws")
    for path in ("/api/v1/ws/tickets", "/api/v1/ws/", "/api/v1/ws-tickets", "/api/v1/wsx"):
        assert not location.match(path), path


RELAY_TEMPLATE = CHART / "templates" / "ingress-voice-relay.yaml"


def test_the_voice_relay_ingress_reaches_the_relay_path_only():
    """ENG-6109: the same rules as the realtime socket's Ingress, for /api/v1/voice/relay."""
    text = RELAY_TEMPLATE.read_text()
    assert "- path: /api/v1/voice/relay$" in text
    assert "nginx.ingress.kubernetes.io/rewrite-target: /api/v1/voice/relay\n" in text
    assert 'nginx.ingress.kubernetes.io/enable-access-log: "false"' in text
    assert "nginx.ingress.kubernetes.io/auth-" not in text and "snippet:" not in text
    assert "{{- if and (eq (toString $d.websocketEnabled) \"true\")" in text
    location = re.compile("^" + "/api/v1/voice/relay$", re.IGNORECASE)
    assert location.match("/api/v1/voice/relay")
    for path in ("/api/v1/voice/relay/tickets", "/api/v1/voice/relay/", "/api/v1/voice/relayx"):
        assert not location.match(path), path
