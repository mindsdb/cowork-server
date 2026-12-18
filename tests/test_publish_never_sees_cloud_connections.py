"""Shared and own auth-held database connections never reach a published or
full-stack app: the publish routes are the desktop's only, and what a publish
sends credentials for comes from the local vault alone, never from auth."""

from __future__ import annotations

import inspect

from cowork.api.v1.endpoints import publish as publish_routes
from cowork.api.v1.permissions import DesktopOnly
from cowork.services import publish as publish_service


def test_the_publish_routes_answer_only_on_the_desktop():
    gates = [getattr(dependency.dependency, "permission_cls", None) for dependency in publish_routes.router.dependencies]
    assert DesktopOnly in gates


def test_a_publish_reads_no_connection_from_auth():
    for module in (publish_routes, publish_service):
        source = inspect.getsource(module)
        assert "auth_proxy" not in source
        assert "proxy_datasource" not in source
        assert "list_verified_datasource_connections" not in source
