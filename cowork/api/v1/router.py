"""Standalone v1 API router for applications that mount Cowork endpoints."""

from fastapi import APIRouter

from cowork.api.v1.route_groups import V1_DEPENDENCIES, V1_PREFIX, V1_ROUTERS

api_router = APIRouter(prefix=V1_PREFIX, dependencies=V1_DEPENDENCIES)
for router, prefix, tags in V1_ROUTERS:
    api_router.include_router(router, prefix=prefix, tags=tags)
