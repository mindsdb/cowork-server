"""
API v1 router for the Cowork Server.

This module aggregates all v1 endpoints into a single router
that can be included in the main FastAPI application.
"""

from fastapi import APIRouter, Depends

from cowork.api.v1.endpoints import (
    artifact_checks,
    artifact_comment_images,
    artifact_quick_edit,
    artifacts,
    artifact_workspace,
    browse,
    docs,
    doc_themes,
    capabilities,
    channels,
    comments,
    comparisons,
    decide,
    coding,
    computer,
    coding_personal_skills,
    coding_runtime,
    conversations,
    content_reports,
    files,
    health,
    mindshub_account_deletion,
    mindshub_org_icons,
    asset_images,
    mindshub_people,
    mindshub_teams,
    mindshub_usage,
    mindshub_workspaces,
    live_apps,
    memory,
    notices,
    org_branding,
    pins,
    project_files,
    project_repositories,
    projects,
    publish,
    push,
    responses,
    runtime_credential,
    schedules,
    shared_projects,
    search,
    security,
    settings,
    skill_sharing,
    skills,
    styles,
    videos,
    audio,
    voice,
)
from cowork.api.v1.endpoints.connectors import (
    connections,
    custom,
    custom_connections,
    custom_mcp,
    custom_mcp_cloud,
    datasources,
    notion,
    oauth,
    posthog,
    sharepoint,
    specs,
    submissions,
)
# SHIM:client-compat — compat imports; remove this block and the
# "Compat routes" section below when the client is updated.
from cowork.api.v1.endpoints.compat.stubs import (
    attachments_router,
    integrations_router,
    scratchpad_router,
)

from cowork.realtime.router import ticket_router as realtime_ticket_router
from cowork.services.project_access import bind_project_viewer

# Create the v1 API router. Every route binds who its caller is for project
# visibility (ENG-4943): no I/O, and a no-op outside MindsHub mode.
api_router = APIRouter(prefix="/api/v1", dependencies=[Depends(bind_project_viewer)])

# ── Canonical routes ─────────────────────────────────────────────────
api_router.include_router(health.router, prefix="/health", tags=["health"])
api_router.include_router(browse.router, prefix="/browse", tags=["browser"])
api_router.include_router(voice.router, prefix="/voice", tags=["voice"])
api_router.include_router(decide.router, prefix="/decide", tags=["voice"])
api_router.include_router(computer.router, prefix="/computer", tags=["computer"])
api_router.include_router(
    capabilities.router, prefix="/capabilities", tags=["capabilities"]
)
api_router.include_router(specs.router, prefix="/connectors/specs", tags=["connectors"])
api_router.include_router(custom.router, prefix="/connectors/custom", tags=["connectors"])
api_router.include_router(
    custom_connections.router, prefix="/connectors/custom-connections", tags=["connectors"]
)
api_router.include_router(custom_mcp_cloud.router, prefix="/connectors/custom-mcp", tags=["connectors"])
api_router.include_router(submissions.router, prefix="/connectors/submissions", tags=["connectors"])
api_router.include_router(posthog.router, prefix="/connectors/posthog", tags=["connectors"])
api_router.include_router(notion.router, prefix="/connectors/notion", tags=["connectors"])
api_router.include_router(sharepoint.router, prefix="/connectors/sharepoint", tags=["connectors"])
# Before the generic connection routes, whose /{engine}/{name}/... paths
# would otherwise be tried first for /custom_mcp/...
api_router.include_router(custom_mcp.router, prefix="/connectors/connections/custom_mcp", tags=["connectors"])
api_router.include_router(connections.router, prefix="/connectors/connections", tags=["connectors"])
api_router.include_router(datasources.router, prefix="/connectors/datasources", tags=["connectors"])
api_router.include_router(oauth.router, prefix="/connectors/oauth", tags=["connectors"])
api_router.include_router(projects.router, prefix="/projects", tags=["projects"])
api_router.include_router(project_repositories.router, prefix="/projects", tags=["projects"])
api_router.include_router(project_files.router, prefix="/projects", tags=["project-files"])
api_router.include_router(shared_projects.router, prefix="/shared-projects", tags=["shared-projects"])
api_router.include_router(conversations.router, prefix="/conversations", tags=["conversations"])
# `/tasks` is a branding alias for `/conversations` (ENG-2069) — same router,
# same request/response schemas, mounted under a second prefix so it can
# never drift from the canonical implementation.
api_router.include_router(conversations.router, prefix="/tasks", tags=["tasks"])
api_router.include_router(responses.router, prefix="/responses", tags=["responses"])
api_router.include_router(files.router, prefix="/files", tags=["files"])
api_router.include_router(schedules.router, prefix="/schedules", tags=["schedules"])
api_router.include_router(notices.router, prefix="/notices", tags=["notices"])
api_router.include_router(pins.router, prefix="/pins", tags=["pins"])
api_router.include_router(content_reports.router, prefix="/content-reports", tags=["content-reports"])
api_router.include_router(push.router, prefix="/push", tags=["push"])
# The sharing routes first: GET /skills/sharing-capabilities must match before
# the skills router's GET /skills/{skill_id} reads it as a skill's id.
api_router.include_router(skill_sharing.router, prefix="/skills", tags=["skills"])
api_router.include_router(comparisons.router, prefix="/comparisons", tags=["comparisons"])
api_router.include_router(skills.router, prefix="/skills", tags=["skills"])
api_router.include_router(memory.router, prefix="/memory", tags=["memory"])
api_router.include_router(channels.router, prefix="/channels", tags=["channels"])
api_router.include_router(artifacts.router, prefix="/artifacts", tags=["artifacts"])
api_router.include_router(artifacts.live_app_router, prefix="/artifacts", tags=["artifacts", "live-apps"])
api_router.include_router(artifact_workspace.router, prefix="/artifacts", tags=["artifact-workspace"])
api_router.include_router(artifact_checks.router, prefix="/artifacts", tags=["artifact-checks"])
api_router.include_router(artifact_quick_edit.router, prefix="/artifacts", tags=["artifact-workspace"])
api_router.include_router(artifact_comment_images.router, prefix="/artifacts", tags=["artifact-workspace"])
api_router.include_router(comments.router, prefix="/artifact-comments", tags=["artifact-comments"])
api_router.include_router(live_apps.router, prefix="/live-apps", tags=["live-apps"])
api_router.include_router(docs.router, prefix="/docs", tags=["docs"])
api_router.include_router(videos.router, prefix="/videos", tags=["videos"])
api_router.include_router(audio.router, prefix="/audio", tags=["audio"])
api_router.include_router(doc_themes.router, prefix="/doc-themes", tags=["docs"])
api_router.include_router(publish.router, prefix="/publish", tags=["publish"])
api_router.include_router(settings.router, prefix="/settings", tags=["settings"])
api_router.include_router(
    runtime_credential.router, prefix="/runtime-credential", tags=["runtime-credential"]
)
api_router.include_router(search.router, prefix="/search", tags=["search"])
api_router.include_router(security.router, prefix="/security", tags=["security"])
api_router.include_router(coding.router, prefix="/coding", tags=["coding"])
api_router.include_router(coding_personal_skills.router, prefix="/coding/skills/personal", tags=["coding"])
api_router.include_router(coding_runtime.router, prefix="/coding/runtime", tags=["coding-runtime"])
api_router.include_router(mindshub_workspaces.router, prefix="/hub/workspaces", tags=["mindshub-workspaces"])
api_router.include_router(mindshub_usage.router, prefix="/hub/usage", tags=["mindshub-usage"])
api_router.include_router(mindshub_teams.router, prefix="/hub/teams", tags=["mindshub-teams"])
api_router.include_router(mindshub_people.router, prefix="/hub/people", tags=["mindshub-people"])
api_router.include_router(mindshub_org_icons.router, prefix="/hub/org-icons", tags=["mindshub-org-icons"])
api_router.include_router(
    mindshub_account_deletion.router, prefix="/hub/deletion-request", tags=["mindshub-account-deletion"]
)
api_router.include_router(org_branding.router, prefix="/org-branding", tags=["org-branding"])
# anton's page styles, for org branding's Advanced section (ENG-5738).
api_router.include_router(styles.router, prefix="/styles", tags=["styles"])
# Online images an artifact uses, for the app's preview (ENG-5493).
api_router.include_router(asset_images.router, prefix="/assets/image", tags=["assets"])
api_router.include_router(realtime_ticket_router, prefix="/ws", tags=["realtime"])

# ── Compat routes (SHIM:client-compat — delete this section) ────────
api_router.include_router(integrations_router, prefix="/integrations", tags=["compat"])
api_router.include_router(attachments_router, prefix="/attachments", tags=["compat"])
api_router.include_router(scratchpad_router, prefix="/scratchpad", tags=["compat"])
