"""Ordered endpoint groups shared by the app and the standalone v1 router."""

from fastapi import Depends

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

from cowork.factory import router as factory
from cowork.realtime.router import ticket_router as realtime_ticket_router
from cowork.services.project_access import bind_project_viewer

V1_PREFIX = "/api/v1"
# Every route binds its caller for project visibility (ENG-4943).
V1_DEPENDENCIES = [Depends(bind_project_viewer)]

# FastAPI rebuilds every route's dependency graph when including a router.
# Keep the groups in match order so the app can include them directly.
V1_ROUTERS = (
    # ── Canonical routes ─────────────────────────────────────────────────
    (health.router, "/health", ["health"]),
    (browse.router, "/browse", ["browser"]),
    (voice.router, "/voice", ["voice"]),
    (decide.router, "/decide", ["voice"]),
    (computer.router, "/computer", ["computer"]),
    (capabilities.router, "/capabilities", ["capabilities"]),
    (specs.router, "/connectors/specs", ["connectors"]),
    (custom.router, "/connectors/custom", ["connectors"]),
    (custom_connections.router, "/connectors/custom-connections", ["connectors"]),
    (custom_mcp_cloud.router, "/connectors/custom-mcp", ["connectors"]),
    (submissions.router, "/connectors/submissions", ["connectors"]),
    (posthog.router, "/connectors/posthog", ["connectors"]),
    (notion.router, "/connectors/notion", ["connectors"]),
    (sharepoint.router, "/connectors/sharepoint", ["connectors"]),
    # Before the generic connection routes, whose /{engine}/{name}/... paths
    # would otherwise be tried first for /custom_mcp/...
    (custom_mcp.router, "/connectors/connections/custom_mcp", ["connectors"]),
    (connections.router, "/connectors/connections", ["connectors"]),
    (datasources.router, "/connectors/datasources", ["connectors"]),
    (oauth.router, "/connectors/oauth", ["connectors"]),
    (projects.router, "/projects", ["projects"]),
    (project_repositories.router, "/projects", ["projects"]),
    (project_files.router, "/projects", ["project-files"]),
    (shared_projects.router, "/shared-projects", ["shared-projects"]),
    (conversations.router, "/conversations", ["conversations"]),
    # `/tasks` is a branding alias for `/conversations` (ENG-2069) — same router,
    # same request/response schemas, mounted under a second prefix so it can
    # never drift from the canonical implementation.
    (conversations.router, "/tasks", ["tasks"]),
    (responses.router, "/responses", ["responses"]),
    (files.router, "/files", ["files"]),
    (schedules.router, "/schedules", ["schedules"]),
    (notices.router, "/notices", ["notices"]),
    (pins.router, "/pins", ["pins"]),
    (content_reports.router, "/content-reports", ["content-reports"]),
    (push.router, "/push", ["push"]),
    # The sharing routes first: GET /skills/sharing-capabilities must match before
    # the skills router's GET /skills/{skill_id} reads it as a skill's id.
    (skill_sharing.router, "/skills", ["skills"]),
    (comparisons.router, "/comparisons", ["comparisons"]),
    (skills.router, "/skills", ["skills"]),
    (memory.router, "/memory", ["memory"]),
    (channels.router, "/channels", ["channels"]),
    (artifacts.router, "/artifacts", ["artifacts"]),
    (artifacts.live_app_router, "/artifacts", ["artifacts", "live-apps"]),
    (artifact_workspace.router, "/artifacts", ["artifact-workspace"]),
    (artifact_checks.router, "/artifacts", ["artifact-checks"]),
    (artifact_quick_edit.router, "/artifacts", ["artifact-workspace"]),
    (artifact_comment_images.router, "/artifacts", ["artifact-workspace"]),
    (comments.router, "/artifact-comments", ["artifact-comments"]),
    (live_apps.router, "/live-apps", ["live-apps"]),
    (docs.router, "/docs", ["docs"]),
    (videos.router, "/videos", ["videos"]),
    (audio.router, "/audio", ["audio"]),
    (doc_themes.router, "/doc-themes", ["docs"]),
    (publish.router, "/publish", ["publish"]),
    (settings.router, "/settings", ["settings"]),
    (runtime_credential.router, "/runtime-credential", ["runtime-credential"]),
    (search.router, "/search", ["search"]),
    (security.router, "/security", ["security"]),
    (coding.router, "/coding", ["coding"]),
    (coding_personal_skills.router, "/coding/skills/personal", ["coding"]),
    (coding_runtime.router, "/coding/runtime", ["coding-runtime"]),
    (mindshub_workspaces.router, "/hub/workspaces", ["mindshub-workspaces"]),
    (mindshub_usage.router, "/hub/usage", ["mindshub-usage"]),
    (mindshub_teams.router, "/hub/teams", ["mindshub-teams"]),
    (mindshub_people.router, "/hub/people", ["mindshub-people"]),
    (mindshub_org_icons.router, "/hub/org-icons", ["mindshub-org-icons"]),
    (mindshub_account_deletion.router, "/hub/deletion-request", ["mindshub-account-deletion"]),
    (org_branding.router, "/org-branding", ["org-branding"]),
    # anton's page styles, for org branding's Advanced section (ENG-5738).
    (styles.router, "/styles", ["styles"]),
    # Online images an artifact uses, for the app's preview (ENG-5493).
    (asset_images.router, "/assets/image", ["assets"]),
    # The single-use ticket that opens the realtime WebSocket (ENG-5840).
    (realtime_ticket_router, "/ws", ["realtime"]),
    (factory.router, "/factory", ["factory"]),

    # ── Compat routes (SHIM:client-compat — delete this section) ────────
    (integrations_router, "/integrations", ["compat"]),
    (attachments_router, "/attachments", ["compat"]),
    (scratchpad_router, "/scratchpad", ["compat"]),
)
