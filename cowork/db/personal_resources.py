"""Which resources a personal partition keeps per person.

A local deployment with COWORK_TRUST_IDENTITY_HEADERS on gives each signed-in
person a partition (cowork.principal.personal_partition_id).
COWORK_PERSONAL_RESOURCES names the resources that live in it. A resource left
off stays shared across the deployment exactly as it is with the setting off:
its rows keep a NULL org_id and its files stay under the base storage roots.
Memory left off is one store every person's turns learn into and read back,
profile included, and the server logs a warning saying so at start
(cowork.harnesses.memory.policy).
Hosted org tenancy partitions every resource and never reads the list.

``MODEL_RESOURCE`` and ``STORE_RESOURCE`` are how cowork.db.scoped finds the
resource behind a table or a filesystem store. tests/test_personal_resources.py
fails when a table with an ``org_id`` or ``created_by`` column, or a store name
passed to a scoped storage root, has no entry. It also fails when a store root
is read straight from settings (``*.root_dir``, ``*.vault_dir``,
``StreamSettings().dir`` or ``cowork_home() / ...``) without passing through a
scoped storage root and without an allowlist entry, so a new per-person store
can't ship built from the unkeyed root.
"""

from __future__ import annotations

from enum import StrEnum


class PersonalResource(StrEnum):
    CONVERSATIONS = "conversations"  # conversations, messages, turn events, running answers, conversation folders
    PROJECTS = "projects"  # projects, `general`, project files, artifacts and their publish state
    FILES = "files"  # uploads and attachments
    SKILLS = "skills"  # skill store, built-in copies, skill drafts
    CONNECTIONS = "connections"  # data vault, custom connectors, connection labels
    SCHEDULES = "schedules"  # schedules and schedule runs; a personal schedule runs as its creator
    PINS = "pins"
    MEMORY = "memory"  # global and project memory tiers
    SETTINGS = "settings"  # personal and appearance keys, and org keys the proxy allows


ALL_PERSONAL_RESOURCES: frozenset[PersonalResource] = frozenset(PersonalResource)

# A personal resource needs the resources beside it to be personal too.
# Conversations live inside projects, and attachments, pins and scheduled runs
# hang off conversations, so sharing any of those would show the rows of the
# personal one to everyone.
PERSONAL_RESOURCE_REQUIRES: dict[PersonalResource, frozenset[PersonalResource]] = {
    PersonalResource.PROJECTS: frozenset({PersonalResource.CONVERSATIONS}),
    PersonalResource.CONVERSATIONS: frozenset(
        {PersonalResource.FILES, PersonalResource.PINS, PersonalResource.SCHEDULES}
    ),
}


class PersonalResourceDependencyError(ValueError):
    """COWORK_PERSONAL_RESOURCES lists a resource without one it requires."""


def check_personal_resource_dependencies(resources: frozenset[PersonalResource]) -> None:
    """Raise PersonalResourceDependencyError naming the first missing resource."""
    for resource in sorted(resources):
        missing = PERSONAL_RESOURCE_REQUIRES.get(resource, frozenset()) - resources
        if missing:
            raise PersonalResourceDependencyError(
                f"COWORK_PERSONAL_RESOURCES lists {resource!s} without "
                f"{', '.join(sorted(missing))}, which {resource!s} requires"
            )


# Keyed by table name, not model class, so this module imports no models and
# app settings can import the enum above without a cycle.
MODEL_RESOURCE: dict[str, PersonalResource] = {
    "content_reports": PersonalResource.CONVERSATIONS,
    "conversations": PersonalResource.CONVERSATIONS,
    # created_by only: a message's partition is its conversation's, and the
    # flush hook stamps its author only where conversations are personal.
    "messages": PersonalResource.CONVERSATIONS,
    # A chat's working folders belong to it and go when it is deleted.
    "conversation_folders": PersonalResource.CONVERSATIONS,
    # A channel installation and its bindings and events route an external chat
    # into conversations, so they follow conversations.
    "channel_installations": PersonalResource.CONVERSATIONS,
    "channel_bindings": PersonalResource.CONVERSATIONS,
    "channel_events": PersonalResource.CONVERSATIONS,
    # Which artifact folders hold a repair queued to a conversation, so they
    # follow conversations.
    "queued_agent_repairs": PersonalResource.CONVERSATIONS,
    "projects": PersonalResource.PROJECTS,
    # A project's repositories and local folders belong to it and go with it.
    "project_repositories": PersonalResource.PROJECTS,
    # Who a project is shared with, and the project each person selected:
    # MindsHub mode only, where every resource is partitioned, so these
    # entries decide nothing in a personal scope.
    "project_access": PersonalResource.PROJECTS,
    "project_selections": PersonalResource.PROJECTS,
    "artifact_identities": PersonalResource.PROJECTS,
    # The sharing an artifact's owner last chose: MindsHub mode only, where
    # every resource is partitioned, so this entry decides nothing in
    # single-tenant mode.
    "artifact_owner_choices": PersonalResource.PROJECTS,
    # Which connections a person approved for an artifact's full-stack
    # publish. The approval releases the person's connection credentials, so
    # it follows connections.
    "artifact_datasource_approvals": PersonalResource.CONNECTIONS,
    # Written and read only in org mode, where every resource is partitioned,
    # so this entry decides nothing in a personal scope.
    "artifact_locations": PersonalResource.PROJECTS,
    # Written and read only in org mode, as artifact_locations are.
    "held_artifact_roots": PersonalResource.PROJECTS,
    "artifact_sort_times": PersonalResource.PROJECTS,
    # Authorship claims for skills, project memory and project instructions.
    # SharedResourceAccess reads and writes them only in org mode, where every
    # resource is partitioned, so this entry decides nothing in a personal scope.
    "shared_resource_attributions": PersonalResource.PROJECTS,
    "shared_resource_mutations": PersonalResource.PROJECTS,
    # A model comparison is one person's task: its title is their first prompt
    # and its sides are their conversations, so it is kept with conversations,
    # even where the sandbox projects those sides run in are shared.
    "comparisons": PersonalResource.CONVERSATIONS,
    "comparison_sides": PersonalResource.CONVERSATIONS,
    "comparison_verdicts": PersonalResource.CONVERSATIONS,
    "files": PersonalResource.FILES,
    # Shared exactly when the vault is, so a shared connection's connector
    # definition is visible to everyone who sees the connection.
    "custom_connectors": PersonalResource.CONNECTIONS,
    # Who a skill is shared with: MindsHub mode only, where every resource
    # is partitioned, so this entry decides nothing in single-tenant mode.
    "skill_access": PersonalResource.SKILLS,
    # One person's own on/off per skill: kept with the skills it names, so
    # it is the partition's where skills are, and deployment-wide (keyed by
    # the person alone) where skills are left shared.
    "skill_user_setting": PersonalResource.SKILLS,
    "schedules": PersonalResource.SCHEDULES,
    # A person's inbox. Kept with schedules, its first source: a notice
    # carries its schedule's org_id, so it lands in the same partition.
    "notices": PersonalResource.SCHEDULES,
    "pins": PersonalResource.PINS,
    # The phones a person registered for push. Org mode only (cowork.services.push),
    # where every resource is partitioned, so this entry decides nothing in a
    # personal scope.
    "push_devices": PersonalResource.SETTINGS,
    # SettingService routes its own rows; ScopedSession leaves this table alone.
    "settings": PersonalResource.SETTINGS,
    # A person's saved doc themes, kept with their appearance settings. The
    # service also filters by the person, so a deployment that leaves settings
    # shared still shows each person only their own.
    "doc_theme": PersonalResource.SETTINGS,
}

# None keeps a store in each person's partition in every personal scope,
# whatever COWORK_PERSONAL_RESOURCES lists.
STORE_RESOURCE: dict[str, PersonalResource | None] = {
    "projects": PersonalResource.PROJECTS,
    # Publish history (cowork.services.publish), part of an artifact's
    # publish state.
    "publish": PersonalResource.PROJECTS,
    # What the server copied into each conversation's project-files folder
    # (cowork.services.project_file_copy.stage_project_files), kept where no pod and no
    # route reaches it.
    "project-file-copies": PersonalResource.PROJECTS,
    "files": PersonalResource.FILES,
    "skills": PersonalResource.SKILLS,
    "code-skills": PersonalResource.SKILLS,
    # The shipped text each adapted Factory skill started from
    # (cowork.services.skill_adaptation), kept beside the skills store.
    "skill-bases": PersonalResource.SKILLS,
    "data-vault": PersonalResource.CONNECTIONS,
    "memory": PersonalResource.MEMORY,
    # The HOME and TMPDIR each person's agent code runs with, and the
    # folders of their credential probes (cowork.code_sandbox). Every
    # person's own whenever identity headers are on, whatever the list leaves
    # shared, memory included: one person's pip cache, temporary files or
    # candidate credentials never reach another person's cells. The operator
    # view keeps the base store.
    "sandbox": None,
    # Lessons the browser agent keeps per site (cowork.services.browser):
    # always one person's, even where memory is shared across the org.
    "site_lessons": None,
}
