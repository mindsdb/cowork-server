"""Names and strings the sidecar shares with desktop main.

The suffixes, ``FACTORY_NEWER_REFUSAL``, ``RestoreMarker``, the redirect
route's path and its two bodies, the Library size limits, both
Library creation paths, End agent's close check and keep paths, the worktree
file route's path and its 404 detail, the session
events route's path, page limits and kinds, the session picks route's path
and its two refusals, the session continue route's path, its two answers,
its delivery values and its two refusals, the work item events route's path
and page limits, the work item page's Start path and its refusal codes, the
tray's routes and limits, the records routes with their refusals' statuses,
their cleanup failure's detail and their marker, the store layout's folder
names, the quarantine bucket's prefix, the variable that names the process's
own bucket, the codes that refuse Start work's Sign off, and a change card's
outcomes, refusals and ``card_changed`` are mirrored, under the same names, in
cowork's ``src/shared/factory-contract.ts``.
``FACTORY_SIGNED_IN_HEADER`` is mirrored in cowork's ``src/shared/server-launch.ts``,
and ``FACTORY_SIGNED_IN_ROUTES`` in cowork's desktop main.
Change both sides together. Desktop main shows the last stderr line that starts
with ``SERVER_REFUSAL_PREFIX`` after a failed start (``serverStartRefusal`` in
cowork's ``src/main/update-logic.ts``), so the other lines here reach the dev
without a mirror.
"""

import os
import re
import unicodedata
from collections.abc import Mapping
from enum import StrEnum
from pathlib import PurePath
from types import MappingProxyType
from typing import Annotated, Literal, Self, get_args
from uuid import UUID

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, field_validator, model_validator

from cowork.app_secret import SERVER_REFUSAL_PREFIX
from cowork.coding.project_models import MAX_PROJECT_RESOURCES
from cowork.factory.repository_import_contract import REPOSITORY_IMPORT_ADD_PATH, REPOSITORY_IMPORT_PREVIEW_PATH
from cowork.factory.work_item_contracts import WRITERS, FlowAgent, WorkItemMode

#: How long an agent's tool call waits for the user's answer once nothing else holds its ask: an ``ask_user``
#: question's ten minutes, and the ten minutes that a draft PR, Linear or repository request shares with its own work.
ASK_USER_TIMEOUT_SECONDS = 600
#: The tool timeout each launch gives its harness for Cowork's MCP server, so a question that an older ask holds can
#: wait past its own ten minutes (``mcp_questions``). Every other Cowork tool still ends within
#: ``mcp_bridge.TOOL_REPLY_SECONDS``. Mirrored in cowork's src/shared/factory-contract.ts.
COWORK_TOOL_TIMEOUT_SECONDS = 86_400
#: The variable of the ``cowork`` server's own environment in which a hosted tab's launch declares that tool timeout,
#: in seconds. ``mcp_bridge`` keeps its own literal, and a test pins it to this one. Mirrored in cowork's
#: src/shared/factory-contract.ts.
COWORK_TOOL_TIMEOUT_ENV = "COWORK_MCP_TOOL_TIMEOUT"

#: Why the answer route refuses to give a Codex engine agent a kept card's line with 409, which leaves the card open:
#: the user stopped the agent, another agent has its worktree, its queue is full, or Code didn't take the line.
#: Mirrored in cowork's src/shared/factory-contract.ts.
KeptLineRefusal = Literal["agent_stopped", "folder_moved", "queue_full", "line_not_sent"]

#: The reason ``AskBroker.answer`` gives with a 409 when the agent no longer
#: waits on the Inbox's answer: its own view settled the ask first
#: (``moved_on``), or the sidecar lost its wait (``hold_lost``).
#: Mirrored in cowork's src/shared/factory-contract.ts.
AnswerRefusal = Literal["moved_on", "hold_lost"]

#: The code of each refusal that a save from the window's editor, or a
#: restore, answers with a status of its own: a page file it won't replace
#: (409), a body over ``LIBRARY_MAX_BODY_BYTES`` (413), a store another
#: process holds (503), and a disk without room (507).
#: Mirrored in cowork's src/renderer/cowork/factory/library/usePageSave.ts
#: among ``SIDECAR_REASONS``.
SaveRefusal = Literal[
    "page_file_unreadable", "page_file_link", "page_file_too_large", "page_file_not_text", "page_file_read_only",
    "too_large", "store_busy", "disk_full",
]

#: The code of each refusal that the first read of a Library page with no
#: version yet (``head_version`` 0) answers with a status of its own: a file it
#: won't keep as version 1 (409), no file there (409 ``page_file_missing``), a
#: store another process holds (503), and a disk without room (507).
#: Mirrored in cowork's src/renderer/cowork/factory/library/pages.ts.
FirstReadRefusal = Literal[
    "page_file_unreadable", "page_file_link", "page_file_too_large", "page_file_not_text", "page_file_missing",
    "store_busy", "disk_full",
]

#: The code of each refusal that storing an image pasted into a page answers
#: with a status of its own: an image over ``LIBRARY_MAX_FILE_BYTES`` (413),
#: bytes that are no PNG, JPEG, GIF or WebP (415), a link, a file in place of
#: a folder, or a folder the sidecar may not write on the way to the
#: project's ``images/`` (409), a project's own Library folder that isn't
#: there, which Cowork never makes (409), and a disk without room (507).
#: Mirrored in cowork's src/renderer/cowork/factory/library/pages.ts
#: (``uploadPageImage``) and PageEditor.tsx (``IMAGES_FOLDER_REFUSALS``).
PastedImageRefusal = Literal[
    "too_large", "unsupported_image", "images_folder_link", "images_folder_not_a_folder", "images_folder_read_only",
    "images_folder_missing", "disk_full",
]

#: Every reason the sidecar writes when it withdraws a Codex engine's ask
#: that no one answered: the engine's own closes, a Stop, a quit, a lost
#: hold, and the session events that end the agent's wait. It also writes
#: "Superseded by a newer request" when ``pr_create_draft`` withdraws a Claude
#: Code tab's hook ask that a newer ask for the same draft PR replaces, and
#: "Agent interrupted" when the window's own Deny stops a Claude Code tab's
#: turn, which ends its other open dialogs unanswered,
#: "Request canceled" when the MCP client of a Claude Code or Codex tab
#: cancels its ``pr_create_draft`` or Linear call, as the user's Esc does, and
#: "Denied by another hook" when another PermissionRequest hook of the user's
#: denied a Claude Code tab's call while its card had no answer sent.
#: Mirrored in cowork's src/shared/factory-contract.ts.
EngineWithdrawal = Literal[
    "Agent withdrew the request", "Approval could not start", "Agent withdrew the question", "Agent interrupted",
    "Cowork restarted", "Hold lost", "Agent ended", "Agent relaunched", "Agent failed",
    "Superseded by a newer request", "Request canceled", "Denied by another hook", "Agent stopped",
]

#: Reasons reported by the answers route. A findings page edit closes a question
#: with its own reason even though no engine held the ask.
AnswerHistoryWithdrawal = Literal[EngineWithdrawal, "answered on the page"]

#: Why a record holds or closed: the sidecar's answer of the writer's state
#: on a queued record (``needs_you``, ``no_input_state``, ``stopped``), the
#: other holds as ``TrayHoldReason`` names them, ``writer_working`` for a
#: plan's line, which waits for the writer's turn to end
#: (``cowork.factory.plan_line``), and on a removed record, why desktop main
#: took it out of its queue: the user's Remove, a restart, a sign-out or
#: account switch, or ``not_delivered``, when Cowork's typing stopped after
#: its first key. The sidecar removes a plan's line that is no longer due as
#: ``not_due``. ``send_record_contracts`` names it with the records' other
#: literals, and a kept card's ``send_hold`` reads it too.
SendRecordReason = Literal[
    "needs_you", "no_input_state", "stopped", "unsent_text", "input_not_clear", "writer_paused", "writer_working",
    "removed_by_user", "restarted", "switched_accounts", "not_delivered", "not_due",
    "typed_not_sent", "queued_too_long", "writer_stopped", "writer_interrupted", "writer_failed", "writer_limited",
    "turn_error", "writer_ended",
]

#: What cut a kept card's original ask off: a crash or a relaunch (``restart``), a quit's exit receipt
#: or, for a Codex engine agent, the end of Cowork (``quit``), or the ten-minute limit of a tool call that waits on the user (``timeout``). Mirrored in
#: cowork's src/shared/factory-contract.ts (KEPT_CUTS).
KeptCut = Literal["restart", "quit", "timeout"]
#: What a kept card offers. Mirrored as KEPT_ACTIONS.
KeptAction = Literal["ask_again", "answer", "dismiss"]
#: What a kept card shows, the discriminator of ``ask_records.KeptShown``. Mirrored as KEPT_SHOWS.
KeptShows = Literal["plan", "questions", "draft_pr", "linear_write"]

#: The reason the sidecar closes a flow's last hand-off with, in the write that
#: records it (``handoffs.finish_final_handoff``): the agent's closing note is
#: on record and in History, and it waits on no one. Mirrored in cowork's
#: src/shared/factory-contract.ts as FINAL_HANDOFF_WITHDRAWAL.
FINAL_HANDOFF_WITHDRAWAL = "Work done"

#: The backup sits beside the database as its file name plus this suffix, so
#: ``cowork.db`` backs up to ``cowork.db.factory-backup``.
#: Mirrored in cowork's src/shared/factory-contract.ts.
FACTORY_BACKUP_SUFFIX = ".factory-backup"

#: The backup is written to ``<database file name>`` plus this suffix first
#: and then renamed over the backup (``backup_temp_path`` in
#: ``cowork.factory.backup``). A start cut off midway can leave it, and it
#: holds every record, so a records delete removes it with the backup, and so
#: does desktop main for each store Delete all marks.
#: Mirrored in cowork's src/shared/factory-contract.ts.
FACTORY_BACKUP_TEMP_SUFFIX = ".factory-backup.tmp"

#: Desktop main writes ``<database file name>`` plus this suffix when it
#: restores the backup, before the restored copy replaces the database.
#: Mirrored in cowork's src/shared/factory-contract.ts.
RESTORE_MARKER_SUFFIX = ".restored"

#: Desktop main copies the backup to ``<database file name>`` plus this
#: suffix, then renames that copy over the database. A start that applies
#: another store's records marker reads whether it is there
#: (``cowork.factory.records_delete``). Mirrored in cowork's
#: src/shared/factory-contract.ts.
RESTORE_TEMP_SUFFIX = ".factory-restore.tmp"

#: Before that rename, desktop main moves each of SQLite's companion files
#: aside, to its own name plus this suffix, so ``cowork.db-wal`` goes to
#: ``cowork.db-wal.factory-restore-old``. A set-aside file means the swap
#: began. Mirrored in cowork's src/shared/factory-contract.ts.
SET_ASIDE_SUFFIX = ".factory-restore-old"

#: SQLite's companion files beside a database, which the restore sets aside.
#: Mirrored in cowork's src/shared/factory-contract.ts.
SQLITE_COMPANION_SUFFIXES = ("-journal", "-wal", "-shm")

#: What follows ``SERVER_REFUSAL_PREFIX`` on the line the sidecar writes when
#: the database holds a factory revision this build doesn't ship. Desktop main
#: matches lines that start with the prefix and this text.
#: Mirrored in cowork's src/shared/factory-contract.ts.
FACTORY_NEWER_REFUSAL = "factory data is from a newer factory-m0 commit"


class RestoreMarker(BaseModel):
    """The JSON body desktop main writes to ``<database file name>`` plus
    ``RESTORE_MARKER_SUFFIX`` when it restores the backup, before the
    restored copy replaces the database.

    Mirrored in cowork's src/shared/factory-contract.ts, whose
    ``restoreMarkerJson`` writes ``restored_at`` as ISO 8601 in UTC. The
    sidecar reads only whether the marker exists (``cowork.factory.epoch``),
    never its body.
    """

    model_config = ConfigDict(frozen=True)

    restored_at: AwareDatetime


#: Desktop main sets this header on the proved window's request while its
#: current account still owns the running sidecar's store.
#: ``FACTORY_SIGNED_IN_ROUTES``, at the end of this module, lists the routes
#: that need it.
#: Mirrored in cowork's src/shared/server-launch.ts.
FACTORY_SIGNED_IN_HEADER = "X-Cowork-Factory-Signed-In"

#: The 401's detail and its request-log reason when a route in
#: ``FACTORY_SIGNED_IN_ROUTES`` finds no Factory owner on the sidecar: its
#: window is signed out, or it runs outside the Factory desktop.
SIGNED_IN_ACCOUNT_REQUIRED = "signed_in_account_required"

#: The 401's detail and its request-log reason when the sidecar holds a
#: Factory owner but a request to a route in ``FACTORY_SIGNED_IN_ROUTES``
#: lacks ``FACTORY_SIGNED_IN_HEADER`` with the value 1
#: (``cowork.factory.environment.require_signed_in_owner``), so the request
#: log tells a request desktop main didn't mark from a signed-out window.
FACTORY_ASSERTION_REQUIRED = "factory_assertion_required"

#: Mirrored in cowork's src/shared/factory-contract.ts. Identifies the desktop's recorded launch.
PROJECT_SKILLS_OFF_HEADER = "X-Cowork-Project-Skills-Off"
LAUNCH_SEQ_HEADER = "X-Cowork-Launch-Seq"

#: A desktop that can read subsequent pages of a skill bundle sends this header with value 1.
SKILL_PAGING_HEADER = "X-Cowork-Skill-Paging"
#: Desktop sends the JSON exit receipt with a registration when it already observed that process exit.
KNOWN_EXIT_HEADER = "X-Cowork-Known-Exit"

#: Desktop main's durable position in the active store's notification stream.
#: Mirrored in cowork's src/shared/factory-contract.ts.
FACTORY_NOTIFIER_CURSOR_PATH = "/api/v1/factory/notifier/cursor"


class NotifierCursor(BaseModel):
    """The stream position desktop main validates in cowork's src/main/factory/notifier-stream.ts."""

    model_config = ConfigDict(extra="forbid", strict=True, from_attributes=True)

    epoch: int = Field(ge=0)
    last_notified_seq: int = Field(ge=0)


#: The most UTF-8 bytes one Library page version holds. ``library_write``
#: refuses a longer body, and the window's intake refuses a text file over it.
#: Mirrored in cowork's src/shared/factory-contract.ts.
LIBRARY_MAX_BODY_BYTES = 2 * 1024 * 1024

#: The most bytes of one image file a Library page names. The page file route
#: answers 413 for a larger file, the paste route refuses to store one, and the
#: window refuses a larger paste before it uploads anything.
#: Mirrored in cowork's src/shared/factory-contract.ts.
LIBRARY_MAX_FILE_BYTES = 10 * 1024 * 1024

#: The most UTF-8 bytes a Code session reads from one team guidance document.
GUIDANCE_MAX_BYTES = 48_000

#: The most UTF-8 bytes per Factory standard, mirrored in cowork's src/shared/factory-contract.ts.
STANDARD_MAX_BYTES = 96_000

#: Maximum direct entries in one watched page folder before that folder's watch
#: stops for the rest of the run. Every other folder stays watched.
#: Mirrored in the desktop Library contract.
LIBRARY_WATCH_ENTRY_LIMIT = 10_000

#: Maximum Markdown files, at any depth, in a project's own Library folder. A
#: folder that holds more is refused at Save, and a listing that finds more
#: lists no new file. A file the folder's ``.gitignore`` and ``.coworkignore``
#: files name doesn't count. ``LIBRARY_WATCH_ENTRY_LIMIT`` counts something
#: else: the direct entries of each folder the watcher watches.
#: Mirrored in cowork's src/shared/factory-contract.ts.
LIBRARY_FOLDER_FILE_LIMIT = 50_000

#: Maximum image files, at any depth, that a listing of a project's own
#: Library folder takes. An image never counts toward
#: ``LIBRARY_FOLDER_FILE_LIMIT``, and a Markdown file never counts here. Past
#: this limit the walk takes no more images and goes on for Markdown files, and
#: the listing's ``skipped_files`` say ``too_many_images``.
#: Mirrored in cowork's src/shared/factory-contract.ts.
LIBRARY_FOLDER_IMAGE_LIMIT = 50_000

#: Maximum entries of any kind a walk of a project's own Library folder visits
#: before it stops, so a folder that holds a large code tree can't hold up a
#: Save or a start. A folder that its ignore files name counts as one
#: entry, and nothing below it counts, since the walk never enters it.
#: Mirrored in cowork's src/shared/factory-contract.ts.
LIBRARY_FOLDER_WALK_ENTRY_LIMIT = 1_000_000

#: The limit a listing found a project's own Library folder over, which it
#: keeps beside ``over_limit_at`` and ``ProjectLibraryFolder`` answers as
#: ``over_limit``. A listing over either limit lists no new file.
#: Mirrored in cowork's src/shared/factory-contract.ts.
LibraryFolderLimit = Literal[
    # More than ``LIBRARY_FOLDER_FILE_LIMIT`` Markdown files.
    "markdown_files",
    # More than ``LIBRARY_FOLDER_WALK_ENTRY_LIMIT`` entries of any kind, however few Markdown files.
    "entries",
]

#: Why a listing of a project's own Library folder made no page for a Markdown
#: or an image file it found, as each of a listing's ``skipped_files`` names it.
#: Mirrored in cowork's src/shared/factory-contract.ts.
LibrarySkipReason = Literal[
    # The Markdown file holds more than ``LIBRARY_MAX_BODY_BYTES``.
    "too_large",
    # The sidecar could not read the file, or found a link where the walk found the file.
    "unreadable",
    # A page's path can't hold the file's name or path.
    "name",
    # An image the walk found past ``LIBRARY_FOLDER_IMAGE_LIMIT``.
    "too_many_images",
]

#: The most skipped files one listing's answer names in ``skipped_files``,
#: the first by path, with the images past ``LIBRARY_FOLDER_IMAGE_LIMIT``
#: after every other file; its ``unlisted_files`` still counts them all.
#: Mirrored in cowork's src/shared/factory-contract.ts.
LIBRARY_SKIPPED_FILES_LIMIT = 1000

#: What kind of folder a Library folder Save's overlap refusal clashed with, which its detail names as
#: ``folder_kind`` beside the folder itself (``library_folder.LibraryFolderProjectRefused``).
#: Mirrored in cowork's src/shared/factory-contract.ts.
LibraryFolderClashKind = Literal[
    # A project's own folder (``Project.path``).
    "location",
    # A folder a project lists.
    "listed",
    # A checkout with no remote that a project names, which its agents work in in place.
    "repository",
    # Another project's extra folder.
    "extra",
    # Another project's Library folder (``library_folder_in_use``).
    "library",
]

#: What started a run over a project's own Library folder, which ``ProjectLibraryFolder.run`` answers as ``kind``
#: (``library_folder.LibraryFolderRun``). Mirrored in cowork's src/shared/factory-contract.ts.
LibraryFolderRunKind = Literal[
    # The Save of a picked folder, which walks it, saves it and lists it.
    "save",
    # "Look for new files".
    "look",
    # The sidecar's listing of each saved folder at its start.
    "start",
]

#: Where a run over a project's own Library folder stands, which ``ProjectLibraryFolder.run`` answers as
#: ``phase``. Mirrored in cowork's src/shared/factory-contract.ts.
LibraryFolderRunPhase = Literal[
    # The walk counts the folder's Markdown files (``found``).
    "finding",
    # The listing writes a page for each new file (``done`` of ``total``).
    "listing",
    # A Save waits for the file watcher to watch the folder's pages.
    "watches",
    # The run ended, with what it listed and left out.
    "listed",
    # The run stopped on an error, after ``listed`` pages, in the phase ``failed_in`` names.
    "failed",
]

#: Why a project's Library folder was not saved, or not listed. A refusal
#: leaves the project's Library as it was. A route answers each with 409 and
#: ``{"error": <code>, ...}`` as its detail (cowork/factory/library_folder_routes.py).
#: Mirrored in cowork's src/shared/factory-contract.ts.
LibraryFolderRefusal = Literal[
    # The picked folder isn't there, isn't a folder or isn't an absolute path; or the saved folder is gone.
    "library_folder_not_found",
    # The picked folder is itself a link. A link among its parents, such as /tmp, is resolved.
    "library_folder_link",
    # The picked folder is Cowork's data folder, a folder inside it, or a folder that holds it.
    "library_folder_data_folder",
    # The picked folder is a folder a project's agents work in unasked, a folder inside one, or a folder that
    # holds one: another project's own folder, which its chats and agents may write; each folder a project lists,
    # and each checkout with no remote, of this project or any other; and each extra folder another project lists,
    # which its agents read and write. Every store of this build counts. A checkout with a remote is saved, and so
    # are this project's own folder and its own extra folders. The refusal names the project as ``project_name``,
    # the folder as stored as ``folder``, its kind as ``folder_kind`` (``LibraryFolderClashKind``: ``location``,
    # ``listed``, ``repository`` or ``extra``), and whether it is this project's own as ``this_project``, which a
    # ``location`` never is.
    "library_folder_project_folder",
    # Another project's Library folder, in this store or another store of this build, is the picked folder, sits
    # inside it or holds it. The refusal names that project as ``project_name``, as its store's window shows it,
    # or ``cowork.factory.other_stores.OTHER_STORE_PROJECT`` where that store holds no name, and names the folder
    # as saved as ``folder``, with ``folder_kind`` ``library`` and ``this_project`` false.
    "library_folder_in_use",
    # The picked folder holds more than ``LIBRARY_FOLDER_FILE_LIMIT`` Markdown files, counting the earlier
    # pages a Save copies into it. The refusal carries that limit as ``limit``.
    "library_folder_too_large",
    # An earlier page's path in the picked folder holds something other than a version of that page: another
    # file, a part-written one, a link or a folder. The refusal names that path as ``path``.
    "library_folder_file_exists",
    # The project already has another Library folder, which can't be changed or cleared. A Save of the
    # folder it has answers that setting instead.
    "library_folder_already_set",
    # The sidecar may not open or read the folder, or a folder on the way to it: its permissions, or macOS's
    # privacy protection of a folder such as ~/Documents until the user grants Cowork access. A Save or a
    # listing.
    "library_folder_unreadable",
    # Cowork may not add a file to the picked folder: a read-only folder, one on a read-only volume, or one on a
    # volume that is full or over the user's quota, as the Save's write check or its copy finds it.
    "library_folder_unwritable",
    # A walk of the picked folder visited more than ``LIBRARY_FOLDER_WALK_ENTRY_LIMIT`` entries of any kind,
    # however few Markdown files it holds. The refusal carries that limit as ``limit``.
    "library_folder_too_many_entries",
    # An earlier page's file in Cowork's data folder holds what Cowork can't keep as a version (a link, a
    # file over the size limit or not valid UTF-8, or one it can't read), so a Save would leave it behind.
    # The refusal names the page's path as ``path``; Restore file on the page clears it.
    "library_folder_page_file_unkept",
    # The picked folder is a folder Factory keeps worktrees in, a folder inside one, or a folder that holds
    # one: the original root, the ``_cowork-factory`` folder of each chosen worktrees folder, and each root a
    # worktree not yet removed recorded. A folder named ``_cowork-factory``, or one inside it, counts for any store.
    "library_folder_worktrees_folder",
    # A Claude Code memory folder is the picked folder, sits inside it or holds it: the default or a project's
    # own, of any project in any store of this build, or Claude Code's config folder, the sidecar's own or one
    # a hosted tab of any store of this build ran with, which holds each repository's own memory folder while none is
    # stored. Claude Code writes any Markdown file there with no
    # permission ask, so a listing would add those files as source pages every agent in the project reads. The
    # memory folder's save refuses the same overlap from its side (``memory_folder_overlaps_library`` in
    # cowork/factory/standards_contract.py).
    "library_folder_memory_folder",
    # Another agent's or tool's config folder, which a Project's extra folders refuse as ``user_config_folder``, is
    # the picked folder, sits inside it or holds it: ``~/.codex`` or ``$CODEX_HOME``, ``~/.agents``, ``~/.ssh``,
    # ``~/.config`` and the rest of ``project_extra_folders.other_user_config_folders``, or the operator's managed
    # folder (``COWORK_MANAGED_DIR``), whose skills every Factory agent takes first and whose rules every turn reads.
    # Cowork writes a page's file into its Library folder, so a page edit would write into that agent's settings or
    # skills, and a listing would add their Markdown files as pages. Claude Code's config folder answers
    # ``library_folder_memory_folder``, which comes first.
    "library_folder_agent_config",
    # The Save copies the images pasted into the project's pages to ``images/`` in the picked folder, and
    # Cowork may not write there: ``images/`` is read-only, or locked. The pages themselves could be saved.
    "library_folder_images_read_only",
    # ``images`` in the picked folder, where the Save copies the project's pasted images, is a link.
    "library_folder_images_link",
    # ``images`` in the picked folder, where the Save copies the project's pasted images, is a file, a FIFO or a
    # socket rather than a folder.
    "library_folder_images_not_a_folder",
    # A pasted image's name in the picked folder's ``images/`` holds something other than that very image with one
    # name: another image, a part-written copy, the image with a second name someone made, a link, a folder or a
    # file the sidecar may not read. The refusal names that path, ``images/<name>``, as ``path``.
    "library_folder_image_exists",
    # A pasted image the Save copies, or a folder on the way to it, in Cowork's own data folder, where the paste
    # stored it, is one the sidecar may not read. The picked folder is fine, and another folder fails the same way.
    "library_folder_images_unreadable",
    # A top-level README.md, context.md, state.md or log.md the Save's body hands over as one of the project's own
    # pages changed after the Save's plan read it: its bytes, its kind's page, which the coordinator wrote or made
    # since, or the file itself, gone or now a link. The refusal names that file's path as ``path``, and the window
    # plans the Save again.
    "library_folder_project_pages_changed",
]

#: Why a picked worktrees folder was not saved, for the default in Settings ›
#: Factory › Work or for one Project in its Project settings. A refusal
#: leaves the setting as it was. The routes answer each with 422 and
#: ``{"code": <code>, "message": <text>}`` as its detail
#: (cowork/factory/worktree_folder_routes.py). A launch that finds the saved
#: folder failing one of these answers a ``*_unavailable`` reason of
#: ``LaunchFailedReason`` instead.
#: Mirrored in cowork's src/shared/factory-contract.ts.
WorktreesFolderRefusal = Literal[
    # The picked folder is in Cowork's private storage, or in a ``_cowork-factory`` folder.
    "worktrees_folder_private",
    # The picked folder, or its ``_cowork-factory`` folder, is in a Git checkout.
    "worktrees_folder_git",
    # The picked folder isn't an absolute path, isn't the user's or isn't writable, or its
    # ``_cowork-factory`` folder is a link or isn't a writable folder of theirs.
    "worktrees_folder_unwritable",
    # The picked folder's ``_cowork-factory`` folder overlaps one of a Project's extra folders, or one
    # Cowork can't check.
    "worktrees_folder_overlap",
    # The picked folder's ``_cowork-factory`` folder equals, sits inside or holds a Project's own Library
    # folder.
    "worktrees_folder_library",
]

#: A project's own Library folder: GET reads the setting and PATCH saves it.
#: POST on the listing path lists the folder's new Markdown files ("Look for
#: new files"). POST on the plan path checks a picked folder as the PATCH
#: would and names its top-level files a Save may hand over as the project's
#: own pages, writing nothing. The PATCH and both POSTs need the window's proof
#: and ``FACTORY_SIGNED_IN_HEADER``.
#: Mirrored in cowork's src/shared/factory-contract.ts.
FACTORY_PROJECT_LIBRARY_FOLDER_PATH = "/api/v1/factory/projects/{project_id}/library-folder"
FACTORY_PROJECT_LIBRARY_FOLDER_LISTING_PATH = FACTORY_PROJECT_LIBRARY_FOLDER_PATH + "/listing"
FACTORY_PROJECT_LIBRARY_FOLDER_PLAN_PATH = FACTORY_PROJECT_LIBRARY_FOLDER_PATH + "/plan"

#: A project's Shared context setting: GET reads it and PATCH saves it. The
#: PATCH needs the window's proof and ``FACTORY_SIGNED_IN_HEADER``.
#: Mirrored in cowork's src/shared/factory-contract.ts.
FACTORY_PROJECT_SHARED_CONTEXT_PATH = "/api/v1/factory/projects/{project_id}/shared-context"

#: The Claude Code sessions on this computer that a project's Claude Code
#: agents may message: GET reads the list and PUT replaces it. The PUT needs
#: the window's proof and ``FACTORY_SIGNED_IN_HEADER``.
#: Mirrored in cowork's src/shared/factory-contract.ts.
FACTORY_PROJECT_MESSAGE_SESSIONS_PATH = "/api/v1/factory/projects/{project_id}/message-sessions"

#: The most session names one project lists.
#: Mirrored in cowork's src/shared/factory-contract.ts.
MESSAGE_SESSIONS_MAX = 16

#: The longest session name a project lists, in Unicode code points after its
#: NFC form is trimmed.
#: Mirrored in cowork's src/shared/factory-contract.ts.
MESSAGE_SESSION_NAME_MAX_CHARS = 100

#: The character that stands for any text in a listed name, the empty text
#: included. A name holds at most one.
#: Mirrored in cowork's src/shared/factory-contract.ts.
MESSAGE_SESSION_WILDCARD = "*"

#: The fewest characters a name with a wildcard holds beside it, spaces not
#: counted, so one name can't open nearly every session.
#: Mirrored in cowork's src/shared/factory-contract.ts.
MESSAGE_SESSION_WILDCARD_MIN_CHARS = 3


class MessageSessionRefusalCode(StrEnum):
    """Why Save refused a session name.
    Mirrored in cowork's src/shared/factory-contract.ts."""

    #: The first name past ``MESSAGE_SESSIONS_MAX``, repeats not counted.
    too_many = "too_many"
    #: Nothing is left of the name once it is trimmed.
    empty = "empty"
    too_long = "too_long"
    #: A control character, a line break inside the name, or an invisible format character.
    invalid_characters = "invalid_characters"
    #: More than one wildcard, or fewer than ``MESSAGE_SESSION_WILDCARD_MIN_CHARS`` characters beside it.
    wildcard_too_wide = "wildcard_too_wide"


class MessageSessionRefusalDetail(BaseModel):
    """The 422 ``detail`` of a Save that refused a session name. Save changed
    nothing. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: MessageSessionRefusalCode
    #: The name as the user sent it, with ``?`` for a lone surrogate.
    name: str


class MessageSessions(BaseModel):
    """The session names a project lists, in the user's order. Mirrored in
    cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    project_id: str
    names: list[str]


class MessageSessionsWrite(BaseModel):
    """Save's body, which replaces the project's whole list.
    Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    names: list[str]


#: Maximum Unicode code points in the title sent by the window.
LIBRARY_MAX_TITLE_CHARS = 512

#: Where the window adds a page to the Library. Desktop main adds
#: ``FACTORY_SIGNED_IN_HEADER`` to a POST here (cowork's
#: src/main/server-token-listener.ts).
#: Mirrored in cowork's src/shared/factory-contract.ts.
FACTORY_LIBRARY_PAGES_PATH = "/api/v1/factory/library/pages"
#: The Library reader's margin conversations. Mirrored by cowork's src/shared/library-threads.ts.
FACTORY_LIBRARY_THREADS_PATH = FACTORY_LIBRARY_PAGES_PATH + "/{page_id}/threads"
FACTORY_LIBRARY_THREAD_PATH = FACTORY_LIBRARY_THREADS_PATH + "/{thread_id}"
#: The agent that wrote a selected passage, which a sub-session started from it goes under. A read that takes the
#: passage's anchor as its body. Mirrored in cowork's src/shared/factory-contract.ts.
FACTORY_LIBRARY_PASSAGE_WRITER_PATH = FACTORY_LIBRARY_PAGES_PATH + "/{page_id}/passage-writer"
FACTORY_LIBRARY_ATTACHMENT_PATH = FACTORY_LIBRARY_PAGES_PATH + "/attachment"
FACTORY_LIBRARY_ATTACHMENT_AVAILABILITY_PATH = FACTORY_LIBRARY_ATTACHMENT_PATH + "/availability"
#: One level of a project's own Library folder, which the Library list's folder group reads as each folder opens
#: (``cowork.factory.library_folder_tree``). Mirrored in cowork's src/shared/factory-contract.ts.
FACTORY_LIBRARY_FOLDER_TREE_PATH = "/api/v1/factory/library/folder-tree"
#: How many of a folder level's own files one read answers when it names no ``limit``, and the most it answers.
#: The list reads a long folder a part at a time, and a refresh reads each open level's loaded rows again in one
#: read, up to the most. Mirrored in cowork's src/shared/factory-contract.ts.
LIBRARY_FOLDER_LEVEL_PART = 200
LIBRARY_FOLDER_LEVEL_MAX = 1_000

#: The Library tray's routes. The window adds, lists and removes notes, and
#: resolves a send or takes it back to the tray (Back to tray); desktop main
#: alone posts a send and its delivery, releases a queued send and edits its
#: notes, with the window's proof and the launch's app secret. Mirrored in
#: cowork's src/shared/factory-contract.ts.
FACTORY_TRAY_PATH = "/api/v1/factory/library/tray"
FACTORY_TRAY_NOTES_PATH = FACTORY_TRAY_PATH + "/notes"
FACTORY_TRAY_NOTE_PATH = FACTORY_TRAY_NOTES_PATH + "/{note_id}"
FACTORY_TRAY_ANTON_RESPONSE_PATH = "/api/v1/responses/factory-tray"
FACTORY_TRAY_ATTEMPT_HEADER = "X-Cowork-Tray-Attempt"
FACTORY_TRAY_PREVIEW_PATH = FACTORY_TRAY_PATH + "/preview"
FACTORY_TRAY_SEND_PATH = FACTORY_TRAY_PATH + "/send"
FACTORY_TRAY_SENDS_PATH = FACTORY_TRAY_PATH + "/sends"
FACTORY_TRAY_COORDINATOR_PATH = FACTORY_TRAY_SENDS_PATH + "/{send_id}/coordinator"
FACTORY_TRAY_DELIVERY_PATH = FACTORY_TRAY_SENDS_PATH + "/{send_id}/delivery"
FACTORY_TRAY_RESOLVE_PATH = FACTORY_TRAY_SENDS_PATH + "/{send_id}/resolve"
FACTORY_TRAY_TAKE_BACK_PATH = FACTORY_TRAY_SENDS_PATH + "/{send_id}/take_back"
FACTORY_TRAY_RELEASE_PATH = FACTORY_TRAY_SENDS_PATH + "/{send_id}/release"
FACTORY_TRAY_SEND_NOTES_PATH = FACTORY_TRAY_SENDS_PATH + "/{send_id}/notes"
#: The user's Retry or Ask again (``tray_contracts.TrayRetry``).
FACTORY_TRAY_RETRY_PATH = FACTORY_TRAY_SENDS_PATH + "/{send_id}/retry"
#: The user's Send from the Chat composer that holds a Proposed send's notes, which reopens its ended Codex ·
#: MindsHub or Anton writer (``tray_contracts.TrayRetry``).
FACTORY_TRAY_REOPEN_PATH = FACTORY_TRAY_SENDS_PATH + "/{send_id}/reopen"

#: Desktop main's record of a text send, the user's text from Chat or the
#: coordinator's panel that waits in a hosted tab's queue, its mark that a
#: box took back the words of a record that closed unsent, and its start
#: read of every queued tray send and text send and of the closed text
#: sends whose words no box took yet. Mirrored in cowork's
#: src/shared/factory-contract.ts.
FACTORY_SEND_RECORDS_PATH = "/api/v1/factory/send-records"
FACTORY_SEND_RECORD_PATH = FACTORY_SEND_RECORDS_PATH + "/{record_id}"
FACTORY_SEND_RECORD_TAKEN_PATH = FACTORY_SEND_RECORD_PATH + "/taken"
#: The user's Resolve of a ``needs_attention`` or ``finished_unanswered``
#: record. Mirrored in cowork's src/shared/factory-contract.ts.
FACTORY_SEND_RECORD_RESOLVE_PATH = FACTORY_SEND_RECORD_PATH + "/resolve"
FACTORY_QUEUED_SENDS_PATH = "/api/v1/factory/queued-sends"

#: The longest message desktop main types into a Claude Code tab. A longer set
#: types only the send id, and the writer reads the notes with ``tray_read``.
#: Mirrored in cowork's src/shared/factory-contract.ts.
TRAY_TYPED_MAX_CHARS = 16_000

#: Maximum formatted message lengths, mirrored by cowork in src/shared/factory-contract.ts.
TRAY_CODEX_ENGINE_MAX_CHARS = 200_000
TRAY_CODEX_TAB_MAX_CHARS = 1_048_576

#: UTF-8 bytes in the single prompt argument to a Codex tab reopen.
TRAY_CODEX_TAB_PROMPT_MAX_BYTES = 262_144

#: The most code points in one note's text. Mirrored in cowork's
#: src/shared/factory-contract.ts.
TRAY_NOTE_MAX_CHARS = 4_000

#: The most code points in the input a person adds to an agent's plan ask,
#: with Keep planning or Approve plan. A hand-off's Send back takes the same
#: bound (``AskNoteText``). Mirrored in cowork's
#: src/shared/factory-contract.ts.
PLAN_NOTE_MAX_CHARS = 4_000


def _note_has_words(value: str) -> str:
    if not value.strip() or "\0" in value:
        raise ValueError("A note needs words")
    # A lone surrogate from the JSON decoder can't be stored or sent on.
    value.encode("utf-8")
    return value


#: The input a person adds to an answer: Keep planning's or Approve plan's on
#: a Claude Code agent's own plan, and a hand-off's Send back. It holds words
#: and no NUL, in at most PLAN_NOTE_MAX_CHARS code points.
AskNoteText = Annotated[str, StringConstraints(max_length=PLAN_NOTE_MAX_CHARS), AfterValidator(_note_has_words)]

#: The most characters of a Claude Code agent's own plan (its ExitPlanMode)
#: an ask shows. The person reads the plan whole before the go, and Claude
#: Code 2.1.337 sends a 60-step plan of 13,010 characters, past the 8,192
#: any other display string keeps. A longer plan's ask points to the
#: Terminal. Cowork's own plan asks keep the 8,192 their step_done summary
#: states.
ASK_PLAN_MAX_CHARS = 32_768

#: The most characters of Start work's draft a hand-off ask shows, and so
#: the longest draft Start work submits: the person reads the draft whole
#: before signing off, and their Sign off adds it to the work item's
#: description as they read it. ``step_done`` refuses a longer draft, or
#: one redaction changes, with ``draft_not_shown_in_full``.
START_DRAFT_MAX_CHARS = 65_536

#: The ``LibraryError`` codes that refuse Start work's Sign off when the work
#: item's description can't take the signed draft
#: (``handoff_answers._add_signed_draft``). The answer route sends the code
#: as the reason of a 409, ``{"reason": code}``. The codes say that the
#: description's file isn't text, became a link, is past the Library's size
#: limit or can't be read, that the draft would take the description past that
#: limit (``invalid_argument``), or that the work item has no description page
#: (``not_found``). The set holds every code that
#: ``library.append_to_work_item_note`` and the functions it calls raise.
#: Mirrored in cowork's src/shared/factory-contract.ts.
START_DRAFT_SIGN_OFF_REFUSALS: frozenset[str] = frozenset({
    "page_file_not_text", "page_file_link", "page_file_too_large", "page_file_unreadable", "invalid_argument",
    "not_found",
})

#: The same Library reason can refer to the description or to the shared findings file.
FINDINGS_WRITE_REFUSAL_STATUS = 409
FINDINGS_WRITE_REFUSAL_DETAIL = "findings"

#: Why the answer route refuses a Linear card, as the body's ``reason``. ``linear_changed``, with 409: the Project's
#: team or connection, or the work item's priority, changed since the card opened. ``linear_text_refused``, with 422:
#: the title or the description is blank, past its limit, or holds text Cowork hides as a credential. The card stays
#: open after both. Mirrored in cowork's src/shared/factory-contract.ts.
LINEAR_ANSWER_REFUSALS = ("linear_changed", "linear_text_refused")

#: The most notes one send carries. Mirrored in cowork's
#: src/shared/factory-contract.ts.
TRAY_SEND_MAX_NOTES = 200

#: The highest source line a send names for a note, which keeps the stored
#: line inside SQLite's integer range. Mirrored in cowork's
#: src/shared/factory-contract.ts.
TRAY_LINE_MAX = 10_000_000

#: The most prompts a send's answer lists in ``recent_prompts``. Mirrored in
#: cowork's src/shared/factory-contract.ts.
TRAY_RECENT_PROMPTS = 20

#: A prompt the user submitted, or Claude Code's idle reminder, closes a
#: Claude Code tab's open dialog only when the dialog opened at least this
#: long before the hook reached the sidecar. A prompt queued while a
#: permission dialog's hook was in flight, or an idle reminder sent just
#: before a teammate's dialog opened, therefore never closes the dialog it
#: raced, and nobody can read a dialog, close it and submit a prompt this
#: fast. Mirrored in cowork's src/shared/factory-contract.ts.
DIALOG_PROMPT_GRACE_SECONDS = 2

#: A take-back key that reached desktop main less than this long after a
#: queued prompt's ``drained_at`` still counts as before the drain.
#: ``drained_at`` is when the sidecar answers the Stop's hook, and Claude
#: Code drains its queue only after all its Stop hooks return, the user's
#: own included, which can be later. Mirrored in cowork's
#: src/shared/factory-contract.ts.
TRAY_DRAIN_MARGIN_SECONDS = 2

#: How long a tray send may stay in ``sending``, and a ``typed`` send that no
#: prompt holds may go without a ``written`` report, before the sidecar takes
#: it for lost and returns it with ``not_delivered``. Desktop main repeats
#: ``written`` well inside it while a dialog that fires no hook holds the
#: message, and the window reloads the tray once it passes. Mirrored in
#: cowork's src/shared/factory-contract.ts.
TRAY_SENDING_TIMEOUT_SECONDS = 120

#: How long a typed tray send or text send may wait for the prompt that holds
#: its message before it reads Needs attention, "typed, not sent": counted
#: from Cowork's Enter, from the latest ``written`` report while a dialog
#: holds the message, or, for a send typed while the writer's turn ran, from
#: that turn's end. Mirrored in cowork's src/shared/factory-contract.ts.
TRAY_SUBMIT_CHECK_SECONDS = 30

#: How long a send may wait in desktop main's queue, past the later of its
#: queuing and the writer's last turn end, before it reads Needs attention.
#: A send held because the writer waits on the user (``needs_you``) keeps
#: waiting, since that ask waits in the Inbox. Mirrored in cowork's
#: src/shared/factory-contract.ts.
TRAY_QUEUED_CHECK_SECONDS = 600

#: Where desktop main posts an Enter on a typed line in an agent's Terminal.
#: Mirrored in cowork's src/shared/factory-contract.ts.
FACTORY_REDIRECTS_PATH = "/api/v1/factory/sessions/{session_id}/redirects"


class RedirectSent(BaseModel):
    """The body desktop main posts to ``FACTORY_REDIRECTS_PATH``: when the user
    pressed Enter, and nothing else. The line's text never leaves desktop main.

    Mirrored in cowork's src/shared/factory-contract.ts, which writes ``at``
    as ISO 8601 in UTC.
    """

    model_config = ConfigDict(extra="forbid")

    at: AwareDatetime


class RedirectCounted(BaseModel):
    """The route's answer. Mirrored in cowork's src/shared/factory-contract.ts."""

    #: False when the session has no record or wasn't Working at ``at``.
    recorded: bool


def factory_newer_refusal_line(*, commit: str, revision: str) -> str:
    """The one stderr line a build writes when it refuses a database that a
    newer ``factory-m0`` commit migrated."""
    return (
        f"{SERVER_REFUSAL_PREFIX}{FACTORY_NEWER_REFUSAL}: {commit} (revision {revision}). "
        "Update this checkout to the newest factory-m0 commit and run make dev again."
    )


def factory_migration_failed_line(*, revision: str, error_class: str) -> str:
    """The one stderr line a failed factory migration writes. It names the
    revision and the exception's class, never its message or row values."""
    return f"{SERVER_REFUSAL_PREFIX}factory migration {revision} failed: {error_class}"


def factory_backup_failed_line(*, error_class: str) -> str:
    """The one stderr line a start writes when it can't write the backup. It
    names the exception's class, never its message, which can carry a path."""
    return f"{SERVER_REFUSAL_PREFIX}factory backup failed: {error_class}"


def foreign_key_check_failed_line(*, step: str, tables: list[str]) -> str:
    """The one stderr line a start writes when ``PRAGMA foreign_key_check``
    returns rows as the app's chain commits. It names the step that ran and
    the tables, never a row's values."""
    return (
        f"{SERVER_REFUSAL_PREFIX}{step} failed: rows in {', '.join(tables)} "
        "have a foreign key that names no row"
    )


#: The window creates a work item and approves its first agent. Mirrored in cowork src/shared/factory-contract.ts.
FACTORY_WORK_ITEMS_PATH = "/api/v1/factory/work-items"

#: What a work item's page reads for its history: the item's stored events
#: with ``seq`` above ``?after=<seq>``, up to ``?limit=`` of them, as
#: ``cowork.factory.schemas.WorkItemEventsPage``
#: (``cowork.factory.work_item_events``). Mirrored in cowork's
#: src/shared/factory-contract.ts.
WORK_ITEM_EVENTS_PATH = FACTORY_WORK_ITEMS_PATH + "/{work_item_id}/events"

#: The page size ``WORK_ITEM_EVENTS_PATH`` serves when ``?limit=`` is left
#: out, and the largest ``?limit=`` it takes. Mirrored in cowork's
#: src/shared/factory-contract.ts.
WORK_ITEM_EVENTS_DEFAULT_LIMIT = 200
WORK_ITEM_EVENTS_MAX_LIMIT = 500

#: The work item page's Start for one agent of its kind: POST it with the
#: window's proof and ``{"flow_agent": ...}``
#: (``cowork.factory.handoff_answers.open_next_agent``). Mirrored in cowork's
#: src/shared/factory-contract.ts.
WORK_ITEM_NEXT_AGENT_PATH = FACTORY_WORK_ITEMS_PATH + "/{work_item_id}/next-agent"

#: The ``error`` of ``WORK_ITEM_NEXT_AGENT_PATH``'s refusal body, which comes
#: with 422 for ``invalid_agent`` and 409 for every other code. No refusal
#: writes anything. Mirrored in cowork's src/shared/factory-contract.ts as
#: ``NEXT_AGENT_REFUSALS``.
NextAgentRefusalCode = Literal[
    # No current agent: a Draft, a done, dropped or combined work item, or one with no agent step.
    "not_open",
    # The work item's kind doesn't run the agent. A work item with no kind yet runs Start work alone.
    "invalid_agent",
    # Neither the current agent nor the one after it, or the current agent's
    # launch no longer names the work item's agent.
    "wrong_agent",
    # Another hand-off ask of the current agent holds its hand-off, named in
    # the body's ``ask_id``. An ended card whose own answer refuses it now
    # comes as this too.
    "ask_open",
    # The current agent's records were deleted, so no ask can open from its
    # session: neither its run again nor the agent after it.
    "redo_session_unavailable",
    # A Start is recorded on the current agent's hand-off and not used yet,
    # or an Anton agent's go bound its chat and waits for its first question.
    "go_pending",
    # The current agent still runs, or a Start again of its Codex tab that
    # started no agent still applies.
    "agent_running",
    # Start work's following agent waits for its signed draft.
    "sign_off_required",
    # The current agent was signed off with its draft PR due
    # (``handoffs.sign_off_successor``) and hasn't handed off since, so the
    # agent after it waits for that hand-off.
    "draft_pr_due",
    # Plan signed off locally and awaits the separate Linear ticket approval.
    "linear_ticket_due",
    # A stop that the current agent's skill declares has no answer from the
    # person yet, whether or not the agent has reported it. The gate route
    # answers the same code as its 409 ``detail``.
    "skill_stop_due",
]

#: The coordinator's panel: POST starts the Cowork project's coordinator from
#: the start card, and GET reads whether one runs. Mirrored in cowork
#: src/shared/factory-contract.ts.
FACTORY_COORDINATOR_PATH = "/api/v1/factory/coordinator"
REPLACED_SESSION_HEADER = "X-Factory-Replaced-Session"
FACTORY_COORDINATOR_LIFECYCLE_PATH = FACTORY_COORDINATOR_PATH + "/lifecycle"

#: A sub-session's start, from the popover on another agent's work (``cowork.factory.sub_sessions``): GET on the agent
#: reads what the popover opens on, and POST starts it. Mirrored in cowork src/shared/factory-contract.ts.
FACTORY_SUB_SESSIONS_PATH = "/api/v1/factory/sub-sessions"
SESSION_SUB_SESSION_PATH = "/api/v1/factory/sessions/{session_id}/sub-session"
#: "Report to {agent}" on a Codex · MindsHub or Anton sub-session (``cowork.factory.sub_session_reports``). A hosted
#: one takes the press as a send record of the ``sub_session_report`` box, which desktop main types.
SESSION_SUB_SESSION_REPORT_PATH = SESSION_SUB_SESSION_PATH + "/report"

#: The models the default harness's model menu lists, with the effort levels it offers each: the window's PUT names
#: them, the coordinator's ``work_item_suggest`` refuses a model outside the newest menu, and a start maps a suggested
#: depth onto the levels it offers the start's model (``cowork.factory.model_menu``). Mirrored in cowork
#: src/shared/factory-contract.ts.
FACTORY_MODEL_MENU_PATH = "/api/v1/factory/model-menu"

#: The person's "Suggest each agent's picks" and "Mode for new work items": GET reads them and PUT stores both.
#: Mirrored in cowork src/shared/factory-contract.ts.
FACTORY_WORK_SETTINGS_PATH = "/api/v1/factory/work-settings"

#: Harnesses the Start box in this build can launch: Claude Code and Codex
#: (``codex_tab``) in a hosted tab on the user's own sign-in, and a Codex
#: engine session, or an Anton conversation.
StartHarness = Literal["claude_code", "codex_tab", "codex_engine", "anton"]
LaunchMode = Literal["own_login", "mindshub"]

#: The harnesses desktop main runs in a hosted tab, which the spawn, exit,
#: restore and relaunch routes take. Mirrored in cowork's
#: src/shared/factory-contract.ts.
HostedHarness = Literal["claude_code", "codex_tab"]
HOSTED_HARNESSES: frozenset[HostedHarness] = frozenset(get_args(HostedHarness))


def start_launch_mode(*, harness: str) -> Literal["own_login"] | None:
    """The launch mode a Start's pick names on ``harness``: the user's own login on Claude Code. A Codex tab runs
    on the user's own Codex sign-in and a Codex engine session on MindsHub, and neither names a launch mode."""
    return "own_login" if harness == "claude_code" else None


def supports_launch_mode(*, harness: str, mode: LaunchMode | None) -> bool:
    """Only Claude picks a billing path. Codex names its path with the harness."""
    return mode in ("own_login", "mindshub") if harness == "claude_code" else mode is None


#: Effort values supported by the hosted Claude Start box, mirrored in cowork src/shared/factory-contract.ts.
ClaudeStartEffort = Literal["low", "medium", "high", "xhigh", "max"]

#: Codex's effort values: on Codex 0.173.0 every model offers ``low`` to
#: ``max``, and most add ``ultra``. They bound a ``codex_tab`` proposal's
#: effort and the ``recommended_effort`` a coordinator's ``session_propose``
#: suggests for Codex. A Codex engine Start takes the levels its model
#: advertises instead, any effort of the ``ReasoningEffort`` shape.
CodexEffort = Literal["low", "medium", "high", "xhigh", "max", "ultra"]

#: The agent a work item's first Start launches, by its kind of work: PR
#: review for ``pr_review``, Review for ``pr_fix``, and Start work for every other kind.
FirstAgent = Literal["start_work", "pr_review", "review"]

#: The agents a work item's first Start launches. Mirrored in cowork's
#: src/shared/factory-contract.ts.
FIRST_AGENTS: frozenset[FlowAgent] = frozenset(get_args(FirstAgent))

#: The 409 ``reason`` of a coordinator start, and the go check's ``detail``,
#: while the user's coordinator for the project is open. A coordinator start
#: also answers it while the project's coordinator exited with an error and
#: still offers Resume. Mirrored in cowork's src/shared/factory-contract.ts.
COORDINATOR_RUNNING = "coordinator_running"

#: The 422 ``reason`` of a Start click while a repository its work item holds has no checkout on this computer
#: (``work_item_repositories.uncloned_repositories``). The body's ``repositories`` names each one, and its ``detail``
#: is ``work_item_repositories.CLONE_REPOSITORY``. No go is recorded.
REPOSITORY_NOT_CLONED = "repository_not_cloned"

#: The 409 ``reason`` of a Start that sends no Mode pick and names the Mode its pill showed
#: (``start_box.FactoryStartRequest.shown_mode``), when its work item would start in another Mode. The body's
#: ``mode`` names that Mode. Nothing is created. Mirrored in cowork's src/shared/factory-contract.ts.
START_MODE_CHANGED = "mode_changed"

#: The 409 ``reason`` of a Start whose text holds bare ticket ids that link nothing, when the request's
#: ``shown_ticket_refs`` (``start_box.FactoryStartRequest``) leaves one of them out. The body's ``tickets`` holds each
#: id's ``ref`` and ``result``. Nothing is created. Mirrored in cowork's src/shared/factory-contract.ts.
TICKETS_UNLINKED = "tickets_unlinked"

#: Why a bare ticket id links nothing: Linear has no such ticket in the project's team, or nobody could ask.
#: Mirrored in cowork's src/shared/factory-contract.ts.
TicketRefResult = Literal["not_found", "could_not_check"]

#: The most ids a Start names in ``shown_ticket_refs``. Mirrored in cowork's src/shared/factory-contract.ts.
SHOWN_TICKET_REFS_MAX = 10

#: What the user's answer did with one row of a coordinator's change card: the
#: row ran (``applied``), the sidecar refused it (``refused``), or the user
#: left it unticked (``skipped``). Mirrored in cowork's
#: src/shared/factory-contract.ts.
WorkItemChangeOutcome = Literal["applied", "refused", "skipped"]
#: Why a ticked row of a change card was refused. The other rows still apply:
#: ``work_kind_fixed`` is the work item PATCH's own 409 for a kind that is
#: fixed, and a combine or a split has no route to apply it yet. Mirrored in
#: cowork's src/shared/factory-contract.ts.
WorkItemChangeRefusal = Literal["work_kind_fixed", "combine_unavailable", "split_unavailable"]
WORK_ITEM_CHANGE_REFUSALS: tuple[WorkItemChangeRefusal, ...] = get_args(WorkItemChangeRefusal)
#: The 409 ``reason`` of an answer to a change card that gained a row after the
#: window drew it: the window draws the card again and waits for another
#: click. Mirrored in cowork's src/shared/factory-contract.ts.
CARD_CHANGED = "card_changed"
#: The most rows one change card holds. A ``work_item_propose`` call past it
#: is refused with ``too_many_changes``.
WORK_ITEM_CHANGES_PER_CARD = 20

#: What End agent's confirm reads before the user ends an agent
#: (``cowork.factory.session_end.CloseCheck``).
#: Mirrored in cowork's src/shared/factory-contract.ts.
SESSION_CLOSE_CHECK_PATH = "/api/v1/factory/sessions/{session_id}/close-check"

#: The desktop window's preview, confirmation, launch signal and delivery receipt.
SESSION_RESUME_PATH = "/api/v1/factory/sessions/{session_id}/resume"
SESSION_RESUME_CONTINUATION_PATH = SESSION_RESUME_PATH + "/continuation"
SESSION_RESUME_CONFIRM_PATH = SESSION_RESUME_PATH + "/confirm"
SESSION_RESUME_MISSING_TRANSCRIPT_PATH = SESSION_RESUME_PATH + "/missing-transcript"
SESSION_RESUME_SIGNAL_PATH = SESSION_RESUME_PATH + "/signal"
SESSION_RESUME_RECEIPT_PATH = SESSION_RESUME_PATH + "/receipt"

#: The user's Cancel on an agent's own request to end: the agent keeps running.
#: Mirrored in cowork's src/shared/factory-contract.ts.
SESSION_CLOSE_KEEP_PATH = "/api/v1/factory/sessions/{session_id}/close-request/keep"

#: A file in one of an agent's working folders, read as ``/projects/{name}/files-raw/{path}`` reads a Project file,
#: for the agent tab, which shows an image an Anton agent saved in its checkout. The ``path`` query parameter is the
#: file's absolute path. It takes the window proof, and answers the file when the path, with no ``..`` part, lies
#: below a folder the signed-in account's session was given that Cowork hasn't removed, both as spelled (against the
#: folder as recorded or with its links resolved) and with its own links resolved: the session's own folders and each
#: branch folder it leased, after the agent ends or another agent takes the branch folder too. Any other path gets
#: 404 ``WORKTREE_FILE_NOT_FOUND``. Mirrored in cowork's src/shared/factory-contract.ts.
SESSION_WORKTREE_FILE_PATH = "/api/v1/factory/sessions/{session_id}/worktree-file"
#: The ``detail`` of ``SESSION_WORKTREE_FILE_PATH``'s 404. Mirrored in cowork's src/shared/factory-contract.ts.
WORKTREE_FILE_NOT_FOUND = "worktree_file_not_found"

#: What an agent's Chat reads: the session's stored events of
#: ``SESSION_EVENT_KINDS`` after ``?after=<seq>``, up to ``?limit=`` of them,
#: as ``cowork.factory.event_stream.SessionEventsPage``. Each item is the body the
#: stream's frame carries for the event. It answers 403 on a shared deployment,
#: 401 ``signed_in_account_required`` while the Factory desktop's window is
#: signed out, and 404 ``session_not_found`` for a session that isn't one of
#: the signed-in account's agents. Mirrored in cowork's
#: src/shared/factory-contract.ts.
SESSION_EVENTS_PATH = "/api/v1/factory/sessions/{session_id}/events"

#: The page size ``SESSION_EVENTS_PATH`` serves when ``?limit=`` is left out,
#: and the largest ``?limit=`` it takes. Mirrored in cowork's
#: src/shared/factory-contract.ts.
SESSION_EVENTS_DEFAULT_LIMIT = 200
SESSION_EVENTS_MAX_LIMIT = 500

#: The event kinds ``SESSION_EVENTS_PATH`` serves. Mirrored in cowork's
#: src/shared/factory-contract.ts.
SESSION_EVENT_KINDS = ("turn.started", "turn.ended", "tool.used", "compacted", "conversation.started")

#: Where the window saves a hosted Claude Code agent's model and effort
#: picks, as ``cowork.factory.schemas.SessionPicksWrite``, for the agent
#: to take when its process next starts, as ``--model`` and ``--effort``, with Ultracode
#: beside the effort. The composer sends its whole pick: a null ``model``
#: keeps the agent's model, and a null ``effort`` picks Default effort, which
#: passes no ``--effort``. A ``PUT`` answers the saved picks
#: (``cowork.factory.schemas.SessionPicks``). It answers 401
#: ``signed_in_account_required`` without a signed-in account, 403
#: ``WindowProof.REFUSAL`` without the window proof, 404 ``session_not_found``
#: for a session that isn't one of the signed-in account's agents, 409
#: ``SESSION_PICKS_LOCKED`` for an agent whose picks the window can't change,
#: 422 ``SESSION_PICKS_EFFORT_REQUIRED`` for Ultracode with no level to ride
#: on, and the standard 422 for a body the model refuses.
#: Mirrored in cowork's src/shared/factory-contract.ts.
SESSION_PICKS_PATH = "/api/v1/factory/sessions/{session_id}/picks"

#: The 409 ``detail`` of ``SESSION_PICKS_PATH`` for a Codex tab, a Codex
#: engine agent or an Anton agent, whose picks keep their own paths, for a Done
#: agent, whose row takes no event, for a Claude Code agent whose newest
#: launch's process hasn't registered, whose spawn would replace the saved
#: effort with the launch's own, and for a coordinator whose newest launch is
#: open, whose picks stay as they are while it runs.
#: Mirrored in cowork's src/shared/factory-contract.ts.
SESSION_PICKS_LOCKED = "picks_locked"

#: The 422 ``detail`` of ``SESSION_PICKS_PATH`` for a write that turns on or
#: keeps Ultracode while the resume would pass no ``--effort``: desktop main
#: passes Ultracode only beside ``--effort``, so the pick would show an
#: Ultracode the agent never gets. The window asks the user to pick an effort.
#: Mirrored in cowork's src/shared/factory-contract.ts.
SESSION_PICKS_EFFORT_REQUIRED = "effort_required"

#: Continue on an agent's page and its work item's page, which carries a
#: person's Sign off, or their answer to a Codex tab writer's plan, to the agent
#: again when its line never reached it (``cowork.factory.sign_off_line``,
#: ``cowork.factory.plan_line``). A ``GET`` answers ``SessionContinue``:
#: whether the line is due, the answered ask it names, and which line it is.
#: A ``POST``, behind the window proof, checks again and answers
#: ``SessionContinueSent``. For a hosted tab it re-arms the line's claim, and
#: the window then queues the line as a ``sign_off_delivery`` or
#: ``plan_delivery`` send record (``delivery`` is ``window``). For a Codex engine agent the sidecar
#: gives the line itself (``delivery`` is ``sent``). Both answer 401
#: ``signed_in_account_required`` without a signed-in account and 404
#: ``session_not_found`` for a session that isn't one of the signed-in
#: account's agents, and the ``POST`` answers 403 ``WindowProof.REFUSAL``
#: without the window proof. The ``POST``'s own refusals carry their code both
#: as the ``detail`` and in ``ERROR_CODE_HEADER``: 409 ``CONTINUE_NOT_DUE``,
#: 409 ``CONTINUE_ON_ITS_WAY``, 409 ``EngineRecordsDeleted.code`` (``cowork.coding.control_errors``) for a
#: Codex engine agent whose task Code deleted, and 503
#: ``CONTINUE_UNAVAILABLE``. Mirrored in cowork's src/shared/factory-contract.ts.
SESSION_CONTINUE_PATH = "/api/v1/factory/sessions/{session_id}/continue"

#: The 409 of ``SESSION_CONTINUE_PATH``'s ``POST`` when the line is no longer
#: due: a turn started after the answer, a newer sign-off or plan replaced it, a
#: Codex tab moved to another conversation, or a
#: Codex engine agent runs a turn, ended, or a Stop is stopping or stopped it.
#: The window hides Continue. Mirrored in cowork's src/shared/factory-contract.ts.
CONTINUE_NOT_DUE = "continue_not_due"

#: The 409 of ``SESSION_CONTINUE_PATH``'s ``POST`` when a hosted tab's line is
#: still on its way: a ``sign_off_delivery`` or ``plan_delivery`` send record of the agent's newest
#: launch waits in desktop main's queue, or Cowork's Enter typed one less than
#: ``TRAY_SUBMIT_CHECK_SECONDS`` ago and the hook hasn't reported its turn. The
#: line's claim stays, and the window offers Continue again, since a line that
#: started no turn by then never reached the agent. Mirrored in cowork's
#: src/shared/factory-contract.ts.
CONTINUE_ON_ITS_WAY = "continue_on_its_way"

#: The 503 of ``SESSION_CONTINUE_PATH``'s ``POST`` when the sidecar can't give a
#: Codex engine agent its line now: this process runs no Code service for the
#: desktop's store, the desktop pushed no MindsHub key, or Code refused the
#: turn. The line's claim stays as it was, and the window offers Continue
#: again. Mirrored in cowork's src/shared/factory-contract.ts.
CONTINUE_UNAVAILABLE = "continue_unavailable"

#: Who sends the line after a ``POST`` to ``SESSION_CONTINUE_PATH``: the
#: window, through desktop main's send queue (``window``), or the sidecar,
#: which already gave it to Code (``sent``). Mirrored in cowork's
#: src/shared/factory-contract.ts.
ContinueDelivery = Literal["window", "sent"]

#: Which line Continue carries: a Sign off's (``SIGN_OFF_LINE``), or the approval or Keep planning of a Codex tab
#: writer's plan (``send_record_contracts.PLAN_LINES``). Mirrored in cowork's src/shared/factory-contract.ts.
ContinueLine = Literal["sign_off", "skill_stop", "plan_approved", "keep_planning"]


class SessionContinue(BaseModel):
    """The ``GET`` answer of ``SESSION_CONTINUE_PATH``: whether Continue's line is due, and the answered ask it
    carries and its line, None when it isn't due. Mirrored in cowork's src/shared/factory-contract.ts."""

    due: bool
    ask_id: str | None
    line: ContinueLine | None = None


class SessionContinueSent(BaseModel):
    """The ``POST`` answer of ``SESSION_CONTINUE_PATH``: who sends the line, and the answered ask it carries and its
    line. Mirrored in cowork's src/shared/factory-contract.ts."""

    delivery: ContinueDelivery
    ask_id: str
    line: ContinueLine


#: More time on an Anton question's card: Anton waits five more minutes, and
#: the ask's ``expires_at`` moves with it. Answers the new deadline, or 409
#: ``moved_on`` once Anton no longer waits on the question, 404 for an ask
#: that isn't one of the signed-in account's, and 422 ``anton_only`` for any
#: other ask.
#: Mirrored in cowork's src/shared/factory-contract.ts.
ASK_MORE_TIME_PATH = "/api/v1/factory/asks/{ask_id}/more-time"

#: A Start of a next agent whose folder another agent still works in, kept on its open ask
#: (``cowork.factory.queued_starts``): PUT queues it, DELETE cancels it, and PUT on the hold keeps it from starting
#: until the person clicks. Desktop main reads the ones it can start at ``FACTORY_QUEUED_STARTS_PATH``, which writes
#: nothing. Mirrored in cowork's src/shared/factory-queued-start.ts.
QUEUED_START_PATH = "/api/v1/factory/asks/{ask_id}/queued-start"
QUEUED_START_HOLD_PATH = QUEUED_START_PATH + "/hold"
FACTORY_QUEUED_STARTS_PATH = "/api/v1/factory/queued-starts"
#: The most one queued Start may hold once encoded: a start line at its own bound, and the click's checks.
QUEUED_START_MAX_BYTES = 1_048_576
#: Why the PUT queues nothing, beside the 404 and the 422 an answer gets. Mirrored there as ``QUEUE_START_REFUSALS``.
QueueStartRefusal = Literal[
    "ask_closed", "ask_reopened", "go_changed", "not_open", "sign_off_required", "linear_ticket_due",
    "code_worktree_unavailable", "already_queued", "not_queueable",
]
#: Why a go marked with its queue records nothing: ``queue_changed`` once the queue was canceled, replaced or held or
#: its ask moved on, and ``queue_waits`` while its folder isn't free. Mirrored there as ``QUEUED_GO_REFUSALS``.
QueuedGoRefusal = Literal["queue_changed", "queue_waits"]

#: The History of an agent's page and a work item's page: the signed-in
#: account's closed asks of one work item or one agent, newest first
#: (``cowork.factory.schemas.AnswerHistory``). Mirrored in cowork's
#: src/shared/factory-contract.ts as ``FACTORY_ANSWERS_PATH``.
FACTORY_ANSWERS_PATH = "/api/v1/factory/answers"

#: Delete one agent's records, from its row in Agents. Answers 204, or 409
#: ``agent_running`` while the agent runs, or 404 ``unknown_agent`` for a
#: session that isn't one of the signed-in account's agents. Like
#: ``FACTORY_RECORDS_PATH``, it answers 401 ``signed_in_account_required``
#: without a signed-in account, 403 ``WindowProof.REFUSAL`` without the
#: window proof, and 500 ``RECORDS_DELETE_CLEANUP_FAILED`` once the delete
#: committed and a step after the commit failed, which a retry finishes.
#: Mirrored in cowork's src/shared/factory-contract.ts.
SESSION_RECORDS_PATH = "/api/v1/factory/sessions/{session_id}/records"

#: Delete all of the signed-in user's records in the running store, from
#: Settings. Desktop main calls it, and then marks the user's other stores.
#: Answers 204, or 500 ``RECORDS_DELETE_CLEANUP_FAILED`` once the delete
#: committed and a step after the commit failed, which a retry finishes. It
#: answers 401 and 403 as ``SESSION_RECORDS_PATH`` does.
#: Mirrored in cowork's src/shared/factory-contract.ts.
FACTORY_RECORDS_PATH = "/api/v1/factory/records"

#: The ``detail`` of both records routes' 500 when the delete committed and a
#: step after the commit failed: the scrub (``VACUUM`` and the truncating
#: checkpoint), an engine agent's file step, or a backup's removal. The
#: records are gone, and a retry of the same delete runs those steps again. A
#: failure before or during the commit answers an ordinary 500, with nothing
#: deleted. The 500 also carries it in ``ERROR_CODE_HEADER``. Desktop main
#: reads that header for ``SESSION_RECORDS_PATH``, where it sees the delete
#: complete without its body, and the body's detail for
#: ``FACTORY_RECORDS_PATH``, where it sends the request. On either, it drops
#: the Terminal output of the agents the delete covered, as on a 204.
#: Mirrored in cowork's src/shared/factory-contract.ts.
RECORDS_DELETE_CLEANUP_FAILED = "records_delete_cleanup_failed"

#: The response header that names an answer's code: both records routes
#: answer ``RECORDS_DELETE_CLEANUP_FAILED`` in it, and Code's routes and the
#: worktree reacquire route answer ``EngineRecordsDeleted.code``
#: (``cowork.coding.control_errors``) in it. Code's routes
#: (``cowork.api.v1.endpoints.coding``) name it by its literal value.
#: Mirrored in cowork's src/shared/factory-contract.ts.
ERROR_CODE_HEADER = "X-MindsHub-Error-Code"

#: The ``detail`` of the two refusals of ``SESSION_RECORDS_PATH``'s own
#: check. The 401 and the 403 that both records routes answer come from their
#: guards, and their details aren't among these.
#: Mirrored in cowork's src/shared/factory-contract.ts.
RecordsDeleteRefusal = Literal[
    # 409: the agent is still running; End or Stop it first.
    "agent_running",
    # 404: no agent with that id belongs to the signed-in user.
    "unknown_agent",
]

#: The HTTP status each ``RecordsDeleteRefusal`` comes with, and no other.
#: Mirrored in cowork's src/shared/factory-contract.ts.
RECORDS_DELETE_REFUSAL_STATUS: Mapping[RecordsDeleteRefusal, int] = MappingProxyType(
    {"agent_running": 409, "unknown_agent": 404},
)

#: Desktop main writes this file beside a store's database when Delete all
#: deletes the user's records in another store. Each start of the account,
#: before it serves, applies its own store's marker and then the marker of
#: each of the account's other stores (``apply_pending_records_delete_at_start``
#: in ``cowork.factory.records_delete``). Another store's marker applies in
#: place once that store stands at the starting build's heads. A store no
#: process serves again, which is a quarantine bucket other than the one
#: ``PROCESS_QUARANTINE_BUCKET_ENV`` names or a store whose marker says
#: ``served_again`` false, has it applied on a migrated copy when it is
#: behind those heads. Any other store behind them keeps it for a start of
#: its own. A store newer than the starting build, or one desktop main still
#: owes a restore, keeps it too, and a store the factory lineage never ran on
#: holds no records, so its marker goes. The served store's marker goes once
#: its delete committed and its scrub came out clean. Another store's goes
#: once its delete and every step after it succeeded, its engine agents'
#: Code tasks and Codex's scrub included.
#: Mirrored in cowork's src/shared/factory-contract.ts.
PENDING_RECORDS_DELETE_MARKER = ".pending-records-delete"

#: Desktop main names a quarantine bucket, the folder in the account's
#: ``orgs`` folder that a desktop process makes when it can't name the
#: organization (``orgStoreRoot`` in cowork's src/main/account-data.ts), with
#: this prefix and random hex. No later process serves it. A start applies
#: such a bucket's records marker on a migrated copy when the bucket is behind
#: this build's heads (``cowork.factory.records_delete``).
#: Mirrored in cowork's src/shared/factory-contract.ts.
QUARANTINE_PREFIX = "_unresolved-"

#: The folder in an account's root, which is the sidecar's ``COWORK_HOME``,
#: that holds each organization's store, ``orgs/<id>``, quarantine buckets
#: included (``ORGS_DIR`` in cowork's src/main/account-data.ts). A start walks
#: it to apply the account's other stores' records markers
#: (``cowork.factory.records_delete``).
#: Mirrored in cowork's src/shared/factory-contract.ts.
ORGS_FOLDER = "orgs"

#: A store's Code root, in the store's folder. Desktop main's ``orgStoreEnv``
#: (cowork's src/main/account-data.ts) sets ``COWORK_CODING_DIR`` to it, and
#: the account root's default Code root is the same folder. Applying another
#: store's records marker removes a deleted engine agent's Code task under it.
#: Mirrored in cowork's src/shared/factory-contract.ts.
STORE_CODING_FOLDER = "coding"

#: An account's stores, as desktop main lays them out, are the account root,
#: which is the sidecar's ``COWORK_HOME``, and each folder in the root's
#: ``ORGS_FOLDER``, quarantine buckets (``_unresolved-*``) included. Each
#: store keeps its database under this name and its Code root in
#: ``STORE_CODING_FOLDER``.
STORE_DATABASE = "cowork.db"

#: The folder in the desktop's shared home that holds the root of each account
#: but the one that owns the shared home, ``accounts/<id>`` (``ACCOUNTS_DIR``
#: in cowork's src/main/account-data.ts). Desktop main runs such an account's
#: sidecar with ``COWORK_HOME`` set to its root and ``COWORK_SHARED_HOME`` to
#: the shared home (``cowork.common.paths.shared_cowork_home``), and each root
#: holds its own ``ORGS_FOLDER``. A Library folder's Save and Claude Code's
#: memory folder read the stores there (``cowork.factory.other_stores``).
ACCOUNTS_FOLDER = "accounts"

#: The environment variable in which desktop main names, to every sidecar it
#: spawns, the folder of the quarantine bucket its own process makes
#: (``QUARANTINE_ACCOUNT`` in cowork's src/main/account-data.ts), whether or
#: not that folder exists yet. That process can serve its bucket again, and
#: its updater's trial start of a new build can roll back to a build that
#: would refuse a bucket the trial start migrated. So a start treats that
#: bucket as an organization's store, whose marker waits while it is behind
#: this build's heads (``cowork.factory.records_delete``). With the variable
#: unset, no bucket is that process's own.
#: Mirrored in cowork's src/shared/factory-contract.ts.
PROCESS_QUARANTINE_BUCKET_ENV = "COWORK_PROCESS_QUARANTINE_BUCKET"


class PendingRecordsDelete(BaseModel):
    """The JSON body of ``PENDING_RECORDS_DELETE_MARKER``.

    Mirrored in cowork's src/shared/factory-contract.ts, whose
    ``pendingRecordsDeleteJson`` writes ``requested_at`` as ISO 8601 in UTC.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The Factory user whose records the store deletes.
    user_id: str = Field(min_length=1, max_length=255)
    #: When the person asked. The store deletes the records of the sessions it
    #: had by then, and a session that started later keeps its records.
    requested_at: AwareDatetime
    #: Whether a process can serve the store again. Desktop main writes False
    #: for a store under ``orgs/<id>`` whose id is not among the person's
    #: organizations, when it could read them. The server then treats the
    #: store as it treats a quarantine bucket: its engine agents lose their
    #: Code tasks whatever their state, since none of them runs again, and a
    #: store behind this build's heads has its marker applied on a migrated
    #: copy. The bucket that ``PROCESS_QUARANTINE_BUCKET_ENV`` names stays an
    #: organization's store whatever this says, and the server ignores it at
    #: the account root, which serves again. A marker without the field
    #: comes from a build that predates it.
    served_again: bool = True


# --- The Claude Code launch -------------------------------------------------
#
# Desktop main is the only caller of these routes. Each takes the loopback
# desktop guard, the single-user guard and the launch's app secret, which the
# sidecar holds only after the launch hand-off. Every name below is mirrored
# under the same name in cowork's src/shared/factory-contract.ts, and both
# sides pin the values in a test.

# Desktop main mirrors the stop routes and the stored session ID bound in src/shared/factory-contract.ts.
STOP_NOW_PATH = "/api/v1/factory/agents/stop"
STOP_ALL_NOW_PATH = "/api/v1/factory/agents/stop-all"
STOP_READY_PATH = "/api/v1/factory/agents/stop-ready"
STOP_OBSERVATION_PATH = "/api/v1/factory/agents/stop-observation"
STOP_SESSION_ID_MAX_CHARS = 255
#: How a stop ends the agent: "now" sends the stop key at once, without a note, and "wrap_up" (Stop) lets the
#: running turn end, then has the agent write its resume card before it stops. Mirrored as STOP_HOWS in cowork's
#: src/shared/factory-contract.ts.
StopHow = Literal["now", "wrap_up"]
#: Why a wrap-up hasn't finished, as ``line_args.cause`` names it with ``stop_wrap_up_unfinished``. Before the agent
#: wrote its note: its Stop hook listed background tasks or recurring session crons, or it set a wait with
#: ``waiting_set``. Before the text went in, once ``session_wrap_up.WRAP_UP_LIMIT`` passed: a dialog held the
#: agent's terminal, Cowork found no terminal or agent-list row for it, or the text wasn't given for another reason,
#: on any harness. Mirrored as WRAP_UP_CAUSES in cowork's src/renderer/cowork/factory/inbox/inboxModel.ts.
WrapUpCause = Literal["background_tasks", "recurring_crons", "waiting_set", "dialog", "no_row", "not_typed"]
#: The fixed text Stop types into an agent once its running turn ends, queues for a Code mode engine agent, and sends
#: as an Anton agent's next turn.
#: The wrap-up turn is recognized by this exact text, so it stays English and never enters a locale catalog.
#: Mirrored as WRAP_UP_TEXT in cowork's src/shared/factory-contract.ts.
WRAP_UP_TEXT = "Write your resume card, then stop."

# --- Claude Code's agent list -------------------------------------------------
#
# Desktop main polls ``claude agents --json`` for the Claude Code processes it
# launched and posts what it saw here with the bearer token. The route approves
# nothing, so it takes no window proof. Each name below is mirrored under the
# same name in cowork's src/shared/factory-contract.ts.

#: Mirrored in cowork's src/shared/factory-contract.ts.
AGENT_VIEW_PATH = "/api/v1/factory/agent-view"
#: The most sessions one poll reports. Mirrored in cowork's src/shared/factory-contract.ts.
AGENT_VIEW_SESSIONS_MAX = 256
#: The longest ``waiting_for`` one row carries. Mirrored in cowork's src/shared/factory-contract.ts.
AGENT_VIEW_WAITING_FOR_MAX_CHARS = 200

#: A row's ``status`` in ``claude agents --json``. Mirrored in cowork's
#: src/shared/factory-contract.ts (``AGENT_VIEW_STATUSES``).
AgentViewStatus = Literal["busy", "waiting", "idle"]


class AgentViewRow(BaseModel):
    """The agent list's row for one process. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: AgentViewStatus
    #: What the agent waits for, such as ``permission prompt``; None unless it waits.
    waiting_for: str | None = Field(default=None, max_length=AGENT_VIEW_WAITING_FOR_MAX_CHARS)


#: The longest ``tool`` one screen read carries. Mirrored in cowork's src/shared/factory-contract.ts.
AGENT_VIEW_SCREEN_TOOL_MAX_CHARS = 200

#: The dialog that blocks the agent on its tab's screen: Claude Code's tool permission dialog (``permission``), or a
#: dialog that is neither that nor one Factory handles or leaves alone on purpose (``unreadable``). Mirrored in cowork's
#: src/shared/factory-contract.ts (``AGENT_VIEW_SCREEN_DIALOGS``).
AgentViewScreenDialog = Literal["permission", "unreadable"]


class AgentViewScreen(BaseModel):
    """What desktop main read off a Claude Code tab's screen mirror at the poll. Mirrored in cowork's
    src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dialog: AgentViewScreenDialog
    #: The label Claude Code draws for the tool a permission dialog asks about, such as ``Bash``, or a connector's name
    #: and its tool's title for an MCP tool, cut to the bound; None when the screen didn't show one desktop main could
    #: read.
    tool: str | None = Field(default=None, max_length=AGENT_VIEW_SCREEN_TOOL_MAX_CHARS)
    #: The name Claude Code draws in a permission dialog's header for the teammate or subagent that asks, as
    #: "worker3" in Claude Code 2.1.355's " Edit file · from the worker3 agent", cut to the bound; None for the
    #: agent's own dialog and for ``unreadable``.
    agent: str | None = Field(default=None, max_length=AGENT_VIEW_SCREEN_TOOL_MAX_CHARS)
    #: Whether the dialog's header row, the tool's title line that carries " · from the <name> agent" for another
    #: agent, was on the screen with a name desktop main could read, so ``agent`` was read off it. False while a tall
    #: dialog's header is off the top of a short window, while the header shows " · from" with a name desktop main
    #: couldn't read, or while the window cut the header with "…" before a whole " · from the <name> agent" could show,
    #: as " Bash command · fr…" or " Bash comm…", where a null ``agent`` says the name is unknown, not that the dialog is
    #: the agent's own, and for every ``unreadable`` reading. Desktop main sends it on every reading; a desktop that predates it sends
    #: none, which reads as a header on the screen.
    header_shown: bool = True


class AgentViewSession(BaseModel):
    """One running Claude Code process desktop main launched, and its row.
    Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str = Field(min_length=1, max_length=STOP_SESSION_ID_MAX_CHARS)
    #: The seq of the process's recorded ``session.launching`` event.
    launch_seq: int = Field(ge=0)
    pid: int = Field(gt=0)
    #: When desktop main spawned the process, which can come long after the
    #: launch's go check, as when the worktree's setup runs first.
    spawned_at: AwareDatetime
    #: None when the agent list had no row with this pid, as while Claude
    #: Code shows its folder-trust prompt.
    row: AgentViewRow | None
    #: The dialog that blocks the agent on its tab's screen. Desktop main sends null when it read the screen and found
    #: no such dialog, and null with ``screen_lost`` when the tab has no screen to read (no mirror, a dropped mirror or
    #: a host that is gone). It leaves the key out when one read timed out or threw, or when a view Claude Code draws
    #: over the dialog, such as the transcript view, hides it, so the sidecar keeps the last reading
    #: (``"screen" in model_fields_set``). It sends ``unreadable`` only while the row reads ``waiting`` for something
    #: other than ``dialog open``, or while the row doesn't read ``waiting`` for ``dialog open`` and the last screen the
    #: sidecar accepted for the session in its launch was a dialog of the same shape.
    screen: AgentViewScreen | None = None
    #: Whether the tab had no screen to read at the poll (no mirror, a dropped mirror or a host that is gone), so a
    #: null ``screen`` says nothing of the dialog. False for a read that found no dialog, and left out with ``screen``
    #: when the read timed out or threw.
    screen_lost: bool = False


class AgentViewPoll(BaseModel):
    """The body desktop main posts to ``AGENT_VIEW_PATH``. A session absent
    from ``sessions`` was not observed, and the sidecar changes nothing for it.
    Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: When desktop main started this poll.
    polled_at: AwareDatetime
    sessions: list[AgentViewSession] = Field(max_length=AGENT_VIEW_SESSIONS_MAX)

    @model_validator(mode="after")
    def _each_session_once(self) -> Self:
        if len({session.session_id for session in self.sessions}) != len(self.sessions):
            raise ValueError("a poll names each session once")
        return self


class AgentViewTurn(BaseModel):
    """A matched, listed session's current turn, which desktop main's Stop
    binds its key to. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True)

    session_id: str
    turn_index: int | None
    #: Claude Code's own session id for the current conversation.
    harness_session_id: str | None


class AgentViewAnswer(BaseModel):
    """The route's answer: one entry per body session that matched a live
    hosted Claude Code tab and had a row. Mirrored in cowork's
    src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True)

    sessions: list[AgentViewTurn]


#: The go check: is this ask's go recorded and unused? A yes marks it used.
#: Mirrored in cowork's src/shared/factory-contract.ts.
GO_CHECK_PATH = "/api/v1/factory/launches/go"

#: A step after the go check's yes failed: end the launch and reopen the ask.
#: ``{session_id}`` is Cowork's session id from the go check.
#: Mirrored in cowork's src/shared/factory-contract.ts.
LAUNCH_FAILED_PATH = "/api/v1/factory/launches/{session_id}/failed"

#: The tab-to-session row: PUT after the spawn.
#: Mirrored in cowork's src/shared/factory-contract.ts.
HOSTED_TAB_PATH = "/api/v1/factory/hosted-tabs/{session_id}"

#: The process exited: clear the pid, and close the row unless Cowork quits.
#: Mirrored in cowork's src/shared/factory-contract.ts.
HOSTED_TAB_EXIT_PATH = "/api/v1/factory/hosted-tabs/{session_id}/exit"
HOSTED_TAB_VISIBILITY_PATH = "/api/v1/factory/hosted-tabs/{session_id}/visibility"
REPAIR_MCP_SHIM_PATH = "/api/v1/factory/launches/repair-mcp-shim"

#: Desktop main's checks before a hosted Claude Code launch: GET answers
#: ``SideloadAnswer`` for the signed-in user, and for the Project its optional
#: ``project_id`` query parameter names. Mirrored in cowork's
#: src/shared/factory-contract.ts.
SIDELOAD_PATH = "/api/v1/factory/sideload"

#: The variable that names a hosted session's folder in its tab's
#: environment. Claude Code passes its environment to the stdio MCP servers
#: it starts, so the shared local-scope ``cowork`` entry runs ``cowork-mcp``
#: with no argument and the bridge reads the folder here. ``mcp_bridge`` keeps
#: its own literal, and a test pins it to this one. Mirrored in cowork's
#: src/main/factory/worktree-sideload.ts (``COWORK_SESSION_FOLDER_ENV``).
SESSION_FOLDER_ENV = "COWORK_SESSION_FOLDER"

#: End an agent for good, after the user's yes on End agent's confirm.
#: Mirrored in cowork's src/shared/factory-contract.ts.
SESSION_END_PATH = "/api/v1/factory/sessions/{session_id}/end"

#: The session folder's token file, and the key cowork-mcp's bridge reads its
#: token from. Desktop main writes the file for a hosted session, and
#: ``engine_mcp`` for an engine session. ``mcp_bridge`` keeps its own
#: literals, since it runs on the standard library alone, and a test pins
#: them to these. Mirrored in cowork's src/shared/factory-contract.ts.
SESSION_TOKENS_FILE = "tokens.json"
MCP_TOKEN_KEY = "mcp"

#: The MCP server name a session's config gives Cowork's tools, so Claude Code
#: names them ``mcp__cowork__<tool>``. Mirrored in cowork's
#: src/shared/factory-contract.ts.
COWORK_MCP_SERVER = "cowork"
#: What a hook's tool name starts with for one of Cowork's own tools.
COWORK_TOOL_PREFIX = f"mcp__{COWORK_MCP_SERVER}__"

#: The Cowork MCP tool that pushes a work item's branch and opens its draft PR.
#: ``mcp_bridge`` keeps its own literal, since it runs on the standard library
#: alone, and a test pins it to this one.
DRAFT_PR_TOOL = "pr_create_draft"
#: The Cowork MCP tool a running agent calls to add one of the Project's repositories to its work item, on the
#: person's Allow once (``cowork.factory.repository_asks``). ``mcp_bridge`` keeps its own literal, as it does for
#: ``DRAFT_PR_TOOL``.
REPOSITORY_ADD_TOOL = "repository_add"
LINEAR_CREATE_TOOL = "linear_issue_create"
LINEAR_UPDATE_TOOL = "linear_issue_update"
LINEAR_WRITE_TOOLS = (LINEAR_CREATE_TOOL, LINEAR_UPDATE_TOOL)

#: Cowork's MCP tools that write outside Cowork, to GitHub or Linear. Each opens
#: its own Reaches other people ask. A hosted session's settings also ask before
#: each one and allow every other Cowork tool, and an engine session's Codex
#: config approves every Cowork tool, so a test fails when a tool in
#: ``mcp_tools.TOOLS`` can write outside Cowork, or destroy, and is missing
#: here. An Anton agent gets each tool its scope allows through
#: ``cowork.factory.anton_bridge``, with no ask of its own and no MCP request,
#: so, as for an engine session, the tool's own ask is the only control.
#: ``pr_create_draft`` is left off Anton (``mcp_tools.PR_CREATE_DRAFT``), since
#: its ask holds the call's MCP request.
#: Mirrored in cowork's src/shared/factory-contract.ts.
COWORK_WRITE_TOOLS = (DRAFT_PR_TOOL, *LINEAR_WRITE_TOOLS)

#: The commands each Factory launch asks before, whatever the user's own allow rules say, each as its fixed words:
#: ``git push``, every command of gh's groups in ``GH_ASK_GROUPS`` and gh's writes in ``GH_WRITE_COMMANDS``. A global
#: option may come before each word. ``gh stack alias`` is among the writes since it installs a ``gs`` command that
#: forwards to ``gh stack``, which no rule sees. Mirrored in cowork's src/main/factory/ask-rules.ts, whose test checks
#: the gh lists against gh's own reference and, with a paired sidecar, against these.
GIT_PUSH_COMMAND = ("git", "push")
GH_ASK_GROUPS = (
    "api", "repo", "release", "label", "secret", "variable", "gist", "project", "codespace", "cs", "ssh-key", "gpg-key",
    "cache", "extension", "extensions", "ext", "discussion", "agent-task", "agent-tasks", "agent", "agents", "skill",
    "skills", "alias", "copilot", "auth",
)
GH_WRITE_COMMANDS = (
    ("pr", "close"), ("pr", "comment"), ("pr", "create"), ("pr", "new"), ("pr", "edit"), ("pr", "lock"),
    ("pr", "merge"), ("pr", "ready"), ("pr", "reopen"), ("pr", "revert"), ("pr", "review"), ("pr", "unlock"),
    ("pr", "update-branch"),
    ("issue", "close"), ("issue", "comment"), ("issue", "create"), ("issue", "new"), ("issue", "delete"),
    ("issue", "develop"), ("issue", "edit"), ("issue", "lock"), ("issue", "pin"), ("issue", "reopen"),
    ("issue", "transfer"), ("issue", "unlock"), ("issue", "unpin"),
    ("issue", "artifact", "create"), ("issue", "artifact", "new"), ("issue", "artifact", "delete"),
    ("issue", "artifact", "edit"),
    ("workflow", "disable"), ("workflow", "enable"), ("workflow", "run"),
    ("run", "cancel"), ("run", "delete"), ("run", "rerun"),
    ("event", "subscription", "create"), ("event", "subscription", "delete"),
    ("stack", "submit"), ("stack", "push"), ("stack", "sync"), ("stack", "merge"), ("stack", "link"),
    ("stack", "unstack"), ("stack", "delete"), ("stack", "alias"),
)
ASKED_COMMANDS = (
    GIT_PUSH_COMMAND, *(("gh", group) for group in GH_ASK_GROUPS), *(("gh", *words) for words in GH_WRITE_COMMANDS),
)

#: Where a hosted session's OTLP exporter sends, which adds ``/v1/logs`` and
#: ``/v1/metrics``. Mirrored in cowork's src/shared/factory-contract.ts.
OTLP_PATH = "/api/v1/factory/otlp"

#: The ``detail`` of the go check's refusals. 403 ``app_secret_required``
#: comes from the app-secret check and is not repeated here.
#: Mirrored in cowork's src/shared/factory-contract.ts.
GoRefusal = Literal[
    # 404: no such ask, or no go recorded on it.
    "go_not_found",
    # 409: the go already started a launch.
    "go_used",
    # 409: Auto recorded the go with no click on a pick on the user's own sign-in, Claude's or Codex's, or on
    # Anton while the person's settings run Anton on their own provider key.
    "go_auto_own_login",
    # 409: hosted Claude skips asks, or Auto could not read the project's hosted Claude settings; or, for an Anton
    # writer, Anton's write approval is off or can't be read.
    "go_auto_skips_asks",
    # 409: the go's pick is a harness or launch mode this build can't launch.
    "go_unsupported",
    "go_invalid_origin",
    "go_work_item_closed",
    "go_cancelled",
    "mcp_shim_unavailable",
    "go_changed",
    "anton_too_old",
    "anton_git_source_unwritable",
    "anton_port_name_not_supported",
    "anton_worktree_not_ready",
    "anton_start_failed",
    "engine_worktree_not_ready",
    "engine_start_failed",
    # 409: another agent is working in one of the Codex engine's in-place
    # folders, such as a Project's listed folder. A go after it ends starts.
    "folder_busy",
    # 404: the coordinator's Cowork project is gone.
    "project_not_found",
    # 409: the user's coordinator for the project is open. Two coordinator
    # starts recorded before the first one launched reach it at the second go.
    "coordinator_running",
    # 409: one of the Project's extra folders is missing, can't be read, or
    # now fails a check its Save runs. ``ERROR_FOLDER_HEADER`` names it.
    "extra_folder_unavailable",
    "mindshub_cost_records_pending",
    # 409: a skill above the built-in that holds one of the agent's names
    # can't go in the bundle: it is over the 8 MB limit per skill or can't be read.
    # ``ERROR_SKILL_HEADER``, ``ERROR_SKILL_LAYER_HEADER`` and, for a team
    # skill, ``ERROR_SKILL_SOURCE_HEADER`` name it.
    "skill_unavailable",
    "skill_warnings_changed",
    "skill_missing",
    "skill_cycle",
    "skill_files_unsupported",
    "skill_paging_required",
    # 409: the catalog of team Git skill sources that Code's Skills Library
    # keeps can't be read, so the team layer of a Project that switches one on
    # can't be resolved.
    "team_sources_unreadable",
]

#: The ``detail`` of a Start's 422 refusals for the Library page it names as
#: ``update_page_id`` (``cowork.factory.library_update.check_update_page``).
#: Neither refusal makes anything.
#: Mirrored in cowork's src/shared/factory-contract.ts.
StartRefusal = Literal[
    # A missing page, another owner's or Project's page, a page outside the
    # nine analysis kinds, or an archived page.
    "update_page_not_found",
    # The Start's text no longer holds the page's ``library:`` address.
    "update_page_not_in_text",
]

class RepositoryWithoutRemoteDetail(BaseModel):
    """The 422 ``detail`` of a work-item create or edit that selects a repository with no remote, which a branch
    and PR need (``cowork.factory.work_item_repositories.RepositoryWithoutRemote``). The Start box never selects a
    repository, so it never gets this refusal."""

    code: Literal["repository_without_remote"] = "repository_without_remote"
    message: str
    repository: str


#: Where the window reads and saves a Project's extra folders: the folders
#: outside the Project that its agents may read and write.
#: Mirrored in cowork's src/shared/factory-contract.ts.
FACTORY_PROJECT_EXTRA_FOLDERS_PATH = "/api/v1/factory/projects/{project_id}/extra-folders"

#: The most extra folders one Project lists.
#: Mirrored in cowork's src/shared/factory-contract.ts.
EXTRA_FOLDERS_MAX = 16

#: The most extra folders one launch gets: the Project's saved ones, and its own Library folder while its Shared
#: context is on (``project_extra_folders.launch_extra_folders``).
#: Mirrored in cowork's src/shared/factory-contract.ts.
LAUNCH_EXTRA_FOLDERS_MAX = EXTRA_FOLDERS_MAX + 1

#: The longest path an extra folder may have, in characters.
#: Mirrored in cowork's src/shared/factory-contract.ts.
EXTRA_FOLDER_MAX_CHARS = 1024

#: The response header that names the folder a refusal is about,
#: percent-encoded because a header carries only Latin-1. Code's routes
#: (``cowork.api.v1.endpoints.coding``) name it by its literal value.
#: Mirrored in cowork's src/shared/factory-contract.ts.
ERROR_FOLDER_HEADER = "X-MindsHub-Error-Folder"

#: The response headers that name the skill a go check's or a relaunch's 409
#: ``skill_unavailable`` refuses: the agent's skill name, its layer
#: (``managed``, ``yours`` or ``team``) and, for a team skill only, its team
#: source's display name. Each value is percent-encoded as
#: ``ERROR_FOLDER_HEADER``'s is, so a source name outside Latin-1 survives.
#: Mirrored in cowork's src/shared/factory-contract.ts.
ERROR_SKILL_HEADER = "X-MindsHub-Error-Skill"
ERROR_SKILL_CHAIN_HEADER = "X-MindsHub-Error-Skill-Chain"
ERROR_SKILL_LAYER_HEADER = "X-MindsHub-Error-Skill-Layer"
ERROR_SKILL_SOURCE_HEADER = "X-MindsHub-Error-Skill-Source"

#: The code the go check, the relaunch and a launch's failure give when one of
#: the Project's extra folders is missing, can't be read, or now fails a check
#: its Save runs. Mirrored in cowork's src/shared/factory-contract.ts.
EXTRA_FOLDER_UNAVAILABLE = "extra_folder_unavailable"


class ExtraFolderRefusalCode(StrEnum):
    """Why Save refused an extra folder, in the order Save checks each folder.
    Mirrored in cowork's src/shared/factory-contract.ts."""

    #: Empty, relative, holding NUL, or longer than ``EXTRA_FOLDER_MAX_CHARS``.
    folder_not_absolute = "folder_not_absolute"
    #: The path doesn't exist or can't be read.
    folder_missing = "folder_missing"
    not_a_folder = "not_a_folder"
    #: Cowork's private storage, or a folder inside it, other than the Library folder and the folders inside it.
    inside_private_storage = "inside_private_storage"
    #: A folder that holds any of Cowork's private storage, such as the home folder.
    contains_private_storage = "contains_private_storage"
    #: The user's agent settings or keys, a folder inside them, or one that holds them.
    user_config_folder = "user_config_folder"
    #: A Project's repository checkout or plain folder, or the Factory worktrees
    #: folder, a folder inside one, or one that holds one.
    overlaps_project_folder = "overlaps_project_folder"
    #: Another Project's own Library folder, in this store or another store of
    #: this build, a folder inside one, or one that holds one: a listing adds
    #: each Markdown file this Project's agents write there as that Project's
    #: page. The Project's own Library folder is accepted, as the person's grant
    #: of write access to its own pages.
    overlaps_library_folder = "overlaps_library_folder"
    #: The folder's resolved path holds ``*``, ``?``, ``[``, ``]`` or ``"``, which a Codex · MindsHub engine
    #: can't be given.
    unsupported_characters = "unsupported_characters"


class ExtraFolderRefusalDetail(BaseModel):
    """The 422 ``detail`` of a Save that refused a folder. Save changed nothing.
    Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: ExtraFolderRefusalCode
    #: The folder as the user sent it.
    folder: str


class ExtraFolders(BaseModel):
    """A Project's extra folders: the resolved paths Save stored, in the user's
    order. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    project_id: str
    folders: list[str]


class ExtraFoldersWrite(BaseModel):
    """Save's body, which replaces the Project's whole list.
    Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    folders: list[str] = Field(max_length=EXTRA_FOLDERS_MAX)

# A Project's answers, per repository and per extra folder, to whether Claude Code agents may work there. A yes makes
# desktop main record Claude Code's own lasting trust for that folder before a Claude Code agent starts, and a no keeps
# the folder off a Claude Code agent's --add-dir list. Codex launches ignore them
# (``cowork.factory.claude_trust``). Mirrored in cowork's src/shared/factory-contract.ts, whose test checks these
# names and values.

#: Where the window reads and saves a Project's answers.
FACTORY_PROJECT_CLAUDE_TRUST_PATH = "/api/v1/factory/projects/{project_id}/claude-trust"

#: The longest target: the Project's own Library folder's path, which its Save bounds at 4096 characters
#: (``library_folder.ProjectLibraryFolderSave.folder``). An extra folder's path is at most
#: ``EXTRA_FOLDER_MAX_CHARS``, and a resource id is shorter still.
CLAUDE_TRUST_TARGET_MAX_CHARS = 4096

#: The most answers one Project holds: each repository, each extra folder, and the Project's own Library folder.
CLAUDE_TRUST_ANSWERS_MAX = MAX_PROJECT_RESOURCES + LAUNCH_EXTRA_FOLDERS_MAX

#: The 422 ``detail.code`` of a save that names a target the Project doesn't hold. The save stored nothing.
CLAUDE_TRUST_TARGET_UNKNOWN = "claude_trust_target_unknown"

#: The 404 ``detail`` of a read whose ``session_id`` names no agent of the Project with a tab on its newest launch.
CLAUDE_TRUST_SESSION_UNKNOWN = "claude_trust_session_unknown"


class ClaudeTrustTargetKind(StrEnum):
    """What a Claude Code trust answer names. Mirrored in cowork's src/shared/factory-contract.ts."""

    #: One of the Project's repositories, named by its resource id.
    repository = "repository"
    #: One of the Project's extra folders, or its own Library folder, named by its resolved path as stored.
    extra_folder = "extra_folder"


class ClaudeTrustAnswer(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: ClaudeTrustTargetKind
    target: str = Field(min_length=1, max_length=CLAUDE_TRUST_TARGET_MAX_CHARS)
    trusted: bool


class ClaudeTrustTarget(BaseModel):
    """One folder a Claude Code agent of the Project gets, which the window asks about: a repository or local folder
    resource with a folder on this computer, an extra folder, or the Project's own Library folder while its Shared
    context is on (``project_extra_folders._reads``)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: ClaudeTrustTargetKind
    #: What an answer names: the resource's id, or the folder's path as stored.
    target: str
    #: The resource's name, or the folder's last part.
    name: str
    #: The folder desktop main reads Claude Code's trust for: the checkout, the local folder or the extra folder.
    folder: str
    #: The Project's own Library folder.
    library: bool = False
    #: The target is the working folder, Claude Code's cwd, of the agent that a read with ``session_id`` names. Only
    #: that read sets it. Left out when false.
    working: bool = Field(default=False, exclude_if=lambda value: not value)


class ClaudeTrustAnswers(BaseModel):
    """The folders a Claude Code agent of the Project may get, in the Project's order, and the Project's answers for
    the folders it holds, ordered by when each answer last changed, then by target. A target with no answer is absent
    from ``answers``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    project_id: str
    targets: list[ClaudeTrustTarget] = Field(max_length=CLAUDE_TRUST_ANSWERS_MAX)
    answers: list[ClaudeTrustAnswer]


class ClaudeTrustWrite(BaseModel):
    """Save's body. Each answer replaces the target's earlier one, and targets the body leaves out keep theirs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    answers: list[ClaudeTrustAnswer] = Field(min_length=1, max_length=CLAUDE_TRUST_ANSWERS_MAX)


class ClaudeTrustRefusalDetail(BaseModel):
    """The 422 ``detail`` of a save that named a target the Project doesn't hold."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str = CLAUDE_TRUST_TARGET_UNKNOWN
    kind: ClaudeTrustTargetKind
    target: str


class ClaudeTrust(BaseModel):
    """The answers a Claude Code launch acts on, carried in the go check's and the relaunch's answers. A target with
    no answer is in none of the lists, and the agent gets its folder as before."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    trusted_resources: list[str] = Field(default_factory=list, max_length=MAX_PROJECT_RESOURCES)
    declined_resources: list[str] = Field(default_factory=list, max_length=MAX_PROJECT_RESOURCES)
    trusted_folders: list[str] = Field(default_factory=list, max_length=CLAUDE_TRUST_ANSWERS_MAX)
    declined_folders: list[str] = Field(default_factory=list, max_length=CLAUDE_TRUST_ANSWERS_MAX)
    #: The folder on this computer of each repository in ``declined_resources``, its checkout as the Project stores
    #: it. Desktop main records no trust for a trusted folder that is a linked worktree of one of them, since Claude
    #: Code keys a linked worktree's trust on its main checkout. A relaunch leaves out a declined repository's
    #: worktree, so the launch holds no other folder of it. Left out when empty.
    declined_checkouts: list[str] = Field(
        default_factory=list, max_length=MAX_PROJECT_RESOURCES, exclude_if=lambda value: not value,
    )


#: The most folders one Claude Code launch's spawn names as waiting to trust (``HostedTabSpawned.trust_folders``),
#: one per repository, extra folder and Library folder of the Project. A launch that waits on more, as on the
#: Project's own folder, names the first this many. Mirrored in cowork's src/shared/factory-contract.ts.
CLAUDE_TRUST_WAIT_FOLDERS_MAX = CLAUDE_TRUST_ANSWERS_MAX

#: The longest folder Claude Code asks to trust: the bound a Project's own folder paths take
#: (``cowork.coding.project_models.ProjectFolder.path``). Mirrored in cowork's src/shared/factory-contract.ts.
CLAUDE_TRUST_WAIT_FOLDER_MAX_CHARS = 32_768


class ClaudeTrustWaitFolder(BaseModel):
    """One folder a Claude Code process asks to trust when it starts, as desktop main reads it at the spawn, after
    Cowork wrote Claude Code's lasting trust for the folders the person trusted. Mirrored in cowork's
    src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: ClaudeTrustTargetKind
    #: What an answer names (``ClaudeTrustTarget.target``): the resource's id, or the extra folder's path as stored.
    target: str = Field(min_length=1, max_length=CLAUDE_TRUST_TARGET_MAX_CHARS)
    #: The resource's name, or the folder's last part (``ClaudeTrustTarget.name``). A resource's name is at most 120
    #: characters, and a folder's last part is never longer than its target.
    name: str = Field(min_length=1, max_length=CLAUDE_TRUST_TARGET_MAX_CHARS)
    #: The folder Claude Code asks about: the agent's worktree, the Project's own folder, or the extra folder.
    folder: str = Field(min_length=1, max_length=CLAUDE_TRUST_WAIT_FOLDER_MAX_CHARS)
    #: The Project's own Library folder.
    library: bool = False
    #: The launch's working folder, Claude Code's cwd.
    working: bool
    #: The Project's trust question can answer it. False for a folder inside a repository, which gets no lasting
    #: trust, and for a folder the Project declined, so only the agent's terminal answers it. The row's and the
    #: event's copy read the question as it stood when the wait was stored (``claude_trust.named_wait_folders``), so
    #: there it is also False for a folder whose target the Project no longer holds.
    answerable: bool
    #: Only for a folder inside a repository's checkout, which gets no lasting trust: that checkout's folder, git's
    #: top level, as desktop main sends it on the spawn receipt. It stays that path on the row's and the event's copy
    #: (``events.SessionTrustPendingData.trust_folder``). Left out when None.
    inside: str | None = Field(
        default=None, min_length=1, max_length=CLAUDE_TRUST_WAIT_FOLDER_MAX_CHARS,
        exclude_if=lambda value: value is None,
    )
    #: Only with ``inside``, on the row's and the event's copy: the name the window shows for that checkout
    #: (``claude_trust.named_wait_folders``), which is the Project's repository whose folder is that checkout, or the
    #: checkout's last part. Left out when None.
    inside_name: str | None = Field(
        default=None, min_length=1, max_length=CLAUDE_TRUST_WAIT_FOLDER_MAX_CHARS,
        exclude_if=lambda value: value is None,
    )


#: Why a launch ended after the go check's yes.
#: Mirrored in cowork's src/shared/factory-contract.ts.
LaunchFailedReason = Literal[
    # The go check timed out or its answer couldn't be read, so desktop main
    # can't tell whether the yes was written; a launch it wrote is ended.
    "go_check_unanswered",
    "start_line_refused",
    "model_refused",
    "effort_refused",
    "permission_mode_refused",
    "agent_writes_code",
    # A Build or Debug go whose branch step didn't run for that work item and agent.
    "branch_missing",
    "worktree_failed",
    "worktrees_folder_project_unavailable",
    "worktrees_folder_default_unavailable",
    # A Project's port name would replace a variable the agent needs.
    "port_name_reserved",
    "tokens_failed",
    "config_unreadable",
    "files_failed",
    "spawn_failed",
    # Under the user's ``disableSideloadFlags``, the prepared folders leave
    # the agent without Cowork's tools, and the user never confirmed the
    # warning that says so.
    "sideload_unconfirmed",
    # One of the Project's extra folders was missing, couldn't be read, or
    # resolved somewhere else just before the spawn.
    "extra_folder_unavailable",
]

#: Claude Code's ``--permission-mode`` values a go can pick for one agent.
#: Mirrored in cowork's src/shared/factory-contract.ts.
PermissionModeFlag = Literal["default", "acceptEdits", "plan", "auto", "dontAsk", "bypassPermissions"]

#: A model id a go may pass as ``--model``: a letter, then letters, digits,
#: ``.``, ``-``, ``_``, ``:``, ``[`` and ``]``. The sidecar refuses another
#: one when it records the go, and desktop main checks it again before the
#: spawn. Mirrored in cowork's src/shared/factory-contract.ts.
MODEL_ID_PATTERN = r"^[A-Za-z][A-Za-z0-9._:\[\]-]{0,255}$"
ModelId = Annotated[str, StringConstraints(pattern=MODEL_ID_PATTERN)]

#: Cowork's session id: desktop main mints a lowercase UUID4 before the go
#: check, and it names the session's folder, tokens and HostedTab row.
#: Mirrored in cowork's src/shared/factory-contract.ts.
SESSION_ID_PATTERN = r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
SessionIdText = Annotated[str, StringConstraints(pattern=SESSION_ID_PATTERN)]


def session_key(value: str | None) -> str | None:
    """Rebuild a Factory session key from its UUID before using it for cleanup."""
    if value is None:
        return None
    try:
        identity = UUID(os.path.basename(value))
    except ValueError:
        return None
    key = str(identity)
    return key if identity.version == 4 and key == value else None


#: A Codex conversation id, which ``codex resume <id>`` takes: a lowercase
#: UUID of any version, so it never reads as a flag. Mirrored in cowork's
#: src/shared/factory-contract.ts.
CODEX_CONVERSATION_ID_PATTERN = r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
CodexConversationIdText = Annotated[str, StringConstraints(pattern=CODEX_CONVERSATION_ID_PATTERN)]

#: The longest Codex home a spawn record names, in characters: Linux's
#: PATH_MAX, which is longer than macOS's. Mirrored in cowork's
#: src/shared/factory-contract.ts.
CODEX_HOME_MAX_CHARS = 4096


def _absolute_path(value: str) -> str:
    """Refuse a path that isn't absolute on the platform the sidecar runs on, or that holds a NUL.

    On Windows a path is absolute only with a drive and a root (``C:\\codex``) or as a UNC share
    (``\\\\server\\share\\codex``). A rooted path with no drive (``\\codex``) or a drive-relative one
    (``C:codex``) resolves against each process's current drive, so it is refused, though Node's
    ``path.isAbsolute`` takes the first. A spawn that names one gets 422 and its tab never registers, so desktop
    main's ``spawnCodex`` (cowork's src/main/factory/launcher.ts) leaves such a home out."""
    if "\0" in value or not PurePath(value).is_absolute():
        raise ValueError("must be an absolute path")
    return value


HostedConfigPath = Annotated[
    str, StringConstraints(min_length=1, max_length=CODEX_HOME_MAX_CHARS), AfterValidator(_absolute_path),
]

CodexHomeText = HostedConfigPath


#: The longest ask id the go check takes. Desktop main refuses a longer one
#: before it asks. Mirrored in cowork's src/shared/factory-contract.ts.
ASK_ID_MAX_CHARS = 256

#: How long a go check may run and still write its yes. A go check past it
#: writes nothing and answers 503 ``go_check_late``. It stays below
#: GO_CHECK_TIMEOUT_SECONDS, so a yes never commits after desktop main stops
#: waiting and reports the launch failed. A relaunch keeps the same budget
#: and answers 503 ``relaunch_late``. Mirrored in cowork's
#: src/shared/factory-contract.ts.
GO_CHECK_BUDGET_SECONDS = 10

#: How long desktop main waits for the go check's answer. Mirrored in cowork's
#: src/shared/factory-contract.ts.
GO_CHECK_TIMEOUT_SECONDS = 15

#: The oldest Claude Code release whose permission asks the Inbox answers. It is
#: the first release whose desktop command hook passed the live first-answer
#: checks: a hook allow or deny that arrives after the terminal's answer, while
#: the tool runs or after the turn ends, changes nothing. Raise it when a release
#: changes the hook's behavior, after the checks run on it. Desktop main warns at
#: launch below it. Mirrored in cowork's src/shared/factory-contract.ts.
CLAUDE_CODE_INBOX_ANSWERS_VERSION = "2.1.337"

_RELEASE = re.compile(r"([0-9]+)\.([0-9]+)\.([0-9]+)")


def parse_release(version: str | None) -> tuple[int, int, int] | None:
    """A bare release's numbers, such as ``(2, 1, 337)`` for "2.1.337", or None for any other reading."""
    parts = _RELEASE.fullmatch(version or "")
    return None if parts is None else (int(parts[1]), int(parts[2]), int(parts[3]))

#: The oldest Codex release whose permission asks the Inbox answers. On it, a
#: ``permission_request`` reply's allow or deny decides the ask, an empty reply
#: leaves Codex's own prompt, and a reply after the tab's answer changes
#: nothing. Below it, a Codex tab's permission ask is answered in the tab only.
#: A prerelease of it, such as 0.173.0-alpha.1, is below it. Desktop main warns
#: at launch below it. Mirrored in cowork's src/shared/factory-cli.ts
#: (``MIN_RECORDED_CODEX_VERSION``).
CODEX_TAB_INBOX_ANSWERS_VERSION = "0.173.0"

#: How long a Codex tab's ``permission_request`` call waits for the Inbox's
#: answer before it returns no decision and Codex shows its own prompt. It
#: stays below Codex's MCP tool timeout (``tool_timeout_sec``, 300 by default),
#: so the tab never shows a failed hook.
CODEX_PERMISSION_HOLD_SECONDS = 30


#: Whether the launch writes Cowork's telemetry block into the session's
#: settings.json (``cowork``) or leaves it out because the user already
#: exports telemetry (``user_exporter``). Mirrored in cowork's
#: src/shared/factory-contract.ts.
TelemetryChoice = Literal["cowork", "user_exporter"]

#: ``claude --version`` or ``codex --version`` as desktop main parsed it,
#: such as ``2.1.336`` or ``0.174.0``.
HarnessVersionText = Annotated[str, StringConstraints(min_length=1, max_length=64)]


class GoCheckRequest(BaseModel):
    """The go check's body. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ask_id: str = Field(min_length=1, max_length=ASK_ID_MAX_CHARS)
    session_id: SessionIdText
    #: Desktop main reads it before the check, so ``session.launching`` records it.
    telemetry: TelemetryChoice
    #: The version desktop main read before the check, for the session record;
    #: None when it couldn't read one, which doesn't stop the launch.
    harness_version: HarnessVersionText | None
    skill_warning_revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    skill_paging: bool = Field(default=False, strict=True)
    #: The exact proposal opening approved by this caller, when supplied.
    expected_opened_seq: int | None = Field(default=None, strict=True, gt=0)
    harness: StartHarness = "claude_code"
    #: The user chose Start anyway after the prepared workspace reported a setup failure.
    allow_failed_setup: bool = Field(default=False, strict=True)
    #: Known effort exported in the Claude process environment, supplied by desktop main.
    shell_effort_override: ClaudeStartEffort | None = None
    #: Codex tab only: desktop main opens this launch as Codex's trust step,
    #: with Cowork's hook definitions and no start line. The user's Start
    #: again then relaunches it with ``start_again``.
    trust_step: bool = Field(default=False, strict=True)
    #: Desktop main found Claude Code's first-run setup unfinished in the
    #: MindsHub config folder this launch uses, so the process opens on its
    #: setup screens before the folder-trust prompt (``waiting_on_setup``).
    first_run_setup: bool = Field(default=False, strict=True)


#: A skill folder's name in the session's ``plugin/skills``. Mirrored in
#: cowork's src/shared/factory-contract.ts.
PLUGIN_SKILL_NAME_PATTERN = r"^[a-z0-9][a-z0-9-]{0,63}$"
PluginSkillName = Annotated[str, StringConstraints(pattern=PLUGIN_SKILL_NAME_PATTERN)]

#: The most skills one go check answer carries. Desktop main refuses an answer
#: with more, so every launch would fail. Mirrored in cowork's
#: src/shared/factory-contract.ts.
PLUGIN_SKILLS_MAX = 32

#: The most files one plugin skill carries beside its ``SKILL.md``. Desktop
#: main refuses an answer with more. Mirrored in cowork's
#: src/shared/factory-contract.ts.
PLUGIN_SKILL_FILES_MAX = 256

#: The longest path of one plugin skill file, in code points, as ``len()``
#: counts them. Mirrored in cowork's src/shared/factory-contract.ts.
PLUGIN_SKILL_FILE_PATH_MAX = 512


def plugin_skill_file_path_key(*, path: str) -> str:
    """The key under which two plugin skill file paths of one skill count as
    one file, so no writer meets a second path that a case-insensitive disk
    takes for the first: lower case, then upper, then lower. The fold is at
    least as wide as APFS's case folding (``ß`` and ``ẞ`` to ``ss``, the long
    ``s`` to ``s``, the Kelvin sign to ``k``), plus the dotless ``ı`` to
    ``i``, which ``str.casefold`` leaves, and applies no Unicode
    normalization. ``PluginSkillFile`` refuses a path that holds a code point
    this server's Unicode tables leave unassigned, so desktop main's newer
    tables fold every path the server sends as these do. Mirrored by cowork's
    ``pluginSkillFilePathKey`` in src/shared/factory-contract.ts."""
    return path.lower().upper().lower()


class PluginSkillFile(BaseModel):
    """One file of a plugin skill's folder other than its ``SKILL.md``:
    desktop main writes ``text`` to ``plugin/skills/<name>/<path>``. Mirrored
    in cowork's src/shared/factory-contract.ts, whose desktop main refuses the
    same paths again before it writes."""

    model_config = ConfigDict(frozen=True)

    #: A relative POSIX path inside the skill's folder.
    path: str = Field(min_length=1, max_length=PLUGIN_SKILL_FILE_PATH_MAX)
    text: str
    #: Whether the snapshot's file has an executable bit (``st_mode & 0o111``), so a script the skill runs by its
    #: path runs on Claude Code as it does on Codex, whose snapshot keeps the mode. Desktop main writes such a file
    #: at 0o700 in the plugin and at 0o755 in the worktree copy, and reads it as false when an older server leaves it
    #: out.
    executable: bool = Field(default=False, strict=True)

    @field_validator("path")
    @classmethod
    def _relative_path_inside_the_folder(cls, path: str) -> str:
        if path.startswith("/") or "\\" in path or "\0" in path:
            raise ValueError("a plugin skill file's path is relative, with forward slashes and no NUL")
        if any(segment in ("", ".", "..") for segment in path.split("/")):
            raise ValueError("a plugin skill file's path has no empty, '.' or '..' segment")
        # A newer Unicode may give such a code point a case pair, which desktop main's fold would then join with
        # another path's (``plugin_skill_file_path_key``).
        if any(unicodedata.category(character) == "Cn" for character in path):
            raise ValueError("a plugin skill file's path holds a code point this server's Unicode leaves unassigned")
        if plugin_skill_file_path_key(path=path) == "skill.md":
            raise ValueError("a plugin skill's SKILL.md travels as its markdown")
        return path


class PluginSkill(BaseModel):
    """One skill the sidecar packages for every hosted session's ``plugin/``:
    desktop main writes ``markdown`` to ``plugin/skills/<name>/SKILL.md`` and
    each of ``files`` beside it."""

    model_config = ConfigDict(frozen=True)

    name: PluginSkillName
    markdown: str
    files: list[PluginSkillFile] = Field(default_factory=list, max_length=PLUGIN_SKILL_FILES_MAX)

    @model_validator(mode="after")
    def _one_file_per_path(self) -> Self:
        paths = [plugin_skill_file_path_key(path=file.path) for file in self.files]
        if len(set(paths)) != len(paths):
            raise ValueError("two plugin skill files share a path, ignoring case")
        return self


class SubSessionLaunch(BaseModel):
    """What desktop main needs to launch a sub-session (``cowork.factory.sub_sessions``). Mirrored in cowork's
    src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    parent_session_id: str
    #: The parent's Claude Code conversation the first start copies (``--resume <id> --fork-session``). None starts a
    #: new conversation. A resume of the sub-session's own conversation copies nothing.
    fork_of: SessionIdText | None
    #: The Claude config folder that holds that conversation; None when the parent's spawn named none.
    fork_config_dir: HostedConfigPath | None = None
    #: The parent's own folders, which desktop main keeps the sub-session from editing. Empty when they share them.
    parent_folders: list[str]
    may_write: bool


class GoCheckAnswer(BaseModel):
    """The go check's yes: the pick the user clicked Start on, and what desktop
    main needs to build the launch. Mirrored in cowork's
    src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True)

    session_id: str
    #: The seq of the ``session.launching`` event this yes appended; desktop
    #: main sends it as ``X-Cowork-Launch-Seq`` when it registers the tokens.
    launch_seq: int
    #: Unique among the project's open launches; passed as ``--name``.
    name: str
    flow_agent: FlowAgent
    #: None only for the coordinator, which runs for its Cowork project and on no work item.
    work_item_id: str | None
    harness: StartHarness
    #: The approved Claude billing path. A Codex harness determines its own path.
    launch_mode: LaunchMode | None
    #: The project owning the Claude config directory, absent on older answers.
    project_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: A sub-session's own launch facts; left out for every other agent.
    sub_session: SubSessionLaunch | None = Field(default=None, exclude_if=lambda value: value is None)
    model: str | None
    effort: str | None
    ultracode: bool
    mode: WorkItemMode
    #: None keeps the user's own Claude Code setting: no flag. Always None on Codex.
    permission_mode: PermissionModeFlag | None
    #: Ask in the Inbox. A Claude Code go takes it from its work item's Mode,
    #: and every Codex go sets it (``go_records.codex_asks_first``). A Claude
    #: Code coordinator, which holds no work item, takes it from the Mode its
    #: launch reads (``launches.coordinator_go_pick``). On a Codex tab, desktop
    #: main then passes the agent's Codex recommendation flags.
    ask_first: bool = False
    #: A Claude Code Build part's go under Ask in the Inbox or auto mode
    #: (``launches.part_takes_worktree_rules``), when the user approved the
    #: split plan that started it in the Inbox
    #: (``handoffs.split_plan_approved_by_user``): a part never plans, so
    #: desktop main writes the writer's worktree edit rules into its settings
    #: at once (``cowork.factory.worktree_edit_rules``). False on every other go.
    plan_approved: bool = False
    start_line: str
    #: ``memory.md``'s text, composed by the sidecar: on Claude Code the agent's frame
    #: (``cowork.factory.launch_frame.agent_frame``), then on both hosted harnesses the user's memory and the
    #: standards the agent takes. A Codex engine session reads its frame, memory and standards into its
    #: instructions when its runtime opens (``cowork.factory.launch_memory.engine_memory_instructions``), so its
    #: answer's ``memory_md`` is empty.
    memory_md: str
    #: The memory folder Claude Code takes for the launch's project: the project's own, else the user's
    #: default, else None (``cowork.factory.standards.effective_memory_folder``). Always None on Codex, which
    #: has no such setting.
    auto_memory_directory: str | None
    #: The Project's extra folders, which desktop main passes as ``--add-dir``:
    #: checked again at the go, and none that is the agent's working folder or
    #: one of its ``extra_dirs``. They are the saved ones and the Project's own
    #: Library folder while its Shared context is on, so at most
    #: ``LAUNCH_EXTRA_FOLDERS_MAX``. Empty for a Codex engine session, whose
    #: runtime reads the list itself when it opens.
    extra_folders: list[str] = Field(default_factory=list, max_length=LAUNCH_EXTRA_FOLDERS_MAX)
    #: The Project's Claude Code trust answers (``cowork.factory.claude_trust.launch_claude_trust``), which desktop
    #: main acts on for a Claude Code tab alone. Empty for every Codex launch.
    claude_trust: ClaudeTrust = Field(default_factory=ClaudeTrust)
    #: Every Project's own Library folder saved in any store of this build, as
    #: saved, read before the go's write as Claude Code's memory folder's
    #: ``PUT`` reads them (``cowork.factory.standards.desktop_library_folders``).
    #: A store whose database can't be read is left out on purpose, with a
    #: warning (``cowork.factory.other_stores``), so the go still answers, and
    #: the list then lacks that store's folders.
    #: A Library folder's Save refuses Claude Code's and the other agents' config
    #: folders as the sidecar's own environment names them, and a tab runs with
    #: the login shell's, which can move them, so the answer carries these for
    #: desktop main, which knows the tab's environment, to compare with the
    #: tab's own config folders. Empty for a Codex engine session and an
    #: Anton agent, which the sidecar starts with its own environment.
    library_folders: list[str]
    #: The folders the agent reads and never writes, each by its real path:
    #: the project's Library ``images/``, which holds the images its work
    #: item's description links (``cowork.factory.library.agent_images_folder``),
    #: whatever Shared context says. Desktop main gives each to the tab to read.
    #: Left out when empty: for a Codex engine session and an Anton agent,
    #: whose runtime grants the folder itself, and when the folder can't be
    #: granted, which never fails the launch.
    #: Mirrored in cowork's src/shared/factory-contract.ts.
    read_folders: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: The skills the session's ``plugin/`` holds: for each of the agent's
    #: skill names, the winner of its layers, with each version it replaced
    #: beside it as ``replaced/built-in.md``, or as ``replaced/team.md`` with
    #: the team skill's other files under ``replaced/team/``
    #: (``cowork.coding.skill_layers``).
    plugin_skills: list[PluginSkill] = Field(max_length=PLUGIN_SKILLS_MAX)
    plugin_skills_next: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    #: True when the last managed settings the user received whole turn on
    #: Claude Code's ``disableSideloadFlags``, which makes it exit on
    #: ``--plugin-dir`` and ``--mcp-config``
    #: (``cowork.factory.otlp_store.sideload_locked``).
    sideload_locked: bool
    #: True when those same settings keep Claude Code from running the hooks a launch passes
    #: (``cowork.factory.otlp_store.LaunchSwitches.hooks_locked``), the send gate among them, so desktop main
    #: denies the tools that gate checks instead. Always False on Codex.
    hooks_locked: bool
    #: A Claude start with no delivered skills uses these alternatives. Each omitted field keeps
    #: its ordinary value, including the full start line when the user wrote the opening.
    start_line_without_plugin: str | None = Field(default=None, exclude_if=lambda value: value is None)
    memory_without_plugin: str | None = Field(default=None, exclude_if=lambda value: value is None)
    factory_plugin_enabled: bool | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def _only_the_coordinator_has_no_work_item(self) -> Self:
        if (self.flow_agent == "coordinator") != (self.work_item_id is None):
            raise ValueError("the coordinator launches on no work item, and every other agent on one")
        if self.plan_approved and (not (self.ask_first or self.permission_mode == "auto") or self.flow_agent != "build"
                                   or self.harness != "claude_code"):
            raise ValueError(
                "only a Claude Code Build part's go with Ask in the Inbox or auto mode carries an approved plan"
            )
        return self

    @model_validator(mode="after")
    def _only_claude_code_takes_a_memory_folder(self) -> Self:
        if self.harness != "claude_code" and self.auto_memory_directory is not None:
            raise ValueError("only Claude Code takes a memory folder")
        return self


class LaunchFailedRequest(BaseModel):
    """Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reason: LaunchFailedReason
    ask_id: str | None = Field(default=None, min_length=1, max_length=ASK_ID_MAX_CHARS)
    expected_opened_seq: int | None = Field(default=None, strict=True, gt=0)
    #: The Project's extra folder the go check named in its ``extra_folder_unavailable`` refusal, which the reopened
    #: ask keeps as its ``launch_failure_folder``. Only that reason carries one.
    folder: str | None = Field(default=None, min_length=1, max_length=EXTRA_FOLDER_MAX_CHARS)

    @model_validator(mode="after")
    def _folder_only_for_its_refusal(self) -> Self:
        if self.folder is not None and self.reason != "extra_folder_unavailable":
            raise ValueError("only an extra_folder_unavailable failure names a folder")
        return self


AskIdText = Annotated[str, StringConstraints(min_length=1, max_length=ASK_ID_MAX_CHARS)]


class SessionCloseEnd(BaseModel):
    """The close a ``SessionEndRequest`` carries out. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    work_item_id: str = Field(min_length=1, max_length=128)
    launch_seq: int = Field(strict=True, gt=0)


class SessionEndRequest(BaseModel):
    """The optional body of a POST to ``SESSION_END_PATH``, which desktop
    main's ``endSession`` sends (cowork's src/main/factory/launch-client.ts).
    Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The ids of the open asks End agent's confirm named, from the close
    #: check's ``open_asks``. The end compares them as a set with the asks it
    #: would withdraw, and writes nothing when they differ. None ends without
    #: comparing: the window sends it when its close check failed.
    ask_ids: list[AskIdText] | None = None
    #: The closed work item and the launch whose end its close owes, when
    #: desktop main ends the agent for a close rather than for End agent's
    #: confirm (``work_item_close_ends``). The end checks that the end is due,
    #: and writes nothing when it isn't.
    close: SessionCloseEnd | None = None

    @model_validator(mode="after")
    def _close_compares_no_asks(self) -> Self:
        if self.close is not None and self.ask_ids is not None:
            raise ValueError("a close's end compares no asks")
        return self


class SideloadAnswer(BaseModel):
    """The answer at ``SIDELOAD_PATH``. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: As ``GoCheckAnswer.sideload_locked``, for the signed-in user.
    sideload_locked: bool
    factory_plugin_enabled: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    #: True when the Project ``project_id`` names has no repository with a
    #: remote, so every agent started for it works in the Project's own folder
    #: and gets no worktree (``cowork.factory.worktrees.runs_in_project_folder``).
    #: False without ``project_id``.
    project_folder: bool


#: How a launch gave the agent Cowork's skills and MCP server: ``flags``
#: passes ``--plugin-dir`` and ``--mcp-config``. Under the user's
#: ``disableSideloadFlags``, ``local_entry`` copies the skills into the agent's
#: worktree and starts the MCP server from the repository's shared
#: local-scope ``cowork`` entry, and ``none`` gives the agent neither, as for
#: an agent that works in the Project's own folder. Mirrored in cowork's
#: src/shared/factory-contract.ts.
CoworkTools = Literal["flags", "local_entry", "none"]


class HostedTabSpawned(BaseModel):
    """The row's launch fields, sent once the pty host reports the pid.
    Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The conversation the process runs: Claude Code's v4 session id, which
    #: ``hosted_tabs.record_spawned`` requires on Claude Code, or the Codex
    #: conversation a restore resumed. None on a Codex tab whose first id
    #: hasn't reached Cowork.
    harness_session_id: CodexConversationIdText | None
    pid: int = Field(gt=0)
    cwd: str = Field(min_length=1)
    #: The sidecar's worktree id of the working folder; None for a Project's
    #: own folder, which no worktree route made.
    worktree: str | None
    #: The other repositories' worktree paths, each passed as ``--add-dir``.
    extra_dirs: list[str]
    resume_effort: str | None
    permission_pick: PermissionModeFlag | None
    #: The actual Claude launch can offer bypass even when its current mode is plan.
    bypass_available: bool | None = Field(default=None, strict=True)
    #: Absolute profile used by this Claude process. Omitted by older desktops.
    claude_config_dir: HostedConfigPath | None = None
    #: The tab row keeps none of it. ``none`` names the agent's missing tools
    #: on its Agents row (``hosted_tabs.record_spawned``).
    cowork_tools: CoworkTools
    #: The Codex home a Codex tab's process runs with: ``$CODEX_HOME`` as the
    #: tab's login shell sets it to an absolute path, else ``~/.codex``. None
    #: on Claude Code. The rollout reader finds a usage limit's reset time
    #: under it, since the sidecar's own environment may name another home.
    codex_home: HostedConfigPath | None = None
    #: True when the process runs Codex's trust step, as a launch that opened
    #: the trust step does, and as desktop main does in place of a restore's,
    #: Resume's or Reopen's ``codex resume``, or of a Start again's start line,
    #: while its read of the user's Codex config says Codex doesn't trust
    #: Cowork's hooks. That launch's own data says nothing of it, and the trust
    #: step carries no hook or telemetry token, so the trust watcher
    #: (``codex_trust``) reads this to count its ten seconds, and the sidecar
    #: reads it to leave the agent Stopped, with its folders, at the process's
    #: own exit, whatever its code (``hosted_tabs.record_exit``). A quit's
    #: receipt leaves the launch open for the next start's restore, as for any
    #: other process. False on Claude Code.
    trust_step: bool = Field(default=False, strict=True)
    #: The folders the Claude Code process will ask to trust, in Claude Code's order (the working folder first, then
    #: the ``--add-dir`` folders in their order), read after Cowork's own trust write. The agent's row names the
    #: first while the agent waits on trust (``claude_agent_view``). Empty on Codex, and from a desktop that predates
    #: the ``claude-trust-wait`` marker, which never sends it: this model refuses fields it doesn't know. The row
    #: keeps only the entries whose folder is the spawn's own, ``working`` only on ``cwd`` and a repository's folder
    #: in ``cwd`` or ``extra_dirs``, and logs and leaves out the rest without refusing the receipt
    #: (``hosted_tabs.record_spawned``).
    trust_folders: list[ClaudeTrustWaitFolder] = Field(default_factory=list, max_length=CLAUDE_TRUST_WAIT_FOLDERS_MAX)


class HostedTabExit(BaseModel):
    """Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: True while Cowork quits: the row stays open, so a restore resumes it.
    quitting: bool
    exit_code: int | None = None
    pid: int | None = Field(default=None, gt=0)
    #: When desktop main hung the process up for a quit, a sign-out, an account switch or a relaunch, read from the
    #: machine's clock just before the hang-up. Only with ``quitting``; None from an older desktop, whose receipt
    #: then keeps only what it withdraws itself.
    hung_up_at: AwareDatetime | None = None
    #: Whether desktop main ended the process to relaunch the agent at once, as for Start again or a plan's go, or
    #: closed a relaunch that started none and can be tried again. The sends in its queue then wait for the process
    #: that follows. Only with ``quitting``.
    relaunching: bool = False

    @model_validator(mode="after")
    def _only_when_quitting(self) -> Self:
        if (self.hung_up_at is not None or self.relaunching) and not self.quitting:
            raise ValueError("hung_up_at and relaunching come only with quitting")
        return self


class HostedTabVisibility(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    tab_open: bool


#: Where an agent is in its run, as ``session_state.reduce_session`` names it
#: on the agent's row. Mirrored in cowork's src/shared/factory-contract.ts.
SessionState = Literal[
    "starting", "waiting_on_trust", "waiting_on_setup", "waiting_on_approval", "working", "needs_you",
    "waiting_outside", "limit_reached", "idle", "stopping", "stopped", "interrupted", "failed", "done",
]

#: The hosted Claude Code agents desktop main brings back when it starts:
#: each one whose newest launch is still open, a closed tab's agent included.
#: Mirrored in cowork's src/shared/factory-contract.ts.
HOSTED_TABS_RESTORABLE_PATH = "/api/v1/factory/hosted-tabs/restorable"

#: Start a hosted agent's process again on its recorded conversation, as a
#: new launch of the same session. The request names the session's newest
#: launch in ``X-Cowork-Launch-Seq``. Mirrored in cowork's
#: src/shared/factory-contract.ts.
HOSTED_TAB_RELAUNCH_PATH = "/api/v1/factory/hosted-tabs/{session_id}/relaunch"
#: Reopen an ended hosted writer with a Proposed tray send's notes, on the user's go
#: (``tray_contracts.TrayReopenRequest``).
HOSTED_TAB_REOPEN_PATH = "/api/v1/factory/hosted-tabs/{session_id}/reopen"

#: The relaunch's 412 names the session's newest launch seq in this header,
#: so desktop main can retry, on that launch, a relaunch whose answer it
#: lost. Mirrored in cowork's src/shared/factory-contract.ts.
NEWEST_LAUNCH_SEQ_HEADER = "X-Cowork-Newest-Launch-Seq"

#: Why desktop main relaunches an agent. Mirrored in cowork's
#: src/shared/factory-contract.ts.
RelaunchIntent = Literal[
    # Desktop main's start brings back an agent whose process ended with Cowork.
    "restore",
    # The user's Resume on an agent whose process exited while Cowork ran.
    "resume",
    # The user reopens an agent whose launch ended, End agent's included.
    "reopen",
    # The user's Start again after a Codex tab's trust step, or after a Claude
    # Code process that stopped at its folder-trust prompt: the agent starts
    # with its go's start line, on a new conversation.
    "start_again",
]

#: The ``detail`` of the relaunch's refusals. 412 and 428 come from the
#: launch-sequence check, 403 ``app_secret_required`` from the app-secret
#: check and 503 ``relaunch_late`` from the write's budget
#: (``GO_CHECK_BUDGET_SECONDS``), and none is repeated here. Mirrored in
#: cowork's src/shared/factory-contract.ts.
RelaunchRefusal = Literal[
    # 404: no launcher launch for the session, or one of another account, and
    # no agent row of the account's.
    "session_not_found",
    # 409: the session's harness runs in no hosted tab (``HostedHarness``).
    "relaunch_unsupported",
    # 409: a failed launch or End agent cancelled the session's launch for good.
    "launch_cancelled",
    # 409: the intent's own check refused the session's newest launch, or the
    # session has no tab row or agent row to relaunch from, or a records delete
    # removed the closed launch of the account's agent row.
    "not_restorable",
    "not_resumable",
    "not_reopenable",
    "not_startable_again",
    # 409: a code-writing agent a go approved no longer holds its branch
    # folders, as when another agent's Start took them.
    "branch_not_held",
    # 409: the tab row's conversation is no session id ``--resume`` takes, a
    # Codex tab's reopen finds no conversation recorded, or a reopen with a
    # tray send's notes would run Codex's trust step in place of ``codex resume``.
    "conversation_unknown",
    # 503: the shim the session's ``mcp.json`` starts can't be repaired.
    "mcp_shim_unavailable",
    # 409: one of the Project's extra folders is missing, can't be read, or
    # now fails a check its Save runs. ``ERROR_FOLDER_HEADER`` names it.
    "extra_folder_unavailable",
    "mindshub_cost_records_pending",
    # 409: the session's snapshot holds no bundle it can read back, and a
    # skill above the built-in that holds one of the agent's names can't go in
    # the one the relaunch resolves: it is over the 8 MB limit per skill or
    # can't be read. The go check's headers name it.
    "skill_unavailable",
    "skill_missing",
    "skill_cycle",
    "skill_files_unsupported",
    "skill_paging_required",
    # 409: as the go check's, for a relaunch that resolves the agent's skills.
    "team_sources_unreadable",
    # 409: a reopen with a tray send's notes (``HOSTED_TAB_REOPEN_PATH``) whose send no longer waits for the
    # writer's reopen, whose go the user's Reopen never recorded, or whose Reopen turned off after its go was
    # recorded (``tray_reopen.reopen_off_refusal``), as when its work item closed or a later coordinator took
    # over from the writer.
    "reopen_unavailable",
    # 409: an earlier reopen already used that send's go.
    "go_used",
    # 409: a reopen returned the notes to the tray or could not check the page.
    "stale_passage",
    "page_check_failed",
    # 409: a detached checkout required by the writer of a completed item is unavailable.
    "checkout_unavailable",
]


class KeptOnQuit(BaseModel):
    """What a quit keeps of an agent as kept cards, and the kept cards it already has, by what each shows.
    Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    plans: int = Field(ge=0)
    questions: int = Field(ge=0)
    #: Draft PR and Linear requests.
    requests: int = Field(ge=0)


class RestorableTab(BaseModel):
    """One agent the restorable list names. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str
    #: The session's newest launch, which the relaunch names in ``X-Cowork-Launch-Seq``.
    launch_seq: int
    #: The stable name the agent's row shows.
    name: str
    flow_agent: FlowAgent
    work_item_id: str | None
    #: None for the coordinator, which works on no work item.
    work_item_title: str | None
    #: The coordinator's project label; None for every other agent.
    project_label: str | None
    #: The agent's state when its process ended with Cowork, from its row.
    state: SessionState
    #: A turn was still open at quit or crash and the window can offer to continue it.
    interrupted_step: bool
    #: The stopped agent stays closed. Main can check its transcript or clean its own worktree copies on End.
    inspect_only: bool = False
    cwd: str | None = None
    worktree: str | None = None
    claude_config_dir: HostedConfigPath | None = None
    project_id: str
    launch_mode: LaunchMode | None
    conversation_empty: bool
    tab_open: bool
    #: The process the row last recorded; a crash leaves it set.
    pid: int | None
    harness_session_id: str | None
    harness: HostedHarness
    #: The kept cards a quit now would open for the agent, and the ones it already has, for the quit dialog's line.
    kept_on_quit: KeptOnQuit


class RestorableTabs(BaseModel):
    """Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    tabs: list[RestorableTab]


class RelaunchRequest(BaseModel):
    """The relaunch's body. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    intent: RelaunchIntent
    skill_paging: bool = Field(default=False, strict=True)
    #: A recovery click explicitly selects its payer and requires the window proof.
    launch_mode: LaunchMode | None = None
    #: As ``GoCheckRequest`` takes them, for the new ``session.launching``.
    harness_version: HarnessVersionText | None
    telemetry: TelemetryChoice
    #: Known effort exported in the Claude process environment, supplied by desktop main.
    shell_effort_override: ClaudeStartEffort | None = None
    #: As ``GoCheckRequest.first_run_setup``, for the new ``session.launching``.
    first_run_setup: bool = Field(default=False, strict=True)
    #: The user confirmed a Resume, whose prompt desktop main types into the new process, so a Stopped agent stays
    #: Stopped until a turn starts. Only a ``resume`` carries it. One that types nothing, as entering Factory's for
    #: the coordinator and the Terminal's Resume, leaves it out and brings the agent back at its prompt.
    prompt_follows: bool = Field(default=False, strict=True)
    #: Desktop main ended the agent's running process to start it again on the picks the window saved, at the turn's end
    #: or on Restart now. A turn that end cut leaves the agent offering Continue, since nothing types a prompt after it.
    #: Only with intent ``resume``. Mirrored in cowork's src/shared/factory-contract.ts.
    for_picks: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def _only_a_resume_is_followed_by_its_prompt(self) -> Self:
        if (self.prompt_follows or self.for_picks) and self.intent != "resume":
            raise ValueError("only a resume is followed by its prompt")
        return self


class RelaunchAnswerFields(BaseModel):
    """The fields a relaunch answers on either hosted harness. The relaunch builds them once and passes them to
    the harness's own answer."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str
    #: The seq of the ``session.launching`` event the relaunch appended.
    launch_seq: int
    name: str
    flow_agent: FlowAgent
    work_item_id: str | None
    #: As ``GoCheckAnswer.sub_session``. A relaunch copies the parent again only with ``start_line``, when no process
    #: of the sub-session reached Claude Code.
    sub_session: SubSessionLaunch | None = Field(default=None, exclude_if=lambda value: value is None)
    cwd: str
    worktree: str | None
    extra_dirs: list[str]
    #: The agent's current pick, for a fresh session in place of an empty
    #: conversation. None also when the pick's model is no model id ``--model`` takes.
    model: ModelId | None
    #: True when the session's newest conversation holds no history: none yet,
    #: or a first start or a ``/clear`` with no turn since. Desktop main then
    #: starts a fresh session instead of ``--resume``. A ``/resume`` or
    #: ``/branch`` is never empty.
    conversation_empty: bool
    memory_md: str
    #: As ``GoCheckAnswer.auto_memory_directory``, read when the relaunch writes.
    auto_memory_directory: str | None
    #: The Project's extra folders as the list stands now, as
    #: ``GoCheckAnswer.extra_folders`` carries them.
    extra_folders: list[str] = Field(default_factory=list, max_length=LAUNCH_EXTRA_FOLDERS_MAX)
    #: As ``GoCheckAnswer.claude_trust``, read when the relaunch writes. Always empty on a Codex tab.
    claude_trust: ClaudeTrust = Field(default_factory=ClaudeTrust)
    #: As ``GoCheckAnswer.library_folders``, read when the relaunch writes. A
    #: store whose database can't be read is left out on purpose, as there.
    library_folders: list[str]
    #: As ``GoCheckAnswer.read_folders``, read before the relaunch writes.
    #: Mirrored in cowork's src/shared/factory-contract.ts.
    read_folders: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)
    plugin_skills: list[PluginSkill] = Field(max_length=PLUGIN_SKILLS_MAX)
    plugin_skills_next: int | None = Field(default=None, ge=1, exclude_if=lambda value: value is None)
    tab_open: bool
    #: The ports the session reserved with its branch folders, by variable
    #: name, which the new process gets in its environment as the go's did.
    ports: dict[str, int] = Field(default_factory=dict)
    #: As ``GoCheckAnswer.sideload_locked``, read when the relaunch writes.
    sideload_locked: bool
    #: As ``GoCheckAnswer.hooks_locked``, read when the relaunch writes.
    hooks_locked: bool
    #: Claude's instructions when desktop cannot deliver the plugin or its worktree copy.
    #: When omitted, memory_md already applies to this launch.
    memory_without_plugin: str | None = Field(default=None, exclude_if=lambda value: value is None)
    factory_plugin_enabled: bool | None = Field(default=None, exclude_if=lambda value: value is None)


#: The first prompt of a Claude Code writer's process that starts again after a held approval of its plan.
PLAN_GO_LINE = "Your plan is approved. Go on to Code."

#: The family picks Claude Code resolves on a personal sign-in, in menu order. Mirrored in cowork.
CLAUDE_MODEL_ALIASES = ("fable", "opus", "sonnet", "haiku")

#: A full Claude model id names its family and then its version, as in ``claude-opus-5-5``. It may end in an
#: 8-digit date, as in ``claude-sonnet-4-5-20250929``, or a context window, as in ``claude-opus-5-5[1m]``.
#: Mirrored as CLAUDE_MODEL_VERSION in cowork's src/shared/factory-permission.ts.
_MODEL_VERSION = re.compile(
    r"claude-(?P<family>opus|sonnet|haiku|fable)-(?P<major>[0-9]+)(?P<rest>(?:[-.][0-9]+)*)(?:\[[a-z0-9]+\])?"
)
#: An older full Claude model id names its version and then its family, as in ``claude-3-7-sonnet-20250219``.
#: Mirrored as CLAUDE_OLDER_MODEL_VERSION in cowork's src/shared/factory-permission.ts.
_OLDER_MODEL_VERSION = re.compile(
    r"claude-(?P<major>[0-9]+)(?P<rest>(?:-[0-9]+)?)-(?P<family>opus|sonnet|haiku|fable)(?:-[0-9]{8})?"
)
#: How many digits the date at the end of a dated model id has. A number of that length after the major version
#: is the date, not a minor version.
_MODEL_DATE_DIGITS = 8
#: The oldest version of each Claude family that Claude Code runs auto mode on, as (major, minor): Opus 4.6,
#: Sonnet 4.6 and Haiku 5.5, and every Fable model. Mirrored in cowork's src/shared/factory-permission.ts.
CLAUDE_AUTO_MODE_MINIMUM: Mapping[str, tuple[int, int]] = MappingProxyType({
    "opus": (4, 6), "sonnet": (4, 6), "haiku": (5, 5), "fable": (0, 0),
})


class ClaudeModelVersion(BaseModel):
    """The family and version a full Claude model id names (``claude_model_version``)."""

    model_config = ConfigDict(frozen=True)

    family: Literal["opus", "sonnet", "haiku", "fable"]
    major: int
    #: 0 for an id that names no minor version, such as ``claude-opus-6`` or ``claude-sonnet-4-20250514``.
    minor: int

    @property
    def runs_auto_mode(self) -> bool:
        """Whether Claude Code runs auto mode on this version: its family's minimum or later."""
        return (self.major, self.minor) >= CLAUDE_AUTO_MODE_MINIMUM[self.family]


def claude_model_version(*, model: str | None) -> ClaudeModelVersion | None:
    """The family and version a full Claude model id names, or None for no model, an alias such as ``sonnet``, or
    any other id. The minor version is the first number after the major one, and 0 when there is none or that
    number is the id's date."""
    match = _MODEL_VERSION.fullmatch(model or "") or _OLDER_MODEL_VERSION.fullmatch(model or "")
    if match is None:
        return None
    # The rest starts with its separator, so the first item of the split is empty.
    numbers = re.split(r"[-.]", match["rest"])[1:]
    minor = numbers[0] if numbers and len(numbers[0]) != _MODEL_DATE_DIGITS else "0"
    return ClaudeModelVersion(family=match["family"], major=int(match["major"]), minor=int(minor))


def runs_auto_mode(*, model: str | None) -> bool:
    """Whether Claude Code's prompt offers auto mode to an agent on ``model``: only a full id of a version that runs
    it, so an unknown model reads as no."""
    version = claude_model_version(model=model)
    return version is not None and version.runs_auto_mode


def lacks_auto_mode(*, model: str | None) -> bool:
    """Whether a launch on ``model`` can't run auto mode: a full id older than its family's minimum, such as
    ``claude-opus-4-5`` or ``claude-haiku-4-5``. No model, an alias such as ``sonnet``, or an id this can't read,
    such as a provider's own id, counts as running it. Claude Code starts an agent on a model with no auto mode in
    ``default``, its first hook reports that mode, and Approve plan reads it (``claude_permission_asks.go_mode``).
    Mirrored as claudeLacksAutoMode in cowork's src/shared/factory-permission.ts."""
    version = claude_model_version(model=model)
    return version is not None and not version.runs_auto_mode


#: The modes Approve plan sets. Claude Code ignores a ``setMode`` of ``bypassPermissions`` unless the launch
#: allowed it, and ``plan`` would keep the agent planning, so only these three are ever sent. ``auto`` goes only to
#: an agent that started in auto mode, as a work item in Auto starts its Claude Code agents. Mirrored as
#: HELD_PLAN_GO_MODES in cowork's src/shared/factory-contract.ts.
GoMode = Literal["default", "acceptEdits", "auto"]


class HeldPlanGo(BaseModel):
    """What a start again of a Claude Code writer takes after an approval of its plan that changed the plan
    ask's Effort or Ultracode row (``cowork.factory.plan_picks``). Mirrored in cowork's
    src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The ``--permission-mode`` the process starts in, in place of the plan mode it was held in: the mode
    #: Approve plan would have set. Only a click's approval holds an agent, since Auto approves a plan as shown.
    permission_mode: GoMode
    #: The first prompt the window types once the process is ready.
    line: str
    #: The note the user wrote on the approval, which the window types after ``line`` and a blank line, in the
    #: same prompt. None when the approval carried none.
    note: str | None = None


class WorktreeResource(BaseModel):
    """One folder of a Claude Code relaunch that is a worktree of one of the Project's repositories, with that
    repository's resource id (``worktrees.session_folder_rows``), so desktop main matches the folder with the
    Project's trust answers without a tab of the agent. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    #: The worktree's folder, as ``cwd`` or an ``extra_dirs`` entry names it. It takes the bound of a folder Claude
    #: Code asks to trust (``ClaudeTrustWaitFolder.folder``).
    path: str = Field(min_length=1, max_length=CLAUDE_TRUST_WAIT_FOLDER_MAX_CHARS)
    #: The repository's resource id, as a trust answer names it (``ClaudeTrustAnswer.target``).
    resource_id: str = Field(min_length=1, max_length=CLAUDE_TRUST_TARGET_MAX_CHARS)


class ClaudeRelaunchAnswer(RelaunchAnswerFields):
    """A Claude Code agent's relaunch: ``claude --resume`` on its recorded
    session, or a fresh start with the go's start line when the launch's
    process never ran it (``start_line``). It carries
    a Codex tab's fields too, always empty, so both answers name the same
    fields. Mirrored in cowork's src/shared/factory-contract.ts."""

    harness: Literal["claude_code"]
    launch_mode: LaunchMode = "own_login"
    project_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The session ``claude --resume <id>`` reopens.
    harness_session_id: SessionIdText
    claude_config_dir: HostedConfigPath | None = Field(default=None, exclude_if=lambda value: value is None)
    effort: ClaudeStartEffort | None
    ultracode: bool
    #: The effort a resume passes; None once the agent reported another level,
    #: or when the recorded value is not one of Claude Code's efforts.
    resume_effort: ClaudeStartEffort | None
    #: The model a resume passes. ``--resume`` takes the model of the
    #: conversation's last reply, so a model the user picked with ``/model``
    #: after the last turn is lost without it. It is the agent's current model
    #: while no turn of the conversation that started after that pick has
    #: replied, and None otherwise, so the resume keeps the conversation's own
    #: model. None also when the model is no model id ``--model`` takes.
    resume_model: ModelId | None
    #: The ``--permission-mode`` the go picked for this agent.
    permission_pick: PermissionModeFlag | None
    #: The last mode a hook reported; None when it is not a ``--permission-mode`` value.
    permission_mode: PermissionModeFlag | None
    #: ``permission_pick`` holds whatever mode the conversation's transcript names last: an approval of the agent's
    #: plan took it out of the auto mode its go picked, and the transcript may still name that mode. Left out when
    #: false, and the mode the user last switched to then wins over the pick.
    permission_pick_holds: bool = Field(default=False, exclude_if=lambda value: not value)
    #: Set when this start carries out a held approval of the agent's plan: the process starts in its
    #: ``permission_mode``, whatever the two fields above say, and the window types its ``line``, then its
    #: ``note``, once the process is ready. The go belongs to the plan ask, so every relaunch that resumes the
    #: plan's conversation carries it until a prompt starts a turn in a launch after the plan's: a Resume
    #: after a start again that failed carries it too. Left out otherwise.
    held_plan_go: HeldPlanGo | None = Field(default=None, exclude_if=lambda value: value is None)
    #: The go's start line, on a relaunch of a launch whose process never ran it: Start again after a process that
    #: stopped at Claude Code's folder-trust prompt, and a restore or Resume of a launch whose start line never ran,
    #: such as one whose process waited on that prompt when Cowork quit, or exited at it. ``conversation_empty`` is
    #: then true and no held plan's go rides along, so desktop main starts a fresh session with this line as its
    #: prompt, as the first launch did, and ``harness_session_id`` is the stopped process's. None on every relaunch
    #: that resumes a conversation.
    start_line: str | None = None
    #: The go's ``start_line_without_plugin``, which desktop main sends in place of ``start_line`` when the agent
    #: runs without Cowork's skills, as the go's answer does. Set only with ``start_line``, and left out when None, as
    #: when the go carried none.
    start_line_without_plugin: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Each of ``cwd`` and ``extra_dirs`` that is a worktree of one of the Project's repositories, with its resource
    #: id, in the relaunch's folder order. Left out when empty.
    worktree_resources: list[WorktreeResource] = Field(
        default_factory=list, max_length=MAX_PROJECT_RESOURCES, exclude_if=lambda value: not value,
    )
    trust_step: Literal[False] = False
    #: The go's Ask in the Inbox. Claude Code resumes its recorded permission flags, so this changes no flag:
    #: desktop main writes ``useAutoModeDuringPlan: false`` into the session's settings with it, as at the go.
    ask_first: bool = False
    #: The user approved the writer's plan in this conversation under Ask in the Inbox, or the split plan that
    #: started this Build part under Ask in the Inbox or auto mode (``launches.part_takes_worktree_rules``), and the
    #: tab has only been restored or resumed since, or, for a Build part, started again. Desktop main then writes the writer's worktree edit rules into
    #: the session's settings (``cowork.factory.worktree_edit_rules``).
    plan_approved: bool = False
    pick_hint: None = None

    @model_validator(mode="after")
    def _start_again_starts_fresh(self) -> Self:
        if self.start_line is not None and (not self.conversation_empty or self.held_plan_go is not None):
            raise ValueError("Start again starts a fresh session with its start line and resumes no plan")
        return self

    @model_validator(mode="after")
    def _without_plugin_line_only_with_start_line(self) -> Self:
        if self.start_line_without_plugin is not None and self.start_line is None:
            raise ValueError("a start line without the plugin goes only with the start line it replaces")
        return self

    @model_validator(mode="after")
    def _approved_only_under_ask_first(self) -> Self:
        if self.plan_approved and (not (self.ask_first or self.permission_pick == "auto")
                                   or self.flow_agent not in WRITERS):
            raise ValueError("an approved Claude Code plan requires a writer with Ask in the Inbox or auto mode")
        return self


class CodexRelaunchAnswer(RelaunchAnswerFields):
    """A Codex tab's relaunch: ``codex resume``, Codex's trust step again,
    or Start again's first start. It carries Claude Code's fields too, always
    empty, so both answers name the same fields. Mirrored in cowork's
    src/shared/factory-contract.ts."""

    harness: Literal["codex_tab"]
    #: The conversation ``codex resume <id>`` reopens. None while no id
    #: reached Cowork, and then ``codex resume`` runs with no id in ``cwd``
    #: and opens Codex's picker.
    harness_session_id: CodexConversationIdText | None
    effort: CodexEffort | None
    #: The effort a resume through Codex's picker passes, with ``model``
    #: beside it. A resume by id passes none. None once the agent reported
    #: another level, or when the recorded value is not one of Codex's efforts.
    resume_effort: CodexEffort | None
    #: The go's start line on Start again, which starts the agent with it as
    #: a first launch does. None on every relaunch that resumes a
    #: conversation or opens the trust step.
    start_line: str | None = None
    #: The relaunch opens Codex's trust step again: the relaunched launch
    #: opened it, or was a Start again that no process registered on. The
    #: user's Start again then starts the agent.
    trust_step: bool = False
    #: A Codex relaunch asks first, including one on an older go. This
    #: defaults to false for answers from earlier sidecars.
    ask_first: bool = False
    #: Resume the writer settings for the current conversation and its approved plan.
    plan_approved: bool = False
    #: The go's start line on a relaunch that opens Codex's picker: no
    #: conversation id, no start line and no trust step. Codex shows each
    #: conversation by its first message, so the user picks the one that
    #: starts with it, or pastes it when none does. None otherwise.
    pick_hint: str | None = None
    #: Codex's resume takes no Claude Code flag. ``model`` is the agent's
    #: current model, which ``/model`` in the tab moves (``model.changed``).
    #: ``codex resume <id>`` with no ``-m`` and no override of the model, the
    #: provider or the reasoning effort restores the conversation's saved
    #: model and effort. Any one of them makes Codex take the rest from the
    #: user's config. So desktop main's ``buildCodexResumeArgs`` (cowork's
    #: src/main/factory/codex-args.ts) passes neither ``-m`` nor an effort on
    #: a resume by id, and passes ``model`` as ``-m`` only beside
    #: ``resume_effort`` through Codex's picker.
    ultracode: Literal[False] = False
    resume_model: None = None
    permission_pick: None = None
    permission_mode: None = None
    #: Codex has no memory folder setting, as ``GoCheckAnswer.auto_memory_directory`` says.
    auto_memory_directory: None = None

    @model_validator(mode="after")
    def _one_way_to_start(self) -> Self:
        if self.plan_approved and (
            not self.ask_first or self.flow_agent not in WRITERS
            or self.harness_session_id is None or self.start_line is not None or self.trust_step
        ):
            raise ValueError("an approved Codex plan requires a writer resuming its conversation with Ask in the Inbox")
        if self.start_line is not None and self.trust_step:
            raise ValueError("Start again leaves the trust step, so it opens no trust step")
        if self.pick_hint is not None and (
            self.harness_session_id is not None or self.start_line is not None or self.trust_step
        ):
            raise ValueError("only a relaunch that opens Codex's picker has a conversation to pick")
        return self


#: What desktop main needs to start the agent again, by the session's
#: harness. Mirrored in cowork's src/shared/factory-contract.ts.
RelaunchAnswer = Annotated[ClaudeRelaunchAnswer | CodexRelaunchAnswer, Field(discriminator="harness")]


class FactorySignedInRoute(BaseModel):
    """One route that needs ``FACTORY_SIGNED_IN_HEADER`` on the window's request."""

    model_config = ConfigDict(frozen=True)

    method: Literal["GET", "POST", "PUT", "PATCH", "DELETE"]
    #: The full path template FastAPI registers, router prefix included, with
    #: its ``{param}`` placeholders as written, such as ``FACTORY_MODEL_MENU_PATH``.
    path: str


#: Every route that reads ``FACTORY_SIGNED_IN_HEADER``, sorted by path and then
#: method. A route needs the header when it takes its owner from
#: ``cowork.factory.start_routes.start_owner``, or when the route reads the
#: header itself through a ``Header`` parameter, as the Library's
#: ``signed_in_owner`` and the work item, connections and extra folders writes
#: in ``cowork.factory.router`` do. Each one checks it with
#: ``cowork.factory.environment.require_signed_in_owner``: 401
#: ``SIGNED_IN_ACCOUNT_REQUIRED`` on a sidecar with no owner, and 401
#: ``FACTORY_ASSERTION_REQUIRED`` on one with an owner when the header is
#: missing or isn't 1.
#: tests/factory/test_factory_signed_in_routes.py holds this list to the app's
#: routes both ways, and calls every listed route in both cases.
#: Desktop main in cowork mirrors this list and adds the header to each listed
#: call while its current account owns the sidecar's store.
FACTORY_SIGNED_IN_ROUTES: tuple[FactorySignedInRoute, ...] = (
    # The three Code mode turn routes need the header only when the body
    # carries ``factory_input`` (``cowork.factory.prompt_origins.allow_engine_input``).
    FactorySignedInRoute(method="POST", path="/api/v1/coding/sessions/{session_id}/queue"),
    FactorySignedInRoute(method="POST", path="/api/v1/coding/sessions/{session_id}/steer"),
    FactorySignedInRoute(method="POST", path="/api/v1/coding/sessions/{session_id}/turns"),
    # An answer needs the header only where the route takes the owner: a tray
    # send's Reopen, a hand-off decision, and an ask the broker checks against
    # the owner, such as an MCP question or a rule card
    # (``cowork.factory.ask_routes.answer_ask``).
    FactorySignedInRoute(method="POST", path="/api/v1/factory/asks/{ask_id}/answer"),
    FactorySignedInRoute(method="GET", path="/api/v1/factory/asks/{ask_id}/hunks"),
    FactorySignedInRoute(method="GET", path="/api/v1/factory/asks/{ask_id}/memory-change/diff"),
    FactorySignedInRoute(method="POST", path=ASK_MORE_TIME_PATH),
    FactorySignedInRoute(method="DELETE", path=QUEUED_START_PATH),
    FactorySignedInRoute(method="PUT", path=QUEUED_START_PATH),
    FactorySignedInRoute(method="PUT", path=QUEUED_START_HOLD_PATH),
    FactorySignedInRoute(method="GET", path="/api/v1/factory/asks/{ask_id}/rules/{index}/source"),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/asks/{ask_id}/undo"),
    FactorySignedInRoute(method="POST", path=FACTORY_COORDINATOR_PATH),
    FactorySignedInRoute(method="POST", path=FACTORY_COORDINATOR_LIFECYCLE_PATH),
    FactorySignedInRoute(method="DELETE", path="/api/v1/factory/default-picks/{harness}"),
    FactorySignedInRoute(method="PUT", path="/api/v1/factory/default-picks/{harness}"),
    FactorySignedInRoute(method="PUT", path="/api/v1/factory/inbox/in-view"),
    FactorySignedInRoute(method="DELETE", path="/api/v1/factory/kind-of-work/{work_kind}"),
    FactorySignedInRoute(method="PUT", path="/api/v1/factory/kind-of-work/{work_kind}"),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/kind-of-work/{work_kind}/reset"),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/kind-stages/{work_kind}/reset"),
    FactorySignedInRoute(method="POST", path=FACTORY_LIBRARY_PAGES_PATH),
    FactorySignedInRoute(method="POST", path=FACTORY_LIBRARY_ATTACHMENT_PATH),
    FactorySignedInRoute(method="GET", path=FACTORY_LIBRARY_ATTACHMENT_AVAILABILITY_PATH),
    FactorySignedInRoute(method="GET", path="/api/v1/factory/library/pages/{page_id}/linear-sync"),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/library/pages/{page_id}/linear-sync/confirm"),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/library/pages/{page_id}/linear-sync/preview"),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/library/pages/{page_id}/linear-sync/resolve"),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/library/pages/{page_id}/linear-sync/retry"),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/library/pages/{page_id}/linear-sync/stop"),
    FactorySignedInRoute(method="GET", path="/api/v1/factory/library/pages/{page_id}/linear-sync/targets"),
    FactorySignedInRoute(method="POST", path=FACTORY_LIBRARY_THREADS_PATH),
    FactorySignedInRoute(method="PATCH", path=FACTORY_LIBRARY_THREAD_PATH),
    FactorySignedInRoute(method="POST", path=FACTORY_TRAY_NOTES_PATH),
    FactorySignedInRoute(method="DELETE", path=FACTORY_TRAY_NOTE_PATH),
    FactorySignedInRoute(method="POST", path=FACTORY_TRAY_PREVIEW_PATH),
    FactorySignedInRoute(method="POST", path=FACTORY_TRAY_SEND_PATH),
    FactorySignedInRoute(method="POST", path=FACTORY_TRAY_COORDINATOR_PATH),
    FactorySignedInRoute(method="POST", path=FACTORY_TRAY_DELIVERY_PATH),
    FactorySignedInRoute(method="POST", path=FACTORY_TRAY_SEND_NOTES_PATH),
    FactorySignedInRoute(method="POST", path=FACTORY_TRAY_RELEASE_PATH),
    FactorySignedInRoute(method="POST", path=FACTORY_TRAY_REOPEN_PATH),
    FactorySignedInRoute(method="POST", path=FACTORY_TRAY_RESOLVE_PATH),
    FactorySignedInRoute(method="POST", path=FACTORY_TRAY_RETRY_PATH),
    FactorySignedInRoute(method="POST", path=FACTORY_TRAY_TAKE_BACK_PATH),
    FactorySignedInRoute(method="DELETE", path="/api/v1/factory/memory-folder"),
    FactorySignedInRoute(method="PUT", path="/api/v1/factory/memory-folder"),
    FactorySignedInRoute(method="GET", path="/api/v1/factory/memory/repositories"),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/memory/repositories/remove"),
    FactorySignedInRoute(method="PUT", path=FACTORY_MODEL_MENU_PATH),
    FactorySignedInRoute(method="PUT", path=FACTORY_PROJECT_CLAUDE_TRUST_PATH),
    FactorySignedInRoute(method="PATCH", path="/api/v1/factory/projects/{project_id}/connections"),
    FactorySignedInRoute(method="PUT", path=FACTORY_PROJECT_EXTRA_FOLDERS_PATH),
    FactorySignedInRoute(method="PATCH", path=FACTORY_PROJECT_LIBRARY_FOLDER_PATH),
    FactorySignedInRoute(method="POST", path=FACTORY_PROJECT_LIBRARY_FOLDER_LISTING_PATH),
    FactorySignedInRoute(method="POST", path=FACTORY_PROJECT_LIBRARY_FOLDER_PLAN_PATH),
    FactorySignedInRoute(method="PUT", path=FACTORY_PROJECT_MESSAGE_SESSIONS_PATH),
    FactorySignedInRoute(method="POST", path=REPOSITORY_IMPORT_ADD_PATH),
    FactorySignedInRoute(method="POST", path=REPOSITORY_IMPORT_PREVIEW_PATH),
    FactorySignedInRoute(method="PATCH", path=FACTORY_PROJECT_SHARED_CONTEXT_PATH),
    FactorySignedInRoute(method="GET", path=FACTORY_QUEUED_SENDS_PATH),
    FactorySignedInRoute(method="DELETE", path=FACTORY_RECORDS_PATH),
    FactorySignedInRoute(method="PUT", path=FACTORY_SEND_RECORD_PATH),
    FactorySignedInRoute(method="POST", path=FACTORY_SEND_RECORD_RESOLVE_PATH),
    FactorySignedInRoute(method="POST", path=FACTORY_SEND_RECORD_TAKEN_PATH),
    FactorySignedInRoute(method="POST", path=SESSION_CONTINUE_PATH),
    FactorySignedInRoute(method="PUT", path=SESSION_PICKS_PATH),
    FactorySignedInRoute(method="DELETE", path=SESSION_RECORDS_PATH),
    FactorySignedInRoute(method="GET", path=SESSION_RESUME_PATH),
    FactorySignedInRoute(method="POST", path=SESSION_RESUME_CONFIRM_PATH),
    FactorySignedInRoute(method="POST", path=SESSION_RESUME_CONTINUATION_PATH),
    FactorySignedInRoute(method="POST", path=SESSION_RESUME_MISSING_TRANSCRIPT_PATH),
    FactorySignedInRoute(method="POST", path=SESSION_RESUME_RECEIPT_PATH),
    FactorySignedInRoute(method="GET", path=SESSION_RESUME_SIGNAL_PATH),
    FactorySignedInRoute(method="POST", path=SESSION_SUB_SESSION_REPORT_PATH),
    FactorySignedInRoute(method="GET", path="/api/v1/factory/sessions/{session_id}/submitted-input"),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/sessions/{session_id}/submitted-input"),
    FactorySignedInRoute(method="DELETE", path="/api/v1/factory/standards/{kind}"),
    FactorySignedInRoute(method="PUT", path="/api/v1/factory/standards/{kind}"),
    FactorySignedInRoute(method="POST", path=FACTORY_SUB_SESSIONS_PATH),
    FactorySignedInRoute(method="POST", path=FACTORY_WORK_ITEMS_PATH),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/work-items/bulk"),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/work-items/bulk/undo"),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/work-items/todos"),
    FactorySignedInRoute(method="DELETE", path="/api/v1/factory/work-items/{work_item_id}"),
    FactorySignedInRoute(method="PATCH", path="/api/v1/factory/work-items/{work_item_id}"),
    # A branch request needs the header only when the body carries
    # ``approval`` or ``resume_opened_seq`` (``cowork.factory.branch_routes.post_branch``).
    FactorySignedInRoute(method="POST", path="/api/v1/factory/work-items/{work_item_id}/branch"),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/work-items/{work_item_id}/comments"),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/work-items/{work_item_id}/done"),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/work-items/{work_item_id}/drop"),
    FactorySignedInRoute(method="GET", path="/api/v1/factory/work-items/{work_item_id}/findings-sync"),
    FactorySignedInRoute(method="PUT", path="/api/v1/factory/work-items/{work_item_id}/findings-sync"),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/work-items/{work_item_id}/findings-sync/resolve"),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/work-items/{work_item_id}/findings-sync/retry"),
    FactorySignedInRoute(method="GET", path="/api/v1/factory/work-items/{work_item_id}/first-start"),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/work-items/{work_item_id}/gate"),
    FactorySignedInRoute(method="GET", path="/api/v1/factory/work-items/{work_item_id}/launch-opening"),
    FactorySignedInRoute(method="POST", path=WORK_ITEM_NEXT_AGENT_PATH),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/work-items/{work_item_id}/read"),
    FactorySignedInRoute(method="POST", path="/api/v1/factory/work-items/{work_item_id}/reopen"),
    FactorySignedInRoute(method="PUT", path="/api/v1/factory/work-items/{work_item_id}/snooze"),
    FactorySignedInRoute(method="GET", path=FACTORY_TRAY_ANTON_RESPONSE_PATH),
    FactorySignedInRoute(method="POST", path=FACTORY_TRAY_ANTON_RESPONSE_PATH),
    FactorySignedInRoute(method="GET", path="/api/v1/search/factory"),
)
