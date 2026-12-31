"""The set of routes that ask for the launch hand-off's window proof, pinned.

``WindowProof`` (cowork/api/v1/permissions.py) refuses a caller that holds
the bearer token and nothing else, on a server the desktop app launched with
the hand-off. A route that approves an agent's action, reveals or writes a
credential, or changes a gate on what the agent may do declares it, and so
does every Code mode write route except those whose callers hold a credential
of their own and never the proof (CODE_MODE_WRITES_WITHOUT_THE_PROOF), so
agent code on the same machine can't do those things for itself. A
route that creates, changes or deletes the person's own work, or stops it,
declares it too: a page in a desktop preview frame that got the bearer
token must not do that. These routes were exempt while agent code on this
computer was the only caller considered that holds the bearer token alone.

The pin matters in both directions, so the assertions run both ways. A route
that loses the declaration lets an agent holding the bearer token act as the
person again, and nothing else would notice. A route that gains it stops
working for every caller except Cowork's window and the desktop app's main
process, so adding one needs a written reason too. An entry with no route is
a stale pin that has stopped protecting anything.

tests/test_window_proof_matrix.py checks the other half: that the routes
declaring the class are the routes that refuse, and no other route does.

Neither file knows which routes are privileged. The matrix proves that the
routes that refuse are the routes that declare WindowProof, not that every
privileged route declares it: a privileged route that never declares the
proof passes the pin and the matrix alike. Two walkers cover the write
routes, those that take any method but GET and HEAD.
``test_every_code_mode_write_route_asks_for_the_proof`` fails on any write
route under /api/v1/coding/ that neither declares the proof nor names its
caller in CODE_MODE_WRITES_WITHOUT_THE_PROOF.
``test_every_write_route_asks_for_the_proof_or_says_why`` fails on any write
route in the app that neither declares the proof nor appears with its reason
in WRITES_WITHOUT_THE_PROOF, CODE_MODE_WRITES_WITHOUT_THE_PROOF or the
open-by-design pin, so a new one has to be decided against the criterion
above. GET routes stay outside both walkers: a new privileged read, such as
one that reveals a credential, still depends on review.
"""
from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute, APIWebSocketRoute

from cowork.api.v1.permissions import WindowProof
from cowork.api.v1.route_walker import declared_permissions, route_key
from cowork.server import create_app
from tests.test_open_by_design_pin import OPEN_BY_DESIGN_REASONS

CODE_MODE_PREFIX = "/api/v1/coding/"
READ_METHODS = frozenset({"GET", "HEAD"})

# Reasons several routes share, one per harm.

#: A Full access task runs its turns with no sandbox and no approvals.
PROMPT_A_CODE_TASK = (
    "send a prompt into a Code task, or run one queued there, so the agent runs work the person never "
    "asked for, outside any sandbox in a Full access task"
)
#: A Code task's terminal and its project commands run with no sandbox,
#: whatever the task's permission mode.
RUN_IN_A_CODE_TERMINAL = (
    "start or type into a Code task's terminal, whose commands run outside any sandbox whatever the "
    "task's permission mode"
)
RUN_A_CODE_PROJECT_COMMAND = (
    "run the project's commands in a Code task's workspace, outside any sandbox whatever the task's "
    "permission mode"
)
MANAGE_A_CODE_TERMINAL = "open, rename, resize, stop or close a terminal in the person's Code task"
#: Skills and playbooks are instructions a Code task loads with its prompt.
CHANGE_CODE_INSTRUCTIONS = (
    "add, change or remove the skills and playbooks Code tasks load as instructions, so the agent "
    "writes its own instructions"
)
#: The only confirmation these routes take is ``confirmed: true`` in the body.
ACT_THROUGH_A_CODE_CONNECTION = (
    "act in the person's name through a connection (push and open pull requests, mark one ready, "
    "merge it, resolve a review thread, post an update, or close or complete an issue) on a "
    "confirmation the caller writes into the request body itself"
)
READ_THROUGH_A_CODE_CONNECTION = (
    "read or search issues and pull requests through the person's GitHub or Linear connection, "
    "outside the grants a task holds"
)
ORGANIZE_A_CODE_TASK = (
    "rename, pin, archive or reopen a Code task in the person's list; archiving also removes the "
    "task's workspace from disk"
)
END_A_REPAIR_REVIEW = "end the person's review of the agent's repair with the agent's edit kept"
#: Anton's twins of the Code mode prompt routes. A chat's turn runs with the
#: person's files and connections.
PROMPT_AN_ANTON_CHAT = (
    "start a turn in a chat, or add a message to the one running there, so the agent runs work the "
    "person never asked for, with the person's files and connections"
)
#: A scheduled task's prompt runs as an Anton turn at the time the task names.
RUN_AN_ANTON_TASK = (
    "create, change, turn back on or run a scheduled task, whose prompt then runs as an Anton turn "
    "without the confirmation card Anton's own scheduling tool shows"
)
#: Skills are instructions Anton loads with its prompt, as Code mode's are.
CHANGE_ANTON_INSTRUCTIONS = (
    "add, change or remove the skills Anton loads as instructions, or turn one on or off for the "
    "person, so the agent writes its own instructions"
)
#: The memory's rules slot holds the person's behavioral gates.
CHANGE_ANTON_MEMORY = (
    "write or remove the memory every Anton turn reads, the rules of what the agent may do included, "
    "so the agent rewrites its own gates"
)
CHANGE_A_PROJECTS_FILES = (
    "write or delete any file in a project folder, its instructions (.anton/anton.md) and, on the "
    "desktop, its memory rules included, which the agent reads every turn"
)
CHANGE_A_CUSTOM_CONNECTOR = (
    "change or remove a custom connector's spec and usage notes, which the agent reads to call it"
)
OPEN_A_FOLDER_TO_ANTON = (
    "attach any folder on this computer to a chat, or make one a project, so the agent's turns there "
    "read and write it"
)
#: The desktop publishes with the person's own publishing key. Saving a
#: published artifact's source, or restoring a revision of it, publishes it
#: again, and so does editing a shared doc or restoring a version of it.
PUBLISH_IN_THE_PERSONS_NAME = (
    "publish an artifact, or change what a published one shows or who may open it, with the person's "
    "publishing key, so the agent makes its own content public in the person's name"
)
ROUTE_OUTSIDE_MESSAGES = (
    "bind a messaging channel's outside group or thread to a project or chat, with the instructions and "
    "trigger rule the caller wrote, so outside messages prompt the agent there"
)
#: A page in a desktop preview frame holding the bearer token is the caller
#: these two keep out. They were exempt while agent code on this computer was
#: the only bearer-only caller considered.
CHANGE_THE_PERSONS_WORK = (
    "create, change, move or delete the person's chats, tasks, projects, files, attachments, artifacts, "
    "comments, pins, comparisons or analytics in their name"
)
STOP_THE_PERSONS_WORK = (
    "take down the person's publication, delete or pause a scheduled task, detach a channel binding "
    "or a chat's folder, withdraw a picked file, take back an added message, or cancel a running turn"
)

#: (path, methods) -> what a caller holding the bearer token alone (agent code
#: on this computer, or a page in a desktop preview frame) could do with the
#: route if it did not ask for the window proof.
WINDOW_PROOF_REASONS: dict[tuple[str, tuple[str, ...]], str] = {
    ("/api/v1/factory/library/pages/actions", ("POST",)): "hide, mark read or trash selected pages on the person's behalf",
    ("/api/v1/factory/library/pages/actions/{action_id}/undo", ("POST",)): "reverse the person's changes to selected pages",
    ("/api/v1/factory/library/preferences", ("PATCH",)): "change how the person's Library lists its pages",
    ("/api/v1/factory/agents/preferences", ("PATCH",)): "change how the person's Agents page lists their agents",
    ("/api/v1/factory/notifier/cursor", ("PUT",)): "skip notifications that the user's desktop has yet to deliver",
    ("/api/v1/factory/kind-of-work/{work_kind}", ("PUT",)): "change the harness, model and starting mode for future work",
    ("/api/v1/factory/kind-of-work/{work_kind}", ("DELETE",)): "remove the user's picks for this kind of work",
    ("/api/v1/factory/kind-of-work/{work_kind}/reset", ("POST",)): "replace a kind's picks with Factory's shipped values",
    ("/api/v1/factory/kind-stages/{work_kind}/{flow_agent}", ("PUT",)): (
        "change the skill a stage runs, or take away the stops at which its agent waits for the person"
    ),
    ("/api/v1/factory/kind-stages/{work_kind}/reset", ("POST",)): (
        "delete the user's version of a kind, and the stops it gives the kind's stages"
    ),
    ("/api/v1/factory/default-picks/{harness}", ("PUT",)): "change the user's harness defaults across their projects",
    ("/api/v1/factory/default-picks/{harness}", ("DELETE",)): "remove the user's harness defaults across their projects",
    ("/api/v1/factory/library/pages/{page_id}", ("DELETE",)): "archive another session's Library page, out of every list and agent read",
    ("/api/v1/factory/library/pages/{page_id}/restore", ("POST",)): "bring back a Library page the person archived",
    ("/api/v1/factory/library/pages/{page_id}/delete", ("POST",)): "delete an archived Library page and its versions for good",
    ("/api/v1/factory/library/pages/{page_id}/file", ("POST",)): (
        "write a page's stored head over a file the person can't open in Cowork"
    ),
    ("/api/v1/factory/library/pages/{page_id}/read", ("POST",)): "mark a Library page read on the person's behalf",
    ("/api/v1/factory/library/pages/{page_id}/unread", ("POST",)): "mark a Library page unread on the person's behalf",
    ("/api/v1/factory/library/pages/{page_id}/images", ("POST",)): (
        "store an image in the project's Library folder as the person's paste, which the page's next version links"
    ),
    ("/api/v1/factory/library/projects/{project_id}/images", ("POST",)): (
        "store an image in the project's Library folder as the person's paste or drop, and learn its path on this"
        " computer, which the person's Start box or terminal then hands an agent"
    ),
    ("/api/v1/factory/library/pages/{page_id}/versions", ("POST",)): (
        "save the agent's own words as a Library page version by the person, on any of the person's pages, a source"
        " page that every agent in the Cowork project reads included, so the page's history says the person wrote them"
    ),
    ("/api/v1/factory/library/pages/{page_id}/versions/{version}/restore", ("POST",)): (
        "save a Library page version as the person, so the agent rolls a page back and its history says the person did"
    ),
    ("/api/v1/factory/library/pages/{page_id}/linear-sync", ("GET",)): (
        "read the person's linked Linear document and sync status, and request a refresh of the page"
    ),
    ("/api/v1/factory/library/pages/{page_id}/linear-sync/targets", ("GET",)): (
        "search issues and projects with the person's connected Linear account"
    ),
    ("/api/v1/factory/library/pages/{page_id}/linear-sync/preview", ("POST",)): (
        "inspect a page's referenced image names and its proposed destination in the person's Linear workspace"
    ),
    ("/api/v1/factory/library/pages/{page_id}/linear-sync/confirm", ("POST",)): (
        "authorize sharing a Library page and its referenced images to Linear on the person's behalf"
    ),
    ("/api/v1/factory/library/pages/{page_id}/linear-sync/retry", ("POST",)): (
        "retry a transfer between the person's Library page and its linked Linear document"
    ),
    ("/api/v1/factory/library/pages/{page_id}/linear-sync/stop", ("POST",)): (
        "end the sync the person approved, which cuts their page off from the teammates who edit it in Linear"
    ),
    ("/api/v1/factory/library/pages/{page_id}/linear-sync/resolve", ("POST",)): (
        "choose which competing edit to the person's Library page and Linear document to keep"
    ),
    ("/api/v1/factory/library/pages/{page_id}/threads", ("GET",)): "read private comments before the user shares them",
    ("/api/v1/factory/library/pages/{page_id}/threads", ("POST",)): "leave a local comment in the user's name",
    ("/api/v1/factory/library/pages/{page_id}/threads/{thread_id}", ("PATCH",)): (
        "move, resolve or reopen the person's conversation and settle its outstanding sends"
    ),
    ("/api/v1/factory/library/tray/notes", ("POST",)): "add a note to a Library tray in the person's words",
    ("/api/v1/factory/library/tray/notes/{note_id}", ("DELETE",)): "remove a note the person left in a Library tray",
    ("/api/v1/factory/library/tray/preview", ("POST",)): "preview an owner's selected notes for a recipient",
    ("/api/v1/factory/library/tray/sends/{send_id}/coordinator", ("POST",)): "move the person's notes to their coordinator",
    ("/api/v1/factory/library/tray/send", ("POST",)): (
        "type a Library tray's notes into the page writer's terminal as the person's own input"
    ),
    ("/api/v1/factory/library/tray/sends/{send_id}/delivery", ("POST",)): (
        "report a Library tray send typed or held, so the person's notes leave the tray unsent or return to it"
    ),
    ("/api/v1/factory/library/tray/sends/{send_id}/resolve", ("POST",)): (
        "close a Library tray send on the person's behalf"
    ),
    ("/api/v1/factory/library/tray/sends/{send_id}/take_back", ("POST",)): (
        "return a Library tray send's notes to the tray and close the send for good on the person's behalf"
    ),
    ("/api/v1/factory/library/tray/sends/{send_id}/release", ("POST",)): (
        "move a queued Library tray send to typing, so its notes go into the writer's terminal as the person's input"
    ),
    ("/api/v1/factory/library/tray/sends/{send_id}/retry", ("POST",)): (
        "type a stalled Library tray send's notes into the page writer's terminal again as the person's own input"
    ),
    ("/api/v1/factory/library/tray/sends/{send_id}/reopen", ("POST",)): (
        "use the person's go to reopen an ended agent and deliver a Library tray send's notes to it as the person's input"
    ),
    ("/api/v1/factory/library/tray/sends/{send_id}/notes", ("POST",)): (
        "rewrite the person's words in a queued Library tray send's notes before they are typed"
    ),
    ("/api/v1/factory/send-records/{record_id}", ("PUT",)): (
        "record the person's text from Chat or the coordinator's panel queued, typed or removed, and count a Send now "
        "as the person's redirect"
    ),
    ("/api/v1/factory/send-records/{record_id}/taken", ("POST",)): (
        "mark the person's returned text from Chat or the coordinator's panel taken back into a box, which drops "
        "the only stored copy of the words"
    ),
    ("/api/v1/factory/send-records/{record_id}/resolve", ("POST",)): (
        "close the person's stalled text from Chat or the coordinator's panel, which drops the only stored copy of "
        "the words its Retry would type again"
    ),
    ("/api/v1/factory/queued-sends", ("GET",)): (
        "read the person's queued sends, their notes and the text they typed in Chat or the coordinator's panel, "
        "and close as written each text a prompt already took as typed, which drops its words"
    ),
    ("/api/v1/factory/asks/{ask_id}/answer", ("POST",)): "answer a Factory ask on the person's behalf",
    ("/api/v1/skills/{skill_id}/adapt", ("POST",)): (
        "replace a Factory built-in skill with text the agent wrote. Factory's skill-layer loader, a separate "
        "change that is not in this code, is to load that text in place of the built-in, so the agent would "
        "write the instructions Factory's agents load; nothing here loads it"
    ),
    ("/api/v1/skills/{skill_id}/keep-mine", ("POST",)): (
        "mark the person's version of a Factory skill as checked against the built-in's change, so the "
        "person never sees that change"
    ),
    ("/api/v1/skills/{skill_id}/reset", ("POST",)): (
        "discard the person's version of a Factory skill and put the built-in back"
    ),
    ("/api/v1/factory/sessions/{session_id}/resume", ("GET",)): "read the private resume notes of an agent and its coordinator",
    ("/api/v1/factory/sessions/{session_id}/resume/confirm", ("POST",)): "edit those notes and authorize resuming work on the person's behalf",
    ("/api/v1/factory/sessions/{session_id}/resume/signal", ("GET",)): "read the launch, conversation and turn the window is waiting for",
    ("/api/v1/factory/sessions/{session_id}/resume/receipt", ("POST",)): "record a turn as a resume intervention by the person",
    ("/api/v1/factory/sessions/{session_id}/resume/missing-transcript", ("POST",)): "end a Claude agent by reporting its transcript missing",
    ("/api/v1/factory/sessions/{session_id}/resume/continuation", ("POST",)): "approve a new agent to continue work from the reviewed note",
    ("/api/v1/factory/sessions/{session_id}/close-request/keep", ("POST",)): (
        "refuse, on the person's behalf, an agent's request that the person end it"
    ),
    ("/api/v1/factory/sessions/{session_id}/records", ("DELETE",)): (
        "deletes the person's records, which only the person decides"
    ),
    ("/api/v1/factory/sessions/{session_id}/picks", ("PUT",)): (
        "change the model and effort a running agent takes at its next resume"
    ),
    ("/api/v1/factory/sessions/{session_id}/continue", ("POST",)): (
        "carry the person's Sign off to an agent again, so its after-sign-off work runs"
    ),
    ("/api/v1/factory/records", ("DELETE",)): "deletes the person's records, which only the person decides",
    ("/api/v1/factory/asks/{ask_id}/undo", ("POST",)): "restore the saved memory from a Factory rule card",
    ("/api/v1/factory/asks/{ask_id}/more-time", ("POST",)): (
        "keep an Anton agent waiting on the person's question longer, so the agent holds its turn open"
    ),
    ("/api/v1/factory/asks/{ask_id}/rules/{index}/source", ("GET",)): "read the original turn of a memory rule card",
    ("/api/v1/factory/asks/{ask_id}/memory-change/diff", ("GET",)): "read the owner's complete memory difference",
    ("/api/v1/factory/memory/repositories", ("GET",)): (
        "read every repository fact and each project lesson Cowork saved, with the agent, work item and command "
        "each came from"),
    ("/api/v1/factory/memory/repositories/remove", ("POST",)): (
        "remove a repository fact or a project lesson that later agents read, as a new version of its file"),
    ("/api/v1/factory/asks/{ask_id}/hunks", ("GET",)): "read conflict text in the asking agent's local working folders",
    ("/api/v1/factory/sessions/{session_id}/worktree-file", ("GET",)): (
        "read a file in another agent's working folders, which that agent's sandbox keeps from the caller's"
    ),
    ("/api/v1/factory/projects/{project_id}/connections", ("PATCH",)): (
        "change which GitHub credentials and Linear team the Project's agents can read"
    ),
    ("/api/v1/factory/projects/{project_id}/repository-import/preview", ("POST",)): (
        "enumerate repositories and remotes inside a folder on the user's computer"
    ),
    ("/api/v1/factory/projects/{project_id}/repository-import/add", ("POST",)): (
        "register local checkouts as folders for the Project's future worktrees"
    ),
    ("/api/v1/factory/projects/{project_id}/extra-folders", ("PUT",)): (
        "change which folders outside the Project every agent of the Project can read and write"
    ),
    ("/api/v1/factory/projects/{project_id}/message-sessions", ("PUT",)): (
        "open any Claude Code session on this computer, the user's own ones outside Cowork included, to messages from"
        " every Claude Code agent of the Project"
    ),
    ("/api/v1/factory/projects/{project_id}/claude-trust", ("PUT",)): (
        "answer for the person whether Claude Code trusts a repository or extra folder of the Project, which desktop"
        " main then records in Claude Code's global config file at the next Claude Code launch"
    ),
    ("/api/v1/factory/projects/{project_id}/library-folder", ("PATCH",)): (
        "point a Cowork project's Library at a folder on this computer, so Cowork writes every page's file there"
        " and lists its Markdown files as source pages, recorded as outside versions rather than the person's,"
        " which every agent in the project reads, and make the top-level files the person hands over the"
        " project's own pages, which the coordinator then writes"
    ),
    ("/api/v1/factory/projects/{project_id}/library-folder/plan", ("POST",)): (
        "read the top-level README.md, context.md, state.md and log.md of any folder on this computer the window"
        " names, with a hash of each, which a Save then hands over as the project's own pages"
    ),
    ("/api/v1/factory/projects/{project_id}/library-folder/listing", ("POST",)): (
        "list a Library folder's new Markdown files as source pages, recorded as outside versions rather than the"
        " person's, so a file an agent dropped there reaches every agent in the project as source material"
    ),
    ("/api/v1/factory/projects/{project_id}/shared-context", ("PATCH",)): (
        "open the Project's pages and each agent's note and findings to every agent in the Project"
    ),
    ("/api/v1/factory/work-items/{work_item_id}/linear-ticket", ("GET",)): "read the signed draft and its Linear destination",
    ("/api/v1/factory/work-items/{work_item_id}/linear-ticket", ("POST",)): "create a ticket and share the work item's Findings",
    ("/api/v1/factory/work-items/{work_item_id}/findings-sync", ("GET",)): "read the person's linked Linear destination and sync status",
    ("/api/v1/factory/work-items/{work_item_id}/findings-sync", ("PUT",)): "authorize or disable ongoing publication of the person's findings to Linear",
    ("/api/v1/factory/work-items/{work_item_id}/findings-sync/retry", ("POST",)): "retry a publication using the person's Linear connection",
    ("/api/v1/factory/work-items/{work_item_id}/findings-sync/resolve", ("POST",)): "publish or discard the person's retained local edit",
    ("/api/v1/factory/work-items/{work_item_id}/first-start", ("GET",)): "read the signed-in window’s current first-agent approval and session",
    ("/api/v1/factory/work-items/{work_item_id}/launch-opening", ("GET",)): "read the window's approved launch and exact start line",
    ("/api/v1/search/factory", ("GET",)): "search the signed-in user’s work and agent correspondence across projects",
    ("/api/v1/factory/work-items/{work_item_id}/gate", ("POST",)): "open the hand-off or sign-off for the current agent",
    ("/api/v1/factory/work-items/{work_item_id}/next-agent", ("POST",)): (
        "open the person's Start for the next agent or the current one again, settling an ended agent's card"
    ),
    ("/api/v1/factory/work-items", ("POST",)): (
        "create a work item, set its mode, Auto included, keep that pick for the project's next work items, and"
        " authorize its first agent, which Auto starts in Claude Code's auto mode"
    ),
    ("/api/v1/factory/work-items/{work_item_id}/done", ("POST",)): (
        "close the person's work item, withdraw its held asks and discard its approved local work"
    ),
    ("/api/v1/factory/work-items/{work_item_id}/drop", ("POST",)): (
        "drop the person's work item, withdraw its next-agent proposals and discard its approved local work"
    ),
    ("/api/v1/factory/work-items/{work_item_id}/reopen", ("POST",)): (
        "reopen work the person finished or dropped and restore its pending local checkout"
    ),
    ("/api/v1/factory/work-items/bulk", ("POST",)): (
        "close or drop a selection of the person's work items and authorize cleanup across their repositories"
    ),
    ("/api/v1/factory/work-items/bulk/undo", ("POST",)): "restore the group of work items the person dropped",
    ("/api/v1/factory/work-items/{work_item_id}/read", ("POST",)): "mark the person's Inbox entry seen",
    ("/api/v1/factory/inbox/in-view", ("PUT",)): "report which agent pages the person has in view",
    ("/api/v1/factory/work-items/{work_item_id}/snooze", ("PUT",)): "remind the person about a work item later",
    ("/api/v1/factory/coordinator", ("POST",)): "authorize the Cowork project's coordinator to start",
    ("/api/v1/factory/sub-sessions", ("POST",)):
        "start a sub-session under any of the person's agents, with a first message of the caller's choosing",
    ("/api/v1/factory/sessions/{session_id}/sub-session/report", ("POST",)): (
        "ask a sub-session for its report as the person, and let that report wake a parent in Bypass permissions"
    ),
    ("/api/v1/factory/coordinator/lifecycle", ("POST",)): "approve or dismiss a coordinator replacement on the person's behalf",
    ("/api/v1/factory/work-items/{work_item_id}", ("PATCH",)): (
        "edit the person's work item, change which repositories and base branches its agents use, and switch it to"
        " Auto, so Auto answers its agents' asks, starts its next agents with no click and starts its Claude Code"
        " agents in Claude Code's auto mode"
    ),
    ("/api/v1/factory/work-items/todos", ("POST",)): (
        "write a to-do and its note as the person, so plant text that a later Start hands an agent as the person's own"
    ),
    ("/api/v1/factory/work-items/{work_item_id}", ("DELETE",)): "delete the person's to-do and its note for good",
    ("/api/v1/factory/work-items/{work_item_id}/comments", ("POST",)): "write a comment on the person's to-do as the person",
    ("/api/v1/factory/library/pages/attachment/availability", ("GET",)): (
        "read a project file's presence on behalf of the signed-in Library window"
    ),
    ("/api/v1/factory/library/pages/attachment", ("POST",)): (
        "add a file to the current project and record its Library source page as the user"
    ),
    ("/api/v1/factory/library/pages", ("POST",)): (
        "write a Library page whose version names the person as its author, and so plant text"
        " that every agent in the Cowork project reads as the person's own source material"
    ),
    ("/api/v1/factory/sessions/{session_id}/redirects", ("POST",)): (
        "count a redirect the person never sent in an agent's session record"
    ),
    ("/api/v1/factory/sessions/{session_id}/submitted-input", ("GET",)): (
        "read the active conversation and exact turn of the person's hosted terminal"
    ),
    ("/api/v1/factory/sessions/{session_id}/submitted-input", ("POST",)): (
        "mark submitted text as keyboard input on the person's behalf"
    ),
    ("/api/v1/factory/standards/{kind}", ("PUT",)): (
        "rewrite the standards every Factory agent loads at its start, in the person's name"
    ),
    ("/api/v1/factory/standards/{kind}", ("DELETE",)): "clear a standard every Factory agent loads at its start",
    ("/api/v1/factory/memory-folder", ("PUT",)): (
        "point Claude Code agents at another auto memory folder, whose notes they then load and write"
    ),
    ("/api/v1/factory/memory-folder", ("DELETE",)): (
        "clear the default or a Project's Claude Code memory folder, which changes where those agents keep auto memory"
    ),
    ("/api/v1/factory/worktrees-folder", ("PUT",)): (
        "choose where agents in every Project create worktrees on the person's computer"
    ),
    ("/api/v1/factory/projects/{project_id}/worktrees-folder", ("PUT",)): (
        "choose a folder on the person's computer for a Project's agents to write to"
    ),
    ("/api/v1/factory/worktrees", ("POST",)): (
        "run the Project's setup commands in the person's repositories with an environment it chose"
    ),
    ("/api/v1/factory/worktrees/preview", ("POST",)): (
        "reserve the desktop project's ports and inspect the branch working folder"
    ),
    ("/api/v1/factory/worktrees/reacquire", ("POST",)): (
        "give a stopped agent another agent's worktree and its uncommitted edits"
    ),
    ("/api/v1/factory/worktrees/authority/{session_id}", ("GET",)): (
        "read which agent holds the person's branch working folder"
    ),
    ("/api/v1/factory/worktrees/restore", ("POST",)): (
        "run the Project's setup commands again with an environment it chose"
    ),
    ("/api/v1/factory/worktrees/release", ("POST",)): (
        "remove another agent's working folders, with their uncommitted work, while that agent runs"
    ),
    ("/api/v1/factory/worktrees/{worktree_id}", ("DELETE",)): (
        "remove another agent's working folder, with its uncommitted work, while that agent runs"
    ),
    ("/api/v1/factory/branch-prefix", ("PUT",)): (
        "change the prefix of every branch the person's agents make next, so their work lands under a name it chose"
    ),
    ("/api/v1/factory/model-menu", ("PUT",)): (
        "name the model ids the project's coordinator may suggest for the person's next Start work"
    ),
    ("/api/v1/factory/work-settings", ("PUT",)): (
        "turn on Auto for the person's new work items, or decide whether each agent's suggested picks open its asks"
    ),
    ("/api/v1/factory/work-items/{work_item_id}/branch-check", ("POST",)): (
        "run Git in the person's repositories, against their remotes, with an environment it chose"
    ),
    ("/api/v1/factory/work-items/{work_item_id}/branch", ("POST",)): (
        "make a branch in each of the person's repositories with an environment it chose, and fix the work "
        "item's branch and repositories"
    ),
    ("/api/v1/coding/anthropic/tokens", ("POST",)): "spend the active organization's MindsHub credits outside the tab",
    ("/api/v1/coding/anthropic/tokens/{session_id}", ("DELETE",)): "end another Claude tab's access",
    # Code mode: answer for the person, or widen a task's own sandbox.
    ("/api/v1/coding/sessions/{session_id}/approvals/{approval_id}", ("POST",)): (
        "decide the approval a Code task waits on, so the agent approves its own command or file change"
    ),
    ("/api/v1/coding/sessions/{session_id}/questions/{question_id}", ("POST",)): (
        "answer the question a Code task asked the person, so the agent answers itself"
    ),
    ("/api/v1/coding/sessions/{session_id}/mode-turns", ("POST",)): (
        "switch a Code task from plan to build and start the turn, which approves the agent's own plan"
    ),
    ("/api/v1/coding/sessions/{session_id}", ("PATCH",)): (
        "change a Code task's permission mode, network access, extra folders and writes switch, "
        "so the agent widens its own sandbox"
    ),
    ("/api/v1/coding/runs/{run_id}/connector-capabilities", ("POST",)): (
        "mint a connector grant token for a run, so the agent grants itself a connector's actions"
    ),
    # Code mode: start or steer a task's work.
    ("/api/v1/coding/sessions", ("POST",)): (
        "start a Code task with a prompt, folders and permission mode the caller chose, Full access "
        "included, so the agent runs work outside its sandbox"
    ),
    ("/api/v1/coding/sessions/{session_id}/turns", ("POST",)): PROMPT_A_CODE_TASK,
    ("/api/v1/coding/sessions/{session_id}/steer", ("POST",)): PROMPT_A_CODE_TASK,
    ("/api/v1/coding/sessions/{session_id}/queue", ("POST",)): PROMPT_A_CODE_TASK,
    ("/api/v1/coding/sessions/{session_id}/queue/{instruction_id}/steer", ("POST",)): PROMPT_A_CODE_TASK,
    ("/api/v1/coding/sessions/{session_id}/queue/run", ("POST",)): PROMPT_A_CODE_TASK,
    ("/api/v1/coding/sessions/{session_id}/fork", ("POST",)): (
        "copy a Code task, its permission mode and folders included, into a new task the caller can then prompt"
    ),
    ("/api/v1/coding/sessions/{session_id}/recover", ("POST",)): (
        "restore an interrupted Code task on a computer the caller picks, or recreate its workspace"
    ),
    # Code mode: run commands outside any sandbox.
    ("/api/v1/coding/sessions/{session_id}/terminals/{terminal_id}/start", ("POST",)): RUN_IN_A_CODE_TERMINAL,
    ("/api/v1/coding/sessions/{session_id}/terminals/{terminal_id}/input", ("POST",)): RUN_IN_A_CODE_TERMINAL,
    ("/api/v1/coding/sessions/{session_id}/terminal/start", ("POST",)): RUN_IN_A_CODE_TERMINAL,
    ("/api/v1/coding/sessions/{session_id}/terminal/input", ("POST",)): RUN_IN_A_CODE_TERMINAL,
    ("/api/v1/coding/sessions/{session_id}/project-actions/run", ("POST",)): RUN_A_CODE_PROJECT_COMMAND,
    ("/api/v1/coding/sessions/{session_id}/validate", ("POST",)): RUN_A_CODE_PROJECT_COMMAND,
    ("/api/v1/coding/sessions/{session_id}/windows-sandbox/setup", ("POST",)): (
        "start the elevated Windows sandbox setup for a Code task's engine on this computer"
    ),
    # Code mode: act in the person's name through a connection.
    ("/api/v1/coding/sessions/{session_id}/draft-pull-requests", ("POST",)): ACT_THROUGH_A_CODE_CONNECTION,
    ("/api/v1/coding/sessions/{session_id}/pull-request-action", ("POST",)): ACT_THROUGH_A_CODE_CONNECTION,
    ("/api/v1/coding/sessions/{session_id}/publish", ("POST",)): ACT_THROUGH_A_CODE_CONNECTION,
    ("/api/v1/coding/sessions/{session_id}/source-action", ("POST",)): ACT_THROUGH_A_CODE_CONNECTION,
    ("/api/v1/coding/sessions/{session_id}/delivery-policy", ("PUT",)): (
        "turn on a Code task's delivery automation, so the window marks its pull request ready, merges it "
        "or closes its issue in the person's name without asking"
    ),
    ("/api/v1/coding/sessions/{session_id}/delivery-automation/claim", ("POST",)): (
        "use up the automatic fix attempts the person allowed a Code task"
    ),
    # Code mode: read through the person's connections.
    ("/api/v1/coding/source-context", ("POST",)): READ_THROUGH_A_CODE_CONNECTION,
    ("/api/v1/coding/projects/{project_id}/source-context", ("POST",)): READ_THROUGH_A_CODE_CONNECTION,
    ("/api/v1/coding/work-items/search", ("POST",)): READ_THROUGH_A_CODE_CONNECTION,
    ("/api/v1/coding/projects/{project_id}/work-items/search", ("POST",)): READ_THROUGH_A_CODE_CONNECTION,
    # Code mode: change the files, instructions or settings a task runs with.
    ("/api/v1/coding/projects", ("POST",)): (
        "create a Code project over any folders on this computer, with the commands, environment variables "
        "and default permission mode the caller chose"
    ),
    ("/api/v1/coding/projects/{project_id}", ("PATCH",)): (
        "change a Code project's folders, commands, environment variables, connections or default "
        "permission mode, which its new tasks take"
    ),
    ("/api/v1/coding/projects/{project_id}", ("DELETE",)): "remove the project's Code setup",
    ("/api/v1/coding/projects/import-notice/consume", ("POST",)): (
        "dismiss the one-time project import notice before the person sees it"
    ),
    ("/api/v1/coding/sessions/{session_id}/project-commands/refresh", ("POST",)): (
        "copy a Code project's current commands onto an existing task"
    ),
    ("/api/v1/coding/project-resources/inspect", ("POST",)): (
        "learn whether any path on this computer is a folder or a Git repository"
    ),
    ("/api/v1/coding/project-resources/branches", ("POST",)): (
        "learn the branches of any repository on this computer, or of any remote the person's own Git sign-in or a "
        "GitHub account they connected can read"
    ),
    ("/api/v1/coding/project-resources/clone", ("POST",)): (
        "clone any repository into a new folder anywhere on this computer, with the person's own Git sign-in "
        "or a GitHub account they connected, including copying any local repository, or fast-forward a clean "
        "checkout of that repository already there"
    ),
    ("/api/v1/coding/project-resources/clone/{clone_id}/stop", ("POST",)): "stop a clone the window started",
    ("/api/v1/coding/workspace/windows-local", ("POST",)): "trigger elevated sandbox setup and authorize direct Local work in a chosen folder",
    ("/api/v1/coding/workspace/windows-sandbox", ("POST",)): "show Windows' administrator prompt whenever it likes",
    ("/api/v1/coding/workspace/initialize-git", ("POST",)): "make any folder on this computer a Git repository",
    ("/api/v1/coding/git/identity", ("PUT",)): (
        "set the Git author name and email for commits on this computer where none is set"
    ),
    ("/api/v1/coding/sessions/{session_id}/review/file", ("POST",)): (
        "stage, unstage or discard a file's changes in a Code task's workspace"
    ),
    ("/api/v1/coding/sessions/{session_id}/branch", ("POST",)): "create a branch in a Code task's repository",
    ("/api/v1/coding/sessions/{session_id}/commit", ("POST",)): (
        "commit a Code task's changes under the person's Git identity"
    ),
    ("/api/v1/coding/sessions/{session_id}/apply", ("POST",)): (
        "copy a Code task's changes into the person's own source folder"
    ),
    ("/api/v1/coding/skills/sources", ("POST",)): CHANGE_CODE_INSTRUCTIONS,
    ("/api/v1/coding/skills/sources/{source_id}/refresh", ("POST",)): CHANGE_CODE_INSTRUCTIONS,
    ("/api/v1/coding/skills/sources/{source_id}/apply", ("POST",)): CHANGE_CODE_INSTRUCTIONS,
    ("/api/v1/coding/skills/sources/{source_id}", ("DELETE",)): CHANGE_CODE_INSTRUCTIONS,
    ("/api/v1/coding/skills/sources/{source_id}/projects", ("PUT",)): CHANGE_CODE_INSTRUCTIONS,
    ("/api/v1/coding/skills/library/folder", ("PUT",)): (
        "rewrite a team skill's files in the folder a skill source was cloned from, which the person then commits "
        "and applies as the instructions every Project's agents load"
    ),
    ("/api/v1/coding/projects/{project_id}/skills/{source_id}", ("PUT",)): CHANGE_CODE_INSTRUCTIONS,
    ("/api/v1/coding/projects/{project_id}/playbook", ("POST",)): CHANGE_CODE_INSTRUCTIONS,
    ("/api/v1/coding/projects/{project_id}/playbook", ("DELETE",)): CHANGE_CODE_INSTRUCTIONS,
    ("/api/v1/coding/projects/{project_id}/playbook/refresh", ("POST",)): CHANGE_CODE_INSTRUCTIONS,
    ("/api/v1/coding/projects/{project_id}/playbook/apply", ("POST",)): CHANGE_CODE_INSTRUCTIONS,
    ("/api/v1/coding/projects/{project_id}/playbook/items", ("POST",)): CHANGE_CODE_INSTRUCTIONS,
    ("/api/v1/coding/skills/personal", ("POST",)): CHANGE_CODE_INSTRUCTIONS,
    ("/api/v1/coding/skills/personal/import", ("POST",)): CHANGE_CODE_INSTRUCTIONS,
    ("/api/v1/coding/skills/personal/{skill_id}", ("PUT",)): CHANGE_CODE_INSTRUCTIONS,
    ("/api/v1/coding/skills/personal/{skill_id}", ("DELETE",)): CHANGE_CODE_INSTRUCTIONS,
    # Code mode: manage, stop or remove the person's tasks and terminals.
    ("/api/v1/coding/sessions/{session_id}/rename", ("POST",)): ORGANIZE_A_CODE_TASK,
    ("/api/v1/coding/sessions/{session_id}/pin", ("POST",)): ORGANIZE_A_CODE_TASK,
    ("/api/v1/coding/sessions/{session_id}/unpin", ("POST",)): ORGANIZE_A_CODE_TASK,
    ("/api/v1/coding/sessions/{session_id}/archive", ("POST",)): ORGANIZE_A_CODE_TASK,
    ("/api/v1/coding/sessions/{session_id}/unarchive", ("POST",)): ORGANIZE_A_CODE_TASK,
    ("/api/v1/coding/sessions/{session_id}", ("DELETE",)): "delete a Code task, with its workspace and history",
    ("/api/v1/coding/sessions/{session_id}/cancel", ("POST",)): "stop a Code task's running turn",
    ("/api/v1/coding/sessions/{session_id}/queue/{instruction_id}", ("DELETE",)): (
        "remove an instruction the person queued for a Code task"
    ),
    ("/api/v1/coding/sessions/{session_id}/terminals", ("POST",)): MANAGE_A_CODE_TERMINAL,
    ("/api/v1/coding/sessions/{session_id}/terminals/{terminal_id}", ("PATCH",)): MANAGE_A_CODE_TERMINAL,
    ("/api/v1/coding/sessions/{session_id}/terminals/{terminal_id}", ("DELETE",)): MANAGE_A_CODE_TERMINAL,
    ("/api/v1/coding/sessions/{session_id}/terminals/{terminal_id}/resize", ("POST",)): MANAGE_A_CODE_TERMINAL,
    ("/api/v1/coding/sessions/{session_id}/terminals/{terminal_id}/stop", ("POST",)): MANAGE_A_CODE_TERMINAL,
    ("/api/v1/coding/sessions/{session_id}/terminal/resize", ("POST",)): MANAGE_A_CODE_TERMINAL,
    ("/api/v1/coding/sessions/{session_id}/terminal/stop", ("POST",)): MANAGE_A_CODE_TERMINAL,
    # Code mode: the computers that run tasks, and the local runtime.
    ("/api/v1/coding/runtime/registration-token", ("POST",)): (
        "issue a registration token that lets any computer register itself as a Code runtime"
    ),
    ("/api/v1/coding/computers/{computer_id}", ("PATCH",)): "rename a computer registered to run Code tasks",
    ("/api/v1/coding/computers/{computer_id}", ("DELETE",)): "revoke a computer registered to run Code tasks",
    ("/api/v1/coding/runtime/prepare-shutdown", ("POST",)): (
        "interrupt every running Code task, as the desktop app does before it stops the server"
    ),
    ("/api/v1/coding/workspace-cleanup/retry", ("POST",)): (
        "retry removing the task workspaces Cowork queued for deletion"
    ),
    # Settings and the agent's credentials.
    ("/api/v1/settings/reveal-key/{name}", ("GET",)): "read a provider's API key unmasked",
    ("/api/v1/settings/raw", ("GET",)): "read the server's dotenv verbatim, every provider secret in it",
    ("/api/v1/settings/raw", ("POST",)): (
        "write the server's dotenv and sync its keys into settings, so the agent sets any server setting"
    ),
    ("/api/v1/settings/", ("PUT",)): (
        "write any settings over the API, provider keys and endpoints among them, to point the model at "
        "a server the agent chose or lift a limit the person set. The proof closes this path only: a "
        "settings row written to the database file, or a line in the account's .env for a setting with "
        "no row, still does both, until the server stops reading the settings that steer a credential "
        "or an approval from plain storage"
    ),
    ("/api/v1/settings/{key}", ("PUT",)): "write one setting, such as a provider key or endpoint",
    ("/api/v1/settings/{key}", ("DELETE",)): "delete a setting, which puts a limit the person set back to its default",
    ("/api/v1/settings/logout", ("POST",)): "delete every stored credential, signing the person out",
    ("/api/v1/runtime-credential/minds", ("PUT",)): "replace or clear the MindsHub credential the agent's turns spend",
    ("/api/v1/runtime-credential/minds/inference-key", ("GET",)): (
        "read the turn key the desktop's LLM calls bill with, so the agent spends it outside a turn"
    ),
    ("/api/v1/runtime-credential/minds/prepare-shutdown", ("POST",)): (
        "clear the MindsHub credential and revoke the turn keys, which ends every running turn's inference"
    ),
    ("/api/v1/runtime-credential/browser", ("PUT",)): (
        "point the agent's browser at a loopback address and key the caller chose, or clear it"
    ),
    ("/api/v1/runtime-credential/computer", ("PUT",)): (
        "point the agent's computer tool, which sees and drives the Mac, at a loopback address and key "
        "the caller chose"
    ),
    ("/api/v1/runtime-credential/computer", ("DELETE",)): (
        "drop the Mac's computer bridge the desktop app registered, so the widget's turns lose the computer tool"
    ),
    ("/api/v1/ws/tickets", ("POST",)): (
        "mint the single-use ticket that opens the realtime WebSocket as this window's user"
    ),
    # Connections and their credentials.
    ("/api/v1/connectors/oauth/{engine}/credentials", ("GET",)): (
        "read a built-in connector's bundled OAuth client values, which ship in every installer and "
        "are not confidential"
    ),
    ("/api/v1/connectors/oauth/{service}/start", ("POST",)): (
        "start a connector's OAuth sign-in, whose callback saves the account as a connection the agent can use"
    ),
    ("/api/v1/connectors/oauth/{engine}/mcp/identity", ("POST",)): (
        "make the server call a provider's MCP identity tools with an access token the caller supplies"
    ),
    ("/api/v1/connectors/connections/save", ("POST",)): (
        "write connector credentials to the vault unchecked, planting a connection in the person's name"
    ),
    ("/api/v1/connectors/connections/validate-and-save", ("POST",)): (
        "store a developer-tool token as a connection in the person's name"
    ),
    ("/api/v1/connectors/connections/{engine}/{name}/token", ("PATCH",)): "replace a connection's access token",
    ("/api/v1/connectors/connections/{engine}/{name}/app-held", ("PUT",)): (
        "replace the token and access mode the server holds for an MCP connection"
    ),
    ("/api/v1/connectors/connections/{engine}/{name}/access-mode", ("PATCH",)): (
        "raise a connection's tool access from read to write"
    ),
    ("/api/v1/connectors/connections/{engine}/{name}", ("DELETE",)): (
        "delete a connection and revoke its token at the provider"
    ),
    ("/api/v1/connectors/connections/custom_mcp", ("POST",)): (
        "create a custom MCP connection to any server address the caller names"
    ),
    ("/api/v1/connectors/connections/custom_mcp/{name}/held", ("PUT",)): (
        "replace a custom MCP connection's held settings and token"
    ),
    ("/api/v1/connectors/connections/custom_mcp/{name}/allowed-tools", ("PUT",)): (
        "widen the tools the agent may call on a custom MCP connection"
    ),
    ("/api/v1/connectors/custom/{connector_id}/connect", ("POST",)): (
        "store credentials for a custom connector as a connection in the person's name"
    ),
    ("/api/v1/connectors/submissions/", ("POST",)): (
        "save or overwrite a connector's credentials, planting the agent's account in the person's name"
    ),
    ("/api/v1/connectors/submissions/allow-private", ("POST",)): (
        "allow a connector test to reach the private host the person was asked about"
    ),
    ("/api/v1/connectors/submissions/confirm", ("POST",)): (
        "save the connection whose test result the person was asked to confirm"
    ),
    ("/api/v1/connectors/submissions/cancel", ("POST",)): (
        "end the connector test the person was asked about, answering for them"
    ),
    ("/api/v1/connectors/sharepoint/connections", ("POST",)): (
        "create a SharePoint connection with a key the caller supplies"
    ),
    ("/api/v1/connectors/sharepoint/connections/{name}", ("PUT",)): "replace a SharePoint connection's key and sites",
    # Questions and approvals in chat, artifacts and the browser.
    ("/api/v1/responses/answer", ("POST",)): (
        "answer the question a turn is blocked on, so the agent answers itself"
    ),
    ("/api/v1/artifacts/workspace/{project_ref}/{artifact_id}/agent-repairs/{repair_id}/decision", ("POST",)): (
        "accept or reject the agent's own repair of an artifact"
    ),
    ("/api/v1/artifacts/checks/{check_id}", ("POST",)): (
        "answer the preview check that decides whether the agent's edit is kept, so the previewed page passes itself"
    ),
    ("/api/v1/artifacts/workspace/{project_ref}/{artifact_id}/agent-repairs/release", ("POST",)): END_A_REPAIR_REVIEW,
    ("/api/v1/artifacts/workspace/{project_ref}/{artifact_id}/agent-repairs/{repair_id}/cancel", ("POST",)): (
        END_A_REPAIR_REVIEW
    ),
    ("/api/v1/browse/approve", ("POST",)): "approve a step the agent's browser held for the person's approval",
    ("/api/v1/browse/decline", ("POST",)): "skip a step the agent's browser held, answering for the person",
    # Messaging channels.
    ("/api/v1/channels/{channel_type}/config", ("PUT",)): (
        "point a messaging channel at a workspace and token the caller supplies, so outside messages reach the agent"
    ),
    ("/api/v1/channels/{channel_type}/config", ("DELETE",)): "remove a messaging channel's configuration and token",
    ("/api/v1/channels/{channel_type}/setup", ("POST",)): (
        "start a messaging channel, so people outside the app can message the agent"
    ),
    ("/api/v1/channels/{channel_type}/teardown", ("POST",)): "stop a messaging channel",
    ("/api/v1/channels/bindings", ("POST",)): ROUTE_OUTSIDE_MESSAGES,
    ("/api/v1/channels/bindings/{binding_id}", ("PATCH",)): ROUTE_OUTSIDE_MESSAGES,
    # Anton: start or steer a chat's work, as the Code mode prompt routes do.
    ("/api/v1/responses/", ("POST",)): PROMPT_AN_ANTON_CHAT,
    ("/api/v1/responses/addon", ("POST",)): PROMPT_AN_ANTON_CHAT,
    ("/api/v1/responses/factory-tray", ("GET",)): "read the signed-in window's pending private conversation and its blocking state",
    ("/api/v1/responses/factory-tray", ("POST",)): PROMPT_AN_ANTON_CHAT,
    ("/api/v1/schedules/", ("POST",)): RUN_AN_ANTON_TASK,
    ("/api/v1/schedules/{schedule_id}", ("PUT",)): RUN_AN_ANTON_TASK,
    ("/api/v1/schedules/{schedule_id}", ("PATCH",)): RUN_AN_ANTON_TASK,
    ("/api/v1/schedules/{schedule_id}/resume", ("POST",)): RUN_AN_ANTON_TASK,
    ("/api/v1/schedules/{schedule_id}/run-now", ("POST",)): RUN_AN_ANTON_TASK,
    # Anton: change the instructions, memory and connector notes a turn reads.
    ("/api/v1/skills/", ("POST",)): CHANGE_ANTON_INSTRUCTIONS,
    ("/api/v1/skills/upload", ("POST",)): CHANGE_ANTON_INSTRUCTIONS,
    ("/api/v1/skills/{skill_id}", ("PUT",)): CHANGE_ANTON_INSTRUCTIONS,
    ("/api/v1/skills/{skill_id}", ("DELETE",)): CHANGE_ANTON_INSTRUCTIONS,
    ("/api/v1/skills/{skill_id}/me", ("PUT",)): CHANGE_ANTON_INSTRUCTIONS,
    ("/api/v1/memory/", ("PUT",)): CHANGE_ANTON_MEMORY,
    ("/api/v1/memory/", ("DELETE",)): CHANGE_ANTON_MEMORY,
    ("/api/v1/memory/all", ("DELETE",)): CHANGE_ANTON_MEMORY,
    ("/api/v1/projects/{project_name}/files/{path:path}", ("PUT",)): CHANGE_A_PROJECTS_FILES,
    ("/api/v1/projects/{project_name}/files/{path:path}", ("DELETE",)): CHANGE_A_PROJECTS_FILES,
    ("/api/v1/connectors/custom/{connector_id}", ("PATCH",)): CHANGE_A_CUSTOM_CONNECTOR,
    ("/api/v1/connectors/custom/{connector_id}", ("DELETE",)): CHANGE_A_CUSTOM_CONNECTOR,
    # A project's repositories and local folders hold the folders and commands
    # a Code project's resources hold, so they ask the proof as
    # /coding/projects does.
    ("/api/v1/projects/{project_id}/repositories", ("POST",)): (
        "add a repository or folder on this computer to a project, with commands for Code tasks to run"
    ),
    ("/api/v1/projects/{project_id}/repositories/{resource_id}", ("PATCH",)): (
        "change a project repository's folder, remote or commands"
    ),
    ("/api/v1/projects/{project_id}/repositories/{resource_id}", ("DELETE",)): (
        "remove a repository or folder from a project"
    ),
    # Anton: open a folder on this computer to a chat's turns.
    ("/api/v1/conversations/{conversation_id}/folders", ("POST",)): OPEN_A_FOLDER_TO_ANTON,
    ("/api/v1/tasks/{conversation_id}/folders", ("POST",)): OPEN_A_FOLDER_TO_ANTON,
    ("/api/v1/projects/", ("POST",)): OPEN_A_FOLDER_TO_ANTON,
    # Anton: publish in the person's name.
    ("/api/v1/publish/", ("POST",)): PUBLISH_IN_THE_PERSONS_NAME,
    ("/api/v1/publish/update", ("POST",)): PUBLISH_IN_THE_PERSONS_NAME,
    ("/api/v1/publish/activate", ("POST",)): PUBLISH_IN_THE_PERSONS_NAME,
    ("/api/v1/artifacts/workspace/{project_ref}/{artifact_id}", ("PUT",)): PUBLISH_IN_THE_PERSONS_NAME,
    ("/api/v1/artifacts/workspace/{project_ref}/{artifact_id}", ("PATCH",)): PUBLISH_IN_THE_PERSONS_NAME,
    ("/api/v1/artifacts/workspace/{project_ref}/{artifact_id}/access", ("PUT",)): PUBLISH_IN_THE_PERSONS_NAME,
    ("/api/v1/artifacts/workspace/{project_ref}/{artifact_id}/republish", ("POST",)): PUBLISH_IN_THE_PERSONS_NAME,
    ("/api/v1/artifacts/workspace/{project_ref}/{artifact_id}/revisions/{revision_id}/restore", ("POST",)): (
        PUBLISH_IN_THE_PERSONS_NAME
    ),
    ("/api/v1/docs/{project_ref}/{artifact_id}/ops", ("POST",)): PUBLISH_IN_THE_PERSONS_NAME,
    ("/api/v1/docs/{project_ref}/{artifact_id}/live", ("POST",)): (
        "a token that edits a doc over the realtime connection, as its ops route does"
    ),
    ("/api/v1/docs/{project_ref}/{artifact_id}/history/{rev}/restore", ("POST",)): PUBLISH_IN_THE_PERSONS_NAME,
    # Anton: the person's own doc themes, which the agent is never given (set_theme is the person's alone).
    ("/api/v1/doc-themes/", ("POST",)): "save a doc theme in the person's list, which only the person's editor writes",
    ("/api/v1/doc-themes/{theme_id}", ("PUT",)): (
        "overwrite one of the person's saved doc themes, which only the person's editor writes"
    ),
    ("/api/v1/doc-themes/{theme_id}", ("DELETE",)): (
        "delete one of the person's saved doc themes, which only the person's editor writes"
    ),
    # Hand out a preview link that opens files without the bearer.
    ("/api/v1/artifacts/drafts/{project_ref}/{artifact_id}/link", ("POST",)): (
        "hand out a link that opens the person's files without the bearer"
    ),
    ("/api/v1/projects/preview-mount-file", ("POST",)): (
        "hand out a link that opens the person's files without the bearer"
    ),
    # Anton: run a program on this computer.
    ("/api/v1/artifacts/preview-mount", ("POST",)): (
        "start a full-stack artifact's backend, a program that runs on this computer outside any sandbox"
    ),
    ("/api/v1/artifacts/open", ("POST",)): (
        "open an artifact file with this computer's default app for it, which runs the file outside any "
        "sandbox when it is an app or a script"
    ),
    # The person's own work, and stopping it: a page in a preview frame that
    # got the bearer token must not touch either.
    ("/api/v1/artifacts/workspace/{project_ref}/{artifact_id}/comment-images", ("POST",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/artifacts/workspace/{project_ref}/{artifact_id}/quick-edits", ("POST",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/artifacts/workspace/{project_ref}/{artifact_id}/quick-edits/{edit_id}/undo", ("POST",)): (
        CHANGE_THE_PERSONS_WORK
    ),
    ("/api/v1/artifacts/workspace/{project_ref}/{artifact_id}/export", ("POST",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/artifacts/workspace/{project_ref}/{artifact_id}/stats", ("DELETE",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/artifacts/workspace/{project_ref}/{artifact_id}/agent-repairs", ("POST",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/artifacts/{slug}", ("DELETE",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/artifacts/", ("DELETE",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/artifacts/reveal", ("POST",)): (
        "open the operating system's file manager at a path in the person's projects, over the app"
    ),
    ("/api/v1/publish/", ("DELETE",)): STOP_THE_PERSONS_WORK,
    ("/api/v1/voice/anton/epoch", ("POST",)): (
        "answer every pending desktop action of the person's voice call 'stopped', so actions the person "
        "asked for by voice never run"
    ),
    ("/api/v1/publish/stats", ("DELETE",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/artifacts/workspace/{project_ref}/{artifact_id}/stats/tracking", ("PUT",)): PUBLISH_IN_THE_PERSONS_NAME,
    ("/api/v1/publish/stats/tracking", ("PUT",)): PUBLISH_IN_THE_PERSONS_NAME,
    ("/api/v1/channels/agent", ("PUT",)): (
        "switch the agent messaging channels run on, which detaches every channel's chats from their "
        "conversations"
    ),
    ("/api/v1/channels/bindings/{binding_id}", ("DELETE",)): STOP_THE_PERSONS_WORK,
    ("/api/v1/conversations/", ("POST",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/tasks/", ("POST",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/conversations/{conversation_id}", ("PATCH",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/tasks/{conversation_id}", ("PATCH",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/conversations/{conversation_id}/move", ("POST",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/tasks/{conversation_id}/move", ("POST",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/conversations/{conversation_id}", ("DELETE",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/tasks/{conversation_id}", ("DELETE",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/conversations/{conversation_id}/turns/{message_id}", ("DELETE",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/tasks/{conversation_id}/turns/{message_id}", ("DELETE",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/conversations/{conversation_id}/folders/{folder_id}", ("DELETE",)): STOP_THE_PERSONS_WORK,
    ("/api/v1/tasks/{conversation_id}/folders/{folder_id}", ("DELETE",)): STOP_THE_PERSONS_WORK,
    ("/api/v1/responses/cancel", ("POST",)): STOP_THE_PERSONS_WORK,
    ("/api/v1/responses/addon/withdraw", ("POST",)): STOP_THE_PERSONS_WORK,
    ("/api/v1/comparisons/", ("POST",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/comparisons/{comparison_id}", ("DELETE",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/comparisons/{comparison_id}/verdicts/{turn_index}", ("PUT",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/comparisons/{comparison_id}/sides/{label}/continue", ("POST",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/files/", ("POST",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/files/{file_id}", ("DELETE",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/attachments/{project_name}/{session_id}/upload", ("POST",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/attachments/{attachment_id}", ("DELETE",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/attachments/{project_name}/{session_id}/{attachment_id}", ("DELETE",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/attachments/{project_name}/{session_id}/{attachment_id}/move-to-project", ("POST",)): (
        CHANGE_THE_PERSONS_WORK
    ),
    ("/api/v1/pins/", ("POST",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/pins/{item_id}/visit", ("POST",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/pins/{item_id}", ("DELETE",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/docs/", ("POST",)): CHANGE_THE_PERSONS_WORK,
    # A generated clip bills the person per second, and keeping one writes an artifact (ENG-6075).
    ("/api/v1/videos/", ("POST",)): (
        "start a video clip in the person's name, billed to them per generated second"
    ),
    ("/api/v1/videos/{video_id}/artifact", ("POST",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/videos/{video_id}/media-link", ("POST",)): (
        "hand out a link that plays the person's clip to whoever holds it, as a draft link does"
    ),
    # A relay ticket opens a socket that speaks in the person's name, billed per character (ENG-6109).
    ("/api/v1/voice/relay/tickets", ("POST",)): (
        "open the speech relay in the person's name, billed to them per character spoken"
    ),
    # A spoken preview bills the person per character (ENG-6108).
    ("/api/v1/audio/voices/{voice_id}/preview", ("POST",)): (
        "speak a line in the person's name, billed to them per character"
    ),
    ("/api/v1/docs/{project_ref}/{artifact_id}/images", ("POST",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/projects/{project_id}", ("PATCH",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/projects/{project_id}", ("DELETE",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/projects/{project_name}/files/upload", ("POST",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/projects/{project_name}/files/import/sharepoint", ("POST",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/projects/{project_name}/skill_drafts/{slug}", ("DELETE",)): CHANGE_THE_PERSONS_WORK,
    ("/api/v1/schedules/{schedule_id}", ("DELETE",)): STOP_THE_PERSONS_WORK,
    ("/api/v1/schedules/{schedule_id}/pause", ("POST",)): STOP_THE_PERSONS_WORK,
    ("/api/v1/connectors/connections/{engine}/{name}/picked-files/{file_id}", ("DELETE",)): (
        STOP_THE_PERSONS_WORK
    ),
    ("/api/v1/artifact-comments/{user_dir}/{report_id}/{subpath:path}", ("DELETE", "PATCH", "POST")): (
        "write, edit or delete comments in the person's name, on a published artifact through the cloud "
        "comments service with the person's MindsHub credential"
    ),
}

#: (path, methods) -> the caller of a Code mode write route that doesn't ask
#: for the window proof. Each caller holds a credential of its own and never
#: the proof, so the route can't ask for it. Every other write route under
#: CODE_MODE_PREFIX declares WindowProof.
CODE_MODE_WRITES_WITHOUT_THE_PROOF: dict[tuple[str, tuple[str, ...]], str] = {
    ("/api/v1/coding/anthropic/v1/messages", ("POST",)): "a Claude tab presenting its inference capability",
    ("/api/v1/coding/anthropic/v1/messages/count_tokens", ("POST",)): "a Claude tab presenting its inference capability",
    ("/api/v1/coding/inference/{path:path}", ("GET", "POST")): (
        "the Codex app-server of a local Code task (codex_config.local_inference_base_url), with its "
        "session's inference token, which coding._require_inference_client checks"
    ),
    ("/api/v1/coding/runtime/register", ("POST",)): (
        "a remote Code runtime registering itself (RemoteRuntimeClient.register in "
        "cowork/coding/runtime_client.py), with a registration token in the body"
    ),
    ("/api/v1/coding/runtime/computers/{computer_id}/heartbeat", ("POST",)): (
        "a remote Code runtime (RemoteRuntimeClient.heartbeat), with its runtime token"
    ),
    ("/api/v1/coding/runtime/computers/{computer_id}/lease", ("POST",)): (
        "a remote Code runtime (RemoteRuntimeClient.lease), with its runtime token"
    ),
    ("/api/v1/coding/runtime/runs/{run_id}/events", ("POST",)): (
        "a remote Code runtime (RemoteRuntimeClient.event), with its runtime token"
    ),
    ("/api/v1/coding/runtime/runs/{run_id}/commands/claim", ("POST",)): (
        "a remote Code runtime (RemoteRuntimeClient.commands), with its runtime token"
    ),
    ("/api/v1/coding/runtime/runs/{run_id}/commands/ack", ("POST",)): (
        "a remote Code runtime (RemoteRuntimeClient.acknowledge), with its runtime token"
    ),
    ("/api/v1/coding/runtime/computers/{computer_id}/connector-capabilities/{grant_id}/invoke", ("POST",)): (
        "the developer-tool MCP server of a task on a remote Code runtime "
        "(cowork/coding/remote_integration_mcp.py), with the run's agent token and a connector grant token"
    ),
    ("/api/v1/coding/runtime/computers/{computer_id}/runs/{run_id}/inference/{path:path}", ("GET", "POST")): (
        "the engine of a task on a remote Code runtime (RemoteRuntimeClient.inference_endpoint), with "
        "the run's agent token"
    ),
}

# Why a write route outside Code mode doesn't ask for the proof. Each reason
# says why the criterion at the top of this file doesn't cover the route, and
# holds for both callers that hold the bearer token alone: agent code on this
# computer and a page in a desktop preview frame.

CHANGES_NOTHING = (
    "reads, checks, tests, searches, shows or reloads what is already there, or gives a fixed answer; "
    "it stores and approves nothing, and a stored key goes only to the address saved with it. Like a "
    "GET's, its answer is kept from a foreign page by limiting which frames get the bearer token, not "
    "by the proof"
)
ASKS_A_MODEL = (
    "asks a model, with the MindsHub credential the caller sends, for an answer only (a voice call, or "
    "the app actions a voice request maps to), with no agent turn; the app takes any action through its "
    "own routes"
)
RECORDS_A_PROVIDER_GRANT = (
    "records the files the person picked in a provider's own picker; the provider's grant, not this "
    "record, decides what the connection reaches"
)
ORG_TENANCY_ONLY = (
    "acts only in org tenancy, which create_app refuses to start while it holds the launch hand-off, "
    "so the proof would never apply"
)
SIGNED_IN_ONLY = (
    "acts only for a signed-in person, whom a local server names only from identity headers it was "
    "set to trust, which the desktop app never sets"
)
CALLER_WITHOUT_THE_PROOF = (
    "its caller is a messaging platform, which signs the body, or a cloud pod, with its turn's key, "
    "and neither ever holds the proof"
)

DESKTOP_MAIN_LAUNCH = (
    "only desktop main calls it, with the launch hand-off's app secret, which the route requires and "
    "the window never holds, so the window's proof would admit no caller the secret doesn't"
)
FACTORY_TELEMETRY_EXPORTER = (
    "the hosted CLI exports to loopback with its launch-scoped telemetry token and never holds the window proof"
)

#: (path, methods) -> why a write route outside Code mode doesn't declare
#: WindowProof. Every other write route outside CODE_MODE_PREFIX declares
#: it, or is open by design (tests/test_open_by_design_pin.py).
WRITES_WITHOUT_THE_PROOF: dict[tuple[str, tuple[str, ...]], str] = {
    ("/api/v1/factory/otlp/v1/logs", ("POST",)): FACTORY_TELEMETRY_EXPORTER,
    ("/api/v1/factory/otlp/v1/metrics", ("POST",)): FACTORY_TELEMETRY_EXPORTER,
    ("/api/v1/factory/sessions/{session_id}/tokens", ("PUT",)): (
        "desktop main registers its capability hashes using the loopback bearer for an existing "
        "hosted launch in this store; adding an inference hash also requires the window proof"
    ),
    ("/api/v1/factory/sessions/{session_id}/stop", ("POST",)): (
        "MindsHub mode only: the desktop answers it 404, and the write itself checks that the signed-in person is the "
        "agent's author, its project's owner or an organization admin (cloud_stops._stoppable)"
    ),
    ("/api/v1/factory/sessions/{session_id}/tokens", ("DELETE",)): (
        "desktop main revokes the session's capabilities when its process exits"
    ),
    ("/api/v1/factory/agent-view", ("POST",)): (
        "desktop main posts each poll of Claude Code's agent list every 5 seconds, with no window gesture, "
        "using the loopback bearer; the route records what the list shows (a trust prompt, missing hooks, "
        "turns and waits) and approves nothing, since each ask it opens, closes or sends back is answered "
        "in the Terminal"
    ),
    ("/api/v1/factory/agents/stop", ("POST",)): DESKTOP_MAIN_LAUNCH,
    ("/api/v1/factory/agents/stop-all", ("POST",)): DESKTOP_MAIN_LAUNCH,
    ("/api/v1/factory/agents/stop-ready", ("POST",)): DESKTOP_MAIN_LAUNCH,
    ("/api/v1/factory/agents/stop-observation", ("POST",)): DESKTOP_MAIN_LAUNCH,
    ("/api/v1/factory/launches/go", ("POST",)): DESKTOP_MAIN_LAUNCH,
    ("/api/v1/factory/launches/repair-mcp-shim", ("POST",)): DESKTOP_MAIN_LAUNCH,
    ("/api/v1/factory/hosted-tabs/{session_id}/visibility", ("PUT",)): DESKTOP_MAIN_LAUNCH,
    ("/api/v1/factory/launches/{session_id}/failed", ("POST",)): DESKTOP_MAIN_LAUNCH,
    ("/api/v1/factory/hosted-tabs/{session_id}", ("PUT",)): DESKTOP_MAIN_LAUNCH,
    ("/api/v1/factory/hosted-tabs/{session_id}/exit", ("POST",)): DESKTOP_MAIN_LAUNCH,
    ("/api/v1/factory/hosted-tabs/{session_id}/relaunch", ("POST",)): DESKTOP_MAIN_LAUNCH,
    ("/api/v1/factory/hosted-tabs/{session_id}/reopen", ("POST",)): DESKTOP_MAIN_LAUNCH,
    ("/api/v1/factory/sessions/{session_id}/end", ("POST",)): DESKTOP_MAIN_LAUNCH,
    # Artifacts.
    ("/api/v1/artifacts/workspace/{project_ref}/{artifact_id}/comments-access", ("POST",)): ORG_TENANCY_ONLY,
    ("/api/v1/artifacts/shared-preview", ("POST",)): ORG_TENANCY_ONLY,
    ("/api/v1/artifacts/live-app-share", ("POST",)): SIGNED_IN_ONLY,
    ("/api/v1/artifacts/live-app-share/{share_id}", ("DELETE",)): SIGNED_IN_ONLY,
    ("/api/v1/artifacts/live-app-duplicate", ("POST",)): SIGNED_IN_ONLY,
    ("/api/v1/content-reports/", ("POST",)): ORG_TENANCY_ONLY,
    ("/api/v1/content-reports/artifact", ("POST",)): ORG_TENANCY_ONLY,
    # A member's custom MCP servers on the web: org tenancy only, where auth holds the sign-in.
    ("/api/v1/connectors/custom-mcp/connect", ("POST",)): ORG_TENANCY_ONLY,
    ("/api/v1/connectors/custom-mcp/finish", ("POST",)): ORG_TENANCY_ONLY,
    ("/api/v1/connectors/custom-mcp/connections/{name}", ("DELETE",)): ORG_TENANCY_ONLY,
    ("/api/v1/connectors/custom-mcp/connections/{name}/reconnect", ("POST",)): ORG_TENANCY_ONLY,
    ("/api/v1/connectors/custom-mcp/connections/{name}/tools", ("PUT",)): ORG_TENANCY_ONLY,
    # A built-in connector's web sign-in, finished in the member's own session.
    ("/api/v1/connectors/oauth/finish", ("POST",)): ORG_TENANCY_ONLY,
    # The browser: on the web only, where it is the browser router's.
    ("/api/v1/browse/provision", ("POST",)): ORG_TENANCY_ONLY,
    ("/api/v1/browse/embed", ("POST",)): ORG_TENANCY_ONLY,
    ("/api/v1/browse/open", ("POST",)): ORG_TENANCY_ONLY,
    ("/api/v1/browse/logins", ("DELETE",)): ORG_TENANCY_ONLY,
    ("/api/v1/browse/browsers", ("POST",)): ORG_TENANCY_ONLY,
    ("/api/v1/browse/tabs/switch", ("POST",)): ORG_TENANCY_ONLY,
    ("/api/v1/browse/tabs/close", ("POST",)): ORG_TENANCY_ONLY,
    ("/api/v1/browse/close", ("POST",)): ORG_TENANCY_ONLY,
    ("/api/v1/browse/decisions", ("POST",)): CALLER_WITHOUT_THE_PROOF,
    # Messaging channels.
    ("/api/v1/channels/{channel_type}/reload", ("POST",)): CHANGES_NOTHING,
    ("/api/v1/channels/{channel_type}/test-connection", ("POST",)): CHANGES_NOTHING,
    ("/api/v1/channels/discord/interactions", ("POST",)): CALLER_WITHOUT_THE_PROOF,
    ("/api/v1/channels/slack/events", ("POST",)): CALLER_WITHOUT_THE_PROOF,
    ("/api/v1/channels/telegram/webhook", ("POST",)): CALLER_WITHOUT_THE_PROOF,
    ("/api/v1/channels/whatsapp/webhook", ("GET", "POST")): CALLER_WITHOUT_THE_PROOF,
    # Writes the sent blocks as Markdown and HTML for the person's clipboard;
    # nothing is stored. A POST only because the blocks ride in the body.
    ("/api/v1/docs/{project_ref}/{artifact_id}/clipboard", ("POST",)): CHANGES_NOTHING,
    # Projects and their files.
    # Project sharing (ENG-4943): MindsHub mode only, for a signed-in person.
    ("/api/v1/projects/{project_id}/sharing", ("PUT",)): SIGNED_IN_ONLY,
    ("/api/v1/projects/{project_id}/sharing/notice/dismiss", ("POST",)): SIGNED_IN_ONLY,
    # The person's default project for new tasks (ENG-5823): MindsHub mode
    # only, and only a private project of their own.
    ("/api/v1/projects/{project_id}/default", ("PUT",)): SIGNED_IN_ONLY,
    ("/api/v1/projects/{project_id}/artifacts/{slug}/remove", ("POST",)): SIGNED_IN_ONLY,
    # Notices: reading the inbox off. Nothing the agent does waits on one.
    ("/api/v1/notices/read-all", ("POST",)): "marks the person's notices read; no gate reads a notice's state",
    ("/api/v1/notices/{notice_id}/read", ("POST",)): "marks one of the person's notices read; no gate reads it",
    # Connectors.
    ("/api/v1/connectors/connections/{engine}/{name}/picked-files", ("PATCH",)): RECORDS_A_PROVIDER_GRANT,
    ("/api/v1/connectors/custom", ("POST",)): ORG_TENANCY_ONLY,
    ("/api/v1/connectors/custom-connections/{connection_id}", ("DELETE",)): ORG_TENANCY_ONLY,
    ("/api/v1/connectors/connections/custom_mcp/check-url", ("POST",)): CHANGES_NOTHING,
    ("/api/v1/connectors/connections/tool-context", ("POST",)): CHANGES_NOTHING,
    ("/api/v1/connectors/datasources/", ("POST",)): ORG_TENANCY_ONLY,
    ("/api/v1/connectors/datasources/{connection_id}", ("PATCH",)): ORG_TENANCY_ONLY,
    ("/api/v1/connectors/datasources/{connection_id}", ("DELETE",)): ORG_TENANCY_ONLY,
    ("/api/v1/connectors/datasources/{connection_id}/validation-retry", ("POST",)): ORG_TENANCY_ONLY,
    ("/api/v1/connectors/datasources/{connection_id}/sharing", ("PUT",)): ORG_TENANCY_ONLY,
    ("/api/v1/connectors/notion/search", ("POST",)): CHANGES_NOTHING,
    ("/api/v1/connectors/notion/fetch", ("POST",)): CHANGES_NOTHING,
    ("/api/v1/connectors/oauth/{engine}/picker/session", ("POST",)): CHANGES_NOTHING,
    ("/api/v1/connectors/oauth/{engine}/picker/token", ("POST",)): ORG_TENANCY_ONLY,
    ("/api/v1/connectors/posthog/projects", ("POST",)): CHANGES_NOTHING,
    ("/api/v1/connectors/specs/match", ("POST",)): CHANGES_NOTHING,
    ("/api/v1/connectors/submissions/replaces", ("POST",)): CHANGES_NOTHING,
    # Settings checks: each sends a stored key only to the address saved with it.
    ("/api/v1/settings/validate", ("POST",)): CHANGES_NOTHING,
    ("/api/v1/settings/test-providers", ("POST",)): CHANGES_NOTHING,
    ("/api/v1/settings/test-decision-model", ("POST",)): CHANGES_NOTHING,
    ("/api/v1/settings/test-web-search", ("POST",)): CHANGES_NOTHING,
    ("/api/v1/settings/validate-provider", ("POST",)): CHANGES_NOTHING,
    # Skills: sharing needs a signed-in person. The rest ask for the proof.
    ("/api/v1/skills/{skill_id}/sharing", ("PUT",)): SIGNED_IN_ONLY,
    # The person's account and devices.
    ("/api/v1/hub/deletion-request/", ("POST",)): ORG_TENANCY_ONLY,
    ("/api/v1/hub/workspaces/active", ("PUT",)): (
        "switches the active MindsHub workspace, which also takes the person's MindsHub credential "
        "(X-MindsHub-Authorization); with the bearer token alone the route answers 503 or 403"
    ),
    ("/api/v1/org-branding/appearance", ("PUT",)): (
        "changes the organization's look, which also takes the person's MindsHub sign-in "
        "(X-MindsHub-Authorization); with the bearer token alone the route answers 403"
    ),
    ("/api/v1/push/devices", ("POST",)): ORG_TENANCY_ONLY,
    ("/api/v1/push/devices", ("DELETE",)): ORG_TENANCY_ONLY,
    # Live apps: each needs a signed-in person with an email.
    ("/api/v1/live-apps/availability/{notice_id}/ack", ("POST",)): SIGNED_IN_ONLY,
    ("/api/v1/live-apps/previews", ("POST",)): SIGNED_IN_ONLY,
    ("/api/v1/live-apps/previews/{record_id}/keepalive", ("POST",)): SIGNED_IN_ONLY,
    ("/api/v1/live-apps/previews", ("DELETE",)): SIGNED_IN_ONLY,
    ("/api/v1/live-apps/previews/{record_id}", ("DELETE",)): SIGNED_IN_ONLY,
    # Voice.
    ("/api/v1/voice/session", ("POST",)): ASKS_A_MODEL,
    ("/api/v1/voice/operate", ("POST",)): ASKS_A_MODEL,
    ("/api/v1/voice/v2/plan", ("POST",)): ASKS_A_MODEL,
    ("/api/v1/voice/v2/confirm", ("POST",)): ASKS_A_MODEL,
    ("/api/v1/voice/next", ("POST",)): ASKS_A_MODEL,
    # Earlier apps' voice computer control: a fixed 410.
    ("/api/v1/voice/consult", ("POST",)): CHANGES_NOTHING,
    ("/api/v1/voice/consult/outcome", ("POST",)): CHANGES_NOTHING,
    ("/api/v1/voice/extract", ("POST",)): CHANGES_NOTHING,
    ("/api/v1/voice/v2/{job}", ("POST",)): CHANGES_NOTHING,
    ("/api/v1/decide", ("POST",)): CHANGES_NOTHING,
}


@pytest.fixture(scope="module")
def app() -> FastAPI:
    return create_app()


def _key(*, route: APIRoute | APIWebSocketRoute) -> tuple[str, tuple[str, ...]]:
    path, methods = route_key(route)
    return path, tuple(m for m in methods if m != "HEAD")


@pytest.fixture(scope="module")
def proof_routes(app) -> set[tuple[str, tuple[str, ...]]]:
    return {
        _key(route=route)
        for route in app.routes
        if isinstance(route, (APIRoute, APIWebSocketRoute)) and WindowProof in declared_permissions(route)
    }


def test_no_route_asks_for_the_proof_without_a_written_reason(proof_routes):
    unpinned = sorted(proof_routes - set(WINDOW_PROOF_REASONS))
    assert unpinned == [], (
        "these routes ask for the window proof and have no recorded reason. Add an "
        "entry to WINDOW_PROOF_REASONS saying what an agent could do with the route "
        f"without it: {unpinned}"
    )


def test_no_reason_outlives_its_route(proof_routes):
    stale = sorted(set(WINDOW_PROOF_REASONS) - proof_routes)
    assert stale == [], (
        "these pins name a route that no longer asks for the window proof (or no "
        "longer exists). Declare WindowProof on it again, or delete the entry and "
        f"say why in the same commit: {stale}"
    )


def _write_routes(app: FastAPI) -> dict[tuple[str, tuple[str, ...]], bool]:
    """Each route that takes a method other than GET and HEAD, an
    ``api_route`` with GET among its methods included, and whether it
    declares WindowProof."""
    return {
        _key(route=route): WindowProof in declared_permissions(route)
        for route in app.routes
        if isinstance(route, APIRoute) and route.methods - READ_METHODS
    }


def test_every_code_mode_write_route_asks_for_the_proof(app):
    """Code mode runs a Full access task's work and every terminal with no
    sandbox, and delivers in the person's name, so every route under
    CODE_MODE_PREFIX that takes anything but GET declares WindowProof. The
    exceptions name a caller that holds its own credential and never the
    proof. A new write route lands in WINDOW_PROOF_REASONS, or here with its
    caller."""
    writes = {key: asks for key, asks in _write_routes(app).items() if key[0].startswith(CODE_MODE_PREFIX)}
    unasked = sorted(
        key for key, asks in writes.items() if not asks and key not in CODE_MODE_WRITES_WITHOUT_THE_PROOF
    )
    assert unasked == [], (
        "these Code mode write routes neither declare WindowProof nor name their "
        "caller in CODE_MODE_WRITES_WITHOUT_THE_PROOF. Declare the proof and pin a "
        f"reason, or name the caller that can't send it: {unasked}"
    )
    stale = sorted(key for key in CODE_MODE_WRITES_WITHOUT_THE_PROOF if writes.get(key, True))
    assert stale == [], (
        "these exemptions name a route that no longer exists, takes only GET, or "
        f"now declares WindowProof. Delete the entry: {stale}"
    )


def test_every_write_route_asks_for_the_proof_or_says_why(app):
    """Every write route in the app declares WindowProof or appears with its
    reason in WRITES_WITHOUT_THE_PROOF, CODE_MODE_WRITES_WITHOUT_THE_PROOF or
    the open-by-design pin. A new write route lands in WINDOW_PROOF_REASONS
    when the criterion at the top of this file covers it, and otherwise in
    WRITES_WITHOUT_THE_PROOF with the reason it doesn't."""
    explained = set(WRITES_WITHOUT_THE_PROOF) | set(CODE_MODE_WRITES_WITHOUT_THE_PROOF) | set(OPEN_BY_DESIGN_REASONS)
    unasked = sorted(key for key, asks in _write_routes(app).items() if not asks and key not in explained)
    assert unasked == [], (
        "these write routes neither declare WindowProof nor say why. Declare the "
        "proof and pin a reason in WINDOW_PROOF_REASONS, or add the route to "
        f"WRITES_WITHOUT_THE_PROOF with the reason it needs none: {unasked}"
    )


def test_no_write_without_the_proof_outlives_its_route(app):
    """Each entry names a write route outside Code mode that exists, doesn't
    declare WindowProof and isn't open by design, so a route has one answer."""
    writes = _write_routes(app)
    stale = sorted(
        key
        for key in WRITES_WITHOUT_THE_PROOF
        if writes.get(key, True) or key[0].startswith(CODE_MODE_PREFIX) or key in OPEN_BY_DESIGN_REASONS
    )
    assert stale == [], (
        "these entries name a route that no longer exists, takes only GET, now "
        "declares WindowProof, sits under Code mode or is open by design. Delete "
        f"the entry: {stale}"
    )


def test_the_growth_check_counts_the_routes_this_pin_holds(proof_routes):
    """scripts/check_window_proof_growth.py fails a change that adds more proof
    routes than one change should, a tripwire for a bulk change. It counts this
    file's WINDOW_PROOF_REASONS without importing it, so the count it reads must
    be the number of proof routes, which
    test_no_route_asks_for_the_proof_without_a_written_reason and
    test_no_reason_outlives_its_route hold equal to the pin."""
    from pathlib import Path

    from scripts.check_window_proof_growth import count_pinned_routes

    assert count_pinned_routes(Path(__file__).read_text(encoding="utf-8")) == len(proof_routes)
