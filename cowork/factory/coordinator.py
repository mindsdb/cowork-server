"""The Cowork project's coordinator: its launch name, its start line, and the panel's read.

Each user runs at most one coordinator per Cowork project. It starts on the
user's go: a click on Start or on the panel's start card, or entering Factory
or picking a project in the desktop, each recorded with go_by "click". With
no click, the desktop starts a new one only on a MindsHub pick. It
answers the user in its panel, reads the project's agents and work items, and
proposes agents for the user to start. It starts nothing itself and works on
no work item.
"""

import re
import unicodedata

from pydantic import AwareDatetime, BaseModel, Field
from sqlalchemy import or_
from sqlmodel import Session, col, select

from cowork.factory.ask_records import proposal_of
from cowork.factory.contract import HostedHarness, LaunchMode
from cowork.factory.coordinator_lifecycle import LifecycleCard, current_launch, left_stopped, read_card
from cowork.factory.events import SessionLaunchingData
from cowork.factory.mail import user_mail_in_transaction
from cowork.factory.models import AskRow, FactoryEventRow, FactoryHostedTab, FactorySessionRow, PageVersionRow
from cowork.factory.send_record_contracts import COORDINATOR_PREPARE_LINE, COORDINATOR_SUGGEST_LINE
from cowork.factory.session_launches import agent_names, coordinator_launch_in_transaction, hosted_launch_mode
from cowork.factory.session_rows import read_session_row_in_transaction
from cowork.factory.session_state import SessionState
from cowork.factory.work_item_contracts import FlowAgent
from cowork.factory.work_item_repositories import local_project_in_transaction
from cowork.factory.work_items import WorkItemNotFound, get_work_item_in_transaction
from cowork.factory.write_path import read_transaction
from cowork.services.projects import display_label

COORDINATOR_NAME_PREFIX = "coord-"
#: The longest project part of a coordinator's name, so a long project label
#: still makes a name that fits a tab.
_NAME_PART_CHARS = 64
#: How many replies, and how many started agents, the panel's read returns at
#: most: the newest of each.
PANEL_LIST_LIMIT = 100


class CoordinatorProject(BaseModel):
    """The Cowork project a coordinator runs for."""

    #: The project's canonical UUID string, as work items and asks store it.
    project_id: str
    #: The project's display label, as the user reads it.
    label: str
    #: The coordinator's launch name, such as ``coord-my-project``.
    name: str


class CoordinatorStartedFrom(BaseModel):
    """The old coordinator's resume page and the version a Replace started its successor from
    (``coordinator_successors.confirm_replacement_spawn``). Mirrored in cowork's src/shared/factory-contract.ts."""

    page_id: str
    version: int
    #: The old coordinator's name, which wrote that version.
    writer_name: str
    written_at: AwareDatetime


class FactoryCoordinatorSession(BaseModel):
    """The project's coordinator (``project_coordinator_launch``). Mirrored in cowork's
    src/shared/factory-contract.ts."""

    session_id: str
    name: str
    #: ``stopped`` after the user's Stop, which keeps the launch open, and ``failed`` after its process exited
    #: while Cowork ran. Either way a relaunch with intent ``resume`` brings it back on its own conversation.
    state: SessionState
    launched_at: AwareDatetime
    #: The newest launch's seq, which a relaunch names in ``X-Cowork-Launch-Seq``, as the Agents row's does.
    launch_seq: int
    #: The hosted harness it runs on: the coordinator starts only in a hosted tab.
    harness: HostedHarness
    #: The saved Claude payer a resumed tab will use; Codex has no Claude payer.
    launch_mode: LaunchMode | None = None
    #: True while the coordinator is ``stopped`` and the user closed this stop's Restart card with Leave it
    #: stopped, so the desktop leaves it stopped on entering Factory or picking the project. False in any other state.
    left_stopped: bool = False
    #: The note a Replace started this coordinator from, for the panel's first line and its Open note; None for a
    #: coordinator nobody replaced into its place.
    started_from: CoordinatorStartedFrom | None = Field(default=None, exclude_if=lambda value: value is None)


class FactoryCoordinatorReply(BaseModel):
    """A message the coordinator sent the user with ``mail_send(to="user")``, in the coordinator's words.
    Mirrored in cowork's src/shared/factory-contract.ts."""

    id: str
    #: The sending coordinator's name, as Agents shows it.
    sender: str
    subject: str
    body: str
    sent_at: AwareDatetime


class FactoryCoordinatorStart(BaseModel):
    """An agent the user started from one of the project's coordinator proposals, for the panel's start line.
    Mirrored in cowork's src/shared/factory-contract.ts."""

    #: The proposal's ask.
    ask_id: str
    flow_agent: FlowAgent
    work_item_id: str
    work_item_title: str
    #: When the user's go launched it.
    started_at: AwareDatetime


class FactoryCoordinator(BaseModel):
    """The panel's read: the project's coordinator name, its running session if any, its replies and the agents
    the user started from its proposals. Mirrored in cowork's src/shared/factory-contract.ts."""

    project_id: str
    name: str
    coordinator: FactoryCoordinatorSession | None
    lifecycle: LifecycleCard | None = None
    #: Oldest first: the newest ``PANEL_LIST_LIMIT`` of them, from this coordinator and any earlier one.
    replies: list[FactoryCoordinatorReply]
    #: Oldest first: the newest ``PANEL_LIST_LIMIT`` agents started from this project's coordinator proposals,
    #: an earlier coordinator's included.
    started: list[FactoryCoordinatorStart]


def _replies(*, session: Session, owner: str, project: CoordinatorProject) -> list[FactoryCoordinatorReply]:
    mail = user_mail_in_transaction(
        session=session, user_id=owner, project_id=project.project_id, limit=PANEL_LIST_LIMIT,
    )
    senders = {row.from_session for row in mail if row.from_session is not None}
    names = agent_names(session=session, user_id=owner, project_id=project.project_id, session_ids=senders)
    return [
        FactoryCoordinatorReply(
            # Only a coordinator sends the user mail, so a sender with no name
            # yet is the project's coordinator.
            id=row.id, sender=names.get(row.from_session or "", project.name), subject=row.subject,
            body=row.body, sent_at=row.created_at,
        )
        for row in mail
    ]


def _started(*, session: Session, owner: str, project: CoordinatorProject) -> list[FactoryCoordinatorStart]:
    """The agents a go launched from a coordinator's ``session_propose`` asks: a first agent's go on the proposal
    itself, or a later agent's go on the hand-off that the proposal's card started. A failed launch clears the
    go's ``launch_session_id``, so it lists only once a launch holds the go."""
    # SQLite sorts NULL last in a descending order and PostgreSQL first, so the order names it: an unused go never
    # takes one of the list's places.
    rows = session.exec(select(AskRow).where(
        AskRow.user_id == owner, AskRow.project_id == project.project_id, AskRow.kind == "next_agent",
        col(AskRow.launch_session_id).is_not(None), col(AskRow.work_item_id).is_not(None),
        or_(col(AskRow.proposal)["proposed_by_session_id"].as_string().is_not(None),
            col(AskRow.go_proposal_ask_id).is_not(None)),
    ).order_by(col(AskRow.go_used_at).desc().nulls_last(), col(AskRow.ask_id).desc()).limit(PANEL_LIST_LIMIT))
    started = []
    for row in rows:
        proposal = proposal_of(row=row)
        if row.go_used_at is None or row.work_item_id is None or proposal is None:
            continue
        try:
            item = get_work_item_in_transaction(session=session, owner_user_id=owner, work_item_id=row.work_item_id)
        except WorkItemNotFound:
            continue
        started.append(FactoryCoordinatorStart(
            ask_id=row.go_proposal_ask_id or row.ask_id, flow_agent=proposal.flow_agent, work_item_id=item.id,
            work_item_title=item.title, started_at=row.go_used_at,
        ))
    return list(reversed(started))


def _name_part(*, text: str) -> str:
    # NFKD splits an accented letter into its base letter and its accent, which is dropped.
    folded = "".join(char for char in unicodedata.normalize("NFKD", text) if not unicodedata.combining(char))
    hyphenated = re.sub(r"[^a-z0-9._]+", "-", folded.casefold())
    return hyphenated.strip("-.")[:_NAME_PART_CHARS].rstrip("-.")


def coordinator_name(*, label: str, slug: str) -> str:
    """``coord-`` and the project's label, with its accents folded, lowercased, and one hyphen for each run of
    whitespace, punctuation or any other character than ``a-z``, ``0-9``, ``.`` and ``_``.

    A label with no usable characters falls back to the project's slug.
    """
    return COORDINATOR_NAME_PREFIX + (_name_part(text=label) or _name_part(text=slug) or "project")


#: The words the start line uses for the short id in each typed line.
_SHORT_ID_WORDS = "<short id>"


def coordinator_start_line(*, label: str) -> str:
    """The coordinator's first prompt, which names its project, its tools, the project pages it keeps, and what the
    two typed lines of new work ask (``send_record_contracts.COORDINATOR_PREPARE_LINE`` and
    ``COORDINATOR_SUGGEST_LINE``). On either line, and in its first turn, it first suggests for each other unstarted
    work item and open to-do that has no suggestion, since no line reached it for one added while it was down. A
    resumed coordinator keeps its conversation and this line with it, so its next typed line runs the sweep.

    No Factory skill reaches a Codex tab (``factory_skills_reach``), so the line itself carries the project pages'
    rules for a Codex tab coordinator, and names no skill.
    """
    project = " ".join(label.split())
    prepare = COORDINATOR_PREPARE_LINE.format(short_id=_SHORT_ID_WORDS)
    suggest = COORDINATOR_SUGGEST_LINE.format(short_id=_SHORT_ID_WORDS)
    return (
        f'You are the coordinator for the Cowork project "{project}". Answer the user\'s questions about '
        "this project's agents and work items. Read them with session_list, work_item_list and work_item_get. "
        "Read linked Linear tickets with linear_issue_get. When a Linear tool's refusal gives setup steps, "
        "tell the user those steps and wait for the project's Linear setup before retrying. "
        "When an agent should start on a work item, propose it with session_propose, and the user decides "
        "whether to start it. A new work item already has its first agent's card, so propose none there. "
        "When a work item's kind or priority should change, or work items should be split or "
        "combined, propose it with work_item_propose, and the user decides which changes to apply. When the user "
        "asks you for new work, add it as a work item with work_item_create, then store your suggestion for it with "
        "work_item_suggest, also when the user calls it a to-do, a task or a follow-up. When you find new work yourself, "
        "ask the user with ask_user whether to add the work item, never only in your reply, and "
        "add it only after the user says yes. Apart from that, start and change nothing yourself. You keep the project's State, Log and Context pages: read "
        "them with library_read as project:state, project:log and project:context. At hand-off, read the agent's "
        "latest_findings_page_id from session_list with library_read when available. Add one Log entry with "
        "library_write and kind log for each close, drop, reopen or hand-off, and check work_item_list's done and "
        "dropped work items against the Log. Keep Context's Repositories section equal to work_item_list's "
        "project.repositories, and never write the README. "
        f'When the user types "{prepare}", the user just created that work item: read it with work_item_get, add '
        "what you know about it to its description with work_item_note_append, and store your suggestion with "
        "work_item_suggest, with the repositories its work needs from work_item_get's project_repositories: read "
        "its linked ticket, its Start text and the project's Context, pick the fewest repositories the work changes, "
        "and say which you read in repositories_from. Give as the reason one plain sentence on what the work changes, "
        "since its card shows it as what Plan will do. "
        f'When the user types "{suggest}", the user just added that to-do: read it with '
        "work_item_get and store your suggestion with work_item_suggest, with its repositories and its reason as for "
        "a work item. Each line names the item by its short id, "
        "the first eight characters of the id work_item_list gives, and neither asks you to start anything. "
        "On either line, first store a suggestion with work_item_suggest for every other unstarted work item and open "
        "to-do of this project that has none, then answer the line, so one added while you were stopped or not running "
        "gets one. "
        "In this first turn, store a suggestion with work_item_suggest for every unstarted work item and open to-do of "
        "this project that has none: work_item_list with state draft and limit 200 lists both, with suggested false "
        "for one with no suggestion."
    )


def coordinator_project(*, session: Session, project_id: str) -> CoordinatorProject:
    """Read the project in the caller's transaction. Raises ``WorkItemProjectNotFound``."""
    project = local_project_in_transaction(session=session, project_id=project_id)
    label = display_label(project)
    return CoordinatorProject(
        project_id=str(project.id), label=label, name=coordinator_name(label=label, slug=project.name),
    )


def project_coordinator_launch(*, session: Session, owner: str, project_id: str) -> FactoryEventRow | None:
    """The project's one coordinator, read in the caller's transaction: the open or Stopped one, a Stopped one past
    its process included (``coordinator_lifecycle.current_launch``), or else one whose process failed while Cowork
    ran and that still offers Resume (``session_launches.coordinator_launch_in_transaction``). The panel shows it,
    and a coordinator proposal's go refuses to start a second beside it."""
    return (current_launch(session=session, owner=owner, project_id=project_id)
            or coordinator_launch_in_transaction(session=session, user_id=owner, project_id=project_id))


def _started_from(*, session: Session, owner: str, project_id: str, session_id: str) -> CoordinatorStartedFrom | None:
    """The note version the confirmed Replace that launched ``session_id`` started it from."""
    claim = session.exec(select(AskRow).where(
        AskRow.user_id == owner, AskRow.project_id == project_id, AskRow.launch_session_id == session_id,
        col(AskRow.go_used_at).is_not(None),
        col(AskRow.note_continuation)["replacement_ask_id"].as_string().is_not(None),
    ).limit(1)).first()
    binding = claim.note_continuation if claim else None
    if not binding or not binding.get("note_page_id") or not binding.get("note_version"):
        return None
    version = session.get(PageVersionRow, (binding["note_page_id"], binding["note_version"]))
    predecessor = session.get(FactorySessionRow, binding["target_session_id"])
    if version is None or predecessor is None:
        return None
    return CoordinatorStartedFrom(page_id=version.page_id, version=version.version,
                                  writer_name=predecessor.projection["name"], written_at=version.created_at)


def read_coordinator(*, db_uri: str, owner: str, project_id: str) -> FactoryCoordinator:
    """The project's coordinator name, the owner's coordinator there (``FactoryCoordinatorSession`` says which), its
    lifecycle card, its replies and the agents started from its proposals, from one snapshot."""
    with read_transaction(db_uri=db_uri) as session:
        project = coordinator_project(session=session, project_id=project_id)
        replies = _replies(session=session, owner=owner, project=project)
        started = _started(session=session, owner=owner, project=project)
        launch = project_coordinator_launch(session=session, owner=owner, project_id=project.project_id)
        if launch is None or launch.session_id is None:
            return FactoryCoordinator(
                project_id=project.project_id, name=project.name, coordinator=None, replies=replies, started=started,
            )
        row = read_session_row_in_transaction(
            session=session, user_id=owner, project_id=project.project_id, session_id=launch.session_id,
        )
        tab = session.get(FactoryHostedTab, launch.session_id)
        launch_mode = hosted_launch_mode(launch=launch, tab=tab)
        card = read_card(session=session, owner=owner, project_id=project.project_id, session_id=launch.session_id)
        record = session.get(FactorySessionRow, launch.session_id)
        stayed_stopped = record is not None and left_stopped(session, record)
        started_from = _started_from(session=session, owner=owner, project_id=project.project_id,
                                     session_id=launch.session_id)
    # The go check refuses a session ID that launched before, and its launch
    # event writes the agent's row in the same write, so the row is there.
    # Should a store lack it, the panel answers from the launch alone.
    running = FactoryCoordinatorSession(
        session_id=launch.session_id,
        name=row.name if row is not None else SessionLaunchingData.model_validate(launch.data).name,
        state=row.state if row is not None else "starting",
        launched_at=launch.at,
        launch_seq=launch.seq,
        harness=launch.harness,
        launch_mode=launch_mode,
        left_stopped=stayed_stopped,
        started_from=started_from,
    )
    return FactoryCoordinator(
        project_id=project.project_id, name=project.name, coordinator=running, lifecycle=card, replies=replies, started=started,
    )
