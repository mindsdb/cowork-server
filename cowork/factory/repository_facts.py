"""Check the command a repository fact cites, and keep where each saved fact came from."""

import json
import logging
from datetime import UTC, datetime
from hashlib import sha256
from typing import Literal, NamedTuple, Self
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator
from sqlmodel import Session, col, select
from sqlmodel.sql.expression import Select

from cowork.factory.ask_answers import AskError
from cowork.factory.ask_records import RuleItem
from cowork.factory.claude_permission_grants import displayable_tool_command
from cowork.factory.launch_memory import memory_project_path
from cowork.factory.memory_versions import _head, entry_texts, publish_rule_slots, read_slot, stage_removal
from cowork.factory.models import (
    AskRow, FactoryEventRow, FactorySessionRow, FactoryWorkItemRow, MemoryRepositoryFact, MemorySlotVersion,
    PageBlobRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.repository_memory import repository_tier_keys, tier_of
from cowork.factory.shell_commands import can_hide_a_failure, unwrapped_command
from cowork.factory.watched_files import REPOSITORY_KEY_PREFIX
from cowork.factory.work_item_contracts import work_item_row_id
from cowork.factory.write_path import read_transaction, write_transaction, writer_lock

logger = logging.getLogger(__name__)

#: What an agent can cite instead when its evidence can't stand. Each refusal carries one.
FOREGROUND_HINT = "rerun the command in the foreground and cite that call"
REDACTED_HINT = (
    "Cowork hides that command because it carries a credential; rerun the command in the foreground without the "
    "credential and cite that call"
)
FINISHED_CALL_HINT = "cite a command that ran to the end and passed"
LATE_CALL_HINT = "rerun the command and cite it"
ITEM_ID_HINT = "cite the exact command you ran"
COMMAND_TEXT_HINT = (
    "cite the command exactly as one call ran it, including any cd prefix; if that call chained it with ;, | or "
    "||, run the command on its own first"
)
LAST_RUN_FAILED_HINT = "the last run of this command failed; cite it after a run that passes"
ON_ITS_OWN_HINT = "run the command on its own and cite that run"
OPEN_TURN_HINT = "propose the fact before your turn ends"
_LATE_FLAGS = ("after_process_exit", "after_conversation_end", "after_turn_end")
_SOURCES = {"claude_code": "hook", "codex_engine": "engine"}


def normalized_fact(text: str) -> str:
    """A fact's text with its runs of white space as single spaces, as duplicates and fact ids compare it."""
    return " ".join(text.split())


def fact_id(text: str) -> str:
    """The SHA-256 of a fact's normalized text, in hex: its id in the Memories list and its source's key."""
    return sha256(normalized_fact(text).encode("utf-8")).hexdigest()


class Evidence(NamedTuple):
    event: FactoryEventRow
    #: The command as Cowork shows it.
    command: str


class EvidenceMissing(NamedTuple):
    #: What the agent can cite instead.
    hint: str


def _ran_in_background(*, data: dict) -> bool:
    tool_input = data.get("input")
    if data.get("background") is True or (isinstance(tool_input, dict) and tool_input.get("run_in_background") is True):
        return True
    output = data.get("output")
    try:
        response = json.loads(output) if isinstance(output, str) else None
    except ValueError:
        # A long output is cut at 8 KiB; the hook marked a background call before the cut.
        return False
    return isinstance(response, dict) and bool(response.get("backgroundTaskId"))


def _newest_run(*, db: Session, calls: Select, tool_name: str, command: str) -> FactoryEventRow | None:
    """The newest of ``calls`` that ran ``command`` exactly, as the event stores it."""
    return db.exec(calls.where(
        col(FactoryEventRow.data)["tool_name"].as_string() == tool_name,
        col(FactoryEventRow.data)[("input", "command")].as_string() == command,
    ).order_by(col(FactoryEventRow.seq).desc()).limit(1)).first()


def _hook_call_refusal(*, data: dict, newest_run: bool) -> EvidenceMissing | None:
    """Why a Claude Code Bash call can't stand, or None. A cited command is its newest run, and a failed one asks
    for a passing run."""
    if data.get("interrupted"):
        return EvidenceMissing(FINISHED_CALL_HINT)
    if data.get("success") is not True:
        return EvidenceMissing(LAST_RUN_FAILED_HINT if newest_run else FINISHED_CALL_HINT)
    if any(data.get(flag) for flag in _LATE_FLAGS):
        return EvidenceMissing(LATE_CALL_HINT)
    if _ran_in_background(data=data):
        return EvidenceMissing(FOREGROUND_HINT)
    return None


def find_evidence(*, db: Session, harness: str, session_events: Select, evidence: str) -> Evidence | EvidenceMissing:
    """The caller's own successful foreground command among ``session_events``, its launch's events, that
    ``evidence`` names.

    Either harness cites the exact command, and the newest run of that
    command stands only if it passed: Codex's must have exited 0, and Claude
    Code's must have run to the end in the foreground before the turn ended.
    Claude Code may cite the Bash call's tool use id instead, though its
    model never sees one. Either command must keep its own exit code
    (``can_hide_a_failure``).
    """
    calls = session_events.where(FactoryEventRow.kind == "tool.used", FactoryEventRow.source == _SOURCES.get(harness))
    if harness == "codex_engine":
        # The engine stores the command without the shell wrapper it ran in.
        wanted = unwrapped_command(evidence)
        if displayable_tool_command(wanted) is None:
            return EvidenceMissing(REDACTED_HINT)
        row = _newest_run(db=db, calls=calls, tool_name="command", command=wanted)
        if row is None:
            cited_an_id = db.exec(calls.where(
                col(FactoryEventRow.data)["tool_use_id"].as_string() == evidence).limit(1)).first() is not None
            return EvidenceMissing(ITEM_ID_HINT if cited_an_id else COMMAND_TEXT_HINT)
        if row.data.get("success") is not True or row.data.get("exit_code") != 0:
            return EvidenceMissing(LAST_RUN_FAILED_HINT)
        command = wanted
    else:
        by_id = db.exec(calls.where(FactoryEventRow.source_event_id == evidence).limit(1)).first()
        if by_id is not None:
            if by_id.data.get("tool_name") != "Bash":
                return EvidenceMissing(COMMAND_TEXT_HINT)
            row = by_id
        else:
            # The hook stores the command as Claude Code ran it, so only the surrounding space is dropped.
            wanted = evidence.strip()
            if displayable_tool_command(wanted) is None:
                return EvidenceMissing(REDACTED_HINT)
            row = _newest_run(db=db, calls=calls, tool_name="Bash", command=wanted)
            if row is None:
                return EvidenceMissing(COMMAND_TEXT_HINT)
        refusal = _hook_call_refusal(data=row.data, newest_run=by_id is None)
        if refusal is not None:
            return refusal
        tool_input = row.data.get("input")
        command = tool_input.get("command") if isinstance(tool_input, dict) else None
        if displayable_tool_command(command) is None:
            return EvidenceMissing(REDACTED_HINT)
    if can_hide_a_failure(command):
        return EvidenceMissing(ON_ITS_OWN_HINT)
    return Evidence(event=row, command=command)


def refresh_fact_date(*, session: Session, key: str, text: str, at: datetime) -> None:
    """A duplicate proposal moves the saved fact's date forward. A fact added outside Cowork has no source to move."""
    source = session.get(MemoryRepositoryFact, (key, fact_id(text)))
    if source is not None:
        source.at = at
        session.add(source)


def save_fact_source(*, session: Session, key: str, item: RuleItem, saved_by: Literal["card", "automatically"],
                     session_id: str | None, work_item_id: str | None, harness: str | None, at: datetime) -> None:
    """Keep where a saved fact or project lesson came from, saved on a card or by Autopilot. A fact keeps a copy of its evidence
    event when that event remains."""
    event = session.get(FactoryEventRow, item.evidence_seq) if item.evidence_seq is not None else None
    if event is not None and (event.session_id != session_id or event.kind != "tool.used"):
        event = None
    agent = session.get(FactorySessionRow, session_id) if session_id else None
    if event is not None:
        source = event.source
    elif item.scope == "repository":
        source = _SOURCES.get(harness or "")
    else:
        # A lesson cites no command.
        source = None
    session.merge(MemoryRepositoryFact(
        project_key=key, text_hash=fact_id(item.text), saved_by=saved_by,
        agent=agent.projection.get("name") if agent is not None else None,
        work_item_id=work_item_id, session_id=session_id, at=at, command=item.command,
        tool_use_id=event.data.get("tool_use_id") if event is not None else None,
        source=source,
        evidence=dict(event.data) if event is not None else None,
    ))


class RepositoryFactSource(BaseModel):
    """Where a fact came from. A fact added outside Cowork has ``saved_by`` ``outside`` and, once Cowork has
    recorded the edit, the time of the first version that held it."""

    agent: str | None = None
    work_item_id: str | None = None
    work_item_title: str | None = None
    session_id: str | None = None
    at: AwareDatetime | None = None
    command: str | None = None
    saved_by: Literal["card", "automatically", "outside"]


class RepositoryFact(BaseModel):
    #: ``fact_id`` of the fact's text.
    id: str
    text: str
    source: RepositoryFactSource


class RepositoryFacts(BaseModel):
    #: The tier's host and repository path, such as ``github.com/mindsdb/cowork-server``.
    key: str
    name: str
    #: The newest version Cowork recorded of the tier's ``lessons.md``, or null when it recorded none.
    version: int | None
    facts: list[RepositoryFact]


class ProjectLessons(BaseModel):
    """The lessons in one project's ``lessons.md`` that Cowork saved with a source, on a card or by Autopilot, each
    in a fact's shape."""

    project_id: str
    #: The newest version Cowork recorded of the project's ``lessons.md``.
    version: int | None
    lessons: list[RepositoryFact]


class RepositoryFactList(BaseModel):
    repositories: list[RepositoryFacts]
    projects: list[ProjectLessons]


class RepositoryFactRemoval(BaseModel):
    """One fact by its repository's ``key``, or one project lesson by its ``project_id``."""

    model_config = ConfigDict(strict=True, extra="forbid")

    key: str | None = Field(default=None, min_length=1, max_length=512)
    project_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
    fact_id: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _one_tier(self) -> Self:
        if (self.key is None) == (self.project_id is None):
            raise ValueError("Name either a repository's key or a project's id")
        return self


class RepositoryFactRemoved(BaseModel):
    #: The version of the tier's ``lessons.md`` without the fact.
    version: int


def _first_held(*, session: Session, key: str) -> dict[str, datetime]:
    """When the earliest recorded version of a tier's facts that holds each fact was made, by ``fact_id``. An
    outside edit is recorded as a version too, so a line added outside Cowork has a time."""
    first: dict[str, datetime] = {}
    for version in session.exec(select(MemorySlotVersion).where(
            MemorySlotVersion.project_key == key, MemorySlotVersion.slot == "lessons",
    ).order_by(col(MemorySlotVersion.version))):
        body = session.get_one(PageBlobRow, version.sha256).body.decode("utf-8", errors="replace")
        for text in entry_texts(markdown=body, slot="lessons"):
            first.setdefault(fact_id(text), version.created_at)
    return first


def _source(*, session: Session, owner: str, row: MemoryRepositoryFact | None,
            added_at: datetime | None) -> RepositoryFactSource:
    if row is None:
        return RepositoryFactSource(saved_by="outside", at=added_at)
    title = None
    if row.work_item_id and (row_id := work_item_row_id(work_item_id=row.work_item_id)) is not None:
        item = session.get(FactoryWorkItemRow, row_id)
        title = item.title if item is not None and item.owner_user_id == owner else None
    return RepositoryFactSource(
        agent=row.agent, work_item_id=row.work_item_id, work_item_title=title, session_id=row.session_id, at=row.at,
        command=row.command, saved_by="automatically" if row.saved_by == "automatically" else "card",
    )


def list_repository_facts(*, db_uri: str, owner: str) -> RepositoryFactList:
    """Every repository tier under the memory root with a ``lessons.md``, and each fact it holds once. Then each
    project whose ``lessons.md`` still holds a lesson saved with a source, and those lessons once."""
    repositories = []
    projects = []
    with read_transaction(db_uri=db_uri) as db:
        for key in repository_tier_keys():
            tier = tier_of(key=key)
            assert tier is not None
            try:
                markdown, version = read_slot(session=db, key=key, slot="lessons")
            except AskError as error:
                logger.warning("Could not read a repository's facts", extra={"reason": error.body["detail"]})
                continue
            sources = {row.text_hash: row for row in db.exec(
                select(MemoryRepositoryFact).where(MemoryRepositoryFact.project_key == key))}
            first_held = _first_held(session=db, key=key)
            facts = {}
            for text in entry_texts(markdown=markdown, slot="lessons"):
                identity = fact_id(text)
                facts.setdefault(identity, RepositoryFact(id=identity, text=text, source=_source(
                    session=db, owner=owner, row=sources.get(identity), added_at=first_held.get(identity))))
            repositories.append(RepositoryFacts(key=tier.path, name=tier.name, version=version, facts=list(facts.values())))
        saved = db.exec(select(MemoryRepositoryFact).where(
            ~col(MemoryRepositoryFact.project_key).startswith(REPOSITORY_KEY_PREFIX, autoescape=True),
        ).order_by(MemoryRepositoryFact.project_key)).all()
        by_project: dict[str, dict[str, MemoryRepositoryFact]] = {}
        for row in saved:
            by_project.setdefault(row.project_key, {})[row.text_hash] = row
        for project_id, sources in by_project.items():
            try:
                markdown, version = read_slot(session=db, key=project_id, slot="lessons")
            except AskError as error:
                logger.warning("Could not read a project's lessons", extra={"reason": error.body["detail"]})
                continue
            lessons = {}
            for text in entry_texts(markdown=markdown, slot="lessons"):
                identity = fact_id(text)
                if identity in sources:
                    # A listed lesson always has its source row, so it needs no first-held time.
                    lessons.setdefault(identity, RepositoryFact(id=identity, text=text, source=_source(
                        session=db, owner=owner, row=sources[identity], added_at=None)))
            if lessons:
                projects.append(ProjectLessons(project_id=project_id, version=version, lessons=list(lessons.values())))
    return RepositoryFactList(repositories=repositories, projects=projects)


def remove_repository_fact(*, db_uri: str, owner: str, removal: RepositoryFactRemoval) -> RepositoryFactRemoved:
    """Write a version of the tier's ``lessons.md`` without the fact or lesson. Raises ``AskError``: 404 for an
    unknown repository, project or fact, 409 when the file changed before the new version reached it."""
    if removal.project_id is not None:
        key = removal.project_id
    else:
        assert removal.key is not None
        tier = tier_of(key=REPOSITORY_KEY_PREFIX + removal.key)
        if tier is None or tier.path != removal.key:
            raise AskError(status_code=404, body={"detail": "repository_not_found"})
        key = tier.key
    change_id = f"memory-remove-{uuid4().hex}"
    with writer_lock(db_uri=db_uri):
        with write_transaction(db_uri=db_uri) as db:
            if removal.project_id is not None and memory_project_path(session=db, project_id=key) is None:
                raise AskError(status_code=404, body={"detail": "project_not_found"})
            staged = stage_removal(session=db, key=key, slot="lessons", user_id=owner, change_id=change_id,
                                   at=datetime.now(UTC), removed=lambda text: fact_id(text) == removal.fact_id)
            if staged is None:
                raise AskError(status_code=404, body={"detail": "fact_not_found"})
            version = staged.version
        publish_rule_slots(db_uri=db_uri, ask_id=change_id)
        with write_transaction(db_uri=db_uri) as db:
            # An outside edit that landed first becomes the head instead, and keeps its bytes.
            head = _head(session=db, key=key, slot="lessons")
            if head is None or head.version != version or head.publish_from is not None:
                raise AskError(status_code=409, body={"detail": "memory_slot_changed"})
            if (source := db.get(MemoryRepositoryFact, (key, removal.fact_id))) is not None:
                db.delete(source)
    notifier_for(db_uri=db_uri).publish()
    return RepositoryFactRemoved(version=version)
