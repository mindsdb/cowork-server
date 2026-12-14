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
from cowork.factory.events import NATIVE_SOURCES, ToolUsedData, ran_late
from cowork.factory.launch_memory import memory_project_path
from cowork.factory.memory_versions import _head, entry_texts, publish_rule_slots, read_landed_slot, stage_removal
from cowork.factory.models import (
    AskRow, FactoryEventRow, FactorySessionRow, FactoryWorkItemRow, MemorySource, MemorySlotVersion,
    PageBlobRow,
)
from cowork.factory.notifier import notifier_for
from cowork.factory.repository_memory import repository_tier_keys, tier_of
from cowork.factory.shell_commands import failure_hiding, reads_a_file_only, unwrapped_command
from cowork.factory.watched_files import REPOSITORY_KEY_PREFIX
from cowork.factory.work_item_contracts import canonical_work_item_id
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
#: The hint when the command's own text hides its exit code or can't be read, so a rerun gets the same refusal.
PLAIN_COMMAND_HINT = (
    "running this command again won't help; cite one without $(...), backticks, eval, a leading !, a compound "
    "command such as if or { }, or a shell whose script comes from a variable: write $PWD for $(pwd), and end "
    "find's -exec with + instead of \\;"
)
FILE_READ_HINT = "a file read doesn't count; cite a command that ran a check"
OPEN_TURN_HINT = "propose the fact before your turn ends"
#: Claude Code's tools that print a file's text, as ``reads_a_file_only`` reads a command that does.
_FILE_READ_TOOLS = frozenset({"Read", "Grep"})


def other_folder_failed_hint(folder: str | None) -> str:
    """The hint when the newest run of the cited command in a folder other than the cited run's didn't pass: it
    failed, or Claude Code's didn't run to the end in the foreground. It names that folder, or says Cowork didn't
    record one."""
    where = folder if folder is not None else "a folder Cowork didn't record"
    return (f"the last run of this command in {where} didn't pass; run it in that folder in the foreground until it "
            "passes, or cite a command whose cd prefix names the folder the fact is about")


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


class _Run(NamedTuple):
    """One call of a command: its stored event, and the event's data as ``ToolUsedData`` reads it."""

    event: FactoryEventRow
    data: ToolUsedData


def _ran_in_background(*, data: ToolUsedData) -> bool:
    if data.background or (isinstance(data.input, dict) and data.input.get("run_in_background") is True):
        return True
    try:
        response = json.loads(data.output) if data.output is not None else None
    except ValueError:
        # A long output is cut at 8 KiB; the hook marked a background call before the cut.
        return False
    return isinstance(response, dict) and bool(response.get("backgroundTaskId"))


def _failed(*, harness: str, data: ToolUsedData) -> bool:
    """Whether the call ran and failed: Codex's exited other than 0, and Claude Code's failed or exited non-zero."""
    if harness == "codex_engine":
        return data.success is not True or data.exit_code != 0
    return data.success is not True or data.nonzero_exit


def _runs(*, db: Session, calls: Select, tool_name: str, command: str) -> list[_Run]:
    """Each of ``calls`` that ran ``command`` exactly, as the event stores it, newest first."""
    rows = db.exec(calls.where(
        col(FactoryEventRow.data)["tool_name"].as_string() == tool_name,
        col(FactoryEventRow.data)[("input", "command")].as_string() == command,
    ).order_by(col(FactoryEventRow.seq).desc())).all()
    return [_Run(event=row, data=ToolUsedData.model_validate(row.data)) for row in rows]


def _script_runs(*, db: Session, calls: Select, script: str) -> list[_Run]:
    """Each Codex ``command`` among ``calls`` that runs ``script``, newest first: bare, or in a shell wrapper the
    model wrote itself (``unwrapped_command``)."""
    commands = calls.where(col(FactoryEventRow.data)["tool_name"].as_string() == "command")
    stored = col(FactoryEventRow.data)[("input", "command")].as_string()
    # A wrapper's quotes can change the script's text, as bash -lc "pytest -k \"a\"" escapes its quotes, so no
    # match in the store finds every run. Each command of the launch is read without its wrapper instead, from its
    # text alone, and only the runs of the script load whole.
    seqs = [seq for seq, command in db.execute(commands.with_only_columns(col(FactoryEventRow.seq), stored))
            if command is not None and unwrapped_command(command) == script]
    rows = db.exec(commands.where(col(FactoryEventRow.seq).in_(seqs))
                   .order_by(col(FactoryEventRow.seq).desc())).all() if seqs else []
    return [_Run(event=row, data=ToolUsedData.model_validate(row.data)) for row in rows]


def _hook_call_refusal(*, data: ToolUsedData, newest_run: bool) -> EvidenceMissing | None:
    """Why a Claude Code Bash call can't stand, or None. A cited command is its newest run, and a failed one asks
    for a passing run."""
    if data.interrupted:
        return EvidenceMissing(FINISHED_CALL_HINT)
    if _failed(harness="claude_code", data=data):
        return EvidenceMissing(LAST_RUN_FAILED_HINT if newest_run else FINISHED_CALL_HINT)
    if ran_late(data):
        return EvidenceMissing(LATE_CALL_HINT)
    if _ran_in_background(data=data):
        return EvidenceMissing(FOREGROUND_HINT)
    return None


def _engine_call_refusal(*, data: ToolUsedData) -> EvidenceMissing | None:
    """Why a Codex command can't stand, or None: it didn't exit 0, or its item finished after its turn ended."""
    if _failed(harness="codex_engine", data=data):
        return EvidenceMissing(LAST_RUN_FAILED_HINT)
    if ran_late(data):
        return EvidenceMissing(LATE_CALL_HINT)
    return None


def _newest_run_refusals(*, harness: str, runs: list[_Run]) -> dict[str | None, EvidenceMissing]:
    """Why the newest of ``runs`` in a folder can't stand, for each folder where it can't, newest first. Runs with no
    recorded folder count as one folder. Claude Code's newest run in each folder must meet the cited run's rule
    (``_hook_call_refusal``), so a failed, interrupted, late or background one fails its folder, and Codex's must
    have exited 0 before its turn ended (``_engine_call_refusal``)."""
    newest: dict[str | None, _Run] = {}
    for run in runs:
        newest.setdefault(run.data.cwd, run)
    refusals: dict[str | None, EvidenceMissing] = {}
    for folder, run in newest.items():
        if harness == "codex_engine":
            refusal = _engine_call_refusal(data=run.data)
        else:
            refusal = _hook_call_refusal(data=run.data, newest_run=True)
        if refusal is not None:
            refusals[folder] = refusal
    return refusals


def _stored_command(data: ToolUsedData) -> str | None:
    return data.input.get("command") if isinstance(data.input, dict) else None


def find_evidence(*, db: Session, harness: str, session_events: Select, evidence: str) -> Evidence | EvidenceMissing:
    """The caller's own successful foreground command among ``session_events``, its launch's events, that
    ``evidence`` names.

    Either harness cites the exact command, and the newest run of that
    command in each folder it ran in stands only if it passed: Codex's must
    have exited 0 before its turn ended, and Claude Code's must have run to
    the end in the foreground before the turn ended. A newest run in the
    cited run's own folder that can't stand gets its own refusal, and one in
    another folder names that folder. A Codex citation's evidence is the newest run of its
    text as given, or of its text without a shell wrapper when the given
    text never ran, and the newest runs in each folder count each run of
    that script, bare or in a shell wrapper. Claude Code may cite the Bash
    call's tool use id instead, though its model never sees one, and the
    newest runs of that call's command must have passed too. Either command
    must run more than a file read (``reads_a_file_only``) and keep its own
    exit code (``failure_hiding``), checked in that order, so a file read
    chained with a pipe asks for a check at once rather than for a run on
    its own first. A chain that can hide a failure asks for a run on its
    own, and any other form asks for a command without it.
    """
    calls = session_events.where(FactoryEventRow.kind == "tool.used",
                                 FactoryEventRow.source == NATIVE_SOURCES.get(harness))
    if harness == "codex_engine":
        # The engine stores the command without the shell wrapper Codex ran it in, and keeps a shell the model
        # wrote itself, such as bash -lc. Each runs the same script, so the newest runs in each folder count every
        # run of the script, and the citation as given is the evidence when it ran.
        given, script = evidence.strip(), unwrapped_command(evidence)
        if displayable_tool_command(given) is None or displayable_tool_command(script) is None:
            return EvidenceMissing(REDACTED_HINT)
        runs = _script_runs(db=db, calls=calls, script=script)
        cited = next((run for text in (given, script) for run in runs if _stored_command(run.data) == text), None)
        if cited is None:
            cited_an_id = db.exec(calls.where(
                col(FactoryEventRow.data)["tool_use_id"].as_string() == evidence).limit(1)).first() is not None
            return EvidenceMissing(ITEM_ID_HINT if cited_an_id else COMMAND_TEXT_HINT)
        refusal = _engine_call_refusal(data=cited.data)
        if refusal is not None:
            return refusal
    else:
        by_id = db.exec(calls.where(FactoryEventRow.source_event_id == evidence).limit(1)).first()
        if by_id is not None:
            cited = _Run(event=by_id, data=ToolUsedData.model_validate(by_id.data))
            if cited.data.tool_name in _FILE_READ_TOOLS:
                return EvidenceMissing(FILE_READ_HINT)
            if cited.data.tool_name != "Bash":
                return EvidenceMissing(COMMAND_TEXT_HINT)
            refusal = _hook_call_refusal(data=cited.data, newest_run=False)
            if refusal is not None:
                return refusal
            command = _stored_command(cited.data)
            if command is None or displayable_tool_command(command) is None:
                return EvidenceMissing(REDACTED_HINT)
            runs = _runs(db=db, calls=calls, tool_name="Bash", command=command)
        else:
            # The hook stores the command as Claude Code ran it, so only the surrounding space is dropped.
            wanted = evidence.strip()
            if displayable_tool_command(wanted) is None:
                return EvidenceMissing(REDACTED_HINT)
            runs = _runs(db=db, calls=calls, tool_name="Bash", command=wanted)
            if not runs:
                return EvidenceMissing(COMMAND_TEXT_HINT)
            cited = runs[0]
            refusal = _hook_call_refusal(data=cited.data, newest_run=True)
            if refusal is not None:
                return refusal
    # The cited run can stand, and so must the newest run of its command in each folder.
    refusals = _newest_run_refusals(harness=harness, runs=runs)
    if cited.data.cwd in refusals:
        return refusals[cited.data.cwd]
    if refusals:
        return EvidenceMissing(other_folder_failed_hint(next(iter(refusals))))
    command = _stored_command(cited.data)
    if command is None or displayable_tool_command(command) is None:
        return EvidenceMissing(REDACTED_HINT)
    # A rerun of a file read on its own is still a file read.
    if reads_a_file_only(command):
        return EvidenceMissing(FILE_READ_HINT)
    hiding = failure_hiding(command)
    if hiding is not None:
        return EvidenceMissing(ON_ITS_OWN_HINT if hiding == "chain" else PLAIN_COMMAND_HINT)
    return Evidence(event=cited.event, command=command)


def refresh_fact_date(*, session: Session, key: str, text: str, at: datetime) -> None:
    """A duplicate proposal moves the saved fact's date forward. A fact added outside Cowork has no source to move."""
    source = session.get(MemorySource, (key, fact_id(text)))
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
    data = ToolUsedData.model_validate(event.data) if event is not None else None
    if event is not None:
        source = event.source
    elif item.scope == "repository":
        source = NATIVE_SOURCES.get(harness or "")
    else:
        # A lesson cites no command.
        source = None
    session.merge(MemorySource(
        project_key=key, text_hash=fact_id(item.text), saved_by=saved_by,
        agent=agent.projection.get("name") if agent is not None else None,
        work_item_id=work_item_id, session_id=session_id, at=at, command=item.command,
        tool_use_id=data.tool_use_id if data is not None else None,
        source=source,
        # The fields that prove the run. Memories never shows the output, so the copy keeps none past a records
        # delete.
        evidence=data.model_dump(mode="json", exclude={"output"}) if data is not None else None,
    ))


class RepositoryFactSource(BaseModel):
    """Where a fact came from. A fact added outside Cowork has ``saved_by`` ``outside`` and, once Cowork has
    recorded the edit, the time of the first version in the run of recorded versions that still holds it."""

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
    #: The newest version Cowork recorded of the tier's ``lessons.md`` that reached the file, or null when it
    #: recorded none or couldn't read the file.
    version: int | None
    facts: list[RepositoryFact]
    #: Whether Cowork couldn't read the tier's ``lessons.md``, as when it isn't UTF-8, runs past what Cowork reads
    #: or can't be opened. Such a tier lists with no facts, which says nothing about what the file holds.
    unreadable: bool = False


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


def _first_held(*, session: Session, key: str, wanted: set[str]) -> dict[str, datetime]:
    """When the run of recorded versions of a tier's facts that still holds each ``wanted`` fact began, by
    ``fact_id``. An outside edit is recorded as a version too, so a line added outside Cowork has a time.

    It reads the versions newest first, past any still waiting to reach the file and any Cowork took back before
    the file kept them (``superseded``), and stops once every wanted fact's run has begun, so a Memories open reads
    only the recent history. A fact the newest version lacks has no time yet.
    """
    from cowork.factory.memory_versions import superseded

    first: dict[str, datetime] = {}
    running = set(wanted)
    versions = session.exec(select(MemorySlotVersion).where(
        MemorySlotVersion.project_key == key, MemorySlotVersion.slot == "lessons",
        col(MemorySlotVersion.publish_from).is_(None),
    ).order_by(col(MemorySlotVersion.version).desc()))
    for version in versions:
        if not running:
            break
        if superseded(version):
            continue
        body = session.get_one(PageBlobRow, version.sha256).body.decode("utf-8", errors="replace")
        held = {fact_id(text) for text in entry_texts(markdown=body, slot="lessons")}
        for identity in running & held:
            first[identity] = version.created_at
        running &= held
    return first


def _fact_ids(*, markdown: str) -> set[str]:
    return {fact_id(text) for text in entry_texts(markdown=markdown, slot="lessons")}


def _landed_ids(*, session: Session, key: str, version: int | None, markdown: str, texts: list[str]) -> set[str]:
    """The identity of each line the tier's newest landed version holds (``read_landed_slot``), given the file's
    ``markdown`` and its entry ``texts``. A line the file holds beyond it is an outside edit the watcher hasn't
    recorded yet, so no source claims it, not even one a replaced fact keeps for an Undo."""
    if version is None:
        return set()
    landed = session.get_one(MemorySlotVersion, (key, "lessons", version))
    if landed.sha256 == sha256(markdown.encode("utf-8")).hexdigest():
        return {fact_id(text) for text in texts}
    return _fact_ids(markdown=session.get_one(PageBlobRow, landed.sha256).body.decode("utf-8", errors="replace"))


def _forget_sources(*, session: Session, key: str, identities: set[str]) -> None:
    for identity in identities:
        if (source := session.get(MemorySource, (key, identity))) is not None:
            session.delete(source)


def forget_taken_out_sources(*, session: Session, key: str, before: str, after: str) -> None:
    """Delete the source of each fact an Undo takes out: the facts the tier's ``before`` text holds and its
    ``after`` text doesn't."""
    _forget_sources(session=session, key=key, identities=_fact_ids(markdown=before) - _fact_ids(markdown=after))


def _base_and_own_texts(*, session: Session, version: MemorySlotVersion) -> tuple[str, str]:
    """The text of the version ``version`` replaced, then its own."""
    base = session.get_one(MemorySlotVersion, (version.project_key, version.slot, version.base_version))
    before, after = (session.get_one(PageBlobRow, held.sha256).body.decode("utf-8", errors="replace")
                     for held in (base, version))
    return before, after


def forget_unsaved_sources(*, session: Session, staged: MemorySlotVersion) -> None:
    """Delete the source of each fact or lesson that only ``staged`` added, a stage Cowork took back before the file
    kept its bytes, such as a card's Save that an outside edit returned to review, or an Autopilot save that lost to
    an outside edit. The line never reached the file, so Memories never lists it as that save's, even when the same
    text reaches the file another way later."""
    before, after = _base_and_own_texts(session=session, version=staged)
    _forget_sources(session=session, key=staged.project_key,
                    identities=_fact_ids(markdown=after) - _fact_ids(markdown=before))


def forget_added_outside_sources(*, session: Session, key: str, held: list[str], after: str) -> None:
    """Delete the source of each fact an outside edit adds: one its ``after`` text holds and none of the texts the
    file may have held before it (``held``) does. A line someone adds by hand then reads as added outside Cowork,
    never as the save of an agent whose line Cowork took out earlier."""
    known = set().union(*(_fact_ids(markdown=text) for text in held))
    _forget_sources(session=session, key=key, identities=_fact_ids(markdown=after) - known)


def _source(*, session: Session, owner: str, row: MemorySource | None,
            added_at: datetime | None) -> RepositoryFactSource:
    if row is None:
        return RepositoryFactSource(saved_by="outside", at=added_at)
    title = None
    if row.work_item_id and (row_id := canonical_work_item_id(work_item_id=row.work_item_id)) is not None:
        item = session.get(FactoryWorkItemRow, row_id)
        title = item.title if item is not None and item.owner_user_id == owner else None
    return RepositoryFactSource(
        agent=row.agent, work_item_id=row.work_item_id, work_item_title=title, session_id=row.session_id, at=row.at,
        command=row.command, saved_by=row.saved_by,
    )


def list_repository_facts(*, db_uri: str, owner: str) -> RepositoryFactList:
    """Every repository tier under the memory root with a ``lessons.md``, and each fact it holds once. A tier whose
    file Cowork can't read lists as ``unreadable``, with no facts and no version. Then each project whose
    ``lessons.md`` still holds a lesson saved with a source, and those lessons once."""
    repositories = []
    projects = []
    with read_transaction(db_uri=db_uri) as db:
        for key in repository_tier_keys():
            tier = tier_of(key=key)
            assert tier is not None
            try:
                markdown, version = read_landed_slot(session=db, key=key, slot="lessons")
            except AskError as error:
                logger.warning("Could not read a repository's facts", extra={"reason": error.body["detail"]})
                repositories.append(RepositoryFacts(key=tier.path, name=tier.name, version=None, facts=[],
                                                    unreadable=True))
                continue
            texts = entry_texts(markdown=markdown, slot="lessons")
            landed = _landed_ids(session=db, key=key, version=version, markdown=markdown, texts=texts)
            sources = {row.text_hash: row for row in db.exec(
                select(MemorySource).where(MemorySource.project_key == key)) if row.text_hash in landed}
            # Only a fact with no source, one added outside Cowork, takes its time from the versions.
            first_held = _first_held(session=db, key=key, wanted={fact_id(text) for text in texts} - sources.keys())
            facts = {}
            for text in texts:
                identity = fact_id(text)
                facts.setdefault(identity, RepositoryFact(id=identity, text=text, source=_source(
                    session=db, owner=owner, row=sources.get(identity), added_at=first_held.get(identity))))
            repositories.append(RepositoryFacts(key=tier.path, name=tier.name, version=version, facts=list(facts.values())))
        saved = db.exec(select(MemorySource).where(
            ~col(MemorySource.project_key).startswith(REPOSITORY_KEY_PREFIX, autoescape=True),
        ).order_by(MemorySource.project_key)).all()
        by_project: dict[str, dict[str, MemorySource]] = {}
        for row in saved:
            by_project.setdefault(row.project_key, {})[row.text_hash] = row
        for project_id, sources in by_project.items():
            try:
                markdown, version = read_landed_slot(session=db, key=project_id, slot="lessons")
            except AskError as error:
                logger.warning("Could not read a project's lessons", extra={"reason": error.body["detail"]})
                continue
            lessons = {}
            texts = entry_texts(markdown=markdown, slot="lessons")
            landed = _landed_ids(session=db, key=project_id, version=version, markdown=markdown, texts=texts)
            for text in texts:
                identity = fact_id(text)
                if identity in sources and identity in landed:
                    # A listed lesson always has its source row, so it needs no first-held time.
                    lessons.setdefault(identity, RepositoryFact(id=identity, text=text, source=_source(
                        session=db, owner=owner, row=sources[identity], added_at=None)))
            if lessons:
                projects.append(ProjectLessons(project_id=project_id, version=version, lessons=list(lessons.values())))
    return RepositoryFactList(repositories=repositories, projects=projects)


def finish_removal(*, session: Session, removed: MemorySlotVersion) -> None:
    """Finish a Remove whose version reached the file: delete the source of each fact or project lesson the version
    took out of the tier, and record the user's word against it, so an agent's proposal of it is refused from then
    on, as after a card's Drop. A fact's word refuses its text, however spaced, for this repository only
    (``fact_drop_hash``). A lesson's refuses the exact text of each line taken out everywhere, as a rule's Drop does
    (``rule_text_hash``), so Autopilot can't save it straight back."""
    from cowork.factory.models import FactoryDroppedRule
    from cowork.factory.rule_proposals import fact_drop_hash, rule_text_hash

    key = removed.project_key
    before, after = _base_and_own_texts(session=session, version=removed)
    identities = _fact_ids(markdown=before) - _fact_ids(markdown=after)
    _forget_sources(session=session, key=key, identities=identities)
    if key.startswith(REPOSITORY_KEY_PREFIX):
        dropped = {fact_drop_hash(key=key, fact_id=identity) for identity in identities}
    else:
        dropped = {rule_text_hash(text=text) for text in entry_texts(markdown=before, slot="lessons")
                   if fact_id(text) in identities}
    for text_hash in dropped:
        session.merge(FactoryDroppedRule(user_id=removed.actor["id"], text_hash=text_hash))


def remove_repository_fact(*, db_uri: str, owner: str, removal: RepositoryFactRemoval) -> RepositoryFactRemoved:
    """Write a version of the tier's ``lessons.md`` without the fact or project lesson, and refuse an agent's
    proposal of the same text from then on, as a card's Drop does (``finish_removal``). Raises ``AskError``: 404 for
    an unknown repository, project or fact, 409 when the file changed before the new version reached it, and 503 when
    the write failed. A Remove that fails never writes the file later. When Cowork can't read the file to settle it
    either, the Remove answers 409 ``memory_slot_unreadable`` and waits for the next start, which settles it
    (``settle_failed_change``): a Remove whose bytes reached the file by then finishes, with its drop, and any
    other never applies."""
    from cowork.factory.memory_versions import REMOVE_CHANGE_PREFIX, settle_failed_change

    if removal.project_id is not None:
        key = removal.project_id
    else:
        assert removal.key is not None
        tier = tier_of(key=REPOSITORY_KEY_PREFIX + removal.key)
        if tier is None or tier.path != removal.key:
            raise AskError(status_code=404, body={"detail": "repository_not_found"})
        key = tier.key
    change_id = f"{REMOVE_CHANGE_PREFIX}{uuid4().hex}"
    with writer_lock(db_uri=db_uri):
        with write_transaction(db_uri=db_uri) as db:
            if removal.project_id is not None and memory_project_path(session=db, project_id=key) is None:
                raise AskError(status_code=404, body={"detail": "project_not_found"})
            staged = stage_removal(session=db, key=key, slot="lessons", user_id=owner, change_id=change_id,
                                   at=datetime.now(UTC), removed=lambda text: fact_id(text) == removal.fact_id)
            if staged is None:
                raise AskError(status_code=404, body={"detail": "fact_not_found"})
            version = staged.version
        try:
            publish_rule_slots(db_uri=db_uri, ask_id=change_id)
        except AskError:
            # Still under the writer lock, so no other Cowork change to the tier runs first. A staged version
            # left waiting would refuse every later change to the tier and apply at the next start.
            with write_transaction(db_uri=db_uri) as db:
                landed = settle_failed_change(session=db, change_id=change_id)
            if not landed:
                raise
        with write_transaction(db_uri=db_uri) as db:
            # An outside edit that landed first becomes the head instead, and keeps its bytes.
            head = _head(session=db, key=key, slot="lessons")
            if head is None or head.version != version or head.publish_from is not None:
                raise AskError(status_code=409, body={"detail": "memory_slot_changed"})
            finish_removal(session=db, removed=head)
    # A Remove adds no event, so open windows read Memories again on this signal.
    notifier_for(db_uri=db_uri).publish_state_change()
    return RepositoryFactRemoved(version=version)
