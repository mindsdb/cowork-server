"""Save a card's decisions, and the user's standards, as recoverable versions of the canonical memory slots."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from hashlib import sha256
from typing import Literal, NamedTuple

from pydantic import BaseModel
from sqlalchemy import or_
from sqlalchemy.orm import aliased
from sqlmodel import Session, col, select

from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_records import RuleItem
from cowork.factory.contract import LIBRARY_MAX_BODY_BYTES, STANDARD_MAX_BYTES
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.launch_memory import memory_project_path
from cowork.factory.library import save_body_blob, suspected_writer
from cowork.factory.memory_slot_files import SlotNotRegular, SlotTooLarge
from cowork.factory.models import AskRow, MemoryRuleQuote, MemorySlotVersion, PageBlobRow
from cowork.factory.standards import (
    EDITED_SOURCE_NAME,
    StandardTooLarge,
    standard_answer,
    standards_folder_unusable,
)
from cowork.factory.standards_contract import STANDARDS_FOLDER_UNUSABLE, Standard
from cowork.factory.watched_files import (
    MANAGED_PROJECT_KEY, REPOSITORY_KEY_PREFIX, STANDARDS_KEY, is_project_key, memory_slot_key,
)
from cowork.factory.write_path import startup_sessions, write_transaction, writer_lock
from cowork.harnesses.memory.registry import StandardSlot
from cowork.harnesses.memory.store import GlobalMemoryStore, MemoryStore, ProjectMemoryStore, StandardsStore
from cowork.managed import managed_folder


def _conflict(detail: str) -> AskError:
    return AskError(status_code=409, body={"detail": detail})


def _head(*, session: Session, key: str, slot: str) -> MemorySlotVersion | None:
    return session.exec(select(MemorySlotVersion).where(
        MemorySlotVersion.project_key == key, MemorySlotVersion.slot == slot,
    ).order_by(col(MemorySlotVersion.version).desc()).limit(1)).first()


def _store(*, session: Session, key: str) -> MemoryStore:
    if key == MANAGED_PROJECT_KEY:
        raise _conflict("read_only_scope")
    if not key:
        return GlobalMemoryStore(scope=LOCAL_SCOPE)
    if key == STANDARDS_KEY:
        return StandardsStore()
    if key.startswith(REPOSITORY_KEY_PREFIX):
        from cowork.factory.repository_memory import repository_store

        try:
            return repository_store(key=key)
        except ValueError as error:
            raise _conflict("memory_slot_unavailable") from error
    path = memory_project_path(session=session, project_id=key)
    if path is None:
        raise _conflict("memory_project_unavailable")
    return ProjectMemoryStore(path)


def _disk(*, store: MemoryStore, slot: str) -> bytes | None:
    try:
        return store.read_version_bytes(slot=store.slot_id(slot), limit=LIBRARY_MAX_BODY_BYTES)
    except (ValueError, OSError) as error:
        raise _conflict("memory_slot_unreadable") from error


def unversionable(error: AskError) -> bool:
    """The file holds bytes Cowork can't record or show: too large, or not UTF-8 text."""
    return (error.body.get("detail") == "memory_slot_unreadable"
            and isinstance(error.__cause__, (SlotTooLarge, UnicodeDecodeError)))


def _slot_disk(*, session: Session, key: str, slot: str) -> bytes | None:
    if key != MANAGED_PROJECT_KEY:
        return _disk(store=_store(session=session, key=key), slot=slot)
    managed = managed_folder()
    if managed is None:
        raise _conflict("memory_slot_unavailable")
    # Pin the managed root as well as memory/ and the named leaf. This read never creates a lock or file.
    reader = MemoryStore(managed.memory_dir, nofollow_base=managed.root, nofollow_tail=("memory",))
    return _disk(store=reader, slot=slot)


def _disk_hash(body: bytes | None) -> str:
    return "" if body is None else sha256(body).hexdigest()


def _slot_text(*, body: bytes | None) -> str:
    try:
        return (body or b"").decode("utf-8")
    except UnicodeDecodeError as error:
        raise _conflict("memory_slot_unreadable") from error


def read_slot(*, session: Session, key: str, slot: str) -> tuple[str, int | None]:
    """Return the file's text and its newest recorded version without creating a baseline."""
    head = _head(session=session, key=key, slot=slot)
    if head is not None and head.publish_from is not None:
        raise _conflict("memory_publication_pending")
    return _slot_text(body=_slot_disk(session=session, key=key, slot=slot)), head.version if head else None


#: Starts the summary of a staged version Cowork took back, followed by the id of the card or change that staged it.
SUPERSEDED_SUMMARY = "Superseded decision for "

#: Starts the change id of a Remove, the user's change from no card that takes a repository fact out.
REMOVE_CHANGE_PREFIX = "memory-remove-"

#: Starts the change id of an Autopilot save, an agent's change from no card.
AUTOMATIC_SAVE_CHANGE_PREFIX = "memory-auto-"

#: Starts the change id of an Autopilot save whose proposal answered that nothing was saved before Cowork could
#: settle it (``refuse_unsettled_save``), so a start settles it as a Remove and never writes it.
REFUSED_SAVE_CHANGE_PREFIX = AUTOMATIC_SAVE_CHANGE_PREFIX + "refused-"


def refuse_unsettled_save(*, session: Session, change_id: str) -> None:
    """Mark the Autopilot save ``change_id``, still staged because its settle couldn't read its file, as one its
    proposal refused, so a start settles it and never writes it (``recover_pending_rule_slots``)."""
    refused = REFUSED_SAVE_CHANGE_PREFIX + change_id.removeprefix(AUTOMATIC_SAVE_CHANGE_PREFIX)
    for version in _pending_versions(session=session, ask_id=change_id):
        version.ask_id = refused
        session.add(version)


def _supersede(*, session: Session, version: MemorySlotVersion) -> None:
    """Keep a staged version Cowork took back in history, marked so, without its publication or its change id. It
    can't own an Undo or block an older card, and its bytes never count as the file's."""
    version.summary = SUPERSEDED_SUMMARY + (version.ask_id or "")
    version.publish_from = None
    version.ask_id = None
    session.add(version)


def superseded(version: MemorySlotVersion) -> bool:
    """Whether Cowork took ``version`` back as a stage, so the file never kept its bytes."""
    return (version.summary or "").startswith(SUPERSEDED_SUMMARY)


def _held_bodies(*, session: Session, version: MemorySlotVersion) -> list[bytes]:
    """The bytes the file may have held as of ``version``: its own, and for a stage still waiting or taken back,
    those of the version it replaced too. Such a stage may have reached the file or not: an Undo's write can land
    before its re-read meets an editor's write, and Cowork can stop right after a write."""
    bodies = [session.get_one(PageBlobRow, version.sha256).body]
    if version.publish_from is not None or superseded(version):
        base = session.get_one(MemorySlotVersion, (version.project_key, version.slot, version.base_version))
        bodies.append(session.get_one(PageBlobRow, base.sha256).body)
    return bodies


class AgentActor(BaseModel):
    """The actor of a version Autopilot saved for an agent, with no card."""

    kind: Literal["agent"] = "agent"
    #: The agent's launch name, when its session row has one.
    agent: str | None
    session_id: str
    work_item_id: str | None


def _version(
    *, session: Session, key: str, slot: str, prior: MemorySlotVersion | None, body: bytes | None,
    at: datetime, ask: AskRow | None = None, publish_from: str | None = None, restored_from: int | None = None,
    outside_edit: bool = False, user_id: str | None = None, source_name: str | None = None,
    change_id: str | None = None, agent: AgentActor | None = None,
) -> MemorySlotVersion:
    """``ask`` is the card a version saves, and its user wins. A save that no card carries names ``user_id``: a
    standard's, or a user's change such as a Remove, which also names its own ``change_id``. An Autopilot save names
    its ``agent`` and its own ``change_id``."""
    if body is not None and len(body) > LIBRARY_MAX_BODY_BYTES:
        raise _conflict("memory_slot_too_large")
    if outside_edit:
        _slot_text(body=body)
    user = ask.user_id if ask else user_id
    if agent is not None:
        actor = agent.model_dump()
    else:
        actor = {"kind": "user", "id": user} if user else {"kind": "external"}
    if outside_edit and is_project_key(key=key) and body is not None and (owner := factory_owner_user_id()):
        candidate = suspected_writer(session=session, owner_user_id=owner, project_id=key)
        if candidate is not None:
            actor["id"] = candidate
    version = MemorySlotVersion(
        project_key=key, slot=slot, version=prior.version + 1 if prior else 1,
        base_version=prior.version if prior else None, sha256=save_body_blob(session=session, body=body or b""),
        actor=actor,
        ask_id=ask.ask_id if ask else change_id, created_at=at, publish_from=publish_from, restored_from=restored_from,
        source_name=source_name,
    )
    if prior is not None and body is None and user is None:
        from cowork.factory.memory_change_asks import REMOVED_SLOT

        # The empty blob stands for the missing file. A Revert restores the comparison version.
        version.summary = REMOVED_SLOT
    session.flush()
    session.add(version)
    session.flush()
    if outside_edit and prior is not None and slot == "lessons":
        from cowork.factory.repository_facts import forget_added_outside_sources

        # A replaced or undone line keeps no claim on a copy someone adds by hand later. The edit counts against
        # every set of bytes the file may have held, so a fact that a stage took out but the file still holds, and
        # one that a stage brought back before the edit, each keep their source.
        held = [_slot_text(body=before) for before in _held_bodies(session=session, version=prior)]
        forget_added_outside_sources(session=session, key=key, held=held, after=_slot_text(body=body))
    if outside_edit and prior is not None:
        from cowork.factory.memory_change_versions import open_external_version

        open_external_version(session=session, external=version)
    return version


def _publish(*, session: Session, head: MemorySlotVersion, store: MemoryStore) -> None:
    """Replay only over the bytes this save observed; preserve a newer outside edit."""
    if head.publish_from is None:
        return
    file_body = _disk(store=store, slot=head.slot)
    current = _disk_hash(file_body)
    if current != head.sha256:
        if current != head.publish_from:
            raise _conflict("memory_slot_changed")
        blob = session.get_one(PageBlobRow, head.sha256)
        create_only = head.publish_from == ""
        try:
            store.publish_version_bytes(slot=store.slot_id(head.slot), body=blob.body, create_only=create_only)
        except OSError as error:
            # A simultaneous create succeeds only if the complete desired bytes are already there.
            if not (create_only and isinstance(error, FileExistsError)):
                raise AskError(status_code=503, body={"detail": "memory_publication_failed"}) from error
        if _disk_hash(_disk(store=store, slot=head.slot)) != head.sha256:
            raise _conflict("memory_slot_changed")
    head.publish_from = None
    session.add(head)
    session.flush()
    _record_agent_save(session=session, version=head)


def _record_agent_save(*, session: Session, version: MemorySlotVersion) -> None:
    """Append an Autopilot save's ``saved`` memory.proposed in the transaction that clears its ``publish_from``, so a
    crash between the two can't lose the event. A version of any other change records nothing here."""
    if (version.ask_id or "").startswith(AUTOMATIC_SAVE_CHANGE_PREFIX):
        from cowork.factory.rule_proposals import append_automatic_save

        append_automatic_save(session=session, version=version)


def _revert_pending(*, session: Session, key: str, slot: str) -> bool:
    from cowork.factory.memory_change_asks import open_slot_card

    row = open_slot_card(session=session, owner=factory_owner_user_id(), key=key, slot=slot)
    return bool(row and row.memory_change.get("pending_revert_at"))


def _baseline(*, session: Session, key: str, slot: str, at: datetime,
              outside_edit_stops: bool = False) -> tuple[MemorySlotVersion, bytes | None]:
    """The slot's head and the bytes its file holds, recording them first as an outside edit when they differ. With
    ``outside_edit_stops``, such an edit raises ``memory_slot_changed`` instead and records nothing."""
    store = _store(session=session, key=key)
    head = _head(session=session, key=key, slot=slot)
    # A staged Revert may already have written its bytes. Its retry, the watcher or startup finishes it
    # first, so a Save or Undo never records Cowork's restore as an outside edit or drops the decision.
    if (head is not None and head.publish_from is not None) or _revert_pending(session=session, key=key, slot=slot):
        raise _conflict("memory_publication_pending")
    body = _disk(store=store, slot=slot)
    if outside_edit_stops and head is not None and _slot_differs(head=head, body=body):
        raise _conflict("memory_slot_changed")
    if head is None or _slot_differs(head=head, body=body):
        head = _version(session=session, key=key, slot=slot, prior=head, body=body, at=at, outside_edit=True)
    return head, body


def _slot_differs(*, head: MemorySlotVersion, body: bytes | None) -> bool:
    from cowork.factory.memory_change_asks import slot_removed

    return (body is None) != slot_removed(head) or sha256(body or b"").hexdigest() != head.sha256


def changed_slot_file(*, session: Session, key: str, slot: str) -> tuple[MemorySlotVersion | None, bytes | None] | None:
    """A file Cowork has never recorded needs attention only once it exists."""
    head = _head(session=session, key=key, slot=slot)
    if head is not None and head.publish_from is not None:
        return None
    body = _slot_disk(session=session, key=key, slot=slot)
    if (body is None and head is None) or (head is not None and not _slot_differs(head=head, body=body)):
        return None
    _slot_text(body=body)
    return head, body


def capture_slot_file(*, session: Session, key: str, slot: str) -> None:
    """Recheck under the same writer transaction as Save and Undo before appending a version."""
    from cowork.factory.memory_change_asks import open_slot_card
    from cowork.factory.memory_change_versions import finish_pending_revert

    row = open_slot_card(session=session, owner=factory_owner_user_id(), key=key, slot=slot)
    if row and row.memory_change.get("pending_revert_at"):
        # A previous publication may already have replaced the file before SQLite rolled back.
        finish_pending_revert(session=session, row=row)
        return
    if change := changed_slot_file(session=session, key=key, slot=slot):
        head, body = change
        at = datetime.now(UTC)
        if head is None and key == STANDARDS_KEY and body:
            # Before its first version a standard is empty, and every agent would load what the file now holds. Record
            # the missing file first, so these bytes are an outside edit of it and open a Keep or Revert card.
            head = _version(session=session, key=key, slot=slot, prior=None, body=None, at=at)
        _version(session=session, key=key, slot=slot, prior=head, body=body, at=at, outside_edit=True)


class _Entry(NamedTuple):
    line: str
    text: str | None
    kind: str | None = None


def _entries(*, markdown: str, slot: str) -> list[_Entry]:
    from anton.core.memory.hippocampus import _lesson_lines, _rule_lines

    if slot in ("rules", "lessons"):
        parsed = _rule_lines(markdown) if slot == "rules" else _lesson_lines(markdown)
        return [_Entry(line, entry.text, entry.kind) if entry else _Entry(line, None) for line, entry in parsed]
    result = []
    # Match Hippocampus.get_identities: plain non-heading lines and bullets are profile facts.
    for line in markdown.splitlines(keepends=True):
        fact = line.strip()
        result.append(_Entry(line, fact.removeprefix("- ") if fact and not fact.startswith("#") else None))
    return result


def rule_kinds(*, session: Session, project_id: str, scope: str, slot: str, text: str,
               repo: str | None = None) -> set[str | None]:
    key = memory_slot_key(scope=scope, project_id=project_id, repo=repo)
    if not key and scope != "global":
        raise _conflict("memory_project_unavailable")
    head = _head(session=session, key=key, slot=slot)
    if head and head.publish_from is not None:
        raise _conflict("memory_publication_pending")
    content = _disk(store=_store(session=session, key=key), slot=slot)
    entries = _entries(markdown=_slot_text(body=content), slot=slot)
    return {entry.kind if slot == "rules" else None for entry in entries if entry.text == text}


def entry_texts(*, markdown: str, slot: str) -> list[str]:
    """The text of each entry ``markdown`` holds, as Anton reads the slot."""
    return [entry.text for entry in _entries(markdown=markdown, slot=slot) if entry.text is not None]


def read_landed_slot(*, session: Session, key: str, slot: str) -> tuple[str, int | None]:
    """The slot file's text and the newest version Cowork recorded as reaching the file, or None when it recorded
    none. Memories lists a tier this way, so a Save in progress never hides it. Records nothing."""
    head = session.exec(select(MemorySlotVersion).where(
        MemorySlotVersion.project_key == key, MemorySlotVersion.slot == slot,
        col(MemorySlotVersion.publish_from).is_(None),
    ).order_by(col(MemorySlotVersion.version).desc()).limit(1)).first()
    return _slot_text(body=_slot_disk(session=session, key=key, slot=slot)), head.version if head else None


def slot_markdown(*, session: Session, key: str, slot: str) -> str:
    """The text the slot's file holds. Refuses while a staged change to it waits to reach the file."""
    return read_slot(session=session, key=key, slot=slot)[0]


def saved_lesson_text(*, session: Session, project_id: str, text: str) -> str | None:
    """The text of the project lesson the file holds as ``text``, however spaced (``normalized_fact``), or None when
    it holds none. Refuses while a staged change to the file waits to reach it."""
    from cowork.factory.repository_facts import normalized_fact

    key = memory_slot_key(scope="project", project_id=project_id)
    if not key:
        raise _conflict("memory_project_unavailable")
    wanted = normalized_fact(text)
    markdown = slot_markdown(session=session, key=key, slot="lessons")
    return next((entry for entry in entry_texts(markdown=markdown, slot="lessons")
                 if normalized_fact(entry) == wanted), None)


def stage_removal(*, session: Session, key: str, slot: str, user_id: str, change_id: str, at: datetime,
                  removed: Callable[[str], bool]) -> MemorySlotVersion | None:
    """Stage a version of the slot without each entry ``removed`` names, for ``publish_rule_slots(change_id)``.

    None when no entry matches, and then nothing is staged.
    """
    head, body = _baseline(session=session, key=key, slot=slot, at=at)
    entries = _entries(markdown=_slot_text(body=body), slot=slot)
    kept = [entry.line for entry in entries if entry.text is None or not removed(entry.text)]
    if len(kept) == len(entries):
        return None
    return _version(session=session, key=key, slot=slot, prior=head, body="".join(kept).encode(), at=at,
                    publish_from=_disk_hash(body), user_id=user_id, change_id=change_id)


def _add_line(*, markdown: str, item: RuleItem) -> str:
    from cowork.factory.rule_proposals import valid_rule_text

    try:
        text = valid_rule_text(text=item.text)
    except ValueError as error:
        raise AskError(status_code=422, body={"detail": "invalid_memory_text"}) from error
    ending = "\r\n" if "\r\n" in markdown else "\n"
    entries = _entries(markdown=markdown, slot=item.slot)
    if item.replaces:
        previous = [entry for entry in entries if entry.text == item.replaces]
        if (not previous or (len(previous) != 1 and item.replaces != text)
                or (item.replaces_kind and any(entry.kind != item.replaces_kind for entry in previous))):
            raise _conflict("replaced_rule_changed")
    kept = [entry for entry in entries if not item.replaces or entry.text != item.replaces]
    lines = [entry.line for entry in kept]
    if item.slot == "lessons":
        from cowork.factory.repository_facts import normalized_fact

        # A lesson or a fact is one entry however it is spaced, as its id and its source key it.
        same_text = [entry for entry in kept if entry.text is not None
                     and normalized_fact(entry.text) == normalized_fact(text)]
    else:
        same_text = [entry for entry in kept if entry.text == text]
    if any(entry.kind != item.rule_kind for entry in same_text) and item.slot == "rules":
        raise _conflict("replaced_rule_changed")
    if same_text:
        return "".join(lines)
    bullet = f"- {text}{ending}"
    if item.slot == "rules":
        if item.rule_kind is None:
            raise AskError(status_code=422, body={"detail": "invalid_rule_kind"})
        heading = f"## {item.rule_kind.title()}"
        for index, line in enumerate(lines):
            if line.strip().lower() == heading.lower():
                if not line.endswith(("\n", "\r")):
                    lines[index] += ending
                lines.insert(index + 1, bullet)
                return "".join(lines)
        prefix = "".join(lines)
        return prefix + (ending if prefix and not prefix.endswith(("\r", "\n")) else "") + heading + ending + bullet
    prefix = "".join(lines)
    return prefix + (ending if prefix and not prefix.endswith(("\r", "\n")) else "") + bullet


def saved_rule_exists(*, session: Session, db_uri: str, project_id: str, scope: str, slot: str,
                      text: str, at: datetime, kind: str | None = None, replaces: str | None = None,
                      present: set[str | None] | None = None, repo: str | None = None) -> datetime | None:
    """Refresh the date only when every effect of this proposal is already present."""
    key = memory_slot_key(scope=scope, project_id=project_id, repo=repo)
    kinds = present if present is not None else rule_kinds(
        session=session, project_id=project_id, scope=scope, slot=slot, text=text, repo=repo)
    if not kinds or (kind and kinds != {kind}) or (replaces and replaces != text):
        return None
    digest = sha256(text.encode()).hexdigest()
    last = session.exec(select(MemoryRuleQuote).where(
        MemoryRuleQuote.project_key == key, MemoryRuleQuote.slot == slot, MemoryRuleQuote.text_hash == digest,
    ).order_by(col(MemoryRuleQuote.version).desc()).limit(1)).first()
    if last is None:
        version, _ = _baseline(session=session, key=key, slot=slot, at=at)
        last = MemoryRuleQuote(project_key=key, slot=slot, text_hash=digest, version=version.version,
                               quote=None, turn_id=None, session_id=None, updated_at=at)
    last.updated_at = at
    session.add(last)
    return at


def save_rule_items(*, session: Session, db_uri: str, ask: AskRow, items: list[RuleItem], at: datetime) -> None:
    by_slot: dict[tuple[str, str], list[RuleItem]] = defaultdict(list)
    for item in items:
        if item.decision in ("save", "edit"):
            key = memory_slot_key(scope=item.scope, project_id=ask.project_id, repo=item.repo)
            if item.scope == "project" and not key:
                raise _conflict("memory_project_unavailable")
            by_slot[key, item.slot].append(item)
    for (key, slot), selected in by_slot.items():
        head, body = _baseline(session=session, key=key, slot=slot, at=at)
        _stage_selected(session=session, ask=ask, head=head, body=body, selected=selected, at=at)


def _stage_selected(*, session: Session, ask: AskRow, head: MemorySlotVersion, body: bytes | None,
                    selected: list[RuleItem], at: datetime) -> None:
    key, slot = head.project_key, head.slot
    markdown = _slot_text(body=body)
    for item in selected:
        markdown = _add_line(markdown=markdown, item=item)
    if key.startswith(REPOSITORY_KEY_PREFIX) and slot == "lessons":
        from cowork.factory.memory_reads import _capped

        from cowork.factory.repository_facts import normalized_fact

        # A fact past what memory_read returns is hidden from every agent. The check at the proposal can't see a
        # longer edit on the card, another card saved first or a hand edit, so a Save that would leave one of its
        # facts past the cap is refused, even when a hand edit had already run the file past it.
        visible, cut = _capped(markdown)
        shown = {normalized_fact(entry.text) for entry in _entries(markdown=visible, slot=slot) if entry.text}
        if cut and any(normalized_fact(item.text) not in shown for item in selected):
            raise _conflict("repository_facts_full")
    version = _version(session=session, key=key, slot=slot, prior=head, body=markdown.encode(),
                       ask=ask, at=at, publish_from=_disk_hash(body))
    # Two edits on this card may converge on the same text.
    for text, item in {item.text.strip(): item for item in selected}.items():
        session.add(MemoryRuleQuote(
            project_key=key, slot=slot, text_hash=sha256(text.encode()).hexdigest(), version=version.version,
            quote=item.quote, turn_id=item.quote_turn_id, session_id=ask.session_id, updated_at=at,
        ))
        # Memories shows where each repository fact and each project lesson came from.
        if item.scope == "repository" or (item.scope == "project" and slot == "lessons"):
            from cowork.factory.repository_facts import save_fact_source

            save_fact_source(session=session, key=key, item=item, saved_by="card", session_id=ask.session_id,
                             work_item_id=ask.work_item_id, harness=ask.harness, at=at)


def stage_agent_save(*, session: Session, key: str, item: RuleItem, agent: AgentActor, change_id: str,
                     at: datetime) -> None:
    """Stage Autopilot's save of one item, with its quote, for ``publish_rule_slots(change_id)``. The proposal
    recorded any outside edit just before (``rule_proposals._outside_edit_waits``). One that reached the file since
    stops the save: staged on it, the save's publication would take back the edit's Keep or Revert card, which the
    watcher opens."""
    head, body = _baseline(session=session, key=key, slot=item.slot, at=at, outside_edit_stops=True)
    markdown = _add_line(markdown=_slot_text(body=body), item=item)
    version = _version(session=session, key=key, slot=item.slot, prior=head, body=markdown.encode(), at=at,
                       publish_from=_disk_hash(body), change_id=change_id, agent=agent)
    session.add(MemoryRuleQuote(
        project_key=key, slot=item.slot, text_hash=sha256(item.text.encode()).hexdigest(),
        version=version.version, quote=item.quote, turn_id=item.quote_turn_id, session_id=agent.session_id,
        updated_at=at,
    ))


def blocked_rule_undos(*, session: Session, ask_ids: list[str]) -> set[str]:
    """A later card touching any of the same slots blocks Undo until its restoration is published."""
    if not ask_ids:
        return set()
    saved, later, restore = (aliased(MemorySlotVersion) for _ in range(3))
    kept = select(AskRow.ask_id).where(
        AskRow.ask_id == later.ask_id, AskRow.kind == "memory_change", AskRow.decision == "keep",
    ).correlate(later).exists()
    restored = select(restore.version).where(
        restore.ask_id == later.ask_id, restore.project_key == later.project_key, restore.slot == later.slot,
        restore.restored_from.is_not(None), restore.publish_from.is_(None),
    ).correlate(later).exists()
    return set(session.exec(select(saved.ask_id).distinct().join(later,
        (later.project_key == saved.project_key) & (later.slot == saved.slot) & (later.version > saved.version)
    ).where(saved.ask_id.in_(ask_ids), saved.restored_from.is_(None), later.ask_id != saved.ask_id,
            or_(kept, later.restored_from.is_(None) & ~restored))).all())


def undo_rule_items(*, session: Session, db_uri: str, ask: AskRow, at: datetime) -> None:
    versions = session.exec(select(MemorySlotVersion).where(
        MemorySlotVersion.ask_id == ask.ask_id, col(MemorySlotVersion.restored_from).is_(None),
    )).all()
    if not versions:
        raise _conflict("no_saved_rules")
    if blocked_rule_undos(session=session, ask_ids=[ask.ask_id]):
        raise _conflict("memory_slot_changed")
    # A retry over an outside edit stages a new version of that same signed card.
    newest = {(v.project_key, v.slot): v for v in sorted(versions, key=lambda version: version.version)}
    for saved in newest.values():
        head, body = _baseline(session=session, key=saved.project_key, slot=saved.slot, at=at)
        previous = session.get_one(MemorySlotVersion, (saved.project_key, saved.slot, saved.base_version))
        blob = session.get_one(PageBlobRow, previous.sha256)
        _version(session=session, key=saved.project_key, slot=saved.slot, prior=head, body=blob.body, at=at,
                 ask=ask, publish_from=_disk_hash(body), restored_from=previous.version)
        if saved.slot == "lessons":
            from cowork.factory.repository_facts import forget_taken_out_sources

            # Each fact the restored version lacks leaves the file, and its source with it.
            forget_taken_out_sources(session=session, key=saved.project_key, before=_slot_text(body=body),
                                     after=_slot_text(body=blob.body))


def _pending_versions(*, session: Session, ask_id: str) -> list[MemorySlotVersion]:
    return list(session.exec(select(MemorySlotVersion).where(
        MemorySlotVersion.ask_id == ask_id, col(MemorySlotVersion.publish_from).is_not(None),
    ).order_by(MemorySlotVersion.project_key, MemorySlotVersion.slot)).all())


@contextmanager
def _slot_writers(*, session: Session, pending: list[MemorySlotVersion]):
    """Keep cooperating writers out until every slot of this decision has been checked."""
    stores = []
    try:
        with ExitStack() as locks:
            for version in pending:
                store = _store(session=session, key=version.project_key)
                locks.enter_context(store.version_writer(slot=store.slot_id(version.slot)))
                stores.append((version, store))
            yield stores
    except OSError as error:
        raise AskError(status_code=503, body={"detail": "memory_publication_failed"}) from error


def _reconcile_files(*, session: Session, ask_id: str) -> None:
    """Commit the bytes of any intervening outside edits before writing any file."""
    now = datetime.now(UTC)
    row = session.get(AskRow, ask_id)
    for staged in _pending_versions(session=session, ask_id=ask_id):
        key, slot = staged.project_key, staged.slot
        body = _disk(store=_store(session=session, key=key), slot=slot)
        current = _disk_hash(body)
        if current in (staged.sha256, staged.publish_from):
            continue
        external = _version(session=session, key=key, slot=slot, prior=staged, body=body, at=now, outside_edit=True)
        if row is None:
            from cowork.factory.repository_facts import forget_unsaved_sources

            # A version from no card, a Remove's, an Autopilot save's or a legacy import's, can't authorize a new
            # write. History keeps it superseded, so it can't block an Undo or be an outside edit's comparison base.
            _supersede(session=session, version=staged)
            forget_unsaved_sources(session=session, staged=staged)
            continue
        staged.publish_from = None
        session.add(staged)
        if staged.restored_from is not None:
            original = session.get_one(PageBlobRow, staged.sha256)
            _version(session=session, key=key, slot=slot, prior=external, body=original.body, at=now,
                     ask=row, publish_from=current, restored_from=staged.restored_from)
        else:
            selected = [RuleItem.model_validate(item) for item in row.rules
                        if item.get("decision") in ("save", "edit") and item["slot"] == slot
                        and memory_slot_key(scope=item["scope"], project_id=row.project_id, repo=item.get("repo")) == key]
            _stage_selected(session=session, ask=row, head=external, body=body, selected=selected, at=now)


def _reopen_conflict(*, session: Session, row: AskRow) -> None:
    """Compensate partial publication, preserving outside edits, and return the card to review."""
    from cowork.factory.memory_change_asks import rebind_compensated_change

    pending = _pending_versions(session=session, ask_id=row.ask_id)
    with _slot_writers(session=session, pending=pending) as slots:
        for version, store in slots:
            slot = store.slot_id(version.slot)
            body = _disk(store=store, slot=slot)
            current = _disk_hash(body)
            if current == version.sha256 and version.publish_from != version.sha256:
                previous = session.get_one(MemorySlotVersion, (version.project_key, version.slot, version.base_version))
                original = session.get_one(PageBlobRow, previous.sha256).body if version.publish_from else None
                store.publish_version_bytes(slot=slot, body=original)
                body = _disk(store=store, slot=slot)
                if _disk_hash(body) != _disk_hash(original):
                    raise _conflict("memory_slot_changed")
            outside = current not in (version.sha256, version.publish_from)
            recovered = _version(session=session, key=version.project_key, slot=version.slot, prior=version,
                                 body=body, at=datetime.now(UTC), outside_edit=outside)
            if not outside:
                rebind_compensated_change(session=session, owner=row.user_id, recovered=recovered)
    # Unapplied versions remain in history but cannot own an Undo or block an older card.
    for version in session.exec(select(MemorySlotVersion).where(MemorySlotVersion.ask_id == row.ask_id)):
        if version.slot == "lessons":
            from cowork.factory.repository_facts import forget_unsaved_sources

            # A fact or lesson only this Save added never reached the file, so it keeps no source, even when the
            # outside edit wrote the same words.
            forget_unsaved_sources(session=session, staged=version)
        _supersede(session=session, version=version)
    refresh_replacements(session=session, row=row)


def refresh_replacements(*, session: Session, row: AskRow) -> None:
    reviewed = []
    for item in row.rules:
        data = {**item, "decision": None}
        if data["slot"] == "rules":
            previous = data.get("replaces")
            kinds = rule_kinds(session=session, project_id=row.project_id, scope=data["scope"],
                               slot=data["slot"], text=previous or data["text"])
            data.pop("replaces_kind", None)
            if not previous and kinds and kinds != {data.get("rule_kind")}:
                data["replaces"] = data["text"]
            elif not kinds:
                data["replaces"] = None
            if data.get("replaces") and len(kinds) == 1 and kinds <= {"always", "never", "when"}:
                data["replaces_kind"] = next(iter(kinds))
        elif data["scope"] == "repository" and data.get("replaces") and not rule_kinds(
                session=session, project_id=row.project_id, scope="repository", slot=data["slot"],
                text=data["replaces"], repo=data.get("repo")):
            # The fact it replaced is gone, so a Save adds this one beside the rest.
            data["replaces"] = None
        reviewed.append(data)
    row.rules = reviewed
    session.add(row)


#: The conflicts that return a card to review when an outside edit lands before its publication: the item it
#: replaces changed, or its facts no longer fit what memory_read returns.
_REVIEW_CONFLICTS = ("replaced_rule_changed", "repository_facts_full")


def _prepare_publication(*, session: Session, ask_id: str) -> str | None:
    """Stage the decision again over any outside edit. The conflict that returned the card to review instead, or
    None when the decision is ready to publish."""
    try:
        with session.begin_nested():
            _reconcile_files(session=session, ask_id=ask_id)
    except AskError as error:
        row = session.get(AskRow, ask_id)
        detail = error.body.get("detail")
        if detail not in _REVIEW_CONFLICTS or row is None or row.state != "open":
            raise
        _reopen_conflict(session=session, row=row)
        return detail
    return None


def _publish_decision(*, session: Session, ask_id: str) -> AskRow | None:
    from cowork.factory.memory_change_asks import supersede_memory_change
    from cowork.factory.rule_decisions import finish_publication

    pending = _pending_versions(session=session, ask_id=ask_id)
    if any(version.project_key.startswith(REPOSITORY_KEY_PREFIX) for version in pending):
        from cowork.factory.memory_watch import watch_repository_tiers

        watch_repository_tiers(session=session)
    with _slot_writers(session=session, pending=pending) as slots:
        for version, store in slots:
            _publish(session=session, head=version, store=store)
            supersede_memory_change(session=session, version=version)
        row = session.get(AskRow, ask_id)
        if row is not None and pending:
            finish_publication(session=session, row=row, restoring=pending[0].restored_from is not None)
    return row


def publish_rule_slots(*, db_uri: str, ask_id: str) -> AskRow | None:
    """Finish a signed decision only after every target file contains its committed version."""
    with writer_lock(db_uri=db_uri):
        with write_transaction(db_uri=db_uri) as db:
            conflict = _prepare_publication(session=db, ask_id=ask_id)
        if conflict is not None:
            raise _conflict(conflict)
        with write_transaction(db_uri=db_uri) as db:
            return _publish_decision(session=db, ask_id=ask_id)


def settle_failed_change(*, session: Session, change_id: str) -> bool:
    """Settle a change from no card, a Remove or an Autopilot save, after its publication failed, so its slot takes
    new changes again and the change never writes the file later. Call it under the writer lock the publication
    took.

    True when every slot already holds the change's bytes, so the change stands, and an Autopilot save records its
    ``saved`` event (``_record_agent_save``). Otherwise each slot whose file lacks them keeps the change's version
    in history, superseded, with no source for a fact or lesson only it added, and a new version records the bytes
    the file holds: an outside edit when they aren't the bytes the change replaced. A file that can't be read
    raises, and a Remove then waits until a start settles it the same way (``recover_pending_rule_slots``), never
    writing it.
    """
    from cowork.factory.memory_change_asks import rebind_compensated_change, supersede_memory_change
    from cowork.factory.repository_facts import forget_unsaved_sources

    pending = _pending_versions(session=session, ask_id=change_id)
    landed = bool(pending)
    for staged in pending:
        body = _disk(store=_store(session=session, key=staged.project_key), slot=staged.slot)
        current, replaced = _disk_hash(body), staged.publish_from
        if current == staged.sha256:
            staged.publish_from = None
            session.add(staged)
            supersede_memory_change(session=session, version=staged)
            _record_agent_save(session=session, version=staged)
            continue
        landed = False
        _supersede(session=session, version=staged)
        forget_unsaved_sources(session=session, staged=staged)
        outside = current != replaced
        recovered = _version(session=session, key=staged.project_key, slot=staged.slot, prior=staged, body=body,
                             at=datetime.now(UTC), outside_edit=outside)
        if not outside:
            # An Autopilot save's actor is the agent, and the owner's card reviews the slot either way.
            rebind_compensated_change(session=session, owner=factory_owner_user_id(), recovered=recovered)
    return landed


def _settle_removal_at_start(*, session: Session, change_id: str) -> None:
    """Settle a Remove that still waits at a start, one whose publication and settle both failed, without writing
    it (``settle_failed_change``). One whose bytes reached the file finishes as a live Remove does."""
    from cowork.factory.repository_facts import finish_removal

    staged = _pending_versions(session=session, ask_id=change_id)
    if settle_failed_change(session=session, change_id=change_id):
        for version in staged:
            finish_removal(session=session, removed=version)


def recover_pending_rule_slots(*, db_uri: str) -> None:
    """Recover each signed card independently before the Factory store starts serving requests. A Remove, and an
    Autopilot save its proposal refused, are settled instead, so a change the user or the agent saw fail never applies
    at a start."""
    with startup_sessions(db_uri=db_uri) as (reader, writer):
        with reader.begin():
            ask_ids = reader.exec(select(MemorySlotVersion.ask_id).distinct().where(
                col(MemorySlotVersion.publish_from).is_not(None), col(MemorySlotVersion.ask_id).is_not(None),
            )).all()
        for ask_id in ask_ids:
            try:
                if ask_id.startswith(REMOVE_CHANGE_PREFIX):
                    with writer_lock(db_uri=db_uri), writer.begin():
                        _settle_removal_at_start(session=writer, change_id=ask_id)
                    continue
                if ask_id.startswith(REFUSED_SAVE_CHANGE_PREFIX):
                    with writer_lock(db_uri=db_uri), writer.begin():
                        settle_failed_change(session=writer, change_id=ask_id)
                    continue
                with writer.begin():
                    conflict = _prepare_publication(session=writer, ask_id=ask_id)
                if conflict is not None:
                    continue
                with writer.begin():
                    _publish_decision(session=writer, ask_id=ask_id)
            except (AskError, OSError) as error:
                logging.getLogger(__name__).warning(
                    "Deferred pending memory card publication", extra={"error_class": type(error).__name__},
                )
        from cowork.factory.memory_change_versions import recover_pending_reverts

        recover_pending_reverts(reader=reader, writer=writer)


def save_standard(
    *, db_uri: str, owner: str, kind: StandardSlot, text: str, source_name: str | None,
) -> Standard:
    """Record ``text`` as the standard's new version and write it to its file. ``source_name`` is the imported
    file's name, or None for text the user typed or cleared. An edit made outside Cowork and not yet recorded is
    recorded first. Raises ``StandardTooLarge`` over the bound, and ``AskError`` with the writer's code otherwise,
    ``STANDARDS_FOLDER_UNUSABLE`` among them, having written nothing. The answer is the standard as this save wrote
    it. Only the write's own check reads the file again, so the answer can't fail once the file holds the text."""
    from cowork.factory.memory_change_asks import supersede_memory_change

    try:
        body = text.encode("utf-8")
    except UnicodeEncodeError as error:
        raise AskError(status_code=422, body={"detail": "invalid_argument"}) from error
    if len(body) > STANDARD_MAX_BYTES:
        raise StandardTooLarge(size=len(body))
    at = datetime.now(UTC)
    store = StandardsStore()
    with write_transaction(db_uri=db_uri) as session:
        head = _head(session=session, key=STANDARDS_KEY, slot=kind.value)
        if ((head is not None and head.publish_from is not None)
                or _revert_pending(session=session, key=STANDARDS_KEY, slot=kind.value)):
            raise _conflict("memory_publication_pending")
        try:
            # The writer opens the folder without following a link, so a linked folder would fail every save.
            if standards_folder_unusable(folder=store.root):
                raise _conflict(STANDARDS_FOLDER_UNUSABLE)
            with store.version_writer(slot=kind):
                replace = False
                try:
                    disk = _disk(store=store, slot=kind.value)
                    if head is None or _slot_differs(head=head, body=disk):
                        head = _version(session=session, key=STANDARDS_KEY, slot=kind.value, prior=head, body=disk,
                                        at=at, outside_edit=True)
                except AskError as error:
                    if not (unversionable(error) or isinstance(error.__cause__, SlotNotRegular)):
                        raise
                    # Cowork can't record or show these bytes, or the name holds a link or a file that isn't
                    # regular, so the save replaces it. The write renames over the name and never writes through it.
                    disk, replace = None, True
                saved = _version(
                    session=session, key=STANDARDS_KEY, slot=kind.value, prior=head, body=body, at=at,
                    publish_from=_disk_hash(disk), user_id=owner,
                    source_name=EDITED_SOURCE_NAME if source_name is None else source_name,
                )
                if replace:
                    store.publish_version_bytes(slot=kind, body=body)
                _publish(session=session, head=saved, store=store)
                supersede_memory_change(session=session, version=saved)
        except OSError as error:
            raise AskError(status_code=503, body={"detail": "memory_publication_failed"}) from error
        return standard_answer(kind=kind, version=saved, body=body, over_cap_on_disk=False, unreadable_on_disk=False)
