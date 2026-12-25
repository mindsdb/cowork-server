"""One desktop-owned decision about the latest outside edit to a memory slot."""

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterator
from datetime import datetime
from hashlib import sha256
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import event, inspect
from sqlmodel import Session, col, select

from cowork.coding.redaction import MAX_SANITIZED_STRING_CHARS, sanitize
from cowork.factory.ask_answers import AskError
from cowork.factory.ask_records import Ask, MemoryChange, MemoryChangeScope
from cowork.factory.dialect import bound_db_uri
from cowork.factory.environment import factory_owner_user_id
from cowork.factory.event_stream import append_in_transaction
from cowork.factory.events import AskUpdated, AskUpdatedData
from cowork.factory.models import AskRow, FactorySessionRow, MemorySlotVersion, PageBlobRow
from cowork.factory.notifier import notifier_for
from cowork.factory.watched_files import MANAGED_PROJECT_KEY, REPOSITORY_KEY_PREFIX, STANDARDS_KEY, memory_slot_key
from cowork.factory.write_path import read_transaction
from cowork.harnesses.memory.registry import STANDARD_REGISTRY, StandardSlot
from cowork.models.project import Project


class MemoryChangeAnswer(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    decision: Literal["keep", "revert"]
    external_version_id: str = Field(pattern=r"^[1-9][0-9]{0,18}$")


class MemoryChangeDiff(BaseModel):
    external_version_id: str
    diff: str


# A removal is an outside edit with no file. The summary marks the version, whose blob is empty.
REMOVED_SLOT = "Outside edit, file removed"
REMOVED_KEPT = "Outside edit, file removed, kept by you"
REMOVED_DEFERRED = "Outside edit, file removed, awaiting a project"


def slot_removed(version: MemorySlotVersion) -> bool:
    return version.summary in (REMOVED_SLOT, REMOVED_KEPT, REMOVED_DEFERRED)


def stale_change() -> AskError:
    return AskError(status_code=409, body={"detail": "memory_change_updated"})


def _scope(key: str) -> MemoryChangeScope:
    if key == MANAGED_PROJECT_KEY:
        return "managed"
    if key == STANDARDS_KEY:
        return "standards"
    if key.startswith(REPOSITORY_KEY_PREFIX):
        return "repository"
    return "project" if key else "global"


def change_slot_key(*, row: AskRow) -> str:
    """The slot-version key of the tier a memory change card reviews."""
    change = MemoryChange.model_validate(row.memory_change)
    return memory_slot_key(scope=change.scope, project_id=row.project_id, repo=change.repo)


def open_slot_card(*, session: Session, owner: str | None, slot: str, key: str) -> AskRow | None:
    if not owner:
        return None
    scope = _scope(key)
    payload = col(AskRow.memory_change)
    query = select(AskRow).where(
        AskRow.kind == "memory_change", AskRow.state == "open", AskRow.user_id == owner,
        payload["slot"].as_string() == slot, payload["scope"].as_string() == scope,
    )
    if scope == "project":
        query = query.where(AskRow.project_id == key)
    elif scope == "repository":
        query = query.where(payload["repo"].as_string() == key.removeprefix(REPOSITORY_KEY_PREFIX))
    return session.exec(query).one_or_none()


def _active_project(session: Session) -> str | None:
    # Factory-only databases have no Cowork project inventory.
    if not inspect(session.connection()).has_table(Project.__tablename__):
        return None
    project_id = session.exec(select(Project.id).where(Project.is_active, col(Project.org_id).is_(None)).limit(1)).first()
    return str(project_id) if project_id is not None else None


def _edits(before: list[str], after: list[str]) -> Iterator[tuple[int, int, int, int]]:
    """Locate the nearest matching line after each edit, without a quadratic comparison of repetitive files."""
    positions: dict[str, list[int]] = defaultdict(list)
    for index, line in enumerate(after):
        positions[line].append(index)
    left = right = 0
    while left < len(before) or right < len(after):
        if left < len(before) and right < len(after) and before[left] == after[right]:
            left += 1
            right += 1
            continue

        next_left, next_right = len(before), len(after)
        # Looking beyond this many old lines already costs more skipped lines than our best match.
        distance = next_left - left + next_right - right
        for index in range(left, len(before)):
            if index - left >= distance:
                break
            matches = positions.get(before[index])
            if matches:
                place = bisect_left(matches, right)
                if place < len(matches):
                    cost = index - left + matches[place] - right
                    if cost < distance:
                        distance, next_left, next_right = cost, index, matches[place]
        yield left, next_left, right, next_right
        left, right = next_left, next_right


# str.splitlines treats each of these as a complete line boundary.
_LINE_ENDINGS = "\r\n\v\f\x1c\x1d\x1e\x85\u2028\u2029"


def _ending_name(line: str) -> str:
    if line.endswith("\r\n"):
        return "CRLF"
    return {"\r": "CR", "\n": "LF"}.get(line[-1], f"U+{ord(line[-1]):04X}")


def _diff_lines(old: bytes, new: bytes) -> Iterator[str]:
    """Unified hunks with up to three context lines at each end and exact file endings."""
    if old == new:
        return
    before = old.decode("utf-8").splitlines(keepends=True)
    after = new.decode("utf-8").splitlines(keepends=True)
    edits = _edits(before, after)
    current = next(edits, None)
    previous_end = None
    while current is not None:
        first, last, new_first, new_last = current
        following = next(edits, None)
        # Divide nearby context between adjacent hunks so a line occurs only once.
        lead = min(3, first if previous_end is None else (first - previous_end) // 2)
        tail = min(3, len(before) - last if following is None else (following[0] - last + 1) // 2)
        old_count, new_count = last - first + lead + tail, new_last - new_first + lead + tail
        old_start = first - lead + (1 if old_count else 0)
        new_start = new_first - lead + (1 if new_count else 0)
        yield f"@@ -{old_start},{old_count} +{new_start},{new_count} @@\n"
        # Text that both sides hold with different endings, wherever it sits in the hunk.
        removed: dict[str, set[str]] = defaultdict(set)
        added: dict[str, set[str]] = defaultdict(set)
        for line in before[first:last]:
            removed[line.rstrip(_LINE_ENDINGS)].add(line)
        for line in after[new_first:new_last]:
            added[line.rstrip(_LINE_ENDINGS)].add(line)
        ending_only = {text for text in removed.keys() & added.keys() if removed[text] != added[text]}
        for sign, lines, begin, stop in (
            (" ", before, first - lead, first), ("-", before, first, last),
            ("+", after, new_first, new_last), (" ", after, new_last, new_last + tail),
        ):
            for index in range(begin, stop):
                line = lines[index]
                yield sign + line
                if index == len(lines) - 1 and line[-1] not in _LINE_ENDINGS:
                    yield "\n\\ No newline at end of file\n"
                elif sign != " " and line.rstrip(_LINE_ENDINGS) in ending_only:
                    yield f"\\ Line ending: {_ending_name(line)}\n"
        previous_end, current = last, following


def _diff(*, before: bytes, after: bytes, preview: bool) -> str:
    if not preview:
        return "".join(_diff_lines(before, after))
    parts = []
    remaining = MAX_SANITIZED_STRING_CHARS
    for part in _diff_lines(before, after):
        # A clipped JSON string could lose the closing quote the redactor needs to recognize it.
        # The window can request the complete difference through its protected route.
        if len(part) > remaining:
            break
        parts.append(part)
        remaining -= len(part)
    return "".join(parts)


def notify_memory_change_after_commit(session: Session) -> None:
    # Save may capture the file inside a savepoint. Its wake belongs to the outer commit.
    if not event.contains(session, "after_commit", _notify):
        event.listen(session, "after_commit", _notify)
    session.info["memory_change_wake"] = True


def _notify(session: Session) -> None:
    if not session.in_nested_transaction() and session.info.pop("memory_change_wake", False):
        notifier_for(db_uri=bound_db_uri(session)).publish_state_change()


def comparison_version(*, session: Session, row: AskRow | None, external: MemorySlotVersion) -> MemorySlotVersion:
    from cowork.factory.memory_change_versions import memory_change_base

    if row:
        revision = row.memory_change.get("comparison_version")
        if revision is None and row.memory_change.get("initial_snapshot"):
            revision = 1
        if revision is not None:
            return session.get_one(MemorySlotVersion, (external.project_key, external.slot, revision))
    return memory_change_base(session=session, external=external)


def upsert_memory_change(*, session: Session, external: MemorySlotVersion, row: AskRow | None = None) -> bool:
    """Bind a genuine external version to its owner's single open card in the version's write transaction."""
    from cowork.factory.ask_broker import record_opening_in_transaction

    owner = row.user_id if row else factory_owner_user_id()
    if not owner or external.version == 1 or external.actor.get("kind") != "external":
        return False
    key = external.project_key
    if row is None:
        row = open_slot_card(session=session, owner=owner, slot=external.slot, key=key)
    scope = _scope(key)
    repo = key.removeprefix(REPOSITORY_KEY_PREFIX) if scope == "repository" else None
    project_id = row.project_id if row else (key if scope == "project" else _active_project(session))
    if not project_id:
        return False
    if row:
        previous = row.memory_change["external_version_id"]
        if previous.isdecimal() and len(previous) <= 19 and int(previous) >= external.version:
            return True
    writer = session.get(FactorySessionRow, external.actor["id"]) if external.actor.get("id") else None
    name = writer.projection.get("name") if writer and writer.user_id == owner and writer.project_id == project_id else None
    base = comparison_version(session=session, row=row, external=external)
    before = session.get_one(PageBlobRow, base.sha256).body
    removed = slot_removed(external)
    if removed and not before:
        # Nothing Cowork recorded is gone, so a Revert would have nothing to restore.
        if row:
            withdraw_memory_change(session=session, row=row, reason="Memory slot removed")
        return True
    change = MemoryChange(
        scope=scope, repo=repo, slot=external.slot, external_version_id=str(external.version),
        initial_snapshot=base.version == 1 and base.actor["kind"] == "external",
        suspected_writer=name, changed_at=external.created_at, removed=removed,
        diff=_diff(before=before, after=session.get_one(PageBlobRow, external.sha256).body, preview=True),
    )
    if row is None:
        identity = "\0".join([owner, key, external.slot, str(external.version)])
        ask_id = "memory-change-" + sha256(identity.encode()).hexdigest()
        # A standard goes by the name Settings gives it, such as "coding standards".
        changed = (STANDARD_REGISTRY[StandardSlot(external.slot)].description.lower() if scope == "standards"
                   else external.slot)
        summary = (f"Facts about {repo.rsplit('/', 1)[-1]} changed outside Cowork" if repo
                   else f"Your {changed} changed outside Cowork")
        card = Ask(ask_id=ask_id, kind="memory_change", summary=summary,
                   opened_at=external.created_at, memory_change=change, answerable_in=["inbox"])
        _, opened = record_opening_in_transaction(db=session, ask=card, user_id=owner, project_id=project_id,
                                                   source="sidecar")
        if not opened:
            return True
        row = session.get_one(AskRow, ask_id)
        row.memory_change = {**row.memory_change, "comparison_version": base.version}
    else:
        # The ordinary projection and stream hold only a bounded, redacted preview.
        row.memory_change = {**sanitize(change.model_dump(mode="json")), "comparison_version": base.version}
        session.add(row)
        append_in_transaction(session=session, event=AskUpdated(
            user_id=owner, project_id=project_id, source="sidecar", at=external.created_at,
            data=AskUpdatedData(ask_id=row.ask_id, opened_seq=row.opened_seq, external_version_id=str(external.version)),
        ))
    notify_memory_change_after_commit(session)
    return True


def rebind_compensated_change(*, session: Session, owner: str, recovered: MemorySlotVersion) -> None:
    """Compensation can put the reviewed bytes back under a new version number."""
    key, slot = recovered.project_key, recovered.slot
    card = open_slot_card(session=session, owner=owner, key=key, slot=slot)
    if card is None:
        return
    previous = card.memory_change["external_version_id"]
    if not previous.isdecimal() or len(previous) > 19 or int(previous) >= recovered.version:
        return
    reviewed = session.get(MemorySlotVersion, (key, slot, int(previous)))
    if reviewed and reviewed.sha256 == recovered.sha256 and slot_removed(reviewed) == slot_removed(recovered):
        recovered.actor = dict(reviewed.actor)
        if upsert_memory_change(session=session, external=recovered, row=card):
            recovered.summary = REMOVED_SLOT if slot_removed(recovered) else "Outside edit"
            session.add(recovered)


def withdraw_memory_change(*, session: Session, row: AskRow, reason: str) -> None:
    from cowork.factory.ask_broker import finish_in_transaction

    row.memory_change = {k: v for k, v in row.memory_change.items() if k != "pending_revert_at"}
    finish_in_transaction(session=session, row=row, state="withdrawn", source="sidecar", reason=reason)
    notify_memory_change_after_commit(session)


def supersede_memory_change(*, session: Session, version: MemorySlotVersion) -> None:
    """Successful Cowork publication supersedes an earlier outside edit on this slot."""
    if (owner := factory_owner_user_id()) is None:
        return
    row = open_slot_card(session=session, owner=owner, slot=version.slot, key=version.project_key)
    if row:
        previous = row.memory_change["external_version_id"]
        if previous.isdecimal() and len(previous) <= 19 and int(previous) >= version.version:
            return
        withdraw_memory_change(session=session, row=row, reason="Memory slot updated in Cowork")


def finish_memory_change(*, session: Session, row: AskRow, decision: Literal["keep", "revert"], at: datetime) -> None:
    from cowork.factory.ask_broker import finish_in_transaction

    row.decision = decision
    finish_in_transaction(session=session, row=row, state="answered", source="window", at=at)
    notify_memory_change_after_commit(session)


def read_diff(*, db_uri: str, owner: str, ask_id: str, external_version_id: str) -> MemoryChangeDiff:
    """Read the exact reviewed revision only for its signed-in owner, outside the redacted event projection."""
    with read_transaction(db_uri=db_uri) as session:
        row = session.get(AskRow, ask_id)
        if (row is None or row.user_id != owner or row.kind != "memory_change" or row.source != "sidecar"
                or row.session_id is not None or not row.memory_change):
            raise AskError(status_code=404, body={"detail": "Ask not found"})
        change = MemoryChange.model_validate(row.memory_change)
        if (row.state != "open" or change.external_version_id != external_version_id
                or not external_version_id.isdecimal() or not 0 < len(external_version_id) <= 19):
            raise stale_change()
        key = change_slot_key(row=row)
        external = session.get(MemorySlotVersion, (key, change.slot, int(external_version_id)))
        if external is None:
            raise stale_change()
        base = comparison_version(session=session, row=row, external=external)
        before = session.get_one(PageBlobRow, base.sha256).body
        after = session.get_one(PageBlobRow, external.sha256).body
    return MemoryChangeDiff(external_version_id=external_version_id, diff=_diff(before=before, after=after, preview=False))
