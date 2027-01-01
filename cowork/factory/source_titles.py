"""Read the title of the Linear ticket, GitHub issue or pull request a work item starts from.

The Start box reads it before it makes the work item (``read_start_sources``), with the bare ticket ids its text holds.
A title nobody could read then is read again at launch and every ten minutes (``fill_source_titles_once``).

Each read goes through the Project's own connections, team and repositories, so a pasted link gives no access. A read
answers "not found" only when Linear itself answered without the ticket. Every failure is "could not check".
"""

import logging
import threading
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as LookupTimeout
from contextlib import closing
from functools import partial
from time import monotonic

import httpx
from pydantic import BaseModel, ConfigDict
from sqlmodel import col, select

from cowork.coding.integrations import DeveloperIntegrationService
from cowork.coding.project_models import CodeProject, selected_linear_connection
from cowork.coding.work_discovery import linear_issue_link
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.bounded_lookups import start_lookup
from cowork.factory.connector_reads import (
    _PROVIDER_ERRORS, FactoryConnectorRefusal, ProjectGitHubScope, team_issue,
)
from cowork.factory.contract import TicketRefResult
from cowork.factory.dialect import json_array_length
from cowork.factory.linear_contracts import LinearRefusal
from cowork.factory.linear_provider import LinearProvider, NamedTickets
from cowork.factory.models import FactoryWorkItemRow
from cowork.factory.notifier import notifier_for
from cowork.factory.project_connections import connector_read_scope
from cowork.factory.source_page_body import SourceTitleInvalid, normalize_source_title
from cowork.factory.ticket_ids import may_hold_ids, team_of, ticket_ids
from cowork.factory.work_item_contracts import SourceLink
from cowork.factory.work_items import settle_source_title_in_transaction
from cowork.factory.write_path import read_transaction, write_transaction

logger = logging.getLogger(__name__)

#: The longest a Create waits for Linear and GitHub together.
SOURCE_READ_SECONDS = 3.0
#: The most other keys one request asks Linear about. A pasted log can hold many.
_TEAM_KEYS_MAX = 10


class SourceTitle(BaseModel):
    """One source's title. ``gone`` is True when the provider answered and has no title to give, so a later read
    can't help: the ticket isn't in the Project's team, the link names another workspace, or the title is blank."""

    model_config = ConfigDict(frozen=True)

    title: str | None = None
    gone: bool = False


class UnlinkedTicket(BaseModel):
    """A bare ticket id that links nothing, and why. Mirrored in cowork's src/shared/factory-contract.ts."""

    model_config = ConfigDict(frozen=True)

    ref: str
    result: TicketRefResult


class StartSources(BaseModel):
    """What the providers answered for one Start text."""

    model_config = ConfigDict(frozen=True)

    #: The title of the work item's first source: the first pasted link's, else the first bare id's ticket's. None
    #: when that one couldn't be read, since a second source's title never stands in for it.
    title: str | None = None
    #: The tickets the text's bare ids name, in text order.
    tickets: tuple[SourceLink, ...] = ()
    unlinked: tuple[UnlinkedTicket, ...] = ()


def _clean(title: str) -> SourceTitle:
    """A provider's title on one line with no hidden characters. Anyone can write a public issue's title."""
    try:
        return SourceTitle(title=normalize_source_title(title=title))
    except (SourceTitleInvalid, UnicodeEncodeError):
        return SourceTitle(gone=True)


def clean_title(title: str | None) -> str | None:
    return _clean(title).title if title is not None else None


def _read_linear(*, project: CodeProject, connection: str, team: str, refs: list[str], team_keys: list[str]) -> NamedTickets:
    with LinearProvider(project=project, connection=connection, team=team, sources=[]) as provider:
        provider.integrations.client.timeout = httpx.Timeout(SOURCE_READ_SECONDS)
        return provider.named_tickets(refs=refs, team_keys=team_keys)


def _read_github(*, project: CodeProject, source: SourceLink) -> SourceTitle:
    repo, _, number = source.ref.rpartition("#")
    target, connection = ProjectGitHubScope(project=project).binding(repo=repo, origin="https://github.com")
    with closing(DeveloperIntegrationService(LOCAL_SCOPE)) as integrations:
        integrations.client.timeout = httpx.Timeout(SOURCE_READ_SECONDS)
        answer = integrations.project_repository_get(
            project=project, origin=target.origin, repo=target.repo, connection_name=connection,
            path=("pulls" if source.kind == "pull_request" else "issues", number),
        )
    return _clean(answer.json()["title"])


def _linear_title(*, source: SourceLink, named: NamedTickets) -> SourceTitle:
    """The linked ticket's title. Two Linear workspaces can share a team key, so the ticket must be the link's own."""
    issue = named.issues.get(source.ref)
    if issue is None or linear_issue_link(issue.url, source.ref) != linear_issue_link(source.url, source.ref):
        return SourceTitle(gone=True)
    return _clean(issue.title)


class _Deadline:
    """One time limit over reads that run at the same time."""

    def __init__(self, seconds: float) -> None:
        self._end = monotonic() + seconds

    def answer[T](self, lookup: Future[T] | None, *, what: str) -> T | None:
        """The lookup's answer, or None when it failed or ran out of time. Provider errors can hold private text, so
        the log names only their type."""
        if lookup is None:
            return None
        try:
            return lookup.result(timeout=max(0.0, self._end - monotonic()))
        except LookupTimeout:
            reason = "timeout"
        except (LinearRefusal, FactoryConnectorRefusal, *_PROVIDER_ERRORS) as error:
            reason = type(error).__name__
        except Exception as error:
            logger.exception("A work item's source couldn't be read", extra={
                "event": "factory_source_unread", "source": what, "reason": type(error).__name__,
            })
            return None
        logger.warning("A work item's source couldn't be read", extra={
            "event": "factory_source_unread", "source": what, "reason": reason,
        })
        return None


def read_start_sources(
    *, db_uri: str, project_id: str, text: str, sources: list[SourceLink], known_title: str | None = None,
) -> StartSources:
    """Read the first of ``sources``, the links the Start text pastes, and the bare ticket ids beside them, in
    ``SOURCE_READ_SECONDS`` at most. ``known_title`` is the first source's title when the caller read it already."""
    first = sources[0] if sources else None
    linked = [source.ref for source in sources if source.provider == "linear"]
    # A text with no link and no id costs no read, whatever the project's team is.
    if first is None and not may_hold_ids(text):
        return StartSources()
    project, team = connector_read_scope(db_uri=db_uri, project_id=project_id)
    connection = selected_linear_connection(project.connections)
    ids = ticket_ids(text=text, team=team, linked=linked)
    title_wanted = first is not None and known_title is None
    refs = list(ids.own)
    if title_wanted and first.provider == "linear" and team_issue(identifier=first.ref, team=team):
        refs = [first.ref, *refs]
    keys = list(dict.fromkeys(team_of(ref) for ref in (*ids.others_alone, *ids.others_in_sentences)))[:_TEAM_KEYS_MAX]

    deadline = _Deadline(SOURCE_READ_SECONDS)
    linear = github = None
    if team is not None and connection is not None and (refs or keys):
        linear = start_lookup(name="start-linear", look_up=partial(
            _read_linear, project=project, connection=connection, team=team, refs=refs, team_keys=keys,
        ))
    if title_wanted and first.provider == "github":
        github = start_lookup(name="start-github", look_up=partial(_read_github, project=project, source=first))
    named = deadline.answer(linear, what="linear")
    title = known_title
    if title_wanted:
        if first.provider == "github":
            read = deadline.answer(github, what="github")
        else:
            read = _linear_title(source=first, named=named) if named is not None and first.ref in refs else None
        title = read.title if read is not None else None

    if named is None:
        unchecked = tuple(UnlinkedTicket(ref=ref, result="could_not_check") for ref in (*ids.own, *ids.others_alone))
        return StartSources(title=title, unlinked=unchecked)
    issues = [named.issues[ref] for ref in ids.own if ref in named.issues]
    # Several ids of other teams inside sentences read as a pasted log, as several of the project's own do.
    other_teams = [ref for ref in ids.others_in_sentences if team_of(ref) in named.team_keys]
    missing = [
        *(ref for ref in ids.own if ref not in named.issues),
        # A list of encodings or versions holds words alone on their lines too.
        *(ref for ref in ids.others_alone if ids.is_whole_text or team_of(ref) in named.team_keys),
        *(other_teams if len(other_teams) == 1 else ()),
    ]
    if first is None and issues:
        title = clean_title(issues[0].title)
    return StartSources(
        title=title,
        tickets=tuple(SourceLink(provider="linear", ref=issue.identifier, url=issue.url) for issue in issues),
        unlinked=tuple(UnlinkedTicket(ref=ref, result="not_found") for ref in missing),
    )


def read_source_title(*, db_uri: str, project_id: str, source: SourceLink) -> SourceTitle:
    """One source's title, read outside any write. It comes back empty when the title couldn't be read now."""
    project, team = connector_read_scope(db_uri=db_uri, project_id=project_id)
    look_up: Callable[[], SourceTitle | NamedTickets]
    if source.provider == "github":
        look_up = partial(_read_github, project=project, source=source)
    else:
        connection = selected_linear_connection(project.connections)
        if connection is None or team is None or not team_issue(identifier=source.ref, team=team):
            return SourceTitle()
        look_up = partial(_read_linear, project=project, connection=connection, team=team, refs=[source.ref], team_keys=[])
    answer = _Deadline(SOURCE_READ_SECONDS).answer(
        start_lookup(look_up=look_up, name="source-title"), what=source.provider,
    )
    if isinstance(answer, NamedTickets):
        return _linear_title(source=source, named=answer)
    return answer if answer is not None else SourceTitle()


def fill_source_titles_once(*, db_uri: str, owner: str, stop: threading.Event) -> None:
    """Give each open work item that still shows a title made from its text its first source's title, once that can be
    read. A rename, a close or another title that lands during the read wins (``settle_source_title_in_transaction``)."""
    with read_transaction(db_uri=db_uri) as session:
        waiting = [
            (row_id, project_id, SourceLink.model_validate(sources[0]))
            for row_id, project_id, sources in session.exec(select(
                FactoryWorkItemRow.id, FactoryWorkItemRow.project_id, FactoryWorkItemRow.sources,
            ).where(
                FactoryWorkItemRow.owner_user_id == owner, FactoryWorkItemRow.item_type == "work_item",
                col(FactoryWorkItemRow.state).in_(("draft", "in_progress")), FactoryWorkItemRow.title_from == "text",
                json_array_length(session, FactoryWorkItemRow.sources) > 0,
            ).order_by(col(FactoryWorkItemRow.created_at).desc()))
        ]
    for work_item_id, project_id, source in waiting:
        if stop.is_set():
            return
        try:
            read = read_source_title(db_uri=db_uri, project_id=project_id, source=source)
            if read.title is None and not read.gone:
                continue
            with write_transaction(db_uri=db_uri) as session:
                settle_source_title_in_transaction(
                    session=session, owner_user_id=owner, work_item_id=work_item_id, source=source, title=read.title,
                )
            notifier_for(db_uri=db_uri).publish()
        except Exception as error:
            # The next pass retries the item.
            logger.warning("A work item's source title couldn't be filled in", extra={
                "event": "factory_source_title_unfilled", "work_item_id": work_item_id, "reason": type(error).__name__,
            })
