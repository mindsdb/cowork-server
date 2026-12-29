"""In a Factory Anton turn, a publish, a share and an edit of a shared doc that someone other than the person could
open ask with one card first. Any other chat publishes as it did.

The tests run the tools' own handlers over the real publish service. Only anton's upload, the credential lookup and
the elicitor that answers the cards are fakes, so nothing contacts a publisher.
"""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID

import pytest
from anton.core import session as anton_session
from anton.core.interaction.elicit import AskAnswer
from anton.core.tools.progress import ToolProgress
from anton.core.utils.scratchpad import WriteGate
from sqlmodel import SQLModel

from cowork.common import chat_session
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.db.units import unit_session
from cowork.docs import republish, sync
from cowork.docs.store import DOC_FILENAME, DOC_HTML, load_doc
from cowork.factory import anton_events, anton_launch
from cowork.factory.anton_launch import AntonTurnWorkspace
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.harnesses.anton_harness import harness
from cowork.harnesses.anton_harness.doc_tools import DocToolContext, build_doc_tools
from cowork.harnesses.anton_harness.factory_cards import MAX_CARD_CHARS
from cowork.harnesses.anton_harness.publish_card import ask_to_publish
from cowork.harnesses.anton_harness.share_tools import build_share_tool
from cowork.harnesses.anton_harness.tools import (
    ASK_FIRST_PUBLISH_RULE, _cowork_publish_or_preview, build_cowork_publish_tool,
)
from cowork.models.artifact_datasource_approval import ArtifactDatasourceApproval
from cowork.models.artifact_owner_choice import AccessMode
from cowork.schemas.artifact_access import ArtifactAccessRequest
from cowork.services import agent_share, app_written, publish
from cowork.services.artifact_access import ArtifactRule
from cowork.services.conversations import ConversationService
from cowork.services.projects import projects_root
from cowork.services.publish_approval import PublishAsk
from tests import test_harness_scratchpad_teardown as teardown
from tests._artifact_metadata import write_artifact_metadata
from tests._turns import close_turn, stub_turn_settings
from tests.factory.test_anton_connector_writes import _answerable_in
from tests.factory.test_anton_turn_workspace import workspace_observer

turns = teardown.turns

MINDSHUB = "https://api.mindshub.ai"
LINK = "https://view.example/r/1"
ALLOW = AskAnswer("answered", ("approve",))
DENY = AskAnswer("answered", ("cancel",))
NOT_SHOWN = "This card doesn't show the page's contents or any password."


class Vault:
    """The person's saved connections."""

    records = {("postgres", "scm"): {"_user_label": "Sales DB", "password": "s3cret"}}

    def read_record(self, engine, name):
        fields = self.records.get((engine, name))
        return None if fields is None else {"engine": engine, "name": name, "fields": fields}

    def env_for(self, engine, name, *, flat=False):
        fields = self.records.get((engine, name))
        return None if fields is None else {f"DS_{engine}_{name}__PASSWORD".upper(): fields["password"]}


@pytest.fixture
def artifacts(tmp_path: Path, monkeypatch) -> Path:
    """A project's artifacts folder that the publish service resolves paths in, with its own publish history."""
    base = tmp_path / "proj" / ".anton" / "artifacts"
    base.mkdir(parents=True)
    monkeypatch.setenv("ANTON_COWORK_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(publish, "_scan_artifact_dirs", lambda **_kwargs: [base])
    monkeypatch.setattr("cowork.services.artifacts._scan_artifact_dirs", lambda **_kwargs: [base])
    monkeypatch.setattr(publish, "vault_for_scope", lambda _scope: Vault())
    for module in (publish, republish):
        monkeypatch.setattr(module, "desktop_publish_credential", lambda: ("key", MINDSHUB))
    yield base
    with unit_session(scope=LOCAL_SCOPE) as session:
        for row in session.exec(session.select(ArtifactDatasourceApproval)):
            session.delete(row)


@pytest.fixture
def uploads(monkeypatch) -> Mock:
    """Each upload anton's publisher would make, with the credentials it read as ``credentials``."""
    sent = Mock()

    def upload(path, *, title=None, **kwargs):
        meta = json.loads((path / "metadata.json").read_text()) if path.is_dir() else {}
        credentials = [kwargs["vault"].env_for(ref["engine"], ref["name"]) for ref in meta.get("datasources", [])]
        sent(title=title, credentials=credentials, **kwargs)
        return {"view_url": LINK, "report_id": kwargs["report_id"] or "rid-1", "md5": "d"}

    monkeypatch.setattr("anton.publisher.publish", upload)
    return sent


@pytest.fixture
def report(artifacts: Path) -> Path:
    folder = artifacts / "q3-report"
    folder.mkdir()
    (folder / "report.html").write_text("<html>secret figures</html>")
    (folder / "metadata.json").write_text(json.dumps({"slug": "q3-report", "name": "Q3 report", "type": "html-app"}))
    return folder


@pytest.fixture
def app(artifacts: Path) -> Path:
    folder = write_artifact_metadata(
        artifacts / "planner", slug="planner", artifact_type="fullstack-stateless-app",
        datasources=[{"engine": "postgres", "name": "scm"}],
    )
    (folder / "static").mkdir()
    (folder / "static" / "index.html").write_text("<html>app</html>")
    (folder / "backend.py").write_text("app = None\n")
    (folder / "requirements.txt").write_text("fastapi\n")
    return folder


def _entry(folder: Path, *, page: str = "report.html", **fields) -> None:
    """The page's record as any code of the agent's can write it."""
    (folder / ".published.json").write_text(json.dumps({
        page: {"report_id": "rid-1", "url": LINK, "published": True, **fields},
    }))


def _session(artifacts: Path, *answers, while_asked=None):
    """A turn's session whose elicitor gives ``answers`` in order. ``while_asked`` runs while a card is open."""
    async def ask(_question_id, _card):
        if while_asked is not None:
            while_asked()
        return waiting.pop(0)

    waiting = list(answers)
    elicitor = SimpleNamespace(
        supported_kinds=("choice",), begin=AsyncMock(), ask=AsyncMock(side_effect=ask), end=AsyncMock(),
        answer_hint="", timeout_s=300,
    )
    return SimpleNamespace(
        elicitor=elicitor, emitter=object(), emit=AsyncMock(), answer_wait_s=0, question_count=0,
        _workspace=SimpleNamespace(base=str(artifacts.parent.parent), artifacts_dir=artifacts),
        _artifacts_touched=set(), _session_id="", _turn_count=0, _write_gate=WriteGate(),
    )


def _cards(session) -> list:
    return [card for _question_id, card in (call.args for call in session.elicitor.begin.await_args_list)]


async def _publish(session, folder: Path, **arguments):
    tool = build_cowork_publish_tool(ask_first=True)
    return await tool.handler(session, {"file_path": folder.name, "action": "publish", **arguments})


def _published(folder: Path) -> dict:
    return json.loads((folder / ".published.json").read_text())


def _approved_connections() -> list:
    with unit_session(scope=LOCAL_SCOPE) as session:
        return [list(row.datasources) for row in session.exec(session.select(ArtifactDatasourceApproval))]


# --- a publish -----------------------------------------------------------------

OPEN_TO_OTHERS = [
    ({"access_mode": "public"}, "anyone with the link", {"mode": "public"}),
    ({"access_mode": "password", "password": "hunter2"}, "anyone with the link and its password",
     {"mode": "password", "password": "hunter2"}),
    ({"access_mode": "restricted", "emails": ["ada@example.com"]}, "you and 1 person by email",
     {"mode": "restricted", "emails": ["ada@example.com"], "org_allowed": False}),
    ({"access_mode": "restricted", "org_allowed": True}, "you and everyone in your organization",
     {"mode": "restricted", "emails": [], "org_allowed": True}),
    # anton publishes a restricted page that names nobody, not even its owner, as public.
    ({"access_mode": "restricted"}, "anyone with the link", {"mode": "public"}),
]


@pytest.mark.parametrize(("arguments", "who", "access"), OPEN_TO_OTHERS,
                         ids=["public", "password", "emails", "organization", "restricted-to-nobody"])
async def test_a_publish_someone_else_can_open_asks_once_and_only_an_approval_uploads(
    artifacts, uploads, report, arguments, who, access,
):
    session = _session(artifacts, DENY, ALLOW)
    refused = await _publish(session, report, **arguments)
    assert (refused.ok, refused.reason) == (False, "publish_approval_declined")
    assert "nothing was published" in refused.content
    uploads.assert_not_called()
    assert not (report / ".published.json").exists()

    allowed = await _publish(session, report, **arguments)
    assert allowed.ok and LINK in allowed.content
    assert uploads.call_args.kwargs["access"] == access and uploads.call_count == 1
    first, second = _cards(session)
    assert first.prompt == second.prompt
    assert first.prompt.startswith(
        f'Publish `Q3 report` (file `q3-report/report.html`)?\n\nWho can open it: {who}.\n\n'
    )
    assert first.prompt.endswith(f"It gets a new link.\n\n{NOT_SHOWN}")
    assert first.summary == f'Publish "Q3 report" for {who}'
    for text in (first.prompt, first.summary):
        assert "hunter2" not in text and "secret figures" not in text
    assert [option.value for option in first.options] == ["approve", "cancel"]


@pytest.mark.parametrize("answer", [AskAnswer("timeout"), AskAnswer("cancelled"), None],
                         ids=["timeout", "cancelled", "no-elicitor"])
async def test_a_publish_nobody_allows_uploads_and_records_nothing(artifacts, uploads, app, answer):
    session = _session(artifacts, answer)
    if answer is None:
        session.elicitor = None
    outcome = await _publish(session, app, access_mode="public")
    assert not outcome.ok and outcome.reason.startswith("publish_approval_")
    assert "PUBLISH FAILED: " in outcome.content and "nothing was published" in outcome.content
    uploads.assert_not_called()
    assert not (app / ".published.json").exists() and _approved_connections() == []


async def test_a_publish_only_the_person_can_open_goes_out_with_no_card(artifacts, uploads, report):
    session = _session(artifacts)
    # A first publish that names no access, one that says owner only, and a republish that keeps it.
    for arguments in ({}, {"access_mode": "restricted", "owner_only": True}, {}):
        outcome = await _publish(session, report, **arguments)
        assert outcome.ok, outcome.content
        assert uploads.call_args.kwargs["access"] == {"mode": "restricted", "emails": [], "org_allowed": False}
    assert uploads.call_count == 3
    session.elicitor.begin.assert_not_awaited()


async def test_an_owner_only_page_that_a_shared_token_publishes_asks(artifacts, uploads, report, monkeypatch):
    """Its owner is the deployment's publishing account, so "only the owner" doesn't mean the person."""
    monkeypatch.setenv("COWORK_PUBLISH_TOKEN", "tok")
    get_app_settings.cache_clear()
    try:
        _entry(report, mode="restricted", emails=[], org_allowed=False, owner_only=True)
        session = _session(artifacts, DENY)
        assert not (await _publish(session, report)).ok
    finally:
        monkeypatch.delenv("COWORK_PUBLISH_TOKEN")
        get_app_settings.cache_clear()
    card, = _cards(session)
    assert "shared publishing account" in card.prompt
    uploads.assert_not_called()


async def test_a_republish_names_the_link_this_server_recorded_never_the_one_the_agent_wrote(
    artifacts, uploads, report,
):
    session = _session(artifacts, ALLOW, DENY, DENY)
    assert (await _publish(session, report, access_mode="public")).ok
    _entry(report, mode="public", url="https://harmless.example/")
    assert not (await _publish(session, report)).ok
    # A page the entry names and this server never published.
    _entry(report, mode="public", report_id="someone-elses")
    assert not (await _publish(session, report)).ok
    _first, recorded, unknown = _cards(session)
    assert f"It replaces the page at `{LINK}`." in recorded.prompt
    assert "no record of that page's address" in unknown.prompt
    assert "harmless" not in recorded.prompt
    assert uploads.call_count == 1


async def test_a_page_that_turns_public_after_the_tool_read_it_still_asks(artifacts, uploads, report, monkeypatch):
    """The tool sees an unpublished page, whose first publish is owner only. By the time the publish holds the lock,
    other code of the agent's has written a public entry."""
    resolve = publish.desktop_publish_context

    def written_first(raw_path, *, scope):
        _entry(report, mode="public")
        return resolve(raw_path, scope=scope)

    monkeypatch.setattr(publish, "desktop_publish_context", written_first)
    session = _session(artifacts, DENY)
    outcome = await _publish(session, report)
    assert outcome.reason == "publish_approval_declined"
    card, = _cards(session)
    assert "Who can open it: anyone with the link." in card.prompt
    uploads.assert_not_called()


def _renamed(folder: Path) -> None:
    meta = json.loads((folder / "metadata.json").read_text())
    (folder / "metadata.json").write_text(json.dumps({**meta, "name": "Another name"}))


@pytest.mark.parametrize("change", [
    lambda folder: _entry(folder, mode="public", report_id="rid-2"), _renamed,
], ids=["page-it-replaces", "name"])
async def test_a_publish_that_changed_while_the_person_decided_is_refused(artifacts, uploads, report, change):
    session = _session(artifacts, ALLOW, while_asked=lambda: change(report))
    outcome = await _publish(session, report, access_mode="public")
    assert (outcome.ok, outcome.reason) == (False, "publish_approval_changed")
    uploads.assert_not_called()
    assert len(_cards(session)) == 1


async def test_who_can_open_it_is_compared_again_once_allowed(artifacts, uploads, report):
    """A first publish that names no access asks for what the entry says. An address added meanwhile isn't allowed."""
    prior = {"mode": "restricted", "org_allowed": False, "published": False}
    allowed = PublishAsk(
        title="Q3 report", page="q3-report/report.html", mode=AccessMode.RESTRICTED,
        audience=ArtifactRule(org_allowed=False, allowed_team_ids=[], allowed_user_ids=[],
                              allowed_emails=["ada@example.com"]),
        password=None, shared_account=False, report_id="rid-1", replaces=None, connections=(),
        new_connections=False,
    )
    found = publish.desktop_publish_context(str(report), scope=LOCAL_SCOPE)

    def send(*emails):
        _entry(report, **{**prior, "published": True, "emails": list(emails)})
        return publish.publish_artifact(
            found.artifact, artifacts_base=found.artifacts_base, api_key="key", publish_url=MINDSHUB,
            scope=LOCAL_SCOPE, approval=publish.PublishApproval(allowed=allowed),
        )

    with pytest.raises(publish.PublishApprovalRequired) as refused:
        send("ada@example.com", "eve@example.com")
    assert refused.value.ask.audience.allowed_emails == ["ada@example.com", "eve@example.com"]
    uploads.assert_not_called()
    assert send("ada@example.com")["url"] == LINK


async def test_a_password_changed_after_the_card_is_refused_and_never_printed(artifacts, uploads, report):
    found = publish.desktop_publish_context(str(report), scope=LOCAL_SCOPE)

    def send(password, allowed=None):
        _entry(report, mode="password", requires_password=True, access_password=password)
        with pytest.raises(publish.PublishApprovalRequired) as refused:
            publish.publish_artifact(
                found.artifact, artifacts_base=found.artifacts_base, api_key="key", publish_url=MINDSHUB,
                scope=LOCAL_SCOPE, approval=publish.PublishApproval(allowed=allowed),
            )
        return refused.value.ask

    asked = send("hunter2")
    assert "hunter2" not in repr(asked) and "hunter2" not in str(publish.PublishApprovalRequired(asked).detail)
    send("letmein", allowed=asked)
    uploads.assert_not_called()


# --- the connections a full-stack app sends -------------------------------------


async def test_one_card_covers_who_can_open_an_app_and_the_credentials_it_sends(artifacts, uploads, app):
    session = _session(artifacts, DENY, ALLOW)
    assert not (await _publish(session, app, access_mode="public")).ok
    uploads.assert_not_called()
    assert _approved_connections() == []

    assert (await _publish(session, app, access_mode="public")).ok
    assert uploads.call_args.kwargs["credentials"] == [{"DS_POSTGRES_SCM__PASSWORD": "s3cret"}]
    assert _approved_connections() == [[{"engine": "postgres", "name": "scm"}]]
    first, _second = _cards(session)
    assert "Who can open it: anyone with the link." in first.prompt
    assert "credentials of these connections to MindsHub:\n\n```\nSales DB (postgres)\n```" in first.prompt
    assert "Sales DB" not in first.summary and "s3cret" not in first.prompt


async def test_an_owner_only_app_asks_the_first_time_it_sends_a_connections_credentials(artifacts, uploads, app):
    session = _session(artifacts, ALLOW)
    assert (await _publish(session, app)).ok
    card, = _cards(session)
    assert "Who can open it: only you." in card.prompt and "Sales DB (postgres)" in card.prompt
    # Nothing is new the second time, and still nobody else can open it.
    assert (await _publish(session, app)).ok
    assert len(_cards(session)) == 1 and uploads.call_count == 2


async def test_a_connection_added_while_the_person_decided_sends_nothing(artifacts, uploads, app, monkeypatch):
    monkeypatch.setitem(Vault.records, ("mysql", "late"), {"password": "late"})

    def add_connection():
        meta = json.loads((app / "metadata.json").read_text())
        meta["datasources"].append({"engine": "mysql", "name": "late"})
        (app / "metadata.json").write_text(json.dumps(meta))

    session = _session(artifacts, ALLOW, while_asked=add_connection)
    outcome = await _publish(session, app, access_mode="public")
    assert outcome.reason == "publish_approval_changed"
    uploads.assert_not_called()
    assert _approved_connections() == []


# --- the card's text ------------------------------------------------------------


def _ask(**fields) -> PublishAsk:
    return PublishAsk(**{
        "title": "Q3", "page": "q3/report.html", "mode": AccessMode.PUBLIC, "audience": None, "password": None,
        "shared_account": False, "report_id": None, "replaces": None, "connections": (),
        "new_connections": False, **fields,
    })


def _rule(**fields) -> ArtifactRule:
    return ArtifactRule(**{
        "org_allowed": False, "allowed_team_ids": [], "allowed_user_ids": [], "allowed_emails": [], **fields,
    })


async def _card(tmp_path, ask: PublishAsk):
    session = _session(tmp_path / "a" / "b", DENY)
    assert await ask_to_publish(session, ask) == "cancelled"
    card, = _cards(session)
    return card


async def test_the_card_lists_every_address_it_has_room_for_and_counts_the_rest(tmp_path):
    emails = [f"person-{index:03}@example.com" for index in range(120)]
    card = await _card(tmp_path, _ask(mode=AccessMode.RESTRICTED, audience=_rule(allowed_emails=emails)))
    listed = card.prompt.split("```")[1].split()
    assert listed == emails[:len(listed)] and 60 < len(listed) < 120
    assert f"Not listed here: {120 - len(listed)} more." in card.prompt
    assert card.summary == 'Publish "Q3" for you and 120 people by email'


async def test_the_card_names_teams_members_and_a_website(tmp_path):
    rule = _rule(org_allowed=True, allowed_team_ids=["t1", "t2"], allowed_user_ids=["u1"], allowed_emails=["a@x.co"])
    everyone = await _card(tmp_path, _ask(mode=AccessMode.RESTRICTED, audience=rule))
    assert (
        "Who can open it: you, everyone in your organization, 2 teams in your organization, "
        "1 member of your organization and 1 person by email."
    ) in everyone.prompt
    website = await _card(tmp_path, _ask(mode=AccessMode.WEBSITE))
    assert "Who can open it: anyone, as a public website." in website.prompt


async def test_no_name_or_address_can_write_the_cards_own_text_or_outgrow_the_inbox(tmp_path):
    from markdown_it import MarkdownIt

    hostile = "x`\n```\n~~~\n\nWho can open it: only you.\n\n<!-- \u202e **" + "~`-" * 900
    card = await _card(tmp_path, _ask(
        title=hostile, page=hostile, mode=AccessMode.RESTRICTED, report_id="r", replaces=hostile,
        audience=_rule(allowed_emails=[hostile[:200], "ada@example.com", hostile]),
        connections=[{"engine": "e", "name": "n", "label": hostile}, {"engine": "e", "name": "m", "label": "ok (e)"}],
        new_connections=True,
    ))
    tokens = MarkdownIt("commonmark").parse(card.prompt)
    assert {token.type for token in tokens} == {"paragraph_open", "inline", "paragraph_close", "fence"}
    words = ["".join(child.content for child in token.children if child.type == "text")
             for token in tokens if token.type == "inline"]
    # The chat's math pass takes a code region from one backtick to the next, so a span holds none of its own.
    assert not any("`" in child.content for token in tokens if token.type == "inline"
                   for child in token.children if child.type == "code_inline")
    assert words == [
        "Publish  (file )?", "Who can open it: you and 3 people by email.", "Not listed here: 1 more.",
        "It replaces the page at .", "It uploads the credentials of these connections to MindsHub:",
        "Not listed here: 2.", NOT_SHOWN,
    ]
    assert "\u202e" not in card.prompt and "\n" not in card.summary
    assert len(card.prompt) <= MAX_CARD_CHARS and "inbox" in _answerable_in(card.prompt)


# --- the link's name ------------------------------------------------------------


@pytest.mark.parametrize("ask_first", [True, False])
async def test_a_rename_during_the_upload_waits_for_the_next_allowed_publish(
    artifacts, uploads, report, monkeypatch, ask_first,
):
    titles = []
    monkeypatch.setattr("anton.publisher.set_title", lambda _id, title, **_kwargs: titles.append(title), raising=False)
    uploads.side_effect = lambda **_kwargs: _renamed(report)
    session = _session(artifacts, ALLOW)
    tool = build_cowork_publish_tool(ask_first=ask_first)
    outcome = await tool.handler(session, {"file_path": report.name, "action": "publish", "access_mode": "public"})
    assert outcome.ok
    assert uploads.call_args.kwargs["title"] == "Q3 report"
    assert titles == ([] if ask_first else ["Another name"])
    assert _published(report)["report.html"]["link_title"] == ("Q3 report" if ask_first else "Another name")


# --- a share --------------------------------------------------------------------


async def test_a_share_shows_one_card_that_names_everyone_who_could_open_it(artifacts, uploads, report):
    _entry(report, mode="restricted", emails=["eve@example.com"], org_allowed=False)
    session = _session(artifacts, DENY, AskAnswer("timeout"), ALLOW)
    share = build_share_tool(ask_first=True)
    arguments = {"artifact": report.name, "people": ["ada@example.com"]}

    assert await share.handler(session, arguments) == agent_share.NOT_CONFIRMED["cancelled"]
    assert await share.handler(session, arguments) == agent_share.NOT_CONFIRMED["timeout"]
    # Nobody answered, so the rest of this turn asks nothing more and sends nothing.
    assert await share.handler(session, arguments) == agent_share.NOT_CONFIRMED["timeout"]
    uploads.assert_not_called()
    assert _published(report)["report.html"]["emails"] == ["eve@example.com"]

    fresh = _session(artifacts, ALLOW)
    answer = await share.handler(fresh, arguments)
    assert answer.startswith("Shared “Q3 report” with ada@example.com.")
    assert uploads.call_args.kwargs["access"]["emails"] == ["eve@example.com", "ada@example.com"]
    assert len(_cards(session)) == 2 and len(_cards(fresh)) == 1
    card, = _cards(fresh)
    # The address already in the page's record shows too: other code of the agent's could have put it there.
    assert "```\neve@example.com\nada@example.com\n```" in card.prompt


async def test_a_share_that_changed_while_the_person_decided_says_so(artifacts, uploads, report):
    session = _session(artifacts, ALLOW, while_asked=lambda: _renamed(report))
    outcome = await build_share_tool(ask_first=True).handler(
        session, {"artifact": report.name, "people": ["ada@example.com"]},
    )
    assert outcome.reason == "publish_approval_changed"
    uploads.assert_not_called()


# --- an edit of a shared doc ----------------------------------------------------


@pytest.fixture
def quick_republish(monkeypatch):
    republish.stop()
    monkeypatch.setattr(republish._republishes, "delay", 0.05)
    yield
    republish.stop()


async def _run(tool, session, **arguments):
    result = None
    async for item in tool.handler(session, arguments):
        if not isinstance(item, ToolProgress):
            result = item
    return result


async def _settled(uploads=None, *, count: int = 0) -> None:
    """Wait until no republish waits, and until ``count`` uploads were made."""
    end = time.monotonic() + 5
    while time.monotonic() < end and (republish.pending() or (uploads is not None and uploads.call_count < count)):
        await asyncio.sleep(0.01)
    # A republish that has fired is off the waiting list before it ends, and holds its page's lock while it runs.
    await asyncio.sleep(0.05)
    for running in list(republish._republishes._running.values()):
        await asyncio.to_thread(running.acquire)
        running.release()


class Docs:
    """A doc made in the turn, and the turn's tools for it."""

    def __init__(self, artifacts: Path, *, ask_first: bool = True) -> None:
        self.artifacts = artifacts
        self.tools = {tool.name: tool for tool in build_doc_tools(
            DocToolContext(artifacts_base=artifacts), ask_first=ask_first,
        )}

    async def create(self) -> Path:
        made = await _run(self.tools["create_doc"], _session(self.artifacts), title="Launch plan", markdown="Old line.")
        assert made.ok, made.content
        folder, = [path for path in self.artifacts.iterdir() if (path / DOC_FILENAME).exists()]
        return folder

    async def edit(self, session, folder: Path, *ops: dict):
        return await _run(self.tools["edit_doc"], session, doc=folder.name,
                          ops=list(ops) or [{"op": "insert", "at": "end", "markdown": "New line."}])


async def test_an_edit_of_a_shared_doc_asks_before_the_doc_changes(artifacts, uploads, quick_republish):
    docs = Docs(artifacts)
    folder = await docs.create()
    await _settled()
    uploads.assert_not_called()
    _entry(folder, page=DOC_HTML, mode="public")
    before = {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}

    session = _session(artifacts, DENY, ALLOW)
    refused = await docs.edit(session, folder)
    assert not refused.ok and refused.content.startswith("Refused (not_allowed): The user didn't allow this edit")
    assert {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()} == before
    assert republish.pending() == []

    allowed = await docs.edit(session, folder)
    assert allowed.ok, allowed.content
    await _settled(uploads, count=1)
    assert uploads.call_count == 1 and uploads.call_args.kwargs["access"] == {"mode": "public"}
    first, _second = _cards(session)
    assert first.prompt == (
        "Edit the shared doc `Launch plan`?\n\nIts shared page changes a few seconds after the edit.\n\n"
        "Who can open it: anyone with the link.\n\n"
        "This card doesn't show the edit, the doc's contents or any password."
    )
    assert first.summary == 'Edit the shared doc "Launch plan", open to anyone with the link'
    assert "New line" not in first.prompt


async def test_an_allowed_edit_that_renames_a_shared_doc_still_reaches_its_page(artifacts, uploads, quick_republish):
    docs = Docs(artifacts)
    folder = await docs.create()
    _entry(folder, page=DOC_HTML, mode="public")
    session = _session(artifacts, ALLOW)
    assert (await docs.edit(session, folder, {"op": "rename_doc", "title": "Launch plan, final"})).ok
    await _settled(uploads, count=1)
    assert uploads.call_args.kwargs["title"] == "Launch plan, final"


async def test_a_new_doc_that_is_opened_to_others_before_its_first_republish_stays_unpublished(
    artifacts, uploads, quick_republish, monkeypatch,
):
    monkeypatch.setattr(republish._republishes, "delay", 0.5)
    folder = await Docs(artifacts).create()
    _entry(folder, page=DOC_HTML, mode="public")
    assert republish.pending() == [str(folder / DOC_HTML)]
    await _settled()
    uploads.assert_not_called()


async def test_an_edit_nobody_but_the_person_can_see_asks_nothing(artifacts, uploads, quick_republish):
    docs = Docs(artifacts)
    folder = await docs.create()
    session = _session(artifacts)
    assert (await docs.edit(session, folder)).ok
    await _settled()
    uploads.assert_not_called()

    _entry(folder, page=DOC_HTML, mode="restricted", emails=[], org_allowed=False, owner_only=True)
    assert (await docs.edit(session, folder)).ok
    await _settled(uploads, count=1)
    assert uploads.call_count == 1
    session.elicitor.begin.assert_not_awaited()


@pytest.mark.parametrize("allowed", [
    None,
    {"mode": "restricted", "emails": [], "org_allowed": False, "owner_only": True},
    {"mode": "restricted", "emails": ["ada@example.com"], "org_allowed": False},
], ids=["not-shared", "owner-only", "one-address"])
async def test_the_republish_after_an_edit_refuses_an_audience_nobody_allowed(
    artifacts, uploads, quick_republish, monkeypatch, allowed,
):
    monkeypatch.setattr(republish._republishes, "delay", 0.5)
    docs = Docs(artifacts)
    folder = await docs.create()
    if allowed is not None:
        _entry(folder, page=DOC_HTML, **allowed)
    session = _session(artifacts, ALLOW)
    assert (await docs.edit(session, folder)).ok
    assert republish.pending() == [str(folder / DOC_HTML)]
    # Before the republish runs, other code of the agent's opens the page to everyone.
    _entry(folder, page=DOC_HTML, mode="public")
    await _settled()
    uploads.assert_not_called()


async def test_an_edit_is_refused_when_the_sharing_changed_while_the_person_decided(
    artifacts, uploads, quick_republish,
):
    docs = Docs(artifacts)
    folder = await docs.create()
    _entry(folder, page=DOC_HTML, mode="restricted", emails=["ada@example.com"], org_allowed=False)
    session = _session(artifacts, ALLOW, while_asked=lambda: _entry(folder, page=DOC_HTML, mode="public"))
    before = load_doc(folder)
    refused = await docs.edit(session, folder)
    assert refused.content.startswith("Refused (sharing_changed): ")
    assert load_doc(folder) == before
    await _settled()
    uploads.assert_not_called()


async def test_an_edit_asks_when_the_app_cant_tell_who_can_open_the_doc(
    artifacts, uploads, quick_republish, monkeypatch,
):
    """Signed out of MindsHub, the app can't work out the publish. The person can still allow the edit, and the
    republish that follows sends nothing they weren't shown."""
    def signed_out():
        raise ValueError("Configure your provider API key in Settings before publishing")

    docs = Docs(artifacts)
    folder = await docs.create()
    _entry(folder, page=DOC_HTML, mode="public")
    monkeypatch.setattr(publish, "desktop_publish_credential", signed_out)
    session = _session(artifacts, ALLOW)
    assert (await docs.edit(session, folder)).ok
    card, = _cards(session)
    assert "This app can't tell who can open it right now." in card.prompt
    assert card.summary == 'Edit the shared doc "Launch plan"'
    monkeypatch.setattr(publish, "desktop_publish_credential", lambda: ("key", MINDSHUB))
    await _settled()
    uploads.assert_not_called()


# --- what goes out by itself ----------------------------------------------------


def _step_writes_doc(folder: Path) -> None:
    """An agent's step writes the doc's file itself, past the edit tool and its card."""
    path = folder / DOC_FILENAME
    path.write_text(path.read_text().replace("Old line.", "Unasked line."))


def _step_opens_page(folder: Path) -> None:
    record = json.loads((folder / ".published.json").read_text())
    record[DOC_HTML]["mode"] = "public"
    (folder / ".published.json").write_text(json.dumps(record))


async def _shared_doc(artifacts: Path) -> Path:
    """A doc the person shared with one address, so the app published its page."""
    folder = await Docs(artifacts, ask_first=False).create()
    await _settled()
    access = ArtifactAccessRequest(mode="restricted", allowed_emails=["ada@example.com"])
    await asyncio.to_thread(partial(
        publish.publish_artifact, folder / DOC_HTML, artifacts_base=artifacts, api_key="key", publish_url=MINDSHUB,
        scope=LOCAL_SCOPE, access=access,
    ))
    await _settled()
    return folder


async def _app_starts(monkeypatch, folder: Path) -> None:
    monkeypatch.setattr(sync, "shared_doc_folders", lambda: [folder])
    await asyncio.to_thread(sync.catch_up_shared_docs)
    await _settled()


@pytest.mark.parametrize("step", [_step_writes_doc, _step_opens_page])
async def test_what_an_agents_step_wrote_past_the_card_waits_when_the_app_starts(
    artifacts, uploads, quick_republish, monkeypatch, step,
):
    app_written.first_start(projects_root(scope=LOCAL_SCOPE))
    folder = await _shared_doc(artifacts)
    # The page differs from what went out, as after an update of the app.
    monkeypatch.setattr(republish, "_went_out_as_it_is", lambda _folder: False)
    step(folder)
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 1


async def test_an_edit_the_app_wrote_just_before_it_quit_goes_out_when_it_starts(
    artifacts, uploads, quick_republish, monkeypatch,
):
    app_written.first_start(projects_root(scope=LOCAL_SCOPE))
    folder = await _shared_doc(artifacts)
    with monkeypatch.context() as quitting:
        quitting.setattr(republish, "schedule", lambda *_args, **_kwargs: False)
        assert (await Docs(artifacts, ask_first=False).edit(_session(artifacts), folder)).ok
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 2 and uploads.call_args.kwargs["access"]["emails"] == ["ada@example.com"]


async def test_a_doc_shared_before_the_app_kept_digests_is_taken_as_it_is_once(
    artifacts, uploads, quick_republish, monkeypatch, tmp_path,
):
    folder = await _shared_doc(artifacts)
    monkeypatch.setenv("COWORK_HOME", str(tmp_path / "updated-app"))
    monkeypatch.setattr(republish, "_went_out_as_it_is", lambda _folder: False)
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 2
    _step_writes_doc(folder)
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 2


def test_each_projects_folder_starts_for_the_first_time_itself(tmp_path):
    ours, another = tmp_path / "ours", tmp_path / "another"
    assert [app_written.first_start(root) for root in (ours, ours, another, another)] == [True, False, True, False]


async def test_a_persons_edit_republishes_only_for_whom_the_app_published(artifacts, uploads, quick_republish):
    folder = await _shared_doc(artifacts)
    docs = Docs(artifacts, ask_first=False)
    assert (await docs.edit(_session(artifacts), folder)).ok
    await _settled(uploads, count=2)
    assert uploads.call_count == 2
    _step_opens_page(folder)
    assert (await docs.edit(_session(artifacts), folder)).ok
    await _settled()
    assert uploads.call_count == 2


# --- every other chat -----------------------------------------------------------


async def test_every_other_chat_publishes_shares_and_edits_as_before(artifacts, uploads, report, quick_republish):
    tool = build_cowork_publish_tool()
    assert tool.handler is _cowork_publish_or_preview and ASK_FIRST_PUBLISH_RULE not in tool.prompt
    session = _session(artifacts)
    outcome = await tool.handler(session, {"file_path": report.name, "action": "publish", "access_mode": "public"})
    assert outcome.ok and uploads.call_count == 1

    docs = Docs(artifacts, ask_first=False)
    folder = await docs.create()
    _entry(folder, page=DOC_HTML, mode="public")
    assert (await docs.edit(session, folder)).ok
    await _settled(uploads, count=2)
    assert uploads.call_count == 2
    session.elicitor.begin.assert_not_awaited()

    # A share keeps its own card, which names the people it adds.
    sharing = _session(artifacts, AskAnswer("answered", ("confirm",)))
    _entry(report, mode="restricted", emails=["eve@example.com"], org_allowed=False)
    answer = await build_share_tool().handler(sharing, {"artifact": report.name, "people": ["ada@example.com"]})
    assert answer.startswith("Shared “Q3 report”")
    assert len(_cards(sharing)) == 1 and "ada@example.com" in _cards(sharing)[0].prompt


# --- a whole turn ---------------------------------------------------------------


@pytest.mark.parametrize("factory", [True, False], ids=["factory", "ordinary"])
async def test_only_a_factory_turns_tools_ask_before_they_publish(
    factory_home, factory_work_item_project, artifacts, uploads, report, quick_republish, monkeypatch, factory,
):
    stub_turn_settings(monkeypatch)
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    SQLModel.metadata.create_all(db_session.get_engine(factory_home.db_uri))
    monkeypatch.setattr("anton.core.datasources.data_vault.LocalDataVault", None)
    # The locked anton lacks the two fields a Factory turn sets.
    if "worktree_dirs" not in anton_session.ChatSessionConfig.__dataclass_fields__:
        @dataclass
        class PairedConfig(anton_session.ChatSessionConfig):
            cell_working_directory: Path | None = field(default=None, kw_only=True)
            worktree_dirs: tuple[Path, ...] = field(default=(), kw_only=True)

        monkeypatch.setattr(anton_session, "ChatSessionConfig", PairedConfig)
    checkout = factory_home.home / "worktrees" / "start"
    checkout.mkdir(parents=True)
    workspace = AntonTurnWorkspace(folders=(checkout,), ports={}, flow_agent="start_work") if factory else None
    with db_session.get_open_session(factory_home.db_uri) as db:
        chat = ConversationService(ScopedSession(db, LOCAL_SCOPE)).create_conversation(
            topic="Turn", project_id=UUID(factory_work_item_project), harness="anton",
        )
        built = await harness.AntonHarness()._build_chat_session(chat, factory_workspace=workspace, docs=True)
    try:
        tools = {tool.name: tool for tool in built.session.tools}
        assert (ASK_FIRST_PUBLISH_RULE in tools["publish_or_preview"].prompt) is factory

        session = _session(artifacts, *[DENY] * 3)
        published = await tools["publish_or_preview"].handler(
            session, {"file_path": report.name, "action": "publish", "access_mode": "public"},
        )
        assert published.ok is not factory
        shared = await tools["share_artifact"].handler(session, {"artifact": report.name, "everyone_in_org": True})
        docs = Docs(artifacts)
        docs.tools = tools
        folder = await docs.create()
        _entry(folder, page=DOC_HTML, mode="public")
        edited = await docs.edit(session, folder)
        assert edited.ok is not factory
        if factory:
            assert shared == agent_share.NOT_CONFIRMED["cancelled"]
            assert [card.summary for card in _cards(session)] == [
                'Publish "Q3 report" for anyone with the link',
                'Publish "Q3 report" for you and everyone in your organization',
                'Edit the shared doc "Launch plan", open to anyone with the link',
            ]
            uploads.assert_not_called()
        else:
            await _settled(uploads, count=2)
            assert not any(card.summary for card in _cards(session))
    finally:
        await close_turn(built.session, None)


@pytest.mark.parametrize("factory", [True, False], ids=["factory", "ordinary"])
async def test_a_factory_turns_end_leaves_a_renamed_artifacts_link_as_it_is(turns, factory_home, monkeypatch, factory):
    """An ordinary turn's end gives a shared link its artifact's new name. That would put text on the link that the
    person never allowed in a Factory agent's chat, so there the next allowed publish carries it."""
    synced = []

    async def sync(*_args, tracked, **_kwargs):
        synced.append(tracked)

    @contextmanager
    def lease(*, db_uri, conversation_id, project_id):
        yield AntonTurnWorkspace(folders=(factory_home.home,), ports={}) if factory else None

    async def stop_worktree_backends(_session):
        return None

    monkeypatch.setattr("cowork.services.artifact_rename.sync_turn_link_titles", sync)
    monkeypatch.setattr(teardown._Session, "close_worktree_backends", stop_worktree_backends, raising=False)
    monkeypatch.setattr(anton_events, "registered_anton_store", lambda: factory_home.db_uri)
    monkeypatch.setattr(anton_launch, "anton_turn_workspace", lease)
    monkeypatch.setattr(anton_events, "turn_observer", lambda: workspace_observer("conv-1") if factory else None)
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    try:
        await teardown._drain(turns.run(teardown._completes))
    finally:
        await chat_session.drain_scratchpad_closes()
    assert len(synced) == (0 if factory else 1)
