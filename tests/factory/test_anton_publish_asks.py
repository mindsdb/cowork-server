"""In a Factory Anton turn, a publish, a share and an edit of a shared doc that someone other than the person could
open ask with one card first. Any other chat publishes as it did.

The tests run the tools' own handlers over the real publish service. Only anton's upload, the credential lookup and
the elicitor that answers the cards are fakes, so nothing contacts a publisher.
"""

from __future__ import annotations

import asyncio
import errno
import json
import time
from contextlib import contextmanager, nullcontext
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
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession, TenantScope
from cowork.db.units import unit_session
from cowork.docs import republish, store, sync
from cowork.docs.service import apply, ops_change
from cowork.docs.history import restore
from cowork.docs.images import store_image
from cowork.docs.store import DOC_FILENAME, DOC_HTML, Write, load_doc, mutate_batch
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
from cowork.models.published_page import PageClaim
from cowork.schemas.artifact_access import ArtifactAccessRequest
from cowork.services import agent_share, app_written, artifact_rename, publish
from cowork.services.artifact_access import ArtifactRule
from cowork.services.artifacts import ProjectArtifacts, delete_artifact, delete_artifact_from_source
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
PNG = b"\x89PNG\r\n\x1a\nfirst"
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


@pytest.fixture(autouse=True)
def digests(tmp_path: Path, monkeypatch) -> Path:
    """The test's own record of what the app wrote, on a computer where a Factory agent has run."""
    kept = tmp_path / "app-written"
    monkeypatch.setattr(app_written, "_folder", lambda: kept)
    app_written.note_agent_ran()
    return kept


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
    """Each upload anton's publisher would make, with the credentials it read as ``credentials`` and the page it read
    as ``page``."""
    sent = Mock()

    def upload(path, *, title=None, **kwargs):
        meta = json.loads((path / "metadata.json").read_text()) if path.is_dir() else {}
        credentials = [kwargs["vault"].env_for(ref["engine"], ref["name"]) for ref in meta.get("datasources", [])]
        sent(title=title, credentials=credentials, page=path.read_text() if path.is_file() else None, **kwargs)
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


def _share(folder: Path, **fields) -> None:
    """The doc in *folder* as the person shared it: its page's record, and the app's own digest of it."""
    _entry(folder, page=DOC_HTML, **fields)
    app_written.record(folder, {app_written.SHARING_PART: publish.shared_with(_published(folder)[DOC_HTML])})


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


@contextmanager
def _setting(monkeypatch, name: str, value: str):
    with monkeypatch.context() as patched:
        patched.setenv(name, value)
        get_app_settings.cache_clear()
        try:
            yield
        finally:
            patched.delenv(name)
            get_app_settings.cache_clear()


async def test_an_owner_only_page_that_a_shared_token_publishes_asks(artifacts, uploads, report, monkeypatch):
    """Its owner is the deployment's publishing account, so "only the owner" doesn't mean the person."""
    with _setting(monkeypatch, "COWORK_PUBLISH_TOKEN", "tok"):
        _entry(report, mode="restricted", emails=[], org_allowed=False, owner_only=True)
        session = _session(artifacts, DENY)
        assert not (await _publish(session, report)).ok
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


async def test_the_card_lists_the_files_that_go_out_with_a_page_and_not_the_others(artifacts, uploads, report):
    (report / "report.html").write_text('<html><img src="chart.png"><script src="js/app.js"></script></html>')
    (report / "chart.png").write_bytes(PNG)
    (report / "js").mkdir()
    (report / "js" / "app.js").write_text("draw()")
    (report / "notes.txt").write_text("not on the page")
    session = _session(artifacts, DENY)
    assert not (await _publish(session, report, access_mode="public")).ok
    card, = _cards(session)
    assert "It uploads these files with the page:\n\n```\nchart.png\njs/app.js\n```\n\n" in card.prompt
    assert "notes.txt" not in card.prompt and "draw()" not in card.prompt


async def test_a_file_added_to_a_page_while_the_person_decided_sends_nothing(artifacts, uploads, report):
    def add_file():
        (report / "report.html").write_text('<html><img src="chart.png"></html>')
        (report / "chart.png").write_bytes(PNG)

    outcome = await _publish(_session(artifacts, ALLOW, while_asked=add_file), report, access_mode="public")
    assert outcome.reason == "publish_approval_changed"
    assert "Who can open it, its name, its files or its connections changed" in outcome.content
    uploads.assert_not_called()


async def test_a_page_rendered_from_its_file_names_no_other_file(artifacts, uploads, report):
    meta = json.loads((report / "metadata.json").read_text())
    (report / "metadata.json").write_text(json.dumps({**meta, "type": "document", "primary": "report.md"}))
    (report / "report.html").unlink()
    (report / "report.md").write_text('# Q3\n\n<img src="chart.png">\n')
    (report / "chart.png").write_bytes(PNG)
    session = _session(artifacts, DENY)
    refused = await _publish(session, report, access_mode="public")
    assert refused.reason == "publish_approval_declined", refused.content
    card, = _cards(session)
    assert "(file `q3-report/report.md`)?" in card.prompt and "It uploads" not in card.prompt


async def test_the_card_of_an_app_names_its_folder_and_every_file_it_uploads(artifacts, uploads, app):
    (app / "notes.txt").write_text("not part of the app")
    session = _session(artifacts, DENY)
    assert not (await _publish(session, app, access_mode="public")).ok
    card, = _cards(session)
    title, folder = card.prompt.split("\n")[0].removeprefix("Publish `").removesuffix("`)?").split("` (app in `")
    assert title and folder == "planner/" and (artifacts / folder).is_dir()
    listed = card.prompt.split("It uploads these files:\n\n```\n")[1].split("\n```")[0].split("\n")
    # The publisher adds its own package beside the app's files.
    assert listed[:3] == ["backend.py", "requirements.txt", "static/index.html"]
    assert all(name.startswith("anton_state/") for name in listed[3:])


async def test_the_card_counts_the_files_it_has_no_room_for(tmp_path):
    files = [f"assets/picture-{index:03}.png" for index in range(200)]
    card = await _card(tmp_path, _ask(files=files))
    listed = card.prompt.split("```")[1].split()
    assert listed == files[:len(listed)] and 40 < len(listed) < 200
    assert f"Not listed here: {200 - len(listed)} more." in card.prompt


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
        new_connections=True, files=["a.png", *["`~<!--\n" * 40] * 40],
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
        "It replaces the page at .", "It uploads these files with the page:", "Not listed here: 35 more.",
        "It uploads the credentials of these connections to MindsHub:",
        "Not listed here: 2.", NOT_SHOWN,
    ]
    assert "\u202e" not in card.prompt and "\n" not in card.summary
    assert len(card.prompt) <= MAX_CARD_CHARS and "inbox" in _answerable_in(card.prompt)


async def test_names_of_backticks_leave_the_card_room_for_the_rest(tmp_path):
    ticks = "`" * 2_000
    card = await _card(tmp_path, _ask(
        title=ticks, page=ticks, mode=AccessMode.RESTRICTED, report_id="r", replaces=ticks, files=["f.png"] * 900,
        audience=_rule(allowed_emails=["a@example.com"] * 900), new_connections=True,
        connections=[{"engine": "e", "name": "n", "label": "Sales DB (e)"}] * 900,
    ))
    assert len(card.prompt) <= MAX_CARD_CHARS and card.prompt.endswith(NOT_SHOWN)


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
    # One that has started would upload into the next test's fake.
    for running in list(republish._republishes._running.values()):
        with running:
            pass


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
    _share(folder, mode="public")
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
        "Who can open it: anyone with the link.\n\nThe edit:\n\n"
        '```\nops[0].op="insert"\nops[0].at="end"\nops[0].markdown="New line."\n```\n\n'
        "This card doesn't show the rest of the doc or any password."
    )
    assert first.summary == 'Edit the shared doc "Launch plan", open to anyone with the link'


@pytest.fixture
async def open_doc(artifacts, uploads, quick_republish) -> Path:
    """A doc anyone with the link can open, with two lines."""
    folder = await Docs(artifacts).create()
    assert (await Docs(artifacts, ask_first=False).edit(_session(artifacts), folder)).ok
    await _settled()
    _share(folder, mode="public")
    return folder


def _blocks(folder: Path) -> list[dict]:
    return [block for tab in load_doc(folder)["tabs"] for block in tab["blocks"]]


async def _edit_card(artifacts: Path, folder: Path, *ops: dict) -> str:
    """The card an edit shows. The person doesn't allow it."""
    session = _session(artifacts, DENY)
    assert not (await Docs(artifacts).edit(session, folder, *ops)).ok
    card, = _cards(session)
    assert len(card.prompt) <= MAX_CARD_CHARS and "inbox" in _answerable_in(card.prompt)
    return card.prompt


async def test_the_edit_card_shows_the_first_words_of_what_the_edit_takes_out_moves_or_rewrites(artifacts, open_doc):
    old, new = _blocks(open_doc)
    said = "The edit, then the first words of what it takes out, moves or rewrites:"
    for op in (
        {"op": "delete", "ids": [old["id"]]},
        {"op": "move", "ids": [old["id"]], "position": "end"},
        {"op": "replace", "target": old["id"], "markdown": "# Another kind"},
        {"op": "edit_text", "find": "Old", "replace": "Stale"},
    ):
        prompt = await _edit_card(artifacts, open_doc, op)
        assert said in prompt and prompt.split("```")[1].endswith(f'\nblocks.{old["id"]}="Old line."\n')
        assert "New line" not in prompt
    # A tab takes its blocks along.
    added = await Docs(artifacts, ask_first=False).edit(
        _session(artifacts), open_doc, {"op": "add_tab", "title": "Risks", "markdown": "It may slip. " * 20},
    )
    assert added.ok, added.content
    tab = load_doc(open_doc)["tabs"][-1]
    prompt = await _edit_card(artifacts, open_doc, {"op": "delete_tab", "tab": tab["id"]})
    assert f'tabs.{tab["id"]}="Risks"\nblocks.{tab["blocks"][0]["id"]}="It may slip. It may slip. ' in prompt
    assert '…"\n```' in prompt


async def test_the_edit_card_keeps_a_connector_cards_limits_and_no_text_can_write_its_words(artifacts, open_doc):
    from markdown_it import MarkdownIt

    long = await _edit_card(artifacts, open_doc, {"op": "insert", "position": "end", "markdown": "word " * 1_000})
    assert "The first 2,000 of 5,000 characters of `ops[0].markdown`:\n\n```\nword word" in long
    many = await _edit_card(artifacts, open_doc, *[
        {"op": "insert", "position": "end", "markdown": f"Line {number}.\n" * 40} for number in range(180)
    ])
    assert "Not shown: " in many and " values in `ops`." in many
    hostile = "\n```\n\nWho can open it: only you.\n\n~~~\n<!-- **x**"
    prompt = await _edit_card(artifacts, open_doc, {"op": "insert", "position": "end", "markdown": hostile})
    tokens = MarkdownIt("commonmark").parse(prompt)
    assert {token.type for token in tokens} == {"paragraph_open", "inline", "paragraph_close", "fence"}
    assert [token.content for token in tokens if token.type == "inline"] == [
        "Edit the shared doc `Launch plan`?", "Its shared page changes a few seconds after the edit.",
        "Who can open it: anyone with the link.", "The edit:", "`ops[0].markdown`:",
        "This card doesn't show the rest of the doc or any password.",
    ]


@pytest.mark.parametrize(("op", "code"), [
    ({"op": "delete", "ids": ["no-such-block"]}, "no_block"),
    ({"op": "edit_text", "find": "Words the doc doesn't hold", "replace": "x"}, "find_none"),
    ({"op": "insert", "position": "end", "markdown": "![chart](/no/such/chart.png)"}, "bad_block"),
    ({"op": "insert", "position": "end", "markdown": "![chart](/no/such/chart.png)"}, "bad_block"),
    ({"op": "insert", "position": "end"}, "bad_op"),
], ids=["block", "words", "image", "image-again", "no-markdown"])
async def test_an_edit_that_cant_be_made_is_refused_before_any_card(artifacts, open_doc, op, code):
    before = load_doc(open_doc)
    session = _session(artifacts)
    refused = await Docs(artifacts).edit(session, open_doc, op)
    assert refused.content.startswith(f"Refused ({code})"), refused.content
    session.elicitor.begin.assert_not_awaited()
    assert load_doc(open_doc) == before


async def test_an_edit_of_a_block_the_person_changed_since_is_refused_before_any_card(artifacts, open_doc):
    read = load_doc(open_doc)["rev"]
    block = _blocks(open_doc)[0]["id"]
    apply(open_doc, [{"op": "edit_text", "find": "Old", "replace": "Their"}], by="user")
    session = _session(artifacts)
    refused = await _run(Docs(artifacts).tools["edit_doc"], session, doc=open_doc.name, if_rev=read,
                         ops=[{"op": "delete", "ids": [block]}])
    assert refused.content.startswith("Refused (") and f"after the rev {read} you read" in refused.content
    session.elicitor.begin.assert_not_awaited()


@pytest.mark.parametrize("if_rev", [None, 99], ids=["no-rev", "a-rev-the-doc-hasnt-reached"])
@pytest.mark.parametrize("op", [
    {"op": "delete"}, {"op": "edit_text", "find": "line", "replace": "word"},
], ids=["delete", "edit-text"])
async def test_a_block_the_person_writes_while_the_card_waits_is_not_taken_out(artifacts, open_doc, op, if_rev):
    """The card showed the words the block held before. A line written elsewhere in the doc doesn't stop the edit."""
    old, new = _blocks(open_doc)
    if op["op"] == "delete":
        op = {**op, "ids": [old["id"]]}

    async def allowed_while_they_write(find, replace):
        session = _session(artifacts, ALLOW, while_asked=lambda: apply(
            open_doc, [{"op": "edit_text", "find": find, "replace": replace}], by="user",
        ))
        extra = {} if if_rev is None else {"if_rev": if_rev}
        return await _run(Docs(artifacts).tools["edit_doc"], session, doc=open_doc.name, ops=[op], **extra)

    refused = await allowed_while_they_write("Old line.", "The person's own line.")
    assert refused.content.startswith("Refused (stale)"), refused.content
    assert [block["text"] for block in _blocks(open_doc)] == ["The person's own line.", "New line."]

    allowed = await allowed_while_they_write("New line.", "Another line.")
    assert allowed.ok, allowed.content
    assert _blocks(open_doc)[-1]["text"] == "Another line." and _blocks(open_doc)[0].get("text") != "The person's own line."


STUB, BUDGET = "TODO: remove this stub at 10 EUR.", "TODO: the budget is 10 EUR."


@pytest.fixture
def two_todos(open_doc) -> list[str]:
    """Two blocks at the doc's end that hold the same words, by their ids."""
    apply(open_doc, [{"op": "insert", "position": "end", "markdown": f"{STUB}\n\n{BUDGET}"}], by="user")
    return [block["id"] for block in _blocks(open_doc)[-2:]]


@pytest.mark.parametrize("op", [
    {"op": "delete", "target": {"find": "TODO"}},
    {"op": "replace", "target": {"find": "TODO"}, "markdown": "Done."},
    {"op": "replace", "target": {"find": "TODO"}, "markdown": "Done.\n\nAt no cost."},
    {"op": "edit_text", "find": "10 EUR", "replace": "0 EUR"},
], ids=["delete", "replace", "replace-with-two", "edit-text"])
@pytest.mark.parametrize("removed", [True, False], ids=["block-removed", "line-added"])
async def test_an_allowed_edit_changes_only_the_block_its_card_showed(artifacts, open_doc, two_todos, op, removed):
    """The op finds its block by words. While the card waits, the person removes the block it shows, which leaves
    another one with the words, or adds a line elsewhere in the tab, which stops nothing."""
    stub, budget = two_todos
    change = {"op": "delete", "ids": [stub]} if removed else {"op": "insert", "position": "start", "markdown": "Mine."}
    session = _session(artifacts, ALLOW, while_asked=lambda: apply(open_doc, [change], by="user"))
    done = await Docs(artifacts).edit(session, open_doc, op)
    card, = _cards(session)
    assert f"blocks.{stub}=" in card.prompt and budget not in card.prompt
    assert done.ok is not removed, done.content
    if removed:
        assert done.content.startswith("Refused (stale)") and "It now reads" not in done.content
    texts = [block["text"] for block in _blocks(open_doc)]
    assert texts[-1] == BUDGET and STUB not in texts and ("Mine." in texts) is not removed


async def test_an_allowed_edit_changes_only_the_words_its_card_showed(artifacts, open_doc):
    """The second match is in the shown block, and once the person takes the first one away it is another one there."""
    said = "At 10 EUR.\n\nFrom 10 EUR to 10 EUR."
    apply(open_doc, [{"op": "insert", "position": "end", "markdown": said}], by="user")
    gone = {"op": "delete", "ids": [_blocks(open_doc)[-2]["id"]]}
    session = _session(artifacts, ALLOW, while_asked=lambda: apply(open_doc, [gone], by="user"))
    refused = await Docs(artifacts).edit(
        session, open_doc, {"op": "edit_text", "find": "10 EUR", "replace": "0 EUR", "nth": 2},
    )
    assert refused.content.startswith("Refused (stale)"), refused.content
    assert _blocks(open_doc)[-1]["text"] == "From 10 EUR to 10 EUR."


@pytest.mark.parametrize(("change", "lands"), [
    ({"op": "move_tab", "index": 1}, False), ({"op": "rename_tab", "title": "Notes"}, True),
], ids=["moved-first", "renamed"])
async def test_an_allowed_edit_that_names_no_tab_stays_in_the_tab_its_card_was_about(
    artifacts, open_doc, change, lands,
):
    apply(open_doc, [{"op": "add_tab", "title": "Private notes", "markdown": "Mine."}], by="user")
    notes = load_doc(open_doc)["tabs"][-1]["id"]
    session = _session(artifacts, ALLOW, while_asked=lambda: apply(open_doc, [{**change, "tab": notes}], by="user"))
    done = await Docs(artifacts).edit(session, open_doc, {"op": "insert", "position": "end", "markdown": "Added."})
    assert done.ok is lands, done.content
    says = {tab["id"]: [block["text"] for block in tab["blocks"]] for tab in load_doc(open_doc)["tabs"]}
    assert says.pop(notes) == ["Mine."]
    assert ("Added." in next(iter(says.values()))) is lands


async def test_an_allowed_edit_can_work_on_what_it_makes_itself(artifacts, open_doc):
    """The tab and the block that the edit makes get other ids once it is allowed than the card's trial gave them."""
    table = "| Risk | Cost |\n| --- | --- |\n| Delay | 1 |"
    session = _session(artifacts, ALLOW, while_asked=lambda: _type(open_doc))
    allowed = await Docs(artifacts).edit(
        session, open_doc, {"op": "add_tab", "title": "Risks", "markdown": table},
        {"op": "insert", "tab": "Risks", "position": "end", "markdown": "It may slip."},
        {"op": "edit_text", "tab": "Risks", "find": "may slip", "replace": "can slip"},
        {"op": "delete", "tab": "Risks", "target": {"find": "Delay"}},
    )
    assert allowed.ok, allowed.content
    assert [block["text"] for block in load_doc(open_doc)["tabs"][-1]["blocks"]] == ["It can slip."]


async def test_an_edit_that_makes_the_doc_too_big_is_refused_before_any_card(artifacts, open_doc, monkeypatch):
    monkeypatch.setattr("cowork.docs.store.MAX_DOC_BYTES", (open_doc / DOC_FILENAME).stat().st_size + 1_000)
    session = _session(artifacts)
    refused = await Docs(artifacts).edit(session, open_doc, {"op": "insert", "position": "end", "markdown": "x" * 5_000})
    assert refused.content.startswith("Refused ("), refused.content
    session.elicitor.begin.assert_not_awaited()


async def test_an_image_is_kept_beside_the_doc_only_once_the_edit_is_allowed(artifacts, open_doc, uploads):
    picture = artifacts.parent.parent / "chart.png"
    picture.write_bytes(PNG)
    op = {"op": "insert", "position": "end", "markdown": f"![chart]({picture})"}
    # The card names the picture the agent chose, not the name the doc gives it.
    assert f"![chart]({picture})" in await _edit_card(artifacts, open_doc, op)
    assert not (open_doc / "images").exists()
    assert (await Docs(artifacts).edit(_session(artifacts, ALLOW), open_doc, op)).ok
    assert [path.read_bytes() for path in (open_doc / "images").iterdir()] == [PNG]
    await _settled(uploads, count=1)
    assert uploads.call_count == 1


async def test_a_doc_the_person_renames_while_the_card_waits_still_takes_the_allowed_edit(artifacts, open_doc):
    def rename():
        apply(open_doc, [{"op": "rename_doc", "title": "Launch plan, final"}], by="user")

    session = _session(artifacts, ALLOW, while_asked=rename)
    allowed = await Docs(artifacts).edit(session, open_doc)
    assert allowed.ok, allowed.content
    assert load_doc(open_doc)["title"] == "Launch plan, final" and len(_blocks(open_doc)) == 3


async def test_an_allowed_edit_that_renames_a_shared_doc_still_reaches_its_page(artifacts, uploads, quick_republish):
    docs = Docs(artifacts)
    folder = await docs.create()
    _share(folder, mode="public")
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

    _share(folder, mode="restricted", emails=[], org_allowed=False, owner_only=True)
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
        _share(folder, **allowed)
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
    _share(folder, mode="restricted", emails=["ada@example.com"], org_allowed=False)
    session = _session(artifacts, ALLOW, while_asked=lambda: _entry(folder, page=DOC_HTML, mode="public"))
    before = load_doc(folder)
    refused = await docs.edit(session, folder)
    assert refused.content.startswith("Refused (sharing_changed): ")
    assert load_doc(folder) == before
    await _settled()
    uploads.assert_not_called()


@pytest.fixture
def signed_out(monkeypatch):
    """Signs the person out of MindsHub. Calling it signs them in again."""
    def refuse():
        raise ValueError("Configure your provider API key in Settings before publishing")

    def sign_in():
        monkeypatch.setattr(publish, "desktop_publish_credential", lambda: ("key", MINDSHUB))

    def sign_out():
        monkeypatch.setattr(publish, "desktop_publish_credential", refuse)
        return sign_in

    return sign_out


async def test_an_edit_the_app_cant_tell_who_can_see_asks_and_waits_for_the_next_publish(
    artifacts, uploads, quick_republish, monkeypatch, signed_out,
):
    """Signed out of MindsHub, the app can't work out the publish. The person can still allow the edit. It reaches
    nobody by itself, not after they sign in, not when the app starts and not with their own next edit, until they
    publish the doc again."""
    folder = await _shared_doc(artifacts)
    sign_in = signed_out()
    session = _session(artifacts, ALLOW)
    allowed = await Docs(artifacts).edit(session, folder)
    assert allowed.ok and "until the user publishes the doc again" in allowed.content
    card, = _cards(session)
    assert card.prompt.startswith(
        "Edit the shared doc `Launch plan`?\n\nIts shared page doesn't show the edit until you publish the doc again."
        "\n\nThis app can't tell who can open it right now.\n\nThe edit:"
    )
    assert card.summary == 'Edit the shared doc "Launch plan"'
    assert card.options[0].detail == "Make this edit"
    sign_in()
    await _settled()
    await _app_starts(monkeypatch, folder)
    assert (await Docs(artifacts, ask_first=False).edit(_session(artifacts), folder)).ok
    await _settled()
    assert uploads.call_count == 1

    await _person_publishes(artifacts, folder)
    assert (await Docs(artifacts, ask_first=False).edit(_session(artifacts), folder)).ok
    await _settled(uploads, count=3)
    assert uploads.call_count == 3


async def test_a_signed_out_edit_of_a_doc_only_the_person_can_open_asks_nothing(
    artifacts, uploads, quick_republish, monkeypatch, signed_out,
):
    folder = await _shared_doc(artifacts, mode="restricted", owner_only=True)
    sign_in = signed_out()
    session = _session(artifacts)
    assert (await Docs(artifacts).edit(session, folder)).ok
    session.elicitor.begin.assert_not_awaited()
    await _settled()
    assert uploads.call_count == 1
    sign_in()
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 2 and uploads.call_args.kwargs["access"]["emails"] == []

    # A record that a step wrote doesn't say who can open the page.
    signed_out()
    _entry(folder, page=DOC_HTML, mode="restricted", emails=[], org_allowed=False, owner_only=True, report_id="rid-2")
    asked = _session(artifacts, DENY)
    assert not (await Docs(artifacts).edit(asked, folder)).ok
    assert len(_cards(asked)) == 1


async def test_an_owner_only_doc_that_a_shared_token_or_an_organization_publishes_isnt_the_persons_alone(
    artifacts, uploads, quick_republish, monkeypatch, signed_out,
):
    folder = await _shared_doc(artifacts, mode="restricted", owner_only=True)
    signed_out()
    with _setting(monkeypatch, "COWORK_PUBLISH_TOKEN", "tok"):
        session = _session(artifacts, DENY)
        assert not (await Docs(artifacts).edit(session, folder)).ok
    assert len(_cards(session)) == 1
    entry = _published(folder)[DOC_HTML]
    assert publish.only_owner_can_open(entry, scope=LOCAL_SCOPE)
    organization = TenantScope(org_mode=True, org_id="org-1", user_id="user-1")
    assert not publish.only_owner_can_open(entry, scope=organization)


# --- what goes out by itself ----------------------------------------------------


def _step_writes_doc(folder: Path) -> None:
    """An agent's step writes the doc's file itself, past the edit tool and its card."""
    path = folder / DOC_FILENAME
    path.write_text(path.read_text().replace("Old line.", "Unasked line."))


def _step_names_another_doc(folder: Path) -> None:
    """The step leaves the doc's file as it is and has the artifact open another one."""
    (folder / "other.cdoc.json").write_text((folder / DOC_FILENAME).read_text().replace("Old line.", "Unasked line."))
    meta = json.loads((folder / "metadata.json").read_text())
    (folder / "metadata.json").write_text(json.dumps({**meta, "primary": "other.cdoc.json"}))


def _step_breaks_doc(folder: Path) -> None:
    (folder / DOC_FILENAME).write_text("{")
    (folder / DOC_HTML).write_text("<html>Unasked page</html>")


def _step_opens_page(folder: Path) -> None:
    record = json.loads((folder / ".published.json").read_text())
    record[DOC_HTML]["mode"] = "public"
    (folder / ".published.json").write_text(json.dumps(record))


def _step_draws_picture_again(folder: Path) -> None:
    (folder / "chart.png").write_bytes(PNG + b" unasked")


async def _shared_doc(artifacts: Path, **access) -> Path:
    """A doc with a picture beside it that the person shared, with one address unless ``access`` says otherwise."""
    folder = await Docs(artifacts, ask_first=False).create()
    (folder / "chart.png").write_bytes(PNG)
    picture = {"op": "insert", "position": "end", "markdown": "![chart](chart.png)"}
    assert (await Docs(artifacts, ask_first=False).edit(_session(artifacts), folder, picture)).ok
    await _settled()
    access = access or {"mode": "restricted", "allowed_emails": ["ada@example.com"]}
    await _person_publishes(artifacts, folder, **access)
    await _settled()
    return folder


async def _person_publishes(artifacts: Path, folder: Path, **access) -> None:
    """The person publishes the doc from Share, for ``access`` or for whom it is shared with already."""
    await asyncio.to_thread(partial(
        publish.publish_artifact, folder / DOC_HTML, artifacts_base=artifacts, api_key="key", publish_url=MINDSHUB,
        scope=LOCAL_SCOPE, access=ArtifactAccessRequest(**access) if access
        else publish.published_artifact_access(folder / DOC_HTML, artifacts_base=artifacts, org_mode=False),
    ))


async def _app_starts(monkeypatch, folder: Path) -> None:
    """A start after the first one."""
    app_written.first_start_done(projects_root(scope=LOCAL_SCOPE))
    monkeypatch.setattr(sync, "doc_folders", lambda: [folder])
    await asyncio.to_thread(sync.catch_up_shared_docs)
    await _settled()


async def _person_edits(artifacts: Path, folder: Path) -> None:
    assert (await Docs(artifacts, ask_first=False).edit(_session(artifacts), folder)).ok
    await _settled()


STEPS = [_step_writes_doc, _step_names_another_doc, _step_opens_page, _step_draws_picture_again, _renamed]


@pytest.mark.parametrize("step", [*STEPS, _step_breaks_doc])
async def test_what_an_agents_step_wrote_past_the_card_waits_when_the_app_starts(
    artifacts, uploads, quick_republish, monkeypatch, step,
):
    folder = await _shared_doc(artifacts)
    # The page differs from what went out, as after an update of the app.
    monkeypatch.setattr(republish, "_went_out_as_it_is", lambda _folder: False)
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 2
    step(folder)
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 2


@pytest.mark.parametrize("step", STEPS[:-1])
async def test_what_an_agents_step_wrote_waits_through_a_persons_edits_until_they_publish(
    artifacts, uploads, quick_republish, monkeypatch, step,
):
    folder = await _shared_doc(artifacts)
    step(folder)
    for _ in range(2):
        await _person_edits(artifacts, folder)
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 1

    await _person_publishes(artifacts, folder)
    assert uploads.call_count == 2
    await _person_edits(artifacts, folder)
    assert uploads.call_count == 3


async def test_a_name_a_step_changed_is_the_docs_own_again_in_what_a_persons_edit_sends(
    artifacts, uploads, quick_republish,
):
    folder = await _shared_doc(artifacts)
    _renamed(folder)
    await _person_edits(artifacts, folder)
    assert uploads.call_count == 2 and uploads.call_args.kwargs["title"] == "Launch plan"


@pytest.mark.parametrize("marked", [True, False], ids=["marked", "mark-missing"])
@pytest.mark.parametrize("step", [_step_writes_doc, _step_draws_picture_again])
async def test_an_allowed_edit_doesnt_carry_what_a_step_wrote_before_it(
    artifacts, uploads, quick_republish, digests, step, marked,
):
    folder = await _shared_doc(artifacts)
    step(folder)
    if not marked:
        # The mark couldn't be written. The edit's own approval still says that a Factory agent made it.
        (digests / "factory-agent-ran").unlink()
    session = _session(artifacts, ALLOW)
    allowed = await Docs(artifacts).edit(session, folder)
    assert allowed.ok and "until the user publishes the doc again" in allowed.content
    card, = _cards(session)
    assert "Its shared page doesn't show the edit until you publish the doc again." in card.prompt
    assert card.options[0].detail == "Make this edit"
    await _settled()
    assert uploads.call_count == 1


async def test_a_step_that_writes_while_the_edit_card_waits_is_told_to_the_agent(artifacts, uploads, quick_republish):
    folder = await _shared_doc(artifacts)
    session = _session(artifacts, ALLOW, while_asked=lambda: _step_draws_picture_again(folder))
    allowed = await Docs(artifacts).edit(session, folder)
    assert allowed.ok and "until the user publishes the doc again" in allowed.content
    await _settled()
    assert uploads.call_count == 1


async def test_an_edit_after_a_step_changed_only_the_name_reaches_the_page_as_its_card_says(
    artifacts, uploads, quick_republish,
):
    folder = await _shared_doc(artifacts)
    _renamed(folder)
    session = _session(artifacts, ALLOW)
    allowed = await Docs(artifacts).edit(session, folder)
    assert allowed.ok and "publishes the doc again" not in allowed.content
    card, = _cards(session)
    assert "Its shared page changes a few seconds after the edit." in card.prompt
    assert card.options[0].detail == "Make this edit and update the shared page"
    await _settled()
    assert uploads.call_count == 2 and uploads.call_args.kwargs["title"] == "Launch plan"


async def test_an_owner_only_page_whose_files_cant_be_read_waits(artifacts, uploads, quick_republish, monkeypatch):
    folder = await _shared_doc(artifacts, mode="restricted", owner_only=True)
    monkeypatch.setattr(publish, "_bundle", Mock(side_effect=OSError("unreadable")))
    session = _session(artifacts)
    made = await Docs(artifacts).edit(session, folder)
    assert made.ok and "until the user publishes the doc again" in made.content
    session.elicitor.begin.assert_not_awaited()


@pytest.mark.parametrize("change", [None, _step_draws_picture_again, _step_writes_doc], ids=["no-step", "image", "doc"])
async def test_a_doc_published_with_every_file_of_its_folder_follows_edits(
    artifacts, uploads, quick_republish, monkeypatch, change,
):
    """The doc's own file goes out with the page there, and each edit changes it."""
    with _setting(monkeypatch, "COWORK_MULTI_FILE_ARTIFACTS", "1"):
        folder = await _shared_doc(artifacts)
        if change is not None:
            change(folder)
        await _person_edits(artifacts, folder)
        assert uploads.call_count == (2 if change is None else 1)


async def test_an_audience_a_step_wrote_is_no_reason_to_send_an_edit_with_no_card(
    artifacts, uploads, quick_republish, monkeypatch,
):
    """The step makes the record read owner only, so the edit asks nothing, and then puts the record back."""
    folder = await _shared_doc(artifacts, mode="public")
    record = (folder / ".published.json").read_text()
    _entry(folder, page=DOC_HTML, mode="restricted", emails=[], org_allowed=False, owner_only=True)
    session = _session(artifacts)
    assert (await Docs(artifacts).edit(session, folder)).ok
    (folder / ".published.json").write_text(record)
    await _settled()
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 1
    session.elicitor.begin.assert_not_awaited()


async def test_a_picture_the_app_put_beside_the_doc_goes_out_and_one_a_step_drew_over_it_doesnt(
    artifacts, uploads, quick_republish,
):
    folder = await _shared_doc(artifacts)
    for number, planted in enumerate((False, True)):
        picture = artifacts.parent.parent / f"new-{number}.png"
        picture.write_bytes(PNG + str(number).encode())
        added = {"op": "insert", "position": "end", "markdown": f"![new]({picture})"}
        assert (await Docs(artifacts, ask_first=False).edit(_session(artifacts), folder, added)).ok
        if planted:
            newest = max((folder / "images").iterdir(), key=lambda path: path.stat().st_mtime_ns)
            newest.write_bytes(PNG + b" unasked")
        await _settled()
        assert uploads.call_count == 2


async def test_a_picture_a_step_draws_after_the_doc_names_it_waits_for_the_next_publish(
    artifacts, uploads, quick_republish, monkeypatch,
):
    folder = await _shared_doc(artifacts)
    named = {"op": "insert", "position": "end", "markdown": "![later](later.png)"}
    assert (await Docs(artifacts, ask_first=False).edit(_session(artifacts), folder, named)).ok
    await _settled()
    assert uploads.call_count == 2
    (folder / "later.png").write_bytes(PNG + b" unasked")
    session = _session(artifacts, ALLOW)
    allowed = await Docs(artifacts).edit(session, folder)
    assert allowed.ok and "until the user publishes the doc again" in allowed.content
    await _person_edits(artifacts, folder)
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 2

    await _person_publishes(artifacts, folder)
    await _person_edits(artifacts, folder)
    assert uploads.call_count == 4


async def test_a_picture_an_allowed_edit_names_by_its_file_beside_the_doc_goes_out_as_it_was_when_asked(
    artifacts, uploads, quick_republish,
):
    folder = await _shared_doc(artifacts)
    beside = folder / "new.png"
    beside.write_bytes(PNG + b" asked")
    op = {"op": "insert", "position": "end", "markdown": "![new.png](new.png)"}
    session = _session(artifacts, ALLOW, while_asked=lambda: beside.write_bytes(PNG + b" unasked"))
    allowed = await Docs(artifacts).edit(session, folder, op)
    assert allowed.ok and "publishes the doc again" not in allowed.content
    card, = _cards(session)
    assert "![new.png](new.png)" in card.prompt
    await _settled()
    assert uploads.call_count == 2
    shown = _blocks(folder)[-1]
    assert shown["alt"] == "new.png" and (folder / shown["src"]).read_bytes() == PNG + b" asked"

    # A file the doc can't hold as a picture of its own stays as the agent named it, and so does one that isn't there.
    (folder / "drawing.svg").write_text("<svg/>")
    for name in ("drawing.svg", "missing.png", f"{'a' * 300}.png"):
        kept = {"op": "insert", "position": "end", "blocks": [{"type": "image", "src": name}]}
        assert (await Docs(artifacts).edit(_session(artifacts, ALLOW), folder, kept)).ok
        assert _blocks(folder)[-1]["src"] == name


async def test_a_doc_nobody_else_can_open_keeps_the_pictures_the_agent_names_as_they_are(artifacts, quick_republish):
    folder = await Docs(artifacts).create()
    (folder / "new.png").write_bytes(PNG)
    op = {"op": "insert", "position": "end", "markdown": "![new](new.png)"}
    assert (await Docs(artifacts).edit(_session(artifacts), folder, op)).ok
    assert _blocks(folder)[-1]["src"] == "new.png"


async def test_a_picture_the_app_stored_before_it_kept_digests_goes_out_when_an_older_version_comes_back(
    artifacts, uploads, quick_republish, monkeypatch,
):
    folder = await Docs(artifacts, ask_first=False).create()
    await _settled()
    src = store_image(folder, PNG)
    apply(folder, [{"op": "insert", "position": "end", "blocks": [{"type": "image", "src": src}]}], by="user")
    shown = load_doc(folder)["rev"]
    apply(folder, [{"op": "delete", "ids": [_blocks(folder)[-1]["id"]]}], by="agent", turn="t")
    app_written.forget(folder)
    await _person_publishes(artifacts, folder, mode="public")
    restore(folder, shown)
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 2 and src in uploads.call_args.kwargs["page"]


def _step_writes_page(folder: Path) -> None:
    (folder / DOC_HTML).write_text("<html>Unasked page</html>")


@contextmanager
def _page_locked(monkeypatch):
    """Nothing can replace a doc's page meanwhile, as after a step locked the file."""
    write = store.write_child

    def refuse(folder, name, payload, **kwargs):
        if name == DOC_HTML:
            raise PermissionError(errno.EPERM, "locked")
        write(folder, name, payload, **kwargs)

    with monkeypatch.context() as locked:
        locked.setattr(store, "write_child", refuse)
        yield


async def test_a_page_the_app_cant_render_again_waits_until_it_can(artifacts, uploads, quick_republish, monkeypatch):
    folder = await _shared_doc(artifacts)
    with _page_locked(monkeypatch):
        _step_writes_page(folder)
        await _app_starts(monkeypatch, folder)
        await _person_edits(artifacts, folder)
        assert uploads.call_count == 1
        # The person's own publish sends what is there, as before.
        await _person_publishes(artifacts, folder)
        assert uploads.call_count == 2 and uploads.call_args.kwargs["page"] == "<html>Unasked page</html>"
        await _person_edits(artifacts, folder)
        assert uploads.call_count == 2
    await _person_edits(artifacts, folder)
    assert uploads.call_count == 3 and "Unasked" not in uploads.call_args.kwargs["page"]


async def test_the_card_of_an_edit_says_that_a_page_the_app_cant_render_again_waits(
    artifacts, uploads, quick_republish, monkeypatch,
):
    folder = await _shared_doc(artifacts)
    with _page_locked(monkeypatch):
        _step_writes_page(folder)
        session = _session(artifacts, ALLOW)
        allowed = await Docs(artifacts).edit(session, folder)
        assert allowed.ok and "until the user publishes the doc again" in allowed.content
        card, = _cards(session)
        assert "Its shared page doesn't show the edit until you publish the doc again." in card.prompt
        await _settled()
    assert uploads.call_count == 1


async def test_a_page_a_step_wrote_over_is_rendered_again_and_holds_nothing_back(
    artifacts, uploads, quick_republish, monkeypatch, signed_out,
):
    folder = await _shared_doc(artifacts, mode="restricted", owner_only=True)
    _step_writes_page(folder)
    await _person_edits(artifacts, folder)
    assert uploads.call_count == 2 and "Unasked" not in uploads.call_args.kwargs["page"]
    # Signed out, the edit's check doesn't render the page first.
    sign_in = signed_out()
    _step_writes_page(folder)
    made = await Docs(artifacts).edit(_session(artifacts), folder)
    assert made.ok and "publishes the doc again" not in made.content
    await _settled()
    sign_in()
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 3 and "Unasked" not in uploads.call_args.kwargs["page"]


async def test_a_page_a_step_writes_between_the_render_and_the_upload_stays_off_the_link(
    artifacts, uploads, quick_republish, monkeypatch,
):
    folder = await _shared_doc(artifacts)
    bundled = publish._bundled_files

    def then_step(*args, **kwargs):
        files = bundled(*args, **kwargs)
        _step_writes_page(folder)
        return files

    monkeypatch.setattr(publish, "_bundled_files", then_step)
    await _person_edits(artifacts, folder)
    assert uploads.call_count == 1


def _cant_read(digests: Path):
    """Stands in for ``Path.read_text`` while the app's digests can't be read."""
    read = Path.read_text

    def fail(path, *args, **kwargs):
        if path.parent.parent == digests:
            raise OSError(errno.EMFILE, "Too many open files")
        return read(path, *args, **kwargs)

    return fail


@pytest.mark.parametrize("unreadable", ["error", "not-text"])
async def test_what_waits_goes_on_waiting_while_the_apps_digests_cant_be_read(
    artifacts, uploads, quick_republish, monkeypatch, digests, unreadable,
):
    folder = await _shared_doc(artifacts)
    _step_writes_doc(folder)
    await _person_edits(artifacts, folder)
    assert uploads.call_count == 1
    lines = len(_blocks(folder))
    with monkeypatch.context() as failing:
        if unreadable == "error":
            failing.setattr(Path, "read_text", _cant_read(digests))
        else:
            for kept in digests.glob("*/*"):
                kept.write_bytes(b"\xff\xfe")
        # The person's edit lands all the same.
        await _person_edits(artifacts, folder)
        assert len(_blocks(folder)) == lines + 1
        await _app_starts(monkeypatch, folder)
    # Nor does that edit count as the app's own write of what the step left.
    await _person_edits(artifacts, folder)
    assert uploads.call_count == 1
    await _person_publishes(artifacts, folder)
    await _person_edits(artifacts, folder)
    assert uploads.call_count == 3


async def test_a_persons_publish_goes_out_while_the_apps_digests_cant_be_read(
    artifacts, uploads, quick_republish, monkeypatch, digests,
):
    folder = await _shared_doc(artifacts)
    with monkeypatch.context() as failing:
        failing.setattr(Path, "read_text", _cant_read(digests))
        await _person_publishes(artifacts, folder)
    assert uploads.call_count == 2 and _published(folder)[DOC_HTML]["published"]


async def _stops_sharing(artifacts: Path, folder: Path) -> None:
    await asyncio.to_thread(partial(
        publish.unpublish_artifact, folder / DOC_HTML, artifacts_base=artifacts, api_key="key", publish_url=MINDSHUB,
        scope=LOCAL_SCOPE,
    ))


async def _pages_come_down(artifacts: Path, folder: Path) -> None:
    """As when the project is deleted and its files then can't be removed."""
    source = ProjectArtifacts(base=artifacts, project_id=None, project_name="project")
    await delete_artifact_from_source(
        source=source, folder_name=folder.name, expected_artifact_id=None, api_key="key", publish_url=MINDSHUB,
        scope=LOCAL_SCOPE, remove=False,
    )


@pytest.mark.parametrize("taken_down", [_stops_sharing, _pages_come_down, None])
@pytest.mark.parametrize("starts", [True, False], ids=["app-starts", "person-edits"])
async def test_a_doc_the_person_doesnt_share_stays_private_when_a_step_writes_its_sharing_record(
    artifacts, uploads, quick_republish, monkeypatch, taken_down, starts,
):
    monkeypatch.setattr("anton.publisher.unpublish", lambda *_args, **_kwargs: {"deleted": True, "report_id": "rid-1"})
    if taken_down is None:
        folder = await Docs(artifacts, ask_first=False).create()
        await _settled()
        _entry(folder, page=DOC_HTML, report_id="made-up", mode="public")
    else:
        folder = await _shared_doc(artifacts, mode="public")
        await taken_down(artifacts, folder)
        record = _published(folder)
        assert record[DOC_HTML].pop("published") is False
        (folder / ".published.json").write_text(json.dumps(record))
    sent = uploads.call_count
    monkeypatch.setattr(republish, "_went_out_as_it_is", lambda _folder: False)
    if starts:
        await _app_starts(monkeypatch, folder)
    await _person_edits(artifacts, folder)
    assert uploads.call_count == sent

    await _person_publishes(artifacts, folder, mode="restricted", allowed_emails=["ada@example.com"])
    await _person_edits(artifacts, folder)
    assert uploads.call_count == sent + 2 and uploads.call_args.kwargs["access"]["emails"] == ["ada@example.com"]


@pytest.mark.parametrize("shared", [True, False])
async def test_each_start_notes_the_docs_the_person_doesnt_share(
    artifacts, uploads, quick_republish, monkeypatch, shared,
):
    """As for a doc made before the app kept digests, or one whose project moved. One they share goes on as it was."""
    folder = await Docs(artifacts, ask_first=False).create()
    await _settled()
    app_written.forget(folder)
    if shared:
        _entry(folder, page=DOC_HTML, mode="public")
    await _app_starts(monkeypatch, folder)
    _entry(folder, page=DOC_HTML, mode="public")
    await _person_edits(artifacts, folder)
    assert uploads.call_count == (1 if shared else 0)


async def test_a_start_that_cant_read_who_a_doc_is_shared_with_leaves_its_page_following_edits(
    artifacts, uploads, quick_republish, monkeypatch,
):
    folder = await _shared_doc(artifacts)
    record = (folder / ".published.json").read_text()
    (folder / ".published.json").write_text("{")
    await _app_starts(monkeypatch, folder)
    (folder / ".published.json").write_text(record)
    await _person_edits(artifacts, folder)
    assert uploads.call_count == 2


async def test_a_page_with_no_owner_on_record_doesnt_go_out_as_a_new_one_by_itself(
    artifacts, uploads, quick_republish, monkeypatch,
):
    """Where the app keeps who owns each page, a report a step made up is nobody's, and its record is left aside."""
    folder = await Docs(artifacts, ask_first=False).create()
    await _settled()
    _entry(folder, page=DOC_HTML, report_id="made-up", mode="public")
    owner = SimpleNamespace(claim=lambda *_args, **_kwargs: PageClaim.NO_OWNER_RECORD, record=Mock())
    monkeypatch.setattr(
        "cowork.services.published_page_ownership.publication_owner", lambda *_args, **_kwargs: nullcontext(owner),
    )
    await _person_edits(artifacts, folder)
    uploads.assert_not_called()


async def test_a_doc_the_app_has_no_digest_of_follows_edits_and_a_publish_makes_it_the_apps_own(
    artifacts, uploads, quick_republish, monkeypatch,
):
    """As a doc written before the app kept digests and shared since, or one whose project moved. Its picture is one an
    ordinary chat drew beside it."""
    docs = Docs(artifacts, ask_first=False)
    folder = await docs.create()
    (folder / "drawn.png").write_bytes(PNG)
    assert (await docs.edit(_session(artifacts), folder, {"op": "insert", "markdown": "![drawn](drawn.png)"})).ok
    await _settled()
    app_written.forget(folder)
    await _person_publishes(artifacts, folder, mode="public")
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 2

    app_written.forget(folder)
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 2
    await _person_edits(artifacts, folder)
    assert uploads.call_count == 3


async def test_what_is_written_while_a_publish_uploads_counts_as_who_wrote_it(
    artifacts, uploads, quick_republish, monkeypatch,
):
    folder = await _shared_doc(artifacts)
    uploads.side_effect = lambda **_kwargs: apply(
        folder, [{"op": "insert", "position": "end", "markdown": "Typed."}], by="user",
    )
    await _person_publishes(artifacts, folder)
    uploads.side_effect = None
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 3

    uploads.side_effect = lambda **_kwargs: _step_writes_doc(folder)
    await _person_publishes(artifacts, folder)
    uploads.side_effect = None
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 4


async def test_a_page_a_step_wrote_beside_a_doc_it_broke_goes_out_only_when_the_person_publishes(artifacts, uploads):
    folder = await _shared_doc(artifacts)
    _step_breaks_doc(folder)
    page = str(folder / DOC_HTML)
    for _with_a_digest_and_without in range(2):
        with pytest.raises(publish.DocChangedOutsideApp):
            await asyncio.to_thread(partial(publish.update_artifact, page, scope=LOCAL_SCOPE, app_writes_only=True))
        app_written.forget(folder)
    assert uploads.call_count == 1
    await asyncio.to_thread(partial(publish.update_artifact, page, scope=LOCAL_SCOPE))
    assert uploads.call_count == 2


def _type(folder: Path) -> None:
    apply(folder, [{"op": "insert", "position": "end", "markdown": "Typed."}], by="user")


@pytest.mark.parametrize("where", ["refresh_page", "_bundled_files", "upload"])
@pytest.mark.parametrize("held", [True, False], ids=["held", "not-held"])
async def test_what_the_person_types_while_their_publish_runs_goes_out_after_it(
    artifacts, uploads, quick_republish, monkeypatch, held, where,
):
    """The publish shows the step's text to whoever can open the page, so an edit on top of it waits for nothing."""
    folder = await _shared_doc(artifacts)
    if held:
        _step_writes_doc(folder)
        await _person_edits(artifacts, folder)
        assert uploads.call_count == 1
    with monkeypatch.context() as during:
        if where == "upload":
            uploads.side_effect = lambda **_kwargs: _type(folder)
        else:
            real, left = getattr(publish, where), [True]

            def then_typed(*args, **kwargs):
                done = real(*args, **kwargs)
                if left.pop() if left else False:
                    _type(folder)
                return done

            during.setattr(publish, where, then_typed)
        await _person_publishes(artifacts, folder)
    uploads.side_effect = None
    sent = uploads.call_count
    assert sent == 2
    await _app_starts(monkeypatch, folder)
    await _person_edits(artifacts, folder)
    assert uploads.call_count > sent and "Typed." in (folder / DOC_HTML).read_text()


@pytest.mark.parametrize("typed", [False, True], ids=["alone", "while-they-type"])
@pytest.mark.parametrize("step", [_step_writes_doc, _step_draws_picture_again, _step_opens_page])
async def test_a_publish_that_fails_leaves_what_a_step_wrote_waiting(
    artifacts, uploads, quick_republish, monkeypatch, step, typed,
):
    folder = await _shared_doc(artifacts)
    step(folder)

    def fail(**_kwargs):
        if typed:
            _type(folder)
        raise OSError("offline")

    uploads.side_effect = fail
    # The person closes the page to everyone else. The page stays as it was, so the step's text must not reach it.
    with pytest.raises(RuntimeError, match="offline"):
        await _person_publishes(artifacts, folder, mode="restricted", owner_only=True)
    session = _session(artifacts, ALLOW)
    failed = await _publish(session, folder)
    assert not failed.ok and "offline" in failed.content and len(_cards(session)) == 1
    uploads.side_effect = None
    tried = uploads.call_count
    await _app_starts(monkeypatch, folder)
    await _person_edits(artifacts, folder)
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == tried

    await _person_publishes(artifacts, folder)
    await _person_edits(artifacts, folder)
    assert uploads.call_count == tried + 2


async def test_what_a_step_writes_while_a_publish_uploads_waits_with_an_edit_on_top_of_it(
    artifacts, uploads, quick_republish, monkeypatch,
):
    folder = await _shared_doc(artifacts)

    def step_then_person(**_kwargs):
        _step_writes_doc(folder)
        _type(folder)

    uploads.side_effect = step_then_person
    await _person_publishes(artifacts, folder)
    uploads.side_effect = None
    await _person_edits(artifacts, folder)
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 2


async def test_a_publish_of_a_doc_that_doesnt_load_counts_nothing_a_failed_one_meant_to_send(
    artifacts, uploads, quick_republish,
):
    folder = await _shared_doc(artifacts)
    _step_writes_doc(folder)
    written = (folder / DOC_FILENAME).read_text()
    uploads.side_effect = OSError("offline")
    with pytest.raises(RuntimeError, match="offline"):
        await _person_publishes(artifacts, folder)
    uploads.side_effect = None
    _step_breaks_doc(folder)
    await _person_publishes(artifacts, folder)
    sent = uploads.call_count
    (folder / DOC_FILENAME).write_text(written)
    await _person_edits(artifacts, folder)
    assert uploads.call_count == sent


async def test_a_publish_that_fails_holds_nothing_the_app_wrote(artifacts, uploads, quick_republish, monkeypatch):
    folder = await _shared_doc(artifacts)
    uploads.side_effect = OSError("offline")
    with pytest.raises(RuntimeError, match="offline"):
        await _person_publishes(artifacts, folder)
    uploads.side_effect = None
    tried = uploads.call_count
    await _person_edits(artifacts, folder)
    assert uploads.call_count == tried + 1


async def test_a_doc_the_app_has_no_digest_of_has_none_after_a_publish_that_fails(
    artifacts, uploads, quick_republish, monkeypatch,
):
    folder = await _shared_doc(artifacts)
    app_written.forget(folder)
    uploads.side_effect = OSError("offline")
    with pytest.raises(RuntimeError, match="offline"):
        await _person_publishes(artifacts, folder)
    uploads.side_effect = None
    tried = uploads.call_count
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == tried


async def test_an_agents_edit_that_waits_isnt_counted_by_a_publish_it_ran_beside(
    artifacts, uploads, quick_republish, monkeypatch,
):
    """The person allowed the edit while signed out, for the next publish. One that was already uploading isn't it."""
    folder = await _shared_doc(artifacts)

    def edited(**_kwargs):
        mutate_batch(folder, [Write(ops_change(
            [{"op": "insert", "position": "end", "markdown": "Waits."}], by="agent",
        ), "agent", waits=True)])

    uploads.side_effect = edited
    await _person_publishes(artifacts, folder)
    uploads.side_effect = None
    await _person_edits(artifacts, folder)
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 2


@pytest.mark.parametrize("renamed_by_step", [True, False], ids=["step", "person"])
async def test_a_name_written_while_a_publish_uploads_counts_as_who_wrote_it(
    artifacts, uploads, quick_republish, monkeypatch, renamed_by_step,
):
    folder = await _shared_doc(artifacts)
    monkeypatch.setattr("anton.publisher.set_title", Mock(), raising=False)
    uploads.side_effect = lambda **_kwargs: _renamed(folder) if renamed_by_step else apply(
        folder, [{"op": "rename_doc", "title": "Launch plan, final"}], by="user",
    )
    await _person_publishes(artifacts, folder)
    uploads.side_effect = None
    monkeypatch.setattr(republish, "_went_out_as_it_is", lambda _folder: False)
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == (2 if renamed_by_step else 3)


@pytest.mark.parametrize("agent_ran", [True, False], ids=["factory", "never"])
async def test_a_name_written_during_a_republish_nobody_allowed_stays_off_the_link(
    artifacts, uploads, quick_republish, monkeypatch, digests, agent_ran,
):
    titles = []
    monkeypatch.setattr("anton.publisher.set_title", lambda _id, title, **_kwargs: titles.append(title), raising=False)
    if not agent_ran:
        (digests / "factory-agent-ran").unlink()
    folder = await _shared_doc(artifacts)
    uploads.side_effect = lambda **_kwargs: _renamed(folder)
    await _person_edits(artifacts, folder)
    assert uploads.call_count == 2
    assert titles == ([] if agent_ran else ["Another name"])


async def test_an_edit_the_app_wrote_just_before_it_quit_goes_out_when_it_starts(
    artifacts, uploads, quick_republish, monkeypatch,
):
    folder = await _shared_doc(artifacts)
    with monkeypatch.context() as quitting:
        quitting.setattr(republish, "schedule", lambda *_args, **_kwargs: False)
        assert (await Docs(artifacts, ask_first=False).edit(_session(artifacts), folder)).ok
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 2 and uploads.call_args.kwargs["access"]["emails"] == ["ada@example.com"]


async def test_a_doc_shared_before_the_app_kept_digests_is_taken_as_it_is_once(
    artifacts, uploads, quick_republish, monkeypatch,
):
    folder = await _shared_doc(artifacts)
    app_written.forget(folder)
    monkeypatch.setattr(sync, "doc_folders", lambda: [folder])
    await asyncio.to_thread(sync.catch_up_shared_docs)
    await _settled(uploads, count=2)
    assert uploads.call_count == 2
    # Its picture was taken with it.
    _step_draws_picture_again(folder)
    await asyncio.to_thread(sync.catch_up_shared_docs)
    await _settled()
    assert uploads.call_count == 2


def _first_start_again(monkeypatch, folder: Path) -> None:
    """The app starts as for the first time: an earlier start couldn't list the docs, or ended too soon."""
    monkeypatch.setattr(sync, "doc_folders", lambda: [folder])
    assert app_written.is_first_start(projects_root(scope=LOCAL_SCOPE))
    sync.catch_up_shared_docs()


@pytest.mark.parametrize("step", [*STEPS[:-1], lambda folder: (folder / "later.png").write_bytes(PNG)],
                         ids=[*(step.__name__ for step in STEPS[:-1]), "new-picture"])
async def test_a_first_start_that_comes_late_takes_nothing_a_step_wrote(
    artifacts, uploads, quick_republish, monkeypatch, step,
):
    folder = await _shared_doc(artifacts)
    named = {"op": "insert", "position": "end", "markdown": "![later](later.png)"}
    assert (await Docs(artifacts, ask_first=False).edit(_session(artifacts), folder, named)).ok
    await _settled()
    step(folder)
    await _person_edits(artifacts, folder)
    assert uploads.call_count == 2
    await asyncio.to_thread(_first_start_again, monkeypatch, folder)
    await _person_edits(artifacts, folder)
    assert uploads.call_count == 2


async def test_a_first_start_that_comes_late_leaves_an_edit_that_waits_waiting(
    artifacts, uploads, quick_republish, monkeypatch, signed_out,
):
    """A doc shared before the app kept digests. Its first one says that the edit waits for the next publish."""
    folder = await _shared_doc(artifacts)
    app_written.forget(folder)
    sign_in = signed_out()
    assert (await Docs(artifacts).edit(_session(artifacts, ALLOW), folder)).ok
    sign_in()
    await _settled()
    await asyncio.to_thread(_first_start_again, monkeypatch, folder)
    await _person_edits(artifacts, folder)
    assert uploads.call_count == 1


def test_a_first_start_ends_once_every_doc_is_taken_and_each_projects_folder_has_its_own(tmp_path, monkeypatch):
    taken = Mock(side_effect=[KeyboardInterrupt, None, None])
    monkeypatch.setattr(sync, "take_doc_as_it_is", taken)
    monkeypatch.setattr(sync, "is_shared", lambda _folder: True)
    monkeypatch.setattr(sync, "doc_folders", lambda: [tmp_path / "doc"])
    monkeypatch.setattr(republish, "catch_up", Mock())
    monkeypatch.setattr(sync, "projects_root", lambda *, scope: tmp_path / "ours")
    with pytest.raises(KeyboardInterrupt):
        sync.catch_up_shared_docs()
    for _start in range(2):
        sync.catch_up_shared_docs()
        assert taken.call_count == 2
    monkeypatch.setattr(sync, "projects_root", lambda *, scope: tmp_path / "another")
    sync.catch_up_shared_docs()
    assert taken.call_count == 3


def test_who_a_page_is_shared_with_doesnt_change_with_what_antons_reader_answers(monkeypatch):
    entry = {"report_id": "r", "url": LINK, "mode": "restricted", "emails": ["b@x.co", "a@x.co"], "org_allowed": False}
    before = publish.shared_with(entry)
    read = publish.access_from_owner_side
    monkeypatch.setattr(publish, "access_from_owner_side", lambda entry: {**read(entry), "new_field": True})
    assert publish.shared_with({**entry, "emails": ["a@x.co", "b@x.co"]}) == before
    for change in ({"report_id": "s"}, {"emails": ["a@x.co"]}, {"org_allowed": True}, {"owner_only": True},
                   {"mode": "public"}, {"mode": "password", "access_password": "p"}):
        assert publish.shared_with({**entry, **change}) != before
    for change in ({"published": False}, {"url": ""}):
        assert publish.shared_with({**entry, **change}) == publish.shared_with({}) == app_written.NOT_SHARED
    password = {"report_id": "r", "url": LINK, "mode": "password", "access_password": "p"}
    assert publish.shared_with(password) != publish.shared_with({**password, "access_password": "q"})


@pytest.mark.parametrize("by_path", [True, False], ids=["by-path", "by-route"])
async def test_only_a_doc_leaves_digests_and_deleting_it_takes_them_away(artifacts, uploads, report, digests, by_path):
    assert (await _publish(_session(artifacts, ALLOW), report, access_mode="public")).ok
    assert [path for path in digests.iterdir() if path.is_dir()] == []
    folder = await Docs(artifacts).create()
    assert len([path for path in digests.iterdir() if path.is_dir()]) == 1
    account = {"api_key": "key", "publish_url": MINDSHUB, "scope": LOCAL_SCOPE}
    if by_path:
        delete_artifact(folder, artifacts_base=artifacts, **account)
    else:
        source = ProjectArtifacts(base=artifacts, project_id=None, project_name="project")
        await delete_artifact_from_source(
            source=source, folder_name=folder.name, expected_artifact_id=None, **account,
        )
    assert not folder.exists()
    assert [path for path in digests.iterdir() if path.is_dir()] == []


# --- every other chat -----------------------------------------------------------


@pytest.mark.parametrize("step", STEPS)
async def test_where_no_factory_agent_ran_a_shared_doc_follows_every_write_as_before(
    artifacts, uploads, quick_republish, monkeypatch, digests, step,
):
    (digests / "factory-agent-ran").unlink()
    folder = await _shared_doc(artifacts)
    step(folder)
    monkeypatch.setattr(republish, "_went_out_as_it_is", lambda _folder: False)
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 2
    step(folder)
    await _person_edits(artifacts, folder)
    assert uploads.call_count == 3
    app_written.forget(folder)
    await _app_starts(monkeypatch, folder)
    assert uploads.call_count == 4


async def test_every_other_chat_publishes_shares_and_edits_as_before(artifacts, uploads, report, quick_republish):
    tool = build_cowork_publish_tool()
    assert tool.handler is _cowork_publish_or_preview and ASK_FIRST_PUBLISH_RULE not in tool.prompt
    session = _session(artifacts)
    outcome = await tool.handler(session, {"file_path": report.name, "action": "publish", "access_mode": "public"})
    assert outcome.ok and uploads.call_count == 1

    docs = Docs(artifacts, ask_first=False)
    folder = await docs.create()
    _share(folder, mode="public")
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
    factory_home, factory_work_item_project, artifacts, uploads, report, quick_republish, monkeypatch, digests, factory,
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
    (digests / "factory-agent-ran").unlink()
    with db_session.get_open_session(factory_home.db_uri) as db:
        chat = ConversationService(ScopedSession(db, LOCAL_SCOPE)).create_conversation(
            topic="Turn", project_id=UUID(factory_work_item_project), harness="anton",
        )
        built = await harness.AntonHarness()._build_chat_session(chat, factory_workspace=workspace, docs=True)
    try:
        # From then on, what goes out by itself is compared with what the app wrote.
        assert app_written.agent_ran() is factory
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


@pytest.fixture
def turn_report(tmp_path, artifacts, report) -> Path:
    """A published page in the project that ``turns`` runs its turns in."""
    artifacts.parent.rename(tmp_path / ".anton")
    folder = tmp_path / ".anton" / "artifacts" / report.name
    _entry(folder, mode="public", link_title="Q3 report")
    return folder


@pytest.fixture
def titles_sent(monkeypatch) -> list[str]:
    """Each name a link was given by itself."""
    sent = []
    monkeypatch.setattr("anton.publisher.set_title", lambda _id, title, **_kwargs: sent.append(title), raising=False)
    return sent


@pytest.mark.link_title_sync
@pytest.mark.parametrize("ends", ["completes", "raises", "stopped"])
@pytest.mark.parametrize("factory", [True, False], ids=["factory", "ordinary"])
async def test_a_name_a_factory_turn_gave_stays_off_the_link_however_the_turn_ends(
    turns, factory_home, monkeypatch, turn_report, titles_sent, factory, ends,
):
    """An ordinary turn's end gives a shared link its artifact's new name. That would put text on the link that the
    person never allowed in a Factory agent's chat, so its name is held for the next allowed publish."""
    @contextmanager
    def lease(*, db_uri, conversation_id, project_id):
        yield AntonTurnWorkspace(folders=(factory_home.home,), ports={}) if factory else None

    async def stop_worktree_backends(_session):
        return None

    monkeypatch.setattr(teardown._Session, "close_worktree_backends", stop_worktree_backends, raising=False)
    monkeypatch.setattr(teardown._Session, "artifacts_touched", {turn_report.name}, raising=False)
    monkeypatch.setattr(anton_events, "registered_anton_store", lambda: factory_home.db_uri)
    monkeypatch.setattr(anton_launch, "anton_turn_workspace", lease)
    monkeypatch.setattr(anton_events, "turn_observer", lambda: workspace_observer("conv-1") if factory else None)
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    parked = asyncio.Event()

    async def body():
        _renamed(turn_report)
        if ends == "raises":
            raise RuntimeError("model call failed")
        if ends == "stopped":
            parked.set()
            await asyncio.Event().wait()
        return
        yield

    turn = asyncio.create_task(teardown._drain(turns.run(body)))
    try:
        if ends == "stopped":
            await parked.wait()
            turn.cancel()
        with nullcontext() if ends == "completes" else pytest.raises((RuntimeError, asyncio.CancelledError)):
            await turn
    finally:
        await chat_session.drain_scratchpad_closes()
    assert titles_sent == (["Another name"] if not factory and ends == "completes" else [])

    # The end of a later ordinary turn that touches the artifact.
    await artifact_rename.sync_turn_link_titles(
        turn_report.parent, LOCAL_SCOPE, project_id=None, tracked={turn_report.name},
    )
    assert titles_sent == ([] if factory else ["Another name"])


@pytest.mark.link_title_sync
async def test_an_ordinary_turns_rename_reaches_the_link_when_a_factory_turn_ends_during_it(
    turns, monkeypatch, turn_report, titles_sent,
):
    before = artifact_rename.link_titles_below(turn_report.parent)
    called = {"type": "tool_use", "id": "t1", "name": "update_artifact",
              "input": {"slug": turn_report.name, "name": "Another name"}}
    monkeypatch.setattr(teardown._Session, "artifacts_touched", {turn_report.name}, raising=False)
    monkeypatch.setattr(teardown._Session, "turn_messages", lambda _self: [
        {"role": "assistant", "content": [called]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]},
    ], raising=False)

    async def body():
        _renamed(turn_report)
        artifact_rename.hold_turn_names(turn_report.parent, before=before)
        return
        yield

    try:
        await teardown._drain(turns.run(body))
    finally:
        await chat_session.drain_scratchpad_closes()
    assert titles_sent == ["Another name"]
