"""Exercise an outside-edit card through the watcher, snapshot and window answer route."""

import asyncio
import json
from pathlib import Path
from uuid import UUID

import httpx
import pytest
from sqlmodel import Session, select

from cowork import app_secret, capability_tokens
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.db.session import get_engine
from cowork.factory.contract import FACTORY_SIGNED_IN_HEADER
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import events_after, sse_frame
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.memory_watch import capture_outside_slots, check_memory_slot
from cowork.factory.models import MemorySlotVersion, PageBlobRow
from cowork.factory.write_path import read_transaction
from cowork.models.project import Project
from cowork.server import create_app
from cowork.services.projects import ProjectService
from tests._launch_handoff import PROOF, TOKEN


BEARER = {"Authorization": f"Bearer {TOKEN}"}
WINDOW = {**BEARER, app_secret.WINDOW_PROOF_HEADER: PROOF, FACTORY_SIGNED_IN_HEADER: "1"}


@pytest.fixture
async def api(factory_home, factory_work_item_project, handoff_held, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setenv("COWORK_AUTH_TOKEN", TOKEN)
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_MEMORY_DIR", str(factory_home.home / "memory"))
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769") as client:
        yield client


def slot_file(uri, project):
    with read_transaction(db_uri=uri) as db:
        folder = Path(db.get_one(Project, UUID(project)).path) / ".anton" / "memory"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "rules.md"


async def open_cards(api):
    response = await api.get("/api/v1/factory/state", headers=BEARER)
    response.raise_for_status()
    return response.json()["open_asks"]


def versions(uri, project):
    with read_transaction(db_uri=uri) as db:
        rows = db.exec(select(MemorySlotVersion).where(
            MemorySlotVersion.project_key == project, MemorySlotVersion.slot == "rules",
        ).order_by(MemorySlotVersion.version)).all()
        return [(v.actor["kind"], v.restored_from, db.get_one(PageBlobRow, v.sha256).body) for v in rows]


async def test_stale_click_captures_new_bytes_and_the_first_current_answer_wins(api, factory_home, factory_work_item_project):
    uri, project = factory_home.db_uri, factory_work_item_project
    path = slot_file(uri, project)
    original = b"One rule.  \r\n"
    path.write_bytes(original)
    capture_outside_slots(db_uri=uri)
    assert await open_cards(api) == []

    path.write_bytes(original + b"Version two.\n")
    capture_outside_slots(db_uri=uri)
    card, = await open_cards(api)
    assert card["project_id"] == project and card["work_item_id"] is None and card["session_id"] is None
    assert not card["queue_blocked"]
    change = card["memory_change"]
    assert change["initial_snapshot"] and change["external_version_id"] == "2"
    root = f"/api/v1/factory/asks/{card['ask_id']}"
    decision = {"decision": "keep", "external_version_id": "2"}
    scope = capability_tokens.SessionScope(db_uri=uri, user_id="owner", project_id=project, harness="claude_code",
                                          work_item_id="work", flow_agent="build", launch_mode="own_login")
    token = capability_tokens.mint(purpose="mcp", session_id="test-agent", scope=scope)
    for headers in (BEARER, {"Authorization": f"Bearer {token}"}):
        denied = await api.post(root + "/answer", json=decision, headers=headers)
        assert denied.status_code == 403 and denied.headers["X-Cowork-Reason"] == "window_proof_required"
    assert len(versions(uri, project)) == 2 and path.read_bytes() == original + b"Version two.\n"

    # This edit hasn't reached the watcher yet. Even Revert may not replace it unseen.
    newest = original + b"Version two.\nVersion three."
    path.write_bytes(newest)
    stale = await api.post(root + "/answer", headers=WINDOW, json={**decision, "decision": "revert"})
    assert stale.status_code == 409 and stale.json()["detail"] == "memory_change_updated"
    updated, = await open_cards(api)
    assert updated["ask_id"] == card["ask_id"]
    assert updated["memory_change"]["external_version_id"] == "3"
    assert "+Version three." in updated["memory_change"]["diff"]
    assert path.read_bytes() == newest
    assert (await api.get(root + "/memory-change/diff", headers=WINDOW, params={"external_version_id": "2"})).status_code == 409
    replies = await asyncio.gather(*(api.post(root + "/answer", headers=WINDOW, json={
        "decision": choice, "external_version_id": "3",
    }) for choice in ("keep", "revert")))
    assert sorted(reply.status_code for reply in replies) == [200, 409]
    won_keep = replies[0].status_code == 200
    history = versions(uri, project)
    assert len(history) == 4
    assert history[-1] == ("user", 3 if won_keep else 1, newest if won_keep else original)
    assert path.read_bytes() == history[-1][2]
    capture_outside_slots(db_uri=uri)
    assert await open_cards(api) == []
    lifecycle = [r for r in events_after(db_uri=uri, after=0) if r.kind.startswith("ask.")]
    assert [(r.kind, r.session_id, r.project_id) for r in lifecycle] == [
        ("ask.opened", None, project), ("ask.updated", None, project), ("ask.answered", None, project),
    ]
    assert lifecycle[1].data == {"ask_id": card["ask_id"], "opened_seq": card["opened_seq"], "external_version_id": "3"}
    for record in lifecycle:
        def replay(owner):
            frame = sse_frame(row=record, epoch=1, desktop_owner=owner)
            return json.loads(frame.partition("data: ")[2])

        assert replay("owner")["kind"] == record.kind
        for owner in (None, "", "another"):
            assert replay(owner) == {"seq": record.seq, "kind": "stream.cursor", "project_id": "", "data": {}}


async def test_complete_diff_requires_its_owner_and_window(api, factory_home, factory_work_item_project, add_factory_project, monkeypatch):
    uri = factory_home.db_uri
    first, second = factory_work_item_project, add_factory_project(name="second")
    for project in (first, second):
        file = slot_file(uri, project)
        file.write_bytes(b"original\n")
        check_memory_slot(db_uri=uri, project_key=project, slot="rules")
        file.write_bytes(b"api_key=sample-for-this-test\n" + b"x" * 12000 + b"LAST\r\n")
        check_memory_slot(db_uri=uri, project_key=project, slot="rules")
    cards = await open_cards(api)
    assert sorted(c["project_id"] for c in cards) == sorted([first, second])
    assert len({c["ask_id"] for c in cards}) == 2
    row = cards[0]
    preview = row["memory_change"]["diff"]
    assert "[redacted]" in preview and "sample-for-this-test" not in preview and "LAST" not in preview
    assert all("sample-for-this-test" not in str(e.data) for e in events_after(db_uri=uri, after=0))
    root = f"/api/v1/factory/asks/{row['ask_id']}"
    params = {"external_version_id": "2"}
    assert (await api.get(root + "/memory-change/diff", headers=BEARER, params=params)).status_code == 403
    diff = await api.get(root + "/memory-change/diff", headers=WINDOW, params=params)
    assert diff.status_code == 200 and diff.headers["Cache-Control"] == "no-store"
    assert "sample-for-this-test" in diff.json()["diff"] and diff.json()["diff"].endswith("LAST\r\n")
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "other")
    assert await open_cards(api) == []
    assert (await api.get(root + "/memory-change/diff", headers=WINDOW, params=params)).status_code == 404
    denied = await api.post(root + "/answer", headers=WINDOW, json={"decision": "keep", **params})
    assert denied.status_code == 404
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "owner")
    assert len(await open_cards(api)) == 2


def test_diff_identifies_line_endings_and_marks_only_unterminated_final_lines():
    from cowork.factory.memory_change_asks import _diff

    diff = _diff(before=b"first\rsecond\r\nthird", after=b"first\nsecond\nthird\n", preview=False)
    assert "-first\r\\ Line ending: CR\n" in diff
    assert "-second\r\n\\ Line ending: CRLF\n" in diff
    assert "+first\n\\ Line ending: LF\n" in diff
    assert diff.count("No newline at end of file") == 1
    assert "-third\n\\ No newline at end of file" in diff


def test_diff_labels_line_endings_in_a_hunk_with_added_lines():
    from cowork.factory.memory_change_asks import _diff

    diff = _diff(before=b"a\r\nb\r\n", after=b"a\nb\nc\n", preview=False)
    for line in ("-a\r\n\\ Line ending: CRLF\n", "-b\r\n\\ Line ending: CRLF\n",
                 "+a\n\\ Line ending: LF\n", "+b\n\\ Line ending: LF\n"):
        assert line in diff
    assert "+c\n\\" not in diff


def test_a_change_without_its_scope_names_no_tier():
    from pydantic import ValidationError

    from cowork.factory.memory_change_asks import change_slot_key
    from cowork.factory.models import AskRow

    change = {"slot": "lessons", "repo": "github.com/mindsdb/cowork-server", "external_version_id": "2", "diff": ""}
    row = AskRow(ask_id="memory-change-1", kind="memory_change", project_id="project", memory_change=change)
    with pytest.raises(ValidationError):
        change_slot_key(row=row)
    row.memory_change = {**change, "scope": "repository"}
    assert change_slot_key(row=row) == "repo:github.com/mindsdb/cowork-server"


async def test_diff_shows_separated_edits_without_marking_unchanged_rules(api, factory_home, factory_work_item_project):
    uri, project = factory_home.db_uri, factory_work_item_project
    path = slot_file(uri, project)
    lines = [f"Rule {i}.\r\n" for i in range(30)]
    path.write_bytes("".join(lines).encode())
    check_memory_slot(db_uri=uri, project_key=project, slot="rules")
    lines[2] = "New advice.\r\n"
    lines[25] = "New ending.\n"
    path.write_bytes("".join(lines).encode())
    check_memory_slot(db_uri=uri, project_key=project, slot="rules")
    card, = await open_cards(api)
    response = await api.get(f"/api/v1/factory/asks/{card['ask_id']}/memory-change/diff",
                             params={"external_version_id": "2"}, headers=WINDOW)
    response.raise_for_status()
    diff = response.json()["diff"]
    assert diff == card["memory_change"]["diff"] and diff.count("@@ -") == 2
    assert "-Rule 2.\r\n+New advice.\r\n" in diff
    assert "-Rule 25.\r\n+New ending.\n" in diff
    assert " Rule 3.\r\n" in diff and "Rule 14." not in diff


async def test_global_and_managed_use_selected_project_while_project_slots_keep_their_own_ids(
    api, factory_home, factory_work_item_project, add_factory_project, monkeypatch,
):
    uri = factory_home.db_uri
    first = factory_work_item_project
    selected = add_factory_project(name="selected")
    with Session(get_engine(uri)) as session:
        service = ProjectService(ScopedSession(session, LOCAL_SCOPE))
        service.update_project(UUID(selected), is_active=True)
        assert str(service.get_active_project().id) == selected
        assert not service.get_project(UUID(first)).is_active

    managed = factory_home.home / "operator"
    monkeypatch.setenv("COWORK_MANAGED_DIR", str(managed))
    get_app_settings.cache_clear()
    files = {
        ("project", first): slot_file(uri, first),
        ("project", selected): slot_file(uri, selected),
        ("global", selected): factory_home.home / "memory" / "rules.md",
        ("managed", selected): managed / "memory" / "rules.md",
    }
    for path in files.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"Original rule.\n")
    capture_outside_slots(db_uri=uri)
    assert await open_cards(api) == []
    for (scope, project), path in files.items():
        path.write_text(f"Rule for {scope} {project}.\n")
    capture_outside_slots(db_uri=uri)

    cards = await open_cards(api)
    assert len(cards) == len(files) == len({card["ask_id"] for card in cards})
    assert {(card["memory_change"]["scope"], card["project_id"]) for card in cards} == set(files)
    for card in cards:
        change = card["memory_change"]
        assert change["slot"] == "rules"
        assert f"+Rule for {change['scope']} {card['project_id']}.\n" in change["diff"]

    # An open global or managed card stays with its original Project across later edits.
    with Session(get_engine(uri)) as session:
        ProjectService(ScopedSession(session, LOCAL_SCOPE)).update_project(UUID(first), is_active=True)
    for scope in ("global", "managed"):
        files[(scope, selected)].write_text("Next revision.\n")
    capture_outside_slots(db_uri=uri)
    updated = await open_cards(api)
    assert {card["ask_id"] for card in updated} == {card["ask_id"] for card in cards}
    assert {(card["memory_change"]["scope"], card["project_id"], card["memory_change"]["external_version_id"])
            for card in updated if card["memory_change"]["scope"] != "project"} == {
        ("global", selected, "3"), ("managed", selected, "3"),
    }
