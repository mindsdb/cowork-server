"""In Autopilot, a project lesson with a typed quote and a new repository fact with evidence save at once, with
their source and no card. Every rule, profile line and replacement still waits for the user's card."""

import json
from datetime import datetime
from uuid import uuid4

import httpx
import pytest
from sqlmodel import select

from cowork.common.settings.user_settings import UserSettings
from cowork.factory import memory_versions, rule_proposals
from cowork.factory.memory_versions import recover_pending_rule_slots
from cowork.factory.memory_watch import check_memory_slot
from cowork.factory.models import MemoryRepositoryFact, MemoryRuleQuote, MemorySlotVersion
from cowork.factory.notifier import notifier_for
from cowork.factory.repository_facts import fact_id
from cowork.factory.rule_proposals import RuleProposalInput
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import read_transaction
from cowork.server import create_app
from tests.factory import test_factory_mcp as mcp
from tests.factory.test_repository_facts import (  # noqa: F401 - fixtures
    FACT, SERVER, WINDOW, _answer, _card, _lessons, _outcomes, agent, bash, memory_on, propose, work,
)
from tests.factory.test_rule_cards import QUOTE, boundary

LESSON = "Prefer purple in every chart."


@pytest.fixture
def mode(request, monkeypatch, memory_on):  # noqa: F811
    """The Memory mode, ``autopilot`` unless a test parametrizes it."""
    chosen = getattr(request, "param", "autopilot")
    monkeypatch.setattr(rule_proposals, "get_user_settings", lambda scope: UserSettings(memory_mode=chosen))
    return chosen


@pytest.fixture(autouse=True)
def project_folder(factory_home):
    """The Cowork project's folder, which a project's memory lives in."""
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)


async def _lesson(client, token, **arguments):
    return await mcp.library_call(client, token, "memory_propose", **(
        {"slot": "lessons", "scope": "project", "text": LESSON, "quote": QUOTE} | arguments))


def _project_lessons(factory_home):
    return factory_home.home / "projects" / "alpha" / ".anton" / "memory" / "lessons.md"


def _head(scope, key):
    with read_transaction(db_uri=scope.db_uri) as db:
        return db.exec(select(MemorySlotVersion).where(MemorySlotVersion.project_key == key, MemorySlotVersion.slot == "lessons")
                       .order_by(MemorySlotVersion.version.desc())).first()


def _open_asks(scope):
    return read_factory_state(db_uri=scope.db_uri, owner_user_id=scope.user_id).open_asks


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_autopilot_saves_a_lesson_with_its_source_and_a_duplicate_moves_its_date(agent, mode, factory_home):
    scope, token, client = agent
    boundary(scope, start=True)
    assert await _lesson(client, token) == {"state": "saved"}
    assert _project_lessons(factory_home).read_text() == f"- {LESSON}\n"
    head = _head(scope, scope.project_id)
    assert head.actor == {"kind": "agent", "agent": "build-caller", "session_id": "caller",
                          "work_item_id": scope.work_item_id}
    assert head.ask_id.startswith("memory-auto-") and head.publish_from is None
    with read_transaction(db_uri=scope.db_uri) as db:
        source = db.get_one(MemoryRepositoryFact, (scope.project_id, fact_id(LESSON)))
        quote, = db.exec(select(MemoryRuleQuote).where(MemoryRuleQuote.project_key == scope.project_id)).all()
    assert (source.saved_by, source.agent, source.session_id, source.work_item_id) == (
        "automatically", "build-caller", "caller", scope.work_item_id)
    assert (source.command, source.tool_use_id, source.source, source.evidence) == (None, None, None, None)
    assert (quote.quote, quote.version, quote.session_id) == (QUOTE, head.version, "caller")

    duplicate = await _lesson(client, token)
    assert duplicate["state"] == "duplicate"
    with read_transaction(db_uri=scope.db_uri) as db:
        refreshed = db.get_one(MemoryRepositoryFact, (scope.project_id, fact_id(LESSON)))
    assert refreshed.at == datetime.fromisoformat(duplicate["date"]) > source.at
    boundary(scope, start=False)
    assert _open_asks(scope) == []
    assert _outcomes(scope) == ["saved", "duplicate"]


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_autopilot_saves_a_new_fact_with_its_evidence(agent, mode, memory_on, monkeypatch):  # noqa: F811
    scope, token, client = agent
    boundary(scope, start=True)
    call = bash(scope, "toolu_1", output=json.dumps({"stdout": "ok"}))
    refreshes = []
    monkeypatch.setattr(notifier_for(db_uri=scope.db_uri), "publish_state_change", lambda: refreshes.append(1))
    assert await propose(client, token, evidence="toolu_1") == {"state": "saved"}
    # Open windows reload Memories, since no event carries the new version.
    assert refreshes == [1]
    assert _lessons(memory_on) == f"- {FACT}\n"
    head = _head(scope, "repo:" + SERVER)
    assert head.actor["kind"] == "agent" and head.publish_from is None
    with read_transaction(db_uri=scope.db_uri) as db:
        source = db.get_one(MemoryRepositoryFact, ("repo:" + SERVER, fact_id(FACT)))
    assert (source.saved_by, source.command, source.tool_use_id, source.source) == (
        "automatically", "uv sync --locked", "toolu_1", "hook")
    assert source.evidence == call.data

    bash(scope, "toolu_2")
    duplicate = await propose(client, token, evidence="toolu_2", text=FACT.replace(" ", "  "))
    assert duplicate["state"] == "duplicate"
    with read_transaction(db_uri=scope.db_uri) as db:
        assert db.get_one(MemoryRepositoryFact, ("repo:" + SERVER, fact_id(FACT))).at > source.at
    boundary(scope, start=False)
    assert _open_asks(scope) == []
    assert _outcomes(scope) == ["saved", "duplicate"]


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_autopilot_still_sends_rules_profile_lines_and_replacements_to_the_card(agent, mode, memory_on,  # noqa: F811
                                                                                    factory_home):
    scope, token, client = agent
    tier = memory_on / "repositories" / SERVER
    tier.mkdir(parents=True)
    (tier / "lessons.md").write_text("- Run make test.\n")
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    rule = await mcp.library_call(client, token, "memory_propose", slot="rules", scope="global", kind="always",
                                  text="Use purple.", quote=QUOTE)
    assert rule["state"] == "pending"
    profile = await mcp.library_call(client, token, "memory_propose", slot="profile", scope="global",
                                     text="Likes purple.", quote=QUOTE)
    replacing = await propose(client, token, evidence="toolu_1", replaces="Run make test.")
    assert profile == replacing == rule
    # A lesson can't name one it replaces, and a global lesson stays refused.
    assert await _lesson(client, token, replaces="Prefer green.") == (
        "invalid_argument: Only a changed rule or repository fact can replace another")
    assert await _lesson(client, token, scope="global") == "read_only_scope"
    boundary(scope, start=False)
    assert [item.text for item in _card(scope).rules] == ["Use purple.", "Likes purple.", FACT]
    assert (tier / "lessons.md").read_text() == "- Run make test.\n"
    assert not (memory_on / "rules.md").exists() and not (memory_on / "profile.md").exists()
    assert not _project_lessons(factory_home).exists()


@pytest.mark.parametrize("mode", ["copilot"], indirect=True)
@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_copilot_sends_lessons_and_facts_to_the_card(agent, mode, memory_on, factory_home):  # noqa: F811
    scope, token, client = agent
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    pending = await _lesson(client, token)
    assert pending["state"] == "pending"
    assert await propose(client, token, evidence="toolu_1") == pending
    boundary(scope, start=False)
    assert [item.text for item in _card(scope).rules] == [LESSON, FACT]
    assert not _project_lessons(factory_home).exists() and not (memory_on / "repositories" / SERVER).exists()


@pytest.mark.parametrize("settings", [UserSettings(memory_mode="off"),
                                      UserSettings(memory_enabled=False, memory_mode="autopilot")])
@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_memory_off_saves_nothing(agent, mode, monkeypatch, settings, factory_home):
    scope, token, client = agent
    monkeypatch.setattr(rule_proposals, "get_user_settings", lambda scope: settings)
    boundary(scope, start=True)
    bash(scope, "toolu_1")
    assert await _lesson(client, token) == "memory_off"
    assert await propose(client, token, evidence="toolu_1") == "memory_off"
    assert not _project_lessons(factory_home).exists()


class _Crash(BaseException):
    pass


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_crash_before_the_write_recovers_at_start_without_an_outside_edit_card(agent, mode, monkeypatch,
                                                                                   factory_home):
    scope, token, client = agent
    boundary(scope, start=True)

    def crash(*, db_uri, ask_id):
        raise _Crash

    with monkeypatch.context() as crashing:
        crashing.setattr(memory_versions, "publish_rule_slots", crash)
        with pytest.raises(_Crash):
            rule_proposals.propose(scope=scope, session_id="caller", args=RuleProposalInput(
                slot="lessons", scope="project", text=LESSON, quote=QUOTE))
    staged = _head(scope, scope.project_id)
    assert staged.actor["kind"] == "agent" and staged.publish_from == ""
    assert not _project_lessons(factory_home).exists()
    # The watcher leaves the staged save to its publication.
    _project_lessons(factory_home).parent.mkdir(parents=True, exist_ok=True)
    check_memory_slot(db_uri=scope.db_uri, project_key=scope.project_id, slot="lessons")
    assert _head(scope, scope.project_id).version == staged.version

    recover_pending_rule_slots(db_uri=scope.db_uri)
    assert _project_lessons(factory_home).read_text() == f"- {LESSON}\n"
    head = _head(scope, scope.project_id)
    assert (head.version, head.publish_from) == (staged.version, None)
    check_memory_slot(db_uri=scope.db_uri, project_key=scope.project_id, slot="lessons")
    assert _head(scope, scope.project_id).version == staged.version and _open_asks(scope) == []


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_an_outside_edit_after_an_automatic_save_opens_a_card_against_that_save(agent, mode, factory_home,
                                                                                    handoff_held):
    scope, token, client = agent
    boundary(scope, start=True)
    assert await _lesson(client, token) == {"state": "saved"}
    path = _project_lessons(factory_home)
    check_memory_slot(db_uri=scope.db_uri, project_key=scope.project_id, slot="lessons")
    assert _open_asks(scope) == []

    path.write_text(f"- {LESSON}\n- Added by hand.\n")
    check_memory_slot(db_uri=scope.db_uri, project_key=scope.project_id, slot="lessons")
    card, = _open_asks(scope)
    assert card.kind == "memory_change"
    assert "+- Added by hand." in card.memory_change.diff and f"+- {LESSON}" not in card.memory_change.diff
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769") as api:
        reverted = await api.post(f"/api/v1/factory/asks/{card.ask_id}/answer", headers=WINDOW, json={
            "decision": "revert", "external_version_id": card.memory_change.external_version_id})
    assert reverted.status_code == 200, reverted.text
    assert path.read_text() == f"- {LESSON}\n"


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_an_outside_edit_before_the_write_keeps_its_bytes_and_refuses_the_save(agent, mode, monkeypatch,
                                                                                   factory_home):
    scope, token, client = agent
    path = _project_lessons(factory_home)
    path.parent.mkdir(parents=True)
    publish = memory_versions.publish_rule_slots

    def edit_first(*, db_uri, ask_id):
        path.write_text("- Added by hand.\n")
        return publish(db_uri=db_uri, ask_id=ask_id)

    monkeypatch.setattr(memory_versions, "publish_rule_slots", edit_first)
    boundary(scope, start=True)
    refusal = await _lesson(client, token)
    assert refusal.startswith("memory_slot_changed")
    assert path.read_text() == "- Added by hand.\n"
    head = _head(scope, scope.project_id)
    assert head.actor["kind"] == "external" and head.publish_from is None
    with read_transaction(db_uri=scope.db_uri) as db:
        assert not db.exec(select(MemorySlotVersion).where(
            MemorySlotVersion.project_key == scope.project_id, MemorySlotVersion.actor["kind"].as_string() == "agent",
            MemorySlotVersion.ask_id.is_not(None))).all()
    assert _outcomes(scope) == ["memory_slot_changed"]


@pytest.mark.parametrize("mode", ["copilot"], indirect=True)
@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_an_automatic_save_blocks_undo_of_an_earlier_card(agent, mode, monkeypatch, factory_home, handoff_held):
    scope, token, client = agent
    boundary(scope, start=True)
    pending = await _lesson(client, token)
    boundary(scope, start=False)
    assert (await _answer(pending["ask_id"], "save")).status_code == 200
    monkeypatch.setattr(rule_proposals, "get_user_settings", lambda scope: UserSettings(memory_mode="autopilot"))
    boundary(scope, start=True, index=2)
    assert await _lesson(client, token, text="Prefer owls.") == {"state": "saved"}
    assert _project_lessons(factory_home).read_text() == f"- {LESSON}\n- Prefer owls.\n"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769") as api:
        undone = await api.post(f"/api/v1/factory/asks/{pending['ask_id']}/undo", headers=WINDOW)
    assert undone.status_code == 409
    assert _project_lessons(factory_home).read_text() == f"- {LESSON}\n- Prefer owls.\n"


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_memories_list_and_remove_automatic_lessons(agent, mode, factory_home, handoff_held):
    scope, token, client = agent
    boundary(scope, start=True)
    assert await _lesson(client, token) == {"state": "saved"}
    path = _project_lessons(factory_home)
    path.write_text(f"- {LESSON}\n- Added by hand.\n")
    route = "/api/v1/factory/memory/repositories"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769") as api:
        body = (await api.get(route, headers=WINDOW)).json()
        assert body["repositories"] == []
        project, = body["projects"]
        assert (project["project_id"], project["version"]) == (scope.project_id, 2)
        lesson, = project["lessons"]
        assert lesson["id"] == fact_id(LESSON) and lesson["text"] == LESSON
        assert {key: value for key, value in lesson["source"].items() if key != "at"} == {
            "agent": "build-caller", "work_item_id": scope.work_item_id, "work_item_title": "Teach the facts",
            "session_id": "caller", "command": None, "saved_by": "automatically",
        }

        for refused in ({"fact_id": fact_id(LESSON)},
                        {"key": SERVER, "project_id": scope.project_id, "fact_id": fact_id(LESSON)},
                        {"project_id": "General", "fact_id": fact_id(LESSON)}):
            assert (await api.post(route + "/remove", headers=WINDOW, json=refused)).status_code == 422, refused
        for unknown in ({"project_id": str(uuid4()), "fact_id": fact_id(LESSON)},
                        {"project_id": scope.project_id, "fact_id": fact_id("Never saved.")}):
            assert (await api.post(route + "/remove", headers=WINDOW, json=unknown)).status_code == 404, unknown
        removed = await api.post(route + "/remove", headers=WINDOW,
                                 json={"project_id": scope.project_id, "fact_id": fact_id(LESSON)})
        assert removed.status_code == 200 and removed.json() == {"version": 4}
        assert path.read_text() == "- Added by hand.\n"
        assert (await api.get(route, headers=WINDOW)).json() == {"repositories": [], "projects": []}
    with read_transaction(db_uri=scope.db_uri) as db:
        assert db.get(MemoryRepositoryFact, (scope.project_id, fact_id(LESSON))) is None


@pytest.mark.parametrize("mode", ["copilot"], indirect=True)
@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_memories_lists_a_card_saved_lesson_with_its_source(agent, mode, factory_home, handoff_held):
    scope, token, client = agent
    boundary(scope, start=True)
    pending = await _lesson(client, token)
    boundary(scope, start=False)
    assert (await _answer(pending["ask_id"], "save")).status_code == 200
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769") as api:
        project, = (await api.get("/api/v1/factory/memory/repositories", headers=WINDOW)).json()["projects"]
    lesson, = project["lessons"]
    assert lesson["text"] == LESSON
    assert (lesson["source"]["agent"], lesson["source"]["work_item_id"], lesson["source"]["saved_by"]) == (
        "build-caller", scope.work_item_id, "card")


@pytest.mark.parametrize("agent", ["claude_code"], indirect=True)
async def test_a_failed_write_reports_the_failure_and_recovery_finishes_it(agent, mode, monkeypatch, factory_home):
    from cowork.harnesses.memory.store import MemoryStore

    scope, token, client = agent
    boundary(scope, start=True)

    def unavailable(store, *, slot, body, create_only=False):
        raise OSError("simulated unavailable slot")

    with monkeypatch.context() as broken:
        broken.setattr(MemoryStore, "publish_version_bytes", unavailable)
        assert await _lesson(client, token) == "memory_publication_failed"
    assert _outcomes(scope) == ["memory_publication_failed"]
    recover_pending_rule_slots(db_uri=scope.db_uri)
    assert _project_lessons(factory_home).read_text() == f"- {LESSON}\n"
    assert _head(scope, scope.project_id).publish_from is None
