"""The go check, a failed launch and the hosted tab's row, through the real app.

Each refusal is checked on the stored ask: a refused go check marks no go
used and records no launch.
"""

import asyncio
import errno
import hashlib
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
import yaml
from sqlmodel import SQLModel

from cowork import app_secret
from cowork import capability_tokens as caps
from cowork.coding.project_models import RepositoryResource
from cowork.coding.project_store import CodeProjectStore
from cowork.coding.skill_layers import SkillLayers, read_bundle
from cowork.coding.skill_library import SkillLibraryService
from cowork.coding import skill_runtime
from cowork.coding.skill_runtime import SkillRuntimeResolver
from cowork.common.settings.app_settings import get_app_settings
from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory import launches, relaunch
from cowork.factory.ask_broker import get_ask_broker, settle_in_transaction
from cowork.factory.ask_records import Ask, Grant, Proposal
from cowork.factory.contract import (
    ERROR_SKILL_HEADER,
    ERROR_SKILL_LAYER_HEADER,
    ERROR_SKILL_SOURCE_HEADER,
    FACTORY_SIGNED_IN_HEADER,
    FACTORY_WORK_ITEMS_PATH,
    GO_CHECK_BUDGET_SECONDS,
    GO_CHECK_PATH,
    HOSTED_TAB_EXIT_PATH,
    HOSTED_TAB_PATH,
    HOSTED_TAB_RELAUNCH_PATH,
    HOSTED_TAB_VISIBILITY_PATH,
    HOSTED_TABS_RESTORABLE_PATH,
    LAUNCH_SEQ_HEADER,
    REPAIR_MCP_SHIM_PATH,
    LAUNCH_FAILED_PATH,
    SESSION_END_PATH,
    SIDELOAD_PATH,
    STOP_OBSERVATION_PATH,
    GoCheckRequest,
    PluginSkill,
)
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import append_event, events_after
from cowork.factory.findings_stages import section_text
from cowork.factory.first_start import FactoryStartPick, first_proposal
from cowork.factory.events import SessionLaunching, SessionLaunchingData
from cowork.factory.go_records import GoPick, record_go
from cowork.factory.hooks import create_hook_app
from cowork.factory.kind_of_work import seed_kind_of_work
from cowork.factory.kind_pick_contract import FACTORY_START_PREFILL_PATH
from cowork.factory.launch_frame import factory_frame
from cowork.factory.library import (
    item_findings_id, page_version_markdown_in_transaction, store_library_folder, write_page,
)
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.measurement_rollups import get_run_rollup
from cowork.factory.models import (
    AskRow, FactoryClaudeHookState, FactoryHostedExit, FactoryHostedTab, FactoryLaunchCancellation,
    FactoryWorkItemRow, LibraryPageRow,
)
from cowork.factory.otlp_store import LaunchSwitches
from cowork.factory.records import (
    LibraryUpdateSessionRecord,
    NextAgentSessionRecord,
    StartBoxSessionRecord,
    read_session_record,
)
from cowork.factory.repository_memory import memory_root
from cowork.factory.snapshot import read_factory_state
from cowork.factory.starter_skills import skills_instruction, starter_skill_names
from cowork.factory.work_item_contracts import (
    RepositorySelection, WorkItemCreate, WorkItemPatch, short_work_item_id,
)
from cowork.factory.work_items import create_work_item, get_work_item, patch_work_item
from cowork.factory.write_path import read_transaction, write_transaction
from cowork.models.skill_user_setting import SkillUserSetting
from cowork.server import create_app
from cowork.services.skill_user_settings import stage_enabled_for_me
from cowork.services.skills import BUILTIN_SKILLS_DIR, SkillService
from cowork.schemas.skills import FactorySkillFields
from tests.factory.conftest import GO_CHECK_TEST_BUDGET_SECONDS

HANDOFF = app_secret.LaunchHandoff(app_secret="a" * 64, auth_token="b" * 64, window_proof="c" * 64)
BEARER = {"Authorization": "Bearer " + HANDOFF.auth_token}
DESKTOP = {**BEARER, app_secret.HEADER: HANDOFF.app_secret}
WINDOW = {**BEARER, app_secret.WINDOW_PROOF_HEADER: HANDOFF.window_proof}
OWNER = "owner"
ASK = "next-build"
#: A start line a shell would expand, quoted, split or read as a flag.
START_LINE = "Start work on wi_1: it's \"done\" when $(id) and `whoami`\nprint nothing --dangerously-skip-permissions"
#: ``claude --version`` as desktop main sends it with the check.
HARNESS_VERSION = "2.1.336"
PICK = GoPick(
    flow_agent="start_work", harness="claude_code", launch_mode="own_login", model="claude-opus-5-5",
    effort="xhigh", ultracode=True, mode="manual",
)


@dataclass(frozen=True)
class Store:
    db_uri: str
    project_id: str
    work_item_id: str
    home: Path


@pytest.fixture
def store(factory_home, factory_work_item_project, monkeypatch) -> Store:
    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "true")
    monkeypatch.setattr(app_secret, "_handoff", HANDOFF)
    monkeypatch.setattr(caps, "_records", {})
    monkeypatch.setattr(caps, "_hosted_launches", {})
    get_app_settings.cache_clear()
    run_factory_migrations(db_uri=factory_home.db_uri)
    item = create_work_item(
        db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=factory_work_item_project,
        item=WorkItemCreate(title="Add retry to the sync job"),
    )
    return Store(
        db_uri=factory_home.db_uri, project_id=factory_work_item_project, work_item_id=item.id, home=factory_home.home,
    )


def _client() -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://127.0.0.1:8769")


def _session() -> str:
    return str(uuid4())


def images_folder(store: Store) -> str:
    """The real path of the store's project's Library images/, which every launch reads."""
    return os.path.realpath(store_library_folder(db_uri=store.db_uri) / store.project_id / "images")


def _base_name(store: Store) -> str:
    """The first name a Start work launch on the store's work item takes."""
    return f"start-work-{short_work_item_id(store.work_item_id)}"


def open_next_agent(
    store: Store, *, ask_id: str = ASK, work_item_id: str | None = None, on_work_item: bool = True,
) -> None:
    """A Start work proposal on the store's work item; ``on_work_item=False`` opens it on no work item."""
    work_item_id = (work_item_id or store.work_item_id) if on_work_item else None
    get_ask_broker(db_uri=store.db_uri).open(
        ask=Ask(
            ask_id=ask_id, kind="next_agent", summary="Start work", answerable_in=["inbox"],
            work_item_id=work_item_id,
            proposal=Proposal(
                flow_agent="start_work", work_item_id=work_item_id, start_line=START_LINE,
                harness="claude_code", launch_mode="own_login", working_folder="/tmp/work",
            ),
        ),
        user_id=OWNER, project_id=store.project_id, source="sidecar",
    )


def recorded_go(store: Store, *, pick: GoPick = PICK, ask_id: str = ASK) -> None:
    open_next_agent(store, ask_id=ask_id)
    record_go(db_uri=store.db_uri, ask_id=ask_id, pick=pick, start_line=START_LINE, go_by="click")


def store_go_directly(store: Store, *, pick: GoPick, go_by: str, on_work_item: bool = True) -> None:
    """A go written past ``record_go``'s checks, to reach the go check's own refusals."""
    open_next_agent(store, on_work_item=on_work_item)
    with write_transaction(db_uri=store.db_uri) as db:
        row = db.get(AskRow, ASK)
        row.go_pick, row.go_start_line, row.go_by = pick.model_dump(mode="json"), START_LINE, go_by
        row.go_recorded_at = row.opened_at
        settle_in_transaction(session=db, row=row, decision="start", source="sidecar", answered_in="auto")


def stored_ask(store: Store, *, ask_id: str = ASK) -> AskRow:
    with read_transaction(db_uri=store.db_uri) as db:
        return db.get(AskRow, ask_id)


def launches_of(store: Store) -> list:
    return [row for row in events_after(db_uri=store.db_uri, after=0) if row.kind == "session.launching"]


def assert_nothing_used(store: Store) -> None:
    row = stored_ask(store)
    if row is not None:
        assert (row.go_used_at, row.launch_session_id) == (None, None)
    assert launches_of(store) == []
    assert get_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id).session_ids == []


async def check(
    client: httpx.AsyncClient, *, session_id: str, ask_id: str = ASK, headers=DESKTOP, telemetry: str = "cowork",
    harness_version: str | None = HARNESS_VERSION, expected_opened_seq: int | None = None, shell_effort_override: str | None = None,
) -> httpx.Response:
    return await client.post(GO_CHECK_PATH, headers=headers, json={
        "ask_id": ask_id, "session_id": session_id, "telemetry": telemetry, "harness_version": harness_version,
        **({"expected_opened_seq": expected_opened_seq} if expected_opened_seq is not None else {}),
        **({"shell_effort_override": shell_effort_override} if shell_effort_override is not None else {}),
    })


async def settle_processes(*, client: httpx.AsyncClient, batch: dict) -> None:
    """Desktop main is done with the process of each coordinator the Stop's answer lists, so its row reads Stopped."""
    for listed in batch.get("stopped_coordinators", []):
        settled = await client.post(STOP_OBSERVATION_PATH, headers=DESKTOP, json={
            "session_id": listed["session_id"], "attempt_id": listed["attempt_id"], "outcome": "process_settled",
            "at": datetime.now(UTC).isoformat(),
        })
        assert settled.status_code == 204, settled.text


async def test_a_link_at_the_images_folder_grants_nothing_and_the_go_still_answers(store, tmp_path, caplog):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    project = store_library_folder(db_uri=store.db_uri) / store.project_id
    project.mkdir(parents=True, exist_ok=True)
    (project / "images").symlink_to(elsewhere, target_is_directory=True)
    recorded_go(store)
    async with _client() as client:
        response = await check(client, session_id=_session())
    assert response.status_code == 200, response.text
    assert "read_folders" not in response.json()
    assert any(getattr(record, "event", None) == "factory_library_images_not_granted" for record in caplog.records)
    assert list(elsewhere.iterdir()) == []


@pytest.mark.parametrize(("contents", "skips"), [('{"permissions":{"defaultMode":"dontAsk"}}', True), ("{", None)])
async def test_changed_hosted_claude_permissions_reopen_the_auto_go_for_a_person(store, contents, skips):
    open_next_agent(store)
    pick = PICK.model_copy(update={"launch_mode": "mindshub"})
    record_go(db_uri=store.db_uri, ask_id=ASK, pick=pick, start_line=START_LINE, go_by="auto")
    # The work item is in Auto, so the hosted settings alone stop Auto's go.
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactoryWorkItemRow, store.work_item_id).mode = "auto"
    old_opening = stored_ask(store).opened_seq
    folder = store.home / "claude-mindshub" / store.project_id
    folder.mkdir(parents=True)
    (folder / "settings.json").write_text(contents)
    async with _client() as client:
        refused = await check(client, session_id=_session(), expected_opened_seq=old_opening)
        assert (refused.status_code, refused.json()) == (409, {"detail": "go_auto_skips_asks"})
        assert_nothing_used(store)
        (card,) = read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER).open_asks
        assert card.opened_seq > old_opening
        assert card.claude_mindshub_skips_asks is skips
        assert card.proposal.launch_mode == "mindshub"
        assert stored_ask(store).go_by is None
        record_go(db_uri=store.db_uri, ask_id=ASK, pick=PICK, start_line=START_LINE, go_by="click")
        assert (await check(client, session_id=_session(), expected_opened_seq=card.opened_seq)).status_code == 200


def plant_memory(store: Store) -> None:
    global_root = Path(get_app_settings().memory.root_dir)
    global_root.mkdir(parents=True, exist_ok=True)
    (global_root / "profile.md").write_text("Sam, staff engineer\n")
    (global_root / "rules.md").write_text("Always run the tests before a commit.\n")
    project = store.home / "projects" / "alpha" / ".anton" / "memory"
    project.mkdir(parents=True)
    (project / "rules.md").write_text("Never touch the vendored folder.\n")
    (project / "lessons.md").write_text("The sync job retries three times.\n")


#: The memory.md line for a work item on one GitHub repository whose facts file holds two facts.
REPOSITORY_FACTS_LINE = (
    'Repository facts: mindsdb/cowork-server (2). memory_read reads them (scope "repository", repo as listed here).'
)


def plant_repository_facts(store: Store, *, add_resources) -> None:
    """Put the store's work item on a GitHub repository whose facts file holds two facts."""
    add_resources(RepositoryResource(
        id="server", name="server", source_url="https://github.com/MindsDB/cowork-server.git", default_branch="main",
    ))
    patch_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id,
                    patch=WorkItemPatch(repositories=[RepositorySelection(resource_id="server")]))
    facts = memory_root() / "repositories" / "github.com" / "mindsdb" / "cowork-server" / "lessons.md"
    facts.parent.mkdir(parents=True)
    facts.write_text("- Run uv sync --locked before pytest.\n- The parser tests need Python 3.13.\n")


def assert_inline_builtin(skill: dict) -> None:
    """Only the requirements in a packaged skill acquire Claude's plugin prefix."""
    original = (BUILTIN_SKILLS_DIR / skill["name"] / "SKILL.md").read_text(encoding="utf-8")
    _, header, body = original.split("---", 2)
    _, given, given_body = skill["markdown"].split("---", 2)
    expected = yaml.safe_load(header)
    metadata = expected.get("metadata", {})
    if refs := metadata.get("cowork.requires"):
        metadata["cowork.requires"] = ", ".join("cowork-factory:" + name.strip() for name in refs.split(","))
    assert yaml.safe_load(given) == expected
    assert (given_body, skill["files"]) == (body, [])


async def test_a_yes_marks_the_go_used_and_records_the_launch_in_one_write(store, factory_home):
    plant_memory(store)
    recorded_go(store)
    session = _session()
    shim = store.home / "bin" / "cowork-mcp"
    assert not shim.exists()
    async with _client() as client:
        response = await check(client, session_id=session)
        assert response.status_code == 200, response.text
        answer = response.json()
        (launch,) = launches_of(store)
        assert answer == {
            "session_id": session, "launch_seq": launch.seq, "name": _base_name(store), "flow_agent": "start_work",
            "work_item_id": store.work_item_id, "harness": "claude_code", "launch_mode": "own_login",
            "model": "claude-opus-5-5", "effort": "xhigh", "ultracode": True, "mode": "manual",
            "permission_mode": None, "ask_first": False, "plan_approved": False, "start_line": START_LINE, "memory_md": answer["memory_md"],
            "memory_without_plugin": start_work_frame(store, skill_available=False) + answer["memory_md"].removeprefix(start_work_frame(store)),
            "auto_memory_directory": None,
            "extra_folders": [],
            "library_folders": [],
            "claude_trust": {"trusted_resources": [], "declined_resources": [], "trusted_folders": [], "declined_folders": []},
            "read_folders": [images_folder(store)],
            "plugin_skills": answer["plugin_skills"],
            "sideload_locked": False,
            "hooks_locked": False,
        }
        # The go made the project's images/ for the agent to read.
        assert Path(images_folder(store)).is_dir()
        assert [skill["name"] for skill in answer["plugin_skills"]] == ["start-work", "findings-format"]
        for skill in answer["plugin_skills"]:
            assert_inline_builtin(skill)
        memory = answer["memory_md"]
        # The agent's frame opens memory.md, before every memory slot.
        assert memory.startswith(start_work_frame(store) + "\n\n")
        order = [
            "You are the Plan agent on work item", "Sam, staff engineer", "Always run the tests before a commit.", "# Project Memory",
            "Never touch the vendored folder.", "The sync job retries three times.",
        ]
        assert [memory.index(line) for line in order] == sorted(memory.index(line) for line in order)

        # Desktop main registers the tokens against the launch the yes recorded.
        tokens = await client.put(
            f"/api/v1/factory/sessions/{session}/tokens", headers={**BEARER, "X-Cowork-Launch-Seq": str(launch.seq)},
            json={"hooks": "1" * 64, "mcp": "2" * 64, "telemetry": "3" * 64},
        )
        assert tokens.status_code == 204

    row = stored_ask(store)
    assert row.go_used_at is not None and row.launch_session_id == session
    assert (launch.source, launch.harness, launch.session_id, launch.work_item_id, launch.project_id) == (
        "launcher", "claude_code", session, store.work_item_id, store.project_id,
    )
    assert launch.data == {
        "name": _base_name(store), "flow_agent": "start_work", "launch_mode": "own_login", "model": "claude-opus-5-5",
        "effort": "xhigh", "ultracode": True, "mode": "manual", "telemetry": "cowork",
        "launch": {
            "prefill": {
                "harness": "claude_code", "model": None, "launch_mode": "own_login", "ultracode": False,
                "mode": "manual", "effort": None,
            },
            "prefill_source": "harness_default", "recommended": None, "recommended_ultracode": None,
            "launched": {
                "harness": "claude_code", "model": "claude-opus-5-5", "launch_mode": "own_login", "ultracode": True,
                "mode": "manual", "effort": "xhigh",
            },
            "took": "own_pick",
        },
        "started_by": "user", "harness_version": HARNESS_VERSION, "attempt": 1, "redo_of": None, "continues": None,
    }
    item = get_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id)
    assert (item.state, item.flow_step, item.session_ids) == ("in_progress", "start_work", [session])
    assert [(prompt.text, prompt.session_id) for prompt in item.prompts] == [(START_LINE, session)]
    assert factory_home.rows(sql="SELECT launch_id FROM factory_work_item_prompts") == [(ASK,)]
    kinds = [row.kind for row in events_after(db_uri=store.db_uri, after=0)]
    assert kinds == ["work_item.created", "ask.opened", "ask.answered", "work_item.changed", "session.launching"]
    assert shim.exists()


async def test_the_launch_records_the_users_own_telemetry_exporter(store):
    recorded_go(store)
    async with _client() as client:
        assert (await check(client, session_id=_session(), telemetry="user_exporter")).status_code == 200
    (launch,) = launches_of(store)
    assert launch.data["telemetry"] == "user_exporter"


@pytest.mark.parametrize("first_run_setup", [None, False, True])
async def test_the_launch_records_claude_codes_unfinished_first_run_setup_as_desktop_main_found_it(store, first_run_setup):
    recorded_go(store)
    body = {"ask_id": ASK, "session_id": _session(), "telemetry": "cowork", "harness_version": HARNESS_VERSION,
            **({"first_run_setup": first_run_setup} if first_run_setup is not None else {})}
    async with _client() as client:
        response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=body)
        assert response.status_code == 200, response.text
    (launch,) = launches_of(store)
    # The launch stores the key only when the setup is unfinished, so every other launch keeps its keys.
    assert launch.data.get("first_run_setup") is (True if first_run_setup else None)


@pytest.mark.parametrize(("clicked", "exported", "took"), [("low", "high", "prefill"), ("high", "low", "own_pick")])
async def test_docs_go_attributes_the_click_and_records_the_effective_shell_effort(store, monkeypatch, clicked, exported, took):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    seed_kind_of_work(db_uri=store.db_uri, owner=OWNER)
    session_id = _session()
    start_headers = {**WINDOW, FACTORY_SIGNED_IN_HEADER: "1"}
    async with _client() as client:
        result = await client.get(FACTORY_START_PREFILL_PATH, headers=start_headers,
                                  params={"work_kind": "docs", "project_id": store.project_id})
        assert result.status_code == 200, result.text
        opening = result.json()
        assert (opening["prefill_source"], opening["prefill"]["effort"]) == ("kind_of_work_table", "low")
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=start_headers, json={
            "request_id": str(uuid4()), "project_id": store.project_id, "text": "Update the guide", "work_kind": "docs",
            "memory_level": None, "opening": opening,
            "pick": {"model": opening["prefill"]["model"], "effort": clicked, "ultracode": False},
        })
        assert posted.status_code == 201, posted.text
        go = await check(client, session_id=session_id, ask_id=posted.json()["proposal_ask_id"], shell_effort_override=exported)
        assert go.status_code == 200, go.text
        assert go.json()["effort"] == clicked
    answered = next(row for row in events_after(db_uri=store.db_uri, after=0) if row.kind == "ask.answered")
    assert answered.data["pick"]["effort"] == clicked
    record = read_session_record(db_uri=store.db_uri, session_id=session_id)
    assert (record.launch.prefill_source, record.launch.prefill.effort, record.launch.took) == ("kind_of_work_table", "low", took)
    assert record.launch.launched.effort == exported
    (session,) = read_factory_state(db_uri=store.db_uri).sessions
    assert session.pick.effort == exported


async def test_unknown_shell_effort_is_refused_before_the_go_is_used(store):
    recorded_go(store)
    async with _client() as client:
        response = await check(client, session_id=_session(), shell_effort_override="unexpected")
    assert response.status_code == 422
    assert_nothing_used(store)


@pytest.mark.parametrize("telemetry", [None, "otlp"])
async def test_a_check_without_a_telemetry_choice_is_refused_and_marks_nothing_used(store, telemetry):
    recorded_go(store)
    body = {"ask_id": ASK, "session_id": _session(), "harness_version": HARNESS_VERSION}
    if telemetry is not None:
        body["telemetry"] = telemetry
    async with _client() as client:
        response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=body)
    assert response.status_code == 422
    assert_nothing_used(store)


async def test_the_start_box_go_opens_a_session_record_started_by_the_user(store):
    recorded_go(store)
    session = _session()
    async with _client() as client:
        assert (await check(client, session_id=session)).status_code == 200
    record = read_session_record(db_uri=store.db_uri, session_id=session)
    assert (record.started_by, record.flow_agent, record.work_item_id, record.agent, record.harness_version) == (
        "user", "start_work", store.work_item_id, "claude_code", HARNESS_VERSION,
    )
    assert (record.launch.took, record.launch.launched.model, record.launch.launched.effort) == (
        "own_pick", "claude-opus-5-5", "xhigh",
    )


async def test_a_later_agents_go_records_the_flow_step_as_its_starter(store):
    # A work item with no kind runs Start work alone, so Build's go needs a kind whose flow holds Build.
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactoryWorkItemRow, store.work_item_id).work_kind = "feature"
    build = GoPick(flow_agent="build", harness="claude_code", launch_mode="own_login", mode="manual")
    recorded_go(store, pick=build)
    session = _session()
    async with _client() as client:
        assert (await check(client, session_id=session)).status_code == 200
    (launch,) = launches_of(store)
    assert (launch.data["started_by"], launch.data["launch"]["took"]) == ("flow_step", "prefill")
    record = read_session_record(db_uri=store.db_uri, session_id=session)
    assert (record.started_by, record.flow_agent) == ("flow_step", "build")


async def test_a_version_desktop_main_couldnt_read_still_launches(store):
    recorded_go(store)
    session = _session()
    async with _client() as client:
        assert (await check(client, session_id=session, harness_version=None)).status_code == 200
    (launch,) = launches_of(store)
    assert launch.data["harness_version"] is None
    assert read_session_record(db_uri=store.db_uri, session_id=session).harness_version is None


@pytest.mark.parametrize("harness_version", ["missing", "", "9" * 65])
async def test_a_check_without_a_readable_version_field_is_refused_and_marks_nothing_used(store, harness_version):
    recorded_go(store)
    body = {"ask_id": ASK, "session_id": _session(), "telemetry": "cowork"}
    if harness_version != "missing":
        body["harness_version"] = harness_version
    async with _client() as client:
        response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=body)
    assert response.status_code == 422
    assert_nothing_used(store)


def start_work_frame(store: Store, *, skill_available: bool = True) -> str:
    item = get_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id)
    return factory_frame(item=item, flow_agent="start_work", harness="claude_code", skill_available=skill_available)


@pytest.mark.parametrize(("managed", "edited_head"), [(None, False), (False, False), (None, True)])
async def test_claude_rewrites_only_the_factory_head_and_keeps_the_approved_suffix(store, monkeypatch, managed, edited_head):
    monkeypatch.setattr(launches, "skill_switches", lambda **_: LaunchSwitches(
        sideload_locked=False, factory_plugin_enabled=managed, hooks_locked=False,
    ))
    item = get_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id)
    proposal = first_proposal(
        item=item, pick=FactoryStartPick(model=None, effort=None, ultracode=False), images=(),
    )
    head = proposal.start_line_heads["claude_code"]
    clause = skills_instruction(item.work_kind, "start_work", harness="claude_code")
    assert clause in head
    suffix = f'\n\nUser note: Quote "{clause}", as start-work says.\n'
    approved = ("My own opening. " if edited_head else "") + head + suffix
    get_ask_broker(db_uri=store.db_uri).open(
        ask=Ask(ask_id=ASK, kind="next_agent", summary="Start work", answerable_in=["inbox"],
                work_item_id=item.id, proposal=proposal),
        user_id=OWNER, project_id=store.project_id, source="sidecar",
    )
    record_go(db_uri=store.db_uri, ask_id=ASK, pick=PICK, start_line=approved, go_by="click")
    async with _client() as client:
        response = await check(client, session_id=_session())
    assert response.status_code == 200, response.text
    answer = response.json()
    without_plugin = answer.get("start_line_without_plugin", answer["start_line"])
    if edited_head:
        assert without_plugin == approved
    else:
        assert without_plugin.endswith(suffix)
        assert clause not in without_plugin.removesuffix(suffix)
        assert ", as start-work says." not in without_plugin.removesuffix(suffix)
    if managed is False:
        assert answer["start_line"] == without_plugin
        assert "start_line_without_plugin" not in answer and "memory_without_plugin" not in answer
        assert "Your job skill is" not in answer["memory_md"]
    else:
        assert answer["start_line"] == approved
        assert "Your job skill is" not in answer["memory_without_plugin"]


async def test_memory_md_holds_the_frame_alone_without_memory_files(store, shared_context_off):
    recorded_go(store)
    async with _client() as client:
        response = await check(client, session_id=_session())
    assert response.status_code == 200
    assert response.json()["memory_md"] == start_work_frame(store)
    assert "cowork-factory:start-work" in start_work_frame(store)


async def test_memory_md_names_the_work_items_repositories_and_their_fact_counts(store,
                                                                                add_work_item_project_resources,
                                                                                shared_context_off):
    plant_repository_facts(store, add_resources=add_work_item_project_resources)
    recorded_go(store)
    async with _client() as client:
        response = await check(client, session_id=_session())
    assert response.status_code == 200, response.text
    assert response.json()["memory_md"] == f"{start_work_frame(store)}\n\n{REPOSITORY_FACTS_LINE}"


async def test_memory_md_holds_the_frame_alone_with_memory_off(store, stored_memory_enabled, shared_context_off):
    plant_memory(store)
    stored_memory_enabled("false")
    recorded_go(store)
    async with _client() as client:
        response = await check(client, session_id=_session())
    assert response.status_code == 200
    assert response.json()["memory_md"] == start_work_frame(store)


@pytest.mark.parametrize("case", ["no_ask", "no_go", "not_next_agent", "not_now"])
async def test_no_recorded_go_answers_404_and_writes_nothing(store, case):
    if case == "no_go":
        open_next_agent(store)
    elif case == "not_next_agent":
        get_ask_broker(db_uri=store.db_uri).open(
            ask=Ask(ask_id=ASK, kind="permission", summary="Run it?", answerable_in=["tab"],
                    grant=Grant(type="command", command="make test")),
            user_id=OWNER, project_id=store.project_id, source="sidecar",
        )
    elif case == "not_now":
        open_next_agent(store)
        with write_transaction(db_uri=store.db_uri) as db:
            settle_in_transaction(session=db, row=db.get(AskRow, ASK), decision="not_now", source="window",
                                  answered_in="inbox")
    async with _client() as client:
        response = await check(client, session_id=_session())
    assert (response.status_code, response.json()) == (404, {"detail": "go_not_found"})
    assert_nothing_used(store)


@pytest.mark.parametrize(("pick", "go_by", "detail"), [
    (PICK, "auto", "go_auto_own_login"),
    (PICK.model_copy(update={"launch_mode": None}), "auto", "go_auto_own_login"),
    (PICK.model_copy(update={"harness": "codex_tab", "launch_mode": None, "ultracode": False}), "click", "go_unsupported"),
], ids=["auto_own_login", "auto_no_launch_mode", "codex_tab"])
async def test_a_go_this_launch_must_not_start_answers_409_and_writes_nothing(store, pick, go_by, detail):
    store_go_directly(store, pick=pick, go_by=go_by)
    async with _client() as client:
        response = await check(client, session_id=_session())
    assert (response.status_code, response.json()) == (409, {"detail": detail})
    assert_nothing_used(store)


#: Who recorded the go, the mode the work item is in at the go check, and whether the go launches. A click's go
#: launches in either mode. Auto's go stands only while the work item is in Auto.
HOSTED_GOS = [("click", "manual", True), ("click", "auto", True), ("auto", "auto", True), ("auto", "manual", False)]


@pytest.mark.parametrize(("go_by", "item_mode", "launches"), HOSTED_GOS)
async def test_hosted_go_launches_on_the_recorded_billing_path(store, go_by, item_mode, launches):
    open_next_agent(store)
    pick = PICK.model_copy(update={"launch_mode": "mindshub"})
    record_go(db_uri=store.db_uri, ask_id=ASK, pick=pick, start_line=START_LINE, go_by=go_by)
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactoryWorkItemRow, store.work_item_id).mode = item_mode
    session_id = _session()
    async with _client() as client:
        response = await check(client, session_id=session_id)
        if not launches:
            # The work item left Auto after Auto's go, so the card opens again for the user's own Start.
            assert (response.status_code, response.json()) == (409, {"detail": "go_changed"})
            assert_nothing_used(store)
            assert (stored_ask(store).state, stored_ask(store).go_by) == ("open", None)
            # No agent asked this start, so Auto's line stands in the section of the agent that did not start.
            with read_transaction(db_uri=store.db_uri) as db:
                page = db.get(LibraryPageRow, item_findings_id(session=db, work_item_id=store.work_item_id))
                findings = page_version_markdown_in_transaction(
                    session=db, page_id=page.page_id, version=page.head_version,
                )
            assert "Plan did not start, because the work item went back to Manual." in section_text(findings, title="Plan")
            return
        assert response.status_code == 200, response.text
        assert (response.json()["launch_mode"], response.json()["project_id"]) == ("mindshub", store.project_id)
        used = await check(client, session_id=_session())
        assert (used.status_code, used.json()) == (409, {"detail": "go_used"})
    assert stored_ask(store).launch_session_id == session_id
    assert [row.data["launch_mode"] for row in launches_of(store)] == ["mindshub"]


@pytest.mark.parametrize(("flow_agent", "on_work_item", "allowed"), [
    ("start_work", True, True), ("coordinator", False, True), ("start_work", False, False), ("coordinator", True, False),
], ids=["start_work_on_item", "coordinator_on_none", "start_work_on_none", "coordinator_on_item"])
async def test_only_the_coordinators_go_launches_on_no_work_item(store, flow_agent, on_work_item, allowed):
    """A Start work go with no work item would launch as the coordinator, and a coordinator's go on a work item
    would join it. The go check refuses both, and their twins launch."""
    store_go_directly(store, pick=PICK.model_copy(update={"flow_agent": flow_agent}), go_by="click",
                      on_work_item=on_work_item)
    async with _client() as client:
        response = await check(client, session_id=_session())
    if allowed:
        assert response.status_code == 200, response.text
        assert (response.json()["flow_agent"], response.json()["work_item_id"]) == (
            flow_agent, store.work_item_id if on_work_item else None,
        )
        # The coordinator has no stops, so its memory.md carries no frame.
        assert ("You are " in response.json()["memory_md"]) == (flow_agent != "coordinator")
    else:
        assert (response.status_code, response.json()) == (409, {"detail": "go_unsupported"})
        assert_nothing_used(store)


async def test_a_used_go_and_a_session_that_launched_before_are_refused(store):
    recorded_go(store)
    other = _session()
    append_event(db_uri=store.db_uri, event=SessionLaunching(
        user_id=OWNER, project_id=store.project_id, session_id=other, harness="claude_code", source="launcher",
        data=SessionLaunchingData(name="build-9", flow_agent="build", launch_mode="own_login", mode="manual"),
    ))
    async with _client() as client:
        reused = await check(client, session_id=other)
        assert (reused.status_code, reused.json()) == (409, {"detail": "session_launched"})
        assert stored_ask(store).go_used_at is None
        first = _session()
        assert (await check(client, session_id=first)).status_code == 200
        used = await check(client, session_id=_session())
        assert (used.status_code, used.json()) == (409, {"detail": "go_used"})
    assert stored_ask(store).launch_session_id == first
    assert [row.session_id for row in launches_of(store)] == [other, first]


async def test_every_request_without_the_app_secret_is_refused_and_marks_nothing_used(store, monkeypatch):
    recorded_go(store)
    previous_launch = {**BEARER, app_secret.HEADER: "e" * 64}
    async with _client() as client:
        for headers in (BEARER, {**BEARER, app_secret.HEADER: "f" * 64}, previous_launch, WINDOW):
            response = await check(client, session_id=_session(), headers=headers)
            assert response.status_code == 403
            assert response.json() == {"detail": "app_secret_required"}
            assert response.headers["X-Cowork-Reason"] == "app_secret_required"
        # The secret check comes before the body is read.
        bad_body = await client.post(GO_CHECK_PATH, headers=WINDOW, content=b"{not json")
        assert bad_body.status_code == 403
        # The bearer still applies: the secret alone is not enough.
        no_bearer = await check(client, session_id=_session(), headers={app_secret.HEADER: HANDOFF.app_secret})
        assert no_bearer.status_code == 401
        # A sidecar that holds no launch hand-off refuses even the desktop's own headers.
        monkeypatch.setattr(app_secret, "_handoff", None)
        assert (await check(client, session_id=_session())).status_code == 403
    assert_nothing_used(store)
    assert stored_ask(store).go_recorded_at is not None


async def test_a_server_without_authentication_still_requires_the_bearer(store, monkeypatch):
    recorded_go(store)
    monkeypatch.setenv("COWORK_REQUIRE_AUTH", "false")
    monkeypatch.setattr(app_secret, "_handoff", None)
    get_app_settings.cache_clear()
    async with _client() as client:
        monkeypatch.setattr(app_secret, "_handoff", HANDOFF)
        for path, method in (
            (GO_CHECK_PATH, "POST"),
            (LAUNCH_FAILED_PATH.format(session_id=_session()), "POST"),
            (HOSTED_TAB_PATH.format(session_id=_session()), "PUT"),
            (HOSTED_TAB_EXIT_PATH.format(session_id=_session()), "POST"),
            (HOSTED_TABS_RESTORABLE_PATH, "GET"),
            (HOSTED_TAB_RELAUNCH_PATH.format(session_id=_session()), "POST"),
            (SIDELOAD_PATH, "GET"),
        ):
            response = await client.request(method, path, headers=DESKTOP, json={})
            assert response.status_code == 401, path
    assert_nothing_used(store)


async def test_a_422_never_repeats_the_request(store):
    async with _client() as client:
        secret_line = "sk-ant-api03-" + "x" * 40
        response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={"ask_id": secret_line, "session_id": "x"})
        assert response.status_code == 422
        assert secret_line not in response.text and response.json() == {"detail": "invalid launch request"}
        bad_path = await client.post(LAUNCH_FAILED_PATH.format(session_id=secret_line), headers=DESKTOP,
                                     json={"reason": "spawn_failed"})
        assert bad_path.status_code == 422 and secret_line not in bad_path.text


async def test_two_racing_go_checks_give_one_yes(store):
    recorded_go(store)
    sessions = [_session(), _session()]
    async with _client() as client:
        responses = await asyncio.gather(*(check(client, session_id=session) for session in sessions))
    assert sorted(response.status_code for response in responses) == [200, 409]
    (refused,) = [response for response in responses if response.status_code == 409]
    assert refused.json() == {"detail": "go_used"}
    (winner,) = [response.json()["session_id"] for response in responses if response.status_code == 200]
    assert [row.session_id for row in launches_of(store)] == [winner]
    assert stored_ask(store).launch_session_id == winner
    item = get_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id)
    assert item.session_ids == [winner] and len(item.prompts) == 1


@pytest.mark.parametrize("reason", [
    "go_check_unanswered", "spawn_failed", "config_unreadable", "port_name_reserved", "sideload_unconfirmed",
])
async def test_a_failed_launch_reopens_the_go_and_a_retry_answers_yes(store, reason):
    recorded_go(store)
    first, second = _session(), _session()
    async with _client() as client:
        assert (await check(client, session_id=first)).status_code == 200
        snapshot = launches.hosted_skill_runtime().snapshots / first
        assert (snapshot / "bundle.json").is_file()
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=first), headers=DESKTOP, json={"reason": reason})
        assert failed.status_code == 204
        # The cancelled launch never relaunches, so the skill snapshot its go resolved goes with it.
        assert not snapshot.exists()
        row = stored_ask(store)
        assert (row.go_used_at, row.launch_session_id, row.go_recorded_at, row.state) == (None, None, None, "open")
        snapshot = read_factory_state(db_uri=store.db_uri)
        (agent,) = snapshot.sessions
        assert (agent.session_id, agent.state, agent.line_args.exit_code) == (first, "failed", None)
        (card,) = snapshot.open_asks
        assert (card.ask_id, card.launch_failure_reason) == (ASK, reason)
        assert card.proposal.model == PICK.model
        ended = [event for event in events_after(db_uri=store.db_uri, after=0) if event.kind == "session.ended"]
        assert [(event.session_id, event.source, event.data) for event in ended] == [
            (first, "launcher", {"reason": reason, "session_state_transition": "failed"}),
        ]
        seen = len(events_after(db_uri=store.db_uri, after=0))
        again = await client.post(LAUNCH_FAILED_PATH.format(session_id=first), headers=DESKTOP, json={"reason": reason})
        assert again.status_code == 204
        unknown = await client.post(LAUNCH_FAILED_PATH.format(session_id=_session()), headers=DESKTOP,
                                    json={"reason": reason})
        assert unknown.status_code == 404
        assert len(events_after(db_uri=store.db_uri, after=0)) == seen

        assert (await check(client, session_id=second)).status_code == 404
        corrected = PICK.model_copy(update={"model": "sonnet"})
        record_go(db_uri=store.db_uri, ask_id=ASK, pick=corrected, start_line=START_LINE + " again", go_by="click")
        retry = await check(client, session_id=second)
        assert retry.json()["model"] == "sonnet"
        assert retry.status_code == 200, retry.text
        # The first launch ended, so its name is free again.
        assert retry.json()["name"] == _base_name(store)
    assert stored_ask(store).launch_session_id == second
    item = get_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id)
    assert item.state == "in_progress" and item.session_ids == [first, second]
    assert [(prompt.text, prompt.session_id) for prompt in item.prompts] == [(START_LINE, first), (START_LINE + " again", second)]


async def test_an_extra_folder_failure_keeps_its_folder_on_the_reopened_ask_until_the_next_go(store):
    """Desktop main's own check of the Project's extra folders, just before the spawn, names the folder it found
    missing. The reopened ask keeps it beside the reason, so its card can name the folder, and the next go clears both.
    Only that reason carries a folder."""
    folder = "/Users/someone/work/fixtures"
    recorded_go(store)
    first, second = _session(), _session()
    async with _client() as client:
        assert (await check(client, session_id=first)).status_code == 200
        mismatched = await client.post(LAUNCH_FAILED_PATH.format(session_id=first), headers=DESKTOP,
                                       json={"reason": "spawn_failed", "folder": folder})
        assert mismatched.status_code == 422
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=first), headers=DESKTOP,
                                   json={"reason": "extra_folder_unavailable", "folder": folder})
        assert failed.status_code == 204
        (card,) = read_factory_state(db_uri=store.db_uri).open_asks
        assert (card.launch_failure_reason, card.launch_failure_folder) == ("extra_folder_unavailable", folder)
        reopened, = [event for event in events_after(db_uri=store.db_uri, after=0)
                     if event.kind == "ask.opened" and event.data.get("launch_failure_reason")]
        assert reopened.data["launch_failure_folder"] == folder
        record_go(db_uri=store.db_uri, ask_id=ASK, pick=PICK, start_line=START_LINE, go_by="click")
        assert (stored_ask(store).launch_failure_reason, stored_ask(store).launch_failure_folder) == (None, None)
        assert (await check(client, session_id=second)).status_code == 200
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=second), headers=DESKTOP,
                                   json={"reason": "spawn_failed"})
        assert failed.status_code == 204
    assert (stored_ask(store).launch_failure_reason, stored_ask(store).launch_failure_folder) == ("spawn_failed", None)


@pytest.mark.parametrize("reason", ["go_check_unanswered", "spawn_failed"])
async def test_a_failed_launch_keeps_the_go_answered_once_its_item_closed(store, reason):
    """The work item closed while its agent was starting, so no go on it can start again: the failure ends the launch
    and binds its cancellation, and the go's ask stays answered rather than reopening a Start the item can't take."""
    recorded_go(store)
    session = _session()
    async with _client() as client:
        assert (await check(client, session_id=session)).status_code == 200
        with write_transaction(db_uri=store.db_uri) as db:
            db.get(FactoryWorkItemRow, store.work_item_id).state = "dropped"
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=session), headers=DESKTOP, json={"reason": reason})
        assert failed.status_code == 204
    row = stored_ask(store)
    assert (row.state, row.launch_session_id) == ("answered", session)
    snapshot = read_factory_state(db_uri=store.db_uri)
    assert [ask.ask_id for ask in snapshot.open_asks] == []
    (agent,) = snapshot.sessions
    assert (agent.session_id, agent.state) == (session, "failed")
    with read_transaction(db_uri=store.db_uri) as db:
        assert db.get(FactoryLaunchCancellation, session).ask_id == ASK


@pytest.mark.parametrize("state", ["draft", "done", "dropped", "combined"])
async def test_a_lost_checks_fence_reopens_the_go_only_while_its_item_is_open(store, state):
    """A fence for a go check that never answered binds its cancellation whatever the item's state. The go's ask
    reopens for a new click on an open item and stays answered on a closed one."""
    recorded_go(store)
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactoryWorkItemRow, store.work_item_id).state = state
    attempt = _session()
    async with _client() as client:
        fence = await client.post(LAUNCH_FAILED_PATH.format(session_id=attempt), headers=DESKTOP,
                                  json={"reason": "go_check_unanswered", "ask_id": ASK})
    assert fence.status_code == 204
    assert stored_ask(store).state == ("open" if state == "draft" else "answered")
    with read_transaction(db_uri=store.db_uri) as db:
        assert db.get(FactoryLaunchCancellation, attempt).ask_id == ASK


async def test_a_launch_failure_after_a_hook_ended_the_session_is_404(store):
    from cowork.factory.events import ReasonData, SessionEnded

    recorded_go(store)
    session = _session()
    async with _client() as client:
        assert (await check(client, session_id=session)).status_code == 200
        append_event(db_uri=store.db_uri, event=SessionEnded(
            user_id=OWNER, project_id=store.project_id, session_id=session, harness="claude_code", source="hook",
            data=ReasonData(reason="exit"),
        ))
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=session), headers=DESKTOP,
                                   json={"reason": "spawn_failed"})
    assert failed.status_code == 404
    assert stored_ask(store).launch_session_id == session


async def test_the_name_is_unique_among_the_projects_open_launches(store):
    base = _base_name(store)
    for held in (base, f"{base}-b"):
        append_event(db_uri=store.db_uri, event=SessionLaunching(
            user_id=OWNER, project_id=store.project_id, session_id=_session(), harness="claude_code",
            source="launcher", data=SessionLaunchingData(name=held, flow_agent="start_work", mode="manual"),
        ))
    recorded_go(store)
    async with _client() as client:
        response = await check(client, session_id=_session())
    assert response.json()["name"] == f"{base}-c"


def test_a_failure_inside_the_write_leaves_the_go_unused_and_the_work_item_unjoined(store, monkeypatch):
    recorded_go(store)

    def refuse(**kwargs):
        raise RuntimeError("the stream is full")

    monkeypatch.setattr(launches, "append_in_transaction", refuse)
    with pytest.raises(RuntimeError):
        launches.use_go(db_uri=store.db_uri, request=GoCheckRequest(
            ask_id=ASK, session_id=_session(), telemetry="cowork", harness_version=HARNESS_VERSION,
        ))
    assert_nothing_used(store)
    assert get_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id).state == "draft"


async def test_a_go_check_past_its_budget_answers_503_and_leaves_the_go_unused(store, monkeypatch):
    recorded_go(store)
    monkeypatch.setattr(launches, "GO_CHECK_BUDGET_SECONDS", -1.0)
    session = _session()
    async with _client() as client:
        response = await check(client, session_id=session)
    assert (response.status_code, response.json()) == (503, {"detail": "go_check_late"})
    assert_nothing_used(store)
    assert get_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id).state == "draft"
    # The yes rolled back, and so did the skill snapshot it resolved.
    assert not (launches.hosted_skill_runtime().snapshots / session).exists()


def test_a_go_and_a_relaunch_in_these_tests_run_on_a_budget_a_loaded_runner_cannot_overrun(request):
    """A go and a relaunch time their reads, the writer lock's wait and their write against the wall clock, and a CI
    runner with four workers and coverage on can stall one past the contract's budget. So every test here gives them
    a budget well above the contract's and still under pytest's timeout, and only a test of the late answer sets a
    shorter one."""
    assert launches.GO_CHECK_BUDGET_SECONDS == relaunch.GO_CHECK_BUDGET_SECONDS == GO_CHECK_TEST_BUDGET_SECONDS
    assert GO_CHECK_BUDGET_SECONDS < GO_CHECK_TEST_BUDGET_SECONDS < float(request.config.getini("timeout"))


def _your_start_work(*, metadata: str = "") -> Path:
    """The user's own Start work skill in Cowork's Skills library, which replaces the built-in."""
    folder = SkillService(LOCAL_SCOPE).root / "start-work"
    (folder / "references").mkdir(parents=True)
    (folder / "SKILL.md").write_text(
        "---\nname: start-work\ndescription: My Start work.\ndisable-model-invocation: true\nmetadata:\n"
        f'  cowork.builtin: "start-work"\n{metadata}---\nMy way to start.\n', encoding="utf-8",
    )
    (folder / "references" / "checklist.md").write_text("Check twice.\n", encoding="utf-8")
    return folder


async def test_changed_skill_warnings_keep_the_same_approval_until_the_user_reviews_them(store):
    service = SkillService(LOCAL_SCOPE)
    _your_start_work()
    recorded_go(store)
    session_id = _session()
    body = {"ask_id": ASK, "expected_opened_seq": stored_ask(store).opened_seq, "session_id": session_id,
            "telemetry": "cowork", "harness_version": HARNESS_VERSION}

    def preview():
        with read_transaction(db_uri=store.db_uri) as db:
            return launches.checked_skill_graph(work_kind=None, flow_agent="start_work", harness="claude_code",
                                                layers=launches.dependency_layers(session=db, project_id=store.project_id)).preview

    assert preview().warning_revision is None
    for name, child in (("one", "two"), ("two", "three"), ("three", "four"), ("four", "five"), ("five", "")):
        service.create_skill(name, name, factory_fields=FactorySkillFields(factory_requires=child))
    service.update_skill("start-work", factory_fields=FactorySkillFields(factory_requires="one"))
    async with _client() as client:
        refused = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=body)
        assert (refused.status_code, refused.json()) == (409, {"detail": "skill_warnings_changed"})
        assert_nothing_used(store)
        assert not (launches.hosted_skill_runtime().snapshots / session_id).exists()

        reviewed = preview()
        assert [warning.code for warning in reviewed.warnings] == ["skill_depth"]
        assert reviewed.warning_revision
        service.create_skill("optional", "Notes.", enabled=False)
        service.update_skill("start-work", factory_fields=FactorySkillFields(factory_requires="optional, one"))
        assert preview().warning_revision == reviewed.warning_revision
        started = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={**body, "skill_warning_revision": reviewed.warning_revision})
        assert started.status_code == 200, started.text
        assert stored_ask(store).launch_session_id == session_id


async def test_a_yes_bundles_your_skill_in_place_of_the_built_in(store):
    _your_start_work()
    recorded_go(store)
    session = _session()
    async with _client() as client:
        response = await check(client, session_id=session)
    assert response.status_code == 200, response.text
    start_work, findings = response.json()["plugin_skills"]
    assert start_work == {
        "name": "start-work",
        # Without Claude Code's switch, and with the built-in's requirement the skill leaves out.
        "markdown": "---\nname: start-work\ndescription: My Start work.\nmetadata:\n  cowork.builtin: start-work\n"
                    '  cowork.requires: "cowork-factory:findings-format"\n---\nMy way to start.\n',
        # The bundle's own file first, which the plugin's file cap never drops.
        "files": [
            {"path": "replaced/built-in.md",
             "text": (BUILTIN_SKILLS_DIR / "start-work" / "SKILL.md").read_text(encoding="utf-8"), "executable": False},
            {"path": "references/checklist.md", "text": "Check twice.\n", "executable": False},
        ],
    }
    assert findings["files"] == []
    bundle = read_bundle(snapshot=launches.hosted_skill_runtime().snapshots / session)
    assert [(skill.name, skill.layer, skill.replaced) for skill in bundle.skills] == [
        ("start-work", "yours", ["built_in"]), ("findings-format", "built_in", []),
    ]


@pytest.mark.parametrize(("projects", "org", "yours"), [
    ("alpha", False, True), ("beta", False, False), (None, True, False),
])
async def test_your_skill_joins_only_in_desktop_mode_where_its_projects_reach(store, monkeypatch, projects, org, yours):
    """The work item's Project is named alpha. Org mode holds no single user's Skills library."""
    _your_start_work(metadata=f'  projects: "{projects}"\n' if projects else "")
    monkeypatch.setattr(launches, "tenant_scope_required", lambda: org)
    recorded_go(store)
    async with _client() as client:
        response = await check(client, session_id=_session())
    assert response.status_code == 200, response.text
    markdown = response.json()["plugin_skills"][0]["markdown"]
    assert ("My way to start." in markdown) is yours


def test_a_project_this_store_lacks_limits_the_layers_to_skills_for_every_project(store):
    with read_transaction(db_uri=store.db_uri) as db:
        assert launches.factory_skill_layers(session=db, project_id=str(uuid4())).project_name is None
        assert launches.factory_skill_layers(session=db, project_id=store.project_id).project_name == "alpha"


@pytest.mark.parametrize(("work_kind", "flow_agent"), [("small_fix", "build"), ("pr_review", "pr_review")])
def test_the_launch_resolves_an_agents_shipped_bundle_under_any_runtime(tmp_path, work_kind, flow_agent):
    runtime = SkillRuntimeResolver(SkillLibraryService(tmp_path, CodeProjectStore(tmp_path)))
    skills = launches.resolve_plugin_skills(
        runtime=runtime, session_id="session", work_kind=work_kind, flow_agent=flow_agent, layers=SkillLayers(),
    )
    names = starter_skill_names(work_kind, flow_agent)
    assert skills == [
        PluginSkill(name=name, markdown=(BUILTIN_SKILLS_DIR / name / "SKILL.md").read_bytes().decode("utf-8"))
        for name in names
    ]
    assert [skill.name for skill in read_bundle(snapshot=runtime.snapshots / "session").skills] == list(names)


def refused_skill(*, response: httpx.Response) -> dict[str, str]:
    """The headers a 409 ``skill_unavailable`` names its skill in, as sent."""
    return {
        name: response.headers[name] for name in (ERROR_SKILL_HEADER, ERROR_SKILL_LAYER_HEADER, ERROR_SKILL_SOURCE_HEADER)
        if name in response.headers
    }


async def test_your_skill_past_the_limit_per_skill_refuses_the_go_and_leaves_it_unused(store, caplog):
    folder = _your_start_work()
    with (folder / "data.bin").open("wb") as stream:
        stream.truncate(8 * 1024 * 1024 + 1)
    recorded_go(store)
    session = _session()
    async with _client() as client:
        response = await check(client, session_id=session)
    assert (response.status_code, response.json()) == (409, {"detail": "skill_unavailable"})
    # The card names the skill and the Skills library, where the person fixes or turns it off.
    assert refused_skill(response=response) == {ERROR_SKILL_HEADER: "start-work", ERROR_SKILL_LAYER_HEADER: "yours"}
    assert_nothing_used(store)
    assert not (launches.hosted_skill_runtime().snapshots / session).exists()
    [logged] = [record for record in caplog.records if getattr(record, "event", None) == "factory_skill_unavailable"]
    assert (logged.skill, logged.layer, logged.error_class) == ("start-work", "yours", "SnapshotTooLarge")


@pytest.mark.skipif(os.name == "nt", reason="POSIX modes")
async def test_a_script_your_skill_runs_by_its_path_keeps_its_executable_bit(store):
    """Claude Code's skills run a bundled script by its path, as Codex's snapshot lets them, so the plugin's copy
    must be executable too."""
    folder = _your_start_work()
    (folder / "scripts").mkdir()
    (folder / "scripts" / "check.sh").write_text("#!/bin/sh\necho checked\n", encoding="utf-8")
    (folder / "scripts" / "check.sh").chmod(0o755)
    recorded_go(store)
    async with _client() as client:
        response = await check(client, session_id=_session())
    assert response.status_code == 200, response.text
    files = {file["path"]: file["executable"] for file in response.json()["plugin_skills"][0]["files"]}
    assert files == {"replaced/built-in.md": False, "references/checklist.md": False, "scripts/check.sh": True}


async def test_a_linked_folder_of_yours_leaves_the_go_the_built_in(store, tmp_path):
    """A chat skill kept in a dotfiles repository and linked into the store, under a name the agent loads."""
    elsewhere = tmp_path / "dotfiles" / "start-work"
    elsewhere.mkdir(parents=True)
    (elsewhere / "SKILL.md").write_text("---\nname: start-work\ndescription: Mine.\n---\nMy chat way.\n", encoding="utf-8")
    store_root = SkillService(LOCAL_SCOPE).root
    store_root.mkdir(parents=True, exist_ok=True)
    (store_root / "start-work").symlink_to(elsewhere, target_is_directory=True)
    recorded_go(store)
    async with _client() as client:
        response = await check(client, session_id=_session())
    assert response.status_code == 200, response.text
    assert_inline_builtin(response.json()["plugin_skills"][0])


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="POSIX modes, enforced for non-root")
async def test_a_folder_of_yours_the_server_cant_search_refuses_the_go_and_leaves_it_unused(store, caplog):
    folder = _your_start_work()
    folder.chmod(0)
    session = _session()
    try:
        recorded_go(store)
        async with _client() as client:
            response = await check(client, session_id=session)
    finally:
        folder.chmod(0o700)
    assert (response.status_code, response.json()) == (409, {"detail": "skill_unavailable"})
    assert_nothing_used(store)
    assert not (launches.hosted_skill_runtime().snapshots / session).exists()
    [logged] = [record for record in caplog.records if getattr(record, "event", None) == "factory_skill_unavailable"]
    assert (logged.skill, logged.layer, logged.error_class) == ("start-work", "yours", "PermissionError")


@pytest.fixture
def skill_switches(factory_home) -> None:
    """The person's own skill switches, in the app's database, where the go reads them beside its records."""
    SQLModel.metadata.create_all(db_session.get_engine(factory_home.db_uri), tables=[SkillUserSetting.__table__])


def _managed_start_work(*, managed_dir, oversized: bool = False) -> None:
    """The operator's Start work in the managed folder, which claims the built-in."""
    folder = managed_dir.skills_dir / "start-work"
    folder.mkdir()
    (folder / "SKILL.md").write_text(
        "---\nname: start-work\ndescription: The operator's Start work.\nmetadata:\n"
        '  cowork.builtin: "start-work"\n---\nThe operator\'s way to start.\n', encoding="utf-8",
    )
    if oversized:
        with (folder / "data.bin").open("wb") as stream:
            stream.truncate(8 * 1024 * 1024 + 1)


@pytest.mark.parametrize("org", [False, True])
async def test_the_operators_managed_skill_wins_the_go_in_desktop_and_org_mode(
    store, managed_dir, skill_switches, monkeypatch, org,
):
    _managed_start_work(managed_dir=managed_dir)
    _your_start_work()
    monkeypatch.setattr(launches, "tenant_scope_required", lambda: org)
    recorded_go(store)
    session = _session()
    async with _client() as client:
        response = await check(client, session_id=session)
    assert response.status_code == 200, response.text
    assert "The operator's way to start." in response.json()["plugin_skills"][0]["markdown"]
    bundle = read_bundle(snapshot=launches.hosted_skill_runtime().snapshots / session)
    assert [(skill.name, skill.layer, skill.replaced) for skill in bundle.skills] == [
        ("start-work", "managed", ["built_in"]), ("findings-format", "built_in", []),
    ]


@pytest.mark.parametrize("turned_off", [False, True])
async def test_a_managed_skill_that_cant_go_in_refuses_until_the_person_turns_it_off(
    store, managed_dir, skill_switches, caplog, turned_off,
):
    """The refusal card tells the person to turn the skill off, and the Skills library's switch on a managed skill
    is their own."""
    _managed_start_work(managed_dir=managed_dir, oversized=True)
    if turned_off:
        with write_transaction(db_uri=store.db_uri) as db:
            stage_enabled_for_me(ScopedSession(db, LOCAL_SCOPE), "start-work", False)
    recorded_go(store)
    async with _client() as client:
        response = await check(client, session_id=_session())
    if turned_off:
        assert response.status_code == 200, response.text
        assert_inline_builtin(response.json()["plugin_skills"][0])
        return
    assert (response.status_code, response.json()) == (409, {"detail": "skill_unavailable"})
    assert refused_skill(response=response) == {ERROR_SKILL_HEADER: "start-work", ERROR_SKILL_LAYER_HEADER: "managed"}
    assert_nothing_used(store)
    [logged] = [record for record in caplog.records if getattr(record, "event", None) == "factory_skill_unavailable"]
    assert (logged.skill, logged.layer, logged.error_class) == ("start-work", "managed", "SnapshotTooLarge")


async def test_a_full_disk_while_your_skill_is_copied_answers_500_and_leaves_the_go_unused(store, monkeypatch):
    """Cowork's own disk is no fault of the skill's, so the go answers the server's error, not a card that tells the
    person to fix or turn off their skill."""
    _your_start_work()

    def full(source, target, **kwargs):
        raise OSError(errno.ENOSPC, "No space left on device", str(source), None, str(target))

    monkeypatch.setattr(skill_runtime.shutil, "copy2", full)
    recorded_go(store)
    session = _session()
    transport = httpx.ASGITransport(app=create_app(), raise_app_exceptions=False)
    async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8769") as client:
        response = await check(client, session_id=session)
    assert response.status_code == 500
    assert_nothing_used(store)
    assert not (launches.hosted_skill_runtime().snapshots / session).exists()


def test_a_failed_bundle_read_leaves_no_snapshot_and_the_go_unused(store, monkeypatch):
    recorded_go(store)

    def refuse(**kwargs):
        raise OSError("the snapshot went away")

    monkeypatch.setattr(launches, "bundle_plugin_skills", refuse)
    session = _session()
    with pytest.raises(OSError):
        launches.use_go(db_uri=store.db_uri, request=GoCheckRequest(
            ask_id=ASK, session_id=session, telemetry="cowork", harness_version=HARNESS_VERSION,
        ))
    assert_nothing_used(store)
    assert not (launches.hosted_skill_runtime().snapshots / session).exists()


def _hosted_tab(store: Store, session_id: str) -> FactoryHostedTab | None:
    with read_transaction(db_uri=store.db_uri) as db:
        return db.get(FactoryHostedTab, session_id)


async def test_the_hosted_tab_row_follows_the_spawn_and_the_exit(store):
    recorded_go(store)
    session = _session()
    spawned = {
        "harness_session_id": session, "pid": 4242, "cwd": "/work/wt", "worktree": "wt-1",
        "extra_dirs": ["/work/other"], "resume_effort": "xhigh", "permission_pick": "default", "cowork_tools": "flags",
    }
    async with _client() as client:
        missing = await client.put(HOSTED_TAB_PATH.format(session_id=session), headers=DESKTOP, json=spawned)
        assert missing.status_code == 404
        assert (await check(client, session_id=session)).status_code == 200
        (launch,) = launches_of(store)
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session), headers=DESKTOP, json=spawned)
        assert put.status_code == 204
        row = _hosted_tab(store, session)
        assert (row.user_id, row.project_id, row.harness, row.name, row.flow_agent, row.work_item_id) == (
            OWNER, store.project_id, "claude_code", _base_name(store), "start_work", store.work_item_id,
        )
        assert (row.launch_mode, row.ultracode, row.opened_at, row.tab_open, row.closed_at, row.state) == (
            "own_login", True, launch.at, True, None, "starting",
        )
        assert (row.pid, row.cwd, row.worktree, row.extra_dirs, row.resume_effort, row.permission_pick) == (
            4242, "/work/wt", "wt-1", ["/work/other"], "xhigh", "default",
        )

        for visible in (False, True, False):
            visibility = await client.put(HOSTED_TAB_VISIBILITY_PATH.format(session_id=session), headers=DESKTOP,
                                          json={"tab_open": visible})
            assert visibility.status_code == 204
            assert (await client.put(HOSTED_TAB_PATH.format(session_id=session), headers=DESKTOP, json=spawned)).status_code == 204
            row = _hosted_tab(store, session)
            assert row.tab_open == visible and row.pid == 4242 and row.closed_at is None
            with read_transaction(db_uri=store.db_uri) as db:
                assert get_run_rollup(session=db, session_id=session).took_hours is None
        # Cowork quits: the row stays open for a restore.
        exit_path = HOSTED_TAB_EXIT_PATH.format(session_id=session)
        assert (await client.post(exit_path, headers=DESKTOP, json={"quitting": True})).status_code == 204
        row = _hosted_tab(store, session)
        assert (row.pid, row.closed_at) == (None, None)
        # A scoped retry cannot replace a quit. A legacy restore with a new PID still works on the first launch.
        respawned = {**spawned, "pid": 4343}
        assert (await client.put(HOSTED_TAB_PATH.format(session_id=session),
                                 headers={**DESKTOP, LAUNCH_SEQ_HEADER: str(launch.seq)}, json=respawned)).status_code == 204
        assert _hosted_tab(store, session).pid is None
        assert (await client.put(HOSTED_TAB_PATH.format(session_id=session), headers=DESKTOP,
                                 json=respawned)).status_code == 204
        assert _hosted_tab(store, session).pid == 4343
        # The process exits: the row closes.
        assert (await client.post(exit_path, headers=DESKTOP, json={"quitting": False})).status_code == 204
        row = _hosted_tab(store, session)
        assert row.pid is None and row.closed_at is not None
        unknown = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=_session()), headers=DESKTOP,
                                    json={"quitting": False})
        assert unknown.status_code == 404
        no_secret = await client.post(exit_path, headers=WINDOW, json={"quitting": False})
        assert no_secret.status_code == 403


async def test_no_hosted_tab_row_for_a_launch_that_failed(store):
    recorded_go(store)
    session = _session()
    async with _client() as client:
        assert (await check(client, session_id=session)).status_code == 200
        await client.post(LAUNCH_FAILED_PATH.format(session_id=session), headers=DESKTOP, json={"reason": "spawn_failed"})
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session), headers=DESKTOP, json={
            "harness_session_id": session, "pid": 1, "cwd": "/w", "worktree": None, "extra_dirs": [],
            "resume_effort": None, "permission_pick": None, "cowork_tools": "flags",
        })
    assert (put.status_code, put.json()) == (404, {"detail": "launch_not_found"})
    assert _hosted_tab(store, session) is None


@pytest.mark.parametrize("ended", [True, False])
async def test_a_spawn_after_end_agent_ended_its_launch_is_refused_as_ended(store, ended):
    """The user ends a Starting agent, and its setup finishes afterwards: the
    spawn's PUT answers 404 launch_ended and records no tab, so desktop main
    stops the process. A launch nobody ended still records its tab."""
    recorded_go(store)
    session = _session()
    spawned = {
        "harness_session_id": session, "pid": 4242, "cwd": "/work/wt", "worktree": None, "extra_dirs": [],
        "resume_effort": None, "permission_pick": None, "cowork_tools": "flags",
    }
    async with _client() as client:
        assert (await check(client, session_id=session)).status_code == 200
        if ended:
            assert (await client.post(SESSION_END_PATH.format(session_id=session), headers=DESKTOP)).status_code == 204
        put = await client.put(HOSTED_TAB_PATH.format(session_id=session), headers=DESKTOP, json=spawned)
    if ended:
        assert (put.status_code, put.json()) == (404, {"detail": "launch_ended"})
        assert _hosted_tab(store, session) is None
    else:
        assert put.status_code == 204
        assert _hosted_tab(store, session).pid == 4242


async def test_lost_check_cancelled_before_its_worker_starts(store):
    recorded_go(store)
    attempt = _session()
    failed = LAUNCH_FAILED_PATH.format(session_id=attempt)
    body = {"reason": "go_check_unanswered", "ask_id": ASK}
    async with _client() as client:
        assert (await client.post(failed, json=body, headers=DESKTOP)).status_code == 204
        assert (await check(client, session_id=attempt)).json()["detail"] == "go_cancelled"
        record_go(db_uri=store.db_uri, ask_id=ASK, pick=PICK, start_line=START_LINE, go_by="click")
        assert (await client.post(failed, json=body, headers=DESKTOP)).status_code == 204
        assert (await check(client, session_id=_session())).status_code == 200
    assert len(launches_of(store)) == 1


@pytest.mark.parametrize("origin", [None, "unknown"])
async def test_own_login_needs_positive_click_provenance(store, origin):
    store_go_directly(store, pick=PICK, go_by=origin)
    async with _client() as client:
        assert (await check(client, session_id=_session())).json()["detail"] == "go_invalid_origin"
    assert_nothing_used(store)


@pytest.mark.parametrize("state", ["done", "dropped", "combined"])
@pytest.mark.parametrize("payer", ["own_login", "mindshub"])
async def test_the_go_cannot_join_a_closed_item(store, state, payer):
    recorded_go(store, pick=PICK.model_copy(update={"launch_mode": payer}))
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactoryWorkItemRow, store.work_item_id).state = state
    async with _client() as client:
        assert (await check(client, session_id=_session())).json()["detail"] == "go_work_item_closed"
    assert_nothing_used(store)


@pytest.mark.parametrize(("item_mode", "go_mode"), [("manual", "auto"), ("auto", "manual")])
async def test_a_start_never_changes_the_work_items_mode(store, item_mode, go_mode):
    """Only the person's switch sets a work item's mode. A go records the mode the work item was in when the
    person gave it, so a go from before the switch carries the other mode: it launches with that mode on its own
    record, and the work item keeps its mode, with no change of mode among its events."""
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactoryWorkItemRow, store.work_item_id).mode = item_mode
    recorded_go(store, pick=PICK.model_copy(update={"mode": go_mode}))
    async with _client() as client:
        launched = await check(client, session_id=_session())
        assert (launched.status_code, launched.json()["mode"]) == (200, go_mode)
    item = get_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=store.work_item_id)
    assert (item.state, item.mode) == ("in_progress", item_mode)
    # The start's own change of the work item is its state and its agent, and never the mode.
    (change,) = [e for e in events_after(db_uri=store.db_uri, after=0) if e.kind == "work_item.changed"]
    assert change.data["state"] == {"old": "draft", "new": "in_progress"}
    assert "mode" not in change.data
    (launch,) = launches_of(store)
    assert launch.data["mode"] == go_mode


@pytest.mark.parametrize("name", ["cowork-mcp", "cowork-mail"])
async def test_repair_recovers_a_missing_or_damaged_shim(store, name):
    shim = store.home / "bin" / name
    async with _client() as client:
        assert (await client.post(REPAIR_MCP_SHIM_PATH, headers=DESKTOP)).status_code == 204
        packaged = shim.read_bytes()
        shim.unlink()
        assert (await client.post(REPAIR_MCP_SHIM_PATH, headers=DESKTOP)).status_code == 204
        assert shim.read_bytes() == packaged
        shim.write_text("damaged")
        shim.chmod(0o600)
        assert (await client.post(REPAIR_MCP_SHIM_PATH, headers=DESKTOP)).status_code == 204
        assert shim.read_bytes() == packaged
        assert shim.stat().st_mode & 0o777 == 0o700


async def test_claude_launch_requires_the_mail_helper(store):
    recorded_go(store)
    async with _client() as client:
        assert (await client.post(REPAIR_MCP_SHIM_PATH, headers=DESKTOP, params={"helper": "cowork-mcp"})).status_code == 204
        (store.home / "bin" / "cowork-mail").mkdir()
        assert (await client.post(REPAIR_MCP_SHIM_PATH, headers=DESKTOP, params={"helper": "cowork-mail"})).status_code == 503
        refused = await check(client, session_id=_session())
        assert (refused.status_code, refused.json()["detail"]) == (409, "mcp_shim_unavailable")


async def test_exit_before_spawn_registration_keeps_the_final_state(store):
    from cowork.factory.session_launches import active_launch_named

    session = _session()
    recorded_go(store)
    spawned = {"harness_session_id": session, "pid": 42, "cwd": "/repo", "worktree": None,
               "extra_dirs": [], "resume_effort": None, "permission_pick": None, "cowork_tools": "flags"}
    async with _client() as client:
        assert (await check(client, session_id=session)).status_code == 200
        for _ in range(2):
            response = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=session), headers=DESKTOP,
                                         json={"quitting": False, "exit_code": 17, "pid": 42})
            assert response.status_code == 204
        for _ in range(2):
            assert (await client.put(HOSTED_TAB_PATH.format(session_id=session), json=spawned, headers=DESKTOP)).status_code == 204
    row = _hosted_tab(store, session)
    assert row.closed_at is not None and row.pid is None and row.exit_code == 17
    assert active_launch_named(db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id, name=row.name) is None
    failures = [event for event in events_after(db_uri=store.db_uri, after=0) if event.kind == "failed"]
    assert [(event.source, event.data["exit_code"]) for event in failures] == [("launcher", 17)]


@pytest.mark.parametrize("exit_first", [False, True])
async def test_relaunch_scopes_spawn_visibility_and_exit_even_if_the_pid_repeats(store, exit_first):
    session = _session()
    next_conversation = _session()
    recorded_go(store)
    tab_path = HOSTED_TAB_PATH.format(session_id=session)
    visible_path = HOSTED_TAB_VISIBILITY_PATH.format(session_id=session)
    exit_path = HOSTED_TAB_EXIT_PATH.format(session_id=session)
    spawned = {"harness_session_id": _session(), "pid": 42, "cwd": "/repo", "worktree": None,
               "extra_dirs": [], "resume_effort": None, "permission_pick": None, "cowork_tools": "flags"}
    exited = {"quitting": False, "exit_code": 0, "pid": 42}
    async with _client() as client:
        first = (await check(client, session_id=session)).json()["launch_seq"]
        first_headers = {**DESKTOP, LAUNCH_SEQ_HEADER: str(first)}
        assert (await client.put(tab_path, json=spawned, headers=first_headers)).status_code == 204
        assert (await client.post(exit_path, json={**exited, "quitting": True}, headers=first_headers)).status_code == 204
        with write_transaction(db_uri=store.db_uri) as db:
            db.add(FactoryClaudeHookState(
                session_id=session, launch_seq=first, harness_session_id=spawned["harness_session_id"],
                pending_end_reason="stale", last_received_at=datetime.now(UTC),
            ))
        second = append_event(db_uri=store.db_uri, event=SessionLaunching(
            user_id=OWNER, project_id=store.project_id, work_item_id=store.work_item_id,
            session_id=session, harness="claude_code", source="launcher",
            data=SessionLaunchingData(name="restored", mode="manual", flow_agent="start_work", launch_mode="own_login"),
        )).row.seq
        second_headers = {**DESKTOP, LAUNCH_SEQ_HEADER: str(second)}
        for headers, refusal in ((first_headers, 412), (DESKTOP, 428)):
            assert (await client.put(tab_path, headers=headers, json=spawned)).status_code == refusal
            assert (await client.put(visible_path, headers=headers, json={"tab_open": False})).status_code == refusal
            assert (await client.post(exit_path, headers=headers, json=exited)).status_code == refusal
        first_tab = _hosted_tab(store, session)
        assert first_tab.launch_seq == first and first_tab.tab_open and first_tab.closed_at is None
        if exit_first:
            assert (await client.post(exit_path, headers=second_headers, json=exited)).status_code == 204
        assert (await client.put(tab_path, headers=second_headers,
                                 json={**spawned, "harness_session_id": next_conversation})).status_code == 204
        assert (await client.put(visible_path, headers=second_headers, json={"tab_open": False})).status_code == 204
        assert (await client.post(exit_path, headers=second_headers, json=exited)).status_code == 204
        assert (await client.post(exit_path, headers=first_headers, json=exited)).status_code == 412
    final = _hosted_tab(store, session)
    assert (final.launch_seq, final.harness_session_id, final.pid, final.tab_open) == (second, next_conversation, None, False)
    assert final.closed_at is not None
    ends = [e for e in events_after(db_uri=store.db_uri, after=second) if e.kind == "session.ended"]
    assert [(e.source, e.data["reason"]) for e in ends] == [("launcher", "process_exit")]
    with read_transaction(db_uri=store.db_uri) as db:
        assert db.get(FactoryHostedExit, session).launch_seq == second


@pytest.mark.parametrize("quitting", [False, True])
async def test_confirm_a_pending_hook_end_once_and_discard_it_on_quit(store, quitting):
    session = _session()
    cleared_conversation = _session()
    recorded_go(store)
    async with _client() as client:
        seq = (await check(client, session_id=session)).json()["launch_seq"]
        headers = {**DESKTOP, LAUNCH_SEQ_HEADER: str(seq)}
        with write_transaction(db_uri=store.db_uri) as db:
            db.add(FactoryClaudeHookState(
                session_id=session, launch_seq=seq, harness_session_id=cleared_conversation, pending_end_reason="prompt_input_exit",
                last_received_at=datetime.now(UTC),
            ))
        spawned = {"harness_session_id": _session(), "pid": 42, "cwd": "/repo", "worktree": None,
                   "extra_dirs": [], "resume_effort": None, "permission_pick": None, "cowork_tools": "flags"}
        assert (await client.put(HOSTED_TAB_PATH.format(session_id=session), headers=headers, json=spawned)).status_code == 204
        assert _hosted_tab(store, session).harness_session_id == cleared_conversation
        for _ in range(2):
            assert (await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=session), headers=headers,
                                      json={"quitting": quitting, "pid": 42, "exit_code": 0})).status_code == 204
    events = [e for e in events_after(db_uri=store.db_uri, after=seq) if e.kind in ("failed", "session.ended")]
    assert [(e.kind, e.source, e.harness_session_id, e.data["reason"]) for e in events] == (
        [] if quitting else [("session.ended", "hook", cleared_conversation, "prompt_input_exit")]
    )
    with read_transaction(db_uri=store.db_uri) as db:
        assert db.get(FactoryClaudeHookState, session).pending_end_reason is None


@pytest.mark.parametrize("spawn_first", [True, False])
async def test_a_sequenced_quit_survives_same_generation_spawn_retries_with_different_pids(store, spawn_first):
    session = _session()
    recorded_go(store)
    spawn_path = HOSTED_TAB_PATH.format(session_id=session)
    spawn = {"harness_session_id": _session(), "pid": 42, "cwd": "/repo", "worktree": None,
             "extra_dirs": [], "resume_effort": None, "permission_pick": None, "cowork_tools": "flags"}
    async with _client() as client:
        seq = (await check(client, session_id=session)).json()["launch_seq"]
        headers = {**DESKTOP, LAUNCH_SEQ_HEADER: str(seq)}
        if spawn_first:
            assert (await client.put(spawn_path, headers=headers, json=spawn)).status_code == 204
        assert (await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=session), headers=headers,
                                  json={"quitting": True, "exit_code": 143, "pid": 42})).status_code == 204
        for retry_headers in (headers, DESKTOP):
            assert (await client.put(spawn_path, headers=retry_headers,
                                     json={**spawn, "pid": 99, "cwd": "/wrong-process"})).status_code == 204
        # A matching delayed spawn still fills the missing metadata without reviving its process.
        assert (await client.put(spawn_path, headers=headers, json=spawn)).status_code == 204
    with read_transaction(db_uri=store.db_uri) as db:
        receipt = db.get(FactoryHostedExit, session)
        tab = db.get(FactoryHostedTab, session)
        assert (receipt.launch_seq, receipt.pid, receipt.quitting, receipt.sequence_supplied) == (seq, 42, True, True)
        assert (tab.pid, tab.exit_code, tab.closed_at, tab.cwd) == (None, 143, None, "/repo")


@pytest.mark.parametrize("hook_timing", ["absent", "before", "after"])
@pytest.mark.parametrize("midturn", [True, False])
async def test_only_an_unfinished_turn_is_interrupted_by_quit(store, midturn, hook_timing):
    from cowork.factory.events import ReasonData, SessionEnded, TurnEnded, TurnEndedData, TurnStarted, TurnStartedData

    recorded_go(store)
    session = _session()
    scope = dict(user_id=OWNER, project_id=store.project_id, session_id=session, harness="claude_code", source="hook")
    hook_end = SessionEnded(**scope, data=ReasonData(reason="exit"))
    async with _client() as client:
        assert (await check(client, session_id=session)).status_code == 200
        append_event(db_uri=store.db_uri, event=TurnStarted(
            **scope, data=TurnStartedData(turn_index=1, opened_by="user"),
        ))
        if not midturn:
            append_event(db_uri=store.db_uri, event=TurnEnded(
                **scope, data=TurnEndedData(turn_index=1, reason="stop"),
            ))
        if hook_timing == "before":
            append_event(db_uri=store.db_uri, event=hook_end)
        for _ in range(2):
            response = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=session), headers=DESKTOP,
                                         json={"quitting": True, "exit_code": 143, "pid": 42})
            assert response.status_code == 204
        if hook_timing == "after":
            append_event(db_uri=store.db_uri, event=hook_end)
    receipts = [e for e in events_after(db_uri=store.db_uri, after=0) if e.kind in ("failed", "interrupted", "session.ended")]
    terminal = [event.kind for event in receipts]
    transitions = [event.data["session_state_transition"] for event in receipts]
    assert [state for state in transitions if state is not None] == (["interrupted"] if midturn else [])
    assert terminal.count("interrupted") == int(midturn)
    assert terminal.count("session.ended") == int(hook_timing != "absent")
    assert "failed" not in terminal
    (agent,) = read_factory_state(db_uri=store.db_uri).sessions
    idle_result = "idle" if hook_timing == "absent" else "done"
    assert agent.state == ("interrupted" if midturn else idle_result)


@pytest.mark.parametrize("hook_first", [True, False])
@pytest.mark.parametrize("exit_code", [0, 7])
async def test_exit_and_its_hook_close_the_session_once_with_the_process_result(store, hook_first, exit_code):
    from cowork.factory.events import ReasonData, SessionEnded, SessionStarted, SessionStartedData

    recorded_go(store)
    session = _session()
    scope = dict(user_id=OWNER, project_id=store.project_id, session_id=session, harness="claude_code", source="hook")
    hook_end = SessionEnded(**scope, data=ReasonData(reason="exit"))
    async with _client() as client:
        assert (await check(client, session_id=session)).status_code == 200
        append_event(db_uri=store.db_uri, event=SessionStarted(**scope, data=SessionStartedData(cwd="/repo")))
        if hook_first:
            append_event(db_uri=store.db_uri, event=hook_end)
        response = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=session), headers=DESKTOP,
                                     json={"quitting": False, "exit_code": exit_code, "pid": 42})
        assert response.status_code == 204
        if not hook_first:
            append_event(db_uri=store.db_uri, event=hook_end)
    receipts = [e for e in events_after(db_uri=store.db_uri, after=0) if e.kind in ("failed", "interrupted", "session.ended")]
    terminal = [event.kind for event in receipts]
    transitions = [event.data["session_state_transition"] for event in receipts]
    assert [state for state in transitions if state is not None] == (["failed"] if exit_code else [])
    assert terminal.count("session.ended") == 1
    assert terminal.count("failed") == (1 if exit_code else 0)
    assert "interrupted" not in terminal
    (agent,) = read_factory_state(db_uri=store.db_uri).sessions
    assert (agent.state, agent.line_code, agent.line_args.exit_code) == (
        ("failed", "failed_exit", exit_code) if exit_code else ("done", "done", None)
    )


@pytest.mark.parametrize("quitting", [True, False])
@pytest.mark.parametrize("hook_first", [True, False])
async def test_a_stopped_hosted_tab_distinguishes_quit_from_exit(store, monkeypatch, quitting, hook_first):
    from cowork.factory.contract import STOP_NOW_PATH
    from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
    from cowork.factory.events import ReasonData, SessionEnded, TurnEnded, TurnEndedData, TurnStarted, TurnStartedData

    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    recorded_go(store)
    session_id = _session()
    scope = dict(user_id=OWNER, project_id=store.project_id, work_item_id=store.work_item_id,
                 session_id=session_id, harness="claude_code")
    hook_end = SessionEnded(**scope, source="hook", data=ReasonData(reason="other"))
    async with _client() as client:
        assert (await check(client, session_id=session_id)).status_code == 200
        spawn = dict(harness_session_id=session_id, pid=42, cwd="/repo", worktree=None,
                     extra_dirs=[], resume_effort=None, permission_pick=None, cowork_tools="flags")
        assert (await client.put(HOSTED_TAB_PATH.format(session_id=session_id), headers=DESKTOP, json=spawn)).status_code == 204
        append_event(db_uri=store.db_uri, event=TurnStarted(
            **scope, source="hook", data=TurnStartedData(turn_index=1, opened_by="user")))
        append_event(db_uri=store.db_uri, event=TurnEnded(
            **scope, source="hook", data=TurnEndedData(turn_index=1, reason="stop")))
        assert (await client.post(STOP_NOW_PATH, headers=DESKTOP, json={"session_id": session_id})).status_code == 200
        assert _hosted_tab(store, session_id).state == "stopped"
        if hook_first:
            append_event(db_uri=store.db_uri, event=hook_end)
        receipt = await client.post(HOSTED_TAB_EXIT_PATH.format(session_id=session_id), headers=DESKTOP,
                                    json={"quitting": quitting, "exit_code": 0, "pid": 42})
        assert receipt.status_code == 204
        if not hook_first:
            append_event(db_uri=store.db_uri, event=hook_end)
    tab = _hosted_tab(store, session_id)
    assert tab.state == ("stopped" if quitting else "done")
    assert (tab.closed_at is None) == quitting
    if quitting:
        launch, = launches_of(store)
        append_event(db_uri=store.db_uri, event=SessionLaunching(**scope, source="launcher", data=launch.data))
        assert read_factory_state(db_uri=store.db_uri).sessions[0].state == "stopped"
        append_event(db_uri=store.db_uri, event=SessionEnded(**scope, source="launcher", data=ReasonData(reason="end_agent")))
        assert read_factory_state(db_uri=store.db_uri).sessions[0].state == "done"


async def test_name_allocation_finds_the_first_numeric_gap_with_one_lookup(store, monkeypatch):
    base = _base_name(store)
    names = [base, *(f"{base}-{letter}" for letter in "bcdefghijklmnopqrstuvwxyz"), base + "-27", base + "-29"]
    for name in names:
        append_event(db_uri=store.db_uri, event=SessionLaunching(
            user_id=OWNER, project_id=store.project_id, session_id=_session(), harness="claude_code",
            source="launcher", data=SessionLaunchingData(name=name, flow_agent="start_work", mode="manual"),
        ))
    original = launches.taken_launch_names
    calls = []

    def count(**kwargs):
        calls.append(kwargs["prefix"])
        return original(**kwargs)

    monkeypatch.setattr(launches, "taken_launch_names", count)
    recorded_go(store)
    async with _client() as client:
        answer = await check(client, session_id=_session())
    assert (answer.status_code, answer.json()["name"], calls) == (200, base + "-28", [base])


def test_launch_names_put_a_hyphen_before_each_letter_after_the_short_id():
    # b to f are hex digits, so a bare letter would read as a longer ID.
    names = launches._launch_names(flow_agent="pr_review", work_item_id="3f9a1c2e-7b4d-4c1a-9e2f-5a6b7c8d9e0f")
    assert names[:3] == ["pr-review-3f9a1c2e", "pr-review-3f9a1c2e-b", "pr-review-3f9a1c2e-c"]
    assert (len(names), names[-1]) == (26, "pr-review-3f9a1c2e-z")


async def test_name_allocation_takes_27_after_the_last_letter(store):
    base = _base_name(store)
    for name in [base, *(f"{base}-{letter}" for letter in "bcdefghijklmnopqrstuvwxyz")]:
        append_event(db_uri=store.db_uri, event=SessionLaunching(
            user_id=OWNER, project_id=store.project_id, session_id=_session(), harness="claude_code",
            source="launcher", data=SessionLaunchingData(name=name, flow_agent="start_work", mode="manual"),
        ))
    recorded_go(store)
    async with _client() as client:
        answer = await check(client, session_id=_session())
    assert (answer.status_code, answer.json()["name"]) == (200, f"{base}-27")


async def test_name_allocation_preserves_the_display_name_of_a_relaunched_session(store):
    session = _session()
    for name in (_base_name(store), "renamed-on-relaunch"):
        append_event(db_uri=store.db_uri, event=SessionLaunching(
            user_id=OWNER, project_id=store.project_id, session_id=session, harness="claude_code",
            source="launcher", data=SessionLaunchingData(name=name, flow_agent="start_work", mode="manual"),
        ))
    recorded_go(store)
    async with _client() as client:
        answer = await check(client, session_id=_session())
    assert answer.status_code == 200
    assert answer.json()["name"] == f"{_base_name(store)}-b"


#: Two work item IDs whose first 8 hex characters match, so both read as the short ID 3f9a1c2e.
SHARED_SHORT_ID_ITEMS = ("3f9a1c2e-7b4d-4c1a-9e2f-5a6b7c8d9e0f", "3f9a1c2e-0000-4000-8000-000000000001")


def _item_with_id(store: Store, *, work_item_id: str) -> str:
    """A work item in the store's project under ``work_item_id``. Creation draws the ID at random, so the row's ID
    factory answers the given one for this call alone."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(FactoryWorkItemRow.model_fields["id"], "default_factory", lambda: work_item_id)
        return create_work_item(
            db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id,
            item=WorkItemCreate(title="Retry the upload", work_kind="feature"),
        ).id


async def test_two_work_items_that_share_a_short_id_get_different_build_names(store):
    """Each Build launch name holds only the short ID, so the second of two work items that share it takes the
    next letter rather than the first item's open name."""
    build = GoPick(flow_agent="build", harness="claude_code", launch_mode="own_login", mode="manual")
    named = []
    async with _client() as client:
        for work_item_id in SHARED_SHORT_ID_ITEMS:
            assert _item_with_id(store, work_item_id=work_item_id) == work_item_id
            ask_id = f"build-on-{work_item_id}"
            open_next_agent(store, ask_id=ask_id, work_item_id=work_item_id)
            record_go(db_uri=store.db_uri, ask_id=ask_id, pick=build, start_line=START_LINE, go_by="click")
            answer = await check(client, session_id=_session(), ask_id=ask_id)
            assert answer.status_code == 200, answer.text
            named.append((answer.json()["work_item_id"], answer.json()["name"]))
    assert named == [
        (SHARED_SHORT_ID_ITEMS[0], "build-3f9a1c2e"), (SHARED_SHORT_ID_ITEMS[1], "build-3f9a1c2e-b"),
    ]


START_HEADERS = {**WINDOW, FACTORY_SIGNED_IN_HEADER: "1"}


def _start_request(store: Store, **fields) -> dict:
    return {
        "request_id": str(uuid4()), "project_id": store.project_id, "text": "Update the guide", "work_kind": "small_fix",
        "pick": {"model": "claude-opus-5-5", "effort": "high", "ultracode": False}, "memory_level": None, **fields,
    }


async def test_a_start_without_a_page_keeps_its_digest_and_its_stored_launch(store, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    request = _start_request(store)
    # The digest a build without the page field stored for the same request.
    digest = hashlib.sha256(json.dumps(request, separators=(",", ":")).encode()).hexdigest()
    session = _session()
    async with _client() as client:
        posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START_HEADERS, json=request)
        assert posted.status_code == 201, posted.text
        ask_id = posted.json()["proposal_ask_id"]
        assert (await check(client, session_id=session, ask_id=ask_id)).status_code == 200
    assert (stored_ask(store, ask_id=ask_id).start_request_digest, stored_ask(store, ask_id=ask_id).update_page_id) == (
        digest, None,
    )
    (launch,) = launches_of(store)
    assert launch.data["started_by"] == "user" and "update_page_id" not in launch.data
    assert isinstance(read_session_record(db_uri=store.db_uri, session_id=session), StartBoxSessionRecord)


async def test_only_the_first_agent_of_a_start_that_names_a_page_updates_it(store, factory_home, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    page_id = write_page(
        db_uri=store.db_uri, owner_user_id=OWNER, project_id=store.project_id, session_id="writer",
        flow_agent="start_work", harness="claude_code", work_item_id=None, kind="findings", title="Sync job retries",
        markdown="The sync job retries three times.\n",
    ).page_id
    request = _start_request(store, text=f"Update library:{page_id} with the new retry count", update_page_id=page_id)
    first, second = _session(), _session()
    async with _client() as client:
        receipt = (await client.post(FACTORY_WORK_ITEMS_PATH, headers=START_HEADERS, json=request)).json()
        assert (await check(client, session_id=first, ask_id=receipt["proposal_ask_id"])).status_code == 200
        later = "later-build"
        # The later agent's start line names the page too, which grants nothing.
        later_line = f"Build the retry change, then update Library page {page_id}"
        get_ask_broker(db_uri=store.db_uri).open(
            ask=Ask(
                ask_id=later, kind="next_agent", summary="Build", answerable_in=["inbox"], work_item_id=receipt["id"],
                proposal=Proposal(flow_agent="build", work_item_id=receipt["id"], start_line=later_line,
                                  harness="claude_code", launch_mode="own_login", working_folder=""),
            ),
            user_id=OWNER, project_id=store.project_id, source="sidecar",
        )
        build = GoPick(flow_agent="build", harness="claude_code", launch_mode="own_login", mode="manual")
        record_go(db_uri=store.db_uri, ask_id=later, pick=build, start_line=later_line, go_by="click")
        later_go = await check(client, session_id=second, ask_id=later)
        assert later_go.status_code == 200
    first_launch, second_launch = launches_of(store)
    assert (first_launch.data["started_by"], first_launch.data["update_page_id"]) == ("library_update", page_id)
    assert second_launch.data["started_by"] == "flow_step" and "update_page_id" not in second_launch.data
    assert isinstance(read_session_record(db_uri=store.db_uri, session_id=first), LibraryUpdateSessionRecord)
    assert isinstance(read_session_record(db_uri=store.db_uri, session_id=second), NextAgentSessionRecord)
    stored = "SELECT session_id, started_by, update_page_id, work_item_id FROM factory_session_records"
    assert {row[0]: row[1:] for row in factory_home.rows(sql=stored)} == {
        first: ("library_update", page_id, receipt["id"]), second: ("flow_step", None, receipt["id"]),
    }
    second_scope = caps.SessionScope(
        db_uri=store.db_uri, user_id=OWNER, project_id=store.project_id, work_item_id=receipt["id"],
        harness="claude_code", flow_agent="build", launch_mode="own_login", launch_seq=later_go.json()["launch_seq"],
    )
    second_token = caps.mint(purpose="mcp", session_id=second, scope=second_scope)
    # test_factory_mcp imports test_coordinator, which imports this module, so its helpers load here.
    from tests.factory.test_factory_mcp import denials, kept_versions, library_call

    versions_before = kept_versions(factory_home, page_id)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_hook_app(db_uri=store.db_uri)), base_url="http://cowork",
    ) as hooks:
        refused = await library_call(
            hooks, second_token, "library_write", kind="findings", title="Sync job retries", markdown="planted\n",
            page_id=page_id, base_version=1,
        )
    assert refused == "not_your_page"
    assert denials(factory_home, second) == [("library_write", "not_your_page")]
    assert kept_versions(factory_home, page_id) == versions_before


def handoff_under_way(store: Store) -> bool:
    """The snapshot's ``SnapshotWorkItem.handoff_under_way`` for the store's work item."""
    item, = (row for row in read_factory_state(db_uri=store.db_uri, owner_user_id=OWNER).work_items
             if row.id == store.work_item_id)
    return item.handoff_under_way


async def test_a_start_is_under_way_from_its_go_until_its_launch_uses_it(store):
    """Between the person's Start and the launch that uses its go, no agent of the work item runs and no ask of it is
    open, so the snapshot says a hand-off is under way. The launch's own row takes over from there."""
    open_next_agent(store)
    assert not handoff_under_way(store)
    record_go(db_uri=store.db_uri, ask_id=ASK, pick=PICK, start_line=START_LINE, go_by="click")
    assert handoff_under_way(store)
    async with _client() as client:
        assert (await check(client, session_id=_session())).status_code == 200
    assert stored_ask(store).go_used_at is not None
    assert not handoff_under_way(store)


async def test_a_failed_launch_ends_the_start_under_way(store):
    """A failed launch opens the ask again and clears its go, so the work item waits on the person instead."""
    recorded_go(store)
    session = _session()
    async with _client() as client:
        assert (await check(client, session_id=session)).status_code == 200
        failed = await client.post(LAUNCH_FAILED_PATH.format(session_id=session), headers=DESKTOP,
                                   json={"reason": "spawn_failed"})
        assert failed.status_code == 204
    assert stored_ask(store).state == "open"
    assert not handoff_under_way(store)


async def test_a_cancelled_launch_holds_no_start_under_way(store):
    """A go whose launch attempt a cancellation took can no longer start that launch."""
    recorded_go(store)
    session = _session()
    with write_transaction(db_uri=store.db_uri) as db:
        db.get_one(AskRow, ASK).launch_session_id = session
        db.add(FactoryLaunchCancellation(session_id=session, ask_id=ASK))
    assert not handoff_under_way(store)


async def test_a_closed_work_item_holds_no_start_under_way(store):
    recorded_go(store)
    with write_transaction(db_uri=store.db_uri) as db:
        db.get_one(FactoryWorkItemRow, store.work_item_id).state = "dropped"
    assert not handoff_under_way(store)
