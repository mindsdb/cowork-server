"""The desktop Start launches and resumes bundled Codex with a Project-scoped Factory bridge."""

import asyncio
import json
import re
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from openai_codex.generated.v2_all import ListMcpServerStatusResponse, SkillsListResponse

from cowork.api.v1.endpoints import coding
from cowork.coding.contracts import ResolvedSkill, SessionStatus
from cowork.coding.engines import codex_config
from cowork.coding.engines.codex import CodexEngine
from cowork.coding.engines.codex_history import REPLACES_EARLIER
from cowork.coding.project_models import RepositoryResource
from cowork.common.settings.app_settings import get_app_settings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory import team_guidance
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH, GO_CHECK_PATH
from cowork.factory.hook_listener import serve_hook_app
from cowork.factory.hooks import create_hook_app
from cowork.factory.kind_pick_contract import FACTORY_DEFAULT_PICKS_PATH, FACTORY_START_PREFILL_PATH
from cowork.factory.starter_skills import FACTORY_SKILL_SLUGS
from cowork.factory.write_path import write_transaction
from cowork.models.project import Project
from cowork.services.skills import CodeSkillService
from tests.factory import test_engine_launch, test_worktrees
from tests.factory.test_engine_launch import _go, _prepare, _start
from tests.factory.test_handoff_answers import _branch_start, _gate, _only_card, _start_item
from tests.factory.test_launch_go import DESKTOP, WINDOW
from tests.factory.test_start_box import START
from tests.factory.test_worktrees import make_repository
from tests.support.coding.service_fakes import CREDS, wait_for_status
from tests.test_coding_codex_read_only import ScriptedModel, _function_call
from tests.test_coding_skill_library import add_skill, git, repository

api = test_engine_launch.api
body = test_engine_launch.body
local_engine = test_engine_launch.local_engine


@pytest.fixture
async def private_listener(factory_home, native_windows_factory_listener):
    if sys.platform == "win32":
        yield
        return
    listener = await serve_hook_app(create_hook_app(db_uri=factory_home.db_uri), home=factory_home.home)
    try:
        yield
    finally:
        await listener.stop()


@pytest.mark.parametrize("effort", ["max", "ultra"])
async def test_native_factory_first_request_uses_the_approved_effort(
    api, body, local_engine, private_listener, factory_home, tmp_path, monkeypatch, effort,
):
    service, engine = local_engine
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "operator" / ".codex"))
    monkeypatch.setattr(engine, "open_session", CodexEngine().open_session)
    (factory_home.home / "projects" / "alpha").mkdir(parents=True)
    model_id = "gpt-5.5"
    catalog = SimpleNamespace(ids=[model_id], efforts={model_id: {"efforts": ["high", "max", "ultra"]}})
    monkeypatch.setattr("cowork.factory.kind_of_work.cached_minds_models", lambda url, *, api_key: catalog)
    monkeypatch.setattr(coding, "_model_levels", lambda _: catalog)
    session_id = str(uuid4())
    requests = []
    with closing(ScriptedModel([], requests=requests)) as model:
        monkeypatch.setattr(codex_config, "local_inference_base_url", lambda _port: model.url)
        async with api as client:
            saved = await client.put(FACTORY_DEFAULT_PICKS_PATH + "/codex", headers=START,
                                     json={"model": model_id, "effort": effort})
            assert saved.status_code == 200, saved.text
            prefill = await client.get(FACTORY_START_PREFILL_PATH, headers=START, params={
                "project_id": body["project_id"], "work_kind": "general", "harness": "codex_engine",
            })
            assert prefill.status_code == 200, prefill.text
            opening = prefill.json()
            assert (opening["prefill_source"], opening["prefill"]["effort"]) == ("user_default", effort)
            receipt = await _start(client=client, body={**body, "work_kind": "general", "opening": opening},
                                   model=model_id, effort=effort)
            approved = await client.get(f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}/first-start", headers=START)
            assert approved.status_code == 200, approved.text
            assert (approved.json()["state"], approved.json()["opening"]) == ("approved", opening)
            await _prepare(client=client, receipt=receipt, session_id=session_id)
            launch = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
            assert launch.status_code == 200, launch.text
        task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=90)
        # Codex records the selected turn effort, and sends Max to the provider for Max and xhigh for Ultra.
        history = codex_config.persistent_home(tmp_path / "coding") / "sessions"
        [rollout] = history.rglob(f"rollout-*-{task.engine_session_id}.jsonl")
        with rollout.open(encoding="utf-8") as stream:
            turn = next(record["payload"] for record in map(json.loads, stream) if record["type"] == "turn_context")
        assert (turn["model"], turn["effort"]) == (model_id, effort)
        assert (requests[0]["model"], requests[0]["reasoning"]["effort"]) == (model_id, {"max": "max", "ultra": "xhigh"}[effort])


async def test_native_factory_build_command_sees_the_branch_and_ports_shown_before_start(
    api, body, local_engine, private_listener, factory_home, tmp_path, add_work_item_project_resources, monkeypatch,
):
    service, engine = local_engine
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "operator" / ".codex"))
    monkeypatch.setattr(engine, "open_session", CodexEngine().open_session)
    repo = make_repository(tmp_path, "app")
    add_work_item_project_resources(RepositoryResource(
        id="app", name="app", source_url="https://github.com/example/app", local_path=str(repo), default_branch="staging",
    ))
    with write_transaction(db_uri=factory_home.db_uri) as db:
        project = db.get(Project, UUID(body["project_id"]))
        project.code_environment = {"port_names": ["PORT", "API_PORT"]}
    session_id = str(uuid4())
    pick = {"harness": "codex_engine", "model": "gpt", "effort": None, "ultracode": False}
    shell = ({"cmd": 'git branch --show-current; Write-Output "$env:PORT,$env:API_PORT"'} if sys.platform == "win32" else
             {"cmd": "git branch --show-current && printf '%s,%s' \"$PORT\" \"$API_PORT\"", "shell": "/bin/sh"})
    command = _function_call("read-ports", {**shell, "login": False, "yield_time_ms": 1000})

    def follow_tool(output):
        pending = re.search(r"Process running with session ID (\d+)", output)
        if not pending:
            return None
        call = _function_call(str(uuid4()), {"session_id": int(pending[1]), "chars": "", "yield_time_ms": 1000})
        return {**call, "name": "write_stdin"}

    with closing(ScriptedModel([[command]], follow_tool=follow_tool)) as model:
        monkeypatch.setattr(codex_config, "local_inference_base_url", lambda _port: model.url)
        async with api as client:
            item_id, _first = await _start_item(client, body, "feature")
            ask_id = await _gate(client, item_id)
            gate = _only_card(factory_home)
            opening = {"ask_id": ask_id, "opened_seq": gate.opened_seq, "work_item_id": item_id, "flow_agent": "build"}
            preview = await client.post("/api/v1/factory/worktrees/preview", headers=WINDOW, json=opening)
            assert preview.status_code == 200, preview.text
            shown = preview.json()["ports"]
            approved = await _branch_start(client, gate, pick=pick, name="native-ports")
            assert approved.status_code == 200, approved.text
            prepare = await client.post("/api/v1/factory/worktrees", headers=WINDOW, json={
                **opening, "session_id": session_id, "expected_holder_session_id": None, "env": {},
            })
            assert prepare.status_code == 200, prepare.text
            assert prepare.json()["ports"] == shown
            go = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
                "session_id": session_id, "ask_id": ask_id, "harness": "codex_engine", "telemetry": "cowork",
                "harness_version": None, "expected_opened_seq": gate.opened_seq,
            })
            assert go.status_code == 200, go.text
        task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=180)
        assert git(Path(task.workspace_path), "branch", "--show-current") == "native-ports"
        runtime = await asyncio.to_thread(service.runtimes.open, task, CREDS)
        for name, number in shown.items():
            assert runtime._client.config.env.get(name) == str(number)
        expected = f"{shown['PORT']},{shown['API_PORT']}"
        output = "\n".join(model.tool_outputs)
        assert "native-ports" in output and expected in output, output


async def test_native_factory_start_scoped_bridge_and_resume(
    api, body, local_engine, private_listener, tmp_path, add_work_item_project_resources, monkeypatch,
):
    service, registry_engine = local_engine
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "operator" / ".codex"))
    personal_copy = codex_config.user_skills_root() / "small-fix" / "SKILL.md"
    personal_copy.parent.mkdir(parents=True)
    personal_copy.write_text(
        '---\nname: small-fix\ndescription: My copy.\nmetadata:\n  cowork.builtin: "small-fix"\n---\n',
        encoding="utf-8",
    )
    source = make_repository(tmp_path, "selected")
    add_work_item_project_resources(RepositoryResource(
        id="selected", name="selected", source_url="https://github.com/example/selected", local_path=str(source),
        default_branch="staging",
    ))
    guidance = repository(tmp_path, "engineering-guidance")
    ignored = add_skill(guidance, "Use the team's general checklist.", "ordinary-team")
    (guidance / "AGENTS.md").write_text("Use the project engineering standard.", encoding="utf-8")
    workflow = ".github/workflows/check.yml"
    (guidance / workflow).parent.mkdir(parents=True)
    (guidance / workflow).write_text("name: Run the team's required check", encoding="utf-8")
    git(guidance, "add", ".")
    git(guidance, "commit", "-m", "Add enabled engineering guidance")
    team = service.skill_library.add(str(guidance), git(guidance, "branch", "--show-current"), "Engineering")
    service.skill_library.set_project_items(body["project_id"], team.id, [ignored, "AGENTS.md", workflow])
    opened = []

    def open_session(**kwargs):
        runtime = CodexEngine().open_session(**kwargs)
        opened.append((runtime, kwargs["config"].factory_mcp))
        return runtime

    monkeypatch.setattr(registry_engine, "open_session", open_session)
    session_id = str(uuid4())
    with closing(ScriptedModel([])) as model:
        monkeypatch.setattr(codex_config, "local_inference_base_url", lambda _port: model.url)

        async with api as client:
            receipt = await _start(client=client, body=body)
            [workspace] = await _prepare(client=client, receipt=receipt, session_id=session_id)
            response = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
            assert response.status_code == 200, response.text

        task = await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=90)
        assert task.factory_owned and task.workspace_path == str(workspace)
        [root] = task.skill_roots
        # The task keeps no team file: each open of the runtime reads the instruction files again, and a GitHub
        # workflow stays out of a Factory agent altogether.
        assert "Use the project engineering standard." not in task.developer_instructions
        assert "Run the team's required check" not in task.developer_instructions
        assert [item for item in task.resolved_skills if item.origin == "team"] == []

        async def assert_snapshot_skills(runtime):
            response = await asyncio.to_thread(
                runtime._client.request, "skills/list", {"cwds": [str(workspace)], "forceReload": True},
                response_model=SkillsListResponse,
            )
            snapshot_skills = {
                skill.name for group in response.data for skill in group.skills
                if skill.enabled and Path(skill.path.root).resolve().is_relative_to(Path(root).resolve())
            }
            assert snapshot_skills == {"small-fix", "start-work", "findings-format", "work-item-format"}
            assert [
                skill.enabled for group in response.data for skill in group.skills if Path(skill.path.root) == personal_copy
            ] == [False]

        assert opened[0][0].session_id == task.engine_session_id
        await assert_snapshot_skills(opened[0][0])
        await asyncio.to_thread(service.runtimes.close_session, session_id)
        resumed = await asyncio.to_thread(service.runtimes.open, task, CREDS)
        assert resumed.session_id == task.engine_session_id
        await assert_snapshot_skills(resumed)
        peers = await asyncio.to_thread(
            resumed._client.request, "mcpServerStatus/list", {"threadId": resumed.session_id},
            response_model=ListMcpServerStatusResponse,
        )
        assert [peer.name for peer in peers.data] == ["cowork"]
        assert {"github_issue_get", "linear_issue_get"} <= set(peers.data[0].tools)
        _, bridge = opened[-1]
        call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                "params": {"name": "session_get", "arguments": {}}}
        answer = await asyncio.to_thread(
            subprocess.run, [bridge.command, *bridge.args], input=json.dumps(call) + "\n",
            text=True, capture_output=True, timeout=15, check=True,
        )
        result = json.loads(answer.stdout)["result"]
        assert not result["isError"]
        identity = json.loads(result["content"][0]["text"])
        assert (identity["project_id"], identity["session_id"]) == (body["project_id"], session_id)

        child = await asyncio.to_thread(service.fork_session, session_id, CREDS)
        direct = await asyncio.to_thread(service.runtimes.open, child, CREDS)
        assert not child.factory_owned and child.resolved_skills == task.resolved_skills
        assert opened[-1][1] is None and direct.session_id == child.engine_session_id
        listings = await asyncio.to_thread(direct._client.request, "skills/list", {"cwds": [child.workspace_path]},
                                           response_model=SkillsListResponse)
        child_root = Path(child.skill_roots[0]).resolve()
        assert {
            skill.name for group in listings.data for skill in group.skills if skill.enabled
            and Path(skill.path.root).resolve().is_relative_to(child_root)
        } == {"small-fix", "start-work", "findings-format", "work-item-format"}


async def test_a_resumed_agent_and_its_fork_hold_the_applied_team_file_once(
    api, body, local_engine, private_listener, tmp_path, add_work_item_project_resources, monkeypatch,
):
    """What the model receives, since Codex takes a resumed thread's developer instructions only when it compacts."""
    service, registry_engine = local_engine
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "operator" / ".codex"))
    monkeypatch.setattr(team_guidance, "desktop_coding_root", lambda: service.skill_library.root.parent)
    monkeypatch.setattr(registry_engine, "open_session", CodexEngine().open_session)
    source = make_repository(tmp_path, "selected")
    add_work_item_project_resources(RepositoryResource(
        id="selected", name="selected", source_url="https://github.com/example/selected", local_path=str(source),
        default_branch="staging",
    ))
    first, second = "Team rule one.", "Team rule two."
    repo = repository(tmp_path, "team")

    def commit(text):
        (repo / "AGENTS.md").write_text(text, encoding="utf-8")
        git(repo, "add", ".")
        git(repo, "commit", "-m", text)

    commit(first)
    team = service.skill_library.add(str(repo), git(repo, "branch", "--show-current"), "Team")
    service.skill_library.set_project_items(body["project_id"], team.id, ["AGENTS.md"])
    session_id = str(uuid4())
    requests = []

    def rules():
        """The rules in the newest request, in order, each with whether its text says it replaces the earlier ones."""
        parts = [part["text"] for item in requests[-1]["input"] if item.get("role") == "developer" for part in item["content"]]
        return [(rule, part.startswith(REPLACES_EARLIER)) for part in parts for rule in (first, second) if rule in part]

    with closing(ScriptedModel([], requests=requests)) as model:
        monkeypatch.setattr(codex_config, "local_inference_base_url", lambda _port: model.url)
        async with api as client:

            async def turn(task_id, prompt="Go on.", *, reopen=False):
                if reopen:
                    await asyncio.to_thread(service.runtimes.close_session, task_id)
                before = len(requests)
                sent = await client.post(f"/api/v1/coding/sessions/{task_id}/turns", headers=WINDOW, json={"prompt": prompt})
                assert sent.status_code == 200, sent.text
                async with asyncio.timeout(90):
                    while len(requests) == before:  # The task reads completed until the turn starts.
                        await asyncio.sleep(0.01)
                await asyncio.to_thread(wait_for_status, service, task_id, SessionStatus.completed, timeout=90)

            receipt = await _start(client=client, body=body)
            await _prepare(client=client, receipt=receipt, session_id=session_id)
            go = await client.post(GO_CHECK_PATH, headers=DESKTOP, json=_go(receipt=receipt, session_id=session_id))
            assert go.status_code == 200, go.text
            await asyncio.to_thread(wait_for_status, service, session_id, SessionStatus.completed, timeout=90)
            assert rules() == [(first, False)]
            await turn(session_id, reopen=True)
            assert rules() == [(first, False)]

            commit(second)
            await asyncio.to_thread(service.skill_library.refresh, team.id)
            await asyncio.to_thread(service.skill_library.apply_update, team.id)
            await turn(session_id, reopen=True)
            assert rules() == [(first, False), (second, True)]
            await turn(session_id, reopen=True)
            assert rules() == [(first, False), (second, True)]

            child = await asyncio.to_thread(service.fork_session, session_id, CREDS)
            assert child.developer_instructions.count(second) == 1 and first not in child.developer_instructions
            # A compaction drops the copied history, and the thread then takes its own instructions again.
            for task_id in (session_id, child.id):
                await turn(task_id, "/compact")
                await turn(task_id)
                assert rules() == [(second, False)]
                await turn(task_id, reopen=True)
                assert rules() == [(second, False)]


async def test_native_code_new_task_hides_marked_copies_on_open_and_resume(api, local_engine, tmp_path, monkeypatch):
    service, engine = local_engine
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "operator"))
    monkeypatch.setenv("HOME", str(tmp_path / "operator"))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "operator" / ".codex"))
    monkeypatch.setenv("COWORK_SKILLS_DIR", str(tmp_path / "managed" / "skills"))
    get_app_settings.cache_clear()
    native_root = codex_config.user_skills_root()
    store = CodeSkillService(LOCAL_SCOPE)
    native_parent = native_root / "ordinary-native-control"
    marked = native_parent / "my-native-small-fix-copy"
    disabled = native_root / "my-disabled-control"
    source = make_repository(tmp_path, "ordinary-code")
    profile = codex_config.prepare_home(cowork_root=tmp_path / "coding") / "config.toml"
    discovery_roots = [tmp_path / "operator" / ".agents" / "skills", source / ".agents" / "skills", profile.parent / "skills"]

    def install(folder, is_copy):
        folder.mkdir(parents=True, exist_ok=True)
        meta = 'metadata:\n  cowork.builtin: "small-fix"\n' if is_copy else ""
        (folder / "SKILL.md").write_text(
            f"---\nname: {folder.name}\ndescription: Inspect this workspace.\n{meta}---\nUse the test workspace.\n",
            encoding="utf-8",
        )

    for index, root in enumerate(discovery_roots):
        install(root / f"marked-{index}", True)
        install(root / f"ordinary-{index}", False)
    # make_repository names no author, so commit with its helper, which does.
    test_worktrees.git(source, "add", ".agents")
    test_worktrees.git(source, "commit", "-m", "Add workspace skills")
    for folder, is_copy in [
        (store.root / "ordinary-release-check", False), (store.root / "my-small-fix-copy", True),
        (native_parent, False), (marked, True), (disabled, False),
    ]:
        install(folder, is_copy)
    assert {"ordinary-release-check", "my-small-fix-copy"} <= {skill.name for skill in store.list_skills()}
    original = f"[[skills.config]]\npath = {codex_config.toml_string(str(disabled / 'SKILL.md'))}\nenabled = false\n"
    profile.write_text(original, encoding="utf-8")
    monkeypatch.setattr(engine, "open_session", CodexEngine().open_session)
    requests = []
    with closing(ScriptedModel([], requests=requests)) as model:
        monkeypatch.setattr(codex_config, "local_inference_base_url", lambda _port: model.url)
        async with api as client:
            created = await client.post("/api/v1/coding/sessions", headers=WINDOW, json={
                "path": str(source), "prompt": "Inspect this workspace", "task_mode": "plan", "permission_mode": "read_only",
            })
            assert created.status_code == 200, created.text
            task = await asyncio.to_thread(wait_for_status, service, created.json()["id"], SessionStatus.completed, timeout=90)
            assert not task.factory_owned
            for resume in (False, True):
                if resume:
                    await asyncio.to_thread(service.runtimes.close_session, task.id)
                    # Before isolation, an ordinary task could pin this copy.
                    old_copy = Path(task.skill_roots[0]) / "pre-isolation-copy"
                    install(old_copy, True)
                    task.resolved_skills.append(ResolvedSkill(
                        id="personal:pre-isolation-copy", name="Old copy", kind="skill", origin="personal",
                        source_name="Yours", source_path=old_copy.name, content_hash="old",
                    ))
                    await asyncio.to_thread(service.store.save_session, task)
                    task = await asyncio.to_thread(service.get_session, task.id)
                    assert all(item.id != "personal:pre-isolation-copy" for item in task.resolved_skills)
                    # An empty native index must still find an existing rollout.
                    fresh_index = tmp_path / "fresh-index"
                    fresh_index.mkdir()
                    profile.write_text(f"sqlite_home = {codex_config.toml_string(str(fresh_index))}\n" + original,
                                       encoding="utf-8")
                runtime = await asyncio.to_thread(service.runtimes.open, task, CREDS)
                assert runtime.session_id == task.engine_session_id
                raw = await asyncio.to_thread(
                    runtime._client.request, "skills/list", {"cwds": [task.workspace_path], "forceReload": True},
                    response_model=SkillsListResponse,
                )
                skills = {skill.name: skill for group in raw.data for skill in group.skills}
                if resume:
                    assert not skills["pre-isolation-copy"].enabled
                assert skills["ordinary-release-check"].enabled and "my-small-fix-copy" not in skills
                assert skills[native_parent.name].enabled and not skills[marked.name].enabled and not skills[disabled.name].enabled
                for index in range(len(discovery_roots)):
                    assert skills[f"ordinary-{index}"].enabled
                    assert not skills[f"marked-{index}"].enabled
                assert Path(skills[native_parent.name].path.root) == native_parent / "SKILL.md"
                assert Path(skills[marked.name].path.root) == marked / "SKILL.md"
                assert Path(skills[disabled.name].path.root) == disabled / "SKILL.md"
                inventory = await client.get(f"/api/v1/coding/sessions/{task.id}/extensions", headers=WINDOW)
                assert inventory.status_code == 200, inventory.text
                visible = {s["id"]: s for s in inventory.json()["skills"]}
                assert marked.name not in visible and FACTORY_SKILL_SLUGS.isdisjoint(visible)
                assert all(f"marked-{index}" not in visible for index in range(len(discovery_roots)))
                assert visible[native_parent.name]["status"] == "enabled" and visible[disabled.name]["status"] == "disabled"
            profile.write_text(original, encoding="utf-8")
            # Reclassify on a real follow-up, before the next inventory request.
            install(disabled, True)
            install(native_root / "added-after-open", True)
            install(marked, False)
            continued = await client.post(f"/api/v1/coding/sessions/{task.id}/turns", headers=WINDOW,
                                          json={"prompt": "Check the updated workspace."})
            assert continued.status_code == 200, continued.text
            await asyncio.to_thread(wait_for_status, service, task.id, SessionStatus.completed, timeout=90)
            assert runtime is await asyncio.to_thread(service.runtimes.open, task, CREDS)
            catalogs = [
                block["text"] for item in requests[-1]["input"] if item.get("role") == "developer"
                for block in item["content"] if "<skills_instructions>" in block.get("text", "")
            ]
            assert marked.name in catalogs[-1]
            assert "added-after-open" not in catalogs[-1] and disabled.name not in catalogs[-1]
            current = await asyncio.to_thread(runtime._client.request, "skills/list",
                                              {"cwds": [task.workspace_path]}, response_model=SkillsListResponse)
            current_skills = {skill.name: skill for group in current.data for skill in group.skills}
            assert current_skills[marked.name].enabled and not current_skills["added-after-open"].enabled
            assert not current_skills[disabled.name].enabled
            install(disabled, False)
            inventory = await client.get(f"/api/v1/coding/sessions/{task.id}/extensions", headers=WINDOW)
            visible = {s["id"]: s for s in inventory.json()["skills"]}
            assert "added-after-open" not in visible
            assert visible[disabled.name]["status"] == "disabled" and visible[marked.name]["status"] == "enabled"

            child = await asyncio.to_thread(service.fork_session, task.id, CREDS)
            await asyncio.to_thread(service.delete_session, task.id)
            reopened = await asyncio.to_thread(service.runtimes.open, child, CREDS)
            assert reopened.session_id == child.engine_session_id
    assert profile.read_text(encoding="utf-8") == original
