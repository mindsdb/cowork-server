"""Dependency previews, transactional Starts and bounded reads of the launched session's pinned bundle."""

import json
from urllib.parse import unquote
from uuid import uuid4

import pytest

from cowork.coding.project_models import RepositoryResource
from cowork.db.scoped import LOCAL_SCOPE
from cowork.factory.contract import (
    ERROR_SKILL_CHAIN_HEADER, ERROR_SKILL_HEADER, FACTORY_WORK_ITEMS_PATH, GO_CHECK_PATH, HOSTED_TAB_PATH,
    PROJECT_SKILLS_OFF_HEADER,
)
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.event_stream import events_after
from cowork.factory.launches import hosted_skill_runtime
from cowork.factory.skill_layer_contract import (
    FACTORY_SESSION_SKILL_FILES_PATH, FACTORY_SESSION_SKILLS_PATH, FACTORY_SKILL_DEPENDENCIES_PATH,
)
from cowork.services.skills import SkillService
from tests.factory.test_hosted_tab_relaunch import Agent, exited, relaunch, seq_headers, spawn_body, started
from tests.factory.test_launch_go import (
    ASK, BEARER, DESKTOP, HARNESS_VERSION, OWNER, WINDOW, _client, _session, _your_start_work, assert_nothing_used,
    check, recorded_go, store, stored_ask,
)
from tests.factory.test_start_box import START, api, body
from tests.factory.test_tray_reopen import give_go, listed_sends, proposed_send, reopen_writer
from tests.factory.test_writer_relaunch import _build, _exit, _relaunch
from tests.factory.test_worktrees import make_repository


@pytest.mark.parametrize(("child", "reason", "chain"), [
    ("missing-notes", "skill_missing", ["start-work", "missing-notes"]),
    ("start-work", "skill_cycle", ["start-work", "start-work"]),
])
async def test_start_and_go_reject_the_same_graph_and_leave_the_approval_unused(
    store, api, body, factory_home, child, reason, chain,
):
    folder = _your_start_work(metadata=f'  cowork.requires: "{child}"\n')
    async with api as client:
        query = dict(flow_agent="start_work", harness="claude_code", project_id=store.project_id)
        preview = await client.get(FACTORY_SKILL_DEPENDENCIES_PATH, params=query, headers=BEARER)
        assert preview.status_code == 200, preview.text
        assert preview.json()["refusal"] == {"code": reason, "name": child, "chain": chain}
        events = events_after(db_uri=store.db_uri, after=0)
        refused_start = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json=body)
        assert refused_start.status_code == 409 and reason in refused_start.text
        assert events_after(db_uri=store.db_uri, after=0) == events
        assert len(factory_home.rows(sql="SELECT id FROM factory_work_items")) == 1

        # A previously recorded approval also rechecks the edited library at the last possible point.
        recorded_go(store)
        session_id = _session()
        refused_go = await check(client, session_id=session_id)
        assert (refused_go.status_code, refused_go.json()["detail"]) == (409, reason)
        assert refused_go.headers[ERROR_SKILL_HEADER] == child
        assert json.loads(unquote(refused_go.headers[ERROR_SKILL_CHAIN_HEADER])) == chain
        assert_nothing_used(store)
        assert not (hosted_skill_runtime().snapshots / session_id).exists()
        path = folder / "SKILL.md"
        path.write_text(path.read_text().replace(f'cowork.requires: "{child}"', 'cowork.requires: ""'))
        assert (await check(client, session_id=session_id)).status_code == 200


@pytest.mark.parametrize(("declaration", "warning", "steps"), [
    ("design: Design (stop), Risks: Risks",
     {"code": "skill_step_invalid", "name": "start-work", "parent": None, "reason": "id"},
     ["draft", "ticket_draft", "sign_off", "create_ticket"]),
    ("draft: Draft it with me (stop), risks: Risks",
     {"code": "skill_stop_reserved", "name": "start-work", "parent": "draft"},
     ["draft", "risks", "ticket_draft", "sign_off", "create_ticket"]),
])
async def test_a_stop_the_launch_would_drop_holds_the_go_until_a_person_confirms(
    store, monkeypatch, declaration, warning, steps,
):
    from cowork.factory.stage_steps import steps_for_session
    from cowork.factory.write_path import read_transaction

    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    _your_start_work(metadata=f'  cowork.steps: "{declaration}"\n')
    recorded_go(store)
    session_id = _session()
    async with _client() as client:
        query = dict(flow_agent="start_work", harness="claude_code", project_id=store.project_id)
        preview = await client.get(FACTORY_SKILL_DEPENDENCIES_PATH, params=query, headers=BEARER)
        assert preview.status_code == 200, preview.text
        assert preview.json()["warnings"] == [warning]
        # Auto and a one-click Start send no confirmation, so the go waits for a person.
        held = await check(client, session_id=session_id)
        assert (held.status_code, held.json()) == (409, {"detail": "skill_warnings_changed"})
        assert_nothing_used(store)
        confirmed = await client.post(GO_CHECK_PATH, headers=DESKTOP, json={
            "ask_id": ASK, "session_id": session_id, "telemetry": "cowork", "harness_version": HARNESS_VERSION,
            "skill_warning_revision": preview.json()["warning_revision"],
        })
        assert confirmed.status_code == 200, confirmed.text
    with read_transaction(db_uri=store.db_uri) as db:
        assert [step.id for step in steps_for_session(
            session=db, session_id=session_id, flow_agent="start_work", work_kind=None,
        )] == steps


def _wide_start_work() -> list[str]:
    names = [f"helper-{n:02}" for n in range(32)]
    _your_start_work(metadata=f'  cowork.requires: "{", ".join(names)}"\n')
    root = SkillService(LOCAL_SCOPE).root
    for name in names:
        skill = root / name
        skill.mkdir()
        (skill / "SKILL.md").write_text(f"---\nname: {name}\ndescription: Helper.\n---\nOriginal.\n")
    return names


async def test_a_wide_graph_pages_only_the_owners_pin_without_recording_another_launch(store, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    names = _wide_start_work()
    recorded_go(store)
    sid = _session()
    url = FACTORY_SESSION_SKILL_FILES_PATH.format(session_id=sid)
    metadata = FACTORY_SESSION_SKILLS_PATH.format(session_id=sid)
    async with _client() as client:
        legacy = await check(client, session_id=sid)
        assert (legacy.status_code, legacy.json()["detail"]) == (409, "skill_paging_required")
        assert_nothing_used(store)
        go = await check(client, session_id=sid, headers={**DESKTOP, "X-Cowork-Skill-Paging": "1"})
        assert go.status_code == 200, go.text
        first = go.json()
        assert first["plugin_skills_next"] == len(first["plugin_skills"]) == 32
        events = events_after(db_uri=store.db_uri, after=0)
        go_time = stored_ask(store).go_used_at
        (SkillService(LOCAL_SCOPE).root / names[-1] / "SKILL.md").write_text("Edited after launch.")
        newer = first["launch_seq"] + 1
        stale = await client.get(url, params={"offset": 32}, headers=seq_headers(seq=newer))
        assert stale.status_code == 412
        remaining = await client.get(url, params={"offset": 32}, headers=seq_headers(seq=first["launch_seq"]))
        assert remaining.status_code == 200, remaining.text
        page = remaining.json()
        assert page["next"] is None
        assert [s["name"] for s in first["plugin_skills"] + page["skills"]] == ["start-work", *names]
        assert page["skills"][0]["markdown"].endswith("Original.\n")
        actual = await client.get(metadata, headers=BEARER)
        assert actual.status_code == 200, actual.text
        assert [skill["name"] for skill in actual.json()["skills"]] == ["start-work", *names]
        assert (await client.get(url, params={"offset": 32}, headers=WINDOW)).status_code == 403
        assert (await client.get(url.replace(sid, _session()), params={"offset": 0}, headers=DESKTOP)).status_code == 404
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, "another-account")
        assert (await client.get(url, params={"offset": 0}, headers=DESKTOP)).status_code == 404
        assert (await client.get(metadata, headers=BEARER)).status_code == 404
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
        assert stored_ask(store).go_used_at == go_time
        assert events_after(db_uri=store.db_uri, after=0) == events
        agent = Agent(session_id=sid, launch_seq=first["launch_seq"], conversation=str(uuid4()))
        assert (await client.put(HOSTED_TAB_PATH.format(session_id=sid), headers=seq_headers(seq=agent.launch_seq),
                                 json=spawn_body(agent=agent))).status_code == 204
        started(store=store, agent=agent, work_item_id=store.work_item_id)
        await exited(client=client, agent=agent, quitting=True)
        refused = await relaunch(client=client, session_id=sid, intent="restore", seq=agent.launch_seq)
        assert (refused.status_code, refused.json()["detail"]) == (409, "skill_paging_required")
        restored = await relaunch(client=client, session_id=sid, intent="restore", seq=agent.launch_seq,
                                  headers={**seq_headers(seq=agent.launch_seq), "X-Cowork-Skill-Paging": "1"})
        assert restored.status_code == 200, restored.text
        assert restored.json()["plugin_skills_next"] == 32
        hosted_skill_runtime().cleanup(sid)
        for response in (await client.get(url, params={"offset": 0}, headers=DESKTOP),
                         await client.get(metadata, headers=BEARER)):
            assert (response.status_code, response.json()) == (409, {"detail": "skill_unavailable"})


async def test_a_tray_reopen_keeps_its_go_until_the_desktop_can_page_the_ended_writers_skills(store, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    async with _client() as client:
        agent, page_id, send = await proposed_send(client=client, store=store)
        names = ["start-work", *_wide_start_work()]
        recorded = await give_go(client=client, store=store, ask_id=send["reopen"]["ask_id"])
        assert recorded.status_code == 200, recorded.text
        request = dict(client=client, session_id=agent.session_id, seq=agent.launch_seq, send_id=send["send_id"])

        refused = await reopen_writer(**request)
        assert (refused.status_code, refused.json()) == (409, {"detail": "skill_paging_required"})
        (row,) = await listed_sends(client=client, page_id=page_id)
        assert row["reopen"]["go"] == "recorded"

        client.headers["X-Cowork-Skill-Paging"] = "1"
        reopened = await reopen_writer(**request)
        assert reopened.status_code == 200, reopened.text
        answer = reopened.json()
        assert answer["send"]["send_id"] == send["send_id"]
        launch = answer["launch"]
        assert [skill["name"] for skill in launch["plugin_skills"]] == names[:32]
        assert launch["plugin_skills_next"] == 32
        remaining = await client.get(FACTORY_SESSION_SKILL_FILES_PATH.format(session_id=agent.session_id),
                                     params={"offset": launch["plugin_skills_next"]},
                                     headers=seq_headers(seq=launch["launch_seq"]))
        assert remaining.status_code == 200, remaining.text
        assert [skill["name"] for skill in remaining.json()["skills"]] == names[32:]
        assert remaining.json()["next"] is None
        (row,) = await listed_sends(client=client, page_id=page_id)
        assert row["reopen"]["go"] == "used"


async def test_agent_page_shows_the_skills_the_last_process_actually_loaded(store, monkeypatch):
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    recorded_go(store)
    sid = _session()
    pins = FACTORY_SESSION_SKILLS_PATH.format(session_id=sid)
    url = HOSTED_TAB_PATH.format(session_id=sid)
    async with _client() as client:
        go = await check(client, session_id=sid)
        assert go.status_code == 200, go.text
        agent = Agent(session_id=sid, launch_seq=go.json()["launch_seq"], conversation=str(uuid4()))
        headers = seq_headers(seq=agent.launch_seq)
        body = spawn_body(agent=agent)
        first = await client.put(url, headers={**headers, PROJECT_SKILLS_OFF_HEADER: "1"}, json=body)
        assert first.status_code == 204, first.text
        # Delayed duplicate receipts cannot change what that process loaded.
        assert (await client.put(url, headers=headers, json=body)).status_code == 204
        assert (await client.get(pins, headers=BEARER)).json() == {"skills": []}
        started(store=store, agent=agent, work_item_id=store.work_item_id)
        await exited(client=client, agent=agent, quitting=True)
        again = await relaunch(client=client, session_id=sid, intent="restore", seq=agent.launch_seq)
        assert again.status_code == 200, again.text
        second = await client.put(url, headers=seq_headers(seq=again.json()["launch_seq"]), json=body)
        assert second.status_code == 204, second.text
        assert [s["name"] for s in (await client.get(pins, headers=BEARER)).json()["skills"]] == [
            "start-work", "findings-format", "work-item-format",
        ]


async def test_feature_build_reads_the_kind_mapping_and_resume_keeps_its_six_original_skills(
    api, body, factory_home, tmp_path, add_work_item_project_resources,
):
    add_work_item_project_resources(RepositoryResource(
        id="parser", name="parser", source_url="https://github.com/example/parser",
        local_path=str(make_repository(tmp_path, "parser")), default_branch="staging",
    ))
    root = SkillService(LOCAL_SCOPE).root
    for name, requires in {
        "feature": "findings-format", "build-lite": "git-hygiene, test-first", "git-hygiene": "commit-style",
        "test-first": "commit-style", "commit-style": "", "build-alt": "",
    }.items():
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        metadata = f'  cowork.requires: "{requires}"\n'
        if name == "build-lite":
            metadata += '  cowork.steps: "design: Design (stop)"\n'
        if name == "feature":
            metadata += '  cowork.builtin: "feature"\n  cowork.agents: "build: build-lite"\n'
        (folder / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {name}.\nmetadata:\n{metadata}---\nOriginal {name}.\n")
    params = dict(flow_agent="build", work_kind="feature", harness="claude_code", project_id=body["project_id"])
    expected = {"feature", "build-lite", "git-hygiene", "test-first", "commit-style", "findings-format"}
    async with api as client:
        _, sid, _ = await _build(client, body, factory_home)
        url = FACTORY_SESSION_SKILLS_PATH.format(session_id=sid)
        before = (await client.get(url, headers=BEARER)).json()
        assert {s["name"] for s in before["skills"]} == expected and len(before["skills"]) == 6
        document = root / "feature" / "SKILL.md"
        document.write_text(document.read_text().replace("build: build-lite", "build: build-alt"))
        preview = (await client.get(FACTORY_SKILL_DEPENDENCIES_PATH, params=params, headers=BEARER)).json()
        assert {s["name"] for s in preview["skills"]} == {"feature", "build-alt", "findings-format"}
        await _exit(client, sid, None, quitting=True)
        resumed = await _relaunch(client, factory_home, sid, "restore")
        assert resumed.status_code == 200, resumed.text
        answer = resumed.json()
        files = {entry["name"]: entry["markdown"] for entry in answer["plugin_skills"]}
        assert set(files) == expected
        assert "cowork-factory:git-hygiene, cowork-factory:test-first" in files["build-lite"]
        assert files["build-lite"].endswith("Original build-lite.\n")
        assert 'design ("Design", skill stop)' in answer["memory_md"]
        from cowork.factory.stage_steps import steps_for_session
        from cowork.factory.write_path import read_transaction

        with read_transaction(db_uri=factory_home.db_uri) as db:
            assert [step.id for step in steps_for_session(
                session=db, session_id=sid, flow_agent="build", work_kind="feature",
            )] == ["plan", "code", "design", "sign_off"]
        assert "Your job skill is cowork-factory:build-lite." in answer["memory_md"]
        assert "Your job skill is" not in answer["memory_without_plugin"]
        assert (await client.get(url, headers=BEARER)).json() == before
