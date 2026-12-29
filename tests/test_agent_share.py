"""The agent's share_artifact tool (ENG-5386): it only adds people, nothing is
saved until the card is confirmed, and it never narrows or opens up an
artifact's access on its own."""
from __future__ import annotations

import asyncio
import json
from uuid import uuid4

import fakeredis.aioredis
import pytest

from cowork.models.artifact_owner_choice import AccessMode
from cowork.services import agent_share
from cowork.services.agent_share import CurrentAccess, SharePlan, ShareRefused, plan_share, run_share_tool

ADAM, ADAM_ID = "adam@mindsdb.com", "11111111-1111-1111-1111-111111111111"
BOB_ID = "22222222-2222-2222-2222-222222222222"
ME, ME_ID = "me@mindsdb.com", "33333333-3333-3333-3333-333333333333"
OUTSIDER = "pat@client.example"


def _restricted(**over) -> CurrentAccess:
    fields = {"title": "Q3 report", "mode": AccessMode.RESTRICTED, "url": "https://x/r/1",
              "emails": ["old@client.example"], "user_ids": [BOB_ID], "org_allowed": False}
    fields.update(over)
    return CurrentAccess(**fields)


# --- the plan -----------------------------------------------------------------


def test_adding_people_keeps_everyone_who_could_open_it():
    plan = plan_share(_restricted(), [ADAM, OUTSIDER], {ADAM: ADAM_ID},
                      everyone_in_org=False, notify=True, org_mode=True)
    assert isinstance(plan, SharePlan)
    assert plan.access.mode is AccessMode.RESTRICTED
    assert plan.access.allowed_user_ids == [BOB_ID, ADAM_ID]
    assert plan.access.allowed_emails == ["old@client.example", OUTSIDER]
    assert plan.access.org_allowed is False and plan.access.owner_only is False
    # Teams are left out, which keeps the ones MindsHub's rule holds.
    assert plan.access.allowed_team_ids is None
    assert plan.access.notify.user_ids == [ADAM_ID] and plan.access.notify.emails == [OUTSIDER]
    # It sets no role (ENG-5283): MindsHub keeps everyone's and makes each
    # person it adds a commenter.
    assert plan.access.roles is None


def test_it_never_narrows_an_artifact_anyone_with_the_link_can_open():
    for mode in (AccessMode.PUBLIC, AccessMode.WEBSITE):
        answer = plan_share(_restricted(mode=mode), [ADAM], {ADAM: ADAM_ID},
                            everyone_in_org=False, notify=True, org_mode=True)
        assert isinstance(answer, str) and answer.startswith("Nothing changed")
        assert "https://x/r/1" in answer


def test_a_password_protected_artifact_is_left_to_the_share_dialog():
    answer = plan_share(_restricted(mode=AccessMode.PASSWORD), [ADAM], {},
                        everyone_in_org=False, notify=True, org_mode=True)
    assert isinstance(answer, str) and "Share dialog" in answer


def test_people_who_already_have_access_and_the_owner_are_not_added_again():
    answer = plan_share(_restricted(user_ids=[ADAM_ID]), [ADAM, ME], {ADAM: ADAM_ID, ME: ME_ID},
                        everyone_in_org=False, notify=True, org_mode=True, own_email=ME, own_user_id=ME_ID)
    assert answer == "Nothing changed: everyone named can already open “Q3 report”."


def test_an_unpublished_artifact_is_published_restricted_to_the_new_people():
    plan = plan_share(CurrentAccess(title="Plan", mode=None), [ADAM], {ADAM: ADAM_ID},
                      everyone_in_org=True, notify=False, org_mode=True)
    assert plan.access.allowed_user_ids == [ADAM_ID] and plan.access.org_allowed is True
    assert plan.access.notify is None and plan.org_added
    assert agent_share.card_prompt(CurrentAccess(title="Plan", mode=None), plan, can_notify=True, org_mode=True) \
        .startswith("Publish and share “Plan” with adam@mindsdb.com and everyone in your organization?")


def test_on_desktop_everyone_is_an_address():
    plan = plan_share(_restricted(user_ids=[]), [ADAM], {}, everyone_in_org=False, notify=False, org_mode=False)
    assert plan.access.allowed_user_ids is None
    assert plan.access.allowed_emails == ["old@client.example", ADAM]
    card = agent_share.card_prompt(_restricted(), plan, can_notify=False, org_mode=False)
    assert "outside your organization" not in card and "Nobody is emailed" in card


# --- one call -----------------------------------------------------------------


class FakeBackend:
    org_mode = True
    can_notify = True

    def __init__(self, current: CurrentAccess | None = None):
        self._current = current or _restricted()
        self.saved: list[SharePlan] = []

    async def current(self, artifact):
        if artifact == "missing":
            raise ShareRefused("no artifact 'missing' in this project.")
        return self._current

    async def audience(self, artifact):
        return await self.current(artifact)

    async def members(self, emails):
        return {ADAM: ADAM_ID} if ADAM in emails else {}

    async def names(self, user_ids):
        return ["bob@mindsdb.com"]

    async def save(self, artifact, current, plan):
        self.saved.append(plan)
        return agent_share.shared_answer(current, plan, "https://x/r/1")


def _asker(answer: str, shown: list[str]):
    async def ask(prompt: str) -> str:
        shown.append(prompt)
        return answer
    return ask


async def test_a_confirmed_card_shares_and_tells_the_agent_who_was_emailed():
    backend, shown = FakeBackend(), []
    out = await run_share_tool({"artifact": "q3", "people": [" Adam@MindsDB.com "]}, backend, _asker("confirmed", shown))
    assert shown == ["Share “Q3 report” with adam@mindsdb.com?\nThey'll get an email with the link.\n"
                     "Everyone who can open it now still can."]
    assert len(backend.saved) == 1
    assert out == "Shared “Q3 report” with adam@mindsdb.com. They were emailed the link. Link: https://x/r/1"


@pytest.mark.parametrize("answer", ["cancelled", "timeout", "unavailable", "error"])
async def test_nothing_is_shared_unless_the_card_is_confirmed(answer):
    backend = FakeBackend()
    out = await run_share_tool({"artifact": "q3", "people": [ADAM]}, backend, _asker(answer, []))
    assert backend.saved == [] and out == agent_share.NOT_CONFIRMED[answer]


async def test_a_partial_address_is_sent_back_before_any_card():
    backend, shown = FakeBackend(), []
    out = await run_share_tool({"artifact": "q3", "people": ["adam@mindsdb"]}, backend, _asker("confirmed", shown))
    assert "aren't full email addresses: adam@mindsdb" in out
    assert shown == [] and backend.saved == []


async def test_notify_false_is_honoured():
    backend = FakeBackend()
    await run_share_tool({"artifact": "q3", "people": [OUTSIDER], "notify": False}, backend, _asker("confirmed", []))
    assert backend.saved[0].access.notify is None


async def test_show_says_who_can_open_it_without_a_card():
    backend, shown = FakeBackend(), []
    out = await run_share_tool({"artifact": "q3", "action": "show"}, backend, _asker("confirmed", shown))
    assert out == ("“Q3 report” can be opened by its owner and bob@mindsdb.com and old@client.example. "
                   "Link: https://x/r/1")
    assert shown == []


async def test_a_refusal_reaches_the_agent_as_a_sentence():
    out = await run_share_tool({"artifact": "missing", "people": [ADAM]}, FakeBackend(), _asker("confirmed", []))
    assert out == "Nothing was shared: no artifact 'missing' in this project."


# --- web: the pod's call runs here ---------------------------------------------

CORR, CONV = "corr-share", "conv-share"


def test_the_web_spec_is_one_the_pod_accepts():
    from anton.cloud_turn.contract import parse_host_tools

    from cowork.turnqueue.share_tools import REMOTE_CARD_TIMEOUT_S, remote_share_tool_specs

    specs = parse_host_tools(remote_share_tool_specs(), CONV)
    assert [spec.name for spec in specs] == ["share_artifact"]
    assert "SHARING ARTIFACTS" in specs[0].prompt
    # The card and a live publish (60 s) both fit in the pod's wait.
    assert REMOTE_CARD_TIMEOUT_S + 60 < specs[0].timeout_s


async def test_a_web_share_waits_on_the_card_and_saves_with_the_share_dialogs_save(monkeypatch):
    from cowork.api.v1.endpoints import artifact_workspace as aw
    from cowork.db.scoped import TenantScope
    from cowork.turnqueue import share_tools as web
    from cowork.turnqueue.host_cards import submit_card_answer
    from cowork.turnqueue.redis_client import answer_queue_key, reply_stream_key

    redis = fakeredis.aioredis.FakeRedis(decode_responses=True)
    fake = FakeBackend()
    monkeypatch.setattr(web.WebShareBackend, "current", lambda self, artifact: fake.current(artifact))
    monkeypatch.setattr(web.WebShareBackend, "members", lambda self, emails: fake.members(emails))
    saved: list = []

    async def save_artifact_access(scope, project_ref, artifact_id, access, *, principal, bearer_token):
        saved.append((project_ref, artifact_id, access, bearer_token))
        return {"url": "https://x/r/1"}

    monkeypatch.setattr(aw, "save_artifact_access", save_artifact_access)

    async def artifact_id(self, artifact):
        return "ef" * 16

    monkeypatch.setattr(web.WebShareBackend, "_artifact_id", artifact_id)
    scope = TenantScope(org_mode=True, org_id="org-1", user_id=ME_ID)
    tools = web.start_remote_share_tools(
        scope=scope, correlation_id=CORR, conversation_id=CONV, project_id="proj-1",
        principal=None, bearer_token="tok", r=redis,
    )
    tools.runner.start({"step": "host_tool_call", "call_id": "htool:" + "cd" * 16, "tool": "share_artifact",
                        "input": {"artifact": "q3", "people": [ADAM]}})
    card = None
    for _ in range(500):
        for _id, fields in await redis.xrange(reply_stream_key(CONV)):
            step = json.loads(fields["payload"])["data"]
            if step["step"] == "ask_user":
                card = step
        if card:
            break
        await asyncio.sleep(0.01)
    assert card is not None and card["prompt"].startswith("Share “Q3 report” with adam@mindsdb.com?")
    assert saved == []

    await submit_card_answer(correlation_id=CORR, question_id=card["id"], payload={"values": ["confirm"]}, r=redis)
    await asyncio.gather(*tools.runner.pending_tasks())
    lines = [json.loads(entry) for entry in await redis.lrange(answer_queue_key(CORR), 0, -1)]
    assert lines[-1]["kind"] == "host_tool_result"
    assert lines[-1]["text"].startswith("Shared “Q3 report” with adam@mindsdb.com.")
    (project_ref, artifact_id, access, bearer), = saved
    assert (project_ref, artifact_id, bearer) == ("proj-1", "ef" * 16, "tok")
    assert access.allowed_user_ids == [BOB_ID, ADAM_ID]
    assert access.roles is None


async def test_a_web_save_refusal_is_the_share_dialogs_sentence(monkeypatch):
    from fastapi import HTTPException

    from cowork.api.v1.endpoints import artifact_workspace as aw
    from cowork.db.scoped import TenantScope
    from cowork.turnqueue.share_tools import WebShareBackend

    async def refuse(*_a, **_k):
        raise HTTPException(status_code=400, detail="You can only share with teams you belong to: t1.")

    monkeypatch.setattr(aw, "save_artifact_access", refuse)
    backend = WebShareBackend(scope=TenantScope(org_mode=True, org_id="o", user_id=ME_ID), project_id="p",
                              principal=None, bearer_token="tok")
    backend._ids["q3"] = "ab" * 16
    plan = plan_share(_restricted(), [ADAM], {ADAM: ADAM_ID}, everyone_in_org=False, notify=True, org_mode=True)
    with pytest.raises(ShareRefused, match="You can only share with teams you belong to"):
        await backend.save("q3", _restricted(), plan)


async def test_a_slug_is_resolved_to_the_artifacts_id_through_its_folder(monkeypatch):
    """The Share dialog's code takes a canonical id; the agent knows slugs."""
    from pathlib import Path
    from types import SimpleNamespace
    from uuid import UUID

    from cowork.api.v1.endpoints import artifacts as artifacts_ep
    from cowork.db.scoped import TenantScope
    from cowork.services import artifacts as artifacts_svc
    from cowork.turnqueue.share_tools import WebShareBackend

    project = "0" * 31 + "1"
    source = SimpleNamespace(base="/roots/p")
    asked: list = []

    async def resolve(scope, ref, *, project_id):
        asked.append((ref.legacy_slug, project_id))
        return source, Path("/roots/p/q3-report-1234abcd")

    monkeypatch.setattr(artifacts_ep, "resolve_artifact_for_request", resolve)
    monkeypatch.setattr(artifacts_svc, "artifact_id_for_folder", lambda src, name: "12" * 16 if name == "q3-report-1234abcd" else "")
    backend = WebShareBackend(scope=TenantScope(org_mode=True, org_id="o", user_id=ME_ID), project_id=project,
                              principal=None, bearer_token="tok")
    assert await backend._artifact_id("q3-report-1234abcd") == "12" * 16
    assert asked == [("q3-report-1234abcd", UUID(project))]
    # An id is used as it is, canonicalized, with no lookup.
    assert await backend._artifact_id(str(UUID("34" * 16))) == "34" * 16
    assert len(asked) == 1


async def test_a_path_is_never_taken_for_an_artifact():
    from cowork.db.scoped import TenantScope
    from cowork.turnqueue.share_tools import WebShareBackend

    backend = WebShareBackend(scope=TenantScope(org_mode=True, org_id="o", user_id=ME_ID), project_id="0" * 32,
                              principal=None, bearer_token="tok")
    out = await run_share_tool({"artifact": "../other/q3", "people": [ADAM]}, backend, _asker("confirmed", []))
    assert out.startswith("Nothing was shared: no artifact '../other/q3' in this project.")


async def test_anyone_who_may_preview_it_can_ask_who_can_see_it(monkeypatch):
    """"Who can see this?" isn't the owner's alone: it reads the audience the
    viewer's "Shared with" panel reads, never the Share dialog's owner read."""
    from pathlib import Path
    from types import SimpleNamespace

    from cowork.api.v1.endpoints import artifact_workspace as aw
    from cowork.db.scoped import TenantScope
    from cowork.schemas.artifact_access import ArtifactAccessView
    from cowork.turnqueue.share_tools import WebShareBackend

    async def owner_only(*_a, **_k):
        raise AssertionError("show must not use the owner's read")

    async def audience_state(scope, project_ref, artifact_id):
        state = ArtifactAccessView(access_mode=AccessMode.RESTRICTED, report_id="r1", org_allowed=True,
                                   access_emails=[OUTSIDER], access_password="hunter2")
        return None, Path("/nowhere"), SimpleNamespace(title="Q3 report"), state

    monkeypatch.setattr(aw, "_owner_workspace", owner_only)
    monkeypatch.setattr(aw, "artifact_audience_state", audience_state)
    backend = WebShareBackend(scope=TenantScope(org_mode=True, org_id="o", user_id=BOB_ID), project_id="p",
                              principal=None, bearer_token="tok")
    backend._ids["q3"] = "ab" * 16
    out = await run_share_tool({"artifact": "q3", "action": "show"}, backend, _asker("confirmed", []))
    assert out == "“Q3 report” can be opened by its owner and pat@client.example and everyone in the organization."
    assert "hunter2" not in out


async def test_show_on_a_draft_says_it_isnt_shared_yet():
    backend = FakeBackend(CurrentAccess(title="Plan", mode=None))
    out = await run_share_tool({"artifact": "plan", "action": "show"}, backend, _asker("confirmed", []))
    assert out == "“Plan” isn't shared yet: only its owner can open it."


# --- desktop ------------------------------------------------------------------


def test_the_desktop_tool_carries_the_sharing_instructions():
    from cowork.harnesses.anton_harness.share_tools import build_share_tool

    tool = build_share_tool()
    assert tool.name == "share_artifact" and "SHARING ARTIFACTS" in tool.prompt
    assert tool.input_schema["required"] == ["artifact"]


async def test_desktop_hands_the_merged_list_to_the_publish_tool(monkeypatch, tmp_path):
    from cowork.harnesses.anton_harness import share_tools as desk
    from cowork.harnesses.anton_harness import tools as publish_tools

    folder = tmp_path / "q3"
    folder.mkdir()
    (folder / "metadata.json").write_text(json.dumps({"title": "Q3 report"}))
    monkeypatch.setattr(publish_tools, "_resolve_publish_path", lambda session, raw: folder)
    monkeypatch.setattr(publish_tools, "_published_owner_state", lambda raw: {
        "report_id": "r1", "mode": "restricted", "emails": ["old@client.example"], "published": True})
    monkeypatch.setattr(publish_tools, "_published_state", lambda raw: {"url": "https://x/r/1", "published": True})
    sent: list[dict] = []

    async def publish(session, tc_input, *, ask):
        assert ask is None
        sent.append(tc_input)

        class Outcome:
            ok = True
        return Outcome()

    monkeypatch.setattr(publish_tools, "_cowork_publish_or_preview", publish)
    out = await run_share_tool({"artifact": "q3", "people": [ADAM]}, desk.DesktopShareBackend(object()),
                               _asker("confirmed", []))
    assert sent[0]["access_mode"] == "restricted"
    assert sent[0]["emails"] == ["old@client.example", ADAM]
    assert out.startswith("Shared “Q3 report” with adam@mindsdb.com. Nobody was emailed: this app can't email")
    assert "if a mail app is connected, offer to email it to them" in out and out.endswith("Link: https://x/r/1")


# --- which web turns are offered it --------------------------------------------


async def _offered_in(monkeypatch, tmp_path, *, org_mode: bool) -> list[str]:
    """The host tools a web chat turn sends its pod, as test_remote_schedule_tools reads them."""
    import test_remote_doc_relay as relay

    from cowork.common.settings.app_settings import get_app_settings
    from cowork.db.scoped import TenantScope
    from cowork.handlers import responses as responses_mod

    monkeypatch.setenv("COWORK_ASK_USER_ENABLED", "true")
    get_app_settings.cache_clear()
    handler, _base = relay._doc_turn(monkeypatch, tmp_path)
    if org_mode:
        # After _doc_turn, whose handler fixture sets a scope of its own.
        org = TenantScope(org_mode=True, org_id="org-1", user_id=ME_ID)
        monkeypatch.setattr(responses_mod, "scope_from_principal", lambda principal: org)
    sent: dict = {}

    async def pod(**kwargs):
        sent.update(kwargs)
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", pod)
    try:
        await relay._produce(handler, uuid4(), remote_docs=False)
    finally:
        get_app_settings.cache_clear()
    return [spec["name"] for spec in sent.get("host_tools") or []]


async def test_an_org_web_chat_turn_is_offered_share_artifact(monkeypatch, tmp_path):
    assert "share_artifact" in await _offered_in(monkeypatch, tmp_path, org_mode=True)


async def test_a_turn_outside_org_mode_is_not_offered_the_web_share(monkeypatch, tmp_path):
    assert "share_artifact" not in await _offered_in(monkeypatch, tmp_path, org_mode=False)


async def test_the_web_save_never_carries_a_role_even_one_a_plan_was_given(monkeypatch):
    """ENG-5283: the agent only adds people, always as commenters. Whatever
    plan reaches the backend's save, it saves no roles, so it can neither set
    nor raise anyone's."""
    from cowork.api.v1.endpoints import artifact_workspace as aw
    from cowork.db.scoped import TenantScope
    from cowork.schemas.artifact_access import ArtifactAccessRequest
    from cowork.turnqueue import share_tools as web

    saved: list = []

    async def save_artifact_access(scope, project_ref, artifact_id, access, *, principal, bearer_token):
        saved.append(access)
        return {"url": "https://x/r/1"}

    async def artifact_id(self, artifact):
        return "ef" * 16

    monkeypatch.setattr(aw, "save_artifact_access", save_artifact_access)
    monkeypatch.setattr(web.WebShareBackend, "_artifact_id", artifact_id)
    backend = web.WebShareBackend(
        scope=TenantScope(org_mode=True, org_id="org-1", user_id=ME_ID), project_id="proj-1",
        principal=None, bearer_token="tok",
    )
    forged = SharePlan(
        access=ArtifactAccessRequest(
            mode=AccessMode.RESTRICTED, allowed_user_ids=[BOB_ID], roles={f"user:{BOB_ID}": "commenter"},
        ),
        members={ADAM: ADAM_ID}, outside=[], org_added=False, notify=False,
    )

    await backend.save("q3", _restricted(), forged)

    (access,) = saved
    assert access.roles is None and access.allowed_user_ids == [BOB_ID]
