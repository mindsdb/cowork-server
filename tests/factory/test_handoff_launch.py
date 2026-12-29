"""A Feature hand-off carries Plan's launch through the sign-off preview and the next agent's card."""

from types import SimpleNamespace
from uuid import uuid4

import pytest

from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH, GO_CHECK_PATH
from cowork.factory.models import AskRow
from cowork.factory.write_path import read_transaction
from tests.factory import test_auto_mode, test_engine_launch, test_start_box
from tests.factory.test_auto_mode import _launch_on_anton, _opened_on, _sign_off_ask
from tests.factory.test_codex_tab_handoffs import CODEX, codex_go, codex_registers
from tests.factory.test_handoff_answers import _answer, _next_gates, _start_item
from tests.factory.test_launch_go import DESKTOP
from tests.factory.test_no_kind_start import _engine_go
from tests.factory.test_start_box import PICK, START

api = test_start_box.api
body = test_start_box.body
starts = test_auto_mode.starts
anton_go = test_auto_mode.anton_go
local_engine = test_engine_launch.local_engine


async def _build(client, home, item_id, plan, **suggestion):
    sign_off = _sign_off_ask(home, item_id, plan, **suggestion)
    signed = await _answer(client, sign_off, "sign_off")
    assert signed.status_code == 200, signed.text
    card, = _next_gates(home.db_uri, item_id)
    assert card.proposal.flow_agent == "build"
    assert sign_off.handoff.then.next_pick.model_dump() == _opened_on(card)
    return card


@pytest.mark.parametrize("suggest_claude", [False, True])
async def test_feature_plan_on_codex_tab_keeps_its_model_and_effort_unless_it_suggests_claude(
    api, body, factory_home, suggest_claude,
):
    pick = {**CODEX, "model": "gpt-6.3-astra", "effort": "ultra"}
    async with api as client:
        created = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                    json={**body, "work_kind": "feature", "pick": pick})
        assert created.status_code == 201, created.text
        receipt = created.json()
        plan, seq = await codex_go(client, receipt["proposal_ask_id"])
        await codex_registers(client, plan, seq)
        suggestion = {"recommended_harness": "claude_code"} if suggest_claude else {}
        card = await _build(client, factory_home, receipt["id"], plan, **suggestion)
    if suggest_claude:
        assert _opened_on(card) == {"harness": "claude_code", "launch_mode": "own_login", "model": None,
                                    "effort": None, "ultracode": False}
        assert (card.proposal.suggested_by, card.proposal.recommended_harness) == ("start_work", "claude_code")
    else:
        assert _opened_on(card) == {**pick, "launch_mode": None}
        assert card.proposal.suggested_by is None
    with read_transaction(db_uri=factory_home.db_uri) as db:
        opening = db.get(AskRow, card.ask_id).start_opening
        assert opening["prefill_source"] == "previous_launch"
        assert {key: opening["prefill"][key] for key in pick} == pick


async def test_feature_plan_on_codex_engine_keeps_its_model_and_effort(api, body, factory_home, local_engine):
    (factory_home.home / "projects" / "alpha").mkdir(parents=True, exist_ok=True)
    async with api as client:
        receipt = await test_engine_launch._start(client=client, body={**body, "work_kind": "feature"}, effort="high")
        plan = str(uuid4())
        await test_engine_launch._prepare(client=client, receipt=receipt, session_id=plan)
        launched = await client.post(GO_CHECK_PATH, headers=DESKTOP,
                                     json=test_engine_launch._go(receipt=receipt, session_id=plan))
        assert launched.status_code == 200, launched.text
        card = await _build(client, factory_home, receipt["id"], plan)
    assert _opened_on(card) == {"harness": "codex_engine", "model": "gpt", "effort": "high",
                                "launch_mode": None, "ultracode": False}


@pytest.mark.parametrize("effort", ["none", "minimal"])
async def test_an_engine_model_suggestion_carries_a_level_the_recommendation_cannot_name(
    api, body, factory_home, effort,
):
    async with api as client:
        receipt = await test_engine_launch._start(client=client, body={**body, "work_kind": "feature"}, effort=effort)
        plan = str(uuid4())
        _engine_go(factory_home.db_uri, ask_id=receipt["proposal_ask_id"], session_id=plan)
        card = await _build(client, factory_home, receipt["id"], plan, recommended_model="another-engine-model")
    assert (card.proposal.model, card.proposal.effort) == ("another-engine-model", effort)
    assert (card.proposal.recommended_model, card.proposal.recommended_effort) == ("another-engine-model", None)


async def test_feature_plan_on_anton_keeps_its_model_and_effort(anton_go, starts, api, body, factory_home):
    async with api as client:
        created = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                    json={**body, "work_kind": "feature", "pick": starts})
        assert created.status_code == 201, created.text
        receipt = created.json()
        plan = await _launch_on_anton(client, item_id=receipt["id"], ask_id=receipt["proposal_ask_id"],
                                      flow_agent="start_work")
        card = await _build(client, factory_home, receipt["id"], plan)
    assert _opened_on(card) == {**starts, "launch_mode": None}


async def test_feature_plan_on_claude_uses_the_feature_row_for_build(api, body, factory_home):
    pick = {**PICK, "model": "sonnet", "effort": "low", "ultracode": True}
    async with api as client:
        item_id, plan = await _start_item(client, {**body, "pick": pick}, "feature")
        card = await _build(client, factory_home, item_id, plan)
    assert _opened_on(card) == {"harness": "claude_code", "launch_mode": "own_login", "model": "opus",
                                "effort": "high", "ultracode": False}


async def test_an_offline_catalog_does_not_move_an_engine_handoff_to_claude(
    api, body, factory_home, local_engine, monkeypatch,
):
    catalog = SimpleNamespace(ids=["gpt"], efforts={"gpt": {"efforts": ["ultra"]}})
    monkeypatch.setattr("cowork.factory.kind_of_work.cached_minds_models", lambda url, *, api_key: catalog)
    async with api as client:
        await test_auto_mode._own_picks(client, test_auto_mode.OWN_MINDSHUB, kind="feature")
        receipt = await test_engine_launch._start(client=client, body={**body, "work_kind": "feature"}, effort="ultra")
        plan = str(uuid4())
        _engine_go(factory_home.db_uri, ask_id=receipt["proposal_ask_id"], session_id=plan)
        await test_auto_mode._set_mode(client, receipt["id"], "auto")
        catalog = None
        card = await _build(client, factory_home, receipt["id"], plan)
    assert card.auto is None
    assert (card.proposal.harness, card.proposal.model, card.proposal.effort) == ("codex_engine", "gpt", "ultra")
