"""A Feature hand-off carries Plan's launch through the sign-off preview and the next agent's card."""

import logging
from types import SimpleNamespace
from uuid import uuid4

import pytest

from cowork.common.encryption import UnopenableSettingError
from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH, GO_CHECK_PATH
from cowork.factory.handoffs import HandoffError
from cowork.factory.model_menu import record_model_menu
from cowork.factory.models import AskRow
from cowork.factory.records import read_session_record
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import read_transaction
from cowork.services.settings import SettingService
from tests.factory import test_auto_mode, test_engine_launch, test_start_box
from tests.factory.test_auto_mode import MINDSHUB, _launch_on_anton, _opened_on, _repository, _send_auto, _sign_off_ask
from tests.factory.test_codex_tab_handoffs import CODEX, codex_go, codex_registers
from tests.factory.test_coordinator_prepares import CLAUDE_LEVELS, _menu
from tests.factory.test_handoff_answers import _answer, _branch_start, _next_gates, _start_item
from tests.factory.test_launch_go import DESKTOP, OWNER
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
    opened = _opened_on(card)
    if card.proposal.model_alias:
        opened["model_alias"] = card.proposal.model_alias
    assert sign_off.handoff.then.next_pick.model_dump() == opened
    return card


@pytest.mark.parametrize("suggestion", [
    {}, {"recommended_harness": "claude_code"},
    {"recommended_harness": "claude_code", "recommended_model": "claude-sonnet-5-5"},
])
async def test_feature_plan_on_codex_tab_keeps_its_model_and_effort_unless_it_suggests_claude(
    api, body, factory_home, suggestion,
):
    pick = {**CODEX, "model": "gpt-6.3-astra", "effort": "ultra"}
    async with api as client:
        created = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START,
                                    json={**body, "work_kind": "feature", "pick": pick})
        assert created.status_code == 201, created.text
        receipt = created.json()
        plan, seq = await codex_go(client, receipt["proposal_ask_id"])
        await codex_registers(client, plan, seq)
        card = await _build(client, factory_home, receipt["id"], plan, **suggestion)
    if suggestion:
        model = "sonnet" if "recommended_model" in suggestion else None
        assert _opened_on(card) == {"harness": "claude_code", "launch_mode": "own_login", "model": model,
                                    "effort": None, "ultracode": False}
        assert (card.proposal.suggested_by, card.proposal.recommended_harness) == ("start_work", "claude_code")
        assert (card.proposal.recommended_model, card.proposal.recommended_effort) == (model, None)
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
@pytest.mark.parametrize("edited", [False, True])
async def test_an_engine_model_suggestion_records_the_level_inherited_from_plan(
    api, body, factory_home, effort, edited, tmp_path, add_work_item_project_resources,
):
    _repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        receipt = await test_engine_launch._start(client=client, body={**body, "work_kind": "feature"}, effort=effort)
        plan = str(uuid4())
        _engine_go(factory_home.db_uri, ask_id=receipt["proposal_ask_id"], session_id=plan)
        card = await _build(client, factory_home, receipt["id"], plan, recommended_model="another-engine-model")
        assert (card.proposal.model, card.proposal.effort) == ("another-engine-model", effort)
        selected = "high" if edited else effort
        pick = {**_opened_on(card), "effort": selected, "engine_permission_mode": card.permission.engine_mode.value}
        started = await _branch_start(client, card, pick=pick)
        assert started.status_code == 200, started.text
        build = str(uuid4())
        _engine_go(factory_home.db_uri, ask_id=card.ask_id, session_id=build)
    launch = read_session_record(db_uri=factory_home.db_uri, session_id=build).launch
    assert (launch.launched.effort, launch.took) == (selected, "own_pick" if edited else "recommendation")
    assert (card.proposal.recommended_model, card.proposal.recommended_effort) == ("another-engine-model", effort)
    assert (launch.recommended.model, launch.recommended.effort) == ("another-engine-model", effort)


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


async def test_an_unreadable_engine_setting_holds_auto_and_keeps_the_inbox_visible(
    api, body, factory_home, tmp_path, add_work_item_project_resources, monkeypatch, caplog,
):
    _repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        await test_auto_mode._own_picks(client, test_auto_mode.OWN_MINDSHUB, kind="feature")
        receipt = await test_engine_launch._start(client=client, body={**body, "work_kind": "feature"}, effort="high")
        plan = str(uuid4())
        _engine_go(factory_home.db_uri, ask_id=receipt["proposal_ask_id"], session_id=plan)
        await test_auto_mode._set_mode(client, receipt["id"], "auto")
        card = await _build(client, factory_home, receipt["id"], plan)
        assert card.auto and card.auto.decision == "start"
        other, first = await _start_item(client, {**body, "request_id": str(uuid4())}, "general")
        unrelated = _sign_off_ask(factory_home, other, first)

        class UnreadableSettings(SettingService):
            def load(self):
                assert self.session.in_nested_transaction()
                raise UnopenableSettingError(key="anthropic_api_key")

        with monkeypatch.context() as patch, caplog.at_level(logging.WARNING, logger="cowork.factory.auto_mode"):
            patch.setattr("cowork.factory.kind_of_work.SettingService", UnreadableSettings)
            asks = {ask.ask_id: ask for ask in read_factory_state(db_uri=factory_home.db_uri).open_asks}
            assert asks[card.ask_id].auto is None and unrelated.ask_id in asks
            declined = await _send_auto(client, card)
            assert (declined.status_code, declined.json()) == (409, {"error": "auto_declined"})
            assert test_auto_mode._card(factory_home, card.ask_id).state == "open"
        assert any(getattr(record, "error_type", None) == "UnopenableSettingError" for record in caplog.records)
        assert test_auto_mode._card(factory_home, card.ask_id).auto == card.auto


@pytest.mark.parametrize(("personal", "levels", "effort", "ultracode"), [
    (True, CLAUDE_LEVELS, None, False),
    (False, [], None, False),
    (False, ["high"], "high", False),
    (False, CLAUDE_LEVELS, "high", True),
])
async def test_a_suggested_claude_family_keeps_only_effort_and_ultracode_the_destination_offers(
    api, body, factory_home, tmp_path, add_work_item_project_resources, personal, levels, effort, ultracode,
):
    _repository(tmp_path, add_work_item_project_resources)
    release = "claude-haiku-5-6"
    menu = _menu({"claude-opus-5-6": CLAUDE_LEVELS, release: levels})
    record_model_menu(db_uri=factory_home.db_uri, owner=OWNER, menu=menu)
    mode = "own_login" if personal else "mindshub"
    row = {**test_auto_mode.OWN_MINDSHUB, "launch_mode": mode, "model": "opus", "effort": "high", "ultracode": True}
    async with api as client:
        await test_auto_mode._own_picks(client, row, kind="feature")
        item, plan = await _start_item(client, {**body, "pick": PICK if personal else MINDSHUB}, "feature")
        await test_auto_mode._set_mode(client, item, "auto")
        if personal:
            with pytest.raises(HandoffError, match="invalid_argument") as refused:
                _sign_off_ask(factory_home, item, plan, recommended_model=release, recommended_effort="high")
            assert "recommended_effort" in refused.value.hint
        card = await _build(client, factory_home, item, plan, recommended_model="claude-haiku-5-5")
        assert (card.auto is None) == personal
        assert _opened_on(card) == {"harness": "claude_code", "launch_mode": mode, "model": "haiku" if personal else release,
                                    "effort": effort, "ultracode": ultracode}
        assert (card.proposal.recommended_effort, card.proposal.recommended_ultracode) == (effort, ultracode)
        if personal:
            result = await _branch_start(client, card, pick=_opened_on(card))
        else:
            result = await _send_auto(client, card)
        assert result.status_code == 200, result.text
    with read_transaction(db_uri=factory_home.db_uri) as db:
        go = db.get(AskRow, card.ask_id).go_pick
    assert (go["model"], go["effort"], go["ultracode"]) == (card.proposal.model, effort, ultracode)


async def test_a_limited_claude_release_clears_high_and_keeps_the_personal_auto_hold(
    api, body, factory_home,
):
    release = "claude-opus-5-7"
    record_model_menu(db_uri=factory_home.db_uri, owner=OWNER, menu=_menu({release: ["low"]}))
    async with api as client:
        item, plan = await _start_item(client, {**body, "pick": MINDSHUB}, "feature")
        await test_auto_mode._set_mode(client, item, "auto")
        card = await _build(client, factory_home, item, plan)
    assert (card.proposal.model_alias, card.proposal.model, card.proposal.effort) == ("opus", release, None)
    assert (card.auto, card.auto_start_hold) == (None, "kind_own_login")


@pytest.mark.parametrize(("field", "value"), [("recommended_effort", "high"), ("recommended_ultracode", True)])
async def test_an_unsupported_claude_suggestion_has_a_hint_and_drops_out_if_already_signed(
    api, body, factory_home, field, value,
):
    release = "claude-sonnet-5-6"

    def offer(levels):
        record_model_menu(db_uri=factory_home.db_uri, owner=OWNER, menu=_menu({release: levels}))

    async with api as client:
        item, plan = await _start_item(client, {**body, "pick": MINDSHUB}, "feature")
        suggestion = {"recommended_model": "sonnet", field: value}
        offer(["low"])
        with pytest.raises(HandoffError, match="invalid_argument") as refused:
            _sign_off_ask(factory_home, item, plan, **suggestion)
        assert field in refused.value.hint
        offer(CLAUDE_LEVELS)
        report = _sign_off_ask(factory_home, item, plan, **suggestion)
        offer(["low"])
        signed = await _answer(client, report, "sign_off")
        assert signed.status_code == 200, signed.text
    build, = _next_gates(factory_home.db_uri, item)
    assert build.proposal.suggested_by is None and build.proposal.unavailable_suggested_model
