"""Claude Code hand-offs on MindsHub after upgrading an owner's original Feature pick."""

import pytest

from cowork.factory.handoffs import HandoffError
from cowork.factory.kind_pick_contract import FACTORY_KIND_OF_WORK_PATH
from cowork.factory.model_menu import record_model_menu
from cowork.factory.records import read_session_record
from tests.factory import test_auto_mode, test_start_box, test_suggested_picks
from tests.factory.draft_pr_tool import offer_draft_pr
from tests.factory.test_auto_mode import MINDSHUB, _agent_done, _opened_on, _repository, _sign_off_ask
from tests.factory.test_coordinator_prepares import CLAUDE_LEVELS, _menu
from tests.factory.test_factory_lineage import _upgrade_store
from tests.factory.test_handoff_answers import (
    _answer, _branch_start, _launch_writer, _next_gates, _release, _start_item,
)
from tests.factory.test_launch_go import OWNER

api = test_start_box.api
body = test_start_box.body
work_settings_store = test_suggested_picks.work_settings_store
mindshub_signed_in = test_auto_mode.mindshub_signed_in

SONNET = "claude-sonnet-5-5"
NEXT_OPUS = "claude-opus-5-7"


@pytest.fixture(autouse=True)
def original_feature_pick(empty_factory_database, factory_home, factory_work_item_project):
    """Install the old shipped row before the Start box's api fixture runs migrations and seeds new kinds."""
    _upgrade_store(store=factory_home, revisions=("feac0d64feaf",))
    factory_home.execute(
        sql="INSERT INTO factory_kind_of_work_picks "
            "(id, owner_user_id, work_kind, harness, launch_mode, model, effort, ultracode, mode) "
            "VALUES ('original', ?, 'feature', 'claude_code', 'own_login', 'claude-opus-5-5', 'high', 0, 'manual')",
        parameters=(OWNER,),
    )
    factory_home.execute(
        sql="INSERT INTO factory_kind_of_work_seeds (owner_user_id, kinds) VALUES (?, ?)",
        parameters=(OWNER, '["feature"]'),
    )


@pytest.mark.parametrize(("release", "suggestion", "pin"), [
    ("claude-opus-5-6", {"recommended_effort": "max"}, None),
    (NEXT_OPUS, {"recommended_effort": "max"}, None),
    (NEXT_OPUS, {"recommended_effort": "max", "recommended_model": "claude-opus-5-5"}, None),
    (NEXT_OPUS, {"recommended_effort": "max"}, "claude-opus-5-5"),
], ids=["effort-only", "effort-only-after-release", "older-opus", "personal-pin"])
async def test_review_opens_and_launches_on_the_mindshub_release_after_build(
    api, body, factory_home, tmp_path, add_work_item_project_resources, monkeypatch, release, suggestion, pin,
):
    opus = pin or release
    assert factory_home.rows(
        sql="SELECT model, launch_mode FROM factory_kind_of_work_picks WHERE id = 'original'",
    ) == [("opus", "own_login")]
    _repository(tmp_path, add_work_item_project_resources)
    # Build hands off after sign-off when the draft PR tool is available.
    offer_draft_pr(monkeypatch, offered=True)
    async with api as client:
        if pin:
            settings = {**MINDSHUB, "harness": "claude_code", "mode": "manual", "model": pin}
            saved = await client.put(FACTORY_KIND_OF_WORK_PATH + "/feature", json=settings, headers=test_start_box.START)
            assert saved.status_code == 200, saved.text
        item_id, plan = await _start_item(client, {**body, "pick": MINDSHUB}, "feature")
        draft = _sign_off_ask(factory_home, item_id, plan)
        assert (await _answer(client, draft, "sign_off")).status_code == 200
        build_card, = _next_gates(factory_home.db_uri, item_id)
        # Deliberately start Build on a different family from the Feature row.
        started = await _branch_start(client, build_card, pick={**MINDSHUB, "model": SONNET})
        assert started.status_code == 200, started.text
        build = await _launch_writer(client, build_card)
        report = _sign_off_ask(factory_home, item_id, build)
        assert (await _answer(client, report, "sign_off")).status_code == 200

        menu = _menu({release: CLAUDE_LEVELS, SONNET: CLAUDE_LEVELS})
        record_model_menu(db_uri=factory_home.db_uri, owner=OWNER, menu=menu)
        _agent_done(factory_home, build, summary="Ready for Review.", next="review", **suggestion)
        review, = _next_gates(factory_home.db_uri, item_id)
        assert (review.proposal.flow_agent, review.proposal.suggested_by) == ("review", "build")
        assert review.proposal.model_alias == (None if pin else "opus")
        assert _opened_on(review) == {
            "harness": "claude_code", "launch_mode": "mindshub", "model": opus, "effort": "max", "ultracode": False,
        }
        started = await _answer(client, review, "start", pick=_opened_on(review))
        assert started.status_code == 200, started.text
        await _release(client, build)
        session_id = await _launch_writer(client, review)

    launch = read_session_record(db_uri=factory_home.db_uri, session_id=session_id).launch
    assert (launch.prefill_source, launch.prefill.model, launch.prefill.effort) == ("kind_of_work_table", opus, "high")
    assert (launch.recommended.model, launch.recommended.effort, launch.took) == (opus, "max", "recommendation")
    assert (launch.launched.model, launch.launched.effort, launch.launched.launch_mode) == (opus, "max", "mindshub")


@pytest.mark.parametrize("turn_off", [False, True])
async def test_unlisted_family_is_refused_but_a_later_removal_keeps_the_sign_off(
    api, body, factory_home, work_settings_store, mindshub_signed_in, turn_off,
):
    async with api as client:
        await test_auto_mode._own_picks(
            client, {**test_auto_mode.OWN_MINDSHUB, "model": "opus", "effort": "high"}, kind="feature",
        )
        item_id, plan = await _start_item(client, {**body, "pick": MINDSHUB}, "feature")
        await test_auto_mode._set_mode(client, item_id, "auto")
        menu = _menu({NEXT_OPUS: CLAUDE_LEVELS, SONNET: CLAUDE_LEVELS})
        record_model_menu(db_uri=factory_home.db_uri, owner=OWNER, menu=menu)
        with pytest.raises(HandoffError, match="invalid_argument") as refused:
            _sign_off_ask(factory_home, item_id, plan, recommended_model="claude-haiku-5-5")
        assert refused.value.hint and all(model in refused.value.hint for model in menu.ids)

        draft = _sign_off_ask(
            factory_home, item_id, plan, recommended_model="claude-sonnet-5-4", recommended_effort="max",
        )
        assert draft.handoff.then.next_pick.model == SONNET
        assert draft.handoff.then.next_pick.model_alias == "sonnet"
        if turn_off:
            await test_suggested_picks.put_work_settings(client, suggest_picks=False)
        record_model_menu(db_uri=factory_home.db_uri, owner=OWNER, menu=_menu({NEXT_OPUS: CLAUDE_LEVELS}))
        signed = await _answer(client, draft, "sign_off")
        assert signed.status_code == 200, signed.text

    build, = _next_gates(factory_home.db_uri, item_id)
    assert (build.proposal.flow_agent, build.proposal.suggested_by) == ("build", None)
    assert build.proposal.unavailable_suggested_model and build.auto is None
    assert build.proposal.model_alias == "opus"
    assert (build.proposal.model, build.proposal.effort, build.proposal.launch_mode) == (NEXT_OPUS, "high", "mindshub")


@pytest.mark.parametrize(("model", "effort", "took"), [
    (NEXT_OPUS, "high", "prefill"),
    ("claude-opus-5-5", "high", "own_pick"),
    (NEXT_OPUS, "low", "own_pick"),
])
async def test_a_menu_arriving_after_open_records_the_prefill_only_for_its_release_and_effort(
    api, body, factory_home, tmp_path, add_work_item_project_resources, model, effort, took,
):
    _repository(tmp_path, add_work_item_project_resources)
    async with api as client:
        item_id, plan = await _start_item(client, {**body, "pick": MINDSHUB}, "feature")
        draft = _sign_off_ask(factory_home, item_id, plan)
        assert (await _answer(client, draft, "sign_off")).status_code == 200
        card, = _next_gates(factory_home.db_uri, item_id)
        assert card.proposal.model == "opus"
        record_model_menu(db_uri=factory_home.db_uri, owner=OWNER, menu=_menu({NEXT_OPUS: CLAUDE_LEVELS}))
        result = await _branch_start(client, card, pick={**MINDSHUB, "model": model, "effort": effort})
        assert result.status_code == 200, result.text
        # A later catalog cannot change what the person saw when clicking Start.
        record_model_menu(db_uri=factory_home.db_uri, owner=OWNER, menu=_menu({"claude-opus-5-8": CLAUDE_LEVELS}))
        session_id = await _launch_writer(client, card)
    launch = read_session_record(db_uri=factory_home.db_uri, session_id=session_id).launch
    assert (launch.prefill.model, launch.launched.model, launch.took) == ("opus", model, took)
