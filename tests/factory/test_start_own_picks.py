"""The picks the user made in the Start box, kept on Plan's card while the project's coordinator prepares the work:
the card opens on them, a change of kind and a failed launch keep them, and a pick the user left alone follows the
kind's row."""

from uuid import uuid4

import pytest

from cowork.factory.contract import FACTORY_WORK_ITEMS_PATH
from cowork.factory.launches import fail_launch
from cowork.factory.model_menu import record_model_menu
from cowork.factory.models import AskRow, KindOfWorkRow
from cowork.factory.records import read_session_record
from cowork.factory.snapshot import read_factory_state
from cowork.factory.start_box import FactoryStartRequest
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory import test_start_box
from tests.factory.test_codex_tab import codex_check
from tests.factory.test_coordinator_prepares import (
    CLAUDE_LEVELS, GPT, HAIKU, OPUS, SONNET, _launch_coordinator, _menu, _opening, _suggest,
)
from tests.factory.test_launch_go import OWNER, check
from tests.factory.test_start_box import START

api = test_start_box.api
body = test_start_box.body

HARNESS = {"harness": True, "model": False, "effort": False}
MODEL = {"harness": True, "model": True, "effort": False}
EFFORT = {"harness": False, "model": False, "effort": True}
EVERY = {"harness": True, "model": True, "effort": True}
CODEX = {"harness": "codex_tab", "model": None, "effort": None, "ultracode": False}
#: The model a Codex tab recommends.
CODEX_SOL = "gpt-6.1-sol"


def _card(home, receipt: dict):
    card, = (ask for ask in read_factory_state(db_uri=home.db_uri).open_asks if ask.ask_id == receipt["proposal_ask_id"])
    return card


def _picks(proposal) -> tuple:
    return proposal.harness, proposal.launch_mode, proposal.model, proposal.effort, proposal.ultracode


def _codex_row(home, project_id: str, kind: str = "docs", **fields) -> None:
    with write_transaction(db_uri=home.db_uri) as session:
        session.add(KindOfWorkRow(**{
            "id": f"{kind}-on-codex", "owner_user_id": OWNER, "project_id": project_id, "work_kind": kind,
            "harness": "codex_tab", "model": GPT, "effort": "high", "ultracode": False, "mode": "manual", **fields,
        }))


async def _prepared(client, body: dict, *, kind: str | None = None, pick: dict, own: dict | None,
                    opening_harness: str = "claude_code") -> dict:
    """A Start the coordinator prepares, on the opening the box read and the picks it showed."""
    opening = await _opening(client, body["project_id"], kind, harness=opening_harness)
    posted = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={
        **body, "work_kind": kind, "opening": opening, "pick": pick, "coordinator_prepares": True,
        **({"own_picks": own} if own else {}),
    })
    assert posted.status_code == 201, posted.text
    return posted.json()


async def _set_kind(client, receipt: dict, kind: str) -> None:
    patched = await client.patch(f"{FACTORY_WORK_ITEMS_PATH}/{receipt['id']}", headers=START, json={"work_kind": kind})
    assert patched.status_code == 200, patched.text


async def _answer(client, card, pick: dict) -> None:
    started = await client.post(f"/api/v1/factory/asks/{card.ask_id}/answer", headers=START, json={
        "decision": "start", "opened_seq": card.opened_seq, "memory_level": None, "pick": pick,
    })
    assert started.status_code == 200, started.text


async def test_codex_picked_in_the_start_box_opens_the_card_and_one_start_runs_codex(api, body, factory_home):
    """The ticket's case: Codex on the user's sign-in, no kind, and a coordinator that then suggests one. The kind the
    card's Start saves reopens the card on Codex too, and that Start's go launches Codex."""
    _launch_coordinator(factory_home.db_uri, body["project_id"])
    async with api as client:
        receipt = await _prepared(client, body, pick=CODEX, own=HARNESS, opening_harness="codex_tab")
        card = _card(factory_home, receipt)
        assert _picks(card.proposal) == ("codex_tab", None, None, None, False)
        assert card.proposal.own_picks.model_dump() == HARNESS
        _suggest(factory_home, body["project_id"], receipt["id"], work_kind="small_fix", depth="lean")
        await _set_kind(client, receipt, "small_fix")
        reopened = _card(factory_home, receipt)
        assert (reopened.launch_failure_reason, reopened.proposal.work_kind) == ("work_kind_changed", "small_fix")
        assert (reopened.proposal.harness, reopened.proposal.own_picks.model_dump()) == ("codex_tab", HARNESS)
        # Small fix has no row on Codex, so the card reopens on Codex's recommendation, and the suggestion lays
        # Lean's effort over it.
        assert (reopened.proposal.model, reopened.proposal.effort) == (CODEX_SOL, "medium")
        # The line names the agent's skills as Codex loads them.
        assert reopened.proposal.start_line == reopened.proposal.start_line_heads["codex_tab"]
        await _answer(client, reopened, {**CODEX, "model": CODEX_SOL, "effort": "low"})
        session_id = str(uuid4())
        launch = await codex_check(client, session_id=session_id, ask_id=receipt["proposal_ask_id"])
        assert launch.status_code == 200, launch.text
    record = read_session_record(db_uri=factory_home.db_uri, session_id=session_id)
    assert record.launch.launched.harness == "codex_tab"
    # The suggestion was read over Codex's own opening, as the card showed it, so this start took it.
    assert (record.launch.recommended.model_dump(), record.launch.took) == (
        {"model": CODEX_SOL, "effort": "low"}, "recommendation",
    )


@pytest.mark.parametrize(("case", "own", "pick", "kind", "expected", "kept"), [
    # Small fix's row is Claude Code on Sonnet 5.5 at medium. The project's Docs row is a Codex tab on GPT at high,
    # over the user's own Docs row, Claude Code at low, which a pick of Claude Code reads.
    ("the model stays, the effort follows the row", MODEL, {"model": OPUS, "effort": None, "ultracode": False},
     "small_fix", ("claude_code", "own_login", OPUS, "medium", False), MODEL),
    ("a model keeps its harness where the kind's row runs another", MODEL, {"model": HAIKU, "effort": None, "ultracode": False},
     "docs", ("claude_code", "own_login", HAIKU, "low", False), MODEL),
    ("the effort stays, the model follows the row", EFFORT, {"model": None, "effort": "max", "ultracode": False},
     "small_fix", ("claude_code", "own_login", SONNET, "max", False), EFFORT),
    ("the effort moves to a harness that offers it", EFFORT, {"model": None, "effort": "xhigh", "ultracode": False},
     "docs", ("codex_tab", None, GPT, "xhigh", False), EFFORT),
    ("Ultracode stays on Claude Code", EFFORT, {"model": None, "effort": "xhigh", "ultracode": True},
     "small_fix", ("claude_code", "own_login", SONNET, "xhigh", True), EFFORT),
    ("only Ultracode goes where the harness has none", EFFORT, {"model": None, "effort": "xhigh", "ultracode": True},
     "docs", ("codex_tab", None, GPT, "xhigh", False), EFFORT),
    ("an effort the new row's harness lacks goes", EFFORT, {**CODEX, "effort": "ultra"},
     "small_fix", ("claude_code", "own_login", SONNET, "medium", False), None),
    ("the sign-in stays", HARNESS, {"launch_mode": "mindshub", "model": None, "effort": None, "ultracode": False},
     "small_fix", ("claude_code", "mindshub", SONNET, "medium", False), HARNESS),
    ("Codex's own row fills what the user left", HARNESS, CODEX,
     "docs", ("codex_tab", None, GPT, "high", False), HARNESS),
    # Negative: with no pick of the user's, the card follows the kind's row alone.
    ("no pick follows the row", None, {"model": None, "effort": None, "ultracode": False},
     "docs", ("codex_tab", None, GPT, "high", False), None),
])
async def test_a_change_of_kind_keeps_only_the_picks_the_user_made(
    api, body, factory_home, case, own, pick, kind, expected, kept,
):
    _launch_coordinator(factory_home.db_uri, body["project_id"])
    _codex_row(factory_home, body["project_id"])
    async with api as client:
        receipt = await _prepared(client, body, pick=pick, own=own, opening_harness=pick.get("harness", "claude_code"))
        await _set_kind(client, receipt, kind)
    proposal = _card(factory_home, receipt).proposal
    assert _picks(proposal) == expected
    assert (proposal.own_picks and proposal.own_picks.model_dump()) == kept


async def test_the_card_opens_on_every_pick_the_user_made(api, body, factory_home):
    """Small fix's row is Sonnet at medium, so only the user's own picks open the card on Opus at high."""
    _launch_coordinator(factory_home.db_uri, body["project_id"])
    async with api as client:
        receipt = await _prepared(client, body, kind="small_fix", own=EVERY,
                                  pick={"model": OPUS, "effort": "high", "ultracode": False})
    proposal = _card(factory_home, receipt).proposal
    assert (_picks(proposal), proposal.own_picks.model_dump()) == (("claude_code", "own_login", OPUS, "high", False), EVERY)


async def test_a_start_with_no_pick_of_the_users_stores_none(api, body, factory_home):
    """A pick the box filled in is no choice of the user's, so the card opens on the kind's row, as before."""
    _launch_coordinator(factory_home.db_uri, body["project_id"])
    async with api as client:
        receipt = await _prepared(client, body, kind="small_fix", own=None,
                                  pick={"model": OPUS, "effort": "high", "ultracode": False})
    with read_transaction(db_uri=factory_home.db_uri) as session:
        stored = session.get(AskRow, receipt["proposal_ask_id"]).proposal
        assert ("own_picks" in stored, "own_effort" in stored) == (False, False)
    assert _picks(_card(factory_home, receipt).proposal) == ("claude_code", "own_login", SONNET, "medium", False)


async def test_an_effort_waits_for_a_kind_whose_model_takes_it(api, body, factory_home):
    """Ultra picked alone on a Codex tab: Tests runs on the Codex engine's GPT 5.6 Sol, whose catalog lists no Ultra
    here, so the card takes the row's effort and names no pick of the user's. Docs then runs on a Codex tab, which
    takes Ultra, so the user's effort comes back."""
    _launch_coordinator(factory_home.db_uri, body["project_id"])
    _codex_row(factory_home, body["project_id"])
    async with api as client:
        receipt = await _prepared(client, body, pick={**CODEX, "effort": "ultra"}, own=EFFORT, opening_harness="codex_tab")
        await _set_kind(client, receipt, "tests")
        on_tests = _card(factory_home, receipt).proposal
        await _set_kind(client, receipt, "docs")
        on_docs = _card(factory_home, receipt).proposal
    assert (_picks(on_tests), on_tests.own_picks) == (("codex_engine", None, GPT, "medium", False), None)
    assert (_picks(on_docs), on_docs.own_picks.model_dump()) == (("codex_tab", None, GPT, "ultra", False), EFFORT)


async def test_an_effort_stays_only_on_a_model_the_menu_lists_it_for(api, body, factory_home):
    """The newest model menu offers Haiku Medium and High, so the user's Max gives way to the Debug row's effort."""
    record_model_menu(db_uri=factory_home.db_uri, owner=OWNER, menu=_menu({
        OPUS: CLAUDE_LEVELS, SONNET: CLAUDE_LEVELS, HAIKU: ["medium", "high"],
    }))
    _launch_coordinator(factory_home.db_uri, body["project_id"])
    _codex_row(factory_home, body["project_id"], kind="debug", harness="claude_code", launch_mode="own_login",
               model=HAIKU, effort="medium")
    async with api as client:
        receipt = await _prepared(client, body, pick={"model": None, "effort": "max", "ultracode": False}, own=EFFORT)
        await _set_kind(client, receipt, "debug")
    proposal = _card(factory_home, receipt).proposal
    assert (_picks(proposal), proposal.own_picks) == (("claude_code", "own_login", HAIKU, "medium", False), None)


async def test_a_failed_launch_reopens_the_card_on_the_picks_its_start_sent(api, body, factory_home):
    _launch_coordinator(factory_home.db_uri, body["project_id"])
    async with api as client:
        receipt = await _prepared(client, body, kind="small_fix", own=MODEL,
                                  pick={"model": OPUS, "effort": "medium", "ultracode": False})
        await _answer(client, _card(factory_home, receipt), {"model": OPUS, "effort": "high", "ultracode": False})
        session_id = str(uuid4())
        assert (await check(client, session_id=session_id, ask_id=receipt["proposal_ask_id"])).status_code == 200
        fail_launch(db_uri=factory_home.db_uri, session_id=session_id, reason="spawn_failed")
    reopened = _card(factory_home, receipt)
    assert reopened.launch_failure_reason == "spawn_failed"
    assert _picks(reopened.proposal) == ("claude_code", "own_login", OPUS, "high", False)
    # The card that reopens still keeps the user's model over the coordinator's suggestion.
    assert reopened.proposal.own_picks.model_dump() == MODEL


async def test_pr_review_starts_at_once_and_stores_no_own_picks(api, body, factory_home):
    """PR review's go is the box's own click, so no card waits to open on the user's picks."""
    _launch_coordinator(factory_home.db_uri, body["project_id"])
    async with api as client:
        receipt = await _prepared(client, body, kind="pr_review", pick=CODEX, own=HARNESS, opening_harness="codex_tab")
    with read_transaction(db_uri=factory_home.db_uri) as session:
        row = session.get(AskRow, receipt["proposal_ask_id"])
        assert (row.state, row.go_pick["harness"]) == ("answered", "codex_tab")
        assert "own_picks" not in row.proposal


async def test_own_picks_go_only_with_a_start_the_coordinator_prepares(api, body, factory_home):
    # An older window's stored request never held the field, so its retry still hashes to its digest.
    assert "own_picks" not in FactoryStartRequest.model_validate(body).model_dump_json()
    _launch_coordinator(factory_home.db_uri, body["project_id"])
    async with api as client:
        for refused in (
            {"own_picks": HARNESS},
            {"coordinator_prepares": True, "own_picks": {**HARNESS, "harness": "yes"}},
            {"coordinator_prepares": True, "own_picks": {"harness": True}},
            # A model comes from its harness's menu, so a request can't name it alone.
            {"coordinator_prepares": True, "own_picks": {**MODEL, "harness": False}},
            # A Start with no pick of the user's leaves the field out.
            {"coordinator_prepares": True, "own_picks": {"harness": False, "model": False, "effort": False}},
        ):
            answer = await client.post(FACTORY_WORK_ITEMS_PATH, headers=START, json={**body, **refused})
            assert answer.status_code == 422, refused
