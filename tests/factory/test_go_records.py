"""``record_go`` records a go only on an open next-agent ask, only with a pick
that passes its checks, and never for Auto on the user's own sign-in."""

import pytest
from pydantic import ValidationError

from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, Grant, Proposal
from cowork.factory.event_stream import events_after
from cowork.factory.go_records import (
    AutoGoNeedsClick,
    GoAskClosed,
    GoAskNotFound,
    GoAskNotNextAgent,
    GoPick,
    GoPickInvalid,
    record_go,
)
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import AskRow
from cowork.factory.permission_setting import claude_mindshub_skips_asks
from cowork.factory.snapshot import read_factory_state
from cowork.factory.write_path import read_transaction

SCOPE = {"user_id": "owner", "project_id": "project"}
PICK = GoPick(flow_agent="build", harness="claude_code", launch_mode="own_login", mode="manual")


@pytest.fixture
def db_uri(factory_home):
    run_factory_migrations(db_uri=factory_home.db_uri)
    return factory_home.db_uri


def _open(db_uri, *, ask_id="next", kind="next_agent"):
    extra = (
        {"proposal": Proposal(flow_agent="build", start_line="Build wi_1", harness="claude_code", working_folder="/w")}
        if kind == "next_agent" else {"grant": Grant(type="command", command="make test")}
    )
    get_ask_broker(db_uri=db_uri).open(
        ask=Ask(ask_id=ask_id, kind=kind, summary="Next", answerable_in=["inbox"] if kind == "next_agent" else ["tab"],
                work_item_id="wi_1", **extra),
        source="sidecar", **SCOPE,
    )


def _row(db_uri, ask_id="next"):
    with read_transaction(db_uri=db_uri) as db:
        return db.get(AskRow, ask_id)


def _unchanged(db_uri, ask_id="next"):
    row = _row(db_uri, ask_id)
    assert (row.state, row.decision, row.go_pick, row.go_recorded_at, row.go_by) == ("open", None, None, None, None)


@pytest.mark.parametrize("model", ["claude-opus-5-5", "us.anthropic.claude-sonnet-5-5[1m]", "opus:latest", "o_3.5"])
def test_model_ids_that_pass_the_character_rule(model):
    assert GoPick(flow_agent="build", harness="claude_code", mode="manual", model=model).model == model


@pytest.mark.parametrize("change", [
    {"model": "-rm"}, {"model": "9opus"}, {"model": "claude opus"}, {"model": "claude;rm -rf"}, {"model": ""},
    {"model": "claude\nopus"}, {"model": "a" * 257}, {"effort": "XHIGH"}, {"effort": "x" * 40}, {"effort": "high;"},
    {"permission_mode": "yolo"}, {"mode": "standing"}, {"harness": "shell"},
    # The engine's mode is a Codex engine setting, and Ask in the Inbox starts Claude Code in its default mode.
    {"engine_permission_mode": "full_access"}, {"ask_first": True}, {"ask_first": True, "permission_mode": "auto"},
])
def test_a_pick_that_fails_its_checks_records_nothing(db_uri, change):
    _open(db_uri)
    with pytest.raises(ValidationError):
        GoPick(**{**PICK.model_dump(), **change})
    # A pick built past the constructor's checks is checked again.
    bypassed = GoPick.model_construct(**{**PICK.model_dump(), **change})
    with pytest.raises(GoPickInvalid) as refused:
        record_go(db_uri=db_uri, ask_id="next", pick=bypassed, start_line="Build wi_1", go_by="click")
    assert str(change) not in str(refused.value)
    _unchanged(db_uri)


@pytest.mark.parametrize("start_line", ["", "   \n", "Build \ud83d wi_1"])
def test_a_start_line_that_is_empty_or_not_well_formed_records_nothing(db_uri, start_line):
    _open(db_uri)
    with pytest.raises(GoPickInvalid):
        record_go(db_uri=db_uri, ask_id="next", pick=PICK, start_line=start_line, go_by="click")
    _unchanged(db_uri)


def test_only_an_open_next_agent_ask_takes_a_go(db_uri):
    with pytest.raises(GoAskNotFound):
        record_go(db_uri=db_uri, ask_id="missing", pick=PICK, start_line="Build wi_1", go_by="click")
    _open(db_uri, ask_id="permission", kind="permission")
    with pytest.raises(GoAskNotNextAgent):
        record_go(db_uri=db_uri, ask_id="permission", pick=PICK, start_line="Build wi_1", go_by="click")
    assert _row(db_uri, "permission").go_pick is None

    _open(db_uri)
    record_go(db_uri=db_uri, ask_id="next", pick=PICK, start_line="Build wi_1", go_by="click")
    with pytest.raises(GoAskClosed):
        record_go(db_uri=db_uri, ask_id="next", pick=PICK.model_copy(update={"model": "other"}),
                  start_line="Another line", go_by="click")
    assert (_row(db_uri).go_start_line, _row(db_uri).go_pick["model"]) == ("Build wi_1", None)

    _open(db_uri, ask_id="withdrawn")
    get_ask_broker(db_uri=db_uri).withdraw(ask_id="withdrawn", reason="Work item dropped")
    with pytest.raises(GoAskClosed):
        record_go(db_uri=db_uri, ask_id="withdrawn", pick=PICK, start_line="Build wi_1", go_by="click")
    assert _row(db_uri, "withdrawn").go_pick is None


@pytest.mark.parametrize("pick", [
    PICK,
    PICK.model_copy(update={"launch_mode": None}),
    PICK.model_copy(update={"harness": "codex_tab", "launch_mode": None}),
], ids=["claude_own_login", "claude_no_launch_mode", "codex_tab"])
def test_auto_never_records_a_go_on_the_users_own_sign_in(db_uri, pick):
    _open(db_uri)
    with pytest.raises(AutoGoNeedsClick):
        record_go(db_uri=db_uri, ask_id="next", pick=pick, start_line="Build wi_1", go_by="auto")
    _unchanged(db_uri)
    # The user's click records the same pick.
    record_go(db_uri=db_uri, ask_id="next", pick=pick, start_line="Build wi_1", go_by="click")
    assert _row(db_uri).go_by == "click"


@pytest.mark.parametrize(("contents", "skips"), [
    (None, False), ("   ", False), ('\ufeff{"permissions":{"defaultMode":"manual"}}', False),
    ('{"permissions":{"defaultMode":"dontAsk"}}', True),
    ('{"permissions":{"defaultMode":"bypassPermissions"}}', True),
    ('{"permissions":{"defaultMode":"unknown"}}', None), ("{", None), ('{"permissions":[]}', None),
    ('{"permissions":{"disableAutoMode":null}}', None), ('{"enabledPlugins":7}', None),
])
def test_hosted_claude_permission_mark_and_auto_use_the_projects_own_settings(db_uri, factory_home, contents, skips):
    other = factory_home.home / "claude-mindshub" / "another-project"
    other.mkdir(parents=True)
    (other / "settings.json").write_text('{"permissions":{"defaultMode":"dontAsk"}}')
    folder = other.parent / SCOPE["project_id"]
    if contents is not None:
        folder.mkdir()
        (folder / "settings.json").write_text(contents, encoding="utf-8")
    _open(db_uri)
    _open(db_uri, ask_id="unrelated", kind="permission")
    state = read_factory_state(db_uri=db_uri, owner_user_id=SCOPE["user_id"])
    marks = {ask.ask_id: ask.claude_mindshub_skips_asks for ask in state.open_asks}
    assert marks == {"next": skips, "unrelated": None}
    pick = PICK.model_copy(update={"launch_mode": "mindshub"})
    if skips is False:
        record_go(db_uri=db_uri, ask_id="next", pick=pick, start_line="Build", go_by="auto")
        assert _row(db_uri).go_by == "auto"
    else:
        with pytest.raises(AutoGoNeedsClick, match="go_auto_skips_asks"):
            record_go(db_uri=db_uri, ask_id="next", pick=pick, start_line="Build", go_by="auto")
        _unchanged(db_uri)
        record_go(db_uri=db_uri, ask_id="next", pick=pick, start_line="Build", go_by="click")
        assert _row(db_uri).go_by == "click"


def test_hosted_claude_auto_needs_a_click_when_the_pick_skips_asks(db_uri):
    _open(db_uri)
    pick = PICK.model_copy(update={"launch_mode": "mindshub", "permission_mode": "dontAsk"})
    with pytest.raises(AutoGoNeedsClick, match="go_auto_skips_asks"):
        record_go(db_uri=db_uri, ask_id="next", pick=pick, start_line="Build", go_by="auto")
    _unchanged(db_uri)


def test_hosted_claude_settings_directory_cannot_redirect_the_read(factory_home):
    folder = factory_home.home / "claude-mindshub"
    folder.mkdir()
    (folder / "project").symlink_to(factory_home.home, target_is_directory=True)
    assert claude_mindshub_skips_asks(project_id="project") is None


def test_a_go_answers_the_ask_with_start_and_keeps_the_clicked_pick(db_uri):
    _open(db_uri, ask_id="clicked")
    _open(db_uri, ask_id="auto")
    clicked = PICK.model_copy(update={"model": "claude-opus-5-5", "effort": "high", "permission_mode": "default"})
    mindshub = PICK.model_copy(update={"launch_mode": "mindshub"})
    record_go(db_uri=db_uri, ask_id="clicked", pick=clicked, start_line="Build wi_1 now", go_by="click")
    record_go(db_uri=db_uri, ask_id="auto", pick=mindshub, start_line="Build wi_1", go_by="auto")

    row = _row(db_uri, "clicked")
    assert (row.state, row.decision, row.answered_in, row.go_by, row.go_start_line) == (
        "answered", "start", "inbox", "click", "Build wi_1 now",
    )
    assert GoPick.model_validate(row.go_pick) == clicked
    assert row.go_recorded_at is not None and (row.go_used_at, row.launch_session_id) == (None, None)
    assert (_row(db_uri, "auto").answered_in, _row(db_uri, "auto").go_by) == ("auto", "auto")
    answered = [(event.source, event.data["ask_id"], event.data["decision"], event.data["answered_in"])
                for event in events_after(db_uri=db_uri, after=0) if event.kind == "ask.answered"]
    assert answered == [("window", "clicked", "start", "inbox"), ("sidecar", "auto", "start", "auto")]


def test_unknown_go_origin_is_rejected_before_settling_the_card(db_uri):
    _open(db_uri)
    with pytest.raises(GoPickInvalid):
        record_go(db_uri=db_uri, ask_id="next", pick=PICK, start_line="Start", go_by="unknown")
    _unchanged(db_uri)


#: A go as a sidecar without the permission fields stores it: every key its ``GoPick`` accepts.
EARLIER_GO = {
    "flow_agent": "build", "harness": "codex_engine", "launch_mode": None, "model": "gpt", "effort": None,
    "ultracode": False, "mode": "manual", "permission_mode": None,
}


def test_a_go_stored_before_the_permission_fields_still_loads():
    pick = GoPick.model_validate(EARLIER_GO)
    assert (pick.ask_first, pick.engine_permission_mode) == (False, None)


def test_a_go_with_no_permission_pick_stores_only_the_keys_an_earlier_sidecar_accepts():
    """A go held across a rollback still launches, since the earlier pick refuses keys it doesn't know."""
    assert GoPick.model_validate(EARLIER_GO).model_dump(mode="json") == EARLIER_GO
    picked = {**EARLIER_GO, "ask_first": True, "engine_permission_mode": "full_access"}
    assert GoPick.model_validate(picked).model_dump(mode="json") == picked
