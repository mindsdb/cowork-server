"""The coverage route's body, so Factory health and the route read one shape.
cowork's src/renderer/cowork/factory/health/coverage.ts mirrors these values."""

from __future__ import annotations

from typing import get_args

import pytest
from pydantic import ValidationError

from cowork.factory import schemas
from cowork.factory.events import SessionLaunchingData


def _flat(annotation) -> tuple[str, ...]:
    """A literal's values, or a union of literals' values in order."""
    return tuple(value for part in get_args(annotation) for value in (get_args(part) or (part,)))


def test_the_mirrored_literals_and_paths_hold_their_values():
    assert schemas.FACTORY_COVERAGE_PATH == "/coverage"
    # cowork's src/renderer/cowork/factory/health/usageSummary.ts mirrors it under /factory.
    assert schemas.FACTORY_USAGE_SUMMARY_PATH == "/usage-summary"
    assert get_args(schemas.TelemetryState) == (
        "on",
        "off_user_exporter",
        "off_nothing_arriving",
        "codex_not_arriving",
        "not_used",
    )
    assert get_args(schemas.LaunchPath) == ("claude_own_login", "claude_mindshub", "codex_tab", "codex_engine", "anton")
    assert get_args(schemas.TurnSource) == ("hook", "engine", "anton", "agent_view")
    assert get_args(schemas.Maker) == ("session", "subagent", "workflow")
    assert get_args(schemas.CoverageGroup.model_fields["agent"].annotation) == (
        "claude_code",
        "codex_tab",
        "codex_engine",
        "anton",
    )
    assert get_args(schemas.EngineerHarness) == ("claude_code", "codex", "anton")
    assert schemas.EngineerCount.model_fields["harness"].annotation == schemas.EngineerHarness
    assert get_args(schemas.AntonPayer) == ("mindshub",)
    assert _flat(schemas.CountedUnpricedReason) == (
        "no_row",
        "price_ambiguous",
        "fast_tier",
        "tier_unknown",
        "served_unknown",
        "not_proxied",
        "unknown",
    )
    assert schemas.CoverageGroup.model_fields["unpriced_requests_by_reason"].annotation == dict[
        schemas.CountedUnpricedReason, schemas.NonNegativeInt
    ]


def test_a_full_body_round_trips():
    body = {
        "groups": [
            {
                "agent": "claude_code",
                "launch_path": "claude_own_login",
                "harness_version": "2.1.322",
                "user_id": "user-1",
                "source": "hook",
                "turns": 4,
                "turns_with_requests": 0,
                "incomplete_turns": 1,
                "requests_by_maker": {},
                "priced_requests": 0,
                "unpriced_requests_by_reason": {},
                "anton_requests_by_payer": {},
            },
            {
                "agent": "claude_code",
                "launch_path": "claude_own_login",
                "harness_version": "2.1.322",
                "user_id": "user-2",
                "source": "hook",
                "turns": 10,
                "turns_with_requests": 10,
                "incomplete_turns": 0,
                "requests_by_maker": {"session": 31, "subagent": 6},
                "priced_requests": 35,
                "unpriced_requests_by_reason": {"no_row": 1, "fast_tier": 1},
                "anton_requests_by_payer": {},
            },
            {
                "agent": "anton",
                "launch_path": "anton",
                "harness_version": None,
                "user_id": "user-1",
                "source": "anton",
                "turns": 2,
                "turns_with_requests": 2,
                "incomplete_turns": 0,
                "requests_by_maker": {"session": 3},
                "priced_requests": 3,
                "unpriced_requests_by_reason": {},
                "anton_requests_by_payer": {"mindshub": 3},
            },
        ],
        "engineers": [{"harness": "codex", "engineers": 1, "per_path": {"codex_engine": 1, "codex_tab": 0}}],
        "sessions": [{"session_id": "s-1", "hook_turn_share": 0.98, "telemetry": "off_user_exporter"}],
    }

    assert schemas.FactoryCoverage.model_validate(body).model_dump(mode="json") == body


def test_an_unknown_unpriced_reason_or_payer_is_refused():
    with pytest.raises(ValidationError):
        _group(turns=0, turns_with_requests=0, incomplete_turns=0, unpriced_requests_by_reason={"free": 1})
    with pytest.raises(ValidationError):
        _group(turns=0, turns_with_requests=0, incomplete_turns=0, anton_requests_by_payer={"own_key": 1})
    for key in ("usage_unknown", "cost_out_of_range"):
        with pytest.raises(ValidationError):
            _group(turns=0, turns_with_requests=0, incomplete_turns=0, unpriced_requests_by_reason={key: 1})


def test_an_empty_body_reads_as_no_groups():
    assert schemas.FactoryCoverage.model_validate({}) == schemas.FactoryCoverage()


@pytest.mark.parametrize("share", [-0.01, 1.01])
def test_a_share_outside_zero_to_one_is_refused(share):
    with pytest.raises(ValidationError):
        schemas.SessionCoverage(session_id="s-1", hook_turn_share=share, telemetry="on")


def _group(**counts) -> schemas.CoverageGroup:
    return schemas.CoverageGroup(agent="anton", launch_path="anton", user_id="user-1", source="anton", **counts)


def test_a_negative_count_is_refused():
    with pytest.raises(ValidationError):
        _group(turns=-1, turns_with_requests=0, incomplete_turns=0)


def test_more_turns_with_requests_than_turns_is_refused():
    assert _group(turns=3, turns_with_requests=3, incomplete_turns=0).turns_with_requests == 3
    with pytest.raises(ValidationError, match="can't exceed turns"):
        _group(turns=3, turns_with_requests=4, incomplete_turns=0)


@pytest.mark.parametrize("user", [{}, {"user_id": ""}], ids=["missing", "empty"])
def test_a_group_without_its_user_is_refused(user):
    with pytest.raises(ValidationError):
        schemas.CoverageGroup(
            agent="anton", launch_path="anton", source="anton", turns=0, turns_with_requests=0, incomplete_turns=0,
            **user,
        )


def test_an_empty_session_id_is_refused():
    with pytest.raises(ValidationError):
        schemas.SessionCoverage(session_id="", telemetry="on")


def test_an_unknown_telemetry_state_is_refused():
    with pytest.raises(ValidationError):
        schemas.SessionCoverage(session_id="s-1", telemetry="maybe")


def test_the_launch_records_the_telemetry_choice_only():
    base = {"name": "Start work", "flow_agent": "start_work", "mode": "manual"}

    assert SessionLaunchingData(**base).telemetry is None
    assert SessionLaunchingData(**base, telemetry="cowork").telemetry == "cowork"
    assert SessionLaunchingData(**base, telemetry="user_exporter").telemetry == "user_exporter"
    with pytest.raises(ValidationError):
        SessionLaunchingData(**base, telemetry="http://127.0.0.1:4318")


def test_a_launch_row_without_the_field_still_reads():
    """Rows written before the field existed carry no ``telemetry``."""
    assert SessionLaunchingData.model_validate({"name": "Build", "flow_agent": "build", "mode": "auto"}).telemetry is None
