"""Cost per finished work item over cost lines."""

import hashlib
from datetime import UTC, datetime, timedelta
from uuid import UUID

from cowork.factory.cost_line_contracts import (
    HARNESS_DEFAULT,
    CoordinatorSpend,
    CostLines,
    FirstEstimate,
    MindshubFigures,
    PullRequestRef,
    ServedSpend,
    TicketRef,
    WorkItemCost,
    cost_line_key,
)
from cowork.factory.queries.contracts import CostPerTaskRow
from cowork.factory.queries.cost_per_task import (
    by_served_model,
    cost_per_task,
    estimates,
    pool,
    unassigned,
)

START = datetime(2026, 12, 7, 9, 0, tzinfo=UTC)
FLASH = "glm-flash-5-3"


def work_item_id(name: str) -> str:
    """The work item ID of the line ``line(name)`` makes: a UUID version 4, the same for the same name."""
    return str(UUID(bytes=hashlib.sha256(name.encode()).digest()[:16], version=4))


def line(name: str, *, usd: int = 0, outcome="merged", kind="small_fix", model=FLASH, **fields) -> WorkItemCost:
    """A work item's line, keyed as the session ``name`` keys it."""
    values = dict(
        key=cost_line_key(name), work_item_id=work_item_id(name), kind=kind, model=model, model_basis="build",
        outcome=outcome,
        started_at=START, sessions=1, usd_priced=usd, unpriced_requests=0, telemetry_missing_turns=0,
        served=[ServedSpend(model=model, usd_priced=usd)] if model and model != HARNESS_DEFAULT else [],
    )
    return WorkItemCost(**(values | fields))


def five_small_fixes(**merged_fields) -> list[WorkItemCost]:
    return [
        line("a", usd=1_000_001, **merged_fields),
        line("b", usd=2_000_002),
        line("c", usd=300_000, outcome="accepted"),
        line("d", usd=40_000, outcome="abandoned"),
        line("e", usd=5_000, outcome="open"),
    ]


def only_row(lines) -> CostPerTaskRow:
    (row,) = cost_per_task(lines)
    return row


def test_five_small_fixes_make_one_row_whose_spend_sums_every_outcome():
    row = only_row(five_small_fixes())
    assert (row.kind, row.model, row.work_items) == ("small_fix", FLASH, 5)
    assert (row.finished, row.accepted, row.abandoned, row.open) == (2, 1, 1, 1)
    assert row.usd_priced == 1_000_001 + 2_000_002 + 300_000 + 40_000 + 5_000
    assert row.usd_per_finished == round(row.usd_priced / 2)
    assert row.left_out == 0


def test_an_unpriced_finish_leaves_its_spend_and_its_finish_out_of_cost_per_finished():
    row = only_row(five_small_fixes(unpriced_requests=1))
    assert row.usd_per_finished == 2_000_002 + 300_000 + 40_000 + 5_000
    assert (row.left_out, row.unpriced_requests) == (1, 1)
    assert row.usd_priced == 1_000_001 + 2_000_002 + 300_000 + 40_000 + 5_000


def test_missing_telemetry_leaves_a_work_item_out_apart_from_unpriced():
    row = only_row(five_small_fixes(telemetry_missing_turns=2))
    assert row.usd_per_finished == 2_000_002 + 300_000 + 40_000 + 5_000
    assert (row.left_out, row.telemetry_missing, row.unpriced_requests) == (1, 1, 0)


def test_no_fully_priced_finish_gives_no_cost_per_finished():
    row = only_row([line("a", usd=10, unpriced_requests=1), line("b", usd=10, outcome="accepted")])
    assert row.usd_per_finished is None


def test_harness_default_debug_and_unattributed_work_items_get_their_own_rows():
    rows = cost_per_task([
        line("a", usd=7, model=HARNESS_DEFAULT, default_served=["claude-opus-5-5", "claude-sonnet-5-5"],
             served=[ServedSpend(model="claude-opus-5-5", usd_priced=4), ServedSpend(model="claude-sonnet-5-5", usd_priced=3)]),
        line("b", usd=3, kind="debug", model="gpt-6-luna", model_basis="debug"),
        line("c", usd=9, kind="general", model="mindshub_air", model_basis="most_spend"),
    ])
    assert [(row.kind, row.model) for row in rows] == [
        ("debug", "gpt-6-luna"), ("general", "mindshub_air"), ("small_fix", HARNESS_DEFAULT),
    ]
    assert rows[2].default_served == ["claude-opus-5-5", "claude-sonnet-5-5"]
    assert rows[2].other_models == {}


def test_other_models_sum_each_lines_failover_and_redo_spend_by_model():
    row = only_row([
        line("a", usd=10, other_models={"glm-5-3": 4}),
        line("b", usd=10, other_models={"glm-5-3": 1, "deepseek-v4-flash": 2}),
        line("c", usd=10, served=[ServedSpend(model=FLASH, usd_priced=6), ServedSpend(model="claude-sonnet-5-5", usd_priced=4)]),
    ])
    assert row.other_models == {"deepseek-v4-flash": 2, "glm-5-3": 5}


def test_a_combined_work_item_counts_only_inside_the_one_it_joined():
    target = line("a", usd=100, sessions=1)
    joined = line("b", usd=50, outcome="combined", combined_into=cost_line_key("a"), sessions=2, kind="docs",
                  interventions={"approval": 1}, other_models={"glm-5-3": 3})
    orphan = line("c", usd=70, outcome="combined", combined_into=cost_line_key("not-here"))
    row = only_row([target, joined, orphan])
    assert (row.work_items, row.finished, row.usd_priced) == (1, 1, 150)
    assert (row.interventions, row.other_models) == ({"approval": 1}, {"glm-5-3": 3})
    assert row.items[0].work_item_id == work_item_id("a")


def test_a_follow_up_starts_within_seven_days_of_a_merge_on_the_same_ticket():
    ticket = [TicketRef(provider="linear", ref="ENG-1")]
    merged = START + timedelta(days=1)
    earlier = line("a", tickets=ticket, prs=[PullRequestRef(repo="org/r", number=1, merged_at=merged)])
    soon = line("b", tickets=[TicketRef(provider="linear", ref="eng-1")], started_at=merged + timedelta(days=3),
                outcome="open")
    late = line("c", tickets=ticket, started_at=merged + timedelta(days=8), outcome="open")
    other_ticket = line("d", tickets=[TicketRef(provider="linear", ref="ENG-2")], started_at=merged + timedelta(days=1))
    row = only_row([earlier, soon, late, other_ticket])
    assert row.follow_ups == 1
    assert only_row([earlier, late]).follow_ups == 0


def test_reverts_count_per_row():
    assert only_row([line("a", reverted=True), line("b", reverted=False), line("c")]).reverts == 1


def test_the_estimate_read_gives_a_ratio_only_for_a_build_estimate():
    build = line("a", first_estimate=FirstEstimate(low_hours=2, high_hours=4, basis="build_after_go"), took_hours=3)
    remaining = line("b", first_estimate=FirstEstimate(low_hours=1, high_hours=2, basis="remaining"), took_hours=3)
    rows = estimates([build, remaining, line("c")])
    assert [(row.work_item_id, row.estimate_ratio) for row in rows] == [
        (work_item_id("a"), 0.75), (work_item_id("b"), None),
    ]
    assert (rows[1].low_hours, rows[1].high_hours, rows[1].took_hours) == (1, 2, 3)


def test_mindshubs_estimate_sums_exactly_and_marks_a_truncated_one_as_a_floor():
    first = line("a", usd=900, mindshub=MindshubFigures(usd_total=1_234_567, sessions=1, usd_priced_same_sessions=900))
    second = line("b", usd=1_000, mindshub=MindshubFigures(
        usd_total=7_654_321, sessions=1, truncated_sessions=1, unpriced_requests=2, usd_priced_same_sessions=1_000,
    ))
    row = only_row([first, second])
    assert row.usd_mindshub_total == 1_234_567 + 7_654_321
    assert (row.mindshub_floor, row.mindshub_truncated_sessions, row.mindshub_unpriced_requests) == (True, 1, 2)
    assert row.usd_mindshub_minus_priced == 1_234_567 + 7_654_321 - 1_900


def test_mindshubs_total_matches_factorys_price_without_a_failover():
    plain = line("a", usd=5_000, mindshub=MindshubFigures(usd_total=5_000, sessions=1, usd_priced_same_sessions=5_000))
    assert only_row([plain]).usd_mindshub_minus_priced == 0


def test_a_key_paid_anton_work_item_has_an_empty_mindshub_estimate_not_zero():
    row = only_row([line("a", usd=42, model="claude-sonnet-5-5")])
    assert row.usd_priced == 42
    assert row.usd_mindshub_total is None and row.usd_mindshub_minus_priced is None


def test_no_view_has_a_per_user_row_or_column():
    for model in (CostPerTaskRow, WorkItemCost):
        assert not [name for name in model.model_fields if "user" in name or "title" in name or "branch" in name]
    assert "user" not in cost_per_task([line("a")])[0].model_dump_json()


def test_by_served_model_groups_the_same_work_items_and_keeps_the_total():
    lines = [
        line("a", usd=10, served=[ServedSpend(model=FLASH, usd_priced=6), ServedSpend(model="glm-5-3", usd_priced=4)]),
        line("b", usd=5, outcome="open", served=[ServedSpend(model="glm-5-3", usd_priced=5, tokens=12)]),
    ]
    rows = by_served_model(lines)
    assert [(row.model, row.work_items, row.finished, row.usd_priced) for row in rows] == [
        ("glm-5-3", 2, 1, 9), (FLASH, 1, 1, 6),
    ]
    assert sum(row.usd_priced for row in rows) == sum(row.usd_priced for row in cost_per_task(lines))


def test_by_served_model_shows_reverts_and_follow_ups_in_each_served_models_row():
    ticket = [TicketRef(provider="linear", ref="ENG-1")]
    merged = START + timedelta(days=1)
    earlier = line("a", reverted=True, tickets=ticket, prs=[PullRequestRef(repo="org/r", number=1, merged_at=merged)],
                   served=[ServedSpend(model=FLASH, usd_priced=6), ServedSpend(model="glm-5-3", usd_priced=4)])
    follow_up = line("b", tickets=ticket, started_at=merged + timedelta(days=2), outcome="open")
    rows = by_served_model([earlier, follow_up])
    assert [(row.model, row.reverts, row.follow_ups) for row in rows] == [("glm-5-3", 1, 1), (FLASH, 1, 1)]


def test_coordinator_spend_goes_to_the_no_work_item_line_only():
    coordinator = CoordinatorSpend(key=cost_line_key("coord"), started_at=START, usd_priced=77, unpriced_requests=1)
    pooled = pool([CostLines(exported_at=START, lines=[line("a", usd=5)], coordinators=[coordinator])])
    assert unassigned(pooled.coordinators).model_dump() == {"sessions": 1, "usd_priced": 77, "unpriced_requests": 1}
    assert only_row(pooled.lines).usd_priced == 5


def test_pooled_files_count_each_work_item_and_coordinator_once_within_the_window():
    coordinator = CoordinatorSpend(key=cost_line_key("coord"), started_at=START, usd_priced=7, unpriced_requests=0)
    first = CostLines(exported_at=START, lines=[line("a", usd=1), line("b", usd=2)], coordinators=[coordinator])
    second = CostLines(exported_at=START, lines=[line("b", usd=2), line("c", usd=4, started_at=START + timedelta(days=9))],
                       coordinators=[coordinator])
    pooled = pool([first, second])
    assert sorted(item.key for item in pooled.lines) == sorted(cost_line_key(name) for name in ("a", "b", "c"))
    assert unassigned(pooled.coordinators).usd_priced == 7
    windowed = pool([first, second], until=START + timedelta(days=7))
    assert only_row(windowed.lines).usd_priced == 3


def test_pooling_a_stores_daily_files_keeps_each_work_items_line_from_the_newest_file():
    day_1 = CostLines(
        exported_at=START + timedelta(hours=9), lines=[line("a", usd=1_000_000, outcome="open")],
        coordinators=[
            CoordinatorSpend(key=cost_line_key("coord"), started_at=START, usd_priced=10, unpriced_requests=0),
        ],
    )
    day_3 = CostLines(
        exported_at=START + timedelta(days=2, hours=9), lines=[line("a", usd=5_000_000)],
        coordinators=[
            CoordinatorSpend(key=cost_line_key("coord"), started_at=START, usd_priced=30, unpriced_requests=0),
        ],
    )
    for files in ([day_1, day_3], [day_3, day_1]):
        pooled = pool(files)
        row = only_row(pooled.lines)
        assert (row.usd_priced, row.finished, row.open) == (5_000_000, 1, 0)
        assert unassigned(pooled.coordinators).usd_priced == 30
        assert pooled.exported_at == day_3.exported_at
