"""Each work item's cost line, built from its records and saved once its outcome is set."""

import ast
import json
import zipfile
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import sqlalchemy as sa
from sqlmodel import Session

from cowork.factory import measurement_rollup_tables as tables
from cowork.factory.cost_line_contracts import HARNESS_DEFAULT, CostLines, WorkItemCost, cost_line_key
from cowork.factory.events import HarnessPick
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.measurement_contracts import RequestRecord, Tokens
from cowork.factory.measurement_rollups import (
    add_intervention,
    add_request,
    credit_closed_work,
    ensure_session_rollups,
    rebuild_work_item_rollup,
    set_work_item_outcome,
)
from cowork.factory.mindshub_usage import MindshubTotal, store_mindshub_total
from cowork.factory.models import (
    FactoryPullRequestRow,
    FactoryRequestRecordRow,
    FactorySessionRecordRow,
    FactoryTurnRecordDataRow,
    FactoryWorkItemMember,
    FactoryWorkItemRow,
    MeasurementClock,
)
from cowork.factory.price_catalog import SNAPSHOT_DATE, load_snapshot
from cowork.factory.price_store import import_prices
from cowork.factory.prices import PricingRequest, price_request
from cowork.factory.queries.__main__ import _usd, main
from cowork.factory.queries.cost_per_task import cost_per_task
from cowork.factory.records import launch_pick
from cowork.factory.records_delete import delete_session_records
from cowork.factory.work_item_contracts import SourceLink, WorkItemCreate, WorkItemPatch
from cowork.factory.start import read_only_connection
from cowork.factory.work_item_cost import build_cost_line, read_cost_lines
from cowork.factory.work_items import create_work_item, patch_work_item
from cowork.factory.write_path import delete_transaction, read_transaction, write_transaction

ROOT = Path(__file__).resolve().parents[2]
OWNER = "owner"
START = datetime(2026, 12, 7, 9, 0, tzinfo=UTC)
TITLE = "Fix the flaky login test"
TICKET = SourceLink(provider="linear", ref="ENG-1", url="https://linear.app/acme/issue/ENG-1/fix-the-flaky-login-test")


class Store:
    def __init__(self, home, project: str) -> None:
        self.db_uri = home.db_uri
        self.path = home.home / "cowork.db"
        self.project = project
        self._requests = 0
        run_factory_migrations(db_uri=self.db_uri)

    def item(self, kind: str = "small_fix", *, sources=(TICKET,), owner: str = OWNER, text: str | None = None) -> str:
        return create_work_item(
            db_uri=self.db_uri, owner_user_id=owner, project_id=self.project,
            item=WorkItemCreate(title=TITLE, text=text, work_kind=kind, sources=list(sources)),
        ).id

    def agent(
        self, session_id: str, item: str | None, flow_agent: str, *, model: str | None = None,
        minute: int = 0, harness: str = "claude_code", served: tuple[str, ...] = (), redo_of: str | None = None,
        user_id: str = OWNER,
    ) -> None:
        with write_transaction(db_uri=self.db_uri) as session:
            if item is not None:
                session.add(FactoryWorkItemMember(work_item_id=item, session_id=session_id))
            session.add(FactorySessionRecordRow(
                session_id=session_id, schema_version=1, record_version=1, started_by="user", user_id=user_id,
                project_id=self.project, work_item_id=item, flow_agent=flow_agent, work_kind="small_fix",
                flow_step=flow_agent, prs=[], attempt=1, redo_of=redo_of,
                launch=launch_pick(launched=HarnessPick(harness=harness, model=model, mode="manual")).model_dump(mode="json"),
                agent=harness, models=[{"model": name, "effort": None} for name in served],
                working_seconds=0, elapsed_seconds=0, usd_unpriced_requests=0, interventions={},
                outcome="running", outcome_source="session", started_at=START + timedelta(minutes=minute),
                last_activity_at=START + timedelta(minutes=minute),
            ))
            session.flush()
            ensure_session_rollups(session=session, session_id=session_id)

    def request(
        self, session_id: str, model: str, usd: int | None, *, turn: int = 0, served_model: str | None = None,
        output: int = 10,
    ) -> None:
        self._requests += 1
        fields = dict(
            session_id=session_id, turn_index=turn, request_id=f"r{self._requests}", model=model,
            began_at=START, source="otel", working_seconds=1, usd_list=usd,
            price_source="unpriced" if usd is None else "mindshub_catalog",
        )
        with write_transaction(db_uri=self.db_uri) as session:
            session.add(FactoryRequestRecordRow(
                **fields, conversation_index=1, schema_version=1, attempt_key=0, maker="session", status="ok",
                tokens=Tokens(output=output).model_dump(), search_calls=0, served_model=served_model,
            ))
            session.flush()
            add_request(session=session, request=RequestRecord(**fields, tokens=Tokens(output=output)))

    def turn(self, session_id: str, index: int, source: str = "hook") -> None:
        with write_transaction(db_uri=self.db_uri) as session:
            session.add(FactoryTurnRecordDataRow(
                session_id=session_id, conversation_index=1, turn_index=index, schema_version=1, opened_by="user",
                began_at=START, ended_at=START, working_seconds=0, waiting_on_person_seconds=0, idle_gap_seconds=0,
                interrupted=False, source=source, complete=True, compactions={},
            ))

    def merge(self, item: str, *, number: int = 1, at: datetime = START + timedelta(hours=2)) -> None:
        with write_transaction(db_uri=self.db_uri) as session:
            session.add(FactoryPullRequestRow(
                owner_user_id=OWNER, origin="github", repo="org/repo", number=number,
                work_item_id=item, session_id="build", state="merged", opened_at=START,
                updated_at=at, merged_at=at, head_sha="a" * 40, failing_checks=[],
            ))
            set_work_item_outcome(session=session, work_item_id=item, outcome="merged", finished_at=at)

    def line(self, item: str) -> WorkItemCost:
        with read_transaction(db_uri=self.db_uri) as session:
            return build_cost_line(session=session, work_item_id=item)

    def saved(self, item: str) -> dict | None:
        with read_transaction(db_uri=self.db_uri) as session:
            return session.scalar(sa.select(tables.items.c.cost_line).where(tables.items.c.work_item_id == item))

    def save_key(self, item: str, key: str) -> None:
        """Give the item's saved line ``key``, as a line saved before the work item's ID changed holds."""
        line = self.saved(item)
        assert line is not None
        with write_transaction(db_uri=self.db_uri) as session:
            session.execute(sa.update(tables.items).where(tables.items.c.work_item_id == item)
                            .values(cost_line={**line, "key": key}))

    def migrated(self, item: str, old_id: str) -> None:
        """Give the item the ``line_key`` the UUID revision gives a work item it re-keys from ``old_id``."""
        with write_transaction(db_uri=self.db_uri) as session:
            session.get(FactoryWorkItemRow, item).line_key = cost_line_key(old_id)

    def drop_records(self, item: str, session_id: str) -> None:
        """Delete the session's records, as the user's records delete does, and recount the item."""
        with delete_transaction(db_uri=self.db_uri) as session:
            deletion = delete_session_records(session=session, session_id=session_id, user_id=OWNER)
            assert deletion is not None and item in deletion.work_item_ids
            rebuild_work_item_rollup(session=session, work_item_id=item)

    def close(self, item: str, outcome: str = "abandoned") -> None:
        with write_transaction(db_uri=self.db_uri) as session:
            set_work_item_outcome(session=session, work_item_id=item, outcome=outcome, finished_at=START)


@pytest.fixture
def store(factory_home, factory_work_item_project) -> Store:
    return Store(factory_home, factory_work_item_project)


def test_a_work_item_counts_once_under_its_first_build_agents_launch_with_every_sessions_spend(store):
    item = store.item()
    store.agent("start", item, "start_work", model="claude-sonnet-5-5")
    store.agent("build", item, "build", model="glm-flash-5-3", minute=5)
    store.agent("review", item, "review", model="glm-5-3", minute=9)
    store.request("start", "claude-sonnet-5-5", 300)
    store.request("build", "glm-flash-5-3", 1_000)
    store.request("review", "glm-5-3", 200)
    line = store.line(item)
    assert (line.key, line.model, line.model_basis, line.sessions) == (cost_line_key("start"), "glm-flash-5-3", "build", 3)
    assert line.usd_priced == 1_500 and line.fully_priced
    # Start work's and Review's models served their own agents: no failover and no redo moved that spend.
    assert line.other_models == {}
    assert [(part.model, part.usd_priced) for part in line.served] == [
        ("claude-sonnet-5-5", 300), ("glm-5-3", 200), ("glm-flash-5-3", 1_000),
    ]
    assert [ticket.model_dump() for ticket in line.tickets] == [{"provider": "linear", "ref": "ENG-1"}]


def test_the_line_saves_when_the_outcome_is_set_and_matches_a_rebuild(store):
    item = store.item()
    store.agent("build", item, "build", model="glm-flash-5-3")
    store.request("build", "glm-flash-5-3", 1_000)
    assert store.saved(item) is None
    store.merge(item)
    saved = WorkItemCost.model_validate(store.saved(item))
    assert saved == store.line(item)
    assert (saved.outcome, [(pr.repo, pr.number) for pr in saved.prs]) == ("merged", [("org/repo", 1)])
    store.request("build", "glm-flash-5-3", 50)
    assert WorkItemCost.model_validate(store.saved(item)).usd_priced == 1_050


def test_a_ticket_ref_or_pr_repo_that_isnt_an_ids_shape_is_left_out_and_the_merge_still_saves(store):
    """The line takes only the shapes the Start box, a to-do and GitHub's reads write. Another shape is text, so
    the line leaves it out rather than failing the write that saves it."""
    item = store.item(sources=(TICKET, SourceLink(
        provider="linear", ref="Fix the flaky login test", url="https://linear.app/acme/issue/fix",
    )))
    store.agent("build", item, "build", model="glm-flash-5-3")
    with write_transaction(db_uri=store.db_uri) as session:
        session.add(FactoryPullRequestRow(
            owner_user_id=OWNER, origin="github", repo="the login fix", number=2, work_item_id=item,
            session_id="build", state="open", opened_at=START, updated_at=START, head_sha="b" * 40,
            failing_checks=[],
        ))
    store.merge(item)

    saved = WorkItemCost.model_validate(store.saved(item))
    assert [ticket.ref for ticket in saved.tickets] == ["ENG-1"]
    assert [(pr.repo, pr.number) for pr in saved.prs] == [("org/repo", 1)]


def test_a_kind_change_after_the_outcome_saves_the_line_under_the_new_kind(store):
    item = store.item("small_fix")
    store.agent("build", item, "build", model="glm-flash-5-3")
    store.merge(item)
    patch_work_item(db_uri=store.db_uri, owner_user_id=OWNER, work_item_id=item, patch=WorkItemPatch(work_kind="docs"))
    assert WorkItemCost.model_validate(store.saved(item)).kind == "docs"


def test_late_writes_to_a_closed_work_item_keep_its_saved_line_equal_to_a_rebuild(store):
    item = store.item()
    store.agent("build", item, "build", model="glm-flash-5-3")
    store.request("build", "glm-flash-5-3", 1_000)
    store.merge(item)
    with write_transaction(db_uri=store.db_uri) as session:
        # The user's End click on the Build agent after the merge.
        add_intervention(session=session, session_id="build", kind="end")
    with write_transaction(db_uri=store.db_uri) as session:
        # A late Claude export finds work inside a closed turn.
        credit_closed_work(session, MeasurementClock(session_id="build", turn_index=0), 3_600)
    store.agent("review", item, "review", model="glm-5-3", minute=30)
    saved = WorkItemCost.model_validate(store.saved(item))
    assert saved == store.line(item)
    assert (saved.interventions, saved.sessions, saved.working_hours > 1) == ({"end": 1}, 2, True)


def test_a_records_delete_on_a_closed_work_item_saves_its_line_again(store):
    item = store.item()
    store.agent("build", item, "build", model="glm-flash-5-3")
    store.agent("review", item, "review", model="glm-5-3", minute=30)
    store.request("build", "glm-flash-5-3", 1_000)
    store.request("review", "glm-5-3", 200)
    store.merge(item)
    assert WorkItemCost.model_validate(store.saved(item)).usd_priced == 1_200
    with delete_transaction(db_uri=store.db_uri) as session:
        deletion = delete_session_records(session=session, session_id="review", user_id=OWNER)
        assert deletion is not None and item in deletion.work_item_ids
        rebuild_work_item_rollup(session=session, work_item_id=item)
    saved = WorkItemCost.model_validate(store.saved(item))
    assert saved == store.line(item)
    assert (saved.outcome, saved.sessions, saved.usd_priced) == ("merged", 1, 1_000)


def test_a_work_item_left_with_no_session_record_keeps_its_saved_key(store):
    item = store.item()
    store.agent("build", item, "build", model="glm-flash-5-3")
    store.merge(item)
    assert store.saved(item)["key"] == cost_line_key("build")
    store.drop_records(item, "build")
    saved = WorkItemCost.model_validate(store.saved(item))
    assert (saved.key, saved.sessions) == (cost_line_key("build"), 0)
    assert saved == store.line(item)
    # A key from before the work item's ID changed stays across a rebuild too.
    store.save_key(item, cost_line_key("wi_7"))
    with write_transaction(db_uri=store.db_uri) as session:
        rebuild_work_item_rollup(session=session, work_item_id=item)
    assert store.saved(item)["key"] == cost_line_key("wi_7")
    assert store.line(item).key == cost_line_key("wi_7")


def test_a_work_item_with_no_session_record_first_saves_under_its_own_id(store):
    item = store.item()
    # A work item made after the UUID revision has no line key of an older ID.
    with read_transaction(db_uri=store.db_uri) as session:
        assert session.get(FactoryWorkItemRow, item).line_key is None
    store.agent("build", item, "build", model="glm-flash-5-3")
    store.drop_records(item, "build")
    assert store.saved(item) is None
    assert store.line(item).key == cost_line_key(item)
    store.close(item)
    assert (store.saved(item)["key"], store.saved(item)["sessions"]) == (cost_line_key(item), 0)


def test_a_combined_work_item_names_its_target_by_the_targets_line_key(store):
    target = store.item()
    store.agent("target-build", target, "build", model="glm-flash-5-3")
    item = store.item()
    store.agent("build", item, "build", model="glm-flash-5-3", minute=5)
    with write_transaction(db_uri=store.db_uri) as session:
        session.get(FactoryWorkItemRow, item).combined_into = target
    # A target with a session record is keyed by its first session.
    assert store.line(item).combined_into == cost_line_key("target-build")
    # With none and no saved line, by its own ID.
    store.drop_records(target, "target-build")
    assert store.line(item).combined_into == cost_line_key(target)
    # With a saved line, by the key that line holds.
    store.close(target)
    store.save_key(target, cost_line_key("wi_7"))
    assert store.line(item).combined_into == cost_line_key("wi_7")


def test_a_migrated_work_item_keeps_its_old_key_after_its_saved_line_clears(store):
    item = store.item()
    store.agent("build", item, "build", model="glm-flash-5-3")
    store.drop_records(item, "build")
    store.migrated(item, "wi_7")
    store.close(item, "merged")
    assert store.saved(item)["key"] == cost_line_key("wi_7")
    # A reopened pull request clears the saved line, and the next merge saves it again under the same key.
    store.close(item, "open")
    assert store.saved(item) is None
    store.close(item, "merged")
    assert store.saved(item)["key"] == cost_line_key("wi_7")


def test_a_migrated_work_item_left_with_no_session_record_keeps_its_saved_key_over_its_line_key(store):
    item = store.item()
    store.agent("build", item, "build", model="glm-flash-5-3")
    store.merge(item)
    assert store.saved(item)["key"] == cost_line_key("build")
    # The UUID revision gives every older work item the key of its old ID, which this saved line never held.
    store.migrated(item, "wi_7")
    store.drop_records(item, "build")
    assert store.saved(item)["key"] == cost_line_key("build")
    assert store.line(item).key == cost_line_key("build")


def test_a_work_item_with_a_session_record_is_keyed_by_its_first_session_over_its_saved_key(store):
    item = store.item()
    store.agent("build", item, "build", model="glm-flash-5-3")
    store.drop_records(item, "build")
    store.migrated(item, "wi_7")
    store.close(item, "merged")
    assert store.saved(item)["key"] == cost_line_key("wi_7")
    # A late agent on the closed work item gives it a first session again, and that session keys its line.
    store.agent("review", item, "review", model="glm-5-3", minute=30)
    assert store.saved(item)["key"] == cost_line_key("review")
    assert store.line(item).key == cost_line_key("review")


def test_a_migrated_work_item_combined_into_a_migrated_target_names_the_targets_later_key(store):
    target = store.item()
    store.agent("target-build", target, "build", model="glm-flash-5-3")
    store.drop_records(target, "target-build")
    item = store.item()
    store.agent("build", item, "build", model="glm-flash-5-3", minute=5)
    store.drop_records(item, "build")
    with write_transaction(db_uri=store.db_uri) as session:
        session.get(FactoryWorkItemRow, item).combined_into = target
    store.migrated(target, "wi_9")
    store.migrated(item, "wi_4")
    # The target has no session record and no saved line, so the combined line names the key of its old ID.
    store.close(item, "combined")
    assert store.saved(item)["combined_into"] == cost_line_key("wi_9")
    # The target's own line, saved later, gets that same key.
    store.close(target, "merged")
    assert store.saved(target)["key"] == store.saved(item)["combined_into"]


def _rollup_write_sites() -> Counter:
    """Each write to ``factory_work_item_rollups`` in the app, by file and function."""
    # insert_for is the dialect helper that builds an INSERT for SQLite or PostgreSQL, so it counts as an insert.
    verbs = {"update", "insert", "insert_for", "delete", "_increment"}
    found: Counter = Counter()
    for path in sorted((ROOT / "cowork").rglob("*.py")):
        relative = path.relative_to(ROOT).as_posix()
        if relative.startswith("cowork/factory/alembic/"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        modules, names = set(), set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "cowork.factory":
                modules |= {alias.asname or alias.name for alias in node.names if alias.name == "measurement_rollup_tables"}
            elif isinstance(node, ast.ImportFrom) and node.module == "cowork.factory.measurement_rollup_tables":
                names |= {alias.asname or alias.name for alias in node.names if alias.name == "items"}
            elif isinstance(node, ast.Import):
                modules |= {alias.asname for alias in node.names
                            if alias.name == "cowork.factory.measurement_rollup_tables" and alias.asname}

        def is_items(node: ast.expr) -> bool:
            return (isinstance(node, ast.Attribute) and node.attr == "items"
                    and isinstance(node.value, ast.Name) and node.value.id in modules) or (
                isinstance(node, ast.Name) and node.id in names)

        parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func
                verb = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
                writes = verb in verbs and (
                    any(is_items(arg) for arg in node.args) or (isinstance(func, ast.Attribute) and is_items(func.value))
                )
            else:
                writes = (isinstance(node, ast.Constant) and isinstance(node.value, str)
                          and "factory_work_item_rollups" in node.value
                          and any(word in node.value.upper() for word in ("UPDATE ", "INSERT ", "DELETE ")))
            if not writes:
                continue
            owner = node
            while owner in parents and not isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)):
                owner = parents[owner]
            function = owner.name if isinstance(owner, (ast.FunctionDef, ast.AsyncFunctionDef)) else "<module>"
            found[(relative, function)] += 1
    return found


def test_every_write_to_a_work_items_rollup_goes_through_the_one_that_saves_its_line():
    # A new write calls update_work_item_rollup, so a closed work item's saved line keeps up.
    assert _rollup_write_sites() == Counter({
        ("cowork/factory/measurement_rollups.py", "update_work_item_rollup"): 1,
        # Creates the row with no outcome, then calls update_work_item_rollup.
        ("cowork/factory/measurement_rollups.py", "ensure_work_item_rollup"): 1,
        # The saved line itself.
        ("cowork/factory/work_item_cost.py", "save_cost_line"): 2,
    })


def test_a_build_agent_on_the_harness_default_lists_the_models_it_was_served(store):
    item = store.item()
    store.agent("build", item, "build", model=None, served=("claude-opus-5-5", "claude-sonnet-5-5", "claude-opus-5-5"))
    line = store.line(item)
    assert (line.model, line.default_served) == (HARNESS_DEFAULT, ["claude-opus-5-5", "claude-sonnet-5-5"])


def test_a_debug_work_item_counts_under_its_debug_agent(store):
    item = store.item("debug")
    store.agent("build", item, "build", model="glm-flash-5-3")
    store.agent("debug", item, "debug", model="gpt-6-luna", minute=3)
    assert (store.line(item).model, store.line(item).model_basis) == ("gpt-6-luna", "debug")


def test_a_work_item_with_no_build_agent_counts_under_its_largest_served_spend_or_tokens(store):
    item = store.item("general")
    store.agent("answer", item, "answer", harness="anton")
    store.request("answer", "mindshub_air", 5)
    store.request("answer", "glm-5-3", 9)
    assert (store.line(item).model, store.line(item).model_basis) == ("glm-5-3", "most_spend")
    unpriced = store.item("general")
    store.agent("answer-2", unpriced, "answer", harness="anton")
    store.request("answer-2", "glm-5-3", None, output=5)
    store.request("answer-2", "glm-flash-5-3", None, output=50)
    assert (store.line(unpriced).model, store.line(unpriced).model_basis) == ("glm-flash-5-3", "most_tokens")


def test_a_failover_counts_under_the_served_model_and_concealed_tiers_are_summed(store):
    item = store.item()
    store.agent("build", item, "build", model="glm-flash-5-3")
    store.request("build", "glm-5-3", 100, served_model="glm-5-3")
    store.request("build", "mindshub_air", 7)
    line = store.line(item)
    assert [(part.model, part.usd_priced) for part in line.served] == [("glm-5-3", 100), ("mindshub_air", 7)]
    assert (line.other_models, line.usd_concealed) == ({"glm-5-3": 100}, 7)


def test_a_redo_sessions_model_counts_as_another_models_spend(store):
    item = store.item()
    store.agent("build", item, "build", model="glm-flash-5-3")
    store.agent("redo", item, "build", model="glm-5-3", minute=5, redo_of="build")
    store.agent("review", item, "review", model="claude-sonnet-5-5", minute=9)
    store.request("build", "glm-flash-5-3", 100)
    store.request("redo", "glm-5-3", 40)
    store.request("redo", "glm-flash-5-3", 3)
    store.request("review", "claude-sonnet-5-5", 20)
    line = store.line(item)
    assert (line.model, line.other_models) == ("glm-flash-5-3", {"glm-5-3": 40})


def test_mindshubs_total_differs_from_factorys_price_by_the_rate_gap_after_a_failover(store):
    with write_transaction(db_uri=store.db_uri) as session:
        import_prices(session=session, entries=load_snapshot(), effective_from=SNAPSHOT_DATE)
    tokens = Tokens(output=10_000)
    with read_transaction(db_uri=store.db_uri) as session:
        # MindsHub bills the alias the agent asked for; Factory prices the model that answered.
        at_opus = price_request(session=session, request=PricingRequest(
            route="mindshub", model="claude-opus-5-5", requested_model="gpt-sol-6-1", tokens=tokens)).usd_list
        at_sol = price_request(session=session, request=PricingRequest(
            route="mindshub", model="gpt-6.1-sol", requested_model="gpt-sol-6-1", tokens=tokens)).usd_list
    assert at_opus and at_sol and at_opus != at_sol
    item = store.item()
    store.agent("build", item, "build", model="gpt-sol-6-1")
    store.request("build", "claude-opus-5-5", at_opus, served_model="claude-opus-5-5", output=tokens.output)
    store.merge(item)
    with write_transaction(db_uri=store.db_uri) as session:
        store_mindshub_total(session=session, session_id="build",
                             total=MindshubTotal(usd_micros=at_sol, unpriced_requests=0, truncated=False))
    (row,) = cost_per_task([WorkItemCost.model_validate(store.saved(item))])
    assert (row.usd_priced, row.usd_mindshub_total) == (at_opus, at_sol)
    assert row.usd_mindshub_minus_priced == at_sol - at_opus
    assert row.other_models == {"claude-opus-5-5": at_opus}


def test_a_hook_turn_with_no_request_record_is_telemetry_missing(store):
    item = store.item()
    store.agent("build", item, "build", model="claude-sonnet-5-5")
    store.request("build", "claude-sonnet-5-5", 100, turn=0)
    store.turn("build", 0)
    store.turn("build", 1)
    store.turn("build", 2, source="engine")
    line = store.line(item)
    assert (line.telemetry_missing_turns, line.unpriced_requests, line.fully_priced) == (1, 0, False)


def test_mindshub_figures_sum_the_served_sessions_and_stay_empty_for_a_key_paid_agent(store):
    item = store.item()
    store.agent("build", item, "build", model="glm-flash-5-3")
    store.request("build", "glm-flash-5-3", 1_000)
    store.merge(item)
    with write_transaction(db_uri=store.db_uri) as session:
        store_mindshub_total(session=session, session_id="build",
                             total=MindshubTotal(usd_micros=1_200, unpriced_requests=2, truncated=True))
    saved = WorkItemCost.model_validate(store.saved(item)).mindshub
    assert (saved.usd_total, saved.unpriced_requests, saved.truncated_sessions, saved.usd_priced_same_sessions) == (
        1_200, 2, 1, 1_000,
    )
    anton = store.item("general")
    store.agent("anton", anton, "answer", harness="anton")
    store.request("anton", "claude-sonnet-5-5", 42)
    assert store.line(anton).mindshub.usd_total is None


def test_a_line_holds_ids_and_no_title_branch_or_user(store):
    item = store.item()
    store.agent("build", item, "build", model="glm-flash-5-3")
    text = store.line(item).model_dump_json()
    for kept_out in (TITLE, "fix-the-flaky-login-test", OWNER, "https://"):
        assert kept_out not in text


@pytest.mark.sqlite_only
def test_the_command_opens_the_store_read_only(store):
    with read_only_connection(database=store.path) as connection, Session(bind=connection) as session:
        assert read_cost_lines(session=session).lines == []
        with pytest.raises(sa.exc.OperationalError, match="readonly"):
            session.execute(sa.text("CREATE TABLE written (x INTEGER)"))
    absent = store.path.with_name("absent.db")
    with pytest.raises(sa.exc.OperationalError), read_only_connection(database=absent):
        pass
    assert not absent.exists()


@pytest.mark.sqlite_only
def test_pooled_line_files_give_the_rows_the_store_gives(store, tmp_path, capsys):
    item = store.item()
    store.agent("build", item, "build", model="glm-flash-5-3")
    store.request("build", "glm-flash-5-3", 1_000)
    store.merge(item)
    open_item = store.item()
    store.agent("build-2", open_item, "build", model="glm-flash-5-3", minute=1)
    store.request("build-2", "glm-flash-5-3", 500)
    store.agent("coordinator", None, "coordinator", model="claude-sonnet-5-5", minute=2)
    store.request("coordinator", "claude-sonnet-5-5", 77)

    assert main(["work-items", "--db", str(store.path)]) == 0
    lines = CostLines.model_validate_json(capsys.readouterr().out)
    assert [line.key for line in lines.lines] == [cost_line_key("build"), cost_line_key("build-2")]
    assert [(spend.key, spend.usd_priced) for spend in lines.coordinators] == [(cost_line_key("coordinator"), 77)]
    first, summary = tmp_path / "a.json", tmp_path / "summary.zip"
    first.write_text(lines.model_dump_json())
    with zipfile.ZipFile(summary, "w") as archive:
        archive.writestr("summary.json",
                         json.dumps({"counts": {}, "cost_lines": lines.model_dump(mode="json")}))

    assert main(["cost-per-task", "--db", str(store.path), "--json"]) == 0
    from_store = json.loads(capsys.readouterr().out)
    assert main(["cost-per-task", "--lines", str(first), str(summary), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == from_store
    (row,) = from_store["rows"]
    assert (row["work_items"], row["finished"], row["open"], row["usd_priced"]) == (2, 1, 1, 1_500)
    assert from_store["spend_in_no_work_item"]["usd_priced"] == 77

    assert main(["cost-per-task", "--db", str(store.path)]) == 0
    printed = capsys.readouterr().out
    assert "small_fix · glm-flash-5-3" in printed and "ENG-1; org/repo#1" in printed
    assert main(["cost-per-task", "--db", str(store.path), "--since", "2026-12-08"]) == 0
    assert "small_fix" not in capsys.readouterr().out


def test_a_difference_that_rounds_to_zero_prints_unsigned():
    assert [_usd(micros) for micros in (-49, -60, -12_340, 0, 49, None)] == [
        "$0.0000", "-$0.0001", "-$0.0123", "$0.0000", "$0.0000", "-",
    ]


@pytest.mark.sqlite_only
def test_the_command_refuses_a_store_at_another_factory_revision(store, capsys):
    with write_transaction(db_uri=store.db_uri) as session:
        session.execute(sa.text("DELETE FROM alembic_version_factory"))
        session.execute(sa.text("INSERT INTO alembic_version_factory (version_num) VALUES ('4288dc9d35bd')"))
    assert main(["cost-per-task", "--db", str(store.path)]) == 2
    error = capsys.readouterr().err
    assert "holds factory revision 4288dc9d35bd" in error and "make dev" in error


def test_the_command_names_a_store_or_file_it_cant_read_in_one_line(tmp_path, capsys):
    absent = tmp_path / "absent.db"
    assert main(["cost-per-task", "--db", str(absent)]) == 2
    assert capsys.readouterr().err.strip() == f"{absent} doesn't exist. Pass a store's cowork.db, such as ~/.cowork-factory/cowork.db."
    assert not absent.exists()
    text, empty = tmp_path / "notes.txt", tmp_path / "empty.zip"
    text.write_text("not json")
    with zipfile.ZipFile(empty, "w") as archive:
        archive.writestr("readme.md", "no lines")
    for path, reason in ((text, "holds no cost lines"), (empty, "holds 0 JSON files")):
        assert main(["cost-per-task", "--lines", str(path)]) == 2
        error = capsys.readouterr().err
        assert error.count("\n") == 1 and str(path) in error and reason in error


def test_dropped_draft_keeps_tickets_and_its_first_session_sets_the_cost_window(store):
    from cowork.factory.lifecycle_contracts import Confirmation
    from cowork.factory.work_item_lifecycle import transition, undo_group

    item = store.item()
    with write_transaction(db_uri=store.db_uri) as db:
        db.get(FactoryWorkItemRow, item).created_at = START - timedelta(days=40)
    dropped = transition(db_uri=store.db_uri, owner=OWNER, ids=[item], action="drop", choice=Confirmation())
    assert store.saved(item)["tickets"] == [{"provider": TICKET.provider, "ref": TICKET.ref}]
    undo_group(db_uri=store.db_uri, owner=OWNER, undo_token=dropped.undo_token)
    store.agent("first", item, "build", minute=3)
    assert store.line(item).started_at == START + timedelta(minutes=3)


@pytest.mark.sqlite_only
def test_upgrade_repairs_exported_cost_metadata_for_previously_dropped_drafts(store):
    from alembic import command
    from cowork.factory.connection_rules import migration_engine
    from cowork.factory.lifecycle_contracts import Confirmation
    from cowork.factory.lineage import factory_alembic_config
    from cowork.factory.work_item_lifecycle import transition, undo_group

    draft, started = store.item(), store.item()
    for key in (draft, started):
        with write_transaction(db_uri=store.db_uri) as db:
            db.get(FactoryWorkItemRow, key).created_at = START - timedelta(days=40)
        drop = transition(db_uri=store.db_uri, owner=OWNER, ids=[key], action="drop", choice=Confirmation())
        if key == started:
            undo_group(db_uri=store.db_uri, owner=OWNER, undo_token=drop.undo_token)
            store.agent("first", key, "build", minute=5)
    # A legacy record naming this item, owner, project and kind still needs a verified reservation.
    store.agent("ambiguous", None, "build")
    with write_transaction(db_uri=store.db_uri) as db:
        unmatched = db.get(FactorySessionRecordRow, "ambiguous")
        unmatched.started_by, unmatched.work_item_id = "flow_step", draft
    engine = migration_engine(db_uri=store.db_uri)
    try:
        with engine.begin() as conn:
            config = factory_alembic_config()
            config.attributes["connection"] = conn
            command.downgrade(config, "6b35af0c1ed8")
            conn.exec_driver_sql("""
                UPDATE factory_work_item_rollups SET source_refs = '[]', cost_line = json_set(cost_line, '$.tickets', json('[]')),
                    started_at = (SELECT created_at FROM factory_work_items WHERE id = work_item_id)
                WHERE work_item_id IN (?, ?)
            """, (draft, started))
    finally:
        engine.dispose()
    run_factory_migrations(db_uri=store.db_uri)
    assert store.saved(draft)["tickets"] == [{"provider": TICKET.provider, "ref": TICKET.ref}]
    assert store.line(started).started_at == START + timedelta(minutes=5)
    with read_transaction(db_uri=store.db_uri) as db:
        unmatched = db.get(FactorySessionRecordRow, "ambiguous")
        assert not unmatched.verified_launch_item and unmatched.outcome == "running"
