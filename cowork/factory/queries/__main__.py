"""Run the cost reads from a checkout.

    uv run python -m cowork.factory.queries cost-per-task --db ~/.cowork-factory/cowork.db
    uv run python -m cowork.factory.queries codex-turn-costs --db ~/.cowork-factory/cowork.db
    uv run python -m cowork.factory.queries work-items --db <store>/cowork.db > lines.json
    uv run python -m cowork.factory.queries work-items --db <store>/cowork.db --owner <user id>
    uv run python -m cowork.factory.queries cost-per-task --lines lines.json summary.zip

``--db`` opens the store read-only (SQLite ``mode=ro``), so the command takes
no write lock and writes nothing, even while the app runs. It reads every
account's lines, and with ``--owner`` only that account's, as the account's
usage summary holds them. ``--lines`` reads
the cost lines that ``work-items`` printed, or a usage summary, as its .zip
or its JSON, which holds them under ``cost_lines``. It counts each work
item once across the files, with its line from the newest file.
"""

from __future__ import annotations

import argparse
import json
import sys
import zipfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, date, datetime
from pathlib import Path

from sqlmodel import Session, select

from cowork.factory.cost_line_contracts import CostLines
from cowork.factory.lineage import factory_heads, factory_script
from cowork.factory.measurement_rollups import get_turn_rollup
from cowork.factory.models import FactorySessionRecordRow, FactoryTurnRecordDataRow
from cowork.factory.queries.contracts import CostPerTaskRow
from cowork.factory.queries.cost_per_task import by_served_model, cost_per_task, estimates, pool, unassigned
from cowork.factory.start import read_only_connection
from cowork.factory.work_item_cost import read_cost_lines

COMMANDS = ("cost-per-task", "by-served-model", "estimates", "work-items", "codex-turn-costs")


class UnreadableInput(Exception):
    """A store or a file of cost lines that the command can't read."""


class StoreNotAtHead(UnreadableInput):
    """The store's factory revision isn't the one this checkout reads."""


@contextmanager
def _checked_store(*, path: Path) -> Iterator[Session]:
    database = path.expanduser()
    if not database.is_file():
        raise UnreadableInput(f"{database} doesn't exist. Pass a store's cowork.db, such as ~/.cowork-factory/cowork.db.")
    with read_only_connection(database=database) as connection, Session(bind=connection) as session:
        held = factory_heads(connection=connection)
        expected = tuple(sorted(factory_script().get_heads()))
        if held != expected:
            raise StoreNotAtHead(
                f"{path} holds factory revision {', '.join(held) or 'none'}, and this checkout reads "
                f"{', '.join(expected)}. Start the app from this checkout once (make dev) so it migrates the store, "
                "or check out the commit that last ran on it, then run this again."
            )
        yield session


def read_store(
    path: Path, *, since: datetime | None, until: datetime | None, owner_user_id: str | None = None,
) -> CostLines:
    with _checked_store(path=path) as session:
        return read_cost_lines(session=session, since=since, until=until, owner_user_id=owner_user_id)


def _codex_turn_costs(*, path: Path, since: datetime | None, until: datetime | None) -> int:
    """Compare the vendor's turn estimates with the recorded requests, in micro-USD."""
    turn = FactoryTurnRecordDataRow
    query = select(turn.session_id, turn.turn_index).join(
        FactorySessionRecordRow, FactorySessionRecordRow.session_id == turn.session_id,
    ).where(FactorySessionRecordRow.agent == "codex_tab")
    if since is not None:
        query = query.where(turn.began_at >= since)
    if until is not None:
        query = query.where(turn.began_at < until)
    rows = []
    failed = False
    with _checked_store(path=path) as session:
        for session_id, turn_index in session.exec(query.order_by(turn.session_id, turn.turn_index)):
            totals = get_turn_rollup(session=session, session_id=session_id, turn_index=turn_index)
            if totals is None:
                continue
            failed |= totals.vendor_comparison_passed is False
            rows.append({
                "session_id": session_id, "turn_index": turn_index, "vendor_turn_usd": totals.vendor_turn_usd,
                "usd_priced": sum(part.usd_priced for part in totals.slices),
                "unpriced_requests": sum(part.unpriced_requests for part in totals.slices),
                "gap_micro_usd": totals.vendor_gap_usd, "tolerance_micro_usd": totals.vendor_tolerance_usd,
                "passed": totals.vendor_comparison_passed,
            })
    _print_json(rows)
    return int(failed)


def _file_text(path: Path) -> str:
    """A file's JSON: the file itself, or the one JSON file inside a usage summary's .zip."""
    if not zipfile.is_zipfile(path):
        return path.read_text(encoding="utf-8")
    with zipfile.ZipFile(path) as archive:
        members = [name for name in archive.namelist() if name.endswith(".json")]
        if len(members) != 1:
            raise UnreadableInput(f"{path} holds {len(members)} JSON files, and a usage summary holds one.")
        return archive.read(members[0]).decode("utf-8")


def read_files(paths: Sequence[Path], *, since: datetime | None, until: datetime | None) -> CostLines:
    files = []
    for path in paths:
        try:
            body = json.loads(_file_text(path))
            files.append(CostLines.model_validate(body.get("cost_lines", body) if isinstance(body, dict) else body))
        except (OSError, ValueError, zipfile.BadZipFile) as error:
            reason = str(error).splitlines()[0]
            raise UnreadableInput(f"{path} holds no cost lines this checkout reads: {reason}") from error
    return pool(files, since=since, until=until)


def _moment(value: str) -> datetime:
    """An ISO date (midnight UTC) or an ISO time with its zone."""
    try:
        return datetime.combine(date.fromisoformat(value), datetime.min.time(), tzinfo=UTC)
    except ValueError:
        moment = datetime.fromisoformat(value)
        if moment.tzinfo is None:
            raise argparse.ArgumentTypeError(f"{value!r} needs a zone, such as 2026-12-07T00:00Z") from None
        return moment


def _usd(micros: int | None) -> str:
    if micros is None:
        return "-"
    shown = round(micros / 1_000_000, 4)
    return f"{'-' if shown < 0 else ''}${abs(shown):,.4f}"


def _model(row: CostPerTaskRow) -> str:
    model = row.model or "no model"
    return f"{model} ({', '.join(row.default_served)})" if row.default_served else model


def _print_cost_per_task(lines: CostLines) -> None:
    for row in cost_per_task(lines.lines):
        print(f"{row.kind or 'no kind'} · {_model(row)}")
        print(
            f"  work items {row.work_items}, finished {row.finished}, accepted {row.accepted}, "
            f"abandoned {row.abandoned}, open {row.open}"
        )
        print(
            f"  spend {_usd(row.usd_priced)}, per finished work item {_usd(row.usd_per_finished)}, "
            f"{row.left_out} work item{'' if row.left_out == 1 else 's'} left out, "
            f"{row.unpriced_requests} unpriced requests, telemetry missing on {row.telemetry_missing}"
        )
        floor = " (a floor)" if row.mindshub_floor else ""
        print(
            f"  MindsHub's estimate {_usd(row.usd_mindshub_total)}{floor}, "
            f"{row.mindshub_unpriced_requests} MindsHub-unpriced requests, "
            f"MindsHub estimate minus Factory list prices for those sessions (all payers and calls) "
            f"{_usd(row.usd_mindshub_minus_priced)}, concealed tiers and Jev {_usd(row.usd_concealed)}"
        )
        print(f"  working hours {row.working_hours:.2f}, reverts {row.reverts}, follow-ups {row.follow_ups}")
        if row.other_models:
            print("  other models: " + ", ".join(f"{model} {_usd(usd)}" for model, usd in row.other_models.items()))
        for item in row.items:
            tickets = ", ".join(ticket.ref for ticket in item.tickets) or "no ticket"
            prs = ", ".join(f"{pr.repo}#{pr.number}" for pr in item.prs) or "no PR"
            print(f"    {item.work_item_id} {item.outcome or 'open'}: {tickets}; {prs}")
    spend = unassigned(lines.coordinators)
    print(
        f"Spend in no work item: {_usd(spend.usd_priced)} over {spend.sessions} coordinator sessions, "
        f"{spend.unpriced_requests} unpriced requests"
    )


def _print_json(payload: object) -> None:
    print(json.dumps(payload, indent=2))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m cowork.factory.queries", description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=COMMANDS, help="work-items prints the cost lines as JSON, with or without --json")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--db", type=Path, help="a store's cowork.db, opened read-only")
    source.add_argument("--lines", type=Path, nargs="+", help="cost line files from one or more stores")
    parser.add_argument("--since", type=_moment, help="first start counted, an ISO date or time")
    parser.add_argument("--until", type=_moment, help="first start not counted, an ISO date or time")
    parser.add_argument("--json", action="store_true", help="print the typed rows as JSON")
    parser.add_argument("--owner", help="with --db, only this account's work items and coordinators")
    args = parser.parse_args(argv)
    if args.owner is not None and not args.db:
        parser.error("--owner filters a store's records and requires --db")

    window = {"since": args.since, "until": args.until}
    try:
        if args.command == "codex-turn-costs":
            if not args.db:
                parser.error("codex-turn-costs reads individual turns and requires --db")
            if args.owner is not None:
                parser.error("codex-turn-costs reads every account's turns and takes no --owner")
            return _codex_turn_costs(path=args.db, **window)
        if args.db:
            lines = read_store(args.db, **window, owner_user_id=args.owner)
        else:
            lines = read_files(args.lines, **window)
    except UnreadableInput as error:
        print(error, file=sys.stderr)
        return 2
    if args.command == "work-items":
        _print_json(lines.model_dump(mode="json"))
        return 0
    if args.command == "cost-per-task" and not args.json:
        _print_cost_per_task(lines)
        return 0
    if args.command == "cost-per-task":
        _print_json({"rows": [row.model_dump(mode="json") for row in cost_per_task(lines.lines)],
                     "spend_in_no_work_item": unassigned(lines.coordinators).model_dump(mode="json")})
        return 0
    rows = by_served_model(lines.lines) if args.command == "by-served-model" else estimates(lines.lines)
    if args.json:
        _print_json([row.model_dump(mode="json") for row in rows])
        return 0
    for row in rows:
        print(" · ".join(f"{name} {value}" for name, value in row.model_dump(mode="json").items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
