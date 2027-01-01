"""A work item's lifecycle receipt reads and stores through one model (``lifecycle_receipt``)."""

from datetime import UTC, datetime, timedelta

from sqlmodel import col, select

from cowork.factory.dialect import json_type_of
from cowork.factory.lifecycle_receipt import CleanupReceipt, LifecycleReceipt, ReceiptFolder, read_receipt, stored_receipt
from cowork.factory.models import FactoryWorkItemRow
from cowork.factory.work_item_close_ends import CLOSE_UNDO_GRACE, undo_toast_ends
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item
from cowork.factory.write_path import read_transaction, write_transaction

CLOSED_AT = datetime(2026, 12, 1, 9, 30, tzinfo=UTC)


def test_a_stored_receipt_reads_back_and_ignores_keys_it_does_not_name():
    stored = {
        "selection": "chosen", "confirmation_token": None, "operation_id": "op", "first_start": None,
        "folders": [["api", "factory-test", "wt_1"]], "launches": {"agent": 3}, "finished": {},
        "stop_capabilities": {"agent": None}, "closed_at": CLOSED_AT.isoformat(), "ends": {"agent": 3},
        "requested_stops": {"agent": {"launch_seq": 3, "attempt_id": "attempt", "how": "wrap_up"}},
        "a_key_from_elsewhere": True,
    }
    receipt = read_receipt(stored=stored)
    assert receipt.folders == [ReceiptFolder("api", "factory-test", "wt_1")]
    assert receipt.closed_at == CLOSED_AT and receipt.stop_capabilities == {"agent": None}
    assert read_receipt(stored=stored_receipt(receipt=receipt)) == receipt
    assert "a_key_from_elsewhere" not in stored_receipt(receipt=receipt)
    assert read_receipt(stored=None) == LifecycleReceipt() and stored_receipt(receipt=None) is None


def test_the_sql_that_reads_a_key_by_its_path_finds_it_whenever_the_receipt_holds_a_value(
    factory_home, factory_work_item_project,
):
    """``ending_agents`` and ``stopped_holders`` choose their work items by ``json_type`` of ``ends`` and
    ``cleanup_stops``, which finds a key whenever the receipt holds a value for it, even an empty one. An ``ends`` or
    ``cleanup_stops`` whose last entry was removed leaves the stored JSON (``settle_in_transaction``,
    ``release_stopped_writer``), so the SQL finds it no more."""
    uri = factory_home.db_uri
    receipts = {
        "owes": LifecycleReceipt(closed_at=CLOSED_AT, ends={"agent": 1}, cleanup_stops={}),
        "settled": LifecycleReceipt(closed_at=CLOSED_AT, ends=None, cleanup_stops=None),
    }
    ids = {}
    for name, receipt in receipts.items():
        item = create_work_item(db_uri=uri, owner_user_id="owner", project_id=factory_work_item_project,
                                item=WorkItemCreate(title=name))
        ids[item.id] = name
        with write_transaction(db_uri=uri) as db:
            db.get(FactoryWorkItemRow, item.id).lifecycle_receipt = stored_receipt(receipt=receipt)
    with read_transaction(db_uri=uri) as db:
        def holding(key: str) -> set[str]:
            return {ids[i] for i in db.exec(select(FactoryWorkItemRow.id).where(
                json_type_of(db, col(FactoryWorkItemRow.lifecycle_receipt), key) == "object")).all()}
        assert holding("ends") == {"owes"}
        assert holding("cleanup_stops") == {"owes"}


def test_the_undo_ends_15_seconds_after_a_close_that_offers_one():
    closed = LifecycleReceipt(closed_at=CLOSED_AT)
    assert CLOSE_UNDO_GRACE == timedelta(seconds=15)
    assert undo_toast_ends(receipt=closed, undo_token="group") == CLOSED_AT + timedelta(seconds=15)
    # No Undo token, a cleanup-only retry and a receipt from before closes recorded their time hold no folders.
    assert undo_toast_ends(receipt=closed, undo_token=None) is None
    retried = closed.model_copy(update={"cleanup": CleanupReceipt(selection="chosen")})
    assert undo_toast_ends(receipt=retried, undo_token="group") is None
    assert undo_toast_ends(receipt=LifecycleReceipt(), undo_token="group") is None
