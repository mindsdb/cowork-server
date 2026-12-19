"""An engine operation and a hand-off meet in engine_branch_use, without a lock Code or the Factory writer takes."""

import threading
from types import SimpleNamespace

import pytest

from cowork.coding.control_errors import StateConflict
from cowork.factory import branch_worktrees, engine_branch_use


def test_an_operation_and_a_handover_refuse_each_other_without_the_branch_lock(monkeypatch):
    checked = []
    monkeypatch.setattr(branch_worktrees, "check_branch_input", lambda *, db_uri, session_id: checked.append(session_id))
    task = SimpleNamespace(id="build", factory_owned=True)
    entered = threading.Event()

    def operate():
        with engine_branch_use.engine_workspace_use(db_uri="factory.db", task=task):
            entered.set()

    # A preview or prepare of the same work item holds the branch lock while Git runs. Code calls the
    # guard while it holds its own lock, so the guard must not wait for this one.
    with branch_worktrees.branch_operation_lock(db_uri="factory.db", work_item_id="wi_1"):
        worker = threading.Thread(target=operate)
        worker.start()
        worker.join(timeout=5)
    assert entered.is_set() and checked == ["build"]

    with engine_branch_use.engine_workspace_use(db_uri="factory.db", task=task):
        assert engine_branch_use.engine_branch_busy(db_uri="factory.db", session_id="build")
        with pytest.raises(StateConflict), engine_branch_use.engine_transfer(db_uri="factory.db", session_id="build"):
            pass
    with engine_branch_use.engine_transfer(db_uri="factory.db", session_id="build"):
        with pytest.raises(StateConflict), engine_branch_use.engine_workspace_use(db_uri="factory.db", task=task):
            pass
    assert checked == ["build", "build"]
    assert not engine_branch_use.engine_branch_busy(db_uri="factory.db", session_id="build")


def test_a_refused_check_leaves_no_operation_counted(monkeypatch):
    def refuse(*, db_uri, session_id):
        raise branch_worktrees.WorktreeHeld("worktree_not_acquired")

    monkeypatch.setattr(branch_worktrees, "check_branch_input", refuse)
    with pytest.raises(StateConflict, match="Reclaim"):
        with engine_branch_use.engine_workspace_use(db_uri="factory.db", task=SimpleNamespace(id="old", factory_owned=True)):
            pass
    assert not engine_branch_use.engine_branch_busy(db_uri="factory.db", session_id="old")
    with engine_branch_use.engine_transfer(db_uri="factory.db", session_id="old"):
        pass
