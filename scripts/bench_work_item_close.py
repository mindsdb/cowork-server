"""Time a clean Close of a work item over many repositories whose remote is GitHub, at the commit this tree holds.

The benchmark clones a public repository into ``BENCH_REPOS`` local checkouts (17 when unset), points each
checkout's ``origin`` at GitHub, gives the work item a branch and a worktree folder in each, and closes it as the
window does. Every branch matches its remote, so the close needs no confirm. It measures:

- ``answered_s``: how long the close takes to answer, which is what the window waits on;
- ``removal_s``: how long the background removal takes once the close's Undo is over;
- ``folders_gone_s``: how long after the click every folder is gone, which includes the wait for ``undo_until``.

Each close check asks GitHub for its branches once per checkout, so the times depend on the network.

Run it from the repository's root, with network access to GitHub:

    BENCH_REPOS=17 uv run --locked python -m pytest scripts/bench_work_item_close.py \\
        -p tests.conftest -p tests.factory.conftest -s -q

The two ``-p`` options load the test suite's own fixtures, which give the benchmark a throwaway home and database.
The file's name keeps CI's test runs from collecting it. Optional environment variables:

- ``BENCH_REPOS``: how many checkouts the work item spans (17 when unset).
- ``BENCH_SEED``: a bare clone of the repository to copy the checkouts from, which saves cloning it from GitHub on
  each run. Make it fresh, such as with ``git clone --bare https://github.com/mindsdb/anton.git anton.git``, so its
  branches match GitHub's.
- ``BENCH_OUT``: a JSON file the benchmark writes its times to, beside printing them.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlmodel import select

from cowork.coding.project_models import RepositoryResource
from cowork.factory import work_item_lifecycle as lifecycle
from cowork.factory.branch_ownership import branch_generation
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.lifecycle_contracts import Confirmation
from cowork.factory.models import FactoryWorkItemRow, FactoryWorktree
from cowork.factory.work_item_branch import checkout_identity
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, record_branch
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_work_item_cleanup import make_folder

#: The public repository whose clones the work item spans.
REMOTE = "https://github.com/mindsdb/anton.git"
OWNER = "owner"


class Checkout:
    """One local clone of ``REMOTE``, as ``make_folder`` reads it."""

    def __init__(self, name: str, checkout: Path) -> None:
        self.name = name
        self.checkout = checkout


def git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-c", "user.name=Bench", "-c", "user.email=bench@example.com", *args],
                          cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def seed(tmp_path: Path) -> Path:
    """The bare clone the checkouts copy: ``BENCH_SEED``, or a fresh clone of ``REMOTE``."""
    if given := os.environ.get("BENCH_SEED"):
        return Path(given)
    bare = tmp_path / "seed.git"
    git(tmp_path, "clone", "-q", "--bare", REMOTE, str(bare))
    return bare


def removed(args: dict[str, str]) -> int:
    """How many of the work item's folders the removal has taken."""
    with read_transaction(db_uri=args["db_uri"]) as db:
        rows = db.exec(select(FactoryWorktree).where(FactoryWorktree.work_item_id == args["work_item_id"])).all()
        return sum(1 for row in rows if row.removed_at is not None)


@pytest.fixture
def work_item(tmp_path, factory_home, factory_work_item_project, add_work_item_project_resources, monkeypatch):
    """A work item In progress with a branch and a worktree folder in each of ``BENCH_REPOS`` checkouts."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, OWNER)
    source = seed(tmp_path)
    checkouts = {}
    for index in range(int(os.environ.get("BENCH_REPOS", "17"))):
        name = f"repo{index:02d}"
        path = tmp_path / name
        git(tmp_path, "clone", "-q", str(source), str(path))
        git(path, "remote", "set-url", "origin", REMOTE)
        base = git(path, "symbolic-ref", "--short", "HEAD")
        git(path, "branch", "--no-track", "factory-test", base)
        checkouts[name] = Checkout(name, path)
        add_work_item_project_resources(RepositoryResource(
            id=name, name=name, source_url=f"https://github.com/example/{name}", local_path=str(path),
            default_branch=base,
        ))
    item = create_work_item(db_uri=factory_home.db_uri, owner_user_id=OWNER, project_id=factory_work_item_project,
                            item=WorkItemCreate(title="Close a work item over many repositories"))
    record_branch(db_uri=factory_home.db_uri, owner_user_id=OWNER, work_item_id=item.id, branch="factory-test",
                  created={name: datetime.now(UTC) for name in checkouts},
                  generations={name: branch_generation(c.checkout / ".git", "factory-test") for name, c in checkouts.items()},
                  checkout_receipts={name: checkout_identity(c.checkout / ".git") for name, c in checkouts.items()})
    args = {"db_uri": factory_home.db_uri, "owner": OWNER, "work_item_id": item.id}
    folders = [make_folder(args, checkout)[1] for checkout in checkouts.values()]
    with write_transaction(db_uri=factory_home.db_uri) as db:
        db.get(FactoryWorkItemRow, item.id).state = "in_progress"
    return args, folders


@pytest.mark.timeout(1800)
def test_clean_close(work_item):
    args, folders = work_item
    clicked = time.perf_counter()
    result = lifecycle.transition(db_uri=args["db_uri"], owner=OWNER, ids=[args["work_item_id"]], action="done",
                                  choice=Confirmation())
    answered = time.perf_counter() - clicked
    assert result.closed and not result.needs_confirm and result.undo_until is not None, result
    # The background removal's passes, as ``follow_pending_cleanup`` runs them. A pass inside the Undo answers when
    # the Undo ends, and the pass that answers None is the one that removed the folders.
    while True:
        started = time.perf_counter()
        due = lifecycle._pending(args["db_uri"], at=datetime.now(UTC))
        if due is None:
            removal = time.perf_counter() - started
            break
        time.sleep(max(0.0, (due - datetime.now(UTC)).total_seconds()))
    gone = time.perf_counter() - clicked
    assert removed(args) == len(folders) and not any(folder.exists() for folder in folders)
    times = {"repos": len(folders), "answered_s": round(answered, 3), "removal_s": round(removal, 3),
             "folders_gone_s": round(gone, 3)}
    print(json.dumps(times))
    if out := os.environ.get("BENCH_OUT"):
        Path(out).write_text(json.dumps(times, indent=2) + "\n")
