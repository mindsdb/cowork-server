"""The branch and commit of the source checkout this sidecar runs from.

A dev run of the factory starts the sidecar from a cowork-server checkout,
so Factory health can name the commit that is running. The answer is read once
per process, at the factory's start, and kept: a later pull changes the files
but not the code this process loaded. A sidecar that isn't running from a git
checkout, such as a published build, answers ``None`` for both.

The read takes HEAD and the ref it names from the checkout's own git files
(``cowork.factory.lineage.checkout_head``), the same read that records the
factory lineage's commit. It runs no process, in any mode, so an inherited
``GIT_DIR`` or the like can't point it at another repository.
"""

from __future__ import annotations

import logging
import re
from functools import cache
from typing import NamedTuple

from cowork.factory.lineage import CheckoutUnreadable, checkout_head
from cowork.factory.schemas import FACTORY_BRANCH_MAX_CHARS, FACTORY_COMMIT_PATTERN

logger = logging.getLogger(__name__)

_COMMIT = re.compile(FACTORY_COMMIT_PATTERN)
_BRANCH_REF_PREFIX = "refs/heads/"


class CheckoutRevision(NamedTuple):
    #: The checked-out branch, such as ``factory-m0``; ``None`` when HEAD is
    #: detached or the sidecar isn't running from a git checkout.
    branch: str | None
    #: The full commit SHA of HEAD, or ``None`` outside a git checkout.
    commit: str | None


_NO_REVISION = CheckoutRevision(branch=None, commit=None)


@cache
def read_checkout_revision() -> CheckoutRevision:
    """The checkout's branch and commit, read once per process.

    The folder that holds the ``cowork`` package must hold the checkout's
    ``.git``. A published sidecar can sit inside some other repository, such as
    a home folder kept in git, and that repository's commit isn't the sidecar's.

    A ``.git`` that names no readable commit logs one warning and answers
    ``None`` for both, and the answer stays until the process restarts: a read
    retried later could name a commit pulled after the start. A commit in a
    SHA-256 repository answers ``None``, since the body carries 40 hex digits.
    """
    try:
        head = checkout_head()
    except CheckoutUnreadable as error:
        logger.warning(
            "Factory checkout read failed",
            extra={
                "event": "factory_checkout_read_failed",
                "reason": "unreadable",
                # The OSError or UnicodeDecodeError behind it, if any; never a path.
                "error_type": type(error.__cause__ or error).__name__,
            },
        )
        return _NO_REVISION
    if head is None:
        return _NO_REVISION
    ref = head.ref or ""
    branch = ref.removeprefix(_BRANCH_REF_PREFIX) if ref.startswith(_BRANCH_REF_PREFIX) else None
    return CheckoutRevision(
        branch=branch if branch and len(branch) <= FACTORY_BRANCH_MAX_CHARS else None,
        commit=head.commit if _COMMIT.fullmatch(head.commit) else None,
    )
