"""The receipt a work item keeps of its latest Close, Drop or Reopen (``FactoryWorkItemRow.lifecycle_receipt``).

The column stays JSON. ``read_receipt`` validates what a row stores into ``LifecycleReceipt``, and ``stored_receipt``
dumps a receipt back. A field set to None is left out of the stored JSON. The SQL that reads a key by its JSON path
finds the key whenever the receipt holds a value for it, even an empty one: ``json_type(lifecycle_receipt, '$.ends')``
in ``work_item_close_ends.ending_agents`` and ``'$.cleanup_stops'`` in ``work_item_cleanup_stops.stopped_holders``.
An ``ends`` or ``cleanup_stops`` whose last entry was removed is set to None, so it leaves the stored JSON
(``work_item_close_ends.settle_in_transaction``, ``work_item_cleanup_stops.release_stopped_writer``). Reading ignores
a key the model doesn't name.
"""

from typing import Any, NamedTuple

from pydantic import AwareDatetime, BaseModel, Field

from cowork.factory.contract import StopHow


class FirstStart(BaseModel):
    """The first agent's start proposal that a Drop withdrew, which its Reopen opens again."""

    ask_id: str
    opened_seq: int


class ReceiptFolder(NamedTuple):
    """A worktree folder the close checked, stored as ``[resource_id, branch, worktree_id]``."""

    resource_id: str
    branch: str
    worktree_id: str


class CleanupStop(BaseModel):
    """The Stop that a confirmed close sent an agent whose checkout the close removes, bound to its launch and its
    stop attempt."""

    launch_seq: int
    attempt_id: str


class RequestedStop(CleanupStop):
    """The Stop that a confirmed close sent an agent, and how the agent stops."""

    how: StopHow


class CleanupReceipt(BaseModel):
    """The confirmed retry of a deferred cleanup, which removes folders and changes no state."""

    selection: str
    confirmation_token: str | None = None
    operation_id: str | None = None


class LifecycleReceipt(BaseModel):
    """What the latest Close, Drop or Reopen of a work item confirmed, and what its close still owes."""

    #: The selection and action of the request (``work_item_lifecycle._selection_key``).
    selection: str | None = None
    confirmation_token: str | None = None
    operation_id: str | None = None
    #: The first agent's start proposal that a Drop withdrew: the work item's own, or the coordinator's that started it.
    first_start: FirstStart | None = None
    #: The worktree folders the close checked. None when the receipt names no list, which limits nothing.
    folders: list[ReceiptFolder] | None = None
    #: The launch of each agent that ran at the close.
    launches: dict[str, int | None] = Field(default_factory=dict)
    #: The launch of each agent at rest at the close, which it ends without listing it (``work_item_lifecycle._at_rest``).
    finished: dict[str, int | None] = Field(default_factory=dict)
    #: The Stop that the close offered each running agent (``lifecycle_contracts.StopCapability``), or None when it
    #: could offer none. It reads as a string, so a receipt that names a Stop no launch offers now still reads, and
    #: matches no Stop a launch offers.
    stop_capabilities: dict[str, str | None] = Field(default_factory=dict)
    #: When the close committed.
    closed_at: AwareDatetime | None = None
    #: The launch of each agent the close still ends (``work_item_close_ends``).
    ends: dict[str, int] | None = None
    #: The Stop the close's confirm sent each agent, which a retry of that Stop must repeat (``stop_commands``).
    requested_stops: dict[str, RequestedStop] = Field(default_factory=dict)
    #: The Stops whose stopped agent releases its folders to the close's cleanup (``work_item_cleanup_stops``).
    cleanup_stops: dict[str, CleanupStop] | None = None
    #: The follow-up launches whose skill snapshots the cleanup keeps (``tray_reopen.retain_followup_skills``).
    retained_skills: list[str] = Field(default_factory=list)
    #: The confirmed retry of a deferred cleanup.
    cleanup: CleanupReceipt | None = None


def read_receipt(*, stored: dict[str, Any] | None) -> LifecycleReceipt:
    """The receipt a work item row stores, validated. A row that holds none reads as an empty receipt, which names no
    close and owes nothing."""
    return LifecycleReceipt() if stored is None else LifecycleReceipt.model_validate(stored)


def stored_receipt(*, receipt: LifecycleReceipt | None) -> dict[str, Any] | None:
    """The JSON a work item row stores for ``receipt``, with every value the receipt doesn't hold left out."""
    return None if receipt is None else receipt.model_dump(mode="json", exclude_none=True)
