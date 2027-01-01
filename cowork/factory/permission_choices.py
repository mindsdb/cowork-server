"""What a permission card offers beside Allow once and Deny, and the answer each choice sends back.

The sidecar builds an ask's choices from the agent's own request and stores them on its ``Grant``. The window
answers with a choice's ``decision`` alone, never with a rule of its own. What each choice changes in the agent
stays with the hold that answers it. Mirrored in cowork's src/renderer/cowork/factory/asks/types.ts.
"""

from __future__ import annotations

from typing import Final, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

from cowork.coding.command_approvals import CommandWarning

#: An allow that outlasts its request. Each one ends with the agent's session, and an ask offers each at most once.
LastingAllow = Literal[
    # No more asks for the commands, the tool or the site the choice names.
    "allow_rule",
    # No more asks for this same request, such as these files or this host.
    "allow_session",
    # Reads from the folder the choice names.
    "allow_reads",
    # Reads and writes in the folder the choice names.
    "allow_folder",
    # Every file edit.
    "allow_edits",
    # Every file edit, and the folder the choice names.
    "allow_edits_folder",
    # The agent's own auto mode.
    "allow_auto",
]
#: An answer to a permission ask: Allow once, Deny, or one of the ask's own choices.
PermissionDecisionName = Literal["allow_once", "deny", LastingAllow]

#: Every decision that lets the request run. A reader that asks "was this allowed?" reads this set.
ALLOWS: Final[frozenset[str]] = frozenset({"allow_once", *get_args(LastingAllow)})

#: Why a choice allows more than its words suggest. The card shows the warning and asks for a second click. A command
#: rule's warning is Code mode's own (``CommandWarning``), and a folder adds its two.
ChoiceWarning = Literal[CommandWarning, "whole_disk", "home_folder"]


class PermissionChoice(BaseModel):
    """One lasting allow the agent's own prompt offers. The window words it, in its own language, from the decision
    and what it keeps."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: LastingAllow
    #: What the choice allows from then on: each rule, folder or site. Empty for a mode.
    keeps: list[str] = Field(default_factory=list)
    warning: ChoiceWarning | None = None
