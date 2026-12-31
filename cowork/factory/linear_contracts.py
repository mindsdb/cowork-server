"""Agent inputs, the exact Linear change the window asks its user to approve, and the private record that binds it."""

from collections.abc import Mapping
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator, model_validator

from cowork.factory.source_text import strip_hidden_characters

#: The most of a title and a description Linear takes. Mirrored as LINEAR_TITLE_MAX_CHARS and
#: LINEAR_DESCRIPTION_MAX_CHARS in cowork's src/shared/factory-contract.ts, where the card stops an edit past them.
LINEAR_TITLE_MAX_CHARS = 255
LINEAR_DESCRIPTION_MAX_CHARS = 65_536

LinearWriteKind = Literal["ticket", "sub_issues", "update"]
LinearDecision = Literal["create_ticket", "create_sub_issues", "update_issue"]
#: The decision each card's Create or Update records. Not now records ``not_now`` on every card.
LINEAR_DECISIONS: Mapping[LinearWriteKind, LinearDecision] = {
    "ticket": "create_ticket", "sub_issues": "create_sub_issues", "update": "update_issue",
}
APPROVED_LINEAR_DECISIONS: frozenset[str] = frozenset(LINEAR_DECISIONS.values())

class LinearRefusal(Exception):
    """A refusal the agent reads, optionally followed by the provider's message."""


class _Fields(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


def canonical_ref(ref: str) -> str:
    """An identifier as Linear writes it, ``ENG-12``, and a UUID in its canonical form. Any other text stays as it is
    and finds no issue."""
    team, _, number = ref.partition("-")
    if (team.isascii() and team[:1].isalpha() and team.isalnum()
            and number.isascii() and number.isdigit() and not number.startswith("0")):
        return ref.upper()
    try:
        return str(UUID(ref))
    except ValueError:
        return ref


IssueRef = Annotated[str, Field(min_length=1, max_length=128), AfterValidator(canonical_ref)]
TicketTitle = Annotated[str, Field(min_length=1, max_length=LINEAR_TITLE_MAX_CHARS)]
Description = Annotated[str, Field(max_length=LINEAR_DESCRIPTION_MAX_CHARS)]


class LinearDraft(_Fields):
    """A ticket's text as the person reads it. Characters that show nothing on the card never reach Linear."""

    title: TicketTitle = Field(description="The ticket's title, at most 255 characters.")
    description: Description = Field(description="The ticket's body in Markdown, at most 65,536 characters.")

    @field_validator("title", "description")
    @classmethod
    def _shows_every_character(cls, text: str) -> str:
        return strip_hidden_characters(text=text)

    @field_validator("title")
    @classmethod
    def _title_has_text(cls, title: str) -> str:
        if not title.strip():
            raise ValueError("Give the ticket a title")
        return title


class LinearCreateInput(LinearDraft):
    description: Description = Field(default="", description=(
        "Leave it out. Cowork fills in the ticket's description from the User story, and a sub-issue's from the split."
    ))
    parent: IssueRef | None = Field(
        default=None,
        description="Build only: the work item's own Linear ticket, such as ENG-12. Leave it out for the ticket.",
    )
    part_label: str | None = Field(
        default=None, description="Build only: the label of the approved split's part, such as a. It goes with parent.",
    )

    @model_validator(mode="after")
    def _identify_part(self) -> Self:
        if (self.parent is None) != (self.part_label is None):
            raise ValueError("A sub-issue needs its parent and part label")
        return self


class DescriptionPatch(_Fields):
    old: Annotated[str, Field(min_length=1, max_length=LINEAR_DESCRIPTION_MAX_CHARS)] = Field(
        description="A passage of the issue's description as Linear holds it. It must occur exactly once.",
    )
    new: Description = Field(description="The text that takes the passage's place. Empty removes it.")

    @field_validator("new")
    @classmethod
    def _shows_every_character(cls, text: str) -> str:
        # ``old`` has to match Linear's own text, so it stays as the agent read it.
        return strip_hidden_characters(text=text)


class RelationEdit(_Fields):
    action: Literal["add", "remove"] = Field(description="Whether to add or remove the relation.")
    type: Literal["blocks", "blocked_by", "related"] = Field(
        description=(
            "How the updated issue relates to the other one: it blocks it, it is blocked by it, or they are related."
        ),
    )
    issue: IssueRef = Field(
        description="The other issue, in the same team, by its identifier, such as ENG-13, or its UUID.",
    )


class LinearUpdateInput(_Fields):
    issue: IssueRef = Field(
        description="The work item's Linear ticket or a part's sub-issue, by its identifier, such as ENG-12.",
    )
    status: Annotated[str, Field(min_length=1, max_length=255)] | None = Field(
        default=None, description="The new status, by the exact name the team's workflow gives it.",
    )
    description_patch: DescriptionPatch | None = Field(
        default=None, description="One exact replacement in the description.",
    )
    relations: list[RelationEdit] = Field(
        default_factory=list, max_length=30, description="Relations to add or remove, each named once.",
    )

    @model_validator(mode="after")
    def _has_changes(self) -> Self:
        if not (self.status or self.description_patch or self.relations):
            raise ValueError("Specify a status, description patch, or relation change")
        peers = {(edit.issue, edit.type) for edit in self.relations}
        if len(peers) != len(self.relations):
            raise ValueError("Specify each relation only once")
        return self


class _Card(_Fields):
    team: str
    #: The team's name, or None when Linear didn't give it. The key alone identifies the team, so a renamed team never
    #: voids an approval.
    team_name: str | None = Field(default=None, exclude_if=lambda value: value is None)


class LinearTicketCard(_Card):
    kind: Literal["ticket"] = "ticket"
    priority: int = Field(ge=0, le=4)
    title: TicketTitle
    #: The User story's text, without the characters a card can't draw. It follows the page while the card is open.
    description: Description
    #: The version of the User story that ``description`` is read at, which the Create names. None on a card that an
    #: earlier build opened, which no Create can answer.
    story_version: int | None = Field(default=None, exclude_if=lambda value: value is None)
    #: Whether an edit of the description takes other text off the User story. True only while the card shows the draft
    #: of a plan that was signed off before a sign-off saved it as the User story, and the page holds more than it.
    replaces_story: bool = Field(default=False, exclude_if=lambda value: not value)
    #: The text the person approved, with their edits. Only an approved card carries it, beside the text it showed.
    published: LinearDraft | None = Field(default=None, exclude_if=lambda value: value is None)


class LinearPart(_Fields):
    label: str
    title: TicketTitle
    description: Description


class LinearPartsCard(_Card):
    kind: Literal["sub_issues"] = "sub_issues"
    #: The priority every listed sub-issue gets: the work item's when the card opened.
    priority: int = Field(ge=0, le=4)
    parent: IssueRef
    parts: list[LinearPart] = Field(min_length=1)


class LinearTextChange(_Fields):
    """A status's names, or the passage a description patch replaces, never the whole description."""

    label: Literal["status", "description"]
    before: str
    after: str


class LinearRelationChange(_Fields):
    """One link between two issues, read left to right: ``left`` blocks or relates to ``right``."""

    label: Literal["relation"] = "relation"
    action: Literal["add", "remove"]
    type: Literal["blocks", "related"]
    left: IssueRef
    right: IssueRef


LinearChange = Annotated[LinearTextChange | LinearRelationChange, Field(discriminator="label")]


class LinearUpdateCard(_Card):
    kind: Literal["update"] = "update"
    issue: IssueRef
    changes: list[LinearChange] = Field(min_length=1)


LinearCard = Annotated[LinearTicketCard | LinearPartsCard | LinearUpdateCard, Field(discriminator="kind")]


class LinearBinding(_Fields):
    """What an approval is for. It stays private on the ask's row, and every write checks it again."""

    #: The request's tool and arguments, or the approved split's opening for the sub-issues card.
    fingerprint: str
    connection: str
    team: str
    launch: int
    #: Whether a tab's permission hook opened the card, which the tool call then takes over.
    hook: bool
    #: The tool call that holds the card, or None until one takes it over. The sub-issues card has none.
    call_id: str | None = None
    priority: int
    #: The ticket's version of the User story: the one its card shows, and from its Create on, the one that holds the
    #: approved description. None for the other cards, and for a ticket's card that an earlier build opened.
    story_version: int | None = None
    #: True once no call may spend the answer.
    abandoned: bool = False
    #: An update's digest of the whole description it was read against.
    description_digest: str | None = None
