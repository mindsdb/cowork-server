"""Review's GitHub writes: the agent's inputs, the exact write the window asks its user to approve, and the private
record that binds the approval to it."""

from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from cowork.factory.source_text import strip_hidden_characters

#: The most of a reply GitHub takes in one review comment. Mirrored as REVIEW_REPLY_MAX_CHARS in cowork's
#: src/shared/factory-contract.ts.
REVIEW_REPLY_MAX_CHARS = 65_536
#: The most reviewers and teams one request names. GitHub takes 15 of each.
REVIEW_REQUEST_MAX = 15

ReviewWriteAction = Literal["reviewers", "reply", "resolve"]
#: What a review write's card records: Allow once writes, and Deny writes nothing.
ReviewWriteDecision = Literal["allow_once", "deny"]


class ReviewWriteRefusal(Exception):
    """A refusal the agent reads: a code, optionally followed by the reason after a colon."""


class _Fields(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


Repo = Annotated[str, Field(min_length=3, max_length=200, pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")]
PrNumber = Annotated[int, Field(gt=0, lt=2**31)]
#: A review thread's GraphQL node id, as github_pr_status lists it in unresolved_threads.
ThreadId = Annotated[str, Field(min_length=1, max_length=200, pattern=r"^[A-Za-z0-9_=-]+$")]
Login = Annotated[str, Field(min_length=1, max_length=39, pattern=r"^[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?$")]
TeamSlug = Annotated[str, Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.-]+$")]
ReplyBody = Annotated[str, Field(min_length=1, max_length=REVIEW_REPLY_MAX_CHARS)]


class _PrTarget(_Fields):
    repo: Repo = Field(description="The PR's repository as owner/name, as the work item lists it.")
    number: PrNumber = Field(description="The number of one of the work item's own PRs.")


class ReviewersInput(_PrTarget):
    reviewers: list[Login] = Field(
        default_factory=list, max_length=REVIEW_REQUEST_MAX, description="GitHub logins to request, each once.",
    )
    team_reviewers: list[TeamSlug] = Field(
        default_factory=list, max_length=REVIEW_REQUEST_MAX,
        description="Team slugs of the repository's organization to request, each once, such as platform.",
    )

    @model_validator(mode="after")
    def _names_someone_once(self) -> Self:
        if not self.reviewers and not self.team_reviewers:
            raise ValueError("Name at least one reviewer or team")
        for names in (self.reviewers, self.team_reviewers):
            if len({name.casefold() for name in names}) != len(names):
                raise ValueError("Name each reviewer and team once")
        return self


class ThreadReplyInput(_PrTarget):
    thread_id: ThreadId = Field(description="The review thread's id from github_pr_status's unresolved_threads.")
    body: ReplyBody = Field(description="The reply in Markdown, exactly as it should appear on GitHub.")

    @field_validator("body")
    @classmethod
    def _shows_every_character(cls, text: str) -> str:
        shown = strip_hidden_characters(text=text)
        if not shown.strip():
            raise ValueError("Give the reply some text")
        return shown


class ThreadResolveInput(_PrTarget):
    thread_id: ThreadId = Field(description="The review thread's id from github_pr_status's unresolved_threads.")


ReviewWriteInput = ReviewersInput | ThreadReplyInput | ThreadResolveInput


class _Card(_Fields):
    repo: str
    number: int
    #: The PR's page on GitHub.
    url: str
    #: The GitHub account the write posts as: the login of the Project's connection.
    login: str


class ReviewersCard(_Card):
    action: Literal["reviewers"] = "reviewers"
    reviewers: list[str]
    team_reviewers: list[str]


class _ThreadCard(_Card):
    thread_id: str
    #: The file and line the thread sits on, and its first comment's page, so the person can read it first.
    path: str
    line: int | None
    thread_url: str


class ThreadReplyCard(_ThreadCard):
    action: Literal["reply"] = "reply"
    body: str


class ThreadResolveCard(_ThreadCard):
    action: Literal["resolve"] = "resolve"


ReviewWriteCard = Annotated[ReviewersCard | ThreadReplyCard | ThreadResolveCard, Field(discriminator="action")]


class ReviewBinding(_Fields):
    """What an approval is for. It stays private on the ask's row, and the write checks it again."""

    #: The request's tool and arguments.
    fingerprint: str
    origin: str
    connection: str
    launch: int
    #: Whether a tab's permission hook opened the card, which the tool call then takes over.
    hook: bool
    #: The tool call that holds the card, or None until one takes it over.
    call_id: str | None = None
    #: True once no call may spend the answer: the hook's card no call took over, or a write that was sent.
    abandoned: bool = False
    #: A reply's target: the database id of the thread's first comment, which GitHub's REST reply takes.
    reply_to: int | None = None
