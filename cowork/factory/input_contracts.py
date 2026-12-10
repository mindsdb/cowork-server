"""Submitted prompt offsets count Unicode code points on the wire."""

from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator

MAX_INPUT_SPANS = 128


class WindowSpan(BaseModel):
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    origin: Literal["typed", "pasted"]

    def model_post_init(self, context: Any) -> None:
        if self.end <= self.start:
            raise ValueError("invalid submitted input span")


class SubmittedInput(BaseModel):
    spans: list[WindowSpan] = Field(max_length=MAX_INPUT_SPANS)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if any(after.start < before.end for before, after in zip(self.spans, self.spans[1:])):
            raise ValueError("input spans overlap")
        return self


class TerminalPosition(BaseModel):
    conversation: str = Field(min_length=1, max_length=255)
    after_turn: int = Field(ge=0)


class TerminalSubmission(SubmittedInput, TerminalPosition):
    launch_seq: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    length: int = Field(gt=0, le=200_000)


class EngineSubmission(SubmittedInput):
    launch_seq: int
    #: The Stop attempt whose wrap-up text this is (``cowork.factory.engine_wrap_up``). Only the sidecar sets it: a
    #: window's input arrives as ``SubmittedInput`` and becomes a submission in ``prompt_origins.allow_engine_input``.
    wrap_up_attempt_id: str | None = None
