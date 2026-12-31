"""Settings picks and the resolved opening returned to the Factory Start box."""

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

from cowork.factory.ask_records import Harness
from cowork.factory.contract import ModelId
from cowork.factory.events import Effort, HarnessPick, LaunchMode, PrefillSource
from cowork.factory.work_item_contracts import WorkItemMode, WorkKind

# Mirrored in cowork's src/shared/factory-contract.ts.
FACTORY_KIND_OF_WORK_PATH = "/api/v1/factory/kind-of-work"
FACTORY_START_PREFILL_PATH = FACTORY_KIND_OF_WORK_PATH + "/prefill"
FACTORY_DEFAULT_PICKS_PATH = "/api/v1/factory/default-picks"
#: One user default per family, in Settings' order. ``codex`` is the Codex
#: engine's line, which takes MindsHub model ids and the efforts the model
#: advertises. ``codex_tab`` is the user's own Codex's line, which takes
#: Codex's own model ids and ``CodexEffort``.
DefaultFamily = Literal["claude_code", "codex", "codex_tab", "anton"]
#: Engine Start levels mirrored in cowork's src/shared/factory-contract.ts.
CODEX_START_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")


class DefaultPickWrite(BaseModel):
    """Editable fields common to a kind and the user's harness default."""

    model_config = ConfigDict(extra="forbid")

    model: ModelId | None = None
    effort: Effort | None = None
    ultracode: StrictBool = False

    def _check_claude_options(self, harness: str, launch_mode: LaunchMode | None = None) -> None:
        if harness != "claude_code" and (self.ultracode or launch_mode is not None):
            raise ValueError("Only Claude Code takes a Claude path or Ultracode")


class RecommendedPick(BaseModel):
    """The model and effort a harness recommends, with Ultracode off."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: ModelId
    effort: Effort


class UserDefaultPick(DefaultPickWrite):
    harness: DefaultFamily

    @model_validator(mode="after")
    def _check_harness(self) -> Self:
        self._check_claude_options(self.harness)
        return self


class KindPickWrite(DefaultPickWrite):
    harness: Harness
    launch_mode: LaunchMode | None = None
    mode: WorkItemMode

    @model_validator(mode="after")
    def _check_harness(self) -> Self:
        self._check_claude_options(self.harness, self.launch_mode)
        if self.harness == "claude_code" and self.launch_mode is None:
            raise ValueError("Choose a Claude path")
        return self


class KindOfWorkPick(HarnessPick):
    """One user's picks for a kind, optionally scoped to one Project."""

    id: str
    owner_user_id: str
    project_id: str | None
    work_kind: WorkKind
    # Settings edits can outlive the menu used to resolve the displayed model.
    model_alias: ModelId | None = Field(default=None, exclude_if=lambda alias: alias is None)


class ResolvedKindPick(HarnessPick):
    """The displayed pick and the effective kind row to check privately on a hand-off."""

    personal_row_behind_override: bool = Field(exclude=True)
    # When the previous agent supplies a different harness or sign-in, Auto still checks the kind's own payer.
    kind_pick: HarnessPick | None = Field(default=None, exclude=True)


class StartPrefill(BaseModel):
    """The opening shown to the user before any edits in the Start box."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    prefill: HarnessPick
    prefill_source: PrefillSource
    # Keep the family separate from the displayed release so a sign-in change can resolve it again.
    model_alias: ModelId | None = Field(default=None, exclude_if=lambda alias: alias is None)

    def for_handoff_storage(self) -> dict[str, Any]:
        opening = self.model_dump(mode="json")
        if isinstance(self.prefill, ResolvedKindPick):
            # Public openings serialize just HarnessPick. Its readers also ignore these private keys in storage.
            if self.prefill.kind_pick is not None:
                opening["prefill"]["kind_pick"] = self.prefill.kind_pick.model_dump(mode="json")
            opening["prefill"]["personal_row_behind_override"] = self.prefill.personal_row_behind_override
        return opening

    @field_validator("prefill")
    @classmethod
    def _codex_start_effort(cls, pick: HarnessPick) -> HarnessPick:
        if pick.harness == "codex_engine" and pick.effort is not None and pick.effort not in CODEX_START_EFFORTS:
            raise ValueError("Unsupported Codex Start effort")
        return pick
