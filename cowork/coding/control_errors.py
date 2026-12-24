class StateConflict(ValueError):
    """A well-formed request that the target's current state does not allow."""


class EngineRecordsDeleted(StateConflict):
    """Code's refusal to resume or continue a Factory Codex agent whose records were deleted
    (``cowork.factory.records_delete.refuse_deleted_engine_thread``), and the Factory's refusal to give such an
    agent its branch back (``cowork.factory.branch_worktrees.reacquire``)."""

    #: The ``X-MindsHub-Error-Code`` the coding routes answer with, so the window words it in its own language.
    code = "records_deleted"

    #: Its only message, a fixed text that a route can answer without reading the exception.
    message = "This agent's records were deleted, so it can't continue. Start a new agent."

    def __init__(self, message: str = message) -> None:
        super().__init__(message)


class StaleProjectSettings(StateConflict):
    """Code's refusal to save a Project's settings from a draft read at an older ``settings_revision``
    (``cowork.coding.project_service.CodeProjectService.update``): someone saved the Project since."""

    #: The ``X-MindsHub-Error-Code`` the coding routes answer with, so the window tells this refusal from the
    #: Project's other 409s, which say what to fix.
    code = "settings_changed"

    #: Its only message.
    message = "Project settings changed. Reload the project and apply your changes again."

    def __init__(self, message: str = message) -> None:
        super().__init__(message)


class CardNoLongerPending(KeyError):
    """Code's saved card is not the one a broker is closing, so Code records no close.

    A broker has already replied to the engine when its ``on_close`` raises this.
    """


class TrayQuestionPending(StateConflict):
    """A human must answer the pending question before Code can start a Library instruction."""


class InstructionQueueFull(RuntimeError):
    """The running task already holds its maximum number of queued instructions."""


class NoActiveTurn(RuntimeError):
    """Code's refusal to queue an instruction behind a turn when the task runs none: the caller sends it as a new
    turn instead (``cowork.factory.engine_wrap_up``)."""

    #: Its only message, which the coding routes answer with.
    message = "There is no active turn. Send this as a new turn instead"

    def __init__(self, message: str = message) -> None:
        super().__init__(message)


class WrapUpInstruction(StateConflict):
    """Code's refusal to remove or steer the queued text of a Factory Pause's wrap-up: only Factory withdraws it
    (``cowork.coding.service_turns.CodingTurnOperations.withdraw_wrap_up``)."""

    #: Its only message, in the words of Factory's buttons: Pause asks for the note (``how: wrap_up``), and Stop
    #: ends the agent without it (``how: now``).
    message = "This is the agent's Pause. Use Stop to end it without its note."

    def __init__(self, message: str = message) -> None:
        super().__init__(message)


class UnconfirmedCancellation(RuntimeError):
    """The local turn accepted its cancellation but delivery could not be confirmed.

    ``turn_ended_under_stop`` is the flag a confirmed Stop reports
    (``cowork.coding.service_turns.StoppedTurn``), so the cancel route still
    reconciles a Factory writer after its 502 (``cowork.api.v1.endpoints.coding.cancel``).
    """

    def __init__(self, message: str, *, turn_ended_under_stop: bool) -> None:
        super().__init__(message)
        self.turn_ended_under_stop = turn_ended_under_stop


class ModelDiscoveryAuthenticationError(RuntimeError):
    """MindsHub rejected the credential used to discover coding models."""

    code = "coding_model_authentication_failed"


class ModelDiscoveryUnavailableError(RuntimeError):
    """MindsHub answered the model list request with a body that is not JSON."""

    code = "coding_model_list_unreadable"


class RuntimeAuthenticationError(RuntimeError):
    """A runtime or delegated capability failed authentication."""


class StaleRuntimeEvent(RuntimeError):
    """A runtime event no longer belongs to the active fenced execution."""


class WaitStopped(Exception):
    """The caller stopped waiting for a runtime reply before it arrived."""
