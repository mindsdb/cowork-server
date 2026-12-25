from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

from cowork.api.v1.endpoints import coding
from cowork.coding.contracts import WorkspaceReasonCode
from cowork.coding.control_errors import (
    EngineRecordsDeleted, ModelDiscoveryAuthenticationError, ModelDiscoveryUnavailableError, StateConflict,
)
from cowork.coding.run_recovery import NoEligibleComputer
from cowork.coding.run_state import InvalidRunTransition
from cowork.coding.workspace import GitIdentityMissingError, WorkspaceError
from cowork.coding.workspace_mode import WorkspaceModeUnavailable
from cowork.coding.pending_removals import PendingRemovals
from cowork.coding import pending_removals


@pytest.mark.parametrize(
    ("exc", "status_code"),
    [
        (KeyError("Task not found"), 404),
        (ValueError("/goal pause does not accept an objective"), 400),
        (StateConflict("Code Project already exists"), 409),
        (StateConflict("Skill source already exists"), 409),
        (StateConflict("That repository branch is already in the Skills Library"), 409),
        (InvalidRunTransition("Task Run cannot move from completed to running"), 409),
        (NoEligibleComputer("No online computer can access every resource"), 409),
        (WorkspaceError("The selected folder cannot be inspected"), 409),
    ],
)
def test_http_error_separates_invalid_input_from_state_conflicts(exc: Exception, status_code: int) -> None:
    assert coding._http_error(exc).status_code == status_code


def test_cleanup_status_and_retry_after_a_background_failure(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    pending = PendingRemovals(tmp_path / "pending")
    folder = tmp_path / "folder"
    folder.mkdir()
    remove = pending_removals.force_remove
    monkeypatch.setattr(pending_removals, "force_remove", lambda _: None)
    monkeypatch.setattr(coding, "_service", lambda: SimpleNamespace(
        workspaces=SimpleNamespace(pending_removals=pending),
    ))
    pending.discard(folder)
    assert pending.wait(30)
    assert coding.workspace_cleanup().model_dump() == {"failed": 1, "running": False}
    monkeypatch.setattr(pending_removals, "force_remove", remove)
    coding.retry_workspace_cleanup()
    assert pending.wait(30)
    assert coding.workspace_cleanup().model_dump() == {"failed": 0, "running": False}


def test_workspace_inspection_translates_typed_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_path: str) -> None:
        raise WorkspaceError("The selected folder cannot be inspected")

    monkeypatch.setattr(coding, "_service", lambda: SimpleNamespace(inspect_workspace=fail))

    with pytest.raises(HTTPException) as raised:
        coding.inspect_workspace("/unavailable")

    assert raised.value.status_code == 409
    assert raised.value.detail == "The selected folder cannot be inspected"


def test_model_authentication_failure_has_actionable_copy_and_stable_code() -> None:
    error = coding._http_error(ModelDiscoveryAuthenticationError("Sign in again"))

    assert error.status_code == 401
    assert error.detail == "Sign in again"
    assert error.headers == {"X-MindsHub-Error-Code": "coding_model_authentication_failed"}


def test_unreadable_model_list_is_a_bad_gateway_with_plain_copy() -> None:
    error = coding._http_error(ModelDiscoveryUnavailableError("Couldn't load models from MindsHub. Try again."))

    assert error.status_code == 502
    assert error.detail == "Couldn't load models from MindsHub. Try again."
    assert error.headers == {"X-MindsHub-Error-Code": "coding_model_list_unreadable"}


def test_unknown_upstream_failure_remains_a_safe_500() -> None:
    request = httpx.Request("GET", "https://api.mindshub.ai/v1/models")
    response = httpx.Response(503, request=request)

    error = coding._http_error(
        httpx.HTTPStatusError("unavailable", request=request, response=response)
    )

    assert error.status_code == 500
    assert error.detail == "Coding operation failed"


def test_a_missing_git_identity_is_a_409_with_a_stable_code_the_desktop_can_act_on() -> None:
    error = coding._http_error(GitIdentityMissingError(["user.name", "user.email"], detail="Author identity unknown"))

    assert error.status_code == 409
    assert error.headers == {"X-MindsHub-Error-Code": "git_identity_missing"}
    assert error.detail.startswith("Git needs your name and email before it can commit on this computer.")


def test_a_factory_agent_whose_records_were_deleted_is_a_409_with_a_stable_code() -> None:
    error = coding._http_error(EngineRecordsDeleted("This agent's records were deleted, so it can't continue."))

    assert error.status_code == 409
    assert error.headers == {"X-MindsHub-Error-Code": "records_deleted"}


def test_git_identity_routes_read_and_fill_the_global_identity(monkeypatch: pytest.MonkeyPatch) -> None:
    from cowork.coding.contracts import GitIdentity, GitIdentityRequest

    calls: list = []
    workspaces = SimpleNamespace(
        git_identity=lambda: GitIdentity(name=None, email="ian@example.invalid"),
        set_git_identity=lambda name, email: calls.append((name, email)) or GitIdentity(name=name, email="ian@example.invalid"),
    )
    monkeypatch.setattr(coding, "_service", lambda: SimpleNamespace(workspaces=workspaces))

    assert coding.git_identity().missing == ["user.name"]
    assert coding.set_git_identity(GitIdentityRequest(name="  Ian Unsworth ", email="new@example.invalid")).name == "Ian Unsworth"
    assert calls == [("Ian Unsworth", "new@example.invalid")]


# gemini advertises three levels; gpt is deliberately absent from the listing, so
# the gateway remains the judge for it.
LEVELS = SimpleNamespace(ids=["gemini", "kimi"], efforts={"gemini": {"efforts": ["low", "medium", "high"], "default": "high"}})


def _settings_with(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(coding, "_settings", lambda _session, _scope: SimpleNamespace(minds_url="https://api.mindshub.ai/v1", coding_agent_model="gpt"))
    monkeypatch.setattr(coding, "cached_minds_models", lambda _url, **_kw: LEVELS)


def test_a_project_default_effort_its_model_lacks_is_refused_before_saving(monkeypatch: pytest.MonkeyPatch) -> None:
    from cowork.coding.project_models import ProjectUpdateRequest

    _settings_with(monkeypatch)
    saved: list = []
    projects = SimpleNamespace(
        get=lambda _id: SimpleNamespace(default_model="gemini"),
        update=lambda *args: saved.append(args),
    )
    monkeypatch.setattr(coding, "_service", lambda: SimpleNamespace(projects=projects))

    with pytest.raises(HTTPException) as raised:
        coding.update_code_project("p1", ProjectUpdateRequest(default_reasoning_effort="max"), session=None, scope=None)

    assert raised.value.status_code == 400
    assert raised.value.detail == 'Reasoning effort "max" isn\'t available for gemini. It offers: low, medium, high.'
    assert saved == []


def test_a_project_default_effort_its_model_offers_is_saved(monkeypatch: pytest.MonkeyPatch) -> None:
    from cowork.coding.project_models import ProjectUpdateRequest

    _settings_with(monkeypatch)
    projects = SimpleNamespace(
        get=lambda _id: SimpleNamespace(default_model="gpt"),
        update=lambda project_id, body: {"id": project_id, "default_reasoning_effort": body.default_reasoning_effort},
    )
    monkeypatch.setattr(coding, "_service", lambda: SimpleNamespace(projects=projects))

    # gemini's levels apply when the same request moves the project onto gemini.
    with pytest.raises(HTTPException):
        coding.update_code_project("p1", ProjectUpdateRequest(default_model="gemini", default_reasoning_effort="max"), session=None, scope=None)
    # gpt isn't in the listing, so the gateway remains the judge and the save goes through.
    assert coding.update_code_project("p1", ProjectUpdateRequest(default_reasoning_effort="max"), session=None, scope=None)["default_reasoning_effort"] == "max"


def test_task_controls_check_the_effort_against_the_model_they_switch_to(monkeypatch: pytest.MonkeyPatch) -> None:
    from cowork.coding.contracts import SessionUpdateRequest

    _settings_with(monkeypatch)
    applied: list = []
    service = SimpleNamespace(
        get_session=lambda _id: SimpleNamespace(model="gpt"),
        update_session_config=lambda session_id, body: applied.append((session_id, body.reasoning_effort)),
    )
    monkeypatch.setattr(coding, "_service", lambda: service)

    with pytest.raises(HTTPException) as raised:
        coding.update_session("s1", SessionUpdateRequest(model="gemini", reasoning_effort="max"), session=None, scope=None)
    assert raised.value.status_code == 400

    coding.update_session("s1", SessionUpdateRequest(model="gemini", reasoning_effort="low"), session=None, scope=None)
    assert applied == [("s1", "low")]


def test_switching_models_clears_a_stored_effort_the_new_model_lacks(monkeypatch: pytest.MonkeyPatch) -> None:
    from cowork.coding.contracts import SessionUpdateRequest

    _settings_with(monkeypatch)
    applied: list = []
    stored = SimpleNamespace(model="gpt", reasoning_effort="max")
    service = SimpleNamespace(
        get_session=lambda _id: stored,
        update_session_config=lambda _id, body: applied.append(
            (body.model, body.reasoning_effort, "reasoning_effort" in body.model_fields_set)
        ),
    )
    monkeypatch.setattr(coding, "_service", lambda: service)

    # kimi offers no levels and gemini doesn't offer "max": both clear it.
    coding.update_session("s1", SessionUpdateRequest(model="kimi"), session=None, scope=None)
    coding.update_session("s1", SessionUpdateRequest(model="gemini"), session=None, scope=None)
    # A model missing from the listing leaves the gateway to judge, so the level stays.
    coding.update_session("s1", SessionUpdateRequest(model="unlisted"), session=None, scope=None)
    stored.reasoning_effort = "high"
    coding.update_session("s1", SessionUpdateRequest(model="gemini"), session=None, scope=None)

    assert applied == [
        ("kimi", None, True),
        ("gemini", None, True),
        ("unlisted", None, False),
        ("gemini", None, False),
    ]


def test_a_refused_workspace_mode_names_its_reason_and_folder() -> None:
    error = coding._http_error(WorkspaceError(
        "Café: This folder isn't a Git repository", reason=WorkspaceReasonCode.not_a_repository, folder="Café",
    ))

    assert error.status_code == 409
    assert error.headers == {"X-MindsHub-Error-Code": "not_a_repository", "X-MindsHub-Error-Folder": "Caf%C3%A9"}
    unsupported = coding._http_error(WorkspaceModeUnavailable("No", WorkspaceReasonCode.in_place_other_computer))
    assert unsupported.status_code == 400
    assert unsupported.headers == {"X-MindsHub-Error-Code": "in_place_other_computer"}
    assert coding._http_error(WorkspaceError("Choose an existing local folder")).headers is None
