"""Code refuses a Library send to a cancelled task until the user resumes it, except the send whose go reopened the
ended Factory agent: End agent cancelled that agent's task, and the user's Reopen and Send are its resume."""

from pathlib import Path

import pytest

from cowork.coding.contracts import SessionCreateRequest, SessionStatus
from cowork.coding.control_errors import StateConflict
from cowork.factory import tray_native
from cowork.factory.input_contracts import EngineSubmission
from cowork.factory.lineage import run_factory_migrations
from tests.support.coding.service_fakes import CREDS, FakeEngine, repository, service_with, wait_for_status


@pytest.mark.parametrize("reopening", [False, True], ids=["another-send", "the-reopens-send"])
def test_only_the_reopened_agents_own_send_enters_its_cancelled_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reopening: bool,
) -> None:
    engine = FakeEngine(block_until_cancel=True)
    service = service_with(tmp_path, engine)
    created = service.create_session(
        SessionCreateRequest(path=str(repository(tmp_path)), prompt="Long turn"), CREDS, "fake", "fake-model",
    )
    assert engine.opened.wait(timeout=1)
    service.cancel(created.id)
    wait_for_status(service, created.id, SessionStatus.cancelled)
    engine.block_until_cancel = False

    db_uri = f"sqlite:///{tmp_path / 'factory.db'}"
    run_factory_migrations(db_uri=db_uri)
    service.factory_db_uri = db_uri
    monkeypatch.setattr(tray_native, "current_instruction", lambda **_: True)
    monkeypatch.setattr(tray_native, "factory_question_pending", lambda **_: False)
    asked: list[EngineSubmission] = []

    def reopening_send(*, db_uri: str, session_id: str, submission: EngineSubmission) -> bool:
        asked.append(submission)
        return reopening

    monkeypatch.setattr(tray_native, "reopening_send", reopening_send)
    submission = EngineSubmission(launch_seq=2, spans=[], tray_send_id="snd_" + "0" * 32, tray_instruction_id="i-1")
    if not reopening:
        with pytest.raises(StateConflict, match="Resume the stopped agent"):
            service.submit_turn(created.id, "The notes", CREDS, factory_input=submission)
    else:
        service.submit_turn(created.id, "The notes", CREDS, factory_input=submission)
        assert service.get_session(created.id).status != SessionStatus.cancelled
    assert asked == [submission]
