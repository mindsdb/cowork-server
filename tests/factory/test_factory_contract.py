"""The values desktop main mirrors in cowork's src/shared/factory-contract.ts,
and the lines the sidecar writes for it. A change to a mirrored value needs
the same change there."""

import ast
from datetime import timedelta
from pathlib import Path, PureWindowsPath
from typing import get_args

import pytest
from pydantic import TypeAdapter, ValidationError

from cowork.app_secret import SERVER_REFUSAL_PREFIX
from cowork.factory import ask_records, contract, hook_inputs, schemas, send_record_contracts, tray, tray_contracts
from cowork.factory.events import SessionLaunchingData, SessionTrustPendingData, StopReceiptReason, TraySendChangedData
from cowork.factory.library_contracts import PAGE_ID_PATTERN
from cowork.factory.schemas import WorkItemEventsPage
from cowork.factory.work_item_contracts import WRITERS


def test_the_mirrored_values():
    assert contract.FACTORY_BACKUP_SUFFIX == ".factory-backup"
    assert contract.FACTORY_BACKUP_TEMP_SUFFIX == ".factory-backup.tmp"
    assert contract.RESTORE_MARKER_SUFFIX == ".restored"
    assert contract.RESTORE_TEMP_SUFFIX == ".factory-restore.tmp"
    assert contract.SET_ASIDE_SUFFIX == ".factory-restore-old"
    assert contract.SQLITE_COMPANION_SUFFIXES == ("-journal", "-wal", "-shm")
    assert contract.FACTORY_NEWER_REFUSAL == "factory data is from a newer factory-m0 commit"
    assert SERVER_REFUSAL_PREFIX == "cowork-server: "
    assert contract.FACTORY_WORK_ITEMS_PATH == "/api/v1/factory/work-items"
    assert contract.WORK_ITEM_EVENTS_PATH == "/api/v1/factory/work-items/{work_item_id}/events"
    assert (contract.WORK_ITEM_EVENTS_DEFAULT_LIMIT, contract.WORK_ITEM_EVENTS_MAX_LIMIT) == (200, 500)
    assert list(WorkItemEventsPage.model_fields) == ["items", "as_of_seq", "epoch", "more"]
    assert get_args(contract.StartRefusal) == ("update_page_not_found", "update_page_not_in_text")
    assert PAGE_ID_PATTERN == r"^pg_[0-9a-f]{32}$"
    assert contract.FACTORY_REDIRECTS_PATH == "/api/v1/factory/sessions/{session_id}/redirects"
    assert contract.LIBRARY_MAX_BODY_BYTES == 2 * 1024 * 1024
    assert contract.LIBRARY_FOLDER_FILE_LIMIT == 50_000
    assert contract.LIBRARY_FOLDER_IMAGE_LIMIT == 50_000
    assert contract.LIBRARY_FOLDER_WALK_ENTRY_LIMIT == 1_000_000
    assert get_args(contract.LibraryFolderLimit) == ("markdown_files", "entries")
    assert get_args(contract.LibrarySkipReason) == ("too_large", "unreadable", "name", "too_many_images")
    assert contract.LIBRARY_SKIPPED_FILES_LIMIT == 1000
    assert get_args(contract.LibraryFolderRefusal) == (
        "library_folder_not_found", "library_folder_link", "library_folder_data_folder",
        "library_folder_project_folder", "library_folder_in_use", "library_folder_too_large",
        "library_folder_file_exists", "library_folder_already_set", "library_folder_unreadable",
        "library_folder_unwritable", "library_folder_too_many_entries", "library_folder_page_file_unkept",
        "library_folder_worktrees_folder", "library_folder_memory_folder", "library_folder_agent_config",
        "library_folder_images_read_only", "library_folder_images_link", "library_folder_images_not_a_folder",
        "library_folder_image_exists", "library_folder_images_unreadable", "library_folder_project_pages_changed",
    )
    assert get_args(contract.WorktreesFolderRefusal) == (
        "worktrees_folder_private", "worktrees_folder_git", "worktrees_folder_unwritable", "worktrees_folder_overlap",
        "worktrees_folder_library",
    )
    assert contract.FACTORY_PROJECT_LIBRARY_FOLDER_PATH == "/api/v1/factory/projects/{project_id}/library-folder"
    assert contract.FACTORY_PROJECT_LIBRARY_FOLDER_LISTING_PATH == (
        "/api/v1/factory/projects/{project_id}/library-folder/listing"
    )
    assert contract.FACTORY_PROJECT_LIBRARY_FOLDER_PLAN_PATH == "/api/v1/factory/projects/{project_id}/library-folder/plan"
    assert contract.LIBRARY_MAX_FILE_BYTES == 10 * 1024 * 1024
    assert contract.FACTORY_LIBRARY_PAGES_PATH == "/api/v1/factory/library/pages"
    assert contract.FACTORY_SIGNED_IN_HEADER == "X-Cowork-Factory-Signed-In"
    assert contract.SESSION_CLOSE_CHECK_PATH == "/api/v1/factory/sessions/{session_id}/close-check"
    assert contract.SESSION_CLOSE_KEEP_PATH == "/api/v1/factory/sessions/{session_id}/close-request/keep"
    assert contract.SESSION_WORKTREE_FILE_PATH == "/api/v1/factory/sessions/{session_id}/worktree-file"
    assert contract.WORKTREE_FILE_NOT_FOUND == "worktree_file_not_found"
    assert contract.FACTORY_NOTIFIER_CURSOR_PATH == "/api/v1/factory/notifier/cursor"
    assert list(contract.NotifierCursor.model_fields) == ["epoch", "last_notified_seq"]
    assert contract.REPLACED_SESSION_HEADER == "X-Factory-Replaced-Session"
    assert contract.LAUNCH_SEQ_HEADER == "X-Cowork-Launch-Seq"
    assert contract.KNOWN_EXIT_HEADER == "X-Cowork-Known-Exit"
    assert contract.SESSION_RECORDS_PATH == "/api/v1/factory/sessions/{session_id}/records"
    assert contract.SESSION_PICKS_PATH == "/api/v1/factory/sessions/{session_id}/picks"
    assert contract.SESSION_PICKS_LOCKED == "picks_locked"
    assert contract.SESSION_PICKS_EFFORT_REQUIRED == "effort_required"
    assert list(schemas.SessionPicksWrite.model_fields) == ["model", "effort", "ultracode"]
    assert list(schemas.SessionPicks.model_fields) == ["model", "effort", "ultracode"]
    assert contract.FACTORY_RECORDS_PATH == "/api/v1/factory/records"
    assert get_args(contract.RecordsDeleteRefusal) == ("agent_running", "unknown_agent")
    assert contract.PENDING_RECORDS_DELETE_MARKER == ".pending-records-delete"
    assert contract.QUARANTINE_PREFIX == "_unresolved-"
    assert contract.ORGS_FOLDER == "orgs"
    assert contract.STORE_CODING_FOLDER == "coding"
    assert contract.PROCESS_QUARANTINE_BUCKET_ENV == "COWORK_PROCESS_QUARANTINE_BUCKET"
    assert dict(contract.RECORDS_DELETE_REFUSAL_STATUS) == {"agent_running": 409, "unknown_agent": 404}
    assert contract.RECORDS_DELETE_CLEANUP_FAILED == "records_delete_cleanup_failed"
    assert contract.ERROR_CODE_HEADER == "X-MindsHub-Error-Code"
    assert get_args(contract.SaveRefusal) == (
        "page_file_unreadable", "page_file_link", "page_file_too_large", "page_file_not_text", "page_file_read_only",
        "too_large", "store_busy", "disk_full",
    )
    assert get_args(contract.FirstReadRefusal) == (
        "page_file_unreadable", "page_file_link", "page_file_too_large", "page_file_not_text", "page_file_missing",
        "store_busy", "disk_full",
    )
    assert get_args(contract.PastedImageRefusal) == (
        "too_large", "unsupported_image", "images_folder_link", "images_folder_not_a_folder", "images_folder_read_only",
        "images_folder_missing",
        "disk_full",
    )


def test_every_worktrees_folder_pick_refusal_is_raised_and_no_other_code_is():
    """No type checker runs on the sidecar, so this reads each ``WorktreeFolderError`` that Factory's code
    raises: each names one of ``WorktreesFolderRefusal`` as a literal, and each of them is raised."""
    raised = set()
    for path in Path(contract.__file__).parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "WorktreeFolderError":
                code = node.args[0] if node.args else next(word.value for word in node.keywords if word.arg == "code")
                assert isinstance(code, ast.Constant), f"{path}:{node.lineno} names its code by an expression"
                raised.add(code.value)
    assert raised == set(get_args(contract.WorktreesFolderRefusal))


def test_the_change_card_values():
    assert get_args(contract.WorkItemChangeOutcome) == ("applied", "refused", "skipped")
    assert contract.WORK_ITEM_CHANGE_REFUSALS == ("work_kind_fixed", "combine_unavailable", "split_unavailable")
    assert contract.CARD_CHANGED == "card_changed"
    assert contract.WORK_ITEM_CHANGES_PER_CARD == 20


def test_the_mirrored_anton_refusal_values():
    """The go check's and prepare's Anton refusals, which cowork's src/shared/factory-contract.ts reads under the
    same names."""
    from cowork.factory import anton_launch

    assert anton_launch.ANTON_INSTALLED_HEADER == "X-Cowork-Anton-Installed"
    assert anton_launch.ANTON_REQUIRED_HEADER == "X-Cowork-Anton-Required"
    assert anton_launch.ANTON_PROBLEM_HEADER == "X-Cowork-Anton-Problem"
    assert get_args(anton_launch.AntonProblem) == ("not_installed", "too_old", "missing_support")
    assert anton_launch.ANTON_START_UNCONFIRMED == "anton_start_unconfirmed"
    # The go check answers it with 503, so it is no GoRefusal, which desktop main reads from a 404 or 409.
    assert anton_launch.ANTON_START_UNCONFIRMED not in get_args(contract.GoRefusal)


def test_every_save_refusal_has_its_status():
    from cowork.factory.library_routes import _SAVE_REFUSALS

    assert set(_SAVE_REFUSALS) == set(get_args(contract.SaveRefusal))


def test_every_first_read_refusal_has_its_status():
    from cowork.factory.library_routes import _FIRST_READ_REFUSALS

    assert set(_FIRST_READ_REFUSALS) == set(get_args(contract.FirstReadRefusal))


def test_every_pasted_image_refusal_has_its_status():
    from cowork.factory.library_routes import _PASTED_IMAGE_REFUSALS

    assert set(_PASTED_IMAGE_REFUSALS) == set(get_args(contract.PastedImageRefusal))


def test_the_account_roots_own_code_root_is_the_mirrored_coding_folder(tmp_path, monkeypatch):
    """A records delete looks for another store's Code tasks in ``STORE_CODING_FOLDER`` of that store's folder.
    Desktop main's ``orgStoreEnv`` sets each organization's store's Code root there, and the account root's own
    Code root, the sidecar's default, is the same folder of ``COWORK_HOME``."""
    from cowork.common.settings.app_settings import get_app_settings

    monkeypatch.setenv("COWORK_HOME", str(tmp_path))
    monkeypatch.delenv("COWORK_CODING_DIR", raising=False)
    get_app_settings.cache_clear()
    try:
        assert get_app_settings().coding.root_dir == str(tmp_path / contract.STORE_CODING_FOLDER)
    finally:
        get_app_settings.cache_clear()


def test_the_agent_rows_records_deleted_flag_keeps_its_name_and_type():
    """cowork's window reads ``records_deleted`` off each Agents row (its inboxModel.ts), and its
    factory-contract.test.ts checks the same name, type and default against this sidecar. A renamed or dropped
    field would read as false on every row, so a deleted agent would show its time and cost again."""
    from cowork.factory.session_state import SessionRow

    field = SessionRow.model_fields["records_deleted"]
    assert (field.annotation, field.default) == (bool, False)
    assert field.alias is None and field.serialization_alias is None


def test_every_snapshot_agent_row_says_whether_its_launch_owes_the_start_line():
    """cowork's window needs ``owes_start_line`` to offer Start again on a Codex tab's row when desktop main holds
    no tab of the agent, as after a restart. A renamed or dropped field would read as false on every row and
    leave the agent with no Start again."""
    from cowork.factory.schemas import FactoryState, SnapshotSessionRow

    field = SnapshotSessionRow.model_fields["owes_start_line"]
    assert (field.annotation, field.is_required()) == (bool, True)
    assert field.alias is None and field.serialization_alias is None
    assert FactoryState.model_fields["sessions"].annotation == list[SnapshotSessionRow]


def test_every_snapshot_agent_row_names_the_restart_a_held_plan_approval_waits_for():
    """cowork's window reads ``plan_restart`` to start a Claude Code writer again, with that effort and Ultracode,
    once the agent has a held approval of its plan, and the relaunch then answers ``held_plan_go`` with the line and
    the approval's note to type. A renamed or dropped field would read as None on every row and leave the agent
    stopped after its plan's PostToolUse."""
    from cowork.factory.ask_records import PlanRestart
    from cowork.factory.schemas import FACTORY_API_MARKERS_DIR, SnapshotSessionRow, factory_api_markers

    assert "plan_go_held" not in SnapshotSessionRow.model_fields
    field = SnapshotSessionRow.model_fields["plan_restart"]
    assert (field.annotation, field.default) == (PlanRestart | None, None)
    assert field.alias is None and field.serialization_alias is None
    assert list(PlanRestart.model_fields) == ["effort", "ultracode"]
    assert PlanRestart.model_fields["effort"].annotation == contract.ClaudeStartEffort
    assert PlanRestart.model_fields["ultracode"].annotation is bool
    assert "plan-approval-as-shown" in factory_api_markers()
    assert (FACTORY_API_MARKERS_DIR / "plan-approval-as-shown.md").read_text(encoding="utf-8") == (
        "A writer's plan card opens on the effort and Ultracode its agent runs at, with the plan's suggestion as a "
        "hint, and Auto approves a plan as shown. An approval with a changed row gets the hook's allow, the call's "
        "PostToolUse answers continue false with a stopReason that names the restart, and a session row says "
        "plan_restart, the effort and Ultracode of that restart, in place of plan_go_held.\n"
    )
    assert list(contract.HeldPlanGo.model_fields) == ["permission_mode", "line", "note"]
    assert get_args(contract.HeldPlanGo.model_fields["permission_mode"].annotation) == ("default", "acceptEdits", "auto")
    note = contract.HeldPlanGo.model_fields["note"]
    assert (note.annotation, note.default) == (str | None, None)
    go = contract.HeldPlanGo(permission_mode="default", line=contract.PLAN_GO_LINE)
    assert go.model_dump() == {"permission_mode": "default", "line": "Your plan is approved. Go on to Code.", "note": None}
    with pytest.raises(ValidationError):
        contract.HeldPlanGo(permission_mode="plan", line=contract.PLAN_GO_LINE)


def test_the_mirrored_tray_values():
    """The tray's routes and limits, which cowork's
    src/shared/factory-contract.ts holds under the same names."""
    assert contract.FACTORY_TRAY_PATH == "/api/v1/factory/library/tray"
    assert contract.FACTORY_TRAY_NOTES_PATH == "/api/v1/factory/library/tray/notes"
    assert contract.FACTORY_TRAY_NOTE_PATH == "/api/v1/factory/library/tray/notes/{note_id}"
    assert contract.FACTORY_TRAY_SEND_PATH == "/api/v1/factory/library/tray/send"
    assert contract.FACTORY_TRAY_SENDS_PATH == "/api/v1/factory/library/tray/sends"
    assert contract.FACTORY_TRAY_DELIVERY_PATH == "/api/v1/factory/library/tray/sends/{send_id}/delivery"
    assert contract.FACTORY_TRAY_RESOLVE_PATH == "/api/v1/factory/library/tray/sends/{send_id}/resolve"
    assert contract.FACTORY_TRAY_TAKE_BACK_PATH == "/api/v1/factory/library/tray/sends/{send_id}/take_back"
    assert contract.FACTORY_TRAY_COORDINATOR_PATH == "/api/v1/factory/library/tray/sends/{send_id}/coordinator"
    assert contract.FACTORY_TRAY_PREVIEW_PATH == "/api/v1/factory/library/tray/preview"
    assert contract.TRAY_CODEX_ENGINE_MAX_CHARS == 200_000
    assert contract.TRAY_CODEX_TAB_MAX_CHARS == 1_048_576
    assert contract.TRAY_CODEX_TAB_PROMPT_MAX_BYTES == 262_144
    assert contract.TRAY_TYPED_MAX_CHARS == 16_000
    assert contract.TRAY_NOTE_MAX_CHARS == 4_000
    assert contract.TRAY_SEND_MAX_NOTES == 200
    assert contract.TRAY_LINE_MAX == 10_000_000
    assert contract.TRAY_RECENT_PROMPTS == 20
    assert contract.DIALOG_PROMPT_GRACE_SECONDS == 2
    assert contract.TRAY_DRAIN_MARGIN_SECONDS == 2
    assert contract.TRAY_SENDING_TIMEOUT_SECONDS == 120
    assert contract.FACTORY_TRAY_RELEASE_PATH == "/api/v1/factory/library/tray/sends/{send_id}/release"
    assert contract.FACTORY_TRAY_SEND_NOTES_PATH == "/api/v1/factory/library/tray/sends/{send_id}/notes"
    assert contract.FACTORY_SEND_RECORDS_PATH == "/api/v1/factory/send-records"
    assert contract.FACTORY_SEND_RECORD_PATH == "/api/v1/factory/send-records/{record_id}"
    assert contract.FACTORY_SEND_RECORD_TAKEN_PATH == "/api/v1/factory/send-records/{record_id}/taken"
    assert contract.FACTORY_QUEUED_SENDS_PATH == "/api/v1/factory/queued-sends"
    # The tray's sweep returns a lost send on the mirrored clock.
    assert tray.TRAY_SENDING_TIMEOUT == timedelta(seconds=contract.TRAY_SENDING_TIMEOUT_SECONDS)


def test_the_tray_literals_and_bodies():
    """The send states, reasons and body fields the window and desktop main
    read under these names."""
    assert get_args(tray_contracts.TraySendState) == (
        "proposed", "sending", "queued", "typed", "next_step", "read", "answered", "returned", "resolved",
        "needs_attention", "finished_unanswered",
    )
    assert get_args(tray_contracts.TrayReason) == (
        "needs_you", "no_input_state", "stopped", "unsent_text", "tab_gone",
        "stale_passage", "no_writer", "harness_not_supported", "queue_full", "engine_unavailable", "message_too_long",
        "no_coordinator", "input_not_clear", "not_delivered", "taken_back",
        "writer_paused", "taken_back_by_user", "stopped_by_hook", "open_sends_limit",
        "removed_by_user", "restarted", "switched_accounts",
        "typed_not_sent", "queued_too_long", "writer_stopped", "writer_interrupted", "writer_failed", "writer_limited",
        "turn_error", "writer_ended", "reopen_unconfirmed", "checkout_unavailable",
    )
    assert get_args(tray_contracts.TrayAttentionReason) == (
        "typed_not_sent", "queued_too_long", "tab_gone", "writer_stopped", "writer_interrupted", "writer_failed",
        "writer_limited", "turn_error", "writer_ended", "reopen_unconfirmed",
    )
    assert get_args(tray_contracts.TrayHoldReason) == (
        "needs_you", "no_input_state", "stopped", "unsent_text", "input_not_clear", "writer_paused",
    )
    assert get_args(tray_contracts.TrayRemovedReason) == ("removed_by_user", "restarted", "switched_accounts")
    assert get_args(tray_contracts.TrayQueuedReason) == (
        "unsent_text", "input_not_clear", "not_delivered", "needs_you", "no_input_state", "writer_paused",
        "open_sends_limit", "stopped",
    )
    assert tray_contracts.TRAY_REOPENABLE_REASONS == {"taken_back"}
    assert tray_contracts.TRAY_REOPENABLE_KEPT == 10
    assert get_args(tray_contracts.TrayScreenTurn) == ("idle", "working")
    assert get_args(tray_contracts.TrayTakeBackEvidence) == ("queued", "fresh", "restored", "stopped")
    assert get_args(tray_contracts.TrayRefusal) == (
        "not_found", "request_conflict", "note_not_in_tray", "delivery_conflict", "send_not_open",
        "delivery_pending", "page_check_failed", "invalid_argument", "send_queued", "send_not_queued",
        "send_not_retryable", "work_item_not_found", "reopen_unavailable", "go_used", "branch_not_held",
        "skill_unavailable", "team_sources_unreadable", "checkout_unavailable",
    )
    assert get_args(tray_contracts.TrayWriterHarness) == ("claude_code", "codex_tab", "codex_engine", "anton")
    # A page's writer runs any harness a launch names, so a harness added there reaches the tray too.
    assert get_args(tray_contracts.TrayWriterHarness) == get_args(ask_records.Harness)
    assert get_args(tray_contracts.TrayDeliveryResult) == (
        "written", "queued", "tab_gone", "taken_back", "hooks_running", "hooks_done", "removed",
    )
    assert get_args(tray_contracts.TrayDelivered) == (
        "to_type", "queued", "held", "started", "already_dispatched", "proposed",
    )
    assert get_args(tray_contracts.TrayReopenGo) == ("open", "recorded", "used")
    assert get_args(tray_contracts.TrayReopenOff) == (
        "work_item_closed", "task_deleted", "chat_deleted", "coordinator_replaced", "conversation_unknown",
        "transcript_missing", "branch_folder_removed", "branch_held", "checkout_unavailable",
    )
    assert list(tray_contracts.TrayReopen.model_fields) == ["ask_id", "opened_seq", "go", "off", "held_by"]
    assert list(tray_contracts.TrayReopenGoAnswer.model_fields) == ["decision", "opened_seq"]
    assert list(tray_contracts.TrayReopenRequest.model_fields) == [
        "send_id", "harness_version", "telemetry", "shell_effort_override", "first_run_setup", "notes",
    ]
    assert list(tray_contracts.TrayReopenAnswer.model_fields) == ["launch", "send"]
    assert get_args(tray_contracts.TrayPartKind) == ("typed", "pasted")
    assert tray_contracts.TRAY_OPEN_STATES == {
        "proposed", "sending", "queued", "typed", "next_step", "read", "answered", "needs_attention",
        "finished_unanswered",
    }
    assert tray_contracts.TRAY_RETRY_STATES == {"needs_attention", "finished_unanswered"}
    assert sorted(tray_contracts.TraySendAnswer.model_fields) == [
        "agent_name", "anton_attempt_id", "asked_since_prompt", "conversation_id", "delivered", "harness", "inline", "parts", "project_id",
        "reason", "recent_prompts", "reopen",
        "send_id", "session_id", "writer_state",
    ]
    assert sorted(tray_contracts.TrayPrompt.model_fields) == ["at", "digest", "drained_at", "queued"]
    assert sorted(tray_contracts.TrayDelivery.model_fields) == [
        "after_keys", "anton_attempt_id", "at", "entered_at", "evidence", "reason", "recipient_session_id", "result", "send_now",
        "writer_state",
    ]
    assert sorted(tray_contracts.TrayRelease.model_fields) == ["attempt_id", "recipient_session_id", "screen", "send_now"]
    assert tray_contracts.TRAY_RELEASE_ATTEMPT_ID_PATTERN == r"^ra_[0-9a-f]{32}$"
    assert sorted(tray_contracts.TrayNotesEdit.model_fields) == ["notes"]
    assert sorted(tray_contracts.TrayNoteEdit.model_fields) == ["note", "note_id"]
    assert sorted(tray_contracts.TraySendRowNote.model_fields) == ["anchor", "line", "note", "note_id"]
    assert sorted(tray_contracts.TraySendRequest.model_fields) == [
        "intent", "notes", "page_id", "screen", "summary", "thread_reply", "to",
    ]
    assert sorted(tray_contracts.TrayThreadReply.model_fields) == [
        "handoff_attempt", "line", "request_id", "revision", "text", "thread_id", "to", "to_explicit", "version",
    ]
    assert sorted(tray_contracts.TrayScreenRead.model_fields) == ["box", "session_id", "turn"]
    assert sorted(tray_contracts.TrayNoteList.model_fields) == ["coordinator", "notes", "returned", "writer"]
    assert sorted(tray_contracts.TrayWriter.model_fields) == [
        "agent_name", "closed_item_reopen", "harness", "session_id", "state",
    ]
    assert sorted(tray_contracts.TrayReturned.model_fields) == ["agent_name", "note_count", "reason", "returned_at", "send_id"]
    assert sorted(tray_contracts.TraySentPassage.model_fields) == ["anchor", "line", "note_id", "number", "resolved_version"]
    assert sorted(tray_contracts.TraySendRow.model_fields) == [
        "agent_name", "answered_at", "answered_version", "closed", "created_at", "harness", "intent", "note_count", "notes",
        "page_id", "passages", "project_id", "read_at", "reason", "reopen", "reopen_message", "reply", "resolved_at", "send_id",
        "sent_message", "sent_notes", "session_id", "state", "thread_id", "to", "updated_at", "work_item_id",
    ]
    assert sorted(TraySendChangedData.model_fields) == ["note_count", "page_id", "reason", "send_id", "state"]
    with pytest.raises(ValidationError):
        tray_contracts.TraySendRequest.model_validate({"page_id": "p", "notes": [], "to": "writer"})
    with pytest.raises(ValidationError):
        tray_contracts.TraySendRequest.model_validate(
            {"page_id": "p", "to": "writer", "session_id": "s",
             "notes": [{"note_id": "n", "resolved_version": 1, "line": 1, "number": 1}]},
        )
    with pytest.raises(ValidationError):
        tray_contracts.TraySendNote.model_validate(
            {"note_id": "n", "resolved_version": 1, "line": contract.TRAY_LINE_MAX + 1, "number": 1},
        )
    with pytest.raises(ValidationError):
        tray_contracts.TraySendNote.model_validate({"note_id": "n", "resolved_version": 1, "line": 1, "number": 0})
    with pytest.raises(ValidationError):
        tray_contracts.TrayDelivery.model_validate({"result": "queued", "reason": "tab_gone"})
    note = {"note_id": "n", "resolved_version": 1, "line": 1, "number": 1}
    assert tray_contracts.TraySendRequest.model_validate({"page_id": "p", "notes": [note]}).screen is None
    for turn in ("idle", "working"):
        request = {"page_id": "p", "notes": [note], "screen": {"session_id": "s", "turn": turn}}
        assert tray_contracts.TraySendRequest.model_validate(request).screen == tray_contracts.TrayScreenRead(
            session_id="s", turn=turn,
        )
    # A box may come under a turn the screen can't tell, as under auto mode's footer or over a draft.
    assert get_args(tray_contracts.TrayScreenBox) == ("clear", "text")
    for box in ("clear", "text"):
        for read in ({"session_id": "s", "box": box}, {"session_id": "s", "turn": None, "box": box}):
            request = {"page_id": "p", "notes": [note], "screen": read}
            assert tray_contracts.TraySendRequest.model_validate(request).screen == tray_contracts.TrayScreenRead(
                session_id="s", turn=None, box=box,
            )
    assert tray_contracts.TrayScreenRead.model_validate({"session_id": "s", "turn": "idle"}).box is None
    for refused in (
        {"session_id": "s", "turn": "busy"}, {"turn": "idle"}, {"session_id": "", "turn": "idle"},
        {"session_id": "s", "turn": "idle", "at": "2026-12-06T09:00:05Z"},
        {"session_id": "s", "box": "empty"}, {"session_id": "s", "box": "covered"},
    ):
        with pytest.raises(ValidationError):
            tray_contracts.TraySendRequest.model_validate({"page_id": "p", "notes": [note], "screen": refused})
    # A screen read travels only as a session, its turn and its box.
    with pytest.raises(ValidationError):
        tray_contracts.TraySendRequest.model_validate({"page_id": "p", "notes": [note], "screen_turn": "idle"})
    prompt = {"at": "2026-12-06T09:00:00.120Z", "digest": "0" * 64, "queued": True, "drained_at": None}
    answer = {"send_id": "s", "session_id": "t", "agent_name": "a", "harness": "claude_code", "delivered": "to_type"}
    full = tray_contracts.TraySendAnswer.model_validate({**answer, "recent_prompts": [prompt] * contract.TRAY_RECENT_PROMPTS})
    assert len(full.recent_prompts) == contract.TRAY_RECENT_PROMPTS
    with pytest.raises(ValidationError):
        tray_contracts.TraySendAnswer.model_validate(
            {**answer, "recent_prompts": [prompt] * (contract.TRAY_RECENT_PROMPTS + 1)},
        )
    drained = tray_contracts.TrayPrompt.model_validate({**prompt, "drained_at": "2026-12-06T09:00:04Z"})
    assert drained.drained_at is not None and drained.drained_at.tzinfo is not None
    assert tray_contracts.TrayPrompt.model_validate({**prompt, "queued": False}).drained_at is None
    without = [{key: value for key, value in prompt.items() if key != field} for field in ("queued", "drained_at")]
    for refused in (
        {**prompt, "digest": "A" * 64}, {**prompt, "digest": "0" * 63}, {**prompt, "at": "2026-12-06T09:00:00"},
        {**prompt, "drained_at": "2026-12-06T09:00:04"}, {**prompt, "queued": None},
        # A prompt that is not queued never drains.
        {**prompt, "queued": False, "drained_at": "2026-12-06T09:00:04Z"},
        *without,
    ):
        with pytest.raises(ValidationError):
            tray_contracts.TrayPrompt.model_validate(refused)
    taken = tray_contracts.TrayDelivery.model_validate({"result": "taken_back", "at": "2026-12-06T09:00:05.250Z"})
    assert taken.at is not None and taken.at.tzinfo is not None and taken.evidence is None
    for evidence in ("queued", "fresh", "restored", "stopped"):
        body = {"result": "taken_back", "at": "2026-12-06T09:00:05.250Z", "evidence": evidence}
        assert tray_contracts.TrayDelivery.model_validate(body).evidence == evidence
    with pytest.raises(ValidationError):
        tray_contracts.TrayDelivery.model_validate(
            {"result": "taken_back", "at": "2026-12-06T09:00:05.250Z", "evidence": "shown"},
        )
    with pytest.raises(ValidationError):
        tray_contracts.TrayDelivery.model_validate({"result": "taken_back", "at": "2026-12-06T09:00:05"})
    entered = tray_contracts.TrayDelivery.model_validate({"result": "written", "entered_at": "2026-12-06T09:00:04.900Z"})
    assert entered.entered_at is not None and entered.entered_at.tzinfo is not None
    with pytest.raises(ValidationError):
        tray_contracts.TrayDelivery.model_validate({"result": "written", "entered_at": "2026-12-06T09:00:04"})


def test_every_literal_over_the_harnesses_lists_them_in_one_order():
    """typing caches ``X | None`` by the set of a Literal's values, so a field typed with one harness Literal can
    take the order of a same-valued Literal that another module made first. An MCP tool's input schema then lists
    the harnesses in an order that depends on what the process imported before it. One order everywhere keeps each
    schema the same in every process."""
    harnesses = get_args(ask_records.Harness)
    package = Path(ask_records.__file__).resolve().parents[1]
    found: dict[str, tuple[str, ...]] = {}
    for path in sorted(package.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "Literal":
                elements = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
                values = tuple(element.value for element in elements if isinstance(element, ast.Constant))
                if set(values) == set(harnesses):
                    found[f"{path.relative_to(package.parent)}:{node.lineno}"] = values
    assert len(found) >= 2, found
    assert {place: values for place, values in found.items() if values != harnesses} == {}


def test_the_queue_s_tray_bodies():
    """A removed report names why desktop main took the send out of its
    queue, a queued one keeps desktop main's queued reasons, Send now rides
    only a written report, and ``after_keys`` only a queued one."""
    for reason in get_args(tray_contracts.TrayRemovedReason):
        assert tray_contracts.TrayDelivery.model_validate({"result": "removed", "reason": reason}).reason == reason
    for reason in get_args(tray_contracts.TrayQueuedReason):
        assert tray_contracts.TrayDelivery.model_validate({"result": "queued", "reason": reason}).reason == reason
    after_keys = {"result": "queued", "reason": "input_not_clear", "after_keys": True}
    assert tray_contracts.TrayDelivery.model_validate(after_keys).after_keys is True
    assert tray_contracts.TrayDelivery.model_validate({"result": "queued", "reason": "unsent_text"}).after_keys is False
    for refused in (
        {"result": "removed"},
        {"result": "removed", "reason": "unsent_text"},
        {"result": "queued", "reason": "removed_by_user"},
        {"result": "tab_gone", "reason": "restarted"},
        {"result": "queued", "reason": "unsent_text", "send_now": True},
        {"result": "removed", "reason": "restarted", "send_now": True},
        {"result": "written", "entered_at": "2026-12-06T09:00:04.900Z", "after_keys": True},
        {"result": "removed", "reason": "restarted", "after_keys": True},
        {"result": "tab_gone", "after_keys": True},
        {"result": "written", "entered_at": "2026-12-06T09:00:04.900Z", "writer_state": "idle"},
        {"result": "queued", "reason": "needs_you", "writer_state": "working"},
        {"result": "removed", "reason": "restarted", "writer_state": "working"},
        {"result": "tab_gone", "writer_state": "working"},
        {"result": "taken_back", "at": "2026-12-06T09:00:04.900Z", "writer_state": "working"},
    ):
        with pytest.raises(ValidationError):
            tray_contracts.TrayDelivery.model_validate(refused)
    written = {"result": "written", "entered_at": "2026-12-06T09:00:04.900Z", "send_now": True}
    assert tray_contracts.TrayDelivery.model_validate(written).send_now is True
    assert tray_contracts.TrayDelivery.model_validate(written).writer_state is None
    assert tray_contracts.TrayDelivery.model_validate({**written, "writer_state": "working"}).writer_state == "working"
    assert tray_contracts.TrayRelease.model_validate({}) == tray_contracts.TrayRelease(
        screen=None, send_now=False, attempt_id=None,
    )
    attempt = "ra_" + "0123456789abcdef" * 2
    assert tray_contracts.TrayRelease.model_validate({"attempt_id": attempt}).attempt_id == attempt
    for refused in (
        {"send_now": True, "reason": "needs_you"},
        {"attempt_id": "ra_1"},
        {"attempt_id": "ra_" + "A" * 32},
        {"attempt_id": "snd_" + "0" * 32},
    ):
        with pytest.raises(ValidationError):
            tray_contracts.TrayRelease.model_validate(refused)
    edit = {"note_id": "tn_1", "note": "x" * contract.TRAY_NOTE_MAX_CHARS}
    assert tray_contracts.TrayNotesEdit.model_validate({"notes": [edit]}).notes[0].note == edit["note"]
    assert tray_contracts.TrayNotesEdit.model_validate({"notes": [{"note_id": "tn_1", "note": None}]})
    for refused in (
        {"notes": [{"note_id": "", "note": "x"}]},
        {"notes": [{"note_id": "tn_1", "note": "x" * (contract.TRAY_NOTE_MAX_CHARS + 1)}]},
        {"notes": [{"note_id": "tn_1", "note": "x", "anchor": {}}]},
        {"notes": [{"note_id": f"tn_{index}", "note": "x"} for index in range(contract.TRAY_SEND_MAX_NOTES + 1)]},
    ):
        with pytest.raises(ValidationError):
            tray_contracts.TrayNotesEdit.model_validate(refused)


def test_the_send_record_literals_and_bodies():
    """The send record's literals and bodies desktop main writes and reads under these names."""
    records = send_record_contracts
    assert get_args(records.SendBox) == (
        "chat_view", "dock", "mail_delivery", "sign_off_delivery", "plan_delivery", "coordinator_prepare",
        "coordinator_suggest", "kept_ask", "sub_session_report",
    )
    assert records.SIGN_OFF_LINE == "Sign off is recorded. Read sign_off with work_item_get and go on."
    assert records.PLAN_APPROVED_LINE == "Your plan is approved. Read plan_review with work_item_get and go on."
    assert records.KEEP_PLANNING_LINE == (
        "Keep planning. Read the note in plan_review with work_item_get, then report your revised plan.")
    assert records.PLAN_LINES == {
        "approve_review_edits": records.PLAN_APPROVED_LINE, "send_back": records.KEEP_PLANNING_LINE}
    assert records.COORDINATOR_PREPARE_LINE == "Prepare work item {short_id} for Plan"
    assert records.COORDINATOR_SUGGEST_LINE == "Suggest a kind of work, a model and a depth for to-do {short_id}"
    assert get_args(records.SendRecordState) == (
        "queued", "written", "tab_gone", "removed", "read", "answered", "needs_attention", "finished_unanswered",
        "resolved",
    )
    assert records.SEND_RECORD_RETRY_STATES == {"needs_attention", "finished_unanswered"}
    assert records.SEND_RECORD_TEXT_STATES == {"queued", "written", "read", "needs_attention", "finished_unanswered"}
    assert records.SEND_RECORD_AFTER_STATES == {"written", "read", "needs_attention", "finished_unanswered"}
    assert get_args(records.SendRecordAttentionReason) == (
        "typed_not_sent", "queued_too_long", "writer_stopped", "writer_interrupted", "writer_failed", "writer_limited",
        "turn_error", "writer_ended",
    )
    assert get_args(records.SendRecordReason) == (
        "needs_you", "no_input_state", "stopped", "unsent_text", "input_not_clear", "writer_paused", "writer_working",
        "removed_by_user", "restarted", "switched_accounts", "not_delivered", "not_due",
        "typed_not_sent", "queued_too_long", "writer_stopped", "writer_interrupted", "writer_failed", "writer_limited",
        "turn_error", "writer_ended",
    )
    assert get_args(records.SendRecordRefusal) == (
        "not_found", "send_record_closed", "invalid_argument", "harness_not_supported", "send_record_queued",
        "send_record_not_open",
    )
    assert records.SEND_RECORD_TEXT_MAX_CHARS == contract.TRAY_TYPED_MAX_CHARS
    assert records.SEND_RECORD_ID_PATTERN == r"^rec_[0-9a-f]{32}$"
    assert sorted(records.SendRecordWrite.model_fields) == [
        "ask_id", "box", "entered_at", "kept", "mail_batch_id", "reason", "retry", "screen", "send_now", "session_id", "state",
        "text", "work_item_id", "writer_state",
    ]
    with pytest.raises(ValidationError):
        records.SendRecordWrite.model_validate({
            "state": "written", "session_id": "s", "box": "dock", "entered_at": "2026-12-14T03:00:00Z", "retry": True,
        })
    assert sorted(records.SendRecordRow.model_fields) == [
        "agent_name", "answered_at", "box", "created_at", "read_at", "reason", "record_id", "resolved_at",
        "session_id", "state", "taken_at", "text", "updated_at", "written_at",
    ]
    assert sorted(records.SendRecordAnswer.model_fields) == [
        "asked_since_prompt", "delivered", "harness", "recent_prompts", "record", "writer_state",
    ]
    assert sorted(records.SendRecordList.model_fields) == ["records"]
    assert sorted(records.QueuedSends.model_fields) == ["records", "returned", "tray"]
    base = {"session_id": "s", "box": "chat_view"}
    accepted = [
        {**base, "state": "queued", "text": "x" * records.SEND_RECORD_TEXT_MAX_CHARS},
        {**base, "state": "queued", "text": "go", "send_now": True, "screen": {"session_id": "s", "turn": "idle"}},
        {**base, "state": "written", "entered_at": "2026-12-09T09:00:00.120Z", "send_now": True},
        {**base, "state": "written", "entered_at": "2026-12-09T09:00:00.120Z", "writer_state": "working"},
        {**base, "state": "tab_gone"},
        *({**base, "state": "removed", "reason": reason}
          for reason in ("removed_by_user", "restarted", "switched_accounts", "not_delivered")),
    ]
    for body in accepted:
        records.SendRecordWrite.model_validate(body)
    for refused in (
        {**base, "state": "queued"},
        {**base, "state": "queued", "text": ""},
        {**base, "state": "queued", "text": "x" * (records.SEND_RECORD_TEXT_MAX_CHARS + 1)},
        {**base, "state": "written", "text": "go", "entered_at": "2026-12-09T09:00:00Z"},
        {**base, "state": "written"},
        {**base, "state": "written", "entered_at": "2026-12-09T09:00:00"},
        {**base, "state": "queued", "text": "go", "entered_at": "2026-12-09T09:00:00Z"},
        {**base, "state": "removed"},
        {**base, "state": "removed", "reason": "needs_you"},
        {**base, "state": "queued", "text": "go", "reason": "restarted"},
        {**base, "state": "queued", "text": "go", "reason": "not_delivered"},
        {**base, "state": "tab_gone", "reason": "not_delivered"},
        {**base, "state": "tab_gone", "send_now": True},
        {**base, "state": "removed", "reason": "restarted", "send_now": True},
        {**base, "state": "tab_gone", "screen": {"session_id": "s", "turn": "idle"}},
        {**base, "state": "written", "entered_at": "2026-12-09T09:00:00Z", "writer_state": "idle"},
        {**base, "state": "queued", "text": "go", "writer_state": "working"},
        {**base, "state": "tab_gone", "writer_state": "working"},
        {**base, "state": "removed", "reason": "restarted", "writer_state": "working"},
        {**base, "state": "queued", "text": "go", "box": "sidebar"},
        {**base, "state": "queued", "text": "go", "session_id": ""},
        {**base, "state": "queued", "text": "go", "record_id": "rec_1"},
        {**base, "state": "queued", "text": "\ud800"},
    ):
        with pytest.raises(ValidationError):
            records.SendRecordWrite.model_validate(refused)


def test_the_agent_rows_tools_cause_keeps_its_name_and_type():
    """cowork's Agents list reads ``tools_cause`` beside ``watch_cause`` off each row. A renamed or dropped
    field would read as null, so an agent that started without Cowork's tools would show none of the warning."""
    from cowork.factory.session_state import SessionRow, ToolsCause

    field = SessionRow.model_fields["tools_cause"]
    assert (field.annotation, field.default) == (ToolsCause | None, None)
    assert get_args(ToolsCause) == ("sideload_flags",)
    assert field.alias is None and field.serialization_alias is None
    assert list(SessionRow.model_fields).index("tools_cause") == list(SessionRow.model_fields).index("watch_cause") + 1


def test_end_agents_window_routes_serve_the_mirrored_paths():
    """The close check and the keep route answer at the contract's paths, under the factory's mount."""
    from fastapi.routing import APIRoute

    from cowork.server import create_app

    served = {
        (route.path, method)
        for route in create_app().routes if isinstance(route, APIRoute)
        for method in route.methods
    }
    assert (contract.SESSION_CLOSE_CHECK_PATH, "GET") in served
    assert (contract.SESSION_CLOSE_KEEP_PATH, "POST") in served


def test_the_session_continue_route_and_bodies():
    """The agent page's Continue reads and posts at the contract's path, with the answers, the delivery values and the
    refusal codes cowork's contract mirrors. A Codex engine agent whose task Code deleted gets Code's own code."""
    from fastapi.routing import APIRoute

    from cowork.coding.control_errors import EngineRecordsDeleted
    from cowork.factory.launch_routes import FACTORY_PREFIX
    from cowork.factory.router import router

    assert contract.SESSION_CONTINUE_PATH == "/api/v1/factory/sessions/{session_id}/continue"
    assert (contract.CONTINUE_NOT_DUE, contract.CONTINUE_ON_ITS_WAY, contract.CONTINUE_UNAVAILABLE) == (
        "continue_not_due", "continue_on_its_way", "continue_unavailable",
    )
    assert EngineRecordsDeleted.code == "records_deleted"
    assert get_args(contract.ContinueDelivery) == ("window", "sent")
    assert get_args(contract.ContinueLine) == ("sign_off", "skill_stop", "plan_approved", "keep_planning")
    assert list(contract.SessionContinue.model_fields) == ["due", "ask_id", "line"]
    assert list(contract.SessionContinueSent.model_fields) == ["delivery", "ask_id", "line"]
    routes = {
        method: route for route in router.routes if isinstance(route, APIRoute)
        and FACTORY_PREFIX + route.path == contract.SESSION_CONTINUE_PATH for method in route.methods
    }
    assert sorted(routes) == ["GET", "POST"]
    assert routes["GET"].response_model is contract.SessionContinue
    assert routes["POST"].response_model is contract.SessionContinueSent
    assert sorted(routes["GET"].responses) == [401, 404]
    assert sorted(routes["POST"].responses) == [401, 403, 404, 409, 503]


def test_the_next_agent_route_and_bodies():
    """The work item page's Start answers at the design's path, with the bodies and the refusal codes cowork's
    contract mirrors (``WORK_ITEM_NEXT_AGENT_PATH`` and ``NEXT_AGENT_REFUSALS``). Only ``ask_open`` names an ask,
    so a refusal without one carries no ``ask_id`` key."""
    from fastapi.routing import APIRoute

    from cowork.factory.handoff_answers import (
        DeniedDraftPrRequest, NextAgentAnswer, NextAgentRefusal, NextAgentRefused, NextAgentRequest,
    )
    from cowork.factory.schemas import DeniedDraftPr, SnapshotWorkItem, factory_api_markers
    from cowork.server import create_app

    assert contract.WORK_ITEM_NEXT_AGENT_PATH == "/api/v1/factory/work-items/{work_item_id}/next-agent"
    assert get_args(contract.NextAgentRefusalCode) == (
        "not_open", "invalid_agent", "wrong_agent", "ask_open", "redo_session_unavailable", "go_pending",
        "agent_running", "sign_off_required", "draft_pr_due", "linear_ticket_due", "skill_stop_due",
    )
    assert {code: NextAgentRefused(code).status_code for code in get_args(contract.NextAgentRefusalCode)} == {
        code: 422 if code == "invalid_agent" else 409 for code in get_args(contract.NextAgentRefusalCode)
    }
    with pytest.raises(ValidationError):
        NextAgentRefusal(error="go_changed")
    served = {
        (route.path, method)
        for route in create_app().routes if isinstance(route, APIRoute)
        for method in route.methods
    }
    assert (contract.WORK_ITEM_NEXT_AGENT_PATH, "POST") in served
    assert list(NextAgentRequest.model_fields) == ["flow_agent", "denied_draft_pr"]
    assert NextAgentRequest(flow_agent="review").denied_draft_pr is None
    assert list(DeniedDraftPrRequest.model_fields) == ["ask_id", "opened_seq", "note"]
    assert list(DeniedDraftPr.model_fields) == ["session_id", "ask_id", "opened_seq"]
    assert SnapshotWorkItem.model_fields["denied_draft_pr"].default is None
    assert "draft-pr-checks" in factory_api_markers()
    assert list(NextAgentAnswer.model_fields) == ["ask_id"]
    assert list(NextAgentRefusal.model_fields) == ["error", "ask_id"]
    assert NextAgentRefusal(error="not_open").model_dump(mode="json") == {"error": "not_open"}
    assert NextAgentRefusal(error="ask_open", ask_id="a").model_dump(mode="json") == {
        "error": "ask_open", "ask_id": "a",
    }
    with pytest.raises(ValidationError):
        NextAgentRequest.model_validate({"flow_agent": "review", "agent": "review"})


def test_the_skill_stop_marker():
    """The marker that tells the window this sidecar names a declared stop which holds its two routes."""
    from cowork.factory.schemas import FACTORY_API_MARKERS_DIR, factory_api_markers

    assert "skill-stop-holds" in factory_api_markers()
    assert (FACTORY_API_MARKERS_DIR / "skill-stop-holds.md").read_text(encoding="utf-8") == (
        "POST next-agent and POST gate answer 409 `skill_stop_due` while a stop that the current agent's skill declares "
        "waits for the person, and a new summary from the agent replaces the open stop's ask.\n"
    )


def test_the_anton_ask_wire_values():
    """cowork's Inbox answer, More time and Stop of an Anton agent send
    each of these, as its paired contract test reads them from here."""
    from fastapi.routing import APIRoute

    from cowork.api.v1.endpoints.responses import CancelRequest
    from cowork.factory.anton_asks import MORE_TIME_SECONDS
    from cowork.server import create_app
    from cowork.streaming.turn_observers import ANSWER_SOURCE_HEADER, ANSWER_SOURCE_INBOX, ASK_USER_EXTENDED_EVENT

    assert (ANSWER_SOURCE_HEADER, ANSWER_SOURCE_INBOX) == ("X-Cowork-Answer-Source", "inbox")
    assert ASK_USER_EXTENDED_EVENT == "response.ask_user_extended"
    assert MORE_TIME_SECONDS == 300
    assert contract.ASK_MORE_TIME_PATH == "/api/v1/factory/asks/{ask_id}/more-time"
    # A renamed field would be dropped from cowork's body, and Stop would cancel whatever turn runs.
    assert "expected_run_id" in CancelRequest.model_fields
    served = {
        (route.path, method)
        for route in create_app().routes if isinstance(route, APIRoute)
        for method in route.methods
    }
    assert (contract.ASK_MORE_TIME_PATH, "POST") in served


def test_the_queued_start_routes_and_bodies():
    """cowork queues a Start, cancels and holds it, and lists the ones it can start, at the mirrored paths with these
    fields (its src/shared/factory-queued-start.ts)."""
    from typing import get_args

    from fastapi.routing import APIRoute

    from cowork.factory import contract
    from cowork.factory.ask_records import (
        LaunchCheck, NextStagePick, QueuedStartClick, QueuedStartHold, QueuedStartHolder, QueuedStartView, QueuedStartWait,
    )
    from cowork.factory.queued_starts import QueuedStartAccepted, QueuedStarts, QueueStartRequest, ReadyQueuedStart
    from cowork.factory.schemas import factory_api_markers
    from cowork.server import create_app

    assert "queued-start" in factory_api_markers()
    assert contract.QUEUED_START_PATH == "/api/v1/factory/asks/{ask_id}/queued-start"
    assert contract.QUEUED_START_HOLD_PATH == "/api/v1/factory/asks/{ask_id}/queued-start/hold"
    assert contract.FACTORY_QUEUED_STARTS_PATH == "/api/v1/factory/queued-starts"
    served = {
        (route.path, method)
        for route in create_app().routes if isinstance(route, APIRoute)
        for method in route.methods
    }
    assert {
        (contract.QUEUED_START_PATH, "PUT"), (contract.QUEUED_START_PATH, "DELETE"),
        (contract.QUEUED_START_HOLD_PATH, "PUT"), (contract.FACTORY_QUEUED_STARTS_PATH, "GET"),
    } <= served
    assert get_args(QueuedStartWait) == ("turn", "ready", "background", "cut", "end_agent", "other_agent")
    assert get_args(contract.QueueStartRefusal) == (
        "ask_closed", "ask_reopened", "go_changed", "not_open", "sign_off_required", "linear_ticket_due",
        "code_worktree_unavailable", "already_queued", "not_queueable",
    )
    assert get_args(contract.QueuedGoRefusal) == ("queue_changed", "queue_waits")
    assert list(QueuedStartView.model_fields) == ["queued_at", "click", "waits_on", "holder", "task", "hold", "needs_you"]
    assert {name: field.annotation for name, field in QueuedStartClick.model_fields.items()} == {
        "pick": NextStagePick, "start_line": str | None, "warnings": list[LaunchCheck],
    }
    assert list(QueuedStartHolder.model_fields) == ["session_id", "flow_agent", "name"]
    assert list(QueuedStartHold.model_fields) == ["code", "go", "reason", "checks"]
    assert list(QueuedStartAccepted.model_fields) == [
        "acknowledged_warnings", "skill_warning_revision", "codex_checkouts", "check_context",
    ]
    assert list(QueueStartRequest.model_fields) == ["answer", "holder_session_id", "accepted", "branch_name", "ui_locale"]
    assert set(ReadyQueuedStart.model_fields) == set(QueueStartRequest.model_fields) | {
        "ask_id", "queued_at", "project_id", "work_item_id", "work_kind", "flow_agent", "part_label", "expected_holder",
    }
    assert list(QueuedStarts.model_fields) == ["ready", "waiting"]


def test_the_answer_history_route_and_body():
    """cowork's History reads the answers route at the mirrored path, and these fields of its body."""
    from fastapi.routing import APIRoute

    from cowork.factory.ask_records import Handoff
    from cowork.factory.schemas import AnsweredAsk, AnswerHistory, AnswerHistoryQuery
    from cowork.server import create_app

    assert contract.FACTORY_ANSWERS_PATH == "/api/v1/factory/answers"
    served = {
        (route.path, method)
        for route in create_app().routes if isinstance(route, APIRoute)
        for method in route.methods
    }
    assert (contract.FACTORY_ANSWERS_PATH, "GET") in served
    assert list(AnswerHistoryQuery.model_fields) == ["work_item_id", "session_id", "before", "limit"]
    assert list(AnswerHistory.model_fields) == ["asks", "next_before"]
    # The cursor is opaque to cowork: a string it passes back unchanged.
    assert AnswerHistory.model_fields["next_before"].annotation == str | None
    assert AnswerHistoryQuery.model_fields["before"].annotation == str | None
    assert list(AnsweredAsk.model_fields)[-1] == "go_pick"
    assert list(Handoff.model_fields)[-1] == "then"


def test_the_library_folder_routes_and_bodies():
    """A project's own Library folder, as cowork's src/shared/factory-contract.ts mirrors it: the
    routes the setting row calls, their bodies, a refusal's detail, and the page summary's file origin.
    The project-library-folder contract marker stands for all of them, library-folder-project-pages for the
    Save's plan and hand-over, library-skipped-files for the listing's ``skipped_files``, and
    library-folder-save-progress for the run the setting reports."""
    from fastapi.routing import APIRoute

    from cowork.factory.library_contracts import LibraryPage
    from cowork.factory.library_folder import (
        LIBRARY_FOLDER_REFUSED,
        LibraryFolderError,
        LibraryFolderLimitRefusal,
        LibraryFolderLimitRefused,
        LibraryFolderPathRefusal,
        LibraryFolderPathRefused,
        LibraryFolderPlainRefusal,
        LibraryFolderPlainRefused,
        LibraryFolderProjectRefusal,
        LibraryFolderProjectRefused,
        ProjectLibraryFolder,
        ProjectLibraryFolderListing,
        ProjectLibraryFolderPlan,
        ProjectLibraryFolderPlanRequest,
        ProjectLibraryFolderSave,
        ProjectPageFile,
        ProjectPageFileOffer,
        ProjectPageHandOver,
        SkippedFile,
    )
    from cowork.factory.library_folder_runs import LibraryFolderRun
    from cowork.factory.schemas import factory_api_markers
    from cowork.server import create_app

    assert "project-library-folder" in factory_api_markers()
    assert "library-folder-review" in factory_api_markers()
    assert "library-folder-project-pages" in factory_api_markers()
    assert "library-skipped-files" in factory_api_markers()
    assert "library-folder-save-progress" in factory_api_markers()
    served = {
        (route.path, method)
        for route in create_app().routes if isinstance(route, APIRoute)
        for method in route.methods
    }
    assert {
        (contract.FACTORY_PROJECT_LIBRARY_FOLDER_PATH, "GET"),
        (contract.FACTORY_PROJECT_LIBRARY_FOLDER_PATH, "PATCH"),
        (contract.FACTORY_PROJECT_LIBRARY_FOLDER_LISTING_PATH, "POST"),
        (contract.FACTORY_PROJECT_LIBRARY_FOLDER_PLAN_PATH, "POST"),
    } <= served
    assert list(ProjectLibraryFolder.model_fields) == [
        "project_id", "folder", "saved_at", "listed_at", "over_limit_at", "over_limit", "file_limit", "entry_limit",
        "project_page_files", "run",
    ]
    assert list(ProjectPageFile.model_fields) == ["path", "kind"]
    assert ProjectLibraryFolder.model_fields["run"].annotation == LibraryFolderRun | None
    assert list(LibraryFolderRun.model_fields) == [
        "id", "kind", "phase", "found", "total", "done", "listed", "unlisted_files", "unread_folders", "skipped_files",
        "failed_in", "reason",
    ]
    assert LibraryFolderRun.model_fields["kind"].annotation == contract.LibraryFolderRunKind
    assert LibraryFolderRun.model_fields["phase"].annotation == contract.LibraryFolderRunPhase
    assert LibraryFolderRun.model_fields["failed_in"].annotation == contract.LibraryFolderRunPhase | None
    assert LibraryFolderRun.model_fields["reason"].annotation == contract.LibraryFolderRefusal | None
    assert ProjectLibraryFolder.model_fields["over_limit"].annotation == contract.LibraryFolderLimit | None
    assert ProjectLibraryFolder.model_fields["file_limit"].default == contract.LIBRARY_FOLDER_FILE_LIMIT
    assert ProjectLibraryFolder.model_fields["entry_limit"].default == contract.LIBRARY_FOLDER_WALK_ENTRY_LIMIT
    assert list(ProjectLibraryFolderListing.model_fields) == [
        *ProjectLibraryFolder.model_fields, "listed", "unlisted_files", "unread_folders", "skipped_files",
    ]
    assert ProjectLibraryFolderListing.model_fields["skipped_files"].annotation == list[SkippedFile]
    assert list(SkippedFile.model_fields) == ["path", "reason"]
    assert SkippedFile.model_fields["reason"].annotation == contract.LibrarySkipReason
    assert list(ProjectLibraryFolderSave.model_fields) == ["folder", "hand_over"]
    assert list(ProjectPageHandOver.model_fields) == ["path", "sha256"]
    assert list(ProjectLibraryFolderPlanRequest.model_fields) == ["folder"]
    assert list(ProjectLibraryFolderPlan.model_fields) == ["project_page_files"]
    assert list(ProjectPageFileOffer.model_fields) == [
        "path", "kind", "holds_text", "sha256", "may_take", "project_page_path",
    ]
    # A refusal's detail is one of four shapes, chosen by its code, so each code carries exactly the extra the
    # desktop reads for it and no code goes without it.
    shapes = {
        LibraryFolderProjectRefused: (
            LibraryFolderProjectRefusal, ["error", "project_name", "folder", "folder_kind", "this_project"],
        ),
        LibraryFolderLimitRefused: (LibraryFolderLimitRefusal, ["error", "limit"]),
        LibraryFolderPathRefused: (LibraryFolderPathRefusal, ["error", "path"]),
        LibraryFolderPlainRefused: (LibraryFolderPlainRefusal, ["error"]),
    }
    codes = [code for group, _ in shapes.values() for code in get_args(group)]
    assert sorted(codes) == sorted(get_args(contract.LibraryFolderRefusal))
    for shape, (group, fields) in shapes.items():
        assert (list(shape.model_fields), shape.model_fields["error"].annotation) == (fields, group)
    assert LIBRARY_FOLDER_REFUSED.validate_python({"error": "library_folder_link"}).model_dump() == {
        "error": "library_folder_link",
    }
    assert LibraryFolderProjectRefused.model_fields["folder_kind"].annotation == contract.LibraryFolderClashKind
    assert get_args(contract.LibraryFolderClashKind) == ("location", "listed", "repository", "extra", "library")
    clash = {"project_name": "team", "folder": "/notes", "folder_kind": "library", "this_project": False}
    assert LibraryFolderError(code="library_folder_in_use", **clash).detail.model_dump() == {
        "error": "library_folder_in_use", **clash,
    }
    for code, extras in [
        ("library_folder_in_use", {}),
        ("library_folder_in_use", {"project_name": "team"}),
        ("library_folder_project_folder", {**clash, "folder_kind": "worktree"}),
        ("library_folder_link", {"folder": "/notes"}),
        ("library_folder_too_large", {"path": "a.md"}),
        ("library_folder_link", {"project_name": "team"}),
    ]:
        with pytest.raises(ValidationError):
            LibraryFolderError(code=code, **extras)
    assert get_args(LibraryPage.model_fields["file_origin"].annotation) == ("cowork", "folder")


def test_a_watcher_stop_names_a_folder_path_in_the_projects_library_folder():
    """A stopped watch, as cowork's ``WatcherStopped`` in library/pages.ts and the
    ``library.watcher_stopped`` event mirror it: ``largest_folder`` is a path such
    as ``reports/2026`` in a project's own folder, or ``.`` for that folder itself,
    not only a page kind."""
    from cowork.factory.events import LibraryWatcherStoppedData
    from cowork.factory.library_routes import PageList, WindowPageDetail
    from cowork.factory.library_watcher import WatcherStopStatus

    assert list(WatcherStopStatus.model_fields) == ["entries", "largest_folder"]
    assert WatcherStopStatus.model_fields["largest_folder"].annotation is str
    assert PageList.model_fields["watcher_stopped"].annotation == WatcherStopStatus | None
    assert WindowPageDetail.model_fields["watcher_stopped"].annotation == WatcherStopStatus | None
    for folder in ("findings", "reports/2026", "."):
        stop = WatcherStopStatus(entries=10_001, largest_folder=folder)
        assert LibraryWatcherStoppedData(project_id="p", **stop.model_dump()).largest_folder == folder
    with pytest.raises(ValidationError):
        LibraryWatcherStoppedData(project_id="p", entries=10_001, largest_folder="")


def test_the_redirect_bodies():
    """The body desktop main posts holds ``at`` alone, as Date.toISOString()
    writes it, and the answer holds ``recorded``."""
    sent = contract.RedirectSent.model_validate_json('{"at":"2026-12-03T09:00:00.120Z"}')
    assert sent.at.utcoffset() == timedelta(0)
    with pytest.raises(ValidationError):
        contract.RedirectSent.model_validate_json('{"at":"2026-12-03T09:00:00.120Z","text":"a line"}')
    assert contract.RedirectCounted(recorded=False).model_dump_json() == '{"recorded":false}'


def test_the_pending_records_delete_body():
    """The body pendingRecordsDeleteJson writes: the user, Date.toISOString()
    in UTC with milliseconds, and whether a process serves the store again.
    Nothing else is accepted."""
    marker = contract.PendingRecordsDelete.model_validate_json(
        '{"user_id":"user-1","requested_at":"2026-12-07T04:00:00.000Z"}'
    )
    assert marker.user_id == "user-1"
    assert marker.requested_at.utcoffset() == timedelta(0)
    # A marker from a build before served_again is a store a process can serve again.
    assert marker.served_again is True
    assert contract.PendingRecordsDelete.model_validate_json(
        '{"user_id":"user-1","requested_at":"2026-12-07T04:00:00.000Z","served_again":false}'
    ).served_again is False
    with pytest.raises(ValidationError):
        contract.PendingRecordsDelete.model_validate_json('{"user_id":"","requested_at":"2026-12-07T04:00:00.000Z"}')
    with pytest.raises(ValidationError):
        contract.PendingRecordsDelete.model_validate_json('{"user_id":"u","requested_at":"2026-12-07T04:00:00"}')
    with pytest.raises(ValidationError):
        contract.PendingRecordsDelete.model_validate_json(
            '{"user_id":"u","requested_at":"2026-12-07T04:00:00.000Z","reason":"x"}'
        )


def test_the_restore_marker_body():
    """The body restoreMarkerJson writes: Date.toISOString(), in UTC with
    milliseconds."""
    marker = contract.RestoreMarker.model_validate_json('{"restored_at":"2026-12-01T06:00:00.000Z"}')
    assert marker.restored_at.utcoffset() == timedelta(0)
    assert (marker.restored_at.year, marker.restored_at.hour) == (2026, 6)


def test_a_restore_marker_without_a_zone_is_refused():
    with pytest.raises(ValidationError):
        contract.RestoreMarker.model_validate_json('{"restored_at":"2026-12-01T06:00:00.000"}')


def test_the_refusal_line():
    line = contract.factory_newer_refusal_line(commit="abc123", revision="0a1b2c3d4e5f")
    assert line == (
        "cowork-server: factory data is from a newer factory-m0 commit: abc123 (revision 0a1b2c3d4e5f). "
        "Update this checkout to the newest factory-m0 commit and run make dev again."
    )
    assert line.startswith(SERVER_REFUSAL_PREFIX + contract.FACTORY_NEWER_REFUSAL)


def test_the_failed_migration_line():
    assert (
        contract.factory_migration_failed_line(revision="0a1b2c3d4e5f", error_class="ValueError")
        == "cowork-server: factory migration 0a1b2c3d4e5f failed: ValueError"
    )


def test_the_failed_backup_line():
    assert (
        contract.factory_backup_failed_line(error_class="OperationalError")
        == "cowork-server: factory backup failed: OperationalError"
    )


def test_the_failed_foreign_key_check_line():
    assert contract.foreign_key_check_failed_line(
        step="the start's foreign key check", tables=["messages", "schedule_runs"]
    ) == (
        "cowork-server: the start's foreign key check failed: rows in messages, schedule_runs "
        "have a foreign key that names no row"
    )


def test_stop_routes_match_the_desktop_client():
    assert contract.STOP_NOW_PATH == "/api/v1/factory/agents/stop"
    assert contract.STOP_ALL_NOW_PATH == "/api/v1/factory/agents/stop-all"
    assert contract.STOP_READY_PATH == "/api/v1/factory/agents/stop-ready"
    assert contract.STOP_OBSERVATION_PATH == "/api/v1/factory/agents/stop-observation"
    assert contract.STOP_SESSION_ID_MAX_CHARS == 255


def test_the_repository_without_remote_detail():
    """The 422 detail a work-item create or edit sends for a selected repository with no remote."""
    assert contract.RepositoryWithoutRemoteDetail(message="m", repository="r").model_dump() == {
        "code": "repository_without_remote", "message": "m", "repository": "r",
    }


def test_the_extra_folders_values():
    """A Project's extra folders, as the window saves them and desktop main reads its launch answers."""
    assert contract.FACTORY_PROJECT_EXTRA_FOLDERS_PATH == "/api/v1/factory/projects/{project_id}/extra-folders"
    assert (contract.EXTRA_FOLDERS_MAX, contract.EXTRA_FOLDER_MAX_CHARS) == (16, 1024)
    assert contract.ERROR_FOLDER_HEADER == "X-MindsHub-Error-Folder"
    assert contract.EXTRA_FOLDER_UNAVAILABLE == "extra_folder_unavailable"
    assert [code.value for code in contract.ExtraFolderRefusalCode] == [
        "folder_not_absolute", "folder_missing", "not_a_folder", "inside_private_storage", "contains_private_storage",
        "user_config_folder", "overlaps_project_folder", "overlaps_library_folder", "unsupported_characters",
    ]
    assert contract.ExtraFolderRefusalDetail(code="not_a_folder", folder="/f").model_dump(mode="json") == {
        "code": "not_a_folder", "folder": "/f",
    }
    assert list(contract.ExtraFolders.model_fields) == ["project_id", "folders"]
    assert list(contract.ExtraFoldersWrite.model_fields) == ["folders"]
    with pytest.raises(ValidationError):
        contract.ExtraFoldersWrite.model_validate({"folders": ["/f"] * (contract.EXTRA_FOLDERS_MAX + 1)})
    with pytest.raises(ValidationError):
        contract.ExtraFoldersWrite.model_validate({"folders": [], "project_id": "p"})
    # An answer from a sidecar that sends no list reads as none.
    assert contract.GoCheckAnswer.model_validate(_go_answer()).extra_folders == []
    assert contract.GoCheckAnswer.model_validate(_go_answer(extra_folders=["/shared"])).extra_folders == ["/shared"]
    # A launch gets every saved folder and the Project's own Library folder, one more than a Save keeps.
    assert contract.LAUNCH_EXTRA_FOLDERS_MAX == contract.EXTRA_FOLDERS_MAX + 1 == 17
    full = [f"/f{index}" for index in range(contract.LAUNCH_EXTRA_FOLDERS_MAX)]
    assert contract.GoCheckAnswer.model_validate(_go_answer(extra_folders=full)).extra_folders == full
    assert RELAUNCH_ANSWER.validate_python({**CLAUDE_ANSWER, "extra_folders": full}).extra_folders == full
    assert RELAUNCH_ANSWER.validate_python({**CODEX_ANSWER, "extra_folders": full}).extra_folders == full
    with pytest.raises(ValidationError):
        contract.GoCheckAnswer.model_validate(_go_answer(extra_folders=[*full, "/over"]))
    for answer in (CLAUDE_ANSWER, CODEX_ANSWER):
        with pytest.raises(ValidationError):
            RELAUNCH_ANSWER.validate_python({**answer, "extra_folders": [*full, "/over"]})
    with pytest.raises(ValidationError):
        contract.ExtraFoldersWrite.model_validate({"folders": full})


def test_the_launch_answers_carry_every_library_folder_on_this_desktop():
    """Desktop main reads ``library_folders`` from the go's and the relaunch's answers on both hosted harnesses, to
    compare a tab's own config folders with them, so every answer carries the list."""
    for model in (contract.GoCheckAnswer, contract.ClaudeRelaunchAnswer, contract.CodexRelaunchAnswer):
        field = model.model_fields["library_folders"]
        assert (field.annotation, field.is_required()) == (list[str], True), model.__name__
    folders = ["/Users/me/notes", "/Users/me/Dropbox/Team notes"]
    assert contract.GoCheckAnswer.model_validate(_go_answer(library_folders=folders)).library_folders == folders
    without = {name: value for name, value in _go_answer().items() if name != "library_folders"}
    with pytest.raises(ValidationError, match="library_folders"):
        contract.GoCheckAnswer.model_validate(without)


def test_every_launch_answer_says_whether_managed_settings_stop_its_hooks():
    """Desktop main passes the send gate as a hook, so an answer that left the lock out would read as a gate that
    holds. The sideload read has no launch and carries no hooks lock."""
    for model in (contract.GoCheckAnswer, contract.ClaudeRelaunchAnswer, contract.CodexRelaunchAnswer):
        field = model.model_fields["hooks_locked"]
        assert (field.annotation, field.is_required()) == (bool, True), model.__name__
        names = list(model.model_fields)
        assert names[names.index("sideload_locked") + 1] == "hooks_locked", model.__name__
    without = {name: value for name, value in _go_answer().items() if name != "hooks_locked"}
    with pytest.raises(ValidationError, match="hooks_locked"):
        contract.GoCheckAnswer.model_validate(without)
    assert "hooks_locked" not in contract.SideloadAnswer.model_fields


def test_the_launch_answers_carry_the_folders_a_tab_reads_only_when_there_are_some():
    """Desktop main gives a tab each of ``read_folders`` to read: the project's Library images/. An answer with none,
    a Codex engine session's or an Anton agent's, leaves the field out, and one that lacks it reads as none."""
    for model in (contract.GoCheckAnswer, contract.ClaudeRelaunchAnswer, contract.CodexRelaunchAnswer):
        field = model.model_fields["read_folders"]
        assert (field.annotation, field.is_required()) == (list[str], False), model.__name__
    images = ["/Users/me/.cowork-factory/library/p1/images"]
    answer = contract.GoCheckAnswer.model_validate(_go_answer(read_folders=images))
    assert (answer.read_folders, answer.model_dump(mode="json")["read_folders"]) == (images, images)
    empty = contract.GoCheckAnswer.model_validate(_go_answer())
    assert (empty.read_folders, "read_folders" in empty.model_dump(mode="json")) == ([], False)


def test_the_launch_routes_and_codes():
    """The Claude Code launch's routes and codes, as desktop main sends and reads them."""
    assert contract.GO_CHECK_PATH == "/api/v1/factory/launches/go"
    assert contract.LAUNCH_FAILED_PATH == "/api/v1/factory/launches/{session_id}/failed"
    assert contract.HOSTED_TAB_PATH == "/api/v1/factory/hosted-tabs/{session_id}"
    assert contract.HOSTED_TAB_EXIT_PATH == "/api/v1/factory/hosted-tabs/{session_id}/exit"
    assert contract.SESSION_END_PATH == "/api/v1/factory/sessions/{session_id}/end"
    assert contract.SKILL_PAGING_HEADER == "X-Cowork-Skill-Paging"
    assert get_args(contract.GoRefusal) == (
        "go_not_found", "go_used", "go_auto_own_login", "go_auto_skips_asks", "go_unsupported", "go_invalid_origin",
        "go_work_item_closed", "go_cancelled", "mcp_shim_unavailable", "go_changed", "anton_too_old",
        "anton_git_source_unwritable", "anton_port_name_not_supported", "anton_worktree_not_ready",
        "anton_start_failed", "engine_worktree_not_ready",
        "engine_start_failed", "folder_busy", "project_not_found", "coordinator_running", "extra_folder_unavailable",
        "mindshub_cost_records_pending", "skill_unavailable", "skill_warnings_changed", "skill_missing", "skill_cycle",
        "skill_files_unsupported", "skill_paging_required", "team_sources_unreadable",
    )
    assert contract.COORDINATOR_RUNNING in get_args(contract.GoRefusal)
    # A 409 skill_unavailable names the skill, its layer and a team skill's source.
    assert (contract.ERROR_SKILL_HEADER, contract.ERROR_SKILL_LAYER_HEADER, contract.ERROR_SKILL_SOURCE_HEADER) == (
        "X-MindsHub-Error-Skill", "X-MindsHub-Error-Skill-Layer", "X-MindsHub-Error-Skill-Source",
    )
    assert get_args(contract.LaunchFailedReason) == (
        "go_check_unanswered", "start_line_refused", "model_refused", "effort_refused", "permission_mode_refused",
        "agent_writes_code", "branch_missing", "worktree_failed", "worktrees_folder_project_unavailable",
        "worktrees_folder_default_unavailable", "port_name_reserved", "tokens_failed", "config_unreadable",
        "files_failed", "spawn_failed", "sideload_unconfirmed", "extra_folder_unavailable",
    )
    assert get_args(contract.PermissionModeFlag) == (
        "default", "acceptEdits", "plan", "auto", "dontAsk", "bypassPermissions",
    )
    assert contract.MODEL_ID_PATTERN == r"^[A-Za-z][A-Za-z0-9._:\[\]-]{0,255}$"
    assert contract.SESSION_ID_PATTERN == r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
    assert contract.CODEX_CONVERSATION_ID_PATTERN == r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
    assert get_args(contract.HostedHarness) == ("claude_code", "codex_tab")
    assert contract.HOSTED_HARNESSES == frozenset(get_args(contract.HostedHarness))
    assert contract.ASK_ID_MAX_CHARS == 256
    assert (contract.GO_CHECK_BUDGET_SECONDS, contract.GO_CHECK_TIMEOUT_SECONDS) == (10, 15)
    assert contract.PLUGIN_SKILL_NAME_PATTERN == r"^[a-z0-9][a-z0-9-]{0,63}$"
    assert contract.PLUGIN_SKILLS_MAX == 32
    assert (contract.PLUGIN_SKILL_FILES_MAX, contract.PLUGIN_SKILL_FILE_PATH_MAX) == (256, 512)
    assert (contract.SESSION_TOKENS_FILE, contract.MCP_TOKEN_KEY) == ("tokens.json", "mcp")
    assert contract.COWORK_MCP_SERVER == "cowork"
    assert contract.SESSION_FOLDER_ENV == "COWORK_SESSION_FOLDER"
    assert contract.SIDELOAD_PATH == "/api/v1/factory/sideload"
    assert get_args(contract.CoworkTools) == ("flags", "local_entry", "none")
    assert contract.DRAFT_PR_TOOL == "pr_create_draft"
    assert contract.COWORK_WRITE_TOOLS == ("pr_create_draft", "linear_issue_create", "linear_issue_update")
    assert contract.OTLP_PATH == "/api/v1/factory/otlp"
    assert get_args(contract.TelemetryChoice) == ("cowork", "user_exporter")
    # The 409 reasons of an Inbox answer the agent no longer waits on.
    assert get_args(contract.AnswerRefusal) == ("moved_on", "hold_lost")
    # The go check's flow_agent; cowork's FLOW_AGENTS mirrors it.
    assert get_args(contract.GoCheckAnswer.model_fields["flow_agent"].annotation) == (
        "start_work", "build", "review", "debug", "answer", "pr_review", "coordinator", "sub_session",
    )


#: A Claude Code session id (v4), a Codex conversation id (v7), and ids
#: neither resume takes: one that reads as a flag, one with a space, and an
#: uppercase UUID.
CLAUDE_SESSION = "3b2f6a9e-1c44-4d5e-9e8a-6f0b2a1c7d55"
CODEX_CONVERSATION = "0199a2b4-7c1d-7e2f-8a3b-4c5d6e7f8091"
REFUSED_CONVERSATIONS = (
    "not-a-session-id", "--dangerously-bypass-approvals-and-sandbox", "0199a2b4 7c1d", CODEX_CONVERSATION.upper(),
)
RELAUNCH_ANSWER = TypeAdapter(contract.RelaunchAnswer)
CLAUDE_ANSWER = {
    "session_id": "s", "launch_seq": 2, "name": "build-1", "flow_agent": "build", "work_item_id": None,
    "harness": "claude_code", "harness_session_id": CLAUDE_SESSION, "cwd": "/work", "worktree": None,
    "extra_dirs": [], "model": None, "effort": None, "ultracode": False, "resume_effort": "xhigh",
    "resume_model": None, "permission_pick": None, "permission_mode": None, "conversation_empty": False, "memory_md": "",
    "auto_memory_directory": None, "library_folders": [], "plugin_skills": [], "tab_open": True,
    "sideload_locked": False, "hooks_locked": False,
}
CODEX_ANSWER = {**CLAUDE_ANSWER, "harness": "codex_tab", "harness_session_id": CODEX_CONVERSATION, "effort": "ultra",
                "resume_effort": "ultra"}


@pytest.mark.parametrize(("home", "accepted"), [
    # Must hold: a drive and a root, and a UNC share.
    ("C:\\Users\\me\\.codex", True), ("D:/codex", True), ("\\\\server\\share\\codex", True),
    # Must stay free: a rooted path with no drive, which Node's path.isAbsolute takes, a drive-relative path,
    # and a relative one.
    ("\\codex-home", False), ("/codex-home", False), ("C:codex", False), ("codex", False),
])
def test_a_windows_sidecar_takes_a_codex_home_only_with_its_drive(monkeypatch, home, accepted):
    """The rule desktop main mirrors before it names a home in a spawn on Windows (``contract._absolute_path``)."""
    monkeypatch.setattr(contract, "PurePath", PureWindowsPath)
    adapter = TypeAdapter(contract.CodexHomeText)
    if accepted:
        assert adapter.validate_python(home) == home
    else:
        with pytest.raises(ValidationError):
            adapter.validate_python(home)


def test_the_launch_bodies():
    assert list(contract.GoCheckRequest.model_fields) == [
        "ask_id", "session_id", "telemetry", "harness_version", "skill_warning_revision", "skill_paging", "expected_opened_seq",
        "harness", "allow_failed_setup", "shell_effort_override", "trust_step", "first_run_setup",
    ]
    assert list(contract.GoCheckAnswer.model_fields) == [
        "session_id", "launch_seq", "name", "flow_agent", "work_item_id", "harness", "launch_mode", "project_id", "sub_session", "model",
        "effort", "ultracode", "mode", "permission_mode", "ask_first", "plan_approved", "start_line", "memory_md",
        "auto_memory_directory", "extra_folders", "claude_trust", "library_folders", "read_folders", "plugin_skills",
        "plugin_skills_next", "sideload_locked", "hooks_locked", "start_line_without_plugin", "memory_without_plugin",
        "factory_plugin_enabled",
    ]
    assert list(contract.PluginSkill.model_fields) == ["name", "markdown", "files"]
    assert list(contract.PluginSkillFile.model_fields) == ["path", "text", "executable"]
    # An older server's file, without the field, is no script; a value that isn't a boolean is refused.
    assert contract.PluginSkillFile.model_validate({"path": "a.md", "text": ""}).executable is False
    assert contract.PluginSkillFile.model_validate({"path": "a.sh", "text": "", "executable": True}).executable is True
    with pytest.raises(ValidationError):
        contract.PluginSkillFile.model_validate({"path": "a.sh", "text": "", "executable": "true"})
    assert list(contract.LaunchFailedRequest.model_fields) == ["reason", "ask_id", "expected_opened_seq", "folder"]
    assert list(contract.HostedTabSpawned.model_fields) == [
        "harness_session_id", "pid", "cwd", "worktree", "extra_dirs", "resume_effort", "permission_pick",
        "bypass_available", "claude_config_dir", "cowork_tools", "codex_home", "trust_step", "trust_folders",
    ]
    # A Codex tab names the Codex home its process runs with; a Claude Code tab names none.
    assert contract.CODEX_HOME_MAX_CHARS == 4096
    home = TypeAdapter(contract.CodexHomeText)
    for accepted in ("/Users/me/.codex", "/" + "a" * 4095):
        assert home.validate_python(accepted) == accepted
    for refused in ("dotfiles/codex", "~/.codex", "", "/Users/me/\0codex", "/" + "a" * 4096):
        with pytest.raises(ValidationError):
            home.validate_python(refused)
    # A Codex tab registers with no conversation id, or with the Codex
    # conversation a restore resumed; ``hosted_tabs.record_spawned`` keeps
    # Claude Code on its v4 session id.
    spawned = {"pid": 42, "cwd": "/work", "worktree": None, "extra_dirs": [], "resume_effort": None,
               "permission_pick": None, "cowork_tools": "flags"}
    for conversation in (None, CODEX_CONVERSATION, CLAUDE_SESSION):
        assert contract.HostedTabSpawned.model_validate(
            {**spawned, "harness_session_id": conversation},
        ).harness_session_id == conversation
    assert contract.HostedTabSpawned.model_validate({**spawned, "harness_session_id": None}).codex_home is None
    assert contract.HostedTabSpawned.model_validate(
        {**spawned, "harness_session_id": None, "codex_home": None},
    ).codex_home is None
    for conversation in REFUSED_CONVERSATIONS:
        with pytest.raises(ValidationError):
            contract.HostedTabSpawned.model_validate({**spawned, "harness_session_id": conversation})
    # A spawn says whether its process runs Codex's trust step, which a relaunch's own answer may not say.
    assert contract.HostedTabSpawned.model_validate({**spawned, "harness_session_id": None}).trust_step is False
    assert contract.HostedTabSpawned.model_validate(
        {**spawned, "harness_session_id": None, "trust_step": True},
    ).trust_step is True
    with pytest.raises(ValidationError):
        contract.HostedTabSpawned.model_validate({**spawned, "harness_session_id": None, "trust_step": "true"})
    # A Codex tab's go check may open Codex's trust step.
    check = contract.GoCheckRequest.model_validate({
        "ask_id": "ask-1", "session_id": CLAUDE_SESSION, "telemetry": "cowork", "harness_version": "0.175.0",
        "harness": "codex_tab", "trust_step": True,
    })
    assert (check.harness, check.trust_step) == ("codex_tab", True)
    assert (check.skill_paging, check.skill_warning_revision) == (False, None)
    body = {**check.model_dump(), "skill_paging": True, "skill_warning_revision": "a" * 64}
    capable = contract.GoCheckRequest.model_validate(body)
    assert capable.skill_paging and capable.skill_warning_revision == "a" * 64
    for field in ({"skill_paging": "true"}, {"skill_warning_revision": "a" * 63}):
        with pytest.raises(ValidationError):
            contract.GoCheckRequest.model_validate({**body, **field})
    fallback = {"start_line_without_plugin": "Coordinate.", "memory_without_plugin": ""}
    assert contract.GoCheckAnswer.model_validate(_go_answer()).model_dump(include=set(fallback)) == {}
    assert contract.GoCheckAnswer.model_validate(_go_answer(**fallback)).model_dump(include=set(fallback)) == fallback
    assert contract.HostedTabSpawned.model_fields["cowork_tools"].is_required()
    assert list(contract.SideloadAnswer.model_fields) == ["sideload_locked", "factory_plugin_enabled", "project_folder"]
    assert list(contract.HostedTabExit.model_fields) == ["quitting", "exit_code", "pid", "hung_up_at", "relaunching"]
    assert list(contract.HostedTabVisibility.model_fields) == ["tab_open"]
    assert list(contract.SessionEndRequest.model_fields) == ["ask_ids", "close"]
    assert list(contract.SessionCloseEnd.model_fields) == ["work_item_id", "launch_seq"]
    close = '{"close":{"work_item_id":"wi_1","launch_seq":3}}'
    assert contract.SessionEndRequest.model_validate_json(close).close == contract.SessionCloseEnd(work_item_id="wi_1", launch_seq=3)
    for refused in ('{"close":{"work_item_id":"wi_1","launch_seq":3},"ask_ids":[]}', '{"close":{"work_item_id":"","launch_seq":3}}',
                    '{"close":{"work_item_id":"wi_1","launch_seq":0}}', '{"close":{"work_item_id":"wi_1","launch_seq":"3"}}',
                    '{"close":{"work_item_id":"wi_1","launch_seq":3,"other":1}}'):
        with pytest.raises(ValidationError):
            contract.SessionEndRequest.model_validate_json(refused)
    assert contract.SessionEndRequest.model_validate_json("{}").ask_ids is None
    assert contract.SessionEndRequest.model_validate_json('{"ask_ids":null}').ask_ids is None
    assert contract.SessionEndRequest.model_validate_json('{"ask_ids":[]}').ask_ids == []
    with pytest.raises(ValidationError):
        contract.SessionEndRequest.model_validate_json('{"ask_ids":[""]}')


def test_the_relaunch_routes_and_values():
    """The restorable list and the relaunch, as desktop main sends and reads them."""
    from typing import get_args

    assert contract.HOSTED_TABS_RESTORABLE_PATH == "/api/v1/factory/hosted-tabs/restorable"
    assert contract.HOSTED_TAB_RELAUNCH_PATH == "/api/v1/factory/hosted-tabs/{session_id}/relaunch"
    assert contract.HOSTED_TAB_REOPEN_PATH == "/api/v1/factory/hosted-tabs/{session_id}/reopen"
    assert contract.FACTORY_TRAY_REOPEN_PATH == "/api/v1/factory/library/tray/sends/{send_id}/reopen"
    assert contract.NEWEST_LAUNCH_SEQ_HEADER == "X-Cowork-Newest-Launch-Seq"
    assert get_args(contract.RelaunchIntent) == ("restore", "resume", "reopen", "start_again")
    assert get_args(contract.RelaunchRefusal) == (
        "session_not_found", "relaunch_unsupported", "launch_cancelled", "not_restorable", "not_resumable",
        "not_reopenable", "not_startable_again", "branch_not_held", "conversation_unknown", "mcp_shim_unavailable",
        "extra_folder_unavailable", "mindshub_cost_records_pending",
        "skill_unavailable", "skill_missing", "skill_cycle", "skill_files_unsupported", "skill_paging_required",
        "team_sources_unreadable", "reopen_unavailable", "go_used", "stale_passage", "page_check_failed",
        "checkout_unavailable",
    )
    assert get_args(contract.SessionState) == (
        "starting", "waiting_on_trust", "waiting_on_setup", "waiting_on_approval", "working", "needs_you",
        "waiting_outside", "limit_reached", "idle", "stopping", "stopped", "interrupted", "failed", "done",
    )


@pytest.mark.parametrize(("model", "body"), [
    (contract.GoCheckRequest, {"ask_id": "ask-1", "session_id": CLAUDE_SESSION, "telemetry": "cowork",
                               "harness_version": "2.1.336"}),
    (contract.RelaunchRequest, {"intent": "restore", "harness_version": None, "telemetry": "cowork"}),
    (tray_contracts.TrayReopenRequest, {"send_id": "snd_" + "0" * 32, "harness_version": None, "telemetry": "cowork"}),
])
def test_a_launch_request_says_whether_claude_codes_first_run_setup_is_unfinished(model, body):
    # A desktop that doesn't send the field launches as before; a value that isn't a boolean is refused.
    assert model.model_validate(body).first_run_setup is False
    assert model.model_validate({**body, "first_run_setup": True}).first_run_setup is True
    for refused in ("true", 1, None):
        with pytest.raises(ValidationError):
            model.model_validate({**body, "first_run_setup": refused})


def test_only_a_resume_says_that_its_prompt_follows():
    body = {"intent": "resume", "harness_version": None, "telemetry": "cowork"}
    # A desktop that doesn't send the field resumes as before; a value that isn't a boolean is refused.
    assert contract.RelaunchRequest.model_validate(body).prompt_follows is False
    assert contract.RelaunchRequest.model_validate({**body, "prompt_follows": True}).prompt_follows is True
    refused = [{**body, "prompt_follows": value} for value in ("true", 1, None)]
    refused += [{**body, "intent": intent, "prompt_follows": True} for intent in ("restore", "reopen", "start_again")]
    for wrong in refused:
        with pytest.raises(ValidationError):
            contract.RelaunchRequest.model_validate(wrong)


def test_a_launch_stores_that_a_prompt_follows_only_when_one_does():
    stored = {"name": "Build", "flow_agent": "build", "mode": "manual", "relaunch": "resume"}
    assert "prompt_follows" not in SessionLaunchingData.model_validate(stored).model_dump(mode="json")
    followed = SessionLaunchingData.model_validate({**stored, "prompt_follows": True})
    assert followed.model_dump(mode="json")["prompt_follows"] is True


def test_a_launch_stores_first_run_setup_only_when_it_is_true():
    # A launch stored before the field, or by any launch without the setup, keeps the keys it always had.
    stored = {"name": "Build", "flow_agent": "build", "mode": "manual"}
    assert SessionLaunchingData.model_validate(stored).first_run_setup is False
    assert "first_run_setup" not in SessionLaunchingData.model_validate(stored).model_dump(mode="json")
    setup = SessionLaunchingData.model_validate({**stored, "first_run_setup": True})
    assert setup.model_dump(mode="json")["first_run_setup"] is True
    assert SessionTrustPendingData.model_validate({"prompt": "first_run_setup"}).prompt == "first_run_setup"


def test_the_relaunch_bodies():
    assert list(contract.RestorableTab.model_fields) == [
        "session_id", "launch_seq", "name", "flow_agent", "work_item_id", "work_item_title", "project_label",
        "state", "interrupted_step", "inspect_only", "cwd", "worktree", "claude_config_dir", "project_id", "launch_mode", "conversation_empty",
        "tab_open", "pid", "harness_session_id", "harness", "kept_on_quit",
    ]
    assert list(contract.KeptOnQuit.model_fields) == ["plans", "questions", "requests"]
    assert list(contract.RestorableTabs.model_fields) == ["tabs"]
    assert list(contract.RelaunchRequest.model_fields) == [
        "intent", "skill_paging", "launch_mode", "harness_version", "telemetry", "shell_effort_override",
        "first_run_setup", "prompt_follows", "for_picks",
    ]
    # Only Claude needs a billing path and the project owning its config.
    fields = sorted([
        "session_id", "launch_seq", "name", "flow_agent", "work_item_id", "sub_session", "harness", "harness_session_id", "cwd",
        "worktree", "extra_dirs", "model", "effort", "ultracode", "resume_effort", "resume_model", "permission_pick",
        "permission_mode", "conversation_empty", "memory_md", "auto_memory_directory", "extra_folders", "claude_trust",
        "library_folders", "read_folders", "plugin_skills", "plugin_skills_next", "tab_open", "ports",
        "sideload_locked", "hooks_locked", "memory_without_plugin", "factory_plugin_enabled", "start_line",
        "trust_step", "ask_first", "plan_approved", "pick_hint",
    ])
    # Only Claude Code has a plan mode a held approval leaves, so only its answer carries the held go. Auto
    # approves a plan as shown and holds no agent, so no answer carries a go Auto left untyped. Only Claude Code
    # records lasting folder trust by repository, and only its start line has a without-plugin form.
    claude_only = [
        "launch_mode", "project_id", "claude_config_dir", "held_plan_go", "start_line_without_plugin",
        "worktree_resources", "permission_pick_holds",
    ]
    for model in (contract.ClaudeRelaunchAnswer, contract.CodexRelaunchAnswer):
        extra = claude_only if model is contract.ClaudeRelaunchAnswer else []
        assert sorted(model.model_fields) == sorted(fields + extra)
        assert model.model_fields["conversation_empty"].annotation is bool
    assert contract.ClaudeRelaunchAnswer.model_fields["held_plan_go"].annotation == contract.HeldPlanGo | None
    assert get_args(contract.ClaudeRelaunchAnswer.model_fields["effort"].annotation)[0] == contract.ClaudeStartEffort
    assert get_args(contract.CodexRelaunchAnswer.model_fields["effort"].annotation)[0] == contract.CodexEffort
    # The answer's conversation becomes ``--resume``'s operand and its effort ``--effort``'s,
    # so each holds only a value those flags take.
    claude = RELAUNCH_ANSWER.validate_python(CLAUDE_ANSWER)
    assert (type(claude), claude.resume_effort) == (contract.ClaudeRelaunchAnswer, "xhigh")
    assert RELAUNCH_ANSWER.dump_python(claude, mode="json") == {
        **CLAUDE_ANSWER, "launch_mode": "own_login", "ports": {}, "extra_folders": [], "start_line": None, "trust_step": False, "ask_first": False,
        "plan_approved": False, "pick_hint": None,
        "claude_trust": {"trusted_resources": [], "declined_resources": [], "trusted_folders": [], "declined_folders": []},
    }
    codex = RELAUNCH_ANSWER.validate_python(CODEX_ANSWER)
    assert (type(codex), codex.harness_session_id, codex.effort) == (
        contract.CodexRelaunchAnswer, CODEX_CONVERSATION, "ultra",
    )
    # A legacy request still supplies the harness version and telemetry.
    with pytest.raises(ValidationError):
        contract.RelaunchRequest.model_validate_json('{"intent":"restore","telemetry":"cowork"}')
    request = contract.RelaunchRequest.model_validate_json(
        '{"intent":"restore","harness_version":null,"telemetry":"cowork"}'
    )
    assert request.shell_effort_override is None and request.skill_paging is False
    assert contract.RelaunchRequest.model_validate({**request.model_dump(), "skill_paging": True}).skill_paging
    with pytest.raises(ValidationError):
        contract.RelaunchRequest.model_validate({**request.model_dump(), "skill_paging": "true"})
    fallback = RELAUNCH_ANSWER.validate_python({**CLAUDE_ANSWER, "memory_without_plugin": ""})
    assert RELAUNCH_ANSWER.dump_python(fallback, mode="json")["memory_without_plugin"] == ""


@pytest.mark.parametrize("change", [
    *({"harness_session_id": conversation} for conversation in (None, CODEX_CONVERSATION, *REFUSED_CONVERSATIONS)),
    {"effort": "ultra"}, {"resume_effort": "ultra"}, {"resume_effort": "ultrathink"},
    {"start_line": "Build wi_1"}, {"trust_step": True}, {"plan_approved": True}, {"pick_hint": "Build wi_1"},
    {"plan_approved": True, "ask_first": True, "flow_agent": "start_work"},
])
def test_a_claude_code_relaunch_answer_takes_only_what_claude_code_resumes(change):
    """A recorded v4 session at a Claude Code effort, and no Codex tab field. An approved plan needs a writer
    with Ask in the Inbox."""
    with pytest.raises(ValidationError):
        RELAUNCH_ANSWER.validate_python({**CLAUDE_ANSWER, **change})


def test_a_claude_code_relaunch_answer_carries_ask_first_and_a_writers_approved_plan():
    assert RELAUNCH_ANSWER.validate_python({**CLAUDE_ANSWER, "ask_first": True}).plan_approved is False
    approved = RELAUNCH_ANSWER.validate_python({**CLAUDE_ANSWER, "ask_first": True, "plan_approved": True})
    assert (approved.ask_first, approved.plan_approved, approved.flow_agent in WRITERS) == (True, True, True)


@pytest.mark.parametrize("change", [
    *({"harness_session_id": conversation} for conversation in REFUSED_CONVERSATIONS),
    {"effort": "minimal"}, {"ultracode": True}, {"resume_model": "gpt-5.5"}, {"permission_pick": "default"},
    {"permission_mode": "default"},
    {"harness_session_id": None, "start_line": "Build wi_1", "trust_step": True},
    {"plan_approved": True, "ask_first": False},
    {"plan_approved": True, "ask_first": True, "flow_agent": "answer"},
    {"plan_approved": True, "ask_first": True, "harness_session_id": None},
    {"plan_approved": True, "ask_first": True, "trust_step": True},
    # The hint names the conversation to pick, so only a relaunch that opens Codex's picker carries one.
    {"pick_hint": "Build wi_1"},
    {"harness_session_id": None, "pick_hint": "Build wi_1", "start_line": "Build wi_1"},
    {"harness_session_id": None, "pick_hint": "Build wi_1", "trust_step": True},
    # Only Claude Code's answer names a worktree's repository for its trust, or a start line without the plugin.
    {"worktree_resources": [{"path": "/work", "resource_id": "res_1"}]},
    {"harness_session_id": None, "start_line": "Build wi_1", "start_line_without_plugin": "Build wi_1."},
])
def test_a_codex_relaunch_answer_takes_only_what_codex_resumes(change):
    with pytest.raises(ValidationError):
        RELAUNCH_ANSWER.validate_python({**CODEX_ANSWER, **change})


def test_a_codex_relaunch_answer_that_opens_the_picker_carries_its_pick_hint():
    answer = RELAUNCH_ANSWER.validate_python({**CODEX_ANSWER, "harness_session_id": None, "pick_hint": "Build wi_1"})
    assert (answer.harness_session_id, answer.pick_hint) == (None, "Build wi_1")


def test_the_relaunch_routes_are_served_at_the_mirrored_paths():
    from fastapi.routing import APIRoute

    from cowork.server import create_app

    served = {
        (route.path, method)
        for route in create_app().routes if isinstance(route, APIRoute)
        for method in route.methods
    }
    assert (contract.HOSTED_TABS_RESTORABLE_PATH, "GET") in served
    assert (contract.HOSTED_TAB_RELAUNCH_PATH, "POST") in served
    assert (contract.SIDELOAD_PATH, "GET") in served


def test_the_skill_layer_reads():
    """The skill layer reads' paths and answers, as cowork's src/shared/factory-contract.ts mirrors them."""
    from fastapi.routing import APIRoute

    from cowork.factory import skill_layer_contract as layers
    from cowork.server import create_app

    assert layers.FACTORY_SKILL_LAYERS_PATH == "/api/v1/factory/skill-layers"
    assert layers.FACTORY_SKILL_SOURCE_UPDATE_PATH == "/api/v1/factory/skill-sources/{source_id}/update"
    served = {
        (route.path, method)
        for route in create_app().routes if isinstance(route, APIRoute)
        for method in route.methods
    }
    assert (layers.FACTORY_SKILL_LAYERS_PATH, "GET") in served
    assert (layers.FACTORY_SKILL_SOURCE_UPDATE_PATH, "GET") in served
    assert list(layers.FactorySkillLayers.model_fields) == ["kinds", "agents", "default", "projects"]
    assert list(layers.SkillLayerAnswer.model_fields) == ["project_id", "project_name", "error", "skills"]
    assert list(layers.SkillLayerWinner.model_fields) == [
        "state", "layer", "source_id", "source_name", "version", "replaced",
    ]
    assert list(layers.SkillLayerUnavailable.model_fields) == ["state", "layer", "source_name"]
    assert get_args(layers.SkillLayer) == ("managed", "yours", "team", "built_in")
    assert list(layers.SkillSourceUpdate.model_fields) == [
        "source_id", "name", "applied_revision", "available_revision", "patch", "truncated",
    ]


def test_the_coordinator_values():
    """The coordinator's values, as cowork's src/shared/factory-contract.ts mirrors them."""
    from typing import get_args

    from cowork.factory.events import StartedBy
    from cowork.factory.schemas import factory_api_markers
    from cowork.factory.coordinator import (
        FactoryCoordinator,
        FactoryCoordinatorReply,
        FactoryCoordinatorSession,
        FactoryCoordinatorStart,
    )
    from cowork.factory.handoff_answers import CoordinatorProposalLink, HandoffStart
    from cowork.factory.start_box import FactoryCoordinatorStartReceipt, FactoryCoordinatorStartRequest
    from cowork.factory.work_item_contracts import NO_CODE_AGENTS
    from cowork.factory.worktree_routes import PrepareRequest

    # The coordinator's contract arrived in Factory API 7, so the factory-api-110
    # marker, which stands for every change up to 110, covers it;
    # test_factory_version.py pins the current markers.
    assert "factory-api-110" in factory_api_markers()
    assert contract.FACTORY_COORDINATOR_PATH == "/api/v1/factory/coordinator"
    assert not hasattr(contract, "FACTORY_NEW_WORK_COORDINATOR_PATH")
    assert contract.FACTORY_COORDINATOR_LIFECYCLE_PATH == "/api/v1/factory/coordinator/lifecycle"
    assert contract.COORDINATOR_RUNNING == "coordinator_running"
    assert NO_CODE_AGENTS == {"start_work", "answer", "pr_review", "coordinator"}
    assert get_args(StartedBy) == ("user", "flow_step", "proposal", "library_update", "sub_session")
    assert list(FactoryCoordinatorStartRequest.model_fields) == ["request_id", "project_id", "pick", "memory_level"]
    assert list(FactoryCoordinatorStartReceipt.model_fields) == ["proposal_ask_id", "name"]
    assert list(FactoryCoordinator.model_fields) == ["project_id", "name", "coordinator", "lifecycle", "replies", "started"]
    assert list(FactoryCoordinatorSession.model_fields) == [
        "session_id", "name", "state", "launched_at", "launch_seq", "harness", "launch_mode", "left_stopped",
    ]
    assert FactoryCoordinatorSession.model_fields["left_stopped"].default is False
    assert get_args(FactoryCoordinatorSession.model_fields["harness"].annotation) == ("claude_code", "codex_tab")
    assert FactoryCoordinatorSession.model_fields["launch_mode"].annotation == contract.LaunchMode | None
    assert list(FactoryCoordinatorReply.model_fields) == ["id", "sender", "subject", "body", "sent_at"]
    assert list(FactoryCoordinatorStart.model_fields) == [
        "ask_id", "flow_agent", "work_item_id", "work_item_title", "started_at",
    ]
    assert PrepareRequest.model_fields["work_item_id"].is_required()
    assert list(HandoffStart.model_fields) == [
        "decision", "opened_seq", "pick", "memory_level", "start_line", "coordinator_proposal", "by_auto",
        "by_send_back", "queued_at",
    ]
    assert list(CoordinatorProposalLink.model_fields) == ["ask_id", "opened_seq"]


def test_every_relayed_hook_carries_its_relays_start():
    """Desktop main's relay adds ``started_at`` to every hook body it posts.
    A value that isn't an aware ISO 8601 time reads as unknown and costs
    nothing."""
    assert "started_at" in hook_inputs.HookInput.model_fields
    body = {"session_id": "conversation", "hook_event_name": "Stop", "last_assistant_message": ""}
    relayed = hook_inputs.HOOK_INPUT.validate_python({**body, "started_at": "2026-12-06T09:00:04.900Z"})
    assert relayed.started_at is not None and relayed.started_at.tzinfo is not None
    for unknown in ("2026-12-06T09:00:04.900", 1765011604900, "soon", None):
        assert hook_inputs.HOOK_INPUT.validate_python({**body, "started_at": unknown}).started_at is None


def test_the_start_pick_and_engine_permission():
    """A Start pick, and a next-agent ask's engine permission setting and agent folder, as cowork's
    src/shared/factory-contract.ts and its Inbox ask types mirror them. A pick sends ask_first and
    engine_permission_mode only when set."""
    from cowork.factory.ask_records import AutoAnswer, OpenAsk
    from cowork.factory.first_start import FactoryStartPick
    from cowork.factory.permission_contracts import AgentFolder, EnginePermission

    assert list(FactoryStartPick.model_fields) == [
        "model", "effort", "ultracode", "harness", "launch_mode", "ask_first", "engine_permission_mode",
    ]
    assert list(EnginePermission.model_fields) == ["engine_mode", "skips_asks"]
    assert list(AgentFolder.model_fields) == ["path", "base_ref"]
    assert AgentFolder(path="/work/alpha", base_ref="main").model_dump() == {"path": "/work/alpha", "base_ref": "main"}
    assert AgentFolder.private().model_dump() == {"path": None, "base_ref": None}
    with pytest.raises(ValidationError):
        AgentFolder(path=None, base_ref="main")
    assert list(OpenAsk.model_fields)[-9:] == [
        "permission", "agent_folder", "claude_mindshub_skips_asks", "anton_write_approval", "plan_picks", "auto",
        "auto_start_hold", "auto_start_hold_personal_row", "queued_start",
    ]
    # Auto approves a plan as shown and never restarts the agent, so its answer carries no rows.
    assert list(AutoAnswer.model_fields) == ["decision", "option"]
    with pytest.raises(ValidationError):
        AutoAnswer.model_validate({"decision": "plan_accepted", "restart": {"effort": "high", "ultracode": True}})
    legacy = FactoryStartPick(model=None, effort=None, ultracode=False)
    own = FactoryStartPick(**legacy.model_dump(), launch_mode="own_login")
    assert legacy.model_dump() == own.model_dump()
    assert legacy.launch_mode == "own_login" and "launch_mode" not in own.model_dump()
    assert FactoryStartPick(**legacy.model_dump(), launch_mode="mindshub").model_dump()["launch_mode"] == "mindshub"
    plain = FactoryStartPick(model="gpt", effort=None, ultracode=False, harness="codex_engine")
    assert plain.model_dump(mode="json") == {"model": "gpt", "effort": None, "ultracode": False, "harness": "codex_engine"}
    shown = FactoryStartPick.model_validate({**plain.model_dump(), "ask_first": True, "engine_permission_mode": "full_access"})
    assert shown.model_dump(mode="json") == {**plain.model_dump(mode="json"), "ask_first": True,
                                             "engine_permission_mode": "full_access"}
    with pytest.raises(ValidationError):
        FactoryStartPick.model_validate({**plain.model_dump(), "harness": "claude_code", "engine_permission_mode": "read_only"})


def test_the_startable_agents():
    """A work item's first agents, as cowork's src/shared/factory-contract.ts mirrors them, and the agents a
    window's Start launches from a sidecar proposal."""
    from typing import get_args

    from cowork.factory import start_box
    from cowork.factory.first_start import first_agent
    from cowork.factory.work_item_contracts import FlowAgent, WorkKind

    assert contract.FIRST_AGENTS == {"start_work", "pr_review", "review"}
    assert {first_agent(kind) for kind in get_args(WorkKind)} == contract.FIRST_AGENTS
    assert start_box._STARTABLE_AGENTS == contract.FIRST_AGENTS | {"coordinator"}
    # Coordinator proposals can name a project coordinator when the current one proposes its replacement.
    assert start_box.AgentProposal.model_fields["flow_agent"].annotation == FlowAgent


def test_the_effort_sets():
    from typing import get_args

    assert get_args(contract.ClaudeStartEffort) == ("low", "medium", "high", "xhigh", "max")
    assert get_args(contract.CodexEffort) == ("low", "medium", "high", "xhigh", "max", "ultra")


def _go_answer(**fields):
    return {
        "session_id": "9e4a1b2c-0d3e-4f50-8a61-7b8c9d0e1f20", "launch_seq": 1, "name": "coord-auth",
        "flow_agent": "coordinator", "work_item_id": None, "harness": "claude_code", "launch_mode": "own_login",
        "model": None, "effort": None, "ultracode": False, "mode": "manual", "permission_mode": "default",
        "start_line": "Coordinate.", "memory_md": "", "auto_memory_directory": None, "library_folders": [],
        "plugin_skills": [], "sideload_locked": False, "hooks_locked": False, **fields,
    }


@pytest.mark.parametrize(("fields", "valid"), [
    ({"ask_first": True}, True),
    ({"ask_first": False}, False),
    ({"ask_first": True, "flow_agent": "review"}, False),
    ({"ask_first": True, "harness": "codex_tab", "launch_mode": None, "permission_mode": None}, False),
    # An Auto Build part's go picked auto mode, whose split plan's approval gives it its worktree rules too
    # (``launches.part_takes_worktree_rules``).
    ({"ask_first": False, "permission_mode": "auto"}, True),
    ({"ask_first": False, "permission_mode": "auto", "flow_agent": "review"}, False),
])
def test_only_a_claude_code_build_parts_go_with_ask_first_or_auto_mode_carries_an_approved_plan(fields, valid):
    body = _go_answer(**{"flow_agent": "build", "work_item_id": "wi_1", "plan_approved": True, **fields})
    if valid:
        assert contract.GoCheckAnswer.model_validate(body).plan_approved is True
    else:
        with pytest.raises(ValidationError):
            contract.GoCheckAnswer.model_validate(body)


@pytest.mark.parametrize(("fields", "valid"), [
    ({"ask_first": True, "permission_pick": "default"}, True),
    ({"ask_first": False, "permission_pick": "default"}, False),
    ({"ask_first": False, "permission_pick": None}, False),
    # An Auto Build part's restore keeps the split plan's approval under the auto mode its go picked.
    ({"ask_first": False, "permission_pick": "auto"}, True),
    ({"ask_first": False, "permission_pick": "auto", "flow_agent": "start_work"}, False),
])
def test_only_a_claude_code_writers_relaunch_with_ask_first_or_auto_mode_carries_an_approved_plan(fields, valid):
    body = {**CLAUDE_ANSWER, "work_item_id": "wi_1", "plan_approved": True, **fields}
    if valid:
        assert contract.ClaudeRelaunchAnswer.model_validate(body).plan_approved is True
    else:
        with pytest.raises(ValidationError):
            contract.ClaudeRelaunchAnswer.model_validate(body)


def test_only_the_coordinator_launches_on_no_work_item():
    assert contract.GoCheckAnswer.model_validate(_go_answer()).work_item_id is None
    assert contract.GoCheckAnswer.model_validate(_go_answer(flow_agent="build", work_item_id="wi_1")).work_item_id == "wi_1"
    for fields in ({"work_item_id": "wi_1"}, {"flow_agent": "build"}):
        with pytest.raises(ValidationError):
            contract.GoCheckAnswer.model_validate(_go_answer(**fields))


@pytest.mark.parametrize("flow_agent, work_item_id, valid", [
    ("coordinator", None, True), ("start_work", "wi_1", True), ("coordinator", "wi_1", False), ("answer", None, False),
])
def test_only_the_coordinator_prepares_folders_on_no_work_item(flow_agent, work_item_id, valid):
    from cowork.factory.worktree_routes import PrepareRequest

    body = {"session_id": "session-1", "work_item_id": work_item_id, "flow_agent": flow_agent, "env": {}}
    if valid:
        assert PrepareRequest.model_validate(body).work_item_id == work_item_id
    else:
        with pytest.raises(ValidationError):
            PrepareRequest.model_validate(body)


def test_a_proposal_answer_is_start_or_not_now():
    from pydantic import TypeAdapter

    from cowork.factory.start_box import FactoryProposalAnswer, FactoryProposalNotNow, FactoryProposalStart

    answers = TypeAdapter(FactoryProposalAnswer)
    start = {"decision": "start", "opened_seq": 3, "pick": {"model": None, "effort": None, "ultracode": False},
             "memory_level": None}
    assert isinstance(answers.validate_python(start), FactoryProposalStart)
    assert answers.validate_python({"decision": "not_now", "opened_seq": 3}) == FactoryProposalNotNow(
        decision="not_now", opened_seq=3,
    )
    for body in ({"decision": "not_now", "opened_seq": 3, "pick": start["pick"]}, {"decision": "later", "opened_seq": 3}):
        with pytest.raises(ValidationError):
            answers.validate_python(body)


def test_the_agent_list_route_and_bodies():
    """cowork's src/shared/factory-contract.ts mirrors each of these under the same name."""
    from typing import get_args

    from fastapi.routing import APIRoute

    from cowork.factory.ask_records import TerminalReason
    from cowork.server import create_app

    assert contract.AGENT_VIEW_PATH == "/api/v1/factory/agent-view"
    assert (contract.AGENT_VIEW_SESSIONS_MAX, contract.AGENT_VIEW_WAITING_FOR_MAX_CHARS) == (256, 200)
    assert get_args(contract.AgentViewStatus) == ("busy", "waiting", "idle")
    # cowork's src/renderer/cowork/factory/asks/types.ts mirrors it as ASK_TERMINAL_REASONS.
    assert get_args(TerminalReason) == ("still_asks",)
    assert list(contract.AgentViewPoll.model_fields) == ["polled_at", "sessions"]
    assert list(contract.AgentViewSession.model_fields) == [
        "session_id", "launch_seq", "pid", "spawned_at", "row", "screen", "screen_lost",
    ]
    assert contract.AgentViewSession.model_fields["session_id"].metadata[-1].max_length == contract.STOP_SESSION_ID_MAX_CHARS
    assert list(contract.AgentViewRow.model_fields) == ["status", "waiting_for"]
    assert contract.AGENT_VIEW_SCREEN_TOOL_MAX_CHARS == 200
    assert get_args(contract.AgentViewScreenDialog) == ("permission", "unreadable")
    assert list(contract.AgentViewScreen.model_fields) == ["dialog", "tool", "agent", "header_shown"]
    for name in ("tool", "agent"):
        assert contract.AgentViewScreen.model_fields[name].metadata[-1].max_length == \
            contract.AGENT_VIEW_SCREEN_TOOL_MAX_CHARS
    assert list(contract.AgentViewAnswer.model_fields) == ["sessions"]
    assert list(contract.AgentViewTurn.model_fields) == ["session_id", "turn_index", "harness_session_id"]
    poll = contract.AgentViewPoll.model_validate_json(
        '{"polled_at":"2026-12-06T09:00:00.000Z","sessions":[{"session_id":"s","launch_seq":3,"pid":42,'
        '"spawned_at":"2026-12-06T08:59:30.000Z","row":null},{"session_id":"t","launch_seq":4,"pid":43,'
        '"spawned_at":"2026-12-06T08:00:00.000Z","row":{"status":"waiting","waiting_for":"permission prompt"}}]}'
    )
    assert poll.polled_at.utcoffset() == timedelta(0) and poll.sessions[0].row is None
    # A body from before the screen read names none, and so does a session whose read failed: the key is left out,
    # which the sidecar tells from null, so it keeps the last reading.
    assert [session.screen for session in poll.sessions] == [None, None]
    assert ["screen" in session.model_fields_set for session in poll.sessions] == [False, False]
    screens = contract.AgentViewPoll.model_validate_json(
        '{"polled_at":"2026-12-06T09:00:00.000Z","sessions":[{"session_id":"s","launch_seq":3,"pid":42,'
        '"spawned_at":"2026-12-06T08:59:30.000Z","row":null,"screen":{"dialog":"permission",'
        '"tool":"Claude Docs — Create doc, tab, or comment"}},{"session_id":"t","launch_seq":4,"pid":43,'
        '"spawned_at":"2026-12-06T08:00:00.000Z","row":null,"screen":{"dialog":"unreadable","tool":null}},'
        '{"session_id":"u","launch_seq":5,"pid":44,"spawned_at":"2026-12-06T08:00:00.000Z","row":null,"screen":null}]}'
    )
    assert [session.screen for session in screens.sessions] == [
        contract.AgentViewScreen(dialog="permission", tool="Claude Docs — Create doc, tab, or comment"),
        contract.AgentViewScreen(dialog="unreadable"), None,
    ]
    assert all("screen" in session.model_fields_set for session in screens.sessions)
    # A null screen is a read that found no dialog unless desktop main says the tab had no screen to read, and a
    # teammate's or subagent's permission dialog names the agent its header draws.
    assert [session.screen_lost for session in (*poll.sessions, *screens.sessions)] == [False] * 5
    named = contract.AgentViewPoll.model_validate_json(
        '{"polled_at":"2026-12-06T09:00:00.000Z","sessions":[{"session_id":"s","launch_seq":3,"pid":42,'
        '"spawned_at":"2026-12-06T08:59:30.000Z","row":null,"screen":{"dialog":"permission","tool":"Edit",'
        '"agent":"worker3"}},{"session_id":"t","launch_seq":4,"pid":43,"spawned_at":"2026-12-06T08:00:00.000Z",'
        '"row":null,"screen":null,"screen_lost":true}]}'
    )
    assert [(session.screen, session.screen_lost) for session in named.sessions] == [
        (contract.AgentViewScreen(dialog="permission", tool="Edit", agent="worker3"), False), (None, True),
    ]
    # A reading says whether its header row was on the screen; an older desktop's says nothing, which reads as shown.
    headed = contract.AgentViewPoll.model_validate_json(
        '{"polled_at":"2026-12-06T09:00:00.000Z","sessions":[{"session_id":"s","launch_seq":3,"pid":42,'
        '"spawned_at":"2026-12-06T08:59:30.000Z","row":null,"screen":{"dialog":"permission","tool":"Bash",'
        '"agent":null,"header_shown":false}}]}'
    )
    assert headed.sessions[0].screen.header_shown is False
    assert all(session.screen.header_shown for session in named.sessions[:1] + screens.sessions[:2])
    assert poll.sessions[0].spawned_at == poll.polled_at - timedelta(seconds=30)
    for spawned_at in ('', ',"spawned_at":"2026-12-06T08:59:30"'):
        with pytest.raises(ValidationError):
            contract.AgentViewPoll.model_validate_json(
                '{"polled_at":"2026-12-06T09:00:00.000Z","sessions":[{"session_id":"s","launch_seq":3,"pid":42,'
                f'"row":null{spawned_at}}}]}}'
            )
    assert {(route.path, method) for route in create_app().routes if isinstance(route, APIRoute)
            for method in route.methods} >= {(contract.AGENT_VIEW_PATH, "POST")}


@pytest.mark.parametrize("session_id", [
    "9E4A1B2C-0D3E-4F50-8A61-7B8C9D0E1F20", "9e4a1b2c-0d3e-1f50-8a61-7b8c9d0e1f20", "9e4a1b2c0d3e4f508a617b8c9d0e1f20",
    "../9e4a1b2c-0d3e-4f50-8a61-7b8c9d0e1f20",
])
def test_a_session_id_is_a_lowercase_uuid4(session_id):
    with pytest.raises(ValidationError):
        contract.GoCheckRequest(ask_id="ask", session_id=session_id, telemetry="cowork", harness_version=None)
    assert contract.GoCheckRequest(
        ask_id="ask", session_id="9e4a1b2c-0d3e-4f50-8a61-7b8c9d0e1f20", telemetry="cowork", harness_version=None,
    )


@pytest.mark.parametrize("name", ["", "Findings", "../findings", "findings/format", "-findings", "f" * 65])
def test_a_plugin_skill_name_is_one_lowercase_folder(name):
    with pytest.raises(ValidationError):
        contract.PluginSkill(name=name, markdown="")
    assert contract.PluginSkill(name="findings-format", markdown="")


def test_a_go_check_ends_before_desktop_main_stops_waiting():
    """A yes that commits after desktop main's timeout would leave a go used by no running agent."""
    assert contract.GO_CHECK_BUDGET_SECONDS < contract.GO_CHECK_TIMEOUT_SECONDS


@pytest.mark.parametrize("path", [
    "/etc/passwd", "../outside.md", "references/../../outside.md", "references\\lint.md", "nul\0.md", "a//b.md",
    "./a.md", "a/./b.md", "a/", "SKILL.md", "skill.md", "Skill.MD", "sk\u0131ll.md", "",
    "p" * (contract.PLUGIN_SKILL_FILE_PATH_MAX + 1),
    # A noncharacter, which no Unicode assigns, so no fold of desktop main's newer tables can differ from this one's.
    "references/\ufdd0.md",
])
def test_a_plugin_skill_file_stays_inside_its_folder_beside_skill_md(path):
    with pytest.raises(ValidationError):
        contract.PluginSkillFile(path=path, text="")


def test_a_plugin_skill_carries_its_folder_files_at_distinct_paths():
    kept = ["references/lint.md", "references/SKILL.md", "replaced/built-in.md", ".hidden", "p" * 512]
    skill = contract.PluginSkill(
        name="kickoff-ticket", markdown="", files=[{"path": path, "text": ""} for path in kept],
    )
    assert [file.path for file in skill.files] == kept
    # Desktop's pluginSkillFilePathKey folds the dotless \u0131 to i, which str.casefold leaves.
    for pair in (("references/Lint.md", "references/lint.md"), ("\u0131.md", "i.md"), ("\u0130.md", "i\u0307.md")):
        with pytest.raises(ValidationError, match="ignoring case"):
            contract.PluginSkill(name="kickoff-ticket", markdown="", files=[{"path": path, "text": ""} for path in pair])
    with pytest.raises(ValidationError):
        contract.PluginSkill(name="kickoff-ticket", markdown="", files=[
            {"path": f"f{index}.md", "text": ""} for index in range(contract.PLUGIN_SKILL_FILES_MAX + 1)
        ])
    assert len(contract.PluginSkill(name="kickoff-ticket", markdown="", files=[
        {"path": f"f{index}.md", "text": ""} for index in range(contract.PLUGIN_SKILL_FILES_MAX)
    ]).files) == contract.PLUGIN_SKILL_FILES_MAX


def test_the_packaged_skills_fit_one_answer(tmp_path):
    from unittest.mock import Mock

    from cowork.coding.skill_layers import bundle_plugin_skills
    from cowork.coding.skill_runtime import SkillRuntimeResolver
    from cowork.factory.starter_skills import starter_skill_names

    resolver = SkillRuntimeResolver(Mock(root=tmp_path))
    resolver.resolve("session", None, factory_skill_names=starter_skill_names("small_fix", "review"))
    skills = bundle_plugin_skills(snapshot=resolver.snapshots / "session", bundle=resolver.factory_bundle("session"))
    assert 0 < len(skills) <= contract.PLUGIN_SKILLS_MAX
    with pytest.raises(ValidationError):
        contract.GoCheckAnswer.model_validate({
            **_answer_fields(), "plugin_skills": [{"name": f"s{i}", "markdown": ""} for i in range(contract.PLUGIN_SKILLS_MAX + 1)],
        })
    assert contract.GoCheckAnswer.model_validate({**_answer_fields(), "plugin_skills": [s.model_dump() for s in skills]})


def _answer_fields() -> dict:
    return {
        "session_id": "9e4a1b2c-0d3e-4f50-8a61-7b8c9d0e1f20", "launch_seq": 1, "name": "start", "flow_agent": "start_work",
        "work_item_id": "wi_1", "harness": "claude_code", "launch_mode": "own_login", "model": None, "effort": None,
        "ultracode": False, "mode": "manual", "permission_mode": None, "start_line": "Start", "memory_md": "",
        "auto_memory_directory": None, "library_folders": [], "sideload_locked": False, "hooks_locked": False,
    }


def test_every_tool_that_can_write_outside_cowork_is_a_write_tool():
    """A hosted session allows every Cowork tool but the write tools, and an
    engine session's Codex config approves them all, so a tool that can write
    outside Cowork, or destroy, and is missing from the list would run with no
    ask. MCP's defaults count a tool without hints as one that can do both."""
    from cowork.factory.mcp_tools import TOOLS

    outside_writers = {
        name for name, tool in TOOLS.items()
        if not tool.annotations.get("readOnlyHint", False) and (
            tool.annotations.get("openWorldHint", True) or tool.annotations.get("destructiveHint", True)
        )
    }
    assert outside_writers <= set(contract.COWORK_WRITE_TOOLS)


def test_the_linear_write_values_the_window_reads():
    """The names the window mirrors for a Linear ask outside its card: the New lines, the close check's field and the
    work item's."""
    from cowork.factory.inbox_new import NewLineCode
    from cowork.factory.lifecycle_contracts import OpenAsk
    from cowork.factory.linear_contracts import LinearWriteKind
    from cowork.factory.session_end import CloseCheckAsk

    assert get_args(LinearWriteKind) == ("ticket", "sub_issues", "update")
    assert [code for code in get_args(NewLineCode) if code.startswith("ask.linear_")] == [
        f"ask.linear_{kind}" for kind in get_args(LinearWriteKind)
    ]
    assert CloseCheckAsk.model_fields["linear_kind"].annotation == LinearWriteKind | None
    assert OpenAsk.model_fields["linear_kind"].annotation == LinearWriteKind | None
    takes_ticket = schemas.SnapshotWorkItem.model_fields["takes_linear_ticket"]
    assert takes_ticket.annotation is bool and takes_ticket.is_required()
    assert list(schemas.StartSignOff.model_fields) == ["session_id", "linear_ticket_due"]
    assert schemas.SnapshotWorkItem.model_fields["start_sign_off"].is_required()


def test_the_unlinked_ticket_values():
    """The names the window mirrors for a Start whose text holds ticket ids that link nothing."""
    from cowork.factory.schemas import factory_api_markers
    from cowork.factory.source_titles import UnlinkedTicket
    from cowork.factory.start_box import FactoryStartRequest

    assert contract.TICKETS_UNLINKED == "tickets_unlinked"
    assert get_args(contract.TicketRefResult) == ("not_found", "could_not_check")
    assert contract.SHOWN_TICKET_REFS_MAX == 10
    assert list(UnlinkedTicket.model_fields) == ["ref", "result"]
    assert FactoryStartRequest.model_fields["shown_ticket_refs"].default is None
    assert "start-box-ticket-ids" in factory_api_markers()


def test_the_coordinator_prepares_new_work_values():
    """The names the window mirrors for the coordinator's preparation of new work: Start's field and the refusals,
    the model menu's route and body, the suggestion's shape, the user's own picks and the API markers."""
    from cowork.factory.ask_records import Proposal, StartOwnPicks
    from cowork.factory.coordinator_suggestions import CoordinatorSuggestion
    from cowork.factory.model_menu import MODEL_MENU_MAX_MODELS, FactoryModelMenu, ModelMenuEntry
    from cowork.factory.schemas import FACTORY_API_MARKERS_DIR, SnapshotWorkItem, factory_api_markers
    from cowork.factory.work_item_contracts import Origin
    from cowork.factory.start_box import FactoryStartRequest
    from cowork.factory.work_item_contracts import Depth

    assert contract.FACTORY_MODEL_MENU_PATH == "/api/v1/factory/model-menu"
    assert list(FactoryModelMenu.model_fields) == ["harness", "models"]
    assert list(ModelMenuEntry.model_fields) == ["id", "efforts"]
    assert MODEL_MENU_MAX_MODELS == 200
    assert list(FactoryStartRequest.model_fields)[-3:] == ["coordinator_prepares", "own_picks", "shown_ticket_refs"]
    assert FactoryStartRequest.model_fields["coordinator_prepares"].default is False
    assert FactoryStartRequest.model_fields["own_picks"].default is None
    assert list(StartOwnPicks.model_fields) == ["harness", "model", "effort"]
    assert Proposal.model_fields["own_picks"].default is None
    assert list(CoordinatorSuggestion.model_fields) == [
        "work_kind", "model", "depth", "reason", "coordinator_name", "repositories", "repositories_from", "stored_at",
    ]
    assert get_args(Depth) == ("lean", "thorough")
    assert SnapshotWorkItem.model_fields["suggestion"].default is None
    assert "coordinator-prepares-new-work" in factory_api_markers()
    assert (FACTORY_API_MARKERS_DIR / "coordinator-prepares-new-work.md").read_text(encoding="utf-8") == (
        "work_item_suggest stores the coordinator's suggestion for a work item or a to-do, PUT "
        "/api/v1/factory/model-menu names the default harness's models with each one's effort levels, work items and "
        "to-dos carry suggestion, Start takes coordinator_prepares, and the send queue takes the coordinator_prepare "
        "and coordinator_suggest lines.\n"
    )
    assert "create-waits-for-start" in factory_api_markers()
    assert (FACTORY_API_MARKERS_DIR / "create-waits-for-start.md").read_text(encoding="utf-8") == (
        "A Start with coordinator_prepares creates the work item with its first agent's card open and no go, for every "
        "kind of work and with or without a coordinator, and a first agent's Start answers 422 repository_not_cloned while a "
        "repository its work item holds has no clone. A to-do's Start keeps the to-do's repositories, one with "
        "coordinator_prepares starts in the to-do's own mode, and work_item_suggest's repositories become a to-do's "
        "too.\n"
    )
    assert contract.REPOSITORY_NOT_CLONED == "repository_not_cloned"
    assert "start-own-picks" in factory_api_markers()
    assert "coordinator-creates-work-item" in factory_api_markers()
    assert list(Origin.model_fields) == ["page_id", "session_id", "url", "line", "added_by"]
    assert get_args(get_args(Origin.model_fields["added_by"].annotation)[0]) == ("coordinator",)


def test_the_wrap_up_causes_and_receipt_reasons_the_desktop_mirrors():
    """WRAP_UP_CAUSES in cowork's src/renderer/cowork/factory/inbox/inboxModel.ts and STOP_OBSERVATION_REASONS in its
    src/shared/factory-contract.ts hold the same values, which its paired contract test compares with these."""
    from cowork.factory.session_state import LineArguments
    from cowork.factory.session_stops import StopAttempt

    causes = ("background_tasks", "recurring_crons", "waiting_set", "dialog", "no_row", "not_typed")
    assert get_args(contract.WrapUpCause) == causes
    assert LineArguments.model_fields["cause"].annotation == contract.WrapUpCause | None
    assert StopAttempt.model_fields["overdue"].annotation == contract.WrapUpCause | None
    assert get_args(StopReceiptReason) == ("draft",)


def test_the_claude_trust_wait_fields_the_desktop_mirrors():
    """cowork's src/shared/factory-contract.ts mirrors these names, bounds and defaults: desktop main sends
    ``trust_folders`` on the spawn receipt to a sidecar that serves ``claude-trust-wait``, and the window reads the
    waiting folder from the row's ``line_args`` and the Inbox's ``trust_pending`` line, and sends Start again for a
    Claude Code row that owes its start line."""
    from cowork.factory.schemas import FACTORY_API_MARKERS_DIR, factory_api_markers
    from cowork.factory.session_state import LineArguments

    assert contract.CLAUDE_TRUST_WAIT_FOLDERS_MAX == contract.CLAUDE_TRUST_ANSWERS_MAX == 64 + 16 + 1
    assert contract.CLAUDE_TRUST_WAIT_FOLDER_MAX_CHARS == 32_768
    assert list(contract.ClaudeTrustWaitFolder.model_fields) == [
        "kind", "target", "name", "folder", "library", "working", "answerable", "inside", "inside_name",
    ]
    folder = {"kind": "repository", "target": "app", "name": "app", "folder": "/work/wt", "working": True,
              "answerable": True}
    assert contract.ClaudeTrustWaitFolder.model_validate(folder).library is False
    # ``inside`` and ``inside_name`` are left out until a folder sits inside a checkout.
    assert contract.ClaudeTrustWaitFolder.model_validate(folder).model_dump(mode="json").keys().isdisjoint(
        {"inside", "inside_name"},
    )
    inside = {**folder, "kind": "extra_folder", "answerable": False, "inside": "/work"}
    assert contract.ClaudeTrustWaitFolder.model_validate(inside).model_dump(mode="json")["inside"] == "/work"
    # The row's and the event's copy keep ``inside`` a path and carry the checkout's name beside it.
    named = contract.ClaudeTrustWaitFolder.model_validate({**inside, "inside_name": "app"}).model_dump(mode="json")
    assert (named["inside"], named["inside_name"]) == ("/work", "app")
    assert contract.CLAUDE_TRUST_SESSION_UNKNOWN == "claude_trust_session_unknown"
    for refused in (
        {**folder, "target": ""}, {**folder, "target": "t" * (contract.CLAUDE_TRUST_TARGET_MAX_CHARS + 1)},
        {**folder, "name": ""}, {**folder, "name": "n" * (contract.CLAUDE_TRUST_TARGET_MAX_CHARS + 1)},
        {**folder, "folder": ""}, {**folder, "folder": "/" + "f" * contract.CLAUDE_TRUST_WAIT_FOLDER_MAX_CHARS},
        {key: value for key, value in folder.items() if key != "working"},
        {key: value for key, value in folder.items() if key != "answerable"},
        {**folder, "kind": "folder"}, {**folder, "extra": True},
        {**folder, "inside": ""}, {**folder, "inside": "/" + "f" * contract.CLAUDE_TRUST_WAIT_FOLDER_MAX_CHARS},
        {**inside, "inside_name": ""}, {**inside, "inside_name": "n" * (contract.CLAUDE_TRUST_WAIT_FOLDER_MAX_CHARS + 1)},
    ):
        with pytest.raises(ValidationError):
            contract.ClaudeTrustWaitFolder.model_validate(refused)
    field = contract.HostedTabSpawned.model_fields["trust_folders"]
    assert (field.annotation, field.default_factory()) == (list[contract.ClaudeTrustWaitFolder], [])
    spawn = {"harness_session_id": None, "pid": 1, "cwd": "/w", "worktree": None, "extra_dirs": [],
             "resume_effort": None, "permission_pick": None, "cowork_tools": "flags"}
    with pytest.raises(ValidationError):
        contract.HostedTabSpawned.model_validate(
            {**spawn, "trust_folders": [folder] * (contract.CLAUDE_TRUST_WAIT_FOLDERS_MAX + 1)},
        )
    assert SessionTrustPendingData.model_fields["trust_folder"].annotation == contract.ClaudeTrustWaitFolder | None
    # The row's line and the event omit both fields while no folder is named, so every other line keeps its shape.
    assert LineArguments().model_dump(mode="json") == {
        "exit_code": None, "background_tasks": 0, "recurring_crons": 0, "reason": None, "until": None, "cause": None,
    }
    waiting = LineArguments(trust_folder=contract.ClaudeTrustWaitFolder.model_validate(folder), more_folders=2)
    assert waiting.model_dump(mode="json") == {
        **LineArguments().model_dump(mode="json"), "trust_folder": {**folder, "library": False}, "more_folders": 2,
    }
    assert SessionTrustPendingData().model_dump(mode="json") == {"prompt": "workspace_trust"}
    with pytest.raises(ValidationError):
        LineArguments(more_folders=-1)
    # Answer shows when any waiting folder is answerable, not only the first; both copies leave the flag out when
    # none is, so a wait from an older sidecar reads as none.
    for model in (LineArguments, SessionTrustPendingData):
        field = model.model_fields["answerable_any"]
        assert (field.annotation, field.default) == (bool, False), model.__name__
        assert model().answerable_any is False
        assert "answerable_any" not in model().model_dump(mode="json")
        assert model(answerable_any=True).model_dump(mode="json")["answerable_any"] is True
        with pytest.raises(ValidationError):
            model.model_validate({"answerable_any": "maybe"})
    assert contract.ClaudeRelaunchAnswer.model_fields["start_line"].annotation == str | None
    # Start again's start line goes only with a fresh session, and never with a held plan's go.
    fresh = {**CLAUDE_ANSWER, "conversation_empty": True, "start_line": "Start work"}
    assert RELAUNCH_ANSWER.validate_python(fresh).start_line == "Start work"
    for refused in (
        {**fresh, "conversation_empty": False},
        {**fresh, "held_plan_go": {"permission_mode": "default", "line": contract.PLAN_GO_LINE}},
    ):
        with pytest.raises(ValidationError):
            RELAUNCH_ANSWER.validate_python(refused)
    # The go's without-plugin line rides only with the start line it replaces, and is left out when the go had none.
    field = contract.ClaudeRelaunchAnswer.model_fields["start_line_without_plugin"]
    assert (field.annotation, field.default) == (str | None, None)
    assert "start_line_without_plugin" not in RELAUNCH_ANSWER.dump_python(
        RELAUNCH_ANSWER.validate_python(fresh), mode="json",
    )
    without_plugin = RELAUNCH_ANSWER.validate_python({**fresh, "start_line_without_plugin": "Start work."})
    assert RELAUNCH_ANSWER.dump_python(without_plugin, mode="json")["start_line_without_plugin"] == "Start work."
    with pytest.raises(ValidationError, match="start line without the plugin"):
        RELAUNCH_ANSWER.validate_python({**CLAUDE_ANSWER, "start_line_without_plugin": "Start work."})
    assert "claude-trust-wait" in factory_api_markers()
    assert (FACTORY_API_MARKERS_DIR / "claude-trust-wait.md").read_text(encoding="utf-8") == (
        "The hosted tab's spawn receipt takes `trust_folders`, the folders a Claude Code process will ask to trust, in "
        "Claude Code's order. While a Claude Code agent waits on its folder-trust prompt, its row's `line_args` and its "
        "Inbox entry's `trust_pending` New line name the first of them, and `answerable_any` says whether the project's "
        "trust question answers any of them. Start again (`start_again`) relaunches a Claude Code agent whose process "
        "never reached Claude Code with its go's start line, or `start_line_without_plugin` when Cowork's skills are off, "
        "on a fresh conversation. A Claude Code relaunch's `worktree_resources` names the repository of each of its "
        "worktrees. A folder inside a repository's checkout carries `inside`, and `inside_name` on the row, and the trust "
        "read takes `session_id` to list only the folders that agent waits on, marking the working folder with "
        "`working`.\n"
    )


def test_the_claude_trust_targets_the_desktop_mirrors():
    """A trust target is bounded at the Project's own Library folder's path, whose Save takes 4096 characters, and
    only the session read marks the target that is the agent's working folder."""
    from cowork.factory.library_folder import ProjectLibraryFolderSave

    assert contract.CLAUDE_TRUST_TARGET_MAX_CHARS == 4096
    (library_bound,) = ProjectLibraryFolderSave.model_fields["folder"].metadata
    assert library_bound.max_length == contract.CLAUDE_TRUST_TARGET_MAX_CHARS
    library = "/" + "l" * (contract.CLAUDE_TRUST_TARGET_MAX_CHARS - 1)
    answer = {"kind": "extra_folder", "target": library, "trusted": True}
    assert contract.ClaudeTrustAnswer.model_validate(answer).target == library
    with pytest.raises(ValidationError):
        contract.ClaudeTrustAnswer.model_validate({**answer, "target": library + "l"})
    assert list(contract.ClaudeTrustTarget.model_fields) == ["kind", "target", "name", "folder", "library", "working"]
    target = {"kind": "repository", "target": "res_1", "name": "app", "folder": "/work/app"}
    assert contract.ClaudeTrustTarget.model_validate(target).working is False
    assert contract.ClaudeTrustTarget.model_validate(target).model_dump(mode="json") == {**target, "library": False}
    working = contract.ClaudeTrustTarget.model_validate({**target, "working": True})
    assert working.model_dump(mode="json") == {**target, "library": False, "working": True}


def test_a_claude_code_relaunch_names_each_worktrees_repository():
    """Desktop main matches each worktree of a relaunch with the Project's trust answers by its resource id, so a
    restore with no tab of the agent still records the trusted repositories."""
    assert list(contract.WorktreeResource.model_fields) == ["path", "resource_id"]
    entry = {"path": "/worktrees/app", "resource_id": "res_1"}
    assert contract.WorktreeResource.model_validate(entry).model_dump(mode="json") == entry
    field = contract.ClaudeRelaunchAnswer.model_fields["worktree_resources"]
    assert (field.annotation, field.default_factory()) == (list[contract.WorktreeResource], [])
    # Left out when empty, so a relaunch with no repository worktree keeps its shape.
    assert "worktree_resources" not in RELAUNCH_ANSWER.dump_python(
        RELAUNCH_ANSWER.validate_python(CLAUDE_ANSWER), mode="json",
    )
    named = RELAUNCH_ANSWER.validate_python({**CLAUDE_ANSWER, "worktree_resources": [entry]})
    assert RELAUNCH_ANSWER.dump_python(named, mode="json")["worktree_resources"] == [entry]
    full = [
        {"path": f"/worktrees/{index}", "resource_id": f"res_{index}"} for index in range(contract.MAX_PROJECT_RESOURCES)
    ]
    answer = RELAUNCH_ANSWER.validate_python({**CLAUDE_ANSWER, "worktree_resources": full})
    assert len(answer.worktree_resources) == contract.MAX_PROJECT_RESOURCES
    for refused in (
        {**entry, "path": ""}, {**entry, "path": "/" + "p" * contract.CLAUDE_TRUST_WAIT_FOLDER_MAX_CHARS},
        {**entry, "resource_id": ""}, {**entry, "resource_id": "r" * (contract.CLAUDE_TRUST_TARGET_MAX_CHARS + 1)},
        {"path": "/worktrees/app"}, {**entry, "kind": "worktree"},
    ):
        with pytest.raises(ValidationError):
            contract.WorktreeResource.model_validate(refused)
    with pytest.raises(ValidationError):
        RELAUNCH_ANSWER.validate_python({**CLAUDE_ANSWER, "worktree_resources": [*full, entry]})
    with pytest.raises(ValidationError):
        contract.WorktreeResource.model_validate(entry).path = "/other"  # type: ignore[misc]


def test_the_inbox_trust_line_names_the_waiting_folder_and_its_checkout():
    """The Inbox's ``trust_pending`` line carries the waiting folder's path and, for a folder inside a checkout, the
    checkout's name, which the window formats as the row does. Every other line leaves both out."""
    from cowork.factory.inbox_new import NewLineParams

    assert NewLineParams().model_dump(mode="json").keys().isdisjoint({"folder", "inside"})
    line = NewLineParams(agent="build", target="docs", folder="/work/app/docs", inside="app")
    assert line.model_dump(mode="json", exclude_defaults=True) == {
        "agent": "build", "target": "docs", "folder": "/work/app/docs", "inside": "app",
    }
    for refused in (
        {"folder": ""}, {"folder": "/" + "f" * contract.CLAUDE_TRUST_WAIT_FOLDER_MAX_CHARS},
        {"inside": ""}, {"inside": "n" * (contract.CLAUDE_TRUST_WAIT_FOLDER_MAX_CHARS + 1)},
    ):
        with pytest.raises(ValidationError):
            NewLineParams.model_validate(refused)


def test_the_kind_stages_answer_the_window_mirrors():
    """Mirrored as FactoryKindStages and its parts in cowork's src/shared/factory-contract.ts."""
    from cowork.factory import kind_stage_contract as stages
    from cowork.factory.stage_steps import KIND_STEP_KEYS, StepsErrorCode

    assert stages.FACTORY_KIND_STAGES_PATH == "/api/v1/factory/kind-stages"
    assert KIND_STEP_KEYS == {"start_work": "cowork.steps.start-work", "build": "cowork.steps.build",
                              "review": "cowork.steps.review"}
    assert get_args(StepsErrorCode) == ("id", "label", "marker", "repeated", "too_long", "too_many", "one_line", "order",
                                        "reserved", "comma")
    assert get_args(stages.StageSkillState) == ("ready", "disabled", "missing", "unavailable")
    assert get_args(stages.KindLock) == ("managed", "own_skill", "unavailable")
    assert get_args(stages.StageLock) == ("factory", "managed")
    assert {model: list(getattr(stages, model).model_fields) for model in (
        "StageSkill", "KindStage", "KindVersion", "KindStages", "FactoryKindStages", "StageStepWrite", "KindStageWrite",
    )} == {
        "StageSkill": ["name", "state", "layer", "source_name", "replaced"],
        "KindStage": ["flow_agent", "skill", "factory_skill", "steps", "slots", "rename_steps", "remove_steps",
                      "steps_from_kind", "steps_are_mine", "steps_below", "shared_kinds", "steps_invalid", "steps_lock",
                      "skill_lock", "send_back_to"],
        "KindVersion": ["form", "has_text", "applies"],
        "KindStages": ["work_kind", "skill", "version", "reset_deletes", "lock", "stages"],
        "FactoryKindStages": ["project_id", "kinds"],
        "StageStepWrite": ["id", "label", "waits"],
        "KindStageWrite": ["skill", "steps", "shown"],
    }
