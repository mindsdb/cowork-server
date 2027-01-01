"""Streaming producer selection: COWORK_TURN_BACKEND=remote routes the turn
through the Redis-backed remote producer instead of the in-process detached
run; unset/"inprocess" must stay byte-identical to today.

Built without __init__ (same pattern as tests/test_turn_errors.py) so no
DB/harness setup is needed - the DB-touching pieces (_remote_seed_history and
the persistence layer inside _produce_remote) are stubbed, and its database
units run inline on fakes (inline_run_db) unless a test needs the real ones.
"""
from __future__ import annotations
from tests._event_loop import on_the_event_loop
from tests._logging_assertions import assert_log_fields
from tests.turnqueue.test_producer import turn_key_details_from

import asyncio
import itertools
import json
from contextlib import contextmanager
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple
from uuid import UUID, uuid4

import pytest
from anton.cloud_turn.session import drain_pending_connectors
from anton.core.tools.connector_draft import ConnectorDraftBox, connector_draft_tool

import cowork.handlers.responses as responses_mod
from cowork.common import event_clock
from cowork.handlers.responses import ResponsesHandler, _RemoteArtifactsDir
from cowork.handlers.turn_errors import ALLOWANCE_EXHAUSTED_USER_MESSAGE, FREE_SERVING_PAUSED_USER_MESSAGE
from cowork.services.artifact_identity import ListedIds
from cowork.services.connectors.custom_connectors import CustomConnectorService
from cowork.streaming.registry import TurnLifecycle
from cowork.turnqueue import producer as prod
from cowork.turnqueue.producer import RemoteWorkspace

from _fakes import QueuedPipeline, inline_run_db, opens


class _FakeScope:
    org_id = "org-123"
    # A partitioned scope, which cowork.db.units.run_efs reads for the share.
    partitioned = True
    user_id = "user-456"
    # Outside org tenancy, as record_new_artifacts has always read this
    # scope, so its artifacts keep no location rows and a turn end asks for
    # no self-heal (artifact_locations.keeps_locations).
    org_mode = False


class _FakeScoped:
    scope = _FakeScope()


class _FakeBuffer:
    is_closed = False

    async def append(self, *args, **kwargs):
        pass

    async def close(self, *args, **kwargs):
        self.is_closed = True


def _handler() -> ResponsesHandler:
    handler = object.__new__(ResponsesHandler)
    handler.schedule_id = None
    handler.scope = _FakeScope()
    handler.interactive = True
    return handler


def _kwargs(**overrides) -> dict:
    base = dict(
        conv_id=uuid4(),
        harness_input=[{"type": "text", "text": "hello there"}],
        original_content="hello there",
        model="anton",
        reasoning_effort=None,
        disabled=None,
        harness_name="anton",
        harness_id="anton",
        buffer=object(),
        trace_tags=None,
        trace_metadata=None,
        first_take=None,
        docs=True,
    )
    base.update(overrides)
    return base


def _msg(role, content, msg_id=None):
    return SimpleNamespace(
        id=msg_id or uuid4(),
        role=role,
        to_openai_message=lambda: SimpleNamespace(
            model_dump=lambda **kw: {"role": role, "content": content}
        ),
    )


def _fake_history(monkeypatch, rows, *, enabled=True, summary=None, cutoff_id=None):
    """Point `_remote_seed_history` at `rows` with the given saved compaction."""

    class FakeConversationService:
        def __init__(self, session):
            pass

        def get_ordered_messages(self, conv_id):
            return rows

        def get_conversation(self, conv_id):
            return SimpleNamespace(
                history_summary=summary, history_summary_cutoff_id=cutoff_id,
            )

    monkeypatch.setattr(responses_mod, "ConversationService", FakeConversationService)
    monkeypatch.setattr(
        responses_mod, "get_user_settings",
        lambda scope=None: SimpleNamespace(history_compaction_enabled=enabled),
    )


def test_remote_history_scrubs_secrets(monkeypatch):
    """The pod's harness scrubs only the CURRENT turn's input, never the
    replayed history it gets handed — so the seed must scrub before the
    payload is json.dumps'd into the Redis job."""
    leaked_key = "sk-" + "a" * 30
    _fake_history(monkeypatch, [_msg("user", f"my key is {leaked_key}")])

    history, _ = ResponsesHandler._remote_seed_history(_FakeScoped(), uuid4())

    assert leaked_key not in json.dumps(history)
    assert "[REDACTED_API_KEY]" in history[0]["content"]


async def test_remote_history_scrubs_a_registered_vault_secret_by_value(monkeypatch, tmp_path, request):
    """A datasource password has no API-key shape, so only its registered
    value can redact it before the seed lands in the Redis job. The call
    sites are pinned by their own ordering tests."""
    from anton.core.datasources.data_vault import LocalDataVault
    from anton.utils.datasources import _reset_registered_ds_vars

    from cowork.services.connectors.vault_secrets import register_vault_secrets
    from cowork.db.scoped import LOCAL_SCOPE

    monkeypatch.setenv("COWORK_VAULT_DIR", str(tmp_path / "vault"))
    LocalDataVault(tmp_path / "vault").save("postgres", "mydb", {
        "host": "db.example.com", "port": "5432", "database": "app",
        "user": "svc", "password": "hunter2xyz",
    })
    request.addfinalizer(_reset_registered_ds_vars)

    await register_vault_secrets(LOCAL_SCOPE)
    _fake_history(monkeypatch, [_msg("user", "the password is hunter2xyz")])

    history, _ = ResponsesHandler._remote_seed_history(_FakeScoped(), uuid4())

    blob = json.dumps(history)
    assert "hunter2xyz" not in blob
    assert "[DS_" in blob


# ── seeding the pod with the saved compaction ────────────────────────────────


def test_remote_seed_replays_summary_and_tail_instead_of_everything(monkeypatch):
    """Without this the job carries the whole conversation every turn, and the
    pod re-summarizes what it already summarized last turn.

    The separator after the summary is counted, not incidental: the pod's
    `covered_through` counts it too, so `synthetic_prefix_len` is what keeps
    the cutoff off by zero rather than by one.
    """
    cutoff = uuid4()
    rows = [
        _msg("user", "turn one"),
        _msg("assistant", "reply one", msg_id=cutoff),
        _msg("user", "turn two"),
    ]
    _fake_history(monkeypatch, rows, summary="EARLIER: one happened", cutoff_id=cutoff)

    history, seed_info = ResponsesHandler._remote_seed_history(_FakeScoped(), uuid4())

    assert [m["content"] for m in history] == [
        "EARLIER: one happened",
        "Understood — using that as reference.",
        "turn two",
    ]
    assert seed_info["tail_start"] == 2
    assert seed_info["synthetic_prefix_len"] == 2
    assert seed_info["message_ids"] == [m.id for m in rows]


def test_remote_seed_replays_everything_when_compaction_is_off(monkeypatch):
    rows = [_msg("user", "turn one"), _msg("assistant", "reply one")]
    _fake_history(monkeypatch, rows, enabled=False,
                  summary="EARLIER: one happened", cutoff_id=rows[1].id)

    history, seed_info = ResponsesHandler._remote_seed_history(_FakeScoped(), uuid4())

    assert [m["content"] for m in history] == ["turn one", "reply one"]
    assert seed_info is None  # nothing to map a compaction onto


def test_remote_seed_ignores_a_cutoff_whose_message_is_gone(monkeypatch):
    """A deleted cutoff message would otherwise silently drop every turn the
    summary claimed to cover."""
    rows = [_msg("user", "turn one"), _msg("assistant", "reply one")]
    _fake_history(monkeypatch, rows, summary="EARLIER: one happened", cutoff_id=uuid4())

    history, seed_info = ResponsesHandler._remote_seed_history(_FakeScoped(), uuid4())

    assert [m["content"] for m in history] == ["turn one", "reply one"]
    assert seed_info["synthetic_prefix_len"] == 0


def test_remote_backend_selected(monkeypatch):
    monkeypatch.setenv("COWORK_TURN_BACKEND", "remote")

    called = {}

    handler = _handler()

    def _boom(**kwargs):
        raise AssertionError("in-process _produce must not run when backend=remote")

    handler._produce = _boom

    def fake_produce_remote(**kwargs):
        called.update(kwargs)
        return "remote-sentinel"

    handler._produce_remote = fake_produce_remote

    kwargs = _kwargs()
    result = handler._select_producer(**kwargs)

    assert result == "remote-sentinel"
    assert called["conv_id"] == kwargs["conv_id"]
    assert called["input_text"] == "hello there"
    assert called["original_content"] == "hello there"
    assert called["model"] == "anton"
    assert called["harness_id"] == "anton"
    assert called["buffer"] is kwargs["buffer"]


def test_memory_off_reaches_the_remote_producer_through_select_producer(monkeypatch):
    """handle() computes memory_off once and must thread it through
    _select_producer into _produce_remote: a dropped kwarg here would bring
    back project memory and the pod's global mount with every other test
    (which pass it directly to stream_remote_replies) still green."""
    monkeypatch.setenv("COWORK_TURN_BACKEND", "remote")
    handler = _handler()
    handler._produce = lambda **kwargs: (_ for _ in ()).throw(AssertionError("must route remote"))
    called = {}
    handler._produce_remote = lambda **kwargs: called.update(kwargs)

    handler._select_producer(**_kwargs(memory_off=True))

    assert called["memory_off"] is True


async def _no_earlier_answers(*, conversation_id, scope):
    """The earlier answers' read, finding none, so a turn's figures keep the
    origins this turn gives them."""
    return ()


def _writable_memory_target(session, conv_id, workspace):
    return responses_mod._TurnMemoryTarget(workspace.project_id if workspace else None, "/projects/example", True)


def _remote_handler(monkeypatch, saved):
    """Handler wired for _produce_remote with the DB layer faked out."""
    handler = _handler()
    handler.principal = object()
    monkeypatch.setattr(ResponsesHandler, "_remote_seed_history", staticmethod(lambda session, conv_id: ([], None)))
    monkeypatch.setattr(ResponsesHandler, "_remote_memory_target", staticmethod(_writable_memory_target))

    class FakeConversationService:
        def __init__(self, session):
            pass

        def get_conversation(self, conv_id):
            # In no project, so staging copies no project files.
            return SimpleNamespace(project=None)

        def save_user_message(self, conv_id, content, created_at=None, *, pending=False):
            saved["user"] = content
            saved["user_pending"] = pending
            msg = SimpleNamespace(id=uuid4())
            saved["user_id"] = msg.id
            return msg

        def clear_pending(self, conv_id, *, message_id=None):
            saved["finalized"] = True
            saved["finalized_id"] = message_id
            return True

        def save_assistant_turn(self, conv_id, text, events, harness=None, tool_rows=None):
            saved["assistant"] = text
            saved["events"] = events
            saved["harness"] = harness
            saved["tool_rows"] = tool_rows

    monkeypatch.setattr(responses_mod, "ConversationService", FakeConversationService)
    monkeypatch.setattr(responses_mod, "run_db", inline_run_db(_FakeUnitSession()))
    # The skills block's unit, on the file store's threads.
    monkeypatch.setattr(responses_mod, "run_efs_unit", inline_run_db(_FakeUnitSession()))
    monkeypatch.setattr(responses_mod, "read_earlier_answers", _no_earlier_answers)
    monkeypatch.setattr(responses_mod, "scope_from_principal", lambda p: _FakeScope())
    return handler


class _FakeUnitSession:
    """What a unit's function gets when inline_run_db runs it."""

    scope = _FakeScope()

    def rollback(self):
        pass


async def test_the_producer_task_scrubs_the_job_history_with_the_requests_registration(
    monkeypatch, tmp_path, request,
):
    """handle() registers the vault's secrets in the request task, while the
    job history is built in the producer task the run registry spawns. The
    registration must reach it, or the pod gets the password in plain text."""
    from anton.core.datasources.data_vault import LocalDataVault
    from anton.utils.datasources import _reset_registered_ds_vars

    from cowork.db.scoped import LOCAL_SCOPE
    from cowork.services.connectors.vault_secrets import register_vault_secrets
    from cowork.streaming.registry import RunRegistry

    monkeypatch.setenv("COWORK_VAULT_DIR", str(tmp_path / "vault"))
    LocalDataVault(tmp_path / "vault").save("postgres", "mydb", {
        "host": "db.example.com", "port": "5432", "database": "app",
        "user": "svc", "password": "hunter2xyz",
    })
    request.addfinalizer(_reset_registered_ds_vars)

    real_seed_history = ResponsesHandler._remote_seed_history
    handler = _remote_handler(monkeypatch, {})
    # The real seed builder, run where the producer runs it.
    monkeypatch.setattr(
        ResponsesHandler, "_remote_seed_history",
        staticmethod(lambda session, conv_id: real_seed_history(_FakeScoped(), conv_id)),
    )
    rows = [_msg("user", "the password is hunter2xyz")]

    class ConversationServiceWithHistory(responses_mod.ConversationService):
        def get_ordered_messages(self, conv_id):
            return rows

        def get_conversation(self, conv_id):
            return SimpleNamespace(
                history_summary=None, history_summary_cutoff_id=None, project=None,
            )

    monkeypatch.setattr(responses_mod, "ConversationService", ConversationServiceWithHistory)
    monkeypatch.setattr(
        responses_mod, "get_user_settings",
        lambda scope=None: SimpleNamespace(history_compaction_enabled=True),
    )
    captured = {}

    async def fake_replies(**kwargs):
        captured.update(kwargs)
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    class _Buffer(_FakeBuffer):
        latest_seq = 0

    conv_id = uuid4()
    buffer = _Buffer()
    await register_vault_secrets(LOCAL_SCOPE)
    run = await RunRegistry().start(
        conversation_id=str(conv_id),
        turn_id=0,
        open_buffer=opens(buffer),
        produce=lambda buffer: handler._produce_remote(
            conv_id=conv_id,
            input_text="hi",
            original_content="hi",
            model="anton",
            harness_id="anton",
            buffer=buffer,
        ),
    )
    await run.task

    blob = json.dumps(captured["history"])
    assert "hunter2xyz" not in blob
    assert "[DS_" in blob


def test_remote_memory_filters_out_personal_global_tier(monkeypatch):
    monkeypatch.setattr(
        responses_mod,
        "build_turn_memory",
        lambda scope, path: {
            "global": {"rules": "private"},
            "project": {"rules": "shared", "lessons": "learned"},
        },
    )

    assert ResponsesHandler._remote_memory(_FakeScoped(), uuid4(), "/current/project") == {
        "project": {"rules": "shared", "lessons": "learned"}
    }


@pytest.mark.asyncio
async def test_produce_remote_passes_project_memory_to_turnqueue(monkeypatch):
    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    expected = {"project": {"rules": "shared", "lessons": "learned"}}
    monkeypatch.setattr(ResponsesHandler, "_remote_memory", staticmethod(lambda session, conv_id, project_path: expected))
    captured = {}

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        captured.update(kwargs)
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(),
        input_text="hi",
        original_content="hi",
        model="anton",
        harness_id="anton",
        buffer=_FakeBuffer(),
    )

    assert captured["memory"] == expected


@pytest.mark.asyncio
async def test_memory_off_remote_turn_sends_no_project_memory_block(monkeypatch):
    """A memory-off cloud turn must not hand the pod project memory that
    exists on disk: _read_remote_turn_inputs(with_memory=not memory_off)
    is the only thing standing between a stored lesson and the job."""
    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    stored = {"project": {"rules": "shared", "lessons": "learned"}}
    monkeypatch.setattr(ResponsesHandler, "_remote_memory", staticmethod(lambda session, conv_id, project_path: stored))
    captured = {}

    async def fake_replies(**kwargs):
        captured.update(kwargs)
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(),
        input_text="hi",
        original_content="hi",
        model="anton",
        harness_id="anton",
        buffer=_FakeBuffer(),
        memory_off=True,
    )

    assert captured["memory"] is None


@pytest.mark.asyncio
async def test_produce_remote_passes_started_at_to_turnqueue(monkeypatch):
    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    monkeypatch.setattr(
        ResponsesHandler, "_remote_started_at", staticmethod(lambda session, conv_id: "2026-09-01T08:15:00"),
    )
    captured = {}

    async def fake_replies(**kwargs):
        captured.update(kwargs)
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(),
        input_text="hi",
        original_content="hi",
        model="anton",
        harness_id="anton",
        buffer=_FakeBuffer(),
    )

    assert captured["started_at"] == "2026-09-01T08:15:00"


def test_remote_started_at_reads_created_at_and_degrades_to_none(monkeypatch):
    from datetime import datetime

    class Service:
        def __init__(self, session):
            pass

        def get_conversation(self, conv_id):
            return SimpleNamespace(created_at=datetime(2026, 9, 1, 8, 15))

    monkeypatch.setattr(responses_mod, "ConversationService", Service)
    assert ResponsesHandler._remote_started_at(object(), uuid4()) == "2026-09-01T08:15:00"

    class Missing(Service):
        def get_conversation(self, conv_id):
            raise ValueError("Conversation not found")

    monkeypatch.setattr(responses_mod, "ConversationService", Missing)
    assert ResponsesHandler._remote_started_at(object(), uuid4()) is None


# ── saving the pod's compaction result ───────────────────────────────────────


def _capture_compaction(monkeypatch):
    """Record what `update_history_compaction` is called with, if anything."""
    saved = {}

    class Service:
        def __init__(self, session):
            pass

        def update_history_compaction(self, conv_id, summary, cutoff_id):
            saved.update(conv_id=conv_id, summary=summary, cutoff_id=cutoff_id)

    monkeypatch.setattr(responses_mod, "ConversationService", Service)
    return saved


_IDS = [uuid4() for _ in range(4)]
_SEED = {"message_ids": _IDS, "tail_start": 0, "synthetic_prefix_len": 0}


def test_compaction_cutoff_maps_onto_our_own_message_ids(monkeypatch):
    """`covered_through` counts the seeded list; the cutoff must name the last
    message it covers, or the next turn replays turns the summary already ate."""
    saved = _capture_compaction(monkeypatch)
    conv_id = uuid4()

    ResponsesHandler._persist_remote_compaction(
        _FakeUnitSession(), conv_id=conv_id,
        data={"summary": "EARLIER: …", "covered_through": 3}, seed_info=_SEED,
    )

    assert saved == {"conv_id": conv_id, "summary": "EARLIER: …", "cutoff_id": _IDS[2]}


def test_compaction_cutoff_skips_the_synthetic_prefix(monkeypatch):
    """The summary and its separator are seeded ahead of real messages and
    counted by the pod, so they come off before the count is mapped."""
    saved = _capture_compaction(monkeypatch)
    seed = {"message_ids": _IDS, "tail_start": 1, "synthetic_prefix_len": 2}

    ResponsesHandler._persist_remote_compaction(
        _FakeUnitSession(), conv_id=uuid4(),
        data={"summary": "EARLIER: …", "covered_through": 4}, seed_info=seed,
    )

    # 4 counted - 2 synthetic = 2 real, starting at tail_start 1 -> _IDS[2]
    assert saved["cutoff_id"] == _IDS[2]


@pytest.mark.parametrize("data", [
    {"summary": "EARLIER: …", "covered_through": 99},  # past the end
    {"summary": "EARLIER: …", "covered_through": 0},   # covers nothing
    {"summary": "", "covered_through": 2},             # malformed/empty event
    {"covered_through": 2},                            # field absent entirely
])
def test_an_untrustworthy_compaction_is_dropped_not_guessed(monkeypatch, data, caplog):
    """The pod is semi-trusted and a wrong cutoff silently deletes real turns
    from every later replay; falling back to full history is the safe failure.

    Checked as a clean skip, not merely "nothing saved": reaching persistence
    and being rescued by the exception handler would log an error per turn for
    a case that is expected, burying the failures that aren't."""
    saved = _capture_compaction(monkeypatch)

    with caplog.at_level(logging.ERROR, logger="cowork.handlers.responses"):
        ResponsesHandler._persist_remote_compaction(
            _FakeUnitSession(), conv_id=uuid4(), data=data, seed_info=_SEED,
        )

    assert saved == {}
    assert caplog.records == []


@pytest.mark.parametrize("data", [
    {"summary": "EARLIER: …", "covered_through": "3"},       # count as a string
    {"summary": "EARLIER: …", "covered_through": 2.5},       # count as a float
    {"summary": {"text": "EARLIER: …"}, "covered_through": 2},  # summary not a string
])
def test_a_wrongly_typed_compaction_frame_cannot_fail_the_turn(monkeypatch, data, caplog):
    """Types come from the pod, and the cutoff arithmetic runs outside the
    persistence try/except — a string count raising there takes down the turn
    the frame arrived on. Logged, unlike the in-range skips above: a frame that
    doesn't typecheck means the contract is broken, not that there's nothing to
    save."""
    saved = _capture_compaction(monkeypatch)

    with caplog.at_level(logging.WARNING, logger="cowork.handlers.responses"):
        ResponsesHandler._persist_remote_compaction(
            _FakeUnitSession(), conv_id=uuid4(), data=data, seed_info=_SEED,
        )

    assert saved == {}
    assert "malformed compaction frame" in caplog.text


def test_an_oversized_summary_is_rejected_rather_than_stored(monkeypatch, caplog):
    """The summary is sticky — seeded into history on every later turn until
    something re-summarizes it — and the producer only warns about an oversized
    request line before sending it anyway. Storing a multi-megabyte one wedges
    the conversation permanently; dropping the frame costs one full replay."""
    saved = _capture_compaction(monkeypatch)
    summary = "x" * (responses_mod._MAX_COMPACTION_SUMMARY_BYTES + 1)

    with caplog.at_level(logging.WARNING, logger="cowork.handlers.responses"):
        ResponsesHandler._persist_remote_compaction(
            _FakeUnitSession(), conv_id=uuid4(),
            data={"summary": summary, "covered_through": 3}, seed_info=_SEED,
        )

    assert saved == {}
    assert "over the" in caplog.text


def test_a_summary_at_the_cap_is_still_stored(monkeypatch):
    """The cap rejects only what exceeds it: a legitimate summary near the
    budget must not be silently dropped."""
    saved = _capture_compaction(monkeypatch)
    summary = "x" * responses_mod._MAX_COMPACTION_SUMMARY_BYTES

    ResponsesHandler._persist_remote_compaction(
        _FakeUnitSession(), conv_id=uuid4(),
        data={"summary": summary, "covered_through": 3}, seed_info=_SEED,
    )

    assert saved["cutoff_id"] == _IDS[2]


def test_no_compaction_is_saved_when_seeding_was_disabled(monkeypatch):
    """Compaction off means the pod got full history, so `covered_through`
    counts a list we never built a mapping for."""
    saved = _capture_compaction(monkeypatch)

    ResponsesHandler._persist_remote_compaction(
        _FakeUnitSession(), conv_id=uuid4(),
        data={"summary": "EARLIER: …", "covered_through": 2}, seed_info=None,
    )

    assert saved == {}


@pytest.mark.asyncio
async def test_produce_remote_saves_the_pods_compaction(monkeypatch):
    """End of the wire: a turn_compaction reply reaches persistence."""
    handler = _remote_handler(monkeypatch, {})
    monkeypatch.setattr(ResponsesHandler, "_remote_seed_history", staticmethod(lambda session, conv_id: ([], _SEED)))
    persisted = {}
    monkeypatch.setattr(
        ResponsesHandler, "_persist_remote_compaction",
        staticmethod(lambda session, *, conv_id, data, seed_info: persisted.update(data=data, seed_info=seed_info)),
    )

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_compaction", {"summary": "EARLIER: …", "covered_through": 3}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    assert persisted["data"] == {"summary": "EARLIER: …", "covered_through": 3}
    assert persisted["seed_info"] is _SEED


def test_persist_turn_memory_refetches_under_project_lock(monkeypatch):
    import cowork.services.shared_resources as shared_resources

    project_id = uuid4()
    conversation = SimpleNamespace(project_id=project_id)
    project = SimpleNamespace(id=project_id, path="/projects/renamed")
    events = []

    class FakeConversationService:
        def __init__(self, session):
            pass

        def get_conversation(self, conv_id):
            events.append("conversation")
            return conversation

    class FakeSession:
        scope = _FakeScope()

        def get(self, model, ident):
            events.append("project")
            assert ident == project_id
            return project

        def refresh(self, row):
            events.append("refresh-project" if row is project else "refresh-conversation")

    class FakeAccess:
        def __init__(self, session, principal):
            self.session = session

        @contextmanager
        def coordination_lock(self, kind, key):
            events.append("lock-enter")
            yield
            events.append("lock-exit")

    def fake_apply(scope, path, entries, **kwargs):
        events.append(("apply", path, entries))
        assert kwargs["project_id"] == project_id
        assert isinstance(kwargs["access"], FakeAccess)
        return 1

    monkeypatch.setattr(responses_mod, "ConversationService", FakeConversationService)
    monkeypatch.setattr(responses_mod, "apply_turn_memory", fake_apply)
    monkeypatch.setattr(shared_resources, "SharedResourceAccess", FakeAccess)
    monkeypatch.setattr(
        responses_mod, "get_user_settings",
        lambda scope=None: SimpleNamespace(memory_enabled=True, memory_mode="autopilot"),
    )

    entries = [{"text": "remember", "kind": "always", "scope": "project"}]
    ResponsesHandler._persist_turn_memory(FakeSession(), uuid4(), entries, object(), str(project_id))

    assert events == [
        "conversation",
        "lock-enter",
        "conversation",
        "refresh-conversation",
        "project",
        "refresh-project",
        ("apply", "/projects/renamed", entries),
        "lock-exit",
    ]


@pytest.fixture()
def memory_write_fakes(monkeypatch):
    """The collaborators of ``_persist_turn_memory`` as fakes that record what
    reached the write, so a test can tell "dropped" from "written"."""
    import cowork.services.shared_resources as shared_resources

    project_id = uuid4()
    conversation = SimpleNamespace(project_id=project_id)
    project = SimpleNamespace(id=project_id, path="/projects/one")
    written: list[list] = []

    class FakeConversationService:
        def __init__(self, session):
            pass

        def get_conversation(self, conv_id):
            return conversation

    class FakeSession:
        scope = _FakeScope()

        def get(self, model, ident):
            return project

        def refresh(self, row):
            pass

    class FakeAccess:
        def __init__(self, session, principal):
            pass

        @contextmanager
        def coordination_lock(self, kind, key):
            yield

    def fake_apply(scope, path, entries, **kwargs):
        written.append(entries)
        return len(entries)

    monkeypatch.setattr(responses_mod, "ConversationService", FakeConversationService)
    monkeypatch.setattr(responses_mod, "apply_turn_memory", fake_apply)
    monkeypatch.setattr(shared_resources, "SharedResourceAccess", FakeAccess)
    return SimpleNamespace(session=FakeSession(), written=written, project_id=str(project_id))


@pytest.mark.parametrize(
    "settings",
    [
        SimpleNamespace(memory_enabled=True, memory_mode="off"),
        SimpleNamespace(memory_enabled=False, memory_mode="autopilot"),
    ],
    ids=["mode-off", "memory-disabled"],
)
def test_memory_off_drops_what_the_pod_asked_to_remember(monkeypatch, memory_write_fakes, settings):
    """The desktop harness turns either setting into mode "off" and writes
    nothing; the cloud path honours the same two settings."""
    monkeypatch.setattr(responses_mod, "get_user_settings", lambda scope=None: settings)
    entries = [{"text": "remember", "kind": "always", "scope": "project"}]

    ResponsesHandler._persist_turn_memory(memory_write_fakes.session, uuid4(), entries, object(), memory_write_fakes.project_id)

    assert memory_write_fakes.written == []


@pytest.mark.parametrize("mode", ["autopilot", "copilot"])
def test_memory_on_still_writes(monkeypatch, memory_write_fakes, mode):
    """Guards the test above: a settings read that raised would also skip the
    write, so the on modes must be seen to reach it."""
    monkeypatch.setattr(
        responses_mod, "get_user_settings",
        lambda scope=None: SimpleNamespace(memory_enabled=True, memory_mode=mode),
    )
    entries = [{"text": "remember", "kind": "always", "scope": "project"}]

    ResponsesHandler._persist_turn_memory(memory_write_fakes.session, uuid4(), entries, object(), memory_write_fakes.project_id)

    assert memory_write_fakes.written == [entries]


def test_a_memory_write_logs_its_count_and_conversation_as_fields(monkeypatch, memory_write_fakes, caplog):
    """The deployments' JSON log keeps a line's static message and drops its
    template values, so the write's INFO line carries how many entries it
    applied and the conversation as fields, with no template values."""
    from cowork.common.structured_logging import make_formatter

    monkeypatch.setattr(
        responses_mod, "get_user_settings",
        lambda scope=None: SimpleNamespace(memory_enabled=True, memory_mode="autopilot"),
    )
    conv_id = uuid4()
    entries = [
        {"text": "remember", "kind": "always", "scope": "project"},
        {"text": "and this", "kind": "lesson", "scope": "global"},
    ]

    with caplog.at_level(logging.INFO, logger=responses_mod.logger.name):
        ResponsesHandler._persist_turn_memory(memory_write_fakes.session, conv_id, entries, object(), memory_write_fakes.project_id)

    [record] = [
        r for r in caplog.records if r.name == responses_mod.logger.name and r.levelno == logging.INFO
    ]
    assert record.args == ()
    line = json.loads(make_formatter().format(record))
    assert (line["message"], line["count"], line["conversation_id"]) == (
        "[responses] applied the memory entries a remote turn sent", 2, str(conv_id),
    )


def test_switching_memory_off_takes_effect_on_the_next_turn(memory_write_fakes):
    from cowork.common.settings.user_settings import UserSettings, use_turn_settings

    session = memory_write_fakes.session
    settings = UserSettings.model_construct(memory_enabled=True, memory_mode="autopilot")
    entries = [{"text": "Use teal", "kind": "always", "scope": "project"}]
    args = session, uuid4(), entries, object(), memory_write_fakes.project_id
    with use_turn_settings(session.scope, settings):
        next_settings = settings.model_copy(update={"memory_enabled": False})
        assert ResponsesHandler._persist_turn_memory(*args) is not None
    with use_turn_settings(session.scope, next_settings):
        assert ResponsesHandler._persist_turn_memory(*args) is None
    assert memory_write_fakes.written == [entries]


def test_refused_project_write_does_not_count_toward_compaction(monkeypatch, memory_write_fakes):
    from cowork.services.memory import TurnMemoryWrite

    monkeypatch.setattr(responses_mod, "get_user_settings",
                        lambda scope: SimpleNamespace(memory_enabled=True, memory_mode="autopilot"))
    entries = [
        {"text": "Team format", "kind": "always", "scope": "project"},
        {"text": "Use teal", "kind": "always", "scope": "global"},
    ]

    def write_personal_only(scope, path, items, **kwargs):
        assert path is None
        return 1

    monkeypatch.setattr(responses_mod, "apply_turn_memory", write_personal_only)
    saved = ResponsesHandler._persist_turn_memory(
        memory_write_fakes.session, uuid4(), entries, object(), str(uuid4()),
    )
    assert saved == TurnMemoryWrite(UUID(memory_write_fakes.project_id), personal=1, project=0)


def test_a_failed_settings_read_writes_nothing(monkeypatch, memory_write_fakes):
    """Fail closed: with the settings unknown, a user who turned memory off must
    not get a write, and the turn itself must not fail over it."""
    def raising(scope=None):
        raise RuntimeError("settings store down")

    monkeypatch.setattr(responses_mod, "get_user_settings", raising)
    entries = [{"text": "remember", "kind": "always", "scope": "project"}]

    ResponsesHandler._persist_turn_memory(memory_write_fakes.session, uuid4(), entries, object(), memory_write_fakes.project_id)

    assert memory_write_fakes.written == []


def test_persist_turn_memory_reports_where_the_entries_went(monkeypatch, memory_write_fakes):
    from cowork.services.memory import TurnMemoryWrite

    monkeypatch.setattr(
        responses_mod, "get_user_settings",
        lambda scope=None: SimpleNamespace(memory_enabled=True, memory_mode="autopilot"),
    )
    entries = [
        {"text": "Reply briefly", "kind": "always", "scope": "global"},
        {"text": "Use the shared style", "kind": "always", "scope": "project"},
        {"text": "not a memory"},
    ]

    written = ResponsesHandler._persist_turn_memory(
        memory_write_fakes.session, uuid4(), entries, object(), memory_write_fakes.project_id,
    )

    assert written == TurnMemoryWrite(project_id=UUID(memory_write_fakes.project_id), personal=1, project=1)


@pytest.mark.parametrize("enabled", [True, False])
async def test_a_saved_turn_memory_starts_compaction_only_when_switched_on(monkeypatch, enabled):
    from cowork.services.memory import TurnMemoryWrite

    monkeypatch.setenv("COWORK_TURN_MEMORY_COMPACTION_ENABLED", "true" if enabled else "false")
    project_id = uuid4()

    async def unit(fn, *, scope):
        return TurnMemoryWrite(project_id, 2, 1)

    monkeypatch.setattr(responses_mod, "run_efs_unit", unit)
    started = []
    monkeypatch.setattr(responses_mod, "start_compaction", lambda **kwargs: started.append(kwargs))
    principal = object()

    await responses_mod.save_turn_memory(
        conv_id=uuid4(), entries=[{"text": "remember"}], principal=principal,
        scope=_FakeScope(), request_id="turn-1", dispatch_project_id=None,
    )

    if not enabled:
        assert started == []
        return
    assert len(started) == 1
    assert started[0]["principal"] is principal
    assert started[0]["project_id"] == project_id
    assert (started[0]["personal_entries"], started[0]["project_entries"]) == (2, 1)
    assert started[0]["turn_correlation_id"] == "turn-1"


@pytest.mark.parametrize("outcome", ["nothing-written", "raised"])
async def test_a_failed_memory_save_starts_no_compaction(monkeypatch, outcome):
    monkeypatch.setenv("COWORK_TURN_MEMORY_COMPACTION_ENABLED", "true")

    async def unit(fn, *, scope):
        if outcome == "raised":
            raise RuntimeError("store down")
        return None

    monkeypatch.setattr(responses_mod, "run_efs_unit", unit)
    started = []
    monkeypatch.setattr(responses_mod, "start_compaction", lambda **kwargs: started.append(kwargs))

    await responses_mod.save_turn_memory(
        conv_id=uuid4(), entries=[{"text": "remember"}], principal=None,
        scope=_FakeScope(), request_id="turn-1", dispatch_project_id=None,
    )

    assert started == []


def _units_on_the_test_database(monkeypatch, *, scope=None):
    """The real units, each in a worker thread on the test database, for a
    test that needs a unit to block or a cancel to wait for one. They run in
    ``scope``, local mode unless a test passes an organization's."""
    from cowork.db import units
    from cowork.db.scoped import LOCAL_SCOPE

    turn_scope = scope if scope is not None else LOCAL_SCOPE
    monkeypatch.setattr(responses_mod, "run_db", units.run_db)
    monkeypatch.setattr(responses_mod, "run_efs_unit", units.run_efs_unit)
    monkeypatch.setattr(responses_mod, "scope_from_principal", lambda p: turn_scope)


@pytest.mark.asyncio
async def test_a_cancel_during_staging_waits_for_it_and_keeps_the_question(monkeypatch):
    """Staging runs as a unit in a worker thread. A Stop that lands while it
    runs waits for it: the producer never unwinds while the unit still holds
    its session. The question is saved before staging, which copies the
    project's files and can take seconds, so the Stop keeps it, answered as
    it stands."""
    import asyncio
    from threading import Event

    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    _units_on_the_test_database(monkeypatch)
    started = Event()
    release = Event()

    def blocking_stage(session, conv_id):
        started.set()
        release.wait(timeout=5)

    monkeypatch.setattr(
        ResponsesHandler, "_stage_remote_workspace_files", staticmethod(blocking_stage),
    )
    buffer = _RecBuffer()
    task = asyncio.create_task(handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
    ))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0.2)
        assert not task.done(), "the cancel did not wait for the staging unit"
    finally:
        release.set()
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=5)

    assert buffer.frames == ["CLOSE:cancelled"]
    assert saved["user"] == "hi"
    assert saved["finalized_id"] == saved["user_id"]


@pytest.mark.asyncio
async def test_a_cancel_during_a_memory_save_waits_for_it_then_saves_the_turn(monkeypatch):
    """The pod's memory is saved as a unit when its frame arrives. A Stop
    that lands while the unit runs waits for it, then the partial turn is
    saved and the stream ends cancelled."""
    import asyncio
    from threading import Event

    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    _units_on_the_test_database(monkeypatch)
    started = Event()
    release = Event()
    applied = []

    def blocking_persist(session, conv_id, entries, principal, dispatch_project_id):
        started.set()
        release.wait(timeout=5)
        applied.append((entries, principal))

    monkeypatch.setattr(
        ResponsesHandler, "_persist_turn_memory", staticmethod(blocking_persist),
    )

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_delta", {"text": "partial"}
        yield "turn_memory", {"entries": [{"text": "remember"}]}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    buffer = _RecBuffer()
    task = asyncio.create_task(handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
    ))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        await asyncio.sleep(0.2)
        assert not task.done(), "the cancel did not wait for the memory unit"
    finally:
        release.set()
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=5)

    assert applied == [([{"text": "remember"}], handler.principal)]
    assert buffer.frames[-1] == "CLOSE:cancelled"
    assert saved["assistant"] == "partial"
    assert saved["finalized_id"] == saved["user_id"]


def _no_workspace_or_memory_units(monkeypatch):
    """Staging, the project memory read, the workspace lookups and the skills
    block do nothing.
    The fake unit session cannot run them, and each would log an error."""
    monkeypatch.setattr(ResponsesHandler, "_stage_remote_workspace_files", staticmethod(lambda session, conv_id: None))
    monkeypatch.setattr(ResponsesHandler, "_remote_memory", staticmethod(lambda session, conv_id, project_path: {}))
    monkeypatch.setattr(ResponsesHandler, "_remote_workspace", staticmethod(lambda session, conv_id: None))
    monkeypatch.setattr(ResponsesHandler, "_remote_agent_files", staticmethod(lambda session, conv_id, *, workspace: None))
    monkeypatch.setattr(responses_mod, "remote_turn_skills", lambda session, conv_id, *, viewer=None: {})


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["completed", "content_repair"])
async def test_every_remote_unit_runs_in_the_turns_tenant_scope(monkeypatch, tmp_path, ending):
    """Every database unit of a remote turn runs in the scope the producer
    resolved from its principal, here an organization's: staging, the
    question, the seed read, the skills block, the memory, the compaction, the artifact record
    and the answer on a clean finish, and the image-content repair when the
    pod reports a content-validation error. A unit in another scope reads or
    writes another tenant's rows."""
    from cowork.db.scoped import TenantScope
    from cowork.handlers.turn_errors import CONTENT_RECOVERY_CODE
    from cowork.services import task_objects

    handler = _remote_handler(monkeypatch, {})
    org = TenantScope(org_mode=True, org_id="org-123", user_id="user-456")
    monkeypatch.setattr(responses_mod, "scope_from_principal", lambda p: org)
    inline = inline_run_db(_FakeUnitSession())
    units = []

    async def spy(fn, *, scope):
        units.append((getattr(getattr(fn, "func", fn), "__name__", repr(fn)), scope))
        return await inline(fn, scope=scope)

    monkeypatch.setattr(responses_mod, "run_db", spy)
    monkeypatch.setattr(responses_mod, "run_efs_unit", spy)
    artifacts_base = tmp_path / "proj" / ".anton" / "artifacts"
    artifacts_base.mkdir(parents=True)
    _no_workspace_or_memory_units(monkeypatch)
    monkeypatch.setattr(
        ResponsesHandler, "_remote_artifacts_context",
        staticmethod(lambda session, conv_id: _RemoteArtifactsDir(
            base=artifacts_base, project_id=str(uuid4()), project_name="proj", creator="user-456",
        )),
    )
    monkeypatch.setattr(
        ResponsesHandler, "_persist_turn_memory", staticmethod(lambda session, conv_id, entries, principal, dispatch_project_id: None),
    )
    monkeypatch.setattr(
        ResponsesHandler, "_persist_remote_compaction", staticmethod(lambda session, *, conv_id, data, seed_info: None),
    )
    monkeypatch.setattr(task_objects, "record_new_artifacts", lambda session, **kwargs: None)

    async def no_publish(*args, **kwargs):
        return []

    monkeypatch.setattr(task_objects, "publish_and_card_turn_artifacts", no_publish)
    monkeypatch.setattr(
        responses_mod.ConversationService, "repair_image_content", lambda self, conv_id: [], raising=False,
    )
    conv_id = uuid4()

    async def fake_replies(**kwargs):
        if ending == "content_repair":
            yield "turn_delta", {"text": "partial"}
            yield "turn_failed", {
                "error": "Invalid value: 'image'.", "code": CONTENT_RECOVERY_CODE, "message": "repaired",
            }
            return
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        _artifact(artifacts_base, "report", conversation_id=conv_id)
        yield "turn_memory", {"entries": [{"text": "remember"}]}
        yield "turn_compaction", {"summary": "SUMMARY", "covered_through": 1}
        yield "turn_delta", {"text": "done"}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    buffer = _RecBuffer()
    await handler._produce_remote(
        conv_id=conv_id, input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
    )

    # Staging, the question, the seed read and the skills block open every
    # turn, and the answer's save ends it.
    expected = 8 if ending == "completed" else 6
    assert [scope for _, scope in units] == [org] * expected, units
    assert buffer.frames[-1] == ("CLOSE:completed" if ending == "completed" else "CLOSE:error")


@pytest.mark.asyncio
@pytest.mark.usefixtures("cleanup_tmp_projects")
async def test_a_stop_while_the_artifact_record_waits_for_a_slot_still_writes_its_rows(
    monkeypatch, tmp_path,
):
    """The pod finished cleanly and created an artifact, and a Stop lands
    while the unit that records it waits for a slot. The turn records its
    artifacts once, so the Stop waits for that unit: the artifact still gets
    its task_objects row and its owner row. Without the owner row, every
    later turn's autopublish counts it as owner_unknown."""
    import asyncio

    from cowork.db import units
    from cowork.db.scoped import TenantScope
    from cowork.models.task_object import TaskObject
    from cowork.services import artifact_ownership as ownership
    from test_artifact_ownership import make_conversation, make_project, project_root, write_artifact

    org_id, creator = str(uuid4()), str(uuid4())
    scope = TenantScope(org_mode=True, org_id=org_id, user_id=creator)
    project = make_project(tmp_path, org_id)
    conversation_id = make_conversation(project, creator)
    source = project_root(project)
    slug = "sales-report"
    handler = _remote_handler(monkeypatch, {})
    _units_on_the_test_database(monkeypatch, scope=scope)
    monkeypatch.setattr(
        ResponsesHandler, "_remote_artifacts_context",
        staticmethod(lambda session, conv_id: _RemoteArtifactsDir(
            base=source.base, project_id=str(project.id), project_name=project.name, creator=creator,
        )),
    )
    # The test database is SQLite, so units share one slot.
    slots = units._slots(units._engine())
    holder = object()

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        write_artifact(source.base, slug, conversation=conversation_id)
        yield "turn_delta", {"text": "done"}
        await slots.acquire_on_behalf_of(holder)
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    buffer = _RecBuffer()
    task = asyncio.create_task(handler._produce_remote(
        conv_id=conversation_id, input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
    ))
    try:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 5
        while slots.statistics().tasks_waiting == 0:
            assert loop.time() < deadline, "the artifact record never waited for a slot"
            await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.sleep(0.2)
    finally:
        if holder in slots.statistics().borrowers:
            slots.release_on_behalf_of(holder)
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=5)

    assert buffer.frames[-1] == "CLOSE:cancelled"
    with units.unit_session(scope=scope) as session:
        indexed = session.exec(
            session.select(TaskObject).where(
                TaskObject.conversation_id == conversation_id, TaskObject.ref == slug,
            )
        ).all()
        owner = ownership.resolve_artifact_owner(session, source, slug)
    assert (len(indexed), owner) == (1, ownership.OwnerResolution(creator, "recorded"))


@pytest.mark.asyncio
@pytest.mark.usefixtures("cleanup_tmp_projects")
async def test_a_stop_while_the_artifact_record_times_out_still_logs_the_unrecorded_slugs(
    monkeypatch, tmp_path, caplog, owned_logger,
):
    """The pod finished cleanly and created an artifact, and a Stop lands
    while the unit that records it waits for a slot that stays taken past
    POOL_TIMEOUT. In org mode no later turn records the folder, so the Stop
    still waits for the error that names it, rather than leaving only the
    units module's generic warning."""
    import asyncio

    from cowork.db import units
    from cowork.db.scoped import TenantScope
    from test_artifact_ownership import make_conversation, make_project, project_root, write_artifact

    org_id, creator = str(uuid4()), str(uuid4())
    scope = TenantScope(org_mode=True, org_id=org_id, user_id=creator)
    project = make_project(tmp_path, org_id)
    conversation_id = make_conversation(project, creator)
    source = project_root(project)
    slug = "sales-report"
    handler = _remote_handler(monkeypatch, {})
    _units_on_the_test_database(monkeypatch, scope=scope)
    _no_workspace_or_memory_units(monkeypatch)
    monkeypatch.setattr(units.db_session.settings.database, "pool_timeout", 1)
    logged = owned_logger(responses_mod.logger.name)
    monkeypatch.setattr(
        ResponsesHandler, "_remote_artifacts_context",
        staticmethod(lambda session, conv_id: _RemoteArtifactsDir(
            base=source.base, project_id=str(project.id), project_name=project.name, creator=creator,
        )),
    )
    # The test database is SQLite, so units share one slot.
    slots = units._slots(units._engine())
    holder = object()

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        write_artifact(source.base, slug, conversation=conversation_id)
        yield "turn_delta", {"text": "done"}
        await slots.acquire_on_behalf_of(holder)
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    buffer = _RecBuffer()
    with caplog.at_level(logging.WARNING):
        task = asyncio.create_task(handler._produce_remote(
            conv_id=conversation_id, input_text="hi", original_content="hi",
            model="anton", harness_id="anton", buffer=buffer,
        ))
        try:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 5
            while slots.statistics().tasks_waiting == 0:
                assert loop.time() < deadline, "the artifact record never waited for a slot"
                await asyncio.sleep(0.01)
            task.cancel()
            # Past POOL_TIMEOUT, so the record unit is refused before the
            # slot frees for the Stop's own units.
            await asyncio.sleep(1.3)
        finally:
            if holder in slots.statistics().borrowers:
                slots.release_on_behalf_of(holder)
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=5)

    assert buffer.frames[-1] == "CLOSE:cancelled"
    errors = [
        r for r in caplog.records
        if r.name == responses_mod.logger.name and r.levelno == logging.ERROR
    ]
    assert len(errors) == 1, [r.getMessage() for r in caplog.records]
    # The database filter replaces the message; the slug and ids travel as
    # record attributes, which the console line renders.
    record = errors[0]
    assert record.getMessage().startswith(
        "Database operation failed: error_type=DatabaseBusy sqlstate=unknown site=responses.record:"
    )
    assert (record.project_id, record.conversation_id, record.artifact_slugs) == (
        str(project.id), str(conversation_id), (slug,),
    )
    assert record.exc_info is None
    assert "POOL_TIMEOUT" not in repr(record.__dict__)
    [line] = [line for line in logged.output().splitlines() if "Database operation failed" in line]
    assert_log_fields(line, project_id=str(project.id), conversation_id=str(conversation_id), artifact_slugs=[slug])
    assert "POOL_TIMEOUT" not in logged.output()
    assert not [
        r for r in caplog.records
        if r.name == units.logger.name and "caller was cancelled" in r.getMessage()
    ]


@pytest.mark.asyncio
@pytest.mark.usefixtures("cleanup_tmp_projects")
async def test_a_record_that_waits_for_the_database_at_shutdowns_last_wait_names_its_new_artifacts(
    monkeypatch, tmp_path, caplog,
):
    """The pod finished cleanly and created an artifact, and the unit that
    records it waits for a slot past the teardown's last wait. The ERROR
    names the turn and the slug its diff found."""
    from cowork.db import units
    from cowork.db.scoped import TenantScope
    from test_artifact_ownership import make_conversation, make_project, project_root, write_artifact

    org_id, creator = str(uuid4()), str(uuid4())
    scope = TenantScope(org_mode=True, org_id=org_id, user_id=creator)
    project = make_project(tmp_path, org_id)
    conversation_id = make_conversation(project, creator)
    source = project_root(project)
    slug = "sales-report"
    handler = _remote_handler(monkeypatch, {})
    _units_on_the_test_database(monkeypatch, scope=scope)
    monkeypatch.setattr(
        ResponsesHandler, "_remote_artifacts_context",
        staticmethod(lambda session, conv_id: _RemoteArtifactsDir(
            base=source.base, project_id=str(project.id), project_name=project.name, creator=creator,
        )),
    )
    # The test database is SQLite, so units share one slot.
    slots = units._slots(units._engine())
    holder = object()

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        write_artifact(source.base, slug, conversation=conversation_id)
        yield "turn_delta", {"text": "done"}
        await slots.acquire_on_behalf_of(holder)
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    buffer = _RecBuffer()
    task = asyncio.create_task(handler._produce_remote(
        conv_id=conversation_id, input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
    ))
    with caplog.at_level(logging.ERROR, logger=units.logger.name):
        try:
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 5
            while slots.statistics().tasks_waiting == 0:
                assert loop.time() < deadline, "the artifact record never waited for a slot"
                await asyncio.sleep(0.01)
            await units.drain_turn_end_records(timeout=0.1)
        finally:
            if holder in slots.statistics().borrowers:
                slots.release_on_behalf_of(holder)
    await asyncio.wait_for(task, timeout=5)

    [lost] = [
        r for r in caplog.records
        if r.name == units.logger.name and getattr(r, "event", None) == "shutdown_turn_record_lost"
    ]
    assert lost.levelno == logging.ERROR
    assert (lost.conversation_id, lost.project_id, lost.touched) == (
        str(conversation_id), str(project.id), [slug],
    )
    assert buffer.frames[-1] == "CLOSE:completed"


async def _hold_a_share(*, scope, share: int, stall) -> list[asyncio.Task]:
    """``share`` file store calls in ``scope``, each running and stuck until
    ``stall`` is set, the way calls stuck on a stalled mount hold a share."""
    import threading

    from cowork.db import units

    running = threading.Semaphore(0)

    def stuck():
        running.release()
        stall.wait(timeout=30)

    held = [asyncio.create_task(units.run_efs(stuck, scope=scope)) for _ in range(share)]
    for _ in held:
        assert await asyncio.to_thread(running.acquire, True, 5)
    return held


async def _until_the_turn_end_waits_for_the_share(*, scope) -> None:
    from cowork.db import units

    loop = asyncio.get_running_loop()
    deadline = loop.time() + 5
    while units._efs_share(scope).statistics().tasks_waiting == 0:
        assert loop.time() < deadline, "the turn's end never waited for the share"
        await asyncio.sleep(0.01)


@pytest.mark.asyncio
@pytest.mark.usefixtures("cleanup_tmp_projects")
@pytest.mark.parametrize(
    ("completed", "named"),
    [({"artifacts_touched": ["summary", "chart"]}, ["chart", "summary"]), ({}, [])],
    ids=["pod-list", "no-pod-list"],
)
async def test_a_record_whose_diff_a_stall_holds_at_shutdowns_last_wait_names_the_pods_list(
    monkeypatch, tmp_path, caplog, owned_logger, completed, named,
):
    """The member's file store share is held by calls stuck on a stalled
    mount, so the turn end's diff waits for a slot past the teardown's last
    wait. The diff never answered, so the ERROR names the artifacts the
    pod's list named, none for a pod that sends no list, on the record and
    in the line the console prints."""
    import threading

    import cowork.db.session as db_session
    from cowork.db import units
    from cowork.db.scoped import TenantScope
    from cowork.services import task_objects
    from test_artifact_ownership import make_conversation, make_project, project_root, write_artifact

    org_id, creator = str(uuid4()), str(uuid4())
    scope = TenantScope(org_mode=True, org_id=org_id, user_id=creator)
    project = make_project(tmp_path, org_id)
    conversation_id = make_conversation(project, creator)
    source = project_root(project)
    handler = _remote_handler(monkeypatch, {})
    _units_on_the_test_database(monkeypatch, scope=scope)
    monkeypatch.setattr(
        ResponsesHandler, "_remote_artifacts_context",
        staticmethod(lambda session, conv_id: _RemoteArtifactsDir(
            base=source.base, project_id=str(project.id), project_name=project.name, creator=creator,
        )),
    )

    async def no_publish(*args, **kwargs):
        return []

    monkeypatch.setattr(task_objects, "publish_and_card_turn_artifacts", no_publish)
    logged = owned_logger(units.logger.name)
    stall = threading.Event()
    held: list[asyncio.Task] = []

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        for slug in ("summary", "chart"):
            write_artifact(source.base, slug, conversation=conversation_id)
        held.extend(await _hold_a_share(scope=scope, share=db_session.settings.storage.efs_share, stall=stall))
        yield "turn_completed", completed

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    task = asyncio.create_task(handler._produce_remote(
        conv_id=conversation_id, input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_RecBuffer(),
    ))
    try:
        await _until_the_turn_end_waits_for_the_share(scope=scope)
        await units.drain_turn_end_records(timeout=0.1)
    finally:
        stall.set()
    await asyncio.wait_for(task, timeout=10)
    await asyncio.gather(*held)

    [lost] = [
        r for r in caplog.records
        if r.name == units.logger.name and getattr(r, "event", None) == "shutdown_turn_record_lost"
    ]
    assert lost.levelno == logging.ERROR
    assert (lost.conversation_id, lost.project_id, lost.touched) == (str(conversation_id), str(project.id), named)
    assert_log_fields(
        logged.output(), event="shutdown_turn_record_lost", conversation_id=str(conversation_id),
        project_id=str(project.id), touched=named,
    )


@pytest.mark.usefixtures("cleanup_tmp_projects")
def test_a_shutdown_waits_at_its_end_for_a_turn_record_a_stall_held_and_keeps_its_rows(monkeypatch, tmp_path):
    """The member's file store share is held by calls stuck on a stalled
    mount, so a web turn's end waits for a slot. The pod shuts down: the turn
    is cancelled, and the stall clears 0.5 s into the teardown's last wait.
    The event loop then closes, as uvicorn's asyncio.run closes it, and the
    turn's task_objects and owner rows exist."""
    import threading

    import cowork.db.session as db_session
    from cowork.db import units
    from cowork.db.scoped import TenantScope
    from cowork.models.task_object import TaskObject
    from cowork.services import artifact_ownership as ownership
    from cowork.services import task_objects
    from test_artifact_ownership import make_conversation, make_project, project_root, write_artifact

    org_id, creator = str(uuid4()), str(uuid4())
    scope = TenantScope(org_mode=True, org_id=org_id, user_id=creator)
    project = make_project(tmp_path, org_id)
    conversation_id = make_conversation(project, creator)
    source = project_root(project)
    slug = "sales-report"
    handler = _remote_handler(monkeypatch, {})
    _units_on_the_test_database(monkeypatch, scope=scope)
    monkeypatch.setattr(
        ResponsesHandler, "_remote_artifacts_context",
        staticmethod(lambda session, conv_id: _RemoteArtifactsDir(
            base=source.base, project_id=str(project.id), project_name=project.name, creator=creator,
        )),
    )

    async def no_publish(*args, **kwargs):
        return []

    monkeypatch.setattr(task_objects, "publish_and_card_turn_artifacts", no_publish)
    stall = threading.Event()
    held: list[asyncio.Task] = []

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        write_artifact(source.base, slug, conversation=conversation_id)
        held.extend(await _hold_a_share(scope=scope, share=db_session.settings.storage.efs_share, stall=stall))
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    async def shut_down_during_a_stall():
        turn = asyncio.create_task(handler._produce_remote(
            conv_id=conversation_id, input_text="hi", original_content="hi",
            model="anton", harness_id="anton", buffer=_RecBuffer(),
        ))
        try:
            await _until_the_turn_end_waits_for_the_share(scope=scope)
            turn.cancel()
            _, unfinished = await asyncio.wait([turn], timeout=0.1)
            assert unfinished, "the turn ended before its record had a slot"
            asyncio.get_running_loop().call_later(0.5, stall.set)
            await units.drain_turn_end_records(timeout=units.TURN_END_RECORD_DRAIN_SECONDS)
        finally:
            stall.set()

    asyncio.run(shut_down_during_a_stall())

    with units.unit_session(scope=scope) as session:
        indexed = session.exec(
            session.select(TaskObject).where(TaskObject.conversation_id == conversation_id, TaskObject.ref == slug)
        ).all()
        owner = ownership.resolve_artifact_owner(session, source, slug)
    assert (len(indexed), owner) == (1, ownership.OwnerResolution(creator, "recorded"))


def _encoded_size(text: str) -> int:
    """How many bytes the console writes for ``text``: UTF-8, with a lone
    surrogate, such as a folder name's byte that is not UTF-8, escaped."""
    return len(text.encode("utf-8", "backslashreplace"))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fill", ["x", "漢", "😀", "\x01", "\udcff"], ids=["ascii", "cjk", "emoji", "control", "not_utf8"],
)
async def test_the_line_for_a_cut_record_stays_bounded_whatever_the_pod_named(caplog, owned_logger, fill):
    """A record holds 1,000 names of 255 characters, the most a pod's list
    may carry (TurnCompleted), and one 5 MB name besides. Past its 4-digit
    prefix each name repeats one character: ASCII, a 3-byte CJK one, a
    4-byte emoji, a control character JSON escapes to 6 bytes, or a byte
    that is not UTF-8, as a folder name the diff found may hold, which the
    console writes escaped. The shutdown cuts the record at its last wait.
    The record and the line the console prints keep the conversation and
    the project, `count`, how many names the record held, and the first
    names in sorted order, none longer than 255 characters: at most
    TURN_END_RECORD_NAMES_LOGGED, and only as many as fit in
    TURN_END_RECORD_TOUCHED_BYTES as the line encodes them. The line stays
    under the 16 KiB a container runtime splits a line at."""
    from cowork.db import units
    from cowork.turnqueue.models import MAX_ARTIFACT_NAME_CHARS, MAX_ARTIFACTS_TOUCHED

    logged = owned_logger(units.logger.name)
    names = [f"{n:04d}".ljust(MAX_ARTIFACT_NAME_CHARS, fill) for n in range(MAX_ARTIFACTS_TOUCHED)]
    huge = "0" * 5_000_000
    conv_id, project_id = uuid4(), str(uuid4())
    release = asyncio.Event()

    async def stuck() -> None:
        await release.wait()

    turn = asyncio.create_task(units.run_turn_end_record(
        work=stuck(),
        record=units.TurnEndRecord(
            conversation_id=conv_id, project_id=project_id, touched=tuple(sorted([*names, huge])),
        ),
    ))
    try:
        await asyncio.sleep(0)
        await units.drain_turn_end_records(timeout=0.1)
    finally:
        release.set()
        await turn

    [lost] = [
        record for record in caplog.records
        if record.name == units.logger.name and getattr(record, "event", None) == "shutdown_turn_record_lost"
    ]
    [line] = [line for line in logged.output().splitlines() if "shutdown_turn_record_lost" in line]
    assert _encoded_size(line) < 16 * 1024
    assert lost.levelno == logging.ERROR
    assert (lost.conversation_id, lost.project_id, lost.count) == (str(conv_id), project_id, len(names) + 1)

    def logged_size(kept: list[str]) -> int:
        return sum(_encoded_size(json.dumps(name, ensure_ascii=False)) + 1 for name in kept)

    ordered = sorted(names)
    kept = lost.touched
    assert 0 < len(kept) <= units.TURN_END_RECORD_NAMES_LOGGED
    assert kept == ordered[:len(kept)]
    assert logged_size(kept) <= units.TURN_END_RECORD_TOUCHED_BYTES
    assert (
        len(kept) == units.TURN_END_RECORD_NAMES_LOGGED
        or logged_size(ordered[:len(kept) + 1]) > units.TURN_END_RECORD_TOUCHED_BYTES
    )
    assert_log_fields(
        line, event="shutdown_turn_record_lost", conversation_id=str(conv_id), project_id=project_id,
        touched=kept, count=len(names) + 1,
    )


@pytest.mark.asyncio
async def test_the_remote_turns_settings_reads_resolve_its_org_from_the_turn_snapshot(monkeypatch):
    """handle() binds the turn's settings snapshot around the producer's
    creation. The remote producer binds its org at its top, so a settings
    read anywhere in the turn, scoped or not, is answered from that snapshot
    rather than loading the desktop scope's rows."""
    from cowork.common.settings import user_settings
    from cowork.db.scoped import TenantScope

    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    org = TenantScope(org_mode=True, org_id="org-123", user_id="user-456")
    monkeypatch.setattr(responses_mod, "scope_from_principal", lambda p: org)

    def no_second_load(scope):
        pytest.fail(f"the turn loaded settings again for {scope}")

    monkeypatch.setattr(user_settings, "_load_from_db", no_second_load)
    read = []

    async def fake_replies(**kwargs):
        read.append(user_settings.get_user_settings().harness)
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    snapshot = user_settings.UserSettings(harness="anton")
    with user_settings.use_turn_settings(org, snapshot):
        await handler._produce_remote(
            conv_id=uuid4(), input_text="hi", original_content="hi",
            model="anton", harness_id="anton", buffer=_RecBuffer(),
        )

    assert read == ["anton"]


@pytest.mark.asyncio
async def test_produce_remote_persists_pending_user_then_finalizes_and_saves_assistant(monkeypatch):
    # ENG-1231: the producer persists the user message (pending) as its first
    # action — inside the coroutine, so a registry-deduped duplicate start whose
    # coroutine is discarded never writes a row — then on terminal finalizes the
    # flag (rejoining LLM history) and persists the assistant turn.
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_delta", {"text": "he"}
        yield "turn_delta", {"text": "llo"}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    assert saved["user"] == "hi"
    assert saved["user_pending"] is True   # persisted in-flight at producer start
    assert saved["finalized"] is True      # flag cleared on terminal
    # Finalize is scoped to THIS turn's row, so a completing turn can't absorb a
    # pending row stranded by an earlier crashed turn into history.
    assert saved["finalized_id"] == saved["user_id"]
    assert saved["assistant"] == "hello"
    assert saved["harness"] == "anton"
    # Events are the formatter's sink payloads (richer dicts), ending with the
    # completed response carrying the collected text.
    completed = saved["events"][-1]
    assert completed["type"] == "response.completed"
    assert completed["response"]["output"][0]["content"][0]["text"] == "hello"


@pytest.mark.asyncio
async def test_a_relayed_liveness_reply_after_a_quiet_stretch_reaches_the_buffer(monkeypatch):
    """The controller relays `worker_alive` on a timer while the pod is busy.
    After a quiet stretch it becomes one model_wait frame, which resets the
    UI's and the registry's idle bounds; right after other output it shows
    nothing. Neither is saved with the turn."""
    import asyncio

    from cowork.streaming import liveness

    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    monkeypatch.setattr(liveness, "MODEL_WAIT_TICK_SECONDS", 0.05)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_delta", {"text": "he"}
        yield "progress", {"phase": "worker_alive"}
        await asyncio.sleep(0.1)
        yield "progress", {"phase": "worker_alive"}
        yield "progress", {"phase": "worker_alive"}
        yield "turn_delta", {"text": "llo"}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    class _RecordingBuffer(_FakeBuffer):
        def __init__(self):
            self.frames = []

        async def append(self, type_, data):
            self.frames.append(data.get("sse", ""))
            return len(self.frames)

    buffer = _RecordingBuffer()
    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
    )

    waits = [f for f in buffer.frames if '"phase": "model_wait"' in f or '"phase":"model_wait"' in f]
    assert len(waits) == 1
    assert '"message": "Still working"' in waits[0] or '"message":"Still working"' in waits[0]
    assert saved["assistant"] == "hello"
    assert not any(e.get("phase") == "model_wait" for e in saved["events"])


@pytest.mark.asyncio
async def test_a_relayed_liveness_reply_right_after_output_shows_nothing(monkeypatch):
    """Quiet means quiet since the pod's last output, not since the turn
    started: a relay that lands just after text that followed a long pause
    must not flash "Still working" over the answer."""
    import asyncio

    from cowork.streaming import liveness

    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    monkeypatch.setattr(liveness, "MODEL_WAIT_TICK_SECONDS", 0.05)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        await asyncio.sleep(0.1)
        yield "turn_delta", {"text": "hello"}
        yield "progress", {"phase": "worker_alive"}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    class _RecordingBuffer(_FakeBuffer):
        def __init__(self):
            self.frames = []

        async def append(self, type_, data):
            self.frames.append(data.get("sse", ""))
            return len(self.frames)

    buffer = _RecordingBuffer()
    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
    )

    assert not [f for f in buffer.frames if "model_wait" in f]
    assert saved["assistant"] == "hello"


@pytest.mark.asyncio
async def test_no_still_working_line_over_an_open_question(monkeypatch):
    """The pod heartbeats while a question waits on the user. A relay then must
    not put "Still working" over the question card; once it's answered, a
    quiet stretch shows the line again."""
    import asyncio

    from cowork.streaming import liveness

    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    monkeypatch.setattr(liveness, "MODEL_WAIT_TICK_SECONDS", 0.05)
    asked = {"step": "ask_user", "id": "q1", "prompt": "Which one?", "timeout_s": 300,
             "options": [{"value": "a", "label": "A"}, {"value": "b", "label": "B"}]}

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_step", asked
        await asyncio.sleep(0.1)
        yield "progress", {"phase": "worker_alive"}
        await asyncio.sleep(0.1)
        yield "progress", {"phase": "worker_alive"}
        yield "turn_step", {"step": "ask_user_answered", "id": "q1", "status": "answered", "values": ["a"]}
        await asyncio.sleep(0.1)
        yield "progress", {"phase": "worker_alive"}
        yield "turn_delta", {"text": "done"}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    class _RecordingBuffer(_FakeBuffer):
        def __init__(self):
            self.frames = []

        async def append(self, type_, data):
            self.frames.append(data.get("sse", ""))
            return len(self.frames)

    buffer = _RecordingBuffer()
    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
    )

    kinds = [
        "question" if "response.ask_user\"" in f or '"type": "response.ask_user"' in f
        else "answered" if "ask_user_answered" in f
        else "wait" if "model_wait" in f
        else None
        for f in buffer.frames
    ]
    kinds = [k for k in kinds if k]
    assert kinds == ["question", "answered", "wait"]


@pytest.mark.asyncio
@pytest.mark.parametrize("next_output", [
    ("turn_step", {"step": "tool_start", "id": "t1", "name": "scratchpad"}),
    ("turn_delta", {"text": "Working on it."}),
    # A question asked after its cell's tool_start (the step or time limit, a
    # write approval): the cell it gated runs on with no new start or text.
    ("turn_step", {"step": "progress", "id": "t0", "message": "Reading the file"}),
    ("turn_step", {"step": "tool_end", "id": "t0", "name": "scratchpad"}),
])
async def test_a_lost_answered_reply_does_not_hide_still_working_for_the_rest_of_the_turn(
    monkeypatch, next_output,
):
    """The producer applies a turn whose reply numbers skip one. If the skipped
    reply is the question's ask_user_answered, the pod's next text or cell
    still shows the question is over, and a later quiet stretch shows
    "Still working"."""
    import asyncio

    from cowork.streaming import liveness

    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    monkeypatch.setattr(liveness, "MODEL_WAIT_TICK_SECONDS", 0.05)
    asked = {"step": "ask_user", "id": "q1", "prompt": "Which one?", "timeout_s": 300,
             "options": [{"value": "a", "label": "A"}, {"value": "b", "label": "B"}]}

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_step", asked
        # ask_user_answered never arrives.
        yield next_output
        await asyncio.sleep(0.1)
        yield "progress", {"phase": "worker_alive"}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    class _RecordingBuffer(_FakeBuffer):
        def __init__(self):
            self.frames = []

        async def append(self, type_, data):
            self.frames.append(data.get("sse", ""))
            return len(self.frames)

    buffer = _RecordingBuffer()
    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
    )

    assert any("model_wait" in f for f in buffer.frames)


@pytest.mark.asyncio
async def test_a_question_with_a_malformed_id_does_not_fail_the_turn(monkeypatch):
    """The pod is semi-trusted: an ask_user whose id is not a string must not
    end the turn on an unhashable id."""
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_step", {"step": "ask_user", "id": {"not": "a string"}, "prompt": "Which one?"}
        yield "turn_step", {"step": "ask_user_answered", "id": ["nor", "this"]}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    class _RecordingBuffer(_FakeBuffer):
        def __init__(self):
            self.frames = []

        async def append(self, type_, data):
            self.frames.append(data.get("sse", ""))
            return len(self.frames)

    buffer = _RecordingBuffer()
    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
    )

    assert any("response.completed" in f for f in buffer.frames)


@pytest.mark.asyncio
async def test_produce_remote_persists_on_failure(monkeypatch):
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_delta", {"text": "partial"}
        # The real producer attaches the classified (code, message) it yields.
        yield "turn_failed", {"error": "RuntimeError: boom",
                              "code": "anton_error", "message": "An unexpected error occurred."}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
        turn_llm={"correlation_id": "corr-remote-failure"},
    )

    assert saved["user"] == "hi"
    assert saved["user_pending"] is True
    assert saved["finalized"] is True
    assert saved["finalized_id"] == saved["user_id"]
    assert saved["assistant"] == "partial"
    # Persisted events mirror the streamed response.failed frame, now with the
    # turn's own correlation id — so a report of "An unexpected error
    # occurred" can be pinned to this turn's server logs.
    assert saved["events"][-1] == {"type": "response.failed", "code": "anton_error",
                                   "error": "An unexpected error occurred.",
                                   "request_id": "corr-remote-failure"}


_RESET_AT = "2026-09-26T00:00:00+00:00"


async def _remote_failure_frames(monkeypatch, failed_data):
    """Run one remote turn that ends in ``failed_data``.

    Returns the streamed response.failed payload and the persisted events.
    """
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_failed", failed_data

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    buffer = _RecBuffer()
    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
        turn_llm={"correlation_id": "corr-reset-at"},
    )
    failed = [f for f in buffer.frames if "response.failed" in f]
    assert len(failed) == 1
    return json.loads(failed[0].split("data: ", 1)[1].strip()), saved["events"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "code", "message"),
    [
        (
            "FreeServingPausedError: paused",
            "free_serving_paused",
            FREE_SERVING_PAUSED_USER_MESSAGE,
        ),
        (
            "AllowanceExhaustedError: exhausted",
            "included_allowance_exhausted",
            ALLOWANCE_EXHAUSTED_USER_MESSAGE,
        ),
    ],
)
async def test_produce_remote_failure_carries_the_workers_reset_at(
    monkeypatch, error, code, message
):
    # The hosted card says when the free way forward comes back, as the desktop
    # one does. The streamed frame and the persisted event must agree, or the
    # card loses the time on reload.
    frame, events = await _remote_failure_frames(monkeypatch, {
        "error": error, "code": code, "message": message, "reset_at": _RESET_AT,
    })
    expected = {
        "type": "response.failed", "code": code, "error": message,
        "reset_at": _RESET_AT, "request_id": "corr-reset-at",
    }
    assert frame == expected
    assert events[-1] == expected


@pytest.mark.asyncio
async def test_produce_remote_failure_carries_the_budget_scope(monkeypatch):
    # The hosted budget card names whose budget is spent, on the frame and on reload.
    message = "This workspace's spending budget is used up. An administrator can raise it in Budgets."
    frame, events = await _remote_failure_frames(monkeypatch, {
        "error": "BudgetExceededError: spent", "code": "budget_exceeded", "message": message,
        "budget_scope": "workspace",
    })
    expected = {
        "type": "response.failed", "code": "budget_exceeded", "error": message,
        "budget_scope": "workspace", "request_id": "corr-reset-at",
    }
    assert frame == expected
    assert events[-1] == expected


@pytest.mark.asyncio
async def test_produce_remote_failure_carries_the_budget_period(monkeypatch):
    message = "Your team's monthly spending budget is used up. An administrator can raise it in Budgets."
    frame, events = await _remote_failure_frames(monkeypatch, {
        "error": "BudgetExceededError: spent", "code": "budget_exceeded", "message": message,
        "budget_scope": "team", "budget_period": "month",
    })
    expected = {
        "type": "response.failed", "code": "budget_exceeded", "error": message,
        "budget_scope": "team", "budget_period": "month", "request_id": "corr-reset-at",
    }
    assert frame == expected
    assert events[-1] == expected


@pytest.mark.asyncio
async def test_produce_remote_failure_carries_a_spent_plan_window(monkeypatch):
    # ENG-4186: the hosted card says when the window frees up and which one it is.
    message = "You've used your plan's allowance for now. Add credits to keep working now, or wait for it to reset."
    frame, events = await _remote_failure_frames(monkeypatch, {
        "error": "WindowAllowanceExhaustedError: spent", "code": "window_allowance_exhausted",
        "message": message, "reset_at": _RESET_AT, "window": "7d",
    })
    expected = {
        "type": "response.failed", "code": "window_allowance_exhausted", "error": message,
        "reset_at": _RESET_AT, "window": "7d", "request_id": "corr-reset-at",
    }
    assert frame == expected
    assert events[-1] == expected


@pytest.mark.asyncio
async def test_produce_remote_failure_carries_the_required_tier(monkeypatch):
    message = "Your plan doesn't include this model. Upgrade your plan or add credits to use it."
    frame, events = await _remote_failure_frames(monkeypatch, {
        "error": "ModelNotInTierError: not covered", "code": "model_not_in_tier",
        "message": message, "required_tier": "pro",
    })
    expected = {
        "type": "response.failed", "code": "model_not_in_tier", "error": message,
        "required_tier": "pro", "request_id": "corr-reset-at",
    }
    assert frame == expected
    assert events[-1] == expected


@pytest.mark.asyncio
async def test_produce_remote_failure_carries_balance_use_off(monkeypatch):
    # ENG-4707: the hosted card points at the Billing setting, on the frame and on reload.
    message = (
        "Your plan doesn't include this model. Upgrade, or turn on balance use in Billing "
        "(and add funds if your balance is empty) to use it at API rates."
    )
    frame, events = await _remote_failure_frames(monkeypatch, {
        "error": "ModelNotInTierError: not covered", "code": "model_not_in_tier",
        "message": message, "required_tier": "pro", "balance_use": "off",
    })
    expected = {
        "type": "response.failed", "code": "model_not_in_tier", "error": message,
        "required_tier": "pro", "balance_use": "off", "request_id": "corr-reset-at",
    }
    assert frame == expected
    assert events[-1] == expected


@pytest.mark.asyncio
async def test_produce_remote_failure_without_reset_at_keeps_its_shape(monkeypatch):
    # An older worker sends none, so the frame stays exactly as before.
    frame, events = await _remote_failure_frames(monkeypatch, {
        "error": "FreeServingPausedError: paused", "code": "free_serving_paused",
        "message": "Free models are paused.",
    })
    assert "reset_at" not in frame
    assert "reset_at" not in events[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize(("error", "code", "refreshed"), [
    ("ZdrRestrictedError: no 'sonnet' under ZDR", "zdr_restricted", True),
    ("ModelRestrictedError: restricted", "model_restricted", False),
])
async def test_a_remote_zdr_refusal_refreshes_the_saved_model_list(monkeypatch, error, code, refreshed):
    # The next turn must not pick the refused model from a stale saved list.
    scheduled = []
    monkeypatch.setattr(
        responses_mod.model_list_refresh, "schedule_refresh_after_zdr_refusal", scheduled.append,
    )
    frame, _ = await _remote_failure_frames(monkeypatch, {"error": error, "code": code, "message": "refused"})
    assert frame["code"] == code
    assert len(scheduled) == (1 if refreshed else 0)
    if refreshed:
        assert isinstance(scheduled[0], _FakeScope)


@pytest.mark.asyncio
async def test_produce_remote_mints_a_request_id_when_none_was_resolved_upstream(monkeypatch):
    # Most turns never go through the router gate that pre-mints a correlation
    # id (_router_binding) — turn_llm is usually None. The failure frame must
    # still carry SOME id rather than silently going without.
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_failed", {"error": "RuntimeError: boom",
                              "code": "anton_error", "message": "An unexpected error occurred."}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    request_id = saved["events"][-1]["request_id"]
    assert isinstance(request_id, str) and request_id


@pytest.mark.asyncio
async def test_produce_remote_request_id_matches_the_turns_own_correlation_id(monkeypatch):
    # The whole point of request_id is that it's a lookup key into THIS turn's
    # own server-side logs/Redis keys — which are all keyed off the exact
    # correlation_id stream_remote_replies was called with. A mismatch here
    # would make the "Reference: ..." the user sees point at nothing.
    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    captured = {}

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        captured.update(kwargs)
        yield "turn_failed", {"error": "RuntimeError: boom",
                              "code": "anton_error", "message": "An unexpected error occurred."}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    assert captured["correlation_id"]
    assert saved["events"][-1]["request_id"] == captured["correlation_id"]


class _RecBuffer:
    def __init__(self):
        self.frames = []
        self.is_closed = False

    async def append(self, kind, record):
        self.frames.append(record["sse"])

    async def close(self, reason):
        self.frames.append(f"CLOSE:{reason}")
        self.is_closed = True


def _fake_redis(monkeypatch, *, flag_set: bool):
    """Stand in for the cancel flag, recording whether it was consulted."""
    reads = []

    class FakeRedis:
        async def exists(self, key):
            reads.append(key)
            return 1 if flag_set else 0

    monkeypatch.setattr(responses_mod, "get_redis", lambda: FakeRedis())
    return reads


@pytest.mark.asyncio
@pytest.mark.parametrize("wire_error", ["cancelled", "RuntimeError: cancelled"])
async def test_produce_remote_treats_a_controller_cancel_as_a_real_cancel_not_a_failure(
    monkeypatch, wire_error,
):
    # scratchpad-controller publishes a cancel two ways when a /cancel reaches
    # the wrong replica and it discards the pod after the fact: the bare
    # literal from its own cancel branch, and the _fail_job-shaped one a
    # keepalive-driven cancel unwinds into — the only shape reachable while
    # the pod is still starting. Neither carries a type prefix this classifier
    # maps, so without this both fall to the fully generic anton_error and a
    # routine Stop persists as a red error row that survives reload — the
    # opposite of the live path, which silently swallows a cancel.
    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    _fake_redis(monkeypatch, flag_set=True)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_delta", {"text": "partial"}
        yield "turn_failed", {"error": wire_error}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    buffer = _RecBuffer()
    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
    )

    assert buffer.frames[-1] == "CLOSE:cancelled"
    assert not any("response.failed" in f for f in buffer.frames)
    assert saved["assistant"] == "partial"
    # The saved turn ends on the Stop, so a reload shows it as stopped (ENG-4345).
    assert saved["events"][-1]["type"] == "response.cancelled"
    assert isinstance(saved["events"][-1]["at_ms"], int)


@pytest.mark.asyncio
async def test_produce_remote_keeps_a_shutdown_abort_a_failure_not_a_cancel(monkeypatch):
    # _fail_job shapes a shutdown abort exactly like a keepalive-driven
    # cancel, so the string alone cannot tell a rolling deploy killing the
    # turn from a user pressing Stop. Reading it as a cancel would end the
    # turn with partial text, no error frame and no lookup id — a half-written
    # answer the user cannot tell from a finished one. The cancel flag is what
    # separates them, and no user asked for this one.
    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    _fake_redis(monkeypatch, flag_set=False)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_delta", {"text": "partial"}
        yield "turn_failed", {"error": "RuntimeError: cancelled"}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    buffer = _RecBuffer()
    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
        turn_llm={"correlation_id": "corr-shutdown-abort"},
    )

    assert buffer.frames[-1] == "CLOSE:error"
    failed = [f for f in buffer.frames if "response.failed" in f]
    assert failed and "corr-shutdown-abort" in failed[-1]


@pytest.mark.asyncio
async def test_produce_remote_does_not_consult_the_flag_for_the_unambiguous_literal(monkeypatch):
    # Only main.py's own cancel branch can emit the bare literal, so it is
    # proof on its own — and it must stay a cancel even when the flag has
    # already been cleared or has expired.
    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    reads = _fake_redis(monkeypatch, flag_set=False)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_failed", {"error": "cancelled"}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    buffer = _RecBuffer()
    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
    )

    assert buffer.frames[-1] == "CLOSE:cancelled"
    assert reads == []


@pytest.mark.asyncio
async def test_produce_remote_failure_frame_and_log_both_carry_the_request_id(monkeypatch, caplog):
    # The id is only useful if BOTH ends hold it: the SSE frame is what the
    # client turns into the "Reference" a user quotes, and a log line at or
    # above WARNING is what support can search for — the deployed environments
    # run at WARNING, so an INFO-only record resolves to nothing there.
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_failed", {"error": "RuntimeError: boom",
                              "code": "anton_error", "message": "An unexpected error occurred."}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    frames = []

    class RecBuffer:
        async def append(self, kind, record):
            frames.append(record["sse"])

        async def close(self, reason):
            frames.append(f"CLOSE:{reason}")

    with caplog.at_level(logging.WARNING, logger="cowork.handlers.responses"):
        await handler._produce_remote(
            conv_id=uuid4(), input_text="hi", original_content="hi",
            model="anton", harness_id="anton", buffer=RecBuffer(),
            turn_llm={"correlation_id": "corr-both-ends"},
        )

    failed = [f for f in frames if "response.failed" in f]
    assert failed and "corr-both-ends" in failed[-1]
    assert any(
        "corr-both-ends" in r.getMessage()
        for r in caplog.records
        if r.levelno >= logging.WARNING
    )


@pytest.mark.asyncio
async def test_a_remote_content_repair_logs_the_mapped_type_and_code_never_the_pods_text(monkeypatch, caplog):
    """The pod's error string quotes the provider. The repair line names the
    mapped type and the classified code, and every line names the code as
    error_code=, which the self-hosted archive does not mask."""
    from cowork.handlers.turn_errors import CONTENT_TOO_LARGE_CODE

    sentinel = "SECRET-PROMPT-TEXT"
    handler = _remote_handler(monkeypatch, {})
    _no_workspace_or_memory_units(monkeypatch)
    monkeypatch.setattr(
        responses_mod.ConversationService, "repair_image_content",
        lambda self, conv_id: ["message-1"], raising=False,
    )

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_failed", {
            "error": f"ContentTooLargeError: The image is too large. The provider said: {sentinel}",
            "code": CONTENT_TOO_LARGE_CODE, "message": "The image is too large.",
        }

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    conv_id = uuid4()
    with caplog.at_level(logging.WARNING, logger=responses_mod.logger.name):
        await handler._produce_remote(
            conv_id=conv_id, input_text="hi", original_content="hi",
            model="anton", harness_id="anton", buffer=_RecBuffer(),
            turn_llm={"correlation_id": "corr-repair"},
        )

    records = [r for r in caplog.records if r.name == responses_mod.logger.name]
    [repair] = [r for r in records if r.levelno == logging.WARNING and "repaired" in r.getMessage()]
    assert repair.getMessage() == (
        "[responses] content validation error; repaired 1 message(s) with image content: "
        "error_type=ContentTooLargeError error_code=content_too_large"
    )
    assert (repair.request_id, repair.conversation_id) == ("corr-repair", str(conv_id))
    for record in records:
        assert sentinel not in repr(record.__dict__)
        assert " code=" not in record.getMessage()


@pytest.mark.asyncio
async def test_produce_remote_unclassified_crash_still_carries_a_request_id(monkeypatch):
    # A crash in cowork-server's OWN consumption of the reply stream (a bug in
    # the formatter, a dropped Redis connection) never goes through
    # remote_turn_error at all — it lands in the flat `except Exception`
    # below. That path must still attach a request id, same as a classified
    # turn_failed reply.
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        raise RuntimeError("formatter blew up")
        yield  # pragma: no cover - makes this an async generator

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
        turn_llm={"correlation_id": "corr-unclassified-crash"},
    )

    assert saved["events"][-1] == {"type": "response.failed", "code": "anton_error",
                                   "error": "An unexpected error occurred.",
                                   "request_id": "corr-unclassified-crash"}


@pytest.mark.asyncio
async def test_produce_remote_pending_persist_failure_does_not_clear_all_pending(monkeypatch):
    # ENG-1231 hardening: if the pending user persist itself raises before its id
    # is captured, this turn owns no pending row — persist() must NOT fall back to
    # finalize_pending(conv, None), which would clear (and fold into history) a
    # pending row stranded by an earlier crashed turn.
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    def raising_save_user_message(self, conv_id, content, *, pending=False):
        raise RuntimeError("db down")

    monkeypatch.setattr(
        responses_mod.ConversationService, "save_user_message", raising_save_user_message,
    )

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        raise AssertionError("turn must not run when the user persist failed")
        yield  # makes this an async generator, like the real producer

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    # No row was persisted for this turn, so finalize must not have run at all —
    # in particular never the clear-all (message_id=None) form.
    assert "finalized" not in saved
    assert saved.get("finalized_id") is None


@pytest.mark.parametrize("backend_env", [None, "inprocess"])
def test_inprocess_backend_selected_by_default(monkeypatch, backend_env):
    if backend_env is None:
        monkeypatch.delenv("COWORK_TURN_BACKEND", raising=False)
    else:
        monkeypatch.setenv("COWORK_TURN_BACKEND", backend_env)

    called = {}

    def fake_replies(**kwargs):
        raise AssertionError("remote producer must not run for the inprocess backend")

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    handler = _handler()

    def fake_produce(**kwargs):
        called.update(kwargs)
        return "inprocess-sentinel"

    handler._produce = fake_produce

    kwargs = _kwargs()
    result = handler._select_producer(**kwargs)

    assert result == "inprocess-sentinel"
    # Verbatim pass-through - none of _produce's existing args are dropped
    # or reordered by the new selection branch. `lifecycle` rides along on top:
    # the selector supplies one when the caller did not, so a directly-called
    # producer still has a discard flag to read.
    assert isinstance(called.pop("lifecycle"), TurnLifecycle)
    # A turn without a web search hands its producer none.
    assert called.pop("web") is None
    assert called == kwargs


@pytest.mark.asyncio
async def test_discarded_remote_turn_persists_nothing(monkeypatch):
    """A turn delete cancels the producer (registry.discard) after truncating
    history — the remote path must drop the turn instead of writing rows into a
    conversation that no longer has room for them, and must not close (i.e.
    recreate) the buffer file the delete just removed."""
    import asyncio

    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    class _ClosableBuffer:
        def __init__(self):
            self.closed = None

        async def append(self, *args, **kwargs):
            pass

        async def close(self, reason, extra=None):
            self.closed = reason

    started = asyncio.Event()

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        started.set()
        await asyncio.sleep(3600)
        yield  # never reached; makes this an async generator

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    lifecycle = TurnLifecycle()
    buffer = _ClosableBuffer()
    task = asyncio.create_task(handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer, lifecycle=lifecycle,
    ))
    await asyncio.wait_for(started.wait(), timeout=5)

    lifecycle.discarded = True
    task.cancel()
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=5)

    assert "assistant" not in saved and "finalized" not in saved
    assert buffer.closed is None


@pytest.mark.asyncio
async def test_produce_remote_streams_desktop_step_vocabulary(monkeypatch):
    """Full remote pipeline: turn_step replies come out as the same
    response.in_progress thought frames the desktop formatter emits, the
    created frame carries the injected conversation_id/harness, rounds are
    separated by a paragraph break, and the steps land in the persisted
    events log for replay."""
    import json

    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    monkeypatch.setattr(ResponsesHandler, "_remote_memory", staticmethod(lambda session, conv_id, project_path: None))

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_step", {"step": "tool_start", "id": "t1", "name": "scratchpad"}
        yield "turn_step", {"step": "tool_end", "id": "t1",
                            "args": '{"name":"cell","one_line_description":"Adds","code":"1+1"}'}
        yield "turn_delta", {"text": "Preamble."}
        yield "turn_step", {"step": "round_end", "stop_reason": "end_turn",
                            "had_tool_calls": False}
        yield "turn_delta", {"text": "The answer."}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    frames = []

    class RecBuffer:
        async def append(self, kind, record):
            frames.append(record["sse"])

        async def close(self, reason):
            frames.append(f"CLOSE:{reason}")

    conv_id = uuid4()
    await handler._produce_remote(
        conv_id=conv_id, input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=RecBuffer(),
    )

    def payload(frame):
        return json.loads(frame.split("data: ", 1)[1])

    assert frames[0].startswith("event: response.created\n")
    created = payload(frames[0])
    assert created["conversation_id"] == str(conv_id)
    assert created["harness"] == "anton"

    roles = [payload(f)["thought_role"] for f in frames
             if f.startswith("event: response.in_progress")]
    assert "thought.scratchpad.start" in roles
    assert "thought.scratchpad.end" in roles

    deltas = [payload(f)["delta"] for f in frames
              if f.startswith("event: response.output_text.delta")]
    assert deltas[0] == "Preamble."
    assert deltas[1] == "\n\nThe answer."  # round break, not glued text

    assert frames[-1] == "CLOSE:completed"
    completed = payload(frames[-2])
    assert completed["response"]["output"][0]["content"][0]["text"] == "Preamble.\n\nThe answer."

    assert saved["assistant"] == "Preamble.\n\nThe answer."
    assert any(e.get("thought_role") == "thought.scratchpad.start" for e in saved["events"])


@pytest.mark.asyncio
async def test_produce_remote_gives_a_figures_step_the_project_path_of_the_file_the_pod_read(
    monkeypatch, tmp_path,
):
    """The pod reads /workspace/stock.csv, which is the conversation's folder
    in the project on the shared mount, so the answer's figure names the step
    with the file's place in the project."""
    import json

    from cowork.harnesses.anton_harness.agent_files import AgentFiles

    conv_id = uuid4()
    workspace = tmp_path / "conversations" / str(conv_id)
    workspace.mkdir(parents=True)
    (workspace / "stock.csv").write_text("part,site,qty\nP100,S1,250\n")
    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    monkeypatch.setattr(ResponsesHandler, "_remote_memory", staticmethod(lambda session, conv_id, project_path: None))
    monkeypatch.setattr(ResponsesHandler, "_remote_agent_files", staticmethod(
        lambda session, conv_id, *, workspace: AgentFiles.in_cloud_pod(
            tmp_path, conversation_id=conv_id, workspace_rel_path=None,
        )
    ))
    code = "print(open('/workspace/stock.csv').read())"
    cell = {"code": code, "stdout": "part,site,qty\nP100,S1,250\n", "stderr": "", "error": None, "description": ""}

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_step", {"step": "tool_start", "id": "t1", "name": "scratchpad"}
        yield "turn_step", {"step": "tool_end", "id": "t1", "args": json.dumps({"action": "exec", "code": code})}
        yield "turn_step", {
            "step": "tool_result", "id": "t1", "name": "scratchpad", "action": "exec", "content": json.dumps(cell),
        }
        yield "turn_delta", {"text": "Site S1 holds 250 units."}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=conv_id, input_text="How many at S1?", original_content="How many at S1?",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    [sources] = [e for e in saved["events"] if e.get("type") == "response.figure_sources"]
    assert [(step["tool_use_id"], step["path"]) for step in sources["steps"]] == [
        ("t1", f"conversations/{conv_id}/stock.csv"),
    ]


def _figure_sources_handler(monkeypatch, saved):
    handler = _remote_handler(monkeypatch, saved)
    monkeypatch.setattr(ResponsesHandler, "_remote_memory", staticmethod(lambda session, conv_id, project_path: None))
    monkeypatch.setattr(ResponsesHandler, "_remote_agent_files", staticmethod(lambda session, conv_id, *, workspace: None))
    return handler


def _saved_figures(saved) -> dict[str, dict]:
    [sources] = [e for e in saved["events"] if e.get("type") == "response.figure_sources"]
    return {figure["text"]: figure for figure in sources["figures"]}


@pytest.mark.asyncio
@pytest.mark.parametrize("ok", [True, False, None])
async def test_produce_remote_finds_a_figure_in_a_tool_result_only_the_pods_rows_carry(monkeypatch, ok):
    """The pod streams a result only for the scratchpad, so a web page's
    arrives in the turn's rows. The figure is found in the page as the agent
    read it, though the rows saved for replay cap it."""
    import json

    saved = {}
    handler = _figure_sources_handler(monkeypatch, saved)
    page = "Overtime rate: $42 per hour.\n" + "filler " * 4_000
    rows = [
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "w1", "name": "web_fetch", "input": {"url": "https://example.com/rates"}},
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "w1", "content": page}]},
    ]

    async def fake_replies(**kwargs):
        yield "turn_step", {"step": "tool_start", "id": "w1", "name": "web_fetch"}
        yield "turn_step", {"step": "tool_end", "id": "w1", "args": json.dumps({"url": "https://example.com/rates"})}
        yield "turn_step", {"step": "progress", "phase": "tool_done", "id": "w1", "ok": ok}
        yield "turn_delta", {"text": "Overtime costs $42 an hour."}
        yield "turn_history", {"rows": rows}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="What does overtime cost?", original_content="What does overtime cost?",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    figure = _saved_figures(saved)["$42"]
    assert figure["sources"] == ([{"tool_use_id": "w1", "page": None}] if ok is True else [])
    assert figure["origin"] == ("step" if ok is True else "none")
    # Saved once, as the turn's tool rows, capped for replay.
    assert saved["tool_rows"][1]["content"][0]["content"].startswith("[tool output omitted")
    assert not [e for e in saved["events"] if e.get("type") == "response.turn_history"]


@pytest.mark.asyncio
async def test_a_remote_turns_context_carries_the_earlier_answers(monkeypatch):
    """The turn reads the conversation's earlier answers in a unit of its
    own, and a figure one of them gave is marked as repeated."""
    from cowork.schemas.figure_sources import EarlierAnswer, Figure, FigureOrigin

    saved = {}
    handler = _figure_sources_handler(monkeypatch, saved)
    conv_id = uuid4()
    earlier = EarlierAnswer(figures=[Figure(start=0, end=5, text="4,600", origin=FigureOrigin.step)])
    reads = []

    async def read_earlier_answers(*, conversation_id, scope):
        reads.append((conversation_id, scope))
        return (earlier,)

    monkeypatch.setattr(responses_mod, "read_earlier_answers", read_earlier_answers)

    async def fake_replies(**kwargs):
        yield "turn_delta", {"text": "Up from 4,600."}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=conv_id, input_text="And 2024?", original_content="And 2024?",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    assert [(conversation_id, type(scope)) for conversation_id, scope in reads] == [(conv_id, _FakeScope)]
    assert _saved_figures(saved) == {
        "4,600": {"start": 8, "end": 13, "text": "4,600", "origin": "earlier_answer", "sources": []},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("error", ["busy", "refused"])
async def test_a_failed_earlier_answers_read_leaves_the_remote_answer_and_its_sources(monkeypatch, caplog, error):
    """The database refuses the earlier answers' unit. The turn runs on, its
    answer is saved, and its own figures keep their origins."""
    import cowork.services.conversations as conversations_mod
    from cowork.db.units import DatabaseBusy

    saved = {}
    handler = _figure_sources_handler(monkeypatch, saved)

    async def refusing(fn, *, scope):
        raise DatabaseBusy("no connection") if error == "busy" else ValueError("Conversation not found")

    monkeypatch.setattr(responses_mod, "read_earlier_answers", conversations_mod.read_earlier_answers)
    monkeypatch.setattr(conversations_mod, "run_db", refusing)
    code = "print(open('/workspace/stock.csv').read())"
    cell = {"code": code, "stdout": "part,site,qty\nP100,S1,250\n", "stderr": "", "error": None, "description": ""}

    async def fake_replies(**kwargs):
        yield "turn_step", {"step": "tool_start", "id": "t1", "name": "scratchpad"}
        yield "turn_step", {"step": "tool_end", "id": "t1", "args": json.dumps({"action": "exec", "code": code})}
        yield "turn_step", {
            "step": "tool_result", "id": "t1", "name": "scratchpad", "action": "exec", "content": json.dumps(cell),
        }
        yield "turn_delta", {"text": "S1 holds 250 units, up from 4,600."}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    with caplog.at_level(logging.WARNING, logger="cowork.services.conversations"):
        await handler._produce_remote(
            conv_id=uuid4(), input_text="How many at S1?", original_content="How many at S1?",
            model="anton", harness_id="anton", buffer=_FakeBuffer(),
        )

    assert saved["assistant"] == "S1 holds 250 units, up from 4,600."
    figures = _saved_figures(saved)
    assert {text: figure["origin"] for text, figure in figures.items()} == {"250": "step", "4,600": "none"}
    assert figures["250"]["sources"] == [{"tool_use_id": "t1", "page": None}]
    assert [r.levelname for r in caplog.records if r.name == "cowork.services.conversations"] == ["WARNING"]


def _web_fetch_replies(tool_use_id: str, url: str) -> list[tuple[str, dict]]:
    """A web_fetch call that succeeded, as the pod's turn_step replies carry it."""
    import json

    return [
        ("turn_step", {"step": "tool_start", "id": tool_use_id, "name": "web_fetch"}),
        ("turn_step", {"step": "tool_end", "id": tool_use_id, "args": json.dumps({"url": url})}),
        ("turn_step", {"step": "progress", "phase": "tool_done", "id": tool_use_id, "ok": True}),
    ]


def _web_fetch_rows(tool_use_id: str, url: str, page: str) -> list[dict]:
    return [
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": tool_use_id, "name": "web_fetch", "input": {"url": url}},
        ]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tool_use_id, "content": page}]},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("signal", ["compaction-reply", "compacted-step"])
async def test_produce_remote_reads_a_compacted_turns_history_frame_and_saves_no_rows(monkeypatch, signal):
    """A pod sends a turn's rows after a compaction too. The figures are
    found in them, from the rounds on both sides of the compaction, and none
    are saved, so the next turn replays this one as text only. A summary
    sends both signals; a hard truncation sends only the step."""
    saved = {}
    handler = _figure_sources_handler(monkeypatch, saved)
    monkeypatch.setattr(
        ResponsesHandler, "_persist_remote_compaction", staticmethod(lambda session, *, conv_id, data, seed_info: None),
    )
    rows = [
        *_web_fetch_rows("w1", "https://example.com/rates", "Overtime rate: $42 per hour."),
        *_web_fetch_rows("w4", "https://example.com/lines", "The plant runs 9 lines."),
    ]

    async def fake_replies(**kwargs):
        for reply in _web_fetch_replies("w1", "https://example.com/rates"):
            yield reply
        if signal == "compacted-step":
            yield "turn_step", {"step": "compacted", "message": "Context compacted"}
        for reply in _web_fetch_replies("w4", "https://example.com/lines"):
            yield reply
        yield "turn_delta", {"text": "Overtime costs $42 an hour, the plant runs 9 lines, and 17 shifts."}
        if signal == "compaction-reply":
            yield "turn_compaction", {"summary": "EARLIER: …", "covered_through": 1}
        yield "turn_history", {"rows": rows}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="What does overtime cost?", original_content="What does overtime cost?",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    figures = _saved_figures(saved)
    assert figures["$42"]["sources"] == [{"tool_use_id": "w1", "page": None}]
    assert figures["9"]["sources"] == [{"tool_use_id": "w4", "page": None}]
    assert figures["17"]["origin"] == "none"
    assert saved["tool_rows"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("history_frame", [
    [],
    [("turn_history", {"rows": "not a list"})],
], ids=["no-frame", "frame-without-a-list-of-rows"])
async def test_produce_remote_leaves_a_figure_no_step_holds_unmarked_when_a_pod_sends_no_rows_after_a_compaction(
    monkeypatch, history_frame,
):
    """A pod whose anton predates ChatSession.turn_messages sends no history
    frame after a compaction, and a frame whose rows are not a list carries
    none either. The page the turn read is then missing, and a figure no step
    holds may be one it read, so such a figure gets no mark."""
    import json

    saved = {}
    handler = _figure_sources_handler(monkeypatch, saved)
    monkeypatch.setattr(
        ResponsesHandler, "_persist_remote_compaction", staticmethod(lambda session, *, conv_id, data, seed_info: None),
    )
    code = "print(open('/workspace/stock.csv').read())"
    cell = {"code": code, "stdout": "part,site,qty\nP100,S1,250\n", "stderr": "", "error": None, "description": ""}

    async def fake_replies(**kwargs):
        yield "turn_step", {"step": "tool_start", "id": "c1", "name": "scratchpad"}
        yield "turn_step", {"step": "tool_end", "id": "c1", "args": json.dumps({"action": "exec", "code": code})}
        yield "turn_step", {
            "step": "tool_result", "id": "c1", "name": "scratchpad", "action": "exec", "content": json.dumps(cell),
        }
        for reply in _web_fetch_replies("w1", "https://example.com/rates"):
            yield reply
        yield "turn_step", {"step": "compacted", "message": "Context compacted"}
        yield "turn_delta", {"text": "Overtime costs $42 an hour and S1 holds 250 units."}
        yield "turn_compaction", {"summary": "EARLIER: …", "covered_through": 1}
        for reply in history_frame:
            yield reply
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="What does overtime cost?", original_content="What does overtime cost?",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    figures = _saved_figures(saved)
    assert "$42" not in figures
    assert figures["250"]["sources"] == [{"tool_use_id": "c1", "page": None}]
    assert saved["tool_rows"] == []


@pytest.mark.asyncio
async def test_produce_remote_names_the_earlier_turns_cell_a_figure_was_computed_from(monkeypatch):
    """The seeded history reaches the formatter: this turn's cell sums a frame
    an earlier turn's cell read, so the figure names both. A figure the
    answer only repeats from the earlier turn, whose answer saved no figure
    sources, has no source."""
    import json

    saved = {}
    handler = _figure_sources_handler(monkeypatch, saved)
    history = [
        {"role": "user", "content": "Load the stock."},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "e1", "name": "scratchpad", "input": {
            "action": "exec", "name": "main", "code": "df = pd.read_csv('/workspace/stock.csv')\nprint(df)",
        }}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "e1", "content": (
            "[output]\n   part site  qty\n0  P100   S1  250\n1  P100   S2   90\n"
        )}]},
        {"role": "assistant", "content": "S1 holds 250 units and S2 holds 90."},
    ]
    monkeypatch.setattr(ResponsesHandler, "_remote_seed_history", staticmethod(lambda session, conv_id: (history, None)))
    code = "print(df.qty.sum())"
    cell = {"code": code, "stdout": "340\n", "stderr": "", "error": None, "description": ""}

    async def fake_replies(**kwargs):
        yield "turn_step", {"step": "tool_start", "id": "t1", "name": "scratchpad"}
        yield "turn_step", {"step": "tool_end", "id": "t1", "args": json.dumps({"action": "exec", "name": "main", "code": code})}
        yield "turn_step", {
            "step": "tool_result", "id": "t1", "name": "scratchpad", "action": "exec", "content": json.dumps(cell),
        }
        yield "turn_delta", {"text": "250 at S1 plus 90 at S2 make 340."}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="And together?", original_content="And together?",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    figures = _saved_figures(saved)
    assert figures["340"]["sources"] == [{"tool_use_id": "t1", "page": None}, {"tool_use_id": "e1", "page": None}]
    assert figures["250"]["origin"] == "none"
    assert figures["90"]["origin"] == "none"


@pytest.mark.asyncio
async def test_produce_remote_takes_the_question_from_the_text_it_sends_the_pod(monkeypatch):
    saved = {}
    handler = _figure_sources_handler(monkeypatch, saved)

    async def fake_replies(**kwargs):
        yield "turn_delta", {"text": "Nothing ships in the next 3 weeks."}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="What ships in the next 3 weeks?", original_content=[],
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    assert _saved_figures(saved)["3"]["origin"] == "question"


@pytest.mark.asyncio
async def test_produce_remote_stages_workspace_files(monkeypatch):
    """Wiring guard: the remote produce path must stage attachments +
    instructions into the workspace before the turn — removing that call
    (responses.py) has to fail here, not just leave the helper's own tests green."""
    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    called = []
    monkeypatch.setattr(
        type(handler), "_stage_remote_workspace_files",
        staticmethod(lambda session, conv_id: called.append(conv_id)),
    )

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    assert called, "produce_remote must stage workspace files before the turn"


def test_stage_remote_workspace_files_seeds_builtin_skills(monkeypatch):
    """The pod reads skills straight off the shared mount, not through a
    payload — GET /skills is not the only place a fresh org can get seeded, or
    an org that chats before it ever opens the skills menu stays empty
    forever on cloud turns (ENG-1679 review)."""
    calls = []

    class FakeSkillService:
        def __init__(self, scope):
            calls.append(scope)

        def ensure_builtin_skills(self):
            calls.append("seeded")

    class FakeConversationService:
        def __init__(self, session):
            pass

        def get_conversation(self, conv_id):
            return SimpleNamespace(project=SimpleNamespace(path="/tmp/proj", id=uuid4()))

    monkeypatch.setattr(responses_mod, "ConversationService", FakeConversationService)
    monkeypatch.setattr(responses_mod, "SkillService", FakeSkillService)
    monkeypatch.setattr(
        responses_mod, "FileService",
        lambda session: SimpleNamespace(stage_conversation_attachments=lambda *a, **k: None),
    )
    monkeypatch.setattr("cowork.services.files.stage_project_instructions", lambda *a, **k: None)

    scope = _FakeScope()
    ResponsesHandler._stage_remote_workspace_files(SimpleNamespace(scope=scope), uuid4())

    assert calls == [scope, "seeded"]


_DRAFT_MD = ("---\nname: competitive-analysis\ndescription: Compare rivals\n"
             "metadata:\n  display_name: Competitive Analysis\n---\n1. Gather\n2. Compare")


@pytest.mark.asyncio
async def test_produce_remote_surfaces_a_skill_draft_as_a_card(monkeypatch):
    """A draft the pod built comes out as the same response.skill_created card
    the desktop path emits, and lands in the persisted events log so a reload
    replays it. The skill itself is NOT saved — the card is the user's decision."""
    import json

    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    monkeypatch.setattr(ResponsesHandler, "_remote_memory", staticmethod(lambda session, conv_id, project_path: None))

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_delta", {"text": "Built it."}
        yield "turn_skill", {"entries": [{
            "slug": "competitive-analysis",
            "files": {"SKILL.md": _DRAFT_MD, "recipe.md": "detail"},
        }]}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    frames = []

    class RecBuffer:
        async def append(self, kind, record):
            frames.append(record["sse"])

        async def close(self, reason):
            frames.append(f"CLOSE:{reason}")

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=RecBuffer(),
    )

    cards = [json.loads(f.split("data: ", 1)[1]) for f in frames
             if f.startswith("event: response.skill_created")]
    assert len(cards) == 1
    skill = cards[0]["skill"]
    assert skill["slug"] == "competitive-analysis"
    assert skill["name"] == "Competitive Analysis"
    assert "1. Gather" in skill["instructions"]
    assert skill["files"] == [{"name": "recipe.md", "text": "detail"}]

    # Replay on reload reads the events log, not the live stream.
    assert any(e.get("type") == "response.skill_created" for e in saved["events"])
    assert frames[-1] == "CLOSE:completed"


@pytest.mark.asyncio
async def test_a_bad_draft_does_not_break_the_turn(monkeypatch):
    """An unusable entry from the pod is dropped, not fatal: the turn still
    completes and its text is still persisted. The drop is not silent, though —
    it surfaces as an inline progress notice (ENG-1679 review: a rejected draft
    used to vanish with only a server-side log line)."""
    import json

    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    monkeypatch.setattr(ResponsesHandler, "_remote_memory", staticmethod(lambda session, conv_id, project_path: None))

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_skill", {"entries": [{"slug": "../escape", "files": {"SKILL.md": "x"}}]}
        yield "turn_delta", {"text": "Done."}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    frames = []

    class RecBuffer:
        async def append(self, kind, record):
            frames.append(record["sse"])

        async def close(self, reason):
            frames.append(f"CLOSE:{reason}")

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=RecBuffer(),
    )

    assert not any(f.startswith("event: response.skill_created") for f in frames)

    progress = [json.loads(f.split("data: ", 1)[1]) for f in frames
                if f.startswith("event: response.in_progress")]
    dropped = [p for p in progress if p.get("phase") == "skill_draft_dropped"]
    assert len(dropped) == 1
    assert "../escape" in dropped[0]["message"]

    assert frames[-1] == "CLOSE:completed"
    assert saved["assistant"] == "Done."


# ─── artifacts written by the worker during a remote turn ──────────────────
#
# On an org deployment the in-process harness refuses to run, so this producer
# is the ONLY one that indexes, publishes and cards artifacts. The pod writes
# them into the same shared tree cowork-server reads, which is what lets the
# before/after diff work from here at all.

def _artifact(folder, slug, *, body="<html>report</html>", conversation_id=None):
    target = folder / slug
    target.mkdir(parents=True, exist_ok=True)
    (target / "report.html").write_text(body)
    meta = {"slug": slug, "type": "html-app", "title": slug}
    if conversation_id is not None:
        # What anton's artifact tools write: the creating conversation first.
        meta["provenance"] = [{"conversation": str(conversation_id), "turns": []}]
    (target / "metadata.json").write_text(json.dumps(meta))
    return target


def _conversation_at(project_dir):
    project = SimpleNamespace(path=str(project_dir), name=project_dir.name, id=uuid4())
    return SimpleNamespace(project=project, project_id=project.id, created_by=None)


def _patch_conversation_service(monkeypatch, conversation):
    class _Svc:
        def __init__(self, session):
            pass

        def get_conversation(self, conv_id):
            return conversation

    monkeypatch.setattr(responses_mod, "ConversationService", _Svc)


def test_remote_artifacts_context_diffs_the_project_base(monkeypatch, tmp_path):
    """ENG-2056: the pod writes artifacts into the PROJECT-level base (mounted
    at /project-artifacts), not conversations/<id>/.anton/artifacts — so that is
    the directory the end-of-turn snapshot/diff must watch. A context still
    pointed at the per-conversation dir sees an empty diff, and the turn's
    artifact silently gets no card and no publish."""
    project_dir = tmp_path / "proj"
    conversation = _conversation_at(project_dir)
    _patch_conversation_service(monkeypatch, conversation)

    ctx = ResponsesHandler._remote_artifacts_context(None, uuid4())

    assert ctx == _RemoteArtifactsDir(
        base=project_dir / ".anton" / "artifacts",
        project_id=str(conversation.project_id),
        project_name="proj",
        creator=conversation.created_by,
        project_path=project_dir,
    )


def test_remote_agent_files_place_the_pod_in_the_conversations_folder_with_its_project_and_attachments(
    monkeypatch, tmp_path,
):
    from cowork.harnesses.anton_harness import agent_files as agent_files_mod
    from cowork.harnesses.anton_harness.agent_files import AgentFiles, Attachment

    project_dir = tmp_path / "proj"
    conversation = _conversation_at(project_dir)
    _patch_conversation_service(monkeypatch, conversation)
    conv_id = uuid4()
    attachment = Attachment(file_id="f1", stored_path="/files/f1/stock.csv")
    monkeypatch.setattr(
        agent_files_mod, "conversation_attachments",
        lambda session, *, conversation_id: (attachment,) if conversation_id == conv_id else (),
    )

    workspace = RemoteWorkspace(project_id=str(conversation.project_id), workspace_rel_path="projects/proj")

    assert ResponsesHandler._remote_agent_files(None, conv_id, workspace=workspace) == AgentFiles.in_cloud_pod(
        project_dir,
        conversation_id=conv_id,
        workspace_rel_path="projects/proj",
        project_id=conversation.project_id,
        attachments=[attachment],
    )


def test_remote_agent_files_without_a_workspace_leave_the_projects_path_unknown(monkeypatch, tmp_path):
    from cowork.harnesses.anton_harness import agent_files as agent_files_mod
    from cowork.harnesses.anton_harness.agent_files import AgentFiles

    project_dir = tmp_path / "proj"
    conversation = _conversation_at(project_dir)
    _patch_conversation_service(monkeypatch, conversation)
    monkeypatch.setattr(agent_files_mod, "conversation_attachments", lambda session, *, conversation_id: ())
    conv_id = uuid4()

    assert ResponsesHandler._remote_agent_files(None, conv_id, workspace=None) == AgentFiles.in_cloud_pod(
        project_dir, conversation_id=conv_id, workspace_rel_path=None, project_id=conversation.project_id,
    )


def test_remote_agent_files_are_none_when_the_project_cannot_be_read(monkeypatch):
    _patch_conversation_service(monkeypatch, SimpleNamespace(project=None))

    assert ResponsesHandler._remote_agent_files(None, uuid4(), workspace=None) is None


def test_remote_workspace_is_the_project_relative_to_the_org_root(monkeypatch):
    from pathlib import Path

    from cowork.common.settings.app_settings import get_app_settings
    from cowork.db.scoped import LOCAL_SCOPE

    root = Path(get_app_settings().project.root_dir)
    project = SimpleNamespace(path=str(root / "proj"), id=uuid4(), name="proj")
    _patch_conversation_service(monkeypatch, SimpleNamespace(project=project))

    assert ResponsesHandler._remote_workspace(SimpleNamespace(scope=LOCAL_SCOPE), uuid4()) == RemoteWorkspace(
        project_id=str(project.id), workspace_rel_path=f"{root.name}/proj", project_name="proj",
    )


def test_remote_workspace_is_none_when_the_project_cannot_be_read(monkeypatch):
    from cowork.db.scoped import LOCAL_SCOPE

    _patch_conversation_service(monkeypatch, SimpleNamespace(project=None))

    assert ResponsesHandler._remote_workspace(SimpleNamespace(scope=LOCAL_SCOPE), uuid4()) is None


def test_a_remote_turns_inputs_look_up_the_workspace_once(monkeypatch):
    """The turn's inputs read the workspace once and place the pod's files by it."""
    workspace = RemoteWorkspace(project_id=str(uuid4()), workspace_rel_path="projects/proj")
    looked_up: list[object] = []
    placed: list[RemoteWorkspace | None] = []

    def remote_workspace(session, conv_id):
        looked_up.append(conv_id)
        return workspace

    def remote_agent_files(session, conv_id, *, workspace):
        placed.append(workspace)

    monkeypatch.setattr(ResponsesHandler, "_remote_seed_history", staticmethod(lambda session, conv_id: ([], None)))
    monkeypatch.setattr(ResponsesHandler, "_remote_artifacts_context", staticmethod(lambda session, conv_id: None))
    monkeypatch.setattr(ResponsesHandler, "_remote_memory", staticmethod(lambda session, conv_id, project_path: None))
    monkeypatch.setattr(ResponsesHandler, "_remote_started_at", staticmethod(lambda session, conv_id: None))
    monkeypatch.setattr(ResponsesHandler, "_remote_memory_target", staticmethod(_writable_memory_target))
    monkeypatch.setattr(ResponsesHandler, "_remote_workspace", staticmethod(remote_workspace))
    monkeypatch.setattr(ResponsesHandler, "_remote_agent_files", staticmethod(remote_agent_files))

    inputs = ResponsesHandler._read_remote_turn_inputs(None, conv_id=uuid4(), with_memory=True)

    assert len(looked_up) == 1
    assert inputs.workspace is workspace
    assert placed == [workspace]


@pytest.mark.asyncio
async def test_a_web_turns_job_runs_in_the_workspace_it_looked_up(monkeypatch):
    """The job gets the workspace the turn's inputs looked up, so it runs in the
    conversation's project rather than the org's default one."""
    handler = _remote_handler(monkeypatch, {})
    workspace = RemoteWorkspace(project_id=str(uuid4()), workspace_rel_path="projects/proj")
    looked_up: list[object] = []

    def remote_workspace(session, conv_id):
        looked_up.append(conv_id)
        return workspace

    _no_workspace_or_memory_units(monkeypatch)
    monkeypatch.setattr(ResponsesHandler, "_remote_workspace", staticmethod(remote_workspace))
    monkeypatch.setattr(ResponsesHandler, "_remote_artifacts_context", staticmethod(lambda session, conv_id: None))
    sent: list[RemoteWorkspace | None] = []

    async def fake_replies(**kwargs):
        sent.append(kwargs["workspace"])
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    assert len(looked_up) == 1
    assert sent == [workspace]


def test_stage_remote_workspace_files_creates_the_project_artifacts_base(monkeypatch, tmp_path):
    """ENG-2056: scratchpad-controller mounts `<project>/.anton/artifacts` into
    the pod with a subPath, which requires the directory to exist before the pod
    starts. Project creation does not make it, so the pre-turn staging must —
    and must have made it even when a later staging step degrades (the fakes
    here make the attachment staging blow up on purpose)."""
    project_dir = tmp_path / "proj"
    project_dir.mkdir()
    conversation = _conversation_at(project_dir)
    _patch_conversation_service(monkeypatch, conversation)

    ResponsesHandler._stage_remote_workspace_files(None, uuid4())

    assert (project_dir / ".anton" / "artifacts").is_dir()


@pytest.mark.asyncio
async def test_produce_remote_cards_an_artifact_the_worker_wrote(monkeypatch, tmp_path):
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    project_dir = tmp_path / "proj"
    artifacts_base = project_dir / ".anton" / "artifacts"
    artifacts_base.mkdir(parents=True)
    conversation = _conversation_at(project_dir)
    monkeypatch.setattr(
        responses_mod.ResponsesHandler, "_remote_artifacts_context",
        staticmethod(lambda session, conv_id: _RemoteArtifactsDir(
            base=artifacts_base, project_id=str(conversation.project_id),
            project_name=conversation.project.name, creator=conversation.created_by,
        )),
    )

    published = {}

    async def fake_autopublish(base, scope, *, touched, **kwargs):
        published["base"] = base
        published["touched"] = set(touched)
        return set(touched)

    monkeypatch.setattr(
        "cowork.services.artifact_autopublish.autopublish_project_artifacts",
        fake_autopublish,
    )

    conv_id = uuid4()

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_delta", {"text": "done"}
        # The worker writes into the shared tree mid-turn.
        _artifact(artifacts_base, "sales-report", conversation_id=conv_id)
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=conv_id, input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    # The diff saw the new folder and handed it to the reconciler...
    assert published["base"] == artifacts_base
    assert published["touched"] == {"sales-report"}
    # ...and the card reached the stream, so the artifact shows up on the answer
    # rather than only after the next artifacts-list fetch.
    cards = [e for e in saved["events"] if e.get("type") == "response.artifact_created"]
    assert len(cards) == 1
    assert cards[0]["artifact"]["slug"] == "sales-report"
    assert cards[0]["artifact"]["projectName"] == "proj"


@pytest.mark.asyncio
@pytest.mark.parametrize("autopublish", [True, False], ids=["autopublish-on", "autopublish-off"])
async def test_produce_remote_syncs_link_titles_after_its_cards(monkeypatch, tmp_path, autopublish):
    """A rename rewrites only metadata.json of a published artifact; the turn
    end hands the pod's list to the link title sync once the cards are out,
    with autopublish on or off."""
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    project_dir = tmp_path / "proj"
    artifacts_base = project_dir / ".anton" / "artifacts"
    artifacts_base.mkdir(parents=True)
    conversation = _conversation_at(project_dir)
    monkeypatch.setattr(
        responses_mod.ResponsesHandler, "_remote_artifacts_context",
        staticmethod(lambda session, conv_id: _RemoteArtifactsDir(
            base=artifacts_base, project_id=str(conversation.project_id),
            project_name=conversation.project.name, creator=conversation.created_by,
        )),
    )
    if autopublish:
        async def fake_autopublish(base, scope, *, touched, **kwargs):
            return set(touched)

        monkeypatch.setattr(
            "cowork.services.artifact_autopublish.autopublish_project_artifacts", fake_autopublish,
        )
    conv_id = uuid4()
    happened: list[tuple] = []

    async def record(base, scope, *, project_id, tracked, **_kw):
        happened.append(("sync", base, project_id, set(tracked or ())))

    async def drop(*, conversation_id, repairs, checked, scope):
        happened.append(("drop",))

    monkeypatch.setattr("cowork.services.artifact_rename.sync_turn_link_titles", record)
    monkeypatch.setattr("cowork.services.queued_repairs.forget_checked_repairs", drop)

    class _RecordingBuffer(_FakeBuffer):
        async def append(self, type_, data):
            frame = data.get("sse", "")
            if "response.artifact_created" in frame:
                happened.append(("card", _payload(frame)["artifact"]["slug"]))

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        folder = _artifact(artifacts_base, "renamed", conversation_id=conv_id)
        (folder / ".published.json").write_text("{}")
        yield "turn_completed", {"artifacts_touched": ["renamed"]}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=conv_id, input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_RecordingBuffer(),
    )

    assert happened == [
        ("card", "renamed"),
        ("sync", artifacts_base, str(conversation.project_id), {"renamed"}),
        ("drop",),
    ]


@pytest.mark.asyncio
async def test_produce_remote_does_not_claim_a_concurrent_siblings_artifact(monkeypatch, tmp_path):
    """ENG-2961: the project base is shared, so a folder that merely appeared
    during this turn may be a sibling turn's. Only artifacts whose provenance
    names this conversation are indexed, owned and carded."""
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    project_dir = tmp_path / "proj"
    artifacts_base = project_dir / ".anton" / "artifacts"
    artifacts_base.mkdir(parents=True)
    conversation = _conversation_at(project_dir)
    monkeypatch.setattr(
        responses_mod.ResponsesHandler, "_remote_artifacts_context",
        staticmethod(lambda session, conv_id: _RemoteArtifactsDir(
            base=artifacts_base, project_id=str(conversation.project_id),
            project_name=conversation.project.name, creator=conversation.created_by,
        )),
    )

    published = {}

    async def fake_autopublish(base, scope, *, touched, **kwargs):
        published["touched"] = set(touched)
        return set(touched)

    monkeypatch.setattr(
        "cowork.services.artifact_autopublish.autopublish_project_artifacts",
        fake_autopublish,
    )
    conv_id = uuid4()

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        _artifact(artifacts_base, "mine", conversation_id=conv_id)
        _artifact(artifacts_base, "sibling", conversation_id=uuid4())
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=conv_id, input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    assert published["touched"] == {"mine"}
    cards = [e for e in saved["events"] if e.get("type") == "response.artifact_created"]
    assert [c["artifact"]["slug"] for c in cards] == ["mine"]


@pytest.mark.asyncio
async def test_produce_remote_does_not_card_a_failed_turn(monkeypatch, tmp_path):
    """A failed turn still INDEXES what the worker wrote, but must not publish
    or card it, matching the in-process path, where the next turn in the
    project reconciles instead."""
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    project_dir = tmp_path / "proj"
    artifacts_base = project_dir / ".anton" / "artifacts"
    artifacts_base.mkdir(parents=True)
    conversation = _conversation_at(project_dir)
    monkeypatch.setattr(
        responses_mod.ResponsesHandler, "_remote_artifacts_context",
        staticmethod(lambda session, conv_id: _RemoteArtifactsDir(
            base=artifacts_base, project_id=str(conversation.project_id),
            project_name=conversation.project.name, creator=conversation.created_by,
        )),
    )

    # Patched on the source module, not on responses_mod: the producer imports
    # these names inside the generator, at call time.
    from cowork.services import task_objects

    indexed = {}
    diff = task_objects.turn_artifact_changes

    def spy_diff(**kwargs):
        indexed["completed_cleanly"] = kwargs["completed_cleanly"]
        indexed["on_the_event_loop"] = on_the_event_loop()
        return diff(**kwargs)

    def spy_index(session, **kwargs):
        indexed["slugs"] = kwargs["slugs"]

    monkeypatch.setattr(task_objects, "turn_artifact_changes", spy_diff)
    monkeypatch.setattr(task_objects, "record_new_artifacts", spy_index)

    async def fake_autopublish(*args, **kwargs):
        raise AssertionError("a failed turn must not publish")

    monkeypatch.setattr(
        "cowork.services.artifact_autopublish.autopublish_project_artifacts",
        fake_autopublish,
    )

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        _artifact(artifacts_base, "half-written")
        yield "turn_failed", {"error": "boom", "code": "anton_error", "message": "failed"}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    # The diff waits on artifact locks and parses journals: off the loop.
    assert indexed == {"completed_cleanly": False, "on_the_event_loop": False, "slugs": ["half-written"]}
    assert not [e for e in saved["events"] if e.get("type") == "response.artifact_created"]


@pytest.mark.asyncio
async def test_produce_remote_records_the_ids_of_the_folders_a_turn_made(monkeypatch, tmp_path):
    """The turn end passes each new folder's id, read with the turn's diff,
    to the record, so checking the id against its row needs no file store
    call of its own."""
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    project_dir = tmp_path / "proj"
    artifacts_base = project_dir / ".anton" / "artifacts"
    artifacts_base.mkdir(parents=True)
    conversation = _conversation_at(project_dir)
    monkeypatch.setattr(
        responses_mod.ResponsesHandler, "_remote_artifacts_context",
        staticmethod(lambda session, conv_id: _RemoteArtifactsDir(
            base=artifacts_base, project_id=str(conversation.project_id),
            project_name=conversation.project.name, creator=conversation.created_by,
        )),
    )

    from cowork.services import task_objects

    recorded = {}
    monkeypatch.setattr(task_objects, "record_new_artifacts", lambda session, **kwargs: recorded.update(kwargs))

    async def fake_autopublish(*args, **kwargs):
        raise AssertionError("a failed turn must not publish")

    monkeypatch.setattr(
        "cowork.services.artifact_autopublish.autopublish_project_artifacts",
        fake_autopublish,
    )
    artifact_id = uuid4().hex

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        folder = _artifact(artifacts_base, "half-written")
        metadata = json.loads((folder / "metadata.json").read_text())
        (folder / "metadata.json").write_text(json.dumps({**metadata, "id": artifact_id}))
        yield "turn_failed", {"error": "boom", "code": "anton_error", "message": "failed"}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    assert recorded["slugs"] == ["half-written"]
    assert recorded["artifact_ids"] == {"half-written": artifact_id}


def _artifacts_context_at(monkeypatch, artifacts_base):
    conversation = _conversation_at(artifacts_base.parent.parent)
    monkeypatch.setattr(
        responses_mod.ResponsesHandler, "_remote_artifacts_context",
        staticmethod(lambda session, conv_id: _RemoteArtifactsDir(
            base=artifacts_base, project_id=str(conversation.project_id),
            project_name=conversation.project.name, creator=conversation.created_by,
        )),
    )
    return conversation


@pytest.mark.asyncio
async def test_a_remote_artifact_record_that_fails_logs_the_unrecorded_slugs_as_an_error(
    monkeypatch, tmp_path, caplog, owned_logger,
):
    """The unit that records the folders a remote turn created finds no
    connection. In org mode no later turn records them, so the failure is
    logged as an error that names each folder."""
    from cowork.db.units import DatabaseBusy
    from cowork.services import task_objects

    busy_text = "no database connection freed within POOL_TIMEOUT"
    handler = _remote_handler(monkeypatch, {})
    artifacts_base = tmp_path / "proj" / ".anton" / "artifacts"
    artifacts_base.mkdir(parents=True)
    project_id = _artifacts_context_at(monkeypatch, artifacts_base).project_id
    _no_workspace_or_memory_units(monkeypatch)

    def no_connection(session, **kwargs):
        raise DatabaseBusy(busy_text)

    monkeypatch.setattr(task_objects, "record_new_artifacts", no_connection)

    async def no_publish(*args, **kwargs):
        return []

    monkeypatch.setattr(task_objects, "publish_and_card_turn_artifacts", no_publish)
    conv_id = uuid4()

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        _artifact(artifacts_base, "sales-report", conversation_id=conv_id)
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    logged = owned_logger(responses_mod.logger.name)

    with caplog.at_level(logging.WARNING, logger=responses_mod.logger.name):
        await handler._produce_remote(
            conv_id=conv_id, input_text="hi", original_content="hi",
            model="anton", harness_id="anton", buffer=_RecBuffer(),
        )

    errors = [
        r for r in caplog.records
        if r.name == responses_mod.logger.name and r.levelno == logging.ERROR
    ]
    assert len(errors) == 1, [r.getMessage() for r in errors]
    # The database filter replaces the message; the slugs and ids travel as
    # record attributes, which the console line renders.
    record = errors[0]
    assert record.getMessage().startswith(
        "Database operation failed: error_type=DatabaseBusy sqlstate=unknown site=responses.record:"
    )
    assert (record.project_id, record.conversation_id, record.artifact_slugs) == (
        str(project_id), str(conv_id), ("sales-report",),
    )
    assert record.exc_info is None
    assert busy_text not in repr(record.__dict__)
    [line] = [line for line in logged.output().splitlines() if "Database operation failed" in line]
    assert_log_fields(line, project_id=str(project_id), conversation_id=str(conv_id), artifact_slugs=["sales-report"])
    assert busy_text not in logged.output()


@pytest.mark.asyncio
@pytest.mark.parametrize("lost", ["created_nothing", "check_after_the_created_rows"])
async def test_a_record_of_a_remote_turn_that_lost_only_the_listed_check_says_so(
    monkeypatch, tmp_path, caplog, owned_logger, lost,
):
    """The pod sent no list, so the record's unit also checks the folders
    the diff listed. Either the turn created nothing, so the unit's failure
    lost only that check, or it created a folder and record_new_artifacts
    raised at the check, once that folder's rows were written
    (ListedLocationsUnchecked), which a failed hold of the root or a failed
    write of the sort times raises too. The line names the check, the hold
    and the sort times, not created folders gone unrecorded."""
    from cowork.services import task_objects

    handler = _remote_handler(monkeypatch, {})
    artifacts_base = tmp_path / "proj" / ".anton" / "artifacts"
    artifacts_base.mkdir(parents=True)
    _artifacts_context_at(monkeypatch, artifacts_base)
    _no_workspace_or_memory_units(monkeypatch)
    created = [] if lost == "created_nothing" else ["report"]
    monkeypatch.setattr(
        task_objects, "turn_artifact_changes",
        lambda **_: task_objects.ArtifactChanges(
            created=created, touched=set(created),
            listed_ids=ListedIds(ids={"brief": "id-of-brief"}, unreadable=frozenset()),
        ),
    )
    error = (
        RuntimeError("the listed folders could not be checked")
        if lost == "created_nothing"
        else task_objects.ListedLocationsUnchecked()
    )

    def failing_record(session, **kwargs):
        raise error

    monkeypatch.setattr(task_objects, "record_new_artifacts", failing_record)

    async def no_publish(*args, **kwargs):
        return []

    monkeypatch.setattr(task_objects, "publish_and_card_turn_artifacts", no_publish)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    owned_logger(responses_mod.logger.name)

    with caplog.at_level(logging.WARNING, logger=responses_mod.logger.name):
        await handler._produce_remote(
            conv_id=uuid4(), input_text="hi", original_content="hi",
            model="anton", harness_id="anton", buffer=_RecBuffer(),
        )

    errors = [
        r for r in caplog.records
        if r.name == responses_mod.logger.name and r.levelno == logging.ERROR
    ]
    assert [r.getMessage() for r in errors] == [
        "[responses] could not check the locations of the artifacts a remote turn found,"
        " or record the folder that holds them or their sort times",
    ]
    assert errors[0].exc_info[1] is error


@pytest.mark.asyncio
async def test_a_stop_during_publish_records_the_turns_artifacts_once(monkeypatch, tmp_path):
    """The pod finished cleanly and left two new folders: one whose
    provenance names this conversation, and one with none yet, a sibling
    turn's half-written work. A Stop lands while the turn publishes. The
    turn recorded its own folder before publishing, so the Stop records
    nothing again, and the sibling's folder is never claimed."""
    import asyncio

    from cowork.services import task_objects

    handler = _remote_handler(monkeypatch, {})
    artifacts_base = tmp_path / "proj" / ".anton" / "artifacts"
    artifacts_base.mkdir(parents=True)
    _artifacts_context_at(monkeypatch, artifacts_base)
    _no_workspace_or_memory_units(monkeypatch)
    recorded = []
    monkeypatch.setattr(
        task_objects, "record_new_artifacts", lambda session, **kwargs: recorded.append(kwargs["slugs"]),
    )
    publishing = asyncio.Event()

    async def publish_until_stopped(*args, **kwargs):
        publishing.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(task_objects, "publish_and_card_turn_artifacts", publish_until_stopped)
    conv_id = uuid4()

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        _artifact(artifacts_base, "mine", conversation_id=conv_id)
        _artifact(artifacts_base, "sibling")
        yield "turn_delta", {"text": "done"}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    buffer = _RecBuffer()
    task = asyncio.create_task(handler._produce_remote(
        conv_id=conv_id, input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
    ))
    await asyncio.wait_for(publishing.wait(), timeout=5)
    task.cancel()
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=5)

    assert recorded == [["mine"]]
    assert buffer.frames[-1] == "CLOSE:cancelled"


@pytest.mark.asyncio
async def test_produce_remote_claims_an_unattributed_artifact_of_a_failed_turn(monkeypatch, tmp_path):
    """ENG-2961 R1: anton writes metadata.json with empty provenance first and
    appends the turn's entry right after, so a turn cut short in between leaves
    a folder with no provenance. On a non-clean exit that folder is still this
    turn's; one naming another conversation is still dropped."""
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    project_dir = tmp_path / "proj"
    artifacts_base = project_dir / ".anton" / "artifacts"
    artifacts_base.mkdir(parents=True)
    conversation = _conversation_at(project_dir)
    monkeypatch.setattr(
        responses_mod.ResponsesHandler, "_remote_artifacts_context",
        staticmethod(lambda session, conv_id: _RemoteArtifactsDir(
            base=artifacts_base, project_id=str(conversation.project_id),
            project_name=conversation.project.name, creator=conversation.created_by,
        )),
    )

    from cowork.services import task_objects

    # The provenance filter runs in `turn_artifact_changes`; what it kept is
    # what reaches the index step.
    indexed = {"new": set()}

    def spy_index_new(
        session, *, conversation_id, project_id, slugs, creator, artifact_ids=None, listed_ids=None, sort_times=None,
        untimed=(),
    ):
        indexed["new"] = set(slugs)

    monkeypatch.setattr(task_objects, "record_new_artifacts", spy_index_new)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        _artifact(artifacts_base, "half-written")
        _artifact(artifacts_base, "sibling", conversation_id=uuid4())
        yield "turn_failed", {"error": "boom", "code": "anton_error", "message": "failed"}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    assert indexed["new"] == {"half-written"}


@pytest.mark.asyncio
async def test_produce_remote_drops_an_unattributed_artifact_of_a_clean_turn(monkeypatch, tmp_path):
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    project_dir = tmp_path / "proj"
    artifacts_base = project_dir / ".anton" / "artifacts"
    artifacts_base.mkdir(parents=True)
    conversation = _conversation_at(project_dir)
    monkeypatch.setattr(
        responses_mod.ResponsesHandler, "_remote_artifacts_context",
        staticmethod(lambda session, conv_id: _RemoteArtifactsDir(
            base=artifacts_base, project_id=str(conversation.project_id),
            project_name=conversation.project.name, creator=conversation.created_by,
        )),
    )

    from cowork.services import task_objects

    # The provenance filter runs in `turn_artifact_changes`; what it kept is
    # what reaches the index step.
    indexed = {"new": set()}

    def spy_index_new(
        session, *, conversation_id, project_id, slugs, creator, artifact_ids=None, listed_ids=None, sort_times=None,
        untimed=(),
    ):
        indexed["new"] = set(slugs)

    monkeypatch.setattr(task_objects, "record_new_artifacts", spy_index_new)

    async def fake_autopublish(base, scope, *, touched, **kwargs):
        return set(touched)

    monkeypatch.setattr(
        "cowork.services.artifact_autopublish.autopublish_project_artifacts",
        fake_autopublish,
    )

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        _artifact(artifacts_base, "handmade")
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    assert indexed["new"] == set()


# ── turn history ─────────────────────────────────────────────────────────────

_TOOL_ROWS = [
    {"role": "assistant", "content": [
        {"type": "tool_use", "id": "t1", "name": "scratchpad", "input": {"code": "1"}}]},
    {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": "1"}]},
]


@pytest.mark.parametrize("workspace_mode", [None, "ephemeral", "persistent"])
@pytest.mark.parametrize("failed", [False, True])
async def test_execution_only_turn_never_indexes_or_publishes_saved_artifacts(monkeypatch, workspace_mode, failed):
    from unittest.mock import AsyncMock, Mock
    from cowork.services import task_objects

    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    monkeypatch.setattr(ResponsesHandler, "_remote_memory", staticmethod(lambda *_: None))
    monkeypatch.setattr(ResponsesHandler, "_remote_artifacts_context", staticmethod(lambda *_: _RemoteArtifactsDir(
        base=Path("/project/artifacts"), project_id="project", project_name="Project", creator=None,
    )))
    monkeypatch.setattr(task_objects, "snapshot_artifact_state", lambda *_: (set(), {}))
    index = Mock(return_value=task_objects.ArtifactChanges(created=[], touched=set()))
    publish = AsyncMock(return_value=[])
    monkeypatch.setattr(task_objects, "turn_artifact_changes", index)
    monkeypatch.setattr(task_objects, "publish_and_card_turn_artifacts", publish)

    async def replies(**kwargs):
        if workspace_mode is not None:
            yield "progress", {"phase": "workspace_authorized", "workspace_mode": workspace_mode}
        yield "turn_delta", {"text": "model still runs"}
        yield ("turn_failed" if failed else "turn_completed"), {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", replies)
    await handler._produce_remote(
        conv_id=uuid4(), input_text="run", original_content="run", model="m",
        harness_id="anton", buffer=_FakeBuffer(),
    )
    assert saved["assistant"] == "model still runs"
    assert index.call_count == int(workspace_mode == "persistent")
    assert publish.await_count == int(workspace_mode == "persistent" and not failed)


@pytest.mark.asyncio
async def test_produce_remote_persists_the_pods_tool_rows(monkeypatch):
    """The whole point of ENG-1808: a cloud turn's tool calls must reach the
    messages table, so the NEXT turn's replayed history contains them."""
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_delta", {"text": "done"}
        yield "turn_history", {"rows": _TOOL_ROWS}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    assert saved["assistant"] == "done"
    assert saved["tool_rows"] == _TOOL_ROWS


@pytest.mark.asyncio
async def test_produce_remote_sanitizes_the_pods_tool_rows(monkeypatch):
    """Rows cross a trust boundary; a set that cannot pair is dropped whole and
    the turn degrades to text-only rather than poisoning later turns."""
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_delta", {"text": "done"}
        # tool_use with no matching tool_result
        yield "turn_history", {"rows": [_TOOL_ROWS[0]]}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    assert saved["assistant"] == "done"
    assert not saved["tool_rows"]


@pytest.mark.asyncio
async def test_a_failed_turn_persists_no_tool_rows(monkeypatch):
    """Rows arrive BEFORE the terminal event, so a turn can carry rows and then
    fail. persist() runs on failure too, so the clean flag is what keeps a
    failed turn text-only — matching the in-process path, where the harness
    guards simply never hand rows over on error."""
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_delta", {"text": "partial"}
        yield "turn_history", {"rows": _TOOL_ROWS}
        yield "turn_failed", {"error": "RuntimeError: boom",
                              "code": "anton_error",
                              "message": "An unexpected error occurred."}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    assert saved["assistant"] == "partial"
    assert saved["tool_rows"] == []


@pytest.mark.asyncio
async def test_a_second_history_frame_replaces_rather_than_appends(monkeypatch):
    """The pod emits one frame per turn; a duplicate must not double the rows."""
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_history", {"rows": _TOOL_ROWS}
        yield "turn_history", {"rows": _TOOL_ROWS}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    assert saved["tool_rows"] == _TOOL_ROWS


@pytest.mark.asyncio
async def test_a_forced_continuation_persists_only_the_replacement(monkeypatch):
    """The pod's continuation boundary must reach persistence, not just the live
    stream: the reloaded conversation has to show what the user saw."""
    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    monkeypatch.setattr(ResponsesHandler, "_remote_memory", staticmethod(lambda session, conv_id, project_path: {}))

    async def fake_replies(**kwargs):
        yield "turn_delta", {"text": "SUPERSEDED"}
        yield "turn_step", {
            "step": "progress",
            "phase": "continuation",
            "message": "Task incomplete — continuing (1/3)...",
        }
        yield "turn_delta", {"text": "REPLACEMENT"}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_FakeBuffer(),
    )

    assert saved["assistant"] == "REPLACEMENT"


# ── The persisted assistant message id rides the completion frame ──

def _remote_handler_with_message_id(monkeypatch, saved, *, assistant_message_id):
    """Same DB-layer fake as _remote_handler, but save_assistant_turn returns
    a real (fake) Message so the completion-frame wiring can be asserted —
    _remote_handler's own fake returns None, which every other test in this
    file relies on NOT mattering."""
    handler = _handler()
    handler.principal = object()
    monkeypatch.setattr(ResponsesHandler, "_remote_seed_history", staticmethod(lambda session, conv_id: ([], None)))
    monkeypatch.setattr(ResponsesHandler, "_remote_memory_target", staticmethod(_writable_memory_target))

    class FakeConversationService:
        def __init__(self, session):
            pass

        def get_conversation(self, conv_id):
            # In no project, so staging copies no project files.
            return SimpleNamespace(project=None)

        def save_user_message(self, conv_id, content, created_at=None, *, pending=False):
            saved["user"] = content
            return SimpleNamespace(id=uuid4())

        def clear_pending(self, conv_id, *, message_id=None):
            return True

        def save_assistant_turn(self, conv_id, text, events, harness=None, tool_rows=None):
            saved["assistant"] = text
            saved["events"] = events
            if assistant_message_id is None:
                return None
            return SimpleNamespace(id=assistant_message_id)

    monkeypatch.setattr(responses_mod, "ConversationService", FakeConversationService)
    monkeypatch.setattr(responses_mod, "run_db", inline_run_db(_FakeUnitSession()))
    # The skills block's unit, on the file store's threads.
    monkeypatch.setattr(responses_mod, "run_efs_unit", inline_run_db(_FakeUnitSession()))
    monkeypatch.setattr(responses_mod, "read_earlier_answers", _no_earlier_answers)
    monkeypatch.setattr(responses_mod, "scope_from_principal", lambda p: _FakeScope())
    return handler


def _payload(frame):
    return json.loads(frame.split("data: ", 1)[1])


class _RecordingBuffer:
    def __init__(self):
        self.frames: list[str] = []
        self.is_closed = False

    async def append(self, kind, record):
        self.frames.append(record["sse"])

    async def close(self, reason):
        self.frames.append(f"CLOSE:{reason}")
        self.is_closed = True


@pytest.mark.asyncio
async def test_produce_remote_completed_frame_carries_the_assistant_message_id(monkeypatch):
    saved = {}
    real_id = uuid4()
    handler = _remote_handler_with_message_id(monkeypatch, saved, assistant_message_id=real_id)

    async def fake_replies(**kwargs):
        yield "turn_delta", {"text": "hello"}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    buffer = _RecordingBuffer()
    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
    )

    completed = [f for f in buffer.frames if f.startswith("event: response.completed")]
    assert len(completed) == 1
    assert _payload(completed[0])["assistant_message_id"] == str(real_id)
    assert saved["assistant"] == "hello"


@pytest.mark.asyncio
async def test_produce_remote_failed_frame_carries_the_id_when_something_persisted(monkeypatch):
    saved = {}
    real_id = uuid4()
    handler = _remote_handler_with_message_id(monkeypatch, saved, assistant_message_id=real_id)

    async def fake_replies(**kwargs):
        yield "turn_delta", {"text": "partial"}
        yield "turn_failed", {"error": "boom", "code": "anton_error", "message": "An unexpected error occurred."}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    buffer = _RecordingBuffer()
    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
        turn_llm={"correlation_id": "corr-1"},
    )

    failed = [f for f in buffer.frames if f.startswith("event: response.failed")]
    assert len(failed) == 1
    payload = _payload(failed[0])
    assert payload["assistant_message_id"] == str(real_id)
    # The failure event persisted alongside it does NOT carry the id (same
    # convention as request_id/code) — only the live wire frame does.
    assert "assistant_message_id" not in saved["events"][-1]


@pytest.mark.asyncio
async def test_produce_remote_completed_frame_omits_the_id_when_nothing_persisted(monkeypatch):
    """An empty turn (save_assistant_turn's own early-return) must not crash
    the frame-injection path, and must OMIT the field, not send it as null."""
    saved = {}
    handler = _remote_handler_with_message_id(monkeypatch, saved, assistant_message_id=None)

    async def fake_replies(**kwargs):
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)

    buffer = _RecordingBuffer()
    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
    )

    completed = [f for f in buffer.frames if f.startswith("event: response.completed")]
    assert len(completed) == 1
    assert "assistant_message_id" not in _payload(completed[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("flag,expected", [(None, True), ("false", False)])
async def test_produce_remote_marks_the_turn_interactive_per_setting(monkeypatch, flag, expected):
    from cowork.common.settings.app_settings import get_app_settings

    if flag is None:
        monkeypatch.delenv("COWORK_ASK_USER_ENABLED", raising=False)
    else:
        monkeypatch.setenv("COWORK_ASK_USER_ENABLED", flag)
    get_app_settings.cache_clear()
    saved, captured = {}, {}
    handler = _remote_handler(monkeypatch, saved)

    async def fake_replies(**kwargs):
        captured.update(kwargs)
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    try:
        await handler._produce_remote(
            conv_id=uuid4(), input_text="hi", original_content="hi",
            model="anton", harness_id="anton", buffer=_RecBuffer(),
        )
    finally:
        get_app_settings.cache_clear()
    assert captured["interactive"] is expected


@pytest.mark.asyncio
async def test_produce_remote_stays_noninteractive_when_the_handler_is_built_that_way(monkeypatch):
    """A scheduled/cron turn (cowork/scheduler.py) builds the handler with
    interactive=False because nobody is watching to answer an ask_user card —
    that must hold even when the account has ask_user_enabled on."""
    from cowork.common.settings.app_settings import get_app_settings

    monkeypatch.setenv("COWORK_ASK_USER_ENABLED", "true")
    get_app_settings.cache_clear()
    saved, captured = {}, {}
    handler = _remote_handler(monkeypatch, saved)
    handler.interactive = False

    async def fake_replies(**kwargs):
        captured.update(kwargs)
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    try:
        await handler._produce_remote(
            conv_id=uuid4(), input_text="hi", original_content="hi",
            model="anton", harness_id="anton", buffer=_RecBuffer(),
        )
    finally:
        get_app_settings.cache_clear()
    assert captured["interactive"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("ask_user_flag,interactive", [("false", True), ("true", False)])
async def test_produce_remote_always_renders_tool_messages(monkeypatch, ask_user_flag, interactive):
    """The UI renders a tool's message whether or not it can answer
    questions: neither the ask_user kill switch nor a scheduled turn
    (interactive=False) may turn the brief back into a relayed summary."""
    from cowork.common.settings.app_settings import get_app_settings

    monkeypatch.setenv("COWORK_ASK_USER_ENABLED", ask_user_flag)
    get_app_settings.cache_clear()
    saved, captured = {}, {}
    handler = _remote_handler(monkeypatch, saved)
    handler.interactive = interactive

    async def fake_replies(**kwargs):
        captured.update(kwargs)
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    try:
        await handler._produce_remote(
            conv_id=uuid4(), input_text="hi", original_content="hi",
            model="anton", harness_id="anton", buffer=_RecBuffer(),
        )
    finally:
        get_app_settings.cache_clear()
    assert captured["tool_messages"] is True


_ASK_STEP = {"step": "ask_user", "id": "ask:1", "prompt": "Which database?",
             "options": [{"value": "pg"}, {"value": "my"}], "select": "one",
             "allow_custom": True, "timeout_s": 300}


def _retirements(events):
    return [e for e in events if e.get("type") == "response.ask_user_answered"]


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["failed", "cancelled", "exception"])
async def test_produce_remote_retires_an_open_question(monkeypatch, ending):
    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    _fake_redis(monkeypatch, flag_set=False)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_step", _ASK_STEP
        if ending == "failed":
            yield "turn_failed", {"error": "RuntimeError: boom",
                                  "code": "anton_error", "message": "An unexpected error occurred."}
        elif ending == "cancelled":
            yield "turn_failed", {"error": "cancelled"}   # the controller's own cancel literal
        else:
            raise RuntimeError("reply loop broke")

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_RecBuffer(),
    )

    events = saved["events"]
    assert any(e.get("type") == "response.ask_user" for e in events)
    assert _retirements(events) == [{
        "type": "response.ask_user_answered", "question_id": "ask:1",
        "status": "cancelled", "values": [], "text": "",
    }]


@pytest.mark.asyncio
async def test_produce_remote_saves_the_ask_user_time_its_live_frame_carried(monkeypatch):
    """The app approves a held browser step for the person only when the
    card's `at_ms` comes after the approvals-off stamp, live and after a
    reload. A reload replays the record this turn's sink saved, so that record
    keeps the live frame's time: a later one would approve, after a reload, a
    card held before approvals went off. The clock ticks a second on every
    read, so a second stamp can't land on the same value."""
    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    _fake_redis(monkeypatch, flag_set=False)
    seconds = itertools.count(1_000)
    monkeypatch.setattr(event_clock, "time", SimpleNamespace(time=lambda: float(next(seconds))))

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_step", _ASK_STEP
        yield "turn_step", {"step": "ask_user_answered", "id": "ask:1", "status": "answered",
                            "values": ["pg"], "text": "", "answer_id": "a1"}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    buffer = _RecBuffer()
    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
    )

    assert buffer.frames[-1] == "CLOSE:completed"
    live = next(json.loads(f.split("data: ", 1)[1]) for f in buffer.frames
                if f.startswith("event: response.ask_user\n"))
    stored = next(e for e in saved["events"] if e.get("type") == "response.ask_user")
    assert stored["at_ms"] == live["at_ms"]


@pytest.mark.asyncio
async def test_produce_remote_does_not_retire_an_answered_question(monkeypatch):
    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    _fake_redis(monkeypatch, flag_set=False)

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_step", _ASK_STEP
        yield "turn_step", {"step": "ask_user_answered", "id": "ask:1", "status": "answered",
                            "values": ["pg"], "text": "", "answer_id": "a1"}
        yield "turn_failed", {"error": "RuntimeError: boom",
                              "code": "anton_error", "message": "An unexpected error occurred."}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_RecBuffer(),
    )
    assert [e["status"] for e in _retirements(saved["events"])] == ["answered"]


# ── Cloud keep-alive while a model call is quiet ──────────────────────
# The pod sends a model_wait progress line every 20 s while anton waits on a
# quiet model call. Each one must reach the buffer, so the watchdog and the
# Redis tail both see a live turn, and none may be saved into the turn's
# events, since a reload has nothing to show for them. Timings are shrunk so
# the turn outlives both bounds many times over.


@pytest.fixture
def _shrunk_redis_bounds(monkeypatch):
    import sys

    import fakeredis.aioredis

    from cowork.streaming import buffer as buffer_mod
    from cowork.streaming.buffer import RedisStreamBuffer
    from cowork.streaming.registry import registry

    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(buffer_mod, "get_redis", lambda: client)
    monkeypatch.setattr(buffer_mod, "REDIS_TAIL_IDLE_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(RedisStreamBuffer, "_BLOCK_MS", 50)
    registry_module = sys.modules["cowork.streaming.registry"]
    monkeypatch.setattr(registry_module, "_IDLE_POLL_SECONDS", 0.01)
    monkeypatch.setattr(registry_module, "_MAX_TURN_IDLE_SECONDS", 0.3)
    monkeypatch.setenv("COWORK_TURN_BACKEND", "remote")
    registry.reset()
    yield
    registry.reset()


async def _collect_frames(stream):
    return [frame async for frame in stream]


@pytest.mark.asyncio
async def test_a_quiet_model_call_on_the_pod_keeps_a_redis_turn_alive(
    monkeypatch, caplog, _shrunk_redis_bounds,
):
    from cowork.handlers.responses import sse_from_buffer
    from cowork.streaming.buffer import RedisStreamBuffer
    from cowork.streaming.registry import registry

    import sys

    from cowork.streaming import buffer as buffer_mod

    # Ticks spaced past the formatter's PROGRESS_THROTTLE, as the pod's 20 s
    # gate spaces them in production, so a regression shows on what this PR
    # changes (saved, labelled with the raw phase) rather than on a cadence
    # no pod sends. The bounds sit above the spacing and well under the
    # silence.
    monkeypatch.setattr(buffer_mod, "REDIS_TAIL_IDLE_TIMEOUT_SECONDS", 1.0)
    monkeypatch.setattr(sys.modules["cowork.streaming.registry"], "_MAX_TURN_IDLE_SECONDS", 1.0)
    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    ticks = 7

    async def replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        # 2.45 s with nothing but keep-alives: more than twice the tail and
        # watchdog bounds.
        for i in range(ticks):
            await asyncio.sleep(0.35)
            yield "turn_step", {
                "step": "progress", "phase": "model_wait",
                "message": f"Waiting for the model ({i}s)", "eta_seconds": float(i),
                "id": None, "ok": None,
            }
        yield "turn_delta", {"text": "done"}
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", replies)
    conv_id = str(uuid4())
    buffer = RedisStreamBuffer(conversation_id=conv_id, turn_id=0)
    lifecycle = TurnLifecycle()
    caplog.set_level(logging.WARNING)

    handle = await registry.start(
        conversation_id=conv_id, turn_id=0, open_buffer=opens(buffer), lifecycle=lifecycle,
        produce=lambda buffer: handler._produce_remote(
            conv_id=conv_id, input_text="hi", original_content="hi", model="anton",
            harness_id="anton", buffer=buffer, lifecycle=lifecycle,
        ),
    )
    # Another replica's reader, as the web tier tails a cloud turn.
    reader = RedisStreamBuffer(conversation_id=conv_id, turn_id=0)
    frames = await asyncio.wait_for(
        _collect_frames(sse_from_buffer(reader)), timeout=10,
    )
    await asyncio.wait_for(handle.task, timeout=5)

    assert lifecycle.timed_out is False
    assert frames[-1].startswith("event: response.completed\n")
    assert saved["assistant"] == "done"
    waits = [f for f in frames if '"phase": "model_wait"' in f]
    assert len(waits) == ticks
    assert all('"content": "Still working: Waiting for the model' in f for f in waits)
    assert not [e for e in saved["events"] if e.get("phase") == "model_wait"]
    # No warning from the Redis tail, and none anywhere about going quiet.
    assert not [
        r for r in caplog.records
        if (r.name == "cowork.streaming.buffer" and r.levelno >= logging.WARNING)
        or "went quiet" in r.getMessage()
    ]


@pytest.mark.asyncio
async def test_a_pod_model_call_timeout_saves_its_own_code_and_request_id(monkeypatch):
    from cowork.handlers.turn_errors import remote_turn_error

    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    wire_error = "ModelCallTimeoutError: The model sent no output for 10 minutes, so the call was stopped."

    async def replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_delta", {"text": "partial"}
        # Classified the way stream_remote_replies classifies every turn_failed.
        code, message = remote_turn_error(wire_error)
        yield "turn_failed", {"error": wire_error, "code": code, "message": message}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", replies)
    buffer = _RecBuffer()

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi", model="anton",
        harness_id="anton", buffer=buffer, turn_llm={"correlation_id": "corr-deadline"},
    )

    assert buffer.frames[-1] == "CLOSE:error"
    failed = saved["events"][-1]
    assert failed["type"] == "response.failed"
    assert failed["code"] == "model_timeout"
    assert failed["error"] == "The model sent no output for 10 minutes, so the call was stopped."
    assert failed["request_id"] == "corr-deadline"


_TURN_CONNECTOR_REPLY = json.loads(
    (Path(__file__).parent / "fixtures" / "turn_connector_reply.json").read_text()
)


def _anton_connector_entries() -> list[dict]:
    """The pod's drafts as anton's real tool and drain produce them."""
    box = ConnectorDraftBox()
    asyncio.run(connector_draft_tool(box).handler(None, {
        "connector_id": "acme_crm", "label": "Acme CRM",
        "description": "Contacts and deals in Acme CRM.", "category": "CRM",
        "help_url": "https://docs.acme.example/api-keys",
        "usage_notes": "Base URL https://api.acme.example/v2. Send the key as Authorization: Bearer <api_key>.",
        "fields": [{"name": "api_key", "label": "API key", "help": "Settings, then API."},
                   {"name": "region", "label": "Region", "secret": False, "placeholder": "eu"}],
        "auth": {"type": "header", "headers": {"Authorization": "Bearer {api_key}", "X-Region": "{region}"}},
        "check": {"path": "/v2/me"},
    }))
    return drain_pending_connectors(SimpleNamespace(_connector_drafts=box))


def test_the_turn_connector_fixture_is_what_the_pod_sends():
    assert _TURN_CONNECTOR_REPLY["data"]["entries"] == _anton_connector_entries()


async def _connector_frames(monkeypatch, *replies) -> tuple[list[str], dict]:
    """Run a remote turn whose pod sends ``replies``; return its SSE frames and saved rows."""
    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    handler._remote_memory = lambda session, conv_id: None
    stored = []
    monkeypatch.setattr(CustomConnectorService, "save_member_draft", lambda self, d: stored.append(d))
    saved["stored_connectors"] = stored

    async def fake_replies(**kwargs):
        saved["connector_drafts_requested"] = kwargs.get("connector_drafts")
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        yield "turn_delta", {"text": "Built it."}
        for reply in replies:
            yield reply
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    frames = []

    class RecBuffer:
        async def append(self, kind, record):
            frames.append(record["sse"])

        async def close(self, reason):
            frames.append(f"CLOSE:{reason}")

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=RecBuffer(),
    )
    return frames, saved


def _payloads(frames, event):
    return [json.loads(f.split("data: ", 1)[1]) for f in frames if f.startswith(f"event: {event}\n")]


@pytest.mark.asyncio
async def test_a_connector_draft_from_the_pod_becomes_a_card_and_is_not_stored(monkeypatch):
    frames, saved = await _connector_frames(
        monkeypatch, (_TURN_CONNECTOR_REPLY["kind"], _TURN_CONNECTOR_REPLY["data"]),
    )

    [card] = _payloads(frames, "response.connector_drafted")
    assert card["connector"] == _TURN_CONNECTOR_REPLY["data"]["entries"][0]
    assert any(e.get("type") == "response.connector_drafted" for e in saved["events"])
    assert saved["stored_connectors"] == []
    assert saved["connector_drafts_requested"] is True
    assert frames[-1] == "CLOSE:completed"


@pytest.mark.asyncio
async def test_a_reply_shows_at_most_three_cards_and_says_so(monkeypatch):
    entry = _TURN_CONNECTOR_REPLY["data"]["entries"][0]
    entries = [{**entry, "connector_id": f"acme_{i}"} for i in range(5)]

    frames, _ = await _connector_frames(monkeypatch, ("turn_connector", {"entries": entries}))

    cards = _payloads(frames, "response.connector_drafted")
    assert [c["connector"]["connector_id"] for c in cards] == ["acme_0", "acme_1", "acme_2"]
    notices = [p for p in _payloads(frames, "response.in_progress") if p.get("phase") == "connector_draft_dropped"]
    assert [n["message"] for n in notices] == ["2 more connector template(s) from this turn were not shown."]


@pytest.mark.asyncio
async def test_a_refused_draft_is_a_notice_without_its_value(monkeypatch):
    entry = _TURN_CONNECTOR_REPLY["data"]["entries"][0]
    token = "ghp_" + "16C7e42F292c6912E7710c838347Ae178B4a"
    entries = [{**entry, "label": token}, {**entry, "connector_id": "postgres"}, {**entry, "extra": 1}]

    frames, _ = await _connector_frames(monkeypatch, ("turn_connector", {"entries": entries}))

    # A built-in id is not refused: the template takes its own id.
    assert [c["connector"]["connector_id"] for c in _payloads(frames, "response.connector_drafted")] == [
        "postgres_custom",
    ]
    notices = [p["message"] for p in _payloads(frames, "response.in_progress")
               if p.get("phase") == "connector_draft_dropped"]
    assert len(notices) == 2
    assert "label" in notices[0] and "not allowed" in notices[1]
    assert not any(token in f for f in frames)
    assert frames[-1] == "CLOSE:completed"


@pytest.mark.asyncio
async def test_a_draft_from_a_pod_without_auth_is_a_notice_not_a_card(monkeypatch):
    entry = _TURN_CONNECTOR_REPLY["data"]["entries"][0]
    older = {key: value for key, value in entry.items() if key != "auth"}

    frames, _ = await _connector_frames(monkeypatch, ("turn_connector", {"entries": [older]}))

    assert _payloads(frames, "response.connector_drafted") == []
    notices = [p["message"] for p in _payloads(frames, "response.in_progress")
               if p.get("phase") == "connector_draft_dropped"]
    assert len(notices) == 1 and "auth" in notices[0]


class _QueueRedis:
    """Records queued jobs and answers each with its own terminal reply."""

    def __init__(self):
        self.jobs: list[dict] = []
        self._replies: list[dict] = []

    async def sadd(self, *a): return 1
    async def hset(self, *a, **k): return 1
    async def expire(self, *a): return 1
    async def delete(self, *keys): return len(keys)
    async def xrevrange(self, *a, **k): return []
    def pipeline(self, transaction=True): return QueuedPipeline(self)

    async def xadd(self, stream, fields):
        job = json.loads(fields["payload"])
        self.jobs.append(job)
        for kind, data in (
            ("progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}),
            ("turn_completed", {}),
        ):
            self._replies.append({"payload": json.dumps(
                {"correlation_id": job["correlation_id"], "kind": kind, "data": data}
            )})
        return "1-0"

    async def xread(self, streams, count=None, block=None):
        if self._replies:
            return [[next(iter(streams)), [["9-0", self._replies.pop(0)]]]]
        await asyncio.sleep(0)
        return None


@pytest.mark.asyncio
async def test_the_selected_effort_reaches_the_queued_job_on_every_turn(monkeypatch):
    """Handler to the real producer: the job a turn enqueues carries the
    composer's effort, and a second turn on the conversation carries it again."""
    redis = _QueueRedis()
    monkeypatch.setattr(prod, "get_redis", lambda: redis)

    async def mint(**kw):
        return "fake_turn_key"

    async def no_connections(**kw):
        return []

    monkeypatch.setattr(prod, "mint_turn_key", mint)
    monkeypatch.setattr(prod, "mint_turn_key_details", turn_key_details_from(mint))
    monkeypatch.setattr(prod, "list_active_connections", no_connections)

    async def allowed(scope, permission):
        return True

    async def require(scope, permission):
        return None

    monkeypatch.setattr(prod, "require_product_permission", require)
    monkeypatch.setattr(prod.product_permissions, "has_product_permission", allowed)
    handler = _remote_handler(monkeypatch, {})
    conv_id = uuid4()
    for effort in ("high", "high", None):
        await handler._produce_remote(
            conv_id=conv_id, input_text="hi", original_content="hi", model="anton",
            harness_id="anton", buffer=_FakeBuffer(), reasoning_effort=effort,
        )
    efforts = [job["params"].get("reasoning_effort", "absent") for job in redis.jobs]
    assert efforts == ["high", "high", "absent"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("key_ttl", "time_limit_sent"), [(1200, None), (6000, 3600)])
async def test_the_gate_keys_lifetime_reaches_the_queued_job(monkeypatch, key_ttl, time_limit_sent):
    """Handler to the real producer with the routing gate's key: the job's
    time limit follows the lifetime auth gave that key, and nothing mints again."""
    from unittest.mock import AsyncMock

    monkeypatch.setenv("COWORK_TURN_TIME_LIMIT_SECONDS", "3600")
    redis = _QueueRedis()
    monkeypatch.setattr(prod, "get_redis", lambda: redis)
    monkeypatch.setattr(prod, "mint_turn_key_details", AsyncMock(side_effect=AssertionError("minted again")))

    async def no_connections(**kw):
        return []

    async def require(scope, permission):
        return None

    async def allowed(scope, permission):
        return True

    monkeypatch.setattr(prod, "list_active_connections", no_connections)
    monkeypatch.setattr(prod, "require_product_permission", require)
    monkeypatch.setattr(prod.product_permissions, "has_product_permission", allowed)
    handler = _remote_handler(monkeypatch, {})
    gate_key = {
        "correlation_id": "corr-gate",
        "llm": prod.TurnLlm(block={"provider": "minds-cloud", "api_key": "mdb_gate", "base_url": "http://gw/v1"},
                            turn_key_id=None, ttl_seconds=key_ttl),
    }

    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi", model="anton",
        harness_id="anton", buffer=_FakeBuffer(), turn_llm=gate_key,
    )

    [job] = redis.jobs
    assert job["params"]["llm"]["api_key"] == "mdb_gate"
    assert job["params"]["limits"].get("max_turn_seconds") == time_limit_sent


@pytest.mark.asyncio
async def test_a_remote_turns_artifact_bookkeeping_leaves_the_event_loop_free(monkeypatch, tmp_path):
    """The snapshot at turn start, and the diff and cards at turn end, read
    the shared file store. Each is made slow here, the diff behind a
    revision-lock wait too, and the loop keeps ticking through all of it."""
    import threading
    import time

    from cowork.services import task_objects
    from cowork.services.artifact_lock import artifact_lock

    slow = 1.0
    saved = {}
    handler = _remote_handler(monkeypatch, saved)
    _no_workspace_or_memory_units(monkeypatch)
    project_dir = tmp_path / "proj"
    artifacts_base = project_dir / ".anton" / "artifacts"
    artifacts_base.mkdir(parents=True)
    conversation = _conversation_at(project_dir)
    monkeypatch.setattr(
        responses_mod.ResponsesHandler, "_remote_artifacts_context",
        staticmethod(lambda session, conv_id: _RemoteArtifactsDir(
            base=artifacts_base, project_id=str(conversation.project_id),
            project_name=conversation.project.name, creator=conversation.created_by,
        )),
    )

    async def fake_autopublish(base, scope, *, touched, **kwargs):
        return set(touched)

    monkeypatch.setattr(
        "cowork.services.artifact_autopublish.autopublish_project_artifacts", fake_autopublish,
    )
    steps = []
    real_snapshot = task_objects.snapshot_artifact_state
    real_changes = task_objects.turn_artifact_changes
    real_cards = task_objects.cards_for_slugs

    def slow_snapshot(base):
        steps.append("snapshot")
        time.sleep(slow)
        return real_snapshot(base)

    def slow_changes(**kwargs):
        steps.append("diff")
        folder = artifacts_base / "sales-report"
        held = threading.Event()

        def another_writer():
            with artifact_lock(folder):
                held.set()
                time.sleep(0.5)

        writer = threading.Thread(target=another_writer)
        writer.start()
        held.wait(5)
        with artifact_lock(folder):  # spins until the other writer lets go
            time.sleep(slow)
        writer.join()
        return real_changes(**kwargs)

    def slow_cards(*args, **kwargs):
        steps.append("cards")
        time.sleep(slow)
        return real_cards(*args, **kwargs)

    monkeypatch.setattr(task_objects, "snapshot_artifact_state", slow_snapshot)
    monkeypatch.setattr(task_objects, "turn_artifact_changes", slow_changes)
    monkeypatch.setattr(task_objects, "cards_for_slugs", slow_cards)
    # A spy, since the fake unit session cannot run the record.
    recorded: list[list[str]] = []
    monkeypatch.setattr(
        task_objects, "record_new_artifacts", lambda session, **kwargs: recorded.append(kwargs["slugs"]),
    )
    conv_id = uuid4()

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        _artifact(artifacts_base, "sales-report", conversation_id=conv_id)
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    ticks = 0

    async def heartbeat():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    loop = asyncio.get_running_loop()
    beat = asyncio.create_task(heartbeat())
    started = loop.time()
    try:
        await handler._produce_remote(
            conv_id=conv_id, input_text="hi", original_content="hi",
            model="anton", harness_id="anton", buffer=_FakeBuffer(),
        )
    finally:
        beat.cancel()
    elapsed = loop.time() - started

    assert steps == ["snapshot", "diff", "cards"]
    assert recorded == [["sales-report"]]
    assert elapsed >= 3 * slow
    # A free loop ticks about 100 times a second here; a blocked one stops.
    assert ticks >= 50 * elapsed * 0.5, f"{ticks} ticks in {elapsed:.1f}s"
    cards = [e for e in saved["events"] if e.get("type") == "response.artifact_created"]
    assert [card["artifact"]["slug"] for card in cards] == ["sales-report"]


class _FileStoreSlots:
    """Every file store slot of the running event loop, taken by placeholders
    the way calls stuck on a stalled mount take them."""

    def __init__(self) -> None:
        from cowork.db import units

        self.limiter = units._efs_slots()
        self.holders = [object() for _ in range(units.db_session.settings.storage.efs_slots)]

    async def take(self) -> None:
        for holder in self.holders:
            await self.limiter.acquire_on_behalf_of(holder)

    async def until_someone_waits(self) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 5
        while self.limiter.statistics().tasks_waiting == 0:
            assert loop.time() < deadline, "nothing waited for a file store slot"
            await asyncio.sleep(0.01)

    def free(self) -> None:
        for holder in self.holders:
            if holder in self.limiter.statistics().borrowers:
                self.limiter.release_on_behalf_of(holder)


class _ArtifactTurn(NamedTuple):
    """A remote turn whose pod creates one artifact, "mine", and finishes
    cleanly. ``recorded`` holds the slugs of each record_new_artifacts call."""

    handler: ResponsesHandler
    conv_id: UUID
    artifacts_base: Path
    recorded: list[list[str]]

    def produce(self, buffer):
        return self.handler._produce_remote(
            conv_id=self.conv_id, input_text="hi", original_content="hi",
            model="anton", harness_id="anton", buffer=buffer,
        )


def _a_remote_turn_that_creates_an_artifact(monkeypatch, tmp_path, *, before_completed=None) -> _ArtifactTurn:
    """The pod creates "mine", whose provenance names the turn's
    conversation, awaits ``before_completed`` when one is given, then
    finishes cleanly. A spy stands in for record_new_artifacts, which the
    fake unit session cannot run, and nothing is published."""
    from cowork.services import task_objects

    handler = _remote_handler(monkeypatch, {})
    artifacts_base = tmp_path / "proj" / ".anton" / "artifacts"
    artifacts_base.mkdir(parents=True)
    _artifacts_context_at(monkeypatch, artifacts_base)
    _no_workspace_or_memory_units(monkeypatch)
    recorded: list[list[str]] = []
    monkeypatch.setattr(
        task_objects, "record_new_artifacts", lambda session, **kwargs: recorded.append(kwargs["slugs"]),
    )

    async def no_publish(*args, **kwargs):
        return []

    monkeypatch.setattr(task_objects, "publish_and_card_turn_artifacts", no_publish)
    conv_id = uuid4()

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        _artifact(artifacts_base, "mine", conversation_id=conv_id)
        yield "turn_delta", {"text": "done"}
        if before_completed is not None:
            await before_completed()
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    return _ArtifactTurn(handler, conv_id, artifacts_base, recorded)


@pytest.mark.asyncio
async def test_a_stop_while_a_remote_turns_artifact_diff_runs_still_records_its_rows(monkeypatch, tmp_path):
    """The pod finished cleanly and created an artifact, and a Stop lands
    while the turn diffs the project's artifacts on the file store. The Stop
    waits for the diff and then for the record, so the artifact gets its
    rows once, and the stream ends cancelled. Without its owner row, in org
    mode its creator could no longer edit it."""
    import threading

    from cowork.services import task_objects

    turn = _a_remote_turn_that_creates_an_artifact(monkeypatch, tmp_path)
    diffing, finish = threading.Event(), threading.Event()
    real_changes = task_objects.turn_artifact_changes

    def blocked_diff(**kwargs):
        diffing.set()
        finish.wait(timeout=5)
        return real_changes(**kwargs)

    monkeypatch.setattr(task_objects, "turn_artifact_changes", blocked_diff)
    buffer = _RecBuffer()
    task = asyncio.create_task(turn.produce(buffer))
    try:
        assert await asyncio.to_thread(diffing.wait, 5)
        task.cancel()
        await asyncio.sleep(0.2)
        assert not task.done(), "the Stop did not wait for the diff"
    finally:
        finish.set()
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=5)

    assert turn.recorded == [["mine"]]
    assert buffer.frames[-1] == "CLOSE:cancelled"


@pytest.mark.asyncio
@pytest.mark.usefixtures("cleanup_tmp_projects")
async def test_a_stop_while_the_artifact_diff_waits_for_a_file_store_slot_still_writes_its_rows(
    monkeypatch, tmp_path,
):
    """The pod finished cleanly and created an artifact while the mount
    stalls with every file store slot taken, and a Stop lands while the
    turn's diff waits for one. The Stop waits for a slot, the diff and the
    record: the artifact still gets its task_objects row and its owner row
    once the slots free."""
    from cowork.db import units
    from cowork.db.scoped import TenantScope
    from cowork.models.task_object import TaskObject
    from cowork.services import artifact_ownership as ownership
    from test_artifact_ownership import make_conversation, make_project, project_root, write_artifact

    org_id, creator = str(uuid4()), str(uuid4())
    scope = TenantScope(org_mode=True, org_id=org_id, user_id=creator)
    project = make_project(tmp_path, org_id)
    conversation_id = make_conversation(project, creator)
    source = project_root(project)
    slug = "sales-report"
    handler = _remote_handler(monkeypatch, {})
    _units_on_the_test_database(monkeypatch, scope=scope)
    _no_workspace_or_memory_units(monkeypatch)
    monkeypatch.setattr(
        ResponsesHandler, "_remote_artifacts_context",
        staticmethod(lambda session, conv_id: _RemoteArtifactsDir(
            base=source.base, project_id=str(project.id), project_name=project.name, creator=creator,
        )),
    )
    slots = _FileStoreSlots()

    async def fake_replies(**kwargs):
        yield "progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"}
        write_artifact(source.base, slug, conversation=conversation_id)
        yield "turn_delta", {"text": "done"}
        await slots.take()
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    buffer = _RecBuffer()
    task = asyncio.create_task(handler._produce_remote(
        conv_id=conversation_id, input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
    ))
    try:
        await slots.until_someone_waits()
        task.cancel()
        await asyncio.sleep(0.2)
        assert not task.done(), "the Stop did not wait for the artifact diff"
    finally:
        slots.free()
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=5)

    assert buffer.frames[-1] == "CLOSE:cancelled"
    with units.unit_session(scope=scope) as session:
        indexed = session.exec(
            session.select(TaskObject).where(
                TaskObject.conversation_id == conversation_id, TaskObject.ref == slug,
            )
        ).all()
        owner = ownership.resolve_artifact_owner(session, source, slug)
    assert (len(indexed), owner) == (1, ownership.OwnerResolution(creator, "recorded"))


@pytest.mark.asyncio
async def test_a_remote_turns_artifact_diff_waits_past_pool_timeout_for_a_file_store_slot(
    monkeypatch, tmp_path, caplog,
):
    """The pod finished cleanly and created an artifact while every file
    store slot stays taken past POOL_TIMEOUT. The turn's diff waits for a
    slot rather than fail, and records the artifact once the slots free: in
    org mode nothing records it later."""
    from cowork.db import units
    from cowork.db.units import FilesystemBusy

    monkeypatch.setattr(units.db_session.settings.database, "pool_timeout", 1)
    slots = _FileStoreSlots()
    turn = _a_remote_turn_that_creates_an_artifact(monkeypatch, tmp_path, before_completed=slots.take)
    buffer = _RecBuffer()
    with caplog.at_level(logging.WARNING):
        task = asyncio.create_task(turn.produce(buffer))
        try:
            await slots.until_someone_waits()
            await asyncio.sleep(1.5)
            assert not task.done(), "the diff gave up waiting for a slot"
            assert turn.recorded == []
        finally:
            slots.free()
        await asyncio.wait_for(task, timeout=5)

    assert turn.recorded == [["mine"]]
    assert buffer.frames[-1] == "CLOSE:completed"
    assert not [r for r in caplog.records if r.exc_info and isinstance(r.exc_info[1], FilesystemBusy)]


@pytest.mark.asyncio
async def test_a_stop_while_the_diff_holds_an_artifacts_revision_lock_waits_for_it(monkeypatch, tmp_path):
    """The diff captures a revision of each folder the turn touched under
    that folder's revision lock. A Stop that lands while the diff holds the
    lock waits for the diff to end: the stream ends cancelled only after the
    lock is let go, and no lock file stays behind for the folder's next
    writer to wait on."""
    import threading
    import time

    from cowork.services import task_objects
    from cowork.services.artifact_lock import artifact_lock

    turn = _a_remote_turn_that_creates_an_artifact(monkeypatch, tmp_path)
    folder = turn.artifacts_base / "mine"
    entered = threading.Event()
    let_go: list[float] = []
    real_changes = task_objects.turn_artifact_changes

    def diff_under_the_revision_lock(**kwargs):
        with artifact_lock(folder):
            entered.set()
            time.sleep(0.5)
        let_go.append(time.monotonic())
        return real_changes(**kwargs)

    monkeypatch.setattr(task_objects, "turn_artifact_changes", diff_under_the_revision_lock)
    closed: list[float] = []

    class TimedBuffer(_RecBuffer):
        async def close(self, reason):
            closed.append(time.monotonic())
            await super().close(reason)

    buffer = TimedBuffer()
    task = asyncio.create_task(turn.produce(buffer))
    assert await asyncio.to_thread(entered.wait, 5)
    task.cancel()
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=5)

    assert buffer.frames[-1] == "CLOSE:cancelled"
    assert let_go and closed and let_go[0] <= closed[0], "the stream ended while the diff held the lock"
    assert not (folder / ".revisions" / ".lock").exists()
    assert turn.recorded == [["mine"]]


async def _a_turn_whose_staging_raises(
    monkeypatch, error: Exception, *, conv_id: UUID | None = None,
) -> tuple[dict, dict]:
    """Run one remote turn whose staging (the copy of the project's files
    included) raises ``error``. Returns the streamed response.failed payload
    and what the turn saved."""
    saved = {}
    handler = _remote_handler(monkeypatch, saved)

    async def refused(*, conv_id, scope):
        raise error

    async def pod_replies(**kwargs):
        raise AssertionError("the pod must not be asked when staging failed")
        yield  # an async generator, like the real one

    monkeypatch.setattr(responses_mod, "stage_remote_workspace", refused)
    monkeypatch.setattr(responses_mod, "stream_remote_replies", pod_replies)
    buffer = _RecBuffer()
    await handler._produce_remote(
        conv_id=conv_id or uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
    )
    failed = [f for f in buffer.frames if "response.failed" in f]
    assert len(failed) == 1 and buffer.frames[-1] == "CLOSE:error", buffer.frames
    return json.loads(failed[0].split("data: ", 1)[1].strip()), saved


@pytest.mark.asyncio
async def test_a_busy_file_store_at_staging_ends_the_turn_as_server_busy(monkeypatch):
    """A file store with no free slot for the copy is the same wait as a full
    pool: the frame says server_busy with the wait, so the client offers a
    retry once it passes. The question was saved first, so it stays."""
    from cowork.db.units import FilesystemBusy
    from cowork.handlers.turn_errors import SERVER_BUSY_CODE, server_busy_message

    monkeypatch.setattr(responses_mod, "busy_retry_seconds", lambda: 5)
    monkeypatch.setattr("cowork.handlers.turn_errors.busy_retry_seconds", lambda: 5)
    failed, saved = await _a_turn_whose_staging_raises(
        monkeypatch, FilesystemBusy("no project files copy slot freed within POOL_TIMEOUT"),
    )

    assert (failed["code"], failed["error"], failed["retry_after"]) == (
        SERVER_BUSY_CODE, server_busy_message(5), 5,
    )
    assert failed["retry_at"]
    assert saved["user"] == "hi" and saved["finalized_id"] == saved["user_id"]


@pytest.mark.asyncio
async def test_a_refused_project_files_copy_says_so_and_keeps_the_question(monkeypatch):
    """A copy that could not finish or be emptied refuses the turn with its
    own sentence, not the generic one, on the generic code the client draws
    as the sentence alone. The question was saved first, so it stays."""
    from cowork.handlers.turn_errors import GENERIC_TURN_ERROR_CODE, PROJECT_FILES_REFUSED_MESSAGE
    from cowork.services.project_file_copy import ProjectFilesRefusal, ProjectFilesRefused

    failed, saved = await _a_turn_whose_staging_raises(
        monkeypatch, ProjectFilesRefused(uuid4(), ProjectFilesRefusal.NOT_EMPTIED),
    )

    assert (failed["code"], failed["error"]) == (GENERIC_TURN_ERROR_CODE, PROJECT_FILES_REFUSED_MESSAGE)
    assert "retry_after" not in failed
    assert saved["user"] == "hi" and saved["finalized_id"] == saved["user_id"]


@pytest.mark.asyncio
async def test_a_refused_turns_warning_names_its_conversation_and_refusal_as_fields(monkeypatch, caplog):
    """The deployments' JSON log keeps a line's static message and drops its
    template values, and a line with an exception among them keeps only its
    type. So the refused turn's WARNING carries the conversation, the
    correlation and the refusal as fields, with no template values."""
    from cowork.common.structured_logging import make_formatter
    from cowork.services.project_file_copy import ProjectFilesRefusal, ProjectFilesRefused

    conv_id = uuid4()
    with caplog.at_level(logging.WARNING, logger=responses_mod.logger.name):
        await _a_turn_whose_staging_raises(
            monkeypatch, ProjectFilesRefused(conv_id, ProjectFilesRefusal.NOT_A_PROJECT), conv_id=conv_id,
        )

    [record] = [
        r for r in caplog.records
        if r.name == responses_mod.logger.name and getattr(r, "event", None) == "remote_turn_refused"
    ]
    assert (record.levelname, record.args) == ("WARNING", ())
    line = json.loads(make_formatter().format(record))
    assert (line["conversation_id"], line["refusal"]) == (str(conv_id), "not_a_project")
    assert line["request_id"]
    assert line["message"] == "[responses] remote turn refused: its copy of the project's files was refused"


@pytest.mark.asyncio
@pytest.mark.parametrize("busy", ["file_store", "pool"])
async def test_a_busy_turns_warning_names_its_conversation_and_correlation_as_fields(monkeypatch, caplog, busy):
    """The deployments' JSON log keeps a line's static message and drops its
    template values, so the WARNING of a turn that found no free database
    connection or file store slot carries its conversation and correlation
    as fields, with no template values. A file store refusal also names the
    limit that ran out and whose share it was."""
    from sqlalchemy.exc import TimeoutError as PoolTimeoutError

    from cowork.common.structured_logging import make_formatter
    from cowork.db.units import FilesystemBusy

    error = (
        FilesystemBusy(
            "no project files copy slot freed within POOL_TIMEOUT", limiter="run_efs_copy", share="org:org-1:copy",
        )
        if busy == "file_store"
        else PoolTimeoutError("QueuePool limit reached")
    )
    conv_id = uuid4()
    with caplog.at_level(logging.WARNING, logger=responses_mod.logger.name):
        failed, _saved = await _a_turn_whose_staging_raises(monkeypatch, error, conv_id=conv_id)

    [record] = [
        r for r in caplog.records
        if r.name == responses_mod.logger.name and getattr(r, "event", None) == "remote_turn_busy"
    ]
    assert (record.levelname, record.args) == ("WARNING", ())
    line = json.loads(make_formatter().format(record))
    assert (line["conversation_id"], line["request_id"]) == (str(conv_id), failed["request_id"])
    assert line["message"] == "[responses] remote turn found no free database connection or file store slot"
    expected = ("run_efs_copy", "org:org-1:copy") if busy == "file_store" else (None, None)
    assert (line.get("limiter"), line.get("share")) == expected


def test_a_busy_file_store_maps_to_server_busy():
    """friendly_turn_error answers a file store with no free slot as it
    answers a full pool."""
    from cowork.db.units import FilesystemBusy
    from cowork.handlers.turn_errors import SERVER_BUSY_CODE, friendly_turn_error

    code, message = friendly_turn_error(FilesystemBusy("no file store slot freed within POOL_TIMEOUT"))

    assert code == SERVER_BUSY_CODE and message.startswith("Cowork is busy.")


@pytest.mark.asyncio
@pytest.mark.parametrize("interactive,schedule_id,expected", [(True, None, True), (False, None, False), (True, "s1", False)])
async def test_produce_remote_asks_for_preview_checks_only_where_a_viewer_can_answer(
    monkeypatch, interactive, schedule_id, expected,
):
    """ENG-4227: a person's web turn may have the artifact's viewer open; a
    scheduled run or a non-interactive caller has none."""
    saved, captured = {}, {}
    handler = _remote_handler(monkeypatch, saved)
    handler.interactive = interactive
    handler.schedule_id = schedule_id

    async def fake_replies(**kwargs):
        captured.update(kwargs)
        yield "turn_completed", {}

    monkeypatch.setattr(responses_mod, "stream_remote_replies", fake_replies)
    await handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=_RecBuffer(),
    )
    assert captured["preview_checks"] is expected


# ── adoption of staged artifacts ──────────────────────────────────────────────

_PERSISTENT = ("progress", {"phase": "workspace_authorized", "workspace_mode": "persistent"})
_STAGING_PROJECT = "00000000-0000-0000-0000-000000000001"
_EPHEMERAL = ("progress", {"phase": "workspace_authorized", "workspace_mode": "ephemeral"})


def _staging_turn(monkeypatch, tmp_path, *, before=None, at_end=None, writable=None, workspace_project=_STAGING_PROJECT):
    """A remote turn whose adoption of staged artifacts is faked: ``before``
    is what the adoption before the turn returns, ``at_end`` what the turn
    end's adoption returns, ``writable`` the job's writable list; an
    exception given instead is raised. ``workspace_project`` is the project
    the turn's workspace resolves to (None: the lookup fails).
    ``calls["order"]`` names the steps as they ran."""
    from unittest.mock import AsyncMock

    from cowork.services import task_objects
    from cowork.services.artifact_adopt import AdoptOutcome

    saved: dict = {}
    handler = _remote_handler(monkeypatch, saved)
    base = tmp_path / ".anton" / "artifacts"
    base.mkdir(parents=True)
    monkeypatch.setattr(ResponsesHandler, "_remote_artifacts_context", staticmethod(lambda *_: _RemoteArtifactsDir(
        base=base, project_id=_STAGING_PROJECT, project_name="Project", creator="creator-1", project_path=tmp_path,
    )))
    monkeypatch.setattr(ResponsesHandler, "_remote_workspace", staticmethod(lambda *_: (
        None if workspace_project is None
        else RemoteWorkspace(project_id=workspace_project, workspace_rel_path="projects/p")
    )))
    monkeypatch.setattr(task_objects, "snapshot_artifact_state", lambda *_: (set(), {}))
    monkeypatch.setattr(task_objects, "publish_and_card_turn_artifacts", AsyncMock(return_value=[]))
    calls: dict = {"order": [], "diff": []}

    def diff(**kwargs):
        calls["order"].append("diff")
        calls["diff"].append(kwargs)
        return task_objects.ArtifactChanges(created=[], touched=set())

    monkeypatch.setattr(task_objects, "turn_artifact_changes", diff)

    def answer(step, value, kwargs):
        calls["order"].append(step)
        calls[step] = kwargs
        if isinstance(value, Exception):
            raise value
        return value

    async def adopt_before_turn(**kwargs):
        return answer("before_turn", AdoptOutcome() if before is None else before, kwargs)

    async def adopt_staged_artifacts(**kwargs):
        return answer("turn_end", AdoptOutcome() if at_end is None else at_end, kwargs)

    async def writable_artifacts_for_turn(**kwargs):
        return answer("writable", [] if writable is None else writable, kwargs)

    monkeypatch.setattr(responses_mod, "adopt_before_turn", adopt_before_turn)
    monkeypatch.setattr(responses_mod, "adopt_staged_artifacts", adopt_staged_artifacts, raising=False)
    monkeypatch.setattr(responses_mod, "writable_artifacts_for_turn", writable_artifacts_for_turn)
    return handler, saved, calls


def _replies(calls, events):
    """The pod's replies; the job counts as queued once the producer starts."""

    async def replies(**kwargs):
        calls["order"].append("enqueue")
        calls["job"] = kwargs
        for kind, data in events:
            yield kind, data

    return replies


async def _run_staging_turn(handler, conv_id=None, buffer=None):
    await handler._produce_remote(
        conv_id=conv_id or uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer or _FakeBuffer(),
    )


@pytest.mark.asyncio
async def test_the_adoption_and_the_writable_list_come_before_the_job(monkeypatch, tmp_path):
    handler, saved, calls = _staging_turn(monkeypatch, tmp_path, writable=["new-mine", "old-mine"])
    monkeypatch.setattr(responses_mod, "stream_remote_replies", _replies(calls, [_PERSISTENT, ("turn_completed", {})]))
    conv_id = uuid4()

    await _run_staging_turn(handler, conv_id)

    assert calls["order"][:3] == ["writable", "before_turn", "enqueue"]
    before = calls["before_turn"]
    assert (before["project_path"], before["project_id"], before["conversation_id"], before["creator"]) == (
        tmp_path, _STAGING_PROJECT, conv_id, "creator-1",
    )
    assert calls["writable"]["project_path"] == tmp_path
    assert calls["writable"]["artifacts_base"] == tmp_path / ".anton" / "artifacts"
    assert calls["job"]["writable_artifacts"] == ["new-mine", "old-mine"]


@pytest.mark.asyncio
@pytest.mark.parametrize("workspace_project", [None, "00000000-0000-0000-0000-000000000002"])
async def test_a_pod_outside_the_artifacts_project_gets_no_writable_list_and_no_adoption(
    monkeypatch, tmp_path, workspace_project,
):
    from cowork.services.artifact_adopt import AdoptOutcome

    at_end = AdoptOutcome(results=(_adopted("new-one", "New one"),))
    handler, saved, calls = _staging_turn(
        monkeypatch, tmp_path, writable=["mine-1"], at_end=at_end, workspace_project=workspace_project,
    )
    monkeypatch.setattr(responses_mod, "stream_remote_replies", _replies(calls, [_PERSISTENT, ("turn_completed", {})]))

    await _run_staging_turn(handler)

    assert calls["job"]["writable_artifacts"] == []
    assert "before_turn" not in calls and "writable" not in calls and "turn_end" not in calls


@pytest.mark.asyncio
async def test_a_failed_writable_list_sends_an_empty_one(monkeypatch, tmp_path):
    handler, saved, calls = _staging_turn(monkeypatch, tmp_path, writable=OSError("file store down"))
    monkeypatch.setattr(responses_mod, "stream_remote_replies", _replies(calls, [
        _PERSISTENT, ("turn_delta", {"text": "done"}), ("turn_completed", {}),
    ]))

    await _run_staging_turn(handler)

    assert calls["job"]["writable_artifacts"] == []
    assert saved["assistant"] == "done"


@pytest.mark.asyncio
async def test_a_busy_database_on_the_writable_list_ends_the_turn_busy_before_the_job(monkeypatch, tmp_path):
    from cowork.db.units import DatabaseBusy

    handler, saved, calls = _staging_turn(monkeypatch, tmp_path, writable=DatabaseBusy("no connection"))
    monkeypatch.setattr(responses_mod, "stream_remote_replies", _replies(calls, [_PERSISTENT, ("turn_completed", {})]))
    buffer = _RecBuffer()

    await _run_staging_turn(handler, buffer=buffer)

    assert "enqueue" not in calls["order"] and "before_turn" not in calls["order"]
    failed = [frame for frame in buffer.frames if "response.failed" in frame]
    assert failed and "server_busy" in failed[-1] and "retry_after" in failed[-1]
    assert buffer.frames[-1] == "CLOSE:error"


@pytest.mark.asyncio
@pytest.mark.parametrize(("user_id", "expected"), [
    ("creator-1", ["left-1a2b3c4d", "mine-1"]),
    ("user-456", ["mine-1"]),
])
async def test_the_slugs_adopted_before_the_turn_are_writable_for_the_creator(monkeypatch, tmp_path, user_id, expected):
    from cowork.services.artifact_adopt import AdoptOutcome

    class OrgScope(_FakeScope):
        org_mode = True

    OrgScope.user_id = user_id
    before = AdoptOutcome(results=(_adopted("left-1a2b3c4d", "Left"),))
    handler, saved, calls = _staging_turn(monkeypatch, tmp_path, before=before, writable=["mine-1"])
    monkeypatch.setattr(responses_mod, "scope_from_principal", lambda p: OrgScope())

    async def allowed(scope, permission):
        return True

    monkeypatch.setattr(responses_mod.product_permissions, "has_product_permission", allowed)
    monkeypatch.setattr(responses_mod, "stream_remote_replies", _replies(calls, [_PERSISTENT, ("turn_completed", {})]))

    await _run_staging_turn(handler)

    assert calls["job"]["writable_artifacts"] == expected


@pytest.mark.asyncio
async def test_a_failed_adoption_before_the_turn_does_not_stop_it(monkeypatch, tmp_path):
    handler, saved, calls = _staging_turn(
        monkeypatch, tmp_path, before=RuntimeError("boom"), writable=["mine-1"],
    )
    monkeypatch.setattr(responses_mod, "stream_remote_replies", _replies(calls, [
        _PERSISTENT, ("turn_delta", {"text": "done"}), ("turn_completed", {}),
    ]))

    await _run_staging_turn(handler)

    assert calls["job"]["writable_artifacts"] == ["mine-1"]
    assert saved["assistant"] == "done"


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [False, RuntimeError("auth unavailable")])
async def test_the_adoption_before_the_turn_needs_artifact_manage(monkeypatch, tmp_path, answer):
    handler, saved, calls = _staging_turn(monkeypatch, tmp_path, writable=["mine-1"])
    asked = []

    async def has_product_permission(scope, permission):
        asked.append(permission)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(responses_mod.product_permissions, "has_product_permission", has_product_permission)
    monkeypatch.setattr(responses_mod, "stream_remote_replies", _replies(calls, [
        _PERSISTENT, ("turn_delta", {"text": "done"}), ("turn_completed", {}),
    ]))

    await _run_staging_turn(handler)

    assert asked == ["artifact.manage"]
    assert "before_turn" not in calls["order"]
    assert calls["job"]["writable_artifacts"] == ["mine-1"]
    assert saved["assistant"] == "done"


def _adopted(slug, name):
    from cowork.services.artifact_adopt import AdoptResult

    return AdoptResult(slug, "adopted", name)


def _refused(slug, name, reason):
    from cowork.services.artifact_adopt import AdoptResult

    return AdoptResult(slug, "refused", name, reason=reason)


@pytest.mark.asyncio
async def test_the_turn_end_adopts_first_and_its_slugs_join_the_turns_new_artifacts(monkeypatch, tmp_path):
    from cowork.services.artifact_adopt import AdoptOutcome

    at_end = AdoptOutcome(results=(
        _adopted("fresh-1a2b3c4d", "Fresh"), _refused("big-2b3c4d5e", "Big", "too_large"),
    ))
    handler, saved, calls = _staging_turn(monkeypatch, tmp_path, at_end=at_end)
    monkeypatch.setattr(responses_mod, "stream_remote_replies", _replies(calls, [
        _PERSISTENT, ("turn_delta", {"text": "Done."}), ("turn_completed", {"artifacts_touched": ["other-1"]}),
    ]))
    buffer = _RecBuffer()
    conv_id = uuid4()

    await _run_staging_turn(handler, conv_id, buffer)

    assert calls["order"] == ["writable", "before_turn", "enqueue", "turn_end", "diff"]
    assert (calls["turn_end"]["project_path"], calls["turn_end"]["conversation_id"], calls["turn_end"]["creator"]) == (
        tmp_path, conv_id, "creator-1",
    )
    assert calls["diff"][0]["tracked_new"] == {"other-1", "fresh-1a2b3c4d"}
    assert calls["diff"][0]["tracked_edits"] == {"other-1", "fresh-1a2b3c4d"}
    assert saved["assistant"] == "Done.\n\nNot saved: Big — the artifact is too large"
    assert any("Not saved: Big" in frame for frame in buffer.frames)


@pytest.mark.asyncio
async def test_what_the_adoption_before_the_turn_did_is_recorded_and_reported_by_this_turn(monkeypatch, tmp_path):
    from cowork.services.artifact_adopt import AdoptOutcome

    before = AdoptOutcome(results=(
        _adopted("left-1a2b3c4d", "Left"), _refused("odd-2b3c4d5e", "Odd", "invalid_id"),
    ))
    handler, saved, calls = _staging_turn(monkeypatch, tmp_path, before=before)
    monkeypatch.setattr(responses_mod, "stream_remote_replies", _replies(calls, [
        _PERSISTENT, ("turn_delta", {"text": "Done."}), ("turn_completed", {"artifacts_touched": []}),
    ]))

    await _run_staging_turn(handler)

    assert calls["diff"][0]["tracked_new"] == {"left-1a2b3c4d"}
    assert saved["assistant"] == "Done.\n\nNot saved: Odd — the artifact id is not valid"


@pytest.mark.asyncio
async def test_a_stop_still_adopts_and_saves_the_lines_before_the_stop(monkeypatch, tmp_path):
    from cowork.services.artifact_adopt import AdoptOutcome

    at_end = AdoptOutcome(results=(_refused("big-2b3c4d5e", "Big", "too_large"),))
    handler, saved, calls = _staging_turn(monkeypatch, tmp_path, at_end=at_end)
    _fake_redis(monkeypatch, flag_set=True)
    monkeypatch.setattr(responses_mod, "stream_remote_replies", _replies(calls, [
        _PERSISTENT, ("turn_delta", {"text": "partial"}), ("turn_failed", {"error": "cancelled"}),
    ]))
    buffer = _RecBuffer()

    await _run_staging_turn(handler, buffer=buffer)

    assert buffer.frames[-1] == "CLOSE:cancelled"
    assert calls["order"].count("turn_end") == 1
    # No pod list on a Stop: provenance decides what the turn made.
    assert calls["diff"][0]["tracked_new"] is None
    assert saved["assistant"] == "partial\n\nNot saved: Big — the artifact is too large"
    types = [event["type"] for event in saved["events"]]
    assert types[-2:] == ["response.output_text.delta", "response.cancelled"]


@pytest.mark.asyncio
async def test_the_saved_answer_names_staged_images_where_the_adoptions_moved_them(monkeypatch, tmp_path):
    from cowork.services.artifact_adopt import AdoptOutcome, AdoptResult

    before = AdoptOutcome(results=(_adopted("left-1a2b3c4d", "Left"),))
    at_end = AdoptOutcome(results=(
        _adopted("fresh-1a2b3c4d", "Fresh"),
        AdoptResult("big-2b3c4d5e", "refused", "Big", reason="too_large", kept_as="big-2b3c4d5e"),
        AdoptResult("later-3c4d5e6f", "deferred", "Later"),
        AdoptResult("old-4d5e6f70", "exists", "Old"),
        AdoptResult("broken-5e6f7081", "failed", "Broken"),
        AdoptResult("kept-6f708192", "refused", "Kept", reason="owner_conflict"),
    ))
    handler, saved, calls = _staging_turn(monkeypatch, tmp_path, before=before, at_end=at_end)
    real = responses_mod._with_moved_paths
    seen = []

    def with_moved_paths(events, moved):
        seen.append(dict(moved))
        return real(events, moved)

    monkeypatch.setattr(responses_mod, "_with_moved_paths", with_moved_paths)
    monkeypatch.setattr(responses_mod, "stream_remote_replies", _replies(calls, [
        _PERSISTENT, ("turn_delta", {"text": "Done."}), ("turn_completed", {"artifacts_touched": []}),
    ]))
    conv_id = uuid4()

    await _run_staging_turn(handler, conv_id)

    staging = f"conversations/{conv_id}/.anton/artifact-staging"
    assert seen == [{
        f"{staging}/left-1a2b3c4d": ".anton/artifacts/left-1a2b3c4d",
        f"{staging}/fresh-1a2b3c4d": ".anton/artifacts/fresh-1a2b3c4d",
        f"{staging}/big-2b3c4d5e": f"conversations/{conv_id}/not-saved-artifacts/big-2b3c4d5e",
        f"{staging}/later-3c4d5e6f": ".anton/artifacts/later-3c4d5e6f",
        f"{staging}/old-4d5e6f70": ".anton/artifacts/old-4d5e6f70",
        f"{staging}/broken-5e6f7081": ".anton/artifacts/broken-5e6f7081",
    }]


def test_image_events_under_a_moved_folder_name_its_new_place():
    staging = "conversations/c/.anton/artifact-staging"
    moved = {f"{staging}/cat-1a2b3c4d": ".anton/artifacts/cat-1a2b3c4d"}
    image_event = {"type": "response.in_progress", "generated_images": [
        {"path": f"{staging}/cat-1a2b3c4d/img/cat.png"},
        {"path": f"{staging}/cat-1a2b3c4d-2/cat.png"},
        {"path": f"{staging}/dog-2b3c4d5e/dog.png"},
    ]}
    other = {"type": "response.output_text.delta", "delta": "hi"}

    events = responses_mod._with_moved_paths([image_event, other], moved)

    assert events[0]["generated_images"] == [
        {"path": ".anton/artifacts/cat-1a2b3c4d/img/cat.png"},
        {"path": f"{staging}/cat-1a2b3c4d-2/cat.png"},
        {"path": f"{staging}/dog-2b3c4d5e/dog.png"},
    ]
    assert events[1] is other
    assert image_event["generated_images"][0]["path"] == f"{staging}/cat-1a2b3c4d/img/cat.png"


def test_figure_source_steps_under_a_moved_folder_name_its_new_place():
    staging = "conversations/c/.anton/artifact-staging"
    moved = {f"{staging}/cat-1a2b3c4d": ".anton/artifacts/cat-1a2b3c4d"}
    sources = {"type": "response.figure_sources", "figures": [], "steps": [
        {"tool_use_id": "t1", "path": f"{staging}/cat-1a2b3c4d/data/stock.csv"},
        {"tool_use_id": "t2", "path": "conversations/c/stock.csv"},
        {"tool_use_id": "t3", "path": None},
    ]}
    other = {"type": "response.in_progress", "steps": [{"path": f"{staging}/cat-1a2b3c4d/x.csv"}]}

    events = responses_mod._with_moved_paths([sources, other], moved)

    assert [step["path"] for step in events[0]["steps"]] == [
        ".anton/artifacts/cat-1a2b3c4d/data/stock.csv", "conversations/c/stock.csv", None,
    ]
    assert events[1] is other
    assert sources["steps"][0]["path"] == f"{staging}/cat-1a2b3c4d/data/stock.csv"


class _OrgScope(_FakeScope):
    org_mode = True


@pytest.mark.asyncio
@pytest.mark.parametrize(("org_mode", "mount", "writable", "narrowed"), [
    (True, "ro", ["mine-1"], {"mine-1", "fresh-1a2b3c4d"}),
    # A failed list read gave the pod no writable folder under a read-only root.
    (True, "ro", RuntimeError("list"), {"fresh-1a2b3c4d"}),
    (True, "rw", ["mine-1"], None),
    (True, None, ["mine-1"], None),
    (False, "ro", ["mine-1"], None),
])
async def test_a_stop_diffs_edits_only_of_the_writable_list_when_the_root_was_read_only(
    monkeypatch, tmp_path, org_mode, mount, writable, narrowed,
):
    """A Stop sends no pod list. Under a read-only root another member's
    concurrent edit must not become this conversation's revision; a writable
    root, or an older controller that names no mount, keeps the full diff."""
    from cowork.services.artifact_adopt import AdoptOutcome

    at_end = AdoptOutcome(results=(_adopted("fresh-1a2b3c4d", "Fresh"),))
    handler, saved, calls = _staging_turn(monkeypatch, tmp_path, writable=writable, at_end=at_end)
    if org_mode:
        monkeypatch.setattr(responses_mod, "scope_from_principal", lambda p: _OrgScope())

        async def allowed(scope, permission):
            return True

        monkeypatch.setattr(responses_mod.product_permissions, "has_product_permission", allowed)
    _fake_redis(monkeypatch, flag_set=True)
    authorized = {**_PERSISTENT[1], **({"artifacts_mount": mount} if mount else {})}
    monkeypatch.setattr(responses_mod, "stream_remote_replies", _replies(calls, [
        ("progress", authorized), ("turn_delta", {"text": "partial"}), ("turn_failed", {"error": "cancelled"}),
    ]))

    await _run_staging_turn(handler, buffer=_RecBuffer())

    assert calls["diff"][0]["tracked_new"] is None
    assert calls["diff"][0]["tracked_edits"] == narrowed


@pytest.mark.asyncio
async def test_a_completed_turn_keeps_the_pods_list_for_edits(monkeypatch, tmp_path):
    handler, saved, calls = _staging_turn(monkeypatch, tmp_path, writable=["mine-1"])
    monkeypatch.setattr(responses_mod, "scope_from_principal", lambda p: _OrgScope())

    async def allowed(scope, permission):
        return True

    monkeypatch.setattr(responses_mod.product_permissions, "has_product_permission", allowed)
    monkeypatch.setattr(responses_mod, "stream_remote_replies", _replies(calls, [
        _PERSISTENT, ("turn_completed", {"artifacts_touched": ["other-1"]}),
    ]))

    await _run_staging_turn(handler)

    assert calls["diff"][0]["tracked_edits"] == {"other-1"}


@pytest.mark.asyncio
async def test_a_lost_worker_still_adopts(monkeypatch, tmp_path):
    from cowork.services.artifact_adopt import AdoptOutcome, AdoptResult

    at_end = AdoptOutcome(results=(AdoptResult("fresh-1a2b3c4d", "failed", "Fresh"),))
    handler, saved, calls = _staging_turn(monkeypatch, tmp_path, at_end=at_end)
    _fake_redis(monkeypatch, flag_set=False)
    monkeypatch.setattr(responses_mod, "stream_remote_replies", _replies(calls, [
        _PERSISTENT,
        ("turn_failed", {"error": "TurnWorkerLost: the worker stopped answering", "code": "anton_error",
                         "message": "failed"}),
    ]))
    buffer = _RecBuffer()

    await _run_staging_turn(handler, buffer=buffer)

    assert buffer.frames[-1] == "CLOSE:error"
    assert calls["order"].count("turn_end") == 1
    assert (
        "Fresh is not saved to the project yet."
        " It is saved when this conversation gets its next message in this project."
        in saved["assistant"]
    )
    assert saved["events"][-1]["type"] == "response.failed"


@pytest.mark.asyncio
async def test_a_turn_that_may_not_write_records_only_what_the_adoption_before_it_moved(monkeypatch, tmp_path):
    from cowork.services.artifact_adopt import AdoptOutcome

    before = AdoptOutcome(results=(_adopted("left-1a2b3c4d", "Left"),))
    handler, saved, calls = _staging_turn(monkeypatch, tmp_path, before=before)
    monkeypatch.setattr(responses_mod, "stream_remote_replies", _replies(calls, [
        _EPHEMERAL, ("turn_completed", {"artifacts_touched": ["other-1"]}),
    ]))

    await _run_staging_turn(handler)

    assert "turn_end" not in calls["order"]
    assert calls["diff"][0]["tracked_new"] == {"left-1a2b3c4d"}


@pytest.mark.asyncio
async def test_a_turn_that_may_not_write_and_adopted_nothing_records_nothing(monkeypatch, tmp_path):
    handler, saved, calls = _staging_turn(monkeypatch, tmp_path)
    monkeypatch.setattr(responses_mod, "stream_remote_replies", _replies(calls, [
        _EPHEMERAL, ("turn_delta", {"text": "ran"}), ("turn_completed", {}),
    ]))

    await _run_staging_turn(handler)

    assert "turn_end" not in calls["order"] and calls["diff"] == []
    assert saved["assistant"] == "ran"


@pytest.mark.asyncio
async def test_a_cancel_during_the_adoption_before_the_turn_still_records_what_it_moved(monkeypatch, tmp_path):
    import asyncio

    from cowork.services.artifact_adopt import AdoptOutcome

    handler, saved, calls = _staging_turn(monkeypatch, tmp_path)
    started, release = asyncio.Event(), asyncio.Event()

    async def adopt_before_turn(**kwargs):
        calls["order"].append("before_turn")
        started.set()
        await release.wait()
        return AdoptOutcome(results=(_adopted("left-1a2b3c4d", "Left"), _refused("odd-2b3c4d5e", "Odd", "invalid_id")))

    monkeypatch.setattr(responses_mod, "adopt_before_turn", adopt_before_turn)
    monkeypatch.setattr(responses_mod, "stream_remote_replies", _replies(calls, [_PERSISTENT, ("turn_completed", {})]))
    buffer = _RecBuffer()
    task = asyncio.create_task(handler._produce_remote(
        conv_id=uuid4(), input_text="hi", original_content="hi",
        model="anton", harness_id="anton", buffer=buffer,
    ))
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    await asyncio.sleep(0)
    release.set()
    await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=5)

    assert "enqueue" not in calls["order"] and "turn_end" not in calls["order"]
    assert calls["diff"][0]["tracked_new"] == {"left-1a2b3c4d"}
    assert buffer.frames[-1] == "CLOSE:cancelled"
