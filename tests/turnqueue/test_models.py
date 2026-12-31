import json
from pathlib import Path

import pytest
from anton.cloud_turn import contract
from pydantic import ValidationError

from cowork.turnqueue import models
from cowork.turnqueue.models import TurnJob, TurnReply


def test_turn_job_roundtrips_the_envelope():
    job = TurnJob(op="anton_turn", conversation_id="c", correlation_id="r",
                  reply_stream="scratchpad:reply:c",
                  params={"input": "hi", "history": []})
    field = job.model_dump_json()
    back = json.loads(field)
    assert back["op"] == "anton_turn"
    assert back["params"]["input"] == "hi"


def test_turn_reply_parses_and_validates():
    reply = TurnReply.model_validate_json(
        '{"correlation_id":"r","kind":"turn_delta","data":{"text":"hi"}}')
    assert reply.kind == "turn_delta"
    assert reply.data["text"] == "hi"


@pytest.mark.parametrize("mode", ["persistent", "ephemeral"])
def test_v2_job_preserves_explicit_workspace_authority(mode):
    job = TurnJob(op="anton_turn_v2", conversation_id="c", correlation_id="r",
                  reply_stream="scratchpad:reply:c", params={"workspace_mode": mode})
    assert TurnJob.model_validate_json(job.model_dump_json()).params["workspace_mode"] == mode


@pytest.mark.parametrize("params", [{}, {"workspace_mode": None}, {"workspace_mode": True},
                                    {"workspace_mode": "unknown"}])
def test_v2_job_rejects_missing_or_invalid_workspace_authority(params):
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="requires a persistent or ephemeral workspace_mode"):
        TurnJob(op="anton_turn_v2", conversation_id="c", correlation_id="r",
                reply_stream="scratchpad:reply:c", params=params)


def test_turn_reply_accepts_every_kind_the_controller_publishes():
    """Hand-synced with scratchpad-controller's ScratchpadReplyPayload. The reply
    loop validates each entry unguarded, so a kind missing here fails the whole
    turn instead of being ignored — which is why this is an exhaustive list and
    not a spot check of the kinds cowork currently acts on."""
    import typing

    published = {
        "progress", "cell", "error", "turn_delta", "turn_step",
        "turn_memory", "turn_memory_forget", "turn_skill", "turn_connector", "turn_history",
        "turn_compaction", "turn_completed", "turn_failed",
    }
    accepted = set(typing.get_args(TurnReply.model_fields["kind"].annotation))
    assert published == accepted


def test_turn_reply_parses_a_skill_draft():
    """A draft on the reply stream must not blow up the turn it belongs to."""
    reply = TurnReply.model_validate_json(
        '{"correlation_id":"r","kind":"turn_skill","data":'
        '{"entries":[{"slug":"my-skill","files":{"SKILL.md":"body"}}]}}')
    assert reply.data["entries"][0]["slug"] == "my-skill"


def test_turn_reply_parses_a_connector_draft():
    """The controller's relay of the pod's connector line validates as a reply."""
    fixture = json.loads((Path(__file__).parents[1] / "fixtures" / "turn_connector_reply.json").read_text())
    reply = TurnReply(correlation_id="r", **fixture)
    assert reply.kind == "turn_connector"
    assert reply.data["entries"][0]["connector_id"] == "acme_crm"


def test_deadline_ms_is_a_duration_not_an_epoch():
    """The controller reads this as a relative budget. An epoch value would mean a
    ~57 year deadline, i.e. no timeout at all, so it must fail loudly here."""
    from pydantic import ValidationError

    from cowork.turnqueue.models import MAX_DEADLINE_MS, TurnJob

    base = dict(op="anton_turn", conversation_id="c", correlation_id="r",
                reply_stream="scratchpad:reply:c")
    assert TurnJob(**base, deadline_ms=90_000).deadline_ms == 90_000
    assert TurnJob(**base, deadline_ms=MAX_DEADLINE_MS).deadline_ms == MAX_DEADLINE_MS
    with pytest.raises(ValidationError, match="not an epoch timestamp"):
        TurnJob(**base, deadline_ms=1_790_000_000_000)
    with pytest.raises(ValidationError, match="must be positive"):
        TurnJob(**base, deadline_ms=0)


def test_turn_reply_parses_turn_history_rows():
    """List-shaped block content must survive the round trip untouched — these
    rows are replayed into the next turn's LLM history verbatim.

    (The Literal itself is covered exhaustively by
    test_turn_reply_accepts_every_kind_the_controller_publishes.)"""
    reply = TurnReply.model_validate_json(
        '{"correlation_id":"r","kind":"turn_history","data":{"rows":['
        '{"role":"assistant","content":[{"type":"tool_use","id":"t1",'
        '"name":"scratchpad","input":{"code":"1"}}]},'
        '{"role":"user","content":[{"type":"tool_result",'
        '"tool_use_id":"t1","content":"1"}]}]}}')
    rows = reply.data["rows"]
    assert rows[0]["content"][0]["input"] == {"code": "1"}
    assert rows[1]["content"][0]["tool_use_id"] == "t1"


def test_turn_job_carries_a_versioned_datasource_block():
    datasource = {"protocol_version": 1, "connections": [{"connection_id": 7, "credential_version": 3}]}
    job = TurnJob(op="anton_turn", conversation_id="c", correlation_id="r",
                  reply_stream="scratchpad:reply:c", params={"input": "hi", "datasource": datasource})
    assert TurnJob.model_validate_json(job.model_dump_json()).params["datasource"] == datasource


def test_turn_job_carries_a_connection_label_and_engine():
    datasource = {"protocol_version": 1, "connections": [
        {"connection_id": 93, "credential_version": 2, "label": "données", "engine": "postgres"},
        {"connection_id": 80, "credential_version": 1},
    ]}
    job = TurnJob(op="anton_turn", conversation_id="c", correlation_id="r",
                  reply_stream="scratchpad:reply:c", params={"input": "hi", "datasource": datasource})
    assert TurnJob.model_validate_json(job.model_dump_json()).params["datasource"] == datasource


def test_turn_job_carries_a_shared_connection():
    datasource = {"protocol_version": 1, "connections": [
        {"connection_id": 69, "credential_version": 1, "shared": True},
        {"connection_id": 80, "credential_version": 1},
    ]}
    job = TurnJob(op="anton_turn", conversation_id="c", correlation_id="r",
                  reply_stream="scratchpad:reply:c", params={"input": "hi", "datasource": datasource})
    assert TurnJob.model_validate_json(job.model_dump_json()).params["datasource"] == datasource


@pytest.mark.parametrize("shared", [False, 1, "true", None])
def test_turn_job_refuses_a_shared_value_anton_would_refuse(shared):
    """anton refuses the whole block on any shared value but true."""
    with pytest.raises(ValidationError, match="datasource"):
        TurnJob(op="anton_turn", conversation_id="c", correlation_id="r", reply_stream="scratchpad:reply:c",
                params={"input": "hi", "datasource": {"protocol_version": 1, "connections": [
                    {"connection_id": 7, "credential_version": 3, "shared": shared},
                ]}})


@pytest.mark.parametrize(
    "reference",
    [
        {"connection_id": 7, "credential_version": 3, "label": ""},
        {"connection_id": 7, "credential_version": 3, "label": "x" * 129},
        {"connection_id": 7, "credential_version": 3, "label": 7},
        {"connection_id": 7, "credential_version": 3, "engine": "postgres\n"},
        {"connection_id": 7, "credential_version": 3, "engine": "Postgres"},
        {"connection_id": 7, "credential_version": 3, "engine": None},
    ],
    ids=["empty_label", "label_over_the_cap", "label_not_text", "engine_with_newline", "engine_not_an_id",
         "engine_null"],
)
def test_turn_job_refuses_a_label_or_engine_of_the_wrong_shape(reference):
    """The producer leaves out a value it cannot use, so a value of the wrong
    shape here is a producer bug and stops before Redis."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="datasource"):
        TurnJob(op="anton_turn", conversation_id="c", correlation_id="r",
                reply_stream="scratchpad:reply:c",
                params={"input": "hi", "datasource": {"protocol_version": 1, "connections": [reference]}})


@pytest.mark.parametrize(
    "datasource",
    [
        "tk_abc",
        {"protocol_version": 2, "connections": [{"connection_id": 7, "credential_version": 3}]},
        {"protocol_version": True, "connections": [{"connection_id": 7, "credential_version": 3}]},
        {"protocol_version": 1.0, "connections": [{"connection_id": 7, "credential_version": 3}]},
        {"protocol_version": 1, "connections": [{"connection_id": 7, "credential_version": 3}], "gateway_url": "x"},
        {"protocol_version": 1, "connections": []},
        {"protocol_version": 1, "connections": [{"connection_id": i, "credential_version": 1} for i in range(1, 102)]},
        {"protocol_version": 1, "connections": [{"connection_id": "7", "credential_version": 3}]},
        {"protocol_version": 1, "connections": [{"connection_id": True, "credential_version": 3}]},
        {"protocol_version": 1, "connections": [{"connection_id": 7, "credential_version": 0}]},
        {"protocol_version": 1, "connections": [{"connection_id": 7, "credential_version": 3, "token": "s"}]},
        {"protocol_version": 1, "connections": [{"connection_id": 7, "credential_version": 3},
                                                {"connection_id": 7, "credential_version": 4}]},
    ],
    ids=["not_an_object", "version", "bool_version", "float_version", "extra_field", "empty",
         "over_the_cap", "string_id", "bool_id", "zero_version", "secret_bearing_reference",
         "duplicate_id"],
)
def test_turn_job_refuses_a_malformed_datasource_block_before_it_is_queued(datasource):
    """The queue model is the last check before Redis; a block the controller
    would reject must never leave the producer."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError, match="datasource"):
        TurnJob(op="anton_turn", conversation_id="c", correlation_id="r",
                reply_stream="scratchpad:reply:c", params={"input": "hi", "datasource": datasource})


_CUSTOM_REF = {"connection_id": 7, "connector_id": "acme_crm", "name": "Prod", "credential_version": 2}


def test_turn_job_carries_a_custom_api_block():
    custom_api = {"protocol_version": 1, "connections": [_CUSTOM_REF]}
    job = TurnJob(op="anton_turn", conversation_id="c", correlation_id="r",
                  reply_stream="scratchpad:reply:c", params={"input": "hi", "custom_api": custom_api})
    assert TurnJob.model_validate_json(job.model_dump_json()).params["custom_api"] == custom_api


@pytest.mark.parametrize(
    "custom_api",
    [
        "tk_abc",
        {"connections": [_CUSTOM_REF]},
        {"protocol_version": 1, "connections": [_CUSTOM_REF], "turn_key": "mdb_x.secret"},
        {"protocol_version": 2, "connections": [_CUSTOM_REF]},
        {"protocol_version": True, "connections": [_CUSTOM_REF]},
        {"protocol_version": "1", "connections": [_CUSTOM_REF]},
        {"protocol_version": 1, "connections": [_CUSTOM_REF], "fields": {"api_key": "s"}},
        {"protocol_version": 1, "connections": []},
        {"protocol_version": 1, "connections": [{**_CUSTOM_REF, "connection_id": i} for i in range(1, 27)]},
        {"protocol_version": 1, "connections": [{**_CUSTOM_REF, "connection_id": True}]},
        {"protocol_version": 1, "connections": [{**_CUSTOM_REF, "credential_version": 0}]},
        {"protocol_version": 1, "connections": [{**_CUSTOM_REF, "name": ""}]},
        {"protocol_version": 1, "connections": [{**_CUSTOM_REF, "connector_id": 5}]},
        {"protocol_version": 1, "connections": [{**_CUSTOM_REF, "api_key": "s"}]},
        {"protocol_version": 1, "connections": [_CUSTOM_REF, _CUSTOM_REF]},
        {"protocol_version": 1, "connections": [{**_CUSTOM_REF, "connector_id": "Bad-One"}]},
        {"protocol_version": 1, "connections": [{**_CUSTOM_REF, "connector_id": "a" * 42}]},
        {"protocol_version": 1, "connections": [{**_CUSTOM_REF, "connector_id": "acme-crm"}]},
        {"protocol_version": 1, "connections": [{**_CUSTOM_REF, "name": "n" * 129}]},
    ],
    ids=["not_an_object", "no_version", "turn_key_still_sent", "other_version", "bool_version",
         "text_version", "extra_field", "empty", "over_the_cap",
         "bool_id", "zero_version", "empty_name", "non_text_connector", "secret_bearing_reference",
         "duplicate_id", "uppercase_and_dash_id", "id_too_long", "dashed_id", "name_too_long"],
)
def test_turn_job_refuses_a_malformed_custom_api_block_before_it_is_queued(custom_api):
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        TurnJob(op="anton_turn", conversation_id="c", correlation_id="r",
                reply_stream="scratchpad:reply:c", params={"input": "hi", "custom_api": custom_api})


def test_the_custom_reference_rules_match_the_pods():
    assert models._CUSTOM_CONNECTOR_ID_PATTERN.pattern == contract._CUSTOM_CONNECTOR_ID.pattern
    assert models._MAX_CONNECTION_LABEL_CHARS == contract._CUSTOM_NAME_MAX


_MCP_TURN_BLOCK = json.loads(
    (Path(__file__).resolve().parents[1] / "fixtures" / "custom_mcp_producer_v1.json").read_text(encoding="utf-8")
)["turn_custom_mcp"]
_MCP_REF = _MCP_TURN_BLOCK["connections"][0]


def test_turn_job_carries_the_producer_contracts_custom_mcp_block():
    job = TurnJob(op="anton_turn", conversation_id="c", correlation_id="r",
                  reply_stream="scratchpad:reply:c", params={"input": "hi", "custom_mcp": _MCP_TURN_BLOCK})
    assert TurnJob.model_validate_json(job.model_dump_json()).params["custom_mcp"] == _MCP_TURN_BLOCK


@pytest.mark.parametrize(
    "custom_mcp",
    [
        "cm",
        {"connections": [_MCP_REF]},
        {"protocol_version": 1, "connections": [_MCP_REF], "turn_key": "mdb_x.secret"},
        {"protocol_version": 2, "connections": [_MCP_REF]},
        {"protocol_version": True, "connections": [_MCP_REF]},
        {"protocol_version": 1, "connections": []},
        {"protocol_version": 1, "connections": [
            {**_MCP_REF, "connection_id": i, "name": f"cm-{i:032x}"} for i in range(1, 27)]},
        {"protocol_version": 1, "connections": [{**_MCP_REF, "connection_id": True}]},
        {"protocol_version": 1, "connections": [{**_MCP_REF, "credential_version": 0}]},
        {"protocol_version": 1, "connections": [{**_MCP_REF, "name": _MCP_REF["name"].upper()}]},
        {"protocol_version": 1, "connections": [{**_MCP_REF, "name": _MCP_REF["name"] + "\n"}]},
        {"protocol_version": 1, "connections": [{**_MCP_REF, "label": None}]},
        {"protocol_version": 1, "connections": [{**_MCP_REF, "tools": []}]},
        {"protocol_version": 1, "connections": [{**_MCP_REF, "tools": [{"name": "x"}]}]},
        {"protocol_version": 1, "connections": [{**_MCP_REF, "access_token": "s"}]},
        {"protocol_version": 1, "connections": [_MCP_REF, {**_MCP_REF, "name": "cm-" + "f" * 32}]},
        {"protocol_version": 1, "connections": [_MCP_REF, {**_MCP_REF, "connection_id": 2}]},
    ],
    ids=["not_an_object", "no_version", "turn_key_still_sent", "other_version", "bool_version", "empty",
         "over_the_cap", "bool_id", "zero_version", "uppercase_name", "name_with_newline", "label_not_text",
         "no_tools", "tool_not_text", "secret_bearing_reference", "duplicate_id", "duplicate_name"],
)
def test_turn_job_refuses_a_malformed_custom_mcp_block_before_it_is_queued(custom_mcp):
    with pytest.raises(ValidationError):
        TurnJob(op="anton_turn", conversation_id="c", correlation_id="r",
                reply_stream="scratchpad:reply:c", params={"input": "hi", "custom_mcp": custom_mcp})


def test_the_custom_mcp_block_rules_match_the_pods():
    assert models.CUSTOM_MCP_PROTOCOL_VERSION == contract.CUSTOM_MCP_PROTOCOL_VERSION
    assert models.MAX_CUSTOM_MCP_CONNECTIONS == contract.MAX_CUSTOM_MCP_CONNECTIONS
    assert models.MAX_CUSTOM_MCP_TOOLS == contract.CUSTOM_MCP_MAX_SWITCHED_ON_TOOLS
    assert models.MAX_CUSTOM_MCP_BLOCK_BYTES == contract.CUSTOM_MCP_MAX_MEMBER_CEILING_BYTES
    assert models._CUSTOM_MCP_CONNECTION_KEYS == contract._CUSTOM_MCP_CONNECTION_KEYS
