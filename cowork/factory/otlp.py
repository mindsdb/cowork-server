"""Receive the hosted CLI's local OTLP/HTTP exports on its telemetry capability."""

import asyncio
import gzip
import io
import json
import zlib

from fastapi import APIRouter, Depends, HTTPException, Request

from cowork.api.v1.endpoints.guards import require_single_user
from cowork.capability_tokens import CapabilityRecord
from cowork.factory.codex_hook_adapter import store_conversation_start
from cowork.factory.otlp_observations import codex_conversation_start, decode_logs
from cowork.factory.otlp_store import ingest_logs

router = APIRouter(prefix="/otlp/v1", dependencies=[Depends(require_single_user)])
MAX_EXPORT_BYTES = 16 * 1024 * 1024


def _process(*, body: bytes | bytearray, encoding: str, signal: str, capability: CapabilityRecord) -> None:
    try:
        if encoding == "gzip":
            with gzip.GzipFile(fileobj=io.BytesIO(body)) as compressed:
                body = compressed.read(MAX_EXPORT_BYTES + 1)
            if len(body) > MAX_EXPORT_BYTES:
                raise HTTPException(status_code=413, detail="Telemetry export is too large")
        payload = json.loads(body)
    except (ValueError, RecursionError, EOFError, gzip.BadGzipFile, zlib.error):
        raise HTTPException(status_code=400, detail="Invalid OTLP export") from None
    field = "resourceLogs" if signal == "logs" else "resourceMetrics"
    if not isinstance(payload, dict) or not isinstance(payload.get(field, []), list):
        raise HTTPException(status_code=400, detail="Invalid OTLP export")
    # Per-call records come from logs. Aggregate counters have no turn or request identity.
    if signal == "logs" and capability.scope.harness == "claude_code":
        observations = decode_logs(payload=payload, launch_seq=capability.scope.launch_seq)
        if observations:
            ingest_logs(capability=capability, observations=observations)
    elif signal == "logs" and capability.scope.harness == "codex_tab":
        if conversation := codex_conversation_start(payload=payload):
            store_conversation_start(capability=capability, conversation=conversation)


async def _receive(*, request: Request, signal: str) -> dict:
    capability = getattr(request.state, "capability", None)
    if not isinstance(capability, CapabilityRecord) or capability.purpose != "telemetry" or capability.scope is None:
        raise HTTPException(status_code=401, detail="Unauthorized")
    if request.headers.get("content-type", "").partition(";")[0].strip().lower() != "application/json":
        raise HTTPException(status_code=415, detail="Expected OTLP HTTP/JSON")
    encoding = request.headers.get("content-encoding", "identity").lower()
    if encoding not in {"identity", "gzip"}:
        raise HTTPException(status_code=415, detail="Unsupported telemetry encoding")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_EXPORT_BYTES:
            raise HTTPException(status_code=413, detail="Telemetry export is too large")
        body.extend(chunk)
    await asyncio.to_thread(_process, body=body, encoding=encoding, signal=signal, capability=capability)
    return {}


@router.post("/logs")
async def logs(request: Request) -> dict:
    return await _receive(request=request, signal="logs")


@router.post("/metrics")
async def metrics(request: Request) -> dict:
    return await _receive(request=request, signal="metrics")
