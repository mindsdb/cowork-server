"""Replay the allowlisted request fields exported by Claude Code 2.1.337 against a local model stub."""

import gzip
import json
import sys
from pathlib import Path

import pytest

from tests.factory.test_factory_hooks_transport import sidecar as desktop_sidecar
from tests.factory.test_otlp_receiver import LOGS, _headers, _hook, _register, _settle

sidecar = desktop_sidecar
pytestmark = pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="Unix desktop hook socket")


async def _replay_capture(sidecar, factory_home, filename):
    fixture = Path(__file__).with_name(filename).read_bytes()
    record = json.loads(fixture)["resourceLogs"][0]["scopeLogs"][0]["logRecords"][0]
    prompt = next(a["value"]["stringValue"] for a in record["attributes"] if a["key"] == "prompt.id")
    async with sidecar() as server:
        await _register(server=server)
        await _hook(server=server, kind="SessionStart", source="startup")
        await _hook(server=server, kind="UserPromptSubmit", prompt_id=prompt, prompt="Return OK")
        headers = {**_headers(), "Content-Type": "application/json"}
        for content, encoding in ((fixture, "identity"), (gzip.compress(fixture), "gzip")):
            response = await server.api.post(LOGS, headers={**headers, "Content-Encoding": encoding}, content=content)
            assert (response.status_code, response.json()) == (200, {})
        await _hook(server=server, kind="Stop", prompt_id=prompt)
        _settle(home=factory_home)


async def test_recorded_request_matches_its_tokens_price_and_turn_after_replay(sidecar, factory_home):
    await _replay_capture(sidecar, factory_home, "claude_api_request.json")
    # The stub returned 27 uncached input and 3 output tokens. At 3 and 15 dollars
    # per million, the CLI's estimate is 27 * 3 + 3 * 15 = 126 micro-USD.
    assert factory_home.rows(sql="""
        SELECT request_id, turn_index, json_extract(tokens, '$.input_uncached'), json_extract(tokens, '$.output'),
               effort, provider, price_source, usd_list FROM factory_request_records
    """) == [("req_fixture_native", 1, 27, 3, None, "anthropic", "vendor_estimate", 126)]
    assert factory_home.rows(sql="SELECT usd_list FROM factory_run_rollups") == [(126,)]


async def test_recorded_terminal_failure_survives_replay_without_a_provider_id(sidecar, factory_home):
    # The stub returned HTTP 503 on both attempts, without a request-id header. The CLI sent one api_error.
    await _replay_capture(sidecar, factory_home, "claude_api_error.json")
    [(identifier, turn, status, http_status, attempts, provider)] = factory_home.rows(sql="""
        SELECT request_id, turn_index, status, status_code, attempt, provider FROM factory_request_records
    """)
    assert identifier.startswith("otlp:")
    assert (turn, status, http_status, attempts, provider) == (1, "error", 503, 2, "anthropic")
