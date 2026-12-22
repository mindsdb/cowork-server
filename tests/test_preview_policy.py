"""The preview policy: anton gets it on every turn, and the draft host's CSP allows what it names."""

from __future__ import annotations

import dataclasses
import inspect
import re
import sys
import types

import pytest

from cowork import preview_policy as policy_module
from cowork.draft_host.app import draft_csp
from cowork.preview_policy import connect_hosts, preview_policy, preview_policy_kwargs
from tests.test_turn_brand import _producer_params

# anton's own host check (anton.core.artifacts.preview_policy._HOST).
_HOST = re.compile(r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z][a-z0-9-]{0,61}[a-z0-9]")
_WIDER = {
    "version": 1,
    "static": {"script_hosts": ["cdn.jsdelivr.net"], "connect_hosts": ["cdn.jsdelivr.net", "tiles.example.test"]},
    "live_app": {"script_hosts": ["unpkg.example.test"], "connect_hosts": ["unpkg.example.test", "cdn.jsdelivr.net"]},
}


def test_the_policy_is_one_anton_accepts():
    policy = preview_policy()
    assert policy["version"] == 1
    for page in ("static", "live_app"):
        lists = policy[page]
        assert lists["script_hosts"], page
        # anton fetches data files such as the world atlas from the first script host.
        assert lists["script_hosts"][0] in lists["connect_hosts"], page
        assert all(_HOST.fullmatch(host) for hosts in lists.values() for host in hosts), page


def test_anton_reads_the_policy_as_its_own_default():
    anton_policy = pytest.importorskip("anton.core.artifacts.preview_policy")
    assert anton_policy.parse_preview_policy(preview_policy()) == anton_policy.DEFAULT


def test_each_turn_gets_its_own_copy():
    preview_policy()["static"]["connect_hosts"].append("evil.example.test")
    assert "evil.example.test" not in preview_policy()["static"]["connect_hosts"]


def test_the_draft_host_allows_every_data_host_and_limits_nothing_else(monkeypatch):
    monkeypatch.setattr(policy_module, "_PREVIEW_POLICY", _WIDER)
    directives = {part.split()[0]: part.split()[1:] for part in draft_csp("https://web.test").split("; ")}
    assert directives["connect-src"] == [
        "'self'", "https://cdn.jsdelivr.net", "https://tiles.example.test", "https://unpkg.example.test",
    ]
    # Scripts, styles and images are unrestricted, so every host the policy names for them loads.
    assert not {"default-src", "script-src", "style-src", "img-src"} & directives.keys()
    assert connect_hosts() == ["cdn.jsdelivr.net", "tiles.example.test", "unpkg.example.test"]


def test_a_cloud_turn_request_carries_the_policy(monkeypatch):
    assert _producer_params(monkeypatch)["preview_policy"] == preview_policy()


@dataclasses.dataclass
class _NewConfig:
    preview_policy: object = None


@dataclasses.dataclass
class _OldConfig:
    brand: object = None


def _anton_parser(monkeypatch, parse) -> None:
    module = types.ModuleType("anton.core.artifacts.preview_policy")
    module.parse_preview_policy = parse
    monkeypatch.setitem(sys.modules, "anton.core.artifacts.preview_policy", module)


def test_an_in_process_turn_gets_the_policy_parsed_by_anton(monkeypatch):
    seen = []
    _anton_parser(monkeypatch, lambda value: seen.append(value) or "parsed")
    assert preview_policy_kwargs(_NewConfig) == {"preview_policy": "parsed"}
    assert seen == [preview_policy()]


def test_an_older_anton_gets_no_policy(monkeypatch):
    _anton_parser(monkeypatch, lambda value: "parsed")
    assert preview_policy_kwargs(_OldConfig) == {}
    monkeypatch.setitem(sys.modules, "anton.core.artifacts.preview_policy", None)
    assert preview_policy_kwargs(_NewConfig) == {}


def test_an_anton_function_gets_the_policy_only_when_it_takes_it(monkeypatch):
    _anton_parser(monkeypatch, lambda value: "parsed")
    assert preview_policy_kwargs(lambda *, preview_policy=None: None) == {"preview_policy": "parsed"}
    assert preview_policy_kwargs(lambda *, brand=None: None) == {}


def test_a_parser_that_fails_never_fails_the_turn(monkeypatch):
    def broken(value):
        raise RuntimeError("boom")

    _anton_parser(monkeypatch, broken)
    assert preview_policy_kwargs(_NewConfig) == {}


def test_the_session_builder_passes_the_policy():
    from cowork.harnesses.anton_harness import harness

    assert "**preview_policy_kwargs(ChatSessionConfig)" in inspect.getsource(harness.AntonHarness._build_turn_session)
