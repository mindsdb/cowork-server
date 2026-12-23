"""Turns pass the desktop's page checker, and only to an anton that takes one."""

from __future__ import annotations

import dataclasses
import sys

import anton.core.session as session_module
import pytest

from cowork.harnesses.anton_harness import harness
from cowork.page_checker import BROWSER_ENV_VAR, page_checker_kwargs
from tests._turns import built_turn


@dataclasses.dataclass
class _NewConfig:
    page_checker: object = None


@dataclasses.dataclass
class _OldConfig:
    brand: object = None


async def test_a_turn_passes_the_checker(monkeypatch, tmp_path):
    checker, got = object(), []

    class Config(session_module.ChatSessionConfig):
        def __init__(self, *, page_checker=None, **kwargs):
            got.append(page_checker)
            super().__init__(**kwargs)

    monkeypatch.setattr(session_module, "ChatSessionConfig", Config)
    monkeypatch.setattr(
        harness, "page_checker_kwargs", lambda target: {"page_checker": checker} if target is Config else {},
    )
    async with built_turn(monkeypatch=monkeypatch, tmp_path=tmp_path, scope=None):
        pass
    assert got == [checker]


def test_an_older_anton_gets_none(monkeypatch):
    monkeypatch.setenv(BROWSER_ENV_VAR, sys.executable)
    assert page_checker_kwargs(_OldConfig) == {}
    # It has no page_checker module either, so the checker's own import fails.
    monkeypatch.setitem(sys.modules, "cowork.services.desktop_page_checker", None)
    assert page_checker_kwargs(_NewConfig) == {}


@pytest.mark.parametrize("value", [None, ""])
def test_a_server_the_app_did_not_start_supplies_none(monkeypatch, value):
    monkeypatch.delenv(BROWSER_ENV_VAR, raising=False)
    if value is not None:
        monkeypatch.setenv(BROWSER_ENV_VAR, value)
    assert page_checker_kwargs(_NewConfig) == {}
