"""Whether this run's anton must have `anton.core.artifacts.bundle` (ENG-5509).

The multi-file security tests need anton's bundle module. Until the lock moves
to an anton that ships it they skip; from then on a missing module is a
failure, never a skip, so CI can't go green with those tests silently off.

The lock's anton floor decides: the module first ships in an anton newer
than LAST_ANTON_WITHOUT_BUNDLE, so a floor above it must have it.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest
from packaging.version import Version

#: The newest anton floor this server pinned before mindsdb/anton#964.
LAST_ANTON_WITHOUT_BUNDLE = Version("2.26.12.15.1rc2")

_FLOOR = re.compile(r'"anton-agent>=([^,"]+)')


def anton_floor() -> Version:
    text = (Path(__file__).parents[2] / "pyproject.toml").read_text(encoding="utf-8")
    found = _FLOOR.search(text)
    assert found, "pyproject.toml names no anton-agent floor"
    return Version(found.group(1))


def lock_requires_bundle() -> bool:
    return anton_floor() > LAST_ANTON_WITHOUT_BUNDLE


def require_bundle() -> None:
    """Skip while the lock predates the bundle module; fail once it doesn't."""
    if importlib.util.find_spec("anton.core.artifacts.bundle") is not None:
        return
    if lock_requires_bundle():
        pytest.fail(
            f"anton {anton_floor()} is locked but has no anton.core.artifacts.bundle: "
            "the multi-file security tests must run"
        )
    pytest.skip("the locked anton predates anton.core.artifacts.bundle (mindsdb/anton#964)", allow_module_level=True)
