"""scripts/check_window_proof_growth.py against a throwaway repository: a change
may add up to MAX_ADDED_PER_CHANGE window-proof routes, and no more."""

from __future__ import annotations

import subprocess

import pytest

from scripts import check_window_proof_growth as growth


def _pin(count: int) -> str:
    entries = "".join(f'    ("/api/v1/r{n}", ("POST",)): "reason {n}",\n' for n in range(count))
    return f"WINDOW_PROOF_REASONS: dict[tuple[str, tuple[str, ...]], str] = {{\n{entries}}}\n"


def _git(root, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository whose base commit pins 200 routes."""
    (tmp_path / "tests").mkdir()
    (tmp_path / growth.PIN).write_text(_pin(200), encoding="utf-8")
    _git(tmp_path, "init", "-q", "-b", "base")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-q", "-m", "base")
    monkeypatch.setattr(growth, "ROOT", tmp_path)
    return tmp_path


@pytest.mark.parametrize(("added", "code"), [
    (0, 0),
    (growth.MAX_ADDED_PER_CHANGE, 0),
    (growth.MAX_ADDED_PER_CHANGE + 1, 1),
    (-30, 0),
])
def test_a_change_may_add_up_to_the_limit(repo, capsys, added, code):
    (repo / growth.PIN).write_text(_pin(200 + added), encoding="utf-8")
    assert growth.main(["--base", "base"]) == code
    out = capsys.readouterr().out
    assert f"{200} at base, {200 + added} here" in out
    assert ("raise MAX_ADDED_PER_CHANGE" in out) == (code == 1)


def test_a_pin_that_is_not_a_plain_dict_is_refused():
    with pytest.raises(growth.PinUnreadable):
        growth.count_pinned_routes("WINDOW_PROOF_REASONS = {**OTHER, ('/a', ('POST',)): 'r'}\n")
    with pytest.raises(growth.PinUnreadable):
        growth.count_pinned_routes("OTHER = {}\n")


def test_both_assignment_forms_are_counted():
    assert growth.count_pinned_routes(_pin(3)) == 3
    assert growth.count_pinned_routes("WINDOW_PROOF_REASONS = {('/a', ('POST',)): 'r'}\n") == 1
