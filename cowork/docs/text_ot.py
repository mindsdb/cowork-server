"""Edits of one text: a list read left to right, as the ot-text-unicode library writes them.

A number skips that many characters, a string is typed in, ``{"d": n}`` deletes n.
Characters are code points, as Python indexes them; the editor counts the same way.
"""

from __future__ import annotations

from typing import Any

from .model import DocError

Edit = list[Any]


def _length(part: Any) -> int:
    return part if isinstance(part, int) else len(part) if isinstance(part, str) else part["d"]


def _slice(part: Any, start: int, count: int) -> Any:
    if isinstance(part, int):
        return count
    return part[start:start + count] if isinstance(part, str) else {"d": count}


def _put(out: Edit, part: Any) -> None:
    """Add ``part``, joined to one of its kind before it."""
    if not _length(part):
        return
    last = out[-1] if out else None
    if type(last) is type(part):
        out[-1] = {"d": last["d"] + part["d"]} if isinstance(part, dict) else last + part
    else:
        out.append(part)


def _done(out: Edit) -> Edit:
    return out[:-1] if out and isinstance(out[-1], int) else out


def check(edit: Any) -> Edit:
    """``edit`` in its shortest form (no number at the end, no two alike in a row);
    DocError("bad_op") if it is not an edit."""
    ok = isinstance(edit, list) and all(
        (isinstance(p, int) and not isinstance(p, bool) and p > 0)
        or (isinstance(p, str) and p)
        or (isinstance(p, dict) and set(p) == {"d"} and isinstance(p["d"], int)
            and not isinstance(p["d"], bool) and p["d"] > 0)
        for p in edit)
    if not ok:
        raise DocError("bad_op", "a text edit is a list of numbers, strings and {\"d\": n}.")
    out: Edit = []
    for part in edit:
        _put(out, part)
    return _done(out)


def span(edit: Edit) -> int:
    """How long a text must be at least for ``edit`` to fit it."""
    return sum(_length(p) for p in edit if not isinstance(p, str))


def apply(text: str, edit: Edit) -> str:
    if span(edit) > len(text):
        raise DocError("reload", "this edit does not fit the text; read the doc again.")
    out, at = [], 0
    for part in edit:
        if isinstance(part, str):
            out.append(part)
            continue
        if isinstance(part, int):
            out.append(text[at:at + part])
        at += _length(part)
    return "".join(out) + text[at:]


def invert(text: str, edit: Edit) -> Edit:
    """What puts ``text`` back after ``edit`` was applied to it."""
    out: Edit = []
    at = 0
    for part in edit:
        if isinstance(part, str):
            _put(out, {"d": len(part)})
        elif isinstance(part, int):
            _put(out, part)
            at += part
        else:
            _put(out, text[at:at + part["d"]])
            at += part["d"]
    return _done(out)


class _Parts:
    """Reads an edit in pieces; past its end, everything is skipped over."""

    def __init__(self, edit: Edit) -> None:
        self._edit = edit
        self._n = 0
        self._used = 0

    def peek(self) -> Any:
        return self._edit[self._n] if self._n < len(self._edit) else None

    def take(self, most: int | None = None) -> Any:
        part = self.peek()
        if part is None:
            return most
        left = _length(part) - self._used
        count = left if most is None else min(left, most)
        piece = _slice(part, self._used, count)
        self._used += count
        if count == left:
            self._n, self._used = self._n + 1, 0
        return piece


def transform(edit: Edit, other: Edit, *, first: bool) -> Edit:
    """``edit``, once ``other`` is applied. ``first``: of two insertions at one
    place, whether this one's text goes before the other's."""
    out: Edit = []
    mine = _Parts(edit)
    for part in other:
        if isinstance(part, str):
            if first and isinstance(mine.peek(), str):
                _put(out, mine.take())
            _put(out, len(part))
            continue
        left = _length(part)
        while left:
            if isinstance(mine.peek(), str):
                _put(out, mine.take())
                continue
            piece = mine.take(left)
            left -= _length(piece)
            if isinstance(part, int):
                _put(out, piece)
    while mine.peek() is not None:
        _put(out, mine.take())
    return _done(out)


def grown(edit: Edit) -> int:
    """How much longer the text is after ``edit``; negative when it is shorter."""
    return sum(len(p) if isinstance(p, str) else -p["d"] for p in edit if not isinstance(p, int))


def moved(edit: Edit, at: int, *, after: bool) -> int:
    """Where position ``at`` is once ``edit`` is applied. ``after``: whether text
    typed exactly there goes before it."""
    seen = out = 0
    for part in edit:
        if isinstance(part, str):
            if seen < at or after:
                out += len(part)
            continue
        step = min(_length(part), at - seen)
        seen += _length(part)
        if isinstance(part, int):
            out += step
        if seen > at:
            return out
    return out + max(0, at - seen)


def cut(edit: Edit, at: int) -> tuple[Edit, Edit]:
    """``edit`` for the text before ``at`` and for the text from ``at`` on. What is typed
    exactly there stays in the first part, unless that part is empty."""
    left: Edit = []
    right: Edit = []
    seen = 0
    for part in edit:
        if isinstance(part, str):
            _put(left if seen < at or (seen == at and at) else right, part)
            continue
        size = _length(part)
        before = max(0, min(size, at - seen))
        _put(left, _slice(part, 0, before))
        _put(right, _slice(part, before, size - before))
        seen += size
    return _done(left), _done(right)
