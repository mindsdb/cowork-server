"""Edits of one text: applied, undone, and carried over each other."""
from __future__ import annotations

import random

import pytest

from cowork.docs.model import DocError
from cowork.docs.text_ot import apply, check, cut, grown, invert, moved, transform

_CHARS = "abc 😀é\n"


def _text(r: random.Random, most: int = 12) -> str:
    return "".join(r.choice(_CHARS) for _ in range(r.randint(0, most)))


def _edit(r: random.Random, text: str) -> list:
    out, at = [], 0
    while r.random() < 0.8:
        chance = r.random()
        if chance < 0.4:
            out.append(_text(r, 2) + "x")
        elif at < len(text):
            n = r.randint(1, len(text) - at)
            at += n
            out.append(n if chance < 0.7 else {"d": n})
    return check(out)


def _cases(count: int):
    for seed in range(count):
        r = random.Random(seed)
        text = _text(r)
        yield r, text, _edit(r, text), _edit(r, text)


def test_two_edits_of_one_text_give_the_same_text_in_either_order():
    for _r, text, a, b in _cases(2000):
        assert apply(apply(text, a), transform(b, a, first=False)) == apply(apply(text, b), transform(a, b, first=True))


def test_undoing_an_edit_brings_the_text_back():
    for _r, text, a, _b in _cases(2000):
        assert apply(apply(text, a), invert(text, a)) == text


def test_an_edit_cut_at_a_place_changes_each_part_as_it_changed_the_whole():
    for r, text, a, _b in _cases(2000):
        at = r.randint(0, len(text))
        left, right = cut(a, at)
        assert apply(text[:at], left) + apply(text[at:], right) == apply(text, a)
        # The first part ends where the place went to.
        assert len(apply(text[:at], left)) == moved(a, at, after=at > 0)


def test_an_edit_knows_how_much_longer_it_makes_the_text():
    for _r, text, a, _b in _cases(500):
        assert len(apply(text, a)) - len(text) == grown(a)


def test_text_typed_inside_a_deleted_range_stays():
    assert transform([5, "X"], [3, {"d": 4}], first=False) == [3, "X"]


def test_first_decides_whose_text_goes_first():
    assert transform([1, "b"], [1, "a"], first=False) == [2, "b"]
    assert transform([1, "b"], [1, "a"], first=True) == [1, "b"]


def test_an_emoji_is_one_character():
    assert apply("😀 ok", [1, "!"]) == "😀! ok"


@pytest.mark.parametrize("given, shortest", [([3], []), (["a", 3], ["a"]), ([1, 2, "a"], [3, "a"]), ([], [])])
def test_an_edit_is_kept_in_its_shortest_form(given, shortest):
    assert check(given) == shortest and apply("text", shortest) == apply("text", given)


@pytest.mark.parametrize("bad", [[0], [-1], [True], [""], [{"d": 0}], [{"d": True}], [{"x": 1}], [1.5], "abc", None, {"d": 1}])
def test_what_is_not_an_edit_is_refused(bad):
    with pytest.raises(DocError) as refused:
        check(bad)
    assert refused.value.code == "bad_op"


def test_an_edit_longer_than_the_text_is_refused():
    with pytest.raises(DocError) as refused:
        apply("ab", [3, "x"])
    assert refused.value.code == "reload"
