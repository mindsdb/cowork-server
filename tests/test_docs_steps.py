"""How a late edit is carried over what others did: the shared examples, and runs by chance."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from doc_merge_sim import World, after, key, simulate, undo

from cowork.docs import steps as steps_mod
from cowork.docs.model import DocError
from cowork.docs.steps import kind, run, shift

_EXAMPLES = json.loads((Path(__file__).parent / "data" / "doc_merge_examples.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("example", _EXAMPLES["examples"], ids=lambda e: e["name"])
def test_a_shared_example(example):
    tab = after({"id": "t", "title": "T", "blocks": example["tab"]}, example["first"])
    if "refused" in example:
        with pytest.raises(DocError) as refused:
            shift(example["late"], example["first"], first=False)
        assert refused.value.code == example["refused"]
        return
    late, _ = shift(example["late"], example["first"], first=False)
    assert after(tab, late)["blocks"] == example["result"]


@pytest.mark.parametrize("deletes", [False, True])
def test_people_editing_at_once_end_with_one_doc_and_all_their_text(deletes):
    for seed in range(200):
        assert simulate(seed, deletes=deletes) == [], f"seed {seed}"


def _orders(seed: int, *, most: int):
    """The doc two messages leave in either order; None when one refuses the other."""
    world = World(seed)
    tab = {"id": "t", "title": "T", "blocks": [world.block(world.typed(0, 4)) for _ in range(3)]}
    a, b = world.message(tab, most=most), world.message(tab, most=most)
    try:
        a_late, b_late = shift(a, b, first=True)
    except DocError:
        return None
    return key(after(tab, a + b_late)), key(after(tab, b + a_late))


def test_two_steps_give_one_doc_in_either_order():
    pairs = [got for seed in range(5000) if (got := _orders(seed, most=1)) is not None]
    assert len(pairs) > 3000 and all(one == other for one, other in pairs)


def test_two_messages_give_the_same_blocks_in_either_order():
    """Several steps may leave two neighbours the other way round; the text is the same."""
    pairs = [got for seed in range(3000) if (got := _orders(seed, most=3)) is not None]
    assert all(sorted(one) == sorted(other) for one, other in pairs)
    assert sum(one != other for one, other in pairs) <= 5


def test_undoing_a_message_brings_the_doc_back():
    for seed in range(500):
        world = World(seed)
        tab = {"id": "t", "title": "T", "blocks": [world.block(world.typed(0, 4)) for _ in range(3)]}
        done = world.message(tab)
        assert key(after(after(tab, done), undo(tab, done))) == key(tab)


def test_a_broken_rule_is_caught(monkeypatch):
    """The runs by chance are worth something: a merge that forgets what was typed before it."""
    real = steps_mod._merge

    def broken(step, other, by, first):
        return [step] if by == "edit" else real(step, other, by, first)

    monkeypatch.setattr(steps_mod, "_merge", broken)
    with pytest.raises(DocError):
        for seed in range(200):
            assert simulate(seed, deletes=False) == []


def test_steps_leave_the_blocks_they_were_given_alone():
    """A tab may share its blocks with the doc before the edit."""
    blocks = [{"id": "a", "type": "paragraph", "text": "one"}]
    tab = {"id": "t", "title": "T", "blocks": list(blocks)}
    run(tab, [{"edit": "a", "field": "text", "ops": ["X"]}, {"split": "a", "at": 1, "block": {"id": "n", "type": "paragraph"}}])
    assert blocks == [{"id": "a", "type": "paragraph", "text": "one"}]
    assert key(tab) == [("a", "X"), ("n", "one")]


@pytest.mark.parametrize("step, code", [
    ({"edit": "a", "field": "text", "ops": [9, "X"]}, "reload"),
    ({"split": "a", "at": 9, "block": {"id": "n", "type": "paragraph"}}, "reload"),
    ({"merge": "b", "to": "a", "at": 2, "len": 3, "tail": 0}, "reload"),
    ({"edit": "gone", "field": "text", "ops": ["X"]}, "gone"),
    ({"edit": "a", "field": "code", "ops": ["X"]}, "gone"),
    ({"edit": "d", "field": "text", "ops": ["X"]}, "gone"),
    ({"merge": "d", "to": "a", "at": 3, "len": 0, "tail": 0}, "gone"),
])
def test_a_step_that_does_not_fit_the_doc_is_refused(step, code):
    tab = {"id": "t", "title": "T", "blocks": [{"id": "a", "type": "paragraph", "text": "one"},
                                               {"id": "b", "type": "paragraph", "text": "two"}, {"id": "d", "type": "divider"}]}
    with pytest.raises(DocError) as refused:
        run(tab, [step])
    assert refused.value.code == code


def test_every_kind_of_step_has_an_example():
    used = {kind(s) for e in _EXAMPLES["examples"] for s in e["first"] + e["late"]}
    assert used == {"add", "edit", "split", "merge", "rm"}
