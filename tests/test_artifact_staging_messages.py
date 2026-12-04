"""What a turn's user reads about artifacts a commit did not save."""
from __future__ import annotations

import pytest

from cowork.services import artifact_staging_messages as messages
from cowork.services.artifact_commit import SlugCommit
from cowork.services.artifact_staging_messages import not_saved_lines, owner_names
from cowork.services.mindshub_people import OrgMember


def test_every_refusal_reason_has_its_line():
    results = [
        SlugCommit("a", "refused", reason="not_owner", owner_id="u2", name="Sales"),
        SlugCommit("b", "refused", reason="no_owner", name="Ops"),
        SlugCommit("c", "refused", reason="deleted"),
        SlugCommit("d", "refused", reason="invalid_staging", detail="more than 5000 files", name="Big"),
        SlugCommit("e", "refused", reason="invalid_target", detail="a link stands there", name="Odd"),
        SlugCommit("f", "failed", name="Busy"),
        SlugCommit("g", "saved", name="Fine"),
        SlugCommit("h", "unchanged", silent=True),
    ]

    assert not_saved_lines(results, {"u2": "Ann"}) == [
        "Not saved: 'Sales' belongs to Ann. Nothing in it was changed.",
        "Not saved: 'Ops' has no owner, so it can't be changed here.",
        "Not saved: 'c' was deleted while this turn was running.",
        "Not saved: 'Big' could not be saved (more than 5000 files).",
        "Not saved: 'Odd' could not be saved (a link stands there).",
        "Not saved yet: 'Busy' could not be saved. Saving is retried automatically.",
    ]


def test_skipped_paths_are_named_and_a_long_list_is_cut():
    skipped = tuple(f"link{i}" for i in range(12))

    [line] = not_saved_lines([SlugCommit("a", "saved", name="Data", skipped=skipped)], {})

    assert line == (
        "Not saved in 'Data': link0, link1, link2, link3, link4, link5, link6, link7, link8, link9 and 2 more"
        " (links and special files are not saved)."
    )


def test_an_unknown_owner_is_another_member():
    [line] = not_saved_lines([SlugCommit("a", "refused", reason="not_owner", owner_id="u9", name="S")], {})

    assert line == "Not saved: 'S' belongs to another member. Nothing in it was changed."


async def test_owner_names_come_from_the_member_directory(monkeypatch):
    async def members(*, bearer_token, ids):
        return [OrgMember(id="U2", name="Ann", email="ann@example.com"), OrgMember(id="u3", name="", email="bo@example.com")]

    monkeypatch.setattr(messages, "org_members_by_ids", members)

    assert await owner_names(bearer_token="t", owner_ids={"u2", "u3", "u4"}) == {
        "u2": "Ann", "u3": "bo@example.com", "u4": "another member",
    }


@pytest.mark.parametrize("answer", [None, RuntimeError("down")])
async def test_owner_names_fall_back_when_the_directory_does_not_answer(monkeypatch, answer):
    async def members(*, bearer_token, ids):
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(messages, "org_members_by_ids", members)

    assert await owner_names(bearer_token="t", owner_ids={"u2"}) == {"u2": "another member"}


async def test_no_owner_ids_ask_nothing(monkeypatch):
    async def members(**kwargs):
        raise AssertionError("asked")

    monkeypatch.setattr(messages, "org_members_by_ids", members)

    assert await owner_names(bearer_token="", owner_ids=set()) == {}
