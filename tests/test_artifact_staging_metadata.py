"""metadata.json is merged by top-level key, never replaced whole."""
from __future__ import annotations

import pytest

from cowork.services.artifact_staging_metadata import merge_metadata


def test_a_new_artifact_takes_the_staged_copy_without_server_only_keys():
    staged = {"id": "1a2b3c4d" + "0" * 24, "title": "x", "stableId": "y", "name": "Report", "primary": "index.html"}

    assert merge_metadata(None, staged, {}, new=True) == {
        "id": "1a2b3c4d" + "0" * 24, "name": "Report", "primary": "index.html",
    }


def test_an_existing_artifact_without_shared_metadata_is_never_merged_from_the_reference():
    reference = {"id": "forged-in-base", "title": "x", "name": "R"}

    with pytest.raises(ValueError):
        merge_metadata(None, {"id": "forged", "name": "S"}, reference)


def test_only_keys_the_turn_changed_come_from_the_staged_copy():
    reference = {"name": "Report", "description": "old", "primary": "index.html"}
    shared = {"name": "Renamed in the UI", "description": "old", "primary": "export.pdf"}
    staged = {"name": "Report", "description": "new", "primary": "index.html"}

    merged = merge_metadata(shared, staged, reference)

    assert merged == {"name": "Renamed in the UI", "description": "new", "primary": "export.pdf"}


def test_a_key_the_turn_removed_is_removed():
    merged = merge_metadata({"name": "R", "port": 8000}, {"name": "R"}, {"name": "R", "port": 8000})

    assert merged == {"name": "R"}


def test_server_keys_stay_from_the_shared_root():
    shared = {"id": "full-id-1", "title": "Mail title", "name": "R"}
    staged = {"id": "forged", "title": "x", "stableId": "y", "name": "R"}

    merged = merge_metadata(shared, staged, {"id": "short", "name": "R"})

    assert merged == {"id": "full-id-1", "title": "Mail title", "name": "R"}


def test_provenance_keeps_every_conversations_entry():
    shared = {"provenance": [{"conversation": "a", "turns": 1}, {"conversation": "b", "turns": 4}]}
    staged = {"provenance": [{"conversation": "a", "turns": 2}]}

    merged = merge_metadata(shared, staged, {"provenance": [{"conversation": "a", "turns": 1}]})

    assert merged["provenance"] == [{"conversation": "a", "turns": 2}, {"conversation": "b", "turns": 4}]


def test_a_new_conversations_provenance_entry_is_appended():
    shared = {"provenance": [{"conversation": "a"}]}
    staged = {"provenance": [{"conversation": "a"}, {"conversation": "c"}]}

    assert merge_metadata(shared, staged, shared)["provenance"] == [{"conversation": "a"}, {"conversation": "c"}]


def test_other_conversations_entries_are_not_rolled_back_to_the_checkout():
    shared = {"provenance": [{"conversation": "b", "turns": 5}]}
    reference = {"provenance": [{"conversation": "b", "turns": 1}]}
    staged = {"provenance": [{"conversation": "b", "turns": 1}, {"conversation": "a", "turns": 1}]}

    merged = merge_metadata(shared, staged, reference)

    assert merged["provenance"] == [{"conversation": "b", "turns": 5}, {"conversation": "a", "turns": 1}]


def test_merging_twice_changes_nothing():
    shared = {"name": "R", "provenance": [{"conversation": "a"}]}
    staged = {"name": "S", "provenance": [{"conversation": "a", "turns": 2}]}
    once = merge_metadata(shared, staged, {"name": "R"})

    assert merge_metadata(once, staged, staged) == once
