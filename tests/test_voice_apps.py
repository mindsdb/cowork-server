"""Which installed app a voice request is for (voice_apps, ENG-5748)."""

from __future__ import annotations

import pytest

from cowork.services import voice_apps

INSTALLED = ["Clock", "Notes", "Calendar", "Zoom", "Reminders", "Safari", "Slack", "Microsoft Teams", "FaceTime"]


@pytest.mark.parametrize(("request_", "first"), [
    ("set an alarm at 7am", "Clock"),
    ("wake me up at six", "Clock"),
    ("take a note that the rent is due", "Notes"),
    ("schedule a meeting with Ana tomorrow", "Calendar"),
    ("remind me to buy milk", "Reminders"),
])
def test_a_purpose_points_at_its_apps(request_, first):
    assert voice_apps.candidates(request_, INSTALLED)[0] == first


def test_only_installed_apps_are_candidates_and_do_not_isnt_notes():
    assert voice_apps.candidates("set an alarm", ["Notes", "Safari"]) == []
    # "not" isn't a purpose: the call apps lead, the rest only pad the choice.
    assert voice_apps.candidates("do not call me", INSTALLED)[:2] == ["FaceTime", "Zoom"]
    assert voice_apps.candidates("jot this down: call the plumber", INSTALLED)[:3] == ["Notes", "FaceTime", "Zoom"]


def test_the_app_a_request_names_wins():
    assert voice_apps.named_app("open microsoft teams please", INSTALLED) == "Microsoft Teams"
    assert voice_apps.named_app("set an alarm", INSTALLED) == ""


def test_memory_names_an_app_used_for_the_same_purpose():
    memories = ["open_app Slack -> opened", "operate_computer in Clock: set an alarm for 6am -> done"]
    assert voice_apps.remembered_app("set an alarm for 7", memories, INSTALLED) == "Clock"
    assert voice_apps.remembered_app("take a note", memories, INSTALLED) == ""


def test_the_chosen_app_goes_into_calls_that_name_none_installed():
    choice = voice_apps.AppChoice(app="Clock", choice="Clock", source="decision")
    calls = [
        {"id": "1", "name": "open_app", "arguments": {"name": "Alarm"}},
        {"id": "2", "name": "operate_computer", "arguments": {"goal": "set an alarm"}},
        {"id": "3", "name": "open_app", "arguments": {"name": "Slack"}},
    ]
    out = voice_apps.with_app(calls, choice, INSTALLED)
    assert [c["arguments"] for c in out] == [{"name": "Clock"}, {"goal": "set an alarm", "app": "Clock"}, {"name": "Slack"}]
    assert voice_apps.opening_line(out, choice) == "Let me open Clock."


async def test_no_purpose_no_question():
    asked = await voice_apps.choose(None, "what's the capital of France", INSTALLED)
    assert asked.app == "" and asked.choice == "" and asked.error == ""


def test_installed_names_are_cleaned():
    assert voice_apps.clean_installed(["Clock.app", " Notes ", "clock", "", "Zoom"]) == ["Clock", "Notes", "Zoom"]
