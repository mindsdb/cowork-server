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


DESK = ["Google Chrome", "Terminal", "TextEdit", "Safari", "Clock", "Slack", "Microsoft Word"]


def test_an_apps_own_name_said_alone_names_it():
    assert voice_apps.named_app("Hey, can you go to Chrome", DESK) == "Google Chrome"
    # A common word never stands for the app alone.
    assert voice_apps.named_app("type the word hello", DESK) == ""


@pytest.mark.parametrize("installed", [DESK, ["Terminal", "TextEdit", "Safari"]])
async def test_go_to_chrome_never_becomes_terminal_or_textedit(monkeypatch, installed):
    from cowork.services import tool_router

    for wrong in ("Terminal", "TextEdit"):
        async def decide_app(access, request, apps, wrong=wrong):
            return voice_apps.AppChoice(app=wrong, choice=wrong, source="decision", p=0.95, candidates=apps)

        monkeypatch.setattr(voice_apps, "decide_app", decide_app)
        got = await voice_apps.choose(tool_router.Access(target=object(), model="m"), "Hey, can you go to Chrome", installed)
        assert got.app in ("Google Chrome", "") and got.app != wrong
        assert voice_apps.opening_line([{"name": "open_app", "arguments": {"name": "Google Chrome"}}], got) in ("", "Let me open Google Chrome.")


async def test_a_purpose_still_decides_its_app(monkeypatch):
    from cowork.services import tool_router

    async def decide_app(access, request, apps):
        return voice_apps.AppChoice(app="Clock", choice="Clock", source="decision", p=0.9, candidates=apps)

    monkeypatch.setattr(voice_apps, "decide_app", decide_app)
    got = await voice_apps.choose(tool_router.Access(target=object(), model="m"), "set an alarm at 7", DESK)
    assert (got.app, got.source) == ("Clock", "decision")


def test_the_opening_line_names_only_the_app_the_call_opens():
    chosen = voice_apps.AppChoice(app="TextEdit", choice="TextEdit", source="decision")
    assert voice_apps.opening_line([{"name": "open_app", "arguments": {"name": "Google Chrome"}}], chosen) == ""
    calls = voice_apps.with_app([{"name": "open_app", "arguments": {"name": "Chrome"}}], chosen, DESK)
    assert calls == [{"name": "open_app", "arguments": {"name": "Google Chrome"}}]
