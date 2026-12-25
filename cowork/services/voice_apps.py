"""Which installed app a voice request is for (ENG-5748).

"Set an alarm at 7am" names a purpose, not an app. The desktop app sends the
names of the apps installed on the computer (``installed_apps``) and opens any of
them, running or not. The server picks the app, in this order:

1. Memory: an earlier action or a lesson about this purpose that names an
   installed app ("operate_computer in Clock: set an alarm ...").
2. The decisions model: one choice among the likeliest ~15 installed apps
   (a purpose and lexical prefilter), plus ``no_app_needed`` and
   ``none_fits``.
3. The LLM: it gets the installed apps in its prompt and picks itself.

The pick goes into the round's open_app or operate_computer call, or to the
LLM as a one-line hint. Never raises.
"""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from cowork.handlers import jev_route
from cowork.services import computer_platform, tool_router, voice_tools

logger = logging.getLogger(__name__)

MAX_INSTALLED = 400
MAX_APP_CHARS = 120
MAX_CANDIDATES = 15
#: Below this the model's pick isn't used; the LLM picks from the list.
APP_THRESHOLD = 0.6
APP_TIMEOUT_S = 3.0
#: The installed apps the LLM sees in its prompt, at most.
MAX_PROMPT_APPS = 120

NO_APP = "no_app_needed"
NONE_FITS = "none_fits"

#: Purposes that name no app, stemmed (``voice_tools.stem``), and the apps
#: that serve them, likeliest first. Only names installed on the person's
#: computer are offered, so one table serves a Mac and a PC (ENG-5822):
#: Windows' own apps (File Explorer, Settings, Notepad) are never on a Mac,
#: and come after the Mac's, so a Mac's picks stay as they were.
PURPOSES: dict[str, tuple[str, ...]] = {
    "alarm": ("Clock", "Alarms"), "timer": ("Clock",), "stopwatch": ("Clock",), "wak": ("Clock",),
    "note": ("Notes", "Notion", "Obsidian", "Bear", "Evernote", "Sticky Notes", "Notepad"),
    "notes": ("Notes", "Notion", "Obsidian", "Sticky Notes"),
    "remind": ("Reminders", "Things 3", "Todoist", "OmniFocus"), "reminder": ("Reminders", "Things 3", "Todoist"),
    "todo": ("Reminders", "Things 3", "Todoist"), "jot": ("Notes", "Sticky Notes"), "write": ("Notes", "TextEdit", "Notepad"), "task": ("Reminders", "Things 3", "Todoist"),
    "meet": ("Calendar", "Zoom", "Microsoft Teams", "Google Meet", "FaceTime"),
    "meeting": ("Calendar", "Zoom", "Microsoft Teams", "FaceTime"),
    "event": ("Calendar", "Fantastical"), "calendar": ("Calendar", "Fantastical"), "schedul": ("Calendar", "Fantastical"),
    "appointment": ("Calendar", "Fantastical"),
    "call": ("FaceTime", "Zoom", "Phone", "WhatsApp", "Skype"), "video": ("FaceTime", "Zoom"),
    "messag": ("Messages", "WhatsApp", "Slack", "Signal", "Telegram"), "text": ("Messages", "WhatsApp"),
    "email": ("Mail", "Outlook", "Microsoft Outlook", "Spark", "Gmail"), "mail": ("Mail", "Outlook", "Microsoft Outlook"),
    "music": ("Music", "Spotify", "Media Player"), "song": ("Music", "Spotify", "Media Player"), "play": ("Music", "Spotify", "Podcasts"),
    "podcast": ("Podcasts", "Spotify"), "photo": ("Photos",), "pictur": ("Photos", "Preview"),
    "map": ("Maps", "Google Maps"), "direction": ("Maps",), "weather": ("Weather",),
    "calculat": ("Calculator",), "math": ("Calculator",), "contact": ("Contacts",),
    "brows": ("Safari", "Google Chrome", "Firefox", "Arc", "Microsoft Edge"),
    "browser": ("Safari", "Google Chrome", "Firefox", "Arc", "Microsoft Edge"),
    "web": ("Safari", "Google Chrome", "Firefox", "Arc", "Microsoft Edge"),
    "search": ("Safari", "Google Chrome", "Microsoft Edge"), "file": ("Finder", "File Explorer"),
    "folder": ("Finder", "File Explorer"),
    "document": ("Pages", "Microsoft Word", "TextEdit"), "spreadsheet": ("Numbers", "Microsoft Excel"),
    "slid": ("Keynote", "Microsoft PowerPoint"), "present": ("Keynote", "Microsoft PowerPoint"),
    "screenshot": ("Screenshot", "Snipping Tool"), "record": ("Voice Memos", "QuickTime Player", "Sound Recorder"), "memo": ("Voice Memos", "Notes"),
    "setting": ("System Settings", "Settings"), "wifi": ("System Settings", "Settings"),
    "bluetooth": ("System Settings", "Settings"),
    "translat": ("Translate",), "book": ("Books",), "news": ("News",), "stock": ("Stocks",),
    "terminal": ("Terminal", "iTerm", "Windows Terminal", "Command Prompt", "Windows PowerShell"), "cod": ("Visual Studio Code", "Xcode", "Cursor"),
}


@dataclass
class AppChoice:
    """The app the round is for: ``app`` (an installed name), or ``none_fits``
    / ``no_app_needed``, or nothing decided (the LLM picks)."""

    app: str = ""
    choice: str = ""
    source: str = ""  # named | memory | decision
    p: float | None = None
    candidates: list[str] = field(default_factory=list)
    ms: int = 0
    error: str = ""

    @property
    def none_fits(self) -> bool:
        return self.choice == NONE_FITS


def clean_installed(names: list[str] | None) -> list[str]:
    """The installed apps, deduplicated, without ".app" and blanks."""
    out: list[str] = []
    seen: set[str] = set()
    for name in names or ():
        name = re.sub(r"\.app$", "", " ".join(str(name).split()))[:MAX_APP_CHARS]
        if name and name.lower() not in seen:
            seen.add(name.lower())
            out.append(name)
    return out[:MAX_INSTALLED]


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", re.sub(r"\bto[- ]dos?\b", "todo", text.lower()))


#: A maker's name before an app's own ("Google Chrome" is "Chrome" when said); the own name is said alone.
_MAKERS = ("google", "microsoft", "mozilla", "apple")
#: Own names too common to stand for the app alone ("word" in a request is rarely Microsoft Word).
_COMMON_OWN = frozenset({"word", "edge", "maps", "meet", "photos", "notes", "mail", "music", "news", "home", "books"})


def _aliases(name: str) -> list[str]:
    """How the app is said: its name, and its own name without the maker's ("chrome" for Google Chrome)."""
    words = _words(name)
    out = [" ".join(words)]
    if len(words) >= 2 and words[0] in _MAKERS and " ".join(words[1:]) not in _COMMON_OWN:
        out.append(" ".join(words[1:]))
    return out


def named_app(request: str, installed: list[str]) -> str:
    """The installed app the request names itself ("open Zoom", "go to Chrome" for Google Chrome), longest name
    first; "" if none."""
    said = f" {' '.join(_words(request))} "
    for name in sorted(installed, key=len, reverse=True):
        if any(len(a) >= 3 and f" {a} " in said for a in _aliases(name)):
            return name
    return ""


def grounded(app: str, request: str, installed: list[str]) -> bool:
    """Whether *app* comes from what was said: the request names it (or its own name), or a purpose word or a
    word of its name in the request points at it. A decided app that isn't is never used."""
    if not app:
        return False
    if named_app(request, [app]):
        return True
    return app in candidates(request, installed, fill=False)


def _purposes(request: str) -> list[str]:
    """The apps the request's purpose words point at, likeliest first."""
    out: list[str] = []
    for word in _words(request):
        if word in voice_tools.STOP_WORDS:
            continue
        for key in dict.fromkeys((word, voice_tools.stem(word))):
            if key == "not":
                continue
            for app in PURPOSES.get(key, ()):
                if app not in out:
                    out.append(app)
    return out


def candidates(request: str, installed: list[str], most: int = MAX_CANDIDATES, fill: bool = True) -> list[str]:
    """The likeliest *most* installed apps for the request: the ones its
    purpose points at, then the ones whose name shares a word with it (and,
    with *fill*, the well-known apps on the computer after them)."""
    by_lower = {name.lower(): name for name in installed}
    out: list[str] = []
    for app in _purposes(request):
        if (name := by_lower.get(app.lower())) and name not in out:
            out.append(name)
    # Words of four letters or more: "not" isn't Notes, "set" isn't Settings.
    words = {w for w in voice_tools.hint_words(request) if len(w) >= 4}
    scored = sorted(
        ((voice_tools.relevance(name, words), name) for name in installed if name not in out),
        key=lambda t: -t[0],
    )
    out.extend(name for score, name in scored if score > 0)
    if out and fill:
        # Then the well-known apps on this computer, so a purpose word the table
        # lacks ("jot this down") still has its app among the choices.
        known = {app.lower() for apps in PURPOSES.values() for app in apps}
        out.extend(name for name in installed if name.lower() in known and name not in out)
    return out[:most]


def remembered_app(request: str, memories: list[Any], installed: list[str]) -> str:
    """An installed app that an earlier action or a lesson used for this
    purpose: the first memory that shares a purpose word with the request
    and names the app ("operate_computer in Clock: set an alarm ...")."""
    words = voice_tools.hint_words(request)
    if not words:
        return ""
    for memory in memories:
        text = str(getattr(memory, "text", memory))
        app = named_app(text, installed)
        if app and voice_tools.relevance(re.sub(re.escape(app), " ", text, flags=re.I), words) > 0:
            return app
    return ""


async def decide_app(access: tool_router.Access, request: str, apps: list[str]) -> AppChoice:
    """One choice among *apps*, ``no_app_needed`` and ``none_fits``, with p; never raises."""
    started = time.monotonic()
    out = AppChoice(candidates=list(apps))
    if access.target is None:
        out.error = "no_model"
        return out
    criteria = {app: f"Do it in {app}." for app in apps}
    criteria[NO_APP] = "It needs no app on the computer: a question, or work for Anton, or something about Cowork."
    criteria[NONE_FITS] = "It needs an app on the computer, but none of the listed apps can do it."
    payload = {
        "model": access.model,
        "state": {"the person's request": request, "apps installed on their computer": apps or ["(none match)"]},
        "questions": {"app": {
            "type": "choice",
            "instructions": "Which installed app on the person's computer should do what they ask?",
            "criteria": criteria,
        }},
    }
    try:
        body = await jev_route.forward_decision(access.target, payload, timeout_seconds=APP_TIMEOUT_S)
        answer = body["answers"]["app"]
        if answer["choice"] not in criteria:
            raise ValueError(answer["choice"])
        out.choice, out.p = answer["choice"], jev_route._probability(answer, answer["choice"])
        if out.choice in apps and (out.p or 0) >= APP_THRESHOLD:
            out.app, out.source = out.choice, "decision"
    except jev_route.DecisionFailed as failed:
        out.error = failed.error
    except Exception:
        out.error = "malformed_response"
    out.ms = int((time.monotonic() - started) * 1000)
    return out


async def choose(
    access: tool_router.Access | None, request: str, installed: list[str], memories: list[Any] | None = None,
) -> AppChoice:
    """The app for *request*: the one it names, else memory's, else the
    decisions model's among the prefiltered candidates. Nothing decided
    without candidates or a model: the LLM picks from the list."""
    if app := named_app(request, installed):
        return AppChoice(app=app, choice=app, source="named")
    if app := remembered_app(request, memories or [], installed):
        return AppChoice(app=app, choice=app, source="memory")
    apps = candidates(request, installed)
    if not apps and not _purposes(request):
        return AppChoice()  # nothing points at an app: no question, the LLM decides
    if access is None or access.target is None:
        return AppChoice(candidates=apps, error="no_model")
    decided = await decide_app(access, request, apps)
    if decided.app and not grounded(decided.app, request, installed):
        # Nothing said points at it (an app from an example, or a guess): never opened; the LLM picks.
        decided.app, decided.source, decided.error = "", "", "ungrounded"
    return decided


def installed_block(installed: list[str]) -> str:
    """The <installed_apps> block for the operator's prompt, as data."""
    if not installed:
        return ""
    shown = installed[:MAX_PROMPT_APPS]
    more = f" (and {len(installed) - len(shown)} more)" if len(installed) > len(shown) else ""
    names = ", ".join(re.sub(r"[<>\n]", " ", n) for n in shown)
    return f"<installed_apps>\n{names}{more}\n</installed_apps>"


def hint(choice: AppChoice | None, platform: str = computer_platform.DARWIN) -> str:
    """The one line the LLM gets about the round's app, on *platform*'s computer."""
    if choice is None:
        return ""
    if choice.app and choice.source != "named":
        return f"This request is for the installed app {choice.app}: use it in open_app or operate_computer."
    if choice.none_fits:
        return (
            f"No installed app on this {computer_platform.words(platform).computer} fits this request: say so "
            "plainly, naming what it was for."
        )
    return ""


def with_app(calls: list[dict[str, Any]], choice: AppChoice | None, installed: list[str]) -> list[dict[str, Any]]:
    """The round's open_app / operate_computer calls with the chosen app,
    where the call names no installed app (a purpose, or nothing)."""
    known = {n.lower() for n in installed}
    out = []
    for call in calls:
        name = call.get("name")
        key = "name" if name == "open_app" else "app" if name == "operate_computer" else None
        if key is not None:
            args = dict(call.get("arguments") or {})
            said = str(args.get(key) or "")
            if said and said.lower() not in known and (named := named_app(said, installed)):
                args[key] = named  # "Chrome" is the installed Google Chrome, whatever was decided
                call = {**call, "arguments": args}
            elif choice is not None and choice.app and said.lower() not in known:
                args[key] = choice.app
                call = {**call, "arguments": args}
        out.append(call)
    return out


def opening_line(calls: list[dict[str, Any]], choice: AppChoice | None) -> str:
    """"Let me open Clock." for a decided call into an app the person didn't name."""
    if choice is None or not choice.app or choice.source == "named":
        return ""
    # Not for operate_computer: the app's narrator says a computer task's start line (ENG-5822). The line names
    # the app the call opens, from its checked arguments: never another one.
    opened = [str((c.get("arguments") or {}).get("name") or "") for c in calls if c.get("name") == "open_app"]
    if opened and opened[0] == choice.app:
        return f"Let me open {choice.app}."
    return ""
