"""Which computer the desktop app's helper drives (ENG-5822): one voice agent, two helpers.

The voice agent's behaviour (its prompts, routing, step loop and evals) is the
same on a Mac and on Windows. Only the helper that reads the screen and acts
differs, and it says which it is when the desktop app registers the bridge
(``platform``: ``"darwin"`` or ``"win32"``, held by
``cowork.common.settings.runtime_credential``). The few words that must differ
between the two (what the computer is called, a key's name) come from the one
small table here; everything else is shared. A bridge that names no platform,
or one this server doesn't know, reads as a Mac: the only helper there was
before Windows.
"""

from __future__ import annotations

from dataclasses import dataclass

from cowork.common.settings.runtime_credential import get_computer_bridge

DARWIN = "darwin"
WIN32 = "win32"
PLATFORMS = frozenset({DARWIN, WIN32})


@dataclass(frozen=True)
class Words:
    """The words a prompt or message uses for the person's computer."""

    #: What the computer is called: "on their Mac", "Talking to your PC".
    computer: str


WORDS: dict[str, Words] = {
    DARWIN: Words(computer="Mac"),
    WIN32: Words(computer="PC"),
}


def normalize(platform: str | None) -> str:
    """*platform* when this server knows it, else ``darwin``."""
    return platform if platform in PLATFORMS else DARWIN


def current() -> str:
    """The registered helper's platform, ``darwin`` when none is registered."""
    bridge = get_computer_bridge()
    return normalize(bridge.platform if bridge is not None else None)


def words(platform: str | None = None) -> Words:
    """*platform*'s words; the registered helper's when *platform* is None."""
    return WORDS[normalize(platform) if platform is not None else current()]
