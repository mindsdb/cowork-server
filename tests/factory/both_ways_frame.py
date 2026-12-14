"""The launch frame's changes since the base commits of the both-ways fixtures that hold launch text.

A fixture holds its base commit's own output, so a later change to the frame's words is applied to the loaded base
here, never written into the fixture. Each substitution first asserts that the base holds the words it replaces.
"""

import json

from cowork.factory.launch_frame import SIGN_OFF_STOP_TEXT

#: Review's and PR review's sign-off stop as the base's frame wrote it, before Sign off sent its agent a line.
BASE_SIGN_OFF_STOP_TEXT = (
    'After your checks, call `step_done` with agent_step "sign_off", a summary and no next, then end your turn. On '
    "your next turn, read sign_off with `work_item_get`. Go on only after Sign off; on Send back, stop."
)


def _json_text(text: str) -> str:
    """``text`` as a JSON string's body holds it."""
    return json.dumps(text)[1:-1]


def with_head_sign_off_stop(fixture: str) -> str:
    """``fixture``, a base's JSON, with each sign-off stop in the words the head's frame writes."""
    base, head = _json_text(BASE_SIGN_OFF_STOP_TEXT), _json_text(SIGN_OFF_STOP_TEXT)
    assert base in fixture, "the base no longer holds the sign-off stop this substitution replaces"
    return fixture.replace(base, head)
