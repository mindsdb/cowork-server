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


#: The two places a frame names the work item note's append, each as the base's frame wrote it while the sidecar
#: served no ``work_item_note_append``, and then as the head's frame writes it now that every work item's agent gets
#: the tool: a sentence that sends conclusions and evidence to the note, and the note as a skill's status line.
NOTE_APPEND_WORDS = (
    (
        "of investigation within each approved step. Report each step you reach",
        "of investigation within each approved step. Append your conclusions and evidence with "
        "`work_item_note_append`. Report each step you reach",
    ),
    ("a status line is a `step_done` progress report,", "a status line is `work_item_note_append`,"),
)
#: The start of a frame's line that reads the work item, which a launch's text holds only when it holds a frame.
FRAME_LINE = "Read the work item, its description and its gates"


def with_head_note_append(text: str, *, agent: str) -> str:
    """``text``, a launch's text from a base, with each mention of the note's append as the head's frame writes it
    for ``agent``. A text that holds no frame, such as a Codex tab's, stays as it is. So does Start work's frame:
    Start work's draft enters the description only at the person's Sign off, so the head's frame names no append
    there and keeps the base's words."""
    if FRAME_LINE not in text:
        return text
    for base, head in NOTE_APPEND_WORDS:
        assert text.count(base) == 1, f"the base's frame no longer holds the words this substitution replaces: {base}"
        if agent != "start_work":
            text = text.replace(base, head)
    return text
