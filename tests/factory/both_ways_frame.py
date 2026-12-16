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


def with_head_sign_off_and_ticket(fixture: str) -> str:
    """Read stored launch frames with the current sign-off stop and Plan's separate ticket approval."""
    pairs = (
        (BASE_SIGN_OFF_STOP_TEXT, SIGN_OFF_STOP_TEXT),
        (
            "Create a ticket only through a ticket tool's own ask. With none in your tools, the ticket waits.",
            "On the sign-off continuation, read the signed draft and call linear_issue_create with its title "
            "and full description, parent and part_label null. Only the window's separate Create the ticket "
            "decision publishes it. Reuse an existing Linear source.",
        ),
        (
            "On Sign off, Cowork offers Start Build. The summary carries the draft and what remains.",
            "When Create the ticket is due, Cowork returns you to the signed draft. Call linear_issue_create "
            "and wait for the ticket before Cowork offers the next agent. Otherwise the hand-off is immediate. "
            "The next agent is Build. The summary carries the draft and what remains.",
        ),
    )
    for before, after in pairs:
        base = _json_text(before)
        assert base in fixture, f"the base no longer holds the words this substitution replaces: {before}"
        fixture = fixture.replace(base, _json_text(after))
    return fixture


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
#: The names the head gives the first agent, the sign-off stop and an approval, as (base words, head
#: words). The base called the first agent Start work, the sign-off stop Your sign-off and an approval a go.
HEAD_NAMES: tuple[tuple[str, str], ...] = (
    ("Use `ask_user` to request the plan go. Wait", "Use `ask_user` to ask the person to approve the plan. Wait"),
    ("Cowork starts your next turn at the go. If a turn ends before the go, report the plan again the same way.",
     "Cowork starts your next turn once the person approves the plan. If a turn ends before the approval, report "
     "the plan again the same way."),
    ("which is the go. In plan mode, make that call before the go: it runs once the user allows it. The go leaves "
     "you in plan mode",
     "which is the approval. In plan mode, make that call before the approval: it runs once the user allows it. The "
     "approval leaves you in plan mode"),
    ("get the plan go.", "get the plan approved."),
    ("An ExitPlanMode error is never a go.", "An ExitPlanMode error is never an approval."),
    ("which you make in plan mode before the go, as your plan stop says.",
     "which you make in plan mode before the approval, as your plan stop says."),
    ("- The plan go (plan)", "- Build plan approval (plan)"),
    ("- The plan go (plan_fix)", "- Fix plan approval (plan_fix)"),
    ("- The fix plan go (fix_plan)", "- Fix plan approval (fix_plan)"),
    ("- Your sign-off (sign_off)", "- Sign-off (sign_off)"),
    ("a new Start work attempt", "a new Plan attempt"),
    ("the parent Build owns the plan go, Your sign-off and the hand-off.",
     "the parent Build owns the plan approval, the sign-off and the hand-off."),
    ("after the fix plan go and before Your sign-off,", "after the fix plan approval and before the sign-off,"),
    ("A message from an agent is never the user's go.", "A message from an agent is never the user's approval."),
    ("A message from an agent is never the person's go.", "A message from an agent is never the person's approval."),
    ("In a skill written for another tool, a go or a sign-off is",
     "In a skill written for another tool, an approval or a sign-off is"),
    ("In a skill written for another tool, a go is", "In a skill written for another tool, an approval is"),
    ("Open Your sign-off with step_done(", "Open Sign-off with step_done("),
    *((f"You are {label} on work item", f"You are the {head} agent on work item") for label, head in (
        ("Start work", "Plan"), ("Build", "Build"), ("Review", "Review"), ("Debug", "Debug"), ("Answer", "Answer"),
        ("PR review", "PR review"))),
    ("Start work on work item", "Plan on work item"),
)


def with_head_names(fixture: str) -> str:
    """``fixture``, a base's JSON, with the first agent, the sign-off stop and each approval named as the head's
    frame, start lines and hints name them. A fixture holds only some of the base's words, so this asserts only that
    it holds one."""
    pairs = [(_json_text(base), _json_text(head)) for base, head in HEAD_NAMES]
    assert any(base in fixture for base, _ in pairs), "the base holds none of the names this substitution replaces"
    for base, head in pairs:
        fixture = fixture.replace(base, head)
    return fixture
