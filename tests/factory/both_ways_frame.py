"""The launch frame's changes since the base commits of the both-ways fixtures that hold launch text.

A fixture holds its base commit's own output, so a later change to the frame's words is applied to the loaded base
here, never written into the fixture. Each substitution first asserts that the base holds the words it replaces.
"""

import json
import re

from cowork.factory.launch_frame import (
    CLAUDE_CODE_READS_APART, FACTORY_SAFETY_RULES, REVIEW_THREADS_TEXT, SIGN_OFF_STOP_TEXT, note_append_text,
)
from cowork.factory.shared_context import PLAN_SHARED_CONTEXT_INSTRUCTION, SHARED_CONTEXT_INSTRUCTION
from cowork.factory.starter_skills import (
    AGENT_SKILLS, FACTORY_PLUGIN_SKILL_PREFIX, SHARED_REVIEW_AGENTS, SHARED_REVIEW_SKILL,
)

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
            "This stop comes after Sign off, and only when the Project has a Linear team and the work item has no "
            "Linear ticket. Skip this step whenever no_ticket_at is set. On no_ticket, end your turn and never "
            "request the ticket again. Read the signed draft in signed_draft from `work_item_get` and call "
            "`linear_issue_create` with a short title you write for it, the full draft as description, and parent "
            "and part_label null. Only the window's separate Create the ticket decision publishes it. Reuse an existing Linear source. When you "
            "run again and `work_item_get` already shows your sign_off answered with decision sign_off, submit no new "
            "draft: report this step and create the ticket from its signed_draft.",
        ),
        (
            "On Sign off, Cowork offers Start Build. The summary carries the draft and what remains.",
            "When Create the ticket is due, Cowork returns you to the signed draft after Sign off. Call "
            "`linear_issue_create` and wait for the ticket decision before Cowork offers the next agent. "
            "Otherwise, as in a Project with no Linear team, Cowork offers the next agent at Sign off. "
            "The next agent is Build. The summary carries the draft and what remains.",
        ),
    )
    for before, after in pairs:
        base = _json_text(before)
        assert base in fixture, f"the base no longer holds the words this substitution replaces: {before}"
        fixture = fixture.replace(base, _json_text(after))
    return fixture


#: The words of the base's frame that the head's frame puts its one sentence on the work item note's append between,
#: as the base wrote them while the sidecar served no ``work_item_note_append``.
NOTE_APPEND_BETWEEN = ("of investigation within each approved step.", " Report each step you reach")
#: Claude Code's plan mode line, as the base's frame wrote it and as the head's frame writes it now that it names
#: appends beside step reports and saves.
PLAN_MODE_WORDS = ("make your step reports and saves after", "make your step reports, saves and appends after")
#: The start of a frame's line that reads the work item, which a launch's text holds only when it holds a frame.
FRAME_LINE = "Read the work item, its description and its gates"


def with_head_note_append(text: str, *, agent: str) -> str:
    """``text``, a launch's text from a base, with the note's append as the head's frame writes it for ``agent``:
    its one sentence on a few lines of what changed, before the agent's sign-off or, for Answer, which has none,
    before its hand-off (``note_append_text``), and Claude Code's plan mode line, which names appends. A text that
    holds no frame, such as a Codex tab's, stays as it is. Start work's draft enters the description only at the
    person's Sign off, so the head's Start work frame gains no sentence on the append, and only its plan mode line
    changes. A skill's status line stays a progress report, as the base's frame wrote it."""
    if FRAME_LINE not in text:
        return text
    before, after = NOTE_APPEND_BETWEEN
    base = before + after
    assert text.count(base) == 1, f"the base's frame no longer holds the words this substitution replaces: {base}"
    if agent != "start_work":
        text = text.replace(base, f"{before} {note_append_text(signs_off=agent != 'answer')}{after}")
    plan_base, plan_head = PLAN_MODE_WORDS
    assert text.count(plan_base) <= 1, f"the base's frame holds the plan mode line more than once: {plan_base}"
    return text.replace(plan_base, plan_head)


#: A frame's identity line up to its title, and what follows the title.
IDENTITY_TITLE = re.compile(r"(^You are the [^\n]*? agent on work item [^\n]*?\), \")([^\n]*)(\"\.(?: Your job skill is |$))", re.M)


def with_head_title_quotes(text: str) -> str:
    """A frame ``text`` with the title's own double quotes as the head writes them, single, so that the title can't
    close the quotes around it. A text that holds no frame stays as it is."""
    return IDENTITY_TITLE.sub(lambda line: line[1] + line[2].replace('"', "'") + line[3], text)


#: What Start work's hand-off summary carries, as the base's frame wrote it and as the head's frame writes it now that
#: its hand-off remarks go on its resume card and its draft alone becomes the ticket.
PLAN_HAND_OFF_WORDS = (
    "The summary carries the draft and what remains. Never start the next agent yourself.",
    ("The summary carries the ticket draft only. Never start the next agent yourself.\n"
     "Submit the ticket draft for sign-off. Save Plan's findings on the work item's shared findings page."),
)


#: The line every frame's last lines open with, before which the head puts Claude Code's read line.
REACH_OTHER_AGENTS = "Reach other agents only with `mail_send`"


def with_head_reads_apart(text: str) -> str:
    """A Claude Code frame ``text`` with the head's line that has the agent run reads in their own Bash call, right
    before the frame's last lines. Codex and the engine get no such line."""
    assert text.count(REACH_OTHER_AGENTS) == 1
    return text.replace(REACH_OTHER_AGENTS, f"{CLAUDE_CODE_READS_APART}\n{REACH_OTHER_AGENTS}")


def with_head_shared_review(text: str, *, agent: str) -> str:
    """A Build or Review frame ``text`` with the head's sentence that names the shared review skill, right after the
    job skill's name. Claude Code's frame names both skills with the plugin's prefix."""
    if agent not in SHARED_REVIEW_AGENTS:
        return text
    for prefix in (FACTORY_PLUGIN_SKILL_PREFIX, ""):
        job = f" Your job skill is {prefix}{AGENT_SKILLS[agent]}."
        if job in text:
            assert text.count(job) == 1
            return text.replace(job, f"{job} Load {prefix}{SHARED_REVIEW_SKILL} with it.")
    return text


#: What opens the base's stop after Review's sign-off, which the head no longer has.
ASK_FOR_REVIEWS_STOP = "- Ask for reviews (ask_for_reviews): "


def with_head_review_end(text: str, *, agent: str) -> str:
    """A Review frame ``text`` that ends at the sign-off stop, as the head's does: without the base's Ask for reviews
    stop, and with the head's line on the PR's threads right before the hand-off. Apply it after
    ``with_draft_pr_hand_off``, whose line comes first."""
    if agent != "review" or ASK_FOR_REVIEWS_STOP not in text:
        return text
    lines = [line for line in text.split("\n") if not line.startswith(ASK_FOR_REVIEWS_STOP)]
    at, = (index for index, line in enumerate(lines) if line.startswith("To hand off:"))
    return "\n".join([*lines[:at], REVIEW_THREADS_TEXT, *lines[at:]])


def with_head_plan_hand_off(fixture: str) -> str:
    """``fixture``, a base's JSON, with Start work's hand-off summary in the words the head's frame writes."""
    base, head = (_json_text(words) for words in PLAN_HAND_OFF_WORDS)
    assert base in fixture, "the base no longer holds Start work's hand-off summary this substitution replaces"
    return fixture.replace(base, head)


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


#: What the frame tells a writer Cowork does on Send back, as the base wrote it and as the head writes it now that a
#: Send back starts the agent's new attempt itself.
SEND_BACK_WORDS: tuple[tuple[str, str], ...] = (
    ("On Send back, Cowork offers a new Plan attempt with their note.",
     "On Send back, Cowork starts a new Plan attempt with their note."),
    ("On Send back, Cowork offers another attempt with the person's note.",
     "On Send back, Cowork starts another attempt with the person's note."),
)


def with_head_send_back(fixture: str) -> str:
    """``fixture``, a base's JSON read through ``with_head_names``, with what Cowork does on Send back in the head's
    words."""
    for before, after in SEND_BACK_WORDS:
        base = _json_text(before)
        assert base in fixture, f"the base no longer holds the words this substitution replaces: {before}"
        fixture = fixture.replace(base, _json_text(after))
    return fixture


def with_default_factory_instructions(text: str, *, agent: str) -> str:
    """Add the safety rules and default Shared context instruction after the captured role frame, and for Plan
    (``start_work``) its own paragraph after that instruction, as ``shared_context_instruction`` gives it."""
    paragraphs = text.split("\n\n") if text else []
    position = 1 if text.startswith("You are ") else 0
    shared = [SHARED_CONTEXT_INSTRUCTION, PLAN_SHARED_CONTEXT_INSTRUCTION] if agent == "start_work" else [
        SHARED_CONTEXT_INSTRUCTION]
    paragraphs[position:position] = [FACTORY_SAFETY_RULES, *shared]
    return "\n\n".join(paragraphs)
