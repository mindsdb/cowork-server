"""The packaged starter bundle for each Factory work kind and agent."""

from collections.abc import Collection
from typing import TYPE_CHECKING, get_args

from cowork.factory.work_item_contracts import FlowAgent, WorkKind

if TYPE_CHECKING:
    from cowork.factory.ask_records import Harness


AGENT_SKILLS: dict[FlowAgent, str] = {
    "start_work": "start-work",
    "build": "kickoff-ticket",
    "review": "review-own-pr",
    "debug": "find-and-fix",
    "answer": "answer-question",
    "pr_review": "pr-review",
    "coordinator": "coordinator",
    "sub_session": "look-into",
}
#: The skill that Build and Review check a change with. Cowork puts it in their folder, and their frame has them load
#: it with their job skill (``launch_frame.agent_frame``), since no harness loads a skill that another one requires.
SHARED_REVIEW_SKILL = "cowork-review"
SHARED_REVIEW_AGENTS: frozenset[FlowAgent] = frozenset({"build", "review"})
KIND_SKILLS: dict[WorkKind, str] = {kind: kind.replace("_", "-") for kind in get_args(WorkKind)}
FACTORY_SKILL_SLUGS = frozenset((*KIND_SKILLS.values(), *AGENT_SKILLS.values(), SHARED_REVIEW_SKILL, "anton-git-pr", "findings-format",
                                 "work-item-format"))
# A personal copy records the packaged skill's identity in this flat metadata field.
FACTORY_BUILTIN_ORIGIN = "cowork.builtin"
#: The inline Claude Code plugin that carries these skills. Mirrors COWORK_PLUGIN_NAME in cowork's
#: src/main/factory/session-files.ts, which session-files.test.ts pins there and test_starter_skills.py pins here.
FACTORY_PLUGIN_NAME = "cowork-factory"
#: Claude Code names a plugin's skills "<plugin>:<skill>".
FACTORY_PLUGIN_SKILL_PREFIX = f"{FACTORY_PLUGIN_NAME}:"


def starter_skill_names(work_kind: WorkKind | None, flow_agent: FlowAgent) -> tuple[str, ...]:
    """A work item's agent gets its own role and shared guidance. Older items can lack a kind."""
    agent_skill = AGENT_SKILLS[flow_agent]
    if flow_agent == "coordinator":
        return (agent_skill,)
    if flow_agent == "sub_session":
        # Its kind's skill gives a stage its steps, and it runs none.
        return (agent_skill, "findings-format")
    names = [KIND_SKILLS[work_kind]] if work_kind is not None else []
    names.append(agent_skill)
    if flow_agent in SHARED_REVIEW_AGENTS:
        names.append(SHARED_REVIEW_SKILL)
    names.append("findings-format")
    if flow_agent in ("start_work", "build", "review", "debug"):
        names.append("work-item-format")
    return tuple(dict.fromkeys(names))


def role_skill_names(work_kind: WorkKind | None, flow_agent: FlowAgent) -> tuple[str, ...]:
    """The kind's skill and the agent's own skill, the two a start line names."""
    names = [KIND_SKILLS[work_kind]] if work_kind is not None and flow_agent != "sub_session" else []
    names.append(AGENT_SKILLS[flow_agent])
    return tuple(dict.fromkeys(names))


def factory_skills_reach(harness: "Harness") -> bool:
    """Whether a generated proposal can name skills before its worktree and winning role are known.
    A Codex tab gets its skill clause at the go, only if the Project will supply a Git worktree."""
    return harness != "codex_tab"


def skills_instruction(work_kind: WorkKind | None, flow_agent: FlowAgent, *, harness: "Harness") -> str:
    """The start line's words that name the agent's skills on ``harness``, or none where they don't reach. The
    Codex engine lists them by slug, and Claude Code under the plugin's prefix, so the line gives both names and
    holds when the person moves between those two at the go."""
    if not factory_skills_reach(harness):
        return ""
    names = role_skill_names(work_kind, flow_agent)
    plain = " and ".join(names)
    prefixed = " and ".join(FACTORY_PLUGIN_SKILL_PREFIX + name for name in names)
    return f"load your Factory skills {plain} (in Claude Code, {prefixed}) and follow them"


def launch_skills_instruction(
    *, line: str, role: str, work_kind: WorkKind | None, flow_agent: FlowAgent, harness: "Harness",
    generated_head: str | None = None, namespace_skill: bool = True, available_names: Collection[str] | None = None,
) -> str:
    """Resolve only the generated skill clause. Keep the person's approved instructions intact."""
    names = tuple(dict.fromkeys((*([KIND_SKILLS[work_kind]] if work_kind and flow_agent not in ("coordinator", "sub_session") else []), role)))
    if available_names is not None:
        names = tuple(name for name in names if name in available_names)
    if harness == "codex_tab":
        if not names or not generated_head or not line.startswith(generated_head):
            return line
        return f"{generated_head} Load your Factory skills {' and '.join(names)}." + line[len(generated_head):]
    if not names:
        return line.replace(skills_instruction(work_kind, flow_agent, harness=harness),
                            "follow the work item's instructions", 1).replace(", as start-work says.", ".", 1)
    if names == role_skill_names(work_kind, flow_agent) and namespace_skill:
        return line
    old = skills_instruction(work_kind, flow_agent, harness=harness)
    selected = " and ".join((FACTORY_PLUGIN_SKILL_PREFIX if harness == "claude_code" and namespace_skill else "") + n
                            for n in names)
    if old:
        line = line.replace(old, f"load your Factory skills {selected} and follow them", 1)
    if flow_agent == "start_work" and role != AGENT_SKILLS[flow_agent]:
        line = line.replace(", as start-work says.", f", as {role} says." if role in names else ".", 1)
    return line


#: When a Review agent reads the repository's facts, in the words of the review-own-pr and pr-review skills.
REVIEW_FACTS_TIMING = ("After you list your provisional findings, and only then, read the repository's facts with "
                       'memory_read (scope "repository") and check each finding against them.')


def review_facts_instruction(flow_agent: FlowAgent, *, harness: "Harness") -> str:
    """The start line's sentence that gives a Review or PR review agent its skill's time to read the repository's
    facts on a harness its skill doesn't reach, so the saved facts can't anchor its findings there either."""
    if factory_skills_reach(harness) or flow_agent not in ("review", "pr_review"):
        return ""
    return " " + REVIEW_FACTS_TIMING


def approval_instruction(flow_agent: FlowAgent, *, harness: "Harness") -> str:
    """How Start work submits its draft on a harness, including those without the role skill."""
    if flow_agent != "start_work":
        return ""
    skill = ", as start-work says" if factory_skills_reach(harness) else ""
    return (
        ' Open the draft\'s sign-off with step_done(agent_step="sign_off", summary=<draft>)'
        f"{skill}. Omit next and end your turn. Cowork adds the draft to the work item's description and opens the "
        "next prompt when the person signs off."
    )
