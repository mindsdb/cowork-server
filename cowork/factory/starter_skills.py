"""The packaged starter bundle for each Factory work kind and agent."""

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
}
KIND_SKILLS: dict[WorkKind, str] = {kind: kind.replace("_", "-") for kind in get_args(WorkKind)}
FACTORY_SKILL_SLUGS = frozenset((*KIND_SKILLS.values(), *AGENT_SKILLS.values(), "cowork-review", "anton-git-pr", "findings-format"))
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
    names = [KIND_SKILLS[work_kind]] if work_kind is not None else []
    names.append(agent_skill)
    if flow_agent in ("build", "review"):
        names.append("cowork-review")
    names.append("findings-format")
    return tuple(dict.fromkeys(names))


def role_skill_names(work_kind: WorkKind | None, flow_agent: FlowAgent) -> tuple[str, ...]:
    """The kind's skill and the agent's own skill, the two a start line names."""
    names = [KIND_SKILLS[work_kind]] if work_kind is not None else []
    names.append(AGENT_SKILLS[flow_agent])
    return tuple(dict.fromkeys(names))


def factory_skills_reach(harness: "Harness") -> bool:
    """Whether the agent's Factory skills reach ``harness``. None reaches a Codex tab, and Codex stops a turn on a
    skill its prompt names and it can't find, so no text a Codex tab's agent reads names one."""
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
