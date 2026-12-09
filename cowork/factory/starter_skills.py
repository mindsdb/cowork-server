"""The packaged starter bundle for each Factory work kind and agent."""

from typing import get_args

from cowork.factory.work_item_contracts import FlowAgent, WorkKind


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
