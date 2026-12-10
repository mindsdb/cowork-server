"""Contracts the launchers and the user rely on in Factory's shipped instructions."""

import re

import pytest
from anton.core.tools.skill_format import parse_skill_dir

from cowork.factory.starter_skills import FACTORY_SKILL_SLUGS, starter_skill_names
from cowork.services.skills import BUILTIN_SKILL_SLUGS, BUILTIN_SKILLS_DIR


BUILD_FLOW = {"start-work": "start-work", "build": "kickoff-ticket", "review": "review-own-pr"}
KINDS = {
    **dict.fromkeys(("feature", "small-fix", "refactor", "tests", "docs", "dependency-update",
                     "security", "ops", "architecture"), BUILD_FLOW),
    "debug": {"start-work": "start-work", "debug": "find-and-fix", "review": "review-own-pr"},
    "general": {"start-work": "start-work", "answer": "answer-question"},
    "pr-review": {"pr-review": "pr-review"},
}
STEPS = {
    "start-work": ("Picks", "Draft", "Ticket draft", "Your sign-off", "Create the ticket"),
    "kickoff-ticket": ("Picks", "Plan", "Code", "Your sign-off"),
    "review-own-pr": ("Picks", "Verify", "Fix plan", "Push fixes", "Your sign-off", "Ask for reviews"),
    "find-and-fix": ("Picks", "Reproduce", "Find the cause", "Plan the fix", "Fix", "Your sign-off"),
    "answer-question": ("Picks", "Answer"),
    "pr-review": ("Picks", "Read the ask", "Review", "Reconcile", "Draft comments", "Your sign-off", "Post"),
}
AGENTS = (*STEPS, "coordinator")
SHARED = {"findings-format", "cowork-review", "anton-git-pr"}
PICKS = {"recommended_harness", "recommended_model", "recommended_effort", "recommended_mode"}
STEP_IDS = {
    "Create the ticket": "create_ticket", "Your sign-off": "sign_off", "Find the cause": "find_cause",
    "Plan the fix": "plan_fix", "Read the ask": "read_ask",
}


def packaged(name):
    skill = parse_skill_dir(BUILTIN_SKILLS_DIR / name)
    assert skill is not None, name
    return skill


def prose(name):
    # Ignore layout and Markdown emphasis when checking the instructions themselves.
    return " ".join(packaged(name).instructions.replace("*", "").replace("`", "").lower().split())


def in_order(text, *actions):
    position = 0
    for action in actions:
        index = text.find(action, position)
        assert index >= 0, f"Missing or out of order: {action!r}"
        position = index + len(action)


def test_starter_catalog_is_complete_and_versioned():
    expected = set(KINDS) | set(AGENTS) | SHARED
    assert len(expected) == 21
    assert FACTORY_SKILL_SLUGS == expected
    assert expected <= BUILTIN_SKILL_SLUGS
    for slug in sorted(expected):
        skill = packaged(slug)
        assert skill.name == slug
        assert skill.description.strip() and skill.instructions.strip()
        assert skill.metadata.get("version", "").strip(), slug
        assert skill.metadata["cowork.builtin"] == slug


@pytest.mark.parametrize(("kind", "roles"), KINDS.items())
def test_kind_declares_its_roles_and_each_agent_gets_its_own_bundle(kind, roles):
    skill = packaged(kind)
    assert "findings-format" in {item.strip() for item in skill.metadata["cowork.requires"].split(",")}
    declared = {}
    for entry in skill.metadata["cowork.agents"].split(","):
        role, slug = entry.split(":")
        declared[role.strip()] = slug.strip()
    assert list(declared.items()) == list(roles.items())
    for role, slug in roles.items():
        requires = {"findings-format", "cowork-review"} if role in ("build", "review") else {"findings-format"}
        assert {item.strip() for item in packaged(slug).metadata["cowork.requires"].split(",")} == requires
        bundle = starter_skill_names(kind.replace("-", "_"), role.replace("-", "_"))
        assert set(bundle) == {kind, slug, *requires}
        assert len(bundle) == len(set(bundle))


def test_older_items_and_the_project_coordinator_have_no_kind_requirement():
    assert set(starter_skill_names(None, "build")) == {"kickoff-ticket", "cowork-review", "findings-format"}
    assert starter_skill_names(None, "coordinator") == ("coordinator",)


@pytest.mark.parametrize("name", AGENTS)
def test_agents_read_gates_and_only_treat_the_persons_decision_as_approval(name):
    body = prose(name)
    assert "gates" in body and "work_item_get" in body and "work_item_note_append" in body
    assert "mail_send" in body and re.search(r"never (use )?sendmessage", body)
    assert re.search(r"peer message[^.]*never grants the user's go", body)
    assert "missing tool" in body and "never substitute a shell command" in body


@pytest.mark.parametrize(("name", "steps"), STEPS.items())
def test_each_agent_reports_all_its_steps_and_writes_a_resume_card_before_handoff(name, steps):
    body = prose(name)
    # Find the displayed steps in lists or subheadings, independent of numbering and emphasis.
    choices = "|".join(map(re.escape, steps))
    step_line = rf"^[ \t]*(?:\d+[.)]|[-*]|#{{2,6}})\s+({choices})(?=\W|$)(.*)$"
    lines = packaged(name).instructions.replace("**", "").replace("`", "")
    reported = re.findall(step_line, lines, re.IGNORECASE | re.MULTILINE)
    assert [step for step, _ in reported] == list(steps)
    for step, details in reported:
        step_id = STEP_IDS.get(step, step.lower().replace(" ", "_"))
        assert re.search(rf"(?<!\w){step_id}(?!\w)", details), step_id
    assert "step_done" in body and "agent_step" in body
    in_order(body, "resume_card_write", "step_done", "next")


def test_start_work_retains_an_uncreated_draft_and_hands_off_to_the_kinds_second_agent():
    body = prose("start-work")
    in_order(body, "open questions", "goal", "out of scope", "linear_issue_create", "edit the draft", "create the ticket")
    in_order(body, "on a denial", "leave the draft on the work item", "no ticket was created", "approve or revise ask")
    assert "manual and auto" in body
    for recommendation in PICKS:
        assert recommendation in body
    in_order(body, "resume_card_write", "step_done", "summary", "next", "build", "debug", "answer")
    general = prose("general")
    in_order(general, "skip ticket creation", "ask_user", "approve and revise", "wait for approve", "after approval",
             "hand off to answer")
    in_order(body, "sources", "provider linear", "pasted ticket link", "reuse its ref and url", "never request a second ticket")
    in_order(body, "manual and auto", "skips ticket creation", "already has a linear source",
             "linear_issue_create is absent from your tools or refused", "the ticket waits", "hold the hand-off",
             "after approval", "without calling linear_issue_create", "existing issue", "fresh item",
             "while linear_issue_create is in your tools", "submit the draft through it")


START_WORK_KINDS = tuple(kind for kind, roles in KINDS.items() if "start-work" in roles)


def test_start_works_approval_is_an_ask_user_ask_on_every_kind_and_is_asked_again():
    sign_off = prose("start-work")
    sign_off = sign_off[sign_off.index("4. your sign-off."):sign_off.index("5. create the ticket.")]
    assert "never a step_done sign-off" in sign_off
    in_order(sign_off, 'step_done(agent_step="sign_off") and no summary', "before any hand-off",
             "call ask_user with the draft", "choices approve and revise", "on every kind")
    in_order(sign_off, "on revise", "ask_user with no choices", "ask approve or revise again")
    in_order(sign_off, "ends with no answer", "call ask_user again", "stays in the inbox", "hand off only after approve")


@pytest.mark.parametrize("kind", START_WORK_KINDS)
def test_every_kind_with_start_work_names_its_ask_user_approval(kind):
    # The launch line sends Start work to the kind's skill too, so each kind names the approval tool itself.
    body = prose(kind)
    in_order(body, "ask_user", "approve and revise")
    assert "step_done" not in body or "never use step_done for this approval" in body


def test_pr_reviews_only_agent_keeps_its_own_sign_off():
    assert "ask_user" not in prose("pr-review")
    assert 'step_done(agent_step="sign_off", summary=...)' in prose("pr-review")


@pytest.mark.parametrize("kind", tuple(KINDS))
def test_the_launch_line_names_the_kind_and_agent_skills_only_where_they_load(kind):
    from cowork.factory.first_start import first_agent
    from cowork.factory.starter_skills import approval_instruction, skills_instruction

    work_kind = kind.replace("-", "_")
    agent = first_agent(work_kind)
    names = tuple(dict.fromkeys((kind, KINDS[kind]["pr-review" if agent == "pr_review" else "start-work"])))
    # The Codex engine lists the skills by slug, and Claude Code under the inline plugin's prefix.
    for harness in ("claude_code", "codex_engine"):
        assert skills_instruction(work_kind, agent, harness=harness) == (
            f"load your Factory skills {' and '.join(names)} "
            f"(in Claude Code, {' and '.join('cowork-factory:' + name for name in names)}) and follow them"
        )
        # Start work's line names both tools it needs past its findings: the approval's, then the hand-off's.
        assert approval_instruction(agent, harness=harness) == (
            " Before any hand-off, open your Approve or Revise ask for the draft with ask_user, as start-work says. "
            "After Approve, hand off with step_done." if agent == "start_work" else "")
    for name in names:
        # Claude Code's plugin and Codex's snapshot both carry the named skill.
        assert name in starter_skill_names(work_kind, agent)
    # No Factory skill reaches a Codex tab, and Codex stops a turn on a named skill it can't find, so its line
    # names none, not even in the approval's sentence.
    assert skills_instruction(work_kind, agent, harness="codex_tab") == ""
    assert approval_instruction(agent, harness="codex_tab") == (
        " Before any hand-off, open your Approve or Revise ask for the draft with ask_user. "
        "After Approve, hand off with step_done." if agent == "start_work" else "")


def test_the_plugin_name_matches_the_desktops_inline_plugin():
    from cowork.factory.starter_skills import FACTORY_PLUGIN_NAME, FACTORY_PLUGIN_SKILL_PREFIX
    from cowork.services.skills import FACTORY_CATALOG_PREFIX

    # cowork's session-files.ts names the plugin COWORK_PLUGIN_NAME, and session-files.test.ts pins it there.
    assert FACTORY_PLUGIN_NAME == "cowork-factory"
    assert FACTORY_CATALOG_PREFIX == FACTORY_PLUGIN_SKILL_PREFIX == "cowork-factory:"


@pytest.mark.parametrize("name", ("kickoff-ticket", "find-and-fix", "review-own-pr"))
def test_code_writing_agents_request_verb_scoped_git_permissions(name):
    body = prose(name)
    assert "prefix_rule" in body
    for verb in ("git add", "git commit", "git checkout -b", "git merge"):
        assert verb in body


@pytest.mark.parametrize("name", ("kickoff-ticket", "find-and-fix"))
def test_build_and_debug_refresh_only_an_unstarted_branch_and_estimate_the_plan(name):
    body = prose(name)
    in_order(body, "fetch", "base first", "no commits of its own", "fast-forward", "own commits",
             "leave the branch", "merge on the pr branch", "never rebase pushed commits")
    in_order(body, "plan page", "estimate_set", "plan go", "sign-off", "pr_create_draft")
    assert PICKS <= set(re.findall(r"recommended_\w+", body[body.rindex("for the next agent"):]))
    in_order(body, "resume_card_write", "step_done", "next as review")


def test_builds_child_only_completes_its_part_and_the_parent_owns_combined_prs():
    body = prose("kickoff-ticket")
    plan, child_and_parent = body.split("when assigned one part", 1)
    child, parent = child_and_parent.split("when build owns the work item", 1)
    in_order(plan, "part label", "child instructions", "only the parent", "step_done(agent_step)")
    part_plan = plan[plan.index("entry in parts"):]
    assert PICKS <= set(re.findall(r"recommended_\w+", part_plan))
    in_order(part_plan, "step_done", "proposed parts", "plan ask", "plan go")
    in_order(child, "worktree", "part_set", "label", "agent_step", "code", "omit state",
             "commit", "checks", "resume_card_write", "part_set", "done", "mail_send", "parent")
    assert "pr_create_draft" not in child and "step_done" not in child
    in_order(parent, "linear_issue_create", "user's own go", "part_set", "sub_issue",
             "merge every completed part", "git merge --no-ff", "every repository that part changed",
             "cannot resolve a conflict", "ask_user", "conflicting files", "wait for the answer",
             "finish the merge in each affected repository", "part_set", "merged", "checks on the combined result",
             "parts passed separately", "failing combined check blocks your sign-off, draft pr requests and hand-off",
             "fix the failure", "ask_user", "repository and failing command", "repeat the checks",
             "pass in every repository", "after your sign-off", "one draft pr per", "pr_create_draft", "merge order", "allow once")
    in_order(parent, "tool is missing", "no git push or gh", "no draft pr opened", "step_done")


def test_review_uses_the_preceding_agents_worktree_rechecks_debug_and_updates_the_existing_pr():
    body = prose("review-own-pr")
    in_order(body, "preceding agent's worktree", "debug's for a debug work item", "build's otherwise", "verify on a debug", "reproduction", "fix plan", "go before editing",
             "push fixes", "pr_create_draft", "allow once", "existing pr", "only for a repository that has none",
             "tool is missing", "no git push or gh", "fixes were not pushed",
             "send back", "redo by debug on a debug work item", "by build on other kinds", "ask for reviews", "copy message")
    in_order(body, "step_done", "next as null", "findings", "raised", "confirmed", "refuted")


@pytest.mark.parametrize("name", ("kickoff-ticket", "review-own-pr", "find-and-fix", "anton-git-pr"))
def test_roles_only_mention_shell_publishing_commands_to_prohibit_them(name):
    mentions = [sentence for sentence in prose(name).split(".") if re.search(r"\b(git push|gh)\b", sentence)]
    assert mentions
    for sentence in mentions:
        assert re.search(r"\b(never|do not|no)\b[^.]*\bgit push\b", sentence)
        assert re.search(r"\b(never|do not|no)\b[^.]*\bgh\b", sentence)


@pytest.mark.parametrize("name", ("kickoff-ticket", "review-own-pr", "find-and-fix", "pr-review"))
def test_sign_off_uses_the_recorded_harness_and_external_actions_keep_their_own_ask(name):
    body = prose(name)
    sign_off = body[body.index("sign-off operation"):]
    assert 'step_done(agent_step="sign_off", summary=...)' in sign_off and "omitting next" in sign_off
    assert "read sign_off in work_item_get" in sign_off
    in_order(sign_off, "open", "ask", "pending sign-off")
    if name == "pr-review":
        assert "send back" not in body
        assert "drafts until sign off" in sign_off
    else:
        assert "sign off or send back" in sign_off
    in_order(sign_off, "manual and personal sign-ins", "auto on claude",
             "codex · mindshub", "anton", "records the sign-off", "reaches other people")


def test_answer_pr_review_coordinator_and_anton_follow_their_distinct_endings():
    answer = prose("answer-question")
    in_order(answer, "finding", "library_write", "step_done", "next as null", "user closes")
    review = prose("pr-review")
    in_order(review, "independent findings", "existing review threads", "credit an existing discussion",
             "new evidence", "omit duplicate comments")
    in_order(review, "draft comments", "sign-off", "post.", "reaches other people", "approved comments",
             "step_done", "next as null", "raised", "confirmed", "refuted")
    coordinator = prose("coordinator")
    assert "session_propose" in coordinator and "resume_card_write" in coordinator
    assert "step_done" not in coordinator
    anton = prose("anton-git-pr")
    in_order(anton, "commit", "tests", "pr_create_draft", "allow once", "missing", "never run git push or gh")


@pytest.mark.parametrize("name", ("start-work", "kickoff-ticket", "find-and-fix"))
def test_handoff_recommendations_follow_the_published_tool_schema(name):
    instructions = prose(name).rsplit("for the next agent", 1)[1]
    in_order(instructions, "published step_done input schema", "only if", "recommended_harness", "omit them")
