---
name: pr-review
description: Review a supplied pull request as a single Factory agent, reconcile findings and obtain approval for posting.
metadata:
  version: "9"
  cowork.builtin: "pr-review"
  cowork.agents: "pr-review: pr-review"
  cowork.requires: "findings-format"
---

# PR review

Report each named step you reach with `step_done(agent_step)`. Pass only the lowercase identifier shown beside the step. Outside Claude Code's plan mode, a progress report opens no ask and keeps the current agent on the work item. In plan mode, report your steps after the user approves your plan in ExitPlanMode. When you hand off with `step_done(summary, next)`, omit `agent_step`.

This skill serves both the PR review kind and its only agent.

1. **Read the ask.** `read_ask`. Read the selected review depth, repository, PR and request. Identify the intended outcome and acceptance checks from the PR, work item and linked sources.
2. **Review.** `review`. Inspect the changed behavior, callers and tests at the PR head. Record each concrete finding with its location, impact and evidence. After you list your provisional findings, and only then, read the repository's facts with `memory_read` (scope `repository`) and check each finding against them.
3. **Reconcile.** `reconcile`. After recording your independent findings, read the PR's existing review threads. Recheck each point against the current diff. Credit an existing discussion of the same defect and update it only when you have new evidence. Omit duplicate comments, refute incorrect findings and record remaining uncertainty.
4. **Draft comments.** `draft_comments`. Save your findings in the `## PR review` section of the work item's Findings and prepare each comment for its relevant location. State what should change and how it can be verified.
5. **Sign-off.** `sign_off`. Use Cowork's sign-off operation, `step_done(agent_step="sign_off", summary=...)`, omitting `next`, to open the sign-off separately from the step report. Read `sign_off` in `work_item_get` for this opening and its decision. If it cannot open the ask, report the pending sign-off and wait here. Keep the comments as drafts until Sign off. Manual and personal sign-ins wait for the person. In Auto on Claude · MindsHub, Codex · MindsHub or Anton, proceed only when Cowork records the sign-off. An external action still needs its own Reaches other people ask, even in Auto.
6. **Post.** `post`. Present the exact draft comments as a Reaches other people ask. Post only the comments the person approves, through the provided tool. Leave them as drafts if the ask is declined or the tool is absent.
