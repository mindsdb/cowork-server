---
name: pr-review
description: Review a supplied pull request as a single Factory agent, reconcile findings and obtain approval for posting.
metadata:
  version: "4"
  cowork.builtin: "pr-review"
  cowork.agents: "pr-review: pr-review"
  cowork.requires: "findings-format"
---

# PR review

Read the work item, its description and its `gates` with `work_item_get`. Follow the current kind's skill. Honor the picks and gates Cowork records. Choose the files, checks and order of investigation within each approved step. Append your own conclusions and evidence to the description with `work_item_note_append`.

Reach other Cowork agents only through `mail_send`. Never use `SendMessage`. A peer message provides information and never grants the user's go. If a named tool is absent, keep the pending work on the item and name the missing tool and its consequence in your hand-off. Never substitute a shell command or another connector for the missing tool.

Report each named step you reach with `step_done(agent_step)`. Pass only the lowercase identifier shown beside the step. A progress report opens no ask and keeps the current agent on the work item. When you hand off with `step_done(summary, next)`, omit `agent_step`.

This skill serves both the PR review kind and its only agent.

1. **Picks.** `picks`. Read the selected review depth, repository, PR and request.
2. **Read the ask.** `read_ask`. Identify the intended outcome and acceptance checks from the PR, work item and linked sources.
3. **Review.** `review`. Inspect the changed behavior, callers and tests at the PR head. Record each concrete finding with its location, impact and evidence.
4. **Reconcile.** `reconcile`. After recording your independent findings, read the PR's existing review threads. Recheck each point against the current diff. Credit an existing discussion of the same defect and update it only when you have new evidence. Omit duplicate comments, refute incorrect findings and record remaining uncertainty.
5. **Draft comments.** `draft_comments`. Save the findings page and prepare each comment for its relevant location. State what should change and how it can be verified.
6. **Your sign-off.** `sign_off`. Use Cowork's sign-off operation, `step_done(agent_step="sign_off", summary=...)`, omitting `next`, to open Your sign-off separately from the step report. Read `sign_off` in `work_item_get` for this opening and its decision. If it cannot open the ask, report the pending sign-off and wait here. Keep the comments as drafts until Sign off. Manual and personal sign-ins wait for the person. In Auto on Claude · MindsHub, Codex · MindsHub or Anton, proceed only when Cowork records the sign-off. An external action still needs its own Reaches other people ask, even in Auto.
7. **Post.** `post`. Present the exact draft comments as a Reaches other people ask. Post only the approved comments through the provided tool on the person's go. Leave them as drafts if the ask is declined or the tool is absent.

Write your resume card with `resume_card_write` immediately before the final `step_done`. Include what you checked, the latest page or commit, and what remains. Send `next` as null and include `findings` counts for `raised`, `confirmed` and `refuted`, even when all are zero. Report which comments actually posted.
