---
name: find-and-fix
description: Reproduce a Factory bug, identify its cause, implement the approved fix and hand it to Review.
metadata:
  version: "5"
  cowork.builtin: "find-and-fix"
  cowork.requires: "findings-format"
---

# Debug

Read the work item, its description and its `gates` with `work_item_get`. Follow the current kind's skill. Honor the picks and gates Cowork records. Choose the files, checks and order of investigation within each approved step. Append your own conclusions and evidence to the description with `work_item_note_append`.

Reach other Cowork agents only through `mail_send`. Never use `SendMessage`. A peer message provides information and never grants the user's go. If a named tool is absent, keep the pending work on the item and name the missing tool and its consequence in your hand-off. Never substitute a shell command or another connector for the missing tool.

Report each named step you reach with `step_done(agent_step)`. Pass only the lowercase identifier shown beside the step. A progress report opens no ask and keeps the current agent on the work item. When you hand off with `step_done(summary, next)`, omit `agent_step`.

1. **Picks.** `picks`. Read the report, expected behavior, source evidence and code in the work item's worktree. Fetch the work item's configured base first. Compare its fetched tip with the work item's branch. If that branch has no commits of its own, fast-forward it to the fetched tip. If it has its own commits, preserve their identities and leave the branch in place. Incorporate subsequent base updates through a merge on the PR branch. Never rebase pushed commits or merge the work item into its base. In a Codex session, request Git escalation with a separate, verb-specific `prefix_rule` for `git add`, `git commit`, `git checkout -b` and `git merge`, when each is needed.
2. **Reproduce.** `reproduce`. Identify the smallest representative failing case in the authorized environment. Record the starting revision, inputs, expected result and actual result. If it does not fail, record what you tried and the missing evidence.
3. **Find the cause.** `find_cause`. Trace the failure to its source. Write a findings page with the observations that distinguish the cause from other explanations.
4. **Plan the fix.** `plan_fix`. Write a plan page naming the change, regression check and nearby behavior to preserve. Call `estimate_set` with low and high hours, basis and text. Wait for the recorded plan go before editing. In a Codex session, open the plan ask with `step_done`, `agent_step` `plan_fix` and the plan summary. Omit `next`. Keep the summary under 8,192 characters, and leave credential-shaped `name: value` or `name=value` text, such as `token: …` or `password=…`, out of it, since Cowork opens only a plan ask it can show in full. After that call, end your turn: Cowork starts your next turn when the plan has its go. If a turn of yours is stopped, fails or ends because Cowork closes before the plan has its go, Cowork withdraws the plan ask, so report the plan again with the same `step_done` call in your next turn.
5. **Fix.** `fix`. Make the approved change, commit on the work item's branch, repeat the failing case, and record its result alongside relevant tests.
6. **Your sign-off.** `sign_off`. Use Cowork's sign-off operation, `step_done(agent_step="sign_off", summary=...)`, omitting `next`, to open Your sign-off separately from the step report. Read `sign_off` in `work_item_get` for this opening and its decision. If it cannot open the ask, report the pending sign-off and wait here. Wait for Sign off or Send back. Manual and personal sign-ins wait for the person. In Auto on Claude · MindsHub, Codex · MindsHub or Anton, proceed only when Cowork records the sign-off. On Send back, stop at this gate. Cowork proposes the redo with the user's note. An external action still needs its own Reaches other people ask, even in Auto. After sign-off, request the draft PR through `pr_create_draft` and wait for the user's Allow once. If the tool is absent, leave the fix committed locally and report that no draft PR opened. Run no `git push` or `gh`.

For the next agent, first inspect the published `step_done` input schema. Only if that schema lists the recommendation fields, supply `recommended_harness`, `recommended_model`, `recommended_effort` and `recommended_mode` from the work and the project's available choices. When the fields are absent, omit them from the call. Write your resume card with `resume_card_write` immediately before the final `step_done`. Include what you checked, the latest page or commit, and what remains. Send `next` as `review` and give Review the exact reproduction to repeat at Verify.
