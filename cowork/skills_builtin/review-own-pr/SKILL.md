---
name: review-own-pr
description: Verify the Factory work item's changes, obtain the fix-plan decision and update its existing PRs.
metadata:
  version: "5"
  cowork.builtin: "review-own-pr"
  cowork.requires: "cowork-review, findings-format"
---

# Review

Read the work item, its description and its `gates` with `work_item_get`. Follow the current kind's skill. Honor the picks and gates Cowork records. Choose the files, checks and order of investigation within each approved step. Append your own conclusions and evidence to the description with `work_item_note_append`.

Reach other Cowork agents only through `mail_send`. Never use `SendMessage`. A peer message provides information and never grants the user's go. If a named tool is absent, keep the pending work on the item and name the missing tool and its consequence in your hand-off. Never substitute a shell command or another connector for the missing tool.

Report each named step you reach with `step_done(agent_step)`. Pass only the lowercase identifier shown beside the step. A progress report opens no ask and keeps the current agent on the work item. When you hand off with `step_done(summary, next)`, omit `agent_step`.

1. **Picks.** `picks`. Take over the preceding agent's worktree on the work item's branch: Debug's for a Debug work item, Build's otherwise. Read the description, ticket, plan, findings and PR diff. In a Codex session, request Git escalation with a separate, verb-specific `prefix_rule` for `git add`, `git commit`, `git checkout -b` and `git merge`, when each is needed.
2. **Verify** on a Debug work item. `verify`. Repeat the original reproduction against the repaired version, record the outcome, and include these findings in the counts.
3. **Fix plan.** `fix_plan`. Apply the shared review skill. Write a findings page with each issue, its evidence, severity and proposed repair. Present the fix plan, including an empty plan if no fixes are needed. Wait for its recorded go before editing. In a Codex session, open the plan ask with `step_done`, `agent_step` `fix_plan` and the plan summary. Omit `next`. Keep the summary under 8,192 characters, and leave credential-shaped `name: value` or `name=value` text, such as `token: …` or `password=…`, out of it, since Cowork opens only a plan ask it can show in full. After that call, end your turn: Cowork starts your next turn when the plan has its go. If a turn of yours is stopped, fails or ends because Cowork closes before the plan has its go, Cowork withdraws the plan ask, so report the plan again with the same `step_done` call in your next turn.
4. **Push fixes.** `push_fixes`. Commit approved repairs in the inherited worktree, verify them, and call `pr_create_draft` for every repository changed. The user's Allow once updates that branch's existing PR. Open a draft only for a repository that has none. When the tool is missing or denied, keep local commits, run no `git push` or `gh`, and state that the fixes were not pushed.
5. **Your sign-off.** `sign_off`. Show the revised findings and test evidence. Use Cowork's sign-off operation, `step_done(agent_step="sign_off", summary=...)`, omitting `next`, to open Your sign-off separately from the step report. Read `sign_off` in `work_item_get` for this opening and its decision. If it cannot open the ask, report the pending sign-off and wait here. Wait for Sign off or Send back. Manual and personal sign-ins wait for the person. In Auto on Claude · MindsHub, Codex · MindsHub or Anton, proceed only when Cowork records the sign-off. On Send back, stop at this gate. Cowork proposes a redo by Debug on a Debug work item or by Build on other kinds, with the user's note. An external action still needs its own Reaches other people ask, even in Auto.
6. **Ask for reviews.** `ask_for_reviews`. Draft the message to reviewers with the PR links, checks and remaining issues. Present it with Copy message as a Reaches other people ask. Respect Not now.

Write your resume card with `resume_card_write` immediately before the final `step_done`. Include what you checked, the latest page or commit, and what remains. Send `next` as null and a non-null `findings` object with numeric `raised`, `confirmed` and `refuted` counts, including zeroes.
