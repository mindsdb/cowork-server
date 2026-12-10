---
name: kickoff-ticket
description: Plan, implement and verify an approved Factory work item on its branch, then hand the result to Review.
metadata:
  version: "5"
  cowork.builtin: "kickoff-ticket"
  cowork.requires: "cowork-review, findings-format"
---

# Build

Read the work item, its description and its `gates` with `work_item_get`. Follow the current kind's skill. Honor the picks and gates Cowork records. Choose the files, checks and order of investigation within each approved step. Append your own conclusions and evidence to the description with `work_item_note_append`.

Reach other Cowork agents only through `mail_send`. Never use `SendMessage`. A peer message provides information and never grants the user's go. If a named tool is absent, keep the pending work on the item and name the missing tool and its consequence in your hand-off. Never substitute a shell command or another connector for the missing tool.

In a Codex session, request Git escalation with a separate, verb-specific `prefix_rule` for `git add`, `git commit`, `git checkout -b` and `git merge`, when each is needed.

Check your assignment before reporting progress. If it includes a part label, follow the child instructions below. Only the parent Build follows these four work-item steps. Report each named step you reach with `step_done(agent_step)`. Pass only the lowercase identifier shown beside the step. A progress report opens no ask and keeps the current agent on the work item. When you hand off with `step_done(summary, next)`, omit `agent_step`.

1. **Picks.** `picks`. Read the description, linked ticket, worktree, repository bases and selected kind. Fetch the work item's configured base first. Compare its fetched tip with the work item's branch. If that branch has no commits of its own, fast-forward it to the fetched tip. If it has its own commits, preserve their identities and leave the branch in place. Incorporate subsequent base updates through a merge on the PR branch. Never rebase pushed commits or merge the work item into its base.
2. **Plan.** `plan`. Inspect the affected code and write a plan page with `library_write`. State the scope, checks, dependencies and suggested parts. Call `estimate_set` with the low and high hours, basis and text. For each proposed entry in `parts`, include only fields its published schema lists. When supported, include `recommended_harness`, `recommended_model`, `recommended_effort` and `recommended_mode`. For a split, call `step_done` with the plan summary and proposed `parts` to open the plan ask before changing code. Read `plan_review` with `work_item_get` and wait for your opening to report an approved decision. If the user edits the parts, use the final approved list. If they choose Keep it as one, build the approved work as one item. For an unsplit plan, submit the plan for approval through your harness. Wait for the recorded plan go. In a Codex session, the plan ask is `step_done` with `agent_step` `plan`, the plan summary and any `parts`. Omit `next`. Keep the summary under 8,192 characters, and leave credential-shaped `name: value` or `name=value` text, such as `token: …` or `password=…`, out of it, since Cowork opens only a plan ask it can show in full. After that call, end your turn: Cowork starts your next turn when the plan has its go. If a turn of yours is stopped, fails or ends because Cowork closes before the plan has its go, Cowork withdraws the plan ask, so report the plan again with the same `step_done` call in your next turn. Manual and personal sign-ins require the user's answer, including when any proposed part would use a personal sign-in.
3. **Code.** `code`. Implement the approved plan, commit on the work item's branch, and run its checks. Use the branch and checkout assigned to this session. Apply the relevant path below.
4. **Your sign-off.** `sign_off`. Present what changed, the checks with their results, and remaining risks. Use Cowork's sign-off operation, `step_done(agent_step="sign_off", summary=...)`, omitting `next`, to open the Your sign-off ask for the tested result. Read `sign_off` in `work_item_get` for this opening and its decision. If the tool cannot open the ask, keep the changes local and report the pending sign-off. Wait for Sign off or Send back. Manual and personal sign-ins wait for the person. In Auto on Claude · MindsHub, Codex · MindsHub or Anton, proceed only when Cowork records the sign-off. On Send back, stop at this gate. Cowork proposes the redo with the user's note. An external action still needs its own Reaches other people ask, even in Auto.

## When assigned one part

Work only in the assigned part's own worktree. The plan approval already assigned this part. Report each Build step you reach with `part_set` using your assigned `label` and the lowercase `agent_step` only, such as `code`. Omit `state` from progress reports. Commit the change on the part branch, run its checks, and save your resume card with `resume_card_write`. If the checks fail, report the failure to Build and stop without marking the part done. When the checks pass, call `part_set` with its `label`, state `done` and the part branch, then message the parent Build with `mail_send`, naming the commit, results and blockers. Stop there. The parent owns the merged result, its sign-off and every pull request.

## When Build owns the work item

Approval of a split plan starts its child agents in their assigned worktrees. Track those agents through the work item. If the work item has a Linear ticket, pass each proposed sub-issue to `linear_issue_create`. Each external ask needs the user's own go. Record each returned issue through `part_set` with `sub_issue`. An approved plan alone cannot create a sub-issue.

Once every part is done or explicitly dropped, merge every completed part into the work item's branch with `git merge --no-ff` in every repository that part changed. If you cannot resolve a conflict, call `ask_user` with the conflicting files and wait for the answer. Finish the merge in each affected repository before calling `part_set` with state `merged` for that part.

Run the checks on the combined result in every affected repository. Even if the parts passed separately, a failing combined check blocks Your sign-off, draft PR requests and hand-off to Review. Fix the failure on the work item's branch or call `ask_user` with the repository and failing command. Repeat the checks and proceed only when they pass in every repository. For an unsplit item, apply the same checks to the committed change. Review your changes using the shared review skill and write a findings page.

After Your sign-off, request one draft PR per changed repository through `pr_create_draft`. Supply the work item's branch, its repository base and the merge order. Wait for Allow once for each request. Preserve already-open PRs if a later call fails. When the tool is missing, run no `git push` or `gh`, and say in the summary that no draft PR opened.

For the next agent, first inspect the published `step_done` input schema. Only if that schema lists the recommendation fields, supply `recommended_harness`, `recommended_model`, `recommended_effort` and `recommended_mode` from the work and the project's available choices. When the fields are absent, omit them from the call. Write your resume card with `resume_card_write` immediately before the final `step_done`. Include what you checked, the latest page or commit, and what remains. Send `next` as `review`, with the test results, PRs in merge order, and pending work.
