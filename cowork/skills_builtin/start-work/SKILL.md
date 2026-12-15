---
name: start-work
description: Draft and scope a Factory work item, obtain the ticket decision and hand it to its next agent.
metadata:
  version: "9"
  cowork.builtin: "start-work"
  cowork.requires: "findings-format"
---

# Start work

Before you run a repository's checks, read its facts with `memory_read` (scope `repository`).

Report each named step you reach with `step_done(agent_step)`. Pass only the lowercase identifier shown beside the step. Outside Claude Code's plan mode, a progress report opens no ask and keeps the current agent on the work item. In plan mode, report your steps after the user approves your plan in ExitPlanMode. When you hand off with `step_done(summary, next)`, omit `agent_step`. The same call takes the four `recommended_` fields for the next agent.

1. **Draft.** `draft`. Read the start line, kind and selected sources. A work item can start with no kind of work; then you pick it at your sign-off. Follow the scope of this work item. Read the project's relevant context pages and source material. Save a findings page with what you read and checked. Include the request, sources and open questions in the draft.
2. **Ticket draft.** `ticket_draft`. On every kind, including General, report `ticket_draft` for the draft retained on the work item. Prepare a draft stating the goal, checks the work must pass, and what is out of scope. Check the work item's `sources` for a Linear issue (provider `linear`), including a pasted ticket link. Reuse its ref and URL. Never request a second ticket.
3. **Your sign-off.** `sign_off`. Include the existing Linear issue's ref and URL in the draft when present. On a Send back attempt, use the saved draft and the person's note to revise it on the item. If `resume_card_write` is available, save the resume card before submitting the draft. Include the hand-off facts in the draft itself. Right before you submit, read the work item again with `work_item_get`, since the person may have picked its kind of work while you ran. When it has a kind, submit the sign-off as below. When it still has none, pick the kind that fits the draft, one of `feature`, `small_fix`, `debug`, `refactor`, `tests`, `docs`, `dependency_update`, `security`, `ops`, `architecture` or `general` (never `pr_review` or `pr_fix`), and add it to the sign-off as `work_kind`. In Manual and Auto, open one sign-off with `step_done(agent_step="sign_off", summary=<draft>)`, plus `work_kind` when you picked one. Omit `next`. In the same call, suggest the next agent's picks with `recommended_harness`, `recommended_model`, `recommended_effort` and, for Claude Code, `recommended_ultracode`: a stronger model and a higher effort for work that is hard to get right, a cheaper model and a lower effort for routine work. Leave a field out to keep the user's own pick. Cowork shows the suggestion on the next agent's ask, and the user can change it. End your turn after the ask opens. The person can leave the draft overnight. Cowork opens the prompt of the kind's next agent when they sign off, or offers a new Start work attempt with their note when they choose Send back.
4. **Create the ticket.** `create_ticket`. Creating a new Linear issue requires a separate Create the ticket decision. Keep the draft on the work item when ticket creation is unavailable. An existing issue remains the work item's source.
