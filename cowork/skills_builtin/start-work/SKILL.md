---
name: start-work
description: Draft and scope a Factory work item, obtain the ticket decision and hand it to its next agent.
metadata:
  version: "5"
  cowork.builtin: "start-work"
  cowork.requires: "findings-format"
---

# Start work

Read the work item, its description and its `gates` with `work_item_get`. Follow the current kind's skill. Honor the picks and gates Cowork records. Choose the files, checks and order of investigation within each approved step. Append your own conclusions and evidence to the description with `work_item_note_append`.

Reach other Cowork agents only through `mail_send`. Never use `SendMessage`. A peer message provides information and never grants the user's go. If a named tool is absent, keep the pending work on the item and name the missing tool and its consequence in your hand-off. Never substitute a shell command or another connector for the missing tool.

Report each named step you reach with `step_done(agent_step)`. Pass only the lowercase identifier shown beside the step. A progress report opens no ask and keeps the current agent on the work item. When you hand off with `step_done(summary, next)`, omit `agent_step`.

1. **Picks.** `picks`. Read the start line, kind and selected sources. Follow the scope of this work item.
2. **Draft.** `draft`. Read the project's relevant context pages and source material. Save a findings page with what you read and checked. Append your account of the request, sources and open questions to the description.
3. **Ticket draft.** `ticket_draft`. On every kind, including General, report `ticket_draft` for the draft retained on the work item. Append a draft stating the goal, checks the work must pass, and what is out of scope. Check the work item's `sources` for a Linear issue (provider `linear`), including a pasted ticket link. Reuse its ref and URL. Never request a second ticket.
4. **Your sign-off.** `sign_off`. Report `sign_off` with `step_done(agent_step="sign_off")` and no summary. Start work's approval is an `ask_user` ask, never a `step_done` sign-off. Before any hand-off, in Manual and Auto, call `ask_user` with the draft as the question and the choices Approve and Revise. Ask this way on every kind whenever you don't submit a new ticket now: when the kind skips ticket creation, when the item already has a Linear source, and when `linear_issue_create` is absent from your tools or refused. When no ticket is created now, say in the question that the ticket waits. On Revise, call `ask_user` with no choices to ask what to change, revise the draft on the item, and ask Approve or Revise again. When the ask ends with no answer, call `ask_user` again with the same draft, so an ask stays in the Inbox. Hand off only after Approve. If `ask_user` is absent from your tools, report the pending decision and hold the hand-off. After approval, hand off without calling `linear_issue_create`, naming the existing issue when present. For a fresh item whose kind calls for a ticket, while `linear_issue_create` is in your tools, submit the draft through it instead. This is Start work's sign-off. Its Reaches other people ask shows Edit the draft and Create the ticket. Only the person can authorize creation, in both Manual and Auto.
5. **Create the ticket.** `create_ticket`. Report this step only when you requested a new ticket. Then, use the tool's recorded result. Log the returned issue reference only after Create the ticket succeeds. On a denial, leave the draft on the work item, record that no ticket was created, and open the Approve or Revise ask from Your sign-off before any hand-off.

For the next agent, first inspect the published `step_done` input schema. Only if that schema lists the recommendation fields, supply `recommended_harness`, `recommended_model`, `recommended_effort` and `recommended_mode` from the work and the project's available choices. When the fields are absent, omit them from the call. Write your resume card with `resume_card_write` immediately before the final `step_done`. Include what you checked, the latest page or commit, and what remains. Send the summary and the kind's second agent as `next`: `build` for a Small fix or Feature, `debug` for Debug, and `answer` for General. Never start that agent yourself.
