---
name: start-work
description: Draft and scope a Factory work item, obtain the ticket decision and hand it to its next agent.
metadata:
  version: "3"
  cowork.builtin: "start-work"
  cowork.requires: "findings-format"
---

# Start work

Read the work item, its description and its `gates` with `work_item_get`. Follow the current kind's skill. Honor the picks and gates Cowork records. Choose the files, checks and order of investigation within each approved step. Append your own conclusions and evidence to the description with `work_item_note_append`.

Reach other Cowork agents only through `mail_send`. Never use `SendMessage`. A peer message provides information and never grants the user's go. If a named tool is absent, keep the pending work on the item and name the missing tool and its consequence in your hand-off. Never substitute a shell command or another connector for the missing tool.

Report each named step you reach with `step_done(agent_step)`. Pass only the lowercase identifier shown beside the step. A progress report opens no ask and keeps the current agent on the work item.

1. **Picks.** `picks`. Read the start line, kind and selected sources. Follow the scope of this work item.
2. **Draft.** `draft`. Read the project's relevant context pages and source material. Save a findings page with what you read and checked. Append your account of the request, sources and open questions to the description.
3. **Ticket draft.** `ticket_draft`. On every kind, including General, report `ticket_draft` for the draft retained on the work item. Append a draft stating the goal, checks the work must pass, and what is out of scope. Check the work item's `sources` for a Linear issue (provider `linear`), including a pasted ticket link. Reuse its ref and URL. Never request a second ticket.
4. **Your sign-off.** `sign_off`. If the kind skips ticket creation or the item already has a Linear source, keep the draft on the item and call `ask_user` with the draft and the choices Approve or Revise so the person can approve the retained draft, in Manual and Auto. Wait at this step until the person approves it. If the ask is unavailable, report the pending decision and hold the hand-off. After approval, hand off without calling `linear_issue_create`, naming the existing issue when present. For a fresh item whose kind calls for a ticket, submit the draft through `linear_issue_create`. This is Start work's sign-off. Its Reaches other people ask shows Edit the draft and Create the ticket. Only the person can authorize creation, in both Manual and Auto.
5. **Create the ticket.** `create_ticket`. Report this step only when you requested a new ticket. Then, use the tool's recorded result. Log the returned issue reference only after Create the ticket succeeds. On a denial or an unavailable `linear_issue_create`, leave the draft on the work item. Record that no ticket was created.

For the next agent, first inspect the published `step_done` input schema. Only if that schema lists the recommendation fields, supply `recommended_harness`, `recommended_model`, `recommended_effort` and `recommended_mode` from the work and the project's available choices. When the fields are absent, omit them from the call. Write your resume card with `resume_card_write` immediately before the final `step_done`. Include what you checked, the latest page or commit, and what remains. Send the summary and the kind's second agent as `next`: `build` for a Small fix or Feature, `debug` for Debug, and `answer` for General. Never start that agent yourself.
