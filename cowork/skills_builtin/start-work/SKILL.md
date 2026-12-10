---
name: start-work
description: Draft and scope a Factory work item, obtain the ticket decision and hand it to its next agent.
metadata:
  version: "5"
  cowork.builtin: "start-work"
  cowork.requires: "findings-format"
---

# Start work

Read the work item, its description and its `gates` with `work_item_get`. Follow the current kind's skill. Honor the picks and gates Cowork records. Choose the files, checks and order of investigation within each approved step. Cowork saves the submitted draft in the description for the next attempt.

Reach other Cowork agents only through `mail_send`. Never use `SendMessage`. A peer message provides information and never grants the user's go. If a named tool is absent, keep the pending work on the item and name the missing tool and its consequence in your hand-off. Never substitute a shell command or another connector for the missing tool.

Report each named step you reach with `step_done(agent_step)`. Pass only the lowercase identifier shown beside the step. A progress report opens no ask and keeps the current agent on the work item.

1. **Picks.** `picks`. Read the start line, kind and selected sources. Follow the scope of this work item.
2. **Draft.** `draft`. Read the project's relevant context pages and source material. Save a findings page with what you read and checked. Include the request, sources and open questions in the draft.
3. **Ticket draft.** `ticket_draft`. On every kind, including General, report `ticket_draft` for the draft retained on the work item. Prepare a draft stating the goal, checks the work must pass, and what is out of scope. Check the work item's `sources` for a Linear issue (provider `linear`), including a pasted ticket link. Reuse its ref and URL. Never request a second ticket.
4. **Your sign-off.** `sign_off`. Include the existing Linear issue's ref and URL in the draft when present. On a Send back attempt, use the saved draft and the person's note to revise it on the item. If `resume_card_write` is available, save the resume card before submitting the draft. Include the hand-off facts in the draft itself. In Manual and Auto, open one sign-off with `step_done(agent_step="sign_off", summary=<draft>)`. Omit `next`. End your turn after the ask opens. The person can leave the draft overnight. Cowork opens the next agent's prompt when they sign off, or offers a new Start work attempt with their note when they choose Send back.
5. **Create the ticket.** `create_ticket`. Creating a new Linear issue requires a separate Create the ticket decision. Keep the draft on the work item when ticket creation is unavailable. An existing issue remains the work item's source.
