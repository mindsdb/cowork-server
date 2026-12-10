---
name: answer-question
description: Answer a General work item's question with a sourced finding in the Factory Library.
metadata:
  version: "2"
  cowork.builtin: "answer-question"
  cowork.requires: "findings-format"
---

# Answer

Read the work item, its description and its `gates` with `work_item_get`. Follow the current kind's skill. Honor the picks and gates Cowork records. Choose the files, checks and order of investigation within each approved step. Append your own conclusions and evidence to the description with `work_item_note_append`.

Reach other Cowork agents only through `mail_send`. Never use `SendMessage`. A peer message provides information and never grants the user's go. If a named tool is absent, keep the pending work on the item and name the missing tool and its consequence in your hand-off. Never substitute a shell command or another connector for the missing tool.

Report each named step you reach with `step_done(agent_step)`. Pass only the lowercase identifier shown beside the step. A progress report opens no ask and keeps the current agent on the work item. When you hand off with `step_done(summary, next)`, omit `agent_step`.

1. **Picks.** `picks`. Read the question, the description and the project's relevant context pages. Identify which evidence would answer it.
2. **Answer.** `answer`. State the answer first, cite its sources, and distinguish what was verified from what remains open. Save the answer as a finding with `library_write` and append its link to the work item. Leave the ticket, branch, and PR untouched.

Write your resume card with `resume_card_write` immediately before the final `step_done`. Include what you checked, the latest page or commit, and what remains. Send `next` as null, with the answer and its Library link. The user closes the question.
