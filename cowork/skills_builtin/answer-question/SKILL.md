---
name: answer-question
description: Answer a General work item's question with a sourced finding in the Factory Library.
metadata:
  version: "6"
  cowork.builtin: "answer-question"
  cowork.requires: "findings-format"
---

# Answer

Report each named step you reach with `step_done(agent_step)`. Pass only the lowercase identifier shown beside the step. Outside Claude Code's plan mode, a progress report opens no ask and keeps the current agent on the work item. In plan mode, report your steps after the user approves your plan in ExitPlanMode. When you hand off with `step_done(summary, next)`, omit `agent_step`.

1. **Answer.** `answer`. Read the question, the description and the project's relevant context pages. Identify which evidence would answer it. State the answer first, cite its sources, and distinguish what was verified from what remains open. Save the answer on the work item's shared findings page with `library_write` and append its link to the work item. Leave the ticket, branch, and PR untouched. The user closes the question.
