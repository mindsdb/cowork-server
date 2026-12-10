---
name: general
description: Answer a question from the project’s available evidence.
metadata:
  version: "4"
  cowork.builtin: "general"
  cowork.agents: "start-work: start-work, answer: answer-question"
  cowork.requires: "findings-format"
---

# General

Start work gathers the question and appends a draft to the work item. Skip ticket creation. Keep the draft on the item. Start work saves the draft on the work item, opens its sign-off with `step_done(agent_step="sign_off", summary=...)`, and ends its turn. Cowork offers Answer when the person signs off. Answer writes a sourced finding to the Library. The user closes the item after the answer. This flow needs no branch or PR.
