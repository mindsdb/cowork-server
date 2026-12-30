---
name: general
description: Answer a question from the project’s available evidence.
metadata:
  version: "6"
  cowork.builtin: "general"
  cowork.agents: "start-work: start-work, answer: answer-question"
  cowork.requires: "findings-format"
---

# General

Plan gathers the question and drafts it. Skip ticket creation. Plan opens its sign-off with `step_done(agent_step="sign_off", summary=...)` and ends its turn. When the person signs off, Cowork saves the draft as the work item's User story and offers Answer. Answer writes a sourced finding to the Library. The user closes the item after the answer. This flow needs no branch or PR.
