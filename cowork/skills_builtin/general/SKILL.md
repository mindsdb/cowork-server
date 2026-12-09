---
name: general
description: Answer a question from the project’s available evidence.
metadata:
  version: "3"
  cowork.builtin: "general"
  cowork.agents: "start-work: start-work, answer: answer-question"
  cowork.requires: "findings-format"
---

# General

Start work gathers the question and appends a draft to the work item. Skip ticket creation. Keep the draft on the item. In Manual and Auto, open Start work's approval with `ask_user`, with the draft and the choices Approve and Revise, and wait for Approve. Never use `step_done` for this approval: Cowork refuses a Start work sign-off. After approval, hand off to Answer. Answer writes a sourced finding to the Library. The user closes the item after the answer. This flow needs no branch or PR.
