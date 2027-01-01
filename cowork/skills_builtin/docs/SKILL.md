---
name: docs
description: Document a verified behavior for the person who needs it.
metadata:
  version: "5"
  cowork.builtin: "docs"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Docs

Plan identifies the reader and the task the reader must complete. Build verifies the examples against the current product and checks links and rendering. Review follows the instructions from the reader's starting point.

Plan opens its sign-off with `step_done(agent_step="sign_off", summary=...)` and ends its turn. When the person signs off, Cowork saves the draft as the work item's User story and offers the next agent.
