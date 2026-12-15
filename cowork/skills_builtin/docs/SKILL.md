---
name: docs
description: Document a verified behavior for the person who needs it.
metadata:
  version: "4"
  cowork.builtin: "docs"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Docs

Start work identifies the reader and the task the reader must complete. Build verifies the examples against the current product and checks links and rendering. Review follows the instructions from the reader's starting point.

Start work opens its sign-off with `step_done(agent_step="sign_off", summary=...)` and ends its turn. When the person signs off, Cowork adds the draft to the work item's description and offers the next agent.
