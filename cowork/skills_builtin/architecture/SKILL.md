---
name: architecture
description: Evaluate a design decision and verify its consequences.
metadata:
  version: "3"
  cowork.builtin: "architecture"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Architecture

Start work drafts the decision to make, its constraints and observable consequences. Build compares feasible options, records the choice and its trade-offs in a plan, and verifies the agreed deliverable. Review checks the assumptions against the evidence.

Start work saves the draft on the work item, opens its sign-off with `step_done(agent_step="sign_off", summary=...)`, and ends its turn. Cowork offers the next agent when the person signs off.
