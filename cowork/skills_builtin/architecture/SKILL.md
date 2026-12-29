---
name: architecture
description: Evaluate a design decision and verify its consequences.
metadata:
  version: "6"
  cowork.builtin: "architecture"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Architecture

Scope compares the feasible approaches, with the decision's constraints and observable consequences. When more than one holds up, the person chooses before the draft. Build starts from the approach in the ticket's Scope section, records its trade-offs in a plan, and verifies the agreed deliverable. Review checks the assumptions against the evidence.

Scope opens its sign-off with `step_done(agent_step="sign_off", summary=...)` and ends its turn. When the person signs off, Cowork adds the draft to the work item's description and offers the next agent.
