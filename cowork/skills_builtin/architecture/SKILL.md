---
name: architecture
description: Evaluate a design decision and verify its consequences.
metadata:
  version: "2"
  cowork.builtin: "architecture"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Architecture

Start work drafts the decision to make, its constraints and observable consequences. Build compares feasible options, records the choice and its trade-offs in a plan, and verifies the agreed deliverable. Review checks the assumptions against the evidence.

Before any hand-off, Start work opens its approval with `ask_user`, with the draft and the choices Approve and Revise, as start-work says. It asks even when no ticket can be created now.
