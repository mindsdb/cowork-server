---
name: small-fix
description: Run a bounded change with a short ticket and a short plan.
metadata:
  version: "4"
  cowork.builtin: "small-fix"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Small Fix

Plan drafts a short ticket with one expected outcome and a way to check it. Build gives a short plan, makes the smallest complete change once its plan is approved, and runs a focused regression check. Review checks the changed case and one nearby case that must keep working.

Plan opens its sign-off with `step_done(agent_step="sign_off", summary=...)` and ends its turn. When the person signs off, Cowork adds the draft to the work item's description and offers the next agent.
