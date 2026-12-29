---
name: small-fix
description: Run a bounded change with the whole ticket, a line or two per section, and a short plan.
metadata:
  version: "6"
  cowork.builtin: "small-fix"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Small Fix

Scope drafts the whole ticket, a line or two per section, with one expected outcome and a way to check it. Build gives a short plan, makes the smallest complete change once its plan is approved, and runs a focused regression check. Review checks the changed case and one nearby case that must keep working.

Scope opens its sign-off with `step_done(agent_step="sign_off", summary=...)` and ends its turn. When the person signs off, Cowork adds the draft to the work item's description and offers the next agent.
