---
name: feature
description: Deliver a new capability through Scope, Build and Review.
metadata:
  version: "5"
  cowork.builtin: "feature"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Feature

Identify the person using the feature, the action they take, and an observable result. Scope drafts the ticket and names a negative case. Build plans from the acceptance checks, verifies them at the entry point, and hands the evidence to Review. Review checks the result against the signed-off request.

Scope opens its sign-off with `step_done(agent_step="sign_off", summary=...)` and ends its turn. When the person signs off, Cowork adds the draft to the work item's description and offers the next agent.
