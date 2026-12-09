---
name: feature
description: Deliver a new capability through Start work, Build and Review.
metadata:
  version: "2"
  cowork.builtin: "feature"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Feature

Identify the person using the feature, the action they take, and an observable result. Start work drafts the ticket and names a negative case. Build plans from the acceptance checks, verifies them at the entry point, and hands the evidence to Review. Review checks the result against the signed-off request.

Before any hand-off, Start work opens its approval with `ask_user`, with the draft and the choices Approve and Revise, as start-work says. It asks even when no ticket can be created now.
