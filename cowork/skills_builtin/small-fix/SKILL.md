---
name: small-fix
description: Run a bounded change with a short ticket and a short plan.
metadata:
  version: "2"
  cowork.builtin: "small-fix"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Small Fix

Start work drafts a short ticket with one expected outcome and a way to check it. Build gives a short plan, makes the smallest complete change after its go, and runs a focused regression check. Review checks the changed case and one nearby case that must keep working.

Before any hand-off, Start work opens its approval with `ask_user`, with the draft and the choices Approve and Revise, as start-work says. It asks even when no ticket can be created now.
