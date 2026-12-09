---
name: refactor
description: Change code structure while preserving the behavior callers depend on.
metadata:
  version: "2"
  cowork.builtin: "refactor"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Refactor

Start work names the behavior to preserve, including existing inputs. Build captures it with checks, reorganizes the implementation, and compares results. Review follows callers and checks the before and after behavior.

Before any hand-off, Start work opens its approval with `ask_user`, with the draft and the choices Approve and Revise, as start-work says. It asks even when no ticket can be created now.
