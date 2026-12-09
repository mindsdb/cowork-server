---
name: ops
description: Prepare an operational change with a verification and recovery procedure.
metadata:
  version: "2"
  cowork.builtin: "ops"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Ops

Start work records the affected service, current state and desired state. Build prepares the change and tests its recovery procedure in the approved environment. Review checks the prerequisites, verification signal, and the operator action that still requires approval.

Before any hand-off, Start work opens its approval with `ask_user`, with the draft and the choices Approve and Revise, as start-work says. It asks even when no ticket can be created now.
