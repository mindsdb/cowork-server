---
name: ops
description: Prepare an operational change with a verification and recovery procedure.
metadata:
  version: "5"
  cowork.builtin: "ops"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Ops

Plan records the affected service, current state and desired state. Build prepares the change and tests its recovery procedure in the approved environment. Review checks the prerequisites, verification signal, and the operator action that still requires approval.

Plan opens its sign-off with `step_done(agent_step="sign_off", summary=...)` and ends its turn. When the person signs off, Cowork saves the draft as the work item's User story and offers the next agent.
