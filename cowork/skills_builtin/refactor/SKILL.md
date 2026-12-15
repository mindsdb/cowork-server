---
name: refactor
description: Change code structure while preserving the behavior callers depend on.
metadata:
  version: "4"
  cowork.builtin: "refactor"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Refactor

Start work names the behavior to preserve, including existing inputs. Build captures it with checks, reorganizes the implementation, and compares results. Review follows callers and checks the before and after behavior.

Start work opens its sign-off with `step_done(agent_step="sign_off", summary=...)` and ends its turn. When the person signs off, Cowork adds the draft to the work item's description and offers the next agent.
