---
name: debug
description: Find the cause of a reported failure and verify the repair.
metadata:
  version: "4"
  cowork.builtin: "debug"
  cowork.agents: "start-work: start-work, debug: find-and-fix, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Debug

Start work records the observed failure, the expected behavior, the inputs and the environment. Hand off to Debug. Debug verifies the failure, finds its cause and proposes a fix before changing code. Review begins with Verify and repeats the same check on the repaired version.

Start work opens its sign-off with `step_done(agent_step="sign_off", summary=...)` and ends its turn. When the person signs off, Cowork adds the draft to the work item's description and offers the next agent.
