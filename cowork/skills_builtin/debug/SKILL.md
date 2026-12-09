---
name: debug
description: Find the cause of a reported failure and verify the repair.
metadata:
  version: "2"
  cowork.builtin: "debug"
  cowork.agents: "start-work: start-work, debug: find-and-fix, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Debug

Start work records the observed failure, the expected behavior, the inputs and the environment. Hand off to Debug. Debug verifies the failure, finds its cause and proposes a fix before changing code. Review begins with Verify and repeats the same check on the repaired version.

Before any hand-off, Start work opens its approval with `ask_user`, with the draft and the choices Approve and Revise, as start-work says. It asks even when no ticket can be created now.
