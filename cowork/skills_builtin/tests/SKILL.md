---
name: tests
description: Add tests for an observable behavior or a regression.
metadata:
  version: "4"
  cowork.builtin: "tests"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Tests

Start work identifies the behavior and the failure a test should catch. Build demonstrates that the test distinguishes the broken behavior from the intended one, then runs it with the relevant suite. Review checks that the assertion measures the user's outcome.

Start work opens its sign-off with `step_done(agent_step="sign_off", summary=...)` and ends its turn. When the person signs off, Cowork adds the draft to the work item's description and offers the next agent.
