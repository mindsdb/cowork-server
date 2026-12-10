---
name: tests
description: Add tests for an observable behavior or a regression.
metadata:
  version: "3"
  cowork.builtin: "tests"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Tests

Start work identifies the behavior and the failure a test should catch. Build demonstrates that the test distinguishes the broken behavior from the intended one, then runs it with the relevant suite. Review checks that the assertion measures the user's outcome.

Start work saves the draft on the work item, opens its sign-off with `step_done(agent_step="sign_off", summary=...)`, and ends its turn. Cowork offers the next agent when the person signs off.
