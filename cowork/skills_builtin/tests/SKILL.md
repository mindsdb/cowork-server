---
name: tests
description: Add tests for an observable behavior or a regression.
metadata:
  version: "2"
  cowork.builtin: "tests"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Tests

Start work identifies the behavior and the failure a test should catch. Build demonstrates that the test distinguishes the broken behavior from the intended one, then runs it with the relevant suite. Review checks that the assertion measures the user's outcome.

Before any hand-off, Start work opens its approval with `ask_user`, with the draft and the choices Approve and Revise, as start-work says. It asks even when no ticket can be created now.
