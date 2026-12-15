---
name: dependency-update
description: Update a dependency and verify the affected integration.
metadata:
  version: "4"
  cowork.builtin: "dependency-update"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Dependency Update

Start work records the old and requested versions and any compatibility constraint. Build updates the dependency and its lockfile, then exercises an actual caller. Review checks the resolved versions and the before and after behavior.

Start work opens its sign-off with `step_done(agent_step="sign_off", summary=...)` and ends its turn. When the person signs off, Cowork adds the draft to the work item's description and offers the next agent.
