---
name: dependency-update
description: Update a dependency and verify the affected integration.
metadata:
  version: "1"
  cowork.builtin: "dependency-update"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Dependency Update

Start work records the old and requested versions and any compatibility constraint. Build updates the dependency and its lockfile, then exercises an actual caller. Review checks the resolved versions and the before and after behavior.
