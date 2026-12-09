---
name: dependency-update
description: Update a dependency and verify the affected integration.
metadata:
  version: "2"
  cowork.builtin: "dependency-update"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Dependency Update

Start work records the old and requested versions and any compatibility constraint. Build updates the dependency and its lockfile, then exercises an actual caller. Review checks the resolved versions and the before and after behavior.

Before any hand-off, Start work opens its approval with `ask_user`, with the draft and the choices Approve and Revise, as start-work says. It asks even when no ticket can be created now.
