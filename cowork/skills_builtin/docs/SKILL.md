---
name: docs
description: Document a verified behavior for the person who needs it.
metadata:
  version: "2"
  cowork.builtin: "docs"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Docs

Start work identifies the reader and the task the reader must complete. Build verifies the examples against the current product and checks links and rendering. Review follows the instructions from the reader's starting point.

Before any hand-off, Start work opens its approval with `ask_user`, with the draft and the choices Approve and Revise, as start-work says. It asks even when no ticket can be created now.
