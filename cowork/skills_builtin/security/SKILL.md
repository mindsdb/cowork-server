---
name: security
description: Review a reported security concern and verify the defensive change.
metadata:
  version: "2"
  cowork.builtin: "security"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Security

Start work identifies the asset, the expected permissions and the reported exposure. Build traces the access check and proposes a narrowly scoped repair. Use non-sensitive fixtures to confirm permitted use still works and unauthorized access is refused. Review checks those outcomes and records residual risk.

Before any hand-off, Start work opens its approval with `ask_user`, with the draft and the choices Approve and Revise, as start-work says. It asks even when no ticket can be created now.
