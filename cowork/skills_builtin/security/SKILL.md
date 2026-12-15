---
name: security
description: Review a reported security concern and verify the defensive change.
metadata:
  version: "4"
  cowork.builtin: "security"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Security

Start work identifies the asset, the expected permissions and the reported exposure. Build traces the access check and proposes a narrowly scoped repair. Use non-sensitive fixtures to confirm permitted use still works and unauthorized access is refused. Review checks those outcomes and records residual risk.

Start work opens its sign-off with `step_done(agent_step="sign_off", summary=...)` and ends its turn. When the person signs off, Cowork adds the draft to the work item's description and offers the next agent.
