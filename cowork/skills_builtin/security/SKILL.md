---
name: security
description: Review a reported security concern and verify the defensive change.
metadata:
  version: "5"
  cowork.builtin: "security"
  cowork.agents: "start-work: start-work, build: kickoff-ticket, review: review-own-pr"
  cowork.requires: "findings-format"
---

# Security

Plan identifies the asset, the expected permissions and the reported exposure. Build traces the access check and proposes a narrowly scoped repair. Use non-sensitive fixtures to confirm permitted use still works and unauthorized access is refused. Review checks those outcomes and records residual risk.

Plan opens its sign-off with `step_done(agent_step="sign_off", summary=...)` and ends its turn. When the person signs off, Cowork saves the draft as the work item's User story and offers the next agent.
