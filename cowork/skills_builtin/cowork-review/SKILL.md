---
name: cowork-review
description: Check a Factory change against its work item and report verified findings.
metadata:
  version: "1"
  cowork.builtin: "cowork-review"
---

# Review a change

Read the request, acceptance checks, plan and actual diff. Trace the changed behavior from its normal entry point. Verify a successful case and a realistic negative case, including older inputs that the change must preserve. Check existing callers before assuming an unused path can be removed.

For each finding, give the location, the user-visible consequence, the evidence, and the smallest repair that addresses the cause. Recheck it against the current head. Keep counts for findings raised, confirmed and refuted. Link the tests you actually ran and describe any limits in the Library findings page. Build uses this review before sign-off. Review uses it to prepare and verify the fix plan.
