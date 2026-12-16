---
name: anton-git-pr
description: Prepare changes in Anton's assigned worktree and request a draft pull request through Cowork.
metadata:
  version: "1"
  cowork.builtin: "anton-git-pr"
---

# Anton pull requests

Work on the assigned work item's branch. Review the diff, commit the approved change in its worktree, run the relevant tests, and save the observed results. Build checks and merges its parts before requesting a draft. Review uses the inherited worktree and the existing PR for each repository.

Use `pr_create_draft` for each repository only at the role's approved PR step. Supply the work item's head and the selected base. Wait for the user's Allow once. If the tool is missing, refused or denied, keep the local commits, report the pending publication and say why, with what the refusal names as missing. Never run `git push` or `gh`: nothing here asks the user before they run.
