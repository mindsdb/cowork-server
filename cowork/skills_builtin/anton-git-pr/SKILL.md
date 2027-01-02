---
name: anton-git-pr
description: Prepare changes in Anton's assigned worktree and keep them local, since Cowork opens no draft pull request for Anton.
metadata:
  version: "2"
  cowork.builtin: "anton-git-pr"
---

# Anton pull requests

Work on the assigned work item's branch. Review the diff, commit the approved change in its worktree, run the relevant tests, and save the observed results. Build checks and merges its parts before its sign-off. Review uses the inherited worktree.

Cowork opens no draft PR for an Anton agent. Keep the commits local and say so. Never run `git push` or `gh`: every write to GitHub, such as a push, a pull request, a comment or a merge, is the user's to make, and nothing asks them before a push runs.
