---
name: pr-fix
description: Run Review alone on the head branch of a pull request the person opened.
metadata:
  version: "3"
  cowork.builtin: "pr-fix"
  cowork.agents: "review: review-own-pr"
  cowork.requires: "findings-format, work-item-format"
---

# Fix my PR

The person opened this pull request themselves, and Review is the work item's only agent. No Scope, Build or Debug agent runs before it, so no preceding agent's worktree, plan or findings exist. Your worktree holds the PR's head branch, as the PR has it on GitHub at your start.

The work item's GitHub source is the PR. Read it with `github_pr_status`, which returns its author and unresolved threads. Take the request from the PR's title, body and threads, since no ticket or plan describes it. Then follow Review's steps. Push fixes updates this PR through `pr_create_draft` after the person's Allow once, and never opens a second one. The PR keeps its own title and body.

If the PR has closed, or its head branch has moved past your worktree since your start, say so on your findings page and stop at the fix plan.
