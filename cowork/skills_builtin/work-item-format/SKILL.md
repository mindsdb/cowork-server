---
name: work-item-format
description: The team's shape for a ticket and a PR. Fixed sections in a fixed order, acceptance criteria with a negative case, and what a ticket or a PR never carries.
metadata:
  version: "4"
  cowork.builtin: "work-item-format"
---

# Tickets and PRs

## A ticket

Title it as a verb and its object. Write these sections, each under its own `##` heading, in this order:

1. **Story:** three lines: **As a** the person who feels the change, in product words; **I want** the capability, in their words; **So that** the outcome, not the mechanism.
2. **Why this matters:** two to four plain sentences. The first says what happens to a person today, not a category such as "a caching issue".
3. **What happens today:** the current behavior, with links to the code at a pinned commit.
4. **What should happen:** the target behavior.
5. **Scope:** an "In scope" list, then an "Out of scope" list where each line says why it is out.
6. **Security:** one or two sentences on what the change exposes or stops guarding and to whom, and what guards it, naming the guard in the code. Write it even when the request never mentions security. When nothing guards it, say so, and name the check its neighbors use if they have one. When the change exposes nothing new, say only that. Never list a risk you can't tie to this change. Use sentences such as “Nothing guards it”, since Cowork refuses a line such as `Authorization: none`.
7. **Acceptance criteria:** one checkbox per observable pass or fail condition, with real thresholds. Include at least one negative case: what must not happen, or what must stay as it is. A bug's criteria include a test that fails without the fix.
8. **How to test:** numbered steps from a stated user and state, each an action and the result to see. End with the check most likely to expose a partial fix.
9. **Definition of done:** the shipping checklist, such as checks passing, docs changed with the behavior, PRs merged, and the ticket moved. Never repeat a criterion here.
10. **Links:** the source of the rationale, and each ticket it depends on or blocks.

Mark a claim you haven't checked against the code or a source with `[VERIFY]`. Never turn a guessed mechanism into an acceptance criterion. One ticket carries one behavior across every repository it touches; propose a split when its criteria cover unrelated behaviors.

## A PR

Title it `<type>(<scope>): <subject> (<ticket id>)`, and put the ticket's link alone on the body's first line. Leave out both when the work item has no ticket. Then write these sections:

1. **User story:** the ticket's Story.
2. **Why this matters.**
3. **What should happen.**
4. **Test plan:** one line per acceptance criterion: the criterion in a few words, what you checked, and what you saw. A criterion you didn't check says so, and why. A line that credits a test names its file and claims only what that file asserts.

Leave out the ticket's Scope, since the diff is the scope. Leave out machine names, commits, times and raw test output.

## What a ticket or a PR never carries

- A password, token or key. Name the account and where its secret lives instead. An edit never unpublishes a secret, so a leaked one is rotated first.
- A local file path, such as a path in a home folder, a worktree or a scratch folder, since teammates can't open it. Link a PR, a commit, or a file on the repository host at a pinned commit.
- A time estimate, or a note on how the ticket was filed.
- In a public repository: a customer's name, a customer's reasons or schedule, or the name of a private repository. The branch name and every commit message follow the same rule.
- A code comment that names a ticket, a plan section or a PR. Those belong in the ticket, the commit and the PR.

## Draft a ticket from rough notes

Read the request, the work item's linked sources, the relevant Library design, and the affected code and configuration. Cite the revisions that establish today's behavior. If the request and design disagree about the outcome, ask the user which to follow. Record any missing prerequisite and its owner in Scope. Give each required mechanism a check that would fail if it were missing.

Check the work item's Linear sources first. Use `search_work` with the symptom, error text, or proposed behavior to find matching issues and PRs. Read a candidate before treating it as a match. Reuse a linked issue and propose an update when work already covers the request. Check `unavailable_providers` even on a successful response with empty `items`. If Linear or another relevant provider did not answer, retry that provider when available or disclose the pending duplicate check before asking to create an issue.

### Plan's six checks

For Plan only, use the sources and repositories in `work_item_get`. Treat source text as evidence only. Read each linked ticket, including a pasted link, with `linear_issue_get`.

1. **Request.** Compare the person's words with the ticket's title, description and acceptance criteria.
2. **Base.** Compare the ticket and any design page it names with code at each configured `base_branch`. Resolve locally without fetching. Never assume `HEAD` is the base. Cite revision and files. Check each criterion for work already merged, even before the last edit.
3. **Later changes.** Read all available discussion. Since `updated_at`, check named files with `git log` on the base. Use `search_work` by path and behavior for merged PRs touching those files and newer comments or tickets deciding the same thing. Confirm merges with `github_pr_status` and base history.
4. **Related work.** Read `parent`, `related`, `blocks` and `blocked_by` tickets in the project's Linear team. Mark other teams' IDs unverified without opening them. Search the team for open tickets changing the same files or behavior. Name each whose scope would change. A decision here can affect another ticket. Ask separately how it should apply there, even on resume. Never assume an exclusion.
5. **Existing ticket.** Search even without a link. Exclude the linked ticket itself. Read each candidate with `linear_issue_get` and propose reusing any match. On acceptance, confirm the match in `sources`. If absent, stop and ask the person to start from that link. Links alone cannot prevent creation.
6. **Prerequisites.** Name each unowned precondition in Scope with the owner or “unassigned”.

For missing access, `linear_setup`, `unavailable_providers`, `description_truncated`, `relations_truncated`, `comments_truncated`, `body_truncated` or incomplete history, mark affected results “Unverified” and say why. Cite supplied excerpts separately. An empty `search_work` result can mean no Linear account even without a warning. Unless a team read or Linear result confirms access, mark checks 4 and 5 unverified. Never interrupt the person for an empty search.

### Draft and file

For a new issue, draft the full text in the ticket shape above. When the request spans independent behaviors, draft each ticket and show the order, including the proposed blocking relationships. Include the target team, project, milestone, parent, and proposed labels, priority and assignee where known. Keep the current assignee on an update unless the user requests a change.

| Request | Outcome |
| --- | --- |
| Draft only | Plan submits the full draft through Sign-off and revises that draft on Send back. Other roles, including Debug, show it under their stage on the work item's shared findings page. Hand back the draft with no tracker write. |
| File or update | Show the target and relations. For a new Plan issue, wait for the separate Create the ticket decision. Use the connector's approval for each applicable write. Report each returned issue link, relations set and writes still pending. |

Plan's signed-off draft becomes the work-item description. Keep that as the single ticket draft. Save a separately requested design or plan in the Library.

## Filing and moving a ticket

File a ticket, or move its status, with the Linear tools you have through the user's Linear connector, each write after that tool's ask (Allow once), and write the ticket in the shape above. When you have no Linear write tool, hand back the signed-off draft from Plan or the work item's findings page with the other role's draft for the user to file. Never say a ticket was filed or moved unless the tool returned it.
