---
name: findings-format
description: Record stage findings and decisions on the work item's shared Library page. Use when reporting findings, asking the user's open questions or replying to notes.
metadata:
  version: "8"
  cowork.builtin: "findings-format"
---

# Record findings on the work item

Each work item has one findings document. Plan, Build, Review and any other stage contribute to the same Library page with `library_write`, kind `findings`. When sync is enabled, edits are shared with the document on the linked Linear ticket. Without a ticket, the Library holds the record.

Plan submits the full ticket draft for sign-off. Cowork records the signed plan and adds the change log entry for each completed hand-off. Every stage saves its own findings and the reasons for its decisions before hand-off. Keep the ticket draft, a requested design or plan artifact, and the resume card in the places their steps require. When assigned to update a different Library page, revise that page and link it from your stage's findings.

## The page

Preserve the headings and entries already on the page. Keep the signed plan under `## Signed plan`, decisions with their reasons under `## Decisions`, and Cowork's hand-off entries under `## Change log`. Leave the signed plan and hand-off entries to Cowork.

Under `## Findings`, use a level-3 heading for the stage, such as `### Build`. Record the result, what supports it, what remains uncertain, and what you recommend. Add the checks you ran under `## How I checked`, labeled by stage. Keep earlier contributions when a stage resumes or a new stage starts.

Use one `## Needs your word` section for the whole work item. When you answer a passage, append it under `## Replies to your notes` on this page.

## Saving and updating

Read `findings_page_id` from `work_item_get`. When it is present, read the page with `library_read` immediately before saving. On the first write, if the page ID is absent or the reserved ID returns `not_found`, send the work item's title, kind `findings`, and your Markdown to `library_write`. Keep the returned page ID. If your report answers a specific request, include it in `asked`. Later saves without `asked` keep it.

For an existing page, edit the complete Markdown, preserving the signed plan, change log, other stages' text, and the user's edits. Pass `library_write` the existing `page_id`, the `version` you read as `base_version`, the title, kind `findings`, and a one-line `summary` of at most 200 characters. On `base_version_required` or `base_version_stale`, read the current page and reapply only your contribution. Give the user the link `[title](library:<page_id>)`.

If a save returns `concurrent_with`, the version Cowork kept may hold an answer the user gave meanwhile that your save left out, or an outside edit to the page's file. Your save is already the head: tell the user which version you saved and which concurrent one Cowork kept. Cowork writes a lost answer back under its item, so reread the page before your next save. Wait until you can read the kept version before you try to reconcile, and finish with a link of the form `[title](library:<page_id>)`.

If a save returns `page_file_too_large` (the file is over the size limit), `page_file_unreadable` (can't be read) or `page_file_not_text` (isn't valid UTF-8 text), Cowork couldn't read the page's file or keep it as a version, so nothing was saved. Tell the user which it is, and save again after they fix it.

If a save returns `page_file_link`, tell the user that the page or a folder on its path is a link; Cowork kept the stored version. Ask them to restore a regular file at the page's original path, through real folders, before you retry.

## Needs your word

Put a question here only when the user alone can answer it: a choice, a priority, or a fact only they know. Answer everything else yourself. A sign-off or approval your own steps ask for never goes here, even when its ask isn't available; report it as those steps say. Whether to merge is such a sign-off, and when your steps ask to approve a plan or a fix plan, which fix to make belongs in that plan. Work outside your work item, such as a follow-up work item, never goes here either: recommend it in your stage's findings. A question you need answered before your next step goes through `ask_user`. This section holds the ones the work can go on without, and never repeats an `ask_user` question. Cowork makes each open question an Inbox ask and writes the user's answer under it. If the work item has no questions, omit this section. Keep questions and answers that earlier stages added.

Write it like this:

```markdown
## Needs your word

- [q1] Should part a wait for the session store fix?
- [q2] Is 100 runs on CI too slow for every PR?

Each of these waits on you in the Inbox, and your answer is written back here.
```

Cowork reads the section by this rule:

1. The section starts at the first line that is exactly `## Needs your word` and ends at the next `#` or `##` heading, indented at most three spaces, or at the page's end. A heading underlined with `===` or `---` ends nothing, so write headings with `#`.
2. An item is one line starting at its first character with `- [q<n>] `, then one question. `<n>` is a positive whole number with no leading zero, unique on the page. The bracketed part is the item's key.
3. An item is closed when a line below it, before the next item or the section's end, starts with two spaces and then `**Answer (user):**`. Otherwise it is open.
4. Nothing inside a fenced code block or an HTML comment counts: not the heading, an item, or an answer line. A fence opens at a line of three or more backticks or tildes and closes only at a line of nothing but the same character, at least as many times, so a shorter fence inside a longer one closes nothing. A backtick fence's opening line holds no other backtick, so `` ```code``` `` on one line is inline code and opens nothing. A comment opens at a line starting with `<!--` and ends at the first line holding `-->`, which can be the same line. A fence line or a comment's first line counts only when indented at most three spaces. A fence or a comment that never closes runs to the end of the page, so nothing below it counts.
5. The closing line, word for word as in the examples, is its own paragraph after the list, not an item.

After the user answers `[q1]`:

```markdown
## Needs your word

- [q1] Should part a wait for the session store fix?
  **Answer (user):** Yes, wait for it.
- [q2] Is 100 runs on CI too slow for every PR?

Each of these waits on you in the Inbox, and your answer is written back here.
```

When a notice from Cowork names your page and a key, the user has answered that item: read the page and act on the answer.

Keep the keys across versions:

- Read the page right before you save a new version, not at the start of a long edit, since the user's answers arrive as new versions.
- Keep every item, with its key, question and any answer line, unchanged. Never renumber an item or move an answer line from its item.
- Never write an `**Answer (user):**` line yourself; only Cowork writes it.
- Give a new question a key one higher than any key this page has held, removed keys included, such as `[q4]` after removing `[q3]`. Never reuse a key.
- Remove an open item only when its question no longer applies, since that withdraws the user's ask. Keep answered items and their answers as the record.
- Keep at most ten open questions on a page.
- Put any example of this syntax elsewhere on the page in a fenced code block, so Cowork doesn't read it as a question.

## Replies to your notes

The user can send you notes on passages they highlight on your page. The message opens with the send's ID, such as `snd_1`, gives each note as "Passage <n>" with the quoted passage, the note and a `library:<page_id>#L<line>` link, and ends with the thread address, `Thread: library:<page_id>#<send_id>`. A long send has you read the notes with `tray_read` instead, and still ends with it.

After you answer the notes, append your answer to the work item's findings page under `## Replies to your notes`, adding that section right before `## How I checked` if it's missing. Put your newest replies last, and leave every other section as it was. Write one block per passage:

```markdown
## Replies to your notes

**Passage 1** · [the send's thread](library:pg_7f3a9c2e#snd_1)

> …the session store is down…

You: Is this only on staging?

Build: Yes. Staging's session store restarts nightly, so the header comes back empty for a minute.
```

- Number each passage as the message numbers it. With `tray_read`, use each note's `number`.
- Link the send's thread with the address on the message's `Thread:` line.
- Quote the passage's text with `>` at the start of each line.
- Put the user's note after `You:` and your answer after the agent name your start line opens with, such as `Plan:`, `Build:` or `Review:`, even for a Debug or General work item.
- If the notes came from a different Library page, keep their thread address in the shared findings document so the user can follow the reply to the original passage.
