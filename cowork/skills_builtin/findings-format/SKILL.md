---
name: findings-format
description: Use for Cowork Factory findings. Plan submits its ticket draft for sign-off. Other agents save their findings as a Library page with library_write, kind findings. Sets the page's sections, the user's open questions under Needs your word, and answers to the user's notes under Replies to your notes.
metadata:
  version: "6"
  cowork.builtin: "findings-format"
---

# Save your findings

Plan's report is its ticket draft, which its sign-off shows. Plan writes a findings page only for its replies to the user's notes, as the last part says.

Every other agent writes its report to the Library with `library_write` before ending the turn that answers its start line. Use kind `findings` and a short, specific title. Cowork records the writer, work item, and project from your session.

## The page

Every findings page has one shape. Cowork shows the page's title above it, so start the Markdown with the first section, with no heading or text before it. Write these level-2 sections, in this order, with no other level-2 heading:

1. `## What I found`: lead with the answer, then give the observations that support it and point to the evidence.
2. `## Where it stands`: say what is confirmed and what is still uncertain.
3. `## What I recommend`: give the next action.
4. `## Needs your word`: only when you have questions that only the user can answer, as the next part says.
5. `## Replies to your notes`: only once you have answered notes the user sent you from the Library, as the last part says.
6. `## How I checked`: give the checks you actually ran.

Use level-3 headings or lower inside a section if it needs them.

## Saving and updating

On the first write, send the title, kind, and Markdown. If the report answers a specific request from the user, put that request in `asked` so the Library can show it with the report. Keep the returned page ID. For a follow-up, read the page with `library_read`, edit its Markdown, and pass its page ID and the returned `version` as `base_version` to `library_write`. Add a one-line `summary` of at most 200 characters on what the new version changes, such as `Add the cause`, which the page's Versions panel shows. A longer summary refuses the whole save with `invalid_argument`. Omitting `asked` on a later save keeps the original request.

If your start line asks you to update a Library page, update that page instead of writing a new one: read it with `library_read`, then save each new version with its page ID and the `version` you read as `base_version`.

If a save returns `concurrent_with`, your save is already the head. Tell the user which version you saved and which concurrent version Cowork kept. That version may be an edit someone made to the page's file outside Cowork. Wait until you can read that earlier version before attempting a reconciliation. Finish with a link of the form `[title](library:<page_id>)`.

If a save returns `page_file_too_large`, `page_file_unreadable` or `page_file_not_text`, Cowork did not save it, because Cowork couldn't read the page's file or keep it as a version. Tell the user which it is: the file is over the size limit (`page_file_too_large`), can't be read (`page_file_unreadable`), or isn't valid UTF-8 text (`page_file_not_text`). Save again after they fix it.

If a save returns `page_file_link`, tell the user that the page or a folder on its path is a link. Cowork kept the stored version. Ask them to restore a regular file at the page's original path through real folders before retrying the save.

## Needs your word

Put a question here only when the user alone can answer it: a choice between options, a priority, or a fact only the user knows. Answer everything else yourself. A sign-off or an approval that your agent's own steps ask for never goes here, even when its ask isn't available; report it as those steps say. Whether to merge is such a sign-off, and when your steps ask for approval of a plan or a fix plan, which fix to make belongs in that plan. Work outside your work item, such as a follow-up work item, never goes here either: recommend it under `## What I recommend`. A question you need answered before your next step goes through `ask_user`. This section holds the ones the work can go on without, and never repeats an `ask_user` question. Cowork turns each open question into an ask in the user's Inbox, and writes the user's answer back under the question. Write no section when you have no such question.

The section looks like this:

```markdown
## Needs your word

- [q1] Should part a wait for the session store fix?
- [q2] Is 100 runs on CI too slow for every PR?

Each of these waits on you in the Inbox, and your answer is written back here.
```

Cowork reads the section by this rule:

1. The section starts at the first line that is exactly `## Needs your word`. It ends at the next heading written with `#` or `##` at the line's start, indented at most three spaces, or at the end of the page. A heading underlined with `===` or `---` ends nothing, so write headings with `#`.
2. Each item is one line that starts at the line's first character with `- [q<n>] `, followed by one question. `<n>` is a positive whole number with no leading zero, and no two items on the page share it. The bracketed part is the item's key.
3. An item is closed when a line below it, before the next item or the end of the section, starts with two spaces and then `**Answer (user):**`. An item with no such line is open.
4. Nothing inside a fenced code block or an HTML comment counts: not the heading, not an item, not an answer line. A fence opens at a line of three or more backticks or tildes, indented at most three spaces; a backtick fence's line holds no other backtick after them, so `` ```code``` `` on one line is inline code and opens nothing. A fence closes only at a line that holds nothing but the same character, at least as many times, indented at most three spaces, so a shorter fence inside a longer one closes nothing. A comment opens at a line that starts with `<!--`, indented at most three spaces, and ends at the first line that holds `-->`, which can be the same line. A fence or a comment that never closes runs to the end of the page, so nothing below it counts.
5. The line "Each of these waits on you in the Inbox, and your answer is written back here." follows the list as its own paragraph. It is not an item.

When the user has answered `[q1]`, the section looks like this:

```markdown
## Needs your word

- [q1] Should part a wait for the session store fix?
  **Answer (user):** Yes, wait for it.
- [q2] Is 100 runs on CI too slow for every PR?

Each of these waits on you in the Inbox, and your answer is written back here.
```

When a notice from Cowork names your page and a key, the user has answered that item. Read the page with `library_read`, and act on the answer under it.

Keep the keys from version to version:

- Read the page with `library_read` right before you save a new version, not at the start of a long edit, since the user's answers arrive as new versions of your page.
- If a save returns `concurrent_with`, the version Cowork kept may hold an answer the user gave meanwhile, which your save left out. Cowork writes that answer back under its item, so read the page again before your next save.
- Keep every item, its key, its question and any answer line under it exactly as they are. Never renumber an item, and never move an answer line away from its item.
- Never write an `**Answer (user):**` line yourself. Only Cowork writes it, from the user's answer.
- Give a new question a key one higher than any key this page has held, removed keys included, such as `[q4]` after you removed `[q3]`. Never reuse a key.
- Remove an open item only when its question no longer applies, since removing it withdraws the user's ask. Keep answered items, with their answers, as the record.
- Keep at most ten open questions on a page.
- When you show an example of this syntax anywhere else on the page, put it inside a fenced code block, so Cowork doesn't read it as a question.

## Replies to your notes

The user can highlight passages on your page, write a note on each, and send them to you. The message opens with the send's ID, such as `snd_1`, and gives each note as "Passage <n>" with the quoted passage, the user's note and a `library:<page_id>#L<line>` link. It ends with the send's thread address, `Thread: library:<page_id>#<send_id>`. A long send asks you to read the notes with the `tray_read` tool instead, and still ends with that address.

After you answer the notes, append your answer to your own findings page, under `## Replies to your notes`. If the page has no such section yet, add it right before `## How I checked`. Add your newest replies at the end of the section, and leave every other section as it was. Write one block for each passage:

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
- Put the user's note after `You:`, and your answer after your agent's name, the one your start line opens with, such as `Plan:`, `Build:` or `Review:`. Use that name even when your work item's kind is Debug or General.
- Write the replies only on your own findings page. When you have none, create it with `library_write`, kind `findings`. Never write them on a page another agent wrote.
