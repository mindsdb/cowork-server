<!-- findings-fixture open: q1 · closed: none -->
## What I found

The skill asks for this shape:

```markdown
## Needs your word

- [q1] An example question?
- [q2] Another example?
```

## Needs your word

- [q1] Should the docs show this example?

Each of these waits on you in the Inbox, and your answer is written back here.

## How I checked

I ran `pnpm test login --repeat 20` on the branch and logged each response's headers.
