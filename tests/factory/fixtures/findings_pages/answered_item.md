<!-- findings-fixture open: q2 · closed: q1 -->
## What I found

17 of 20 runs passed. In the three that failed, every failure follows a login response with an empty Set-Cookie header. The test isn't flaky: the cookie parser throws.

## Where it stands

Part b is done. The header still arrives empty when the session store is down, so part a stays open.

## What I recommend

Keep both parts, and run the login test 50 times before review.

## Needs your word

- [q1] Should part a wait for the session store fix?
  **Answer (user):** Yes, wait for it.
- [q2] Is 100 runs on CI too slow for every PR?

Each of these waits on you in the Inbox, and your answer is written back here.

## Replies to your notes

**Passage 1** · [the send's thread](library:pg_7f3a9c2e#snd_1)

> …the session store is down…

You: Is this only on staging?

Build: Yes. Staging's session store restarts nightly, so the header comes back empty for a minute.

## How I checked

I ran `pnpm test login --repeat 20` on the branch and logged each response's headers.
