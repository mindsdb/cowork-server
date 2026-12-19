<!-- findings-fixture open: q1, q2, q3 · closed: none -->
## What I found

17 of 20 runs passed. Every failure follows a login response with an empty Set-Cookie header.

## Where it stands

Part b is done; part a waits on the session store.

## What I recommend

Keep both parts, and run the login test 50 times before review.

## Needs your word

- [q1] Should the release wait for the session store fix?
- [q2] Ship to every customer at once, or behind a flag first?
- [q3] Is Friday too late for the freeze?

Each of these waits on you in the Inbox, and your answer is written back here.

## How I checked

I ran `pnpm test login --repeat 20` on the branch and logged each response's headers.
