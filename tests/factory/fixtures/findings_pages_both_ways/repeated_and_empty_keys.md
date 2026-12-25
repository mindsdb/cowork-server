<!-- findings-fixture open: q1 · closed: none -->
## What I found

17 of 20 runs passed. Every failure follows a login response with an empty Set-Cookie header.

## Where it stands

Part b is done; part a waits on the session store.

## What I recommend

Keep both parts, and run the login test 50 times before review.

## Needs your word

- [q1] Should part a wait?
- [q1] The same key again?
- [q2] 
- [q03] A leading zero?

Each of these waits on you in the Inbox, and your answer is written back here.

## How I checked

I ran `pnpm test login --repeat 20` on the branch and logged each response's headers.
