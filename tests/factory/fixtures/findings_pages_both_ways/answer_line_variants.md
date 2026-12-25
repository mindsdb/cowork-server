<!-- findings-fixture open: q2, q3 · closed: q1 -->
## What I found

17 of 20 runs passed. Every failure follows a login response with an empty Set-Cookie header.

## Where it stands

Part b is done; part a waits on the session store.

## What I recommend

Keep both parts, and run the login test 50 times before review.

## Needs your word

- [q1] Should part a wait?

  **Answer (user):** Yes, after a blank line.
- [q2] Is 100 runs too slow?
   **Answer (user):** Three spaces is no answer line.
- [q3] Who owns the list?
**Answer (user):** No indent is no answer line.

Each of these waits on you in the Inbox, and your answer is written back here.

## How I checked

I ran `pnpm test login --repeat 20` on the branch and logged each response's headers.
