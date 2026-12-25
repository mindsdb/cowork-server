<!-- findings-fixture open: q1, q2, q3, q4, q5, q6, q7, q8, q9, q10, q11, q12 · closed: none -->
## What I found

17 of 20 runs passed. Every failure follows a login response with an empty Set-Cookie header.

## Where it stands

Part b is done; part a waits on the session store.

## What I recommend

Keep both parts, and run the login test 50 times before review.

## Needs your word

- [q1] Keep check 1 in the release gate?
- [q2] Keep check 2 in the release gate?
- [q3] Keep check 3 in the release gate?
- [q4] Keep check 4 in the release gate?
- [q5] Keep check 5 in the release gate?
- [q6] Keep check 6 in the release gate?
- [q7] Keep check 7 in the release gate?
- [q8] Keep check 8 in the release gate?
- [q9] Keep check 9 in the release gate?
- [q10] Keep check 10 in the release gate?
- [q11] Keep check 11 in the release gate?
- [q12] Keep check 12 in the release gate?

Each of these waits on you in the Inbox, and your answer is written back here.

## How I checked

I ran `pnpm test login --repeat 20` on the branch and logged each response's headers.
