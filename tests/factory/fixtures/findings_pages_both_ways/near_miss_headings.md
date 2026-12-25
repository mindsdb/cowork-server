<!-- findings-fixture open: none · closed: none -->
## What I found

17 of 20 runs passed. Every failure follows a login response with an empty Set-Cookie header.

## Where it stands

Part b is done; part a waits on the session store.

## What I recommend

Keep both parts, and run the login test 50 times before review.

## Needs Your Word

- [q1] Wrong case?

### Needs your word

- [q2] Wrong level?

##Needs your word

- [q3] No space?

## How I checked

I ran `pnpm test login --repeat 20` on the branch and logged each response's headers.
