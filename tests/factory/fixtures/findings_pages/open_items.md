<!-- findings-fixture open: q1, q2 · closed: none -->
## What I found

17 of 20 runs passed. In the three that failed, every failure follows a login response with an empty Set-Cookie header. The test isn't flaky: the cookie parser throws.

## Where it stands

Part b is done. The header still arrives empty when the session store is down, so part a stays open.

## What I recommend

Keep both parts, and run the login test 50 times before review.

## Needs your word

- [q1] Should part a wait for the session store fix?
- [q2] Is 100 runs on CI too slow for every PR?

Each of these waits on you in the Inbox, and your answer is written back here.

## How I checked

I ran `pnpm test login --repeat 20` on the branch and logged each response's headers.
