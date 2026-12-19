<!-- findings-fixture open: q2, q3 · closed: q1 -->
## What I found

17 of 20 runs passed. In the three that failed, every failure follows a login response with an empty Set-Cookie header. The test isn't flaky: the cookie parser throws.

You asked for an example of the Needs your word syntax. It looks like this:

```markdown
## Needs your word

- [q8] Should part a wait for the session store fix?
- [q9] Is 100 runs on CI too slow for every PR?
  **Answer (user):** Only on PRs that touch login.

Each of these waits on you in the Inbox, and your answer is written back here.
```

## Where it stands

Part b is done. The header still arrives empty when the session store is down, so part a stays open.

## What I recommend

Keep both parts, and run the login test 50 times before review.

## Needs your word

- [q1] Should part a wait for the session store fix?
  **Answer (user):** use the fake clock
- [q2] Is 100 runs on CI too slow for every PR?

~~~text
- [q7] An example item inside a tilde fence, which is not a question.
~~~

- [q3] Should the retry cap stay at three?

````markdown
```
  **Answer (user):** An answer line inside a fence, which closes no item.
```
````

Each of these waits on you in the Inbox, and your answer is written back here.

## How I checked

I ran `pnpm test login --repeat 20` on the branch and logged each response's headers.
