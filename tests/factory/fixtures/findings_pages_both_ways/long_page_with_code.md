<!-- findings-fixture open: q1, q2 · closed: none -->
## What I found

The parser throws on an empty header:

```python
def parse(header: str) -> dict:
    if not header:
        raise ValueError('empty')  # ``` inside a string
    return dict(part.split('=') for part in header.split(';'))
```

| Run | Result |
| -- | -- |
| 1 | pass |
| 2 | fail |

See [the log](https://example.com/log) for each run.

## Where it stands

Fixed in the branch, not yet reviewed.

## Needs your word

- [q1] Should the fix go out before the session store change?
- [q2] Do we keep the retry, or drop it once the fix lands?

Each of these waits on you in the Inbox, and your answer is written back here.

## How I checked

I ran `pnpm test login --repeat 20` on the branch and logged each response's headers.
