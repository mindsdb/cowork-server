# Code Mode workspace benchmarks (ENG-3287)

Run from the server checkout with Git on PATH and development dependencies installed.

```sh
uv run --locked python -m scripts.benchmark_workspaces --output measurements.json
uv run --locked pytest tests/test_benchmark_workspaces.py
```

The CLI creates a temporary Cowork home and database. It drives the local coding service with a fake engine. No model or credentials are needed. It returns a nonzero status on a structural failure even when collecting calibration data. The report is written after each scenario so a failure in one scenario leaves evidence from the others.

## Workload

Each scenario starts with 3,072 small dependency files and 24 MiB of random payload written under node_modules. The single Git repository and each of the three child repositories commit source and ignore dependencies. The parent has no Git metadata. A plain folder has no repositories. The legacy scenario recreates the parent fixture and uses the existing test helper to seed a folder copy as an older server would. The service refuses to fork a standalone legacy copy before it allocates a child. The original task keeps its edits and its baseline. Multi-folder project forks keep their existing isolation behavior.

Each scenario runs three cycles. Creation includes preparation and a fake turn. The benchmark makes a small edit, forks, archives both tasks, waits up to 60 seconds for pending removals and checks archived histories. The parent and plain folder use server defaults. Windows can refuse a folder without Git. A recognized refusal is recorded separately and cannot leave a workspace or baseline. The single repository requests a worktree so archive includes release. It also restores the parent, verifies the edit and archives it again.

## Reading a report

- All space readings use available bytes on the managed storage filesystem. The baseline follows fixture construction. Each operation records before and after samples and elapsed milliseconds. The last sample precedes disposal of all task records and fixtures.
- `peak_bytes` is the largest observed drop from baseline at any sample. A brief peak inside an operation may escape sampling.
- Each cycle reports `recovered_bytes` from just before the first archive through the first cleanup wait, and signed `residual_bytes` from baseline through the end of the cycle. The scenario reports the maximum positive cumulative residual across cycles. Other jobs on the volume can cause negative readings.
- `operation_ms` is the longest operation across cycles. Raw timings include archive with release, cleanup wait and restore separately where supported.
- New workspace and baseline directories are counted independently. A new pair fails the run even when shared blocks hide the physical cost. Only the intentional legacy seed is exempt. A retained legacy seed continues to contribute to the disk readings.

## Calibration

The initial budgets use [three passing trials on each hosted image](https://github.com/mindsdb/cowork-server/actions/runs/50882002894) at merge revision `f27ad98c5c86317f1e5dd613265b62b642fc8cd9`. Each range covers the largest value across the four scenarios in each trial. Disk figures use MiB. The disk limit applies independently to peak and cumulative residual.

| Runner | Peak | Residual | Longest operation (ms) | Legacy disk limit | Time limit (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| macos-latest | 5.04–7.88 | 5.04–7.77 | 324–494 | 64 | 2,000 |
| ubuntu-latest | 220.20 | 220.20 | 699–702 | 320 | 3,000 |
| windows-latest | 146.61–170.19 | 146.61–170.19 | 4,610–4,861 | 256 | 15,000 |

Current workspaces have a 16 MiB disk limit except for Windows Git worktrees. Their initial peaks were 7.88 MiB on macOS, 0.43 MiB on Linux and 1.69 MiB on Windows. A [later Windows run](https://github.com/mindsdb/cowork-server/actions/runs/51216266173) reached 30.47 MiB during the third restore and archive. The volume readings cannot identify which process wrote those bytes. Windows Git worktrees have a 64 MiB limit to allow for that variation. Each scenario records its own limits in the report.

On every platform, the Git scenario checks for ignored `node_modules` directly after creation, fork and restore. A copy fails even when the volume readings stay flat.

The legacy scenario intentionally keeps three seeds with their baselines and histories. The legacy limits allow 56–100 MiB above observed maxima for unrelated writes and runner variation, including the 24 MiB spread on Windows. The timing limits allow roughly three to four times the observed maximum for cold starts. Preparation has a separate 120-second safety timeout. Time spent preparing still counts against the operation limit. A duplicate workspace and baseline always fails even if it fits inside those allowances.

Run `uv run --locked python -m scripts.benchmark_workspaces --budgets scripts/workspace_budgets.json --output measurements.json` to enforce limits. The nightly job checks staging. The workflow must be on the default branch for schedules to start.

For recalibration, run **Workspace benchmarks** manually with `calibrate=true`. It collects three trials per runner with structural checks active. Investigate any regressions before updating the limits and record the revision, runner images and spread here.
