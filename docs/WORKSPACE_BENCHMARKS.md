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

Run the **Workspace benchmarks** workflow manually with `calibrate=true` for three trials. Pull requests that change the benchmark also collect three trials while the budgets file is absent. Keep the revision and measurements from repeated passing runs for each runner OS. Investigate structural failures before setting limits. In particular, a legacy fork that creates a second copy and baseline is a regression even on APFS.

Create `scripts/workspace_budgets.json` with top-level keys `darwin`, `linux` and `win32`. Each object requires numeric `max_peak_bytes`, `max_residual_bytes` and `max_operation_ms`. Use observed maxima across all scenarios on that platform, allowing for retained task history and measured runner variability. Document the passing revisions, runner images, measured spread and chosen allowances alongside the limits. Verify each platform by adding `--budgets scripts/workspace_budgets.json` to the CLI invocation. Any scenario exceeding a limit fails.

No numeric budgets have been calibrated yet. The scheduled workflow fails closed while budgets are missing. GitHub runs scheduled workflows from the default branch, so ensure the workflow is present there before relying on nightly coverage.
