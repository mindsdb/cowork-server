# Test evidence and execution cohorts

The broad collection and Linux shards upload their evidence on both success and failure so downstream validation can consume it. The macOS and both desktop export jobs also upload their inventory and JUnit on success and failure. The combined Linux and disposable-service archives upload on failure when reports are available. All jobs still generate and validate their reports on successful runs, and the broad aggregate still reports combined coverage. Uploaded artifacts remain available for 14 days; their names include the cohort, workflow run ID and producing attempt, plus the runner OS for desktop export. Test exit status and complete, consistent evidence determine success. Each execution job runs its selection once per producing attempt.

The macOS artifact includes a live pytest log with case IDs. An individual test has three minutes to finish. If it still holds the worker after five minutes, pytest dumps its stacks and xdist replaces the worker. The test step has a separate deadline so the job can upload the log even if pytest cannot finalize JUnit and inventory.

## Which tests run

| Cohort | Existing command/selection | Execution |
| --- | --- | --- |
| Broad PR | Full collection of `tests/ --ignore=tests/integration`, coverage of `cowork` | Linux shards (count in `scripts/test_shard_plan.json`), four xdist workers each; aggregate checks complete union and combined coverage |
| macOS unit tests | On a pull request, the files `scripts/macos_tests.py` chooses; nightly, `tests/ --ignore=tests/integration` against `staging` | Three xdist workers, one for each of the runner's CPUs, on every PR to `staging` that isn't a draft, and in `nightly-macos-unit.yml`, which posts a failure to the engineering Slack channel. A PR runs a test file that names the platform, uses a `cowork/` function or class that compares the platform with `"darwin"` or uses the Seatbelt sandbox, or holds a required case. Cohort `macos-unit` requires the cases in `scripts/macos_required_cases.txt`: both case-insensitive conversation-folder checks, both artifact identity checks, the APFS clone check, all the Codex private-state cases, the case that keeps the factory repository read-only, and the cases that run a Factory agent in 1 to 64 repositories, to pass. `tests/test_macos_unit_workflow.py` fails when a case that skips everywhere but macOS is missing from that list. |
| Disposable services | `make test/services`: `tests/ -m "redis_service or postgres_service"` | Serial; real disposable Redis/PostgreSQL, required prerequisites, exclusive Redis failover operations |
| Desktop export | The export and migration files and native cases listed below, with `-rs` | Serial on each Windows/macOS matrix runner; cohort `desktop-export` |
| Deployed | `make test/integration`: `tests/integration -m "not production_read_only and not redis_service"` | Existing deployment job; documented here, not profiled by this tooling change |
| Production read-only | `make test/integration-production-read-only`: `tests/integration/test_production_read_only.py` | Existing controlled smoke; documented here, not profiled by this tooling change |

Windows and macOS each run `test_artifact_files.py`, `test_markdown_render.py`, `test_artifact_inline.py`, `test_docx_writer.py`, `test_export_hostile.py`, `test_no_fetch.py`, `test_artifact_export_contracts.py`, `test_artifact_export_service.py`, `test_export_child.py`, `test_publish_markdown.py` and `test_migration_backup.py`, all under `tests/`. Both runners also run `tests/factory/test_work_item_cleanup.py` and `tests/factory/test_git_worktree_list.py`. The cleanup file's symlink and mode-000 cases skip on Windows, and so do its writes through a file held open across a folder's move, which Windows refuses. A Windows-only case checks that such a file keeps its folder in place until it closes. Both runners also select three skill-upload boundary cases and nine folder moves in `tests/test_pinned_artifact_move.py`. Windows adds the open-file replacement case in `tests/windows/test_project_file_import_windows.py` and requires a passing result. The distinct platform inventories record filesystem and process differences.

`test/unit` is the broad suite, including API and stateful tests. It does not mean every case is a pure unit test. The personal-skills pilot has 74 API cases in `tests/api/coding/test_personal_skills.py` and 15 model-validation cases in `tests/component/coding/test_personal_skill_import.py`. Both inherit root resource fixtures. Nine API wiring, catalogue and caller-boundary cases mount the full API; the other 65 mount the real personal-skills router with its dependencies and file store. Every API case gets fresh application and filesystem state. Only the three coding-runtime consumers request a fake engine and service. The component cases exercise raw YAML name types and newline handling directly, without an application or client fixture; HTTP cases retain readable errors, no-write checks and successful imports for each newline style. Shared coding fakes live in `tests/support/coding/service_fakes.py`; their callers and root cleanup use the same module. Other layer assignments remain unclassified until inspected. Test function definitions, parameterized cases and semantic behaviors are different counts.

Artifact-export route tests retain all 117 cases. Twenty-eight mounting, validation, PDF-success and concurrent-request cases use the full server; 66 other local HTTP cases use the real artifact-workspace router on a fresh application. The 23 remaining cases keep their existing direct checks, including one self-mounted permission-denial application. Clients are closed without starting the server lifespan. Root resource fixtures and project cleanup remain active.

Comparison tests retain all 147 cases. Eighteen wiring, validation, dispatch and cross-feature cases use the full server; 43 other local HTTP cases mount the real comparison and project routers. Four cases keep their existing full-server applications, and 82 direct or hosted-database cases remain unchanged. All 61 fixture clients get fresh applications and harnesses and close without starting the server lifespan. Root resource fixtures remain active.

Org-list scaling tests keep their 1,000-item datasets and HTTP SQL/file-call assertions. Timed artifact batches write the same files, metadata timestamps and ORM ownership rows with one project lookup and one write commit per nonempty batch. Seeding finishes before request measurements; empty batches do no work. Single-artifact seeding and application/resource fixtures remain unchanged.

Shared coding repository fixtures disable automatic maintenance and garbage collection in each disposable repository before its first commit. Background Git housekeeping can otherwise change the object store during strict before/after snapshot checks. Those checks still compare every source-object file; application Git behavior and global configuration remain unchanged.

A test that asserts a wall-clock budget for a request or the event loop uses the `without_gc_pauses` fixture in `tests/conftest.py`. A pytest worker holds every module the shard imported, about a million objects, and each test that builds an app leaves it behind as cyclic garbage. One full collection of it can stop the process for over a second on a CI runner, which fails a one-second budget whatever the code under test costs. The fixture collects once, then holds the collector off for the test. `tests/factory/_snapshot_budget.py` times a write and the snapshot read after it apart, with the process's CPU time, and the Factory session-state contract records the split as JUnit properties.

## Broad CI shards

The preparation job collects the full broad selection without executing it. `scripts/test_shard_plan.json` sets the shard count and records each module's seconds from an earlier CI run. Modules are sorted by descending recorded seconds, with lexical ties, and each goes to the shard with the least time so far; among shards with equal time, the one with the fewest cases wins. A collected module without a recorded time weighs its case count times the median recorded seconds per case. A recorded module that is no longer collected changes nothing. Every group includes whole modules; skipped and empty modules remain assigned and new cases enter automatically. Timings decide only placement: the aggregate's case, module, guard and coverage checks are the same whatever the plan records. `python -m scripts.test_shards record --inputs <dir>` rewrites the recorded seconds from downloaded `test-inventory-broad-shard-*` artifacts of one run (see the README's testing section). Each shard keeps its actual schema-1 inventory, JUnit and nonhidden `coverage.data` outside the checkout. Local `make test/unit/coverage` stays unsharded, using one worker per logical CPU by default and `PYTEST_WORKERS=0` for a serial control.

Each shard collects `tests/` once, explicitly ignoring integration tests and every module assigned to the other shards. This avoids pytest repeatedly scanning parent directories for individual file arguments. The aggregate requires that exact directory and exclusion list, as well as the unchanged case, module, guard and coverage checks.

Each shard measures coverage through Python's `sys.monitoring` (`COVERAGE_CORE: sysmon` in `tests-unit.yml`). It records the same lines as coverage.py's default tracer and uses less CPU. It can't measure branches on Python 3.12, and coverage.py returns to its default tracer with only a warning when a setting asks for something `sys.monitoring` can't measure. A test in `tests/test_pr_test_execution_workflow.py` fails when a coverage configuration file causes that.

Shards print compact progress instead of a result line for every passing test. Failure tracebacks remain visible, and pytest's built-in `faulthandler_timeout=120` dumps thread stacks when setup, a test or teardown takes over two minutes. This prints stack locations without aborting the test; it does not cover waits after test protocols finish. The `timeout` of 180 seconds in `pyproject.toml` then fails the test by name. Each shard job has a 30-minute deadline. A job timeout may prevent validation and artifact upload from finishing, leaving the Actions log as the only diagnostic evidence. Missing or incomplete reports keep the aggregate failing.

The `run-unit-tests / unit-tests` check verifies that preparation and every matrix job succeeded, then requires exact, disjoint coverage of the full collected IDs, module ownership, markers, and collector skips. On a release PR whose staging test group `promotion-evidence` verified, the check instead requires preparation and the shards to be skipped and the builtin skills manifest to pass. The staging run that `PR tests` links carries the coverage evidence. Missing evidence, unsuccessful execution, source/runtime/configuration differences or incomplete workers fail the check. Every shard's coverage input must be readable, nonempty package measurements with matching settings; the combined measured lines/arcs must equal their union. Only combined coverage is reported. No numeric fail-under policy is added.

The blocking guard also writes a separate schema-1 sidecar for explicit broad inventories. Its name appends `.blocking-guard.json` to the inventory's full basename: `collection.json.blocking-guard.json` and `parallel.json.blocking-guard.json` can coexist. Collection declares the allowed leaves and complete test-module scope without claiming execution. Execution records actual worker observations normalized through the guard's original `unreached` matcher, including wildcard entries. The aggregate requires the collection declaration and every shard's sidecar, matching source/run/producer identities and declarations, four complete worker handoffs per shard, exact module membership and an eligible execution. It unions reached leaves and fails if any declared leaf remains stale. Missing guard artifacts cannot disable this check in a checkout containing `tests/_blocking_guard.py`.

Local broad inventories may omit both GitHub run fields; the original unsharded stale-entry check still runs. Shard composition requires valid CI identities. Filtered, setup-only, stopped or lost-worker executions cannot establish the global guard. Export destinations follow the same fresh, external-path requirement as inventories; nested pytest processes opt in with their own explicit inventory paths.

Artifacts retain their producing attempts. Partial reruns may reuse an earlier successful collection or sibling shard from the same workflow run. The helper selects each cohort's newest producer at or before the consumer attempt, validates its identity and records the selected attempts. It never falls back from invalid newest evidence to an older passing result. Python, test tooling and runner OS/architecture must match where checked. Kernel release, logical CPU count and hosted image identifiers are retained in the reports and differences are logged for diagnosis. Incompatible runtime changes require rerunning collection and its dependent jobs. No artifacts from another run are used.

A singleton collection download may place `inventory.json` directly in the input directory; its validated report supplies the producer identity. Multiple matches retain named directories. The aggregate downloads collection and shard cohorts together to preserve separate inputs.

The aggregate produces `collection.json` and its guard sidecar, `summary.json`, combined `coverage.json`/`coverage.data`, and one `shard-N/` directory per shard with the original execution reports, guard sidecars and coverage inputs. This directory is uploaded as `test-inventory-broad-<run>-<attempt>` only after a job failure, when the output exists. Successful runs retain the required collection and shard artifacts instead. The summary records the global guard result and selected producer attempts. It composes genuine executions; it is not a synthetic schema-1 report. Use `scripts/test_inventory.py check` on each shard inventory/JUnit. Earlier single-run artifacts retain their original layout, and desktop/service artifact layouts are unchanged.

Measure broad CI latency from preparation start through aggregate completion. The aggregate check's own short job duration is not the suite runtime. Compare original cases' outcomes and skips separately when validating a workflow change; a full collection alone does not prove execution equivalence. Inventory probes clear inherited `COVERAGE_FILE` before launching their own measured child pytest runs, so those children cannot replace the enclosing shard's coverage.

## Record a run

Use a new output path outside the checkout for each invocation. The plugin rejects an existing inventory file or a path inside the source tree. Reports fingerprint current tracked and non-ignored untracked source, so uncommitted code is distinguishable. An edit during the run makes the evidence incomplete.

```sh
REPORT_DIR="$(mktemp -d)"
uv run --locked python -m pytest tests/ --ignore=tests/integration --collect-only -q \
  -p scripts.pytest_inventory --test-cohort=broad \
  --test-inventory="$REPORT_DIR/collection.json"
make test/unit/coverage MAKEOVERRIDES= \
  PYTEST="uv run --locked python -m pytest -p scripts.pytest_inventory --test-cohort=broad --test-inventory='$REPORT_DIR/parallel.json' --junitxml='$REPORT_DIR/parallel.xml'"
uv run --locked python scripts/test_inventory.py check "$REPORT_DIR/parallel.json" \
  --junit "$REPORT_DIR/parallel.xml"
```

For a matched serial control, use the same Make invocation with `PYTEST_WORKERS=0` and new `serial.json`/`serial.xml` paths, then run `scripts/test_inventory.py compare serial.json parallel.json`. Paths embedded in the Make command above use a controlled directory without single quotes; quote other paths appropriately.

Pass reporter options directly. Exporting them in `PYTEST_ADDOPTS` makes nested pytest invocations inherit the parent's report destination. `MAKEOVERRIDES=` prevents the outer Make overrides from leaking into nested Make calls, including command-contract tests. Ordinary `make test/unit` and direct pytest invocations remain uninstrumented unless explicitly requested.

## Read the evidence

Schema version 1 records:

- Checkout SHA, start/end source-content fingerprints, dirty state, lock/configuration hashes and reporter hash.
- Python/platform/package versions and an explicit allowlist of CI run, attempt and runner-image identifiers.
- Invocation and selection, ordered parameterized IDs, relative module paths, effective marker names, actual deselections and module-level collection skips/errors.
- Actual coverage enablement, append mode, effective run settings and hashes of the coverage configuration files read.
- Setup/call/teardown events, their outcomes, durations, skip reasons, xfail classification and worker identities.
- Worker collection agreement, completion state, final pytest exit status and elapsed time.

The reporter does not copy captured output, tracebacks, marker argument values or arbitrary environment variables. JUnit is produced by pytest separately. Phase duration sums measure accumulated work, which can exceed wall time under parallel execution. They do not isolate every individual fixture or measure billed runner minutes. `check` prints case outcomes and the slowest 20 cases/modules; JSON retains all phase timings.

A complete report of failing tests remains useful evidence. `check` validates accounting and reports the original exit code; it does not turn those tests into a passing run. An interrupted run, lost worker, changed source or missing phase cannot establish complete execution. A controller finish-hook exception prevents report publication because pytest has not yet determined the final exit status. Module-level skips are not invented test cases. JUnit can contain an extra row when both a test call and teardown fail, so XML row totals alone are not a case inventory.

`compare` requires the same revision/content, configuration, collector, selection, environment, markers, outcomes and skip reasons. Worker counts and timing values may differ. It does not establish that similar assertions are redundant, and it makes no suite-size or speedup claim.

## Preserve cases across revisions

To audit a measurement change that preserves existing node IDs, load identical collector bytes externally in both isolated source trees. Copy `scripts/pytest_inventory.py` into a separate directory, put that directory on `PYTHONPATH`, and use `-p pytest_inventory` for both collection-only runs. Do not load application code from the candidate into the base.

```sh
uv run --locked python scripts/test_inventory.py preserve base-collection.json candidate-collection.json \
  --base-sha "$BASE_SHA" --candidate-sha "$CANDIDATE_SHA" \
  --allowed-additions reviewed-new-case-ids.json
```

The additions file is a reviewed JSON array of exact new node IDs, checked against the authored tests. It is not generated by accepting whatever cases appeared. `preserve` permits the declared source revisions to differ while requiring every old ID and marker set to survive, the same dependency lock and collector, and the same selection and collection skips. This collection audit makes no claim about executed outcomes across revisions. Keep strict execution comparison separate.

A file move changes node IDs, so the command above deliberately rejects it. Before moving cases, record a reviewed one-to-one map of exact old and new IDs, including parameter IDs. Validate each original report with `check`, then use a separate migration audit to apply only that map when comparing case identities, module paths and markers. Require every unmoved case to keep its ID and every addition to match the reviewed additions file. Reject missing cases, duplicate destinations, changed parameters and unexpected markers. Keep the original reports unchanged and verify that deliberately damaged mappings are rejected.

Compare mapped setup/call/teardown outcomes and skip reasons separately using executed reports from the same environment, lock, collector, selection and coverage settings. A successful mapped collection audit does not establish execution equivalence; neither `preserve` nor the same-source `compare` command performs this migration audit.
