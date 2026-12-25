"""Claude Code folder trust, both ways: each cell of both_ways_claude_trust.py runs at the head and is held to the rule
the head states, from the cell's own fields and its outcome at the base, aaecf5661 (factory-m0's tip, this branch's
merge base). ``FIXTURE`` holds the base's outcomes, which both_ways_claude_trust.py captured in an export of that
commit.

The head's rule, per cell (``_expected``), with the name of each change (``REASONS``):

- The window saves the Project's answers through the claude-trust route, which the base doesn't have
  (``trust_route``).
- The go check's and each relaunch's answer carry the answers a Claude Code launch acts on in ``claude_trust``: the
  cell's answers in a Claude Code tab, and none in a Codex tab, where the base's answer had no such field
  (``claude_trust``). The go check reads the answers before a decline after the go, and the relaunches after it.
- A Claude Code go check leaves out each extra folder the Project declines (``declined_folder``). A Codex go check
  keeps every folder.
- A Claude Code spawn may leave out any leased worktree but the working one, in the leased order, where the base took
  only the exact list. Desktop main leaves out each worktree whose repository the Project declines
  (``declined_subset``). The answers can change between the go and the spawn, so the check reads no answer, and a
  spawn that leaves out a worktree the Project doesn't decline is a deliberate new accept (``undeclined_subset``). A
  Codex spawn still names every leased worktree.
- A Claude Code relaunch, the restore and Start again alike, leaves out each worktree whose repository the Project
  declines now, never the working one, where the base passed the folders the spawn registered
  (``declined_worktree``). The decline after the go is one of them. A Codex relaunch keeps every worktree.
- Start again starts a Claude Code agent whose process desktop main stopped at Claude Code's folder-trust prompt, which
  the base refused with ``not_startable_again`` (``start_again``).

Must hold at both commits: a spawn that names a folder the session holds no lease on, or one folder twice, is refused
with ``launch_ended``.

CLAUDE_TRUST_BOTH_WAYS_OUT=<file> writes this commit's capture, for the export of a base, under the commit named by
CLAUDE_TRUST_BOTH_WAYS_COMMIT. CLAUDE_TRUST_BOTH_WAYS_TABLE=<file> writes each changed cell with its base, its head
and its reason as Markdown, once every cell ran in one process (``-n 0``).
"""

import os
from pathlib import Path

import pytest
from cowork.factory import claude_agent_view
from tests.factory import test_start_box
from tests.factory.both_ways_claude_trust import (
    ANSWERS,
    CELLS,
    COMMIT_VAR,
    NOTES,
    OUT_VAR,
    PROMPTS,
    REPOSITORIES,
    WORKING_REPOSITORY,
    GoSeen,
    RelaunchSeen,
    SpawnVerdict,
    TrustCapture,
    TrustCell,
    TrustLabels,
    TrustOutcome,
    capture,
    capture_cells,
    relaunch_dirs,
)

api = test_start_box.api
FIXTURES = Path(__file__).parent / "fixtures"
BASE_COMMIT = "aaecf5661"
FIXTURE = FIXTURES / f"claude_trust_both_ways_{BASE_COMMIT}.json"
TABLE_VAR = "CLAUDE_TRUST_BOTH_WAYS_TABLE"
#: Why a cell's outcome at the head differs from the base's.
REASONS = {
    "trust_route": "The window saves the Project's answers through the claude-trust route, which the base lacks.",
    "claude_trust": ("The go check and the relaunches carry the answers in claude_trust: the cell's in a Claude Code "
                     "tab, none in a Codex tab."),
    "declined_folder": "A Claude Code go check leaves out each extra folder the Project declines.",
    "declined_subset": ("A Claude Code spawn may leave out each worktree whose repository the Project declines, as "
                        "desktop main does."),
    "undeclined_subset": ("A Claude Code spawn may leave out any leased worktree but the working one, since the "
                          "answers can change between the go and the spawn: a deliberate new accept."),
    "declined_worktree": ("A Claude Code relaunch leaves out each worktree whose repository the Project declines "
                          "now, never the working one."),
    "start_again": "Start again starts a Claude Code agent that desktop main stopped at its folder-trust prompt.",
}
NO_TRUST = TrustLabels(trusted_resources=[], declined_resources=[], trusted_folders=[], declined_folders=[])


@pytest.fixture(autouse=True)
def fresh_agent_view(monkeypatch):
    """Each run reads the agent list with no earlier poll of a session."""
    monkeypatch.setattr(claude_agent_view, "_trackers", {})


def load_base() -> TrustCapture:
    return TrustCapture.model_validate_json(FIXTURE.read_text(encoding="utf-8"))


def _declined_now(cell: TrustCell, *, after_go: bool) -> tuple[str, ...]:
    """The repositories the Project declines at the go check (``after_go`` False) or after it."""
    return ANSWERS[cell.answers].declined_resources_now(declined_after_go=cell.declined_after_go if after_go else None)


def _trust(cell: TrustCell, *, after_go: bool) -> TrustLabels:
    """The answers a head's answer carries: none in a Codex tab, the cell's in a Claude Code tab. ``claude_trust``
    lists each kind's answers by when the answer last changed, then by target (``claude_trust._held``): a cell saves
    its set in one write, so its answers come by target, which for an extra folder is its path, and both folders share
    a parent. The decline after the go changes its answer later than the rest."""
    if cell.harness == "codex_tab":
        return NO_TRUST
    answers = ANSWERS[cell.answers]
    late = cell.declined_after_go if after_go else None
    declined = _declined_now(cell, after_go=after_go)
    return TrustLabels(
        trusted_resources=sorted(set(answers.trusted_resources) - set(declined)),
        declined_resources=[*sorted(answers.declined_resources), *([late] if late else [])],
        trusted_folders=sorted(answers.trusted_folders, key=lambda label: label.removeprefix("extra:")),
        declined_folders=sorted(answers.declined_folders, key=lambda label: label.removeprefix("extra:")),
        declined_checkouts=[repository for repository in REPOSITORIES if repository in declined],
    )


def _takes(folders: list[str]) -> bool:
    """Whether a Claude Code spawn's folders are its leased worktrees with some left out: the working one first,
    then the others in the leased order, each once, and no other folder."""
    rest = iter(REPOSITORIES[1:])
    return folders[:1] == [WORKING_REPOSITORY] and all(label in rest for label in folders[1:])


def _spawn(cell: TrustCell, verdict: SpawnVerdict) -> SpawnVerdict:
    # A Codex spawn still names every leased worktree, and every commit refuses a folder with no lease or a folder
    # twice. A Claude Code spawn that leaves out leased worktrees but the working one registers.
    if cell.harness == "codex_tab" or not _takes(verdict.folders):
        return verdict
    return verdict.model_copy(update={"status": 204, "refusal": None})


def _relaunched(cell: TrustCell, restore: RelaunchSeen) -> RelaunchSeen:
    """The head's relaunch, from the base's restore: in a Claude Code tab, the worktrees less each one whose repository
    the Project declines now, never the working one, and the answers in either tab."""
    declined = set(_declined_now(cell, after_go=True)) - {WORKING_REPOSITORY}
    extra_dirs = restore.extra_dirs or []
    if cell.harness == "claude_code":
        extra_dirs = [label for label in extra_dirs if label not in declined]
    return restore.model_copy(update={"extra_dirs": extra_dirs, "claude_trust": _trust(cell, after_go=True)})


def _expected(base: TrustOutcome) -> TrustOutcome:
    """The cell's outcome the head must give, from the cell's fields and the base's outcome."""
    cell = base.cell
    folders = base.go.extra_folders
    if cell.harness == "claude_code":
        folders = [label for label in folders if label not in ANSWERS[cell.answers].declined_folders]
    restore = _relaunched(cell, base.restore)
    start_again = None
    if base.start_again is not None:
        # Start again relaunches the restored agent with the restore's folders and answers.
        start_again = restore.model_copy(update={"status": 200, "refusal": None})
    return base.model_copy(update={
        "answers_saved": None if base.answers_saved is None else 200,
        "declined_after_go": None if base.declined_after_go is None else 200,
        "go": GoSeen(extra_folders=folders, claude_trust=_trust(cell, after_go=False)),
        "spawns": {name: _spawn(cell, verdict) for name, verdict in base.spawns.items()},
        "restore": restore, "start_again": start_again,
    })


def _changes(base: TrustOutcome, expected: TrustOutcome) -> dict[str, str]:
    """Each part of the cell that the head's rule changes, by its name, with the reason (``REASONS``)."""
    cell, found = base.cell, {}
    if base.answers_saved != expected.answers_saved:
        found["answers_saved"] = "trust_route"
    if base.declined_after_go != expected.declined_after_go:
        found["declined_after_go"] = "trust_route"
    if base.go.extra_folders != expected.go.extra_folders:
        found["go.extra_folders"] = "declined_folder"
    if base.go.claude_trust != expected.go.claude_trust:
        found["go.claude_trust"] = "claude_trust"
    declined = set(_declined_now(cell, after_go=True))
    for name, verdict in base.spawns.items():
        if verdict != expected.spawns[name]:
            left_out = set(REPOSITORIES) - set(verdict.folders)
            found[f"spawns.{name}"] = "declined_subset" if left_out <= declined else "undeclined_subset"
    for leg in ("restore", "start_again"):
        before, after = getattr(base, leg), getattr(expected, leg)
        if before is None or after is None:
            continue
        if before.status != after.status:
            found[leg] = "start_again"
        elif before.extra_dirs != after.extra_dirs:
            found[f"{leg}.extra_dirs"] = "declined_worktree"
        if before.claude_trust != after.claude_trust:
            found[f"{leg}.claude_trust"] = "claude_trust"
    return found


def misses(base: list[TrustOutcome], head: list[TrustOutcome]) -> dict[str, str]:
    """Each cell whose head outcome isn't the rule's, by its label."""
    assert [outcome.cell for outcome in head] == [outcome.cell for outcome in base]
    return {
        old.cell.id: f"head {_json(new)}, rule {_json(expected)}"
        for old, new in zip(base, head, strict=True) if new != (expected := _expected(old))
    }


def _json(outcome: TrustOutcome) -> str:
    """``outcome`` as JSON, without the parts it doesn't have."""
    return outcome.model_dump_json(exclude_none=True)


def _folders(labels: list[str] | None) -> str:
    """A list of labels in the table: the worktrees it leaves out of the sixteen beside the working one, and anything
    else it names."""
    if labels is None:
        return "none"
    others = list(REPOSITORIES[1:])
    shown = [label for label in labels if label != WORKING_REPOSITORY]
    if shown == others:
        return "all 16 worktrees"
    if [label for label in shown if label in others] == [label for label in others if label in shown] and set(
        shown,
    ) <= set(others):
        return "16 worktrees less " + ", ".join(label for label in others if label not in shown)
    return ", ".join(labels)


def _repositories(labels: list[str]) -> str:
    """Labels in the table, with most of the seventeen repositories in their order as ``all 17 less`` the rest."""
    left_out = [repository for repository in REPOSITORIES if repository not in labels]
    if labels == [repository for repository in REPOSITORIES if repository in labels] and len(left_out) < len(labels):
        return "all 17" + (f" less {', '.join(left_out)}" if left_out else "")
    return ", ".join(labels)


def _words(value: object) -> str:
    """One part of a cell's outcome in the table."""
    if value is None:
        return "none"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, SpawnVerdict):
        return f"{value.status} {value.refusal}" if value.refusal else str(value.status)
    if isinstance(value, RelaunchSeen):
        return f"{value.status} {value.refusal}" if value.refusal else f"{value.status}, {_folders(value.extra_dirs)}"
    if isinstance(value, TrustLabels):
        parts = [f"{name} {_repositories(labels)}" for name, labels in value.model_dump().items() if labels]
        return "; ".join(parts) if parts else "empty"
    if isinstance(value, list):
        return _folders(value)
    assert isinstance(value, str)
    return value


def _part(outcome: TrustOutcome, name: str) -> object:
    value: object = outcome
    for step in name.split("."):
        value = value[step] if isinstance(value, dict) else getattr(value, step)
    return value


def table(base: TrustCapture, head: list[TrustOutcome]) -> str:
    """Each changed part of each cell, base and head, with its reason, as Markdown."""
    lines = [f"Base {base.commit} ({base.tree}), head.", "", "| Cell | Part | Base | Head | Reason |",
             "| --- | --- | --- | --- | --- |"]
    for old, new in zip(base.outcomes, head, strict=True):
        for name, reason in _changes(old, _expected(old)).items():
            lines.append(f"| `{old.cell.id}` | {name} | {_words(_part(old, name))} | {_words(_part(new, name))} | "
                         f"{reason} |")
    return "\n".join(lines) + "\n"


def test_the_fixture_names_its_commit_and_keeps_every_worktree_on_a_relaunch():
    """The base relaunched every Claude Code agent with the sixteen worktrees its spawn registered, whatever the
    answers, and the fixture's ``relaunch_dirs`` are its restores' ``extra_dirs``, which the desktop run reads."""
    base = load_base()
    assert (base.commit, base.tree) == (BASE_COMMIT, f"base-{BASE_COMMIT}")
    assert [outcome.cell for outcome in base.outcomes] == list(CELLS)
    assert base.relaunch_dirs == relaunch_dirs(base.outcomes)
    assert base.relaunch_dirs == {answers: list(REPOSITORIES[1:]) for answers in ANSWERS}


def test_each_reason_names_a_change_and_the_folders_are_the_desktop_runs():
    base = load_base()
    assert {reason for outcome in base.outcomes for reason in _changes(outcome, _expected(outcome)).values()} == set(
        REASONS,
    )
    assert all(outcome.go.extra_folders == [NOTES, PROMPTS] for outcome in base.outcomes)


def test_a_spawn_naming_a_folder_with_no_lease_or_a_folder_twice_was_refused_at_the_base():
    """Must hold at both commits: the head's run checks it again for each cell."""
    for outcome in load_base().outcomes:
        for name in ("not_leased", "twice"):
            assert (outcome.spawns[name].status, outcome.spawns[name].refusal) == (404, "launch_ended"), (
                outcome.cell.id, name,
            )


def test_a_claude_code_spawn_that_leaves_out_an_undeclined_worktree_is_a_deliberate_new_accept():
    """The base refused it in every Claude Code cell, and the head's rule registers it, since the answers desktop
    main read for the spawn can differ from the Project's by then. A Codex spawn is still refused."""
    for outcome in load_base().outcomes:
        verdict = outcome.spawns["undeclined_left_out"]
        assert (verdict.status, verdict.refusal) == (404, "launch_ended"), outcome.cell.id
        accepted = _expected(outcome).spawns["undeclined_left_out"].status == 204
        assert accepted is (outcome.cell.harness == "claude_code"), outcome.cell.id
        if accepted:
            assert _changes(outcome, _expected(outcome))["spawns.undeclined_left_out"] == "undeclined_subset"


# A full capture runs every cell through the routes, past pytest's default timeout.
@pytest.mark.timeout(600)
async def test_the_capture_writes_this_commits_outcomes(api, factory_home, tmp_path):
    out = os.environ.get(OUT_VAR)
    if not out:
        pytest.skip(f"{OUT_VAR} names no file")
    result = await capture(client=api, home=factory_home.home, db_uri=factory_home.db_uri, root=tmp_path / "world",
                           commit=os.environ.get(COMMIT_VAR, "head"), cells=capture_cells())
    Path(out).write_text(result.dump(), encoding="utf-8")


#: The head's outcome per cell, as each cell's run left it, for the table.
HEAD_RUNS: dict[str, TrustOutcome] = {}


# Each cell runs in its own test, with a store of its own, so no one test runs for minutes.
@pytest.mark.timeout(300)
@pytest.mark.parametrize("cell", CELLS, ids=lambda cell: cell.id)
async def test_each_cell_gives_the_heads_rule(api, factory_home, tmp_path, cell):
    (base,) = [outcome for outcome in load_base().outcomes if outcome.cell == cell]
    head = await capture(client=api, home=factory_home.home, db_uri=factory_home.db_uri, root=tmp_path / "world",
                         commit="head", cells=[cell])
    (outcome,) = head.outcomes
    HEAD_RUNS[cell.id] = outcome
    for name in ("not_leased", "twice"):
        assert (outcome.spawns[name].status, outcome.spawns[name].refusal) == (404, "launch_ended"), name
    found = misses([base], head.outcomes)
    assert not found, "\n".join(f"{label}: {miss}" for label, miss in found.items())


@pytest.fixture(scope="module", autouse=True)
def _write_table():
    """Write the table once every cell ran in this process (``-n 0``)."""
    yield
    if (path := os.environ.get(TABLE_VAR)) and set(HEAD_RUNS) == {cell.id for cell in CELLS}:
        Path(path).write_text(table(load_base(), [HEAD_RUNS[cell.id] for cell in CELLS]), encoding="utf-8")
