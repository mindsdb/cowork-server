"""Both ways for a Project's extra folders on a Codex · MindsHub agent: Start work, Build and Review in each Code
Project mode, through the routes desktop calls (both_ways_extra_folders.py). The base launches come from the fixture
below, which the same module captured in an export of c65d15d95, the factory-m0 commit this branch merged in last.
Its hand-off lines also name `resume_card_write`, and its Review launches include the approval for GitHub thread actions.
The test reads Review's sign-off stop and Plan's ticket approval in the head's words, each frame's
sentence on the work item note's append, which the head's sidecar serves and the base's did not
(both_ways_frame.with_head_note_append), and Start work's hand-off summary, which carries the ticket draft only
(both_ways_frame.with_head_plan_hand_off). Start work's frame names no append, so it keeps the base's words there.
Build's and Review's frames gained the sentence that has them load the shared review skill
(both_ways_frame.with_head_shared_review). Review's frame lost its last stop, Ask for reviews, and gained a line on
the PR's threads (both_ways_frame.with_head_review_end). A title's own double quotes read as single ones inside the frame's
(both_ways_frame.with_head_title_quotes).

The fixture predates repository facts, so each base launch first gains their memory line and instruction
(``_with_repository_facts``), and each Review launch gains its provisional findings line and typed findings hand-off
(``_with_review_findings``). The fixture also predates the task model header on the MindsHub provider, so each base
launch's config gains it after the wire API (``_with_task_model_header``).
A Project that lists no extra folders then launches every agent as the base did, an Approve for me or Full access
Project's as the base's Ask for approval Project's (``_base``), and its configs name no extra folders. A
Project that lists two adds only the folders: to each config's additional folders and extra folders, to its developer
instructions as one paragraph before the memory proposal instruction, to the macOS profile as each folder's .claude
and .git read-only entries, and, on a turn that writes, as a writable folder in the profile and on Linux.

One case changes with the draft PR tool. The base's Build frame ends with a hand-off that offers Start Review on Sign
off. With ``pr_create_draft`` served, the head's Build opens its draft PRs after Sign off and then names Review itself,
and Review's frame gains a Push fixes line before its hand-off (``both_ways_draft_prs.with_draft_pr_hand_off``). The
fixture keeps the base's text, and ``test_the_draft_pr_hand_off_changes_only_the_frames_of_the_agents_that_push`` pins
which launches change.
"""

import re
from pathlib import Path

import pytest

from cowork.coding.contracts import PermissionMode, effective_permission_mode
from cowork.coding.engines.base import TASK_MODEL_HEADER
from cowork.coding.engines.codex_config import toml_string
from cowork.factory.contract import COWORK_TOOL_TIMEOUT_SECONDS, FACTORY_PROJECT_EXTRA_FOLDERS_PATH
from cowork.factory.draft_prs import DRAFT_PR_AGENTS
from cowork.factory.launch_frame import FINDINGS_FIRST_AGENTS
from cowork.factory.launch_memory import extra_folders_instruction
from cowork.factory.memory_instructions import MEMORY_PROPOSAL_INSTRUCTION
from cowork.factory.work_item_contracts import short_work_item_id
from tests.codex_globs import changed, codex_denies
from tests.factory import test_engine_launch
from tests.factory.both_ways_draft_prs import with_draft_pr_hand_off
from tests.factory.both_ways_extra_folders import (
    EXTRA_FOLDERS, EngineLaunch, EngineLaunches, ExtraFolderRuns, run_extra_folder_agents, use_test_home,
)
from tests.factory.both_ways_frame import (
    with_default_factory_instructions,
    with_head_names, with_head_note_append, with_head_plan_hand_off, with_head_review_end, with_head_send_back,
    with_head_shared_review, with_head_sign_off_and_ticket, with_head_title_quotes,
)
from tests.factory.test_standards_both_ways import with_review_findings
from tests.factory.test_start_box import START

api = test_engine_launch.api
body = test_engine_launch.body
local_engine = test_engine_launch.local_engine

BASE = ExtraFolderRuns.model_validate_json(with_head_send_back(with_head_names(with_head_plan_hand_off(with_head_sign_off_and_ticket(
    (Path(__file__).parent / "fixtures" / "extra_folders_engine_c65d15d95.json").read_text(encoding="utf-8"),
)))))


#: The memory proposal instruction as the base launched it, before repository facts joined it.
BASE_PROPOSAL_INSTRUCTION = MEMORY_PROPOSAL_INSTRUCTION.split(" Before you run a repository's checks")[0]
#: The memory line a work item on the test's one repository adds, with no fact saved yet.
REPOSITORY_LINE = (
    'Repository facts: example/parser (0). memory_read reads them (scope "repository", repo as listed here).'
)


def _with_repository_facts(launch: EngineLaunch) -> EngineLaunch:
    """``launch`` with what repository facts add to every engine launch: the memory line that names the work
    item's repository, and the proposal instruction's sentences on reading and proposing facts."""
    def added(text: str) -> str:
        assert text.count(BASE_PROPOSAL_INSTRUCTION) == 1
        return text.replace(BASE_PROPOSAL_INSTRUCTION, f"{REPOSITORY_LINE}\n\n{MEMORY_PROPOSAL_INSTRUCTION}")

    thread = launch.thread_params["developerInstructions"]
    return launch.model_copy(update={
        "developer_instructions": added(launch.developer_instructions),
        "thread_params": {**launch.thread_params, "developerInstructions": added(thread)},
    })


def _with_head_note_append(launch: EngineLaunch) -> EngineLaunch:
    """Add the note append instruction, the shared review skill's sentence and the shared safety rules to both copies of
    the launch instructions."""
    def updated(text: str) -> str:
        text = with_head_title_quotes(text)
        text = with_head_shared_review(with_head_note_append(text, agent=launch.agent), agent=launch.agent)
        return with_default_factory_instructions(text, agent=launch.agent)

    return launch.model_copy(update={
        "developer_instructions": updated(launch.developer_instructions),
        "thread_params": {**launch.thread_params, "developerInstructions": updated(launch.thread_params["developerInstructions"])},
    })


def _with_head_review_end(launch: EngineLaunch) -> EngineLaunch:
    """Review's frame in the config and the thread, ending at the sign-off stop as the head's does."""
    return launch.model_copy(update={
        "developer_instructions": with_head_review_end(launch.developer_instructions, agent=launch.agent),
        "thread_params": {**launch.thread_params, "developerInstructions": with_head_review_end(
            launch.thread_params["developerInstructions"], agent=launch.agent)},
    })


def _with_review_findings(launch: EngineLaunch) -> EngineLaunch:
    """Apply Review's findings instructions to the config and the thread."""
    if launch.agent not in FINDINGS_FIRST_AGENTS:
        return launch
    thread = launch.thread_params["developerInstructions"]
    return launch.model_copy(update={
        "developer_instructions": with_review_findings(launch.developer_instructions, agent=launch.agent),
        "thread_params": {**launch.thread_params, "developerInstructions": with_review_findings(thread, agent=launch.agent)},
    })


def _with_draft_pr_hand_off(launch: EngineLaunch) -> EngineLaunch:
    """``launch`` with the head's hand-off for a sidecar that serves ``pr_create_draft``, in its config's
    instructions and in its thread's."""
    thread = launch.thread_params["developerInstructions"]
    return launch.model_copy(update={
        "developer_instructions": with_draft_pr_hand_off(launch.developer_instructions),
        "thread_params": {**launch.thread_params, "developerInstructions": with_draft_pr_hand_off(thread)},
    })


#: The MindsHub provider's wire API entry, which the task model header follows in a launch's config.
WIRE_API_OVERRIDE = 'model_providers.mindshub.wire_api="responses"'


def _with_question_wait(launch: EngineLaunch) -> EngineLaunch:
    """``launch`` with the head's tool timeout for Cowork's own MCP server, which covers a held question."""
    base, head = (f"mcp_servers.cowork.tool_timeout_sec={seconds}" for seconds in (600, COWORK_TOOL_TIMEOUT_SECONDS))
    assert launch.config_overrides.count(base) == 1
    return launch.model_copy(update={
        "config_overrides": [head if entry == base else entry for entry in launch.config_overrides],
    })


def _with_task_model_header(launch: EngineLaunch) -> EngineLaunch:
    """``launch`` with the header that names the task's model to MindsHub, after the provider's wire API entry, as
    the head's Codex config writes it."""
    overrides = list(launch.config_overrides)
    model, = (entry.removeprefix("model=") for entry in overrides if entry.startswith("model="))
    header = f"model_providers.mindshub.http_headers={{{toml_string(TASK_MODEL_HEADER)}={model}}}"
    overrides.insert(overrides.index(WIRE_API_OVERRIDE) + 1, header)
    return launch.model_copy(update={"config_overrides": overrides})


#: The plan tool's entry, which the head's Codex config writes after the web search entry.
UPDATE_PLAN_OVERRIDE = "tools.update_plan.enabled=true"
#: The entry that lets a task that can ask approve one command's network or path, after the profile's entries.
EXEC_APPROVALS_OVERRIDE = "features.exec_permission_approvals=true"


def _with_plan_tool_and_command_approvals(launch: EngineLaunch) -> EngineLaunch:
    """``launch`` with the plan tool on after the web search entry, and per-command approvals after the entries of
    a profile that writes, as the head's Codex config writes them."""
    overrides = list(launch.config_overrides)
    web_search = next(index for index, entry in enumerate(overrides) if entry.startswith("web_search="))
    overrides.insert(web_search + 1, UPDATE_PLAN_OVERRIDE)
    granted = effective_permission_mode(launch.permission_mode, launch.task_mode, writes_allowed=True)
    if launch.filesystem is not None and granted != PermissionMode.read_only:
        overrides.insert(web_search, EXEC_APPROVALS_OVERRIDE)
    return launch.model_copy(update={"config_overrides": overrides})


def _without_deny_trees(table: dict[str, str]) -> dict[str, str]:
    """``table`` without the rules the head adds to deny everything under a path the table denies, so that a command
    approved for more access still cannot reach inside it."""
    return {
        path: access for path, access in table.items()
        if not (path.endswith("/**") and access == "none" and table.get(path.removesuffix("/**")) == "none")
    }


_GLOB = set("*?[{")
#: A branch worktree's folder name as the capture writes it.
_BRANCH_FOLDER = re.compile(r"bw_x+")


def _folder(key: str) -> str:
    """The folder whose children a deny rule names: ``key`` up to its last ``/`` outside a character class."""
    depth, cut = 0, 0
    for index, char in enumerate(key):
        depth += char == "["
        depth -= char == "]" and depth > 0
        if char == "/" and not depth:
            cut = index
    return key[:cut]


def _denial_differences(head: dict[str, str], base: dict[str, str]) -> list[str]:
    """How the two profile tables differ in what they grant and deny.

    Every entry that grants something must be the same. So must every ``none`` path outside the folders whose
    children the tables deny one by one, such as the master key or a private home. Inside those folders, the head
    writes the base's denials in another shape, so the rules are compared by what they deny: each child name either
    table names there, plus ``.git``, which the cache rule in ``codex_config.task_private_rules`` keeps, with each of
    its prefixes, each one-character change and one longer, each as a folder and with a file below it. A ``*`` in a
    folder reads as ``x``.

    The capture writes a branch worktree's digest as x only where its letters follow ``bw_``, and the head's brace rules
    split the digest into pieces that keep their letters. So in the folder of branch worktrees, the two tables must
    only both deny a child that isn't granted. ``test_factory_rules_open_only_the_granted_worktrees`` in
    tests/test_coding_private_state.py checks that folder's rules with real digests.
    """
    def granted(table: dict[str, str]) -> dict[str, str]:
        return {key: access for key, access in table.items() if access != "none"}

    def folders(table: dict[str, str]) -> set[str]:
        return {_folder(key) for key, access in table.items() if access == "none" and _GLOB & set(key)}

    denying = folders(head) | folders(base)

    def fixed(table: dict[str, str]) -> set[str]:
        return {key for key, access in table.items() if access == "none" and _folder(key) not in denying}

    differences = [f"granted {key}: head {head.get(key)}, base {base.get(key)}"
                   for key in sorted({key for key, _ in granted(head).items() ^ granted(base).items()})]
    differences += [f"denied path {key}: in the head only" for key in sorted(fixed(head) - fixed(base))]
    differences += [f"denied path {key}: in the base only" for key in sorted(fixed(base) - fixed(head))]

    def by_folder(table: dict[str, str]) -> dict[str, dict[str, str]]:
        groups: dict[str, dict[str, str]] = {}
        for key, access in table.items():
            if access == "none" and _folder(key) in denying:
                groups.setdefault(_folder(key).replace("*", "x"), {})[key] = access
        return groups

    rules = {"head": by_folder(head), "base": by_folder(base)}
    probes: set[Path] = set()
    for folder in denying:
        names = {".git"} | {
            key[len(folder) + 1:].split("/")[0] for key in (*head, *base) if key.startswith(folder + "/")
        }
        names = {name for name in names if name and not _GLOB & set(name)}
        if any(_BRANCH_FOLDER.fullmatch(name) for name in names):
            for side, table in (("head", head), ("base", base)):
                if not codex_denies(table, Path(folder) / "another"):
                    differences.append(f"{folder}/another: the {side} doesn't deny it")
            for groups in rules.values():
                groups.pop(folder.replace("*", "x"), None)
            continue
        for name in names:
            near = {name, name + "0", *(name[:length] for length in range(1, len(name)))}
            near |= {changed(name, index) for index in range(len(name))}
            probes |= {Path(folder.replace("*", "x")) / sibling for sibling in near - {".", ".."}}
    probes |= {Path(key) for groups in rules.values() for group in groups.values() for key in group
               if not _GLOB & set(key)}
    # The branch folder's own rules are left out above, so a probe there would read only the other side's literals.
    probes = {probe for probe in probes if str(probe.parent).replace("*", "x") in {*rules["head"], *rules["base"]}}
    for probe in sorted(probes | {probe / "file" for probe in probes}):
        ancestors = [str(path) for path in probe.parents]
        denied = {
            side: codex_denies({key: access for folder in ancestors for key, access in groups.get(folder, {}).items()},
                               probe)
            for side, groups in rules.items()
        }
        if denied["head"] != denied["base"]:
            differences.append(f"{probe}: head denies {denied['head']}, base denies {denied['base']}")
    return differences


def _base(mode: PermissionMode) -> EngineLaunches:
    """The base launches with the note's append, repository facts, the draft PR hand-off, Review's findings
    instructions, the task model header, the plan tool, the per-command approvals and the wait of a held question. The
    base's writers ran in their Project's own mode, and the head's run in Ask for approval on an Approve for me or Full
    access Project, so there they launch as the base's did on an Ask for approval Project."""
    launched_as = PermissionMode.read_only if mode == PermissionMode.read_only else PermissionMode.supervised
    run, = (run for run in BASE.runs if run.project_mode == launched_as)
    return run.model_copy(update={"launches": [
        _with_question_wait(_with_plan_tool_and_command_approvals(_with_task_model_header(
            _with_head_review_end(_with_review_findings(_with_draft_pr_hand_off(_with_repository_facts(
                _with_head_note_append(launch))))),
        )))
        for launch in run.launches
    ]})


def test_the_draft_pr_hand_off_changes_only_the_frames_of_the_agents_that_push():
    """Every Build and Review launch changes, and no Start work launch does. At the base, Build's frame offers Start
    Review on Sign off."""
    launches = [launch for run in BASE.runs for launch in run.launches]
    changed = [launch for launch in launches if _with_draft_pr_hand_off(launch) != launch]
    assert changed == [launch for launch in launches if launch.agent in DRAFT_PR_AGENTS]
    assert {launch.agent for launch in changed} == {"build", "review"}
    assert all("On Sign off, Cowork offers Start Review." in launch.developer_instructions
               for launch in changed if launch.agent == "build")


async def _run(
    *, api, body, local_engine, factory_home, tmp_path, add_resources, monkeypatch, mode: PermissionMode,
    folders: bool,
) -> EngineLaunches:
    listed = use_test_home(tmp_path=tmp_path, monkeypatch=monkeypatch)
    async with api as client:
        if folders:
            path = FACTORY_PROJECT_EXTRA_FOLDERS_PATH.format(project_id=body["project_id"])
            saved = await client.put(path, headers=START, json={"folders": list(map(str, listed))})
            assert saved.status_code == 200, saved.text
        launches = await run_extra_folder_agents(
            client=client, body=body, local_engine=local_engine, factory_home=factory_home, tmp_path=tmp_path,
            add_resources=add_resources, monkeypatch=monkeypatch, mode=mode,
        )
    return _with_base_ids(launches, factory_home=factory_home)


def _with_base_ids(launches: EngineLaunches, *, factory_home) -> EngineLaunches:
    """``launches`` with each work item named as the base named it. The base numbered the owner's work items from 1
    in the order it created them, and wrote ``wi_<number>`` and ``work item <number>``, where the head writes the
    work item's UUID and its short ID."""
    created = factory_home.rows(sql="SELECT work_item_id FROM factory_events WHERE kind = 'work_item.created' ORDER BY seq")
    text = launches.model_dump_json()
    for number, (work_item_id,) in enumerate(created, start=1):
        text = text.replace(work_item_id, f"wi_{number}")
        text = text.replace(f"work item {short_work_item_id(work_item_id)} ", f"work item {number} ")
    return EngineLaunches.model_validate_json(text)


def _with_folders(launch: EngineLaunch) -> EngineLaunch:
    """``launch`` with the two folders added where a Project that lists them adds them, and its filesystem table's
    name left to the caller, which compares the tables."""
    folders = list(EXTRA_FOLDERS)
    assert launch.developer_instructions.endswith(MEMORY_PROPOSAL_INSTRUCTION)
    instructions = "\n\n".join((
        launch.developer_instructions.removesuffix(MEMORY_PROPOSAL_INSTRUCTION).removesuffix("\n\n"),
        extra_folders_instruction(folders=folders), MEMORY_PROPOSAL_INSTRUCTION,
    ))
    # The thread gets the config's instructions and, after them, the Factory's line about the cowork MCP server.
    thread = launch.thread_params["developerInstructions"]
    assert thread.startswith(launch.developer_instructions)
    thread = instructions + thread.removeprefix(launch.developer_instructions)
    linux = launch.linux_sandbox_policy
    if linux is not None and linux["type"] == "workspaceWrite":
        linux = {**linux, "writableRoots": [*linux["writableRoots"], *folders]}
    return launch.model_copy(update={
        "additional_dirs": [*launch.additional_dirs, *folders], "extra_folders": folders,
        "developer_instructions": instructions,
        "thread_params": {**launch.thread_params, "developerInstructions": thread},
        "linux_sandbox_policy": linux, "filesystem": None,
    })


def _table_with_folders(table: dict[str, str]) -> dict[str, str]:
    """``table`` with each folder's .claude and .git read-only, and each folder writable where the profile writes."""
    added = {f"{folder}/{name}": "read" for folder in EXTRA_FOLDERS for name in (".claude", ".git")}
    if table.get(":workspace_roots") == "write":
        added |= {folder: "write" for folder in EXTRA_FOLDERS}
    assert not added.keys() & table.keys()
    return dict(sorted({**table, **added}.items()))


@pytest.mark.parametrize("mode", list(PermissionMode), ids=lambda mode: mode.value)
async def test_no_extra_folders_launch_as_the_base(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch, mode,
):
    head = await _run(api=api, body=body, local_engine=local_engine, factory_home=factory_home, tmp_path=tmp_path,
                      add_resources=add_work_item_project_resources, monkeypatch=monkeypatch, mode=mode, folders=False)
    assert [launch.extra_folders for launch in head.launches] == [[]] * len(head.launches)
    # The base's configs have no extra folders field, which the capture records as None.
    base = _base(mode)
    assert [launch.model_copy(update={"extra_folders": None, "filesystem": None}) for launch in head.launches] == [
        launch.model_copy(update={"filesystem": None}) for launch in base.launches
    ]
    assert [launch.filesystem is None for launch in head.launches] == [launch.filesystem is None for launch in base.launches]
    for launch, before in zip(head.launches, base.launches, strict=True):
        if before.filesystem is not None:
            assert _denial_differences(
                _without_deny_trees(head.filesystems[launch.filesystem]), BASE.filesystems[before.filesystem],
            ) == []


@pytest.mark.parametrize("mode", list(PermissionMode), ids=lambda mode: mode.value)
async def test_two_extra_folders_add_only_the_folders(
    api, body, local_engine, factory_home, tmp_path, add_work_item_project_resources, monkeypatch, mode,
):
    head = await _run(api=api, body=body, local_engine=local_engine, factory_home=factory_home, tmp_path=tmp_path,
                      add_resources=add_work_item_project_resources, monkeypatch=monkeypatch, mode=mode, folders=True)
    base = _base(mode)
    assert len(head.launches) == len(base.launches)
    for launch, before in zip(head.launches, base.launches, strict=True):
        assert launch.model_copy(update={"filesystem": None}) == _with_folders(before)
        assert (launch.filesystem is None) is (before.filesystem is None)
        if before.filesystem is not None:
            assert _denial_differences(
                _without_deny_trees(head.filesystems[launch.filesystem]),
                _table_with_folders(BASE.filesystems[before.filesystem]),
            ) == []


def test_the_denial_comparison_finds_a_changed_denial():
    """The comparison passes a table against itself, and finds a child denial taken away and an entry that grants."""
    table = next(table for table in BASE.filesystems.values() if any(_GLOB & set(key) for key in table))
    assert _denial_differences(table, table) == []
    rule = next(key for key, access in table.items() if access == "none" and "[!" in key)
    assert _denial_differences({key: access for key, access in table.items() if key != rule}, table)
    folder = _folder(rule)
    assert _denial_differences({**table, f"{folder}/another": "read"}, table)
