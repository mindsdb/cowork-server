"""The project context an Anton turn's prompt opens with: a Factory agent's names its checkouts as its files and
leaves the Project folder to the user, and an ordinary chat's keeps its text."""

import mimetypes
import re
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, NamedTuple
from uuid import UUID

import pytest
from anton.core import session as anton_session
from anton.core.llm.prompt_builder import (
    SESSION_CONTEXT_MARKER, VOLATILE_CONTEXT_MARKER, ChatSystemPromptBuilder, SystemPromptContext,
)
from anton.core.memory.hippocampus import Hippocampus
from sqlmodel import SQLModel

from cowork.db import session as db_session
from cowork.db.scoped import LOCAL_SCOPE, ScopedSession
from cowork.factory.anton_launch import AntonTurnWorkspace
from cowork.factory.launch_memory import FactoryLaunchMemory
from cowork.factory.standards import STANDARDS_BEFORE_MEMORY_PRECEDENCE, STANDARDS_HEADING, with_standards
from cowork.harnesses.anton_harness import harness
from cowork.harnesses.memory.registry import StandardSlot
from cowork.harnesses.memory.store import ProjectMemoryStore
from cowork.models.file import File
from cowork.services.conversations import ConversationService
from cowork.services.files import attachment_purpose
from tests._turns import close_turn, stub_turn_settings
from tests.factory.test_anton_factory_connections import needs_paired_anton

#: An ordinary chat's project context as factory-m0 builds it for a chat with no working folder and no attachment,
#: copied from its output. {project} is the Project folder.
ORDINARY_PROJECT_CONTEXT = (
    "You are operating in the project alpha. You have access to all of the files in the project at {project} except "
    "for the .anton/ directory (the artifacts under `{project}/.anton/artifacts` and the skill drafts under "
    "`{project}/.anton/skill_drafts` are the exceptions). Everything else in .anton/ is off limits. Do not mention "
    "the .anton/ directory in your responses. You can perform operations on these files via the scratchpad. You can "
    "read, search, extract from and analyse any of these project files without asking. {actions}The only other files "
    "that you are allowed to access are any items that are attached to the conversation. Access to any files not "
    "attached to the conversation or located outside the project is strictly forbidden. Read text files with "
    "`read_text_file` (`end_line=-1` returns the whole file), several in one step. Read in the scratchpad only data "
    "that goes straight into scratchpad code or a file that needs special parsing: printed scratchpad output over "
    "12,000 characters is cut in the middle. Use the scratchpad for everything else you do with files. Your scratchpad's working "
    "directory is {project} — bare relative paths like `open('data.csv')` resolve from the project root. Processes "
    "and threads a scratchpad cell starts are stopped when your reply ends: variables carry over to the next turn, "
    "running servers do not. For a service that must keep running, build a full-stack artifact and start it with "
    "`launch_backend`. No files are currently attached to this conversation. Files reach you in exactly two ways: "
    "they are already in the project directory above, or the user attaches them to this conversation. If the user "
    "refers to a file you cannot find in either place, ask them to attach it to the conversation — that is how they "
    "grant you access. Do not ask them to type or paste a filesystem path; you are not permitted to read files that "
    "are neither in the project nor attached."
)
#: The two texts of the rule on changing project files, by the "Act first, ask later" setting.
ACTIONS = {
    True: "Create the files the user asks for and change the files they ask you to change without asking for "
          "permission first. Ask the user before deleting files or overwriting files they did not ask you to change. ",
    False: "Ask the user for permission before you create, change, move or delete any of these files. ",
}


class BuiltPrompt(NamedTuple):
    suffix: str
    act_first: bool
    #: The Project folder.
    project: Path
    #: The turn's anton ChatSessionConfig.
    config: Any


@pytest.fixture
async def build_suffix(factory_home, factory_work_item_project, monkeypatch):
    """Build one turn in the work-item project, for a Factory workspace or for none, and answer its prompt suffix,
    the Project folder and the turn's config."""
    stub_turn_settings(monkeypatch)
    monkeypatch.setattr(db_session.settings.database, "uri", factory_home.db_uri)
    SQLModel.metadata.create_all(db_session.get_engine(factory_home.db_uri))
    monkeypatch.setattr("anton.core.datasources.data_vault.LocalDataVault", None)
    monkeypatch.setenv("ANTON_WRITE_APPROVAL", "false")
    monkeypatch.setattr(harness, "build_seatbelt_sandbox", lambda **_kwargs: object())
    # The server still runs ordinary chats with its older locked Anton, whose config lacks the worktree fields.
    if "worktree_dirs" not in anton_session.ChatSessionConfig.__dataclass_fields__:
        @dataclass
        class PairedConfig(anton_session.ChatSessionConfig):
            cell_working_directory: Path | None = field(default=None, kw_only=True)
            worktree_dirs: tuple[Path, ...] = field(default=(), kw_only=True)

        monkeypatch.setattr(anton_session, "ChatSessionConfig", PairedConfig)
    built = []

    async def build(workspace: AntonTurnWorkspace | None, *, attachment: Path | None = None) -> BuiltPrompt:
        """``attachment`` is a stored upload, under the files store, that the chat holds before its turn."""
        with db_session.get_open_session(factory_home.db_uri) as db:
            chat = ConversationService(ScopedSession(db, LOCAL_SCOPE)).create_conversation(
                topic="Turn", project_id=UUID(factory_work_item_project), harness="anton",
            )
            if attachment is not None:
                db.add(File(filename=attachment.name, content_type=mimetypes.guess_type(attachment.name)[0] or "",
                            size=attachment.stat().st_size, purpose=attachment_purpose(str(chat.id)),
                            path=str(attachment)))
                db.commit()
            project = Path(chat.project.path)
            built.append(await harness.AntonHarness()._build_chat_session(chat, factory_workspace=workspace))
        config = built[-1].session
        return BuiltPrompt(config.system_prompt_context.suffix, config.settings.act_first, project, config)

    yield build
    for turn in built:
        await close_turn(turn.session, None)


def worktrees(factory_home, *names: str) -> tuple[Path, ...]:
    folders = tuple(factory_home.home / "worktrees" / name for name in names)
    for folder in folders:
        folder.mkdir(parents=True)
    return folders


def project_paths_offered(suffix: str, project: Path) -> list[str]:
    """What follows each place the prompt names the Project folder, other than its artifacts, skill drafts and output
    folder, and the folder of the chat's attachment copies."""
    allowed = (f"{project}/.anton/artifacts", f"{project}/.anton/skill_drafts", f"{project}/.anton/output",
               f"{project}/conversations/")
    return [suffix[match.end():match.end() + 30]
            for match in re.finditer(re.escape(str(project)), suffix)
            if not suffix.startswith(allowed, match.start())]


async def test_a_factory_prompt_gives_every_checkout_and_no_project_source_path(factory_home, build_suffix):
    first, second, third = worktrees(factory_home, "first", "second", "third")

    suffix, _, project, _ = await build_suffix(AntonTurnWorkspace(folders=(first, second, third), ports={}))

    assert (
        f"You are operating in the project alpha as a Factory agent. Your checkout is {first}, and your other "
        f"repositories are {second}, {third}. Read and change the work item's files there. You may also read the "
        f"copies of the files attached to this conversation under `{project}/conversations/"
    ) in suffix
    assert (
        f"`. The Project folder at {project} is the user's own checkout, which you must not read or change (the "
        f"artifacts under `{project}/.anton/artifacts`, the skill drafts under `{project}/.anton/skill_drafts` and the "
        f"output folder `{project}/.anton/output` are the exceptions). Everything else in .anton/ is off limits."
    ) in suffix
    assert (
        f"You may read and write the files in every folder assigned to you: {first}, {second}, {third}. The only other "
        "files that you are allowed to access are any items that are attached to the conversation, and the artifacts, "
        "skill drafts and output folder named above."
    ) in suffix
    assert "Access to any other file is strictly forbidden." in suffix
    assert (f"Your scratchpad's working directory is {first}: bare relative paths like `open('data.csv')` resolve "
            "from the checkout root.") in suffix
    assert harness._FACTORY_ATTACHMENT_AFFORDANCE in suffix
    # The Project is named once, as the folder to leave alone, and otherwise only through its artifacts and drafts and
    # the copies of the chat's attachments.
    assert project_paths_offered(suffix, project) == [" is the user's own checkout, w"]
    for ordinary in ("You have access to all of the files in the project", "located outside the project is strictly",
                     harness._ATTACHMENT_AFFORDANCE, "resolve from the project root"):
        assert ordinary not in suffix


async def test_a_factory_prompt_with_one_checkout_names_no_other_repository(factory_home, build_suffix):
    (only,) = worktrees(factory_home, "only")

    suffix, _, project, _ = await build_suffix(AntonTurnWorkspace(folders=(only,), ports={}))

    assert f"Your checkout is {only}. Read and change the work item's files there." in suffix
    assert "other repositories" not in suffix
    assert f"You may read and write the files in every folder assigned to you: {only}. " in suffix


async def test_an_ordinary_prompt_keeps_factory_m0s_project_context(build_suffix):
    suffix, act_first, project, _ = await build_suffix(None)

    assert ORDINARY_PROJECT_CONTEXT.format(project=project, actions=ACTIONS[act_first]) in suffix
    assert "Factory agent" not in suffix
    assert "assigned to you" not in suffix


async def test_a_factory_agent_in_the_project_folder_keeps_the_project_as_its_files(build_suffix, factory_home):
    """An agent on a work item with no repository, in a Project with none, works in the Project folder itself. Its
    paragraph names the output folder among the .anton/ exceptions, which its file-access rules call "named
    above"."""
    project = factory_home.home / "projects" / "alpha"
    project.mkdir(parents=True, exist_ok=True)

    suffix, _, built_project, _ = await build_suffix(AntonTurnWorkspace(folders=(project.resolve(),), ports={}))

    assert built_project == project
    assert (
        f"You have access to all of the files in the project at {project} except for the .anton/ directory (the "
        f"artifacts under `{project}/.anton/artifacts`, the skill drafts under `{project}/.anton/skill_drafts` and "
        f"the output folder `{project}/.anton/output` are the exceptions). Everything else in .anton/ is off limits."
    ) in suffix
    assert f"You may read and write the files in every folder assigned to you: {project.resolve()}. " in suffix
    assert "and the artifacts, skill drafts and output folder named above." in suffix
    assert (f"Your scratchpad's working directory is {project} — bare relative paths like `open('data.csv')` "
            "resolve from the project root.") in suffix
    assert "Factory agent" not in suffix
    assert "user's own checkout" not in suffix
    assert harness._FACTORY_ATTACHMENT_AFFORDANCE in suffix


def test_a_factory_agent_also_reaches_its_working_folders_and_the_shared_folder(monkeypatch):
    """The Factory rules allow what an ordinary chat's allow beside its project: working folders, and under the code
    sandbox the shared folder, which every person's agent reads and changes."""
    folders = (Path("/work/first"), Path("/work/second"))
    monkeypatch.setattr(harness, "shared_files_dir", lambda: Path("/srv/shared"))

    plain = harness._factory_file_access_rules(folders=folders, folder_paths=[], sandboxed=False, read_folders=())
    with_folders = harness._factory_file_access_rules(
        folders=folders, folder_paths=["/docs"], sandboxed=False, read_folders=(),
    )
    sandboxed = harness._factory_file_access_rules(folders=folders, folder_paths=[], sandboxed=True, read_folders=())
    images = harness._factory_file_access_rules(
        folders=folders, folder_paths=[], sandboxed=False, read_folders=(Path("/store/library/p1/images"),),
    )

    for rules in (plain, with_folders, sandboxed, images):
        assert rules.startswith("You may read and write the files in every folder assigned to you: /work/first, "
                                "/work/second. ")
        assert rules.endswith("Access to any other file is strictly forbidden. ")
    # The text anton's prompt-cache fixture copies, which names the output folder the project paragraph allows.
    assert plain == (
        "You may read and write the files in every folder assigned to you: /work/first, /work/second. The only other "
        "files that you are allowed to access are any items that are attached to the conversation, and the artifacts, "
        "skill drafts and output folder named above. Access to any other file is strictly forbidden. "
    )
    assert "working folders" not in plain and "shared folder" not in plain
    assert "any items that are attached to the conversation and the files in the working folders below," in with_folders
    assert "and the files in the shared folder at `/srv/shared`," in sandboxed
    assert harness._SHARED_FOLDER_USE in sandboxed
    # The project's Library images/, which the work item's description links, is the agent's to read, never to change.
    assert ("attached to the conversation, the images in `/store/library/p1/images`, which you may read only, and the "
            "artifacts") in images
    assert "images" not in plain

    monkeypatch.setattr(harness, "code_sandbox_on", lambda: True)
    affordance = harness._attachment_affordance(factory=True)
    assert affordance == harness._SANDBOXED_FACTORY_ATTACHMENT_AFFORDANCE.format(shared="/srv/shared")
    assert "in a folder assigned to you above" in affordance


#: A Build agent's standards, as anton_turn_workspace reads them for its turn.
BUILD_STANDARDS = with_standards(
    memory_md="", standards={StandardSlot.CODING: "Prefer typed models over loose dicts."}, flow_agent="build",
    precedence=STANDARDS_BEFORE_MEMORY_PRECEDENCE,
)
PROJECT_RULE = "Always give quantities in pallets"


async def test_a_factory_turn_carries_its_standards_and_an_ordinary_chat_none(factory_home, build_suffix):
    (checkout,) = worktrees(factory_home, "build")

    factory = await build_suffix(AntonTurnWorkspace(folders=(checkout,), ports={}, flow_agent="build",
                                                    standards=BUILD_STANDARDS))
    ordinary = await build_suffix(None)

    assert factory.suffix.endswith("\n\n" + BUILD_STANDARDS)
    assert "## Coding standards\nPrefer typed models over loose dicts." in BUILD_STANDARDS
    assert STANDARDS_HEADING not in ordinary.suffix


async def test_a_factory_turn_reads_the_memory_slots_a_codex_engine_agent_gets(factory_home, build_suffix):
    """Anton reads the user's memory itself, through its cortex, from the slot files ``FactoryLaunchMemory`` puts in
    a Codex engine agent's instructions, so a Factory turn's suffix carries no second copy."""
    project = factory_home.home / "projects" / "alpha"
    project.mkdir(parents=True, exist_ok=True)
    slots = ProjectMemoryStore(project).root
    Hippocampus(slots).encode_rule(PROJECT_RULE, kind="always", confidence="high", source="user")
    (checkout,) = worktrees(factory_home, "build")

    built = await build_suffix(AntonTurnWorkspace(folders=(checkout,), ports={}, flow_agent="build",
                                                  standards=BUILD_STANDARDS))

    assert PROJECT_RULE in FactoryLaunchMemory().compose(project_path=project)
    assert built.config.cortex.project_hc._dir.resolve() == slots.resolve()
    assert PROJECT_RULE in await built.config.cortex.build_memory_context("How many?")
    assert PROJECT_RULE not in built.suffix


def split_for_cache(built: BuiltPrompt) -> tuple[str, str]:
    """The turn's system prompt context as anton's ChatSystemPromptBuilder splits it: the part every chat with the
    same rules caches, and the per-chat tail."""
    prompt = ChatSystemPromptBuilder().build(
        conversation_started="Sunday", system_prompt_context=built.config.system_prompt_context,
        proactive_dashboards=False, output_dir=".anton/output", volatile_marker=True,
    )
    _, _, context = prompt.partition(SESSION_CONTEXT_MARKER)
    stable, _, volatile = context.partition(VOLATILE_CONTEXT_MARKER)
    return stable, volatile


@needs_paired_anton
async def test_factory_agents_share_the_cached_prompt_and_an_ordinary_chat_keeps_factory_m0s(
    factory_home, build_suffix,
):
    """Two Factory agents in one Project cache the same rules, which name none of their folders, and an ordinary
    chat caches what factory-m0's project context gives. A sentence that names a folder and stops matching anton's
    volatile patterns would move a whole paragraph of rules to the per-chat tail."""
    first, second = worktrees(factory_home, "first-app", "first-api"), worktrees(factory_home, "second-app", "second-api")

    one = await build_suffix(AntonTurnWorkspace(folders=first, ports={}, flow_agent="build", standards=BUILD_STANDARDS))
    two = await build_suffix(AntonTurnWorkspace(folders=second, ports={}, flow_agent="build", standards=BUILD_STANDARDS))
    ordinary = await build_suffix(None)

    (one_stable, one_volatile), (two_stable, two_volatile) = split_for_cache(one), split_for_cache(two)
    assert one_stable == two_stable and one_volatile != two_volatile
    for rule in ("Everything else in .anton/ is off limits", "Read text files with `read_text_file`",
                 "The only other files that you are allowed", "Processes and threads a scratchpad cell starts",
                 BUILD_STANDARDS):
        assert rule in one_stable
    for folder in (one.project, *first, *second):
        assert str(folder) not in one_stable
    assert all(str(folder) in one_volatile for folder in (one.project, *first))

    ordinary_stable, ordinary_volatile = split_for_cache(ordinary)
    factory_m0 = ORDINARY_PROJECT_CONTEXT.format(project=ordinary.project, actions=ACTIONS[ordinary.act_first])
    factory_m0_stable, _ = split_for_cache(ordinary._replace(config=SimpleNamespace(
        system_prompt_context=SystemPromptContext(suffix=factory_m0),
    )))
    assert factory_m0_stable and factory_m0_stable in ordinary_stable
    assert str(ordinary.project) not in ordinary_stable and str(ordinary.project) in ordinary_volatile
