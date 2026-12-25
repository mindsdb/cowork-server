"""The in-process agent prompt names only tools the locked anton defines in
tool_defs or cowork adds, as far as this guard reads it: a snake_case tool
name of two or more words in backticks, alone or called, in the
project_context (with its project_paragraph and working_directory),
output_context and skill_output_context sections _build_chat_session
assembles. A one-word name, a name outside backticks,
and the other prompt pieces (the turn style, the project-file rule, the
attachment hint and the integration guidance) are not read.

An anton release can remove a tool (mindsdb/anton#545 removed
open_artifact). A prompt that still tells the agent to call it sends every
in-process turn after a tool that does not exist.

The same prompt puts .anton/ off limits but for the folders its exceptions
sentence names. A second check reads that sentence for the skill drafts
folder, where the skill section has the agent write SKILL.md.
"""
from __future__ import annotations

import ast
import inspect
import re
import textwrap
from pathlib import Path

from anton.core.tools import tool_defs
from anton.core.tools.tool_defs import ToolDef

from cowork.harnesses.anton_harness import harness, tools

# The prompt sections _build_chat_session assembles into the system prompt.
# project_context opens with project_paragraph, which takes anton_folder_exceptions, and takes working_directory.
PROMPT_SECTIONS = frozenset({
    "project_context", "project_paragraph", "anton_folder_exceptions", "working_directory", "output_context",
    "skill_output_context",
})
# Names the prompt puts in backticks that are fields of a tool's result,
# not tools.
RESULT_FIELDS = frozenset({"skill_file"})
# A tool as the prompt names one: a snake_case name, alone or called.
_TOOL_NAME = re.compile(r"`([a-z][a-z0-9]*(?:_[a-z0-9]+)+)(?:\([^`]*\))?`")


def _sections(names: frozenset[str]) -> list[ast.expr]:
    """The values _build_chat_session assigns to these prompt sections."""
    function = ast.parse(textwrap.dedent(inspect.getsource(harness.AntonHarness._build_turn_session))).body[0]
    return [
        node.value for node in ast.walk(function)
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id in names for target in node.targets)
    ]


def _prompt_text() -> str:
    """The literal text of the prompt sections, in source order, without the
    values formatted into them."""
    pieces = sorted(
        (
            constant for section in _sections(PROMPT_SECTIONS) for constant in ast.walk(section)
            if isinstance(constant, ast.Constant) and isinstance(constant.value, str)
        ),
        key=lambda constant: (constant.lineno, constant.col_offset),
    )
    return "".join(constant.value for constant in pieces)


def _template(node: ast.expr) -> str:
    """A prompt section's text, with each value formatted into it or added
    to it written as its source in braces, such as `{str(base)}`."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _template(node.left) + _template(node.right)
    if isinstance(node, ast.JoinedStr):
        return "".join(_template(value) for value in node.values)
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.FormattedValue):
        return "{" + ast.unparse(node.value) + "}"
    return "{" + ast.unparse(node) + "}"


def _registered_tools() -> set[str]:
    """The tools the locked anton defines and the ones cowork adds."""
    antons = {value.name for value in vars(tool_defs).values() if isinstance(value, ToolDef)}
    cowork = {
        build().name for build in (
            tools.build_cowork_publish_tool, tools.build_cowork_lookup_connector_tool,
            tools.build_cowork_request_credentials_tool, tools.build_cowork_label_connection_tool,
            tools.build_cowork_create_skill_draft_tool,
        )
    }
    return antons | cowork


def test_the_prompt_names_only_registered_tools():
    named = set(_TOOL_NAME.findall(_prompt_text())) - RESULT_FIELDS

    assert named, "the prompt names no tool; the section names may have changed"
    assert named <= _registered_tools(), f"unregistered: {sorted(named - _registered_tools())}"


def test_the_prompt_points_at_read_text_file_to_read_an_artifact():
    text = _prompt_text()

    assert "`read_text_file`" in text
    assert "open_artifact" not in text


def test_the_prompt_lets_the_agent_write_its_skill_drafts_in_anton():
    """project_context puts .anton/ off limits but for the folders its
    exceptions sentence names, and skill_output_context has the agent write
    SKILL.md into the folder create_skill_draft returns, under
    .anton/skill_drafts. A prompt whose exceptions name only the artifacts
    folder, or that names the drafts folder only to forbid it, gives a
    skill-drafting turn two orders that conflict. An ordinary chat's project
    paragraph and a Factory agent's (_factory_exceptions, in either of its
    paragraphs) each name both folders."""
    paragraph = "".join(_template(section) for section in _sections(frozenset({"project_paragraph"})))
    assert "except for the .anton/ directory {anton_folder_exceptions}. " in paragraph
    template = "".join(_template(section) for section in _sections(frozenset({"anton_folder_exceptions"})))
    exceptions = re.findall(r"\((.*?) are the exceptions\)", template)

    assert len(exceptions) == 1, "no clause names the .anton/ exceptions; the wording may have changed"
    assert "artifacts_dir" in exceptions[0]
    assert "skill_drafts_dir" in exceptions[0]

    project = Path("/projects/alpha")
    factory = harness._factory_project_paragraph(
        label="Alpha", folders=(Path("/worktrees/first"),), base=project,
        exceptions=harness._factory_exceptions(
            artifacts_dir=project / ".anton" / "artifacts", skill_drafts_dir=project / ".anton" / "skill_drafts",
            output_dir=project / ".anton" / "output",
        ),
        attachments=project / "conversations" / "c1",
    )
    (factory_exceptions,) = re.findall(r"must not read or change \((.*?) are the exceptions\)", factory)
    assert str(project / ".anton" / "artifacts") in factory_exceptions
    assert str(project / ".anton" / "skill_drafts") in factory_exceptions
    # Anton writes its output there (the reading-files skill's text, the fallback "save to" line), so the paragraph
    # that forbids the Project folder names it too.
    assert str(project / ".anton" / "output") in factory_exceptions
    # The attachment list hands the agent the copies the turn makes in the Project, so the paragraph that forbids
    # the Project folder lets the agent read them.
    assert f"You may also read the copies of the files attached to this conversation under `{project}/conversations/c1`." in factory
