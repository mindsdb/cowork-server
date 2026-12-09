"""An edit of a page's file that the sidecar keeps as an ``external`` version
answers a send on the page only when the recipient's reading turn holds its
own Edit, Write or MultiEdit step on that file. Claude Code's PostToolUse for
the step can land before or after the sidecar keeps the edit, so each order
answers. Which agents of the project work at the time decides nothing."""

import pytest

from cowork.factory import library
from tests.factory.test_tray_joins import (  # noqa: F401
    _edit_step,
    _page_file,
    _prompt,
    _send,
    _typed_send,
    writer,
)
from tests.factory.tray_setup import hook, launch, set_state, spawn, write

OTHER = "7a2b3c4d-5e6f-4a7b-8c9d-0e1f2a3b4c5d"
EDITED = "# Clock test\n\nMondays run late.\n"


def _edit_the_file(*, factory_home, page_id: str) -> None:
    _page_file(factory_home=factory_home, page_id=page_id).write_text(EDITED)
    assert library.check_page_file(db_uri=factory_home.db_uri, page_id=page_id) == "kept"


def _another_agent_works(*, factory_home) -> None:
    seq = launch(db_uri=factory_home.db_uri, session_id=OTHER)
    spawn(db_uri=factory_home.db_uri, session_id=OTHER, expected_seq=seq)
    set_state(db_uri=factory_home.db_uri, state="working", session_id=OTHER)


@pytest.mark.parametrize("step", ["none", "another_file", "failed_edit", "read_only"])
def test_an_edit_of_the_page_file_without_the_writers_edit_step_on_it_leaves_the_send_read(
    *, factory_home, library_api, writer, step,
):
    """The person, an editor or another program wrote the page's file while
    the writer, the project's one working agent, read its notes. The edit is
    kept as a version, but it is not the writer's answer, so the Stop answers
    the send with its reply and no version."""
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    set_state(db_uri=factory_home.db_uri, state="working")
    path = _page_file(factory_home=factory_home, page_id=page_id)
    if step == "another_file":
        _edit_step(capability=capability, path=path.with_name("notes.md"))
    elif step == "failed_edit":
        _edit_step(capability=capability, path=path, succeeded=False)
    elif step == "read_only":
        _edit_step(capability=capability, path=path, tool_name="Read")
    _edit_the_file(factory_home=factory_home, page_id=page_id)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == ("read", None)

    hook(capability=capability, kind="Stop", last_assistant_message="Mondays run the poll late.", prompt_id="p-1")
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version, stored.reply) == ("answered", None, "Mondays run the poll late.")


@pytest.mark.parametrize("order", ["step_then_edit", "edit_then_step"])
def test_the_writers_edit_step_answers_the_send_with_its_version_while_another_agent_works(
    *, factory_home, library_api, writer, order,
):
    """A second agent of the project works too, so no one agent is the
    project's working one. The writer's own Edit step on the page's file in
    its reading turn still answers the send with the version the sidecar
    kept, whether its PostToolUse lands before the sidecar keeps the edit or
    after it."""
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    set_state(db_uri=factory_home.db_uri, state="working")
    _another_agent_works(factory_home=factory_home)
    path = _page_file(factory_home=factory_home, page_id=page_id)
    if order == "step_then_edit":
        _edit_step(capability=capability, path=path)
        _edit_the_file(factory_home=factory_home, page_id=page_id)
    else:
        _edit_the_file(factory_home=factory_home, page_id=page_id)
        assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
        _edit_step(capability=capability, path=path)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == ("answered", 2)

    hook(capability=capability, kind="Stop", last_assistant_message="Rewrote the paragraph.", prompt_id="p-1")
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version, stored.reply) == ("answered", 2, "Rewrote the paragraph.")


def test_an_edit_step_that_names_the_page_file_through_a_link_answers_the_send(
    *, factory_home, library_api, writer, tmp_path,
):
    """The writer's Edit names the page's file through a linked folder, which
    resolves to the same file. Another agent works too, so only the step
    ties the edit to the writer."""
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    _another_agent_works(factory_home=factory_home)
    path = _page_file(factory_home=factory_home, page_id=page_id)
    linked = tmp_path / "linked-library"
    linked.symlink_to(path.parent, target_is_directory=True)
    _edit_step(capability=capability, path=linked / path.name)
    _edit_the_file(factory_home=factory_home, page_id=page_id)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == ("answered", 2)


def test_an_edit_step_kept_before_a_later_save_never_takes_the_answer_back_to_an_older_version(
    *, factory_home, library_api, writer,
):
    """The sidecar kept the writer's edit, the writer then saved the page
    with the Library tool, and only then did the Edit's PostToolUse land. The
    send keeps the newer save's version."""
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    _edit_the_file(factory_home=factory_home, page_id=page_id)
    saved = write(db_uri=factory_home.db_uri, markdown=f"{EDITED}\nAnd the poll runs late.\n", base_version=2)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).answered_version == saved.version
    _edit_step(capability=capability, path=_page_file(factory_home=factory_home, page_id=page_id))
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == ("answered", saved.version)
