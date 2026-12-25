"""An edit of a page's file that the sidecar keeps as an ``external`` version
answers a send on the page only when the recipient's reading turn holds its
own Edit, Write or MultiEdit step on that file that made it. Claude Code's
PostToolUse for the step can land before or after the sidecar keeps the
edit, so each order answers. Which agents of the project work at the time
decides nothing."""

import json
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from cowork.common.settings.app_settings import get_app_settings
from cowork.common.structured_logging import make_formatter
from cowork.factory import library
from cowork.factory.library_contracts import path_key
from cowork.factory.models import LibraryPageRow
from cowork.factory.tray_joins import _names_file
from cowork.factory.write_path import write_transaction
from tests.factory.test_tray_joins import (  # noqa: F401
    _edit_step,
    _page_file,
    _prompt,
    _ran,
    _send,
    _typed_send,
    _working_send,
    writer,
)
from tests.factory.tray_setup import OWNER, hook, launch, set_state, spawn, write

OTHER = "7a2b3c4d-5e6f-4a7b-8c9d-0e1f2a3b4c5d"
EDITED = "# Clock test\n\nMondays run late.\n"
#: The person's own edit of the page's file, which no step of the writer's made.
ASIDE = "# Clock test\n\nThe clock drifts. (my own aside)\n"


def _edit_the_file(*, factory_home, page_id: str, text: str = EDITED) -> None:
    _page_file(factory_home=factory_home, page_id=page_id).write_text(text)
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


@pytest.fixture
def linked_library(*, factory_home, tmp_path, monkeypatch) -> Path:
    """The Library's folder sits in a linked folder, as in a home folder
    reached through a link or under macOS's ``/var``, and publishes its files
    there; the Library's folder where the link resolves. The Library opens
    its own folder following no link, so only a parent can be one."""
    resolved = tmp_path / "resolved-home"
    resolved.mkdir()
    linked = tmp_path / "linked-home"
    linked.symlink_to(resolved, target_is_directory=True)
    monkeypatch.setenv("COWORK_LIBRARY_DIR", str(linked / "library"))
    get_app_settings.cache_clear()
    return resolved / "library"


def test_an_edit_step_that_names_where_the_page_file_resolves_answers_the_send(
    *, factory_home, linked_library, library_api, writer,
):
    """The Library publishes the page's file in a linked folder, and the
    writer's Edit names the file where that link resolves. Another agent
    works too, so only the step ties the edit to the writer."""
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    _another_agent_works(factory_home=factory_home)
    page = library.get_page(db_uri=factory_home.db_uri, owner_user_id=OWNER, page_id=page_id)
    path = linked_library / page.project_id / page.path
    _edit_step(capability=capability, path=path)
    path.write_text(EDITED)
    assert library.check_page_file(db_uri=factory_home.db_uri, page_id=page_id) == "kept"
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == ("answered", 2)


def test_a_step_names_the_page_file_only_as_text(tmp_path):
    """A path an agent wrote is compared as text and never looked up: a path
    through some other link to the file, or a relative one, names nothing,
    while the published path and where it resolves both name the file."""
    folder = tmp_path / "library"
    folder.mkdir()
    file = folder / "clock.md"
    file.write_text(EDITED)
    other = tmp_path / "elsewhere"
    other.symlink_to(folder, target_is_directory=True)
    linked = tmp_path / "linked"
    linked.symlink_to(folder, target_is_directory=True)

    assert _names_file(path=str(linked / "clock.md"), file=linked / "clock.md")
    assert _names_file(path=str(file), file=linked / "clock.md")
    assert _names_file(path=f"{folder}/./clock.md", file=file)
    assert not _names_file(path=str(other / "clock.md"), file=file)
    assert not _names_file(path="library/clock.md", file=file)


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


def test_an_edit_step_on_the_page_file_before_the_reading_turn_answers_nothing(
    *, factory_home, library_api, writer,
):
    """The writer edited the page's file in an earlier turn, and the person
    edits it while the writer, the project's one working agent, reads its
    notes. Only a step in the reading turn ties the edit to the writer."""
    page_id, capability = writer
    path = _page_file(factory_home=factory_home, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt="Tidy the intro.", prompt_id="p-0")
    _edit_step(capability=capability, path=path, prompt_id="p-0")
    hook(capability=capability, kind="Stop", last_assistant_message="Tidied the intro.", prompt_id="p-0")
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    set_state(db_uri=factory_home.db_uri, state="working")
    _edit_the_file(factory_home=factory_home, page_id=page_id)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == ("read", None)


def test_a_subagents_edit_step_in_the_reading_turn_answers_the_send(*, factory_home, library_api, writer):
    """The writer handed its notes to a subagent, whose Edit of the page's
    file runs in the writer's reading turn, so it is the writer's answer."""
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    _another_agent_works(factory_home=factory_home)
    path = _page_file(factory_home=factory_home, page_id=page_id)
    hook(capability=capability, kind="PostToolUse", tool_name="Edit", tool_use_id="toolu-agent-edit", prompt_id="p-1",
         agent_id="a1b2c3d4e5f60718", agent_type="general-purpose", tool_response={"filePath": str(path)},
         tool_input={"file_path": str(path), "old_string": "The clock drifts.", "new_string": "Mondays run late."})
    _edit_the_file(factory_home=factory_home, page_id=page_id)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == ("answered", 2)


def test_a_persons_edit_after_the_writers_own_edit_leaves_the_writers_version_as_the_answer(
    *, factory_home, library_api, writer,
):
    """The writer answered with its Edit tool, and the sidecar kept that
    edit as version 2. The person then edits the page's file while the
    reading turn still runs. The writer's step came before the sidecar kept
    version 2, so it made version 2 and not the person's version 3."""
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    set_state(db_uri=factory_home.db_uri, state="working")
    _edit_step(capability=capability, path=_page_file(factory_home=factory_home, page_id=page_id))
    _edit_the_file(factory_home=factory_home, page_id=page_id)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).answered_version == 2
    _edit_the_file(factory_home=factory_home, page_id=page_id, text=ASIDE)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == ("answered", 2)

    hook(capability=capability, kind="Stop", last_assistant_message="Rewrote the paragraph.", prompt_id="p-1")
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version, stored.reply) == ("answered", 2, "Rewrote the paragraph.")


def test_a_persons_edit_kept_before_the_writers_step_is_not_the_writers_answer(*, factory_home, library_api, writer):
    """The person edits the page's file while the writer reads its notes,
    and the sidecar keeps that edit as version 2. The writer's Edit then
    writes the file, and its PostToolUse lands before the sidecar keeps that
    write. The file no longer holds version 2, so the step didn't make it.
    The sidecar then keeps the writer's write as version 3, which answers
    the send."""
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    set_state(db_uri=factory_home.db_uri, state="working")
    _edit_the_file(factory_home=factory_home, page_id=page_id, text=ASIDE)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "read"
    path = _page_file(factory_home=factory_home, page_id=page_id)
    path.write_text(ASIDE.replace("The clock drifts.", "Mondays run late."))
    _edit_step(capability=capability, path=path)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == ("read", None)

    assert library.check_page_file(db_uri=factory_home.db_uri, page_id=page_id) == "kept"
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == ("answered", 3)


@pytest.mark.parametrize("persons_edit", [False, True], ids=["writer-only", "then-the-person"])
def test_an_edit_tool_answer_after_a_tool_step_folded_the_queued_prompt_answers_the_send_at_the_turns_end(
    *, factory_home, library_api, writer, persons_edit,
):
    """A tool step folded the queued prompt into the running turn, so the
    send stays at the next step until the turn's end reads it. The writer
    answered with its Edit tool in that turn, which saves no version of its
    own, and the sidecar kept the edit as version 2 before the read. The
    turn's end reads the send and answers it with that version, as it
    answers a save, and with its reply. A person's edit after it, kept as
    version 3, is not the writer's answer."""
    page_id, capability = writer
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=datetime.now(UTC))
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    _ran(capability=capability, prompt_id="p-1", call="test")
    _edit_step(capability=capability, path=_page_file(factory_home=factory_home, page_id=page_id))
    _edit_the_file(factory_home=factory_home, page_id=page_id)
    if persons_edit:
        _edit_the_file(factory_home=factory_home, page_id=page_id, text=ASIDE)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    ended = datetime.now(UTC) + timedelta(seconds=5)
    hook(capability=capability, kind="Stop", last_assistant_message="Rewrote it.", prompt_id="p-1", received_at=ended)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.answered_version, stored.reply) == (
        "answered", ended, 2, "Rewrote it.",
    )


def test_the_drained_turns_edit_tool_answer_answers_a_send_whose_prompt_hook_lands_after_it(
    *, factory_home, library_api, writer,
):
    """The queued prompt's hook stalled past the drain and past the drained
    turn's Edit of the page's file, which the sidecar kept as version 2, so
    no join saw the send read while they came. The prompt's own join reads
    it at the drain and answers it with that version."""
    page_id, capability = writer
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=datetime.now(UTC))
    prompted = datetime.now(UTC)
    drained = prompted + timedelta(milliseconds=1)
    hook(capability=capability, kind="Stop", last_assistant_message="Summarized.", prompt_id="p-1",
         received_at=drained)
    _edit_step(capability=capability, path=_page_file(factory_home=factory_home, page_id=page_id), prompt_id="p-2")
    _edit_the_file(factory_home=factory_home, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1",
         received_at=prompted)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.answered_version) == ("answered", drained, 2)


def test_a_persons_edit_after_a_step_whose_join_answered_the_kept_edit_is_not_the_writers_answer(
    *, factory_home, library_api, writer,
):
    """The sidecar kept the writer's edit as version 2 before the step's
    PostToolUse landed, and the step's join answered the send with it. The
    person then edits the page's file while the reading turn still runs.
    The step came after version 2's keep, but the send's answer already used
    it, so it made no later version, and version 3 is not the writer's."""
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    set_state(db_uri=factory_home.db_uri, state="working")
    _edit_the_file(factory_home=factory_home, page_id=page_id)
    _edit_step(capability=capability, path=_page_file(factory_home=factory_home, page_id=page_id))
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).answered_version == 2
    _edit_the_file(factory_home=factory_home, page_id=page_id, text=ASIDE)
    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.answered_version) == ("answered", 2)


SECOND = "# Clock test\n\nMondays run late, and so does the poll.\n"


def _writers_edit(*, factory_home, capability, page_id: str, text: str, order: str, call: str) -> None:
    """The writer's Edit ``call`` writes ``text`` to the page's file, and its
    PostToolUse lands before or after the sidecar keeps the write."""
    path = _page_file(factory_home=factory_home, page_id=page_id)
    path.write_text(text)
    if order == "step_then_keep":
        _edit_step(capability=capability, path=path, tool_use_id=call)
    assert library.check_page_file(db_uri=factory_home.db_uri, page_id=page_id) == "kept"
    if order == "keep_then_step":
        _edit_step(capability=capability, path=path, tool_use_id=call)


@pytest.mark.parametrize("second", ["step_then_keep", "keep_then_step"])
@pytest.mark.parametrize("first", ["step_then_keep", "keep_then_step"])
def test_two_edits_of_the_writers_in_a_row_each_answer_the_send_in_turn(
    *, factory_home, library_api, writer, first, second,
):
    """The writer edits the page's file twice in its reading turn. Each
    step's PostToolUse lands before or after the sidecar keeps its write,
    and each edit answers the send with its own version in turn."""
    page_id, capability = writer
    answer = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    set_state(db_uri=factory_home.db_uri, state="working")
    _writers_edit(
        factory_home=factory_home, capability=capability, page_id=page_id, text=EDITED, order=first, call="toolu-1",
    )
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).answered_version == 2
    _writers_edit(
        factory_home=factory_home, capability=capability, page_id=page_id, text=SECOND, order=second, call="toolu-2",
    )
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).answered_version == 3


def _orphan(*, factory_home, page_id: str) -> None:
    """Give the page a stored path no Library folder holds: a listed page's
    path in its project's own folder, once a delete of the project took the
    folder's row."""
    path = "reports/Q4 review/Clock test.md"
    with write_transaction(db_uri=factory_home.db_uri) as session:
        page = session.get(LibraryPageRow, page_id)
        page.path, page.path_key, page.file_origin = path, path_key(path=path), "folder"
        session.add(page)


def _unplaced_warnings(*, caplog) -> list[tuple[str | None, int | None]]:
    """Each warning a tray join logged for the pages whose file it left out,
    through the Library's one warning (``library.warn_unplaced``), as its JSON
    log line keeps it: its join and the count. The line keeps only the fields
    EVENT_FIELDS names, so a field left out of them reads None."""
    lines = [
        json.loads(make_formatter().format(record)) for record in caplog.records
        if record.name == library.__name__ and record.levelno == logging.WARNING
        and getattr(record, "event", None) == "factory_tray_join_unplaced"
    ]
    return [(line.get("join"), line.get("count")) for line in lines]


def test_an_edit_step_answers_its_pages_send_past_a_send_on_a_page_no_library_folder_holds(
    *, factory_home, library_api, writer, caplog,
):
    """One prompt reads two sends: one on the writer's page, and one on a
    page whose stored path no Library folder holds. The writer's Edit step on
    its page's file answers that page's send with the kept edit. The other
    page costs only its own file: its send stays read, and the step's join
    logs one warning and goes on."""
    page_id, capability = writer
    other_id = write(db_uri=factory_home.db_uri, title="Clock test, part two").page_id
    first = _typed_send(factory_home=factory_home, library_api=library_api, page_id=page_id)
    second = _typed_send(factory_home=factory_home, library_api=library_api, page_id=other_id)
    prompt = f"{_prompt(answer=first)}\n{_prompt(answer=second)}"
    hook(capability=capability, kind="UserPromptSubmit", prompt=prompt, prompt_id="p-1")
    set_state(db_uri=factory_home.db_uri, state="working")
    reads = [_send(factory_home=factory_home, send_id=answer["send_id"]) for answer in (first, second)]
    assert [(stored.state, stored.reading_turn_index) for stored in reads] == [("read", 2), ("read", 2)]
    _orphan(factory_home=factory_home, page_id=other_id)
    path = _page_file(factory_home=factory_home, page_id=page_id)
    _edit_the_file(factory_home=factory_home, page_id=page_id)

    with caplog.at_level(logging.WARNING, logger=library.__name__):
        _edit_step(capability=capability, path=path)

    answered = [_send(factory_home=factory_home, send_id=answer["send_id"]) for answer in (first, second)]
    assert [(stored.state, stored.answered_version) for stored in answered] == [("answered", 2), ("read", None)]
    assert _unplaced_warnings(caplog=caplog) == [("edit_step", 1)]


def test_a_turns_end_reads_a_send_on_a_page_no_library_folder_holds_and_answers_it_with_its_reply(
    *, factory_home, library_api, writer, caplog,
):
    """A tool step folded the queued prompt into the running turn, and the
    sidecar kept the writer's edit of the page's file, as in the test above
    that answers with that edit. Then the page's stored path fits no Library
    folder. The turn's end still reads the send and answers it with its
    reply: only the edit's answer, which needs the page's file, is left out,
    with one warning."""
    page_id, capability = writer
    answer = _working_send(factory_home=factory_home, library_api=library_api, page_id=page_id,
                           capability=capability, at=datetime.now(UTC))
    hook(capability=capability, kind="UserPromptSubmit", prompt=_prompt(answer=answer), prompt_id="p-1")
    _ran(capability=capability, prompt_id="p-1", call="test")
    _edit_step(capability=capability, path=_page_file(factory_home=factory_home, page_id=page_id))
    _edit_the_file(factory_home=factory_home, page_id=page_id)
    _orphan(factory_home=factory_home, page_id=page_id)
    assert _send(factory_home=factory_home, send_id=answer["send_id"]).state == "next_step"
    ended = datetime.now(UTC) + timedelta(seconds=5)

    with caplog.at_level(logging.WARNING, logger=library.__name__):
        hook(capability=capability, kind="Stop", last_assistant_message="Rewrote it.", prompt_id="p-1",
             received_at=ended)

    stored = _send(factory_home=factory_home, send_id=answer["send_id"])
    assert (stored.state, stored.read_at, stored.answered_version, stored.reply) == (
        "answered", ended, None, "Rewrote it.",
    )
    assert _unplaced_warnings(caplog=caplog) == [("edit_tool_answer", 1)]
