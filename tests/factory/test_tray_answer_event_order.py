"""A version that answers a tray send reaches the stream after the report that names it, and the
message the send typed names its passage by the note's number and carries the send's thread address."""

import pytest
from sqlmodel import col, select

from cowork.factory.contract import FACTORY_TRAY_DELIVERY_PATH, FACTORY_TRAY_SEND_PATH
from cowork.factory.lineage import run_factory_migrations
from cowork.factory.models import FactoryEventRow
from cowork.factory.write_path import read_transaction
from tests.factory.tray_setup import (
    FIRST,
    MAIN,
    add_note,
    hook,
    hook_capability,
    ready_writer,
    set_state,
    write,
    written,
)


@pytest.fixture
def writer(*, factory_home, library_api, handoff_held):
    """The writer's page and its open first turn's end: the writer is idle, its hooks reach the sidecar."""
    run_factory_migrations(db_uri=factory_home.db_uri)
    page_id = write(db_uri=factory_home.db_uri).page_id
    seq = ready_writer(db_uri=factory_home.db_uri)
    capability = hook_capability(db_uri=factory_home.db_uri, seq=seq)
    hook(capability=capability, kind="SessionStart", source="startup")
    hook(capability=capability, kind="UserPromptSubmit", prompt="Write the clock report.", prompt_id="p-0")
    hook(capability=capability, kind="Stop", last_assistant_message="Saved it.")
    set_state(db_uri=factory_home.db_uri, state="idle")
    return page_id, capability


def _stream(*, db_uri: str) -> list[tuple[str, dict]]:
    """Each stored ``report.written`` and ``tray_send.changed`` event, in stream order."""
    with read_transaction(db_uri=db_uri) as session:
        rows = session.exec(select(FactoryEventRow.kind, FactoryEventRow.data).where(
            col(FactoryEventRow.kind).in_(("report.written", "tray_send.changed")),
        ).order_by(col(FactoryEventRow.seq))).all()
    return [(kind, data) for kind, data in rows]


def test_the_report_of_a_version_that_answers_a_send_comes_before_the_sends_answered_change(
    *, factory_home, library_api, writer,
):
    page_id, capability = writer
    added = add_note(client=library_api, page_id=page_id)
    body = {
        "page_id": page_id, "to": "writer",
        "notes": [{"note_id": added["note_id"], "resolved_version": 1, "line": 3, "number": 3}],
    }
    answer = library_api.post(FACTORY_TRAY_SEND_PATH, json=body, headers=MAIN).json()
    assert answer["delivered"] == "to_type", answer
    send_id = answer["send_id"]
    delivery = FACTORY_TRAY_DELIVERY_PATH.replace("{send_id}", send_id)
    assert library_api.post(delivery, json=written(), headers=MAIN).json()["state"] == "typed"
    prompt = "".join(part["text"] for part in answer["parts"])
    thread = f"library:{page_id}#{send_id}"
    assert "Passage 3 at " in prompt and "Passage 1 " not in prompt
    assert prompt.count(thread) == 1
    hook(capability=capability, kind="UserPromptSubmit", prompt=prompt, prompt_id="p-1")

    citing = (
        f"{FIRST}\n## Replies to your notes\n\n**Passage 3** · [the send's thread]({thread})\n\n> The clock drifts.\n\n"
        "You: Why only on Mondays?\n\nBuild: The NTP poll runs weekly.\n"
    )
    saved = write(db_uri=factory_home.db_uri, markdown=citing, base_version=1)

    after = _stream(db_uri=factory_home.db_uri)
    report = next(
        index for index, (kind, data) in enumerate(after)
        if kind == "report.written" and data["page_id"] == page_id and data["version"] == saved.version
    )
    answered = next(
        index for index, (kind, data) in enumerate(after)
        if kind == "tray_send.changed" and data["send_id"] == send_id and data["state"] == "answered"
    )
    assert report < answered
    assert after[-1][0] == "tray_send.changed"
