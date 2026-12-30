"""What ``hidden_prompts`` leaves out where no hosted read reaches it today. The hosted reads are
``test_factory_cloud_audience``'s."""

import pytest

from cowork.factory import event_stream
from cowork.factory.hidden_prompts import hide_in_event
from cowork.factory.models import FactoryEventRow

WORD = "zebrafish"


@pytest.mark.parametrize(("kind", "data", "shown"), [
    # A work item is made before any of its prompts, so its first event names none today.
    ("work_item.created", {"title": "Login", "prompts": [{"text": WORD}]}, {"title": "Login", "prompts": []}),
    # Another tool's input isn't the person's words.
    ("tool.used", {"tool_name": "Bash", "input": "make test"}, {"tool_name": "Bash", "input": "make test"}),
    # Nothing was stored, so nothing is hidden.
    ("turn.started", {"turn_index": 1, "prompt": None, "spans": []}, {"turn_index": 1}),
])
def test_an_event_leaves_out_the_words_its_author_typed(kind, data, shown):
    assert hide_in_event(kind=kind, data=data, partial_fields=None).data == shown


def test_a_field_left_out_is_not_named_as_cut_short():
    hidden = hide_in_event(kind="turn.started", data={"turn_index": 1, "prompt": WORD}, partial_fields=["prompt", "reply"])

    assert (hidden.data, hidden.partial_fields) == ({"turn_index": 1, "prompt_hidden": True}, ["reply"])


def test_org_mode_frames_no_event_without_its_reader(monkeypatch):
    monkeypatch.setattr(event_stream, "in_org_mode", lambda: True)

    with pytest.raises(ValueError, match="reader"):
        event_stream.frame_body(row=FactoryEventRow(seq=1, user_id="a", kind="turn.started", data={"prompt": WORD}))
