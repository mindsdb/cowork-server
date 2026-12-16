"""ENG-5498: each image a turn carries is labeled [image n], n counting images
in attachment_ids order, so "put [image 2] on the title slide" names one."""

from __future__ import annotations

from cowork.handlers.responses import (
    ATTACHED_IMAGE_TAG,
    _pod_input_text,
    _title_text,
    _typed_text,
    attached_image_label,
)


def _image():
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": ""}}


def test_the_label_names_the_number_the_file_and_its_id():
    block = attached_image_label(2, "image.png", "f-2")
    assert block["type"] == "text"
    assert block["text"].startswith(f"<{ATTACHED_IMAGE_TAG}>[image 2]")
    assert "'image.png'" in block["text"] and "file id f-2" in block["text"]


def test_labels_are_never_what_the_person_typed_or_a_title():
    blocks = [
        attached_image_label(1, "image.png", "a"), _image(),
        attached_image_label(2, "image.png", "b"), _image(),
        {"type": "text", "text": "Put [image 2] on the title slide"},
    ]
    assert _typed_text(blocks) == "Put [image 2] on the title slide"
    assert _title_text(blocks) == "Put [image 2] on the title slide"
    # A message of only pictures keeps its empty title.
    assert _title_text(blocks[:4]) == ""


def test_a_remote_turn_reads_each_label_as_its_own_paragraph():
    blocks = [attached_image_label(1, "a.png", "x"), _image(), {"type": "text", "text": "Use [image 1]"}]
    text = _pod_input_text(blocks)
    assert "[image 1] is the image right after this line" in text and text.endswith("Use [image 1]")


def test_the_handler_numbers_images_only_in_attachment_order(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from uuid import uuid4

    from cowork.handlers import responses
    from cowork.handlers.responses import ResponsesHandler

    png = tmp_path / "image.png"
    png.write_bytes(b"\x89PNG\r\n\x1a\n")
    doc = tmp_path / "notes.pdf"
    doc.write_bytes(b"%PDF")
    ids = [str(uuid4()) for _ in range(3)]
    stored = {
        ids[0]: SimpleNamespace(path=png, content_type="image/png", filename="image.png"),
        ids[1]: SimpleNamespace(path=doc, content_type="application/pdf", filename="notes.pdf"),
        ids[2]: SimpleNamespace(path=png, content_type="image/png", filename="image.png"),
    }

    class _Files:
        def __init__(self, session):
            pass

        def get_file_content(self, file_id):
            return stored[str(file_id)]

    monkeypatch.setattr(responses, "FileService", _Files)
    handler = ResponsesHandler.__new__(ResponsesHandler)
    handler.schedule_timezone = None
    request = SimpleNamespace(
        attachment_ids=ids, input="Swap [image 1] and [image 2]", doc_context=None, output=None,
    )
    monkeypatch.setattr(responses, "_turn_has_doc", lambda request, remote_docs: False)
    blocks = handler._build_harness_input(request, session=None)
    labels = [b["text"] for b in blocks if b.get("type") == "text" and b["text"].startswith(f"<{ATTACHED_IMAGE_TAG}>")]
    assert len(labels) == 2
    assert f"[image 1]" in labels[0] and ids[0] in labels[0]
    assert f"[image 2]" in labels[1] and ids[2] in labels[1]
    kinds = [b["type"] for b in blocks]
    assert kinds == ["text", "image", "file", "text", "image", "text"]
