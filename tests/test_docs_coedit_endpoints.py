"""Editing a doc together over HTTP: numbered edits, what was applied since, and the switch."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from cowork.common.settings.app_settings import get_app_settings
from cowork.docs import changelog
from cowork.services.projects import GENERAL_PROJECT_ID


@pytest.fixture
def client(monkeypatch, granted_product_permissions):
    from cowork.server import create_app

    monkeypatch.setenv("COWORK_TENANCY_MODE", "local")
    monkeypatch.setenv("COWORK_DOC_COEDIT", "true")
    get_app_settings.cache_clear()
    yield TestClient(create_app())
    get_app_settings.cache_clear()


class Editor:
    """One open editor: it knows the doc it read and numbers its edits."""

    def __init__(self, client, url: str, name: str) -> None:
        self.client, self.url, self.name, self.seq = client, url, name, 0
        self.read()

    def read(self) -> dict:
        got = self.client.get(self.url, params={"clientId": self.name}).json()
        self.doc, self.base = got["doc"], (got["doc"]["rev"], got["hash"])
        return got

    def block(self, n: int = 0) -> dict:
        return self.doc["tabs"][0]["blocks"][n]

    def send(self, *ops: dict, seq: int | None = None, status: int = 200) -> dict:
        self.seq = seq or self.seq + 1
        res = self.client.post(f"{self.url}/ops", json={
            "ops": list(ops), "tab": self.doc["tabs"][0]["id"], "clientId": self.name, "seq": self.seq,
            "baseRev": self.base[0], "baseHash": self.base[1]})
        assert res.status_code == status, res.text
        return res.json()

    def type(self, *edit, **fields) -> dict:
        return self.send({"op": "text", "id": self.block()["id"], "field": "text", "edit": list(edit)}, **fields)

    def changes(self) -> dict:
        res = self.client.get(f"{self.url}/changes",
                              params={"clientId": self.name, "rev": self.base[0], "hash": self.base[1]})
        assert res.status_code == 200, res.text
        return res.json()


@pytest.fixture
def url(client):
    made = client.post("/api/v1/docs/", json={
        "projectId": str(GENERAL_PROJECT_ID), "title": "Plan", "markdown": "one two\n\nthree"}).json()
    return f"/api/v1/docs/{GENERAL_PROJECT_ID}/{made['artifactId']}"


@pytest.fixture
def editors(client, url):
    return Editor(client, url, "ann-tab"), Editor(client, url, "bob-tab")


def test_two_editors_typing_at_once_keep_both_texts(editors):
    ann, bob = editors
    first = ann.type(3, "!")
    assert first["coedit"] is True and first["lastSeq"] == 1 and first["undo"]
    assert [e["rev"] for b in first["batches"] for e in b["edits"]] == [2]
    # Bob hasn't heard of Ann's edit; the answer to his own brings it.
    second = bob.type(7, "?")
    assert [(e["rev"], e.get("own")) for b in second["batches"] for e in b["edits"]] == [(2, None), (3, True)]
    bob.read()
    assert bob.block()["text"] == "one! two?" and second["batches"][-1]["hash"] == bob.base[1]


def test_an_answer_names_no_one_and_numbers_ones_own_edits_alone(editors, client):
    ann, bob = editors
    ann.type("X", seq=7)
    raw = str(bob.changes())
    assert "ann-tab" not in raw and "userId" not in raw and "clientId" not in raw and "'seq'" not in raw
    (batch,) = ann.changes()["batches"]
    assert batch["edits"][0]["own"] is True and batch["edits"][0]["seq"] == 7


def test_an_edit_sent_twice_lands_once(editors):
    ann, _bob = editors
    ann.type("X")
    again = ann.type("X", seq=1)
    assert again["lastSeq"] == 1 and again["undo"] is None and len(again["batches"]) == 1
    ann.read()
    assert ann.block()["text"] == "Xone two"


def test_changes_say_what_was_applied_since(editors):
    ann, bob = editors
    assert bob.changes() == {"coedit": True, "lastSeq": None, "batches": [], "canEdit": True}
    ann.type("X")
    (batch,) = bob.changes()["batches"]
    assert batch["prevHash"] == bob.base[1] and batch["edits"][0]["tabs"]
    bob.base = (bob.base[0], "0" * 32)
    assert bob.changes() == {"coedit": True, "lastSeq": None, "reload": True, "canEdit": True}


def test_the_last_number_counts_an_edit_the_log_had_after_the_doc_was_read(editors, monkeypatch):
    from cowork.docs import service

    ann, bob = editors
    bob.type("B")
    real = service.read_doc

    def then_ann_writes(folder):
        monkeypatch.setattr(service, "read_doc", real)
        doc = real(folder)
        ann.type("A")
        return doc

    base = ann.base
    monkeypatch.setattr(service, "read_doc", then_ann_writes)
    told = ann.changes()
    assert ann.base == base and told["lastSeq"] == 1 and [e.get("seq") for b in told["batches"] for e in b["edits"]] == [None, 1]


def test_reading_as_a_client_tells_where_its_edits_stand(editors, client, url):
    ann, _bob = editors
    ann.type("X")
    got = ann.read()
    assert got["lastSeq"] == 1 and got["evictedRev"] == 0 and len(got["hash"]) == 32
    assert not {"hash", "lastSeq", "evictedRev"} & client.get(url).json().keys()


def test_an_edit_that_no_longer_fits_is_a_409_with_its_reason(editors):
    ann, bob = editors
    ann.send({"op": "delete", "target": ann.block()["id"]})
    assert bob.type("X", status=409)["detail"]["code"] == "gone"
    bob.base = (bob.base[0], "0" * 32)
    assert bob.type("X", status=409)["detail"]["code"] == "reload"


def test_undo_is_sent_as_an_edit_of_its_own(editors):
    ann, bob = editors
    undo = ann.type(3, "!")["undo"]
    seen = ann.read()
    bob.read()
    bob.type("Now ")
    ann.send(*undo)
    ann.read()
    assert seen["doc"]["rev"] == 2 and ann.block()["text"] == "Now one two"


@pytest.mark.parametrize("missing", ["seq", "baseRev", "baseHash", "clientId"])
def test_a_half_numbered_edit_is_refused(editors, client, url, missing):
    ann, _bob = editors
    body = {"ops": [{"op": "rename_doc", "title": "x"}], "clientId": "a", "seq": 1, "baseRev": 1, "baseHash": "h"}
    del body[missing]
    assert client.post(f"{url}/ops", json=body).status_code == 422


def test_an_older_editor_is_served_as_before(editors, client, url):
    ann, _bob = editors
    block = ann.block(1)["id"]
    ops = [{"op": "update", "id": block, "set": {"text": "mine"}}]
    got = client.post(f"{url}/ops", json={"ops": ops, "clientId": "old"}).json()
    assert got["doc"]["tabs"][0]["blocks"][1]["text"] == "mine" and got["undo"] and "changes" not in got
    ann.read()
    ann.send({"op": "text", "id": block, "field": "text", "edit": ["X"]})
    late = client.post(f"{url}/ops", json={"ops": ops, "clientId": "old"})
    assert late.status_code == 409 and late.json()["detail"]["code"] == "stale"


def test_switched_off_only_edits_of_the_newest_doc_are_taken(editors, monkeypatch):
    ann, bob = editors
    monkeypatch.setattr(changelog, "get_app_settings", lambda: type("Off", (), {"doc_coedit": False})())
    done = ann.type("X")
    assert (done["coedit"], done["reload"], "batches" in done) == (False, True, False) and done["undo"]
    assert bob.type("Y", status=409)["detail"]["code"] == "reload"
    assert bob.changes()["coedit"] is False
    bob.read()
    bob.type("Y")
    bob.read()
    assert bob.block()["text"] == "YXone two"
