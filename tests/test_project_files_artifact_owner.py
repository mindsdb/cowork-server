"""The project files PUT and DELETE change an artifact in a project's shared
root only for the artifact's owner, as the artifact routes do. An artifact
with no recorded owner, a new folder included, is refused to everyone, and so
is every entry of the root that is no artifact folder.
"""
from __future__ import annotations

import logging
from pathlib import Path

import pytest
from _artifact_sharing import artifacts_shared_with_the_org  # noqa: F401

from test_org_list_scaling import (  # noqa: F401  (fixtures)
    ALICE,
    BOB,
    _headers,
    _project_root_artifact,
    _write_artifact,
    client,
    org,
)
from test_project_files_artifact_roots import _conversation, _project

pytestmark = pytest.mark.usefixtures("artifacts_shared_with_the_org", "granted_product_permissions")

OWNER_ONLY = {"detail": "Only the artifact owner can change this draft"}
OWNER_UNKNOWN = {"detail": "Artifact owner is unknown"}
ROOT_REFUSED = {"detail": "Only an artifact's owner can change files in the artifacts folder"}
PAGE = "<html>owner's page</html>"


def _artifact(api, org_id: str, owner: str | None, slug: str = "deck") -> Path:
    """A project holding the artifact `slug` in its shared root, owned by
    `owner`, or by nobody when `owner` is None."""
    path = _project(api, org_id)
    if owner is None:
        _write_artifact(path / ".anton" / "artifacts", slug)
    else:
        _project_root_artifact(org_id, path, owner, slug)
    (path / ".anton" / "artifacts" / slug / "index.html").write_text(PAGE)
    return path


def _put(api, org_id: str, user: str, project_path: Path, rel: str):
    return api.put(
        f"/api/v1/projects/{project_path.name}/files/{rel}",
        json={"content": "tampered"},
        headers=_headers(org_id, user),
    )


def _delete(api, org_id: str, user: str, project_path: Path, rel: str):
    return api.delete(f"/api/v1/projects/{project_path.name}/files/{rel}", headers=_headers(org_id, user))


_SEND = {"put": _put, "delete": _delete}


@pytest.mark.parametrize("name", ["index.html", "metadata.json", "assets/new.js"])
def test_another_member_cannot_write_into_an_artifact(client, org, name):  # noqa: F811
    path = _artifact(client, org, ALICE)
    folder = path / ".anton" / "artifacts" / "deck"
    before = {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()}

    response = _put(client, org, BOB, path, f".anton/artifacts/deck/{name}")

    assert (response.status_code, response.json()) == (403, OWNER_ONLY)
    assert {p: p.read_bytes() for p in folder.rglob("*") if p.is_file()} == before
    assert not (folder / "assets").exists()


@pytest.mark.parametrize("name", ["index.html", "metadata.json"])
def test_another_member_cannot_delete_a_file_of_an_artifact(client, org, name):  # noqa: F811
    path = _artifact(client, org, ALICE)

    response = _delete(client, org, BOB, path, f".anton/artifacts/deck/{name}")

    assert (response.status_code, response.json()) == (403, OWNER_ONLY)
    assert (path / ".anton" / "artifacts" / "deck" / name).is_file()


def test_the_owner_writes_and_deletes_as_before(client, org):  # noqa: F811
    path = _artifact(client, org, ALICE)
    folder = path / ".anton" / "artifacts" / "deck"

    written = _put(client, org, ALICE, path, ".anton/artifacts/deck/assets/new.js")
    deleted = _delete(client, org, ALICE, path, ".anton/artifacts/deck/index.html")

    assert written.status_code == 200, written.text
    assert (folder / "assets" / "new.js").read_text() == "tampered"
    assert deleted.status_code == 200, deleted.text
    assert not (folder / "index.html").exists()


@pytest.mark.parametrize("user", [ALICE, BOB])
def test_nobody_changes_an_artifact_without_an_owner(client, org, user):  # noqa: F811
    path = _artifact(client, org, None)
    page = path / ".anton" / "artifacts" / "deck" / "index.html"

    written = _put(client, org, user, path, ".anton/artifacts/deck/index.html")
    deleted = _delete(client, org, user, path, ".anton/artifacts/deck/index.html")

    assert (written.status_code, written.json()) == (403, OWNER_UNKNOWN)
    assert (deleted.status_code, deleted.json()) == (403, OWNER_UNKNOWN)
    assert page.read_text() == PAGE


def test_a_new_artifact_folder_is_not_created(client, org):  # noqa: F811
    """A new folder has no owner yet, so the PUT that would make it is
    refused and leaves no folder behind."""
    path = _project(client, org)

    response = _put(client, org, ALICE, path, ".anton/artifacts/fresh/metadata.json")

    assert (response.status_code, response.json()) == (403, OWNER_UNKNOWN)
    assert not (path / ".anton" / "artifacts" / "fresh").exists()


def test_another_members_artifact_is_refused_even_beside_ones_own(client, org):  # noqa: F811
    path = _artifact(client, org, ALICE, "alices")
    _project_root_artifact(org, path, BOB, "bobs")

    own = _put(client, org, BOB, path, ".anton/artifacts/bobs/index.html")
    other = _put(client, org, BOB, path, ".anton/artifacts/alices/index.html")

    assert own.status_code == 200, own.text
    assert (other.status_code, other.json()) == (403, OWNER_ONLY)
    assert (path / ".anton" / "artifacts" / "alices" / "index.html").read_text() == PAGE


def test_a_long_slug_is_checked_under_its_hashed_owner_key(client, org):  # noqa: F811
    """A slug too long for the attribution key is stored under its hash, and
    the check reads the same key."""
    slug = "s" * 230
    path = _artifact(client, org, ALICE, slug)

    own = _put(client, org, ALICE, path, f".anton/artifacts/{slug}/index.html")
    other = _put(client, org, BOB, path, f".anton/artifacts/{slug}/index.html")

    assert own.status_code == 200, own.text
    assert (other.status_code, other.json()) == (403, OWNER_ONLY)


def test_a_folder_missing_on_disk_is_refused_without_logging_the_requests_name(
    client, org, owned_logger  # noqa: F811
):
    """The owner log names only folders read from disk, never text a request
    sent."""
    from cowork.services import artifact_ownership

    path = _project(client, org)
    logged = owned_logger(artifact_ownership.logger.name, level=logging.WARNING)

    response = _put(client, org, BOB, path, ".anton/artifacts/x%0Dforged line/metadata.json")

    assert (response.status_code, response.json()) == (403, OWNER_UNKNOWN)
    assert logged.output() == ""


@pytest.mark.parametrize(
    "rel",
    [
        ".anton/artifacts",
        ".anton/artifacts/.hidden/metadata.json",
        ".ANTON/artifacts/deck/index.html",
        ".anton/Artifacts/deck/index.html",
    ],
    ids=["root", "dot-folder", "upper-anton", "upper-artifacts"],
)
@pytest.mark.parametrize("method", ["put", "delete"])
def test_entries_of_the_root_that_are_no_artifact_folder_are_refused(client, org, rel, method):  # noqa: F811
    path = _artifact(client, org, ALICE)
    before = sorted(p.relative_to(path) for p in path.rglob("*"))

    send = _SEND[method]
    response = send(client, org, ALICE, path, rel)

    assert (response.status_code, response.json()) == (403, ROOT_REFUSED)
    assert sorted(p.relative_to(path) for p in path.rglob("*")) == before


@pytest.mark.parametrize("method", ["put", "delete"])
def test_the_folder_itself_is_the_artifacts_path(client, org, method):  # noqa: F811
    """Its owner gets the answer a folder always got, everyone else the
    owner's refusal."""
    path = _artifact(client, org, ALICE)
    send = _SEND[method]

    owner = send(client, org, ALICE, path, ".anton/artifacts/deck")
    other = send(client, org, BOB, path, ".anton/artifacts/deck")

    assert (owner.status_code, owner.json()) == (400, {"detail": "Path is a directory"})
    assert (other.status_code, other.json()) == (403, OWNER_ONLY)
    assert (path / ".anton" / "artifacts" / "deck" / "index.html").read_text() == PAGE


@pytest.mark.parametrize("method", ["put", "delete"])
def test_a_file_directly_in_the_root_has_no_owner(client, org, method):  # noqa: F811
    path = _artifact(client, org, ALICE)
    loose = path / ".anton" / "artifacts" / "loose.txt"
    if method == "delete":
        loose.write_text("kept")
    send = _SEND[method]

    response = send(client, org, ALICE, path, ".anton/artifacts/loose.txt")

    assert (response.status_code, response.json()) == (403, OWNER_UNKNOWN)
    assert loose.exists() == (method == "delete")


@pytest.mark.parametrize("rel", ["notes.txt", "docs/plan.md", ".anton/notes.md", "CONVERSATIONS/x/.anton/artifacts/a/b"])
def test_other_project_files_stay_writable_by_every_member(client, org, rel):  # noqa: F811
    path = _artifact(client, org, ALICE)

    written = _put(client, org, BOB, path, rel)
    deleted = _delete(client, org, BOB, path, rel)

    assert written.status_code == 200, written.text
    assert deleted.status_code == 200, deleted.text


def test_a_legacy_root_stays_its_conversations_creators(client, org):  # noqa: F811
    """A conversation's legacy root has no owner rows: its creator owns its
    artifacts, and nobody else reaches the workspace."""
    path = _project(client, org)
    conversation_id = _conversation(org, path, ALICE)
    rel = f"conversations/{conversation_id}/.anton/artifacts/old/index.html"

    own = _put(client, org, ALICE, path, rel)
    other = _put(client, org, BOB, path, rel)

    assert own.status_code == 200, own.text
    assert other.status_code == 404, other.text
    assert (path / rel).read_text() == "tampered"
