"""Uploads accept only allowed file types, checked on the server by name and bytes.

Each route that takes a user's file is exercised through the app: an allowed
file is stored, a refused one answers 415 (or a refused result, for the
project upload's per-file answer) and leaves nothing behind.
"""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from sqlmodel import Session, select

from cowork.common.settings.app_settings import get_app_settings
from cowork.db.session import get_engine
from cowork.models.project import Project
from cowork.models.shared_resource import SharedResourceAttribution
from cowork.server import create_app
from cowork.services.artifact_ownership import artifact_resource_key
from cowork.services.shared_resources import ARTIFACT
from cowork.services.files import UPLOAD_COPY_CHUNK_BYTES
from cowork.services.upload_types import _ALWAYS_REFUSED

ORG = "5d6c1f0e-2b7a-4c3d-8e9f-0a1b2c3d4e5f"
USER = "6e7d2a1f-3c8b-4d4e-9f0a-1b2c3d4e5f60"
IDENTITY = {"X-User-Id": USER, "X-Organization-Id": ORG}


def _zip(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in entries.items():
            archive.writestr(name, data)
    return buffer.getvalue()


EXE_BYTES = b"MZ\x90\x00\x03\x00\x00\x00\x04\x00\x00\x00\xff\xff\x00\x00" + bytes(range(256))
EXE = EXE_BYTES
PDF = b"%PDF-1.7\n%\xe2\xe3\xcf\xd3\n1 0 obj\n<<>>\nendobj\n\x00\xff trailer\n%%EOF\n"
PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89"
JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\xff\xd9"
GIF = b"GIF89a\x01\x00\x01\x00\x80\x00\x00\x00\x00\x00\xff\xff\xff!\xf9\x04\x01\x00\x00\x00\x00,"
WEBP = b"RIFF\x1a\x00\x00\x00WEBPVP8L\x0d\x00\x00\x00/\x00\x00\x00\x10\x07\x10\x11\x11\x88\x88\xfe\x07\x00"
def _patch_first_entry(archive: bytes, *, flag: int = 0, method: int | None = None) -> bytes:
    """``archive`` with its first entry's flags or compression method rewritten,
    in both its local header and its central directory record."""
    data = bytearray(archive)
    for signature, flag_at, method_at in ((b"PK\x03\x04", 6, 8), (b"PK\x01\x02", 8, 10)):
        at = data.index(signature)
        data[at + flag_at] |= flag
        if method is not None:
            data[at + method_at:at + method_at + 2] = method.to_bytes(2, "little")
    return bytes(data)


DOCX = _zip({"[Content_Types].xml": b"<Types/>", "word/document.xml": b"<w:document/>"})
XLSX = _zip({"[Content_Types].xml": b"<Types/>", "xl/workbook.xml": b"<workbook/>"})
PPTX = _zip({"[Content_Types].xml": b"<Types/>", "ppt/presentation.xml": b"<p:presentation/>"})
ODT = _zip({"mimetype": b"application/vnd.oasis.opendocument.text", "content.xml": b"<office/>"})
# Only the content types part beside an executable: a zip, not a document.
OFFICE_SHELL = _zip({"[Content_Types].xml": b"<Types/>", "payload.exe": EXE_BYTES})
ENCRYPTED_ODT = _patch_first_entry(ODT, flag=0x1)


def _corrupt_odt(compression: int, skip: int) -> bytes:
    """An odt whose compressed mimetype entry is garbage after its first ``skip`` bytes."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression) as archive:
        archive.writestr("mimetype", b"application/vnd.oasis.opendocument.text" * 3)
    data = bytearray(buffer.getvalue())
    body = data.index(b"PK\x03\x04") + 30 + len("mimetype")
    for at in range(body + skip, body + skip + 16):
        data[at] ^= 0xFF
    return bytes(data)


UNKNOWN_COMPRESSION_ODT = _patch_first_entry(ODT, method=99)
ZIP = _zip({"payload.bin": bytes(range(256))})
SVG = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'

ALLOWED = [
    ("report.pdf", PDF),
    ("photo.png", PNG),
    ("photo.jpeg", JPEG),
    ("anim.gif", GIF),
    ("pic.webp", WEBP),
    ("memo.docx", DOCX),
    ("sheet.xlsx", XLSX),
    ("deck.pptx", PPTX),
    ("memo.odt", ODT),
    ("data.csv", b"a,b\n1,2\n"),
    ("main.py", b"def f():\n    return '\xc3\xa9'\n"),
    ("notes.md", b"\xef\xbb\xbf# Title\n"),
    ("Dockerfile", b"FROM python:3.12\n"),
    ("REPORT.PDF", PDF),
]

REFUSED = [
    ("setup.exe", EXE, ".exe"),
    ("bundle.zip", ZIP, ".zip"),
    ("logo.svg", SVG, ".svg"),
    ("evil.pdf", EXE, "evil.pdf"),
    ("evil.docx", ZIP, "evil.docx"),
    ("shell.docx", OFFICE_SHELL, "shell.docx"),
    ("shell.xlsx", OFFICE_SHELL, "shell.xlsx"),
    ("shell.pptx", OFFICE_SHELL, "shell.pptx"),
    ("wrong.xlsx", DOCX, "wrong.xlsx"),
    ("locked.odt", ENCRYPTED_ODT, "locked.odt"),
    ("packed.odt", UNKNOWN_COMPRESSION_ODT, "packed.odt"),
    ("deflate.odt", _corrupt_odt(zipfile.ZIP_DEFLATED, 0), "deflate.odt"),
    ("lzma.odt", _corrupt_odt(zipfile.ZIP_LZMA, 4), "lzma.odt"),
    ("evil.PDF", ZIP, "evil.PDF"),
    ("blob", EXE, "blob"),
    ("LOGO.SVG", SVG, ".svg"),
]


def _client() -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=create_app(), raise_app_exceptions=False)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")


async def _upload_file(client: httpx.AsyncClient, name: str, data: bytes) -> httpx.Response:
    return await client.post(
        "/api/v1/files/",
        files={"file": (name, data, "application/octet-stream")},
        data={"purpose": "assistants"},
        headers=IDENTITY,
    )


async def _stored_names(client: httpx.AsyncClient) -> list[str]:
    listed = await client.get("/api/v1/files/", params={"purpose": "assistants"}, headers=IDENTITY)
    assert listed.status_code == 200, listed.text
    return [row["filename"] for row in listed.json()["data"]]


@pytest.mark.parametrize(("name", "data"), ALLOWED, ids=[name for name, _ in ALLOWED])
async def test_an_allowed_file_is_stored(org_deployment, name, data):
    async with _client() as client:
        response = await _upload_file(client, name, data)
        assert response.status_code == 201, response.text
        content = await client.get(f"/api/v1/files/{response.json()['id']}/content", headers=IDENTITY)

    assert content.content == data


@pytest.mark.parametrize(("name", "data", "named"), REFUSED, ids=[name for name, _, _ in REFUSED])
async def test_a_refused_file_answers_415_and_stores_nothing(org_deployment, name, data, named):
    async with _client() as client:
        before = await _stored_names(client)
        response = await _upload_file(client, name, data)
        after = await _stored_names(client)

    assert response.status_code == 415, response.text
    detail = response.json()["detail"]
    assert named in detail and "Supported files are" in detail
    assert after == before


async def test_text_that_turns_binary_past_the_first_chunk_is_refused(org_deployment):
    data = b"a" * (UPLOAD_COPY_CHUNK_BYTES + 10) + b"\x00\xff" + b"b" * 10
    async with _client() as client:
        before = await _stored_names(client)
        response = await _upload_file(client, "log.txt", data)
        after = await _stored_names(client)

    assert response.status_code == 415, response.text
    assert after == before


async def test_text_cut_inside_a_character_is_refused(org_deployment):
    async with _client() as client:
        response = await _upload_file(client, "notes.txt", "café".encode()[:-1])

    assert response.status_code == 415, response.text


async def test_an_attachment_request_with_a_refused_file_keeps_none_of_its_files(org_deployment):
    conversation_id = str(uuid4())
    url = f"/api/v1/attachments/general/{conversation_id}"
    async with _client() as client:
        response = await client.post(
            f"{url}/upload",
            files=[("files", ("notes.txt", b"hello", "text/plain")), ("files", ("evil.pdf", EXE, "application/pdf"))],
            headers=IDENTITY,
        )
        listed = await client.get(url, headers=IDENTITY)

    assert response.status_code == 415, response.text
    assert "evil.pdf" in response.json()["detail"]
    assert listed.json() == []


async def test_an_unreadable_odt_after_a_valid_attachment_answers_415_and_keeps_neither(org_deployment):
    conversation_id = str(uuid4())
    url = f"/api/v1/attachments/general/{conversation_id}"
    async with _client() as client:
        response = await client.post(
            f"{url}/upload",
            files=[
                ("files", ("notes.txt", b"hello", "text/plain")),
                ("files", ("locked.odt", ENCRYPTED_ODT, "application/vnd.oasis.opendocument.text")),
            ],
            headers=IDENTITY,
        )
        listed = await client.get(url, headers=IDENTITY)

    assert response.status_code == 415, response.text
    assert "locked.odt" in response.json()["detail"]
    assert listed.json() == []


async def test_an_allowed_attachment_is_stored(org_deployment):
    conversation_id = str(uuid4())
    async with _client() as client:
        response = await client.post(
            f"/api/v1/attachments/general/{conversation_id}/upload",
            files=[("files", ("scan.PNG", PNG, "image/png")), ("files", ("data.csv", b"a,b\n", "text/csv"))],
            headers=IDENTITY,
        )

    assert response.status_code == 200, response.text
    assert [row["name"] for row in response.json()] == ["scan.PNG", "data.csv"]


async def _project(client: httpx.AsyncClient) -> str:
    name = f"types-{uuid4().hex[:8]}"
    created = await client.post("/api/v1/projects/", json={"name": name}, headers=IDENTITY)
    assert created.status_code == 201, created.text
    return name


async def test_a_project_upload_refuses_each_unsupported_file_and_writes_the_rest(org_deployment):
    async with _client() as client:
        name = await _project(client)
        response = await client.post(
            f"/api/v1/projects/{name}/files/upload",
            files=[
                ("files", ("memo.docx", DOCX, "application/octet-stream")),
                ("files", ("evil.pdf", EXE, "application/pdf")),
                ("files", ("logo.svg", SVG, "image/svg+xml")),
                ("files", ("packed.odt", UNKNOWN_COMPRESSION_ODT, "application/octet-stream")),
                ("files", ("main.py", b"print(1)\n", "text/x-python")),
            ],
            headers=IDENTITY,
        )
        refused_read = await client.get(f"/api/v1/projects/{name}/files-raw/evil.pdf", headers=IDENTITY)
        written_read = await client.get(f"/api/v1/projects/{name}/files-raw/memo.docx", headers=IDENTITY)

    assert response.status_code == 200, response.text
    results = {result["name"]: result for result in response.json()["results"]}
    assert results["memo.docx"]["ok"] and results["main.py"]["ok"]
    assert not results["evil.pdf"]["ok"] and "evil.pdf" in results["evil.pdf"]["error"]
    assert not results["logo.svg"]["ok"] and ".svg" in results["logo.svg"]["error"]
    assert not results["packed.odt"]["ok"] and "isn't a valid .odt file" in results["packed.odt"]["error"]
    assert refused_read.status_code == 404
    assert written_read.content == DOCX


async def test_the_editor_cannot_write_an_svg_into_a_project(org_deployment):
    async with _client() as client:
        name = await _project(client)
        refused = await client.put(
            f"/api/v1/projects/{name}/files/logo.svg", json={"content": SVG.decode()}, headers=IDENTITY
        )
        text = await client.put(
            f"/api/v1/projects/{name}/files/notes.md", json={"content": "# Notes\n"}, headers=IDENTITY
        )

    assert refused.status_code == 415, refused.text
    assert ".svg" in refused.json()["detail"]
    assert text.status_code == 200, text.text


def _own_artifact(project_name: str, slug: str) -> None:
    """Make the project root's artifact ``slug``, owned by USER: in org mode the
    editor writes only into an existing artifact folder, and only for its owner."""
    with Session(get_engine(get_app_settings().database.uri)) as raw:
        project_id, project_path = raw.exec(
            select(Project.id, Project.path).where(Project.name == project_name, Project.org_id == ORG)
        ).one()
        (Path(project_path) / ".anton" / "artifacts" / slug).mkdir(parents=True)
        raw.add(SharedResourceAttribution(
            org_id=ORG,
            resource_kind=ARTIFACT,
            resource_key=artifact_resource_key(project_id, slug),
            created_by_id=USER,
            updated_by_id=USER,
        ))
        raw.commit()


async def test_the_editor_still_writes_an_svg_inside_an_artifact_folder(org_deployment, granted_product_permissions):
    async with _client() as client:
        name = await _project(client)
        _own_artifact(name, "chart")
        response = await client.put(
            f"/api/v1/projects/{name}/files/.anton/artifacts/chart/chart.svg",
            json={"content": SVG.decode()},
            headers=IDENTITY,
        )

    assert response.status_code == 200, response.text


def test_the_refused_extensions_match_the_fixture_the_app_copies():
    fixture = json.loads((Path(__file__).parent / "fixtures" / "upload_refused_extensions.json").read_text())
    assert sorted(_ALWAYS_REFUSED) == fixture["extensions"]
