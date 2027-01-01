"""A Library page's image files: served by their own bytes from the page's project folder, and 404 for every refusal."""

import errno
import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from urllib.parse import quote

import httpx
import pytest

from cowork.common.settings.app_settings import get_app_settings
from cowork.factory import library, library_routes
from cowork.factory.contract import LIBRARY_MAX_FILE_BYTES
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR
from cowork.factory.library import LibraryError
from cowork.services import artifact_files
from tests.support.waits import HANG_SECONDS

PAGES = "/api/v1/factory/library/pages"
SANDBOX = "default-src 'none'; sandbox"
POSIX_ONLY = pytest.mark.skipif(
    sys.platform == "win32", reason="links and FIFOs on POSIX"
)

#: A 300 KB PNG: the signature, then bytes no sniff reads.
PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 1200
JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00" + bytes(64)
GIF = b"GIF89a\x01\x00\x01\x00\x80\x00\x00" + bytes(32)
WEBP = b"RIFF\x24\x00\x00\x00WEBPVP8 " + bytes(32)
AVIF = b"\x00\x00\x00\x1cftypavif\x00\x00\x00\x00avifmif1miaf" + bytes(32)
AVIF_SEQUENCE = b"\x00\x00\x00\x20ftypavis\x00\x00\x00\x00avismsf1miafavif" + bytes(32)
#: A 1×1 BMP: the 14-byte file header, a 40-byte info header and one padded row.
BMP = (
    b"BM"
    + (58).to_bytes(4, "little")
    + bytes(4)
    + (54).to_bytes(4, "little")
    + (40).to_bytes(4, "little")
    + (1).to_bytes(4, "little") * 2
    + b"\x01\x00\x18\x00"
    + bytes(24)
    + bytes(4)
)
#: An icon directory of one 16×16 entry, then that entry's bytes.
ICO = b"\x00\x00\x01\x00\x01\x00\x10\x10" + bytes(14) + bytes(32)
SVG = b'<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><rect width="8" height="8"/></svg>\n'
#: A byte order mark, an XML declaration, comments and a DOCTYPE with an internal subset before the root.
SVG_WITH_PROLOG = (
    b'\xef\xbb\xbf<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n<!-- Generator: a drawing app -->\n'
    b'<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd" [\n'
    b'  <!ENTITY ns_svg "http://www.w3.org/2000/svg">\n]>\n<!-- after the doctype -->\n'
    b'<svg\n  xmlns="http://www.w3.org/2000/svg"/>\n'
)
TOO_LARGE = {"detail": {"error": "too_large", "max_bytes": 10 * 1024 * 1024}}


def _folder(*, factory_home):
    """The project Library folder of every page in project alpha."""
    return factory_home.home / "library" / "alpha"


def _put(*, factory_home, path, data):
    file = _folder(factory_home=factory_home) / path
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(data)
    return file


def _page_path(*, factory_home, page_id):
    """The page row's own ``path``, ``<kind>/<file>.md``."""
    ((path,),) = factory_home.rows(
        sql="SELECT path FROM library_pages WHERE page_id = ?", parameters=(page_id,)
    )
    return path


def _versions(*, factory_home, page_id):
    return factory_home.rows(
        sql="SELECT version, json_extract(actor, '$.kind') FROM page_versions WHERE page_id = ? ORDER BY version",
        parameters=(page_id,),
    )


def _get(*, library_api, page_id, path):
    return library_api.get(f"{PAGES}/{page_id}/files/{path}")


def _assert_not_found(response):
    assert (response.status_code, response.json()) == (404, {"detail": "not_found"})


@pytest.fixture
def page(write_report, library_api):
    """A findings page the owner's agent wrote in project alpha."""
    return write_report().page_id


@pytest.mark.parametrize(
    ("path", "data", "media_type"),
    [
        pytest.param("images/ci-trace.png", PNG, "image/png", id="images/ci-trace.png"),
        pytest.param("images/photo.jpg", JPEG, "image/jpeg", id="images/photo.jpg"),
        pytest.param("images/spinner.gif", GIF, "image/gif", id="images/spinner.gif"),
        pytest.param("images/screen.webp", WEBP, "image/webp", id="images/screen.webp"),
        pytest.param("images/chart.avif", AVIF, "image/avif", id="images/chart.avif"),
        pytest.param(
            "images/animated.avif",
            AVIF_SEQUENCE,
            "image/avif",
            id="images/animated.avif",
        ),
        pytest.param("images/shot.bmp", BMP, "image/bmp", id="images/shot.bmp"),
        pytest.param("favicon.ico", ICO, "image/vnd.microsoft.icon", id="favicon.ico"),
        pytest.param(
            "images/diagram.svg", SVG, "image/svg+xml", id="images/diagram.svg"
        ),
        pytest.param(
            "images/Exported.SVG",
            SVG_WITH_PROLOG,
            "image/svg+xml",
            id="images/Exported.SVG",
        ),
        pytest.param("images/dot.svg", b"<svg/>", "image/svg+xml", id="images/dot.svg"),
        # The type comes from the bytes, never from the name.
        pytest.param(
            "images/named-svg.svg", PNG, "image/png", id="images/named-svg.svg"
        ),
        pytest.param(
            "images/screenshot.jpg", PNG, "image/png", id="images/screenshot.jpg"
        ),
        pytest.param("top-level.png", PNG, "image/png", id="top-level.png"),
        # A space is the first character a Windows volume holds.
        pytest.param("images/ci trace.png", PNG, "image/png", id="images/ci trace.png"),
    ],
)
def test_an_image_answers_its_exact_bytes_as_the_type_they_are_with_the_sandbox_headers(
    factory_home,
    library_api,
    page,
    path,
    data,
    media_type,
):
    _put(factory_home=factory_home, path=path, data=data)

    response = _get(library_api=library_api, page_id=page, path=path)

    assert response.status_code == 200
    assert response.content == data
    assert response.headers["content-type"] == media_type
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["content-security-policy"] == SANDBOX
    assert response.headers["content-disposition"] == "inline"
    assert response.headers["cache-control"] == "private, no-store"


#: Each encoded request path below ``files/`` and the string that reaches the
#: handler as ``path``. Starlette matches the route against the percent-decoded
#: path, so ``%2e%2e/%2e%2e/cowork.db`` reaches the handler as
#: ``../../cowork.db``, and so do the ``%2f`` forms. The client sends ``%2e%2e``
#: as written: it removes only literal dot segments. The test client decodes
#: the path twice, once in httpx and again in Starlette's transport, and
#: uvicorn decodes it once, so a ``%25`` form belongs in ``REAL_SERVER_ONLY``.
ENCODED = [
    pytest.param("..%2f..%2fcowork.db", "../../cowork.db", id="dotdot-encoded-slash"),
    pytest.param("%2e%2e/%2e%2e/cowork.db", "../../cowork.db", id="encoded-dots"),
    pytest.param(
        "%2e%2e%2f%2e%2e%2fcowork.db", "../../cowork.db", id="encoded-dots-and-slashes"
    ),
    pytest.param(
        "..%2f..%2fcowork.png", "../../cowork.png", id="dotdot-encoded-slash-to-a-png"
    ),
    pytest.param(
        "%2e%2e/%2e%2e/cowork.png", "../../cowork.png", id="encoded-dots-to-a-png"
    ),
    pytest.param(
        "%2e%2e%2f%2e%2e%2fcowork.png",
        "../../cowork.png",
        id="encoded-dots-and-slashes-to-a-png",
    ),
    pytest.param(
        "..%2fbeta%2fimages%2fx.png", "../beta/images/x.png", id="sibling-project"
    ),
    pytest.param("/etc/hosts", "/etc/hosts", id="leading-slash"),
    pytest.param("", "", id="empty"),
    pytest.param("..%5cother.png", "..\\other.png", id="backslash"),
    pytest.param("C:%5Cx.png", "C:\\x.png", id="windows-drive"),
    pytest.param(
        "%5C%5Cserver%5Cshare%5Cx.png", "\\\\server\\share\\x.png", id="windows-unc"
    ),
    pytest.param("a%00b.png", "a\x00b.png", id="nul"),
]

#: Cases only a real server decodes as production does.
REAL_SERVER_ONLY = [
    pytest.param(
        "%252e%252e%252fcowork.db", "%2e%2e%2fcowork.db", id="encoded-percent"
    ),
]


@contextmanager
def _recorded_paths(*, monkeypatch):
    seen: list[str] = []

    def record(*, path, **_):
        seen.append(path)
        raise LibraryError("not_found")

    with monkeypatch.context() as patch:
        patch.setattr(library_routes, "read_page_image", record)
        yield seen


@pytest.mark.parametrize(("encoded", "decoded"), ENCODED)
def test_the_handler_receives_the_percent_decoded_path(
    library_api, page, monkeypatch, encoded, decoded
):
    with _recorded_paths(monkeypatch=monkeypatch) as seen:
        _assert_not_found(_get(library_api=library_api, page_id=page, path=encoded))
    assert seen == [decoded]


async def test_a_real_server_hands_the_handler_the_same_decoded_paths(
    library_api, page, monkeypatch, loopback_server
):
    """uvicorn decodes the request target once, as the test client's transport
    does for every case without a ``%25``."""
    cases = [*ENCODED, *REAL_SERVER_ONLY]
    with _recorded_paths(monkeypatch=monkeypatch) as seen:
        async with loopback_server(library_api.app) as url:
            async with httpx.AsyncClient(
                base_url=url, headers=dict(library_api.headers), timeout=HANG_SECONDS,
            ) as client:
                for case in cases:
                    encoded, _ = case.values
                    response = await client.get(f"{PAGES}/{page}/files/{encoded}")
                    assert response.status_code == 404, encoded
    assert seen == [case.values[1] for case in cases]


@pytest.mark.parametrize(("encoded", "decoded"), ENCODED)
def test_a_path_that_leaves_the_folder_or_is_not_plain_names_is_404(
    factory_home,
    library_api,
    page,
    encoded,
    decoded,
):
    assert factory_home.database.is_file()
    # Real images wherever joining the path onto the project folder would
    # land: two folders up, in another project, one folder up for a backslash
    # read as a separator, and at a name cut at its NUL.
    (factory_home.home / "cowork.png").write_bytes(PNG)
    sibling = factory_home.home / "library" / "beta" / "images"
    sibling.mkdir(parents=True)
    (sibling / "x.png").write_bytes(PNG)
    (factory_home.home / "library" / "other.png").write_bytes(PNG)
    _put(factory_home=factory_home, path="a", data=PNG)
    if sys.platform != "win32":
        # On POSIX a backslash and a drive are part of one name, so a join
        # reads these from the project folder itself.
        for name in ("..\\other.png", "C:\\x.png", "\\\\server\\share\\x.png"):
            _put(factory_home=factory_home, path=name, data=PNG)

    response = _get(library_api=library_api, page_id=page, path=encoded)

    _assert_not_found(response)
    assert b"SQLite format" not in response.content


def test_an_absolute_path_to_a_real_image_is_404(
    factory_home, library_api, page, tmp_path
):
    image = tmp_path / "abs.png"
    image.write_bytes(PNG)

    _assert_not_found(
        _get(library_api=library_api, page_id=page, path=image.as_posix())
    )


@POSIX_ONLY
def test_a_link_inside_the_folder_is_404_wherever_it_points(
    factory_home, library_api, page, tmp_path
):
    images = _folder(factory_home=factory_home) / "images"
    _put(factory_home=factory_home, path="images/ci-trace.png", data=PNG)
    outside = tmp_path / "outside.png"
    outside.write_bytes(PNG)
    (images / "outside.png").symlink_to(outside)
    (images / "alias.png").symlink_to("ci-trace.png")
    linked_folder = tmp_path / "outside-folder"
    linked_folder.mkdir()
    (linked_folder / "ci-trace.png").write_bytes(PNG)
    (_folder(factory_home=factory_home) / "linked").symlink_to(
        linked_folder, target_is_directory=True
    )

    assert (
        _get(
            library_api=library_api, page_id=page, path="images/ci-trace.png"
        ).status_code
        == 200
    )
    for path in ("images/outside.png", "images/alias.png", "linked/ci-trace.png"):
        _assert_not_found(_get(library_api=library_api, page_id=page, path=path))


@POSIX_ONLY
def test_a_link_asked_for_in_another_case_is_404(
    factory_home, library_api, page, tmp_path
):
    """The volume's own spelling widens the names a request may use, never the
    files: on a case-insensitive volume each of these finds the link itself."""
    images = _folder(factory_home=factory_home) / "images"
    _put(factory_home=factory_home, path="images/ci-trace.png", data=PNG)
    outside = tmp_path / "outside.png"
    outside.write_bytes(PNG)
    (images / "outside.png").symlink_to(outside)
    (images / "alias.png").symlink_to("ci-trace.png")
    linked_folder = tmp_path / "outside-folder"
    linked_folder.mkdir()
    (linked_folder / "ci-trace.png").write_bytes(PNG)
    (_folder(factory_home=factory_home) / "linked").symlink_to(
        linked_folder, target_is_directory=True
    )

    for path in ("images/Outside.PNG", "images/ALIAS.png", "Linked/ci-trace.png"):
        _assert_not_found(_get(library_api=library_api, page_id=page, path=path))


def _volume_opens(*, folder, written, asked):
    """Whether the volume opens a file written as *written* by the name *asked*."""
    probe = folder / written
    probe.write_bytes(b"")
    try:
        return (folder / asked).exists()
    finally:
        probe.unlink()


#: A name on disk, the spelling a page asks for, and two probe names that show
#: whether the volume opens a file by that other spelling. APFS keeps a name
#: as it was written, often NFD, and opens it by its NFC spelling too. The
#: escapes keep apart two spellings of ``é`` that look the same.
SPELLINGS = [
    pytest.param(
        "cafe\u0301.png",
        "caf%C3%A9.png",
        ("probe-e\u0301", "probe-\u00e9"),
        id="nfd-on-disk-asked-in-nfc",
    ),
    pytest.param(
        "ci-trace.png", "CI-Trace.PNG", ("CaseProbe", "caseprobe"), id="another-case"
    ),
]


@pytest.mark.parametrize(("on_disk", "asked", "probe"), SPELLINGS)
def test_a_spelling_the_volume_opens_is_served(
    factory_home, library_api, page, on_disk, asked, probe
):
    images = _put(factory_home=factory_home, path=f"images/{on_disk}", data=PNG).parent
    if not _volume_opens(folder=images, written=probe[0], asked=probe[1]):
        pytest.skip("this volume keeps the two spellings apart")

    response = _get(library_api=library_api, page_id=page, path=f"images/{asked}")

    assert (response.status_code, response.content) == (200, PNG)


@pytest.mark.parametrize(("on_disk", "asked", "probe"), SPELLINGS)
def test_a_spelling_the_volume_keeps_apart_is_404(
    factory_home, library_api, page, on_disk, asked, probe
):
    images = _put(factory_home=factory_home, path=f"images/{on_disk}", data=PNG).parent
    if _volume_opens(folder=images, written=probe[0], asked=probe[1]):
        pytest.skip("this volume opens one spelling by the other")

    _assert_not_found(
        _get(library_api=library_api, page_id=page, path=f"images/{asked}")
    )


@pytest.mark.skipif(sys.platform == "win32", reason="Windows can't create these names")
@pytest.mark.parametrize("name", ["aux.png", "run:42.png", "shot.png."])
def test_a_name_windows_would_rewrite_is_404_on_every_platform(
    factory_home, library_api, page, name
):
    _put(factory_home=factory_home, path=f"images/{name}", data=PNG)

    _assert_not_found(
        _get(library_api=library_api, page_id=page, path=f"images/{name}")
    )


#: Names a Windows volume can't hold. Elsewhere each is a file the folder
#: holds, and on Windows a lookup of one fails with EINVAL.
WINDOWS_INVALID_NAMES = [
    pytest.param("chart*.png", id="asterisk"),
    pytest.param("why?.png", id="question-mark"),
    pytest.param("a<b>.png", id="angle-brackets"),
    pytest.param('say"hi".png', id="double-quote"),
    pytest.param("a|b.png", id="pipe"),
    pytest.param("tab\there.png", id="tab"),
    pytest.param("unit\x1fseparator.png", id="control-character"),
]


@pytest.mark.parametrize("name", WINDOWS_INVALID_NAMES)
def test_a_name_a_windows_volume_cannot_hold_is_404_on_every_platform(
    factory_home, library_api, page, name
):
    if sys.platform != "win32":
        _put(factory_home=factory_home, path=f"images/{name}", data=PNG)

    _assert_not_found(
        _get(library_api=library_api, page_id=page, path=quote(f"images/{name}"))
    )


@POSIX_ONLY
def test_a_hard_link_to_a_file_outside_the_folder_is_404(
    factory_home, library_api, page, tmp_path
):
    outside = tmp_path / "outside.png"
    outside.write_bytes(PNG)
    (_folder(factory_home=factory_home) / "images").mkdir()
    os.link(outside, _folder(factory_home=factory_home) / "images" / "linked.png")

    _assert_not_found(
        _get(library_api=library_api, page_id=page, path="images/linked.png")
    )


@POSIX_ONLY
def test_a_fifo_is_404_at_once_without_waiting_for_a_writer(
    factory_home, library_api, page
):
    (_folder(factory_home=factory_home) / "images").mkdir()
    fifo = _folder(factory_home=factory_home) / "images" / "pipe.png"
    os.mkfifo(fifo)
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            # The walk opens with O_NONBLOCK and refuses what isn't a regular
            # file, so the answer comes without a writer; the timeout turns a
            # read that waits into a failure instead of a hung suite.
            response = pool.submit(
                _get, library_api=library_api, page_id=page, path="images/pipe.png"
            ).result(timeout=10)
        finally:
            # A read that waits on the FIFO goes on once a writer opens it and
            # ends at the writer's close, so the pool's exit can't hang on it.
            # With no reader waiting, the open fails with ENXIO.
            try:
                os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
            except OSError as error:
                if error.errno != errno.ENXIO:
                    raise
    _assert_not_found(response)


@pytest.mark.parametrize("path", ["images", "images/"])
def test_a_folder_is_404(factory_home, library_api, page, path):
    _put(factory_home=factory_home, path="images/ci-trace.png", data=PNG)

    _assert_not_found(_get(library_api=library_api, page_id=page, path=path))


@pytest.mark.parametrize(
    "path", ["images/.x.png", ".hidden/ci-trace.png", "images/.ci-trace.png.tmp"]
)
def test_a_hidden_file_or_folder_is_404_though_it_holds_an_image(
    factory_home, library_api, page, path
):
    _put(factory_home=factory_home, path=path, data=PNG)

    _assert_not_found(_get(library_api=library_api, page_id=page, path=path))


def test_a_pages_markdown_file_is_404_its_own_and_another_pages(
    factory_home, library_api, write_report, page
):
    others = [
        write_report(title="Another report", markdown="<svg/>").page_id,
        # A page's text can start with a GIF's or a WebP's signature.
        write_report(title="A GIF report", markdown="GIF89a starts this page").page_id,
        write_report(
            title="A WebP report", markdown="RIFF1234WEBP starts this one"
        ).page_id,
    ]
    for page_id in (page, *others):
        path = _page_path(factory_home=factory_home, page_id=page_id)
        assert (_folder(factory_home=factory_home) / path).is_file()
        _assert_not_found(_get(library_api=library_api, page_id=page, path=path))


@pytest.mark.parametrize("path", ["images/notes.md", "images/NOTES.MD"])
def test_a_markdown_name_is_404_though_its_bytes_are_an_image(
    factory_home, library_api, page, path
):
    _put(factory_home=factory_home, path=path, data=PNG)

    _assert_not_found(_get(library_api=library_api, page_id=page, path=path))


@pytest.mark.parametrize(
    ("path", "data"),
    [
        pytest.param("images/notes.png", b"just some text\n", id="text-named-png"),
        pytest.param(
            "images/notes.bmp", b"BMW service notes, page two\n", id="text-starting-bm"
        ),
        pytest.param("images/diagram.png", SVG, id="svg-without-the-svg-name"),
        pytest.param("images/diagram.txt", SVG, id="svg-named-txt"),
        pytest.param(
            "images/page.svg",
            b"<html><script>alert(1)</script></html>",
            id="html-named-svg",
        ),
        pytest.param(
            "images/page.svg", b"<!DOCTYPE html><html><svg/></html>", id="html-doctype"
        ),
        pytest.param(
            "images/page.svg",
            b"<SVG xmlns='http://www.w3.org/2000/svg'/>",
            id="uppercase-root",
        ),
        pytest.param("images/page.svg", b"<svgx/>", id="longer-root-name"),
        pytest.param("images/page.svg", b"<svg", id="unfinished-root"),
        pytest.param(
            "images/page.svg", b"text first <svg/>", id="text-before-the-root"
        ),
        pytest.param("images/page.svg", b"<!-- unclosed <svg/>", id="unclosed-comment"),
        pytest.param(
            "images/page.svg",
            b"<?xml-stylesheet href='x.css'?><svg/>",
            id="processing-instruction",
        ),
        pytest.param("images/page.svg", "<svg/>".encode("utf-16"), id="utf-16"),
        pytest.param("images/page.svg", b"<svg>\xff</svg>", id="not-utf-8"),
    ],
)
def test_bytes_that_are_not_an_image_served_here_are_404(
    factory_home, library_api, page, path, data
):
    _put(factory_home=factory_home, path=path, data=data)

    _assert_not_found(_get(library_api=library_api, page_id=page, path=path))


def test_another_owners_page_is_404_though_its_project_folder_holds_the_image(
    factory_home, library_api, write_report, page
):
    theirs = write_report(title="Their report", owner="someone-else").page_id
    _put(factory_home=factory_home, path="images/ci-trace.png", data=PNG)

    assert (
        _get(
            library_api=library_api, page_id=page, path="images/ci-trace.png"
        ).status_code
        == 200
    )
    _assert_not_found(
        _get(library_api=library_api, page_id=theirs, path="images/ci-trace.png")
    )


def test_a_page_in_the_trash_is_404_while_its_file_and_image_stay(
    factory_home, library_api, page
):
    _put(factory_home=factory_home, path="images/ci-trace.png", data=PNG)
    assert (
        _get(
            library_api=library_api, page_id=page, path="images/ci-trace.png"
        ).status_code
        == 200
    )

    library.trash_page(db_uri=factory_home.db_uri, owner_user_id="owner", page_id=page)

    assert (
        _folder(factory_home=factory_home)
        / _page_path(factory_home=factory_home, page_id=page)
    ).is_file()
    _assert_not_found(
        _get(library_api=library_api, page_id=page, path="images/ci-trace.png")
    )


@pytest.mark.parametrize(
    "page_id",
    ["pg_" + "0" * 32, "pg_%C3%A9", "%E2%80%AE"],
    ids=["unknown", "non-ascii", "bidi"],
)
def test_an_unknown_or_non_ascii_page_id_is_404(
    factory_home, library_api, page, page_id
):
    _put(factory_home=factory_home, path="images/ci-trace.png", data=PNG)

    _assert_not_found(
        _get(library_api=library_api, page_id=page_id, path="images/ci-trace.png")
    )


def test_a_missing_project_folder_is_404(factory_home, library_api, page):
    shutil.rmtree(_folder(factory_home=factory_home))

    _assert_not_found(
        _get(library_api=library_api, page_id=page, path="images/ci-trace.png")
    )


@pytest.mark.parametrize(
    ("path", "data"),
    [
        pytest.param(
            "images/huge.png", PNG + bytes(11 * 1024 * 1024 - len(PNG)), id="png"
        ),
        pytest.param("images/huge.png", b"x" * (11 * 1024 * 1024), id="not-an-image"),
        pytest.param(
            "images/huge.svg", b"<svg>" + b" " * (LIBRARY_MAX_FILE_BYTES + 1), id="svg"
        ),
    ],
)
def test_a_file_over_10_mib_is_413_before_its_type_is_checked(
    factory_home, library_api, page, path, data
):
    _put(factory_home=factory_home, path=path, data=data)

    response = _get(library_api=library_api, page_id=page, path=path)

    assert (response.status_code, response.json()) == (413, TOO_LARGE)


def test_a_png_of_exactly_10_mib_is_served(factory_home, library_api, page):
    data = PNG + bytes(LIBRARY_MAX_FILE_BYTES - len(PNG))
    _put(factory_home=factory_home, path="images/limit.png", data=data)

    response = _get(library_api=library_api, page_id=page, path="images/limit.png")

    assert (response.status_code, len(response.content)) == (
        200,
        LIBRARY_MAX_FILE_BYTES,
    )


def test_no_signed_in_owner_is_401(factory_home, library_api, page, monkeypatch):
    _put(factory_home=factory_home, path="images/ci-trace.png", data=PNG)
    monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR)

    response = _get(library_api=library_api, page_id=page, path="images/ci-trace.png")

    assert (response.status_code, response.json()) == (
        401,
        {"detail": "signed_in_account_required"},
    )


def test_an_image_read_keeps_no_outside_edit_of_the_page_file(
    factory_home, library_api, page
):
    """The read selects only the page row, so an outside edit waiting in the
    page's file stays unkept until something that checks the file runs."""
    _put(factory_home=factory_home, path="images/ci-trace.png", data=PNG)
    page_file = _folder(factory_home=factory_home) / _page_path(
        factory_home=factory_home, page_id=page
    )
    page_file.write_bytes(b"edited outside Cowork")
    events = factory_home.rows(sql="SELECT count(*) FROM factory_events")

    for _ in range(2):
        assert (
            _get(
                library_api=library_api, page_id=page, path="images/ci-trace.png"
            ).status_code
            == 200
        )

    assert _versions(factory_home=factory_home, page_id=page) == [(1, "session")]
    assert factory_home.rows(sql="SELECT count(*) FROM factory_events") == events
    assert page_file.read_bytes() == b"edited outside Cowork"
    # The versions list checks the file, so the edit was there to keep.
    listed = library_api.get(f"{PAGES}/{page}/versions").json()["versions"]
    assert [(version["version"], version["actor"]["kind"]) for version in listed] == [
        (2, "external"),
        (1, "session"),
    ]


def _failing(*, code):
    def fail(*_, **__):
        raise OSError(code, os.strerror(code))

    return fail


#: The file calls on the way to an image, each patched in the module that
#: calls it: the project folder's open, and the walk's scan, open and read.
PROJECT_FOLDER_OPEN = pytest.param(
    library, "named_folder", id="project-folder-open"
)
WALK_SCAN = pytest.param(artifact_files, "dir_scandir", id="walk-scan")
WALK_OPEN = pytest.param(artifact_files, "dir_open", id="walk-open")
WALK_READ = pytest.param(artifact_files, "read_bounded", id="walk-read")


@pytest.mark.parametrize(
    ("module", "call"), [PROJECT_FOLDER_OPEN, WALK_SCAN, WALK_OPEN, WALK_READ]
)
@pytest.mark.parametrize("code", [errno.EIO, errno.EMFILE], ids=["EIO", "EMFILE"])
def test_a_read_that_fails_for_another_reason_than_absence_raises_and_is_never_404(
    factory_home,
    library_api,
    page,
    monkeypatch,
    module,
    call,
    code,
):
    _put(factory_home=factory_home, path="images/ci-trace.png", data=PNG)
    monkeypatch.setattr(module, call, _failing(code=code))

    with pytest.raises(OSError) as raised:
        _get(library_api=library_api, page_id=page, path="images/ci-trace.png")

    assert raised.value.errno == code


@pytest.mark.parametrize(
    ("module", "call"), [PROJECT_FOLDER_OPEN, WALK_SCAN, WALK_OPEN]
)
@pytest.mark.parametrize(
    "code",
    [errno.ENOENT, errno.ENOTDIR, errno.ELOOP],
    ids=["ENOENT", "ENOTDIR", "ELOOP"],
)
def test_a_read_that_finds_nothing_there_is_404(
    factory_home, library_api, page, monkeypatch, module, call, code
):
    _put(factory_home=factory_home, path="images/ci-trace.png", data=PNG)
    monkeypatch.setattr(module, call, _failing(code=code))

    _assert_not_found(
        _get(library_api=library_api, page_id=page, path="images/ci-trace.png")
    )


@pytest.mark.parametrize(("module", "call"), [WALK_SCAN, WALK_OPEN])
@pytest.mark.parametrize(
    "code",
    [errno.EACCES, errno.EPERM, errno.ENXIO, errno.EOPNOTSUPP, errno.ENAMETOOLONG],
    ids=["EACCES", "EPERM", "ENXIO", "EOPNOTSUPP", "ENAMETOOLONG"],
)
def test_an_entry_in_the_folder_with_nothing_to_serve_is_404(
    factory_home, library_api, page, monkeypatch, module, call, code
):
    """A file the sidecar may not read, a socket or a device, or a name too
    long to exist: the folder holds no image at that path."""
    _put(factory_home=factory_home, path="images/ci-trace.png", data=PNG)
    monkeypatch.setattr(module, call, _failing(code=code))

    _assert_not_found(
        _get(library_api=library_api, page_id=page, path="images/ci-trace.png")
    )


def test_a_home_relative_library_directory_serves_from_the_expanded_folder(
    factory_home,
    library_api,
    write_report,
    monkeypatch,
    tmp_path,
):
    user_home = tmp_path / "user"
    user_home.mkdir()
    monkeypatch.setenv("HOME", str(user_home))
    monkeypatch.setenv("USERPROFILE", str(user_home))
    get_app_settings.cache_clear()
    monkeypatch.setenv("COWORK_LIBRARY_DIR", "~/Factory Library")
    get_app_settings.cache_clear()
    page_id = write_report().page_id
    folder = user_home / "Factory Library" / "alpha"
    assert (folder / _page_path(factory_home=factory_home, page_id=page_id)).is_file()
    (folder / "images").mkdir()
    (folder / "images" / "ci-trace.png").write_bytes(PNG)

    response = _get(
        library_api=library_api, page_id=page_id, path="images/ci-trace.png"
    )

    assert (response.status_code, response.content) == (200, PNG)
    assert not (factory_home.home / "library").exists()
