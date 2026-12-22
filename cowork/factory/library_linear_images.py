"""Project a Library page's displayed images into a private Linear document."""

import json
import posixpath
import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher
from hashlib import sha256
from html.parser import HTMLParser
from http.client import HTTPSConnection, HTTPException
from tempfile import SpooledTemporaryFile
from typing import BinaryIO, Self
from urllib.parse import quote, urlsplit

from markdown_it import MarkdownIt
from markdown_it.rules_inline.image import image as parse_image
from markdown_it.rules_inline.state_inline import StateInline
from markdown_it.token import Token
from pydantic import BaseModel

from cowork.factory.contract import LIBRARY_MAX_FILE_BYTES
from cowork.factory.library import LibraryError
from cowork.factory.library_files import read_page_image
from cowork.factory.library_links import relative_file_path
from cowork.factory.linear_contracts import LinearRefusal
from cowork.factory.linear_documents import DocumentProvider


def _asset_url(*, href: str) -> bool:
    try:
        parsed = urlsplit(href)
    except ValueError:
        return False
    return (parsed.scheme == "https" and parsed.netloc == "uploads.linear.app" and len(parsed.path) > 1
            and not any(char.isspace() or char in "<>\\\"'" for char in href))


def _image_span(state: StateInline, silent: bool) -> bool:
    """Record CommonMark's exact source span, including inline, shortcut and full reference forms."""
    start = state.pos
    accepted = parse_image(state, silent)
    if accepted and not silent:
        state.tokens[-1].meta["span"] = start, state.pos
    return accepted


def _alt(*, tokens: list[Token]) -> str:
    return "".join(
        _alt(tokens=t.children) if t.children else
        t.content if t.type in {"text", "code_inline", "text_special"} else
        " " if t.type in {"softbreak", "hardbreak"} else ""
        for t in tokens
    )


def _escape_text(*, text: str) -> str:
    # Keep the alt text inert even when it contains Markdown/HTML of its own.
    return re.sub(r"([\\`*_{}\[\]()<>!#|~&])", r"\\\1", text)


@dataclass(frozen=True)
class ImageUse:
    start: int
    end: int
    href: str
    alt: str
    title: str

    def markdown(self, *, href: str) -> str:
        title = self.title.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")
        suffix = f' "{title}"' if title else ""
        return f"![{self.alt}](<{href}>{suffix})"


class _MediaTags(HTMLParser):
    def handle_starttag(self, tag, attrs):
        if tag in {"img", "video", "audio", "source", "picture", "image", "iframe", "embed", "object", "svg"}:
            raise LinearRefusal("unsupported_image")


@dataclass
class _Document:
    body: str
    images: list[ImageUse]
    # Drop definitions used only as images. Linear receives inline image URLs. Ordinary links retain their definitions.
    definitions: list[tuple[int, int]]


def _parse(*, body: str, outbound: bool) -> _Document:
    if "![" not in body and (not outbound or "<" not in body):
        return _Document(body, [], [])
    parser = MarkdownIt("commonmark", {"store_labels": True}).enable("table")
    # Recognize even a disabled scheme as an image so it is refused at the Library boundary.
    parser.validateLink = lambda _href: True
    parser.inline.ruler.at("image", _image_span)
    env = {}
    blocks = parser.parse(body, env)
    # CommonMark splits at LF, CRLF or CR, never at Unicode line/paragraph separators.
    lines = re.findall(r"[^\r\n]*(?:\r\n?|\n|$)", body)[:-1]
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    images = []
    image_labels, link_labels = set(), set()
    cursor = 0
    in_table = False
    table_row = -1
    for block in blocks:
        if block.type == "table_open":
            in_table = True
        elif block.type == "table_close":
            in_table = False
        if outbound and block.type == "html_block":
            _MediaTags().feed(block.content)
            # Markdown inside HTML containers can be parsed differently by the destination.
            if "![" in block.content:
                raise LinearRefusal("unsupported_image")
        if block.type != "inline" or not block.map:
            continue
        tokens = block.children or []
        for token in tokens:
            if token.type == "link_open":
                link_labels.add(token.meta.get("label"))
            elif token.type == "image":
                image_labels.add(token.meta.get("label"))
            elif outbound and token.type == "html_inline":
                _MediaTags().feed(token.content)
        uses = [t for t in tokens if t.type == "image"]
        # Table cells may repeat identical text on one source line. Advance through every cell.
        first, end = block.map
        if not uses and end != first + 1:
            continue
        offsets = []
        for n, line in enumerate(block.content.split("\n"), first):
            if n >= end:
                break
            source = lines[n]
            first_column = max(0, cursor - starts[n])
            if in_table:
                # The table rule strips the backslash before a literal pipe before parsing
                # the cell's inlines. Keep its source coordinates in the unescaped cell.
                if table_row != n:
                    table_row = n
                    stripped = {m.start() for m in re.finditer(r"\\(?=\|)", source)}
                    raw_columns = [i for i in range(len(source)) if i not in stripped]
                    table_text = "".join(source[i] for i in raw_columns)
                    raw_columns.append(len(source))
                first_column = bisect_right(raw_columns, first_column - 1)
                column = table_text.find(line, first_column)
            else:
                column = source.find(line, first_column)
            if column < 0:
                if uses:
                    raise LinearRefusal("unsupported_image")
                break
            offset = starts[n] + column
            offsets.append(offset)
            cursor = starts[n] + raw_columns[column + len(line)] if in_table else offset + len(line)
        if not uses:
            continue
        inline_starts = [0, *(match.end() for match in re.finditer("\n", block.content))]
        if len(offsets) != len(inline_starts):
            raise LinearRefusal("unsupported_image")
        for token in uses:
            a, b = token.meta["span"]
            first_line = bisect_right(inline_starts, a) - 1
            last_line = bisect_right(inline_starts, b - 1) - 1
            start = offsets[first_line] + a - inline_starts[first_line]
            finish = offsets[last_line] + b - inline_starts[last_line]
            if in_table:
                start = starts[first] + raw_columns[start - starts[first]]
                finish = starts[first] + raw_columns[finish - starts[first]]
            images.append(ImageUse(start, finish, str(token.attrs["src"]), _escape_text(text=_alt(tokens=token.children or [])),
                                   str(token.attrs.get("title", ""))))
    definitions = []
    for label in image_labels - link_labels:
        if label is not None:
            first, end = env["references"][label]["map"]
            definitions.append((starts[first], starts[end]))
    return _Document(body=body, images=images, definitions=definitions)


def _replace(*, body: str, patches: list[tuple[int, int, str]]) -> str:
    pieces = []
    end = 0
    for a, b, text in sorted(patches):
        if a < end:
            raise LinearRefusal("unsupported_image")
        pieces.extend((body[end:a], text))
        end = b
    pieces.append(body[end:])
    return "".join(pieces)


def _path(*, image: ImageUse, page_path: str) -> str | None:
    href = re.split(r"[?#]", image.href, maxsplit=1)[0]
    if href.lower().startswith("https:"):
        return None
    path = relative_file_path(source=page_path, href=href)
    if not path or path == page_path:
        raise LinearRefusal("unsupported_image")
    return path


def _relative(*, path: str, page_path: str) -> str:
    return quote(posixpath.relpath(path, posixpath.dirname(page_path) or "."), safe="/-._~")


def _render_use(*, image: ImageUse, page_path: str, urls: dict[str, str]) -> str:
    path = _path(image=image, page_path=page_path)
    if path is not None:
        return image.markdown(href=urls.get(path) or _relative(path=path, page_path=page_path))
    return image.markdown(href=image.href) if _asset_url(href=image.href) else image.alt


def _outbound(*, doc: _Document, page_path: str, urls: dict[str, str]) -> str:
    patches = [(a, b, "") for a, b in doc.definitions]
    patches.extend((i.start, i.end, _render_use(image=i, page_path=page_path, urls=urls)) for i in doc.images)
    return _replace(body=doc.body, patches=patches)


@dataclass(frozen=True)
class _File:
    key: str
    media_type: str
    start: int
    size: int


@dataclass
class PreparedImages:
    document: _Document
    page_path: str
    files: dict[str, _File]
    content: BinaryIO

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info) -> None:
        self.content.close()

    @property
    def paths(self) -> list[str]:
        return list(self.files)

    @property
    def image_count(self) -> int:
        return len(self.files)

    @property
    def digest(self) -> str:
        # Covers the approved body (including every external reference) and the exact local bytes.
        selected = {p: f.key for p, f in self.files.items()}
        snapshot = json.dumps([self.document.body, self.page_path, selected], sort_keys=True)
        return sha256(snapshot.encode()).hexdigest()

    def project(self, *, receipts: dict[str, str], upload: Callable[..., str],
                remember: Callable[[str, str], None]) -> str:
        urls = {}
        for path, file in self.files.items():
            key = file.key
            url = receipts.get(key)
            if url is None:
                self.content.seek(file.start)
                url = upload(name=posixpath.basename(path), media_type=file.media_type, data=self.content.read(file.size))
            if not _asset_url(href=url):
                raise LinearRefusal("image_upload_failed")
            if key not in receipts:
                remember(key, url)
            urls[path] = url
        return _outbound(doc=self.document, page_path=self.page_path, urls=urls)


def prepare_images(*, db_uri: str, owner_user_id: str, page_id: str, page_path: str, markdown: str) -> PreparedImages:
    """Read through the page-file guard once per resolved path, before any upload. Recompute at approval."""
    doc = _parse(body=markdown, outbound=True)
    if doc.images:
        # An omitted, empty caption can join the surrounding punctuation into a new image.
        # Verify what the receiver will parse, before writing any image to Linear.
        placeholders = {path: "https://uploads.linear.app/preview" for image in doc.images
                        if (path := _path(image=image, page_path=page_path)) is not None}
        projected = _outbound(doc=doc, page_path=page_path, urls=placeholders)
        if any(not _asset_url(href=i.href) for i in _parse(body=projected, outbound=True).images):
            raise LinearRefusal("unsupported_image")
    files = {}
    # Freeze the approved bytes together. Large pages spill to a private temporary file.
    content = SpooledTemporaryFile(max_size=LIBRARY_MAX_FILE_BYTES, mode="w+b")
    try:
        for image in doc.images:
            path = _path(image=image, page_path=page_path)
            if path is None or path in files:
                continue
            try:
                file = read_page_image(db_uri=db_uri, owner_user_id=owner_user_id, page_id=page_id, path=path)
            except LibraryError as exc:
                raise LinearRefusal("image_unavailable") from exc
            key = f"{sha256(file.data).hexdigest()}:{path}"
            files[path] = _File(key, file.media_type, content.tell(), len(file.data))
            content.write(file.data)
    except BaseException:
        content.close()
        raise
    return PreparedImages(doc, page_path, files, content)


def local_image_comparison(*, markdown: str, page_path: str) -> str:
    """Canonicalize displayed images only; compare round trips without opening files or fetching URLs."""
    return _outbound(doc=_parse(body=markdown, outbound=False), page_path=page_path, urls={})


def _restore_alt(*, local: str, remote: str, page_path: str) -> str:
    doc = _parse(body=local, outbound=False)
    canonical = _outbound(doc=doc, page_path=page_path, urls={})
    if canonical == remote:
        return local
    external = {i for i in doc.images if i.href.lower().startswith("https:") and not _asset_url(href=i.href)}
    if not external:
        return remote
    # Find the original captions in unchanged lines. Within a single edited line, restore
    # only captions with a unique match and unchanged neighboring text on at least one side.
    old, new = canonical.splitlines(keepends=True), remote.splitlines(keepends=True)
    old_counts, new_counts = Counter(old), Counter(new)
    line_map = {}
    for action, a, b, c, d in SequenceMatcher(None, old, new).get_opcodes():
        if action == "equal":
            for n in range(b-a):
                if old_counts[old[a+n]] == new_counts[new[c+n]] == 1:
                    line_map[a+n] = c+n
        elif action == "replace" and b == a + 1 and d == c + 1 and old_counts[old[a]] == new_counts[new[c]] == 1:
            line_map[a] = c
    starts = [0, *(match.end() for match in re.finditer("\n", canonical))]
    patches = [(i.start, i.end, _render_use(image=i, page_path=page_path, urls={}), i) for i in doc.images]
    patches.extend((a, b, "", None) for a, b in doc.definitions)
    shift = 0
    restores = {}
    for a, b, replacement, image in sorted(patches, key=lambda p: p[0]):
        pos = a + shift
        shift += len(replacement) - (b - a)
        if image not in external or not replacement or "\n" in replacement:
            continue
        line = bisect_right(starts, pos) - 1
        if line not in line_map:
            continue
        column = pos - starts[line]
        target = line_map[line]
        if old[line] != new[target]:
            if new[target].count(replacement) != 1 or old[line].count(replacement) != 1:
                continue
            new_column = new[target].index(replacement)
            if (new[target][:new_column] != old[line][:column]
                    and new[target][new_column + len(replacement):] != old[line][column + len(replacement):]):
                continue
            column = new_column
        restores.setdefault(target, []).append((column, column + len(replacement), image.markdown(href=image.href)))
    for line, edits in restores.items():
        new[line] = _replace(body=new[line], patches=edits)
    return "".join(new)


def restore_images(*, markdown: str, receipts: dict[str, str], page_path: str, base_markdown: str | None = None) -> str:
    """Map uploaded assets to local image paths. Keep every edit outside a known image intact."""
    doc = _parse(body=markdown, outbound=False)
    paths = {url: key.partition(":")[2] for key, url in receipts.items()}
    patches = [(a, b, "") for a, b in doc.definitions] if doc.images else []
    for image in doc.images:
        path = paths.get(image.href)
        if path:
            rendered = image.markdown(href=_relative(path=path, page_path=page_path))
        elif image.href.lower().startswith("https:"):
            rendered = image.markdown(href=image.href)
        else:
            # A collaborator can edit a document in Linear. A path they type may never
            # cause a reader or a later save to read an unapproved file on this laptop.
            rendered = image.alt
        patches.append((image.start, image.end, rendered))
    restored = _replace(body=markdown, patches=patches)
    if base_markdown is not None:
        restored = _restore_alt(local=base_markdown, remote=restored, page_path=page_path)
    allowed = set(paths.values())
    for image in _parse(body=restored, outbound=False).images:
        path = _path(image=image, page_path=page_path)
        if path is not None and path not in allowed:
            raise LinearRefusal("unsupported_image")
    return restored


class _UploadHeader(BaseModel):
    key: str
    value: str


class _SignedUpload(BaseModel):
    uploadUrl: str
    assetUrl: str
    headers: list[_UploadHeader]


def upload_image(*, provider: DocumentProvider, name: str, media_type: str, data: bytes) -> str:
    """Request a private asset through the pinned connector, then PUT using only the storage headers."""
    reply = provider._mutate(
        """mutation FactoryLibraryImage($type: String!, $name: String!, $size: Int!) {
             fileUpload(contentType: $type, filename: $name, size: $size) {
               success uploadFile { uploadUrl assetUrl headers { key value } }
             }
           }""", "fileUpload", type=media_type, name=name, size=len(data),
    )
    try:
        signed = _SignedUpload.model_validate(reply.get("uploadFile"))
        url = urlsplit(signed.uploadUrl)
        if url.scheme != "https" or not url.hostname or url.username is not None or url.fragment or not _asset_url(href=signed.assetUrl):
            raise ValueError("invalid upload URL")
        headers = {"Content-Type": media_type, "Cache-Control": "public, max-age=31536000"}
        headers.update((h.key, h.value) for h in signed.headers)
        # A one-shot connection neither follows redirects nor logs signed query parameters.
        client = HTTPSConnection(url.hostname, port=url.port, timeout=30)
        try:
            target = url.path + ("?" + url.query if url.query else "")
            client.request("PUT", target, body=data, headers=headers)
            with client.getresponse() as result:
                if not 200 <= result.status < 300:
                    raise LinearRefusal("image_upload_failed")
        finally:
            client.close()
    except (HTTPException, OSError, ValueError):
        # A signed upload URL is a credential; never propagate it in an exception or log.
        raise LinearRefusal("image_upload_failed") from None
    return signed.assetUrl
