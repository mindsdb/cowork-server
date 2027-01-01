"""Project a Library page's displayed images into a private Linear document, and Linear's text back into the page."""

import json
import posixpath
import re
from bisect import bisect_left
from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import takewhile
from tempfile import SpooledTemporaryFile
from typing import BinaryIO, Self
from urllib.parse import quote, urlsplit

import httpx
from pydantic import BaseModel

from cowork.factory.contract import LIBRARY_MAX_FILE_BYTES
from cowork.factory.library import LibraryError
from cowork.factory.library_files import read_page_image
from cowork.factory.library_linear_markdown import (
    CodeUse,
    ImageRefusal,
    ImageUse,
    LinkUse,
    PageMarkdown,
    escape_text,
    is_asset,
    is_external,
    link_markdown,
    parse_page,
    replace_spans,
    shown_text,
)
from cowork.factory.library_links import relative_file_path
from cowork.factory.linear_documents import DocumentProvider
from cowork.factory.linear_provider import LinearRequestRefused

#: The image files a Linear document shows, by Library path. ``None`` is an image Linear shows by its name alone.
ShownImages = dict[str, str | None]
#: Stands in ``ShownImages`` for every image whose address Linear can't take, such as one on this computer.
UNSUPPORTED = ""


def receipt_key(*, digest: str, path: str) -> str:
    """The key under which a page keeps the Linear address of one image file's exact bytes."""
    return f"{digest}:{path}"


def _path(*, image: ImageUse, page_path: str) -> str | None:
    """The image's file in the project's Library folder, or None for an image on the web."""
    href = re.split(r"[?#]", image.href, maxsplit=1)[0]
    if href.lower().startswith("https:"):
        return None
    path = relative_file_path(source=page_path, href=href)
    if not path or path == page_path:
        raise ImageRefusal("unsupported_image", image=image.href)
    return path


def _linked_path(*, image: ImageUse, page_path: str) -> str | None:
    """As ``_path``, for a page whose text goes to Linear without the images that can't: they are ``UNSUPPORTED``."""
    try:
        return _path(image=image, page_path=page_path)
    except ImageRefusal:
        return UNSUPPORTED


def _relative(*, path: str, page_path: str) -> str:
    return quote(posixpath.relpath(path, posixpath.dirname(page_path) or "."), safe="/-._~")


def _name(*, image: ImageUse, path: str) -> str:
    """The name that stands for an image Linear doesn't have, as a code span can hold it in a table too."""
    name = posixpath.basename(path)
    if path == UNSUPPORTED:
        held = image.href.lower().startswith("data:")
        name = image.text if held else shown_text(text="", href=image.href)
    return " ".join(re.sub(r"[`|]", "_", name).split())[:200] or "image"


def _names(*, page: PageMarkdown, page_path: str) -> dict[int, tuple[str, str]]:
    """The name and path of each image that isn't on the web, by its place in the page.

    Two images never share a name, so a teammate who moves or deletes one leaves no doubt which it was."""
    names: dict[int, tuple[str, str]] = {}
    given: dict[str, str] = {}
    taken: set[str] = set()
    numbers: dict[str, int] = {}
    for image in page.images:
        path = _linked_path(image=image, page_path=page_path)
        if path is None:
            continue
        key = path or image.href
        if key not in given:
            name = first = _name(image=image, path=path)
            while name in taken:
                numbers[first] = numbers.get(first, 1) + 1
                name = f"{first} {numbers[first]}"
            given[key] = name
            taken.add(name)
        names[image.start] = given[key], path
    return names


def _caption(*, image: ImageUse) -> str:
    """The words that stand for an image that may not show. Never empty: a "!" before it would join what follows."""
    return escape_text(text=image.text.strip() or _name(image=image, path=UNSUPPORTED))


@dataclass(frozen=True)
class _Outbound:
    page_path: str
    #: The Linear address of each image file Linear has.
    urls: dict[str, str]
    #: The external images Linear's document already shows as images, such as one a teammate added there.
    shown: frozenset[str] = frozenset()

    @staticmethod
    def _fence(*, page: PageMarkdown) -> str:
        """The shortest run of backticks that pairs with none the page's own text holds."""
        spans = sorted({(use.start, use.end) for use in [*page.codes, *page.images]})
        loose, end = [], 0
        for a, b in spans:
            loose.append(page.body[end:max(a, end)])
            end = max(end, b)
        runs = {len(run) for run in re.findall("`+", " ".join([*loose, page.body[end:]]))}
        return "`" * next(size for size in range(1, len(runs) + 2) if size not in runs)

    def _render(self, *, page: PageMarkdown, image: ImageUse, fence: str, name: str) -> str:
        path = _linked_path(image=image, page_path=self.page_path)
        if path is not None:
            url = self.urls.get(path)
            if url:
                return image.markdown(href=url)
            before = " " if page.body.endswith("`", 0, image.start) else ""
            after = " " if page.body.startswith(("`", "!["), image.end) else ""
            return f"{before}{fence}{name}{fence}{after}"
        if not is_external(href=image.href) or image.href in self.shown:
            return image.markdown(href=image.href)
        # Linear would fetch an external image. A link keeps its address without that, and a link can't hold a link.
        text = escape_text(text=shown_text(text=image.text, href=image.href))
        if image.link is not None:
            return text
        # A link right after a "!" would read as an image.
        before = " " if page.body.endswith("!", 0, image.start) else ""
        return before + link_markdown(text=text, href=image.href)

    def project(self, *, page: PageMarkdown) -> str:
        fence, names = self._fence(page=page), _names(page=page, page_path=self.page_path)
        patches = [(a, b, "") for a, b in page.definitions]
        for image in page.images:
            name, _ = names.get(image.start, ("", ""))
            patches.append((image.start, image.end, self._render(page=page, image=image, fence=fence, name=name)))
        return replace_spans(body=page.body, patches=patches)


@dataclass(frozen=True)
class _File:
    key: str
    media_type: str
    start: int
    size: int


@dataclass(frozen=True)
class Projection:
    """The text for Linear with the images it will show, and the first image that couldn't go."""

    body: str
    images: ShownImages
    problem: ImageRefusal | None = None


@dataclass
class PreparedImages:
    page: PageMarkdown
    page_path: str
    files: dict[str, _File]
    missing: list[str]
    #: The first image whose address Linear can't take.
    unsupported: ImageRefusal | None
    content: BinaryIO

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc_info) -> None:
        self.content.close()

    @property
    def paths(self) -> list[str]:
        return list(self.files)

    @property
    def digest(self) -> str:
        # Covers the approved body (including every external reference) and the exact local bytes.
        selected = {p: f.key for p, f in self.files.items()}
        snapshot = json.dumps([self.page.body, self.page_path, selected], sort_keys=True)
        return sha256(snapshot.encode()).hexdigest()

    def project(self, *, receipts: dict[str, str], upload: Callable[..., str], remember: Callable[[str, str], None],
                shown: frozenset[str] = frozenset(), sent: ShownImages | None = None) -> Projection:
        """Upload each image Linear lacks and write the text with their addresses.

        ``sent`` is what a linked document already shows. With it, an image that can't go keeps the picture Linear
        has, else its name, and the text still goes. Without it, the approval named every image, so one refuses all."""
        urls: dict[str, str] = {}
        images: ShownImages = {UNSUPPORTED: None} if self.unsupported else {}
        problem = self.unsupported
        for path in [*self.files, *self.missing]:
            try:
                urls[path], images[path] = self._url(path=path, receipts=receipts, upload=upload, remember=remember)
            except ImageRefusal as refusal:
                if sent is None:
                    raise
                problem = problem or refusal
                images[path] = kept = sent.get(path)
                if kept is not None:
                    urls[path] = receipts[receipt_key(digest=kept, path=path)]
        return Projection(_Outbound(self.page_path, urls, shown).project(page=self.page), images, problem)

    def _url(self, *, path: str, receipts: dict[str, str], upload: Callable[..., str],
             remember: Callable[[str, str], None]) -> tuple[str, str]:
        file = self.files.get(path)
        if file is None:
            raise ImageRefusal("image_unavailable", image=path)
        url = receipts.get(file.key)
        if url is None:
            self.content.seek(file.start)
            url = upload(path=path, media_type=file.media_type, data=self.content.read(file.size))
            remember(file.key, url)
        return url, file.key.partition(":")[0]


def prepare_images(*, db_uri: str, owner_user_id: str, page_id: str, page_path: str, markdown: str,
                   approved: bool = True) -> PreparedImages:
    """Read through the page-file guard once per resolved path, before any upload. Recompute at approval.

    An approval names every image, so one that can't go refuses it. A linked page's text goes without the image."""
    page = (parse_page(body=markdown, outbound=True) if "![" in markdown or "<" in markdown
            else PageMarkdown(body=markdown))
    paths: list[str] = []
    unsupported: ImageRefusal | None = None
    for image in page.images:
        try:
            path = _path(image=image, page_path=page_path)
        except ImageRefusal as refusal:
            if approved:
                raise
            unsupported = unsupported or refusal
        else:
            if path is not None and path not in paths:
                paths.append(path)
    if page.images:
        # A link that follows a "!" reads as an image. Verify what the receiver will parse, before writing any image.
        projected = _Outbound(page_path, dict.fromkeys(paths, "https://uploads.linear.app/preview")).project(page=page)
        for image in parse_page(body=projected, outbound=True).images:
            if not is_asset(href=image.href):
                raise ImageRefusal("unsupported_image", image=image.href)
    files: dict[str, _File] = {}
    missing: list[str] = []
    # Freeze the approved bytes together. Large pages spill to a private temporary file.
    content = SpooledTemporaryFile(max_size=LIBRARY_MAX_FILE_BYTES, mode="w+b")
    try:
        for path in paths:
            try:
                file = read_page_image(db_uri=db_uri, owner_user_id=owner_user_id, page_id=page_id, path=path)
            except (LibraryError, OSError) as error:
                if approved:
                    raise ImageRefusal("image_unavailable", image=path) from error
                missing.append(path)
                continue
            key = receipt_key(digest=sha256(file.data).hexdigest(), path=path)
            files[path] = _File(key, file.media_type, content.tell(), len(file.data))
            content.write(file.data)
    except BaseException:
        content.close()
        raise
    return PreparedImages(page, page_path, files, missing, unsupported, content)


def replaced_images(*, db_uri: str, owner_user_id: str, page_id: str, sent: ShownImages) -> bool:
    """Whether a file the document shows holds other bytes now.

    A file that can't be read raises, since the page shows an image Linear can't get. The others go first."""
    problem: ImageRefusal | None = None
    for path, digest in sent.items():
        if path == UNSUPPORTED:
            continue
        try:
            file = read_page_image(db_uri=db_uri, owner_user_id=owner_user_id, page_id=page_id, path=path)
        except (LibraryError, OSError):
            problem = problem or ImageRefusal("image_unavailable", image=path)
            continue
        if sha256(file.data).hexdigest() != digest:
            return True
    if problem is not None:
        raise problem
    return False


@dataclass(frozen=True)
class _Twin:
    """One place in the sent text that reads as a link or a name, and the image it stands for, if it does."""

    text: str
    use: ImageUse | LinkUse | CodeUse
    source: str | None = None

    @property
    def image(self) -> ImageUse | None:
        return self.use if isinstance(self.use, ImageUse) else None


type _Key = tuple[str, str]


def _image_source(*, page: PageMarkdown, image: ImageUse) -> str:
    source = page.body[image.start:image.end]
    return image.markdown(href=image.href) if image.reference or "\n" in source else source


def _link_source(*, page: PageMarkdown, link: LinkUse) -> str:
    inside = [image for image in page.images if image.link == link.start]
    label = replace_spans(body=page.body[:link.label_end], patches=[
        (image.start, image.end, _image_source(page=page, image=image)) for image in inside])[link.start + 1:]
    return link_markdown(text=label, href=link.href, title=link.title)


#: Enough words on each side to tell two places apart, so a very long line stays quick to compare.
_WORDS_AROUND = 20


class _Surroundings:
    """The words around a link or name on its line, which stay the same when Linear writes the line its own way."""

    def __init__(self, *, page: PageMarkdown, names: dict[int, str]) -> None:
        """``names`` are those of the images that Linear shows by name."""
        # A link's label is read word by word, since it can hold an image. Its address isn't.
        marks = [(link.label_end, link.end, "") for link in page.links]
        marks.extend((code.start, code.end, code.text) for code in page.codes)
        for image in page.images:
            text = shown_text(text=image.text, href=image.href) if is_external(href=image.href) else image.text
            marks.append((image.start, image.end, names.get(image.start, text)))
        self.starts: list[int] = []
        self.words: list[str] = []
        done = 0
        for start, end, text in [*sorted(marks), (len(page.body), len(page.body), "")]:
            if start < done:
                continue
            for word in re.finditer(r"[^\W_]+|\n", page.body[done:start]):
                self._add(done + word.start(), word.group())
            for word in re.findall(r"[^\W_]+", text):
                self._add(start, word)
            done = end

    def _add(self, start: int, word: str) -> None:
        self.starts.append(start)
        self.words.append(word)

    def around(self, use: ImageUse | LinkUse | CodeUse) -> tuple[tuple[str, ...], tuple[str, ...]]:
        first, last = bisect_left(self.starts, use.start), bisect_left(self.starts, use.end)
        before = self.words[max(0, first - _WORDS_AROUND):first][::-1]
        after = self.words[last:last + _WORDS_AROUND]
        return tuple(takewhile(lambda word: word != "\n", before)), tuple(takewhile(lambda word: word != "\n", after))


def _twins(*, page: PageMarkdown, names: dict[int, str]) -> dict[_Key, list[_Twin]]:
    """Every link and code span of the text as Linear got it, in order, by what a reader sees there."""
    badges = {image.link for image in page.images if image.link is not None and is_external(href=image.href)}
    placed: list[tuple[_Key, _Twin]] = []
    for image in page.images:
        if image.link in badges:
            continue
        source = _image_source(page=page, image=image)
        if is_external(href=image.href):
            placed.append((("link", image.href), _Twin(shown_text(text=image.text, href=image.href), image, source)))
        elif image.start in names:
            placed.append((("code", names[image.start]), _Twin(names[image.start], image, source)))
    for link in page.links:
        source = _link_source(page=page, link=link) if link.start in badges else None
        placed.append((("link", link.href), _Twin(link.text, link, source)))
    placed.extend((("code", code.text), _Twin(code.text, code)) for code in page.codes)
    twins: dict[_Key, list[_Twin]] = {}
    for key, twin in sorted(placed, key=lambda item: item[1].use.start):
        twins.setdefault(key, []).append(twin)
    return {key: found for key, found in twins.items() if any(twin.source for twin in found)}


type _Match = tuple[LinkUse | CodeUse, str]


def _matches(*, now: _Surroundings, sent: _Surroundings, marks: list[LinkUse | CodeUse], twins: list[_Twin],
             key: _Key) -> tuple[list[_Match], list[_Match]]:
    """The marks that stand for an image, each with that image's source. The second list holds the marks that may
    stand for one, when the text no longer tells an image from an ordinary link or name."""
    found: list[_Match] = []
    unclear: list[_Match] = []
    free, others = list(twins), []
    for text in dict.fromkeys(mark.text for mark in marks):
        alike = [mark for mark in marks if mark.text == text]
        same = [twin for twin in twins if twin.text == text]
        if not same:
            others.extend(alike)
            continue
        free = [twin for twin in free if twin.text != text]
        # A teammate can move the text, or write the same name or link again. The words around it tell which is which.
        places: dict[tuple, tuple[list[LinkUse | CodeUse], list[_Twin]]] = {}
        for mark in alike:
            places.setdefault(now.around(mark), ([], []))[0].append(mark)
        for twin in same:
            places.setdefault(sent.around(twin.use), ([], []))[1].append(twin)
        alike, same = [], []
        for here, were in places.values():
            if len(here) == len(were):
                found.extend((mark, twin.source) for mark, twin in zip(here, were) if twin.source is not None)
            else:
                alike.extend(here)
                same.extend(were)
        alike.sort(key=lambda mark: mark.start)
        same.sort(key=lambda twin: twin.use.start)
        sources = [twin.source for twin in same if twin.source is not None]
        # They all show one picture, so only a caption depends on the order.
        sure = len(same) == len(sources) and (len(alike) == len(same) or len(alike) < len(same) and len(set(sources)) == 1)
        (found if sure else unclear).extend(zip(alike, sources))
    # Linear writes a bare address as a link to itself.
    others = [mark for mark in others if mark.text != key[1]]
    left = [twin for twin in free if twin.source is not None]
    if others and left:
        # Someone rewrote the text, so only the address still says which image it was.
        guesses = [(mark, twin.image.markdown(href=key[1], text=mark.text) if twin.image else twin.source)
                   for mark, twin in zip(others, left)]
        titles = {twin.image.title if twin.image else None for twin in left}
        sure = len(others) <= len(left) == len(free) and len(titles) == 1 and None not in titles
        (found if sure else unclear).extend(guesses)
    return found, unclear


@dataclass(frozen=True)
class RestoredPage:
    """Linear's text as the page saves it, with the image files it shows."""

    text: str
    images: ShownImages = field(default_factory=dict)
    #: The same text with each link or name that may be one of the page's images as that image, when there is one.
    unplaced: str | None = None


def restore_images(*, markdown: str, receipts: dict[str, str], page_path: str, base_markdown: str = "",
                   sent: ShownImages | None = None) -> RestoredPage:
    """Map uploaded assets to local image paths, and the links and names that stand for the images of
    ``base_markdown`` back to those images. Keep every other edit intact."""
    if "![" not in markdown and "![" not in base_markdown:
        return RestoredPage(markdown)
    sent = sent or {}
    page = parse_page(body=markdown, outbound=False)
    known = {url: key.partition(":") for key, url in receipts.items()}
    pictured = {path for path, digest in sent.items() if digest}
    pictured.update(known[image.href][2] for image in page.images if image.href in known)
    pictured.discard(UNSUPPORTED)
    base = parse_page(body=base_markdown, outbound=False) if "![" in base_markdown else PageMarkdown(body=base_markdown)
    # Linear shows the other images as themselves, so no name stands for them.
    names = {at: name for at, (name, path) in _names(page=base, page_path=page_path).items() if path not in pictured}
    twins = _twins(page=base, names=names) if base.images else {}
    now, before = _Surroundings(page=page, names={}), _Surroundings(page=base, names=names)
    # Where Linear shows an external image as one, no link stands for it.
    for image in page.images:
        group = twins.get(("link", image.href), [])
        own = [twin for twin in group if twin.image]
        if own and is_external(href=image.href):
            group.remove(next((twin for twin in own if twin.image.text == image.text), own[0]))
    images: ShownImages = {}
    patches = [(a, b, "") for a, b in page.definitions]
    replaced: list[tuple[int, int]] = []
    guesses: list[tuple[int, int, str]] = []
    marks: dict[_Key, list[LinkUse | CodeUse]] = {}
    for mark in sorted([*page.links, *page.codes], key=lambda mark: mark.start):
        key = ("link", mark.href) if isinstance(mark, LinkUse) else ("code", mark.text)
        if key in twins:
            marks.setdefault(key, []).append(mark)
    # Links first: a name inside a link that stands for an image goes with the link.
    for key, group in sorted(marks.items(), key=lambda item: item[0][0] == "code"):
        group = [mark for mark in group if not any(a <= mark.start < b for a, b in replaced)]
        found, unclear = _matches(now=now, sent=before, marks=group, twins=twins[key], key=key)
        guesses.extend((mark.start, mark.end, source) for mark, source in unclear
                       if not any(a <= mark.start < b for a, b, _ in guesses))
        for mark, source in found:
            patches.append((mark.start, mark.end, source))
            replaced.append((mark.start, mark.end))
    for image in page.images:
        if any(a <= image.start < b for a, b in replaced):
            continue
        digest, _, path = known.get(image.href, ("", "", ""))
        if path:
            images[path] = digest
            rendered = image.markdown(href=_relative(path=path, page_path=page_path))
        elif image.href.lower().startswith("https:"):
            rendered = image.markdown(href=image.href)
        else:
            # A collaborator can edit a document in Linear. A path they type may never
            # cause a reader or a later save to read an unapproved file on this laptop.
            rendered = _caption(image=image)
        patches.append((image.start, image.end, rendered))
    restored = replace_spans(body=markdown, patches=patches)
    # Only the page's own earlier text and the files it sent may name a file here.
    allowed = {path for _, _, path in known.values()} - {UNSUPPORTED}
    own = {image.href for image in base.images}
    allowed.update(path for image in base.images if (path := _linked_path(image=image, page_path=page_path)))
    for image in parse_page(body=restored, outbound=False).images:
        path = _linked_path(image=image, page_path=page_path)
        if path is None:
            continue
        if path not in allowed and not (path == UNSUPPORTED and image.href in own):
            raise ImageRefusal("unsupported_image", image=path or image.href)
        images.setdefault(path, None)
    if not guesses:
        return RestoredPage(restored, images)
    around = [patch for patch in patches if not any(a <= patch[0] < b for a, b, _ in guesses)]
    return RestoredPage(restored, images, replace_spans(body=markdown, patches=[*around, *guesses]))


def plain_addresses(*, markdown: str, page_path: str) -> str:
    """The page with each image's address in place, and each image file by the path an import writes."""
    if "![" not in markdown:
        return markdown
    page = parse_page(body=markdown, outbound=False)
    patches = [(a, b, "") for a, b in page.definitions]
    for image in page.images:
        path = _linked_path(image=image, page_path=page_path)
        href = _relative(path=path, page_path=page_path) if path else image.href
        patches.append((image.start, image.end, image.markdown(href=href)))
    return replace_spans(body=markdown, patches=patches)


def with_stored_images(*, markdown: str, receipts: dict[str, str], page_path: str, sent: ShownImages) -> RestoredPage:
    """The page with each Linear address that the project has a file for as that file."""
    known = {url: key.partition(":") for key, url in receipts.items()}
    images, patches = dict(sent), []
    for image in parse_page(body=markdown, outbound=False).images:
        digest, _, path = known.get(image.href, ("", "", ""))
        if path:
            images[path] = digest
            patches.append((image.start, image.end, image.markdown(href=_relative(path=path, page_path=page_path))))
    return RestoredPage(replace_spans(body=markdown, patches=patches), images)


def keep_shared_images(*, markdown: str, shared: list[str], page_path: str) -> str:
    """The page with each image file that no text in ``shared`` shows reduced to its caption.

    Two edits of one passage can bring a path to life that neither side showed as an image."""
    if "![" not in markdown:
        return markdown
    allowed = {image.href for text in shared for image in parse_page(body=text, outbound=False).images}
    page = parse_page(body=markdown, outbound=False)
    return replace_spans(body=markdown, patches=[
        (image.start, image.end, _caption(image=image)) for image in page.images
        if not image.href.lower().startswith("https:") and image.href not in allowed
    ])


def pasted_assets(*, markdown: str, receipts: dict[str, str]) -> list[str]:
    """The addresses of the images Linear stores that this page has no file for."""
    if "![" not in markdown:
        return []
    known = set(receipts.values())
    images = parse_page(body=markdown, outbound=False).images
    return list(dict.fromkeys(i.href for i in images if is_asset(href=i.href) and i.href not in known))


def external_images(*, markdown: str) -> frozenset[str]:
    """The external images Linear's text shows as images."""
    if "![" not in markdown:
        return frozenset()
    return frozenset(i.href for i in parse_page(body=markdown, outbound=False).images if is_external(href=i.href))


class _UploadHeader(BaseModel):
    key: str
    value: str


class _SignedUpload(BaseModel):
    uploadUrl: str
    assetUrl: str
    headers: list[_UploadHeader]


def upload_image(*, provider: DocumentProvider, path: str, media_type: str, data: bytes) -> str:
    """Request a private asset through the pinned connector, then PUT using only the storage headers."""
    try:
        reply = provider._mutate(
            """mutation FactoryLibraryImage($type: String!, $name: String!, $size: Int!) {
                 fileUpload(contentType: $type, filename: $name, size: $size) {
                   success uploadFile { uploadUrl assetUrl headers { key value } }
                 }
               }""", "fileUpload", type=media_type, name=posixpath.basename(path), size=len(data),
        )
    except LinearRequestRefused as error:
        # With no answer, or without the account, the other images and the text can't go either.
        raise ImageRefusal("image_upload_failed", image=path) from error
    try:
        signed = _SignedUpload.model_validate(reply.get("uploadFile"))
        url = urlsplit(signed.uploadUrl)
        if url.scheme != "https" or not url.hostname or url.username is not None or url.fragment or not is_asset(href=signed.assetUrl):
            raise ValueError("invalid upload URL")
        headers = {"Content-Type": media_type, "Cache-Control": "public, max-age=31536000"}
        headers.update((h.key, h.value) for h in signed.headers)
        # Through the environment's proxy, as every other Linear call goes. The connector's credential stays out of it.
        with httpx.Client(timeout=30, follow_redirects=False) as client:
            if not client.put(signed.uploadUrl, content=data, headers=headers).is_success:
                raise ValueError("storage refused the upload")
    except (httpx.HTTPError, httpx.InvalidURL, ValueError):
        # A signed upload URL is a credential; never propagate it in an exception or log.
        raise ImageRefusal("image_upload_failed", image=path) from None
    return signed.assetUrl
