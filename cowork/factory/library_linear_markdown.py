"""Find the images, links and code spans of a Library page at their exact places in its Markdown source."""

import re
from bisect import bisect_right
from dataclasses import dataclass, field
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt
from markdown_it.rules_block.state_block import StateBlock
from markdown_it.rules_inline.backticks import backtick as parse_code
from markdown_it.rules_inline.image import image as parse_image
from markdown_it.rules_inline.link import link as parse_link
from markdown_it.rules_inline.state_inline import StateInline
from markdown_it.token import Token

from cowork.factory.linear_contracts import LinearRefusal

_COMMENT = re.compile(r"<!--.*?(?:-->|\Z)", re.DOTALL)


class ImageRefusal(LinearRefusal):
    """A refusal that names the image to fix, by its Library path or by its address as the page writes it.

    ``image`` is None when the page holds the image's bytes in place of an address. A long one is cut."""

    def __init__(self, code: str, *, image: str) -> None:
        super().__init__(code)
        self.image = None if "data:" in re.sub(r"\s", "", image).lower() else image[:300]


def is_asset(*, href: str) -> bool:
    """Whether the address is a private file Linear stores."""
    try:
        parsed = urlsplit(href)
    except ValueError:
        return False
    return (parsed.scheme == "https" and parsed.netloc == "uploads.linear.app" and len(parsed.path) > 1
            and not any(char.isspace() or char in "<>\\\"'" for char in href))


def is_external(*, href: str) -> bool:
    """Whether the image is on the web and outside Linear, where neither the reader nor the upload fetches it."""
    return href.lower().startswith("https:") and not is_asset(href=href)


def escape_text(*, text: str) -> str:
    """The text with its Markdown and HTML inert."""
    return re.sub(r"([\\`*_{}\[\]()<>!#|~&])", r"\\\1", text)


def shown_text(*, text: str, href: str) -> str:
    """What stands for an external image: its caption, or its file's name when it has none."""
    path = urlsplit(href).path.rstrip("/")
    return text or unquote(path.rpartition("/")[2]) or href


def _title(*, title: str) -> str:
    escaped = re.sub(r'(["\\|&])', r"\\\1", title).replace("\n", " ")
    return f' "{escaped}"' if title else ""


@dataclass(frozen=True)
class ImageUse:
    start: int
    end: int
    href: str
    text: str
    title: str
    #: Whether the source names the image by a label that is defined elsewhere in the page.
    reference: bool
    #: Where the link that holds the image starts.
    link: int | None

    def markdown(self, *, href: str, text: str | None = None) -> str:
        return f"![{escape_text(text=self.text if text is None else text)}](<{href}>{_title(title=self.title)})"


@dataclass(frozen=True)
class LinkUse:
    start: int
    end: int
    label_end: int
    href: str
    text: str
    title: str
    reference: bool


@dataclass(frozen=True)
class CodeUse:
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class PageMarkdown:
    body: str
    images: list[ImageUse] = field(default_factory=list)
    links: list[LinkUse] = field(default_factory=list)
    codes: list[CodeUse] = field(default_factory=list)
    #: The definitions only images use. Linear gets each image with its address, so nothing refers to them there.
    definitions: list[tuple[int, int]] = field(default_factory=list)
    #: The HTML comments, which the reader doesn't show.
    comments: int = 0


class _MediaTags(HTMLParser):
    def handle_starttag(self, tag, attrs):
        if tag in {"img", "video", "audio", "source", "picture", "image", "iframe", "embed", "object", "svg"}:
            source = next((value for name, value in attrs if name in {"src", "srcset", "data"} and value), f"<{tag}>")
            raise ImageRefusal("unsupported_image", image=source)


def _image_span(state: StateInline, silent: bool) -> bool:
    """Record CommonMark's exact source span, including inline, shortcut and full reference forms."""
    start = state.pos
    accepted = parse_image(state, silent)
    if accepted and not silent:
        state.tokens[-1].meta["span"] = start, state.pos
    return accepted


def _link_span(state: StateInline, silent: bool) -> bool:
    start, first = state.pos, len(state.tokens)
    accepted = parse_link(state, silent)
    if accepted and not silent:
        opened = next(token for token in state.tokens[first:] if token.type == "link_open")
        opened.meta["span"] = start, state.pos
        opened.meta["label_end"] = state.md.helpers.parseLinkLabel(state, start, True)
    return accepted


def _code_span(state: StateInline, silent: bool) -> bool:
    start = state.pos
    accepted = parse_code(state, silent)
    if accepted and not silent and state.src[start:state.pos].strip("`"):
        state.tokens[-1].meta["span"] = start, state.pos
    return accepted


_FOOTNOTE = re.compile(r"\[\^[^\s\]]+\]:")

#: What opens a quote, a list item or a footnote before a line's own text.
_CONTAINER = re.compile(r"(?:[ \t>]|[-+*][ \t]|\d{1,9}[.)][ \t]|\[\^[^\s\]]+\]:)*")


def _footnote(state: StateBlock, start: int, end: int, silent: bool) -> bool:
    """Read a footnote's text as blocks of its own. CommonMark alone takes its first word for a link's address."""
    if state.is_code_block(start):
        return False
    begin = state.bMarks[start] + state.tShift[start]
    label = _FOOTNOTE.match(state.src, begin, state.eMarks[start])
    if label is None:
        return False
    if silent:
        return True
    saved = state.bMarks[start], state.tShift[start], state.sCount[start], state.parentType
    offset = initial = state.sCount[start] + label.end() - begin
    pos = label.end()
    while pos < state.eMarks[start] and state.src[pos] in " \t":
        offset += 4 - offset % 4 if state.src[pos] == "\t" else 1
        pos += 1
    state.bMarks[start], state.tShift[start] = label.end(), pos - label.end()
    state.sCount[start], state.parentType = offset - initial, "footnote"
    state.blkIndent += 4
    state.sCount[start] = max(state.sCount[start], state.blkIndent)
    state.md.block.tokenize(state, start, end)
    state.blkIndent -= 4
    state.bMarks[start], state.tShift[start], state.sCount[start], state.parentType = saved
    return True


def _parser() -> MarkdownIt:
    # The reader shows an image at any depth, so nesting stops far past what a person writes.
    parser = MarkdownIt("commonmark", {"store_labels": True, "maxNesting": 100}).enable("table")
    # Recognize even a disabled scheme as an image so it is refused at the Library boundary.
    parser.validateLink = lambda _href: True
    parser.inline.ruler.at("image", _image_span)
    parser.inline.ruler.at("link", _link_span)
    parser.inline.ruler.at("backticks", _code_span)
    parser.block.ruler.before("reference", "footnote", _footnote, {"alt": ["paragraph", "reference"]})
    return parser


def _plain(*, tokens: list[Token]) -> str:
    parts = []
    for token in tokens:
        if token.type == "image":
            text, href = _plain(tokens=token.children or []), str(token.attrs["src"])
            parts.append(shown_text(text=text, href=href) if is_external(href=href) else text)
        elif token.type in {"text", "code_inline", "text_special"}:
            parts.append(token.content)
        elif token.type in {"softbreak", "hardbreak"}:
            parts.append(" ")
    return "".join(parts)


def _refuse_media(*, html: str) -> int:
    """How many comments the HTML holds. HTML that shows media has no form Linear takes, so it refuses."""
    visible = _COMMENT.sub("", html)
    _MediaTags().feed(visible)
    # Markdown inside HTML containers can be parsed differently by the destination.
    if "![" in visible:
        raise ImageRefusal("unsupported_image", image=visible[visible.index("!["):].splitlines()[0][:200])
    return len(_COMMENT.findall(html))


def parse_page(*, body: str, outbound: bool) -> PageMarkdown:
    env: dict = {}
    blocks = _parser().parse(body, env)
    # CommonMark splits at LF, CRLF or CR, never at Unicode line/paragraph separators.
    lines = re.findall(r"[^\r\n]*(?:\r\n?|\n|$)", body)[:-1]
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    images: list[ImageUse] = []
    links: list[LinkUse] = []
    codes: list[CodeUse] = []
    comments = 0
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
            comments += _refuse_media(html=block.content)
        if block.type != "inline" or not block.map:
            continue
        tokens = block.children or []
        marks: list[tuple[int, Token, Token | None]] = []
        held: Token | None = None
        for n, token in enumerate(tokens):
            if token.type == "link_open":
                link_labels.add(token.meta.get("label"))
                held = token if "span" in token.meta else None
            elif token.type == "link_close":
                held = None
            elif token.type == "image":
                image_labels.add(token.meta.get("label"))
            elif outbound and token.type == "html_inline":
                comments += _refuse_media(html=token.content)
            if "span" in token.meta:
                marks.append((n, token, held if held is not token else None))
        shown = next((str(token.attrs["src"]) for _, token, _ in marks if token.type == "image"), None)
        # Table cells may repeat identical text on one source line. Advance through every cell.
        first, end = block.map
        if not marks and end != first + 1:
            continue
        offsets = []
        # The parser drops the lines at a paragraph's start that hold only a space Markdown doesn't count as one.
        opening = block.content.partition("\n")[0].lstrip(" ")
        while not in_table and first < end - 1 and opening not in lines[first]:
            first += 1
        for n, line in enumerate(block.content.split("\n"), first):
            if n >= end:
                break
            source = lines[n]
            # The parser writes a list's tabs as spaces, so match the text after them.
            text = line.lstrip(" ")
            indent = len(line) - len(text)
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
                column = table_text.find(text, first_column)
            else:
                column = source.find(text, first_column)
            if column < 0:
                if shown is not None:
                    raise ImageRefusal("unsupported_image", image=shown)
                break
            offsets.append(starts[n] + column - indent)
            cursor = starts[n] + (raw_columns[column + len(text)] if in_table else column + len(text))
        inline_starts = [0, *(match.end() for match in re.finditer("\n", block.content))]
        if not marks:
            continue
        if len(offsets) != len(inline_starts):
            if shown is not None:
                raise ImageRefusal("unsupported_image", image=shown)
            continue

        def place(at: int) -> int:
            """The source position of the character at ``at``."""
            line = bisect_right(inline_starts, at) - 1
            position = offsets[line] + at - inline_starts[line]
            return starts[first] + raw_columns[position - starts[first]] if in_table else position

        for n, token, link in marks:
            a, b = token.meta["span"]
            start, finish = place(a), place(b - 1) + 1
            if token.type == "code_inline":
                codes.append(CodeUse(start, finish, token.content))
                continue
            title, reference = str(token.attrs.get("title", "")), token.meta.get("label") is not None
            if token.type == "image":
                images.append(ImageUse(
                    start, finish, str(token.attrs["src"]), _plain(tokens=token.children or []), title, reference,
                    None if link is None else place(link.meta["span"][0]),
                ))
                continue
            closed = next(m for m in range(n, len(tokens)) if tokens[m].type == "link_close")
            label_end = token.meta["label_end"]
            links.append(LinkUse(start, finish, place(label_end), str(token.attrs["href"]),
                                 _plain(tokens=tokens[n + 1:closed]), title, reference))
    definitions = []
    for label in image_labels - link_labels:
        if label is not None:
            first, end = env["references"][label]["map"]
            opened = _CONTAINER.match(lines[first]).group()
            if opened.strip(" \t>"):
                # The line also opens a list item or a footnote, which goes with it.
                continue
            definitions.append((starts[first], starts[end]))
    return PageMarkdown(body, images, links, codes, definitions, comments)


def replace_spans(*, body: str, patches: list[tuple[int, int, str]]) -> str:
    pieces = []
    end = 0
    for a, b, text in sorted(patches):
        if a < end:
            raise LinearRefusal("unsupported_image")
        pieces.extend((body[end:a], text))
        end = b
    pieces.append(body[end:])
    return "".join(pieces)


def link_markdown(*, text: str, href: str, title: str = "") -> str:
    """A link with ``text`` as Markdown source."""
    return f"[{text}](<{href}>{_title(title=title)})"


def inline_references(*, markdown: str) -> str:
    """The page with each image that names its address by a label written with the address in place.

    A merge takes lines, and an image on one line has its definition on another."""
    if "![" not in markdown:
        return markdown
    page = parse_page(body=markdown, outbound=False)
    if not any(image.reference for image in page.images):
        return markdown
    return replace_spans(body=markdown, patches=[
        *((a, b, "") for a, b in page.definitions),
        *((image.start, image.end, image.markdown(href=image.href)) for image in page.images if image.reference),
    ])
