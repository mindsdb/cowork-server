"""The name a work item's branch gets: ``<prefix>/<ticket id or wi-<short id>>-<slug>``.

Every name this module proposes passes ``git check-ref-format --branch``,
checked with ``is_valid_branch_name`` (cowork/coding/git_transport.py), and
fits the file system, part by part.
"""

import re
import unicodedata

from cowork.coding.git_transport import is_valid_branch_name
from cowork.factory.work_item_contracts import SourceLink, WorkItem, short_work_item_id

#: The slug keeps at most this many characters, cut at a word boundary.
SLUG_MAX_CHARS = 50
#: The longest part of a branch name between two ``/``, in bytes. Git keeps
#: each part as a file or folder name, adds ``.lock`` while it writes one, and
#: file systems stop at 255 bytes.
NAME_PART_MAX_BYTES = 250
#: Letters that Unicode's decomposition doesn't fold to ASCII.
_FOLDS = str.maketrans({"ß": "ss", "æ": "ae", "ø": "o", "ł": "l"})
#: A Linear ticket id, as Linear links a PR by it.
_TICKET_ID = re.compile(r"[A-Za-z][A-Za-z0-9]*-[0-9]+")
_NOT_SLUG = re.compile(r"[^a-z0-9]+")


def is_factory_branch_key(value: str) -> bool:
    return re.fullmatch(r"bw_[0-9a-f]{64}", value) is not None


def is_usable_branch_name(name: str) -> bool:
    """Whether Git accepts ``name`` as a branch and can write each of its parts as a file."""
    return is_valid_branch_name(name) and all(len(part.encode()) <= NAME_PART_MAX_BYTES for part in name.split("/"))


def normalize_prefix(value: str) -> str:
    """A typed prefix without the spaces and ``/`` at either end.

    A scan from each end, not a regular expression, so a long run of spaces
    inside a prefix costs one pass. ``str.isspace`` is the class ``\\s`` matches.
    """
    start, end = 0, len(value)
    while start < end and (value[start].isspace() or value[start] == "/"):
        start += 1
    while end > start and (value[end - 1].isspace() or value[end - 1] == "/"):
        end -= 1
    return value[start:end]


def is_valid_prefix(prefix: str) -> bool:
    """Whether a normalized prefix can start a branch name. The empty prefix means none."""
    return prefix == "" or is_usable_branch_name(f"{prefix}/x")


def ticket_id(sources: list[SourceLink]) -> str | None:
    """The first Linear source's ticket id, in ``sources`` order."""
    for source in sources:
        if source.provider == "linear":
            return source.ref if _TICKET_ID.fullmatch(source.ref) else None
    return None


def _slugify(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text.lower().translate(_FOLDS)).encode("ascii", "ignore").decode("ascii")
    return _NOT_SLUG.sub("-", folded).strip("-")


def title_slug(title: str, *, ticket: str | None) -> str:
    """The title's first line folded to ASCII, lowercased, with each run of
    other characters turned into ``-``, without a leading copy of the ticket
    id, and cut to SLUG_MAX_CHARS at a word boundary."""
    lines = title.splitlines()
    slug = _slugify(lines[0] if lines else "")
    if ticket is not None:
        copy = _slugify(ticket)
        if slug == copy or slug.startswith(f"{copy}-"):
            slug = slug[len(copy):].lstrip("-")
    if len(slug) <= SLUG_MAX_CHARS:
        return slug
    cut = slug[:SLUG_MAX_CHARS]
    if slug[SLUG_MAX_CHARS] != "-" and "-" in cut:
        cut = cut.rsplit("-", 1)[0]
    return cut.strip("-")


def proposed_name(*, item: WorkItem, prefix: str | None) -> str:
    """The branch name the work item gets, under ``prefix`` when it has one."""
    ticket = ticket_id(item.sources)
    stem = ticket or f"wi-{short_work_item_id(work_item_id=item.id)}"
    slug = title_slug(item.title, ticket=ticket)
    name = f"{stem}-{slug}" if slug else stem
    # A prefix stored by another writer, such as the settings route, may need
    # trimming, or may not pass at all.
    prefix = normalize_prefix(prefix or "")
    if prefix and is_valid_prefix(prefix):
        name = f"{prefix}/{name}"
    if not is_usable_branch_name(name):
        raise ValueError(f"The proposed branch name {name!r} is not one Git can make")
    return name
