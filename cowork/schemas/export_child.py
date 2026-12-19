"""The messages cowork-server and an export's conversion process exchange.

The server starts one conversion process per export
(``cowork.services.export_child``) and talks to it over its standard input and
output, one frame per message: the message as JSON, then the raw bytes it
carries, its payload. The process converts; the server reads every file the
conversion needs and writes the result. Nothing here is pickled, so a process
that a hostile document took over can send only these shapes, which the
server validates before it uses a field.
"""
from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from cowork.schemas.artifact_export import ExportFormat, InlineLimits, OmittedReason

from cowork.services.file_page import VIEWER_BASE_PATTERN

# The most items a conversion can report left out: far past what one
# document's node and reference caps allow, so only a broken process passes it.
MAX_OMITTED = 1_000_000


class _Message(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ConvertRequest(_Message):
    """Convert one source. The payload is the source file's bytes, as read."""

    type: Literal["convert"] = "convert"
    export_format: ExportFormat
    # The source's suffix, lowercased, such as ".md", and its name without it.
    suffix: str
    title: str
    # The folder of the source inside the artifact folder. Every file the
    # conversion asks for sits below it.
    base_parts: tuple[str, ...]
    limits: InlineLimits


class PublishMarkdownRequest(_Message):
    """Render one Markdown file as the body of a published page. The payload is its text, UTF-8."""

    type: Literal["publish_markdown"] = "publish_markdown"


class PublishFileRequest(_Message):
    """Render one file that isn't a web page as the body of a published page
    (ENG-4687, ``cowork.services.file_page``). The payload is the file's bytes."""

    type: Literal["publish_file"] = "publish_file"
    # The file's suffix, lowercased, one of file_page.PUBLISHABLE_FILE_SUFFIXES.
    suffix: Literal[".pdf", ".docx", ".xlsx", ".pptx", ".csv", ".txt"]
    # Its name, for the page's heading and download link.
    name: str = Field(min_length=1, max_length=255)
    # Where the shared document viewer's scripts are
    # (file_page.VIEWER_BASE_PATTERN, from publish.document_viewer_base), or ""
    # for a page of text alone.
    viewer_base: str = Field(default="", max_length=512, pattern=f"^$|{VIEWER_BASE_PATTERN}")


class AssetRequest(_Message):
    """The conversion asks for one file of the artifact, by its path inside the folder."""

    type: Literal["read"] = "read"
    parts: tuple[str, ...]


class AssetReply(_Message):
    """The server's answer to an ``AssetRequest``. The payload is the file's bytes.

    A refused read carries its reason and no bytes. ``device`` and ``inode``
    name the file read, so the conversion can find a stylesheet that imports
    itself.
    """

    type: Literal["asset"] = "asset"
    refused: OmittedReason | None = None
    device: int = 0
    inode: int = 0


class Converted(_Message):
    """The finished conversion. The payload is the output.

    The output is the Word or HTML file, or, for a PDF, the inlined HTML the
    render service gets, or a published page's body. ``denied_events`` counts
    the network and process starts the conversion process refused; any is a
    failure.
    """

    type: Literal["converted"] = "converted"
    omitted_count: int = Field(ge=0, le=MAX_OMITTED)
    scripts_dropped: bool
    denied_events: int = Field(ge=0)


class ConversionFailed(_Message):
    """The conversion raised. The server logs it and answers 500.

    ``detail`` is the traceback's types and locations, never its values.
    """

    type: Literal["failed"] = "failed"
    error_type: str
    detail: str


ServerMessage = Annotated[
    ConvertRequest | PublishMarkdownRequest | PublishFileRequest | AssetReply, Field(discriminator="type")
]
# What the server asks a conversion process to do.
ConversionRequest = ConvertRequest | PublishMarkdownRequest | PublishFileRequest
ChildMessage = Annotated[AssetRequest | Converted | ConversionFailed, Field(discriminator="type")]


@dataclass(frozen=True)
class Conversion:
    """A finished conversion: the output, and what the export reports about it."""

    data: bytes
    omitted_count: int
    scripts_dropped: bool


class ChildLimits(BaseModel, frozen=True):
    """What one conversion process may spend before the server kills it.

    ``memory_bytes`` is the address space the process may map on Linux, and
    the memory the server lets it hold everywhere.
    """

    wall_seconds: float
    memory_bytes: int
