"""add_images_to_artifact: the user's attached images into an existing artifact (ENG-5493).

Asked to add "the screenshots we provided" to a deck that already exists, the
agent goes to anton's edit_artifact every time, even told otherwise in the
prompt, and edit_artifact can't reach attached files: it answers "re-upload
them". To anton a page is one self-contained file, so the images can't sit
next to it either. What works is anton's own generate_artifact run on the
existing artifact with the images in `attachments`: it keeps the page, makes
the change, and embeds each image itself.

This tool is that call, under a name and description that match the request,
so the model picks it: it takes the attached images by file id (or all of
them), maps them to the paths the turn staged (their web copies), and runs
anton's generate_artifact handler, passing its progress and result through.
Only this conversation's attached images can be given.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TOOL_NAME = "add_images_to_artifact"

DESCRIPTION = (
    "Add images the user attached to this conversation (screenshots, logos, [image 1]…) "
    "to an artifact that ALREADY EXISTS, such as a new slide showing them or an image in "
    "a section, and make the change they asked for. Use this, never edit_artifact, "
    "whenever the user wants their attached images in an existing page or deck: "
    "edit_artifact can't reach attached files. It rebuilds the page with the images "
    "embedded and keeps the rest; it takes a minute or two. For a NEW artifact, pass the "
    "images in generate_artifact's `attachments` instead."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "slug": {"type": "string", "description": "The existing artifact's slug."},
        "request": {
            "type": "string",
            "description": "The change, in the user's terms: where the images go and what else "
            "changes (for example 'add a final slide titled Reference with [image 1] and [image 2] side by side').",
        },
        "user_language": {"type": "string", "description": "The language the user writes to you in."},
        "file_ids": {
            "type": "array",
            "items": {"type": "string"},
            "description": "The images' file ids, as the [image n] labels and the attachment list name them.",
        },
        "all_images": {"type": "boolean", "description": "Use every image attached to this conversation."},
    },
    "required": ["slug", "request", "user_language"],
}

PROMPT = (
    "ATTACHED IMAGES IN AN EXISTING ARTIFACT (Cowork): when the user wants images they "
    "attached in a page or deck that already exists, call add_images_to_artifact, never "
    "edit_artifact (which can't reach attached files). Never tell the user to re-upload "
    "or re-attach a file that is attached to this conversation."
)


@dataclass
class AttachedImages:
    """This conversation's attached images for the turn: file id -> (path, name).

    Filled once the turn has read its attachments, after the tool is built."""

    by_id: dict[str, tuple[str, str]] = field(default_factory=dict)

    def fill(self, rows) -> None:
        for row in rows or ():
            file_id = getattr(row, "file_id", "")
            path = getattr(row, "usable_path", "")
            if file_id and path and Path(path).suffix.lower() in _IMAGE_SUFFIXES:
                self.by_id[file_id] = (path, getattr(row, "filename", "") or Path(path).name)


_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".avif", ".svg"}


def generate_input(tc_input: dict, images: AttachedImages) -> dict | str:
    """generate_artifact's input for this call, or why there is none."""
    slug = str(tc_input.get("slug") or "").strip()
    request = str(tc_input.get("request") or "").strip()
    if not slug or not request:
        return "Error: `slug` and `request` are required."
    if not images.by_id:
        return "No images are attached to this conversation."
    if tc_input.get("all_images"):
        wanted = list(images.by_id)
    else:
        wanted = [str(i).strip() for i in tc_input.get("file_ids") or () if str(i).strip()]
    if not wanted:
        return "Error: give `file_ids` or set `all_images`."
    unknown = [i for i in wanted if i not in images.by_id]
    if unknown:
        known = ", ".join(f"{fid} ({name})" for fid, (_, name) in images.by_id.items())
        return f"Error: not an image attached to this conversation: {', '.join(unknown)}. Attached images: {known}."
    paths = [images.by_id[i][0] for i in wanted]
    names = ", ".join(f"`{Path(p).name}`" for p in paths)
    return {
        "slug": slug,
        "user_request": request,
        "user_language": str(tc_input.get("user_language") or "English"),
        "agent_understanding": (
            f"Change the existing artifact as asked: {request} Use the attached images "
            f"({names}), referencing each by its file name in an <img src>; keep the rest of "
            "the page as it is."
        ),
        "attachments": paths,
    }


def build_images_tool(images: AttachedImages):
    from anton.core.tools.registry import ToolOutcome
    from anton.core.tools.tool_defs import ToolDef
    from anton.core.tools.tool_handlers import handle_generate_artifact

    async def handle(session: Any, tc_input: dict):
        built = generate_input(tc_input, images)
        if isinstance(built, str):
            yield ToolOutcome(content=built, ok=False, reason="invalid_input")
            return
        # anton's handler is an async generator: progress markers, then the
        # result. Pass everything through.
        async for item in handle_generate_artifact(session, built):
            yield item

    return ToolDef(name=TOOL_NAME, description=DESCRIPTION, input_schema=SCHEMA, handler=handle, prompt=PROMPT)


__all__ = ["AttachedImages", "build_images_tool", "generate_input"]
