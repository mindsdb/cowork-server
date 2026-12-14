"""Outbound calls to Microsoft Teams: the bot's token, thread replies and
member lookups. The Teams connector's routes (cowork/api/v1/endpoints/connectors/teams.py) build on it.

microsoft-teams-api talks to the Teams service and msal gets the bot's token.
We don't use microsoft-teams-apps: it brings its own app server we'd bypass
and requires cryptography>=50, and api's own token client is deprecated in
favour of msal. api decodes inbound tokens without checking their signature,
so verifying what Microsoft sends is the receiver's job, not this module's.

Both packages are Linux-only dependencies (Teams runs only on a server
Cowork), so desktop installs import this module without them and
``TeamsClient`` raises ``TeamsUnavailableError``.
"""

from __future__ import annotations

import asyncio
import html
import re
from typing import Any

import httpx

try:
    import msal
    from microsoft_teams.api.activities.message import MessageActivityInput
    from microsoft_teams.api.activities.typing import TypingActivityInput
    from microsoft_teams.api.clients.conversation.client import ConversationClient
    from microsoft_teams.api.clients.conversation.params import CreateConversationParams
    from microsoft_teams.api.models import Account, ChannelData, StreamInfoEntity, TeamsChannelAccount
    from microsoft_teams.common.http import Client, ClientOptions
except ImportError:
    msal = None

LOGIN_HOST = "https://login.microsoftonline.com"
BOT_SCOPE = "https://api.botframework.com/.default"
# Teams' extended markdown shows tables, headings, fenced code and task lists as an agent writes them;
# its default markdown shows only bold, italic and links. The Teams SDK marks it public preview, so
# "markdown" is the fallback if Microsoft changes it.
TEXT_FORMAT = "extendedmarkdown"

# Teams takes a bot message up to about 100 KB counted in UTF-16, and Microsoft advises 80 KB. A reply
# is split by its size after formatting: escaping tags can make a part four times longer.
MAX_PART_UNITS = 38_000

# Text that opens with a markdown block: a list item, heading, table, code block or quote.
_STARTS_A_BLOCK = re.compile(r"( {4}|\t)|\s*([-*+][ \t]|\d+[.)][ \t]|#|\||```|~~~|>)")
# A "<" that could open an HTML tag or comment: <img, <svg, </p>, <!--, <?xml.
_TAG_START = re.compile(r"<(?=[A-Za-z/!?])")
# A line that opens or closes a fenced code block: its fence and what follows it.
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
# Room first kept in each part for closing a code block the split cuts through and reopening it in the
# next; more is kept when the fences carried need it.
_FENCE_ROOM = 80

# The "!"s before a "[": they make it an image when its text closes and a "(" or "[" follows.
_IMAGE_MARK = re.compile(r"!+(?=\[)")
_AFTER_IMAGE_TEXT = re.compile(r"[ \t]*\n?[ \t]*[(\[]")
# "[label]: address" at the start of a line, in a quote or list item too, defines a reference, which
# makes a lone "![label]" an image too.
_REFERENCE_DEFINITION = re.compile(r"^(?:[ \t]*(?:>|[-*+]|\d{1,9}[.)]))*[ \t]*\[[^\]\n]+\]:", re.M)
_BLANK_LINE = re.compile(r"\n[ \t]*\n")
_QUOTE = re.compile(r" {0,3}> ?")
# A list item's marker: its indent, the marker (a number for a numbered list) and the space after it.
_ITEM = re.compile(r"( *)(?:[-*+]|(\d{1,9})[.)])(?: {1,4}(?! )|$)")
_FENCE_LINE = re.compile(r"( *)(`{3,}|~{3,})(.*)")
# An HTML tag, quoted attributes included, or a code span. A tag comes first, as in Markdown, so a
# backtick inside its attribute doesn't open code.
_TAG_OR_CODE = re.compile(
    r"""<[A-Za-z/!?][^>"']*(?:(?:"[^"]*"|'[^']*')[^>"']*)*>?"""
    r"|(?<![`\\])(?P<ticks>`+)(?!`)(?:(?!\n[ \t]*\n).)+?(?<!`)(?P=ticks)(?!`)",
    re.S,
)


def teams_markdown(text: str) -> str:
    """TEXT as Teams' extended markdown shows it as written, with nothing a reader's Teams would fetch.

    An agent's answer can carry text a document planted, and an image would make every reader's
    Teams fetch its address, carrying whatever the answer put in it, without a click. So image
    syntax is taken out everywhere, code included, which doesn't depend on finding the code. Outside
    code, a "<" that could open a tag is escaped, covering <img>, <svg><image>, <video poster> and the
    rest; code is left as written. Where it's unclear what is code, text counts as outside it, so a
    miss shows a "&lt;" rather than letting a tag through.

    Teams hides code holding a "<" under a numbered list (as PROTECTED_n), so such a block is moved
    to the top level."""
    out: list[str] = []
    prose: list[str] = []
    lines = _without_image_marks(text).split("\n")
    item_indent, numbered, after_blank = 0, False, True
    at = 0
    while at < len(lines):
        line = lines[at]
        if line.strip() and not _QUOTE.match(line):
            item = _ITEM.match(line)
            if item:
                item_indent = item.end()
                numbered = bool(item[2]) or (numbered and bool(item[1]))
            elif after_blank and not line[:1].isspace():
                item_indent, numbered = 0, False
        after_blank = not line.strip()
        opened = _fence_opening(line, item_indent)
        if opened is None:
            prose.append(line)
            at += 1
            continue
        if prose:
            out.append(_escape_outside_code("\n".join(prose)))
            prose = []
        quotes, indent, fence, movable = opened
        block = [line]
        at += 1
        while at < len(lines) and not _leaves_block(lines[at], quotes, min(indent, item_indent) if indent else 0):
            block.append(lines[at])
            at += 1
            if _closes(block[-1], quotes, fence):
                break
        if movable and numbered and any("<" in code for code in block):
            block = [code[min(indent, len(code) - len(code.lstrip(" "))):] for code in block]
        out.extend(block)
        if indent == 0 and not quotes:
            item_indent, numbered = 0, False
    if prose:
        out.append(_escape_outside_code("\n".join(prose)))
    return "\n".join(out)


def _without_image_marks(text: str) -> str:
    referenced = _REFERENCE_DEFINITION.search(text) is not None
    ends = _bracket_ends(text)

    def unmarked(mark: re.Match[str]) -> str:
        end = ends.get(mark.end())
        if referenced or end == -1:
            return ""
        if end is None or not _AFTER_IMAGE_TEXT.match(text, end + 1):
            return mark[0]
        return ""

    return _IMAGE_MARK.sub(unmarked, text)


def _bracket_ends(text: str) -> dict[int, int]:
    """Where each "[" in TEXT closes: -1 when a backtick or "<" comes first, since Markdown might
    close it elsewhere, and not listed when it stays open to the end of its paragraph."""
    ends: dict[int, int] = {}
    opened: list[int] = []
    at = 0
    while at < len(text):
        char = text[at]
        if char == "\\":
            at += 2
            continue
        if char == "[":
            opened.append(at)
        elif char == "]" and opened:
            ends[opened.pop()] = at
        elif char in "`<":
            ends.update(dict.fromkeys(opened, -1))
            opened.clear()
        elif char == "\n" and _BLANK_LINE.match(text, at):
            opened.clear()
        at += 1
    return ends


def _quoted(line: str) -> tuple[int, str]:
    quotes = 0
    while quote := _QUOTE.match(line):
        quotes += 1
        line = line[quote.end():]
    return quotes, line


def _fence_opening(line: str, item_indent: int) -> tuple[int, int, str, bool] | None:
    """For a LINE that opens a code block: its quote depth, the fence's indent, the fence, and whether
    the block may move to the top level. A fence indented past where a list item's content may start
    is indented code, and isn't recognised."""
    quotes, rest = _quoted(line)
    item = _ITEM.match(rest)
    on_marker = item is not None and item.end() < len(rest)
    if on_marker:
        rest = " " * item.end() + rest[item.end():]
    fence = _FENCE_LINE.fullmatch(rest)
    if fence is None or (fence[2][0] == "`" and "`" in fence[3]):
        return None
    indent = len(fence[1])
    if not on_marker and indent > 3 and (quotes or indent > item_indent + 3):
        return None
    return quotes, indent, fence[2], not quotes and not on_marker and indent > 0


def _leaves_block(line: str, quotes: int, indent: int) -> bool:
    """Whether LINE is past the end of a code block: outside its quote, or left of its list item."""
    depth, rest = _quoted(line)
    if depth < quotes:
        return True
    return bool(rest.strip()) and len(rest) - len(rest.lstrip(" ")) < indent


def _closes(line: str, quotes: int, fence: str) -> bool:
    rest = _quoted(line)[1].strip()
    return len(rest) >= len(fence) and set(rest) == {fence[0]}


def _escape_outside_code(text: str) -> str:
    def escaped(match: re.Match[str]) -> str:
        return match[0] if match["ticks"] else _TAG_START.sub("&lt;", match[0])

    parts: list[str] = []
    at = 0
    for match in _TAG_OR_CODE.finditer(text):
        parts.append(_TAG_START.sub("&lt;", text[at:match.start()]))
        parts.append(escaped(match))
        at = match.end()
    parts.append(_TAG_START.sub("&lt;", text[at:]))
    return "".join(parts)


def _units(text: str) -> int:
    return len(text.encode("utf-16-le")) // 2


def split_text(text: str, limit: int = MAX_PART_UNITS) -> list[str]:
    """TEXT as parts of at most LIMIT UTF-16 units: at paragraphs, then lines, then characters. A code
    block cut between parts is closed at the end of one and reopened at the start of the next, since
    each Teams message is rendered on its own."""
    if _units(text) <= limit:
        return [text]
    room = _FENCE_ROOM
    while room < limit:
        parts = _carry_fences(_split(text, limit - room))
        over = max(_units(part) for part in parts) - limit
        if over <= 0:
            return parts
        room += over
    return _split(text, limit)


def _split(text: str, limit: int) -> list[str]:
    parts: list[str] = []
    current = ""
    for piece in (p for paragraph in text.split("\n\n") for p in _pieces(paragraph, limit)):
        joined = f"{current}\n\n{piece}" if current else piece
        if current and _units(joined) > limit:
            parts.append(current)
            current = piece
        else:
            current = joined
    if current:
        parts.append(current)
    return parts


def _carry_fences(parts: list[str]) -> list[str]:
    carried: list[str] = []
    reopen = None
    for part in parts:
        if reopen is not None:
            part = f"{reopen}\n{part}"
        fence = _open_fence(part)
        if fence is None:
            reopen = None
        else:
            marker, reopen = fence
            part = f"{part}\n{marker}"
        carried.append(part)
    return carried


def _open_fence(text: str) -> tuple[str, str] | None:
    """The fence and opening line of a code block TEXT leaves open, as CommonMark reads it: closed by
    a line of the same character at least as long, with nothing after it."""
    opened = None
    for line in text.split("\n"):
        match = _FENCE.fullmatch(line)
        if match is None:
            continue
        fence, rest = match.groups()
        if opened is None:
            if not (fence[0] == "`" and "`" in rest):
                opening = f"{fence}{rest}"
                opened = (fence, opening if _units(opening) <= _FENCE_ROOM // 2 else fence)
        elif fence[0] == opened[0][0] and len(fence) >= len(opened[0]) and not rest.strip():
            opened = None
    return opened


def _cut_at(line: str, limit: int) -> int:
    """How many characters of LINE fit in LIMIT UTF-16 units, counted in one pass."""
    units = 0
    for index, char in enumerate(line):
        units += 2 if ord(char) > 0xFFFF else 1
        if units > limit:
            return index
    return len(line)


def _pieces(paragraph: str, limit: int) -> list[str]:
    if _units(paragraph) <= limit:
        return [paragraph]
    pieces: list[str] = []
    current = ""
    for line in paragraph.split("\n"):
        while _units(line) > limit:
            cut = _cut_at(line, limit)
            if current:
                pieces.append(current)
                current = ""
            pieces.append(line[:cut])
            line = line[cut:]
        joined = f"{current}\n{line}" if current else line
        if current and _units(joined) > limit:
            pieces.append(current)
            current = line
        else:
            current = joined
    if current:
        pieces.append(current)
    return pieces


# What Microsoft's client returns as an activity's id when Teams answered with an empty body.
_NO_ID = "DO_NOT_USE_PLACEHOLDER_ID"


def _real_id(activity_id: str | None) -> str | None:
    return activity_id if activity_id and activity_id != _NO_ID else None


class TeamsUnavailableError(RuntimeError):
    """The Teams packages aren't installed (any non-Linux install)."""


class TeamsAuthError(RuntimeError):
    """Microsoft refused the bot's credentials."""


class TeamsPartlySent(RuntimeError):
    """Posting messages failed after ``posted`` of them went out; the cause is the error."""

    def __init__(self, posted: int) -> None:
        super().__init__(f"failed after {posted} message(s) posted")
        self.posted = posted


def teams_available() -> bool:
    return msal is not None


class TeamsClient:
    """One bot's outbound Teams calls.

    The bot token is sent to whatever ``service_url`` a call names, so callers
    must check it against the allowed Teams hosts first.
    """

    def __init__(
        self,
        app_id: str,
        app_secret: str,
        tenant_id: str,
        *,
        http: httpx.AsyncClient | None = None,
        token_http: Any = None,
    ) -> None:
        if msal is None:
            raise TeamsUnavailableError("the Teams packages are installed only on Linux")
        # Single-tenant bot: without a tenant, msal would fall back to the
        # multi-tenant botframework.com authority.
        if not tenant_id:
            raise ValueError("tenant_id is required")
        self._app = msal.ConfidentialClientApplication(
            app_id,
            client_credential=app_secret,
            authority=f"{LOGIN_HOST}/{tenant_id}",
            http_client=token_http,
            # requests waits forever without a timeout; msal ignores it when http_client is set.
            timeout=15,
        )
        self._http = http or httpx.AsyncClient(timeout=30)

    async def bot_token(self) -> str:
        # msal is synchronous; it serves a cached token until it nears expiry.
        result = await asyncio.to_thread(self._app.acquire_token_for_client, scopes=[BOT_SCOPE])
        token = result.get("access_token")
        if not token:
            raise TeamsAuthError(f"{result.get('error')}: {result.get('error_description')}")
        return token

    def _conversations(self, service_url: str) -> ConversationClient:
        # _http shares one connection pool across calls instead of a new one per call.
        return ConversationClient(service_url, Client(ClientOptions(token=self.bot_token), _http=self._http))

    async def status(
        self, service_url: str, conversation_id: str, activity_id: str, text: str,
        *, stream_id: str | None = None, sequence: int = 1,
    ) -> str | None:
        """Show ``text`` as an informative update under the message ``activity_id``: a status line,
        not a message, with no notification. The first update opens a stream and returns its id;
        later ones name it with a rising ``sequence``, and each replaces the one before. A reply
        with that ``stream_id`` closes the stream and takes the status line's place.

        Returns None when Teams gave the first update no id: no stream opened, so the answer goes
        out as a plain reply.
        """
        update = TypingActivityInput(text=text, reply_to_id=activity_id)
        update.channel_data = ChannelData(stream_id=stream_id, stream_type="informative", stream_sequence=sequence)
        update.add_entity(StreamInfoEntity(stream_id=stream_id, stream_type="informative", stream_sequence=sequence))
        sent = await self._conversations(service_url).create_activity(conversation_id, update)
        # Teams answers a later update with an empty body, so it keeps the stream's first id.
        return stream_id or _real_id(sent.id)

    async def reply(
        self, service_url: str, conversation_id: str, activity_id: str, text: str,
        *, mention: tuple[str, str] | None = None, stream_id: str | None = None,
    ) -> str:
        """Post ``text`` as a reply in the thread of ``activity_id``; returns the new message's id.

        ``mention``, a member's (id, name), @mentions them ahead of the text, so Teams notifies them.
        ``stream_id``, from ``status``, posts it as that stream's final message instead. The text is
        sent in Teams' extended markdown (TEXT_FORMAT), as ``teams_markdown`` formats it. A text too long
        once formatted goes out as that message and then further replies in the thread; one of those
        failing raises TeamsPartlySent, since the first is out.
        """
        first, *rest = split_text(teams_markdown(text))
        activity = MessageActivityInput(text=first)
        if mention:
            member_id, name = mention
            # The name is markup inside <at>; the entity's text must match the message's exactly.
            tag = f"<at>{html.escape(name, quote=False)}</at>"
            # On a line of its own before a block, or Teams runs the block's first line into the name.
            gap = "\n\n" if _STARTS_A_BLOCK.match(first) else " "
            activity = MessageActivityInput(text=f"{tag}{gap}{first}").add_mention(
                Account(id=member_id, name=name), text=html.escape(name, quote=False), add_text=False
            )
        activity = activity.with_text_format(TEXT_FORMAT)
        conversations = self._conversations(service_url)
        if stream_id:
            activity.reply_to_id = activity_id
            activity.channel_data = ChannelData(stream_id=stream_id, stream_type="final")
            activity.add_entity(StreamInfoEntity(stream_id=stream_id, stream_type="final"))
            sent = await conversations.create_activity(conversation_id, activity)
            # Teams usually answers the stream's final message with an empty body.
            sent_id = _real_id(sent.id) or stream_id
        else:
            sent_id = (await conversations.reply_to_activity(conversation_id, activity_id, activity)).id
        for posted, part in enumerate(rest, start=1):
            try:
                await conversations.reply_to_activity(
                    conversation_id, activity_id, MessageActivityInput(text=part).with_text_format(TEXT_FORMAT)
                )
            except Exception as error:
                raise TeamsPartlySent(posted) from error
        return sent_id

    async def message_person(self, service_url: str, tenant_id: str, aad_object_id: str, text: str) -> list[str]:
        """Post ``text`` in the bot's personal chat with the person ``aad_object_id``, which Teams opens,
        or finds, for the bot; returns the new messages' ids. It goes in parts when it's too long once
        formatted, as a reply does. A message nobody asked for: Teams refuses it unless the person has
        the bot installed for themselves."""
        conversations = self._conversations(service_url)
        chat = await conversations.create(CreateConversationParams(
            members=[Account(id=aad_object_id)], tenant_id=tenant_id, channel_data={"tenant": {"id": tenant_id}},
        ))
        sent = []
        for part in split_text(teams_markdown(text)):
            activity = MessageActivityInput(text=part).with_text_format(TEXT_FORMAT)
            try:
                sent.append((await conversations.create_activity(chat.id, activity)).id)
            except Exception as error:
                raise TeamsPartlySent(len(sent)) from error
        return sent

    async def get_member(self, service_url: str, conversation_id: str, member_id: str) -> TeamsChannelAccount:
        return await self._conversations(service_url).members_client.get_by_id(conversation_id, member_id)

    async def aclose(self) -> None:
        await self._http.aclose()
