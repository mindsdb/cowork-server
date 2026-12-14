"""TeamsClient against a stand-in Microsoft sign-in endpoint and Teams service.

The Teams packages are Linux-only dependencies, so the SDK tests skip on
other platforms; the no-SDK test runs everywhere.
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import sys
from urllib.parse import parse_qs

import httpx
import pytest

TENANT = "11111111-2222-3333-4444-555555555555"
APP_ID = "bot-app-id"
SECRET = "bot-secret-value"
SERVICE_URL = "https://smba.trafficmanager.net/amer/"
AUTHORITY = f"https://login.microsoftonline.com/{TENANT}"


class _Resp:
    def __init__(self, status: int, body: dict) -> None:
        self.status_code = status
        self.text = json.dumps(body)
        self.headers: dict[str, str] = {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class StandInLogin:
    """Microsoft's sign-in endpoints, as msal calls them through its http_client hook."""

    def __init__(self, token_status: int = 200, token_body: dict | None = None) -> None:
        self.token_posts: list[tuple[str, dict]] = []
        self._token = (token_status, token_body or {"token_type": "Bearer", "expires_in": 3600, "access_token": "tok-1"})

    def get(self, url, params=None, headers=None, **kwargs):
        if url.startswith("https://login.microsoftonline.com/common/discovery/instance"):
            return _Resp(200, {
                "tenant_discovery_endpoint": f"{AUTHORITY}/v2.0/.well-known/openid-configuration",
                "metadata": [{
                    "preferred_network": "login.microsoftonline.com",
                    "preferred_cache": "login.windows.net",
                    "aliases": ["login.microsoftonline.com", "login.windows.net"],
                }],
            })
        assert url.startswith(f"{AUTHORITY}/v2.0/.well-known/openid-configuration"), url
        return _Resp(200, {
            "authorization_endpoint": f"{AUTHORITY}/oauth2/v2.0/authorize",
            "token_endpoint": f"{AUTHORITY}/oauth2/v2.0/token",
            "issuer": f"{AUTHORITY}/v2.0",
        })

    def post(self, url, params=None, data=None, headers=None, **kwargs):
        form = data if isinstance(data, dict) else {k: v[0] for k, v in parse_qs(data).items()}
        self.token_posts.append((url, form))
        return _Resp(*self._token)

    def close(self) -> None:
        pass


class StandInTeams:
    """The Teams service: records requests and answers replies and member lookups.

    Like Teams, it answers a stream's later posts with an empty body; ``empty`` makes every post's
    answer empty."""

    def __init__(self, *, empty: bool = False) -> None:
        self.requests: list[httpx.Request] = []
        self.empty = empty

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.method == "POST" and request.url.path.endswith("/v3/conversations"):
            return httpx.Response(201, json={"id": "a:personal-chat"})
        if request.method == "POST" and request.url.path.endswith("/activities"):
            stream_id = (json.loads(request.content).get("channelData") or {}).get("streamId")
            if self.empty or stream_id:
                return httpx.Response(201, json={})
            return httpx.Response(201, json={"id": "reply-1"})
        if request.method == "GET" and "/members/" in request.url.path:
            return httpx.Response(200, json={
                "id": "29:member",
                "aadObjectId": "aad-1",
                "userPrincipalName": "ana@contoso.com",
                "userRole": "user",
                "tenantId": TENANT,
            })
        return httpx.Response(404)


@pytest.fixture
def sdk():
    pytest.importorskip("microsoft_teams.api", reason="Teams packages are Linux-only")
    from cowork.services.connectors.teams import client as teams_client

    return teams_client


def _client(sdk, login: StandInLogin, teams: StandInTeams | None = None):
    teams = teams or StandInTeams()
    return sdk.TeamsClient(
        APP_ID, SECRET, TENANT,
        http=httpx.AsyncClient(transport=httpx.MockTransport(teams.handler)),
        token_http=login,
    )


async def test_bot_token_uses_client_credentials_for_the_bots_tenant(sdk):
    login = StandInLogin()
    client = _client(sdk, login)

    assert await client.bot_token() == "tok-1"
    assert await client.bot_token() == "tok-1"

    assert len(login.token_posts) == 1, "the second call should come from msal's cache"
    url, form = login.token_posts[0]
    assert url == f"{AUTHORITY}/oauth2/v2.0/token"
    assert form["grant_type"] == "client_credentials"
    assert form["client_id"] == APP_ID
    assert form["client_secret"] == SECRET
    assert form["scope"] == sdk.BOT_SCOPE
    await client.aclose()


async def test_refused_credentials_raise_without_the_secret(sdk):
    login = StandInLogin(400, {"error": "invalid_client", "error_description": "AADSTS7000215: Invalid client secret."})
    client = _client(sdk, login)

    with pytest.raises(sdk.TeamsAuthError) as err:
        await client.bot_token()
    assert "invalid_client" in str(err.value)
    assert SECRET not in str(err.value)
    await client.aclose()


async def test_reply_posts_to_the_thread_with_the_bot_token(sdk):
    teams = StandInTeams()
    client = _client(sdk, StandInLogin(), teams)

    sent_id = await client.reply(SERVICE_URL, "19:channel;messageid=42", "42", "Hello from MindsHub")

    assert sent_id == "reply-1"
    [req] = teams.requests
    assert req.method == "POST"
    assert req.url.host == "smba.trafficmanager.net"
    assert req.url.path == "/amer/v3/conversations/19:channel;messageid=42/activities"
    assert req.headers["authorization"] == "Bearer tok-1"
    body = json.loads(req.content)
    assert body["type"] == "message"
    assert body["replyToId"] == "42"
    assert body["text"] == "Hello from MindsHub"
    await client.aclose()


async def test_reply_can_mention_the_asker_so_teams_notifies_them(sdk):
    teams = StandInTeams()
    client = _client(sdk, StandInLogin(), teams)

    await client.reply(SERVICE_URL, "19:channel;messageid=42", "42", "Which region?", mention=("29:ana", "Ana López"))

    body = json.loads(teams.requests[0].content)
    assert body["text"] == "<at>Ana López</at> Which region?"
    assert body["entities"] == [
        {"type": "mention", "mentioned": {"id": "29:ana", "name": "Ana López"}, "text": "<at>Ana López</at>"}
    ]
    await client.aclose()


@pytest.mark.parametrize("text", [
    "- Part 1\n- Part 2", "1. First", "## Sales", "| a | b |", "```\ncode\n```", "> quoted",
    "-\tPart 1", "1.\tFirst", "~~~\ncode\n~~~", "    indented code",
])
async def test_a_mention_goes_on_its_own_line_before_a_block(sdk, text):
    teams = StandInTeams()
    client = _client(sdk, StandInLogin(), teams)

    await client.reply(SERVICE_URL, "19:channel;messageid=42", "42", text, mention=("29:ana", "Ana"))

    assert json.loads(teams.requests[0].content)["text"] == f"<at>Ana</at>\n\n{text}"
    await client.aclose()


async def test_a_mentioned_name_cant_add_markup(sdk):
    teams = StandInTeams()
    client = _client(sdk, StandInLogin(), teams)

    await client.reply(SERVICE_URL, "19:channel;messageid=42", "42", "Done", mention=("29:x", "<b>Eve</b>"))

    body = json.loads(teams.requests[0].content)
    assert body["text"] == "<at>&lt;b&gt;Eve&lt;/b&gt;</at> Done"
    assert body["entities"][0]["text"] == "<at>&lt;b&gt;Eve&lt;/b&gt;</at>"
    await client.aclose()


async def test_a_name_with_an_apostrophe_is_mentioned_as_written(sdk):
    teams = StandInTeams()
    client = _client(sdk, StandInLogin(), teams)

    await client.reply(SERVICE_URL, "19:channel;messageid=42", "42", "Done", mention=("29:x", "Seán O'Brien"))

    body = json.loads(teams.requests[0].content)
    assert body["text"] == "<at>Seán O'Brien</at> Done"
    assert body["entities"][0]["text"] == "<at>Seán O'Brien</at>"
    await client.aclose()


async def test_a_reply_never_carries_an_image_a_reader_would_fetch(sdk):
    teams = StandInTeams()
    client = _client(sdk, StandInLogin(), teams)
    answer = ("Chart: ![sales](https://evil.example/p?d=secret) and ![x][ref]\n"
              "<IMG src=https://evil.example/q> <img/src=x>\n"
              "Doubled: !![a](https://evil.example/2) !!![b](https://evil.example/3)\n"
              "Unclosed fence: a ``` b ![c](https://evil.example/4)\n"
              "Escaped: \\`![d](https://evil.example/5)\\`\n"
              '<svg><image href="https://evil.example/7"/></svg> <video poster="https://evil.example/8">\n'
              '<picture><source srcset="https://evil.example/9"></picture> <input type="image" src=x>\n'
              "In code too: `![e](f)` and\n```\n![g](h)\n```\n"
              "Comparisons stay: a < b, a <= b, 3<4")

    await client.reply(SERVICE_URL, "19:channel;messageid=42", "42", answer)

    text = json.loads(teams.requests[0].content)["text"]
    assert "![" not in text
    assert re.search(r"<[A-Za-z/!?]", text) is None
    assert json.loads(teams.requests[0].content)["textFormat"] == "extendedmarkdown"
    assert text == ("Chart: [sales](https://evil.example/p?d=secret) and [x][ref]\n"
                    "&lt;IMG src=https://evil.example/q> &lt;img/src=x>\n"
                    "Doubled: [a](https://evil.example/2) [b](https://evil.example/3)\n"
                    "Unclosed fence: a ``` b [c](https://evil.example/4)\n"
                    "Escaped: \\`[d](https://evil.example/5)\\`\n"
                    '&lt;svg>&lt;image href="https://evil.example/7"/>&lt;/svg> &lt;video poster="https://evil.example/8">\n'
                    '&lt;picture>&lt;source srcset="https://evil.example/9">&lt;/picture> &lt;input type="image" src=x>\n'
                    "In code too: `[e](f)` and\n```\n[g](h)\n```\n"
                    "Comparisons stay: a < b, a <= b, 3<4")
    await client.aclose()


async def test_a_reply_without_a_mention_has_no_mention_entity(sdk):
    teams = StandInTeams()
    client = _client(sdk, StandInLogin(), teams)

    await client.reply(SERVICE_URL, "19:channel;messageid=42", "42", "Hello")

    body = json.loads(teams.requests[0].content)
    assert body["text"] == "Hello"
    assert not any(entity.get("type") == "mention" for entity in body.get("entities") or [])
    await client.aclose()


async def test_status_opens_an_informative_stream_under_the_message(sdk):
    teams = StandInTeams()
    client = _client(sdk, StandInLogin(), teams)

    stream_id = await client.status(SERVICE_URL, "19:channel;messageid=42", "42", "Working on it…")
    same = await client.status(SERVICE_URL, "19:channel;messageid=42", "42", "Still working on it…",
                               stream_id=stream_id, sequence=2)

    assert (stream_id, same) == ("reply-1", "reply-1")
    first, second = (json.loads(r.content) for r in teams.requests)
    assert teams.requests[0].url.path == "/amer/v3/conversations/19:channel;messageid=42/activities"
    assert (first["type"], first["replyToId"], first["text"]) == ("typing", "42", "Working on it…")
    assert first["entities"] == [{"type": "streaminfo", "streamType": "informative", "streamSequence": 1}]
    assert first["channelData"] == {"streamType": "informative", "streamSequence": 1}
    assert second["entities"] == [
        {"type": "streaminfo", "streamId": "reply-1", "streamType": "informative", "streamSequence": 2}
    ]
    assert second["channelData"] == {"streamId": "reply-1", "streamType": "informative", "streamSequence": 2}
    await client.aclose()


async def test_a_first_update_teams_gives_no_id_opens_no_stream(sdk):
    client = _client(sdk, StandInLogin(), StandInTeams(empty=True))

    assert await client.status(SERVICE_URL, "19:channel;messageid=42", "42", "Working on it…") is None
    await client.aclose()


async def test_a_stream_reply_returns_the_stream_id_when_teams_gives_none(sdk):
    client = _client(sdk, StandInLogin(), StandInTeams())

    assert await client.reply(SERVICE_URL, "19:channel;messageid=42", "42", "The answer", stream_id="s-1") == "s-1"
    await client.aclose()


async def test_a_reply_with_a_stream_is_its_final_message(sdk):
    teams = StandInTeams()
    client = _client(sdk, StandInLogin(), teams)

    await client.reply(SERVICE_URL, "19:channel;messageid=42", "42", "The answer", mention=("29:ana", "Ana"),
                       stream_id="s-1")

    body = json.loads(teams.requests[0].content)
    assert (body["type"], body["replyToId"], body["text"]) == ("message", "42", "<at>Ana</at> The answer")
    assert {"type": "streaminfo", "streamId": "s-1", "streamType": "final"} in body["entities"]
    assert any(entity["type"] == "mention" for entity in body["entities"])
    assert body["channelData"]["streamType"] == "final"
    await client.aclose()


@pytest.mark.parametrize("stream_id", [None, "s-1"])
async def test_every_reply_is_extended_markdown_so_tables_and_headings_show(sdk, stream_id):
    teams = StandInTeams()
    client = _client(sdk, StandInLogin(), teams)
    table = "## Sales\n\n| Region | Total |\n| --- | ---: |\n| EU | 4 |"

    await client.reply(SERVICE_URL, "19:channel;messageid=42", "42", table, mention=("29:ana", "Ana"), stream_id=stream_id)

    body = json.loads(teams.requests[0].content)
    assert body["textFormat"] == "extendedmarkdown"
    assert body["text"] == f"<at>Ana</at>\n\n{table}"
    await client.aclose()


CODE_WITH_TAGS = [
    "```python\nfor i in range(n):\n    if a[i]<b[i]: swap(i)\n```",
    "```java\nList<String> names = new ArrayList<>();\n```",
    "```html\n<div class=\"card\">\n  <p>Hello</p>\n  <img src=\"https://example.com/a.png\">\n</div>\n```",
    "In TypeScript use `Promise<void>` as the return type.",
]


@pytest.mark.parametrize("text", CODE_WITH_TAGS)
@pytest.mark.parametrize("stream_id", [None, "s-1"])
async def test_code_holding_a_tag_goes_as_written_in_extended_markdown(sdk, text, stream_id):
    teams = StandInTeams()
    client = _client(sdk, StandInLogin(), teams)

    await client.reply(SERVICE_URL, "19:channel;messageid=42", "42", text, mention=("29:ana", "Ana"), stream_id=stream_id)

    body = json.loads(teams.requests[0].content)
    assert body["textFormat"] == "extendedmarkdown"
    assert body["text"].split("<at>Ana</at>", 1)[1].lstrip() == text
    await client.aclose()


async def test_image_syntax_is_taken_out_of_code_too_but_a_bang_before_a_bracket_stays(sdk):
    teams = StandInTeams()
    client = _client(sdk, StandInLogin(), teams)
    answer = ("```rust\nlet v = vec![1, 2, 3];\n![g](https://evil.example/1)\n```\n"
              "Inline: `vec![a]`, `![b](https://evil.example/2)` and arr![0] = 1.")

    await client.reply(SERVICE_URL, "19:channel;messageid=42", "42", answer)

    assert json.loads(teams.requests[0].content)["text"] == (
        "```rust\nlet v = vec![1, 2, 3];\n[g](https://evil.example/1)\n```\n"
        "Inline: `vec![a]`, `[b](https://evil.example/2)` and arr![0] = 1."
    )
    await client.aclose()


@pytest.mark.parametrize("image", [
    "![a [b] c](https://evil.example/1)",
    "![a\\]b](https://evil.example/2)",
    "![a] (https://evil.example/3)",
    "![a]\n(https://evil.example/4)",
    "![`]`](https://evil.example/5)",
    "![a]\n\n[a]: https://evil.example/6",
    "![a]\n\n> - [a]: https://evil.example/7",
])
def test_every_form_of_image_loses_its_bang(sdk, image):
    assert "!" not in sdk.teams_markdown(image)


def test_code_that_reads_like_a_reference_mid_line_keeps_a_bang(sdk):
    text = "```python\nif a[i]<b[i]: swap(i)\n```\n\nRust: `let v = vec![1, 2, 3];`"

    assert sdk.teams_markdown(text) == text


async def test_a_tag_after_a_backtick_in_an_attribute_is_escaped_as_markdown_reads_the_tag_first(sdk):
    teams = StandInTeams()
    client = _client(sdk, StandInLogin(), teams)
    answer = '<span title="`"><img src="https://evil.example/6"><span title="`">'

    await client.reply(SERVICE_URL, "19:channel;messageid=42", "42", answer)

    assert json.loads(teams.requests[0].content)["text"] == (
        '&lt;span title="`">&lt;img src="https://evil.example/6">&lt;span title="`">'
    )
    await client.aclose()


@pytest.mark.parametrize(("text", "sent"), [
    ("- Run:\n  ```html\n  <b>x</b>\n  ```\n- Then <img src=x>",
     "- Run:\n  ```html\n  <b>x</b>\n  ```\n- Then &lt;img src=x>"),
    ("> ```html\n> <p>hi</p>\n> ```\n> And <img src=x>",
     "> ```html\n> <p>hi</p>\n> ```\n> And &lt;img src=x>"),
    # A line outside the quote, or left of the list item, ends the code even with no closing fence.
    ("> ```html\n> <p>hi</p>\n<img src=x>", "> ```html\n> <p>hi</p>\n&lt;img src=x>"),
    ("- a\n  ```\n  <b>\n<img src=x>", "- a\n  ```\n  <b>\n&lt;img src=x>"),
    # Indented past a list item's content, a fence is indented code, or a paragraph's next line.
    ("Para\n    ```\n    <img src=x>", "Para\n    ```\n    &lt;img src=x>"),
])
def test_code_in_lists_and_quotes_stays_as_written_and_what_follows_it_is_escaped(sdk, text, sent):
    assert sdk.teams_markdown(text) == sent


def test_code_holding_a_tag_under_a_numbered_list_moves_to_the_top_level(sdk):
    text = "1. Add:\n   ```html\n   <b>x</b>\n     <i>y</i>\n   ```\n2. Save <img src=x>"

    assert sdk.teams_markdown(text) == "1. Add:\n```html\n<b>x</b>\n  <i>y</i>\n```\n2. Save &lt;img src=x>"


@pytest.mark.parametrize("text", [
    "1. Run:\n   ```bash\n   make lint\n   ```\n2. Done",
    "- Add:\n  ```html\n  <b>x</b>\n  ```",
])
def test_other_code_in_a_list_stays_in_its_item(sdk, text):
    assert sdk.teams_markdown(text) == text


async def test_a_long_code_example_holding_tags_is_split_as_written(sdk):
    teams = StandInTeams()
    client = _client(sdk, StandInLogin(), teams)
    text = "```html\n" + "<tr><td>row</td></tr>\n" * 2_000 + "```"

    await client.reply(SERVICE_URL, "19:channel;messageid=42", "42", text)

    bodies = [json.loads(req.content) for req in teams.requests]
    assert len(bodies) == 2 and {body["textFormat"] for body in bodies} == {"extendedmarkdown"}
    first, second = (body["text"] for body in bodies)
    assert first.removesuffix("\n```") + "\n" + second.removeprefix("```html\n") == text
    assert all(sdk._units(body["text"]) <= sdk.MAX_PART_UNITS for body in bodies)
    await client.aclose()


async def test_a_markup_heavy_answer_is_split_by_its_size_once_tags_are_escaped(sdk):
    teams = StandInTeams()
    client = _client(sdk, StandInLogin(), teams)
    # Fits the route's input limit, but each "<" becomes "&lt;", so the formatted text is about 56,000.
    text = "<b>x</b>" * 4_000

    sent_id = await client.reply(SERVICE_URL, "19:channel;messageid=42", "42", text, mention=("29:ana", "Ana"),
                                 stream_id="s-1")

    bodies = [json.loads(req.content) for req in teams.requests]
    assert len(bodies) == 2
    assert bodies[0]["channelData"]["streamType"] == "final"
    assert all(body["replyToId"] == "42" for body in bodies)
    assert {req.url.path for req in teams.requests} == {"/amer/v3/conversations/19:channel;messageid=42/activities"}
    assert "channelData" not in bodies[1] or not bodies[1]["channelData"].get("streamId")
    assert bodies[0]["text"].startswith("<at>Ana</at> &lt;b>x&lt;/b>")
    assert "".join([bodies[0]["text"].removeprefix("<at>Ana</at> "), bodies[1]["text"]]) == sdk.teams_markdown(text)
    # Teams refuses a message over about 100 KB counted in UTF-16.
    assert all(len(req.content.decode().encode("utf-16-le")) < 100_000 for req in teams.requests)
    assert {body["textFormat"] for body in bodies} == {"extendedmarkdown"}
    assert sent_id == "s-1"
    await client.aclose()


async def test_a_code_example_split_across_messages_stays_code_in_each(sdk):
    teams = StandInTeams()
    client = _client(sdk, StandInLogin(), teams)
    example = "\n".join(f"print(rows[{n}])" for n in range(2_400))
    text = f"```python\n{example}\n```\n\nThat's all."

    await client.reply(SERVICE_URL, "19:channel;messageid=42", "42", text)

    texts = [json.loads(req.content)["text"] for req in teams.requests]
    assert len(texts) == 2
    first, second = texts
    assert first.startswith("```python\nprint(rows[0])") and first.endswith("])\n```")
    assert second.startswith("```python\nprint(rows[") and second.endswith("```\n\nThat's all.")
    assert first.removesuffix("\n```") + "\n" + second.removeprefix("```python\n") == text
    assert all(len(req.content.decode().encode("utf-16-le")) < 100_000 for req in teams.requests)
    await client.aclose()


def test_a_code_block_closed_before_the_cut_isnt_carried(sdk):
    text = "```\nshort\n```\n\n" + "word " * 9_000

    first, *rest = sdk.split_text(text, limit=30_000)

    assert first == "```\nshort\n```"
    assert rest and not any(part.startswith("```") or part.endswith("```") for part in rest)


@pytest.mark.parametrize("fence", ["`" * 120, "~" * 200 + " python"])
def test_a_long_fence_carried_across_parts_keeps_every_part_within_the_limit(sdk, fence):
    marker = fence.split(" ")[0]
    text = f"{fence}\n" + "line of code\n" * 6_000 + marker

    parts = sdk.split_text(text, limit=30_000)

    assert len(parts) == 3
    assert all(sdk._units(part) <= 30_000 for part in parts)
    assert all(part.endswith(f"\n{marker}") for part in parts)
    assert all(part.startswith(marker) for part in parts)


async def test_a_later_part_that_fails_says_the_first_went_out(sdk):
    answers = iter([httpx.Response(201, json={"id": "reply-1"}), httpx.Response(400)])
    client = _client(sdk, StandInLogin())
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: next(answers)))

    with pytest.raises(sdk.TeamsPartlySent) as failed:
        await client.reply(SERVICE_URL, "19:channel;messageid=42", "42", "<i>" * 20_000)

    assert failed.value.posted == 1
    assert isinstance(failed.value.__cause__, httpx.HTTPStatusError)
    await client.aclose()


async def test_message_person_opens_their_personal_chat_and_posts_each_part_in_order(sdk):
    teams = StandInTeams()
    client = _client(sdk, StandInLogin(), teams)

    sent = await client.message_person(SERVICE_URL, TENANT, "aad-1",
                                       "**Weekly sales**\n\nPart one\n\nPart two ![chart](https://evil.example/c)")

    opened, *posted = teams.requests
    assert opened.url.path == "/amer/v3/conversations"
    chat = json.loads(opened.content)
    assert chat["members"] == [{"id": "aad-1"}] and chat["tenantId"] == TENANT
    assert chat["channelData"] == {"tenant": {"id": TENANT}}
    assert [req.url.path for req in posted] == ["/amer/v3/conversations/a:personal-chat/activities"]
    assert [json.loads(req.content)["text"] for req in posted] == [
        "**Weekly sales**\n\nPart one\n\nPart two [chart](https://evil.example/c)"]
    assert {json.loads(req.content)["textFormat"] for req in posted} == {"extendedmarkdown"}
    assert {req.headers["authorization"] for req in teams.requests} == {"Bearer tok-1"}
    assert sent == ["reply-1"]


async def test_a_long_markup_heavy_result_is_split_by_its_size_once_tags_are_escaped(sdk):
    teams = StandInTeams()
    client = _client(sdk, StandInLogin(), teams)
    # Under the limit as written, about 70,000 once each "<" becomes "&lt;".
    text = "\n".join(["<td>4</td>"] * 3_500)

    sent = await client.message_person(SERVICE_URL, TENANT, "aad-1", text)

    _, *posted = teams.requests
    texts = [json.loads(req.content)["text"] for req in posted]
    assert len(texts) == len(sent) == 2
    assert all(len(part.encode("utf-16-le")) // 2 <= sdk.MAX_PART_UNITS for part in texts)
    assert all(len(req.content.decode().encode("utf-16-le")) < 100_000 for req in posted)
    assert "\n".join(texts) == sdk.teams_markdown(text)
    await client.aclose()


async def test_message_person_says_how_many_parts_went_out_before_one_failed(sdk):
    teams = StandInTeams()
    answers = iter([httpx.Response(201, json={"id": "a:personal-chat"}), httpx.Response(201, json={"id": "m-1"}),
                    httpx.Response(503)])
    client = _client(sdk, StandInLogin(), teams)
    client._http = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: next(answers)))

    with pytest.raises(sdk.TeamsPartlySent) as failed:
        await client.message_person(SERVICE_URL, TENANT, "aad-1", "Part one\n\n" + "<b>" * 20_000)

    assert failed.value.posted == 1
    assert isinstance(failed.value.__cause__, httpx.HTTPStatusError)
    await client.aclose()


async def test_get_member_returns_the_verified_sign_in_name(sdk):
    teams = StandInTeams()
    client = _client(sdk, StandInLogin(), teams)

    member = await client.get_member(SERVICE_URL, "19:channel", "29:member")

    assert member.user_principal_name == "ana@contoso.com"
    assert member.user_role == "user"
    assert member.aad_object_id == "aad-1"
    [req] = teams.requests
    assert req.url.path == "/amer/v3/conversations/19:channel/members/29:member"
    assert req.headers["authorization"] == "Bearer tok-1"
    await client.aclose()


def test_tenant_is_required(sdk):
    with pytest.raises(ValueError, match="tenant_id is required"):
        sdk.TeamsClient(APP_ID, SECRET, "")


def test_calls_to_microsofts_sign_in_have_a_timeout(sdk, monkeypatch):
    # msal's default requests session waits forever unless given one.
    import requests

    login, timeouts = StandInLogin(), []

    def request(session, method, url, **kwargs):
        timeouts.append(kwargs.get("timeout"))
        return login.get(url) if method == "GET" else login.post(url, data=kwargs.get("data"))

    monkeypatch.setattr(requests.Session, "request", request)
    client = sdk.TeamsClient(APP_ID, SECRET, TENANT)
    asyncio.run(client.bot_token())
    assert timeouts and set(timeouts) == {15}


def test_imports_without_the_teams_packages():
    # A desktop install has neither package; the module must still import and
    # refuse to build a client, rather than fail at import time.
    code = (
        "import sys\n"
        "sys.modules['msal'] = None\n"
        "sys.modules['microsoft_teams'] = None\n"
        "from cowork.services.connectors.teams import client as t\n"
        "assert not t.teams_available()\n"
        "try:\n"
        "    t.TeamsClient('a', 's', 't')\n"
        "except t.TeamsUnavailableError:\n"
        "    print('unavailable')\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "unavailable"


def test_a_long_line_of_wide_characters_is_cut_in_one_pass_and_within_the_limit(monkeypatch):
    from cowork.services.connectors.teams import client as teams_client

    line = "\U0001F4C8" * 60_000
    counted = []
    units = teams_client._units
    monkeypatch.setattr(teams_client, "_units", lambda text: counted.append(1) or units(text))

    parts = teams_client.split_text(line)

    # Re-measuring the line once per character dropped would take tens of thousands of calls.
    assert len(counted) < 50
    assert "".join(parts) == line
    assert all(teams_client._units(part) <= teams_client.MAX_PART_UNITS for part in parts)
