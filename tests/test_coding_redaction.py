from __future__ import annotations

import json

import pytest

from cowork.coding.redaction import redact_text


def test_redact_text_covers_json_quoted_keys_in_flat_strings() -> None:
    payload = '{"model": "fable", "api_key": "sk-live-123", "Client_Secret": "s3cret", "count": 2}'

    assert redact_text(payload) == (
        '{"model": "fable", "api_key": "[redacted]", "Client_Secret": "[redacted]", "count": 2}'
    )
    assert redact_text('token=abc api_key: "sk-1"') == "token=[redacted] api_key: [redacted]"


def test_usage_token_counts_survive_sanitizing() -> None:
    from cowork.coding.redaction import sanitize

    usage = {"total": {"inputTokens": 1200, "cachedInputTokens": 800, "outputTokens": 90,
                       "reasoningOutputTokens": 40, "totalTokens": 1290},
             "max_tokens": 4096, "token_count": 7, "modelContextWindow": 258400}

    assert sanitize(usage) == usage


def test_credentials_named_like_token_counts_are_still_redacted() -> None:
    from cowork.coding.redaction import sanitize

    payload = {"accessTokens": "ghp_live_secret", "refresh_tokens": ["r1"], "token": 12345,
               "apiKeyTokens": True}

    assert sanitize(payload) == {"accessTokens": "[redacted]", "refresh_tokens": "[redacted]",
                                 "token": "[redacted]", "apiKeyTokens": "[redacted]"}


def test_a_private_key_field_is_redacted_as_a_key_and_in_flat_json() -> None:
    from cowork.coding.redaction import sanitize

    # A service account's JSON key file, as an agent might print it.
    key_file = {"type": "service_account", "private_key_id": "0123abcd",
                "private_key": "-----BEGIN PRIVATE KEY-----\nMIIEfake\n-----END PRIVATE KEY-----\n"}

    assert sanitize(key_file) == {"type": "service_account", "private_key_id": "[redacted]",
                                  "private_key": "[redacted]"}
    assert redact_text('{"type": "service_account", "private_key": "-----BEGIN PRIVATE KEY-----"}') == (
        '{"type": "service_account", "private_key": "[redacted]"}'
    )


class _LongText:
    """A value that is no JSON type, whose text runs past the string cut."""

    def __str__(self) -> str:
        return "z" * 9_000


def _cut_cases() -> dict[str, tuple[object, bool, frozenset[str]]]:
    """Each case's value, whether a bound cuts it, and the top-level keys it names."""
    from cowork.coding.redaction import MAX_REDACTION_INPUT_CHARS, MAX_SANITIZED_ITEMS, MAX_SANITIZED_STRING_CHARS

    nested = {"level": 0}
    for level in range(1, 8):
        nested = {"level": level, "inner": nested}
    return {
        "redaction-alone": ({"output": "Authorization: Bearer sk-test-123", "token": "ghp_live"}, False, frozenset()),
        "string-at-the-cut": ({"prompt": "x" * MAX_SANITIZED_STRING_CHARS}, False, frozenset()),
        "string-past-the-cut": ({"prompt": "x" * (MAX_SANITIZED_STRING_CHARS + 1), "kept": "y"}, True,
                                frozenset({"prompt"})),
        # Redaction shrinks the text the redactor read to a few characters,
        # but it never read the tail past its input limit.
        "past-the-redactor-input": ({"reply": "password=" + "x" * MAX_REDACTION_INPUT_CHARS + " tail"}, True,
                                    frozenset({"reply"})),
        "list-past-the-cap": ({"input": {"files": [f"f{index}" for index in range(MAX_SANITIZED_ITEMS + 1)]}}, True,
                              frozenset({"input"})),
        "top-level-keys-past-the-cap": ({f"k{index:03}": index for index in range(MAX_SANITIZED_ITEMS + 2)}, True,
                                        frozenset({"k100", "k101"})),
        "nested-keys-past-the-cap": ({"input": {f"k{index}": index for index in range(MAX_SANITIZED_ITEMS + 1)}},
                                     True, frozenset({"input"})),
        "long-key": ({"input": {"k" * 300: 1}}, True, frozenset({"input"})),
        "too-deep": ({"input": nested}, True, frozenset({"input"})),
        # Twenty full strings spend the budget, so the key after them is dropped.
        "budget": ({"output": ["x" * MAX_SANITIZED_STRING_CHARS] * 20, "after": "y"}, True,
                   frozenset({"output", "after"})),
        # The fill keeps every string whole and leaves 100 characters, which
        # the key's own charge spends, so its value starts with none left.
        "key-spends-the-budget": ({"fill": ["x" * MAX_SANITIZED_STRING_CHARS] * 15 + ["x" * 7_800], "k" * 200: "v"},
                                  True, frozenset({"k" * 200})),
        "no-json-type": ({"input": _LongText()}, True, frozenset({"input"})),
        "top-level-list": ([str(index) for index in range(MAX_SANITIZED_ITEMS + 1)], True, frozenset()),
    }


@pytest.mark.parametrize("name", list(_cut_cases()))
def test_the_reporting_form_returns_what_sanitize_returns_and_names_each_cut(name: str) -> None:
    from cowork.coding.redaction import sanitize, sanitize_reporting_cuts

    value, cut, keys = _cut_cases()[name]
    report = sanitize_reporting_cuts(value=value)

    assert report.value == sanitize(value)
    assert (report.cut, report.cut_keys) == (cut, keys)


def test_redaction_alone_is_no_cut() -> None:
    from cowork.coding.redaction import sanitize_reporting_cuts

    report = sanitize_reporting_cuts(value={"output": "Authorization: Bearer sk-test-123", "api_key": "sk-live"})

    assert report.value == {"output": "Authorization: Bearer [redacted]", "api_key": "[redacted]"}
    assert (report.cut, report.cut_keys) == (False, frozenset())


@pytest.mark.parametrize(("text", "redacted"), [
    ('{"content": "Authorization: Bearer sk-test-123", "n": 1}', '{"content": "Authorization: Bearer [redacted]", "n": 1}'),
    ("the line `Authorization: Bearer sk-test-123`.", "the line `Authorization: Bearer [redacted]`."),
    ("(token=abc123)", "(token=[redacted])"),
    ('("password=abc")', '("password=[redacted]")'),
    ("[token=abc] {secret=abc} <api_key=abc> 'token=abc'", "[token=[redacted]] {secret=[redacted]} <api_key=[redacted]> 'token=[redacted]'"),
    # A JSON-escaped quote is one closer, with its backslash, and counts as a quote.
    ('{"cmd": "curl -H \\"Authorization: Bearer sk-1\\" x"}', '{"cmd": "curl -H \\"Authorization: Bearer [redacted]\\" x"}'),
    ('{"cmd": "echo \\\\\\"password=abc\\\\\\""}', '{"cmd": "echo \\\\\\"password=[redacted]\\\\\\""}'),
    # A full stop needs no opener.
    ("Set password=hunter2.", "Set password=[redacted]."),
    ("api_key=abc.def.ghi", "api_key=[redacted]"),
])
def test_an_unquoted_value_keeps_the_closers_whose_openers_stand_before_its_label(text: str, redacted: str) -> None:
    assert redact_text(text) == redacted


@pytest.mark.parametrize(("text", "redacted"), [
    ("password=MyP@ss.)", "password=[redacted]"),
    ("password=MyP@ss)", "password=[redacted]"),
    ("token=abc'", "token=[redacted]"),
    ('secret=abc"}', "secret=[redacted]"),
    ("api_key=abc]>", "api_key=[redacted]"),
    # The opener on an earlier line, or after the label, belongs to other text.
    ("(see below)\npassword=MyP@ss)", "(see below)\npassword=[redacted]"),
    ("(see below)\r\npassword=MyP@ss)", "(see below)\r\npassword=[redacted]"),
    ("password=MyP@ss) (note)", "password=[redacted] (note)"),
    # A closer with no opener ends the kept closers, so the full stop before it goes too.
    ('"password=MyP@ss.)"', '"password=[redacted]"'),
])
def test_a_closer_whose_opener_is_not_before_its_label_on_the_line_is_redacted_with_the_value(
    text: str, redacted: str,
) -> None:
    assert redact_text(text) == redacted
    assert "MyP@ss" not in redact_text(text)


@pytest.mark.parametrize("text", ['password="hunter2"', "password='hunter2'", "secret=`hunter2`", "token=(hunter2)", 'password="hunter2".'])
def test_a_quoted_or_bracketed_value_is_redacted_whole(text: str) -> None:
    assert redact_text(text) == text.split("=")[0] + "=[redacted]"
    assert "hunter2" not in redact_text(text)


@pytest.mark.parametrize(("text", "redacted"), [
    ("Authorization: Basic dXNlcjpwYXNz", "Authorization: Basic [redacted]"),
    ("authorization: basic dXNlcjpwYXNz", "authorization: basic [redacted]"),
    ("SECRET_KEY=abc123", "SECRET_KEY=[redacted]"),
    ("export AWS_SECRET_ACCESS_KEY=wJalrXUtnFEMI", "export AWS_SECRET_ACCESS_KEY=[redacted]"),
    ("secret-access-key: wJalrXUtnFEMI", "secret-access-key: [redacted]"),
    ("PRIVATE_KEY=abc123", "PRIVATE_KEY=[redacted]"),
    ("privatekey: abc123", "privatekey: [redacted]"),
])
def test_basic_credentials_secret_keys_and_private_keys_are_redacted(text: str, redacted: str) -> None:
    assert redact_text(text) == redacted


@pytest.mark.parametrize("text", [
    "db:\n  password:\n    value: hunter2\n",
    "DB_PASSWORD=\nDB_HOST=localhost\n",
    "token:\r\n  name: build\n",
])
def test_a_label_with_no_value_never_takes_the_next_lines_text(text: str) -> None:
    assert redact_text(text) == text


@pytest.mark.parametrize("output", [
    {"stdout": "Authorization: Bearer sk-test-123", "stderr": ""},
    {"content": "Authorization: Bearer sk-test-123\n"},
    {"stdout": "Authorization: Bearer sk-test-123\nthe next line", "stderr": ""},
    {"stdout": "API_KEY=sk-1\nTOKEN=sk-2\n"},
    {"stdout": 'curl -H "Authorization: Bearer sk-test-123" example.test'},
    {"text": "the line `Authorization: Bearer sk-test-123`.\r\n\tdone"},
    {"stdout": '("password=sk-1")\nnext'},
    {"cmd": 'echo "password=sk-1\\" done'},
    # Each whitespace the value ends at, which JSON escapes.
    *({"stdout": f"password=sk-1{space}next", "stderr": ""} for space in "\n\r\t\f\v\x1c\x1d\x1e\x1f"),
    # A URL's password, curl's user option, a .netrc entry, a login option and an XML element.
    {"stdout": "postgres://app:sk-1@db/x\nmail me@example.test"},
    {"stdout": "curl -u user:sk-1 https://x\nnext: y"},
    {"stdout": "curl -u sk-1\nHost: y"},
    {"stdout": 'curl -u "CORP\\jdoe:sk-1" https://x'},
    {"stdout": "machine h\n  login u\n  password sk-1\nmachine h2 login u2 password sk-2"},
    {"stdout": "docker login -u ci -p sk-1 registry.example.test\nLogin Succeeded"},
    {"stdout": "<password>sk-1</password>\n<id>x</id>"},
    # Variables' names, each kept before an escaped line break.
    {"stdout": 'token = os.environ["X"]\nAuthorization: Bearer $TOKEN\napi_key=settings.api_key\nnext'},
    {"stdout": 'curl -H "Authorization: Bearer $TOKEN" x\n{"Authorization": "Bearer " + token}\n'},
    {"stdout": 'curl -H \'Authorization: Bearer \'"$TOKEN" x\nClient(\n    access_token=token\n)\napi_key = token\n\nbody = 1'},
    # Numbers a longer label keeps, each before an escaped line break.
    {"stdout": "TOKEN_TTL=3600\nPASSWORD_MIN_LENGTH=12\n"},
])
def test_a_second_redaction_of_an_outputs_stored_json_text_changes_nothing(output: dict[str, str]) -> None:
    # The hook mapping stores a tool's sanitized output as JSON text, and the stream sanitizes that text again.
    from cowork.coding.redaction import sanitize

    stored = json.dumps(sanitize(output), ensure_ascii=False)

    assert redact_text(stored) == stored
    assert "sk-" not in stored


@pytest.mark.parametrize(("text", "redacted"), [
    ("Authorization: Bearer [redacted]sk-live-1", "Authorization: Bearer [redacted]"),
    ('token=[redacted]"sk-live-1', "token=[redacted]"),
    ("token=[redacted]\\nTOKEN=sk-live-1", "token=[redacted]\\nTOKEN=[redacted]"),
    ("token=[redacted]\\fTOKEN=sk-live-1", "token=[redacted]\\fTOKEN=[redacted]"),
    ("token=[redacted]\\\\nsk-live-1", "token=[redacted]"),
])
def test_text_after_a_redacted_marker_that_is_not_a_closer_or_line_break_is_redacted(text: str, redacted: str) -> None:
    assert redact_text(text) == redacted


def test_a_long_run_of_redacted_lines_comes_back_unchanged() -> None:
    """Each marker ends before its escaped line break, so the scan reads the
    next line itself and never nests a call per line."""
    from cowork.coding.redaction import sanitize

    text = "token=[redacted]\\n" * 2_000

    assert redact_text(text) == text
    assert sanitize({"prompt": text})["prompt"] == text[:8_192]


@pytest.mark.parametrize(("text", "redacted"), [
    ("https://user:p4ss@host/path", "https://user:[redacted]@host/path"),
    ("postgres://app:p4ss@db:5432/x", "postgres://app:[redacted]@db:5432/x"),
    ("redis://:p4ss@localhost:6379/0", "redis://:[redacted]@localhost:6379/0"),
    ("https://__token__:p4ss@pypi.example.test/simple", "https://__token__:[redacted]@pypi.example.test/simple"),
    ("(postgresql://app:p4ss@db/app)", "(postgresql://app:[redacted]@db/app)"),
    # The host follows the last @ before it, as a URL parser reads the URL.
    ("postgres://app:p@ss@db/x", "postgres://app:[redacted]@db/x"),
    # A backslash counts as a slash, and JSON text may escape a slash.
    ("https:\\\\u:p4ss@host/x", "https:\\\\u:[redacted]@host/x"),
    ('{"url": "https:\\/\\/u:p4ss@host\\/x"}', '{"url": "https:\\/\\/u:[redacted]@host\\/x"}'),
])
def test_a_urls_password_is_redacted_and_its_scheme_user_and_host_are_kept(text: str, redacted: str) -> None:
    assert redact_text(text) == redacted


@pytest.mark.parametrize(("text", "redacted"), [
    ("curl -u user:p4ss https://x", "curl -u user:[redacted] https://x"),
    ("curl --user user:p4ss https://x", "curl --user user:[redacted] https://x"),
    ("curl --user=user:p4ss https://x", "curl --user=user:[redacted] https://x"),
    ("curl -u 'user:p4ss' https://x", "curl -u 'user:[redacted]' https://x"),
    ("curl --ntlm -u 'CORP\\jdoe:p4ss' https://x", "curl --ntlm -u 'CORP\\jdoe:[redacted]' https://x"),
    # With no password, curl asks for one, and the user may be the credential itself.
    ("curl -u sk_test_123: https://x", "curl -u [redacted]: https://x"),
    ("curl -u ghp_x https://x", "curl -u [redacted] https://x"),
    # A backslash before a line break carries the command on to the next line.
    ("curl https://x \\\n  -u user:p4ss", "curl https://x \\\n  -u user:[redacted]"),
])
def test_curls_user_option_has_its_password_redacted_or_else_its_user(text: str, redacted: str) -> None:
    assert redact_text(text) == redacted


@pytest.mark.parametrize(("text", "redacted"), [
    ("machine host login me password p4ss", "machine host login me password [redacted]"),
    ("machine api.example.test\n  login dev\n  password p4ss\n",
     "machine api.example.test\n  login dev\n  password [redacted]\n"),
    ("docker login -u ci -p p4ss registry.example.test", "docker login -u ci -p [redacted] registry.example.test"),
    ("docker login --password p4ss registry.example.test", "docker login --password [redacted] registry.example.test"),
])
def test_a_netrc_password_and_a_login_commands_password_option_are_redacted(text: str, redacted: str) -> None:
    assert redact_text(text) == redacted


@pytest.mark.parametrize(("text", "redacted"), [
    ("<password>p4ss</password>", "<password>[redacted]</password>"),
    ("<apiKey>x</apiKey>", "<apiKey>[redacted]</apiKey>"),
    ('<db:password type="plain">p4ss</db:password>', '<db:password type="plain">[redacted]</db:password>'),
    ("<server>\n  <username>deploy</username>\n  <password>p4ss</password>\n</server>",
     "<server>\n  <username>deploy</username>\n  <password>[redacted]</password>\n</server>"),
])
def test_an_xml_elements_text_is_redacted_when_its_name_holds_a_sensitive_word(text: str, redacted: str) -> None:
    assert redact_text(text) == redacted


@pytest.mark.parametrize(("text", "redacted"), [
    ("Authorization: token ghp_x", "Authorization: token [redacted]"),
    ("//npm.pkg.example.test/:_auth=ZGV2OmFiYw==", "//npm.pkg.example.test/:_auth=[redacted]"),
    ("//registry.npmjs.org/:_authToken=npm_abc", "//registry.npmjs.org/:_authToken=[redacted]"),
    ("PRIVATE_KEY_PASSPHRASE=x", "PRIVATE_KEY_PASSPHRASE=[redacted]"),
    ("DB_PASSWORD_FILE=/run/secrets/db", "DB_PASSWORD_FILE=[redacted]"),
    ("  .dockerconfigjson: eyJhdXRocyI6e319", "  .dockerconfigjson: [redacted]"),
    ('{"auths": {"registry.example.test": {"auth": "Y2k6YWJj"}}}',
     '{"auths": {"registry.example.test": {"auth": "[redacted]"}}}'),
    ("client-key-data: LS0t", "client-key-data: [redacted]"),
    ("  tls.key: LS0t", "  tls.key: [redacted]"),
    ("sendemail.smtppass=p4ss", "sendemail.smtppass=[redacted]"),
])
def test_githubs_token_scheme_and_more_credential_labels_are_redacted(text: str, redacted: str) -> None:
    assert redact_text(text) == redacted


_SIGN_ON = "https://github.com/orgs/example/sso?authorization_request="


@pytest.mark.parametrize("text, redacted", [
    (f"To access this repository, visit {_SIGN_ON}AB12-cd_34 and try again.",
     f"To access this repository, visit {_SIGN_ON}AB12-cd_34 and try again."),
    # A GitHub Enterprise host sends the same link, and the host isn't checked.
    ("https://github.example.test/orgs/example/sso?authorization_request=AB12",
     "https://github.example.test/orgs/example/sso?authorization_request=AB12"),
    # Every credential beside it goes.
    (f"{_SIGN_ON}AB12&token=p4ss", f"{_SIGN_ON}AB12&token=[redacted]"),
    (f"{_SIGN_ON}AB12#access_token=p4ss", f"{_SIGN_ON}AB12#access_token=[redacted]"),
    ("https://jdoe:p4ss@github.com/orgs/example/sso?authorization_request=AB12",
     "https://jdoe:[redacted]@github.com/orgs/example/sso?authorization_request=AB12"),
    # The label anywhere else, and a value that no link holds.
    ("authorization_request=p4ss", "authorization_request=[redacted]"),
    ("X-Authorization-Request: p4ss", "X-Authorization-Request: [redacted]"),
    ("https://example.test/login?authorization_request=p4ss", "https://example.test/login?authorization_request=[redacted]"),
    (f"{_SIGN_ON}Basic cDRzcw==", f"{_SIGN_ON}Basic [redacted]"),
    (f"{_SIGN_ON}\np4ss", f"{_SIGN_ON}\n[redacted]"),
])
def test_only_the_request_of_a_sign_on_link_is_kept(text: str, redacted: str) -> None:
    assert redact_text(text) == redacted


@pytest.mark.parametrize("label", [
    "authorization", "api_key", "apikey", "access_token", "token", "password", "secret_key", "secret_access_key",
    "secret", "private_key", "cookie", "dockerconfigjson", "dockercfg", "client-key-data", "tls.key", "smtppass",
    "_auth",
])
def test_every_label_word_is_read_in_either_case(label: str) -> None:
    """The label scan skips any position whose letter starts no label word,
    so each word's first letter must stay in that set."""
    for text in (f"{label}=v4lue", f"{label.upper()}: v4lue"):
        assert redact_text(text) == text.replace("v4lue", "[redacted]")


def test_docker_and_npm_auth_keys_are_redacted_by_name() -> None:
    from cowork.coding.redaction import sanitize

    payload = {"auths": {"registry.example.test": {"auth": "Y2k6YWJj"}}, "//r.example.test/:_auth": "ZGV2",
               ".dockerconfigjson": "eyJhdXRocyI6e319", "author": "Dev", "oauth_provider": "github"}

    assert sanitize(payload) == {"auths": {"registry.example.test": {"auth": "[redacted]"}},
                                 "//r.example.test/:_auth": "[redacted]", ".dockerconfigjson": "[redacted]",
                                 "author": "Dev", "oauth_provider": "github"}


@pytest.mark.parametrize("text", [
    # A URL with a user and no password, and user@host in an email or an ssh target.
    "https://user@example.test/path",
    "ssh://git@github.com:22/acme/app.git",
    "http://host.example.test:8080/path?email=me@example.test",
    "Mail dev@example.test, or run ssh dev@host.example.test -p 2222.",
    "git clone git@github.com:acme/app.git",
    # curl's -u in prose, and -u or -p outside curl and login commands.
    "Pass `curl -u` a user and a password.",
    "With curl -u, curl sends Basic auth.",
    "curl -s https://example.test | sort -u",
    "curl -s https://example.test && git push -u origin main",
    "git push -u origin main",
    "docker run -u 1000:1000 -p 8080:80 app",
    "WARNING! Using --password via the CLI is insecure. Use --password-stdin.",
    # XML elements that hold a count, a sentence, a placeholder or nothing.
    "<token-count>1200</token-count>",
    "<inputTokens>812</inputTokens>",
    "<title>Reset your password</title>",
    "Enter <password> when asked.",
    "<password></password>",
    # The word password in a sentence, numbers after a longer label, and names that only start with a label word.
    "The password is stored in Vault.",
    "Use machine learning to flag a weak password.",
    "TOKEN_TTL=3600\nPASSWORD_MIN_LENGTH=12\nSECRET_ROTATION_DAYS=90\n",
    "token_count: 812",
    "tokens: 1200",
    "tokenizer: cl100k_base",
    "__author__ = 'Dev'",
    '{"author": "Dev", "auth": {"type": "basic"}}',
])
def test_text_near_the_credential_shapes_with_no_secret_comes_back_unchanged(text: str) -> None:
    assert redact_text(text) == text


#: A key as long as a real one, for a place where a name belongs.
_LONG_KEY = "ghp_" + "a1" * 18


@pytest.mark.parametrize("text", [
    # A lookup by name.
    'token = os.environ["X"]',
    "token = os.environ['X']\n",
    'token = os.environ.get("X")',
    'token = os.getenv("X")  # from the shell',
    'api_key = os.getenv("API_KEY", "")',
    'api_key = os.environ.get("API_KEY", DEFAULT_KEY)',
    'api_key = os.environ.get("API_KEY") or os.environ.get("OTHER_KEY") or ""',
    'token = process.env.SLACK_BOT;',
    'token: process.env["SLACK_BOT"],',
    'password = config["db_password"]',
    'token = os.environ["X"].strip()',
    'token = os.environ.get("X", "").strip()',
    'token = os.environ["X"] if mode == "dev" else None',
    "token = process.env.X || ``;",
    # A setting read off its object.
    "api_key=settings.api_key",
    "Client(token=self._token)",
    "password=args.db.password,",
    "api_key=settings.api_key.get_secret_value()",
    # A variable with the label's own name.
    "client = WebClient(token=token)",
    'WebClient(token=token).chat_postMessage(channel="#eng", text="Out")',
    "Client(api_key=api_key)",
    "Client(aws_secret_access_key=aws_secret_access_key, client_secret=client_secret)",
    "Client(bot_token=token)",
    "new Client({ apiKey: apiKey })",
    "token = token.strip()\n",
    "self.token = token\n        self.name = name",
    "self.token = token\n        connect(self)",
    "self.token = token\n\n    def connect(self):",
    # A variable named ``token`` that ends its line, with a line of code or a key after it.
    "client = WebClient(\n    token=token\n)",
    "new Client({\n  token: token\n});",
    "Client(\n    access_token=token\n)\nnext",
    'WebClient(\n    token=token\n).chat_postMessage(channel="#eng", text="Out")',
    "access_token = token\nbody = make(rows)",
    "api_key = token\nbody=make(rows)",
    "api_key = token\nrows, total = load()",
    "api_key = token\ncount += 1",
    'api_key = token\nmode="dev"',
    'api_key = token\nrequests.post(url, json=body)',
    'api_key = token\nheaders["X-Mode"] = mode',
    "api_key = token\n# Send the note.",
    "apiKey = token\n// Send the note.",
    "self.api_key = token\n\n    @property\n    def name(self):",
    'self.api_key = token\n\n@app.get("/")',
    "api_key: token\nregion: us",
    "```\napi_key = token\n```\n",
    # The client the value goes to, and its call on the same line.
    'WebClient(token=os.environ["BOT_TOKEN"]).chat_postMessage(channel="#eng", text="Out")',
    "Client(api_key=settings.api_key).items.create(name=title)",
    'Client(api_key=settings.api_key).send(to="dev@example.test", text="Out")',
    "def connect(token=settings.token):",
    # A variable in a command or a string.
    'curl -H "Authorization: Bearer $TOKEN" -X POST https://api.example.test/v1',
    'curl -H "Authorization: Bearer $t" \\\n  https://api.example.test',
    "Authorization: Bearer ${acme}",
    'curl -H "X-Api-Key: $API_KEY" https://api.example.test',
    # A shell word whose first string closes before the variable, which may stand in a string of its own.
    "curl -H 'Authorization: Bearer '$acme -X POST https://api.example.test/v1",
    """curl -H 'Authorization: Bearer '"$acme" https://api.example.test""",
    'curl -H "Authorization: Bearer "$acme https://api.example.test',
    "curl -H 'Authorization: Bearer '${ACME_TOKEN}'' https://api.example.test",
    """curl -H 'Authorization: '"Bearer $acme" https://api.example.test""",
    """curl -H 'Authorization: '"Bearer "'$ACME_TOKEN' https://api.example.test""",
    "curl -H 'Authorization: token '$GH_TOKEN https://api.example.test",
    """curl -H 'Authorization: Basic '"$API_TOKEN" https://api.example.test""",
    "curl -H 'X-Api-Key: '$API_KEY https://api.example.test",
    """curl -H 'X-Api-Key: '"$API_KEY" https://api.example.test""",
    """{"cmd": "curl -H 'Authorization: Bearer '\\"$TOKEN\\" https://api.example.test"}""",
    """curl -d '{"token": "'$ACME_TOKEN'", "text": "Out"}' https://api.example.test""",
    """curl -d '{"token": "'"$ACME_TOKEN"'", "text": "Out"}' https://api.example.test""",
    """curl -d '{"Authorization": "token '$GH_TOKEN'"}' https://api.example.test""",
    'TOKEN="${ACME_TOKEN}" ./run.sh',
    "TOKEN=$ACME_TOKEN\\\n./run.sh",
    "Set `TOKEN=$ACME_TOKEN` or `API_KEY=$ACME_KEY`.",
    "Authorization: token $GH_PAT",
    'Authorization: "Bearer {token}"',
    'f"Authorization: Bearer {self.token}"',
    "f'password={db_password}'",
    """f"api_key={os.environ['KEY']}" """,
    "Authorization: Bearer {{ access_token }}",
    'curl -H "Authorization: Bearer %ACME%" https://api.example.test',
    "password=%DB_PASSWORD%",
    'Authorization = "Bearer $env:TOKEN"',
    "Authorization: `Bearer ${token}`",
    "token: ${{ secrets.TOKEN }}",
    "token: ${{ steps.app-token.outputs.token }}",
    'headers = ["Authorization: Bearer " + token]',
    'url = "https://api.example.test/v1?token=" + token',
    # In JSON text.
    '{"Authorization": "Bearer {token}"}',
    '{"Authorization": "Bearer " + token, "Accept": "*/*"}',
    '{"api_key": "${API_KEY}"}',
    '{"code": "token = os.environ[\\"X\\"]\\nprint(1)"}',
    '{"code": "Client(token=token).post(text=\\"Out\\")\\nadministrationsettings = 1"}',
    # In a URL, a curl or login option, a .netrc entry and an XML element.
    "postgres://app:$DB_PASSWORD@db/x",
    'f"postgres://{user}:{password}@{host}/x"',
    'curl -u "$MAIL:$JIRA_TOKEN" https://jira.example.test',
    'curl -u "$STRIPE_KEY:" https://api.example.test',
    'curl -u "$MAIL":"$JIRA_TOKEN" https://jira.example.test',
    'curl -u dev@example.test:"$JIRA_TOKEN" https://jira.example.test',
    "docker login -u ci -p $DOCKER_TOKEN registry.example.test",
    "machine api.example.test login ci password $API_TOKEN",
    "<password>${env.DB_PASSWORD}</password>",
])
def test_a_variables_name_in_a_secrets_place_is_kept(text: str) -> None:
    assert redact_text(text) == text


@pytest.mark.parametrize("text", [
    *(f"password=settings.db_{word}" for word in (
        "key", "token", "secret", "password", "passwd", "pass", "pwd", "pat", "credential", "credentials", "cookie",
        "auth",
    )),
    *(f"api_key={holder}.api_key" for holder in (
        "self", "this", "cls", "settings", "config", "cfg", "conf", "args", "opts", "options", "env", "secrets",
        "creds", "credentials",
    )),
    *(f"token: ${{{{ {context}.app-login }}}}" for context in (
        "secrets", "vars", "env", "inputs", "github", "steps", "needs", "matrix",
    )),
    *(f'Client(token=token).post({name}="acme")' for name in (
        "channel", "repo", "owner", "project", "team", "database", "table", "method", "to", "subject", "text", "title",
    )),
    *(f"Client(token=token).post({name}=value)" for name in ("channel", "text", "name", "json")),
    *(f'{{"Authorization": "{scheme} $API_TOKEN"}}' for scheme in ("Bearer", "Basic", "token")),
    *(f'{{"Authorization": "{scheme} " + token}}' for scheme in ("Bearer", "Basic", "token")),
    *(f"api_key = token\n{word} x" for word in (
        "return", "yield", "raise", "await", "async", "def", "class", "if", "elif", "for", "while", "with", "except",
        "import", "from", "del", "assert", "break", "continue", "const", "let", "var", "function", "throw",
    )),
    *(f"api_key = token\n\n@cached\n{word} x" for word in ("async", "def", "class")),
])
def test_every_word_that_marks_a_variable_or_an_ordinary_argument_is_read(text: str) -> None:
    assert redact_text(text) == text


@pytest.mark.parametrize(("text", "redacted"), [
    # A string beside the variable: a lookup's default, or one joined to it.
    ('token = os.environ.get("X", "sk-live-abc")', "token = [redacted]"),
    ('token = os.getenv("X", default="sk-live-abc")\nnext', "token = [redacted]\nnext"),
    ('token = os.environ["X"] or "sk-live-abc"', "token = [redacted]"),
    ("token = process.env.X || 'sk-live-abc';", "token = [redacted];"),
    ("token: options.token ?? 'sk-live-abc',", "token: [redacted],"),
    ('token = os.environ["X"] + "sk-live-abc"', "token = [redacted]"),
    ('token=os.environ["X"]+"sk-live-a"+"sk-live-b"', "token=[redacted]"),
    ('token = os.environ["X"] if local else "sk-live-abc"', "token = [redacted]"),
    ('token = os.environ["X"] if mode == "dev" else "sk-live-abc"', "token = [redacted]"),
    ("token = process.env.X ? process.env.X : 'sk-live-abc';", "token = [redacted];"),
    ("token = process.env.X || `sk-live-abc`;", "token = [redacted];"),
    ('token = os.environ.get("X") or ("sk-live-abc")', "token = [redacted]"),
    ('token = os.environ["X"] or (os.environ["Y"]) or "sk-live-abc"', "token = [redacted]"),
    ('token = os.environ["X"].strip() or "sk-live-abc"', "token = [redacted]"),
    ('api_key = settings.api_key or os.getenv("X") or "sk-live abc"', "api_key = [redacted]"),
    ('{"code": "token = os.getenv(\\"X\\", \\"sk-live-abc\\")"}', '{"code": "token = [redacted]"}'),
    ('token = os.getenv("A") or os.getenv("B", "sk-live-abc")', "token = [redacted]"),
    ('token = os.getenv("A", os.getenv("B", "sk-live-abc"))', "token = [redacted]"),
    ("TOKEN=${ACME_TOKEN:-sk-live-abc}", "TOKEN=[redacted]"),
    # Text that touches the variable.
    ("token=$TOKEN-sk-live-abc", "token=[redacted]"),
    ("token=$TOKEN|sk-live-abc", "token=[redacted]"),
    ("Authorization: Bearer $TOKEN/sk-live-abc", "Authorization: Bearer [redacted]"),
    ('token="$TOKEN"sk-live-abc', "token=[redacted]"),
    # An argument of the next call with no name, a name that isn't plainly ordinary, or a key's length.
    ('Client(token=os.environ["X"]).unlock(phrase="hunter2")', "Client(token=[redacted])"),
    ('Client(token=os.environ["X"]).login("hunter2")', "Client(token=[redacted])"),
    ('Client(token=os.environ["X"]).login(pw="hunter2")', "Client(token=[redacted])"),
    (f'Client(token=os.environ["X"]).post(channel="{_LONG_KEY}")', "Client(token=[redacted])"),
    (f'Client(token=os.environ["X"]).post(text="{"a" * 16}")', "Client(token=[redacted])"),
    # A string that may hold a secret under an ordinary name.
    ('Client(token=os.environ["X"]).get(url="https://h/?k=sk-live-abc")', "Client(token=[redacted])"),
    ('Client(token=os.environ["X"]).get(id="sk-live-abc12")', "Client(token=[redacted])"),
    ('Client(token=os.environ["X"]).open(name="hunter2")', "Client(token=[redacted])"),
    ('Client(token=os.environ["X"]).unlock(to="hunter2")', "Client(token=[redacted])"),
    ('Client(token=os.environ["X"]).post(channel="?k=sk-live-abc")', "Client(token=[redacted])"),
    ('Client(token=os.environ["X"]).post(text="?sk-live-abc")', "Client(token=[redacted])"),
    ('Client(token=os.environ["X"]).post(text="k=sk-live-abc")', "Client(token=[redacted])"),
    ('Client(token=os.environ["X"]).post(text="//sk-live-abc@h")', "Client(token=[redacted])"),
    ('Client(token=token).post(text="password:hunter")', "Client(token=[redacted])"),
    ('token = os.environ.get("X").hunter2', "token = [redacted]"),
    # A labeled secret later on the line.
    ('Client(token=os.environ["X"], password="hunter2")', 'Client(token=os.environ["X"], password=[redacted]'),
    ('Client(token=os.environ["X"]).post(text="password=hunter2")', "Client(token=[redacted])"),
    ('secret: "Bearer $API_KEY = sk-live-abc"', 'secret: [redacted] $API_KEY = [redacted]"'),
    ('secret: "Bearer $API_KEY\n: sk-live-abc"', 'secret: [redacted] $API_KEY\n: [redacted]"'),
    # A key where a name belongs.
    ('token = os.environ["AKIAIOSFODNN7EXAMPLE"]', "token = [redacted]"),
    (f'token = os.getenv("{_LONG_KEY}")', "token = [redacted]"),
    (f"Authorization: Bearer {{{_LONG_KEY}}}", "Authorization: Bearer [redacted]"),
    (f"token: ${{{{ secrets.{_LONG_KEY} }}}}", f"token: [redacted] secrets.{_LONG_KEY} }}}}"),
    # A value that could be a name or a secret.
    ("password=$ecret", "password=[redacted]"),
    ("password=$uper_secret", "password=[redacted]"),
    ("password=$UNSHINE", "password=[redacted]"),
    ("password={hunter2}", "password=[redacted]"),
    ("password=summer.password", "password=[redacted]"),
    ("password=settings.hunter2", "password=[redacted]"),
    ('password = os.environ["hunter2"]', "password = [redacted]"),
    ("token=slack_token", "token=[redacted]"),
    ("Client(token=slack_token.strip())", "Client(token=[redacted]))"),
    ('WebClient(token=slack_token).chat_postMessage(channel="#eng", text="Out")', 'WebClient(token=[redacted], text="Out")'),
    # A label's own name that is also a weak password, in another case, or with text after it.
    ("password=password", "password=[redacted]"),
    ("db_password=db_password", "db_password=[redacted]"),
    ("jwt_secret=secret", "jwt_secret=[redacted]"),
    ("API_TOKEN=token", "API_TOKEN=[redacted]"),
    ("token=token-sk-live-abc", "token=[redacted]"),
    ("token=token2", "token=[redacted]"),
    ("token: token ghp_abc", "token: token [redacted]"),
    ("token = token\nsk-live-abc", "token = token\n[redacted]"),
    # The line after a variable named ``token`` that could be a scheme's token.
    ("access_token = token\nsk-live-abc", "access_token = token\n[redacted]"),
    ("Authorization: token\nsk-live-abc, next", "Authorization: token\n[redacted], next"),
    ("Authorization: token\nreturn/abc", "Authorization: token\n[redacted]"),
    ("Authorization: token\nhunter2,sk-live-abc", "Authorization: token\n[redacted],sk-live-abc"),
    ("Authorization: token\nc2VjcmV0==", "Authorization: token\n[redacted]"),
    ("token: token\nc2VjcmV0= next", "token: token\n[redacted] next"),
    ("'Authorization: token\nc2VjcmV0='", "'Authorization: token\n[redacted]'"),
    ("Client(\n  token=token\n)hunter2", "Client(\n  token=token\n[redacted]"),
    ('Client(\n  token=token\n).login("hunter2")', "Client(\n  token=token\n[redacted]"),
    ("token: token\n@hunter2 next", "token: token\n[redacted] next"),
    ("token: token\n#hunter2", "token: token\n[redacted]"),
    ("token: token\n```hunter2", "token: token\n[redacted]"),
    (f"token: token\n{_LONG_KEY}: next", "token: token\n[redacted] next"),
    ("api_key = token", "api_key = [redacted]"),
    ("Authorization: Basic $ecret", "Authorization: Basic [redacted]"),
    # A shell word that joins a literal, before or after a variable.
    ("""curl -H 'Authorization: Bearer '"hunter2" x""", "curl -H 'Authorization: Bearer [redacted] x"),
    ("curl -H 'Authorization: Bearer '$TOKEN'hunter2' x", "curl -H 'Authorization: Bearer [redacted] x"),
    ("""curl -H 'Authorization: Bearer '"$TOKEN"hunter2 x""", "curl -H 'Authorization: Bearer [redacted] x"),
    ("curl -H 'Authorization: Bearer '$'hunter2' x", "curl -H 'Authorization: Bearer [redacted] x"),
    ("""curl -H 'Authorization: token '"hunter2" x""", "curl -H 'Authorization: token [redacted] x"),
    ("curl -H 'Authorization: Basic '$ecret x", "curl -H 'Authorization: Basic [redacted] x"),
    ("""curl -H 'X-Api-Key: '"hunter2" x""", "curl -H 'X-Api-Key: [redacted] x"),
    ("""curl -H 'X-Api-Key: '"$API_KEY"'hunter2' x""", "curl -H 'X-Api-Key: [redacted] x"),
    ("password=''$ecret", "password=[redacted]"),
    ('auth = "Authorization: Basic " + b64encode(b"me:hunter2")', 'auth = "Authorization: Basic [redacted] + b64encode(b"me:hunter2")'),
    ('password="+hunter2 x"', 'password=[redacted] x"'),
    # The same places in JSON text, a URL, an option, a .netrc entry and an XML element.
    ('{"Authorization": "Bearer sk-live-abc"}', '{"Authorization": "[redacted]"}'),
    ('{"Authorization": "Bearer " + "sk-live-abc"}', '{"Authorization": "[redacted]" + "sk-live-abc"}'),
    ('{"Authorization": "Bearer " + token + "sk-live-abc"}', '{"Authorization": "[redacted]" + token + "sk-live-abc"}'),
    ('{"Authorization": "Basic " + b64encode(b"me:hunter2")}', '{"Authorization": "[redacted]" + b64encode(b"me:hunter2")}'),
    ('{"password": "$ecret"}', '{"password": "[redacted]"}'),
    ('{"token": "$TOKEN-sk-live-abc"}', '{"token": "[redacted]"}'),
    ("""-d '{"token": "'$TOKEN'hunter2"}'""", """-d '{"token": "[redacted]"}'"""),
    ("""-d '{"token": "'"$TOKEN"'hunter2"}'""", """-d '{"token": "[redacted]"$TOKEN"'hunter2"}'"""),
    ("""-d '{"token": "hunter2'$TOKEN'"}'""", """-d '{"token": "[redacted]"}'"""),
    ("""-d '{"token": "hunter2'"$TOKEN"'"}'""", """-d '{"token": "[redacted]"$TOKEN"'"}'"""),
    ("postgres://app:$ecret@db/x", "postgres://app:[redacted]@db/x"),
    ("curl -u 'me:$ecret' https://x", "curl -u 'me:[redacted]' https://x"),
    ('curl -u "$MAIL:hunter2" https://x', 'curl -u "$MAIL:[redacted]" https://x'),
    ('curl -u "sk-live-abc":"$ecret" https://x', 'curl -u "[redacted]":"$ecret" https://x'),
    ('curl -u "sk-live-abc" https://x', 'curl -u "[redacted]" https://x'),
    ("docker login -p '$ecret' x", "docker login -p '[redacted]' x"),
    ("machine h login me password $ecret", "machine h login me password [redacted]"),
    ("<password>$ecret</password>", "<password>[redacted]</password>"),
])
def test_a_secret_beside_a_variable_or_shaped_like_one_is_redacted(text: str, redacted: str) -> None:
    assert redact_text(text) == redacted


def _fill(unit: str, head: str = "") -> str:
    from cowork.coding.redaction import MAX_REDACTION_INPUT_CHARS

    return (head + unit * (MAX_REDACTION_INPUT_CHARS // len(unit) + 1))[:MAX_REDACTION_INPUT_CHARS]


@pytest.mark.parametrize("text", [
    _fill("token_"),
    _fill("curl -u "),
    _fill("login -p "),
    _fill(" login y", head="machine x"),
    _fill("a", head="<password "),
    _fill("_auth", head='"'),
    _fill("a:", head="://"),
    _fill("/sso?authorization_request=a"),
], ids=["joined-label-words", "curl-user-options", "login-password-options", "netrc-logins", "xml-attributes",
        "json-auth-key", "url-colons", "sign-on-links"])
def test_runs_that_could_backtrack_are_read_in_linear_time(text: str) -> None:
    """Each takes tens of milliseconds. With no bound on the words joined to a
    label, the run of joined words took about three minutes."""
    import time

    started = time.perf_counter()
    redact_text(text)
    assert time.perf_counter() - started < 1.0


@pytest.mark.parametrize("text", [
    _fill("a.", head="token=self."),
    _fill("A_", head="token=$"),
    _fill('token=a.get("A", '),
    _fill(' or os.environ["X"]', head='token=os.environ["X"]'),
    _fill(").a(b=c", head='token=os.environ["X"]'),
    _fill(" ", head='token=os.environ["X"]'),
    _fill('.a(text="b")', head='token=os.environ["X"])'),
    _fill('.a(text="token:$TOKEN")', head='token=os.environ["X"])'),
    _fill('.get(url="token=$TOKEN")', head='token=os.environ["X"])'),
    _fill(" if token=settings.token if b else settings.token", head="token=settings.token"),
    _fill("\n", head="token=token"),
    _fill("a,", head="token=token\n"),
    _fill("token=token\n)\n"),
], ids=["dotted-names", "variable-name", "open-lookups", "joined-lookups", "chained-calls", "spaces-after-a-lookup",
        "chained-calls-with-a-string", "chained-calls-with-a-label", "chained-calls-with-a-labeled-url",
        "joined-settings-with-a-label", "lines-after-a-name", "joined-names-after-a-name", "names-that-end-their-line"])
def test_runs_of_names_and_lookups_are_read_in_linear_time(text: str) -> None:
    import time

    started = time.perf_counter()
    redact_text(text)
    assert time.perf_counter() - started < 1.0


def test_a_schemes_token_ends_at_a_backslash_while_another_value_keeps_it() -> None:
    # A bearer, basic or token scheme's token (RFC 6750's b64token, or
    # base64) holds no backslash, so a shell string's ``\n`` after it stays.
    assert redact_text("printf 'line one\\nAuthorization: Bearer sk-test-123\\nline three\\n'") == (
        "printf 'line one\\nAuthorization: Bearer [redacted]\\nline three\\n'"
    )
    assert redact_text("Authorization: Basic dXNlcjpwYXNz\\tnext") == "Authorization: Basic [redacted]\\tnext"
    assert redact_text("Authorization: token ghp_abc\\nnext") == "Authorization: token [redacted]\\nnext"
    # A password may hold a backslash, so it is redacted whole.
    assert redact_text("password=ab\\cd") == "password=[redacted]"
    assert redact_text("DB_PASSWORD=p\\nq") == "DB_PASSWORD=[redacted]"
