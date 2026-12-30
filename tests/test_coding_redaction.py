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
