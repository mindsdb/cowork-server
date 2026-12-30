import pytest

from cowork.draft_host.token import DraftTokenError, issue_draft_token, verify_draft_token
from cowork.preview_host.capability import Capability, CapabilityError, CapabilityKeys, app_label

DRAFT = {"proj": "local", "art": "a" * 32}
ASSET = {"token": "t", "file": "", "page": "index.html"}


def test_issue_and_verify_round_trip():
    keys = CapabilityKeys(b"k" * 32)
    label, token = keys.issue("draft", DRAFT)
    assert keys.verify(token) == Capability(label=label, source="draft", ref=DRAFT)


def test_label_is_one_dns_label_and_stable_per_source():
    keys = CapabilityKeys(b"k" * 32)
    first, _ = keys.issue("draft", DRAFT)
    again, _ = keys.issue("draft", DRAFT)
    other, _ = keys.issue("draft", {"proj": "local", "art": "b" * 32})
    as_asset, _ = keys.issue("asset", ASSET)
    assert first == again
    assert len({first, other, as_asset}) == 3
    assert len(first) == 26 and first.isalnum() and first == first.lower()


def test_another_key_refuses_the_token():
    _, token = CapabilityKeys(b"k" * 32).issue("draft", DRAFT)
    with pytest.raises(CapabilityError) as caught:
        CapabilityKeys(b"x" * 32).verify(token)
    assert caught.value.reason == "signature"


@pytest.mark.parametrize("token", ["", "v1.", "v2.a.b", "v1.a.b.c", "x" * 5000, "v1.é.x", "v1.a.é"])
def test_malformed_tokens(token):
    with pytest.raises(CapabilityError) as caught:
        CapabilityKeys(b"k" * 32).verify(token)
    assert caught.value.reason in {"malformed", "signature"}


def test_unknown_source_and_missing_fields_are_refused_at_issue():
    keys = CapabilityKeys(b"k" * 32)
    with pytest.raises(CapabilityError):
        keys.issue("serve", ASSET)
    with pytest.raises(CapabilityError):
        keys.issue("revision", DRAFT)
    with pytest.raises(CapabilityError):
        keys.issue("asset", {"token": "t", "file": "", "page": ""})


def test_a_cloud_draft_token_is_refused():
    cloud = issue_draft_token(env="x", sub="s", org="o", proj="p", art="a", keys={"k": "k" * 32}, kid="k")
    with pytest.raises(CapabilityError):
        CapabilityKeys(b"k" * 32).verify(cloud)


def test_a_desktop_capability_is_refused_by_the_cloud_checker():
    _, token = CapabilityKeys(b"k" * 32).issue("draft", DRAFT)
    with pytest.raises(DraftTokenError):
        verify_draft_token(token, env="x", keys={"k": "k" * 32})


def test_a_long_non_ascii_name_still_verifies():
    keys = CapabilityKeys(b"k" * 32)
    ref = {"token": "t", "file": "\u0436" * 255, "page": "\u4e2d" * 255}
    _, token = keys.issue("project_asset", ref)
    assert token.isascii()
    assert keys.verify(token).ref == ref


def test_an_apps_label_outlives_the_key_and_differs_per_folder():
    ref = {"token": "t", "label": app_label("/p/.anton/artifacts/one")}
    first, token = CapabilityKeys(b"k" * 32).issue("app", ref)
    after_restart, _ = CapabilityKeys(b"x" * 32).issue("app", ref)
    assert first == after_restart == ref["label"]
    assert first != app_label("/p/.anton/artifacts/two")
    assert len(first) == 26 and first.isalnum() and first == first.lower()
    assert CapabilityKeys(b"k" * 32).verify(token) == Capability(label=first, source="app", ref=ref)


@pytest.mark.parametrize("label", ["", "a", "A" * 26, "a" * 25 + ".", "a" * 27])
def test_an_app_label_that_is_no_label_is_refused(label):
    with pytest.raises(CapabilityError):
        CapabilityKeys(b"k" * 32).issue("app", {"token": "t", "label": label})
