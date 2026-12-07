"""End-of-turn publish reconciliation: phases, budget, ordering, guards.

Publishing happens inline after the turn's try/finally, so every guard here is
about not holding a finished turn open longer than a bounded time.
"""
from __future__ import annotations

import json
import os

import pytest

from cowork.db.scoped import LOCAL_SCOPE, TenantScope
from cowork.services import artifact_autopublish as ap
from cowork.services import artifact_locks as locks

ORG_SCOPE = TenantScope(org_mode=True, org_id="org-1", user_id="user-1")
PROJECT_ID = "project-1"


def _make(base, slug, *, files: dict[str, str], meta: dict):
    folder = base / slug
    folder.mkdir(parents=True, exist_ok=True)
    for rel, body in files.items():
        path = folder / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
    (folder / "metadata.json").write_text(json.dumps(meta))
    return folder


@pytest.fixture
def base(tmp_path):
    root = tmp_path / "org-1" / "proj" / ".anton" / "artifacts"
    root.mkdir(parents=True)
    return root


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setattr(ap, "_is_enabled", lambda scope: True)


@pytest.fixture
def publish_url(monkeypatch):
    monkeypatch.setattr(ap, "_publish_url", lambda scope: "https://api.staging.mindshub.ai")


@pytest.fixture
def key(monkeypatch):
    class FakeKey:
        instance_id = "inst-1"
        revoked = False

        def __init__(self, *a, **kw):
            pass

        async def get(self):
            return "turnkey-1"

        async def revoke(self):
            FakeKey.revoked = True

    FakeKey.revoked = False
    monkeypatch.setattr(ap, "PublishKey", FakeKey)
    return FakeKey


@pytest.fixture
def published(monkeypatch):
    """Record publish calls and write a plausible .published.json."""
    calls = []

    def fake_publish(artifact, *, artifacts_base, api_key, publish_url, password=None,
                     access=None, scope=None, project_id=None, background=False,
                     job_budget_s=None, on_job_accepted=None):
        # The access as anton's publisher is handed it.
        calls.append({"folder": artifact, "api_key": api_key, "access": access.publisher_access(),
                      "scope": scope, "project_id": project_id, "background": background})
        (artifact / ".published.json").write_text(json.dumps({
            "index.html": {"report_id": "rid", "url": "u", "published": True,
                           "last_md5": "m", "published_mtime": 9_999_999_999},
        }))
        return {"status": "ok", "url": "u"}

    monkeypatch.setattr(ap, "publish_artifact", fake_publish)
    return calls


@pytest.fixture(autouse=True)
def owned_slugs(monkeypatch):
    """Keep testing reconciliation logic in isolation from the owner filter.

    `_owned_slugs` resolves real ownership rows in a database unit; this
    module's fixtures use a non-UUID project id ("project-1") and write no DB
    rows, so the default here is "everything is owned" and individual tests
    override it to exercise the filter itself.
    """

    async def all_owned(*, artifacts_base, scope, project_id, slugs):
        return ap.OwnedSlugs(owned=list(slugs), not_owner=0, owner_unknown=0)

    monkeypatch.setattr(ap, "_owned_slugs", all_owned)


pytestmark = pytest.mark.usefixtures("publish_url")


# ── guards ────────────────────────────────────────────────────────────────

async def test_disabled_setting_publishes_nothing(base, key, published, monkeypatch):
    monkeypatch.setattr(ap, "_is_enabled", lambda scope: False)
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert out == set()
    assert published == []


async def test_local_mode_publishes_nothing(base, enabled, key, published):
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    out = await ap.autopublish_project_artifacts(base, LOCAL_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert out == set()
    assert published == []


async def test_missing_scope_publishes_nothing(base, enabled, key, published):
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    out = await ap.autopublish_project_artifacts(base, None, project_id=PROJECT_ID, touched={"rep"})

    assert out == set()
    assert published == []


async def test_scope_without_user_id_publishes_nothing(base, enabled, key, published):
    partial = TenantScope(org_mode=True, org_id="org-1", user_id=None)
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    out = await ap.autopublish_project_artifacts(base, partial, project_id=PROJECT_ID, touched={"rep"})

    assert out == set()
    assert published == []


async def test_settings_are_read_with_the_passed_scope_not_the_ambient_one(
    base, key, published, monkeypatch,
):
    """Both settings reads must pass `scope` explicitly.

    The org producer that drives this (`_produce_remote`) is a detached task with
    no `use_settings_scope` binding, and `get_user_settings()` with no argument
    falls back to LOCAL_SCOPE rather than failing. The enable flag is org-scoped
    and the publish URL comes from the org's provider, so an ambient read would
    silently consult the global row and the wrong endpoint — publishing nothing,
    or publishing to the wrong place, with no error anywhere.
    """
    from cowork.common.settings import user_settings as us

    seen = []

    class _Settings:
        artifact_autopublish_enabled = True

    def fake_get_user_settings(scope=None):
        seen.append(scope)
        return _Settings()

    monkeypatch.setattr(us, "get_user_settings", fake_get_user_settings)
    monkeypatch.setattr(ap, "_publish_url", lambda scope: "https://api.staging.mindshub.ai")
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert seen and all(s is ORG_SCOPE for s in seen)


# ── the happy path ────────────────────────────────────────────────────────

async def test_new_artifact_is_published_owner_only(base, enabled, key, published):
    """A first autopublish is private to its owner (ENG-2316).

    `owner_only` is mandatory, not decoration: without it resolve_access
    degrades `restricted` with no emails to `public`, i.e. world-readable.
    """
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert out == {"rep"}
    assert published[0]["access"] == {"mode": "restricted", "emails": [], "owner_only": True}
    assert published[0]["api_key"] == "turnkey-1"


async def test_republish_keeps_the_access_the_owner_chose(base, enabled, key, published):
    """Re-applying the first-publish default here would silently revoke a share
    every time the agent touched the artifact, which would make the Share
    control untrustworthy rather than merely incomplete.

    The re-publish keeps the restricted mode and names nobody: who the
    artifact is shared with is read from MindsHub's rule by the
    publish itself (cowork.services.publish._plan_access), never taken from
    the entry, which an agent can write."""
    folder = _make(base, "rep", files={"index.html": "<html>v2</html>"},
                   meta={"slug": "rep", "type": "html-app"})
    (folder / ".published.json").write_text(json.dumps({
        "index.html": {
            "report_id": "rid", "url": "u", "published": True,
            "last_md5": "stale-so-the-content-counts-as-changed",
            "published_mtime": 0,
            "mode": "restricted", "emails": ["someone@example.com"],
            "org_allowed": False, "owner_only": False,
        },
    }))

    out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert out == {"rep"}
    assert published[0]["access"] == {"mode": "restricted", "owner_only": True}


async def test_republish_of_an_owner_only_artifact_stays_owner_only(base, enabled, key, published):
    """The degradation trap in reverse: reconstructing an owner-only entry
    without its `owner_only` key yields an empty selection, which resolve_access
    turns into `public` — silently un-privating the artifact."""
    folder = _make(base, "rep", files={"index.html": "<html>v2</html>"},
                   meta={"slug": "rep", "type": "html-app"})
    (folder / ".published.json").write_text(json.dumps({
        "index.html": {
            "report_id": "rid", "url": "u", "published": True,
            "last_md5": "stale", "published_mtime": 0,
            "mode": "restricted", "emails": [], "org_allowed": False, "owner_only": True,
        },
    }))

    await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert published[0]["access"]["owner_only"] is True
    assert published[0]["access"]["mode"] == "restricted"


async def test_scope_is_threaded_into_the_publisher(base, enabled, key, published):
    """The publisher resolves datasource secrets through `vault_for_scope`, which
    RAISES on an org deployment when the scope is missing rather than falling
    back to the shared namespace root. Dropping this kwarg would therefore fail
    every org publish, not silently read the wrong vault — but the reconciler
    swallows publish exceptions by design, so the failure would show up only as
    artifacts that never appear. Assert the wiring here instead."""
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert published[0]["scope"] is ORG_SCOPE


async def test_publish_key_carries_the_active_hub_workspace(base, enabled, published, monkeypatch):
    """The caller's picked MindsHub workspace (UserSettings.hub_workspace_id,
    written by the mindshub_workspaces selector) must reach the publish key mint,
    the same as it reaches the execution turn key."""
    captured = {}

    class FakeKey:
        instance_id = "inst-1"

        def __init__(self, *a, **kw):
            captured.update(kw)

        async def get(self):
            return "turnkey-1"

        async def revoke(self):
            pass

    monkeypatch.setattr(ap, "PublishKey", FakeKey)
    monkeypatch.setattr(ap, "_active_workspace_id", lambda scope: "ws-1")
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert captured["workspace_id"] == "ws-1"


async def test_key_is_revoked_after_reconciliation(base, enabled, key, published):
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert key.revoked is True


async def test_key_outlives_a_publish_thread_left_polling(base, enabled, key, monkeypatch):
    """A timed-out publish thread keeps polling its job with the key, so the
    key is left to its TTL rather than revoked under it."""
    import threading

    release = threading.Event()

    def polling_publish(artifact, **kwargs):
        kwargs["on_job_accepted"]({"job_id": "j"})
        release.wait(5.0)

    monkeypatch.setattr(ap, "publish_artifact", polling_publish)
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    try:
        out = await ap.autopublish_project_artifacts(
            base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"}, timeout_s=0.2,
        )
    finally:
        release.set()

    assert out == set()
    assert key.revoked is False


async def test_nothing_to_publish_mints_no_key(base, enabled, published, monkeypatch):
    minted = []

    class FakeKey:
        instance_id = "i"

        def __init__(self, *a, **kw):
            pass

        async def get(self):
            minted.append(1)
            return "k"

        async def revoke(self):
            pass

    monkeypatch.setattr(ap, "PublishKey", FakeKey)
    # A CSV publishes as a page now (ENG-4687); an archive has nothing to publish.
    _make(base, "data", files={"rows.zip": "PK"}, meta={"slug": "data", "type": "dataset"})

    out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"data"})

    assert out == set()
    assert minted == []


async def test_no_key_available_publishes_nothing(base, enabled, published, monkeypatch):
    class NoKey:
        instance_id = "i"

        def __init__(self, *a, **kw):
            pass

        async def get(self):
            return None

        async def revoke(self):
            pass

    monkeypatch.setattr(ap, "PublishKey", NoKey)
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert out == set()
    assert published == []


@pytest.mark.parametrize("status", [403, 503])
async def test_authority_failure_skips_autopublish_and_releases_lock(
    base, enabled, published, monkeypatch, status,
):
    from cowork.services.product_permissions import ProductPermissionDenied, ProductPermissionUnavailable

    async def reject(**kwargs):
        raise (ProductPermissionDenied if status == 403 else ProductPermissionUnavailable)()

    monkeypatch.setattr("cowork.services.artifact_publish_key.mint_turn_key", reject)
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})
    assert await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"}) == set()
    assert published == []
    assert locks.acquire(base, "rep", ttl_s=60)
    locks.release(base, "rep")


# ── phases, ordering, budget ──────────────────────────────────────────────

async def test_untouched_unpublished_artifact_is_picked_up_by_phase_two(base, enabled, key, published):
    _make(base, "old", files={"a.md": "x"}, meta={"slug": "old", "type": "document"})

    out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched=set())

    assert out == {"old"}


async def test_touched_artifact_publishes_before_the_backlog(base, enabled, key, published):
    for i in range(6):
        _make(base, f"old-{i}", files={"a.md": str(i)},
              meta={"slug": f"old-{i}", "type": "document"})
    _make(base, "hot", files={"report.html": "<html></html>"},
          meta={"slug": "hot", "type": "html-app"})

    out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"hot"}, limit=1)

    assert out == {"hot"}
    assert [c["folder"].name for c in published] == ["hot"]


async def test_limit_caps_the_number_of_publishes(base, enabled, key, published):
    for i in range(4):
        _make(base, f"a-{i}", files={"a.md": str(i)},
              meta={"slug": f"a-{i}", "type": "document"})

    out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched=set(), limit=2)

    assert len(out) == 2
    assert len(published) == 2


async def test_static_is_published_before_fullstack(base, enabled, key, published):
    _make(base, "app",
          files={"backend.py": "x", "static/index.html": "<html></html>"},
          meta={"slug": "app", "type": "fullstack-stateless-app"})
    _make(base, "doc", files={"a.md": "x"}, meta={"slug": "doc", "type": "document"})

    await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"app", "doc"})

    assert [c["folder"].name for c in published] == ["doc", "app"]


async def test_exhausted_budget_skips_the_rest(base, enabled, key, published):
    for i in range(3):
        _make(base, f"a-{i}", files={"a.md": str(i)},
              meta={"slug": f"a-{i}", "type": "document"})

    out = await ap.autopublish_project_artifacts(
        base, ORG_SCOPE, project_id=PROJECT_ID, touched=set(), budget_s=0.0, touched_budget_s=0.0,
    )

    assert out == set()
    assert published == []


async def test_locks_dir_is_not_treated_as_a_candidate(base, enabled, key, published):
    locks.acquire(base, "whatever", ttl_s=600)
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert out == {"rep"}


# ── failure handling ──────────────────────────────────────────────────────

async def test_timeout_does_not_fail_the_call_and_keeps_the_lock(base, enabled, key, monkeypatch):
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    def slow_publish(artifact, **kwargs):
        import time as _t

        _t.sleep(5)
        return {"status": "ok"}

    monkeypatch.setattr(ap, "publish_artifact", slow_publish)

    out = await ap.autopublish_project_artifacts(
        base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"}, timeout_s=0.05,
    )

    assert out == set()
    # The abandoned thread is still uploading; releasing now would let a second
    # publisher in.
    assert locks.acquire(base, "rep", ttl_s=600) is False


async def test_lock_is_released_after_a_failed_publish(base, enabled, key, monkeypatch):
    # A synchronous failure leaves no running thread, so holding the lock for its
    # whole TTL would block self-heal and break the "next turn retries" promise.
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    def boom(artifact, **kwargs):
        raise RuntimeError("Publishing failed: HTTP Error 502")

    monkeypatch.setattr(ap, "publish_artifact", boom)

    out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert out == set()
    assert locks.acquire(base, "rep", ttl_s=600) is True


async def test_lock_is_released_after_a_successful_publish(base, enabled, key, published):
    # Paired with the timeout test: without this one, an implementation that never
    # releases the lock would pass both.
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert locks.acquire(base, "rep", ttl_s=600) is True


async def test_publish_failure_leaves_no_record_so_next_turn_retries(base, enabled, key, monkeypatch):
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    def boom(artifact, **kwargs):
        raise RuntimeError("Publishing failed: HTTP Error 502")

    monkeypatch.setattr(ap, "publish_artifact", boom)

    out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert out == set()
    assert not (base / "rep" / ".published.json").exists()
    assert ap.needs_publish(base / "rep", base).action == "new"


def _make_published(base, slug, *, entry: dict, mtime: int):
    """An artifact published before, whose content changed since: its
    entry is ``entry`` plus a stale md5, and its files are dated ``mtime``."""
    folder = _make(base, slug, files={"index.html": f"<html>{slug} v2</html>"},
                   meta={"slug": slug, "type": "html-app"})
    (folder / ".published.json").write_text(json.dumps({
        "index.html": {
            "report_id": f"rid-{slug}", "url": "u", "published": True,
            "last_md5": "stale", "published_mtime": 0, **entry,
        },
    }))
    os.utime(folder / "index.html", (mtime, mtime))
    return folder


async def test_an_entry_with_access_fields_of_the_wrong_type_fails_only_its_own_republish(
    base, enabled, key, published,
):
    """The pod can write an artifact's .published.json, so its access fields
    can hold anything, such as a password that is a number. That entry's
    re-publish fails, its lock is released, and the artifacts after it in
    the same pass are still published."""
    _make_published(base, "bad", entry={"mode": "password", "access_password": 1234}, mtime=2_000_000_000)
    _make_published(base, "good", entry={"mode": "public"}, mtime=1_000_000_000)

    out = await ap.autopublish_project_artifacts(
        base, ORG_SCOPE, project_id=PROJECT_ID, touched={"bad", "good"},
    )

    assert out == {"good"}
    assert [call["folder"].name for call in published] == ["good"]
    assert locks.acquire(base, "bad", ttl_s=600) is True


async def test_a_restricted_entry_is_kept_restricted_whatever_its_audience_fields_hold(
    base, enabled, key, published,
):
    """In MindsHub mode a restricted entry's audience fields aren't the
    record (MindsHub's rule is), so a value of the wrong type there, such as
    emails as one string, doesn't stop the re-publish: it stays restricted
    and names nobody, as any restricted entry's does."""
    _make_published(
        base, "rep", entry={"mode": "restricted", "emails": "someone@example.com", "owner_only": "yes"},
        mtime=1_000_000_000,
    )

    out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert out == {"rep"}
    assert published[0]["access"] == {"mode": "restricted", "owner_only": True}


async def test_busy_lock_skips_the_slug(base, enabled, key, published):
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})
    locks.acquire(base, "rep", ttl_s=600)

    out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert out == set()
    assert published == []


# ─── the metric has to survive the deployment's log level ──────────────────

async def test_metric_is_emitted_above_the_deployment_log_level(
    base, enabled, key, published, caplog,
):
    """Every deployment running this feature runs at LOG_LEVEL=WARNING
    (deployment/cowork-server/values-{staging,prod}.yaml). The reconciler
    swallows publish failures by design, so if the metric is filtered out too,
    an artifact that failed to publish is indistinguishable from one that was
    never eligible — the exact hole that made a live staging diagnosis
    impossible. Asserting the level, not just the text, is what keeps a later
    "info is the right level for a success line" cleanup from reopening it."""
    import logging

    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    with caplog.at_level(logging.WARNING, logger="cowork.services.artifact_autopublish"):
        await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    lines = [r for r in caplog.records if r.message.startswith("artifact_autopublish")]
    assert lines, "the metric must be visible at WARNING"
    assert any("result=published" in r.getMessage() for r in lines)


async def test_missing_project_id_skips_the_reconcile_in_org_mode(base, enabled, key, published, caplog):
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, touched={"rep"})

    assert out == set()
    assert published == []
    assert "result=skipped reason=no_project_id" in caplog.text


async def test_project_id_reaches_publish_artifact(base, enabled, key, published):
    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert published[0]["project_id"] == PROJECT_ID
    # No person asked for it, so a Markdown page the conversion stopped isn't rendered again.
    assert published[0]["background"] is True


# ─── owner filter (F1) ───────────────────────────────────────────────────


async def test_not_owned_slugs_are_dropped_and_logged(
    base, enabled, key, published, monkeypatch, caplog,
):
    """Only slugs this scope's user owns are planned; a drop is logged once,
    not per artifact retried and failed downstream on every turn."""
    import logging

    _make(base, "mine", files={"report.html": "<html></html>"},
          meta={"slug": "mine", "type": "html-app"})
    _make(base, "theirs", files={"other.html": "<html></html>"},
          meta={"slug": "theirs", "type": "html-app"})

    async def fake_owned(*, artifacts_base, scope, project_id, slugs):
        return ap.OwnedSlugs(owned=[s for s in slugs if s == "mine"], not_owner=1, owner_unknown=0)

    monkeypatch.setattr(ap, "_owned_slugs", fake_owned)

    with caplog.at_level(logging.WARNING, logger="cowork.services.artifact_autopublish"):
        out = await ap.autopublish_project_artifacts(
            base, ORG_SCOPE, project_id=PROJECT_ID, touched={"mine", "theirs"},
        )

    assert out == {"mine"}
    assert [c["folder"].name for c in published] == ["mine"]
    assert "result=skipped not_owner=1" in caplog.text


async def test_a_report_owned_by_another_account_is_skipped_not_failed(base, enabled, key, monkeypatch, caplog):
    """A 409 `artifact_owned_by_other_user` is a skip, like `not_owner`."""
    import logging

    from cowork.services.publish import PublishOwnedByOtherUser

    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})
    calls = []

    def owned_elsewhere(artifact, **kwargs):
        calls.append(artifact)
        raise PublishOwnedByOtherUser()

    monkeypatch.setattr(ap, "publish_artifact", owned_elsewhere)
    with caplog.at_level(logging.WARNING, logger="cowork.services.artifact_autopublish"):
        out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert out == set()
    assert len(calls) == 1
    assert "result=skipped slug=rep reason=owned_by_other_user" in caplog.text
    assert "result=failed" not in caplog.text
    assert not (base / "rep" / ".published.json").exists()
    assert locks.acquire(base, "rep", ttl_s=600) is True


async def test_a_too_large_artifact_is_skipped_without_a_traceback(base, enabled, key, monkeypatch, caplog):
    import logging

    from cowork.services.publish import PublishTooLarge

    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    def too_large(artifact, **kwargs):
        raise PublishTooLarge()

    monkeypatch.setattr(ap, "publish_artifact", too_large)
    with caplog.at_level(logging.WARNING, logger="cowork.services.artifact_autopublish"):
        out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert out == set()
    assert "result=skipped slug=rep reason=too_large" in caplog.text
    assert "result=failed" not in caplog.text
    assert "artifact autopublish failed" not in caplog.text
    assert locks.acquire(base, "rep", ttl_s=600) is True


async def test_an_app_whose_connections_need_approval_is_skipped_without_a_traceback(
    base, enabled, key, monkeypatch, caplog
):
    """Only a person can approve connections; autopublish never can."""
    import logging

    from cowork.services.publish import DatasourceApprovalRequired

    _make(base, "app", files={"report.html": "<html></html>"},
          meta={"slug": "app", "type": "html-app"})

    def needs_approval(artifact, **kwargs):
        raise DatasourceApprovalRequired([{"engine": "pg", "name": "a", "label": "pg/a"}])

    monkeypatch.setattr(ap, "publish_artifact", needs_approval)
    with caplog.at_level(logging.DEBUG, logger="cowork.services.artifact_autopublish"):
        out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"app"})

    assert out == set()
    assert "result=skipped slug=app reason=datasource_approval_required" in caplog.text
    assert "result=failed" not in caplog.text
    assert "artifact autopublish failed" not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)
    assert locks.acquire(base, "app", ttl_s=600) is True


async def test_a_rejected_publish_fails_without_a_second_traceback(base, enabled, key, monkeypatch, caplog):
    """publish_artifact already logged the traceback; the failure line stays."""
    import logging

    from cowork.services.publish import PublishRejected

    _make(base, "rep", files={"report.html": "<html></html>"},
          meta={"slug": "rep", "type": "html-app"})

    def rejected(artifact, **kwargs):
        raise PublishRejected("Publishing failed: pip install failed: no wheel")

    monkeypatch.setattr(ap, "publish_artifact", rejected)
    with caplog.at_level(logging.WARNING, logger="cowork.services.artifact_autopublish"):
        out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert out == set()
    assert "result=failed slug=rep error=PublishRejected" in caplog.text
    record = next(r for r in caplog.records if "artifact autopublish failed" in r.getMessage())
    assert not record.exc_info
    assert locks.acquire(base, "rep", ttl_s=600) is True


@pytest.mark.parametrize(
    ("code", "remembered", "reason"),
    [
        ("website_requires_owner", False, "website_requires_owner"),
        ("website_requires_owner", True, "website_refused"),
        ("website_not_enabled", False, "website_not_enabled"),
    ],
)
async def test_a_refused_website_is_a_skip_without_a_traceback(
    base, enabled, key, monkeypatch, caplog, code, remembered, reason,
):
    import logging

    from cowork.services.publish import WebsiteRefused

    _make_published(base, "rep", entry={"mode": "website"}, mtime=1_000_000_000)

    def refused(artifact, **kwargs):
        raise WebsiteRefused(code, remembered=remembered)

    monkeypatch.setattr(ap, "publish_artifact", refused)
    with caplog.at_level(logging.WARNING, logger="cowork.services.artifact_autopublish"):
        out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert out == set()
    assert f"result=skipped slug=rep reason={reason}" in caplog.text
    assert "result=failed" not in caplog.text
    assert "artifact autopublish failed" not in caplog.text
    assert locks.acquire(base, "rep", ttl_s=600) is True


async def test_reconciliation_reads_the_file_store_off_the_event_loop(
    base, enabled, key, publish_url, published, monkeypatch,
):
    """The candidate walk, the plan and the publish lock each read the shared
    file store. Made slow here, they leave the loop ticking."""
    import asyncio
    import time

    real_candidates, real_plan = ap._candidate_slugs, ap._plan
    steps = []

    def slow_candidates(*, artifacts_base):
        steps.append("candidates")
        time.sleep(0.5)
        return real_candidates(artifacts_base=artifacts_base)

    def slow_plan(artifacts_base, slugs):
        steps.append("plan")
        time.sleep(0.5)
        return real_plan(artifacts_base, slugs)

    async def everyone_owns(*, slugs, **_kwargs):
        return ap.OwnedSlugs(owned=list(slugs), not_owner=0, owner_unknown=0)

    _make(base, "rep", files={"report.html": "<html></html>"}, meta={"slug": "rep", "type": "html-app"})
    monkeypatch.setattr(ap, "_candidate_slugs", slow_candidates)
    monkeypatch.setattr(ap, "_plan", slow_plan)
    monkeypatch.setattr(ap, "_owned_slugs", everyone_owns)
    ticks = 0

    async def heartbeat():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    beat = asyncio.create_task(heartbeat())
    try:
        out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})
    finally:
        beat.cancel()

    assert out == {"rep"}
    assert steps == ["candidates", "plan"]
    assert ticks >= 40, f"the loop ticked {ticks} times across 1s of file store work"


async def test_a_cancel_while_a_lock_release_waits_for_a_slot_still_frees_the_lock(
    base, enabled, key, monkeypatch,
):
    """A Stop lands after a publish, while the release of its lock waits for
    a file store slot during a stall of the mount. The cancel waits for the
    release, so the lock is free once the slots are, and the next turn
    publishes the slug rather than skip it as `lock_busy`."""
    import asyncio
    import threading

    from cowork.db import units

    _make(base, "rep", files={"report.html": "<html></html>"}, meta={"slug": "rep", "type": "html-app"})
    publishing, finish = threading.Event(), threading.Event()

    def blocked_publish(artifact, **kwargs):
        publishing.set()
        finish.wait(timeout=5)
        return {"status": "ok", "url": "u"}

    monkeypatch.setattr(ap, "publish_artifact", blocked_publish)
    slots = units._efs_slots()
    holders = [object() for _ in range(units.db_session.settings.storage.efs_slots)]
    reconcile = asyncio.create_task(
        ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})
    )
    try:
        assert await asyncio.to_thread(publishing.wait, 5)
        for holder in holders:
            await slots.acquire_on_behalf_of(holder)
        finish.set()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 5
        while slots.statistics().tasks_waiting == 0:
            assert loop.time() < deadline, "the lock release never waited for a slot"
            await asyncio.sleep(0.01)
        reconcile.cancel()
        await asyncio.sleep(0.2)
        assert not reconcile.done(), "the cancel did not wait for the lock release"
    finally:
        finish.set()
        for holder in holders:
            if holder in slots.statistics().borrowers:
                slots.release_on_behalf_of(holder)
    await asyncio.wait_for(asyncio.gather(reconcile, return_exceptions=True), timeout=5)

    assert reconcile.cancelled()
    assert locks.acquire(base, "rep", ttl_s=600) is True


async def test_a_cancel_while_the_lock_is_taken_frees_the_lock_it_took(
    base, enabled, key, published, monkeypatch,
):
    """A Stop lands while the take of a slug's publish lock runs on a file
    store thread. The cancel waits for the take, then frees the lock it took,
    so the next turn publishes the slug rather than skip it as `lock_busy`
    until its TTL."""
    import asyncio
    import threading

    _make(base, "rep", files={"report.html": "<html></html>"}, meta={"slug": "rep", "type": "html-app"})
    taken, may_return = threading.Event(), threading.Event()

    def slow_acquire(artifacts_base, slug, *, ttl_s):
        took = locks.acquire(artifacts_base, slug, ttl_s=ttl_s)
        taken.set()
        may_return.wait(timeout=5)
        return took

    monkeypatch.setattr(ap, "acquire", slow_acquire)
    reconcile = asyncio.create_task(
        ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})
    )
    try:
        assert await asyncio.to_thread(taken.wait, 5)
        reconcile.cancel()
        await asyncio.sleep(0.1)
        assert not reconcile.done(), "the cancel did not wait for the lock take"
    finally:
        may_return.set()
    await asyncio.wait_for(asyncio.gather(reconcile, return_exceptions=True), timeout=5)

    assert reconcile.cancelled()
    assert published == []
    assert locks.acquire(base, "rep", ttl_s=600) is True


async def test_a_cancel_while_the_publish_key_is_minted_frees_the_lock(
    base, enabled, published, monkeypatch,
):
    """A Stop lands after the slug's publish lock is taken, while the publish
    key is minted. No publish has started, so the cancel frees the lock."""
    import asyncio

    _make(base, "rep", files={"report.html": "<html></html>"}, meta={"slug": "rep", "type": "html-app"})
    minting = asyncio.Event()

    class SlowKey:
        instance_id = "inst-1"

        def __init__(self, *a, **kw):
            pass

        async def get(self):
            minting.set()
            await asyncio.Event().wait()

        async def revoke(self):
            pass

    monkeypatch.setattr(ap, "PublishKey", SlowKey)
    reconcile = asyncio.create_task(
        ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})
    )
    await asyncio.wait_for(minting.wait(), timeout=5)
    assert locks.acquire(base, "rep", ttl_s=600) is False, "the reconcile did not hold the lock"
    reconcile.cancel()
    await asyncio.wait_for(asyncio.gather(reconcile, return_exceptions=True), timeout=5)

    assert reconcile.cancelled()
    assert published == []
    assert locks.acquire(base, "rep", ttl_s=600) is True


async def test_a_publish_key_mint_that_raises_frees_the_lock(base, enabled, published, monkeypatch, caplog):
    """The slug's publish lock is taken, then minting the publish key raises
    something other than an authority failure: here the settings it reads
    fail to load. No publish has started, so the lock is freed, and the
    reconcile logs the failure rather than raise it."""
    import logging

    def settings_that_fail_to_load():
        raise RuntimeError("settings failed to load")

    monkeypatch.setattr("cowork.services.artifact_publish_key.TurnQueueSettings", settings_that_fail_to_load)
    _make(base, "rep", files={"report.html": "<html></html>"}, meta={"slug": "rep", "type": "html-app"})

    with caplog.at_level(logging.WARNING, logger="cowork.services.artifact_autopublish"):
        out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched={"rep"})

    assert out == set()
    assert published == []
    assert locks.acquire(base, "rep", ttl_s=600) is True, "the failed mint left the lock held"
    failures = [r for r in caplog.records if r.name == ap.logger.name and r.exc_info]
    assert [(r.getMessage(), type(r.exc_info[1])) for r in failures] == [
        ("artifact autopublish reconciliation failed", RuntimeError),
    ]


# ── an address from before the artifact hosts becomes the app's link ──────
# Cowork shows the address its last publish got, and unchanged content is
# never published again, so an app published before the link keys kept its
# old address forever. One quiet republish gets the app's link where the
# upload service hands one out; where it doesn't, the old address stays and
# the app is not tried again.


@pytest.mark.parametrize("url,current", [
    ("https://view.mindshub.ai/a/k3m7q2xwp6n4tahd5rzc2bvy7e/", True),
    ("https://view.mindshub.ai/a/c0ffee00c0ffee00c0ffee00c0ffee00/", False),
    ("https://view.mindshub.ai/a/c0ffee00c0ffee00c0ffee00c0ffee00", False),
    ("https://view.mindshub.ai/view/8620653c9/b527cf6e", False),
    ("https://example.com/site/", True),
    ("u", True),
    ("", True),
    ("http://view.localhost/a/c0ffee00/", True),
])
def test_has_current_link(url, current):
    assert ap.has_current_link({"url": url}) is current


def test_a_checked_link_is_current_even_when_old():
    # The service handed out no link (an environment without artifact hosts).
    assert ap.has_current_link({"url": "https://view-pr-x.dev.mindshub.ai/a/c0ffee00/", "link_checked": True})


def _published_unchanged(base, url, **extra):
    folder = _make(base, "old", files={"index.html": "<html>v1</html>"}, meta={"slug": "old", "type": "html-app"})
    (folder / ".published.json").write_text(json.dumps({
        "index.html": {"report_id": "rid", "url": url, "published": True,
                       "last_md5": "m", "published_mtime": 9_999_999_999, **extra},
    }))
    return folder


def test_an_old_address_is_published_once_more_for_its_link(base):
    folder = _published_unchanged(base, "https://view.mindshub.ai/a/c0ffee00c0ffee00c0ffee00c0ffee00/")
    decision = ap.needs_publish(folder, base)
    assert decision.action == "link"
    # It keeps the owner's access, as any republish.
    assert decision.published_entry["report_id"] == "rid"


@pytest.mark.parametrize("url,extra", [
    ("https://view.mindshub.ai/a/k3m7q2xwp6n4tahd5rzc2bvy7e/", {}),
    ("https://view-pr-x.dev.mindshub.ai/a/c0ffee00/", {"link_checked": True}),
])
def test_a_current_or_checked_address_is_left_alone(base, url, extra):
    folder = _published_unchanged(base, url, **extra)
    assert ap.needs_publish(folder, base).reason == ap.REASON_UNCHANGED


async def test_the_link_republish_runs_in_the_backlog(base, enabled, key, published):
    _published_unchanged(base, "https://view.mindshub.ai/a/c0ffee00c0ffee00c0ffee00c0ffee00/")
    out = await ap.autopublish_project_artifacts(base, ORG_SCOPE, project_id=PROJECT_ID, touched=set())
    assert out == {"old"}
    assert published[0]["folder"].name == "old"
