"""Per-role model defaults delivered by MindsHub's catalog rather than compiled in.

Which model a new user's planning, coding and router roles start on is declared
in MindsHub's model policy, travels on ``/v1/models`` as a per-row ``default_for``
list, and is cached into the ``minds_role_defaults`` setting by the
recommended-models endpoint. Resolution then reads the cached map with no network
call in the turn path, exactly as it already reads the availability map.

The compiled table in ``app_settings`` is demoted, not retired. It is what
resolves before any fetch has been persisted, which is every fresh install on its
first message, and what resolves when the catalog cannot be reached. Both of
those are pinned here, because a broken remote layer would otherwise leave the
existing tests green.
"""
import asyncio
import json

import pytest

from pydantic import SecretStr

from cowork.common.settings.app_settings import MODEL_ROLE_DEFAULTS
from cowork.common.settings.user_settings import Provider, UserSettings
from cowork.db.scoped import LOCAL_SCOPE
from cowork.services.mindshub_teams import ZdrState
from _fakes import FakeRequest

# What the catalog declares today: every role starts on the one alias the monthly
# included allowance covers.
COMPILED = MODEL_ROLE_DEFAULTS["minds_cloud"]

# A catalog that moves the roles somewhere the compiled table does not name, so a
# passing assertion cannot be the compiled value by coincidence.
MOVED = json.dumps({"planning": "sonnet", "coding": "haiku", "router": "kimi"})
# `opus` is here because the explicit-pick test stores it. Since ENG-1632 all
# three roles resolve wallet-aware, so a stored id the map does not affirm is
# substituted for the first enabled alias — a pick absent from a non-empty map
# would read as "the user's choice was overwritten" when it was healed.
EVERYTHING_ENABLED = json.dumps(
    {"mindshub_air": True, "sonnet": True, "haiku": True, "kimi": True, "opus": True}
)


def _minds(**kw) -> UserSettings:
    return UserSettings(
        planning_provider=Provider.MINDS_CLOUD,
        coding_provider=Provider.MINDS_CLOUD,
        minds_api_key=SecretStr("mdb_test"),
        **kw,
    )


# ── Resolution ────────────────────────────────────────────────────────

def test_the_declared_default_wins_over_the_compiled_table():
    """The whole point: the default moves by config, with no client release."""
    s = _minds(minds_role_defaults=MOVED, minds_model_enabled=EVERYTHING_ENABLED)

    assert s.planning_model == "sonnet"
    assert s.coding_model == "haiku"
    assert s.router_model == "kimi"
    assert s.resolved_planning_model == "sonnet"
    assert s.resolved_coding_model == "haiku"
    assert s.resolved_router_model == "kimi"


def test_nothing_persisted_resolves_to_the_compiled_table():
    """The genuinely-fresh-install case, and why the constants cannot be retired.

    Resolution is synchronous and offline by design, so a first message is sent
    before anything has ever fetched ``/v1/models``. Without this the remote layer
    could be broken end to end and every other test here would still pass.
    """
    s = _minds()

    assert s.planning_model == COMPILED["planning"]
    assert s.coding_model == COMPILED["coding"]
    assert s.router_model == COMPILED["router"]


def test_an_unreachable_catalog_resolves_to_the_compiled_table():
    """Same answer as a fresh install, reached a different way.

    A gateway that is down never refreshes the cached map, so the stored value
    stays whatever it was: empty on an install that has never reached one.
    """
    s = _minds(minds_role_defaults="{}", minds_model_enabled="{}")

    assert s.planning_model == COMPILED["planning"]
    assert s.resolved_router_model == COMPILED["router"]


def test_a_partially_declared_catalog_fills_only_what_it_names():
    """A role the catalog says nothing about keeps the compiled answer.

    The gateway-side gate requires all three, so this is the deploy-order case: a
    client meeting a catalog that declares some roles and not others must not lose
    the roles it was not told about.
    """
    s = _minds(
        minds_role_defaults=json.dumps({"planning": "sonnet"}),
        minds_model_enabled=EVERYTHING_ENABLED,
    )

    assert s.planning_model == "sonnet"
    assert s.coding_model == COMPILED["coding"]
    assert s.router_model == COMPILED["router"]


def test_an_explicit_pick_is_never_overwritten_by_a_moved_default():
    """The load-bearing negative case.

    A default fills an unset value and nothing else. A user who chose a model
    keeps it however the declared default later moves, which is what makes moving
    one a safe edit.
    """
    s = _minds(
        planning_model="opus",
        coding_model="opus",
        router_model="opus",
        minds_role_defaults=MOVED,
        minds_model_enabled=EVERYTHING_ENABLED,
    )

    assert s.planning_model == "opus"
    assert s.coding_model == "opus"
    assert s.router_model == "opus"
    assert s.resolved_planning_model == "opus"


def test_direct_providers_ignore_the_catalog_entirely():
    """MindsHub has nothing to say about a model it does not serve.

    The BYOK defaults are Anthropic/OpenAI/Gemini ids that are not in our catalog,
    so a declared default must not leak across and hand an Anthropic account a
    MindsHub alias.
    """
    s = UserSettings(
        planning_provider=Provider.ANTHROPIC,
        coding_provider=Provider.ANTHROPIC,
        anthropic_api_key=SecretStr("sk-ant-test"),
        minds_role_defaults=MOVED,
    )

    assert s.planning_model == MODEL_ROLE_DEFAULTS["anthropic"]["planning"]
    assert s.coding_model == MODEL_ROLE_DEFAULTS["anthropic"]["coding"]


def test_a_declared_default_still_loses_to_the_availability_map():
    """Declaring a default is not granting access to it.

    An alias the wallet cannot pay for is ``enabled: false``, and resolving onto
    it would deny every turn. The availability fallback runs on the declared value
    exactly as it ran on the compiled one.
    """
    s = _minds(
        minds_role_defaults=MOVED,
        minds_model_enabled=json.dumps({"mindshub_air": True, "sonnet": False}),
    )

    assert s.planning_model == "mindshub_air"


# ── Parsing the stored map ────────────────────────────────────────────

def test_a_corrupt_stored_map_falls_back_rather_than_raising():
    for stored in ("not json", "[]", "null", ""):
        s = _minds(minds_role_defaults=stored)
        assert s.planning_model == COMPILED["planning"], stored


def test_only_real_role_names_and_real_model_ids_are_read():
    """A value that is not a usable model id is worse than no value at all.

    The role is looked up by name and its value is handed to the gateway as a
    model id, so a number, a null or a blank would resolve the role onto something
    that cannot exist. The compiled fallback is strictly better than that.
    """
    s = _minds(
        minds_role_defaults=json.dumps(
            {"planning": "", "coding": None, "router": 7, "planing": "sonnet"}
        )
    )

    assert s.planning_model == COMPILED["planning"]
    assert s.coding_model == COMPILED["coding"]
    assert s.router_model == COMPILED["router"]


def test_the_stored_map_is_parsed_once_per_instance():
    s = _minds(minds_role_defaults=MOVED)

    first = s._minds_role_default_map()
    assert s._minds_role_default_map() is first


# ── Parsing the catalog listing ───────────────────────────────────────

def _rows(*rows):
    return {"data": list(rows)}


def _row(model_id, **extra):
    return {"id": model_id, "object": "model", **extra}


def _parse(monkeypatch, payload):
    """Run one /v1/models fetch against a stubbed transport."""
    from cowork.services import providers

    class _Response:
        status_code = 200

        @staticmethod
        def json():
            return payload

        @staticmethod
        def raise_for_status():
            return None

    class _Client:
        def __init__(self, *a, **kw):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, *a, **kw):
            return _Response()

    monkeypatch.setattr(providers.httpx, "AsyncClient", _Client)
    providers._minds_models_cache.clear()
    return asyncio.run(providers.fetch_minds_models("https://api.mindshub.ai", "mdb_test"))


def test_default_for_is_inverted_into_a_role_map(monkeypatch):
    listing = _parse(
        monkeypatch,
        _rows(
            _row("mindshub_air", default_for=["planning", "coding", "router"]),
            _row("sonnet", default_for=[]),
        ),
    )

    assert listing.role_defaults == {
        "planning": "mindshub_air",
        "coding": "mindshub_air",
        "router": "mindshub_air",
    }


def test_a_gateway_that_declares_nothing_yields_an_empty_map(monkeypatch):
    """Every gateway predating the field, and every plain OpenAI-compatible one.

    Empty is what leaves the compiled table in charge, so this is the deploy-order
    guarantee: a new client against an old gateway behaves exactly as before.
    """
    listing = _parse(monkeypatch, _rows(_row("mindshub_air"), _row("sonnet")))

    assert listing.role_defaults == {}


def test_a_role_we_do_not_serve_is_dropped(monkeypatch):
    """A console typo must not become a stored key nothing ever reads."""
    listing = _parse(
        monkeypatch,
        _rows(_row("mindshub_air", default_for=["planing", "coding", 7, None])),
    )

    assert listing.role_defaults == {"coding": "mindshub_air"}


def test_an_embedding_row_cannot_claim_a_role(monkeypatch):
    """Embeddings are filtered before anything is recorded, and must stay so.

    An embeddings model in a chat role errors every turn, so a catalog that
    mistakenly declared one has to lose the claim with the row.
    """
    listing = _parse(
        monkeypatch,
        _rows(
            _row("embed-small", embedding=True, default_for=["planning"]),
            _row("mindshub_air", default_for=["coding"]),
        ),
    )

    assert listing.role_defaults == {"coding": "mindshub_air"}


# ── Caching it, and telling the picker ────────────────────────────────

# The keys every endpoint test writes, so each one tears down exactly what it set
# and the next test starts from a genuinely fresh install.
_TOUCHED = ("planning_model", "minds_api_key", "minds_model_enabled", "minds_role_defaults", "jev_decisions_enabled")


def _stub_listing(monkeypatch, *, ids, enabled=None, role_defaults=None):
    from cowork.api.v1.endpoints import settings as endpoint
    from cowork.services.providers import MindsModelListing

    async def fake_fetch(base_url, api_key, force_refresh=False, tenant_key=None, **_kw):
        return MindsModelListing(ids, {}, enabled or {}, {}, {}, {}, role_defaults or {}, {}, {}, {})

    monkeypatch.setattr(endpoint, "fetch_minds_models", fake_fetch)


class _Endpoint:
    """One open session with MindsHub configured, cleaned up on exit."""

    def __enter__(self):
        from cowork.db.session import get_open_session
        from cowork.services.settings import SettingService

        self.session = get_open_session()
        SettingService(self.session).upsert_setting("minds_api_key", "mdb_test")
        return self

    def call(self):
        from cowork.api.v1.endpoints.settings import recommended_models

        return asyncio.run(recommended_models(FakeRequest(), LOCAL_SCOPE))

    def stored(self, key):
        from cowork.services.settings import SettingService

        return getattr(SettingService(self.session).load(), key)

    def __exit__(self, *exc):
        from cowork.services.settings import SettingService

        service = SettingService(self.session)
        for key in _TOUCHED:
            try:
                service.delete_setting(key)
            except ValueError:
                pass
        self.session.close()
        return False


def test_the_endpoint_caches_the_declared_defaults(monkeypatch):
    _stub_listing(
        monkeypatch,
        ids=["mindshub_air", "sonnet"],
        enabled={"mindshub_air": True, "sonnet": True},
        role_defaults={"planning": "sonnet", "coding": "sonnet", "router": "sonnet"},
    )

    with _Endpoint() as endpoint:
        endpoint.call()

        assert json.loads(endpoint.stored("minds_role_defaults")) == {
            "planning": "sonnet",
            "coding": "sonnet",
            "router": "sonnet",
        }


def test_defaults_are_cached_even_when_the_gateway_sends_no_enabled_flags(monkeypatch):
    """The nesting this deliberately avoids.

    The availability write is gated on a non-empty ``enabled`` map. A gateway that
    lists ids without flags produces an empty one while still publishing perfectly
    good role defaults, so folding this write into that block would drop them for
    exactly that gateway.
    """
    _stub_listing(
        monkeypatch,
        ids=["mindshub_air"],
        enabled={},
        role_defaults={"planning": "mindshub_air"},
    )

    with _Endpoint() as endpoint:
        endpoint.call()

        assert json.loads(endpoint.stored("minds_role_defaults")) == {"planning": "mindshub_air"}


def test_an_empty_declaration_never_wipes_a_good_cache(monkeypatch):
    """Writing {} would drop every role back to a value only a release can change."""
    with _Endpoint() as endpoint:
        _stub_listing(monkeypatch, ids=["mindshub_air"], role_defaults={"planning": "sonnet"})
        endpoint.call()

        _stub_listing(monkeypatch, ids=["mindshub_air"], role_defaults={})
        endpoint.call()

        assert json.loads(endpoint.stored("minds_role_defaults")) == {"planning": "sonnet"}


def test_the_picker_is_told_what_the_server_will_resolve(monkeypatch):
    """The picker and resolution must not disagree, asserted rather than assumed.

    The picker reads ``recommendedPair`` to show which model a role starts on, and
    writes that value back as an explicit pin when the user saves. Left on the
    static table it would show the compiled model while turns ran the declared
    one, and saving would then pin the wrong one.
    """
    declared = {"planning": "sonnet", "coding": "haiku", "router": "kimi"}
    _stub_listing(
        monkeypatch,
        ids=["mindshub_air", "sonnet", "haiku", "kimi"],
        enabled={"mindshub_air": True, "sonnet": True, "haiku": True, "kimi": True},
        role_defaults=declared,
    )

    with _Endpoint() as endpoint:
        payload = endpoint.call()

    assert payload["recommendedPair"]["minds-cloud"] == ["sonnet", "haiku", "kimi"]

    resolved = UserSettings(
        planning_provider=Provider.MINDS_CLOUD,
        coding_provider=Provider.MINDS_CLOUD,
        minds_api_key=SecretStr("mdb_test"),
        minds_role_defaults=json.dumps(declared),
        minds_model_enabled=EVERYTHING_ENABLED,
    )
    assert payload["recommendedPair"]["minds-cloud"] == [
        resolved.resolved_planning_model,
        resolved.resolved_coding_model,
        resolved.resolved_router_model,
    ]


def test_the_pair_is_availability_adjusted_like_resolution_is(monkeypatch):
    """A declared default the wallet cannot pay for must not reach the picker.

    Resolution runs the declared value through the availability map and lands on a
    callable model. The picker has to be told that same answer, because the desktop
    writes the pair back as an explicit pin when a save repoints a role onto
    MindsHub: shown the locked model, it pins the one model the org cannot call.
    """
    _stub_listing(
        monkeypatch,
        ids=["mindshub_air", "sonnet"],
        enabled={"mindshub_air": True, "sonnet": False},
        role_defaults={"planning": "sonnet", "coding": "sonnet", "router": "sonnet"},
    )

    with _Endpoint() as endpoint:
        payload = endpoint.call()

    assert payload["recommendedPair"]["minds-cloud"] == ["mindshub_air"] * 3

    resolved = _minds(
        minds_role_defaults=json.dumps({"planning": "sonnet", "coding": "sonnet", "router": "sonnet"}),
        minds_model_enabled=json.dumps({"mindshub_air": True, "sonnet": False}),
    )
    assert payload["recommendedPair"]["minds-cloud"] == [
        resolved.resolved_planning_model,
        resolved.resolved_coding_model,
        resolved.resolved_router_model,
    ]


def test_the_pair_follows_the_cache_when_the_gateway_stops_declaring(monkeypatch):
    """The write guard must not leave the picker reading the compiled table.

    Not writing `{}` over a good cache is right, and it means resolution keeps
    using that cache. A pair rebuilt from the compiled table would then contradict
    every turn, which is the same wrong pin from the other direction.
    """
    with _Endpoint() as endpoint:
        _stub_listing(
            monkeypatch,
            ids=["mindshub_air", "sonnet"],
            enabled={"mindshub_air": True, "sonnet": True},
            role_defaults={"planning": "sonnet"},
        )
        endpoint.call()

        _stub_listing(
            monkeypatch,
            ids=["mindshub_air", "sonnet"],
            enabled={"mindshub_air": True, "sonnet": True},
            role_defaults={},
        )
        payload = endpoint.call()

    assert payload["recommendedPair"]["minds-cloud"][0] == "sonnet"


# ── The guarded writer ────────────────────────────────────────────────


def test_an_empty_declaration_is_never_written():
    """A gateway that predates `default_for` must not wipe a good map.

    Writing {} would drop every role back to a constant only a client release can
    change, so an empty declaration is not evidence of anything and is skipped.
    """
    from cowork.db.session import get_open_session
    from cowork.services.providers import persist_role_defaults_map

    session = get_open_session()
    try:
        assert persist_role_defaults_map(session, LOCAL_SCOPE, "{}", {}) is False
    finally:
        session.close()


def test_the_writer_only_writes_on_a_real_change():
    """`upsert_setting` commits a row and busts the settings cache.

    This endpoint is hit on every boot and every settings open, so an
    unconditional write churns every UserSettings reader.
    """
    from cowork.db.session import get_open_session
    from cowork.services.providers import persist_role_defaults_map
    from cowork.services.settings import SettingService

    declared = {"planning": "sonnet", "coding": "haiku", "router": "kimi"}
    session = get_open_session()
    try:
        prior = json.dumps(declared, sort_keys=True)
        assert persist_role_defaults_map(session, LOCAL_SCOPE, prior, declared) is False
        assert persist_role_defaults_map(session, LOCAL_SCOPE, prior, {"planning": "opus"}) is True
        assert json.loads(SettingService(session).load().minds_role_defaults) == {"planning": "opus"}
    finally:
        try:
            SettingService(session).delete_setting("minds_role_defaults")
        except ValueError:
            pass
        session.close()


def test_the_writer_stores_sorted_so_a_re_ranking_is_not_a_change():
    """The opposite of the availability map, and for a stated reason.

    That map is stored in the gateway's order because the first-enabled fallback
    reads it by position. This one is looked up by role name, so sorting it means a
    gateway that re-ranks the same declarations does not trigger a write.
    """
    from cowork.db.session import get_open_session
    from cowork.services.providers import persist_role_defaults_map
    from cowork.services.settings import SettingService

    session = get_open_session()
    try:
        persist_role_defaults_map(session, LOCAL_SCOPE, "{}", {"router": "kimi", "coding": "haiku"})
        stored = SettingService(session).load().minds_role_defaults
        assert list(json.loads(stored)) == ["coding", "router"]
        # Same declarations, gateway order reversed: not a change.
        assert persist_role_defaults_map(
            session, LOCAL_SCOPE, stored, {"coding": "haiku", "router": "kimi"}
        ) is False
    finally:
        try:
            SettingService(session).delete_setting("minds_role_defaults")
        except ValueError:
            pass
        session.close()


# ── Writing the map by hand ───────────────────────────────────────────


def test_a_hand_written_role_map_is_rejected_rather_than_filtered():
    """`PUT /settings/minds_role_defaults` reaches the same field the endpoint writes.

    Resolution filters what it cannot use, so a bad hand-write would show up as
    every role quietly falling back to the compiled table. The write says which
    part was wrong instead.
    """
    from fastapi import HTTPException

    from cowork.api.v1.endpoints.settings import _reject_malformed_role_defaults

    for value in ('not json', '["planning"]', '{"planing": "sonnet"}', '{"planning": ""}',
                  '{"planning": 7}'):
        with pytest.raises(HTTPException) as raised:
            _reject_malformed_role_defaults({"minds_role_defaults": value})
        assert raised.value.status_code == 400, value
        assert "minds_role_defaults" in str(raised.value.detail), value

    # The endpoint's own writes, and an unset value, go through untouched.
    _reject_malformed_role_defaults({"minds_role_defaults": MOVED})
    _reject_malformed_role_defaults({"minds_role_defaults": ""})
    _reject_malformed_role_defaults({"coding_model": "sonnet"})


def test_a_role_the_catalog_omits_keeps_the_compiled_slot_in_the_pair(monkeypatch):
    """The pair stays a full triple, so an older client indexing it still works."""
    _stub_listing(
        monkeypatch,
        ids=["mindshub_air", "sonnet"],
        role_defaults={"planning": "sonnet"},
    )

    with _Endpoint() as endpoint:
        payload = endpoint.call()

    assert payload["recommendedPair"]["minds-cloud"] == [
        "sonnet",
        COMPILED["coding"],
        COMPILED["router"],
    ]


# ── The gate's own model (ENG-1851) ─────────────────────────────────────
#
# The route gate runs ahead of every turn on a budget of seconds, so it takes the
# router role's *default* — chosen for speed — and ignores the user's router pick,
# which is really a summarization pick. openai-compatible is the one exception:
# no canonical model exists there, so the user's own is the only one the gate can use.


def test_gate_follows_the_declared_router_default_not_the_users_pick():
    s = _minds(
        minds_role_defaults=MOVED, minds_model_enabled=EVERYTHING_ENABLED,
        router_provider=Provider.MINDS_CLOUD, router_model="opus",
    )

    assert s.resolved_router_model == "opus"   # summarization keeps the pick
    assert s.resolved_gate_model == "kimi"     # the gate takes the declared default


def test_gate_falls_back_to_the_compiled_router_default_without_a_catalog():
    s = _minds(minds_role_defaults="{}", minds_model_enabled="{}", router_model="opus")

    assert s.resolved_gate_model == COMPILED["router"]


def test_gate_default_is_availability_adjusted():
    """A declared default the wallet cannot pay for must not gate every turn
    into a 402: the gate lands on the first enabled alias, like every default."""
    s = _minds(
        minds_role_defaults=MOVED,
        minds_model_enabled=json.dumps({"mindshub_air": True, "kimi": False}),
    )

    assert s.resolved_gate_model == "mindshub_air"


def test_gate_ignores_the_router_pick_on_a_direct_provider():
    s = UserSettings(
        planning_provider=Provider.ANTHROPIC,
        coding_provider=Provider.ANTHROPIC,
        router_provider=Provider.ANTHROPIC,
        anthropic_api_key=SecretStr("sk-ant-test"),
        router_model="claude-opus-4-8",
    )

    assert s.resolved_router_model == "claude-opus-4-8"
    assert s.resolved_gate_model == MODEL_ROLE_DEFAULTS["anthropic"]["router"]


def test_gate_uses_the_users_model_on_openai_compatible():
    """No canonical model exists for a BYO endpoint, so the pick is the only
    model the gate can run on. The Settings UI carries the speed note."""
    s = UserSettings(
        planning_provider=Provider.OPENAI_COMPATIBLE,
        coding_provider=Provider.OPENAI_COMPATIBLE,
        router_provider=Provider.OPENAI_COMPATIBLE,
        planning_model="my-model",
        coding_model="my-model",
        router_model="my-fast-model",
        openai_compatible_api_key=SecretStr("sk-compat"),
        openai_base_url="https://my-proxy.example.com/v1",
    )

    assert s.resolved_gate_model == "my-fast-model"


def test_the_row_is_told_which_model_gates(monkeypatch):
    """The Settings row shows the gate's model rather than inferring it from the
    provider (ENG-1851): the UI ships OTA on its own cadence and can resolve the
    row's provider differently from the server, so the server states the answer.
    Fresh from the map just persisted, like the pair."""
    _stub_listing(
        monkeypatch,
        ids=["mindshub_air", "sonnet", "haiku", "kimi"],
        enabled={"mindshub_air": True, "sonnet": True, "haiku": True, "kimi": True},
        role_defaults={"planning": "sonnet", "coding": "haiku", "router": "kimi"},
    )

    with _Endpoint() as endpoint:
        payload = endpoint.call()

    assert payload["gate"] == {"provider": "minds-cloud", "model": "kimi", "followsRouterPick": False}
    # The same answer the pair gives for the role, and the one a turn resolves to.
    assert payload["gate"]["model"] == payload["recommendedPair"]["minds-cloud"][2]


def test_settings_are_told_which_gate_decides_turns(monkeypatch):
    """`routing` states the gate turns use (jev_route.gate_mode), so the
    decision-model section shows what actually happens."""
    _stub_listing(
        monkeypatch,
        ids=["mindshub_air", "sonnet", "haiku", "kimi"],
        enabled={"mindshub_air": True, "sonnet": True, "haiku": True, "kimi": True},
        role_defaults={"planning": "sonnet", "coding": "haiku", "router": "kimi"},
    )

    async def zdr_off(**_kwargs):
        return ZdrState.OFF

    monkeypatch.setattr("cowork.services.mindshub_zdr.zdr_state_for", zdr_off)
    with _Endpoint() as endpoint:
        payload = endpoint.call()

    # `decisions`: what picks the shared browser's steps.
    assert payload["routing"] == {
        "mode": "jev", "routerProvider": "minds-cloud", "decisions": "mindshub", "canSetDecisionModel": True, "zdr": False,
        "zdrState": "off",
        # The decisions model decisions ask: nothing chosen and listed, so Jev (ENG-5770).
        "decisionModel": "jev",
    }
    # Kept for UIs that predate `routing`.
    assert "gate" in payload


def test_settings_say_which_model_each_role_runs_on(monkeypatch):
    """A saved pick the availability map marks unavailable stays saved, but `resolvedModels` names the model that runs."""
    _stub_listing(
        monkeypatch,
        ids=["mindshub_air", "sonnet"],
        enabled={"mindshub_air": True, "sonnet": False},
        role_defaults={"planning": "mindshub_air", "coding": "mindshub_air", "router": "mindshub_air"},
    )
    with _Endpoint() as endpoint:
        from cowork.services.settings import SettingService

        SettingService(endpoint.session).upsert_setting("planning_model", "sonnet")
        payload = endpoint.call()

    assert payload["resolvedModels"] == {"planning": "mindshub_air", "coding": "mindshub_air", "router": "mindshub_air"}


def test_settings_say_whether_the_caller_can_manage_the_org(monkeypatch):
    """`canManageOrg` is true on a local server and for an org admin, false for any other org member."""
    import dataclasses

    from cowork.principal import ORG_MANAGE_ROLE, Principal

    _stub_listing(
        monkeypatch,
        ids=["mindshub_air", "sonnet"],
        enabled={"mindshub_air": True, "sonnet": True},
        role_defaults={"planning": "sonnet", "coding": "sonnet", "router": "sonnet"},
    )
    org_scope = dataclasses.replace(LOCAL_SCOPE, org_mode=True)
    member = Principal(user_id="u", org_id="o", roles=frozenset())
    admin = Principal(user_id="u", org_id="o", roles=frozenset({ORG_MANAGE_ROLE}))

    def call(scope, principal):
        from cowork.api.v1.endpoints.settings import recommended_models

        return asyncio.run(recommended_models(FakeRequest(), scope, principal=principal))["canManageOrg"]

    with _Endpoint():
        assert call(LOCAL_SCOPE, None) is True
        assert call(org_scope, admin) is True
        assert call(org_scope, member) is False
        assert call(org_scope, None) is False


def test_settings_are_told_zdr_with_jev_switched_off(monkeypatch):
    """Classify and voice run on MindsHub without Jev gating turns, so the flag goes out there too."""
    _stub_listing(
        monkeypatch,
        ids=["mindshub_air", "kimi"],
        enabled={"mindshub_air": False, "kimi": True},
        role_defaults={"planning": "kimi", "coding": "kimi", "router": "kimi"},
    )

    async def zdr_on(**kwargs):
        return ZdrState.ON

    monkeypatch.setattr("cowork.services.mindshub_zdr.zdr_state_for", zdr_on)
    with _Endpoint() as endpoint:
        from cowork.services.settings import SettingService

        SettingService(endpoint.session).upsert_setting("jev_decisions_enabled", "false")
        payload = endpoint.call()

    assert payload["routing"]["mode"] == "off"
    assert payload["routing"]["zdr"] is True


def test_settings_are_told_when_zdr_keeps_jev_off(monkeypatch):
    """Under ZDR turns skip Jev, so Settings can show the switch off and disabled."""
    _stub_listing(
        monkeypatch,
        ids=["mindshub_air", "kimi"],
        enabled={"mindshub_air": False, "kimi": True},
        role_defaults={"planning": "kimi", "coding": "kimi", "router": "kimi"},
    )
    asked = {}

    async def zdr_on(**kwargs):
        asked.update(kwargs)
        return ZdrState.ON

    monkeypatch.setattr("cowork.services.mindshub_zdr.zdr_state_for", zdr_on)
    with _Endpoint() as endpoint:
        payload = endpoint.call()

    assert (payload["routing"]["zdr"], payload["routing"]["zdrState"]) == (True, "on")
    # Nor can Jev pick the browser's steps, so the browser has no decisions model.
    assert payload["routing"]["decisions"] is None
    # Asked with the stored settings, the same answer a turn gets.
    assert asked["settings"].minds_api_key is not None


def test_settings_tell_an_unreadable_zdr_answer_from_zdr_on(monkeypatch):
    """Unknown still keeps Jev off, but `zdrState` lets Settings say so without naming ZDR."""
    _stub_listing(
        monkeypatch,
        ids=["mindshub_air", "kimi"],
        enabled={"mindshub_air": True, "kimi": True},
        role_defaults={"planning": "kimi", "coding": "kimi", "router": "kimi"},
    )

    async def zdr_unknown(**_kwargs):
        return ZdrState.UNKNOWN

    monkeypatch.setattr("cowork.services.mindshub_zdr.zdr_state_for", zdr_unknown)
    with _Endpoint() as endpoint:
        payload = endpoint.call()

    assert (payload["routing"]["zdr"], payload["routing"]["zdrState"]) == (True, "unknown")


def test_the_gate_model_is_availability_adjusted_like_resolution_is(monkeypatch):
    _stub_listing(
        monkeypatch,
        ids=["mindshub_air", "kimi"],
        enabled={"mindshub_air": True, "kimi": False},
        role_defaults={"planning": "kimi", "coding": "kimi", "router": "kimi"},
    )

    with _Endpoint() as endpoint:
        payload = endpoint.call()

    assert payload["gate"]["model"] == "mindshub_air"
