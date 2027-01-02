"""``FACTORY_SIGNED_IN_ROUTES``, held to the app's routes both ways, and ``start_owner``'s two refusals.

Desktop main mirrors ``FACTORY_SIGNED_IN_ROUTES`` and adds ``FACTORY_SIGNED_IN_HEADER`` to each listed call, so a
route that needs the header and isn't listed refuses every call desktop main makes to it, and a listed route that
doesn't exist or doesn't read the header is a stale entry. A route needs the header when:

- ``start_owner`` is in its dependency tree, as FastAPI resolves it, so an alias such as ``Owner`` or ``WindowOwner``
  counts wherever it is defined, and no list of aliases is kept here;
- a function in its tree names ``start_owner`` in its body, directly or through a function of this repository it
  names, as ``submit_turn`` does through ``allow_engine_input`` and ``answer_ask`` does in a ``partial``;
- or a ``Header`` parameter in its tree reads the header itself, as the Library's ``signed_in_owner`` does.

The walk reads the app ``create_app()`` builds, so each path is the full template FastAPI registers, with its
router's prefix.
"""

from __future__ import annotations

import ast
import importlib
import inspect
import logging
import re
import sys
import textwrap
from collections import ChainMap
from collections.abc import Iterator, Mapping
from functools import cache, partial
from pathlib import Path
from types import FunctionType, ModuleType
from uuid import uuid4
from typing import Annotated, NamedTuple, get_args

import pytest
from fastapi import Depends, FastAPI, Header, Request
from fastapi.dependencies.models import Dependant
from fastapi.routing import APIRoute

import cowork
from cowork import app_secret
from cowork.factory.contract import (
    FACTORY_ASSERTION_REQUIRED, FACTORY_COORDINATOR_LIFECYCLE_PATH, FACTORY_COORDINATOR_PATH, FACTORY_MODEL_MENU_PATH,
    FACTORY_PROJECT_CLAUDE_TRUST_PATH, FACTORY_PROJECT_EXTRA_FOLDERS_PATH, FACTORY_PROJECT_MESSAGE_SESSIONS_PATH,
    FACTORY_SIGNED_IN_HEADER, FACTORY_SIGNED_IN_ROUTES, FACTORY_SUB_SESSIONS_PATH,
    FACTORY_TRAY_ANTON_RESPONSE_PATH, FACTORY_WORK_ITEMS_PATH, QUEUED_START_HOLD_PATH, QUEUED_START_PATH,
    SIGNED_IN_ACCOUNT_REQUIRED, FactorySignedInRoute,
)
from cowork.factory.repository_import_contract import REPOSITORY_IMPORT_ADD_PATH, REPOSITORY_IMPORT_PREVIEW_PATH
from cowork.factory.environment import FACTORY_OWNER_USER_ID_VAR, require_factory_owner, require_signed_in_owner
from cowork.factory.model_menu import model_menu
from cowork.factory.start_routes import start_owner
from cowork.server import create_app
from tests.factory import test_start_box
from tests.factory.test_launch_go import DESKTOP, HANDOFF, OWNER, WINDOW

api = test_start_box.api
START = test_start_box.START

#: The folders whose functions the walk follows: cowork's own, and this one's for the walk's own cases below.
_OWN_FOLDERS = (Path(cowork.__file__).resolve().parent, Path(__file__).resolve().parent)
MENU = {"harness": "claude_code", "models": []}


class Call(NamedTuple):
    path: str
    method: str


def _dependants(dependant: Dependant) -> Iterator[Dependant]:
    """The route's dependant and every one under it: its router's and its own dependencies, each ``Depends`` of the
    endpoint's parameters, and theirs."""
    yield dependant
    for sub in dependant.dependencies:
        yield from _dependants(sub)


def _cowork_module(name: str) -> bool:
    return name.partition(".")[0] == "cowork"


def _imported(*, function: FunctionType, body: list[ast.stmt]) -> dict[str, object]:
    """What the function's own imports of cowork's modules bind, by the name they bind. Another package's module, such
    as one only Windows has, holds none of this repository's functions, so the walk never imports it."""
    package = sys.modules[function.__module__].__package__
    bound: dict[str, object] = {}
    for node in (node for statement in body for node in ast.walk(statement)):
        if isinstance(node, ast.ImportFrom) and (node.level or _cowork_module(node.module or "")):
            module = importlib.import_module("." * node.level + (node.module or ""), package=package)
            bound.update({alias.asname or alias.name: getattr(module, alias.name, None) for alias in node.names})
        elif isinstance(node, ast.Import):
            for alias in node.names:
                name = alias.name if alias.asname else alias.name.partition(".")[0]
                if _cowork_module(name):
                    bound[alias.asname or name] = importlib.import_module(name)
    return bound


def _own(source: str | None) -> bool:
    """Whether a file lies in one of ``_OWN_FOLDERS``."""
    return source is not None and any(Path(source).resolve().is_relative_to(folder) for folder in _OWN_FOLDERS)


def _resolve(node: ast.AST, names: Mapping[str, object]) -> object | None:
    """The object a name, or an attribute of one of this repository's modules, in a function's body stands for, else
    None. Another package's module holds none of this repository's functions."""
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.Attribute):
        base = _resolve(node.value, names)
        if isinstance(base, ModuleType) and _own(getattr(base, "__file__", None)):
            return getattr(base, node.attr, None)
    return None


@cache
def _named(function: FunctionType) -> tuple[object, ...]:
    """Every object the function's body names, from its own imports, the names it closes over or its module's
    globals. A ``def``'s decorators stay out: a route decorator's ``dependencies`` are in the route's dependency tree
    already."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    definition = tree.body[0]
    body = definition.body if isinstance(definition, ast.FunctionDef | ast.AsyncFunctionDef) else tree.body
    closed_over = inspect.getclosurevars(function).nonlocals
    names = ChainMap(_imported(function=function, body=body), closed_over, function.__globals__)
    nodes = (node for statement in body for node in ast.walk(statement))
    return tuple(found for node in nodes if (found := _resolve(node, names)) is not None)


def _reaches_the_owner_check(call: object) -> bool:
    """Whether ``call`` is ``start_owner`` or ``require_signed_in_owner``, the check every listed route runs, or
    names one in its body, or names a function of this repository that does, at any depth."""
    stack, seen = [call], set()
    while stack:
        current = stack.pop()
        if current is start_owner or current is require_signed_in_owner:
            return True
        if isinstance(current, FunctionType) and current not in seen:
            seen.add(current)
            function = inspect.unwrap(current)
            if isinstance(function, FunctionType) and _own(function.__code__.co_filename):
                stack.extend(_named(function))
    return False


def _reads_the_header(dependant: Dependant) -> bool:
    header = FACTORY_SIGNED_IN_HEADER.lower()
    return any((param.alias or "").lower().replace("_", "-") == header for param in dependant.header_params)


def _needs_the_header(route: APIRoute) -> bool:
    return any(
        _reaches_the_owner_check(dependant.call) or _reads_the_header(dependant)
        for dependant in _dependants(route.dependant)
    )


def _calls(app: FastAPI) -> dict[Call, bool]:
    """Each method but HEAD of every HTTP route on ``app``, and whether the route needs the header."""
    calls: dict[Call, bool] = {}
    for route in app.routes:
        if isinstance(route, APIRoute):
            needs = _needs_the_header(route)
            calls.update({Call(route.path, method): needs for method in route.methods - {"HEAD"}})
    return calls


LISTED = {Call(route.path, route.method) for route in FACTORY_SIGNED_IN_ROUTES}


@pytest.fixture(scope="module")
def app_calls() -> dict[Call, bool]:
    return _calls(create_app())


def test_every_route_that_needs_the_header_is_listed(app_calls):
    unlisted = sorted(call for call, needs in app_calls.items() if needs and call not in LISTED)
    assert unlisted == [], (
        "these routes run start_owner or require_signed_in_owner, or read FACTORY_SIGNED_IN_HEADER, so desktop main "
        f"must send the header, and FACTORY_SIGNED_IN_ROUTES doesn't list them. Add each one: {unlisted}"
    )


def test_every_listed_route_exists_and_needs_the_header(app_calls):
    missing = sorted(LISTED - app_calls.keys())
    assert missing == [], f"FACTORY_SIGNED_IN_ROUTES lists these, and the app has no such route: {missing}"
    stale = sorted(call for call in LISTED if app_calls.get(call) is False)
    assert stale == [], (
        f"FACTORY_SIGNED_IN_ROUTES lists these, and none runs the owner check or reads the header. Remove them: {stale}"
    )


def test_the_list_is_sorted_by_path_and_then_method_and_names_each_route_once():
    keys = [(route.path, route.method) for route in FACTORY_SIGNED_IN_ROUTES]
    assert keys == sorted(set(keys))


def test_the_mirrored_names_hold_their_values():
    """Desktop main mirrors the refusal, the model's fields and its methods."""
    assert FACTORY_ASSERTION_REQUIRED == "factory_assertion_required"
    assert list(FactorySignedInRoute.model_fields) == ["method", "path"]
    assert get_args(FactorySignedInRoute.model_fields["method"].annotation) == ("GET", "POST", "PUT", "PATCH", "DELETE")
    assert FactorySignedInRoute(method="PUT", path=FACTORY_MODEL_MENU_PATH) in FACTORY_SIGNED_IN_ROUTES


# The walk's own cases: an alias defined here, which no code names, a dependency that takes it, a helper two calls
# down, a ``partial``, an import inside the handler and a ``Header`` parameter each count; a mention in text and
# another owner dependency don't.
WalkOwner = Annotated[str, Depends(start_owner)]


def _owner_of(*, request: Request) -> str:
    return _owner_below(request=request)


def _owner_below(*, request: Request) -> str:
    return start_owner(request=request)


def _takes_the_alias(owner: WalkOwner) -> str:
    return owner


def _walk_app() -> FastAPI:
    app = FastAPI()

    @app.get("/alias")
    def alias(owner: WalkOwner) -> str:
        return owner

    @app.get("/dependency-of-a-dependency", dependencies=[Depends(_takes_the_alias)])
    def dependency_of_a_dependency() -> None:
        return None

    @app.post("/helper")
    def helper(request: Request, flag: bool = False) -> str:
        return _owner_of(request=request) if flag else ""

    @app.post("/partial")
    def later(request: Request) -> str:
        return str(partial(start_owner, request=request))

    @app.post("/import")
    def imported(request: Request) -> str:
        from cowork.factory.start_routes import start_owner as owner

        return owner(request=request)

    @app.post("/direct")
    def direct(request: Request) -> str:
        return require_signed_in_owner(request=request, signed_in=request.headers.get(FACTORY_SIGNED_IN_HEADER))

    def owner_from(check):
        def owner(request: Request) -> str:
            return check(request=request)

        return owner

    @app.post("/closure")
    def closure(owner: str = Depends(owner_from(start_owner))) -> str:
        return owner

    @app.put("/header")
    def header(signed_in: str | None = Header(default=None, alias=FACTORY_SIGNED_IN_HEADER)) -> str:
        return signed_in or ""

    @app.get("/text")
    def text() -> str:
        return "start_owner"

    @app.get("/another-owner")
    def another_owner(owner: str = Depends(require_factory_owner)) -> str:
        return owner

    return app


def test_the_walk_finds_the_owner_check_through_aliases_helpers_imports_and_closures_and_the_header_by_parameter():
    found = {call.path for call, needs in _calls(_walk_app()).items() if needs}

    assert found == {
        "/alias", "/dependency-of-a-dependency", "/helper", "/partial", "/import", "/direct", "/closure", "/header",
    }


# start_owner's two refusals, through the route whose missing header showed every launch as signed out.
def _refusals(caplog) -> list[str]:
    return [
        record.reason for record in caplog.records
        if record.name == "cowork.common.request_logging" and getattr(record, "event", None) == "request_refused"
    ]


@pytest.mark.parametrize("owner", ["", None], ids=["signed-out-window", "outside-the-desktop"])
async def test_a_sidecar_without_an_owner_answers_signed_in_account_required_with_or_without_the_header(
    api, factory_home, monkeypatch, caplog, owner,
):
    if owner is None:
        monkeypatch.delenv(FACTORY_OWNER_USER_ID_VAR)
    else:
        monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, owner)
    async with api as client:
        with caplog.at_level(logging.WARNING, logger="cowork.common.request_logging"):
            answers = [
                await client.put(FACTORY_MODEL_MENU_PATH, headers=headers, json=MENU) for headers in (START, WINDOW)
            ]

    refusals = [(answer.status_code, answer.json()["detail"]) for answer in answers]
    assert refusals == [(401, SIGNED_IN_ACCOUNT_REQUIRED)] * 2
    assert _refusals(caplog) == [SIGNED_IN_ACCOUNT_REQUIRED] * 2
    assert model_menu(db_uri=factory_home.db_uri, owner=OWNER) is None


async def test_an_owner_without_the_header_answers_factory_assertion_required(api, factory_home, caplog):
    unmarked = [WINDOW, {**WINDOW, FACTORY_SIGNED_IN_HEADER: "0"}, {**WINDOW, FACTORY_SIGNED_IN_HEADER: "true"}]
    async with api as client:
        with caplog.at_level(logging.WARNING, logger="cowork.common.request_logging"):
            answers = [await client.put(FACTORY_MODEL_MENU_PATH, headers=headers, json=MENU) for headers in unmarked]
        assert model_menu(db_uri=factory_home.db_uri, owner=OWNER) is None
        kept = await client.put(FACTORY_MODEL_MENU_PATH, headers=START, json=MENU)

    refusals = [(answer.status_code, answer.json()["detail"]) for answer in answers]
    assert refusals == [(401, FACTORY_ASSERTION_REQUIRED)] * 3
    assert _refusals(caplog) == [FACTORY_ASSERTION_REQUIRED] * 3
    assert kept.status_code == 204
    assert model_menu(db_uri=factory_home.db_uri, owner=OWNER) is not None


# Every listed route, called through the real app in each case: an owner and no header, an owner and a header that
# isn't 1, and no owner with the header. The calls carry the desktop's bearer token, its app secret and the window's
# proof, so every guard before the signed-in check lets them through.
DESKTOP_WINDOW = {**DESKTOP, app_secret.WINDOW_PROOF_HEADER: HANDOFF.window_proof}
CASES = {
    "an owner and no header": (OWNER, DESKTOP_WINDOW, FACTORY_ASSERTION_REQUIRED),
    "an owner and a header that isn't 1": (
        OWNER, {**DESKTOP_WINDOW, FACTORY_SIGNED_IN_HEADER: "0"}, FACTORY_ASSERTION_REQUIRED,
    ),
    "no owner and the header": ("", {**DESKTOP_WINDOW, FACTORY_SIGNED_IN_HEADER: "1"}, SIGNED_IN_ACCOUNT_REQUIRED),
}
#: The value each path parameter takes where a placeholder would fail the route's own validation first.
PATH_VALUES = {
    "project_id": str(uuid4()), "session_id": str(uuid4()), "work_kind": "small_fix", "harness": "claude_code",
    "kind": "rules", "index": "0",
}
_PATH_PARAMETER = re.compile(r"\{([^}]+)\}")


class Inputs(NamedTuple):
    params: dict[str, str] = {}
    json: object = None


_PICK = {"model": None, "effort": None, "ultracode": False}
#: A body whose ``factory_input`` sends the turn through ``prompt_origins.allow_engine_input``.
_FACTORY_TURN = Inputs(json={"prompt": "Carry on", "factory_input": {"spans": []}})
#: What a route needs, beside its path, to reach its signed-in check: the query and body that pass the validation
#: FastAPI runs before a handler that calls ``start_owner`` itself, and, for a route that checks the header only on
#: some requests, a request that takes that branch.
INPUTS: dict[Call, Inputs] = {
    Call("/api/v1/coding/sessions/{session_id}/queue", "POST"): _FACTORY_TURN,
    Call("/api/v1/coding/sessions/{session_id}/steer", "POST"): _FACTORY_TURN,
    Call("/api/v1/coding/sessions/{session_id}/turns", "POST"): _FACTORY_TURN,
    # A hand-off decision is an answer that takes the owner.
    Call("/api/v1/factory/asks/{ask_id}/answer", "POST"): Inputs(json={"decision": "start"}),
    Call("/api/v1/factory/asks/{ask_id}/memory-change/diff", "GET"): Inputs(params={"external_version_id": "v1"}),
    Call(QUEUED_START_PATH, "DELETE"): Inputs(params={"queued_at": "2027-01-01T12:00:00Z"}),
    Call(QUEUED_START_PATH, "PUT"): Inputs(json={
        "answer": {"decision": "start", "opened_seq": 1, "pick": _PICK}, "holder_session_id": "build-1", "accepted": {},
    }),
    Call(QUEUED_START_HOLD_PATH, "PUT"): Inputs(json={"queued_at": "2027-01-01T12:00:00Z", "hold": {"code": "checks"}}),
    Call(FACTORY_COORDINATOR_PATH, "POST"): Inputs(json={
        "request_id": str(uuid4()), "project_id": str(uuid4()), "pick": _PICK, "memory_level": None,
    }),
    Call(FACTORY_SUB_SESSIONS_PATH, "POST"): Inputs(json={
        "request_id": str(uuid4()), "parent_session_id": "build-1", "passage": None, "note": None, "model": None,
        "effort": None, "ultracode": False, "forks": True, "may_write": False, "memory_level": None,
    }),
    Call(FACTORY_COORDINATOR_LIFECYCLE_PATH, "POST"): Inputs(json={
        "project_id": str(uuid4()), "session_id": "coord-1", "ask_id": "ask-1", "action": "cancel",
    }),
    Call("/api/v1/factory/memory/repositories/remove", "POST"): Inputs(json={"key": "repo", "fact_id": "0" * 64}),
    Call(FACTORY_MODEL_MENU_PATH, "PUT"): Inputs(json=MENU),
    Call("/api/v1/factory/projects/{project_id}/connections", "PATCH"): Inputs(json={}),
    Call(FACTORY_PROJECT_EXTRA_FOLDERS_PATH, "PUT"): Inputs(json={"folders": []}),
    Call(FACTORY_PROJECT_MESSAGE_SESSIONS_PATH, "PUT"): Inputs(json={"names": []}),
    Call(FACTORY_PROJECT_CLAUDE_TRUST_PATH, "PUT"): Inputs(json={
        "answers": [{"kind": "repository", "target": "repo-1", "trusted": True}],
    }),
    Call(REPOSITORY_IMPORT_ADD_PATH, "POST"): Inputs(json={
        "folder": "/nowhere", "names": ["a"], "row_revisions": {"a": "0" * 64}, "expected_settings_revision": "f" * 64,
        "preview_revision": "0" * 64,
    }),
    Call(REPOSITORY_IMPORT_PREVIEW_PATH, "POST"): Inputs(json={"folder": "/nowhere"}),
    Call("/api/v1/factory/sessions/{session_id}/submitted-input", "GET"): Inputs(params={"launch_seq": "1"}),
    Call("/api/v1/factory/sessions/{session_id}/submitted-input", "POST"): Inputs(json={
        "spans": [], "conversation": "conversation-1", "after_turn": 0, "launch_seq": 1, "sha256": "0" * 64,
        "length": 1,
    }),
    Call(FACTORY_WORK_ITEMS_PATH, "POST"): Inputs(json={
        "request_id": str(uuid4()), "project_id": str(uuid4()), "work_kind": "small_fix", "text": "Fix the flaky test",
        "pick": _PICK, "memory_level": None,
    }),
    Call("/api/v1/factory/work-items/{work_item_id}", "PATCH"): Inputs(json={}),
    Call("/api/v1/factory/work-items/{work_item_id}/findings-sync", "PUT"): Inputs(json={"enabled": False}),
    Call("/api/v1/factory/work-items/{work_item_id}/findings-sync/resolve", "POST"): Inputs(json={
        "action": "discard", "conflict_version": 1, "common_version": 2,
        "destination": {key: "shown" for key in (
            "owner_user_id", "work_item_id", "project_id", "page_id", "workspace_id", "viewer_id", "issue_id",
            "connection", "team", "ticket", "ticket_url",
        )},
    }),
    # A branch request takes the owner only when it carries an approval or a resume.
    Call("/api/v1/factory/work-items/{work_item_id}/branch", "POST"): Inputs(json={
        "flow_agent": "build", "environment": {}, "ask_id": "ask-1", "resume_opened_seq": 1,
    }),
    Call(FACTORY_TRAY_ANTON_RESPONSE_PATH, "GET"): Inputs(params={"send_id": "send-1"}),
    Call(FACTORY_TRAY_ANTON_RESPONSE_PATH, "POST"): Inputs(json={"input": "Read the tray"}),
}


async def test_every_listed_route_answers_each_refusal_in_its_case(api, monkeypatch, caplog):
    mismatches = {}
    async with api as client:
        for case, (owner, headers, expected) in CASES.items():
            monkeypatch.setenv(FACTORY_OWNER_USER_ID_VAR, owner)
            for call in sorted(LISTED):
                inputs = INPUTS.get(call, Inputs())
                path = _PATH_PARAMETER.sub(lambda match: PATH_VALUES.get(match[1], "placeholder"), call.path)
                caplog.clear()
                with caplog.at_level(logging.WARNING, logger="cowork.common.request_logging"):
                    answer = await client.request(
                        call.method, path, headers=headers, params=inputs.params, json=inputs.json,
                    )
                body = answer.json() if answer.headers.get("content-type") == "application/json" else answer.text
                # The request log names the same reason as the answer's detail.
                found = (answer.status_code, body.get("detail") if isinstance(body, dict) else body, _refusals(caplog))
                if found != (401, expected, [expected]):
                    mismatches[(call, case)] = found
    assert mismatches == {}, "these routes answer another way than their case expects:\n" + "\n".join(
        f"{call.method} {call.path}, {case}: {found}" for (call, case), found in mismatches.items()
    )
