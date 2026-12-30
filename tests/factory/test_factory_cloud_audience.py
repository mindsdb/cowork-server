"""Several people of one organization in one shared project, over the hosted API on a real PostgreSQL.

Ana makes the records in a project Cam owns. Ben sees the project and is no editor of it, Dee doesn't see it, and Eve is an
organization admin who doesn't see it either. ``WORD`` stands for what Ana typed: it is planted in every field that
stores a person's words, so a read that returns it to anyone but Ana fails here whatever field it came through.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

import pytest

from cowork.db.scoped import TenantScope
from cowork.factory import events
from cowork.factory.ask_broker import get_ask_broker
from cowork.factory.ask_records import Ask, Handoff, Proposal, RuleItem
from cowork.factory.caller import working_as
from cowork.factory.event_stream import append_event
from cowork.factory.models import AskRow
from cowork.factory.records import launch_pick
from cowork.factory.work_item_contracts import WorkItemCreate
from cowork.factory.work_items import create_work_item, start_work_item
from cowork.factory.write_path import write_transaction
from cowork.services import mindshub_teams
from cowork.services.mindshub_teams import MindsHubTeamListing
from tests.factory import test_factory_cloud_organizations as organizations
from tests.factory.test_factory_cloud_organizations import ACME, ANA, BEN, CAM, GLOBEX, Cloud

pytestmark = pytest.mark.postgres_service
factory_cloud = organizations.factory_cloud

DEE, EVE = (UUID(f"0c000000-0000-4000-8000-00000000000{number}") for number in (4, 5))
WORD = "zebrafish"
FACTORY = "/api/v1/factory"
EVERYONE = f"{FACTORY}/state?whose=everyone&include=repositories&include=dropped"
AGENT, SEARCH = "0f000000-0000-4000-8000-00000000000f", "/api/v1/search/factory"


@dataclass(frozen=True)
class Work:
    """One of Ana's work items with an agent, three open asks and a history."""

    project: str
    item: str
    agent: str = AGENT


class Crew:
    def __init__(self, cloud: Cloud) -> None:
        self.cloud = cloud

    def acts(self, person: UUID, *, organization: UUID = ACME):
        """Work as ``person``, as a request of theirs does past the gate."""
        return working_as(TenantScope(org_mode=True, org_id=str(organization), user_id=str(person)))

    def project(self, name: str = "shared", **sharing) -> str:
        return self.cloud.project(organization=ACME, owner=CAM, name=name, **{"viewers": (BEN,), "editors": (ANA,)} | sharing)

    def get(self, path: str, person: UUID, **options):
        return self.cloud.ask("GET", path, organization=options.pop("organization", ACME), person=person, **options)

    def narrow(self, project: str, *people: UUID) -> None:
        """Share ``project`` with ``people`` alone, all viewers."""
        named = ", ".join(f'"{person}"' for person in people)
        roles = ", ".join(f'"{person}": "viewer"' for person in people)
        self.cloud.everything(
            f"UPDATE project_access SET allowed_user_ids = '[{named}]', user_roles = '{{{roles}}}'"
            f" WHERE project_id = '{UUID(project)}'"
        )

    def work(self, project: str, *, agent: str = AGENT, title: str = "Fix the login") -> Work:
        uri = self.cloud.db_uri
        with self.acts(ANA):
            item = create_work_item(
                db_uri=uri, owner_user_id=str(ANA), project_id=project, item=WorkItemCreate(title=title, text=f"{WORD} fails"),
            ).id
            start_work_item(
                db_uri=uri, owner_user_id=str(ANA), work_item_id=item, session_id=agent, flow_step="start_work",
                launch_id="launch", start_line=f"Go: {WORD}",
            )
            scope = dict(user_id=str(ANA), project_id=project, work_item_id=item, session_id=agent, harness="claude_code")
            append_event(db_uri=uri, event=events.SessionLaunching(**scope, source="launcher", data=events.SessionLaunchingData(
                name="plan the login", mode="manual", flow_agent="start_work", launch_mode="own_login",
                launch=launch_pick(launched=events.HarnessPick(harness="claude_code", mode="manual", launch_mode="own_login")),
            )))
            for event in (
                events.TurnStarted(**scope, source="hook", harness_session_id="c", data=events.TurnStartedData(
                    turn_index=1, prompt=f"{WORD} deploy key", opened_by="user", prompt_digest="a" * 64,
                    spans=[events.PromptSpan(start=0, end=9, origin="typed")],
                )),
                events.ToolUsed(**scope, source="hook", harness_session_id="c", data=events.ToolUsedData(
                    tool_name="mcp__cowork__memory_propose", success=True, input={"quote": WORD}, output=f"Kept {WORD}",
                )),
                events.ToolUsed(**scope, source="hook", harness_session_id="c", data=events.ToolUsedData(
                    tool_name="Bash", success=True, input={"command": "make test"}, output="passed",
                )),
            ):
                append_event(db_uri=uri, event=event)
            self._asks(scope=scope)
        return Work(project=project, item=item, agent=agent)

    def _asks(self, *, scope: dict[str, str]) -> None:
        broker = get_ask_broker(db_uri=self.cloud.db_uri)
        base = dict(harness="claude_code", session_id=scope["session_id"], work_item_id=scope["work_item_id"],
                    answerable_in=["inbox"], opened_at=datetime.now(UTC))
        opened = (
            Ask(**base, ask_id=f"{scope['session_id']}-next", kind="next_agent", summary="Start Build?", proposal=Proposal(
                flow_agent="build", work_item_id=scope["work_item_id"], start_line=f"Build: {WORD}", harness="claude_code",
                working_folder="/", start_line_heads={"claude_code": f"/build {WORD}"},
            )),
            Ask(**base, ask_id=f"{scope['session_id']}-rule", kind="rule_proposal", summary="Save a rule?", rules=[RuleItem(
                slot="rules", text="Always run the tests", quote=WORD, scope="project",
            )]),
            Ask(**base, ask_id=f"{scope['session_id']}-question", kind="question", summary="Which login page?"),
        )
        for ask in opened:
            assert broker.open(ask=ask, user_id=scope["user_id"], project_id=scope["project_id"], source="mcp") is not None
        with write_transaction(db_uri=self.cloud.db_uri) as session:
            row = session.get(AskRow, f"{scope['session_id']}-next")
            row.handoff = Handoff(
                kind="next", flow_agent="build", report_written=True, note=WORD, sent_back="starts",
            ).model_dump(mode="json")


@pytest.fixture
def crew(factory_cloud) -> Crew:
    return Crew(factory_cloud)


def _reads(work: Work) -> dict[str, str]:
    """Each read the gate opens to a project's audience, by name."""
    return {
        "state": EVERYONE, "item events": f"{FACTORY}/work-items/{work.item}/events",
        "agent events": f"{FACTORY}/sessions/{work.agent}/events", "search": f"{SEARCH}?q=login",
    }


def test_a_teammate_reads_every_record_and_none_of_the_words_their_author_typed(crew):
    work = crew.work(crew.project())

    for name, path in _reads(work).items():
        own, other = crew.get(path, ANA), crew.get(path, BEN)
        assert (own.status_code, other.status_code) == (200, 200), (name, other.text)
        # The author's own answer holds the word, so its absence below says something.
        assert (WORD in own.text) == (name != "search"), name
        assert WORD not in other.text, name

    state = crew.get(EVERYONE, BEN).json()
    (agent,), (item,) = state["sessions"], state["work_items"]
    assert (agent["session_id"], agent["author_id"], item["title"], item["owner_user_id"]) == (
        AGENT, str(ANA), "Fix the login", str(ANA))
    assert (item["prompts"], item["prompt_hidden"]) == ([], True)
    # Ana's rule card is hers alone, and her other asks say what they ask.
    asks = {ask["kind"]: ask for ask in state["open_asks"]}
    assert set(asks) == {"next_agent", "question"}
    assert (asks["next_agent"]["proposal"]["start_line"], asks["next_agent"]["prompt_hidden"]) == ("", True)
    assert (asks["question"]["summary"], "prompt_hidden" in asks["question"]) == ("Which login page?", False)


def test_the_events_say_where_a_prompt_was_left_out(crew):
    work = crew.work(crew.project())

    def items(person: UUID, path: str) -> list[dict]:
        return crew.get(_reads(work)[path], person).json()["items"]

    started, proposed, ran = (event["data"] for event in items(BEN, "agent events"))
    assert started == {"turn_index": 1, "opened_by": "user", "engine_turn_id": None, "prompt_hidden": True}
    assert (proposed["prompt_hidden"], "input" in proposed, "output" in proposed) == (True, False, False)
    assert (ran["input"], ran["output"], "prompt_hidden" in ran) == ({"command": "make test"}, "passed", False)
    assert "prompt_hidden" not in str(items(ANA, "agent events"))

    opened = {event["data"]["kind"] for event in items(BEN, "item events") if event["kind"] == "ask.opened"}
    assert opened == {"next_agent", "question"}
    assert {event["data"]["kind"] for event in items(ANA, "item events") if event["kind"] == "ask.opened"} == opened | {
        "rule_proposal"}


def test_nobody_finds_a_record_by_a_word_of_its_prompt(crew):
    crew.work(crew.project())

    assert crew.get(f"{SEARCH}?q={WORD}", BEN).json() == {"results": []}
    found = crew.get(f"{SEARCH}?q=login", BEN).json()["results"]
    assert {hit["type"] for hit in found} == {"work_item", "agent", "page"}
    # The item waits on Ana, so it needs nothing of Ben.
    assert {person: hit["needs_you"] for person in (ANA, BEN) for hit in crew.get(
        f"{SEARCH}?q=login", person).json()["results"] if hit["type"] == "work_item"} == {ANA: True, BEN: False}


def test_the_state_is_the_callers_own_unless_it_asks_for_everyones(crew):
    crew.work(crew.project())
    plain = crew.get(f"{FACTORY}/state", BEN).json()

    assert (plain["sessions"], plain["open_asks"], plain["work_items"]) == ([], [], [])
    assert [row["session_id"] for row in crew.get(f"{FACTORY}/state", ANA).json()["sessions"]] == [AGENT]
    assert crew.get(f"{FACTORY}/state?whose=anyone", BEN).status_code == 422


def test_a_teammates_window_is_told_nothing_it_would_act_on(crew):
    """Each of these fields makes the window that reads it start, answer, close or restart something by itself."""
    work = crew.work(crew.project())
    crew.cloud.everything(
        f"UPDATE factory_work_items SET pending_close = 'cleanup', snoozed_until = now() WHERE id = '{work.item}'")
    crew.cloud.everything(
        "INSERT INTO factory_coordinator_suggestions (org_id, work_item_id, reason, notes, session_id, stored_at)"
        f" VALUES ('{ACME}', '{work.item}', 'A small fix', 'Read auth.py first.', '{AGENT}', now())")

    (own_item,), (item,) = (crew.get(EVERYONE, person).json()["work_items"] for person in (ANA, BEN))
    assert (own_item["pending_close"], own_item["snoozed_until"] is None) == ("cleanup", False)
    # Plan's start line quotes the notes, and only the author's window starts Plan.
    assert (own_item["coordinator_notes"], item["coordinator_notes"]) == ("Read auth.py first.", None)
    assert (item["pending_close"], item["snoozed_until"], item["suggestion"], item["start_sign_off"],
            item["close_handoff"], item["takes_linear_ticket"]) == (None, None, None, None, None, False)
    state = crew.get(EVERYONE, BEN).json()
    (agent,), hand_off = state["sessions"], next(ask for ask in state["open_asks"] if ask["kind"] == "next_agent")
    assert (agent["owes_start_line"], agent["plan_restart"], agent.get("picks_restart_due", False)) == (False, None, False)
    assert ("sent_back" in hand_off["handoff"], "auto" in hand_off) == (False, False)
    assert (state["unread"], state["session_costs"]) == ([], [])


@pytest.mark.parametrize("person", [DEE, EVE])
def test_someone_who_cannot_see_the_project_finds_nothing(crew, person):
    work = crew.work(crew.project())
    reads = _reads(work)

    # An organization's admin sees a project the way its other members do.
    def get(name: str):
        return crew.get(reads[name], person, roles="manage-organization")

    state = get("state").json()
    assert (state["sessions"], state["open_asks"], state["work_items"], get("search").json()["results"]) == ([], [], [], [])
    assert (get("item events").status_code, get("item events").json()) == (404, {"detail": "work_item_not_found"})
    assert (get("agent events").status_code, get("agent events").json()) == (404, {"detail": "session_not_found"})


def test_a_project_narrowed_to_its_author_closes_to_the_teammate_at_once(crew):
    work = crew.work(project := crew.project())
    assert crew.get(_reads(work)["agent events"], BEN).status_code == 200

    crew.narrow(project, ANA)

    assert [crew.get(_reads(work)[name], BEN).status_code for name in ("item events", "agent events")] == [404, 404]
    assert crew.get(EVERYONE, BEN).json()["work_items"] == []
    assert [crew.get(_reads(work)[name], ANA).status_code for name in ("item events", "agent events")] == [200, 200]


def test_an_author_the_project_is_no_longer_shared_with_loses_the_records(crew):
    work = crew.work(project := crew.project())
    crew.narrow(project, BEN)

    for path in (EVERYONE, f"{FACTORY}/state"):
        state = crew.get(path, ANA).json()
        assert [state[part] for part in ("sessions", "open_asks", "work_items", "unread")] == [[], [], [], []]
    assert [crew.get(_reads(work)[name], ANA).status_code for name in ("item events", "agent events")] == [404, 404]
    assert crew.get(f"{SEARCH}?q=login", ANA).json() == {"results": []}


def test_an_author_keeps_the_records_of_a_deleted_project(crew):
    work = crew.work(project := crew.project())
    assert crew.cloud.ask("DELETE", f"/api/v1/projects/{project}", organization=ACME, person=CAM).status_code == 204

    assert [item["id"] for item in crew.get(f"{FACTORY}/state", ANA).json()["work_items"]] == [work.item]
    assert crew.get(_reads(work)["item events"], ANA).status_code == 200
    assert [crew.get(_reads(work)["item events"], person).status_code for person in (BEN, CAM)] == [404, 404]


def test_another_organization_reads_nothing(crew):
    work = crew.work(crew.project())
    elsewhere = {name: crew.get(path, ANA, organization=GLOBEX) for name, path in _reads(work).items()}

    assert (elsewhere["item events"].status_code, elsewhere["agent events"].status_code) == (404, 404)
    assert (elsewhere["state"].json()["work_items"], elsewhere["search"].json()["results"]) == ([], [])


@pytest.fixture
def teams_down(monkeypatch) -> Iterator[None]:
    async def unreachable(**_):
        return MindsHubTeamListing(reachable=False)

    monkeypatch.setattr(mindshub_teams, "fetch_mindshub_teams", unreachable)
    yield


def test_while_mindshub_is_silent_an_author_keeps_their_records_and_a_stranger_learns_nothing(crew, teams_down):
    work = crew.work(project := crew.project())
    crew.cloud.everything(
        "UPDATE project_access SET allowed_user_ids = '[]', user_roles = '{}',"
        f" allowed_team_ids = '[\"{DEE}\"]', team_roles = '{{\"{DEE}\": \"editor\"}}' WHERE project_id = '{UUID(project)}'")
    events_path = _reads(work)["item events"]

    assert crew.get(events_path, ANA, bearer="b").status_code == 200
    assert [item["id"] for item in crew.get(EVERYONE, ANA, bearer="b").json()["work_items"]] == [work.item]
    # The same answer for a record that isn't there.
    missing = f"{FACTORY}/work-items/0e000000-0000-4000-8000-00000000000e/events"
    refused = [crew.get(path, BEN, bearer="b") for path in (events_path, missing)]
    assert [(answer.status_code, answer.json()["detail"]["code"]) for answer in refused] == [(503, "mindshub_unreachable")] * 2


NOT_AUTHOR, UNKNOWN = (403, "not_author"), (404, "Not Found")


def _refusal(answer) -> tuple[int, str]:
    return answer.status_code, answer.json()["detail"]


def test_a_teammate_changes_nothing(crew):
    """The project's owner and an organization's admin are teammates here too."""
    work = crew.work(crew.project(viewers=(BEN, EVE)))
    todo = crew.cloud.capture(organization=ACME, person=ANA, project=work.project, title="Later").json()["id"]
    before = crew.cloud.everything("SELECT count(*) FROM factory_events")
    send = {"state": "queued", "session_id": work.agent, "box": "chat", "text": "Do it"}

    for person in (BEN, CAM, EVE):
        def change(method: str, path: str, **body):
            return _refusal(crew.cloud.ask(
                method, f"{FACTORY}{path}", organization=ACME, person=person, roles="manage-organization", **body))

        assert change("DELETE", f"/work-items/{todo}") == NOT_AUTHOR
        assert change("PATCH", f"/work-items/{work.item}", title="Mine now") == NOT_AUTHOR
        assert change("POST", f"/asks/{work.agent}-question/answer", decision="answer") == NOT_AUTHOR
        assert change("PUT", f"/send-records/rec_{'0' * 32}", **send) == NOT_AUTHOR
    assert crew.cloud.everything("SELECT count(*) FROM factory_events") == before


def test_an_author_edits_their_work_item_and_a_stranger_finds_none(crew):
    work = crew.work(crew.project())

    def rename(person: UUID, **fields):
        return crew.cloud.ask("PATCH", f"{FACTORY}/work-items/{work.item}", organization=ACME, person=person, **fields)

    renamed = rename(ANA, title="Fix the sign-in", priority=2)
    assert (renamed.status_code, renamed.json()["title"], renamed.json()["priority"]) == (200, "Fix the sign-in", 2)
    assert _refusal(rename(DEE, title="Mine now")) == (404, "work_item_not_found")
    (item,) = crew.get(EVERYONE, BEN).json()["work_items"]
    assert item["title"] == "Fix the sign-in"


def test_a_route_org_mode_does_not_serve_stays_unknown_to_its_author_and_to_a_stranger(crew):
    work = crew.work(crew.project())
    send = {"state": "queued", "session_id": work.agent, "box": "chat", "text": "Do it"}

    for person in (ANA, DEE):
        for method, path, body in (
            ("POST", f"/asks/{work.agent}-question/answer", {"decision": "answer"}),
            ("PUT", f"/send-records/rec_{'0' * 32}", send),
        ):
            answer = crew.cloud.ask(method, f"{FACTORY}{path}", organization=ACME, person=person, **body)
            assert _refusal(answer) == UNKNOWN, (person, path)


@pytest.mark.parametrize("body", [{}, {"session_id": 7}, {"session_id": "a\x00b"}, {"session_id": ["x"]}])
def test_a_send_that_names_no_agent_is_unknown(crew, body):
    answer = crew.cloud.ask("PUT", f"{FACTORY}/send-records/rec_{'0' * 32}", organization=ACME, person=BEN, **body)

    assert answer.status_code == 404
