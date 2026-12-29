"""Who opens the turn of a prompt Claude Code submits by itself, for a finished background task, a scheduled wakeup or a
cron: by Claude Code 2.1.355's own recordings (``fixtures/claude_2_1_355``) and by hand."""

from datetime import UTC, datetime
from uuid import uuid4

import pytest

from cowork.factory.models import FactoryPromptSubmission, FactorySendRecordRow
from cowork.factory.send_records import _digest_of
from cowork.factory.write_path import read_transaction, write_transaction
from tests.factory.test_peer_sends import CONVERSATION, SESSION, Agent, agent, attest, home, receipt  # noqa: F401

TASK_DONE = "<task-notification>\n<task-id>b1</task-id>\n<status>completed</status>\n</task-notification>"
CRON = "Check the build and tell the other agent."


def openers(agent: Agent) -> list[str]:
    return [event.data["opened_by"] for event in agent.events("turn.started")]


def crons(*prompts: str) -> list[dict]:
    return [{"id": str(number), "schedule": "* * * * *", "recurring": True, "prompt": prompt}
            for number, prompt in enumerate(prompts)]


@pytest.mark.parametrize(("run", "unattended"), [
    ("scheduled", 5), ("cron_due_midturn", 2), ("task_ends_midturn", 1), ("autonomous_loop", 3),
])
def test_each_recorded_turn_claude_code_opened_by_itself_reads_task_notification(home, run, unattended):
    agent = Agent(home)
    agent.replays(run)
    assert openers(agent) == ["user"] + ["task_notification"] * unattended
    assert agent.state() in {"idle", "waiting_outside"}


@pytest.mark.parametrize("text", [TASK_DONE, CRON])
def test_the_same_text_the_user_submitted_opens_the_users_turn(agent, text):
    agent.hook(3, "Stop", prompt_id="p1", session_crons=crons(CRON))
    attest(agent, text=text, seconds=4, after_turn=1)
    agent.prompt(4.5, text, "p2")
    assert openers(agent) == ["user", "user"]
    assert [span["origin"] for span in agent.events("turn.started")[-1].data["spans"]] == ["pasted"]
    # The next one has no receipt.
    agent.hook(5, "Stop", prompt_id="p2", session_crons=crons(CRON))
    agent.prompt(6, text, "p3")
    assert openers(agent)[-1] == "task_notification"


@pytest.mark.parametrize("text", [TASK_DONE, CRON])
def test_the_same_text_the_user_sent_from_cowork_opens_the_users_turn(agent, text):
    agent.hook(3, "Stop", prompt_id="p1", session_crons=crons(CRON))
    sha256, length = _digest_of(text=text)
    with write_transaction(db_uri=agent.db_uri) as db:
        db.add(FactorySendRecordRow(
            record_id=f"rec_{uuid4().hex}", owner_user_id="owner", project_id="project", session_id=SESSION,
            agent_name="build-12", harness="claude_code", box="chat_view", state="written", text_sha256=sha256,
            text_length=length, launch_seq=agent.launched.launch_seq, created_at=agent.at(4), updated_at=agent.at(4),
            written_at=agent.at(4),
        ))
    agent.prompt(4.5, text, "p2")
    assert openers(agent) == ["user", "user"]


@pytest.mark.parametrize("text", [TASK_DONE, CRON])
def test_a_turn_claude_code_opened_leaves_the_receipt_of_what_the_user_types_next(agent, text):
    agent.hook(3, "Stop", prompt_id="p1", session_crons=crons(CRON))
    attest(agent, text="Use tabs", seconds=3.5, after_turn=1)
    agent.prompt(4, text, "p2")
    assert receipt(agent).native_turn == f"{CONVERSATION}:3"
    agent.prompt(5, "Use tabs", "p2")
    started = agent.events("turn.started")[-1]
    assert (started.data["turn_index"], started.data["opened_by"]) == (3, "user")
    assert [span["origin"] for span in started.data["spans"]] == ["pasted"]
    assert receipt(agent) is None


@pytest.mark.parametrize(("listed", "prompt", "opener"), [
    ((CRON,), f"  {CRON}\n", "task_notification"), ((CRON, "other"), "other", "task_notification"),
    ((CRON,), f"{CRON} Now.", "user"), ((), CRON, "user"),
    (("<<autonomous-loop>>",), "# Autonomous loop check\n\nGo on", "task_notification"),
    # The user can write a heading like Claude Code's while no loop is scheduled.
    ((CRON,), "# Autonomous loop check\n\nGo on", "user"), (("<<autonomous-loop>>",), "Go on", "user"),
    ((CRON,), "What does <task-notification> mean?", "user"),
])
def test_a_scheduled_prompt_is_one_the_last_stop_listed(agent, listed, prompt, opener):
    agent.hook(3, "Stop", prompt_id="p1", session_crons=crons(*listed))
    agent.prompt(4, prompt, "p2")
    assert openers(agent) == ["user", opener]


def test_each_stop_replaces_the_list_and_a_subagents_stop_leaves_it(agent):
    agent.hook(3, "Stop", prompt_id="p1", session_crons=crons(CRON))
    agent.hook(3.5, "SubagentStop", prompt_id="p1", agent_id="a1", agent_type="Explore", session_crons=[])
    agent.prompt(4, CRON, "p2")
    agent.hook(5, "Stop", prompt_id="p2", session_crons=[])
    with read_transaction(db_uri=agent.db_uri) as db:
        assert db.get(FactoryPromptSubmission, (agent.launched.launch_seq, "scheduled")) is None
    agent.prompt(6, CRON, "p3")
    assert openers(agent) == ["user", "task_notification", "user"]


def test_a_late_stop_of_an_earlier_turn_brings_back_no_older_list(agent):
    agent.prompt(3, "Cancel the cron", "p2")
    agent.hook(4, "Stop", prompt_id="p2", session_crons=[])
    agent.hook(5, "Stop", prompt_id="p1", session_crons=crons(CRON))
    agent.prompt(6, CRON, "p3")
    assert openers(agent) == ["user", "user", "user"]


def test_the_stored_list_holds_no_prompt_text(agent):
    agent.hook(3, "Stop", prompt_id="p1", session_crons=crons(CRON))
    with read_transaction(db_uri=agent.db_uri) as db:
        kept = db.get(FactoryPromptSubmission, (agent.launched.launch_seq, "scheduled"))
    assert CRON not in kept.model_dump_json() and kept.at < datetime.now(UTC)
