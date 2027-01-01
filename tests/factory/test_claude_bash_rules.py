"""Claude Code 2.1.348's own Bash prompts, replayed through the card's choices: the card offers each prompt's lasting
row, with the rule the prompt keeps rather than the payload's."""

import json
import re
from pathlib import Path

import pytest

from cowork.factory.claude_bash_rules import LINE_CAP, LIST_CAP, RULE_CAP, prompt_prefix, prompt_rules
from cowork.factory.claude_permission_choices import offered_choices
from cowork.factory.hook_inputs import PermissionRequest

RECORDED = json.loads((Path(__file__).with_name("fixtures") / "claude_2_1_348_bash_prompts.json").read_text())
_LIST_SEPARATOR = re.compile(r", and |, | and ")


def _items(listed: str) -> list[str]:
    """The rules or folders a prompt's row lists, joined as "a", "a and b" or "a, b, and c", each JSON-quoted when
    it holds a separator."""
    items = []
    while listed:
        if listed.startswith('"'):
            item, end = json.JSONDecoder().raw_decode(listed)
        else:
            match = _LIST_SEPARATOR.search(listed)
            end = match.start() if match else len(listed)
            item = listed[:end]
        items.append(item)
        listed = listed[end:]
        separator = _LIST_SEPARATOR.match(listed)
        listed = listed[separator.end():] if separator else listed
    return items


def _terminal_row(option: str) -> tuple[str, list[str]]:
    """The card's choice for the row the prompt showed: its decision and what it keeps."""
    forms = [
        (r"Yes, and don’t ask again for: (.*)", "allow_rule", lambda text: [text]),
        (r"Yes, and don't ask again for (.*) commands in /probe/\S*", "allow_rule", _items),
        (r"Yes, and always allow access to (.*) from this project", "allow_folder", _items),
        (r"Yes, allow reading from (.*) from this project", "allow_reads", _items),
        (r"Yes, and allow access to (.*) commands", "allow_folder", _items),
    ]
    for pattern, decision, keeps in forms:
        if match := re.fullmatch(pattern, option, re.DOTALL):
            return decision, keeps(match[1])
    raise AssertionError(f"An unknown row: {option!r}")


#: Recorded commands that each Factory launch asks before. The recording ran with no Factory ask rule, so their prompts
#: offered a lasting row. In a launch the ask rule leaves the prompt only Yes and No, and the card offers none either.
ASKED_IN_A_LAUNCH = frozenset({
    "gh pr create --fill", "gh api repos/octo/repo", "git push origin main", "git push origin main && gh pr create --fill",
    "gh repo clone owner/repo",
})


def _request(command: str, suggestions: list[dict] | None) -> PermissionRequest:
    return PermissionRequest(session_id="s", hook_event_name="PermissionRequest", tool_name="Bash",
                             tool_input={"command": command}, permission_suggestions=suggestions, cwd=RECORDED["cwd"],
                             permission_mode=RECORDED["permission_mode"], model=RECORDED["model"])


@pytest.mark.parametrize("row", RECORDED["prompts"], ids=[
    f"{index}-{'held-' if row.get('held_out') else ''}{row['command'][:40]}" for index, row in enumerate(RECORDED["prompts"])
])
def test_the_card_offers_the_row_claude_codes_own_prompt_showed(row):
    request = _request(row["command"], row["suggestions"])
    offered = [item.choice for item in offered_choices(request, auto_mode_asks=(), home="/Users/me")]
    lasting = [(choice.decision, choice.keeps) for choice in offered if choice.decision != "allow_auto"]
    asked = row["command"] in ASKED_IN_A_LAUNCH
    assert lasting == ([] if row["option"] is None or asked else [_terminal_row(row["option"])])
    assert any(choice.decision == "allow_auto" for choice in offered) == (row["auto"] and not asked)


def test_the_recording_covers_every_branch():
    """Each branch of the rule has recorded prompts, and some prompts disagree with the payload."""
    rows = RECORDED["prompts"]
    options = [row["option"] or "" for row in rows]
    assert sum(1 for row in rows if row.get("held_out")) == 15
    assert ASKED_IN_A_LAUNCH <= {row["command"] for row in rows if row["option"]}
    assert any(option.startswith("Yes, and don't ask again for ") for option in options)
    assert any(option.startswith("Yes, and allow access to ") for option in options)
    assert any(not row["auto"] for row in rows)
    differs = [row for row in rows if (row["option"] or "").startswith("Yes, and don’t ask again for: ")
               and [row["option"].split(": ", 1)[1]] != [rule["ruleContent"] for item in row["suggestions"]
                                                        for rule in item.get("rules", [])]]
    assert len(differs) > 100


@pytest.mark.parametrize(("command", "prefix"), [
    ("python3 -c 'print(1)'", "python3 *"),
    ("NODE_ENV=test npm test", "NODE_ENV=test npm test *"),
    ("'npm' run build", "npm run *"),
    ("docker compose up -d", "docker compose up *"),
    ("ssh example.com uptime", "ssh *"),
    ("make", "make *"),
    ("sudo ls 2>&1", "sudo ls 2>&1"),
    ("npm test 'unbalanced", None),
])
def test_one_commands_prefix(command, prefix):
    assert prompt_prefix(command) == prefix


def test_the_caps():
    # A line over LINE_CAP characters offers no lasting choice and no auto mode.
    long = "python3 -c '" + "x" * LINE_CAP + "'"
    assert offered_choices(_request(long, [{"type": "addRules", "rules": [{"toolName": "Bash", "ruleContent": long}],
                                            "behavior": "allow", "destination": "localSettings"}]),
                           auto_mode_asks=()) == []
    # A compound command lists only rules up to RULE_CAP, and only a list up to LIST_CAP; past them, a prefix of its
    # first command.
    short, wide = "git tag *", "python3 -c '" + "x" * RULE_CAP + "'"
    assert prompt_rules(f"{wide} && git tag v1", [wide, short]) == [short]
    many = [f"tool{index} run *" for index in range(LIST_CAP // 10)]
    assert prompt_rules("cd sub && tool0 run && tool1 run", many) == ["cd sub *"]
    # Each reads a long command once.
    assert prompt_rules("a=1 " * 8000 + "&& make", ["make"]) == ["make"]
    assert prompt_prefix("a=1 " * 8000 + "make") == "a=1 " * 8000 + "make *"
