"""Random histories of one User story: the user types, deletes and restores text in it, saves it from a window that
opened it before the last update, and agents update its State. No update loses a line of the user's.

Each line that the user types holds ``u`` and a number, and each of an agent's ``a`` and a number, so a line that is
gone or that stayed too long names its writer. Lines of marks alone, such as a fence, hold neither."""

import random
import re
from collections import Counter
from datetime import UTC, datetime

import pytest
from sqlalchemy import create_engine
from sqlmodel import Session

from cowork.factory import user_story_text
from cowork.factory.findings_section import _LINE_BREAK, page_lines
from cowork.factory.models import PageVersionRow
from cowork.factory.user_story import agent_state_version
from cowork.factory.user_story_text import (
    AcceptanceCheck, StoryUpdateRefused, state_lines, with_added_text, with_update,
)

HISTORIES = 300
STEPS = 10

PLANS = (
    "# Sync\n\n## Acceptance criteria\n\n- [ ] c1 retries.\n\n## State\n{}",
    "# Sync\n\n## State\n{}\n## Links\n\n- https://example.com\n\n### More\n\nText.\n",
    "---\ntitle: x\n---\n# Sync\n\n### State\n\n{}\n### Links\n\nA link.\n",
    "# Sync\n\n## Design\n\n### State\n\nIt keeps the cursor.\n\n### API\n\nText.\n",
    "# Sync\r\n\r\n## State:\r\n{}\r\n>>> The plan\r\n\r\nSix steps.\r\n",
)


class Writer:
    """Makes the text of the user and of the agents."""

    def __init__(self, rng: random.Random) -> None:
        self.rng, self.count = rng, 0

    def line(self, who: str) -> str:
        self.count += 1
        name = f"{who}{self.count}"
        return self.rng.choice((f"{name} is done.", f"{name}, see `x`.", f"The {name} link", f"Is {name} ready? ", f'"{name}"  '))

    def block(self, who: str) -> str:
        """One block, or a line that only looks like one. Some blocks end with the same lines, whoever wrote them."""
        def line() -> str:
            return self.line(who)

        return self.rng.choice((
            lambda: line(), lambda: f"{line()}\n{line()}", lambda: f"- {line()}\n- {line()}", lambda: f"* {line()}",
            lambda: f"1. {line()}\n2. {line()}", lambda: f"- {line()}\n  - {line()}\n\n  {line()}", lambda: f"> {line()}\n{line()}",
            lambda: f"```json\n{{\n  {line()}\n}}\n```", lambda: f"- ```\n  {line()}\n  ```", lambda: f"```{line().replace('`', '')}```",
            lambda: f"| {line()} | b |\n| --- | --- |\n| {line()} | 2 |", lambda: f"#### {line()}\n\n{line()}",
            lambda: f"- [ ] {line()}\n- [x] {line()}", lambda: f"{' ' * self.rng.randint(1, 3)}{line()}\n     {line()}",
            lambda: f"    {line()}\n\n    {line()}", lambda: f"\t{line()}", lambda: f"  - {line()}\n  - {line()}",
            lambda: f"<div>\n{line()}\n</div>", lambda: f"<!-- {line()} -->", lambda: f"<pre>\n{line()}\n\n{line()}\n</pre>",
            lambda: f"~~~\n{line()}\n~~~", lambda: f"---\n\n{line()}", lambda: f"[{line()}]: https://example.com",
        ))()

    def typed(self) -> str:
        """A block of the user's, which can hold a block left open or a smaller section."""
        return self.rng.choice((
            lambda: self.block("u"), lambda: self.block("u"), lambda: self.block("u"), lambda: f"```\n{self.line('u')}",
            lambda: f"<!-- {self.line('u')}", lambda: f"### {self.line('u')}\n\n{self.line('u')}",
            lambda: f"### Acceptance criteria\n\n- [ ] {self.line('u')}", lambda: f"- ```\n  {self.line('u')}",
        ))()

    def state(self) -> str:
        return "\n\n".join(self.block("a") for _ in range(self.rng.randint(1, 3)))


class Story:
    """The page's versions, as the Library stores them."""

    def __init__(self, session: Session, page_id: str) -> None:
        self.session, self.page_id = session, page_id
        self.texts: list[str] = []

    @property
    def head(self) -> str:
        return self.texts[-1]

    def save(self, markdown: str, *, agent_state_lines: int | None = None, base: int | None = None,
             restored_from: int | None = None) -> None:
        self.texts.append(markdown)
        self.session.add(PageVersionRow(
            page_id=self.page_id, version=len(self.texts), sha256="", actor={}, created_at=datetime.now(UTC),
            base_version=base or len(self.texts) - 1 or None, restored_from=restored_from,
            agent_state_lines=agent_state_lines,
        ))
        self.session.flush()

    def agent(self) -> list[str]:
        """The lines of the agent's own text, found as the tool finds them."""
        wrote = agent_state_version(session=self.session, page_id=self.page_id)
        return [] if wrote is None else state_lines(self.texts[wrote.version - 1])[:wrote.lines]


def state_section(markdown: str) -> tuple[str, list[str], str]:
    """The page up to its State heading, the lines of that section, and the page from its end on."""
    parts = _LINE_BREAK.split(markdown)
    lines = parts[::2]
    found = user_story_text._state_section(lines=lines, tokens=user_story_text._page_blocks(lines))
    if found is None:
        return markdown, [], ""
    heading, end = found
    return "".join(parts[:2 * heading.after]), lines[heading.after:end], "".join(parts[2 * end:])


def texts_of(lines: list[str]) -> Counter[str]:
    return Counter(line.strip() for line in lines if line.strip())


def user_edits(story: Story, writer: Writer) -> None:
    """The user types a block, repeats or changes a line, or deletes some, in the newest text or in an older one."""
    rng = writer.rng
    opened = rng.randint(max(1, len(story.texts) - 2), len(story.texts)) if rng.random() < 0.3 else len(story.texts)
    before, section, after = state_section(story.texts[opened - 1])
    lines = page_lines(before) + section
    first = len(page_lines(before))
    what = rng.random()
    if what < 0.6:
        at = rng.choice((len(lines), rng.randint(first, len(lines))))
        lines[at:at] = [*rng.choice(([""], [])), *writer.typed().split("\n"), *rng.choice(([""], []))]
    elif what < 0.7 and section:
        lines.insert(rng.randint(first, len(lines)), rng.choice(section))
    elif what < 0.85 and section:
        at = rng.randrange(first, len(lines))
        lines[at] += f" {writer.line('u')}"
    else:
        at = rng.randint(first, len(lines))
        del lines[at:at + rng.randint(1, 3)]
    newline = "\r\n" if "\r\n" in story.head else "\n"
    story.save(newline.join(lines) + (newline + after if after else ""), base=opened)


def update(story: Story, writer: Writer) -> bool:
    """An agent's update, and what must hold after it. False when the page or the text refuses it."""
    rng = writer.rng
    boxes = [box[1] for line in page_lines(story.head) if (box := re.match(r"- \[ \] (.*)", line))]
    checks = [AcceptanceCheck(criterion=rng.choice(boxes), met=True)] if boxes and rng.random() < 0.3 else []
    agent = story.agent()
    try:
        checked = with_update(markdown=story.head, state=None, checks=checks, agent=agent).markdown
    except StoryUpdateRefused:
        checks, checked = [], story.head
    state = rng.choice(("Built.", writer.state(), writer.state()))
    try:
        updated = with_update(markdown=story.head, state=state, checks=checks, agent=agent)
    except StoryUpdateRefused:
        return False

    before, section, after = state_section(checked)
    page = updated.markdown
    assert page.startswith(before) and page.endswith(after), "the text outside State changed"
    now = page_lines(page[len(before):len(page) - len(after)])
    lost = texts_of(section) - texts_of(agent) - texts_of(now)
    assert not lost, f"the update lost {dict(lost)}"
    if section:
        # The agent's text comes first, and what stays below it is what the answer names.
        own = state_lines(page)[:updated.agent_state_lines]
        assert "\n".join(own).split() == user_story_text._state_text(state=state).split(), "the agent's text isn't first"
        kept = page_lines(updated.kept_user_text or "")
        assert page == checked or texts_of(now) == texts_of(own) + texts_of(kept), "the answer and the page differ"
        # Where the user left the agent's text whole, no block of it stays without a line of theirs.
        repeated = texts_of(section) - texts_of(agent)
        shown, wrote = ("\n".join(["", *(line.strip() for line in lines if line.strip()), ""]) for lines in (section, agent))
        if wrote in shown:
            for part in user_story_text._parts(tokens=user_story_text._BLOCKS.parse("\n".join(kept)), start=0, end=len(kept)):
                assert not texts_of(kept[part]) or set(texts_of(kept[part])) & set(repeated), "an agent's text stayed"
    if page != story.head:
        story.save(page, agent_state_lines=updated.agent_state_lines)
    again = with_update(markdown=story.head, state=state, checks=checks, agent=story.agent())
    assert again.markdown == story.head, "the same call again made a version"
    return True


def run_history(session: Session, seed: int) -> int:
    """One history, and how many updates it took."""
    writer = Writer(random.Random(seed))
    rng = writer.rng
    story = Story(session, f"pg_{seed}")

    def signed() -> str:
        return rng.choice(PLANS).format(rng.choice(("", f"\n{writer.state()}\n")))

    story.save("Please retry the sync.")
    plan = signed()
    story.save(plan, agent_state_lines=len(state_lines(plan)))
    updates = 0
    for _ in range(STEPS):
        what = rng.random()
        if what < 0.45:
            user_edits(story, writer)
        elif what < 0.55:
            version = rng.randint(1, len(story.texts))
            story.save(story.texts[version - 1], restored_from=version)
        elif what < 0.6:
            try:
                story.save(with_added_text(markdown=story.head, text=rng.choice((f"- [ ] {writer.line('u')}", writer.block("u")))))
            except StoryUpdateRefused:
                continue
        elif what < 0.62:
            plan = signed()
            story.save(plan, agent_state_lines=len(state_lines(plan)))
        else:
            updates += update(story, writer)
    return updates


@pytest.fixture
def session():
    engine = create_engine("sqlite://")
    PageVersionRow.__table__.create(engine)
    with Session(engine) as opened:
        yield opened


def test_no_history_costs_the_user_a_line(session):
    updates = 0
    for seed in range(HISTORIES):
        try:
            updates += run_history(session, seed)
        except AssertionError as failed:
            raise AssertionError(f"seed {seed}: {failed}") from failed
    # Most of them went through, so the checks ran.
    assert updates > 2 * HISTORIES
