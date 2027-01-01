"""Both ways for a Start's sources: what each Start text made at d84bf7a41, beside what the head makes
(both_ways_source_titles.py).

The base column comes from ``FIXTURE``, which the same module captured in an export of d84bf7a41, the factory-m0
commit the branch started from. There only a pasted link makes a source, and every title comes from the text. The bar:

- Must link: each ticket, issue and PR a person would say the text is about, except the forms in ``STILL_UNLINKED``.
- Must stay: every link the base made, in its order. A text with no source keeps the base's title.
- Must not cry wolf: Create stops only on an id that a person would call wrong, never on a word such as UTF-8.
- New wrong links: a sentence that names a ticket only in passing links it. Each is in ``MENTIONS``, by its text. But
  for the related list, the work item also loses the title its own words gave it at the base. The person sees both on
  the work item and can rename it.

The texts are written for this table, since no measured rates of these forms exist, so the counts weigh each text the
same.
"""

from pathlib import Path

from tests.factory.both_ways_source_titles import (  # noqa: F401 - api and body are fixtures
    CELLS,
    CellOutcomes,
    api,
    body,
    run_cells,
)
from tests.factory.start_providers import connect_project

BASE_COMMIT = "d84bf7a41c316f1da4fe6b270a2d4c2bf301216d"
FIXTURE = Path(__file__).parent / "fixtures" / f"source_titles_both_ways_{BASE_COMMIT[:9]}.json"
BASE = CellOutcomes.model_validate_json(FIXTURE.read_text(encoding="utf-8"))

#: Texts whose tickets stay unlinked, and why. The person gets no message about it.
STILL_UNLINKED = {
    "Fix ENG-1234 and ENG-1235": "several ids in sentences read as a pasted log",
    "work on eng-1234": "a lower-case word in a sentence is no id",
}
#: Texts that name a ticket only in passing, with the ticket each one links.
MENTIONS = {
    "Add CSV export, the same way ENG-9 did it for JSON": "ENG-9",
    "Follow-up to ENG-9: the export also needs a header row": "ENG-9",
    "Revert what ENG-1235 changed in the retry loop": "ENG-1235",
    "Build the CSV export. Out of scope: ENG-9": "ENG-9",
    "Fix ENG-1234.\n\nRelated:\n- ENG-9": "ENG-9",
}


async def test_the_head_against_the_base(api, body, factory_home, factory_work_item_project, monkeypatch):  # noqa: F811
    providers = connect_project(
        monkeypatch=monkeypatch, db_uri=factory_home.db_uri, project_id=factory_work_item_project)
    head = await run_cells(api=api, body=body, db_uri=factory_home.db_uri)
    assert BASE.commit == BASE_COMMIT
    assert [(cell.text, cell.kind) for cell in CELLS] == [(each.text, each.kind) for each in BASE.outcomes]
    own_titles = {ref: issue["title"] for ref, issue in providers.tickets.items()} | {
        "acme/alpha#7": "The importer fails on UTF-16", "acme/alpha#4": "Fix the login redirect"}

    unlinked, mentions = set(), {}
    for cell, base, now in zip(CELLS, BASE.outcomes, head, strict=True):
        assert now.links[:len(base.links)] == base.links, cell.text
        assert now.stopped_on == [f"{ref}/not_found" for ref in cell.wrong_ids], cell.text
        assert now.title == (own_titles[now.links[0]] if now.links else base.title), cell.text
        if set(cell.links) - set(now.links):
            unlinked.add(cell.text)
            assert now.links == [], cell.text
        else:
            assert now.links[:len(cell.links)] == list(cell.links), cell.text
        if extra := set(now.links) - set(cell.links):
            (mentions[cell.text],) = extra
    assert unlinked == set(STILL_UNLINKED)
    assert mentions == MENTIONS
