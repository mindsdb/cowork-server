"""Both ways for the picks a start opens on (both_ways_recommended_picks.py). The base openings come from the fixture
below, which the same module captured in an export of 8f2262eae, this branch's base. The head runs here.

The historical fixture stays fixed. A personal Claude start now uses the family's alias even when MindsHub
doesn't offer the model or its effort. A saved blank still wins over the recommendation.
"""

from pathlib import Path

import pytest

from cowork.factory.kind_of_work import RECOMMENDED_PICKS
from tests.factory.both_ways_recommended_picks import (  # noqa: F401 - both_ways_picks is the cases' fixture
    CASES, SAVED, Opening, Openings, both_ways_picks, run_case,
)

BASE_COMMIT = "8f2262eae2a0aadc45d1cbcb2b142aa432546ed2"
BASE = Openings.model_validate_json(
    (Path(__file__).parent / "fixtures" / "recommended_picks_both_ways_8f2262eae.json").read_text(encoding="utf-8"),
)
#: The sources under which nothing fills the pick and the recommendation can't stand in, so the opening stays the
#: harness's own. MindsHub's catalog is read for an engine start alone.
STAYS_BLANK = {"saved_blank", "menu_lacks_model", "menu_lacks_effort"}
ENGINE_STAYS_BLANK = {"catalog_lacks_effort"}


def _stays_blank(harness: str, source: str) -> bool:
    if harness == "claude_code":
        return source == "saved_blank"
    return source in STAYS_BLANK or (harness == "codex_engine" and source in ENGINE_STAYS_BLANK)


def _recommended(base: Opening, *, source: str | None) -> Opening:
    pick = RECOMMENDED_PICKS[base.harness]
    return base.model_copy(update={"source": source, "model": pick.model, "effort": pick.effort})


def test_the_base_fixture_holds_every_case_of_the_base_commit():
    assert BASE.commit == BASE_COMMIT
    assert set(BASE.openings) == set(CASES)
    filled = [case for case, opening in BASE.openings.items() if opening.source not in (None, "harness_default")]
    blank = [case for case, opening in BASE.openings.items() if opening.source == "harness_default"]
    stays = [case for case in blank if _stays_blank(BASE.openings[case].harness, CASES[case][2])]
    assert (len(filled), len(blank) - len(stays), len(stays)) == (18, 40, 12)


@pytest.mark.parametrize("case", list(CASES))
def test_an_opening_changes_only_where_nothing_filled_it(
    both_ways_picks, factory_home, factory_work_item_project, monkeypatch, case,  # noqa: F811
):
    surface, _, source = CASES[case]
    before = BASE.openings[case]
    after = run_case(case, client=both_ways_picks, db_uri=factory_home.db_uri, project=factory_work_item_project,
                     monkeypatch=monkeypatch)
    if surface == "proposal":
        # The base's card read no source and opened on Claude Code with no model or effort.
        assert (before.source, before.harness, before.launch_mode, before.model, before.effort) == (
            None, "claude_code", "own_login", None, None,
        )
        if source == "saved":
            model, effort = SAVED["claude_code"]
            assert after == before.model_copy(update={"model": model, "effort": effort})
        elif _stays_blank("claude_code", source):
            assert after == before
        else:
            assert after == _recommended(before, source=None)
        return
    if before.source != "harness_default":
        # A kind's row, a Code Project default or a saved default pick filled it.
        if source == "kind_feature" and before.harness == "claude_code":
            assert after == before.model_copy(update={"model": "opus"})
        else:
            assert after == before
        return
    assert (before.model, before.effort, before.ultracode) == (None, None, False)
    if _stays_blank(before.harness, source):
        assert after == before
    else:
        assert after == _recommended(before, source="recommended")
